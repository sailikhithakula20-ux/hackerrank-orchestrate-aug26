"""Gemini calls that turn an image or voice note into structured facts.

All 33 media files are under 1 MB, comfortably below the 20 MB inline request
limit, so bytes are sent inline and the Files API is not needed.

`thinking_level` is LOW here on purpose. This is perception -- read the text,
describe the picture, transcribe the speech -- not judgement. The judgement
happens later in the routing call, which runs at HIGH.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ..config import Settings
from .cache import MediaCache
from .schemas import UNAVAILABLE, AudioUnderstanding, ImageUnderstanding

logger = logging.getLogger(__name__)

IMAGE_PROMPT = """\
Extract what is in this image so a notification router can decide whether to \
interrupt someone with it.

Transcribe all visible text verbatim, including small print, URLs and any text \
inside a QR code caption.

Be careful with one distinction. `asks_for_credentials` means the image asks the \
viewer to hand over an OTP, PIN, password or card details. A bank or brand \
advisory that warns people NOT to share those is the opposite -- it is a safety \
message, and `asks_for_credentials` must be false for it.

Report only what is actually visible. Do not infer a brand that is not shown, \
and do not guess at a URL you cannot read.
"""

AUDIO_PROMPT = """\
Transcribe and characterise this voice note so a notification router can decide \
whether to interrupt someone with it.

Transcribe literally, in the language spoken. If the speaker mixes Hindi and \
English, keep that mixture exactly as spoken in `transcript` -- do not translate \
it, do not normalise it into English, and do not tidy the grammar. Put any \
translation in `english_gloss` instead.

This matters because the transcript is scanned for scam wording in the original \
language, and translating "OTP abhi batao" into "tell me the OTP now" loses the \
phrasing the detector matches on.

If the audio is unintelligible, say so in `summary` and leave `transcript` empty \
rather than guessing.
"""

# Errors worth retrying: transient server-side failures and rate limits. A
# schema or auth error will fail identically every time, so it is not retried.
RETRYABLE = (
    genai.errors.ServerError,
    genai.errors.ClientError,
    ConnectionError,
    TimeoutError,
)


@dataclass
class ExtractionStats:
    extracted: int = 0
    cached: int = 0
    failed: int = 0

    def summary(self) -> str:
        return f"{self.extracted} extracted, {self.cached} from cache, {self.failed} failed"


class MediaExtractor:
    """Reads media, with a disk cache in front and retries behind."""

    def __init__(self, settings: Settings, client: genai.Client | None = None) -> None:
        self.settings = settings
        self.cache = MediaCache(settings.media_cache_dir)
        self.stats = ExtractionStats()
        self._client = client
        # warm_all() runs extractions on a thread pool. Without this lock,
        # several threads each construct a Client, the losers get garbage
        # collected, and their __del__ closes a connection another thread is
        # still using -- which surfaced as "Cannot send a request, as the client
        # has been closed" on 7 of 33 files.
        self._client_lock = threading.Lock()
        self._stats_lock = threading.Lock()

    @property
    def client(self) -> genai.Client:
        with self._client_lock:
            if self._client is None:
                # Fails with a clear message if the key is missing, rather than
                # deep inside an SDK call.
                self.settings.require_api_key()
                self._client = genai.Client()
            return self._client

    @retry(
        retry=retry_if_exception_type(RETRYABLE),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        reraise=True,
    )
    def _call(self, path: Path, mime_type: str, prompt: str, schema: type):
        response = self.client.models.generate_content(
            model=self.settings.media_model,
            contents=[
                types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                thinking_config=types.ThinkingConfig(
                    thinking_level=self.settings.media_thinking_level
                ),
            ),
        )
        if response.parsed is None:
            raise ValueError(f"model returned no parsable object for {path.name}")
        return response.parsed

    def _bump(self, field: str) -> None:
        """Increment a counter. `+= 1` is not atomic across the thread pool."""
        with self._stats_lock:
            setattr(self.stats, field, getattr(self.stats, field) + 1)

    def extract(self, media_type: str, media_id: str, path: Path | None) -> dict:
        """Structured facts for one media file. Never raises.

        A failure here must not stop the message being routed -- the row falls
        back to text and metadata with `unavailable` set, and confidence is
        reduced downstream.
        """
        if path is None or not path.exists():
            logger.warning("media %s (%s) is missing on disk", media_id, media_type)
            self._bump("failed")
            return dict(UNAVAILABLE)

        key = self.cache.key(media_id, path)
        cached = self.cache.get(key)
        if cached is not None:
            self._bump("cached")
            return cached

        try:
            if media_type == "image":
                parsed = self._call(path, "image/jpeg", IMAGE_PROMPT, ImageUnderstanding)
            elif media_type == "voice":
                parsed = self._call(path, "audio/mp3", AUDIO_PROMPT, AudioUnderstanding)
            else:
                logger.warning("unknown media_type %r for %s", media_type, media_id)
                self._bump("failed")
                return dict(UNAVAILABLE)
        except Exception as error:  # noqa: BLE001 - deliberate: never break routing
            logger.error("extraction failed for %s: %s: %s", media_id, type(error).__name__, error)
            self._bump("failed")
            return dict(UNAVAILABLE)

        payload = parsed.to_context()
        payload["raw"] = parsed.model_dump()
        payload["media_id"] = media_id
        self.cache.put(key, payload)
        self._bump("extracted")
        return payload

    def warm_all(self, corpus, max_workers: int | None = None) -> ExtractionStats:
        """Extract every image and voice note referenced by the dataset.

        Run once via `python code/main.py media`; routing then reads from cache.
        """
        jobs: list[tuple[str, str, Path | None]] = []
        for media_id in sorted(corpus.images):
            jobs.append(("image", media_id, corpus.media_path("image", media_id)))
        for media_id in sorted(corpus.voice_notes):
            jobs.append(("voice", media_id, corpus.media_path("voice", media_id)))

        workers = max_workers or self.settings.max_workers
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda job: self.extract(*job), jobs))
        return self.stats

    def lookup(self, corpus, message) -> dict:
        """Media facts for one message; `{}` when it has no attachment."""
        if not message.has_media:
            return {}
        path = corpus.media_path(message.media_type, message.media_id)
        return self.extract(message.media_type, message.media_id, path)
