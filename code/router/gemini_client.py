"""The routing call.

One request per message. `response_schema` is `RouterOutput`, so `action` and
`message_type` are constrained to the allowed values by the API itself and cannot
come back malformed. `reason_code` is deliberately left a free string -- see
schema.py for why we want to observe invented codes rather than silently prevent
them.

`thinking_level` is HIGH here. This is the judgement call; media extraction runs
at LOW because it is perception.

The system prompt and the worked examples are byte-identical across every call,
which is what lets Gemini's implicit caching discount the repeated prefix. That
is also why the exemplar set is fixed rather than retrieved per message.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .config import Settings
from .llm_client import RATES, DEFAULT_RATE, RateLimiter, RouterCallFailed, Usage
from .schema import RouterOutput

logger = logging.getLogger(__name__)

RETRYABLE = (
    genai.errors.ServerError,
    genai.errors.ClientError,
    ConnectionError,
    TimeoutError,
    ValueError,  # raised below when the response has no parsable object
)


def _worth_retrying(error: BaseException) -> bool:
    """Retry transient failures only.

    A per-minute quota clears in under a minute, so backing off works. A per-day
    quota does not clear within a run -- retrying it five times just burns
    several minutes before the caller can reach the fallback model, so it fails
    straight through instead.
    """
    if not isinstance(error, RETRYABLE):
        return False
    return "per_day" not in str(error)


class GeminiRouter:
    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        fallback_model: str | None = None,
    ) -> None:
        self.settings = settings
        self.model = model or settings.router_model
        # Second model tried when the first is unavailable. Defaults to the
        # comparison-arm model, which is GA and has an independent quota.
        self.fallback_model = fallback_model or settings.compare_model
        self._client: genai.Client | None = None
        # Routing runs on a thread pool. Constructing the client concurrently
        # lets a garbage-collected duplicate close a connection another thread is
        # using -- the failure seen during media extraction in phase 3.
        self._lock = threading.Lock()
        self._limiter = RateLimiter(settings.requests_per_minute)
        self.usage = Usage()

    @property
    def client(self) -> genai.Client:
        with self._lock:
            if self._client is None:
                self.settings.require_api_key()
                self._client = genai.Client()
            return self._client

    @retry(
        retry=retry_if_exception(_worth_retrying),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=3, min=4, max=75),
        reraise=True,
    )
    def _call(self, system: str, user_block: str, model: str | None = None) -> RouterOutput:
        self._limiter.acquire()
        response = self.client.models.generate_content(
            model=model or self.model,
            contents=user_block,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=RouterOutput,
                thinking_config=types.ThinkingConfig(
                    thinking_level=self.settings.router_thinking_level
                ),
            ),
        )
        if response.parsed is None:
            # Schema-constrained decoding makes this rare, but a truncated or
            # refused response lands here. Retrying is worthwhile; the retry
            # decorator treats ValueError as retryable for exactly this case.
            raise ValueError("router returned no parsable object")

        served = model or self.model
        usage = response.usage_metadata
        with self._lock:
            self.usage.calls += 1
            self.usage.by_model[served] = self.usage.by_model.get(served, 0) + 1
            if usage:
                prompt = usage.prompt_token_count or 0
                completion = usage.candidates_token_count or 0
                # Gemini bills thinking as output but reports it in a separate
                # field. Omitting it under-reports the bill by a wide margin.
                thinking = getattr(usage, "thoughts_token_count", None) or 0
                self.usage.input_tokens += prompt
                self.usage.output_tokens += completion
                self.usage.thinking_tokens += thinking
                rate_in, rate_out = RATES.get(served, DEFAULT_RATE)
                self.usage.cost_usd += (
                    prompt * rate_in + (completion + thinking) * rate_out
                ) / 1_000_000
        return response.parsed

    def route(self, system: str, user_block: str) -> tuple[RouterOutput, str]:
        """Route via the primary model, falling back to a second model if needed.

        Returns the decision and the model id that produced it, so the trace can
        record which one answered.

        The fallback exists because the two quotas are independent. A full run
        exhausted `generate_requests_per_model_per_day` on gemini-3.1-pro with 16
        messages left; those rows would otherwise have dropped to the rule
        engine, which is a real quality loss. gemini-3.6-flash is GA and has its
        own daily allowance, so it is a better answer than no model at all.
        """
        try:
            return self._call(system, user_block), self.model
        except Exception as primary_error:  # noqa: BLE001
            if not self.fallback_model or self.fallback_model == self.model:
                raise RouterCallFailed(
                    f"{type(primary_error).__name__}: {primary_error}"
                ) from primary_error

            logger.warning(
                "primary model %s failed (%s); trying %s",
                self.model,
                type(primary_error).__name__,
                self.fallback_model,
            )
            try:
                output = self._call(system, user_block, model=self.fallback_model)
            except Exception as fallback_error:  # noqa: BLE001
                raise RouterCallFailed(
                    f"both models failed; primary {type(primary_error).__name__}, "
                    f"fallback {type(fallback_error).__name__}: {fallback_error}"
                ) from fallback_error
            return output, self.fallback_model

    def usage_summary(self) -> str:
        return self.usage.summary()
