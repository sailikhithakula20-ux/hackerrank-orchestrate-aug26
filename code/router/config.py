"""Runtime configuration.

Every path, model id and threshold used anywhere in the router resolves here, so
there is one place to look when behaviour needs to change. Secrets are read from
the environment only -- `.env` at the repository root, which is gitignored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# code/router/config.py -> code/router -> code -> <repo root>
REPO_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(REPO_ROOT / ".env")


class MissingApiKey(RuntimeError):
    """Raised when a Gemini call is attempted with no key configured."""


@dataclass(frozen=True)
class Settings:
    """Immutable run configuration. Build with `Settings.load()`."""

    repo_root: Path
    dataset_dir: Path
    media_dir: Path
    cache_dir: Path
    out_dir: Path

    # Which client serves the routing call: "gemini" (native SDK) or
    # "openrouter" (any OpenAI-compatible endpoint). Media extraction always
    # uses Gemini, because it is the multimodal step.
    provider: str

    # Model ids. `gemini-3.1-pro-preview` is the current flagship Pro model;
    # `gemini-3.6-flash` is the GA comparison arm.
    router_model: str
    media_model: str
    compare_model: str

    # OpenAI-compatible provider settings. Defaults point at OpenRouter; the
    # same client works against MiniMax direct or Groq by changing the base URL.
    compat_base_url: str
    compat_model: str
    compat_key_env: str

    # Reasoning depth per call site. Gemini accepts LOW | MEDIUM | HIGH.
    # `thinking_level` and `thinking_budget` are mutually exclusive -- sending
    # both is a 400, so only the level is ever set.
    router_thinking_level: str
    media_thinking_level: str

    max_workers: int
    max_retries: int
    # gemini-3.1-pro allows 25 requests/minute; stay under it rather than
    # relying on retries to absorb the overshoot.
    requests_per_minute: int
    retrieval_k: int

    # Below this, the router abstains rather than emitting a confident guess.
    abstain_threshold: float
    # Observed confidence band in the labelled samples is 0.78-0.91; we allow a
    # slightly wider range so abstentions and very strong cases are expressible.
    confidence_floor: float
    confidence_ceiling: float

    # "soft" downgrades notify -> digest inside quiet hours for low-risk,
    # non-urgent messages. "off" disables the rule. No labelled sample exercises
    # quiet hours, so this stays switchable rather than baked in.
    dnd_policy: str

    @classmethod
    def load(cls, **overrides: object) -> "Settings":
        base = cls(
            repo_root=REPO_ROOT,
            dataset_dir=REPO_ROOT / "dataset",
            media_dir=REPO_ROOT / "dataset" / "media",
            cache_dir=REPO_ROOT / "cache",
            out_dir=REPO_ROOT / "out",
            provider=os.getenv("LLM_PROVIDER", "gemini"),
            router_model=os.getenv("ROUTER_MODEL", "gemini-3.1-pro-preview"),
            media_model=os.getenv("MEDIA_MODEL", "gemini-3.1-pro-preview"),
            compare_model=os.getenv("COMPARE_MODEL", "gemini-3.6-flash"),
            compat_base_url=os.getenv("COMPAT_BASE_URL", "https://openrouter.ai/api/v1"),
            compat_model=os.getenv("COMPAT_MODEL", "minimax/minimax-m3"),
            compat_key_env=os.getenv("COMPAT_KEY_ENV", "OPENROUTER_API_KEY"),
            router_thinking_level=os.getenv("ROUTER_THINKING_LEVEL", "HIGH"),
            media_thinking_level=os.getenv("MEDIA_THINKING_LEVEL", "LOW"),
            max_workers=int(os.getenv("MAX_WORKERS", "8")),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            requests_per_minute=int(os.getenv("REQUESTS_PER_MINUTE", "12")),
            retrieval_k=int(os.getenv("RETRIEVAL_K", "4")),
            abstain_threshold=float(os.getenv("ABSTAIN_THRESHOLD", "0.55")),
            confidence_floor=0.55,
            confidence_ceiling=0.93,
            dnd_policy=os.getenv("DND_POLICY", "soft"),
        )
        return base.replace(**overrides) if overrides else base

    def replace(self, **overrides: object) -> "Settings":
        from dataclasses import replace as _replace

        return _replace(self, **{k: v for k, v in overrides.items() if v is not None})

    # -- derived paths ----------------------------------------------------

    @property
    def messages_csv(self) -> Path:
        return self.dataset_dir / "messages.csv"

    @property
    def samples_csv(self) -> Path:
        return self.dataset_dir / "sample_messages.csv"

    @property
    def output_csv(self) -> Path:
        return self.dataset_dir / "output.csv"

    @property
    def media_cache_dir(self) -> Path:
        return self.cache_dir / "media"

    @property
    def trace_path(self) -> Path:
        return self.out_dir / "trace.jsonl"

    def ensure_dirs(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.media_cache_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # -- secrets ----------------------------------------------------------

    def require_api_key(self) -> str:
        """Return the Gemini key, or explain clearly how to set it.

        Deliberately not stored on the dataclass so a stray repr() or trace dump
        can never leak it.
        """
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise MissingApiKey(
                "GEMINI_API_KEY is not set. Copy code/.env.example to "
                f"{self.repo_root / '.env'} and add your key."
            )
        return key

    def has_api_key(self) -> bool:
        return bool(os.getenv("GEMINI_API_KEY", "").strip())
