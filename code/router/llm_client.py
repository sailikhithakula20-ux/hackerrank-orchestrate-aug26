"""Routing clients, one per provider, behind a common interface.

`decide.py` only ever calls `.route(system, user_block)` and reads
`.usage_summary()`, so swapping providers is a config change rather than a code
change. That matters because the routing model turned out to be the single
biggest cost lever in this project, and being able to measure a candidate against
the same evaluation harness is what makes the choice evidence-based.

Cost reporting lives here too. An earlier version summed only
`candidates_token_count` on the Gemini path and silently ignored
`thoughts_token_count` — which bills as output — so reported usage understated
the real bill by roughly two orders of magnitude. Both clients now report what
they actually cost: Gemini from a rate table, OpenRouter from the exact `cost`
field it returns per call.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .config import Settings
from .schema import RouterOutput

logger = logging.getLogger(__name__)

# USD per million tokens, used only where the provider does not report cost
# directly. Keep in sync with provider pricing pages; wrong numbers here produce
# confidently wrong cost reports, which is worse than none.
RATES: dict[str, tuple[float, float]] = {
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3-flash-preview": (1.50, 7.50),
}
DEFAULT_RATE = (2.00, 12.00)
USD_TO_INR = 88.0


class RouterCallFailed(RuntimeError):
    """Raised after retries are exhausted. The caller falls back to the rules."""


@dataclass
class Usage:
    """What a run actually consumed. `cost_usd` is exact when the provider reports it."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cost_usd: float = 0.0
    cost_is_exact: bool = False
    by_model: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        marker = "" if self.cost_is_exact else " est."
        models = ", ".join(f"{m}={n}" for m, n in sorted(self.by_model.items()))
        return (
            f"{self.calls} calls [{models}] | "
            f"in {self.input_tokens:,} / out {self.output_tokens:,} / "
            f"thinking {self.thinking_tokens:,} tokens | "
            f"cost{marker} ${self.cost_usd:.4f} (~Rs {self.cost_usd * USD_TO_INR:.0f})"
        )


class RouterClient(Protocol):
    """What `decide.py` depends on. Any provider satisfying this can be dropped in."""

    def route(self, system: str, user_block: str) -> tuple[RouterOutput, str]:
        """Return the decision and the id of the model that produced it."""
        ...

    def usage_summary(self) -> str: ...


class RateLimiter:
    """Throttle calls to a fixed rate across all worker threads.

    Added after a full run tripped the per-model quota: gemini-3.1-pro allows 25
    requests per minute, and 8 unpaced workers burned through that in seconds.
    53 of 110 messages fell back to the rule engine as a result -- the fallback
    worked, but half the run used the weaker engine, which is not what we want.

    Sliding window rather than fixed, so a burst at the end of one minute cannot
    be followed immediately by another at the start of the next.
    """

    def __init__(self, per_minute: int) -> None:
        self.per_minute = max(1, per_minute)
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._calls and now - self._calls[0] >= 60.0:
                    self._calls.popleft()
                if len(self._calls) < self.per_minute:
                    self._calls.append(now)
                    return
                wait = 60.0 - (now - self._calls[0]) + 0.05
            time.sleep(wait)


# --- OpenAI-compatible providers (OpenRouter, MiniMax direct, Groq, ...) ------


class OpenAICompatRouter:
    """Any endpoint speaking the OpenAI chat-completions API.

    Structured output uses `response_format: json_schema` with the schema derived
    from `RouterOutput`, the same shape verified against `minimax/minimax-m3`
    before this class was written.

    Note the schema is a *request* for conformance, not the hard guarantee the
    Gemini path gives. The response is therefore validated with Pydantic here and
    a failure is retried, rather than assumed to be well-formed.
    """

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        from openai import OpenAI  # imported lazily so the Gemini path needs no openai install

        self.settings = settings
        self.model = model or settings.compat_model
        self.usage = Usage()
        self._lock = threading.Lock()
        self._limiter = RateLimiter(settings.requests_per_minute)

        api_key = os.getenv(settings.compat_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"{settings.compat_key_env} is not set. Add it to "
                f"{settings.repo_root / '.env'}."
            )
        self._client = OpenAI(base_url=settings.compat_base_url, api_key=api_key, timeout=180.0)
        self._schema = {
            "name": "RouterOutput",
            "strict": True,
            "schema": RouterOutput.model_json_schema(),
        }

    @retry(
        retry=retry_if_exception(lambda e: "insufficient" not in str(e).lower()),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=45),
        reraise=True,
    )
    def _call(self, system: str, user_block: str) -> RouterOutput:
        self._limiter.acquire()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_block},
            ],
            response_format={"type": "json_schema", "json_schema": self._schema},
            max_tokens=1200,
        )
        content = response.choices[0].message.content or ""
        if not content.strip():
            raise ValueError("router returned an empty response")

        parsed = RouterOutput.model_validate_json(content)

        usage = response.usage
        with self._lock:
            self.usage.calls += 1
            self.usage.by_model[self.model] = self.usage.by_model.get(self.model, 0) + 1
            if usage:
                self.usage.input_tokens += usage.prompt_tokens or 0
                self.usage.output_tokens += usage.completion_tokens or 0
                # OpenRouter reports the charged amount directly, so the figure
                # is exact rather than derived from a rate table we maintain.
                exact = getattr(usage, "cost", None)
                if exact is None and isinstance(usage, dict):
                    exact = usage.get("cost")
                if exact is not None:
                    self.usage.cost_usd += float(exact)
                    self.usage.cost_is_exact = True
                else:
                    rate_in, rate_out = RATES.get(self.model, DEFAULT_RATE)
                    self.usage.cost_usd += (
                        (usage.prompt_tokens or 0) * rate_in
                        + (usage.completion_tokens or 0) * rate_out
                    ) / 1_000_000
        return parsed

    def route(self, system: str, user_block: str) -> tuple[RouterOutput, str]:
        try:
            return self._call(system, user_block), self.model
        except Exception as error:  # noqa: BLE001 - converted to a typed failure
            raise RouterCallFailed(f"{type(error).__name__}: {error}") from error

    def usage_summary(self) -> str:
        return self.usage.summary()


def build_router(settings: Settings, model: str | None = None) -> RouterClient:
    """Construct the client named by `settings.provider`."""
    if settings.provider == "gemini":
        from .gemini_client import GeminiRouter

        return GeminiRouter(settings, model=model)
    return OpenAICompatRouter(settings, model=model)
