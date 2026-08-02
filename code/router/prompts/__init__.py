"""Prompt assembly.

The system prompt is a markdown file rather than a Python string so it can be
read and reviewed as prose. The reason-code list is injected at build time from
`reasons.py` instead of being duplicated here, so the two cannot drift apart.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..reasons import REASON_TEMPLATES
from .few_shot import build_exemplar_block

PROMPT_DIR = Path(__file__).resolve().parent


def _reason_code_listing() -> str:
    """Render each code with its sentence, so the model sees what it is choosing."""
    lines = []
    for code, sentence in REASON_TEMPLATES.items():
        lines.append(f"- `{code}` — {sentence}")
    return "\n".join(lines)


@lru_cache(maxsize=1)
def system_prompt() -> str:
    template = (PROMPT_DIR / "system_router.md").read_text(encoding="utf-8")
    return template.replace("{reason_codes}", _reason_code_listing())


__all__ = ["system_prompt", "build_exemplar_block"]
