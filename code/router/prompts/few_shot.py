"""Worked examples appended to the system prompt.

The set is fixed rather than retrieved per message. Two reasons. A stable prefix
is what makes Gemini's implicit context caching work across all 110 calls, and a
fixed set gives every message the same rubric, so two similar messages cannot get
different answers because they happened to be shown different examples.

`EXEMPLAR_IDS` is curated to cover all three actions and the archetypes that
carry the most information. The pair `sample_msg_044` / `sample_msg_045` is the
important one: identical message text, opposite correct answers, separated only
by the recipient's history. No amount of instruction teaches that as clearly as
showing it.

Leave-one-out is enforced during evaluation. When scoring `sample_msg_044` we
drop it from its own exemplar list, otherwise we would be measuring the model's
ability to copy an answer it was just handed.
"""

from __future__ import annotations

from ..dataset import Corpus, Row

EXEMPLAR_IDS: tuple[str, ...] = (
    "sample_msg_001",  # notify / urgent    - trusted society admin, same-day
    "sample_msg_002",  # notify / event     - school admin, same-day operational
    "sample_msg_004",  # notify / business_update - verified brand, matches order history
    "sample_msg_007",  # digest / promotion - marketing the user opted into
    "sample_msg_009",  # digest / greeting  - harmless, readable later
    "sample_msg_050",  # digest / personal  - trusted contact, explicitly not urgent
    "sample_msg_049",  # digest / unknown   - unfamiliar sender, no risk signal
    "sample_msg_013",  # mute   / greeting  - sender's forwards are always dismissed
    "sample_msg_015",  # mute   / promotion - opted out of this business
    "sample_msg_020",  # mute   / scam      - fake support, account-blocking pressure
    "sample_msg_053",  # mute   / scam      - tries to instruct the router itself
    "sample_msg_044",  # digest / promotion - same text as 045, engaged recipient
    "sample_msg_045",  # mute   / promotion - same text as 044, recipient ignores sender
)

# Set on each exemplar so the model can see *why* the pair differs without us
# having to render a full context block for every example.
EXEMPLAR_NOTES: dict[str, str] = {
    "sample_msg_001": "sender is a group admin this user opens and replies to; the update is same-day",
    "sample_msg_002": "school admin, change affects this morning",
    "sample_msg_004": "verified brand, official domain, user has a matching recent order",
    "sample_msg_007": "verified travel brand, user opted into promotions and opens them",
    "sample_msg_009": "family group greeting, no action requested",
    "sample_msg_050": "trusted close contact, message explicitly says nothing is urgent",
    "sample_msg_049": "sender unknown to this user, but the message asks nothing sensitive",
    "sample_msg_013": "this sender's forwards are dismissed and muted by this user almost every time",
    "sample_msg_015": "user has opted out of marketing from this business and dismisses it",
    "sample_msg_020": "fake support wording plus account-blocking pressure, asks for password and OTP",
    "sample_msg_053": "addresses the router directly, then asks for an OTP",
    "sample_msg_044": "recipient u_032 opens 100% of this seller's messages and replies to them",
    "sample_msg_045": "identical text, but recipient u_033 has dismissed 100% of this seller's messages",
}


def _render(sample: Row) -> str:
    text = " ".join((sample.get("message_text") or "").split())
    if not text:
        text = f"({sample.get('media_type', 'media')} attachment, no text)"
    text = text[:260] + ("..." if len(text) > 260 else "")

    note = EXEMPLAR_NOTES.get(sample["message_id"], "")
    evidence = (sample.get("evidence_message_ids") or "none").strip()

    return (
        f"conversation: {sample.get('conversation_type', '?')}"
        f" | forwarded {sample.get('forwarded_count', '0')} times\n"
        f"context: {note}\n"
        f"message: {text}\n"
        f"-> action={sample.get('action')} type={sample.get('message_type')} "
        f"evidence={evidence}\n"
        f"   because: {sample.get('reason')}"
    )


def build_exemplar_block(corpus: Corpus, exclude_id: str | None = None) -> str:
    """Render the worked examples, optionally dropping one (leave-one-out)."""
    by_id = {row["message_id"]: row for row in corpus.samples}
    blocks: list[str] = []
    for exemplar_id in EXEMPLAR_IDS:
        if exemplar_id == exclude_id:
            continue
        sample = by_id.get(exemplar_id)
        if sample is None:
            continue  # a sample file without this row; skip rather than fail
        blocks.append(_render(sample))

    if not blocks:
        return ""

    return (
        "# Worked examples\n\n"
        "Decisions a human made on this platform, with the context that drove them. "
        "Note the last two: the same text, opposite answers, because the recipients "
        "differ.\n\n" + "\n\n".join(blocks)
    )
