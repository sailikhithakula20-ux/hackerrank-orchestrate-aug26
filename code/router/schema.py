"""The output contract.

`ACTIONS` and `MESSAGE_TYPES` are copied verbatim from problem_statement.md and
are the only values allowed in output.csv. `REASON_CODES` is our own vocabulary:
the model picks a code, and reasons.py renders the canonical sentence for it.

Design note on enforcement strength. `action` and `message_type` are pinned with
`Literal`, so the Gemini response schema rejects anything outside the spec before
we ever see it. `reason_code` is deliberately a plain string: we want to *observe*
the model inventing codes rather than silently prevent it, because that is a
signal the prompt or the code list needs work. guardrails.py repairs and logs it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --- values fixed by problem_statement.md ---------------------------------

Action = Literal["notify", "digest", "mute"]

MessageType = Literal[
    "personal",
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
]

ACTIONS: frozenset[str] = frozenset({"notify", "digest", "mute"})

MESSAGE_TYPES: frozenset[str] = frozenset(
    {
        "personal",
        "urgent",
        "event",
        "payment",
        "business_update",
        "promotion",
        "greeting",
        "forward",
        "spam",
        "scam",
        "unknown",
    }
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
)

# --- our reason vocabulary ------------------------------------------------
# The first 24 correspond 1:1 to the distinct reason sentences observed in
# dataset/sample_messages.csv. The remainder cover situations the labelled
# sample does not contain but the 110 incoming messages do. reasons.py holds
# the sentence for each and asserts the first 24 match the samples verbatim.

REASON_CODES: frozenset[str] = frozenset(
    {
        # notify
        "trusted_admin_time_sensitive",
        "school_admin_same_day",
        "work_deadline_dependency",
        "verified_business_order_match",
        "verified_business_booking_match",
        "direct_request_to_user",
        "close_contact_urgent",
        # digest
        "promotion_opted_in",
        "group_info_not_urgent",
        "harmless_greeting",
        "casual_chat",
        "verified_business_non_urgent",
        "offer_relevant_low_priority",
        "trusted_sender_no_urgency",
        "matches_interest_low_priority",
        "verified_business_legit_non_urgent",
        "unknown_sender_low_risk",
        # mute
        "repeated_forward_pattern",
        "marketing_opted_out",
        "credential_request",
        "fake_support_pressure",
        "similar_history_ignored",
        "first_contact_sensitive_request",
        "router_instruction_attempt",
        # additions for cases absent from the labelled sample
        "payment_pressure_unverified",
        "legitimate_payment_reminder",
        "event_reminder_digest",
        "chain_forward_spam",
        "media_unreadable",
        "ambiguous_low_confidence",
    }
)


class RouterOutput(BaseModel):
    """What the model returns for one message. Passed to Gemini as response_schema."""

    action: Action = Field(description="Routing decision for this user.")
    message_type: MessageType = Field(description="Best-fit category for the message.")
    reason_code: str = Field(
        description="One code from the supplied reason-code list. Do not invent codes."
    )
    risk_level: Literal["none", "low", "medium", "high"] = Field(
        description="Safety risk this message poses to the user."
    )
    evidence_message_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Message ids from the supplied candidate evidence that support this "
            "decision. Empty list if none of the candidates are relevant."
        ),
    )
    confidence_raw: float = Field(
        ge=0.0, le=1.0, description="How certain you are, before calibration."
    )
    key_signals: list[str] = Field(
        min_length=2,
        max_length=4,
        description=(
            "2-4 short phrases naming the specific facts that drove the decision, "
            "quoting numbers from the context where they apply "
            "(e.g. 'user dismissed 100% of this sender's last 7 messages'). "
            "Required: never return an empty list."
        ),
    )
    needs_review: bool = Field(
        default=False,
        description=(
            "True when the evidence is genuinely ambiguous or conflicting and a "
            "human should look. Prefer this over guessing."
        ),
    )


class DecisionRecord(BaseModel):
    """One fully-resolved decision: the model's proposal plus what code did to it."""

    message_id: str
    action: str
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: str  # semicolon-joined, or "none"

    reason_code: str = ""
    rules_fired: list[str] = Field(default_factory=list)
    model_proposal: dict | None = None
    abstained: bool = False

    def to_output_row(self) -> dict[str, str]:
        """Project down to exactly the six columns output.csv allows."""
        return {
            "message_id": self.message_id,
            "action": self.action,
            "message_type": self.message_type,
            "reason": self.reason,
            "confidence": f"{self.confidence:.2f}",
            "evidence_message_ids": self.evidence_message_ids,
        }
