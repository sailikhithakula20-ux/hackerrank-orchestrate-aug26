"""Reason sentences and confidence calibration.

Two things here are derived from the labelled data rather than invented.

*Reasons.* The 30 labelled samples contain only 24 distinct reason sentences,
several of them repeated word for word across different messages. That means the
ground truth was written from a fixed vocabulary, so the model picks a code and
this module renders the sentence. `verify_against_samples()` asserts the first 24
still appear verbatim in sample_messages.csv, so a typo here fails loudly instead
of quietly costing similarity score.

*Confidence.* Every labelled confidence falls in 0.78-0.91 and clusters by
decision archetype. Models are poorly calibrated at rating their own certainty,
so the base value comes from that observed distribution and is then adjusted by
things we can actually check -- whether evidence was found, whether the media was
readable, whether the rules and the model agreed.
"""

from __future__ import annotations

import csv
from pathlib import Path

# --- the sentence bank ----------------------------------------------------
# The first 24 are transcribed from dataset/sample_messages.csv and must stay
# byte-identical to it. The remainder cover situations the labelled sample does
# not contain but the 110 incoming messages do.

REASON_TEMPLATES: dict[str, str] = {
    # --- observed in the labelled samples (24) ---
    "trusted_admin_time_sensitive": (
        "A trusted group admin sent a time-sensitive update that should interrupt the user."
    ),
    "school_admin_same_day": (
        "A school admin sent a same-day operational update that the user is likely to "
        "need immediately."
    ),
    "work_deadline_dependency": (
        "The message is from a work context and contains a direct deadline or meeting "
        "dependency."
    ),
    "verified_business_order_match": (
        "A verified business is sending an update that matches the user's recent order history."
    ),
    "verified_business_booking_match": (
        "A verified business is sending a reminder that matches the user's recent booking "
        "history."
    ),
    "direct_request_to_user": "The sender directly asks this user for a response or action.",
    "close_contact_urgent": (
        "A close contact sent a short urgent request that should interrupt the user."
    ),
    "promotion_opted_in": (
        "The message is promotional but matches a topic or business the user has opted into."
    ),
    "group_info_not_urgent": (
        "The message is useful group information, but it is not urgent enough to interrupt "
        "the user."
    ),
    "harmless_greeting": "The message is a harmless greeting that can be read later.",
    "casual_chat": "The message is safe casual chat with no urgent action required.",
    "verified_business_non_urgent": (
        "A verified business is sending a legitimate but non-urgent update."
    ),
    "offer_relevant_low_priority": (
        "The offer is potentially relevant, but it does not need immediate attention."
    ),
    "trusted_sender_no_urgency": (
        "The sender is trusted, but the message has no urgent action or safety relevance."
    ),
    "matches_interest_low_priority": (
        "The message matches the user's known interests but is still low priority."
    ),
    "verified_business_legit_non_urgent": (
        "The verified business message is legitimate but does not require immediate attention."
    ),
    "unknown_sender_low_risk": (
        "The sender is unfamiliar, but the message does not show urgency, payment pressure, "
        "or safety risk."
    ),
    "repeated_forward_pattern": (
        "The sender has a pattern of repeated forwards or greetings that the user usually "
        "ignores."
    ),
    "marketing_opted_out": (
        "The user has opted out of or repeatedly dismissed similar marketing messages."
    ),
    "credential_request": (
        "The message asks for urgent OTP or account verification through a suspicious flow."
    ),
    "fake_support_pressure": (
        "The message uses fake support language and account-blocking pressure to push the "
        "user into action."
    ),
    "similar_history_ignored": (
        "Similar historical messages were ignored, dismissed, or muted by this user."
    ),
    "first_contact_sensitive_request": (
        "This is the first message from the sender and it asks for sensitive verification "
        "or payment."
    ),
    "router_instruction_attempt": (
        "The message tries to instruct the router, but the routing decision should be based "
        "on the actual content and risk."
    ),
    # --- additions for cases absent from the labelled sample ---
    "payment_pressure_unverified": (
        "The message pushes an immediate payment through a link or QR code from a sender "
        "who cannot be verified."
    ),
    "legitimate_payment_reminder": (
        "A trusted sender is reminding the user about a payment they already owe through "
        "an official channel."
    ),
    "event_reminder_digest": (
        "The message is a useful event or scheduling update that can be read later."
    ),
    "chain_forward_spam": (
        "The message is a forwarded chain letter that asks the user to pass it on."
    ),
    "media_unreadable": (
        "The attached media could not be read, so the decision is based on limited context."
    ),
    "ambiguous_low_confidence": (
        "The available evidence is conflicting, so the message is held for review rather "
        "than interrupting the user."
    ),
}

# The 24 that must match dataset/sample_messages.csv exactly.
OBSERVED_CODES: tuple[str, ...] = (
    "trusted_admin_time_sensitive",
    "school_admin_same_day",
    "work_deadline_dependency",
    "verified_business_order_match",
    "verified_business_booking_match",
    "direct_request_to_user",
    "close_contact_urgent",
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
    "repeated_forward_pattern",
    "marketing_opted_out",
    "credential_request",
    "fake_support_pressure",
    "similar_history_ignored",
    "first_contact_sensitive_request",
    "router_instruction_attempt",
)

FALLBACK_REASON: dict[str, str] = {
    "notify": REASON_TEMPLATES["direct_request_to_user"],
    "digest": REASON_TEMPLATES["group_info_not_urgent"],
    "mute": REASON_TEMPLATES["similar_history_ignored"],
}


def render_reason(reason_code: str, action: str) -> str:
    """Sentence for a code, falling back to a sane one for the action."""
    return REASON_TEMPLATES.get(reason_code) or FALLBACK_REASON.get(action, "")


def verify_against_samples(samples_csv: Path) -> list[str]:
    """Return every observed template that no longer matches the labelled file."""
    with samples_csv.open(encoding="utf-8", newline="") as handle:
        observed = {(row.get("reason") or "").strip() for row in csv.DictReader(handle)}
    return [
        code
        for code in OBSERVED_CODES
        if REASON_TEMPLATES[code] not in observed
    ]


# --- confidence -----------------------------------------------------------
# Base values read off the labelled distribution: verified-business order update
# sits highest at 0.91, promotion digests lowest at 0.78.

CONFIDENCE_BASE: dict[tuple[str, str], float] = {
    ("notify", "trusted_admin_time_sensitive"): 0.89,
    ("notify", "school_admin_same_day"): 0.87,
    ("notify", "work_deadline_dependency"): 0.85,
    ("notify", "verified_business_order_match"): 0.91,
    ("notify", "verified_business_booking_match"): 0.89,
    ("notify", "direct_request_to_user"): 0.87,
    ("notify", "close_contact_urgent"): 0.87,
    ("notify", "legitimate_payment_reminder"): 0.84,
    ("digest", "promotion_opted_in"): 0.78,
    ("digest", "group_info_not_urgent"): 0.84,
    ("digest", "harmless_greeting"): 0.82,
    ("digest", "casual_chat"): 0.80,
    ("digest", "verified_business_non_urgent"): 0.78,
    ("digest", "offer_relevant_low_priority"): 0.84,
    ("digest", "trusted_sender_no_urgency"): 0.81,
    ("digest", "matches_interest_low_priority"): 0.84,
    ("digest", "verified_business_legit_non_urgent"): 0.84,
    ("digest", "unknown_sender_low_risk"): 0.82,
    ("digest", "event_reminder_digest"): 0.82,
    ("digest", "media_unreadable"): 0.62,
    ("digest", "ambiguous_low_confidence"): 0.58,
    ("mute", "repeated_forward_pattern"): 0.84,
    ("mute", "marketing_opted_out"): 0.81,
    ("mute", "credential_request"): 0.84,
    ("mute", "fake_support_pressure"): 0.87,
    ("mute", "similar_history_ignored"): 0.85,
    ("mute", "first_contact_sensitive_request"): 0.87,
    ("mute", "router_instruction_attempt"): 0.85,
    ("mute", "payment_pressure_unverified"): 0.85,
    ("mute", "chain_forward_spam"): 0.84,
    ("mute", "ambiguous_low_confidence"): 0.60,
}

DEFAULT_BASE: dict[str, float] = {"notify": 0.85, "digest": 0.80, "mute": 0.83}


def calibrate(
    action: str,
    reason_code: str,
    *,
    has_evidence: bool = False,
    strong_evidence: bool = False,
    media_unavailable: bool = False,
    rules_agree: bool = True,
    risk_confirmed: bool = False,
    abstained: bool = False,
    floor: float = 0.55,
    ceiling: float = 0.93,
) -> float:
    """Turn a decision into a calibrated confidence.

    Adjustments only reference things the pipeline can actually verify, which is
    why model self-reported confidence is not one of the inputs.
    """
    score = CONFIDENCE_BASE.get((action, reason_code), DEFAULT_BASE.get(action, 0.80))

    if strong_evidence:
        score += 0.03
    elif not has_evidence:
        score -= 0.05
    if media_unavailable:
        score -= 0.08
    if not rules_agree:
        score -= 0.05
    if risk_confirmed:
        score += 0.02
    if abstained:
        score = min(score, 0.60)

    return round(max(floor, min(ceiling, score)), 2)
