"""Decide a message without a model.

Three jobs: a measurable baseline (how far does structure alone get us?), the

fallback when the model errors or returns something unusable, and the `--no-llm`

arm of the ablation so we can say what the model is actually worth.

Rules are ordered and the first match wins. Safety rules come first, on purpose:

engagement tells us what is *useful*, and that is a different question from what

is *safe*. u_009 opens 83% of u_050's messages, and u_050 sends wallet-KYC

phishing -- so an engagement-led ordering would notify a scam.

"""

from __future__ import annotations

import re

from .features import MessageContext, group_is_muted, promotions_unwanted

from .schema import RouterOutput

GREETING = re.compile(
    r"\b(good\s+morning|good\s+night|good\s+evening|shubh|blessing|stay\s+positive|"

    r"have\s+a\s+(?:good|blessed|peaceful)\s+day)\b",
    re.IGNORECASE,

)

PROMOTIONAL = re.compile(
    r"\b(off\b|discount|offer|sale|deal|coupon|cashback|\d+%|limited\s+time|shop\s+now|"

    r"unsubscribe|book\s+now|starting\s+at|price|selling|for\s+sale)\b",
    re.IGNORECASE,

)

PAYMENT_WORDS = re.compile(
    r"\b(payment|pay|due|invoice|bill|fee|maintenance|receipt|refund|statement)\b",
    re.IGNORECASE,

)

EVENT_WORDS = re.compile(
    r"\b(meeting|schedule|scheduled|appointment|circular|trip|event|class|practice|"

    r"registration|form|potluck|sync|review|deadline|reminder|timing|bus|pickup)\b",
    re.IGNORECASE,

)

ACTION_REQUEST = re.compile(
    r"\b(can you|could you|please\s+(?:send|confirm|check|join|call|reply|share)|"

    r"need your|are you|let me know|confirm if|call me|pls\s+(?:send|confirm|reply))\b",
    re.IGNORECASE,

)

TIME_SENSITIVE = re.compile(
    r"\b(today|tonight|now|in \d+ (?:mins|minutes)|this evening|by \d|before \d|"

    r"right now|immediately|urgent)\b",
    re.IGNORECASE,

)

# Unambiguous marketing intent -- these never appear in a genuine order update.

MARKETING_INTENT = re.compile(
    r"(?:\d+%\s*off|\b(?:discount|coupon|cashback|selling|deal|sale)\b|"
    r"\bwelcome offer\b|\blimited (?:time|period)\b|\buse code\b|"
    r"\bpromo code\b|\bfor sale\b|\bshop the collection\b|"
    r"\bunsubscribe\b|\breply stop\b|\boffer (?:available|ends)\b|"
    r"\btap below to (?:view|shop)\b)",
    re.IGNORECASE,
)

TRANSACTIONAL = re.compile(
    r"\b(order|delivery|shipped|packed|booking|appointment|ticket|refund|statement|"

    r"reservation|pickup|dispatched|out for delivery)\b",
    re.IGNORECASE,

)

def infer_message_type(context: MessageContext) -> str:

    """Best-fit category, used when a rule does not pin one itself."""

    risk = context.risk

    text = context.effective_text

    if risk.any_hard_signal:

        return "scam"

    if risk.chain_forward:

        return "forward"

    if context.sender_engagement.stance == "reported":

        return "spam"

    if GREETING.search(text) and len(text) < 400:

        return "greeting"

    # Marketing language wins over transactional nouns. A "50% off, place your

    # first order" blast contains the word "order" but is a promotion, not an

    # order update -- checking TRANSACTIONAL first mislabelled sample_msg_015.

    marketing = bool(MARKETING_INTENT.search(text))

    if context.message.conversation_type == "business":

        if marketing:

            return "promotion"

        if TRANSACTIONAL.search(text):

            return "business_update"

        if PAYMENT_WORDS.search(text):

            return "payment"

        return "business_update"

    if marketing or (PROMOTIONAL.search(text) and not ACTION_REQUEST.search(text)):

        return "promotion"

    if PAYMENT_WORDS.search(text):

        return "payment"

    if EVENT_WORDS.search(text):

        return "event"

    if context.message.conversation_type in {"personal", "group"}:

        if TIME_SENSITIVE.search(text) and ACTION_REQUEST.search(text):

            return "urgent"

        return "personal"

    return "unknown"

def _out(
    action: str,
    message_type: str,
    reason_code: str,
    risk_level: str,
    confidence: float,
    *,
    signals: list[str] | None = None,
    needs_review: bool = False,

) -> RouterOutput:

    # `key_signals` now requires at least two entries so no answer can omit
    # its reasoning. The rule engine builds RouterOutput directly and is held
    # to the same contract; most rules cite one fact, so the rule that fired is
    # appended as the second -- for a rule decision that genuinely is a reason.
    key_signals = list(signals or [])
    if len(key_signals) < 2:
        key_signals.append(f"deterministic rule: {reason_code}")

    return RouterOutput(
        action=action,  # type: ignore[arg-type]

        message_type=message_type,  # type: ignore[arg-type]

        reason_code=reason_code,
        risk_level=risk_level,  # type: ignore[arg-type]

        evidence_message_ids=[],
        confidence_raw=confidence,
        key_signals=key_signals[:4],
        needs_review=needs_review,
    )

def decide_by_rules(context: MessageContext, corpus=None) -> RouterOutput:

    """Ordered rules; first match wins."""

    message = context.message

    risk = context.risk

    engagement = context.sender_engagement

    text = context.effective_text

    # --- 1. safety, ahead of everything else -----------------------------

    if risk.prompt_injection:

        return _out("mute", "scam", "router_instruction_attempt", "high", 0.85,
                    signals=["message contains instructions aimed at the router"])

    if risk.credential_request:

        first_contact = engagement.n == 0

        code = "first_contact_sensitive_request" if first_contact else "credential_request"

        return _out("mute", "scam", code, "high", 0.85,
                    signals=["asks the user for a credential or one-time code"])

    if risk.lookalike_domain or risk.brand_impersonation:

        return _out("mute", "scam", "fake_support_pressure", "high", 0.85,
                    signals=risk.notes[:2] or ["sender domain does not match the brand"])

    if risk.payment_pressure and not (context.sender_is_admin and engagement.stance == "trusted"):

        if risk.urgency_pressure or message.forwarded_count >= 2 or engagement.n == 0:

            return _out("mute", "scam", "payment_pressure_unverified", "high", 0.84,
                        signals=["urgent payment demand from a sender we cannot verify"])

    # --- 2. known-bad senders --------------------------------------------

    # A poor global reputation is not enough on its own. sample_msg_049 is a

    # benign "did you leave this behind?" note from a sender who is reported by

    # other people but has never messaged this user; ground truth is digest.

    # Reputation suppresses when it is *this user's* experience, or when the

    # content itself carries a signal.

    if engagement.reliable and engagement.stance == "reported":

        content_is_risky = risk.level in {"medium", "high"} or bool(MARKETING_INTENT.search(text))

        if context.engagement_grain == "per_recipient" or content_is_risky:

            return _out("mute", "spam", "similar_history_ignored", "medium", 0.84,
                        signals=[f"this sender is reported {engagement.report_rate:.0%} of the time"])

    if risk.chain_forward:

        return _out("mute", "forward", "repeated_forward_pattern", "low", 0.84,
                    signals=[f"chain forward, hop count {message.forwarded_count}"])

    # --- 3. protect direct asks before any muting on engagement ----------

    # A muted group can still carry an urgent direct mention; the problem

    # statement calls this out explicitly.

    direct_ask = context.directly_mentions_user and bool(ACTION_REQUEST.search(text))

    if direct_ask and risk.level in {"none", "low"}:

        urgent = bool(TIME_SENSITIVE.search(text))

        return _out(
            "notify",

            "urgent" if urgent else "personal",

            "direct_request_to_user",
            risk.level,

            0.87,
            signals=["the message names this user and asks them for something"],
        )

    # --- 4. unwanted marketing -------------------------------------------

    if message.conversation_type == "business" and corpus is not None:

        # A bank's anti-fraud advisory usually carries a "tap below to view"
        # call to action, which reads as marketing to a keyword matcher. It is
        # a service message, not promotion, so it must not be suppressed here.
        promotional = bool(MARKETING_INTENT.search(text)) and not risk.security_advisory

        if promotional and promotions_unwanted(message, corpus):

            return _out("mute", "promotion", "marketing_opted_out", "low", 0.81,
                        signals=["user has opted out of promotions from this business"])

    # --- 5. engagement-driven suppression --------------------------------

    if engagement.reliable and engagement.stance == "ignored":

        return _out("mute", infer_message_type(context), "similar_history_ignored", risk.level, 0.85,
                    signals=[f"this user dismisses {engagement.dismiss_rate:.0%} of this sender"])

    if corpus is not None and group_is_muted(message, corpus) and not context.directly_mentions_user:

        return _out("digest", infer_message_type(context), "group_info_not_urgent", risk.level, 0.82,
                    signals=["user has muted this group and is not mentioned"])

    # --- 6. reasons to interrupt -----------------------------------------

    time_sensitive = bool(TIME_SENSITIVE.search(text))

    if context.sender_is_admin and time_sensitive and engagement.stance in {"trusted", "read_not_replied"}:

        group_type = (context.channel_label or "").lower()

        if "school" in group_type:

            code, message_type = "school_admin_same_day", "event"

        else:

            code, message_type = "trusted_admin_time_sensitive", "urgent"

        return _out("notify", message_type, code, risk.level, 0.88,
                    signals=["trusted admin, same-day operational update"])

    if message.conversation_type == "group" and engagement.stance == "trusted" and time_sensitive:

        if "coworker" in (context.channel_label or "").lower():

            return _out("notify", "urgent", "work_deadline_dependency", risk.level, 0.85,
                        signals=["work channel with a deadline"])

    if (
        message.conversation_type == "personal"

        and engagement.stance == "trusted"

        and time_sensitive

        and ACTION_REQUEST.search(text)

    ):

        return _out("notify", "urgent", "close_contact_urgent", risk.level, 0.87,
                    signals=["trusted close contact with an immediate request"])

    if message.conversation_type == "business" and corpus is not None:

        business = corpus.business(message.business_id)

        relationship = corpus.relationship(message.user_id, message.business_id)

        verified = (business.get("verified") or "") == "1"

        if verified and relationship and TRANSACTIONAL.search(text):

            reason = (
                "verified_business_booking_match"

                if re.search(r"booking|appointment|reservation", text, re.IGNORECASE)

                else "verified_business_order_match"

            )

            return _out("notify", "business_update", reason, "none", 0.90,
                        signals=["verified business update matching this user's activity"])

    # --- 7. default: safe but not worth interrupting ----------------------

    message_type = infer_message_type(context)

    code = {

        "greeting": "harmless_greeting",

        "promotion": "offer_relevant_low_priority",

        "event": "event_reminder_digest",

        "business_update": "verified_business_legit_non_urgent",

        "personal": "casual_chat",

    }.get(message_type, "group_info_not_urgent")

    if engagement.n == 0 and message.conversation_type == "personal":

        code = "unknown_sender_low_risk"

    return _out("digest", message_type, code, risk.level, 0.80,
                signals=["no urgency or safety signal found"])
