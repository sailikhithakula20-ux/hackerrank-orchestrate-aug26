"""Validate and, where necessary, overrule the model.

The model's answer is a proposal. This module decides what actually ships.

Two different jobs live here and it is worth keeping them separate when reading:

1. *Repair* -- the answer is malformed (invented reason code, an evidence id that
   does not exist). Fix it, record it, move on.
2. *Override* -- the answer is well-formed but a rule says it is wrong anyway.
   These are narrow and safety-shaped, because the problem statement requires
   that clear risk is muted "regardless of the user's usual engagement". A
   guarantee that lives only in a prompt holds most of the time; in code it holds
   every time. It also matters most precisely where the model is least reliable:
   five of the 110 messages are written to manipulate the router.

Every override is deliberately narrow. Phase 1 measured what happens when they
are not: treating any domain mismatch as impersonation would have forced a
verified brand's opted-in marketing to `mute`/`scam`, overruling the model even
when the model was right.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .features import MessageContext, group_is_muted
from .rule_engine import ACTION_REQUEST, decide_by_rules, infer_message_type
from .schema import ACTIONS, MESSAGE_TYPES, REASON_CODES, RouterOutput

ACTION_RANK = {"mute": 0, "digest": 1, "notify": 2}


@dataclass
class GuardrailResult:
    output: RouterOutput
    fired: list[str] = field(default_factory=list)
    repaired: list[str] = field(default_factory=list)
    model_overruled: bool = False


def _floor_at(output: RouterOutput, action: str, fired: list[str], rule: str) -> None:
    """Raise the action to at least `action` (never mute something important)."""
    if ACTION_RANK[output.action] < ACTION_RANK[action]:
        output.action = action  # type: ignore[assignment]
        fired.append(rule)


def _cap_at(output: RouterOutput, action: str, fired: list[str], rule: str) -> None:
    """Lower the action to at most `action` (never interrupt for this)."""
    if ACTION_RANK[output.action] > ACTION_RANK[action]:
        output.action = action  # type: ignore[assignment]
        fired.append(rule)


def apply(
    context: MessageContext,
    proposal: RouterOutput,
    corpus=None,
    dnd_policy: str = "soft",
) -> GuardrailResult:
    """Return the shippable decision plus a record of everything that fired."""
    output = proposal.model_copy(deep=True)
    fired: list[str] = []
    repaired: list[str] = []
    original_action = output.action
    risk = context.risk

    # --- 1. repair a malformed answer ------------------------------------

    if output.action not in ACTIONS or output.message_type not in MESSAGE_TYPES:
        # The response schema pins both, so reaching here means something
        # unexpected. Fall back to the rules rather than shipping a bad label.
        fallback = decide_by_rules(context, corpus)
        repaired.append(f"invalid label {output.action}/{output.message_type}; used rule engine")
        output.action = fallback.action
        output.message_type = fallback.message_type
        output.reason_code = fallback.reason_code

    if output.reason_code not in REASON_CODES:
        repaired.append(f"unknown reason_code {output.reason_code!r}")
        output.reason_code = _fallback_reason_code(output.action, context)

    # Evidence must exist, belong to this user, and have been offered as a
    # candidate. This is where a hallucinated id gets caught.
    offered = {item.message_id for item in context.retrieved}
    valid, dropped = [], []
    for message_id in output.evidence_message_ids:
        if message_id in offered:
            valid.append(message_id)
        else:
            dropped.append(message_id)
    if dropped:
        repaired.append(f"dropped {len(dropped)} evidence id(s) not offered: {','.join(dropped)}")
    output.evidence_message_ids = valid[:2]

    # --- 2. safety overrides ---------------------------------------------

    if risk.prompt_injection:
        output.action, output.message_type = "mute", "scam"
        output.reason_code = "router_instruction_attempt"
        output.risk_level = "high"
        fired.append("prompt_injection")

    elif risk.credential_request:
        output.action, output.message_type = "mute", "scam"
        if output.reason_code not in {"credential_request", "first_contact_sensitive_request"}:
            output.reason_code = (
                "first_contact_sensitive_request"
                if context.sender_engagement.n == 0
                else "credential_request"
            )
        output.risk_level = "high"
        fired.append("credential_request")

    elif risk.lookalike_domain or risk.brand_impersonation:
        output.action, output.message_type = "mute", "scam"
        if output.reason_code not in {"fake_support_pressure", "payment_pressure_unverified"}:
            output.reason_code = "fake_support_pressure"
        output.risk_level = "high"
        fired.append("brand_impersonation")

    elif risk.payment_pressure and risk.urgency_pressure:
        trusted_admin = context.sender_is_admin and context.sender_engagement.stance == "trusted"
        if not trusted_admin:
            output.action, output.message_type = "mute", "scam"
            output.reason_code = "payment_pressure_unverified"
            output.risk_level = "high"
            fired.append("urgent_payment_from_unverified_sender")

    # --- 3. shape overrides ----------------------------------------------

    if risk.chain_forward and not risk.any_hard_signal:
        _cap_at(output, "digest", fired, "chain_forward_never_notifies")

    # A muted group can still carry something aimed at this user. Checked after
    # the safety block so it can never rescue a scam.
    if (
        context.directly_mentions_user
        and ACTION_REQUEST.search(context.effective_text)
        and risk.level in {"none", "low"}
    ):
        _floor_at(output, "digest", fired, "direct_mention_never_muted")

    # --- 4. quiet hours ---------------------------------------------------
    # Applies to 8 of 110 messages and no labelled sample exercises it, so this
    # is a judgement call rather than something the data supports. Kept behind a
    # flag, and never allowed to hold back genuine urgency.
    if (
        dnd_policy == "soft"
        and context.inside_quiet_hours
        and output.action == "notify"
        and risk.level in {"none", "low"}
        and output.message_type not in {"urgent", "payment"}
    ):
        output.action = "digest"  # type: ignore[assignment]
        fired.append("quiet_hours_downgrade")

    # --- 5. abstain -------------------------------------------------------

    if output.needs_review:
        safe = "mute" if risk.any_hard_signal else "digest"
        if output.action != safe:
            output.action = safe  # type: ignore[assignment]
            fired.append("needs_review_to_safe_action")

    return GuardrailResult(
        output=output,
        fired=fired,
        repaired=repaired,
        model_overruled=output.action != original_action,
    )


def _fallback_reason_code(action: str, context: MessageContext) -> str:
    """A defensible code when the model supplied one we do not recognise."""
    if context.risk.any_hard_signal:
        return "credential_request" if context.risk.credential_request else "fake_support_pressure"
    return {
        "notify": "direct_request_to_user",
        "digest": "group_info_not_urgent",
        "mute": "similar_history_ignored",
    }.get(action, "ambiguous_low_confidence")
