"""One message, end to end.

    media -> context -> retrieval -> model -> guardrails -> reason -> confidence

Every message takes this path. When the model call fails after retries, the rule
engine decides instead and the row is marked so it can be found later; the run
does not stop and no row is silently dropped.
"""

from __future__ import annotations

import logging

from .dataset import Corpus, Message
from .features import build_context
from .gemini_client import GeminiRouter, RouterCallFailed
from .guardrails import apply as apply_guardrails
from .prompts import build_exemplar_block, system_prompt
from .reasons import calibrate, render_reason
from .retrieval import format_evidence, select_cited
from .rule_engine import decide_by_rules
from .schema import DecisionRecord

logger = logging.getLogger(__name__)

STRONG_EVIDENCE_SCORE = 3.0


def decide_one(
    message: Message,
    corpus: Corpus,
    engagement,
    brands,
    retriever,
    router: GeminiRouter | None,
    media: dict | None = None,
    dnd_policy: str = "soft",
    exclude_exemplar: str | None = None,
) -> tuple[DecisionRecord, dict]:
    """Route one message. Returns the decision and a trace record."""
    context = build_context(
        message, corpus, engagement, brands, media=media or {}, retriever=retriever
    )

    rule_view = decide_by_rules(context, corpus)
    used_model = False
    failure: str | None = None
    served_by = ""
    proposal = rule_view

    if router is not None:
        exemplars = build_exemplar_block(corpus, exclude_id=exclude_exemplar)
        system = system_prompt()
        if exemplars:
            system = f"{system}\n\n{exemplars}"
        try:
            proposal, served_by = router.route(system, context.to_prompt_block())
            used_model = True
        except RouterCallFailed as error:
            failure = str(error)
            logger.error("routing model failed for %s, using rules: %s", message.message_id, error)

    guarded = apply_guardrails(context, proposal, corpus, dnd_policy=dnd_policy)
    final = guarded.output

    # Respect a deliberate abstention. The prompt tells the model to return an
    # empty list when none of the retrieved candidates actually relate to the
    # message -- the correct answer for a genuine first contact, and the labelled
    # answer on 2 of 30 samples. An earlier version wrote
    # `list(...) or select_cited(...)`, which treated that considered "none" as
    # "nothing supplied" and substituted a BM25 guess, so no row ever came out as
    # `none` and retrieval answered on half the output instead of the model.
    #
    # The fallback belongs only where no model opinion exists: the rule-engine
    # path, or a call that failed.
    if used_model:
        cited = list(final.evidence_message_ids)
    else:
        cited = select_cited(context.retrieved, final.reason_code)
    strong = bool(context.retrieved) and context.retrieved[0].score >= STRONG_EVIDENCE_SCORE

    # Rules and model agreeing is genuine corroboration; disagreement is a real
    # reason to be less certain, so it lowers confidence rather than being hidden.
    rules_agree = (not used_model) or (proposal.action == rule_view.action)

    confidence = calibrate(
        final.action,
        final.reason_code,
        has_evidence=bool(cited),
        strong_evidence=strong,
        media_unavailable=context.media_unavailable,
        rules_agree=rules_agree,
        risk_confirmed=context.risk.any_hard_signal,
        abstained=final.needs_review,
    )

    record = DecisionRecord(
        message_id=message.message_id,
        action=final.action,
        message_type=final.message_type,
        reason=render_reason(final.reason_code, final.action),
        confidence=confidence,
        evidence_message_ids=format_evidence(cited),
        reason_code=final.reason_code,
        rules_fired=guarded.fired,
        model_proposal=proposal.model_dump() if used_model else None,
        abstained=final.needs_review,
    )

    trace = {
        "message_id": message.message_id,
        "user_id": message.user_id,
        "conversation_type": message.conversation_type,
        "media_type": message.media_type or "text",
        "used_model": used_model,
        "served_by": served_by,
        "model_failure": failure,
        "risk_signals": context.risk.fired(),
        "risk_level": context.risk.level,
        "sender_stance": context.sender_engagement.stance,
        "engagement_grain": context.engagement_grain,
        "retrieved": [item.as_dict() for item in context.retrieved],
        "rule_engine": {
            "action": rule_view.action,
            "message_type": rule_view.message_type,
            "reason_code": rule_view.reason_code,
        },
        "model_proposal": proposal.model_dump() if used_model else None,
        "guardrails_fired": guarded.fired,
        "guardrails_repaired": guarded.repaired,
        "model_overruled": guarded.model_overruled,
        "rules_agree": rules_agree,
        "final": record.to_output_row(),
        "final_reason_code": record.reason_code,
        "context_block": context.to_prompt_block(),
    }

    return record, trace
