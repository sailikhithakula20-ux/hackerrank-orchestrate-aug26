"""Score the router against the 30 labelled samples.

The same pipeline that routes `messages.csv` routes `sample_messages.csv` here --
no evaluation-only shortcuts -- so a number produced by this file is a number the
real system can reproduce.

Two caveats worth stating up front, since they bound what these results mean.
Thirty rows is a small sample: one row is 3.3 percentage points, so differences
under ~7 points are noise. And the samples are the source of the reason bank and
the few-shot exemplars, which makes `reason_match_rate` partly self-referential;
read it as a consistency check, not as evidence of generalisation.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from router.dataset import Corpus, Message, Row
from router.decide import decide_one
from router.features import MessageContext, build_context
from router.reasons import calibrate, render_reason
from router.retrieval import Retriever, select_cited
from router.risk_rules import BrandIndex
from router.schema import DecisionRecord, RouterOutput
from router.sender_profile import EngagementIndex

import metrics

Engine = Callable[[MessageContext], RouterOutput]


@dataclass
class EvalRow:
    message_id: str
    conversation_type: str
    media_type: str
    risk_level: str
    true_action: str
    true_type: str
    true_reason: str
    true_evidence: list[str]
    pred_action: str
    pred_type: str
    pred_reason: str
    pred_reason_code: str
    pred_evidence: list[str]
    pred_confidence: float
    signals: list[str]
    text: str

    @property
    def action_ok(self) -> bool:
        return self.pred_action == self.true_action

    @property
    def type_ok(self) -> bool:
        return self.pred_type == self.true_type


def parse_evidence(raw: str) -> list[str]:
    raw = (raw or "").strip()
    if not raw or raw.lower() == "none":
        return []
    return [part.strip() for part in raw.split(";") if part.strip()]


def run_evaluation(
    corpus: Corpus,
    engagement: EngagementIndex,
    brands: BrandIndex,
    engine: Engine,
    media_lookup: Callable[[Message], dict] | None = None,
    retriever: Retriever | None = None,
) -> list[EvalRow]:
    rows: list[EvalRow] = []

    for sample in corpus.samples:
        message = Message.from_row(sample)
        media = media_lookup(message) if media_lookup else {}
        context = build_context(
            message, corpus, engagement, brands, media, retriever=retriever
        )

        decision = engine(context)

        # The rule engine cites nothing itself, so evidence selection happens
        # here from what retrieval found. A model-backed engine (phase 4) will
        # name its own ids and those are validated instead.
        cited = list(decision.evidence_message_ids) or select_cited(
            context.retrieved, decision.reason_code
        )
        strong = bool(context.retrieved) and context.retrieved[0].score >= 3.0

        reason = render_reason(decision.reason_code, decision.action)
        confidence = calibrate(
            decision.action,
            decision.reason_code,
            has_evidence=bool(cited),
            strong_evidence=strong,
            media_unavailable=context.media_unavailable,
            risk_confirmed=context.risk.any_hard_signal,
            abstained=decision.needs_review,
        )

        rows.append(
            EvalRow(
                message_id=message.message_id,
                conversation_type=message.conversation_type,
                media_type=message.media_type or "text",
                risk_level=context.risk.level,
                true_action=(sample.get("action") or "").strip(),
                true_type=(sample.get("message_type") or "").strip(),
                true_reason=(sample.get("reason") or "").strip(),
                true_evidence=parse_evidence(sample.get("evidence_message_ids", "")),
                pred_action=decision.action,
                pred_type=decision.message_type,
                pred_reason=reason,
                pred_reason_code=decision.reason_code,
                pred_evidence=cited,
                pred_confidence=confidence,
                signals=list(decision.key_signals),
                text=" ".join((message.message_text or "").split())[:160],
            )
        )

    return rows


def run_pipeline_evaluation(
    corpus: Corpus,
    engagement: EngagementIndex,
    brands: BrandIndex,
    router,
    retriever: Retriever | None = None,
    media_lookup: Callable[[Message], dict] | None = None,
    dnd_policy: str = "soft",
    max_workers: int = 8,
) -> tuple[list[EvalRow], list[dict]]:
    """Score the full pipeline, model included.

    Leave-one-out matters here. Several labelled samples are also worked examples
    in the prompt, so each sample is excluded from its own exemplar list --
    otherwise we would be measuring the model's ability to copy back an answer we
    had just shown it.
    """

    def route(sample: Row) -> tuple[Row, DecisionRecord, dict]:
        message = Message.from_row(sample)
        record, trace = decide_one(
            message,
            corpus,
            engagement,
            brands,
            retriever,
            router,
            media=media_lookup(message) if media_lookup else {},
            dnd_policy=dnd_policy,
            exclude_exemplar=message.message_id,
        )
        return sample, record, trace

    if router is None:
        results = [route(sample) for sample in corpus.samples]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(route, corpus.samples))

    rows: list[EvalRow] = []
    traces: list[dict] = []
    for sample, record, trace in results:
        traces.append(trace)
        rows.append(
            EvalRow(
                message_id=record.message_id,
                conversation_type=sample.get("conversation_type", ""),
                media_type=sample.get("media_type") or "text",
                risk_level=trace.get("risk_level", ""),
                true_action=(sample.get("action") or "").strip(),
                true_type=(sample.get("message_type") or "").strip(),
                true_reason=(sample.get("reason") or "").strip(),
                true_evidence=parse_evidence(sample.get("evidence_message_ids", "")),
                pred_action=record.action,
                pred_type=record.message_type,
                pred_reason=record.reason,
                pred_reason_code=record.reason_code,
                pred_evidence=parse_evidence(record.evidence_message_ids),
                pred_confidence=record.confidence,
                signals=list((record.model_proposal or {}).get("key_signals", []))
                or record.rules_fired,
                text=" ".join((sample.get("message_text") or "").split())[:160],
            )
        )
    return rows, traces


def summarise(rows: list[EvalRow]) -> dict:
    pred_actions = [r.pred_action for r in rows]
    true_actions = [r.true_action for r in rows]
    pred_types = [r.pred_type for r in rows]
    true_types = [r.true_type for r in rows]

    correct = [r.action_ok for r in rows]
    confidences = [r.pred_confidence for r in rows]
    ece, reliability = metrics.expected_calibration_error(confidences, correct)

    return {
        "n": len(rows),
        "action_accuracy": metrics.accuracy(pred_actions, true_actions),
        "type_accuracy": metrics.accuracy(pred_types, true_types),
        "joint_accuracy": metrics.joint_accuracy(
            list(zip(pred_actions, pred_types)), list(zip(true_actions, true_types))
        ),
        "action_macro_f1": metrics.macro_f1(pred_actions, true_actions),
        "type_macro_f1": metrics.macro_f1(pred_types, true_types),
        "action_confusion": metrics.confusion(pred_actions, true_actions),
        "type_per_class": metrics.per_class_f1(pred_types, true_types),
        "reason_match_rate": sum(1 for r in rows if r.pred_reason == r.true_reason) / max(len(rows), 1),
        "evidence": metrics.evidence_scores(
            [r.pred_evidence for r in rows], [r.true_evidence for r in rows]
        ),
        "brier": metrics.brier_score(confidences, correct),
        "ece": ece,
        "reliability": reliability,
        "slices": {
            key: metrics.slice_accuracy([r.__dict__ for r in rows], key)
            for key in ("conversation_type", "media_type", "risk_level")
        },
    }


def print_report(summary: dict, label: str = "") -> None:
    header = f"evaluation on {summary['n']} labelled samples"
    if label:
        header += f"  [{label}]"
    print(header)
    print("=" * len(header))
    print(f"  action accuracy    {summary['action_accuracy']:.1%}")
    print(f"  type accuracy      {summary['type_accuracy']:.1%}")
    print(f"  joint accuracy     {summary['joint_accuracy']:.1%}")
    print(f"  action macro-F1    {summary['action_macro_f1']:.3f}")
    print(f"  type macro-F1      {summary['type_macro_f1']:.3f}")
    print(f"  reason match       {summary['reason_match_rate']:.1%}")
    evidence = summary["evidence"]
    print(
        f"  evidence           hit {evidence['hit_rate']:.1%}  exact {evidence['exact']:.1%}"
        f"  P {evidence['precision']:.2f} R {evidence['recall']:.2f}"
    )
    print(f"  brier / ece        {summary['brier']:.3f} / {summary['ece']:.3f}")

    print("\n  action confusion")
    print(
        "    "
        + metrics.format_confusion(
            summary["action_confusion"], ["notify", "digest", "mute"]
        ).replace("\n", "\n    ")
    )

    for key, results in summary["slices"].items():
        print(f"\n  by {key}")
        for result in results:
            print(
                f"    {result.name:12s} n={result.n:2d}  "
                f"action {result.action_accuracy:5.1%}  type {result.type_accuracy:5.1%}"
            )


def write_errors(rows: list[EvalRow], path: Path) -> int:
    """Dump every miss with enough context to debug it. Returns the count."""
    misses = [r for r in rows if not r.action_ok or not r.type_ok]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "message_id", "conversation_type", "media_type", "risk_level",
                "true_action", "pred_action", "action_ok",
                "true_type", "pred_type", "type_ok",
                "pred_reason_code", "confidence", "signals",
                "true_reason", "pred_reason", "text",
            ]
        )
        for row in misses:
            writer.writerow(
                [
                    row.message_id, row.conversation_type, row.media_type, row.risk_level,
                    row.true_action, row.pred_action, row.action_ok,
                    row.true_type, row.pred_type, row.type_ok,
                    row.pred_reason_code, f"{row.pred_confidence:.2f}", " | ".join(row.signals),
                    row.true_reason, row.pred_reason, row.text,
                ]
            )
    return len(misses)
