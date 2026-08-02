"""Evaluation entry point.

    python code/evaluation/main.py evaluate --no-llm    # rule baseline
    python code/evaluation/main.py evaluate             # full pipeline (phase 4+)

Later phases add: consistency, ablate, compare, judge.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # metrics, evaluate
sys.path.insert(0, str(HERE.parent))   # router package

from router.config import Settings  # noqa: E402
from router.dataset import load_all  # noqa: E402
from router.llm_client import build_router  # noqa: E402
from router.media import MediaExtractor  # noqa: E402
from router.reasons import verify_against_samples  # noqa: E402
from router.risk_rules import BrandIndex  # noqa: E402
from router.retrieval import Retriever  # noqa: E402
from router.rule_engine import decide_by_rules  # noqa: E402
from router.sender_profile import build_engagement_index  # noqa: E402

import consistency as consistency_audit  # noqa: E402
import evaluate as evaluation  # noqa: E402


def cmd_evaluate(args: argparse.Namespace) -> int:
    settings = Settings.load(provider=getattr(args, 'provider', None))
    settings.ensure_dirs()
    corpus = load_all(settings)

    drifted = verify_against_samples(settings.samples_csv)
    if drifted:
        print(
            f"WARNING: {len(drifted)} reason template(s) no longer match "
            f"sample_messages.csv: {', '.join(drifted)}",
            file=sys.stderr,
        )

    engagement = build_engagement_index(corpus)
    brands = BrandIndex.from_corpus(corpus)

    label = "rules only" if args.no_llm else settings.router_model
    retriever = None if args.no_evidence else Retriever(corpus, k=settings.retrieval_k)
    if args.no_evidence:
        label += ", no retrieval"

    extractor = None if args.no_media else MediaExtractor(settings)
    if args.no_media:
        label += ", no media"

    media_lookup = (lambda m: extractor.lookup(corpus, m)) if extractor else None

    if args.no_llm:
        rows = evaluation.run_evaluation(
            corpus,
            engagement,
            brands,
            engine=lambda context: decide_by_rules(context, corpus),
            retriever=retriever,
            media_lookup=media_lookup,
        )
    else:
        router = build_router(settings, model=args.model)
        rows, _traces = evaluation.run_pipeline_evaluation(
            corpus,
            engagement,
            brands,
            router=router,
            retriever=retriever,
            media_lookup=media_lookup,
            dnd_policy=settings.dnd_policy,
            max_workers=settings.max_workers,
        )
        label = f"{router.model}"
        print(f"  usage: {router.usage_summary()}", file=sys.stderr)

    summary = evaluation.summarise(rows)
    evaluation.print_report(summary, label)

    errors_path = settings.out_dir / "errors.csv"
    misses = evaluation.write_errors(rows, errors_path)
    print(f"\n  {misses} row(s) with an action or type miss -> {errors_path}")
    return 0


def cmd_consistency(args: argparse.Namespace) -> int:
    """Audit the written predictions for coherence. Reads files; makes no calls."""
    settings = Settings.load()
    corpus = load_all(settings)

    if not settings.output_csv.exists():
        print("no output.csv to audit; run `python code/main.py route` first", file=sys.stderr)
        return 2

    predictions = consistency_audit.load_predictions(settings.output_csv)
    traces = consistency_audit.load_traces(settings.trace_path)
    if not traces:
        print(
            f"note: no trace at {settings.trace_path}; cross-user differences "
            "cannot be explained without it",
            file=sys.stderr,
        )

    findings, stats = consistency_audit.audit(corpus, predictions, traces)
    consistency_audit.print_report(findings, stats)
    return 1 if stats["bugs"] else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evaluation", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate_cmd = subparsers.add_parser("evaluate", help="score against the labelled samples")
    evaluate_cmd.add_argument(
        "--no-llm", action="store_true", help="use the deterministic rule engine only"
    )
    evaluate_cmd.add_argument(
        "--no-evidence", action="store_true", help="ablation: skip retrieval entirely"
    )
    evaluate_cmd.add_argument(
        "--no-media", action="store_true", help="ablation: ignore images and voice notes"
    )
    evaluate_cmd.add_argument(
        "--model", default=None, help="routing model id to score (default: config)"
    )
    evaluate_cmd.add_argument(
        "--provider", choices=["gemini", "openrouter"], default=None, help="which client to use"
    )
    evaluate_cmd.set_defaults(func=cmd_evaluate)

    consistency_cmd = subparsers.add_parser(
        "consistency", help="audit the written predictions for contradictions"
    )
    consistency_cmd.set_defaults(func=cmd_consistency)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
