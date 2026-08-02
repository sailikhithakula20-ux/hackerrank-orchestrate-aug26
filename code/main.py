"""Command line entry point for the message notification router.

    python code/main.py route      --dry-run   # placeholder rows, no API calls
    python code/main.py validate               # check output.csv against the contract
    python code/main.py inspect                # dataset shape + integrity report

Run `python code/main.py <command> --help` for the flags on each.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from router.config import Settings  # noqa: E402
from router.dataset import Corpus, Message, load_all  # noqa: E402
from router.decide import decide_one  # noqa: E402
from router.llm_client import build_router  # noqa: E402
from router.media import MediaExtractor  # noqa: E402
from router.retrieval import Retriever  # noqa: E402
from router.risk_rules import BrandIndex  # noqa: E402
from router.schema import DecisionRecord  # noqa: E402
from router.sender_profile import build_engagement_index  # noqa: E402
from router.trace import TraceWriter  # noqa: E402
from router.trace import print_summary as print_trace_summary  # noqa: E402
from router.trace import summarise as trace_summary  # noqa: E402
from router.writer import output_row_order, validate_output_file, write_output  # noqa: E402

# Used only for --dry-run, to prove the write/validate path without deciding
# anything. digest is the safe placeholder: showing something late costs the
# user less than interrupting them for nothing or hiding something they needed.
STUB_REASON = "Routing engine not yet applied to this message."


def _stub_decision(message_id: str) -> DecisionRecord:
    return DecisionRecord(
        message_id=message_id,
        action="digest",
        message_type="unknown",
        reason=STUB_REASON,
        confidence=0.60,
        evidence_message_ids="none",
        reason_code="ambiguous_low_confidence",
        rules_fired=["stub"],
        abstained=True,
    )


def cmd_route(args: argparse.Namespace, settings: Settings, corpus: Corpus) -> int:
    messages = corpus.messages[: args.limit] if args.limit else corpus.messages

    if args.dry_run:
        decisions = {m.message_id: _stub_decision(m.message_id) for m in messages}
        traces: list[dict] = []
    else:
        engagement = build_engagement_index(corpus)
        brands = BrandIndex.from_corpus(corpus)
        retriever = Retriever(corpus, k=settings.retrieval_k)
        extractor = None if args.no_media else MediaExtractor(settings)
        router = None if args.no_llm else build_router(settings, model=args.model)

        # --resume re-routes only the messages whose model call failed last
        # run, reading the previous trace. Rate limits mean a full run can leave
        # rows on the rule-engine fallback; re-routing all 110 to fix 16 of them
        # wastes quota and risks tripping the limit again.
        previous: dict[str, dict] = {}
        if args.resume and settings.trace_path.exists():
            with settings.trace_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        entry = json.loads(line)
                        previous[entry["message_id"]] = entry
            keep = {
                mid: entry
                for mid, entry in previous.items()
                if entry.get("used_model") and not entry.get("model_failure")
            }
            messages = [m for m in messages if m.message_id not in keep]
            print(
                f"resuming: {len(keep)} row(s) already routed by the model, "
                f"{len(messages)} to retry"
            )

        decisions = {}
        traces = []
        with TraceWriter(settings.trace_path) as tracer:

            def run(message: Message):
                return decide_one(
                    message,
                    corpus,
                    engagement,
                    brands,
                    retriever,
                    router,
                    media=extractor.lookup(corpus, message) if extractor else {},
                    dnd_policy=settings.dnd_policy,
                )

            if router is None:
                results = [run(m) for m in messages]
            else:
                # Routing is one independent API call per message, so it
                # parallelises cleanly. Bounded to keep well inside rate limits.
                with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
                    results = list(pool.map(run, messages))

            # Carry forward rows that already succeeded, so the trace stays
            # complete and output.csv keeps every message.
            for message_id, entry in previous.items():
                if message_id in {m.message_id for m in messages}:
                    continue
                row = entry["final"]
                decisions[message_id] = DecisionRecord(
                    message_id=message_id,
                    action=row["action"],
                    message_type=row["message_type"],
                    reason=row["reason"],
                    confidence=float(row["confidence"]),
                    evidence_message_ids=row["evidence_message_ids"],
                    reason_code=entry.get("final_reason_code", ""),
                )
                traces.append(entry)
                tracer.write(entry)

            for record, trace in results:
                decisions[record.message_id] = record
                traces.append(trace)
                tracer.write(trace)

        engine = "rule engine" if router is None else getattr(router, "model", settings.router_model)
        actions = Counter(record.action for record in decisions.values())
        print(f"routed {len(decisions)} messages with {engine}: {dict(actions)}")
        if router is not None:
            print(f"  {router.usage_summary()}")
        print_trace_summary(trace_summary(traces))
        print(f"  trace written to {settings.trace_path}")

    order = output_row_order(settings.output_csv, [m.message_id for m in messages])
    if args.limit:
        order = [message_id for message_id in order if message_id in decisions]

    rows = {message_id: record.to_output_row() for message_id, record in decisions.items()}
    write_output(rows, order, settings.output_csv)
    kind = "placeholder" if args.dry_run else "routed"
    print(f"wrote {len(order)} {kind} rows to {settings.output_csv}")
    return 0


def cmd_media(args: argparse.Namespace, settings: Settings, corpus: Corpus) -> int:
    """Extract every image and voice note once, into the on-disk cache."""
    extractor = MediaExtractor(settings)
    stats = extractor.warm_all(corpus)
    print(f"media extraction: {stats.summary()}")
    print(f"cache now holds {extractor.cache.count()} file(s) in {settings.media_cache_dir}")
    return 1 if stats.failed else 0


def cmd_validate(args: argparse.Namespace, settings: Settings, corpus: Corpus) -> int:
    expected = [message.message_id for message in corpus.messages]
    problems = validate_output_file(
        settings.output_csv,
        expected_ids=expected,
        known_history_ids=set(corpus.history_by_id),
    )
    if problems:
        print(f"output.csv FAILED validation ({len(problems)} problem(s)):")
        for problem in problems[:40]:
            print(f"  - {problem}")
        if len(problems) > 40:
            print(f"  ... and {len(problems) - 40} more")
        return 1

    print(f"output.csv OK: {len(expected)} rows, schema and contract satisfied.")
    return 0


def cmd_inspect(args: argparse.Namespace, settings: Settings, corpus: Corpus) -> int:
    print("dataset")
    print(f"  messages           {len(corpus.messages)}")
    print(f"  labelled samples   {len(corpus.samples)}")
    print(f"  history / events   {len(corpus.history)} / {len(corpus.events_by_message)}")
    print(f"  users              {len(corpus.users)}")
    print(f"  groups / members   {len(corpus.groups)} / {len(corpus.membership)}")
    print(f"  businesses / rels  {len(corpus.businesses)} / {len(corpus.user_business)}")
    print(f"  images / voice     {len(corpus.images)} / {len(corpus.voice_notes)}")

    by_conversation: dict[str, int] = {}
    by_media: dict[str, int] = {}
    for message in corpus.messages:
        by_conversation[message.conversation_type] = (
            by_conversation.get(message.conversation_type, 0) + 1
        )
        key = message.media_type or "text"
        by_media[key] = by_media.get(key, 0) + 1
    print(f"  conversation_type  {by_conversation}")
    print(f"  media_type         {by_media}")

    print(f"\napi key configured   {settings.has_api_key()}")
    print(f"router model         {settings.router_model}")

    problems = corpus.integrity_report()
    if problems:
        print(f"\nintegrity report: {len(problems)} issue(s)")
        for problem in problems[:20]:
            print(f"  - {problem}")
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
    else:
        print("\nintegrity report: clean")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="router", description=__doc__)
    parser.add_argument("--router-model", default=None, help="override the Gemini routing model id")
    parser.add_argument(
        "--provider",
        choices=["gemini", "openrouter"],
        default=None,
        help="which client serves the routing call (media always uses Gemini)",
    )
    parser.add_argument("--model", default=None, help="model id for the chosen provider")
    parser.add_argument(
        "--dnd-policy",
        choices=["soft", "off"],
        default=None,
        help="quiet-hours handling; soft downgrades notify to digest",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    route = subparsers.add_parser("route", help="route every message and write output.csv")
    route.add_argument("--dry-run", action="store_true", help="placeholder rows, no API calls")
    route.add_argument("--limit", type=int, default=None, help="only route the first N messages")
    route.add_argument(
        "--no-media", action="store_true", help="ablation: ignore images and voice notes"
    )
    route.add_argument(
        "--no-llm", action="store_true", help="ablation: deterministic rule engine only"
    )
    route.add_argument(
        "--resume",
        action="store_true",
        help="only re-route messages whose model call failed in the previous run",
    )
    route.set_defaults(func=cmd_route)

    validate = subparsers.add_parser("validate", help="check output.csv against the contract")
    validate.set_defaults(func=cmd_validate)

    media = subparsers.add_parser("media", help="extract all images and voice notes into the cache")
    media.set_defaults(func=cmd_media)

    inspect = subparsers.add_parser("inspect", help="dataset shape and integrity report")
    inspect.set_defaults(func=cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.load(
        provider=args.provider,
        router_model=args.router_model,
        dnd_policy=args.dnd_policy,
    )
    settings.ensure_dirs()
    corpus = load_all(settings)
    return args.func(args, settings, corpus)


if __name__ == "__main__":
    raise SystemExit(main())
