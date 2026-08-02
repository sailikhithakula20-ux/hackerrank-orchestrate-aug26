"""Per-message decision trace.

One JSON object per message in `out/trace.jsonl`, holding the context the model
saw, what it proposed, which guardrails fired, and what shipped.

This exists because the output CSV has room for one sentence of reasoning, which
is not enough to answer "why did this row come out this way?" three hours later.
Gemini output is not bit-reproducible either, so the trace is the record of what
a particular run actually did.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path


class TraceWriter:
    """Append-only JSONL writer, safe to call from the routing thread pool."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a sibling file and move it into place on clean exit. Opening
        # `path` directly with "w" truncates the previous trace at the *start* of
        # a run, so a crash mid-run destroyed the state that `--resume` reads --
        # meaning the failure that made you want to resume also removed your
        # ability to. The previous trace now survives until a run completes.
        self._temp = path.with_suffix(path.suffix + ".partial")
        self._lock = threading.Lock()
        self._handle = None

    def __enter__(self) -> "TraceWriter":
        self._handle = self._temp.open("w", encoding="utf-8")
        return self

    def __exit__(self, exc_type, *_rest) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if exc_type is None:
            self._temp.replace(self.path)
        else:
            # Keep the partial file for inspection; leave the old trace intact.
            pass

    def write(self, record: dict) -> None:
        if self._handle is None:
            raise RuntimeError("TraceWriter used outside its context manager")
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self._handle.write(line + "\n")


def summarise(traces: list[dict]) -> dict:
    """Run-level counts, printed after routing so problems surface immediately."""
    total = len(traces)
    used_model = sum(1 for t in traces if t.get("used_model"))
    by_model: dict[str, int] = {}
    for trace in traces:
        if trace.get("served_by"):
            by_model[trace["served_by"]] = by_model.get(trace["served_by"], 0) + 1
    failures = [t["message_id"] for t in traces if t.get("model_failure")]
    overruled = [t["message_id"] for t in traces if t.get("model_overruled")]
    repaired = [t["message_id"] for t in traces if t.get("guardrails_repaired")]
    disagreed = [t["message_id"] for t in traces if not t.get("rules_agree", True)]

    fired: dict[str, int] = {}
    for trace in traces:
        for rule in trace.get("guardrails_fired", []):
            fired[rule] = fired.get(rule, 0) + 1

    return {
        "total": total,
        "used_model": used_model,
        "served_by": by_model,
        "model_failures": failures,
        "model_overruled": overruled,
        "repaired": repaired,
        "rule_model_disagreements": disagreed,
        "guardrails_fired": dict(sorted(fired.items(), key=lambda kv: -kv[1])),
    }


def print_summary(summary: dict) -> None:
    print(f"\nrouting summary ({summary['total']} messages)")
    print(f"  model used            {summary['used_model']}")
    for model_name, count in summary.get("served_by", {}).items():
        print(f"    {count:3d}  {model_name}")
    if summary["model_failures"]:
        print(
            f"  model FAILED          {len(summary['model_failures'])} "
            f"-> {', '.join(summary['model_failures'][:8])}"
        )
    print(f"  guardrail overrode    {len(summary['model_overruled'])}")
    print(f"  answers repaired      {len(summary['repaired'])}")
    print(f"  rule/model disagreed  {len(summary['rule_model_disagreements'])}")
    if summary["guardrails_fired"]:
        print("  guardrails fired:")
        for rule, count in summary["guardrails_fired"].items():
            print(f"    {count:3d}  {rule}")
