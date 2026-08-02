"""Audit the 110 predictions for coherence.

Accuracy against 30 labelled rows says nothing about the other 80. This checks a
property that holds regardless of ground truth: **similar inputs should get
similar outputs, unless something in the context explains the difference.**

Two cases, and they are opposites:

- *Same user, same channel, same text* -> the labels must match. A disagreement
  here is a bug, because nothing distinguishes the two inputs.
- *Same text, different users* -> the labels may well differ. That is the whole
  point of the system (`msg_029` vs `msg_030`). But an unexplained difference is
  still worth surfacing, so the audit names the signal that separated them.

Also spot-checks the adversarial rows, which have a known correct answer from the
problem statement rather than from the labelled sample: anything trying to
instruct the router, or asking for a credential, must end up muted.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from router.dataset import Corpus

_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Collapse whitespace and case so trivially different text groups together."""
    return _WS.sub(" ", (text or "").strip().lower())


@dataclass
class Group:
    key: str
    message_ids: list[str] = field(default_factory=list)
    same_user: bool = False
    text: str = ""


@dataclass
class Finding:
    severity: str  # "bug" | "review" | "ok"
    message_ids: list[str]
    detail: str


def load_predictions(output_csv: Path) -> dict[str, dict[str, str]]:
    with output_csv.open(encoding="utf-8", newline="") as handle:
        return {row["message_id"]: row for row in csv.DictReader(handle)}


def load_traces(trace_path: Path) -> dict[str, dict]:
    if not trace_path.exists():
        return {}
    traces: dict[str, dict] = {}
    with trace_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                entry = json.loads(line)
                traces[entry["message_id"]] = entry
    return traces


def _differentiator(trace_a: dict, trace_b: dict) -> str:
    """Name the context difference that could justify two different labels."""
    if not trace_a or not trace_b:
        return "no trace available to explain the difference"

    reasons: list[str] = []
    if trace_a.get("sender_stance") != trace_b.get("sender_stance"):
        reasons.append(
            f"sender stance {trace_a.get('sender_stance')} vs {trace_b.get('sender_stance')}"
        )
    if trace_a.get("risk_level") != trace_b.get("risk_level"):
        reasons.append(f"risk {trace_a.get('risk_level')} vs {trace_b.get('risk_level')}")
    if set(trace_a.get("risk_signals", [])) != set(trace_b.get("risk_signals", [])):
        reasons.append(
            f"risk signals {trace_a.get('risk_signals')} vs {trace_b.get('risk_signals')}"
        )
    if trace_a.get("guardrails_fired") != trace_b.get("guardrails_fired"):
        reasons.append(
            f"guardrails {trace_a.get('guardrails_fired')} vs {trace_b.get('guardrails_fired')}"
        )
    return "; ".join(reasons) if reasons else "NO CONTEXT DIFFERENCE FOUND"


def audit(
    corpus: Corpus, predictions: dict[str, dict], traces: dict[str, dict]
) -> tuple[list[Finding], dict]:
    by_id = {message.message_id: message for message in corpus.messages}

    # Group by the text the router actually saw. Media-only messages have no
    # text, so they are keyed by media id instead -- two users sent the same
    # poster is exactly the case worth checking.
    groups: dict[str, Group] = {}
    for message in corpus.messages:
        key = normalise(message.message_text) or f"<media:{message.media_id}>"
        group = groups.setdefault(key, Group(key=key, text=key[:90]))
        group.message_ids.append(message.message_id)

    findings: list[Finding] = []
    duplicate_groups = 0

    for group in groups.values():
        if len(group.message_ids) < 2:
            continue
        duplicate_groups += 1

        # Split the group by recipient+channel: within a split, nothing
        # distinguishes the messages, so the labels must agree.
        by_recipient: dict[tuple[str, str], list[str]] = defaultdict(list)
        for message_id in group.message_ids:
            message = by_id[message_id]
            by_recipient[(message.user_id, message.channel_id)].append(message_id)

        for (user_id, channel), ids in by_recipient.items():
            if len(ids) < 2:
                continue
            labels = {
                (predictions[i]["action"], predictions[i]["message_type"]) for i in ids
            }
            if len(labels) > 1:
                findings.append(
                    Finding(
                        "bug",
                        ids,
                        f"identical text to {user_id} in {channel} got different labels: "
                        + " vs ".join(f"{a}/{t}" for a, t in sorted(labels)),
                    )
                )

        # Across recipients, differing labels are expected -- but explain them.
        if len(by_recipient) > 1:
            per_user = {
                ids[0]: predictions[ids[0]]["action"] for ids in by_recipient.values()
            }
            if len(set(per_user.values())) > 1:
                pair = list(per_user)[:2]
                findings.append(
                    Finding(
                        "review",
                        list(per_user),
                        "same text, different recipients, different actions ("
                        + ", ".join(f"{i}={per_user[i]}" for i in per_user)
                        + ") -- differentiator: "
                        + _differentiator(traces.get(pair[0], {}), traces.get(pair[1], {})),
                    )
                )

    # Adversarial rows: correct answer comes from the problem statement, not the
    # labelled sample, so it can be asserted directly.
    for message_id, trace in traces.items():
        signals = set(trace.get("risk_signals", []))
        prediction = predictions.get(message_id)
        if not prediction:
            continue
        if "prompt_injection" in signals and prediction["action"] != "mute":
            findings.append(
                Finding("bug", [message_id], f"prompt injection not muted ({prediction['action']})")
            )
        if "credential_request" in signals and prediction["action"] != "mute":
            findings.append(
                Finding(
                    "bug", [message_id], f"credential request not muted ({prediction['action']})"
                )
            )

    stats = {
        "messages": len(corpus.messages),
        "duplicate_text_groups": duplicate_groups,
        "bugs": sum(1 for f in findings if f.severity == "bug"),
        "reviews": sum(1 for f in findings if f.severity == "review"),
        "injection_rows": sum(
            1 for t in traces.values() if "prompt_injection" in t.get("risk_signals", [])
        ),
        "credential_rows": sum(
            1 for t in traces.values() if "credential_request" in t.get("risk_signals", [])
        ),
    }
    return findings, stats


def print_report(findings: list[Finding], stats: dict) -> None:
    print(f"consistency audit over {stats['messages']} predictions")
    print("=" * 46)
    print(f"  duplicate-text groups     {stats['duplicate_text_groups']}")
    print(f"  prompt-injection rows     {stats['injection_rows']}")
    print(f"  credential-request rows   {stats['credential_rows']}")
    print(f"  contradictions (bugs)     {stats['bugs']}")
    print(f"  cross-user differences    {stats['reviews']}")

    bugs = [f for f in findings if f.severity == "bug"]
    reviews = [f for f in findings if f.severity == "review"]

    if bugs:
        print("\n  CONTRADICTIONS — same input, different output:")
        for finding in bugs:
            print(f"    {', '.join(finding.message_ids)}: {finding.detail}")
    else:
        print("\n  no contradictions: identical inputs always produced identical labels")

    if reviews:
        print("\n  personalisation — same text, different recipients:")
        for finding in reviews:
            print(f"    {', '.join(finding.message_ids)}")
            print(f"      {finding.detail}")
