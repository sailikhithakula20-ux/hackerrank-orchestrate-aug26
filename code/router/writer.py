"""Write output.csv and prove it satisfies the submission contract.

`validate_output_file` deliberately re-reads the file from disk rather than
checking the in-memory rows. Several messages contain commas, double quotes and
embedded newlines, so a quoting bug would produce a file that looks correct in
memory and parses wrong for the grader. Round-tripping is the only check that
catches that.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .schema import ACTIONS, MESSAGE_TYPES, OUTPUT_COLUMNS


def output_row_order(output_template: Path, fallback_ids: list[str]) -> list[str]:
    """Row order for output.csv.

    The blank template that ships with the dataset already lists every
    message_id; we preserve that order so a diff against the template shows only
    filled-in cells. If the template is missing we fall back to messages.csv order.
    """
    if not output_template.exists():
        return list(fallback_ids)
    with output_template.open(encoding="utf-8", newline="") as handle:
        ids = [row["message_id"].strip() for row in csv.DictReader(handle)]
    ids = [message_id for message_id in ids if message_id]
    return ids or list(fallback_ids)


def write_output(rows_by_id: dict[str, dict[str, str]], order: list[str], path: Path) -> None:
    """Write exactly the six required columns, in the required order.

    `newline=""` is required on Windows or every row gets a stray blank line.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(OUTPUT_COLUMNS))
        writer.writeheader()
        for message_id in order:
            row = rows_by_id.get(message_id)
            if row is None:
                raise KeyError(f"no decision produced for {message_id}")
            writer.writerow({column: row[column] for column in OUTPUT_COLUMNS})


def validate_output_file(
    path: Path,
    expected_ids: list[str],
    known_history_ids: set[str] | None = None,
) -> list[str]:
    """Re-read the written file and return every contract violation found.

    An empty list means the file is submittable.
    """
    problems: list[str] = []

    if not path.exists():
        return [f"{path} does not exist"]

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        rows = list(reader)

    if tuple(header) != OUTPUT_COLUMNS:
        problems.append(
            f"header mismatch: expected {list(OUTPUT_COLUMNS)}, found {header}"
        )
        # Column names are wrong, so per-field checks below would be noise.
        return problems

    seen: set[str] = set()
    for index, row in enumerate(rows, start=2):  # line 1 is the header
        message_id = (row.get("message_id") or "").strip()

        if not message_id:
            problems.append(f"line {index}: empty message_id")
            continue
        if message_id in seen:
            problems.append(f"line {index}: duplicate message_id {message_id}")
        seen.add(message_id)

        action = (row.get("action") or "").strip()
        if action not in ACTIONS:
            problems.append(f"{message_id}: action {action!r} not in {sorted(ACTIONS)}")

        message_type = (row.get("message_type") or "").strip()
        if message_type not in MESSAGE_TYPES:
            problems.append(f"{message_id}: message_type {message_type!r} is not an allowed value")

        if not (row.get("reason") or "").strip():
            problems.append(f"{message_id}: empty reason")

        raw_confidence = (row.get("confidence") or "").strip()
        try:
            confidence = float(raw_confidence)
        except ValueError:
            problems.append(f"{message_id}: confidence {raw_confidence!r} is not a number")
        else:
            if not 0.0 <= confidence <= 1.0:
                problems.append(f"{message_id}: confidence {confidence} outside [0, 1]")

        evidence = (row.get("evidence_message_ids") or "").strip()
        if not evidence:
            problems.append(f"{message_id}: evidence_message_ids is empty (use 'none')")
        elif evidence != "none" and known_history_ids is not None:
            for cited in evidence.split(";"):
                cited = cited.strip()
                if cited and cited not in known_history_ids:
                    problems.append(
                        f"{message_id}: evidence id {cited} is not in message_history.csv"
                    )

    missing = [message_id for message_id in expected_ids if message_id not in seen]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        problems.append(f"{len(missing)} message_id(s) missing from output: {preview}{suffix}")

    unexpected = sorted(seen - set(expected_ids))
    if unexpected:
        problems.append(f"unexpected message_id(s) in output: {', '.join(unexpected[:5])}")

    if len(rows) != len(expected_ids):
        problems.append(f"row count {len(rows)} != expected {len(expected_ids)}")

    return problems
