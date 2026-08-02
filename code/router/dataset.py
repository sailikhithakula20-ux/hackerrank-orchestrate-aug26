"""Load and index the dataset.

Reference tables stay as raw `dict[str, str]` rows straight from the CSV, with
explicit coercion helpers (`as_int`, `as_float`, `as_bool`, `parse_dt`) applied at
the point of use. Thirteen near-identical dataclasses would add bulk without
adding safety, and keeping the raw strings means a surprising value shows up
where it is read rather than being silently coerced at load time.

The one exception is `Message`: it is the object we actually route, so it gets a
real type.

Nothing here raises on bad reference data. A message whose group or business is
missing from the lookup tables still has to be routed, so integrity problems are
collected in `Corpus.integrity_report()` and surfaced, not thrown.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import Settings

# CSV fields in this dataset include commas, quotes and embedded newlines
# (message_text especially). Raise the field-size cap so a long poster caption
# cannot truncate a row.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

Row = dict[str, str]


# --- coercion helpers -----------------------------------------------------


def as_int(value: str | None, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def as_float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def as_bool(value: str | None) -> bool:
    """CSV booleans in this dataset are '0'/'1'."""
    return str(value).strip() in {"1", "true", "True", "yes"}


def parse_dt(value: str | None) -> datetime | None:
    """Timestamps are 'YYYY-MM-DD HH:MM'; dates are 'YYYY-MM-DD'."""
    text = (value or "").strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def read_csv(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


# --- the routed object ----------------------------------------------------


@dataclass(frozen=True)
class Message:
    message_id: str
    user_id: str
    conversation_type: str
    group_id: str
    business_id: str
    sender_user_id: str
    created_at: str
    message_text: str
    media_type: str
    media_id: str
    forwarded_count: int

    @classmethod
    def from_row(cls, row: Row) -> "Message":
        return cls(
            message_id=row.get("message_id", "").strip(),
            user_id=row.get("user_id", "").strip(),
            conversation_type=row.get("conversation_type", "").strip(),
            group_id=row.get("group_id", "").strip(),
            business_id=row.get("business_id", "").strip(),
            sender_user_id=row.get("sender_user_id", "").strip(),
            created_at=row.get("created_at", "").strip(),
            message_text=row.get("message_text", ""),
            media_type=row.get("media_type", "").strip(),
            media_id=row.get("media_id", "").strip(),
            forwarded_count=as_int(row.get("forwarded_count")),
        )

    @property
    def timestamp(self) -> datetime | None:
        return parse_dt(self.created_at)

    @property
    def channel_id(self) -> str:
        """Stable identifier for 'where this came from', across all three types.

        Used by retrieval to boost same-channel history and by the consistency
        audit to group near-duplicate messages.
        """
        return self.group_id or self.business_id or self.sender_user_id or "unknown"

    @property
    def has_media(self) -> bool:
        return bool(self.media_type and self.media_id)


# --- the corpus -----------------------------------------------------------


@dataclass
class Corpus:
    """Every dataset table, indexed for O(1) lookup during routing."""

    messages: list[Message] = field(default_factory=list)
    samples: list[Row] = field(default_factory=list)

    users: dict[str, Row] = field(default_factory=dict)
    groups: dict[str, Row] = field(default_factory=dict)
    membership: dict[tuple[str, str], Row] = field(default_factory=dict)
    businesses: dict[str, Row] = field(default_factory=dict)
    user_business: dict[tuple[str, str], Row] = field(default_factory=dict)

    history: list[Row] = field(default_factory=list)
    history_by_id: dict[str, Row] = field(default_factory=dict)
    history_by_user: dict[str, list[Row]] = field(default_factory=dict)
    events_by_message: dict[str, Row] = field(default_factory=dict)

    daily_load: dict[tuple[str, str], Row] = field(default_factory=dict)
    images: dict[str, str] = field(default_factory=dict)
    voice_notes: dict[str, str] = field(default_factory=dict)

    # file_path values in images.csv / voice_notes.csv are relative to dataset/
    dataset_root: Path = Path(".")

    # -- lookups ----------------------------------------------------------

    def user(self, user_id: str) -> Row:
        return self.users.get(user_id, {})

    def group(self, group_id: str) -> Row:
        return self.groups.get(group_id, {})

    def member(self, group_id: str, user_id: str) -> Row:
        return self.membership.get((group_id, user_id), {})

    def business(self, business_id: str) -> Row:
        return self.businesses.get(business_id, {})

    def relationship(self, user_id: str, business_id: str) -> Row:
        return self.user_business.get((user_id, business_id), {})

    def event(self, message_id: str) -> Row:
        return self.events_by_message.get(message_id, {})

    def user_history(self, user_id: str) -> list[Row]:
        return self.history_by_user.get(user_id, [])

    def media_path(self, media_type: str, media_id: str) -> Path | None:
        """Resolve a media id to a file on disk, or None if it is unusable.

        Returns None both when the id is absent from the manifest and when the
        manifest points at a file that does not exist -- callers treat the two
        the same way (route on metadata, lower the confidence).
        """
        relative = (
            self.images.get(media_id)
            if media_type == "image"
            else self.voice_notes.get(media_id)
        )
        if not relative:
            return None
        path = self.dataset_root / relative
        return path if path.exists() else None

    def recent_notification_load(self, user_id: str, days: int = 7) -> tuple[int, int]:
        """(notifications_sent, notifications_dismissed) over the most recent N days."""
        rows = [
            (date, row)
            for (uid, date), row in self.daily_load.items()
            if uid == user_id
        ]
        rows.sort(key=lambda pair: pair[0], reverse=True)
        window = rows[:days]
        sent = sum(as_int(row.get("notifications_sent")) for _, row in window)
        dismissed = sum(as_int(row.get("notifications_dismissed")) for _, row in window)
        return sent, dismissed

    # -- validation -------------------------------------------------------

    def integrity_report(self) -> list[str]:
        """Non-fatal data problems, worst-first. Empty list means clean."""
        problems: list[str] = []

        seen: set[str] = set()
        for message in self.messages:
            if message.message_id in seen:
                problems.append(f"duplicate message_id in messages.csv: {message.message_id}")
            seen.add(message.message_id)
            if not message.message_id:
                problems.append("row in messages.csv has an empty message_id")

            if message.user_id not in self.users:
                problems.append(f"{message.message_id}: user {message.user_id} not in users.csv")
            if message.group_id and message.group_id not in self.groups:
                problems.append(f"{message.message_id}: group {message.group_id} not in groups.csv")
            if message.business_id and message.business_id not in self.businesses:
                problems.append(
                    f"{message.message_id}: business {message.business_id} not in business_accounts.csv"
                )
            if message.group_id and (message.group_id, message.user_id) not in self.membership:
                problems.append(
                    f"{message.message_id}: no group_members row for "
                    f"({message.group_id}, {message.user_id})"
                )
            if message.has_media and self.media_path(message.media_type, message.media_id) is None:
                problems.append(
                    f"{message.message_id}: media {message.media_id} "
                    f"({message.media_type}) missing on disk"
                )

        orphan_events = set(self.events_by_message) - set(self.history_by_id)
        for message_id in sorted(orphan_events):
            problems.append(f"message_events row {message_id} has no message_history row")

        return problems


def load_all(settings: Settings) -> Corpus:
    """Read every CSV and build the indexes. Cheap enough to do once per run."""
    data = settings.dataset_dir

    corpus = Corpus(dataset_root=data)

    corpus.messages = [Message.from_row(row) for row in read_csv(data / "messages.csv")]
    corpus.samples = read_csv(data / "sample_messages.csv")

    corpus.users = {row["user_id"]: row for row in read_csv(data / "users.csv")}
    corpus.groups = {row["group_id"]: row for row in read_csv(data / "groups.csv")}
    corpus.membership = {
        (row["group_id"], row["user_id"]): row for row in read_csv(data / "group_members.csv")
    }
    corpus.businesses = {
        row["business_id"]: row for row in read_csv(data / "business_accounts.csv")
    }
    corpus.user_business = {
        (row["user_id"], row["business_id"]): row
        for row in read_csv(data / "user_business_history.csv")
    }

    corpus.history = read_csv(data / "message_history.csv")
    corpus.history_by_id = {row["message_id"]: row for row in corpus.history}
    by_user: dict[str, list[Row]] = defaultdict(list)
    for row in corpus.history:
        by_user[row["user_id"]].append(row)
    corpus.history_by_user = dict(by_user)

    corpus.events_by_message = {
        row["message_id"]: row for row in read_csv(data / "message_events.csv")
    }

    corpus.daily_load = {
        (row["user_id"], row["date"]): row
        for row in read_csv(data / "daily_notification_summary.csv")
    }
    corpus.images = {row["image_id"]: row["file_path"] for row in read_csv(data / "images.csv")}
    corpus.voice_notes = {
        row["voice_note_id"]: row["file_path"] for row in read_csv(data / "voice_notes.csv")
    }

    return corpus
