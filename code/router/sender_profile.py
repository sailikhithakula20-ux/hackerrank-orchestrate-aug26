"""Sender reputation, learned from how people actually reacted.

`message_history.csv` joins 1:1 with `message_events.csv`, which turns 412 rows
into a behavioural profile per sender: what fraction of their messages were
opened, replied to, dismissed, muted, reported.

Two grains matter, and the difference between them is the whole task:

    u_048 overall      n=24  open 0.58  dismiss 0.42     <- averages hide it
    u_048 -> u_032     n=10  open 1.00  dismiss 0.00     <- engaged
    u_048 -> u_033     n= 7  open 0.00  dismiss 1.00     <- ignores completely

The same seller, the same message text, opposite correct answers. So we compute
both a global profile and a per-recipient one, and prefer the per-recipient view
whenever it has enough observations to be worth trusting.

One caution that shapes the rest of the system. Engagement is *not* a safety
signal. u_050 is reported by every recipient except u_009, who opens 83% of
their messages -- and u_050 sends wallet-KYC credential phishing. A router that
treated per-recipient engagement as authority would confidently notify u_009's
scams. Engagement decides usefulness; guardrails.py decides safety, and it wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .dataset import Corpus, Row, as_float, as_int

# Below this many observations we keep the numbers but stop treating them as
# decisive; 1-2 messages is an anecdote, not a pattern.
MIN_RELIABLE_SAMPLE = 3


@dataclass(frozen=True)
class Engagement:
    """How a recipient (or everyone) has historically reacted to an actor."""

    n: int = 0
    open_rate: float = 0.0
    reply_rate: float = 0.0
    dismiss_rate: float = 0.0
    mute_rate: float = 0.0
    report_rate: float = 0.0
    mean_forwarded: float = 0.0
    mean_reaction_minutes: float | None = None

    @property
    def reliable(self) -> bool:
        return self.n >= MIN_RELIABLE_SAMPLE

    @property
    def stance(self) -> str:
        """A one-word summary for the prompt. Ordered most- to least-severe."""
        if self.n == 0:
            return "unseen"
        if self.report_rate >= 0.30:
            return "reported"
        if self.dismiss_rate >= 0.70:
            return "ignored"
        if self.open_rate >= 0.70 and self.reply_rate >= 0.30:
            return "trusted"
        if self.open_rate >= 0.70:
            return "read_not_replied"
        return "mixed"

    def describe(self) -> str:
        if self.n == 0:
            return "no prior messages from this sender to this user"
        note = "" if self.reliable else " (small sample)"
        return (
            f"n={self.n}{note} stance={self.stance} "
            f"opened={self.open_rate:.0%} replied={self.reply_rate:.0%} "
            f"dismissed={self.dismiss_rate:.0%} reported={self.report_rate:.0%}"
        )


def _summarise(rows: list[Row], corpus: Corpus) -> Engagement:
    n = len(rows)
    if n == 0:
        return Engagement()

    events = [corpus.event(row["message_id"]) for row in rows]

    def rate(field_name: str) -> float:
        return sum(1 for event in events if event.get(field_name) == "1") / n

    reaction_times = [
        as_float(event.get("reaction_time_minutes"), -1.0)
        for event in events
        if event.get("reaction_time_minutes", "").strip() not in {"", "0"}
    ]
    reaction_times = [value for value in reaction_times if value >= 0]

    return Engagement(
        n=n,
        open_rate=rate("message_opened"),
        reply_rate=rate("message_replied"),
        dismiss_rate=rate("notification_dismissed"),
        mute_rate=rate("muted_after_message"),
        report_rate=rate("message_reported"),
        mean_forwarded=sum(as_int(row.get("forwarded_count")) for row in rows) / n,
        mean_reaction_minutes=(
            sum(reaction_times) / len(reaction_times) if reaction_times else None
        ),
    )


@dataclass
class EngagementIndex:
    """Engagement for every actor, globally and per recipient.

    An "actor" is whoever the message came from: a `sender_user_id` for personal
    and group messages, a `business_id` for business messages. Both live in the
    same index because the question asked of them is identical.
    """

    globally: dict[str, Engagement] = field(default_factory=dict)
    per_recipient: dict[tuple[str, str], Engagement] = field(default_factory=dict)

    def lookup(self, actor_id: str, user_id: str) -> tuple[Engagement, Engagement]:
        """Return (this user's view, everyone's view) of this actor."""
        if not actor_id:
            return Engagement(), Engagement()
        return (
            self.per_recipient.get((actor_id, user_id), Engagement()),
            self.globally.get(actor_id, Engagement()),
        )

    def effective(self, actor_id: str, user_id: str) -> tuple[Engagement, str]:
        """The profile to actually reason from, plus which grain it came from.

        Per-recipient wins when it has enough observations, because that is the
        personalised signal. Otherwise we fall back to the global view.
        """
        personal, overall = self.lookup(actor_id, user_id)
        if personal.reliable:
            return personal, "per_recipient"
        if overall.n:
            return overall, "global"
        return personal, "none"


def build_engagement_index(corpus: Corpus) -> EngagementIndex:
    """Build the index once per run; it is pure aggregation over 412 rows."""
    by_actor: dict[str, list[Row]] = {}
    by_actor_user: dict[tuple[str, str], list[Row]] = {}

    for row in corpus.history:
        actor = (row.get("sender_user_id") or "").strip() or (
            row.get("business_id") or ""
        ).strip()
        if not actor:
            continue
        recipient = (row.get("user_id") or "").strip()
        by_actor.setdefault(actor, []).append(row)
        by_actor_user.setdefault((actor, recipient), []).append(row)

    return EngagementIndex(
        globally={actor: _summarise(rows, corpus) for actor, rows in by_actor.items()},
        per_recipient={key: _summarise(rows, corpus) for key, rows in by_actor_user.items()},
    )
