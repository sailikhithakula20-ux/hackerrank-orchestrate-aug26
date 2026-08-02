"""Find the past messages that explain this decision.

This does double duty. The retrieved rows are the evidence the model reasons
over, and they are also what lands in the `evidence_message_ids` output column,
so retrieval quality shows up directly in the score.

Scoring is BM25 over *this user's own history*, plus a flat bonus for coming from
the same channel. Measured against the labelled evidence:

    ranking                     recall@1  recall@2  recall@4
    BM25 alone                     39.3%     60.7%     78.6%
    BM25 + channel bonus           42.9%     75.0%     92.9%

A same-sender bonus changed nothing (within a channel the sender is usually the
same anyway), and raising the channel bonus past ~2 changed nothing either -- at
that point it just sorts same-channel first. Adding a Jaccard term moved
recall@3 by exactly one row, which on 30 samples is noise, so the simpler scorer
wins.

The bonus is deliberately a bonus and not a filter: 27 of 31 labelled evidence
ids are same-channel, but four are not, and a hard filter could never find those.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .dataset import Corpus, Message, Row

SAME_CHANNEL_BONUS = 2.0
DEFAULT_K = 4

# Minimum BM25 score (before the channel bonus) for a candidate to be citable.
#
# Set to 0.0 after measuring, not by intuition. The idea was to abstain from
# citing when nothing looked related, since two labelled samples have `none` as
# their correct evidence. Sweeping the threshold from 0.0 to 2.0 made things
# worse at every non-zero value -- hit rate 53.3% -> 46.7%, precision 0.48 ->
# 0.43 -- because it filtered rows we had got right without catching either
# `none` row. BM25 magnitude simply does not separate "related" from
# "unrelated" on this corpus.
#
# Abstention is left to the model in phase 4, which can read the candidates and
# judge that none of them apply. That is a semantic call, not a score threshold.
MIN_USEFUL_SCORE = 0.0

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def channel_of(row: Row) -> str:
    return (row.get("group_id") or "").strip() or (row.get("business_id") or "").strip() or (
        row.get("sender_user_id") or ""
    ).strip()


def describe_outcome(event: Row) -> str:
    """What the user did with a past message, as a short phrase for the prompt."""
    if not event:
        return "no recorded reaction"
    if event.get("message_reported") == "1":
        return "REPORTED by this user"
    if event.get("muted_after_message") == "1":
        return "muted the sender after this"
    if event.get("notification_dismissed") == "1":
        return "dismissed the notification"
    if event.get("message_replied") == "1":
        minutes = (event.get("reaction_time_minutes") or "").strip()
        return f"opened and replied in {minutes} min" if minutes else "opened and replied"
    if event.get("message_opened") == "1":
        return "opened, no reply"
    return "no recorded reaction"


@dataclass
class EvidenceItem:
    message_id: str
    text: str
    score: float       # ranking score: BM25 + channel bonus
    base_score: float  # BM25 alone, before any bonus
    same_channel: bool
    outcome: str
    created_at: str

    @property
    def snippet(self) -> str:
        collapsed = " ".join(self.text.split())
        return collapsed[:130] + ("..." if len(collapsed) > 130 else "")

    def as_dict(self) -> dict:
        return {
            "message_id": self.message_id,
            "snippet": self.snippet,
            "outcome": self.outcome,
            "score": round(self.score, 3),
            "same_channel": self.same_channel,
        }


class Retriever:
    """BM25 index per user, built once and reused across that user's messages."""

    def __init__(self, corpus: Corpus, k: int = DEFAULT_K) -> None:
        self.corpus = corpus
        self.k = k
        self._indexes: dict[str, tuple[BM25Okapi, list[Row]]] = {}

    def _index_for(self, user_id: str) -> tuple[BM25Okapi, list[Row]] | None:
        if user_id in self._indexes:
            return self._indexes[user_id]
        history = self.corpus.user_history(user_id)
        if not history:
            return None
        corpus_tokens = [tokenize(row.get("message_text", "")) for row in history]
        # BM25Okapi divides by average document length, so an all-empty history
        # would raise. Voice-note history rows have no text.
        if not any(corpus_tokens):
            return None
        index = (BM25Okapi(corpus_tokens), history)
        self._indexes[user_id] = index
        return index

    def retrieve(self, message: Message, query_text: str = "") -> list[EvidenceItem]:
        """Top-k past messages for this user, most relevant first."""
        index = self._index_for(message.user_id)
        if index is None:
            return []
        bm25, history = index

        query = tokenize(query_text or message.message_text)
        if not query:
            # A voice note with no transcript yet: fall back to the channel, so
            # the model still sees what this user does with this sender.
            scores = [0.0] * len(history)
        else:
            scores = list(bm25.get_scores(query))

        message_channel = message.channel_id
        items: list[EvidenceItem] = []
        for row, score in zip(history, scores):
            same_channel = channel_of(row) == message_channel
            items.append(
                EvidenceItem(
                    message_id=row["message_id"],
                    text=row.get("message_text", ""),
                    score=float(score) + (SAME_CHANNEL_BONUS if same_channel else 0.0),
                    base_score=float(score),
                    same_channel=same_channel,
                    outcome=describe_outcome(self.corpus.event(row["message_id"])),
                    created_at=row.get("created_at", ""),
                )
            )

        items.sort(key=lambda item: (item.score, item.created_at), reverse=True)
        return items[: self.k]


# Decisions that rest on "this keeps happening" should cite two examples; a
# single one does not demonstrate a pattern. Matches the labelled data, where
# repetition-driven mutes are the rows carrying two evidence ids.
REPETITION_CODES = frozenset(
    {
        "repeated_forward_pattern",
        "marketing_opted_out",
        "similar_history_ignored",
        "chain_forward_spam",
    }
)


def select_cited(
    evidence: list[EvidenceItem], reason_code: str, max_ids: int = 2
) -> list[str]:
    """Choose which retrieved rows to actually cite in the output column.

    Used by the rule engine and as the fallback when the model cites nothing
    usable. Anything scoring below `MIN_USEFUL_SCORE` is dropped rather than
    padded in -- citing an unrelated message is worse than citing none, and two
    labelled samples have `none` as their correct answer.

    The threshold is applied to `base_score`, not `score`. Checking the boosted
    total made the filter dead code: the +2.0 same-channel bonus lifts every
    same-channel row past any sensible threshold on its own, so a row with no
    textual relationship at all still qualified.
    """
    usable = [item for item in evidence if item.base_score >= MIN_USEFUL_SCORE]
    if not usable:
        return []
    wanted = 2 if reason_code in REPETITION_CODES else 1
    return [item.message_id for item in usable[: min(wanted, max_ids)]]


def format_evidence(ids: list[str]) -> str:
    """Render for the CSV column. The spec requires the literal 'none' if empty."""
    return ";".join(ids) if ids else "none"
