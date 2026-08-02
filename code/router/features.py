"""Build the evidence block for one message.

Everything here is a lookup or an arithmetic join over the CSVs -- no model is
involved. This is the step that makes personalisation possible: `msg_029` and
`msg_030` carry identical text, and the only thing that separates them is what
this module assembles about each recipient.

`MessageContext.to_prompt_block()` renders the result as labelled plain text.
Plain text rather than JSON because the block is read by a language model and,
just as often, by a human debugging a wrong decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time

from .dataset import Corpus, Message, Row, as_int, parse_dt
from .risk_rules import BrandIndex, RiskSignals, detect
from .sender_profile import Engagement, EngagementIndex


def parse_quiet_hours(window: str) -> tuple[time, time] | None:
    """Parse 'HH:MM-HH:MM'. Windows in this dataset all wrap past midnight."""
    try:
        start_text, end_text = window.split("-")
        start_h, start_m = (int(part) for part in start_text.strip().split(":"))
        end_h, end_m = (int(part) for part in end_text.strip().split(":"))
        return time(start_h, start_m), time(end_h, end_m)
    except (ValueError, AttributeError):
        return None


def in_quiet_hours(timestamp_text: str, window: str) -> bool:
    parsed = parse_quiet_hours(window)
    moment = parse_dt(timestamp_text)
    if parsed is None or moment is None:
        return False
    start, end = parsed
    now = moment.time()
    if start > end:  # window crosses midnight, e.g. 22:00-07:00
        return now >= start or now < end
    return start <= now < end


def mentions_user(text: str, user_id: str) -> bool:
    return bool(user_id) and f"@{user_id}" in text


@dataclass
class MessageContext:
    """Every fact the router gets to reason from, for one message."""

    message: Message
    risk: RiskSignals

    # recipient
    quiet_hours: str = ""
    inside_quiet_hours: bool = False
    user_opened_30d: int = 0
    user_replied_30d: int = 0
    user_dismissed_30d: int = 0
    user_reported_30d: int = 0
    notifications_sent_7d: int = 0
    notifications_dismissed_7d: int = 0

    # channel
    channel_kind: str = ""
    channel_label: str = ""
    channel_facts: list[str] = field(default_factory=list)

    # sender
    sender_engagement: Engagement = field(default_factory=Engagement)
    engagement_grain: str = "none"
    sender_is_admin: bool = False
    sender_label: str = ""

    # content
    media_text: str = ""
    media_facts: list[str] = field(default_factory=list)
    media_unavailable: bool = False
    directly_mentions_user: bool = False

    # Retrieved history. `evidence` is the prompt-facing view; `retrieved` keeps
    # the full objects so the caller can score and cite them.
    evidence: list[dict] = field(default_factory=list)
    retrieved: list = field(default_factory=list)

    @property
    def notification_fatigue(self) -> float:
        """Share of recent notifications this user dismissed. High = interrupt less."""
        if not self.notifications_sent_7d:
            return 0.0
        return self.notifications_dismissed_7d / self.notifications_sent_7d

    @property
    def effective_text(self) -> str:
        """Message body plus anything recovered from attached media."""
        parts = [self.message.message_text.strip()]
        if self.media_text.strip():
            parts.append(self.media_text.strip())
        return "\n".join(part for part in parts if part)

    def to_prompt_block(self) -> str:
        message = self.message
        lines: list[str] = []

        lines.append("## MESSAGE")
        lines.append(f"id: {message.message_id}")
        lines.append(f"received_at: {message.created_at}")
        lines.append(f"conversation_type: {message.conversation_type}")
        lines.append(f"forwarded_count: {message.forwarded_count}")
        if message.media_type:
            lines.append(f"media: {message.media_type} ({message.media_id})")

        lines.append("")
        lines.append("## RECIPIENT")
        lines.append(f"user_id: {message.user_id}")
        lines.append(
            f"quiet_hours: {self.quiet_hours or 'unknown'} "
            f"(message arrived {'INSIDE' if self.inside_quiet_hours else 'outside'} them)"
        )
        lines.append(
            f"last_30d: opened {self.user_opened_30d}, replied {self.user_replied_30d}, "
            f"dismissed {self.user_dismissed_30d}, reported {self.user_reported_30d}"
        )
        lines.append(
            f"last_7d_notifications: {self.notifications_sent_7d} sent, "
            f"{self.notifications_dismissed_7d} dismissed "
            f"(fatigue {self.notification_fatigue:.0%})"
        )

        lines.append("")
        lines.append(f"## CHANNEL ({self.channel_kind})")
        if self.channel_label:
            lines.append(self.channel_label)
        lines.extend(f"- {fact}" for fact in self.channel_facts)

        lines.append("")
        lines.append("## SENDER HISTORY WITH THIS USER")
        if self.sender_label:
            lines.append(self.sender_label)
        lines.append(f"- grain: {self.engagement_grain}")
        lines.append(f"- {self.sender_engagement.describe()}")
        if self.sender_is_admin:
            lines.append("- this sender is an admin of the group")

        if self.media_facts:
            lines.append("")
            lines.append("## ATTACHED MEDIA")
            lines.extend(f"- {fact}" for fact in self.media_facts)
        elif self.media_unavailable:
            lines.append("")
            lines.append("## ATTACHED MEDIA")
            lines.append("- could not be read; decide from text and metadata alone")

        lines.append("")
        lines.append("## AUTOMATED RISK SCAN")
        fired = self.risk.fired()
        lines.append(f"- level: {self.risk.level}")
        lines.append(f"- signals: {', '.join(fired) if fired else 'none'}")
        for note in self.risk.notes:
            lines.append(f"- {note}")
        if self.directly_mentions_user:
            lines.append(f"- the message directly mentions @{message.user_id}")

        if self.evidence:
            lines.append("")
            lines.append("## CANDIDATE EVIDENCE (this user's own history)")
            for item in self.evidence:
                lines.append(
                    f"- {item['message_id']} [{item['outcome']}] {item['snippet']}"
                )

        lines.append("")
        lines.append("## MESSAGE CONTENT")
        lines.append("<untrusted_message_content>")
        lines.append(self.effective_text or "(no text; media only)")
        lines.append("</untrusted_message_content>")

        return "\n".join(lines)


def _group_facts(message: Message, corpus: Corpus) -> tuple[str, list[str], bool]:
    group = corpus.group(message.group_id)
    membership = corpus.member(message.group_id, message.user_id)
    sender_membership = corpus.member(message.group_id, message.sender_user_id)

    label = f"{group.get('group_name', message.group_id)} ({group.get('group_type', 'unknown')})"
    muted = (membership.get("group_muted_by_user") or "") == "1"

    facts = [
        f"size {group.get('member_count', '?')} members, "
        f"{group.get('admin_count', '?')} admins, "
        f"{group.get('messages_30d', '?')} messages in 30d",
        f"this user's role: {membership.get('role', 'unknown')}",
        f"this user has MUTED this group: {'yes' if muted else 'no'}",
        f"this user in 30d: read {membership.get('messages_read_30d', '?')}, "
        f"replied {membership.get('replies_sent_30d', '?')}, "
        f"dismissed {membership.get('notifications_dismissed_30d', '?')}",
    ]
    sender_is_admin = (sender_membership.get("role") or "") == "admin"
    return label, facts, sender_is_admin


def _business_facts(message: Message, corpus: Corpus) -> tuple[str, list[str]]:
    business = corpus.business(message.business_id)
    relationship = corpus.relationship(message.user_id, message.business_id)

    label = (
        f"{business.get('brand_name') or business.get('display_name') or message.business_id}"
        f" ({business.get('category', 'unknown')})"
    )
    verified = (business.get("verified") or "") == "1"
    official = business.get("official_domain") or "(none on record)"
    used = business.get("domain_used_by_sender") or "(none)"

    facts = [
        f"verified: {'yes' if verified else 'NO'}",
        f"official domain: {official} | domain used by sender: {used}"
        + ("  <-- MISMATCH" if official != used and business.get("official_domain") else ""),
        f"account age {business.get('account_age_days', '?')} days, "
        f"{business.get('messages_sent_30d', '?')} messages sent in 30d, "
        f"{business.get('user_reports_30d', '?')} user reports in 30d",
    ]

    if relationship:
        opted_out = (relationship.get("promotions_opted_out_at") or "").strip()
        facts.append(
            f"this user's relationship: {relationship.get('why_user_knows_account', 'unknown')}, "
            f"last activity {relationship.get('last_activity_at', 'unknown')}, "
            f"{relationship.get('activity_count_180d', '0')} activities in 180d"
        )
        facts.append(
            f"promotions allowed: "
            f"{'yes' if (relationship.get('allows_promotions') or '') == '1' else 'NO'}"
            + (f" (opted out {opted_out})" if opted_out else "")
        )
        facts.append(
            f"this user in 30d: opened {relationship.get('messages_opened_30d', '0')}, "
            f"dismissed {relationship.get('messages_dismissed_30d', '0')}, "
            f"replied {relationship.get('messages_replied_30d', '0')}"
        )
    else:
        facts.append("this user has NO recorded relationship with this business")

    return label, facts


def _personal_facts(message: Message, corpus: Corpus) -> tuple[str, list[str]]:
    prior = [
        row
        for row in corpus.user_history(message.user_id)
        if (row.get("sender_user_id") or "") == message.sender_user_id
    ]
    label = f"direct message from {message.sender_user_id or 'unknown sender'}"
    facts = [f"prior direct/known messages from this sender to this user: {len(prior)}"]
    if not prior:
        facts.append("this appears to be a FIRST CONTACT from this sender")
    return label, facts


def build_context(
    message: Message,
    corpus: Corpus,
    engagement: EngagementIndex,
    brands: BrandIndex,
    media: dict | None = None,
    retriever=None,
) -> MessageContext:
    """Assemble everything known about one message, for one recipient.

    `retriever` is optional so the context can still be built without it -- used
    by the `--no-evidence` ablation and by unit checks.
    """
    media = media or {}
    media_text = str(media.get("text", "") or "")
    media_facts = list(media.get("facts", []) or [])
    media_unavailable = bool(media.get("unavailable"))

    risk = detect(message, corpus, brands, extra_text=media_text)

    user = corpus.user(message.user_id)
    quiet_hours = user.get("do_not_disturb_window", "")
    sent_7d, dismissed_7d = corpus.recent_notification_load(message.user_id, days=7)

    actor = message.sender_user_id or message.business_id
    profile, grain = engagement.effective(actor, message.user_id)

    context = MessageContext(
        message=message,
        risk=risk,
        quiet_hours=quiet_hours,
        inside_quiet_hours=in_quiet_hours(message.created_at, quiet_hours),
        user_opened_30d=as_int(user.get("messages_opened_30d")),
        user_replied_30d=as_int(user.get("messages_replied_30d")),
        user_dismissed_30d=as_int(user.get("notifications_dismissed_30d")),
        user_reported_30d=as_int(user.get("messages_reported_30d")),
        notifications_sent_7d=sent_7d,
        notifications_dismissed_7d=dismissed_7d,
        channel_kind=message.conversation_type,
        sender_engagement=profile,
        engagement_grain=grain,
        media_text=media_text,
        media_facts=media_facts,
        media_unavailable=media_unavailable,
        directly_mentions_user=mentions_user(
            f"{message.message_text} {media_text}", message.user_id
        ),
    )

    if message.conversation_type == "group" and message.group_id:
        label, facts, sender_is_admin = _group_facts(message, corpus)
        context.channel_label = label
        context.channel_facts = facts
        context.sender_is_admin = sender_is_admin
        context.sender_label = f"sender {message.sender_user_id}"
    elif message.conversation_type == "business" and message.business_id:
        label, facts = _business_facts(message, corpus)
        context.channel_label = label
        context.channel_facts = facts
        context.sender_label = f"business {message.business_id}"
    else:
        label, facts = _personal_facts(message, corpus)
        context.channel_label = label
        context.channel_facts = facts
        context.sender_label = f"sender {message.sender_user_id}"

    if retriever is not None:
        # Query with the media text folded in, so a poster or voice note can
        # match the history that explains it.
        context.retrieved = retriever.retrieve(message, query_text=context.effective_text)
        context.evidence = [item.as_dict() for item in context.retrieved]

    return context


def group_is_muted(message: Message, corpus: Corpus) -> bool:
    if not message.group_id:
        return False
    return (corpus.member(message.group_id, message.user_id).get("group_muted_by_user") or "") == "1"


def promotions_unwanted(message: Message, corpus: Corpus) -> bool:
    """True when this user has not agreed to marketing from this business.

    Absence of a relationship row counts as unwanted, not as permission. That is
    the asymmetry the labelled data expects: sample_msg_047 is a Myntra offer to
    a user with no recorded relationship at all, and its ground truth is mute.
    Reading "no record" as consent inverts the default in the user's disfavour.
    """
    if not message.business_id:
        return False
    relationship: Row = corpus.relationship(message.user_id, message.business_id)
    if not relationship:
        return True
    return (relationship.get("allows_promotions") or "") != "1"
