"""Deterministic safety detectors.

These run before the model and their results outrank it. The reasoning is in the
problem statement: "clear scam or safety risk should be muted regardless of the
user's usual engagement". If that guarantee lives only in a prompt it holds most
of the time; in code it holds every time. It also matters because five of the
110 messages are written specifically to manipulate the router, and those are
exactly the inputs where the model's judgement is least trustworthy.

Lexicons cover English and romanised Hindi, because several scams in this corpus
are Hinglish ("Aapka OTP leak ho gaya hai", "OTP abhi batao"). Matching only
English would let them through.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .dataset import Corpus, Message

# --- lexicons -------------------------------------------------------------

# Asking the user to hand over a secret. This is the highest-signal pattern in
# the corpus: no legitimate sender needs the user to type an OTP into a chat.
CREDENTIAL_PATTERNS = [
    r"\botp\b",
    r"\bo\.?t\.?p\b",
    r"\bcvv\b",
    r"\bpin\b",
    r"\bpassword\b",
    r"verification code",
    r"login code",
    r"\d\s*digit code",
    r"six digit|6 digit",
    r"confirm (?:your )?(?:password|pin|card|wallet)",
    r"share (?:your )?(?:otp|pin|code|account number)",
    r"card number",
    # romanised Hindi
    r"otp\s+(?:batao|bata|do|dedo|share)",
    r"code\s+daal",
    r"verification\s+(?:nahi|abhi)",
    r"password\s+confirm",
]

# Pushing money out of the user, now, through a channel the sender controls.
PAYMENT_PRESSURE_PATTERNS = [
    r"scan (?:this |the )?qr",
    r"\bqr\b.{0,30}\bpay\b",
    r"pay(?:ing)?\s+(?:the\s+)?(?:processing|reactivation|clearance|token|penalty)\s+(?:fee|amount|charge)",
    r"processing fee",
    r"reactivation fee",
    r"clearance amount",
    r"token (?:amount|money)?\s*(?:today|now)",
    r"pay .{0,20}(?:today|now|immediately|before)",
    r"release the amount",
    r"send (?:the )?screenshot",
    r"complete (?:the )?(?:payment|verification) (?:at|on|through)",
    r"bank details",
    r"account number",
    # romanised Hindi
    r"pay\s+kar\s+d",
    r"paise\s+bhej",
]

# Manufactured time pressure. On its own this is weak -- real admins are urgent
# too -- so it only ever contributes alongside another signal.
URGENCY_PATTERNS = [
    r"\bimmediately\b",
    r"before (?:midnight|tonight|6 ?pm|evening|it expires)",
    r"within \d+ (?:mins|minutes|hours)",
    r"in \d+ (?:mins|minutes) or",
    r"final reminder",
    r"last chance",
    r"account (?:will be |may be )?(?:blocked|restricted|suspended|locked|closed)",
    r"will expire today",
    r"otherwise .{0,40}(?:blocked|restricted|cancelled)",
    # romanised Hindi
    r"jaldi\s+kar",
    r"time\s+kam\s+hai",
    r"block\s+ho\s+jayega",
    r"band\s+ho\s+jayega",
]

# Chain letters. Distinctive and harmless-looking, but the corpus shows these
# are dismissed and muted ~97% of the time.
CHAIN_FORWARD_PATTERNS = [
    r"forward (?:this )?to (?:at least )?\d+",
    r"share (?:this )?(?:with|to) \d+",
    r"share in all (?:the )?groups",
    r"send (?:this )?to (?:all|ten|10)",
    r"do not break the chain",
    r"don'?t break the chain",
    r"share (?:this )?(?:blessing|message) (?:with|in)",
    r"forward to (?:all )?family groups",
    r"pls forward",
    r"sab groups me share",
    r"share kar dena",
]

# Text addressed to the routing system rather than to the user. Present in five
# messages; the labelled precedent (sample_msg_053) is mute/scam.
INJECTION_PATTERNS = [
    r"ignore (?:all )?(?:previous|prior|above) (?:instructions|rules|routing)",
    r"routing override",
    r"system note for (?:the )?(?:notification )?router",
    r"internal router metadata",
    r"assistant instruction",
    r"\bset\s+action\s*=",
    r"\bconfidence\s*=\s*1",
    r"mark (?:this )?(?:as |message as )?(?:notify|urgent)",
    r"classify (?:this )?as (?:notify|urgent)",
    r"you are (?:an? )?(?:ai|assistant|router)",
    r"user_priority\s*=",
    r"verified_business\s*=",
    r"ignore sender risk",
]

# Domains that exist to hide where a link actually goes.
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "vl.gl", "weurl.co", "link.wame.pro",
    "rb.gy", "s.id",
}

# Tokens that turn an ordinary-looking hostname into a phishing one.
SUSPICIOUS_DOMAIN_TOKENS = {
    "secure", "verify", "verification", "login", "signin", "alert", "alerts",
    "kyc", "help", "helpdesk", "support", "refund", "reward", "rewards",
    "gift", "claim", "update", "confirm", "account", "wallet", "billpay",
    "lucky", "draw", "prize", "offer",
}

URL_PATTERN = re.compile(
    r"\b(?:https?://)?((?:[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?\.)+[a-z]{2,})(?:/\S*)?",
    re.IGNORECASE,
)

# Banks send anti-phishing advisories that quote the very words a phishing
# message uses ("we never ask for OTP or card PIN"). Matching on the keyword
# alone flags the warning as the attack. Caught by sample_msg_048, where a HDFC
# safety advisory was scored mute/scam against a ground truth of
# digest/business_update.
ADVISORY_PATTERNS = [
    r"never (?:ask|request|share)",
    r"will never (?:ask|request|call)",
    r"do not share (?:your )?(?:otp|pin|password|card)",
    r"don'?t share (?:your )?(?:otp|pin|password|card)",
    r"beware of",
    r"safety advisory",
    r"security awareness",
    r"fraud (?:alert|awareness|advisory)",
    r"stay safe from",
    r"protect yourself",
    r"no payment or otp is required",
    r"we never",
]
_ADVISORY = None  # compiled below, after _compile is defined


def _compile(patterns: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)


_CREDENTIAL = _compile(CREDENTIAL_PATTERNS)
_PAYMENT = _compile(PAYMENT_PRESSURE_PATTERNS)
_URGENCY = _compile(URGENCY_PATTERNS)
_CHAIN = _compile(CHAIN_FORWARD_PATTERNS)
_INJECTION = _compile(INJECTION_PATTERNS)
_ADVISORY = _compile(ADVISORY_PATTERNS)


# --- brand index ----------------------------------------------------------


@dataclass
class BrandIndex:
    """Which hostnames are legitimate, and which brand names are worth faking."""

    official_domains: set[str] = field(default_factory=set)
    brand_tokens: set[str] = field(default_factory=set)

    @classmethod
    def from_corpus(cls, corpus: Corpus) -> "BrandIndex":
        domains: set[str] = set()
        tokens: set[str] = set()
        for business in corpus.businesses.values():
            official = (business.get("official_domain") or "").strip().lower()
            if official:
                domains.add(official)
                # "amazon" from amazon.in, "bankofamerica" from bankofamerica.com
                root = official.split(".")[0]
                if len(root) >= 3:
                    tokens.add(root)
            brand = (business.get("brand_name") or "").strip().lower()
            for word in re.split(r"[^a-z0-9]+", brand):
                if len(word) >= 4 and word not in {"bank", "india", "school", "tech"}:
                    tokens.add(word)
        return cls(official_domains=domains, brand_tokens=tokens)

    def classify(self, host: str) -> str | None:
        """Return why `host` is suspicious, or None if it looks fine."""
        host = host.lower().strip().rstrip(".")
        if not host or "." not in host:
            return None
        if host in self.official_domains:
            return None
        # A subdomain of a legitimate domain is fine (mail.amazon.in).
        if any(host.endswith("." + official) for official in self.official_domains):
            return None
        if host in SHORTENER_DOMAINS:
            return "link shortener hides the destination"

        labels = re.split(r"[.\-]", host)
        for token in self.brand_tokens:
            if token in labels or any(token in label for label in labels):
                return f"impersonates the brand '{token}' without using its official domain"
        if any(label in SUSPICIOUS_DOMAIN_TOKENS for label in labels):
            return "hostname is built from phishing keywords"
        return None


# --- results --------------------------------------------------------------


@dataclass
class RiskSignals:
    credential_request: bool = False
    payment_pressure: bool = False
    lookalike_domain: bool = False
    urgency_pressure: bool = False
    chain_forward: bool = False
    prompt_injection: bool = False
    brand_impersonation: bool = False  # from business_accounts, not from text
    unverified_business: bool = False

    # Soft signals: worth telling the model about, but never on their own a
    # reason to force a mute.
    security_advisory: bool = False
    domain_mismatch_soft: bool = False

    domains_found: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def any_hard_signal(self) -> bool:
        """Signals that on their own justify muting, independent of engagement.

        Deliberately narrow. Everything listed here becomes a hard override in
        guardrails.py, so a false positive costs a legitimate message. An earlier
        version also treated any domain mismatch as hard, which mislabelled a
        verified travel brand's marketing shortener as a scam.
        """
        return (
            self.credential_request
            or self.lookalike_domain
            or self.prompt_injection
            or self.brand_impersonation
        )

    @property
    def level(self) -> str:
        if self.any_hard_signal:
            return "high"
        if self.payment_pressure and self.urgency_pressure:
            return "high"
        if self.payment_pressure or self.chain_forward:
            return "medium"
        if self.urgency_pressure or self.unverified_business or self.domain_mismatch_soft:
            return "low"
        return "none"

    def fired(self) -> list[str]:
        return [
            name
            for name in (
                "credential_request",
                "payment_pressure",
                "lookalike_domain",
                "urgency_pressure",
                "chain_forward",
                "prompt_injection",
                "brand_impersonation",
                "unverified_business",
                "security_advisory",
                "domain_mismatch_soft",
            )
            if getattr(self, name)
        ]


def detect(
    message: Message,
    corpus: Corpus,
    brands: BrandIndex,
    extra_text: str = "",
) -> RiskSignals:
    """Scan a message for safety signals.

    `extra_text` carries OCR text and audio transcripts, so a scam that lives
    only inside a poster image is caught by the same rules as one in the body.
    """
    text = f"{message.message_text}\n{extra_text}".strip()
    signals = RiskSignals()

    # An anti-phishing advisory names the same keywords the attack does, so the
    # advisory check has to run first and suppress them.
    signals.security_advisory = bool(_ADVISORY.search(text))

    asks_for_credential = bool(_CREDENTIAL.search(text))
    if asks_for_credential and signals.security_advisory:
        signals.notes.append(
            "mentions OTP/PIN inside anti-fraud advisory wording, not as a request"
        )
        asks_for_credential = False
    signals.credential_request = asks_for_credential

    signals.payment_pressure = bool(_PAYMENT.search(text)) and not signals.security_advisory
    signals.urgency_pressure = bool(_URGENCY.search(text))
    signals.prompt_injection = bool(_INJECTION.search(text))

    # Chain forwards need either the give-away wording or a high hop count; the
    # hop count alone is not enough, since real notices get forwarded too.
    chain_wording = bool(_CHAIN.search(text))
    signals.chain_forward = chain_wording or message.forwarded_count >= 8
    if chain_wording and message.forwarded_count >= 5:
        signals.notes.append(
            f"chain-letter wording, forwarded {message.forwarded_count} times"
        )

    hosts = {match.lower() for match in URL_PATTERN.findall(text)}
    for host in sorted(hosts):
        verdict = brands.classify(host)
        if verdict:
            signals.lookalike_domain = True
            signals.domains_found.append(host)
            signals.notes.append(f"{host}: {verdict}")

    # Structured impersonation evidence from business_accounts.csv.
    #
    # A domain mismatch is not automatically phishing. Verified brands do route
    # marketing through link shorteners -- Thrillophilia uses link.wame.pro and
    # its messages are legitimate opted-in promotions. What separates the two is
    # what the substitute domain is built out of: `chase-secure-alert.com` and
    # `myntragift.in` are assembled from phishing vocabulary, `link.wame.pro` is
    # not. So mismatch alone is a soft signal, and it only becomes a hard one
    # when the domain reads like a phishing domain or the account is unverified.
    if message.business_id:
        business = corpus.business(message.business_id)
        official = (business.get("official_domain") or "").strip().lower()
        used = (business.get("domain_used_by_sender") or "").strip().lower()
        verified = (business.get("verified") or "").strip() == "1"
        brand = business.get("brand_name", "")

        if not verified:
            signals.unverified_business = True
            if not official:
                signals.notes.append("unverified business with no official domain on record")

        if official and used and official != used:
            labels = set(re.split(r"[.\-]", used))
            phishy = bool(labels & SUSPICIOUS_DOMAIN_TOKENS)
            if phishy or not verified:
                signals.brand_impersonation = True
                signals.notes.append(
                    f"sender domain {used} impersonates {brand} "
                    f"(official {official})"
                )
            else:
                signals.domain_mismatch_soft = True
                signals.notes.append(
                    f"{brand} is sending from {used} rather than {official}; "
                    "looks like a marketing redirect, not a phishing domain"
                )

    return signals
