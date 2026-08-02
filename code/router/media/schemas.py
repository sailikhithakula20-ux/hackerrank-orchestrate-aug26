"""What we ask the model to pull out of an image or a voice note.

These classes are passed straight to Gemini as `response_schema`, so the field
names and descriptions are the specification the model works from -- they are
prompt surface, not just types.

The fields are chosen so the downstream risk detectors can run over media the
same way they run over text. A scam that lives only inside a poster should be
caught by the same rules as one written in the message body, which means the
extractor has to surface the poster's text, its links, and whether it asks for
money or credentials.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ImageUnderstanding(BaseModel):
    ocr_text: str = Field(
        description="All text visible in the image, transcribed verbatim. Empty if none."
    )
    poster_type: str = Field(
        description=(
            "One of: promotional_poster, official_notice, screenshot, product_photo, "
            "receipt_or_invoice, safety_advisory, personal_photo, other."
        )
    )
    brand_claimed: str = Field(
        default="",
        description="Brand or organisation the image presents itself as, if any. Empty if none.",
    )
    urls_visible: list[str] = Field(
        default_factory=list,
        description="Every web address, domain or QR destination readable in the image.",
    )
    has_qr: bool = Field(description="True if a QR code is present.")
    asks_for_payment: bool = Field(
        description="True if the image asks the viewer to pay, transfer money, or scan to pay."
    )
    asks_for_credentials: bool = Field(
        description=(
            "True only if the image asks the viewer to supply an OTP, PIN, password or "
            "card details. An advisory warning people NOT to share these is false."
        )
    )
    scene_summary: str = Field(
        description="One sentence describing what the image shows, for a reader who cannot see it."
    )

    def to_context(self) -> dict:
        facts = [
            f"image type: {self.poster_type}",
            f"shows: {self.scene_summary}",
        ]
        if self.brand_claimed:
            facts.append(f"presents itself as: {self.brand_claimed}")
        if self.urls_visible:
            facts.append(f"links visible in image: {', '.join(self.urls_visible)}")
        if self.has_qr:
            facts.append("contains a QR code")
        if self.asks_for_payment:
            facts.append("the image asks the viewer to pay")
        if self.asks_for_credentials:
            facts.append("the image asks for an OTP, PIN or card details")
        return {"text": self.ocr_text, "facts": facts, "unavailable": False}


class AudioUnderstanding(BaseModel):
    transcript: str = Field(
        description=(
            "Literal transcription of what is said, in the language spoken. Preserve "
            "Hindi-English code-switching exactly as spoken; do NOT translate here."
        )
    )
    detected_language: str = Field(
        description="Language(s) spoken, e.g. 'English', 'Hindi', 'Hindi-English mix'."
    )
    english_gloss: str = Field(
        description="English translation, only if the transcript is not already English."
    )
    speaker_relationship_hint: str = Field(
        default="",
        description="Any clue to who is speaking and how they know the listener.",
    )
    asks_for_credentials: bool = Field(
        description="True if the speaker asks for an OTP, PIN, password or card details."
    )
    asks_for_payment: bool = Field(
        description="True if the speaker asks the listener to pay or transfer money."
    )
    urgency_cue: bool = Field(
        description="True if the speaker signals this needs attention now."
    )
    summary: str = Field(description="One sentence saying what the speaker wants.")

    def to_context(self) -> dict:
        facts = [
            f"voice note, language: {self.detected_language}",
            f"speaker wants: {self.summary}",
        ]
        if self.speaker_relationship_hint:
            facts.append(f"relationship clue: {self.speaker_relationship_hint}")
        if self.urgency_cue:
            facts.append("the speaker signals urgency")
        if self.asks_for_payment:
            facts.append("the speaker asks for money")
        if self.asks_for_credentials:
            facts.append("the speaker asks for an OTP, PIN or card details")

        # The transcript feeds the risk detectors, so keep the literal words. The
        # gloss is appended only when it adds something, so Hinglish keyword
        # matching still works on the original.
        text = self.transcript
        if self.english_gloss and self.english_gloss.strip() != self.transcript.strip():
            text = f"{self.transcript}\n[English: {self.english_gloss}]"
        return {"text": text, "facts": facts, "unavailable": False}


UNAVAILABLE = {"text": "", "facts": [], "unavailable": True}
