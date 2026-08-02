"""Reading the attached images and voice notes.

15 of the 110 messages carry an image and 8 carry a voice note, and for several
of them the media *is* the message -- the text field is empty. Gemini handles
image and audio natively, so one model covers both.

Results are cached to disk keyed by file content, so the 33 extractions happen
once and every later run is free and reproducible.
"""

from .cache import MediaCache
from .extract import MediaExtractor
from .schemas import AudioUnderstanding, ImageUnderstanding

__all__ = ["MediaCache", "MediaExtractor", "AudioUnderstanding", "ImageUnderstanding"]
