"""
Language detection utility.

Uses langdetect for detection with a fallback to "unknown" on failure.
Short messages (< 10 chars) are too unreliable to classify.
"""
from __future__ import annotations

import structlog

logger = structlog.get_logger(__name__)


def detect_language(text: str) -> str:
    """
    Detect the language of a text string.

    Returns an ISO 639-1 code (e.g. "en", "de") or "unknown" on failure.
    """
    if len(text.strip()) < 10:
        return "unknown"

    try:
        from langdetect import detect, LangDetectException
        return detect(text)
    except Exception:
        return "unknown"
