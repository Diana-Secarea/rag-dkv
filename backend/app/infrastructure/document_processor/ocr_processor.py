"""
OCR processor for standalone JPG / PNG image files.

Delegates to ocr_utils.process_image() for the full pipeline:
  SHA256 cache lookup → pytesseract OCR → LLM correction → cache write

Returns a single ParsedSection with corrected OCR text.
"""
from __future__ import annotations

from pathlib import Path

import structlog

from app.domain.exceptions import DocumentProcessingError
from app.domain.models import DocType
from app.infrastructure.document_processor.base import DocumentProcessor, ParsedSection
from app.infrastructure.document_processor.ocr_utils import process_image

logger = structlog.get_logger(__name__)


class OcrProcessor(DocumentProcessor):

    def __init__(self, settings) -> None:
        self._settings = settings

    @property
    def supported_type(self) -> DocType:
        return DocType.IMAGE

    def process(self, path: Path) -> list[ParsedSection]:
        try:
            image_bytes = path.read_bytes()
            result = process_image(image_bytes, self._settings)
            text = result["corrected_ocr"] or result["raw_ocr"]
            if not text.strip():
                return []
            logger.info("ocr_complete", file=path.name, confidence=result["confidence"])
            return [ParsedSection(
                text=text.strip(),
                section_heading=None,
                page=1,
                metadata={
                    "raw_ocr": result["raw_ocr"],
                    "confidence": result["confidence"],
                    "element_type": "image_ocr",
                    "mimetype": "image/jpeg",
                    "headings": [],
                },
            )]
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(f"OCR failed for {path.name}: {exc}") from exc
