"""
PDF processor using pdfplumber + PyMuPDF.

Strategy
────────
1. pdfplumber   → high-fidelity text extraction + table detection.
   Respects column layouts and preserves reading order better than
   raw PDF text operators.

2. PyMuPDF (fitz) → document outline (TOC), heading detection, and
   embedded image extraction for OCR.

3. Embedded images → extracted via PyMuPDF and passed to ocr_utils
   for pytesseract OCR + optional LLM correction + S3 cache.
   Only runs when settings are provided (OCR_LLM_CORRECT, etc.).

Text yield detection
────────────────────
is_scanned(path) measures average characters extracted per page.
Used by the factory to decide whether to fall back to Docling with OCR.
Threshold: < 100 chars/page across the first 3 pages = likely scanned.
"""
from __future__ import annotations

import re
from pathlib import Path

import pdfplumber
import structlog

from app.domain.exceptions import DocumentProcessingError
from app.domain.models import DocType
from app.infrastructure.document_processor.base import DocumentProcessor, ParsedSection

logger = structlog.get_logger(__name__)

_SCANNED_CHARS_THRESHOLD = 100  # chars/page below this = likely scanned


class PdfProcessor(DocumentProcessor):

    def __init__(self, settings=None) -> None:
        self._settings = settings

    @property
    def supported_type(self) -> DocType:
        return DocType.PDF

    def process(self, path: Path) -> list[ParsedSection]:
        try:
            return self._extract(path)
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to process PDF {path.name}: {exc}"
            ) from exc

    def _extract(self, path: Path) -> list[ParsedSection]:
        sections: list[ParsedSection] = []
        current_heading: str | None = None

        with pdfplumber.open(path) as pdf:
            toc = self._extract_toc(path)

            for page_num, page in enumerate(pdf.pages, start=1):
                # ── Tables ────────────────────────────────────────────────────
                tables = page.find_tables()
                table_bboxes = [t.bbox for t in tables]

                for table in tables:
                    md = self._table_to_markdown(table.extract())
                    if md:
                        sections.append(ParsedSection(
                            text=md,
                            section_heading=current_heading,
                            page=page_num,
                            is_table=True,
                            metadata={"element_type": "table",
                                      "mimetype": "application/pdf"},
                        ))

                # ── Body text (excluding table regions) ───────────────────────
                non_table_page = page
                for bbox in table_bboxes:
                    try:
                        non_table_page = non_table_page.outside_bbox(bbox)
                    except Exception:
                        pass

                raw_text: str = non_table_page.extract_text(
                    layout=True, x_tolerance=3, y_tolerance=3
                ) or ""

                for para in self._split_paragraphs(raw_text):
                    if not para.strip():
                        continue
                    if self._looks_like_heading(para, toc):
                        current_heading = para.strip()
                        continue
                    sections.append(ParsedSection(
                        text=para.strip(),
                        section_heading=current_heading,
                        page=page_num,
                        metadata={"element_type": "paragraph",
                                  "mimetype": "application/pdf"},
                    ))

        # ── Embedded images via PyMuPDF ───────────────────────────────────────
        if self._settings is not None:
            for img_section in self._extract_image_sections(path):
                sections.append(img_section)

        logger.debug("pdf_processed", file=path.name, sections=len(sections))
        return sections

    # ── Image extraction ──────────────────────────────────────────────────────

    def _extract_image_sections(self, path: Path) -> list[ParsedSection]:
        """Extract embedded images from the PDF and OCR them."""
        import fitz  # PyMuPDF

        sections: list[ParsedSection] = []
        try:
            doc = fitz.open(str(path))
            seen_xrefs: set[int] = set()

            for page_num, page in enumerate(doc, start=1):
                for img in page.get_images(full=True):
                    xref = img[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)

                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                    except Exception:
                        continue

                    ocr_text = self._ocr(image_bytes)
                    if ocr_text:
                        sections.append(ParsedSection(
                            text=ocr_text,
                            section_heading=None,
                            page=page_num,
                            metadata={
                                "element_type": "image_ocr",
                                "mimetype": "application/pdf",
                            },
                        ))

            doc.close()
        except Exception as exc:
            logger.warning("pdf_image_extraction_failed", error=str(exc))

        return sections

    def _ocr(self, image_bytes: bytes) -> str:
        try:
            from app.infrastructure.document_processor.ocr_utils import process_image
            result = process_image(image_bytes, self._settings)
            return result["corrected_ocr"] or result["raw_ocr"]
        except Exception as exc:
            logger.warning("pdf_image_ocr_failed", error=str(exc))
            return ""

    # ── Text yield detection ──────────────────────────────────────────────────

    @staticmethod
    def is_scanned(path: Path, threshold: int = _SCANNED_CHARS_THRESHOLD) -> bool:
        """
        Returns True if the PDF has very little embedded text — likely scanned.
        Checks the first 3 pages; average chars/page below threshold = scanned.
        """
        try:
            with pdfplumber.open(path) as pdf:
                pages = pdf.pages[:3]
                if not pages:
                    return False
                total = sum(len((p.extract_text() or "").strip()) for p in pages)
                return (total / len(pages)) < threshold
        except Exception:
            return False

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_toc(path: Path) -> set[str]:
        try:
            import fitz
            doc = fitz.open(str(path))
            toc = {entry[1].strip() for entry in doc.get_toc()}
            doc.close()
            return toc
        except Exception:
            return set()

    @staticmethod
    def _looks_like_heading(text: str, toc: set[str]) -> bool:
        stripped = text.strip()
        if stripped in toc:
            return True
        words = stripped.split()
        if len(words) > 8:
            return False
        if stripped.endswith("."):
            return False
        if stripped.isupper() or stripped.istitle():
            return True
        return False

    @staticmethod
    def _split_paragraphs(text: str) -> list[str]:
        return re.split(r"\n{2,}", text)

    @staticmethod
    def _table_to_markdown(rows: list[list[str | None]]) -> str:
        if not rows or not rows[0]:
            return ""
        cleaned = [
            [str(cell).strip() if cell is not None else "" for cell in row]
            for row in rows
        ]
        header = cleaned[0]
        separator = ["---"] * len(header)
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in cleaned[1:]:
            padded = (row + [""] * len(header))[: len(header)]
            lines.append("| " + " | ".join(padded) + " |")
        return "\n".join(lines)
