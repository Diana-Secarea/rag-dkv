"""
Unstructured.io-based document processor.

Replaces the entire custom processor layer (PdfProcessor, DocxProcessor,
HtmlProcessor, OcrProcessor) with a single unstructured.partition() call.

Supported formats (via unstructured extras)
───────────────────────────────────────────
  PDF   — text, tables, images, multi-column, scanned
  DOCX  — text, tables, text boxes, footnotes, images
  HTML  — text, tables, images
  JPG/PNG — OCR via tesseract
  XLSX, PPTX, email, markdown — all handled natively

Strategy selection
──────────────────
  "auto"     — unstructured picks based on document content (default)
  "fast"     — embedded text only, no ML, fastest
  "hi_res"   — ML layout detection + table transformer model, best quality
  "ocr_only" — full OCR on every page regardless of embedded text

Tiered routing (mirrors our PdfProcessor.is_scanned logic):
  scanned PDF detected  →  "hi_res"  (ML + OCR)
  use_hi_res=True       →  "hi_res"  (complex layouts / tables)
  default               →  "auto"

Element type mapping (unstructured → ParsedSection)
────────────────────────────────────────────────────
  Title, Header          → heading (updates current_heading context)
  NarrativeText, Text    → paragraph
  Table                  → table (is_table=True, Markdown)
  ListItem               → list_item
  Image                  → image_ocr (unstructured OCRs inline)
  Footer, PageBreak      → skipped
"""
from __future__ import annotations

from pathlib import Path

import structlog

from app.domain.exceptions import DocumentProcessingError
from app.domain.models import DocType
from app.infrastructure.document_processor.base import ParsedSection

logger = structlog.get_logger(__name__)

# Element types that update the heading context
_HEADING_TYPES = {"Title", "Header"}

# Element types to skip entirely
_SKIP_TYPES = {"Footer", "PageBreak", "PageNumber", "EmailAddress"}

# Unstructured type → our element_type label
_TYPE_MAP = {
    "NarrativeText": "paragraph",
    "Text":          "paragraph",
    "ListItem":      "list_item",
    "Image":         "image_ocr",
    "Table":         "table",
    "Title":         "heading",
    "Header":        "heading",
    "Caption":       "caption",
    "FigureCaption": "caption",
    "CodeSnippet":   "code",
    "Formula":       "formula",
}

_MIMETYPE_MAP = {
    ".pdf":  "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc":  "application/msword",
    ".html": "text/html",
    ".htm":  "text/html",
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png":  "image/png",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


class UnstructuredProcessor:
    """
    Single processor for all file formats via unstructured.partition().

    Usage:
        processor = UnstructuredProcessor(settings)
        sections = processor.process(path)
    """

    def __init__(self, settings=None) -> None:
        self._settings = settings

    def process(self, path: Path) -> list[ParsedSection]:
        try:
            return self._extract(path)
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"unstructured failed to process {path.name}: {exc}"
            ) from exc

    def _extract(self, path: Path) -> list[ParsedSection]:
        from unstructured.partition.auto import partition

        strategy = self._pick_strategy(path)
        mimetype = _MIMETYPE_MAP.get(path.suffix.lower(), "application/octet-stream")

        logger.info(
            "unstructured_partition_start",
            file=path.name,
            strategy=strategy,
        )

        elements = partition(
            filename=str(path),
            strategy=strategy,
            include_page_breaks=False,
            # Enable table extraction in hi_res mode
            pdf_infer_table_structure=(strategy == "hi_res"),
        )

        sections: list[ParsedSection] = []
        current_heading: str | None = None
        current_headings: list[str] = []

        for el in elements:
            el_type = type(el).__name__

            if el_type in _SKIP_TYPES:
                continue

            text = str(el).strip()
            if not text:
                continue

            # ── Headings: update context ──────────────────────────────────────
            if el_type in _HEADING_TYPES:
                current_heading = text
                current_headings = self._update_headings(current_headings, text, el)
                sections.append(ParsedSection(
                    text=text,
                    section_heading=None,
                    page=self._page_of(el),
                    metadata={
                        "element_type": "heading",
                        "headings": list(current_headings),
                        "section_path": " > ".join(current_headings),
                        "mimetype": mimetype,
                    },
                ))
                continue

            # ── Tables: convert to Markdown ───────────────────────────────────
            if el_type == "Table":
                md = self._table_to_markdown(el)
                if md:
                    sections.append(ParsedSection(
                        text=md,
                        section_heading=current_heading,
                        page=self._page_of(el),
                        is_table=True,
                        metadata={
                            "element_type": "table",
                            "headings": list(current_headings),
                            "section_path": " > ".join(current_headings),
                            "mimetype": mimetype,
                        },
                    ))
                continue

            # ── Everything else (text, list items, images, captions) ──────────
            sections.append(ParsedSection(
                text=text,
                section_heading=current_heading,
                page=self._page_of(el),
                is_table=False,
                metadata={
                    "element_type": _TYPE_MAP.get(el_type, "paragraph"),
                    "headings": list(current_headings),
                    "section_path": " > ".join(current_headings),
                    "mimetype": mimetype,
                },
            ))

        logger.info(
            "unstructured_partition_done",
            file=path.name,
            strategy=strategy,
            sections=len(sections),
        )
        return sections

    # ── Strategy selection ────────────────────────────────────────────────────

    def _pick_strategy(self, path: Path) -> str:
        ext = path.suffix.lower()

        # Images always need OCR
        if ext in (".jpg", ".jpeg", ".png"):
            return "ocr_only"

        # Non-PDF formats work well with auto
        if ext not in (".pdf",):
            return "auto"

        # PDF: check if scanned
        if self._is_scanned_pdf(path):
            return "hi_res"

        # PDF: hi_res requested for complex layouts / tables
        if self._settings is not None and getattr(self._settings, "use_hi_res", False):
            return "hi_res"

        return "auto"

    @staticmethod
    def _is_scanned_pdf(path: Path, threshold: int = 100) -> bool:
        """Returns True if PDF has very little embedded text — likely scanned."""
        try:
            import pdfplumber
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
    def _page_of(element) -> int | None:
        try:
            return element.metadata.page_number
        except AttributeError:
            return None

    @staticmethod
    def _update_headings(
        current: list[str], text: str, element
    ) -> list[str]:
        """
        Update heading stack based on element category depth.
        Unstructured uses 'category_depth' on Title elements (0 = top level).
        """
        try:
            depth = element.metadata.category_depth or 0
        except AttributeError:
            depth = 0
        return current[:depth] + [text]

    @staticmethod
    def _infer_doc_type(path: Path):
        from app.domain.models import DocType
        ext = path.suffix.lower()
        mapping = {
            ".pdf": DocType.PDF,
            ".docx": DocType.DOCX, ".doc": DocType.DOCX,
            ".html": DocType.HTML, ".htm": DocType.HTML,
            ".jpg": DocType.IMAGE, ".jpeg": DocType.IMAGE, ".png": DocType.IMAGE,
        }
        return mapping.get(ext, DocType.PDF)

    @staticmethod
    def _table_to_markdown(element) -> str:
        """
        Convert an unstructured Table element to Markdown.
        Prefers the HTML representation (richer) then falls back to text.
        """
        try:
            # unstructured stores table as HTML in metadata
            html = getattr(element.metadata, "text_as_html", None)
            if html:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(html, "lxml")
                rows_data: list[list[str]] = []
                for row in soup.find_all("tr"):
                    cells = row.find_all(["th", "td"])
                    rows_data.append([c.get_text(" ", strip=True) for c in cells])

                if not rows_data:
                    return str(element).strip()

                width = max(len(r) for r in rows_data)
                rows_data = [(r + [""] * width)[:width] for r in rows_data]
                header = rows_data[0]
                lines = [
                    "| " + " | ".join(header) + " |",
                    "| " + " | ".join(["---"] * width) + " |",
                ]
                for row in rows_data[1:]:
                    lines.append("| " + " | ".join(row) + " |")
                return "\n".join(lines)
        except Exception:
            pass

        return str(element).strip()
