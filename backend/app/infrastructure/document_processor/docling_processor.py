"""
Docling-based document processor for PDF and DOCX.

Two modes
─────────
  "text"  (default) — born-digital PDFs with embedded text streams.
    do_ocr=False, force_backend_text bypassed, table structure model ON.
    Fast. Correct for legal/office PDFs produced by word processors.

  "ocr"   — scanned PDFs where pages are images with no embedded text.
    do_ocr=True, full ML visual layout detection enabled.
    Slow (5-30s per page). Only use when text yield is near zero.

Table structure
───────────────
Always enabled with mode="accurate". Docling runs a dedicated table
recognition model that handles merged cells, spanning headers, and
multi-page tables — none of which pdfplumber can handle reliably.

DOCX
────
Docling reads the full Open XML format: text boxes, footnotes, endnotes,
headers, footers, floating elements — all invisible to python-docx.
Enabled via USE_DOCLING=true in settings.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import structlog

from app.domain.exceptions import DocumentProcessingError
from app.domain.models import DocType
from app.infrastructure.document_processor.base import DocumentProcessor, ParsedSection

logger = structlog.get_logger(__name__)

_MIMETYPE_MAP = {
    ".pdf":  "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc":  "application/msword",
}

_HEADING_LABELS = {"section_header", "title", "heading"}


class DoclingProcessor(DocumentProcessor):

    def __init__(self, mode: Literal["text", "ocr"] = "text") -> None:
        self._mode = mode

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
                f"Docling failed to process {path.name}: {exc}"
            ) from exc

    def _extract(self, path: Path) -> list[ParsedSection]:
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            TableStructureOptions,
        )

        # ── Configure PDF pipeline ────────────────────────────────────────────
        pdf_opts = PdfPipelineOptions()
        pdf_opts.do_table_structure = True
        pdf_opts.table_structure_options = TableStructureOptions(mode="accurate")

        if self._mode == "ocr":
            pdf_opts.do_ocr = True
        else:
            pdf_opts.do_ocr = False

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
            }
        )

        result = converter.convert(str(path))
        doc = result.document

        sections: list[ParsedSection] = []
        current_headings: list[str] = []
        mimetype = _MIMETYPE_MAP.get(path.suffix.lower(), "application/octet-stream")

        for item, _level in doc.iterate_items():
            label = str(getattr(item, "label", "")).lower()
            text = item.text.strip() if hasattr(item, "text") else ""

            # ── Headings ─────────────────────────────────────────────────────
            if any(h in label for h in _HEADING_LABELS):
                if text:
                    depth = getattr(item, "level", None) or len(current_headings) + 1
                    current_headings = current_headings[: depth - 1] + [text]
                continue

            # ── Tables ───────────────────────────────────────────────────────
            if "table" in label:
                md = self._table_to_markdown(item)
                if md:
                    sections.append(ParsedSection(
                        text=md,
                        section_heading=current_headings[-1] if current_headings else None,
                        page=self._page_of(item),
                        is_table=True,
                        metadata={
                            "headings": list(current_headings),
                            "element_type": "table",
                            "section_path": " > ".join(current_headings),
                            "mimetype": mimetype,
                        },
                    ))
                continue

            # ── Text, list items, captions ────────────────────────────────────
            if not text:
                continue

            sections.append(ParsedSection(
                text=text,
                section_heading=current_headings[-1] if current_headings else None,
                page=self._page_of(item),
                metadata={
                    "headings": list(current_headings),
                    "element_type": label or "paragraph",
                    "section_path": " > ".join(current_headings),
                    "mimetype": mimetype,
                },
            ))

        logger.debug(
            "docling_processed", file=path.name, mode=self._mode, sections=len(sections)
        )
        return sections

    @staticmethod
    def _page_of(item) -> int | None:
        try:
            prov = item.prov
            if prov:
                return prov[0].page_no
        except (AttributeError, IndexError):
            pass
        return None

    @staticmethod
    def _table_to_markdown(table_item) -> str:
        try:
            df = table_item.export_to_dataframe()
            if df is None or df.empty:
                return ""
            headers = list(df.columns)
            lines = [
                "| " + " | ".join(str(h) for h in headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
            for _, row in df.iterrows():
                lines.append("| " + " | ".join(str(v) for v in row) + " |")
            return "\n".join(lines)
        except Exception:
            return ""
