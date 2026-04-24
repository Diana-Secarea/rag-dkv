"""
DOCX processor using python-docx.

Extracts:
  • Paragraph text with heading level detection (Heading 1–6)
  • Tables → Markdown grid format
  • Embedded images → OCR via ocr_utils (requires settings)

Image extraction
────────────────
Walks every <w:drawing> and legacy <v:imagedata> element in each paragraph.
Resolves the relationship ID to raw image bytes, then delegates to
ocr_utils.process_image() for OCR + LLM correction + S3 cache.
"""
from __future__ import annotations

import io
from pathlib import Path

import structlog
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.domain.exceptions import DocumentProcessingError
from app.domain.models import DocType
from app.infrastructure.document_processor.base import DocumentProcessor, ParsedSection

logger = structlog.get_logger(__name__)


class DocxProcessor(DocumentProcessor):

    def __init__(self, settings=None) -> None:
        self._settings = settings

    @property
    def supported_type(self) -> DocType:
        return DocType.DOCX

    def process(self, path: Path) -> list[ParsedSection]:
        try:
            return self._extract(path)
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to process DOCX {path.name}: {exc}"
            ) from exc

    def _extract(self, path: Path) -> list[ParsedSection]:
        doc = Document(str(path))
        sections: list[ParsedSection] = []
        current_heading: str | None = None

        for child in doc.element.body:
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

            if tag == "tbl":
                table = Table(child, doc)
                md = self._table_to_markdown(table)
                if md:
                    sections.append(ParsedSection(
                        text=md,
                        section_heading=current_heading,
                        is_table=True,
                        metadata={"element_type": "table"},
                    ))

            elif tag == "p":
                para = Paragraph(child, doc)

                # ── Embedded images ────────────────────────────────────────
                for img_bytes in self._iter_images(child, doc):
                    ocr_text = self._ocr(img_bytes)
                    if ocr_text:
                        sections.append(ParsedSection(
                            text=ocr_text,
                            section_heading=current_heading,
                            metadata={"element_type": "image_ocr"},
                        ))

                # ── Text ───────────────────────────────────────────────────
                text = para.text.strip()
                if not text:
                    continue

                style_name = para.style.name if para.style else ""
                if self._is_heading(style_name):
                    current_heading = text
                    sections.append(ParsedSection(
                        text=text,
                        section_heading=None,
                        metadata={"element_type": "heading"},
                    ))
                else:
                    sections.append(ParsedSection(
                        text=text,
                        section_heading=current_heading,
                        metadata={"element_type": "paragraph"},
                    ))

        logger.debug("docx_processed", file=path.name, sections=len(sections))
        return sections

    # ── Image extraction ──────────────────────────────────────────────────────

    @staticmethod
    def _iter_images(para_element, doc: Document):
        """Yield raw image bytes for every embedded image in a paragraph."""
        for drawing in para_element.iter(qn("w:drawing")):
            for blip in drawing.iter(qn("a:blip")):
                r_embed = blip.get(qn("r:embed"))
                if not r_embed:
                    continue
                rel = doc.part.rels.get(r_embed)
                if rel is None or "image" not in rel.reltype:
                    continue
                try:
                    yield rel.target_part.blob
                except Exception:
                    continue

        # Legacy images via <v:imagedata>
        for imagedata in para_element.iter(qn("v:imagedata")):
            r_id = imagedata.get(qn("r:id"))
            if not r_id:
                continue
            rel = doc.part.rels.get(r_id)
            if rel is None:
                continue
            try:
                yield rel.target_part.blob
            except Exception:
                continue

    def _ocr(self, image_bytes: bytes) -> str:
        if self._settings is None:
            return ""
        try:
            from app.infrastructure.document_processor.ocr_utils import process_image
            result = process_image(image_bytes, self._settings)
            return result["corrected_ocr"] or result["raw_ocr"]
        except Exception as exc:
            logger.warning("docx_image_ocr_failed", error=str(exc))
            return ""

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _is_heading(style_name: str) -> bool:
        return style_name.startswith("Heading") or style_name.startswith("Überschrift")

    @staticmethod
    def _table_to_markdown(table: Table) -> str:
        rows = [
            [cell.text.strip() for cell in row.cells]
            for row in table.rows
        ]
        if not rows:
            return ""
        header = rows[0]
        separator = ["---"] * len(header)
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in rows[1:]:
            padded = (row + [""] * len(header))[: len(header)]
            lines.append("| " + " | ".join(padded) + " |")
        return "\n".join(lines)
