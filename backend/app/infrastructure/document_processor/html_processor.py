"""
HTML processor using BeautifulSoup4 + html2text.

Strategy
────────
Two-pass approach:
  1. BeautifulSoup structural pass: extracts <table> elements, resolves
     heading hierarchy (h1–h6), strips navigation/header/footer boilerplate,
     and processes <img> tags via OCR (when settings are provided).
  2. html2text pass on remaining content: converts inline markup (bold,
     links, code) to clean Markdown that the LLM can interpret naturally.

Image handling
──────────────
<img> tags are processed before the html2text pass (which ignores images).
Three src formats are handled:
  - data:image/...;base64,...  → decoded directly to bytes
  - relative/absolute local path → read from disk relative to the HTML file
  - http:// / https:// URLs    → skipped (avoid network calls at ingest time)

Each image is passed to ocr_utils.process_image() for OCR + LLM correction.
"""
from __future__ import annotations

import base64
import re
from pathlib import Path

import html2text
import structlog
from bs4 import BeautifulSoup, NavigableString, Tag

from app.domain.exceptions import DocumentProcessingError
from app.domain.models import DocType
from app.infrastructure.document_processor.base import DocumentProcessor, ParsedSection

logger = structlog.get_logger(__name__)

_NOISE_TAGS = {"nav", "footer", "header", "aside", "script", "style", "noscript"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


class HtmlProcessor(DocumentProcessor):

    def __init__(self, settings=None) -> None:
        self._settings = settings
        self._h2t = html2text.HTML2Text()
        self._h2t.ignore_links = False
        self._h2t.ignore_images = True
        self._h2t.body_width = 0
        self._h2t.ul_item_mark = "-"

    @property
    def supported_type(self) -> DocType:
        return DocType.HTML

    def process(self, path: Path) -> list[ParsedSection]:
        try:
            return self._extract(path)
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to process HTML {path.name}: {exc}"
            ) from exc

    def _extract(self, path: Path) -> list[ParsedSection]:
        raw = path.read_bytes()
        soup = BeautifulSoup(raw, "lxml")

        for tag_name in _NOISE_TAGS:
            for el in soup.find_all(tag_name):
                el.decompose()

        for comment in soup.find_all(string=lambda s: isinstance(s, str) and "<!--" in s):
            comment.extract()

        sections: list[ParsedSection] = []
        current_heading: str | None = None
        buffer: list[str] = []

        def flush_buffer() -> None:
            nonlocal buffer
            text = " ".join(buffer).strip()
            if len(text) > 20:
                sections.append(ParsedSection(
                    text=text,
                    section_heading=current_heading,
                ))
            buffer = []

        body = soup.find("main") or soup.find("article") or soup.find("body") or soup

        for element in body.descendants:
            if not isinstance(element, Tag):
                continue

            tag = element.name
            if tag in _NOISE_TAGS:
                continue

            if tag in _HEADING_TAGS:
                flush_buffer()
                heading_text = element.get_text(separator=" ", strip=True)
                if heading_text:
                    current_heading = heading_text
                    sections.append(ParsedSection(
                        text=heading_text,
                        section_heading=None,
                    ))

            elif tag == "img":
                # ── Embedded images ────────────────────────────────────────
                ocr_text = self._ocr_img_tag(element, path)
                if ocr_text:
                    flush_buffer()
                    sections.append(ParsedSection(
                        text=ocr_text,
                        section_heading=current_heading,
                        metadata={"element_type": "image_ocr"},
                    ))

            elif tag == "table":
                flush_buffer()
                md = self._table_to_markdown(element)
                if md:
                    sections.append(ParsedSection(
                        text=md,
                        section_heading=current_heading,
                        is_table=True,
                    ))
                element.decompose()

            elif tag == "p":
                para_md = self._h2t.handle(str(element)).strip()
                if para_md:
                    flush_buffer()
                    sections.append(ParsedSection(
                        text=para_md,
                        section_heading=current_heading,
                    ))

            elif tag in ("ul", "ol"):
                flush_buffer()
                list_md = self._h2t.handle(str(element)).strip()
                if list_md:
                    sections.append(ParsedSection(
                        text=list_md,
                        section_heading=current_heading,
                    ))

        flush_buffer()

        logger.debug("html_processed", file=path.name, sections=len(sections))
        return sections

    # ── Image OCR ─────────────────────────────────────────────────────────────

    def _ocr_img_tag(self, img_tag: Tag, html_path: Path) -> str:
        if self._settings is None:
            return ""

        src = img_tag.get("src", "")
        if not src:
            return ""

        image_bytes = self._resolve_image(src, html_path)
        if not image_bytes:
            return ""

        try:
            from app.infrastructure.document_processor.ocr_utils import process_image
            result = process_image(image_bytes, self._settings)
            return result["corrected_ocr"] or result["raw_ocr"]
        except Exception as exc:
            logger.warning("html_image_ocr_failed", src=src[:60], error=str(exc))
            return ""

    @staticmethod
    def _resolve_image(src: str, html_path: Path) -> bytes | None:
        # data URI: data:image/png;base64,iVBOR...
        if src.startswith("data:image"):
            try:
                _, data = src.split(",", 1)
                return base64.b64decode(data)
            except Exception:
                return None

        # Remote URLs: skip
        if src.startswith("http://") or src.startswith("https://"):
            return None

        # Local path (relative to the HTML file)
        try:
            img_path = (html_path.parent / src).resolve()
            if img_path.exists():
                return img_path.read_bytes()
        except Exception:
            pass

        return None

    @staticmethod
    def _table_to_markdown(table_el: Tag) -> str:
        rows_data: list[list[str]] = []
        for row in table_el.find_all("tr"):
            cells = row.find_all(["th", "td"])
            rows_data.append([c.get_text(separator=" ", strip=True) for c in cells])

        if not rows_data:
            return ""

        width = max(len(r) for r in rows_data)
        rows_data = [(r + [""] * width)[:width] for r in rows_data]

        header = rows_data[0]
        separator = ["---"] * width
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in rows_data[1:]:
            lines.append("| " + " | ".join(row) + " |")

        return "\n".join(lines)
