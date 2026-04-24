"""
Processor factory — resolves the correct processor from a file extension.

Routing rules
─────────────
  .jpg / .jpeg / .png
    → OcrProcessor (always)

  .pdf
    → tiered detection (when settings provided):
        1. Check text yield (PdfProcessor.is_scanned)
        2. If scanned  → DoclingProcessor(mode="ocr")   [ML + OCR]
        3. If USE_DOCLING=true → DoclingProcessor(mode="text") [ML layout + accurate tables]
        4. Default     → PdfProcessor(settings)         [pdfplumber + image OCR]

  .docx
    → DoclingProcessor   (when USE_DOCLING=true) — handles text boxes, footnotes
    → DocxProcessor(settings) — python-docx + embedded image OCR

  .html / .htm
    → HtmlProcessor(settings) — BS4 + html2text + embedded image OCR
"""
from pathlib import Path

from app.domain.exceptions import UnsupportedDocumentTypeError
from app.domain.models import DocType
from app.infrastructure.document_processor.base import DocumentProcessor
from app.infrastructure.document_processor.docx_processor import DocxProcessor
from app.infrastructure.document_processor.html_processor import HtmlProcessor
from app.infrastructure.document_processor.pdf_processor import PdfProcessor

_EXTENSION_MAP: dict[str, DocType] = {
    ".pdf":  DocType.PDF,
    ".docx": DocType.DOCX,
    ".doc":  DocType.DOCX,
    ".html": DocType.HTML,
    ".htm":  DocType.HTML,
    ".jpg":  DocType.IMAGE,
    ".jpeg": DocType.IMAGE,
    ".png":  DocType.IMAGE,
}

# Stateless fallbacks — used only when no settings are passed
_DEFAULT_PROCESSORS: dict[DocType, DocumentProcessor] = {
    DocType.PDF:  PdfProcessor(),
    DocType.DOCX: DocxProcessor(),
    DocType.HTML: HtmlProcessor(),
}


def get_processor(path: Path, settings=None) -> DocumentProcessor:
    ext = path.suffix.lower()
    doc_type = _EXTENSION_MAP.get(ext)

    if doc_type is None:
        raise UnsupportedDocumentTypeError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(_EXTENSION_MAP.keys())}"
        )

    # ── Image: always OCR ────────────────────────────────────────────────────
    if doc_type == DocType.IMAGE:
        if settings is None:
            raise UnsupportedDocumentTypeError(
                "Image OCR requires settings. Pass settings to get_processor()."
            )
        from app.infrastructure.document_processor.ocr_processor import OcrProcessor
        return OcrProcessor(settings)

    # ── PDF: tiered detection ─────────────────────────────────────────────────
    if doc_type == DocType.PDF:
        if settings is not None:
            if PdfProcessor.is_scanned(path):
                # Scanned PDF — Docling with full ML pipeline + OCR
                from app.infrastructure.document_processor.docling_processor import DoclingProcessor
                return DoclingProcessor(mode="ocr")
            if settings.use_docling:
                # Born-digital complex layout — Docling with accurate table model
                from app.infrastructure.document_processor.docling_processor import DoclingProcessor
                return DoclingProcessor(mode="text")
        # Default — pdfplumber (fast, good for clean PDFs) + image OCR
        return PdfProcessor(settings)

    # ── DOCX ─────────────────────────────────────────────────────────────────
    if doc_type == DocType.DOCX:
        if settings is not None and settings.use_docling:
            from app.infrastructure.document_processor.docling_processor import DoclingProcessor
            return DoclingProcessor(mode="text")
        return DocxProcessor(settings)

    # ── HTML ─────────────────────────────────────────────────────────────────
    if doc_type == DocType.HTML:
        return HtmlProcessor(settings)

    return _DEFAULT_PROCESSORS[doc_type]


def supported_extensions() -> list[str]:
    return list(_EXTENSION_MAP.keys())
