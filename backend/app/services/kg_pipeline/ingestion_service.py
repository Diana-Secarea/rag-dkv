"""
Document ingestion service.

Pipeline
────────
raw file → DocumentProcessor → [ParsedSection]
         → HybridChunker     → [(text, heading, page)]
           Layer 1: structural boundaries (tables atomic)
           Layer 2: semantic merge (cosine sim > 0.75, fits token budget)
           Layer 3: smart split at lowest-similarity sentence boundary
           Layer 4: breadcrumb prepended to every chunk
         → EmbeddingModel    → [vector]
         → VectorStore       → upsert

Processor routing (via factory):
  .jpg / .jpeg / .png  →  OcrProcessor (OCR + LLM correction + S3 cache)
  .pdf / .docx / .pptx →  DoclingProcessor (when use_docling=True)
                       →  PdfProcessor / DocxProcessor (default)
  .html / .htm         →  LlmHtmlParser (when use_llm_html_parser=True)
                       →  HtmlProcessor (default)

The pipeline is designed to be:
  • Idempotent: re-ingesting the same file replaces existing chunks.
  • Atomic per-document: a failure mid-document doesn't leave partial data.
  • Efficient: embeddings are computed in batches to maximise throughput.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import structlog

from app.core.config import Settings
from app.domain.exceptions import DocumentProcessingError, UnsupportedDocumentTypeError
from app.domain.models import ChunkMetadata, DocumentChunk
from app.infrastructure.document_processor.factory import get_processor
from app.infrastructure.embeddings.base import EmbeddingModel
from app.infrastructure.vector_store.base import VectorStore
from app.services.kg_pipeline.hybrid_chunker import HybridChunker

logger = structlog.get_logger(__name__)


class IngestionService:
    def __init__(
        self,
        vector_store: VectorStore,
        embedding: EmbeddingModel,
        settings: Settings,
    ) -> None:
        self._store = vector_store
        self._embedding = embedding
        self._settings = settings
        self._chunker = HybridChunker(max_tokens=settings.hybrid_chunk_max_tokens)

    async def ingest_file(self, path: Path, user_id: str = "default") -> dict:
        """
        Ingest a single document file.

        Returns a summary dict with chunk count and timing.
        Raises UnsupportedDocumentTypeError or DocumentProcessingError.
        """
        import time
        t0 = time.monotonic()

        logger.info("ingestion_start", file=str(path))

        # 1. Parse document into sections (processor chosen by extension + settings)
        processor = get_processor(path, self._settings)
        sections = await asyncio.get_event_loop().run_in_executor(
            None, processor.process, path
        )

        if not sections:
            logger.warning("no_sections_extracted", file=str(path))
            return {"file": path.name, "chunks": 0, "elapsed_ms": 0}

        # 2. Chunk into token-limited pieces with breadcrumb context
        raw_chunks = await self._chunker.chunk(sections, self._embedding)

        if not raw_chunks:
            logger.warning("no_chunks_produced", file=str(path))
            return {"file": path.name, "chunks": 0, "elapsed_ms": 0}

        doc_type = processor.supported_type
        total = len(raw_chunks)

        # 3. Build DocumentChunk objects — carry through any extra metadata
        #    produced by the processor (headings, element_type, section_path, etc.)
        section_meta_by_index = {
            i: s.metadata
            for i, s in enumerate(sections)
            if s.metadata
        }

        chunks = []
        for i, (text, heading, page) in enumerate(raw_chunks):
            # Pull extra metadata from the source section when available.
            # raw_chunks and sections don't have a 1:1 mapping (chunker may
            # split one section into many), so we use the closest available.
            extra = section_meta_by_index.get(min(i, len(sections) - 1), {})

            chunks.append(DocumentChunk(
                content=text,
                metadata=ChunkMetadata(
                    source=path.name,
                    doc_type=doc_type,
                    section=heading,
                    page=page,
                    chunk_index=i,
                    total_chunks=total,
                    user_id=user_id,
                    extra_payload={
                        k: v for k, v in extra.items()
                        if k not in ("raw_ocr",)  # omit large raw fields
                    },
                ),
            ))

        # 4. Delete existing chunks for this source+user (idempotent re-ingest)
        await self._store.delete_by_source(path.name, user_id=user_id)

        # 5. Embed in batches and upsert
        texts = [c.content for c in chunks]
        embeddings = await self._embedding.embed_documents(texts)

        await self._store.upsert(chunks, embeddings)

        elapsed_ms = round((time.monotonic() - t0) * 1000)
        logger.info(
            "ingestion_complete",
            file=path.name,
            chunks=total,
            elapsed_ms=elapsed_ms,
        )
        return {"file": path.name, "chunks": total, "elapsed_ms": elapsed_ms}

    async def ingest_directory(self, directory: Path) -> list[dict]:
        """
        Ingest all supported files in a directory (non-recursive).

        Returns one summary dict per file, including error entries.
        """
        from app.infrastructure.document_processor.factory import supported_extensions

        exts = set(supported_extensions())
        files = [f for f in directory.iterdir() if f.suffix.lower() in exts]

        if not files:
            logger.warning("no_supported_files", directory=str(directory))
            return []

        results = []
        for file in sorted(files):
            try:
                result = await self.ingest_file(file)
                results.append(result)
            except (UnsupportedDocumentTypeError, DocumentProcessingError) as exc:
                logger.error("ingestion_failed", file=file.name, error=exc.detail)
                results.append({"file": file.name, "error": exc.detail})

        total_chunks = sum(r.get("chunks", 0) for r in results)
        logger.info(
            "directory_ingestion_complete",
            directory=str(directory),
            files=len(files),
            total_chunks=total_chunks,
        )
        return results
