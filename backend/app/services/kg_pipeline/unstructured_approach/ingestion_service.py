"""
Ingestion service — unstructured.io approach.

Drop-in replacement for kg_pipeline/ingestion_service.py.
Identical pipeline after the processor step:
  HybridChunker → EmbeddingModel → DedupStore → ChromaDB

The only difference is the processor:
  UnstructuredProcessor replaces the entire custom processor layer.

Supported formats (beyond the default pipeline):
  .xlsx, .pptx, .eml, .msg, .md, .rst, .rtf
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import structlog

from app.core.config import Settings
from app.domain.exceptions import DocumentProcessingError, UnsupportedDocumentTypeError
from app.domain.models import ChunkMetadata, DocumentChunk
from app.infrastructure.embeddings.base import EmbeddingModel
from app.infrastructure.vector_store.base import VectorStore
from app.services.kg_pipeline.hybrid_chunker import HybridChunker
from app.services.kg_pipeline.unstructured_approach.document_processor import (
    UnstructuredProcessor,
)

logger = structlog.get_logger(__name__)

# All formats unstructured handles out of the box
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".html", ".htm",
    ".jpg", ".jpeg", ".png",
    ".xlsx", ".xls",
    ".pptx",
    ".eml", ".msg",
    ".md", ".rst", ".txt", ".rtf",
}


class UnstructuredIngestionService:

    def __init__(
        self,
        vector_store: VectorStore,
        embedding: EmbeddingModel,
        settings: Settings,
    ) -> None:
        self._store = vector_store
        self._embedding = embedding
        self._settings = settings
        self._processor = UnstructuredProcessor(settings)
        self._chunker = HybridChunker(max_tokens=settings.hybrid_chunk_max_tokens)

    async def ingest_file(self, path: Path) -> dict:
        import time
        t0 = time.monotonic()

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise UnsupportedDocumentTypeError(
                f"Unsupported file type '{path.suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        logger.info("unstructured_ingestion_start", file=str(path))

        # 1. Parse via unstructured
        sections = await asyncio.get_event_loop().run_in_executor(
            None, self._processor.process, path
        )

        if not sections:
            logger.warning("no_sections_extracted", file=str(path))
            return {"file": path.name, "chunks": 0, "elapsed_ms": 0}

        # 2. Chunk with HybridChunker (token-based + breadcrumbs)
        raw_chunks = self._chunker.chunk(sections)

        if not raw_chunks:
            logger.warning("no_chunks_produced", file=str(path))
            return {"file": path.name, "chunks": 0, "elapsed_ms": 0}

        total = len(raw_chunks)

        # 3. Build DocumentChunk objects
        chunks = []
        for i, (text, heading, page) in enumerate(raw_chunks):
            extra = sections[min(i, len(sections) - 1)].metadata
            chunks.append(DocumentChunk(
                content=text,
                metadata=ChunkMetadata(
                    source=path.name,
                    doc_type=self._processor._infer_doc_type(path),
                    section=heading,
                    page=page,
                    chunk_index=i,
                    total_chunks=total,
                    extra_payload={
                        k: v for k, v in extra.items()
                        if k != "raw_ocr"
                    },
                ),
            ))

        # 4. Delete existing chunks (idempotent)
        await self._store.delete_by_source(path.name)

        # 5. Embed and upsert
        texts = [c.content for c in chunks]
        embeddings = await self._embedding.embed_documents(texts)
        await self._store.upsert(chunks, embeddings)

        elapsed_ms = round((time.monotonic() - t0) * 1000)
        logger.info(
            "unstructured_ingestion_complete",
            file=path.name,
            chunks=total,
            elapsed_ms=elapsed_ms,
        )
        return {"file": path.name, "chunks": total, "elapsed_ms": elapsed_ms}

    async def ingest_directory(self, directory: Path) -> list[dict]:
        files = [
            f for f in directory.iterdir()
            if f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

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
