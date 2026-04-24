"""
Qdrant upload helper for the legal ingestion pipeline.

Converts EnhancedChunk objects to DocumentChunk/ChunkMetadata and upserts
them into Qdrant, first deleting any existing chunks for the same URL
to ensure idempotent re-ingestion.
"""
from __future__ import annotations

import structlog

from app.core.config import Settings
from app.domain.models import (
    ChunkMetadata,
    DocType,
    DocumentChunk,
    EnhancedChunk,
    LawDocumentSummary,
)
from app.infrastructure.vector_store.qdrant import QdrantVectorStore

logger = structlog.get_logger(__name__)


class QdrantUploader:
    """Upload EnhancedChunks with their embeddings to Qdrant."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._store: QdrantVectorStore | None = None

    async def initialize(self) -> None:
        """Create and initialise the QdrantVectorStore instance."""
        self._store = QdrantVectorStore(self._settings)
        await self._store.initialize()
        logger.info("qdrant_uploader_ready", collection=self._settings.qdrant_collection_name)

    async def upload(
        self,
        chunks: list[EnhancedChunk],
        embeddings: list[list[float]],
        doc_summary: LawDocumentSummary,
    ) -> int:
        """
        Upsert chunks into Qdrant.

        Deletes existing chunks for the URL first (idempotent).
        Returns the number of chunks uploaded.
        """
        assert self._store is not None, "QdrantUploader not initialised — call initialize() first"

        if not chunks:
            logger.warning("qdrant_uploader_no_chunks", url=doc_summary.url)
            return 0

        url = doc_summary.url

        # Idempotent: remove any previous version of this document
        await self._store.delete_by_source(url)
        logger.info("qdrant_uploader_deleted_existing", url=url)

        doc_chunks: list[DocumentChunk] = []
        for chunk in chunks:
            extra: dict = {
                "html_content": chunk.html_content,
                "law_title": chunk.law_title,
                "article_id": chunk.article_id,
                "heading_path": chunk.heading_path,
                "contextual_summary": chunk.contextual_summary,
                "qa_pairs": [qa.model_dump() for qa in chunk.qa_pairs],
                "doc_summary": doc_summary.summary,
            }
            metadata = ChunkMetadata(
                source=chunk.url,
                doc_type=DocType.HTML,
                section=chunk.article_title,
                chunk_index=chunk.chunk_index,
                total_chunks=chunk.total_chunks_in_article,
                language=chunk.language,
                extra_payload=extra,
            )
            doc_chunks.append(
                DocumentChunk(
                    id=chunk.id,
                    content=chunk.content,
                    metadata=metadata,
                )
            )

        await self._store.upsert(doc_chunks, embeddings)

        logger.info(
            "qdrant_uploader_done",
            url=url,
            chunks_uploaded=len(doc_chunks),
        )
        return len(doc_chunks)
