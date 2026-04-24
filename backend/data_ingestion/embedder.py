"""
OpenAI embedding wrapper for the legal ingestion pipeline.

Wraps OpenAIEmbedding and provides a simple interface that accepts
EnhancedChunk objects directly.
"""
from __future__ import annotations

import structlog

from app.core.config import Settings
from app.domain.models import EnhancedChunk
from app.infrastructure.embeddings.openai_embedding import OpenAIEmbedding

logger = structlog.get_logger(__name__)


class LegalEmbedder:
    """Compute embeddings for EnhancedChunk objects using OpenAI."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.embedding: OpenAIEmbedding | None = None

    async def initialize(self) -> None:
        """Create and initialise the OpenAIEmbedding instance."""
        self.embedding = OpenAIEmbedding(self._settings)
        await self.embedding.initialize()
        logger.info(
            "legal_embedder_ready",
            model=self.embedding.model_name,
            dimension=self.embedding.dimension,
        )

    async def embed(self, chunks: list[EnhancedChunk]) -> list[list[float]]:
        """Embed the content of each EnhancedChunk and return vectors."""
        assert self.embedding is not None, "LegalEmbedder not initialised — call initialize() first"

        texts = [c.content for c in chunks]
        logger.info("legal_embedder_embed_start", chunk_count=len(texts))

        vectors = await self.embedding.embed_documents(texts)

        logger.info(
            "legal_embedder_embed_done",
            chunk_count=len(vectors),
            dims=len(vectors[0]) if vectors else 0,
        )
        return vectors
