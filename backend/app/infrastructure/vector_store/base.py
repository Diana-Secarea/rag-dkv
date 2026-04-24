"""Abstract vector store port."""
from abc import ABC, abstractmethod

from app.domain.models import DocumentChunk, RetrievedChunk


class VectorStore(ABC):

    @abstractmethod
    async def initialize(self) -> None:
        """Connect / create collection.  Called once at startup."""

    @abstractmethod
    async def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        """Insert or update chunks with their pre-computed embeddings."""

    @abstractmethod
    async def query(
        self,
        embedding: list[float],
        top_k: int,
        score_threshold: float = 0.0,
        query_text: str = "",
        user_id: str = "",
    ) -> list[RetrievedChunk]:
        """Return the top_k most similar chunks above score_threshold.

        If query_text is provided, implementations may use it for hybrid
        search (e.g. BM25 + dense RRF fusion).
        If user_id is provided, only chunks belonging to that user are returned.
        """

    @abstractmethod
    async def delete_by_source(self, source: str, user_id: str = "") -> None:
        """Remove all chunks belonging to a given source document (and user)."""

    @abstractmethod
    async def count(self, user_id: str = "") -> int:
        """Total number of chunks stored, optionally scoped to a user."""

    @abstractmethod
    async def reset(self) -> None:
        """Drop and recreate the collection — destructive, use carefully."""
