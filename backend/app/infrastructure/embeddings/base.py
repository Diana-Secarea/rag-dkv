"""Abstract embedding port — infrastructure is pluggable behind this contract."""
from abc import ABC, abstractmethod


class EmbeddingModel(ABC):
    """Produces dense vector representations of text."""

    @abstractmethod
    async def initialize(self) -> None:
        """Load model weights.  Called once at application startup."""

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed document passages for indexing."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding vector dimensionality."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier."""
