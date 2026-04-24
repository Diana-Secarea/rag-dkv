"""
OpenAI embedding adapter — text-embedding-3-large.

Why text-embedding-3-large
──────────────────────────
  • Top MTEB retrieval benchmark scores across English and multilingual tasks
  • 3072 dimensions — richer semantic representation than smaller models
  • Natively handles German + English without prefixes or translation
  • Async-native SDK — no ThreadPoolExecutor needed, stays in the event loop

Batching
────────
Texts are sent in batches of embedding_batch_size (default 32) to stay
within the API's per-request token limits.
"""
from __future__ import annotations

import structlog
import openai

from app.core.config import Settings
from app.infrastructure.embeddings.base import EmbeddingModel

logger = structlog.get_logger(__name__)


class OpenAIEmbedding(EmbeddingModel):
    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.embedding_model
        self._batch_size = settings.embedding_batch_size
        self._api_key = settings.openai_api_key
        self._client: openai.AsyncOpenAI | None = None
        self._dim: int | None = None

    async def initialize(self) -> None:
        logger.info("loading_embedding_model", model=self._model_name)
        self._client = openai.AsyncOpenAI(api_key=self._api_key)
        probe = await self._call_api(["probe"])
        self._dim = len(probe[0])
        logger.info("embedding_model_ready", model=self._model_name, dimension=self._dim)

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        results = await self._call_api([text.strip()])
        return results[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed document passages for indexing."""
        if not texts:
            return []
        stripped = [t.strip() for t in texts]
        all_embeddings: list[list[float]] = []
        for i in range(0, len(stripped), self._batch_size):
            batch = stripped[i : i + self._batch_size]
            batch_embeddings = await self._call_api(batch)
            all_embeddings.extend(batch_embeddings)
            logger.debug(
                "openai_embedding_batch",
                batch_start=i,
                batch_size=len(batch),
                total=len(stripped),
            )
        return all_embeddings

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _call_api(self, texts: list[str]) -> list[list[float]]:
        assert self._client is not None, "OpenAIEmbedding not initialised — call initialize() first"
        response = await self._client.embeddings.create(
            model=self._model_name,
            input=texts,
        )
        # Preserve order — the API returns items sorted by index
        ordered = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in ordered]

    @property
    def dimension(self) -> int:
        if self._dim is None:
            raise RuntimeError("OpenAIEmbedding not initialised — call initialize() first")
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name
