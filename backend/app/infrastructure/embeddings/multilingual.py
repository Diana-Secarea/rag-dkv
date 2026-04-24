"""
Multilingual embedding implementation using sentence-transformers.

Model choice rationale
──────────────────────
`intfloat/multilingual-e5-base` was selected because:
  1. Native German + English support without translation overhead.
  2. Competitive MTEB multilingual retrieval scores.
  3. ~280 MB — manageable for a PoC while still being production-quality.
  4. The E5 family requires query/passage prefixes ("query: " / "passage: ")
     which meaningfully improves retrieval precision.

Upgrade path: swap the model name for `intfloat/multilingual-e5-large`
(1.1 GB) or `BAAI/bge-m3` (2.2 GB) for better quality without any
code changes.

Concurrency note
────────────────
`sentence_transformers.encode()` is CPU/GPU-bound and would block the
asyncio event loop.  We run it in a ThreadPoolExecutor so FastAPI's async
handlers remain responsive under concurrent load.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import structlog
from sentence_transformers import SentenceTransformer

from app.core.config import Settings
from app.infrastructure.embeddings.base import EmbeddingModel

logger = structlog.get_logger(__name__)

# E5 models require these prefixes for asymmetric retrieval
_QUERY_PREFIX = "query: "
_PASSAGE_PREFIX = "passage: "


class MultilingualEmbedding(EmbeddingModel):
    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.embedding_model
        self._batch_size = settings.embedding_batch_size
        self._model: SentenceTransformer | None = None
        self._dim: int | None = None
        # Dedicated thread pool — keeps embedding isolated from other I/O work
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="embed")

    async def initialize(self) -> None:
        """
        Pre-load model weights at startup.

        Doing this eagerly (not lazily) means the first real request is fast
        and startup failures surface immediately rather than mid-traffic.
        """
        logger.info("loading_embedding_model", model=self._model_name)
        loop = asyncio.get_event_loop()
        self._model = await loop.run_in_executor(
            self._executor,
            partial(SentenceTransformer, self._model_name),
        )
        # Probe dimensionality with a dummy call
        probe = self._model.encode(["probe"], convert_to_numpy=True)
        self._dim = probe.shape[1]
        logger.info(
            "embedding_model_ready",
            model=self._model_name,
            dimension=self._dim,
        )

    async def embed_query(self, text: str) -> list[float]:
        prefixed = _QUERY_PREFIX + text.strip()
        results = await self._encode_batch([prefixed])
        return results[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [_PASSAGE_PREFIX + t.strip() for t in texts]
        return await self._encode_batch(prefixed)

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        fn = partial(
            self._model.encode,  # type: ignore[union-attr]
            texts,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine similarity = dot product; no extra div needed
            show_progress_bar=False,
        )
        result = await loop.run_in_executor(self._executor, fn)
        return result.tolist()

    @property
    def dimension(self) -> int:
        if self._dim is None:
            raise RuntimeError("EmbeddingModel not initialised — call initialize() first")
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name
