"""
Qdrant vector store adapter with hybrid search (dense + BM25).

Retrieval strategy
──────────────────
Each chunk is stored with two vector representations:

  dense  — OpenAI text-embedding-3-large (3072-dim, cosine)
           Captures semantic meaning; good for paraphrases and
           cross-lingual queries (German ↔ English).

  sparse — BM25 via fastembed (Qdrant/bm25)
           Captures exact keyword matches; good for product codes,
           model numbers, and German compound words that semantic
           search may miss.

At query time, both indices are searched in parallel and the results
are fused with Reciprocal Rank Fusion (RRF):

  score_rrf = Σ 1 / (k + rank_i)   where k=60 (Qdrant default)

RRF is rank-based, not score-based, so it handles the incompatible
score scales of cosine similarity and BM25 naturally.

Dense-only fallback
───────────────────
If query_text is empty the store falls back to dense-only search,
keeping the interface backwards-compatible.

Setup
─────
    docker run -p 6333:6333 qdrant/qdrant
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import structlog
from qdrant_client import AsyncQdrantClient, models as qm

from app.core.config import Settings
from app.domain.exceptions import RetrievalError
from app.domain.models import ChunkMetadata, DocType, DocumentChunk, RetrievedChunk
from app.infrastructure.vector_store.base import VectorStore

logger = structlog.get_logger(__name__)

_UPSERT_BATCH = 100
_KNOWN_PAYLOAD_KEYS = {
    "content", "source", "doc_type", "section",
    "page", "chunk_index", "language", "total_chunks",
}


class QdrantVectorStore(VectorStore):

    def __init__(self, settings: Settings) -> None:
        self._url = settings.qdrant_url
        self._api_key = settings.qdrant_api_key or None
        self._collection = settings.qdrant_collection_name
        self._dim = settings.embedding_dim
        self._client: AsyncQdrantClient | None = None
        self._sparse_model = None
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bm25")

    async def initialize(self) -> None:
        self._client = AsyncQdrantClient(url=self._url, api_key=self._api_key)

        # Load BM25 sparse model (downloads once, then cached by fastembed)
        loop = asyncio.get_event_loop()
        self._sparse_model = await loop.run_in_executor(
            self._executor, self._load_sparse_model
        )

        existing = {c.name for c in (await self._client.get_collections()).collections}
        if self._collection not in existing:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config={"dense": qm.VectorParams(
                    size=self._dim,
                    distance=qm.Distance.COSINE,
                )},
                sparse_vectors_config={"sparse": qm.SparseVectorParams()},
            )
            logger.info("collection_created", collection=self._collection, dim=self._dim)

        # Payload index on user_id makes per-tenant filtering O(log N)
        try:
            await self._client.create_payload_index(
                collection_name=self._collection,
                field_name="user_id",
                field_schema=qm.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass  # index already exists

        count = await self.count()
        logger.info("vector_store_ready", collection=self._collection, chunk_count=count)

    @staticmethod
    def _load_sparse_model():
        from fastembed import SparseTextEmbedding
        return SparseTextEmbedding(model_name="Qdrant/bm25")

    def _encode_sparse(self, texts: list[str]) -> list[qm.SparseVector]:
        """Compute BM25 sparse vectors (CPU-bound, runs in executor)."""
        embeddings = list(self._sparse_model.embed(texts))
        return [
            qm.SparseVector(
                indices=e.indices.tolist(),
                values=e.values.tolist(),
            )
            for e in embeddings
        ]

    async def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return
        assert self._client is not None

        # Compute sparse vectors for all chunks
        texts = [c.content for c in chunks]
        loop = asyncio.get_event_loop()
        sparse_vecs = await loop.run_in_executor(
            self._executor, partial(self._encode_sparse, texts)
        )

        points = [
            qm.PointStruct(
                id=chunk.id,
                vector={
                    "dense": dense_vec,
                    "sparse": sparse_vec,
                },
                payload={
                    "content": chunk.content,
                    "source": chunk.metadata.source,
                    "doc_type": chunk.metadata.doc_type,
                    "section": chunk.metadata.section or "",
                    "page": chunk.metadata.page or 0,
                    "chunk_index": chunk.metadata.chunk_index,
                    "language": chunk.metadata.language or "",
                    "total_chunks": chunk.metadata.total_chunks,
                    "user_id": chunk.metadata.user_id,
                    **chunk.metadata.extra_payload,
                },
            )
            for chunk, dense_vec, sparse_vec in zip(chunks, embeddings, sparse_vecs)
        ]

        for i in range(0, len(points), _UPSERT_BATCH):
            await self._client.upsert(
                collection_name=self._collection,
                points=points[i: i + _UPSERT_BATCH],
                wait=True,
            )

        logger.debug("chunks_upserted", count=len(chunks))

    async def query(
        self,
        embedding: list[float],
        top_k: int,
        score_threshold: float = 0.0,
        query_text: str = "",
        user_id: str = "",
    ) -> list[RetrievedChunk]:
        assert self._client is not None

        user_filter = (
            qm.Filter(must=[qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id))])
            if user_id else None
        )

        try:
            if query_text:
                hits = await self._hybrid_query(embedding, query_text, top_k, score_threshold, user_filter)
            else:
                hits = await self._dense_query(embedding, top_k, score_threshold, user_filter)
        except Exception as exc:
            raise RetrievalError(f"Qdrant query failed: {exc}") from exc

        return self._to_retrieved_chunks(hits)

    async def _hybrid_query(
        self,
        dense_vec: list[float],
        query_text: str,
        top_k: int,
        score_threshold: float = 0.0,
        user_filter: qm.Filter | None = None,
    ) -> list:
        """BM25 + dense search fused with RRF.

        score_threshold is applied on the dense prefetch only — it filters
        out semantically weak candidates before they enter the RRF pool.
        BM25 has no meaningful absolute score so no threshold is applied there.
        user_filter is pushed into each prefetch so only tenant chunks enter RRF.
        """
        loop = asyncio.get_event_loop()
        sparse_vecs = await loop.run_in_executor(
            self._executor, partial(self._encode_sparse, [query_text])
        )
        sparse_vec = sparse_vecs[0]

        results = await self._client.query_points(
            collection_name=self._collection,
            prefetch=[
                qm.Prefetch(
                    query=dense_vec,
                    using="dense",
                    limit=top_k * 2,
                    score_threshold=score_threshold if score_threshold > 0 else None,
                    filter=user_filter,
                ),
                qm.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    limit=top_k * 2,
                    filter=user_filter,
                ),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return results.points

    async def _dense_query(
        self,
        embedding: list[float],
        top_k: int,
        score_threshold: float,
        user_filter: qm.Filter | None = None,
    ) -> list:
        """Dense-only fallback when no query text is provided."""
        results = await self._client.query_points(
            collection_name=self._collection,
            query=embedding,
            using="dense",
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            query_filter=user_filter,
        )
        return results.points

    def _to_retrieved_chunks(self, hits: list) -> list[RetrievedChunk]:
        retrieved: list[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            extra = {k: v for k, v in payload.items() if k not in _KNOWN_PAYLOAD_KEYS}
            chunk = DocumentChunk(
                id=str(hit.id),
                content=payload.get("content", ""),
                metadata=ChunkMetadata(
                    source=payload.get("source", ""),
                    doc_type=DocType(payload.get("doc_type", "html")),
                    section=payload.get("section") or None,
                    page=int(payload["page"]) if payload.get("page") else None,
                    chunk_index=int(payload.get("chunk_index", 0)),
                    language=payload.get("language") or None,
                    total_chunks=int(payload.get("total_chunks", 0)),
                    extra_payload=extra,
                ),
            )
            retrieved.append(RetrievedChunk(chunk=chunk, score=round(hit.score, 4)))
        return retrieved

    async def delete_by_source(self, source: str, user_id: str = "") -> None:
        assert self._client is not None
        conditions: list = [qm.FieldCondition(key="source", match=qm.MatchValue(value=source))]
        if user_id:
            conditions.append(qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id)))
        await self._client.delete(
            collection_name=self._collection,
            points_selector=qm.FilterSelector(filter=qm.Filter(must=conditions)),
            wait=True,
        )
        logger.info("chunks_deleted_for_source", source=source, user_id=user_id)

    async def count(self, user_id: str = "") -> int:
        assert self._client is not None
        if user_id:
            result = await self._client.count(
                collection_name=self._collection,
                count_filter=qm.Filter(
                    must=[qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id))]
                ),
            )
            return result.count
        info = await self._client.get_collection(self._collection)
        return info.points_count or 0

    async def reset(self) -> None:
        assert self._client is not None
        await self._client.delete_collection(self._collection)
        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config={"dense": qm.VectorParams(
                size=self._dim, distance=qm.Distance.COSINE
            )},
            sparse_vectors_config={"sparse": qm.SparseVectorParams()},
        )
        logger.warning("vector_store_reset", collection=self._collection)
