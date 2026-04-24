"""
Qdrant-backed response cache for the RAG chatbot.

How it works
────────────
Before calling the LLM, the question is embedded and searched against the
response_cache collection.  If a past answer with cosine similarity above
the threshold is found, it is returned immediately — no LLM call needed.

After a cache miss, the LLM answer is stored so future similar questions
hit the cache.

Why this helps
──────────────
Customer support questions are highly repetitive ("How do I reset my
password?", "Was sind die Öffnungszeiten?").  Cache hits cut response time
from ~3-4s to ~50ms and eliminate LLM API costs for repeated queries.

Similarity threshold
────────────────────
Default: 0.95 — only near-identical questions reuse a cached answer.
Lowering to ~0.85 catches paraphrases but risks returning slightly wrong
answers; raise to 0.98 for maximum safety.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.domain.models import SourceReference

logger = structlog.get_logger(__name__)


@dataclass
class CacheHit:
    answer: str
    sources: list[SourceReference]
    cached_question: str
    similarity: float


class ResponseCache:
    """
    Stores and retrieves LLM responses keyed by question embedding.

    Usage:
        cache = ResponseCache(qdrant_client, collection="response_cache", dim=3072)
        await cache.initialize()

        hit = await cache.get(query_embedding, threshold=0.95)
        if hit:
            return hit.answer

        answer = await llm.complete(...)
        await cache.store(query_embedding, question, answer, sources)
    """

    def __init__(
        self,
        client: AsyncQdrantClient,
        collection: str,
        dim: int,
    ) -> None:
        self._client = client
        self._collection = collection
        self._dim = dim

    async def initialize(self) -> None:
        existing = {c.name for c in (await self._client.get_collections()).collections}
        if self._collection not in existing:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )
            logger.info("cache_collection_created", collection=self._collection)
        else:
            logger.info("cache_collection_ready", collection=self._collection)

    async def get(
        self,
        embedding: list[float],
        threshold: float = 0.95,
        user_id: str = "",
    ) -> CacheHit | None:
        """Search for a cached answer. Returns None on miss."""
        query_filter = (
            Filter(must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))])
            if user_id else None
        )
        results = await self._client.query_points(
            collection_name=self._collection,
            query=embedding,
            limit=1,
            score_threshold=threshold,
            with_payload=True,
            query_filter=query_filter,
        )

        if not results.points:
            return None

        hit = results.points[0]
        payload = hit.payload or {}

        try:
            sources = [
                SourceReference(**s)
                for s in json.loads(payload.get("sources_json", "[]"))
            ]
        except Exception:
            sources = []

        logger.info(
            "cache_hit",
            similarity=round(hit.score, 4),
            cached_question=payload.get("question", "")[:80],
        )

        return CacheHit(
            answer=payload.get("answer", ""),
            sources=sources,
            cached_question=payload.get("question", ""),
            similarity=round(hit.score, 4),
        )

    async def store(
        self,
        embedding: list[float],
        question: str,
        answer: str,
        sources: list[SourceReference],
        user_id: str = "",
    ) -> None:
        """Store a Q&A pair in the cache."""
        import uuid
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "question": question,
                "answer": answer,
                "sources_json": json.dumps([s.model_dump() for s in sources]),
                "timestamp": time.time(),
                "user_id": user_id,
            },
        )
        await self._client.upsert(
            collection_name=self._collection,
            points=[point],
            wait=True,
        )
        logger.debug("cache_stored", question_preview=question[:80])

    async def clear(self) -> None:
        """Wipe all cached responses."""
        await self._client.delete_collection(self._collection)
        await self.initialize()
        logger.warning("cache_cleared", collection=self._collection)
