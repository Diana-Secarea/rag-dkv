"""
Retrieval service — the "R" in RAG.

Retrieval strategy
──────────────────
Hybrid retrieval: dense (text-embedding-3-large) + sparse (BM25) search
fused with Reciprocal Rank Fusion (RRF) in Qdrant.

Dense captures semantic meaning and cross-lingual queries.
BM25 captures exact keyword matches (product codes, model numbers, German
compound words).  RRF fuses both rank lists in a score-scale-independent
way.

Deduplication: deduplicate by source+chunk_index to avoid the LLM seeing
the same passage twice.

Context budget: retrieved chunks are formatted into a context string
capped at RETRIEVAL_TOP_K chunks with per-chunk character limits.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import structlog

from app.core.config import Settings
from app.core.metrics import metrics
from app.domain.exceptions import EmptyKnowledgeBaseError
from app.domain.models import RetrievedChunk, SourceReference
from app.infrastructure.embeddings.base import EmbeddingModel
from app.infrastructure.vector_store.base import VectorStore

logger = structlog.get_logger(__name__)

# Max characters per chunk when building context; guards against giant tables
_MAX_CHUNK_CHARS_IN_CONTEXT = 1200


@dataclass
class RetrievalResult:
    context_str: str
    sources: list[SourceReference]
    low_confidence: bool = False        # best score below low_confidence_threshold
    multiple_sources: bool = False      # chunks from 2+ different source documents


class RetrievalService:
    def __init__(
        self,
        vector_store: VectorStore,
        embedding: EmbeddingModel,
        settings: Settings,
    ) -> None:
        self._store = vector_store
        self._embedding = embedding
        self._top_k = settings.retrieval_top_k
        self._threshold = settings.retrieval_score_threshold
        self._low_confidence_threshold = settings.retrieval_low_confidence_threshold

    async def retrieve(self, query: str, user_id: str = "") -> RetrievalResult:
        """
        Retrieve relevant context for a query, scoped to user_id when provided.

        Returns a RetrievalResult with:
          - context_str: formatted context block for the system prompt
          - sources: list of SourceReference for display in the UI
          - low_confidence: True if best score is below low_confidence_threshold
          - multiple_sources: True if chunks come from 2+ different documents
        """
        t0 = time.monotonic()

        count = await self._store.count(user_id=user_id)
        if count == 0:
            raise EmptyKnowledgeBaseError(
                "No documents have been uploaded yet. "
                "Use the upload button to add documents to your knowledge base."
            )

        query_vec = await self._embedding.embed_query(query)

        retrieved = await self._store.query(
            embedding=query_vec,
            top_k=self._top_k,
            score_threshold=self._threshold,
            query_text=query,
            user_id=user_id,
        )

        elapsed_ms = round((time.monotonic() - t0) * 1000)
        await metrics.record_retrieval_latency(elapsed_ms)

        if not retrieved:
            logger.info("retrieval_empty", query_preview=query[:80], elapsed_ms=elapsed_ms)
            return RetrievalResult(context_str=_NO_CONTEXT_MARKER, sources=[])

        retrieved = self._deduplicate(retrieved)

        max_score = max(rc.score for rc in retrieved)
        unique_sources = {rc.chunk.metadata.source for rc in retrieved}
        low_confidence = max_score < self._low_confidence_threshold
        multiple_sources = len(unique_sources) > 1

        logger.info(
            "retrieval_complete",
            query_preview=query[:80],
            chunks_returned=len(retrieved),
            max_score=max_score,
            low_confidence=low_confidence,
            multiple_sources=multiple_sources,
            elapsed_ms=elapsed_ms,
        )

        context_str = self._format_context(retrieved)
        sources = self._build_source_refs(retrieved)

        return RetrievalResult(
            context_str=context_str,
            sources=sources,
            low_confidence=low_confidence,
            multiple_sources=multiple_sources,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _deduplicate(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Remove chunks from the same source+position (near-duplicates)."""
        seen: set[str] = set()
        unique: list[RetrievedChunk] = []
        for rc in chunks:
            key = f"{rc.chunk.metadata.source}::{rc.chunk.metadata.chunk_index}"
            if key not in seen:
                seen.add(key)
                unique.append(rc)
        return unique

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        """
        Build the context block injected into the system prompt.

        Each chunk is wrapped with its source so the LLM can cite it,
        and labelled with section heading when available.
        """
        parts: list[str] = []
        for i, rc in enumerate(chunks, start=1):
            meta = rc.chunk.metadata
            header_parts = [f"[Source {i}: {meta.source}"]
            if meta.section:
                header_parts.append(f"— {meta.section}")
            if meta.page:
                header_parts.append(f"(p. {meta.page})")
            header = " ".join(header_parts) + "]"

            content = rc.chunk.content[:_MAX_CHUNK_CHARS_IN_CONTEXT]
            parts.append(f"{header}\n{content}")

        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _build_source_refs(chunks: list[RetrievedChunk]) -> list[SourceReference]:
        return [
            SourceReference(
                source=rc.chunk.metadata.source,
                section=rc.chunk.metadata.section,
                page=rc.chunk.metadata.page,
                snippet=rc.chunk.content[:200],
            )
            for rc in chunks
        ]


_NO_CONTEXT_MARKER = (
    "No relevant documentation was found for this query. "
    "Inform the user that you cannot find an answer in the documentation."
)
