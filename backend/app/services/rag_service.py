"""
RAG backend service.

Pure business logic — no knowledge of HTTP, SSE, or input validation.
Consumers get typed events and decide how to format/deliver them.

Event flow:
  RAGToken   — one per streamed LLM token (or the full cached answer)
  RAGSources — emitted once, after all tokens
  RAGMetrics — emitted once, after sources
  RAGError   — emitted on any failure; the stream ends after this

The caller (ChatService) is responsible for:
  - Input validation / guardrails
  - Language detection
  - SSE serialisation
  - Appending the final "done" event
"""
from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import structlog

from app.core.config import Settings
from app.core.metrics import metrics
from app.domain.exceptions import AppError, EmptyKnowledgeBaseError, LLMError
from app.domain.models import ConversationMessage, SourceReference
from app.infrastructure.embeddings.base import EmbeddingModel
from app.infrastructure.llm.base import LLMClient
from app.infrastructure.vector_store.response_cache import ResponseCache
from app.services.guardrails import build_system_prompt
from app.services.retrieval_service import RetrievalService

logger = structlog.get_logger(__name__)


# ── Typed backend events ───────────────────────────────────────────────────────

@dataclass
class RAGToken:
    text: str


@dataclass
class RAGSources:
    sources: list[SourceReference]


@dataclass
class RAGMetrics:
    total_ms: int
    cache_hit: bool
    retrieval_ms: int | None = None
    llm_ms: int | None = None
    low_confidence: bool = False
    language: str = "unknown"


@dataclass
class RAGError:
    message: str


RAGEvent = RAGToken | RAGSources | RAGMetrics | RAGError


# ── Service ────────────────────────────────────────────────────────────────────

class RAGService:
    """
    Backend RAG pipeline.

    Takes a query + conversation history, runs the full pipeline, and
    yields typed RAGEvent objects. Knows nothing about HTTP or SSE.
    """

    def __init__(
        self,
        llm: LLMClient,
        retrieval: RetrievalService,
        embedding: EmbeddingModel,
        cache: ResponseCache,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._retrieval = retrieval
        self._embedding = embedding
        self._cache = cache
        self._cache_threshold = settings.cache_similarity_threshold
        self._max_history = settings.max_history_turns

    async def run(
        self,
        query: str,
        history: list[ConversationMessage],
        language: str = "unknown",
        user_id: str = "",
    ) -> AsyncIterator[RAGEvent]:
        t_start = time.monotonic()
        log = logger.bind(language=language, user_id=user_id)

        # ── 1. Cache lookup ───────────────────────────────────────────────────
        query_embedding = await self._embedding.embed_query(query)
        cache_hit = await self._cache.get(query_embedding, threshold=self._cache_threshold, user_id=user_id)

        if cache_hit:
            yield RAGToken(text=cache_hit.answer)
            if cache_hit.sources:
                yield RAGSources(sources=cache_hit.sources)
            yield RAGMetrics(
                total_ms=round((time.monotonic() - t_start) * 1000),
                cache_hit=True,
                language=language,
            )
            log.info("cache_hit_served", similarity=cache_hit.similarity)
            return

        # ── 2. Retrieval ──────────────────────────────────────────────────────
        t_retrieval = time.monotonic()
        try:
            result = await self._retrieval.retrieve(query, user_id=user_id)
        except EmptyKnowledgeBaseError as exc:
            yield RAGError(message=exc.detail)
            return
        except AppError as exc:
            log.error("retrieval_error", error=exc.detail)
            yield RAGError(message="An error occurred during retrieval.")
            return

        retrieval_ms = round((time.monotonic() - t_retrieval) * 1000)

        # ── 3. Low confidence → clarification ─────────────────────────────────
        if result.low_confidence:
            clarification = (
                "I found some potentially related information but I'm not confident "
                "it answers your question. Could you provide more details or rephrase "
                "your question so I can find a more precise answer?"
            )
            yield RAGToken(text=clarification)
            yield RAGMetrics(
                total_ms=round((time.monotonic() - t_start) * 1000),
                cache_hit=False,
                retrieval_ms=retrieval_ms,
                low_confidence=True,
                language=language,
            )
            log.info("low_confidence_clarification_sent")
            return

        # ── 4. LLM generation ─────────────────────────────────────────────────
        system_prompt = build_system_prompt(result.context_str)
        t_llm = time.monotonic()
        full_parts: list[str] = []

        try:
            async for token in self._llm.stream_completion(
                system_prompt=system_prompt,
                history=history,
                user_message=query,
            ):
                full_parts.append(token)
                yield RAGToken(text=token)
        except LLMError as exc:
            log.error("llm_error", error=exc.detail)
            yield RAGError(message=exc.detail)
            return

        llm_ms = round((time.monotonic() - t_llm) * 1000)
        total_ms = round((time.monotonic() - t_start) * 1000)

        # ── 5. Post-stream metadata ───────────────────────────────────────────
        if result.sources:
            yield RAGSources(sources=result.sources)

        yield RAGMetrics(
            total_ms=total_ms,
            cache_hit=False,
            retrieval_ms=retrieval_ms,
            llm_ms=llm_ms,
            language=language,
        )

        # ── 6. Cache store ────────────────────────────────────────────────────
        full_answer = "".join(full_parts)
        if full_answer:
            await self._cache.store(query_embedding, query, full_answer, result.sources, user_id=user_id)

        await metrics.record_llm_latency(llm_ms)
        log.info(
            "rag_pipeline_complete",
            retrieval_ms=retrieval_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            sources_count=len(result.sources),
        )
