"""
Chat orchestration service — API layer.

Responsibilities:
  - Input validation and guardrails (pre-LLM)
  - Language detection
  - History loading from Redis / saving back after response
  - Calling the RAG backend
  - Formatting typed RAGEvents into SSE strings

Explicitly NOT responsible for:
  - Retrieval
  - LLM calls
  - Caching
  - Embeddings

Those live in RAGService, which this class calls as a black box.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import AsyncIterator

import structlog

from app.core.config import Settings
from app.domain.exceptions import InputTooLongError, PromptInjectionError
from app.domain.models import ChatRequest, ConversationMessage
from app.infrastructure.session_store import SessionStore
from app.services.guardrails import validate_input
from app.services.language import detect_language
from app.services.rag_service import RAGError, RAGEvent, RAGMetrics, RAGService, RAGSources, RAGToken

logger = structlog.get_logger(__name__)


class ChatService:
    def __init__(
        self,
        rag_service: RAGService,
        session_store: SessionStore,
        settings: Settings,
    ) -> None:
        self._rag = rag_service
        self._sessions = session_store
        self._max_input = settings.max_input_length
        self._max_history = settings.max_history_turns

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        """Async generator that yields SSE-formatted strings."""
        user_id = request.user_id
        log = logger.bind(session_id=request.session_id, user_id=user_id)

        # ── Guardrails ────────────────────────────────────────────────────────
        try:
            validate_input(request, self._max_input)
        except (PromptInjectionError, InputTooLongError) as exc:
            yield _sse("error", message=exc.detail)
            yield _sse("done")
            return

        # ── Language detection ────────────────────────────────────────────────
        language = detect_language(request.message)
        log.info("chat_request", language=language, message_len=len(request.message))

        # ── Load history from Redis ───────────────────────────────────────────
        history = await self._sessions.get_history(request.session_id, user_id=user_id)
        history = _trim_history(history, self._max_history)

        # ── RAG backend → SSE (collect response for session save) ─────────────
        response_tokens: list[str] = []
        async for event in self._rag.run(request.message, history, language, user_id=user_id):
            sse = _format_event(event)
            if sse:
                yield sse
            if isinstance(event, RAGToken):
                response_tokens.append(event.text)
            if isinstance(event, RAGError):
                yield _sse("done")
                return

        # ── Save turn to Redis ────────────────────────────────────────────────
        full_response = "".join(response_tokens)
        if full_response:
            await self._sessions.append_turn(
                request.session_id,
                user_id=user_id,
                user_message=request.message,
                assistant_message=full_response,
            )

        yield _sse("done")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _format_event(event: RAGEvent) -> str:
    if isinstance(event, RAGToken):
        return _sse("token", content=event.text)
    if isinstance(event, RAGSources):
        return _sse("sources", sources=[s.model_dump() for s in event.sources])
    if isinstance(event, RAGMetrics):
        return _sse("metrics", metrics=dataclasses.asdict(event))
    if isinstance(event, RAGError):
        return _sse("error", message=event.message)
    return ""  # unreachable


def _trim_history(
    history: list[ConversationMessage], max_turns: int
) -> list[ConversationMessage]:
    max_msgs = max_turns * 2
    if len(history) <= max_msgs:
        return history
    return history[-max_msgs:]


def _sse(event_type: str, **kwargs) -> str:
    payload = {"type": event_type, **kwargs}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
