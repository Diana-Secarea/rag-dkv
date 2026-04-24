"""
Server-side conversation session store backed by Redis.

Each session is stored as a JSON list of ConversationMessage objects under
the key `session:{session_id}`, with a sliding TTL so inactive sessions
expire automatically.

Why Redis
─────────
  • Works across all 4 uvicorn workers — no per-process inconsistency.
  • Native TTL support — sessions expire without a cleanup job.
  • Fast: session load/save adds < 1 ms to each request.
"""
from __future__ import annotations

import json

import structlog
from redis.asyncio import Redis

from app.domain.models import ConversationMessage

logger = structlog.get_logger(__name__)

_KEY_PREFIX = "session:"


class SessionStore:
    def __init__(self, redis: Redis, ttl_seconds: int = 86400) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    def _key(self, user_id: str, session_id: str) -> str:
        return f"{_KEY_PREFIX}{user_id}:{session_id}"

    async def get_history(self, session_id: str, user_id: str = "") -> list[ConversationMessage]:
        """Load conversation history for a session. Returns [] for unknown sessions."""
        raw = await self._redis.get(self._key(user_id, session_id))
        if not raw:
            return []
        return [ConversationMessage(**m) for m in json.loads(raw)]

    async def append_turn(
        self, session_id: str, user_id: str = "", user_message: str = "", assistant_message: str = ""
    ) -> None:
        """Append a user/assistant turn and reset the TTL."""
        history = await self.get_history(session_id, user_id)
        history.append(ConversationMessage(role="user", content=user_message))
        history.append(ConversationMessage(role="assistant", content=assistant_message))
        await self._redis.setex(
            self._key(user_id, session_id),
            self._ttl,
            json.dumps([m.model_dump() for m in history]),
        )
        logger.debug("session_updated", session_id=session_id, user_id=user_id, turns=len(history) // 2)

    async def delete(self, session_id: str, user_id: str = "") -> None:
        """Delete a session explicitly (e.g. user logs out)."""
        await self._redis.delete(self._key(user_id, session_id))
