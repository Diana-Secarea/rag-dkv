"""
Deduplication wrapper around any VectorStore.

Problem
───────
Without deduplication, re-ingesting a document replaces its chunks
(delete_by_source handles that), but the same text appearing in *different*
documents gets stored multiple times. Boilerplate clauses, legal disclaimers,
standard headers — all waste embedding budget and dilute retrieval.

Solution
────────
Before upserting, compute SHA256 of each chunk's text and check a local
SQLite database. Chunks whose hash is already recorded are skipped.

Dedup key: (text_hash, source)
  - text_hash: SHA256(chunk.content)
  - source: chunk.metadata.source (filename / URL)

Why SQLite (not in-memory set)
──────────────────────────────
SQLite persists across restarts. An in-memory set would lose all known hashes
on every server restart, defeating the purpose.

Interface
─────────
DedupStore wraps an existing VectorStore and delegates all methods to it,
so it can be dropped in anywhere a VectorStore is expected.
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import structlog

from app.domain.models import DocumentChunk, RetrievedChunk
from app.infrastructure.vector_store.base import VectorStore

logger = structlog.get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS chunk_hashes (
    text_hash TEXT NOT NULL,
    source    TEXT NOT NULL,
    user_id   TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (text_hash, source, user_id)
);
"""


class DedupStore(VectorStore):
    """
    VectorStore decorator that skips chunks whose text has already been stored.

    Usage:
        inner = ChromaVectorStore(settings)
        store = DedupStore(inner, db_path=Path("./data/dedup.db"))
        await store.initialize()
    """

    def __init__(self, inner: VectorStore, db_path: Path) -> None:
        self._inner = inner
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    # ── VectorStore interface ─────────────────────────────────────────────────

    async def initialize(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute(_DDL)
        # Migrate existing databases that predate the user_id column
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(chunk_hashes)")}
        if "user_id" not in cols:
            self._conn.execute("ALTER TABLE chunk_hashes ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")
        self._conn.commit()
        await self._inner.initialize()

    async def upsert(
        self, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> None:
        new_chunks, new_embeddings = self._filter_duplicates(chunks, embeddings)

        skipped = len(chunks) - len(new_chunks)
        if skipped:
            logger.info("dedup_skipped", skipped=skipped, total=len(chunks))

        if not new_chunks:
            return

        await self._inner.upsert(new_chunks, new_embeddings)
        self._record_hashes(new_chunks)

    async def query(
        self,
        embedding: list[float],
        top_k: int,
        score_threshold: float = 0.0,
        query_text: str = "",
        user_id: str = "",
    ) -> list[RetrievedChunk]:
        return await self._inner.query(embedding, top_k, score_threshold, query_text, user_id)

    async def delete_by_source(self, source: str, user_id: str = "") -> None:
        await self._inner.delete_by_source(source, user_id)
        if self._conn:
            self._conn.execute(
                "DELETE FROM chunk_hashes WHERE source = ? AND user_id = ?",
                (source, user_id),
            )
            self._conn.commit()

    async def count(self, user_id: str = "") -> int:
        return await self._inner.count(user_id)

    async def reset(self) -> None:
        await self._inner.reset()
        if self._conn:
            self._conn.execute("DELETE FROM chunk_hashes")
            self._conn.commit()

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def _filter_duplicates(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> tuple[list[DocumentChunk], list[list[float]]]:
        if not self._conn:
            return chunks, embeddings

        new_chunks: list[DocumentChunk] = []
        new_embeddings: list[list[float]] = []

        for chunk, embedding in zip(chunks, embeddings):
            text_hash = self._hash(chunk.content)
            source = chunk.metadata.source
            user_id = chunk.metadata.user_id
            row = self._conn.execute(
                "SELECT 1 FROM chunk_hashes WHERE text_hash = ? AND source = ? AND user_id = ?",
                (text_hash, source, user_id),
            ).fetchone()
            if row is None:
                new_chunks.append(chunk)
                new_embeddings.append(embedding)

        return new_chunks, new_embeddings

    def _record_hashes(self, chunks: list[DocumentChunk]) -> None:
        if not self._conn:
            return
        rows = [(self._hash(c.content), c.metadata.source, c.metadata.user_id) for c in chunks]
        self._conn.executemany(
            "INSERT OR IGNORE INTO chunk_hashes (text_hash, source, user_id) VALUES (?, ?, ?)",
            rows,
        )
        self._conn.commit()
