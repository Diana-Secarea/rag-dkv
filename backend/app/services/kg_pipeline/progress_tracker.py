"""
SQLite-based progress tracker for bulk document ingestion.

Tracks the status of every file in a batch so that:
  - The process can resume after a crash without re-processing done files
  - Failed files are recorded with their error message and can be retried
  - Progress (done/total, ETA) can be reported at any time

Schema
──────
  files(path TEXT PK, status TEXT, chunks INT, elapsed_ms INT,
        error TEXT, started_at REAL, finished_at REAL)

  status values: pending | processing | done | failed
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from dataclasses import dataclass


_DDL = """
CREATE TABLE IF NOT EXISTS files (
    path         TEXT    PRIMARY KEY,
    status       TEXT    NOT NULL DEFAULT 'pending',
    chunks       INTEGER DEFAULT 0,
    elapsed_ms   INTEGER DEFAULT 0,
    error        TEXT,
    started_at   REAL,
    finished_at  REAL
);
"""


@dataclass
class FileStatus:
    path: str
    status: str
    chunks: int
    elapsed_ms: int
    error: str | None


class ProgressTracker:

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")  # safe for concurrent writes
        self._conn.execute(_DDL)
        self._conn.commit()

    # ── Registration ──────────────────────────────────────────────────────────

    def register_files(self, paths: list[Path]) -> None:
        """Register files as pending. Already-registered files are left as-is."""
        self._conn.executemany(
            "INSERT OR IGNORE INTO files (path, status) VALUES (?, 'pending')",
            [(str(p),) for p in paths],
        )
        self._conn.commit()

    def pending_files(self) -> list[Path]:
        """Return files not yet successfully processed (pending or failed)."""
        rows = self._conn.execute(
            "SELECT path FROM files WHERE status IN ('pending', 'failed') ORDER BY path"
        ).fetchall()
        return [Path(r[0]) for r in rows]

    def reset_stuck(self) -> int:
        """Reset files stuck in 'processing' back to 'pending' (e.g. after crash)."""
        cur = self._conn.execute(
            "UPDATE files SET status='pending', started_at=NULL "
            "WHERE status='processing'"
        )
        self._conn.commit()
        return cur.rowcount

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def mark_processing(self, path: Path) -> None:
        self._conn.execute(
            "UPDATE files SET status='processing', started_at=? WHERE path=?",
            (time.time(), str(path)),
        )
        self._conn.commit()

    def mark_done(self, path: Path, chunks: int, elapsed_ms: int) -> None:
        self._conn.execute(
            "UPDATE files SET status='done', chunks=?, elapsed_ms=?, "
            "finished_at=?, error=NULL WHERE path=?",
            (chunks, elapsed_ms, time.time(), str(path)),
        )
        self._conn.commit()

    def mark_failed(self, path: Path, error: str) -> None:
        self._conn.execute(
            "UPDATE files SET status='failed', error=?, finished_at=? WHERE path=?",
            (error, time.time(), str(path)),
        )
        self._conn.commit()

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        row = self._conn.execute("""
            SELECT
                COUNT(*)                                    AS total,
                SUM(status = 'done')                        AS done,
                SUM(status = 'failed')                      AS failed,
                SUM(status = 'processing')                  AS processing,
                SUM(status = 'pending')                     AS pending,
                SUM(chunks)                                 AS total_chunks,
                AVG(CASE WHEN elapsed_ms > 0
                         THEN elapsed_ms END)               AS avg_ms
            FROM files
        """).fetchone()

        total, done, failed, processing, pending, total_chunks, avg_ms = row
        done = done or 0
        failed = failed or 0

        eta_s = None
        remaining = (pending or 0) + (processing or 0)
        if avg_ms and remaining:
            eta_s = round((avg_ms * remaining) / 1000)

        return {
            "total":        total or 0,
            "done":         done,
            "failed":       failed,
            "processing":   processing or 0,
            "pending":      pending or 0,
            "total_chunks": total_chunks or 0,
            "avg_ms":       round(avg_ms) if avg_ms else None,
            "eta_seconds":  eta_s,
        }

    def failed_files(self) -> list[FileStatus]:
        rows = self._conn.execute(
            "SELECT path, status, chunks, elapsed_ms, error "
            "FROM files WHERE status='failed' ORDER BY path"
        ).fetchall()
        return [FileStatus(*r) for r in rows]
