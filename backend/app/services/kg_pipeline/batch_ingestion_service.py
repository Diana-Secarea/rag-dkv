"""
Batch ingestion service for thousands of documents.

Differences from IngestionService.ingest_directory()
─────────────────────────────────────────────────────
  • Parallel processing via asyncio semaphore (default: 4 concurrent files)
  • Progress tracking via SQLite (ProgressTracker) — every file status persisted
  • Resume: re-running the same command skips already-done files
  • Stuck recovery: files left in 'processing' state (crash) reset to 'pending'
  • Recursive directory walk (finds files in subdirectories)
  • Live progress printed every N files

Usage
─────
    tracker = ProgressTracker(Path("./data/ingest_progress.db"))
    batch = BatchIngestionService(store, embedding, settings, tracker)
    await batch.ingest_directory(Path("../documents"), workers=4)
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import structlog

from app.core.config import Settings
from app.infrastructure.embeddings.base import EmbeddingModel
from app.infrastructure.vector_store.base import VectorStore
from app.services.kg_pipeline.ingestion_service import IngestionService
from app.services.kg_pipeline.progress_tracker import ProgressTracker

logger = structlog.get_logger(__name__)


class BatchIngestionService:

    def __init__(
        self,
        vector_store: VectorStore,
        embedding: EmbeddingModel,
        settings: Settings,
        tracker: ProgressTracker,
    ) -> None:
        self._service = IngestionService(vector_store, embedding, settings)
        self._tracker = tracker
        self._settings = settings

    async def ingest_directory(
        self,
        directory: Path,
        workers: int = 4,
        recursive: bool = True,
        print_every: int = 10,
    ) -> dict:
        """
        Ingest all supported files in a directory.

        Args:
            directory:   Root directory to scan
            workers:     Max concurrent files being processed
            recursive:   Walk subdirectories
            print_every: Print progress every N completed files

        Returns:
            Final stats dict from ProgressTracker.
        """
        from app.infrastructure.document_processor.factory import supported_extensions

        exts = set(supported_extensions())

        # ── Discover files ────────────────────────────────────────────────────
        if recursive:
            files = [
                f for f in directory.rglob("*")
                if f.is_file() and f.suffix.lower() in exts
            ]
        else:
            files = [
                f for f in directory.iterdir()
                if f.is_file() and f.suffix.lower() in exts
            ]

        if not files:
            logger.warning("no_supported_files", directory=str(directory))
            return self._tracker.stats()

        # ── Register + resume ─────────────────────────────────────────────────
        self._tracker.register_files(files)
        stuck = self._tracker.reset_stuck()
        if stuck:
            logger.warning("reset_stuck_files", count=stuck)

        pending = self._tracker.pending_files()
        total = self._tracker.stats()["total"]

        logger.info(
            "batch_start",
            total=total,
            pending=len(pending),
            workers=workers,
        )

        if not pending:
            print("  ✓  All files already processed. Nothing to do.")
            return self._tracker.stats()

        print(f"  ▶  {len(pending)} files to process ({total - len(pending)} already done)")

        # ── Parallel processing ───────────────────────────────────────────────
        semaphore = asyncio.Semaphore(workers)
        completed = 0
        lock = asyncio.Lock()

        async def process_one(path: Path) -> None:
            nonlocal completed

            async with semaphore:
                self._tracker.mark_processing(path)
                try:
                    result = await self._service.ingest_file(path)
                    self._tracker.mark_done(
                        path,
                        chunks=result.get("chunks", 0),
                        elapsed_ms=result.get("elapsed_ms", 0),
                    )
                except Exception as exc:
                    error = getattr(exc, "detail", str(exc))
                    self._tracker.mark_failed(path, error)
                    logger.error("batch_file_failed", file=path.name, error=error)

                async with lock:
                    completed += 1
                    if completed % print_every == 0 or completed == len(pending):
                        self._print_progress(completed, len(pending))

        t0 = time.monotonic()
        await asyncio.gather(*[process_one(p) for p in pending])
        elapsed = round(time.monotonic() - t0)

        stats = self._tracker.stats()
        self._print_final(stats, elapsed)
        return stats

    async def retry_failed(self, workers: int = 4) -> dict:
        """Re-queue all failed files and process them again."""
        failed = self._tracker.failed_files()
        if not failed:
            print("  ✓  No failed files to retry.")
            return self._tracker.stats()

        # Reset failed → pending
        for f in failed:
            self._tracker._conn.execute(
                "UPDATE files SET status='pending', error=NULL WHERE path=?",
                (f.path,),
            )
        self._tracker._conn.commit()

        logger.info("retry_failed", count=len(failed))
        return await self.ingest_directory(
            Path(failed[0].path).parent,
            workers=workers,
        )

    # ── Display ───────────────────────────────────────────────────────────────

    @staticmethod
    def _print_progress(completed: int, total: int) -> None:
        pct = round(completed / total * 100)
        bar_len = 30
        filled = int(bar_len * completed / total)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"  [{bar}] {pct:3d}%  {completed}/{total}", end="\r", flush=True)

    @staticmethod
    def _print_final(stats: dict, elapsed_s: int) -> None:
        print()  # newline after progress bar
        print(f"\n{'─' * 55}")
        print(f"  Total files     : {stats['total']}")
        print(f"  Done            : {stats['done']}")
        print(f"  Failed          : {stats['failed']}")
        print(f"  Total chunks    : {stats['total_chunks']}")
        print(f"  Elapsed         : {elapsed_s}s")
        if stats["avg_ms"]:
            print(f"  Avg per file    : {stats['avg_ms']}ms")
        if stats["failed"]:
            print(f"\n  ⚠  {stats['failed']} files failed — run with --retry to re-process")
