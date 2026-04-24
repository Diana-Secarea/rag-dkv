#!/usr/bin/env python3
"""
Document ingestion CLI.

Single file / small batch:
  python ingest.py --path ../documents/faq.pdf
  python ingest.py --path ../documents/

Thousands of documents (parallel + resume):
  python ingest.py --path ../documents/ --batch --workers 8
  python ingest.py --path ../documents/ --batch --workers 8 --recursive
  python ingest.py --retry        # re-process failed files from last run
  python ingest.py --progress     # show current batch progress

Other:
  python ingest.py --stats        # vector store statistics
  python ingest.py --reset        # clear the vector store
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

_backend = Path(__file__).resolve().parent.parent.parent.parent
if str(_backend) not in sys.path:
    sys.path.insert(0, str(_backend))


async def _build_deps():
    from app.core.config import get_settings
    from app.core.logging import setup_logging
    from app.infrastructure.embeddings.openai_embedding import OpenAIEmbedding
    from app.infrastructure.vector_store.qdrant import QdrantVectorStore
    from app.infrastructure.vector_store.dedup_store import DedupStore

    settings = get_settings()
    setup_logging(settings.log_level, "pretty")

    print("▶  Initialising embedding model…")
    embedding = OpenAIEmbedding(settings)
    await embedding.initialize()

    print("▶  Connecting to vector store…")
    qdrant = QdrantVectorStore(settings)
    store = DedupStore(qdrant, db_path=settings.data_dir / "dedup.db")
    await store.initialize()

    return settings, embedding, store


async def _ingest(path: Path, reset: bool = False) -> None:
    settings, embedding, store = await _build_deps()

    if reset:
        confirm = input("  ⚠  This will delete ALL indexed documents. Confirm? [y/N] ")
        if confirm.lower() != "y":
            print("  Aborted.")
            return
        await store.reset()
        print("  ✓  Vector store cleared.")
        return

    from app.services.kg_pipeline.ingestion_service import IngestionService
    service = IngestionService(store, embedding, settings)
    t0 = time.monotonic()

    if path.is_dir():
        print(f"▶  Ingesting directory: {path}")
        results = await service.ingest_directory(path)
    elif path.is_file():
        print(f"▶  Ingesting file: {path}")
        results = [await service.ingest_file(path)]
    else:
        print(f"  ✗  Path not found: {path}", file=sys.stderr)
        sys.exit(1)

    total_ms = round((time.monotonic() - t0) * 1000)
    total_chunks = sum(r.get("chunks", 0) for r in results)
    errors = [r for r in results if "error" in r]

    print(f"\n{'─' * 55}")
    print(f"  Files processed : {len(results)}")
    print(f"  Total chunks    : {total_chunks}")
    print(f"  Errors          : {len(errors)}")
    print(f"  Elapsed         : {total_ms} ms")

    if errors:
        print("\n  Failed files:")
        for r in errors:
            print(f"    ✗  {r['file']}: {r['error']}")

    store_count = await store.count()
    print(f"\n  Vector store total chunks: {store_count}")
    print("  ✓  Done\n")


async def _batch(
    path: Path,
    workers: int,
    recursive: bool,
) -> None:
    settings, embedding, store = await _build_deps()

    from app.services.kg_pipeline.batch_ingestion_service import BatchIngestionService
    from app.services.kg_pipeline.progress_tracker import ProgressTracker

    tracker = ProgressTracker(
        Path(settings.data_dir) / "ingest_progress.db"
    )
    batch = BatchIngestionService(store, embedding, settings, tracker)

    print(f"▶  Batch ingestion: {path}  workers={workers}  recursive={recursive}")
    await batch.ingest_directory(path, workers=workers, recursive=recursive)


async def _retry(workers: int) -> None:
    settings, embedding, store = await _build_deps()

    from app.services.kg_pipeline.batch_ingestion_service import BatchIngestionService
    from app.services.kg_pipeline.progress_tracker import ProgressTracker

    tracker = ProgressTracker(
        Path(settings.data_dir) / "ingest_progress.db"
    )
    batch = BatchIngestionService(store, embedding, settings, tracker)
    await batch.retry_failed(workers=workers)


async def _progress() -> None:
    from app.core.config import get_settings
    settings = get_settings()

    from app.services.kg_pipeline.progress_tracker import ProgressTracker
    tracker = ProgressTracker(
        Path(settings.data_dir) / "ingest_progress.db"
    )
    s = tracker.stats()

    print(f"\n  Total    : {s['total']}")
    print(f"  Done     : {s['done']}")
    print(f"  Failed   : {s['failed']}")
    print(f"  Pending  : {s['pending']}")
    print(f"  Chunks   : {s['total_chunks']}")
    if s["avg_ms"]:
        print(f"  Avg/file : {s['avg_ms']}ms")
    if s["eta_seconds"]:
        print(f"  ETA      : {s['eta_seconds']}s")

    if s["failed"]:
        print(f"\n  Failed files:")
        for f in tracker.failed_files():
            print(f"    ✗  {f.path}: {f.error}")


async def _stats() -> None:
    from app.core.config import get_settings
    from app.infrastructure.vector_store.qdrant import QdrantVectorStore

    settings = get_settings()
    store = QdrantVectorStore(settings)
    await store.initialize()
    count = await store.count()
    print(f"  Collection : {settings.qdrant_collection_name}")
    print(f"  Chunks     : {count}")
    print(f"  Qdrant URL : {settings.qdrant_url}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Document ingestion — kg-pipeline"
    )
    parser.add_argument("--path", type=Path, help="File or directory to ingest")
    parser.add_argument("--batch", action="store_true",
                        help="Batch mode: parallel processing with resume")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent workers for batch mode (default: 4)")
    parser.add_argument("--recursive", action="store_true",
                        help="Walk subdirectories in batch mode")
    parser.add_argument("--retry", action="store_true",
                        help="Retry failed files from last batch run")
    parser.add_argument("--progress", action="store_true",
                        help="Show current batch progress")
    parser.add_argument("--reset", action="store_true",
                        help="Clear the entire vector store")
    parser.add_argument("--stats", action="store_true",
                        help="Show vector store statistics")
    args = parser.parse_args()

    if args.stats:
        asyncio.run(_stats())
    elif args.progress:
        asyncio.run(_progress())
    elif args.retry:
        asyncio.run(_retry(workers=args.workers))
    elif args.reset:
        asyncio.run(_ingest(Path("."), reset=True))
    elif args.path and args.batch:
        asyncio.run(_batch(args.path, workers=args.workers, recursive=args.recursive))
    elif args.path:
        asyncio.run(_ingest(args.path))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
