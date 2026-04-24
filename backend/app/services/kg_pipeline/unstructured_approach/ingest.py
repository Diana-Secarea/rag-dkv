#!/usr/bin/env python3
"""
Document ingestion CLI — unstructured.io approach.

Usage examples:
  python ingest.py --path ../documents/          # ingest entire directory
  python ingest.py --path ../documents/faq.pdf   # ingest single file
  python ingest.py --path ../documents/report.xlsx  # XLSX, PPTX, email etc.
  python ingest.py --stats
  python ingest.py --reset

Supports all formats unstructured.io handles:
  PDF, DOCX, HTML, JPG/PNG, XLSX, PPTX, EML, MD, TXT, RTF
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

_backend = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(_backend) not in sys.path:
    sys.path.insert(0, str(_backend))


async def _ingest(path: Path, reset: bool = False) -> None:
    from app.core.config import get_settings
    from app.core.logging import setup_logging
    from app.infrastructure.embeddings.openai_embedding import OpenAIEmbedding
    from app.infrastructure.vector_store.qdrant import QdrantVectorStore
    from app.infrastructure.vector_store.dedup_store import DedupStore
    from app.services.kg_pipeline.unstructured_approach.ingestion_service import (
        UnstructuredIngestionService,
    )

    settings = get_settings()
    setup_logging(settings.log_level, "pretty")

    print("▶  Initialising embedding model…")
    embedding = OpenAIEmbedding(settings)
    await embedding.initialize()

    print("▶  Connecting to vector store…")
    qdrant = QdrantVectorStore(settings)
    store = DedupStore(qdrant, db_path=settings.data_dir / "dedup.db")
    await store.initialize()

    if reset:
        confirm = input("  ⚠  This will delete ALL indexed documents. Confirm? [y/N] ")
        if confirm.lower() != "y":
            print("  Aborted.")
            return
        await store.reset()
        print("  ✓  Vector store cleared.")
        return

    service = UnstructuredIngestionService(store, embedding, settings)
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
        description="Document ingestion — unstructured.io approach"
    )
    parser.add_argument("--path", type=Path, help="File or directory to ingest")
    parser.add_argument("--reset", action="store_true", help="Clear the vector store")
    parser.add_argument("--stats", action="store_true", help="Show vector store statistics")
    args = parser.parse_args()

    if args.stats:
        asyncio.run(_stats())
    elif args.reset:
        asyncio.run(_ingest(Path("."), reset=True))
    elif args.path:
        asyncio.run(_ingest(args.path))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
