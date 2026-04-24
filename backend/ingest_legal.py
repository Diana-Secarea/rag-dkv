"""
CLI for legal document ingestion.

Usage:
  python ingest_legal.py --url URL --law-title TITLE [--language de]
  python ingest_legal.py --file targets.json   # [{url, law_title, language}, ...]
  python ingest_legal.py --stats               # show Qdrant collection stats
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.domain.exceptions import AppError
from data_ingestion.pipeline import LegalIngestionPipeline


async def _run_single(url: str, law_title: str, language: str) -> None:
    settings = get_settings()
    pipeline = LegalIngestionPipeline(settings)
    await pipeline.initialize()
    result = await pipeline.run(url=url, law_title=law_title, language=language)
    print(json.dumps(result, indent=2, ensure_ascii=False))


async def _run_file(path: str) -> None:
    with open(path, encoding="utf-8") as fh:
        targets = json.load(fh)

    settings = get_settings()
    pipeline = LegalIngestionPipeline(settings)
    await pipeline.initialize()
    results = await pipeline.run_many(targets)
    print(json.dumps(results, indent=2, ensure_ascii=False))


async def _show_stats() -> None:
    from app.infrastructure.vector_store.qdrant import QdrantVectorStore

    settings = get_settings()
    store = QdrantVectorStore(settings)
    await store.initialize()
    count = await store.count()
    stats = {
        "collection": settings.qdrant_collection_name,
        "qdrant_url": settings.qdrant_url,
        "chunk_count": count,
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Legal document ingestion CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", metavar="URL", help="Single document URL to ingest")
    group.add_argument("--file", metavar="PATH", help="JSON file with list of targets")
    group.add_argument("--stats", action="store_true", help="Show Qdrant collection statistics")

    parser.add_argument(
        "--law-title",
        metavar="TITLE",
        default="",
        help="Human-readable law title (required with --url)",
    )
    parser.add_argument(
        "--language",
        metavar="LANG",
        default="de",
        help="ISO 639-1 language code (default: de)",
    )
    parser.add_argument(
        "--log-level",
        metavar="LEVEL",
        default="INFO",
        help="Logging level (default: INFO)",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, log_format="pretty")

    try:
        if args.stats:
            asyncio.run(_show_stats())

        elif args.file:
            asyncio.run(_run_file(args.file))

        else:
            if not args.law_title:
                parser.error("--law-title is required when using --url")
            asyncio.run(_run_single(args.url, args.law_title, args.language))

    except AppError as exc:
        print(f"Error: {exc.detail}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
