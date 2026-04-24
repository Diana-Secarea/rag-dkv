"""
Legal document ingestion pipeline.

Orchestrates 8 steps:
  1. Crawl      — fetch raw HTML
  2. Chunk HTML — extract articles + hierarchy
  3. LLM Parse  — GPT-4o restructures HTML
  4. Token Chunk — 150-token splits
  5. Enhance    — GPT-4.1-mini summary + Q&A per chunk
  6. Summarise  — GPT-4.1-mini full doc summary
  7. Embed      — OpenAI text-embedding-3-large
  8. Upload     — Qdrant upsert
"""
from __future__ import annotations

import time

import structlog

from app.core.config import Settings
from app.domain.models import ParsedArticle
from app.infrastructure.llm.openai_client import OpenAIClient
from data_ingestion.crawler import LegalCrawler
from data_ingestion.embedder import LegalEmbedder
from data_ingestion.enhancer import ChunkEnhancer
from data_ingestion.html_chunker import LegalHtmlChunker
from data_ingestion.llm_parser import LLMParser
from data_ingestion.models import TokenChunk
from data_ingestion.summariser import LawSummariser
from data_ingestion.token_chunker import TokenChunker
from data_ingestion.uploader import QdrantUploader

logger = structlog.get_logger(__name__)


class LegalIngestionPipeline:
    """Full legal document ingestion orchestrator."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        llm = OpenAIClient(settings)

        self._crawler = LegalCrawler(settings)
        self._html_chunker = LegalHtmlChunker()
        self._llm_parser = LLMParser(llm, settings)
        self._token_chunker = TokenChunker(max_tokens=settings.legal_token_chunk_size)
        self._enhancer = ChunkEnhancer(llm, settings)
        self._summariser = LawSummariser(llm, settings)
        self._embedder = LegalEmbedder(settings)
        self._uploader = QdrantUploader(settings)

    async def initialize(self) -> None:
        """Initialise the embedding model and Qdrant connection."""
        await self._embedder.initialize()
        await self._uploader.initialize()
        logger.info("legal_pipeline_ready")

    async def run(
        self,
        url: str,
        law_title: str,
        language: str = "de",
    ) -> dict:
        """
        Run the full 8-step pipeline for a single document.

        Returns a summary dict with keys:
            url, law_title, articles, chunks, elapsed_ms, errors
        """
        start = time.monotonic()
        errors: list[str] = []

        log = logger.bind(url=url, law_title=law_title)
        log.info("pipeline_start")

        # ── Step 1: Crawl ──────────────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            page = await self._crawler.fetch(url)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"crawl: {exc}")
            log.error("pipeline_step_failed", step="crawl", error=str(exc))
            return self._summary(url, law_title, 0, 0, start, errors)
        log.info("pipeline_step_done", step="crawl", elapsed_ms=_ms(t0))

        # ── Step 2: HTML chunking ──────────────────────────────────────────────
        t0 = time.monotonic()
        articles_raw = self._html_chunker.extract_articles(
            page.raw_html, url, law_title, language
        )
        log.info("pipeline_step_done", step="html_chunk", elapsed_ms=_ms(t0), articles=len(articles_raw))

        # ── Step 3: LLM Parse ─────────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            parsed_articles: list[ParsedArticle] = await self._llm_parser.parse_many(articles_raw)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"llm_parse: {exc}")
            log.error("pipeline_step_failed", step="llm_parse", error=str(exc))
            return self._summary(url, law_title, len(articles_raw), 0, start, errors)
        log.info("pipeline_step_done", step="llm_parse", elapsed_ms=_ms(t0))

        # ── Step 4: Token chunking ─────────────────────────────────────────────
        t0 = time.monotonic()
        all_token_chunks: list[tuple[TokenChunk, ParsedArticle]] = []
        for parsed in parsed_articles:
            chunks = self._token_chunker.chunk(parsed)
            for chunk in chunks:
                all_token_chunks.append((chunk, parsed))
        log.info("pipeline_step_done", step="token_chunk", elapsed_ms=_ms(t0), chunks=len(all_token_chunks))

        # ── Step 5: Enhance ────────────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            enhanced_chunks = []
            for parsed in parsed_articles:
                article_chunks = [tc for tc, pa in all_token_chunks if pa is parsed]
                enhanced = await self._enhancer.enhance_many(article_chunks, parsed)
                enhanced_chunks.extend(enhanced)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"enhance: {exc}")
            log.error("pipeline_step_failed", step="enhance", error=str(exc))
            return self._summary(url, law_title, len(parsed_articles), 0, start, errors)
        log.info("pipeline_step_done", step="enhance", elapsed_ms=_ms(t0), chunks=len(enhanced_chunks))

        # ── Step 6: Summarise ──────────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            doc_summary = await self._summariser.summarise(
                url=url,
                law_title=law_title,
                articles=parsed_articles,
                total_chunks=len(enhanced_chunks),
                language=language,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"summarise: {exc}")
            log.warning("pipeline_step_failed", step="summarise", error=str(exc))
            # Non-fatal: continue without summary
            from app.domain.models import LawDocumentSummary
            doc_summary = LawDocumentSummary(
                url=url,
                law_title=law_title,
                summary="",
                article_count=len(parsed_articles),
                chunk_count=len(enhanced_chunks),
                language=language,
            )
        log.info("pipeline_step_done", step="summarise", elapsed_ms=_ms(t0))

        # ── Step 7: Embed ──────────────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            embeddings = await self._embedder.embed(enhanced_chunks)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"embed: {exc}")
            log.error("pipeline_step_failed", step="embed", error=str(exc))
            return self._summary(url, law_title, len(parsed_articles), len(enhanced_chunks), start, errors)
        log.info("pipeline_step_done", step="embed", elapsed_ms=_ms(t0))

        # ── Step 8: Upload ─────────────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            uploaded = await self._uploader.upload(enhanced_chunks, embeddings, doc_summary)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"upload: {exc}")
            log.error("pipeline_step_failed", step="upload", error=str(exc))
            return self._summary(url, law_title, len(parsed_articles), len(enhanced_chunks), start, errors)
        log.info("pipeline_step_done", step="upload", elapsed_ms=_ms(t0), uploaded=uploaded)

        elapsed = _ms(start)
        log.info("pipeline_done", elapsed_ms=elapsed, articles=len(parsed_articles), chunks=uploaded)

        return {
            "url": url,
            "law_title": law_title,
            "articles": len(parsed_articles),
            "chunks": uploaded,
            "elapsed_ms": elapsed,
            "errors": errors,
        }

    async def run_many(self, targets: list[dict]) -> list[dict]:
        """
        Run the pipeline for multiple targets sequentially.

        Each target dict must have keys: url, law_title, language (optional).
        """
        results = []
        for target in targets:
            result = await self.run(
                url=target["url"],
                law_title=target["law_title"],
                language=target.get("language", "de"),
            )
            results.append(result)
        return results

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _summary(
        url: str,
        law_title: str,
        articles: int,
        chunks: int,
        start: float,
        errors: list[str],
    ) -> dict:
        return {
            "url": url,
            "law_title": law_title,
            "articles": articles,
            "chunks": chunks,
            "elapsed_ms": _ms(start),
            "errors": errors,
        }


def _ms(start: float) -> int:
    return int((time.monotonic() - start) * 1000)
