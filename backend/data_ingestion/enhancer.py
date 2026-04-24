"""
GPT-4.1-mini chunk enhancer.

For each TokenChunk it asks GPT-4.1-mini to produce:
  - a one-sentence contextual summary
  - 2-3 Q&A pairs that a reader might ask about the passage

Returns EnhancedChunk objects ready for embedding and upload.
"""
from __future__ import annotations

import asyncio
import json
import re

import structlog

from app.core.config import Settings
from app.domain.models import EnhancedChunk, ParsedArticle, QAPair
from app.infrastructure.llm.openai_client import OpenAIClient
from data_ingestion.models import TokenChunk

logger = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are a legal document analyst. Given a passage from a legal text, produce:
1. A concise one-sentence summary (key: "summary")
2. Two or three realistic questions a reader might ask, each with a direct answer (key: "qa_pairs")

Return ONLY valid JSON in this exact format — no markdown, no code fences:
{"summary": "...", "qa_pairs": [{"question": "...", "answer": "..."}, ...]}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _safe_parse_json(raw: str) -> tuple[str, list[QAPair]]:
    """Parse LLM JSON output, falling back gracefully on malformed input."""
    try:
        match = _JSON_RE.search(raw)
        if not match:
            return "", []
        data = json.loads(match.group())
        summary = data.get("summary", "") or ""
        raw_pairs = data.get("qa_pairs", []) or []
        qa_pairs = [
            QAPair(question=p.get("question", ""), answer=p.get("answer", ""))
            for p in raw_pairs
            if isinstance(p, dict)
        ]
        return summary, qa_pairs
    except (json.JSONDecodeError, TypeError):
        logger.warning("enhancer_json_parse_failed", raw_snippet=raw[:200])
        return "", []


class ChunkEnhancer:
    """Enhance TokenChunks with summaries and Q&A pairs via GPT-4.1-mini."""

    def __init__(self, llm: OpenAIClient, settings: Settings) -> None:
        self._llm = llm
        self._model = settings.openai_enhance_model
        self._semaphore = asyncio.Semaphore(settings.legal_enhance_concurrency)

    async def enhance(
        self,
        chunk: TokenChunk,
        article: ParsedArticle,
    ) -> EnhancedChunk:
        """Produce an EnhancedChunk for a single TokenChunk."""
        src = article.source_article
        context = f"Law: {src.law_title}\nArticle: {src.article_title}\n\n{chunk.plain_text}"

        async with self._semaphore:
            logger.debug(
                "enhancer_start",
                article_id=src.article_id,
                chunk_index=chunk.chunk_index,
            )
            raw = await self._llm.complete(
                system_prompt=_SYSTEM_PROMPT,
                user_message=context,
                model=self._model,
                max_tokens=512,
                temperature=0.0,
            )

        summary, qa_pairs = _safe_parse_json(raw)

        logger.debug(
            "enhancer_done",
            article_id=src.article_id,
            chunk_index=chunk.chunk_index,
            summary_len=len(summary),
            qa_count=len(qa_pairs),
        )

        return EnhancedChunk(
            article_id=src.article_id,
            url=src.url,
            law_title=src.law_title,
            article_title=src.article_title,
            heading_path=src.heading_path,
            chunk_index=chunk.chunk_index,
            total_chunks_in_article=chunk.total_chunks,
            content=chunk.plain_text,
            html_content=chunk.html_content,
            contextual_summary=summary,
            qa_pairs=qa_pairs,
            language=src.language,
        )

    async def enhance_many(
        self,
        chunks: list[TokenChunk],
        article: ParsedArticle,
    ) -> list[EnhancedChunk]:
        """Enhance all chunks for an article concurrently (bounded by semaphore)."""
        logger.info(
            "enhancer_many_start",
            article_id=article.source_article.article_id,
            chunk_count=len(chunks),
        )
        results = await asyncio.gather(
            *[self.enhance(c, article) for c in chunks],
            return_exceptions=False,
        )
        logger.info(
            "enhancer_many_done",
            article_id=article.source_article.article_id,
            chunk_count=len(results),
        )
        return list(results)
