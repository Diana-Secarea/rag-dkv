"""
GPT-4.1-mini document-level summariser.

Produces a 3-5 sentence LawDocumentSummary describing the overall scope
of a legal document, using a condensed view of all its articles.
"""
from __future__ import annotations

import structlog

from app.core.config import Settings
from app.domain.models import LawDocumentSummary, ParsedArticle
from app.infrastructure.llm.openai_client import OpenAIClient

logger = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are a legal analyst. Given a structured overview of a law or regulation,
write a concise 3-5 sentence summary describing:
- What topics or matters this law covers
- Who it applies to
- Its main obligations or rights

Return only the summary text — no headings, no bullet points, no markdown."""

_ARTICLE_PREVIEW_CHARS = 200


class LawSummariser:
    """Produce a document-level summary for a crawled legal document."""

    def __init__(self, llm: OpenAIClient, settings: Settings) -> None:
        self._llm = llm
        self._model = settings.openai_enhance_model

    async def summarise(
        self,
        url: str,
        law_title: str,
        articles: list[ParsedArticle],
        total_chunks: int,
        language: str = "de",
    ) -> LawDocumentSummary:
        """Build context from articles and call GPT-4.1-mini for a summary."""
        lines = [f"Law: {law_title}", f"URL: {url}", f"Total articles: {len(articles)}", ""]

        for art in articles:
            src = art.source_article
            preview = art.plain_text[:_ARTICLE_PREVIEW_CHARS].replace("\n", " ")
            lines.append(f"[{src.article_id}] {src.article_title}: {preview}...")

        context = "\n".join(lines)

        logger.info(
            "summariser_start",
            url=url,
            law_title=law_title,
            article_count=len(articles),
        )

        summary_text = await self._llm.complete(
            system_prompt=_SYSTEM_PROMPT,
            user_message=context,
            model=self._model,
            max_tokens=512,
            temperature=0.0,
        )
        summary_text = (summary_text or "").strip()

        logger.info(
            "summariser_done",
            url=url,
            summary_len=len(summary_text),
        )

        return LawDocumentSummary(
            url=url,
            law_title=law_title,
            summary=summary_text,
            article_count=len(articles),
            chunk_count=total_chunks,
            language=language,
        )
