"""
GPT-4o HTML restructurer for legal articles.

Sends raw article HTML to GPT-4o and receives cleaned HTML back.
The model strips navigation, ads, and boilerplate while preserving
all legal content, structure, and numbering.
"""
from __future__ import annotations

import asyncio
import re

import structlog
from bs4 import BeautifulSoup

from app.core.config import Settings
from app.domain.exceptions import LLMParseError
from app.domain.models import LegalArticle, ParsedArticle
from app.infrastructure.llm.openai_client import OpenAIClient

logger = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are a legal HTML cleaning specialist. Your task is to:
1. Remove all navigation, advertisements, headers, footers, cookie notices, and boilerplate
2. Preserve all legal content: article numbers, titles, paragraph text, lists, tables, footnotes
3. Preserve the semantic HTML structure (use <h1>-<h4>, <p>, <ul>, <ol>, <li>, <table>)
4. Return ONLY valid HTML — no markdown, no explanations, no code fences
5. Do not summarise or alter the legal text in any way

Return only the cleaned HTML fragment."""


def _strip_html(html: str) -> str:
    """Convert HTML to plain text, normalising whitespace."""
    soup = BeautifulSoup(html, "lxml")
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s{2,}", " ", text).strip()


class LLMParser:
    """Restructures raw article HTML using GPT-4o."""

    def __init__(self, llm: OpenAIClient, settings: Settings) -> None:
        self._llm = llm
        self._model = settings.openai_parse_model

    async def parse(self, article: LegalArticle) -> ParsedArticle:
        """Send article HTML to GPT-4o and return a ParsedArticle."""
        logger.debug("llm_parse_start", article_id=article.article_id, url=article.url)

        result = await self._llm.complete(
            system_prompt=_SYSTEM_PROMPT,
            user_message=article.raw_html,
            model=self._model,
            max_tokens=4096,
            temperature=0.0,
        )

        if not result or not result.strip():
            raise LLMParseError(
                f"GPT-4o returned empty output for article {article.article_id!r}"
            )

        clean_html = result.strip()
        plain_text = _strip_html(clean_html)

        logger.debug(
            "llm_parse_done",
            article_id=article.article_id,
            clean_html_len=len(clean_html),
            plain_text_len=len(plain_text),
        )

        return ParsedArticle(
            source_article=article,
            clean_html=clean_html,
            plain_text=plain_text,
        )

    async def parse_many(self, articles: list[LegalArticle]) -> list[ParsedArticle]:
        """Parse all articles concurrently."""
        logger.info("llm_parse_many_start", article_count=len(articles))
        results = await asyncio.gather(
            *[self.parse(a) for a in articles],
            return_exceptions=False,
        )
        logger.info("llm_parse_many_done", article_count=len(results))
        return list(results)
