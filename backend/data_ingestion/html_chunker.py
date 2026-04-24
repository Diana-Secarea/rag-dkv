"""
BeautifulSoup4-based HTML article extractor for legal documents.

Attempts multiple strategies to identify article boundaries:
  1. <article> elements
  2. Block elements containing § / Art. / Article headings
  3. h2/h3-delimited sections
  4. Fallback: entire <body> as one article
"""
from __future__ import annotations

import re

import structlog
from bs4 import BeautifulSoup, Tag

from app.domain.models import LegalArticle

logger = structlog.get_logger(__name__)

# Patterns that identify the start of a legal article
_ARTICLE_ID_RE = re.compile(
    r"(§\s*\d+[a-z]?|Art(?:ikel)?\.\s*\d+[a-z]?|Article\s+\d+[a-z]?)",
    re.IGNORECASE,
)


class LegalHtmlChunker:
    """Extract individual legal articles from raw HTML."""

    def extract_articles(
        self,
        raw_html: str,
        url: str,
        law_title: str,
        language: str = "de",
    ) -> list[LegalArticle]:
        """Parse raw_html and return one LegalArticle per identified article section."""
        soup = BeautifulSoup(raw_html, "lxml")
        articles: list[LegalArticle] = []

        # Strategy 1: explicit <article> elements
        article_tags = soup.find_all("article")
        if article_tags:
            logger.debug("html_chunker_strategy", strategy="article_tags", url=url, count=len(article_tags))
            for tag in article_tags:
                article = self._tag_to_article(tag, url, law_title, language, soup)
                if article:
                    articles.append(article)
            if articles:
                logger.info("html_chunker_done", url=url, articles=len(articles), strategy="article_tags")
                return articles

        # Strategy 2: divs/sections that contain an article-id heading
        candidates = soup.find_all(["div", "section"])
        matched: list[Tag] = []
        for tag in candidates:
            heading = tag.find(["h1", "h2", "h3", "h4"])
            if heading and _ARTICLE_ID_RE.search(heading.get_text()):
                # Only pick the smallest container (not a parent that also matches)
                if not any(tag in c.parents for c in matched):
                    matched.append(tag)  # type: ignore[arg-type]

        if matched:
            logger.debug("html_chunker_strategy", strategy="div_headings", url=url, count=len(matched))
            for tag in matched:
                article = self._tag_to_article(tag, url, law_title, language, soup)
                if article:
                    articles.append(article)
            if articles:
                logger.info("html_chunker_done", url=url, articles=len(articles), strategy="div_headings")
                return articles

        # Strategy 3: h2/h3 delimited blocks
        body = soup.find("body") or soup
        articles = self._split_by_headings(body, url, law_title, language)  # type: ignore[arg-type]
        if articles:
            logger.info("html_chunker_done", url=url, articles=len(articles), strategy="heading_split")
            return articles

        # Fallback: entire body
        logger.warning("html_chunker_fallback", url=url)
        body_tag = soup.find("body") or soup
        article_id = _ARTICLE_ID_RE.search(body_tag.get_text() or "")
        aid = article_id.group(1) if article_id else "main"
        articles = [
            LegalArticle(
                url=url,
                law_title=law_title,
                article_id=aid,
                article_title=law_title,
                heading_path=[],
                raw_html=str(body_tag),
                language=language,
            )
        ]
        logger.info("html_chunker_done", url=url, articles=1, strategy="fallback")
        return articles

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _tag_to_article(
        self,
        tag: Tag,
        url: str,
        law_title: str,
        language: str,
        soup: BeautifulSoup,
    ) -> LegalArticle | None:
        text = tag.get_text(separator=" ", strip=True)
        if not text:
            return None

        heading = tag.find(["h1", "h2", "h3", "h4"])
        article_title = heading.get_text(strip=True) if heading else law_title

        id_match = _ARTICLE_ID_RE.search(text)
        article_id = id_match.group(1).replace(" ", "_") if id_match else "unknown"

        heading_path = self._build_heading_path(tag, soup)

        return LegalArticle(
            url=url,
            law_title=law_title,
            article_id=article_id,
            article_title=article_title,
            heading_path=heading_path,
            raw_html=str(tag),
            language=language,
        )

    def _build_heading_path(self, tag: Tag, soup: BeautifulSoup) -> list[str]:
        """Walk ancestors collecting h1/h2/h3 text to build a breadcrumb."""
        path: list[str] = []
        for ancestor in reversed(list(tag.parents)):
            if not isinstance(ancestor, Tag):
                continue
            heading = ancestor.find(["h1", "h2", "h3"], recursive=False)
            if heading:
                text = heading.get_text(strip=True)
                if text and text not in path:
                    path.append(text)
        return path

    def _split_by_headings(
        self,
        body: Tag,
        url: str,
        law_title: str,
        language: str,
    ) -> list[LegalArticle]:
        """Split body content into sections at each h2/h3 boundary."""
        articles: list[LegalArticle] = []
        current_heading = law_title
        current_html_parts: list[str] = []
        current_id = "intro"

        for child in body.children:
            if not isinstance(child, Tag):
                continue
            if child.name in ("h2", "h3"):
                # Flush the previous section
                if current_html_parts:
                    combined_html = "".join(current_html_parts)
                    id_match = _ARTICLE_ID_RE.search(current_heading)
                    aid = id_match.group(1).replace(" ", "_") if id_match else current_id
                    articles.append(
                        LegalArticle(
                            url=url,
                            law_title=law_title,
                            article_id=aid,
                            article_title=current_heading,
                            heading_path=[],
                            raw_html=combined_html,
                            language=language,
                        )
                    )
                current_heading = child.get_text(strip=True)
                current_html_parts = [str(child)]
                current_id = f"section_{len(articles)}"
            else:
                current_html_parts.append(str(child))

        # Flush last section
        if current_html_parts:
            combined_html = "".join(current_html_parts)
            id_match = _ARTICLE_ID_RE.search(current_heading)
            aid = id_match.group(1).replace(" ", "_") if id_match else current_id
            articles.append(
                LegalArticle(
                    url=url,
                    law_title=law_title,
                    article_id=aid,
                    article_title=current_heading,
                    heading_path=[],
                    raw_html=combined_html,
                    language=language,
                )
            )

        return articles
