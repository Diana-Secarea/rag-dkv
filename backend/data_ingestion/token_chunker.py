"""
tiktoken-based 150-token splitter for parsed legal articles.

Splits plain_text into chunks of at most max_tokens tokens.
The html_content slice is approximated by character-offset ratio so that
each TokenChunk carries an HTML representation of roughly the same passage.
"""
from __future__ import annotations

import structlog
import tiktoken

from app.domain.models import ParsedArticle
from data_ingestion.models import TokenChunk

logger = structlog.get_logger(__name__)

_ENCODING_NAME = "cl100k_base"


class TokenChunker:
    """Split a ParsedArticle into fixed-size token chunks."""

    def __init__(self, max_tokens: int = 150) -> None:
        self._max_tokens = max_tokens
        self._enc = tiktoken.get_encoding(_ENCODING_NAME)

    def chunk(self, article: ParsedArticle) -> list[TokenChunk]:
        """Return a list of TokenChunks for the given article."""
        text = article.plain_text
        html = article.clean_html

        if not text.strip():
            logger.warning(
                "token_chunker_empty_text",
                article_id=article.source_article.article_id,
            )
            return []

        tokens = self._enc.encode(text)
        total_tokens = len(tokens)
        total_chars = len(text)

        chunks: list[TokenChunk] = []
        start_token = 0

        while start_token < total_tokens:
            end_token = min(start_token + self._max_tokens, total_tokens)
            chunk_tokens = tokens[start_token:end_token]
            chunk_text = self._enc.decode(chunk_tokens)

            # Estimate character positions in plain_text for this token range
            char_start = int(start_token / total_tokens * total_chars) if total_tokens else 0
            char_end = int(end_token / total_tokens * total_chars) if total_tokens else total_chars

            # Map the same ratio onto html to extract a representative html slice
            total_html_chars = len(html)
            html_start = int(char_start / total_chars * total_html_chars) if total_chars else 0
            html_end = int(char_end / total_chars * total_html_chars) if total_chars else total_html_chars
            html_slice = html[html_start:html_end]

            chunks.append(
                TokenChunk(
                    chunk_index=len(chunks),
                    total_chunks=0,  # filled in below after we know the total
                    html_content=html_slice,
                    plain_text=chunk_text.strip(),
                    token_count=len(chunk_tokens),
                )
            )
            start_token = end_token

        total = len(chunks)
        for c in chunks:
            c.total_chunks = total

        logger.debug(
            "token_chunker_done",
            article_id=article.source_article.article_id,
            total_tokens=total_tokens,
            chunks=total,
            max_tokens=self._max_tokens,
        )
        return chunks
