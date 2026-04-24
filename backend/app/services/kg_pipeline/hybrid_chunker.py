"""
4-Layer HybridChunker for RAG document ingestion.

Layer 1 — Structure
    Respect boundaries produced by the document processor: headings, tables,
    paragraphs are already separated into ParsedSection objects.  Tables are
    always kept atomic regardless of size.

Layer 2 — Semantic merge
    Embed adjacent non-table sections and merge consecutive pairs when
    cosine_similarity > MERGE_THRESHOLD *and* the combined text fits within
    max_tokens.  Keeps related sentences together so retrieval returns coherent
    passages rather than isolated fragments.

Layer 3 — Smart split
    If a section (merged or originally large) still exceeds max_tokens, split it
    at sentences rather than at an arbitrary token boundary.  The split point is
    chosen at the sentence pair with the *lowest* cosine similarity — the
    natural topic seam inside the text.  Recursively applied until every piece
    fits.

Layer 4 — Breadcrumbs
    Every final chunk is prefixed with its full heading hierarchy:
        "Chapter 3 > Section 2\\n\\nActual chunk text..."
    This embeds structural location directly in the vector representation, so
    the LLM always knows where the passage came from without needing surrounding
    chunks.

Fallback (no embedding model)
    If embedding_model=None, Layers 2 & 3 are skipped.  Merging is omitted;
    splits use paragraph boundaries.  Breadcrumbs (Layer 4) still apply.
"""
from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import tiktoken

from app.infrastructure.document_processor.base import ParsedSection

if TYPE_CHECKING:
    from app.infrastructure.embeddings.base import EmbeddingModel

_ENC = tiktoken.get_encoding("cl100k_base")
_MIN_PARENT_TOKENS = 50
_MERGE_THRESHOLD = 0.75  # cosine similarity above which adjacent sections merge


# ── Utilities ─────────────────────────────────────────────────────────────────

def _count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _fix_spurious_word_splits(text: str) -> str:
    """Repair OCR artifacts like 'fi rst' → 'first'."""
    return re.sub(r"(?<=[a-z])\s(?=[a-z]{1,3}(?:\s|$))", "", text)


def _with_breadcrumb(text: str, headings: list[str]) -> str:
    if not headings:
        return text
    breadcrumb = " > ".join(h for h in headings if h)
    return f"{breadcrumb}\n\n{text}" if breadcrumb else text


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences for German and English.
    Splits on . ! ? followed by whitespace + an uppercase letter,
    and also on paragraph breaks.
    """
    raw = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÜÖÄ\"\'(])|(?:\n{2,})", text)
    sentences = [s.strip() for s in raw if s.strip()]
    return sentences if sentences else [text]


# ── Internal section repr ────────────────────────────────────────────────────

class _Section:
    __slots__ = ("text", "headings", "page", "is_table", "metadata")

    def __init__(
        self,
        text: str,
        headings: list[str],
        page: int | None,
        is_table: bool,
        metadata: dict,
    ) -> None:
        self.text = text
        self.headings = headings
        self.page = page
        self.is_table = is_table
        self.metadata = metadata


# ── HybridChunker ────────────────────────────────────────────────────────────

class HybridChunker:
    """
    4-layer semantic + structural chunker.

    Usage:
        chunker = HybridChunker(max_tokens=2048)
        chunks = await chunker.chunk(sections, embedding_model)
        # → list[(text_with_breadcrumb, heading, page)]
    """

    def __init__(self, max_tokens: int = 2048) -> None:
        self._max = max_tokens

    async def chunk(
        self,
        sections: list[ParsedSection],
        embedding_model: "EmbeddingModel | None" = None,
    ) -> list[tuple[str, str | None, int | None]]:
        # ── Normalise input (Layer 1) ────────────────────────────────────────
        items: list[_Section] = []
        for s in sections:
            text = _fix_spurious_word_splits(s.text.strip())
            if not text:
                continue
            headings: list[str] = list(s.metadata.get("headings", []))
            if not headings and s.section_heading:
                headings = [s.section_heading]
            items.append(_Section(
                text=text,
                headings=headings,
                page=s.page,
                is_table=s.is_table,
                metadata=s.metadata,
            ))

        if not items:
            return []

        # ── Layer 2: semantic merge ──────────────────────────────────────────
        if embedding_model is not None:
            items = await self._semantic_merge(items, embedding_model)

        # ── Layers 3 + 4: smart split + breadcrumbs ─────────────────────────
        result: list[tuple[str, str | None, int | None]] = []
        for item in items:
            heading = item.headings[-1] if item.headings else None
            enriched = _with_breadcrumb(item.text, item.headings)

            if _count_tokens(enriched) <= self._max:
                result.append((enriched, heading, item.page))
            else:
                if embedding_model is not None and not item.is_table:
                    parts = await self._smart_split(
                        item.text, item.headings, embedding_model
                    )
                else:
                    parts = self._para_split(item.text, item.headings)
                for chunk_text in parts:
                    result.append((chunk_text, heading, item.page))

        return result

    # ── Layer 2: semantic merge ────────────────────────────────────────────

    async def _semantic_merge(
        self,
        items: list[_Section],
        model: "EmbeddingModel",
    ) -> list[_Section]:
        """
        Greedily merge adjacent non-table sections that are semantically
        similar and fit within the token budget.
        """
        # Batch-embed all non-table sections upfront
        indices = [i for i, item in enumerate(items) if not item.is_table]
        if not indices:
            return items

        texts = [items[i].text for i in indices]
        embeddings = await model.embed_documents(texts)
        emb_map: dict[int, list[float]] = dict(zip(indices, embeddings))

        result: list[_Section] = []
        i = 0
        while i < len(items):
            current = items[i]
            current_emb = emb_map.get(i)

            # Try to keep merging current with the next item
            while (
                current_emb is not None
                and not current.is_table
                and i + 1 < len(items)
                and not items[i + 1].is_table
                and (i + 1) in emb_map
            ):
                nxt = items[i + 1]
                sim = _cosine_sim(current_emb, emb_map[i + 1])
                combined = current.text + "\n\n" + nxt.text

                if sim >= _MERGE_THRESHOLD and _count_tokens(combined) <= self._max:
                    current = _Section(
                        text=combined,
                        headings=current.headings,
                        page=current.page,
                        is_table=False,
                        metadata=current.metadata,
                    )
                    # Re-embed the merged text so the next comparison is accurate
                    current_emb = (await model.embed_documents([combined]))[0]
                    i += 1  # skip the consumed item
                else:
                    break

            result.append(current)
            i += 1

        return result

    # ── Layer 3: smart split ───────────────────────────────────────────────

    async def _smart_split(
        self,
        text: str,
        headings: list[str],
        model: "EmbeddingModel",
    ) -> list[str]:
        """
        Split text at the sentence boundary with the lowest cosine similarity
        (the natural topic seam).  Recursively splits until every piece fits
        within max_tokens.
        """
        sentences = _split_sentences(text)
        if len(sentences) <= 1:
            return self._para_split(text, headings)

        embeddings = await model.embed_documents(sentences)

        # Find the adjacent pair with minimum similarity = natural topic break
        sims = [
            _cosine_sim(embeddings[j], embeddings[j + 1])
            for j in range(len(embeddings) - 1)
        ]
        split_idx = sims.index(min(sims)) + 1  # sentences before split_idx go left

        left = " ".join(sentences[:split_idx]).strip()
        # Prepend the last sentence of the left side to the right side so
        # the right chunk retains the bridging context across the topic seam.
        overlap = sentences[split_idx - 1:split_idx]
        right = " ".join(overlap + sentences[split_idx:]).strip()

        parts: list[str] = []
        for part_text in (left, right):
            if not part_text:
                continue
            enriched = _with_breadcrumb(part_text, headings)
            if _count_tokens(enriched) <= self._max:
                parts.append(enriched)
            else:
                parts.extend(await self._smart_split(part_text, headings, model))

        return parts or [_with_breadcrumb(text, headings)]

    # ── Fallback: paragraph split (no embedding model) ────────────────────

    def _para_split(self, text: str, headings: list[str]) -> list[str]:
        """
        Token-budget split at paragraph boundaries.  Used when no embedding
        model is provided or when sentence-level splitting cannot reduce further.
        """
        breadcrumb = " > ".join(h for h in headings if h)
        overhead = _count_tokens(breadcrumb + "\n\n") if breadcrumb else 0
        available = self._max - overhead

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        chunks: list[str] = []
        buffer: list[str] = []
        buf_tokens = 0

        for para in paragraphs:
            para_tokens = _count_tokens(para)

            if not buffer:
                buffer.append(para)
                buf_tokens = para_tokens
                continue

            # Short-parent guard: keep merging until buffer has enough content
            if buf_tokens < _MIN_PARENT_TOKENS:
                buffer.append(para)
                buf_tokens += para_tokens
                continue

            if buf_tokens + para_tokens > available:
                chunks.append(_with_breadcrumb("\n\n".join(buffer), headings))
                buffer = [para]
                buf_tokens = para_tokens
            else:
                buffer.append(para)
                buf_tokens += para_tokens

        if buffer:
            chunks.append(_with_breadcrumb("\n\n".join(buffer), headings))

        return chunks or [_with_breadcrumb(text, headings)]
