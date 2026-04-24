"""
Domain models — the language of the application.

These are pure data structures with no infrastructure dependencies.
They cross every layer boundary and define the contracts between them.
"""
from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


# ── Document processing ───────────────────────────────────────────────────────

class DocType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    IMAGE = "image"   # JPG / PNG processed via OCR


class ChunkMetadata(BaseModel):
    """All provenance information attached to a document chunk."""
    source: str                        # original filename / URL
    doc_type: DocType
    section: str | None = None         # nearest heading above this chunk
    page: int | None = None            # page number (PDFs)
    chunk_index: int = 0               # position within the document
    language: str | None = None        # ISO 639-1 code, e.g. "en", "de"
    total_chunks: int = 0              # total chunks from this document
    user_id: str = "default"           # tenant — every chunk is owned by one user
    extra_payload: dict = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """A single retrievable unit stored in the vector database."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    metadata: ChunkMetadata



# ── Chat domain ───────────────────────────────────────────────────────────────

class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = "default"


class SourceReference(BaseModel):
    """A document chunk referenced in a response, shown to the user."""
    source: str
    section: str | None
    page: int | None
    snippet: str                      # first ~200 chars of the chunk


class ChatStreamEvent(BaseModel):
    """
    Typed SSE event.  Using a discriminated union keeps the client-side
    parsing logic simple: switch on `type`.
    """
    type: Literal["token", "sources", "metrics", "error", "done"]
    # Only one of these will be populated per event
    content: str | None = None
    sources: list[SourceReference] | None = None
    metrics: dict | None = None
    message: str | None = None        # error message


# ── Retrieval ─────────────────────────────────────────────────────────────────

class RetrievedChunk(BaseModel):
    chunk: DocumentChunk
    score: float                      # cosine similarity [0, 1]
