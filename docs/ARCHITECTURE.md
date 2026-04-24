# Architecture Overview

## System Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              Browser                                     │
│  HTML/CSS/JS   ──── fetch (SSE stream) ──►  POST /api/v1/chat/stream    │
└─────────────────────────────────────────────────────────────────────────┘
                                                      │
                              ┌───────────────────────▼──────────────────┐
                              │           FastAPI Application             │
                              │                                           │
                              │  Middleware stack:                        │
                              │    RequestContext (request ID, timing)    │
                              │    RateLimit (sliding window, per IP)     │
                              │    Auth (optional bearer token)           │
                              │    CORS                                   │
                              │                                           │
                              │  ┌──────────────────────────────────────┐│
                              │  │          ChatService                  ││
                              │  │  1. Validate (guardrails)             ││
                              │  │  2. Retrieve context (RAG)            ││
                              │  │  3. Build hardened system prompt      ││
                              │  │  4. Stream LLM response               ││
                              │  │  5. Emit SSE events                   ││
                              │  └──────────┬────────────────────────────┘│
                              └─────────────┼────────────────────────────┘
                                            │
                          ┌─────────────────┼──────────────────┐
                          │                 │                   │
               ┌──────────▼───────┐  ┌─────▼────────┐  ┌─────▼────────┐
               │  RetrievalService│  │  GuardRails  │  │ AnthropicLLM │
               │                  │  │              │  │              │
               │  embed query     │  │  injection   │  │  Claude API  │
               │  vector search   │  │  detection   │  │  streaming   │
               │  dedup + format  │  │  length check│  │              │
               └──────────┬───────┘  └──────────────┘  └─────────────┘
                          │
              ┌───────────┼────────────┐
              │                        │
   ┌──────────▼──────────┐  ┌──────────▼──────────────┐
   │   ChromaDB           │  │  MultilingualEmbedding   │
   │   (local, HNSW)      │  │  intfloat/multilingual-  │
   │   cosine similarity  │  │  e5-base (sentence-      │
   │   persistent on disk │  │  transformers)           │
   └─────────────────────┘  └──────────────────────────┘
```

## Layer Architecture (Clean Architecture)

```
backend/
├── app/
│   ├── domain/           ← Entities, exceptions (no dependencies)
│   ├── infrastructure/   ← DB, LLM, embedding adapters (implements ports)
│   ├── services/         ← Use cases (orchestrates domain + infra)
│   └── api/              ← HTTP transport (FastAPI routes + middleware)
├── main.py               ← Application factory + lifespan
└── ingest.py             ← CLI tool (uses services layer directly)
```

**Dependency direction:** `api → services → infrastructure` and `services → domain`
Infrastructure adapters implement abstract base classes (ports) in `domain/`.

## RAG Pipeline

```
Document file
     │
     ▼
DocumentProcessor     ← Format-specific: PDF (pdfplumber+PyMuPDF),
     │                  DOCX (python-docx), HTML (BS4+html2text)
     │
     ▼
[ParsedSection]       ← Sections with headings, page numbers, table flags
     │
     ▼
SemanticChunker       ← Recursive split: paragraphs → sentences → words
     │                  Tables kept atomic; overlap windows for continuity
     ▼
[DocumentChunk]       ← id, content, ChunkMetadata (source, section, page)
     │
     ├──▶ EmbeddingModel.embed_documents()
     │         "passage: {text}" prefix (E5 asymmetric retrieval)
     │         ThreadPoolExecutor (non-blocking)
     │
     └──▶ ChromaVectorStore.upsert()   ← HNSW index, cosine similarity
```

**Query time:**
```
user message
     │
     ▼
EmbeddingModel.embed_query()    ← "query: {text}" prefix
     │
     ▼
ChromaVectorStore.query()       ← top-k with score threshold
     │
     ▼
RetrievalService._deduplicate() ← remove same-source near-duplicates
     │
     ▼
format_context()                ← [Source N: file — section (p. X)]
     │
     ▼
build_system_prompt()           ← inject into [CONTEXT]...[/CONTEXT] block
```

## Concurrency Model

| Component         | Strategy                                  |
|-------------------|-------------------------------------------|
| FastAPI            | async handlers + uvicorn multi-worker     |
| Embedding model    | ThreadPoolExecutor (CPU-bound, 2 threads) |
| ChromaDB           | ThreadPoolExecutor (blocking I/O, 4 th.)  |
| Anthropic LLM      | native async client (asyncio streams)     |
| Rate limiter       | in-process per-IP deque (sliding window)  |

## Data Flow (Single Chat Turn)

```
Client POST /api/v1/chat/stream
  → Middleware: assign request_id, check rate limit, check auth
  → ChatService.stream():
      1. validate_input() — regex + length check                  ~0 ms
      2. retrieval.retrieve() — embed + query ChromaDB          ~50-150 ms
      3. build_system_prompt() — inject context                   ~0 ms
      4. llm.stream_completion() — Claude API streaming        ~300-4000 ms
         yield token events as they arrive
      5. yield sources event
      6. yield metrics event
      7. yield done event
  → Client renders tokens progressively via ReadableStream
```

## Security Architecture

| Layer              | Mechanism                                         |
|--------------------|---------------------------------------------------|
| Secrets            | Environment variables, never in source code       |
| Prompt injection   | Pre-LLM regex detection (15+ patterns)            |
| System prompt      | Hardened with explicit override-resistance rules  |
| Input length       | Configurable max (default 2000 chars)             |
| Rate limiting      | Sliding window per IP (default 30 RPM)            |
| Auth               | Optional bearer token (X-API-Key)                |
| CORS               | Allowlist-based, configurable                     |
| Logs               | API keys never logged; request IDs for tracing   |
