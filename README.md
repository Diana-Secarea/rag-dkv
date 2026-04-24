# Customer Support AI — PoC

RAG-based customer support chatbot with multilingual support (German + English),
streaming responses, and production-aware architecture.

---

## Prerequisites

- Python 3.11+
- Docker (for Qdrant and Redis)
- An [OpenAI API key](https://platform.openai.com/api-keys) (used for both LLM and embeddings)

---

## Quick Start

### 1. Start infrastructure

```bash
docker compose up -d qdrant redis
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set:
#   OPENAI_API_KEY=sk-proj-...
```

### 3. Install dependencies

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Ingest documents

```bash
cd backend
python -m app.services.kg_pipeline.ingest --dir ../documents
```

### 5. Start the server

```bash
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

---

## Project Structure

```
.
├── backend/
│   ├── app/
│   │   ├── api/                  FastAPI routes + middleware
│   │   │   ├── routes/           chat.py, health.py
│   │   │   └── middleware.py     Auth, rate limiting, request context
│   │   ├── core/                 Config, logging, metrics
│   │   ├── domain/               Models, exceptions (no infra deps)
│   │   ├── infrastructure/
│   │   │   ├── document_processor/   PDF, DOCX, HTML, OCR processors
│   │   │   ├── embeddings/           OpenAI text-embedding-3-large
│   │   │   ├── llm/                  Anthropic + OpenAI clients
│   │   │   ├── vector_store/         Qdrant, DedupStore, ResponseCache
│   │   │   └── session_store.py      Redis-backed conversation history
│   │   └── services/
│   │       ├── kg_pipeline/      Ingestion, HybridChunker, BatchIngestion
│   │       ├── chat_service.py   Orchestrates chat + streaming
│   │       ├── rag_service.py    Retrieval-augmented generation
│   │       ├── retrieval_service.py
│   │       └── guardrails.py     Prompt injection protection
│   ├── scripts/
│   │   └── evaluate_rag.py       RAGAS evaluation script
│   ├── main.py                   Application factory + lifespan
│   └── requirements.txt
├── frontend/                     Vanilla HTML/CSS/JS (served by FastAPI)
│   ├── index.html
│   ├── app.js
│   └── style.css
├── documents/                    Drop your support documents here
├── data/                         Qdrant storage, SQLite DBs (auto-created)
├── docs/
│   ├── ARCHITECTURE.md           System design overview
│   ├── DESIGN_DECISIONS.md       Technology choices & trade-offs
│   └── AI_USAGE.md               All AI prompts & interaction traces
├── docker-compose.yml
└── .env.example
```

---

## API Endpoints

| Method | Path                        | Description                              |
|--------|-----------------------------|------------------------------------------|
| POST   | `/api/v1/chat/stream`       | Stream chat response (SSE)               |
| POST   | `/api/v1/documents/upload`  | Upload & ingest a document               |
| GET    | `/api/v1/health`            | Liveness probe                           |
| GET    | `/api/v1/health/ready`      | Readiness probe (checks all deps)        |
| GET    | `/api/v1/metrics`           | Performance metrics (p50/p95/p99)        |
| GET    | `/api/docs`                 | Interactive OpenAPI documentation        |

---

## Configuration

All configuration is via environment variables (see `.env.example`). No values are hard-coded.

| Variable                    | Default                     | Description                              |
|-----------------------------|-----------------------------|------------------------------------------|
| `OPENAI_API_KEY`            | (required)                  | OpenAI API key (LLM + embeddings)        |
| `OPENAI_PARSE_MODEL`        | `gpt-4o-mini`               | Model used for chat completions          |
| `EMBEDDING_MODEL`           | `text-embedding-3-large`    | OpenAI embedding model                   |
| `QDRANT_URL`                | `http://localhost:6333`     | Qdrant vector store URL                  |
| `REDIS_URL`                 | `redis://localhost:6379`    | Redis URL (sessions + metrics)           |
| `RETRIEVAL_TOP_K`           | `5`                         | Chunks retrieved per query               |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.35`                      | Minimum similarity score                 |
| `RATE_LIMIT_RPM`            | `30`                        | Requests per minute per IP               |
| `API_SECRET_KEY`            | (empty = disabled)          | Optional bearer token auth               |
| `USE_DOCLING`               | `false`                     | Route PDFs through Docling ML processor  |
| `HYBRID_CHUNK_MAX_TOKENS`   | `2048`                      | Max tokens per chunk                     |

---

## Document Processing

| Format | Primary Processor              | Tables | Images              |
|--------|-------------------------------|--------|---------------------|
| PDF    | pdfplumber + PyMuPDF          | ✓      | OCR via pytesseract |
| PDF (scanned) | Docling (auto-detected) | ✓    | ML OCR pipeline     |
| DOCX   | python-docx                   | ✓      | OCR via pytesseract |
| HTML   | BeautifulSoup4 + html2text    | ✓      | OCR (base64/local)  |

**PDF processing is tiered:**
1. Checks text yield — if < 100 chars/page across first 3 pages → classified as scanned
2. Scanned PDFs → routed to Docling with full OCR pipeline
3. `USE_DOCLING=true` → complex digital layouts routed to Docling
4. Default → pdfplumber (fast, high-fidelity for clean PDFs) + PyMuPDF for images

---

## Security

- Prompt injection detection — 15+ regex patterns, checked before any LLM call
- Hardened system prompt with 7 mandatory rules that cannot be overridden by user messages
- Input length cap (2000 chars) and control character sanitisation
- Per-IP rate limiting via Redis sliding window
- CORS allowlist
- Optional bearer token authentication (`API_SECRET_KEY`)
- All secrets via environment variables — never logged, never hard-coded

---

## Performance

Target: **< 5 seconds per response** under normal conditions.

Typical latency breakdown:
- Input validation: ~0 ms
- Retrieval (embed + Qdrant query): ~50–150 ms
- LLM first token (streaming): ~300–600 ms
- Full streamed response: ~1–4 s

**Performance features:**
- Response cache (Qdrant semantic dedup — identical questions skip LLM entirely)
- Chunk deduplication (SQLite — re-ingesting the same file doesn't duplicate vectors)
- Redis-backed metrics: p50/p95/p99 for requests, LLM, and retrieval — `GET /api/v1/metrics`
- Async pipeline throughout — supports multiple concurrent users
- Sliding-window rate limiter shared across all uvicorn workers via Redis
=======
# rag-dkv
RAG system for conversational chatbot for DKV mobility. Freelance project
