# Key Design Decisions & Trade-offs

## 1. LLM: Claude claude-sonnet-4-6 (Anthropic)

**Chosen because:**
- Superior multilingual quality for German + English without degradation
- Strong instruction-following — essential for guardrail compliance
- Native streaming API with low time-to-first-token (~300ms)
- `temperature=0.0` gives deterministic, factual answers appropriate for support

**Trade-offs:**
- API dependency (vs. running an open model locally)
- Cost per token (acceptable for PoC and production at support scale)
- Context window ~200K tokens — more than sufficient for RAG

**Alternatives considered:**
- GPT-4o: comparable quality but lower instruction-following consistency
- Llama-3.1-70B: free but requires GPU infrastructure; latency unpredictable

## 2. Embedding Model: intfloat/multilingual-e5-base

**Chosen because:**
- Designed for multilingual retrieval (German + English natively, 100 languages)
- Asymmetric retrieval with query/passage prefixes — measurably better recall
- 280 MB — runs on CPU without GPU; good balance of size vs quality
- Runs locally — no API cost or latency per embed call, no data sent externally

**Trade-offs:**
- Slightly lower quality than `multilingual-e5-large` or `BAAI/bge-m3`
- ~3s cold-start for model load (done once at application startup)
- 768-dimensional vectors (good compression vs quality balance)

**Upgrade path:** Change `EMBEDDING_MODEL` env var to `intfloat/multilingual-e5-large`
or `BAAI/bge-m3` for better accuracy with zero code changes.

## 3. Vector Database: ChromaDB (local, persistent)

**Chosen because:**
- Zero-infrastructure: no separate service to run, perfect for PoC
- HNSW approximate nearest-neighbour index — sub-linear query time
- Persistent local storage (survives restarts)
- Clean Python API; thread-safe reads

**Trade-offs:**
- Not distributed — won't horizontally scale beyond one machine as-is
- No built-in sparse retrieval (BM25 hybrid) — would need Qdrant or Weaviate

**Production upgrade:** Qdrant Cloud or Weaviate with hybrid search (dense + BM25)

## 4. Document Processing: Custom pipeline (pdfplumber + PyMuPDF + python-docx + BS4)

**Chosen over unstructured.io because:**
- `unstructured` has 30+ heavy dependencies (detectron2, tesseract) — 5+ GB install
- Full control over extraction logic — easier to debug and tune
- pdfplumber has the best table extraction accuracy of any pure-Python PDF library
- Each processor is independently testable

**Why NOT OCR (pytesseract):**
- Most PDFs encountered in customer support contain machine-readable text
- OCR adds significant latency (5-30s per page) and a tesseract system dependency
- Decision: add OCR as an opt-in flag when image-heavy scanned PDFs are known to exist

**Table handling decision:**
Tables are converted to Markdown grid format. This lets the LLM reason about
tabular data without a specialised table encoder, and Markdown tables embed
cleanly in prompts. Pricing tables, spec sheets, and comparison tables all
render correctly this way.

**Scaling alternative: unstructured.io**
The original argument against unstructured.io (5+ GB install, heavy deps) no
longer holds — the pipeline now includes docling, pytesseract, and tesseract
binaries anyway. unstructured.io is the right migration path if:
- Format coverage needs to expand (XLSX, email, markdown, PPTX)
- Maintenance burden of owning the processor layer becomes too high
- A single `partition(filename)` API is preferred over per-format code

What we keep over unstructured.io regardless:
- Docling `TableStructureOptions(mode="accurate")` — stronger for complex tables
- SHA256 OCR caching via S3/local disk — re-ingestion is free
- HybridChunker with token-based splitting and breadcrumb injection

Migration path: replace `get_processor()` in `factory.py` with a single
unstructured `partition()` call, map returned element types to `ParsedSection[]`,
keep HybridChunker and DedupStore unchanged.

## 5. Chunking Strategy: Recursive semantic splitter (custom)

**Strategy:**
1. Preserve document structure: section headings are carried as metadata
2. Respect natural boundaries: paragraphs → sentences → words (never in the middle of a word)
3. Tables are atomic chunks — splitting a Markdown table destroys its structure
4. Sliding-window overlap (default: 120 chars) prevents answer boundary misses

**Why NOT LangChain RecursiveCharacterTextSplitter:**
Avoids pulling the full langchain package for one utility function, and allows
us to handle tables as atomic units which LangChain's splitter doesn't support.

**Chunk size choice: 800 characters (~200 tokens)**
- Fits comfortably within embedding model's 512 token limit
- Small enough to retrieve precise answers, large enough for complete sentences
- Overlap of 120 chars (~30 tokens) prevents information loss at boundaries

## 6. Ingestion Pipeline Upgrade Analysis

### Chunking: SemanticChunker vs HybridChunker

Current chunker is char-based (800 chars). This is naive — a 800-char chunk might be 150 tokens or 400 tokens
depending on the language. The LLM sees tokens, not characters.

HybridChunker is token-based (2048 tokens) — the limit matches the model's actual context window. The breadcrumb
prepending (`Chapter 3 > Section 2\n\ntext...`) also means every chunk carries its structural context, so retrieval is
more accurate.

**Verdict: HybridChunker is meaningfully better for retrieval quality.**

---

### Image support

Current pipeline: zero support for JPG/PNG. If someone uploads a scanned document or screenshot, it silently fails or
produces garbage.

OCR + LLM correction + S3 caching is a complete solution for that gap.

**Verdict: purely additive, fills a real gap.**

---

### Deduplication

Currently if you re-ingest the same file, it deletes by source and re-inserts everything. No protection against the
same text appearing across multiple documents (e.g. boilerplate clauses repeated in 50 contracts).

SHA256 dedup at the chunk level means identical text is stored once.

**Verdict: useful if your documents have repeated content, irrelevant if they don't.**

---

## 7. FastAPI over Flask / Django

**Chosen because:**
- Native async support — critical for concurrent SSE streams without thread per connection
- Streaming responses (`StreamingResponse`) are first-class citizens
- Pydantic integration gives free input validation and schema generation
- Automatic OpenAPI docs (`/api/docs`) for easy testing

## 7. Vanilla JS Frontend (no framework)

**Chosen because:**
- No build step — serves directly as static files
- Zero JS framework dependencies to version-manage
- Chat UIs are inherently sequential; React/Vue add complexity without benefit
- `fetch()` with `ReadableStream` provides clean SSE consumption

**Streaming approach:** `fetch()` + `ReadableStream` rather than native `EventSource`
because `EventSource` only supports GET requests. `fetch()` lets us POST the full
request body while still reading the response incrementally.

## 9. Stateless Backend (conversation history on client)

**Chosen because:**
- Natural fit for horizontal scaling — any instance can handle any request
- Avoids Redis/session store dependency for the PoC
- History trimming (`MAX_HISTORY_TURNS`) controls context cost

**Trade-off:** History is lost on page refresh. In production, persist conversation
history server-side (PostgreSQL + session token or user auth).

## 10. Prompt Guardrails: Defence-in-Depth

Three independent layers:
1. **Pre-LLM regex**: 15+ patterns catch common injection/jailbreak attempts before
   any LLM call is made — free performance-wise
2. **System prompt hardening**: Claude is explicitly instructed to ignore
   override attempts; `[CONTEXT]` delimiters create clear separation
3. **Output validation (production TODO)**: scan response for leaked prompts

`temperature=0.0` also helps — deterministic sampling reduces hallucination
compared to higher temperature creative generation.

## 11. Metrics: In-process store (not Prometheus)

**Chosen because:**
- Zero external dependencies for PoC
- `/api/v1/metrics` endpoint provides latency percentiles immediately

**Production upgrade:** Replace `MetricsStore` with `prometheus_client` and
expose a `/metrics` scrape endpoint. No changes to call sites needed since
the `metrics` singleton is injected everywhere via module import.
