"""
FastAPI application factory.

Startup sequence
────────────────
1. Validate configuration (pydantic-settings fails fast on missing vars)
2. Configure structured logging
3. Load embedding model weights (blocks until ready)
4. Connect to / initialise Qdrant collection
5. Wire service graph and attach to app.state
6. Mount API routes and middleware
7. Serve static frontend files

All blocking initialisation happens inside the asynccontextmanager lifespan
handler so the event loop is available for run_in_executor calls.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from redis.asyncio import Redis

from app.api.middleware import AuthMiddleware, RateLimitMiddleware, RequestContextMiddleware
from app.api.routes import auth as auth_router
from app.api.routes import chat as chat_router
from app.api.routes import health as health_router
from app.core.auth import UserStore
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.metrics import metrics
from app.infrastructure.embeddings.openai_embedding import OpenAIEmbedding
from app.infrastructure.llm.openai_client import OpenAIClient
from app.infrastructure.session_store import SessionStore
from app.infrastructure.vector_store.qdrant import QdrantVectorStore
from app.infrastructure.vector_store.dedup_store import DedupStore
from app.infrastructure.vector_store.response_cache import ResponseCache
from app.services.chat_service import ChatService
from app.services.kg_pipeline.ingestion_service import IngestionService
from app.services.rag_service import RAGService
from app.services.retrieval_service import RetrievalService

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle: startup → yield → shutdown.

    Heavy resources (model weights, DB connections) are initialised once
    here and shared across all requests via app.state.
    """
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_format)

    logger.info("startup_begin", model=settings.llm_model, embedding=settings.embedding_model)

    # ── User store ─────────────────────────────────────────────────────────────
    user_store = UserStore(db_path=settings.data_dir / "users.db")
    user_store.initialize()
    app.state.user_store = user_store

    # ── Redis ──────────────────────────────────────────────────────────────────
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    await redis.ping()
    logger.info("redis_connected", url=settings.redis_url)

    metrics.set_redis(redis)
    app.state.redis = redis

    # ── Infrastructure ─────────────────────────────────────────────────────────
    embedding = OpenAIEmbedding(settings)
    await embedding.initialize()

    qdrant = QdrantVectorStore(settings)
    vector_store = DedupStore(qdrant, db_path=settings.data_dir / "dedup.db")
    await vector_store.initialize()

    response_cache = ResponseCache(
        client=qdrant._client,  # share the already-connected client
        collection=settings.qdrant_cache_collection,
        dim=settings.embedding_dim,
    )
    await response_cache.initialize()

    llm_client = OpenAIClient(settings)

    # ── Services ──────────────────────────────────────────────────────────────
    retrieval = RetrievalService(vector_store, embedding, settings)
    ingestion = IngestionService(vector_store, embedding, settings)
    rag = RAGService(llm_client, retrieval, embedding, response_cache, settings)
    session_store = SessionStore(redis, ttl_seconds=settings.session_ttl_seconds)
    chat = ChatService(rag, session_store, settings)

    # ── Attach to app state (shared across requests) ───────────────────────────
    app.state.embedding = embedding
    app.state.vector_store = vector_store
    app.state.llm_client = llm_client
    app.state.retrieval_service = retrieval
    app.state.ingestion_service = ingestion
    app.state.chat_service = chat

    logger.info("startup_complete")
    yield  # ← application runs here

    logger.info("shutdown")
    await redis.aclose()


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Customer Support AI",
        description="RAG-based customer support chatbot with multilingual support.",
        version="0.1.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )

    # ── Custom middleware (applied in reverse order) ──────────────────────────
    app.add_middleware(AuthMiddleware)
    app.add_middleware(RateLimitMiddleware, requests_per_minute=settings.rate_limit_rpm)
    app.add_middleware(RequestContextMiddleware)

    # ── API routes ────────────────────────────────────────────────────────────
    app.include_router(health_router.router)
    app.include_router(auth_router.router)
    app.include_router(chat_router.router)

    # ── Static frontend ───────────────────────────────────────────────────────
    import os
    frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
    if os.path.isdir(frontend_dir):
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers,
        log_config=None,   # we manage logging via structlog
        access_log=False,  # access logging done in RequestContextMiddleware
    )
