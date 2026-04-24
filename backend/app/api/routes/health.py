"""
Health and observability endpoints.

GET /api/v1/health        — liveness probe (fast, no dependencies checked)
GET /api/v1/health/ready  — readiness probe (checks vector store + embedding)
GET /api/v1/metrics       — aggregated performance metrics
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.metrics import metrics

router = APIRouter(prefix="/api/v1", tags=["health"])

_START_TIME = time.monotonic()


@router.get("/health")
async def liveness() -> dict:
    """Kubernetes-style liveness probe — just confirms the process is alive."""
    return {"status": "ok", "uptime_seconds": round(time.monotonic() - _START_TIME, 1)}


@router.get("/health/ready")
async def readiness(request: Request) -> JSONResponse:
    """
    Readiness probe — confirms all dependencies are available.

    Returns 200 if ready, 503 if any dependency is degraded.
    """
    checks: dict[str, dict] = {}
    overall = "ok"

    # ── Vector store check ────────────────────────────────────────────────────
    try:
        store = request.app.state.vector_store
        count = await store.count()
        checks["vector_store"] = {
            "status": "ok",
            "document_chunks": count,
            "collection": getattr(store, "_collection_name", None) or getattr(getattr(store, "_inner", None), "_collection_name", "unknown"),
        }
    except Exception as exc:
        checks["vector_store"] = {"status": "error", "detail": str(exc)}
        overall = "degraded"

    # ── Embedding model check ─────────────────────────────────────────────────
    try:
        embedding = request.app.state.embedding
        checks["embedding"] = {
            "status": "ok",
            "model": embedding.model_name,
            "dimension": embedding.dimension,
        }
    except Exception as exc:
        checks["embedding"] = {"status": "error", "detail": str(exc)}
        overall = "degraded"

    # ── LLM check (config only, no API call) ──────────────────────────────────
    try:
        llm = request.app.state.llm_client
        checks["llm"] = {"status": "ok", "model": llm.model_name}
    except Exception as exc:
        checks["llm"] = {"status": "error", "detail": str(exc)}
        overall = "degraded"

    status_code = 200 if overall == "ok" else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": overall,
            "checks": checks,
            "uptime_seconds": round(time.monotonic() - _START_TIME, 1),
        },
    )


@router.get("/metrics")
async def get_metrics() -> dict:
    """Aggregated request performance metrics."""
    return await metrics.snapshot()
