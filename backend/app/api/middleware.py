"""
FastAPI middleware stack.

RequestContextMiddleware
  Assigns a UUID request_id to every request and injects it into the
  structlog context var so every log line for that request is tagged.
  Also records total request latency in the metrics store.

RateLimitMiddleware
  Sliding-window rate limiter keyed on client IP, backed by Redis sorted
  sets. Works correctly across all uvicorn workers.

  Key: rl:{ip}  — sorted set, member="{timestamp:.6f}", score=timestamp
  On each request: remove entries older than 60 s, add current timestamp,
  count remaining entries.

AuthMiddleware
  Optional bearer-token authentication (enabled when API_SECRET_KEY is set).
  CORS is handled by FastAPI's built-in CORSMiddleware (added in main.py).
"""
from __future__ import annotations

import time
import uuid

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.logging import get_logger, request_id_ctx
from app.core.metrics import metrics

logger = get_logger(__name__)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Tag every request with a UUID and record latency."""

    async def dispatch(self, request: Request, call_next) -> Response:
        req_id = str(uuid.uuid4())
        token = request_id_ctx.set(req_id)
        request.state.request_id = req_id
        request.state.start_time = time.monotonic()

        response = await call_next(request)

        elapsed_ms = round((time.monotonic() - request.state.start_time) * 1000)
        await metrics.record_request(request.url.path, elapsed_ms, response.status_code)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Response-Time-Ms"] = str(elapsed_ms)

        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            latency_ms=elapsed_ms,
        )

        request_id_ctx.reset(token)
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Per-IP sliding-window rate limiter backed by Redis.

    Falls back to allowing requests if Redis is not yet available (during
    startup) so the health endpoint is always reachable.
    """

    def __init__(self, app, requests_per_minute: int = 30) -> None:
        super().__init__(app)
        self._rpm = requests_per_minute
        self._window = 60.0

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        if path in ("/api/v1/health", "/") or path.startswith("/static"):
            return await call_next(request)

        redis = getattr(request.app.state, "redis", None)
        if redis is None:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        key = f"rl:{client_ip}"
        window_start = now - self._window
        member = f"{now:.6f}"

        async with redis.pipeline(transaction=True) as pipe:
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zadd(key, {member: now})
            pipe.zcard(key)
            pipe.expire(key, int(self._window) + 1)
            results = await pipe.execute()

        count = results[2]
        if count > self._rpm:
            oldest = await redis.zrange(key, 0, 0, withscores=True)
            retry_after = int(self._window - (now - oldest[0][1])) if oldest else 60
            logger.warning("rate_limit_exceeded", ip=client_ip)
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please slow down.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)


class AuthMiddleware(BaseHTTPMiddleware):
    """
    JWT authentication gate.

    Public paths (auth endpoints, health, static files) pass through freely.
    All other /api/* paths require a valid Bearer JWT.
    On success, sets request.state.user_id from the token's 'sub' claim.
    """

    _PUBLIC = {
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/api/v1/health",
    }

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path

        # Always allow public endpoints and static frontend files
        if path in self._PUBLIC or not path.startswith("/api"):
            return await call_next(request)

        from app.core.auth import decode_token

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(status_code=401, content={"detail": "Authentication required"})

        token = auth_header.removeprefix("Bearer ").strip()
        user_id = decode_token(token)
        if not user_id:
            logger.warning("auth_failed_invalid_token", path=path)
            return JSONResponse(status_code=401, content={"detail": "Invalid or expired token"})

        request.state.user_id = user_id
        return await call_next(request)
