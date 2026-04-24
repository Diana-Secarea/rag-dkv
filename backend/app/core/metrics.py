"""
Redis-backed metrics store.

Replaces the previous in-process deque store. All data lives in Redis so
every uvicorn worker reads and writes the same counters and latency lists.

Redis keys
──────────
  m:req_lat   LIST  rolling window of request latencies (newest first, max 1000)
  m:llm_lat   LIST  rolling window of LLM latencies
  m:ret_lat   LIST  rolling window of retrieval latencies
  m:req_cnt   INT   total request counter (never resets)
  m:err_cnt   INT   total error counter (never resets)

The module-level singleton `metrics` is used by middleware and services.
Call `metrics.set_redis(client)` once during app startup to activate it.
Before Redis is connected all record_* calls are silent no-ops so the app
starts cleanly without waiting for Redis.
"""
from __future__ import annotations

import time

import structlog

logger = structlog.get_logger(__name__)

_MAX = 1000  # rolling window size


class MetricsStore:
    def __init__(self) -> None:
        self._redis = None
        self._start = time.monotonic()

    def set_redis(self, redis) -> None:
        self._redis = redis

    async def record_request(
        self, endpoint: str, latency_ms: float, status_code: int
    ) -> None:
        if not self._redis:
            return
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.lpush("m:req_lat", latency_ms)
            pipe.ltrim("m:req_lat", 0, _MAX - 1)
            pipe.incr("m:req_cnt")
            if status_code >= 400:
                pipe.incr("m:err_cnt")
            await pipe.execute()

    async def record_llm_latency(self, ms: float) -> None:
        if not self._redis:
            return
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.lpush("m:llm_lat", ms)
            pipe.ltrim("m:llm_lat", 0, _MAX - 1)
            await pipe.execute()

    async def record_retrieval_latency(self, ms: float) -> None:
        if not self._redis:
            return
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.lpush("m:ret_lat", ms)
            pipe.ltrim("m:ret_lat", 0, _MAX - 1)
            await pipe.execute()

    async def snapshot(self) -> dict:
        if not self._redis:
            return {"error": "metrics not available — Redis not connected"}
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.lrange("m:req_lat", 0, -1)
            pipe.lrange("m:llm_lat", 0, -1)
            pipe.lrange("m:ret_lat", 0, -1)
            pipe.get("m:req_cnt")
            pipe.get("m:err_cnt")
            results = await pipe.execute()

        req_lat  = [float(v) for v in results[0]]
        llm_lat  = [float(v) for v in results[1]]
        ret_lat  = [float(v) for v in results[2]]
        req_cnt  = int(results[3] or 0)
        err_cnt  = int(results[4] or 0)

        return {
            "uptime_seconds":      round(time.monotonic() - self._start, 1),
            "request_count":       req_cnt,
            "error_count":         err_cnt,
            "latency_ms":          _percentiles(req_lat),
            "llm_latency_ms":      _percentiles(llm_lat),
            "retrieval_latency_ms": _percentiles(ret_lat),
        }


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"p50": None, "p95": None, "p99": None, "avg": None}
    s = sorted(values)
    n = len(s)
    return {
        "p50": round(s[int(n * 0.50)], 1),
        "p95": round(s[int(n * 0.95)], 1),
        "p99": round(s[min(int(n * 0.99), n - 1)], 1),
        "avg": round(sum(s) / n, 1),
    }


# Module-level singleton — imported by middleware and services.
# Activated by calling metrics.set_redis(client) in the app lifespan.
metrics = MetricsStore()
