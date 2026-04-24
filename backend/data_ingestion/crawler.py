"""
Async HTTP crawler for legal document pages.

Uses httpx.AsyncClient with configurable timeout, concurrency semaphore,
and exponential-backoff retry logic.
"""
from __future__ import annotations

import asyncio
import re

import httpx
import structlog

from app.core.config import Settings
from app.domain.exceptions import CrawlError
from data_ingestion.models import CrawledPage

logger = structlog.get_logger(__name__)

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; LegalIngestionBot/1.0; +https://github.com/dkv)"
    ),
    "Accept-Language": "de,en;q=0.9",
}


class LegalCrawler:
    """Fetches raw HTML from legal document URLs with retry and concurrency control."""

    def __init__(self, settings: Settings) -> None:
        self._timeout = settings.legal_crawl_timeout_s
        self._max_retries = settings.legal_crawl_max_retries
        self._semaphore = asyncio.Semaphore(settings.legal_crawl_concurrency)

    async def fetch(self, url: str) -> CrawledPage:
        """Fetch a single URL, retrying with exponential back-off on failure."""
        last_exc: Exception | None = None

        async with httpx.AsyncClient(
            timeout=self._timeout,
            headers=_DEFAULT_HEADERS,
            follow_redirects=True,
        ) as client:
            for attempt in range(1, self._max_retries + 1):
                try:
                    async with self._semaphore:
                        logger.debug("crawl_attempt", url=url, attempt=attempt)
                        resp = await client.get(url)
                        resp.raise_for_status()

                    raw_html = resp.text
                    title_match = _TITLE_RE.search(raw_html)
                    title = title_match.group(1).strip() if title_match else url

                    logger.info(
                        "crawl_success",
                        url=url,
                        status_code=resp.status_code,
                        title=title,
                        bytes=len(resp.content),
                    )
                    return CrawledPage(
                        url=url,
                        raw_html=raw_html,
                        title=title,
                        status_code=resp.status_code,
                    )

                except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                    last_exc = exc
                    wait = 2 ** (attempt - 1)
                    logger.warning(
                        "crawl_failed_attempt",
                        url=url,
                        attempt=attempt,
                        max_retries=self._max_retries,
                        error=str(exc),
                        retry_in_s=wait,
                    )
                    if attempt < self._max_retries:
                        await asyncio.sleep(wait)

        raise CrawlError(
            f"Failed to fetch {url!r} after {self._max_retries} attempts: {last_exc}"
        )

    async def fetch_many(self, urls: list[str]) -> list[CrawledPage | Exception]:
        """Fetch multiple URLs concurrently, returning results or exceptions per URL."""
        tasks = [asyncio.create_task(self._fetch_safe(url)) for url in urls]
        results = await asyncio.gather(*tasks)
        return list(results)

    async def _fetch_safe(self, url: str) -> CrawledPage | Exception:
        try:
            return await self.fetch(url)
        except Exception as exc:  # noqa: BLE001
            logger.error("crawl_error", url=url, error=str(exc))
            return exc
