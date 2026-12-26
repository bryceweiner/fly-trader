"""Jupiter Tokens API v2 client (https://api.jup.ag/tokens/v2).

Endpoint (verified 2026-09-12 with the paid key): /search?query=<csv of up to 100 mints>. Tokens carry organicScore,
holderCount, liquidity, mcap, stats5m/1h/6h/24h and audit: mintAuthorityDisabled,
freezeAuthorityDisabled, topHoldersPercentage, devBalancePercentage, devMints, devMigrations (isSus is
absent unless flagged). Rate limit headers: x-ratelimit-remaining/current/reset.
"""
from __future__ import annotations

import email.utils
import logging
import threading
import time

import httpx

from .. import config
from ..db.apilog import record_api_call
from ..logging_setup import scrub

log = logging.getLogger(__name__)


def retry_after_s(headers, attempt: int, *, base_s: float = 2.0, max_wait_s: float = 60.0) -> float:
    """Parse ``Retry-After`` / ``x-ratelimit-reset`` headers on HTTP 429, falling back to exponential backoff."""
    hdrs = headers or {}
    ra = hdrs.get("retry-after") or hdrs.get("Retry-After")
    if ra is not None:
        s = str(ra).strip()
        try:
            wait = float(s)
            if wait > 0:
                return min(max_wait_s, max(0.5, wait))
        except ValueError:
            try:
                dt = email.utils.parsedate_to_datetime(s)
                wait = dt.timestamp() - time.time()
                if wait > 0:
                    return min(max_wait_s, max(0.5, wait))
            except (TypeError, ValueError, OverflowError):
                pass
    reset = hdrs.get("x-ratelimit-reset") or hdrs.get("X-RateLimit-Reset")
    if reset is not None:
        try:
            val = float(str(reset).strip())
            wait = (val - time.time()) if val > 1_000_000_000 else val
            if wait > 0:
                return min(max_wait_s, max(0.5, wait))
        except ValueError:
            pass
    return min(max_wait_s, base_s * (2 ** attempt))


class TokenBucket:
    def __init__(self, rate_per_s: float, burst: int | None = None):
        self.rate = rate_per_s
        self.capacity = burst or max(1, int(rate_per_s))
        self.tokens = float(self.capacity)
        self.ts = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.ts) * self.rate)
                self.ts = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                wait = (1 - self.tokens) / self.rate
            time.sleep(wait)


class JupiterTokens:
    def __init__(self, api_key: str | None = None, rps: float | None = None, *, burst: int | None = 1):
        self.api_key = api_key or config.JUPITER_API_KEY
        if not self.api_key:
            raise RuntimeError("JUPITER_API_KEY is not set")
        self.base = config.JUPITER_TOKENS_BASE
        self.bucket = TokenBucket(rps or config.JUPITER_TOKENS_RPS, burst=burst)
        self.client = httpx.Client(timeout=30, headers={"x-api-key": self.api_key})

    def _get(self, path: str, params: dict | None = None, *, retries: int = 4) -> list[dict]:
        t0 = time.monotonic()
        status = None
        err = None
        r = None
        try:
            for attempt in range(retries + 1):
                self.bucket.acquire()
                r = self.client.get(self.base + path, params=params)
                status = r.status_code
                if r.status_code == 429 and attempt < retries:
                    time.sleep(retry_after_s(r.headers, attempt))
                    continue
                r.raise_for_status()
                data = r.json()
                return data if isinstance(data, list) else []
            assert r is not None
            raise httpx.HTTPStatusError("HTTP 429 rate limited", request=r.request, response=r)
        except Exception as e:
            err = f"{type(e).__name__}: {scrub(str(e))}"
            raise
        finally:
            record_api_call("jupiter", f"tokens{path}", "GET", status, int((time.monotonic() - t0) * 1000),
                            err is None, err, request={"params": params} if params else None)

    def search(self, query: str) -> list[dict]:
        return self._get("/search", {"query": query})

    def search_many(self, mints: list[str]) -> list[dict]:
        out: list[dict] = []
        for i in range(0, len(mints), 100):
            out.extend(self.search(",".join(mints[i:i + 100])))
        return out
