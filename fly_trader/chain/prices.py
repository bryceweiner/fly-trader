"""USD prices for the console: SOL from Jupiter Price v3, ETH from a KyberSwap quote of 1 ETH into USDG on Robinhood Chain.
Cached 60 s; a failed fetch keeps the last good value (and its timestamp, so the page can show its age)."""
from __future__ import annotations

import logging
import math
import threading
import time

import httpx

from .. import config

log = logging.getLogger(__name__)
TTL_S = 60.0
USDG_DECIMALS = 6
_cache: dict[str, tuple[float, float]] = {}
_lock = threading.Lock()


def _cached(key: str, fetch) -> tuple[float, float]:
    with _lock:
        hit = _cache.get(key)
    if hit and time.time() - hit[1] < TTL_S:
        return hit
    try:
        val = float(fetch())
        if math.isfinite(val) and val > 0:
            hit = (val, time.time())
            with _lock:
                _cache[key] = hit
    except Exception as e:
        log.info("price %s unavailable: %s", key, type(e).__name__)
    return hit or (0.0, 0.0)


def _sol_usd() -> float:
    headers = {"x-api-key": config.JUPITER_API_KEY} if config.JUPITER_API_KEY else {}
    base = "https://api.jup.ag/price/v3" if config.JUPITER_API_KEY else "https://lite-api.jup.ag/price/v3"
    r = httpx.get(base, params={"ids": config.WSOL_MINT}, headers=headers, timeout=10)
    r.raise_for_status()
    return float(r.json()[config.WSOL_MINT]["usdPrice"])


def _eth_usd() -> float:
    from ..rh import kyber as K
    with httpx.Client(timeout=10, headers={"x-client-id": config.KYBER_CLIENT_ID}) as http:
        out = K.Kyber(client=http).get_route(K.NATIVE, config.RH_USDG, 10 ** 18)["routeSummary"]["amountOut"]
    return int(out) / 10 ** USDG_DECIMALS


def sol_usd() -> tuple[float, float]:
    return _cached("sol", _sol_usd)


def eth_usd() -> tuple[float, float]:
    return _cached("eth", _eth_usd)
