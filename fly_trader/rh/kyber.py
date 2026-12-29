"""KyberSwap aggregator on Robinhood Chain: delegates all build/calldata verification to ``evm/kyber.py`` (single
canonical verifier, zero drift across chains).
"""
from __future__ import annotations

import time
from collections.abc import Iterable

import httpx

from .. import config
from ..db.apilog import record_api_call
from ..evm import kyber as _K
from ..evm.kyber import (
    BUILD_DRIFT_BPS,
    DEADLINE_S,
    MAX_SLIPPAGE_BPS,
    MIN_SLIPPAGE_BPS,
    NATIVE,
    SWAP_SIG,
    SWAP_SIMPLE_SIG,
    ZERO,
    KyberError,
    _DESC,
    _big,
    _same,
    clamp_slippage,
    decode_desc,
    decode_swap_call,
    min_received,
    verify_calldata,
)

__all__ = [
    "ZERO",
    "NATIVE",
    "MIN_SLIPPAGE_BPS",
    "MAX_SLIPPAGE_BPS",
    "BUILD_DRIFT_BPS",
    "DEADLINE_S",
    "_DESC",
    "SWAP_SIG",
    "SWAP_SIMPLE_SIG",
    "KyberError",
    "Kyber",
    "_same",
    "_big",
    "clamp_slippage",
    "min_received",
    "_allowed_router",
    "decode_desc",
    "decode_swap_call",
    "verify_calldata",
    "check_build",
]


def _allowed_router(addr: str | None, expected: str | None = None) -> str:
    return _K._allowed_router(addr, expected or config.KYBER_ROUTER)


def check_build(
    built: dict,
    route: dict,
    account: str,
    slippage_bps: float,
    *,
    min_out_floor: int | None = None,
    expected_router: str | None = None,
    allowed_routers: Iterable[str] | None = None,
    allowed_call_targets: Iterable[str] | None = None,
) -> None:
    _K.check_build(
        built,
        route,
        account,
        slippage_bps,
        min_out_floor=min_out_floor,
        expected_router=config.KYBER_ROUTER if (expected_router is None and allowed_routers is None) else expected_router,
        allowed_routers=allowed_routers,
        allowed_call_targets=allowed_call_targets,
        native_label="ETH",
    )


class Kyber:
    def __init__(self, base: str | None = None, client: httpx.Client | None = None):
        self.base = (base or config.KYBER_API).rstrip("/")
        self.http = client or httpx.Client(timeout=15.0, headers={"x-client-id": config.KYBER_CLIENT_ID})

    def _req(self, method: str, path: str, **kw) -> dict:
        t0 = time.monotonic(); status, ok, err = None, False, None
        try:
            r = self.http.request(method, f"{self.base}{path}", **kw)
            status = r.status_code
            body = r.json() if r.content else None
            if r.status_code != 200 or not body or body.get("code") != 0 or not body.get("data"):
                err = (body or {}).get("message") or f"HTTP {r.status_code}"
                raise KyberError(f"KyberSwap: {err}")
            ok = True
            return body["data"]
        except httpx.HTTPError as e:
            err = type(e).__name__
            raise KyberError("KyberSwap could not be reached") from None
        finally:
            record_api_call("kyber", path.split("?")[0], method, status, int((time.monotonic() - t0) * 1000), ok, err)

    def get_route(self, token_in: str, token_out: str, amount_in: int, included_sources: str | None = None) -> dict:
        """{routeSummary, routerAddress} for exactly this swap, or KyberError (incl. 'no route')."""
        if isinstance(amount_in, bool) or not isinstance(amount_in, int) or amount_in <= 0:
            raise KyberError("refusing the quote: amount_in must be a positive integer")
        params = {"tokenIn": token_in, "tokenOut": token_out, "amountIn": str(amount_in), "gasInclude": "true"}
        if included_sources:
            params["includedSources"] = included_sources
        d = self._req("GET", "/routes", params=params)
        router = _allowed_router(d.get("routerAddress"))
        rs = d.get("routeSummary") or {}
        q_out = _big(rs.get("amountOut"))
        if not _same(rs.get("tokenIn"), token_in) or not _same(rs.get("tokenOut"), token_out) or _big(rs.get("amountIn")) != amount_in \
                or q_out is None or q_out <= 0:
            raise KyberError("refusing the quote: KyberSwap answered for a different swap than the one asked for")
        return {"routeSummary": rs, "routerAddress": router}

    def build_route(
        self,
        route: dict,
        account: str,
        slippage_bps: float,
        now_s: int | None = None,
        *,
        min_out_floor: int | None = None,
    ) -> dict:
        now_s = int(time.time()) if now_s is None else now_s
        d = self._req("POST", "/route/build", json={
            "routeSummary": route["routeSummary"], "sender": account, "recipient": account,
            "slippageTolerance": clamp_slippage(slippage_bps), "deadline": now_s + DEADLINE_S,
            "source": config.KYBER_CLIENT_ID,
        })
        built = {**d, "routerAddress": _allowed_router(d.get("routerAddress"))}
        check_build(built, route, account, slippage_bps, min_out_floor=min_out_floor)
        return built
