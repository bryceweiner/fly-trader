"""Parameterized KyberSwap aggregator client for any EVM chain spec (RH, Elysium, ...).

Canonical KyberSwap verification shared across all EVM chains (``evm/kyber.py`` and ``rh/kyber.py``):
- allowlisted MetaAggregationRouterV2 (``routerAddress`` in quote and build);
- exact byte-for-byte canonical ABI decoding via ``abi.decode_call_exact``;
- valid non-zero ``callTarget`` / ``approveTarget`` (and allowlist check when provided);
- ``desc.flags == 0`` (rejects ``_PARTIAL_FILL=0x01``, ``_REQUIRES_EXTRA_ETH=0x02``, ``_SHOULD_CLAIM=0x04``);
- ``len(srcReceivers) == len(srcAmounts)`` and ``sum(srcAmounts) == amount`` (when non-empty);
- exact tokens & amount, ``dstReceiver == account``, zero aggregator fee, empty permit;
- ``minReturnAmount >= max(min_received(built_out, slippage_bps), min_out_floor)``;
- matching native value.
"""
from __future__ import annotations

import time
from collections.abc import Iterable

import httpx

from .. import config
from ..chain.evm import is_address
from ..db.apilog import record_api_call
from . import abi
from .spec import EvmChainSpec

ZERO = "0x" + "00" * 20
NATIVE = "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
MIN_SLIPPAGE_BPS, MAX_SLIPPAGE_BPS = 20, 1000
BUILD_DRIFT_BPS = 50
DEADLINE_S = 180
_DESC = "(address,address,address[],uint256[],address[],uint256[],address,uint256,uint256,uint256,bytes)"
SWAP_SIG = f"swap((address,address,bytes,{_DESC},bytes))"
SWAP_SIMPLE_SIG = f"swapSimpleMode(address,{_DESC},bytes,bytes)"
_DESC_KEYS = (
    "srcToken", "dstToken", "srcReceivers", "srcAmounts",
    "feeReceivers", "feeAmounts", "dstReceiver", "amount",
    "minReturnAmount", "flags", "permit",
)


class KyberError(RuntimeError):
    pass


def _same(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and a.lower() == b.lower()


def _is_nonzero_addr(addr: str | None) -> bool:
    return isinstance(addr, str) and is_address(addr) and addr.lower() != ZERO


def _big(v) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, str):
        return int(v) if v.isascii() and v.isdigit() else None
    return v if isinstance(v, int) and v >= 0 else None


def clamp_slippage(bps: float) -> int:
    try:
        return int(min(MAX_SLIPPAGE_BPS, max(MIN_SLIPPAGE_BPS, round(float(bps)))))
    except (TypeError, ValueError):
        return MIN_SLIPPAGE_BPS


def min_received(amount_out: int, slippage_bps: float) -> int:
    return amount_out * (10_000 - clamp_slippage(slippage_bps)) // 10_000


def _allowed_router(addr: str | None, expected: str) -> str:
    if not _is_nonzero_addr(expected) or not _same(addr, expected):
        raise KyberError(f"refusing: KyberSwap returned router {addr or '(none)'}, not the allowlisted {expected}")
    return addr.lower()


def decode_swap_call(data: str | bytes) -> dict:
    """Strictly decode a KyberSwap ``swap`` or ``swapSimpleMode`` call with canonical round-trip verification."""
    if isinstance(data, (bytes, bytearray)):
        cd = bytes(data)
    elif isinstance(data, str) and data.startswith("0x"):
        try:
            cd = bytes.fromhex(data[2:])
        except ValueError:
            raise KyberError("refusing the swap: calldata is not valid hex") from None
    else:
        raise KyberError("refusing the swap: calldata must be 0x-prefixed hex")
    if len(cd) < 4:
        raise KyberError("refusing the swap: calldata too short")
    if cd[:4] == abi.selector(SWAP_SIG):
        exec_params = abi.decode_call_exact(SWAP_SIG, cd)[0]
        call_target, approve_target, desc = exec_params[0], exec_params[1], exec_params[3]
        mode = "swap"
    elif cd[:4] == abi.selector(SWAP_SIMPLE_SIG):
        args = abi.decode_call_exact(SWAP_SIMPLE_SIG, cd)
        call_target, approve_target, desc = args[0], None, args[1]
        mode = "swapSimpleMode"
    else:
        raise KyberError("refusing the swap: calldata is neither swap nor swapSimpleMode")
    return {
        "mode": mode,
        "callTarget": call_target,
        "approveTarget": approve_target,
        "desc": dict(zip(_DESC_KEYS, desc)),
    }


def decode_desc(data: str | bytes) -> dict:
    """The SwapDescriptionV2 of a built call, as a dict."""
    return decode_swap_call(data)["desc"]


def _check_targets(
    call_target: str | None,
    approve_target: str | None,
    *,
    built: dict | None,
    allowed_call_targets: Iterable[str] | None,
    refuse,
) -> None:
    if not _is_nonzero_addr(call_target) or _same(call_target, NATIVE):
        refuse("a transaction with an invalid callTarget")
    if allowed_call_targets is not None:
        allow_ct = {a.lower() for a in allowed_call_targets if _is_nonzero_addr(a)}
        if call_target.lower() not in allow_ct:
            refuse(f"a transaction with non-allowlisted callTarget {call_target}")
    if built is not None and "callTarget" in built and built["callTarget"] is not None:
        b_ct = built["callTarget"]
        if not _is_nonzero_addr(b_ct) or _same(b_ct, NATIVE) or not _same(b_ct, call_target):
            refuse("a transaction whose build callTarget does not match calldata")
    if approve_target is not None:
        if not _is_nonzero_addr(approve_target) or _same(approve_target, NATIVE):
            refuse("a transaction with an invalid approveTarget")
    if built is not None and "approveTarget" in built and built["approveTarget"] is not None:
        b_at = built["approveTarget"]
        if not _is_nonzero_addr(b_at) or _same(b_at, NATIVE):
            refuse("a transaction with an invalid build approveTarget")
        if approve_target is not None and not _same(b_at, approve_target):
            refuse("a transaction whose build approveTarget does not match calldata")


def verify_calldata(
    data: str | bytes,
    *,
    account: str,
    token_in: str,
    token_out: str,
    amount_in: int,
    min_out_floor: int | None = None,
    tx_value: int | None = None,
    allowed_call_targets: Iterable[str] | None = None,
    native_label: str = "native",
) -> dict:
    """Verify raw KyberSwap calldata against expected swap parameters and an optional independent output floor."""
    def refuse(why: str):
        raise KyberError(f"refusing the swap: KyberSwap built {why}")

    if not _is_nonzero_addr(account) or _same(account, NATIVE):
        refuse("a transaction for an invalid recipient account")
    if isinstance(amount_in, bool) or not isinstance(amount_in, int) or amount_in <= 0:
        refuse("a transaction without a readable positive amount")
    try:
        parsed = decode_swap_call(data)
    except KyberError:
        raise
    except Exception:
        refuse("calldata the bot cannot verify")
    desc = parsed["desc"]
    _check_targets(
        parsed["callTarget"],
        parsed["approveTarget"],
        built=None,
        allowed_call_targets=allowed_call_targets,
        refuse=refuse,
    )
    if not _same(desc["dstReceiver"], account):
        refuse("a transaction that pays another address")
    if not _same(desc["srcToken"], token_in) or not _same(desc["dstToken"], token_out):
        refuse("a transaction for other tokens")
    if desc["amount"] != amount_in:
        refuse("a transaction for a different amount")
    if desc["flags"] != 0:
        refuse(f"a transaction with non-zero flags (0x{desc['flags']:x})")
    src_receivers = desc["srcReceivers"]
    src_amounts = desc["srcAmounts"]
    if len(src_receivers) != len(src_amounts):
        refuse("a transaction with mismatched srcReceivers and srcAmounts lengths")
    if any((not _is_nonzero_addr(r) or _same(r, NATIVE)) for r in src_receivers):
        refuse("a transaction with an invalid srcReceiver address")
    if any(a <= 0 for a in src_amounts):
        refuse("a transaction with a non-positive srcAmount")
    if src_amounts and sum(src_amounts) != amount_in:
        refuse("a transaction whose srcAmounts do not sum to amountIn")
    if desc["permit"]:
        refuse("a transaction carrying a permit payload")
    if desc["feeReceivers"] or any(desc["feeAmounts"]):
        refuse("a transaction that pays a fee")
    if desc["minReturnAmount"] <= 0:
        refuse("a transaction without a positive slippage limit")
    if min_out_floor is not None:
        if isinstance(min_out_floor, bool) or not isinstance(min_out_floor, int) or min_out_floor <= 0:
            refuse("a transaction with an invalid independent output floor")
        if desc["minReturnAmount"] < min_out_floor:
            refuse(
                f"a transaction whose minReturnAmount ({desc['minReturnAmount']}) is below "
                f"the independent output floor ({min_out_floor})"
            )
    if tx_value is not None:
        expected_val = amount_in if _same(token_in, NATIVE) else 0
        if isinstance(tx_value, bool) or not isinstance(tx_value, int) or tx_value != expected_val:
            refuse(f"a transaction whose {native_label} value does not match the swap")
    return parsed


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
    native_label: str = "native",
) -> None:
    """Canonical verification of a KyberSwap ``/route/build`` payload against its quote and independent floor."""
    rs = route["routeSummary"]

    def refuse(why: str):
        raise KyberError(f"refusing the swap: KyberSwap built {why}")

    if not _is_nonzero_addr(account) or _same(account, NATIVE):
        refuse("a transaction for an invalid recipient account")

    has_b_router = "routerAddress" in built
    b_router = built.get("routerAddress")
    r_router = route.get("routerAddress")
    if expected_router is not None:
        if has_b_router:
            _allowed_router(b_router, expected_router)
        else:
            _allowed_router(r_router, expected_router)
        if r_router is not None:
            _allowed_router(r_router, expected_router)
    if allowed_routers is not None:
        allow_r = {a.lower() for a in allowed_routers if _is_nonzero_addr(a)}
        chk_r = b_router if has_b_router else r_router
        if not chk_r or chk_r.lower() not in allow_r:
            raise KyberError(f"refusing: KyberSwap returned router {chk_r or '(none)'}, not in allowlist")
        if r_router is not None and r_router.lower() not in allow_r:
            raise KyberError(f"refusing: KyberSwap route router {r_router}, not in allowlist")
    if has_b_router and not _is_nonzero_addr(b_router):
        refuse("a transaction with an invalid routerAddress")
    if b_router is not None and r_router is not None and not _same(b_router, r_router):
        refuse("a transaction whose routerAddress differs from the quoted router")

    amount_in, quoted_out, built_out = _big(rs.get("amountIn")), _big(rs.get("amountOut")), _big(built.get("amountOut"))
    if amount_in is None or quoted_out is None or built_out is None or amount_in <= 0 or quoted_out <= 0 or built_out <= 0:
        refuse("a transaction without readable positive amounts")
    if _big(built.get("amountIn")) != amount_in:
        refuse("a transaction for a different amount")
    if built_out * 10_000 < quoted_out * (10_000 - BUILD_DRIFT_BPS):
        refuse("a transaction that delivers much less than quoted")

    try:
        parsed = decode_swap_call(built.get("data"))
    except KyberError:
        raise
    except Exception:
        refuse("calldata the bot cannot verify")
    desc = parsed["desc"]
    _check_targets(
        parsed["callTarget"],
        parsed["approveTarget"],
        built=built,
        allowed_call_targets=allowed_call_targets,
        refuse=refuse,
    )
    if not _same(desc["dstReceiver"], account):
        refuse("a transaction that pays another address")
    if not _same(desc["srcToken"], rs.get("tokenIn")) or not _same(desc["dstToken"], rs.get("tokenOut")):
        refuse("a transaction for other tokens")
    if desc["amount"] != amount_in:
        refuse("a transaction for a different amount")
    if desc["flags"] != 0:
        refuse(f"a transaction with non-zero flags (0x{desc['flags']:x})")
    src_receivers = desc["srcReceivers"]
    src_amounts = desc["srcAmounts"]
    if len(src_receivers) != len(src_amounts):
        refuse("a transaction with mismatched srcReceivers and srcAmounts lengths")
    if any((not _is_nonzero_addr(r) or _same(r, NATIVE)) for r in src_receivers):
        refuse("a transaction with an invalid srcReceiver address")
    if any(a <= 0 for a in src_amounts):
        refuse("a transaction with a non-positive srcAmount")
    if src_amounts and sum(src_amounts) != amount_in:
        refuse("a transaction whose srcAmounts do not sum to amountIn")
    if desc["permit"]:
        refuse("a transaction carrying a permit payload")
    if desc["feeReceivers"] or any(desc["feeAmounts"]):
        refuse("a transaction that pays a fee")
    if desc["minReturnAmount"] <= 0 or desc["minReturnAmount"] < min_received(built_out, slippage_bps):
        refuse("a transaction without the slippage limit asked for")
    if min_out_floor is not None:
        if isinstance(min_out_floor, bool) or not isinstance(min_out_floor, int) or min_out_floor <= 0:
            refuse("a transaction with an invalid independent output floor")
        if built_out < min_out_floor or desc["minReturnAmount"] < min_out_floor:
            refuse(
                f"a transaction whose minReturnAmount ({desc['minReturnAmount']}) or builtOut ({built_out}) "
                f"is below the independent output floor ({min_out_floor})"
            )
    raw_val = built.get("transactionValue")
    value = 0 if raw_val is None else _big(raw_val)
    if value is None or value != (amount_in if _same(rs.get("tokenIn"), NATIVE) else 0):
        refuse(f"a transaction whose {native_label} value does not match the swap")


class Kyber:
    def __init__(self, spec: EvmChainSpec, base: str | None = None, client: httpx.Client | None = None, *, service: str | None = None):
        self.spec = spec
        self.base = (base or spec.kyber_api()).rstrip("/")
        self.service = service or f"{spec.chain}_kyber"
        self.http = client or httpx.Client(timeout=15.0, headers={"x-client-id": config.KYBER_CLIENT_ID})

    @property
    def router(self) -> str:
        return self.spec.kyber_router()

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
            record_api_call(self.service, path.split("?")[0], method, status, int((time.monotonic() - t0) * 1000), ok, err)

    def get_route(self, token_in: str, token_out: str, amount_in: int, included_sources: str | None = None) -> dict:
        if isinstance(amount_in, bool) or not isinstance(amount_in, int) or amount_in <= 0:
            raise KyberError("refusing the quote: amount_in must be a positive integer")
        params = {"tokenIn": token_in, "tokenOut": token_out, "amountIn": str(amount_in), "gasInclude": "true"}
        if included_sources:
            params["includedSources"] = included_sources
        d = self._req("GET", "/routes", params=params)
        router = _allowed_router(d.get("routerAddress"), self.router)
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
        built = {**d, "routerAddress": _allowed_router(d.get("routerAddress"), self.router)}
        check_build(
            built, route, account, slippage_bps,
            min_out_floor=min_out_floor, expected_router=self.router,
            native_label=self.spec.market.unit,
        )
        return built
