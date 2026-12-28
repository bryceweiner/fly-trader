"""Swap planner for any EVM chain spec: KyberSwap primary -> adapter fallback (e.g. Montra LaunchRouter) -> UniversalRouter."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import kyber as K, univ4 as U
from .spec import EvmChainSpec


class NoRoute(RuntimeError):
    pass


@dataclass
class Call:
    to: str
    data: bytes
    value: int = 0
    kind: str = "swap"


@dataclass
class Plan:
    route: str                                  # 'atomic_kyber' | 'atomic_lr' | 'atomic_ur'
    token_in: str
    token_out: str
    amount_in: int
    expected_out: int
    min_out: int
    swap: Call
    approvals: list = field(default_factory=list)
    pre_calls: list = field(default_factory=list)
    gas_hint: int | None = None
    quote: dict | None = None
    build: dict | None = None


def _is_native(t: str) -> bool:
    return t.lower() in (K.NATIVE, U.ZERO)


def plan_swap(spec: EvmChainSpec, account: str, token_in: str, token_out: str, amount_in: int, slippage_bps: float, *,
              kyber: K.Kyber | None = None, rpc=None, pool: dict | None = None) -> Plan:
    if isinstance(amount_in, bool) or not isinstance(amount_in, int) or amount_in <= 0:
        raise ValueError("amount_in must be a positive integer")
    kin = K.NATIVE if _is_native(token_in) else token_in.lower()
    kout = K.NATIVE if _is_native(token_out) else token_out.lower()
    kerr = None
    try:
        ky = kyber or K.Kyber(spec)
        route = ky.get_route(kin, kout, amount_in)
        built = ky.build_route(route, account, slippage_bps)
        exp = int(built["amountOut"]); mn = K.decode_desc(built["data"])["minReturnAmount"]
        if exp <= 0 or mn <= 0:
            raise K.KyberError("refusing the swap: non-positive output or minReturnAmount")
        approvals = [] if kin == K.NATIVE else [(kin, spec.kyber_router(), amount_in)]
        return Plan("atomic_kyber", kin, kout, amount_in, exp, mn,
                    Call(spec.kyber_router(), bytes.fromhex(built["data"][2:]), int(built.get("transactionValue") or 0)),
                    approvals=approvals, gas_hint=int(route["routeSummary"].get("gas") or 0) or None, quote=route["routeSummary"],
                    build={k: built.get(k) for k in ("amountIn", "amountOut", "transactionValue", "routerAddress")})
    except K.KyberError as e:
        kerr = str(e)
    if pool is None or rpc is None:
        raise NoRoute(f"KyberSwap: {kerr}; no v4 pool for the fallback")
    tin = U.ZERO if _is_native(token_in) else token_in.lower()
    tout = U.ZERO if _is_native(token_out) else token_out.lower()
    if spec.adapter is not None:
        try:
            alt = spec.adapter.fallback_swap_plan(rpc, pool, account, tin, tout, amount_in, slippage_bps, spec)
        except ValueError as e:
            raise NoRoute(f"KyberSwap: {kerr}; adapter fallback refused: {e}") from None
        if alt is not None:
            return alt
    key = U.pool_key(pool["currency0"], pool["currency1"], pool.get("fee", 0), pool.get("tick_spacing", 200), pool.get("hooks"))
    if {tin, tout} != {key[0], key[1]}:
        raise NoRoute(f"KyberSwap: {kerr}; the v4 fallback swaps within one pool only ({tin}->{tout} is not its pair)")
    try:
        exp, gas = U.quote(rpc, spec, key, tin, amount_in)
        mn = K.min_received(exp, slippage_bps)
        if exp <= 0 or mn <= 0:
            raise ValueError("non-positive v4 quote or min_out")
        data, value = U.swap_calldata(key, tin, amount_in, mn, has_hop_price=spec.ur_has_hop_price)
    except ValueError as e:
        raise NoRoute(f"KyberSwap: {kerr}; v4 fallback refused: {e}") from None
    approvals, pre = [], []
    if tin != U.ZERO:
        approvals = [(tin, spec.permit2(), amount_in)]
        pre = [Call(spec.permit2(), U.permit2_approve_calldata(spec, tin, amount_in), 0, "approve")]
    return Plan("atomic_ur", tin, tout, amount_in, exp, mn, Call(spec.universal_router(), data, value),
                approvals=approvals, pre_calls=pre, gas_hint=gas, quote={"kyber_error": kerr, "v4_quote": str(exp)})
