"""Per-minute native-currency marks for non-native quote assets on any EVM chain spec (``<prefix>base_prices``).

Canonical implementation shared by Robinhood Chain (``rh/prices.py``) and Elysium / future EVM chains:
- Strict Swap log decoding (``_decode``) rejecting non-Swap events, malformed data, dirty uint160 words, and out-of-range sqrtPriceX96.
- Per-chain ``slot0()`` / ``StateView.getSlot0()`` / PoolManager ``extsload()`` verification (``_read_slot0_sqrt_price``)
  parameterized by ``state_view`` and ``pool_manager`` so cross-chain StateView addresses are never mixed.
- Outlier jump filtering (``_filter_hop_outliers``) requiring multi-block corroboration or on-chain slot0 confirmation.
- Uniswap v4 reference pool discovery resolving canonical ``(currency0, currency1)`` from ``<prefix>v4_keys`` (or
  mapping wrapped native -> ``ZERO`` before sorting) so native v4 pools never invert ``1/p``.
"""
from __future__ import annotations

import json
import logging
import math

from ..chain.evm import keccak256
from ..db.connection import transaction
from . import abi, blocktime, kyber as K, scan, v4
from .rpc import logs_rpc
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
STALE_S = 600
ZERO = "0x" + "00" * 20
SWAP_V3 = abi.event_topic("Swap(address,address,int256,int256,uint160,uint128,int24)").lower()
V4_SWAP_TOPIC0 = v4.TOPIC["Swap"].lower()
V4_SWAP_DATA_LEN = 2 + 64 * 6
MIN_SQRT_PRICE = 4295128739
MAX_SQRT_PRICE = 1461446703485210103287273052203988822378723970342
OUTLIER_MAX_RATIO = 5.0
OUTLIER_MIN_RATIO = 0.2
_V3_SLOT0_DATA = "0x" + abi.selector("slot0()").hex()
_V4_GET_SLOT0_SEL = abi.selector("getSlot0(bytes32)").hex()
_V4_EXTSLOAD_SEL = abi.selector("extsload(bytes32)").hex()
_V4_POOLS_SLOT = 6
_V4_POOL_TYPES = frozenset({"uniswap-v4", "uniswap-v4-fee"})

REF_SOURCES = (
    "uniswap-v3,uniswapv3,ramses-v3,slipstream",
    "uniswap-v4,uniswap-v4-fee,uniswap-v3,uniswapv3,ramses-v3,slipstream,pancake-infinity-cl,orvex-cl-feemanager",
)


def _is_id(pool: str) -> bool:
    return len(pool) == 66


def _hop_key(h: dict) -> tuple[str, str]:
    return h["emitter"].lower(), h["pool"].lower()


def _same_or_wrapped(a: str, b: str, wnat: str) -> bool:
    al, bl = a.lower(), b.lower()
    return al == bl or {al, bl} == {ZERO, wnat}


def chain_route(spec: EvmChainSpec, asset: str, route: list) -> list[dict]:
    wnat = spec.wrapped_native()
    hops = [h for split in route or [] for h in split or []]
    out: list[dict] = []; cur = asset.lower(); used: set[int] = set()
    while cur not in (wnat, ZERO):
        i = next((i for i, h in enumerate(hops) if i not in used and h["tokenIn"].lower() == cur), None)
        if i is None:
            return []
        used.add(i); out.append(hops[i]); cur = hops[i]["tokenOut"].lower()
    return out


def path_reaches_native(spec: EvmChainSpec, asset: str, hops: list[dict]) -> bool:
    wnat = spec.wrapped_native()
    cur = asset.lower()
    for h in hops or []:
        if not _same_or_wrapped(h["token_in"], cur, wnat):
            return False
        cur = h["token1"].lower() if _same_or_wrapped(h["token_in"], h["token0"], wnat) else h["token0"].lower()
    return bool(hops) and cur in (wnat, ZERO)


def _decode_sqrt_price_word(word_hex: str) -> int | None:
    """Parse a 32-byte ABI word as uint160 sqrtPriceX96, requiring upper 96 bits == 0 and TickMath bounds."""
    if not isinstance(word_hex, str) or len(word_hex) != 64:
        return None
    try:
        val = int(word_hex, 16)
    except ValueError:
        return None
    if (val >> 160) != 0:
        return None
    if val < MIN_SQRT_PRICE or val > MAX_SQRT_PRICE:
        return None
    return val


def _decode(g: dict, *, is_v4: bool, pool_id: str | None = None) -> int | None:
    """Strictly verify and decode sqrtPriceX96 from a reference-pool Swap log.

    Rejects non-Swap events (e.g. ModifyLiquidity on singleton PoolManager), wrong data lengths,
    non-zero upper 96 bits in the uint160 word, and out-of-range sqrtPriceX96 values.
    """
    if not isinstance(g, dict):
        return None
    topics = g.get("topics") or []
    data = g.get("data")
    if not isinstance(data, str) or not data.startswith("0x"):
        return None
    hex_body = data[2:]
    if is_v4:
        if len(topics) < 2 or not isinstance(topics[0], str) or topics[0].lower() != V4_SWAP_TOPIC0:
            return None
        if pool_id is not None and (not isinstance(topics[1], str) or topics[1].lower() != pool_id.lower()):
            return None
        if len(data) != V4_SWAP_DATA_LEN:
            return None
    else:
        if len(topics) < 1 or not isinstance(topics[0], str) or topics[0].lower() != SWAP_V3:
            return None
        if len(data) < 2 + 64 * 3 or (len(hex_body) % 64) != 0:
            return None
    try:
        bytes.fromhex(hex_body)
    except ValueError:
        return None
    return _decode_sqrt_price_word(hex_body[128:192])


def _read_slot0_sqrt_price(
    rpc,
    h: dict,
    *,
    state_view: str | None = None,
    pool_manager: str | None = None,
) -> int | None:
    """Verify a reference pool's current sqrtPriceX96 on-chain via ``slot0()`` (v3), ``StateView.getSlot0()`` (v4),
    or PoolManager ``extsload(keccak256(poolId || slot6))`` when no ``state_view`` is configured."""
    if rpc is None:
        return None
    is_v4 = _is_id(h["pool"])
    via_extsload = False
    try:
        if is_v4:
            pid_hex = h["pool"][2:] if h["pool"].startswith("0x") else h["pool"]
            if len(pid_hex) != 64:
                return None
            if state_view:
                to = state_view.lower()
                data = "0x" + _V4_GET_SLOT0_SEL + pid_hex.lower()
            else:
                pm = (pool_manager or h.get("emitter") or "").lower()
                if not pm:
                    return None
                slot_key = keccak256(bytes.fromhex(pid_hex) + _V4_POOLS_SLOT.to_bytes(32, "big")).hex()
                to = pm
                data = "0x" + _V4_EXTSLOAD_SEL + slot_key
                via_extsload = True
        else:
            to = h["emitter"]
            data = _V3_SLOT0_DATA
        if hasattr(rpc, "eth_call"):
            raw = rpc.eth_call(to, data)
        elif hasattr(rpc, "call"):
            raw = rpc.call("eth_call", [{"to": to, "data": data}, "latest"])
        else:
            return None
    except Exception as e:
        log.warning("evm prices slot0 verification failed for %s/%s: %s", h.get("emitter"), str(h.get("pool"))[:14], str(e)[:160])
        return None
    if not isinstance(raw, str) or not raw.startswith("0x") or len(raw) < 2 + 64:
        return None
    word = raw[2:66]
    if via_extsload:
        try:
            val = int(word, 16) & ((1 << 160) - 1)
        except ValueError:
            return None
        return val if MIN_SQRT_PRICE <= val <= MAX_SQRT_PRICE else None
    return _decode_sqrt_price_word(word)


def _filter_hop_outliers(
    rpc,
    h: dict,
    seq: list[tuple[float, int, int, int]],
    state: dict,
    hop_idx: int,
    *,
    state_view: str | None = None,
    pool_manager: str | None = None,
    read_slot0_fn=None,
) -> list[tuple[float, int, int, int]]:
    """Reject reference-pool price jumps > 5.0x or < 0.2x vs the prior confirmed mark unless corroborated
    by >= 2 consistent swaps in separate blocks or confirmed via on-chain slot0 RPC read."""
    prior = state.get(str(hop_idx))
    confirmed_p: float | None = None
    if prior is not None:
        try:
            cp = hop_price(h, int(prior[1]))
            if math.isfinite(cp) and cp > 0.0:
                confirmed_p = cp
        except (TypeError, ValueError, IndexError):
            confirmed_p = None
    raw_pend = state.get(f"pending:{hop_idx}")
    pending: list[tuple[int, float]] = []
    if isinstance(raw_pend, list):
        for item in raw_pend:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                try:
                    pb, pp = int(item[0]), float(item[1])
                    if math.isfinite(pp) and pp > 0.0:
                        pending.append((pb, pp))
                except (TypeError, ValueError):
                    continue
    slot0_checked = False
    slot0_p: float | None = None
    accepted: list[tuple[float, int, int, int]] = []
    for t, blk, li, sp in seq:
        p = hop_price(h, sp)
        if not (math.isfinite(p) and p > 0.0):
            continue
        if confirmed_p is None:
            accepted.append((t, blk, li, sp))
            confirmed_p = p
            pending.clear()
            continue
        if OUTLIER_MIN_RATIO * confirmed_p <= p <= OUTLIER_MAX_RATIO * confirmed_p:
            accepted.append((t, blk, li, sp))
            confirmed_p = p
            pending.clear()
            continue
        corroborated = any(
            ob != blk and OUTLIER_MIN_RATIO * op <= p <= OUTLIER_MAX_RATIO * op
            for ob, op in pending
        )
        if corroborated:
            accepted.append((t, blk, li, sp))
            confirmed_p = p
            pending.clear()
            continue
        if not slot0_checked:
            slot0_checked = True
            s0_sp = (
                read_slot0_fn(rpc, h)
                if read_slot0_fn is not None
                else _read_slot0_sqrt_price(rpc, h, state_view=state_view, pool_manager=pool_manager)
            )
            if s0_sp is not None:
                s0_p = hop_price(h, s0_sp)
                if math.isfinite(s0_p) and s0_p > 0.0:
                    slot0_p = s0_p
        if slot0_p is not None and OUTLIER_MIN_RATIO * slot0_p <= p <= OUTLIER_MAX_RATIO * slot0_p:
            accepted.append((t, blk, li, sp))
            confirmed_p = p
            pending.clear()
            continue
        log.warning("evm prices outlier rejected pool=%s block=%d price=%.6g confirmed=%.6g", h["pool"][:14], blk, p, confirmed_p)
        if not any(ob == blk and abs(op - p) <= 1e-12 * max(1.0, p) for ob, op in pending):
            pending.append((blk, p))
            if len(pending) > 4:
                pending = pending[-4:]
    if pending:
        state[f"pending:{hop_idx}"] = [[b, p] for b, p in pending]
    else:
        state.pop(f"pending:{hop_idx}", None)
    return accepted


def _resolve_v4_currencies(conn, spec: EvmChainSpec, pool: str, tin: str, tout: str, pool_type: str | None) -> tuple[str, str, str, bool]:
    """Resolve canonical ``(token0, token1, token_in, from_v4_keys)`` for a bytes32 v4/singleton pool id.

    Checks ``<prefix>v4_keys`` first for exact on-chain ``(currency0, currency1)`` (handling both native-ZERO and
    wrapped-native pools). If absent and the pool is Uniswap v4, maps ``wrapped_native -> ZERO`` before sorting so
    native pools never invert ``token0/token1``.
    """
    wnat = spec.wrapped_native()
    row = None
    if conn is not None:
        row = conn.execute(
            f"SELECT currency0, currency1 FROM {spec.t('v4_keys')} WHERE pool_id = %s",
            (pool,),
        ).fetchone()
    if row is not None and row.get("currency0") and row.get("currency1"):
        c0, c1 = str(row["currency0"]).lower(), str(row["currency1"]).lower()
        if _same_or_wrapped(tin, c0, wnat) and _same_or_wrapped(tout, c1, wnat):
            return c0, c1, c0, True
        if _same_or_wrapped(tin, c1, wnat) and _same_or_wrapped(tout, c0, wnat):
            return c0, c1, c1, True
    if (pool_type or "").lower() in _V4_POOL_TYPES:
        c_in = ZERO if tin == wnat else tin
        c_out = ZERO if tout == wnat else tout
        t0, t1 = sorted([c_in, c_out], key=lambda a: int(a, 16))
        return t0, t1, c_in, False
    t0, t1 = sorted([tin, tout], key=lambda a: int(a, 16))
    return t0, t1, tin, False


def discover(
    conn,
    rpc,
    spec: EvmChainSpec,
    asset: str,
    decimals: int,
    kyber: K.Kyber | None = None,
    *,
    ref_sources: tuple[str, ...] = REF_SOURCES,
) -> list[dict]:
    ky = kyber or K.Kyber(spec)
    path: list[dict] = []
    dsts = (spec.wrapped_native(), K.NATIVE) if spec.chain == "rh" else (K.NATIVE, spec.wrapped_native())
    for dst in dsts:
        for sources in ref_sources:
            try:
                route = ky.get_route(asset, dst, 10 ** decimals, included_sources=sources)["routeSummary"].get("route") or []
            except K.KyberError:
                route = []
            path = chain_route(spec, asset, route)
            if path:
                break
        if path:
            break
    if not path:
        raise K.KyberError(f"no AMM route from {asset} to {spec.market.unit}")
    hops = []
    for h in path:
        tin, tout, pool = h["tokenIn"].lower(), h["tokenOut"].lower(), h["pool"].lower()
        pool_type = h.get("poolType")
        if _is_id(pool):
            t0, t1, tin_hop, from_keys = _resolve_v4_currencies(conn, spec, pool, tin, tout, pool_type)
            if from_keys or (spec.chain != "rh" and (pool_type or "").lower() in _V4_POOL_TYPES):
                emitter = spec.pool_manager()
            else:
                head = rpc.block_number(); emitter = None; lo = head - 200_000
                while emitter is None and lo > head - 2_000_000:
                    got = rpc.get_logs_multi(None, lo, lo + 20_000, [V4_SWAP_TOPIC0, pool]); scan.pause()
                    emitter = next((g["address"].lower() for g in got if _decode(g, is_v4=True, pool_id=pool) is not None), None)
                    lo -= 20_000
                if emitter is None:
                    raise K.KyberError(f"no swaps seen for reference pool {pool}")
                if emitter == spec.pool_manager():
                    wnat = spec.wrapped_native()
                    c_in = ZERO if tin == wnat else tin
                    c_out = ZERO if tout == wnat else tout
                    t0, t1 = sorted([c_in, c_out], key=lambda a: int(a, 16))
                    tin_hop = c_in
        else:
            emitter = pool
            tin_hop = tin
            t0, t1 = sorted([tin, tout], key=lambda a: int(a, 16))
        dec = {}
        for t in (t0, t1):
            dec[t] = 18 if int(t, 16) == 0 else abi.decode(["uint8"], bytes.fromhex(rpc.eth_call(t, "0x" + abi.selector("decimals()").hex())[2:]))[0]
        hops.append({"pool": pool, "emitter": emitter, "token0": t0, "token1": t1, "dec0": dec[t0], "dec1": dec[t1], "token_in": tin_hop})
    if not path_reaches_native(spec, asset, hops):
        raise K.KyberError(f"route for {asset} does not end at {spec.market.unit}")
    conn.execute(f"UPDATE {spec.t('assets')} SET ref_path = %s, ref_pool = %s, ref_kind = %s, updated_at = now() WHERE asset = %s",
                 (json.dumps(hops), hops[0]["pool"], path[0].get("poolType"), asset.lower()))
    return hops


def hop_price(h: dict, sqrt_price_x96: int) -> float:
    p10 = v4.price1_per_0(sqrt_price_x96, h["dec0"], h["dec1"])
    return p10 if h["token_in"] == h["token0"] else (1.0 / p10 if p10 > 0 else float("nan"))


def _logs(rpc, addresses, lo: int, hi: int, topics) -> list[dict]:
    from .index import _get_logs
    return _get_logs(rpc, addresses, lo, hi, topics)


def fetch_pool_logs(rpc, pools: dict, lo: int, hi: int, *, logs_fn=None) -> dict:
    get_logs = logs_fn or _logs
    out = {k: [] for k in pools}
    plain = sorted({h["emitter"].lower() for h in pools.values() if not _is_id(h["pool"])})
    if plain:
        for g in get_logs(rpc, plain, lo, hi, [SWAP_V3]):
            tp = g.get("topics") or []
            if not tp or not isinstance(tp[0], str) or tp[0].lower() != SWAP_V3:
                continue
            k = (g["address"].lower(), g["address"].lower())
            if k in out:
                out[k].append(g)
    managers: dict[str, list[str]] = {}
    for h in pools.values():
        if _is_id(h["pool"]):
            managers.setdefault(h["emitter"].lower(), []).append(h["pool"].lower())
    for em, ids in sorted(managers.items()):
        for g in get_logs(rpc, [em], lo, hi, [V4_SWAP_TOPIC0, sorted(set(ids))]):
            tp = g.get("topics") or []
            if len(tp) < 2 or not isinstance(tp[0], str) or tp[0].lower() != V4_SWAP_TOPIC0:
                continue
            k = (em, tp[1].lower())
            if k in out:
                out[k].append(g)
    return out


def usd_from_native(price_native, stable_native, *, is_stable: bool = False) -> float | None:
    """Convert native-per-asset mark to USD-per-asset using a stablecoin's native-per-USD mark:
    (native / asset) / (native / USD) = USD / asset. Returns None when inputs are missing, non-finite, or <= 0."""
    try:
        pn = float(price_native)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(pn) or pn <= 0.0:
        return None
    if is_stable:
        return 1.0
    try:
        sn = float(stable_native)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(sn) or sn <= 0.0:
        return None
    val = pn / sn
    return val if math.isfinite(val) and val > 0.0 else None


def stable_native_px(
    conn,
    assets_tbl: str,
    prices_tbl: str,
    price_col: str,
    ts_epoch: float,
    stale_s: float = STALE_S,
    *,
    stable_assets: list[str] | tuple[str, ...] | None = None,
) -> float | None:
    """Latest non-stale ``class = 'stable'`` native-per-USD mark at or before ``ts_epoch`` (None if absent or stale)."""
    assets = (
        list(stable_assets)
        if stable_assets is not None
        else [r["asset"] for r in conn.execute(f"SELECT asset FROM {assets_tbl} WHERE class = 'stable' ORDER BY asset").fetchall()]
    )
    if not assets:
        return None
    best = None
    best_ts = None
    for sa in assets:
        r = conn.execute(
            f"SELECT EXTRACT(EPOCH FROM ts) AS ts_s, {price_col} AS px, stale "
            f"FROM {prices_tbl} "
            f"WHERE asset = %s AND ts <= to_timestamp(%s) AND {price_col} IS NOT NULL "
            f"ORDER BY ts DESC LIMIT 1",
            (sa, ts_epoch),
        ).fetchone()
        if r is None:
            continue
        r_ts = float(r["ts_s"])
        if best is None or r_ts > best_ts:
            best = r
            best_ts = r_ts
    if best is None or best["px"] is None or bool(best["stale"]):
        return None
    if ts_epoch - best_ts > stale_s:
        return None
    try:
        px = float(best["px"])
    except (TypeError, ValueError):
        return None
    return px if math.isfinite(px) and px > 0.0 else None


def make_stable_px_fn(
    conn,
    assets_tbl: str,
    prices_tbl: str,
    price_col: str,
    stable_assets: list[str] | tuple[str, ...],
):
    """Per-transaction memoized ``stable_native_px`` keyed by minute boundary ``t_s`` (call after writing stable rows)."""
    if not stable_assets:
        return None
    assets = tuple(stable_assets)
    cache: dict[float, float | None] = {}

    def _lookup(t_s: float) -> float | None:
        if t_s not in cache:
            cache[t_s] = stable_native_px(conn, assets_tbl, prices_tbl, price_col, t_s, stable_assets=assets)
        return cache[t_s]

    return _lookup


def scan_asset(
    conn,
    rpc,
    spec: EvmChainSpec,
    asset: str,
    hops: list[dict],
    lo: int,
    hi: int,
    state: dict,
    times,
    logs_by_hop: dict | None = None,
    *,
    stable_asset: str | None = None,
    stable_px_fn=None,
    logs_fn=None,
    read_slot0_fn=None,
) -> int:
    get_logs = logs_fn or _logs
    sv = spec.v4_state_view()
    pm = spec.pool_manager()
    per_hop = []
    for i, h in enumerate(hops):
        is_v4 = _is_id(h["pool"])
        pid = h["pool"] if is_v4 else None
        got = logs_by_hop[_hop_key(h)] if logs_by_hop is not None else (
            get_logs(rpc, [h["emitter"]], lo, hi, [V4_SWAP_TOPIC0, h["pool"]]) if is_v4 else get_logs(rpc, [h["emitter"]], lo, hi, [SWAP_V3])
        )
        valid: list[tuple[int, int, int]] = []
        for g in got:
            try:
                bn = int(g["blockNumber"], 16)
                li = int(g["logIndex"], 16)
            except (KeyError, TypeError, ValueError):
                continue
            if not (lo <= bn <= hi):
                continue
            sp = _decode(g, is_v4=is_v4, pool_id=pid)
            if sp is None:
                log.warning("%s prices dropped invalid/non-Swap log on %s/%s block %d", spec.chain, h.get("emitter"), str(h.get("pool"))[:14], bn)
                continue
            valid.append((bn, li, sp))
        ts = times(sorted({bn for bn, _, _ in valid})) if valid else {}
        seq = sorted((ts[bn], bn, li, sp) for bn, li, sp in valid if bn in ts)
        seq = _filter_hop_outliers(rpc, h, seq, state, i, state_view=sv, pool_manager=pm, read_slot0_fn=read_slot0_fn)
        per_hop.append(seq)
    mins = sorted({int(t // 60) * 60 for seq in per_hop for t, _, _, _ in seq})
    rows = []; idx = [0] * len(hops)
    for m in mins:
        end = m + 60; stale = False; price: float | None = 1.0; n_obs = 0
        for i, h in enumerate(hops):
            seq = per_hop[i]
            while idx[i] < len(seq) and seq[idx[i]][0] < end:
                t, _, _, sp = seq[idx[i]]; state[str(i)] = [t, sp]; idx[i] += 1; n_obs += 1
            last = state.get(str(i))
            if last is None:
                price = None; break
            if end - last[0] > STALE_S:
                stale = True
            price *= hop_price(h, int(last[1]))
        if price is not None and math.isfinite(price) and price > 0:
            is_st = bool(stable_asset and asset.lower() == stable_asset.lower())
            spx = None if is_st else (stable_px_fn(end) if stable_px_fn is not None else None)
            p_usd = usd_from_native(price, spx, is_stable=is_st)
            rows.append((asset, m, price, p_usd, n_obs, stale))
    if rows:
        u = spec.u
        conn.cursor().executemany(
            f"INSERT INTO {spec.t('base_prices')} (asset, ts, price_{u}, price_usd, n_obs, stale) VALUES (%s, to_timestamp(%s), %s, %s, %s, %s) "
            f"ON CONFLICT (asset, ts) DO UPDATE SET price_{u} = EXCLUDED.price_{u}, price_usd = EXCLUDED.price_usd, n_obs = EXCLUDED.n_obs, stale = EXCLUDED.stale",
            rows,
        )
    return len(rows)


def base_native(conn, spec: EvmChainSpec, asset: str | None, ts) -> tuple[float | None, bool]:
    if asset is None or int(asset, 16) == 0 or asset.lower() == spec.wrapped_native():
        return 1.0, False
    u = spec.u
    r = conn.execute(f"SELECT ts, price_{u} AS px, stale FROM {spec.t('base_prices')} WHERE asset = %s AND ts <= %s ORDER BY ts DESC LIMIT 1",
                     (asset.lower(), ts)).fetchone()
    if r is None or r["px"] is None:
        return None, True
    age = (ts - r["ts"]).total_seconds() if hasattr(ts, "tzinfo") else 0.0
    return float(r["px"]), bool(r["stale"]) or age > STALE_S


def run_once(
    spec: EvmChainSpec,
    max_ranges: int = 1,
    rpc=None,
    *,
    logs_fn=None,
    logs_rpc_fn=None,
    discover_fn=None,
    blocktime_times_fn=None,
    read_slot0_fn=None,
) -> dict:
    rpc = rpc if rpc is not None else (logs_rpc_fn() if logs_rpc_fn is not None else logs_rpc(spec))
    bt_times = blocktime_times_fn or blocktime.times
    out: dict = {}
    s_tbl, a_tbl, p_tbl, t_tbl = spec.t("scan"), spec.t("assets"), spec.t("pools"), spec.t("tokens")
    lp_col = "is_pons" if spec.chain == "rh" else "is_launchpad"
    with transaction() as conn:
        top = conn.execute(f"SELECT block, detail FROM {s_tbl} WHERE name = %s", (spec.cursor_name,)).fetchone()
        rows = conn.execute(
            f"SELECT DISTINCT a.asset, a.decimals, a.ref_path FROM {a_tbl} a JOIN {p_tbl} p ON p.quote_asset = a.asset "
            f"WHERE (p.{lp_col} OR p.indexed) AND a.class <> %s",
            (spec.native_class,),
        ).fetchall()
    if not top:
        return out
    through = int(top["block"])
    start = int(((top["detail"] or {}).get("start_block")) or spec.start_block() or through)
    with transaction() as conn:
        curs = {r["name"]: r for r in conn.execute(f"SELECT name, block, range_blocks, detail FROM {s_tbl} WHERE name LIKE 'price:%%'").fetchall()}
    assets = []
    lookback = 800_000 if spec.chain == "rh" else 400_000
    for a in rows:
        c = curs.get(f"price:{a['asset']}")
        stored = (json.loads(a["ref_path"]) if isinstance(a["ref_path"], str) else a["ref_path"]) if a["ref_path"] else None
        if stored and not path_reaches_native(spec, a["asset"], stored):
            log.warning("%s prices %s: stored reference path does not reach %s; finding it again", spec.chain, a["asset"], spec.market.unit)
            stored = None
        if stored and c is not None:
            assets.append({"asset": a["asset"], "hops": stored, "at": int(c["block"]), "rng": int(c["range_blocks"]), "state": (c["detail"] or {}).get("state", {})})
            continue
        try:
            with transaction() as conn:
                if stored:
                    hops = stored
                elif discover_fn is not None:
                    hops = discover_fn(conn, rpc, a["asset"], int(a["decimals"]))
                else:
                    hops = discover(conn, rpc, spec, a["asset"], int(a["decimals"]))
                fg = conn.execute(f"SELECT min(grad_block) AS b FROM {t_tbl} WHERE quote_asset = %s AND grad_block IS NOT NULL", (a["asset"],)).fetchone()["b"]
                default_first = through if spec.chain == "rh" else start
                first = max(start, int(fg) - lookback) if fg is not None else default_first
                at, rng = scan.cursor(conn, spec, f"price:{a['asset']}", first - 1)
                r = conn.execute(f"SELECT detail FROM {s_tbl} WHERE name = %s", (f"price:{a['asset']}",)).fetchone()
                state = ((r["detail"] or {}) if r else {}).get("state", {})
            assets.append({"asset": a["asset"], "hops": hops, "at": at, "rng": rng, "state": state})
        except Exception as e:
            log.warning("%s prices %s: %s", spec.chain, a["asset"], str(e)[:200])
    for _ in range(max_ranges):
        active = [a for a in assets if a["at"] < through]
        if not active:
            break
        lo = min(a["at"] for a in active) + 1
        rng = min(a["rng"] for a in active if a["at"] + 1 == lo)
        hi = min(through, lo + rng - 1)
        group = [a for a in active if a["at"] < hi]
        try:
            pools = {}
            for a in group:
                for h in a["hops"]:
                    pools.setdefault(_hop_key(h), h)
            logs = fetch_pool_logs(rpc, pools, lo, hi, logs_fn=logs_fn)
            ts = {int(g["blockNumber"], 16): int(g["blockTimestamp"], 16) for got in logs.values() for g in got
                  if int(g.get("blockTimestamp") or "0x0", 16)}
            blocks = sorted({int(g["blockNumber"], 16) for got in logs.values() for g in got} - set(ts))
            if blocks:
                ts.update(bt_times(rpc, lo, hi, blocks))
            with transaction() as conn:
                st_assets = [r["asset"] for r in conn.execute(f"SELECT asset FROM {a_tbl} WHERE class = 'stable' ORDER BY asset").fetchall()]
                st_asset = st_assets[0] if st_assets else None
                st_set = {x.lower() for x in st_assets}
                ordered = sorted(group, key=lambda x: (0 if x["asset"].lower() in st_set else 1, x["asset"]))
                bp_tbl, p_col = spec.t("base_prices"), f"price_{spec.u}"
                spx_cached = make_stable_px_fn(conn, a_tbl, bp_tbl, p_col, st_assets)
                for a in ordered:
                    spx_fn = (
                        (lambda t_s: stable_native_px(conn, a_tbl, bp_tbl, p_col, t_s, stable_assets=st_assets))
                        if (a["asset"].lower() in st_set and spx_cached is not None)
                        else spx_cached
                    )
                    n = scan_asset(
                        conn, rpc, spec, a["asset"], a["hops"], a["at"] + 1, hi, a["state"],
                        lambda bs: {b: ts[b] for b in bs}, logs,
                        stable_asset=st_asset, stable_px_fn=spx_fn,
                        logs_fn=logs_fn, read_slot0_fn=read_slot0_fn,
                    )
                    a["at"] = hi; a["rng"] = scan.grow(rng)
                    scan.set_cursor(conn, spec, f"price:{a['asset']}", hi, a["rng"], {"state": a["state"]})
                    out[a["asset"]] = out.get(a["asset"], 0) + n
        except Exception as e:
            log.warning("%s prices %s..%s: %s", spec.chain, lo, hi, str(e)[:200])
            for a in group:
                a["rng"] = scan.shrink(a["rng"])
            break
    return out
