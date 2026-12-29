"""Per-minute native-currency marks for non-native quote assets on any EVM chain spec (``<prefix>base_prices``)."""
from __future__ import annotations

import json
import logging
import math

from ..db.connection import transaction
from . import abi, blocktime, kyber as K, scan, v4
from .rpc import logs_rpc
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
STALE_S = 600
ZERO = "0x" + "00" * 20
SWAP_V3 = abi.event_topic("Swap(address,address,int256,int256,uint160,uint128,int24)")
REF_SOURCES = (
    "uniswap-v3,uniswapv3,ramses-v3,slipstream",
    "uniswap-v4,uniswap-v4-fee,uniswap-v3,uniswapv3,ramses-v3,slipstream,pancake-infinity-cl,orvex-cl-feemanager",
)


def _is_id(pool: str) -> bool:
    return len(pool) == 66


def _hop_key(h: dict) -> tuple[str, str]:
    return h["emitter"].lower(), h["pool"].lower()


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


def _same_or_wrapped(a: str, b: str, wnat: str) -> bool:
    al, bl = a.lower(), b.lower()
    return al == bl or {al, bl} == {ZERO, wnat}


def path_reaches_native(spec: EvmChainSpec, asset: str, hops: list[dict]) -> bool:
    wnat = spec.wrapped_native()
    cur = asset.lower()
    for h in hops or []:
        if not _same_or_wrapped(h["token_in"], cur, wnat):
            return False
        cur = h["token1"].lower() if _same_or_wrapped(h["token_in"], h["token0"], wnat) else h["token0"].lower()
    return bool(hops) and cur in (wnat, ZERO)


def discover(conn, rpc, spec: EvmChainSpec, asset: str, decimals: int, kyber: K.Kyber | None = None) -> list[dict]:
    ky = kyber or K.Kyber(spec)
    path: list[dict] = []
    # Route to NATIVE (KyberSwap returns canonical wrapped native e.g. WHYPE on Elysium, WETH on RH)
    for dst in (K.NATIVE, spec.wrapped_native()):
        for sources in REF_SOURCES:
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
        # On Uniswap v4 native pools, PoolManager uses 0x0000...0000 while KyberSwap labels tokenOut as wrapped_native.
        is_v4_id = _is_id(pool)
        if is_v4_id:
            emitter = spec.pool_manager()
            # Map both tin and tout from wrapped_native to ZERO for native Uniswap v4 pools
            if h.get("poolType") == "uniswap-v4":
                c_in = ZERO if tin == spec.wrapped_native() else tin
                c_out = ZERO if tout == spec.wrapped_native() else tout
            else:
                c_in, c_out = tin, tout
            tin_hop = c_in
            t0, t1 = sorted([c_in, c_out], key=lambda a: int(a, 16))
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


def fetch_pool_logs(rpc, pools: dict, lo: int, hi: int) -> dict:
    out = {k: [] for k in pools}
    plain = sorted({h["emitter"].lower() for h in pools.values() if not _is_id(h["pool"])})
    if plain:
        for g in _logs(rpc, plain, lo, hi, [SWAP_V3]):
            k = (g["address"].lower(), g["address"].lower())
            if k in out:
                out[k].append(g)
    managers: dict[str, list[str]] = {}
    for h in pools.values():
        if _is_id(h["pool"]):
            managers.setdefault(h["emitter"].lower(), []).append(h["pool"].lower())
    for em, ids in sorted(managers.items()):
        for g in _logs(rpc, [em], lo, hi, [v4.TOPIC["Swap"], sorted(set(ids))]):
            tp = g.get("topics") or []
            k = (em, tp[1].lower()) if len(tp) > 1 else None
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
    """Latest non-stale ``class = 'stable'`` native-per-USD mark at or before ``ts_epoch`` (None if absent or stale).

    Filters directly on ``asset = %s`` (instead of joining ``assets_tbl``) so Postgres uses the ``(asset, ts)`` primary
    key via a backward index scan (~0.2 ms vs >1,100 ms bitmap scan + sort on multi-million-row price tables).
    """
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


def scan_asset(conn, rpc, spec: EvmChainSpec, asset: str, hops: list[dict], lo: int, hi: int, state: dict, times, logs_by_hop: dict | None = None,
               *, stable_asset: str | None = None, stable_px_fn=None) -> int:
    from ..rh.prices import _decode as _strict_decode, _filter_hop_outliers
    per_hop = []
    for i, h in enumerate(hops):
        is_v4 = _is_id(h["pool"])
        got = logs_by_hop[_hop_key(h)] if logs_by_hop is not None else (
            _logs(rpc, [h["emitter"]], lo, hi, [v4.TOPIC["Swap"], h["pool"]]) if is_v4 else _logs(rpc, [h["emitter"]], lo, hi, [SWAP_V3]))
        valid = []
        for g in got:
            bn = int(g["blockNumber"], 16)
            if not (lo <= bn <= hi):
                continue
            sp = _strict_decode(g, is_v4=is_v4, pool_id=h["pool"] if is_v4 else None)
            if sp is None:
                log.warning("%s prices dropped invalid/non-Swap log on %s/%s block %d", spec.chain, h.get("emitter"), str(h.get("pool"))[:14], bn)
                continue
            valid.append((bn, int(g["logIndex"], 16), sp))
        ts = times(sorted({bn for bn, _, _ in valid})) if valid else {}
        seq = sorted((ts[bn], bn, li, sp) for bn, li, sp in valid if bn in ts)
        seq = _filter_hop_outliers(rpc, h, seq, state, i)
        per_hop.append(seq)
    mins = sorted({int(t // 60) * 60 for seq in per_hop for t, _, _, _ in seq})
    rows = []; idx = [0] * len(hops)
    for m in mins:
        end = m + 60; stale = False; price = 1.0; n_obs = 0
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
        if price is not None and price > 0:
            is_st = bool(stable_asset and asset.lower() == stable_asset.lower())
            spx = None if is_st else (stable_px_fn(end) if stable_px_fn is not None else None)
            p_usd = usd_from_native(price, spx, is_stable=is_st)
            rows.append((asset, m, price, p_usd, n_obs, stale))
    if rows:
        u = spec.u
        conn.cursor().executemany(
            f"INSERT INTO {spec.t('base_prices')} (asset, ts, price_{u}, price_usd, n_obs, stale) VALUES (%s, to_timestamp(%s), %s, %s, %s, %s) "
            f"ON CONFLICT (asset, ts) DO UPDATE SET price_{u} = EXCLUDED.price_{u}, price_usd = EXCLUDED.price_usd, n_obs = EXCLUDED.n_obs, stale = EXCLUDED.stale", rows)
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


def run_once(spec: EvmChainSpec, max_ranges: int = 1, rpc=None) -> dict:
    rpc = rpc or logs_rpc(spec); out: dict = {}
    s_tbl, a_tbl, p_tbl, t_tbl = spec.t("scan"), spec.t("assets"), spec.t("pools"), spec.t("tokens")
    with transaction() as conn:
        top = conn.execute(f"SELECT block, detail FROM {s_tbl} WHERE name = %s", (spec.cursor_name,)).fetchone()
        rows = conn.execute(f"SELECT DISTINCT a.asset, a.decimals, a.ref_path FROM {a_tbl} a JOIN {p_tbl} p ON p.quote_asset = a.asset "
                            f"WHERE (p.is_launchpad OR p.indexed) AND a.class <> %s", (spec.native_class,)).fetchall()
    if not top:
        return out
    through = int(top["block"])
    start = int(((top["detail"] or {}).get("start_block")) or spec.start_block() or through)
    with transaction() as conn:
        curs = {r["name"]: r for r in conn.execute(f"SELECT name, block, range_blocks, detail FROM {s_tbl} WHERE name LIKE 'price:%%'").fetchall()}
    assets = []
    for a in rows:
        c = curs.get(f"price:{a['asset']}")
        stored = (json.loads(a["ref_path"]) if isinstance(a["ref_path"], str) else a["ref_path"]) if a["ref_path"] else None
        if stored and not path_reaches_native(spec, a["asset"], stored):
            stored = None
        if stored and c is not None:
            assets.append({"asset": a["asset"], "hops": stored, "at": int(c["block"]), "rng": int(c["range_blocks"]), "state": (c["detail"] or {}).get("state", {})})
            continue
        try:
            with transaction() as conn:
                hops = stored or discover(conn, rpc, spec, a["asset"], int(a["decimals"]))
                fg = conn.execute(f"SELECT min(grad_block) AS b FROM {t_tbl} WHERE quote_asset = %s AND grad_block IS NOT NULL", (a["asset"],)).fetchone()["b"]
                first = max(start, int(fg) - 400_000) if fg is not None else start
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
            logs = fetch_pool_logs(rpc, pools, lo, hi)
            ts = {int(g["blockNumber"], 16): int(g["blockTimestamp"], 16) for got in logs.values() for g in got
                  if int(g.get("blockTimestamp") or "0x0", 16)}
            blocks = sorted({int(g["blockNumber"], 16) for got in logs.values() for g in got} - set(ts))
            if blocks:
                ts.update(blocktime.times(rpc, lo, hi, blocks))
            with transaction() as conn:
                st_assets = [r["asset"] for r in conn.execute(f"SELECT asset FROM {a_tbl} WHERE class = 'stable' ORDER BY asset").fetchall()]
                st_asset = st_assets[0] if st_assets else None
                st_set = {x.lower() for x in st_assets}
                # Write stablecoin marks before non-stable assets so same-range USD conversions see fresh marks.
                ordered = sorted(group, key=lambda x: (0 if x["asset"].lower() in st_set else 1, x["asset"]))
                p_tbl, p_col = spec.t("base_prices"), f"price_{spec.u}"
                spx_cached = make_stable_px_fn(conn, a_tbl, p_tbl, p_col, st_assets)
                for a in ordered:
                    # Secondary stablecoins run uncached so they never freeze a pre-write lookup for non-stable assets.
                    spx_fn = (
                        (lambda t_s: stable_native_px(conn, a_tbl, p_tbl, p_col, t_s, stable_assets=st_assets))
                        if (a["asset"].lower() in st_set and spx_cached is not None)
                        else spx_cached
                    )
                    n = scan_asset(conn, rpc, spec, a["asset"], a["hops"], a["at"] + 1, hi, a["state"], lambda bs: {b: ts[b] for b in bs}, logs,
                                   stable_asset=st_asset, stable_px_fn=spx_fn)
                    a["at"] = hi; a["rng"] = scan.grow(rng)
                    scan.set_cursor(conn, spec, f"price:{a['asset']}", hi, a["rng"], {"state": a["state"]})
                    out[a["asset"]] = out.get(a["asset"], 0) + n
        except Exception as e:
            log.warning("%s prices %s..%s: %s", spec.chain, lo, hi, str(e)[:200])
            for a in group:
                a["rng"] = scan.shrink(a["rng"])
            break
    return out
