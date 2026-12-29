"""Each Pons quote asset's value in ETH per minute (``rh_base_prices``): the base leg's mark, and the conversion that puts
every RH row in ETH.

Reference path: the AMM pools KyberSwap routes 1 unit of the asset into WETH through, restricted to venues whose swap
logs carry the pool price (discovered once, stored as ``rh_assets.ref_path``): on 2026-09-28 USDG → WETH and a stock →
USDG → WETH resolve to Uniswap v3 pools; the unrestricted best route may be an order book, which leaves no log price. Every one of those venues puts the pool's sqrtPriceX96
third in its swap event's data, so a hop's price at a minute is the last swap's sqrt price in (or before) that minute;
the asset's ETH value is the product over its hops. A minute with no swap on some hop carries the last price forward and
is marked ``stale`` once that price is older than ``STALE_S``.
"""
from __future__ import annotations

import json
import logging
import math

from .. import config
from ..db.connection import transaction
from . import abi, kyber as K, scan, v4
from .rpc import logs_rpc

log = logging.getLogger(__name__)

STALE_S = 600
ETH_ASSET = "0x" + "00" * 20
# plain v3-style pools first (address-based, the standard Swap event), then the singleton CL venues (bytes32 pool ids)
REF_SOURCES = ("uniswapv3,slipstream", "uniswapv3,uniswap-v4,slipstream,pancake-infinity-cl,orvex-cl-feemanager")


def _is_id(pool: str) -> bool:
    return len(pool) == 66


def chain_route(asset: str, route: list) -> list[dict]:
    """Kyber's route hops chained token to token from ``asset`` to WETH, across every split: one split can carry only
    part of the path (2026-10-17: TSLA's first split was TSLA → USDG alone, so every TSLA-quoted coin was priced in
    USD — 2,430× too high in ETH). [] when the hops never reach WETH."""
    weth = config.RH_WETH.lower(); hops = [h for split in route or [] for h in split or []]
    out: list[dict] = []; cur = asset.lower(); used: set[int] = set()
    while cur != weth:
        i = next((i for i, h in enumerate(hops) if i not in used and h["tokenIn"].lower() == cur), None)
        if i is None:
            return []
        used.add(i); out.append(hops[i]); cur = hops[i]["tokenOut"].lower()
    return out


def path_reaches_weth(asset: str, hops: list[dict]) -> bool:
    """Whether stored hops lead from ``asset`` to WETH, each hop taking the token the previous one gave."""
    cur = asset.lower()
    for h in hops or []:
        if h["token_in"].lower() != cur:
            return False
        cur = h["token1"].lower() if h["token_in"].lower() == h["token0"].lower() else h["token0"].lower()
    return bool(hops) and cur == config.RH_WETH.lower()


def discover(conn, rpc, asset: str, decimals: int, kyber: K.Kyber | None = None) -> list[dict]:
    """The hops from ``asset`` to WETH (``[{pool, emitter, token0, token1, dec0, dec1, token_in}]``), stored on rh_assets."""
    ky = kyber or K.Kyber()
    path: list[dict] = []
    for sources in REF_SOURCES:                                   # AMM venues only: an order book leaves no price in the logs
        try:
            route = ky.get_route(asset, config.RH_WETH, 10 ** decimals, included_sources=sources)["routeSummary"].get("route") or []
        except K.KyberError:
            route = []
        path = chain_route(asset, route)
        if path:
            break
    if not path:
        raise K.KyberError(f"no AMM route from {asset} to WETH")
    hops = []
    for h in path:
        tin, tout, pool = h["tokenIn"].lower(), h["tokenOut"].lower(), h["pool"].lower()
        t0, t1 = sorted([tin, tout], key=lambda a: int(a, 16))
        if _is_id(pool):                                           # a singleton manager's pool id: find the manager from its logs
            head = rpc.block_number(); emitter = None; lo = head - 200_000
            while emitter is None and lo > head - 2_000_000:
                got = rpc.get_logs_multi(None, lo, lo + 20_000, [V4_SWAP_TOPIC0, pool]); scan.pause()
                emitter = next((g["address"].lower() for g in got if _decode(g, is_v4=True, pool_id=pool) is not None), None); lo -= 20_000
            if emitter is None:
                raise K.KyberError(f"no swaps seen for reference pool {pool}")
        else:
            emitter = pool
        dec = {}
        for t in (t0, t1):
            dec[t] = 18 if int(t, 16) == 0 else abi.decode(["uint8"], bytes.fromhex(rpc.eth_call(t, "0x" + abi.selector("decimals()").hex())[2:]))[0]
        hops.append({"pool": pool, "emitter": emitter, "token0": t0, "token1": t1, "dec0": dec[t0], "dec1": dec[t1], "token_in": tin})
    if not path_reaches_weth(asset, hops):
        raise K.KyberError(f"route for {asset} does not end at WETH")
    conn.execute("UPDATE rh_assets SET ref_path = %s, ref_pool = %s, ref_kind = %s, updated_at = now() WHERE asset = %s",
                 (json.dumps(hops), hops[0]["pool"], path[0].get("poolType"), asset.lower()))
    return hops


def hop_price(h: dict, sqrt_price_x96: int) -> float:
    """Whole token_out per whole token_in on this hop."""
    p10 = v4.price1_per_0(sqrt_price_x96, h["dec0"], h["dec1"])     # token1 per token0
    return p10 if h["token_in"] == h["token0"] else (1.0 / p10 if p10 > 0 else float("nan"))


SWAP_V3 = abi.event_topic("Swap(address,address,int256,int256,uint160,uint128,int24)").lower()      # Uniswap v3 and Slipstream pools
V4_SWAP_TOPIC0 = v4.TOPIC["Swap"].lower()                   # Swap(bytes32,address,int128,int128,uint160,uint128,int24,uint24)
V4_SWAP_DATA_LEN = 2 + 64 * 6                               # exact hex length of v4 Swap log data (6 ABI words)
MIN_SQRT_PRICE = 4295128739                                 # TickMath.MIN_SQRT_PRICE
MAX_SQRT_PRICE = 1461446703485210103287273052203988822378723970342  # TickMath.MAX_SQRT_PRICE
OUTLIER_MAX_RATIO = 5.0                                     # reject single-block jumps > 5.0x
OUTLIER_MIN_RATIO = 0.2                                     # reject single-block drops < 0.2x
_V3_SLOT0_DATA = "0x" + abi.selector("slot0()").hex()
_V4_GET_SLOT0_SEL = abi.selector("getSlot0(bytes32)").hex()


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


def _read_slot0_sqrt_price(rpc, h: dict) -> int | None:
    """Verify a reference pool's current sqrtPriceX96 on-chain via slot0() (v3) or StateView.getSlot0() (v4)."""
    if rpc is None:
        return None
    try:
        if _is_id(h["pool"]):
            to = config.V4_STATE_VIEW
            pid_hex = h["pool"][2:] if h["pool"].startswith("0x") else h["pool"]
            if len(pid_hex) != 64:
                return None
            data = "0x" + _V4_GET_SLOT0_SEL + pid_hex.lower()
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
        log.warning("rh prices slot0 verification failed for %s/%s: %s", h.get("emitter"), str(h.get("pool"))[:14], str(e)[:160])
        return None
    if not isinstance(raw, str) or not raw.startswith("0x") or len(raw) < 2 + 64:
        return None
    return _decode_sqrt_price_word(raw[2:66])


def _filter_hop_outliers(rpc, h: dict, seq: list[tuple[float, int, int, int]], state: dict, hop_idx: int) -> list[tuple[float, int, int, int]]:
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
        # Outlier jump (> 5.0x or < 0.2x): require >= 2 consistent swaps in separate blocks OR slot0 confirmation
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
            s0_sp = _read_slot0_sqrt_price(rpc, h)
            if s0_sp is not None:
                s0_p = hop_price(h, s0_sp)
                if math.isfinite(s0_p) and s0_p > 0.0:
                    slot0_p = s0_p
        if slot0_p is not None and OUTLIER_MIN_RATIO * slot0_p <= p <= OUTLIER_MAX_RATIO * slot0_p:
            accepted.append((t, blk, li, sp))
            confirmed_p = p
            pending.clear()
            continue
        log.warning("rh prices outlier rejected pool=%s block=%d price=%.6g confirmed=%.6g", h["pool"][:14], blk, p, confirmed_p)
        if not any(ob == blk and abs(op - p) <= 1e-12 * max(1.0, p) for ob, op in pending):
            pending.append((blk, p))
            if len(pending) > 4:
                pending = pending[-4:]
    if pending:
        state[f"pending:{hop_idx}"] = [[b, p] for b, p in pending]
    else:
        state.pop(f"pending:{hop_idx}", None)
    return accepted


def _logs(rpc, addresses, lo: int, hi: int, topics) -> list[dict]:
    from .index import _get_logs
    return _get_logs(rpc, addresses, lo, hi, topics)


def _swap_logs(rpc, h: dict, lo: int, hi: int) -> list[dict]:
    if _is_id(h["pool"]):
        return _logs(rpc, [h["emitter"]], lo, hi, [V4_SWAP_TOPIC0, h["pool"]])
    return _logs(rpc, [h["emitter"]], lo, hi, [SWAP_V3])


def fetch_pool_logs(rpc, pools: dict, lo: int, hi: int) -> dict:
    """Swap logs of every reference pool in ``pools`` (``_hop_key`` → hop) over lo..hi, in as few queries as the venues
    allow: one for all the standalone pool contracts (one address list, one Swap topic) and one per singleton manager
    (explicit V4_SWAP_TOPIC0 and its pool ids as the topic-1 list). 2026-10-07: 69 pools queried one by one made a live pass take 1–3.5 min."""
    out = {k: [] for k in pools}
    plain = sorted({h["emitter"].lower() for h in pools.values() if not _is_id(h["pool"])})
    if plain:
        for g in _logs(rpc, plain, lo, hi, [SWAP_V3]):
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
        for g in _logs(rpc, [em], lo, hi, [V4_SWAP_TOPIC0, sorted(set(ids))]):
            tp = g.get("topics") or []
            if len(tp) < 2 or not isinstance(tp[0], str) or tp[0].lower() != V4_SWAP_TOPIC0:
                continue
            k = (em, tp[1].lower())
            if k in out:
                out[k].append(g)
    return out


def _hop_key(h: dict) -> tuple[str, str]:
    return h["emitter"].lower(), h["pool"].lower()


def scan_asset(conn, rpc, asset: str, hops: list[dict], lo: int, hi: int, state: dict, times, logs_by_hop: dict | None = None,
               *, stable_asset: str | None = None, stable_px_fn=None) -> int:
    """Minute closes of ``asset`` over blocks lo..hi → rh_base_prices. ``state`` carries each hop's last (t, sqrtP) across
    ranges; ``times(blocks) -> {block: ts}`` times the swaps. ``logs_by_hop``: swap logs already fetched per hop
    (``_hop_key``), shared by every asset whose path uses that pool. Returns minutes written."""
    from ..evm.prices import usd_from_native
    per_hop = []
    for i, h in enumerate(hops):
        is_v4 = _is_id(h["pool"])
        pid = h["pool"] if is_v4 else None
        got = logs_by_hop[_hop_key(h)] if logs_by_hop is not None else _swap_logs(rpc, h, lo, hi)
        decoded: list[tuple[int, int, int]] = []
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
                log.warning("rh prices dropped invalid/non-Swap log on %s/%s block %d", h["emitter"], h["pool"][:14], bn)
                continue
            decoded.append((bn, li, sp))
        ts = times(sorted({bn for bn, _, _ in decoded})) if decoded else {}
        seq = sorted((ts[bn], bn, li, sp) for bn, li, sp in decoded if bn in ts)
        seq = _filter_hop_outliers(rpc, h, seq, state, i)
        per_hop.append(seq)
    minutes = sorted({int(t // 60) * 60 for seq in per_hop for t, _, _, _ in seq})
    rows = []
    idx = [0] * len(hops)
    for m in minutes:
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
        if price is not None and math.isfinite(price) and price > 0:
            is_st = bool(stable_asset and asset.lower() == stable_asset.lower())
            spx = None if is_st else (stable_px_fn(end) if stable_px_fn is not None else None)
            p_usd = usd_from_native(price, spx, is_stable=is_st)
            rows.append((asset, m, price, p_usd, n_obs, stale))
    if rows:
        conn.cursor().executemany("INSERT INTO rh_base_prices (asset, ts, price_eth, price_usd, n_obs, stale) VALUES (%s, to_timestamp(%s), %s, %s, %s, %s) "
                                  "ON CONFLICT (asset, ts) DO UPDATE SET price_eth = EXCLUDED.price_eth, price_usd = EXCLUDED.price_usd, n_obs = EXCLUDED.n_obs, stale = EXCLUDED.stale", rows)
    return len(rows)


def base_eth(conn, asset: str | None, ts) -> tuple[float | None, bool]:
    """(ETH per whole unit of ``asset`` at minute ``ts``, stale). ETH itself is 1, and so is WETH (a plain v4 memecoin's pool
    may be quoted in either). The last mark at or before the minute; stale when older than ``STALE_S`` or flagged stale."""
    if asset is None or int(asset, 16) == 0 or asset.lower() == config.RH_WETH.lower():
        return 1.0, False
    r = conn.execute("SELECT ts, price_eth, stale FROM rh_base_prices WHERE asset = %s AND ts <= %s ORDER BY ts DESC LIMIT 1", (asset.lower(), ts)).fetchone()
    if r is None:
        return None, True
    age = (ts - r["ts"]).total_seconds() if hasattr(ts, "tzinfo") else 0.0
    return float(r["price_eth"]), bool(r["stale"]) or age > STALE_S


def run_once(max_ranges: int = 1, rpc=None) -> dict:
    """Advance every traded quote asset's price cursor (``price:<asset>``) toward the index cursor, all in lockstep: each
    round takes the range after the laggard's cursor, fetches every distinct reference pool's swaps in it once (the
    stock paths share USDG → WETH), times them once, and moves every asset whose cursor is inside the range."""
    from . import blocktime
    rpc = rpc or logs_rpc(); out: dict = {}          # the stream's (one connection, a live pass's memory), not a new one per pass
    with transaction() as conn:
        top = conn.execute("SELECT block, detail FROM rh_scan WHERE name = 'rh'").fetchone()
        rows = conn.execute("SELECT DISTINCT a.asset, a.decimals, a.ref_path FROM rh_assets a JOIN rh_pools p ON p.quote_asset = a.asset "
                            "WHERE (p.is_pons OR p.indexed) AND a.class <> 'eth'").fetchall()
    if not top:
        return out
    through = int(top["block"])
    start = int(((top["detail"] or {}).get("start_block")) or config.RH_START_BLOCK or through)      # where the index began
    with transaction() as conn:          # every price cursor in one read: a pass every few seconds cannot afford ~4 queries per asset
        curs = {r["name"]: r for r in conn.execute("SELECT name, block, range_blocks, detail FROM rh_scan WHERE name LIKE 'price:%%'").fetchall()}
    assets = []
    for a in rows:
        c = curs.get(f"price:{a['asset']}")
        stored = (json.loads(a["ref_path"]) if isinstance(a["ref_path"], str) else a["ref_path"]) if a["ref_path"] else None
        if stored and not path_reaches_weth(a["asset"], stored):  # a mark in another unit is worse than none: found again below
            # a path stored before 2026-10-17 can stop at a route's first split (TSLA's ended at USDG: USD read as ETH), and
            # a running install keeps it (the seed never overwrites rh_assets)
            log.warning("rh prices %s: stored reference path does not end at WETH; finding it again", a["asset"])
            stored = None
        if stored and c is not None:                             # the usual case: path known, cursor exists
            assets.append({"asset": a["asset"], "hops": stored, "at": int(c["block"]), "rng": int(c["range_blocks"]), "state": (c["detail"] or {}).get("state", {})})
            continue
        try:
            with transaction() as conn:
                hops = stored or discover(conn, rpc, a["asset"], int(a["decimals"]))     # discover refuses a path short of WETH
                # marks are needed from the first graduation quoted in the asset (a day of history before it for the carry-forward)
                fg = conn.execute("SELECT min(grad_block) AS b FROM rh_tokens WHERE quote_asset = %s AND grad_block IS NOT NULL", (a["asset"],)).fetchone()["b"]
                first = max(start, int(fg) - 800_000) if fg is not None else through
                at, rng = scan.cursor(conn, f"price:{a['asset']}", first - 1)
                r = conn.execute("SELECT detail FROM rh_scan WHERE name = %s", (f"price:{a['asset']}",)).fetchone()
                state = ((r["detail"] or {}) if r else {}).get("state", {})
            assets.append({"asset": a["asset"], "hops": hops, "at": at, "rng": rng, "state": state})
        except Exception as e:
            log.warning("rh prices %s: %s", a["asset"], str(e)[:200])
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
                  if int(g.get("blockTimestamp") or "0x0", 16)}                    # HyperSync logs carry their block's time
            blocks = sorted({int(g["blockNumber"], 16) for got in logs.values() for g in got} - set(ts))
            if blocks:
                ts.update(blocktime.times(rpc, lo, hi, blocks))
            with transaction() as conn:
                from ..evm.prices import make_stable_px_fn, stable_native_px
                st_assets = [r["asset"] for r in conn.execute("SELECT asset FROM rh_assets WHERE class = 'stable' ORDER BY asset").fetchall()]
                st_asset = st_assets[0] if st_assets else None
                st_set = {x.lower() for x in st_assets}
                # Write stablecoin marks before non-stable assets so same-range USD conversions see fresh marks.
                ordered = sorted(group, key=lambda x: (0 if x["asset"].lower() in st_set else 1, x["asset"]))
                spx_cached = make_stable_px_fn(conn, "rh_assets", "rh_base_prices", "price_eth", st_assets)
                for a in ordered:
                    # Secondary stablecoins run uncached so they never freeze a pre-write lookup for non-stable assets.
                    spx_fn = (
                        (lambda t_s: stable_native_px(conn, "rh_assets", "rh_base_prices", "price_eth", t_s, stable_assets=st_assets))
                        if (a["asset"].lower() in st_set and spx_cached is not None)
                        else spx_cached
                    )
                    n = scan_asset(conn, rpc, a["asset"], a["hops"], a["at"] + 1, hi, a["state"], lambda bs: {b: ts[b] for b in bs}, logs,
                                   stable_asset=st_asset, stable_px_fn=spx_fn)
                    a["at"] = hi; a["rng"] = scan.grow(rng)
                    scan.set_cursor(conn, f"price:{a['asset']}", hi, a["rng"], {"state": a["state"]})
                    out[a["asset"]] = out.get(a["asset"], 0) + n
        except Exception as e:
            log.warning("rh prices %s..%s: %s", lo, hi, str(e)[:200])
            for a in group:
                a["rng"] = scan.shrink(a["rng"])
            break
    return out
