"""Generalized EVM Uniswap v4 + Launchpad indexer (works for Montra on Elysium and any future EVM chain)."""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone

from ..db.apilog import record_event
from ..db.connection import transaction
from . import abi, blocktime, scan, v4
from .rpc import EvmChainRpc, logs_rpc
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
MAX_REORG_LOOKBACK = 128
MAX_TIP_HASHES = 64
BLOCK_HASHES_KEEP = 10_000


class DeepReorgError(RuntimeError):
    """Raised when a reorg exceeds MAX_REORG_LOOKBACK and no verified common ancestor is found."""


class ForkMismatchError(RuntimeError):
    """Raised when HyperSync/Prefetch diverges from canonical RPC or canonical RPC lags behind HyperSync."""

IDS_PER_REQUEST = 200
TOKENS_PER_REQUEST = 200
TOKENS_PER_REQUEST_BULK = 5000
IDS_PER_REQUEST_BULK = 5000
LIVE_SPAN_BULK = 20_000
FEE_OBS = 20
FEE_FRAC = "CASE WHEN fee_v = 2 OR fee_frac IS NULL OR fee_frac >= 1 THEN fee_frac ELSE fee_frac / (1 - fee_frac) END"
TRANSFER = abi.event_topic("Transfer(address,address,uint256)")
V4_TOPICS0 = [v4.TOPIC["Initialize"], v4.TOPIC["Swap"], v4.TOPIC["ModifyLiquidity"]]
DECIMALS = 18
STABLES = ("USDG", "USDC", "USDT", "PYUSD", "USDE", "DAI")


def ensure_asset(conn, rpc, spec: EvmChainSpec, asset: str) -> dict:
    """The ``<prefix>assets`` row of a quote asset (decimals, symbol, class), created on first sight."""
    tbl = spec.t("assets")
    asset = asset.lower()
    r = conn.execute(f"SELECT asset, symbol, class, decimals FROM {tbl} WHERE asset = %s", (asset,)).fetchone()
    if r:
        return dict(r)
    if int(asset, 16) == 0:
        row = {"asset": asset, "symbol": spec.market.unit, "class": spec.native_class, "decimals": 18}
    elif asset == spec.wrapped_native():
        row = {"asset": asset, "symbol": "W" + spec.market.unit, "class": spec.native_class, "decimals": 18}
    else:
        dec = abi.decode(["uint8"], bytes.fromhex(rpc.eth_call(asset, "0x" + abi.selector("decimals()").hex())[2:]))[0]
        try:
            sym = abi.decode(["string"], bytes.fromhex(rpc.eth_call(asset, "0x" + abi.selector("symbol()").hex())[2:]))[0]
        except Exception:
            sym = asset[:10]
        s = sym.upper()
        cls = spec.known_quote_classes.get(s.lower())
        if cls is None:
            if s in STABLES:
                cls = "stable"
            elif "BTC" in s:
                cls = "btc"
            elif s in (spec.market.unit.upper(), "W" + spec.market.unit.upper()):
                cls = spec.native_class
            elif s.endswith("3L") or s.endswith("3S"):
                cls = "leveraged" if "leveraged" in spec.asset_classes else "stock"
            else:
                cls = "stock"
        row = {"asset": asset, "symbol": sym, "class": cls, "decimals": int(dec)}
    conn.execute(f"INSERT INTO {tbl} (asset, symbol, class, decimals) VALUES (%(asset)s, %(symbol)s, %(class)s, %(decimals)s) ON CONFLICT (asset) DO NOTHING", row)
    return row


def block_at(rpc, ts: float) -> int:
    lo, hi = 0, rpc.block_number()
    while lo < hi:
        mid = (lo + hi) // 2
        if int(rpc.block(mid)["timestamp"], 16) >= ts:
            hi = mid
        else:
            lo = mid + 1
    return lo


_RANGE_LIMIT_RE = re.compile(r"max(?:imum)?\s+block\s+range[^\d]{0,16}(\d+)", re.IGNORECASE)
_SPLIT_LOG_ERRORS = (
    "exceeds limit",
    "exceeds max",
    "max block range",
    "block range",
    "range too large",
    "-32005",
    "too many",
    "timed out",
    "timeout",
)


def split_log_range(lo: int, hi: int, exc: Exception) -> list[tuple[int, int]] | None:
    """Return smaller inclusive ``(c_lo, c_hi)`` chunks when ``exc`` indicates an oversized ``eth_getLogs`` call."""
    if hi <= lo:
        return None
    msg = str(exc).lower()
    if not any(tok in msg for tok in _SPLIT_LOG_ERRORS):
        return None
    span = hi - lo + 1
    m = _RANGE_LIMIT_RE.search(msg)
    if m:
        cap = int(m.group(1))
        if 0 < cap < span:
            return [(c, min(hi, c + cap - 1)) for c in range(lo, hi + 1, cap)]
    mid = (lo + hi) // 2
    return [(lo, mid), (mid + 1, hi)]


def _get_logs(rpc, addresses, lo: int, hi: int, topics, *, max_span: int | None = None, pause_fn=None):
    if hi < lo:
        return []
    if max_span and max_span > 0 and (hi - lo + 1) > max_span:
        pending = [(c, min(hi, c + max_span - 1)) for c in range(lo, hi + 1, max_span)][::-1]
    else:
        pending = [(lo, hi)]
    out: list[dict] = []
    while pending:
        c_lo, c_hi = pending.pop()
        try:
            chunk = rpc.get_logs_multi(addresses, c_lo, c_hi, topics)
        except Exception as e:
            parts = split_log_range(c_lo, c_hi, e)
            if parts is not None:
                pending.extend(reversed(parts))
                continue
            raise
        out.extend(chunk)
        if not getattr(rpc, "served_last", False):
            if pause_fn is not None:
                pause_fn()
            else:
                scan.pause(getattr(rpc, "spec", None))
    return out


def _order(logs: list[dict]) -> list[dict]:
    return sorted(logs, key=lambda x: (int(x["blockNumber"], 16), int(x["logIndex"], 16)))


def _not_trader(spec: EvmChainSpec) -> set[str]:
    base = {spec.pool_manager(), spec.universal_router(), spec.kyber_router(), spec.permit2(), "0x" + "00" * 20}
    if spec.adapter is not None:
        base.update(a.lower() for a in spec.adapter.launchpad_addresses())
    return base


def traders_from_transfers(transfers: list[dict], swaps: list[dict], tokens: dict[str, str], spec: EvmChainSpec) -> dict[tuple, str]:
    skip = _not_trader(spec); net: dict[tuple, dict[str, int]] = {}
    for t in transfers:
        if not isinstance(t, dict):
            log.warning("traders_from_transfers: skipping non-dict Transfer log")
            continue
        topics = t.get("topics")
        data = t.get("data")
        addr = t.get("address")
        tx = t.get("transactionHash")
        if (not isinstance(addr, str) or not addr or not tx
                or not isinstance(topics, (list, tuple)) or len(topics) < 3
                or not isinstance(topics[1], str) or not isinstance(topics[2], str)
                or len(topics[1]) < 40 or len(topics[2]) < 40
                or not isinstance(data, str) or not data.startswith("0x") or len(data) < 4):
            log.warning("traders_from_transfers: skipping malformed Transfer log tx=%s addr=%s", tx, addr)
            continue
        try:
            v = int(data, 16)
        except ValueError:
            log.warning("traders_from_transfers: skipping non-hex Transfer data tx=%s addr=%s", tx, addr)
            continue
        tok = addr.lower()
        a, b = "0x" + topics[1][-40:].lower(), "0x" + topics[2][-40:].lower()
        d = net.setdefault((tx, tok), {})
        d[a] = d.get(a, 0) - v; d[b] = d.get(b, 0) + v
    out = {}
    for s in swaps:
        tok = tokens[s["pool_id"]]; d = net.get((s["tx_hash"], tok)) or {}
        cands = [(v, a) for a, v in d.items() if a not in skip and a != tok]
        if not cands:
            continue
        v, a = (max(cands) if s["side"] > 0 else min(cands))
        if (s["side"] > 0 and v > 0) or (s["side"] < 0 and v < 0):
            out[(s["tx_hash"], s["pool_id"])] = a
    return out


def fill_timestamps(rpc, events: list[dict], lo: int, hi: int) -> None:
    need = [e for e in events if not e.get("ts")]
    if not need:
        return
    t = blocktime.times(rpc, lo, hi, sorted({e["block"] for e in need}))
    for e in need:
        e["ts"] = t[e["block"]]


def apply_v4(conn, rpc, spec: EvmChainSpec, logs: list[dict], fees: list[dict], pool_ids: list[str] | None = None, *, pause_fn=None, get_logs_fn=None) -> dict:
    """Apply Uniswap v4 PoolManager logs + launchpad fee logs -> ``<prefix>swaps``, ``<prefix>liquidity``, ``<prefix>pools``."""
    p_tbl, a_tbl, s_tbl, l_tbl = spec.t("pools"), spec.t("assets"), spec.t("swaps"), spec.t("liquidity")
    lp_col = spec.lp_col
    has_anti_snipe = spec.chain != "rh"
    sel = "p.pool_id = ANY(%s)" if pool_ids is not None else (f"(p.{lp_col} OR p.indexed)" if spec.chain == "rh" else "p.indexed")
    anti_col = ", p.anti_snipe_end" if has_anti_snipe else ""
    pools = {r["pool_id"]: dict(r) for r in conn.execute(
        f"SELECT p.pool_id, p.token, p.token_is_0, p.quote_asset, p.hook_fee, p.hook_fee_v, p.{lp_col}{anti_col}, "
        f"a.decimals AS qdec FROM {p_tbl} p JOIN {a_tbl} a ON a.asset = p.quote_asset WHERE {sel}",
        (list(pool_ids),) if pool_ids is not None else ()).fetchall()}
    fee_q: dict[tuple, list] = {}
    for f in fees:
        fee_q.setdefault((f["tx_hash"], f["pool_id"]), []).append(f)
    evs = [v4.decode(x) for x in _order(logs)]
    evs = [e for e in evs if e is not None]
    if evs:
        fill_timestamps(rpc, evs, min(e["block"] for e in evs), max(e["block"] for e in evs))
    swaps = [e for e in evs if e and e["event"] == "Swap" and e["pool_id"] in pools]
    for s_ in swaps:
        ti0 = bool(pools[s_["pool_id"]]["token_is_0"]); s_["side"] = 1 if (s_["amount0"] if ti0 else s_["amount1"]) > 0 else -1
    toks = sorted({pools[s_["pool_id"]]["token"] for s_ in swaps})
    transfers = []
    if swaps:
        lo_b, hi_b = min(s_["block"] for s_ in swaps), max(s_["block"] for s_ in swaps)
        per = TOKENS_PER_REQUEST_BULK if hasattr(rpc, "hs") else TOKENS_PER_REQUEST
        max_span = None if hasattr(rpc, "hs") else scan.MAX_RANGE
        for i in range(0, len(toks), per):
            if get_logs_fn is not None:
                transfers += get_logs_fn(rpc, toks[i:i + per], lo_b, hi_b, [TRANSFER])
            else:
                transfers += _get_logs(rpc, toks[i:i + per], lo_b, hi_b, [TRANSFER], max_span=max_span, pause_fn=pause_fn)
    senders = traders_from_transfers(transfers, swaps, {k: v["token"] for k, v in pools.items()}, spec)
    n: dict = {"swaps": 0, "liquidity": 0, "min_ts": None, "max_ts": None}
    last_state: dict[str, dict] = {}
    observed: dict[str, int] = {}
    for e in evs:
        if e is None or e["pool_id"] not in pools:
            continue
        ts_v = e.get("ts")
        if ts_v is not None:
            if n["min_ts"] is None or ts_v < n["min_ts"]:
                n["min_ts"] = ts_v
            if n["max_ts"] is None or ts_v > n["max_ts"]:
                n["max_ts"] = ts_v
        p = pools[e["pool_id"]]
        if e["event"] == "Initialize":
            conn.execute(f"UPDATE {p_tbl} SET sqrt_price_x96 = %s, tick = %s, fee = %s, tick_spacing = %s, hooks = %s, updated_block = %s "
                         "WHERE pool_id = %s AND (updated_block IS NULL OR updated_block <= %s)",
                         (e["sqrt_price_x96"], e["tick"], e["fee"], e["tick_spacing"], e["hooks"], e["block"], e["pool_id"], e["block"]))
        elif e["event"] == "ModifyLiquidity":
            conn.execute(f"INSERT INTO {l_tbl} (block, log_index, tx_hash, ts, pool_id, sender, tick_lower, tick_upper, liquidity_delta, salt) "
                         "VALUES (%s, %s, %s, to_timestamp(%s), %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                         (e["block"], e["log_index"], e["tx_hash"], e["ts"], e["pool_id"], e["sender"], e["tick_lower"], e["tick_upper"], e["liquidity_delta"], e["salt"]))
            n["liquidity"] += 1
        elif e["event"] == "Swap":
            ti0 = bool(p["token_is_0"]); qdec = int(p["qdec"])
            tok_amt, q_amt = (e["amount0"], e["amount1"]) if ti0 else (e["amount1"], e["amount0"])
            side = 1 if tok_amt > 0 else -1
            fq = fee_q.get((e["tx_hash"], e["pool_id"])) or []
            fee_ev = fq.pop(0) if fq else None
            price_q = v4.token_price_in_quote(e["sqrt_price_x96"], ti0, DECIMALS, qdec)
            is_snipe = False
            if p[lp_col] and spec.adapter is not None:
                fee_frac, fee_v, h_fee, h_tax, is_snipe = spec.adapter.swap_fee(p, e, fee_ev, tok_amt, q_amt)
                if fee_ev is not None and not is_snipe and fee_frac is not None:
                    observed[e["pool_id"]] = observed.get(e["pool_id"], 0) + 1
            else:
                fee_frac = float(e.get("fee") or 0) / 1e6; fee_v = 2; h_fee = None; h_tax = None
            resq_q = v4.quote_reserve(e["sqrt_price_x96"], e["liquidity"], ti0, qdec)
            if has_anti_snipe:
                conn.execute(
                    f"INSERT INTO {s_tbl} (block, log_index, tx_hash, block_hash, ts, pool_id, token, trader, side, token_raw, quote_raw, hook_fee_raw, hook_tax_raw, "
                    "sqrt_price_x96, liquidity, tick, price_q, resq_q, fee_frac, fee_v, is_anti_snipe) "
                    "VALUES (%s,%s,%s,%s,to_timestamp(%s),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                    (e["block"], e["log_index"], e["tx_hash"], e["block_hash"], e["ts"], e["pool_id"], p["token"], senders.get((e["tx_hash"], e["pool_id"])),
                     side, abs(tok_amt), abs(q_amt), h_fee, h_tax, e["sqrt_price_x96"], e["liquidity"], e["tick"], price_q, resq_q, fee_frac, fee_v, is_snipe))
            else:
                conn.execute(
                    f"INSERT INTO {s_tbl} (block, log_index, tx_hash, block_hash, ts, pool_id, token, trader, side, token_raw, quote_raw, hook_fee_raw, hook_tax_raw, "
                    "sqrt_price_x96, liquidity, tick, price_q, resq_q, fee_frac, fee_v) "
                    "VALUES (%s,%s,%s,%s,to_timestamp(%s),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                    (e["block"], e["log_index"], e["tx_hash"], e["block_hash"], e["ts"], e["pool_id"], p["token"], senders.get((e["tx_hash"], e["pool_id"])),
                     side, abs(tok_amt), abs(q_amt), h_fee, h_tax, e["sqrt_price_x96"], e["liquidity"], e["tick"], price_q, resq_q, fee_frac, fee_v))
            last_state[e["pool_id"]] = e; n["swaps"] += 1
    for pid, k in observed.items():
        r = conn.execute(f"UPDATE {p_tbl} SET fee_obs = fee_obs + %s WHERE pool_id = %s RETURNING fee_obs, hook_fee", (k, pid)).fetchone()
        if r and r["fee_obs"] >= FEE_OBS and r["hook_fee"] is None:
            if spec.chain == "rh":
                conn.execute(f"UPDATE {p_tbl} SET hook_fee = (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY {FEE_FRAC}) FROM {s_tbl} "
                             "WHERE pool_id = %s AND hook_fee_raw IS NOT NULL AND fee_frac IS NOT NULL), hook_fee_v = 2 WHERE pool_id = %s", (pid, pid))
            else:
                conn.execute(f"UPDATE {p_tbl} SET hook_fee = (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY fee_frac) FROM {s_tbl} "
                             "WHERE pool_id = %s AND NOT is_anti_snipe AND fee_frac IS NOT NULL), hook_fee_v = 2 WHERE pool_id = %s", (pid, pid))
    for pid, e in last_state.items():
        conn.execute(f"UPDATE {p_tbl} SET sqrt_price_x96 = %s, liquidity = %s, tick = %s, updated_block = %s WHERE pool_id = %s "
                     "AND (updated_block IS NULL OR updated_block <= %s)", (e["sqrt_price_x96"], e["liquidity"], e["tick"], e["block"], pid, e["block"]))
    return n


def _backfill_curve(conn, rpc, spec: EvmChainSpec, grad_pids: list[str], upto_block: int) -> dict:
    """Backfill pre-graduation curve swaps/liquidity ONCE for newly graduated launchpad pools (so ungraduated spam
    launches never bloat ``<prefix>swaps`` or slow down ``PoolManager`` queries, while every graduated token still
    gets 100% exact ``<prefix>meta`` curve facts)."""
    if not grad_pids or upto_block < 0:
        return {"swaps": 0, "liquidity": 0, "hook_fees": 0}
    p_tbl = spec.t("pools")
    rows = conn.execute(f"SELECT pool_id, init_block FROM {p_tbl} WHERE pool_id = ANY(%s) AND init_block IS NOT NULL AND init_block <= %s",
                        (list(grad_pids), upto_block)).fetchall()
    if not rows:
        return {"swaps": 0, "liquidity": 0, "hook_fees": 0}
    fee_emitter, fee_topic = spec.adapter.fee_emitter_and_topic()
    tot = {"swaps": 0, "liquidity": 0, "hook_fees": 0}
    max_span = None if hasattr(rpc, "hs") else scan.MAX_RANGE
    for r in rows:
        pid, ib = r["pool_id"], int(r["init_block"])
        v4_logs = _get_logs(rpc, [spec.pool_manager()], ib, upto_block, [V4_TOPICS0, [pid]], max_span=max_span)
        fee_logs = _get_logs(rpc, [fee_emitter], ib, upto_block, [[fee_topic], [pid]], max_span=max_span) if (fee_emitter and fee_topic and v4_logs) else []
        fees = [e for e in (spec.adapter.decode_fee(x) for x in _order(fee_logs)) if e is not None]
        res = apply_v4(conn, rpc, spec, v4_logs, fees, pool_ids=[pid])
        tot["swaps"] += res.get("swaps", 0); tot["liquidity"] += res.get("liquidity", 0); tot["hook_fees"] += len(fees)
    return tot


def step(conn, rpc, spec: EvmChainSpec, lo: int, hi: int, *, pause_fn=None, get_logs_fn=None) -> dict:
    assert spec.adapter is not None, f"{spec.chain} requires a LaunchpadAdapter"
    bulk = hasattr(rpc, "hs")
    lp_col = spec.lp_col
    _gl = (lambda addrs, a, b, tops: get_logs_fn(rpc, addrs, a, b, tops)) if get_logs_fn is not None else (lambda addrs, a, b, tops: _get_logs(rpc, addrs, a, b, tops, pause_fn=pause_fn))
    main = _gl(spec.adapter.launchpad_addresses(), lo, hi, spec.adapter.launchpad_topics())
    evs = [e for e in (spec.adapter.decode_launchpad(x) for x in _order(main)) if e is not None]
    fill_timestamps(rpc, evs, lo, hi)
    n = spec.adapter.apply_launchpad(conn, rpc, evs, spec)
    # One-time pre-graduation curve backfill for pools that graduated in this range (Montra)
    grad_pids = sorted({e["pool_id"] for e in evs if e.get("event") == "Graduated"})
    curve_n = _backfill_curve(conn, rpc, spec, grad_pids, lo - 1) if grad_pids and lo > 0 else {"swaps": 0, "liquidity": 0, "hook_fees": 0}
    p_tbl = spec.t("pools")
    pool_sel = f"{lp_col} OR indexed" if spec.chain == "rh" else "indexed"
    ids = [r["pool_id"] for r in conn.execute(f"SELECT pool_id FROM {p_tbl} WHERE {pool_sel} ORDER BY pool_id").fetchall()]
    v4_logs, fee_logs = [], []
    if ids:
        if bulk and hi - lo + 1 <= LIVE_SPAN_BULK:
            mine = set(ids)
            v4_logs = [g for g in _gl([spec.pool_manager()], lo, hi, [V4_TOPICS0]) if len(g["topics"]) > 1 and g["topics"][1].lower() in mine]
        else:
            per = IDS_PER_REQUEST_BULK if bulk else IDS_PER_REQUEST
            for i in range(0, len(ids), per):
                v4_logs += _gl([spec.pool_manager()], lo, hi, [V4_TOPICS0, ids[i:i + per]])
    fee_emitter, fee_topic = spec.adapter.fee_emitter_and_topic()
    if fee_emitter and fee_topic:
        if spec.chain == "rh":
            need = [r["pool_id"] for r in conn.execute(f"SELECT pool_id FROM {p_tbl} WHERE {lp_col} AND hook_fee IS NULL ORDER BY pool_id").fetchall()]
            per = IDS_PER_REQUEST_BULK if bulk else IDS_PER_REQUEST
            for i in range(0, len(need), per):
                fee_logs += _gl([fee_emitter], lo, hi, [[fee_topic], need[i:i + per]])
        elif v4_logs:
            swapped_pids = sorted({g["topics"][1].lower() for g in v4_logs if len(g.get("topics") or []) > 1 and g["topics"][0].lower() == v4.TOPIC["Swap"]})
            if swapped_pids:
                if bulk and hi - lo + 1 <= LIVE_SPAN_BULK:
                    want = set(swapped_pids)
                    fee_logs = [g for g in _gl([fee_emitter], lo, hi, [[fee_topic]]) if len(g["topics"]) > 1 and g["topics"][1].lower() in want]
                else:
                    per = IDS_PER_REQUEST_BULK if bulk else IDS_PER_REQUEST
                    for i in range(0, len(swapped_pids), per):
                        fee_logs += _gl([fee_emitter], lo, hi, [[fee_topic], swapped_pids[i:i + per]])
    fees = [e for e in (spec.adapter.decode_fee(x) for x in _order(fee_logs)) if e is not None]
    v4_n = apply_v4(conn, rpc, spec, v4_logs, fees, pause_fn=pause_fn, get_logs_fn=get_logs_fn)
    n["swaps"] = v4_n.get("swaps", 0) + curve_n["swaps"]
    n["liquidity"] = v4_n.get("liquidity", 0) + curve_n["liquidity"]
    n["hook_fees"] = len(fees) + curve_n["hook_fees"]
    return n


def start_block(rpc, spec: EvmChainSpec) -> int:
    sb = spec.start_block()
    if sb:
        return sb
    return block_at(rpc, datetime.fromisoformat(spec.start_day()).replace(tzinfo=timezone.utc).timestamp())


def _prune_tip_hashes(th: dict[str, str]) -> dict[str, str]:
    if len(th) <= MAX_TIP_HASHES:
        return th
    keep = set(sorted(th, key=int)[-MAX_TIP_HASHES:])
    return {k: v for k, v in th.items() if k in keep}


def _invalidate_prefetch(rpc) -> bool:
    """Invalidate any buffered Prefetch wrapper so orphaned/divergent logs are never consumed."""
    if rpc is None:
        return False
    inv = getattr(rpc, "invalidate", None)
    if callable(inv):
        inv()
        return True
    if hasattr(rpc, "_blocks") and hasattr(rpc, "logs") and hasattr(rpc, "sels"):
        rpc.logs = []
        if hasattr(rpc, "times"):
            rpc.times = {}
        rpc._blocks = {}
        rpc.sels = []
        if hasattr(rpc, "lo") and hasattr(rpc, "hi"):
            rpc.hi = rpc.lo - 1
        rpc.invalidated = True
        return True
    return False


def _cap_prefetch(rpc, max_block: int) -> bool:
    """Cap a buffered Prefetch wrapper strictly to ``<= max_block`` (canonical RPC tip)."""
    if rpc is None:
        return False
    cap_fn = getattr(rpc, "cap_to", None)
    if callable(cap_fn):
        cap_fn(max_block)
        return True
    if hasattr(rpc, "_blocks") and hasattr(rpc, "logs") and hasattr(rpc, "hi"):
        cap = int(max_block)
        if cap < rpc.hi:
            rpc.hi = cap
            rpc.logs = [g for g in rpc.logs if int(g["blockNumber"], 16) <= cap]
            if hasattr(rpc, "times") and isinstance(rpc.times, dict):
                rpc.times = {b: t for b, t in rpc.times.items() if b <= cap}
            if isinstance(rpc._blocks, dict):
                rpc._blocks = {b: h for b, h in rpc._blocks.items() if b <= cap}
        return True
    return False


def _canonical_block_header(rpc, n: int) -> dict | None:
    """Block header ``n`` directly from canonical RPC (never from Prefetch._blocks)."""
    raw_rpc = getattr(rpc, "_rpc", rpc)
    blk_src = getattr(raw_rpc, "blocks", None)
    if blk_src is not None and blk_src is not raw_rpc:
        try:
            hb = blk_src.block(n)
            if isinstance(hb, dict) and hb.get("hash"):
                return hb
        except Exception as e:
            log.warning("canonical blocks endpoint failed for block %d (%s); falling back to primary rpc", n, str(e)[:120])
    return raw_rpc.block(n)


def _canonical_tip(rpc) -> int | None:
    """Canonical RPC block height (bypassing Prefetch), or None only if mock RPC lacks ``block_number``."""
    raw_rpc = getattr(rpc, "_rpc", rpc)
    blk_src = getattr(raw_rpc, "blocks", None)
    if blk_src is not None and blk_src is not raw_rpc and callable(getattr(blk_src, "block_number", None)):
        try:
            return int(blk_src.block_number())
        except Exception as e:
            log.warning("canonical blocks endpoint block_number() failed (%s); falling back to primary rpc", str(e)[:120])
    bn = getattr(raw_rpc, "block_number", None)
    if callable(bn):
        return int(bn())
    return None


def _block_header(rpc, n: int) -> dict | None:
    """Block header ``n`` carrying ``hash``/``parentHash``. Serves from ``Prefetch._blocks`` in memory when present
    and not invalidated (zero RPC calls); never returns a timestamp-only Prefetch stub lacking ``hash``."""
    if not getattr(rpc, "invalidated", False):
        cached = getattr(rpc, "_blocks", None)
        if isinstance(cached, dict) and n in cached:
            hb = cached[n]
            if isinstance(hb, dict) and hb.get("hash"):
                return hb
    return _canonical_block_header(rpc, n)


def record_block_hashes(conn, rpc, bh_tbl: str, lo: int, hi: int, detail: dict | None = None) -> None:
    """Verify parent-hash continuity for blocks ``lo..hi`` and persist ``(block, hash, parent_hash)`` into ``bh_tbl``."""
    if hi < lo or not bh_tbl:
        return
    headers: dict[int, dict] = {}
    if not getattr(rpc, "invalidated", False):
        cached = getattr(rpc, "_blocks", None)
        if isinstance(cached, dict):
            for b, hb in cached.items():
                if lo <= b <= hi and isinstance(hb, dict) and hb.get("hash"):
                    headers[int(b)] = hb
    for b in sorted({lo, hi}):
        if b not in headers:
            try:
                hb = _block_header(rpc, b)
            except Exception as e:
                log.warning("record_block_hashes: header read failed at block %d: %s", b, str(e)[:160])
                hb = None
            if isinstance(hb, dict) and hb.get("hash"):
                headers[b] = hb
    if not headers:
        return
    # Verify continuity against stored block hash at lo - 1
    prev_hash = None
    if lo > 0:
        r = conn.execute(f"SELECT hash FROM {bh_tbl} WHERE block = %s", (lo - 1,)).fetchone()
        if r and r["hash"]:
            prev_hash = str(r["hash"]).lower()
        elif isinstance(detail, dict):
            th = detail.get("tip_hashes") or {}
            if str(lo - 1) in th:
                prev_hash = str(th[str(lo - 1)]).lower()
            elif detail.get("tip_block") == lo - 1 and detail.get("tip_hash"):
                prev_hash = str(detail["tip_hash"]).lower()
    if prev_hash is not None and lo in headers:
        ph = headers[lo].get("parentHash")
        if isinstance(ph, str) and ph and ph.lower() != prev_hash:
            _invalidate_prefetch(rpc)
            raise ForkMismatchError(
                f"parentHash discontinuity at block {lo}: got {ph.lower()}, expected stored hash {prev_hash} of block {lo - 1}"
            )
    # Verify continuity across consecutive headers inside lo..hi
    sorted_bs = sorted(headers)
    for b in sorted_bs:
        if (b - 1) in headers:
            ph = headers[b].get("parentHash")
            prev_h = headers[b - 1].get("hash")
            if isinstance(ph, str) and ph and isinstance(prev_h, str) and prev_h and ph.lower() != prev_h.lower():
                _invalidate_prefetch(rpc)
                raise ForkMismatchError(
                    f"parentHash discontinuity inside batch at block {b}: got {ph.lower()}, expected {prev_h.lower()}"
                )
    rows = [
        (b, str(headers[b]["hash"]).lower(), str(headers[b].get("parentHash") or "").lower())
        for b in sorted_bs
        if headers[b].get("hash") and headers[b].get("parentHash")
    ]
    if rows:
        conn.cursor().executemany(
            f"INSERT INTO {bh_tbl} (block, hash, parent_hash) VALUES (%s, %s, %s) "
            "ON CONFLICT (block) DO UPDATE SET hash = EXCLUDED.hash, parent_hash = EXCLUDED.parent_hash, ts = now()",
            rows,
        )
        if hi > BLOCK_HASHES_KEEP:
            conn.execute(f"DELETE FROM {bh_tbl} WHERE block < %s", (hi - BLOCK_HASHES_KEEP,))


def reorg_check(conn, rpc, *, scan_tbl: str, swaps_tbl: str, liq_tbl: str, minutes_tbl: str, minutes_cursor: str,
                at: int, detail: dict | None, chain: str,
                block_hashes_tbl: str | None = None, pools_tbl: str | None = None,
                tokens_tbl: str | None = None, insiders_tbl: str | None = None,
                base_prices_tbl: str | None = None) -> tuple[int, dict] | None:
    """Verify rolling ``block_hash`` / ``parentHash`` continuity at ``at`` against canonical RPC and ``{p}block_hashes``.

    Never returns ``None`` ("no reorg") when canonical RPC lags behind HyperSync/Prefetch or diverges on a fork.
    On confirmed reorg: immediately invalidates Prefetch, evicts ``blocktime._CACHE`` entries >= R, rolls back all
    affected tables (swaps, liquidity, block_hashes, pools, tokens, minutes, base_prices, price:* cursors) cleanly from
    canonical blocks < R. Raises ``DeepReorgError`` on reorgs exceeding ``MAX_REORG_LOOKBACK`` instead of sealing orphans.
    """
    if at < 0:
        return None
    prefix = scan_tbl[:-4] if scan_tbl.endswith("scan") else ""
    bh_tbl = block_hashes_tbl or (f"{prefix}block_hashes" if prefix else None)
    p_tbl = pools_tbl or (f"{prefix}pools" if prefix else None)
    t_tbl = tokens_tbl or (f"{prefix}tokens" if prefix else None)
    i_tbl = insiders_tbl or (f"{prefix}insiders" if prefix else None)
    bp_tbl = base_prices_tbl or (f"{prefix}base_prices" if prefix else None)

    det = dict(detail or {})
    tip_hashes: dict[str, str] = {str(k): str(v).lower() for k, v in (det.get("tip_hashes") or {}).items()}
    tip_hash = det.get("tip_hash")
    tip_block = det.get("tip_block")
    if tip_block is not None:
        if int(tip_block) != at:
            tip_hash = tip_hashes.get(str(at))
    elif tip_hashes and str(at) not in tip_hashes:
        # Legacy cursor row where block advanced past tip_hash (e.g. timestamp-only Prefetch stub): never false-reorg.
        return None
    if (not isinstance(tip_hash, str) or not tip_hash) and bh_tbl:
        r = conn.execute(f"SELECT hash FROM {bh_tbl} WHERE block = %s", (at,)).fetchone()
        if r and r["hash"]:
            tip_hash = str(r["hash"]).lower()
    if not isinstance(tip_hash, str) or not tip_hash:
        return None
    tip_lo = tip_hash.lower()

    # Verify stored parent-hash continuity between at - 1 and at in {p}block_hashes
    internal_break = False
    if bh_tbl and at > 0:
        bh_rows = {
            int(r["block"]): (str(r["hash"]).lower(), str(r["parent_hash"]).lower())
            for r in conn.execute(f"SELECT block, hash, parent_hash FROM {bh_tbl} WHERE block IN (%s, %s)", (at - 1, at)).fetchall()
        }
        if at in bh_rows and (at - 1) in bh_rows and bh_rows[at][1] != bh_rows[at - 1][0]:
            log.warning("%s stored block_hashes parent_hash break at block %d", chain, at)
            internal_break = True

    cached = None if getattr(rpc, "invalidated", False) else getattr(rpc, "_blocks", None)
    has_cached = isinstance(cached, dict) and bool(cached)
    need_rollback = False

    if has_cached:
        # Verify internal parentHash continuity across every consecutive block in Prefetch._blocks
        sorted_cb = sorted(cached)
        for b in sorted_cb:
            if (b - 1) in cached:
                cur_ph = cached[b].get("parentHash") if isinstance(cached[b], dict) else None
                prev_h = cached[b - 1].get("hash") if isinstance(cached[b - 1], dict) else None
                if isinstance(cur_ph, str) and cur_ph and isinstance(prev_h, str) and prev_h and cur_ph.lower() != prev_h.lower():
                    _invalidate_prefetch(rpc)
                    raise ForkMismatchError(f"{chain}: Prefetch internal parentHash break at block {b}")

        hs_tip = max(sorted_cb)
        rpc_tip = _canonical_tip(rpc)
        if rpc_tip is not None and rpc_tip < hs_tip:
            # Canonical RPC lags behind HyperSync: NEVER return None ("no reorg")!
            if rpc_tip >= at:
                blk_at = _canonical_block_header(rpc, at)
                if isinstance(blk_at, dict) and blk_at.get("hash") and str(blk_at["hash"]).lower() != tip_lo:
                    need_rollback = True
                else:
                    _invalidate_prefetch(rpc)
                    raise ForkMismatchError(
                        f"{chain}: canonical RPC tip ({rpc_tip}) lags HyperSync ({hs_tip}); refusing unconfirmed blocks"
                    )
            else:
                _invalidate_prefetch(rpc)
                raise ForkMismatchError(
                    f"{chain}: canonical RPC tip ({rpc_tip}) lags behind cursor ({at}) and HyperSync ({hs_tip})"
                )

    if not need_rollback:
        if has_cached and (at + 1) in cached and not internal_break:
            blk_next = cached[at + 1]
            ph = blk_next.get("parentHash") if isinstance(blk_next, dict) else None
            if isinstance(ph, str) and ph:
                if ph.lower() == tip_lo:
                    rpc_tip = _canonical_tip(rpc)
                    if rpc_tip is not None:
                        hs_tip = max(cached)
                        hs_hdr = cached.get(hs_tip)
                        hs_hash = str(hs_hdr["hash"]).lower() if isinstance(hs_hdr, dict) and hs_hdr.get("hash") else None
                        if hs_hash is not None:
                            canon_tip_blk = _canonical_block_header(rpc, hs_tip)
                            if not isinstance(canon_tip_blk, dict) or not canon_tip_blk.get("hash"):
                                _invalidate_prefetch(rpc)
                                raise ForkMismatchError(f"{chain}: canonical RPC missing block {hs_tip}")
                            if str(canon_tip_blk["hash"]).lower() != hs_hash:
                                blk_at = _canonical_block_header(rpc, at)
                                if not isinstance(blk_at, dict) or not blk_at.get("hash") or str(blk_at["hash"]).lower() != tip_lo:
                                    need_rollback = True
                                else:
                                    _invalidate_prefetch(rpc)
                                    raise ForkMismatchError(
                                        f"{chain}: Prefetch tip {hs_tip} hash {hs_hash} != canonical {str(canon_tip_blk['hash']).lower()}"
                                    )
                    if not need_rollback:
                        return None
                else:
                    # Prefetch's block at + 1 does NOT link to tip_lo: always confirm against canonical RPC!
                    blk_at = _canonical_block_header(rpc, at)
                    if not isinstance(blk_at, dict) or not blk_at.get("hash"):
                        _invalidate_prefetch(rpc)
                        raise ForkMismatchError(
                            f"{chain}: canonical RPC missing block {at} while Prefetch parentHash mismatches {tip_lo}"
                        )
                    if str(blk_at["hash"]).lower() != tip_lo:
                        need_rollback = True
                    else:
                        # Canonical RPC still agrees with tip_lo at `at`, yet Prefetch's `at + 1` builds on another fork
                        # (whether RPC lags at `at` or disagrees with HyperSync). NEVER return None!
                        _invalidate_prefetch(rpc)
                        raise ForkMismatchError(
                            f"{chain}: Prefetch block {at + 1} parentHash {ph.lower()} != canonical tip {tip_lo}"
                        )
            else:
                blk_at = _canonical_block_header(rpc, at)
                if not isinstance(blk_at, dict) or not blk_at.get("hash"):
                    _invalidate_prefetch(rpc)
                    raise ForkMismatchError(f"{chain}: canonical RPC missing block {at}")
                if str(blk_at["hash"]).lower() == tip_lo:
                    return None
                need_rollback = True
        else:
            blk_at = _canonical_block_header(rpc, at)
            if not isinstance(blk_at, dict) or not blk_at.get("hash"):
                _invalidate_prefetch(rpc)
                raise ForkMismatchError(f"{chain}: canonical RPC missing tip block {at}")
            at_ok = str(blk_at["hash"]).lower() == tip_lo
            if at_ok and not internal_break:
                blk_next = _canonical_block_header(rpc, at + 1)
                if isinstance(blk_next, dict) and blk_next.get("parentHash") and str(blk_next["parentHash"]).lower() != tip_lo:
                    need_rollback = True
                else:
                    return None
            else:
                need_rollback = True

    # ---- Confirmed reorg: invalidate buffered Prefetch immediately before any rollback work
    _invalidate_prefetch(rpc)

    tip_hashes[str(at)] = tip_lo
    lo_search = max(0, at - MAX_REORG_LOOKBACK)
    bh_map: dict[int, str] = {}
    if bh_tbl:
        for r in conn.execute(f"SELECT block, hash FROM {bh_tbl} WHERE block >= %s AND block <= %s", (lo_search, at)).fetchall():
            bh_map[int(r["block"])] = str(r["hash"]).lower()

    fork_block: int | None = None
    for b in range(at, lo_search - 1, -1):
        known = tip_hashes.get(str(b)) or bh_map.get(b)
        if not known:
            r = conn.execute(f"SELECT block_hash FROM {swaps_tbl} WHERE block = %s AND block_hash IS NOT NULL LIMIT 1", (b,)).fetchone()
            known = r["block_hash"].lower() if r and r["block_hash"] else None
        if not known:
            continue
        cb = _canonical_block_header(rpc, b)
        if isinstance(cb, dict) and cb.get("hash") and str(cb["hash"]).lower() == known:
            fork_block = b
            break

    if fork_block is None:
        msg = f"{chain} deep reorg (> {MAX_REORG_LOOKBACK} blocks) detected at block {at}: no verified common ancestor within lookback; halting indexer"
        log.critical(msg)
        record_event("critical", f"{chain}_index", msg, {"at": at, "max_lookback": MAX_REORG_LOOKBACK, "tip_hash": tip_lo})
        raise DeepReorgError(msg)

    reorg_from = fork_block + 1
    # Purge stale in-memory blocktime caches at or after the reorg block R = fork_block + 1
    blocktime.evict_from(reorg_from, rpc)
    if chain == "rh":
        from ..rh import blocktime as rh_blocktime
        rh_blocktime.evict_from(reorg_from, rpc)

    fb = _canonical_block_header(rpc, fork_block) if fork_block >= 0 else None

    # Compute minute rewind watermark BEFORE deleting orphaned rows (covers 0-swap blocks via canonical fork_block ts!)
    ts_cands: list[int] = []
    min_ts_row = conn.execute(f"SELECT min(ts) AS t FROM {swaps_tbl} WHERE block > %s", (fork_block,)).fetchone()
    if min_ts_row and min_ts_row["t"] is not None:
        ts_cands.append(int(min_ts_row["t"].timestamp()))
    min_lq_row = conn.execute(f"SELECT min(ts) AS t FROM {liq_tbl} WHERE block > %s", (fork_block,)).fetchone()
    if min_lq_row and min_lq_row["t"] is not None:
        ts_cands.append(int(min_lq_row["t"].timestamp()))
    if isinstance(fb, dict) and fb.get("timestamp"):
        try:
            ts_cands.append(int(fb["timestamp"], 16))
        except ValueError:
            pass
    if not ts_cands:
        max_canon = conn.execute(f"SELECT max(ts) AS t FROM {swaps_tbl} WHERE block <= %s", (fork_block,)).fetchone()
        if max_canon and max_canon["t"] is not None:
            ts_cands.append(int(max_canon["t"].timestamp()))
    rewind_m = (min(ts_cands) // 60) * 60 if ts_cands else None

    # Identify pools mutated at block > fork_block before deleting swaps
    affected_pids: set[str] = {
        r["pool_id"] for r in conn.execute(f"SELECT DISTINCT pool_id FROM {swaps_tbl} WHERE block > %s", (fork_block,)).fetchall()
    }
    if p_tbl:
        affected_pids.update(
            r["pool_id"] for r in conn.execute(f"SELECT pool_id FROM {p_tbl} WHERE updated_block > %s", (fork_block,)).fetchall()
        )

    n_sw = conn.execute(f"DELETE FROM {swaps_tbl} WHERE block > %s", (fork_block,)).rowcount
    n_lq = conn.execute(f"DELETE FROM {liq_tbl} WHERE block > %s", (fork_block,)).rowcount
    if bh_tbl:
        conn.execute(f"DELETE FROM {bh_tbl} WHERE block > %s", (fork_block,))
    if chain == "rh":
        conn.execute("DELETE FROM rh_curve_trades WHERE block > %s", (fork_block,))

    # Reset/recompute affected pools (updated_block, fee_obs, sqrt_price_x96, liquidity, tick, hook_fee) from canonical blocks <= fork_block
    deleted_pids: list[str] = []
    if p_tbl:
        deleted_pids = [
            r["pool_id"]
            for r in conn.execute(f"DELETE FROM {p_tbl} WHERE init_block > %s RETURNING pool_id", (fork_block,)).fetchall()
        ]
        affected_pids.difference_update(deleted_pids)
        is_rh = (chain == "rh")
        fee_filter = (
            "hook_fee_raw IS NOT NULL AND fee_frac IS NOT NULL"
            if is_rh
            else "hook_fee_raw IS NOT NULL AND NOT is_anti_snipe AND fee_frac IS NOT NULL"
        )
        for pid in sorted(affected_pids):
            last_sw = conn.execute(
                f"SELECT block, sqrt_price_x96, liquidity, tick FROM {swaps_tbl} "
                "WHERE pool_id = %s AND block <= %s ORDER BY block DESC, log_index DESC LIMIT 1",
                (pid, fork_block),
            ).fetchone()
            canon_obs = int(conn.execute(
                f"SELECT count(*) AS n FROM {swaps_tbl} WHERE pool_id = %s AND block <= %s AND {fee_filter}",
                (pid, fork_block),
            ).fetchone()["n"])
            if last_sw is not None:
                conn.execute(
                    f"UPDATE {p_tbl} SET sqrt_price_x96 = %s, liquidity = %s, tick = %s, updated_block = %s, fee_obs = %s WHERE pool_id = %s",
                    (last_sw["sqrt_price_x96"], last_sw["liquidity"], last_sw["tick"], last_sw["block"], canon_obs, pid),
                )
                if canon_obs >= FEE_OBS:
                    if is_rh:
                        from ..rh.index import FEE_FRAC as RH_FEE_FRAC
                        conn.execute(
                            f"UPDATE {p_tbl} SET hook_fee = (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY {RH_FEE_FRAC}) "
                            f"FROM {swaps_tbl} WHERE pool_id = %s AND block <= %s AND {fee_filter}), hook_fee_v = 2 "
                            "WHERE pool_id = %s AND is_pons",
                            (pid, fork_block, pid),
                        )
                    else:
                        conn.execute(
                            f"UPDATE {p_tbl} SET hook_fee = (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY fee_frac) "
                            f"FROM {swaps_tbl} WHERE pool_id = %s AND block <= %s AND {fee_filter}), hook_fee_v = 2 "
                            "WHERE pool_id = %s AND is_launchpad",
                            (pid, fork_block, pid),
                        )
                elif is_rh:
                    conn.execute(f"UPDATE {p_tbl} SET hook_fee = NULL, hook_fee_v = NULL WHERE pool_id = %s AND is_pons", (pid,))
                else:
                    conn.execute(f"UPDATE {p_tbl} SET hook_fee = NULL, hook_fee_v = NULL WHERE pool_id = %s AND is_launchpad", (pid,))
            else:
                conn.execute(
                    f"UPDATE {p_tbl} SET updated_block = CASE WHEN init_block IS NOT NULL AND init_block <= %s THEN init_block ELSE NULL END, "
                    "liquidity = NULL, fee_obs = 0 WHERE pool_id = %s",
                    (fork_block, pid),
                )
                if is_rh:
                    conn.execute(f"UPDATE {p_tbl} SET hook_fee = NULL, hook_fee_v = NULL WHERE pool_id = %s AND is_pons", (pid,))
                else:
                    conn.execute(f"UPDATE {p_tbl} SET hook_fee = NULL, hook_fee_v = NULL WHERE pool_id = %s AND is_launchpad", (pid,))

    # Reset/delete orphaned tokens, meta, v4_keys, v4_tokens, and evict in-memory v4_universe pools
    m_tbl = f"{prefix}meta" if prefix else None
    vk_tbl = f"{prefix}v4_keys" if prefix else None
    vt_tbl = f"{prefix}v4_tokens" if prefix else None
    orphan_toks: list[str] = []
    ungrad_toks: list[str] = []
    orphan_v4_toks: list[str] = []
    deleted_v4_pids: list[str] = []
    if t_tbl:
        orphan_toks = [r["token"] for r in conn.execute(f"SELECT token FROM {t_tbl} WHERE launch_block > %s", (fork_block,)).fetchall()]
        ungrad_toks = [r["token"] for r in conn.execute(f"SELECT token FROM {t_tbl} WHERE grad_block > %s", (fork_block,)).fetchall()]
        if orphan_toks and i_tbl:
            conn.execute(f"DELETE FROM {i_tbl} WHERE mint = ANY(%s)", (orphan_toks,))
        if orphan_toks:
            conn.execute(f"DELETE FROM {t_tbl} WHERE launch_block > %s", (fork_block,))
        if chain == "ely":
            # Montra launches its v4 pool at TokenLaunched (init_block) and graduates in-place at grad_block:
            # when init_block <= fork_block < grad_block, preserve ely_tokens.pool_id so a re-emitted Graduated
            # event still matches, and reset ely_pools.indexed = false (excluding grad_from_birth pools).
            ungrad_pids: list[str] = []
            if p_tbl:
                ungrad_pids = [
                    r["pool_id"]
                    for r in conn.execute(
                        f"SELECT t.pool_id FROM {t_tbl} t JOIN {p_tbl} p ON p.pool_id = t.pool_id "
                        "WHERE t.grad_block > %s AND p.init_block IS NOT NULL AND p.init_block <= %s "
                        "AND (t.launch_block IS NULL OR t.grad_block > t.launch_block)",
                        (fork_block, fork_block),
                    ).fetchall()
                    if r["pool_id"]
                ]
            conn.execute(
                f"UPDATE {t_tbl} SET status = 'curve', graduated_at = NULL, grad_block = NULL, "
                "grad_position_id = NULL, grad_quote_raw = NULL, grad_token_raw = NULL, "
                "curve_until = CASE WHEN curve_until > %s THEN NULL ELSE curve_until END, updated_at = now() "
                "WHERE grad_block > %s",
                (fork_block, fork_block),
            )
            if ungrad_pids and p_tbl:
                conn.execute(
                    f"UPDATE {p_tbl} SET indexed = false WHERE pool_id = ANY(%s) AND is_launchpad",
                    (ungrad_pids,),
                )
        else:
            conn.execute(
                f"UPDATE {t_tbl} SET status = 'curve', graduated_at = NULL, grad_block = NULL, pool_id = NULL, "
                "grad_position_id = NULL, grad_quote_raw = NULL, grad_token_raw = NULL, "
                "curve_until = CASE WHEN curve_until > %s THEN NULL ELSE curve_until END, updated_at = now() "
                "WHERE grad_block > %s",
                (fork_block, fork_block),
            )
        if deleted_pids:
            conn.execute(
                f"UPDATE {t_tbl} SET pool_id = NULL, status = CASE WHEN grad_block IS NULL OR grad_block > %s THEN 'curve' ELSE status END, "
                "updated_at = now() WHERE pool_id = ANY(%s)",
                (fork_block, deleted_pids),
            )
        conn.execute(
            f"UPDATE {t_tbl} SET curve_through = %s, curve_indexed = false, updated_at = now() WHERE curve_through > %s",
            (fork_block, fork_block),
        )
    if vk_tbl:
        deleted_v4_pids = [
            r["pool_id"]
            for r in conn.execute(f"DELETE FROM {vk_tbl} WHERE init_block > %s RETURNING pool_id", (fork_block,)).fetchall()
        ]
    if vt_tbl:
        orphan_v4_toks = [
            r["token"]
            for r in conn.execute(f"DELETE FROM {vt_tbl} WHERE first_block > %s RETURNING token", (fork_block,)).fetchall()
        ]
        if orphan_v4_toks and i_tbl:
            conn.execute(f"DELETE FROM {i_tbl} WHERE mint = ANY(%s)", (orphan_v4_toks,))
    stale_meta_mints = sorted(set(orphan_toks) | set(ungrad_toks) | set(orphan_v4_toks))
    if stale_meta_mints and m_tbl:
        conn.execute(f"DELETE FROM {m_tbl} WHERE mint = ANY(%s)", (stale_meta_mints,))
    evict_all = list(dict.fromkeys(deleted_pids + deleted_v4_pids))
    if evict_all:
        from . import v4_universe
        v4_universe.evict_pools(chain, evict_all)

    # Rewind minutes (including 0-swap minutes), base_prices, and price:* cursors
    if rewind_m is not None:
        conn.execute(f"DELETE FROM {minutes_tbl} WHERE ts >= to_timestamp(%s)", (rewind_m,))
        ms = conn.execute(f"SELECT detail FROM {scan_tbl} WHERE name = %s", (minutes_cursor,)).fetchone()
        cur_through = int(((ms["detail"] or {}) if ms else {}).get("through") or 0)
        if cur_through > rewind_m:
            conn.execute(f"UPDATE {scan_tbl} SET detail = %s::jsonb, updated_at = now() WHERE name = %s",
                         (json.dumps({"through": rewind_m}), minutes_cursor))
        if bp_tbl:
            conn.execute(f"DELETE FROM {bp_tbl} WHERE ts >= to_timestamp(%s)", (rewind_m,))

    for pr in conn.execute(f"SELECT name, detail FROM {scan_tbl} WHERE name LIKE 'price:%%' AND block > %s", (fork_block,)).fetchall():
        pdet = dict(pr["detail"] or {})
        pstate = dict(pdet.get("state") or {})
        for k in list(pstate):
            if k.startswith("pending:"):
                pstate.pop(k, None)
            elif rewind_m is not None and isinstance(pstate[k], (list, tuple)) and len(pstate[k]) >= 1:
                try:
                    if float(pstate[k][0]) >= rewind_m:
                        pstate.pop(k, None)
                except (TypeError, ValueError):
                    pstate.pop(k, None)
            elif rewind_m is None:
                pstate.pop(k, None)
        pdet["state"] = pstate
        conn.execute(
            f"UPDATE {scan_tbl} SET block = %s, detail = %s::jsonb, updated_at = now() WHERE name = %s",
            (fork_block, json.dumps(pdet), pr["name"]),
        )

    kept = {k: v for k, v in tip_hashes.items() if int(k) <= fork_block}
    new_tip = None
    if fork_block >= 0 and isinstance(fb, dict) and fb.get("hash"):
        new_tip = str(fb["hash"]).lower()
        kept[str(fork_block)] = new_tip
    det["tip_hash"] = new_tip
    if new_tip is not None:
        det["tip_block"] = int(fork_block)
    else:
        det.pop("tip_block", None)
    det["tip_hashes"] = _prune_tip_hashes(kept)
    log.warning("%s reorg detected at block %d (fork=%d): dropped %d swaps, %d liq", chain, at, fork_block, n_sw, n_lq)
    record_event("warning", f"{chain}_index", f"reorg detected at block {at}; rewound to {fork_block}",
                 {"at": at, "fork_block": fork_block, "dropped_swaps": n_sw, "dropped_liquidity": n_lq})
    return fork_block, det


def _record_tip(rpc, hi: int, detail: dict | None) -> dict:
    det = dict(detail or {})
    th = _prune_tip_hashes({str(k): str(v).lower() for k, v in (det.get("tip_hashes") or {}).items()})
    try:
        hb = _block_header(rpc, hi)
    except Exception:
        hb = None
    if isinstance(hb, dict) and hb.get("hash"):
        h = str(hb["hash"]).lower()
        det["tip_block"] = int(hi)
        det["tip_hash"] = h
        th[str(hi)] = h
        det["tip_hashes"] = _prune_tip_hashes(th)
    else:
        # Never retain a prior block's tip_hash after advancing the cursor to hi.
        det["tip_hash"] = None
        det.pop("tip_block", None)
        det["tip_hashes"] = th
    return det


def run_once(spec: EvmChainSpec, rpc: EvmChainRpc | None = None, *, head_margin: int | None = None, max_ranges: int = 1, head: int | None = None,
             grow_fn=None, pause_fn=None) -> dict:
    rpc = rpc or logs_rpc(spec)
    margin = spec.confirmations() if head_margin is None else head_margin
    rpc_tip = _canonical_tip(rpc)
    if head is None:
        head = (rpc_tip if rpc_tip is not None else rpc.block_number()) - margin
    elif rpc_tip is not None and head > rpc_tip:
        # Cap ingestion strictly to min(hs_tip, rpc_tip): never advance tip_hash past RPC-confirmed blocks
        head = rpc_tip
        _cap_prefetch(rpc, head)
    total: dict = {}; done = 0
    s_tbl = spec.t("scan")
    bh_tbl = spec.t("block_hashes")
    with transaction() as conn:
        at, rng = scan.cursor(conn, spec, spec.cursor_name, -1)
        det_r = conn.execute(f"SELECT detail FROM {s_tbl} WHERE name = %s", (spec.cursor_name,)).fetchone()
        detail = dict((det_r["detail"] if det_r else None) or {})
    if at < 0:
        sb = start_block(rpc, spec)
        detail = {**detail, "start_block": sb}
        with transaction() as conn:
            scan.set_cursor(conn, spec, spec.cursor_name, sb - 1, rng, detail); at = sb - 1
    else:
        # Run reorg_check unconditionally (even when next_range is None) to catch same-height reorgs!
        with transaction() as conn:
            reorg = reorg_check(conn, rpc, scan_tbl=s_tbl, swaps_tbl=spec.t("swaps"), liq_tbl=spec.t("liquidity"),
                                minutes_tbl=spec.t("minutes"), minutes_cursor=f"{spec.chain}_minutes",
                                at=at, detail=detail, chain=spec.chain, block_hashes_tbl=bh_tbl,
                                pools_tbl=spec.t("pools"), tokens_tbl=spec.t("tokens"),
                                insiders_tbl=spec.t("insiders"), base_prices_tbl=spec.t("base_prices"))
            if reorg is not None:
                at, detail = reorg
                rng = scan.shrink(rng)
                scan.set_cursor(conn, spec, spec.cursor_name, at, rng, detail)
                if getattr(rpc, "invalidated", False):
                    return {"through": at, "head": head, "ranges": 0, "counts": {}, "reorg": True}
    _grow = grow_fn or scan.grow
    for _ in range(max_ranges):
        r = scan.next_range(at, rng, head)
        if r is None:
            break
        lo, hi = r
        try:
            with transaction() as conn:
                c = step(conn, rpc, spec, lo, hi, pause_fn=pause_fn)
                record_block_hashes(conn, rpc, bh_tbl, lo, hi, detail)
                rng = _grow(rng); at = hi
                detail = _record_tip(rpc, hi, detail)
                scan.set_cursor(conn, spec, spec.cursor_name, at, rng, detail)
            for k, v in c.items():
                total[k] = total.get(k, 0) + v
            done += 1
        except (DeepReorgError, ForkMismatchError):
            raise
        except Exception as e:
            rng = scan.shrink(rng) if not scan.is_rate_limit(e) else rng
            with transaction() as conn:
                scan.set_cursor(conn, spec, spec.cursor_name, at, rng, detail)
            log.warning("%s index %d..%d: %s (range now %d)", spec.chain, lo, hi, str(e)[:200], rng)
            time.sleep(scan.BACKOFF_S)
            break
    return {"through": at, "head": head, "ranges": done, "counts": total}
