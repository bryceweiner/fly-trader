"""The Robinhood Chain indexer: Pons launches, curve trades and graduations, and the swaps of every graduated Pons pool,
read from our own RPC (one cursor ``rh``; backfill from Pons V2's deployment, then live near the head).

Per block range, in order:
1. the factory / launch router / meme hook logs (one request): launches, dev buys, graduations, pool registrations, and
   the hook's fee on every Pons swap;
2. those events applied in (block, log index) order → rh_tokens, rh_pools, rh_insiders; a graduation also pulls that
   launch's curve trades from its own curve contract (launch → graduation, address-filtered): only the ~1 % of launches
   that graduate are ever traded, and their curve phase is all the features need (curve facts, time to graduate);
3. the v4 PoolManager's Initialize / Swap / ModifyLiquidity logs for the Pons pools known by then and the other v4 pools
   indexed since 2026-10-23 (rh/v4_universe.py: a Pons coin's own pools elsewhere, plain v4 memecoins; topic1 = pool id,
   200 ids per request), each Pons swap matched to its hook fee by (tx, pool) in log order, another pool's swap priced at
   the LP fee its Swap event reports;
4. each swap's trader from the memecoin's own Transfer logs in that transaction (address-filtered, one request per 200
   tokens): the wallet whose token balance rose on a buy (fell on a sell), not the pool manager or a router — the swap
   event itself names the router (measured 2026-09-28: per-swap tx lookups made a 55-day backfill take ~43 days);
5. rh_swaps rows priced in the pool's quote (price_q, virtual quote reserve resq_q, fee_frac); the ETH conversion of
   non-ETH quotes happens per minute in rh/minutes.py with the base asset's mark.

Everything a range writes is committed with its cursor, so a crash replays at most one range (inserts are idempotent).
"""
from __future__ import annotations

import logging

from .. import config
from ..db.connection import transaction
from ..evm.index import DeepReorgError, ForkMismatchError
from . import abi, blocktime, pons, scan, v4
from .rpc import RhRpc, logs_rpc

log = logging.getLogger(__name__)

CURSOR = "rh"
IDS_PER_REQUEST = 200
TOKENS_PER_REQUEST = 200
FEE_OBS = 20                           # hook-fee logs read per pool before its fee is taken as known
# a stored swap's fee as taken / gross: rows written before 2026-10-17 (fee_v NULL) hold taken / (gross + taken)
FEE_FRAC = "CASE WHEN fee_v = 2 OR fee_frac IS NULL OR fee_frac >= 1 THEN fee_frac ELSE fee_frac / (1 - fee_frac) END"
TOKENS_PER_REQUEST_BULK = 5000         # HyperSync: bounded by its 2 MB request body, not a log cap
IDS_PER_REQUEST_BULK = 5000            # 66-char pool ids: ~0.35 MB of filter per request
LIVE_SPAN_BULK = 20_000                # an index range this small is live: PoolManager events unfiltered (one query)
TX_BATCH = 100
TRANSFER = abi.event_topic("Transfer(address,address,uint256)")
PONS_TOPICS = [[pons.TOPIC[k] for k in (*pons.FACTORY_EVENTS, "Launched", *pons.HOOK_EVENTS) if k != "HookFeeCollected"]]
V4_TOPICS0 = [v4.TOPIC["Initialize"], v4.TOPIC["Swap"], v4.TOPIC["ModifyLiquidity"]]
FEE_TOPIC = pons.TOPIC["HookFeeCollected"]
PONS_DECIMALS = 18                          # every Pons launch mints 1e9 × 1e18 raw
STABLES = ("USDG", "USDC", "USDT", "PYUSD", "USDE")


# ---------------------------------------------------------------- quote assets
def ensure_asset(conn, rpc, asset: str) -> dict:
    """The rh_assets row of a quote asset (decimals, symbol, class), created on first sight."""
    asset = asset.lower()
    r = conn.execute("SELECT asset, symbol, class, decimals FROM rh_assets WHERE asset = %s", (asset,)).fetchone()
    if r:
        return dict(r)
    if int(asset, 16) == 0:
        row = {"asset": asset, "symbol": "ETH", "class": "eth", "decimals": 18}
    else:
        dec = abi.decode(["uint8"], bytes.fromhex(rpc.eth_call(asset, "0x" + abi.selector("decimals()").hex())[2:]))[0]
        try:
            sym = abi.decode(["string"], bytes.fromhex(rpc.eth_call(asset, "0x" + abi.selector("symbol()").hex())[2:]))[0]
        except Exception:
            sym = asset[:10]
        s = sym.upper()
        cls = "stable" if s in STABLES else "btc" if "BTC" in s else "eth" if s in ("WETH", "ETH") else "stock"
        row = {"asset": asset, "symbol": sym, "class": cls, "decimals": int(dec)}
    conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%(asset)s, %(symbol)s, %(class)s, %(decimals)s) ON CONFLICT (asset) DO NOTHING", row)
    return row


def block_at(rpc, ts: float) -> int:
    """The first block whose timestamp is at or after ``ts`` (binary search over block headers: the public RPC keeps every
    header and log but no historical state, so a getCode search for the factory's deployment cannot run)."""
    lo, hi = 0, rpc.block_number()
    while lo < hi:
        mid = (lo + hi) // 2
        if int(rpc.block(mid)["timestamp"], 16) >= ts:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ---------------------------------------------------------------- one range
def _get_logs(rpc, addresses, lo, hi, topics):
    """eth_getLogs, splitting the range under RPC log-count or block-range caps (e.g. -32005 / 10,000)."""
    from ..evm.index import split_log_range
    if hi < lo:
        return []
    pending = [(lo, hi)]
    out = []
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
        if not getattr(rpc, "served_last", False):                # a read answered from a live pass's memory needs no pause
            scan.pause()
    return out


def _order(logs: list[dict]) -> list[dict]:
    return sorted(logs, key=lambda x: (int(x["blockNumber"], 16), int(x["logIndex"], 16)))


def _not_trader() -> set[str]:
    return {a.lower() for a in (config.V4_POOL_MANAGER, config.UNIVERSAL_ROUTER, config.KYBER_ROUTER, config.PERMIT2, config.PONS_HOOK,
                                config.PONS_ROUTER, "0x" + "00" * 20)}


def traders_from_transfers(transfers: list[dict], swaps: list[dict], tokens: dict[str, str]) -> dict[tuple, str]:
    """(tx, pool) → the swapping wallet: the address with the largest net memecoin gain (buy) or loss (sell) in that tx,
    excluding the pool manager, routers and the hook. ``tokens``: pool id → memecoin."""
    skip = _not_trader(); net: dict[tuple, dict[str, int]] = {}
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
    """The RPC's ``blockTimestamp`` on logs is usually 0x0 (measured 2026-09-28): every event that lands in a minute bar
    gets its time from rh/blocktime (exact minute, interpolated seconds), never one lookup per block."""
    need = [e for e in events if not e.get("ts")]
    if not need:
        return
    t = blocktime.times(rpc, lo, hi, sorted({e["block"] for e in need}))
    for e in need:
        e["ts"] = t[e["block"]]


def index_curve_chunk(conn, rpc, token: str) -> tuple[int, bool]:
    """One chunk (``scan.MAX_RANGE`` blocks) of a graduate's curve trades (its own curve contract, launch → its pool's
    registration), from where the last chunk stopped (``rh_tokens.curve_through``); the last sets ``curve_indexed``.
    Idempotent. Returns (rows written, done). Runs off the live stream (rh/curves.py): a coin that sat weeks on its curve
    is hundreds of chunks, which held the live minutes for 40+ minutes while it ran inside the index step (2026-11-04)."""
    r = conn.execute("SELECT curve, launch_block, COALESCE(curve_until, grad_block) AS until, curve_through, curve_indexed FROM rh_tokens WHERE token = %s",
                     (token,)).fetchone()
    if not r or not r["curve"] or r["launch_block"] is None or r["until"] is None or r["curve_indexed"]:
        return 0, True
    router = config.PONS_ROUTER.lower(); n = 0
    lo = int(r["launch_block"]) if r["curve_through"] is None else int(r["curve_through"]) + 1; until = int(r["until"])
    hi = min(until, lo + scan.MAX_RANGE - 1)
    if lo <= until:
        logs = _get_logs(rpc, [r["curve"]], lo, hi, [[pons.TOPIC["CurveBuy"], pons.TOPIC["CurveSell"]]])
        evs = [pons.decode(x) for x in _order(logs)]; evs = [e for e in evs if e]
        fill_timestamps(rpc, evs, lo, hi)
        for e in evs:
            trader = e["recipient"] if e["trader"] == router else e["trader"]
            conn.execute("INSERT INTO rh_curve_trades (block, log_index, tx_hash, ts, token, side, trader, recipient, quote_raw, tokens_raw, fee_raw, tax_raw) "
                         "VALUES (%s, %s, %s, to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                         (e["block"], e["log_index"], e["tx_hash"], e["ts"], token, e["side"], trader, e["recipient"], e["quote_raw"], e["tokens_raw"], e["fee_raw"], e["tax_raw"]))
            n += 1
    done = hi >= until
    conn.execute("UPDATE rh_tokens SET curve_through = %s, curve_indexed = %s WHERE token = %s", (max(hi, lo - 1), done, token))
    return n, done


def apply_pons(conn, rpc, events: list[dict]) -> dict:
    """Pons events of one range, in order. Returns counts."""
    n = {"launches": 0, "curve_trades": 0, "graduations": 0, "pools": 0}
    for e in events:
        ev = e["event"]
        if ev == "TokenLaunched":
            a = ensure_asset(conn, rpc, e["pair_token"])
            conn.execute("INSERT INTO rh_tokens (token, launch_block, launch_ts, launch_tx, creator, curve, quote_asset, quote_class, decimals, supply_raw) "
                         "VALUES (%s, %s, to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (token) DO NOTHING",
                         (e["token"], e["block"], e["ts"], e["tx_hash"], e["deployer"], e["curve"], a["asset"], a["class"], PONS_DECIMALS, 10 ** 27))
            conn.execute("INSERT INTO rh_assets (asset, class, decimals, graduation_threshold_raw) VALUES (%s, %s, %s, %s) "
                         "ON CONFLICT (asset) DO UPDATE SET graduation_threshold_raw = EXCLUDED.graduation_threshold_raw", (a["asset"], a["class"], a["decimals"], e["threshold_raw"]))
            conn.execute("INSERT INTO rh_insiders (mint, wallet, kind) VALUES (%s, %s, 'dev') ON CONFLICT DO NOTHING", (e["token"], e["deployer"]))
            n["launches"] += 1
        elif ev == "Launched":
            conn.execute("UPDATE rh_tokens SET dev_quote_in_raw = COALESCE(dev_quote_in_raw, 0) + %s, dev_tokens_raw = COALESCE(dev_tokens_raw, 0) + %s WHERE token = %s",
                         (e["quote_in_raw"], e["tokens_out_raw"], e["token"]))
            conn.execute("INSERT INTO rh_insiders (mint, wallet, kind) VALUES (%s, %s, 'dev') ON CONFLICT DO NOTHING", (e["token"], e["recipient"]))
        elif ev == "PoolGraduated":
            conn.execute("UPDATE rh_tokens SET graduated_at = to_timestamp(%s), grad_block = %s, grad_position_id = %s, grad_token_raw = %s, grad_quote_raw = %s, "
                         "status = 'graduated', updated_at = now() WHERE token = %s",
                         (e["ts"], e["block"], e["position_id"], e["token_amount_raw"], e["pair_amount_raw"], e["token"]))
            n["graduations"] += 1
        elif ev == "PoolRegistered":
            q = e["quote_asset"]; tok = e["token"]
            c0, c1 = sorted([q, tok], key=lambda a: int(a, 16))
            conn.execute("INSERT INTO rh_pools (pool_id, token, currency0, currency1, token_is_0, fee, tick_spacing, hooks, quote_asset, init_block, init_ts, is_pons) "
                         "VALUES (%s, %s, %s, %s, %s, 0, 200, %s, %s, %s, to_timestamp(%s), true) ON CONFLICT (pool_id) DO UPDATE SET is_pons = true, token = EXCLUDED.token",
                         (e["pool_id"], tok, c0, c1, c0 == tok, config.PONS_HOOK.lower(), q, e["block"], e["ts"]))
            conn.execute("UPDATE rh_tokens SET pool_id = %s, status = 'graduated', graduated_at = COALESCE(graduated_at, to_timestamp(%s)) WHERE token = %s",
                         (e["pool_id"], e["ts"], tok))
            n["pools"] += 1
            conn.execute("UPDATE rh_tokens SET curve_until = COALESCE(curve_until, %s) WHERE token = %s", (e["block"], tok))   # rh/curves.py back-fills it
    return n


def apply_v4(conn, rpc, logs: list[dict], fees: list[dict], pool_ids: list[str] | None = None) -> dict:
    """v4 logs of the indexed pools (Pons pools + their hook fees, and the other indexed v4 pools) → rh_swaps / rh_liquidity /
    rh_pools state. ``pool_ids``: exactly these pools (a live pool's history before its ``live_from``: rh/v4_universe)."""
    sel = "p.pool_id = ANY(%s)" if pool_ids is not None else "(p.is_pons OR p.indexed)"
    pools = {r["pool_id"]: dict(r) for r in conn.execute(
        "SELECT p.pool_id, p.token, p.token_is_0, p.quote_asset, p.hook_fee, p.hook_fee_v, p.is_pons, a.decimals AS qdec FROM rh_pools p JOIN rh_assets a ON a.asset = p.quote_asset "
        "WHERE " + sel, (list(pool_ids),) if pool_ids is not None else ()).fetchall()}
    fee_q: dict[tuple, list] = {}; observed: dict[str, int] = {}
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
        for i in range(0, len(toks), per):
            transfers += _get_logs(rpc, toks[i:i + per], lo_b, hi_b, [TRANSFER])
    senders = traders_from_transfers(transfers, swaps, {k: v["token"] for k, v in pools.items()})
    n = {"swaps": 0, "liquidity": 0}
    last_state: dict[str, dict] = {}
    for e in evs:
        if e is None or e["pool_id"] not in pools:
            continue
        p = pools[e["pool_id"]]
        if e["event"] == "Initialize":                                     # (a history backfill never rolls a live pool's state back)
            conn.execute("UPDATE rh_pools SET sqrt_price_x96 = %s, tick = %s, fee = %s, tick_spacing = %s, hooks = %s, updated_block = %s WHERE pool_id = %s "
                         "AND (updated_block IS NULL OR updated_block <= %s)",
                         (e["sqrt_price_x96"], e["tick"], e["fee"], e["tick_spacing"], e["hooks"], e["block"], e["pool_id"], e["block"]))
        elif e["event"] == "ModifyLiquidity":
            conn.execute("INSERT INTO rh_liquidity (block, log_index, tx_hash, ts, pool_id, sender, tick_lower, tick_upper, liquidity_delta, salt) "
                         "VALUES (%s, %s, %s, to_timestamp(%s), %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                         (e["block"], e["log_index"], e["tx_hash"], e["ts"], e["pool_id"], e["sender"], e["tick_lower"], e["tick_upper"], e["liquidity_delta"], e["salt"]))
            n["liquidity"] += 1
        elif e["event"] == "Swap":
            ti0 = bool(p["token_is_0"]); qdec = int(p["qdec"])
            tok_amt, q_amt = (e["amount0"], e["amount1"]) if ti0 else (e["amount1"], e["amount0"])
            side = 1 if tok_amt > 0 else -1                                   # the swapper received tokens: a buy
            fq = fee_q.get((e["tx_hash"], e["pool_id"])) or []
            fee = fq.pop(0) if fq else None
            price_q = v4.token_price_in_quote(e["sqrt_price_x96"], ti0, PONS_DECIMALS, qdec)       # 18 decimals: rh/token_check admits no other
            fee_frac = None
            if not p["is_pons"]:
                fee_frac = float(e.get("fee") or 0) / 1e6; fee_v = 2                             # the swap's LP fee (hundredths of a bip)
            elif fee:
                # the hook takes fee + tax out of the pool's gross output, which is the Swap event's amount of that currency:
                # the swapper receives (1 − r) of it (live fills receive exactly that), so r = taken / gross. Until 2026-10-17
                # this stored taken / (gross + taken), 0.0099 for a 1 % fee: those rows have fee_v NULL and readers convert them.
                gross = abs(tok_amt) if fee["currency"] == p["token"] else abs(q_amt)
                taken = fee["fee_raw"] + fee["tax_raw"]
                fee_frac = taken / gross if gross > 0 else None; fee_v = 2
                observed[e["pool_id"]] = observed.get(e["pool_id"], 0) + 1
            elif p.get("hook_fee") is not None:
                fee_frac = float(p["hook_fee"]); fee_v = p.get("hook_fee_v")       # the pool's measured, fixed fee (in its own formula)
            else:
                fee_v = None
            resq_q = v4.quote_reserve(e["sqrt_price_x96"], e["liquidity"], ti0, qdec)
            conn.execute(
                "INSERT INTO rh_swaps (block, log_index, tx_hash, block_hash, ts, pool_id, token, trader, side, token_raw, quote_raw, hook_fee_raw, hook_tax_raw, "
                "sqrt_price_x96, liquidity, tick, price_q, resq_q, fee_frac, fee_v) VALUES (%s,%s,%s,%s,to_timestamp(%s),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT DO NOTHING",
                (e["block"], e["log_index"], e["tx_hash"], e["block_hash"], e["ts"], e["pool_id"], p["token"], senders.get((e["tx_hash"], e["pool_id"])), side, abs(tok_amt),
                 abs(q_amt), fee["fee_raw"] if fee else None, fee["tax_raw"] if fee else None, e["sqrt_price_x96"], e["liquidity"], e["tick"], price_q, resq_q, fee_frac, fee_v))
            last_state[e["pool_id"]] = e; n["swaps"] += 1
    for pid, k in observed.items():                                          # a pool's fee is known once FEE_OBS swaps showed it
        r = conn.execute("UPDATE rh_pools SET fee_obs = fee_obs + %s WHERE pool_id = %s RETURNING fee_obs, hook_fee", (k, pid)).fetchone()
        if r and r["fee_obs"] >= FEE_OBS and r["hook_fee"] is None:
            conn.execute(f"UPDATE rh_pools SET hook_fee = (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY {FEE_FRAC}) FROM rh_swaps "
                         "WHERE pool_id = %s AND hook_fee_raw IS NOT NULL AND fee_frac IS NOT NULL), hook_fee_v = 2 WHERE pool_id = %s", (pid, pid))
    for pid, e in last_state.items():
        conn.execute("UPDATE rh_pools SET sqrt_price_x96 = %s, liquidity = %s, tick = %s, updated_block = %s WHERE pool_id = %s "
                     "AND (updated_block IS NULL OR updated_block <= %s)", (e["sqrt_price_x96"], e["liquidity"], e["tick"], e["block"], pid, e["block"]))
    return n


def step(conn, rpc, lo: int, hi: int) -> dict:
    """Index blocks lo..hi (inclusive) into ``conn`` (the caller commits with the cursor)."""
    topics0 = V4_TOPICS0
    bulk = hasattr(rpc, "hs")                                     # HyperSync: no per-query cap, so no pool-id chunks
    main = _get_logs(rpc, [config.PONS_FACTORY, config.PONS_ROUTER, config.PONS_HOOK], lo, hi, PONS_TOPICS)
    evs = [pons.decode(x) for x in _order(main)]
    evs = [e for e in evs if e is not None]
    fill_timestamps(rpc, evs, lo, hi)
    n = apply_pons(conn, rpc, evs)
    ids = [r["pool_id"] for r in conn.execute("SELECT pool_id FROM rh_pools WHERE is_pons OR indexed ORDER BY pool_id").fetchall()]
    need = [r["pool_id"] for r in conn.execute("SELECT pool_id FROM rh_pools WHERE is_pons AND hook_fee IS NULL ORDER BY pool_id").fetchall()]
    fee_topic = [FEE_TOPIC]
    v4_logs, fee_logs = [], []
    if bulk and hi - lo + 1 <= LIVE_SPAN_BULK:                     # a live range: every PoolManager event, matched to the indexed pools here
        mine = set(ids)                                             # (10k+ pool ids make a ~0.7 MB filter; HyperSync caps bodies at 2 MB)
        v4_logs = [g for g in _get_logs(rpc, [config.V4_POOL_MANAGER], lo, hi, [topics0]) if len(g["topics"]) > 1 and g["topics"][1].lower() in mine]
    else:
        per = IDS_PER_REQUEST_BULK if bulk else IDS_PER_REQUEST
        for i in range(0, len(ids), per):                           # swaps of every Pons pool, in id chunks
            v4_logs += _get_logs(rpc, [config.V4_POOL_MANAGER], lo, hi, [topics0, ids[i:i + per]])
    per = IDS_PER_REQUEST_BULK if bulk else IDS_PER_REQUEST
    for i in range(0, len(need), per):                            # hook fees only of pools whose fee is not known yet
        fee_logs += _get_logs(rpc, [config.PONS_HOOK], lo, hi, [fee_topic, need[i:i + per]])
    fees = [e for e in (pons.decode(x) for x in _order(fee_logs)) if e is not None and e["event"] == "HookFeeCollected"]
    n.update(apply_v4(conn, rpc, v4_logs, fees))
    n["hook_fees"] = len(fees)
    return n


def start_block(rpc) -> int:
    """``RH_START_BLOCK``, else the first block of ``RH_START_DAY`` (Pons V2 went live 2026-08-04)."""
    if config.RH_START_BLOCK:
        return config.RH_START_BLOCK
    from datetime import datetime, timezone
    return block_at(rpc, datetime.fromisoformat(config.RH_START_DAY).replace(tzinfo=timezone.utc).timestamp())


def run_once(rpc: RhRpc | None = None, *, head_margin: int | None = None, max_ranges: int = 1, head: int | None = None) -> dict:
    """Advance the cursor by up to ``max_ranges`` ranges, each ending at most ``head − head_margin`` (RH_CONFIRMATIONS);
    ``head``: the last block to index, already settled (a live pass's fetched range, rh/prefetch.py).
    Returns {through, head, ranges, counts}."""
    from ..evm.index import (
        DeepReorgError,
        ForkMismatchError,
        _canonical_tip,
        _cap_prefetch,
        _record_tip,
        record_block_hashes,
        reorg_check,
    )
    rpc = rpc or logs_rpc()
    margin = config.RH_CONFIRMATIONS if head_margin is None else head_margin
    rpc_tip = _canonical_tip(rpc)
    if head is None:
        head = (rpc_tip if rpc_tip is not None else rpc.block_number()) - margin
    elif rpc_tip is not None and head > rpc_tip:
        # Cap ingestion strictly to min(hs_tip, rpc_tip): never advance tip_hash past RPC-confirmed blocks
        head = rpc_tip
        _cap_prefetch(rpc, head)
    total: dict = {}; done = 0
    with transaction() as conn:
        at, rng = scan.cursor(conn, CURSOR, -1)
        det_r = conn.execute("SELECT detail FROM rh_scan WHERE name = %s", (CURSOR,)).fetchone()
        detail = dict((det_r["detail"] if det_r else None) or {})
    if at < 0:
        sb = start_block(rpc)
        detail = {**detail, "start_block": sb}
        with transaction() as conn:
            scan.set_cursor(conn, CURSOR, sb - 1, rng, detail); at = sb - 1
    else:
        # Run reorg_check unconditionally (even when next_range is None) to catch same-height reorgs!
        with transaction() as conn:
            reorg = reorg_check(conn, rpc, scan_tbl="rh_scan", swaps_tbl="rh_swaps", liq_tbl="rh_liquidity",
                                minutes_tbl="rh_minutes", minutes_cursor="rh_minutes",
                                at=at, detail=detail, chain="rh", block_hashes_tbl="rh_block_hashes",
                                pools_tbl="rh_pools", tokens_tbl="rh_tokens",
                                insiders_tbl="rh_insiders", base_prices_tbl="rh_base_prices")
            if reorg is not None:
                at, detail = reorg
                rng = scan.shrink(rng)
                scan.set_cursor(conn, CURSOR, at, rng, detail)
                if getattr(rpc, "invalidated", False):
                    return {"through": at, "head": head, "ranges": 0, "counts": {}, "reorg": True}
    for _ in range(max_ranges):
        r = scan.next_range(at, rng, head)
        if r is None:
            break
        lo, hi = r
        try:
            with transaction() as conn:
                c = step(conn, rpc, lo, hi)
                record_block_hashes(conn, rpc, "rh_block_hashes", lo, hi, detail)
                rng = scan.grow(rng); at = hi
                detail = _record_tip(rpc, hi, detail)
                scan.set_cursor(conn, CURSOR, at, rng, detail)
            for k, v in c.items():
                total[k] = total.get(k, 0) + v
            done += 1
        except (DeepReorgError, ForkMismatchError):
            raise
        except Exception as e:
            rng = scan.shrink(rng) if not scan.is_rate_limit(e) else rng
            with transaction() as conn:
                scan.set_cursor(conn, CURSOR, at, rng, detail)
            log.warning("rh index %d..%d: %s (range now %d)", lo, hi, str(e)[:200], rng)
            import time
            time.sleep(scan.BACKOFF_S)
            break
    return {"through": at, "head": head, "ranges": done, "counts": total}
