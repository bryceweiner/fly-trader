"""Our own Solana feed for the live minutes: pump.fun and PumpSwap events from Helius's standard websockets, decoded into
the event dicts PumpAPI's stream sends, so ingest/pumpstream.Aggregator builds the same minutes training reads from
PumpAPI's archive (checked field by field against it on 2026-10-19).

- Transport: ``logsSubscribe`` (processed) on each program, one connection each. A transaction's logs carry its events
  as ``Program data:`` lines, but Solana cuts logs at 10 KB: every migration and the wash bots' 4-swap transactions lose
  events that way. A cut-off transaction is fetched whole (``getTransaction``, confirmed) and decoded from its inner
  instructions (the events' self-CPI copies) instead; its logs are never used.
- PumpSwap trades name their pool, not their mints: ``Pools`` maps pool -> (base, quote) mint from the stream's recent
  minutes, the pool creations seen, and the pool accounts themselves (``getMultipleAccounts``) for a pool first seen.
- PumpAPI's definitions (archive): a trade's SOL is the pool-side quote amount; ``quoteInPool`` and the price are the
  pool's state after the transaction's last swap in that pool, the price counting the pool's virtual quote reserve;
  the trader is the event's user; the timestamp is ``TS_OFFSET_S`` after the block's second (PumpAPI stamps on receipt);
  a create's dev buy is its creator's buys in the same transaction and a mayhem-mode coin's supply counts the agent's
  billion; a migration's ``quoteInPool`` is the pool's real quote after its boost (``InitBoostEvent``).
- ``pending``: per minute, transactions still being fetched or waiting for their pool: the minute's flush waits for them
  (``Aggregator.flush_bound``), at most ``pumpstream.HOLD_MAX_S``.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import re
import ssl
import time
from collections import Counter

import base58
import certifi
import orjson
import websockets
from solders.pubkey import Pubkey

from .. import config
from ..logging_setup import scrub

log = logging.getLogger(__name__)
PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"          # pump.fun bonding curves
AMM = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"           # PumpSwap
WSOL = "So11111111111111111111111111111111111111112"
EVENT_AUTHORITY = {
    PUMP: str(Pubkey.find_program_address([b"__event_authority"], Pubkey.from_string(PUMP))[0]),
    AMM: str(Pubkey.find_program_address([b"__event_authority"], Pubkey.from_string(AMM))[0]),
}
_INVOKE_RE = re.compile(r"^Program ([1-9A-HJ-NP-Za-km-z]+) invoke \[\d+\]$")
_EXIT_RE = re.compile(r"^Program ([1-9A-HJ-NP-Za-km-z]+) (?:success|failed)")
TS_OFFSET_S = 0.9            # PumpAPI's stamp after the block's second (archive ts - blockTime: p05 0.79, p50 0.90, p95 1.12 s)
EVENT_IX_TAG = bytes.fromhex("e445a52e51cb9a1d")              # Anchor's self-CPI event instruction
EVENTS = ("BuyEvent", "SellEvent", "CreatePoolEvent", "InitBoostEvent", "TradeEvent", "CreateEvent", "CompletePumpAmmMigrationEvent")
DISC = {hashlib.sha256(f"event:{n}".encode()).digest()[:8]: n for n in EVENTS}
BACKFILL_RETRY_S, BACKFILL_GIVE_UP_S, BACKFILL_BATCH = 0.3, 8.0, 25
RESOLVE_BATCH, STALE_S = 100, 5.0
MAX_FETCHING, MAX_WAITING, MAX_POOLS = 10_000, 10_000, 200_000


def _u64(b: bytes, o: int) -> int:
    if o < 0 or o + 8 > len(b):
        raise ValueError(f"truncated u64 at {o} (len={len(b)})")
    return int.from_bytes(b[o:o + 8], "little")


def _pk(b: bytes, o: int) -> str:
    if o < 0 or o + 32 > len(b):
        raise ValueError(f"truncated pubkey at {o} (len={len(b)})")
    return base58.b58encode(b[o:o + 32]).decode()


def _str(b: bytes, o: int) -> tuple[str, int]:
    if o < 0 or o + 4 > len(b):
        raise ValueError(f"truncated string len at {o} (len={len(b)})")
    n = int.from_bytes(b[o:o + 4], "little")
    end = o + 4 + n
    if end > len(b):
        raise ValueError(f"truncated string body at {o} (need={n}, avail={len(b) - o - 4})")
    return b[o + 4:end].decode("utf-8", "replace").replace("\x00", ""), end


def log_events(logs: list[str]) -> list[tuple[str, bytes]]:
    """(event name, payload) of every known event emitted directly by PUMP or AMM in a transaction's logs, in order."""
    out = []
    stack: list[str] = []
    for line in logs or ():
        if not isinstance(line, str):
            continue
        m_in = _INVOKE_RE.match(line)
        if m_in:
            stack.append(m_in.group(1))
            continue
        m_out = _EXIT_RE.match(line)
        if m_out:
            prog = m_out.group(1)
            if stack and stack[-1] == prog:
                stack.pop()
            continue
        if line.startswith("Program data: "):
            if not stack or stack[-1] not in (PUMP, AMM):
                continue
            try:
                b = base64.b64decode(line[14:])
            except ValueError:
                continue
            if len(b) < 8:
                continue
            n = DISC.get(b[:8])
            if n:
                out.append((n, b[8:]))
    return out


def cpi_events(tx: dict) -> list[tuple[str, bytes]]:
    """The same from a whole transaction (getTransaction, json): the events' self-CPI copies in its inner instructions,
    which the 10 KB log limit never cuts. Failed transactions (``meta.err is not None``) are rejected."""
    meta = tx.get("meta") or {}
    if meta.get("err") is not None:
        return []
    la = meta.get("loadedAddresses") or {}
    raw_keys = list(tx["transaction"]["message"]["accountKeys"]) + list(la.get("writable") or []) + list(la.get("readonly") or [])
    keys = [k.get("pubkey") if isinstance(k, dict) else k for k in raw_keys]
    out = []
    for grp in sorted(meta.get("innerInstructions") or [], key=lambda g: g.get("index", 0)):
        for ix in grp.get("instructions") or []:
            idx = ix.get("programIdIndex")
            if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx < len(keys)):
                continue
            prog = keys[idx]
            if prog not in (PUMP, AMM):
                continue
            raw_data = ix.get("data")
            if not isinstance(raw_data, str):
                continue
            try:
                d = base58.b58decode(raw_data)
            except (ValueError, TypeError):
                continue
            if len(d) < 16 or d[:8] != EVENT_IX_TAG:
                continue
            if "accounts" in ix:
                accts = ix.get("accounts")
                if (not isinstance(accts, list) or not accts
                        or not isinstance(accts[0], int) or isinstance(accts[0], bool)
                        or not (0 <= accts[0] < len(keys))
                        or keys[accts[0]] != EVENT_AUTHORITY[prog]):
                    continue
            n = DISC.get(d[8:16])
            if n:
                out.append((n, d[16:]))
    return out


def amm_trade(name: str, p: bytes) -> dict:
    """A PumpSwap Buy/SellEvent: the fields PumpAPI's trade needs (raw units). The virtual quote reserve sits after the
    buy's variable-length instruction name; a sale has none."""
    if name == "SellEvent":
        if len(p) < 384:
            raise ValueError(f"truncated SellEvent (len={len(p)})")
        vq_at = 384
    elif name == "BuyEvent":
        if len(p) < 397:
            raise ValueError(f"truncated BuyEvent (len={len(p)})")
        name_len = int.from_bytes(p[393:397], "little")
        vq_at = 397 + name_len + 32
        if vq_at > len(p):
            raise ValueError(f"truncated BuyEvent name/offset (len={len(p)}, vq_at={vq_at})")
    else:
        raise ValueError(f"unexpected AMM trade event {name!r}")
    if len(p) < vq_at + 16:
        raise ValueError(f"truncated {name} vq (len={len(p)}, need={vq_at + 16})")
    vq = int.from_bytes(p[vq_at:vq_at + 16], "little", signed=True)
    return {"side": "buy" if name == "BuyEvent" else "sell", "ts": _u64(p, 0), "base": _u64(p, 8), "pbr": _u64(p, 40), "pqr": _u64(p, 48),
            "q": _u64(p, 56), "fee_bps": _u64(p, 64) + _u64(p, 80) + _u64(p, 336), "pool": _pk(p, 112), "user": _pk(p, 144), "vq": max(vq, 0)}


def curve_trade(p: bytes) -> dict:
    if len(p) <= 48:
        raise ValueError(f"truncated TradeEvent (len={len(p)})")
    return {"mint": _pk(p, 0), "sol": _u64(p, 32), "token": _u64(p, 40), "buy": bool(p[48]), "user": _pk(p, 49), "ts": _u64(p, 81)}


def create(p: bytes) -> dict:
    name, o = _str(p, 0); symbol, o = _str(p, o); uri, o = _str(p, o)
    return {"name": name, "symbol": symbol, "uri": uri, "mint": _pk(p, o), "user": _pk(p, o + 64), "creator": _pk(p, o + 96),
            "ts": _u64(p, o + 128), "supply": _u64(p, o + 160), "mayhem": bool(p[o + 200]) if len(p) > o + 200 else False}


def create_pool(p: bytes) -> dict:
    return {"ts": _u64(p, 0), "creator": _pk(p, 10), "base": _pk(p, 42), "quote": _pk(p, 74), "pool_quote": _u64(p, 132), "pool": _pk(p, 165)}


def migration(p: bytes) -> dict:
    return {"user": _pk(p, 0), "mint": _pk(p, 32), "sol": _u64(p, 72), "ts": _u64(p, 120), "pool": _pk(p, 128)}


def init_boost(p: bytes) -> dict:
    return {"ts": _u64(p, 0), "mint": _pk(p, 8), "pool": _pk(p, 72), "real_quote_after": _u64(p, 120)}


def _ms(ts: int) -> float:
    return (ts + TS_OFFSET_S) * 1000.0


def build(sig: str, slot: int, evs: list[tuple[str, bytes]], pools: dict, payer: str | None = None, pumpfun=None) -> tuple[list[dict], set]:
    """PumpAPI-shaped events of one transaction, and the PumpSwap pools whose mints are not known yet (then nothing is
    built: the caller resolves them and builds again)."""
    trades, curve, creates, cpools = [], [], [], []
    mig = boost = None
    for n, p in evs:
        try:
            if n in ("BuyEvent", "SellEvent"):
                trades.append(amm_trade(n, p))
            elif n == "TradeEvent":
                curve.append(curve_trade(p))
            elif n == "CreateEvent":
                creates.append(create(p))
            elif n == "CreatePoolEvent":
                cpools.append(create_pool(p))
            elif n == "CompletePumpAmmMigrationEvent":
                mig = migration(p)
            elif n == "InitBoostEvent":
                boost = init_boost(p)
        except (IndexError, ValueError):
            log.warning("undecodable %s in %s", n, sig[:12])
    for c in cpools:                                     # never overwrite a known pool with a different pair unless confirmed on-chain
        pair = (c["base"], c["quote"])
        existing = pools.get(c["pool"])
        if existing is None or existing == ("", ""):
            pools[c["pool"]] = pair
        elif existing != pair:
            log.warning("helius: ignoring conflicting CreatePoolEvent for %s (have %s, got %s)", c["pool"][:12], existing, pair)
    unknown = {t["pool"] for t in trades if t["pool"] not in pools}
    if unknown:
        return [], unknown
    out: list[dict] = []
    for c in creates:                                    # the create first: the curve state its dev buy lands in
        dev = [t for t in curve if t["mint"] == c["mint"] and t["buy"] and t["user"] in (c["user"], c["creator"])]
        out.append({"action": "create", "pool": "pump", "mint": c["mint"], "timestamp": _ms(c["ts"]), "txSigner": c["user"],
                    "quoteAmount": sum(t["sol"] for t in dev) / 1e9, "initialBuy": sum(t["token"] for t in dev) / 1e6,
                    "supply": c["supply"] / 1e6 * (2 if c["mayhem"] else 1), "mayhemMode": c["mayhem"], "name": c["name"], "symbol": c["symbol"],
                    "uri": c["uri"], "signature": sig, "block": slot})
    by_mint: dict[str, list] = {}
    for t in curve:
        by_mint.setdefault(t["mint"], []).append(t)
    for mint, legs in by_mint.items():
        out.append({"action": "buy" if legs[0]["buy"] else "sell", "pool": "pump", "mint": mint, "timestamp": _ms(legs[0]["ts"]), "block": slot,
                    "txSigner": legs[0]["user"], "tokenAmount": legs[0]["token"] / 1e6, "signature": sig,
                    "breakdown": [{"action": "buy" if t["buy"] else "sell", "trader": t["user"], "tokenAmount": t["token"] / 1e6} for t in legs]})
    # Emit pool creations and migrations BEFORE AMM trades so bundled migrate+sniper-buy txs register
    # non-'pump'-suffix graduates (and custom pool blocks) before their trades reach the aggregator.
    migrated_mints: set[str] = set()
    for c in cpools:
        if mig is not None and mig["pool"] == c["pool"]:
            migrated_mints.add(mig["mint"])
            out.append({"action": "migrate", "pool": "pump-amm", "mint": mig["mint"], "quoteMint": c["quote"], "timestamp": _ms(mig["ts"]), "signature": sig, "poolId": c["pool"],
                        "txSigner": payer or mig["user"], "block": slot,
                        "quoteInPool": (boost["real_quote_after"] if boost and boost["pool"] == c["pool"] else c["pool_quote"]) / 1e9})
        else:                                            # created directly, not by a pump.fun migration: the owner can pull it
            out.append({"action": "createPool", "pool": "pump-amm", "poolId": c["pool"], "mint": c["base"], "quoteMint": c["quote"], "poolCreatedBy": c["creator"],
                        "timestamp": _ms(c["ts"]), "signature": sig})
    if mig is not None:
        migrated_mints.add(mig["mint"])
    by_pool: dict[str, list] = {}
    for t in trades:
        by_pool.setdefault(t["pool"], []).append(t)
    for pool, legs in by_pool.items():
        base, quote = pools[pool]
        if not base or not quote:
            continue
        last = legs[-1]; sgn = 1 if last["side"] == "buy" else -1
        post_q, post_b = last["pqr"] + sgn * last["q"], last["pbr"] - sgn * last["base"]
        if post_q < 0 or post_b <= 0:
            log.warning("helius: skipping invalid AMM post-trade reserves for %s in %s (post_q=%d post_b=%d)", pool[:12], sig[:12], post_q, post_b)
            continue
        is_pf = base in migrated_mints or (pumpfun(base) if pumpfun is not None else base.endswith("pump"))
        dec = 6 if is_pf else None   # only pump.fun coins (6 decimals) are priced: the minutes keep no other
        px = ((post_q + last["vq"]) / 1e9) / (post_b / 10 ** dec) if dec is not None else None
        if px is not None and not math.isfinite(px):
            px = None
        out.append({"action": legs[0]["side"], "pool": "pump-amm", "mint": base, "quoteMint": quote, "poolId": pool, "timestamp": _ms(legs[0]["ts"]),
                    "price": px,
                    "quoteInPool": post_q / 1e9, "quoteAmount": legs[0]["q"] / 1e9, "txSigner": legs[0]["user"], "poolFeeRate": last["fee_bps"] / 1e4,
                    "signature": sig, "block": slot,
                    "breakdown": [{"action": t["side"], "trader": t["user"], "quoteAmount": t["q"] / 1e9} for t in legs]})
    return out, set()


def minute_of(evs: list[tuple[str, bytes]]) -> int | None:
    """The minute (start, epoch s) a transaction's events are stamped in, from the first event carrying a timestamp."""
    for n, p in evs:
        try:
            ts = {"BuyEvent": 0, "SellEvent": 0, "CreatePoolEvent": 0, "InitBoostEvent": 0}.get(n)
            t = _u64(p, ts) if ts is not None else curve_trade(p)["ts"] if n == "TradeEvent" else None
        except (IndexError, ValueError):
            t = None
        if t:
            return int((t + TS_OFFSET_S) // 60) * 60
    return None


class Pools:
    """pool -> (base mint, quote mint) of PumpSwap pools: seeded from the stream's recent minutes, learned from pool
    creations, else read from the pool account (``base_mint`` at byte 43, ``quote_mint`` at 75)."""

    def __init__(self):
        self.map: dict[str, tuple[str, str]] = {}

    def seed(self) -> int:
        from ..db.connection import transaction
        try:
            with transaction() as conn:
                rows = conn.execute("SELECT DISTINCT ON (pool_id) pool_id, mint FROM pump_minutes WHERE pool_id IS NOT NULL AND ts > now() - interval '3 days'").fetchall()
        except Exception:
            log.exception("pool map seed failed; pools are read as they come")
            return 0
        for r in rows:
            self.map.setdefault(r["pool_id"], (r["mint"], WSOL))
        return len(rows)

    def resolve(self, rpc, pools: list[str]) -> int:
        """Read unknown pool accounts (``rpc``: chain/rpc.HttpSolanaRpc); an existing account that is not a PumpSwap pool
        maps to ('', '') so its trades are dropped. Missing accounts (``acc is None``) are not cached so transient RPC lag
        or not-yet-indexed pools can still be resolved on retry or via CreatePoolEvent."""
        n = 0
        for i in range(0, len(pools), RESOLVE_BATCH):
            chunk = pools[i:i + RESOLVE_BATCH]
            v = (rpc.call("getMultipleAccounts", [chunk, {"encoding": "base64", "commitment": "processed"}]) or {}).get("value") or []
            for pool, acc in zip(chunk, v):
                if not isinstance(acc, dict) or "owner" not in acc:
                    continue
                if acc.get("owner") == AMM:
                    raw_data = acc.get("data")
                    d = base64.b64decode(raw_data[0]) if isinstance(raw_data, list) and raw_data else b""
                    if len(d) >= 107:
                        self.map[pool] = (_pk(d, 43), _pk(d, 75))
                        n += 1
                    elif pool not in self.map:
                        self.map[pool] = ("", "")
                        n += 1
                elif pool not in self.map:
                    self.map[pool] = ("", "")
                    n += 1
        while len(self.map) > MAX_POOLS:
            self.map.pop(next(iter(self.map)))
        return n


class HeliusFeed:
    """Both programs' logs on their own connections; decoded transactions go to ``emit(events, source='helius')``, each
    once (a migration comes on both). ``wm``: the newest PumpSwap event stamp (epoch s) — the minutes' clock while the
    feed is up (``up``), ``grace_s`` back."""
    source = "helius"
    grace_s = 0.5                # its stamps are its blocks' seconds (+TS_OFFSET_S) in slot order: a minute is whole at the next second's first event

    def __init__(self, emit, rpc=None, pumpfun=None):
        """``pumpfun``: mint → is a pump.fun coin (pumpstream.Aggregator.pumpfun: the suffix, or a graduate without it)."""
        self.emit, self.pools, self.pumpfun = emit, Pools(), pumpfun
        self._rpc = rpc
        self.delivered: dict[str, float] = {}                   # signature -> when it went out
        self.wm = 0.0; self.last_amm = 0.0; self.last_amm_trade = 0.0; self.connected: dict[str, bool] = {AMM: False, PUMP: False}
        self.pending: Counter = Counter()                       # minute start -> transactions of it still on their way
        self.fetching: dict[str, dict] = {}                     # signature -> {slot, minute, first, n}: cut-off transactions to fetch
        self.waiting: list[dict] = []                           # transactions waiting for their pools' mints
        self.stats = Counter()

    @property
    def rpc(self):
        if self._rpc is None:
            from ..chain.rpc import HttpSolanaRpc
            self._rpc = HttpSolanaRpc()
        return self._rpc

    def up(self, now: float | None = None) -> bool:
        if not self.connected.get(AMM, False) or self.last_amm_trade <= 0.0:
            return False
        now_m = time.monotonic() if (now is None or now >= 1_000_000_000.0) else now
        return now_m - self.last_amm_trade < STALE_S

    # ---- one transaction ----
    def _deliver(self, sig: str, slot: int, evs: list, payer: str | None, minute: int | None,
                 commitment: str | None = None) -> bool:
        """Build and emit, once per transaction; False (kept back) while a pool's mints are unknown."""
        if sig in self.delivered:
            return True
        out, unknown = build(sig, slot, evs, self.pools.map, payer, self.pumpfun)
        if unknown:
            return False
        now = time.monotonic(); self.delivered[sig] = now
        if len(self.delivered) > 200_000:
            self.delivered = {s: t for s, t in self.delivered.items() if now - t < 600}
        if out:
            if commitment:
                for e in out:
                    e.setdefault("commitment", commitment)
            self.emit(out, "helius")
            for e in out:
                if e["pool"] == "pump-amm" and e["action"] in ("buy", "sell") and e.get("mint"):
                    ts_s = e["timestamp"] / 1000.0
                    if math.isfinite(ts_s) and ts_s > self.wm:
                        self.wm = ts_s
                        self.last_amm_trade = now
        return True

    def on_logs(self, program: str, msg: dict) -> None:
        r = msg["params"]["result"]; v = r["value"]; slot = int(r["context"]["slot"])
        if program == AMM:
            self.last_amm = time.monotonic()
        self.stats["msgs"] += 1
        if v.get("err") is not None:
            return
        logs = v.get("logs") or []; sig = v["signature"]
        evs = log_events(logs)
        if any("Log truncated" in line for line in logs):         # its events are fetched whole: the logs lost some
            if sig not in self.fetching:
                if len(self.fetching) >= MAX_FETCHING:
                    old_sig, old_f = next(iter(self.fetching.items()))
                    self.fetching.pop(old_sig, None)
                    if old_f.get("minute") is not None:
                        self.pending[old_f["minute"]] -= 1
                    self.stats["fetch_dropped"] += 1
                m = minute_of(evs)
                self.fetching[sig] = {"slot": slot, "minute": m, "first": time.monotonic(), "n": 0}
                if m is not None:
                    self.pending[m] += 1
                self.stats["truncated"] += 1
            return
        if not evs:
            return
        m = minute_of(evs)
        comm = config.HELIUS_FEED_COMMITMENT
        if not self._deliver(sig, slot, evs, None, m, commitment=comm):
            if len(self.waiting) >= MAX_WAITING:
                dropped = self.waiting.pop(0)
                if dropped.get("minute") is not None:
                    self.pending[dropped["minute"]] -= 1
                self.stats["waiting_dropped"] += 1
            self.waiting.append({"sig": sig, "slot": slot, "evs": evs, "payer": None, "minute": m, "commitment": comm, "first": time.monotonic()})
            if m is not None:
                self.pending[m] += 1

    # ---- the workers ----
    async def _fetch_loop(self, stop) -> None:
        while not (stop is not None and stop.is_set()):
            await asyncio.sleep(BACKFILL_RETRY_S)
            await self._fetch_round()

    async def _fetch_round(self) -> None:
        """Cut-off transactions, fetched whole in batches once confirmed; given up ``BACKFILL_GIVE_UP_S`` after first seen
        (a processed transaction whose fork was dropped never confirms). Transactions with ``meta.err is not None`` are
        strictly rejected."""
        todo = list(self.fetching.items())[:BACKFILL_BATCH]
        if not todo:
            return
        calls = [("getTransaction", [s, {"encoding": "json", "maxSupportedTransactionVersion": 1, "commitment": "confirmed"}]) for s, _ in todo]
        try:
            res = await asyncio.to_thread(self.rpc.batch, calls)
        except Exception as e:
            self.stats["fetch_errors"] += 1
            log.warning("helius backfill batch failed: %s", type(e).__name__)
            res = [None] * len(todo)
        now = time.monotonic()
        for (sig, f), tx in zip(todo, res):
            if tx:
                self.fetching.pop(sig, None)
                if (tx.get("meta") or {}).get("err") is not None:
                    if f["minute"] is not None:
                        self.pending[f["minute"]] -= 1
                    self.stats["backfill_failed_tx"] += 1
                    continue
                evs = cpi_events(tx)
                ak = ((tx.get("transaction") or {}).get("message") or {}).get("accountKeys") or []
                raw_payer = ak[0] if ak else None
                payer = raw_payer.get("pubkey") if isinstance(raw_payer, dict) else raw_payer
                m = f["minute"] if f["minute"] is not None else minute_of(evs)
                if f["minute"] is not None:
                    self.pending[f["minute"]] -= 1
                if evs and not self._deliver(sig, int(tx.get("slot") or f["slot"]), evs, payer, m, commitment="confirmed"):
                    if len(self.waiting) >= MAX_WAITING:
                        dropped = self.waiting.pop(0)
                        if dropped.get("minute") is not None:
                            self.pending[dropped["minute"]] -= 1
                        self.stats["waiting_dropped"] += 1
                    self.waiting.append({"sig": sig, "slot": int(tx.get("slot") or f["slot"]), "evs": evs, "payer": payer, "minute": m, "commitment": "confirmed", "first": now})
                    if m is not None:
                        self.pending[m] += 1
                self.stats["backfilled"] += 1
            elif now - f["first"] > BACKFILL_GIVE_UP_S:
                self.fetching.pop(sig, None)
                if f["minute"] is not None:
                    self.pending[f["minute"]] -= 1
                self.stats["backfill_lost"] += 1
            elif sig in self.fetching:
                f["n"] = int(f.get("n", 0)) + 1
                self.fetching[sig] = self.fetching.pop(sig)
        self._tidy()

    async def _resolve_loop(self, stop) -> None:
        while not (stop is not None and stop.is_set()):
            await asyncio.sleep(0.05)
            await self._resolve_round()

    async def _resolve_round(self) -> None:
        """Transactions waiting for their pools' mints: the unknown pools read in one batch, then built again."""
        if not self.waiting:
            return
        need_set = set()
        for w in self.waiting:
            for n, p in w["evs"]:
                if n in ("BuyEvent", "SellEvent"):
                    try:
                        t = amm_trade(n, p)
                    except (IndexError, ValueError):
                        continue
                    if t["pool"] not in self.pools.map:
                        need_set.add(t["pool"])
        need = sorted(need_set)
        if need:
            try:
                self.stats["pools_read"] += await asyncio.to_thread(self.pools.resolve, self.rpc, need)
            except Exception as e:
                self.stats["resolve_errors"] += 1
                log.warning("helius pool read failed: %s", type(e).__name__)
                return
        now = time.monotonic()
        still = []
        for w in self.waiting:
            if self._deliver(w["sig"], w["slot"], w["evs"], w["payer"], w["minute"], commitment=w.get("commitment")):
                if w["minute"] is not None:
                    self.pending[w["minute"]] -= 1
            elif now - w.get("first", now) > BACKFILL_GIVE_UP_S:
                if w["minute"] is not None:
                    self.pending[w["minute"]] -= 1
                self.stats["resolve_lost"] += 1
            else:
                still.append(w)
        self.waiting = still
        self._tidy()

    def _tidy(self) -> None:
        for m in [m for m, n in self.pending.items() if n <= 0]:
            del self.pending[m]

    async def _connection(self, program: str, stop) -> None:
        ctx = ssl.create_default_context(cafile=certifi.where()); backoff = 0.5
        while not (stop is not None and stop.is_set()):
            try:
                async with websockets.connect(config.helius_wss_url(), ssl=ctx, max_size=16_000_000, ping_interval=20, ping_timeout=20) as ws:
                    await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "logsSubscribe",
                                              "params": [{"mentions": [program]}, {"commitment": config.HELIUS_FEED_COMMITMENT}]}))
                    log.info("helius feed: subscribed to %s logs", program[:4]); backoff = 0.5
                    while not (stop is not None and stop.is_set()):
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                        self.stats["bytes"] += len(raw)
                        m = orjson.loads(raw)
                        if m.get("method") == "logsNotification":
                            self.connected[program] = True
                            try:
                                self.on_logs(program, m)
                            except Exception:
                                self.stats["decode_errors"] += 1
                                log.exception("helius feed: a %s notification failed to decode", program[:4])
                        elif "error" in m:
                            raise RuntimeError(f"logsSubscribe refused: {m['error']}")
            except Exception as e:
                self.stats["reconnects"] += 1
                log.warning("helius feed (%s): %s; reconnecting in %.1fs", program[:4], scrub(str(e))[:200], backoff)
            finally:
                self.connected[program] = False
            if stop is not None and stop.is_set():
                break
            await asyncio.sleep(backoff); backoff = min(10.0, backoff * 2)

    async def run(self, stop) -> None:
        n = await asyncio.to_thread(self.pools.seed)
        log.info("helius feed: %d pools known from the stream's minutes", n)
        await asyncio.gather(self._connection(AMM, stop), self._connection(PUMP, stop), self._fetch_loop(stop), self._resolve_loop(stop))

    def status(self) -> dict:
        now_m = time.monotonic()
        return {**{k: int(v) for k, v in self.stats.items()}, "up": self.up(now_m), "connected": {k[:4]: v for k, v in self.connected.items()},
                "fetching": len(self.fetching), "waiting": len(self.waiting), "pools": len(self.pools.map), "watermark": self.wm,
                "amm_age_s": round(now_m - self.last_amm, 2) if self.last_amm > 0.0 else None,
                "amm_trade_age_s": round(now_m - self.last_amm_trade, 2) if self.last_amm_trade > 0.0 else None,
                "lag_s": round(time.time() - self.wm, 2) if self.wm else None}
