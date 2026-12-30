"""PumpAPI live stream and our own feed → per-minute rich candles (Supervisor thread ``pumpstream``).

``wss://stream.pumpapi.io`` is a free, keyless firehose (~400–800 events/s, one connection per IP) whose events are
identical to the replay archive. From Asia it falls behind and reconnects about once a minute, losing ~40 % of the legs
(2026-10-19). A primary feed can take over as the minutes' clock, PumpAPI's own stream staying its backup:
``SOL_FEED=relay`` (ingest/relay_feed.py: PumpAPI's events from our relay near its source, stream_relay/) or
``SOL_FEED=helius`` (ingest/helius_feed.py: the same events decoded from Helius). Each transaction is taken once from
whichever feed brought it first (``Aggregator.ingest_from``), and the backup's clock counts only while the primary is down.
This worker keeps only what the selector needs: SOL-quoted buys and sells in PumpSwap (``pump-amm``) pools
(``FEED_POOLS``; every Meteora DLMM leg is dropped since 2026-10-29) of pump.fun-origin mints (a ``pump`` mint, or a pump.fun graduate
without the suffix: one whose migration the stream saw or ``corpus_meta`` holds, reloaded every 5 minutes), aggregated per
(mint, minute) into the same fields ``train/mature.py``
derives from the archive, with the same filters: legs in a pool created directly rather than by a pump.fun migration
(``createPool`` with ``poolCreatedBy`` other than ``pump``; the owner can pull its unburned liquidity) are dropped — such pools
go to ``pump_pools`` as they are created, and the blocked set is reloaded from that table (archive backfill included) at
start and every 5 minutes —, the pool's quote reserve must lie in 0.001–100,000 SOL, a leg more
than 50× away from the median of the mint's previous 200 legs that UTC day is dropped, and each minute keeps the
pool with the most legs. Minutes are written to ``pump_minutes`` once complete: an event stamped ≥ 2 s after the
minute's end has arrived (event-time watermark) or, once no trade has arrived for 15 s, by wall clock; a leg for a minute
already written is dropped (never merged into it). ``pumpstream_status.flushed_through``
publishes the newest complete minute for the engine the moment it is written (the fly's live orders wait on it).
Every kept leg's price of a coin a Solana book holds also goes to the crash watcher (agent/crash_exit.py) as it arrives.

Lifecycle: ``create`` events go to ``pump_events`` as they arrive; at ``migrate`` a ``corpus_meta`` row is written
with the creation facts and the creator's point-in-time history (``train/corpus_meta.creator_history``, the training
definition); 61 minutes after a graduation its own 60-minute outcome is filled from the stream's minutes so later
graduations by the same creator see it, as in training. A graduation's quote asset goes to ``corpus_meta.grad_quote`` (at the
migration, or for an older graduate from trades in its own pool in another quote: ``corpus_meta.record_grad_quotes``), so its
quote-unit inputs are read as SOL only when they are (``corpus_meta.sol_select``). Minute rows older than ``PUMP_MINUTES_KEEP_DAYS`` are archived
to ``data/corpus/stream/<day>.parquet`` before removal. Database failures keep the data in memory for the next attempt.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import ssl
import statistics
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import certifi
import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import websockets

from .. import config
from ..agent import crash_exit
from ..db.apilog import record_event
from ..db.connection import transaction
from ..logging_setup import setup
from ..train.corpus_meta import CURVE_COLS, blocked_pool_ids, creator_history, curve_facts, pumpfun_graduates, record_grad_quotes
from ..train.flow import minute_wallet_cols

log = logging.getLogger(__name__)
WSOL = "So11111111111111111111111111111111111111112"
# the venues whose legs make live minutes: PumpSwap only. A Meteora DLMM pool's liquidity providers can pull it at any time:
# capitulation buys there lost 32 % a trade (2026-10-23..29), so since 2026-10-29 no DLMM leg is kept, and nothing is bought there
FEED_POOLS = ("pump-amm",)
RESQ_BAND = (0.001, 100000.0)     # train/mature.py: quote_in_pool BETWEEN 0.001 AND 100000
PRICE_BAND = 50.0                  # train/mature.py: within 50x of the trailing median of the mint's previous 200 legs
REF_LEGS = 200
MAX_REF_LEGS_PER_TX = 1            # aggregate per-tx (<= 8) into median price deque so one multi-leg tx cannot evict history
MAX_TX_LEGS = 32                   # bound per-tx breakdown leg count processed by the aggregator
MAX_FUTURE_SKEW_S = 30.0           # reject events stamped more than 30 s ahead of local wall clock
MAX_PAST_SKEW_S = 3600.0           # reject events stamped more than 1 h behind local wall clock
FLUSH_GRACE_S = 2.0
FLUSH_CHECK_S = 0.05         # how often complete minutes are looked for: a written minute is published at once (live money first)
FLUSH_FALLBACK_S = 15.0
HELIUS_GRACE_S = 0.5         # our feed's stamps are its blocks' seconds (+0.9 s) in slot order: a minute is whole at the next second's first event
HOLD_MAX_S = 3.0             # the longest a minute waits for its cut-off transactions and unknown pools (ingest/helius_feed.py)
CLAIM_KEEP_S = 900.0
MAX_PENDING_CREATES = 200_000
MAX_PENDING_GRADS = 10_000
MAX_REF_MINTS = 50_000
MAX_INSIDERS = 50_000
MAX_QUOTE_SEEN = 50_000
MAX_CLAIMS = 500_000


def _txt(v):
    """Postgres text cannot hold NUL bytes; one in a token name would otherwise wedge the create queue."""
    return v.replace("\x00", "") if isinstance(v, str) else v


def _safe_int(v, default: int = 0, *, lo: int = 0, hi: int = (1 << 63) - 1) -> int:
    """Safely coerce an untrusted event integer (e.g. ``block``) without raising on malformed strings or floats."""
    if v is None or isinstance(v, bool):
        return default
    try:
        if isinstance(v, float):
            if not math.isfinite(v):
                return default
            iv = int(v)
        elif isinstance(v, str):
            iv = int(v.strip())
        else:
            iv = int(v)
    except (TypeError, ValueError, OverflowError):
        return default
    return iv if lo <= iv <= hi else default


class Minute:
    __slots__ = ("open", "high", "low", "close", "buy", "sell", "nb", "ns", "traders", "wallets", "resq", "pool_id", "fee_rate")

    def __init__(self, pool_id: str | None = None):
        self.open = None; self.high = -math.inf; self.low = math.inf; self.close = None; self.buy = 0.0; self.sell = 0.0
        self.nb = 0; self.ns = 0; self.traders = set(); self.resq = None; self.pool_id = pool_id; self.fee_rate = None   # the pool fee charged (poolFeeRate)
        self.wallets: dict[str, list[float]] = {}                  # trader → [bought SOL, sold SOL] (train/flow.py)


class Aggregator:
    def __init__(self):
        self.minutes: dict[int, dict[str, dict[str, Minute]]] = defaultdict(lambda: defaultdict(dict))   # minute → mint → pool → Minute
        self.ref: dict[str, deque] = {}; self.ref_day: int | None = None                                  # trailing legs per mint, reset each UTC day
        self.max_event_s = 0.0; self.last_event_wall = 0.0                # newest event time; wall clock of the last trade received
        self.creates: dict[str, dict] = {}                                 # mint → create facts (24 h)
        self.curve: dict[str, dict] = {}                                   # mint → bonding-curve wallets since its create (corpus_meta.curve_facts)
        self.pending_creates: list[tuple[str, dict]] = []                 # creates not yet written to pump_events
        self.blocked: set[str] = set()                                     # pool ids of directly created (custom) PumpSwap pools
        self.grads: set[str] = set()                                       # pump.fun graduates whose mint lacks the "pump" suffix
        self.quote_seen: set[tuple] = set(); self.pending_quotes: list[tuple] = []   # (mint, pool, quote) of graduates' pools in another quote
        self.pending_pools: list[tuple] = []                               # custom pools not yet written to pump_pools
        self.flushed_through: datetime | None = None                       # start of the newest complete minute written
        self.insiders: dict[str, frozenset] = {}                           # mint → creator/bundle/early wallets (token_insiders)
        self.skill: dict | None = None; self.skill_day: str | None = None  # wallet → skill decile for the current UTC day (train/wallet_skill.py)
        self.stats = {"events": 0, "trades": 0, "dropped_band": 0, "dropped_skew": 0, "dropped_late": 0, "dropped_custom_pool": 0, "flushed_minutes": 0, "flushed_rows": 0, "creates": 0, "migrates": 0,
                      "custom_pools": 0, "blocked_pools": 0, "reconnects": 0, "outcomes_filled": 0, "duplicates": 0, "started_at": datetime.now(timezone.utc).isoformat()}
        self.feed = None                                                   # our own feed (ingest/helius_feed.HeliusFeed): the minutes' clock while it is up
        self.wm_pumpapi = 0.0                                              # PumpAPI's newest trade time: the clock while our feed is down
        self.claims: dict[tuple, str] = {}; self.claim_q: deque = deque()  # (signature, pool/kind) -> the feed whose copy was taken
        self.held: dict[int, float] = {}                                   # minute -> when its flush first waited for our feed
        self._pending_grads: deque = deque()                               # offloaded graduation persistence queue
        self._grad_task: asyncio.Task | None = None
        self._locks: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}

    def _get_lock(self, name: str) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        entry = self._locks.get(name)
        if entry is None or entry[0] is not loop:
            lock = asyncio.Lock()
            self._locks[name] = (loop, lock)
            return lock
        return entry[1]

    def key(self, e: dict) -> tuple | None:
        """One transaction's events in one pool (or of one kind): what the two feeds' copies have in common."""
        sig, a = e.get("signature"), e.get("action")
        if not sig:
            return None
        if a in ("buy", "sell"):
            return (sig, "curve", e.get("mint")) if e.get("pool") == "pump" else (sig, e.get("poolId") or "")
        if a in ("create", "migrate"):
            return (sig, a)
        if a == "createPool":
            return (sig, a, e.get("poolId"))
        return None

    def ingest_from(self, e: dict, source: str) -> None:
        """``ingest`` once per transaction across the two feeds: whichever brought it first owns it and the other's
        copies are dropped (a feed may send one transaction as several events of one key: all taken). An event without a
        signature cannot be matched: the backup's is dropped while the primary feed is up."""
        if self.feed is None:                            # PumpAPI alone (config.SOL_FEED = pumpapi)
            return self.ingest(e, source)
        k = self.key(e)
        if k is None:
            if source != getattr(self.feed, "source", "helius") and self.feed.up():
                self.stats["duplicates"] += 1
                return
        else:
            by = self.claims.get(k)
            if by is not None and by != source:
                self.stats["duplicates"] += 1
                return
            if by is None:
                while len(self.claims) >= MAX_CLAIMS and self.claim_q:
                    self.claims.pop(self.claim_q.popleft()[1], None)
                self.claims[k] = source; self.claim_q.append((time.time(), k))
        self.ingest(e, source)

    def expire_claims(self, now: float) -> None:
        while self.claim_q and now - self.claim_q[0][0] > CLAIM_KEEP_S:
            self.claims.pop(self.claim_q.popleft()[1], None)

    def row(self, minute: int, mint: str) -> Minute | None:
        """The minute's candle for a mint: the pool with the most legs (as in training)."""
        pools = self.minutes.get(minute, {}).get(mint)
        return max(pools.values(), key=lambda r: (r.nb + r.ns, r.buy + r.sell)) if pools else None

    def pumpfun(self, mint) -> bool:
        """A pump.fun coin: the ``pump`` suffix, or a graduate without it (its migration seen here or in ``corpus_meta``)."""
        return bool(mint) and (str(mint).endswith("pump") or mint in self.grads)

    def ingest(self, e: dict, source: str = "pumpapi") -> None:
        self.stats["events"] += 1
        a = e.get("action"); pool = e.get("pool"); mint = e.get("mint"); ts = e.get("timestamp")
        now_s = time.time()
        if a == "createPool" and pool == "pump-amm" and (e.get("poolCreatedBy") or "custom") != "pump":
            pid = e.get("poolId")                   # not a pump.fun migration: the owner can pull the liquidity unseen
            if pid:
                ts_dt = None
                if ts is not None:
                    if isinstance(ts, bool):
                        self.stats["dropped_skew"] += 1
                        return
                    try:
                        ts_val = float(ts)
                    except (TypeError, ValueError):
                        self.stats["dropped_skew"] += 1
                        return
                    if not math.isfinite(ts_val) or ts_val <= 0:
                        self.stats["dropped_skew"] += 1
                        return
                    ts_s = ts_val / 1000.0
                    if ts_s > now_s + MAX_FUTURE_SKEW_S or ts_s < now_s - MAX_PAST_SKEW_S:
                        self.stats["dropped_skew"] += 1
                        return
                    ts_dt = datetime.fromtimestamp(ts_s, timezone.utc)
                self.block([pid]); self.stats["custom_pools"] += 1
                self.pending_pools.append((pid, mint, e.get("poolCreatedBy"), ts_dt))
            return
        if ts is None or isinstance(ts, bool) or not mint:
            return
        try:
            ts_val = float(ts)
        except (TypeError, ValueError):
            return
        if not math.isfinite(ts_val) or ts_val <= 0:
            return
        ts_s = ts_val / 1000.0
        if ts_s > now_s + MAX_FUTURE_SKEW_S or ts_s < now_s - MAX_PAST_SKEW_S:
            self.stats["dropped_skew"] += 1
            return
        if a in ("buy", "sell") and pool == "pump":
            self._curve(e)
            return
        if a in ("buy", "sell"):
            if pool not in FEED_POOLS or not self.pumpfun(mint):
                return
            if e.get("quoteMint") != WSOL:
                if pool == "pump-amm":                  # maybe the graduate's own pool, seeded in another quote: its graduation's quote
                    k = (mint, e.get("poolId"), e.get("quoteMint"))
                    if k[1] and k[2] and k not in self.quote_seen:
                        if len(self.quote_seen) >= MAX_QUOTE_SEEN:
                            self.quote_seen.pop()
                        self.quote_seen.add(k); self.pending_quotes.append(k)
                return
            if e.get("poolId") in self.blocked:
                self.stats["dropped_custom_pool"] += 1
                return
            price = e.get("price"); q = e.get("quoteInPool")
            try:
                p = float(price) if price is not None else float("nan")
                qf = float(q) if q is not None else float("nan")
            except (TypeError, ValueError):
                return
            if not math.isfinite(p) or p <= 0 or not math.isfinite(qf) or not (RESQ_BAND[0] <= qf <= RESQ_BAND[1]):
                return
            self.max_event_s = max(self.max_event_s, ts_s); self.last_event_wall = now_s
            if source == "pumpapi":
                self.wm_pumpapi = max(self.wm_pumpapi, ts_s)
            raw_bd = e.get("breakdown")
            if isinstance(raw_bd, list) and raw_bd:
                legs = [b for b in raw_bd[:MAX_TX_LEGS] if isinstance(b, dict)]
            else:
                legs = [{"action": a, "trader": e.get("txSigner"), "quoteAmount": e.get("quoteAmount")}]
            if not legs:
                legs = [{"action": a, "trader": e.get("txSigner"), "quoteAmount": e.get("quoteAmount")}]
            ev_day = int(ts_s // 86400)
            if self.ref_day is None:
                self.ref_day = ev_day
            elif ev_day > self.ref_day:
                self.ref.clear()
                self.ref_day = ev_day
            dq = self.ref.get(mint)
            if dq is None:
                while len(self.ref) >= MAX_REF_MINTS:
                    self.ref.pop(next(iter(self.ref)))
                dq = self.ref[mint] = deque(maxlen=REF_LEGS)
            ok = True
            if dq:
                pref = statistics.median(dq)
                ok = pref / PRICE_BAND <= p <= pref * PRICE_BAND
            if not ok:
                self.stats["dropped_band"] += 1
                return
            for _ in range(min(len(legs), MAX_REF_LEGS_PER_TX)):
                dq.append(p)
            tx_sol = 0.0
            for b in legs:
                try:
                    s_leg = float(b.get("quoteAmount") or 0.0)
                except (TypeError, ValueError):
                    s_leg = 0.0
                if math.isfinite(s_leg) and s_leg > 0:
                    tx_sol += s_leg
            pid = e.get("poolId") or ""
            crash_exit.WATCH.observe(
                mint, ts_s, p,
                pool=pid or None,
                commitment=e.get("commitment") or "processed",
                trade_sol=tx_sol,
                signature=e.get("signature"),
            )                                                # a held coin 25 % under its 5-minute high is sold now (agent/crash_exit.py)
            m = int(ts_s // 60) * 60
            if self.flushed_through is not None and m <= self.flushed_through.timestamp():
                self.stats["dropped_late"] += 1           # its minute is written and consumed; a partial re-write would corrupt it
                return
            row = self.minutes[m][mint].get(pid)
            if row is None:
                row = self.minutes[m][mint][pid] = Minute(pid or None)
            row.open = p if row.open is None else row.open; row.high = max(row.high, p); row.low = min(row.low, p); row.close = p
            for b in legs:
                try:
                    sol = float(b.get("quoteAmount") or 0.0)
                except (TypeError, ValueError):
                    sol = 0.0
                if not math.isfinite(sol) or sol < 0:
                    sol = 0.0
                if b.get("action") == "buy":
                    row.buy += sol; row.nb += 1
                elif b.get("action") == "sell":
                    row.sell += sol; row.ns += 1
                else:
                    continue
                trader = b.get("trader") or e.get("txSigner")          # as replay_pull writes the archive's trader column
                if trader:
                    row.traders.add(trader)
                    row.wallets.setdefault(trader, [0.0, 0.0])[0 if b.get("action") == "buy" else 1] += sol
            row.resq = qf
            if e.get("poolFeeRate") is not None:
                try:
                    fr = float(e["poolFeeRate"])
                except (TypeError, ValueError):
                    fr = float("nan")
                if math.isfinite(fr) and fr >= 0:
                    row.fee_rate = fr
            self.stats["trades"] += 1
        elif a == "create" and pool == "pump":
            c = {"ts": ts_val, "creator": e.get("txSigner"), "dev_sol": e.get("quoteAmount"), "dev_tokens": e.get("initialBuy"), "supply": e.get("supply"),
                 "mayhem": e.get("mayhemMode"), "name": _txt(e.get("name")), "symbol": _txt(e.get("symbol")), "uri": _txt(e.get("uri")), "sig": e.get("signature")}
            self.creates[mint] = c; self.pending_creates.append((mint, c))
            self.curve[mint] = {"slot": _safe_int(e.get("block"), 0), "creator": e.get("txSigner"), "supply": e.get("supply"), "initial_buy": e.get("initialBuy"), "ts": ts_val, "wallets": {}}
            self.stats["creates"] += 1
            if len(self.creates) > 200_000 or len(self.curve) > 200_000:
                cutoff = ts_val - 86_400_000
                self.creates = {k: v for k, v in self.creates.items() if v["ts"] >= cutoff}
                self.curve = {k: v for k, v in self.curve.items() if v["ts"] >= cutoff}
        elif a == "migrate" and pool == "pump-amm":
            self.stats["migrates"] += 1
            if not str(mint).endswith("pump"):
                self.grads.add(mint)                # a pump.fun graduate without the suffix: its PumpSwap legs are universe legs
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is None:
                self.write_creates()                # the creator's own earlier creates must be visible to the history query
                self._graduation(e)
            else:
                custom_grad = "_graduation" in self.__dict__ or type(self)._graduation is not Aggregator._graduation
                snap = (None, None) if custom_grad else self._prepare_graduation(e)
                if len(self._pending_grads) >= MAX_PENDING_GRADS:
                    self._pending_grads.popleft()
                    log.warning("graduation queue full (%d); dropping oldest graduation", MAX_PENDING_GRADS)
                self._pending_grads.append((dict(e), snap[0], snap[1], custom_grad))
                if self._grad_task is None or self._grad_task.done():
                    self._grad_task = loop.create_task(self._drain_graduations())

    def _curve(self, e: dict) -> None:
        """A bonding-curve buy/sell of a token created while the stream ran: per wallet its first buy slot and tokens bought/sold."""
        st = self.curve.get(e.get("mint"))
        if st is None:
            return                                   # created before this process started: the archive fills its facts (fail closed until then)
        slot = _safe_int(e.get("block"), 0)
        raw_bd = e.get("breakdown")
        legs = [b for b in raw_bd[:MAX_TX_LEGS] if isinstance(b, dict)] if isinstance(raw_bd, list) and raw_bd else []
        if not legs:
            legs = [{"action": e.get("action"), "trader": e.get("txSigner"), "tokenAmount": e.get("tokenAmount")}]
        for b in legs:
            w = b.get("trader") or e.get("txSigner")
            if not w:
                continue
            try:
                tok = float(b.get("tokenAmount") or 0.0)
            except (TypeError, ValueError):
                tok = 0.0
            if not math.isfinite(tok) or tok < 0:
                continue
            rec = st["wallets"].setdefault(w, [None, 0.0, 0.0])
            if (b.get("action") or e.get("action")) == "buy":
                rec[1] += tok; rec[0] = slot if rec[0] is None else min(rec[0], slot)
            elif (b.get("action") or e.get("action")) == "sell":
                rec[2] += tok

    def write_creates(self) -> int:
        """Persist creates as they arrive (keyed by signature); on failure they stay queued for the next attempt."""
        rows, self.pending_creates = self.pending_creates, []
        if not rows:
            return 0
        params = [(c["sig"], datetime.fromtimestamp(c["ts"] / 1000, timezone.utc), m, c["creator"], c["dev_sol"], c["dev_tokens"], c["supply"],
                   c["mayhem"], c["name"], c["symbol"], c["uri"]) for m, c in rows if c.get("sig")]
        try:
            _persist_creates(params)
        except Exception:
            self.pending_creates = (rows + self.pending_creates)[-MAX_PENDING_CREATES:]
            log.exception("create rows failed; %d queued for the next attempt", len(self.pending_creates))
            return 0
        return len(rows)

    async def write_creates_async(self) -> int:
        """Offload pending create inserts to a worker thread without blocking the asyncio loop."""
        async with self._get_lock("creates"):
            rows, self.pending_creates = self.pending_creates, []
            if not rows:
                return 0
            params = [(c["sig"], datetime.fromtimestamp(c["ts"] / 1000, timezone.utc), m, c["creator"], c["dev_sol"], c["dev_tokens"], c["supply"],
                       c["mayhem"], c["name"], c["symbol"], c["uri"]) for m, c in rows if c.get("sig")]
            try:
                await asyncio.to_thread(_persist_creates, params)
            except Exception:
                self.pending_creates = (rows + self.pending_creates)[-MAX_PENDING_CREATES:]
                log.exception("create rows failed; %d queued for the next attempt", len(self.pending_creates))
                return 0
            return len(rows)

    def block(self, pool_ids) -> None:
        self.blocked.update(pool_ids); self.stats["blocked_pools"] = len(self.blocked)

    def write_quotes(self) -> int:
        """Graduation quotes learnt from graduates' own pools (``corpus_meta.record_grad_quotes``); kept on failure."""
        rows, self.pending_quotes = self.pending_quotes, []
        if not rows:
            return 0
        try:
            return _persist_quotes(rows)
        except Exception:
            self.pending_quotes = (rows + self.pending_quotes)[-MAX_PENDING_CREATES:]
            log.exception("graduation quotes failed; %d queued for the next attempt", len(self.pending_quotes))
            return 0

    async def write_quotes_async(self) -> int:
        """Offload pending graduation quote updates to a worker thread."""
        async with self._get_lock("quotes"):
            rows, self.pending_quotes = self.pending_quotes, []
            if not rows:
                return 0
            try:
                return await asyncio.to_thread(_persist_quotes, rows)
            except Exception:
                self.pending_quotes = (rows + self.pending_quotes)[-MAX_PENDING_CREATES:]
                log.exception("graduation quotes failed; %d queued for the next attempt", len(self.pending_quotes))
                return 0

    def write_pools(self) -> int:
        """Persist custom pools seen on the stream (training excludes the same pools); on failure they stay queued."""
        rows, self.pending_pools = self.pending_pools, []
        if not rows:
            return 0
        try:
            _persist_pools(rows)
        except Exception:
            self.pending_pools = (rows + self.pending_pools)[-MAX_PENDING_CREATES:]
            log.exception("custom pool rows failed; %d queued for the next attempt", len(self.pending_pools))
            return 0
        return len(rows)

    async def write_pools_async(self) -> int:
        """Offload pending custom pool inserts to a worker thread."""
        async with self._get_lock("pools"):
            rows, self.pending_pools = self.pending_pools, []
            if not rows:
                return 0
            try:
                await asyncio.to_thread(_persist_pools, rows)
            except Exception:
                self.pending_pools = (rows + self.pending_pools)[-MAX_PENDING_CREATES:]
                log.exception("custom pool rows failed; %d queued for the next attempt", len(self.pending_pools))
                return 0
            return len(rows)

    def _prepare_graduation(self, e: dict) -> tuple[dict | None, tuple | None]:
        """Snapshot create and bonding-curve state on the event loop before offloading graduation DB I/O."""
        mint = e["mint"]
        c = dict(self.creates[mint]) if mint in self.creates else None
        st = self.curve.pop(mint, None)
        curve_res = None
        if st is not None:                           # the token's whole curve life was seen: the archive's definition (curve_facts)
            facts, insiders = curve_facts(st["slot"], st["creator"], st["supply"], st["initial_buy"], st["wallets"])
            curve_res = (facts, insiders)
            while len(self.insiders) >= MAX_INSIDERS:
                self.insiders.pop(next(iter(self.insiders)))
            self.insiders[mint] = frozenset(w for w, _ in insiders)
        return c, curve_res

    def _graduation(self, e: dict) -> None:
        c, curve_res = self._prepare_graduation(e)
        _persist_graduation(e, c, curve_res)

    async def _drain_graduations(self) -> None:
        """Serialize create flushes and graduation DB upserts off the asyncio event loop."""
        while self._pending_grads:
            ev, c, curve_res, custom_grad = self._pending_grads.popleft()
            try:
                if "write_creates" in self.__dict__ or type(self).write_creates is not Aggregator.write_creates:
                    await asyncio.to_thread(self.write_creates)
                else:
                    await self.write_creates_async()
                if custom_grad:
                    await asyncio.to_thread(self._graduation, ev)
                else:
                    await asyncio.to_thread(_persist_graduation, ev, c, curve_res)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("graduation worker failed for %s", ev.get("mint"))

    async def drain_graduations(self) -> None:
        """Await any in-flight or queued graduation persistence tasks."""
        while self._grad_task is not None and not self._grad_task.done():
            await self._grad_task
        if self._pending_grads:
            await self._drain_graduations()

    def _prepare_flush(self, before_minute: int) -> tuple[list[int], list[tuple]]:
        """Snapshot completed minutes into immutable DB rows on the event loop."""
        done = sorted(m for m in self.minutes if m < before_minute)
        if not done:
            return [], []
        rows = []
        for m in done:
            ts = datetime.fromtimestamp(m, timezone.utc)
            for mint in self.minutes[m]:
                r = self.row(m, mint)
                if r is None or r.close is None:
                    continue
                wc = minute_wallet_cols(r.wallets, self.insiders.get(mint, frozenset()), self.skill)
                rows.append((mint, ts, r.pool_id, r.open, r.high, r.low, r.close, r.buy, r.sell, r.nb, r.ns, len(r.traders), r.resq, r.fee_rate,
                             wc["n_buyers"], wc["wash_sol"], wc["wash_buy_sol"], wc["top_sell_sol"], wc["insider_sell_sol"], wc["skill_buy"],
                             wc["buy_sq_sol"], wc["sell_sq_sol"], wc["whale_buy_sol"], wc["whale_sell_sol"], wc["skill_sell"]))
        return done, rows

    def _commit_flush(self, done: list[int], n_rows: int) -> int:
        for m in done:
            self.minutes.pop(m, None)
        self.stats["flushed_minutes"] += len(done); self.stats["flushed_rows"] += n_rows
        newest = datetime.fromtimestamp(done[-1], timezone.utc)
        if self.flushed_through is None or newest > self.flushed_through:          # a late event for an old minute never rewinds it
            self.flushed_through = newest
        return n_rows

    def flush(self, before_minute: int) -> int:
        """Write every minute strictly older than ``before_minute`` (seconds). Rows leave memory only after the commit."""
        done, rows = self._prepare_flush(before_minute)
        if not done:
            return 0
        if rows:
            _persist_minutes(rows)
        return self._commit_flush(done, len(rows))

    async def flush_async(self, before_minute: int) -> int:
        """Snapshot completed minutes on the event loop, commit in a worker thread, then release memory."""
        async with self._get_lock("flush"):
            done, rows = self._prepare_flush(before_minute)
            if not done:
                return 0
            if rows:
                await asyncio.to_thread(_persist_minutes, rows)
            return self._commit_flush(done, len(rows))

    def flush_bound(self, now: float) -> int:
        """Minutes strictly before this start are complete. The clock is our feed's while it is up (its newest PumpSwap
        stamp: its events come in slot order), else PumpAPI's event-time watermark, or the wall-clock fallback once no
        trade has arrived for ``FLUSH_FALLBACK_S`` (a lagging stream still delivers the minute's events, so it waits for
        them). A minute whose cut-off transactions or unknown pools our feed is still fetching waits for them, at most
        ``HOLD_MAX_S``."""
        cur = int(now // 60) * 60
        feed = self.feed
        if feed is not None and feed.up():
            wm = int((feed.wm - getattr(feed, "grace_s", HELIUS_GRACE_S)) // 60) * 60
        else:
            wm = int(((self.wm_pumpapi if feed is not None else self.max_event_s) - FLUSH_GRACE_S) // 60) * 60
        if now - self.last_event_wall >= FLUSH_FALLBACK_S:
            wm = max(wm, int((now - FLUSH_FALLBACK_S) // 60) * 60)
        bound = min(cur, wm)
        if feed is not None:
            for m in sorted(m for m, n in feed.pending.items() if n > 0 and m < bound):
                if now - self.held.setdefault(m, now) < HOLD_MAX_S:
                    bound = m
                    break
            for m in [m for m in self.held if m < bound - 600]:
                del self.held[m]
        return bound


def _persist_creates(params: list[tuple]) -> None:
    if not params:
        return
    with transaction() as conn:
        conn.cursor().executemany(
            "INSERT INTO pump_events (sig, ts, action, pool, mint, signer, dev_sol, dev_tokens, supply, mayhem, name, symbol, uri) "
            "VALUES (%s,%s,'create','pump',%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (sig) DO NOTHING",
            params,
        )


def _persist_quotes(rows: list[tuple]) -> int:
    with transaction() as conn:
        return record_grad_quotes(conn, rows)


def _persist_pools(rows: list[tuple]) -> None:
    with transaction() as conn:
        conn.cursor().executemany(
            "INSERT INTO pump_pools (pool_id, mint, created_by, ts, source) VALUES (%s,%s,%s,%s,'stream') ON CONFLICT (pool_id) DO NOTHING",
            rows,
        )


def _persist_minutes(rows: list[tuple]) -> None:
    with transaction() as conn:
        conn.cursor().executemany(
            "INSERT INTO pump_minutes (mint, ts, pool_id, open, high, low, close, buy_sol, sell_sol, n_buys, n_sells, n_traders, resq_sol, fee_rate, "
            "n_buyers, wash_sol, wash_buy_sol, top_sell_sol, insider_sell_sol, skill_buy, "
            "buy_sq_sol, sell_sq_sol, whale_buy_sol, whale_sell_sol, skill_sell) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (mint, ts) DO NOTHING",
            rows,
        )


def _persist_graduation(e: dict, c: dict | None, curve_res: tuple | None) -> None:
    """Persist graduation rows using pre-snapshotted state (safe to run off the asyncio event loop)."""
    mint = e["mint"]; g = datetime.fromtimestamp(e["timestamp"] / 1000, timezone.utc)
    try:
        with transaction() as conn:
            if c is None:                                       # created before this process started: look it up
                r = conn.execute("SELECT sig, ts, signer, dev_sol, dev_tokens, supply, mayhem, name, symbol, uri FROM pump_events WHERE mint = %s AND action = 'create' ORDER BY ts LIMIT 1", (mint,)).fetchone()
                if r:
                    c = {"ts": r["ts"].timestamp() * 1000, "creator": r["signer"], "dev_sol": r["dev_sol"], "dev_tokens": r["dev_tokens"], "supply": r["supply"],
                         "mayhem": r["mayhem"], "name": r["name"], "symbol": r["symbol"], "uri": r["uri"], "sig": r["sig"]}
            conn.execute("INSERT INTO pump_events (sig, ts, action, pool, mint, pool_id, signer, quote_in_pool) VALUES (%s,%s,'migrate','pump-amm',%s,%s,%s,%s) ON CONFLICT (sig) DO NOTHING",
                         (e.get("signature"), g, mint, e.get("poolId"), e.get("txSigner"), e.get("quoteInPool")))
            ct = datetime.fromtimestamp(c["ts"] / 1000, timezone.utc) if c else None
            h = creator_history(conn, c.get("creator") if c else None, ct, g)
            conn.execute("""INSERT INTO corpus_meta (mint, graduated_at, create_ts, creator, dev_sol, dev_tokens, dev_share, supply, mayhem, uri, name, symbol, ttg_min, rq0, pool_id,
                                                     prior_launches, prior_grads, prior_known, prior_rug_share, prior_moon_share, grad_quote)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (mint) DO UPDATE SET
                              graduated_at = COALESCE(corpus_meta.graduated_at, EXCLUDED.graduated_at),
                              create_ts = COALESCE(corpus_meta.create_ts, EXCLUDED.create_ts), creator = COALESCE(corpus_meta.creator, EXCLUDED.creator),
                              dev_sol = COALESCE(corpus_meta.dev_sol, EXCLUDED.dev_sol), dev_tokens = COALESCE(corpus_meta.dev_tokens, EXCLUDED.dev_tokens),
                              dev_share = COALESCE(corpus_meta.dev_share, EXCLUDED.dev_share), supply = COALESCE(corpus_meta.supply, EXCLUDED.supply),
                              mayhem = COALESCE(corpus_meta.mayhem, EXCLUDED.mayhem), uri = COALESCE(corpus_meta.uri, EXCLUDED.uri),
                              name = COALESCE(corpus_meta.name, EXCLUDED.name), symbol = COALESCE(corpus_meta.symbol, EXCLUDED.symbol),
                              ttg_min = COALESCE(corpus_meta.ttg_min, EXCLUDED.ttg_min), rq0 = COALESCE(corpus_meta.rq0, EXCLUDED.rq0), pool_id = COALESCE(corpus_meta.pool_id, EXCLUDED.pool_id),
                              prior_launches = COALESCE(corpus_meta.prior_launches, EXCLUDED.prior_launches), prior_grads = COALESCE(corpus_meta.prior_grads, EXCLUDED.prior_grads),
                              prior_known = COALESCE(corpus_meta.prior_known, EXCLUDED.prior_known), prior_rug_share = COALESCE(corpus_meta.prior_rug_share, EXCLUDED.prior_rug_share),
                              prior_moon_share = COALESCE(corpus_meta.prior_moon_share, EXCLUDED.prior_moon_share),
                              grad_quote = COALESCE(corpus_meta.grad_quote, EXCLUDED.grad_quote), updated_at = now()""",
                         (mint, g, ct, c.get("creator") if c else None, c.get("dev_sol") if c else None, c.get("dev_tokens") if c else None,
                          (float(c["dev_tokens"]) / float(c["supply"])) if c and c.get("dev_tokens") and c.get("supply") else None,
                          c.get("supply") if c else None, c.get("mayhem") if c else None, c.get("uri") if c else None, c.get("name") if c else None, c.get("symbol") if c else None,
                          ((e["timestamp"] - c["ts"]) / 60000.0) if c else None, e.get("quoteInPool"), e.get("poolId"),
                          h["prior_launches"], h["prior_grads"], h["prior_known"], h["prior_rug_share"], h["prior_moon_share"], e.get("quoteMint")))
            conn.execute("INSERT INTO corpus_tokens (mint, graduated_at, grad_slot, source, status) VALUES (%s,%s,%s,'stream','pending') ON CONFLICT (mint) DO NOTHING",
                         (mint, g, _safe_int(e.get("block"), 0)))
            if curve_res is not None:
                facts, insiders = curve_res
                conn.execute("UPDATE corpus_meta SET " + ", ".join(f"{col} = COALESCE({col}, %s)" for col in CURVE_COLS) + ", curve_known = COALESCE(curve_known, true) WHERE mint = %s",
                             (*[facts[col] for col in CURVE_COLS], mint))
                conn.cursor().executemany("INSERT INTO token_insiders (mint, wallet, kind) VALUES (%s,%s,%s) ON CONFLICT (mint, wallet) DO NOTHING",
                                          [(mint, w, k) for w, k in insiders])
    except Exception:
        log.exception("graduation upsert failed for %s", mint)


def fill_outcomes() -> int:
    """Own 60-minute outcome for stream graduations 61+ minutes old, from the stream's minutes (candle files replace it later)."""
    with transaction() as conn:
        todo = conn.execute("""SELECT mint, graduated_at FROM corpus_meta WHERE own_dd60 IS NULL AND graduated_at IS NOT NULL
                               AND graduated_at BETWEEN now() - interval '6 hours' AND now() - interval '61 minutes'""").fetchall()
        n = 0
        for t in todo:
            rows = conn.execute("SELECT close FROM pump_minutes WHERE mint = %s AND ts >= %s AND ts < %s ORDER BY ts",
                                (t["mint"], t["graduated_at"], t["graduated_at"] + timedelta(minutes=60))).fetchall()
            if not rows:
                continue
            closes = [float(r["close"]) for r in rows]; p0 = closes[0]
            if p0 <= 0:
                continue
            conn.execute("UPDATE corpus_meta SET own_dd60 = %s, own_max60 = %s, updated_at = now() WHERE mint = %s AND own_dd60 IS NULL",
                         (min(closes) / p0 - 1.0, max(closes) / p0 - 1.0, t["mint"]))
            n += 1
    return n


def archive_old(keep_days: int) -> int:
    """Archive minute rows older than ``keep_days`` to Parquet, then remove them from the table."""
    cutoff = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=keep_days)
    with transaction() as conn:
        days = [r["d"] for r in conn.execute("SELECT DISTINCT date_trunc('day', ts) AS d FROM pump_minutes WHERE ts < %s", (cutoff,)).fetchall()]
    n = 0
    for d in days:
        with transaction() as conn:
            rows = conn.execute("SELECT * FROM pump_minutes WHERE ts >= %s AND ts < %s ORDER BY mint, ts", (d, d + timedelta(days=1))).fetchall()
            if rows:
                out = config.CORPUS_DIR / "stream"; out.mkdir(parents=True, exist_ok=True)
                path = out / f"{d:%Y-%m-%d}.parquet"; tmp = path.with_name(path.name + ".tmp")
                pq.write_table(pa.Table.from_pylist([dict(r) for r in rows]), tmp, compression="zstd"); tmp.replace(path)
                conn.execute("DELETE FROM pump_minutes WHERE ts >= %s AND ts < %s", (d, d + timedelta(days=1)))
                n += len(rows)
    return n


def _write_status_payload(payload: str) -> None:
    try:
        with transaction() as conn:
            conn.execute("INSERT INTO ui_settings (key, value) VALUES ('pumpstream_status', %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                         (payload,))
    except Exception:
        log.debug("pumpstream status write failed", exc_info=True)


def _status(agg: Aggregator, extra: dict) -> None:
    payload = json.dumps({**agg.stats, **extra, "updated_at": datetime.now(timezone.utc).isoformat()}, default=str)
    _write_status_payload(payload)


async def _status_async(agg: Aggregator, extra: dict) -> None:
    payload = json.dumps({**agg.stats, **extra, "updated_at": datetime.now(timezone.utc).isoformat()}, default=str)
    await asyncio.to_thread(_write_status_payload, payload)


def _logged(name: str, fn, *args):
    try:
        n = fn(*args)
        if n:
            log.info("%s: %d", name, n)
        return n
    except Exception:
        log.exception("%s failed", name)
        return 0


def _fetch_insiders(todo: list[str]) -> dict[str, frozenset] | None:
    try:
        with transaction() as conn:
            rows = conn.execute("SELECT mint, wallet FROM token_insiders WHERE mint = ANY(%s)", (todo,)).fetchall()
    except Exception:
        log.exception("insider load failed; retried in 1 min")
        return None
    got: dict[str, set] = {}
    for r in rows:
        got.setdefault(r["mint"], set()).add(r["wallet"])
    return {m: frozenset(got.get(m, ())) for m in todo}


def _apply_insiders(agg: Aggregator, loaded: dict[str, frozenset] | None) -> None:
    if not loaded:
        return
    for m, wallets in loaded.items():
        if m in agg.insiders:
            continue
        while len(agg.insiders) >= MAX_INSIDERS:
            agg.insiders.pop(next(iter(agg.insiders)))
        agg.insiders[m] = wallets


def _load_insiders(agg: Aggregator) -> None:
    """Insider wallets (creator, bundle, early buyers: token_insiders) of every mint traded today not loaded yet; a token's
    set is fixed at its graduation, so loaded sets are kept."""
    todo = [m for m in agg.ref if m not in agg.insiders]
    if not todo:
        return
    _apply_insiders(agg, _fetch_insiders(todo))


async def _load_insiders_async(agg: Aggregator) -> None:
    todo = [m for m in agg.ref if m not in agg.insiders]
    if not todo:
        return
    loaded = await asyncio.to_thread(_fetch_insiders, todo)
    _apply_insiders(agg, loaded)


def _read_skill_table(day: str) -> dict | None:
    from ..train.mature import SKILL_DIR
    f = SKILL_DIR / f"{day}.parquet"
    if not f.exists():
        have = sorted(SKILL_DIR.glob("????-??-??.parquet")) if SKILL_DIR.exists() else []
        if not have:
            return None
        f = have[-1]              # a shipped table going stale beats none: without one the selector fails closed and the fly's skill inputs read as zero
        log.warning("no wallet skill table for %s: using the newest on disk, %s (skill inputs %d days stale)", day, f.stem,
                    (datetime.fromisoformat(day) - datetime.fromisoformat(f.stem)).days)
    t = pq.read_table(f, columns=["wallet", "bucket"])
    skill = dict(zip(t["wallet"].to_pylist(), t["bucket"].to_pylist()))
    log.info("wallet skill table for %s loaded: %d wallets", day, len(skill))
    return skill


def load_skill(agg: Aggregator, now: float | None = None) -> None:
    """The wallet-skill table of the current UTC day (the file training joins for that day), once per day."""
    day = datetime.fromtimestamp(now or time.time(), timezone.utc).date().isoformat()
    if agg.skill_day == day and agg.skill is not None:
        return
    agg.skill = _read_skill_table(day); agg.skill_day = day


async def _load_skill_async(agg: Aggregator, now: float | None = None) -> None:
    day = datetime.fromtimestamp(now or time.time(), timezone.utc).date().isoformat()
    if agg.skill_day == day and agg.skill is not None:
        return
    try:
        skill = await asyncio.to_thread(_read_skill_table, day)
    except Exception:
        log.exception("wallet skill load failed; retried in 5 min")
        return
    agg.skill = skill; agg.skill_day = day


def _fetch_flushed_through() -> datetime | None:
    try:
        with transaction() as conn:
            r = conn.execute("SELECT value->>'flushed_through' AS ft FROM ui_settings WHERE key = 'pumpstream_status'").fetchone()
            ft = None
            if r and r["ft"]:
                ft = datetime.fromisoformat(r["ft"])
                if ft.tzinfo is None:
                    ft = ft.replace(tzinfo=timezone.utc)
            m = conn.execute("SELECT max(ts) AS t FROM pump_minutes").fetchone()
            if m and m["t"] is not None:
                mt = m["t"] if m["t"].tzinfo is not None else m["t"].replace(tzinfo=timezone.utc)
                ft = mt if ft is None or mt > ft else ft
            return ft
    except Exception:
        log.exception("pumpstream: failed to restore flushed_through from DB")
        return None


def _load_flushed_through(agg: Aggregator) -> None:
    """Restore ``flushed_through`` from Postgres on startup so restarted workers never mix into completed minutes."""
    ft = _fetch_flushed_through()
    if ft is not None and (agg.flushed_through is None or ft > agg.flushed_through):
        agg.flushed_through = ft


async def _load_flushed_through_async(agg: Aggregator) -> None:
    ft = await asyncio.to_thread(_fetch_flushed_through)
    if ft is not None and (agg.flushed_through is None or ft > agg.flushed_through):
        agg.flushed_through = ft


def _fetch_blocked() -> tuple[set[str], set[str]] | None:
    try:
        with transaction() as conn:
            return set(blocked_pool_ids(conn)), set(pumpfun_graduates(conn))
    except Exception:
        log.exception("custom pool load failed; retried in 5 min")
        return None


def _load_blocked(agg: Aggregator) -> None:
    """Union the custom pools in ``pump_pools`` (stream rows and the archive backfill) into the blocked set, and the pump.fun
    graduates without the ``pump`` suffix (``corpus_meta``: the archive's and the stream's migrations) into ``grads``."""
    res = _fetch_blocked()
    if res is not None:
        agg.block(res[0])
        agg.grads.update(res[1])


async def _load_blocked_async(agg: Aggregator) -> None:
    res = await asyncio.to_thread(_fetch_blocked)
    if res is not None:
        agg.block(res[0])
        agg.grads.update(res[1])


async def _pumpapi(stop: threading.Event | None, agg: Aggregator, io: dict) -> None:
    """PumpAPI's stream: every event to the aggregator (our feed's backup while it runs, Aggregator.ingest_from)."""
    ctx = ssl.create_default_context(cafile=certifi.where()); backoff = 1.0
    while not (stop is not None and stop.is_set()):
        try:
            async with websockets.connect(config.PUMPSTREAM_URL, ssl=ctx, max_size=8_000_000, ping_interval=20, ping_timeout=20) as ws:
                log.info("pumpstream connected"); backoff = 1.0; io["connected"] = True
                while not (stop is not None and stop.is_set()):
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=30)
                    except asyncio.TimeoutError:
                        log.warning("pumpstream: no events for 30 s; reconnecting"); break
                    io["last_msg"] = time.monotonic(); io["rate_n"] += 1
                    try:
                        e = orjson.loads(msg)
                    except orjson.JSONDecodeError:
                        continue
                    if isinstance(e, dict):
                        try:
                            agg.ingest_from(e, "pumpapi")
                        except Exception as ex:
                            log.warning("pumpstream: skipping malformed upstream event (%s: %s)", type(ex).__name__, str(ex)[:200])
        except Exception as e:
            agg.stats["reconnects"] += 1; log.warning("pumpstream: %s; reconnecting in %.0fs", e, backoff)
            io["connected"] = False; io["last_error"] = str(e)[:200]
            await asyncio.sleep(backoff); backoff = min(60.0, backoff * 2)
        io["connected"] = False


async def _housekeeping(stop: threading.Event | None, agg: Aggregator, io: dict) -> None:
    """The minutes' flush on its own clock (``FLUSH_CHECK_S``: a feed's reconnect never holds a minute back), the
    engine woken the moment one is written (agent/live_first.minute_published), then the status and the periodic loads."""
    now_m0 = time.monotonic()
    last_pools = now_m0; last_ins = 0.0; last_status = 0.0; last_outcomes = 0.0; last_archive = now_m0 - 3000
    bg: dict[str, asyncio.Task | None] = {"archive": None, "outcomes": None, "blocked": None, "skill": None, "insiders": None}
    while not (stop is not None and stop.is_set()):
        await asyncio.sleep(FLUSH_CHECK_S)
        now = time.time(); now_m = time.monotonic()
        try:
            before = agg.flushed_through
            try:
                await agg.flush_async(agg.flush_bound(now))
            except Exception:
                log.exception("minute flush failed; rows kept for the next attempt")
            published = agg.flushed_through != before
            if published or last_status == 0.0 or now_m - last_status >= 5.0:     # a minute was written: the engine hears of it now, not at the next 5 s status
                await agg.write_creates_async()
                await agg.write_pools_async()
                await agg.write_quotes_async()
                now_m2 = time.monotonic()
                feed_up = bool(agg.feed and agg.feed.up())
                await _status_async(agg, {"events_per_s": io["rate_n"] / max(now_m2 - io["rate_t"], 1e-9), "pending_minutes": len(agg.minutes),
                                          "lag_s": (now_m2 - io["last_msg"]) if io["last_msg"] > 0.0 else None,
                                          "connected": io["connected"] or feed_up, "pumpapi_connected": io["connected"], "last_error": io["last_error"],
                                          "source": agg.feed.source if feed_up else "pumpapi", "feed": agg.feed.status() if agg.feed is not None else None,
                                          "flushed_through": agg.flushed_through.isoformat() if agg.flushed_through else None,
                                          "event_watermark": datetime.fromtimestamp(agg.max_event_s, timezone.utc).isoformat() if agg.max_event_s else None})
                io["rate_n"] = 0; io["rate_t"] = now_m2; last_status = now_m2
                if published:
                    from ..agent import live_first
                    live_first.minute_published()
            agg.expire_claims(now)
            if now_m - last_pools >= 300:
                if bg["blocked"] is None or bg["blocked"].done():      # on a thread: the minutes' flush never waits for the read
                    bg["blocked"] = asyncio.create_task(_load_blocked_async(agg))
                if bg["skill"] is None or bg["skill"].done():
                    bg["skill"] = asyncio.create_task(_load_skill_async(agg, now))
                last_pools = now_m
            if (last_ins == 0.0 or now_m - last_ins >= 60) and (bg["insiders"] is None or bg["insiders"].done()):
                bg["insiders"] = asyncio.create_task(_load_insiders_async(agg)); last_ins = now_m
            if (last_outcomes == 0.0 or now_m - last_outcomes >= 60) and (bg["outcomes"] is None or bg["outcomes"].done()):
                bg["outcomes"] = asyncio.create_task(asyncio.to_thread(_logged, "stream outcomes filled", fill_outcomes)); last_outcomes = now_m
            if now_m - last_archive >= 3600 and (bg["archive"] is None or bg["archive"].done()):
                bg["archive"] = asyncio.create_task(asyncio.to_thread(_logged, "archived old minute rows", archive_old, config.PUMP_MINUTES_KEEP_DAYS)); last_archive = now_m
        except Exception:
            log.exception("pumpstream housekeeping failed (retried at once)")
    for t in bg.values():
        if t is not None:
            try:
                await t
            except Exception:
                pass


async def _run(stop: threading.Event | None, agg: Aggregator) -> None:
    """PumpAPI's stream, a primary feed (config.SOL_FEED = relay: our relay near PumpAPI; helius: our own decoder) that
    is the minutes' clock while up, PumpAPI's own stream its backup, and the flush, side by side."""
    await _load_flushed_through_async(agg)
    await _load_blocked_async(agg)
    await _load_skill_async(agg)
    io = {"connected": False, "last_msg": 0.0, "rate_n": 0, "rate_t": time.monotonic(), "last_error": None}
    jobs = [_pumpapi(stop, agg, io), _housekeeping(stop, agg, io)]
    def emit(events, source):
        for e in events:
            agg.ingest_from(e, source)
    if config.SOL_FEED == "helius":
        from .helius_feed import HeliusFeed
        agg.feed = HeliusFeed(emit, pumpfun=agg.pumpfun)
        jobs.append(agg.feed.run(stop))
    elif config.SOL_FEED == "relay":                    # PumpAPI's events from our relay near its source (stream_relay/)
        from .relay_feed import RelayFeed
        agg.feed = RelayFeed(emit)
        jobs.append(agg.feed.run(stop))
    await asyncio.gather(*jobs)
    await agg.drain_graduations()
    try:
        await agg.flush_async(int(time.time() // 60) * 60)          # completed minutes only; never flush a partial current minute
    except Exception:
        log.exception("final minute flush failed")
    await agg.write_creates_async(); await agg.write_pools_async(); await agg.write_quotes_async()


def main(stop_event: threading.Event | None = None) -> None:
    setup("pumpstream"); agg = Aggregator()
    record_event("info", "pumpstream", "pumpstream started", {"url": config.PUMPSTREAM_URL})
    try:
        asyncio.run(_run(stop_event, agg))
    finally:
        _status(agg, {"connected": False, "stage": "stopped"})
        record_event("info", "pumpstream", "pumpstream stopped", {k: agg.stats.get(k) for k in ("events", "trades", "dropped_band", "dropped_custom_pool", "flushed_rows", "creates",
                                                                                                  "custom_pools", "migrates", "reconnects")})
