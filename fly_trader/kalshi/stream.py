"""The Kalshi live feed — the ``kalshi_stream`` worker: one authenticated websocket, exchange-wide ``ticker``, ``trade``
and ``market_lifecycle_v2`` plus the subaccount's ``fill`` and ``user_orders`` channels, aggregated per (market, UTC
minute) into ``kalshi_minutes`` — the fields the corpus builder derives from the candle and trade archive
(kalshi/mature.bars_from_files): the minute's closing YES bid/ask and sizes, its lowest ask and highest bid, the last
price, cumulative volume and open interest, and the taker flow by side. A minute row exists only for minutes with a
message, as a candle exists only for minutes with activity; the engine carries quotes forward from its own state.

Minutes are written once complete (an event stamped ≥ 2 s after the minute's end has arrived, or 15 s of silence);
``kalshi_stream_status.flushed_through`` publishes the newest complete minute for the engine. Every ticker message also
refreshes ``kalshi_quotes`` (the live top of book the maker arm reads). Lifecycle: ``determined`` /
``settled`` write the result to ``kalshi_markets`` (positions settle and the fly's tags resolve on it); ``created`` /
``activated`` / ``close_date_updated`` queue the market for a REST fetch, so its event and series (category, fee
multiplier) are in the catalogue before the engine scores it. The open-market catalogue is refreshed from REST at start
and hourly. Combo (``KXMVE…``) tickers are not markets of ours and are dropped at the door.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import queue
import ssl
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone

import certifi
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from .. import config
from ..db.apilog import record_event
from ..db.connection import transaction
from ..logging_setup import setup
from . import auth as kalshi_auth
from . import data as D

log = logging.getLogger(__name__)
STATUS_KEY = "kalshi_stream_status"
FLUSH_GRACE_S, FLUSH_FALLBACK_S = 2.0, 15.0
FLUSH_CHECK_S = 0.25         # how often complete minutes are looked for: a written minute is published at once (live money first)
QUOTE_FLUSH_S, STATUS_S, CATALOGUE_S, LIFECYCLE_S, ARCHIVE_S, FILL_CATCHUP_S = 5.0, 5.0, 3600.0, 30.0, 3600.0, 300.0
PUBLIC_CHANNELS = ("ticker", "trade", "market_lifecycle_v2")
PRIVATE_CHANNELS = ("fill", "user_orders")
COMBO_PREFIX = "KXMVE"
SETTLE_EVENTS = ("determined", "settled")
CATALOGUE_EVENTS = ("created", "activated", "close_date_updated", "reactivated")
_TYPE_TO_CHANNEL = {
    "ticker": "ticker",
    "trade": "trade",
    "market_lifecycle_v2": "market_lifecycle_v2",
    "fill": "fill",
    "user_order": "user_orders",
    "user_orders": "user_orders",
    "order": "user_orders",
}


def load_ws_cursor(conn, channel: str) -> dict | None:
    """Read the persisted WebSocket cursor row from ``kalshi_ws_cursors`` for ``channel``, or None."""
    row = conn.execute(
        "SELECT channel, last_seq, last_fill_ts, updated_at FROM kalshi_ws_cursors WHERE channel = %s",
        (str(channel),),
    ).fetchone()
    return dict(row) if row else None


def save_ws_cursor(
    conn,
    channel: str,
    *,
    last_seq: int | None = None,
    last_fill_ts: datetime | None = None,
) -> None:
    """Atomically upsert one channel's persisted cursor in ``kalshi_ws_cursors`` (monotonic ``last_fill_ts``)."""
    conn.execute(
        "INSERT INTO kalshi_ws_cursors (channel, last_seq, last_fill_ts, updated_at) VALUES (%s, %s, %s, now()) "
        "ON CONFLICT (channel) DO UPDATE SET "
        "last_seq = COALESCE(EXCLUDED.last_seq, kalshi_ws_cursors.last_seq), "
        "last_fill_ts = CASE "
        "  WHEN kalshi_ws_cursors.last_fill_ts IS NULL THEN EXCLUDED.last_fill_ts "
        "  WHEN EXCLUDED.last_fill_ts IS NULL THEN kalshi_ws_cursors.last_fill_ts "
        "  ELSE GREATEST(kalshi_ws_cursors.last_fill_ts, EXCLUDED.last_fill_ts) "
        "END, "
        "updated_at = now()",
        (str(channel), last_seq, last_fill_ts),
    )


def _drain_queue(q: queue.Queue) -> list:
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


def _parse_fill_row(msg: dict) -> tuple | None:
    """Normalize a Kalshi V2 WS or REST fill payload into the ``kalshi_fills`` insert tuple."""
    tid = msg.get("trade_id") or msg.get("fill_id")
    oid = msg.get("order_id")
    tk = msg.get("market_ticker") or msg.get("ticker")
    if not (tid and tk):
        return None
    px_c = (
        _cents(msg.get("yes_price_dollars"))
        if msg.get("yes_price_dollars") is not None
        else (_cents(msg.get("price")) if msg.get("price") is not None else _num(msg.get("yes_price"), math.nan))
    )
    fee_c = (
        _cents(msg.get("fee_cost_dollars"))
        if msg.get("fee_cost_dollars") is not None
        else (_cents(msg.get("fee_cost")) if msg.get("fee_cost") is not None else math.nan)
    )
    cnt = _num(msg.get("count_fp")) if "count_fp" in msg else _num(msg.get("count"))
    post_pos = _num(msg.get("post_position_fp") if "post_position_fp" in msg else msg.get("post_position"), math.nan)
    side, act = normalize_fill_side_action(msg)
    ts_raw = msg.get("ts")
    if isinstance(ts_raw, str) and ts_raw:
        try:
            ts_s = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            ts_s = _num(ts_raw, time.time())
    else:
        ts_s = _num(ts_raw, time.time())
    return (
        str(tid),
        str(oid) if oid is not None else None,
        str(tk),
        side,
        px_c,
        cnt,
        fee_c,
        bool(msg.get("is_taker")),
        act,
        float(ts_s),
        post_pos,
        msg.get("subaccount"),
        json.dumps(msg, default=str),
    )


def _cents(v) -> float:
    """A ``*_dollars`` string ('0.4600') as cents (46.0); NaN when absent."""
    try:
        return float(v) * 100.0 if v is not None and v != "" else math.nan
    except (TypeError, ValueError):
        return math.nan


def normalize_fill_side_action(msg: dict) -> tuple[str | None, str | None]:
    """Normalize Kalshi V2 WS & REST fill ``(side, action)`` to logical outcome coordinates:
      - BUY  YES: book_side='bid', outcome_side='yes' -> ('yes', 'buy')
      - BUY  NO : book_side='ask', outcome_side='no'  -> ('no',  'buy')
      - SELL YES: book_side='ask', outcome_side='yes' -> ('yes', 'sell')
      - SELL NO : book_side='bid', outcome_side='no'  -> ('no',  'sell')
    Works identically for both WebSocket fills and REST ``/portfolio/fills``."""
    raw_side = msg.get("side")
    side = msg.get("outcome_side") or raw_side
    book_side = msg.get("book_side")
    act = msg.get("action")
    if side in ("yes", "no") and book_side in ("bid", "ask"):
        act = "buy" if ((side == "yes" and book_side == "bid") or (side == "no" and book_side == "ask")) else "sell"
    elif raw_side and side and raw_side != side and act in ("buy", "sell"):
        act = "buy" if act == "sell" else "sell"
    return side, act


def _num(v, default=0.0) -> float:
    try:
        return float(v) if v is not None and v != "" else default
    except (TypeError, ValueError):
        return default


class KMinute:
    __slots__ = ("yes_bid", "yes_ask", "last", "bid_size", "ask_size", "volume", "oi", "dollar_volume", "ask_low", "bid_high", "taker_yes", "taker_no",
                 "n_trades", "max_trade", "block", "sold_low", "bought_high")

    def __init__(self):
        self.yes_bid = self.yes_ask = self.last = math.nan; self.bid_size = self.ask_size = 0.0; self.volume = self.oi = self.dollar_volume = math.nan
        self.ask_low = math.inf; self.bid_high = -math.inf; self.taker_yes = self.taker_no = 0.0; self.n_trades = 0; self.max_trade = 0.0; self.block = 0.0
        self.sold_low = math.inf; self.bought_high = -math.inf          # YES prices of the minute's taker sales of YES (bought NO) / buys of YES


class Aggregator:
    def __init__(self):
        self._io_lock = threading.Lock()
        self.minutes: dict[int, dict[str, KMinute]] = defaultdict(dict)        # minute start → ticker → KMinute
        self.quotes: dict[str, tuple] = {}; self.dirty: set[str] = set()       # ticker → (ts, yes_bid, yes_ask, bid_size, ask_size, last)
        self.max_event_s = 0.0; self.last_event_wall = 0.0
        self.flushed_through: datetime | None = None
        self._flush_cutoff: float = -math.inf                                  # committed late-frame drop watermark (advanced only in commit_flush)
        self._in_flight_minutes: set[int] = set()                              # popped minutes awaiting DB commit (drop late frames without advancing cutoff)
        self._last_seq: dict[int, int] = {}
        self._channel_by_sid: dict[int, str] = {}
        self._cursor_seq: dict[str, int] = {}
        self._persisted_seq: dict[str, int] = {}
        self._last_fill_ts: float | None = None
        self.seq_gap_detected: bool = False
        self.settled: list[tuple] = []                                            # (ticker, result, settled_ts, event_type)
        self.catalogue_todo: set[str] = set()                                     # tickers to fetch from REST
        # Thread-safe queues marshalling private WS fills & order updates from the WS thread to the DB writer.
        self.fill_queue: queue.Queue[tuple] = queue.Queue()
        self.order_queue: queue.Queue[tuple] = queue.Queue()
        self.stats = {"events": 0, "tickers": 0, "trades": 0, "lifecycle": 0, "fills": 0, "orders": 0, "dropped_late": 0, "dropped_combo": 0,
                      "dropped_bad_side": 0, "dropped_bad_quote": 0, "seq_gaps": 0, "flushed_minutes": 0,
                      "flushed_rows": 0, "reconnects": 0, "settled": 0, "catalogued": 0, "fills_catchup": 0,
                      "started_at": datetime.now(timezone.utc).isoformat()}

    @property
    def fills(self) -> list[tuple]:
        """Thread-safe snapshot of currently queued fill tuples (marshalled via ``fill_queue``)."""
        with self.fill_queue.mutex:
            return list(self.fill_queue.queue)

    @property
    def order_updates(self) -> list[tuple]:
        """Thread-safe snapshot of currently queued order update tuples (marshalled via ``order_queue``)."""
        with self.order_queue.mutex:
            return list(self.order_queue.queue)

    def reset_seq(self) -> None:
        """Clear per-subscription sequence trackers after reconnect/resubscribe."""
        with self._io_lock:
            self._last_seq.clear()
            self._channel_by_sid.clear()
            self.seq_gap_detected = False

    def abort_flush(self, done: list[int]) -> None:
        """Release in-flight minute markers if a batch is permanently abandoned."""
        if done:
            with self._io_lock:
                self._in_flight_minutes.difference_update(done)

    def stats_snapshot(self) -> dict:
        with self._io_lock:
            return dict(self.stats)

    def pop_catalogue_todo(self, limit: int = 200) -> list[str]:
        with self._io_lock:
            todo = sorted(self.catalogue_todo)[:limit]
            self.catalogue_todo.difference_update(todo)
        return todo

    # ---- ingest (caller holds _io_lock inside ingest) ----
    def _minute_locked(self, ts_s: float, ticker: str) -> KMinute | None:
        m = int(ts_s // 60) * 60
        if m in self._in_flight_minutes or m <= self._flush_cutoff or (self.flushed_through is not None and m <= self.flushed_through.timestamp()):
            self.stats["dropped_late"] += 1
            return None
        row = self.minutes[m].get(ticker)
        if row is None:
            row = self.minutes[m][ticker] = KMinute()
        return row

    def _seen_locked(self, ts_s: float) -> None:
        self.max_event_s = max(self.max_event_s, ts_s); self.last_event_wall = time.time()

    def ingest(self, e: dict) -> None:
        t = e.get("type"); msg = e.get("msg") or {}
        if t == "subscribed":
            with self._io_lock:
                self.stats["events"] += 1
                sub_sid = msg.get("sid") if isinstance(msg, dict) else None
                sub_ch = msg.get("channel") if isinstance(msg, dict) else None
                if isinstance(sub_sid, int) and not isinstance(sub_sid, bool) and isinstance(sub_ch, str) and sub_ch:
                    self._channel_by_sid[sub_sid] = sub_ch
            return
        sid = e.get("sid"); seq = e.get("seq")
        with self._io_lock:
            self.stats["events"] += 1
            if isinstance(sid, int) and not isinstance(sid, bool) and isinstance(seq, int) and not isinstance(seq, bool):
                prev_seq = self._last_seq.get(sid)
                if prev_seq is not None:
                    if seq > prev_seq + 1:
                        self.stats["seq_gaps"] += 1
                        self.seq_gap_detected = True
                        log.warning("kalshi stream seq gap on sid=%d: expected %d got %d", sid, prev_seq + 1, seq)
                        return
                    if seq <= prev_seq:
                        return
                self._last_seq[sid] = seq
                chan = self._channel_by_sid.get(sid) or _TYPE_TO_CHANNEL.get(str(t or ""))
                if chan:
                    self._cursor_seq[chan] = seq
            if t == "ticker":
                tk = msg.get("market_ticker")
                if not tk or tk.startswith(COMBO_PREFIX):
                    self.stats["dropped_combo"] += bool(tk); return
                ts_s = _num(msg.get("ts_ms"), 0.0) / 1000.0 or _num(msg.get("ts"), 0.0)
                if ts_s <= 0:
                    return
                self._seen_locked(ts_s); self.stats["tickers"] += 1
                yb, ya, px = _cents(msg.get("yes_bid_dollars")), _cents(msg.get("yes_ask_dollars")), _cents(msg.get("price_dollars"))
                if "yes_bid_dollars" not in msg and msg.get("yes_bid") is not None:                    # the older cents fields
                    yb, ya, px = _num(msg.get("yes_bid"), math.nan), _num(msg.get("yes_ask"), math.nan), _num(msg.get("price"), math.nan)
                # Reject crossed/locked frames (bid >= ask) and empty-book 0/100 sentinel quotes before updating
                # yes_ask_low / yes_bid_high extremes so phantom maker fills can never fire.
                if math.isfinite(yb) and math.isfinite(ya) and yb >= ya:
                    self.stats["dropped_bad_quote"] += 1
                    return
                yb_valid = math.isfinite(yb) and 0.0 < yb < 100.0
                ya_valid = math.isfinite(ya) and 0.0 < ya < 100.0
                if not yb_valid and not ya_valid:
                    self.stats["dropped_bad_quote"] += 1
                    return
                yb_clean = yb if yb_valid else math.nan
                ya_clean = ya if ya_valid else math.nan
                px_clean = px if (math.isfinite(px) and 0.0 < px < 100.0) else math.nan
                bs, as_ = _num(msg.get("yes_bid_size_fp")), _num(msg.get("yes_ask_size_fp"))
                row = self._minute_locked(ts_s, tk)
                if row is not None:
                    row.yes_bid, row.yes_ask, row.bid_size, row.ask_size = yb_clean, ya_clean, bs, as_
                    if math.isfinite(px_clean):
                        row.last = px_clean
                    row.volume = _num(msg.get("volume_fp"), row.volume); row.oi = _num(msg.get("open_interest_fp"), row.oi)
                    row.dollar_volume = _num(msg.get("dollar_volume"), row.dollar_volume)
                    if ya_valid:
                        row.ask_low = min(row.ask_low, ya_clean)
                    if yb_valid:
                        row.bid_high = max(row.bid_high, yb_clean)
                self.quotes[tk] = (ts_s, yb_clean, ya_clean, bs, as_, px_clean); self.dirty.add(tk)
            elif t == "trade":
                tk = msg.get("market_ticker")
                if not tk or tk.startswith(COMBO_PREFIX):
                    return
                ts_s = _num(msg.get("ts_ms"), 0.0) / 1000.0 or _num(msg.get("ts"), 0.0)
                if ts_s <= 0:
                    return
                self._seen_locked(ts_s); self.stats["trades"] += 1
                px = _cents(msg.get("yes_price_dollars")) if "yes_price_dollars" in msg else _num(msg.get("yes_price"), math.nan)
                cnt = _num(msg.get("count_fp")) if "count_fp" in msg else _num(msg.get("count"))
                row = self._minute_locked(ts_s, tk)
                if row is None:
                    return
                tside = msg.get("taker_side")
                if tside == "yes":
                    row.taker_yes += cnt
                    if math.isfinite(px) and 0 < px < 100:
                        row.bought_high = max(row.bought_high, px)
                elif tside == "no":
                    row.taker_no += cnt
                    if math.isfinite(px) and 0 < px < 100:
                        row.sold_low = min(row.sold_low, px)
                else:
                    self.stats["dropped_bad_side"] += 1
                    log.warning("kalshi stream trade %s has invalid taker_side=%r; skipping", tk, tside)
                    return
                row.n_trades += 1; row.max_trade = max(row.max_trade, cnt)
                if msg.get("is_block_trade"):
                    row.block += cnt
                if math.isfinite(px) and 0 < px < 100:
                    row.last = px
            elif t == "market_lifecycle_v2":
                self.stats["lifecycle"] += 1
                tk = msg.get("market_ticker"); ev = msg.get("event_type") or ""
                if not tk or tk.startswith(COMBO_PREFIX):
                    return
                if ev in SETTLE_EVENTS or msg.get("result"):
                    self.settled.append((tk, msg.get("result"), _num(msg.get("settled_ts") or msg.get("determination_ts") or msg.get("ts"), 0.0) or time.time(), ev or "settled",
                                         _num(msg.get("close_ts"), 0.0) or None))
                elif ev in CATALOGUE_EVENTS or not ev:
                    self.catalogue_todo.add(tk)
            elif t == "fill":
                self.stats["fills"] += 1
                parsed = _parse_fill_row(msg)
                if parsed is not None:
                    self.fill_queue.put(parsed)
            elif t in ("user_order", "user_orders", "order"):
                self.stats["orders"] += 1
                o = msg.get("order") or msg
                if o.get("order_id"):
                    self.order_queue.put((o.get("order_id"), o.get("status"), _num(o.get("fill_count_fp") if "fill_count_fp" in o else o.get("fill_count"), math.nan),
                                          _num(o.get("remaining_count_fp") if "remaining_count_fp" in o else o.get("remaining_count"), math.nan), json.dumps(o, default=str)))

    # ---- persistence ----
    def prepare_flush(self, before_minute: int) -> tuple[list[int], list[tuple]]:
        """Atomically pop complete minutes (< ``before_minute``) into DB rows under ``_io_lock`` so the actual Postgres
        ``executemany`` can run in a worker thread without blocking WebSocket ping/pong keepalives."""
        with self._io_lock:
            done = sorted(m for m in self.minutes if m < before_minute)
            if not done:
                return [], []
            popped = [(m, self.minutes.pop(m)) for m in done]
            self._in_flight_minutes.update(done)
        rows: list[tuple] = []
        for m, bucket in popped:
            ts = datetime.fromtimestamp(m, timezone.utc)
            for tk, r in bucket.items():
                f = lambda v: (v if math.isfinite(v) else None)
                rows.append((tk, ts, f(r.yes_bid), f(r.yes_ask), f(r.last), r.bid_size, r.ask_size, f(r.volume), f(r.oi), f(r.dollar_volume),
                             r.taker_yes, r.taker_no, r.n_trades, r.max_trade, r.block, f(r.ask_low), f(r.bid_high), f(r.sold_low), f(r.bought_high)))
        return done, rows

    def commit_flush(self, done: list[int], rows: list[tuple]) -> int:
        """Write one popped minute batch to ``kalshi_minutes`` and advance ``_flush_cutoff`` / ``flushed_through`` only after commit."""
        if not done:
            return 0
        if rows:
            with transaction() as conn:
                conn.cursor().executemany(
                    "INSERT INTO kalshi_minutes (ticker, ts, yes_bid, yes_ask, last, bid_size, ask_size, volume_fp, open_interest_fp, dollar_volume, taker_buy_yes, taker_buy_no, "
                    "n_trades, max_trade, block_contracts, yes_ask_low, yes_bid_high, yes_sold_low, yes_bought_high) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT (ticker, ts) DO UPDATE SET yes_bid = COALESCE(EXCLUDED.yes_bid, kalshi_minutes.yes_bid), yes_ask = COALESCE(EXCLUDED.yes_ask, kalshi_minutes.yes_ask), "
                    "last = COALESCE(EXCLUDED.last, kalshi_minutes.last), bid_size = EXCLUDED.bid_size, ask_size = EXCLUDED.ask_size, "
                    "volume_fp = COALESCE(EXCLUDED.volume_fp, kalshi_minutes.volume_fp), open_interest_fp = COALESCE(EXCLUDED.open_interest_fp, kalshi_minutes.open_interest_fp), "
                    "dollar_volume = COALESCE(EXCLUDED.dollar_volume, kalshi_minutes.dollar_volume), taker_buy_yes = kalshi_minutes.taker_buy_yes + EXCLUDED.taker_buy_yes, "
                    "taker_buy_no = kalshi_minutes.taker_buy_no + EXCLUDED.taker_buy_no, n_trades = kalshi_minutes.n_trades + EXCLUDED.n_trades, "
                    "max_trade = greatest(kalshi_minutes.max_trade, EXCLUDED.max_trade), block_contracts = kalshi_minutes.block_contracts + EXCLUDED.block_contracts, "
                    "yes_ask_low = least(kalshi_minutes.yes_ask_low, EXCLUDED.yes_ask_low), yes_bid_high = greatest(kalshi_minutes.yes_bid_high, EXCLUDED.yes_bid_high), "
                    "yes_sold_low = least(kalshi_minutes.yes_sold_low, EXCLUDED.yes_sold_low), yes_bought_high = greatest(kalshi_minutes.yes_bought_high, EXCLUDED.yes_bought_high)", rows)
        with self._io_lock:
            self._flush_cutoff = max(self._flush_cutoff, float(done[-1]))
            self._in_flight_minutes.difference_update(done)
            self.stats["flushed_minutes"] += len(done); self.stats["flushed_rows"] += len(rows)
            newest = datetime.fromtimestamp(done[-1], timezone.utc)
            if self.flushed_through is None or newest > self.flushed_through:
                self.flushed_through = newest
        return len(rows)

    def flush(self, before_minute: int) -> int:
        done, rows = self.prepare_flush(before_minute)
        if not done:
            return 0
        try:
            return self.commit_flush(done, rows)
        except Exception:
            log.exception("minute flush failed for %d rows", len(rows))
            raise

    def flush_bound(self, now: float) -> int:
        with self._io_lock:
            max_ev = self.max_event_s
            last_wall = self.last_event_wall
        cur = int(now // 60) * 60
        wm = int((max_ev - FLUSH_GRACE_S) // 60) * 60
        if now - last_wall >= FLUSH_FALLBACK_S:
            wm = max(wm, int((now - FLUSH_FALLBACK_S) // 60) * 60)
        return min(cur, wm)

    def write_quotes(self) -> int:
        with self._io_lock:
            todo = self.dirty
            self.dirty = set()
            snap = {tk: self.quotes.get(tk) for tk in todo}
        rows = []
        for tk in todo:
            q = snap.get(tk)
            if q is None:
                continue
            ts_s, yb, ya, bs, as_, px = q
            mid = (yb + ya) / 2.0 if math.isfinite(yb) and math.isfinite(ya) else None
            rows.append((tk, datetime.fromtimestamp(ts_s, timezone.utc), yb if math.isfinite(yb) else None, ya if math.isfinite(ya) else None, mid, bs, as_, px if math.isfinite(px) else None))
        if not rows:
            return 0
        try:
            with transaction() as conn:
                conn.cursor().executemany("INSERT INTO kalshi_quotes (ticker, ts, yes_bid, yes_ask, mid, bid_size, ask_size, last) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                                          "ON CONFLICT (ticker) DO UPDATE SET ts = EXCLUDED.ts, yes_bid = EXCLUDED.yes_bid, yes_ask = EXCLUDED.yes_ask, mid = EXCLUDED.mid, "
                                          "bid_size = EXCLUDED.bid_size, ask_size = EXCLUDED.ask_size, last = COALESCE(EXCLUDED.last, kalshi_quotes.last), updated_at = now()", rows)
        except Exception:
            with self._io_lock:
                self.dirty |= todo
            log.exception("quote upsert failed; %d quotes retried", len(todo))
            return 0
        return len(rows)

    def write_settlements(self) -> int:
        with self._io_lock:
            rows = self.settled
            self.settled = []
        if not rows:
            return 0
        need_cat: list[str] = []
        try:
            with transaction() as conn:
                for tk, result, ts_s, ev, close_ts in rows:
                    conn.execute("INSERT INTO kalshi_markets (ticker, status, result, settlement_ts, source) VALUES (%s,%s,%s,%s,'stream') ON CONFLICT (ticker) DO UPDATE SET "
                                 "status = EXCLUDED.status, result = COALESCE(EXCLUDED.result, kalshi_markets.result), settlement_ts = COALESCE(EXCLUDED.settlement_ts, kalshi_markets.settlement_ts), "
                                 "close_time = COALESCE(kalshi_markets.close_time, %s), updated_at = now()",
                                 (tk, ev, result if result in ("yes", "no") else None, datetime.fromtimestamp(ts_s, timezone.utc), datetime.fromtimestamp(close_ts, timezone.utc) if close_ts else None))
                    if result not in ("yes", "no"):
                        need_cat.append(tk)                 # the result comes with the market fetch when the message lacks it
        except Exception:
            with self._io_lock:
                self.settled = rows + self.settled
            log.exception("settlement rows failed; %d retried", len(rows))
            return 0
        with self._io_lock:
            if need_cat:
                self.catalogue_todo.update(need_cat)
            self.stats["settled"] += len(rows)
        return len(rows)

    def write_private(self) -> int:
        fills = _drain_queue(self.fill_queue)
        orders = _drain_queue(self.order_queue)
        with self._io_lock:
            dirty_cursors = {ch: seq for ch, seq in self._cursor_seq.items() if self._persisted_seq.get(ch) != seq}
        if not fills and not orders and not dirty_cursors:
            return 0
        max_fill_ts_s: float | None = None
        for rec in fills:
            ts_v = rec[9]
            if isinstance(ts_v, (int, float)) and math.isfinite(ts_v):
                max_fill_ts_s = ts_v if max_fill_ts_s is None else max(max_fill_ts_s, float(ts_v))
        try:
            with transaction() as conn:
                if fills:
                    conn.cursor().executemany(
                        "INSERT INTO kalshi_fills (trade_id, order_id, book, ticker, side, price_cents, count, fee_cents, is_taker, action, ts, post_position, raw) "
                        "SELECT %s, %s, o.book, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s FROM (SELECT %s::text AS oid) q LEFT JOIN kalshi_orders o ON o.order_id = q.oid "
                        "ON CONFLICT (trade_id) DO NOTHING",
                        [(tid, oid, tk, side, px, cnt, fee if math.isfinite(fee) else None, taker, act, datetime.fromtimestamp(ts_s, timezone.utc), pp if math.isfinite(pp) else None, raw, oid)
                         for tid, oid, tk, side, px, cnt, fee, taker, act, ts_s, pp, sub, raw in fills if tid and tk])
                if orders:
                    # Update exchange-reported fill_count/remaining without touching booked_fill_count
                    # (booked_fill_count is maintained exclusively by KalshiLiveMirror.maker_fills()).
                    conn.cursor().executemany("UPDATE kalshi_orders SET status = COALESCE(%s, status), fill_count = COALESCE(%s, fill_count), remaining = COALESCE(%s, remaining), "
                                              "response = %s::jsonb, updated_at = now() WHERE order_id = %s",
                                              [(st, fc if math.isfinite(fc) else None, rem if math.isfinite(rem) else None, raw, oid) for oid, st, fc, rem, raw in orders])
                fill_dt = datetime.fromtimestamp(max_fill_ts_s, timezone.utc) if max_fill_ts_s is not None else None
                if fill_dt is not None or "fill" in dirty_cursors:
                    save_ws_cursor(conn, "fill", last_seq=dirty_cursors.get("fill"), last_fill_ts=fill_dt)
                for ch, seq in dirty_cursors.items():
                    if ch != "fill":
                        save_ws_cursor(conn, ch, last_seq=seq)
        except Exception:
            for item in fills:
                self.fill_queue.put(item)
            for item in orders:
                self.order_queue.put(item)
            log.exception("fill/order rows failed; re-queued %d fill(s) and %d order update(s)", len(fills), len(orders))
            return 0
        with self._io_lock:
            self._persisted_seq.update(dirty_cursors)
            if max_fill_ts_s is not None:
                self._last_fill_ts = max_fill_ts_s if self._last_fill_ts is None else max(self._last_fill_ts, max_fill_ts_s)
        return len(fills) + len(orders)


def catchup_fills_rest(
    rest=None,
    *,
    subaccount: int | None = None,
    lookback_s: float = 3600.0,
    agg: Aggregator | None = None,
) -> int:
    """Catch up any missed fills via REST ``GET /portfolio/fills`` starting from the persisted
    ``kalshi_ws_cursors('fill').last_fill_ts`` (minus a 60 s overlap window), strictly deduplicated by
    ``kalshi_fills.trade_id`` (``ON CONFLICT (trade_id) DO NOTHING``)."""
    from .client import rest as _rest
    rest = rest or _rest()
    sub = config.KALSHI_SUBACCOUNT if subaccount is None else int(subaccount)
    with transaction() as conn:
        cur = load_ws_cursor(conn, "fill")
    if cur and cur.get("last_fill_ts") is not None:
        min_ts = max(0, int(cur["last_fill_ts"].timestamp()) - 60)
    else:
        min_ts = max(0, int(time.time() - float(lookback_s)))
    raw_fills = rest.fills(subaccount=sub, min_ts=min_ts) or []
    parsed_rows = []
    max_ts_s: float | None = None
    for f in raw_fills:
        row = _parse_fill_row(f)
        if row is None or not math.isfinite(row[4]):
            continue
        parsed_rows.append(row)
        if math.isfinite(row[9]):
            max_ts_s = row[9] if max_ts_s is None else max(max_ts_s, float(row[9]))
    inserted = 0
    with transaction() as conn:
        for tid, oid, tk, side, px, cnt, fee, taker, act, ts_s, pp, _sub, raw in parsed_rows:
            res = conn.execute(
                "INSERT INTO kalshi_fills (trade_id, order_id, book, ticker, side, price_cents, count, fee_cents, is_taker, action, ts, post_position, raw) "
                "SELECT %s, %s, o.book, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s FROM (SELECT %s::text AS oid) q LEFT JOIN kalshi_orders o ON o.order_id = q.oid "
                "ON CONFLICT (trade_id) DO NOTHING RETURNING trade_id",
                (tid, oid, tk, side, px, cnt, fee if math.isfinite(fee) else None, taker, act,
                 datetime.fromtimestamp(ts_s, timezone.utc), pp if math.isfinite(pp) else None, raw, oid),
            ).fetchone()
            if res is not None:
                inserted += 1
        if max_ts_s is not None:
            save_ws_cursor(conn, "fill", last_fill_ts=datetime.fromtimestamp(max_ts_s, timezone.utc))
    if agg is not None:
        with agg._io_lock:
            agg.stats["fills_catchup"] = agg.stats.get("fills_catchup", 0) + inserted
            if max_ts_s is not None:
                agg._last_fill_ts = max_ts_s if agg._last_fill_ts is None else max(agg._last_fill_ts, max_ts_s)
    return inserted


# ---------------------------------------------------------------- the catalogue (REST, in a thread)
def refresh_open_markets(rest=None, stop: threading.Event | None = None) -> int:
    """Every open non-combo market into ``kalshi_markets`` with its event and series (the engine's universe and metadata)."""
    from .client import rest as _rest
    from .history import _known_events, _known_series, ensure_catalogue
    rest = rest or _rest(); n = 0
    with transaction() as conn:
        known_e, known_s = _known_events(conn), _known_series(conn)
    for page in rest.markets(status="open", mve_filter="exclude"):
        if stop is not None and stop.is_set():
            break
        with transaction() as conn:
            D.upsert_markets(conn, page, "stream")
            ensure_catalogue(rest, conn, {m["event_ticker"] for m in page if m.get("event_ticker")}, known_e, known_s)
        n += len(page)
    return n


def fetch_markets(tickers: list[str], rest=None) -> int:
    """Markets the lifecycle channel announced (or settled without a result): one GET each, with event and series."""
    from .client import KalshiApiError, rest as _rest
    from .history import _known_events, _known_series, ensure_catalogue
    rest = rest or _rest(); n = 0
    with transaction() as conn:
        known_e, known_s = _known_events(conn), _known_series(conn)
    for tk in tickers:
        try:
            m = rest.market(tk) or {}                       # KalshiRest.market already unwraps {"market": ...}
        except KalshiApiError as e:
            log.warning("market %s: %s", tk, e); continue
        if not m.get("ticker"):
            continue
        with transaction() as conn:
            D.upsert_markets(conn, [m], "stream")
            if m.get("event_ticker"):
                ensure_catalogue(rest, conn, {m["event_ticker"]}, known_e, known_s)
        n += 1
    return n


def archive_old(keep_days: int) -> int:
    """Minute rows older than ``keep_days`` go to ``data/kalshi/stream/<day>.parquet`` (one file per UTC day), then out of
    the table: at ~9,000 quoted markets a minute the table would otherwise grow by ~13 M rows a day."""
    from datetime import timedelta
    cutoff = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=keep_days)
    with transaction() as conn:
        days = [r["d"] for r in conn.execute("SELECT DISTINCT date_trunc('day', ts) AS d FROM kalshi_minutes WHERE ts < %s", (cutoff,)).fetchall()]
    n = 0
    for d in days:
        with transaction() as conn:
            rows = conn.execute("SELECT * FROM kalshi_minutes WHERE ts >= %s AND ts < %s ORDER BY ticker, ts", (d, d + timedelta(days=1))).fetchall()
            if rows:
                out = config.KALSHI_DIR / "stream"; out.mkdir(parents=True, exist_ok=True)
                path = out / f"{d:%Y-%m-%d}.parquet"; tmp = path.with_name(path.name + ".tmp")
                pq.write_table(pa.Table.from_pylist([dict(r) for r in rows]), tmp, compression="zstd"); tmp.replace(path)
                conn.execute("DELETE FROM kalshi_minutes WHERE ts >= %s AND ts < %s", (d, d + timedelta(days=1)))
                n += len(rows)
    return n


def _status(agg: Aggregator, extra: dict) -> None:
    try:
        stats_snap = agg.stats_snapshot()
        with transaction() as conn:
            conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                         (STATUS_KEY, json.dumps({**stats_snap, **extra, "updated_at": datetime.now(timezone.utc).isoformat()}, default=str)))
    except Exception:
        log.debug("kalshi stream status write failed", exc_info=True)


def auth_headers(ws_url: str | None = None, ts_ms: int | None = None) -> dict | None:
    if not (config.KALSHI_API_KEY_ID and config.KALSHI_PRIVATE_KEY_PATH):
        return None
    url = ws_url or config.KALSHI_WS_URL
    return kalshi_auth.sign_headers(config.KALSHI_API_KEY_ID, config.KALSHI_PRIVATE_KEY_PATH, "GET", url, ts_ms=ts_ms)


def subscribe_commands(private: bool) -> list[dict]:
    chans = list(PUBLIC_CHANNELS) + (list(PRIVATE_CHANNELS) if private else [])
    return [{"id": i, "cmd": "subscribe", "params": {"channels": [c]}} for i, c in enumerate(chans, start=1)]


def _logged(name: str, fn, *args, **kwargs):
    try:
        n = fn(*args, **kwargs)
        if n:
            log.info("%s: %d", name, n)
        return n
    except Exception:
        log.exception("%s failed", name)
        return 0


async def _run(stop: threading.Event | None, agg: Aggregator) -> None:
    import websockets
    ctx = ssl.create_default_context(cafile=certifi.where()); backoff = 1.0
    if auth_headers() is None:
        raise RuntimeError("the Kalshi websocket needs KALSHI_API_KEY_ID and a readable KALSHI_PRIVATE_KEY_PATH")
    private = config.KALSHI_SUBACCOUNT > 0 and config.KALSHI_LIVE_ENABLED
    last_status = last_flush = last_quotes = last_life = last_fill_catchup = 0.0; last_cat = time.time() - CATALOGUE_S + 30; last_msg = 0.0; rate_n = 0; rate_t = time.time()
    bg: dict[str, asyncio.Task | None] = {"catalogue": None, "fetch": None, "archive": None, "fills_catchup": None}; last_archive = time.time() - ARCHIVE_S + 120
    while not (stop is not None and stop.is_set()):
        try:
            headers = auth_headers()                          # signed with the current timestamp: a reconnect with the first handshake's signature is refused (401)
            async with websockets.connect(config.KALSHI_WS_URL, additional_headers=headers, ssl=ctx, open_timeout=15, max_queue=None, ping_interval=20, ping_timeout=60) as ws:
                agg.reset_seq()
                for cmd in subscribe_commands(private):
                    await ws.send(json.dumps(cmd))
                if private and (bg["fills_catchup"] is None or bg["fills_catchup"].done()):
                    bg["fills_catchup"] = asyncio.create_task(
                        asyncio.to_thread(_logged, "REST fill catch-up on connect", catchup_fills_rest, None, subaccount=config.KALSHI_SUBACCOUNT, agg=agg)
                    )
                    last_fill_catchup = time.time()
                log.info("kalshi stream connected (%s)", "public + private channels" if private else "public channels"); backoff = 1.0
                while not (stop is not None and stop.is_set()):
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                    except asyncio.TimeoutError:
                        log.warning("kalshi stream: no messages for 30 s; reconnecting"); break
                    last_msg = time.time(); rate_n += 1
                    try:
                        e = orjson.loads(raw)
                    except orjson.JSONDecodeError:
                        continue
                    if isinstance(e, dict):
                        if e.get("type") == "error":
                            log.warning("kalshi stream error frame: %s", str(e)[:300])
                        else:
                            agg.ingest(e)
                            if agg.seq_gap_detected:
                                log.warning("kalshi stream: sequence gap detected; reconnecting")
                                agg.reset_seq()
                                break
                    now = time.time()
                    if not agg.fill_queue.empty() or not agg.order_queue.empty():
                        agg.write_private()
                    if now - last_flush >= FLUSH_CHECK_S:
                        before = agg.flushed_through
                        try:
                            agg.flush(agg.flush_bound(now))
                        except Exception:
                            log.exception("minute flush failed; rows kept for the next attempt")
                        last_flush = now
                        if agg.flushed_through != before:
                            last_status = 0.0      # a minute was written: the engine hears of it now, not at the next 5 s status
                    if now - last_quotes >= QUOTE_FLUSH_S:
                        agg.write_quotes(); agg.write_settlements(); agg.write_private(); last_quotes = now
                    if private and now - last_fill_catchup >= FILL_CATCHUP_S and (bg["fills_catchup"] is None or bg["fills_catchup"].done()):
                        bg["fills_catchup"] = asyncio.create_task(
                            asyncio.to_thread(_logged, "REST fill catch-up periodic sweep", catchup_fills_rest, None, subaccount=config.KALSHI_SUBACCOUNT, agg=agg)
                        )
                        last_fill_catchup = now
                    if now - last_life >= LIFECYCLE_S and (bg["fetch"] is None or bg["fetch"].done()):
                        todo = agg.pop_catalogue_todo(200)
                        if todo:
                            bg["fetch"] = asyncio.create_task(asyncio.to_thread(_logged, "markets fetched from the lifecycle channel", fetch_markets, todo)); last_life = now
                    if now - last_cat >= CATALOGUE_S and (bg["catalogue"] is None or bg["catalogue"].done()):
                        bg["catalogue"] = asyncio.create_task(asyncio.to_thread(_logged, "open markets refreshed", refresh_open_markets, None, stop)); last_cat = now
                    if now - last_archive >= ARCHIVE_S and (bg["archive"] is None or bg["archive"].done()):
                        bg["archive"] = asyncio.create_task(asyncio.to_thread(_logged, "archived old Kalshi minute rows", archive_old, config.KALSHI_MINUTES_KEEP_DAYS)); last_archive = now
                    if now - last_status >= STATUS_S:
                        with agg._io_lock:
                            pending_min = len(agg.minutes)
                            tickers_q = len(agg.quotes)
                            cat_todo = len(agg.catalogue_todo)
                            ft = agg.flushed_through
                            max_ev = agg.max_event_s
                        _status(agg, {"events_per_s": rate_n / max(now - rate_t, 1e-9), "pending_minutes": pending_min, "lag_s": now - last_msg, "connected": True,
                                      "tickers_quoted": tickers_q, "catalogue_todo": cat_todo, "private": private,
                                      "flushed_through": ft.isoformat() if ft else None,
                                      "event_watermark": datetime.fromtimestamp(max_ev, timezone.utc).isoformat() if max_ev else None})
                        rate_n = 0; rate_t = now; last_status = now
        except Exception as e:
            with agg._io_lock:
                agg.stats["reconnects"] += 1
            log.warning("kalshi stream: %s; reconnecting in %.0fs", e, backoff)
            _status(agg, {"connected": False, "last_error": str(e)[:200]})
            await asyncio.sleep(backoff); backoff = min(60.0, backoff * 2)
    for t in bg.values():
        if t is not None:
            try:
                await t
            except Exception:
                pass
    try:
        agg.flush(int(time.time() // 60) * 60 + 60)
    except Exception:
        log.exception("final minute flush failed")
    agg.write_quotes(); agg.write_settlements(); agg.write_private()


def main(stop_event: threading.Event | None = None) -> None:
    setup("kalshi_stream")
    if config.KALSHI_DEPRECATED or not config.KALSHI_ENABLED:
        log.warning("kalshi_stream is deprecated and disabled; exiting without starting")
        return
    agg = Aggregator()
    record_event("info", "kalshi_stream", "kalshi stream started", {"url": config.KALSHI_WS_URL})
    try:
        asyncio.run(_run(stop_event, agg))
    finally:
        _status(agg, {"connected": False, "stage": "stopped"})
        snap = agg.stats_snapshot()
        record_event("info", "kalshi_stream", "kalshi stream stopped", {k: snap.get(k) for k in ("events", "tickers", "trades", "flushed_rows", "settled", "reconnects")})
