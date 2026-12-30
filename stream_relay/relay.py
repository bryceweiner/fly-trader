#!/usr/bin/env python3
"""fly-trader's stream relay: PumpAPI's firehose, held near its source, forwarded to fly-trader over one compressed,
resumable connection (setup: stream_relay/README.md).

From Asia, PumpAPI's stream (Frankfurt) falls behind and reconnects about once a minute, losing ~40 % of the legs
(2026-10-19): the long hop cannot carry the whole firehose. This relay holds the firehose where it is fast and sends
only what fly-trader's aggregator (fly_trader/ingest/pumpstream.py) reads:

- the events: SOL-quoted buys and sells of pump.fun coins in PumpSwap (a "pump" mint, or any mint in a pool pump.fun's
  migration created: ``poolCreatedBy`` "pump"), bonding-curve buys and sells, creates, migrations and pool creations
  (``keep``) -- everything else (transfers, other venues such as Meteora DLMM since 2026-10-29, other quotes) is dropped;
- the fields: only those the aggregator reads (``FIELDS``, ``LEG_FIELDS``; tests/test_stream_relay.py checks them
  against pumpstream.py), unchanged.

Transfers of graduated coins (``TransferTap``, Bryce 2026-11-18: split wallets gathering supply before a dump, as in
7rTNgVdQ, Saturween and 519AMD, are invisible to the swaps): with ``RELAY_TRANSFERS_DIR`` set, every ``transfer`` event of
a mint this relay has seen graduate or trade on PumpSwap is written whole, on its own thread, to a gzipped JSON-lines file
per UTC day there (``transfers-YYYY-MM-DD.jsonl.gz``), within ``RELAY_TRANSFERS_MAX_MB`` a day and never below
``RELAY_TRANSFERS_MIN_FREE_GB`` of free disk; files older than ``RELAY_TRANSFERS_KEEP_DAYS`` are deleted (the Mac pulls
them first: stream_relay/pull_transfers.sh). None of it is forwarded: the clients' stream is unchanged.

Each event gets a sequence number and stays in a memory ring (``RELAY_BUFFER`` events): a client that reconnects
resumes where it left off, losing nothing within the ring (else it is told the gap). Batches go out every
``RELAY_BATCH_S`` and a heartbeat every second, each with the relay's watermark (its newest PumpSwap trade time up to
that batch) and whether PumpAPI is connected. Clients connect over TLS (``RELAY_TLS_CERT``/``RELAY_TLS_KEY``) with
``Authorization: Bearer <RELAY_TOKEN>``; ``GET /health`` answers without it. Needs websockets>=14 (orjson optional).
"""
from __future__ import annotations

import asyncio
import gzip
import hmac
import json
import logging
import math
import os
import queue
import re
import shutil
import ssl
import threading
import time
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from urllib.parse import urlsplit

import websockets

try:
    import orjson
    loads, dumps = orjson.loads, orjson.dumps
except ImportError:                                       # slower, same output
    loads = json.loads

    def dumps(o) -> bytes:
        return json.dumps(o, separators=(",", ":"), ensure_ascii=False).encode()

VERSION = 1
UPSTREAM = os.environ.get("RELAY_UPSTREAM", "wss://stream.pumpapi.io")
HOST = os.environ.get("RELAY_HOST", "0.0.0.0")
PORT = int(os.environ.get("RELAY_PORT", "8443"))
TOKEN = os.environ.get("RELAY_TOKEN", "")
TLS_CERT, TLS_KEY = os.environ.get("RELAY_TLS_CERT"), os.environ.get("RELAY_TLS_KEY")
ALLOW_PLAIN = os.environ.get("RELAY_ALLOW_PLAIN") == "1"   # no TLS: tests on loopback only
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
MIN_TOKEN_LEN = 32
MAX_CLIENTS = 8
SEND_TIMEOUT_S = 10.0
MIN_TS_MS = 1_000_000_000_000.0                           # 2001-09-09 UTC in ms
MAX_TS_MS = 4_102_444_800_000.0                           # 2100-01-01 UTC in ms
MAX_FUTURE_SKEW_S = 30.0                                  # reject events more than 30 s ahead of local wall clock
MAX_PAST_SKEW_S = 3600.0                                  # reject events more than 1 h behind local wall clock
MAX_STR_LEN = 256                                         # cap string field length in trimmed events
MAX_BREAKDOWN_LEN = 32                                    # cap breakdown leg count in trimmed events
MAX_BATCH_BYTES = 2 * 1024 * 1024                         # 2 MiB max serialized WS batch (well under 8 MiB client limit)
MAX_EVENT_BYTES = MAX_BATCH_BYTES - 512                   # single event cap so one event never exceeds MAX_BATCH_BYTES
BUFFER = int(os.environ.get("RELAY_BUFFER", "300000"))
BATCH_S = float(os.environ.get("RELAY_BATCH_S", "0.05"))
HEARTBEAT_S, MAX_BATCH, STALE_S = 1.0, 5000, 10.0
TRADE_STALE_S = float(os.environ.get("RELAY_TRADE_STALE_S", "30.0"))
WSOL = "So11111111111111111111111111111111111111112"
FIELDS = frozenset({"action", "pool", "mint", "timestamp", "signature", "block", "txSigner", "poolId", "quoteMint", "price", "quoteInPool",
                    "quoteAmount", "tokenAmount", "poolFeeRate", "poolCreatedBy", "breakdown", "supply", "initialBuy", "mayhemMode", "name",
                    "symbol", "uri", "commitment"})
LEG_FIELDS = frozenset({"action", "trader", "quoteAmount", "tokenAmount"})
TRANSFERS_DIR = os.environ.get("RELAY_TRANSFERS_DIR", "")                 # unset: no transfer is kept
TRANSFERS_MAX_MB = float(os.environ.get("RELAY_TRANSFERS_MAX_MB", "1024"))     # written a UTC day, at most
TRANSFERS_MIN_FREE_GB = float(os.environ.get("RELAY_TRANSFERS_MIN_FREE_GB", "3"))
TRANSFERS_KEEP_DAYS = int(os.environ.get("RELAY_TRANSFERS_KEEP_DAYS", "14"))   # older day files are deleted (the Mac pulls them first)
TAP_QUEUE, TAP_MINTS = 20_000, 300_000                                     # events waiting for the writer (~20 MB at most on the 1 GB droplet); graduates remembered
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TRANSFER_FILE_RE = re.compile(r"^transfers-(\d{4}-\d{2}-\d{2})\.jsonl\.gz$")
log = logging.getLogger("stream_relay")


def _valid_ts_ms(ts) -> float | None:
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return None
    val = float(ts)
    if not math.isfinite(val) or val < MIN_TS_MS or val > MAX_TS_MS:
        return None
    return val


def _check_ts_skew(ts, now: float | None = None) -> tuple[float | None, bool]:
    """Validate event timestamp (ms) against local wall clock. Returns ``(ev_ts_s, ok)``.
    ``ts is None`` returns ``(None, True)``; any non-None timestamp outside ``[now - MAX_PAST_SKEW_S, now + MAX_FUTURE_SKEW_S]``
    or non-finite/malformed returns ``(None, False)``."""
    if ts is None:
        return None, True
    ts_ms = _valid_ts_ms(ts)
    if ts_ms is None:
        return None, False
    ev_ts = ts_ms / 1000.0
    now_s = time.time() if now is None else now
    if ev_ts > now_s + MAX_FUTURE_SKEW_S or ev_ts < now_s - MAX_PAST_SKEW_S:
        return None, False
    return ev_ts, True


def _validate_upstream(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme == "wss":
        return
    if parsed.scheme == "ws" and ALLOW_PLAIN and (parsed.hostname or "").lower() in LOOPBACK:
        return
    raise ValueError(f"upstream must use wss:// (ws:// allowed only on loopback with RELAY_ALLOW_PLAIN=1); got {parsed.scheme!r}")


class TransferTap:
    """Transfers of graduated coins, written whole to a gzipped JSON-lines file per UTC day, never forwarded. ``note`` (from
    ``Relay.add``, every kept PumpSwap event or migration) remembers a mint as graduated; ``offer`` queues a transfer of
    one; the writer thread drains the queue, so the event loop only does a dict lookup and a put. A full queue, the day's
    size cap or low disk drops events and counts them (``stats``)."""

    def __init__(self, folder: str, max_mb: float = TRANSFERS_MAX_MB, min_free_gb: float = TRANSFERS_MIN_FREE_GB, start: bool = True,
                 keep_days: int = TRANSFERS_KEEP_DAYS):
        self.folder = folder; self.max_bytes = int(max_mb * 1e6); self.min_free = int(min_free_gb * 1e9); self.keep_days = keep_days
        os.makedirs(folder, mode=0o700, exist_ok=True)
        self._lock = threading.Lock()
        self.mints: dict[str, None] = {}; self.q: queue.Queue = queue.Queue(maxsize=TAP_QUEUE)
        self.stats = {"tap_seen": 0, "tap_written": 0, "tap_dropped": 0, "rejected_skew": 0, "tap_bytes_today": 0}
        self._day = None; self._path: str | None = None; self._raw_f = None; self._f = None
        self._unflushed_est = 0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="transfer-tap", daemon=True)
        if start:
            self.thread.start()

    def snapshot(self) -> dict:
        with self._lock:
            return {**self.stats, "tap_graduates": len(self.mints), "tap_queue": self.q.qsize()}

    def note(self, mint) -> None:
        if isinstance(mint, str) and mint:
            with self._lock:
                if mint not in self.mints:
                    self.mints[mint] = None
                    if len(self.mints) > TAP_MINTS:               # forget the oldest graduate
                        self.mints.pop(next(iter(self.mints)))

    def offer(self, e: dict) -> None:
        """A transfer event names its tokens per leg (``transfers``: from, to, amount, mint, isSolana; PumpAPI's stream
        page), not at the top: kept when any leg moves a graduated coin."""
        if e.get("action") != "transfer":
            return
        legs = e.get("transfers")
        if not isinstance(legs, list):
            return
        with self._lock:
            if not any(isinstance(t, dict) and t.get("mint") in self.mints for t in legs):
                return
            self.stats["tap_seen"] += 1
        try:
            self.q.put_nowait(e)
        except queue.Full:
            with self._lock:
                self.stats["tap_dropped"] += 1

    def _close_file(self) -> None:
        if self._f is not None:
            try:
                self._f.flush()
            except OSError as ex:
                log.warning("transfer tap flush on close failed: %s", ex)
            self._f.close()
            self._f = None
        if self._raw_f is not None:
            self._raw_f.close()
            self._raw_f = None
        if self._path and os.path.exists(self._path):
            with self._lock:
                self.stats["tap_bytes_today"] = os.path.getsize(self._path)
        self._unflushed_est = 0

    def _file(self, day: str):
        if not _DAY_RE.fullmatch(day):
            raise ValueError(f"invalid transfer archive day: {day!r}")
        if day != self._day:
            self._close_file()
            path = os.path.join(self.folder, f"transfers-{day}.jsonl.gz")
            self._day = day
            self._path = path
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            self._raw_f = os.fdopen(fd, "ab")
            self._f = gzip.GzipFile(fileobj=self._raw_f, mode="ab")
            self._unflushed_est = 0
            with self._lock:
                self.stats["tap_bytes_today"] = self._raw_f.tell()
            self.prune()
        return self._f

    def prune(self, _ignored_today: str | None = None) -> None:
        """Day files older than ``keep_days`` before UTC today (strictly local wall clock, never event timestamps) are deleted."""
        cut = (datetime.now(timezone.utc) - timedelta(days=self.keep_days)).strftime("%Y-%m-%d")
        for name in os.listdir(self.folder):
            m = _TRANSFER_FILE_RE.fullmatch(name)
            if m and m.group(1) < cut:
                try:
                    os.remove(os.path.join(self.folder, name))
                except OSError as ex:
                    log.warning("transfer tap prune failed for %s: %s", name, ex)

    def _refresh_compressed_size(self) -> int:
        if self._f is not None and self._raw_f is not None:
            self._f.flush()
            self._raw_f.flush()
            sz = self._raw_f.tell()
            self._unflushed_est = 0
            with self._lock:
                self.stats["tap_bytes_today"] = sz
            return sz
        with self._lock:
            return int(self.stats["tap_bytes_today"])

    def write(self, e: dict) -> None:
        """One event to its day's file (the writer thread; tests call it directly)."""
        if not isinstance(e, dict):
            with self._lock:
                self.stats["tap_dropped"] += 1
            return
        raw_ts = e.get("timestamp")
        if raw_ts is not None:
            ev_ts, ok = _check_ts_skew(raw_ts)
            if not ok or ev_ts is None:
                with self._lock:
                    self.stats["rejected_skew"] += 1
                    self.stats["tap_dropped"] += 1
                return
            t = ev_ts
        else:
            t = time.time()
        day = time.strftime("%Y-%m-%d", time.gmtime(t)); line = dumps(e) + b"\n"
        if shutil.disk_usage(self.folder).free < self.min_free:
            with self._lock:
                self.stats["tap_dropped"] += 1
            return
        f = self._file(day)
        with self._lock:
            cur_bytes = int(self.stats["tap_bytes_today"])
        if cur_bytes + self._unflushed_est + len(line) > self.max_bytes:
            cur_bytes = self._refresh_compressed_size()
            if cur_bytes + len(line) > self.max_bytes:
                with self._lock:
                    self.stats["tap_dropped"] += 1
                return
        f.write(line)
        self._unflushed_est += len(line)
        with self._lock:
            self.stats["tap_written"] += 1

    def _run(self) -> None:
        last_flush = time.monotonic()
        while not self._stop.is_set():
            try:
                self.write(self.q.get(timeout=1.0))
            except queue.Empty:
                pass
            except Exception as ex:                               # a bad event or a disk error never stops the relay
                with self._lock:
                    self.stats["tap_dropped"] += 1
                log.warning("transfer tap: %s", str(ex)[:200])
            now_m = time.monotonic()
            if self._f is not None and now_m - last_flush > 5.0:
                try:
                    self._refresh_compressed_size()
                except Exception as ex:
                    log.warning("transfer tap periodic flush failed: %s", str(ex)[:200])
                last_flush = now_m

    def close(self) -> None:
        self._stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=5)
        while True:                                               # what is still queued
            try:
                self.write(self.q.get_nowait())
            except queue.Empty:
                break
        self._close_file()


def keep(e: dict) -> bool:
    """The events the aggregator uses (pumpstream.Aggregator.ingest): SOL-quoted PumpSwap trades of pump.fun coins (a
    "pump" mint, or a graduate without the suffix in its migration's pool), pool creations and migrations; bonding-curve
    trades and creates. No Meteora DLMM trade (2026-10-29)."""
    a, pool = e.get("action"), e.get("pool")
    if pool == "pump-amm":
        if a in ("buy", "sell"):
            return e.get("quoteMint") == WSOL and (str(e.get("mint") or "").endswith("pump") or e.get("poolCreatedBy") == "pump")
        return a in ("migrate", "createPool")
    return pool == "pump" and a in ("buy", "sell", "create")


def _trim_scalar(v):
    if isinstance(v, str):
        return v[:MAX_STR_LEN]
    if v is None or isinstance(v, (int, float, bool)):
        return v
    return None


def _trim_block(v) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if 0 <= v <= (1 << 63) - 1 else None
    if isinstance(v, float):
        if math.isfinite(v) and v.is_integer():
            iv = int(v)
            return iv if 0 <= iv <= (1 << 63) - 1 else None
        return None
    if isinstance(v, str):
        s = v.strip()
        if s and s.isdigit():
            iv = int(s)
            return iv if 0 <= iv <= (1 << 63) - 1 else None
        return None
    return None


def trim(e: dict) -> dict:
    out: dict = {}
    for k, v in e.items():
        if k not in FIELDS:
            continue
        if k == "breakdown":
            if isinstance(v, list):
                legs = []
                for b in v[:MAX_BREAKDOWN_LEN]:
                    if isinstance(b, dict):
                        leg = {}
                        for lk, lv in b.items():
                            if lk in LEG_FIELDS:
                                if lv is None or isinstance(lv, (str, int, float, bool)):
                                    leg[lk] = _trim_scalar(lv)
                        legs.append(leg)
                out["breakdown"] = legs
        elif k == "block":
            blk = _trim_block(v)
            if blk is not None:
                out["block"] = blk
        elif v is None or isinstance(v, (str, int, float, bool)):
            out[k] = _trim_scalar(v)
    return out


class Relay:
    """The ring of forwarded events (seq -> serialized event, and the watermark as of it) and PumpAPI's state."""

    def __init__(self, size: int = BUFFER, tap: TransferTap | None = None):
        self._lock = threading.Lock()
        self.size = size; self.ring: list = [None] * size; self.ring_wm: list = [0.0] * size
        self.next_seq = 1; self.wm = 0.0; self.connected = False; self._connected_at = 0.0
        self.last_upstream = 0.0                                  # monotonic timestamp of any upstream message/keepalive
        self.last_trade_event_ts = 0.0                            # monotonic timestamp of the latest kept trade event
        self.stats = {"upstream_events": 0, "forwarded": 0, "rejected_skew": 0, "rejected_oversized": 0, "dropped_oversized": 0,
                      "reconnects": 0, "clients": 0, "bytes_sent": 0, "started": time.time()}
        self.tap = tap

    def _oldest_unlocked(self) -> int:
        return max(1, self.next_seq - self.size)

    def oldest(self) -> int:
        with self._lock:
            return self._oldest_unlocked()

    @staticmethod
    def _elapsed_mono(ts: float, now_mono: float) -> float:
        if ts <= 0.0:
            return math.inf
        if ts >= 1_000_000_000.0:
            return max(0.0, time.time() - ts)
        return max(0.0, now_mono - ts)

    def trade_feed_up(self, now_mono: float | None = None) -> bool:
        now_m = time.monotonic() if now_mono is None else now_mono
        if not self.connected:
            return False
        if self.last_trade_event_ts <= 0.0 and self._connected_at <= 0.0:
            return True
        age = min(
            self._elapsed_mono(self.last_trade_event_ts, now_m),
            self._elapsed_mono(self._connected_at, now_m),
        )
        return age < TRADE_STALE_S

    def up(self, now_mono: float | None = None) -> bool:
        now_m = time.monotonic() if now_mono is None else now_mono
        if not self.connected:
            return False
        if self._elapsed_mono(self.last_upstream, now_m) >= STALE_S:
            return False
        return self.trade_feed_up(now_m)

    def add(self, e: dict) -> bool:
        """An upstream event: forwarded when the aggregator uses it. Validates wall-clock skew before latching
        ``wm`` or feeding ``TransferTap``."""
        now_mono = time.monotonic()
        with self._lock:
            self.stats["upstream_events"] += 1
            self.last_upstream = now_mono
        if not isinstance(e, dict):
            return False
        raw_ts = e.get("timestamp")
        ev_ts: float | None = None
        if raw_ts is not None:
            ev_ts, ok = _check_ts_skew(raw_ts)
            if not ok:
                with self._lock:
                    self.stats["rejected_skew"] += 1
                return False
        if self.tap is not None and e.get("action") == "transfer":
            self.tap.offer(e)                                     # kept on disk, never forwarded
        if not keep(e):
            return False
        if ev_ts is None and e.get("action") != "createPool":
            with self._lock:
                self.stats["rejected_skew"] += 1
            return False
        if self.tap is not None and e.get("pool") == "pump-amm":
            self.tap.note(e.get("mint"))                          # a graduate: its transfers are kept
        encoded = bytes(memoryview(dumps(trim(e))))               # a copy: orjson's own bytes can hold its 8 KB work block
        if len(encoded) > MAX_EVENT_BYTES:
            with self._lock:
                self.stats["rejected_oversized"] += 1
            log.warning("dropping oversized trimmed event (%d bytes > %d)", len(encoded), MAX_EVENT_BYTES)
            return False
        is_trade = e.get("action") in ("buy", "sell")
        is_amm_trade = e.get("pool") == "pump-amm" and is_trade
        with self._lock:
            if is_trade:
                self.last_trade_event_ts = now_mono
            if is_amm_trade and ev_ts is not None:
                self.wm = max(self.wm, ev_ts)
            slot = self.next_seq % self.size
            self.ring[slot] = encoded
            self.ring_wm[slot] = self.wm
            self.next_seq += 1
            self.stats["forwarded"] += 1
        return True

    push = add

    def batch(self, start: int) -> tuple[bytes, int]:
        """(message, next start) of the events from ``start`` (at most MAX_BATCH and MAX_BATCH_BYTES), an explicit
        ``{"gap": [start, oldest]}`` frame if the consumer was lapped, or a heartbeat when caught up.
        ``wm`` is the watermark as of the batch's last event: a client never flushes a minute ahead of what it holds."""
        with self._lock:
            oldest = self._oldest_unlocked()
            if start < oldest:
                return dumps({"gap": [start, oldest]}), oldest
            if start > self.next_seq:
                start = self.next_seq
            limit = min(self.next_seq, start + MAX_BATCH)
            items: list[bytes] = []
            header_reserve = 192                                  # generous bound for JSON envelope + timestamps + "]}"
            est_bytes = header_reserve
            s = start
            while s < limit:
                ev_bytes = self.ring[s % self.size]
                if ev_bytes is None:
                    break
                add_len = len(ev_bytes) + (1 if items else 0)
                if items and est_bytes + add_len > MAX_BATCH_BYTES:
                    break
                if not items and header_reserve + len(ev_bytes) > MAX_BATCH_BYTES:
                    self.stats["dropped_oversized"] += 1
                    return dumps({"gap": [s, s + 1]}), s + 1
                items.append(ev_bytes)
                est_bytes += add_len
                s += 1
            upto = s
            if upto > start:
                wm = self.ring_wm[(upto - 1) % self.size]
            elif start > 1 and start - 1 >= oldest:
                wm = self.ring_wm[(start - 1) % self.size]
            else:
                wm = self.wm if start > 1 else 0.0
            is_up = self.up()
        head = b'{"from":%d,"wm":%s,"up":%s,"t":%s,"events":[' % (
            start, repr(float(wm)).encode(), b"true" if is_up else b"false", repr(time.time()).encode()
        )
        return head + b",".join(items) + b"]}", upto

    async def upstream(self, stop: asyncio.Event) -> None:
        _validate_upstream(UPSTREAM)
        backoff = 1.0
        while not stop.is_set():
            try:
                async with websockets.connect(UPSTREAM, ssl=ssl.create_default_context() if UPSTREAM.startswith("wss://") else None, max_size=8_000_000,
                                              ping_interval=20, ping_timeout=20) as ws:
                    log.info("connected to %s", UPSTREAM)
                    now_m = time.monotonic()
                    with self._lock:
                        self._connected_at = now_m
                        self.connected = True
                    backoff = 1.0
                    while not stop.is_set():
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=TRADE_STALE_S)
                        except asyncio.TimeoutError:
                            log.warning("upstream silent for %.0fs; reconnecting", TRADE_STALE_S)
                            break
                        except websockets.ConnectionClosed:
                            break
                        try:
                            self.add(loads(msg))
                        except ValueError:
                            continue
                        if not self.trade_feed_up():
                            log.warning("upstream trade feed silent for %.0fs despite keepalives; reconnecting", TRADE_STALE_S)
                            break
                log.warning("upstream closed; reconnecting in %.0fs", backoff)
            except Exception as e:
                log.warning("upstream: %s; reconnecting in %.0fs", str(e)[:200], backoff)
            finally:
                with self._lock:
                    self.connected = False
                    self._connected_at = 0.0
            if not stop.is_set():
                with self._lock:
                    self.stats["reconnects"] += 1
                await asyncio.sleep(backoff); backoff = min(30.0, backoff * 2)

    async def serve_client(self, ws) -> None:
        """One client: its first message names where to resume ({"resume": seq or null}); then batches from there."""
        with self._lock:
            if self.stats["clients"] >= MAX_CLIENTS:
                over = True
            else:
                self.stats["clients"] += 1
                over = False
        if over:
            await ws.close(code=1013, reason="too many clients")
            return
        peer = ws.remote_address[0] if ws.remote_address else "?"
        try:
            first = loads(await asyncio.wait_for(ws.recv(), timeout=10))
            want = first.get("resume") if isinstance(first, dict) else None
            if want is not None and (isinstance(want, bool) or not isinstance(want, int) or want < 0):
                await ws.close(code=1008, reason="invalid resume sequence")
                return
            with self._lock:
                oldest = self._oldest_unlocked()
                cur_next = self.next_seq
            nxt = cur_next if want is None else want
            if nxt < oldest:
                await asyncio.wait_for(ws.send(dumps({"gap": [nxt, oldest]})), timeout=SEND_TIMEOUT_S)
                nxt = oldest
            nxt = min(nxt, cur_next)
            await asyncio.wait_for(ws.send(dumps({"hello": {"version": VERSION, "next": nxt, "oldest": oldest}})), timeout=SEND_TIMEOUT_S)
            log.info("client %s from seq %d", peer, nxt)
            last_sent = 0.0
            while True:
                with self._lock:
                    has_data = self.next_seq > nxt or nxt < self._oldest_unlocked()
                now_m = time.monotonic()
                if has_data or last_sent == 0.0 or now_m - last_sent >= HEARTBEAT_S:
                    msg, nxt = self.batch(nxt)
                    await asyncio.wait_for(ws.send(msg), timeout=SEND_TIMEOUT_S)
                    last_sent = time.monotonic()
                    with self._lock:
                        self.stats["bytes_sent"] += len(msg)
                await asyncio.sleep(BATCH_S)
        except (websockets.ConnectionClosed, asyncio.TimeoutError):
            pass
        finally:
            with self._lock:
                self.stats["clients"] -= 1
            log.info("client %s gone", peer)

    def health(self) -> dict:
        now_m = time.monotonic()
        with self._lock:
            wm = self.wm
            next_seq = self.next_seq
            oldest = self._oldest_unlocked()
            stats = dict(self.stats)
            last_trade = self.last_trade_event_ts
            last_up = self.last_upstream
            is_up = self.up(now_m)
            trade_up = self.trade_feed_up(now_m)
            connected = self.connected
        return {
            "ok": is_up,
            "upstream_connected": connected,
            "trade_feed_up": trade_up,
            "trade_lag_s": round(self._elapsed_mono(last_trade, now_m), 1) if last_trade else None,
            "upstream_lag_s": round(self._elapsed_mono(last_up, now_m), 1) if last_up else None,
            "watermark_lag_s": round(time.time() - wm, 1) if wm else None,
            "next_seq": next_seq,
            "oldest": oldest,
            **{k: (round(v) if k == "started" else v) for k, v in stats.items()},
            **(self.tap.snapshot() if self.tap is not None else {}),
        }


def authorized(header: str | None) -> bool:
    return len(TOKEN) >= MIN_TOKEN_LEN and header is not None and hmac.compare_digest(header.encode(), f"Bearer {TOKEN}".encode())


async def main(stop: asyncio.Event | None = None, relay: Relay | None = None, port: int | None = None, upstream: bool = True) -> None:
    relay = relay or Relay(tap=TransferTap(TRANSFERS_DIR) if TRANSFERS_DIR else None); stop = stop or asyncio.Event()
    if len(TOKEN) < MIN_TOKEN_LEN:
        raise SystemExit(f"RELAY_TOKEN must be set and at least {MIN_TOKEN_LEN} characters")
    if not (TLS_CERT and TLS_KEY):
        if not ALLOW_PLAIN:
            raise SystemExit("RELAY_TLS_CERT and RELAY_TLS_KEY are required (the token travels in the clear without TLS)")
        if HOST not in LOOPBACK:
            raise SystemExit("RELAY_ALLOW_PLAIN=1 is only allowed on loopback hosts (127.0.0.1, localhost, ::1)")
    if upstream:
        try:
            _validate_upstream(UPSTREAM)
        except ValueError as e:
            raise SystemExit(str(e)) from None
    tls = None
    if TLS_CERT and TLS_KEY:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(TLS_CERT, TLS_KEY)

    def process_request(connection, request):
        if request.path == "/health":
            if authorized(request.headers.get("Authorization")):
                return connection.respond(HTTPStatus.OK, json.dumps(relay.health()) + "\n")
            return connection.respond(HTTPStatus.OK, json.dumps({"ok": relay.up()}) + "\n")
        if not authorized(request.headers.get("Authorization")):
            return connection.respond(HTTPStatus.UNAUTHORIZED, "unauthorized\n")
        with relay._lock:
            too_many = relay.stats["clients"] >= MAX_CLIENTS
        if too_many:
            return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "too many clients\n")
        return None

    async with websockets.serve(relay.serve_client, HOST, port or PORT, ssl=tls, process_request=process_request, compression="deflate",
                                max_size=1_000_000, ping_interval=20, ping_timeout=20):
        log.info("serving on %s:%d (%s)", HOST, port or PORT, "TLS" if tls else "PLAIN")
        jobs = [asyncio.create_task(relay.upstream(stop))] if upstream else []
        try:
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=60)
                except asyncio.TimeoutError:
                    log.info("%s", relay.health())
        finally:
            stop.set()
            for j in jobs:
                j.cancel()
            if relay.tap is not None:
                relay.tap.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(main())
