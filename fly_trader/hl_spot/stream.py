"""Async WebSocket recorder for Hyperliquid Spot (``candles_1m``, ``trades``, ``l2``).

Writes compact, atomic daily Parquet shards into ``data/hl_spot_ws/v1/YYYY-MM-DD/`` and periodically publishes
live stream status into ``ui_settings['hl_spot_stream_status']``.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import signal
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .. import config
from ..db.connection import transaction
from ..hl.venue import _f, lob_metrics
from ..logging_setup import setup
from . import mr_1h
from .backfill import INTERVAL_MS, backfill_spot, ws_dir
from .venue import sync_spot_universe, ws_url_for_api

log = logging.getLogger(__name__)

STATUS_KEY = "hl_spot_stream_status"
UBTC_PAIR = "UBTC/USDC"
DEFAULT_PING_INTERVAL_S = 30.0
DEFAULT_STATUS_INTERVAL_S = 10.0
DEFAULT_STALE_TIMEOUT_S = 90.0
DEFAULT_DATA_STALE_TIMEOUT_S = 300.0
DEFAULT_DISCONNECT_REHYDRATE_S = 60.0
DEFAULT_SUBSCRIBE_PACE_S = 0.015
DEFAULT_L2_SAR_USD = 2_500.0
DEFAULT_FLUSH_EVERY = 5_000
DEFAULT_FLUSH_INTERVAL_S = 300.0
DEFAULT_MAX_BUF_ROWS = 50_000


class SpotWsRecorder:
    """Thread-safe buffered daily Parquet shard writer with atomic fsync+replace commits and bounded memory."""

    def __init__(
        self,
        root: Path | None = None,
        flush_every: int = DEFAULT_FLUSH_EVERY,
        flush_interval_s: float = DEFAULT_FLUSH_INTERVAL_S,
        max_buf_rows: int = DEFAULT_MAX_BUF_ROWS,
    ):
        self.root = root or ws_dir()
        self.flush_every = max(1, int(flush_every))
        self.flush_interval_s = max(1.0, float(flush_interval_s))
        self.max_buf_rows = max(1, int(max_buf_rows))
        self._lock = threading.Lock()
        self._bufs: dict[tuple[str, str], list[dict]] = {}
        self._candle_idx: dict[tuple[str, str], dict[tuple[str, int], int]] = {}
        self._last_flush_key: dict[tuple[str, str], float] = {}
        self._seq = 0
        self.rows_recorded = 0
        self.rows_flushed = 0
        self.files_written = 0
        self.dropped_rows = 0
        self.flush_failures = 0
        self.next_flush_retry_mono = 0.0
        self.last_flush_error: str | None = None
        self._last_drop_log_mono = 0.0
        self._drops_since_log = 0

    def _buffered_count_locked(self) -> int:
        return sum(len(b) for b in self._bufs.values())

    def _rebuild_candle_idx_locked(self, key: tuple[str, str], buf: list[dict]) -> None:
        if not key[1].startswith("candles_"):
            return
        idx_map: dict[tuple[str, int], int] = {}
        for i, row in enumerate(buf):
            pair = row.get("pair")
            ts_ms = row.get("ts_ms")
            if pair is not None and ts_ms is not None:
                try:
                    idx_map[(str(pair), int(ts_ms))] = i
                except (TypeError, ValueError):
                    continue
        if idx_map:
            self._candle_idx[key] = idx_map
        else:
            self._candle_idx.pop(key, None)

    def _enforce_cap_locked(self, now_mono: float) -> int:
        """Drop oldest buffered rows across keys until total buffered rows <= ``max_buf_rows``."""
        excess = self._buffered_count_locked() - self.max_buf_rows
        if excess <= 0:
            return 0
        dropped_now = 0
        ordered_keys = sorted(self._bufs.keys(), key=lambda k: self._last_flush_key.get(k, now_mono))
        for k in ordered_keys:
            if excess <= 0:
                break
            buf = self._bufs.get(k)
            if not buf:
                self._bufs.pop(k, None)
                self._candle_idx.pop(k, None)
                self._last_flush_key.pop(k, None)
                continue
            take = min(excess, len(buf))
            del buf[:take]
            excess -= take
            dropped_now += take
            if not buf:
                self._bufs.pop(k, None)
                self._candle_idx.pop(k, None)
                self._last_flush_key.pop(k, None)
            elif k[1].startswith("candles_") and k in self._candle_idx:
                shifted = {ck: idx - take for ck, idx in self._candle_idx[k].items() if idx - take >= 0}
                if shifted:
                    self._candle_idx[k] = shifted
                else:
                    self._candle_idx.pop(k, None)
        if dropped_now > 0:
            self.dropped_rows += dropped_now
            self._drops_since_log += dropped_now
            if self._last_drop_log_mono <= 0.0 or (now_mono - self._last_drop_log_mono) >= 5.0 or self._drops_since_log >= 1000:
                log.warning(
                    "hl_spot_stream buffer cap (%d) exceeded; dropped %d oldest row(s) (total dropped=%d)",
                    self.max_buf_rows, self._drops_since_log, self.dropped_rows,
                )
                self._last_drop_log_mono = now_mono
                self._drops_since_log = 0
        return dropped_now

    def record(self, stream: str, row: dict, ts_ms: int | None = None) -> int:
        """Buffer one row for ``(UTC day, stream)``; coalesces in-buffer candle streams by ``(pair, ts_ms)``."""
        t_s = (float(ts_ms) / 1000.0) if (ts_ms is not None and ts_ms > 0) else time.time()
        day = datetime.fromtimestamp(t_s, timezone.utc).strftime("%Y-%m-%d")
        key = (day, stream)
        now_mono = time.monotonic()
        with self._lock:
            buf = self._bufs.setdefault(key, [])
            coalesced = False
            if stream.startswith("candles_") and isinstance(row, dict):
                pair = row.get("pair")
                r_ts = row.get("ts_ms")
                if pair is not None and r_ts is not None:
                    try:
                        c_key = (str(pair), int(r_ts))
                    except (TypeError, ValueError):
                        c_key = None
                    if c_key is not None:
                        idx_map = self._candle_idx.setdefault(key, {})
                        prev_idx = idx_map.get(c_key)
                        if prev_idx is not None and prev_idx < len(buf):
                            prev_row = buf[prev_idx]
                            if str(prev_row.get("pair")) == c_key[0] and int(prev_row.get("ts_ms", -1)) == c_key[1]:
                                buf[prev_idx] = row
                                coalesced = True
                        if not coalesced:
                            idx_map[c_key] = len(buf)
            if not coalesced:
                buf.append(row)
            self._last_flush_key.setdefault(key, now_mono)
            self.rows_recorded += 1
            self._enforce_cap_locked(now_mono)
            if now_mono < self.next_flush_retry_mono:
                return 0
            if key not in self._bufs:
                return 0
            if len(self._bufs[key]) >= self.flush_every or (now_mono - self._last_flush_key[key]) >= self.flush_interval_s:
                return self._flush_key_locked(key, now_mono)
        return 0

    def record_many(self, items: list[tuple[str, dict]]) -> int:
        """Buffer a batch of ``(stream, row)`` tuples and return total rows flushed."""
        flushed = 0
        for stream_name, row in items:
            flushed += self.record(stream_name, row, ts_ms=row.get("ts_ms"))
        return flushed

    def maybe_flush(self, now_mono: float | None = None) -> int:
        """Flush any buffer whose age exceeds ``flush_interval_s`` (respecting failure backoff)."""
        t = time.monotonic() if now_mono is None else float(now_mono)
        n = 0
        with self._lock:
            if t < self.next_flush_retry_mono:
                return 0
            for key in list(self._bufs):
                if t < self.next_flush_retry_mono:
                    break
                last = self._last_flush_key.get(key, t)
                if self._bufs.get(key) and (t - last) >= self.flush_interval_s:
                    n += self._flush_key_locked(key, t)
        return n

    def flush(self) -> int:
        """Flush all buffered rows immediately (bypasses backoff timer for shutdown/explicit flush)."""
        now_mono = time.monotonic()
        n = 0
        with self._lock:
            for key in list(self._bufs):
                n += self._flush_key_locked(key, now_mono)
        return n

    def _flush_key_locked(self, key: tuple[str, str], now_mono: float) -> int:
        rows = self._bufs.pop(key, [])
        self._candle_idx.pop(key, None)
        prev_last_mono = self._last_flush_key.pop(key, now_mono)
        if not rows:
            return 0
        day, stream = key
        day_dir = self.root / day
        tmp_path: Path | None = None
        try:
            day_dir.mkdir(parents=True, exist_ok=True)
            self._seq += 1
            stamp = int(time.time() * 1000)
            target = day_dir / f"{stream}_{stamp}_{self._seq}.parquet"
            fd, tmp_name = tempfile.mkstemp(dir=day_dir, prefix=f".{stream}.", suffix=".tmp")
            tmp_path = Path(tmp_name)
            try:
                f_obj = os.fdopen(fd, "wb")
            except Exception:
                os.close(fd)
                raise
            table = pa.Table.from_pylist(rows)
            with f_obj as f:
                pq.write_table(table, f, compression="zstd")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target)
        except Exception as e:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            # Put rows back so data is preserved within the bounded buffer cap, then apply bounded exponential backoff.
            restored = self._bufs.setdefault(key, [])
            restored[0:0] = rows
            self._rebuild_candle_idx_locked(key, restored)
            self._last_flush_key[key] = prev_last_mono
            self.flush_failures += 1
            backoff_s = min(60.0, 2.0 ** min(self.flush_failures, 10))
            self.next_flush_retry_mono = now_mono + backoff_s
            self.last_flush_error = f"{type(e).__name__}: {e}"
            self._enforce_cap_locked(now_mono)
            log.warning(
                "hl_spot_stream flush failed for %s/%s (failure=%d, backoff=%.1fs): %s",
                day, stream, self.flush_failures, backoff_s, self.last_flush_error,
            )
            return 0
        self.flush_failures = 0
        self.next_flush_retry_mono = 0.0
        self.last_flush_error = None
        self.rows_flushed += len(rows)
        self.files_written += 1
        return len(rows)


def _parse_candle_item(item: dict, coin_to_pair: dict[str, str], recv_ms: int) -> tuple[str, dict] | None:
    if not isinstance(item, dict):
        return None
    hl_coin = str(item.get("s") or "").strip()
    pair = coin_to_pair.get(hl_coin)
    if not pair:
        return None
    interval = str(item.get("i") or "1m").strip() or "1m"
    iv_ms = INTERVAL_MS.get(interval, 60_000)
    try:
        t_open = int(item["t"])
        t_close = int(item.get("T") or (t_open + iv_ms - 1))
        n_trades = int(item.get("n") or 0)
    except (KeyError, TypeError, ValueError):
        return None
    o = _f(item.get("o"))
    h = _f(item.get("h"))
    lo = _f(item.get("l"))
    cl = _f(item.get("c"))
    v = _f(item.get("v"))
    if t_open <= 0 or not all(math.isfinite(x) for x in (o, h, lo, cl, v)):
        return None
    if o <= 0 or h <= 0 or lo <= 0 or cl <= 0 or v < 0 or h < lo:
        return None
    stream_name = f"candles_{interval}" if interval in INTERVAL_MS else "candles_1m"
    return (
        stream_name,
        {
            "ts_ms": t_open,
            "close_ts_ms": t_close,
            "recv_ms": recv_ms,
            "pair": pair,
            "hl_coin": hl_coin,
            "interval": interval,
            "open": o,
            "high": h,
            "low": lo,
            "close": cl,
            "volume": v,
            "vol_usd": v * cl,
            "n_trades": max(0, n_trades),
        },
    )


def parse_ws_messages(
    msg: dict,
    coin_to_pair: dict[str, str],
    *,
    recv_ms: int | None = None,
) -> list[tuple[str, dict]]:
    """Parse one Hyperliquid WS JSON frame into zero or more ``(stream, row)`` tuples."""
    if not isinstance(msg, dict):
        return []
    channel = msg.get("channel")
    data = msg.get("data")
    r_ms = int(time.time() * 1000) if recv_ms is None else int(recv_ms)

    if channel == "candle":
        items = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
        out: list[tuple[str, dict]] = []
        for item in items:
            parsed = _parse_candle_item(item, coin_to_pair, r_ms)
            if parsed is not None:
                out.append(parsed)
        return out

    if channel == "trades":
        if not isinstance(data, list):
            return []
        out = []
        for tr in data:
            if not isinstance(tr, dict):
                continue
            hl_coin = str(tr.get("coin") or "").strip()
            pair = coin_to_pair.get(hl_coin)
            if not pair:
                continue
            px = _f(tr.get("px"))
            sz = _f(tr.get("sz"))
            try:
                t_ms = int(tr["time"])
            except (KeyError, TypeError, ValueError):
                continue
            if t_ms <= 0 or not (math.isfinite(px) and px > 0 and math.isfinite(sz) and sz > 0):
                continue
            out.append((
                "trades",
                {
                    "ts_ms": t_ms,
                    "recv_ms": r_ms,
                    "pair": pair,
                    "hl_coin": hl_coin,
                    "side": str(tr.get("side") or ""),
                    "px": px,
                    "sz": sz,
                    "notional_usd": px * sz,
                    "tid": str(tr.get("tid")) if tr.get("tid") is not None else "",
                    "hash": str(tr.get("hash") or ""),
                },
            ))
        return out

    if channel == "l2Book":
        if not isinstance(data, dict):
            return []
        hl_coin = str(data.get("coin") or "").strip()
        pair = coin_to_pair.get(hl_coin)
        if not pair:
            return []
        try:
            t_ms = int(data["time"])
        except (KeyError, TypeError, ValueError):
            return []
        if t_ms <= 0:
            return []
        lvls = data.get("levels") or [[], []]
        raw_bids = lvls[0] if len(lvls) > 0 and isinstance(lvls[0], list) else []
        raw_asks = lvls[1] if len(lvls) > 1 and isinstance(lvls[1], list) else []
        bids = [(_f(x.get("px"), 0.0), _f(x.get("sz"), 0.0)) for x in raw_bids if isinstance(x, dict)]
        asks = [(_f(x.get("px"), 0.0), _f(x.get("sz"), 0.0)) for x in raw_asks if isinstance(x, dict)]
        m = lob_metrics(bids, asks, sar_notional_usd=DEFAULT_L2_SAR_USD, levels=5)
        if not (math.isfinite(m["mid"]) and m["mid"] > 0):
            return []
        return [(
            "l2",
            {
                "ts_ms": t_ms,
                "recv_ms": r_ms,
                "pair": pair,
                "hl_coin": hl_coin,
                "bid": m["bid"],
                "ask": m["ask"],
                "mid": m["mid"],
                "micro_px": m["micro_px"],
                "spread_bps": m["spread_bps"],
                "book_imb_l5": m["book_imb_l5"],
                "depth_usd": m["depth_usd"],
                "sar_bps": m["sar_bps"],
                "n_bids": len(bids),
                "n_asks": len(asks),
            },
        )]

    return []


def parse_ws_message(msg: dict, coin_to_pair: dict[str, str]) -> tuple[str, dict] | None:
    """Parse a single Hyperliquid WS message, returning the first ``(stream, row)`` tuple or ``None``."""
    items = parse_ws_messages(msg, coin_to_pair)
    return items[0] if items else None


_OFFICIAL_MR_TIMEFRAMES = ("1h", "4h", "1d")


def _peek_active_model_timeframe() -> str:
    """Inspect latest ``hl_spot_mr_1h`` snapshot timeframe from DB so startup catch-up covers ``4h``/``1d``."""
    try:
        with transaction() as conn:
            snap, _ = mr_1h.latest_for_paper(conn)
        if snap and isinstance(snap.get("note"), dict):
            tf = str(snap["note"].get("timeframe") or "").strip()
            if tf in _OFFICIAL_MR_TIMEFRAMES:
                return tf
    except Exception as e:
        log.debug("hl_spot_stream peek active model timeframe skipped: %s", e)
    return "1h"


def _official_candle_interval(mr_session) -> str | None:
    """Return the active MR session's official Hyperliquid WS candle interval (``1h``/``4h``/``1d``), or None."""
    if mr_session is None:
        return None
    tf = str(getattr(mr_session, "timeframe", "1h") or "1h").strip()
    return tf if tf in _OFFICIAL_MR_TIMEFRAMES else "1h"


def _catchup_intervals(timeframe: str | None) -> tuple[str, ...]:
    """Return ordered incremental backfill intervals covering the active model timeframe plus ``1h`` and ``1m``."""
    tf = str(timeframe or "1h").strip()
    if tf in ("4h", "1d"):
        return (tf, "1h", "1m")
    return ("1h", "1m")


def _backfill_gap_ok(
    bf_res: object,
    *,
    require_ubtc: bool = True,
    primary_interval: str = "1h",
) -> bool:
    """Return ``True`` only when a reconnect incremental backfill sufficiently covers the gap.

    For ``status == "partial"``, requires at least one ``primary_interval`` pair to succeed and (while
    ``require_ubtc`` is set) no ``primary_interval`` error on ``UBTC/USDC``.
    """
    if not isinstance(bf_res, dict):
        return False
    bf_status = bf_res.get("status")
    if bf_status == "ok":
        return True
    if bf_status != "partial":
        return False
    piv = str(primary_interval or "1h").strip() or "1h"
    detail = bf_res.get("detail") if isinstance(bf_res.get("detail"), dict) else {}
    by_iv = detail.get("by_interval") if isinstance(detail.get("by_interval"), dict) else {}
    iv_stats = by_iv.get(piv) if isinstance(by_iv.get(piv), dict) else {}
    if int(iv_stats.get("pairs_ok") or 0) <= 0:
        return False
    if require_ubtc:
        errs = detail.get("errors") if isinstance(detail.get("errors"), list) else []
        for err in errs:
            if isinstance(err, dict) and err.get("interval") == piv and err.get("pair") == UBTC_PAIR:
                return False
    return True


def _write_status(payload: dict) -> None:
    try:
        with transaction() as conn:
            conn.execute(
                "INSERT INTO ui_settings (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                (STATUS_KEY, json.dumps(payload, default=str)),
            )
    except Exception as e:
        log.warning("hl_spot_stream failed to persist status: %s", e)


def _eligible_coin_map(specs: dict, keep_coins: dict[str, str] | None = None) -> dict[str, str]:
    ranked = sorted((s for s in specs.values() if s.eligible), key=lambda s: (-s.day_ntl_vlm, s.pair))
    out: dict[str, str] = {s.hl_coin: s.pair for s in ranked}
    # Always keep UBTC/USDC subscribed whenever present in specs so crash/trend guards stay live.
    for s in specs.values():
        if s.pair == UBTC_PAIR:
            out.setdefault(s.hl_coin, s.pair)
    # Always keep coins with open paper positions subscribed across resyncs.
    if keep_coins:
        for hl_coin, pair in keep_coins.items():
            if hl_coin and pair:
                out.setdefault(str(hl_coin), str(pair))
    return out


def _sync_universe_blocking(
    stop_event: threading.Event | None = None,
    keep_coins: dict[str, str] | None = None,
) -> dict[str, str]:
    specs = sync_spot_universe(
        api_url=config.HL_API_URL,
        fetch_l2_top_n=config.HL_SPOT_MAX_STREAM_PAIRS,
        persist=True,
        stop_event=stop_event,
    )
    return _eligible_coin_map(specs, keep_coins=keep_coins)


def _try_init_mr_session():
    from .mr_session import HlSpotMrSession
    return HlSpotMrSession()


def _mr_accepts_ws_session_id(mr_session) -> bool:
    if mr_session is None:
        return False
    fn = getattr(mr_session, "on_ws_rows", None)
    if not callable(fn):
        return False
    try:
        return "ws_session_id" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _call_mr_on_ws_rows(
    mr_session,
    rows: list[tuple[str, dict]],
    *,
    exits_only: bool,
    ws_session_id: int,
    accepts_sid: bool,
) -> None:
    if accepts_sid:
        mr_session.on_ws_rows(rows, exits_only=exits_only, ws_session_id=ws_session_id)
    else:
        mr_session.on_ws_rows(rows, exits_only=exits_only)


async def _run_loop(stop_event: threading.Event) -> None:
    import websockets

    ws_url = ws_url_for_api(config.HL_API_URL)
    recorder = SpotWsRecorder(
        root=ws_dir(),
        flush_every=DEFAULT_FLUSH_EVERY,
        flush_interval_s=DEFAULT_FLUSH_INTERVAL_S,
        max_buf_rows=DEFAULT_MAX_BUF_ROWS,
    )
    mr_session = None
    mr_accepts_sid = False
    ws_session_id = 0
    next_mr_init_mono = 0.0
    mr_init_backoff_s = 5.0
    status: dict = {
        "running": True,
        "connected": False,
        "mr_session_ok": False,
        "ws_url": ws_url,
        "n_pairs": 0,
        "pairs": [],
        "last_msg_ts": None,
        "last_sync_ts": None,
        "msgs": 0,
        "rows_recorded": 0,
        "rows_flushed": 0,
        "dropped_rows": 0,
        "flush_failures": 0,
        "files_written": 0,
        "reconnects": 0,
        "last_error": None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_status(status)

    # Initial universe sync (retry with bounded backoff until stop_event).
    coin_to_pair: dict[str, str] = {}
    backoff_s = 1.0
    while not stop_event.is_set() and not coin_to_pair:
        try:
            coin_to_pair = await asyncio.to_thread(_sync_universe_blocking, stop_event)
            if stop_event.is_set():
                break
            status["last_sync_ts"] = datetime.now(timezone.utc).isoformat()
            status["n_pairs"] = len(coin_to_pair)
            status["pairs"] = sorted(coin_to_pair.values())
            status["last_error"] = None
            _write_status(status)
            if not coin_to_pair:
                log.warning("hl_spot_stream initial sync found 0 eligible pairs; retrying in %.1fs", backoff_s)
                await asyncio.to_thread(stop_event.wait, backoff_s)
                backoff_s = min(60.0, backoff_s * 2.0)
        except Exception as e:
            if stop_event.is_set():
                break
            status["last_error"] = f"sync: {type(e).__name__}: {e}"
            _write_status(status)
            log.warning("hl_spot_stream initial sync failed (%s); retry in %.1fs", e, backoff_s)
            await asyncio.to_thread(stop_event.wait, backoff_s)
            backoff_s = min(60.0, backoff_s * 2.0)

    if stop_event.is_set():
        status["running"] = False
        status["connected"] = False
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_status(status)
        return

    # Lightweight incremental catchup on startup for eligible pairs (active model TF, 1h, and 1m).
    startup_tf = await asyncio.to_thread(_peek_active_model_timeframe)
    startup_ivs = _catchup_intervals(startup_tf)
    try:
        log.info(
            "hl_spot_stream running startup incremental backfill for %d eligible pairs (intervals=%s)",
            len(coin_to_pair), startup_ivs,
        )
        await asyncio.to_thread(
            backfill_spot,
            intervals=startup_ivs,
            pairs=sorted(coin_to_pair.values()),
            stop_event=stop_event,
            api_url=config.HL_API_URL,
            sleep_s=0.15,
            persist_run=True,
            incremental=True,
        )
    except Exception as e:
        log.warning("hl_spot_stream startup catchup backfill failed: %s", e)

    try:
        mr_session = await asyncio.to_thread(_try_init_mr_session)
        mr_accepts_sid = _mr_accepts_ws_session_id(mr_session)
        status["mr_session_ok"] = True
        for hl_coin, pair in mr_session.open_coin_map().items():
            coin_to_pair.setdefault(hl_coin, pair)
        status["n_pairs"] = len(coin_to_pair)
        status["pairs"] = sorted(coin_to_pair.values())
        mr_tf = _official_candle_interval(mr_session)
        if mr_tf and mr_tf not in startup_ivs and not stop_event.is_set():
            try:
                log.info("hl_spot_stream running startup backfill for active MR timeframe %s", mr_tf)
                await asyncio.to_thread(
                    backfill_spot,
                    intervals=(mr_tf,),
                    pairs=sorted(coin_to_pair.values()),
                    stop_event=stop_event,
                    api_url=config.HL_API_URL,
                    sleep_s=0.15,
                    persist_run=False,
                    incremental=True,
                )
                if not stop_event.is_set():
                    await asyncio.to_thread(mr_session.rehydrate_after_gap)
            except Exception as e:
                log.warning("hl_spot_stream active-timeframe %s startup backfill failed: %s", mr_tf, e)
    except Exception as e:
        log.warning("hl_spot_stream HlSpotMrSession init failed (recorder continues, will retry): %s", e)
        mr_session = None
        status["mr_session_ok"] = False
        next_mr_init_mono = time.monotonic() + mr_init_backoff_s
        mr_init_backoff_s = min(60.0, mr_init_backoff_s * 2.0)

    backoff_s = 1.0
    last_sync_mono = time.monotonic()
    last_status_mono = time.monotonic()
    last_disconnect_mono: float | None = None
    disconnect_seq = 0
    needs_rehydrate = False
    gap_backfill_attempts = 0
    gap_retry_backoff_s = 5.0
    next_gap_retry_mono = 0.0
    last_gap_error: str | None = None
    gap_recovery_task: asyncio.Task | None = None
    resync_task: asyncio.Task | None = None

    async def _attempt_gap_recovery() -> bool:
        nonlocal last_disconnect_mono, needs_rehydrate, gap_backfill_attempts
        nonlocal gap_retry_backoff_s, next_gap_retry_mono, last_gap_error
        start_seq = disconnect_seq
        start_mono = time.monotonic()
        gap_backfill_attempts += 1
        require_ubtc = gap_backfill_attempts <= 3
        gap_tf = _official_candle_interval(mr_session) or await asyncio.to_thread(_peek_active_model_timeframe)
        gap_ivs = _catchup_intervals(gap_tf)
        bf_ok = False
        bf_err: str | None = None
        try:
            bf_res = await asyncio.to_thread(
                backfill_spot,
                intervals=gap_ivs,
                pairs=sorted(coin_to_pair.values()),
                stop_event=stop_event,
                api_url=config.HL_API_URL,
                sleep_s=0.15,
                persist_run=False,
                incremental=True,
            )
            bf_status = (bf_res or {}).get("status") if isinstance(bf_res, dict) else None
            bf_ok = _backfill_gap_ok(bf_res, require_ubtc=require_ubtc, primary_interval=gap_tf)
            if bf_status == "partial" and bf_ok:
                log.warning(
                    "hl_spot_stream reconnect incremental backfill partial (%s covered): %s",
                    gap_tf, (bf_res or {}).get("error"),
                )
            elif not bf_ok:
                bf_err = f"gap_backfill: status={bf_status!r} ({(bf_res or {}).get('error') if isinstance(bf_res, dict) else None})"
                log.warning("hl_spot_stream %s (attempt=%d)", bf_err, gap_backfill_attempts)
        except Exception as e:
            bf_err = f"gap_backfill: {type(e).__name__}: {e}"
            log.warning("hl_spot_stream reconnect incremental backfill failed (attempt=%d): %s", gap_backfill_attempts, e)
        if stop_event.is_set():
            return False
        if bf_ok:
            rehydrate_ok = True
            if mr_session is not None:
                try:
                    await asyncio.to_thread(mr_session.rehydrate_after_gap)
                except Exception as e:
                    rehydrate_ok = False
                    bf_err = f"gap_rehydrate: {type(e).__name__}: {e}"
                    log.warning("hl_spot_stream mr_session.rehydrate_after_gap failed: %s", e)
                if stop_event.is_set():
                    return False
            if rehydrate_ok:
                if disconnect_seq == start_seq:
                    last_disconnect_mono = None
                else:
                    # A fresh disconnect happened while recovery ran; track gap from recovery start.
                    last_disconnect_mono = start_mono
                needs_rehydrate = False
                gap_backfill_attempts = 0
                gap_retry_backoff_s = 5.0
                next_gap_retry_mono = 0.0
                last_gap_error = None
                return True
        last_gap_error = bf_err or "gap_recovery_pending"
        status["last_error"] = last_gap_error
        next_gap_retry_mono = time.monotonic() + gap_retry_backoff_s
        gap_retry_backoff_s = min(60.0, gap_retry_backoff_s * 2.0)
        return False

    try:
        while not stop_event.is_set():
            # Wait for any in-flight background gap recovery so two backfills never overlap.
            if gap_recovery_task is not None:
                try:
                    await gap_recovery_task
                except Exception as e:
                    log.warning("hl_spot_stream pending gap_recovery_task failed: %s", e)
                finally:
                    gap_recovery_task = None
                if stop_event.is_set():
                    break

            # Retry HlSpotMrSession init with bounded backoff whenever unavailable.
            if mr_session is None and time.monotonic() >= next_mr_init_mono:
                try:
                    mr_session = await asyncio.to_thread(_try_init_mr_session)
                    mr_accepts_sid = _mr_accepts_ws_session_id(mr_session)
                    status["mr_session_ok"] = True
                    mr_init_backoff_s = 5.0
                    next_mr_init_mono = 0.0
                    for hl_coin, pair in mr_session.open_coin_map().items():
                        coin_to_pair.setdefault(hl_coin, pair)
                    status["n_pairs"] = len(coin_to_pair)
                    status["pairs"] = sorted(coin_to_pair.values())
                    log.info("hl_spot_stream HlSpotMrSession initialized on retry")
                except Exception as e:
                    status["mr_session_ok"] = False
                    next_mr_init_mono = time.monotonic() + mr_init_backoff_s
                    log.warning("hl_spot_stream HlSpotMrSession retry failed (next in %.1fs): %s", mr_init_backoff_s, e)
                    mr_init_backoff_s = min(60.0, mr_init_backoff_s * 2.0)

            if last_disconnect_mono is not None:
                down_s = time.monotonic() - last_disconnect_mono
                if down_s > DEFAULT_DISCONNECT_REHYDRATE_S:
                    needs_rehydrate = True
                    if time.monotonic() >= next_gap_retry_mono:
                        log.info("hl_spot_stream reconnecting after %.1fs gap; backfilling & rehydrating before connect", down_s)
                        await _attempt_gap_recovery()
                        if stop_event.is_set():
                            break

            try:
                async with websockets.connect(
                    ws_url,
                    open_timeout=10,
                    ping_interval=None,  # HL uses JSON {"method": "ping"} keepalives.
                    max_size=4 * 1024 * 1024,
                ) as ws:
                    ws_session_id += 1
                    if mr_session is not None:
                        on_conn = getattr(mr_session, "on_ws_connect", None)
                        if callable(on_conn):
                            await asyncio.to_thread(on_conn, ws_session_id)
                    try:
                        subscribed_tf = _official_candle_interval(mr_session)
                        for hl_coin in sorted(coin_to_pair):
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "candle", "coin": hl_coin, "interval": "1m"}}))
                            if subscribed_tf:
                                await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "candle", "coin": hl_coin, "interval": subscribed_tf}}))
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "trades", "coin": hl_coin}}))
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "l2Book", "coin": hl_coin}}))
                            await asyncio.sleep(DEFAULT_SUBSCRIBE_PACE_S)

                        conn_mono = time.monotonic()
                        if not needs_rehydrate:
                            last_disconnect_mono = None
                            gap_backfill_attempts = 0
                            gap_retry_backoff_s = 5.0
                            next_gap_retry_mono = 0.0
                            last_gap_error = None
                        status["connected"] = True
                        status["mr_session_ok"] = mr_session is not None
                        status["last_error"] = last_gap_error if needs_rehydrate else None
                        status["updated_at"] = datetime.now(timezone.utc).isoformat()
                        await asyncio.to_thread(_write_status, dict(status))
                        backoff_s = 1.0
                        last_ping_mono = conn_mono
                        last_data_mono = conn_mono
                        last_pong_mono = conn_mono
                        log.info(
                            "hl_spot_stream connected to %s (%d pairs, session=%d)",
                            ws_url, len(coin_to_pair), ws_session_id,
                        )

                        while not stop_event.is_set():
                            now_mono = time.monotonic()
                            if (now_mono - last_ping_mono) >= DEFAULT_PING_INTERVAL_S:
                                await ws.send(json.dumps({"method": "ping"}))
                                last_ping_mono = now_mono

                            # Retry unresolved long-gap backfill/rehydrate in the background so ws.recv/pings never block.
                            if gap_recovery_task is not None and gap_recovery_task.done():
                                finished_gap = gap_recovery_task
                                gap_recovery_task = None
                                try:
                                    recovered = finished_gap.result()
                                except Exception as e:
                                    recovered = False
                                    log.warning("hl_spot_stream background gap recovery failed: %s", e)
                                if recovered:
                                    status["last_error"] = None
                                    await asyncio.to_thread(_write_status, dict(status))
                                    log.info("hl_spot_stream gap recovery succeeded while connected")

                            if needs_rehydrate and gap_recovery_task is None and now_mono >= next_gap_retry_mono:
                                gap_recovery_task = asyncio.create_task(_attempt_gap_recovery())

                            # Retry HlSpotMrSession init inside the live loop if previously failed.
                            if mr_session is None and now_mono >= next_mr_init_mono:
                                try:
                                    mr_session = await asyncio.to_thread(_try_init_mr_session)
                                    mr_accepts_sid = _mr_accepts_ws_session_id(mr_session)
                                    on_conn = getattr(mr_session, "on_ws_connect", None)
                                    if callable(on_conn):
                                        await asyncio.to_thread(on_conn, ws_session_id)
                                    status["mr_session_ok"] = True
                                    mr_init_backoff_s = 5.0
                                    next_mr_init_mono = 0.0
                                    open_map = mr_session.open_coin_map()
                                    missing_open = {c: p for c, p in open_map.items() if c not in coin_to_pair}
                                    want_tf = _official_candle_interval(mr_session)
                                    if missing_open or want_tf != subscribed_tf:
                                        coin_to_pair.update(missing_open)
                                        status["n_pairs"] = len(coin_to_pair)
                                        status["pairs"] = sorted(coin_to_pair.values())
                                        log.info(
                                            "hl_spot_stream mr_session recovered (missing_open=%d, tf=%s -> %s); reconnecting",
                                            len(missing_open), subscribed_tf, want_tf,
                                        )
                                        break
                                    log.info("hl_spot_stream HlSpotMrSession initialized on retry")
                                except Exception as e:
                                    status["mr_session_ok"] = False
                                    next_mr_init_mono = now_mono + mr_init_backoff_s
                                    log.warning("hl_spot_stream HlSpotMrSession retry failed (next in %.1fs): %s", mr_init_backoff_s, e)
                                    mr_init_backoff_s = min(60.0, mr_init_backoff_s * 2.0)

                            # Check completed background universe resync without blocking ws.recv().
                            if resync_task is not None and resync_task.done():
                                finished_task = resync_task
                                resync_task = None
                                try:
                                    fresh = finished_task.result()
                                    if mr_session is not None:
                                        for hl_coin, pair in mr_session.open_coin_map().items():
                                            fresh.setdefault(hl_coin, pair)
                                    status["last_sync_ts"] = datetime.now(timezone.utc).isoformat()
                                    if fresh and set(fresh.items()) != set(coin_to_pair.items()):
                                        log.info("hl_spot_stream eligible universe changed (%d -> %d); reconnecting", len(coin_to_pair), len(fresh))
                                        coin_to_pair = fresh
                                        status["n_pairs"] = len(coin_to_pair)
                                        status["pairs"] = sorted(coin_to_pair.values())
                                        break
                                except Exception as e:
                                    status["last_error"] = f"resync: {type(e).__name__}: {e}"
                                    log.warning("hl_spot_stream universe resync failed: %s", e)

                            if resync_task is None and (now_mono - last_sync_mono) >= config.HL_SPOT_SYNC_INTERVAL_S:
                                last_sync_mono = now_mono
                                keep_coins = mr_session.open_coin_map() if mr_session is not None else {}
                                resync_task = asyncio.create_task(
                                    asyncio.to_thread(_sync_universe_blocking, stop_event, keep_coins)
                                )

                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                            except asyncio.TimeoutError:
                                await asyncio.to_thread(recorder.maybe_flush)
                                # Quiet-market heartbeat: while needs_rehydrate=True, keep exits/marks live (exits_only=True).
                                if mr_session is not None:
                                    try:
                                        await asyncio.to_thread(
                                            _call_mr_on_ws_rows,
                                            mr_session,
                                            [],
                                            exits_only=needs_rehydrate,
                                            ws_session_id=ws_session_id,
                                            accepts_sid=mr_accepts_sid,
                                        )
                                    except Exception as e:
                                        log.warning("hl_spot_stream mr_session heartbeat failed: %s", e)
                            else:
                                try:
                                    msg = json.loads(raw)
                                except ValueError as e:
                                    log.debug("hl_spot_stream ignored malformed JSON frame: %s", e)
                                    continue
                                if not isinstance(msg, dict):
                                    continue
                                ch = msg.get("channel")
                                if ch == "pong":
                                    last_pong_mono = time.monotonic()
                                    await asyncio.to_thread(recorder.maybe_flush)
                                elif ch == "error":
                                    err_text = f"ws_error: {msg.get('data', msg)}"
                                    status["last_error"] = err_text
                                    log.error("hl_spot_stream server error frame: %s", msg)
                                    await asyncio.to_thread(recorder.maybe_flush)
                                else:
                                    parsed_rows = parse_ws_messages(msg, coin_to_pair)
                                    if parsed_rows:
                                        last_data_mono = time.monotonic()
                                        status["msgs"] += 1
                                        status["last_msg_ts"] = datetime.now(timezone.utc).isoformat()
                                        await asyncio.to_thread(recorder.record_many, parsed_rows)
                                        if mr_session is not None:
                                            active_tf = _official_candle_interval(mr_session)
                                            mr_streams = (
                                                ("l2", "candles_1m", "candles_closed", f"candles_{active_tf}")
                                                if active_tf
                                                else ("l2", "candles_1m", "candles_closed")
                                            )
                                            mr_rows = [item for item in parsed_rows if item[0] in mr_streams]
                                            if mr_rows:
                                                try:
                                                    await asyncio.to_thread(
                                                        _call_mr_on_ws_rows,
                                                        mr_session,
                                                        mr_rows,
                                                        exits_only=needs_rehydrate,
                                                        ws_session_id=ws_session_id,
                                                        accepts_sid=mr_accepts_sid,
                                                    )
                                                except Exception as e:
                                                    log.warning("hl_spot_stream mr_session.on_ws_rows failed: %s", e)
                                    else:
                                        await asyncio.to_thread(recorder.maybe_flush)

                            if mr_session is not None and _official_candle_interval(mr_session) != subscribed_tf:
                                new_tf = _official_candle_interval(mr_session)
                                log.info(
                                    "hl_spot_stream active MR timeframe changed (%s -> %s); backfilling & reconnecting to update candle subscriptions",
                                    subscribed_tf, new_tf,
                                )
                                if new_tf and new_tf in _OFFICIAL_MR_TIMEFRAMES and not stop_event.is_set():
                                    try:
                                        await asyncio.to_thread(
                                            backfill_spot,
                                            intervals=(new_tf,),
                                            pairs=sorted(coin_to_pair.values()),
                                            stop_event=stop_event,
                                            api_url=config.HL_API_URL,
                                            sleep_s=0.15,
                                            persist_run=False,
                                            incremental=True,
                                        )
                                        if not stop_event.is_set():
                                            await asyncio.to_thread(mr_session.rehydrate_after_gap)
                                    except Exception as e:
                                        log.warning("hl_spot_stream timeframe-switch %s backfill failed: %s", new_tf, e)
                                break

                            now_mono = time.monotonic()
                            data_stale_s = now_mono - last_data_mono
                            silent_s = now_mono - max(last_data_mono, last_pong_mono)
                            if silent_s > DEFAULT_STALE_TIMEOUT_S:
                                raise TimeoutError(
                                    f"stale websocket connection: silent for {silent_s:.1f}s "
                                    f"(data={data_stale_s:.1f}s, pong={now_mono - last_pong_mono:.1f}s)"
                                )
                            if data_stale_s > DEFAULT_DATA_STALE_TIMEOUT_S:
                                raise TimeoutError(
                                    f"stale websocket data feed: no data for {data_stale_s:.1f}s "
                                    f"(pong={now_mono - last_pong_mono:.1f}s)"
                                )

                            if (now_mono - last_status_mono) >= DEFAULT_STATUS_INTERVAL_S:
                                last_status_mono = now_mono
                                status["mr_session_ok"] = mr_session is not None
                                status["rows_recorded"] = recorder.rows_recorded
                                status["rows_flushed"] = recorder.rows_flushed
                                status["dropped_rows"] = recorder.dropped_rows
                                status["flush_failures"] = recorder.flush_failures
                                status["files_written"] = recorder.files_written
                                status["updated_at"] = datetime.now(timezone.utc).isoformat()
                                await asyncio.to_thread(_write_status, dict(status))
                    finally:
                        if mr_session is not None:
                            on_disc = getattr(mr_session, "on_ws_disconnect", None)
                            if callable(on_disc):
                                try:
                                    await asyncio.to_thread(on_disc)
                                except Exception as disc_err:
                                    log.warning("hl_spot_stream mr_session.on_ws_disconnect failed: %s", disc_err)
            except Exception as e:
                if stop_event.is_set():
                    break
                disconnect_seq += 1
                if last_disconnect_mono is None:
                    last_disconnect_mono = time.monotonic()
                status["connected"] = False
                status["mr_session_ok"] = mr_session is not None
                status["reconnects"] += 1
                status["last_error"] = f"{type(e).__name__}: {e}"
                status["rows_recorded"] = recorder.rows_recorded
                status["rows_flushed"] = recorder.rows_flushed
                status["dropped_rows"] = recorder.dropped_rows
                status["flush_failures"] = recorder.flush_failures
                status["files_written"] = recorder.files_written
                status["updated_at"] = datetime.now(timezone.utc).isoformat()
                await asyncio.to_thread(_write_status, dict(status))
                log.warning("hl_spot_stream disconnected (%s); reconnect in %.1fs", e, backoff_s)
                await asyncio.to_thread(stop_event.wait, backoff_s)
                backoff_s = min(60.0, backoff_s * 2.0)
    finally:
        if gap_recovery_task is not None and not gap_recovery_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(gap_recovery_task), timeout=5.0)
            except Exception as e:
                log.debug("hl_spot_stream background gap recovery did not finish cleanly on shutdown: %s", e)
        if resync_task is not None and not resync_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(resync_task), timeout=5.0)
            except Exception as e:
                log.debug("hl_spot_stream background resync did not finish cleanly on shutdown: %s", e)
        if mr_session is not None:
            try:
                mr_session.flush_mark()
            except Exception as e:
                log.warning("hl_spot_stream mr_session.flush_mark failed on shutdown: %s", e)
        try:
            flushed = recorder.flush()
            if flushed:
                log.info("hl_spot_stream flushed %d buffered rows on shutdown", flushed)
        except Exception as e:
            log.exception("hl_spot_stream failed to flush recorder on shutdown: %s", e)
        status["running"] = False
        status["connected"] = False
        status["mr_session_ok"] = mr_session is not None
        status["rows_recorded"] = recorder.rows_recorded
        status["rows_flushed"] = recorder.rows_flushed
        status["dropped_rows"] = recorder.dropped_rows
        status["flush_failures"] = recorder.flush_failures
        status["files_written"] = recorder.files_written
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_status(status)


def main(stop_event: threading.Event | None = None) -> None:
    """Entry point for both Supervisor thread execution and standalone CLI ``hl-spot-stream``."""
    own_event = stop_event is None
    ev = stop_event or threading.Event()
    if own_event:
        setup("hl_spot_stream")
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda _s, _f: ev.set())
    asyncio.run(_run_loop(ev))
