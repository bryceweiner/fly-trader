"""Regression tests for Audit 3 Wave 2 Track P2-C (Hyperliquid Spot `hl_spot/`).

Covers:
- HIGH-11: Unclosed forming WS `candles_{tf}` frames MUST NOT be stamped `exchange_confirmed=True`,
  MUST NOT bypass `min_bar_minutes`, MUST NOT discard fresher 1m bars, and MUST be cleared on any
  WS disconnect (including `<60s` disconnects straddling a bar boundary). Only continuous WS bucket
  rollover (`T_next > T` on the same `ws_session_id`) or explicit closed bars (`candles_closed` /
  REST rehydrate) promote `T` via `push_official_closed_bar`. Live `_last_close` / `mark_px` / SL
  stay fresh from forming ticks.
- LOW-03: Runtime config & optional `ops.runtime_overrides` in `HlSpotMrSession` are complete and
  non-sticky — honoring constructor overrides, updating & reverting `HL_SPOT_MR_MAX_POSITIONS`,
  `HL_SPOT_MR_RISK_BUDGET`, `HL_SPOT_MR_TOP_N`, and `HL_SPOT_MR_MIN_VOL24_USD`, syncing
  `self.hourly.{order_usd, top_n, min_vol24_usd}`, and governing universe eligibility dynamically.
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import threading
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.db.connection import transaction
from fly_trader.hl_spot import mr_1h, mr_session, stream

HOUR_MS = mr_1h.HOUR_MS
MIN_MS = 60_000
BASE_TS_MS = int(datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


# ---------------------------------------------------------------- helpers
def _patch_mr_defaults(monkeypatch) -> None:
    monkeypatch.setattr(config, "HL_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "HL_SPOT_MR_ENABLED", False)
    monkeypatch.setattr(config, "HL_SPOT_MR_STOP_LOSS_FRAC", 0.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_TOP_N", 12)
    monkeypatch.setattr(config, "HL_SPOT_MR_MIN_VOL24_USD", 25_000.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_MIN_ACTIVE_H24", 18)
    monkeypatch.setattr(config, "HL_SPOT_MR_MIN_TRADES24", 50)
    monkeypatch.setattr(config, "HL_SPOT_MR_FEE_HURDLE_MULT", 1.5)
    monkeypatch.setattr(config, "HL_SPOT_MR_MAX_LIVE_SPREAD_BPS", 100.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_SL_COOLDOWN_BARS", 6)
    monkeypatch.setattr(config, "HL_SPOT_MR_SL_GAP_PENALTY_BPS", 10.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_IMPACT_ETA", 0.10)
    monkeypatch.setattr(config, "HL_SPOT_CAPITAL_USD", 1000.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 6)
    monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.02)
    monkeypatch.setattr(config, "HL_SPOT_KILL_SWITCH_DRAWDOWN", 0.25)


def _wipe_db(*, snapshot_ids: list[int] | None = None, wipe_all_mr_snaps: bool = False) -> None:
    with transaction() as conn:
        conn.execute("DELETE FROM hl_spot_positions WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM hl_spot_equity WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM hl_spot_decisions WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM ui_settings WHERE key IN (%s, %s)", (mr_1h.ENABLED_KEY, mr_1h.STATUS_KEY))
        conn.execute(
            "UPDATE circuit_state SET fail_count = 0, tripped = false, kill_switch = false, "
            "kill_kind = NULL, kill_reason = NULL, peak_wealth = NULL, entries_paused = false WHERE id = %s",
            (rails.HL_SPOT_CIRCUIT,),
        )
        conn.execute("DELETE FROM book_state WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        if wipe_all_mr_snaps:
            conn.execute("DELETE FROM brain_snapshots WHERE kind = %s", (mr_1h.SNAPSHOT_KIND,))
        elif snapshot_ids:
            conn.execute("DELETE FROM brain_snapshots WHERE id = ANY(%s)", (snapshot_ids,))


def _make_bars_df(
    pair: str,
    hl_coin: str,
    ts_list: list[int],
    closes: np.ndarray,
    *,
    vol_usd: float = 60_000.0,
    n_trades: int = 200,
) -> pd.DataFrame:
    c = np.asarray(closes, dtype=np.float64)
    o = np.empty_like(c)
    o[0] = c[0]
    o[1:] = c[:-1]
    h = np.maximum(o, c) * 1.003
    lo = np.minimum(o, c) * 0.997
    v_usd = np.full(len(ts_list), float(vol_usd), dtype=np.float64)
    return pd.DataFrame({
        "ts_ms": np.asarray(ts_list, dtype=np.int64),
        "pair": pair,
        "hl_coin": hl_coin,
        "open": o,
        "high": h,
        "low": lo,
        "close": c,
        "volume": np.where(c > 0.0, v_usd / c, 0.0),
        "n_trades": np.full(len(ts_list), int(n_trades), dtype=np.int64),
    })


def _write_parquet(root: Path, interval: str, pair: str, df: pd.DataFrame) -> Path:
    d = root / interval
    d.mkdir(parents=True, exist_ok=True)
    fp = d / (pair.replace("/", "_") + ".parquet")
    df[list(mr_1h.REQUIRED_BAR_COLS)].to_parquet(fp, index=False)
    return fp


def _write_warmup(hist_dir: Path, end_ts_ms: int, *, n_bars: int = 60) -> None:
    ts = [end_ts_ms - (n_bars - i) * HOUR_MS for i in range(n_bars)]
    _write_parquet(
        hist_dir, "1h", "UBTC/USDC",
        _make_bars_df("UBTC/USDC", "@142", ts, np.linspace(90_000.0, 91_000.0, n_bars), vol_usd=50_000.0),
    )
    _write_parquet(
        hist_dir, "1h", "HYPE/USDC",
        _make_bars_df("HYPE/USDC", "@107", ts, np.linspace(98.0, 100.0, n_bars), vol_usd=25_000.0),
    )
    _write_parquet(
        hist_dir, "1h", "PURR/USDC",
        _make_bars_df("PURR/USDC", "@0", ts, np.linspace(2.0, 2.2, n_bars), vol_usd=6_000.0),
    )


def _insert_snapshot(
    tmp_brain: Path,
    *,
    strategy: str = "rsi2_mr",
    timeframe: str = "1h",
    stop_loss_frac: float = 0.08,
    cfg_overrides: dict | None = None,
    stamp: str = "p2c",
) -> int:
    mr_dir = tmp_brain / "hl_spot_mr"
    dv = mr_1h.data_version()
    tf = mr_1h.get_timeframe_spec(timeframe)
    max_hold = tf.rebal_bars * 4 if strategy == "xs_momentum_top" else mr_1h.STRAT_SPECS[strategy].max_hold_bars
    cfg_dict = {
        "capital_usd": float(config.HL_SPOT_CAPITAL_USD),
        "max_positions": int(config.HL_SPOT_MR_MAX_POSITIONS),
        "risk_budget": float(config.HL_SPOT_MR_RISK_BUDGET),
        "top_n": int(config.HL_SPOT_MR_TOP_N),
        "min_vol24_usd": float(config.HL_SPOT_MR_MIN_VOL24_USD),
        "fee_hurdle_mult": float(config.HL_SPOT_MR_FEE_HURDLE_MULT),
        "sl_cooldown_bars": int(config.HL_SPOT_MR_SL_COOLDOWN_BARS),
    }
    if cfg_overrides:
        cfg_dict.update(cfg_overrides)
    payload = {
        "kind": mr_1h.SNAPSHOT_KIND,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_version": dv,
        "config": cfg_dict,
        "selected": {
            "timeframe": timeframe,
            "strategy": strategy,
            "stop_loss_frac": stop_loss_frac,
            "max_hold_bars": max_hold,
            "max_hold_h": max_hold,
            "deployable": False,
            "reason": "audit3 p2c test",
        },
        "per_strategy": {},
        "candidates": [],
        "diagnostics": [],
    }
    art_path, art_sha = mr_1h.save_artifact(payload, out_dir=mr_dir, stamp=stamp)
    note = {
        "venue": "hl_spot",
        "data_version": dv,
        "deployable": False,
        "timeframe": timeframe,
        "strategy": strategy,
        "stop_loss_frac": stop_loss_frac,
    }
    with transaction() as conn:
        row = conn.execute(
            "INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s,%s,%s,%s) RETURNING id",
            (str(art_path), art_sha, mr_1h.SNAPSHOT_KIND, json.dumps(note)),
        ).fetchone()
    return int(row["id"])


# ---------------------------------------------------------------- HIGH-11 tests
def test_high11_single_10s_forming_ws_tick_does_not_bypass_min_bar_minutes(db_conn, tmp_path, monkeypatch):
    """Unclosed 10s WS candles_{tf} frame MUST stay buffered and never bypass min_bar_minutes=50."""
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    h0 = BASE_TS_MS + 100 * HOUR_MS
    _write_warmup(hist_dir, end_ts_ms=h0, n_bars=60)
    coin_to_pair = {"@107": "HYPE/USDC", "@142": "UBTC/USDC"}

    snap_ids: list[int] = []
    try:
        snap_ids.append(_insert_snapshot(brain_dir, stamp="h11_a"))
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        n_before = sess.hourly._pairs["HYPE/USDC"].n_bars

        forming_msg = {
            "channel": "candle",
            "data": {
                "t": h0, "T": h0 + HOUR_MS - 1, "s": "@107", "i": "1h",
                "o": "100.0", "h": "100.5", "l": "99.8", "c": "100.2", "v": "5.0", "n": 2,
            },
        }
        parsed = stream.parse_ws_messages(forming_msg, coin_to_pair, recv_ms=h0 + 10_000)
        assert len(parsed) == 1 and parsed[0][0] == "candles_1h"

        # Feed the 10-second forming tick + only 5 1m bars (far below min_bar_minutes=50)
        rows = list(parsed)
        for m in range(5):
            rows.append(("candles_1m", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0 + m * MIN_MS,
                "open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2,
                "vol_usd": 1_000.0, "n_trades": 5,
            }))
        res_mid = sess.on_ws_rows(rows, now_ms=h0 + 10_000, ws_session_id=1)
        assert res_mid["evals"] == 0
        st = sess.hourly._pairs["HYPE/USDC"]
        assert len(st.pending_closed) == 0, "forming WS tick must NOT enter pending_closed as exchange_confirmed"
        assert ("HYPE/USDC", h0) in sess._forming_bars
        assert sess._forming_bars[("HYPE/USDC", h0)]["ws_session_id"] == 1
        assert math.isclose(sess._last_close["HYPE/USDC"], 100.2, rel_tol=1e-12)

        # Past h0 + 1h + grace_s WITHOUT rollover to h1 -> 5-min partial bar is dropped, NOT finalized!
        res_end = sess.on_ws_rows([], now_ms=h0 + HOUR_MS + 5_000, ws_session_id=1)
        assert res_end["evals"] == 0
        assert st.n_bars == n_before
        assert sess.hourly.dropped_partial_bars == 1

        # Zero-1m-bar single forming tick on h1 without rollover also never finalizes!
        h1 = h0 + HOUR_MS
        res_zero = sess.on_ws_rows([
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h1, "interval": "1h",
                "open": 85.0, "high": 85.1, "low": 84.9, "close": 85.0, "vol_usd": 100.0, "n_trades": 1,
            }),
        ], now_ms=h1 + 10_000, ws_session_id=2)  # new session -> does not promote h0 from session 1
        assert res_zero["evals"] == 0
        assert len(st.pending_closed) == 0
        res_zero_end = sess.on_ws_rows([], now_ms=h1 + HOUR_MS + 5_000, ws_session_id=2)
        assert res_zero_end["evals"] == 0
        assert st.n_bars == n_before
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_high11_forming_ws_tick_does_not_discard_fresher_1m_bars(db_conn, tmp_path, monkeypatch):
    """Exact PoC 10 regression: 10s forming WS tick MUST NOT discard 55 fresher 1m bars crashing 100->85."""
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    h0 = BASE_TS_MS + 100 * HOUR_MS
    _write_warmup(hist_dir, end_ts_ms=h0, n_bars=60)
    snap_ids: list[int] = []
    try:
        snap_ids.append(_insert_snapshot(brain_dir, stamp="h11_b"))
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        n_before = sess.hourly._pairs["HYPE/USDC"].n_bars

        # 10s forming WS candles_1h tick at close=100.2
        sess.on_ws_rows([
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0, "interval": "1h",
                "open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2,
                "vol_usd": 500.0, "n_trades": 2,
            }),
        ], now_ms=h0 + 10_000, ws_session_id=1)

        # Followed by 55 genuine 1m bars crashing 100 -> 85
        rows_1m: list[tuple[str, dict]] = []
        for m in range(55):
            px = 100.0 - (15.0 * (m + 1) / 55.0)
            rows_1m.append(("candles_1m", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0 + m * MIN_MS,
                "open": px + 0.2, "high": px + 0.3, "low": px - 0.1, "close": px,
                "vol_usd": 10_000.0, "n_trades": 50,
            }))
        sess.on_ws_rows(rows_1m, now_ms=h0 + 55 * MIN_MS, ws_session_id=1)

        # Short <60s disconnect straddling 12:59:15 -> 13:00:05
        sess.on_ws_disconnect()
        sess.on_ws_connect(2)
        assert ("HYPE/USDC", h0) not in sess._forming_bars

        # Finalize at h0 + 1h + 5s: commits the 55 fresher 1m bars (close=85.0), NOT stale 100.2!
        res = sess.on_ws_rows([], now_ms=h0 + HOUR_MS + 5_000, ws_session_id=2)
        assert res["evals"] == 1
        st = sess.hourly._pairs["HYPE/USDC"]
        assert st.n_bars == n_before + 1
        assert math.isclose(st.closes[-1], 85.0, abs_tol=1e-9)
        assert sess.hourly.dropped_partial_bars == 0
        assert ("HYPE/USDC", h0) not in sess._forming_bars
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_high11_short_disconnect_straddling_boundary_never_promotes_stale_forming_bar(db_conn, tmp_path, monkeypatch):
    """Both session-level and stream._run_loop <60s disconnect straddling boundary clear forming bars."""
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    h0 = BASE_TS_MS + 100 * HOUR_MS
    h1 = h0 + HOUR_MS
    _write_warmup(hist_dir, end_ts_ms=h0, n_bars=60)
    snap_ids: list[int] = []
    try:
        snap_ids.append(_insert_snapshot(brain_dir, stamp="h11_c"))
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        n_before = sess.hourly._pairs["HYPE/USDC"].n_bars

        # Session 1 buffers forming h0 (close=100.2) + only 5 1m bars (<50)
        rows_s1: list[tuple[str, dict]] = [
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0, "interval": "1h",
                "open": 100.0, "high": 100.5, "low": 99.8, "close": 100.2, "vol_usd": 500.0, "n_trades": 2,
            }),
        ] + [
            ("candles_1m", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0 + m * MIN_MS,
                "open": 100.0, "high": 100.2, "low": 99.9, "close": 100.1, "vol_usd": 1_000.0, "n_trades": 5,
            })
            for m in range(5)
        ]
        sess.on_ws_rows(rows_s1, now_ms=h0 + 10 * MIN_MS, ws_session_id=1)
        assert ("HYPE/USDC", h0) in sess._forming_bars

        # Disconnect straddling boundary (even without calling on_ws_disconnect explicitly,
        # incrementing ws_session_id 1 -> 2 MUST discard old forming bars and NOT promote h0!)
        res_s2 = sess.on_ws_rows([
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h1, "interval": "1h",
                "open": 88.0, "high": 88.5, "low": 87.8, "close": 88.2, "vol_usd": 2_000.0, "n_trades": 10,
            }),
        ], now_ms=h1 + 5_000, ws_session_id=2)
        assert res_s2["evals"] == 0
        assert sess.hourly._pairs["HYPE/USDC"].n_bars == n_before
        assert sess.hourly.dropped_partial_bars == 1
        assert ("HYPE/USDC", h0) not in sess._forming_bars
        assert ("HYPE/USDC", h1) in sess._forming_bars
        assert sess._forming_bars[("HYPE/USDC", h1)]["ws_session_id"] == 2

        # End-to-end stream._run_loop test with <60s disconnect across h0 -> h1
        import websockets

        sess_loop = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        n_loop_before = sess_loop.hourly._pairs["HYPE/USDC"].n_bars
        connect_events: list[int] = []
        disconnect_count = [0]
        orig_conn = sess_loop.on_ws_connect
        orig_disc = sess_loop.on_ws_disconnect

        def _spy_conn(sid: int):
            connect_events.append(sid)
            orig_conn(sid)

        def _spy_disc():
            disconnect_count[0] += 1
            orig_disc()

        monkeypatch.setattr(sess_loop, "on_ws_connect", _spy_conn)
        monkeypatch.setattr(sess_loop, "on_ws_disconnect", _spy_disc)

        fake_clock = [1000.0]
        fake_time = types.SimpleNamespace(
            monotonic=lambda: fake_clock[0],
            time=lambda: (h1 + 5_000) / 1000.0,
        )
        stop_ev = threading.Event()
        bf_calls: list[dict] = []
        ws_num = [0]

        class _FakeWsBoundary:
            def __init__(self, idx: int):
                self._idx = idx
                self._step = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

            async def send(self, _raw):
                return None

            async def recv(self):
                self._step += 1
                if self._idx == 1:
                    if self._step == 1:
                        return json.dumps({
                            "channel": "candle",
                            "data": {
                                "s": "@107", "t": h0, "T": h0 + HOUR_MS - 1, "i": "1h",
                                "o": "100.0", "h": "100.5", "l": "99.8", "c": "100.2", "v": "5.0", "n": 2,
                            },
                        })
                    # Drop connection after 30s (< 60s rehydrate threshold) straddling boundary
                    fake_clock[0] += 30.0
                    raise OSError("short <60s disconnect across bar boundary")
                if self._idx == 2:
                    if self._step == 1:
                        return json.dumps({
                            "channel": "candle",
                            "data": {
                                "s": "@107", "t": h1, "T": h1 + HOUR_MS - 1, "i": "1h",
                                "o": "88.0", "h": "88.5", "l": "87.8", "c": "88.2", "v": "10.0", "n": 5,
                            },
                        })
                    stop_ev.set()
                    raise asyncio.TimeoutError
                stop_ev.set()
                raise asyncio.TimeoutError

        def _fake_connect(*_a, **_kw):
            ws_num[0] += 1
            return _FakeWsBoundary(ws_num[0])

        class _FakeRecorder:
            rows_recorded = rows_flushed = dropped_rows = flush_failures = files_written = 0

            def __init__(self, *a, **kw):
                pass

            def record_many(self, _items):
                return 0

            def maybe_flush(self):
                return 0

            def flush(self):
                return 0

        stop_ev.wait = lambda timeout=None: (fake_clock.__setitem__(0, fake_clock[0] + 1.0) or stop_ev.is_set())  # type: ignore[method-assign]
        monkeypatch.setattr(stream, "time", fake_time)
        monkeypatch.setattr(stream, "_peek_active_model_timeframe", lambda: "1h")
        monkeypatch.setattr(stream, "_sync_universe_blocking", lambda *_a, **_kw: {"@107": "HYPE/USDC"})
        monkeypatch.setattr(stream, "_write_status", lambda *_a, **_kw: None)
        monkeypatch.setattr(stream, "_try_init_mr_session", lambda: sess_loop)
        monkeypatch.setattr(stream, "backfill_spot", lambda **kw: bf_calls.append(kw) or {"status": "ok"})
        monkeypatch.setattr(stream, "SpotWsRecorder", _FakeRecorder)
        monkeypatch.setattr(websockets, "connect", _fake_connect)

        asyncio.run(stream._run_loop(stop_ev))

        assert connect_events == [1, 2], f"expected sessions [1, 2], got {connect_events}"
        assert disconnect_count[0] == 2  # disconnect after ws #1 + clean shutdown after ws #2
        assert len(bf_calls) == 1  # startup backfill only (<60s disconnect does not trigger REST backfill)
        assert sess_loop.hourly._pairs["HYPE/USDC"].n_bars == n_loop_before, (
            "stale pre-disconnect h0 forming bar MUST NOT be promoted on reconnect rollover"
        )
        assert len(sess_loop.hourly._pairs["HYPE/USDC"].pending_closed) == 0
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_high11_continuous_rollover_promotes_confirmed_bar_and_preserves_marks_sl_and_order(db_conn, tmp_path, monkeypatch):
    """Continuous WS rollover T -> T+iv promotes T as confirmed, keeps marks/SL fresh, and handles REST + out-of-order."""
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    h0 = BASE_TS_MS + 100 * HOUR_MS
    h1 = h0 + HOUR_MS
    h2 = h1 + HOUR_MS
    _write_warmup(hist_dir, end_ts_ms=h0, n_bars=60)
    snap_ids: list[int] = []
    try:
        snap_ids.append(_insert_snapshot(brain_dir, strategy="rsi2_mr", stop_loss_frac=0.08, stamp="h11_d"))
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        n_before = sess.hourly._pairs["HYPE/USDC"].n_bars

        # Open a position so we can verify forming ticks keep mark_px fresh and trigger SL
        open_ms = h0 + 5_000
        sess.pending_entries["HYPE/USDC"] = {
            "pair": "HYPE/USDC", "hl_coin": "@107", "sig_end_ms": open_ms - 1_000,
            "close": 100.0, "atr14_pct": 0.02, "vol24_usd": 600_000.0, "med_vol1h_usd": 25_000.0,
            "trades24": 300, "dist": 0.15, "rt_est": 0.004, "target": 115.0, "edge_ratio": 30.0,
            "max_hold_bars": 16, "timeframe": "1h",
        }
        res_open = sess.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 99.95, "ask": 100.05, "mid": 100.0, "spread_bps": 10.0, "depth_usd": 50_000.0, "recv_ms": open_ms}),
        ], now_ms=open_ms, ws_session_id=1)
        assert res_open["entered"] == 1

        # Progressive forming ticks for h0 (with only 5 1m bars — quiet altcoin)
        sess.on_ws_rows([
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0, "interval": "1h",
                "open": 100.0, "high": 101.0, "low": 98.0, "close": 99.0, "vol_usd": 10_000.0, "n_trades": 20,
            }),
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0, "interval": "1h",
                "open": 100.0, "high": 101.5, "low": 97.5, "close": 98.5, "vol_usd": 25_000.0, "n_trades": 60,
            }),
        ], now_ms=h0 + 30 * MIN_MS, ws_session_id=1)
        assert math.isclose(sess._last_close["HYPE/USDC"], 98.5, rel_tol=1e-12)
        assert math.isclose(sess._open["HYPE/USDC"]["mark_px"], 98.5, rel_tol=1e-12)
        assert len(sess.hourly._pairs["HYPE/USDC"].pending_closed) == 0

        # Continuous rollover h0 -> h1 on the SAME ws_session_id=1 right after boundary (before grace_s=3.0)
        res_roll = sess.on_ws_rows([
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h1, "interval": "1h",
                "open": 98.5, "high": 99.0, "low": 98.0, "close": 98.7, "vol_usd": 3_000.0, "n_trades": 8,
            }),
        ], now_ms=h1 + 500, ws_session_id=1)
        assert res_roll["evals"] == 0  # waiting for grace_s=3.0
        st = sess.hourly._pairs["HYPE/USDC"]
        assert len(st.pending_closed) == 1
        assert st.pending_closed[0].ts_ms == h0
        assert st.pending_closed[0].exchange_confirmed is True
        assert math.isclose(st.pending_closed[0].close, 98.5, rel_tol=1e-12)
        assert ("HYPE/USDC", h0) not in sess._forming_bars
        assert ("HYPE/USDC", h1) in sess._forming_bars

        # Out-of-order stale frame for h0 arriving after h1 MUST NOT clobber h1 or rewind _last_close/mark_px!
        sess.on_ws_rows([
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0, "interval": "1h",
                "open": 100.0, "high": 105.0, "low": 95.0, "close": 104.0, "vol_usd": 999_999.0, "n_trades": 999,
            }),
        ], now_ms=h1 + 1_000, ws_session_id=1)
        assert math.isclose(sess._last_close["HYPE/USDC"], 98.7, rel_tol=1e-12)
        assert ("HYPE/USDC", h0) not in sess._forming_bars
        assert ("HYPE/USDC", h1) in sess._forming_bars

        # After grace_s=3.0 -> h0 finalizes cleanly with exact rolled-over close 98.5 and 0 dropped partials!
        res_fin = sess.on_ws_rows([], now_ms=h1 + 3_500, ws_session_id=1)
        assert res_fin["evals"] == 1
        assert st.n_bars == n_before + 1
        assert math.isclose(st.closes[-1], 98.5, rel_tol=1e-12)
        assert sess.hourly.dropped_partial_bars == 0

        # Forming tick breaching stop-loss (close=90.0 <= sl_lvl ~92.07) MUST trigger live SL immediately
        # even when L2 is stale (>120s old)!
        res_sl = sess.on_ws_rows([
            ("candles_1h", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h1, "interval": "1h",
                "open": 98.5, "high": 99.0, "low": 89.5, "close": 90.0, "vol_usd": 50_000.0, "n_trades": 100,
            }),
        ], now_ms=h1 + 10 * MIN_MS, ws_session_id=1)
        assert res_sl["exited"] == 1 and "HYPE/USDC" not in sess._open

        # Explicit REST closed bar ("candles_closed") promotes directly and clears forming h1
        res_rest = sess.on_ws_rows([
            ("candles_closed", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h1, "interval": "1h",
                "open": 98.5, "high": 99.0, "low": 89.5, "close": 91.2, "vol_usd": 80_000.0, "n_trades": 180,
            }),
        ], now_ms=h2 + 4_000, ws_session_id=1)
        assert res_rest["evals"] == 1
        assert st.n_bars == n_before + 2
        assert math.isclose(st.closes[-1], 91.2, rel_tol=1e-12)
        assert ("HYPE/USDC", h1) not in sess._forming_bars

        # Also verify mr_1h.HourlyBarState.push_official_closed_bar(h1) preserves an earlier completed 1m bucket h0!
        hb = mr_1h.HourlyBarState(timeframe="1h", order_usd=165.0)
        for m in range(55):
            hb.update_minute(
                "HYPE/USDC", "@107", h0 + m * MIN_MS,
                open_px=100.0, high_px=101.0, low_px=99.0, close_px=100.5,
                vol_usd=1_000.0, n_trades=10,
            )
        assert hb.push_official_closed_bar(
            "HYPE/USDC", "@107", h1,
            open_px=100.5, high_px=102.0, low_px=100.0, close_px=101.5,
            vol_usd=50_000.0, n_trades=200,
        )
        evs_both = hb.finalize_due((h2 + 4_000) / 1000.0, grace_s=3.0)
        assert [ev.sig_end_ms for ev in evs_both] == [h1, h2]
        assert math.isclose(evs_both[0].close, 100.5, rel_tol=1e-12)
        assert math.isclose(evs_both[1].close, 101.5, rel_tol=1e-12)
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


# ---------------------------------------------------------------- LOW-03 tests
def test_low03_runtime_overrides_apply_revert_order_usd_and_universe_filters(db_conn, tmp_path, monkeypatch):
    """Runtime overrides apply cleanly, sync hourly.order_usd/top_n/min_vol24_usd, govern eligibility, and revert."""
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    # Simulate optional ops.runtime_overrides module (present on master)
    active_ov: dict[str, object] = {}
    fake_ro = types.SimpleNamespace(active_overrides=lambda: dict(active_ov))
    monkeypatch.setitem(sys.modules, "fly_trader.ops.runtime_overrides", fake_ro)

    h0 = BASE_TS_MS + 100 * HOUR_MS
    _write_warmup(hist_dir, end_ts_ms=h0, n_bars=60)
    snap_ids: list[int] = []
    try:
        snap_ids.append(_insert_snapshot(brain_dir, stamp="l03_a"))
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)

        # Baseline values from snapshot / config
        assert sess.max_positions == 6
        assert math.isclose(sess.risk_budget, 0.02, rel_tol=1e-12)
        assert sess.top_n == 12 and sess.hourly.top_n == 12
        assert math.isclose(sess.min_vol24_usd, 25_000.0, rel_tol=1e-12)
        assert math.isclose(sess.hourly.min_vol24_usd, 25_000.0, rel_tol=1e-12)
        assert math.isclose(sess.hourly.order_usd, mr_session._MAX_GROSS_FRAC * 1000.0 / 6, rel_tol=1e-12)

        # Apply runtime overrides for ALL 4 parameters
        monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 2)
        monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.005)
        monkeypatch.setattr(config, "HL_SPOT_MR_TOP_N", 2)
        monkeypatch.setattr(config, "HL_SPOT_MR_MIN_VOL24_USD", 250_000.0)
        active_ov.update({
            "HL_SPOT_MR_MAX_POSITIONS": 2,
            "HL_SPOT_MR_RISK_BUDGET": 0.005,
            "HL_SPOT_MR_TOP_N": 2,
            "HL_SPOT_MR_MIN_VOL24_USD": 250_000.0,
        })

        # Evaluate a closed bar across UBTC (vol24~1.2M), HYPE (vol24~600k), PURR (vol24~144k):
        # Under MIN_VOL24_USD=250k and TOP_N=2, PURR must be excluded from Top-K while UBTC & HYPE qualify!
        recorded_evals: list[mr_1h.BarEvaluation] = []
        orig_rec = sess._record_eval_locked
        monkeypatch.setattr(sess, "_record_eval_locked", lambda ev: (recorded_evals.append(ev), orig_rec(ev)))

        sess.on_ws_rows([
            ("candles_closed", {"pair": "UBTC/USDC", "hl_coin": "@142", "ts_ms": h0, "interval": "1h", "open": 91_000.0, "high": 91_200.0, "low": 90_800.0, "close": 91_100.0, "vol_usd": 50_000.0, "n_trades": 200}),
            ("candles_closed", {"pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h0, "interval": "1h", "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.2, "vol_usd": 25_000.0, "n_trades": 200}),
            ("candles_closed", {"pair": "PURR/USDC", "hl_coin": "@0", "ts_ms": h0, "interval": "1h", "open": 2.20, "high": 2.22, "low": 2.18, "close": 2.21, "vol_usd": 6_000.0, "n_trades": 200}),
        ], now_ms=h0 + HOUR_MS + 4_000, ws_session_id=1)

        assert sess.max_positions == 2
        assert math.isclose(sess.risk_budget, 0.005, rel_tol=1e-12)
        assert sess.top_n == 2 and sess.hourly.top_n == 2
        assert math.isclose(sess.min_vol24_usd, 250_000.0, rel_tol=1e-12)
        assert math.isclose(sess.hourly.min_vol24_usd, 250_000.0, rel_tol=1e-12)
        assert math.isclose(sess.hourly.order_usd, mr_session._MAX_GROSS_FRAC * 1000.0 / 2, rel_tol=1e-12)

        by_pair = {ev.pair: ev for ev in recorded_evals}
        assert by_pair["UBTC/USDC"].in_topk is True
        assert by_pair["HYPE/USDC"].in_topk is True
        assert by_pair["PURR/USDC"].excluded is False
        assert by_pair["PURR/USDC"].in_topk is False  # vol24 ~144k < 250k min_vol24_usd override!

        # Now tighten TOP_N=1 (with min_vol24_usd=25k) -> ONLY UBTC qualifies (HYPE dropped by top_n=1!)
        recorded_evals.clear()
        h1 = h0 + HOUR_MS
        monkeypatch.setattr(config, "HL_SPOT_MR_TOP_N", 1)
        monkeypatch.setattr(config, "HL_SPOT_MR_MIN_VOL24_USD", 25_000.0)
        active_ov["HL_SPOT_MR_TOP_N"] = 1
        active_ov["HL_SPOT_MR_MIN_VOL24_USD"] = 25_000.0

        sess.on_ws_rows([
            ("candles_closed", {"pair": "UBTC/USDC", "hl_coin": "@142", "ts_ms": h1, "interval": "1h", "open": 91_100.0, "high": 91_300.0, "low": 90_900.0, "close": 91_200.0, "vol_usd": 50_000.0, "n_trades": 200}),
            ("candles_closed", {"pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h1, "interval": "1h", "open": 100.2, "high": 100.6, "low": 99.8, "close": 100.3, "vol_usd": 25_000.0, "n_trades": 200}),
            ("candles_closed", {"pair": "PURR/USDC", "hl_coin": "@0", "ts_ms": h1, "interval": "1h", "open": 2.21, "high": 2.23, "low": 2.19, "close": 2.22, "vol_usd": 6_000.0, "n_trades": 200}),
        ], now_ms=h1 + HOUR_MS + 4_000, ws_session_id=1)

        by_pair_1 = {ev.pair: ev for ev in recorded_evals}
        assert by_pair_1["UBTC/USDC"].in_topk is True
        assert by_pair_1["HYPE/USDC"].excluded is False and by_pair_1["HYPE/USDC"].in_topk is False
        assert by_pair_1["PURR/USDC"].excluded is False and by_pair_1["PURR/USDC"].in_topk is False

        # Clear ALL overrides -> MUST cleanly revert (never sticky!) and re-admit all 3 pairs!
        recorded_evals.clear()
        h2 = h1 + HOUR_MS
        active_ov.clear()
        monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 6)
        monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.02)
        monkeypatch.setattr(config, "HL_SPOT_MR_TOP_N", 12)
        monkeypatch.setattr(config, "HL_SPOT_MR_MIN_VOL24_USD", 25_000.0)

        sess.on_ws_rows([
            ("candles_closed", {"pair": "UBTC/USDC", "hl_coin": "@142", "ts_ms": h2, "interval": "1h", "open": 91_200.0, "high": 91_400.0, "low": 91_000.0, "close": 91_300.0, "vol_usd": 50_000.0, "n_trades": 200}),
            ("candles_closed", {"pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": h2, "interval": "1h", "open": 100.3, "high": 100.7, "low": 99.9, "close": 100.4, "vol_usd": 25_000.0, "n_trades": 200}),
            ("candles_closed", {"pair": "PURR/USDC", "hl_coin": "@0", "ts_ms": h2, "interval": "1h", "open": 2.22, "high": 2.24, "low": 2.20, "close": 2.23, "vol_usd": 6_000.0, "n_trades": 200}),
        ], now_ms=h2 + HOUR_MS + 4_000, ws_session_id=1)

        assert sess.max_positions == 6
        assert math.isclose(sess.risk_budget, 0.02, rel_tol=1e-12)
        assert sess.top_n == 12 and sess.hourly.top_n == 12
        assert math.isclose(sess.min_vol24_usd, 25_000.0, rel_tol=1e-12)
        assert math.isclose(sess.hourly.min_vol24_usd, 25_000.0, rel_tol=1e-12)
        assert math.isclose(sess.hourly.order_usd, mr_session._MAX_GROSS_FRAC * 1000.0 / 6, rel_tol=1e-12)

        by_pair_2 = {ev.pair: ev for ev in recorded_evals}
        assert by_pair_2["UBTC/USDC"].in_topk is True
        assert by_pair_2["HYPE/USDC"].in_topk is True
        assert by_pair_2["PURR/USDC"].in_topk is True
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_low03_constructor_overrides_snapshot_baseline_and_public_config_without_runtime_overrides(
    db_conn, tmp_path, monkeypatch
):
    """Constructor overrides stay locked; snapshot baseline reverts cleanly; public config works without ops.runtime_overrides."""
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    # Ensure ops.runtime_overrides is absent (pure public/distribution environment)
    monkeypatch.delitem(sys.modules, "fly_trader.ops.runtime_overrides", raising=False)

    h0 = BASE_TS_MS + 100 * HOUR_MS
    _write_warmup(hist_dir, end_ts_ms=h0, n_bars=60)
    snap_ids: list[int] = []
    try:
        # 1. Explicit constructor overrides (max_positions=3, risk_budget=0.01) must never be clobbered
        snap_ids.append(_insert_snapshot(brain_dir, stamp="l03_b"))
        sess_ctor = mr_session.HlSpotMrSession(
            history_dir=hist_dir, capital_usd=1000.0, max_positions=3, risk_budget=0.01,
        )
        assert sess_ctor.max_positions == 3
        assert math.isclose(sess_ctor.risk_budget, 0.01, rel_tol=1e-12)
        assert math.isclose(sess_ctor.hourly.order_usd, mr_session._MAX_GROSS_FRAC * 1000.0 / 3, rel_tol=1e-12)

        monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 10)
        monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.04)
        monkeypatch.setattr(config, "HL_SPOT_MR_TOP_N", 5)
        monkeypatch.setattr(config, "HL_SPOT_MR_MIN_VOL24_USD", 150_000.0)
        sess_ctor.on_ws_rows([], now_ms=h0 + 1_000)
        assert sess_ctor.max_positions == 3
        assert math.isclose(sess_ctor.risk_budget, 0.01, rel_tol=1e-12)
        assert math.isclose(sess_ctor.hourly.order_usd, mr_session._MAX_GROSS_FRAC * 1000.0 / 3, rel_tol=1e-12)
        # top_n & min_vol24_usd still update dynamically
        assert sess_ctor.top_n == 5 and sess_ctor.hourly.top_n == 5
        assert math.isclose(sess_ctor.min_vol24_usd, 150_000.0, rel_tol=1e-12)
        assert math.isclose(sess_ctor.hourly.min_vol24_usd, 150_000.0, rel_tol=1e-12)

        # 2. Pure public/distribution config mutation + revert without constructor overrides
        monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 6)
        monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.02)
        monkeypatch.setattr(config, "HL_SPOT_MR_TOP_N", 12)
        monkeypatch.setattr(config, "HL_SPOT_MR_MIN_VOL24_USD", 25_000.0)
        sess_pub = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess_pub.max_positions == 6 and math.isclose(sess_pub.hourly.order_usd, 850.0 / 6, rel_tol=1e-12)

        monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 4)
        monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.008)
        sess_pub.on_ws_rows([], now_ms=h0 + 2_000)
        assert sess_pub.max_positions == 4 and math.isclose(sess_pub.risk_budget, 0.008, rel_tol=1e-12)
        assert math.isclose(sess_pub.hourly.order_usd, 850.0 / 4, rel_tol=1e-12)

        monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 6)
        monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.02)
        sess_pub.on_ws_rows([], now_ms=h0 + 3_000)
        assert sess_pub.max_positions == 6 and math.isclose(sess_pub.risk_budget, 0.02, rel_tol=1e-12)
        assert math.isclose(sess_pub.hourly.order_usd, 850.0 / 6, rel_tol=1e-12)

        # 3. Snapshot baseline (max_positions=4, top_n=8) distinct from config (6, 12):
        #    override via active_overrides() -> applies override; clear -> reverts cleanly to snapshot baseline!
        active_ov: dict[str, object] = {}
        fake_ro = types.SimpleNamespace(active_overrides=lambda: dict(active_ov))
        monkeypatch.setitem(sys.modules, "fly_trader.ops.runtime_overrides", fake_ro)

        snap_ids.append(_insert_snapshot(
            brain_dir,
            cfg_overrides={"max_positions": 4, "risk_budget": 0.015, "top_n": 8, "min_vol24_usd": 50_000.0},
            stamp="l03_c",
        ))
        sess_snap = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess_snap.max_positions == 4
        assert math.isclose(sess_snap.risk_budget, 0.015, rel_tol=1e-12)
        assert sess_snap.top_n == 8 and sess_snap.hourly.top_n == 8
        assert math.isclose(sess_snap.min_vol24_usd, 50_000.0, rel_tol=1e-12)

        # Override active via active_overrides() (dict value without mutating config.*)
        active_ov["HL_SPOT_MR_MAX_POSITIONS"] = 2
        active_ov["HL_SPOT_MR_RISK_BUDGET"] = 0.004
        active_ov["HL_SPOT_MR_TOP_N"] = 5
        active_ov["HL_SPOT_MR_MIN_VOL24_USD"] = 200_000.0
        sess_snap.on_ws_rows([], now_ms=h0 + 4_000)
        assert sess_snap.max_positions == 2
        assert math.isclose(sess_snap.risk_budget, 0.004, rel_tol=1e-12)
        assert sess_snap.top_n == 5 and sess_snap.hourly.top_n == 5
        assert math.isclose(sess_snap.min_vol24_usd, 200_000.0, rel_tol=1e-12)
        assert math.isclose(sess_snap.hourly.order_usd, 850.0 / 2, rel_tol=1e-12)

        # Clear overrides -> reverts cleanly back to snapshot baseline (4, 0.015, 8, 50_000)
        active_ov.clear()
        sess_snap.on_ws_rows([], now_ms=h0 + 5_000)
        assert sess_snap.max_positions == 4
        assert math.isclose(sess_snap.risk_budget, 0.015, rel_tol=1e-12)
        assert sess_snap.top_n == 8 and sess_snap.hourly.top_n == 8
        assert math.isclose(sess_snap.min_vol24_usd, 50_000.0, rel_tol=1e-12)
        assert math.isclose(sess_snap.hourly.order_usd, 850.0 / 4, rel_tol=1e-12)

        # 4a. Startup with active override and no matching snapshot (config mutated before init):
        #     applies override immediately and reverts to config baseline when cleared.
        active_ov["HL_SPOT_MR_MAX_POSITIONS"] = 2
        monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 2)
        sess_start_no_snap = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess_start_no_snap.waiting_for_model is True
        assert sess_start_no_snap.max_positions == 2
        assert math.isclose(sess_start_no_snap.hourly.order_usd, 850.0 / 2, rel_tol=1e-12)

        active_ov.clear()
        monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 6)
        sess_start_no_snap.on_ws_rows([], now_ms=h0 + 6_000)
        assert sess_start_no_snap.max_positions == 6
        assert math.isclose(sess_start_no_snap.hourly.order_usd, 850.0 / 6, rel_tol=1e-12)

        # 4b. Startup with matching snapshot (baseline=4) and active override in active_overrides():
        #     applies override immediately at startup and reverts to snapshot baseline (4) when cleared.
        active_ov["HL_SPOT_MR_MAX_POSITIONS"] = 2
        sess_start_ov = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess_start_ov.waiting_for_model is False
        assert sess_start_ov.max_positions == 2
        assert math.isclose(sess_start_ov.hourly.order_usd, 850.0 / 2, rel_tol=1e-12)

        active_ov.clear()
        sess_start_ov.on_ws_rows([], now_ms=h0 + 7_000)
        assert sess_start_ov.max_positions == 4  # snapshot baseline
        assert math.isclose(sess_start_ov.hourly.order_usd, 850.0 / 4, rel_tol=1e-12)
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_high11_4h_quiet_altcoin_finalizes_only_on_continuous_rollover(db_conn, tmp_path, monkeypatch):
    """4h quiet altcoin (<200 1m bars) ignores mismatched 1h frames, holds forming 4h, and finalizes on 4h rollover."""
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    four_h = mr_1h.FOUR_H_MS
    ts_4h = [BASE_TS_MS + i * four_h for i in range(55)]
    _write_parquet(hist_dir, "4h", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts_4h, np.full(55, 95_000.0), vol_usd=500_000.0))
    _write_parquet(hist_dir, "4h", "QUIET/USDC", _make_bars_df("QUIET/USDC", "@222", ts_4h, np.full(55, 10.0), vol_usd=200_000.0))

    snap_ids: list[int] = []
    try:
        snap_ids.append(_insert_snapshot(brain_dir, strategy="rsi2_mr", timeframe="4h", stop_loss_frac=0.08, stamp="h11_4h"))
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess.timeframe == "4h" and sess.hourly.min_bar_minutes == 200
        n_before = sess.hourly._pairs["QUIET/USDC"].n_bars
        next_4h = ts_4h[-1] + four_h

        rows_mid: list[tuple[str, dict]] = [
            ("candles_1m", {
                "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h + m * MIN_MS,
                "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "vol_usd": 1_000.0, "n_trades": 5,
            })
            for m in range(5)
        ]
        # Mismatched 1h bar must be ignored
        rows_mid.append(("candles_1h", {
            "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h, "interval": "1h",
            "open": 99.0, "high": 99.5, "low": 98.0, "close": 99.0, "vol_usd": 999_999.0, "n_trades": 999,
        }))
        # Progressive forming 4h ticks
        rows_mid.append(("candles_4h", {
            "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h, "interval": "4h",
            "open": 10.0, "high": 10.3, "low": 9.9, "close": 10.15, "vol_usd": 50_000.0, "n_trades": 40,
        }))
        rows_mid.append(("candles_4h", {
            "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h, "interval": "4h",
            "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.40, "vol_usd": 120_000.0, "n_trades": 90,
        }))
        res_mid = sess.on_ws_rows(rows_mid, now_ms=next_4h + 2 * HOUR_MS, ws_session_id=1)
        assert res_mid["evals"] == 0
        assert len(sess.hourly._pairs["QUIET/USDC"].pending_closed) == 0

        # Continuous rollover to next_4h + 4h on same session confirms next_4h with close=10.40
        res_fin = sess.on_ws_rows([
            ("candles_4h", {
                "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h + four_h, "interval": "4h",
                "open": 10.40, "high": 10.45, "low": 10.35, "close": 10.42, "vol_usd": 5_000.0, "n_trades": 4,
            }),
        ], now_ms=next_4h + four_h + 3_500, ws_session_id=1)
        assert res_fin["evals"] == 1
        assert sess.hourly._pairs["QUIET/USDC"].n_bars == n_before + 1
        assert math.isclose(sess.hourly._pairs["QUIET/USDC"].closes[-1], 10.40, rel_tol=1e-12)
        assert sess.hourly.dropped_partial_bars == 0
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)
