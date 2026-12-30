"""Audit Wave 2 / Track 2D regression tests for Hyperliquid Spot:

- HIGH-27: Open-position exits (intrabar SL, pending target, hold timeout) and live marks keep running
  via `on_ws_rows(..., exits_only=True)` while `needs_rehydrate=True`, strictly suppressing bar
  finalization and new entries until gap recovery finishes.
- HIGH-28: Native `4h/*.parquet` (`load_4h_parquet`) and `1d/*.parquet` (`load_daily_parquet`) hydration
  with `resample_from_1h` fallback only when absent; active timeframe included in startup & reconnect
  backfill intervals and official Hyperliquid WS candle subscriptions forwarded to
  `HourlyBarState.push_official_closed_bar` so quiet altcoins finalize with `exchange_confirmed=True`.
- MED-24f: Post-stop-loss cooldowns restored from Postgres `hl_spot_positions` across restarts to block
  falling-knife re-entry.
- LOW-03e: NaN ATR sizing fallback (`0.02`), fee-inclusive SL trigger parity (`en_fill_px * (1 - sl)`),
  `stop_event` forwarding to `sync_spot_universe` in `backfill_spot`, `model_io.load_verified_bytes`
  zero-TOCTOU + symlink-safe `load_verified_artifact`, and `SpotPairSpec.sz_decimals` quantization helpers.
"""
from __future__ import annotations

import asyncio
import json
import math
import threading
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import websockets

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.db.connection import transaction
from fly_trader.hl_spot import backfill, mr_1h, mr_session, stream, venue
from fly_trader.train import model_io

HOUR_MS = mr_1h.HOUR_MS
FOUR_H_MS = mr_1h.FOUR_H_MS
DAY_MS = mr_1h.DAY_MS
MIN_MS = 60_000
BASE_TS_MS = int(datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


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


def _make_bars_df(
    pair: str,
    hl_coin: str,
    ts_list: list[int],
    closes: np.ndarray | list[float],
    *,
    spread: float = 0.004,
    vol_usd: float = 60_000.0,
    n_trades: int = 200,
) -> pd.DataFrame:
    c_arr = np.asarray(closes, dtype=np.float64)
    o_arr = np.empty_like(c_arr)
    o_arr[0] = c_arr[0]
    o_arr[1:] = c_arr[:-1]
    h_arr = np.maximum(o_arr, c_arr) * (1.0 + spread)
    l_arr = np.minimum(o_arr, c_arr) * (1.0 - spread)
    v_usd = np.full(len(ts_list), float(vol_usd), dtype=np.float64)
    volume_base = np.where(c_arr > 0.0, v_usd / c_arr, 0.0)
    return pd.DataFrame({
        "ts_ms": np.asarray(ts_list, dtype=np.int64),
        "pair": pair,
        "hl_coin": hl_coin,
        "open": o_arr,
        "high": h_arr,
        "low": l_arr,
        "close": c_arr,
        "volume": volume_base,
        "n_trades": np.full(len(ts_list), int(n_trades), dtype=np.int64),
        "vol_usd": v_usd,
    })


def _write_parquet(root: Path, interval: str, pair: str, df: pd.DataFrame) -> Path:
    d = root / interval
    d.mkdir(parents=True, exist_ok=True)
    fp = d / f"{backfill.safe_pair_name(pair)}.parquet"
    df[list(mr_1h.REQUIRED_BAR_COLS)].to_parquet(fp, index=False)
    return fp


def _wipe_db(*, snapshot_ids: list[int] | None = None, wipe_all_mr_snaps: bool = False) -> None:
    with transaction() as conn:
        conn.execute("DELETE FROM hl_spot_positions WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM hl_spot_equity WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM hl_spot_decisions WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM ui_settings WHERE key IN (%s, %s)", (mr_1h.ENABLED_KEY, mr_1h.STATUS_KEY))
        conn.execute("DELETE FROM book_state WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute(
            "UPDATE circuit_state SET fail_count = 0, tripped = false, kill_switch = false, "
            "kill_kind = NULL, kill_reason = NULL, peak_wealth = NULL, entries_paused = false WHERE id = %s",
            (rails.HL_SPOT_CIRCUIT,),
        )
        if wipe_all_mr_snaps:
            conn.execute("DELETE FROM brain_snapshots WHERE kind = %s", (mr_1h.SNAPSHOT_KIND,))
        elif snapshot_ids:
            conn.execute("DELETE FROM brain_snapshots WHERE id = ANY(%s)", (snapshot_ids,))


def _insert_snapshot(
    brain_dir: Path,
    *,
    strategy: str = "rsi2_mr",
    timeframe: str = "1h",
    stop_loss_frac: float = 0.08,
    sl_cooldown_bars: int = 6,
    deployable: bool = False,
    stamp: str = "w2d",
) -> tuple[int, Path, str]:
    dv = mr_1h.data_version()
    tf = mr_1h.get_timeframe_spec(timeframe)
    max_hold = tf.rebal_bars * 4 if strategy == "xs_momentum_top" else mr_1h.STRAT_SPECS[strategy].max_hold_bars
    payload = {
        "kind": mr_1h.SNAPSHOT_KIND,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_version": dv,
        "config": {
            "capital_usd": float(config.HL_SPOT_CAPITAL_USD),
            "max_positions": int(config.HL_SPOT_MR_MAX_POSITIONS),
            "risk_budget": float(config.HL_SPOT_MR_RISK_BUDGET),
            "top_n": int(config.HL_SPOT_MR_TOP_N),
            "min_vol24_usd": float(config.HL_SPOT_MR_MIN_VOL24_USD),
            "fee_hurdle_mult": float(config.HL_SPOT_MR_FEE_HURDLE_MULT),
            "sl_cooldown_bars": int(sl_cooldown_bars),
            "timeframe": timeframe,
        },
        "selected": {
            "timeframe": timeframe,
            "strategy": strategy,
            "stop_loss_frac": stop_loss_frac,
            "max_hold_bars": max_hold,
            "max_hold_h": max_hold,
            "deployable": deployable,
            "reason": "w2d test snapshot",
        },
        "per_strategy": {},
        "candidates": [],
        "diagnostics": [],
    }
    art_path, art_sha = mr_1h.save_artifact(payload, out_dir=brain_dir / "hl_spot_mr", stamp=stamp)
    note = {
        "venue": "hl_spot",
        "data_version": dv,
        "deployable": bool(deployable),
        "timeframe": timeframe,
        "strategy": strategy,
        "stop_loss_frac": stop_loss_frac,
        "reason": "w2d test snapshot",
    }
    with transaction() as conn:
        row = conn.execute(
            "INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s,%s,%s,%s) RETURNING id",
            (str(art_path), art_sha, mr_1h.SNAPSHOT_KIND, json.dumps(note)),
        ).fetchone()
    return int(row["id"]), art_path, art_sha


def _assert_conservation(sess: mr_session.HlSpotMrSession) -> None:
    with transaction() as conn:
        closed = conn.execute(
            "SELECT COALESCE(SUM(realized_usd), 0.0) AS r FROM hl_spot_positions WHERE book = %s AND status = 'closed'",
            (mr_session.BOOK,),
        ).fetchone()
        opens = conn.execute(
            "SELECT qty, mark_px, notional_usd, entry_fee_usd FROM hl_spot_positions WHERE book = %s AND status = 'open'",
            (mr_session.BOOK,),
        ).fetchall()
    realized = float(closed["r"])
    unrl = sum(float(p["qty"]) * float(p["mark_px"]) - (float(p["notional_usd"]) + float(p["entry_fee_usd"])) for p in opens)
    pos_val = sum(float(p["qty"]) * float(p["mark_px"]) for p in opens)
    eq = sess.cash_usd + pos_val
    assert abs((eq - sess.capital_usd) - (realized + unrl)) < 1e-8


# ---------------------------------------------------------------- HIGH-27
def test_high27_exits_only_executes_sl_target_timeout_marks_and_blocks_entries_and_bars(db_conn, tmp_path, monkeypatch):
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    t0_ms = BASE_TS_MS + 100 * HOUR_MS
    ts = [t0_ms - (60 - i) * HOUR_MS for i in range(60)]
    _write_parquet(hist_dir, "1h", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts, np.linspace(90_000.0, 91_000.0, 60)))
    _write_parquet(hist_dir, "1h", "HYPE/USDC", _make_bars_df("HYPE/USDC", "@107", ts, np.linspace(20.0, 22.0, 60)))
    _write_parquet(hist_dir, "1h", "PURR/USDC", _make_bars_df("PURR/USDC", "@0", ts, np.linspace(1.0, 1.1, 60)))
    _write_parquet(hist_dir, "1h", "USOL/USDC", _make_bars_df("USOL/USDC", "@156", ts, np.linspace(150.0, 160.0, 60)))

    snap_ids: list[int] = []
    try:
        sid, _, _ = _insert_snapshot(brain_dir, strategy="rsi2_mr", timeframe="1h", stop_loss_frac=0.08, stamp="h27")
        snap_ids.append(sid)
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)

        # Open 3 positions normally (HYPE for SL test, PURR for timeout test, USOL for pending target test)
        open_ms = t0_ms + 1_000
        for pair, coin, px in (("HYPE/USDC", "@107", 20.0), ("PURR/USDC", "@0", 1.0), ("USOL/USDC", "@156", 150.0)):
            sess.pending_entries[pair] = {
                "pair": pair, "hl_coin": coin, "sig_end_ms": open_ms - 500,
                "close": px, "atr14_pct": 0.02, "vol24_usd": 500_000.0, "med_vol1h_usd": 20_000.0,
                "trades24": 300, "dist": 0.15, "rt_est": 0.004, "target": px * 1.15, "edge_ratio": 30.0,
                "max_hold_bars": 16, "timeframe": "1h",
            }
        res_open = sess.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 19.95, "ask": 20.05, "mid": 20.0, "spread_bps": 50.0, "depth_usd": 10_000.0, "recv_ms": open_ms}),
            ("l2", {"pair": "PURR/USDC", "bid": 0.995, "ask": 1.005, "mid": 1.0, "spread_bps": 50.0, "depth_usd": 10_000.0, "recv_ms": open_ms}),
            ("l2", {"pair": "USOL/USDC", "bid": 149.8, "ask": 150.2, "mid": 150.0, "spread_bps": 26.0, "depth_usd": 10_000.0, "recv_ms": open_ms}),
        ], now_ms=open_ms)
        assert res_open["entered"] == 3 and res_open["open"] == 3
        hype_id = sess._open["HYPE/USDC"]["id"]
        purr_id = sess._open["PURR/USDC"]["id"]
        usol_id = sess._open["USOL/USDC"]["id"]
        n_bars_before = sess.hourly._pairs["HYPE/USDC"].n_bars

        # Queue a ready new entry AND a completed bar AND an official candle while exits_only=True!
        sess.pending_entries["NEWCOIN/USDC"] = {
            "pair": "NEWCOIN/USDC", "hl_coin": "@999", "sig_end_ms": open_ms,
            "close": 5.0, "atr14_pct": 0.02, "vol24_usd": 500_000.0, "med_vol1h_usd": 20_000.0,
            "trades24": 300, "dist": 0.20, "rt_est": 0.004, "target": 6.0, "edge_ratio": 40.0,
            "max_hold_bars": 16, "timeframe": "1h",
        }
        # Queue a pending mr_target exit for USOL
        sess.pending_exits["USOL/USDC"] = open_ms + 30_000

        # 1. Live mark updates + intrabar SL exit on HYPE + pending target exit on USOL while exits_only=True,
        #    while bar finalization and NEWCOIN entry are strictly suppressed!
        sl_lvl = mr_session._sl_trigger_price(sess._open["HYPE/USDC"])
        assert sl_lvl is not None
        tick_ms = t0_ms + HOUR_MS + 5_000  # past bar_end + grace_s -> would finalize if not exits_only!
        res_eo = sess.on_ws_rows([
            ("l2", {"pair": "NEWCOIN/USDC", "bid": 4.99, "ask": 5.01, "mid": 5.0, "spread_bps": 40.0, "depth_usd": 10_000.0, "recv_ms": tick_ms}),
            ("l2", {"pair": "PURR/USDC", "bid": 1.045, "ask": 1.055, "mid": 1.05, "spread_bps": 40.0, "depth_usd": 10_000.0, "recv_ms": tick_ms}),
            ("candles_1m", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": open_ms + MIN_MS,
                "open": 19.5, "high": 19.6, "low": sl_lvl * 0.99, "close": 19.2,
                "vol_usd": 20_000.0, "n_trades": 50, "exchange_confirmed": True,
            }),
            ("candles_1h", {
                "pair": "PURR/USDC", "hl_coin": "@0", "ts_ms": t0_ms,
                "open": 1.0, "high": 1.06, "low": 0.99, "close": 1.05,
                "vol_usd": 60_000.0, "n_trades": 200,
            }),
        ], now_ms=tick_ms, exits_only=True)

        assert res_eo["exits_only"] is True
        assert res_eo["evals"] == 0, "bar finalization MUST be suppressed when exits_only=True"
        assert sess.hourly._pairs["HYPE/USDC"].n_bars == n_bars_before
        assert res_eo["entered"] == 0 and "NEWCOIN/USDC" not in sess._open
        assert res_eo["exited"] == 2  # HYPE stop_loss + USOL mr_target
        assert "HYPE/USDC" not in sess._open and "USOL/USDC" not in sess._open
        assert "PURR/USDC" in sess._open
        assert math.isclose(sess._open["PURR/USDC"]["mark_px"], 1.05, rel_tol=1e-9)

        # 2. Empty-rows heartbeat with exits_only=True fires hold-timeout exit on PURR with zero entries
        timeout_ms = open_ms + int(sess._open["PURR/USDC"]["hold_s"] * 1000.0) + 1_000
        sess.pending_entries["NEWCOIN/USDC"] = {
            "pair": "NEWCOIN/USDC", "hl_coin": "@999", "sig_end_ms": timeout_ms - 1_000,
            "close": 5.0, "atr14_pct": 0.02, "vol24_usd": 500_000.0, "med_vol1h_usd": 20_000.0,
            "trades24": 300, "dist": 0.20, "rt_est": 0.004, "target": 6.0, "edge_ratio": 40.0,
            "max_hold_bars": 16, "timeframe": "1h",
        }
        res_to = sess.on_ws_rows([], now_ms=timeout_ms, exits_only=True)
        assert res_to["exited"] == 1 and res_to["entered"] == 0 and res_to["open"] == 0 and res_to["evals"] == 0

        with transaction() as conn:
            rows = {
                int(r["id"]): (r["status"], r["exit_kind"])
                for r in conn.execute(
                    "SELECT id, status, exit_kind FROM hl_spot_positions WHERE id = ANY(%s)",
                    ([hype_id, purr_id, usol_id],),
                ).fetchall()
            }
        assert rows[hype_id] == ("closed", "stop_loss")
        assert rows[usol_id] == ("closed", "mr_target")
        assert rows[purr_id] == ("closed", "timeout")
        _assert_conservation(sess)
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_high27_stream_loop_calls_mr_session_with_exits_only_while_rehydrate_pending(monkeypatch):
    fake_clock = [1000.0]
    fake_time = types.SimpleNamespace(
        monotonic=lambda: fake_clock[0],
        time=lambda: 1_700_000_000.0,
    )
    stop_ev = threading.Event()
    calls: list[tuple[list, bool]] = []
    connect_n = [0]
    bf_n = [0]

    class _FakeWs:
        def __init__(self):
            self._step = 0

        async def __aenter__(self):
            connect_n[0] += 1
            if connect_n[0] == 1:
                fake_clock[0] += 5.0
                raise OSError("initial drop")
            if connect_n[0] == 2:
                fake_clock[0] += 70.0  # >60s outage -> needs_rehydrate=True
                raise OSError("still down")
            return self

        async def __aexit__(self, *_a):
            return False

        async def send(self, _msg):
            return None

        async def recv(self):
            self._step += 1
            if self._step == 1:
                # While needs_rehydrate=True (pre-connect backfill failed), deliver L2 frame
                return json.dumps({
                    "channel": "l2Book",
                    "data": {
                        "coin": "@107",
                        "time": 1_700_000_001_000,
                        "levels": [[{"px": "18.0", "sz": "500"}], [{"px": "18.1", "sz": "500"}]],
                    },
                })
            if self._step == 2:
                # Heartbeat timeout while still needs_rehydrate=True
                raise asyncio.TimeoutError
            if self._step == 3:
                # Advance clock past gap retry backoff so background gap recovery launches & completes
                fake_clock[0] += 10.0
                await asyncio.sleep(0.02)
                return json.dumps({"channel": "pong"})
            if self._step == 4:
                # Allow background gap recovery task to finish and clear needs_rehydrate
                await asyncio.sleep(0.05)
                return json.dumps({
                    "channel": "l2Book",
                    "data": {
                        "coin": "@107",
                        "time": 1_700_000_010_000,
                        "levels": [[{"px": "18.2", "sz": "500"}], [{"px": "18.3", "sz": "500"}]],
                    },
                })
            stop_ev.set()
            raise asyncio.TimeoutError

    def _fake_backfill(**kwargs):
        bf_n[0] += 1
        if kwargs.get("persist_run"):
            return {"status": "ok"}  # startup
        if bf_n[0] == 2:
            return {"status": "error", "error": "rest timeout"}  # fails pre-connect -> keeps needs_rehydrate=True
        return {"status": "ok"}  # succeeds in background

    class _FakeMrSession:
        timeframe = "1h"

        def open_coin_map(self):
            return {"@107": "HYPE/USDC"}

        def rehydrate_after_gap(self):
            return None

        def on_ws_rows(self, rows, *, exits_only: bool = False):
            calls.append((list(rows), bool(exits_only)))

        def flush_mark(self):
            return None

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

    def _fast_wait(timeout=None):
        if timeout:
            fake_clock[0] += min(float(timeout), 2.0)
        return stop_ev.is_set()

    stop_ev.wait = _fast_wait  # type: ignore[method-assign]
    monkeypatch.setattr(stream, "time", fake_time)
    monkeypatch.setattr(stream, "_peek_active_model_timeframe", lambda: "1h")
    monkeypatch.setattr(stream, "_sync_universe_blocking", lambda *_a, **_kw: {"@107": "HYPE/USDC"})
    monkeypatch.setattr(stream, "_write_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(stream, "_try_init_mr_session", lambda: _FakeMrSession())
    monkeypatch.setattr(stream, "backfill_spot", _fake_backfill)
    monkeypatch.setattr(stream, "SpotWsRecorder", _FakeRecorder)
    monkeypatch.setattr(websockets, "connect", lambda *_a, **_kw: _FakeWs())

    asyncio.run(stream._run_loop(stop_ev))

    # Must have received both live WS row AND empty heartbeat with exits_only=True during unresolved gap,
    # followed by exits_only=False once background gap recovery succeeded.
    eo_true = [c for c in calls if c[1] is True]
    eo_false = [c for c in calls if c[1] is False]
    assert any(len(rows) > 0 for rows, _ in eo_true), f"expected WS rows forwarded with exits_only=True: {calls}"
    assert any(len(rows) == 0 for rows, _ in eo_true), f"expected heartbeat forwarded with exits_only=True: {calls}"
    assert any(len(rows) > 0 for rows, _ in eo_false), f"expected normal exits_only=False after recovery: {calls}"


# ---------------------------------------------------------------- HIGH-28
def test_high28_native_4h_and_1d_parquet_hydration_and_fallback(db_conn, tmp_path, monkeypatch):
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    resample_calls: list[str] = []
    real_resample = mr_1h.resample_from_1h

    def _spy_resample(bars_1h, timeframe):
        resample_calls.append(timeframe)
        return real_resample(bars_1h, timeframe)

    monkeypatch.setattr(mr_1h, "resample_from_1h", _spy_resample)

    snap_ids: list[int] = []
    try:
        # 1. Native 4h/*.parquet used directly (distinct price 44.44 vs 1h price 11.11) without calling resample_from_1h
        ts_4h = [BASE_TS_MS + i * FOUR_H_MS for i in range(60)]
        ts_1h = [BASE_TS_MS + i * HOUR_MS for i in range(240)]
        _write_parquet(hist_dir, "4h", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts_4h, np.full(60, 95_000.0), vol_usd=400_000.0))
        _write_parquet(hist_dir, "4h", "HYPE/USDC", _make_bars_df("HYPE/USDC", "@107", ts_4h, np.linspace(40.0, 44.44, 60), vol_usd=200_000.0))
        _write_parquet(hist_dir, "1h", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts_1h, np.full(240, 80_000.0), vol_usd=100_000.0))
        _write_parquet(hist_dir, "1h", "HYPE/USDC", _make_bars_df("HYPE/USDC", "@107", ts_1h, np.full(240, 11.11), vol_usd=50_000.0))

        s4h, _, _ = _insert_snapshot(brain_dir, strategy="rsi2_mr", timeframe="4h", stop_loss_frac=0.08, stamp="h28_4h")
        snap_ids.append(s4h)
        sess_4h = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess_4h.timeframe == "4h"
        assert resample_calls == [], f"native 4h parquets MUST NOT call resample_from_1h, got {resample_calls}"
        assert sess_4h.hourly._pairs["HYPE/USDC"].n_bars == 60
        assert math.isclose(sess_4h._last_close["HYPE/USDC"], 44.44, rel_tol=1e-9)
        assert "HYPE/USDC" in sess_4h._warm_pairs

        # 2. Fallback to resample_from_1h ONLY when native 4h/*.parquet are absent
        for p in (hist_dir / "4h").glob("*.parquet"):
            p.unlink()
        sess_4h_fb = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert resample_calls == ["4h"]
        assert sess_4h_fb.hourly._pairs["HYPE/USDC"].n_bars == 60
        assert math.isclose(sess_4h_fb._last_close["HYPE/USDC"], 11.11, rel_tol=1e-9)

        # 3. Native 1d/*.parquet used directly (distinct price 77.77) without calling resample_from_1h
        resample_calls.clear()
        ts_1d = [BASE_TS_MS + i * DAY_MS for i in range(50)]
        _write_parquet(hist_dir, "1d", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts_1d, np.full(50, 96_000.0), vol_usd=2_000_000.0, n_trades=2000))
        _write_parquet(hist_dir, "1d", "HYPE/USDC", _make_bars_df("HYPE/USDC", "@107", ts_1d, np.linspace(70.0, 77.77, 50), vol_usd=1_000_000.0, n_trades=1500))

        s1d, _, _ = _insert_snapshot(brain_dir, strategy="rsi2_mr", timeframe="1d", stop_loss_frac=0.08, stamp="h28_1d")
        snap_ids.append(s1d)
        sess_1d = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess_1d.timeframe == "1d"
        assert resample_calls == [], f"native 1d parquets MUST NOT call resample_from_1h, got {resample_calls}"
        assert sess_1d.hourly._pairs["HYPE/USDC"].n_bars == 50
        assert math.isclose(sess_1d._last_close["HYPE/USDC"], 77.77, rel_tol=1e-9)
        assert "HYPE/USDC" in sess_1d._warm_pairs

        # 4. Fallback to resample_from_1h("1d") ONLY when native 1d/*.parquet are absent
        for p in (hist_dir / "1d").glob("*.parquet"):
            p.unlink()
        sess_1d_fb = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert resample_calls == ["1d"]
        assert sess_1d_fb.hourly._pairs["HYPE/USDC"].n_bars == 10  # 240h / 24h = 10 complete UTC days
        assert math.isclose(sess_1d_fb._last_close["HYPE/USDC"], 11.11, rel_tol=1e-9)
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_high28_stream_subscribes_active_tf_backfills_tf_and_forwards_official_candles(db_conn, tmp_path, monkeypatch):
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    # 1. Verify _catchup_intervals & _backfill_gap_ok respect active timeframe (4h / 1d)
    assert stream._catchup_intervals("1h") == ("1h", "1m")
    assert stream._catchup_intervals("4h") == ("4h", "1h", "1m")
    assert stream._catchup_intervals("1d") == ("1d", "1h", "1m")
    assert stream._backfill_gap_ok({
        "status": "partial",
        "detail": {"by_interval": {"4h": {"pairs_ok": 0}, "1h": {"pairs_ok": 5}}, "errors": []},
    }, primary_interval="4h") is False
    assert stream._backfill_gap_ok({
        "status": "partial",
        "detail": {
            "by_interval": {"4h": {"pairs_ok": 3}},
            "errors": [{"interval": "4h", "pair": stream.UBTC_PAIR, "error": "429"}],
        },
    }, require_ubtc=True, primary_interval="4h") is False
    assert stream._backfill_gap_ok({
        "status": "partial",
        "detail": {"by_interval": {"4h": {"pairs_ok": 3}}, "errors": []},
    }, require_ubtc=True, primary_interval="4h") is True

    # 2. Verify parse_ws_messages maps official 1h/4h/1d candle channels cleanly
    c2p = {"@107": "HYPE/USDC", "@142": "UBTC/USDC"}
    parsed_4h = stream.parse_ws_messages({
        "channel": "candle",
        "data": {"s": "@107", "t": BASE_TS_MS, "T": BASE_TS_MS + FOUR_H_MS - 1, "i": "4h", "o": "20", "h": "21", "l": "19", "c": "20.5", "v": "1000", "n": 40},
    }, c2p, recv_ms=BASE_TS_MS + FOUR_H_MS)
    assert len(parsed_4h) == 1 and parsed_4h[0][0] == "candles_4h"
    assert parsed_4h[0][1]["interval"] == "4h" and parsed_4h[0][1]["close_ts_ms"] == BASE_TS_MS + FOUR_H_MS - 1

    # 3. Verify stream._run_loop backfills active 4h timeframe on startup & gap, subscribes to 4h WS candle,
    #    and forwards official 4h candle frames into mr_session.on_ws_rows!
    fake_clock = [1000.0]
    fake_time = types.SimpleNamespace(monotonic=lambda: fake_clock[0], time=lambda: 1_700_000_000.0)
    stop_ev = threading.Event()
    backfill_ivs_seen: list[tuple[str, ...]] = []
    subs_sent: list[dict] = []
    forwarded_rows: list[tuple[str, dict]] = []
    connect_n = [0]

    class _FakeWs:
        def __init__(self):
            self._rx = 0

        async def __aenter__(self):
            connect_n[0] += 1
            if connect_n[0] == 1:
                fake_clock[0] += 10.0
                raise OSError("drop 1")
            if connect_n[0] == 2:
                fake_clock[0] += 70.0  # >60s -> triggers gap backfill with 4h!
                raise OSError("drop 2")
            return self

        async def __aexit__(self, *_a):
            return False

        async def send(self, raw):
            msg = json.loads(raw)
            if msg.get("method") == "subscribe":
                subs_sent.append(msg["subscription"])

        async def recv(self):
            self._rx += 1
            if self._rx == 1:
                return json.dumps({
                    "channel": "candle",
                    "data": {
                        "s": "@107", "t": BASE_TS_MS, "T": BASE_TS_MS + FOUR_H_MS - 1,
                        "i": "4h", "o": "20", "h": "21", "l": "19", "c": "20.5", "v": "1000", "n": 40,
                    },
                })
            stop_ev.set()
            raise asyncio.TimeoutError

    class _FakeMr4h:
        timeframe = "4h"

        def open_coin_map(self):
            return {}

        def rehydrate_after_gap(self):
            return None

        def on_ws_rows(self, rows, *, exits_only: bool = False):
            forwarded_rows.extend(rows)

        def flush_mark(self):
            return None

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

    def _fake_bf(**kwargs):
        backfill_ivs_seen.append(tuple(kwargs["intervals"]))
        return {"status": "ok"}

    stop_ev.wait = lambda timeout=None: (fake_clock.__setitem__(0, fake_clock[0] + 1.0) or stop_ev.is_set())  # type: ignore[method-assign]
    monkeypatch.setattr(stream, "time", fake_time)
    monkeypatch.setattr(stream, "_peek_active_model_timeframe", lambda: "4h")
    monkeypatch.setattr(stream, "_sync_universe_blocking", lambda *_a, **_kw: {"@107": "HYPE/USDC"})
    monkeypatch.setattr(stream, "_write_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(stream, "_try_init_mr_session", lambda: _FakeMr4h())
    monkeypatch.setattr(stream, "backfill_spot", _fake_bf)
    monkeypatch.setattr(stream, "SpotWsRecorder", _FakeRecorder)
    monkeypatch.setattr(websockets, "connect", lambda *_a, **_kw: _FakeWs())

    asyncio.run(stream._run_loop(stop_ev))

    assert len(backfill_ivs_seen) == 2  # startup + reconnect gap
    assert backfill_ivs_seen[0] == ("4h", "1h", "1m")
    assert backfill_ivs_seen[1] == ("4h", "1h", "1m")
    candle_subs = {(s["coin"], s["interval"]) for s in subs_sent if s.get("type") == "candle"}
    assert ("@107", "1m") in candle_subs and ("@107", "4h") in candle_subs
    assert any(st == "candles_4h" and r["pair"] == "HYPE/USDC" for st, r in forwarded_rows)

    # 4. End-to-end real HlSpotMrSession(4h): quiet altcoin with ONLY 5 1m frames (< 200 threshold!)
    #    STILL finalizes cleanly via official candles_4h -> push_official_closed_bar (0 dropped_partial_bars),
    #    while a mismatched candles_1h frame at a 4h boundary is strictly ignored!
    snap_ids: list[int] = []
    try:
        t_start = BASE_TS_MS
        ts_4h = [t_start + i * FOUR_H_MS for i in range(55)]
        _write_parquet(hist_dir, "4h", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts_4h, np.full(55, 95_000.0), vol_usd=500_000.0))
        _write_parquet(hist_dir, "4h", "QUIET/USDC", _make_bars_df("QUIET/USDC", "@222", ts_4h, np.full(55, 10.0), vol_usd=200_000.0))
        sid, _, _ = _insert_snapshot(brain_dir, strategy="rsi2_mr", timeframe="4h", stop_loss_frac=0.08, stamp="h28_quiet")
        snap_ids.append(sid)

        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess.timeframe == "4h"
        assert sess.hourly.min_bar_minutes == 200
        n_before = sess.hourly._pairs["QUIET/USDC"].n_bars

        next_4h = ts_4h[-1] + FOUR_H_MS
        # Feed only 5 1m frames (far below 200!) + a mismatched candles_1h frame (MUST be ignored!)
        # + progressive official candles_4h updates (forming -> final)
        rows_quiet: list[tuple[str, dict]] = []
        for m in range(5):
            rows_quiet.append(("candles_1m", {
                "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h + m * MIN_MS,
                "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
                "vol_usd": 1_000.0, "n_trades": 5,
            }))
        # Mismatched candles_1h at exact 4h boundary must NOT hijack 4h bar!
        rows_quiet.append(("candles_1h", {
            "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h,
            "interval": "1h", "open": 99.0, "high": 99.5, "low": 98.0, "close": 99.0,
            "vol_usd": 999_999.0, "n_trades": 999,
        }))
        # Progressive official 4h bar update, then final authoritative official 4h bar update
        rows_quiet.append(("candles_4h", {
            "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h,
            "interval": "4h", "open": 10.0, "high": 10.3, "low": 9.9, "close": 10.15,
            "vol_usd": 50_000.0, "n_trades": 40,
        }))
        rows_quiet.append(("candles_4h", {
            "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h,
            "interval": "4h", "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.40,
            "vol_usd": 120_000.0, "n_trades": 90,
        }))
        # Mid-bar tick: official 4h bar is buffered as forming, NOT finalized early!
        res_mid = sess.on_ws_rows(rows_quiet, now_ms=next_4h + 2 * HOUR_MS)
        assert res_mid["evals"] == 0
        assert sess.hourly._pairs["QUIET/USDC"].n_bars == n_before

        # Next 4h bucket arrives on the same WS session -> confirms rollover of next_4h bar
        # and finalizes it with exact final close 10.40 and 0 dropped partial bars!
        res_fin = sess.on_ws_rows([("candles_4h", {
            "pair": "QUIET/USDC", "hl_coin": "@222", "ts_ms": next_4h + FOUR_H_MS,
            "interval": "4h", "open": 10.40, "high": 10.45, "low": 10.35, "close": 10.42,
            "vol_usd": 5_000.0, "n_trades": 5,
        })], now_ms=next_4h + FOUR_H_MS + 3_500)
        assert res_fin["evals"] == 1
        assert sess.hourly._pairs["QUIET/USDC"].n_bars == n_before + 1
        assert sess.hourly.dropped_partial_bars == 0
        assert math.isclose(sess._last_close["QUIET/USDC"], 10.42, rel_tol=1e-9)
        assert math.isclose(sess.hourly._pairs["QUIET/USDC"].closes[-1], 10.40, rel_tol=1e-9)
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


# ---------------------------------------------------------------- MED-24f
def test_med24f_sl_cooldown_persists_across_restart_and_blocks_reentry(db_conn, tmp_path, monkeypatch):
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_db(wipe_all_mr_snaps=True)

    snap_ids: list[int] = []
    try:
        sid, _, _ = _insert_snapshot(
            brain_dir, strategy="rsi2_mr", timeframe="1h", stop_loss_frac=0.08, sl_cooldown_bars=6, stamp="m24f",
        )
        snap_ids.append(sid)

        now_dt = datetime.now(timezone.utc)
        now_ms = int(now_dt.timestamp() * 1000)
        hype_closed_dt = now_dt - timedelta(minutes=30)      # recent SL -> unexpired (5.5h remaining)
        purr_closed_dt = now_dt - timedelta(hours=10)        # old SL -> expired (> 6h ago)
        usol_closed_dt = now_dt - timedelta(minutes=5)       # recent mr_target -> NOT a stop_loss!
        eth_closed_dt = now_dt - timedelta(hours=10)         # 4h SL -> 6 * 4h = 24h cooldown -> unexpired (14h remaining)!

        with transaction() as conn:
            conn.execute(
                """INSERT INTO hl_spot_positions (
                    book, pair, hl_coin, strategy, snapshot_id, status, opened_at, closed_at,
                    entry_px, mark_px, exit_px, qty, notional_usd, entry_fee_usd, exit_fee_usd,
                    realized_usd, net_ret, stop_loss_frac, hold_s, exit_kind, detail
                ) VALUES
                (%s, 'HYPE/USDC', '@107', 'rsi2_mr', %s, 'closed', %s, %s, 20.0, 18.2, 18.2, 5.0, 100.0, 0.07, 0.06, -9.13, -0.091, 0.08, 1800.0, 'stop_loss', '{"timeframe":"1h"}'::jsonb),
                (%s, 'PURR/USDC', '@0',   'rsi2_mr', %s, 'closed', %s, %s,  1.0,  0.9,  0.9, 100.0, 100.0, 0.07, 0.06, -10.13, -0.101, 0.08, 1800.0, 'stop_loss', '{"timeframe":"1h"}'::jsonb),
                (%s, 'USOL/USDC', '@156', 'rsi2_mr', %s, 'closed', %s, %s, 150.0, 158.0, 158.0, 0.6, 90.0, 0.06, 0.06, 4.68, 0.052, 0.08, 1800.0, 'mr_target', '{"timeframe":"1h"}'::jsonb),
                (%s, 'UETH/USDC', '@151', 'rsi2_mr', %s, 'closed', %s, %s, 3000.0, 2740.0, 2740.0, 0.03, 90.0, 0.06, 0.05, -7.91, -0.088, 0.08, 3600.0, 'stop_loss', '{"timeframe":"4h"}'::jsonb)
                """,
                (
                    mr_session.BOOK, sid, hype_closed_dt - timedelta(hours=1), hype_closed_dt,
                    mr_session.BOOK, sid, purr_closed_dt - timedelta(hours=1), purr_closed_dt,
                    mr_session.BOOK, sid, usol_closed_dt - timedelta(hours=1), usol_closed_dt,
                    mr_session.BOOK, sid, eth_closed_dt - timedelta(hours=4), eth_closed_dt,
                ),
            )

        # Fresh session simulates immediate restart after stop-loss
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        exp_hype_until = int(hype_closed_dt.timestamp() * 1000.0) + 6 * HOUR_MS
        exp_eth_until = int(eth_closed_dt.timestamp() * 1000.0) + 6 * FOUR_H_MS

        assert ("HYPE/USDC", "rsi2_mr") in sess._sl_cooldown_until_ms
        assert abs(sess._sl_cooldown_until_ms[("HYPE/USDC", "rsi2_mr")] - exp_hype_until) <= 10
        assert ("UETH/USDC", "rsi2_mr") in sess._sl_cooldown_until_ms
        assert abs(sess._sl_cooldown_until_ms[("UETH/USDC", "rsi2_mr")] - exp_eth_until) <= 10
        assert ("PURR/USDC", "rsi2_mr") not in sess._sl_cooldown_until_ms  # expired
        assert ("USOL/USDC", "rsi2_mr") not in sess._sl_cooldown_until_ms  # mr_target, not SL

        # Falling-knife re-entry on HYPE/USDC right after restart MUST be blocked, while USOL enters cleanly!
        for pair, coin, px in (("HYPE/USDC", "@107", 18.0), ("USOL/USDC", "@156", 150.0)):
            sess.pending_entries[pair] = {
                "pair": pair, "hl_coin": coin, "sig_end_ms": now_ms - 1_000,
                "close": px, "atr14_pct": 0.02, "vol24_usd": 500_000.0, "med_vol1h_usd": 20_000.0,
                "trades24": 300, "dist": 0.15, "rt_est": 0.004, "target": px * 1.15, "edge_ratio": 30.0,
                "max_hold_bars": 16, "timeframe": "1h",
            }
        res_block = sess.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 17.95, "ask": 18.05, "mid": 18.0, "spread_bps": 50.0, "depth_usd": 10_000.0, "recv_ms": now_ms}),
            ("l2", {"pair": "USOL/USDC", "bid": 149.8, "ask": 150.2, "mid": 150.0, "spread_bps": 26.0, "depth_usd": 10_000.0, "recv_ms": now_ms}),
        ], now_ms=now_ms)
        assert res_block["entered"] == 1
        assert "HYPE/USDC" not in sess._open
        assert "USOL/USDC" in sess._open

        # After cooldown expires, HYPE/USDC re-entry is allowed
        after_cd_ms = exp_hype_until + 1_000
        sess.pending_entries["HYPE/USDC"] = {
            "pair": "HYPE/USDC", "hl_coin": "@107", "sig_end_ms": after_cd_ms - 1_000,
            "close": 18.0, "atr14_pct": 0.02, "vol24_usd": 500_000.0, "med_vol1h_usd": 20_000.0,
            "trades24": 300, "dist": 0.15, "rt_est": 0.004, "target": 21.0, "edge_ratio": 30.0,
            "max_hold_bars": 16, "timeframe": "1h",
        }
        res_ok = sess.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 17.95, "ask": 18.05, "mid": 18.0, "spread_bps": 50.0, "depth_usd": 10_000.0, "recv_ms": after_cd_ms}),
        ], now_ms=after_cd_ms)
        assert res_ok["entered"] == 1 and "HYPE/USDC" in sess._open
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


# ---------------------------------------------------------------- LOW-03e
def test_low03e_nan_atr_fallback_sl_fee_parity_and_sz_decimals_quantization(db_conn, tmp_path, monkeypatch):
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hist"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.002)  # eq=1000 -> 1000*0.002/0.02 = $100 (< slot_cap $141.67)
    _wipe_db(wipe_all_mr_snaps=True)

    # 1. SpotPairSpec rounding helpers (exact Decimal, ROUND_DOWN on open, spot price ticks)
    spec_hype = venue.SpotPairSpec(
        pair="HYPE/USDC", hl_coin="@107", spot_idx=107, base_token="HYPE", quote_token="USDC",
        sz_decimals=2, wei_decimals=8, mark_px=25.0, mid_px=25.0, prev_day_px=24.0,
        day_ntl_vlm=2_000_000.0, day_base_vlm=80_000.0, circulating_supply=1_000_000.0,
    )
    assert math.isclose(spec_hype.round_size(1.589), 1.58, abs_tol=1e-12)  # ROUND_DOWN on open
    assert spec_hype.format_size_wire(1.589) == "1.58"
    assert math.isclose(spec_hype.round_size(0.3 - 0.1), 0.2, abs_tol=1e-12)  # IEEE-754 snap
    assert spec_hype.round_size(float("nan")) == 0.0
    assert spec_hype.round_size(-1.0) == 0.0
    assert math.isclose(spec_hype.round_price(25.123456, rounding="down"), 25.123, abs_tol=1e-12)
    assert spec_hype.format_price_wire(25.123456, rounding="down") == "25.123"

    spec_purr = venue.SpotPairSpec(
        pair="PURR/USDC", hl_coin="PURR/USDC", spot_idx=0, base_token="PURR", quote_token="USDC",
        sz_decimals=0, wei_decimals=5, mark_px=0.25, mid_px=0.25, prev_day_px=0.24,
        day_ntl_vlm=500_000.0, day_base_vlm=2_000_000.0, circulating_supply=1_000_000.0,
    )
    assert spec_purr.round_size(99.9) == 99.0
    assert spec_purr.format_size_wire(99.9) == "99"

    snap_ids: list[int] = []
    try:
        sid, _, _ = _insert_snapshot(brain_dir, strategy="rsi2_mr", timeframe="1h", stop_loss_frac=0.08, stamp="l03e")
        snap_ids.append(sid)

        # 2. NaN ATR fallback must size with 0.02 ($100), NOT 0.005 ($400 capped to slot_cap $141.67)!
        sess = mr_session.HlSpotMrSession(
            history_dir=hist_dir, capital_usd=1000.0, risk_budget=0.002,
            quantize_qty=False, sz_decimals={"HYPE/USDC": 2},
        )
        t_en = BASE_TS_MS + 100 * HOUR_MS
        sess.pending_entries["HYPE/USDC"] = {
            "pair": "HYPE/USDC", "hl_coin": "@107", "sig_end_ms": t_en - 500,
            "close": 100.0, "atr14_pct": float("nan"), "vol24_usd": 5_000_000.0, "med_vol1h_usd": 200_000.0,
            "trades24": 500, "dist": 0.15, "rt_est": 0.003, "target": 115.0, "edge_ratio": 40.0,
            "max_hold_bars": 16, "timeframe": "1h",
        }
        res_en = sess.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 99.98, "ask": 100.0, "mid": 99.99, "spread_bps": 2.0, "depth_usd": 50_000.0, "recv_ms": t_en}),
        ], now_ms=t_en)
        assert res_en["entered"] == 1
        pos = sess._open["HYPE/USDC"]
        assert math.isclose(pos["detail"]["atr_for_size"], 0.02, abs_tol=1e-12)
        assert math.isclose(pos["notional_usd"], 100.0, rel_tol=1e-9)
        assert pos["detail"]["sz_decimals"] == 2
        assert pos["detail"]["quantized_qty"] == spec_hype.round_size(pos["qty"])

        # 3. Fee-inclusive SL reference parity with mr_1h.simulate_trades:
        #    entry_px ~ 100.0001 -> pre-fee SL = entry_px * 0.92; fee-inclusive SL = entry_px * (1 + TAKER_FEE) * 0.92!
        pre_fee_sl = pos["entry_px"] * (1.0 - 0.08)
        fee_incl_sl = pos["entry_px"] * (1.0 + mr_1h.TAKER_FEE) * (1.0 - 0.08)
        assert fee_incl_sl > pre_fee_sl
        mid_between = 0.5 * (pre_fee_sl + fee_incl_sl)  # strictly > pre_fee_sl AND strictly < fee_incl_sl!

        # Price strictly above fee-inclusive SL does NOT trigger
        res_no = sess.on_ws_rows([
            ("candles_1m", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": t_en + MIN_MS,
                "open": 95.0, "high": 96.0, "low": fee_incl_sl + 0.05, "close": 95.5,
                "vol_usd": 5_000.0, "n_trades": 20,
            }),
        ], now_ms=t_en + 2 * MIN_MS)
        assert res_no["exited"] == 0 and "HYPE/USDC" in sess._open

        # Price at mid_between (between pre-fee SL and fee-inclusive SL) MUST trigger stop_loss!
        res_hit = sess.on_ws_rows([
            ("candles_1m", {
                "pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": t_en + 2 * MIN_MS,
                "open": 95.0, "high": 95.5, "low": mid_between, "close": 95.0,
                "vol_usd": 5_000.0, "n_trades": 20,
            }),
        ], now_ms=t_en + 3 * MIN_MS)
        assert res_hit["exited"] == 1 and "HYPE/USDC" not in sess._open
        _assert_conservation(sess)

        # 4. Quantized entry mode (quantize_qty=True) floors qty to sz_decimals and preserves exact conservation
        _wipe_db(snapshot_ids=[], wipe_all_mr_snaps=False)
        sess_q = mr_session.HlSpotMrSession(
            history_dir=hist_dir, capital_usd=1000.0, risk_budget=0.002,
            quantize_qty=True,
        )
        sess_q.update_pair_specs({"PURR/USDC": spec_purr, "HYPE/USDC": spec_hype})
        sess_q.pending_entries["HYPE/USDC"] = {
            "pair": "HYPE/USDC", "hl_coin": "@107", "sig_end_ms": t_en - 500,
            "close": 18.95, "atr14_pct": 0.02, "vol24_usd": 5_000_000.0, "med_vol1h_usd": 200_000.0,
            "trades24": 500, "dist": 0.15, "rt_est": 0.003, "target": 22.0, "edge_ratio": 40.0,
            "max_hold_bars": 16, "timeframe": "1h",
        }
        res_q = sess_q.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 18.94, "ask": 18.95, "mid": 18.945, "spread_bps": 5.0, "depth_usd": 50_000.0, "recv_ms": t_en}),
        ], now_ms=t_en)
        assert res_q["entered"] == 1
        qp = sess_q._open["HYPE/USDC"]
        # 100 / 18.95xx ~ 5.276... -> quantized ROUND_DOWN to 2 decimals = 5.27
        assert math.isclose(qp["qty"], round(qp["qty"], 2), abs_tol=1e-12)
        assert qp["qty"] == spec_hype.round_size(100.0 / qp["entry_px"])
        assert math.isclose(qp["notional_usd"], qp["qty"] * qp["entry_px"], rel_tol=1e-12)
        _assert_conservation(sess_q)
    finally:
        _wipe_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_low03e_backfill_forwards_stop_event_to_sync_spot_universe(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    seen: list[threading.Event | None] = []
    ev = threading.Event()
    ev.set()

    def _spy_sync(**kwargs):
        seen.append(kwargs.get("stop_event"))
        # Real sync_spot_universe returns {} immediately when stop_event is set (zero HTTP!)
        return venue.sync_spot_universe(**kwargs)

    monkeypatch.setattr(backfill, "sync_spot_universe", _spy_sync)
    res = backfill.backfill_spot(
        intervals=("1h",),
        stop_event=ev,
        persist_run=False,
        api_url="https://unreachable.invalid/info",
    )
    assert seen == [ev]
    assert res["status"] == "stopped"
    assert res["n_pairs"] == 0 and res["n_bars_added"] == 0


def test_low03e_load_verified_artifact_uses_load_verified_bytes_and_blocks_symlinks(tmp_path, monkeypatch):
    brain_dir = tmp_path / "brain"
    mr_dir = brain_dir / "hl_spot_mr"
    mr_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    payload = {"kind": mr_1h.SNAPSHOT_KIND, "selected": {"strategy": "rsi2_mr", "timeframe": "1h"}}
    art_path, art_sha = mr_1h.save_artifact(payload, out_dir=mr_dir, stamp="verified")

    # 1. Verify delegation to model_io.load_verified_bytes (and NO Path.read_text reopen TOCTOU!)
    lvb_calls: list[Path] = []
    real_lvb = model_io.load_verified_bytes

    def _spy_lvb(path, *, allow_root, expected_sha256=None):
        lvb_calls.append(Path(path))
        return real_lvb(path, allow_root=allow_root, expected_sha256=expected_sha256)

    monkeypatch.setattr(model_io, "load_verified_bytes", _spy_lvb)
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not reopen via read_text")))

    loaded = mr_1h.load_verified_artifact(art_path, expected_sha256=art_sha, allow_root=brain_dir)
    assert loaded["selected"]["strategy"] == "rsi2_mr"
    assert lvb_calls == [art_path]

    # 2. Leaf symlink inside allow_root rejected
    leaf_link = mr_dir / "leaf_link.json"
    leaf_link.symlink_to(art_path)
    with pytest.raises(ValueError, match="symlink"):
        mr_1h.load_verified_artifact(leaf_link, expected_sha256=art_sha, allow_root=brain_dir)

    # 3. Intermediate directory symlink inside allow_root rejected
    dir_link = brain_dir / "sym_dir"
    dir_link.symlink_to(mr_dir)
    with pytest.raises(ValueError, match="symlink"):
        mr_1h.load_verified_artifact(dir_link / art_path.name, expected_sha256=art_sha, allow_root=brain_dir)

    # 4. Outside allow_root rejected
    out_path = outside_dir / "out.json"
    out_path.write_bytes(art_path.read_bytes())
    with pytest.raises(ValueError, match="escapes allow_root"):
        mr_1h.load_verified_artifact(out_path, expected_sha256=art_sha, allow_root=brain_dir)

    # 5. Missing / wrong expected_sha256 rejected
    with pytest.raises(ValueError, match="sha256 mismatch"):
        mr_1h.load_verified_artifact(art_path, expected_sha256=None, allow_root=brain_dir)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        mr_1h.load_verified_artifact(art_path, expected_sha256="0" * 64, allow_root=brain_dir)
