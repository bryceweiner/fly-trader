"""Tests for the Robinhood Chain 1h mean-reversion track, multihop quote_class pricing, and configurable stop_loss_frac."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fly_trader import config, markets
from fly_trader.agent import live_mirror, paper_trading, rh_mr_session
from fly_trader.execution.broker_paper import PaperBroker
from fly_trader.market import exit_cost
from fly_trader.rh import mr_1h


def test_pons_multihop_cost_uses_quote_class_directly():
    sz = 0.1 * config.RH_ETH_PER_SOL
    eth_fee = exit_cost.fee_fraction(sz, 1e4, 0.0099, exit_cost.PONS_LABEL, quote_class="eth")
    stock_fee = exit_cost.fee_fraction(sz, 1e4, 0.0099, exit_cost.PONS_LABEL, quote_class="stock")
    mh_label_fee = exit_cost.fee_fraction(sz, 1e4, 0.0099, exit_cost.PONS_MULTIHOP_LABEL)
    assert math.isclose(stock_fee, mh_label_fee, rel_tol=1e-12)
    assert stock_fee > eth_fee + config.RH_HOP_FEE - 1e-12
    # mr_1h rt_est agrees verbatim with exit_cost
    rt_eth = mr_1h.rt_est_eth(10.0 * config.RH_ETH_PER_SOL, 1e-5, 0.0099, "eth")
    rt_stock = mr_1h.rt_est_eth(10.0 * config.RH_ETH_PER_SOL, 1e-5, 0.0099, "stock")
    assert rt_stock > rt_eth


def test_paper_rh_mr_maps_to_rh_market_and_broker():
    assert markets.for_book("paper_rh_mr") is markets.RH
    b = PaperBroker("paper_rh_mr")
    assert b.book == "paper_rh_mr"


def test_at_stop_loss_boundary_and_invalid_inputs():
    p = {"entry_price": 1.0, "stop_loss_frac": 0.05}
    assert paper_trading.at_stop_loss(p, 0.95) is True
    assert paper_trading.at_stop_loss(p, 0.94) is True
    assert paper_trading.at_stop_loss(p, 0.950001) is False
    assert paper_trading.at_stop_loss({"entry_price": 1.0, "stop_loss_frac": 0.0}, 0.5) is False
    assert paper_trading.at_stop_loss({"entry_price": 1.0, "stop_loss_frac": None}, 0.5) is False
    assert paper_trading.at_stop_loss({"entry_price": 1.0, "stop_loss_frac": 1.0}, 0.5) is False
    assert paper_trading.at_stop_loss({"entry_price": 1.0, "stop_loss_frac": float("nan")}, 0.5) is False
    assert paper_trading.at_stop_loss(p, float("nan")) is False
    assert paper_trading.at_stop_loss(p, 0.0) is False

    # EXIT_RULES triggers stop_loss on fresh minutes and skips stale minutes
    ctx_fresh = SimpleNamespace(prices={"M": 0.95}, lag_s=0.0)
    ctx_stale = SimpleNamespace(prices={"M": 0.90}, lag_s=config.ENTRY_MAX_LAG_S + 10.0)
    pos = {"mint": "M", "entry_price": 1.0, "stop_loss_frac": 0.05, "hold_s": 3600.0}
    rule_sl = next(r for r in paper_trading.EXIT_RULES if r.name == "stop_loss")
    assert rule_sl.check(ctx_fresh, pos, 60.0, 3600.0) == ("stop_loss", 0.95)
    assert rule_sl.check(ctx_stale, pos, 60.0, 3600.0) is None


def test_live_mirror_stop_losses_uses_forced_slippage_and_kind(monkeypatch):
    sent = []

    class FakeOrders:
        def pending(self):
            return set()

    class DummyMirror(live_mirror.LiveMirrorBase):
        book = "live_rh"
        mirror_book = "paper_rh_fly"
        market = markets.RH
        SOURCE = "rh_live"
        WALLET = "wallet_eth"
        LOG_NAME = "live rh"
        ORDER = "intent"
        WHAT = "live RH"

        def __init__(self):
            self._orders = FakeOrders()
            super().__init__(horizon_s=3600.0)

        @property
        def orders(self):
            return self._orders

        def _decision(self, conn, m1, run_id, beat_id, p, reason, forced):
            assert forced is True
            assert "stop loss" in reason
            return 77

        def _sell(self, conn, p, did, slip, forced_kind=None):
            sent.append((p["id"], did, slip, forced_kind))
            return True

    m1 = datetime(2026, 12, 1, 12, 5, tzinfo=timezone.utc)
    opens = [
        {"id": 1, "mint": "A", "entry_price": 1.0, "stop_loss_frac": 0.05, "hold_s": 3600.0, "opened_at": m1 - timedelta(minutes=2)},
        {"id": 2, "mint": "B", "entry_price": 1.0, "stop_loss_frac": 0.05, "hold_s": 3600.0, "opened_at": m1 - timedelta(minutes=2)},
        {"id": 3, "mint": "C", "entry_price": 1.0, "stop_loss_frac": None, "hold_s": 3600.0, "opened_at": m1 - timedelta(minutes=2)},
        {"id": 4, "mint": "D", "entry_price": 1.0, "stop_loss_frac": 0.05, "hold_s": 60.0, "opened_at": m1 - timedelta(minutes=5)},
    ]
    monkeypatch.setattr(live_mirror.ledger, "open_positions", lambda conn, book: opens)
    mir = DummyMirror()
    n = mir.stop_losses(None, m1=m1, prices={"A": 0.94, "B": 0.97, "C": 0.50, "D": 0.50}, run_id="r1")
    assert n == 1
    assert sent == [(1, 77, config.SLIPPAGE_FORCED_BPS, "stop_loss")]


def test_streaming_hourly_bar_state_matches_batch_math():
    rng = np.random.default_rng(42)
    base_h = int(datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc).timestamp())
    n_h = 70
    prices = np.exp(np.cumsum(rng.normal(0.0, 0.04, size=n_h))) * 1e-5
    # Force sharp drops on the last few bars so RSI(2) < 10 and BB breach fire
    prices[-3:] = prices[-4] * np.array([0.85, 0.72, 0.55])
    rows = []
    hb = mr_1h.HourlyBarState(fee_hurdle_mult=3.0, size_sol_eq=0.1, min_resq_sol_eq=10.0, min_vol15_sol_eq=5.0)
    stream_evals = []
    rq = 30.0 * config.RH_ETH_PER_SOL
    vol_per_min = 0.5 * config.RH_ETH_PER_SOL
    for i in range(n_h):
        hs = base_h + i * 3600
        for mm in (0, 30):
            px = float(prices[i] * (1.02 if mm == 0 else 1.0))
            ev = hb.update_minute(
                "0xmint", hs + mm * 60,
                open_px=px, high_px=px * 1.01, low_px=px * 0.99, close_px=px,
                vol_eth=vol_per_min, resq_eth=rq, fee_rate=0.0099, quote_class="stock",
            )
            if ev is not None:
                stream_evals.append(ev)
        # Idempotency: re-feeding the same minute emits nothing and changes nothing
        assert hb.update_minute(
            "0xmint", hs + 30 * 60,
            open_px=999.0, high_px=999.0, low_px=999.0, close_px=999.0,
            vol_eth=999.0, resq_eth=rq, fee_rate=0.0099, quote_class="stock",
        ) is None
        rows.append({"mint": "0xmint", "h_s": hs, "open": prices[i] * 1.02, "high": prices[i] * 1.03,
                     "low": prices[i] * 0.99, "close": float(prices[i]), "vol": 2.0 * vol_per_min,
                     "resq": rq, "fee_rate": 0.0099})
    stream_evals.extend(hb.finalize_due(base_h + n_h * 3600))
    assert len(stream_evals) == n_h

    df = pd.DataFrame(rows)
    rsi_batch = mr_1h.rsi_wilder_series(df["close"], 2).to_numpy()
    sma5_batch = df["close"].rolling(5, min_periods=5).mean().to_numpy()
    sma20_batch = df["close"].rolling(20, min_periods=20).mean().to_numpy()
    std20_batch = df["close"].rolling(20, min_periods=20).std(ddof=0).to_numpy()
    sma50_batch = df["close"].rolling(50, min_periods=50).mean().to_numpy()
    for i, ev in enumerate(stream_evals):
        if np.isnan(rsi_batch[i]):
            assert math.isnan(ev.rsi2)
        else:
            assert math.isclose(ev.rsi2, rsi_batch[i], rel_tol=1e-12, abs_tol=1e-12)
        for a, b in ((ev.sma5, sma5_batch[i]), (ev.sma20, sma20_batch[i]), (ev.std20, std20_batch[i]), (ev.sma50, sma50_batch[i])):
            if np.isnan(b):
                assert math.isnan(a)
            else:
                assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)

    # Zero lookahead check: final bar triggers batch rsi2_no_trend / bollinger_20_2 matching streaming
    sigs, defaulted = mr_1h.generate_signals(df, {"0xmint": "stock"}, fee_hurdle_mult=3.0, size_sol_eq=0.1)
    assert defaulted == 0
    stream_pairs = {(s, ev.sig_end) for ev in stream_evals[:-1] for s in ev.entries}
    batch_pairs = {(s["strat"], s["sig_end"]) for s in sigs}
    assert stream_pairs == batch_pairs


def test_simulate_trades_1m_stop_loss_and_concurrency_cap():
    t0 = 1_760_000_000
    # Mint A enters at t0+60 (px=1.0), drops to 0.94 at t0+120 (triggers 5% SL), recovers to 1.20 at t0+3660
    ts_a = np.array([t0 + 60, t0 + 120, t0 + 3660], dtype=np.int64)
    c_a = np.array([1.0, 0.94, 1.20], dtype=np.float64)
    rq = np.full(3, 100.0 * config.RH_ETH_PER_SOL, dtype=np.float64)
    fr = np.full(3, 0.0099, dtype=np.float64)
    by_mint = {"A": (ts_a, c_a, rq, fr), "B": (ts_a, c_a, rq, fr)}
    sigs = [
        {"strat": "rsi2_no_trend", "mint": "A", "qcls": "eth", "day": "2026-10-10", "month": "2026-10", "sig_end": t0, "ex_end": t0 + 3600, "why": "sig", "dist": 0.1, "rt_est": 0.02},
        {"strat": "rsi2_no_trend", "mint": "B", "qcls": "eth", "day": "2026-10-10", "month": "2026-10", "sig_end": t0, "ex_end": t0 + 3600, "why": "sig", "dist": 0.1, "rt_est": 0.02},
    ]
    no_sl = mr_1h.simulate_trades_1m(by_mint, sigs, stop_loss_frac=0.0, size_sol_eq=0.1)
    sl_5 = mr_1h.simulate_trades_1m(by_mint, sigs, stop_loss_frac=0.05, size_sol_eq=0.1)
    cap_1 = mr_1h.simulate_trades_1m(by_mint, sigs, stop_loss_frac=0.0, size_sol_eq=0.1, max_positions=1)
    assert len(no_sl) == 2 and all(t["exit_kind"] == "sig" and t["ret"] > 0.1 for t in no_sl)
    assert len(sl_5) == 2 and all(t["exit_kind"] == "stop_loss" and t["ret"] < -0.05 for t in sl_5)
    assert len(cap_1) == 1


def test_check_rh_mr_gate_market_native_and_artifact_tamper_rejected(tmp_path):
    assert not hasattr(mr_1h, "check_rh_mr_gate")
    good_dev = {"n": 300, "days": 40, "clip_bp": 300.0, "pf": 1.45, "p": 0.0005}
    good_hld = {"n": 150, "days": 30, "clip_bp": 180.0, "pf": 1.25, "p": 0.01}
    ok, msg = mr_1h.check_per_strategy_gate(good_dev, good_hld, n_dev_trials=9, n_holdout_strats=3)
    assert ok is True and "passed" in msg

    # Bonferroni failure on dev
    weak_dev = {**good_dev, "p": 0.02}
    ok2, msg2 = mr_1h.check_per_strategy_gate(weak_dev, good_hld, n_dev_trials=9, n_holdout_strats=3)
    assert ok2 is False and "Bonferroni" in msg2

    # Holdout failure
    weak_hld = {**good_hld, "clip_bp": -50.0, "pf": 0.9, "p": 0.8}
    ok3, _ = mr_1h.check_per_strategy_gate(good_dev, weak_hld, n_dev_trials=9, n_holdout_strats=3)
    assert ok3 is False

    # Artifact save + SHA-256 tamper rejection
    payload = {"kind": mr_1h.SNAPSHOT_KIND, "data_version": mr_1h.data_version(), "selected": {"strategy": "rsi2_no_trend", "stop_loss_frac": 0.0}}
    p, sha = mr_1h.save_artifact(payload, out_dir=tmp_path, stamp="test")
    loaded = mr_1h.load_verified_artifact(p, expected_sha256=sha, allow_root=tmp_path)
    assert loaded["selected"]["strategy"] == "rsi2_no_trend"
    p.write_text(json.dumps({**payload, "tampered": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        mr_1h.load_verified_artifact(p, expected_sha256=sha, allow_root=tmp_path)
    with pytest.raises(ValueError, match="escapes allow_root"):
        mr_1h.load_verified_artifact(p, expected_sha256=sha, allow_root=tmp_path / "other")


def test_rh_mr_book_end_to_end_stop_loss_override(monkeypatch):
    monkeypatch.setattr(config, "RH_MR_STOP_LOSS_FRAC", 0.05)
    art = {"kind": mr_1h.SNAPSHOT_KIND, "selected": {"strategy": "rsi2_no_trend", "stop_loss_frac": 0.0}}
    snap = {"id": 999, "path": "/tmp/fake.json", "sha256": "0" * 64}
    book = rh_mr_session.RhMrBook(snapshot=snap, artifact=art)
    assert book.LIVE is False
    assert book.stop_loss_frac == 0.05
    assert book.hold_s == 16 * 3600.0


def test_rh_mr_book_db_entry_stop_loss_and_target_exit(db_conn, monkeypatch):
    from fly_trader.db.connection import transaction
    from fly_trader.execution import ledger

    mint = "0xmrtest0000000000000000000000000000000001"
    book_name = rh_mr_session.BOOK

    def _wipe():
        with transaction() as conn:
            for tbl in ("positions", "wealth_marks", "fills"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book_name,))
            conn.execute("DELETE FROM decisions WHERE detail->>'book' = %s", (book_name,))
            conn.execute("DELETE FROM beats WHERE notes->>'book' = %s", (book_name,))
            conn.execute("DELETE FROM rh_minutes WHERE mint = %s", (mint,))
            conn.execute("DELETE FROM ui_settings WHERE key = %s", (mr_1h.ENABLED_KEY,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'rh_mr_toggle'")
            conn.execute("UPDATE circuit_state SET kill_switch = false, entries_paused = false WHERE id IN (3, 6)")

    _wipe()
    try:
        # Default must be OFF (live toggle); paper_rh_mr still runs continuously in shadow/paper mode
        assert config.RH_MR_ENABLED is False
        with transaction() as conn:
            assert mr_1h.enabled_state(conn) == (False, "default")
            assert mr_1h.is_enabled(conn) is False

        monkeypatch.setattr(config, "RH_MR_STOP_LOSS_FRAC", 0.05)
        monkeypatch.setattr(config, "RH_SPOT_CAPITAL_ETH", 5.0)
        monkeypatch.setattr(config, "TAKE_PROFIT_X", 0.0)
        art = {"kind": mr_1h.SNAPSHOT_KIND, "selected": {"strategy": "rsi2_no_trend", "stop_loss_frac": 0.0}}
        snap = {"id": 999, "path": "/tmp/fake.json", "sha256": "0" * 64}
        book = rh_mr_session.RhMrBook(snapshot=snap, artifact=art)
        book._attached = True

        sig_end = int(datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc).timestamp())
        book.pending_entries[mint] = {
            "sig_end": sig_end,
            "expire_s": sig_end + 3660,
            "dist": 0.12,
            "rt_est": 0.03,
            "quote_class": "stock",
        }
        rq = 100.0 * config.RH_ETH_PER_SOL

        def _ctx(conn, m1_s, px):
            m1_dt = datetime.fromtimestamp(m1_s, timezone.utc)
            return SimpleNamespace(
                conn=conn, m1=m1_dt, m1_epoch=float(m1_s), t_start=float(m1_s - 60),
                agg={mint: {"open": px, "high": px, "low": px, "close": px, "buy": 0.01, "sell": 0.0,
                            "resq": rq, "pool": "0xpool", "program_label": "Pons v4", "fee_rate": 0.0099}},
                prices={mint: px}, resqs={mint: rq}, fees={mint: 0.0099},
                last_resq=lambda m: rq, mcap=lambda m, p: p * 1e9, fee=lambda m: 0.0099,
                quote_class=lambda m: "stock", cost_label=lambda m, lbl: exit_cost.cost_label(lbl, "stock"),
                high=lambda m: None, lag_s=0.0, trade=True,
            )

        with transaction() as conn:
            # At 12:01:00 (t_start == sig_end == 12:00:00), must wait 1 minute for sig_end + 60
            r0 = book.on_minute(_ctx(conn, sig_end + 60, 1e-5))
            assert r0["entered"] == 0
            # While live toggle is OFF (training wheels / paper-only), paper_rh_mr enters at sig_end + 120
            r1 = book.on_minute(_ctx(conn, sig_end + 120, 1e-5))
            assert r1["entered"] == 1
            assert ledger.open_positions(conn, "live_rh_spot") == []
            opens = ledger.open_positions(conn, book_name)
            assert len(opens) == 1
            assert math.isclose(float(opens[0]["stop_loss_frac"]), 0.05, rel_tol=1e-12)
            # Turning live toggle ON then OFF while a position is open must still let protective exits fire
            mr_1h.set_enabled(conn, True, source="test")
            assert mr_1h.enabled_state(conn) == (True, "ui")
            mr_1h.set_enabled(conn, False, source="test")
            # At 12:03:00, drop 6% -> triggers stop_loss exit
            r2 = book.on_minute(_ctx(conn, sig_end + 180, 0.94e-5))
            assert r2["exited"] == 1 and r2["open"] == 0
            closed = conn.execute("SELECT forced_exit_kind, realized_sol FROM positions WHERE book = %s", (book_name,)).fetchone()
            assert closed["forced_exit_kind"] == "stop_loss"
            assert float(closed["realized_sol"]) < 0.0

            # Second trade verifying mr_target exit (no SL breach)
            mr_1h.set_enabled(conn, True, source="test")
            sig2 = sig_end + 3600
            book.pending_entries[mint] = {
                "sig_end": sig2, "expire_s": sig2 + 3660, "dist": 0.12, "rt_est": 0.03, "quote_class": "eth",
            }
            r3 = book.on_minute(_ctx(conn, sig2 + 120, 1e-5))
            assert r3["entered"] == 1
            book.pending_exits[mint] = sig2 + 3600
            # Before target hour + 60s -> stays open
            r4 = book.on_minute(_ctx(conn, sig2 + 3660, 1.05e-5))
            assert r4["exited"] == 0 and r4["open"] == 1
            # At target hour + 60s bar close -> closes with forced_exit_kind='mr_target'
            r5 = book.on_minute(_ctx(conn, sig2 + 3720, 1.05e-5))
            assert r5["exited"] == 1 and r5["open"] == 0
            ex_kinds = [r["forced_exit_kind"] for r in conn.execute(
                "SELECT forced_exit_kind FROM positions WHERE book = %s ORDER BY id", (book_name,)
            ).fetchall()]
            assert ex_kinds == ["stop_loss", "mr_target"]
    finally:
        _wipe()


def test_safety_rh_mr_toggle_and_remote_restriction(db_conn, monkeypatch):
    from fly_trader.db.connection import transaction
    from fly_trader.ui import runtime
    from fly_trader.ui.api import safety
    from fly_trader.ui.hub import ActionError
    from fly_trader.ui.security import REMOTE_ALLOWED_ACTIONS

    assert "safety.rh_mr" not in REMOTE_ALLOWED_ACTIONS
    monkeypatch.setattr(runtime, "sup", lambda: object())
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)

    def _wipe():
        with transaction() as conn:
            conn.execute("DELETE FROM ui_settings WHERE key = %s", (mr_1h.ENABLED_KEY,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'rh_mr_toggle'")

    _wipe()
    try:
        # While no deployable model exists, training wheels lock the toggle ON button with HTTP 409
        monkeypatch.setattr(mr_1h, "latest_current", lambda conn, require_deployable=False: None)
        panel0 = safety.rails_panel({})
        assert "rh_mr" not in next(c for c in panel0["circuits"] if c["id"] == 3)
        rh0 = next(c for c in panel0["circuits"] if c["id"] == 6)
        assert rh0["rh_mr"]["enabled"] is False
        assert rh0["rh_mr"]["source"] == "default"
        assert rh0["rh_mr"]["deployable"] is False
        assert rh0["rh_mr"]["training_wheels"] is True
        # Non-bool rejected
        with pytest.raises(ActionError):
            safety.rh_mr_toggle({"enabled": "yes"})
        # Enabling while training wheels are on is refused with HTTP 409
        with pytest.raises(ActionError) as exc_tw:
            safety.rh_mr_toggle({"enabled": True})
        assert exc_tw.value.status == 409 and "Training wheels" in str(exc_tw.value)

        # Once a deployable snapshot exists, Circuit 6 unlocks and allows Enable / Disable (still OFF by default)
        dep_row = {"id": 42, "note": {"strategy": "rsi2_no_trend", "stop_loss_frac": 0.0, "reason": "passed"}}
        monkeypatch.setattr(mr_1h, "latest_current", lambda conn, require_deployable=False: dep_row)
        panel_u = safety.rails_panel({})
        rh_u = next(c for c in panel_u["circuits"] if c["id"] == 6)
        assert rh_u["rh_mr"]["deployable"] is True and rh_u["rh_mr"]["training_wheels"] is False
        res_on = safety.rh_mr_toggle({"enabled": True})
        assert res_on["enabled"] is True and res_on["deployable"] is True
        rh1 = next(c for c in safety.rails_panel({})["circuits"] if c["id"] == 6)
        assert rh1["rh_mr"]["enabled"] is True and rh1["rh_mr"]["source"] == "ui"
        # Duplicate rejected
        with pytest.raises(ActionError):
            safety.rh_mr_toggle({"enabled": True})
        # Disable -> persists
        res_off = safety.rh_mr_toggle({"enabled": False})
        assert res_off["enabled"] is False
        rh2 = next(c for c in safety.rails_panel({})["circuits"] if c["id"] == 6)
        assert rh2["rh_mr"]["enabled"] is False and rh2["rh_mr"]["source"] == "ui"
    finally:
        _wipe()


def test_rh_mr_cli_help_and_paper_trading_stop_loss_field(db_conn):
    from fly_trader.__main__ import build_parser
    parser = build_parser()
    args = parser.parse_args(["rh-train-mr", "--holdout-days", "30", "--max-positions", "5"])
    assert args.holdout_days == 30 and args.max_positions == 5 and args.allow_sl_5 is False
    # Rows.of propagates stop_loss_frac cleanly
    r = paper_trading.Rows.of({"hold_s": np.array([3600.0]), "strategy": np.array(["s"]), "tables": [[]], "stop_loss_frac": np.array([0.05])})
    assert float(r.stop_losses[0]) == 0.05
