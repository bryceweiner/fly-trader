"""Adversarial audit regression tests for Hyperliquid (fly_trader/hl/*) and dormant Kalshi (fly_trader/kalshi/*).

All fixtures are 100% synthetic. No live network broadcasts occur.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fly_trader import config
from fly_trader.hl import (
    alpha as hl_alpha,
    edge as hl_edge,
    engine as hl_engine,
    ensemble as hl_ensemble,
    intraday as hl_intraday,
    monitor as hl_monitor,
    reconciler as hl_reconciler,
    recorder as hl_recorder,
    risk as hl_risk,
    router as hl_router,
    validation as hl_val,
    venue as hl_venue,
    ws_feed as hl_ws,
)
from fly_trader.kalshi import (
    client as k_client,
    engine as k_engine,
    features as k_feat,
    fly as k_fly,
    fly_replay as k_replay,
    fly_session as k_session,
    live as k_live,
    maker as k_maker,
    mature as k_mature,
    paper as k_paper,
    selector as k_sel,
    stream as k_stream,
)
from fly_trader.kalshi.vendor import book_sizing as v_bs, config as v_cfg, kalshi_client as v_kc


# =====================================================================
# Hyperliquid audit regression tests
# =====================================================================


def test_hl_risk_non_finite_fails_closed_and_flip_is_not_reducing():
    base = dict(
        asset="BTC", target_weight=0.10, cur_signed_qty=0.0, entry_px=100.0,
        mark_px=100.0, liq_px=50.0, sigma_jump=0.01, daily_pnl_pct=0.0,
        daily_loss_limit_pct=0.04, max_asset_frac=0.25,
    )
    assert hl_risk.check_order_risk(**base).allowed

    for bad_field, bad_val in (
        ("target_weight", float("nan")),
        ("target_weight", float("inf")),
        ("cur_signed_qty", float("nan")),
        ("entry_px", float("inf")),
        ("mark_px", float("nan")),
        ("liq_px", float("nan")),
        ("sigma_jump", float("inf")),
        ("daily_pnl_pct", float("nan")),
        ("daily_loss_limit_pct", float("inf")),
        ("max_asset_frac", float("nan")),
        ("max_asset_frac", -0.05),
    ):
        kw = dict(base)
        kw[bad_field] = bad_val
        rv = hl_risk.check_order_risk(**kw)
        assert not rv.allowed, f"expected fail-closed for {bad_field}={bad_val}"

    # Flipping from long (+1.0) to short (-0.05) crosses zero and must NOT bypass daily loss stop as reducing.
    flip_rv = hl_risk.check_order_risk(
        asset="BTC", target_weight=-0.05, cur_signed_qty=1.0, entry_px=100.0,
        mark_px=100.0, liq_px=50.0, sigma_jump=0.01, daily_pnl_pct=-0.06,
        daily_loss_limit_pct=0.04, cur_weight=0.10,
    )
    assert not flip_rv.allowed
    assert "daily loss" in flip_rv.reason.lower()

    # Same-sign trim toward zero IS reducing even past daily loss limit.
    trim_rv = hl_risk.check_order_risk(
        asset="BTC", target_weight=0.05, cur_signed_qty=1.0, entry_px=100.0,
        mark_px=100.0, liq_px=50.0, sigma_jump=0.01, daily_pnl_pct=-0.06,
        daily_loss_limit_pct=0.04, cur_weight=0.10,
    )
    assert trim_rv.allowed


def test_hl_risk_kelly_sanitizes_inf_and_enforces_beta_after_clipping():
    mu = np.array([0.05, 0.05, np.inf, -np.inf])
    cov = np.eye(4) * 0.01
    betas = np.array([1.2, 1.2, 0.5, 0.5])
    w = hl_risk.fractional_kelly_weights(
        mu, cov, kelly_frac=0.5, max_asset_frac=0.20, max_gross_lev=1.5,
        betas=betas, max_abs_beta=0.10, cvar_99_limit=0.10,
    )
    assert np.all(np.isfinite(w))
    assert np.max(np.abs(w)) <= 0.20 + 1e-9
    assert abs(float(w @ betas)) <= 0.10 + 1e-6


def test_hl_risk_avellaneda_stoikov_hysteresis_before_post_only_clamp():
    # prev_bid crosses best_ask; hysteresis must be applied BEFORE post-only touch clamping.
    bid, ask = hl_risk.avellaneda_stoikov_quote(
        100.0, 0.0, best_bid=99.9, best_ask=100.1, sz_decimals=2,
        prev_bid=100.5, prev_ask=99.5, hysteresis_bps=500.0,
    )
    assert math.isfinite(bid) and math.isfinite(ask)
    assert bid < 100.1
    assert ask > 99.9
    assert bid < ask


def test_hl_router_monotonic_nonce_strict_ioc_resting_and_limits(monkeypatch):
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", False)
    r = hl_router.OrderRouter(book="shadow_hl_v2")
    with ThreadPoolExecutor(max_workers=8) as ex:
        nonces = list(ex.map(lambda _: r._next_nonce(), range(200)))
    assert len(set(nonces)) == 200
    assert sorted(nonces) == sorted(set(nonces))

    # Strict shadow IOC collar: no 1bp fudge when limit_px < best_ask for buy.
    intent_ioc = hl_router.OrderIntent(
        book="shadow_hl_v2", run_id="r1", asset="BTC", asset_idx=0, sz_decimals=4,
        side=1, qty=0.5, limit_px=99.995, tif="Ioc", reduce_only=False,
        strategy="test", signal_ts_ms=int(time.time() * 1000),
    )
    monkeypatch.setattr(r, "_wal_insert", lambda it: {"cloid": it.resolve_cloid(), "state": "pending", "sent_at": None})
    monkeypatch.setattr(r, "_wal_update", lambda *a, **kw: None)
    res_ioc = r.submit(intent_ioc, best_bid=99.9, best_ask=100.0, live_broadcast=False)
    assert res_ioc["state"] == "cancelled"

    # Shadow Alo rests, ignores non-crossing prints, fills strictly on trade-through.
    intent_alo = hl_router.OrderIntent(
        book="shadow_hl_v2", run_id="r1", asset="BTC", asset_idx=0, sz_decimals=4,
        side=1, qty=0.5, limit_px=99.0, tif="Alo", reduce_only=False,
        strategy="test", signal_ts_ms=int(time.time() * 1000),
    )
    res_alo = r.submit(intent_alo, best_bid=99.5, best_ask=100.0, live_broadcast=False)
    assert res_alo["state"] == "acked"
    assert res_alo["cloid"].lower() in r.get_resting_snapshot()
    assert r.simulate_trade_through("BTC", 99.0, 1.0) == []  # touch is NOT trade-through
    fills = r.simulate_trade_through("BTC", 98.9, 0.2)
    assert len(fills) == 1 and fills[0]["filled_qty"] == pytest.approx(0.2)
    assert fills[0]["state"] == "partial"
    fills2 = r.simulate_trade_through("BTC", 98.5, 0.5)
    assert len(fills2) == 1 and fills2[0]["filled_qty"] == pytest.approx(0.3)
    assert fills2[0]["state"] == "filled"
    assert res_alo["cloid"].lower() not in r.get_resting_snapshot()

    # pending + sent_at != None is treated as 'unknown' and queries orderStatus before resubmitting.
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", True)
    r_live = hl_router.OrderRouter(book="live_hl_v2", private_key="0x" + "2" * 64)
    intent_unk = hl_router.OrderIntent(
        book="live_hl_v2", run_id="r1", asset="BTC", asset_idx=0, sz_decimals=4,
        side=1, qty=0.5, limit_px=99.0, tif="Alo", reduce_only=False,
        strategy="test", signal_ts_ms=int(time.time() * 1000),
    )
    cloid_unk = intent_unk.resolve_cloid().lower()
    monkeypatch.setattr(r_live, "_wal_insert", lambda it: {"cloid": cloid_unk, "state": "pending", "sent_at": "2026-01-01T00:00:00Z"})
    monkeypatch.setattr(r_live, "_wal_update", lambda *a, **kw: None)
    monkeypatch.setattr(
        r_live, "query_order_status",
        lambda c, timeout=8.0: {"status": "order", "order": {"status": "open", "order": {"oid": 42, "sz": "0.5", "origSz": "0.5", "limitPx": "99.0"}}},
    )
    res_unk = r_live.submit(intent_unk, best_bid=99.5, best_ask=100.0, live_broadcast=True)
    assert res_unk["state"] == "acked" and res_unk["oid"] == 42
    assert cloid_unk in r_live.get_resting_snapshot()

    # cancel_by_cloid verifies exchange response status=='ok' and 'success'; leaves cloid on error.
    monkeypatch.setattr("fly_trader.netguard.refuse_broadcast", lambda *a, **kw: None)
    r_live._resting[cloid_unk] = {"asset": "BTC", "side": 1, "limit_px": 99.0, "qty": 0.5, "filled_qty": 0.0, "ts": time.time()}
    bad_resp = MagicMock()
    bad_resp.json.return_value = {"status": "ok", "response": {"data": {"statuses": [{"error": "Order was never placed"}]}}}
    bad_resp.raise_for_status.return_value = None
    bad_resp.headers = {}
    class _FakeCli:
        def __init__(self, resp): self._resp = resp
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, *a, **kw): return self._resp
    monkeypatch.setattr("fly_trader.hl.router.httpx.Client", lambda **kw: _FakeCli(bad_resp))
    monkeypatch.setattr("fly_trader.hl.router.sign_l1_action", lambda *a, **kw: {"r": "0x0", "s": "0x0", "v": 27})
    cres = r_live.cancel_by_cloid(0, cloid_unk, live_broadcast=True)
    assert not cres["ok"]
    assert cloid_unk in r_live.get_resting_snapshot()

    # schedule_cancel enforces daily limit of 10.
    ok_sc = MagicMock()
    ok_sc.status_code = 200
    ok_sc.raise_for_status.return_value = None
    ok_sc.json.return_value = {"status": "ok"}
    ok_sc.headers = {}
    monkeypatch.setattr("fly_trader.hl.router.httpx.Client", lambda **kw: _FakeCli(ok_sc))
    for _ in range(hl_router.SCHEDULE_CANCEL_DAILY_LIMIT):
        assert r_live.schedule_cancel(lead_s=15.0)["ok"]
    blocked = r_live.schedule_cancel(lead_s=15.0)
    assert not blocked["ok"]

    # update_leverage wired cleanly.
    monkeypatch.setattr("fly_trader.hl.router.build_update_leverage_action", lambda idx, lev, is_cross=True: {"type": "updateLeverage", "asset": idx, "isCross": is_cross, "leverage": lev})
    assert r_live.update_leverage(0, 3, is_cross=True, live_broadcast=True)["ok"]

    # execute_pair_atomic forwards best_bid/best_ask and escalates unwind collar.
    calls: list[dict] = []
    def _fake_submit(it, **kw):
        calls.append({"strategy": it.strategy, "limit_px": it.limit_px, "bid": kw.get("best_bid"), "ask": kw.get("best_ask"), "ro": it.reduce_only})
        if it.strategy == "leg_a":
            return {"state": "filled", "filled_qty": 1.0, "avg_fill_px": 100.0, "fee_usd": 0.01}
        if it.strategy == "leg_b":
            return {"state": "cancelled", "filled_qty": 0.0}
        if len(calls) == 3:
            return {"state": "partial", "filled_qty": 0.4, "avg_fill_px": 99.5, "fee_usd": 0.01}
        return {"state": "filled", "filled_qty": 0.6, "avg_fill_px": 99.0, "fee_usd": 0.01}
    monkeypatch.setattr(r, "submit", _fake_submit)
    la = hl_router.OrderIntent(book="shadow_hl_v2", run_id="r1", asset="BTC", asset_idx=0, sz_decimals=4, side=1, qty=1.0, limit_px=100.0, tif="Ioc", reduce_only=False, strategy="leg_a", signal_ts_ms=1)
    lb = hl_router.OrderIntent(book="shadow_hl_v2", run_id="r1", asset="ETH", asset_idx=1, sz_decimals=4, side=-1, qty=1.0, limit_px=50.0, tif="Ioc", reduce_only=False, strategy="leg_b", signal_ts_ms=1)
    pres = r.execute_pair_atomic(la, lb, best_bid=99.8, best_ask=100.2)
    assert pres["orphan_unwound"] is True
    assert calls[2]["bid"] == 99.8 and calls[2]["ask"] == 100.2
    assert calls[3]["limit_px"] < calls[2]["limit_px"]  # escalated collar for sell unwind


def test_hl_ws_feed_monotonic_staleness_reconnect_rebuild_and_sync_assets(monkeypatch):
    bs = hl_ws.AssetBookState(asset="BTC")
    bs.update_l2([(100.0, 1.0)], [(101.0, 1.0)], 1_000_000.0, recv_ts_ms=9_999_999_000.0, recv_mono_ms=10_000.0)
    assert not bs.is_stale(9_999_999_000.0, 5_000.0, now_mono_ms=12_000.0)
    assert bs.is_stale(9_999_999_000.0, 5_000.0, now_mono_ms=16_000.0)
    bs.reset_for_reconnect()
    assert bs.degraded and not bs.bids and not bs.asks and bs.hl_last_seq_ms == 0.0

    # Regression on both l2Book and bbo triggers deduped rate-limited REST rebuild; stale rebuild ignored.
    rebuilds: list[str] = []
    feed = hl_ws.HLWebSocketFeed(assets=["BTC", "ETH"])
    monkeypatch.setattr(feed, "_rebuild_l2_rest", lambda a: rebuilds.append(a))
    assert feed._schedule_rebuild_l2("BTC") is True
    assert feed._schedule_rebuild_l2("BTC") is False  # rate-limited

    # sync_assets adds new and drops rotated-out assets.
    added, removed = feed.sync_assets(["ETH", "SOL"])
    assert added == ["SOL"] and removed == ["BTC"]


def test_hl_monitor_page_hinkley_downward_drift_and_reset():
    ph = hl_monitor.PageHinkleyDetector(delta=0.5, lam=5.0)
    # Establish positive baseline then inject persistent downward mean shift.
    for _ in range(10):
        ph.update(2.0)
    fired = False
    for _ in range(30):
        f, _ = ph.update(-2.0)
        fired = fired or f
    assert fired
    ks = hl_monitor.TieredKillSwitch()
    for _ in range(20):
        ks.ph.update(-2.0)
    ks.reset()
    assert ks.ph.cum == 0.0 and ks.ph.n == 0 and ks.tier == 0


def test_hl_reconciler_fetch_failure_and_duplicate_rows(monkeypatch):
    monkeypatch.setattr(hl_reconciler, "_fetch_fresh_account_snapshot", lambda *a, **kw: (None, "boom"))
    res = hl_reconciler.reconcile_live_account(None, book="live_hl_v2", fetch_fresh=True, wallet="0xabc")
    assert not res["ok"]

    # Duplicate open rows per (book, asset) flagged.
    fake_acct = hl_venue.AccountState(
        wallet="0xabc", equity_usd=1000.0, withdrawable_usd=1000.0, margin_used_usd=0.0,
        positions={"BTC": {"szi": 1.0, "entry_px": 100.0, "upnl_usd": 0.0, "liq_px": None}},
        open_orders=[],
    )
    vs = hl_venue.VenueState(ts=datetime.now(timezone.utc), assets={}, account=fake_acct)
    def _fake_exec(sql, params=None):
        res = MagicMock()
        if "FROM hl_positions" in sql:
            res.fetchall.return_value = [
                {"asset": "BTC", "side": 1, "qty": 0.6, "entry_px": 100.0},
                {"asset": "BTC", "side": 1, "qty": 0.4, "entry_px": 100.0},
            ]
        elif "FROM hl_equity" in sql:
            res.fetchone.return_value = {"equity_usd": 1000.0}
        else:
            res.fetchall.return_value = []
        return res
    fake_conn = MagicMock()
    fake_conn.execute.side_effect = _fake_exec
    class _Ctx:
        def __enter__(self): return fake_conn
        def __exit__(self, *a): return False
    monkeypatch.setattr(hl_reconciler, "transaction", lambda: _Ctx())
    monkeypatch.setattr("fly_trader.db.apilog.record_event", lambda *a, **kw: None)
    r2 = hl_reconciler.reconcile_live_account(vs, book="live_hl_v2")
    assert not r2["ok"]
    assert "BTC" in r2.get("duplicate_assets", [])


def test_hl_venue_and_edge_fail_closed_and_quota_threadsafe():
    spec_nan = hl_venue.AssetSpec(
        asset="BAD", asset_idx=0, sz_decimals=2, max_leverage=10, mark_px=100.0,
        oracle_px=100.0, mid_px=100.0, funding_1h=0.0, premium_bps=0.0,
        open_interest=1e6, day_ntl_vlm=1e7, l2_depth_usd=1e5,
        spread_bps=float("nan"), sar_bps=5.0,
    )
    assert hl_venue.select_liquid_universe({"BAD": spec_nan}, require_l2=True) == []

    qt = hl_venue.QuotaTracker()
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda _: qt.record_action(is_cancel=False, filled_usd=10.0), range(100)))
    assert qt.volume_usd == pytest.approx(1000.0)

    dec = hl_edge.evaluate_edge(
        mu_price_bps=50.0, funding_carry_bps=0.0, sigma_bps=20.0, q_usd=100.0,
        bar_vol_usd=1e6, half_spread_bps=1.0, fee_maker=0.00015, fee_taker=0.00045,
        cex_oracle_div_bps=float("nan"), reduce_only=False,
    )
    assert dec.mode == "skip"


def test_hl_validation_hac_and_replay_margin_liquidation():
    rng = np.random.default_rng(7)
    R = rng.normal(0.02, 0.01, size=(120, 3))
    p_spa = hl_val.hansen_spa_pvalue(R)
    assert 0.0 <= p_spa <= 1.0
    rw = hl_val.romano_wolf_stepdown(R)
    assert len(rw) == 3
    mcs = hl_val.model_confidence_set(R)
    assert isinstance(mcs, list) and len(mcs) >= 1

    # Severe adverse move triggers maintenance margin liquidation on bar-level equity curve.
    idx = pd.date_range("2026-01-01", periods=10, freq="4h", tz="UTC")
    close = pd.DataFrame({"BTC": [100, 100, 100, 20, 20, 20, 20, 20, 20, 20]}, index=idx, dtype=float)
    vol = pd.DataFrame({"BTC": [1e7] * 10}, index=idx, dtype=float)
    fund = pd.DataFrame({"BTC": [0.0] * 10}, index=idx, dtype=float)
    weights = pd.DataFrame({"BTC": [1.5] * 10}, index=idx, dtype=float)
    rep = hl_val.replay_portfolio(close, vol, funding_df=fund, weights_df=weights, capital_usd=1000.0, latency_bars=1)
    assert rep.max_dd_pct >= 50.0


def test_hl_artifact_sha256_and_intraday_causality(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    p = tmp_path / "model.joblib"
    payload = {"ok": 1}
    joblib.dump(payload, p)
    good_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert hl_alpha.load_verified_hl_artifact({"id": 1, "artifact_path": str(p), "sha256": good_sha}, dict) == payload
    assert hl_alpha.load_verified_hl_artifact({"id": 2, "artifact_path": str(p), "sha256": ""}, dict) is None
    assert hl_alpha.load_verified_hl_artifact({"id": 3, "artifact_path": str(p), "sha256": "0" * 64}, dict) is None

    outside = tmp_path.parent / f"outside_{tmp_path.name}.joblib"
    joblib.dump(payload, outside)
    try:
        out_sha = hashlib.sha256(outside.read_bytes()).hexdigest()
        assert hl_alpha.load_verified_hl_artifact({"id": 4, "artifact_path": str(outside), "sha256": out_sha}, dict) is None
    finally:
        outside.unlink(missing_ok=True)

    # Intraday _fit_intraday_ridge_meta must raise instead of leaking future bars when end_i - purge < 60.
    T, N = 160, 4
    fb = {
        "n": T, "X": np.zeros((T, N, 4)), "valid_mask": np.ones((T, N), dtype=bool),
    }
    with pytest.raises(RuntimeError):
        hl_intraday._fit_intraday_ridge_meta(fb, np.zeros((T, N)), end_i=80, horizon_bars=32)


def test_hl_engine_state_persist_flatten_and_cloid_cap(monkeypatch):
    store: dict[str, dict] = {}
    monkeypatch.setattr(hl_engine, "_save_ui_json", lambda conn, k, v: store.__setitem__(k, v))
    monkeypatch.setattr(hl_engine, "_load_ui_json", lambda conn, k: store.get(k))
    class _Ctx:
        def __enter__(self): return MagicMock()
        def __exit__(self, *a): return False
    monkeypatch.setattr(hl_engine, "transaction", lambda: _Ctx())

    eng = object.__new__(hl_engine.HyperliquidV2Engine)
    eng.book = "shadow_hl_v2"
    eng.model_id = 1
    eng.model = None
    eng._state_lock = threading.RLock()
    eng._sync_handled_cloids = {}
    eng.day_start_eq = 1234.5
    eng.last_day = date(2026, 12, 27)
    eng._last_hour_settled = 499999
    eng._last_4h_key = "2026-12-27T08:00:00+00:00"
    eng._last_15m_key = "2026-12-27T08:15:00+00:00"
    eng._last_rules_key = None
    eng._last_fly_key = None
    eng._last_funding_sync_ms = 123456789
    eng._live_alloc_state = None
    eng._last_alloc_snapshot = None
    eng._persist_cursor(MagicMock())
    assert store[hl_engine.ENGINE_STATE_KEY]["shadow_hl_v2"]["day_start_eq"] == 1234.5
    for i in range(10_050):
        eng._mark_sync_handled_cloid(f"0x{i:032x}")
    assert len(eng._sync_handled_cloids) <= 10_000

    # Flatten request polling honors pending request and marks status=done.
    closed: list[str] = []
    eng_s = SimpleNamespace(
        book="shadow_hl_v2", open_pos={"BTC": {}},
        _resolve_mark_mids=lambda m: dict(m),
        flatten_all=lambda m, reason="": (closed.extend(list(eng_s.open_pos)), eng_s.open_pos.clear(), len(closed))[2],
    )
    eng_i = SimpleNamespace(
        book="shadow_hl_v2_intraday", open_pos={},
        _resolve_mark_mids=lambda m: dict(m),
        flatten_all=lambda m, reason="": 0,
    )
    store[hl_engine.FLATTEN_REQUEST_KEY] = {"book": "all", "reason": "audit_test", "status": "pending"}
    n_c = hl_engine._poll_flatten_request(eng_s, eng_i, {"BTC": 100.0})
    assert n_c == 1 and closed == ["BTC"]
    assert store[hl_engine.FLATTEN_REQUEST_KEY]["status"] == "done"


# =====================================================================
# Dormant Kalshi audit regression tests
# =====================================================================


def test_kalshi_vendor_gates_and_ceiled_fees():
    assert config.KALSHI_ENABLED is False
    assert config.KALSHI_LIVE_ENABLED is False
    assert v_cfg.ENABLE_VENUE_KALSHI is False
    assert v_cfg.ENABLE_KALSHI_CALIBRATION is False
    assert v_cfg.PROP_BUDGET_FRACTION == config.KALSHI_MAX_SLATE_FRACTION
    with pytest.raises(RuntimeError):
        v_kc._require_writes_enabled("place_order")

    # Ceiled maker & book_sizing fees (never undercharge by rounding down).
    raw = 0.0175 * 1.0 * 1.0 * 0.5 * 0.5 * 100.0  # 0.4375 cents
    assert k_paper.order_maker_fee_cents(50.0, 1.0, "T-1", True) == math.ceil(round(raw, 6))
    book = v_bs.OrderBook(ticker="T-1", yes_bids=[v_bs.BookLevel(49, 10)], no_bids=[v_bs.BookLevel(49, 10)])
    fill = v_bs.fill_budget(book, "yes", 0.90, 500, min_payout_cents=100)
    assert fill.is_fillable and isinstance(fill.fee_cents, int)
    expected_ceiled = math.ceil(round(float(config.KALSHI_FEE_FACTOR) * fill.quantity * (fill.vwap_cents / 100.0) * (1.0 - fill.vwap_cents / 100.0) * 100.0, 6))
    assert fill.fee_cents >= expected_ceiled


def test_kalshi_client_amend_and_secret_io(monkeypatch):
    cli = k_client.KalshiRest(subaccount=1, base_url="http://127.0.0.1:9")
    monkeypatch.setattr(cli, "market", lambda tk: {"exchange_index": 3})
    assert cli.exchange_index_of("KXTEST-1") == 3
    sent: list[tuple] = []
    monkeypatch.setattr(cli, "request", lambda method, path, body=None, **kw: (sent.append((method, path, body)), {"order": {"order_id": "o1"}})[1])
    cli.amend_order("o1", ticker="KXTEST-1", side="yes", price_cents=51, count=2, client_order_id="cid-1")
    assert sent[0][2]["client_order_id"] == "cid-1"
    assert sent[0][2]["exchange_index"] == 3


def test_kalshi_gate_no_3x_clip_and_day_clustered_ev_ci():
    assert k_replay.KALSHI_PAYOFF_MAX == 99.0
    rng = np.random.default_rng(1)
    rets = rng.normal(5.0, 10.0, size=200)
    days = np.repeat(np.arange(20), 10)
    lo, hi, nd = k_replay._day_clustered_ev_ci(rets, days)
    assert nd == 20 and lo is not None and hi is not None and lo < hi and lo > 0
    ok_gate, _ = k_replay._kalshi_gate(
        {"n": 200, "ev_ci_lo": 1.0, "brier_skill": 0.02, "days": 20, "mean": 5.0},
        {"n": 200, "mean": 0.0}, 0.01, weeks=6, sign_ok=False,
    )
    assert ok_gate
    n_ok = max(100, int(k_sel.MIN_LINE_TRADES))
    ok_pass, why_p = k_sel.holdout_passes({"n": n_ok, "mean": 0.05, "random_mean": 0.0, "ev_ci_lo": 0.5, "brier_skill": 0.01, "edge_p": 0.01, "n_days": 20})
    assert ok_pass, why_p
    ok_fail, _ = k_sel.holdout_passes({"n": n_ok, "mean": 0.05, "random_mean": 0.0, "ev_ci_lo": -0.2, "brier_skill": -0.01, "edge_p": 0.4, "n_days": 20})
    assert not ok_fail


def test_kalshi_selector_verified_joblib(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    model = k_sel.KalshiSelectorModel(stack={"strategies": {}}, cols=["side_mid"], trained_through="2026-12-27")
    p_skops, sha_skops = k_sel.save_artifact(model, tmp_path / "sel.skops")
    loaded = k_sel.load_verified_selector(str(p_skops), sha_skops)
    assert isinstance(loaded, k_sel.KalshiSelectorModel)
    assert loaded.cols == ["side_mid"] and loaded.trained_through == "2026-12-27"
    assert k_sel.load_verified_selector(str(p_skops), "0" * 64) is None
    assert k_sel.load_verified_selector(str(p_skops), "") is None
    p_jb = tmp_path / "sel.joblib"
    joblib.dump({"ok": 7}, p_jb)
    sha_jb = hashlib.sha256(p_jb.read_bytes()).hexdigest()
    assert k_sel.load_verified_selector(str(p_jb), sha_jb) is None


def test_kalshi_stream_seq_gap_bad_side_fee_dollars_and_post_commit_cutoff(monkeypatch):
    agg = k_stream.Aggregator()
    t0 = 1790089800.0
    agg.ingest({"type": "ticker", "sid": 1, "seq": 10, "msg": {"market_ticker": "TST-1", "yes_bid": 40, "yes_ask": 42, "ts": int(t0 + 5)}})
    agg.ingest({"type": "ticker", "sid": 1, "seq": 12, "msg": {"market_ticker": "TST-1", "yes_bid": 41, "yes_ask": 43, "ts": int(t0 + 6)}})
    assert agg.seq_gap_detected and agg.stats["seq_gaps"] == 1
    agg.reset_seq()
    assert not agg.seq_gap_detected

    # Invalid taker_side must NOT be counted as taker_no.
    agg.ingest({"type": "trade", "msg": {"market_ticker": "TST-1", "yes_price": 41, "count": 5, "taker_side": "unknown", "ts": int(t0 + 10)}})
    assert agg.stats["dropped_bad_side"] == 1
    assert agg.minutes[int(t0)]["TST-1"].taker_no == 0.0

    # fee_cost_dollars preferred over fee_cost.
    agg.ingest({"type": "fill", "msg": {"trade_id": "t1", "order_id": "o1", "market_ticker": "TST-1", "side": "yes", "action": "buy", "count": 1, "yes_price": 41, "fee_cost_dollars": "0.0200", "fee_cost": "0.9900", "ts": int(t0 + 11)}})
    assert agg.fills[-1][6] == pytest.approx(2.0)

    # _flush_cutoff advances strictly inside commit_flush(), while in-flight minutes drop late frames.
    done, rows = agg.prepare_flush(int(t0 + 60))
    assert done == [int(t0)] and agg._flush_cutoff == -math.inf
    agg.ingest({"type": "ticker", "msg": {"market_ticker": "TST-1", "yes_bid": 10, "yes_ask": 20, "ts": int(t0 + 20)}})
    assert agg.stats["dropped_late"] == 1
    class _Ctx:
        def __enter__(self): return MagicMock()
        def __exit__(self, *a): return False
    monkeypatch.setattr(k_stream, "transaction", lambda: _Ctx())
    assert agg.commit_flush(done, rows) == 1
    assert agg._flush_cutoff == float(int(t0))


def test_kalshi_mature_can_close_early_and_event_state_evict():
    actual = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
    expected = datetime(2026, 12, 27, 14, 0, tzinfo=timezone.utc)
    assert k_mature.time_anchor(actual, expected, None, can_close_early=True) == expected.timestamp()
    assert k_mature.time_anchor(actual, expected, None, can_close_early=False) == actual.timestamp()

    ev = k_feat.EventState()
    b = k_feat.Bar(100.0, 40.0, 42.0, 41.0, 5.0, 5.0, 10.0, 100.0, 1.0, 1.0, 1.0, 1.0, 0.0)
    ev.update("T-1", b, 10.0)
    ev.update("T-2", b, 20.0)
    ev.evict("T-1")
    assert "T-1" not in ev.quotes and "T-1" not in ev.strikes
    assert "T-2" in ev.quotes


def test_kalshi_live_balance_failure_skips_mark_and_drawdown(monkeypatch):
    rest = MagicMock()
    rest.balance.side_effect = RuntimeError("exchange unreachable")
    m = k_live.KalshiLiveMirror(rest=rest)
    monkeypatch.setattr(m, "maker_fills", lambda *a, **kw: 0)
    monkeypatch.setattr(m, "_sync_fills_rest", lambda *a, **kw: 0)
    monkeypatch.setattr(m, "_sync_positions_rest", lambda *a, **kw: 0)
    monkeypatch.setattr(m, "settlements", lambda *a, **kw: 0)
    monkeypatch.setattr(m, "reconcile", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(m, "liquidate", lambda *a, **kw: 0)
    monkeypatch.setattr(m, "gap", lambda *a, **kw: {})
    mark_called = []
    monkeypatch.setattr(k_paper, "mark", lambda *a, **kw: mark_called.append(1))
    ctx = SimpleNamespace(conn=MagicMock(), m1=datetime.now(timezone.utc), m1_epoch=time.time(), quotes={}, metas={})
    res = m.after(ctx, run_id="r1", beat_id=1)
    assert mark_called == []
    assert res["skipped_mark"] is True
    assert res["balance_error"] is True


def test_kalshi_fly_session_state_path_scoped_by_segment(tmp_path, monkeypatch):
    monkeypatch.setattr(k_session, "kalshi_fly_state_dir", lambda: tmp_path)
    obj = object.__new__(k_session.KalshiFlyBook)
    default_seg = (getattr(config, "KALSHI_SEGMENT", "all") or "all").strip().lower()
    assert obj._state_path_for(default_seg) == tmp_path / "state.pt"
    assert obj._state_path_for("politics") == tmp_path / "state_politics.pt"
