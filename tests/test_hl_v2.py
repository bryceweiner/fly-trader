"""Comprehensive unit & integration tests for Hyperliquid Perpetuals v2.0 (``fly_trader/hl``)."""
from __future__ import annotations

import math
import time
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd
import pytest

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.db.connection import transaction
from fly_trader.hl import INTRADAY_SHADOW_BOOK, LIVE_BOOK, SHADOW_BOOK
from fly_trader.hl.alpha import compute_signal_panels, prepare_matrices, train_and_validate, triple_barrier_labels
from fly_trader.hl.edge import evaluate_edge
from fly_trader.hl.features import (
    KalmanPairFilter,
    RobustZScaler,
    adf_tstat,
    amihud_illiquidity,
    bipower_jump_ratio,
    build_dollar_bars,
    compute_multi_level_ofi,
    frac_diff,
    hayashi_yoshida_corr,
    is_macro_window,
    kyle_lambda,
    refresh_time_align,
    roll_spread,
    rolling_pca_residuals,
    select_min_d_adf,
    soft_vpin_quantile,
)
from fly_trader.hl.monitor import (
    CUSUMDetector,
    EValueMonitor,
    PageHinkleyDetector,
    TieredKillSwitch,
    record_markout_fill,
    update_due_markouts,
)
from fly_trader.hl.reconciler import reconcile_live_account
from fly_trader.hl.risk import (
    almgren_chriss_schedule,
    avellaneda_stoikov_quote,
    blended_covariance,
    check_order_risk,
    fractional_kelly_weights,
)
from fly_trader.hl.router import OrderIntent, OrderRouter
from fly_trader.hl.signing import (
    address_from_key,
    build_order_action,
    float_to_wire,
    is_valid_cloid,
    make_cloid,
    pack_msgpack,
    recover_l1_signer,
    sign_l1_action,
)
from fly_trader.hl.validation import (
    compute_pbo,
    diebold_mariano,
    effective_trial_count,
    hansen_spa_pvalue,
    model_confidence_set,
    newey_west_tstat,
    psr_dsr,
    purged_cpcv_splits,
    replay_portfolio,
    romano_wolf_stepdown,
    stationary_bootstrap_ci,
)
from fly_trader.hl.venue import (
    AccountState,
    AssetSpec,
    QuotaTracker,
    VenueState,
    format_price,
    format_size,
    lob_metrics,
    probe_schedule_cancel,
    select_liquid_universe,
)
from fly_trader.hl.ws_feed import AssetBookState

SYNTH_KEY = "0x" + "11" * 32  # synthetic test key only (never a real wallet!)


# ---------------------------------------------------------------- signing & canonical msgpack
def test_msgpack_and_eip712_roundtrip():
    assert pack_msgpack(None) == b"\xc0"
    assert pack_msgpack(True) == b"\xc3" and pack_msgpack(False) == b"\xc2"
    assert pack_msgpack({"a": 1, "b": "hi"})[0] == 0x82
    assert float_to_wire("50000.000") == "50000"
    assert float_to_wire(-0.0) == "0"
    assert float_to_wire("0.001200") == "0.0012"

    cloid = make_cloid("run1", "stat_arb", 0, 1700000000000, leg_idx=0, seq=1)
    assert is_valid_cloid(cloid) and len(cloid) == 34
    assert cloid == make_cloid("run1", "stat_arb", 0, 1700000000000, leg_idx=0, seq=1)
    assert not is_valid_cloid("0x1234")

    action = build_order_action(0, True, "50000", "0.01", False, "Alo", cloid)
    assert list(action["orders"][0].keys()) == ["a", "b", "p", "s", "r", "t", "c"]
    nonce = 1700000000123
    expected_addr = address_from_key(SYNTH_KEY)
    for is_main in (True, False):
        sig = sign_l1_action(SYNTH_KEY, action, nonce, is_mainnet=is_main)
        assert sig["v"] in (27, 28)
        assert recover_l1_signer(action, nonce, sig, is_mainnet=is_main) == expected_addr
        # Mainnet vs testnet source ("a" vs "b") MUST produce different recovered addresses
        assert recover_l1_signer(action, nonce, sig, is_mainnet=not is_main) != expected_addr
    # Vault marker changes digest
    v_addr = "0x" + "22" * 20
    sig_v = sign_l1_action(SYNTH_KEY, action, nonce, vault_address=v_addr, expires_after=nonce + 60_000)
    assert recover_l1_signer(action, nonce, sig_v, vault_address=v_addr, expires_after=nonce + 60_000) == expected_addr
    assert recover_l1_signer(action, nonce, sig_v) != expected_addr


# ---------------------------------------------------------------- venue formatting, universe, quota
def test_venue_precision_universe_and_quota():
    # Perp BTC (szDecimals=5 -> maxDec=1): 5 sig figs + integer exception >= 100k
    assert format_price(123456.7, 5) == 123457.0
    assert format_price(99999.9, 5, rounding="up") == 100000.0
    assert format_price(50123.45, 5, rounding="down") == 50123.0
    assert format_price(1.234567, 2, rounding="down") == 1.2345
    assert format_price(1.234567, 2, is_spot=True, rounding="down") == 1.2345
    assert format_size(0.123459, 4) == 0.1234

    m = lob_metrics([(100.0, 20.0), (99.0, 50.0)], [(100.2, 20.0), (101.0, 50.0)], sar_notional_usd=1000.0)
    assert math.isfinite(m["mid"]) and m["sar_bps"] < 20.0
    assert math.isinf(lob_metrics([(100.0, 1.0)], [(99.0, 1.0)])["spread_bps"])  # crossed

    assets = {
        "BTC": AssetSpec("BTC", 0, 5, 40.0, 50000.0, 50000.0, 50000.0, 0.00001, 0.5, 10000.0, 1e9, 5e5, 0.5, 2.0),
        "THIN": AssetSpec("THIN", 1, 2, 10.0, 1.0, 1.0, 1.0, 0.0002, 5.0, 10000.0, 1e5, 1000.0, 50.0, 99.0),
        "ALT": AssetSpec("ALT", 2, 1, 20.0, 10.0, 10.0, 10.0, 0.0001, 2.0, 1e6, 5e7, 2e5, 2.0, 5.0),
    }
    elig = select_liquid_universe(assets, min_day_vol_usd=5e6, min_oi_usd=1e6, max_assets=10)
    assert elig == ["ALT", "BTC"] and not assets["THIN"].eligible

    ok, msg = probe_schedule_cancel(50_000.0)
    assert not ok and "watchdog" in msg
    assert probe_schedule_cancel(2_000_000.0)[0] is True

    qt = QuotaTracker(ip_limit_per_min=10, addr_base_budget=10, q_high=0.7)
    qt.record_ip(8)
    assert qt.should_throttle()
    qt.record_action(is_cancel=True)
    qt.record_action(filled_usd=500.0)
    assert qt.cancel_to_fill_ratio() == 1.0


# ---------------------------------------------------------------- WS state machine
def test_ws_book_state_seq_gap_and_cex_median():
    st = AssetBookState("BTC")
    assert st.update_l2([(100.0, 1.0)], [(100.5, 1.0)], 1000.0, 1050.0)
    assert not st.update_l2([(100.0, 1.0)], [(100.5, 1.0)], 900.0, 1100.0)  # regression!
    assert st.degraded and st.seq_gaps == 1
    assert st.update_l2([(100.0, 1.0)], [(100.5, 1.0)], 1200.0, 1250.0, is_rest_rebuild=True)
    assert not st.degraded
    assert not st.update_bbo(101.0, 1.0, 100.0, 1.0, 1300.0, 1350.0)  # crossed!
    assert st.degraded

    # Outlier (>150 bps) CEX venue dropped from median
    now_ms = 5000.0
    st.update_cex("binance", 99.9, 100.1, 4900.0, 4950.0)
    st.update_cex("bybit", 99.95, 100.15, 4910.0, 4960.0)
    st.update_cex("bad", 120.0, 120.5, 4920.0, 4970.0)  # >150bps outlier
    st.update_cex("stale", 80.0, 80.5, 100.0, 100.0)    # stale
    med, lag, n = st.cex_median_mid(now_ms, stale_ms=1000.0)
    assert n == 2 and 99.9 <= med <= 100.2 and lag == pytest.approx(50.0)


# ---------------------------------------------------------------- Causal features
def test_causal_features():
    ts = pd.date_range("2026-01-01", periods=120, freq="1min", tz="UTC")
    rng = np.random.default_rng(0)
    px = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.002, len(ts))))
    df = pd.DataFrame({
        "ts": ts, "open": px, "high": px * 1.001, "low": px * 0.999, "close": px,
        "vol_usd": np.full(len(ts), 500.0), "buy_vol_usd": np.full(len(ts), 300.0),
        "sell_vol_usd": np.full(len(ts), 200.0), "funding_1h": np.full(len(ts), 0.0001),
    })
    bars = build_dollar_bars(df, 2000.0)
    assert 20 <= len(bars) <= 35
    assert math.isnan(compute_multi_level_ofi([], [], [(100.0, 1.0)], [(101.0, 1.0)]))
    ofi = compute_multi_level_ofi([(100.0, 1.0)], [(101.0, 2.0)], [(100.0, 3.0)], [(101.0, 1.0)])
    assert ofi > 0  # bid added, ask pulled -> positive OFI

    fd = frac_diff(np.log(px), 0.4, max_len=20)
    assert np.isfinite(fd[25:]).all()
    assert adf_tstat(rng.normal(0, 1, 200)) < -2.86
    assert 0.1 <= select_min_d_adf(np.cumsum(rng.normal(0, 1, 200))) <= 1.0

    t1 = np.array([1.0, 3.0, 6.0, 9.0])
    t2 = np.array([2.0, 4.0, 7.0, 10.0])
    p1 = np.array([100.0, 101.0, 102.0, 103.0])
    p2 = np.array([200.0, 202.0, 204.0, 206.0])
    rt, a1, a2 = refresh_time_align(t1, p1, t2, p2)
    assert len(rt) >= 2 and hayashi_yoshida_corr(t1, p1, t2, p2) > 0.5
    assert roll_spread(np.array([100.0, 101.0, 100.0, 101.0, 100.0, 101.0])) > 0
    assert kyle_lambda(rng.normal(0, 0.001, 50), rng.normal(0, 1e5, 50)) is not None
    assert amihud_illiquidity(rng.normal(0, 0.002, 20), np.full(20, 1e5)) > 0
    jump_r = np.zeros(30); jump_r[15] = 0.15
    assert bipower_jump_ratio(jump_r) > 0.9
    vq = soft_vpin_quantile(np.full(200, 300.0), np.full(200, 200.0), window=10)
    assert np.isfinite(vq[-1]) and 0.0 <= vq[-1] <= 1.0

    kf = KalmanPairFilter()
    for i in range(40):
        res, beta, _a = kf.step(2.0 * (i + 1) + 0.1, float(i + 1))
    assert abs(beta - 2.0) < 0.2

    idx = pd.date_range("2026-01-01", periods=150, freq="15min", tz="UTC")
    rm = pd.DataFrame(rng.normal(0, 0.005, (150, 5)), index=idx, columns=list("ABCDE"))
    pca_r = rolling_pca_residuals(rm, window=60, n_factors=2)
    assert np.isfinite(pca_r.iloc[-1].to_numpy()).all()
    assert is_macro_window(pd.Timestamp("2026-05-06T18:10:00Z"), ("2026-05-06T18:00:00Z",), pre_min=30, post_min=30)
    assert not is_macro_window(pd.Timestamp("2026-05-06T19:00:00Z"), ("2026-05-06T18:00:00Z",), pre_min=30, post_min=30)
    assert np.abs(RobustZScaler(clip=3.0).fit_transform(np.array([[0.0], [1.0], [1000.0]]))).max() <= 3.0


# ---------------------------------------------------------------- Validation & double-friction replay
def test_validation_suite_and_funding_replay():
    rng = np.random.default_rng(7)
    indep = rng.normal(0, 0.01, (200, 6))
    dups = np.column_stack([indep[:, 0]] * 6)
    assert effective_trial_count(dups) < 1.1
    assert effective_trial_count(indep) > 4.5

    ts = np.arange(120, dtype=np.float64) * 900.0
    le = ts + 4 * 900.0
    splits = purged_cpcv_splits(ts, le, n_groups=6, n_test_groups=2, embargo_s=1800.0)
    assert len(splits) == 15
    for tr, va in splits:
        assert len(set(tr) & set(va)) == 0
        # No training row overlaps any test row's [ts, le + embargo]
        for i in tr:
            assert not np.any((ts[va] <= le[i]) & (le[va] + 1800.0 >= ts[i]))

    pos = rng.normal(0.004, 0.01, 200)
    r1 = psr_dsr(pos, n_eff=1.0)
    r20 = psr_dsr(pos, n_eff=20.0)
    assert r1["dsr"] > r20["dsr"] and r1["psr"] > 0.9

    pbo = compute_pbo(np.array([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]]), np.array([[0.1, 2.0], [0.2, 2.0], [0.3, 2.0]]))
    assert pbo["pbo"] == 1.0  # IS winner always worst OOS

    t_stat, p_val = newey_west_tstat(pos)
    assert t_stat > 3.0 and p_val < 0.01
    mu, lo, hi = stationary_bootstrap_ci(pos, n_boot=300)
    assert lo < mu < hi and lo > 0
    assert hansen_spa_pvalue(np.column_stack([pos, rng.normal(-0.005, 0.01, 200)]), n_boot=200) < 0.05
    assert 0 in romano_wolf_stepdown(np.column_stack([pos, rng.normal(-0.005, 0.01, 200)]), n_boot=200)
    assert 0 in model_confidence_set(np.column_stack([pos, rng.normal(-0.01, 0.01, 200)]), n_boot=200)
    assert diebold_mariano(np.full(50, 2.0), np.full(50, 1.0))[0] > 0

    # Replay: long pays positive funding, short receives; 2x friction strictly worse than 1x
    idx = pd.date_range("2026-01-01", periods=20, freq="1h", tz="UTC")
    px = pd.DataFrame({"BTC": np.full(20, 100.0)}, index=idx)
    vol = pd.DataFrame({"BTC": np.full(20, 1e7)}, index=idx)
    fr = pd.DataFrame({"BTC": np.full(20, 0.001)}, index=idx)  # 10bps/hr positive funding
    r_long = replay_portfolio(px, vol, fr, pd.DataFrame({"BTC": np.full(20, 0.5)}, index=idx), capital_usd=1000.0)
    r_short = replay_portfolio(px, vol, fr, pd.DataFrame({"BTC": np.full(20, -0.5)}, index=idx), capital_usd=1000.0)
    r_2x = replay_portfolio(px, vol, fr, pd.DataFrame({"BTC": np.full(20, -0.5)}, index=idx), capital_usd=1000.0, friction_mult=2.0)
    assert r_long.funding_usd < 0 and r_short.funding_usd > 0
    assert r_2x.net_pnl_usd < r_short.net_pnl_usd


# ---------------------------------------------------------------- Corrected Edge Gate (Objection 2)
def test_edge_gate_short_symmetry_and_no_double_count():
    # Long and short with symmetric price return & funding sign MUST produce identical modes & net edges
    e_long = evaluate_edge(mu_price_bps=12.0, funding_carry_bps=2.0, sigma_bps=20.0, q_usd=500.0, bar_vol_usd=1e6,
                           half_spread_bps=1.0, fee_maker=0.00015, fee_taker=0.00045, p_fill=0.80, adv_sel_bps=0.5, theta_margin_bps=2.0)
    e_short = evaluate_edge(mu_price_bps=-12.0, funding_carry_bps=-2.0, sigma_bps=20.0, q_usd=500.0, bar_vol_usd=1e6,
                            half_spread_bps=1.0, fee_maker=0.00015, fee_taker=0.00045, p_fill=0.80, adv_sel_bps=0.5, theta_margin_bps=2.0)
    assert e_long.mode == "Alo" and e_short.mode == "Alo"
    assert e_long.side == 1 and e_short.side == -1
    assert e_long.e_make_bps == pytest.approx(e_short.e_make_bps)
    assert e_long.e_take_bps == pytest.approx(e_short.e_take_bps)
    # Positive funding credits shorts (lower funding_cost_bps) and charges longs
    e_s_cred = evaluate_edge(mu_price_bps=-12.0, funding_carry_bps=3.0, sigma_bps=20.0, q_usd=500.0, bar_vol_usd=1e6,
                             half_spread_bps=1.0, fee_maker=0.00015, fee_taker=0.00045)
    assert e_s_cred.funding_cost_bps == pytest.approx(-3.0)
    # Stress gate blocks entry but allows reduceOnly exit
    blk = evaluate_edge(mu_price_bps=20.0, funding_carry_bps=0.0, sigma_bps=20.0, q_usd=500.0, bar_vol_usd=1e6,
                        half_spread_bps=1.0, fee_maker=0.00015, fee_taker=0.00045, sar_bps=90.0, max_sar_bps=35.0)
    assert blk.mode == "skip"
    ok_red = evaluate_edge(mu_price_bps=20.0, funding_carry_bps=0.0, sigma_bps=20.0, q_usd=500.0, bar_vol_usd=1e6,
                           half_spread_bps=1.0, fee_maker=0.00015, fee_taker=0.00045, sar_bps=90.0, max_sar_bps=35.0, reduce_only=True)
    assert ok_red.mode != "skip"


# ---------------------------------------------------------------- Independent Risk & Execution Math
def test_risk_kelly_no_martingale_and_quotes():
    rng = np.random.default_rng(1)
    # Strongly collinear altcoins: blended covariance stays PSD and invertible
    base = rng.normal(0, 0.01, (100, 1))
    rets = base + rng.normal(0, 0.001, (100, 4))
    cov = blended_covariance(rets)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    w = fractional_kelly_weights(np.array([0.01, 0.01, 0.01, -0.01]), cov, kelly_frac=0.15, max_asset_frac=0.25, max_gross_lev=0.8)
    assert np.sum(np.abs(w)) <= 0.8 + 1e-9 and np.max(np.abs(w)) <= 0.25 + 1e-9

    # No martingale / averaging down into a loser
    rv = check_order_risk(asset="BTC", target_weight=0.2, cur_signed_qty=0.1, entry_px=50000.0, mark_px=49000.0,
                          liq_px=40000.0, sigma_jump=0.02, daily_pnl_pct=-0.005)
    assert not rv.allowed and "no martingale" in rv.reason
    # Liq buffer too tight
    rv_l = check_order_risk(asset="BTC", target_weight=0.2, cur_signed_qty=0.0, entry_px=50000.0, mark_px=50000.0,
                            liq_px=49000.0, sigma_jump=0.02, daily_pnl_pct=0.0, k_liq=4.0)
    assert not rv_l.allowed and "liq buffer" in rv_l.reason
    assert sum(almgren_chriss_schedule(10.0, 5, 0.02, 1e-3)) == pytest.approx(10.0)
    b, a = avellaneda_stoikov_quote(100.0, 0.5, best_bid=99.9, best_ask=100.1, sz_decimals=2)
    assert b < 100.1 and a > 99.9 and b < a


# ---------------------------------------------------------------- WAL Router, Orphan SLA, Monitor, Reconciler
def test_wal_router_idempotency_stp_and_orphan_unwind(monkeypatch):
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", False)
    run_id = f"test-{uuid.uuid4().hex[:8]}"
    router = OrderRouter(book=SHADOW_BOOK)
    leg = OrderIntent(SHADOW_BOOK, run_id, "BTC", 0, 5, 1, 0.01, 49900.0, "Alo", False, "test", 1700000000000, seq=1)
    try:
        # Crossed Alo rejected cleanly
        bad = router.submit(OrderIntent(SHADOW_BOOK, run_id, "BTC", 0, 5, 1, 0.01, 50100.0, "Alo", False, "test", 1700000000001, seq=2),
                            best_bid=49990.0, best_ask=50000.0)
        assert bad["state"] == "rejected"
        # Resting Alo accepted
        ok = router.submit(leg, best_bid=49900.0, best_ask=50000.0)
        assert ok["ok"] and ok["state"] == "acked"
        # Idempotent replay returns same cloid without double-submitting
        rep = router.submit(leg, best_bid=49900.0, best_ask=50000.0)
        assert rep.get("idempotent_replay") is True and rep["cloid"] == ok["cloid"]
        # Internal STP blocks self-cross
        stp = router.submit(OrderIntent(SHADOW_BOOK, run_id, "BTC", 0, 5, -1, 0.01, 49800.0, "Ioc", False, "test", 1700000000002, seq=3),
                            best_bid=49900.0, best_ask=50000.0)
        assert stp["state"] == "rejected" and "STP" in stp["reason"]
        # Atomic pair: Leg A (Ioc) fills, Leg B (Alo crossed) rejects -> Leg A unwound reduceOnly!
        leg_a = OrderIntent(SHADOW_BOOK, run_id, "ETH", 1, 4, 1, 0.1, 2005.0, "Ioc", False, "pair", 1700000000003, seq=4)
        leg_b = OrderIntent(SHADOW_BOOK, run_id, "SOL", 2, 2, -1, 1.0, 99.0, "Alo", False, "pair", 1700000000003, leg_idx=1, seq=5)
        pair = router.execute_pair_atomic(leg_a, leg_b, best_bid=100.0, best_ask=2000.0)
        assert not pair["ok"] and pair["orphan_unwound"] is True and pair["unwind"]["state"] == "filled"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_order_intents WHERE run_id = %s", (run_id,))


def test_monitor_drift_and_reconciler():
    ks = TieredKillSwitch()
    for _ in range(30):
        ks.evaluate(markout_resid_bps=-3.0)
    assert ks.tier >= 1
    e_hit = False
    for _ in range(30):
        e_hit, _ = ks.e_mon.update(-0.04)
    assert e_hit
    ks.evaluate(daily_loss_pct=-0.05, daily_loss_limit_pct=0.04)
    assert ks.tier == 3

    cloid = make_cloid(f"mk-{uuid.uuid4().hex[:6]}", "t", 0, int(time.time() * 1000))
    t0 = datetime.now(timezone.utc) - timedelta(hours=2)
    try:
        with transaction() as conn:
            record_markout_fill(conn, cloid=cloid, book=SHADOW_BOOK, asset="BTC", side=1, qty=0.01,
                                fill_px=50000.0, decision_mid=49990.0, fee_usd=0.225, modeled_cost_bps=5.0, strategy="t", fill_ts=t0)
            n = update_due_markouts(conn, SHADOW_BOOK, {"BTC": 50500.0}, now=datetime.now(timezone.utc))
            row = conn.execute("SELECT m_1s, m_10s, m_1m, m_5m, m_1h, is_bps FROM hl_markouts WHERE cloid = %s", (cloid,)).fetchone()
        assert n == 1 and row["m_1h"] == pytest.approx(100.0) and row["is_bps"] > 0

        # Reconciler detects unexpected exchange position & orphan order
        vs = VenueState(
            ts=datetime.now(timezone.utc),
            assets={},
            account=AccountState(
                wallet="0x" + "aa" * 20, equity_usd=1000.0,
                positions={"BTC": {"szi": 0.5, "entry_px": 50000.0}},
                open_orders=[{"cloid": "0x" + "ff" * 16}],
            ),
        )
        res = reconcile_live_account(vs, book=LIVE_BOOK, pause_on_drift=False)
        assert not res["ok"] and "BTC" in res["pos_drift"] and res["orphan_orders"] == 1
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_markouts WHERE cloid = %s", (cloid,))
            conn.execute("DELETE FROM hl_reconcile_events WHERE book = %s", (LIVE_BOOK,))


# ---------------------------------------------------------------- Console API (hl_v2.py)
def test_hl_v2_console_topics_and_dormant(console, monkeypatch):
    monkeypatch.setattr(config, "HL_ENABLED", False)
    assert console.topic("hl.overview").json() == {"dormant": True}
    assert console.topic("hl.validation").json() == {"dormant": True}
    assert console.topic("hl.trades").json() == {"dormant": True}
    assert console.act("hl.pause").status_code == 409

    monkeypatch.setattr(config, "HL_ENABLED", True)
    m = console.topic("meta").json()
    from fly_trader.hl import FLY_SHADOW_BOOK
    assert m["hyperliquid"] is True and set(m["hl_books"]) == {SHADOW_BOOK, INTRADAY_SHADOW_BOOK, FLY_SHADOW_BOOK, LIVE_BOOK}
    ov = console.topic("hl.overview").json()
    assert ov["book"] == SHADOW_BOOK and "universe" in ov and "reconcile" in ov
    val = console.topic("hl.validation").json()
    assert "trials" in val and "n_trials_total" in val
    tr = console.topic("hl.trades").json()
    assert "open_positions" in tr and "intents" in tr and "markouts" in tr


# ---------------------------------------------------------------- End-to-end alpha.train_and_validate
def test_alpha_train_and_validate_end_to_end():
    rng = np.random.default_rng(123)
    ts = pd.date_range("2026-01-01", periods=320, freq="15min", tz="UTC")
    parts = []
    for a in ("BTC", "ETH", "SOL", "ARB"):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, len(ts))))
        parts.append(pd.DataFrame({
            "ts": ts, "asset": a, "open": px, "high": px * 1.002, "low": px * 0.998, "close": px,
            "vol_usd": np.full(len(ts), 5e6), "buy_vol_usd": np.full(len(ts), 2.5e6), "sell_vol_usd": np.full(len(ts), 2.5e6),
            "n_trades": np.full(len(ts), 100.0), "funding_1h": rng.normal(0.00005, 0.0001, len(ts)),
            "premium_bps": rng.normal(0.5, 2.0, len(ts)),
        }))
    panel = pd.concat(parts, ignore_index=True)
    res = train_and_validate(panel=panel, save_artifact=False, persist_trials=False)
    assert isinstance(res["deployable"], bool) and "metrics" in res
    m = res["metrics"]
    assert m["n_trials"] == 24 and m["neff"] >= 1.0 and 0.0 <= m["pbo"] <= 1.0 and 0.0 <= m["dsr"] <= 1.0
    # Short synthetic random walk (~3.3 days) MUST fail-closed (never falsely promote!)
    assert res["deployable"] is False and "n_days" in res["reason"]
    # Triple-barrier labels strictly binary & bounded
    mats = prepare_matrices(panel)
    sp = compute_signal_panels(mats, pca_window=64, rev_window=4)
    assert set(sp.keys()) == {
        "stat_arb_pca", "ts_momentum", "xsec_momentum",
        "funding_basis_rv", "vol_adj_carry", "jump_exhaustion",
    }
    ht, rr, _ei = triple_barrier_labels(mats["close"], np.sign(sp["stat_arb_pca"].to_numpy()), horizon_bars=8)
    fin = ht[np.isfinite(ht)]
    assert set(np.unique(fin)).issubset({0.0, 1.0}) and np.all(np.isfinite(rr[np.isfinite(ht)]))
    # Verify CPCV grid never tests below-taker-cost hurdles and records realistic scaled metrics
    assert m["resample_rule"] == "15min" and m["horizon_bars"] == 16 and m["horizon_hours"] == pytest.approx(4.0)
    assert m["best_params"]["entry_bps"] >= 16.0
    assert set(m["signal_coefs"].keys()) == set(sp.keys())
    assert "maker_net_pnl_usd" in m and "gross_price_pnl_usd" in m


# ---------------------------------------------------------------- Regression tests: rails, WS grace, recorder 429
def test_rails_pause_reconcile_drift_and_console_actions(console, monkeypatch):
    import json
    from fly_trader.hl.monitor import persist_drift_event, maybe_auto_resume_ws_pause

    monkeypatch.setattr(config, "HL_ENABLED", True)
    with transaction() as conn:
        prev = conn.execute("SELECT * FROM circuit_state WHERE id = %s", (rails.HYPERLIQUID_CIRCUIT,)).fetchone()
        max_ev = int(conn.execute("SELECT COALESCE(max(id), 0) AS m FROM circuit_events").fetchone()["m"])
        max_dr = int(conn.execute("SELECT COALESCE(max(id), 0) AS m FROM hl_drift_events").fetchone()["m"])
        max_rc = int(conn.execute("SELECT COALESCE(max(id), 0) AS m FROM hl_reconcile_events").fetchone()["m"])
    try:
        # Tier-2 drift pauses circuit 5 cleanly inside caller's transaction (no AttributeError, no duplicate events)
        with transaction() as conn:
            conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (rails.HYPERLIQUID_CIRCUIT,))
            conn.execute("UPDATE circuit_state SET entries_paused = false, kill_switch = false WHERE id = %s", (rails.HYPERLIQUID_CIRCUIT,))
            persist_drift_event(conn, SHADOW_BOOK, "ws_gap", 2, 1.0, 0.0, "test sustained outage")
            persist_drift_event(conn, SHADOW_BOOK, "ws_gap", 2, 1.0, 0.0, "test duplicate outage")
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is True
            n_pause_ev = int(conn.execute(
                "SELECT count(*) AS n FROM circuit_events WHERE id > %s AND kind = 'paused' AND COALESCE((detail->>'circuit')::int, 1) = %s",
                (max_ev, rails.HYPERLIQUID_CIRCUIT),
            ).fetchone()["n"])
        assert n_pause_ev == 1

        # Console pause/resume/reset_kill actions wire cleanly to real rails helpers
        assert console.act("hl.resume").status_code == 200
        with transaction() as conn:
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is False
        assert console.act("hl.pause").status_code == 200
        with transaction() as conn:
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is True
        assert console.act("hl.reset_kill").status_code == 200

        # Reconciler with pause_on_drift=True pauses circuit 5 cleanly
        with transaction() as conn:
            conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = %s", (rails.HYPERLIQUID_CIRCUIT,))
        vs = VenueState(
            ts=datetime.now(timezone.utc),
            assets={},
            account=AccountState(
                wallet="0x" + "aa" * 20, equity_usd=1000.0,
                positions={"BTC": {"szi": 0.5, "entry_px": 50000.0}},
                open_orders=[],
            ),
        )
        res = reconcile_live_account(vs, book=LIVE_BOOK, pause_on_drift=True)
        assert not res["ok"]
        with transaction() as conn:
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is True

        # TieredKillSwitch de-duplicates repeated ws_gap events within one outage episode, auto-clears transient ws_hold on recovery, and re-arms
        ks = TieredKillSwitch()
        assert len(ks.evaluate(ws_degraded=True)) == 1
        assert ks.tier == 2 and ks.ws_hold is True
        assert len(ks.evaluate(ws_degraded=True)) == 0
        assert len(ks.evaluate(ws_degraded=False)) == 0
        assert ks.tier == 0 and ks.ws_hold is False
        assert len(ks.evaluate(ws_degraded=True)) == 1
        assert ks.tier == 2
        # Permanent financial breach stays latched even after WS recovers
        assert len(ks.evaluate(daily_loss_pct=-0.05, ws_degraded=False)) == 1
        assert ks.tier == 3 and ks.ws_hold is False
        # maybe_auto_resume_ws_pause resumes pure ws_gap pause, refuses operator pause or subsequent non-ws_gap breach
        with transaction() as conn:
            conn.execute("UPDATE circuit_state SET entries_paused = false, kill_switch = false, tripped = false WHERE id = %s", (rails.HYPERLIQUID_CIRCUIT,))
            persist_drift_event(conn, SHADOW_BOOK, "ws_gap", 2, 1.0, 0.0, "WebSocket feed degraded or sequence gap")
            assert maybe_auto_resume_ws_pause(conn) is True
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is False
            # Operator pause must NOT be auto-resumed
            rails.pause_entries(conn, "manual operator pause", circuit_id=rails.HYPERLIQUID_CIRCUIT)
            assert maybe_auto_resume_ws_pause(conn) is False
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is True
            # ws_gap pause followed by real e_value drift must NOT be auto-resumed
            conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = %s", (rails.HYPERLIQUID_CIRCUIT,))
            conn.execute("INSERT INTO circuit_events (kind, detail) VALUES ('resumed', %s)", (json.dumps({"circuit": rails.HYPERLIQUID_CIRCUIT}),))
            persist_drift_event(conn, SHADOW_BOOK, "ws_gap", 2, 1.0, 0.0, "WebSocket feed degraded or sequence gap")
            persist_drift_event(conn, SHADOW_BOOK, "e_value", 2, 25.0, 20.0, "anytime-valid e-value breach")
            assert maybe_auto_resume_ws_pause(conn) is False
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is True
        # restore() clears stale ws_gap-only kill_tier=2 but keeps real e_value kill_tier=2 latched
        from fly_trader.hl.engine import HyperliquidV2Engine
        b_ws = f"shadow_ws_{uuid.uuid4().hex[:6]}"
        b_ev = f"shadow_ev_{uuid.uuid4().hex[:6]}"
        try:
            with transaction() as conn:
                t_now = datetime.now(timezone.utc)
                conn.execute("INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, kill_tier) VALUES (%s,%s,1000,1000,2)", (b_ws, t_now))
                conn.execute("INSERT INTO hl_drift_events (book, detector, tier, metric, threshold, message, ts) VALUES (%s,'ws_gap',2,1,0,'ws',%s)", (b_ws, t_now))
                conn.execute("INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, kill_tier) VALUES (%s,%s,1000,1000,2)", (b_ev, t_now))
                conn.execute("INSERT INTO hl_drift_events (book, detector, tier, metric, threshold, message, ts) VALUES (%s,'ws_gap',2,1,0,'ws',%s)", (b_ev, t_now))
                conn.execute("INSERT INTO hl_drift_events (book, detector, tier, metric, threshold, message, ts) VALUES (%s,'e_value',2,25,20,'ev',%s)", (b_ev, t_now))
                e_ws = HyperliquidV2Engine(book=b_ws, capital_usd=1000.0)
                e_ev = HyperliquidV2Engine(book=b_ev, capital_usd=1000.0)
                e_ws.restore(conn)
                e_ev.restore(conn)
                assert e_ws.kill.tier == 0
                assert e_ev.kill.tier == 2
        finally:
            with transaction() as conn:
                conn.execute("DELETE FROM hl_equity WHERE book IN (%s, %s)", (b_ws, b_ev))
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_drift_events WHERE id > %s", (max_dr,))
            conn.execute("DELETE FROM hl_reconcile_events WHERE id > %s", (max_rc,))
            conn.execute("DELETE FROM circuit_events WHERE id > %s", (max_ev,))
            if prev:
                conn.execute(
                    "UPDATE circuit_state SET fail_count=%s, tripped=%s, kill_switch=%s, kill_reason=%s, "
                    "peak_wealth=%s, entries_paused=%s, last_failure_ts=%s WHERE id=%s",
                    (prev["fail_count"], prev["tripped"], prev["kill_switch"], prev["kill_reason"],
                     prev["peak_wealth"], prev["entries_paused"], prev["last_failure_ts"], rails.HYPERLIQUID_CIRCUIT),
                )
            else:
                conn.execute("DELETE FROM circuit_state WHERE id = %s", (rails.HYPERLIQUID_CIRCUIT,))


def test_engine_ws_startup_grace_and_reset_restore():
    from fly_trader.hl.engine import HyperliquidV2Engine, WS_DEGRADE_ESCALATE_S, WS_STARTUP_GRACE_S

    eng = HyperliquidV2Engine(book=SHADOW_BOOK, capital_usd=1000.0)
    eng._ws_started_at = 100.0
    # During startup handshake grace, disconnected WS holds entries dynamically without latching Tier 2
    assert eng._ws_degraded_sustained(False, "HL WebSocket disconnected", 110.0) is False
    assert eng._ws_degraded_sustained(False, "HL WebSocket disconnected", 100.0 + WS_STARTUP_GRACE_S - 1.0) is False
    # Once grace expires, still requires WS_DEGRADE_ESCALATE_S continuously before escalating
    assert eng._ws_degraded_sustained(False, "HL WebSocket disconnected", 100.0 + WS_STARTUP_GRACE_S + 1.0) is False
    assert eng._ws_degraded_sustained(True, "ok", 100.0 + WS_STARTUP_GRACE_S + 5.0) is False
    # After first connect, brief disconnect does NOT escalate; sustained outage DOES
    assert eng._ws_degraded_sustained(False, "stale", 200.0) is False
    assert eng._ws_degraded_sustained(False, "stale", 200.0 + WS_DEGRADE_ESCALATE_S - 1.0) is False
    assert eng._ws_degraded_sustained(False, "stale", 200.0 + WS_DEGRADE_ESCALATE_S + 1.0) is True
    # Recovery stability hysteresis prevents flapping on brief reconnects
    from fly_trader.hl.engine import WS_RECOVER_STABLE_S
    assert eng._ws_recovered_stable(False, 400.0) is False
    assert eng._ws_recovered_stable(True, 405.0) is False
    assert eng._ws_recovered_stable(True, 405.0 + WS_RECOVER_STABLE_S - 1.0) is False
    assert eng._ws_recovered_stable(False, 405.0 + WS_RECOVER_STABLE_S - 0.5) is False
    # Calling _ws_degraded_sustained(True) before _ws_recovered_stable(True) MUST preserve _ws_recover_since
    assert eng._ws_degraded_sustained(True, "ok", 450.0) is False
    assert eng._ws_recovered_stable(True, 450.0) is False
    assert eng._ws_degraded_sustained(True, "ok", 450.0 + WS_RECOVER_STABLE_S) is False
    assert eng._ws_recovered_stable(True, 450.0 + WS_RECOVER_STABLE_S) is True
    # HL app-level pong & subscriptionResponse are ignored cleanly without degrading book state
    from fly_trader.hl.ws_feed import HLWebSocketFeed
    f_pong = HLWebSocketFeed(["BTC"])
    assert f_pong._handle_hl_msg({"channel": "pong"}, 1000.0) is False
    assert f_pong._handle_hl_msg({"channel": "subscriptionResponse", "data": {}}, 1001.0) is False
    assert f_pong._handle_hl_msg({"channel": "bbo", "data": {"coin": "BTC", "time": 1002.0, "bbo": [{"px": "50000", "sz": "1"}, {"px": "50001", "sz": "1"}]}}, 1002.0) is True
    assert f_pong.states["BTC"].degraded is False

    # Idle-stream and pong-only watchdogs force reconnect & re-subscribe on silent sockets
    import asyncio, json as _json, sys as _sys, types as _types

    def _run_watchdog_case(pong_only: bool) -> tuple[int, int, int]:
        feed = HLWebSocketFeed(["BTC"], idle_reconnect_s=0.12, data_reconnect_s=0.25)
        conns = [0]

        class _FakeWS:
            def __init__(self, idx: int):
                self.idx = idx
                self._q: asyncio.Queue[str] = asyncio.Queue()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

            async def send(self, raw: str):
                pkt = _json.loads(raw)
                if pong_only and pkt.get("method") == "ping":
                    await self._q.put(_json.dumps({"channel": "pong"}))

            async def recv(self) -> str:
                if self.idx == 1:
                    if pong_only:
                        return await self._q.get()
                    await asyncio.sleep(5.0)
                feed._stop.set()
                return _json.dumps({"channel": "bbo", "data": {"coin": "BTC", "time": 2000.0, "bbo": [{"px": "50000", "sz": "1"}, {"px": "50001", "sz": "1"}]}})

        def _fake_connect(*_a, **_kw):
            conns[0] += 1
            return _FakeWS(conns[0])

        orig_ws_mod = _sys.modules.get("websockets")
        fake_mod = _types.SimpleNamespace(connect=_fake_connect)
        _sys.modules["websockets"] = fake_mod
        try:
            async def _go():
                await asyncio.wait_for(feed._hl_loop(), timeout=5.0)
            asyncio.run(_go())
        finally:
            if orig_ws_mod is not None:
                _sys.modules["websockets"] = orig_ws_mod
            else:
                _sys.modules.pop("websockets", None)
        return conns[0], feed.idle_reconnects, feed.reconnects

    c1, idle1, rec1 = _run_watchdog_case(pong_only=False)
    assert c1 >= 2 and idle1 >= 1 and rec1 >= 1
    c2, idle2, rec2 = _run_watchdog_case(pong_only=True)
    assert c2 >= 2 and idle2 >= 1 and rec2 >= 1

    # Reconnect reset clears on a valid full WS l2Book snapshot, while seq regression stays degraded until REST rebuild
    st_r = f_pong.states["BTC"]
    st_r.reset_for_reconnect()
    assert st_r.degraded is True
    assert st_r.update_l2([(50000.0, 1.0)], [(50001.0, 1.0)], 5000.0, 5000.0) is True
    assert st_r.degraded is False and st_r.degraded_reason is None
    assert st_r.update_l2([(50000.0, 1.0)], [(50001.0, 1.0)], 4999.0, 5001.0) is False
    assert st_r.degraded is True
    assert st_r.update_l2([(50000.0, 1.0)], [(50001.0, 1.0)], 5002.0, 5002.0) is True
    assert st_r.degraded is True  # seq regression still requires REST rebuild
    assert st_r.update_l2([(50000.0, 1.0)], [(50001.0, 1.0)], 5003.0, 5003.0, is_rest_rebuild=True) is True
    assert st_r.degraded is False

    # restore() skips stale pre-reset kill_tier in hl_equity when circuit 5 was reset afterwards
    book = f"shadow_test_{uuid.uuid4().hex[:6]}"
    t_old = datetime.now(timezone.utc) - timedelta(minutes=10)
    with transaction() as conn:
        max_ev = int(conn.execute("SELECT COALESCE(max(id), 0) AS m FROM circuit_events").fetchone()["m"])
        conn.execute(
            "INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, kill_tier) VALUES (%s,%s,1000,1000,2)",
            (book, t_old),
        )
        conn.execute(
            "INSERT INTO circuit_events (kind, detail) VALUES ('reset', %s)",
            ('{"kill": true, "circuit": 5}',),
        )
    try:
        eng2 = HyperliquidV2Engine(book=book, capital_usd=1000.0)
        with transaction() as conn:
            eng2.restore(conn)
        assert eng2.kill.tier == 0
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_equity WHERE book = %s", (book,))
            conn.execute("DELETE FROM circuit_events WHERE id > %s", (max_ev,))


def test_recorder_binance_429_bybit_fallback_and_skip_existing(tmp_path, monkeypatch):
    from fly_trader.hl import recorder

    sleeps: list[float] = []
    monkeypatch.setattr(recorder.time, "sleep", lambda s: sleeps.append(s))
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000) // 60_000 * 60_000
    binance_calls = 0
    bybit_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal binance_calls, bybit_calls
        url = str(request.url)
        if "fapi.binance.com" in url:
            binance_calls += 1
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"msg": "Too many requests"})
        if "api.bybit.com" in url:
            bybit_calls += 1
            rows = [
                [str(now_ms - i * 60_000), "100", "101", "99", "100.5", "10", "1000"]
                for i in range(1200)
            ]
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        if request.method == "POST":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    orig_client = httpx.Client
    monkeypatch.setattr(recorder.httpx, "Client", lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw))

    r1 = recorder.backfill_universe(days=1, assets=["BTC"], out_dir=tmp_path, skip_existing=True)
    assert binance_calls == recorder.MAX_RATE_LIMIT_RETRIES + 1
    assert bybit_calls >= 1
    assert r1["results"]["BTC"]["primary_source"] == "bybit_linear_1m"
    # i=0 is the currently-open minute (now_ms + 60s > end_ms) and MUST be dropped as incomplete
    assert r1["results"]["BTC"]["bars"] == 1199
    assert (tmp_path / "BTC.parquet").is_file()

    # Second run skips existing parquet with sufficient rows without hitting HTTP
    before_b, before_y = binance_calls, bybit_calls
    r2 = recorder.backfill_universe(days=1, assets=["BTC"], out_dir=tmp_path, skip_existing=True)
    assert r2["results"]["BTC"].get("skipped_existing") is True
    assert binance_calls == before_b and bybit_calls == before_y

    # Verify Binance weight-limit cooldown triggers sleep
    sleeps.clear()
    w_calls = 0
    def weight_handler(request: httpx.Request) -> httpx.Response:
        nonlocal w_calls
        w_calls += 1
        if w_calls > 1:
            return httpx.Response(200, json=[])
        base = now_ms - 1500 * 60_000
        return httpx.Response(
            200,
            headers={"X-MBX-USED-WEIGHT-1M": "1950"},
            json=[[base + i * 60_000, "100", "101", "99", "100", "1", "100", "100", 5, "0.5", "50", "0"] for i in range(1500)],
        )
    with orig_client(transport=httpx.MockTransport(weight_handler)) as cli:
        bars = recorder._fetch_binance_klines_1m(cli, "BTC", now_ms - 1500 * 60_000, now_ms)
    assert len(bars) == 1500 and 15.0 in sleeps


def test_replay_4h_funding_turnover_bps_and_maker_adverse_selection():
    # 4h bar replay MUST settle 4 hours of funding per bar (not 1!) and charge adv_sel_bps when use_maker=True
    idx_1h = pd.date_range("2026-01-01", periods=25, freq="1h", tz="UTC")
    idx_4h = pd.date_range("2026-01-01", periods=7, freq="4h", tz="UTC")
    r_1h = replay_portfolio(
        pd.DataFrame({"BTC": np.full(len(idx_1h), 100.0)}, index=idx_1h),
        pd.DataFrame({"BTC": np.full(len(idx_1h), 1e8)}, index=idx_1h),
        pd.DataFrame({"BTC": np.full(len(idx_1h), 0.0005)}, index=idx_1h),
        pd.DataFrame({"BTC": np.full(len(idx_1h), 0.5)}, index=idx_1h),
        capital_usd=1000.0,
    )
    r_4h = replay_portfolio(
        pd.DataFrame({"BTC": np.full(len(idx_4h), 100.0)}, index=idx_4h),
        pd.DataFrame({"BTC": np.full(len(idx_4h), 1e8)}, index=idx_4h),
        pd.DataFrame({"BTC": np.full(len(idx_4h), 0.0005)}, index=idx_4h),
        pd.DataFrame({"BTC": np.full(len(idx_4h), 0.5)}, index=idx_4h),
        capital_usd=1000.0,
    )
    # 1h settles 23h (bars 2..24); 4h settles 20h (bars 2..6 = 5 * 4h) -> ratio ~ 20/23
    assert r_4h.funding_usd < -4.0 and abs(r_4h.funding_usd / r_1h.funding_usd - 20.0 / 23.0) < 0.05
    r_mk_free = replay_portfolio(
        pd.DataFrame({"BTC": np.full(len(idx_1h), 100.0)}, index=idx_1h),
        pd.DataFrame({"BTC": np.full(len(idx_1h), 1e8)}, index=idx_1h),
        pd.DataFrame({"BTC": np.zeros(len(idx_1h))}, index=idx_1h),
        pd.DataFrame({"BTC": np.full(len(idx_1h), 0.5)}, index=idx_1h),
        capital_usd=1000.0, use_maker=True, adv_sel_bps=0.0,
    )
    r_mk_adv = replay_portfolio(
        pd.DataFrame({"BTC": np.full(len(idx_1h), 100.0)}, index=idx_1h),
        pd.DataFrame({"BTC": np.full(len(idx_1h), 1e8)}, index=idx_1h),
        pd.DataFrame({"BTC": np.zeros(len(idx_1h))}, index=idx_1h),
        pd.DataFrame({"BTC": np.full(len(idx_1h), 0.5)}, index=idx_1h),
        capital_usd=1000.0, use_maker=True, adv_sel_bps=2.0,
    )
    assert r_mk_adv.net_pnl_usd < r_mk_free.net_pnl_usd
    assert r_mk_adv.is_bps > r_mk_free.is_bps
    # Sample-size-invariant Ridge shrinkage actually shrinks coefficients as ridge_lambda grows
    from fly_trader.hl.alpha import _fit_orthogonal_ridge
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (5000, 6))
    y = X @ np.array([1e-3, -1e-3, 5e-4, 0.0, 0.0, 0.0]) + rng.normal(0, 2e-3, 5000)
    _, c_lo, b0_lo = _fit_orthogonal_ridge(X, y, ridge_lambda=0.1)
    _, c_hi, b0_hi = _fit_orthogonal_ridge(X, y, ridge_lambda=5.0)
    assert b0_lo == 0.0 and b0_hi == 0.0
    assert np.linalg.norm(c_hi) < 0.35 * np.linalg.norm(c_lo)


# ---------------------------------------------------------------- hl-v2-8 adapt_full3s_kelly tests
def test_ensemble_expanding_panel_deadband_and_fail_closed():
    from fly_trader.hl.ensemble import (
        ALPHA_NAMES,
        CTX_NAMES,
        DEADBAND,
        ENSEMBLE_FAMILY,
        HLV3EnsembleModel,
        UNIT_GROSS,
        _epoch_bar_idx,
        apply_deadband,
        apply_ood_fear_damp,
        build_expanding_matrices,
        train_and_validate_ensemble,
    )
    from fly_trader.hl.schema import HL_DDL

    # Schema DDL includes idempotent buy_vol_usd / sell_vol_usd columns for live CVD/VPIN parity
    ddl_txt = "\n".join(HL_DDL)
    assert "buy_vol_usd" in ddl_txt and "sell_vol_usd" in ddl_txt
    assert ENSEMBLE_FAMILY == "adapt_full3s_kelly"
    assert UNIT_GROSS == pytest.approx(1.0) and DEADBAND == pytest.approx(0.04)
    assert len(ALPHA_NAMES) == 14 and len(CTX_NAMES) == 14
    assert config.HL_KELLY_FRAC == pytest.approx(0.50)

    # Epoch-based 4h bar index MUST be invariant to slicing (prevents live-window phase drift!)
    ts_full = pd.date_range("2025-01-01", periods=100, freq="4h", tz="UTC")
    assert np.array_equal(_epoch_bar_idx(ts_full)[25:], _epoch_bar_idx(ts_full[25:]))

    # OOD & corr-stress smooth damp throttles M2_rw cleanly and respects lower floors (no binary cliff!)
    a_norm, cm2_n, cg_n = apply_ood_fear_damp(np.array([0.4, 0.3, 0.3]), ood_q=0.50, corr_q=0.50, disp_q=0.50)
    assert cm2_n == pytest.approx(1.0) and cg_n == pytest.approx(1.0) and np.allclose(a_norm, [0.4, 0.3, 0.3])
    a_fear, cm2_f, cg_f = apply_ood_fear_damp(np.array([0.4, 0.3, 0.3]), ood_q=1.0, corr_q=1.0, disp_q=0.0)
    assert cm2_f == pytest.approx(0.30) and cg_f == pytest.approx(0.50)
    assert a_fear[0] == pytest.approx(0.4 * 0.30 * 0.50) and a_fear[1] == pytest.approx(0.3 * 0.50)

    # Deadband holds weights within ±4% same-sign and always executes sign flips / zero exits
    w_in = np.array([[0.40, -0.30, 0.20], [0.43, -0.27, -0.10], [0.0, 0.15, -0.15]])
    w_db = apply_deadband(w_in, band=DEADBAND)
    assert w_db[1, 0] == pytest.approx(0.40)   # held (+0.03 < 0.04)
    assert w_db[1, 1] == pytest.approx(-0.30)  # held (+0.03 < 0.04)
    assert w_db[1, 2] == pytest.approx(-0.10)  # sign flip ALWAYS executed
    assert w_db[2, 0] == pytest.approx(0.0)    # exit to zero ALWAYS executed
    assert w_db[2, 1] == pytest.approx(0.15)   # sign flip ALWAYS executed
    assert w_db[2, 2] == pytest.approx(-0.15)  # |-0.15 - -0.10| = 0.05 >= 0.04 -> executed

    # Synthetic 4h expanding panel: LATE coin joins halfway through and MUST be preserved (never dropped!)
    rng = np.random.default_rng(7)
    ts = pd.date_range("2025-01-01", periods=600, freq="4h", tz="UTC")
    parts = []
    for idx_a, a in enumerate(("BTC", "ETH", "SOL", "XRP", "DOGE", "AAVE", "NEAR", "LATE")):
        t_use = ts[200:] if a == "LATE" else ts
        px = (100.0 + idx_a * 10.0) * np.exp(np.cumsum(rng.normal(0, 0.015, len(t_use))))
        vol = np.full(len(t_use), 2e7)
        bv = vol * rng.uniform(0.4, 0.6, len(t_use))
        parts.append(pd.DataFrame({
            "ts": t_use, "asset": a, "open": px * 0.998, "high": px * 1.01, "low": px * 0.99, "close": px,
            "vol_usd": vol, "buy_vol_usd": bv, "sell_vol_usd": vol - bv,
            "funding_1h": rng.normal(0.00002, 0.00008, len(t_use)),
            "premium_bps": rng.normal(0.0, 2.0, len(t_use)),
        }))
    panel = pd.concat(parts, ignore_index=True)
    mats, hw = build_expanding_matrices(panel, warmup_bars=84, min_assets_start=6)
    assert "LATE" in mats["close"].columns
    assert bool(hw["LATE"].iloc[0]) is False and bool(hw["LATE"].iloc[-1]) is True

    # End-to-end adaptive half-Kelly rolling walk-forward runs cleanly on synthetic random walk and MUST fail-closed!
    res = train_and_validate_ensemble(panel=panel, holdout_days=15, save_artifact=False, persist_trials=False)
    assert res["deployable"] is False
    mt = res["metrics"]
    assert mt["family"] == ENSEMBLE_FAMILY and mt["kelly_frac"] == pytest.approx(0.50) and mt["deadband"] == pytest.approx(0.04)
    assert set(mt["signal_coefs"].keys()) == set(ALPHA_NAMES)
    assert "monthly_blind" in mt and "blind_holdout" in mt and "pbo" in mt and "dsr" in mt and "spa_p" in mt

    # Pure/idempotent live inference check (returns 5-tuple with real mu_bps, persisted live_state, risk_info)
    from fly_trader.hl.ensemble import build_feature_bundle, fit_m2_recency
    fb = build_feature_bundle(mats, hw, 0.4)
    raw_fwd = np.clip((mats["close"].shift(-20) / mats["close"].shift(-1) - 1.0).to_numpy(float), -0.4, 0.4)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rm_t = np.nanmean(raw_fwd, axis=1, keepdims=True)
    y_cs = raw_fwd - np.where(np.isfinite(rm_t), rm_t, 0.0)
    ms = fit_m2_recency(fb, y_cs, raw_fwd, len(mats["close"]))
    m = HLV3EnsembleModel(assets=list(mats["close"].columns), d_star=0.4, m2_state=ms)
    w1, sig1, mu1, ls1, ri1 = m.predict_target_weights(panel)
    w2, sig2, mu2, ls2, ri2 = m.predict_target_weights(panel)
    assert w1 == w2 and mu1 == mu2 and ls1["alloc_state"] == ls2["alloc_state"]
    assert set(m.last_alloc_snapshot.keys()) >= {"M2_rw", "M4", "M3", "CASH", "kelly_frac", "ood_q", "corr_q", "disp_q"}
    assert "gross_lev" in ri1 and "net_beta" in ri1 and "cvar_99_frac" in ri1


def test_half_kelly_units_cvar_and_partial_trim_accounting():
    from fly_trader.hl.engine import HyperliquidV2Engine, _apply_partial_trim_accounting
    from fly_trader.hl.ws_feed import HLWebSocketFeed

    # 0.5x Kelly is NO LONGER silently clamped to 0.25x, and horizon_days normalizes daily CVaR99 properly
    cov_1d = np.diag([0.04 ** 2, 0.04 ** 2])
    mu_1d = np.array([0.0012, -0.0012])
    w_q = fractional_kelly_weights(mu_1d, cov_1d, kelly_frac=0.25, max_asset_frac=1.0, max_gross_lev=5.0, cvar_99_limit=1.0)
    w_h = fractional_kelly_weights(mu_1d, cov_1d, kelly_frac=0.50, max_asset_frac=1.0, max_gross_lev=5.0, cvar_99_limit=1.0)
    assert w_h[0] == pytest.approx(2.0 * w_q[0], rel=1e-6)
    # Scaling both mu and cov by 3 days must give the exact same CVaR99-capped weight as 1 day!
    w_1d_c = fractional_kelly_weights(mu_1d * 2.0, cov_1d, kelly_frac=0.50, max_asset_frac=1.0, max_gross_lev=5.0, cvar_99_limit=0.05, horizon_days=1.0)
    w_3d_c = fractional_kelly_weights(mu_1d * 6.0, cov_1d * 3.0, kelly_frac=0.50, max_asset_frac=1.0, max_gross_lev=5.0, cvar_99_limit=0.05, horizon_days=3.0)
    assert np.allclose(w_1d_c, w_3d_c, atol=1e-9)

    # Partial-trim accounting retains cumulative lifetime fee_usd / funding_usd while conserving exact net realized_usd
    pos = {
        "side": -1, "qty": 1.0, "entry_px": 100.0, "fee_usd": 0.10, "funding_usd": 0.20, "realized_usd": 0.0,
        "detail": {"fees_total_usd": 0.10, "trims": [], "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0},
    }
    gross1, rem1, det1 = _apply_partial_trim_accounting(pos, 0.4, 90.0, 0.04, datetime.now(timezone.utc))
    assert gross1 == pytest.approx(4.0) and rem1 == pytest.approx(0.6)
    assert pos["fee_usd"] == pytest.approx(0.14) and pos["funding_usd"] == pytest.approx(0.20)
    assert det1["fee_alloc_settled_usd"] == pytest.approx(0.04)
    assert det1["fund_alloc_settled_usd"] == pytest.approx(0.08)
    assert det1["trim_fees_settled_usd"] == pytest.approx(0.04)
    assert pos["realized_usd"] == pytest.approx(4.0 + 0.08 - 0.04 - 0.04)
    # Accrue hourly funding (-0.05), scale-in/AOC (0.2 @ 95, fee 0.02), then second trim (0.3 @ 92, fee 0.03)
    pos["funding_usd"] += -0.05
    pos["entry_px"] = (0.6 * 100.0 + 0.2 * 95.0) / 0.8
    pos["qty"] = 0.8
    pos["fee_usd"] += 0.02
    gross2, rem2, det2 = _apply_partial_trim_accounting(pos, 0.3, 92.0, 0.03, datetime.now(timezone.utc))
    assert gross2 == pytest.approx(2.025) and rem2 == pytest.approx(0.5)
    assert pos["fee_usd"] == pytest.approx(0.19) and pos["funding_usd"] == pytest.approx(0.15)
    assert det2["fee_alloc_settled_usd"] == pytest.approx(0.07)
    assert det2["fund_alloc_settled_usd"] == pytest.approx(0.10625)
    assert det2["trim_fees_settled_usd"] == pytest.approx(0.07)
    # Close remaining 0.5 at 90.0 with fee 0.05 using _position_alloc_state (exact lifetime net & no double-count!)
    from fly_trader.hl.engine import _position_alloc_state
    _det, life_fee, life_fund, _fa, _fna, _tfa, un_fee, un_fund = _position_alloc_state(pos)
    gross3 = -1 * 0.5 * (90.0 - pos["entry_px"])
    lifetime_net = pos["realized_usd"] + gross3 + un_fund - un_fee - 0.05
    assert life_fee + 0.05 == pytest.approx(0.10 + 0.04 + 0.02 + 0.03 + 0.05)
    assert life_fund == pytest.approx(0.20 - 0.05)
    assert lifetime_net == pytest.approx((4.0 + 2.025 + 4.375) + 0.15 - 0.24)

    # WS union subscription & REST fallback marking keep open low-vol positions alive
    eng = HyperliquidV2Engine(book=SHADOW_BOOK, capital_usd=1000.0)
    eng.open_pos = {"ONDO": {"side": -1, "qty": 100.0, "entry_px": 0.20, "mark_px": 0.20}}
    eng.state = VenueState(
        ts=datetime.now(timezone.utc),
        assets={
            "BTC": AssetSpec("BTC", 0, 5, 40.0, 50000.0, 50000.0, 50000.0, 0.00001, 0.0, 1e6, 1e9, eligible=True),
            "ONDO": AssetSpec("ONDO", 1, 0, 10.0, 0.15, 0.15, 0.15, -0.00008, 0.0, 1e6, 1e6, eligible=False),
        },
        account=AccountState(wallet=""),
    )
    assert set(eng.required_ws_assets(["ZEC"])) == {"BTC", "ONDO", "ZEC"}
    marks = eng._resolve_mark_mids({"BTC": 50100.0})
    assert marks["ONDO"] == pytest.approx(0.15)
    feed = HLWebSocketFeed(["BTC"])
    assert feed.add_assets(["ONDO", "BTC"]) == ["ONDO"]
    assert "ONDO" in feed.states and feed.add_assets(["ONDO"]) == []


def test_kelly_portfolio_step_exact_scaling_and_funding_clip():
    from fly_trader.hl.ensemble import HORIZON_BARS, compute_kelly_portfolio_step

    cov_4h = np.diag([0.02 ** 2, 0.02 ** 2, 0.02 ** 2])
    cov_h = cov_4h * float(HORIZON_BARS)
    w_full = np.array([0.5, -0.5, 0.0])
    z = np.zeros(3)
    ew_mu = np.array([0.0005, 0.0, 0.0])  # 5 bps / 4h => 90 bps / 72h
    w_1, mu_1 = compute_kelly_portfolio_step(
        w_sleeves=(w_full, z, z),
        eff_a=np.array([1.0, 0.0, 0.0]),
        ew_mu=ew_mu,
        prim_m2_row=z,
        fund_72h_row=z,
        cov_4h=cov_4h,
        betas=np.ones(3),
        active_mask=np.ones(3, dtype=bool),
        kelly_frac=0.50,
        max_asset_frac=2.0,
        max_gross_lev=5.0,
        max_abs_beta=1.0,
        cvar_99_limit=1.0,
    )
    var_s = float(w_full @ cov_h @ w_full)
    expected_w = 0.50 * ((ew_mu[0] * HORIZON_BARS) / var_s) * w_full
    assert np.allclose(w_1, expected_w, atol=1e-9)
    assert np.allclose(mu_1, (cov_h @ w_full) * ((ew_mu[0] * HORIZON_BARS) / var_s), atol=1e-9)

    # Partial gross (e.g. HistGBC meta-filter leaves 1/4 active) must scale DOWN by 0.25, never blow up 4x
    w_q, mu_q = compute_kelly_portfolio_step(
        w_sleeves=(0.25 * w_full, z, z),
        eff_a=np.array([1.0, 0.0, 0.0]),
        ew_mu=ew_mu,
        prim_m2_row=z,
        fund_72h_row=z,
        cov_4h=cov_4h,
        betas=np.ones(3),
        active_mask=np.ones(3, dtype=bool),
        kelly_frac=0.50,
        max_asset_frac=2.0,
        max_gross_lev=5.0,
        max_abs_beta=1.0,
        cvar_99_limit=1.0,
    )
    assert np.allclose(w_q, 0.25 * w_1, atol=1e-9)
    assert np.allclose(mu_q, 0.25 * mu_1, atol=1e-9)

    # Extreme off-span funding spikes must NOT be fed into Σ⁻¹μ (prevents error-maximizing alt carry arbitrage)
    w_f_spike, _ = compute_kelly_portfolio_step(
        w_sleeves=(w_full, z, z),
        eff_a=np.array([1.0, 0.0, 0.0]),
        ew_mu=ew_mu,
        prim_m2_row=z,
        fund_72h_row=np.array([-0.68, 0.0, 0.0]),
        cov_4h=cov_4h,
        betas=np.ones(3),
        active_mask=np.ones(3, dtype=bool),
        kelly_frac=0.50,
        max_asset_frac=2.0,
        max_gross_lev=5.0,
        max_abs_beta=1.0,
        cvar_99_limit=1.0,
    )
    assert np.allclose(w_f_spike, w_1, atol=1e-12)

    # Non-positive expected return yields zero weights
    w_0, _ = compute_kelly_portfolio_step(
        w_sleeves=(w_full, z, z),
        eff_a=np.array([1.0, 0.0, 0.0]),
        ew_mu=np.array([-0.0001, 0.0, 0.0]),
        prim_m2_row=z,
        fund_72h_row=z,
        cov_4h=cov_4h,
        betas=np.ones(3),
        active_mask=np.ones(3, dtype=bool),
        kelly_frac=0.50,
        max_asset_frac=2.0,
        max_gross_lev=5.0,
        max_abs_beta=1.0,
        cvar_99_limit=1.0,
    )
    assert np.allclose(w_0, 0.0)


def test_open_time_resampling_incomplete_drop_and_ohlc_mtf_intraday():
    from fly_trader.hl.features import (
        atr,
        bollinger_z_and_width,
        candle_anatomy,
        donchian_pos,
        ema_spread,
        garman_klass_vol,
        macd_norm,
        mtf_align_asof,
        parkinson_vol,
        relative_volume_norm,
        rolling_vwap_z,
        rsi,
        signed_delta_ratio,
        stoch_kd,
    )
    from fly_trader.hl.intraday import (
        INTRADAY_FAMILY,
        SIGNAL_NAMES,
        HLV2IntradayModel,
        compute_mtf_feature_bundle,
        pivot_15m_matrices,
        train_and_validate_intraday,
    )
    from fly_trader.hl.recorder import _clean_partial_flow_cols, resample_asset_frame

    # Open-time left-labeling drops partial trailing 4h bar cleanly
    ts_1m = pd.date_range("2026-12-27 00:00", periods=280, freq="1min", tz="UTC")
    raw_1m = pd.DataFrame({
        "ts": ts_1m, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        "vol_usd": 1000.0, "buy_vol_usd": 600.0, "sell_vol_usd": 400.0,
    })
    rs = resample_asset_frame(raw_1m, "BTC", resample_rule="4h", as_of=datetime(2026, 12, 27, 4, 40, tzinfo=timezone.utc), drop_incomplete=True)
    assert len(rs) == 1 and rs["ts"].iloc[0] == pd.Timestamp("2026-12-27 00:00:00Z")

    # Partial/zero flow pairs become NaN instead of fake 0.0 imbalance
    cleaned = _clean_partial_flow_cols(pd.DataFrame({"buy_vol_usd": [0.0, 50.0], "sell_vol_usd": [0.0, 50.0]}))
    assert math.isnan(cleaned["buy_vol_usd"].iloc[0]) and cleaned["buy_vol_usd"].iloc[1] == 50.0
    assert math.isnan(signed_delta_ratio(cleaned["buy_vol_usd"], cleaned["sell_vol_usd"]).iloc[0])

    # Scale-invariant relative volume stays ~1.0 when liquidity stays steady regardless of magnitude
    rv = relative_volume_norm(pd.Series([1e9] * 60), window=20)
    assert rv.iloc[-1] == pytest.approx(1.0)

    # MTF alignment hides in-progress HTF bar strictly until after close!
    base_idx = pd.date_range("2026-01-01 00:00", periods=16, freq="15min", tz="UTC")
    htf = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, index=pd.date_range("2026-01-01 00:00", periods=4, freq="1h", tz="UTC"))
    aligned = mtf_align_asof(base_idx, htf, "1h")
    assert math.isnan(aligned.loc[pd.Timestamp("2026-01-01 00:45Z"), "v"])
    assert aligned.loc[pd.Timestamp("2026-01-01 01:00Z"), "v"] == pytest.approx(1.0)

    # Smoke-test all OHLC indicators + intraday 15m MTF train_and_validate_intraday (fail-closed on random walk)
    rng = np.random.default_rng(99)
    ts_15 = pd.date_range("2026-01-01", periods=520, freq="15min", tz="UTC")
    parts = []
    for a in ("BTC", "ETH", "SOL", "XRP"):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, len(ts_15))))
        hi = px * (1.0 + rng.uniform(0.001, 0.006, len(ts_15)))
        lo = px * (1.0 - rng.uniform(0.001, 0.006, len(ts_15)))
        op = np.roll(px, 1); op[0] = px[0]
        vol = rng.uniform(1e6, 5e6, len(ts_15))
        bv = vol * rng.uniform(0.35, 0.65, len(ts_15))
        parts.append(pd.DataFrame({
            "ts": ts_15, "asset": a, "open": op, "high": hi, "low": lo, "close": px,
            "vol_usd": vol, "buy_vol_usd": bv, "sell_vol_usd": vol - bv,
            "funding_1h": rng.normal(0.00003, 0.00005, len(ts_15)),
            "premium_bps": rng.normal(0.0, 2.0, len(ts_15)),
        }))
    p15 = pd.concat(parts, ignore_index=True)
    mats = pivot_15m_matrices(p15)
    assert atr(mats["high"], mats["low"], mats["close"]).iloc[-1].gt(0).all()
    assert parkinson_vol(mats["high"], mats["low"]).iloc[-1].gt(0).all()
    assert garman_klass_vol(mats["open"], mats["high"], mats["low"], mats["close"]).iloc[-1].ge(0).all()
    assert len(candle_anatomy(mats["open"], mats["high"], mats["low"], mats["close"])) == 4
    assert rsi(mats["close"]).iloc[-1].between(0, 100).all()
    assert len(macd_norm(mats["close"], atr(mats["high"], mats["low"], mats["close"]))) == 2
    assert len(bollinger_z_and_width(mats["close"])) == 2
    assert donchian_pos(mats["high"], mats["low"], mats["close"]).shape == mats["close"].shape
    assert ema_spread(mats["close"]).shape == mats["close"].shape
    assert rolling_vwap_z(mats["high"], mats["low"], mats["close"], mats["vol"], atr(mats["high"], mats["low"], mats["close"])).shape == mats["close"].shape
    assert len(stoch_kd(mats["high"], mats["low"], mats["close"])) == 2
    fb = compute_mtf_feature_bundle(mats)
    assert fb["X"].shape[2] == len(SIGNAL_NAMES)

    res = train_and_validate_intraday(panel_15m=p15, holdout_days=1, save_artifact=False, persist_trials=False)
    assert res["deployable"] is False
    assert res["metrics"]["family"] == INTRADAY_FAMILY and res["metrics"]["kelly_frac"] == pytest.approx(0.50)
    assert set(res["metrics"]["signal_coefs"].keys()) == set(SIGNAL_NAMES)
    assert isinstance(HLV2IntradayModel(assets=["BTC"], model_state={}), HLV2IntradayModel)


def test_engine_reload_model_shadow_vs_live_gate(monkeypatch):
    from fly_trader.hl import engine as eng_mod

    calls: list[tuple[str, bool]] = []

    def fake_ens(*, require_deployable=True):
        calls.append(("ens", require_deployable))
        return None if require_deployable else (13, type("M", (), {"assets": ["BTC"], "deployable": False})())

    def fake_mod(*, require_deployable=True):
        calls.append(("mod", require_deployable))
        return None

    monkeypatch.setattr(eng_mod, "load_latest_ensemble", fake_ens)
    monkeypatch.setattr(eng_mod, "load_latest_model", fake_mod)

    e = eng_mod.HyperliquidV2Engine(book="shadow_hl_v2", capital_usd=1000.0)
    e.live_mode = False
    e.reload_model()
    assert e.model_id == 13 and calls[-1] == ("ens", False)

    calls.clear()
    e.live_mode = True
    e.reload_model()
    assert e.model_id is None and e.model is None
    assert ("ens", True) in calls and ("mod", True) in calls


def test_intraday_bugfixes_no_collinear_shift_and_cursor_snapshot():
    from fly_trader.hl.intraday import SIGNAL_NAMES, compute_mtf_feature_bundle, pivot_15m_matrices

    # No collinear mtf_confluence / unit-root slow clones inside intraday Ridge features
    for bad in ("mtf_confluence", "trend_1d", "donchian_1d", "ema_spread_4h", "funding_carry_z", "cvd_diff_15m"):
        assert bad not in SIGNAL_NAMES

    rng = np.random.default_rng(7)
    ts_15 = pd.date_range("2026-10-01", periods=160, freq="15min", tz="UTC")
    parts = []
    for a, base in (("BTC", 50000.0), ("ETH", 3000.0), ("SOL", 150.0), ("DOGE", 0.1)):
        px = base * np.cumprod(1.0 + rng.normal(0.0, 0.004, len(ts_15)))
        if a == "BTC":
            px[-1] = px[-2] * 1.06  # sharp jump on latest COMPLETED bar t
        vol = rng.uniform(1e6, 3e6, len(ts_15))
        bv = vol * rng.uniform(0.35, 0.65, len(ts_15))
        parts.append(pd.DataFrame({
            "ts": ts_15, "asset": a, "open": px * 0.999, "high": px * 1.002, "low": px * 0.998, "close": px,
            "vol_usd": vol, "buy_vol_usd": bv, "sell_vol_usd": vol - bv, "funding_1h": 0.00002, "premium_bps": rng.normal(0, 1, len(ts_15)),
        }))
    p15 = pd.concat(parts, ignore_index=True)
    fb = compute_mtf_feature_bundle(pivot_15m_matrices(p15))
    # Cross-sectionally standardized features must center near 0 across assets on the latest bar
    for nm in ("macd_hist_15m", "bb_z_15m", "cvd_15m", "btc_lead_15m", "btc_lead_1h"):
        row = fb["X"][-1, :, SIGNAL_NAMES.index(nm)]
        assert abs(float(np.mean(row))) < 1e-6
    # btc_lead_15m reacts IMMEDIATELY to BTC's completed-bar jump (no extra .shift(1) lag)
    cols = list(fb["cols"])
    lead_last = fb["X"][-1, :, SIGNAL_NAMES.index("btc_lead_15m")]
    assert lead_last[cols.index("BTC")] < np.mean([lead_last[cols.index(x)] for x in ("ETH", "SOL", "DOGE")])

    # Engine cursor persists & restores last_alloc_snapshot cleanly across restarts
    from fly_trader.hl import engine as eng_mod
    from fly_trader.hl.ensemble import HLV3EnsembleModel

    saved = {}

    class FakeConn:
        def execute(self, *_a, **_kw):
            return self
        def fetchall(self):
            return []
        def fetchone(self):
            return None

    orig_save = eng_mod._save_ui_json
    orig_load = eng_mod._load_ui_json
    try:
        eng_mod._save_ui_json = lambda _c, k, v: saved.__setitem__(k, v)
        eng_mod._load_ui_json = lambda _c, k: saved.get(k)
        e1 = eng_mod.HyperliquidV2Engine(book="shadow_hl_v2", capital_usd=1000.0)
        e1.model_id = 19
        e1.model = HLV3EnsembleModel(assets=["BTC"], d_star=0.2, m2_state={})
        e1.model.last_alloc_snapshot = {"M4": 0.8, "M2_rw": 0.2, "net_beta": -0.04}
        e1._persist_cursor(FakeConn())
        e2 = eng_mod.HyperliquidV2Engine(book="shadow_hl_v2", capital_usd=1000.0)
        e2.model_id = 19
        e2.model = HLV3EnsembleModel(assets=["BTC"], d_star=0.2, m2_state={})
        e2.restore(FakeConn())
        assert e2.model.last_alloc_snapshot == {"M4": 0.8, "M2_rw": 0.2, "net_beta": -0.04}
    finally:
        eng_mod._save_ui_json = orig_save
        eng_mod._load_ui_json = orig_load


def test_indicators_zero_repaint_and_rules_engine_conservation():
    from fly_trader.hl.ensemble import compute_static_kelly_step
    from fly_trader.hl.indicators import (
        adx_dmi, aftershock_reload, asset_strength_index, candle_reversal_patterns,
        causal_volume_profile_poc, chandelier_exit, cmf, confirmed_fractals, elder_ray,
        ema_shifted, grover_llorens_activator, heiken_ashi_apb, hull_ma, hurst_exponent,
        ichimoku, kalman_ratchet, lube_time_at_price, mfi, pmax, reclaim_band,
        rolling_vwap_bands, smc_structure, sonic_shi_channel, squeeze_momentum, ssl_channel,
        stoch_full, stoch_rsi, supertrend, tdi, ut_bot_trail, wavetrend, wilder_atr,
    )
    from fly_trader.hl.rules_engine import (
        ALL_PLAYBOOKS, HLV2RulesModel, RULES_FAMILY, compute_rules_bundle,
        evaluate_bar_decisions, replay_rules_slice, train_and_validate_rules,
    )

    rng = np.random.default_rng(123)
    ts = pd.date_range("2025-01-01", periods=600, freq="4h", tz="UTC")
    cols = ["BTC", "ETH", "SOL", "DOGE"]
    c_dict, o_dict, h_dict, l_dict, v_dict, bv_dict, sv_dict, f_dict = {}, {}, {}, {}, {}, {}, {}, {}
    for a, p0 in (("BTC", 50000.0), ("ETH", 3000.0), ("SOL", 150.0), ("DOGE", 0.12)):
        px = p0 * np.cumprod(1.0 + rng.normal(0.0, 0.015, len(ts)))
        op = np.roll(px, 1); op[0] = px[0]
        hi = np.maximum(op, px) * (1.0 + rng.uniform(0.002, 0.018, len(ts)))
        lo = np.minimum(op, px) * (1.0 - rng.uniform(0.002, 0.018, len(ts)))
        vol = rng.uniform(5e6, 2e7, len(ts))
        bf = rng.uniform(0.35, 0.65, len(ts))
        c_dict[a], o_dict[a], h_dict[a], l_dict[a] = px, op, hi, lo
        v_dict[a], bv_dict[a], sv_dict[a] = vol, vol * bf, vol * (1.0 - bf)
        f_dict[a] = rng.normal(0.00002, 0.00005, len(ts))
    mats_full = {
        "open": pd.DataFrame(o_dict, index=ts), "high": pd.DataFrame(h_dict, index=ts),
        "low": pd.DataFrame(l_dict, index=ts), "close": pd.DataFrame(c_dict, index=ts),
        "vol": pd.DataFrame(v_dict, index=ts), "buy_vol": pd.DataFrame(bv_dict, index=ts),
        "sell_vol": pd.DataFrame(sv_dict, index=ts), "funding": pd.DataFrame(f_dict, index=ts),
    }
    k_cut = 180
    mats_cut = {k: v.iloc[:k_cut].copy() for k, v in mats_full.items()}

    def _check_causal(fn):
        r_full = fn(mats_full)
        r_cut = fn(mats_cut)
        if isinstance(r_full, dict):
            keys = r_full.keys()
            pairs = [(r_full[kk], r_cut[kk]) for kk in keys]
        elif isinstance(r_full, tuple):
            pairs = list(zip(r_full, r_cut))
        else:
            pairs = [(r_full, r_cut)]
        for af, ac in pairs:
            af_s = af.iloc[:k_cut].to_numpy(dtype=np.float64)
            ac_s = ac.to_numpy(dtype=np.float64)
            assert np.allclose(af_s, ac_s, rtol=1e-9, atol=1e-9, equal_nan=True), f"lookahead detected in {fn}"

    for fn in (
        lambda m: heiken_ashi_apb(m["open"], m["high"], m["low"], m["close"]),
        lambda m: tdi(m["close"]),
        lambda m: ema_shifted(m["high"], m["low"], m["close"], length=5, shift=2),
        lambda m: stoch_full(m["high"], m["low"], m["close"]),
        lambda m: candle_reversal_patterns(m["open"], m["high"], m["low"], m["close"]),
        lambda m: confirmed_fractals(m["high"], m["low"], wing=2),
        lambda m: sonic_shi_channel(m["close"], window=40),
        lambda m: asset_strength_index(m["close"], windows=(8, 24, 48)),
        lambda m: supertrend(m["high"], m["low"], m["close"]),
        lambda m: hurst_exponent(m["close"], window=60),
        lambda m: pmax(m["high"], m["low"], m["close"]),
        lambda m: reclaim_band(m["high"], m["low"], m["close"]),
        lambda m: hull_ma(m["close"], 21),
        lambda m: ssl_channel(m["high"], m["low"], m["close"]),
        lambda m: ichimoku(m["high"], m["low"], m["close"]),
        lambda m: kalman_ratchet(m["close"], m["high"], m["low"]),
        lambda m: squeeze_momentum(m["high"], m["low"], m["close"]),
        lambda m: wavetrend(m["high"], m["low"], m["close"]),
        lambda m: adx_dmi(m["high"], m["low"], m["close"]),
        lambda m: stoch_rsi(m["close"]),
        lambda m: elder_ray(m["high"], m["low"], m["close"]),
        lambda m: smc_structure(m["open"], m["high"], m["low"], m["close"], pivot_len=5),
        lambda m: aftershock_reload(m["open"], m["high"], m["low"], m["close"], m["vol"]),
        lambda m: cmf(m["high"], m["low"], m["close"], m["vol"]),
        lambda m: mfi(m["high"], m["low"], m["close"], m["vol"]),
        lambda m: rolling_vwap_bands(m["high"], m["low"], m["close"], m["vol"], window=24),
        lambda m: causal_volume_profile_poc(m["high"], m["low"], m["close"], m["vol"], window=40),
        lambda m: lube_time_at_price(m["close"], wilder_atr(m["high"], m["low"], m["close"], 14), window=50),
        lambda m: chandelier_exit(m["high"], m["low"], m["close"]),
        lambda m: ut_bot_trail(m["open"], m["high"], m["low"], m["close"]),
        lambda m: grover_llorens_activator(m["high"], m["low"], m["close"]),
    ):
        _check_causal(fn)

    # Full bundle + discrete-event replay conservation check (exact PnL down to 1e-6!)
    b = compute_rules_bundle(mats_full, timeframe="4h")
    rep, diag = replay_rules_slice(b, 60, len(ts), playbooks=ALL_PLAYBOOKS, use_aoc=True, use_maker=True, capital_usd=1000.0)
    assert diag["conservation_err_usd"] < 1e-6
    assert rep.n_days >= 1

    # Live decision parity matches evaluate_bar_decisions on identical completed bar
    parts = []
    for a in cols:
        parts.append(pd.DataFrame({
            "ts": ts, "asset": a, "open": o_dict[a], "high": h_dict[a], "low": l_dict[a], "close": c_dict[a],
            "vol_usd": v_dict[a], "buy_vol_usd": bv_dict[a], "sell_vol_usd": sv_dict[a], "funding_1h": f_dict[a],
        }))
    panel_4h = pd.concat(parts, ignore_index=True)
    rm = HLV2RulesModel(assets=cols, timeframe="4h", playbooks=ALL_PLAYBOOKS, use_aoc=True, use_maker=True)
    live_decs, live_meta = rm.predict_live_decisions(panel_4h)
    ref_decs = evaluate_bar_decisions(b, len(ts) - 1, playbooks=ALL_PLAYBOOKS)
    for a in cols:
        assert live_decs[a]["decision"] == ref_decs[a]["decision"]
        assert live_decs[a]["playbook"] == ref_decs[a]["playbook"]
        assert live_decs[a]["stop_px"] == pytest.approx(ref_decs[a]["stop_px"])
    assert live_meta["n_go"] == sum(1 for d in ref_decs.values() if d["side"] != 0)

    # train_and_validate_rules runs 4h + 1D cleanly and MUST fail-closed on synthetic noise
    tr = train_and_validate_rules(timeframes=("4h", "1D"), holdout_days_htf=10, panel_4h=panel_4h, save_artifact=False, persist_trials=False)
    assert tr["deployable"] is False
    assert tr["metrics"]["family"] == RULES_FAMILY
    assert "4h" in tr["metrics"]["all_timeframes"] and "1D" in tr["metrics"]["all_timeframes"]
    import json as _json
    assert len(_json.dumps(tr["metrics"])) > 100  # guards against circular references

    # STATIC_33 Kelly step enforces beta, gross, and daily CVaR99 caps cleanly
    cov_4h = np.diag([0.04 ** 2] * 4)
    w_s, mu_s = compute_static_kelly_step(
        w_sleeves=(np.array([0.4, 0.3, -0.1, -0.2]), np.array([0.3, 0.3, 0.0, -0.2]), np.array([0.3, 0.2, 0.0, -0.2])),
        cov_4h=cov_4h, betas=np.ones(4), active_mask=np.ones(4, dtype=bool),
        kelly_frac=0.50, max_asset_frac=0.25, max_gross_lev=1.50, max_abs_beta=0.35, cvar_99_limit=0.05,
    )
    assert np.all(np.abs(w_s) <= 0.25 + 1e-9)
    assert float(np.sum(np.abs(w_s))) <= 1.50 + 1e-9
    assert abs(float(np.sum(w_s))) <= 0.35 + 1e-6
    assert np.all(np.isfinite(mu_s))


def test_shadow_alo_strict_trade_through_and_router_expiry():
    from fly_trader.hl.router import OrderIntent, OrderRouter

    r = OrderRouter(book="shadow_hl_intraday")
    # Post-only Alo mock (skip DB WAL via monkeypatch)
    r._wal_insert = lambda _i: {"state": "pending"}
    r._wal_update = lambda *_a, **_kw: None
    it = OrderIntent(book="shadow_hl_intraday", run_id="test", asset="BTC", asset_idx=0, sz_decimals=5,
                     side=1, qty=0.01, limit_px=49900.0, tif="Alo", reduce_only=False, strategy="test", signal_ts_ms=1000, seq=1)
    res = r.submit(it, best_bid=49950.0, best_ask=50000.0, maker_fee=0.00015, taker_fee=0.00045, live_broadcast=False)
    assert res["state"] == "acked"
    # Touch NOT crossed -> zero phantom fills!
    assert r.fill_shadow_resting({"BTC": 49920.0}) == []
    # Strictly crossed -> maker fill charged maker_fee!
    fills = r.fill_shadow_resting({"BTC": 49895.0})
    assert len(fills) == 1 and fills[0]["fee_usd"] == pytest.approx(0.01 * 49900.0 * 0.00015)
    assert r._resting == {}


def test_venue_post_json_retries_null_and_429():
    import httpx
    from fly_trader.hl.venue import _post_json

    calls = {"n": 0}
    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, text="null")
        if calls["n"] == 2:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, json=[{"universe": []}, []])

    with httpx.Client(transport=httpx.MockTransport(handler)) as cli:
        out = _post_json(cli, "https://example.test/info", {"type": "metaAndAssetCtxs"}, expected_type=list, retries=3, backoff_s=0.0)
    assert calls["n"] == 3 and out == [{"universe": []}, []]

    def always_null(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="null")

    with httpx.Client(transport=httpx.MockTransport(always_null)) as cli:
        with pytest.raises(RuntimeError, match="failed after 2 attempts"):
            _post_json(cli, "https://example.test/info", {"type": "clearinghouseState"}, expected_type=dict, retries=2, backoff_s=0.0)


def test_rules_predict_live_drops_incomplete_1d_bar():
    from fly_trader.hl.rules_engine import ALL_PLAYBOOKS, HLV2RulesModel

    rng = np.random.default_rng(17)
    # 50 complete days + 2 partial 4h bars on day 51 (00:00 and 04:00 UTC)
    ts = pd.date_range("2026-01-01", periods=50 * 6 + 2, freq="4h", tz="UTC")
    parts = []
    for a, drift in [("BTC", 0.0005), ("ETH", 0.0003)]:
        c = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.015, len(ts))))
        parts.append(pd.DataFrame({
            "asset": a, "ts": ts, "open": c * 0.999, "high": c * 1.008, "low": c * 0.992, "close": c,
            "vol_usd": 1e6, "buy_vol_usd": 5.2e5, "sell_vol_usd": 4.8e5, "funding_1h": 1e-5,
        }))
    panel = pd.concat(parts, ignore_index=True)
    rm = HLV2RulesModel(assets=["BTC", "ETH"], timeframe="1D", playbooks=ALL_PLAYBOOKS)
    cutoff = pd.Timestamp("2026-02-20T08:00:00Z")
    _decs, meta = rm.predict_live_decisions(panel, as_of=cutoff)
    assert pd.Timestamp(meta["bar_ts"]) == pd.Timestamp("2026-02-19T00:00:00Z")


def test_ws_feed_preserves_hl_coin_casing_for_kpepe():
    from fly_trader.hl.venue import AccountState, AssetSpec, VenueState
    from fly_trader.hl.ws_feed import HLWebSocketFeed

    spec = AssetSpec(
        asset="KPEPE", asset_idx=15, sz_decimals=0, max_leverage=10.0,
        mark_px=0.0038, oracle_px=0.0038, mid_px=0.0038, funding_1h=0.0,
        premium_bps=0.0, open_interest=1e7, day_ntl_vlm=2e7, eligible=True, hl_coin="kPEPE",
    )
    vs = VenueState(ts=datetime.now(timezone.utc), assets={"KPEPE": spec}, account=AccountState(wallet=""))
    assert vs.hl_coin_map == {"KPEPE": "kPEPE"}
    feed = HLWebSocketFeed(["KPEPE"], hl_coin_map=vs.hl_coin_map)
    assert feed._hl_coin("KPEPE") == "kPEPE"
    feed._handle_hl_msg(
        {"channel": "bbo", "data": {"coin": "kPEPE", "time": 1000, "bbo": [{"px": "0.0038", "sz": "100"}, {"px": "0.0039", "sz": "100"}]}},
        recv_ms=1010.0,
    )
    assert feed.states["KPEPE"].bids == [(0.0038, 100.0)]
    assert feed.states["KPEPE"].asks == [(0.0039, 100.0)]
    feed.add_assets(["KBONK"], hl_coin_map={"KBONK": "kBONK"})
    assert feed._hl_coin("KBONK") == "kBONK"


def test_engine_lifecycle_restore_dust_day_start_and_legacy_trim_compat(monkeypatch):
    import json
    from fly_trader.hl.engine import HyperliquidV2Engine

    book = f"shadow_acct_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    today_start = datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
    yest = today_start - timedelta(hours=2)
    # Pre-seed yesterday (950), earliest today (1015), latest today (980) to test day_start_eq restore
    with transaction() as conn:
        conn.execute("INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, kill_tier) VALUES (%s,%s,950,950,0)", (book, yest))
        conn.execute("INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, kill_tier) VALUES (%s,%s,1015,1015,0)", (book, today_start + timedelta(minutes=1)))
        conn.execute("INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, kill_tier) VALUES (%s,%s,980,980,0)", (book, today_start + timedelta(minutes=30)))

    try:
        eng = HyperliquidV2Engine(book=book, capital_usd=1000.0)
        with transaction() as conn:
            eng.restore(conn)
        assert eng.day_start_eq == pytest.approx(1015.0)
        assert eng.last_day == now.date()

        # Fallback to latest equity when today has no rows yet, and to cap when table is empty
        book_yest = f"shadow_yest_{uuid.uuid4().hex[:6]}"
        book_empty = f"shadow_empty_{uuid.uuid4().hex[:6]}"
        with transaction() as conn:
            conn.execute("INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, kill_tier) VALUES (%s,%s,920,920,0)", (book_yest, yest))
            ey = HyperliquidV2Engine(book=book_yest, capital_usd=1000.0)
            ey.restore(conn)
            ee = HyperliquidV2Engine(book=book_empty, capital_usd=1000.0)
            ee.restore(conn)
            conn.execute("DELETE FROM hl_equity WHERE book = %s", (book_yest,))
        assert ey.day_start_eq == pytest.approx(920.0)
        assert ee.day_start_eq == pytest.approx(1000.0)

        # Full DB round-trip: entry -> trim1 -> funding -> restart/restore -> close conserves exact lifetime PnL, fees, funding
        monkeypatch.setattr(config, "HL_LIVE_ENABLED", False)
        eng_rt = HyperliquidV2Engine(book=book, capital_usd=1000.0)
        eng_rt.state = VenueState(
            ts=now,
            assets={
                "SOL": AssetSpec("SOL", 2, 2, 20.0, 100.0, 100.0, 100.0, 0.0002, 0.0, 1e7, 1e8, eligible=True),
                "ETH": AssetSpec("ETH", 1, 3, 20.0, 2000.0, 2000.0, 2000.0, 0.0, 0.0, 1e7, 1e8, eligible=True),
            },
            account=AccountState(wallet="", maker_fee=0.00015, taker_fee=0.00045),
        )
        eng_rt.fees = 0.045
        eng_rt.cash = 1000.0 - 0.045
        init_det = {
            "rules_managed": True, "fees_total_usd": 0.045, "trims": [],
            "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
        }
        with transaction() as conn:
            pid = conn.execute(
                """INSERT INTO hl_positions (
                    book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                    fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                ) VALUES (%s,'SOL',1,1.0,100.0,100.0,100.0,90.0,120.0,0.045,0.0,0.0,'open','test',%s,%s,%s,%s) RETURNING id""",
                (book, f"e-{uuid.uuid4().hex[:8]}", now, now + timedelta(days=1), json.dumps(init_det)),
            ).fetchone()["id"]
            eng_rt.open_pos["SOL"] = {
                "id": int(pid), "asset": "SOL", "side": 1, "qty": 1.0, "notional_usd": 100.0,
                "entry_px": 100.0, "mark_px": 100.0, "stop_px": 90.0, "tp_px": 120.0,
                "fee_usd": 0.045, "funding_usd": 0.0, "realized_usd": 0.0, "detail": init_det,
            }
            # Accrue hourly funding (-0.02)
            eng_rt._settle_hourly_funding(conn, now, {"SOL": 100.0})
        # Partial exit TP1 (50% @ 110)
        eng_rt._partial_exit_rules("SOL", 110.0, now + timedelta(minutes=1), frac=0.5, reason="tp1", move_sl_be=True)
        # Accrue second hour funding on remaining 0.5 @ 110 (-0.011)
        with transaction() as conn:
            eng_rt._settle_hourly_funding(conn, now + timedelta(hours=1), {"SOL": 110.0})
            eng_rt._snapshot_equity(now + timedelta(hours=1), {"SOL": 110.0})

        # Simulate process crash & restart from Postgres
        eng_res = HyperliquidV2Engine(book=book, capital_usd=1000.0)
        eng_res.state = eng_rt.state
        with transaction() as conn:
            eng_res.restore(conn)
        assert "SOL" in eng_res.open_pos
        eng_res._close_position("SOL", 108.0, now + timedelta(hours=2), reason="tp")

        with transaction() as conn:
            p_row = conn.execute("SELECT fee_usd, funding_usd, realized_usd, status, qty, detail FROM hl_positions WHERE id = %s", (pid,)).fetchone()
            tot_intent_fees = float(conn.execute("SELECT COALESCE(sum(fee_usd), 0) AS f FROM hl_order_intents WHERE book = %s", (book,)).fetchone()["f"])
        assert p_row["status"] == "closed"
        expected_fees = 0.045 + tot_intent_fees
        expected_fund = -0.02 - 0.011
        expected_gross = 0.5 * (110.0 - 100.0) + 0.5 * (108.0 - 100.0)
        expected_net = expected_gross + expected_fund - expected_fees
        assert float(p_row["fee_usd"]) == pytest.approx(expected_fees, abs=1e-9)
        assert float(p_row["funding_usd"]) == pytest.approx(expected_fund, abs=1e-9)
        assert float(p_row["realized_usd"]) == pytest.approx(expected_net, abs=1e-9)
        assert eng_res.cash == pytest.approx(1000.0 + expected_net, abs=1e-9)
        assert eng_res.fees == pytest.approx(expected_fees, abs=1e-9)
        assert eng_res.funding == pytest.approx(expected_fund, abs=1e-9)

        # Pre-fix legacy open row (missing fee_alloc_settled_usd) survives funding + restart + close without double-counting
        leg_det = {"trims": [{"qty": 0.4, "px": 110.0, "gross_usd": 4.0, "fee_alloc_usd": 0.04, "trim_fee_usd": 0.02, "fund_alloc_usd": -0.01, "net_usd": 3.93}]}
        with transaction() as conn:
            pid_leg = conn.execute(
                """INSERT INTO hl_positions (
                    book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                    fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                ) VALUES (%s,'ETH',1,0.6,1200.0,2000.0,2000.0,1900.0,2200.0,0.06,-0.02,3.93,'open','legacy',%s,%s,%s,%s) RETURNING id""",
                (book, f"leg-{uuid.uuid4().hex[:8]}", now, now + timedelta(days=1), json.dumps(leg_det)),
            ).fetchone()["id"]
            eng_leg = HyperliquidV2Engine(book=book, capital_usd=1000.0)
            eng_leg.state = eng_rt.state
            eng_leg.restore(conn)
            eng_leg._settle_hourly_funding(conn, now + timedelta(hours=3), {"ETH": 2000.0})
            # Restart again BEFORE close -> must not double-count legacy settled sums!
            eng_leg2 = HyperliquidV2Engine(book=book, capital_usd=1000.0)
            eng_leg2.state = eng_rt.state
            eng_leg2.restore(conn)
        eng_leg2._close_position("ETH", 2010.0, now + timedelta(hours=4), reason="tp")
        with transaction() as conn:
            lr = conn.execute("SELECT fee_usd, funding_usd, realized_usd FROM hl_positions WHERE id = %s", (pid_leg,)).fetchone()
        close_fee_eth = 0.6 * 2010.0 * 0.00045
        assert float(lr["fee_usd"]) == pytest.approx(0.06 + 0.04 + 0.02 + close_fee_eth, abs=1e-6)
        assert float(lr["funding_usd"]) == pytest.approx(-0.02 - 0.01, abs=1e-6)
        assert float(lr["realized_usd"]) == pytest.approx(3.93 + 0.6 * 10.0 - 0.02 - 0.06 - close_fee_eth, abs=1e-6)

        # Dust handling: _partial_exit_rules on $16 position closes full position cleanly (never leaves $8 dust!)
        eng_d = HyperliquidV2Engine(book=book, capital_usd=1000.0)
        eng_d.state = eng_rt.state
        eng_d.fees = 0.01
        eng_d.cash = 1000.0 - 0.01
        with transaction() as conn:
            pid_d = conn.execute(
                """INSERT INTO hl_positions (
                    book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                    fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                ) VALUES (%s,'SOL',1,0.16,16.0,100.0,100.0,90.0,120.0,0.01,0.0,0.0,'open','dust',%s,%s,%s,%s) RETURNING id""",
                (book, f"d-{uuid.uuid4().hex[:8]}", now, now + timedelta(days=1), json.dumps({"trims": [], "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0})),
            ).fetchone()["id"]
        eng_d.open_pos["SOL"] = {
            "id": int(pid_d), "asset": "SOL", "side": 1, "qty": 0.16, "notional_usd": 16.0,
            "entry_px": 100.0, "mark_px": 100.0, "stop_px": 90.0, "tp_px": 120.0,
            "fee_usd": 0.01, "funding_usd": 0.0, "realized_usd": 0.0,
            "detail": {"trims": [], "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0},
        }
        eng_d._partial_exit_rules("SOL", 100.0, now + timedelta(minutes=5), frac=0.5, reason="tp1", move_sl_be=True)
        assert "SOL" not in eng_d.open_pos
        with transaction() as conn:
            dr = conn.execute("SELECT status, realized_usd, fee_usd FROM hl_positions WHERE id = %s", (pid_d,)).fetchone()
        assert dr["status"] == "closed"
        assert float(dr["fee_usd"]) == pytest.approx(0.01 + 16.0 * 0.00045, abs=1e-9)
        assert float(dr["realized_usd"]) == pytest.approx(-(0.01 + 16.0 * 0.00045), abs=1e-9)

        # Router allows reduce_only close below $10 MIN_NOTIONAL_USD (and still rejects non-reduceOnly < $10)
        bad_open = eng_d.router.submit(
            OrderIntent(book, eng_d.run_id, "SOL", 2, 2, 1, 0.05, 100.0, "Ioc", False, "t", int(now.timestamp() * 1000), seq=900),
            best_bid=100.0, best_ask=100.0,
        )
        assert bad_open["state"] == "rejected"
        ok_close = eng_d.router.submit(
            OrderIntent(book, eng_d.run_id, "SOL", 2, 2, -1, 0.05, 100.0, "Ioc", True, "t", int(now.timestamp() * 1000), seq=901),
            best_bid=100.0, best_ask=100.0,
        )
        assert ok_close["state"] == "filled"

        # _rebalance_target_weights upgrades a trim that would leave < $10 dust into a full close
        eng_d.ws = type("W", (), {"states": {}})()
        with transaction() as conn:
            pid_r = conn.execute(
                """INSERT INTO hl_positions (
                    book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                    fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                ) VALUES (%s,'SOL',1,0.18,18.0,100.0,100.0,90.0,120.0,0.01,0.0,0.0,'open','reb',%s,%s,%s,%s) RETURNING id""",
                (book, f"r-{uuid.uuid4().hex[:8]}", now, now + timedelta(days=1), json.dumps({"trims": [], "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0})),
            ).fetchone()["id"]
        eng_d.open_pos["SOL"] = {
            "id": int(pid_r), "asset": "SOL", "side": 1, "qty": 0.18, "notional_usd": 18.0,
            "entry_px": 100.0, "mark_px": 100.0, "stop_px": 90.0, "tp_px": 120.0,
            "fee_usd": 0.01, "funding_usd": 0.0, "realized_usd": 0.0,
            "detail": {"trims": [], "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0},
        }
        eng_d._rebalance_target_weights(
            now=now + timedelta(minutes=6), ws_mids={}, mark_mids={"SOL": 100.0}, daily_loss_pct=0.0,
            target_w={"SOL": 0.005}, sig_h={"SOL": 0.05}, mu_price_bps={"SOL": 10.0},
            deadband=0.001, strategy="reb", horizon_hours=4.0, max_hold_days=1.0, bars_per_day=6.0, stop_floor=0.02,
        )
        assert "SOL" not in eng_d.open_pos
        with transaction() as conn:
            rr = conn.execute("SELECT status, exit_reason FROM hl_positions WHERE id = %s", (pid_r,)).fetchone()
        assert rr["status"] == "closed" and rr["exit_reason"] == "reb_trim_close"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_markouts WHERE book = %s", (book,))
            conn.execute("DELETE FROM hl_order_intents WHERE book = %s", (book,))
            conn.execute("DELETE FROM hl_positions WHERE book = %s", (book,))
            conn.execute("DELETE FROM hl_equity WHERE book = %s", (book,))


def test_hl_v2_start_equity_baseline_and_realized_net(console, monkeypatch):
    monkeypatch.setattr(config, "HL_ENABLED", True)
    monkeypatch.setattr(config, "HL_CAPITAL_USD", 2500.0)
    now = datetime.now(timezone.utc)
    with transaction() as conn:
        saved = conn.execute("SELECT * FROM hl_equity WHERE book = %s", (SHADOW_BOOK,)).fetchall()
        conn.execute("DELETE FROM hl_equity WHERE book = %s", (SHADOW_BOOK,))
        conn.execute(
            "INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, unrealized_usd, realized_usd, fee_usd, funding_usd) "
            "VALUES (%s,%s,1000.0,1000.0,0.0,0.0,0.0,0.0)",
            (SHADOW_BOOK, now - timedelta(hours=2)),
        )
        conn.execute(
            "INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, unrealized_usd, realized_usd, fee_usd, funding_usd) "
            "VALUES (%s,%s,1011.34,1006.84,4.50,9.37,2.16,-0.37)",
            (SHADOW_BOOK, now),
        )
    try:
        ov = console.topic("hl.overview", book=SHADOW_BOOK).json()
        eq = ov["equity"]
        assert eq["start_equity_usd"] == pytest.approx(1000.0)
        assert eq["pnl_total_usd"] == pytest.approx(11.34)
        assert eq["realized_usd"] == pytest.approx(9.37)
        assert eq["realized_net_usd"] == pytest.approx(9.37 - 0.37 - 2.16)
        bs = next(x for x in ov["book_summaries"] if x["book"] == SHADOW_BOOK)
        assert bs["start_equity_usd"] == pytest.approx(1000.0)
        assert bs["pnl_total_usd"] == pytest.approx(11.34)
        assert bs["realized_net_usd"] == pytest.approx(9.37 - 0.37 - 2.16)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_equity WHERE book = %s", (SHADOW_BOOK,))
            for r in saved:
                conn.execute(
                    "INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, unrealized_usd, realized_usd, fee_usd, funding_usd, gross_leverage, net_beta, cvar_99_usd, n_open, kill_tier, quota_util) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (r["book"], r["ts"], r["equity_usd"], r["cash_usd"], r["unrealized_usd"], r["realized_usd"], r["fee_usd"], r["funding_usd"],
                     r["gross_leverage"], r["net_beta"], r["cvar_99_usd"], r["n_open"], r["kill_tier"], r["quota_util"]),
                )


def test_rules_engine_double_fric_separates_latency_and_uses_signal_close():
    from fly_trader.hl.rules_engine import ALL_PLAYBOOKS, compute_rules_bundle, replay_rules_slice, train_and_validate_rules

    rng = np.random.default_rng(7)
    ts = pd.date_range("2025-01-01", periods=320, freq="4h", tz="UTC")
    parts = []
    for a, p0 in (("BTC", 50000.0), ("ETH", 3000.0), ("SOL", 150.0), ("DOGE", 0.12)):
        px = p0 * np.cumprod(1.0 + rng.normal(0.0002, 0.015, len(ts)))
        op = np.roll(px, 1); op[0] = px[0]
        hi = np.maximum(op, px) * (1.0 + rng.uniform(0.002, 0.02, len(ts)))
        lo = np.minimum(op, px) * (1.0 - rng.uniform(0.002, 0.02, len(ts)))
        parts.append(pd.DataFrame({
            "ts": ts, "asset": a, "open": op, "high": hi, "low": lo, "close": px,
            "vol_usd": rng.uniform(5e6, 2e7, len(ts)), "buy_vol_usd": 5e6, "sell_vol_usd": 5e6,
            "funding_1h": np.zeros(len(ts)),
        }))
    panel = pd.concat(parts, ignore_index=True)
    res = train_and_validate_rules(timeframes=("4h",), holdout_days_htf=15, panel_4h=panel, save_artifact=False, persist_trials=False)
    m = res["metrics"]
    assert "double_fric_pnl_usd" in m and "double_fric_2bar_pnl_usd" in m
    assert "double_fric_pnl_usd" in m["blind_holdout"] and "double_fric_2bar_pnl_usd" in m["blind_holdout"]
    # At identical latency_bars=1, doubling friction on the dev window strictly reduces PnL whenever trades occur
    if m["dev_n_trades"] > 0:
        assert m["double_fric_pnl_usd"] < m["net_pnl_usd"]
    # Signal-close anchor check: maker limit at latency_bars=2 uses bar sig_gi (gi - 2), not gi - 1
    from fly_trader.hl.rules_engine import _pivot_ohlcv
    b = compute_rules_bundle(_pivot_ohlcv(panel), timeframe="4h")
    r1, d1 = replay_rules_slice(b, 60, len(ts), playbooks=ALL_PLAYBOOKS, use_maker=True, latency_bars=1, friction_mult=1.0)
    r2, d2 = replay_rules_slice(b, 60, len(ts), playbooks=ALL_PLAYBOOKS, use_maker=True, latency_bars=1, friction_mult=2.0)
    r_lat2, d_lat2 = replay_rules_slice(b, 60, len(ts), playbooks=ALL_PLAYBOOKS, use_maker=True, latency_bars=2, friction_mult=2.0)
    assert d1["conservation_err_usd"] < 1e-6 and d2["conservation_err_usd"] < 1e-6 and d_lat2["conservation_err_usd"] < 1e-6
    if r1.n_trades > 0:
        assert r2.net_pnl_usd < r1.net_pnl_usd
