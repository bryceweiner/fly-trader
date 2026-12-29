"""Synthetic unit & parity tests for:
  1. Causal Solana PumpFun farm-detection features (FlowWindow.farm_features == mature_farm_flags_for_rows).
  2. Single shared predicate is_pump_farm (boundaries, NaN/None/inf safety, sparse-window guards).
  3. Symmetric opt-in gating via config.SOL_FARM_GUARD in selector.data_version, selector.in_universe,
     and MinuteEngine (including restart-safe first_resq seeding from pump_minutes).
  4. Shared on-chain USD conversion helpers (evm/prices.usd_from_native, stable_native_px) and
     ON CONFLICT persistence in both evm/prices.scan_asset and rh/prices.scan_asset.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fly_trader import config, markets
from fly_trader.db.connection import transaction
from fly_trader.evm import prices as evm_prices
from fly_trader.rh import prices as rh_prices
from fly_trader.train import decisions, flow, selector

T0 = 1_800_000_000.0
SYNTH_MINT = "11111111111111111111111111111111pump"


def test_farm_features_empty_sparse_and_unit_scale():
    fw = flow.FlowWindow(unit_scale=1.0)
    empty = fw.farm_features(T0)
    assert empty["buy_cnt_sh_15m"] == 0.5 and empty["buy_cnt_sh_1h"] == 0.5
    assert empty["avg_buy_sol_15m"] == 0.0 and empty["cadence_cv_15m"] == 1.0
    assert empty["pos_bar_sh_1h"] == 0.5 and empty["n_trades_1h"] == 0.0 and empty["n_bars_1h"] == 0.0

    # Metronomic buy-only drip: 1 buy of 0.05 SOL every minute for 20 minutes, strictly rising price
    for i in range(20):
        fw.append(T0 + i * 60.0, 0.05, 0.0, 1, 0.0, 0.0, 0.0, 0.0, None,
                  price=1e-4 * (1.0 + 0.001 * i), resq=2500.0, n_buys=1.0, n_sells=0.0)
    f = fw.farm_features(T0 + 19 * 60.0)
    assert f["buy_cnt_sh_15m"] == pytest.approx(1.0)
    assert f["buy_cnt_sh_1h"] == pytest.approx(1.0)
    assert f["avg_buy_sol_15m"] == pytest.approx(0.05)
    assert f["cadence_cv_15m"] == pytest.approx(0.0, abs=1e-9)
    assert f["pos_bar_sh_1h"] == pytest.approx(19.0 / 20.0)
    assert f["n_trades_1h"] == pytest.approx(20.0)
    assert f["n_bars_1h"] == pytest.approx(20.0)

    # Unit scaling: RH/ELY native values multiplied by unit_scale = 1/k match SOL-eq.
    fw_evm = flow.FlowWindow(unit_scale=2.0)
    fw_evm.append(T0, 0.05, 0.0, 1, 0.0, 0.0, 0.0, 0.0, None, price=1.0, resq=100.0, n_buys=1.0, n_sells=0.0)
    assert fw_evm.farm_features(T0)["avg_buy_sol_15m"] == pytest.approx(0.10)


def test_is_pump_farm_triggers_boundaries_and_nan_safety():
    # Missing / NaN / inf inputs fail neutral (never raise, never falsely trigger)
    assert flow.is_pump_farm(resq=None, age_h=float("nan"), rq_first=float("inf"),
                             wash_share_15m=float("nan"), buy_cnt_sh_1h=None,
                             avg_buy_sol_15m=None, pos_bar_sh_1h=None, n_trades_1h=None, n_bars_1h=None) == (False, None)
    # Trigger 1: self_pump_young
    assert flow.is_pump_farm(resq=500.0, age_h=167.9, rq_first=500.0) == (True, "self_pump_young")
    assert flow.is_pump_farm(resq=500.0, age_h=168.0, rq_first=500.0) == (False, None)
    assert flow.is_pump_farm(resq=500.0, age_h=None, rq_first=5000.0) == (False, None)
    # Trigger 2: drip_buy (requires resq >= 200 and n_trades_1h >= 15)
    assert flow.is_pump_farm(resq=200.0, buy_cnt_sh_1h=0.85, avg_buy_sol_15m=0.25, n_trades_1h=15) == (True, "drip_buy")
    assert flow.is_pump_farm(resq=199.9, buy_cnt_sh_1h=0.99, avg_buy_sol_15m=0.05, n_trades_1h=100) == (False, None)
    assert flow.is_pump_farm(resq=2000.0, buy_cnt_sh_1h=0.99, avg_buy_sol_15m=0.05, n_trades_1h=14) == (False, None)
    # Trigger 3: wash_grind_young
    assert flow.is_pump_farm(resq=500.0, age_h=24.0, wash_share_15m=0.30) == (True, "wash_grind_young")
    assert flow.is_pump_farm(resq=499.9, age_h=24.0, wash_share_15m=0.90) == (False, None)
    # Trigger 4: monotonic_grind_500 (requires n_bars_1h >= 10)
    assert flow.is_pump_farm(resq=500.0, pos_bar_sh_1h=0.90, n_bars_1h=10) == (True, "monotonic_grind_500")
    assert flow.is_pump_farm(resq=500.0, pos_bar_sh_1h=1.00, n_bars_1h=9) == (False, None)


def test_offline_mature_flags_match_live_flow_window(tmp_path):
    """Exact parity across midnight boundary between FlowWindow.farm_features and mature_farm_flags_for_rows."""
    mday = tmp_path / "mature"
    mday.mkdir()
    base = datetime(2026, 9, 10, 23, 45, tzinfo=timezone.utc)
    rows_d1, rows_d2 = [], []
    fw = flow.FlowWindow()
    for i in range(40):
        ts_dt = datetime.fromtimestamp(base.timestamp() + i * 60.0, timezone.utc)
        nb, ns = 2, (0 if i % 4 else 1)
        bs, ss = 0.08 * nb, 0.04 * ns
        ws = 0.0
        px = 1e-4 * (1.0 + 0.002 * i)
        rq = 250.0
        rec = {"mint": SYNTH_MINT, "ts": ts_dt, "n_buys": nb, "n_sells": ns,
               "buy_sol": bs, "sell_sol": ss, "wash_sol": ws, "resq_sol": rq, "close": px}
        if ts_dt.date() == date(2026, 9, 10):
            rows_d1.append(rec)
        else:
            rows_d2.append(rec)
    pq.write_table(pa.Table.from_pylist(rows_d1), mday / "2026-09-10.parquet")
    pq.write_table(pa.Table.from_pylist(rows_d2), mday / "2026-09-11.parquet")

    df_q = pd.DataFrame(rows_d2)
    df_q["resq"] = df_q["resq_sol"]
    df_q["age_h"] = 200.0
    off_flags = flow.mature_farm_flags_for_rows(df_q, np.full(len(df_q), "sol", dtype=object), mday)

    live_flags = []
    first_rq = None
    for rec in rows_d1 + rows_d2:
        t_end = rec["ts"].timestamp() + 60.0
        if first_rq is None and rec["resq_sol"] > 0:
            first_rq = rec["resq_sol"]
        fw.append(t_end, rec["buy_sol"], rec["sell_sol"], rec["n_buys"], rec["wash_sol"], 0.0, 0.0, 0.0, None,
                  price=rec["close"], resq=rec["resq_sol"], n_buys=rec["n_buys"], n_sells=rec["n_sells"])
        if rec["ts"].date() == date(2026, 9, 11):
            ff = fw.farm_features(t_end)
            wf = fw.features(t_end)["wash_share_15m"]
            flg, _ = flow.is_pump_farm(resq=rec["resq_sol"], age_h=200.0, rq_first=first_rq, wash_share_15m=wf,
                                       buy_cnt_sh_1h=ff["buy_cnt_sh_1h"], avg_buy_sol_15m=ff["avg_buy_sol_15m"],
                                       pos_bar_sh_1h=ff["pos_bar_sh_1h"], n_trades_1h=ff["n_trades_1h"], n_bars_1h=ff["n_bars_1h"])
            live_flags.append(flg)

    assert off_flags.tolist() == live_flags
    assert all(off_flags)  # sustained drip_buy across midnight triggers on every bar of day 2


def test_data_version_in_universe_and_restart_first_resq(db_conn, monkeypatch):
    # Default off: data_version has no farm_guard key; farm_flag is ignored by in_universe
    monkeypatch.setattr(config, "SOL_FARM_GUARD", False)
    dv_off = selector.data_version("sol")
    assert "farm_guard" not in dv_off
    X = np.zeros((2, len(decisions.X_COLS)), dtype=np.float32)
    X[:, decisions.X_COLS.index("meta_known")] = 1.0
    X[:, decisions.X_COLS.index("curve_known")] = 1.0
    ff = np.array([False, True], dtype=bool)
    assert selector.in_universe(X, decisions.X_COLS, chain="sol", farm_flag=ff).tolist() == [True, True]
    assert markets.SOL.has("farm_guard") is False

    # Opt-in on: data_version gets farm_guard fingerprint; in_universe blocks flagged Solana rows only
    monkeypatch.setattr(config, "SOL_FARM_GUARD", True)
    dv_on = selector.data_version("sol")
    assert dv_on["farm_guard"] == flow.FARM_VERSION
    assert selector.in_universe(X, decisions.X_COLS, chain="sol", farm_flag=ff).tolist() == [True, False]
    assert selector.in_universe(X, decisions.X_COLS, chain="rh", farm_flag=ff).tolist() == [True, True]
    assert markets.SOL.has("farm_guard") is True
    assert markets.RH.has("farm_guard") is False

    # Restart safety: MinuteEngine._state seeds first_resq from earliest positive pump_minutes row
    from fly_trader.agent import minute_engine as me
    ts0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    ts1 = datetime(2026, 12, 1, 10, 1, tzinfo=timezone.utc)
    with db_conn.cursor() as cur:
        cur.execute("DELETE FROM pump_minutes WHERE mint = %s", (SYNTH_MINT,))
        cur.execute("INSERT INTO pump_minutes (mint, ts, open, high, low, close, buy_sol, sell_sol, n_buys, n_sells, n_traders, resq_sol) "
                    "VALUES (%s, %s, 1, 1, 1, 1, 1, 0, 1, 0, 1, 4920.0), (%s, %s, 1, 1, 1, 1, 1, 0, 1, 0, 1, 100.0)",
                    (SYNTH_MINT, ts0, SYNTH_MINT, ts1))
    db_conn.commit()
    try:
        eng = me.MinuteEngine()
        st = eng._state(db_conn, SYNTH_MINT, "pool1", "Pump.fun Amm")
        assert st.first_resq == pytest.approx(4920.0)
        assert not eng.eligible({"broken": False, "resq": 100.0, "logvol_15m": 10.0, "farm_flag": True})
        monkeypatch.setattr(config, "SOL_FARM_GUARD", False)
        assert eng.eligible({"broken": False, "resq": 100.0, "logvol_15m": 10.0, "farm_flag": True})
    finally:
        with db_conn.cursor() as cur:
            cur.execute("DELETE FROM pump_minutes WHERE mint = %s", (SYNTH_MINT,))
        db_conn.commit()


def test_usd_conversion_and_stale_rejection(db_conn):
    assert evm_prices.usd_from_native(0.0005, 0.0005, is_stable=True) == pytest.approx(1.0)
    assert evm_prices.usd_from_native(0.04, 0.0004) == pytest.approx(100.0)     # (ETH/asset) / (ETH/USD) = USD/asset
    assert evm_prices.usd_from_native(None, 0.0004) is None
    assert evm_prices.usd_from_native(0.04, 0.0) is None
    assert evm_prices.usd_from_native(0.04, -1.0) is None
    assert evm_prices.usd_from_native(float("nan"), 0.0004) is None
    assert evm_prices.usd_from_native(0.04, float("inf")) is None

    st_addr = "0x00000000000000000000000000000000000000aa"
    tk_addr = "0x00000000000000000000000000000000000000bb"
    t_fresh = int(T0)
    with db_conn.cursor() as cur:
        cur.execute("DELETE FROM rh_base_prices WHERE asset IN (%s, %s)", (st_addr, tk_addr))
        cur.execute("DELETE FROM rh_assets WHERE asset IN (%s, %s)", (st_addr, tk_addr))
        cur.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'TUSD', 'stable', 6), (%s, 'TBTC', 'btc', 8)", (st_addr, tk_addr))
        cur.execute("INSERT INTO rh_base_prices (asset, ts, price_eth, price_usd, n_obs, stale) VALUES (%s, to_timestamp(%s), %s, %s, 1, false)",
                    (st_addr, t_fresh, 0.0005, 1.0))    # ETH = $2,000
    db_conn.commit()
    try:
        assert evm_prices.stable_native_px(db_conn, "rh_assets", "rh_base_prices", "price_eth", t_fresh + 60) == pytest.approx(0.0005)
        # Stale beyond STALE_S (600s) must return None (never silently serve stale USD rates)
        assert evm_prices.stable_native_px(db_conn, "rh_assets", "rh_base_prices", "price_eth", t_fresh + evm_prices.STALE_S + 1) is None
        # Stale-flagged row must return None
        with db_conn.cursor() as cur:
            cur.execute("UPDATE rh_base_prices SET stale = true WHERE asset = %s", (st_addr,))
        db_conn.commit()
        assert evm_prices.stable_native_px(db_conn, "rh_assets", "rh_base_prices", "price_eth", t_fresh + 60) is None
        # Verify rh_prices.scan_asset persists price_usd = 1.0 for stable and price/stable for non-stable
        with db_conn.cursor() as cur:
            cur.execute("UPDATE rh_base_prices SET stale = false WHERE asset = %s", (st_addr,))
        db_conn.commit()
        # Synthetic hop with sqrtPriceX96 giving price = 0.04 ETH (=> $80 at ETH=$2,000)
        sp_word = int(math.sqrt(0.04) * (2 ** 96))
        fake_log = {
            "blockNumber": hex(100),
            "logIndex": hex(1),
            "topics": [rh_prices.SWAP_V3],
            "data": "0x" + ("0" * 64) * 2 + f"{sp_word:064x}" + ("0" * 64) * 2,
        }
        hop = {
            "emitter": "0x" + "1" * 40, "pool": "0x" + "2" * 40,
            "token_in": tk_addr, "token0": tk_addr, "dec0": 18, "dec1": 18,
        }
        logs_by_hop = {(hop["emitter"], hop["pool"]): [fake_log]}
        n = rh_prices.scan_asset(
            db_conn, None, tk_addr, [hop], 100, 100, {}, lambda bs: {100: t_fresh + 30}, logs_by_hop,
            stable_asset=st_addr,
            stable_px_fn=lambda end_s: evm_prices.stable_native_px(db_conn, "rh_assets", "rh_base_prices", "price_eth", end_s),
        )
        assert n == 1
        row = db_conn.execute("SELECT price_eth, price_usd FROM rh_base_prices WHERE asset = %s", (tk_addr,)).fetchone()
        assert float(row["price_eth"]) == pytest.approx(0.04, rel=1e-6)
        assert float(row["price_usd"]) == pytest.approx(80.0, rel=1e-6)
        # Re-writing the same minute when the stable mark is unavailable clears price_usd to NULL rather than keeping stale USD
        n2 = rh_prices.scan_asset(
            db_conn, None, tk_addr, [hop], 100, 100, {}, lambda bs: {100: t_fresh + 30}, logs_by_hop,
            stable_asset=st_addr, stable_px_fn=lambda _end_s: None,
        )
        assert n2 == 1
        row2 = db_conn.execute("SELECT price_usd FROM rh_base_prices WHERE asset = %s", (tk_addr,)).fetchone()
        assert row2["price_usd"] is None
        # Stable asset itself writes price_usd = 1.0
        n3 = rh_prices.scan_asset(
            db_conn, None, st_addr, [hop], 100, 100, {}, lambda bs: {100: t_fresh + 30}, logs_by_hop,
            stable_asset=st_addr, stable_px_fn=lambda _end_s: None,
        )
        assert n3 == 1
        row3 = db_conn.execute("SELECT price_usd FROM rh_base_prices WHERE asset = %s ORDER BY ts DESC LIMIT 1", (st_addr,)).fetchone()
        assert float(row3["price_usd"]) == pytest.approx(1.0)
    finally:
        with db_conn.cursor() as cur:
            cur.execute("DELETE FROM rh_base_prices WHERE asset IN (%s, %s)", (st_addr, tk_addr))
            cur.execute("DELETE FROM rh_assets WHERE asset IN (%s, %s)", (st_addr, tk_addr))
        db_conn.commit()


def test_stable_native_px_multi_stable_and_memoized_lookup(db_conn, monkeypatch):
    """Direct per-asset PK lookups preserve multi-stable latest-row semantics and memoize per minute boundary."""
    from fly_trader.evm import prices as evm_prices

    st1 = "0x00000000000000000000000000000000000000a1"
    st2 = "0x00000000000000000000000000000000000000a2"
    t0 = int(T0)
    with db_conn.cursor() as cur:
        cur.execute("DELETE FROM rh_base_prices WHERE asset IN (%s, %s)", (st1, st2))
        cur.execute("DELETE FROM rh_assets WHERE asset IN (%s, %s)", (st1, st2))
        cur.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'S1', 'stable', 6), (%s, 'S2', 'stable', 6)", (st1, st2))
        cur.execute(
            "INSERT INTO rh_base_prices (asset, ts, price_eth, price_usd, n_obs, stale) VALUES "
            "(%s, to_timestamp(%s), 0.0005, 1.0, 1, false), (%s, to_timestamp(%s), 0.0004, 1.0, 1, false)",
            (st1, t0, st2, t0 + 60),
        )
    db_conn.commit()
    try:
        assert evm_prices.stable_native_px(db_conn, "rh_assets", "rh_base_prices", "price_eth", t0 + 120, stable_assets=[st1, st2]) == pytest.approx(0.0004)
        assert evm_prices.stable_native_px(db_conn, "rh_assets", "rh_base_prices", "price_eth", t0 + 120) == pytest.approx(0.0004)
        assert evm_prices.stable_native_px(db_conn, "rh_assets", "rh_base_prices", "price_eth", t0 + 120, stable_assets=()) is None
        # If the newest row across stablecoins is marked stale, return None instead of falling back to an older mark.
        with db_conn.cursor() as cur:
            cur.execute("UPDATE rh_base_prices SET stale = true WHERE asset = %s", (st2,))
        db_conn.commit()
        assert evm_prices.stable_native_px(db_conn, "rh_assets", "rh_base_prices", "price_eth", t0 + 120, stable_assets=[st1, st2]) is None

        # make_stable_px_fn caches per minute boundary t_s.
        calls = []
        orig = evm_prices.stable_native_px

        def spy(*args, **kw):
            calls.append(args[4])
            return orig(*args, **kw)

        monkeypatch.setattr(evm_prices, "stable_native_px", spy)
        assert evm_prices.make_stable_px_fn(db_conn, "rh_assets", "rh_base_prices", "price_eth", []) is None
        fn = evm_prices.make_stable_px_fn(db_conn, "rh_assets", "rh_base_prices", "price_eth", [st1])
        assert fn(t0 + 60) == pytest.approx(0.0005)
        assert fn(t0 + 60) == pytest.approx(0.0005)
        assert fn(t0 + 120) == pytest.approx(0.0005)
        assert calls == [t0 + 60, t0 + 120]
    finally:
        with db_conn.cursor() as cur:
            cur.execute("DELETE FROM rh_base_prices WHERE asset IN (%s, %s)", (st1, st2))
            cur.execute("DELETE FROM rh_assets WHERE asset IN (%s, %s)", (st1, st2))
        db_conn.commit()


def test_stack_cache_key_includes_farm_guard_and_rq0_is_intraday_causal(tmp_path, monkeypatch):
    from fly_trader.train import strategies

    # 1. strategies._cache_path MUST separate SOL_FARM_GUARD=False vs True
    ds = decisions.DecisionSet(
        X=np.zeros((2, len(decisions.X_COLS)), dtype=np.float32),
        y=np.zeros(2, dtype=np.int8),
        fwd=np.zeros(2, dtype=np.float32),
        fwd_pess=np.zeros(2, dtype=np.float32),
        day=np.array([date(2026, 9, 10), date(2026, 9, 11)], dtype=object),
        ts=np.array([T0, T0 + 86400.0], dtype=np.float64),
        mint=np.array([SYNTH_MINT, SYNTH_MINT], dtype=object),
        cols=list(decisions.X_COLS),
        horizon_s=7200.0,
    )
    monkeypatch.setattr(config, "SOL_FARM_GUARD", False)
    p_off = strategies._cache_path(ds, list(decisions.X_COLS), "memecoin|ev|hold180")
    monkeypatch.setattr(config, "SOL_FARM_GUARD", True)
    p_on = strategies._cache_path(ds, list(decisions.X_COLS), "memecoin|ev|hold180")
    assert p_off != p_on

    # 2. mature_farm_flags_for_rows MUST NOT peek ahead to a later positive resq_sol bar on the same day
    from datetime import timedelta
    mday = tmp_path / "mature"
    mday.mkdir()
    base = datetime(2026, 9, 12, 1, 0, tzinfo=timezone.utc)
    rows = [
        {"mint": SYNTH_MINT, "ts": base, "n_buys": 1, "n_sells": 0, "buy_sol": 0.1, "sell_sol": 0.0, "wash_sol": 0.0, "resq_sol": 0.0, "close": 1.0},
        {"mint": SYNTH_MINT, "ts": base + timedelta(hours=10), "n_buys": 1, "n_sells": 0, "buy_sol": 100.0, "sell_sol": 0.0, "wash_sol": 0.0, "resq_sol": 600.0, "close": 1.1},
    ]
    pq.write_table(pa.Table.from_pylist(rows), mday / "2026-09-12.parquet")
    df_q = pd.DataFrame(rows)
    df_q["resq"] = [550.0, 600.0]  # query bar 0 has age_h < 168 and resq=550, but rq_first wasn't positive until bar 1
    df_q["age_h"] = [10.0, 20.0]
    flags = flow.mature_farm_flags_for_rows(df_q, np.array(["sol", "sol"], dtype=object), mday)
    assert flags.tolist() == [False, True]


def test_live_only_farm_veto_does_not_alter_training(monkeypatch):
    from fly_trader.agent import minute_engine as me

    monkeypatch.setattr(config, "SOL_FARM_GUARD", False)
    monkeypatch.setattr(config, "SOL_FARM_VETO_LIVE", True)
    # Must NOT touch data_version or selector.in_universe (leaves trained models/caches intact)
    assert "farm_guard" not in selector.data_version("sol")
    X = np.zeros((2, len(decisions.X_COLS)), dtype=np.float32)
    X[:, decisions.X_COLS.index("meta_known")] = 1.0
    X[:, decisions.X_COLS.index("curve_known")] = 1.0
    ff = np.array([False, True], dtype=bool)
    assert selector.in_universe(X, decisions.X_COLS, chain="sol", farm_flag=ff).tolist() == [True, True]
    assert markets.SOL.has("farm_guard") is False
    assert markets.SOL.has("farm_veto_live") is True
    assert markets.RH.has("farm_veto_live") is False
    assert markets.ELY.has("farm_veto_live") is False

    eng = me.MinuteEngine()
    assert not eng.eligible({"broken": False, "resq": 500.0, "logvol_15m": 10.0, "farm_flag": True})
    assert eng.eligible({"broken": False, "resq": 500.0, "logvol_15m": 10.0, "farm_flag": False})
    monkeypatch.setattr(config, "SOL_FARM_VETO_LIVE", False)
    assert eng.eligible({"broken": False, "resq": 500.0, "logvol_15m": 10.0, "farm_flag": True})
