"""Tests for Phases 1-3 alpha upgrades:
- Phase 1: 12 AMM microstructure features in FlowWindow (train vs live parity) + 3-seed GBDT bagging skops round-trip
- Phase 2: Bidirectional smart-money + per-minute HHI + shock_reversal strategy
- Phase 3: Vectorized causal Triple-Barrier (+50%/-30%) labels + ev_tb training/evaluation separation
"""
from datetime import date, datetime, timedelta, timezone
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fly_trader.agent import minute_engine as me
from fly_trader.market.features import FEATURE_VERSION, FEATURES
from fly_trader.train import decisions, flow, mature, model_io, selector, strategies


def test_bagged_selector_skops_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(600, 10)).astype(np.float32)
    y = (0.3 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(0, 0.1, 600)).astype(np.float64)
    gbm, sc = strategies.fit_regressor(X, y, seed=11)
    assert isinstance(gbm, list) and len(gbm) == strategies.BAG_SEEDS
    cols = [f"f{i}" for i in range(10)]
    sm = selector.SelectorModel(gbm=gbm, scaler=sc, cols=cols, threshold=0.05, horizon_min=240, trained_through="2026-12-06")
    sm.stack = {"strategies": {"ev": {"gbm": gbm, "scaler": sc, "cols": cols, "line": 0.05, "hold_min": 240, "thr": {}, "high": None,
                                      "meta": None, "hours": [], "regimes": [], "sizing": [], "clean": None}},
                "veto": None, "combine": "kelly", "spec": "memecoin"}
    p = tmp_path / "bagged.skops"
    model_io.save_selector(sm, p)
    loaded = model_io.load_selector(p)
    assert np.allclose(sm.score(X[:20]), loaded.score(X[:20]))
    d1 = strategies.decide_all(sm.stack, X[:20], cols, 1_800_000_000.0, off="")
    d2 = strategies.decide_all(loaded.stack, X[:20], cols, 1_800_000_000.0, off="")
    assert np.allclose(d1["ev"]["score"], d2["ev"]["score"])


def test_amm_and_sm_train_live_parity(tmp_path, db_conn):
    """mature.build_day and MinuteEngine._features produce identical AMM_COLS and SM_COLS on the same minute bars."""
    d = date(2026, 9, 4)
    t0 = datetime(2026, 9, 4, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(123)
    recs = []
    px, rq = 1e-5, 40.0
    for k in range(200):
        px *= float(np.exp(rng.normal(0, 0.02)))
        rq = max(10.0, rq * float(np.exp(rng.normal(0, 0.01))))
        bs, ss = float(rng.uniform(0.5, 5.0)), float(rng.uniform(0.5, 5.0))
        ws = float(min(bs, ss) * 0.2)
        skb = [0.0] * flow.N_SKILL; sks = [0.0] * flow.N_SKILL
        skb[9] = bs * 0.3; skb[0] = bs * 0.2; skb[10] = bs * 0.5
        sks[8] = ss * 0.4; sks[1] = ss * 0.1; sks[10] = ss * 0.5
        recs.append({
            "mint": "ParityTestpump", "ts": t0 + timedelta(minutes=k),
            "open": px * 0.99, "high": px * 1.01, "low": px * 0.98, "close": px,
            "buy_sol": bs, "sell_sol": ss, "n_buys": 4.0, "n_sells": 3.0, "n_traders": 5.0, "resq_sol": rq, "fee_rate": 0.0025,
            "n_buyers": 3.0, "wash_sol": ws * 2.0, "wash_buy_sol": ws, "top_sell_sol": ss * 0.6, "insider_sell_sol": 0.0,
            "buy_sq_sol": bs * bs * 0.4, "sell_sq_sol": ss * ss * 0.5,
            "whale_buy_sol": bs if bs >= 2.0 else 0.0, "whale_sell_sol": ss if ss >= 2.0 else 0.0,
            "skill_buy": skb, "skill_sell": sks,
        })
    src, out = tmp_path / "mature", tmp_path / "feat"
    src.mkdir()
    schema = pa.schema([("mint", pa.string()), ("ts", pa.timestamp("us", tz="UTC"))]
                       + [(c, pa.float64()) for c in ["open", "high", "low", "close", "buy_sol", "sell_sol", "n_buys", "n_sells", "n_traders", "resq_sol",
                                                      "fee_rate", "n_buyers", "wash_sol", "wash_buy_sol", "top_sell_sol", "insider_sell_sol",
                                                      "buy_sq_sol", "sell_sq_sol", "whale_buy_sol", "whale_sell_sol"]]
                       + [("skill_buy", pa.list_(pa.float64())), ("skill_sell", pa.list_(pa.float64()))])
    pq.write_table(pa.Table.from_pylist(recs, schema=schema), src / f"{d.isoformat()}.parquet")
    assert mature.build_day(d, lookback_days=0, grads={}, supplies={"ParityTestpump": 1e9}, src_dir=src, out_dir=out) == 200
    part = pq.read_table(out / d.isoformat() / "part.parquet").to_pandas().sort_values("ts").reset_index(drop=True)

    eng = me.MinuteEngine([])
    check_cols = flow.AMM_COLS + flow.SM_COLS
    for k, r in enumerate(recs):
        t_end = r["ts"].timestamp() + 60.0
        a = {"open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"],
             "buy": r["buy_sol"], "sell": r["sell_sol"], "nb": int(r["n_buys"]), "ns": int(r["n_sells"]),
             "n_traders": int(r["n_traders"]), "resq": r["resq_sol"], "pool": "P1", "program_label": "Pump.fun Amm",
             "fee_rate": r["fee_rate"], "n_buyers": r["n_buyers"], "wash_sol": r["wash_sol"], "wash_buy_sol": r["wash_buy_sol"],
             "top_sell_sol": r["top_sell_sol"], "insider_sell_sol": r["insider_sell_sol"], "skill_buy": r["skill_buy"],
             "buy_sq_sol": r["buy_sq_sol"], "sell_sq_sol": r["sell_sq_sol"], "whale_buy_sol": r["whale_buy_sol"],
             "whale_sell_sol": r["whale_sell_sol"], "skill_sell": r["skill_sell"]}
        x, _ = eng._features(db_conn, "ParityTestpump", a, t_end)
        if k in (15, 60, 190):
            for c in check_cols:
                assert float(x[decisions.X_COLS.index(c)]) == pytest.approx(float(part.loc[k, c]), abs=1e-5), (k, c)
    # Verify non-degenerate values on the 3h bar
    assert abs(float(part.loc[190, "d_resq_3h"])) > 0.0
    assert float(part.loc[190, "sell_hhi_15m"]) > 0.0 and float(part.loc[190, "sk_exit_share_15m"]) > 0.0


def test_triple_barrier_labels_exact_and_causal(tmp_path):
    """Verify vectorized tb_h hits +50% first, -30% first, ignores 50x glitches, and falls back to horizon close."""
    t0 = datetime(2026, 9, 5, 0, 0, tzinfo=timezone.utc)
    # 3 mints with flat fee=0.0 so entry = next open = next close:
    # M_UP:   entry=1.0 -> min 5 hits 1.60 (+60% >= +50%), min 10 drops to 0.50 -> TB must record +0.60 (upper hit first!)
    # M_DN:   entry=1.0 -> min 5 hits 0.65 (-35% <= -30%), min 10 pumps to 1.80 -> TB must record -0.35 (lower hit first!)
    # M_GLCH: entry=1.0 -> min 5 has 60x glitch spike (60.0 -> 1.0) -> TB must ignore glitch and finish at horizon 1.10 (+0.10)
    prices = {
        "M_UPpump":   [1.0] * 2 + [1.1, 1.2, 1.3, 1.60, 1.0, 0.8, 0.6, 0.5] + [0.9] * 140,
        "M_DNpump":   [1.0] * 2 + [0.9, 0.8, 0.75, 0.65, 1.0, 1.4, 1.8, 1.8] + [1.2] * 140,
        "M_GLCHpump": [1.0] * 2 + [1.0, 1.0, 1.0, 60.0, 1.0, 1.05, 1.05, 1.05] + [1.10] * 140,
    }
    rows = []
    for mint, px_list in prices.items():
        for k, px in enumerate(px_list):
            r = {"mint": mint, "ts": t0 + timedelta(minutes=k), "phase": "amm", "t_rel_min": k,
                 "open": px, "high": px, "low": px, "close": px, "volume_sol": 10.0, "resq": 30.0, "age_h": 10.0,
                 "has_trades": True, "mask": 0, "pre_minutes": 0.0, "pre_trades": 0.0, "pre_buyers": 0.0, "pre_vol_sol": 0.0, "pre_top10_pct": 0.0,
                 "traders_15m": 10.0, "traders_1h": 20.0, "n_trades_1m": 5.0}
            for f in FEATURES:
                r[f] = 0.0
            r["logvol_15m"] = math.log1p(20.0); r["log_liquidity_sol"] = math.log1p(60.0); r["exit_cost_0p1"] = 0.0
            rows.append(r)
    mature.write_part(pa.Table.from_pylist(rows, schema=mature.SCHEMA), tmp_path / "2026-09-05" / "part.parquet",
                      FEATURE_VERSION, {"fly_agg": mature.AGG_VERSION})
    ds = decisions.build(days=None, horizon_min=120, fee=0.0, feature_dir=tmp_path, holds=(120,), tb_holds=(120,))
    assert 120 in ds.tb_h
    by_m = {}
    for i in range(len(ds.mint)):
        if ds.ts[i] == t0.timestamp():
            by_m[str(ds.mint[i])] = (float(ds.fwd_h[120][i]), float(ds.tb_h[120][i]))
    # M_UP: raw 120m ends at 0.9 (-10%), TB hit +60% at minute 5!
    assert by_m["M_UPpump"][0] == pytest.approx(-0.10, abs=1e-4)
    assert by_m["M_UPpump"][1] == pytest.approx(0.60, abs=1e-4)
    # M_DN: raw 120m ends at 1.2 (+20%), TB hit -35% at minute 5!
    assert by_m["M_DNpump"][0] == pytest.approx(0.20, abs=1e-4)
    assert by_m["M_DNpump"][1] == pytest.approx(-0.35, abs=1e-4)
    # M_GLCH: 60x spike at minute 5 ignored by TB, settles at horizon +10%
    assert by_m["M_GLCHpump"][1] == pytest.approx(0.10, abs=1e-4)


def test_shock_reversal_and_ev_tb_registered():
    assert "shock_reversal" in strategies.REGISTRY and "ev_tb" in strategies.REGISTRY
    assert strategies.REGISTRY["ev_tb"].target == "tb"
    X = np.zeros((3, len(decisions.X_COLS)), dtype=np.float32)
    X[0, decisions.X_COLS.index("flow_resq_1h")] = -0.15
    X[1, decisions.X_COLS.index("flow_resq_1h")] = 0.05
    X[2, decisions.X_COLS.index("flow_resq_1h")] = -0.20
    X[2, decisions.X_COLS.index("insider_sell_share_1m")] = 0.5
    m = strategies.base_mask("shock_reversal", X, decisions.X_COLS)
    assert list(m) == [True, False, False]
    # Safe when old model cols lack flow_resq_1h
    assert list(strategies.base_mask("shock_reversal", X[:, :5], decisions.X_COLS[:5])) == [False, False, False]
