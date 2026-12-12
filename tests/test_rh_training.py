"""Combined training on both chains: a unit-bearing trigger means the same on both (exact K scaling, Solana untouched);
the fly keeps its own line per chain; the replay judges each chain on its own trades; the selector's holdout per chain."""
import math

import numpy as np
import pytest
import torch

from fly_trader import config
from fly_trader.train import decisions, fly_replay, fly_selector, strategies
from tests.test_fly_distill import _graph, _market_ds


@pytest.fixture(autouse=True)
def _own_scoring(monkeypatch):
    """The synthetic teachers here have no strategy stack: the fly scores with its own head (tests/test_fly_residual.py
    covers the teacher-scoring fly)."""
    from fly_trader import config
    monkeypatch.setattr(config, "FLY_SCORE", "own")


def test_unit_bearing_trigger_is_exactly_rescaled_on_rh_rows(monkeypatch):
    monkeypatch.setattr(config, "RH_ETH_PER_SOL", 0.05)
    cols = ["log_org_vol_15m", "logvol_5m", "logvol_1h", "vol_divergence", "dev_sol", "chain_rh"]
    v5_sol, v1h_sol = 15.0, 120.0
    vd_sol = np.log1p(v5_sol / 5.0) - np.log1p(v1h_sol / 60.0)
    vd_eth = np.log1p(v5_sol * 0.05 / 5.0) - np.log1p(v1h_sol * 0.05 / 60.0)
    X_raw = np.array([[np.log1p(10.0), np.log1p(v5_sol), np.log1p(v1h_sol), vd_sol, 2.0, 0.0],
                      [np.log1p(0.5), np.log1p(v5_sol * 0.05), np.log1p(v1h_sol * 0.05), vd_eth, 0.1, 1.0]], dtype=np.float32)
    X_norm = decisions.normalize_chain_units(X_raw, cols)
    assert np.array_equal(X_norm[0], X_raw[0])                                          # Solana: bit-identical
    assert X_norm[1, 0] == pytest.approx(np.log1p(10.0), rel=1e-5)                      # 0.5 ETH -> 10 SOL
    assert X_norm[1, 3] == pytest.approx(vd_sol, rel=1e-5)                              # vol_divergence restored to SOL scale
    assert X_norm[1, 4] == pytest.approx(2.0, rel=1e-5)                                 # dev_sol 0.1 ETH -> 2.0 SOL
    # Strategy trigger reads already-normalized X without double-converting
    v = strategies.trigger_value("breakout", "log_org_vol_15m", X_norm, cols)
    assert v[0] == X_norm[0, 0] and v[1] == pytest.approx(np.log1p(10.0), rel=1e-5)
    assert np.shares_memory(strategies.trigger_value("breakout", "log_org_vol_15m", X_norm[:1], cols), X_norm[:1])


def _two_chain_ds(days=16, per_day=600):
    ds = _market_ds(days=days, per_day=per_day)
    rng = np.random.default_rng(3)
    half = np.array(["rh" if m.endswith("7") or m.endswith("3") else "sol" for m in ds.mint], dtype=object)   # a fixed share of tokens on RH
    if "chain_rh" not in ds.cols:
        ds.cols = list(ds.cols) + ["chain_rh"]; ds.X = np.c_[ds.X, (half == "rh").astype(np.float32)]
    ds.chain = half
    first_rh = ds.days[3]                                          # RH starts later than Solana
    keep = (half == "sol") | (ds.day >= first_rh)
    return ds.subset(keep), rng


def test_fly_lines_per_chain_and_replay_verdict_per_chain(monkeypatch):
    monkeypatch.setattr(fly_replay, "other_chain_lead", lambda: 3); monkeypatch.setattr(fly_replay, "MIN_TRADES", 3)   # a small synthetic market
    ds, _ = _two_chain_ds()
    torch.manual_seed(0)
    fly, boot = fly_selector.bootstrap(ds, ds.days[9], graph=_graph(), device="cpu")
    per = boot["calibration"]["per_strategy"]
    assert any(k.endswith("@rh") for k in per) and "rh" in fly.chain_lines                    # its own RH line, calibrated on RH rows
    X = ds.X[:5].copy(); X[:, ds.cols.index("chain_rh")] = 1.0
    d = fly_selector.fly_decide(fly, X, ds.cols)
    assert all(t in (np.inf, *fly.chain_lines["rh"].values()) for t in d["threshold"])          # RH rows face the RH line
    out = fly_replay.run(ds=ds, fly=fly, boot=boot, start_day=9, configs=[(0.0, math.inf), (1e-3, 3.0)], save_verdict=False)
    assert set(out["chains"]) == {"sol", "rh"} and all("passed" in v and "evaluation" in v for v in out["chains"].values())
    assert out["passed"] == any(v["passed"] for v in out["chains"].values())
    assert all(v["frozen"] is not None for v in out["chains"].values())                  # each chain's own frozen book, reported


def test_solana_only_replay_has_no_chain_split():
    ds = _market_ds(days=16, per_day=600)
    torch.manual_seed(0)
    fly, boot = fly_selector.bootstrap(ds, ds.days[9], graph=_graph(), device="cpu")
    assert fly.chain_lines == {}
    out = fly_replay.run(ds=ds, fly=fly, boot=boot, start_day=9, configs=[(0.0, math.inf), (1e-3, 3.0)], save_verdict=False)
    assert set(out["chains"]) == {"sol"}


def test_row_weights_take_one_line_per_row():
    from fly_trader.brain import plastic
    sc = torch.tensor([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])
    assert plastic.row_weights(sc, torch.tensor([0.15, 0.25])).tolist() == [[0, 1, 1], [0, 0, 1]]
    assert plastic.row_weights(sc, torch.tensor([[0.05, 0.25, 0.25], [0.2, 0.2, 0.4]])).tolist() == [[1, 0, 1], [0, 1, 0]]


def test_a_new_fly_may_race_on_the_races_own_trade_minimum():
    """The wallet trades the selector's decisions until a fly wins its race, so a bootstrap's calibration week need only show
    a profit over the race's own minimum of trades (a quiet week gave the 2026-10-22 fly 88, under the old 100); a losing
    week still never deploys it, and the Kalshi fly keeps 100."""
    from fly_trader import config
    from fly_trader.kalshi import fly as KF
    from fly_trader.train import fly_selector
    meta = lambda n, mean=0.03, data=fly_selector.FLY_VERSION: {"data": data, "gates_ok": True, "calibration": {"trades": n, "mean": mean}}
    min_cal = min(fly_selector.CALIB_MIN_TRADES, config.HANDOVER_MIN_TRADES)
    assert fly_selector.deployable(meta(88))[0] and fly_selector.deployable(meta(min_cal), fly_selector.FLY_VERSION)[0]
    ok, why = fly_selector.deployable(meta(min_cal - 1)); assert not ok and "too few" in why
    assert not fly_selector.deployable(meta(88, mean=-0.01))[0]
    assert not KF.deployable(meta(88, data=KF.KALSHI_FLY_VERSION))[0] and KF.deployable(meta(100, data=KF.KALSHI_FLY_VERSION))[0]


def test_a_nan_calibration_mean_never_deploys_the_fly():
    from fly_trader.train import fly_selector
    meta = {"data": fly_selector.FLY_VERSION, "gates_ok": True, "calibration": {"trades": 10 ** 4, "mean": float("nan")}}
    ok, why = fly_selector.deployable(meta, fly_selector.FLY_VERSION)
    assert not ok and "lost money" in why


def test_rejudging_one_chain_keeps_the_others_verdict():
    from fly_trader.train import fly_replay
    old = {"data": {"v": 1}, "S": "2026-08-25", "passed": True,
           "chains": {"sol": {"passed": True, "reason": "sol ok"}, "rh": {"passed": False, "reason": "rh stale teacher"}}}
    new = {"data": {"v": 1}, "S": "2026-09-10", "finished_at": "x",
           "chains": {"sol": {"passed": False, "reason": "short window"}, "rh": {"passed": True, "reason": "rh ok"}}}
    m = fly_replay.merge_chains({"value": old}, new, ("rh",))
    assert m["chains"]["sol"] == {"passed": True, "reason": "sol ok"}                     # Solana keeps its verdict
    assert m["chains"]["rh"]["passed"] and m["chains"]["rh"]["S"] == "2026-09-10" and m["passed"]
    assert fly_replay.merge_chains({"value": {**old, "data": {"v": 0}}}, new, ("rh",)) is new      # other definitions: replaced whole


def test_model_currency_does_not_depend_on_rh_enabled(monkeypatch):
    """Switching RH_ENABLED never changes Solana's or RH's definitions, and Solana's definitions are decoupled from RH."""
    from fly_trader import config
    from fly_trader.train import selector
    monkeypatch.setattr(config, "RH_ENABLED", True)
    sol_on, rh_on = selector.data_version("sol"), selector.data_version("rh")
    monkeypatch.setattr(config, "RH_ENABLED", False)
    sol_off, rh_off = selector.data_version("sol"), selector.data_version("rh")
    assert sol_on == sol_off and rh_on == rh_off
    assert sol_on["chain"] == "sol" and rh_on["chain"] == "rh" and "rh_costs" not in sol_on and "rh_costs" in rh_on
