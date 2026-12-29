"""Audit Wave 1 / Track 1E regression tests covering HIGH-29..33, MED-25b..i, LOW-03f..j, and CLEAN-05d."""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from fly_trader import config, markets
from fly_trader.agent import selector_session
from fly_trader.brain import activity, connectome, connectome_build, device, geometry, plastic
from fly_trader.train import (
    decisions,
    fly_calibrate,
    fly_governance as gov,
    fly_replay,
    fly_selector,
    matched_pair,
    mature,
    model_io,
    pipeline,
    selector,
    strategies as S,
    wallet_skill,
)
from fly_trader.train.decisions import DecisionSet, X_COLS
from fly_trader.train.scaling import RobustScaler
from tests.test_fly_distill import _graph as _tiny_graph, _market_ds


# ---------------------------------------------------------------- HIGH-29: PoC-08 chronological val_start purge
def test_high29_poc08_train_fly_purges_chronological_val_start_100_of_100_seeds(monkeypatch):
    """Build a (mint, ts)-ordered DecisionSet (matching decisions.build) where sorting validation indices by row
    index puts an alphabetically-early mint launched near the end of the corpus at val[0]. Across 100 distinct
    subsampled seeds, train_fly must compute val_start BEFORE sorting val so 100/100 seeds satisfy
    max(ts_tr) + purge_s <= min(ts_val)."""
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "VAL_MIN_ROWS", 40)
    monkeypatch.setattr(fly_selector, "VAL_ROWS", 60)
    monkeypatch.setattr(plastic, "net_compartments", lambda net: (None, []))

    d0 = datetime(2026, 9, 1, tzinfo=timezone.utc)
    # Rows ordered by (mint, ts): mint "AAA_late_pump" (index 0..9) only exists at the VERY END of the corpus,
    # while mints M01..M20 span the full 10-day timeline. After np.sort(use_t[-n_v:]), val[0] is AAA_late_pump!
    mints, ts_list, day_list = [], [], []
    for k in range(10):
        dt = d0 + timedelta(days=9, hours=18, minutes=k * 10)
        mints.append("AAA_late_pump")
        ts_list.append(dt.timestamp())
        day_list.append(dt.date())
    for m in range(1, 21):
        for k in range(35):
            dt = d0 + timedelta(hours=k * 6, minutes=m * 5)
            mints.append(f"M{m:02d}pump")
            ts_list.append(dt.timestamp())
            day_list.append(dt.date())
    n = len(mints)
    ts = np.asarray(ts_list, dtype=np.float64)
    rng0 = np.random.default_rng(123)
    X = rng0.normal(size=(n, 4)).astype(np.float32)
    # Give AAA_late_pump high teacher scores so distil_rows top-tail always includes it across all 100 seeds
    X[:10, 0] = 5.0 + np.arange(10, dtype=np.float32) * 0.01
    ds = DecisionSet(
        X=X,
        y=np.zeros(n, np.int8),
        fwd=np.zeros(n, np.float32),
        fwd_pess=np.zeros(n, np.float32),
        day=np.asarray(day_list, dtype=object),
        ts=ts,
        mint=np.asarray(mints, dtype=object),
        cols=["f0", "f1", "f2", "f3"],
        horizon_s=7200.0,
    )

    class _FastTeacher:
        def __init__(self):
            self.scaler = RobustScaler.fit(X, seed=0)
            self.threshold = 0.01

        def score(self, arr):
            return 0.02 * arr[:, 0]

    teacher = _FastTeacher()
    graph = _tiny_graph(seed=0)
    rows_all = np.ones(n, dtype=bool)
    old_bug_would_leak = 0
    captured_splits: list[tuple[np.ndarray, np.ndarray]] = []
    x0_to_ts = {float(ds.X[i, 0]): float(ds.ts[i]) for i in range(n)}

    # Intercept the exact train rows used in epoch 0 and validation rows passed to _val_mse across all 100 seeds.
    real_recal = fly_selector.recalibrate
    seen: dict = {}

    def spy_val(net, sc, ds_, idx, T, W, val, dev, batch):
        seen["val_idx"] = idx[val].copy()
        return 0.01, 0.001

    def spy_recal(net, X_bn, sc, batch=fly_selector.BATCH):
        # Inside epoch 0's val block, recalibrate receives ds.X[idx[bn_rows]] where bn_rows == use (<= 4096).
        if "train_X" not in seen:
            seen["train_X"] = X_bn.copy()
        return real_recal(net, X_bn, sc, batch)

    monkeypatch.setattr(fly_selector, "_val_mse", spy_val)
    monkeypatch.setattr(fly_selector, "recalibrate", spy_recal)

    for seed in range(100):
        seen.clear()
        fly, info = fly_selector.train_fly(
            ds, rows_all, teacher, epochs=2, batch=200, seed=seed, graph=graph, device="cpu", distil_sample=600,
        )
        assert fly is not None and info["val_rows"] == 60
        val_rows = seen["val_idx"]
        val_ts = ds.ts[val_rows]
        val_min_ts = float(val_ts.min())
        # Verify the old buggy formula (ts[val[0]] after np.sort) genuinely exceeded min(val_ts) here:
        if float(ds.ts[val_rows[0]]) > val_min_ts + ds.horizon_s:
            old_bug_would_leak += 1
        tr_ts = np.array([x0_to_ts[float(v)] for v in seen["train_X"][:, 0]], dtype=np.float64)
        assert len(tr_ts) > 0
        assert float(tr_ts.max()) + ds.horizon_s <= val_min_ts + 1e-6, (
            f"seed {seed}: train max ts {tr_ts.max()} + {ds.horizon_s} > val min ts {val_min_ts}"
        )
        captured_splits.append((tr_ts, val_ts))

    assert len(captured_splits) == 100
    assert old_bug_would_leak == 100, f"expected 100/100 seeds to expose original val[0] bug, got {old_bug_would_leak}"


# ---------------------------------------------------------------- HIGH-30: mature.py skill/agg_sig & stale_days rebuild
def _write_agg(path: Path, day: date, skill: str, close_val: float = 1.0) -> None:
    t0 = datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc)
    rows = [
        {
            "mint": "Apump",
            "ts": t0 + timedelta(minutes=k),
            "open": close_val,
            "high": close_val,
            "low": close_val,
            "close": close_val + k * 0.01,
            "buy_sol": 1.0,
            "sell_sol": 0.5,
            "n_buys": 2,
            "n_sells": 1,
            "n_traders": 2,
            "resq_sol": 50.0,
        }
        for k in range(20)
    ]
    mature.write_part(pa.Table.from_pylist(rows), path, mature.AGG_VERSION, {"fly_skill": skill})


def test_high30_build_day_stamps_skill_and_agg_sig_checked_by_part_current_and_build_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(mature, "MATURE_DIR", tmp_path / "mature")
    monkeypatch.setattr(mature, "MATURE_FEAT_DIR", tmp_path / "feat")
    monkeypatch.setattr(mature, "SKILL_DIR", tmp_path / "skill")
    monkeypatch.setattr(config, "REPLAY_DIR", tmp_path / "replay")
    monkeypatch.setattr(mature, "days_ready", lambda: [])
    monkeypatch.setattr(mature, "_skill_version", lambda: "h30-L7")

    d1, d2, d3 = date(2026, 9, 1), date(2026, 9, 2), date(2026, 9, 3)
    for d in (d1, d2, d3):
        _write_agg(tmp_path / "mature" / f"{d}.parquet", d, "none")

    assert mature.build_day(d2, grads={}, supplies={}) > 0
    assert mature.build_day(d3, grads={}, supplies={}) > 0
    p2 = tmp_path / "feat" / d2.isoformat() / "part.parquet"
    p3 = tmp_path / "feat" / d3.isoformat() / "part.parquet"

    md2 = pq.read_schema(p2).metadata
    assert md2[b"fly_skill"] == b"none" and md2[b"fly_skill_prev"] == b"none" and b"fly_agg_sig" in md2
    assert mature.part_current(p2) and mature.part_current(p3)
    assert mature.build_complete()[0]

    # Re-aggregating d2 with a new wallet-skill version invalidates BOTH d2 and d3 (lookback)!
    _write_agg(tmp_path / "mature" / f"{d2}.parquet", d2, "h30-L7", close_val=1.5)
    assert not mature.part_current(p2)
    assert not mature.part_current(p3)
    ok, why = mature.build_complete()
    assert not ok and "features still to build" in why

    # Rebuilding both restores part_current and build_complete
    assert mature.build_day(d2, grads={}, supplies={}) > 0
    assert mature.build_day(d3, grads={}, supplies={}) > 0
    assert mature.part_current(p2) and mature.part_current(p3)
    assert mature.build_complete()[0]
    assert pq.read_schema(p2).metadata[b"fly_skill"] == b"h30-L7"
    assert pq.read_schema(p3).metadata[b"fly_skill_prev"] == b"h30-L7"

    # Re-aggregating d2 with the SAME skill version (e.g. late hour file) changes mtime/size -> still invalidates d2 and d3!
    time.sleep(0.01)
    _write_agg(tmp_path / "mature" / f"{d2}.parquet", d2, "h30-L7", close_val=2.0)
    assert not mature.part_current(p2)
    assert not mature.part_current(p3)


def test_high30_loop_once_force_rebuilds_d_and_d_plus_1_for_stale_days(tmp_path, monkeypatch):
    monkeypatch.setattr(mature, "MATURE_DIR", tmp_path / "mature")
    monkeypatch.setattr(mature, "MATURE_FEAT_DIR", tmp_path / "feat")
    monkeypatch.setattr(mature, "STALE_DIR", tmp_path / "stale")
    monkeypatch.setattr(mature, "SKILL_DIR", tmp_path / "skill")
    monkeypatch.setattr(config, "REPLAY_DIR", tmp_path / "replay")
    monkeypatch.setattr(mature, "days_ready", lambda: [])
    monkeypatch.setattr(mature, "_graduations", lambda: {})
    monkeypatch.setattr(mature, "_knows_more", lambda p, g: False)
    monkeypatch.setattr(wallet_skill, "daily", lambda: 0)

    d1, d2, d3 = date(2026, 9, 1), date(2026, 9, 2), date(2026, 9, 3)
    for d in (d1, d2, d3):
        _write_agg(tmp_path / "mature" / f"{d}.parquet", d, "none")
        (tmp_path / "replay" / d.isoformat()).mkdir(parents=True, exist_ok=True)
        (tmp_path / "replay" / d.isoformat() / "00_trades.parquet").write_bytes(b"stub")
    for d in (d2, d3):
        mature.build_day(d, grads={}, supplies={})

    # Force d2 to be stale in agg_stale, while stubbing part_current -> True to prove _loop_once does NOT skip via part_current!
    monkeypatch.setattr(mature, "agg_stale", lambda p: Path(p).stem == d2.isoformat())
    monkeypatch.setattr(mature, "part_current", lambda p, **k: True)
    monkeypatch.setattr(mature, "blocked_pool_ids", lambda conn: [])
    monkeypatch.setattr(mature, "pumpfun_graduates", lambda conn: [])
    import contextlib
    monkeypatch.setattr(mature, "transaction", lambda: contextlib.nullcontext(None))

    re_aggs: list[date] = []
    re_feats: list[date] = []
    monkeypatch.setattr(mature, "aggregate_day", lambda d, **k: re_aggs.append(d) or 10)
    monkeypatch.setattr(mature, "build_day", lambda d, **k: re_feats.append(d) or 10)

    mature._loop_once()
    assert re_aggs == [d2]
    assert set(re_feats) == {d2, d3}
    assert not hasattr(mature, "_retire")


# ---------------------------------------------------------------- HIGH-31: single-chain RH/ELY quiet-week calibration
def test_high31_single_chain_rh_quiet_week_uses_max_score_not_dummy_001(monkeypatch):
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_calibrate, "RULE", "match")
    monkeypatch.setattr(config, "FLY_SCORE", "own")

    ds = _market_ds(days=12, per_day=200, seed=5)
    ds.chain = np.full(len(ds.y), "rh", dtype=object)

    class _QuietTeacher:
        def __init__(self, ds_):
            self.scaler = RobustScaler.fit(ds_.X, seed=0)
            self.threshold = 999.0  # allows 0 trades on calibration week -> quiet week (target_trades == 0)

        def score(self, X):
            return 0.05 + 0.02 * self.scaler.transform(X)[:, 0]

    teacher = _QuietTeacher(ds)
    S_day = ds.days[-1] + timedelta(days=1)
    torch.manual_seed(0)
    fly, info = fly_selector.bootstrap(ds, S_day, epochs=1, graph=_tiny_graph(), device="cpu", teacher=teacher)
    assert fly is not None
    # On a quiet week with prev_line=None, match_line(target=0) returns max(scores) + 1e-9, NOT dummy 0.01!
    rh_line = fly.chain_lines["rh"]["ev"]
    assert rh_line != pytest.approx(selector.MIN_EV, abs=1e-6)
    # Single-chain RH also populates primary fly.lines / fly.threshold / info["line"] / info["lines"]!
    assert fly.lines["ev"] == pytest.approx(rh_line)
    assert fly.threshold == pytest.approx(rh_line)
    assert info["line"] == pytest.approx(rh_line)
    assert info["lines"]["ev"] == pytest.approx(rh_line)
    # Verify line is actually >= max calibration score (0 trades taken)
    assert info["calibration"]["per_strategy"]["ev@rh"]["teacher_trades"] == 0
    assert info["calibration"]["per_strategy"]["ev@rh"]["trades"] == 0

    # Also verify _match_lines on single-chain RH with 0 teacher trades
    class _QuietStackTeacher(fly_selector.StackTeacher):
        def __init__(self, ds_):
            self.models = {}
            self.scaler = RobustScaler.fit(ds_.X, seed=0)
            self.cols = list(ds_.cols)
            self.chain = "rh"
            self.strategies = ["ev"]
            self.rules = {"ev": {"thr": {}, "high": None, "hold_min": 30}}
            self.lines = {"ev": 999.0}
            self.threshold = 999.0
            self.combine = "score"
            self.eps = {}

        def targets(self, X, ts, chain=None):
            sc = (0.05 + 0.02 * self.scaler.transform(X)[:, 0])[:, None]
            return sc, np.zeros((len(X), 1), dtype=bool)

    st_teacher = _QuietStackTeacher(ds)
    fly_m, info_m = fly_selector.bootstrap_matched(
        ds, st_teacher, np.ones(len(ds.y), dtype=bool), epochs=1, graph=_tiny_graph(), device="cpu",
    )
    assert fly_m is not None
    rh_line_m = fly_m.chain_lines["rh"]["ev"]
    assert rh_line_m != pytest.approx(selector.MIN_EV, abs=1e-6)
    assert fly_m.lines["ev"] == pytest.approx(rh_line_m)
    assert fly_m.threshold == pytest.approx(rh_line_m)
    assert info_m["line"] == pytest.approx(rh_line_m)


# ---------------------------------------------------------------- HIGH-33 & LOW-03i: wf_regress 3-bag parity & final_models classifier guards
def test_high33_wf_regress_matches_3bag_fit_bag_and_cache_version_without_bumping_selector_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(S.prog, "update", lambda *a, **k: None)
    assert S.BAG_SEEDS == 3
    assert S.STRAT_VERSION >= 2
    # SELECTOR_VERSIONS must NOT be bumped
    assert selector.SELECTOR_VERSIONS["sol"]["selector"] == "per-chain-2"

    # Changing STRAT_VERSION invalidates WF cache key
    rng = np.random.default_rng(7)
    n_days, per_day = 30, 150
    n = n_days * per_day
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (0.04 * X[:, 0] - 0.02 * X[:, 1] + rng.normal(0, 0.02, n)).astype(np.float32)
    d0 = date(2026, 7, 1)
    days = np.array([d0 + timedelta(days=i // per_day) for i in range(n)], dtype=object)
    ts = np.array([datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() + 60 * (i % per_day) for i, d in enumerate(days)])
    ds = DecisionSet(
        X=X, y=(y > 0).astype(np.int8), fwd=y, fwd_pess=y, day=days, ts=ts,
        mint=np.array([f"m{i % 20}" for i in range(n)], dtype=object),
        cols=["f0", "f1", "f2", "f3"], horizon_s=7200.0,
    )
    p_v2 = S._cache_path(ds, ds.cols, "ev|hold120")
    monkeypatch.setattr(S, "STRAT_VERSION", S.STRAT_VERSION + 1)
    p_v3 = S._cache_path(ds, ds.cols, "ev|hold120")
    assert p_v2 != p_v3
    monkeypatch.setattr(S, "STRAT_VERSION", 2)

    # Lower min_samples_leaf slightly so small fixture fits quickly and verify exact parity with _fit_bag(BAG_SEEDS=3)
    small_params = {**selector.GBM_PARAMS, "max_iter": 15, "min_samples_leaf": 20}
    monkeypatch.setattr(S, "_gbm_params", lambda: small_params)
    rows = np.ones(n, dtype=bool)
    ci = np.arange(4)
    got = S.wf_regress(ds, rows, y, ci, label="ev")

    # Manually reproduce block 0 using _fit_bag + predict_gbm
    blk0 = S.wf_blocks(ds.days, S._wf_warmup(ds))[0]
    od = decisions.day_ords(ds)
    b0 = min(blk0).toordinal()
    tr = np.flatnonzero(rows & (od < b0 - 1))
    te = np.flatnonzero(rows & np.isin(od, [d.toordinal() for d in blk0]))
    Xtr = ds.X[np.ix_(tr, ci)].copy()
    sc = RobustScaler.fit(Xtr, seed=0)
    bag = S._fit_bag(sc.transform_into(Xtr), np.clip(y[tr], -1.0, 1.0), seed=0)
    assert isinstance(bag, list) and len(bag) == 3
    expected_te = S.predict_gbm(bag, sc.transform_into(ds.X[np.ix_(te, ci)])).astype(np.float32)
    assert np.allclose(got[te], expected_te, atol=1e-6)


def test_low03i_final_models_guards_degenerate_meta_clean_and_veto_classifiers(caplog):
    rng = np.random.default_rng(11)
    n = 100
    X = np.zeros((n, len(X_COLS)), dtype=np.float32)
    X[:, X_COLS.index("age_known")] = 0.0
    X[:, X_COLS.index("meta_known")] = 1.0
    X[:, X_COLS.index("curve_known")] = 1.0
    X[:, X_COLS.index("imb_5m")] = rng.normal(size=n)
    # Single-class positive returns: meta (y>0 all 1), clean (all 1), veto (all same bucket)
    y = np.full(n, 0.20, dtype=np.float32)
    d0 = date(2026, 9, 1)
    days = np.array([d0 + timedelta(days=i // 20) for i in range(n)], dtype=object)
    ts = np.arange(n, dtype=np.float64) * 60.0
    ds = DecisionSet(
        X=X, y=np.ones(n, np.int8), fwd=y, fwd_pess=y, day=days, ts=ts,
        mint=np.array([f"m{i}" for i in range(n)], dtype=object),
        cols=list(X_COLS), horizon_s=7200.0, fwd_h={h: y.copy() for h in S.HOLDS_MIN},
    )
    fit = S.StrategyFit(
        name="ev", hold_min=120, line=-1.0, thr={}, high=None,
        cols=["imb_5m", "age_known"], oos=np.full(n, 0.2, dtype=np.float32),
        meta_cut=0.5,
        clean={"p0": 0.5, "cut": 0.5, "table": [], "chains": ["sol"], "ret": 0.05, "dd": -0.15},
    )
    stack = S.Stack(
        fits=[fit], groups=[], combine="score", tables={"ev": []},
        veto={"levels": [-0.3, -0.2, -0.1], "level_index": 0, "cut": 0.5, "dump": -0.3},
        cols=["imb_5m", "age_known"], components=[], selection={}, evaluation={},
        deployable=True, fallback=False, reason="ok",
    )
    with caplog.at_level(logging.WARNING, logger="fly_trader.train.strategies"):
        models = S.final_models(ds, stack)
    assert models["strategies"]["ev"]["meta"] is None
    assert models["strategies"]["ev"]["clean"] is None
    assert models["veto"] is None
    assert any("skipping meta-label classifier" in r.message for r in caplog.records)
    assert any("skipping correctness classifier" in r.message for r in caplog.records)
    assert any("skipping dump veto classifier" in r.message for r in caplog.records)


# ---------------------------------------------------------------- MED-25b: teacher_scores forwards chain
def test_med25b_teacher_scores_and_allowed_forward_chain(monkeypatch):
    seen_chains: list = []

    def fake_decide_all(models, X, cols, ts, **kw):
        seen_chains.append(kw.get("chain"))
        n = len(X)
        return {"ev": {"trig": np.ones(n, bool), "score": np.full(n, 0.05), "allow": np.ones(n, bool)}}

    monkeypatch.setattr(S, "decide_all", fake_decide_all)
    X = np.zeros((4, 3), dtype=np.float32)
    out = fly_selector.teacher_scores({}, X, np.zeros(4), ["ev"], ["a", "b", "c"], chain="rh")
    assert out.shape == (4, 1) and np.allclose(out, 0.05)
    assert seen_chains == ["rh"]

    st = fly_selector.StackTeacher(
        {"strategies": {"ev": {"thr": {}, "high": None, "hold_min": 60, "line": 0.01}}},
        RobustScaler.fit(X, seed=0),
        ["a", "b", "c"],
        chain="sol",
    )
    a = fly_selector.teacher_allowed(st, X, np.zeros(4), ["ev"], chain="ely")
    assert a.all() and seen_chains[-1] == "ely"


# ---------------------------------------------------------------- MED-25c & LOW-03f: fly snapshots ts+sha256 & pipeline deployed sig
def test_low03f_fly_snapshot_queries_return_ts_and_sha256(tmp_path, db_conn, monkeypatch):
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    X = np.random.default_rng(0).normal(size=(16, 4)).astype(np.float32)
    net = fly_selector.FlyNet(_tiny_graph(), obs_dim=4, device="cpu")
    fly = fly_selector.FlyModel(net, RobustScaler.fit(X, seed=0), ["f0", "f1", "f2", "f3"], 120)
    path, sid = fly_selector.save(
        fly,
        {"gates_ok": True, "calibration": {"trades": 50, "mean": 0.03}},
        chain="sol",
    )
    try:
        for fn in (fly_selector.latest_current, fly_selector.latest_deployable, fly_selector.latest_paper_admissible):
            row = fn(db_conn, chain="sol")
            assert row is not None and row["id"] == sid
            assert isinstance(row["ts"], datetime)
            assert isinstance(row["sha256"], str) and len(row["sha256"]) == 64
        # A seat review BEFORE the fly's ts must NOT trigger an infinite re-bootstrap loop
        fly_row = fly_selector.latest_current(db_conn, chain="sol")
        monkeypatch.setattr(
            pipeline,
            "_seat_review",
            lambda c: {"changed": True, "lead": "selector", "at": fly_row["ts"].timestamp() - 60.0},
        )
        assert pipeline._fly_rebootstrap_reason("sol", {}, None, fly_row) is None
    finally:
        db_conn.execute("DELETE FROM brain_snapshots WHERE id = %s", (sid,))
        db_conn.commit()


def test_med25c_pipeline_computes_new_sig_from_actually_deployed_selector(tmp_path, db_conn, monkeypatch):
    """When a newly trained selector loses versus_deployed (or a pin keeps an older selector), pipeline must compute
    new_sig from selector_session.deployed(conn, chain) so it does NOT wipe the fly's plastic weights."""
    from fly_trader.train.selector import data_version

    old_meta = {
        "chain": "sol",
        "data": data_version("sol"),
        "deployable": True,
        "strategies": {"ev": {"hold_min": 120}},
        "groups": ["rug"],
        "dump_veto": False,
        "chains": {"sol": {"n": 80, "mean": 0.04, "random_mean": -0.01, "deployable": True}},
    }
    losing_new_meta = {
        "chain": "sol",
        "data": data_version("sol"),
        "deployable": True,
        "strategies": {"capitulation": {"hold_min": 240}},
        "groups": ["smart_money"],
        "dump_veto": True,
        "chains": {
            "sol": {
                "n": 80,
                "mean": 0.02,
                "random_mean": -0.01,
                "deployable": True,
                "vs": {"wins": False, "why": "lost to incumbent"},
            }
        },
    }
    p_old = tmp_path / "sel_old.skops"
    p_new = tmp_path / "sel_new.skops"
    p_old.write_bytes(b"old")
    p_new.write_bytes(b"new")

    r_old = db_conn.execute(
        "INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s,%s,'selector',%s) RETURNING id",
        (str(p_old), "a" * 64, json.dumps(old_meta)),
    ).fetchone()
    r_new = db_conn.execute(
        "INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s,%s,'selector',%s) RETURNING id",
        (str(p_new), "b" * 64, json.dumps(losing_new_meta)),
    ).fetchone()
    db_conn.commit()
    sid_old, sid_new = int(r_old["id"]), int(r_new["id"])

    try:
        # selector_session.deployed picks sid_old (because sid_new lost versus_deployed -> chain_ok False)
        dep = selector_session.deployed(db_conn, "sol")
        assert dep is not None and dep["id"] == sid_old

        # In pipeline.run(isolated=False), selector.main returns sid_new with losing_new_meta, yet deployed is sid_old!
        saved: dict = {"fly_snapshot": 99}
        fly_called: list = []
        monkeypatch.setattr(config, "RH_ENABLED", False)
        monkeypatch.setattr(config, "ELY_ENABLED", False)
        monkeypatch.setattr(config, "AUTO_FLY_REPLAY", False)
        monkeypatch.setattr(mature, "build_complete", lambda: (True, "ok"))
        monkeypatch.setattr(pipeline, "state", lambda: dict(saved))
        monkeypatch.setattr(pipeline, "_save", lambda **kv: saved.update(kv) or dict(saved))
        monkeypatch.setattr(pipeline, "record_event", lambda *a, **k: None)
        monkeypatch.setattr(pipeline, "_seat_review", lambda c: None)
        monkeypatch.setattr(
            pipeline,
            "_current_fly",
            lambda chain=None: {
                "id": 99,
                "ts": datetime(2026, 12, 1, tzinfo=timezone.utc),
                "meta": {"teacher_snapshot": sid_old},
            },
        )
        monkeypatch.setattr(
            selector,
            "main",
            lambda stop_event=None, chain=None: {
                "snapshot_id": sid_new,
                "deployable": True,
                "meta": losing_new_meta,
            },
        )
        monkeypatch.setattr(pipeline, "_exec_fly", lambda *a, **k: fly_called.append(1) or {"snapshot_id": 100})

        out = pipeline.run(isolated=False)
        assert fly_called == [], "losing challenger must NOT re-bootstrap the fly when incumbent stays deployed"
        assert out["fly_snapshot"] == 99

        # Same check for isolated=True
        monkeypatch.setattr(pipeline, "_external_training_pids", lambda c: [])
        monkeypatch.setattr(pipeline, "_spawn_child", lambda *a, **k: 0)
        res_iso = pipeline._exec_selector("sol", None, isolated=True)
        assert res_iso["deployed_id"] == sid_old
        assert res_iso["deployed_meta"]["strategies"] == {"ev": {"hold_min": 120}}
    finally:
        db_conn.execute("DELETE FROM brain_snapshots WHERE id = ANY(%s)", ([sid_old, sid_new],))
        db_conn.commit()


# ---------------------------------------------------------------- MED-25d: fly_governance return_cap & fly_replay
def test_med25d_governance_return_cap_clips_memecoins_and_preserves_kalshi(monkeypatch):
    # One extreme +2266.78 moonshot in plastic hides 39/40 losing plastic trades if unclipped!
    rp = np.concatenate([np.full(39, -0.15, dtype=np.float64), np.array([2266.78])])
    rf = np.full(40, 0.10, dtype=np.float64)
    # Unclipped (Kalshi default return_cap=None): exact raw mean preserved (+56.5), does NOT trip
    trig_unclipped, d_unclipped = gov.shadow_check(rp, rf)
    assert d_unclipped["mean_plastic"] > 50.0
    assert not trig_unclipped

    # Clipped with RANDOM_REMOVAL_CAP=3.0 (memecoins): moonshot capped at +3.0, clearly trips shadow check!
    trig_clipped, d_clipped = gov.shadow_check(rp, rf, return_cap=S.RANDOM_REMOVAL_CAP)
    assert d_clipped["mean_plastic"] == pytest.approx((39 * -0.15 + S.RANDOM_REMOVAL_CAP) / 40.0)
    assert trig_clipped

    # Kalshi $0/$1 binary (+9.0 on a 10c contract) stays unclipped by default
    kal_rp = np.concatenate([np.full(36, -1.0), np.full(4, 9.0)])  # exact mean 0.0
    kal_rf = np.full(40, 0.0)
    _, d_kal = gov.shadow_check(kal_rp, kal_rf)
    assert d_kal["mean_plastic"] == pytest.approx(0.0)

    # check() forwards return_cap
    out_kalshi = gov.check((rp, rf), None, 0.1)
    out_meme = gov.check((rp, rf), None, 0.1, return_cap=S.RANDOM_REMOVAL_CAP)
    assert "shadow" not in out_kalshi["triggers"]
    assert "shadow" in out_meme["triggers"]

    # fly_replay._governance passes return_cap=RANDOM_REMOVAL_CAP
    seen_caps: list = []
    real_check = gov.check

    def spy_check(*a, **kw):
        seen_caps.append(kw.get("return_cap"))
        return real_check(*a, **kw)

    monkeypatch.setattr(gov, "check", spy_check)
    n = 10
    ts = np.arange(n, dtype=np.float64) * 60.0
    ds = SimpleNamespace(ts=ts, mint=np.array([f"m{i}" for i in range(n)]), fwd_h={}, fwd_pess=np.zeros(n, np.float32))
    net = fly_selector.FlyNet(_tiny_graph(), obs_dim=4, device="cpu")
    bank = plastic.PlasticBank(net, [(0.0, math.inf), (1e-3, 3.0)], fly_selector.SCALE)
    scores = np.zeros((2, 1, n), dtype=np.float32)
    lines = np.zeros((2, 1), dtype=np.float64)
    counts = {(1, 0): {"shadow": 0, "ic": 0, "drift": 0, "any": 0, "checks": 0}}
    fly_replay._governance(ds, np.arange(n), ts, scores, lines, {}, bank, float(ts[-1]) + 1000.0, [60.0], [10], counts)
    assert seen_caps == [S.RANDOM_REMOVAL_CAP]


# ---------------------------------------------------------------- MED-25e: _bootstrap_chain error propagation & rolling window setup
def test_med25e_bootstrap_chain_raises_on_non_stop_failure_and_mirrors_train_chain(monkeypatch):
    monkeypatch.setattr(fly_selector.prog, "set_stop_event", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector.prog, "clear", lambda: None)
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr("fly_trader.ops.reset.reset_training_stats", lambda *a, **k: None)

    mk = SimpleNamespace(chain="sol", train_days=lambda: 120, pf_min=lambda: 1.45)
    monkeypatch.setattr(markets, "for_chain", lambda c: mk)

    built_args: dict = {}

    def fake_build(**kw):
        built_args.update(kw)
        ds = SimpleNamespace(days=[date(2026, 9, 1), date(2026, 9, 2)], day=np.array([date(2026, 9, 1), date(2026, 9, 2)], dtype=object))
        built_args["ds"] = ds
        return ds

    monkeypatch.setattr(fly_selector, "build", fake_build)
    monkeypatch.setattr(fly_selector, "deployed_teacher", lambda *a, **k: (None, "refit", None))
    monkeypatch.setattr(
        fly_selector,
        "bootstrap",
        lambda *a, **k: (None, {"stopped": False, "reason": "no teacher candidates"}),
    )

    with pytest.raises(RuntimeError, match="no teacher candidates"):
        fly_selector._bootstrap_chain("sol")

    # Verify load_days, train_window_days, and pf_min mirror selector._train_chain
    assert built_args["days"] == 120 + S.ROLLING_WF_EVAL_DAYS + S.HOLDOUT_DAYS
    assert built_args["ds"].train_window_days == 120
    assert built_args["ds"].pf_min == pytest.approx(1.45)

    # Stopped run still returns stopped=True instead of raising
    monkeypatch.setattr(fly_selector, "bootstrap", lambda *a, **k: (None, {"stopped": True}))
    res = fly_selector._bootstrap_chain("sol")
    assert res == {"chain": "sol", "stopped": True}


# ---------------------------------------------------------------- MED-25f: geometry cache check uses names[1] and excluded
def test_med25f_build_geometry_checks_named_meta_and_excluded(tmp_path):
    from tests.test_fly_brain_view import _npz, _tsv

    npz, tsv, out = tmp_path / "c.npz", tmp_path / "ann.tsv", tmp_path / "static"
    _npz(npz, "sha-1")
    _tsv(tsv)

    m_sub = geometry.build_geometry(out, npz, tsv, exclude=("VISUAL",), names=(geometry.BIN, geometry.META))
    assert m_sub["n"] == 6 and m_sub["excluded"] == ["VISUAL"]

    # Touch geometry_full.bin so bpath.exists() is True; old code read geometry.json and returned m_sub!
    (out / geometry.FULL_BIN).write_bytes(b"stale")
    m_full = geometry.build_geometry(out, npz, tsv, exclude=(), names=(geometry.FULL_BIN, geometry.FULL_META))
    assert m_full["n"] == 8 and m_full["excluded"] == [] and "VISUAL" in m_full["pop_ranges"]

    # Calling with a different exclude on the same names must rebuild rather than returning stale cached meta
    m_other = geometry.build_geometry(out, npz, tsv, exclude=("OTHER",), names=(geometry.BIN, geometry.META))
    assert m_other["excluded"] == ["OTHER"] and "OTHER" not in m_other["pop_ranges"]


# ---------------------------------------------------------------- MED-25g: fly_replay honors explicit start_day on non-Solana
def test_med25g_replay_applies_other_chain_lead_only_when_start_day_is_none(monkeypatch):
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_replay.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    # Huge other_chain_lead would raise "needs more than ..." if mistakenly applied when start_day is explicit!
    monkeypatch.setattr(fly_replay, "other_chain_lead", lambda: 999)

    ds = _market_ds(days=14, per_day=200, seed=3)
    ds.chain = np.full(len(ds.y), "rh", dtype=object)
    torch.manual_seed(0)
    fly, boot = fly_selector.bootstrap(ds, ds.days[9], epochs=1, graph=_tiny_graph(), device="cpu")

    # Explicit start_day=9 succeeds and starts at ds.days[9] despite other_chain_lead() == 999
    out = fly_replay.run(ds=ds, fly=fly, boot=boot, start_day=9, configs=[(0.0, math.inf)], save_verdict=False)
    assert out["S"] == str(ds.days[9])

    # When start_day is None, other_chain_lead() IS applied -> raises corpus-length RuntimeError
    with pytest.raises(RuntimeError, match="the replay needs more than"):
        fly_replay.run(ds=ds, fly=fly, boot=boot, start_day=None, configs=[(0.0, math.inf)], save_verdict=False)


# ---------------------------------------------------------------- MED-25h: PlasticBank select / drop_fill / load_state
def test_med25h_plastic_bank_select_drop_fill_and_all_false_load_state():
    torch.manual_seed(0)
    net = fly_selector.FlyNet(_tiny_graph(), obs_dim=5, device="cpu")
    with torch.no_grad():
        net.mb_norm.running_mean.uniform_(-0.2, 0.2)
        net.mb_norm.running_var.uniform_(0.05, 0.3)
        net.c_free.uniform_(-0.3, 0.3)
        net.gain.uniform_(0.8, 1.2)
    net.eval()
    with torch.no_grad():
        y_dn, u0, k = net.forward_parts(torch.randn(64, 5) * 2)

    bank = plastic.PlasticBank(net, [(0.0, math.inf), (1e-3, 7.0)], fly_selector.SCALE, step_cap=1e9)
    bank.estimate_nu(y_dn, u0, k)
    info = bank.choose_fill(u0, k, None, range_min=0.05)
    assert info and bool(bank.fill.any())
    fill_cols = bank.fill[0].clone()
    rest_cols = bank.learn[0] & ~fill_cols
    rho = info[0]["outcome_rate_x"]
    assert rho > 1.0
    assert torch.allclose(bank.alpha[1, rest_cols], torch.full((int(rest_cols.sum()),), 1e-3 * rho))

    # 1. select(1) preserves boosted alpha and half_life_s!
    bank.half_life_s[1, fill_cols] = 2.0 * plastic.DAY_S
    sel = bank.select(1)
    assert torch.allclose(sel.alpha[0], bank.alpha[1])
    assert torch.allclose(sel.half_life_s[0], bank.half_life_s[1])

    # 2. drop_fill() restores alpha back to unscaled 1e-3 (even if fill cols had custom FLY_FILL_ALPHA)
    sel.alpha[0, fill_cols] = 0.05
    sel.drop_fill()
    assert not bool(sel.fill.any())
    assert torch.allclose(sel.alpha[0, sel.learn[0]], torch.full((int(sel.learn[0].sum()),), 1e-3), atol=1e-7)
    assert torch.allclose(sel.half_life_s[0, sel.learn[0]], torch.full((int(sel.learn[0].sum()),), 7.0 * plastic.DAY_S))

    # Also after state() -> load_state() -> drop_fill() roundtrip
    other = plastic.PlasticBank(net, [(0.0, math.inf), (1e-3, 7.0)], fly_selector.SCALE)
    other.load_state(bank.state())
    other.drop_fill()
    assert not bool(other.fill.any())
    assert torch.allclose(other.alpha[1, other.learn[0]], torch.full((int(other.learn[0].sum()),), 1e-3), atol=1e-7)

    # 3. load_state() with an all-False "fill" clears existing non-empty fill pathways!
    no_fill_bank = plastic.PlasticBank(net, [(0.0, math.inf), (1e-3, 7.0)], fly_selector.SCALE)
    no_fill_bank.estimate_nu(y_dn, u0, k)
    assert not bool(no_fill_bank.fill.any())
    assert bool(bank.fill.any())
    bank.load_state(no_fill_bank.state())
    assert not bool(bank.fill.any())


# ---------------------------------------------------------------- MED-25i: tools/strategy_study/study.py
def test_med25i_strategy_study_holdout_compare_purges_filters_uni_skips_empty_and_passes_ts_array():
    study_path = Path(__file__).resolve().parents[1] / "tools" / "strategy_study" / "study.py"
    spec = importlib.util.spec_from_file_location("audit_study_mod", study_path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)

    d_train = date(2026, 9, 10)
    d_purge = date(2026, 9, 11)   # trained_through + 1 day -> MUST be skipped!
    d_empty = date(2026, 9, 12)   # all rows out of universe -> MUST be skipped without IndexError!
    d_valid = date(2026, 9, 13)   # has 2 in-universe rows at different timestamps + 1 out-of-universe row
    holdout_days = [d_train, d_purge, d_empty, d_valid]

    days = np.array([d_train, d_purge, d_empty, d_valid, d_valid, d_valid], dtype=object)
    od = np.array([d.toordinal() for d in days], dtype=np.int64)
    ts = np.array([100.0, 200.0, 300.0, 1000.0, 5000.0, 9000.0], dtype=np.float64)
    uni = np.array([True, True, False, True, False, True], dtype=bool)
    X = np.arange(12, dtype=np.float32).reshape(6, 2)
    ds = SimpleNamespace(X=X, ts=ts, cols=["f0", "f1"])

    calls: list[tuple[np.ndarray, object]] = []

    class _FakeModel:
        trained_through = str(d_train)

        def decide(self, X_in, cols, t_in, chain=None):
            calls.append((np.asarray(t_in).copy(), chain))
            return {
                "score": np.full(len(X_in), 0.1),
                "threshold": np.full(len(X_in), 0.05),
                "allow": np.ones(len(X_in), dtype=bool),
                "hold_s": np.full(len(X_in), 7200.0),
            }

    rows_all, holds_all = study._compare_selector_holdout(ds, od, uni, holdout_days, _FakeModel(), "sol")
    assert len(calls) == 1
    assert np.array_equal(calls[0][0], np.array([1000.0, 9000.0]))  # per-row ts array, only in-universe rows of d_valid!
    assert calls[0][1] == "sol"
    assert len(rows_all) == 1 and rows_all[0].tolist() == [3, 5]
    assert holds_all[0].tolist() == [7200.0, 7200.0]


# ---------------------------------------------------------------- LOW-03g: matched_pair CACHE_DIR restore & chain checks
def test_low03g_matched_pair_restores_cache_dir_and_verifies_chain_on_resume(tmp_path, monkeypatch):
    orig_cache = S.CACHE_DIR

    # 1. Restores S.CACHE_DIR even when fit_stack raises
    monkeypatch.setattr(S, "fit_stack", lambda ds, stop: (_ for _ in ()).throw(RuntimeError("boom")))
    ds_stub = SimpleNamespace(days=[date(2026, 9, 1), date(2026, 9, 2)])
    with pytest.raises(RuntimeError, match="boom"):
        matched_pair._selector(ds_stub, tmp_path / "run1", None, chain="sol")
    assert S.CACHE_DIR == orig_cache

    # 2. Refuses resuming selector.skops trained for a different chain
    run_dir = tmp_path / "run2"
    run_dir.mkdir()
    m_sol = SimpleNamespace(trained_through="2026-09-02", metrics={"chain": "sol"}, blind={"holdout_days": ["2026-09-01", "2026-09-02"]})
    (run_dir / "selector.skops").write_bytes(b"stub")
    monkeypatch.setattr(model_io, "load_selector", lambda path, allow_root=None: m_sol)
    with pytest.raises(RuntimeError, match="was fit for chain 'sol', not 'rh'"):
        matched_pair._selector(ds_stub, run_dir, None, chain="rh")

    # 3. Refuses resuming fly_blind/note.json trained for a different chain
    fly_dir = run_dir / "fly_blind"
    fly_dir.mkdir()
    (fly_dir / "fly.pt").write_bytes(b"stub")
    (fly_dir / "note.json").write_text(json.dumps({"chain": "sol"}))
    monkeypatch.setattr(fly_selector, "matched_teacher", lambda ds, models, exclude_days=None: ("t", np.ones(2, bool), "note"))
    with pytest.raises(RuntimeError, match="was trained for chain 'sol', not 'rh'"):
        matched_pair._fly(ds_stub, run_dir, "fly_blind", {}, None, 1, None, None, chain="rh")


# ---------------------------------------------------------------- LOW-03h: wallet_skill filters blocked pools, reserve & 50x price band
def test_low03h_wallet_skill_applies_blocked_pools_reserve_and_price_band(tmp_path, monkeypatch):
    D = date(2026, 9, 5)
    monkeypatch.setattr(config, "REPLAY_DIR", tmp_path / "replay")
    monkeypatch.setattr(mature, "MATURE_DIR", tmp_path / "mature")
    monkeypatch.setattr(mature, "MATURE_FEAT_DIR", tmp_path / "feat")

    import contextlib
    from fly_trader.train import corpus_meta
    monkeypatch.setattr("fly_trader.db.connection.transaction", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(corpus_meta, "pumpfun_graduates", lambda conn: [])
    monkeypatch.setattr(corpus_meta, "blocked_pool_ids", lambda conn: ["BAD_POOL"])

    t0 = datetime(D.year, D.month, D.day, 12, 0, tzinfo=timezone.utc)
    (tmp_path / "replay" / D.isoformat()).mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "ts": pa.array([t0 + timedelta(seconds=k * 5) for k in range(5)], pa.timestamp("ms", tz="UTC")),
                "slot": pa.array([1, 2, 3, 4, 5], pa.int64()),
                "pool": ["pump-amm"] * 5,
                "pool_id": ["OK_POOL", "BAD_POOL", "OK_POOL", "OK_POOL", "OK_POOL"],
                "mint": ["Spump"] * 5,
                "trader": ["W_GOOD", "W_BLOCKED", "W_LOW_RESQ", "W_HIGH_RESQ", "W_OUTLIER"],
                "side": pa.array([1, 1, 1, 1, 1], pa.int8()),
                "sol": [1.0, 1.0, 1.0, 1.0, 1.0],
                "price": [1.0, 1.0, 1.0, 1.0, 100.0],               # W_OUTLIER is 100x (> 50x) median of previous legs (1.0)
                "quote_in_pool": [50.0, 50.0, 0.0001, 200000.0, 50.0],
            }
        ),
        tmp_path / "replay" / D.isoformat() / "12_trades.parquet",
    )
    for d in (D, D + timedelta(days=1)):
        mins = [datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone.utc) + timedelta(minutes=k) for k in range(300)]
        mature.write_part(
            pa.table({"mint": ["Spump"] * 300, "ts": pa.array(mins, pa.timestamp("us", tz="UTC")), "close": [1.2] * 300}),
            tmp_path / "mature" / f"{d}.parquet",
            mature.AGG_VERSION,
        )
        mature.write_part(
            pa.table({"mint": ["Spump"] * 300, "ts": pa.array(mins, pa.timestamp("us", tz="UTC")), "exit_cost_0p1": [0.01] * 300}),
            tmp_path / "feat" / d.isoformat() / "part.parquet",
            mature.FEATURE_VERSION,
        )

    assert wallet_skill.build_wallet_day(D, out_dir=tmp_path / "wd") > 0
    wallets = set(pq.read_table(tmp_path / "wd" / f"{D}.parquet").to_pandas()["wallet"].tolist())
    assert wallets == {"W_GOOD"}


# ---------------------------------------------------------------- LOW-03j & CLEAN-05d: brain hygiene & dead code removal
def test_low03j_and_clean05d_brain_hygiene_and_dead_code_deleted(tmp_path, monkeypatch):
    # 1. activity.quantise handles NaN / +inf / -inf cleanly without warnings
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        q = activity.quantise(np.array([float("nan"), float("inf"), float("-inf"), 0.5]))
    assert q.dtype == np.int8 and q.tolist() == [0, 127, -127, 64]
    assert not w

    # 2. device.rows_for never exceeds ceiling even when ceiling < MIN_ROWS
    assert device.rows_for(1_000_000, 40_000, ceiling=8, free=0) == 8
    assert device.rows_for(100, 80, ceiling=8, free=10**12) == 8

    # 3. device.empty_cache calls torch.mps.empty_cache on MPS
    mps_cleared: list[bool] = []
    monkeypatch.setattr(torch, "mps", SimpleNamespace(empty_cache=lambda: mps_cleared.append(True)), raising=False)
    device.empty_cache(torch.device("mps"))
    assert mps_cleared == [True]

    # 4. connectome photoreceptor_rows error message references brain/connectome_build.py
    fake_g = SimpleNamespace(pop_ranges={"VISUAL": (0, 2)}, flybrain_group=None, flybrain_group_names=[])
    with pytest.raises(ValueError, match="brain/connectome_build.py"):
        connectome.photoreceptor_rows(fake_g)

    # 5. connectome_build._atomic_write_text writes atomically with no leftover temp files
    target = tmp_path / "current.txt"
    connectome_build._atomic_write_text(target, "fafb783_abc.npz\n")
    assert target.read_text() == "fafb783_abc.npz\n"
    assert [p.name for p in tmp_path.iterdir()] == ["current.txt"]

    # 6. CLEAN-05d: dead code deleted
    assert not hasattr(selector, "main_single")
    assert not hasattr(fly_selector.FlyModel, "universe")
    assert not hasattr(mature, "_retire")
