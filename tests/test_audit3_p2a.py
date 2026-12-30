"""Wave 2 · Track P2-A regression tests (Public Brain, Training Pipeline, Ingest & Stream Relay).

Covers every finding in Track P2-A strictly offline (FLY_TRADER_TESTING=1):
- HIGH-24: strategies.decide() 3-tier priority (allowed > blocked ON > switched OFF) matching system_pick()
- HIGH-25: stream_relay/relay.py:trim + pumpstream._safe_int + RelayFeed per-event isolation & monotonic next_seq
- HIGH-26: PlasticBank.predict(now=...) + fly_replay decay_to(now) before _eval_tags_e2e and scoring
- HIGH-27: fly_calibrate & strategies forward return_cap to sizing.build_table; train_fly per-row label_ts purge
- HIGH-35: strategies.Score.__post_init__ rejects unknown gate strings
- MED-20:  fly_replay coupled E2E evaluation pass when NS > 1 selects heterogeneous per-strategy configs
- MED-21:  mature._resolve_agg_dir detects RH & ELY feature dirs and skill/agg staleness without src_dir
- MED-22:  pipeline.run() re-reads fresh state() mid-run and preserves concurrent fly_requested / fly_requested_chains
- MED-23:  replay_pull.parse_hour clamps >127 breakdown legs and safely coerces block/decimals
- MED-24:  matched_pair shares selector.build_chain_dataset (train_days, pf_min) and emits groups/train_window_days/pf_min
- MED-25:  helius_feed._fetch_round round-robin & build() migrate/createPool ordering + non-'pump' graduate pricing
- MED-26:  PlasticBank.drop_fill() preserves per-strategy base alphas across select_per_strategy & state round-trip
- LOW-06:  corpus_meta._outcomes guards p0 <= 0 / non-finite close values
- LOW-07:  connectome._scale_for resolves path.parent/scale.json and checks content_sha256
- LOW-08:  corpus_features._commit_parts promotes parquet before DB commit and unlinks on rollback
- LOW-09:  pipeline._external_command_pids matches commands cleanly
- CLEAN-04: decisions._exit_cost_arrays shared by _label_exit_cost and decisions.build
- CLEAN-05: brain/pathways.py allow_root=config.BRAIN_DIR default; brain/activity.py PID+tid temp file
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import os
import struct
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import orjson
import zstandard

from fly_trader import config
from fly_trader.agent import sizing
from fly_trader.brain import activity, connectome as cn, pathways, plastic
from fly_trader.ingest import helius_feed, pumpstream, relay_feed, replay_pull
from fly_trader.market.features import FEATURE_VERSION, FEATURES
from fly_trader.train import (
    corpus_features,
    corpus_meta,
    decisions,
    fly_calibrate,
    fly_replay,
    fly_selector,
    matched_pair,
    mature,
    model_io,
    pipeline,
    scaling,
    selector,
    strategies,
)
from tests.test_fly_distill import _graph as _distill_graph


def _load_relay_mod():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("stream_relay_p2a", root / "stream_relay" / "relay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- HIGH-24
def test_high24_decide_allowed_beats_blocked_sibling():
    class DummyModel:
        def __init__(self, val: float):
            self.val = val

        def predict(self, X):
            return np.full(len(X), self.val, dtype=np.float64)

    class IdentityScaler:
        def transform(self, X):
            return np.asarray(X, dtype=np.float32)

    cols = ["f0", "age_known", "log_age_h"]
    X = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    t_h12 = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc).timestamp()

    spec = strategies.StackSpec(
        name="test",
        strategies={"A": {"holds": (60,)}, "B": {"holds": (60,)}},
        base_mask=lambda name, X_, c_, high: np.ones(len(X_), bool),
        trigger_value=lambda name, X_, c_: np.ones(len(X_), float),
        groups={},
        legacy_cols=["f0"],
        ev_hold=60,
        in_universe=lambda X_, c_: np.ones(len(X_), bool),
        label=lambda ds, H: ds.fwd_pess,
        hold_s=lambda ds, H: H * 60.0,
        oos=lambda *a, **k: None,
    )

    strat_a = {
        "gbm": DummyModel(0.20), "scaler": IdentityScaler(), "cols": ["f0"],
        "line": 0.05, "hold_min": 60, "thr": {}, "high": None,
        "hours": [12], "regimes": None, "sizing": [],
    }
    strat_b = {
        "gbm": DummyModel(0.10), "scaler": IdentityScaler(), "cols": ["f0"],
        "line": 0.05, "hold_min": 60, "thr": {}, "high": None,
        "hours": None, "regimes": None, "sizing": [],
    }

    ds = SimpleNamespace(
        X=X, y=np.array([1], np.int8), fwd_pess=np.array([0.15], np.float32),
        ts=np.array([t_h12], np.float64), cols=cols,
        chains=lambda: np.array(["sol"], dtype=object),
    )
    fit_a = strategies.StrategyFit(name="A", cols=["f0"], hold_min=60, thr={}, high=None, oos=np.array([0.20]), line=0.05, hours=[12], spec=spec)
    fit_b = strategies.StrategyFit(name="B", cols=["f0"], hold_min=60, thr={}, high=None, oos=np.array([0.10]), line=0.05, hours=None, spec=spec)
    pick_wf, _, _, who_wf = strategies.system_pick(ds, [fit_a, fit_b], np.array([True]), np.array([True]), "score")
    assert pick_wf[0] and who_wf[0] == 1

    # Both strategy iteration orders must choose allowed B over higher-scoring blocked A
    for order_dict in ({"A": strat_a, "B": strat_b}, {"B": strat_b, "A": strat_a}):
        dec = strategies.decide({"combine": "score", "strategies": order_dict, "veto": None}, X, cols, t_h12, spec=spec)
        assert dec["strategy"][0] == "B" and bool(dec["allow"][0]) is True and dec["reason"][0] == "trade"

    # When both ON strategies are blocked, higher-scoring blocked ON strategy still wins with its informative reason
    strat_b_blocked = {**strat_b, "hours": [12]}
    dec_both = strategies.decide({"combine": "score", "strategies": {"B": strat_b_blocked, "A": strat_a}, "veto": None}, X, cols, t_h12, spec=spec)
    assert dec_both["strategy"][0] == "A" and bool(dec_both["allow"][0]) is False and "hour 12" in dec_both["reason"][0]

    # Blocked ON still beats higher-scoring switched OFF
    per = {
        "off_high": {"trig": np.array([True]), "score": np.array([0.50]), "allow": np.array([False]), "why": np.array(["off_high off by setting"], dtype=object),
                     "line": 0.05, "hold_min": 60, "sizing": [], "pclean": np.array([np.nan]), "clean_on": np.array([False]), "clean": None, "off": np.array([True])},
        "on_blocked": {"trig": np.array([True]), "score": np.array([0.10]), "allow": np.array([False]), "why": np.array(["hour 12 UTC gated"], dtype=object),
                       "line": 0.05, "hold_min": 60, "sizing": [], "pclean": np.array([np.nan]), "clean_on": np.array([False]), "clean": None, "off": np.array([False])},
    }
    dec_rank = strategies.decide({"combine": "score", "strategies": {}}, X, cols, t_h12, spec=spec, per=per)
    assert dec_rank["strategy"][0] == "on_blocked" and dec_rank["reason"][0] == "hour 12 UTC gated"


# ---------------------------------------------------------------- HIGH-27 & HIGH-35
def test_high27_return_cap_forwarded_in_calibrate_and_strategies(monkeypatch):
    # 1. fly_calibrate(..., return_cap=None) preserves tail payoffs (+9.0 on 10c binary) in sizing.build_table
    n = 100
    ts = np.arange(n, dtype=np.float64) * 3600.0
    mint = np.array([f"M{i}" for i in range(n)], dtype=object)
    scores = np.linspace(0.05, 0.25, n)
    rets = np.where(np.arange(n) % 5 == 0, 9.0, -1.0)
    cal = fly_calibrate.calibrate(ts, mint, 60.0, scores, rets, rule="match", target_trades=n, return_cap=None)
    assert cal.mean == pytest.approx(1.0)
    assert cal.sizing and all(b["kelly"] > 0.10 for b in cal.sizing)

    # 2. Verify strategies._fit_stack_inner passes return_cap=cap_sp to sizing.build_table
    seen_caps = []
    real_bt = sizing.build_table

    def spy_bt(m, r, *a, **kw):
        seen_caps.append(kw.get("return_cap", "MISSING"))
        return real_bt(m, r, *a, **kw)

    monkeypatch.setattr(sizing, "build_table", spy_bt)
    # Minimal 30-day binary-like dataset (> 21d warmup) with return_cap=None and gate='significance'
    rng = np.random.default_rng(7)
    n_days, per_day = 30, 20
    N = n_days * per_day
    d0 = date(2026, 7, 1)
    days = np.array([d0 + timedelta(days=i // per_day) for i in range(N)], dtype=object)
    ts_arr = np.array([datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() + 1800 * (i % per_day) for i, d in enumerate(days)])
    X = rng.normal(size=(N, 2)).astype(np.float32)
    fwd = np.where(rng.random(N) < 0.25, 9.0, -1.0).astype(np.float32)
    ds = decisions.DecisionSet(
        X=X, y=(fwd > 0).astype(np.int8), fwd=fwd, fwd_pess=fwd, day=days, ts=ts_arr,
        mint=np.array([f"K{i}" for i in range(N)], dtype=object), cols=["f0", "f1"], horizon_s=60.0,
    )
    ds.gate = "significance"
    ds.return_cap = None
    sp = strategies.StackSpec(
        name="binary_test",
        strategies={"ev": {"holds": ("taker",), "highs": (None,)}},
        base_mask=lambda name, X_, c_, high: np.ones(len(X_), bool),
        trigger_value=lambda name, X_, c_: np.ones(len(X_), float),
        groups={},
        legacy_cols=["f0", "f1"],
        ev_hold="taker",
        in_universe=lambda X_, c_: np.ones(len(X_), bool),
        label=lambda d_, H: d_.fwd_pess,
        hold_s=lambda d_, H: 60.0,
        oos=lambda d_, rows, y, ci, H, stop, label: np.full(len(d_.y), 0.20, np.float32),
    )
    monkeypatch.setattr(strategies, "_min_trades", lambda: 5)
    monkeypatch.setattr(strategies, "HOLDOUT_DAYS", 0)
    monkeypatch.setattr(strategies, "SIGN_ALPHA", 1.0)
    monkeypatch.setattr(strategies, "fit_strategy", lambda d_, name, cols, uni, sel, day0, stop, spec=None, holds=None: strategies.StrategyFit(
        name=name, cols=cols, hold_min="taker", thr={}, high=None, oos=np.full(len(d_.y), 0.20, np.float32),
        line=0.05, selection={"admissible": True, "base_ok": True, "n": 100}, spec=sp,
    ))
    monkeypatch.setattr(strategies, "fit_meta", lambda *a, **k: (np.zeros(N), None, {"selection": None, "trials": 1, "unfiltered": True}))
    monkeypatch.setattr(strategies, "fit_veto", lambda *a, **k: None)
    strategies.fit_stack(ds, stop=None, spec=sp)
    assert seen_caps and seen_caps[0] is None


def test_high35_score_rejects_unknown_gate():
    for valid in ("memecoin", "significance", "perps"):
        sc = strategies.Score(n=10, gate=valid)
        assert sc.gate == valid
    for bad in ("kalshi-holdout-and-brier-mkt-v1", "unknown", "", None):
        with pytest.raises(ValueError, match="unknown Score gate"):
            strategies.Score(n=10, gate=bad)


def test_high27_train_fly_purges_per_row_label_ts(monkeypatch):
    # 60% 1-day holds, 40% 7-day holds -> median horizon_s = 1 day, yet 7-day rows must NOT leak into val_start!
    t0 = 1_790_000_000.0
    n = 1000
    ts = t0 + np.arange(n, dtype=np.float64) * 3600.0
    holds = np.where(np.arange(n) % 10 < 6, 86400.0, 7 * 86400.0)
    label_ts = ts + holds + 60.0
    days = np.array([datetime.fromtimestamp(t, timezone.utc).date() for t in ts], dtype=object)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    fwd = rng.normal(0.01, 0.05, size=n).astype(np.float32)
    ds = decisions.DecisionSet(
        X=X, y=(fwd > 0).astype(np.int8), fwd=fwd, fwd_pess=fwd, day=days, ts=ts,
        mint=np.array([f"M{i}" for i in range(n)], dtype=object), cols=[f"f{i}" for i in range(4)],
        horizon_s=float(np.median(holds)),
    )
    ds.label_ts = label_ts
    # Also mark one training candidate with NaN label_ts to verify fail-closed exclusion
    ds.label_ts[10] = float("nan")

    teacher = SimpleNamespace(
        scaler=scaling.RobustScaler.fit(X),
        score=lambda X_in: np.full(len(X_in), 0.1, dtype=np.float64),
        threshold=0.05,
    )
    # Spy on distil_rows and capture exact train/val split by wrapping _val_mse and recalibrate
    captured = {}
    orig_val_mse = fly_selector._val_mse

    def spy_val_mse(net, scaler, d_, idx, T, W, val, dev, batch):
        captured["val_start"] = float(d_.ts[idx[val]].min())
        captured["val_len"] = len(val)
        return orig_val_mse(net, scaler, d_, idx, T, W, val, dev, batch)

    train_seen = set()
    orig_fwd_all = fly_selector.FlyNet.forward_all

    def spy_fwd_all(self, x):
        return orig_fwd_all(self, x)

    # Track which rows enter training via teacher.scaler.transform during training epochs
    orig_transform = teacher.scaler.transform
    train_x_hashes = []

    def spy_transform(arr):
        train_x_hashes.append(arr.copy())
        return orig_transform(arr)

    teacher.scaler.transform = spy_transform
    monkeypatch.setattr(fly_selector, "_val_mse", spy_val_mse)
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)

    fly, info = fly_selector.train_fly(
        ds, np.ones(n, bool), teacher, epochs=2, batch=32, seed=0,
        graph=_distill_graph(), device="cpu", val_min_rows=50,
    )
    assert fly is not None and info["val_rows"] == 100
    val_start = captured["val_start"]
    # Exact expected count of purged training rows using per-row label_ts <= val_start
    tr_cand = np.arange(n - 100)
    expected_tr = tr_cand[np.isfinite(ds.label_ts[tr_cand]) & (ds.label_ts[tr_cand] <= val_start)]
    assert info["rows"] == len(expected_tr)
    # Under the old median-horizon bug, ~57 rows with 7-day label_ts > val_start leaked into info["rows"]!
    median_tr = tr_cand[ds.ts[tr_cand] + ds.horizon_s <= val_start]
    assert len(expected_tr) < len(median_tr) - 30


# ---------------------------------------------------------------- HIGH-25
def test_high25_relay_poison_batch_no_loop_or_double_count():
    relay_mod = _load_relay_mod()
    now_ms = int(time.time() * 1000)

    # 1. relay.trim validates/coerces block cleanly
    ev_bad_block = {
        "action": "create", "pool": "pump", "mint": "BadBlockpump", "txSigner": "CreatorB",
        "signature": "sig_bad_2", "timestamp": now_ms, "block": "not_a_number",
    }
    trimmed = relay_mod.trim(ev_bad_block)
    assert "block" not in trimmed
    assert relay_mod.trim({**ev_bad_block, "block": "12345"})["block"] == 12345
    assert relay_mod.trim({**ev_bad_block, "block": 99})["block"] == 99
    assert "block" not in relay_mod.trim({**ev_bad_block, "block": True})
    assert "block" not in relay_mod.trim({**ev_bad_block, "block": -1})

    # 2. pumpstream._safe_int prevents ValueError even if untrimmed poison block reaches Aggregator directly
    agg = pumpstream.Aggregator()
    agg.ingest(ev_bad_block)
    assert agg.curve["BadBlockpump"]["slot"] == 0
    agg.ingest({
        "action": "buy", "pool": "pump", "mint": "BadBlockpump", "txSigner": "Buyer1",
        "signature": "sig_c_1", "timestamp": now_ms, "block": "bad_slot", "tokenAmount": 100.0,
    })
    assert agg.curve["BadBlockpump"]["wallets"]["Buyer1"][0] == 0

    # 3. RelayFeed isolates per-event exceptions from emit() AND advances next_seq monotonically without double-counting
    agg2 = pumpstream.Aggregator()
    ev_good_1 = {
        "action": "buy", "pool": "pump-amm", "mint": "GoodTokenpump", "quoteMint": pumpstream.WSOL,
        "poolId": "POOL1", "price": 1e-4, "quoteInPool": 80.0, "quoteAmount": 1.0,
        "txSigner": "TraderA", "signature": "sig_good_1", "timestamp": now_ms, "block": 100,
        "breakdown": [{"action": "buy", "trader": "TraderA", "quoteAmount": 1.0}],
    }
    ev_poison = {"action": "poison", "signature": "sig_poison", "timestamp": now_ms}
    ev_good_2 = {**ev_good_1, "signature": "sig_good_2", "quoteAmount": 2.0,
                 "breakdown": [{"action": "buy", "trader": "TraderB", "quoteAmount": 2.0}]}

    def flaky_emit(evs, src):
        for e in evs:
            if e.get("action") == "poison":
                raise ValueError("simulated poison event failure")
            agg2.ingest_from(e, src)

    rf = relay_feed.RelayFeed(flaky_emit)
    agg2.feed = rf
    rf.on_message({"hello": {"version": 1, "next": 10, "oldest": 10}})
    batch = {"from": 10, "wm": now_ms / 1000.0, "up": True, "events": [ev_good_1, ev_poison, ev_good_2]}
    rf.on_message(batch)
    assert rf.next_seq == 13
    assert rf.stats["events"] == 2 and rf.stats["emit_errors"] == 1
    m = (int(now_ms // 1000) // 60) * 60
    row = agg2.row(m, "GoodTokenpump")
    assert row.buy == pytest.approx(3.0) and row.nb == 2

    # Replaying the exact same batch on reconnect is skipped cleanly (zero double-counting!)
    rf.on_message(batch)
    assert rf.stats["stale_batches"] == 1 and agg2.row(m, "GoodTokenpump").buy == pytest.approx(3.0) and agg2.row(m, "GoodTokenpump").nb == 2


# ---------------------------------------------------------------- HIGH-26, MED-20, MED-26
def test_high26_plastic_predict_now_and_replay_decay_before_e2e_and_scoring(monkeypatch):
    torch.manual_seed(0)
    g = _distill_graph()
    net = fly_selector.FlyNet(g, obs_dim=6, device="cpu", n_strategies=2)
    sc = scaling.RobustScaler.fit(np.random.default_rng(0).normal(size=(64, 6)).astype(np.float32))
    fly = fly_selector.FlyModel(
        net, sc, [f"f{i}" for i in range(6)], 60,
        rules={"s0": {"hold_min": 60, "line": 0.0, "thr": {}, "high": None},
               "s1": {"hold_min": 60, "line": 0.0, "thr": {}, "high": None}},
    )
    X = np.random.default_rng(1).normal(size=(8, 6)).astype(np.float32)
    Y, u0, k = fly.parts_all(X)

    # 1. PlasticBank.predict(..., now=t1) decays D before scoring; now=None preserves backward compatibility
    bk = plastic.PlasticBank(net, [(0.05, 1.0)], fly_selector.SCALE, nu=1.0, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
    w0 = net.w_km().detach()
    bk.D[0] = 0.40 * w0
    bk.t_last = 1000.0
    s_before, _ = bk.predict(Y[:, 0], u0, k)
    assert torch.allclose(bk.D[0], 0.40 * w0)  # now=None does not decay
    s_after, _ = bk.predict(Y[:, 0], u0, k, now=1000.0 + plastic.DAY_S)
    assert torch.allclose(bk.D[0], 0.20 * w0, atol=1e-6)  # decayed by 1 half-life
    assert not torch.allclose(s_before, s_after)

    # 2. fly_replay.run() calls decay_to(now) BEFORE _eval_tags_e2e AND before scoring
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(config, "FLY_FILL_PATHWAY", False)
    monkeypatch.setattr(fly_calibrate, "RULE", "total")
    monkeypatch.setattr(fly_replay.prog, "update", lambda *a, **k: None)
    n_days, per_day = 6, 40
    N = n_days * per_day
    d0 = date(2026, 9, 1)
    days = np.array([d0 + timedelta(days=i // per_day) for i in range(N)], dtype=object)
    ts = np.array([datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() + 1800.0 * (i % per_day) for i, d in enumerate(days)])
    rng = np.random.default_rng(2)
    X_ds = rng.normal(size=(N, 6)).astype(np.float32)
    fwd = rng.normal(0.05, 0.02, size=N).astype(np.float32)
    ds = decisions.DecisionSet(
        X=X_ds, y=(fwd > 0).astype(np.int8), fwd=fwd, fwd_pess=fwd, day=days, ts=ts,
        mint=np.array([f"M{i % 20}" for i in range(N)], dtype=object), cols=[f"f{i}" for i in range(6)],
        horizon_s=3600.0, fwd_h={60: fwd.copy()},
    )
    fly1 = fly_selector.FlyModel(
        fly_selector.FlyNet(g, obs_dim=6, device="cpu", n_strategies=1),
        scaling.RobustScaler.fit(X_ds), [f"f{i}" for i in range(6)], 60,
        rules={"ev": {"hold_min": 60, "line": -1.0, "thr": {}, "high": None}},
        lines={"ev": -1.0},
    )
    monkeypatch.setattr(fly1, "triggers", lambda X_, c_: np.ones((len(X_), 1), bool))
    monkeypatch.setattr(selector, "in_universe", lambda X_, c_, **kw: np.ones(len(X_), bool))
    monkeypatch.setattr(fly_replay, "_recalibrate", lambda *a, **k: None)

    checked_e2e = []
    real_e2e = fly_replay._eval_tags_e2e

    def spy_e2e(fly_, bk_, X_all_, tags_, teacher_mode_):
        # t_last MUST already have been decayed up to >= max tag due time before _eval_tags_e2e runs!
        assert bk_.t_last is not None and bk_.t_last >= float(tags_.ts.max()) + 3600.0 + fly_replay.LABEL_LAG_S - 1e-6
        checked_e2e.append(bk_.t_last)
        return real_e2e(fly_, bk_, X_all_, tags_, teacher_mode_)

    monkeypatch.setattr(fly_replay, "_eval_tags_e2e", spy_e2e)
    fly_replay.run(ds=ds, fly=fly1, boot={}, start_day=2, configs=[(0.0, math.inf), (1e-2, 1.0)], save_verdict=False)
    assert len(checked_e2e) > 0


def test_med20_e2e_heterogeneous_configs_coupled_eval(monkeypatch):
    """When NS > 1 selects heterogeneous configs (e.g. [0, 1]), fly_replay runs a coupled E2E pass on the combined D bank."""
    torch.manual_seed(0)
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(config, "FLY_FILL_PATHWAY", False)
    monkeypatch.setattr(fly_calibrate, "RULE", "total")
    monkeypatch.setattr(fly_replay.prog, "update", lambda *a, **k: None)

    g = _distill_graph()
    net = fly_selector.FlyNet(g, obs_dim=6, device="cpu", n_strategies=2)
    n_days, per_day = 6, 40
    N = n_days * per_day
    d0 = date(2026, 9, 1)
    days = np.array([d0 + timedelta(days=i // per_day) for i in range(N)], dtype=object)
    ts = np.array([datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() + 1800.0 * (i % per_day) for i, d in enumerate(days)])
    rng = np.random.default_rng(4)
    X_ds = rng.normal(size=(N, 6)).astype(np.float32)
    fwd = np.full(N, 0.08, dtype=np.float32)
    ds = decisions.DecisionSet(
        X=X_ds, y=np.ones(N, np.int8), fwd=fwd, fwd_pess=fwd, day=days, ts=ts,
        mint=np.array([f"M{i}" for i in range(N)], dtype=object), cols=[f"f{i}" for i in range(6)],
        horizon_s=3600.0, fwd_h={60: fwd.copy()},
    )
    fly = fly_selector.FlyModel(
        net, scaling.RobustScaler.fit(X_ds), [f"f{i}" for i in range(6)], 60,
        rules={"s0": {"hold_min": 60, "line": -1.0, "thr": {}, "high": None},
               "s1": {"hold_min": 60, "line": -1.0, "thr": {}, "high": None}},
        lines={"s0": -1.0, "s1": -1.0},
    )
    monkeypatch.setattr(fly, "triggers", lambda X_, c_: np.ones((len(X_), 2), bool))
    monkeypatch.setattr(selector, "in_universe", lambda X_, c_, **kw: np.ones(len(X_), bool))
    monkeypatch.setattr(fly_replay, "_recalibrate", lambda *a, **k: None)
    monkeypatch.setattr(fly_replay, "MIN_TRADES", 5)

    # Force selection half to pick heterogeneous [0, 1] (Strategy 0 frozen, Strategy 1 plastic)
    orig_verdict = fly_replay._verdict
    coupled_calls = []

    def spy_verdict(*a, **kw):
        real_cfn = kw.get("coupled_eval_fn")
        assert real_cfn is not None

        def wrapped_cfn(ch, choice_ch):
            res = real_cfn(ch, choice_ch)
            coupled_calls.append((ch, list(choice_ch), res))
            return res

        kw["coupled_eval_fn"] = wrapped_cfn
        # Manipulate scores on selection half so s0 prefers config 0 (frozen) and s1 prefers config 1 (plastic)
        scores = a[4]
        live_from = a[3]
        days_r = sorted(set(ds.day[a[1][live_from:]].tolist()))
        sel_days = days_r[: len(days_r) // 2]
        sel_pos = (np.arange(len(a[1])) >= live_from) & np.isin(ds.day[a[1]], sel_days)
        scores[0, 0, sel_pos] = 1.0     # s0 frozen wins sel
        scores[1, 0, sel_pos] = -5.0    # s0 plastic takes 0 trades on sel -> frozen wins
        scores[0, 1, sel_pos] = -5.0    # s1 frozen takes 0 trades on sel
        scores[1, 1, sel_pos] = 1.0     # s1 plastic wins sel
        return orig_verdict(*a, **kw)

    monkeypatch.setattr(fly_replay, "_verdict", spy_verdict)
    out = fly_replay.run(ds=ds, fly=fly, boot={}, start_day=2, configs=[(0.0, math.inf), (5e-2, 7.0)], save_verdict=False)
    assert len(coupled_calls) == 1
    ch, choice_ch, sc_coupled = coupled_calls[0]
    assert ch == "sol" and choice_ch == [0, 1]
    assert sc_coupled is not None and sc_coupled.shape == (2, len(ds.y))
    assert out["chains"]["sol"]["coupled_eval"] is True
    # Verify that coupled Strategy 0 scores actually differ from decoupled frozen scores (proving E2E cross-strategy D propagation ran!)
    days_r = sorted(set(ds.day[ds.ts >= datetime(2026, 9, 3, tzinfo=timezone.utc).timestamp()].tolist()))
    ev_days = days_r[len(days_r) // 2:]
    ev_mask = np.isin(ds.day, ev_days)
    assert np.isfinite(sc_coupled[0, ev_mask]).any()
    # Recompute exact frozen scores for Strategy 0 on ev_mask and confirm coupled pass differs via Strategy 1's D
    Y_ev, u_ev, _ = fly.parts_all(ds.X[ev_mask])
    bk_fr = plastic.PlasticBank(net, [(0.0, math.inf)], fly_selector.SCALE, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
    fr_s0 = bk_fr.frozen(Y_ev[:, 0], u_ev, s=np.zeros(int(ev_mask.sum()), int)).cpu().numpy()
    assert float(np.max(np.abs(sc_coupled[0, ev_mask] - fr_s0))) > 0.0


def test_med26_drop_fill_preserves_per_strategy_alphas_and_state_roundtrip():
    torch.manual_seed(0)
    net = fly_selector.FlyNet(_distill_graph(), obs_dim=4, device="cpu", n_strategies=2)
    bk = plastic.PlasticBank(net, [(0.0, math.inf), (1e-3, 7.0)], fly_selector.SCALE, nu=1.0,
                             learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
    sel = bk.select_per_strategy([0, 1])
    s1_cols = torch.nonzero(sel.learn[1], as_tuple=True)[0]
    sel.fill[1, s1_cols[0]] = True
    assert float(sel.alpha[0, s1_cols[1]]) == pytest.approx(1e-3, rel=1e-6)
    sel.drop_fill()
    assert float(sel.alpha[0, s1_cols[0]]) == pytest.approx(1e-3, rel=1e-6)
    assert float(sel.alpha[0, s1_cols[1]]) == pytest.approx(1e-3, rel=1e-6)
    s0_cols = torch.nonzero(sel.learn[0], as_tuple=True)[0]
    assert float(sel.alpha[0, s0_cols[0]]) == pytest.approx(0.0)

    # Round-trip state() -> load_state(), including legacy state dict without "base_alphas"
    sel2 = bk.select_per_strategy([0, 1])
    sel2.fill[1, s1_cols[0]] = True
    sel2.alpha[:, s1_cols[1:]] *= 1.5
    sel2._fill_rate_x[1] = 1.5
    st = sel2.state()
    assert "base_alphas" in st

    restored = bk.select(0)
    restored.load_state(st)
    restored.drop_fill()
    assert float(restored.alpha[0, s1_cols[0]]) == pytest.approx(1e-3, rel=1e-6)
    assert float(restored.alpha[0, s1_cols[1]]) == pytest.approx(1e-3, rel=1e-6)

    # Legacy state dict without base_alphas (and with fill_rate_x=1.0) still reconstructs Strategy 1's base alpha
    legacy_st = {k: v for k, v in st.items() if k not in ("base_alphas", "fill_rate_x")}
    restored_legacy = bk.select(0)
    restored_legacy.load_state(legacy_st)
    restored_legacy.drop_fill()
    assert float(restored_legacy.alpha[0, s1_cols[0]]) == pytest.approx(1e-3, rel=1e-6)
    assert float(restored_legacy.alpha[0, s1_cols[1]]) == pytest.approx(1e-3, rel=1e-6)


# ---------------------------------------------------------------- MED-21
def test_med21_part_current_detects_rh_and_ely_skill_bump(tmp_path, monkeypatch):
    def _wpq(path: Path, meta: dict[bytes, bytes]):
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"x": [1]}).replace_schema_metadata(meta), path)

    from fly_trader.rh import corpus as rh_corpus
    from fly_trader.evm import corpus as evm_corpus
    from fly_trader.evm.spec import spec_for

    monkeypatch.setattr(config, "CORPUS_DIR", tmp_path)
    rh_agg_dir = tmp_path / "rh_agg"
    rh_feat_dir = tmp_path / "rh_feat"
    monkeypatch.setattr(rh_corpus, "MATURE_DIR", rh_agg_dir)
    monkeypatch.setattr(rh_corpus, "FEAT_DIR", rh_feat_dir)

    rh_agg = rh_agg_dir / "2026-10-02.parquet"
    _wpq(rh_agg, {b"fly_agg": str(mature.AGG_VERSION).encode(), b"fly_rh_agg": str(rh_corpus.RH_AGG_VERSION).encode(), b"fly_skill": b"rh-v1"})
    rh_sig = mature._agg_sig_token(rh_agg)
    rh_part = rh_feat_dir / "2026-10-02" / "part.parquet"
    _wpq(rh_part, {
        b"fly_version": str(FEATURE_VERSION).encode(), b"fly_agg": str(mature.AGG_VERSION).encode(),
        b"fly_chain": b"rh", b"fly_rh_agg": str(rh_corpus.RH_AGG_VERSION).encode(),
        b"fly_skill": b"rh-v1", b"fly_skill_prev": b"none", b"fly_agg_sig": rh_sig.encode(),
    })

    # ELY paths via config.CORPUS_DIR
    ely_spec = spec_for("ely")
    ely_agg = tmp_path / config.ELY_DIR_NAME / "mature" / "2026-10-02.parquet"
    _wpq(ely_agg, {b"fly_agg": str(mature.AGG_VERSION).encode(), b"fly_evm_agg": str(evm_corpus.EVM_AGG_VERSION).encode(), b"fly_skill": b"ely-v1"})
    ely_sig = mature._agg_sig_token(ely_agg)
    ely_part = tmp_path / config.ELY_DIR_NAME / "features_mature" / "2026-10-02" / "part.parquet"
    _wpq(ely_part, {
        b"fly_version": str(FEATURE_VERSION).encode(), b"fly_agg": str(mature.AGG_VERSION).encode(),
        b"fly_chain": b"ely", b"fly_evm_agg": str(evm_corpus.EVM_AGG_VERSION).encode(),
        b"fly_skill": b"ely-v1", b"fly_skill_prev": b"none", b"fly_agg_sig": ely_sig.encode(),
    })

    assert mature.part_current(rh_part) is True
    assert mature.part_current(ely_part) is True

    # Bump skill versions on both RH and ELY aggregates
    _wpq(rh_agg, {b"fly_agg": str(mature.AGG_VERSION).encode(), b"fly_rh_agg": str(rh_corpus.RH_AGG_VERSION).encode(), b"fly_skill": b"rh-v2"})
    _wpq(ely_agg, {b"fly_agg": str(mature.AGG_VERSION).encode(), b"fly_evm_agg": str(evm_corpus.EVM_AGG_VERSION).encode(), b"fly_skill": b"ely-v2"})
    later = time.time() + 10
    os.utime(rh_agg, (later, later))
    os.utime(ely_agg, (later, later))

    # Even calling mature.part_current(path) directly without src_dir now detects staleness for RH & ELY!
    assert mature.part_current(rh_part) is False
    assert mature.part_current(ely_part) is False
    assert rh_corpus.part_current(rh_part) is False
    assert evm_corpus.part_current(ely_spec, ely_part) is False


# ---------------------------------------------------------------- MED-22 & LOW-09
def test_med22_and_low09_pipeline_preserves_mid_run_fly_requests(monkeypatch):
    from fly_trader import markets

    # Case 1: Request queued mid-run after sol skipped fly -> preserved intact at final _save
    store = {"st": {"fly_requested": False, "fly_requested_chains": []}}

    def fake_state():
        return dict(store["st"])

    def fake_save(**kv):
        store["st"] = {**store["st"], **kv}
        return dict(store["st"])

    def exec_sel_queues_midrun(chain, stop_event=None, isolated=True):
        fake_save(fly_requested=True, fly_requested_chains=["sol"], fly_reason="3 rollbacks in 7d")
        return {"snapshot_id": 42, "deployable": True, "deployed_id": 42, "deployed_meta": {}}

    monkeypatch.setattr(pipeline, "state", fake_state)
    monkeypatch.setattr(pipeline, "_save", fake_save)
    monkeypatch.setattr(pipeline, "_chain_corpus_ready", lambda c: (True, "ok"))
    monkeypatch.setattr(pipeline, "_exec_selector", exec_sel_queues_midrun)
    monkeypatch.setattr(pipeline, "_safe_current_fly", lambda c: {"id": 99, "meta": {}})
    monkeypatch.setattr(pipeline, "_fly_rebootstrap_reason", lambda c, st, sel, cur: None)
    monkeypatch.setattr(pipeline, "_replay_verdict", lambda c: {"passed": True})
    monkeypatch.setattr(pipeline, "record_event", lambda *a, **k: None)
    monkeypatch.setattr(markets, "enabled", lambda: (SimpleNamespace(chain="sol"),))
    monkeypatch.setattr(config, "AUTO_FLY_REPLAY", False)
    monkeypatch.setattr(mature, "build_complete", lambda: (True, "ok"))

    out = pipeline.run(isolated=False)
    assert out["fly_requested"] is True
    assert out["fly_requested_chains"] == ["sol"]
    assert out["fly_reason"] == "3 rollbacks in 7d"

    # Case 2: Real _fly_rebootstrap_reason sees fresh state() mid-run, bootstraps sol, and clears only sol (leaving rh!)
    store["st"] = {"fly_requested": False, "fly_requested_chains": []}
    fly_calls = []

    def exec_sel_queues_sol_and_rh(chain, stop_event=None, isolated=True):
        fake_save(fly_requested_chains=["sol", "rh"], fly_reason="concurrent rollback")
        return {"snapshot_id": 43, "deployable": True, "deployed_id": 43, "deployed_meta": {}}

    monkeypatch.setattr(pipeline, "_exec_selector", exec_sel_queues_sol_and_rh)
    monkeypatch.setattr(pipeline, "_fly_rebootstrap_reason", lambda c, st, sel, cur: st.get("fly_reason") if c in (st.get("fly_requested_chains") or ()) else None)
    monkeypatch.setattr(pipeline, "_exec_fly", lambda c, stop_event=None, isolated=True: fly_calls.append(c) or {"snapshot_id": 100})
    out2 = pipeline.run(isolated=False)
    assert fly_calls == ["sol"]
    assert out2["fly_requested_chains"] == ["rh"] and out2["fly_reason"] == "concurrent rollback"

    # LOW-09 helper check: _external_command_pids matches requested commands cleanly
    import psutil
    fake_procs = [
        SimpleNamespace(info={"pid": os.getpid() + 100, "cmdline": ["python", "-m", "fly_trader", "hl-train-ensemble"]}),
        SimpleNamespace(info={"pid": os.getpid() + 101, "cmdline": ["python", "-m", "fly_trader", "hl-backfill"]}),
        SimpleNamespace(info={"pid": os.getpid() + 102, "cmdline": ["python", "-m", "fly_trader", "other-cmd"]}),
    ]
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: fake_procs)
    assert pipeline._external_command_pids(("hl-train-ensemble", "hl-backfill")) == [os.getpid() + 100, os.getpid() + 101]


# ---------------------------------------------------------------- MED-23
def test_med23_replay_pull_handles_over_127_legs_and_bad_ints(tmp_path):
    p = tmp_path / "00.jsonl.zst"
    ev_150 = {
        "action": "buy", "pool": "pump-amm", "mint": "Mpump", "quoteMint": replay_pull.WSOL,
        "poolId": "P1", "txSigner": "T", "price": 1e-4, "quoteInPool": 80.0,
        "tokensInPool": 1e6, "timestamp": 1_800_000_000_000, "block": "bad_slot",
        "breakdown": [{"action": "buy", "trader": f"T{i}", "quoteAmount": 0.01, "tokenAmount": 100.0} for i in range(150)],
    }
    ev_create = {
        "action": "create", "pool": "pump", "mint": "Cpump", "txSigner": "Creator",
        "signature": "sig1", "timestamp": 1_800_000_001_000, "block": "not_int", "decimals": "bad_dec",
    }
    ev_overflow_dec = {
        "action": "create", "pool": "pump", "mint": "Dpump", "txSigner": "Creator",
        "signature": "sig2", "timestamp": 1_800_000_002_000, "block": 999, "decimals": 999999,
    }
    payload = b"\n".join(orjson.dumps(e) for e in (ev_150, ev_create, ev_overflow_dec)) + b"\n"
    p.write_bytes(zstandard.ZstdCompressor().compress(payload))

    trades, events, n = replay_pull.parse_hour(p)
    assert n == 3 and trades.num_rows == 150 and events.num_rows == 2
    assert set(trades["n_legs"].to_pylist()) == {127}
    assert set(trades["slot"].to_pylist()) == {0}
    ev_rows = events.to_pylist()
    assert ev_rows[0]["slot"] == 0 and ev_rows[0]["decimals"] is None
    assert ev_rows[1]["slot"] == 999 and ev_rows[1]["decimals"] is None


# ---------------------------------------------------------------- MED-24
def test_med24_matched_pair_matches_selector_train_days_pf_min(tmp_path, monkeypatch):
    from fly_trader import markets

    seen_calls = []

    def fake_build(**kw):
        seen_calls.append(dict(kw))
        return SimpleNamespace(days=[date(2026, 10, 1), date(2026, 10, 2)], y=np.zeros(4))

    monkeypatch.setattr(decisions, "build", fake_build)
    monkeypatch.setattr(config, "SOL_TRAIN_DAYS", 120)
    monkeypatch.setattr(config, "SOL_PF_MIN", 1.20)

    # selector.build_chain_dataset applies train_days and pf_min identically for sol
    ds_sel, mk_sel, tw_sel = selector.build_chain_dataset("sol", last_day=date(2026, 10, 2))
    expected_load = 120 + strategies.ROLLING_WF_EVAL_DAYS + strategies.HOLDOUT_DAYS
    assert seen_calls[-1]["days"] == expected_load and seen_calls[-1]["chain"] == "sol"
    assert ds_sel.train_window_days == 120 and ds_sel.pf_min == pytest.approx(1.20) and tw_sel == 120

    # matched_pair.main calls build_chain_dataset with the same config and populates train_window_days / pf_min
    monkeypatch.setattr(matched_pair, "_quiet_progress", lambda: None)
    got_ds = {}

    def fake_selector(ds, out, stop, chain="sol"):
        got_ds["ds"] = ds
        return None, []

    real_selector = matched_pair._selector
    monkeypatch.setattr(matched_pair, "_selector", fake_selector)
    res = matched_pair.main(tmp_path / "mp", "2026-10-02", epochs=1, chain="sol")
    assert res["stopped"] == "selector"
    assert seen_calls[-1]["days"] == expected_load and seen_calls[-1]["last_day"] == date(2026, 10, 2)
    assert got_ds["ds"].train_window_days == 120 and got_ds["ds"].pf_min == pytest.approx(1.20)
    monkeypatch.setattr(matched_pair, "_selector", real_selector)

    # matched_pair._selector emits "groups", "train_window_days", "pf_min" via safe v.get(x)
    ds_stub = SimpleNamespace(
        days=[date(2026, 10, 1), date(2026, 10, 2)], y=np.zeros(4),
        train_window_days=120, pf_min=1.20,
    )
    fake_stack = SimpleNamespace(
        components=[], fits=[SimpleNamespace(name="ev")], holdout_days=[date(2026, 10, 2)],
        evaluation={"n": 10, "mean": 0.05}, selection={"n": 20}, groups=["flow"],
        combine="score", veto=None, fallback=False, deployable=True, reason="ok",
    )
    fake_models = {"strategies": {"ev": {"gbm": None, "scaler": None, "cols": ["a"], "line": 0.05, "hold_min": 60, "sizing": [], "groups": ["flow"]}}}
    monkeypatch.setattr(strategies, "fit_stack", lambda ds, stop: fake_stack)
    monkeypatch.setattr(strategies, "final_models", lambda ds, stack, exclude_days=None: fake_models)
    monkeypatch.setattr(strategies, "score_holdout", lambda *a, **k: {"n": 10, "mean": 0.05})
    monkeypatch.setattr(strategies, "score_holdout_by_chain", lambda *a, **k: {"sol": {"n": 10}})
    monkeypatch.setattr(model_io, "save_selector", lambda m, p: None)

    out_dir = tmp_path / "mp_sel"; out_dir.mkdir()
    final_m, hd = matched_pair._selector(ds_stub, out_dir, None, chain="sol")
    assert hd == [date(2026, 10, 2)]
    assert final_m.metrics["strategies"]["ev"]["groups"] == ["flow"]
    assert final_m.metrics["train_window_days"] == 120
    assert final_m.metrics["pf_min"] == pytest.approx(1.20)


# ---------------------------------------------------------------- MED-25
def test_med25_helius_round_robin_and_migrate_before_buy():
    from solders.pubkey import Pubkey

    # 1. Bundled migrate + sniper buy for non-'pump'-suffix graduate: migrate emitted first & buy gets finite price (dec=6)
    mint_pk = bytes(Pubkey.new_unique())
    while str(Pubkey.from_bytes(mint_pk)).endswith("pump"):
        mint_pk = bytes(Pubkey.new_unique())
    pool_pk = bytes(Pubkey.new_unique())
    user_pk = bytes(Pubkey.new_unique())
    wsol_pk = bytes(Pubkey.from_string(helius_feed.WSOL))
    mint_s = str(Pubkey.from_bytes(mint_pk))

    cp = bytearray(197)
    struct.pack_into("<Q", cp, 0, 1_790_000_000)
    cp[10:42] = user_pk; cp[42:74] = mint_pk; cp[74:106] = wsol_pk
    struct.pack_into("<Q", cp, 132, 80_000_000_000); cp[165:197] = pool_pk

    mig = bytearray(160)
    mig[0:32] = user_pk; mig[32:64] = mint_pk
    struct.pack_into("<Q", mig, 72, 80_000_000_000); struct.pack_into("<Q", mig, 120, 1_790_000_000)
    mig[128:160] = pool_pk

    buy = bytearray(445)
    struct.pack_into("<Q", buy, 0, 1_790_000_000)
    struct.pack_into("<Q", buy, 8, 1_000_000_000)
    struct.pack_into("<Q", buy, 40, 1_000_000_000_000)
    struct.pack_into("<Q", buy, 48, 80_000_000_000)
    struct.pack_into("<Q", buy, 56, 1_000_000_000)
    buy[112:144] = pool_pk; buy[144:176] = user_pk

    agg = pumpstream.Aggregator()
    evs = [("CreatePoolEvent", bytes(cp)), ("CompletePumpAmmMigrationEvent", bytes(mig)), ("BuyEvent", bytes(buy))]
    out, unknown = helius_feed.build("sig_mig_sniper", 100, evs, {}, pumpfun=agg.pumpfun)
    assert not unknown
    assert [e["action"] for e in out] == ["migrate", "buy"]
    assert out[0]["mint"] == mint_s
    assert out[1]["price"] is not None and math.isfinite(out[1]["price"]) and out[1]["price"] > 0

    # Custom createPool + bundled buy emits createPool first so aggregator blocks the pool before buy
    out_custom, _ = helius_feed.build("sig_custom", 101, [("CreatePoolEvent", bytes(cp)), ("BuyEvent", bytes(buy))], {}, pumpfun=lambda m: True)
    assert [e["action"] for e in out_custom] == ["createPool", "buy"]

    # 2. _fetch_round round-robin prevents 25 stalled head sigs from starving newer sigs
    class StubRpc:
        def __init__(self):
            self.queried = []

        def batch(self, calls):
            sigs = [c[1][0] for c in calls]
            self.queried.extend(sigs)
            return [{"slot": 999, "meta": {"err": None, "innerInstructions": []}, "transaction": {"message": {"accountKeys": ["P"]}}}
                    if s == "fresh_confirmed_tx" else None for s in sigs]

    rpc = StubRpc()
    feed = helius_feed.HeliusFeed(lambda evs_, src: None, rpc=rpc)
    now = time.monotonic()
    for i in range(helius_feed.BACKFILL_BATCH):
        feed.fetching[f"stuck_{i}"] = {"slot": i, "minute": 60, "first": now, "n": 0}
    feed.fetching["fresh_confirmed_tx"] = {"slot": 999, "minute": 60, "first": now, "n": 0}

    async def _two_rounds():
        await feed._fetch_round()
        await feed._fetch_round()

    asyncio.run(_two_rounds())
    assert "fresh_confirmed_tx" in rpc.queried
    assert "fresh_confirmed_tx" not in feed.fetching
    assert feed.fetching["stuck_0"]["n"] >= 1


# ---------------------------------------------------------------- LOW-06
def test_low06_corpus_meta_outcomes_p0_zero_safe(tmp_path):
    g = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    g2 = datetime(2026, 10, 1, 0, 1, tzinfo=timezone.utc)
    g7h = datetime(2026, 10, 1, 7, 0, tzinfo=timezone.utc)

    p_zero = tmp_path / "zero.parquet"
    pq.write_table(pa.table({"ts": pa.array([g, g2, g7h], pa.timestamp("ms", tz="UTC")), "interval": ["1m", "1m", "1m"], "close": [0.0, 1.0, 1.0]}), p_zero)
    p_nan = tmp_path / "nan.parquet"
    pq.write_table(pa.table({"ts": pa.array([g, g2], pa.timestamp("ms", tz="UTC")), "interval": ["1m", "1m"], "close": [float("nan"), 1.0]}), p_nan)
    p_good = tmp_path / "good.parquet"
    pq.write_table(pa.table({"ts": pa.array([g, g2], pa.timestamp("ms", tz="UTC")), "interval": ["1m", "1m"], "close": [2.0, 3.0]}), p_good)

    res = corpus_meta._outcomes([
        {"mint": "Zpump", "candle_path": str(p_zero), "graduated_at": g},
        {"mint": "Npump", "candle_path": str(p_nan), "graduated_at": g},
        {"mint": "Gpump", "candle_path": str(p_good), "graduated_at": g},
    ])
    assert res[0] == ("Zpump", None, None, True)
    assert res[1] == ("Npump", None, None, False)
    assert res[2][0] == "Gpump" and res[2][1] == pytest.approx(0.0) and res[2][2] == pytest.approx(0.5) and res[2][3] is False


# ---------------------------------------------------------------- LOW-07
def test_low07_connectome_reads_local_scale_and_checks_sha(tmp_path, monkeypatch):
    pops = {"KC": [0, 4], "MBON_APP": [4, 5], "MBON_AV": [5, 6], "MBON_OTHER": [6, 7], "DAN_PAM": [7, 8], "DESCENDING": [8, 10]}

    def _mk_conn(path: Path, s0: float = 0.1):
        W = np.zeros((4, 3), np.float32); W[0, 0] = 5.0
        arrays = {
            "N": np.int64(10),
            "indices": np.array([[4, 8], [7, 4]], np.int64),
            "values_raw": np.array([2.0, 3.0], np.float32),
            "pop_ranges": np.array(json.dumps(pops)),
            "W_KM0": W,
            "M_KM": W != 0,
            "root_ids": np.arange(10, dtype=np.int64),
            "nt_sign_mode": np.array("signed"),
            "spectral_radius_raw": np.float64(1.0),
            "s0": np.float64(s0),
        }
        return cn.save_connectome(path, arrays)

    gdir = tmp_path / "global_conn"; gdir.mkdir()
    cdir = tmp_path / "custom_conn"; cdir.mkdir()
    ndir = tmp_path / "no_scale_conn"; ndir.mkdir()
    monkeypatch.setattr(cn, "CONNECTOME_DIR", gdir)
    monkeypatch.setattr(cn, "CURRENT_FILE", gdir / "current.txt")
    monkeypatch.setattr(cn, "SCALE_FILE", gdir / "scale.json")

    _, c_sha = _mk_conn(cdir / "conn.npz", s0=0.1)
    _, n_sha = _mk_conn(ndir / "conn.npz", s0=0.2)
    (gdir / "scale.json").write_text(json.dumps({"connectome": "conn.npz", "s": 0.123, "content_sha256": "0" * 64}))
    (cdir / "scale.json").write_text(json.dumps({"connectome": "conn.npz", "s": 0.777, "content_sha256": c_sha}))

    # 1. Custom path reads its own local scale.json (NOT global SCALE_FILE) when content_sha256 matches
    c_local = cn.Connectome(cdir / "conn.npz", device="cpu")
    assert c_local.s == pytest.approx(0.777)

    # 2. Custom path without local scale.json does NOT fall back to global SCALE_FILE (uses s0)
    c_noscale = cn.Connectome(ndir / "conn.npz", device="cpu")
    assert c_noscale.s == pytest.approx(0.2)

    # 3. Local scale.json with mismatched content_sha256 is rejected (falls back to s0)
    (cdir / "scale.json").write_text(json.dumps({"connectome": "conn.npz", "s": 0.999, "content_sha256": "f" * 64}))
    c_mismatch = cn.Connectome(cdir / "conn.npz", device="cpu")
    assert c_mismatch.s == pytest.approx(0.1)

    # 4. Default connectome in a subdir without local scale.json still falls back to global SCALE_FILE when sha matches
    sub = gdir / "v2"; sub.mkdir()
    _, g_sha = _mk_conn(sub / "g.npz", s0=0.1)
    (gdir / "current.txt").write_text("v2/g.npz\n")
    (gdir / "scale.json").write_text(json.dumps({"connectome": "g.npz", "s": 0.444, "content_sha256": g_sha}))
    c_def = cn.Connectome.load(device="cpu")
    assert c_def.s == pytest.approx(0.444)


# ---------------------------------------------------------------- LOW-08
def test_low08_corpus_features_renames_before_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CORPUS_FEATURES_DIR", tmp_path)
    g = datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp()
    rows = [corpus_features._row("M1", g + 60 * k, g, 1.0, 1.0, 1.0, 1.0, 1.0, 50.0, False, [0.0] * len(FEATURES), 0, {}) for k in range(2)]
    existed_during_tx = []

    class _TxCheck:
        def __init__(self, fail: bool):
            self.fail = fail

        def __call__(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def cursor(self):
            return self

        def executemany(self, sql, params):
            for rec in params:
                existed_during_tx.append(Path(rec[4]).exists())
            if self.fail:
                raise RuntimeError("db rollback")

    # On DB failure: file was promoted before DB call AND unlinked cleanly on rollback
    monkeypatch.setattr(corpus_features, "transaction", _TxCheck(fail=True))
    with pytest.raises(RuntimeError, match="db rollback"):
        corpus_features._commit_parts({"2026-09-01": rows}, [("M1", 2, 0, False, "2026-09-01")])
    assert existed_during_tx == [True]
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    # On DB success: file exists before commit and stays after commit
    existed_during_tx.clear()
    monkeypatch.setattr(corpus_features, "transaction", _TxCheck(fail=False))
    corpus_features._commit_parts({"2026-09-01": rows}, [("M1", 2, 0, False, "2026-09-01")])
    assert existed_during_tx == [True]
    files = [p for p in tmp_path.rglob("*.parquet") if p.is_file()]
    assert len(files) == 1


# ---------------------------------------------------------------- CLEAN-04
def test_clean04_decisions_shared_exit_cost_helper():
    df = pd.DataFrame({
        "exit_cost_0p1": [0.01, 0.02, 0.02, 0.03, 0.03],
        "resq": [50.0, 2.0, 2.0, 100.0, 100.0],
        "_chain": ["sol", "rh", "rh", "ely", "ely"],
        "quote_class": [None, "eth", "stable", "hype", "stable"],
    })
    via_df = decisions._label_exit_cost(df)
    chain_id = np.array([0, 1, 1, 2, 2], dtype=np.int8)
    qc_u = np.array([None, "eth", "stable", "hype"], dtype=object)
    mint_id = np.array([0, 1, 2, 3, 2], dtype=np.int32)
    via_arrays = decisions._exit_cost_arrays(
        df["exit_cost_0p1"].to_numpy(dtype=float),
        df["resq"].to_numpy(dtype=float),
        chain_id=chain_id,
        quote_class=qc_u,
        mint_id=mint_id,
    )
    assert np.array_equal(via_df, via_arrays)
    # Multihop RH stable costs strictly more than direct RH ETH at identical ec01/resq
    assert via_df[2] > via_df[1]
    assert via_df[4] > via_df[3]


# ---------------------------------------------------------------- CLEAN-05
def test_clean05_pathways_root_and_activity_pid_tmp(tmp_path, monkeypatch):
    brain_dir = tmp_path / "brain"; brain_dir.mkdir()
    outside_dir = tmp_path / "outside"; outside_dir.mkdir()
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)

    boot_payload = {
        "state_dict": {"theta_km": torch.zeros(4), "c_sign": torch.ones(2), "learn": torch.ones(1, 2, dtype=torch.bool)},
        "rules": {"ev": {}},
    }
    state_payload = {
        "bootstrap_id": 7,
        "bank": {"D": torch.zeros(1, 4), "fill": torch.zeros(1, 2, dtype=torch.bool)},
    }
    inside_boot = brain_dir / "boot.pt"; outside_boot = outside_dir / "boot.pt"
    inside_state = brain_dir / "state.pt"; outside_state = outside_dir / "state.pt"
    model_io.torch_save(boot_payload, inside_boot)
    model_io.torch_save(boot_payload, outside_boot)
    model_io.torch_save(state_payload, inside_state)
    model_io.torch_save(state_payload, outside_state)

    # Inside BRAIN_DIR succeeds by default
    w0, learn, strats = pathways.bootstrap_weights(inside_boot)
    assert len(w0) == 4 and strats == ["ev"]
    D, bid = pathways.bank_D(inside_state)
    assert bid == 7 and len(D) == 4
    assert pathways.bank_fill(inside_state).shape == (1, 2)

    # Outside BRAIN_DIR is rejected by default
    with pytest.raises(model_io.UnsafeModel, match="escapes"):
        pathways.bootstrap_weights(outside_boot)
    with pytest.raises(model_io.UnsafeModel, match="escapes"):
        pathways.bank_D(outside_state)
    with pytest.raises(model_io.UnsafeModel, match="escapes"):
        pathways.bank_fill(outside_state)

    # Explicit allow_root override still works for custom temp dirs
    D_out, bid_out = pathways.bank_D(outside_state, allow_root=outside_dir)
    assert bid_out == 7 and len(D_out) == 4

    # activity.write uses PID + thread id in temp filename and cleans up on error
    act_dir = tmp_path / "act"
    seen_tmps = []
    real_replace = os.replace

    def spy_replace(src, dst):
        seen_tmps.append(Path(src).name)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    t_now = datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc).timestamp()
    out_p = activity.write(act_dir, t_now, np.zeros(4, dtype=np.int8), n_rows=10, n_cand=2)
    assert out_p.exists() and len(seen_tmps) == 1
    assert f".{os.getpid()}.{threading.get_ident()}.tmp.npz" in seen_tmps[0]

    # Failed replace cleans up temp file
    monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        activity.write(act_dir, t_now + 60, np.zeros(4, dtype=np.int8), n_rows=10, n_cand=2)
    assert not list(act_dir.glob(".*.tmp.npz"))
