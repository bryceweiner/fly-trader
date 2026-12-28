"""Permanent multi-chain rule (2026-12-08): one selector, one FlyNet, and one replay per chain.

Tests verify strict per-chain isolation across:
1. decisions._roots(chain=...) and decisions.build(chain=...)
2. selector.data_version(chain), is_current/is_deployable, chain_verdict cross-chain refusal, and latest_current
3. strategies._cache_path per-chain isolation and Step 4b skipping clean_gate on non-Solana chains
4. fly_selector.fly_version(chain), verdict_version(chain), checkpoint_for(chain), deployed_teacher(chain=...),
   and latest_deployable(conn, chain=...)
5. fly_replay.verdict_key(chain), _default_start_day adaptive sizing, and per-chain verdict storage/lookup
6. fly_session.try_start(chain=...) and send_command(cmd, chain=...)
7. pipeline.run per-chain fly bootstrapping (only missing chains bootstrapped)
8. CLI argument parsing for --chain across training/replay/eval commands
"""
from __future__ import annotations

import contextlib
import json
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from fly_trader import config, markets
from fly_trader.__main__ import build_parser
from fly_trader.agent import fly_session, selector_session
from fly_trader.train import decisions, fly_replay, fly_selector, pipeline, selector, strategies


def test_market_specs_declare_own_selector_and_unique_keys():
    replay_keys = set()
    cmd_keys = set()
    for c, m in markets.MARKETS.items():
        assert m.has("own_selector") is True
        assert m.has("chain_verdict") is True
        assert m.replay_key not in replay_keys
        assert m.fly_command_key not in cmd_keys
        replay_keys.add(m.replay_key)
        cmd_keys.add(m.fly_command_key)
    assert markets.SOL.replay_key == "fly_replay" and markets.RH.replay_key == "fly_replay_rh"
    assert markets.SOL.fly_command_key == "fly_command" and markets.RH.fly_command_key == "fly_command_rh"


def test_decisions_roots_isolates_single_chain(tmp_path):
    sol = decisions._roots(tmp_path, chain="sol")
    rh = decisions._roots(tmp_path, chain="rh")
    assert len(sol) == 1 and sol[0][1] == "sol" and sol[0][0] == tmp_path
    assert len(rh) == 1 and rh[0][1] == "rh" and rh[0][0] == tmp_path
    with pytest.raises(ValueError, match="unknown chain"):
        decisions._roots(tmp_path, chain="base")


def test_selector_data_version_isolates_chains_and_refuses_cross_chain():
    v_sol = selector.data_version("sol")
    v_rh = selector.data_version("rh")
    assert v_sol["chain"] == "sol" and "skill" in v_sol and "rh_skill" not in v_sol and "rh_costs" not in v_sol
    assert v_rh["chain"] == "rh" and "rh_skill" in v_rh and "rh_costs" in v_rh and "skill" not in v_rh
    assert v_sol["selector"] == "per-chain-2" and v_rh["selector"] == "per-chain-2"

    m_sol = {"chain": "sol", "data": v_sol, "deployable": True, "chains": {"sol": {"n": 50, "mean": 0.05, "random_mean": -0.03, "deployable": True}}}
    m_rh = {"chain": "rh", "data": v_rh, "deployable": True, "chains": {"rh": {"n": 50, "mean": 0.05, "random_mean": -0.03, "deployable": True}}}

    assert selector.is_current(m_sol, chain="sol") and not selector.is_current(m_sol, chain="rh")
    assert selector.is_current(m_rh, chain="rh") and not selector.is_current(m_rh, chain="sol")
    assert selector.is_current(m_sol) and selector.is_current(m_rh)
    # Cross-chain selector refused even when explicitly pinned
    assert selector.chain_verdict(m_sol, "rh", pinned=True)[0] is False
    assert selector.chain_verdict(m_rh, "sol", pinned=True)[0] is False
    # Old combined selector (multi-3) is cleanly retired
    old_combined = {"data": {**v_sol, "selector": "multi-3"}, "deployable": True}
    assert not selector.is_current(old_combined, chain="sol") and not selector.is_current(old_combined, chain="rh")


def test_strategies_cache_path_isolates_chains():
    n = 10
    d0 = date(2026, 10, 1)
    days = np.array([d0 + timedelta(days=i % 2) for i in range(n)], dtype=object)
    mk_ds = lambda ch: decisions.DecisionSet(
        X=np.zeros((n, 2), np.float32), y=np.zeros(n, np.int8), fwd=np.zeros(n, np.float32), fwd_pess=np.zeros(n, np.float32),
        day=days, ts=np.arange(n, dtype=np.float64), mint=np.array([f"m{i}" for i in range(n)], dtype=object),
        cols=["a", "b"], horizon_s=14400.0, fwd_h={}, chain=None if ch == "sol" else np.full(n, ch, dtype=object),
    )
    p_sol = strategies._cache_path(mk_ds("sol"), ["a", "b"], "ev-240")
    p_rh = strategies._cache_path(mk_ds("rh"), ["a", "b"], "ev-240")
    assert p_sol != p_rh


def test_fly_version_checkpoints_and_db_lookup_isolated_per_chain(db_conn, tmp_path):
    fv_sol = fly_selector.fly_version("sol")
    fv_rh = fly_selector.fly_version("rh")
    assert fv_sol["chain"] == "sol" and fv_rh["chain"] == "rh" and fv_sol != fv_rh
    assert fly_selector.checkpoint_for("sol") != fly_selector.checkpoint_for("rh")
    assert fly_selector.verdict_version("sol")["chain"] == "sol"
    assert fly_selector.verdict_version("rh")["chain"] == "rh"

    f_sol = tmp_path / "fly_sol.pt"; f_sol.write_bytes(b"s")
    f_rh = tmp_path / "fly_rh.pt"; f_rh.write_bytes(b"r")
    sol_meta = {"chain": "sol", "data": fv_sol, "gates_ok": True, "calibration": {"trades": 40, "mean": 0.03}}
    rh_meta = {"chain": "rh", "data": fv_rh, "gates_ok": True, "calibration": {"trades": 40, "mean": 0.04}}

    assert fly_selector.deployable(sol_meta, chain="sol")[0] is True
    assert fly_selector.deployable(sol_meta, chain="rh")[0] is False
    assert fly_selector.deployable(rh_meta, chain="rh")[0] is True
    assert fly_selector.deployable(rh_meta, chain="sol")[0] is False

    sid_sol = db_conn.execute("INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s, 's1', 'fly_selector', %s) RETURNING id",
                              (str(f_sol), json.dumps(sol_meta))).fetchone()["id"]
    sid_rh = db_conn.execute("INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s, 'r1', 'fly_selector', %s) RETURNING id",
                             (str(f_rh), json.dumps(rh_meta))).fetchone()["id"]
    assert fly_selector.latest_deployable(db_conn, chain="sol")["id"] == sid_sol
    assert fly_selector.latest_deployable(db_conn, chain="rh")["id"] == sid_rh
    assert fly_selector.latest_current(db_conn, chain="sol")["id"] == sid_sol
    assert fly_selector.latest_current(db_conn, chain="rh")["id"] == sid_rh


def test_deployed_teacher_loads_only_that_chains_selector(monkeypatch):
    n = 16
    ds_rh = decisions.DecisionSet(
        X=np.zeros((n, 2), np.float32), y=np.zeros(n, np.int8), fwd=np.zeros(n, np.float32), fwd_pess=np.zeros(n, np.float32),
        day=np.array([date(2026, 10, 1)] * n, dtype=object), ts=np.arange(n, dtype=np.float64), mint=np.array([f"m{i}" for i in range(n)], dtype=object),
        cols=["f0", "f1"], horizon_s=14400.0, fwd_h={}, chain=np.full(n, "rh", dtype=object),
    )
    ev = {"cols": ["f0", "f1"], "line": 0.04, "hold_min": 120, "thr": {}, "high": None}
    seen_chains = []
    monkeypatch.setattr(selector_session, "pinned_snapshot", lambda chain=None: seen_chains.append(chain) or {"sol": 101, "rh": 202}.get(chain))
    snaps = {
        101: SimpleNamespace(stack={"strategies": {"ev": ev}, "combine": "score"}, metrics={"chain": "sol", "data": selector.data_version("sol")}),
        202: SimpleNamespace(stack={"strategies": {"ev": {**ev, "line": 0.06}}, "combine": "score"}, metrics={"chain": "rh", "data": selector.data_version("rh")}),
    }
    monkeypatch.setattr(fly_selector.selector, "load_snapshot", lambda sid: snaps[sid])
    # Infers chain="rh" from single-chain ds_rh and loads selector #202 (never Solana #101)
    t, note, sid = fly_selector.deployed_teacher(ds_rh, np.ones(n, bool))
    assert seen_chains == ["rh"] and sid == 202 and t.lines["ev"] == 0.06
    # Even if pin points to Solana #101 for rh, deployed_teacher refuses the wrong-chain selector
    monkeypatch.setattr(selector_session, "pinned_snapshot", lambda chain=None: 101)
    t_bad, note_bad, sid_bad = fly_selector.deployed_teacher(ds_rh, np.ones(n, bool), chain="rh")
    assert t_bad is None and sid_bad is None and "trained for sol, not rh" in note_bad


def test_fly_replay_verdict_keys_and_adaptive_start_day(db_conn):
    assert fly_replay.verdict_key("sol") == "fly_replay"
    assert fly_replay.verdict_key("rh") == "fly_replay_rh"
    assert fly_replay._default_start_day(232) == fly_replay.DEFAULT_START
    assert fly_replay._default_start_day(125) == 75

    v_sol = {"chain": "sol", "passed": True, "data": fly_selector.verdict_version("sol"), "chains": {"sol": {"passed": True}}}
    v_rh = {"chain": "rh", "passed": True, "data": fly_selector.verdict_version("rh"), "chains": {"rh": {"passed": True}}}
    db_conn.execute("INSERT INTO ui_settings (key, value) VALUES ('fly_replay', %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (json.dumps(v_sol),))
    db_conn.execute("INSERT INTO ui_settings (key, value) VALUES ('fly_replay_rh', %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (json.dumps(v_rh),))
    db_conn.commit()
    try:
        assert fly_replay.verdict("sol")["chain"] == "sol"
        assert fly_replay.verdict("rh")["chain"] == "rh"
        # Storing Solana's verdict under fly_replay_rh must NOT validate for rh
        db_conn.execute("INSERT INTO ui_settings (key, value) VALUES ('fly_replay_rh', %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (json.dumps(v_sol),))
        db_conn.commit()
        assert fly_replay.verdict("rh") is None
        assert fly_replay.verdict("sol")["chain"] == "sol"
    finally:
        db_conn.execute("DELETE FROM ui_settings WHERE key IN ('fly_replay', 'fly_replay_rh')")
        db_conn.commit()


def test_fly_session_commands_are_per_chain(db_conn):
    try:
        fly_session.send_command("pause", chain="rh")
        rh_row = db_conn.execute("SELECT value FROM ui_settings WHERE key = 'fly_command_rh'").fetchone()
        sol_row = db_conn.execute("SELECT value FROM ui_settings WHERE key = 'fly_command'").fetchone()
        assert rh_row is not None and rh_row["value"]["cmd"] == "pause" and rh_row["value"]["chain"] == "rh"
        assert sol_row is None
    finally:
        db_conn.execute("DELETE FROM ui_settings WHERE key IN ('fly_command', 'fly_command_rh')")
        db_conn.commit()


def test_pipeline_bootstraps_only_missing_chain_fly(monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True); monkeypatch.setattr(config, "ELY_ENABLED", False)
    saved = {}
    calls = []
    from fly_trader.train import mature
    monkeypatch.setattr(mature, "build_complete", lambda: (True, "ok"))
    monkeypatch.setattr(pipeline, "_chain_corpus_ready", lambda chain: (True, "ok"))
    monkeypatch.setattr(pipeline, "state", lambda: dict(saved))
    monkeypatch.setattr(pipeline, "_save", lambda **kv: saved.update(kv) or dict(saved))
    monkeypatch.setattr(pipeline, "record_event", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "_current_fly", lambda chain=None: {"id": 10, "meta": {}} if chain == "sol" else None)
    monkeypatch.setattr(pipeline, "_seat_review", lambda chain: None)
    monkeypatch.setattr(pipeline, "_external_training_pids", lambda chain: [])
    monkeypatch.setattr(pipeline, "_exec_selector", lambda chain, stop_event=None, isolated=True: calls.append(("selector", chain, isolated)) or {
        "snapshot_id": 11 if chain == "sol" else 12, "deployable": True, "meta": None,
    })
    monkeypatch.setattr(pipeline, "_exec_fly", lambda chain, stop_event=None, isolated=True: calls.append(("fly", chain, isolated)) or {"snapshot_id": 22})
    out = pipeline.run()
    assert calls == [("selector", "sol", True), ("selector", "rh", True), ("fly", "rh", True)]
    assert out["selector_by_chain"] == {"sol": 11, "rh": 12}
    assert out["fly_by_chain"]["rh"] == 22


def test_cli_accepts_chain_flag_on_training_and_replay_commands():
    p = build_parser()
    assert p.parse_args(["train-selector", "--chain", "rh"]).chain == "rh"
    assert p.parse_args(["train-selector"]).chain is None
    assert p.parse_args(["train-fly-selector", "--chain", "sol"]).chain == "sol"
    assert p.parse_args(["fly-replay", "--chain", "rh"]).chain == "rh"
    assert p.parse_args(["matched-pair", "/tmp/out", "--last-day", "2026-12-06", "--chain", "rh"]).chain == "rh"
    assert p.parse_args(["selector-eval", "--chain", "rh"]).chain == "rh"


def test_per_chain_train_days_default_and_override(monkeypatch):
    assert markets.SOL.train_days() == 120
    assert markets.RH.train_days() is None
    assert markets.ELY.train_days() is None
    monkeypatch.setattr(config, "SOL_TRAIN_DAYS", 0)
    assert markets.SOL.train_days() is None
    monkeypatch.setattr(config, "RH_TRAIN_DAYS", 90)
    assert markets.RH.train_days() == 90


def test_per_chain_min_hold_min_prunes_only_that_chain(monkeypatch):
    assert markets.SOL.min_hold_min() == 180
    assert markets.RH.min_hold_min() == 0
    assert markets.ELY.min_hold_min() == 0
    sp_sol = strategies.memecoin_spec("sol")
    sp_rh = strategies.memecoin_spec("rh")
    assert sp_sol.strategies["capitulation"]["holds"] == (180, 240)
    assert sp_sol.strategies["whale_capitulation"]["holds"] == (180, 240)
    assert sp_sol.strategies["ev"]["holds"] == (180, 240)
    assert sp_sol.strategies["ev_tb"]["holds"] == (240,)
    assert sp_sol.ev_hold == 180
    assert sp_rh.strategies["capitulation"]["holds"] == strategies.HOLDS_MIN
    assert sp_rh.strategies["whale_capitulation"]["holds"] == (180, 240)
    assert sp_rh.ev_hold == strategies.EV_HOLD
    monkeypatch.setattr(config, "SOL_MIN_HOLD_MIN", 240)
    assert strategies.memecoin_spec("sol").strategies["capitulation"]["holds"] == (240,)
    assert strategies.memecoin_spec("sol").strategies["whale_capitulation"]["holds"] == (240,)


def test_whale_capitulation_registered_and_masked_with_live_parity():
    assert "whale_capitulation" in strategies.REGISTRY
    st = strategies.REGISTRY["whale_capitulation"]
    assert st.holds == (180, 240)
    assert st.triggers == ()
    cols = ["ret_1m", "top_sell_share_1m", "insider_sell_share_1m"]
    X = np.array([
        [-0.005, 0.75, 0.0],   # exact boundary -> fire
        [-0.080, 0.95, 0.0],   # deep single-whale flush -> fire
        [-0.004, 0.90, 0.0],   # drop too shallow -> reject
        [-0.050, 0.74, 0.0],   # selling not concentrated enough -> reject
        [-0.050, 0.90, 0.01],  # insider selling -> reject
    ], dtype=np.float32)
    mask = strategies.base_mask("whale_capitulation", X, cols)
    assert mask.tolist() == [True, True, False, False, False]
    assert strategies.fires("whale_capitulation", {"thr": {}, "high": None}, X, cols).tolist() == [True, True, False, False, False]
    # Missing columns safely yield all False
    assert strategies.base_mask("whale_capitulation", X[:, :2], cols[:2]).tolist() == [False] * 5
    # Per-chain STRATEGIES_OFF works cleanly on whale_capitulation
    assert strategies.off_rows("whale_capitulation", X, cols, off="sol:whale_capitulation", chain="sol").all()
    assert not strategies.off_rows("whale_capitulation", X, cols, off="sol:whale_capitulation", chain="rh").any()


def test_rolling_walk_forward_window_and_fit_keep(monkeypatch):
    from datetime import date, datetime, timedelta, timezone
    from fly_trader.train.decisions import DecisionSet, day_ords

    # Synthetic 160-day corpus (10 rows/day): first 30d old regime, then rolling 40d window -> warmup=40, SEL+EV=99d, HO=21d
    d0 = date(2026, 6, 1)
    n_days, per_day = 160, 10
    days = [d0 + timedelta(days=i) for i in range(n_days)]
    day_arr = np.array([d for d in days for _ in range(per_day)], dtype=object)
    ts_arr = np.array([datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone.utc).timestamp() + 60 * j
                       for d in days for j in range(per_day)], dtype=np.float64)
    N = len(day_arr)
    X = np.zeros((N, 2), dtype=np.float32)
    X[:, 0] = np.arange(N, dtype=np.float32)
    y = np.zeros(N, dtype=np.int8)
    fwd = np.zeros(N, dtype=np.float32)
    ds = DecisionSet(X=X, y=y, fwd=fwd, fwd_pess=fwd.copy(), day=day_arr, ts=ts_arr,
                     mint=np.array([f"m{i}" for i in range(N)], dtype=object),
                     cols=["f0", "f1"], horizon_s=7200.0, fwd_h={120: fwd.copy()})

    # Expanding (default): cache key, warmup=21, fit_keep keeps all days
    exp_cache = strategies._cache_path(ds, ["f0"], "memecoin|ev|hold120")
    assert strategies._train_window(ds) is None
    assert strategies._wf_warmup(ds) == selector.WARMUP_DAYS
    assert strategies.fit_keep(ds).all()

    # Rolling 40-day window: warmup=40, cache key differs, subset preserves metadata
    ds.train_window_days = 40
    assert strategies._train_window(ds) == 40
    assert strategies._wf_warmup(ds) == 40
    assert strategies._cache_path(ds, ["f0"], "memecoin|ev|hold120") != exp_cache
    assert getattr(ds.subset(np.ones(N, bool)), "train_window_days", None) == 40

    # fit_keep without exclude_days keeps exact trailing 40 days [days[-40]..days[-1]]
    keep_all = strategies.fit_keep(ds)
    kept_days = sorted({d for d in ds.day[keep_all]})
    assert kept_days[0] == days[-40] and kept_days[-1] == days[-1] and len(kept_days) == 40

    # fit_keep with 21d holdout keeps exact trailing 40 days strictly before holdout [days[-61]..days[-22]]
    ho = days[-21:]
    keep_blind = strategies.fit_keep(ds, exclude_days=ho)
    blind_days = sorted({d for d in ds.day[keep_blind]})
    assert blind_days[0] == days[-61] and blind_days[-1] == days[-22] and len(blind_days) == 40

    # Verify wf_regress & wf_classify only pass trailing 40-day windows [b0-41, b0-2] to each block fit
    seen_spans = []
    class _DummyGBM:
        def __init__(self, **kw):
            self.classes_ = np.array([0, 1])
        def fit(self, Xtr, ytr):
            # Recover day ordinals encoded in Xtr[:, 0] // per_day (before scaling? capture via scaler monkeypatch instead)
            return self
        def predict(self, Xte):
            return np.zeros(len(Xte), dtype=np.float32)
        def predict_proba(self, Xte):
            return np.full((len(Xte), 2), 0.5, dtype=np.float32)

    class _CaptureScaler:
        @classmethod
        def fit(cls, Xtr, seed=0):
            # Xtr[:, 0] holds raw row index -> day index = int(v) // per_day
            d_idx = (Xtr[:, 0].astype(int)) // per_day
            seen_spans.append((int(d_idx.min()), int(d_idx.max()), int(len(np.unique(d_idx)))))
            return cls()
        def transform_into(self, arr):
            return arr

    monkeypatch.setattr(strategies, "RobustScaler", _CaptureScaler)
    monkeypatch.setattr(strategies, "HistGradientBoostingRegressor", _DummyGBM)
    monkeypatch.setattr(strategies, "HistGradientBoostingClassifier", _DummyGBM)
    monkeypatch.setattr(strategies, "_gbm_params", lambda: {"min_samples_leaf": 1})

    oos = strategies.wf_regress(ds, np.ones(N, bool), fwd, np.array([0, 1]))
    assert np.isnan(oos[day_ords(ds) < days[40].toordinal()]).all()
    assert np.isfinite(oos[day_ords(ds) >= days[40].toordinal()]).all()
    # Block 0 (day 40): purge is day 39, train is [0..38] (39d); block 1 (day 47): train is [6..45] (40 exact days)
    assert seen_spans[0] == (0, 38, 39)
    assert seen_spans[1] == (6, 45, 40)
    assert all(span[2] <= 40 for span in seen_spans)

    seen_spans.clear()
    y_cls = (np.arange(N) % 2).astype(np.int8)
    probs = strategies.wf_classify(ds, np.ones(N, bool), lambda idx: ds.X[idx], y_cls, n_classes=2)
    assert np.isnan(probs[day_ords(ds) < days[40].toordinal()]).all()
    assert seen_spans[0] == (0, 38, 39)
    assert seen_spans[1] == (6, 45, 40)


def test_per_chain_pf_min_override_leaves_other_chains_at_default(monkeypatch):
    from datetime import date, datetime, timezone
    from fly_trader.train.decisions import DecisionSet

    assert markets.SOL.pf_min() == pytest.approx(1.20)
    assert markets.RH.pf_min() is None
    assert markets.ELY.pf_min() is None
    monkeypatch.setattr(config, "SOL_PF_MIN", 0.0)
    assert markets.SOL.pf_min() is None
    monkeypatch.setattr(config, "RH_PF_MIN", 1.35)
    assert markets.RH.pf_min() == pytest.approx(1.35)

    # Score respects per-chain pf_min when set on ds, and default strategies.PF_MIN when unset
    d0 = date(2026, 9, 1)
    N = 120
    ds = DecisionSet(X=np.zeros((N, 1), np.float32), y=np.zeros(N, np.int8), fwd=np.zeros(N, np.float32),
                     fwd_pess=np.zeros(N, np.float32), day=np.array([d0] * N, dtype=object),
                     ts=np.array([datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() + 60 * i for i in range(N)]),
                     mint=np.array([f"m{i}" for i in range(N)], dtype=object), cols=["f0"], horizon_s=7200.0)
    # Construct returns with PF = 1.25 (60 wins of +0.025, 60 losses of -0.020 -> gain 1.5 / loss 1.2 = 1.25)
    rets = np.array([0.025] * 60 + [-0.020] * 60, dtype=np.float32)
    s_default = strategies.score_trades(ds, np.arange(N), rets, d0)
    assert s_default.pf == pytest.approx(1.25)
    assert s_default.base_ok is False                    # fails default PF_MIN=1.30
    assert "pf_min" not in s_default.dict()

    ds.pf_min = 1.20
    assert getattr(ds.subset(np.ones(N, bool)), "pf_min", None) == pytest.approx(1.20)
    s_sol = strategies.score_trades(ds, np.arange(N), rets, d0)
    assert s_sol.pf == pytest.approx(1.25)
    assert s_sol.base_ok is True                         # passes Solana pf_min=1.20
    assert strategies._on_eval(s_sol).base_ok is True    # _on_eval preserves pf_min
    assert s_sol.dict()["pf_min"] == pytest.approx(1.20)
    assert "PF ≥1.2" in strategies.bars("memecoin", s_sol.pf_min)


def test_per_strategy_feature_selection_decouples_cols_and_groups(monkeypatch, tmp_path):
    """Each strategy selects its own feature groups independently (Option 1): ev can adopt one group while
    capitulation adopts another, each final model stores its own cols/groups, decide scores both cleanly,
    and stack.groups / stack.cols hold the union across surviving strategies."""
    from datetime import datetime, timedelta, timezone
    from fly_trader.train.decisions import DecisionSet

    monkeypatch.setattr(strategies, "CACHE_DIR", tmp_path / "stack_cache")
    cols = ["base_f", "g_ev_f", "g_cap_f", "ret_1m", "insider_sell_share_1m", "top_sell_share_1m",
            "buyers_ret", "age_known", "log_age_h", "meta_known", "curve_known"]
    c = {k: i for i, k in enumerate(cols)}
    days, per_day = 60, 40
    N = days * per_day
    d0 = datetime(2026, 7, 1, tzinfo=timezone.utc)
    k = np.arange(N)
    ts = np.array([(d0 + timedelta(days=int(i // per_day), minutes=int(i % per_day) * 2)).timestamp() for i in k])
    day = np.array([(d0 + timedelta(days=int(i // per_day))).date() for i in k], dtype=object)
    X = np.zeros((N, len(cols)), np.float32)
    X[:, c["meta_known"]] = 1.0; X[:, c["curve_known"]] = 1.0
    X[:, c["g_ev_f"]] = (k % 3 == 0).astype(np.float32)
    X[:, c["g_cap_f"]] = (k % 5 == 0).astype(np.float32)
    X[:, c["ret_1m"]] = np.where(k % 2 == 0, -0.02, 0.01)
    # Plant returns so ev profits when g_ev_f == 1 and capitulation profits when g_cap_f == 1
    fwd = np.where((X[:, c["g_ev_f"]] > 0.5) | (X[:, c["g_cap_f"]] > 0.5), 0.05, -0.02).astype(np.float32)
    ds = DecisionSet(X=X, y=(fwd > 0).astype(np.int8), fwd=fwd, fwd_pess=fwd.copy(), day=day, ts=ts,
                     mint=np.array([f"m{i % 200}" for i in k], dtype=object),
                     cols=cols, horizon_s=7200.0, fwd_h={120: fwd.copy(), 240: fwd.copy()})

    # Stub oos: ev predicts cleanly ONLY when g_ev_f is in cols (and NOT g_cap_f); capitulation ONLY when g_cap_f is in cols (and NOT g_ev_f)
    def fake_oos(ds_, rows, y, ci, H, stop, label):
        used = {ds_.cols[int(i)] for i in ci}
        out = np.full(len(ds_.y), np.nan, np.float32)
        if label.startswith("ev"):
            sig = ds_.X[:, c["g_ev_f"]] if ("g_ev_f" in used and "g_cap_f" not in used) else np.zeros(len(ds_.y), np.float32)
        else:
            sig = ds_.X[:, c["g_cap_f"]] if ("g_cap_f" in used and "g_ev_f" not in used) else np.zeros(len(ds_.y), np.float32)
        out[rows] = np.where(sig[rows] > 0.5, 0.10, -0.05)
        return out

    monkeypatch.setattr(strategies, "HOLDOUT_DAYS", 0)
    monkeypatch.setattr(strategies, "_min_trades", lambda: 10)
    monkeypatch.setattr(strategies, "EVAL_MIN_TRADES", 10)
    monkeypatch.setattr(strategies, "BAG_SEEDS", 1)
    monkeypatch.setattr(strategies, "_gbm_params", lambda: {"max_iter": 10, "min_samples_leaf": 5})

    strats = {
        "ev": {"holds": (120,), "vars": (), "highs": (None,)},
        "capitulation": {"holds": (240,), "vars": (), "highs": (None,)},
    }
    spec = strategies.StackSpec(
        name="memecoin", strategies=strats, base_mask=strategies.base_mask, trigger_value=strategies.trigger_value,
        groups={"g_ev": ["g_ev_f"], "g_cap": ["g_cap_f"]}, legacy_cols=["base_f"], ev_hold=120,
        in_universe=lambda X_, cols_: np.ones(len(X_), bool), label=lambda d_, H: d_.fwd_h.get(H),
        hold_s=lambda d_, H: H * 60.0, oos=fake_oos,
    )
    st = strategies.fit_stack(ds, spec=spec)
    by_name = {f.name: f for f in st.fits}
    assert set(by_name) == {"ev", "capitulation"}
    assert by_name["ev"].groups == ["g_ev"] and "g_ev_f" in by_name["ev"].cols and "g_cap_f" not in by_name["ev"].cols
    assert by_name["capitulation"].groups == ["g_cap"] and "g_cap_f" in by_name["capitulation"].cols and "g_ev_f" not in by_name["capitulation"].cols
    assert set(st.groups) == {"g_ev", "g_cap"}
    assert {"base_f", "g_ev_f", "g_cap_f"} <= set(st.cols)

    models = strategies.final_models(ds, st, spec=spec)
    assert models["strategies"]["ev"]["groups"] == ["g_ev"] and models["strategies"]["ev"]["cols"] == ["base_f", "g_ev_f"]
    assert models["strategies"]["capitulation"]["groups"] == ["g_cap"] and models["strategies"]["capitulation"]["cols"] == ["base_f", "g_cap_f"]
    dec = strategies.decide(models, ds.X[:40], ds.cols, float(ds.ts[0]), spec=spec)
    assert len(dec["strategy"]) == 40

    # pipeline._strategy_signature detects per-strategy group changes and matches legacy top-level groups seamlessly
    sig_legacy = pipeline._strategy_signature({"strategies": {"capitulation": {"hold_min": 240}}, "groups": ["rug", "flow"]})
    sig_new = pipeline._strategy_signature({"strategies": {"capitulation": {"hold_min": 240, "groups": ["rug", "flow"]}}, "groups": ["rug", "flow"]})
    sig_changed = pipeline._strategy_signature({"strategies": {"capitulation": {"hold_min": 240, "groups": ["rug"]}}, "groups": ["rug", "flow"]})
    assert sig_legacy == sig_new and sig_new != sig_changed


def test_per_chain_version_registries_retire_chains_independently(monkeypatch):
    assert set(selector.all_data_versions()) == set(markets.MARKETS)
    assert set(fly_selector.all_fly_versions()) == set(markets.MARKETS)
    assert set(selector.SELECTOR_VERSIONS) >= set(markets.MARKETS)
    assert set(selector.UNIVERSE_VERSIONS) >= set(markets.MARKETS)
    assert set(fly_selector.FLY_VERSIONS) >= set(markets.MARKETS)

    sel_snaps = {c: {"chain": c, "data": selector.data_version(c), "deployable": True} for c in markets.MARKETS}
    fly_snaps = {c: {"chain": c, "data": fly_selector.fly_version(c), "gates_ok": True,
                     "calibration": {"trades": 40, "mean": 0.03}} for c in markets.MARKETS}
    verdicts = {c: {"chain": c, "passed": True, "data": fly_selector.verdict_version(c)} for c in markets.MARKETS}

    # 1. Bumping Solana's selector version retires ONLY Solana (selector, fly, verdict); RH & ELY remain 100% current
    monkeypatch.setitem(selector.SELECTOR_VERSIONS, "sol", {**selector.SELECTOR_VERSIONS["sol"], "selector": "sol-2"})
    assert selector.is_current(sel_snaps["sol"], chain="sol") is False
    assert selector.is_current(sel_snaps["rh"], chain="rh") is True
    assert selector.is_current(sel_snaps["ely"], chain="ely") is True
    assert fly_selector.is_current(fly_snaps["sol"], chain="sol") is False
    assert fly_selector.is_current(fly_snaps["rh"], chain="rh") is True
    assert fly_selector.is_current(fly_snaps["ely"], chain="ely") is True
    assert selector.defs_match(verdicts["sol"]["data"], fly_selector.verdict_version("sol")) is False
    assert selector.defs_match(verdicts["rh"]["data"], fly_selector.verdict_version("rh")) is True
    assert selector.defs_match(verdicts["ely"]["data"], fly_selector.verdict_version("ely")) is True

    # 2. Bumping RH's FlyNet version retires ONLY RH's fly & verdict; RH's selector and SOL/ELY flies stay current
    monkeypatch.undo()
    monkeypatch.setitem(fly_selector.FLY_VERSIONS, "rh", {**fly_selector.FLY_VERSIONS["rh"], "fly": "flynet-6-rh"})
    assert fly_selector.is_current(fly_snaps["rh"], chain="rh") is False
    assert fly_selector.is_current(fly_snaps["sol"], chain="sol") is True
    assert fly_selector.is_current(fly_snaps["ely"], chain="ely") is True
    assert selector.is_current(sel_snaps["rh"], chain="rh") is True
    assert selector.defs_match(verdicts["rh"]["data"], fly_selector.verdict_version("rh")) is False
    assert selector.defs_match(verdicts["sol"]["data"], fly_selector.verdict_version("sol")) is True
    assert selector.defs_match(verdicts["ely"]["data"], fly_selector.verdict_version("ely")) is True


def test_per_chain_cache_keys_decoupled_from_other_chains(monkeypatch):
    from fly_trader.train import mature
    n = 10
    d0 = date(2026, 10, 1)
    days = np.array([d0 + timedelta(days=i % 2) for i in range(n)], dtype=object)
    mk_ds = lambda ch: decisions.DecisionSet(
        X=np.zeros((n, 2), np.float32), y=np.zeros(n, np.int8), fwd=np.zeros(n, np.float32), fwd_pess=np.zeros(n, np.float32),
        day=days, ts=np.arange(n, dtype=np.float64), mint=np.array([f"m{i}" for i in range(n)], dtype=object),
        cols=["a", "b"], horizon_s=14400.0, fwd_h={}, chain=None if ch == "sol" else np.full(n, ch, dtype=object),
    )
    ds_sol, ds_rh, ds_ely = mk_ds("sol"), mk_ds("rh"), mk_ds("ely")
    base_sol = strategies._cache_path(ds_sol, ["a", "b"], "ev-240")
    base_rh = strategies._cache_path(ds_rh, ["a", "b"], "ev-240")
    base_ely = strategies._cache_path(ds_ely, ["a", "b"], "ev-240")
    assert len({base_sol, base_rh, base_ely}) == 3

    # Bumping Solana's AGG_VERSION or UNIVERSE_VERSIONS["sol"] moves ONLY Solana's cache path
    monkeypatch.setattr(mature, "AGG_VERSION", mature.AGG_VERSION + 99)
    monkeypatch.setitem(selector.UNIVERSE_VERSIONS, "sol", "sol-univ-99")
    assert strategies._cache_path(ds_sol, ["a", "b"], "ev-240") != base_sol
    assert strategies._cache_path(ds_rh, ["a", "b"], "ev-240") == base_rh
    assert strategies._cache_path(ds_ely, ["a", "b"], "ev-240") == base_ely

    # Bumping RH's universe or selector version moves ONLY RH's cache path
    monkeypatch.undo()
    monkeypatch.setitem(selector.UNIVERSE_VERSIONS, "rh", "rh-univ-2")
    assert strategies._cache_path(ds_rh, ["a", "b"], "ev-240") != base_rh
    assert strategies._cache_path(ds_sol, ["a", "b"], "ev-240") == base_sol
    assert strategies._cache_path(ds_ely, ["a", "b"], "ev-240") == base_ely


def test_sync_live_owners_enforces_strict_single_live_book_per_chain(monkeypatch):
    from fly_trader.agent import minute_engine
    monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", True)
    sel_sol = SimpleNamespace(name="selector", chain="sol", _can_live=True, LIVE=False)
    sel_rh = SimpleNamespace(name="selector_rh", chain="rh", _can_live=True, LIVE=False)
    rising = SimpleNamespace(name="rising", chain="sol", _can_live=False, LIVE=False)
    fly_sol = SimpleNamespace(name="fly", chain="sol", LIVE=True)
    fly_rh = SimpleNamespace(name="fly_rh", chain="rh", LIVE=True)

    # Default (no handover): SelectorBook holds the live seat on every chain — even when a FlyBook is admitted
    # and racing in paper to earn its seat. RisingBook is never live.
    minute_engine.sync_live_owners([fly_sol, sel_sol, sel_rh, rising], seat_by_chain={"sol": False, "rh": False})
    assert sel_sol.LIVE is True and fly_sol.LIVE is False
    assert sel_rh.LIVE is True
    assert rising.LIVE is False

    # Even with fly_rh admitted pre-handover, selector_rh keeps the live seat and fly_rh runs in paper_phase.
    minute_engine.sync_live_owners([fly_sol, sel_sol, fly_rh, sel_rh, rising], seat_by_chain={"sol": False, "rh": False})
    assert sel_sol.LIVE is True and fly_sol.LIVE is False
    assert sel_rh.LIVE is True and fly_rh.LIVE is False

    # The moment fly_sol earns its seat via handover, ownership flips atomically on SOL alone (RH untouched).
    minute_engine.sync_live_owners([fly_sol, sel_sol, fly_rh, sel_rh, rising], seat_by_chain={"sol": True, "rh": False})
    assert fly_sol.LIVE is True and sel_sol.LIVE is False
    assert sel_rh.LIVE is True and fly_rh.LIVE is False

    # If the selector wins the seat back in the 24h seat review, live ownership returns immediately to sel_sol.
    minute_engine.sync_live_owners([fly_sol, sel_sol, fly_rh, sel_rh, rising], seat_by_chain={"sol": False, "rh": False})
    assert sel_sol.LIVE is True and fly_sol.LIVE is False

    # Fallback: if only FlyBook exists on a chain (no primary SelectorBook) with LIVE_WITHOUT_HANDOVER=True, fly owns live.
    minute_engine.sync_live_owners([fly_sol], seat_by_chain={"sol": False})
    assert fly_sol.LIVE is True

    # With LIVE_WITHOUT_HANDOVER=False, neither book owns live until handover is earned; once earned, fly owns live.
    monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", False)
    minute_engine.sync_live_owners([fly_sol, sel_sol, sel_rh], seat_by_chain={"sol": False, "rh": False})
    assert sel_sol.LIVE is False and fly_sol.LIVE is False and sel_rh.LIVE is False
    minute_engine.sync_live_owners([fly_sol, sel_sol], seat_by_chain={"sol": True})
    assert fly_sol.LIVE is True and sel_sol.LIVE is False


def test_fly_book_runs_paper_only_when_selector_holds_seat_and_admit_clears_stale_handover(db_conn, monkeypatch):
    from datetime import datetime, timezone
    from fly_trader.agent import fly_session, handover, minute_engine, paper_trading, selector_session
    from fly_trader.db.connection import transaction

    # 1. When FlyBook.LIVE is False (selector holds live seat), on_minute never calls _go_live and completes after_minute.
    calls = []
    d = {"allow": np.array([True]), "vetoed": np.array([False]), "score": np.array([0.2]),
         "threshold": np.array([0.1]), "hold_s": np.array([14400.0]), "strategy": np.array(["capitulation"], dtype=object),
         "tables": [[]], "reason": np.array(["trade"], dtype=object)}
    monkeypatch.setattr(paper_trading, "plan_minute", lambda ctx, **kw: calls.append("plan") or {"beat_id": 9, "entries": ["e"], "rebuy": {}})
    me_paper = SimpleNamespace(
        LIVE=False, has_seat=False, rising_live=False, race_started_at=0.0, beat_no=0,
        BOOK="paper_fly", run_id="run", broker=None, KIND="fly", chain="sol",
        names=["capitulation"], holds={"capitulation": 14400.0},
        _commands=lambda conn, t: None, _fast=lambda: True, _decide=lambda c: {"decision": d, "picks": 1},
        trades_live=lambda conn: True,
        _go_live=lambda *a, **k: calls.append("go_live") or {},
        after_minute=lambda c: calls.append("after_minute") or {"stage": "trading", "picks": 1},
    )
    ctx = SimpleNamespace(conn=None, m1=datetime(2026, 12, 11, 16, 0, tzinfo=timezone.utc), m1_epoch=1_796_999_999.0,
                          lag_s=0.0, trade=True, fresh=True, mints=["M"], infos=[{}])
    monkeypatch.setattr(fly_session.handover, "state", lambda conn, chain: None)
    res = fly_session.FlyBook.on_minute(me_paper, ctx)
    assert calls == ["plan", "after_minute"]
    assert res["stage"] == "trading"

    # 2. admit_books clears a stale handover when no fly qualifies on current definitions (returns seat to selector).
    monkeypatch.setattr(config, "RH_ENABLED", False); monkeypatch.setattr(config, "ELY_ENABLED", False)
    monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", True)
    with transaction() as conn:
        handover.record(conn, {"bootstrap": 999, "at": "2026-11-01T00:00:00+00:00"}, "sol")
    try:
        monkeypatch.setattr(fly_session, "try_start", lambda live, chain="sol", brain=None: (None, "the fly's replay did not pass"))
        monkeypatch.setattr(selector_session, "SelectorBook", lambda chain="sol", live=False: SimpleNamespace(
            name="selector", chain=chain, _can_live=bool(live), LIVE=False, write_startup_status=lambda: None))
        new = minute_engine.admit_books(minute_engine.MinuteEngine(), live=True)
        with transaction() as conn:
            assert handover.state(conn, "sol") is None
        assert len(new) == 1 and new[0].name == "selector" and new[0].LIVE is True
    finally:
        with transaction() as conn:
            handover.clear(conn, "sol")


def test_live_by_default_and_runner_respects_per_chain_live_flags(monkeypatch):
    import ast
    from pathlib import Path
    from fly_trader.agent import minute_engine, runner

    # 1. Verify config.py source defaults: live & selector-in-seat are ON by default on every network
    #    (pytest's conftest.py sets them to "0" in os.environ for test isolation).
    tree = ast.parse((Path(config.__file__)).read_text())
    defaults = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if isinstance(node.value, ast.Call) and getattr(node.value.func, "id", None) == "env_bool" and len(node.value.args) >= 2:
                try:
                    defaults[name] = ast.literal_eval(node.value.args[1])
                except ValueError:
                    pass
    for flag in ("LIVE_ENABLED", "RH_LIVE_ENABLED", "ELY_LIVE_ENABLED", "LIVE_WITHOUT_HANDOVER"):
        assert defaults[flag] is True, f"{flag} must default to True"
    assert config.KALSHI_DEPRECATED is True and config.KALSHI_ENABLED is False
    assert not any((config.KALSHI_LIVE_ENABLED, config.KALSHI_TAKER_LIVE, config.KALSHI_MAKER_LIVE))

    # 2. Turning off Solana (LIVE_ENABLED=False) must NOT turn off RH or Elysium in runner._main.
    seen = []
    monkeypatch.setattr(config, "RESET_ON_START", False)
    monkeypatch.setattr(config, "LIVE_ENABLED", False)
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "ELY_ENABLED", False)
    monkeypatch.setattr(config, "ELY_LIVE_ENABLED", False)
    monkeypatch.setattr(runner, "record_event", lambda *a, **k: None)
    monkeypatch.setattr(minute_engine, "main", lambda stop_event=None, live=False, check_lock=None: seen.append(live))
    runner._main()
    assert seen == [True]

    # 3. Only when every enabled memecoin chain has live explicitly disabled does runner pass live=False.
    seen.clear()
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", False)
    runner._main()
    assert seen == [False]


def test_selector_book_live_first_executes_before_paper_and_respects_handover(monkeypatch):
    from datetime import datetime, timezone
    from fly_trader.agent import handover, live_first, paper_trading

    events = []
    written = []

    class FakeMirror:
        def minute(self, ctx, **kw):
            events.append(("mirror.minute", kw["beat_id"], len(kw["entries"])))
            return {"entered": len(kw["entries"]), "stage": "ok"}

        def after(self, conn, ctx, **kw):
            events.append(("mirror.after", kw["beat_id"]))
            return {"reconciled": True}

    fake_mirror = FakeMirror()
    monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", True)
    monkeypatch.setattr(live_first, "signing_refused", lambda chain: None)
    monkeypatch.setattr(live_first, "mirror", lambda chain, h=None: fake_mirror)
    monkeypatch.setattr(live_first, "mirror_of", lambda chain: fake_mirror)
    monkeypatch.setattr(handover, "state", lambda conn, chain: None)
    monkeypatch.setattr(paper_trading, "plan_minute", lambda *a, **kw: events.append("plan_minute") or {
        "beat_id": 42, "entries": [{"mint": "0xabc", "decision_id": 9, "score": 0.2}], "rebuy": {}, "picks": 1,
    })
    monkeypatch.setattr(paper_trading, "book_minute", lambda ctx, plan: events.append("book_minute") or {"beat_id": 42, "open": 1, "wealth": 0.3})

    import threading
    sb = selector_session.SelectorBook.__new__(selector_session.SelectorBook)
    sb._swap_lock = threading.Lock()
    sb.chain = "rh"; sb.market = markets.RH; sb.name = "selector_rh"; sb.BOOK = "paper_rh_selector"; sb.KIND = "selector_rh"
    sb.status_key = "selector_status_rh"; sb._can_live = True; sb.LIVE = True; sb._phase = None; sb._rising_live = False
    sb.horizon_s = 14400; sb.broker = None; sb.run_id = "run-1"; sb.beat_no = 0; sb.snapshot_id = 1730
    sb.model = SimpleNamespace(threshold=0.1104, sizing=None, stack={"strategies": {"ev_tb": {}}}, score=lambda X: np.array([0.2]))
    sb.idx = np.array([0]); sb._decide = lambda ctx: None; sb._write_status = lambda conn, st: written.append(st)

    class DummyConn:
        @contextlib.contextmanager
        def transaction(self):
            yield

    ctx = SimpleNamespace(conn=DummyConn(), m1=datetime(2026, 12, 9, 2, 0, tzinfo=timezone.utc), agg={"0xabc": {}},
                          mints=["0xabc"], infos=[{}], X=np.zeros((1, 1), np.float32), trade=True, fresh=True)
    sb.on_minute(ctx)
    sb.after_minute(ctx)
    # Strict live-first order: plan -> live orders -> paper booking -> live bookkeeping
    assert events == ["plan_minute", ("mirror.minute", 42, 1), "book_minute", ("mirror.after", 42)]
    assert written[-1]["live_trading"] is True and written[-1]["live"]["reconciled"] is True

    # If a handover exists (fly holds the seat), SelectorBook must NOT send live orders
    events.clear(); written.clear()
    monkeypatch.setattr(handover, "state", lambda conn, chain: {"at": "2026-12-09T00:00:00Z"})
    sb.on_minute(ctx)
    sb.after_minute(ctx)
    assert events == ["plan_minute", "book_minute"]
    assert written[-1]["live_trading"] is False


def test_fly_paper_racing_admission_and_default_plasticity(tmp_path, db_conn, monkeypatch):
    """Any current, network-healthy (gates_ok=True) fly bootstrap may enter the paper race against its chain's
    selector even without a passed historical replay or positive 7-day calibration week; strategies missing from
    a replay verdict receive conservative online plasticity defaults rather than being frozen at alpha=0."""
    from fly_trader.agent import fly_session
    from fly_trader.db.connection import transaction
    from fly_trader.train import fly_replay, fly_selector

    sol_bad_cal = {"chain": "sol", "data": fly_selector.fly_version("sol"), "gates_ok": True,
                   "calibration": {"trades": 12, "mean": -0.05}}
    sol_bad_net = {"chain": "sol", "data": fly_selector.fly_version("sol"), "gates_ok": False,
                   "gate_failures": ["MBONs saturated"]}
    rh_healthy = {"chain": "rh", "data": fly_selector.fly_version("rh"), "gates_ok": True,
                  "calibration": {"trades": 8, "mean": -0.02}}
    assert fly_selector.deployable(sol_bad_cal, chain="sol")[0] is False
    assert fly_selector.paper_admissible(sol_bad_cal, chain="sol")[0] is True
    assert fly_selector.paper_admissible(sol_bad_net, chain="sol")[0] is False
    assert fly_selector.paper_admissible(sol_bad_cal, chain="rh")[0] is False
    assert fly_selector.paper_admissible(rh_healthy, chain="rh")[0] is True

    d_alpha, d_hl = fly_session.DEFAULT_PLASTIC_ALPHA, fly_session.DEFAULT_PLASTIC_HALF_LIFE_DAYS
    assert fly_session.FlyBook._chain_cfg(None, "sol", ["ev", "whale_capitulation"]) == {
        "ev": (d_alpha, d_hl), "whale_capitulation": (d_alpha, d_hl),
    }
    assert fly_session.FlyBook._chain_cfg({}, "rh", ["ev_tb"]) == {"ev_tb": (d_alpha, d_hl)}
    partial_verdict = {
        "chains": {
            "sol": {
                "passed": False,
                "per_strategy": {
                    "whale_capitulation": {"alpha": 1e-3, "chosen": {"half_life_days": 1.0}},
                    "capitulation": {"alpha": 0.0, "half_life_days": None},
                },
            }
        }
    }
    assert fly_session.FlyBook._chain_cfg(partial_verdict, "sol", ["ev", "whale_capitulation", "capitulation"]) == {
        "ev": (d_alpha, d_hl),
        "whale_capitulation": (1e-3, 1.0),
        "capitulation": (0.0, None),
    }

    sol_f = tmp_path / "fly_sol.pt"; sol_f.write_bytes(b"sol")
    rh_f = tmp_path / "fly_rh.pt"; rh_f.write_bytes(b"rh")
    sids = []
    try:
        with transaction() as conn:
            sids.append(int(conn.execute(
                "INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s,%s,'fly_selector',%s) RETURNING id",
                (str(sol_f), "ps1", json.dumps(sol_bad_cal)),
            ).fetchone()["id"]))
            sids.append(int(conn.execute(
                "INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s,%s,'fly_selector',%s) RETURNING id",
                (str(rh_f), "pr1", json.dumps(rh_healthy)),
            ).fetchone()["id"]))
            assert fly_selector.latest_deployable(conn, chain="sol") is None
            assert fly_selector.latest_paper_admissible(conn, chain="sol")["id"] == sids[0]
            assert fly_selector.latest_paper_admissible(conn, chain="rh")["id"] == sids[1]

        created = []
        monkeypatch.setattr(fly_replay, "verdict", lambda chain=None: ({"passed": False, "chains": {"sol": {"passed": False}}} if chain == "sol" else None))
        monkeypatch.setattr(fly_session, "FlyBook", lambda boot, v, live=False, chain="sol", brain=None: created.append((boot["id"], v, chain)) or SimpleNamespace(boot_id=boot["id"], chain=chain))
        fb_sol, why_sol = fly_session.try_start(live=True, chain="sol")
        fb_rh, why_rh = fly_session.try_start(live=True, chain="rh")
        assert why_sol == "ok" and fb_sol.boot_id == sids[0]
        assert why_rh == "ok" and fb_rh.boot_id == sids[1]
        assert created[0][0] == sids[0] and created[0][2] == "sol"
        assert created[1][0] == sids[1] and created[1][1] == {} and created[1][2] == "rh"
    finally:
        with transaction() as conn:
            if sids:
                conn.execute("DELETE FROM brain_snapshots WHERE id = ANY(%s)", (sids,))
