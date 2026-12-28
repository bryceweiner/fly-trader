"""Regression tests for WS-H adversarial audit fixes:
C-10, H-25, H-26, H-27, H-28, H-29, M-24, and T7-14..15.
All fixtures are synthetic — no production data or network access.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from fly_trader import config
from fly_trader.brain import connectome as cn, plastic
from fly_trader.train import (
    corpus_features,
    decisions,
    fly_calibrate,
    fly_governance,
    fly_replay,
    fly_selector,
    matched_pair,
    mature,
    model_io,
    pipeline,
    progress,
    scaling,
    selector,
    strategies,
)
from tests.test_fly_distill import _graph, _market_ds


# ---------------------------------------------------------------- C-10 (T7-01): non-finite labels / tags never poison D
def test_c10_plastic_bank_skips_nonfinite_rows_and_preserves_D(caplog):
    torch.manual_seed(0)
    net = fly_selector.FlyNet(_graph(), obs_dim=6, device="cpu")
    bank = plastic.PlasticBank(net, [(0.0, math.inf), (1e-2, 7.0)], fly_selector.SCALE, nu=1.0)
    with torch.no_grad():
        y_dn, u0, k = net.forward_parts(torch.randn(4, 6))
    # All non-finite labels: D stays unchanged and finite
    D_before = bank.D.clone()
    tags = plastic.Tags(keys=[0, 1, 2, 3], ts=np.zeros(4), y_dn=y_dn, u0=u0, k=k, w=torch.ones(2, 4))
    with caplog.at_level(logging.WARNING):
        st = bank.update(tags, torch.tensor([float("nan"), float("inf"), float("-inf"), float("nan")]), 10.0)
    assert st["n"] == 0 and st.get("skipped_nonfinite") == 4
    assert torch.equal(bank.D, D_before) and torch.isfinite(bank.D).all()

    # Mix of finite and non-finite inputs: only finite rows update D
    u0_bad = u0.clone(); u0_bad[1, 0] = float("nan")
    tags_mix = plastic.Tags(keys=[0, 1, 2, 3], ts=np.zeros(4), y_dn=y_dn, u0=u0_bad, k=k, w=torch.ones(2, 4))
    y_pred = torch.zeros(2, 4); y_pred[1, 2] = float("inf")
    st2 = bank.update(tags_mix, torch.tensor([0.1, 0.2, 0.3, float("nan")]), 20.0, y_pred=y_pred)
    assert st2["n"] == 1 and torch.isfinite(bank.D).all()


def test_c10_fly_replay_filters_nonfinite_labels_before_update(monkeypatch):
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(fly_replay.fly_calibrate, "RULE", "total")
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_replay.prog, "update", lambda *a, **k: None)
    ds = _market_ds(days=14, per_day=200)
    # Poison half the labels in the replay window with NaN
    ds.fwd_pess[ds.day >= ds.days[9]] = np.where(np.arange((ds.day >= ds.days[9]).sum()) % 2 == 0, np.nan, 0.05)
    fly, boot = fly_selector.bootstrap(ds, ds.days[9], graph=_graph(), device="cpu")
    fly.set_line(fly.strategies[0], "sol", -1.0, [])
    seen_r = []
    real_upd = plastic.PlasticBank.update

    def spy_upd(self, tags, r, t, pathway="outcome", y_pred=None):
        assert torch.isfinite(r).all()
        assert y_pred is not None and torch.isfinite(y_pred).all()
        seen_r.append(len(r))
        return real_upd(self, tags, r, t, pathway=pathway, y_pred=y_pred)

    monkeypatch.setattr(plastic.PlasticBank, "update", spy_upd)
    fly_replay.run(ds=ds, fly=fly, boot=boot, start_day=9, configs=[(0.0, math.inf), (1e-3, 3.0)], save_verdict=False)
    assert sum(seen_r) > 0


# ---------------------------------------------------------------- H-25 (T7-02): model_io atomic write, sha256, allow_root, symlink, convert_legacy
def test_h25_model_io_sha256_containment_symlink_and_convert_gate(tmp_path):
    root = tmp_path / "brain"; root.mkdir()
    outside = tmp_path / "outside.pt"
    p = root / "ok.pt"
    model_io.torch_save({"w": torch.ones(2)}, p)
    good_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert model_io.torch_load(p, expected_sha256=good_sha, allow_root=root)["w"].shape == (2,)

    # Wrong sha256 rejected
    with pytest.raises(model_io.UnsafeModel, match="sha256"):
        model_io.torch_load(p, expected_sha256="0" * 64, allow_root=root)

    # Escape outside allow_root rejected
    model_io.torch_save({"w": torch.zeros(2)}, outside)
    with pytest.raises(model_io.UnsafeModel, match="escapes"):
        model_io.torch_load(outside, allow_root=root)

    # Symlink rejected even inside allow_root
    link = root / "link.pt"
    link.symlink_to(p)
    with pytest.raises(model_io.UnsafeModel, match="symlink"):
        model_io.torch_load(link, allow_root=root)

    # convert_legacy refuses without explicit expected_sha256
    with pytest.raises(model_io.UnsafeModel, match="expected_sha256"):
        model_io.convert_legacy()


def test_h25_selector_load_snapshot_and_latest_enforce_sha256(db_conn, tmp_path, monkeypatch):
    from sklearn.ensemble import HistGradientBoostingRegressor
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    monkeypatch.setattr(selector, "SELECTOR_DIR", tmp_path / "selectors")
    X = np.random.default_rng(0).normal(size=(100, 2)).astype(np.float32)
    sc = scaling.RobustScaler.fit(X)
    gbm = HistGradientBoostingRegressor(max_iter=2).fit(sc.transform(X), X[:, 0])
    m = selector.SelectorModel(gbm=gbm, scaler=sc, cols=["a", "b"], threshold=0.01, horizon_min=15, trained_through="2026-10-01",
                               metrics={"chain": "sol", "data": selector.data_version("sol"), "deployable": True})
    path, sid = selector.save(m, chain="sol")
    loaded = selector.load_snapshot(sid)
    assert loaded is not None and loaded.cols == ["a", "b"]
    # Tamper with file bytes -> sha256 mismatch refused
    orig = path.read_bytes()
    path.write_bytes(orig + b"tamper")
    with pytest.raises(model_io.UnsafeModel, match="sha256"):
        selector.load_snapshot(sid)
    # Restore bytes, clear DB sha256 -> refused (fail closed)
    path.write_bytes(orig)
    db_conn.execute("UPDATE brain_snapshots SET sha256 = NULL WHERE id = %s", (sid,))
    db_conn.commit()
    with pytest.raises(model_io.UnsafeModel, match="missing sha256"):
        selector.load_snapshot(sid)


# ---------------------------------------------------------------- H-26 (T7-03): end-to-end D propagation in fly_replay
def test_h26_fly_replay_propagates_D_end_to_end_and_passes_y_pred(monkeypatch):
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(fly_replay.fly_calibrate, "RULE", "total")
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_replay.prog, "update", lambda *a, **k: None)
    ds = _market_ds(days=14, per_day=180)
    fly, boot = fly_selector.bootstrap(ds, ds.days[9], graph=_graph(), device="cpu")
    fly.set_line(fly.strategies[0], "sol", -1.0, [])

    prop_Ds = []
    real_parts_all = fly.parts_all

    def spy_parts_all(X, D=None):
        if D is not None:
            prop_Ds.append(D.detach().clone())
        return real_parts_all(X, D=D)

    y_preds_seen = []
    real_upd = plastic.PlasticBank.update

    def spy_upd(self, tags, r, t, pathway="outcome", y_pred=None):
        assert y_pred is not None
        if bool((self.D[1] != 0).any()):
            row_ids = np.array([int(row) for row, _ in tags.keys], dtype=np.int64)
            with torch.no_grad():
                Y_c, u_c, _ = real_parts_all(ds.X[row_ids], D=self.D[1])
                expected = fly.net.readout(Y_c[:, 0], u_c, None, D=None, s=0) / fly.net.scale
            assert torch.allclose(y_pred[1], expected, atol=1e-5)
            y_preds_seen.append(1)
        return real_upd(self, tags, r, t, pathway=pathway, y_pred=y_pred)

    monkeypatch.setattr(fly, "parts_all", spy_parts_all)
    monkeypatch.setattr(plastic.PlasticBank, "update", spy_upd)
    fly_replay.run(ds=ds, fly=fly, boot=boot, start_day=9, configs=[(0.0, math.inf), (5e-3, 30.0)], save_verdict=False)
    assert len(prop_Ds) > 0 and any(bool((d != 0).any()) for d in prop_Ds)
    assert len(y_preds_seen) > 0


# ---------------------------------------------------------------- H-27 (T7-04, T7-08): explicit chain & provenance checks
def test_h27_decisions_build_requires_explicit_chain():
    with pytest.raises(ValueError, match="requires explicit chain"):
        decisions.build(days=5)


def test_h27_chain_verdict_is_current_and_deployed_teacher_reject_missing_chain_or_cols(monkeypatch):
    # selector.is_current requires "cols" and exact defs match
    cur = selector.data_version("sol")
    no_cols = {k: v for k, v in cur.items() if k != "cols"}
    assert selector.is_current({"chain": "sol", "data": no_cols}, chain="sol") is False
    assert selector.is_current({"chain": "sol", "data": {**cur, "extra_bad": 1}}, chain="sol") is False
    assert selector.is_current({"chain": "sol", "data": cur}, chain="sol") is True
    # selector.chain_verdict rejects model_chain is None
    edge = {"n": 40, "mean": 0.1, "random_mean": -0.02, "deployable": True}
    ok, why = selector.chain_verdict({"chains": {"sol": edge}}, "sol")
    assert ok is False and "missing chain provenance" in why

    # deployed_teacher rejects model_chain is None and empty train
    from fly_trader.agent import selector_session as ss
    ds = _market_ds(days=4, per_day=20)
    ev = {"cols": ["f0", "f1"], "line": 0.04, "hold_min": 120, "thr": {}, "high": None}
    monkeypatch.setattr(ss, "pinned_snapshot", lambda chain=None: 55)
    monkeypatch.setattr(selector, "load_snapshot", lambda sid: SimpleNamespace(stack={"strategies": {"ev": ev}}, metrics={}))
    t, note, sid = fly_selector.deployed_teacher(ds, np.ones(len(ds.y), bool), chain="sol")
    assert t is None and sid is None and "missing chain provenance" in note
    monkeypatch.setattr(selector, "load_snapshot", lambda sid: SimpleNamespace(stack={"strategies": {"ev": ev}}, metrics={"chain": "sol"}))
    t2, note2, sid2 = fly_selector.deployed_teacher(ds, np.zeros(len(ds.y), bool), chain="sol")
    assert t2 is None and sid2 is None and "no training rows" in note2


def test_h27_row_chains_and_rows_on_chains_support_ely():
    cols = ["chain_rh", "chain_ely"]
    X = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert fly_selector.row_chains(X, cols).tolist() == ["sol", "rh", "ely"]
    assert strategies.rows_on_chains(X, cols, ("ely",)).tolist() == [False, False, True]
    assert strategies.rows_on_chains(X, ["f0"], ("ely",), chain="ely").tolist() == [True, True, True]


def test_h27_pipeline_latest_selector_snap_not_truncated_by_other_chain(db_conn, tmp_path):
    sol_f = tmp_path / "sol.skops"; sol_f.write_bytes(b"s")
    rh_f = tmp_path / "rh.skops"; rh_f.write_bytes(b"r")
    sol_meta = {"chain": "sol", "data": selector.data_version("sol"), "deployable": True}
    rh_meta = {"chain": "rh", "data": selector.data_version("rh"), "deployable": True}
    sol_id = db_conn.execute("INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s, 'a', 'selector', %s) RETURNING id",
                             (str(sol_f), json.dumps(sol_meta))).fetchone()["id"]
    for _ in range(35):
        db_conn.execute("INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s, 'b', 'selector', %s)",
                        (str(rh_f), json.dumps(rh_meta)))
    db_conn.commit()
    got = pipeline._latest_selector_snap("sol")
    assert got is not None and got["id"] == sol_id


# ---------------------------------------------------------------- H-28 (T7-05): clip_returns uniform across memecoins
def test_h28_clip_returns_applied_in_calibrate_and_selector_choose_line():
    raw = np.array([-2.0, -0.5, 0.2, 50.0, float("nan")])
    c = strategies.clip_returns(raw)
    assert c[0] == -1.0 and c[1] == -0.5 and c[2] == 0.2 and c[3] == strategies.RANDOM_REMOVAL_CAP and np.isnan(c[4])
    n = 120
    ts = np.arange(n, dtype=np.float64) * 1000.0
    mint = np.array([f"M{i}" for i in range(n)], dtype=object)
    scores = np.full(n, 0.05)
    rets = np.full(n, -0.05); rets[0] = 500.0
    cal = fly_calibrate.calibrate(ts, mint, 60.0, scores, rets, min_trades=10, rule="total")
    # Mean uses clipped +3.0 instead of +500.0
    assert cal.mean == pytest.approx((strategies.RANDOM_REMOVAL_CAP - 0.05 * (n - 1)) / n)
    ds = decisions.DecisionSet(X=np.zeros((n, 1), np.float32), y=np.zeros(n, np.int8), fwd=rets.astype(np.float32),
                               fwd_pess=rets.astype(np.float32), day=np.array([date(2026, 9, 1)] * n, dtype=object),
                               ts=ts, mint=mint, cols=["a"], horizon_s=60.0)
    _, tbl = selector.choose_line(ds, scores, np.ones(n, bool))
    assert tbl[0]["total"] == pytest.approx(strategies.RANDOM_REMOVAL_CAP - 0.05 * (n - 1), rel=1e-5)


# ---------------------------------------------------------------- H-29 (T7-06, T7-07): cache keys, purge gap, checkpoint fp
def test_h29_cache_key_includes_sol_skill_selector_and_hyperparams(monkeypatch):
    ds = _market_ds(days=4, per_day=20)
    base = strategies._cache_path(ds, ["f0"], "ev|hold120")
    monkeypatch.setattr(strategies, "BAG_SEEDS", strategies.BAG_SEEDS + 1)
    assert strategies._cache_path(ds, ["f0"], "ev|hold120") != base
    monkeypatch.undo()
    monkeypatch.setitem(selector.SELECTOR_VERSIONS, "sol", {**selector.SELECTOR_VERSIONS["sol"], "selector": "per-chain-99"})
    assert strategies._cache_path(ds, ["f0"], "ev|hold120") != base
    monkeypatch.undo()
    # Non-Solana cache remains decoupled from Solana selector bump
    ds_rh = ds.subset(np.ones(len(ds.y), bool)); ds_rh.chain = np.full(len(ds.y), "rh", dtype=object)
    rh_base = strategies._cache_path(ds_rh, ["f0"], "ev|hold120")
    monkeypatch.setitem(selector.SELECTOR_VERSIONS, "sol", {**selector.SELECTOR_VERSIONS["sol"], "selector": "per-chain-99"})
    assert strategies._cache_path(ds_rh, ["f0"], "ev|hold120") == rh_base


def test_h29_train_fly_disables_early_stopping_instead_of_unpurged_fallback(monkeypatch, caplog):
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "VAL_MIN_ROWS", 10)
    # 1-day set with huge horizon (24h) -> purge removes > half of training rows
    ds = _market_ds(days=2, per_day=120)
    ds.horizon_s = 24 * 3600.0
    t = selector.fit(ds, np.ones(len(ds.y), bool), seed=0)
    with caplog.at_level(logging.WARNING):
        fly, info = fly_selector.train_fly(ds, np.ones(len(ds.y), bool), t, epochs=2, batch=64, graph=_graph(), device="cpu")
    assert fly is not None and info["val_rows"] == 0 and info["early_stop"] is None
    assert any("disabling early stopping" in rec.message for rec in caplog.records)


def test_h29_flynet_rejects_nonpositive_k_steps():
    with pytest.raises(ValueError, match="k_steps must be >= 1"):
        fly_selector.FlyNet(_graph(), obs_dim=4, k_steps=0, device="cpu")


# ---------------------------------------------------------------- M-24 & T7-14..15
def test_m24_memecoin_day_clustered_gate_and_versus_deployed_in_sample(monkeypatch):
    d0 = date(2026, 9, 1)
    # 20 days: 19 losing days (-0.01 x 5), 1 booming day (+0.40 x 5) -> PF = 2.0/0.95 = 2.1, n=100, but noisy p_val > 0.05!
    n_days = 20; per_day = 5; n = n_days * per_day
    days = np.array([d0 + timedelta(days=i // per_day) for i in range(n)], dtype=object)
    rets = np.full(n, -0.01, dtype=np.float32); rets[:per_day] = 0.40
    ds = decisions.DecisionSet(X=np.zeros((n, 1), np.float32), y=(rets > 0).astype(np.int8), fwd=rets, fwd_pess=rets,
                               day=days, ts=np.arange(n, dtype=np.float64) * 100.0, mint=np.array([f"m{i}" for i in range(n)], dtype=object),
                               cols=["a"], horizon_s=60.0)
    sc = strategies.score_trades(ds, np.arange(n), rets, d0)
    assert sc.pf > 1.3 and sc.n == 100 and sc.days == 20 and sc.p_val is not None and sc.p_val > 0.05
    assert sc.base_ok is False
    ok_d, why_d = selector.deploy_decision({"n": 100, "mean": float(rets.mean()), "days": sc.days, "p_val": sc.p_val}, {"mean": -0.02}, min_days=7)
    assert ok_d is False and "significant" in why_d

    # versus_deployed: inc_in_sample=True incumbent must NOT veto OOS challenger
    from fly_trader.agent import selector_session as ss
    monkeypatch.setattr(ss, "deployed", lambda conn, chain: {"id": 77, "path": "p"})
    inc = SimpleNamespace(trained_through="2026-11-02", blind={}, stack={"strategies": {"ev": {"cols": ["a"]}}})
    monkeypatch.setattr(selector, "load_snapshot", lambda sid: inc)
    monkeypatch.setattr(strategies, "score_holdout", lambda sub, st, ds_: {"n": 10, "total": 99.0, "mean": 1.0, "days": ["2026-11-01", "2026-11-02"]})
    ds_v = decisions.DecisionSet(X=np.zeros((2, 1), np.float32), y=np.zeros(2, np.int8), fwd=np.zeros(2, np.float32), fwd_pess=np.zeros(2, np.float32),
                                 day=np.array([date(2026, 11, 1), date(2026, 11, 2)], dtype=object), ts=np.array([1.0, 2.0]),
                                 mint=np.array(["a", "b"], dtype=object), cols=["a"], horizon_s=14400.0, chain=np.array(["sol", "sol"], dtype=object))
    by = {"sol": {"n": 10, "total": 1.0, "days": ["2026-11-01", "2026-11-02"]}}
    selector.versus_deployed(ds_v, by, [date(2026, 11, 1), date(2026, 11, 2)])
    assert by["sol"]["vs"]["incumbent_in_sample"] is True and by["sol"]["vs"]["wins"] is True


def test_m24_taken_idx_exact_with_large_group_ids():
    # Previously gid * span in float64 could lose sub-second precision for large spans/groups.
    n_groups = 100
    t_base = 1_790_000_000.0
    ts = np.tile(np.array([t_base, t_base + 59.999, t_base + 60.0]), n_groups)
    mint = np.repeat(np.array([f"M{i:06d}" for i in range(n_groups)], dtype=object), 3)
    got = decisions.taken_idx(ts, mint, 60.0, np.arange(len(ts)))
    # Per group, picks index 0 and index 2 (NOT index 1 at +59.999s)
    assert len(got) == 2 * n_groups
    assert set((got % 3).tolist()) == {0, 2}


def test_m24_paired_edge_p_gates_plastic_margin():
    days = np.repeat(np.arange(12), 5)
    # Plastic slightly beats frozen on average (+0.02) with huge paired variance -> paired p > 0.05
    rng = np.random.default_rng(1)
    rf = rng.normal(0.05, 0.2, len(days))
    noise = rng.normal(0.0, 0.2, len(days))
    noise = noise - noise.mean() + 0.015
    rp = rf + noise
    assert float(rp.mean()) > float(rf.mean())
    pp = fly_replay.paired_edge_p(rp, days, rf, days)
    assert pp is not None and pp > fly_replay.EDGE_P
    ok, why = fly_replay.gate({"n": len(rp), "mean": float(rp.mean())}, {"mean": -0.02}, 0.01,
                              frozen={"n": len(rf), "mean": float(rf.mean())}, is_plastic=True, plastic_vs_frozen_p=pp)
    assert ok is False and "significant" in why


def test_m24_connectome_containment_and_corrupt_scale_and_plastic_load_state(tmp_path, monkeypatch):
    cdir = tmp_path / "connectome"; cdir.mkdir()
    monkeypatch.setattr(cn, "CONNECTOME_DIR", cdir)
    monkeypatch.setattr(cn, "CURRENT_FILE", cdir / "current.txt")
    monkeypatch.setattr(cn, "SCALE_FILE", cdir / "scale.json")
    (cdir / "current.txt").write_text("../../etc/passwd")
    with pytest.raises(ValueError, match="escapes"):
        cn.current_connectome_path()
    (cdir / "scale.json").write_text("{not valid json")
    with pytest.raises(ValueError, match="corrupt connectome scale file"):
        cn._scale_for("x.npz")

    # PlasticBank.load_state rejects bad nu / NaN D; select_per_strategy keeps float-tuple configs
    net = fly_selector.FlyNet(_graph(), obs_dim=4, device="cpu", n_strategies=2)
    bk = plastic.PlasticBank(net, [(0.0, math.inf), (1e-3, 7.0)], fly_selector.SCALE, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
    st = bk.state()
    st_bad_nu = {**st, "nu": 0.0}
    with pytest.raises(ValueError, match="nu must be finite and > 0"):
        bk.load_state(st_bad_nu)
    st_nan = {**st, "D": torch.full_like(st["D"], float("nan"))}
    with pytest.raises(ValueError, match="non-finite"):
        bk.load_state(st_nan)
    sel_b = bk.select_per_strategy([1, 0])
    assert isinstance(sel_b.configs[0][0], float) and isinstance(sel_b.configs[0][1], float)
    sel_b.load_state(sel_b.state())


def test_t7_14_15_scaling_gov_gate_check_progress_and_matched_pair_restore(tmp_path, monkeypatch, caplog):
    # scaling.py handles NaN/Inf cleanly and validates scale > 1e-12
    X = np.array([[1.0, float("nan")], [2.0, float("inf")], [3.0, float("-inf")], [4.0, float("nan")]], dtype=np.float32)
    sc = scaling.RobustScaler.fit(X)
    assert np.isfinite(sc.center).all() and (sc.scale > 1e-12).all() and np.isfinite(sc.transform(X)).all()
    with pytest.raises(ValueError, match="scale must be finite"):
        scaling.RobustScaler(np.zeros(2), np.array([1.0, 0.0]))

    # fly_governance.check uses joint finite mask across ic_rows and ic_frozen_rows
    rng = np.random.default_rng(0)
    s = rng.normal(size=6000); y = s + rng.normal(scale=0.1, size=6000)
    sf = s.copy(); sf[:500] = np.nan
    out_g = fly_governance.check(None, (s, y), 0.1, ic_frozen_rows=(sf, y))
    assert out_g["ic"] == pytest.approx(out_g["ic_frozen"], abs=1e-12)

    # fly_selector.gate_check fails closed when slope is None/non-finite
    ok_gc, why_gc = fly_selector.gate_check({"mbon_share": 0.5, "mbon_saturated": 0.0, "slope": None})
    assert ok_gc is False and any("unavailable" in w for w in why_gc)

    # progress.update logs warning on DB error instead of silently swallowing
    def boom():
        raise RuntimeError("db offline")
    monkeypatch.setattr(progress, "transaction", boom)
    with caplog.at_level(logging.WARNING):
        progress.update("stage", 1, 2, force=True)
    assert any("db offline" in rec.message for rec in caplog.records)

    # corpus_features._rq guards p_grad <= 0
    with pytest.raises(ValueError, match="p_grad"):
        corpus_features._rq(1.0, 0.0)

    # matched_pair restores FR.TRADES_DIR even when FR.run raises
    orig_dir = fly_replay.TRADES_DIR
    monkeypatch.setattr(matched_pair, "_quiet_progress", lambda: None)
    monkeypatch.setattr(decisions, "build", lambda **k: SimpleNamespace(days=[date(2026, 10, 1), date(2026, 10, 2)], y=np.zeros(2)))
    monkeypatch.setattr(matched_pair, "_selector", lambda ds, out, stop: (SimpleNamespace(blind={"holdout_days": ["2026-10-02", "2026-10-02"], "models": {}}, stack={}, metrics={}), [date(2026, 10, 2)]))
    monkeypatch.setattr(matched_pair, "_fly", lambda ds_, out_, sub_, *a, **k: ((out_ / sub_).mkdir(parents=True, exist_ok=True), (SimpleNamespace(), {"gates_ok": True}, None))[1])
    monkeypatch.setattr(fly_selector, "oos_report", lambda *a, **k: {"days": ["2026-10-02", "2026-10-02"], "rows": 2, "chains": {"all": {"selector": {"all": {"n": 0}}, "fly": {"all": {"n": 0}}}}})
    monkeypatch.setattr(matched_pair, "report_text", lambda r: "rep")
    monkeypatch.setattr(fly_replay, "run", lambda **k: (_ for _ in ()).throw(RuntimeError("replay crash")))
    with pytest.raises(RuntimeError, match="replay crash"):
        matched_pair.main(tmp_path / "mp", "2026-10-02", epochs=1, replay=True, blind_fly=True)
    assert fly_replay.TRADES_DIR == orig_dir
