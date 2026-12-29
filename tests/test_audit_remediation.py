"""Regression tests guarding every ML, connectome, calibration, replay, multi-chain, and Kalshi pitfall fixed in the
selector & fly remediation audit. Keep every test here fast, deterministic, and strictly non-tautological."""
from __future__ import annotations

import math
import warnings
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from fly_trader import config, markets
from fly_trader.agent import fly_session
from fly_trader.brain import plastic
from fly_trader.kalshi import decisions as KD, fly as KF, fly_replay as KR, selector as KS_SEL, strategies as KS
from fly_trader.kalshi.features import K_COLS
from fly_trader.market import exit_cost
from fly_trader.train import decisions, fly_calibrate, fly_replay, fly_selector, mature, selector, strategies as S
from fly_trader.train.decisions import DecisionSet, X_COLS, taken_idx
from tests.test_fly_distill import _graph as _mem_graph
from tests.test_kalshi_fly import _ds as _kalshi_ds, _graph as _kalshi_graph, _teacher as _kalshi_teacher


# ---------------------------------------------------------------- 1. Autonomous fly & connectome propagation
def test_autonomous_fly_defaults_and_hop_depths():
    # Default config must run an autonomous fly (unless explicitly overridden by env), with sufficient hop depth
    # for both olfactory/multimodal (FAFB >= 6) and photoreceptor/visual (FAFB VISUAL_SUB >= 7) pathways.
    assert fly_selector.K_STEPS >= 6
    assert KF.KALSHI_K_STEPS >= 7
    assert KF.net_kwargs(_kalshi_graph())["k_steps"] == KF.KALSHI_K_STEPS


def test_flynet_honors_s_km_with_degree_normalization():
    g = _mem_graph(seed=1)
    # Give MBON 0 high KC degree (all 20 KCs) and MBON 1 low KC degree (2 KCs), all with equal raw weight 4.0
    W = torch.zeros(20, 6)
    W[:, 0] = 4.0
    W[:2, 1] = 4.0
    W[2:6, 2] = 4.0
    g.W_KM0 = W
    g.M_KM = W > 0
    g.s_km = 0.06
    net = fly_selector.FlyNet(g, obs_dim=4, device="cpu")
    W_init = net.w_km().detach()
    assert W_init[0, 0].item() == pytest.approx(4.0 * 0.06 / math.sqrt(20.0), rel=1e-4)
    assert W_init[0, 1].item() == pytest.approx(4.0 * 0.06 / math.sqrt(2.0), rel=1e-4)
    # Higher-degree MBON has smaller per-synapse weight than lower-degree MBON so it stays unsaturated
    assert W_init[0, 0].item() < W_init[0, 1].item()


def test_plasticity_D_propagates_end_to_end_through_descending():
    g = _mem_graph(seed=2)
    net = fly_selector.FlyNet(g, obs_dim=4, device="cpu", n_strategies=2)
    net.eval()
    x = torch.randn(16, 4)
    y0, u0, k0 = net.forward_parts_all(x)
    D = torch.zeros(net.n_kc, net.n_mbon)
    D[net.mask] = 0.25
    y1, u1, k1 = net.forward_parts_all(x, D=D)
    # Plasticity D must change MBON pre-activation AND propagate through MBON -> DESCENDING to change y_dn
    assert not torch.allclose(u0, u1, atol=1e-5)
    assert not torch.allclose(y0, y1, atol=1e-6)
    # readout with D=None must NOT double-count D once u1 already includes D
    out_from_prop = net.readout(y1[:, 0], u1, k1, D=None, s=0)
    out_from_fwd = net.forward_all(x, D=D)[:, 0]
    assert torch.allclose(out_from_prop, out_from_fwd, atol=1e-5)


def test_diagnose_checks_every_strategy_with_masked_mbon_and_no_rank_warning():
    g = _mem_graph(seed=3)
    net = fly_selector.FlyNet(g, obs_dim=4, device="cpu", n_strategies=2)
    net.eval()
    # Zero out strategy 1's exclusive read MBON weights so strategy 1's MBON share collapses while strategy 0 stays active
    with torch.no_grad():
        s1_cols = net.read[1].bool() & ~net.read[0].bool()
        if s1_cols.any():
            net.rho[s1_cols] = -20.0
            net.c_free[s1_cols] = 0.0
    from fly_trader.train.scaling import RobustScaler
    X = np.random.default_rng(0).normal(0, 1, (128, 4)).astype(np.float32)
    sc = RobustScaler.fit(X, seed=0)
    fly = fly_selector.FlyModel(net, sc, [f"f{i}" for i in range(4)], 120,
                                rules={"s0": {"thr": {}, "high": None, "hold_min": 120},
                                       "s1": {"thr": {}, "high": None, "hold_min": 240}})
    # Constant teacher targets must NOT raise numpy RankWarning
    T_const = np.ones((128, 2), dtype=np.float32) * 0.05
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        diag = fly_selector.diagnose(fly, X, T_const)
    assert not any("RankWarning" in str(x.category) or "Polyfit" in str(x.message) for x in w)
    assert "per_strategy" in diag and set(diag["per_strategy"]) == {"s0", "s1"}
    assert diag["mbon_share"] == pytest.approx(min(v["mbon_share"] for v in diag["per_strategy"].values()))
    if (net.read[1].bool() & ~net.read[0].bool()).any():
        assert diag["per_strategy"]["s1"]["mbon_share"] <= diag["per_strategy"]["s0"]["mbon_share"]


def test_stack_teacher_targets_only_nudges_filter_blocked_rows_above_line():
    class _Stub:
        def transform(self, X):
            return X

        def predict(self, X):
            return X[:, 0]

    m = {"strategies": {"ev": {"gbm": _Stub(), "scaler": _Stub(), "cols": ["imb_5m"], "line": 0.10, "hold_min": 120,
                               "thr": {}, "high": None, "meta": None, "hours": [], "regimes": [], "sizing": [], "clean": None}},
         "veto": {"model": SimpleNamespace(predict_proba=lambda X: np.column_stack([X[:, 0], 1 - X[:, 0]]), classes_=np.array([0, 1])),
                  "scaler": _Stub(), "cols": ["ret_1m"], "cut": 0.5, "dump": -0.1, "k": 0},
         "combine": "score"}
    X = np.zeros((3, len(X_COLS)), np.float32)
    X[:, X_COLS.index("imb_5m")] = [0.20, 0.20, 0.05]       # row 0 allowed above line; row 1 vetoed above line; row 2 naturally below line
    X[:, X_COLS.index("ret_1m")] = [0.10, 0.90, 0.10]       # row 1 triggers dump veto (0.9 >= 0.5)
    teacher = fly_selector.StackTeacher(m, _Stub(), X_COLS)
    T, A = teacher.targets(X, np.zeros(3))
    assert A[:, 0].tolist() == [True, False, False]
    assert T[0, 0] == pytest.approx(0.20)                   # allowed: exact score
    assert T[1, 0] < 0.10                                   # filter-blocked above line: nudged strictly below line
    assert T[2, 0] == pytest.approx(0.05)                   # naturally below line: untouched continuous score


def test_train_fly_uses_chronological_purged_validation_and_persists_plastic_init(monkeypatch, tmp_path):
    from tests.test_fly_distill import _market_ds
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "VAL_MIN_ROWS", 10)
    ds = _market_ds(days=8, per_day=300)
    seen_val = []
    real_val = fly_selector._val_mse

    def spy_val(net, sc, ds_, idx, T, W, val, dev, batch):
        seen_val.append(ds_.ts[idx[val]].copy())
        return real_val(net, sc, ds_, idx, T, W, val, dev, batch)

    monkeypatch.setattr(fly_selector, "_val_mse", spy_val)
    train = ds.day < ds.days[-1]
    teacher = selector.fit(ds, train, seed=0)
    fly, info = fly_selector.train_fly(ds, train, teacher, epochs=2, seed=0, graph=_mem_graph(), device="cpu")
    assert fly is not None and seen_val
    # Validation rows must be a chronological tail (strictly later than median training ts)
    assert seen_val[0].min() > np.median(ds.ts[train])
    # Deterministic plastic_init must be populated and survive save/load roundtrip
    assert fly.plastic_init is not None and "nu" in fly.plastic_init and "fill" in fly.plastic_init
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    p, _sid = fly_selector.save(fly, {"gates_ok": True})
    loaded = fly_selector.load(p, graph=_mem_graph(), device="cpu")
    assert loaded.plastic_init == fly.plastic_init


# ---------------------------------------------------------------- 2. Calibration, replay & live fly hygiene
def test_match_line_respects_base_invariant_and_non_monotonic_lockups():
    # Case 1: tied top scores exceed target -> must return strictly above top score (taking 0 trades <= target)
    ts = np.arange(10, dtype=np.float64) * 1000.0
    mint = np.array([f"M{i}" for i in range(10)], dtype=object)
    scores = np.array([0.5] * 6 + [0.1] * 4)
    rows = np.arange(10)
    line = fly_calibrate.match_line(ts, mint, 60.0, scores, rows, target=3)
    assert line > 0.5 and len(taken_idx(ts, mint, 60.0, rows[scores >= line])) <= 3
    # Case 2: target == 0 -> returns > max score
    assert fly_calibrate.match_line(ts, mint, 60.0, scores, rows, target=0) > 0.5


def test_replay_gate_enforces_plastic_beats_frozen_and_allows_all_frozen():
    good = {"n": 150, "mean": 0.04}
    rnd = {"n": 150, "mean": -0.02}
    better_frozen = {"n": 150, "mean": 0.05}
    worse_frozen = {"n": 150, "mean": 0.02}
    # Plastic that trails frozen MUST FAIL gate()
    ok, why = fly_replay.gate(good, rnd, 0.01, frozen=better_frozen, is_plastic=True)
    assert not ok and "frozen" in why
    # Plastic that beats frozen PASSES gate()
    ok, _ = fly_replay.gate(good, rnd, 0.01, frozen=worse_frozen, is_plastic=True)
    assert ok
    # All-frozen autonomous fly (is_plastic=False) PASSES when beating random with p <= EDGE_P
    ok, _ = fly_replay.gate(good, rnd, 0.01, frozen=good, is_plastic=False)
    assert ok


def test_rh_flybook_has_isolated_plastic_bank():
    g = _mem_graph(seed=4)
    net = fly_selector.FlyNet(g, obs_dim=4, device="cpu", n_strategies=1)
    b_sol = plastic.PlasticBank(net, [(1e-3, 3.0)], fly_selector.SCALE, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
    b_rh = plastic.PlasticBank(net, [(1e-3, 3.0)], fly_selector.SCALE, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
    b_rh.D.fill_(0.123)
    assert float(b_sol.D.abs().max()) == 0.0 and float(b_rh.D.abs().max()) == pytest.approx(0.123)


# ---------------------------------------------------------------- 3. Selector, multi-chain & cost parity
def test_score_trades_clips_extreme_outliers():
    d0 = date(2026, 9, 1)
    n = 10
    ds = DecisionSet(X=np.zeros((n, 1), np.float32), y=np.zeros(n, np.int8), fwd=np.zeros(n, np.float32),
                     fwd_pess=np.array([2266.78] + [-0.1] * 9, dtype=np.float32),
                     day=np.array([d0 + timedelta(days=i) for i in range(n)], dtype=object),
                     ts=np.arange(n, dtype=np.float64) * 1000.0, mint=np.array([f"M{i}" for i in range(n)], dtype=object),
                     cols=["a"], horizon_s=60.0)
    sc = S.score_trades(ds, np.arange(n), ds.fwd_pess, d0)
    # Clipped at RANDOM_REMOVAL_CAP (2.0), NOT raw +2266.78!
    assert sc.total == pytest.approx(S.RANDOM_REMOVAL_CAP - 0.9, rel=1e-5)


def test_fit_keep_applies_max_hold_purge_on_memecoins():
    d0 = date(2026, 9, 1); d1 = date(2026, 9, 2)
    t_cut = datetime(2026, 9, 2, 0, 0, tzinfo=timezone.utc).timestamp()
    ts = np.array([t_cut - 6 * 3600, t_cut - 2 * 3600, t_cut - 600, t_cut + 600], dtype=np.float64)
    days = np.array([d0, d0, d0, d1], dtype=object)
    ds = DecisionSet(X=np.zeros((4, 1), np.float32), y=np.zeros(4, np.int8), fwd=np.zeros(4, np.float32), fwd_pess=np.zeros(4, np.float32),
                     day=days, ts=ts, mint=np.array(list("abcd"), dtype=object), cols=["a"], horizon_s=7200.0)
    keep = S.fit_keep(ds, exclude_days=[d1])
    # Max memecoin hold is 240 min (4 h) + 60 s: row 0 (6 h before) kept; rows 1, 2 (2 h & 10 min before) purged; row 3 excluded
    assert keep.tolist() == [True, False, False, False]


def test_versus_deployed_uses_incumbent_blind_models_when_full_fit_overlaps_holdout(monkeypatch):
    d = [date(2026, 11, 1), date(2026, 11, 2)]
    ds = DecisionSet(X=np.zeros((2, 1), np.float32), y=np.zeros(2, np.int8), fwd=np.zeros(2, np.float32), fwd_pess=np.zeros(2, np.float32),
                     day=np.array(d, dtype=object), ts=np.array([1.0, 2.0]), mint=np.array(["a", "b"], dtype=object),
                     cols=["a"], horizon_s=14400.0, chain=np.array(["sol", "sol"], dtype=object))
    from fly_trader.agent import selector_session as ss
    monkeypatch.setattr(ss, "deployed", lambda conn, chain: {"id": 99, "path": "p"})
    inc = SimpleNamespace(
        trained_through="2026-11-02",       # full-fit overlapped holdout!
        stack={"strategies": {"ev": {"cols": ["a"], "tag": "in_sample"}}},
        blind={"fit_through": "2026-10-31", "models": {"strategies": {"ev": {"cols": ["a"], "tag": "blind"}}}},
    )
    monkeypatch.setattr(selector, "load_snapshot", lambda sid: inc)
    used_tags = []
    monkeypatch.setattr(S, "score_holdout", lambda sub, st, days: used_tags.append(st["strategies"]["ev"]["tag"]) or {"n": 10, "total": 1.0, "mean": 0.1, "days": ["2026-11-01", "2026-11-02"]})
    by = {"sol": {"n": 10, "total": 1.5, "days": ["2026-11-01", "2026-11-02"]}}
    selector.versus_deployed(ds, by, d)
    assert used_tags == ["blind"]
    assert by["sol"]["vs"]["wins"] is True and by["sol"]["vs"]["incumbent_in_sample"] is False


def test_rh_multihop_cost_at_size_matches_exit_cost_fraction(monkeypatch):
    k = 0.05
    monkeypatch.setattr(config, "RH_ETH_PER_SOL", k)
    monkeypatch.setattr(config, "RH_LABEL_SIZE_ETH", 0.5 * k)
    # Extreme RH rq0 / logvol values must never overflow float32 to inf or NaN under normalize_chain_units
    cols = ["rq0", "logvol_15m", "chain_rh"]
    X_big = np.array([[1e38, 100.0, 1.0], [10.0, 2.0, 0.0]], dtype=np.float32)
    X_norm = decisions.normalize_chain_units(X_big, cols)
    assert np.isfinite(X_norm).all() and np.array_equal(X_norm[1], X_big[1])
    resq = 40.0 * k
    hf = 0.03
    ec_0p1 = exit_cost.exit_cost_fraction(0.1 * k, resq, None, exit_cost.PONS_LABEL, hf)
    got_single = exit_cost.cost_at_size(ec_0p1, resq, market=markets.RH, multihop=False)
    got_multi = exit_cost.cost_at_size(ec_0p1, resq, market=markets.RH, multihop=True)
    sz = min(0.5 * k, config.MAX_POOL_SHARE * resq)
    want_single = exit_cost.exit_cost_fraction(sz, resq, None, exit_cost.PONS_LABEL, hf)
    want_multi = exit_cost.exit_cost_fraction(sz, resq, None, exit_cost.PONS_MULTIHOP_LABEL, hf)
    assert got_single == pytest.approx(want_single, rel=1e-9)
    assert got_multi == pytest.approx(want_multi, rel=1e-9)
    assert got_multi > got_single
    # Huge RH linear/log values must never overflow float32 into +inf inside normalize_chain_units or RobustScaler
    cols = ["rq0", "logvol_15m", "chain_rh"]
    X_huge = np.array([[1e38, 100.0, 1.0]], dtype=np.float32)
    X_safe = decisions.normalize_chain_units(X_huge, cols, eth_per_sol=0.04)
    assert np.isfinite(X_safe).all()
    from fly_trader.train.scaling import RobustScaler
    sc = RobustScaler(center=np.zeros(3, np.float32), scale=np.full(3, 1e-6, np.float32))
    assert np.isfinite(sc.transform(X_huge)).all()


def test_mature_build_day_uses_causal_per_minute_fee_rate(tmp_path):
    d = date(2026, 9, 2)
    t0 = datetime(2026, 9, 2, 0, 0, tzinfo=timezone.utc)
    # Minute 0 has 1% fee, minute 1 has NaN (carries 1% forward), minute 2 changes to 5% fee
    recs = []
    for i, fee in enumerate([0.01, float("nan"), 0.05]):
        recs.append({"mint": "0xmint", "ts": t0 + timedelta(minutes=i), "open": 1e-6, "high": 1e-6, "low": 1e-6, "close": 1e-6,
                     "buy_sol": 0.1, "sell_sol": 0.0, "n_buys": 1.0, "n_sells": 0.0, "n_traders": 1.0, "resq_sol": 5.0, "fee_rate": fee,
                     "n_buyers": 1.0, "wash_sol": 0.0, "wash_buy_sol": 0.0, "top_sell_sol": 0.0, "insider_sell_sol": 0.0, "skill_buy": None})
    src, out = tmp_path / "mature", tmp_path / "feat"
    src.mkdir()
    schema = pa.schema([("mint", pa.string()), ("ts", pa.timestamp("us", tz="UTC"))]
                       + [(c, pa.float64()) for c in ["open", "high", "low", "close", "buy_sol", "sell_sol", "n_buys", "n_sells", "n_traders", "resq_sol",
                                                      "fee_rate", "n_buyers", "wash_sol", "wash_buy_sol", "top_sell_sol", "insider_sell_sol"]]
                       + [("skill_buy", pa.list_(pa.float64()))])
    pq.write_table(pa.Table.from_pylist(recs, schema=schema), src / f"{d.isoformat()}.parquet")
    n = mature.build_day(d, lookback_days=0, grads={}, supplies={"0xmint": 1e9}, src_dir=src, out_dir=out,
                         program_label=exit_cost.PONS_LABEL, meta_extra={"0xmint": {"ec_size": 0.005, "pool_fee": 0.02}})
    assert n == 3
    df = pq.read_table(out / d.isoformat() / "part.parquet").to_pandas().sort_values("ts")
    ec = df["exit_cost_0p1"].to_numpy()
    # Minute 0 & 1 reflect 1% fee (NOT the future 5% fee on minute 2!); minute 2 jumps by +4%
    assert ec[1] == pytest.approx(ec[0], abs=1e-6)
    assert ec[2] - ec[0] == pytest.approx(0.04, abs=1e-4)


# ---------------------------------------------------------------- 4. Kalshi integrity
def test_kalshi_mint_prevents_simultaneous_yes_and_no_and_maker_ttl_lockup():
    # Verify Kalshi maker hold_s uses resting TTL on unfilled rows and full settlement hold on filled rows
    ds = _kalshi_ds(days=4, per_day=50, settle_h=24.0)
    hs = KS.hold_s(ds, "maker")
    filled = np.isfinite(ds.fwd_h["maker"])
    ttl = float(config.KALSHI_MAKER_TTL_H) * 3600.0
    assert np.allclose(hs[filled], ds.hold_s[filled])
    assert np.allclose(hs[~filled], np.minimum(ds.hold_s[~filled], ttl))
    # Ticker-level mint prevents taking YES and NO simultaneously on the same market
    ts = np.array([1000.0, 1000.0, 1060.0])
    mint = np.array([42, 42, 42], dtype=np.int64)
    assert taken_idx(ts, mint, 3600.0, np.array([0, 1, 2])).tolist() == [0]


def test_kalshi_deployed_teacher_enforces_blind_purge(monkeypatch):
    ds = _kalshi_ds(days=12, per_day=50)
    train = ds.day < ds.days[5]
    calib_start = ds.days[5]
    # Case 1: deployed selector has no blind fit and was trained through calibration -> MUST BE REFUSED
    leaking = KS_SEL.KalshiSelectorModel(stack={"strategies": {"ev": {"cols": ["side_ask"], "line": 0.01, "hold_min": "taker", "thr": {}, "high": None}}},
                                         cols=list(K_COLS), trained_through=str(ds.days[-1]))
    monkeypatch.setattr(KS_SEL, "latest_current", lambda conn, segment=None: {"id": 10})
    monkeypatch.setattr(KS_SEL, "load_snapshot", lambda sid: leaking)
    t, note, sid = KF.deployed_teacher(ds, train, calib_start=calib_start)
    assert t is None and sid is None and "saw the calibration week" in note
    # Case 2: deployed selector carries blind fit ending strictly before calib_start - PURGE_DAYS -> ACCEPTED using blind models!
    blind_end = str(calib_start - timedelta(days=KF.PURGE_DAYS + 2))
    leaking.blind = {"fit_through": blind_end,
                     "models": {"strategies": {"ev": {"cols": ["side_ask"], "line": 0.02, "hold_min": "taker", "thr": {}, "high": None}}}}
    t2, note2, sid2 = KF.deployed_teacher(ds, train, calib_start=calib_start)
    assert t2 is not None and sid2 == 10 and "blind to calibration" in note2 and t2.lines["ev"] == 0.02


def test_kalshi_replay_maker_plasticity_learns_only_from_filled_rows(monkeypatch):
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(KF.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(KR.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "EPOCHS", 1)
    ds = _kalshi_ds(days=16, per_day=300)
    train = ds.day < ds.days[10] - timedelta(days=KF.CALIB_DAYS + KF.PURGE_DAYS)
    fly, boot = KF.bootstrap(ds, ds.days[10], g=_kalshi_graph(), device="cpu", teacher=_kalshi_teacher(ds, train), teacher_note="test")
    maker_idx = fly.strategies.index("ev")
    seen_maker_rows = []
    real_update = plastic.PlasticBank.update

    def spy_update(self, tags, r, t, **kw):
        for row, st_ in tags.keys:
            if int(st_) == maker_idx:
                seen_maker_rows.append(int(row))
        return real_update(self, tags, r, t, **kw)

    monkeypatch.setattr(plastic.PlasticBank, "update", spy_update)
    KR.run(ds=ds, fly=fly, boot=boot, start_day=10, configs=[(0.0, math.inf), (1e-3, 3.0)], save_verdict=False)
    assert seen_maker_rows and np.isfinite(ds.fwd_h["maker"][seen_maker_rows]).all()


def test_kalshi_gate_enforces_plastic_beats_frozen_and_sign_test():
    good = {"n": 150, "mean": 0.04, "weeks_pos": 5}
    rnd = {"n": 150, "mean": -0.01}
    assert not KR._kalshi_gate(good, rnd, 0.01, weeks=5, sign_ok=False, frozen=good, is_plastic=False)[0]
    assert not KR._kalshi_gate(good, rnd, 0.01, weeks=5, sign_ok=True, frozen={"n": 150, "mean": 0.05}, is_plastic=True)[0]
    assert KR._kalshi_gate(good, rnd, 0.01, weeks=5, sign_ok=True, frozen={"n": 150, "mean": 0.02}, is_plastic=True)[0]
    assert KR._kalshi_gate(good, rnd, 0.01, weeks=5, sign_ok=True, frozen=good, is_plastic=False)[0]


def test_train_fly_recalibrates_bn_before_val_mse_without_val_leakage(monkeypatch):
    """Before calling _val_mse, train_fly must refresh BatchNorm running stats on a strictly training-only slice
    (disjoint from val) and restore bn.momentum afterward so stale EMA stats cannot trigger false early stops."""
    from tests.test_fly_distill import _market_ds
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "VAL_MIN_ROWS", 10)
    monkeypatch.setattr(fly_selector, "MIN_EPOCHS", 99)

    ds = _market_ds(days=6, per_day=200)
    train = ds.day < ds.days[-1]
    teacher = selector.fit(ds, train, seed=0)

    recal_calls = []
    real_recal = fly_selector.recalibrate
    real_val = fly_selector._val_mse
    val_seen_sets = []

    def spy_recal(net, X, scaler, batch=fly_selector.BATCH):
        recal_calls.append(len(X))
        return real_recal(net, X, scaler, batch)

    def spy_val(net, scaler, ds_, idx, T, W, val, dev, batch):
        # Immediately before _val_mse, recalibrate must have run (exact cumulative average: momentum is None)
        assert net.eff_norm.momentum is None and net.mb_norm.momentum is None
        val_seen_sets.append(set(int(idx[v]) for v in val))
        return real_val(net, scaler, ds_, idx, T, W, val, dev, batch)

    monkeypatch.setattr(fly_selector, "recalibrate", spy_recal)
    monkeypatch.setattr(fly_selector, "_val_mse", spy_val)

    fly, info = fly_selector.train_fly(ds, train, teacher, epochs=2, batch=64, graph=_mem_graph(), device="cpu")
    assert fly is not None and info["epochs_run"] == 2
    # 2 per-epoch validation recalibrations + 1 final full recalibration = 3 calls
    assert len(recal_calls) == 3 and len(val_seen_sets) == 2
    assert all(r <= int(train.sum()) - len(val_seen_sets[0]) for r in recal_calls[:2])
    assert fly.net.eff_norm.momentum is None and fly.net.mb_norm.momentum is None


def test_fly_replay_isolates_plastic_banks_and_falls_back_to_frozen_per_chain(monkeypatch):
    """Per-chain replay must isolate PlasticBank updates per chain and allow each chain independently to fall back
    from a failing plastic config to a passing frozen bootstrap (alpha=0) while live FlyBook reads per-chain cfg."""
    from datetime import date, datetime, timedelta, timezone
    from fly_trader.agent.fly_session import FlyBook

    # Build a synthetic two-chain (sol + rh) 16-day DecisionSet with deterministic returns where:
    # - Selection half (days 0..7): plastic cfg 1 beats frozen cfg 0 on BOTH chains
    # - Evaluation half (days 8..15):
    #     * sol: frozen passes strongly (+8%/trade), plastic cfg 1 loses (-4%/trade) -> MUST fall back to frozen (alpha=0)
    #     * rh:  plastic cfg 1 beats frozen (+12% vs +4%, low edge_p) -> MUST keep plastic (alpha=1e-3)
    d0 = date(2026, 9, 1)
    n_days = 16; per_day = 20; chains = ("sol", "rh")
    rows_ts, rows_day, rows_mint, rows_ch, rows_ret = [], [], [], [], []
    sc0, sc1 = [], []
    rng = np.random.default_rng(7)
    for d in range(n_days):
        dt = d0 + timedelta(days=d)
        t_base = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc).timestamp()
        is_sel = d < 8
        for ch in chains:
            for k in range(per_day):
                rows_ts.append(t_base + k * 3600.0)
                rows_day.append(dt)
                rows_mint.append(f"{ch}_m_{d}_{k}")
                rows_ch.append(ch)
                if is_sel:
                    # First 10 rows per day: good (+0.12) taken by BOTH; next 10 rows: bad (-0.06) taken ONLY by frozen
                    if k < 10:
                        rows_ret.append(0.12); sc0.append(0.20); sc1.append(0.20)
                    else:
                        rows_ret.append(-0.06); sc0.append(0.15); sc1.append(0.01)
                else:
                    if ch == "sol":
                        # Eval SOL: first 10 rows are bad (-0.05) taken by plastic only? No: frozen takes k>=5 (+0.10), plastic takes k<10 (-0.04)
                        if k < 10:
                            rows_ret.append(-0.04); sc0.append(0.01); sc1.append(0.20)
                        else:
                            rows_ret.append(0.10 + rng.normal(0, 0.01)); sc0.append(0.20); sc1.append(0.01)
                    else:
                        # Eval RH: k<10 is +0.14 (taken by plastic & frozen); k>=10 is -0.05 (taken by frozen only -> plastic beats frozen!)
                        if k < 10:
                            rows_ret.append(0.14 + rng.normal(0, 0.01)); sc0.append(0.20); sc1.append(0.20)
                        else:
                            rows_ret.append(-0.05 + rng.normal(0, 0.01)); sc0.append(0.15); sc1.append(0.01)

    N = len(rows_ts)
    ret = np.array(rows_ret, dtype=np.float32)
    ds = DecisionSet(X=np.zeros((N, 2), np.float32), y=(ret > 0).astype(np.int8), fwd=ret, fwd_pess=ret,
                     day=np.array(rows_day, dtype=object), ts=np.array(rows_ts, dtype=np.float64),
                     mint=np.array(rows_mint, dtype=object), cols=["f0", "f1"], horizon_s=1800.0,
                     chain=np.array(rows_ch, dtype=object), fwd_h={30: ret})
    order = np.arange(N)
    ts_o = ds.ts[order]
    scores = np.zeros((2, 1, N), dtype=np.float32)
    scores[0, 0] = np.array(sc0, dtype=np.float32)
    scores[1, 0] = np.array(sc1, dtype=np.float32)
    slots = fly_replay.Slots(1, ["sol", "rh"], np.array([0 if c == "sol" else 1 for c in rows_ch], dtype=int))
    fly_stub = SimpleNamespace(lines={"ev": 0.10}, line_for=lambda name, ch: 0.10)
    configs = [(0.0, math.inf), (1e-3, 3.0)]
    gov = {(ch, c, 0): {"shadow": 0, "ic": 0, "drift": 0, "any": 0, "checks": 0} for ch in ("sol", "rh") for c in range(2)}
    monkeypatch.setattr(fly_replay, "random_trades", lambda ds_, mask, n: np.full(max(1, n), -0.03, dtype=np.float64))

    out = fly_replay._verdict(ds, order, ts_o, 0, scores, {}, configs, {}, gov, {}, d0, False, 1.0, fly_stub, ["ev"], [30],
                              np.full((2, 2), 0.10), slots=slots)
    assert out["passed"] is True and out["fallback_to_frozen"] is True
    # SOL failed plastic (-4%) but passed frozen (+10%) -> fell back cleanly to alpha=0
    sol_v = out["chains"]["sol"]
    assert sol_v["passed"] is True and sol_v["fallback_to_frozen"] is True and sol_v["is_plastic"] is False
    assert sol_v["alpha"] == 0.0 and sol_v["half_life_days"] is None and "plastic_attempted" in sol_v
    assert sol_v["per_strategy"]["ev"]["alpha"] == 0.0
    # RH passed plastic (+14% > frozen +4.5%) -> kept plastic alpha=1e-3
    rh_v = out["chains"]["rh"]
    assert rh_v["passed"] is True and rh_v["fallback_to_frozen"] is False and rh_v["is_plastic"] is True
    assert rh_v["alpha"] == pytest.approx(1e-3) and rh_v["half_life_days"] == pytest.approx(3.0)
    # Live FlyBook._chain_cfg must resolve independent per-chain configs from the verdict
    assert FlyBook._chain_cfg(out, "sol", ["ev"]) == {"ev": (0.0, None)}
    assert FlyBook._chain_cfg(out, "rh", ["ev"]) == {"ev": (1e-3, 3.0)}


def test_kalshi_fly_replay_cli_handler_does_not_pass_only_chains(monkeypatch):
    """_cmd_kalshi_fly_replay must not crash looking up a non-existent args.chains attribute."""
    import fly_trader.__main__ as cli
    from fly_trader.kalshi import fly_replay as kfr

    called = {}
    monkeypatch.setattr(cli, "_use_device", lambda args: None)
    monkeypatch.setattr("fly_trader.logging_setup.setup", lambda *a, **k: None)
    monkeypatch.setattr(kfr, "main", lambda **kw: called.update(kw) or {"passed": False, "reason": "test"})
    args = cli.build_parser().parse_args(["kalshi-fly-replay", "--days", "14", "--start-day", "7"])
    cli._cmd_kalshi_fly_replay(args)
    assert called == {"days": 14, "start_day": 7}
    called.clear()
    args_def = cli.build_parser().parse_args(["kalshi-fly-replay"])
    cli._cmd_kalshi_fly_replay(args_def)
    assert called == {"days": None, "start_day": None}


def test_distil_rows_max_total_caps_and_preserves_top_tail():
    """distil_rows(max_total=...) must bound total rows even under quantile ties while leaving default None unchanged."""
    rng = np.random.default_rng(42)
    idx = np.arange(5000)
    # 40% of rows tied at 1.0 so naive top-5% quantile selects 2000 rows
    tgt = np.where(idx < 2000, 1.0, rng.random(5000) * 0.5)
    sel = fly_selector.distil_rows(idx, tgt, np.random.default_rng(1), top=0.05, max_total=300)
    assert len(sel) == 300 and (np.diff(sel) > 0).all()
    assert int((tgt[sel] == 1.0).sum()) == 100  # top tail capped at max_total // 3
    # Default max_total=None preserves original memecoin behaviour (all hi + sample of rest)
    sel_def = fly_selector.distil_rows(idx, tgt, np.random.default_rng(1), top=0.05, sample=500)
    assert len(sel_def) == 2500


def test_kalshi_fly_replay_trigger_only_skips_untriggered_and_matches_full(monkeypatch):
    """Trigger-only forward pass in kalshi/fly_replay must skip untriggered rows and yield identical verdicts."""
    from datetime import timedelta
    from fly_trader.kalshi import fly as KF, fly_replay as KR
    from tests.test_kalshi_fly import _ds, _graph, _teacher

    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(KF.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(KR.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "EPOCHS", 2)

    ds = _ds(days=14, per_day=300, seed=3)
    train = ds.day < ds.days[9] - timedelta(days=KF.CALIB_DAYS + KF.PURGE_DAYS)
    # Single sparse strategy ('favorite' with side_ask >= 80) so ~75% of rows are untriggered
    full_t = _teacher(ds, train)
    fav_only = {"strategies": {"favorite": {**full_t.models["strategies"]["favorite"], "thr": {"side_ask": 80.0}}}, "combine": "score"}
    teacher = KF.KalshiTeacher(fav_only, full_t.scaler, ds.cols)
    fly, boot = KF.bootstrap(ds, ds.days[9], g=_graph(), device="cpu", teacher=teacher, teacher_note="sparse fav")
    assert fly.plastic_init and fly.plastic_init.get("nu") is not None

    monkeypatch.setattr(KR.selector, "MIN_LINE_TRADES", 5)
    fly.lines["favorite"] = -1.0

    # Measure rows passed to fly.parts_all during replay (both frozen D=None and E2E plastic D!=None passes)
    seen_frozen = 0
    seen_plastic = 0
    real_parts = fly.parts_all

    def spy_parts(X, D=None):
        nonlocal seen_frozen, seen_plastic
        assert bool(fly.triggers(X, fly.cols).any(1).all())  # zero untriggered rows ever sent through FlyNet!
        if D is None:
            seen_frozen += len(X)
        else:
            seen_plastic += len(X)
        return real_parts(X, D=D)

    monkeypatch.setattr(fly, "parts_all", spy_parts)
    out_opt = KR.run(ds=ds, fly=fly, boot=boot, start_day=9, configs=[(0.0, math.inf), (1e-3, 3.0)], save_verdict=False)
    S_epoch = float(ds.ts[ds.day == ds.days[9]][0])
    hist_mask = ds.ts >= (S_epoch - KR.fly_calibrate.WINDOW_DAYS * KR.DAY_S)
    total_hist = int(hist_mask.sum())
    trig_hist = int(fly.triggers(ds.X[hist_mask], ds.cols).any(1).sum())
    assert trig_hist < total_hist // 2
    assert seen_frozen == trig_hist  # exact 1x frozen pass over triggered rows only
    assert seen_plastic <= 2 * trig_hist  # E2E D propagation + settled tag eval on triggered rows only

    # Compare against forcing full-batch evaluation (verifying bit-for-bit identical frozen & plastic replay)
    monkeypatch.setattr(fly, "parts_all", real_parts)
    full_Y, full_u0, full_k = real_parts(ds.X[hist_mask])
    trig_mask_h = fly.triggers(ds.X[hist_mask], ds.cols)[:, 0]
    trig_Y, trig_u0, trig_k = real_parts(ds.X[hist_mask][trig_mask_h])
    assert torch.allclose(full_Y[trig_mask_h], trig_Y, atol=1e-6)
    assert torch.allclose(full_u0[trig_mask_h], trig_u0, atol=1e-6)
    assert torch.allclose(full_k[trig_mask_h], trig_k, atol=1e-6)

    out_opt2 = KR.run(ds=ds, fly=fly, boot=boot, start_day=9, configs=[(0.0, math.inf), (1e-3, 3.0)], save_verdict=False)
    assert out_opt["passed"] == out_opt2["passed"]
    assert out_opt.get("reason") == out_opt2.get("reason")
    assert out_opt["frozen"] == out_opt2["frozen"]
    assert out_opt.get("evaluation") == out_opt2.get("evaluation")
    assert out_opt["learning"] == out_opt2["learning"]
    # Verify default start_day = max(DEFAULT_START, len(dl) - DEFAULT_REPLAY_DAYS)
    monkeypatch.setattr(KR, "DEFAULT_START", 4)
    monkeypatch.setattr(KR, "DEFAULT_REPLAY_DAYS", 5)
    out_def = KR.run(ds=ds, fly=fly, boot=boot, start_day=None, configs=[(0.0, math.inf)], save_verdict=False)
    assert out_def["S"] == str(ds.days[len(ds.days) - 5])


def test_decisionset_subset_preserves_kalshi_gate_cap_and_version():
    """DecisionSet.subset must preserve gate, train_max_rows, and data_version so Kalshi _stack_teacher never falls back to memecoin gates or uncapped HGB fits."""
    from tests.test_kalshi_fly import _ds
    ds = _ds(days=6, per_day=50, seed=1)
    ds.gate = "significance"
    ds.train_max_rows = 12345
    ds.data_version = "kalshi-features-5"
    sub = ds.subset(np.arange(len(ds.y)) < 100)
    assert getattr(sub, "gate", None) == "significance"
    assert getattr(sub, "train_max_rows", None) == 12345
    assert getattr(sub, "data_version", None) == "kalshi-features-5"


def test_fly_replay_run_updates_separate_plastic_banks_per_chain(monkeypatch):
    """In multi-chain replay, SOL and RH must each get their own PlasticBank instance (zero cross-chain updates)."""
    from tests.test_fly_distill import _graph, _market_ds
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(fly_replay.fly_calibrate, "RULE", "total")
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_replay.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_replay, "RH_REPLAY_TRAIN_DAYS", 2)

    ds = _market_ds(days=16, per_day=400)
    ds.chain = np.where((np.arange(len(ds.y)) % 2) == 0, "sol", "rh").astype(object)
    fly, boot = fly_selector.bootstrap(ds, ds.days[10], graph=_graph(), device="cpu")
    for ch in ("sol", "rh"):
        fly.set_line(fly.strategies[0], ch, -1.0, [])
    bank_chains: dict[int, set[str]] = {}
    real_upd = plastic.PlasticBank.update

    def spy_upd(self, tags, r, t):
        row_chains = {str(ds.chain[row]) for row, _ in tags.keys}
        assert len(row_chains) == 1
        bank_chains.setdefault(id(self), set()).update(row_chains)
        return real_upd(self, tags, r, t)

    monkeypatch.setattr(plastic.PlasticBank, "update", spy_upd)
    out = fly_replay.run(ds=ds, fly=fly, boot=boot, start_day=10, configs=[(0.0, math.inf), (1e-3, 3.0)], save_verdict=False)
    assert len(bank_chains) == 2 and all(len(cs) == 1 for cs in bank_chains.values())
    assert set().union(*bank_chains.values()) == {"sol", "rh"} and set(out["chains"]) == {"sol", "rh"}
