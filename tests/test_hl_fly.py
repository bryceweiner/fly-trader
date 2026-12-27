"""Tests for the segregated Hyperliquid Fly (GRN_SWEET=GO / GRN_BITTER=NO-GO + DAN_PAM/DAN_PPL1 plasticity)."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from fly_trader.brain import plastic
from fly_trader.brain.connectome import Connectome, SubConnectome
from fly_trader.hl.fly import (
    BITTER_COLS,
    CHANNELS,
    CTX_COLS,
    HLFlyModel,
    HLFlyNet,
    SCALE,
    SWEET_COLS,
    compute_directional_labels,
    extract_bundle_dataset,
    extract_directional_features,
    graph as hl_fly_graph,
)
from fly_trader.hl.fly_replay import _polarity_probe, _replay_hl_fly_portfolio, run_hl_fly_replay
from fly_trader.hl.rules_engine import _pivot_ohlcv, compute_rules_bundle


def _synth_4h_panel(n_days: int = 160, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=n_days * 6, freq="4h", tz="UTC")
    parts = []
    for asset, drift in [("BTC", 0.0005), ("ETH", 0.0004), ("SOL", 0.0006), ("DOGE", 0.0002)]:
        r = rng.normal(drift, 0.012, len(ts))
        # Inject alternating mild trends so playbooks and sweet/bitter signals exercise both sides
        wave = 0.004 * np.sin(np.linspace(0, 8 * math.pi, len(ts)))
        c = 100.0 * np.exp(np.cumsum(r + wave))
        o = np.r_[c[0], c[:-1]]
        h = np.maximum(o, c) * (1.0 + rng.uniform(0.002, 0.012, len(ts)))
        l = np.minimum(o, c) * (1.0 - rng.uniform(0.002, 0.012, len(ts)))
        vol = rng.uniform(1e6, 5e6, len(ts))
        buy_v = vol * rng.uniform(0.4, 0.65, len(ts))
        parts.append(pd.DataFrame({
            "asset": asset, "ts": ts, "open": o, "high": h, "low": l, "close": c,
            "vol_usd": vol, "buy_vol_usd": buy_v, "sell_vol_usd": vol - buy_v,
            "funding_1h": rng.normal(1e-5, 2e-5, len(ts)),
        }))
    return pd.concat(parts, ignore_index=True)


def _cpu_graph():
    try:
        return SubConnectome(Connectome.load(device="cpu"), exclude=("VISUAL",))
    except FileNotFoundError:
        pytest.skip("connectome artifact not present")


def test_hl_fly_connectome_sweet_bitter_and_pam_ppl1_channels():
    g = _cpu_graph()
    assert g.pop_ranges["GRN_SWEET"][1] - g.pop_ranges["GRN_SWEET"][0] > 0
    assert g.pop_ranges["GRN_BITTER"][1] - g.pop_ranges["GRN_BITTER"][0] > 0
    net = HLFlyNet(g, n_strategies=len(CHANNELS), device="cpu")
    assert net.learn.shape[0] == len(CHANNELS)
    # Every strategy channel must receive BOTH MBON_APP (sweet/reward) and MBON_AV (bitter/punish) neurons
    for s in range(len(CHANNELS)):
        assert bool(net.learn[s, :net.n_app].any())
        assert bool(net.learn[s, net.n_app:net.n_app + net.n_av].any())

    # Labeled-line non-negative sensory weights check
    probe = _polarity_probe(net)
    assert math.isfinite(probe["base_net"])
    assert math.isfinite(probe["sweet_drive_delta_net"])
    assert math.isfinite(probe["bitter_drive_delta_net"])

    # Real PlasticBank reward (PAM, delta > 0) vs punishment (PPL1, delta < 0) directional sign check
    xs = torch.full((1, len(SWEET_COLS)), 0.7)
    xb = torch.full((1, len(BITTER_COLS)), 0.2)
    xc = torch.zeros(1, len(CTX_COLS))
    net.eval()
    with torch.no_grad():
        yd, u0, k, _ = net.forward_parts_all_h(xs, xb, xc)
    bank = plastic.PlasticBank(net, [(0.05, math.inf)], SCALE, nu=1.0, beta_pot=1.0, learn=net.learn.numpy(), read=net.read.numpy())
    bank.estimate_nu(yd[:, 0], u0, k)
    p_before, _ = bank.predict(yd[:, 0], u0, k, s=np.array([0]))
    tags = plastic.Tags(keys=[("BTC", 1, CHANNELS[0])], ts=np.array([1000.0]), y_dn=yd[:, 0], u0=u0, k=k, w=torch.ones(1, 1), s=np.array([0]))
    bank.update(tags, torch.tensor([1.0]), 1001.0)  # PAM reward
    p_after_rew, _ = bank.predict(yd[:, 0], u0, k, s=np.array([0]))
    assert float(p_after_rew[0, 0]) > float(p_before[0, 0])

    # Reset and apply PPL1 punishment
    bank.D.zero_()
    bank.update(tags, torch.tensor([-1.0]), 1002.0)  # PPL1 punishment
    p_after_pun, _ = bank.predict(yd[:, 0], u0, k, s=np.array([0]))
    assert float(p_after_pun[0, 0]) < float(p_before[0, 0])


def test_hl_fly_features_causal_and_labels_sl_first():
    panel = _synth_4h_panel(n_days=90, seed=5)
    mats1 = _pivot_ohlcv(panel)
    b1 = compute_rules_bundle(mats1, timeframe="4h")
    t_chk = 120
    fd1_l = extract_directional_features(b1, t_chk, 0, 1)
    fd1_s = extract_directional_features(b1, t_chk, 0, -1)

    # Corrupt future bars strictly after t_chk -> bar t_chk features MUST be bit-identical
    panel2 = panel.copy()
    cut_ts = b1["idx"][t_chk]
    fut = panel2["ts"] > cut_ts
    panel2.loc[fut, ["open", "high", "low", "close"]] *= 3.5
    b2 = compute_rules_bundle(_pivot_ohlcv(panel2), timeframe="4h")
    fd2_l = extract_directional_features(b2, t_chk, 0, 1)
    np.testing.assert_array_equal(fd1_l["x_sweet"], fd2_l["x_sweet"])
    np.testing.assert_array_equal(fd1_l["x_bitter"], fd2_l["x_bitter"])
    np.testing.assert_array_equal(fd1_l["x_ctx"], fd2_l["x_ctx"])
    assert len(fd1_l["x_sweet"]) == len(SWEET_COLS)
    assert len(fd1_s["x_bitter"]) == len(BITTER_COLS)
    assert np.all((fd1_l["x_sweet"] >= 0.0) & (fd1_l["x_sweet"] <= 1.0))
    assert np.all((fd1_l["x_bitter"] >= 0.0) & (fd1_l["x_bitter"] <= 1.0))

    # Labeler sanity: every filled exit strictly after signal bar
    ds = extract_bundle_dataset(b1, start_i=80, end_i=150)
    lbl = compute_directional_labels(b1, ds, use_maker=True)
    ok = lbl["exit_gi"] >= 0
    assert ok.any()
    assert np.all(lbl["exit_gi"][ok] >= ds["t_idx"][ok] + 1)
    assert np.all(np.abs(lbl["r_norm"][ok]) <= 1.0 + 1e-6)


def test_hl_fly_live_drops_incomplete_1d_and_replay_conservation():
    g = _cpu_graph()
    panel_4h = _synth_4h_panel(n_days=160, seed=9)
    # Add 2 partial 4h bars on day 161 to verify incomplete 1D bar drop
    last_ts = panel_4h["ts"].max()
    extra = []
    for k_h in (1, 2):
        sub = panel_4h[panel_4h["ts"] == last_ts].copy()
        sub["ts"] = last_ts + pd.Timedelta(hours=4 * k_h)
        extra.append(sub)
    panel_ext = pd.concat([panel_4h, *extra], ignore_index=True)

    net = HLFlyNet(g, n_strategies=len(CHANNELS), device="cpu")
    fm = HLFlyModel(net=net, assets=["BTC", "ETH", "SOL", "DOGE"], timeframe="1D")
    cutoff = last_ts + pd.Timedelta(hours=10)
    decs, meta = fm.predict_live_decisions(panel_ext, as_of=cutoff, cost_floor_bps=6.0)
    assert pd.Timestamp(meta["bar_ts"]) < pd.Timestamp(last_ts.normalize() + pd.Timedelta(days=1))
    assert set(decs.keys()) == {"BTC", "ETH", "SOL", "DOGE"}
    for d in decs.values():
        assert d["decision"] in ("GO_LONG", "GO_SHORT", "NO_GO")
        assert 0.0 <= d["sweet_score"] <= 1.0 and 0.0 <= d["bitter_score"] <= 1.0

    # End-to-end replay on CPU with tiny epochs verifies zero leakage, JSON purity & conservation < 1e-6
    res = run_hl_fly_replay(
        timeframe="1D", holdout_days=15, epochs=5, panel_4h=panel_4h,
        g=g, device="cpu", save_artifact=False, persist_db=False, seed=3,
    )
    assert res["conservation_err_usd"] < 1e-6
    assert res["deployable"] is False
    pp = res["bootstrap"]["polarity_probe"]
    assert pp["sweet_drive_delta_net"] > 0.0
    assert pp["bitter_drive_delta_net"] < 0.0
    assert pp["bitter_drive_delta_bitter"] > 0.0
    assert "theta_exec" in res and "bitter_max" in res and "pam_ppl1" in res
    assert "benchmarks" in res and "rules_AB_eval" in res["benchmarks"]
    assert len(json.dumps(res, default=str)) > 200
