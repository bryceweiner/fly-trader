"""Bootstrap, plastic ``DAN_PAM``/``DAN_PPL1`` replay, execution-threshold calibration & blind holdout for the HL Fly.

Splits history strictly in chronological order with explicit exit-bar purging:
  - ``train``        first ~45% of DEV bars (only rows whose simulated trade closed before ``val_start``)
  - ``val``          next ~10% of DEV bars (early stopping only; rows closed before ``replay_start``)
  - ``sel``          next ~22.5% of DEV bars (plasticity ``(alpha, tau_1/2)`` + execution threshold ``(theta_exec, bitter_max)``)
  - ``eval``         final ~22.5% of DEV bars (out-of-sample plastic vs frozen check + statistical gates)
  - ``blind``        final ``holdout_days`` (180d on ``1D``/``4h``) — strictly unseen by training, threshold & plastic selection

Also benchmarks head-to-head on the exact same windows against deterministic ``rules_engine.py`` baselines:
  - ``B_squeeze_reclaim`` (model ``#23`` winner)
  - ``AB_combined`` (Playbooks ``squeeze_reclaim_trend`` + ``tms_apb_tdi``, dropping losing ``C`` & ``D``)
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

from .. import config
from ..brain import device as brain_device
from ..brain import plastic
from ..db.apilog import record_event
from ..db.connection import transaction
from .ensemble import compute_rolling_betas
from .fly import (
    CHANNELS,
    DEFAULT_BITTER_MAX,
    DEFAULT_SWEET_MIN,
    DEFAULT_THETA_EXEC,
    HL_FLY_FAMILY,
    HL_FLY_KIND,
    HL_FLY_VERSION,
    HLFlyModel,
    HLFlyNet,
    R_LABEL_SCALE,
    SCALE,
    compute_directional_labels,
    extract_bundle_dataset,
    extract_directional_features,
    graph as hl_fly_graph,
    save_bootstrap,
)
from .recorder import load_max_history_panel
from .risk import blended_covariance, portfolio_risk_metrics
from .rules_engine import (
    BE_FEE_BUFFER,
    TF_META,
    _pivot_ohlcv,
    compute_rules_bundle,
    hansen_spa,
    replay_rules_slice,
    resample_panel_ohlcv,
)
from .validation import (
    ReplayResult,
    cagr_calmar,
    compute_pbo,
    cpcv_pbo_from_returns,
    effective_trial_count,
    hansen_spa_pvalue,
    newey_west_tstat,
    psr_dsr,
    purged_cpcv_splits,
    record_trial,
    romano_wolf_stepdown,
    solve_cvar99_weight,
    stationary_bootstrap_ci,
)

log = logging.getLogger(__name__)

HL_FLY_REPLAY_KEY = "hl_fly_replay"
HL_FLY_DATA_VERSION = "hl-fly-v1"
HL_FLY_GATE_FINGERPRINT = "hl-fly-sweet-bitter-cpcv-spa-rw-2x"

PLASTIC_CONFIGS: list[tuple[float, float]] = [
    (0.0, math.inf),      # frozen bootstrap shadow (control)
    (0.005, 14.0),
    (0.01, 30.0),
    (0.02, 30.0),
    (0.01, math.inf),
    (0.03, 14.0),
]

THETA_GRID: tuple[float, ...] = (0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)
BITTER_MAX_GRID: tuple[float, ...] = (0.48, 0.55, 0.62, 0.70, 0.80)
SWEET_MIN_DEFAULT: float = 0.42


def _refresh_bn_stats(net: HLFlyNet, xs: np.ndarray, xb: np.ndarray, xc: np.ndarray, bs: int = 256) -> None:
    """Refresh BatchNorm running stats strictly on training rows before validation/eval."""
    net.train()
    dev = net.dev
    with torch.no_grad():
        for i in range(0, min(len(xs), 4096), bs):
            net.forward_parts_all_h(
                torch.as_tensor(xs[i:i + bs], device=dev),
                torch.as_tensor(xb[i:i + bs], device=dev),
                torch.as_tensor(xc[i:i + bs], device=dev),
            )
    net.eval()


def _polarity_probe(net: HLFlyNet) -> dict[str, float]:
    """Verify biological labeled-line polarity: exciting ``GRN_SWEET`` raises net, exciting ``GRN_BITTER`` lowers net."""
    net.eval()
    dev = net.dev
    with torch.no_grad():
        base_s = torch.zeros(1, net.n_sweet, device=dev)
        base_b = torch.zeros(1, net.n_bitter, device=dev)
        base_c = torch.zeros(1, net.n_ctx, device=dev)
        hi_s = torch.full_like(base_s, 0.8)
        hi_b = torch.full_like(base_b, 0.8)

        def _eval(ts, tb):
            _y, u, k, _ = net.forward_parts_all_h(ts, tb, base_c)
            ch = torch.zeros(1, dtype=torch.long, device=dev)
            d = net.decompose_scores(torch.zeros(1, device=dev), u, k, ch)
            return float(d["net_score"][0]), float(d["sweet_score"][0]), float(d["bitter_score"][0])

        n0, s0, b0 = _eval(base_s, base_b)
        ns, ss, bs = _eval(hi_s, base_b)
        nb, sb, bb = _eval(base_s, hi_b)
    return {
        "base_net": round(n0, 4),
        "sweet_drive_delta_sweet": round(ss - s0, 4),
        "sweet_drive_delta_net": round(ns - n0, 4),
        "bitter_drive_delta_bitter": round(bb - b0, 4),
        "bitter_drive_delta_net": round(nb - n0, 4),
    }


def _train_bootstrap(
    g,
    ds: dict,
    labels: dict,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    *,
    epochs: int = 16,
    batch_size: int = 256,
    seed: int = 7,
    device=None,
) -> tuple[HLFlyNet, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device) if device is not None else brain_device.resolve()
    net = HLFlyNet(g, n_strategies=len(CHANNELS), device=dev)

    tr_idx = np.flatnonzero(train_mask)
    va_idx = np.flatnonzero(val_mask)
    if len(tr_idx) < 40:
        raise RuntimeError(f"insufficient HL fly training rows ({len(tr_idx)})")

    xs_tr, xb_tr, xc_tr = ds["x_sweet"][tr_idx], ds["x_bitter"][tr_idx], ds["x_ctx"][tr_idx]
    ch_tr = ds["ch_idx"][tr_idx].astype(np.int64)
    tp_tr = ds["teacher_prior"][tr_idx].astype(np.float32)
    y_tr = labels["r_norm"][tr_idx].astype(np.float32)
    # Strongly emphasize A+B teacher candidates while keeping background rows for context/bitter rejection
    cand_tr = (ds["trig_b"][tr_idx] | ds["trig_a"][tr_idx])
    w_tr = np.where(cand_tr, 6.0, 0.5).astype(np.float32)
    w_tr = np.where(ds["veto"][tr_idx], w_tr * 1.25, w_tr).astype(np.float32)

    has_val = len(va_idx) >= 30
    if has_val:
        xs_va, xb_va, xc_va = ds["x_sweet"][va_idx], ds["x_bitter"][va_idx], ds["x_ctx"][va_idx]
        ch_va = ds["ch_idx"][va_idx].astype(np.int64)
        tp_va = ds["teacher_prior"][va_idx].astype(np.float32)
        y_va = labels["r_norm"][va_idx].astype(np.float32)
        va_w = np.where(ds["trig_b"][va_idx] | ds["trig_a"][va_idx], 6.0, 0.5).astype(np.float32)

    # Fixed 3-point biological perturbation probe enforcing GRN_SWEET -> +GO and GRN_BITTER -> -NO_GO!
    p_s = torch.zeros(3, net.n_sweet, device=dev)
    p_s[1].fill_(0.8)
    p_b = torch.zeros(3, net.n_bitter, device=dev)
    p_b[2].fill_(0.8)
    p_c = torch.zeros(3, net.n_ctx, device=dev)
    p_ch = torch.zeros(3, dtype=torch.long, device=dev)
    p_yd = torch.zeros(3, device=dev)

    # Innate Drosophila gustatory valence priming (genetic prior; zero market labels touched!):
    # ensures GRN_SWEET drives MBON_APP (+GO) and GRN_BITTER drives MBON_AV (-NO_GO) on all channels.
    p_opt = torch.optim.Adam([{"params": [net.theta_km], "lr": 0.05}, {"params": [net.rho], "lr": 0.04}])
    net.train()
    for _ in range(40):
        p_opt.zero_grad(set_to_none=True)
        _py, pu, pk, _ = net.forward_parts_all_h(p_s, p_b, p_c)
        loss_p = torch.tensor(0.0, device=dev)
        for c_p in range(net.n_strategies):
            psc = net.decompose_scores(p_yd, pu, pk, p_ch.fill_(c_p), use_running_stats=True)
            loss_p = loss_p + (
                Fn.relu(0.12 - (psc["net_score"][1] - psc["net_score"][0]))
                + Fn.relu(0.12 + (psc["net_score"][2] - psc["net_score"][0]))
                + Fn.relu(0.08 - (psc["sweet_score"][1] - psc["sweet_score"][0]))
                + Fn.relu(0.08 - (psc["bitter_score"][2] - psc["bitter_score"][0]))
            )
        (loss_p / max(net.n_strategies, 1)).backward()
        p_opt.step()

    opt = torch.optim.AdamW(net.param_groups(lr_km=5e-3, lr_head=2e-3, lr_grn=5e-3))

    best_val = float("inf")
    best_ep = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    patience = 4
    bad_eps = 0
    history = []

    for ep in range(1, max(1, int(epochs)) + 1):
        net.train()
        perm = rng.permutation(len(tr_idx))
        tot_loss = 0.0
        n_b = 0
        for i0 in range(0, len(perm), batch_size):
            bi = perm[i0:i0 + batch_size]
            if len(bi) < 8:
                continue
            ts = torch.as_tensor(xs_tr[bi], device=dev)
            tb = torch.as_tensor(xb_tr[bi], device=dev)
            tc = torch.as_tensor(xc_tr[bi], device=dev)
            tch = torch.as_tensor(ch_tr[bi], dtype=torch.long, device=dev)
            ty_prior = torch.as_tensor(tp_tr[bi] * net.scale, device=dev)
            ty = torch.as_tensor(y_tr[bi], device=dev)
            tw = torch.as_tensor(w_tr[bi], device=dev)
            opt.zero_grad(set_to_none=True)
            _y_dn, u, k, _ = net.forward_parts_all_h(ts, tb, tc)
            sc = net.decompose_scores(ty_prior, u, k, tch)
            pred = sc["net_score"]
            # Teacher-centered residual regression: MBON_APP (sweet) - MBON_AV (bitter) adjusts teacher_prior toward outcome
            mse = Fn.smooth_l1_loss(pred, ty, reduction="none", beta=0.25)
            loss_main = (mse * tw).sum() / tw.sum().clamp(min=1e-6)
            # Mild shrinkage keeps untrained MBON adjustments near zero around the proven A+B teacher prior
            sb_diff = sc["sweet_raw"] - sc["bitter_raw"]
            loss_shrink = (sb_diff.pow(2)).mean()
            # Explicit biological labeled-line polarity constraint (uses running stats so 3-row probe NEVER corrupts BatchNorm!)
            _py, pu, pk, _ = net.forward_parts_all_h(p_s, p_b, p_c)
            loss_pol = torch.tensor(0.0, device=dev)
            for c_p in range(net.n_strategies):
                psc = net.decompose_scores(p_yd, pu, pk, p_ch.fill_(c_p), use_running_stats=True)
                loss_pol = loss_pol + (
                    Fn.relu(0.08 - (psc["net_score"][1] - psc["net_score"][0]))
                    + Fn.relu(0.08 + (psc["net_score"][2] - psc["net_score"][0]))
                    + Fn.relu(0.06 - (psc["sweet_score"][1] - psc["sweet_score"][0]))
                    + Fn.relu(0.06 - (psc["bitter_score"][2] - psc["bitter_score"][0]))
                )
            loss_pol = loss_pol / max(net.n_strategies, 1)
            loss_sat = Fn.relu(torch.tanh(u).abs() - 0.85).pow(2).mean()
            loss = loss_main + 1.50 * loss_pol + 0.15 * loss_shrink + 0.15 * loss_sat
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.detach())
            n_b += 1

        _refresh_bn_stats(net, xs_tr, xb_tr, xc_tr, bs=batch_size)
        va_loss = float("nan")
        if has_val:
            net.eval()
            with torch.no_grad():
                vp_l = []
                for i0 in range(0, len(va_idx), batch_size):
                    ts = torch.as_tensor(xs_va[i0:i0 + batch_size], device=dev)
                    tb = torch.as_tensor(xb_va[i0:i0 + batch_size], device=dev)
                    tc = torch.as_tensor(xc_va[i0:i0 + batch_size], device=dev)
                    tch = torch.as_tensor(ch_va[i0:i0 + batch_size], dtype=torch.long, device=dev)
                    typ = torch.as_tensor(tp_va[i0:i0 + batch_size] * net.scale, device=dev)
                    _y_dn, u, k, _ = net.forward_parts_all_h(ts, tb, tc)
                    vp_l.append(net.decompose_scores(typ, u, k, tch)["net_score"].cpu())
                vp = torch.cat(vp_l)
                vy = torch.as_tensor(y_va)
                vw = torch.as_tensor(va_w)
                va_loss = float((Fn.smooth_l1_loss(vp, vy, reduction="none", beta=0.25) * vw).sum() / vw.sum().clamp(min=1e-6))
            if va_loss < best_val - 1e-4:
                best_val = va_loss
                best_ep = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                bad_eps = 0
            else:
                bad_eps += 1
        else:
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        history.append({"ep": ep, "train_loss": round(tot_loss / max(n_b, 1), 5), "val_loss": round(va_loss, 5) if math.isfinite(va_loss) else None})
        if has_val and ep >= 3 and bad_eps >= patience:
            break

    net.load_state_dict(best_sd)
    net.eval()

    # Diagnostics on validation (or trailing train if tiny unit test)
    d_idx = va_idx if has_val else tr_idx[-min(len(tr_idx), 512):]
    with torch.no_grad():
        net_l, sb_l, sat_l, kc_l, u_l, k_l = [], [], [], [], [], []
        for i0 in range(0, len(d_idx), batch_size):
            sl = d_idx[i0:i0 + batch_size]
            ts = torch.as_tensor(ds["x_sweet"][sl], device=dev)
            tb = torch.as_tensor(ds["x_bitter"][sl], device=dev)
            tc = torch.as_tensor(ds["x_ctx"][sl], device=dev)
            tch = torch.as_tensor(ds["ch_idx"][sl].astype(np.int64), dtype=torch.long, device=dev)
            typ = torch.as_tensor(ds["teacher_prior"][sl] * net.scale, dtype=torch.float32, device=dev)
            _y_dn, u, k, _ = net.forward_parts_all_h(ts, tb, tc)
            sc = net.decompose_scores(typ, u, k, tch)
            net_l.append(sc["net_score"].cpu())
            sb_l.append((sc["sweet_raw"] - sc["bitter_raw"]).cpu())
            sat_l.append((torch.tanh(u).abs() > 0.95).float().mean().cpu())
            kc_l.append((k > 0).float().mean().cpu())
            if i0 < 2048:
                u_l.append(u.cpu())
                k_l.append(k.cpu())
        vn = torch.cat(net_l).numpy()
        vsb = torch.cat(sb_l).numpy()
        vy_d = labels["r_norm"][d_idx]
        mbon_share = float(np.var(vsb) / max(np.var(vn), 1e-12))
        mbon_sat = float(torch.stack(sat_l).mean())
        kc_act = float(torch.stack(kc_l).mean())
        corr = float(np.corrcoef(vn, vy_d)[0, 1]) if (np.std(vn) > 1e-8 and np.std(vy_d) > 1e-8) else 0.0

    # Deterministic plastic nu calibration matching brain/plastic.py
    u_cal = torch.cat(u_l).to(dev)
    k_cal = torch.cat(k_l).to(dev)
    bank_tmp = plastic.PlasticBank(net, [(0.0, math.inf)], SCALE, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
    nu_val = bank_tmp.estimate_nu(torch.zeros(len(u_cal), device=dev), u_cal, k_cal)
    plastic_init = {"nu": float(nu_val), "beta_pot": 0.85}

    probe = _polarity_probe(net)
    return net, {
        "best_epoch": best_ep,
        "best_val_loss": round(best_val, 5) if math.isfinite(best_val) else None,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "mbon_share": round(mbon_share, 4),
        "mbon_saturated": round(mbon_sat, 4),
        "kc_active": round(kc_act, 4),
        "val_corr": round(corr, 4),
        "polarity_probe": probe,
        "history": history,
        "plastic_init": plastic_init,
    }


def _select_threshold_grid(
    net_sc: np.ndarray,
    sw_sc: np.ndarray,
    bt_sc: np.ndarray,
    veto: np.ndarray,
    r_net: np.ndarray,
    sl_frac: np.ndarray,
    ch_idx: np.ndarray,
    *,
    cost_floor_bps: float,
    sweet_min: float = SWEET_MIN_DEFAULT,
    min_trades: int = 25,
) -> tuple[dict[str, float], dict[str, float], dict]:
    """Select ``(theta_exec, bitter_max)`` strictly on selection-half rows (zero blind-holdout peeking!)."""
    theta_out: dict[str, float] = {}
    bmax_out: dict[str, float] = {}
    details: dict = {}
    for ci, cname in enumerate(CHANNELS):
        m_ch = (ch_idx == ci) & (~veto) & np.isfinite(r_net)
        best_obj = -1e18
        best_pair = (DEFAULT_THETA_EXEC, DEFAULT_BITTER_MAX)
        best_stat = {"n": 0, "mean_r": 0.0, "sharpe_trade": 0.0, "sum_r": 0.0}
        exp_bps = net_sc * R_LABEL_SCALE * sl_frac * 1e4
        for thr in THETA_GRID:
            for bmax in BITTER_MAX_GRID:
                sel = m_ch & (sw_sc >= sweet_min) & (bt_sc <= bmax) & (sw_sc > bt_sc) & (net_sc >= thr) & (exp_bps >= cost_floor_bps)
                n_s = int(sel.sum())
                if n_s < min_trades:
                    continue
                rr = r_net[sel] / np.maximum(sl_frac[sel], 0.004)
                mu = float(np.mean(rr))
                sd = float(np.std(rr, ddof=1)) if n_s > 1 else 1.0
                if mu <= 0:
                    continue
                sr_tr = mu / max(sd, 1e-6)
                obj = sr_tr * math.sqrt(min(n_s, 250))
                if obj > best_obj:
                    best_obj = obj
                    best_pair = (float(thr), float(bmax))
                    best_stat = {"n": n_s, "mean_r": round(mu, 4), "sharpe_trade": round(sr_tr, 4), "sum_r": round(float(np.sum(rr)), 2)}
        theta_out[cname] = best_pair[0]
        bmax_out[cname] = best_pair[1]
        details[cname] = {"theta_exec": best_pair[0], "bitter_max": best_pair[1], "sweet_min": sweet_min, **best_stat}
    return theta_out, bmax_out, details


def _replay_hl_fly_portfolio(
    b: dict,
    start_i: int,
    end_i: int,
    dec_by_bar: dict[int, dict[str, dict]],
    *,
    use_aoc: bool = True,
    use_maker: bool = True,
    capital_usd: float = 1000.0,
    kelly_frac: float = 0.50,
    max_asset_w: float = 0.25,
    max_gross_lev: float = 1.50,
    max_abs_beta: float = 0.35,
    cvar_99_limit: float = 0.05,
    maker_fee: float = 0.00015,
    taker_fee: float = 0.00045,
    half_spread_bps: float = 1.0,
    adv_sel_bps: float = 1.5,
    eta: float = 0.35,
    beta_imp: float = 0.50,
    friction_mult: float = 1.0,
    latency_bars: int = 1,
    max_hold_bars: int | None = None,
    maint_margin_rate: float = 0.05,
) -> tuple[ReplayResult, dict]:
    """Discrete-event portfolio simulation for HL Fly decisions (exact same accounting invariants as ``rules_engine.py``)."""
    idx = b["idx"][start_i:end_i]
    cols = b["cols"]
    n_t = end_i - start_i
    n_a = len(cols)
    if n_t < 5 or n_a == 0:
        return ReplayResult([capital_usd], [], 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), {"ch_counts": {}, "exit_counts": {}, "gross_pnl_usd": 0.0, "conservation_err_usd": 0.0}

    mh = int(b["meta"]["max_hold_bars"] if max_hold_bars is None else max_hold_bars)
    bars_per_day = float(b["meta"]["bars_per_day"])
    bar_hrs = float(b["meta"]["bar_s"]) / 3600.0
    ref_idx = cols.index("BTC") if "BTC" in cols else 0
    lat = max(1, int(latency_bars))

    cash = float(capital_usd)
    total_fees = total_fund = total_imp = total_gross = 0.0
    liquidation_deficit_usd = 0.0
    liquidated = False
    n_trades = 0
    ch_counts: dict[str, int] = {}
    exit_counts: dict[str, int] = {}
    pos: dict[int, dict] = {}
    pending_entries: list[tuple[int, int, dict]] = []
    pending_aocs: list[tuple[int, int]] = []  # (fill_bar_gi, j) scheduled at gi+1 open taker with caps
    eq_curve: list[float] = []

    def _cost_rate(notional: float, vol_bar: float, sig_bar: float, *, passive: bool) -> tuple[float, float]:
        if passive:
            return notional * maker_fee * friction_mult, notional * (adv_sel_bps * 1e-4) * friction_mult
        fee = notional * taker_fee * friction_mult
        qv = notional / max(vol_bar, 1.0)
        imp_bps = (half_spread_bps + eta * max(sig_bar, 0.002) * 1e4 * (qv ** beta_imp)) * friction_mult
        return fee, notional * min(imp_bps * 1e-4, 0.02)

    cur_cov = np.eye(n_a, dtype=np.float64) * 1e-4
    cur_betas = np.ones(n_a, dtype=np.float64)

    for li in range(n_t):
        gi = start_i + li
        if liquidated:
            eq_curve.append(max(cash, 0.0))
            continue
        if li % max(1, int(bars_per_day)) == 0 and gi >= 30:
            r_win = b["rets_np"][max(0, gi - 180):gi]
            cur_cov = blended_covariance(r_win)
            cur_betas = compute_rolling_betas(r_win, ref_idx)

        # 1. Execute scheduled entries strictly after latency_bars
        still: list[tuple[int, int, dict]] = []
        for fill_gi, j, dec in pending_entries:
            if fill_gi > gi:
                still.append((fill_gi, j, dec))
                continue
            if fill_gi < gi or j in pos or not b["valid_np"][gi, j]:
                continue
            o_px = float(b["o_np"][gi, j])
            c_prev = float(b["c_np"][gi - 1, j]) if gi >= 1 else o_px
            if o_px <= 0 or c_prev <= 0:
                continue
            side = int(dec["side"])
            if use_maker:
                filled_m = (float(b["l_np"][gi, j]) <= c_prev) if side > 0 else (float(b["h_np"][gi, j]) >= c_prev)
                if not filled_m:
                    continue
                fill_px = c_prev
            else:
                fill_px = o_px

            unrl_now = sum(p["side"] * p["qty"] * (float(b["o_np"][gi, jj]) - p["entry_px"]) for jj, p in pos.items() if math.isfinite(b["o_np"][gi, jj]))
            eq = max(cash + unrl_now, 1.0)
            gross_now = sum(p["qty"] * float(b["o_np"][gi, jj]) for jj, p in pos.items() if math.isfinite(b["o_np"][gi, jj])) / eq
            beta_now = sum(p["side"] * p["qty"] * float(b["o_np"][gi, jj]) * float(cur_betas[jj]) for jj, p in pos.items() if math.isfinite(b["o_np"][gi, jj])) / eq
            atr_frac = max(0.004, float(dec["atr7"]) / fill_px)
            # Half-Kelly risk budget scaled by excess net_score above execution threshold
            excess = max(0.0, float(dec["net_score"]) - float(dec["threshold"]))
            conv = min(1.0, max(0.35, 0.35 + excess / 0.20))
            base_w = min(max_asset_w, (kelly_frac * 0.04 / atr_frac) * conv)
            room_g = max(0.0, max_gross_lev - gross_now)
            w_cand = min(base_w, room_g)
            if w_cand < 0.03:
                continue
            b_j = float(cur_betas[j])
            if abs(beta_now + side * w_cand * b_j) > max_abs_beta and abs(b_j) > 1e-6:
                cap_b = max(0.0, (max_abs_beta - side * math.copysign(1.0, b_j) * beta_now) / abs(b_j))
                w_cand = min(w_cand, cap_b)
                if w_cand < 0.03:
                    continue
            w_exist = np.zeros(n_a, dtype=np.float64)
            for jj, pp in pos.items():
                w_exist[jj] = pp["side"] * pp["qty"] * float(b["o_np"][gi, jj]) / eq
            w_cand = solve_cvar99_weight(
                w_exist, j, side, w_cand, cur_cov,
                bars_per_day=bars_per_day, cvar_99_limit=cvar_99_limit,
            )
            if w_cand < 0.03:
                continue
            notional = w_cand * eq
            qty = notional / fill_px
            vol_b = float(b["v_np"][gi, j]) if math.isfinite(b["v_np"][gi, j]) else 1e6
            sig_b = float(np.std(b["rets_np"][max(0, gi - 20):gi, j])) if gi >= 5 else 0.02
            fee, imp = _cost_rate(notional, vol_b, sig_b, passive=use_maker)
            cash -= fee + imp
            total_fees += fee
            total_imp += imp
            n_trades += 1
            a7 = float(dec["atr7"])
            sl_dist = min(2.0 * a7, max(1.5 * a7, float(dec["sl_frac"]) * fill_px))
            pos[j] = {
                "side": side, "qty": qty, "orig_qty": qty, "entry_px": fill_px, "entry_gi": gi,
                "stop_px": (fill_px - sl_dist) if side > 0 else (fill_px + sl_dist),
                "tp1_px": (fill_px + 1.0 * a7) if side > 0 else (fill_px - 1.0 * a7),
                "tp2_px": (fill_px + 2.0 * a7) if side > 0 else (fill_px - 2.0 * a7),
                "tp1_hit": False, "tp2_hit": False, "aoc_added": False,
                "channel": dec["channel"], "atr7": a7,
            }
            ch_counts[dec["channel"]] = ch_counts.get(dec["channel"], 0) + 1
        pending_entries = still

        # 1b. Execute scheduled winner-only AOC add-ons at gi+1 open as taker with full portfolio risk caps (matching rules_engine & engine)
        still_aocs: list[tuple[int, int]] = []
        for fill_gi, j in pending_aocs:
            if fill_gi > gi:
                still_aocs.append((fill_gi, j))
                continue
            if fill_gi < gi or j not in pos or not b["valid_np"][gi, j]:
                continue
            p = pos[j]
            s = int(p["side"])
            o_px = float(b["o_np"][gi, j])
            if not (math.isfinite(o_px) and o_px > 0 and p["tp1_hit"] and (not p["aoc_added"]) and (s * (o_px - p["entry_px"]) > 0)):
                continue
            unrl_now = sum(pp["side"] * pp["qty"] * (float(b["o_np"][gi, jj]) - pp["entry_px"]) for jj, pp in pos.items() if math.isfinite(b["o_np"][gi, jj]))
            eq_now = max(cash + unrl_now, 1.0)
            gross_now = sum(pp["qty"] * float(b["o_np"][gi, jj]) for jj, pp in pos.items() if math.isfinite(b["o_np"][gi, jj])) / eq_now
            beta_now = sum(pp["side"] * pp["qty"] * float(b["o_np"][gi, jj]) * float(cur_betas[jj]) for jj, pp in pos.items() if math.isfinite(b["o_np"][gi, jj])) / eq_now
            add_q = min(p["qty"] * 0.5, p["orig_qty"] * 0.5)
            cur_w_j = (p["qty"] * o_px) / eq_now
            add_w = min((add_q * o_px) / eq_now, max(0.0, max_asset_w - cur_w_j), max_asset_w * 0.5, max(0.0, max_gross_lev - gross_now))
            if add_w * eq_now < 10.0:
                continue
            b_j = float(cur_betas[j])
            if abs(beta_now + s * add_w * b_j) > max_abs_beta and abs(b_j) > 1e-6:
                cap_b = max(0.0, (max_abs_beta - s * math.copysign(1.0, b_j) * beta_now) / abs(b_j))
                add_w = min(add_w, cap_b)
                if add_w * eq_now < 10.0:
                    continue
            w_exist = np.zeros(n_a, dtype=np.float64)
            for jj, pp in pos.items():
                w_exist[jj] = pp["side"] * pp["qty"] * float(b["o_np"][gi, jj]) / eq_now
            add_w = solve_cvar99_weight(
                w_exist, j, s, add_w, cur_cov,
                bars_per_day=bars_per_day, cvar_99_limit=cvar_99_limit,
            )
            add_not = add_w * eq_now
            if add_not < 10.0:
                continue
            add_q = add_not / o_px
            vol_b = float(b["v_np"][gi, j]) if math.isfinite(b["v_np"][gi, j]) else 1e6
            sig_b = float(np.std(b["rets_np"][max(0, gi - 20):gi, j])) if gi >= 5 else 0.02
            fee, imp = _cost_rate(add_not, vol_b, sig_b, passive=False)
            old_q = p["qty"]
            p["entry_px"] = (p["entry_px"] * old_q + o_px * add_q) / (old_q + add_q)
            p["qty"] = old_q + add_q
            p["aoc_added"] = True
            cash -= fee + imp
            total_fees += fee
            total_imp += imp
            n_trades += 1
            ch_counts["aoc_addon"] = ch_counts.get("aoc_addon", 0) + 1
        pending_aocs = still_aocs

        # 2. Funding accrual on open positions
        for j, p in pos.items():
            f_rate = float(b["f_np"][gi, j])
            if math.isfinite(f_rate) and math.isfinite(b["c_np"][gi, j]):
                f_cf = -p["side"] * p["qty"] * float(b["c_np"][gi, j]) * f_rate * bar_hrs
                cash += f_cf
                total_fund += f_cf

        # 3. Manage open positions (conservative SL-before-TP, TP1->BE, TP2->TP1, trail, invalidation, AOC)
        decs_now = dec_by_bar.get(gi, {})
        for j in list(pos.keys()):
            if not b["valid_np"][gi, j]:
                continue
            p = pos[j]
            s = p["side"]
            hi, lo, cl = float(b["h_np"][gi, j]), float(b["l_np"][gi, j]), float(b["c_np"][gi, j])
            vol_b = float(b["v_np"][gi, j]) if math.isfinite(b["v_np"][gi, j]) else 1e6
            sig_b = float(np.std(b["rets_np"][max(0, gi - 20):gi, j])) if gi >= 5 else 0.02

            def _exit_qty(q_ex: float, px: float, reason: str, passive: bool = False) -> None:
                nonlocal cash, total_fees, total_imp, total_gross, n_trades
                q_ex = min(q_ex, p["qty"])
                if q_ex <= 1e-12:
                    return
                gross = s * q_ex * (px - p["entry_px"])
                fee, imp = _cost_rate(q_ex * px, vol_b, sig_b, passive=passive)
                cash += gross - fee - imp
                total_gross += gross
                total_fees += fee
                total_imp += imp
                p["qty"] -= q_ex
                n_trades += 1
                exit_counts[reason] = exit_counts.get(reason, 0) + 1

            # 3a. SL first
            if (lo <= p["stop_px"]) if s > 0 else (hi >= p["stop_px"]):
                reason = "tp2_trail_stop" if p["tp2_hit"] else ("be_stop" if p["tp1_hit"] else "initial_sl")
                _exit_qty(p["qty"], p["stop_px"], reason, passive=False)
                del pos[j]
                continue
            # 3b. TP1 (50% -> SL to BE+fee buffer).
            # Under use_maker=True, defer TP1/TP2 triggers strictly to gi > entry_gi (no same-bar high-before-low look-ahead).
            # Model TP1/TP2 consistently as conservative taker IOC (matching live engine._partial_exit_rules).
            allow_tp = (not use_maker) or (gi > p["entry_gi"])
            if allow_tp and (not p["tp1_hit"]) and ((hi >= p["tp1_px"]) if s > 0 else (lo <= p["tp1_px"])):
                _exit_qty(p["qty"] * 0.5, p["tp1_px"], "tp1", passive=False)
                p["tp1_hit"] = True
                be = p["entry_px"] * (1.0 + BE_FEE_BUFFER if s > 0 else 1.0 - BE_FEE_BUFFER)
                p["stop_px"] = max(p["stop_px"], be) if s > 0 else min(p["stop_px"], be)
            # 3c. TP2 (50% of remaining -> SL to TP1)
            if allow_tp and p["tp1_hit"] and (not p["tp2_hit"]) and p["qty"] > 1e-12 and ((hi >= p["tp2_px"]) if s > 0 else (lo <= p["tp2_px"])):
                _exit_qty(p["qty"] * 0.5, p["tp2_px"], "tp2", passive=False)
                p["tp2_hit"] = True
                p["stop_px"] = max(p["stop_px"], p["tp1_px"]) if s > 0 else min(p["stop_px"], p["tp1_px"])
            # 3d. Close-of-bar runner trail & deterministic invalidations
            dj = decs_now.get(cols[j], {})
            if s > 0:
                tr_c = float(dj.get("trail_long") or p["stop_px"])
                if math.isfinite(tr_c) and tr_c < cl:
                    p["stop_px"] = max(p["stop_px"], tr_c)
                ex_r = dj.get("long_exit_reasons") or []
            else:
                tr_c = float(dj.get("trail_short") or p["stop_px"])
                if math.isfinite(tr_c) and tr_c > cl:
                    p["stop_px"] = min(p["stop_px"], tr_c)
                ex_r = dj.get("short_exit_reasons") or []
            if ex_r:
                _exit_qty(p["qty"], cl, str(ex_r[0]), passive=False)
                del pos[j]
                continue
            if (gi - p["entry_gi"]) >= mh:
                _exit_qty(p["qty"], cl, "max_hold", passive=False)
                del pos[j]
                continue
            # 3e. Schedule winner-only AOC for gi+1 open taker execution with full caps (strictly post-TP1+BE & unrealized > 0)
            if use_aoc and (gi + 1 < end_i) and p["tp1_hit"] and (not p["aoc_added"]) and (s * (cl - p["entry_px"]) > 0):
                aoc_ok = bool(dj.get("aoc_long")) if s > 0 else bool(dj.get("aoc_short"))
                if aoc_ok and all(jj != j for _, jj in pending_aocs):
                    pending_aocs.append((gi + 1, j))

        # 4. Maintenance-margin / bankruptcy liquidation check (prevents negative equity & return sign inversion)
        unrl = sum(p["side"] * p["qty"] * (float(b["c_np"][gi, j]) - p["entry_px"]) for j, p in pos.items() if math.isfinite(b["c_np"][gi, j]))
        gross_ntl = sum(p["qty"] * float(b["c_np"][gi, j]) for j, p in pos.items() if math.isfinite(b["c_np"][gi, j]))
        eq_now_bar = cash + unrl
        if eq_now_bar <= 0.0 or (pos and maint_margin_rate > 0.0 and eq_now_bar <= maint_margin_rate * gross_ntl):
            for jj in list(pos):
                p = pos[jj]
                cl_l = float(b["c_np"][gi, jj])
                if not (math.isfinite(cl_l) and cl_l > 0.0):
                    cl_l = float(p["entry_px"])
                vol_l = float(b["v_np"][gi, jj]) if math.isfinite(b["v_np"][gi, jj]) else 1e6
                sig_l = float(np.std(b["rets_np"][max(0, gi - 20):gi, jj])) if gi >= 5 else 0.02
                gross_l = p["side"] * p["qty"] * (cl_l - p["entry_px"])
                fee_l, imp_l = _cost_rate(p["qty"] * cl_l, vol_l, sig_l, passive=False)
                cash += gross_l - fee_l - imp_l
                total_gross += gross_l
                total_fees += fee_l
                total_imp += imp_l
                n_trades += 1
                exit_counts["liquidation"] = exit_counts.get("liquidation", 0) + 1
                del pos[jj]
            pending_entries.clear()
            pending_aocs.clear()
            if cash < 0.0:
                liquidation_deficit_usd += -cash
                cash = 0.0
            liquidated = True
            eq_curve.append(max(cash, 0.0))
            continue

        # 5. Schedule new GO entries at gi + lat
        if gi + lat < end_i:
            for j, asset in enumerate(cols):
                if j in pos:
                    continue
                dj = decs_now.get(asset)
                if dj and dj["side"] != 0:
                    pending_entries.append((gi + lat, j, dj))

        # 6. MTM equity
        eq_curve.append(eq_now_bar)

    eq_s = pd.Series(eq_curve, index=idx)
    day_eq = eq_s.resample("1D").last().dropna()
    day_eq_arr = np.maximum(day_eq.to_numpy(dtype=np.float64), 0.0)
    d_rets_list: list[float] = []
    for k_d in range(1, len(day_eq_arr)):
        prev_e = float(day_eq_arr[k_d - 1])
        cur_e = float(day_eq_arr[k_d])
        d_rets_list.append(0.0 if prev_e <= 1e-9 else (cur_e - prev_e) / prev_e)
    d_rets = np.asarray(d_rets_list, dtype=np.float64)
    n_days = len(d_rets)
    net_pnl = float(eq_curve[-1] - capital_usd) if eq_curve else 0.0
    sd_d = float(np.std(d_rets, ddof=1)) if n_days > 1 else 0.0
    sr_ann = (float(np.mean(d_rets)) / sd_d * math.sqrt(365.0)) if sd_d > 1e-12 else 0.0
    neg_d = d_rets[d_rets < 0]
    dd_sd = float(np.std(neg_d, ddof=1)) if len(neg_d) > 1 else 0.0
    sortino = (float(np.mean(d_rets)) / dd_sd * math.sqrt(365.0)) if dd_sd > 1e-12 else 0.0
    arr_eq = np.maximum(np.asarray(eq_curve, dtype=np.float64), 0.0)
    peaks = np.maximum.accumulate(arr_eq)
    dd_pct = float(np.max((peaks - arr_eq) / np.maximum(peaks, 1e-9)) * 100.0) if len(arr_eq) else 0.0
    calmar = cagr_calmar(eq_curve, n_days, dd_pct, capital_usd=capital_usd, dd_floor_pct=1.0)
    q01 = float(np.quantile(d_rets, 0.01)) if n_days >= 5 else 0.0
    cvar99 = float(-np.mean(d_rets[d_rets <= q01]) * 100.0) if (n_days >= 5 and np.any(d_rets <= q01)) else 0.0
    mean_bps = ((net_pnl / max(capital_usd, 1.0)) * 1e4 / max(n_trades, 1)) if n_trades else 0.0
    unrl_end = sum(p["side"] * p["qty"] * (float(b["c_np"][end_i - 1, j]) - p["entry_px"]) for j, p in pos.items() if math.isfinite(b["c_np"][end_i - 1, j]))
    cons_err = abs((capital_usd + total_gross + total_fund - total_fees - total_imp + liquidation_deficit_usd + unrl_end) - eq_curve[-1])

    rep = ReplayResult(
        equity_curve=[round(x, 4) for x in eq_curve],
        daily_returns=[float(x) for x in d_rets],
        n_trades=n_trades,
        n_days=n_days,
        mean_bps=round(mean_bps, 2),
        net_pnl_usd=round(net_pnl, 2),
        fee_usd=round(total_fees, 2),
        funding_usd=round(total_fund, 2),
        impact_usd=round(total_imp, 2),
        is_bps=0.0,
        sharpe=round(sr_ann, 3),
        sortino=round(sortino, 3),
        calmar=round(calmar, 3),
        max_dd_pct=round(dd_pct, 2),
        cvar_99_pct=round(cvar99, 2),
    )
    diag = {
        "ch_counts": ch_counts,
        "exit_counts": exit_counts,
        "gross_pnl_usd": round(total_gross, 2),
        "conservation_err_usd": float(cons_err),
        "liquidated": liquidated,
        "liquidation_deficit_usd": round(liquidation_deficit_usd, 4),
    }
    return rep, diag


def _decisions_map_for_config(
    b: dict,
    ds: dict,
    row_indices: np.ndarray,
    net_sc: np.ndarray,
    sw_sc: np.ndarray,
    bt_sc: np.ndarray,
    theta_exec: dict[str, float],
    bitter_max: dict[str, float],
    sweet_min: float,
    cost_floor_bps: float,
) -> dict[int, dict[str, dict]]:
    """Convert per-(bar, asset, side) Sweet/Bitter scores into conflict-free per-bar decisions."""
    cols = b["cols"]
    grouped: dict[tuple[int, int], list[dict]] = {}
    for pos_i, ri in enumerate(row_indices):
        t = int(ds["t_idx"][ri])
        j = int(ds["j_idx"][ri])
        side = int(ds["side"][ri])
        ch_name = CHANNELS[int(ds["ch_idx"][ri])]
        thr = float(theta_exec[ch_name])
        bmax = float(bitter_max[ch_name])
        slf = float(ds["sl_frac"][ri])
        nv, sv, bv = float(net_sc[pos_i]), float(sw_sc[pos_i]), float(bt_sc[pos_i])
        exp_bps = nv * R_LABEL_SCALE * slf * 1e4
        has_teacher = bool(ds["trig_a"][ri] or ds["trig_b"][ri])
        go = has_teacher and (not bool(ds["veto"][ri])) and (sv >= sweet_min) and (bv <= bmax) and (sv > bv) and (nv >= thr) and (exp_bps >= cost_floor_bps)
        grouped.setdefault((t, j), []).append({"side": side, "go": go, "net_score": nv, "threshold": thr, "channel": ch_name, "sl_frac": slf})

    dec_by_bar: dict[int, dict[str, dict]] = {}
    for (t, j), cands in grouped.items():
        asset = cols[j]
        c = float(b["c_np"][t, j])
        a7 = float(b["atr7"][t, j])
        l_fd = extract_directional_features(b, t, j, 1)
        s_fd = extract_directional_features(b, t, j, -1)
        gos = [x for x in cands if x["go"]]
        if len(gos) == 1:
            ch = gos[0]
            dec_by_bar.setdefault(t, {})[asset] = {
                "side": ch["side"], "net_score": ch["net_score"], "threshold": ch["threshold"],
                "channel": ch["channel"], "atr7": a7, "sl_frac": ch["sl_frac"],
                "trail_long": l_fd["trail_px"], "trail_short": s_fd["trail_px"],
                "long_exit_reasons": l_fd["exit_reasons"], "short_exit_reasons": s_fd["exit_reasons"],
                "aoc_long": l_fd["aoc_ok"], "aoc_short": s_fd["aoc_ok"],
            }
        else:
            dec_by_bar.setdefault(t, {})[asset] = {
                "side": 0, "net_score": 0.0, "threshold": 0.0, "channel": "", "atr7": a7, "sl_frac": 0.01,
                "trail_long": l_fd["trail_px"], "trail_short": s_fd["trail_px"],
                "long_exit_reasons": l_fd["exit_reasons"], "short_exit_reasons": s_fd["exit_reasons"],
                "aoc_long": False, "aoc_short": False,
            }
    return dec_by_bar


def run_hl_fly_replay(
    *,
    timeframe: str = "1D",
    holdout_days: int = 180,
    epochs: int = 16,
    use_aoc: bool = True,
    use_maker: bool = True,
    maker_fee: float = 0.00015,
    taker_fee: float = 0.00045,
    adv_sel_bps: float = 1.5,
    assets: list[str] | None = None,
    panel_4h: pd.DataFrame | None = None,
    g=None,
    device=None,
    save_artifact: bool = True,
    persist_db: bool = True,
    seed: int = 7,
) -> dict:
    """Train, run plastic ``DAN_PAM``/``DAN_PPL1`` replay, calibrate execution threshold, and validate on blind holdout."""
    t0 = time.time()
    if timeframe not in ("4h", "1D"):
        raise ValueError(f"HL Fly supports '1D' or '4h' (15m failed net of friction); got {timeframe!r}")
    raw_4h = load_max_history_panel(assets=assets) if panel_4h is None else panel_4h
    mats = _pivot_ohlcv(raw_4h) if timeframe == "4h" else resample_panel_ohlcv(raw_4h, timeframe)
    b = compute_rules_bundle(mats, timeframe=timeframe)
    idx = b["idx"]
    n_t = len(idx)
    if n_t < 120:
        raise RuntimeError(f"need >= 120 {timeframe} bars for HL Fly replay, got {n_t}")

    holdout_ts = idx[-1] - pd.Timedelta(days=int(holdout_days))
    blind_start = int(np.searchsorted(idx, holdout_ts, side="left"))
    dev_bars = blind_start - 40
    if dev_bars < 60:
        raise RuntimeError(f"insufficient dev bars ({dev_bars}) before blind holdout")

    # Strict chronological split inside DEV (zero overlap with blind holdout!)
    train_end = 40 + int(dev_bars * 0.45)
    val_end = 40 + int(dev_bars * 0.55)
    sel_end = 40 + int(dev_bars * 0.775)
    replay_start = val_end
    cost_floor_bps = (2.0 * (maker_fee + adv_sel_bps * 1e-4) * 1e4) if use_maker else (2.0 * (taker_fee + 1e-4) * 1e4)

    ds = extract_bundle_dataset(b, start_i=40, end_i=n_t)
    labels = compute_directional_labels(b, ds, use_maker=use_maker, maker_fee=maker_fee, taker_fee=taker_fee, adv_sel_bps=adv_sel_bps)

    t_arr = ds["t_idx"]
    eg_arr = labels["exit_gi"]
    fin_lbl = np.isfinite(labels["r_norm"]) & (eg_arr >= 0)
    # Purged masks: NO training row may exit inside val; NO val row may exit inside replay!
    train_mask = fin_lbl & (t_arr < train_end) & (eg_arr < train_end)
    val_mask = fin_lbl & (t_arr >= train_end) & (t_arr < val_end) & (eg_arr < val_end)
    replay_idx = np.flatnonzero(t_arr >= replay_start)
    sel_sub_mask = (t_arr[replay_idx] < sel_end)
    eval_sub_mask = (t_arr[replay_idx] >= sel_end) & (t_arr[replay_idx] < blind_start)
    blind_sub_mask = (t_arr[replay_idx] >= blind_start)

    gg = g if g is not None else hl_fly_graph()
    dev = torch.device(device) if device is not None else brain_device.resolve()
    net, boot_diag = _train_bootstrap(gg, ds, labels, train_mask, val_mask, epochs=epochs, seed=seed, device=dev)

    # Precompute frozen parts once on replay+blind rows using exact canonical A+B teacher prior!
    net.eval()
    bs = net.batch_rows(ceiling=512)
    xr_s, xr_b, xr_c = ds["x_sweet"][replay_idx], ds["x_bitter"][replay_idx], ds["x_ctx"][replay_idx]
    xr_ch = ds["ch_idx"][replay_idx].astype(np.int64)
    xr_tp = ds["teacher_prior"][replay_idx].astype(np.float32)
    u0_all, k_all = [], []
    with torch.no_grad():
        for i0 in range(0, len(replay_idx), bs):
            _yd, u, k, _ = net.forward_parts_all_h(
                torch.as_tensor(xr_s[i0:i0 + bs], device=dev),
                torch.as_tensor(xr_b[i0:i0 + bs], device=dev),
                torch.as_tensor(xr_c[i0:i0 + bs], device=dev),
            )
            u0_all.append(u.cpu())
            k_all.append(k.cpu())
    y_rep = torch.as_tensor(xr_tp * SCALE, dtype=torch.float32)
    u0_rep = torch.cat(u0_all)
    k_rep = torch.cat(k_all)

    # Chronological PlasticBank replay across all configs (dopamine fires strictly at exit_ts!)
    bank = plastic.PlasticBank(
        net,
        PLASTIC_CONFIGS,
        SCALE,
        nu=boot_diag["plastic_init"]["nu"],
        beta_pot=boot_diag["plastic_init"]["beta_pot"],
        learn=net.learn.cpu().numpy(),
        read=net.read.cpu().numpy(),
    )
    C = bank.C
    n_rep = len(replay_idx)
    net_mat = np.zeros((C, n_rep), dtype=np.float32)
    sw_mat = np.zeros((C, n_rep), dtype=np.float32)
    bt_mat = np.zeros((C, n_rep), dtype=np.float32)
    pending = plastic.PendingTags(net.n_kc, net.k_active)
    bar_s = float(b["meta"]["bar_s"])
    bar_ts_np = np.array([ts.timestamp() for ts in idx], dtype=np.float64)
    na, nv = net.n_app, net.n_av
    c_vec = net.c.detach()
    rm_all = net.read[torch.as_tensor(xr_ch, dtype=torch.long, device=dev)].float()
    pam_sum = np.zeros(C, dtype=np.float64)
    ppl1_sum = np.zeros(C, dtype=np.float64)
    n_dop_events = 0
    update_logs: list[dict] = []

    rep_t = t_arr[replay_idx]
    order_bars = sorted(set(rep_t.tolist()))
    pos_by_bar: dict[int, np.ndarray] = {}
    for b_i in order_bars:
        pos_by_bar[b_i] = np.flatnonzero(rep_t == b_i)

    # Gate tags using the full Sweet/Bitter/cost-floor decision rules; recalibrate per-config
    # (theta_exec, bitter_max) strictly from purged selection-half exits once b_i >= sel_end!
    cur_theta: list[dict[str, float]] = [{c: DEFAULT_THETA_EXEC for c in CHANNELS} for _ in range(C)]
    cur_bmax: list[dict[str, float]] = [{c: DEFAULT_BITTER_MAX for c in CHANNELS} for _ in range(C)]
    sel_purged_pos = np.flatnonzero(sel_sub_mask & (eg_arr[replay_idx] < sel_end) & (ds["trig_a"][replay_idx] | ds["trig_b"][replay_idx]))
    if len(sel_purged_pos) < 30:
        sel_purged_pos = np.flatnonzero(sel_sub_mask & (eg_arr[replay_idx] < sel_end))
    calibrated_after_sel = False
    calibrated_details: list[dict] = [{} for _ in range(C)]
    # Track per-config open position lockups & gross exposure so replay dopamine tagging fires strictly
    # on actually entered positions (matching live fly_session.py single-position-per-asset + gross cap).
    tag_open_until: list[dict[int, tuple[int, float]]] = [{} for _ in range(C)]
    tag_kelly = float(config.HL_KELLY_FRAC)
    tag_max_asset = float(config.HL_MAX_ASSET_FRAC)
    tag_max_gross = float(config.HL_MAX_GROSS_LEV)

    for b_i in order_bars:
        if (not calibrated_after_sel) and (b_i >= sel_end):
            for c_i in range(C):
                th_c, bm_c, th_det = _select_threshold_grid(
                    net_mat[c_i, sel_purged_pos], sw_mat[c_i, sel_purged_pos], bt_mat[c_i, sel_purged_pos],
                    ds["veto"][replay_idx[sel_purged_pos]], labels["r_net"][replay_idx[sel_purged_pos]],
                    ds["sl_frac"][replay_idx[sel_purged_pos]], xr_ch[sel_purged_pos], cost_floor_bps=cost_floor_bps,
                    sweet_min=SWEET_MIN_DEFAULT, min_trades=15,
                )
                cur_theta[c_i] = th_c
                cur_bmax[c_i] = bm_c
                calibrated_details[c_i] = th_det
            calibrated_after_sel = True
        now_s = float(bar_ts_np[b_i])
        # Evict closed positions from per-config replay tag lockups
        for c_i in range(C):
            if tag_open_until[c_i]:
                tag_open_until[c_i] = {jj: info for jj, info in tag_open_until[c_i].items() if info[0] > b_i}
        # Capture dopamine rewards/punishments for trades whose exit bar <= b_i (zero future leakage!)
        tags = pending.pop_due(now_s, device=dev)
        if tags is not None:
            r_t = torch.tensor([float(labels["r_norm"][row_i]) for row_i in tags.keys], dtype=torch.float32, device=dev)
            upd = bank.update(tags, r_t, now_s)
            if upd.get("n", 0) > 0:
                n_dop_events += int(upd["n"])
                # Track PAM (delta > 0) vs PPL1 (delta < 0) dopamine activity across configurations
                md = np.asarray(upd["mean_delta"], dtype=np.float64)
                mad = np.asarray(upd["mean_abs_delta"], dtype=np.float64)
                # E[max(d,0)] = 0.5 * (E[|d|] + E[d]), E[max(-d,0)] = 0.5 * (E[|d|] - E[d])
                pam_sum += 0.5 * (mad + md) * upd["n"]
                ppl1_sum += 0.5 * (mad - md) * upd["n"]
                if b_i < blind_start:
                    update_logs.append({"bar_ts": idx[b_i].isoformat(), "n": int(upd["n"]), "mean_delta": upd["mean_delta"], "mean_abs_delta": upd["mean_abs_delta"], "step": upd["step"], "drift": upd["drift"]})

        loc = pos_by_bar[b_i]
        yd_b = y_rep[loc].to(dev)
        u0_b = u0_rep[loc].to(dev)
        k_b = k_rep[loc].to(dev)
        ch_b = xr_ch[loc]
        # Always decay plastic weights to current bar timestamp before scoring (even on non-update bars!)
        bank.decay_to(now_s)
        with torch.no_grad():
            y_pred_cb, _m_cb = bank.predict(yd_b, u0_b, k_b, s=ch_b)
            u_cb = u0_b[None] + bank.gamma * torch.einsum("bi,cij->cbj", k_b, bank.D * bank.mask)
            z_cb = net.mb_norm(torch.tanh(u_cb).reshape(-1, net.n_mbon)).view(C, len(loc), net.n_mbon)
            rm_b = rm_all[loc]
            sw_raw = torch.einsum("cbj,bj,j->cb", z_cb[:, :, :na], rm_b[:, :na], c_vec[:na]) / SCALE
            bt_raw = torch.einsum("cbj,bj,j->cb", z_cb[:, :, na:na + nv], rm_b[:, na:na + nv], -c_vec[na:na + nv]) / SCALE
            net_mat[:, loc] = y_pred_cb.float().cpu().numpy()
            sw_mat[:, loc] = torch.sigmoid(3.0 * sw_raw).float().cpu().numpy()
            bt_mat[:, loc] = torch.sigmoid(3.0 * bt_raw).float().cpu().numpy()

        # Tag ONLY actually enterable teacher-triggered non-vetoed A+B rows passing calibrated gates,
        # conflict-free, and respecting open-position lockup & gross leverage caps (matching live fly_session.py).
        row_glob = replay_idx[loc]
        has_t_loc = ds["trig_a"][row_glob] | ds["trig_b"][row_glob]
        ok_tag = has_t_loc & (~ds["veto"][row_glob]) & fin_lbl[row_glob] & (eg_arr[row_glob] > b_i)
        if np.any(ok_tag):
            n_loc = len(loc)
            w_tag_np = np.zeros((C, n_loc), dtype=np.float32)
            slf_loc = ds["sl_frac"][row_glob]
            j_loc = ds["j_idx"][row_glob]
            for c_i in range(C):
                th_map = cur_theta[c_i]
                bm_map = cur_bmax[c_i]
                thr_v = np.array([th_map[CHANNELS[int(ch_b[p])]] for p in range(n_loc)], dtype=np.float32)
                bmax_v = np.array([bm_map[CHANNELS[int(ch_b[p])]] for p in range(n_loc)], dtype=np.float32)
                nv = net_mat[c_i, loc]
                sv = sw_mat[c_i, loc]
                bv = bt_mat[c_i, loc]
                exp_bps = nv * R_LABEL_SCALE * slf_loc * 1e4
                gate_ok = (
                    ok_tag
                    & (sv >= SWEET_MIN_DEFAULT)
                    & (bv <= bmax_v)
                    & (sv > bv)
                    & (nv >= thr_v)
                    & (exp_bps >= cost_floor_bps)
                )
                # Group passing rows by asset j to enforce single-side conflict resolution, open-position lockup & gross cap
                by_j: dict[int, list[int]] = {}
                for p in np.flatnonzero(gate_ok):
                    by_j.setdefault(int(j_loc[p]), []).append(int(p))
                gross_now = sum(info[1] for info in tag_open_until[c_i].values())
                for j_a, p_list in by_j.items():
                    if j_a in tag_open_until[c_i]:
                        continue
                    if len(p_list) != 1:
                        # Direction conflict (both long & short GO) -> NO_GO, matching live predict_live_decisions
                        continue
                    p = p_list[0]
                    excess = max(0.0, float(nv[p]) - float(thr_v[p]))
                    conv = min(1.0, max(0.35, 0.35 + excess / 0.20))
                    atr_f = max(0.004, float(slf_loc[p]) / 1.5)
                    base_w = min(tag_max_asset, (tag_kelly * 0.04 / atr_f) * conv)
                    w_est = min(base_w, max(0.0, tag_max_gross - gross_now))
                    if w_est < 0.03:
                        continue
                    w_tag_np[c_i, p] = 1.0
                    tag_open_until[c_i][j_a] = (int(eg_arr[row_glob[p]]), w_est)
                    gross_now += w_est
            keep_pos = np.flatnonzero((w_tag_np > 0).any(axis=0))
            if len(keep_pos):
                w_tag = torch.as_tensor(w_tag_np, dtype=torch.float32, device=dev)
                due_arr = eg_arr[row_glob[keep_pos]]
                for d_gi in np.unique(due_arr):
                    sub = np.flatnonzero(due_arr == d_gi)
                    sp = keep_pos[sub]
                    pending.push(
                        [int(row_glob[p]) for p in sp],
                        np.full(len(sp), now_s, dtype=np.float64),
                        float(bar_ts_np[int(d_gi)]) + bar_s,
                        yd_b[sp], u0_b[sp], k_b[sp], w_tag[:, sp], s=ch_b[sp],
                    )

    # Select threshold + winning config strictly on teacher-triggered SELECTION half (purged: exits strictly < sel_end!)
    sel_pos = np.flatnonzero(sel_sub_mask)
    eval_pos = np.flatnonzero(eval_sub_mask)
    blind_pos = np.flatnonzero(blind_sub_mask)
    cfg_eval_table = []
    sel_reps = []
    for c_i, (alpha, hl) in enumerate(PLASTIC_CONFIGS):
        if calibrated_after_sel:
            th_c, bm_c, th_det = cur_theta[c_i], cur_bmax[c_i], calibrated_details[c_i]
        else:
            th_c, bm_c, th_det = _select_threshold_grid(
                net_mat[c_i, sel_purged_pos], sw_mat[c_i, sel_purged_pos], bt_mat[c_i, sel_purged_pos],
                ds["veto"][replay_idx[sel_purged_pos]], labels["r_net"][replay_idx[sel_purged_pos]],
                ds["sl_frac"][replay_idx[sel_purged_pos]], xr_ch[sel_purged_pos], cost_floor_bps=cost_floor_bps,
                sweet_min=SWEET_MIN_DEFAULT, min_trades=15,
            )
        dmap_sel = _decisions_map_for_config(b, ds, replay_idx[sel_pos], net_mat[c_i, sel_pos], sw_mat[c_i, sel_pos], bt_mat[c_i, sel_pos], th_c, bm_c, SWEET_MIN_DEFAULT, cost_floor_bps)
        r_sel, _ = _replay_hl_fly_portfolio(b, replay_start, sel_end, dmap_sel, use_aoc=use_aoc, use_maker=use_maker, maker_fee=maker_fee, taker_fee=taker_fee, adv_sel_bps=adv_sel_bps)
        sel_reps.append(r_sel)
        cfg_eval_table.append({
            "config": c_i, "alpha": alpha, "half_life_days": hl if math.isfinite(hl) else None,
            "theta_exec": th_c, "bitter_max": bm_c, "threshold_detail": th_det,
            "sel_pnl_usd": r_sel.net_pnl_usd, "sel_sharpe": r_sel.sharpe, "sel_trades": r_sel.n_trades, "sel_dd_pct": r_sel.max_dd_pct,
        })

    # Prefer frozen alpha=0 on ties; plastic must earn higher selection Sharpe with >= 20 trades
    valid_cfgs = [x for x in cfg_eval_table if x["sel_trades"] >= 20]
    best_cfg = max(valid_cfgs, key=lambda x: (x["sel_sharpe"], x["alpha"] == 0.0)) if valid_cfgs else cfg_eval_table[0]
    best_ci = int(best_cfg["config"])

    def _run_slice_eval(c_i: int, pos_arr: np.ndarray, s_i: int, e_i: int, th_c: dict, bm_c: dict, *, fric_m: float = 1.0, lat_b: int = 1, maker_opt: bool | None = None):
        dmap = _decisions_map_for_config(b, ds, replay_idx[pos_arr], net_mat[c_i, pos_arr], sw_mat[c_i, pos_arr], bt_mat[c_i, pos_arr], th_c, bm_c, SWEET_MIN_DEFAULT, cost_floor_bps)
        return _replay_hl_fly_portfolio(
            b, s_i, e_i, dmap, use_aoc=use_aoc, use_maker=use_maker if maker_opt is None else maker_opt,
            maker_fee=maker_fee, taker_fee=taker_fee, adv_sel_bps=adv_sel_bps, friction_mult=fric_m, latency_bars=lat_b,
        )

    th_win, bm_win = best_cfg["theta_exec"], best_cfg["bitter_max"]
    th_f0, bm_f0 = cfg_eval_table[0]["theta_exec"], cfg_eval_table[0]["bitter_max"]

    # Out-of-sample DEV evaluation (eval half) across ALL M = len(PLASTIC_CONFIGS) candidates so Hansen SPA,
    # Romano-Wolf FWER, effective trial count, and PBO are computed strictly on complete OOS returns (NEVER sel_reps!).
    eval_reps: list[ReplayResult] = []
    eval_diags: list[dict] = []
    for c_i in range(len(PLASTIC_CONFIGS)):
        r_c, d_c = _run_slice_eval(
            c_i, eval_pos, sel_end, blind_start,
            cfg_eval_table[c_i]["theta_exec"], cfg_eval_table[c_i]["bitter_max"],
        )
        eval_reps.append(r_c)
        eval_diags.append(d_c)

    r_ev, d_ev = eval_reps[best_ci], eval_diags[best_ci]
    r_ev_tk, _ = _run_slice_eval(best_ci, eval_pos, sel_end, blind_start, th_win, bm_win, maker_opt=False)
    r_ev_2x1, _ = _run_slice_eval(best_ci, eval_pos, sel_end, blind_start, th_win, bm_win, fric_m=2.0, lat_b=1)
    r_ev_2x2, _ = _run_slice_eval(best_ci, eval_pos, sel_end, blind_start, th_win, bm_win, fric_m=2.0, lat_b=2)
    r_ev_frz = eval_reps[0]

    # Fallback to frozen if plastic did not beat frozen OOS on eval half! (Record attempted plastic metrics transparently.)
    plastic_attempted = None
    plastic_won = best_ci != 0 and (r_ev.sharpe > r_ev_frz.sharpe and r_ev.net_pnl_usd > r_ev_frz.net_pnl_usd)
    fallback_to_frozen = False
    if best_ci != 0 and not plastic_won:
        r_pl_bl, _ = _run_slice_eval(best_ci, blind_pos, blind_start, n_t, th_win, bm_win)
        plastic_attempted = {
            "config": best_ci, "alpha": float(PLASTIC_CONFIGS[best_ci][0]),
            "half_life_days": PLASTIC_CONFIGS[best_ci][1] if math.isfinite(PLASTIC_CONFIGS[best_ci][1]) else None,
            "theta_exec": th_win, "bitter_max": bm_win,
            "eval_pnl_usd": r_ev.net_pnl_usd, "eval_sharpe": r_ev.sharpe, "eval_trades": r_ev.n_trades,
            "blind_pnl_usd": r_pl_bl.net_pnl_usd, "blind_sharpe": r_pl_bl.sharpe, "blind_trades": r_pl_bl.n_trades,
        }
        fallback_to_frozen = True
        best_ci = 0
        th_win, bm_win = th_f0, bm_f0
        r_ev, d_ev = eval_reps[0], eval_diags[0]
        r_ev_tk = _run_slice_eval(0, eval_pos, sel_end, blind_start, th_f0, bm_f0, maker_opt=False)[0]
        r_ev_2x1 = _run_slice_eval(0, eval_pos, sel_end, blind_start, th_f0, bm_f0, fric_m=2.0, lat_b=1)[0]
        r_ev_2x2 = _run_slice_eval(0, eval_pos, sel_end, blind_start, th_f0, bm_f0, fric_m=2.0, lat_b=2)[0]

    # Blind holdout (180d strictly unseen!)
    r_bl, d_bl = _run_slice_eval(best_ci, blind_pos, blind_start, n_t, th_win, bm_win)
    r_bl_2x1, _ = _run_slice_eval(best_ci, blind_pos, blind_start, n_t, th_win, bm_win, fric_m=2.0, lat_b=1)
    r_bl_2x2, _ = _run_slice_eval(best_ci, blind_pos, blind_start, n_t, th_win, bm_win, fric_m=2.0, lat_b=2)

    # Deterministic rules benchmarks on exact same eval & blind windows
    r_b_ev, _ = replay_rules_slice(b, sel_end, blind_start, playbooks=("squeeze_reclaim_trend",), use_aoc=use_aoc, use_maker=use_maker)
    r_ab_ev, _ = replay_rules_slice(b, sel_end, blind_start, playbooks=("squeeze_reclaim_trend", "tms_apb_tdi"), use_aoc=use_aoc, use_maker=use_maker)
    r_b_bl, _ = replay_rules_slice(b, blind_start, n_t, playbooks=("squeeze_reclaim_trend",), use_aoc=use_aoc, use_maker=use_maker)
    r_ab_bl, _ = replay_rules_slice(b, blind_start, n_t, playbooks=("squeeze_reclaim_trend", "tms_apb_tdi"), use_aoc=use_aoc, use_maker=use_maker)

    # Statistical gates (market-native continuous-perp gates, NEVER relaxed!) strictly on OOS eval_reps (T_oos, M_all)
    d_ev_rets = np.asarray(r_ev.daily_returns, dtype=np.float64)
    total_evaluated = len(PLASTIC_CONFIGS)
    min_d_oos = min(len(x.daily_returns) for x in eval_reps) if eval_reps else 0
    if min_d_oos >= 30 and len(eval_reps) >= 2:
        R_oos = np.column_stack([np.asarray(x.daily_returns[:min_d_oos], dtype=np.float64) for x in eval_reps])
        assert R_oos.shape[1] >= total_evaluated, f"OOS candidate matrix width {R_oos.shape[1]} < {total_evaluated}"
        neff = effective_trial_count(R_oos)
        spa_p = float(hansen_spa(R_oos, total_evaluated_candidates=total_evaluated))
        rw_surv = romano_wolf_stepdown(R_oos)
        pbo_val = float(cpcv_pbo_from_returns(R_oos, n_groups=6, n_test_groups=2, embargo_days=2.0)["pbo"])
    else:
        neff, spa_p, rw_surv, pbo_val = float(total_evaluated), 1.0, [], 0.5

    sr = psr_dsr(d_ev_rets, n_eff=neff)
    nw_t, nw_p = newey_west_tstat(d_ev_rets)
    boot_mu, boot_lo, boot_hi = stationary_bootstrap_ci(d_ev_rets)

    fails = []
    if r_ev.n_days < 30: fails.append(f"n_days {r_ev.n_days} < 30")
    if r_ev.n_trades < 30: fails.append(f"n_trades {r_ev.n_trades} < 30")
    if r_ev.net_pnl_usd <= 0: fails.append(f"dev eval PnL ${r_ev.net_pnl_usd:.2f} <= 0")
    if r_ev_2x1.net_pnl_usd <= 0: fails.append(f"dev 2x-fee (1-bar) PnL ${r_ev_2x1.net_pnl_usd:.2f} <= 0")
    if r_ev.sharpe <= 0: fails.append(f"dev eval Sharpe {r_ev.sharpe:.2f} <= 0")
    if sr["psr"] < 0.90: fails.append(f"PSR {sr['psr']:.3f} < 0.90")
    if sr["dsr"] < 0.90: fails.append(f"DSR {sr['dsr']:.3f} < 0.90")
    if spa_p > 0.05: fails.append(f"SPA p={spa_p:.3f} > 0.05")
    if boot_lo <= 0: fails.append(f"bootstrap CI lower {boot_lo:.6f} <= 0")
    if best_ci not in rw_surv: fails.append("did not survive Romano-Wolf FWER 5%")
    if pbo_val >= 0.50: fails.append(f"PBO {pbo_val:.2f} >= 0.50")
    if r_bl.net_pnl_usd <= 0: fails.append(f"blind {holdout_days}d PnL ${r_bl.net_pnl_usd:.2f} <= 0")
    if r_bl_2x1.net_pnl_usd <= 0: fails.append(f"blind {holdout_days}d 2x-fee (1-bar) PnL ${r_bl_2x1.net_pnl_usd:.2f} <= 0")
    if d_ev["conservation_err_usd"] >= 1e-6: fails.append(f"conservation_err ${d_ev['conservation_err_usd']:.2e} >= 1e-6")

    deployable = len(fails) == 0
    reason = f"passed all {HL_FLY_FAMILY} [{timeframe}] dev + blind gates" if deployable else "; ".join(fails)
    alpha_win, hl_win = PLASTIC_CONFIGS[best_ci]

    verdict = {
        "family": HL_FLY_FAMILY,
        "version": HL_FLY_VERSION,
        "data_version": HL_FLY_DATA_VERSION,
        "gate_fingerprint": HL_FLY_GATE_FINGERPRINT,
        "timeframe": timeframe,
        "assets": list(b["cols"]),
        "channels": list(CHANNELS),
        "use_aoc": bool(use_aoc),
        "use_maker": bool(use_maker),
        "chosen_config": best_ci,
        "alpha": float(alpha_win),
        "half_life_days": hl_win if math.isfinite(hl_win) else None,
        "is_plastic": bool(best_ci != 0),
        "fallback_to_frozen": fallback_to_frozen,
        "plastic_attempted": plastic_attempted,
        "theta_exec": th_win,
        "bitter_max": bm_win,
        "sweet_min": SWEET_MIN_DEFAULT,
        "cost_floor_bps": round(cost_floor_bps, 2),
        "bootstrap": boot_diag,
        "pam_ppl1": {
            "n_dopamine_events": n_dop_events,
            "pam_reward_total": round(float(pam_sum[best_ci]), 4),
            "ppl1_punish_total": round(float(ppl1_sum[best_ci]), 4),
            "final_drift": round(float(bank.drift()[best_ci]), 5),
        },
        "selection_table": cfg_eval_table,
        "dev_n_days": r_ev.n_days,
        "dev_n_trades": r_ev.n_trades,
        "net_pnl_usd": r_ev.net_pnl_usd,
        "gross_pnl_usd": d_ev["gross_pnl_usd"],
        "taker_net_pnl_usd": r_ev_tk.net_pnl_usd,
        "double_fric_pnl_usd": r_ev_2x1.net_pnl_usd,
        "double_fric_2bar_pnl_usd": r_ev_2x2.net_pnl_usd,
        "fee_usd": r_ev.fee_usd,
        "impact_usd": r_ev.impact_usd,
        "funding_usd": r_ev.funding_usd,
        "dev_mean_bps": r_ev.mean_bps,
        "sharpe": r_ev.sharpe,
        "sortino": r_ev.sortino,
        "max_dd_pct": r_ev.max_dd_pct,
        "conservation_err_usd": d_ev["conservation_err_usd"],
        "ch_counts": d_ev["ch_counts"],
        "exit_counts": d_ev["exit_counts"],
        "frozen_eval": {"net_pnl_usd": r_ev_frz.net_pnl_usd, "sharpe": r_ev_frz.sharpe, "n_trades": r_ev_frz.n_trades, "max_dd_pct": r_ev_frz.max_dd_pct},
        "benchmarks": {
            "rules_B_eval": {"net_pnl_usd": r_b_ev.net_pnl_usd, "sharpe": r_b_ev.sharpe, "n_trades": r_b_ev.n_trades, "max_dd_pct": r_b_ev.max_dd_pct},
            "rules_AB_eval": {"net_pnl_usd": r_ab_ev.net_pnl_usd, "sharpe": r_ab_ev.sharpe, "n_trades": r_ab_ev.n_trades, "max_dd_pct": r_ab_ev.max_dd_pct},
            "rules_B_blind": {"net_pnl_usd": r_b_bl.net_pnl_usd, "sharpe": r_b_bl.sharpe, "n_trades": r_b_bl.n_trades, "max_dd_pct": r_b_bl.max_dd_pct},
            "rules_AB_blind": {"net_pnl_usd": r_ab_bl.net_pnl_usd, "sharpe": r_ab_bl.sharpe, "n_trades": r_ab_bl.n_trades, "max_dd_pct": r_ab_bl.max_dd_pct},
        },
        "blind_holdout": {
            "n_days": r_bl.n_days, "n_trades": r_bl.n_trades,
            "net_pnl_usd": r_bl.net_pnl_usd, "gross_pnl_usd": d_bl["gross_pnl_usd"],
            "double_fric_pnl_usd": r_bl_2x1.net_pnl_usd, "double_fric_2bar_pnl_usd": r_bl_2x2.net_pnl_usd,
            "fee_usd": r_bl.fee_usd, "impact_usd": r_bl.impact_usd, "funding_usd": r_bl.funding_usd,
            "sharpe": r_bl.sharpe, "max_dd_pct": r_bl.max_dd_pct, "mean_bps": r_bl.mean_bps,
            "ch_counts": d_bl["ch_counts"], "exit_counts": d_bl["exit_counts"],
        },
        "neff": round(neff, 2),
        "pbo": round(pbo_val, 4),
        "psr": round(float(sr["psr"]), 4),
        "dsr": round(float(sr["dsr"]), 4),
        "spa_p": round(spa_p, 4),
        "rw_survivors": rw_surv,
        "newey_west_t": round(nw_t, 3),
        "newey_west_p": round(nw_p, 4),
        "boot_ci_lo": round(boot_lo, 6),
        "boot_ci_hi": round(boot_hi, 6),
        "deployable": deployable,
        "passed": deployable,
        "reason": reason,
        "secs": round(time.time() - t0, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    fly = HLFlyModel(
        net=net,
        assets=list(b["cols"]),
        timeframe=timeframe,
        channels=CHANNELS,
        theta_exec=th_win,
        bitter_max=bm_win,
        sweet_min=SWEET_MIN_DEFAULT,
        use_aoc=use_aoc,
        use_maker=use_maker,
        kelly_frac=float(config.HL_KELLY_FRAC),
        max_asset_w=float(config.HL_MAX_ASSET_FRAC),
        max_gross_lev=float(config.HL_MAX_GROSS_LEV),
        max_abs_beta=float(config.HL_MAX_ABS_BETA),
        cvar_99_limit=float(config.HL_CVAR_99_LIMIT),
        max_hold_bars=int(TF_META[timeframe]["max_hold_bars"]),
        plastic_init=boot_diag["plastic_init"],
        deployable=deployable,
        reason=reason,
        metrics=verdict,
    )

    boot_path = None
    boot_id = None
    hl_model_id = None
    if save_artifact:
        boot_path, boot_id = save_bootstrap(fly, verdict)
        verdict["bootstrap_id"] = boot_id
        verdict["artifact_path"] = str(boot_path)

    if persist_db:
        with transaction() as conn:
            conn.execute(
                "INSERT INTO ui_settings (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                (HL_FLY_REPLAY_KEY, json.dumps(verdict, default=str)),
            )
            if save_artifact:
                sha = hashlib.sha256(boot_path.read_bytes()).hexdigest()
                row = conn.execute(
                    """INSERT INTO hl_models (family, artifact_path, sha256, data_version, gate_fingerprint, deployable, reason, metrics)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                    (HL_FLY_FAMILY, str(boot_path), sha, HL_FLY_DATA_VERSION, HL_FLY_GATE_FINGERPRINT, bool(deployable), reason, json.dumps(verdict, default=str)),
                ).fetchone()
                hl_model_id = int(row["id"])
            for c_i, r_o in enumerate(eval_reps):
                al, hl = PLASTIC_CONFIGS[c_i]
                if c_i == best_ci:
                    sr_c, lo_c = sr, boot_lo
                else:
                    r_c_arr = np.asarray(r_o.daily_returns, dtype=np.float64)
                    sr_c = psr_dsr(r_c_arr, n_eff=neff)
                    _, lo_c, _ = stationary_bootstrap_ci(r_c_arr, n_boot=200)
                record_trial(
                    conn, family=f"{HL_FLY_FAMILY}_{timeframe}_cfg{c_i}",
                    params={"timeframe": timeframe, "alpha": al, "half_life_days": hl if math.isfinite(hl) else None, "theta_exec": cfg_eval_table[c_i]["theta_exec"], "bitter_max": cfg_eval_table[c_i]["bitter_max"]},
                    res=r_o, psr=sr_c["psr"], dsr=sr_c["dsr"], pbo=pbo_val, spa_p=spa_p,
                    boot_ci_lo=lo_c, double_fric_bps=0.0, neff=neff,
                    promoted=(c_i == best_ci and deployable),
                    reason=reason if c_i == best_ci else f"evaluated in {HL_FLY_FAMILY} [{timeframe}] plastic grid",
                    data_version=HL_FLY_DATA_VERSION, gate_fingerprint=HL_FLY_GATE_FINGERPRINT,
                )
            for rec in update_logs[-200:]:
                ts_u = datetime.fromisoformat(rec["bar_ts"])
                md_v = float(rec["mean_delta"][best_ci])
                mad_v = float(rec["mean_abs_delta"][best_ci])
                conn.execute(
                    """INSERT INTO hl_fly_updates (hour, channel, n, mean_delta, mean_abs_delta, pam_delta_pos, ppl1_delta_neg, step, capped, drift, detail)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,false,%s,%s) ON CONFLICT (hour, channel) DO NOTHING""",
                    (ts_u, "all", int(rec["n"]), md_v, mad_v, 0.5 * (mad_v + md_v), 0.5 * (mad_v - md_v),
                     float(rec["step"][best_ci]), float(rec["drift"][best_ci]), json.dumps({"source": "replay", "config": best_ci})),
                )
        record_event(
            "info" if deployable else "warning",
            HL_FLY_KIND,
            f"HL Fly replay [{timeframe}] {'PASSED' if deployable else 'SHADOW-ONLY'}: eval=${r_ev.net_pnl_usd:+.2f} SR={r_ev.sharpe:.2f}, blind=${r_bl.net_pnl_usd:+.2f}",
            {"bootstrap_id": boot_id, "hl_model_id": hl_model_id, "theta_exec": th_win, "bitter_max": bm_win, "is_plastic": bool(best_ci != 0), "deployable": deployable},
        )
    brain_device.empty_cache(dev)
    return {"bootstrap_id": boot_id, "hl_model_id": hl_model_id, "path": str(boot_path) if boot_path else None, **verdict}
