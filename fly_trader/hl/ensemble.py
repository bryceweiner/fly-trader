"""Hyperliquid v2.0 / ``hl-v2-5`` Phase-Invariant 50/50 Contextual Ensemble (``e5050_tranche_db3``).

Single shared source of truth for validation (purged CPCV/PBO/SPA/RW/DSR/bootstrap/2x-friction/blind-180d) AND
live ``hl_engine`` inference (zero backtest-vs-live divergence, zero rebalance-clock luck):

  - **M2 (50% weight, 6 staggered 24h tranches):** 10-signal Ledoit-Wolf whitened Ridge (``stat_arb_pca``,
    ``kalman_rv``, ``xsec_mom_14d``, ``xsec_mom_28d``, ``ts_mom_14d``, ``frac_diff_px`` [in-fold ADF ``d*``],
    real ``cvd_imbalance``, ``funding_basis_rv``, ``vol_adj_carry``, ``session_mom``) gated by a 12-feature
    ``HistGradientBoostingClassifier`` contextual meta-labeler (``soft_vpin_q``, ``kyle_z``, ``amih_z``, ``roll_z``,
    ``bipower_jump``, ``vol_ratio``, ``fund_abs_ann``, ``utc_sin/cos``, ``primary_abs``, ``trend_cvd_agree``,
    ``signed_fund_bps``), dynamic toxic-flow exits, Roll-spread entry gate, Kyle/Amihud liquidity tilt, hard
    ``-2.5σ_72h`` stop, and Barroso-Santa-Clara (2015 JFE) 25% annualized realized-volatility scaling.
  - **M4 (50% weight, 12 staggered 48h tranches):** Zero-ML equal-weight ``14d + 28d`` cross-sectional momentum
    plateau (``k=2`` / side, 4-slot exit buffer hysteresis, hard ``-2.5σ_72h`` stop) + BSC 25% vol scaling.
  - **Execution:** Both components anchor tranches to global UTC-epoch 4h bar index ``bar_idx % rebal_bars == phase``
    (invariant to slicing, ``s0``, or sliding live windows), combined as ``0.5 * W_M2 + 0.5 * W_M4`` with a ``3%``
    same-sign rebalance deadband.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import config
from ..db.connection import transaction
from . import DATA_VERSION, GATE_FINGERPRINT
from .alpha import MODEL_DIR, _fit_orthogonal_ridge, compute_signal_panels
from .features import (
    KalmanPairFilter,
    RobustZScaler,
    amihud_illiquidity,
    frac_diff,
    kyle_lambda,
    roll_spread,
    select_min_d_adf,
    soft_vpin_quantile,
)
from .recorder import load_max_history_panel
from .validation import (
    compute_pbo,
    effective_trial_count,
    hansen_spa_pvalue,
    newey_west_tstat,
    psr_dsr,
    purged_cpcv_splits,
    record_trial,
    replay_portfolio,
    romano_wolf_stepdown,
    stationary_bootstrap_ci,
)

log = logging.getLogger(__name__)

ENSEMBLE_FAMILY = "e5050_tranche_15x"
BM_MIN = 240
BAR_S = float(BM_MIN * 60)
WARMUP_BARS = 84        # 14d listing warmup before any coin may enter ranking
HORIZON_BARS = 18       # 72h forward horizon on 4h bars
M2_REBAL_BARS = 6       # 6 overlapping 24h tranches
M4_REBAL_BARS = 12      # 12 overlapping 48h tranches
GROSS_MULT = 1.5        # 1.5x gross notional (no BSC vol throttle)
BSC_TARGET_VOL: float | None = None
DEADBAND = 0.045        # 0.03 * 1.5 = 4.5% same-sign weight rebalance deadband
MAX_ASSET_W = 0.75      # 0.5 * 1.5 ceiling (no artificial 0.35 clipping)

ALPHA_NAMES: tuple[str, ...] = (
    "stat_arb_pca",
    "kalman_rv",
    "xsec_mom_14d",
    "xsec_mom_28d",
    "ts_mom_14d",
    "frac_diff_px",
    "cvd_imbalance",
    "funding_basis_rv",
    "vol_adj_carry",
    "session_mom",
)
CTX_NAMES: tuple[str, ...] = (
    "soft_vpin_q",
    "kyle_z",
    "amih_z",
    "roll_z",
    "bipower_jump",
    "vol_ratio",
    "fund_abs_ann",
    "utc_sin",
    "utc_cos",
    "primary_abs",
    "trend_cvd_agree",
    "signed_fund_bps",
)


def _epoch_bar_idx(idx: pd.DatetimeIndex) -> np.ndarray:
    """Global integer 4h bar index since UTC epoch (invariant to slicing, ``s0``, or live sliding windows)."""
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    ts = pd.DatetimeIndex(idx)
    ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
    return ((ts - epoch) // pd.Timedelta(seconds=int(BAR_S))).to_numpy(dtype=np.int64)


def build_expanding_matrices(
    panel: pd.DataFrame,
    *,
    warmup_bars: int = WARMUP_BARS,
    min_assets_start: int = 6,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Pivot a 4h panel preserving late-listed assets and computing causal ``has_warmup`` listing masks."""
    if panel.empty:
        raise RuntimeError("empty max-history panel; run `fly-trader hl-backfill-max` first")
    work = panel.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    close = work.pivot_table(index="ts", columns="asset", values="close", aggfunc="last").sort_index()
    vol = work.pivot_table(index="ts", columns="asset", values="vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    if "buy_vol_usd" in work.columns:
        buy_v = work.pivot_table(index="ts", columns="asset", values="buy_vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    else:
        buy_v = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    if "sell_vol_usd" in work.columns:
        sell_v = work.pivot_table(index="ts", columns="asset", values="sell_vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    else:
        sell_v = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    fund = work.pivot_table(index="ts", columns="asset", values="funding_1h", aggfunc="last").reindex_like(close).ffill().fillna(0.0)
    prem = work.pivot_table(index="ts", columns="asset", values="premium_bps", aggfunc="last").reindex_like(close).ffill().fillna(0.0)

    has_warmup = (close.notna().cumsum() >= warmup_bars) & close.notna()
    need = min(min_assets_start, max(2, close.shape[1]))
    valid_rows = np.flatnonzero(has_warmup.sum(axis=1).to_numpy() >= need)
    if len(valid_rows) == 0:
        raise RuntimeError(f"insufficient warm-up rows (need >= {warmup_bars} bars on >= {need} assets)")
    s0 = int(valid_rows[0])
    mats = {
        "close": close.iloc[s0:],
        "vol": vol.iloc[s0:],
        "buy_vol": buy_v.iloc[s0:],
        "sell_vol": sell_v.iloc[s0:],
        "funding": fund.iloc[s0:],
        "premium": prem.iloc[s0:],
    }
    return mats, has_warmup.iloc[s0:]


def _xs_z(df_in: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    w = df_in.where(mask)
    mu = w.mean(axis=1)
    sd = w.std(axis=1).replace(0.0, np.nan)
    return w.sub(mu, axis=0).div(sd, axis=0).clip(-4.0, 4.0).fillna(0.0)


def _roll_z(df_in: pd.DataFrame, win: int = 168) -> pd.DataFrame:
    mu = df_in.rolling(win, min_periods=24).mean()
    sd = df_in.rolling(win, min_periods=24).std().replace(0.0, np.nan)
    return ((df_in - mu) / sd).clip(-4.0, 4.0).fillna(0.0)


def build_feature_bundle(mats: dict[str, pd.DataFrame], has_warmup: pd.DataFrame, d_star: float) -> dict:
    """Compute all 10 causal alpha signals, 12 context indicators, and epoch bar indices for training & live."""
    close, vol, buy_v, sell_v, fund, prem = (
        mats["close"], mats["vol"], mats["buy_vol"], mats["sell_vol"], mats["funding"], mats["premium"]
    )
    idx, cols = close.index, close.columns
    n_t, n_a = close.shape
    mask_ok = has_warmup & close.notna()
    rets = close.pct_change().replace([np.inf, -np.inf], np.nan)
    rets_np = rets.to_numpy(dtype=np.float64)
    sd_fast = rets.rolling(18, min_periods=6).std().replace(0.0, np.nan)
    sd_slow = rets.rolling(84, min_periods=24).std().replace(0.0, np.nan)
    base_sig = compute_signal_panels(
        {"close": close, "vol": vol, "funding": fund, "premium": prem},
        pca_window=64, rev_window=6, bar_minutes=BM_MIN,
    )

    m14 = (close.pct_change(84) / (sd_slow * math.sqrt(84))).clip(-4.0, 4.0)
    m28 = (close.pct_change(168) / (sd_slow * math.sqrt(168))).clip(-4.0, 4.0)
    xsec_mom_14d = _xs_z(m14, mask_ok)
    xsec_mom_28d = _xs_z(m28, mask_ok)
    ts_mom_14d = m14.fillna(0.0)

    fd_dict = {}
    for c in cols:
        p_arr = close[c].to_numpy(dtype=np.float64)
        ok_lp = np.isfinite(p_arr) & (p_arr > 0)
        fd = np.full(n_t, np.nan, dtype=np.float64)
        if ok_lp.sum() > 160:
            first = int(np.flatnonzero(ok_lp)[0])
            lp = np.log(np.maximum(p_arr[first:], 1e-12))
            fs = frac_diff(lp, d_star, max_len=128)
            fd[first:first + len(fs)] = fs
        fd_dict[c] = pd.Series(fd, index=idx)
    frac_diff_px = _roll_z(pd.DataFrame(fd_dict), win=168)

    kf_res = np.zeros((n_t, n_a), dtype=np.float64)
    ref_col = "BTC" if "BTC" in cols else cols[0]
    ref_lp = np.log(np.maximum(close[ref_col].to_numpy(dtype=np.float64), 1e-12))
    for j, c in enumerate(cols):
        if c == ref_col:
            continue
        kf = KalmanPairFilter(delta=1e-4, obs_var=1e-3)
        ap = np.log(np.maximum(close[c].to_numpy(dtype=np.float64), 1e-12))
        hw_c = has_warmup[c].to_numpy(bool)
        for i in range(n_t):
            if hw_c[i] and math.isfinite(ap[i]) and math.isfinite(ref_lp[i]):
                ri, _b, _a = kf.step(ap[i], ref_lp[i])
                kf_res[i, j] = -ri if math.isfinite(ri) else 0.0
    kalman_rv = _roll_z(pd.DataFrame(kf_res, index=idx, columns=cols), win=84)

    delta_ratio = ((buy_v - sell_v) / vol.replace(0.0, np.nan)).fillna(0.0)
    cvd_imbalance = _xs_z(delta_ratio.ewm(span=6, min_periods=2).mean() - delta_ratio.ewm(span=36, min_periods=6).mean(), mask_ok)

    hrs = idx.hour.to_numpy()
    sess_mom_arr = np.zeros((n_t, n_a), dtype=np.float64)
    for hv in (0, 4, 8, 12, 16, 20):
        pos = np.flatnonzero(hrs == hv)
        if len(pos) >= 10:
            sub = pd.DataFrame(rets_np[pos], columns=cols)
            sess_mom_arr[pos] = np.nan_to_num(sub.rolling(28, min_periods=7).mean().shift(1).to_numpy(), nan=0.0)
    session_mom = _xs_z(pd.DataFrame(sess_mom_arr, index=idx, columns=cols), mask_ok)

    w_mic = 24
    vpin_arr, kyle_arr, amih_arr, roll_arr = [np.zeros((n_t, n_a), dtype=np.float64) for _ in range(4)]
    jump_arr = base_sig["jump_exhaustion"].to_numpy(dtype=np.float64)
    for j, c in enumerate(cols):
        b_c = buy_v[c].to_numpy(dtype=np.float64)
        s_c = sell_v[c].to_numpy(dtype=np.float64)
        v_c = vol[c].to_numpy(dtype=np.float64)
        p_c = close[c].to_numpy(dtype=np.float64)
        r_c = rets_np[:, j]
        sv_c = b_c - s_c
        vpin_arr[:, j] = np.nan_to_num(soft_vpin_quantile(b_c, s_c, window=w_mic), nan=0.5)
        for i in range(w_mic, n_t):
            if not math.isfinite(p_c[i]) or p_c[i] <= 0:
                continue
            kl = kyle_lambda(r_c[i - w_mic:i], sv_c[i - w_mic:i])
            am = amihud_illiquidity(r_c[i - w_mic:i], v_c[i - w_mic:i])
            rs = roll_spread(p_c[i - w_mic:i])
            kyle_arr[i, j] = abs(kl) if (kl is not None and math.isfinite(kl)) else 0.0
            amih_arr[i, j] = am if (am is not None and math.isfinite(am)) else 0.0
            roll_arr[i, j] = (rs / p_c[i] * 1e4) if (rs is not None and math.isfinite(rs)) else 0.0

    soft_vpin_q = pd.DataFrame(vpin_arr, index=idx, columns=cols)
    kyle_z = _roll_z(pd.DataFrame(kyle_arr, index=idx, columns=cols), win=168)
    amih_z = _roll_z(pd.DataFrame(amih_arr, index=idx, columns=cols), win=168)
    roll_bps_df = pd.DataFrame(roll_arr, index=idx, columns=cols).clip(0.0, 200.0)
    roll_z_df = _roll_z(roll_bps_df, win=168)
    vol_ratio = (sd_fast / sd_slow).clip(0.2, 4.0).fillna(1.0)
    fund_ewma = fund.ewm(halflife=6.0, min_periods=2).mean()
    fund_abs_ann = (fund_ewma.abs() * 8760.0 * 100.0).clip(0.0, 300.0)
    utc_sin = np.sin(2.0 * math.pi * hrs / 24.0)[:, None] * np.ones((1, n_a))
    utc_cos = np.cos(2.0 * math.pi * hrs / 24.0)[:, None] * np.ones((1, n_a))

    alpha_map = {
        "stat_arb_pca": base_sig["stat_arb_pca"],
        "kalman_rv": kalman_rv,
        "xsec_mom_14d": xsec_mom_14d,
        "xsec_mom_28d": xsec_mom_28d,
        "ts_mom_14d": ts_mom_14d,
        "frac_diff_px": frac_diff_px,
        "cvd_imbalance": cvd_imbalance,
        "funding_basis_rv": base_sig["funding_basis_rv"],
        "vol_adj_carry": base_sig["vol_adj_carry"],
        "session_mom": session_mom,
    }
    XA = np.stack([np.nan_to_num(alpha_map[nm].to_numpy(dtype=np.float64), nan=0.0) for nm in ALPHA_NAMES], axis=2)
    mom_plateau = 0.5 * xsec_mom_14d.to_numpy(dtype=np.float64) + 0.5 * xsec_mom_28d.to_numpy(dtype=np.float64)
    rev_1d = -_xs_z((close.pct_change(6) / (sd_slow * math.sqrt(6))).clip(-4.0, 4.0), mask_ok).to_numpy(dtype=np.float64)
    carry_sig = -_xs_z(fund_ewma, mask_ok).to_numpy(dtype=np.float64)
    fund_bps_72 = fund_ewma.to_numpy(dtype=np.float64) * (HORIZON_BARS * 4.0) * 1e4
    hw_arr = has_warmup.to_numpy(dtype=bool) & np.isfinite(close.to_numpy(dtype=np.float64))

    return {
        "idx": idx,
        "bar_idx": _epoch_bar_idx(idx),
        "cols": cols,
        "XA": XA,
        "mom_plateau": mom_plateau,
        "rev_1d": rev_1d,
        "carry_sig": carry_sig,
        "hw_arr": hw_arr,
        "px_arr": close.to_numpy(dtype=np.float64),
        "rets_np": rets_np,
        "sd_slow": sd_slow.to_numpy(dtype=np.float64),
        "cvd": cvd_imbalance.to_numpy(dtype=np.float64),
        "vpin": soft_vpin_q.to_numpy(dtype=np.float64),
        "kyle_z": kyle_z.to_numpy(dtype=np.float64),
        "amih_z": amih_z.to_numpy(dtype=np.float64),
        "roll_bps": roll_bps_df.to_numpy(dtype=np.float64),
        "roll_z": roll_z_df.to_numpy(dtype=np.float64),
        "jump_abs": np.abs(jump_arr),
        "vol_ratio": vol_ratio.to_numpy(dtype=np.float64),
        "fund_abs_ann": fund_abs_ann.to_numpy(dtype=np.float64),
        "fund_bps_72": fund_bps_72,
        "utc_sin": utc_sin,
        "utc_cos": utc_cos,
    }


def build_ctx_matrix(fb: dict, prim_mat: np.ndarray) -> np.ndarray:
    p_sign = np.sign(prim_mat)
    return np.stack([
        fb["vpin"],
        fb["kyle_z"],
        fb["amih_z"],
        fb["roll_z"],
        fb["jump_abs"],
        fb["vol_ratio"],
        fb["fund_abs_ann"] / 100.0,
        fb["utc_sin"],
        fb["utc_cos"],
        np.abs(prim_mat) * 1e2,
        p_sign * fb["cvd"],
        np.clip(-p_sign * fb["fund_bps_72"] / 50.0, -4.0, 4.0),
    ], axis=2)


def apply_deadband(weights: np.ndarray, band: float = DEADBAND, prev_w: np.ndarray | None = None) -> np.ndarray:
    """Hold same-sign non-zero weights within ``±band``; always execute exits to zero and sign flips."""
    out = np.asarray(weights, dtype=np.float64).copy()
    prev = np.zeros(out.shape[1], dtype=np.float64) if prev_w is None else np.asarray(prev_w, dtype=np.float64).copy()
    for i in range(len(out)):
        row = out[i]
        keep = (row != 0.0) & (np.sign(row) == np.sign(prev)) & (np.abs(row - prev) < band)
        row = np.where(keep, prev, row)
        out[i] = row
        prev = row
    return out


def run_tranche_weights(
    fb: dict,
    prim_mat: np.ndarray,
    sl_i: int,
    end_i: int,
    *,
    meta_scaler: RobustZScaler | None = None,
    meta_clf: HistGradientBoostingClassifier | None = None,
    p_min: float = 0.0,
    use_meta: bool = True,
    k_side: int = 3,
    rebal_bars: int = M2_REBAL_BARS,
    buffer_k: int = 5,
    use_liq: bool = True,
    use_ctx: bool = True,
    target_ann_vol: float | None = BSC_TARGET_VOL,
    gross_mult: float = 1.0,
) -> np.ndarray:
    """Average equally over ALL ``rebal_bars`` epoch-anchored tranches (zero rebalance-timing luck)."""
    n_a = prim_mat.shape[1]
    sn = end_i - sl_i
    if sn <= 0:
        return np.zeros((0, n_a), dtype=np.float64)
    if use_meta and meta_scaler is not None and meta_clf is not None:
        C_sub = build_ctx_matrix(fb, prim_mat)[sl_i:end_i]
        probs = meta_clf.predict_proba(meta_scaler.transform(C_sub.reshape(-1, len(CTX_NAMES))))[:, 1].reshape(sn, n_a)
    else:
        probs = np.ones((sn, n_a), dtype=np.float64)
    p_exit = p_min - 0.12
    bar_idx = fb["bar_idx"]
    px_a, sd_a, rets_np, hw_arr = fb["px_arr"], fb["sd_slow"], fb["rets_np"], fb["hw_arr"]
    vp_a, vr_a, kl_a, am_a, rl_a = fb["vpin"], fb["vol_ratio"], fb["kyle_z"], fb["amih_z"], fb["roll_bps"]

    W_sum = np.zeros((sn, n_a), dtype=np.float64)
    for ph in range(rebal_bars):
        Wp = np.zeros((sn, n_a), dtype=np.float64)
        cur_side: dict[int, int] = {}
        entry_px: dict[int, float] = {}
        for li in range(sn):
            gi = sl_i + li
            for c in list(cur_side):
                s = cur_side[c]
                if not hw_arr[gi, c]:
                    del cur_side[c]; entry_px.pop(c, None); continue
                sh = max(0.02, (sd_a[gi, c] if math.isfinite(sd_a[gi, c]) else 0.02) * math.sqrt(HORIZON_BARS))
                if entry_px[c] > 0 and s * (px_a[gi, c] - entry_px[c]) / entry_px[c] <= -2.5 * sh:
                    del cur_side[c]; entry_px.pop(c, None); continue
                if use_ctx:
                    if vp_a[gi, c] > 0.92 and vr_a[gi, c] > 1.8 and math.isfinite(rets_np[gi, c]) and s * rets_np[gi, c] < -0.02:
                        del cur_side[c]; entry_px.pop(c, None); continue
                    if use_meta and probs[li, c] < p_exit:
                        del cur_side[c]; entry_px.pop(c, None); continue
            if int(bar_idx[gi]) % rebal_bars == ph:
                oi = np.flatnonzero(hw_arr[gi] & np.isfinite(prim_mat[gi]))
                if len(oi) < 2 * k_side:
                    cur_side.clear(); entry_px.clear()
                else:
                    od = oi[np.argsort(prim_mat[gi, oi])]
                    nok = len(od)
                    rh = {int(c): nok - 1 - p for p, c in enumerate(od)}
                    rl = {int(c): p for p, c in enumerate(od)}
                    for c in list(cur_side):
                        if (cur_side[c] > 0 and rh.get(c, 999) >= buffer_k) or (cur_side[c] < 0 and rl.get(c, 999) >= buffer_k):
                            del cur_side[c]; entry_px.pop(c, None)
                    nl = sum(1 for s in cur_side.values() if s > 0)
                    for c in od[::-1]:
                        ci = int(c)
                        if nl >= k_side:
                            break
                        if ci in cur_side or (use_meta and probs[li, ci] < p_min) or (use_ctx and rl_a[gi, ci] > 120.0):
                            continue
                        cur_side[ci] = 1; entry_px[ci] = px_a[gi, ci]; nl += 1
                    ns = sum(1 for s in cur_side.values() if s < 0)
                    for c in od:
                        ci = int(c)
                        if ns >= k_side:
                            break
                        if ci in cur_side or (use_meta and probs[li, ci] < p_min) or (use_ctx and rl_a[gi, ci] > 120.0):
                            continue
                        cur_side[ci] = -1; entry_px[ci] = px_a[gi, ci]; ns += 1
            for grp, sgn in (([c for c, s in cur_side.items() if s > 0], 1.0), ([c for c, s in cur_side.items() if s < 0], -1.0)):
                if not grp:
                    continue
                rws = [1.0 / (1.0 + 0.35 * min(max(0.0, 0.5 * kl_a[gi, c] + 0.5 * am_a[gi, c]), 3.0)) if use_liq else 1.0 for c in grp]
                tot = sum(rws)
                for c, rw in zip(grp, rws):
                    Wp[li, c] = sgn * (0.5 * (rw / max(tot, 1e-9)))

        if target_ann_vol is not None:
            p_r = np.sum(np.vstack([np.zeros((1, n_a)), Wp[:-1]]) * np.nan_to_num(rets_np[sl_i:end_i], nan=0.0), axis=1)
            rv = pd.Series(p_r).rolling(180, min_periods=30).std(ddof=0).shift(1).to_numpy() * math.sqrt(6.0 * 365.0)
            sv = np.where(np.isfinite(rv) & (rv > 0.02), np.clip(target_ann_vol / np.maximum(rv, 0.02), 0.25, 1.50), 1.0)
            W_sum += np.clip(Wp * sv[:, None], -MAX_ASSET_W, MAX_ASSET_W)
        else:
            W_sum += Wp
    return (W_sum / float(rebal_bars)) * float(gross_mult)


def _fit_meta_clf(
    fb: dict,
    prim_mat: np.ndarray,
    raw_fwd: np.ndarray,
    end_i: int,
) -> tuple[RobustZScaler, HistGradientBoostingClassifier, float]:
    n_a = prim_mat.shape[1]
    C_all = build_ctx_matrix(fb, prim_mat)
    p_sign = np.sign(prim_mat)
    y_bin = ((p_sign * raw_fwd - 0.0013 - (p_sign * fb["fund_bps_72"] * 1e-4)) > 0.0).astype(int)
    rank_ok = np.zeros((end_i, n_a), dtype=bool)
    hw_arr = fb["hw_arr"]
    for i in range(end_i):
        oi = np.flatnonzero(hw_arr[i] & np.isfinite(prim_mat[i]))
        if len(oi) >= 6:
            od = oi[np.argsort(prim_mat[i, oi])]
            rank_ok[i, od[:4]] = True
            rank_ok[i, od[-4:]] = True
    mk = rank_ok & np.isfinite(raw_fwd[:end_i])
    Xm = C_all[:end_i][mk]
    ym = y_bin[:end_i][mk]
    sc_m = RobustZScaler(clip=4.0).fit(Xm)
    Zm = sc_m.transform(Xm)
    clf = HistGradientBoostingClassifier(
        max_depth=3, max_iter=120, learning_rate=0.05,
        min_samples_leaf=min(200, max(10, len(ym) // 10)),
        l2_regularization=50.0, random_state=42,
    ).fit(Zm, ym)
    probs = clf.predict_proba(Zm)[:, 1]
    p_min = float(np.clip(np.quantile(probs, 0.35), 0.45, 0.62))
    return sc_m, clf, p_min


@dataclass
class HLV3EnsembleModel:
    assets: list[str]
    d_star: float
    ridge_scaler: RobustZScaler
    ridge_coef: np.ndarray
    meta_scaler: RobustZScaler
    meta_clf: HistGradientBoostingClassifier
    p_min: float
    family: str = ENSEMBLE_FAMILY
    horizon_bars: int = HORIZON_BARS
    bar_minutes: int = BM_MIN
    deadband: float = DEADBAND
    bsc_target_vol: float | None = BSC_TARGET_VOL
    gross_mult: float = GROSS_MULT
    max_asset_w: float = MAX_ASSET_W
    deployable: bool = False
    reason: str = ""
    metrics: dict = field(default_factory=dict)

    def predict_target_weights(
        self,
        panel: pd.DataFrame,
        *,
        prev_w: dict[str, float] | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Return ``(target_weights, bar_sigma_72h)`` for the latest bar using exact ``e5050_tranche_15x`` math."""
        mats, has_warmup = build_expanding_matrices(panel, warmup_bars=WARMUP_BARS, min_assets_start=4)
        fb = build_feature_bundle(mats, has_warmup, self.d_star)
        cols = list(fb["cols"])
        n_t, n_a = fb["px_arr"].shape
        prim_m2 = (self.ridge_scaler.transform(fb["XA"].reshape(-1, len(ALPHA_NAMES))) @ self.ridge_coef).reshape(n_t, n_a)
        sl_i = max(0, n_t - 420)  # ~70d window for tranche hysteresis convergence
        w2 = run_tranche_weights(
            fb, prim_m2, sl_i, n_t,
            meta_scaler=self.meta_scaler, meta_clf=self.meta_clf, p_min=self.p_min,
            use_meta=True, k_side=3, rebal_bars=M2_REBAL_BARS, buffer_k=5,
            use_liq=True, use_ctx=True, target_ann_vol=self.bsc_target_vol, gross_mult=self.gross_mult,
        )
        w4 = run_tranche_weights(
            fb, fb["mom_plateau"], sl_i, n_t,
            use_meta=False, k_side=2, rebal_bars=M4_REBAL_BARS, buffer_k=4,
            use_liq=False, use_ctx=False, target_ann_vol=self.bsc_target_vol, gross_mult=self.gross_mult,
        )
        blend = 0.5 * w2 + 0.5 * w4
        prev_vec = np.array([float((prev_w or {}).get(c, 0.0)) for c in cols], dtype=np.float64)
        final_row = apply_deadband(blend[-1:], band=self.deadband, prev_w=prev_vec)[0]
        weights = {cols[j]: float(final_row[j]) for j in range(n_a)}
        sigmas = {}
        for j, c in enumerate(cols):
            s = fb["sd_slow"][-1, j]
            sigmas[c] = max(0.02, (float(s) if math.isfinite(s) else 0.02) * math.sqrt(self.horizon_bars))
        return weights, sigmas


def _seg_sharpe_from_w(close, vol, fund, W_full, idx, cols, indices) -> float:
    from .alpha import _contiguous_segments
    dr: list[float] = []
    for seg in _contiguous_segments(indices):
        rep = replay_portfolio(
            close.iloc[seg], vol.iloc[seg], fund.iloc[seg],
            pd.DataFrame(W_full[seg], index=idx[seg], columns=cols),
            capital_usd=config.HL_CAPITAL_USD, latency_bars=1,
        )
        dr.extend(rep.daily_returns)
    if len(dr) < 5:
        return 0.0
    a = np.asarray(dr, dtype=np.float64)
    sd = float(a.std(ddof=1))
    return float((a.mean() / sd) * math.sqrt(365.0)) if sd > 1e-12 else 0.0


def train_and_validate_ensemble(
    *,
    panel: pd.DataFrame | None = None,
    assets: list[str] | None = None,
    holdout_days: int = 180,
    save_artifact: bool = True,
    persist_trials: bool = True,
) -> dict:
    """Train and validate phase-invariant ``e5050_tranche_db3`` (``hl-v2-5``) with strict blind holdout isolation."""
    df = load_max_history_panel(assets=assets) if panel is None else panel
    mats, has_warmup = build_expanding_matrices(df, warmup_bars=WARMUP_BARS)
    close, vol, fund = mats["close"], mats["vol"], mats["funding"]
    idx, cols = close.index, close.columns
    n_t, n_a = close.shape

    cutoff_ts = idx[-1] - pd.Timedelta(days=int(holdout_days))
    n_dev = int((idx < cutoff_ts).sum())
    if n_dev < 160 or (n_t - n_dev) < 40:
        n_dev = max(120, int(n_t * 0.75))
    half_dev = max(80, n_dev // 2)
    cut_oos = min(n_dev - 10, half_dev + HORIZON_BARS + 2)

    ref_col = "BTC" if "BTC" in cols else cols[0]
    ref_log_tr = np.log(np.maximum(close[ref_col].iloc[:half_dev].dropna().to_numpy(dtype=np.float64), 1e-12))
    d_star = float(max(0.2, min(0.9, select_min_d_adf(ref_log_tr)))) if len(ref_log_tr) >= 120 else 0.4
    fb = build_feature_bundle(mats, has_warmup, d_star)
    hw_arr = fb["hw_arr"]

    raw_fwd = (close.shift(-HORIZON_BARS - 1) / close.shift(-1) - 1.0).to_numpy(dtype=np.float64)
    raw_fwd = np.where(np.isfinite(raw_fwd) & hw_arr, np.clip(raw_fwd, -0.40, 0.40), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rm = np.nanmean(raw_fwd, axis=1, keepdims=True)
    y_cs = raw_fwd - np.where(np.isfinite(rm), rm, 0.0)

    # First-half fit for strictly OOS dev evaluation (~3.2y)
    ok_h = np.isfinite(y_cs[:half_dev].reshape(-1)) & hw_arr[:half_dev].reshape(-1)
    sc_rh, coef_rh, _ = _fit_orthogonal_ridge(fb["XA"][:half_dev].reshape(-1, len(ALPHA_NAMES))[ok_h], y_cs[:half_dev].reshape(-1)[ok_h], ridge_lambda=1.0)
    prim_h = (sc_rh.transform(fb["XA"].reshape(-1, len(ALPHA_NAMES))) @ coef_rh).reshape(n_t, n_a)
    sc_mh, clf_mh, pmin_mh = _fit_meta_clf(fb, prim_h, raw_fwd, half_dev)

    # Full-dev (< cutoff_ts) fit for frozen blind holdout + live deployment
    ok_d = np.isfinite(y_cs[:n_dev].reshape(-1)) & hw_arr[:n_dev].reshape(-1)
    sc_rd, coef_rd, _ = _fit_orthogonal_ridge(fb["XA"][:n_dev].reshape(-1, len(ALPHA_NAMES))[ok_d], y_cs[:n_dev].reshape(-1)[ok_d], ridge_lambda=1.0)
    prim_d = (sc_rd.transform(fb["XA"].reshape(-1, len(ALPHA_NAMES))) @ coef_rd).reshape(n_t, n_a)
    sc_md, clf_md, pmin_md = _fit_meta_clf(fb, prim_d, raw_fwd, n_dev)

    # Phase-invariant overlapping-tranche components (NO BSC vol throttle, 1.5x gross!)
    w2_d = run_tranche_weights(fb, prim_h, cut_oos, n_dev, meta_scaler=sc_mh, meta_clf=clf_mh, p_min=pmin_mh, use_meta=True, k_side=3, rebal_bars=M2_REBAL_BARS, buffer_k=5, use_liq=True, use_ctx=True, target_ann_vol=BSC_TARGET_VOL, gross_mult=GROSS_MULT)
    w4_d = run_tranche_weights(fb, fb["mom_plateau"], cut_oos, n_dev, use_meta=False, k_side=2, rebal_bars=M4_REBAL_BARS, buffer_k=4, use_liq=False, use_ctx=False, target_ann_vol=BSC_TARGET_VOL, gross_mult=GROSS_MULT)
    wdb_d = apply_deadband(0.5 * w2_d + 0.5 * w4_d, band=DEADBAND)
    wrev_d = apply_deadband(run_tranche_weights(fb, fb["rev_1d"], cut_oos, n_dev, use_meta=False, k_side=2, rebal_bars=M4_REBAL_BARS, buffer_k=4, use_liq=False, use_ctx=False, target_ann_vol=BSC_TARGET_VOL, gross_mult=GROSS_MULT), band=DEADBAND)
    wcar_d = apply_deadband(run_tranche_weights(fb, fb["carry_sig"], cut_oos, n_dev, use_meta=False, k_side=2, rebal_bars=M4_REBAL_BARS, buffer_k=4, use_liq=False, use_ctx=False, target_ann_vol=BSC_TARGET_VOL, gross_mult=GROSS_MULT), band=DEADBAND)

    w2_h = run_tranche_weights(fb, prim_d, n_dev, n_t, meta_scaler=sc_md, meta_clf=clf_md, p_min=pmin_md, use_meta=True, k_side=3, rebal_bars=M2_REBAL_BARS, buffer_k=5, use_liq=True, use_ctx=True, target_ann_vol=BSC_TARGET_VOL, gross_mult=GROSS_MULT)
    w4_h = run_tranche_weights(fb, fb["mom_plateau"], n_dev, n_t, use_meta=False, k_side=2, rebal_bars=M4_REBAL_BARS, buffer_k=4, use_liq=False, use_ctx=False, target_ann_vol=BSC_TARGET_VOL, gross_mult=GROSS_MULT)
    wdb_h = apply_deadband(0.5 * w2_h + 0.5 * w4_h, band=DEADBAND)

    cand_names = ("M2_tranche6", "M4_tranche12", ENSEMBLE_FAMILY, "rev_1d_t12", "carry_t12")
    cand_dev = (w2_d, w4_d, wdb_d, wrev_d, wcar_d)
    best_idx = 2

    c_d, v_d, f_d = close.iloc[cut_oos:n_dev], vol.iloc[cut_oos:n_dev], fund.iloc[cut_oos:n_dev]
    c_h, v_h, f_h = close.iloc[n_dev:n_t], vol.iloc[n_dev:n_t], fund.iloc[n_dev:n_t]
    dev_reps = [
        replay_portfolio(c_d, v_d, f_d, pd.DataFrame(w, index=c_d.index, columns=cols), capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
        for w in cand_dev
    ]
    min_d = min((len(r.daily_returns) for r in dev_reps), default=0)
    R_mat = np.column_stack([np.asarray(r.daily_returns[-min_d:], dtype=np.float64) for r in dev_reps]) if min_d >= 5 else np.zeros((0, len(cand_names)))
    neff = effective_trial_count(R_mat) if R_mat.size else float(len(cand_names))
    spa_p = hansen_spa_pvalue(R_mat) if R_mat.size else 1.0
    rw_surv = romano_wolf_stepdown(R_mat) if R_mat.size else []

    # Purged CPCV PBO across the 5 distinct/ablation candidates on dev_oos window (strictly < cutoff_ts)
    ts_oos = np.array([t.timestamp() for t in c_d.index], dtype=np.float64)
    splits = purged_cpcv_splits(ts_oos, ts_oos + (HORIZON_BARS + 2) * BAR_S, n_groups=6, n_test_groups=2, embargo_s=(HORIZON_BARS + 2) * BAR_S)
    if splits:
        is_m = np.zeros((len(splits), len(cand_names)), dtype=np.float64)
        oos_m = np.zeros((len(splits), len(cand_names)), dtype=np.float64)
        for j, w_j in enumerate(cand_dev):
            for si, (tr, va) in enumerate(splits):
                is_m[si, j] = _seg_sharpe_from_w(c_d, v_d, f_d, w_j, c_d.index, cols, tr)
                oos_m[si, j] = _seg_sharpe_from_w(c_d, v_d, f_d, w_j, c_d.index, cols, va)
        pbo_val = float(compute_pbo(is_m, oos_m)["pbo"])
    else:
        pbo_val = 0.5

    r_dev = dev_reps[best_idx]
    w_best_d_df = pd.DataFrame(wdb_d, index=c_d.index, columns=cols)
    w_best_h_df = pd.DataFrame(wdb_h, index=c_h.index, columns=cols)
    r_dev_2x = replay_portfolio(c_d, v_d, f_d, w_best_d_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=2, friction_mult=2.0)
    r_dev_mk = replay_portfolio(c_d, v_d, f_d, w_best_d_df, capital_usd=config.HL_CAPITAL_USD, adv_sel_bps=1.5, latency_bars=1, use_maker=True)
    r_hld = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
    r_hld_2x = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=2, friction_mult=2.0)
    r_hld_mk = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, adv_sel_bps=1.5, latency_bars=1, use_maker=True)

    r_m2_h = replay_portfolio(c_h, v_h, f_h, pd.DataFrame(w2_h, index=c_h.index, columns=cols), capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
    r_m4_h = replay_portfolio(c_h, v_h, f_h, pd.DataFrame(w4_h, index=c_h.index, columns=cols), capital_usd=config.HL_CAPITAL_USD, latency_bars=1)

    sr = psr_dsr(np.asarray(r_dev.daily_returns, dtype=np.float64), n_eff=neff)
    nw_t, nw_p = newey_west_tstat(np.asarray(r_dev.daily_returns, dtype=np.float64))
    boot_mu, boot_lo, boot_hi = stationary_bootstrap_ci(np.asarray(r_dev.daily_returns, dtype=np.float64))

    # Strict unrelaxed Go/No-Go gate (must clear dev statistical suite AND blind holdout!)
    fails = []
    if r_dev.n_days < 30:
        fails.append(f"n_days {r_dev.n_days} < 30")
    if r_dev.n_trades < 30:
        fails.append(f"n_trades {r_dev.n_trades} < 30")
    if r_dev.net_pnl_usd <= 0:
        fails.append(f"dev OOS PnL ${r_dev.net_pnl_usd:.2f} <= 0")
    if r_dev_2x.net_pnl_usd <= 0:
        fails.append(f"dev 2x-friction PnL ${r_dev_2x.net_pnl_usd:.2f} <= 0")
    if r_dev.sharpe <= 0:
        fails.append(f"dev Sharpe {r_dev.sharpe:.2f} <= 0")
    if sr["psr"] < 0.90:
        fails.append(f"PSR {sr['psr']:.3f} < 0.90")
    if sr["dsr"] < 0.90:
        fails.append(f"DSR {sr['dsr']:.3f} < 0.90")
    if spa_p > 0.05:
        fails.append(f"SPA p={spa_p:.3f} > 0.05")
    if boot_lo <= 0:
        fails.append(f"bootstrap CI lower {boot_lo:.6f} <= 0")
    if best_idx not in rw_surv:
        fails.append("did not survive Romano-Wolf FWER 5%")
    if pbo_val >= 0.50:
        fails.append(f"PBO {pbo_val:.2f} >= 0.50")
    if r_hld.net_pnl_usd <= 0:
        fails.append(f"blind {holdout_days}d PnL ${r_hld.net_pnl_usd:.2f} <= 0")
    if r_hld_2x.net_pnl_usd <= 0:
        fails.append(f"blind {holdout_days}d 2x-friction PnL ${r_hld_2x.net_pnl_usd:.2f} <= 0")

    deployable = len(fails) == 0
    reason = f"passed all {ENSEMBLE_FAMILY} dev + blind {holdout_days}d gates" if deployable else "; ".join(fails)

    w_dx = w_best_d_df.shift(1).fillna(0.0)
    pr_d = (w_dx * c_d.pct_change().fillna(0.0)).sum(axis=1)
    yrs = {str(yr): round(float(((1.0 + g).prod() - 1.0) * 100.0), 1) for yr, g in pr_d.groupby(pr_d.index.year)}
    w_hx = w_best_h_df.shift(1).fillna(0.0)
    hr = c_h.pct_change().fillna(0.0)
    pr_h = (w_hx * hr).sum(axis=1)
    btc_col = "BTC" if "BTC" in cols else cols[0]
    btc_beta = float(np.cov(pr_h, hr[btc_col])[0, 1] / max(np.var(hr[btc_col]), 1e-12)) if pr_h.std() > 1e-12 else 0.0

    metrics = {
        "family": ENSEMBLE_FAMILY,
        "assets": list(cols),
        "n_bars": n_t,
        "n_dev_bars": n_dev,
        "holdout_days": holdout_days,
        "resample_rule": "4h",
        "bar_minutes": BM_MIN,
        "m2_rebal_bars": M2_REBAL_BARS,
        "m4_rebal_bars": M4_REBAL_BARS,
        "horizon_bars": HORIZON_BARS,
        "d_star": round(d_star, 2),
        "p_min": round(pmin_md, 3),
        "deadband": DEADBAND,
        "bsc_target_vol": BSC_TARGET_VOL,
        "gross_mult": GROSS_MULT,
        "max_asset_w": MAX_ASSET_W,
        "signal_coefs": {nm: round(float(coef_rd[k]) * 1e4, 4) for k, nm in enumerate(ALPHA_NAMES)},
        "neff": round(neff, 2),
        "n_trials": len(cand_names),
        "pbo": round(pbo_val, 4),
        "psr": round(float(sr["psr"]), 4),
        "dsr": round(float(sr["dsr"]), 4),
        "spa_p": round(spa_p, 4),
        "rw_survivors": rw_surv,
        "newey_west_t": round(nw_t, 3),
        "newey_west_p": round(nw_p, 4),
        "boot_mean": round(boot_mu, 6),
        "boot_ci_lo": round(boot_lo, 6),
        "boot_ci_hi": round(boot_hi, 6),
        "dev_n_days": r_dev.n_days,
        "dev_n_trades": r_dev.n_trades,
        "net_pnl_usd": round(r_dev.net_pnl_usd, 2),
        "double_fric_pnl_usd": round(r_dev_2x.net_pnl_usd, 2),
        "maker_net_pnl_usd": round(r_dev_mk.net_pnl_usd, 2),
        "dev_mean_bps": round(r_dev.mean_bps, 2),
        "sharpe": round(r_dev.sharpe, 3),
        "sortino": round(r_dev.sortino, 3),
        "max_dd_pct": round(r_dev.max_dd_pct, 2),
        "fee_usd": round(r_dev.fee_usd, 2),
        "funding_usd": round(r_dev.funding_usd, 2),
        "impact_usd": round(r_dev.impact_usd, 2),
        "yearly_price_pct": yrs,
        "components_blind_pnl_usd": {
            "m2_tranche6": round(r_m2_h.net_pnl_usd, 2),
            "m4_tranche12": round(r_m4_h.net_pnl_usd, 2),
        },
        "blind_holdout": {
            "n_days": r_hld.n_days,
            "n_trades": r_hld.n_trades,
            "net_pnl_usd": round(r_hld.net_pnl_usd, 2),
            "double_fric_pnl_usd": round(r_hld_2x.net_pnl_usd, 2),
            "maker_net_pnl_usd": round(r_hld_mk.net_pnl_usd, 2),
            "mean_bps": round(r_hld.mean_bps, 2),
            "sharpe": round(r_hld.sharpe, 3),
            "max_dd_pct": round(r_hld.max_dd_pct, 2),
            "fee_usd": round(r_hld.fee_usd, 2),
            "funding_usd": round(r_hld.funding_usd, 2),
            "impact_usd": round(r_hld.impact_usd, 2),
            "btc_beta": round(btc_beta, 3),
        },
        "data_version": DATA_VERSION,
        "gate_fingerprint": GATE_FINGERPRINT,
        "deployable": deployable,
        "reason": reason,
    }

    if persist_trials:
        with transaction() as conn:
            for j, nm in enumerate(cand_names):
                rj = dev_reps[j]
                srj = psr_dsr(np.asarray(rj.daily_returns, dtype=np.float64), n_eff=neff)
                _, loj, _ = stationary_bootstrap_ci(np.asarray(rj.daily_returns, dtype=np.float64), n_boot=200)
                record_trial(
                    conn, family=nm,
                    params={"d_star": d_star, "m2_rebal_bars": M2_REBAL_BARS, "m4_rebal_bars": M4_REBAL_BARS, "deadband": DEADBAND if j in (2, 3, 4) else 0.0, "holdout_days": holdout_days, "bsc_target_vol": BSC_TARGET_VOL},
                    res=rj, psr=srj["psr"], dsr=srj["dsr"], pbo=pbo_val, spa_p=spa_p,
                    boot_ci_lo=loj, double_fric_bps=r_dev_2x.mean_bps if j == best_idx else 0.0,
                    neff=neff, promoted=(j == best_idx and deployable),
                    reason=reason if j == best_idx else "evaluated in e5050_tranche_db3 audit",
                )

    model = HLV3EnsembleModel(
        assets=list(cols), d_star=d_star,
        ridge_scaler=sc_rd, ridge_coef=coef_rd,
        meta_scaler=sc_md, meta_clf=clf_md, p_min=pmin_md,
        family=ENSEMBLE_FAMILY,
        deadband=DEADBAND,
        bsc_target_vol=BSC_TARGET_VOL,
        gross_mult=GROSS_MULT,
        max_asset_w=MAX_ASSET_W,
        deployable=deployable, reason=reason, metrics=metrics,
    )

    model_id = None
    path = None
    if save_artifact:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        path = MODEL_DIR / f"{ENSEMBLE_FAMILY}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.joblib"
        joblib.dump(model, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with transaction() as conn:
            row = conn.execute(
                """INSERT INTO hl_models (family, artifact_path, sha256, data_version, gate_fingerprint, deployable, reason, metrics)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                (ENSEMBLE_FAMILY, str(path), sha, DATA_VERSION, GATE_FINGERPRINT, deployable, reason, json.dumps(metrics)),
            ).fetchone()
            model_id = int(row["id"])
    return {"model_id": model_id, "path": str(path) if path else None, "deployable": deployable, "reason": reason, "metrics": metrics}


def load_latest_ensemble(*, require_deployable: bool = True) -> tuple[int, HLV3EnsembleModel] | None:
    from ..db.queries import q
    sql = ("SELECT id, artifact_path, deployable FROM hl_models WHERE family = %s AND data_version = %s AND gate_fingerprint = %s "
           + ("AND deployable = true " if require_deployable else "")
           + "ORDER BY id DESC LIMIT 10")
    for r in q(sql, (ENSEMBLE_FAMILY, DATA_VERSION, GATE_FINGERPRINT)):
        p = Path(r["artifact_path"] or "")
        if p.is_file():
            try:
                m = joblib.load(p)
                if isinstance(m, HLV3EnsembleModel):
                    return int(r["id"]), m
            except Exception as e:
                log.warning("failed to load hl_model #%s: %s", r["id"], e)
    return None
