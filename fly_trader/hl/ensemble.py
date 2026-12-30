"""Hyperliquid v2.1 / ``hl-v2-8`` Causal Adaptive 3-Sleeve Portfolio (``adapt_full3s_kelly``).

Single shared source of truth for validation (purged 30d rolling walk-forward, CPCV/PBO/SPA/RW/DSR/bootstrap/
2x-friction/blind-180d) AND live ``hl_engine`` inference (zero backtest-vs-live divergence):

  1. **Recency-Weighted Rolling Purged Refits (``M2_rw``):** Every 30d (180 4h bars) with a 20-bar purge gap,
     refit the 14-signal weighted Ridge (10 perp/RV/flow + 4 real OHLC signals) + 14-feature
     ``HistGradientBoostingClassifier`` meta-labeler using 180d exponential recency decay (``0.5 ** (age / 1080)``).
  2. **Causal Dynamic Sleeve Weighting + Cash Abstention:** Score 3 epoch-anchored unit-gross tranche sleeves on
     strictly lagged realized NET bar returns (after ~7 bps one-way taker/spread/impact + exact UTC hourly funding,
     30d EWMA half-life, updated daily):
       - ``M2_rw``: 14-signal recency-weighted Ridge + ``HistGBC`` (6 staggered 24h tranches)
       - ``M4``: Zero-ML ``14d + 28d`` xsec momentum plateau (12 staggered 48h tranches)
       - ``M3``: Zero-ML ``3d`` fast xsec trend (6 staggered 24h tranches)
     Positive-Sharpe weights shrink smoothly to ``CASH`` when best trailing annualized net Sharpe < 0.50.
  3. **OOD & Correlation-Stress Smooth Throttling:** Throttle ``M2_rw`` smoothly via RMS standardized feature
     distance vs the refit fold (``ood_q`` 75th->100th pct ramps ``1.0 -> 0.30``), and throttle risk exposure
     smoothly during high-correlation / low-dispersion chop (``corr_q > 75%`` & ``disp_q < 50%``).
  4. **Venue-Scale-Invariant Flow & OHLC Signals:** Uses ``signed_delta_ratio(buy, sell)`` and
     ``relative_volume_norm(vol)`` so cross-venue volume discontinuities (Binance -> Hyperliquid) never distort
     CVD, Kyle lambda, Amihud illiquidity, or VPIN.
  5. **Horizon-Matched Half-Kelly Sizing:** Combines ``M2_rw`` 72h Ridge return forecasts with equilibrium-implied
     expected 72h returns from ``M4`` and ``M3`` (minus exact 72h funding carry), passed through shared
     Ledoit-Wolf + downside-tail stress ``blended_covariance`` and ``fractional_kelly_weights`` (default ``0.50x``
     half-Kelly, daily 99% CVaR cap, BTC beta cap, single-asset cap, gross leverage cap).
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
from sklearn.linear_model import Ridge

from .. import config
from ..db.connection import transaction
from . import DATA_VERSION, GATE_FINGERPRINT
from .alpha import MODEL_DIR, compute_signal_panels, cumulative_neff_with_trials, load_verified_hl_artifact, save_hl_artifact
from .features import (
    KalmanPairFilter,
    RobustZScaler,
    amihud_illiquidity,
    atr,
    candle_anatomy,
    donchian_pos,
    frac_diff,
    garman_klass_vol,
    kyle_lambda,
    relative_volume_norm,
    roll_spread,
    rolling_vwap_z,
    rsi,
    select_min_d_adf,
    signed_delta_ratio,
    soft_vpin_quantile,
)
from .recorder import load_max_history_panel
from .risk import blended_covariance, fractional_kelly_weights, neutralize_portfolio_betas, portfolio_risk_metrics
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

ENSEMBLE_FAMILY = "adapt_full3s_kelly"
BM_MIN = 240
BAR_S = float(BM_MIN * 60)
BARS_PER_DAY = 1440.0 / float(BM_MIN)
WARMUP_BARS = 84            # 14d listing warmup before any coin may enter ranking
HORIZON_BARS = 18           # 72h forward horizon on 4h bars
HORIZON_DAYS = float(HORIZON_BARS) / BARS_PER_DAY  # 3.0 days
M2_REBAL_BARS = 6           # 6 overlapping 24h tranches
M4_REBAL_BARS = 12          # 12 overlapping 48h tranches
M3_REBAL_BARS = 6           # 6 overlapping 24h tranches
REFIT_EVERY_BARS = 180      # 30 days on 4h bars
DECAY_HALF_LIFE_BARS = 1080 # 180 days exponential recency half-life
PURGE_BARS = HORIZON_BARS + 2
ALLOC_HL_BARS = 180         # 30 days EWMA half-life for trailing net sleeve scoring
ALLOC_EVERY_BARS = 6        # update sleeve weights & risk covariance once per UTC day
COV_WINDOW_BARS = 180       # 30d trailing window for Ledoit-Wolf + tail-stress covariance
RANK_WIN_BARS = 1080        # 180 days causal percentile-rank window
RANK_MIN_P = 180            # 30 days min history before pct-rank deviates from 0.5
EST_COST_ONE_WAY = 0.00070  # taker (4.5) + half-spread (1.0) + typical impact (1.5) bps
PRIOR_HAIRCUT = 0.74        # conservative OOS forecast shrinkage for Ridge predictions
UNIT_GROSS = 1.0            # sleeves are unit-gross; Kelly sizing sets portfolio leverage
DEADBAND = 0.04             # 4% NAV same-sign rebalance deadband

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
    "donchian_14d",
    "rsi_z_4h",
    "vwap_z_72h",
    "candle_pressure",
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
    "gk_vol_ratio",
    "atr_pct",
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
    """Pivot a 4h OHLCV panel preserving late-listed assets and computing causal ``has_warmup`` listing masks."""
    if panel.empty:
        raise RuntimeError("empty max-history panel; run `fly-trader hl-backfill-max` first")
    work = panel.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    close = work.pivot_table(index="ts", columns="asset", values="close", aggfunc="last").sort_index()
    open_ = work.pivot_table(index="ts", columns="asset", values="open", aggfunc="first").reindex_like(close).fillna(close) if "open" in work.columns else close.copy()
    high = work.pivot_table(index="ts", columns="asset", values="high", aggfunc="max").reindex_like(close).fillna(close) if "high" in work.columns else close.copy()
    low = work.pivot_table(index="ts", columns="asset", values="low", aggfunc="min").reindex_like(close).fillna(close) if "low" in work.columns else close.copy()
    vol = work.pivot_table(index="ts", columns="asset", values="vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    if "buy_vol_usd" in work.columns:
        buy_v = work.pivot_table(index="ts", columns="asset", values="buy_vol_usd", aggfunc=lambda s: s.sum(min_count=1)).reindex_like(close)
    else:
        buy_v = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    if "sell_vol_usd" in work.columns:
        sell_v = work.pivot_table(index="ts", columns="asset", values="sell_vol_usd", aggfunc=lambda s: s.sum(min_count=1)).reindex_like(close)
    else:
        sell_v = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    fund = work.pivot_table(index="ts", columns="asset", values="funding_1h", aggfunc="mean").reindex_like(close).ffill().fillna(0.0)
    prem = work.pivot_table(index="ts", columns="asset", values="premium_bps", aggfunc="mean").reindex_like(close).ffill().fillna(0.0)

    has_warmup = (close.notna().cumsum() >= warmup_bars) & close.notna()
    need = min(min_assets_start, max(2, close.shape[1]))
    valid_rows = np.flatnonzero(has_warmup.sum(axis=1).to_numpy() >= need)
    if len(valid_rows) == 0:
        raise RuntimeError(f"insufficient warm-up rows (need >= {warmup_bars} bars on >= {need} assets)")
    s0 = int(valid_rows[0])
    mats = {
        "open": open_.iloc[s0:],
        "high": high.iloc[s0:],
        "low": low.iloc[s0:],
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
    """Compute all 14 causal alpha signals (incl. 4 OHLC), 14 context indicators, scale-invariant flow & epoch idx."""
    close, vol, buy_v, sell_v, fund, prem = (
        mats["close"], mats["vol"], mats["buy_vol"], mats["sell_vol"], mats["funding"], mats["premium"]
    )
    open_ = mats.get("open", close)
    high = mats.get("high", close)
    low = mats.get("low", close)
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

    m3 = (close.pct_change(18) / (sd_slow * math.sqrt(18))).clip(-4.0, 4.0)
    m14 = (close.pct_change(84) / (sd_slow * math.sqrt(84))).clip(-4.0, 4.0)
    m28 = (close.pct_change(168) / (sd_slow * math.sqrt(168))).clip(-4.0, 4.0)
    xsec_mom_3d = _xs_z(m3, mask_ok)
    xsec_mom_14d = _xs_z(m14, mask_ok)
    xsec_mom_28d = _xs_z(m28, mask_ok)
    ts_mom_14d = m14.fillna(0.0)

    # Real OHLC day-trader signals on 4h candles (strictly causal)
    atr_14 = atr(high, low, close, period=14)
    atr_pct = ((atr_14 / close.replace(0.0, np.nan)) * 100.0).clip(0.0, 40.0).fillna(2.0)
    donch_14d = _xs_z(donchian_pos(high, low, close, window=84) - 0.5, mask_ok)
    rsi_z_4h = _xs_z((rsi(close, period=14) - 50.0) / 25.0, mask_ok)
    vwap_z_72h = rolling_vwap_z(high, low, close, vol, atr_14, window=18).clip(-4.0, 4.0).fillna(0.0)
    body_r, upper_w, lower_w, _c_loc = candle_anatomy(open_, high, low, close)
    press_raw = (body_r + (lower_w - upper_w)).ewm(span=6, min_periods=2).mean()
    candle_pressure = _xs_z(press_raw, mask_ok)
    gk_fast = garman_klass_vol(open_, high, low, close, window=18)
    gk_slow = garman_klass_vol(open_, high, low, close, window=84).replace(0.0, np.nan)
    gk_vol_ratio = (gk_fast / gk_slow).clip(0.2, 4.0).fillna(1.0)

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

    # Venue-scale-invariant taker flow & liquidity estimators (immune to Binance -> HL volume shift!)
    delta_ratio = signed_delta_ratio(buy_v, sell_v)
    has_flow = delta_ratio.notna()
    dr_ewm = delta_ratio.ewm(span=6, min_periods=2).mean() - delta_ratio.ewm(span=36, min_periods=6).mean()
    cvd_imbalance = _xs_z(dr_ewm.where(has_flow), mask_ok & has_flow)
    rel_vol = relative_volume_norm(vol, window=42).fillna(1.0)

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
        rv_c = rel_vol[c].to_numpy(dtype=np.float64)
        dr_c = delta_ratio[c].to_numpy(dtype=np.float64)
        p_c = close[c].to_numpy(dtype=np.float64)
        r_c = rets_np[:, j]
        vpin_arr[:, j] = np.nan_to_num(soft_vpin_quantile(b_c, s_c, window=w_mic), nan=0.5)
        for i in range(w_mic, n_t):
            if not math.isfinite(p_c[i]) or p_c[i] <= 0:
                continue
            # Scale-invariant: signed flow fraction (dr_c) and relative dollar volume (rv_c)
            kl = kyle_lambda(r_c[i - w_mic:i], dr_c[i - w_mic:i] * 1e6)
            am = amihud_illiquidity(r_c[i - w_mic:i], rv_c[i - w_mic:i] * 1e6)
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
        "donchian_14d": donch_14d,
        "rsi_z_4h": rsi_z_4h,
        "vwap_z_72h": vwap_z_72h,
        "candle_pressure": candle_pressure,
    }
    XA = np.stack([np.nan_to_num(alpha_map[nm].to_numpy(dtype=np.float64), nan=0.0) for nm in ALPHA_NAMES], axis=2)
    mom_plateau = 0.5 * xsec_mom_14d.to_numpy(dtype=np.float64) + 0.5 * xsec_mom_28d.to_numpy(dtype=np.float64)
    fund_bps_72 = fund_ewma.to_numpy(dtype=np.float64) * (HORIZON_BARS * 4.0) * 1e4
    hw_arr = has_warmup.to_numpy(dtype=bool) & np.isfinite(close.to_numpy(dtype=np.float64))

    return {
        "idx": idx,
        "bar_idx": _epoch_bar_idx(idx),
        "cols": cols,
        "XA": XA,
        "mom_3d": xsec_mom_3d.to_numpy(dtype=np.float64),
        "mom_plateau": mom_plateau,
        "hw_arr": hw_arr,
        "px_arr": close.to_numpy(dtype=np.float64),
        "rets_np": rets_np,
        "fund_np": np.nan_to_num(fund.to_numpy(dtype=np.float64), nan=0.0),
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
        "gk_vol_ratio": gk_vol_ratio.to_numpy(dtype=np.float64),
        "atr_pct": atr_pct.to_numpy(dtype=np.float64),
    }


def _slice_ctx_matrix(fb: dict, prim_mat: np.ndarray, s_i: int, e_i: int) -> np.ndarray:
    p_sign = np.sign(prim_mat)
    return np.stack([
        fb["vpin"][s_i:e_i],
        fb["kyle_z"][s_i:e_i],
        fb["amih_z"][s_i:e_i],
        fb["roll_z"][s_i:e_i],
        fb["jump_abs"][s_i:e_i],
        fb["vol_ratio"][s_i:e_i],
        fb["fund_abs_ann"][s_i:e_i] / 100.0,
        fb["utc_sin"][s_i:e_i],
        fb["utc_cos"][s_i:e_i],
        np.abs(prim_mat) * 1e2,
        p_sign * fb["cvd"][s_i:e_i],
        np.clip(-p_sign * fb["fund_bps_72"][s_i:e_i] / 50.0, -4.0, 4.0),
        fb["gk_vol_ratio"][s_i:e_i],
        fb["atr_pct"][s_i:e_i] / 5.0,
    ], axis=2)


def compute_regime_arrays(fb: dict, *, start_i: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling 14d pairwise correlation and 72h cross-sectional return dispersion."""
    rets_clean = np.nan_to_num(fb["rets_np"], nan=0.0)
    hw_arr = fb["hw_arr"]
    n_t = len(rets_clean)
    corr_mean = np.full(n_t, 0.5, dtype=np.float64)
    disp_arr = np.full(n_t, 0.02, dtype=np.float64)
    for i in range(max(84, start_i), n_t):
        ok_c = np.flatnonzero(hw_arr[i])
        if len(ok_c) >= 4:
            sub_r = rets_clean[i - 84:i, ok_c]
            good = sub_r.std(axis=0) > 1e-8
            if good.sum() >= 4:
                cm = np.corrcoef(sub_r[:, good], rowvar=False)
                iu = np.triu_indices(cm.shape[0], k=1)
                vals = cm[iu]
                vals = vals[np.isfinite(vals)]
                if len(vals):
                    corr_mean[i] = float(np.mean(vals))
            disp_arr[i] = float(np.std(rets_clean[i - 18:i, ok_c].sum(axis=0)))
    return corr_mean, disp_arr


def causal_pct_rank_series(arr: np.ndarray, *, win: int = RANK_WIN_BARS, min_p: int = RANK_MIN_P) -> np.ndarray:
    out = np.full(len(arr), 0.5, dtype=np.float64)
    for i in range(min_p, len(arr)):
        lo = max(0, i - win)
        out[i] = float(np.mean(arr[lo:i] <= arr[i]))
    return out


def causal_pct_rank_point(hist: np.ndarray, val: float, *, win: int = RANK_WIN_BARS, min_p: int = RANK_MIN_P) -> float:
    h = hist[-win:] if len(hist) > win else hist
    if len(h) < min_p:
        return 0.5
    return float(np.mean(h <= val))


def apply_ood_fear_damp(eff_a: np.ndarray, ood_q: float, corr_q: float, disp_q: float) -> tuple[np.ndarray, float, float]:
    """Smooth OOD ramp on ``M2_rw`` (idx 0) + correlation-stress × low-dispersion chop damp on risk."""
    conf_m2 = float(np.clip(1.0 - 0.70 * np.clip((ood_q - 0.75) / 0.25, 0.0, 1.0), 0.30, 1.0))
    fear_chop = float(np.clip((corr_q - 0.75) / 0.25, 0.0, 1.0) * np.clip((0.50 - disp_q) / 0.50, 0.0, 1.0))
    conf_gross = float(np.clip(1.0 - 0.50 * fear_chop, 0.50, 1.0))
    out = eff_a.copy()
    out[0] *= conf_m2
    out *= conf_gross
    return out, conf_m2, conf_gross


def _step_pos_sharpe_alloc(ew_mu: np.ndarray, ew_var: np.ndarray) -> np.ndarray:
    sharpes = ew_mu / np.sqrt(np.maximum(ew_var, 1e-8))
    pos = np.maximum(0.0, sharpes)
    tot = float(np.sum(pos))
    if tot <= 1e-9:
        return np.zeros(len(ew_mu), dtype=np.float64)
    best_sh_ann = float(np.max(sharpes)) * math.sqrt(BARS_PER_DAY * 365.0)
    risk_frac = float(np.clip(best_sh_ann / 0.50, 0.0, 1.0)) if best_sh_ann < 0.50 else 1.0
    return (pos / tot) * risk_frac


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


def compute_rolling_betas(rets_win: np.ndarray, ref_idx: int) -> np.ndarray:
    """Estimate causal asset betas relative to ``ref_idx`` (typically BTC)."""
    r = np.nan_to_num(rets_win, nan=0.0)
    m = r[:, ref_idx]
    vm = float(np.var(m))
    if vm <= 1e-12:
        return np.ones(r.shape[1], dtype=np.float64)
    betas = np.array([float(np.cov(r[:, j], m, ddof=0)[0, 1] / vm) for j in range(r.shape[1])], dtype=np.float64)
    return np.clip(np.where(np.isfinite(betas), betas, 1.0), -2.0, 4.0)


def compute_kelly_portfolio_step(
    *,
    w_sleeves: tuple[np.ndarray, np.ndarray, np.ndarray],
    eff_a: np.ndarray,
    ew_mu: np.ndarray,
    prim_m2_row: np.ndarray,
    fund_72h_row: np.ndarray,
    cov_4h: np.ndarray,
    betas: np.ndarray,
    active_mask: np.ndarray,
    kelly_frac: float,
    max_asset_frac: float,
    max_gross_lev: float,
    max_abs_beta: float,
    cvar_99_limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute horizon-matched (72h) half-Kelly weights & pure-price ``mu_price_72h`` (decimal) for one bar.

    Converts ALL THREE unit-gross staggered sleeves (``M2_rw`` with HistGBC meta-filter + 6 tranches,
    ``M4`` with 12 tranches, ``M3`` with 6 tranches) uniformly into equilibrium-implied 72h returns
    ``Σ_72h w_s * (μ_s_72h / w_unitᵀ Σ_72h w_unit)`` so that a standalone full-gross sleeve yields exact Kelly leverage
    ``λ_K * (μ_s / σ_s²) * w_s`` without throwing away M2_rw's staggering or meta-label filtering.
    Raw ``fund_72h_row`` is deliberately NOT subtracted before ``Σ⁻¹``: ``M2_rw`` already prices funding carry
    (``funding_basis_rv`` / ``vol_adj_carry``), subtracting off-span carry before matrix inversion creates
    error-maximizing covariance-arbitrage bets across correlated alts, and exact hourly funding is enforced in
    both ``replay_portfolio`` and the live ``edge_gate``.
    """
    n_a = len(prim_m2_row)
    w_out = np.zeros(n_a, dtype=np.float64)
    mu_price_full = np.zeros(n_a, dtype=np.float64)
    idx_act = np.flatnonzero(active_mask)
    if len(idx_act) < 2 or float(np.sum(eff_a)) <= 1e-9:
        return w_out, mu_price_full

    cov_h = cov_4h[np.ix_(idx_act, idx_act)] * float(HORIZON_BARS)
    mu_price_act = np.zeros(len(idx_act), dtype=np.float64)
    # Include all 3 staggered unit-gross sleeves uniformly (preserves M2_rw HistGBC meta-filter & 6-tranche smoothing)
    for j in (0, 1, 2):
        aj = float(eff_a[j])
        if aj <= 1e-9:
            continue
        w_s_raw = np.asarray(w_sleeves[j][idx_act], dtype=np.float64)
        w_s = np.where(np.isfinite(w_s_raw), w_s_raw, 0.0)
        g_s = float(np.sum(np.abs(w_s)))
        if g_s <= 1e-6:
            continue
        mu_s_72 = max(0.0, float(ew_mu[j]) * float(HORIZON_BARS))
        if mu_s_72 <= 1e-8:
            continue
        w_unit = w_s / g_s
        var_unit_72 = max(float(w_unit @ cov_h @ w_unit), 1e-4)
        # Scale by sleeve conviction g_s (so partial meta-filtered M2_rw scales down smoothly instead of blowing up 1/g_s)
        mu_price_act = mu_price_act + aj * (cov_h @ w_s) * (mu_s_72 / var_unit_72)

    mu_price_full[idx_act] = mu_price_act
    sel = np.abs(mu_price_act) > 1e-6
    if not np.any(sel):
        return w_out, mu_price_full
    # Do NOT subtract off-span raw funding before Σ⁻¹ (error-maximization across correlated alts);
    # M2_rw already prices carry features, replay_portfolio charges exact hourly funding, and edge_gate checks carry.
    _ = fund_72h_row
    w_act = fractional_kelly_weights(
        np.where(sel, mu_price_act, 0.0), cov_h,
        kelly_frac=kelly_frac,
        max_asset_frac=max_asset_frac,
        max_gross_lev=max_gross_lev,
        betas=betas[idx_act],
        max_abs_beta=max_abs_beta,
        cvar_99_limit=cvar_99_limit,
        horizon_days=HORIZON_DAYS,
    )
    w_out[idx_act] = w_act
    return w_out, mu_price_full


def run_tranche_weights(
    fb: dict,
    prim_mat: np.ndarray,
    sl_i: int,
    end_i: int,
    *,
    meta_scaler: RobustZScaler | None = None,
    meta_clf: HistGradientBoostingClassifier | None = None,
    p_min: float = 0.0,
    probs_override: np.ndarray | None = None,
    pmin_override: np.ndarray | None = None,
    use_meta: bool = True,
    k_side: int = 3,
    rebal_bars: int = M2_REBAL_BARS,
    buffer_k: int = 5,
    use_liq: bool = True,
    use_ctx: bool = True,
    gross_mult: float = UNIT_GROSS,
) -> np.ndarray:
    """Average equally over ALL ``rebal_bars`` epoch-anchored unit-gross tranches (shared by train & live)."""
    n_a = prim_mat.shape[1]
    sn = end_i - sl_i
    if sn <= 0:
        return np.zeros((0, n_a), dtype=np.float64)
    if probs_override is not None:
        probs = probs_override[sl_i:end_i]
    elif use_meta and meta_scaler is not None and meta_clf is not None:
        C_sub = _slice_ctx_matrix(fb, prim_mat[sl_i:end_i], sl_i, end_i)
        probs = meta_clf.predict_proba(meta_scaler.transform(C_sub.reshape(-1, len(CTX_NAMES))))[:, 1].reshape(sn, n_a)
    else:
        probs = np.ones((sn, n_a), dtype=np.float64)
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
            p_min_i = float(pmin_override[gi]) if pmin_override is not None else p_min
            p_exit_i = p_min_i - 0.12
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
                    if use_meta and probs[li, c] < p_exit_i:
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
                        if ci in cur_side or (use_meta and probs[li, ci] < p_min_i) or (use_ctx and rl_a[gi, ci] > 120.0):
                            continue
                        cur_side[ci] = 1; entry_px[ci] = px_a[gi, ci]; nl += 1
                    ns = sum(1 for s in cur_side.values() if s < 0)
                    for c in od:
                        ci = int(c)
                        if ns >= k_side:
                            break
                        if ci in cur_side or (use_meta and probs[li, ci] < p_min_i) or (use_ctx and rl_a[gi, ci] > 120.0):
                            continue
                        cur_side[ci] = -1; entry_px[ci] = px_a[gi, ci]; ns += 1
            for grp, sgn in (([c for c, s in cur_side.items() if s > 0], 1.0), ([c for c, s in cur_side.items() if s < 0], -1.0)):
                if not grp:
                    continue
                rws = [1.0 / (1.0 + 0.35 * min(max(0.0, 0.5 * kl_a[gi, c] + 0.5 * am_a[gi, c]), 3.0)) if use_liq else 1.0 for c in grp]
                tot = sum(rws)
                for c, rw in zip(grp, rws):
                    Wp[li, c] = sgn * (0.5 * (rw / max(tot, 1e-9)))
        W_sum += Wp
    return (W_sum / float(rebal_bars)) * float(gross_mult)


def fit_m2_recency(fb: dict, y_cs: np.ndarray, raw_fwd: np.ndarray, end_i: int) -> dict:
    """Purged exponential-decay refit of the 14-signal Ridge + 14-feature ``HistGBC`` meta-labeler."""
    tr_end = max(60, int(end_i) - PURGE_BARS)
    XA = fb["XA"]
    n_a = XA.shape[1]
    hw_tr = fb["hw_arr"][:tr_end]
    y_tr = y_cs[:tr_end]
    ok = np.isfinite(y_tr) & hw_tr
    if int(ok.sum()) < 30:
        raise RuntimeError(f"insufficient finite rows ({int(ok.sum())}) for recency refit")
    t_idx = np.arange(tr_end)[:, None] * np.ones((1, n_a))
    sw_2d = np.power(0.5, (tr_end - 1 - t_idx) / float(DECAY_HALF_LIFE_BARS))
    X_flat = XA[:tr_end].reshape(-1, len(ALPHA_NAMES))[ok.reshape(-1)]
    y_flat = y_tr.reshape(-1)[ok.reshape(-1)]
    sw_flat = sw_2d.reshape(-1)[ok.reshape(-1)]

    sc_r = RobustZScaler(clip=4.0).fit(X_flat)
    Z_flat = sc_r.transform(X_flat)
    mu_z = np.average(Z_flat, axis=0, weights=sw_flat)
    sd_z = np.sqrt(np.maximum(np.average((Z_flat - mu_z) ** 2, axis=0, weights=sw_flat), 1e-4))
    reg = Ridge(alpha=max(50.0, 0.5 * float(np.sum(sw_flat)) * 0.01), fit_intercept=False)
    reg.fit(Z_flat, y_flat, sample_weight=sw_flat)
    coef_r = reg.coef_.astype(np.float64)

    prim_tr = (sc_r.transform(XA[:tr_end].reshape(-1, len(ALPHA_NAMES))) @ coef_r).reshape(tr_end, n_a)
    C_tr = _slice_ctx_matrix(fb, prim_tr, 0, tr_end)
    p_sign = np.sign(prim_tr)
    y_bin = ((p_sign * raw_fwd[:tr_end] - 0.0013 - (p_sign * fb["fund_bps_72"][:tr_end] * 1e-4)) > 0.0).astype(int)
    rank_ok = np.zeros((tr_end, n_a), dtype=bool)
    for i in range(tr_end):
        oi = np.flatnonzero(hw_tr[i] & np.isfinite(prim_tr[i]))
        if len(oi) >= 6:
            od = oi[np.argsort(prim_tr[i, oi])]
            rank_ok[i, od[:4]] = True
            rank_ok[i, od[-4:]] = True
    mk = rank_ok & np.isfinite(raw_fwd[:tr_end])
    if int(mk.sum()) < 30:
        mk = hw_tr & np.isfinite(raw_fwd[:tr_end])
    Xm, ym, swm = C_tr[mk], y_bin[mk], sw_2d[mk]
    if len(np.unique(ym)) < 2:
        ym = ym.copy()
        ym[0] = 1 - ym[0]
    sc_m = RobustZScaler(clip=4.0).fit(Xm)
    Zm = sc_m.transform(Xm)
    leaf_sz = min(200, max(10, len(ym) // 10))
    split_oof = int(len(ym) * 0.70)
    if split_oof >= 80 and (len(ym) - split_oof) >= 30 and len(np.unique(ym[:split_oof])) == 2:
        sc_oof = RobustZScaler(clip=4.0).fit(Xm[:split_oof])
        clf_oof = HistGradientBoostingClassifier(
            max_depth=3, max_iter=120, learning_rate=0.05,
            min_samples_leaf=min(200, max(10, split_oof // 10)),
            l2_regularization=50.0, random_state=42,
        ).fit(sc_oof.transform(Xm[:split_oof]), ym[:split_oof], sample_weight=swm[:split_oof])
        probs_oof = clf_oof.predict_proba(sc_oof.transform(Xm[split_oof:]))[:, 1]
        p_min = float(np.clip(np.quantile(probs_oof, 0.35), 0.45, 0.62))
    else:
        p_min = 0.50
    clf = HistGradientBoostingClassifier(
        max_depth=3, max_iter=120, learning_rate=0.05,
        min_samples_leaf=leaf_sz,
        l2_regularization=50.0, random_state=42,
    ).fit(Zm, ym, sample_weight=swm)
    return {"sc_r": sc_r, "coef_r": coef_r, "sc_m": sc_m, "clf": clf, "p_min": p_min, "mu_z": mu_z, "sd_z": sd_z}


def _sleeve_net_bar_rets(W: np.ndarray, rets_np: np.ndarray, fund_np: np.ndarray, hrs_arr: np.ndarray) -> np.ndarray:
    n_a = W.shape[1]
    out = np.zeros(len(W), dtype=np.float64)
    r_c = np.nan_to_num(rets_np, nan=0.0)
    for i in range(1, len(W)):
        w_held = W[i - 2] if i >= 2 else np.zeros(n_a, dtype=np.float64)
        pnl = float(np.dot(w_held, r_c[i])) - float(np.dot(w_held, fund_np[i - 1])) * hrs_arr[i]
        pnl -= float(np.sum(np.abs(W[i - 1] - w_held))) * EST_COST_ONE_WAY
        out[i] = pnl
    return out


def _hours_crossed(idx: pd.DatetimeIndex) -> np.ndarray:
    ts_s = np.array([t.timestamp() for t in idx], dtype=np.float64)
    hrs = np.zeros(len(idx), dtype=np.float64)
    if len(idx) > 1:
        hrs[1:] = np.maximum(0, np.minimum(24, (ts_s[1:] // 3600).astype(np.int64) - (ts_s[:-1] // 3600).astype(np.int64)))
    return hrs


def _run_adaptive_kelly_alloc(
    fb: dict,
    start_i: int,
    sleeves: list[np.ndarray],
    ret_streams: list[np.ndarray],
    prim_m2: np.ndarray,
    ood_q: np.ndarray,
    corr_q: np.ndarray,
    disp_q: np.ndarray,
    *,
    kelly_frac: float,
    max_asset_frac: float,
    max_gross_lev: float,
    max_abs_beta: float,
    cvar_99_limit: float,
    use_ood: bool = True,
    band: float = DEADBAND,
) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
    """Run causal daily positive-Sharpe allocator + smooth OOD damp + horizon-matched half-Kelly sizing."""
    sn, n_a = sleeves[0].shape
    k = len(sleeves)
    bar_idx = fb["bar_idx"][start_i:]
    rets_full = np.nan_to_num(fb["rets_np"], nan=0.0)
    hw_full = fb["hw_arr"]
    fund_72_seg = fb["fund_bps_72"][start_i:] * 1e-4
    ref_idx = list(fb["cols"]).index("BTC") if "BTC" in fb["cols"] else 0

    alpha = 1.0 - math.exp(-math.log(2.0) / float(ALLOC_HL_BARS))
    ew_mu = np.zeros(k, dtype=np.float64)
    ew_var = np.full(k, 1e-5, dtype=np.float64)
    cur_a = np.full(k, 1.0 / k, dtype=np.float64)
    alloc_hist = np.zeros((sn, k + 1), dtype=np.float64)
    W_out = np.zeros((sn, n_a), dtype=np.float64)
    mu_hist = np.zeros((sn, n_a), dtype=np.float64)
    last_cm2, last_cg = 1.0, 1.0
    cur_cov = np.eye(n_a, dtype=np.float64) * 1e-3
    cur_betas = np.ones(n_a, dtype=np.float64)

    for i in range(sn):
        gi = start_i + i
        if i >= 2:
            for j in range(k):
                x = float(ret_streams[j][i - 1])
                ew_mu[j] = (1.0 - alpha) * ew_mu[j] + alpha * x
                ew_var[j] = (1.0 - alpha) * ew_var[j] + alpha * (x - ew_mu[j]) ** 2
        if int(bar_idx[i]) % ALLOC_EVERY_BARS == 0 or i == 0:
            if i >= 60:
                cur_a = _step_pos_sharpe_alloc(ew_mu, ew_var)
            lo = max(0, gi - COV_WINDOW_BARS)
            if gi - lo >= 20:
                r_win = rets_full[lo:gi]
                cur_cov = blended_covariance(r_win)
                cur_betas = compute_rolling_betas(r_win, ref_idx)
        if use_ood:
            eff_a, last_cm2, last_cg = apply_ood_fear_damp(cur_a, float(ood_q[i]), float(corr_q[i]), float(disp_q[i]))
        else:
            eff_a, last_cm2, last_cg = cur_a.copy(), 1.0, 1.0
        alloc_hist[i, :k] = eff_a
        alloc_hist[i, k] = max(0.0, 1.0 - float(np.sum(eff_a)))

        w_k, mu_p = compute_kelly_portfolio_step(
            w_sleeves=(sleeves[0][i], sleeves[1][i], sleeves[2][i]),
            eff_a=eff_a,
            ew_mu=ew_mu,
            prim_m2_row=prim_m2[gi],
            fund_72h_row=fund_72_seg[i],
            cov_4h=cur_cov,
            betas=cur_betas,
            active_mask=hw_full[gi],
            kelly_frac=kelly_frac,
            max_asset_frac=max_asset_frac,
            max_gross_lev=max_gross_lev,
            max_abs_beta=max_abs_beta,
            cvar_99_limit=cvar_99_limit,
        )
        W_out[i] = w_k
        mu_hist[i] = mu_p

    final_state = {
        "last_bar_idx": int(bar_idx[-1]) if sn else 0,
        "ew_mu": ew_mu.copy(),
        "ew_var": ew_var.copy(),
        "cur_a": cur_a.copy(),
        "conf_m2": last_cm2,
        "conf_gross": last_cg,
    }
    return apply_deadband(W_out, band=band), alloc_hist, final_state, mu_hist


def compute_static_kelly_step(
    *,
    w_sleeves: tuple[np.ndarray, np.ndarray, np.ndarray],
    cov_4h: np.ndarray,
    betas: np.ndarray,
    active_mask: np.ndarray,
    kelly_frac: float,
    max_asset_frac: float,
    max_gross_lev: float,
    max_abs_beta: float,
    cvar_99_limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Static 1/3 sleeve blend + beta/gross/daily-CVaR99 caps (eliminates noisy 30d adaptive ``ew_mu`` chasing)."""
    n_a = len(w_sleeves[0])
    w_out = np.zeros(n_a, dtype=np.float64)
    mu_full = np.zeros(n_a, dtype=np.float64)
    idx_act = np.flatnonzero(active_mask)
    if len(idx_act) < 2:
        return w_out, mu_full
    w0 = np.asarray(w_sleeves[0][idx_act], dtype=np.float64)
    w1 = np.asarray(w_sleeves[1][idx_act], dtype=np.float64)
    w2 = np.asarray(w_sleeves[2][idx_act], dtype=np.float64)
    w_ens = (
        np.where(np.isfinite(w0), w0, 0.0)
        + np.where(np.isfinite(w1), w1, 0.0)
        + np.where(np.isfinite(w2), w2, 0.0)
    ) / 3.0
    scale = float(np.clip(kelly_frac / 0.50, 0.10, 1.0))
    b_act = betas[idx_act] if (betas is not None and len(betas) == n_a) else None
    w = neutralize_portfolio_betas(
        w_ens * scale,
        b_act,
        max_abs_beta=max_abs_beta,
        max_asset_w=max_asset_frac,
        max_gross_lev=max_gross_lev,
    )
    cov_d = cov_4h[np.ix_(idx_act, idx_act)] * float(BARS_PER_DAY)
    cvar99 = 2.665 * math.sqrt(max(float(w @ cov_d @ w), 0.0))
    if cvar99 > cvar_99_limit and cvar99 > 1e-12:
        w *= cvar_99_limit / cvar99
    # Equilibrium-implied 72h expected price return for Stage-3 edge_gate (scales with cov_h @ w)
    cov_h = cov_4h[np.ix_(idx_act, idx_act)] * float(HORIZON_BARS)
    mu_full[idx_act] = (cov_h @ w) * 0.50
    w_out[idx_act] = w
    return w_out, mu_full


def _run_static_kelly_alloc(
    fb: dict,
    start_i: int,
    sleeves: list[np.ndarray],
    *,
    kelly_frac: float,
    max_asset_frac: float,
    max_gross_lev: float,
    max_abs_beta: float,
    cvar_99_limit: float,
    band: float = DEADBAND,
) -> np.ndarray:
    sn, n_a = sleeves[0].shape
    bar_idx = fb["bar_idx"][start_i:]
    rets_full = np.nan_to_num(fb["rets_np"], nan=0.0)
    hw_full = fb["hw_arr"]
    ref_idx = list(fb["cols"]).index("BTC") if "BTC" in fb["cols"] else 0
    W_out = np.zeros((sn, n_a), dtype=np.float64)
    cur_cov = np.eye(n_a, dtype=np.float64) * 1e-3
    cur_betas = np.ones(n_a, dtype=np.float64)
    for i in range(sn):
        gi = start_i + i
        if int(bar_idx[i]) % ALLOC_EVERY_BARS == 0 or i == 0:
            lo = max(0, gi - COV_WINDOW_BARS)
            if gi - lo >= 20:
                r_win = rets_full[lo:gi]
                cur_cov = blended_covariance(r_win)
                cur_betas = compute_rolling_betas(r_win, ref_idx)
        w_k, _ = compute_static_kelly_step(
            w_sleeves=(sleeves[0][i], sleeves[1][i], sleeves[2][i]),
            cov_4h=cur_cov, betas=cur_betas, active_mask=hw_full[gi],
            kelly_frac=kelly_frac, max_asset_frac=max_asset_frac, max_gross_lev=max_gross_lev,
            max_abs_beta=max_abs_beta, cvar_99_limit=cvar_99_limit,
        )
        W_out[i] = w_k
    return apply_deadband(W_out, band=band)


@dataclass
class HLV3EnsembleModel:
    assets: list[str]
    d_star: float
    m2_state: dict
    hist_tail: dict | None = None
    alloc_state: dict | None = None
    alloc_mode: str = "adaptive"
    family: str = ENSEMBLE_FAMILY
    horizon_bars: int = HORIZON_BARS
    bar_minutes: int = BM_MIN
    deadband: float = DEADBAND
    kelly_frac: float = 0.50
    max_asset_w: float = 0.25
    max_gross_lev: float = 1.50
    max_abs_beta: float = 0.35
    cvar_99_limit: float = 0.05
    deployable: bool = False
    reason: str = ""
    metrics: dict = field(default_factory=dict)
    last_alloc_snapshot: dict = field(default_factory=dict)

    def predict_target_weights(
        self,
        panel: pd.DataFrame,
        *,
        prev_w: dict[str, float] | None = None,
        live_state: dict | None = None,
        kelly_frac: float | None = None,
        max_asset_frac: float | None = None,
        max_gross_lev: float | None = None,
        max_abs_beta: float | None = None,
        cvar_99_limit: float | None = None,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict, dict]:
        """Return ``(weights, sigmas_72h, mu_price_bps, new_live_state, risk_info)`` — pure, restart-safe & idempotent.

        ``live_state`` (loaded/saved by ``hl_engine`` in ``ui_settings``) carries ``alloc_state`` and rolling
        ``hist_tail`` forward across restarts so bars beyond the 420-bar sliding window are NEVER dropped and
        ``M2_rw``'s OOS ``ew_mu`` is never mixed with in-sample ``live_m2_state`` backtest returns.
        """
        mats, has_warmup = build_expanding_matrices(panel, warmup_bars=WARMUP_BARS, min_assets_start=4)
        fb = build_feature_bundle(mats, has_warmup, self.d_star)
        cols = list(fb["cols"])
        n_t, n_a = fb["px_arr"].shape
        sl_i = max(0, n_t - 420)
        ms = self.m2_state
        Z_all = ms["sc_r"].transform(fb["XA"].reshape(-1, len(ALPHA_NAMES))).reshape(n_t, n_a, -1)
        prim_m2 = (Z_all.reshape(-1, len(ALPHA_NAMES)) @ ms["coef_r"]).reshape(n_t, n_a)
        ood_seg = np.zeros(n_t - sl_i, dtype=np.float64)
        for k in range(n_t - sl_i):
            gi = sl_i + k
            ok_c = np.flatnonzero(fb["hw_arr"][gi])
            if len(ok_c):
                dist = ((Z_all[gi, ok_c] - ms["mu_z"][None, :]) / ms["sd_z"][None, :]) ** 2
                ood_seg[k] = float(np.sqrt(np.mean(dist)))
        corr_all, disp_all = compute_regime_arrays(fb, start_i=sl_i)
        corr_seg, disp_seg = corr_all[sl_i:], disp_all[sl_i:]

        w2 = run_tranche_weights(
            fb, prim_m2, sl_i, n_t,
            meta_scaler=ms["sc_m"], meta_clf=ms["clf"], p_min=float(ms["p_min"]),
            use_meta=True, k_side=3, rebal_bars=M2_REBAL_BARS, buffer_k=5,
            use_liq=True, use_ctx=True, gross_mult=UNIT_GROSS,
        )
        w4 = run_tranche_weights(
            fb, fb["mom_plateau"], sl_i, n_t,
            use_meta=False, k_side=2, rebal_bars=M4_REBAL_BARS, buffer_k=4,
            use_liq=False, use_ctx=False, gross_mult=UNIT_GROSS,
        )
        w3 = run_tranche_weights(
            fb, fb["mom_3d"], sl_i, n_t,
            use_meta=False, k_side=2, rebal_bars=M3_REBAL_BARS, buffer_k=4,
            use_liq=False, use_ctx=False, gross_mult=UNIT_GROSS,
        )
        bar_idx_seg = fb["bar_idx"][sl_i:]
        hrs_seg = _hours_crossed(fb["idx"][sl_i:])
        sr2 = _sleeve_net_bar_rets(w2, fb["rets_np"][sl_i:], fb["fund_np"][sl_i:], hrs_seg)
        sr4 = _sleeve_net_bar_rets(w4, fb["rets_np"][sl_i:], fb["fund_np"][sl_i:], hrs_seg)
        sr3 = _sleeve_net_bar_rets(w3, fb["rets_np"][sl_i:], fb["fund_np"][sl_i:], hrs_seg)

        saved_alloc = (live_state or {}).get("alloc_state") if isinstance(live_state, dict) else None
        base_alloc = saved_alloc if isinstance(saved_alloc, dict) else self.alloc_state
        alpha = 1.0 - math.exp(-math.log(2.0) / float(ALLOC_HL_BARS))
        if base_alloc is not None:
            last_bi = int(base_alloc["last_bar_idx"])
            ew_mu = np.asarray(base_alloc["ew_mu"], dtype=np.float64).copy()
            ew_var = np.asarray(base_alloc["ew_var"], dtype=np.float64).copy()
            cur_a = np.asarray(base_alloc["cur_a"], dtype=np.float64).copy()
            for i in range(len(bar_idx_seg)):
                if int(bar_idx_seg[i]) <= last_bi:
                    continue
                if i >= 2:
                    for j, srj in enumerate((sr2, sr4, sr3)):
                        x = float(srj[i - 1])
                        ew_mu[j] = (1.0 - alpha) * ew_mu[j] + alpha * x
                        ew_var[j] = (1.0 - alpha) * ew_var[j] + alpha * (x - ew_mu[j]) ** 2
                if int(bar_idx_seg[i]) % ALLOC_EVERY_BARS == 0:
                    cur_a = _step_pos_sharpe_alloc(ew_mu, ew_var)
        else:
            ew_mu = np.zeros(3, dtype=np.float64)
            ew_var = np.full(3, 1e-5, dtype=np.float64)
            cur_a = np.full(3, 1.0 / 3.0, dtype=np.float64)
            for i in range(len(bar_idx_seg)):
                if i >= 2:
                    for j, srj in enumerate((sr2, sr4, sr3)):
                        x = float(srj[i - 1])
                        ew_mu[j] = (1.0 - alpha) * ew_mu[j] + alpha * x
                        ew_var[j] = (1.0 - alpha) * ew_var[j] + alpha * (x - ew_mu[j]) ** 2
                if int(bar_idx_seg[i]) % ALLOC_EVERY_BARS == 0 and i >= 60:
                    cur_a = _step_pos_sharpe_alloc(ew_mu, ew_var)

        saved_tail = (live_state or {}).get("hist_tail") if isinstance(live_state, dict) else None
        base_tail = saved_tail if isinstance(saved_tail, dict) else self.hist_tail
        if base_tail is not None:
            ht_bi = np.asarray(base_tail["bar_idx"], dtype=np.int64)
            ht_corr = np.asarray(base_tail["corr_mean"], dtype=np.float64)
            ht_disp = np.asarray(base_tail["disp_arr"], dtype=np.float64)
            ht_ood = np.asarray(base_tail["ood_z"], dtype=np.float64)
            new_mask = bar_idx_seg > int(ht_bi[-1]) if len(ht_bi) else np.ones(len(bar_idx_seg), dtype=bool)
            if np.any(new_mask):
                h_bi = np.concatenate([ht_bi, bar_idx_seg[new_mask]])[-RANK_WIN_BARS:]
                h_corr_all = np.concatenate([ht_corr, corr_seg[new_mask]])[-RANK_WIN_BARS:]
                h_disp_all = np.concatenate([ht_disp, disp_seg[new_mask]])[-RANK_WIN_BARS:]
                h_ood_all = np.concatenate([ht_ood, ood_seg[new_mask]])[-RANK_WIN_BARS:]
            else:
                h_bi, h_corr_all, h_disp_all, h_ood_all = ht_bi, ht_corr, ht_disp, ht_ood
            h_corr, h_disp, h_ood = h_corr_all[:-1], h_disp_all[:-1], h_ood_all[:-1]
        else:
            h_bi = bar_idx_seg[-RANK_WIN_BARS:]
            h_corr_all = corr_seg[-RANK_WIN_BARS:]
            h_disp_all = disp_seg[-RANK_WIN_BARS:]
            h_ood_all = ood_seg[-RANK_WIN_BARS:]
            h_corr, h_disp, h_ood = corr_seg[:-1], disp_seg[:-1], ood_seg[:-1]

        ood_q = causal_pct_rank_point(h_ood, float(ood_seg[-1]))
        corr_q = causal_pct_rank_point(h_corr, float(corr_seg[-1]))
        disp_q = causal_pct_rank_point(h_disp, float(disp_seg[-1]))
        eff_a, conf_m2, conf_gross = apply_ood_fear_damp(cur_a, ood_q, corr_q, disp_q)

        kf = float(self.kelly_frac if kelly_frac is None else kelly_frac)
        maf = float(self.max_asset_w if max_asset_frac is None else max_asset_frac)
        mgl = float(self.max_gross_lev if max_gross_lev is None else max_gross_lev)
        mab = float(self.max_abs_beta if max_abs_beta is None else max_abs_beta)
        cvl = float(self.cvar_99_limit if cvar_99_limit is None else cvar_99_limit)

        ref_idx = cols.index("BTC") if "BTC" in cols else 0
        r_win = np.nan_to_num(fb["rets_np"][max(0, n_t - COV_WINDOW_BARS):n_t], nan=0.0)
        cov_4h = blended_covariance(r_win)
        betas = compute_rolling_betas(r_win, ref_idx)
        if getattr(self, "alloc_mode", "adaptive") == "static_33":
            eff_a = np.full(3, 1.0 / 3.0, dtype=np.float64)
            conf_m2, conf_gross = 1.0, 1.0
            w_raw, mu_price_72 = compute_static_kelly_step(
                w_sleeves=(w2[-1], w4[-1], w3[-1]),
                cov_4h=cov_4h,
                betas=betas,
                active_mask=fb["hw_arr"][-1],
                kelly_frac=kf,
                max_asset_frac=maf,
                max_gross_lev=mgl,
                max_abs_beta=mab,
                cvar_99_limit=cvl,
            )
        else:
            w_raw, mu_price_72 = compute_kelly_portfolio_step(
                w_sleeves=(w2[-1], w4[-1], w3[-1]),
                eff_a=eff_a,
                ew_mu=ew_mu,
                prim_m2_row=prim_m2[-1],
                fund_72h_row=fb["fund_bps_72"][-1] * 1e-4,
                cov_4h=cov_4h,
                betas=betas,
                active_mask=fb["hw_arr"][-1],
                kelly_frac=kf,
                max_asset_frac=maf,
                max_gross_lev=mgl,
                max_abs_beta=mab,
                cvar_99_limit=cvl,
            )

        prev_vec = np.array([float((prev_w or {}).get(c, 0.0)) for c in cols], dtype=np.float64)
        final_row = apply_deadband(w_raw[None, :], band=self.deadband, prev_w=prev_vec)[0]
        gross_lev, net_beta, cvar_99_frac = portfolio_risk_metrics(final_row, cov_4h, bars_per_day=BARS_PER_DAY, betas=betas)

        self.last_alloc_snapshot = {
            "M2_rw": round(float(eff_a[0]), 3),
            "M4": round(float(eff_a[1]), 3),
            "M3": round(float(eff_a[2]), 3),
            "CASH": round(max(0.0, 1.0 - float(np.sum(eff_a))), 3),
            "kelly_frac": round(kf, 3),
            "gross_lev": round(gross_lev, 3),
            "net_beta": round(net_beta, 3),
            "cvar_99_pct": round(cvar_99_frac * 100.0, 2),
            "ood_q": round(ood_q, 3),
            "corr_q": round(corr_q, 3),
            "disp_q": round(disp_q, 3),
            "conf_m2": round(conf_m2, 3),
            "conf_gross": round(conf_gross, 3),
            "alloc_mode": getattr(self, "alloc_mode", "adaptive"),
            "bar_ts": fb["idx"][-1].isoformat(),
        }
        new_live_state = {
            "alloc_state": {
                "last_bar_idx": int(bar_idx_seg[-1]),
                "ew_mu": [float(x) for x in ew_mu],
                "ew_var": [float(x) for x in ew_var],
                "cur_a": [float(x) for x in cur_a],
                "conf_m2": float(conf_m2),
                "conf_gross": float(conf_gross),
            },
            "hist_tail": {
                "bar_idx": [int(x) for x in h_bi],
                "corr_mean": [float(x) for x in h_corr_all],
                "disp_arr": [float(x) for x in h_disp_all],
                "ood_z": [float(x) for x in h_ood_all],
            },
        }
        risk_info = {
            "gross_lev": gross_lev,
            "net_beta": net_beta,
            "cvar_99_frac": cvar_99_frac,
            "bar_key": int(bar_idx_seg[-1]),
        }
        weights = {cols[j]: float(final_row[j]) for j in range(n_a)}
        mu_bps = {cols[j]: float(mu_price_72[j] * 1e4) for j in range(n_a)}
        sigmas = {
            c: max(0.02, (float(fb["sd_slow"][-1, j]) if math.isfinite(fb["sd_slow"][-1, j]) else 0.02) * math.sqrt(self.horizon_bars))
            for j, c in enumerate(cols)
        }
        return weights, sigmas, mu_bps, new_live_state, risk_info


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
    kelly_frac: float | None = None,
    max_asset_frac: float | None = None,
    max_gross_lev: float | None = None,
    max_abs_beta: float | None = None,
    cvar_99_limit: float | None = None,
    save_artifact: bool = True,
    persist_trials: bool = True,
) -> dict:
    """Validate ``adapt_full3s_kelly`` (``hl-v2-8``) via purged 30d rolling walk-forward + half-Kelly + blind holdout."""
    kf = float(config.HL_KELLY_FRAC if kelly_frac is None else kelly_frac)
    maf = float(config.HL_MAX_ASSET_FRAC if max_asset_frac is None else max_asset_frac)
    mgl = float(config.HL_MAX_GROSS_LEV if max_gross_lev is None else max_gross_lev)
    mab = float(config.HL_MAX_ABS_BETA if max_abs_beta is None else max_abs_beta)
    cvl = float(config.HL_CVAR_99_LIMIT if cvar_99_limit is None else cvar_99_limit)

    df = load_max_history_panel(assets=assets) if panel is None else panel
    mats, has_warmup = build_expanding_matrices(df, warmup_bars=WARMUP_BARS)
    close, vol, fund = mats["close"], mats["vol"], mats["funding"]
    idx, cols = close.index, close.columns
    n_t, n_a = close.shape

    cutoff_ts = idx[-1] - pd.Timedelta(days=int(holdout_days))
    n_dev = int((idx < cutoff_ts).sum())
    if n_dev < 240 or (n_t - n_dev) < 40:
        n_dev = max(140, int(n_t * 0.75))
    pre_2022 = int((idx < pd.Timestamp("2022-01-01T00:00:00Z")).sum())
    if 240 <= pre_2022 < n_dev - 120:
        start_eval = pre_2022
    else:
        start_eval = max(80, min(n_dev - 80, int(n_t * 0.25)))

    ref_col = "BTC" if "BTC" in cols else cols[0]
    ref_log_tr = np.log(np.maximum(close[ref_col].iloc[:start_eval].dropna().to_numpy(dtype=np.float64), 1e-12))
    d_star = float(max(0.2, min(0.9, select_min_d_adf(ref_log_tr)))) if len(ref_log_tr) >= 120 else 0.4
    fb = build_feature_bundle(mats, has_warmup, d_star)
    hw_arr = fb["hw_arr"]

    raw_fwd = (close.shift(-HORIZON_BARS - 1) / close.shift(-1) - 1.0).to_numpy(dtype=np.float64)
    raw_fwd = np.where(np.isfinite(raw_fwd) & hw_arr, np.clip(raw_fwd, -0.40, 0.40), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rm = np.nanmean(raw_fwd, axis=1, keepdims=True)
    y_cs = raw_fwd - np.where(np.isfinite(rm), rm, 0.0)

    corr_mean, disp_arr = compute_regime_arrays(fb, start_i=0)

    # Strictly causal 30d purged rolling recency-weighted refits across [start_eval : n_t]
    prim_rw = np.zeros((n_t, n_a), dtype=np.float64)
    prob_rw = np.full((n_t, n_a), 0.5, dtype=np.float64)
    pmin_rw = np.full(n_t, 0.5, dtype=np.float64)
    ood_z = np.zeros(n_t, dtype=np.float64)
    last_m2_state: dict | None = None
    for s_i in range(start_eval, n_t, REFIT_EVERY_BARS):
        e_i = min(n_t, s_i + REFIT_EVERY_BARS)
        ms = fit_m2_recency(fb, y_cs, raw_fwd, s_i)
        last_m2_state = ms
        Z_seg = ms["sc_r"].transform(fb["XA"][s_i:e_i].reshape(-1, len(ALPHA_NAMES))).reshape(e_i - s_i, n_a, -1)
        p_seg = (Z_seg.reshape(-1, len(ALPHA_NAMES)) @ ms["coef_r"]).reshape(e_i - s_i, n_a)
        prim_rw[s_i:e_i] = p_seg
        for k in range(e_i - s_i):
            gi = s_i + k
            ok_c = np.flatnonzero(hw_arr[gi])
            if len(ok_c):
                dist = ((Z_seg[k, ok_c] - ms["mu_z"][None, :]) / ms["sd_z"][None, :]) ** 2
                ood_z[gi] = float(np.sqrt(np.mean(dist)))
        C_seg = _slice_ctx_matrix(fb, p_seg, s_i, e_i)
        prob_rw[s_i:e_i] = ms["clf"].predict_proba(ms["sc_m"].transform(C_seg.reshape(-1, len(CTX_NAMES))))[:, 1].reshape(e_i - s_i, n_a)
        pmin_rw[s_i:e_i] = float(ms["p_min"])

    assert last_m2_state is not None
    live_m2_state = fit_m2_recency(fb, y_cs, raw_fwd, n_t) if n_t > start_eval + PURGE_BARS else last_m2_state

    corr_q = causal_pct_rank_series(corr_mean)
    disp_q = causal_pct_rank_series(disp_arr)
    ood_q = causal_pct_rank_series(ood_z)

    # Unit-gross epoch-anchored tranche sleeves over [start_eval : n_t]
    w_m2 = run_tranche_weights(
        fb, prim_rw, start_eval, n_t,
        probs_override=prob_rw, pmin_override=pmin_rw,
        use_meta=True, k_side=3, rebal_bars=M2_REBAL_BARS, buffer_k=5,
        use_liq=True, use_ctx=True, gross_mult=UNIT_GROSS,
    )
    w_m4 = run_tranche_weights(
        fb, fb["mom_plateau"], start_eval, n_t,
        use_meta=False, k_side=2, rebal_bars=M4_REBAL_BARS, buffer_k=4,
        use_liq=False, use_ctx=False, gross_mult=UNIT_GROSS,
    )
    w_m3 = run_tranche_weights(
        fb, fb["mom_3d"], start_eval, n_t,
        use_meta=False, k_side=2, rebal_bars=M3_REBAL_BARS, buffer_k=4,
        use_liq=False, use_ctx=False, gross_mult=UNIT_GROSS,
    )
    hrs_ev = _hours_crossed(idx[start_eval:])
    sr2 = _sleeve_net_bar_rets(w_m2, fb["rets_np"][start_eval:], fb["fund_np"][start_eval:], hrs_ev)
    sr4 = _sleeve_net_bar_rets(w_m4, fb["rets_np"][start_eval:], fb["fund_np"][start_eval:], hrs_ev)
    sr3 = _sleeve_net_bar_rets(w_m3, fb["rets_np"][start_eval:], fb["fund_np"][start_eval:], hrs_ev)

    w_adapt, alloc_hist, alloc_state, _mu_hist = _run_adaptive_kelly_alloc(
        fb, start_eval, [w_m2, w_m4, w_m3], [sr2, sr4, sr3], prim_rw,
        ood_q[start_eval:], corr_q[start_eval:], disp_q[start_eval:],
        kelly_frac=kf, max_asset_frac=maf, max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl,
        use_ood=True, band=DEADBAND,
    )
    w_static_kelly = _run_static_kelly_alloc(
        fb, start_eval, [w_m2, w_m4, w_m3],
        kelly_frac=kf, max_asset_frac=maf, max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl,
        band=DEADBAND,
    )
    w_static = apply_deadband(np.clip((w_m2 + w_m4 + w_m3) / 3.0 * min(mgl, 1.0), -maf, maf), band=DEADBAND)

    cand_names = ("M2_rw_unit", "M4_unit", "M3_fast3d_unit", ENSEMBLE_FAMILY, "STATIC_33_kelly", "STATIC_33_33_33_unit")
    cand_all = (w_m2, w_m4, w_m3, w_adapt, w_static_kelly, w_static)

    d_len = max(1, n_dev - start_eval)
    c_d, v_d, f_d = close.iloc[start_eval:n_dev], vol.iloc[start_eval:n_dev], fund.iloc[start_eval:n_dev]
    c_h, v_h, f_h = close.iloc[n_dev:n_t], vol.iloc[n_dev:n_t], fund.iloc[n_dev:n_t]

    dev_reps = [
        replay_portfolio(c_d, v_d, f_d, pd.DataFrame(w[:d_len], index=c_d.index, columns=cols), capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
        for w in cand_all
    ]
    min_d = min((len(r.daily_returns) for r in dev_reps), default=0)
    R_mat = np.column_stack([np.asarray(r.daily_returns[-min_d:], dtype=np.float64) for r in dev_reps]) if min_d >= 5 else np.zeros((0, len(cand_names)))
    neff = effective_trial_count(R_mat) if R_mat.size else float(len(cand_names))
    if persist_trials:
        with transaction() as conn:
            neff = cumulative_neff_with_trials(conn, data_version=DATA_VERSION, cur_neff=neff, cur_returns=R_mat)
    spa_p = hansen_spa_pvalue(R_mat) if R_mat.size else 1.0
    rw_surv = romano_wolf_stepdown(R_mat) if R_mat.size else []

    ts_oos = np.array([t.timestamp() for t in c_d.index], dtype=np.float64)
    splits = purged_cpcv_splits(ts_oos, ts_oos + PURGE_BARS * BAR_S, n_groups=6, n_test_groups=2, embargo_s=PURGE_BARS * BAR_S)
    if splits:
        is_m = np.zeros((len(splits), len(cand_names)), dtype=np.float64)
        oos_m = np.zeros((len(splits), len(cand_names)), dtype=np.float64)
        for j, w_j in enumerate(cand_all):
            for si, (tr, va) in enumerate(splits):
                is_m[si, j] = _seg_sharpe_from_w(c_d, v_d, f_d, w_j[:d_len], c_d.index, cols, tr)
                oos_m[si, j] = _seg_sharpe_from_w(c_d, v_d, f_d, w_j[:d_len], c_d.index, cols, va)
        pbo_val = float(compute_pbo(is_m, oos_m)["pbo"])
        # Select strictly on DEV CPCV median OOS Sharpe between the two full risk-vetoed portfolio candidates (3 vs 4)
        best_idx = 4 if float(np.median(oos_m[:, 4])) > float(np.median(oos_m[:, 3])) else 3
    else:
        pbo_val = 0.5
        best_idx = 4 if dev_reps[4].sharpe > dev_reps[3].sharpe else 3

    best_alloc_mode = "static_33" if best_idx == 4 else "adaptive"
    w_best_all = cand_all[best_idx]
    r_dev = dev_reps[best_idx]
    w_best_d_df = pd.DataFrame(w_best_all[:d_len], index=c_d.index, columns=cols)
    w_best_h_df = pd.DataFrame(w_best_all[d_len:], index=c_h.index, columns=cols)
    r_dev_2x = replay_portfolio(c_d, v_d, f_d, w_best_d_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=2, friction_mult=2.0)
    r_dev_mk = replay_portfolio(c_d, v_d, f_d, w_best_d_df, capital_usd=config.HL_CAPITAL_USD, adv_sel_bps=1.5, latency_bars=1, use_maker=True)
    r_hld = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
    r_hld_2x = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=2, friction_mult=2.0)
    r_hld_mk = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, adv_sel_bps=1.5, latency_bars=1, use_maker=True)

    sr = psr_dsr(np.asarray(r_dev.daily_returns, dtype=np.float64), n_eff=neff)
    nw_t, nw_p = newey_west_tstat(np.asarray(r_dev.daily_returns, dtype=np.float64))
    boot_mu, boot_lo, boot_hi = stationary_bootstrap_ci(np.asarray(r_dev.daily_returns, dtype=np.float64))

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

    w_hx = w_best_h_df.shift(1).fillna(0.0)
    hr = c_h.pct_change().fillna(0.0)
    pr_h = (w_hx * hr).sum(axis=1)
    btc_col = "BTC" if "BTC" in cols else cols[0]
    btc_beta = float(np.cov(pr_h, hr[btc_col])[0, 1] / max(np.var(hr[btc_col]), 1e-12)) if pr_h.std() > 1e-12 else 0.0
    if best_alloc_mode == "static_33":
        h_alloc_arr = np.tile(np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]], dtype=np.float64), (len(c_h), 1))
    else:
        h_alloc_arr = alloc_hist[d_len:]
    h_alloc_df = pd.DataFrame(h_alloc_arr, index=c_h.index, columns=["M2_rw", "M4", "M3", "CASH"])
    per_h = c_h.index.tz_convert(None).to_period("M")
    monthly_blind = {}
    for per in per_h.unique():
        m_p = per_h == per
        monthly_blind[str(per)] = {
            "M2_rw": round(float(h_alloc_df.loc[m_p, "M2_rw"].mean()), 2),
            "M4": round(float(h_alloc_df.loc[m_p, "M4"].mean()), 2),
            "M3": round(float(h_alloc_df.loc[m_p, "M3"].mean()), 2),
            "CASH": round(float(h_alloc_df.loc[m_p, "CASH"].mean()), 2),
            "adapt_pct": round(float(((1.0 + pr_h[m_p]).prod() - 1.0) * 100.0), 1),
            "btc_pct": round(float(((1.0 + hr.loc[m_p, btc_col]).prod() - 1.0) * 100.0), 1),
        }

    metrics = {
        "family": ENSEMBLE_FAMILY,
        "assets": list(cols),
        "n_bars": n_t,
        "start_eval_ts": str(idx[start_eval]),
        "n_dev_bars": n_dev,
        "holdout_days": holdout_days,
        "resample_rule": "4h",
        "bar_minutes": BM_MIN,
        "kelly_frac": round(kf, 3),
        "deadband": DEADBAND,
        "max_asset_w": round(maf, 3),
        "max_gross_lev": round(mgl, 3),
        "max_abs_beta": round(mab, 3),
        "cvar_99_limit": round(cvl, 3),
        "avg_gross_lev": round(float(np.mean(np.sum(np.abs(w_best_all), axis=1))), 3),
        "alloc_mode": best_alloc_mode,
        "selected_candidate": cand_names[best_idx],
        "refit_every_days": REFIT_EVERY_BARS // 6,
        "decay_half_life_days": DECAY_HALF_LIFE_BARS // 6,
        "alloc_half_life_days": ALLOC_HL_BARS // 6,
        "d_star": round(d_star, 2),
        "p_min": round(float(live_m2_state["p_min"]), 3),
        "signal_coefs": {nm: round(float(live_m2_state["coef_r"][k]) * 1e4, 4) for k, nm in enumerate(ALPHA_NAMES)},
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
        "monthly_blind": monthly_blind,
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
                    params={"kelly_frac": kf, "max_gross_lev": mgl, "max_asset_w": maf, "deadband": DEADBAND if j >= 3 else 0.0, "holdout_days": holdout_days},
                    res=rj, psr=srj["psr"], dsr=srj["dsr"], pbo=pbo_val, spa_p=spa_p,
                    boot_ci_lo=loj, double_fric_bps=r_dev_2x.mean_bps if j == best_idx else 0.0,
                    neff=neff, promoted=(j == best_idx and deployable),
                    reason=reason if j == best_idx else "evaluated in adapt_full3s_kelly walk-forward audit",
                )

    tail_s = max(0, n_t - RANK_WIN_BARS)
    hist_tail = {
        "bar_idx": fb["bar_idx"][tail_s:].copy(),
        "corr_mean": corr_mean[tail_s:].copy(),
        "disp_arr": disp_arr[tail_s:].copy(),
        "ood_z": ood_z[tail_s:].copy(),
    }
    model = HLV3EnsembleModel(
        assets=list(cols),
        d_star=d_star,
        m2_state=live_m2_state,
        hist_tail=hist_tail,
        alloc_state=alloc_state,
        alloc_mode=best_alloc_mode,
        family=ENSEMBLE_FAMILY,
        deadband=DEADBAND,
        kelly_frac=kf,
        max_asset_w=maf,
        max_gross_lev=mgl,
        max_abs_beta=mab,
        cvar_99_limit=cvl,
        deployable=deployable,
        reason=reason,
        metrics=metrics,
    )

    model_id = None
    path = None
    if save_artifact:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        path = MODEL_DIR / f"{ENSEMBLE_FAMILY}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.skops"
        sha = save_hl_artifact(model, path)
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
    sql = ("SELECT id, artifact_path, sha256, deployable FROM hl_models WHERE family = %s AND data_version = %s AND gate_fingerprint = %s "
           + ("AND deployable = true " if require_deployable else "")
           + "ORDER BY id DESC LIMIT 10")
    for r in q(sql, (ENSEMBLE_FAMILY, DATA_VERSION, GATE_FINGERPRINT)):
        m = load_verified_hl_artifact(r, HLV3EnsembleModel)
        if m is not None:
            return int(r["id"]), m
    return None
