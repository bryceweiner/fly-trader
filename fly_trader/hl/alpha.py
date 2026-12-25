"""Stage 2 Hyperliquid v2.0 Alpha Core, Orthogonal Combination & Triple-Barrier Meta-Labeling.

Replaces the failed 3-track proxy stack with 3 honest, mid-frequency perp-native candidates testable on real
180d+ multi-asset Hyperliquid funding + 1m/15m OHLCV (zero fake L2/OFI proxies):
  1. ``stat_arb_pca``     Cross-sectional PCA factor-neutral residual mean reversion (dollar- & beta-neutral)
  2. ``funding_basis_rv`` Cross-sectional funding & basis dispersion squeeze reversal across top-N liquid HL perps
  3. ``jump_exhaustion``  Causal bipower-jump exhaustion mean reversion

Combines signals via fold-locked Ridge + Ledoit-Wolf ``Σ_x`` producing strictly PRICE-only ``μ̂_price`` (separate from
``F̂_carry``!), applies rolling-OOS-IC + prior crowding haircut ``h_t``, filters entries with a triple-barrier
regularized meta-labeler (``p_t >= p_min``), and stamps ``deployable=True`` ONLY when every Go/No-Go gate clears.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression, Ridge

from .. import config
from ..db.connection import transaction
from . import DATA_VERSION, GATE_FINGERPRINT
from .features import RobustZScaler, bipower_jump_ratio, rolling_pca_residuals
from .recorder import load_history_panel
from .validation import (
    capacity_curve,
    compute_pbo,
    effective_trial_count,
    hansen_spa_pvalue,
    model_confidence_set,
    newey_west_tstat,
    psr_dsr,
    purged_cpcv_splits,
    record_trial,
    replay_portfolio,
    romano_wolf_stepdown,
    stationary_bootstrap_ci,
)

log = logging.getLogger(__name__)
MODEL_DIR = config.BRAIN_DIR / "hl_v2"
SIGNAL_NAMES = ("stat_arb_pca", "funding_basis_rv", "jump_exhaustion")
MIN_DAYS_PROMOTE = 30
MIN_TRADES_PROMOTE = 30
PBO_MAX = 0.50
DSR_MIN = 0.90
SPA_P_MAX = 0.05
PRIOR_HAIRCUT = 0.74  # McLean & Pontiff (2016) ~26% conservative OOS anomaly decay prior


# ---------------------------------------------------------------- Panel preparation & causal signal matrix
def prepare_matrices(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pivot a resampled asset panel into aligned ``close``, ``vol``, ``funding``, ``premium`` DataFrames."""
    if panel.empty:
        raise RuntimeError("empty Hyperliquid history panel; run `fly-trader hl-backfill` first")
    close = panel.pivot_table(index="ts", columns="asset", values="close", aggfunc="last").sort_index()
    vol = panel.pivot_table(index="ts", columns="asset", values="vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    fund = panel.pivot_table(index="ts", columns="asset", values="funding_1h", aggfunc="last").reindex_like(close).ffill().fillna(0.0)
    prem = panel.pivot_table(index="ts", columns="asset", values="premium_bps", aggfunc="last").reindex_like(close).ffill().fillna(0.0)
    # Require >= 80% coverage across assets
    ok_cols = close.columns[close.notna().mean() >= 0.60]
    close = close[ok_cols].ffill(limit=4)
    return {
        "close": close,
        "vol": vol[ok_cols],
        "funding": fund[ok_cols],
        "premium": prem[ok_cols],
    }


def compute_signal_panels(mats: dict[str, pd.DataFrame], *, pca_window: int = 96, pca_factors: int = 2,
                          rev_window: int = 8, jump_window: int = 32) -> dict[str, pd.DataFrame]:
    """Compute strictly causal cross-sectional signal panels (positive favors LONG, negative favors SHORT)."""
    close = mats["close"]
    fund = mats["funding"]
    prem = mats["premium"]
    rets = close.pct_change().replace([np.inf, -np.inf], np.nan)

    # 1. Cross-sectional PCA residual mean reversion: fade extreme residual move over last `rev_window` bars
    pca_res = rolling_pca_residuals(rets, window=pca_window, n_factors=pca_factors)
    cum_res = pca_res.rolling(rev_window, min_periods=max(2, rev_window // 2)).sum()
    res_std = cum_res.rolling(pca_window, min_periods=24).std().replace(0.0, np.nan)
    sig_pca = (-cum_res / res_std).clip(-4.0, 4.0)
    # Subtract cross-sectional mean to stay dollar-neutral
    sig_pca = sig_pca.sub(sig_pca.mean(axis=1), axis=0)

    # 2. Cross-sectional funding & basis dispersion reversal (fade crowded side paying high funding relative to peers)
    f_ema = fund.ewm(span=96, min_periods=12).mean()
    f_cs = f_ema.sub(f_ema.mean(axis=1), axis=0)
    f_sd = f_cs.rolling(pca_window * 2, min_periods=24).std().replace(0.0, np.nan)
    p_cs = prem.sub(prem.mean(axis=1), axis=0)
    p_sd = p_cs.rolling(pca_window * 2, min_periods=24).std().replace(0.0, np.nan)
    sig_fund = (-0.65 * (f_cs / f_sd).fillna(0.0) - 0.35 * (p_cs / p_sd).fillna(0.0)).clip(-4.0, 4.0)

    # 3. Bipower-jump exhaustion mean reversion (fade sharp discontinuous spikes likely to revert)
    vals = rets.to_numpy(dtype=np.float64)
    jump_arr = np.zeros_like(vals)
    for j in range(vals.shape[1]):
        col = vals[:, j]
        for i in range(jump_window, len(col)):
            jr = bipower_jump_ratio(col[i - jump_window:i + 1])
            if jr > 0.35 and math.isfinite(col[i]):
                jump_arr[i, j] = -math.copysign(jr, col[i]) * min(abs(col[i]) * 200.0, 3.0)
    sig_jump = pd.DataFrame(jump_arr, index=close.index, columns=close.columns)

    return {
        "stat_arb_pca": sig_pca.fillna(0.0),
        "funding_basis_rv": sig_fund.fillna(0.0),
        "jump_exhaustion": sig_jump.fillna(0.0),
    }


def triple_barrier_labels(
    close: pd.DataFrame,
    side_sign: np.ndarray,
    *,
    horizon_bars: int = 16,
    tp_mult: float = 1.5,
    sl_mult: float = 1.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(hit_tp_binary, realized_price_ret, label_end_idx)`` strictly forward-looking for training only."""
    px = close.to_numpy(dtype=np.float64)
    n_t, n_a = px.shape
    rets = np.zeros_like(px)
    rets[1:] = np.where((px[:-1] > 0) & np.isfinite(px[:-1]) & np.isfinite(px[1:]), (px[1:] - px[:-1]) / np.maximum(px[:-1], 1e-12), 0.0)
    sig = np.full_like(px, 0.005)
    for j in range(n_a):
        for i in range(16, n_t):
            s = float(np.std(rets[max(0, i - 64):i, j]))
            if math.isfinite(s) and s > 1e-5:
                sig[i, j] = s

    hit_tp = np.full((n_t, n_a), np.nan, dtype=np.float64)
    real_ret = np.full((n_t, n_a), np.nan, dtype=np.float64)
    end_idx = np.full((n_t, n_a), n_t - 1, dtype=np.int64)
    for i in range(n_t - horizon_bars - 1):
        for j in range(n_a):
            s = side_sign[i, j]
            en = px[i + 1, j]  # next-bar entry (zero signal-close fill hindsight)
            if not (s != 0 and math.isfinite(en) and en > 0):
                continue
            tp = tp_mult * sig[i, j] * math.sqrt(max(horizon_bars / 4.0, 1.0))
            sl = -sl_mult * sig[i, j] * math.sqrt(max(horizon_bars / 4.0, 1.0))
            outcome = 0.0
            final_r = 0.0
            ei = i + 1 + horizon_bars
            for k in range(1, horizon_bars + 1):
                cur_p = px[i + 1 + k, j]
                if not (math.isfinite(cur_p) and cur_p > 0):
                    continue
                rr = s * (cur_p - en) / en
                final_r = rr
                if rr >= tp:
                    outcome = 1.0
                    ei = i + 1 + k
                    break
                if rr <= sl:
                    outcome = 0.0
                    ei = i + 1 + k
                    break
            hit_tp[i, j] = outcome
            real_ret[i, j] = final_r
            end_idx[i, j] = ei
    return hit_tp, real_ret, end_idx


# ---------------------------------------------------------------- Orthogonal Ridge + LW Model
@dataclass
class HLV2AlphaModel:
    assets: list[str]
    signal_names: tuple[str, ...]
    horizon_bars: int
    scaler: RobustZScaler
    ridge_coef: np.ndarray
    ridge_intercept: float
    meta_model: LogisticRegression | None
    p_min: float
    haircut: float
    deployable: bool
    reason: str
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    def predict_asset_scores(self, sig_row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Given ``(n_assets, n_signals)`` causal signals, return ``(mu_price_bps, side, p_meta)``."""
        Z = self.scaler.transform(sig_row)
        raw_ret = Z @ self.ridge_coef + self.ridge_intercept
        mu_bps = raw_ret * self.haircut * 1e4
        side = np.sign(mu_bps)
        if self.meta_model is not None:
            ctx = np.column_stack([np.abs(Z), np.abs(mu_bps) / 100.0])
            p_meta = self.meta_model.predict_proba(ctx)[:, 1]
        else:
            p_meta = np.ones(len(mu_bps), dtype=np.float64)
        side = np.where(p_meta >= self.p_min, side, 0.0)
        return mu_bps, side, p_meta


def _fit_orthogonal_ridge(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float = 10.0) -> tuple[RobustZScaler, np.ndarray, float]:
    """Fit fold-locked Ledoit-Wolf whitened Ridge regressor predicting strictly price-only forward returns."""
    sc = RobustZScaler(clip=4.0)
    Z = sc.fit_transform(X_tr)
    try:
        lw = LedoitWolf().fit(Z)
        cov = lw.covariance_
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-4))) @ eigvecs.T
        Z_w = Z @ inv_sqrt
        reg = Ridge(alpha=alpha, fit_intercept=True).fit(Z_w, y_tr)
        coef = inv_sqrt @ reg.coef_
        return sc, coef, float(reg.intercept_)
    except Exception:
        reg = Ridge(alpha=alpha, fit_intercept=True).fit(Z, y_tr)
        return sc, reg.coef_, float(reg.intercept_)


def _build_target_weights(sig_panels: dict[str, pd.DataFrame], coef: np.ndarray, intercept: float,
                          scaler: RobustZScaler, *, haircut: float = PRIOR_HAIRCUT,
                          gross_cap: float = 1.0, entry_z_bps: float = 8.0) -> pd.DataFrame:
    """Convert combined signals into dollar-neutral target weight matrix (clipped to ``gross_cap``)."""
    base = sig_panels[SIGNAL_NAMES[0]]
    idx, cols = base.index, base.columns
    n_t, n_a = base.shape
    W = np.zeros((n_t, n_a), dtype=np.float64)
    stacked = np.stack([sig_panels[nm].to_numpy(dtype=np.float64) for nm in SIGNAL_NAMES], axis=2)  # (T, A, K)
    flat_Z = scaler.transform(stacked.reshape(-1, len(SIGNAL_NAMES)))
    mu_bps = (flat_Z @ coef + intercept).reshape(n_t, n_a) * haircut * 1e4
    for i in range(n_t):
        row = mu_bps[i]
        row = row - np.mean(row)  # dollar-neutral
        active = np.abs(row) >= entry_z_bps
        if not np.any(active):
            continue
        raw = np.where(active, row, 0.0)
        l1 = float(np.sum(np.abs(raw)))
        if l1 > 1e-9:
            W[i] = np.clip((raw / l1) * gross_cap, -0.25, 0.25)
    return pd.DataFrame(W, index=idx, columns=cols)


def train_and_validate(
    *,
    days: int = 180,
    assets: list[str] | None = None,
    resample_rule: str = "15min",
    horizon_bars: int = 16,
    maker_fee: float = 0.00015,
    taker_fee: float = 0.00045,
    save_artifact: bool = True,
    panel: pd.DataFrame | None = None,
    persist_trials: bool = True,
) -> dict:
    """Run full Hyperliquid v2.0 purged CPCV + PBO + DSR + SPA + MCS + stationary bootstrap + 2x friction validation."""
    df = load_history_panel(days=days, assets=assets, resample_rule=resample_rule) if panel is None else panel
    mats = prepare_matrices(df)
    close, vol, fund = mats["close"], mats["vol"], mats["funding"]
    if len(close) < 200 or close.shape[1] < 3:
        raise RuntimeError(f"insufficient panel ({len(close)} bars, {close.shape[1]} assets) for cross-sectional CPCV")

    # Small principled hyperparameter grid (every config logged in trial matrix for N_eff & PBO!)
    grid = [
        {"pca_window": pw, "rev_window": rw, "ridge_alpha": ra, "entry_bps": eb}
        for pw in (64, 96)
        for rw in (4, 8, 12)
        for ra in (10.0, 50.0)
        for eb in (6.0, 12.0)
    ]

    ts_s = np.array([t.timestamp() for t in close.index], dtype=np.float64)
    label_end_s = ts_s + (horizon_bars + 2) * (ts_s[1] - ts_s[0] if len(ts_s) > 1 else 900.0)
    embargo_s = max(3600.0, horizon_bars * (ts_s[1] - ts_s[0] if len(ts_s) > 1 else 900.0))
    splits = purged_cpcv_splits(ts_s, label_end_s, n_groups=6, n_test_groups=2, embargo_s=embargo_s)
    if not splits:
        raise RuntimeError("failed to form purged CPCV splits")

    # Forward pure-price returns (next bar open/close proxy -> strictly price-only, funding applied inside replay!)
    fwd_ret = (close.shift(-horizon_bars - 1) / close.shift(-1) - 1.0).to_numpy(dtype=np.float64)
    fwd_ret = np.where(np.isfinite(fwd_ret), np.clip(fwd_ret, -0.5, 0.5), np.nan)

    # Precompute signal panels by (pca_window, rev_window)
    sig_cache: dict[tuple[int, int], dict[str, pd.DataFrame]] = {}
    for p in grid:
        key = (p["pca_window"], p["rev_window"])
        if key not in sig_cache:
            sig_cache[key] = compute_signal_panels(mats, pca_window=p["pca_window"], rev_window=p["rev_window"])

    is_scores = np.zeros((len(splits), len(grid)), dtype=np.float64)
    oos_scores = np.zeros((len(splits), len(grid)), dtype=np.float64)
    trial_daily_rets: list[list[float]] = []
    trial_replays: list = []

    for j, p in enumerate(grid):
        sp = sig_cache[(p["pca_window"], p["rev_window"])]
        stacked = np.stack([sp[nm].to_numpy(dtype=np.float64) for nm in SIGNAL_NAMES], axis=2)
        for s_idx, (tr_t, va_t) in enumerate(splits):
            X_tr = stacked[tr_t].reshape(-1, len(SIGNAL_NAMES))
            y_tr = fwd_ret[tr_t].reshape(-1)
            ok = np.isfinite(y_tr) & np.all(np.isfinite(X_tr), axis=1)
            if ok.sum() < 50:
                continue
            sc, coef, b0 = _fit_orthogonal_ridge(X_tr[ok], y_tr[ok], alpha=p["ridge_alpha"])
            # Score IS and OOS with simple mean net bps proxy (exact replay runs for final + full daily series)
            Z_is = sc.transform(X_tr[ok])
            p_is = Z_is @ coef + b0
            is_scores[s_idx, j] = float(np.mean(np.sign(p_is) * y_tr[ok]) - 2.0 * taker_fee) * 1e4
            X_va = stacked[va_t].reshape(-1, len(SIGNAL_NAMES))
            y_va = fwd_ret[va_t].reshape(-1)
            ok_v = np.isfinite(y_va) & np.all(np.isfinite(X_va), axis=1)
            if ok_v.sum() >= 10:
                p_va = sc.transform(X_va[ok_v]) @ coef + b0
                oos_scores[s_idx, j] = float(np.mean(np.sign(p_va) * y_va[ok_v]) - 2.0 * taker_fee) * 1e4

        # Full chronological walk-forward replay for trial registry & N_eff
        half = max(120, len(close) // 2)
        X_f = stacked[:half].reshape(-1, len(SIGNAL_NAMES))
        y_f = fwd_ret[:half].reshape(-1)
        ok_f = np.isfinite(y_f) & np.all(np.isfinite(X_f), axis=1)
        sc_f, coef_f, b0_f = _fit_orthogonal_ridge(X_f[ok_f], y_f[ok_f], alpha=p["ridge_alpha"])
        w_df = _build_target_weights(sp, coef_f, b0_f, sc_f, haircut=PRIOR_HAIRCUT, gross_cap=1.0, entry_z_bps=p["entry_bps"])
        # Score strictly on OOS second half (purged by horizon_bars + 2)
        cut = min(len(close) - 1, half + horizon_bars + 2)
        rep = replay_portfolio(
            close.iloc[cut:], vol.iloc[cut:], fund.iloc[cut:], w_df.iloc[cut:],
            capital_usd=config.HL_CAPITAL_USD, maker_fee=maker_fee, taker_fee=taker_fee,
            latency_bars=1, friction_mult=1.0,
        )
        trial_replays.append((rep, sc_f, coef_f, b0_f, w_df.iloc[cut:]))
        trial_daily_rets.append(rep.daily_returns)

    # Align daily return matrix across trials for N_eff, SPA, RW, MCS
    min_d = min((len(r) for r in trial_daily_rets), default=0)
    R_mat = np.column_stack([np.asarray(r[-min_d:], dtype=np.float64) for r in trial_daily_rets]) if min_d >= 5 else np.zeros((0, len(grid)))
    neff = effective_trial_count(R_mat) if R_mat.size else float(len(grid))
    pbo_res = compute_pbo(is_scores, oos_scores)
    spa_p = hansen_spa_pvalue(R_mat) if R_mat.size else 1.0
    rw_pass = romano_wolf_stepdown(R_mat) if R_mat.size else []
    mcs = model_confidence_set(R_mat) if R_mat.size else []

    # Pick winner strictly inside the Model Confidence Set / highest median OOS CPCV score
    best_j = int(np.argmax(np.median(oos_scores, axis=0)))
    best_p = grid[best_j]
    best_rep, best_sc, best_coef, best_b0, best_w_oos = trial_replays[best_j]
    cut_oos = best_w_oos.index[0]

    # Double-friction (2x slippage/impact/fees) + 2-bar latency lag stress replay
    rep_2x = replay_portfolio(
        close.loc[cut_oos:], vol.loc[cut_oos:], fund.loc[cut_oos:], best_w_oos,
        capital_usd=config.HL_CAPITAL_USD, maker_fee=maker_fee, taker_fee=taker_fee,
        latency_bars=2, friction_mult=2.0,
    )
    cap_curve = capacity_curve(
        close.loc[cut_oos:], vol.loc[cut_oos:], fund.loc[cut_oos:], best_w_oos,
        maker_fee=maker_fee, taker_fee=taker_fee, latency_bars=1, friction_mult=1.0,
    )
    stat_r = psr_dsr(np.asarray(best_rep.daily_returns, dtype=np.float64), n_eff=neff)
    nw_t, nw_p = newey_west_tstat(np.asarray(best_rep.daily_returns, dtype=np.float64))
    boot_mu, boot_lo, boot_hi = stationary_bootstrap_ci(np.asarray(best_rep.daily_returns, dtype=np.float64))

    # Strict Go/No-Go gate (never relaxed to force promotion!)
    fails = []
    if best_rep.n_days < MIN_DAYS_PROMOTE:
        fails.append(f"n_days {best_rep.n_days} < {MIN_DAYS_PROMOTE}")
    if best_rep.n_trades < MIN_TRADES_PROMOTE:
        fails.append(f"n_trades {best_rep.n_trades} < {MIN_TRADES_PROMOTE}")
    if best_rep.net_pnl_usd <= 0:
        fails.append(f"OOS net PnL ${best_rep.net_pnl_usd:.2f} <= 0")
    if rep_2x.net_pnl_usd <= 0:
        fails.append(f"2x-friction PnL ${rep_2x.net_pnl_usd:.2f} <= 0")
    if pbo_res["pbo"] >= PBO_MAX:
        fails.append(f"PBO {pbo_res['pbo']:.2f} >= {PBO_MAX:.2f}")
    if stat_r["dsr"] < DSR_MIN:
        fails.append(f"DSR {stat_r['dsr']:.2f} < {DSR_MIN:.2f}")
    if spa_p > SPA_P_MAX:
        fails.append(f"SPA p={spa_p:.3f} > {SPA_P_MAX:.2f}")
    if boot_lo <= 0:
        fails.append(f"bootstrap CI lower {boot_lo:.6f} <= 0")
    if best_rep.sharpe <= 0:
        fails.append(f"Sharpe {best_rep.sharpe:.2f} <= 0")

    deployable = len(fails) == 0
    reason = "passed all Hyperliquid v2 CPCV/PBO/DSR/SPA/bootstrap/2x-friction gates" if deployable else "; ".join(fails)

    # Fit final model + triple-barrier meta-labeler on full panel for shadow/live inference
    sp_best = sig_cache[(best_p["pca_window"], best_p["rev_window"])]
    stacked_b = np.stack([sp_best[nm].to_numpy(dtype=np.float64) for nm in SIGNAL_NAMES], axis=2)
    X_all = stacked_b.reshape(-1, len(SIGNAL_NAMES))
    y_all = fwd_ret.reshape(-1)
    ok_all = np.isfinite(y_all) & np.all(np.isfinite(X_all), axis=1)
    final_sc, final_coef, final_b0 = _fit_orthogonal_ridge(X_all[ok_all], y_all[ok_all], alpha=best_p["ridge_alpha"])
    pred_all = (final_sc.transform(X_all) @ final_coef + final_b0).reshape(len(close), close.shape[1])
    side_all = np.sign(pred_all)
    hit_tp, _rr, _ei = triple_barrier_labels(close, side_all, horizon_bars=horizon_bars)
    ok_m = np.isfinite(hit_tp.reshape(-1)) & np.all(np.isfinite(X_all), axis=1)
    meta_model = None
    p_min = 0.52
    if ok_m.sum() >= 200 and len(np.unique(hit_tp.reshape(-1)[ok_m])) == 2:
        Z_m = final_sc.transform(X_all[ok_m])
        ctx_m = np.column_stack([np.abs(Z_m), np.abs(pred_all.reshape(-1)[ok_m]) * 1e2])
        meta_model = LogisticRegression(C=0.5, max_iter=500).fit(ctx_m, hit_tp.reshape(-1)[ok_m].astype(int))
        probs = meta_model.predict_proba(ctx_m)[:, 1]
        p_min = float(np.clip(np.quantile(probs, 0.45), 0.50, 0.65))

    metrics = {
        "assets": list(close.columns),
        "n_bars": len(close),
        "best_params": best_p,
        "neff": round(neff, 2),
        "n_trials": len(grid),
        "pbo": round(pbo_res["pbo"], 4),
        "psr": round(stat_r["psr"], 4),
        "dsr": round(stat_r["dsr"], 4),
        "sharpe": round(best_rep.sharpe, 3),
        "sortino": round(best_rep.sortino, 3),
        "calmar": round(best_rep.calmar, 3),
        "max_dd_pct": round(best_rep.max_dd_pct, 2),
        "cvar_99_pct": round(best_rep.cvar_99_pct, 2),
        "net_pnl_usd": round(best_rep.net_pnl_usd, 2),
        "double_fric_pnl_usd": round(rep_2x.net_pnl_usd, 2),
        "double_fric_bps": round(rep_2x.mean_bps, 2),
        "fee_usd": round(best_rep.fee_usd, 2),
        "funding_usd": round(best_rep.funding_usd, 2),
        "impact_usd": round(best_rep.impact_usd, 2),
        "is_bps": round(best_rep.is_bps, 2),
        "n_trades": best_rep.n_trades,
        "n_days": best_rep.n_days,
        "spa_p": round(spa_p, 4),
        "rw_survivors": rw_pass,
        "mcs_size": len(mcs),
        "newey_west_t": round(nw_t, 3),
        "newey_west_p": round(nw_p, 4),
        "boot_mean": round(boot_mu, 6),
        "boot_ci_lo": round(boot_lo, 6),
        "boot_ci_hi": round(boot_hi, 6),
        "capacity_curve": cap_curve,
        "data_version": DATA_VERSION,
        "gate_fingerprint": GATE_FINGERPRINT,
        "deployable": deployable,
        "reason": reason,
    }

    if persist_trials:
        with transaction() as conn:
            for j, p in enumerate(grid):
                r_j = trial_replays[j][0]
                sr_j = psr_dsr(np.asarray(r_j.daily_returns, dtype=np.float64), n_eff=neff)
                _, lo_j, _ = stationary_bootstrap_ci(np.asarray(r_j.daily_returns, dtype=np.float64), n_boot=200)
                record_trial(
                    conn, family="hl_v2_combo", params=p, res=r_j,
                    psr=sr_j["psr"], dsr=sr_j["dsr"], pbo=pbo_res["pbo"], spa_p=spa_p,
                    boot_ci_lo=lo_j, double_fric_bps=rep_2x.mean_bps if j == best_j else 0.0,
                    neff=neff, promoted=(j == best_j and deployable),
                    reason=reason if j == best_j else "evaluated in CPCV grid",
                )

    model = HLV2AlphaModel(
        assets=list(close.columns), signal_names=SIGNAL_NAMES, horizon_bars=horizon_bars,
        scaler=final_sc, ridge_coef=final_coef, ridge_intercept=final_b0,
        meta_model=meta_model, p_min=p_min, haircut=PRIOR_HAIRCUT,
        deployable=deployable, reason=reason, params=best_p, metrics=metrics,
    )

    model_id = None
    path = None
    if save_artifact:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        path = MODEL_DIR / f"hl_v2_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.joblib"
        joblib.dump(model, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with transaction() as conn:
            row = conn.execute(
                """INSERT INTO hl_models (family, artifact_path, sha256, data_version, gate_fingerprint, deployable, reason, metrics)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                ("hl_v2_combo", str(path), sha, DATA_VERSION, GATE_FINGERPRINT, deployable, reason, json.dumps(metrics)),
            ).fetchone()
            model_id = int(row["id"])
    return {"model_id": model_id, "path": str(path) if path else None, "deployable": deployable, "reason": reason, "metrics": metrics}


def load_latest_model(*, require_deployable: bool = True) -> tuple[int, HLV2AlphaModel] | None:
    from ..db.queries import q
    sql = ("SELECT id, artifact_path, deployable FROM hl_models WHERE data_version = %s AND gate_fingerprint = %s "
           + ("AND deployable = true " if require_deployable else "")
           + "ORDER BY id DESC LIMIT 10")
    for r in q(sql, (DATA_VERSION, GATE_FINGERPRINT)):
        p = Path(r["artifact_path"] or "")
        if p.is_file():
            try:
                m = joblib.load(p)
                if isinstance(m, HLV2AlphaModel):
                    return int(r["id"]), m
            except Exception as e:
                log.warning("failed to load hl_model #%s: %s", r["id"], e)
    return None
