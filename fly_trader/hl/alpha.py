"""Stage 2 Hyperliquid v2.0 Alpha Core, Orthogonal Combination & Triple-Barrier Meta-Labeling.

Perp-native, strictly causal feature set using ONLY inputs available identically in 180d history Parquets and live
``hl_bars`` (zero backtest-vs-live divergence, zero hardcoded sign flips — Ridge learns weights strictly in-fold):
  1. ``stat_arb_pca``     Cross-sectional PCA factor-neutral residual (mean reversion or continuation learned in-fold)
  2. ``ts_momentum``      Causal volatility-normalized time-series return momentum
  3. ``xsec_momentum``    Dollar-neutral cross-sectional relative-strength momentum
  4. ``funding_basis_rv`` Cross-sectional EMA funding & mark-oracle premium dispersion
  5. ``vol_adj_carry``    Volatility-normalized hourly funding carry (negative funding favors long, positive short)
  6. ``jump_exhaustion``  Causal bipower-variation jump signed score

Combines signals via fold-locked, sample-size-scaled Ridge + Ledoit-Wolf ``Σ_x`` predicting cross-sectionally demeaned
pure-PRICE forward returns (kept strictly separate from ``F̂_carry`` so Stage 3 never double-counts funding), evaluates
every ``(split, config)`` in purged CPCV using the exact thresholded, hysteresis-banded, funding-aware ``replay_portfolio``
net Sharpe (never an unthresholded ``sign(pred)`` proxy), and stamps ``deployable=True`` ONLY when every Go/No-Go gate clears.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import math
import os
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression, Ridge

from .. import config
from ..db.connection import transaction
from ..train import model_io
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
SIGNAL_NAMES: tuple[str, ...] = (
    "stat_arb_pca",
    "ts_momentum",
    "xsec_momentum",
    "funding_basis_rv",
    "vol_adj_carry",
    "jump_exhaustion",
)
MIN_DAYS_PROMOTE = 30
MIN_TRADES_PROMOTE = 30
PBO_MAX = 0.50
DSR_MIN = 0.90
SPA_P_MAX = 0.05
PRIOR_HAIRCUT = 0.74  # McLean & Pontiff (2016) ~26% conservative OOS anomaly decay prior
HL_TRUSTED_TYPES: tuple[str, ...] = (
    "fly_trader.hl.alpha.HLV2AlphaModel",
    "fly_trader.hl.ensemble.HLV3EnsembleModel",
    "fly_trader.hl.rules_engine.HLV2RulesModel",
    "fly_trader.hl.features.RobustZScaler",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
)


def bar_minutes_from_rule(rule: str) -> int:
    try:
        secs = pd.Timedelta(str(rule)).total_seconds()
        return max(1, int(round(secs / 60.0)))
    except Exception:
        return 15


def default_horizon_bars(resample_rule: str) -> int:
    bm = bar_minutes_from_rule(resample_rule)
    if bm <= 15:
        return 16   # 4 hours
    if bm <= 60:
        return 8    # 8 hours
    return 6        # 24 hours on 4h bars


# ---------------------------------------------------------------- Panel preparation & causal signal matrix
def prepare_matrices(panel: pd.DataFrame, *, min_obs: int = 12) -> dict[str, pd.DataFrame]:
    """Pivot a resampled asset panel into aligned ``close``, ``vol``, ``funding``, ``premium`` & causal ``eligible`` masks.

    Uses strictly causal per-bar asset eligibility (zero full-sample survivorship drop) and mean aggregation for
    hourly funding and premium across resampled intervals.
    """
    if panel.empty:
        raise RuntimeError("empty Hyperliquid history panel; run `fly-trader hl-backfill` first")
    close_raw = panel.pivot_table(index="ts", columns="asset", values="close", aggfunc="last").sort_index()
    ok_cols = close_raw.columns[close_raw.notna().any()]
    close_raw = close_raw[ok_cols]
    obs_count = close_raw.notna().cumsum()
    close = close_raw.ffill(limit=4)
    eligible = (obs_count >= max(1, int(min_obs))) & close.notna()
    vol = panel.pivot_table(index="ts", columns="asset", values="vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    fund = panel.pivot_table(index="ts", columns="asset", values="funding_1h", aggfunc="mean").reindex_like(close).ffill().fillna(0.0)
    prem = panel.pivot_table(index="ts", columns="asset", values="premium_bps", aggfunc="mean").reindex_like(close).ffill().fillna(0.0)
    return {
        "close": close,
        "vol": vol,
        "funding": fund,
        "premium": prem,
        "eligible": eligible,
    }


def compute_signal_panels(
    mats: dict[str, pd.DataFrame],
    *,
    pca_window: int = 96,
    pca_factors: int = 2,
    rev_window: int = 8,
    jump_window: int = 32,
    bar_minutes: int = 15,
) -> dict[str, pd.DataFrame]:
    """Compute strictly causal signal panels matching BOTH history Parquets and live ``hl_bars``."""
    close = mats["close"]
    fund = mats["funding"]
    prem = mats["premium"]
    rets = close.pct_change().replace([np.inf, -np.inf], np.nan)
    jw = max(12, min(jump_window, max(12, pca_window // 2)))

    # 1. Cross-sectional PCA factor-neutral residual (cumulative over rev_window, z-scored causally)
    pca_res = rolling_pca_residuals(rets, window=pca_window, n_factors=pca_factors)
    cum_res = pca_res.rolling(rev_window, min_periods=max(2, rev_window // 2)).sum()
    res_std = cum_res.rolling(pca_window, min_periods=max(12, pca_window // 4)).std().replace(0.0, np.nan)
    sig_pca = (-cum_res / res_std).clip(-4.0, 4.0)
    sig_pca = sig_pca.sub(sig_pca.mean(axis=1), axis=0)

    # 2 & 3. Time-series & cross-sectional volatility-normalized momentum (strictly causal)
    mom_w = max(8, rev_window * 4)
    mom_ret = close.pct_change(mom_w).replace([np.inf, -np.inf], np.nan)
    bar_sd = rets.rolling(pca_window, min_periods=max(12, pca_window // 4)).std().replace(0.0, np.nan)
    mom_z = (mom_ret / (bar_sd * math.sqrt(mom_w))).clip(-4.0, 4.0)
    sig_ts_mom = mom_z
    sig_xs_mom = mom_z.sub(mom_z.mean(axis=1), axis=0).clip(-4.0, 4.0)

    # 4. Cross-sectional funding & mark-oracle premium dispersion (contrarian crowded positioning)
    f_span = max(12, min(96, int(round(24 * 60 / max(bar_minutes, 1)))))
    stat_w = max(24, pca_window * 2)
    f_ema = fund.ewm(span=f_span, min_periods=max(6, f_span // 4)).mean()
    f_cs = f_ema.sub(f_ema.mean(axis=1), axis=0)
    f_sd = f_cs.rolling(stat_w, min_periods=max(12, pca_window // 4)).std().replace(0.0, np.nan)
    p_cs = prem.sub(prem.mean(axis=1), axis=0)
    p_sd = p_cs.rolling(stat_w, min_periods=max(12, pca_window // 4)).std().replace(0.0, np.nan)
    sig_fund = (-0.65 * (f_cs / f_sd).fillna(0.0) - 0.35 * (p_cs / p_sd).fillna(0.0)).clip(-4.0, 4.0)

    # 5. Volatility-normalized absolute carry (negative funding favors long, positive favors short)
    hr_sd = (bar_sd * math.sqrt(60.0 / max(bar_minutes, 1))).clip(lower=1e-4)
    raw_carry = -f_ema / hr_sd
    c_mu = raw_carry.rolling(stat_w, min_periods=max(12, pca_window // 4)).mean()
    c_sd = raw_carry.rolling(stat_w, min_periods=max(12, pca_window // 4)).std().replace(0.0, np.nan)
    sig_carry = ((raw_carry - c_mu) / c_sd).clip(-4.0, 4.0)

    # 6. Causal bipower-jump signed spike score (sign learned in-fold: reversion vs continuation)
    vals = rets.to_numpy(dtype=np.float64)
    jump_arr = np.zeros_like(vals)
    for j in range(vals.shape[1]):
        col = vals[:, j]
        for i in range(jw, len(col)):
            jr = bipower_jump_ratio(col[i - jw:i + 1])
            if jr > 0.35 and math.isfinite(col[i]):
                jump_arr[i, j] = -math.copysign(jr, col[i]) * min(abs(col[i]) * 200.0, 3.0)
    sig_jump = pd.DataFrame(jump_arr, index=close.index, columns=close.columns)

    return {
        "stat_arb_pca": sig_pca.fillna(0.0),
        "ts_momentum": sig_ts_mom.fillna(0.0),
        "xsec_momentum": sig_xs_mom.fillna(0.0),
        "funding_basis_rv": sig_fund.fillna(0.0),
        "vol_adj_carry": sig_carry.fillna(0.0),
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
    rets_df = pd.DataFrame(rets)
    sig_df = rets_df.rolling(64, min_periods=16).std(ddof=0).shift(1)
    sig_raw = sig_df.to_numpy(dtype=np.float64)
    sig = np.where(np.isfinite(sig_raw) & (sig_raw > 1e-5), sig_raw, 0.005)
    sig[:16, :] = 0.005

    scale_h = math.sqrt(max(horizon_bars, 1.0))
    hit_tp = np.full((n_t, n_a), np.nan, dtype=np.float64)
    real_ret = np.full((n_t, n_a), np.nan, dtype=np.float64)
    end_idx = np.full((n_t, n_a), n_t - 1, dtype=np.int64)
    for i in range(n_t - horizon_bars - 1):
        for j in range(n_a):
            s = side_sign[i, j]
            en = px[i + 1, j]  # next-bar entry (zero signal-close fill hindsight)
            if not (s != 0 and math.isfinite(en) and en > 0):
                continue
            tp = tp_mult * sig[i, j] * scale_h
            sl = -sl_mult * sig[i, j] * scale_h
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
        """Given ``(n_assets, n_signals)`` causal signals, return pure-PRICE ``(mu_price_bps, side, p_meta)``."""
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


def save_hl_artifact(obj: object, path: Path) -> str:
    """Atomically serialize an HL model artifact as pickle-free ``.skops`` and return its SHA-256 hex digest."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".skops")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        sio.dump(obj, tmp)
        untrusted = set(sio.get_untrusted_types(file=tmp)) - set(HL_TRUSTED_TYPES)
        if untrusted:
            raise model_io.UnsafeModel(f"HL artifact holds untrusted types outside HL_TRUSTED_TYPES: {sorted(untrusted)}")
        sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
        model_io._fsync_file(tmp)
        os.replace(tmp, p)
        model_io._fsync_dir(p.parent)
        return sha
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_verified_hl_artifact(row: dict, expected_type: type) -> object | None:
    """Verify ``O_NOFOLLOW`` ``BRAIN_DIR`` containment and DB ``sha256`` from one open fd (zero symlink bypass,
    zero TOCTOU) BEFORE deserializing from in-memory verified bytes.

    Prefers pickle-free ``.skops`` with strict ``HL_TRUSTED_TYPES`` allowlist; retains verified read fallback
    only for legacy ``.joblib`` artifacts.
    """
    raw_path = row.get("artifact_path") or ""
    want_sha = str(row.get("sha256") or "").strip().lower()
    if not raw_path or not want_sha:
        log.warning("hl_model #%s missing artifact_path or sha256; refusing unsafe load", row.get("id"))
        return None
    suffix = Path(raw_path).suffix.lower()
    if suffix not in (".skops", ".joblib"):
        log.warning("hl_model #%s unsupported artifact suffix %r; refusing load", row.get("id"), suffix)
        return None
    try:
        raw, _actual_sha = model_io.load_verified_bytes(
            raw_path, allow_root=config.BRAIN_DIR, expected_sha256=want_sha,
        )
        if suffix == ".skops":
            untrusted = set(sio.get_untrusted_types(data=raw)) - set(HL_TRUSTED_TYPES)
            if untrusted:
                log.warning("hl_model #%s holds untrusted skops types %s; refusing load", row.get("id"), sorted(untrusted))
                return None
            obj = sio.load(io.BytesIO(raw), trusted=list(HL_TRUSTED_TYPES))
        else:
            obj = joblib.load(io.BytesIO(raw))
        if not isinstance(obj, expected_type):
            log.warning("hl_model #%s unexpected type %s (expected %s)", row.get("id"), type(obj).__name__, expected_type.__name__)
            return None
        return obj
    except Exception as e:
        log.warning("failed verified load of hl_model #%s: %s", row.get("id"), e)
        return None


def cumulative_neff_with_trials(conn, *, data_version: str, cur_neff: float, cur_returns: np.ndarray) -> float:
    """Combine current grid ``N_eff`` with historical ``hl_trials`` rows sharing ``data_version``."""
    rows = conn.execute(
        "SELECT daily_returns, neff_at_eval FROM hl_trials WHERE data_version = %s ORDER BY id DESC LIMIT 400",
        (data_version,),
    ).fetchall()
    if not rows:
        return float(max(1.0, cur_neff))
    prior_series: list[np.ndarray] = []
    min_len = cur_returns.shape[0] if cur_returns.ndim == 2 else 0
    for r in rows:
        dr = r.get("daily_returns")
        if isinstance(dr, str):
            try:
                dr = json.loads(dr)
            except Exception:
                dr = None
        if isinstance(dr, list) and len(dr) >= 5:
            arr = np.asarray(dr, dtype=np.float64)
            if np.all(np.isfinite(arr)):
                prior_series.append(arr)
    if prior_series and cur_returns.ndim == 2 and min_len >= 5:
        use_len = min(min_len, min(len(a) for a in prior_series[-60:]))
        if use_len >= 5:
            cols = [a[-use_len:] for a in prior_series[-60:]] + [cur_returns[-use_len:, j] for j in range(cur_returns.shape[1])]
            return float(max(cur_neff, effective_trial_count(np.column_stack(cols))))
    # Fallback when historical return lengths don't overlap cleanly: count distinct prior trials conservatively
    return float(max(cur_neff, cur_neff + len(rows)))


def _oof_meta_p_min(ctx_m: np.ndarray, y_m: np.ndarray, *, lo: float = 0.50, hi: float = 0.65, q_lvl: float = 0.45) -> tuple[LogisticRegression, float]:
    """Compute ``p_min`` from chronological out-of-fold probabilities, then refit final meta-labeler on all rows."""
    split = int(len(y_m) * 0.70)
    if split >= 80 and (len(y_m) - split) >= 30 and len(np.unique(y_m[:split])) == 2:
        oof_clf = LogisticRegression(C=0.5, max_iter=500).fit(ctx_m[:split], y_m[:split])
        oof_probs = oof_clf.predict_proba(ctx_m[split:])[:, 1]
        p_min = float(np.clip(np.quantile(oof_probs, q_lvl), lo, hi))
    else:
        p_min = 0.55
    final_clf = LogisticRegression(C=0.5, max_iter=500).fit(ctx_m, y_m)
    return final_clf, p_min


def _fit_orthogonal_ridge(X_tr: np.ndarray, y_tr: np.ndarray, ridge_lambda: float = 1.0) -> tuple[RobustZScaler, np.ndarray, float]:
    """Fit fold-locked Ledoit-Wolf whitened Ridge with sample-size-invariant ``alpha = ridge_lambda * N``.

    Predicting cross-sectionally demeaned returns with ``fit_intercept=False`` eliminates directional drift bias.
    """
    sc = RobustZScaler(clip=4.0)
    Z = sc.fit_transform(X_tr)
    alpha = max(1.0, float(ridge_lambda) * float(len(y_tr)))
    try:
        lw = LedoitWolf().fit(Z)
        cov = lw.covariance_
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-4))) @ eigvecs.T
        Z_w = Z @ inv_sqrt
        reg = Ridge(alpha=alpha, fit_intercept=False).fit(Z_w, y_tr)
        coef = inv_sqrt @ reg.coef_
        return sc, coef, 0.0
    except Exception:
        reg = Ridge(alpha=alpha, fit_intercept=False).fit(Z, y_tr)
        return sc, reg.coef_, 0.0


def _fit_fold_meta_model(
    close: pd.DataFrame,
    stacked: np.ndarray,
    indices: np.ndarray,
    sc: RobustZScaler,
    coef: np.ndarray,
    b0: float,
    *,
    horizon_bars: int,
    haircut: float = PRIOR_HAIRCUT,
    eligible_arr: np.ndarray | None = None,
) -> tuple[LogisticRegression | None, float]:
    """Fit triple-barrier meta-labeler strictly inside contiguous segments of ``indices`` with ``PRIOR_HAIRCUT`` aligned to live inference."""
    segs = _contiguous_segments(indices)
    if not segs:
        return None, 0.52
    ctx_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    n_k = stacked.shape[2]
    for seg in segs:
        if len(seg) <= horizon_bars + 18:
            continue
        c_seg = close.iloc[seg]
        st_seg = stacked[seg]
        n_s, n_a, _ = st_seg.shape
        Z_seg = sc.transform(st_seg.reshape(-1, n_k))
        pred_seg = (Z_seg @ coef + b0).reshape(n_s, n_a)
        hit_tp, _rr, _ei = triple_barrier_labels(c_seg, np.sign(pred_seg), horizon_bars=horizon_bars)
        ok_m = np.isfinite(hit_tp.reshape(-1)) & np.all(np.isfinite(Z_seg), axis=1)
        if eligible_arr is not None:
            ok_m &= eligible_arr[seg].reshape(-1)
        if ok_m.sum() < 10:
            continue
        mu_bps_abs = np.abs(pred_seg.reshape(-1)[ok_m]) * float(haircut) * 1e4
        ctx_parts.append(np.column_stack([np.abs(Z_seg[ok_m]), mu_bps_abs / 100.0]))
        y_parts.append(hit_tp.reshape(-1)[ok_m].astype(int))
    if not ctx_parts:
        return None, 0.52
    ctx_m = np.vstack(ctx_parts)
    y_m = np.concatenate(y_parts)
    if len(y_m) < 120 or len(np.unique(y_m)) < 2:
        return None, 0.52
    return _oof_meta_p_min(ctx_m, y_m, lo=0.50, hi=0.65, q_lvl=0.45)


def _build_target_weights(
    stacked: np.ndarray,
    idx: pd.DatetimeIndex,
    cols: pd.Index,
    fund_arr: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    scaler: RobustZScaler,
    *,
    horizon_hours: float = 4.0,
    haircut: float = PRIOR_HAIRCUT,
    gross_cap: float = 1.0,
    entry_bps: float = 16.0,
    exit_ratio: float = 0.25,
    rebal_band: float = 0.05,
    meta_model: LogisticRegression | None = None,
    p_min: float = 0.0,
    eligible_arr: np.ndarray | None = None,
) -> pd.DataFrame:
    """Convert pure-price forecasts + funding carry + optional OOF meta-labeler into hysteresis-banded target weights.

    Score sign check: positive ``funding_1h`` charges longs and credits shorts, so net long score is
    ``demeaned(mu_price_bps) - funding_1h * horizon_hours * 1e4``.
    """
    n_t, n_a, n_k = stacked.shape
    W = np.zeros((n_t, n_a), dtype=np.float64)
    flat_Z = scaler.transform(stacked.reshape(-1, n_k))
    mu_price_bps = (flat_Z @ coef + intercept).reshape(n_t, n_a) * haircut * 1e4
    if eligible_arr is not None:
        elig = np.asarray(eligible_arr, dtype=bool)
        mu_for_mean = np.where(elig, mu_price_bps, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            row_mu = np.nanmean(mu_for_mean, axis=1, keepdims=True)
        mu_price_cs = np.where(elig, mu_price_bps - np.where(np.isfinite(row_mu), row_mu, 0.0), 0.0)
    else:
        elig = None
        mu_price_cs = mu_price_bps - np.mean(mu_price_bps, axis=1, keepdims=True)
    if meta_model is not None:
        ctx = np.column_stack([np.abs(flat_Z), np.abs(mu_price_bps.reshape(-1)) / 100.0])
        p_meta = meta_model.predict_proba(ctx)[:, 1].reshape(n_t, n_a)
    else:
        p_meta = None
    fund_carry_bps = np.nan_to_num(fund_arr, nan=0.0) * horizon_hours * 1e4
    score_bps = mu_price_cs - fund_carry_bps
    exit_bps = entry_bps * exit_ratio
    prev_w = np.zeros(n_a, dtype=np.float64)

    for i in range(n_t):
        sc_row = score_bps[i]
        keep = (prev_w != 0.0) & (np.sign(sc_row) == np.sign(prev_w)) & (np.abs(sc_row) >= exit_bps)
        enter = np.abs(sc_row) >= entry_bps
        if p_meta is not None:
            enter &= (p_meta[i] >= p_min)
        active = keep | enter
        if elig is not None:
            active &= elig[i]
        if not np.any(active):
            prev_w = np.zeros(n_a, dtype=np.float64)
            continue
        raw = np.where(active, sc_row, 0.0)
        l1 = float(np.sum(np.abs(raw)))
        cand = np.clip((raw / l1) * gross_cap, -0.25, 0.25) if l1 > 1e-9 else np.zeros(n_a, dtype=np.float64)
        # Rebalance band: hold prior weight when sign matches and delta is below band to avoid fee burn
        same_sign = (prev_w != 0.0) & (np.sign(cand) == np.sign(prev_w))
        hold_mask = same_sign & (np.abs(cand - prev_w) < rebal_band)
        new_w = np.where(hold_mask, prev_w, cand)
        W[i] = new_w
        prev_w = new_w
    return pd.DataFrame(W, index=idx, columns=cols)


def _contiguous_segments(indices: np.ndarray) -> list[np.ndarray]:
    if len(indices) == 0:
        return []
    sorted_idx = np.sort(indices)
    breaks = np.where(np.diff(sorted_idx) > 1)[0] + 1
    return [seg for seg in np.split(sorted_idx, breaks) if len(seg) >= 4]


def _score_segments_sharpe(
    close: pd.DataFrame,
    vol: pd.DataFrame,
    fund: pd.DataFrame,
    stacked: np.ndarray,
    fund_arr: np.ndarray,
    indices: np.ndarray,
    sc: RobustZScaler,
    coef: np.ndarray,
    b0: float,
    *,
    horizon_hours: float,
    entry_bps: float,
    maker_fee: float,
    taker_fee: float,
    meta_model: LogisticRegression | None = None,
    p_min: float = 0.0,
    eligible_arr: np.ndarray | None = None,
) -> float:
    """Compute exact risk-adjusted net Sharpe across contiguous CPCV segments using ``replay_portfolio``."""
    segs = _contiguous_segments(indices)
    if not segs:
        return -10.0
    d_rets: list[float] = []
    for seg in segs:
        w_seg = _build_target_weights(
            stacked[seg], close.index[seg], close.columns, fund_arr[seg], coef, b0, sc,
            horizon_hours=horizon_hours, haircut=PRIOR_HAIRCUT, gross_cap=1.0, entry_bps=entry_bps,
            meta_model=meta_model, p_min=p_min,
            eligible_arr=eligible_arr[seg] if eligible_arr is not None else None,
        )
        rep = replay_portfolio(
            close.iloc[seg], vol.iloc[seg], fund.iloc[seg], w_seg,
            capital_usd=config.HL_CAPITAL_USD, maker_fee=maker_fee, taker_fee=taker_fee,
            latency_bars=1, friction_mult=1.0,
        )
        d_rets.extend(rep.daily_returns)
    if len(d_rets) < 3:
        return 0.0
    r_arr = np.asarray(d_rets, dtype=np.float64)
    sd = float(r_arr.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float((r_arr.mean() / sd) * math.sqrt(365.0))


def train_and_validate(
    *,
    days: int = 180,
    assets: list[str] | None = None,
    resample_rule: str = "15min",
    horizon_bars: int | None = None,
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
    bar_minutes = bar_minutes_from_rule(resample_rule)
    if horizon_bars is None:
        horizon_bars = default_horizon_bars(resample_rule)
    horizon_hours = float(horizon_bars * bar_minutes) / 60.0
    if len(close) < 200 or close.shape[1] < 3:
        raise RuntimeError(f"insufficient panel ({len(close)} bars, {close.shape[1]} assets) for cross-sectional CPCV")

    # Scale rolling windows cleanly to available bar depth so 4h bars never starve on window warm-up
    pca_windows = (32, 64) if len(close) < 1500 else (64, 128)
    # Taker round-trip (~9 bps fee + ~2 bps half-spread + impact) is ~12-14 bps; never test below-cost hurdles!
    grid = [
        {
            "pca_window": pw,
            "rev_window": rw,
            "ridge_lambda": rl,
            "entry_bps": eb,
            "resample_rule": resample_rule,
            "horizon_bars": horizon_bars,
        }
        for pw in pca_windows
        for rw in (4, 12)
        for rl in (0.25, 1.5)
        for eb in (16.0, 28.0, 45.0)
    ]

    # Reserve an untouched chronological holdout OUTSIDE CPCV winner selection
    n_dev = max(140, int(len(close) * 0.80))
    if len(close) - n_dev < max(40, horizon_bars * 2):
        n_dev = max(120, len(close) - max(horizon_bars + 4, 24))
    bar_s = float(bar_minutes * 60)
    ts_s = np.array([t.timestamp() for t in close.index[:n_dev]], dtype=np.float64)
    label_end_s = ts_s + (horizon_bars + 2) * bar_s
    embargo_s = max(3600.0, horizon_bars * bar_s)
    splits = purged_cpcv_splits(ts_s, label_end_s, n_groups=6, n_test_groups=2, embargo_s=embargo_s)
    if not splits:
        raise RuntimeError("failed to form purged CPCV splits")

    # Forward pure-price returns, cross-sectionally demeaned over causally eligible assets
    elig_arr = mats["eligible"].to_numpy(dtype=bool) if "eligible" in mats else close.notna().to_numpy(dtype=bool)
    raw_fwd = (close.shift(-horizon_bars - 1) / close.shift(-1) - 1.0).to_numpy(dtype=np.float64)
    raw_fwd = np.where(np.isfinite(raw_fwd) & elig_arr, np.clip(raw_fwd, -0.5, 0.5), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        row_mu = np.nanmean(raw_fwd, axis=1, keepdims=True)
    fwd_ret_cs = raw_fwd - np.where(np.isfinite(row_mu), row_mu, 0.0)
    fund_arr = fund.to_numpy(dtype=np.float64)

    sig_cache: dict[tuple[int, int], tuple[dict[str, pd.DataFrame], np.ndarray]] = {}
    for p in grid:
        key = (p["pca_window"], p["rev_window"])
        if key not in sig_cache:
            sp = compute_signal_panels(mats, pca_window=p["pca_window"], rev_window=p["rev_window"], bar_minutes=bar_minutes)
            arr = np.stack([sp[nm].to_numpy(dtype=np.float64) for nm in SIGNAL_NAMES], axis=2)
            sig_cache[key] = (sp, arr)

    is_scores = np.zeros((len(splits), len(grid)), dtype=np.float64)
    oos_scores = np.zeros((len(splits), len(grid)), dtype=np.float64)
    trial_daily_rets: list[list[float]] = []
    trial_replays: list = []

    half = max(120, n_dev)
    cut = min(len(close) - 1, half + horizon_bars + 2)
    # Cache per-(pca_window, rev_window, ridge_lambda, split_or_holdout) Ridge + OOF meta-model fits so entry_bps
    # grid sweeps reuse the exact same strictly-in-fold Ridge + OOF meta-labeler without redundant refits.
    fold_fit_cache: dict[tuple, tuple[RobustZScaler, np.ndarray, float, LogisticRegression | None, float]] = {}
    for j, p in enumerate(grid):
        _sp, stacked = sig_cache[(p["pca_window"], p["rev_window"])]
        base_key = (p["pca_window"], p["rev_window"], p["ridge_lambda"])
        for s_idx, (tr_t, va_t) in enumerate(splits):
            fk = (*base_key, "split", s_idx)
            if fk not in fold_fit_cache:
                X_tr = stacked[tr_t].reshape(-1, len(SIGNAL_NAMES))
                y_tr = fwd_ret_cs[tr_t].reshape(-1)
                ok = np.isfinite(y_tr) & np.all(np.isfinite(X_tr), axis=1) & elig_arr[tr_t].reshape(-1)
                if ok.sum() < 50:
                    fold_fit_cache[fk] = None  # type: ignore[assignment]
                else:
                    sc, coef, b0 = _fit_orthogonal_ridge(X_tr[ok], y_tr[ok], ridge_lambda=p["ridge_lambda"])
                    meta_s, pmin_s = _fit_fold_meta_model(
                        close, stacked, tr_t, sc, coef, b0,
                        horizon_bars=horizon_bars, haircut=PRIOR_HAIRCUT, eligible_arr=elig_arr,
                    )
                    fold_fit_cache[fk] = (sc, coef, b0, meta_s, pmin_s)
            fit_s = fold_fit_cache[fk]
            if fit_s is None:
                continue
            sc, coef, b0, meta_s, pmin_s = fit_s
            is_scores[s_idx, j] = _score_segments_sharpe(
                close, vol, fund, stacked, fund_arr, tr_t, sc, coef, b0,
                horizon_hours=horizon_hours, entry_bps=p["entry_bps"], maker_fee=maker_fee, taker_fee=taker_fee,
                meta_model=meta_s, p_min=pmin_s, eligible_arr=elig_arr,
            )
            oos_scores[s_idx, j] = _score_segments_sharpe(
                close, vol, fund, stacked, fund_arr, va_t, sc, coef, b0,
                horizon_hours=horizon_hours, entry_bps=p["entry_bps"], maker_fee=maker_fee, taker_fee=taker_fee,
                meta_model=meta_s, p_min=pmin_s, eligible_arr=elig_arr,
            )

        # Untouched chronological holdout replay (strictly after n_dev + purge, WITH OOF meta_model!)
        hk = (*base_key, "holdout")
        if hk not in fold_fit_cache:
            X_f = stacked[:half].reshape(-1, len(SIGNAL_NAMES))
            y_f = fwd_ret_cs[:half].reshape(-1)
            ok_f = np.isfinite(y_f) & np.all(np.isfinite(X_f), axis=1) & elig_arr[:half].reshape(-1)
            sc_f, coef_f, b0_f = _fit_orthogonal_ridge(X_f[ok_f], y_f[ok_f], ridge_lambda=p["ridge_lambda"])
            meta_f, pmin_f = _fit_fold_meta_model(
                close, stacked, np.arange(half), sc_f, coef_f, b0_f,
                horizon_bars=horizon_bars, haircut=PRIOR_HAIRCUT, eligible_arr=elig_arr,
            )
            fold_fit_cache[hk] = (sc_f, coef_f, b0_f, meta_f, pmin_f)
        sc_f, coef_f, b0_f, meta_f, pmin_f = fold_fit_cache[hk]
        w_oos = _build_target_weights(
            stacked[cut:], close.index[cut:], close.columns, fund_arr[cut:], coef_f, b0_f, sc_f,
            horizon_hours=horizon_hours, haircut=PRIOR_HAIRCUT, gross_cap=1.0, entry_bps=p["entry_bps"],
            meta_model=meta_f, p_min=pmin_f, eligible_arr=elig_arr[cut:],
        )
        rep = replay_portfolio(
            close.iloc[cut:], vol.iloc[cut:], fund.iloc[cut:], w_oos,
            capital_usd=config.HL_CAPITAL_USD, maker_fee=maker_fee, taker_fee=taker_fee,
            latency_bars=1, friction_mult=1.0,
        )
        trial_replays.append((rep, sc_f, coef_f, b0_f, w_oos))
        trial_daily_rets.append(rep.daily_returns)

    min_d = min((len(r) for r in trial_daily_rets), default=0)
    R_mat = np.column_stack([np.asarray(r[-min_d:], dtype=np.float64) for r in trial_daily_rets]) if min_d >= 5 else np.zeros((0, len(grid)))
    neff = effective_trial_count(R_mat) if R_mat.size else float(len(grid))
    if persist_trials:
        with transaction() as conn:
            neff = cumulative_neff_with_trials(conn, data_version=DATA_VERSION, cur_neff=neff, cur_returns=R_mat)
    pbo_res = compute_pbo(is_scores, oos_scores)
    spa_p = hansen_spa_pvalue(R_mat) if R_mat.size else 1.0
    rw_pass = romano_wolf_stepdown(R_mat) if R_mat.size else []
    mcs = model_confidence_set(R_mat) if R_mat.size else []

    # Rank strictly by median OOS CPCV net Sharpe, tie-breaking toward higher entry hurdle (lower turnover)
    med_oos = np.median(oos_scores, axis=0)
    best_j = max(range(len(grid)), key=lambda idx_j: (round(float(med_oos[idx_j]), 6), float(grid[idx_j]["entry_bps"])))
    best_p = grid[best_j]
    best_rep, _best_sc, _best_coef, _best_b0, best_w_oos = trial_replays[best_j]
    cut_oos = best_w_oos.index[0]

    # Double-friction (2x taker fees/spread/impact) + 2-bar latency stress replay
    rep_2x = replay_portfolio(
        close.loc[cut_oos:], vol.loc[cut_oos:], fund.loc[cut_oos:], best_w_oos,
        capital_usd=config.HL_CAPITAL_USD, maker_fee=maker_fee, taker_fee=taker_fee,
        latency_bars=2, friction_mult=2.0,
    )
    # Informational maker-adjusted replay (includes explicit adverse selection; NEVER replaces taker promotion gate!)
    rep_maker = replay_portfolio(
        close.loc[cut_oos:], vol.loc[cut_oos:], fund.loc[cut_oos:], best_w_oos,
        capital_usd=config.HL_CAPITAL_USD, maker_fee=maker_fee, taker_fee=taker_fee,
        adv_sel_bps=1.5, latency_bars=1, friction_mult=1.0, use_maker=True,
    )
    cap_curve = capacity_curve(
        close.loc[cut_oos:], vol.loc[cut_oos:], fund.loc[cut_oos:], best_w_oos,
        maker_fee=maker_fee, taker_fee=taker_fee, latency_bars=1, friction_mult=1.0,
    )
    stat_r = psr_dsr(np.asarray(best_rep.daily_returns, dtype=np.float64), n_eff=neff)
    nw_t, nw_p = newey_west_tstat(np.asarray(best_rep.daily_returns, dtype=np.float64))
    boot_mu, boot_lo, boot_hi = stationary_bootstrap_ci(np.asarray(best_rep.daily_returns, dtype=np.float64))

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
    if stat_r["psr"] < DSR_MIN:
        fails.append(f"PSR {stat_r['psr']:.2f} < {DSR_MIN:.2f}")
    if stat_r["dsr"] < DSR_MIN:
        fails.append(f"DSR {stat_r['dsr']:.2f} < {DSR_MIN:.2f}")
    if spa_p > SPA_P_MAX:
        fails.append(f"SPA p={spa_p:.3f} > {SPA_P_MAX:.2f}")
    if best_j not in rw_pass:
        fails.append("did not survive Romano-Wolf FWER 5%")
    if boot_lo <= 0:
        fails.append(f"bootstrap CI lower {boot_lo:.6f} <= 0")
    if best_rep.sharpe <= 0:
        fails.append(f"Sharpe {best_rep.sharpe:.2f} <= 0")

    deployable = len(fails) == 0
    reason = "passed all Hyperliquid v2 CPCV/PBO/DSR/SPA/bootstrap/2x-friction gates" if deployable else "; ".join(fails)

    # Fit final model + triple-barrier meta-labeler on full panel (applying PRIOR_HAIRCUT identically to inference!)
    _sp_best, stacked_b = sig_cache[(best_p["pca_window"], best_p["rev_window"])]
    X_all = stacked_b.reshape(-1, len(SIGNAL_NAMES))
    y_all = fwd_ret_cs.reshape(-1)
    ok_all = np.isfinite(y_all) & np.all(np.isfinite(X_all), axis=1) & elig_arr.reshape(-1)
    final_sc, final_coef, final_b0 = _fit_orthogonal_ridge(X_all[ok_all], y_all[ok_all], ridge_lambda=best_p["ridge_lambda"])
    meta_model, p_min = _fit_fold_meta_model(
        close, stacked_b, np.arange(len(close)), final_sc, final_coef, final_b0,
        horizon_bars=horizon_bars, haircut=PRIOR_HAIRCUT, eligible_arr=elig_arr,
    )

    gross_price_pnl = best_rep.net_pnl_usd + best_rep.fee_usd + best_rep.impact_usd - best_rep.funding_usd
    metrics = {
        "assets": list(close.columns),
        "n_bars": len(close),
        "resample_rule": resample_rule,
        "bar_minutes": bar_minutes,
        "horizon_bars": horizon_bars,
        "horizon_hours": round(horizon_hours, 2),
        "best_params": best_p,
        "signal_coefs": {nm: round(float(final_coef[k]) * 1e4, 4) for k, nm in enumerate(SIGNAL_NAMES)},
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
        "gross_price_pnl_usd": round(gross_price_pnl, 2),
        "mean_bps": round(best_rep.mean_bps, 2),
        "double_fric_pnl_usd": round(rep_2x.net_pnl_usd, 2),
        "double_fric_bps": round(rep_2x.mean_bps, 2),
        "maker_net_pnl_usd": round(rep_maker.net_pnl_usd, 2),
        "maker_sharpe": round(rep_maker.sharpe, 3),
        "maker_mean_bps": round(rep_maker.mean_bps, 2),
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
                    conn, family=f"hl_v2_{resample_rule}", params=p, res=r_j,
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
        path = MODEL_DIR / f"hl_v2_{resample_rule}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.skops"
        sha = save_hl_artifact(model, path)
        with transaction() as conn:
            row = conn.execute(
                """INSERT INTO hl_models (family, artifact_path, sha256, data_version, gate_fingerprint, deployable, reason, metrics)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                (f"hl_v2_{resample_rule}", str(path), sha, DATA_VERSION, GATE_FINGERPRINT, deployable, reason, json.dumps(metrics)),
            ).fetchone()
            model_id = int(row["id"])
    return {"model_id": model_id, "path": str(path) if path else None, "deployable": deployable, "reason": reason, "metrics": metrics}


def load_latest_model(*, require_deployable: bool = True) -> tuple[int, HLV2AlphaModel] | None:
    from ..db.queries import q
    sql = ("SELECT id, artifact_path, sha256, deployable FROM hl_models WHERE data_version = %s AND gate_fingerprint = %s "
           + ("AND deployable = true " if require_deployable else "")
           + "ORDER BY id DESC LIMIT 10")
    for r in q(sql, (DATA_VERSION, GATE_FINGERPRINT)):
        m = load_verified_hl_artifact(r, HLV2AlphaModel)
        if m is not None:
            return int(r["id"]), m
    return None
