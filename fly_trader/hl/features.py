"""Strictly causal feature engineering for Hyperliquid Perpetuals v2.0.

Zero fake OHLCV proxies:
  - ``compute_multi_level_ofi`` operates strictly on real L2 snapshots (returns ``NaN`` when unavailable).
  - ``build_dollar_bars``, ``frac_diff`` (ADF-selected ``d*`` per fold), ``refresh_time_align``,
    ``hayashi_yoshida_corr``, ``roll_spread``, ``kyle_lambda``, ``amihud_illiquidity``, ``bipower_jump_ratio``,
    ``soft_vpin_quantile``, ``KalmanPairFilter``, ``rolling_pca_residuals``, ``is_macro_window``, and
    fold-locked ``RobustZScaler`` are all strictly causal with zero future lookback.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- Dollar-volume bars
def build_dollar_bars(df: pd.DataFrame, threshold_usd: float) -> pd.DataFrame:
    """Aggregate minute/tick bars into equal-dollar-volume bars (calibrated out-of-sample on rolling median)."""
    if df.empty or not math.isfinite(threshold_usd) or threshold_usd <= 0:
        return df.copy()
    rows = []
    acc_v = 0.0
    o = h = l = c = float("nan")
    buy_v = sell_v = 0.0
    t_open = t_close = None
    funding = float("nan")
    prem = float("nan")
    for r in df.itertuples(index=False):
        px = float(r.close)
        if not math.isfinite(px) or px <= 0:
            continue
        v = float(getattr(r, "vol_usd", 0.0) or 0.0)
        if acc_v == 0.0:
            t_open = r.ts
            o = float(getattr(r, "open", px))
            h = float(getattr(r, "high", px))
            l = float(getattr(r, "low", px))
            buy_v = sell_v = 0.0
        else:
            h = max(h, float(getattr(r, "high", px)))
            l = min(l, float(getattr(r, "low", px)))
        c = px
        t_close = r.ts
        acc_v += v
        bv = getattr(r, "buy_vol_usd", float("nan"))
        sv = getattr(r, "sell_vol_usd", float("nan"))
        if math.isfinite(float(bv)) and math.isfinite(float(sv)):
            buy_v += float(bv)
            sell_v += float(sv)
        f = getattr(r, "funding_1h", float("nan"))
        if math.isfinite(float(f)):
            funding = float(f)
        p = getattr(r, "premium_bps", float("nan"))
        if math.isfinite(float(p)):
            prem = float(p)
        if acc_v >= threshold_usd:
            rows.append({
                "ts_open": t_open, "ts": t_close, "open": o, "high": h, "low": l, "close": c,
                "vol_usd": acc_v, "buy_vol_usd": buy_v, "sell_vol_usd": sell_v,
                "funding_1h": funding, "premium_bps": prem,
            })
            acc_v = 0.0
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Tick-normalized multi-level OFI (real L2 only)
def compute_multi_level_ofi(
    prev_bids: list[tuple[float, float]],
    prev_asks: list[tuple[float, float]],
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
    avg_depths: list[float] | None = None,
    *,
    levels: int = 5,
    decay: float = 0.5,
) -> float:
    """Cont et al. (2014) multi-level OFI normalized by average per-level depth with exponential decay weights."""
    if not prev_bids or not prev_asks or not bids or not asks:
        return float("nan")
    L = min(levels, len(prev_bids), len(prev_asks), len(bids), len(asks))
    if L <= 0:
        return float("nan")
    total = 0.0
    w_sum = 0.0
    for m in range(L):
        pb0, qb0 = prev_bids[m]
        pb1, qb1 = bids[m]
        pa0, qa0 = prev_asks[m]
        pa1, qa1 = asks[m]
        bid_flow = (qb1 if pb1 >= pb0 else 0.0) - (qb0 if pb1 <= pb0 else 0.0)
        ask_flow = (qa1 if pa1 <= pa0 else 0.0) - (qa0 if pa1 >= pa0 else 0.0)
        ofi_m = bid_flow - ask_flow
        d_m = avg_depths[m] if (avg_depths and m < len(avg_depths) and avg_depths[m] > 1e-12) else max(0.5 * (qb0 + qa0 + qb1 + qa1) * 0.5, 1e-12)
        w = decay ** m
        total += w * (ofi_m / d_m)
        w_sum += w
    return total / max(w_sum, 1e-12)


# ---------------------------------------------------------------- Fractional differentiation + pure-numpy ADF
def frac_diff_weights(d: float, thresh: float = 1e-4, max_len: int = 512) -> np.ndarray:
    w = [1.0]
    for k in range(1, max_len):
        wk = -w[-1] * (d - k + 1.0) / k
        if abs(wk) < thresh:
            break
        w.append(wk)
    return np.asarray(w[::-1], dtype=np.float64)


def frac_diff(series: np.ndarray, d: float, thresh: float = 1e-4, max_len: int = 256) -> np.ndarray:
    """Strictly causal fixed-width window fractional differentiation (López de Prado)."""
    x = np.asarray(series, dtype=np.float64)
    w = frac_diff_weights(d, thresh=thresh, max_len=max_len)
    k = len(w)
    out = np.full(len(x), np.nan, dtype=np.float64)
    if len(x) < k:
        return out
    for i in range(k - 1, len(x)):
        win = x[i - k + 1:i + 1]
        if np.all(np.isfinite(win)):
            out[i] = float(np.dot(w, win))
    return out


def adf_tstat(series: np.ndarray, lags: int = 1) -> float:
    """Pure-numpy Augmented Dickey-Fuller t-statistic (constant + ``lags`` differences; 5% crit ~ -2.86)."""
    y = np.asarray(series, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < max(20, lags + 10):
        return 0.0
    dy = np.diff(y)
    rows = len(dy) - lags
    if rows <= lags + 5:
        return 0.0
    Y = dy[lags:]
    cols = [np.ones(rows), y[lags:lags + rows]]
    for j in range(1, lags + 1):
        cols.append(dy[lags - j:lags - j + rows])
    X = np.column_stack(cols)
    try:
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ beta
        s2 = float(np.dot(resid, resid)) / max(rows - X.shape[1], 1)
        cov = s2 * np.linalg.pinv(X.T @ X)
        se = math.sqrt(max(cov[1, 1], 1e-18))
        return float(beta[1] / se)
    except np.linalg.LinAlgError:
        return 0.0


def select_min_d_adf(series: np.ndarray, crit: float = -2.86, grid: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> float:
    """Pick smallest fractional difference order ``d*`` passing ADF stationarity strictly inside a training fold."""
    for d in grid:
        if adf_tstat(frac_diff(series, d)) < crit:
            return d
    return 1.0


# ---------------------------------------------------------------- Epps / refresh-time & Hayashi-Yoshida
def refresh_time_align(t1: np.ndarray, x1: np.ndarray, t2: np.ndarray, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synchronize two asynchronous price series onto refresh-time grid (avoids Epps effect bias)."""
    i = j = 0
    n1, n2 = len(t1), len(t2)
    out_t, out_1, out_2 = [], [], []
    last_1 = last_2 = float("nan")
    seen_1 = seen_2 = False
    while i < n1 and j < n2:
        if t1[i] <= t2[j]:
            last_1 = x1[i]; seen_1 = True; cur_t = t1[i]; i += 1
        else:
            last_2 = x2[j]; seen_2 = True; cur_t = t2[j]; j += 1
        if seen_1 and seen_2:
            out_t.append(cur_t); out_1.append(last_1); out_2.append(last_2)
            seen_1 = seen_2 = False
    return np.asarray(out_t), np.asarray(out_1), np.asarray(out_2)


def hayashi_yoshida_corr(t1: np.ndarray, p1: np.ndarray, t2: np.ndarray, p2: np.ndarray) -> float:
    """Hayashi-Yoshida asynchronous correlation estimator for overlapping return intervals."""
    if len(t1) < 3 or len(t2) < 3:
        return float("nan")
    r1 = np.diff(np.log(np.maximum(p1, 1e-12)))
    r2 = np.diff(np.log(np.maximum(p2, 1e-12)))
    v1 = float(np.dot(r1, r1))
    v2 = float(np.dot(r2, r2))
    if v1 <= 1e-18 or v2 <= 1e-18:
        return 0.0
    cov = 0.0
    j_start = 0
    for i in range(len(r1)):
        a0, a1 = t1[i], t1[i + 1]
        while j_start < len(r2) and t2[j_start + 1] <= a0:
            j_start += 1
        j = j_start
        while j < len(r2) and t2[j] < a1:
            cov += r1[i] * r2[j]
            j += 1
    return float(np.clip(cov / math.sqrt(v1 * v2), -1.0, 1.0))


# ---------------------------------------------------------------- Microstructure estimators
def roll_spread(prices: np.ndarray) -> float:
    """Roll (1984) implied bid-ask spread: ``2 * sqrt(max(0, -Cov(dp_t, dp_{t-1})))``."""
    dp = np.diff(np.asarray(prices, dtype=np.float64))
    dp = dp[np.isfinite(dp)]
    if len(dp) < 5:
        return float("nan")
    cov = float(np.cov(dp[1:], dp[:-1])[0, 1])
    return 2.0 * math.sqrt(max(0.0, -cov))


def kyle_lambda(dp: np.ndarray, signed_vol_usd: np.ndarray) -> float:
    """Kyle's lambda price-impact slope (bps per $1M signed flow)."""
    x = np.asarray(signed_vol_usd, dtype=np.float64)
    y = np.asarray(dp, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10:
        return float("nan")
    vx = float(np.var(x))
    if vx <= 1e-12:
        return 0.0
    return float(np.cov(x, y, ddof=0)[0, 1] / vx) * 1e6 * 1e4


def amihud_illiquidity(returns: np.ndarray, vol_usd: np.ndarray) -> float:
    r = np.abs(np.asarray(returns, dtype=np.float64))
    v = np.asarray(vol_usd, dtype=np.float64)
    ok = np.isfinite(r) & np.isfinite(v) & (v > 0)
    if ok.sum() < 5:
        return float("nan")
    return float(np.mean(r[ok] / v[ok])) * 1e6


def bipower_jump_ratio(returns: np.ndarray) -> float:
    """Fraction of realized variance attributable to discrete jumps (Barndorff-Nielsen & Shephard 2004)."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < 6:
        return 0.0
    rv = float(np.sum(r * r))
    if rv <= 1e-18:
        return 0.0
    bv = (math.pi / 2.0) * float(np.sum(np.abs(r[1:]) * np.abs(r[:-1]))) * (len(r) / max(len(r) - 1, 1))
    return float(np.clip((rv - bv) / rv, 0.0, 1.0))


def soft_vpin_quantile(buy_vol: np.ndarray, sell_vol: np.ndarray, window: int = 24) -> np.ndarray:
    """Rolling soft VPIN percentile rank in ``[0, 1]`` (regime/spread modifier ONLY, never binary kill-gate)."""
    b = np.nan_to_num(np.asarray(buy_vol, dtype=np.float64), nan=0.0)
    s = np.nan_to_num(np.asarray(sell_vol, dtype=np.float64), nan=0.0)
    tot = b + s
    raw = np.where(tot > 1e-9, np.abs(b - s) / np.maximum(tot, 1e-9), np.nan)
    sr = pd.Series(raw)
    vpin = sr.rolling(window, min_periods=max(4, window // 3)).mean()
    return vpin.rolling(window * 8, min_periods=window).rank(pct=True).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------- Kalman pair filter & rolling PCA residuals
@dataclass
class KalmanPairFilter:
    """Causal 2-state ``[alpha, beta]`` dynamic hedge ratio filter for cointegrated perp pairs."""
    delta: float = 1e-4
    obs_var: float = 1e-3
    theta: np.ndarray | None = None
    P: np.ndarray | None = None

    def step(self, y: float, x: float) -> tuple[float, float, float]:
        """Observe ``(y, x)`` and return ``(residual, beta, alpha)``."""
        if not (math.isfinite(y) and math.isfinite(x)):
            return float("nan"), 1.0, 0.0
        if self.theta is None or self.P is None:
            self.theta = np.array([0.0, 1.0], dtype=np.float64)
            self.P = np.eye(2, dtype=np.float64) * 1.0
        q = (self.delta / max(1.0 - self.delta, 1e-9)) * np.eye(2)
        P_pred = self.P + q
        H = np.array([1.0, x], dtype=np.float64)
        e = y - float(np.dot(H, self.theta))
        S = float(H @ P_pred @ H + self.obs_var)
        K = (P_pred @ H) / max(S, 1e-12)
        self.theta = self.theta + K * e
        self.P = (np.eye(2) - np.outer(K, H)) @ P_pred
        return float(e), float(self.theta[1]), float(self.theta[0])


def rolling_pca_residuals(returns_df: pd.DataFrame, window: int = 96, n_factors: int = 2) -> pd.DataFrame:
    """Strictly causal cross-sectional PCA factor-neutral return residuals (top ``n_factors`` eigenportfolios)."""
    vals = returns_df.to_numpy(dtype=np.float64)
    n, m = vals.shape
    out = np.full((n, m), np.nan, dtype=np.float64)
    k = max(1, min(n_factors, m - 1))
    if m < 3 or n <= window:
        return pd.DataFrame(out, index=returns_df.index, columns=returns_df.columns)
    for t in range(window, n):
        hist = vals[t - window:t]
        cur = vals[t]
        ok_cols = np.sum(np.isfinite(hist), axis=0) >= max(10, window // 2)
        ok_cols &= np.isfinite(cur)
        if ok_cols.sum() < k + 2:
            continue
        sub = np.nan_to_num(hist[:, ok_cols], nan=0.0)
        mu = sub.mean(axis=0)
        sd = np.maximum(sub.std(axis=0), 1e-8)
        Z = (sub - mu) / sd
        try:
            cov = (Z.T @ Z) / max(len(Z) - 1, 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            B = eigvecs[:, -k:]  # top k market/sector factors
            zc = (cur[ok_cols] - mu) / sd
            proj = B @ (B.T @ zc)
            resid_z = zc - proj
            out[t, ok_cols] = resid_z * sd
        except np.linalg.LinAlgError:
            continue
    return pd.DataFrame(out, index=returns_df.index, columns=returns_df.columns)


# ---------------------------------------------------------------- Macro event blackout & fold-locked scaler
def is_macro_window(ts: pd.Timestamp | float, windows_iso: list[str] | tuple[str, ...] = (), pre_min: int = 30, post_min: int = 30) -> bool:
    """Return True inside ``[event - pre_min, event + post_min]`` for scheduled Tier-1 UTC macro releases (FOMC/CPI)."""
    if not windows_iso:
        return False
    t_s = ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
    for raw in windows_iso:
        s = raw.strip()
        if not s:
            continue
        try:
            ev = pd.Timestamp(s)
            if ev.tzinfo is None:
                ev = ev.tz_localize("UTC")
            ev_s = ev.timestamp()
            if (ev_s - pre_min * 60.0) <= t_s <= (ev_s + post_min * 60.0):
                return True
        except Exception:
            continue
    return False


class RobustZScaler:
    """Fold-locked median/MAD z-score scaler (clipped to ``[-clip, +clip]``, zero future lookback)."""

    def __init__(self, clip: float = 5.0):
        self.clip = float(clip)
        self.med: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "RobustZScaler":
        arr = np.asarray(X, dtype=np.float64)
        self.med = np.nanmedian(arr, axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        mad = np.nanmedian(np.abs(arr - self.med), axis=0) * 1.4826
        sd = np.nanstd(arr, axis=0)
        self.scale = np.where(np.isfinite(mad) & (mad > 1e-9), mad, np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.med is not None and self.scale is not None, "RobustZScaler must be fit before transform"
        arr = np.asarray(X, dtype=np.float64)
        z = (arr - self.med) / self.scale
        z = np.where(np.isfinite(z), z, 0.0)
        return np.clip(z, -self.clip, self.clip)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
