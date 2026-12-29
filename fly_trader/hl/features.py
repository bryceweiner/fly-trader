"""Strictly causal feature engineering for Hyperliquid Perpetuals v2.0.

Zero fake OHLCV proxies:
  - ``frac_diff`` (ADF-selected ``d*`` per fold), ``roll_spread``, ``kyle_lambda``, ``amihud_illiquidity``,
    ``bipower_jump_ratio``, ``soft_vpin_quantile``, ``KalmanPairFilter``, ``rolling_pca_residuals``,
    ``is_macro_window``, and fold-locked ``RobustZScaler`` are all strictly causal with zero future lookback.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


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
    b = np.asarray(buy_vol, dtype=np.float64)
    s = np.asarray(sell_vol, dtype=np.float64)
    tot = b + s
    raw = np.where(np.isfinite(tot) & (tot > 1e-9), np.abs(b - s) / np.maximum(tot, 1e-9), np.nan)
    sr = pd.Series(raw)
    vpin = sr.rolling(window, min_periods=max(4, window // 3)).mean()
    return vpin.rolling(window * 8, min_periods=window).rank(pct=True).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------- Scale-invariant flow & OHLC day-trader indicators
def signed_delta_ratio(buy_vol: pd.DataFrame | pd.Series, sell_vol: pd.DataFrame | pd.Series):
    """Scale-invariant taker delta ``(buy - sell) / (buy + sell)`` with missing/zero totals masked as ``NaN``."""
    tot = (buy_vol + sell_vol).replace(0.0, np.nan)
    return ((buy_vol - sell_vol) / tot).clip(-1.0, 1.0)


def relative_volume_norm(vol_usd: pd.DataFrame | pd.Series, window: int = 42):
    """Strictly causal volume normalized by prior rolling median (immune to cross-venue liquidity scale shifts)."""
    ref = vol_usd.where(vol_usd > 0.0).rolling(window, min_periods=max(6, window // 4)).median().shift(1)
    return (vol_usd / ref.replace(0.0, np.nan)).clip(0.0, 20.0)


def true_range(high: pd.DataFrame | pd.Series, low: pd.DataFrame | pd.Series, close: pd.DataFrame | pd.Series):
    """Standard Wilder True Range using strictly causal ``prev_close``."""
    prev_c = close.shift(1)
    r1 = high - low
    r2 = (high - prev_c).abs()
    r3 = (low - prev_c).abs()
    return np.maximum(r1, np.maximum(r2.fillna(r1), r3.fillna(r1)))


def atr(high: pd.DataFrame | pd.Series, low: pd.DataFrame | pd.Series, close: pd.DataFrame | pd.Series, period: int = 14):
    """Wilder-smoothed Average True Range."""
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1.0 / max(period, 1), adjust=False, min_periods=max(2, period // 2)).mean()


def parkinson_vol(high: pd.DataFrame | pd.Series, low: pd.DataFrame | pd.Series, window: int = 20):
    """Parkinson (1980) high-low range volatility estimator (per-bar sigma)."""
    hl = np.log((high.clip(lower=1e-12)) / (low.clip(lower=1e-12))).clip(lower=0.0)
    k = 1.0 / (4.0 * math.log(2.0))
    return np.sqrt((k * hl * hl).rolling(window, min_periods=max(4, window // 3)).mean().clip(lower=0.0))


def garman_klass_vol(
    open_: pd.DataFrame | pd.Series,
    high: pd.DataFrame | pd.Series,
    low: pd.DataFrame | pd.Series,
    close: pd.DataFrame | pd.Series,
    window: int = 20,
):
    """Garman-Klass (1980) OHLC volatility estimator capturing both range and open-close drift."""
    hl = np.log(high.clip(lower=1e-12) / low.clip(lower=1e-12))
    co = np.log(close.clip(lower=1e-12) / open_.clip(lower=1e-12))
    var = 0.5 * (hl * hl) - (2.0 * math.log(2.0) - 1.0) * (co * co)
    return np.sqrt(var.rolling(window, min_periods=max(4, window // 3)).mean().clip(lower=0.0))


def candle_anatomy(
    open_: pd.DataFrame | pd.Series,
    high: pd.DataFrame | pd.Series,
    low: pd.DataFrame | pd.Series,
    close: pd.DataFrame | pd.Series,
):
    """Return ``(body_ratio, upper_wick_ratio, lower_wick_ratio, close_loc)`` bounded in ``[-1, 1]`` / ``[0, 1]``."""
    rng = (high - low).replace(0.0, np.nan)
    body_ratio = ((close - open_) / rng).clip(-1.0, 1.0)
    upper_body = np.maximum(open_, close)
    lower_body = np.minimum(open_, close)
    upper_wick = ((high - upper_body) / rng).clip(0.0, 1.0)
    lower_wick = ((lower_body - low) / rng).clip(0.0, 1.0)
    close_loc = ((close - low) / rng).clip(0.0, 1.0)
    return body_ratio, upper_wick, lower_wick, close_loc


def rsi(close: pd.DataFrame | pd.Series, period: int = 14):
    """Wilder Relative Strength Index in ``[0, 100]``."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / max(period, 1), adjust=False, min_periods=max(3, period // 2)).mean()
    avg_l = loss.ewm(alpha=1.0 / max(period, 1), adjust=False, min_periods=max(3, period // 2)).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.where(avg_l > 0.0, np.where(avg_g > 0.0, 100.0, 50.0))


def ema_spread(close: pd.DataFrame | pd.Series, fast: int = 9, slow: int = 21, norm: pd.DataFrame | pd.Series | None = None):
    """Causal EMA fast-minus-slow spread normalized by ``norm`` (typically ATR) or ``close``."""
    ef = close.ewm(span=max(2, fast), adjust=False, min_periods=max(2, fast // 2)).mean()
    es = close.ewm(span=max(3, slow), adjust=False, min_periods=max(3, slow // 2)).mean()
    denom = (norm if norm is not None else close).replace(0.0, np.nan)
    return ((ef - es) / denom).clip(-8.0, 8.0)


def macd_norm(
    close: pd.DataFrame | pd.Series,
    norm: pd.DataFrame | pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
):
    """Volatility-normalized ``(macd_line, macd_hist)``."""
    ef = close.ewm(span=fast, adjust=False, min_periods=max(3, fast // 2)).mean()
    es = close.ewm(span=slow, adjust=False, min_periods=max(4, slow // 2)).mean()
    line = ef - es
    sig = line.ewm(span=signal, adjust=False, min_periods=max(2, signal // 2)).mean()
    denom = norm.replace(0.0, np.nan)
    return (line / denom).clip(-8.0, 8.0), ((line - sig) / denom).clip(-8.0, 8.0)


def bollinger_z_and_width(close: pd.DataFrame | pd.Series, window: int = 20):
    """Causal Bollinger Band z-score ``(C - SMA) / SD`` and fractional bandwidth ``2*SD / SMA``."""
    mu = close.rolling(window, min_periods=max(5, window // 2)).mean()
    sd = close.rolling(window, min_periods=max(5, window // 2)).std().replace(0.0, np.nan)
    z = ((close - mu) / sd).clip(-5.0, 5.0)
    bw = ((2.0 * sd) / mu.replace(0.0, np.nan)).clip(0.0, 2.0)
    return z, bw


def donchian_pos(high: pd.DataFrame | pd.Series, low: pd.DataFrame | pd.Series, close: pd.DataFrame | pd.Series, window: int = 20):
    """Causal Donchian channel position in ``[0, 1]`` using prior ``window`` high/low."""
    hi = high.rolling(window, min_periods=max(4, window // 2)).max().shift(1)
    lo = low.rolling(window, min_periods=max(4, window // 2)).min().shift(1)
    rng = (hi - lo).replace(0.0, np.nan)
    return ((close - lo) / rng).clip(-0.5, 1.5)


def rolling_vwap_z(
    high: pd.DataFrame | pd.Series,
    low: pd.DataFrame | pd.Series,
    close: pd.DataFrame | pd.Series,
    vol_usd: pd.DataFrame | pd.Series,
    norm: pd.DataFrame | pd.Series,
    window: int = 96,
):
    """Causal rolling VWAP deviation ``(close - VWAP(HLC3)) / norm`` (typically ATR)."""
    tp = (high + low + close) / 3.0
    v = vol_usd.clip(lower=0.0)
    pv = (tp * v).rolling(window, min_periods=max(6, window // 4)).sum()
    vs = v.rolling(window, min_periods=max(6, window // 4)).sum().replace(0.0, np.nan)
    vwap = pv / vs
    return ((close - vwap) / norm.replace(0.0, np.nan)).clip(-8.0, 8.0)


def stoch_kd(high: pd.DataFrame | pd.Series, low: pd.DataFrame | pd.Series, close: pd.DataFrame | pd.Series, k_win: int = 14, d_win: int = 3):
    """Causal Stochastic Oscillator ``(%K, %D)`` in ``[0, 1]``."""
    hi = high.rolling(k_win, min_periods=max(4, k_win // 2)).max()
    lo = low.rolling(k_win, min_periods=max(4, k_win // 2)).min()
    rng = (hi - lo).replace(0.0, np.nan)
    k = ((close - lo) / rng).clip(0.0, 1.0)
    d = k.rolling(d_win, min_periods=1).mean()
    return k, d


def mtf_align_asof(base_index: pd.DatetimeIndex, htf_df: pd.DataFrame, htf_rule: str) -> pd.DataFrame:
    """Align open-time-labeled higher-timeframe features strictly AFTER each HTF bar closes (zero lookahead).

    An HTF row labeled ``t`` covering ``[t, t + htf_td)`` becomes visible on the base grid ONLY at ``ts >= t + htf_td``.
    """
    if htf_df.empty:
        return pd.DataFrame(index=base_index, columns=htf_df.columns, dtype=np.float64)
    shifted = htf_df.copy()
    shifted.index = shifted.index + pd.Timedelta(htf_rule)
    return shifted.reindex(base_index, method="ffill")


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
