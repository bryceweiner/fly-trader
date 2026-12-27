"""Zero-repaint, strictly causal TradingView + ForexFactory TMS (#334035) indicator library.

Every function operates purely on completed bar history up to index ``t``:
  - Higher-timeframe alignments use ``mtf_align_asof`` (visible only after HTF close).
  - Fractals and swing pivots (BOS/CHoCH/OB/double-tap) are delayed by ``pivot_len`` confirming right bars.
  - Ichimoku cloud comparisons shift Senkou Span A/B forward by ``disp`` (evaluated from ``t - disp``).
  - Truncating the final ``k`` rows of input NEVER changes any output at index ``< len - k``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .features import rsi as _wilder_rsi


# ---------------------------------------------------------------- Primitive causal smoothers
def sma(df: pd.DataFrame, length: int) -> pd.DataFrame:
    return df.rolling(max(1, int(length)), min_periods=max(1, int(length))).mean()


def ema(df: pd.DataFrame, length: int) -> pd.DataFrame:
    n = max(1, int(length))
    return df.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(df: pd.DataFrame, length: int) -> pd.DataFrame:
    """Wilder's RMA (``alpha = 1 / length``), matching TradingView ``ta.rma``."""
    n = max(1, int(length))
    return df.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def wma(df: pd.DataFrame, length: int) -> pd.DataFrame:
    n = max(1, int(length))
    weights = np.arange(1, n + 1, dtype=np.float64)
    w_sum = float(weights.sum())
    arr = df.to_numpy(dtype=np.float64)
    out = np.full_like(arr, np.nan)
    if arr.shape[0] >= n:
        for t in range(n - 1, arr.shape[0]):
            win = arr[t - n + 1:t + 1]
            ok = np.all(np.isfinite(win), axis=0)
            if np.any(ok):
                out[t, ok] = (weights @ win[:, ok]) / w_sum
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def stdev(df: pd.DataFrame, length: int) -> pd.DataFrame:
    """Population rolling std (``ddof=0``), matching TradingView ``ta.stdev``."""
    n = max(1, int(length))
    return df.rolling(n, min_periods=n).std(ddof=0)


def linreg_endpoint(df: pd.DataFrame, length: int) -> pd.DataFrame:
    """Exact causal OLS endpoint matching TradingView ``ta.linreg(src, length, 0)``."""
    n = max(2, int(length))
    x = np.arange(n, dtype=np.float64)
    xm = x - x.mean()
    denom = float(np.sum(xm * xm))
    # Weight vector w_i such that sum(w_i * y_i) = intercept + slope * (n - 1)
    w = (1.0 / n) + (xm * (n - 1 - x.mean())) / denom
    arr = df.to_numpy(dtype=np.float64)
    out = np.full_like(arr, np.nan)
    if arr.shape[0] >= n:
        for t in range(n - 1, arr.shape[0]):
            win = arr[t - n + 1:t + 1]
            ok = np.all(np.isfinite(win), axis=0)
            if np.any(ok):
                out[t, ok] = w @ win[:, ok]
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def true_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    pc = close.shift(1)
    return pd.DataFrame(
        np.fmax(np.fmax((high - low).to_numpy(float), (high - pc).abs().to_numpy(float)), (low - pc).abs().to_numpy(float)),
        index=close.index, columns=close.columns,
    )


def wilder_atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    return rma(true_range(high, low, close), length)


# ---------------------------------------------------------------- A. ForexFactory #334035 — TMS Day Charts (Britpip7)
def heiken_ashi_apb(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Causal Synergy APB / Heiken Ashi candles, flip run-length, wick symmetry, and ATR(1)/ATR(7) ratio."""
    o = open_.to_numpy(dtype=np.float64)
    h = high.to_numpy(dtype=np.float64)
    l = low.to_numpy(dtype=np.float64)
    c = close.to_numpy(dtype=np.float64)
    n_t, n_a = c.shape
    ha_c = 0.25 * (o + h + l + c)
    ha_o = np.full_like(ha_c, np.nan)
    ha_o[0] = np.where(np.isfinite(o[0]) & np.isfinite(c[0]), 0.5 * (o[0] + c[0]), np.nan)
    for t in range(1, n_t):
        prev_o = ha_o[t - 1]
        prev_c = ha_c[t - 1]
        cur_seed = 0.5 * (o[t] + c[t])
        ha_o[t] = np.where(np.isfinite(prev_o) & np.isfinite(prev_c), 0.5 * (prev_o + prev_c), cur_seed)
    ha_h = np.fmax(h, np.fmax(ha_o, ha_c))
    ha_l = np.fmin(l, np.fmin(ha_o, ha_c))
    ha_col = np.where(ha_c > ha_o, 1.0, np.where(ha_c < ha_o, -1.0, 0.0))
    run_len = np.zeros_like(ha_col)
    for t in range(n_t):
        if t == 0:
            run_len[t] = np.where(ha_col[t] != 0, 1.0, 0.0)
        else:
            same = (ha_col[t] != 0) & (ha_col[t] == ha_col[t - 1])
            run_len[t] = np.where(same, run_len[t - 1] + 1.0, np.where(ha_col[t] != 0, 1.0, 0.0))
    rng = np.maximum(ha_h - ha_l, 1e-12)
    body_r = np.abs(ha_c - ha_o) / rng
    up_w = (ha_h - np.fmax(ha_o, ha_c)) / rng
    lo_w = (np.fmin(ha_o, ha_c) - ha_l) / rng
    wick_sym = 1.0 - np.abs(up_w - lo_w)
    atr1 = true_range(high, low, close)
    atr7 = wilder_atr(high, low, close, 7).replace(0.0, np.nan)
    idx, cols = close.index, close.columns
    return {
        "ha_open": pd.DataFrame(ha_o, index=idx, columns=cols),
        "ha_high": pd.DataFrame(ha_h, index=idx, columns=cols),
        "ha_low": pd.DataFrame(ha_l, index=idx, columns=cols),
        "ha_close": pd.DataFrame(ha_c, index=idx, columns=cols),
        "ha_color": pd.DataFrame(ha_col, index=idx, columns=cols),
        "ha_run_len": pd.DataFrame(run_len, index=idx, columns=cols),
        "ha_body_ratio": pd.DataFrame(body_r, index=idx, columns=cols),
        "ha_wick_sym": pd.DataFrame(wick_sym, index=idx, columns=cols),
        "atr1_atr7_ratio": (atr1 / atr7).clip(0.0, 10.0),
        "atr7": wilder_atr(high, low, close, 7),
    }


def tdi(
    close: pd.DataFrame,
    *,
    rsi_len: int = 13,
    price_len: int = 2,
    signal_len: int = 7,
    band_len: int = 34,
    bb_mult: float = 1.6185,
) -> dict[str, pd.DataFrame]:
    """Traders Dynamic Index (13, 2, 7, 34) with Britpip7 slope, hook, MBL bounce, and 32/68 sharkfin rules."""
    r = _wilder_rsi(close, period=rsi_len)
    green = sma(r, price_len)
    red = sma(r, signal_len)
    yellow = sma(r, band_len)
    sd = stdev(r, band_len)
    vb_hi = yellow + bb_mult * sd
    vb_lo = yellow - bb_mult * sd
    red_slope = red - red.shift(1)
    green_slope = green - green.shift(1)
    cross_up = (green > red) & (green.shift(1) <= red.shift(1))
    cross_dn = (green < red) & (green.shift(1) >= red.shift(1))
    # Sharkfin: green pierces VB outside 68/32 extreme and hooks back inside
    sharkfin_dn = ((green.shift(1) > vb_hi.shift(1)) & (green.shift(1) >= 68.0) & (green < green.shift(1)))
    sharkfin_up = ((green.shift(1) < vb_lo.shift(1)) & (green.shift(1) <= 32.0) & (green > green.shift(1)))
    # Hook reversal from extreme zones (even slightly inside VB)
    hook_dn = (green.shift(1) >= 68.0) & (green < green.shift(1))
    hook_up = (green.shift(1) <= 32.0) & (green > green.shift(1))
    # Bounce off yellow Market Base Line
    mbl_bounce_up = (green > yellow) & (green.shift(1) <= yellow.shift(1) + 2.0) & (green.shift(1) >= yellow.shift(1) - 3.0) & (green_slope > 0)
    mbl_bounce_dn = (green < yellow) & (green.shift(1) >= yellow.shift(1) - 2.0) & (green.shift(1) <= yellow.shift(1) + 3.0) & (green_slope < 0)
    return {
        "green": green, "red": red, "yellow": yellow,
        "vb_high": vb_hi, "vb_low": vb_lo,
        "red_slope": red_slope, "green_slope": green_slope,
        "cross_up": cross_up.fillna(False), "cross_dn": cross_dn.fillna(False),
        "sharkfin_up": sharkfin_up.fillna(False), "sharkfin_dn": sharkfin_dn.fillna(False),
        "hook_up": hook_up.fillna(False), "hook_dn": hook_dn.fillna(False),
        "mbl_bounce_up": mbl_bounce_up.fillna(False), "mbl_bounce_dn": mbl_bounce_dn.fillna(False),
    }


def ema_shifted(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, length: int = 5, shift: int = 2, use_typical: bool = True) -> pd.DataFrame:
    src = (high + low + close) / 3.0 if use_typical else close
    return ema(src, length).shift(max(0, int(shift)))


def stoch_full(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, k_len: int = 8, smooth_k: int = 3, smooth_d: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    ll = low.rolling(k_len, min_periods=k_len).min()
    hh = high.rolling(k_len, min_periods=k_len).max()
    raw_k = 100.0 * (close - ll) / (hh - ll).replace(0.0, np.nan)
    k = sma(raw_k.clip(0.0, 100.0), smooth_k)
    d = sma(k, smooth_d)
    return k, d


def candle_reversal_patterns(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Deterministic causal single/two-bar reversal patterns (Britpip7 #6434367 guideline #7)."""
    rng = (high - low).replace(0.0, np.nan)
    body = (close - open_).abs()
    up_w = high - np.fmax(open_, close)
    lo_w = np.fmin(open_, close) - low
    doji = (body / rng) <= 0.15
    hammer = (lo_w >= 2.0 * body.clip(lower=1e-12)) & (up_w <= 0.25 * rng) & (body / rng >= 0.05)
    shooting_star = (up_w >= 2.0 * body.clip(lower=1e-12)) & (lo_w <= 0.25 * rng) & (body / rng >= 0.05)
    inside_bar = (high < high.shift(1)) & (low > low.shift(1))
    bull_engulf = (close > open_) & (close.shift(1) < open_.shift(1)) & (close >= open_.shift(1)) & (open_ <= close.shift(1))
    bear_engulf = (close < open_) & (close.shift(1) > open_.shift(1)) & (close <= open_.shift(1)) & (open_ >= close.shift(1))
    return {
        "doji": doji.fillna(False),
        "hammer": hammer.fillna(False),
        "shooting_star": shooting_star.fillna(False),
        "inside_bar": inside_bar.fillna(False),
        "bull_engulf": bull_engulf.fillna(False),
        "bear_engulf": bear_engulf.fillna(False),
    }


def confirmed_fractals(high: pd.DataFrame, low: pd.DataFrame, *, wing: int = 2) -> dict[str, pd.DataFrame]:
    """Bill Williams ``(2*wing+1)``-bar fractals, confirmed STRICTLY ``wing`` bars later (zero lookahead!)."""
    h = high.to_numpy(dtype=np.float64)
    l = low.to_numpy(dtype=np.float64)
    n_t, n_a = h.shape
    w = max(1, int(wing))
    fh_lvl = np.full((n_t, n_a), np.nan)
    fl_lvl = np.full((n_t, n_a), np.nan)
    last_h = np.full(n_a, np.nan)
    last_l = np.full(n_a, np.nan)
    for t in range(2 * w, n_t):
        p = t - w  # candidate pivot strictly w bars in the past (all w right bars closed by t!)
        wh = h[p - w:p + w + 1]
        wl = l[p - w:p + w + 1]
        center_h = h[p]
        center_l = l[p]
        is_ph = np.isfinite(center_h) & np.all(np.isfinite(wh), axis=0) & (center_h >= np.max(wh, axis=0))
        is_pl = np.isfinite(center_l) & np.all(np.isfinite(wl), axis=0) & (center_l <= np.min(wl, axis=0))
        last_h = np.where(is_ph, center_h, last_h)
        last_l = np.where(is_pl, center_l, last_l)
        fh_lvl[t] = last_h
        fl_lvl[t] = last_l
    idx, cols = high.index, high.columns
    return {"frac_high": pd.DataFrame(fh_lvl, index=idx, columns=cols), "frac_low": pd.DataFrame(fl_lvl, index=idx, columns=cols)}


def sonic_shi_channel(close: pd.DataFrame, *, window: int = 60) -> dict[str, pd.DataFrame]:
    """Causal rolling linear-regression channel (mid ± max absolute residual over trailing window)."""
    n = max(10, int(window))
    x = np.arange(n, dtype=np.float64)
    xm = x - x.mean()
    denom = float(np.sum(xm * xm))
    arr = close.to_numpy(dtype=np.float64)
    n_t, n_a = arr.shape
    mid = np.full_like(arr, np.nan)
    up = np.full_like(arr, np.nan)
    lo = np.full_like(arr, np.nan)
    for t in range(n - 1, n_t):
        win = arr[t - n + 1:t + 1]
        ok = np.all(np.isfinite(win), axis=0)
        if not np.any(ok):
            continue
        yw = win[:, ok]
        ym = yw.mean(axis=0)
        slope = (xm @ (yw - ym)) / denom
        intercept = ym - slope * x.mean()
        fitted = intercept[None, :] + x[:, None] * slope[None, :]
        res_max = np.max(np.abs(yw - fitted), axis=0)
        m_t = intercept + slope * (n - 1)
        mid[t, ok] = m_t
        up[t, ok] = m_t + res_max
        lo[t, ok] = m_t - res_max
    idx, cols = close.index, close.columns
    m_df = pd.DataFrame(mid, index=idx, columns=cols)
    u_df = pd.DataFrame(up, index=idx, columns=cols)
    l_df = pd.DataFrame(lo, index=idx, columns=cols)
    pos = ((close - l_df) / (u_df - l_df).replace(0.0, np.nan)).clip(-0.5, 1.5)
    return {"mid": m_df, "upper": u_df, "lower": l_df, "pos": pos}


def asset_strength_index(close: pd.DataFrame, *, windows: tuple[int, ...] = (16, 64, 192)) -> pd.DataFrame:
    """Crypto analog of Giraia Currency Strength (0..100 cross-sectional multi-horizon percentile score)."""
    rets = close.pct_change().replace([np.inf, -np.inf], np.nan)
    sd = rets.rolling(max(16, windows[0]), min_periods=8).std().replace(0.0, np.nan)
    parts = []
    for w in windows:
        z = (close.pct_change(w) / (sd * math.sqrt(w))).clip(-5.0, 5.0)
        parts.append(z.rank(axis=1, pct=True) * 100.0)
    return sum(parts) / float(len(parts))


# ---------------------------------------------------------------- B. TradingView /scripts/ — Trend & Ratcheting Trails
def supertrend(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, length: int = 10, mult: float = 3.0) -> dict[str, pd.DataFrame]:
    """Exact TradingView Supertrend (ATR length, multiplier) with ratcheting FUB/FLB."""
    hl2 = 0.5 * (high + low)
    atr_v = wilder_atr(high, low, close, length).to_numpy(dtype=np.float64)
    ub = hl2.to_numpy(dtype=np.float64) + mult * atr_v
    lb = hl2.to_numpy(dtype=np.float64) - mult * atr_v
    c = close.to_numpy(dtype=np.float64)
    n_t, n_a = c.shape
    fub = np.full_like(c, np.nan)
    flb = np.full_like(c, np.nan)
    st = np.full_like(c, np.nan)
    dr = np.zeros_like(c)
    for t in range(n_t):
        if t == 0:
            fub[t], flb[t], st[t] = ub[t], lb[t], ub[t]
            dr[t] = 1.0
            continue
        fub[t] = np.where(
            np.isfinite(fub[t - 1]),
            np.where((ub[t] < fub[t - 1]) | (c[t - 1] > fub[t - 1]), ub[t], fub[t - 1]),
            ub[t],
        )
        flb[t] = np.where(
            np.isfinite(flb[t - 1]),
            np.where((lb[t] > flb[t - 1]) | (c[t - 1] < flb[t - 1]), lb[t], flb[t - 1]),
            lb[t],
        )
        prev_st = st[t - 1]
        prev_dr = dr[t - 1]
        new_dr = np.where(
            ~np.isfinite(prev_st),
            np.where(np.isfinite(fub[t]), np.where(c[t] >= fub[t], 1.0, -1.0), 0.0),
            np.where(prev_dr > 0, np.where(c[t] < flb[t], -1.0, 1.0), np.where(c[t] > fub[t], 1.0, -1.0)),
        )
        dr[t] = new_dr
        st[t] = np.where(new_dr > 0, flb[t], fub[t])
    idx, cols = close.index, close.columns
    dr_df = pd.DataFrame(dr, index=idx, columns=cols)
    return {
        "line": pd.DataFrame(st, index=idx, columns=cols),
        "dir": dr_df,
        "flip_up": ((dr_df > 0) & (dr_df.shift(1) < 0)).fillna(False),
        "flip_dn": ((dr_df < 0) & (dr_df.shift(1) > 0)).fillna(False),
    }


def hurst_exponent(close: pd.DataFrame, *, window: int = 100) -> pd.DataFrame:
    """Fast causal R/S Hurst exponent proxy over trailing log-returns (``>0.55`` trend, ``<0.45`` mean-revert)."""
    lr = np.log(close.clip(lower=1e-12) / close.shift(1).clip(lower=1e-12)).to_numpy(dtype=np.float64)
    n_t, n_a = lr.shape
    w = max(32, int(window))
    out = np.full((n_t, n_a), 0.5, dtype=np.float64)
    denom = math.log(w * 0.5)
    for t in range(w, n_t):
        seg = lr[t - w + 1:t + 1]
        ok = np.all(np.isfinite(seg), axis=0)
        if not np.any(ok):
            continue
        s = seg[:, ok]
        dev = s - s.mean(axis=0, keepdims=True)
        cum = np.cumsum(dev, axis=0)
        R = np.max(cum, axis=0) - np.min(cum, axis=0)
        S = np.std(s, axis=0)
        rs = np.where(S > 1e-12, R / np.maximum(S, 1e-12), 1.0)
        h = np.log(np.maximum(rs, 1.01)) / denom
        out[t, ok] = np.clip(h, 0.1, 0.95)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def pmax(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, ma_len: int = 10, atr_len: int = 10, mult: float = 3.0) -> dict[str, pd.DataFrame]:
    """KivancOzbilgic PMax (``EMA(hl2, ma_len)`` + ratcheting ``ATR × mult`` stop)."""
    mavg = ema(0.5 * (high + low), ma_len).to_numpy(dtype=np.float64)
    atr_v = wilder_atr(high, low, close, atr_len).to_numpy(dtype=np.float64)
    n_t, n_a = mavg.shape
    long_s = np.full_like(mavg, np.nan)
    short_s = np.full_like(mavg, np.nan)
    pm = np.full_like(mavg, np.nan)
    dr = np.zeros_like(mavg)
    for t in range(n_t):
        ls = mavg[t] - mult * atr_v[t]
        ss = mavg[t] + mult * atr_v[t]
        if t == 0:
            long_s[t], short_s[t], pm[t], dr[t] = ls, ss, ss, 1.0
            continue
        long_s[t] = np.where(np.isfinite(long_s[t - 1]) & (mavg[t] > long_s[t - 1]), np.fmax(ls, long_s[t - 1]), ls)
        short_s[t] = np.where(np.isfinite(short_s[t - 1]) & (mavg[t] < short_s[t - 1]), np.fmin(ss, short_s[t - 1]), ss)
        new_dr = np.where(
            dr[t - 1] < 0,
            np.where(mavg[t] > short_s[t - 1], 1.0, -1.0),
            np.where(mavg[t] < long_s[t - 1], -1.0, 1.0),
        )
        dr[t] = np.where(np.isfinite(mavg[t]) & np.isfinite(atr_v[t]), new_dr, 0.0)
        pm[t] = np.where(dr[t] > 0, long_s[t], short_s[t])
    idx, cols = close.index, close.columns
    dr_df = pd.DataFrame(dr, index=idx, columns=cols)
    return {
        "line": pd.DataFrame(pm, index=idx, columns=cols),
        "dir": dr_df,
        "flip_up": ((dr_df > 0) & (dr_df.shift(1) < 0)).fillna(False),
        "flip_dn": ((dr_df < 0) & (dr_df.shift(1) > 0)).fillna(False),
    }


def reclaim_band(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, atr_len: int = 14, mult: float = 2.8) -> dict[str, pd.DataFrame]:
    """Ratcheting volatility trend band (``2.8 × ATR(14)``, blitz_algo Reclaim concept)."""
    return supertrend(high, low, close, length=atr_len, mult=mult)


def hull_ma(close: pd.DataFrame, length: int = 55) -> dict[str, pd.DataFrame]:
    n = max(4, int(length))
    raw = 2.0 * wma(close, max(2, n // 2)) - wma(close, n)
    h = wma(raw, max(2, int(round(math.sqrt(n)))))
    dr = np.sign((h - h.shift(2)).to_numpy(dtype=np.float64))
    return {"hma": h, "dir": pd.DataFrame(np.nan_to_num(dr, nan=0.0), index=close.index, columns=close.columns)}


def ssl_channel(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, length: int = 10) -> dict[str, pd.DataFrame]:
    sma_h = sma(high, length).to_numpy(dtype=np.float64)
    sma_l = sma(low, length).to_numpy(dtype=np.float64)
    c = close.to_numpy(dtype=np.float64)
    n_t, n_a = c.shape
    hlv = np.zeros_like(c)
    for t in range(1, n_t):
        hlv[t] = np.where(c[t] > sma_h[t], 1.0, np.where(c[t] < sma_l[t], -1.0, hlv[t - 1]))
    ssl_up = np.where(hlv >= 0, sma_h, sma_l)
    ssl_dn = np.where(hlv >= 0, sma_l, sma_h)
    idx, cols = close.index, close.columns
    return {
        "up": pd.DataFrame(ssl_up, index=idx, columns=cols),
        "dn": pd.DataFrame(ssl_dn, index=idx, columns=cols),
        "dir": pd.DataFrame(hlv, index=idx, columns=cols),
    }


def ichimoku(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, tenkan: int = 9, kijun: int = 26, senkou_b: int = 52, disp: int = 26) -> dict[str, pd.DataFrame]:
    """Strictly causal Ichimoku cloud (Senkou A/B shifted forward ``disp`` so bar ``t`` reads cloud projected from ``t - disp``)."""
    tk = 0.5 * (high.rolling(tenkan, min_periods=tenkan).max() + low.rolling(tenkan, min_periods=tenkan).min())
    kj = 0.5 * (high.rolling(kijun, min_periods=kijun).max() + low.rolling(kijun, min_periods=kijun).min())
    sa = (0.5 * (tk + kj)).shift(disp)
    sb = (0.5 * (high.rolling(senkou_b, min_periods=senkou_b).max() + low.rolling(senkou_b, min_periods=senkou_b).min())).shift(disp)
    c_top = np.fmax(sa, sb)
    c_bot = np.fmin(sa, sb)
    return {
        "tenkan": tk, "kijun": kj, "senkou_a": sa, "senkou_b": sb,
        "cloud_top": c_top, "cloud_bot": c_bot,
        "above_cloud": (close > c_top).fillna(False),
        "below_cloud": (close < c_bot).fillna(False),
    }


def kalman_ratchet(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, *, q: float = 1e-4, r: float = 1e-2, wr_len: int = 14) -> dict[str, pd.DataFrame]:
    """Causal 1D adaptive Kalman trend line + Williams ``%R(14)`` pullback oscillator."""
    px = close.to_numpy(dtype=np.float64)
    n_t, n_a = px.shape
    kf = np.full_like(px, np.nan)
    x = np.where(np.isfinite(px[0]), px[0], 0.0)
    P = np.ones(n_a, dtype=np.float64)
    kf[0] = np.where(np.isfinite(px[0]), x, np.nan)
    for t in range(1, n_t):
        z = px[t]
        ok = np.isfinite(z) & (z > 0)
        init = ok & ~np.isfinite(kf[t - 1])
        x = np.where(init, z, x)
        P = np.where(init, 1.0, P)
        # Scale observation noise relative to local price level so Kalman works uniformly across $0.05..$50k assets
        r_eff = np.maximum(r * np.maximum(x, 1e-6) ** 2, 1e-12)
        q_eff = np.maximum(q * np.maximum(x, 1e-6) ** 2, 1e-14)
        P_pred = P + q_eff
        K = P_pred / (P_pred + r_eff)
        upd = ok & ~init
        x = np.where(upd, x + K * (z - x), x)
        P = np.where(upd, (1.0 - K) * P_pred, P)
        kf[t] = np.where(ok, x, np.nan)
    kf_df = pd.DataFrame(kf, index=close.index, columns=close.columns)
    hh = high.rolling(wr_len, min_periods=wr_len).max()
    ll = low.rolling(wr_len, min_periods=wr_len).min()
    wr = -100.0 * (hh - close) / (hh - ll).replace(0.0, np.nan)
    k_dir = np.sign((kf_df - kf_df.shift(3)).to_numpy(dtype=np.float64))
    return {"line": kf_df, "dir": pd.DataFrame(np.nan_to_num(k_dir, nan=0.0), index=close.index, columns=close.columns), "williams_r": wr}


# ---------------------------------------------------------------- C. Volatility, Momentum & Oscillators
def squeeze_momentum(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    *,
    bb_len: int = 20,
    bb_mult: float = 2.0,
    kc_len: int = 20,
    kc_mult: float = 1.5,
) -> dict[str, pd.DataFrame]:
    """LazyBear Squeeze Momentum (fixing the original line-17 bug: ``bb_mult`` kept distinct from ``kc_mult``)."""
    basis = sma(close, bb_len)
    sd_b = stdev(close, bb_len)
    bb_up, bb_lo = basis + bb_mult * sd_b, basis - bb_mult * sd_b
    ma_k = sma(close, kc_len)
    rangema = sma(true_range(high, low, close), kc_len)
    kc_up, kc_lo = ma_k + kc_mult * rangema, ma_k - kc_mult * rangema
    sqz_on = (bb_lo > kc_lo) & (bb_up < kc_up)
    sqz_off = (bb_lo < kc_lo) & (bb_up > kc_up)
    # Fired within last 3 completed bars (transition from squeeze ON -> OFF)
    sqz_fire = sqz_off & (sqz_on.shift(1).fillna(False) | sqz_on.shift(2).fillna(False) | sqz_on.shift(3).fillna(False))
    hh = high.rolling(kc_len, min_periods=kc_len).max()
    ll = low.rolling(kc_len, min_periods=kc_len).min()
    mid = 0.5 * (0.5 * (hh + ll) + ma_k)
    momo = linreg_endpoint(close - mid, kc_len)
    return {
        "sqz_on": sqz_on.fillna(False),
        "sqz_off": sqz_off.fillna(False),
        "sqz_fired": sqz_fire.fillna(False),
        "momo": momo,
        "momo_rising": (momo > momo.shift(1)).fillna(False),
    }


def wavetrend(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, n1: int = 10, n2: int = 21) -> dict[str, pd.DataFrame]:
    ap = (high + low + close) / 3.0
    esa = ema(ap, n1)
    d = ema((ap - esa).abs(), n1).replace(0.0, np.nan)
    ci = (ap - esa) / (0.015 * d)
    wt1 = ema(ci, n2)
    wt2 = sma(wt1, 4)
    cross_up = (wt1 > wt2) & (wt1.shift(1) <= wt2.shift(1))
    cross_dn = (wt1 < wt2) & (wt1.shift(1) >= wt2.shift(1))
    return {
        "wt1": wt1, "wt2": wt2,
        "cross_up": cross_up.fillna(False), "cross_dn": cross_dn.fillna(False),
        "os_cross_up": (cross_up & ((wt1 <= -53.0) | (wt1.shift(1) <= -53.0))).fillna(False),
        "ob_cross_dn": (cross_dn & ((wt1 >= 53.0) | (wt1.shift(1) >= 53.0))).fillna(False),
    }


def adx_dmi(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, length: int = 14) -> dict[str, pd.DataFrame]:
    up = high.diff()
    dn = -low.diff()
    plus_dm = up.where((up > dn) & (up > 0), 0.0)
    minus_dm = dn.where((dn > up) & (dn > 0), 0.0)
    tr_s = rma(true_range(high, low, close), length).replace(0.0, np.nan)
    plus_di = 100.0 * rma(plus_dm, length) / tr_s
    minus_di = 100.0 * rma(minus_dm, length) / tr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return {"plus_di": plus_di, "minus_di": minus_di, "adx": rma(dx.fillna(0.0), length)}


def stoch_rsi(close: pd.DataFrame, *, rsi_len: int = 14, stoch_len: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    r = _wilder_rsi(close, period=rsi_len)
    rl = r.rolling(stoch_len, min_periods=stoch_len).min()
    rh = r.rolling(stoch_len, min_periods=stoch_len).max()
    sr = 100.0 * (r - rl) / (rh - rl).replace(0.0, np.nan)
    k = sma(sr.clip(0.0, 100.0), smooth_k)
    d = sma(k, smooth_d)
    return k, d


def elder_ray(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, ema_len: int = 20) -> dict[str, pd.DataFrame]:
    e = ema(close, ema_len)
    return {"ema": e, "bull": high - e, "bear": low - e}


# ---------------------------------------------------------------- D. Smart Money Concepts, Sweeps, Aftershock & Double Tap
def smc_structure(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, pivot_len: int = 5) -> dict[str, pd.DataFrame]:
    """Strictly causal SMC detector: swing pivots delayed ``pivot_len`` bars; zero repainting."""
    o = open_.to_numpy(dtype=np.float64)
    h = high.to_numpy(dtype=np.float64)
    l = low.to_numpy(dtype=np.float64)
    c = close.to_numpy(dtype=np.float64)
    n_t, n_a = c.shape
    pl = max(2, int(pivot_len))
    atr14 = wilder_atr(high, low, close, 14).to_numpy(dtype=np.float64)

    trend = np.zeros((n_t, n_a), dtype=np.float64)
    bos_up = np.zeros((n_t, n_a), dtype=bool)
    bos_dn = np.zeros((n_t, n_a), dtype=bool)
    choch_up = np.zeros((n_t, n_a), dtype=bool)
    choch_dn = np.zeros((n_t, n_a), dtype=bool)
    sweep_lo = np.zeros((n_t, n_a), dtype=bool)
    sweep_hi = np.zeros((n_t, n_a), dtype=bool)
    in_bull_fvg = np.zeros((n_t, n_a), dtype=bool)
    in_bear_fvg = np.zeros((n_t, n_a), dtype=bool)
    in_bull_ob = np.zeros((n_t, n_a), dtype=bool)
    in_bear_ob = np.zeros((n_t, n_a), dtype=bool)
    double_top = np.zeros((n_t, n_a), dtype=bool)
    double_bot = np.zeros((n_t, n_a), dtype=bool)
    sh_lvl = np.full((n_t, n_a), np.nan)
    sl_lvl = np.full((n_t, n_a), np.nan)

    for j in range(n_a):
        last_sh = float("nan")
        prev_sh = float("nan")
        last_sl = float("nan")
        prev_sl = float("nan")
        sh_broken = False
        sl_broken = False
        tr = 0.0
        # Active unmitigated zone boundaries (most recent)
        b_ob_lo, b_ob_hi = float("nan"), float("nan")
        s_ob_lo, s_ob_hi = float("nan"), float("nan")
        b_fvg_lo, b_fvg_hi = float("nan"), float("nan")
        s_fvg_lo, s_fvg_hi = float("nan"), float("nan")

        for t in range(n_t):
            # 1. Detect newly CONFIRMED swing pivot from t - pl (all right-hand bars closed by t)
            if t >= 2 * pl:
                p = t - pl
                wh = h[p - pl:p + pl + 1, j]
                wl = l[p - pl:p + pl + 1, j]
                if np.all(np.isfinite(wh)) and h[p, j] >= np.max(wh):
                    prev_sh = last_sh
                    last_sh = float(h[p, j])
                    sh_broken = False
                if np.all(np.isfinite(wl)) and l[p, j] <= np.min(wl):
                    prev_sl = last_sl
                    last_sl = float(l[p, j])
                    sl_broken = False
            sh_lvl[t, j] = last_sh
            sl_lvl[t, j] = last_sl
            a_v = atr14[t, j] if (math.isfinite(atr14[t, j]) and atr14[t, j] > 0) else 0.0

            # 2. Double top / double bottom within 0.6*ATR tolerance (confirmed swings)
            if a_v > 0 and math.isfinite(prev_sh) and math.isfinite(last_sh) and abs(last_sh - prev_sh) <= 0.6 * a_v:
                double_top[t, j] = math.isfinite(c[t, j]) and c[t, j] < last_sh - 0.3 * a_v
            if a_v > 0 and math.isfinite(prev_sl) and math.isfinite(last_sl) and abs(last_sl - prev_sl) <= 0.6 * a_v:
                double_bot[t, j] = math.isfinite(c[t, j]) and c[t, j] > last_sl + 0.3 * a_v

            # 3. 3-candle Fair Value Gap (strictly completed candles t-2, t-1, t)
            if t >= 2 and math.isfinite(l[t, j]) and math.isfinite(h[t - 2, j]):
                if l[t, j] > h[t - 2, j] and c[t - 1, j] > o[t - 1, j]:
                    b_fvg_lo, b_fvg_hi = float(h[t - 2, j]), float(l[t, j])
                if h[t, j] < l[t - 2, j] and c[t - 1, j] < o[t - 1, j]:
                    s_fvg_lo, s_fvg_hi = float(h[t, j]), float(l[t - 2, j])

            # 4. BOS / CHoCH + Order Block creation + Liquidity Sweeps
            if math.isfinite(last_sh) and math.isfinite(c[t, j]):
                if not sh_broken and c[t, j] > last_sh:
                    if tr < 0:
                        choch_up[t, j] = True
                    else:
                        bos_up[t, j] = True
                    tr = 1.0
                    sh_broken = True
                    # Last bearish candle within last 8 bars -> bullish Order Block
                    for kb in range(t - 1, max(-1, t - 9), -1):
                        if c[kb, j] < o[kb, j]:
                            b_ob_lo, b_ob_hi = float(l[kb, j]), float(h[kb, j])
                            break
                elif h[t, j] > last_sh and c[t, j] < last_sh:
                    sweep_hi[t, j] = True
            if math.isfinite(last_sl) and math.isfinite(c[t, j]):
                if not sl_broken and c[t, j] < last_sl:
                    if tr > 0:
                        choch_dn[t, j] = True
                    else:
                        bos_dn[t, j] = True
                    tr = -1.0
                    sl_broken = True
                    for kb in range(t - 1, max(-1, t - 9), -1):
                        if c[kb, j] > o[kb, j]:
                            s_ob_lo, s_ob_hi = float(l[kb, j]), float(h[kb, j])
                            break
                elif l[t, j] < last_sl and c[t, j] > last_sl:
                    sweep_lo[t, j] = True

            # 5. Zone mitigation & pullback touch detection
            if math.isfinite(b_ob_lo):
                if c[t, j] < b_ob_lo:
                    b_ob_lo, b_ob_hi = float("nan"), float("nan")
                elif l[t, j] <= b_ob_hi and c[t, j] >= b_ob_lo:
                    in_bull_ob[t, j] = True
            if math.isfinite(s_ob_lo):
                if c[t, j] > s_ob_hi:
                    s_ob_lo, s_ob_hi = float("nan"), float("nan")
                elif h[t, j] >= s_ob_lo and c[t, j] <= s_ob_hi:
                    in_bear_ob[t, j] = True
            if math.isfinite(b_fvg_lo):
                if c[t, j] < b_fvg_lo:
                    b_fvg_lo, b_fvg_hi = float("nan"), float("nan")
                elif l[t, j] <= b_fvg_hi and c[t, j] >= b_fvg_lo:
                    in_bull_fvg[t, j] = True
            if math.isfinite(s_fvg_lo):
                if c[t, j] > s_fvg_hi:
                    s_fvg_lo, s_fvg_hi = float("nan"), float("nan")
                elif h[t, j] >= s_fvg_lo and c[t, j] <= s_fvg_hi:
                    in_bear_fvg[t, j] = True
            trend[t, j] = tr

    idx, cols = close.index, close.columns
    return {
        "trend": pd.DataFrame(trend, index=idx, columns=cols),
        "swing_high": pd.DataFrame(sh_lvl, index=idx, columns=cols),
        "swing_low": pd.DataFrame(sl_lvl, index=idx, columns=cols),
        "bos_up": pd.DataFrame(bos_up, index=idx, columns=cols),
        "bos_dn": pd.DataFrame(bos_dn, index=idx, columns=cols),
        "choch_up": pd.DataFrame(choch_up, index=idx, columns=cols),
        "choch_dn": pd.DataFrame(choch_dn, index=idx, columns=cols),
        "sweep_low": pd.DataFrame(sweep_lo, index=idx, columns=cols),
        "sweep_high": pd.DataFrame(sweep_hi, index=idx, columns=cols),
        "in_bull_fvg": pd.DataFrame(in_bull_fvg, index=idx, columns=cols),
        "in_bear_fvg": pd.DataFrame(in_bear_fvg, index=idx, columns=cols),
        "in_bull_ob": pd.DataFrame(in_bull_ob, index=idx, columns=cols),
        "in_bear_ob": pd.DataFrame(in_bear_ob, index=idx, columns=cols),
        "double_top": pd.DataFrame(double_top, index=idx, columns=cols),
        "double_bot": pd.DataFrame(double_bot, index=idx, columns=cols),
    }


def aftershock_reload(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, vol: pd.DataFrame, *, lookback: int = 20, arm_bars: int = 10) -> dict[str, pd.DataFrame]:
    """blitz_algo Aftershock Reload: 3-bar shock ``>= 2x avg`` on elevated vol -> pullback -> turn-back trigger."""
    mv3 = close - close.shift(3)
    avg_mv3 = mv3.abs().rolling(lookback, min_periods=10).mean().shift(1).replace(0.0, np.nan)
    avg_v = vol.rolling(lookback, min_periods=10).mean().shift(1).replace(0.0, np.nan)
    shock_up = (mv3 >= 2.0 * avg_mv3) & (vol >= 1.3 * avg_v)
    shock_dn = (mv3 <= -2.0 * avg_mv3) & (vol >= 1.3 * avg_v)
    armed_up = shock_up.rolling(arm_bars, min_periods=1).max().shift(1).fillna(0.0) > 0
    armed_dn = shock_dn.rolling(arm_bars, min_periods=1).max().shift(1).fillna(0.0) > 0
    pullback_up = (close.shift(1) < open_.shift(1)) & (close > open_) & (close > high.shift(1))
    pullback_dn = (close.shift(1) > open_.shift(1)) & (close < open_) & (close < low.shift(1))
    return {"reload_long": (armed_up & pullback_up).fillna(False), "reload_short": (armed_dn & pullback_dn).fillna(False)}


# ---------------------------------------------------------------- E. Volume, Flow, VWAP, Profile & LUBE
def cmf(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, vol: pd.DataFrame, *, length: int = 20) -> pd.DataFrame:
    rng = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / rng
    mfv = (mfm.fillna(0.0)) * vol.clip(lower=0.0)
    return (mfv.rolling(length, min_periods=length).sum() / vol.clip(lower=0.0).rolling(length, min_periods=length).sum().replace(0.0, np.nan)).clip(-1.0, 1.0)


def mfi(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, vol: pd.DataFrame, *, length: int = 14) -> pd.DataFrame:
    tp = (high + low + close) / 3.0
    rmf = tp * vol.clip(lower=0.0)
    d_tp = tp.diff()
    pos_mf = rmf.where(d_tp > 0, 0.0).rolling(length, min_periods=length).sum()
    neg_mf = rmf.where(d_tp < 0, 0.0).rolling(length, min_periods=length).sum()
    mr = pos_mf / neg_mf.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + mr)).fillna(50.0).clip(0.0, 100.0)


def rolling_vwap_bands(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, vol: pd.DataFrame, *, window: int = 96) -> dict[str, pd.DataFrame]:
    tp = (high + low + close) / 3.0
    v = vol.clip(lower=0.0)
    vs = v.rolling(window, min_periods=max(8, window // 4)).sum().replace(0.0, np.nan)
    vw = (tp * v).rolling(window, min_periods=max(8, window // 4)).sum() / vs
    var = ((tp - vw) ** 2 * v).rolling(window, min_periods=max(8, window // 4)).sum() / vs
    sd = np.sqrt(var.clip(lower=0.0)).replace(0.0, np.nan)
    return {
        "vwap": vw,
        "upper1": vw + sd, "lower1": vw - sd,
        "upper2": vw + 2.0 * sd, "lower2": vw - 2.0 * sd,
        "z": ((close - vw) / sd).clip(-5.0, 5.0),
    }


def causal_volume_profile_poc(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, vol: pd.DataFrame, *, window: int = 96, n_bins: int = 16, step: int = 4) -> pd.DataFrame:
    """Rolling causal volume-profile Point of Control (updated every ``step`` bars, ffilled strictly forward)."""
    tp = ((high + low + close) / 3.0).to_numpy(dtype=np.float64)
    v = np.nan_to_num(vol.to_numpy(dtype=np.float64), nan=0.0)
    n_t, n_a = tp.shape
    w = max(20, int(window))
    st = max(1, int(step))
    out = np.full((n_t, n_a), np.nan)
    last = np.full(n_a, np.nan)
    for t in range(w - 1, n_t):
        if (t - (w - 1)) % st == 0:
            for j in range(n_a):
                pw = tp[t - w + 1:t + 1, j]
                vw = v[t - w + 1:t + 1, j]
                ok = np.isfinite(pw) & (vw > 0)
                if np.sum(ok) < 5:
                    continue
                p_ok = pw[ok]
                lo_p, hi_p = float(np.min(p_ok)), float(np.max(p_ok))
                if hi_p <= lo_p:
                    last[j] = lo_p
                    continue
                hist, edges = np.histogram(p_ok, bins=n_bins, range=(lo_p, hi_p), weights=vw[ok])
                k = int(np.argmax(hist))
                last[j] = 0.5 * (edges[k] + edges[k + 1])
        out[t] = last
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def lube_time_at_price(close: pd.DataFrame, atr_df: pd.DataFrame, *, window: int = 200, band_mult: float = 0.25) -> pd.DataFrame:
    """Jomy LUBE proxy: fraction of prior ``window`` bars trading within ``band_mult × ATR`` of current close."""
    c = close.to_numpy(dtype=np.float64)
    a = atr_df.to_numpy(dtype=np.float64)
    n_t, n_a = c.shape
    w = max(20, int(window))
    out = np.full((n_t, n_a), 0.5, dtype=np.float64)
    for t in range(w, n_t):
        band = np.maximum(a[t] * band_mult, 1e-12)
        hist = c[t - w:t]
        ok = np.isfinite(c[t]) & np.all(np.isfinite(hist), axis=0) & np.isfinite(a[t])
        if np.any(ok):
            out[t, ok] = np.mean(np.abs(hist[:, ok] - c[t, ok][None, :]) <= band[ok][None, :], axis=0)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


# ---------------------------------------------------------------- F. Deterministic Exit Trails
def chandelier_exit(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, length: int = 22, mult: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = wilder_atr(high, low, close, length)
    return high.rolling(length, min_periods=length).max() - mult * a, low.rolling(length, min_periods=length).min() + mult * a


def ut_bot_trail(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, key_value: float = 1.5, atr_len: int = 10, use_ha: bool = False) -> dict[str, pd.DataFrame]:
    """QuantNomad UT Bot Alerts ratcheting ATR trailing stop."""
    src_df = heiken_ashi_apb(open_, high, low, close)["ha_close"] if use_ha else close
    src = src_df.to_numpy(dtype=np.float64)
    n_loss = key_value * wilder_atr(high, low, close, atr_len).to_numpy(dtype=np.float64)
    n_t, n_a = src.shape
    ts = np.zeros_like(src)
    dr = np.zeros_like(src)
    for t in range(1, n_t):
        p_ts = ts[t - 1]
        p_s = src[t - 1]
        s = src[t]
        nl = n_loss[t]
        ok = np.isfinite(s) & np.isfinite(nl)
        both_up = (s > p_ts) & (p_s > p_ts)
        both_dn = (s < p_ts) & (p_s < p_ts)
        nxt = np.where(
            both_up, np.fmax(p_ts, s - nl),
            np.where(both_dn, np.fmin(p_ts, s + nl), np.where(s > p_ts, s - nl, s + nl)),
        )
        ts[t] = np.where(ok, nxt, p_ts)
        dr[t] = np.where(ok, np.where(s > ts[t], 1.0, np.where(s < ts[t], -1.0, dr[t - 1])), dr[t - 1])
    idx, cols = close.index, close.columns
    dr_df = pd.DataFrame(dr, index=idx, columns=cols)
    return {
        "trail": pd.DataFrame(ts, index=idx, columns=cols),
        "dir": dr_df,
        "buy": ((dr_df > 0) & (dr_df.shift(1) <= 0)).fillna(False),
        "sell": ((dr_df < 0) & (dr_df.shift(1) >= 0)).fillna(False),
    }


def grover_llorens_activator(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, *, length: int = 20, mult: float = 2.0) -> dict[str, pd.DataFrame]:
    """Causal alexgrover Grover Llorens Activator (SAR-inspired adaptive ATR reversal trail)."""
    c = close.to_numpy(dtype=np.float64)
    atr_v = wilder_atr(high, low, close, length).to_numpy(dtype=np.float64)
    n_t, n_a = c.shape
    ts = np.full_like(c, np.nan)
    tr = np.zeros_like(c)
    step = np.full(n_a, 0.0, dtype=np.float64)
    for t in range(1, n_t):
        ok = np.isfinite(c[t]) & np.isfinite(atr_v[t])
        if not np.any(ok):
            continue
        prev_ts = np.where(np.isfinite(ts[t - 1]), ts[t - 1], c[t])
        prev_tr = tr[t - 1]
        up_now = c[t] > prev_ts
        new_tr = np.where(up_now, 1.0, -1.0)
        flipped = (prev_tr != 0) & (new_tr != prev_tr)
        # On flip reset anchor; otherwise step toward price proportional to ATR
        nxt_step = np.where(flipped, atr_v[t] * mult * 0.05, step + atr_v[t] * mult * 0.01)
        nxt_ts = np.where(
            flipped | (prev_tr == 0),
            np.where(new_tr > 0, c[t] - atr_v[t] * mult, c[t] + atr_v[t] * mult),
            np.where(new_tr > 0, np.fmax(prev_ts + nxt_step, c[t] - atr_v[t] * mult), np.fmin(prev_ts - nxt_step, c[t] + atr_v[t] * mult)),
        )
        step = np.where(ok, nxt_step, step)
        tr[t] = np.where(ok, new_tr, prev_tr)
        ts[t] = np.where(ok, nxt_ts, prev_ts)
    idx, cols = close.index, close.columns
    return {"trail": pd.DataFrame(ts, index=idx, columns=cols), "dir": pd.DataFrame(tr, index=idx, columns=cols)}
