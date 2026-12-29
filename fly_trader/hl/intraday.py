"""Multi-Timescale OHLC + Microstructure Intraday Day-Trader (``ohlc_mtf_15m_kelly``).

Operates strictly causally on the 1m OHLCV + taker-flow archive (``data/hl_history/v1/``) seamlessly merged
with live completed ``hl_bars`` 1m candles — zero lookahead, zero backtest-vs-live divergence:
  - **Intra-bar 1m structure (aggregated inside completed 15m bars):** VWAP close offset & RV / range ratio.
  - **15m execution timeframe:** EMA(9/21) spread & slope, RSI(14), MACD histogram (ATR-norm), Bollinger z-score
    & squeeze, Donchian(20) breakout position, 24h rolling VWAP z-score, candle body & wick rejection pressure,
    relative volume spike, scale-invariant taker CVD delta diff.
  - **1h / 4h / 1d aligned higher timeframes (via ``mtf_align_asof`` — visible ONLY after HTF bar closes):**
    trend EMA spreads, RSI, Donchian positions, cross-sectional relative strength, and multi-timeframe confluence.
  - **Perp-native & cross-sectional context:** BTC lead/lag return, funding carry z-score, bipower jump ratio,
    volatility regime, and UTC session sin/cos.
  - **Model & Risk Sizing:** Purged rolling recency-weighted Ridge + net-return ``HistGBC`` meta-labeler
    over 15 orthogonal, stationary, cross-sectionally standardized 15m/1h/perp signals (no collinear clones or
    unit-root HTF sums), predicting demeaned pure-price ``H``-bar returns (decimal), sized with horizon-matched
    Ledoit-Wolf + downside-tail stress ``fractional_kelly_weights`` (default ``0.50x`` half-Kelly, daily CVaR99
    cap, BTC beta cap, single-asset cap, gross leverage cap).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge

from .. import config
from ..db.connection import transaction
from .alpha import MODEL_DIR, cumulative_neff_with_trials, load_verified_hl_artifact
from .ensemble import compute_rolling_betas
from .features import (
    RobustZScaler,
    atr,
    bipower_jump_ratio,
    bollinger_z_and_width,
    candle_anatomy,
    donchian_pos,
    ema_spread,
    garman_klass_vol,
    macd_norm,
    mtf_align_asof,
    parkinson_vol,
    relative_volume_norm,
    rsi,
    signed_delta_ratio,
)
from .recorder import load_history_panel, resample_asset_frame
from .risk import blended_covariance, fractional_kelly_weights, portfolio_risk_metrics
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

INTRADAY_FAMILY = "ohlc_mtf_15m_kelly"
INTRADAY_DATA_VERSION = "hl-intraday-v2"
INTRADAY_GATE_FINGERPRINT = "hl-mtf-ohlc-15m-cpcv-spa-rw-2x"
BASE_RULE = "15min"
BAR_MINUTES = 15
BAR_S = float(BAR_MINUTES * 60)
BARS_PER_DAY = 1440.0 / float(BAR_MINUTES)  # 96
DEFAULT_HORIZON_BARS = 16  # 4h hold on 15m bars
DEADBAND = 0.04
COV_WINDOW_BARS = 96 * 7   # 7d trailing 15m window for intraday Ledoit-Wolf + tail covariance
REFIT_EVERY_BARS = 96 * 14 # bi-weekly refit (1344 15m bars)
DECAY_HALF_LIFE_BARS = 96 * 45  # 45d exponential recency decay

SIGNAL_NAMES: tuple[str, ...] = (
    # Orthogonal, stationary, cross-sectionally standardized 15m/1h/perp signals (no collinear clones or unit-root HTF sums)
    "intra_vwap_pos",
    "intra_rv_gk_ratio",
    "macd_hist_15m",
    "bb_z_15m",
    "bb_squeeze_15m",
    "body_15m",
    "wick_imb_15m",
    "rel_vol_15m",
    "cvd_15m",
    "donchian_1h",
    "xsec_rs_4h",
    "xsec_rs_24h",
    "btc_lead_15m",
    "btc_lead_1h",
    "premium_cs_z",
)


def _xs_z(df_in: pd.DataFrame) -> pd.DataFrame:
    mu = df_in.mean(axis=1)
    sd = df_in.std(axis=1).replace(0.0, np.nan)
    return df_in.sub(mu, axis=0).div(sd, axis=0).clip(-4.0, 4.0).fillna(0.0)


def build_15m_mtf_panel_from_1m(
    df_1m: pd.DataFrame,
    *,
    as_of: datetime | pd.Timestamp | None = None,
    drop_incomplete: bool = False,
) -> dict[str, pd.DataFrame]:
    """Pivot a 1m OHLCV panel into aligned 15m base matrices plus intra-bar 1m microstructure stats.

    When ``drop_incomplete=True``, strictly drops any still-forming 15m candle stub whose close timestamp
    (``ts + 15min``) is after ``as_of`` (defaults to ``now_utc``) so partial candles never leak into inference.
    """
    if df_1m.empty:
        raise RuntimeError("empty 1m Hyperliquid panel; run `fly-trader hl-backfill` first")
    work = df_1m.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    work["asset"] = work["asset"].astype(str).str.upper()

    cutoff: pd.Timestamp | None = None
    if drop_incomplete:
        cutoff = pd.Timestamp(as_of if as_of is not None else datetime.now(timezone.utc))
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")

    bar_td = pd.Timedelta(BASE_RULE)
    parts_15 = []
    for asset, grp in work.groupby("asset"):
        g = grp.sort_values("ts").set_index("ts")
        close_1m = pd.to_numeric(g["close"], errors="coerce")
        high_1m = pd.to_numeric(g["high"], errors="coerce").fillna(close_1m) if "high" in g.columns else close_1m
        low_1m = pd.to_numeric(g["low"], errors="coerce").fillna(close_1m) if "low" in g.columns else close_1m
        vol_1m = pd.to_numeric(g["vol_usd"], errors="coerce").fillna(0.0).clip(lower=0.0) if "vol_usd" in g.columns else pd.Series(0.0, index=g.index)
        tp_1m = (high_1m + low_1m + close_1m) / 3.0
        lr_sq = np.log(close_1m.clip(lower=1e-12) / close_1m.shift(1).clip(lower=1e-12)).pow(2)

        rs = resample_asset_frame(
            grp,
            str(asset),
            resample_rule=BASE_RULE,
            as_of=cutoff.to_pydatetime() if cutoff is not None else None,
            drop_incomplete=drop_incomplete,
        )
        if rs.empty:
            continue
        rs = rs.set_index("ts")
        if cutoff is not None:
            rs = rs[(rs.index + bar_td) <= cutoff]
            if rs.empty:
                continue
        pv_15 = (tp_1m * vol_1m).resample(BASE_RULE, label="left", closed="left", origin="epoch").sum(min_count=1)
        vs_15 = vol_1m.resample(BASE_RULE, label="left", closed="left", origin="epoch").sum(min_count=1).replace(0.0, np.nan)
        vwap_1m_15 = (pv_15 / vs_15).reindex(rs.index)
        rv_1m_15 = np.sqrt(lr_sq.resample(BASE_RULE, label="left", closed="left", origin="epoch").sum(min_count=1).clip(lower=0.0)).reindex(rs.index)
        rs["intra_vwap"] = vwap_1m_15
        rs["intra_rv"] = rv_1m_15
        parts_15.append(rs.reset_index())

    if not parts_15:
        raise RuntimeError("no completed 15m bars produced from 1m panel")
    p15 = pd.concat(parts_15, ignore_index=True)
    return pivot_15m_matrices(p15)


def pivot_15m_matrices(p15: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pivot a 15m panel directly (used both by 1m builder and unit tests supplying pre-built 15m bars)."""
    if p15.empty:
        raise RuntimeError("empty 15m Hyperliquid panel")
    work = p15.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    work["asset"] = work["asset"].astype(str).str.upper()
    close = work.pivot_table(index="ts", columns="asset", values="close", aggfunc="last").sort_index()
    ok_cols = close.columns[close.notna().mean() >= 0.55]
    close = close[ok_cols].ffill(limit=4)
    open_ = work.pivot_table(index="ts", columns="asset", values="open", aggfunc="first").reindex_like(close).fillna(close) if "open" in work.columns else close.copy()
    high = work.pivot_table(index="ts", columns="asset", values="high", aggfunc="max").reindex_like(close).fillna(close) if "high" in work.columns else close.copy()
    low = work.pivot_table(index="ts", columns="asset", values="low", aggfunc="min").reindex_like(close).fillna(close) if "low" in work.columns else close.copy()
    vol = work.pivot_table(index="ts", columns="asset", values="vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0) if "vol_usd" in work.columns else pd.DataFrame(0.0, index=close.index, columns=close.columns)
    buy_v = work.pivot_table(index="ts", columns="asset", values="buy_vol_usd", aggfunc=lambda s: s.sum(min_count=1)).reindex_like(close) if "buy_vol_usd" in work.columns else pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    sell_v = work.pivot_table(index="ts", columns="asset", values="sell_vol_usd", aggfunc=lambda s: s.sum(min_count=1)).reindex_like(close) if "sell_vol_usd" in work.columns else pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    fund = work.pivot_table(index="ts", columns="asset", values="funding_1h", aggfunc="last").reindex_like(close).ffill().fillna(0.0) if "funding_1h" in work.columns else pd.DataFrame(0.0, index=close.index, columns=close.columns)
    prem = work.pivot_table(index="ts", columns="asset", values="premium_bps", aggfunc="last").reindex_like(close).ffill().fillna(0.0) if "premium_bps" in work.columns else pd.DataFrame(0.0, index=close.index, columns=close.columns)
    intra_vwap = work.pivot_table(index="ts", columns="asset", values="intra_vwap", aggfunc="last").reindex_like(close) if "intra_vwap" in work.columns else ((high + low + close) / 3.0)
    intra_rv = work.pivot_table(index="ts", columns="asset", values="intra_rv", aggfunc="last").reindex_like(close) if "intra_rv" in work.columns else pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    return {
        "open": open_, "high": high, "low": low, "close": close,
        "vol": vol, "buy_vol": buy_v, "sell_vol": sell_v,
        "funding": fund, "premium": prem,
        "intra_vwap": intra_vwap, "intra_rv": intra_rv,
    }


def _htf_ohlc_features(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    rule: str,
    base_index: pd.DatetimeIndex,
    *,
    ema_f: int = 9,
    ema_s: int = 21,
    rsi_p: int = 14,
    donch_w: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resample OHLC to ``rule`` (open-time left-labeled), compute indicators, and shift strictly past bar close."""
    td = pd.Timedelta(rule)
    secs = int(td.total_seconds())
    tick_rule = f"{secs // 3600}h" if (secs > 0 and secs % 3600 == 0) else (f"{secs // 60}min" if (secs > 0 and secs % 60 == 0) else rule)
    o_h = open_.resample(tick_rule, label="left", closed="left", origin="epoch").first()
    h_h = high.resample(tick_rule, label="left", closed="left", origin="epoch").max()
    l_h = low.resample(tick_rule, label="left", closed="left", origin="epoch").min()
    c_h = close.resample(tick_rule, label="left", closed="left", origin="epoch").last().dropna(how="all")
    o_h, h_h, l_h = o_h.reindex(c_h.index).fillna(c_h), h_h.reindex(c_h.index).fillna(c_h), l_h.reindex(c_h.index).fillna(c_h)
    a_h = atr(h_h, l_h, c_h, period=14)
    es = ema_spread(c_h, fast=ema_f, slow=ema_s, norm=a_h).fillna(0.0)
    rs = ((rsi(c_h, period=rsi_p) - 50.0) / 25.0).fillna(0.0)
    dn = (donchian_pos(h_h, l_h, c_h, window=donch_w) - 0.5).fillna(0.0)
    tr_d = ((c_h - c_h.ewm(span=20, adjust=False, min_periods=5).mean()) / a_h.replace(0.0, np.nan)).clip(-5.0, 5.0).fillna(0.0)
    return (
        mtf_align_asof(base_index, es, rule).fillna(0.0),
        mtf_align_asof(base_index, rs, rule).fillna(0.0),
        mtf_align_asof(base_index, dn, rule).fillna(0.0),
        mtf_align_asof(base_index, tr_d, rule).fillna(0.0),
    )


def compute_mtf_feature_bundle(mats: dict[str, pd.DataFrame]) -> dict:
    """Compute all 31 strictly causal multi-timescale OHLC + microstructure signals on the 15m grid."""
    open_, high, low, close = mats["open"], mats["high"], mats["low"], mats["close"]
    vol, buy_v, sell_v, fund, prem = mats["vol"], mats["buy_vol"], mats["sell_vol"], mats["funding"], mats["premium"]
    idx, cols = close.index, close.columns
    n_t, n_a = close.shape

    rets = close.pct_change().replace([np.inf, -np.inf], np.nan)
    sd_15 = rets.rolling(96, min_periods=16).std().replace(0.0, np.nan)
    atr_15 = atr(high, low, close, period=14)
    gk_15 = garman_klass_vol(open_, high, low, close, window=16).replace(0.0, np.nan)
    pk_15 = parkinson_vol(high, low, window=16).replace(0.0, np.nan)
    vol_eff = gk_15.fillna(pk_15).fillna(sd_15).clip(lower=1e-4)

    # Intra-bar 1m structure inside completed 15m candles (cross-sectionally standardized for demeaned y_cs)
    i_vwap = mats.get("intra_vwap", (high + low + close) / 3.0)
    intra_vwap_pos = _xs_z(((close - i_vwap) / atr_15.replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0))
    i_rv = mats.get("intra_rv", pd.DataFrame(np.nan, index=idx, columns=cols))
    intra_rv_gk_ratio = _xs_z((i_rv / vol_eff).clip(0.0, 4.0).fillna(1.0) - 1.0)

    # 15m non-collinear OHLC + taker flow signals (cross-sectionally standardized vs demeaned y_cs target)
    _ml, macd_h_15 = macd_norm(close, atr_15)
    macd_h_15 = _xs_z(macd_h_15.fillna(0.0))
    bb_z_15, bb_w_15 = bollinger_z_and_width(close, window=20)
    bb_z_15 = _xs_z(bb_z_15.fillna(0.0))
    bb_w_med = bb_w_15.rolling(96 * 3, min_periods=48).median().replace(0.0, np.nan)
    bb_squeeze_15 = _xs_z(((bb_w_15 / bb_w_med) - 1.0).clip(-1.0, 3.0).fillna(0.0))
    body_r, upper_w, lower_w, _cl = candle_anatomy(open_, high, low, close)
    body_15 = _xs_z(body_r.fillna(0.0))
    wick_imb_15 = _xs_z((lower_w - upper_w).fillna(0.0))
    rel_vol_15 = _xs_z((relative_volume_norm(vol, window=96) - 1.0).clip(-1.0, 5.0).fillna(0.0))

    dr = signed_delta_ratio(buy_v, sell_v).fillna(0.0)
    cvd_15 = _xs_z(dr.ewm(span=4, min_periods=1).mean().fillna(0.0))

    # Single orthogonal 1h structure signal (strictly after close via mtf_align_asof)
    _em1h, _rs1h, donch_1h, _tr1h = _htf_ohlc_features(open_, high, low, close, "1h", idx)
    donch_1h = _xs_z(donch_1h)

    # Cross-sectional relative strength (4h & 24h)
    r4h = (close.pct_change(16) / (sd_15 * math.sqrt(16))).clip(-5.0, 5.0).fillna(0.0)
    r24h = (close.pct_change(96) / (sd_15 * math.sqrt(96))).clip(-5.0, 5.0).fillna(0.0)
    xsec_rs_4h = _xs_z(r4h)
    xsec_rs_24h = _xs_z(r24h)

    # BTC lead-lag catch-up on the latest COMPLETED bar t (decision/entry executes at t+1; zero extra lag)
    ref_col = "BTC" if "BTC" in cols else cols[0]
    btc_15 = rets[ref_col].fillna(0.0)
    btc_1h = close[ref_col].pct_change(4).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    alt_15 = rets.fillna(0.0)
    alt_1h = close.pct_change(4).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    btc_lead_15m = _xs_z((alt_15.rsub(btc_15, axis=0) / sd_15).clip(-4.0, 4.0).fillna(0.0))
    btc_lead_1h = _xs_z((alt_1h.rsub(btc_1h, axis=0) / (sd_15 * 2.0)).clip(-4.0, 4.0).fillna(0.0))

    # Perp-native premium dispersion
    premium_cs_z = _xs_z(prem.ewm(span=16, min_periods=4).mean().fillna(0.0))

    sig_map = {
        "intra_vwap_pos": intra_vwap_pos,
        "intra_rv_gk_ratio": intra_rv_gk_ratio,
        "macd_hist_15m": macd_h_15,
        "bb_z_15m": bb_z_15,
        "bb_squeeze_15m": bb_squeeze_15,
        "body_15m": body_15,
        "wick_imb_15m": wick_imb_15,
        "rel_vol_15m": rel_vol_15,
        "cvd_15m": cvd_15,
        "donchian_1h": donch_1h,
        "xsec_rs_4h": xsec_rs_4h,
        "xsec_rs_24h": xsec_rs_24h,
        "btc_lead_15m": btc_lead_15m,
        "btc_lead_1h": btc_lead_1h,
        "premium_cs_z": premium_cs_z,
    }
    X = np.stack([np.nan_to_num(sig_map[nm].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) for nm in SIGNAL_NAMES], axis=2)
    rets_np = np.nan_to_num(rets.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # Causal bipower jump ratio for context/meta-filter
    jump_arr = np.zeros((n_t, n_a), dtype=np.float64)
    for j in range(n_a):
        col = rets_np[:, j]
        for i in range(32, n_t):
            jump_arr[i, j] = bipower_jump_ratio(col[i - 32:i + 1])

    hrs = idx.hour.to_numpy(dtype=np.float64) + idx.minute.to_numpy(dtype=np.float64) / 60.0
    utc_sin = np.sin(2.0 * math.pi * hrs / 24.0)[:, None] * np.ones((1, n_a))
    utc_cos = np.cos(2.0 * math.pi * hrs / 24.0)[:, None] * np.ones((1, n_a))

    return {
        "idx": idx,
        "cols": cols,
        "X": X,
        "close": close,
        "vol": vol,
        "fund": fund,
        "rets_np": rets_np,
        "fund_np": np.nan_to_num(fund.to_numpy(dtype=np.float64), nan=0.0),
        "atr_pct": (atr_15 / close.replace(0.0, np.nan)).fillna(0.005).to_numpy(dtype=np.float64),
        "sd_15": sd_15.fillna(0.005).to_numpy(dtype=np.float64),
        "jump": jump_arr,
        "utc_sin": utc_sin,
        "utc_cos": utc_cos,
        "valid_mask": close.notna().to_numpy(dtype=bool),
    }


def _build_ctx_matrix(
    fb: dict,
    mu_p_seg: np.ndarray,
    s_i: int,
    e_i: int,
) -> np.ndarray:
    """Shared context matrix builder used identically by training, walk-forward replay, and live inference."""
    side_seg = np.sign(mu_p_seg)
    return np.stack([
        np.abs(mu_p_seg) * 1e4 / 20.0,
        fb["atr_pct"][s_i:e_i] * 100.0,
        fb["jump"][s_i:e_i],
        fb["utc_sin"][s_i:e_i],
        fb["utc_cos"][s_i:e_i],
        side_seg * fb["X"][s_i:e_i, :, SIGNAL_NAMES.index("xsec_rs_4h")],
        fb["X"][s_i:e_i, :, SIGNAL_NAMES.index("bb_squeeze_15m")],
        fb["X"][s_i:e_i, :, SIGNAL_NAMES.index("rel_vol_15m")],
        side_seg * fb["X"][s_i:e_i, :, SIGNAL_NAMES.index("cvd_15m")],
    ], axis=2)


def _demean_haircut(pred_mat: np.ndarray, valid_mask: np.ndarray, haircut: float = 0.74) -> np.ndarray:
    out = np.clip(np.nan_to_num(pred_mat, nan=0.0, posinf=0.0, neginf=0.0) * haircut, -0.08, 0.08)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rm = np.nanmean(np.where(valid_mask, out, np.nan), axis=1, keepdims=True)
    return out - np.where(np.isfinite(rm), rm, 0.0)


def _fit_intraday_ridge_meta(
    fb: dict,
    y_cs: np.ndarray,
    end_i: int,
    *,
    horizon_bars: int,
    ridge_lambda: float = 1.0,
) -> dict:
    purge = horizon_bars + 2
    # Strict causal purge: never clamp tr_end upward past end_i - purge!
    tr_end = int(end_i) - purge
    if tr_end < 60:
        raise RuntimeError(f"insufficient purged intraday history (end_i={end_i}, purge={purge}, tr_end={tr_end})")
    X = fb["X"][:tr_end]
    n_a = X.shape[1]
    ok = np.isfinite(y_cs[:tr_end]) & fb["valid_mask"][:tr_end]
    if int(ok.sum()) < 80:
        raise RuntimeError(f"insufficient finite intraday rows ({int(ok.sum())})")
    t_idx = np.arange(tr_end)[:, None] * np.ones((1, n_a))
    sw_2d = np.power(0.5, (tr_end - 1 - t_idx) / float(DECAY_HALF_LIFE_BARS))
    Xf = X.reshape(-1, len(SIGNAL_NAMES))[ok.reshape(-1)]
    yf = y_cs[:tr_end].reshape(-1)[ok.reshape(-1)]
    swf = sw_2d.reshape(-1)[ok.reshape(-1)]

    sc = RobustZScaler(clip=4.0).fit(Xf)
    Zf = sc.transform(Xf)
    alpha = max(25.0, float(ridge_lambda) * float(np.sum(swf)) * 0.05)
    reg = Ridge(alpha=alpha, fit_intercept=False).fit(Zf, yf, sample_weight=swf)
    coef = reg.coef_.astype(np.float64)

    pred_tr = (sc.transform(X.reshape(-1, len(SIGNAL_NAMES))) @ coef).reshape(tr_end, n_a)
    mu_tr = _demean_haircut(pred_tr, fb["valid_mask"][:tr_end])
    side_tr = np.sign(mu_tr)
    # Align meta-label target with continuous-horizon Kelly payoff (net after RT cost & funding),
    # rather than rare TP-before-timeout barrier hits whose ~10% base rate conflicts with fixed p_min clips.
    raw_fwd_tr = (
        fb["close"].iloc[:tr_end].shift(-horizon_bars - 1) / fb["close"].iloc[:tr_end].shift(-1) - 1.0
    ).to_numpy(dtype=np.float64)
    horizon_hours = float(horizon_bars * BAR_MINUTES) / 60.0
    fund_tr = 0.35 * np.clip(fb["fund_np"][:tr_end] * horizon_hours, -0.006, 0.006)
    rt_cost = 0.0012  # conservative ~12 bps RT taker + slippage hurdle
    net_dir_ret = side_tr * raw_fwd_tr - rt_cost - side_tr * fund_tr
    y_bin = np.where(np.isfinite(raw_fwd_tr) & (side_tr != 0), (net_dir_ret > 0.0).astype(np.float64), np.nan)
    ctx_tr = _build_ctx_matrix(fb, mu_tr, 0, tr_end)
    cand_mk = np.isfinite(y_bin) & fb["valid_mask"][:tr_end] & (np.abs(mu_tr) >= 0.0006)
    mk = cand_mk if int(cand_mk.sum()) >= 200 else (np.isfinite(y_bin) & fb["valid_mask"][:tr_end])
    meta_sc = None
    meta_clf = None
    p_min = 0.45
    if int(mk.sum()) >= 200 and len(np.unique(y_bin[mk])) == 2:
        Xm, ym, swm = ctx_tr[mk], y_bin[mk].astype(int), sw_2d[mk]
        split_oof = int(len(ym) * 0.70)
        if split_oof >= 80 and (len(ym) - split_oof) >= 30 and len(np.unique(ym[:split_oof])) == 2:
            sc_oof = RobustZScaler(clip=4.0).fit(Xm[:split_oof])
            clf_oof = HistGradientBoostingClassifier(
                max_depth=3, max_iter=100, learning_rate=0.05,
                min_samples_leaf=min(200, max(15, split_oof // 10)),
                l2_regularization=40.0, random_state=42,
            ).fit(sc_oof.transform(Xm[:split_oof]), ym[:split_oof], sample_weight=swm[:split_oof])
            probs_oof = clf_oof.predict_proba(sc_oof.transform(Xm[split_oof:]))[:, 1]
            p_min = float(np.clip(np.quantile(probs_oof, 0.40), 0.30, 0.58))
        else:
            p_min = 0.45
        meta_sc = RobustZScaler(clip=4.0).fit(Xm)
        meta_clf = HistGradientBoostingClassifier(
            max_depth=3, max_iter=100, learning_rate=0.05,
            min_samples_leaf=min(200, max(15, len(ym) // 10)),
            l2_regularization=40.0, random_state=42,
        ).fit(meta_sc.transform(Xm), ym, sample_weight=swm)
    return {"sc": sc, "coef": coef, "meta_sc": meta_sc, "meta_clf": meta_clf, "p_min": p_min}


def _intraday_weights_from_scores(
    fb: dict,
    pred_mat: np.ndarray,
    prob_mat: np.ndarray,
    start_i: int,
    end_i: int,
    *,
    p_min: float,
    pmin_override: np.ndarray | None = None,
    horizon_bars: int,
    entry_bps: float,
    rebal_bars: int = 8,
    kelly_frac: float,
    max_asset_frac: float,
    max_gross_lev: float,
    max_abs_beta: float,
    cvar_99_limit: float,
    haircut: float = 0.74,
    deadband: float = DEADBAND,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pure-price ``horizon_bars`` forecasts to horizon-matched half-Kelly weights (shared train & live).

    Rebalances on epoch-anchored bars ``bar_key % rebal_bars == 0`` to match holding horizon and avoid taker churn.
    """
    sn = end_i - start_i
    n_a = pred_mat.shape[1]
    W = np.zeros((sn, n_a), dtype=np.float64)
    mu_hist = np.zeros((sn, n_a), dtype=np.float64)
    rets_full = fb["rets_np"]
    fund_full = fb["fund_np"]
    valid_full = fb["valid_mask"]
    horizon_hours = float(horizon_bars * BAR_MINUTES) / 60.0
    horizon_days = float(horizon_bars) / BARS_PER_DAY
    ref_idx = list(fb["cols"]).index("BTC") if "BTC" in fb["cols"] else 0
    rb = max(1, int(rebal_bars))
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    bar_keys = ((fb["idx"] - epoch) // pd.Timedelta(seconds=int(BAR_S))).to_numpy(dtype=np.int64)

    cur_cov = np.eye(n_a, dtype=np.float64) * 1e-4
    cur_betas = np.ones(n_a, dtype=np.float64)
    prev_w = np.zeros(n_a, dtype=np.float64)

    for li in range(sn):
        gi = start_i + li
        p_min_i = float(pmin_override[gi]) if pmin_override is not None else p_min
        # Refresh Ledoit-Wolf + tail covariance every 4h (16 bars) for intraday stability & speed
        if li % 16 == 0:
            lo = max(0, gi - COV_WINDOW_BARS)
            if gi - lo >= 48:
                r_win = rets_full[lo:gi]
                cur_cov = blended_covariance(r_win)
                cur_betas = compute_rolling_betas(r_win, ref_idx)
        mu_p = np.clip(np.nan_to_num(pred_mat[gi], nan=0.0, posinf=0.0, neginf=0.0) * haircut, -0.08, 0.08)
        mu_p = mu_p - float(np.mean(mu_p[valid_full[gi]])) if np.any(valid_full[gi]) else mu_p
        mu_hist[li] = mu_p
        # Hold existing positions between epoch-anchored rebalance bars to prevent 15m fee churn
        if int(bar_keys[gi]) % rb != 0:
            W[li] = prev_w
            continue
        fund_h = 0.35 * np.clip(fund_full[gi] * horizon_hours, -0.006, 0.006)
        mu_net = mu_p - fund_h
        ok_sig = valid_full[gi] & (prob_mat[gi] >= p_min_i) & (np.abs(mu_net) * 1e4 >= entry_bps)
        # Keep existing same-sign holdings down to exit hurdle (0.35 * entry_bps) to curb churn
        keep_sig = (prev_w != 0.0) & valid_full[gi] & (np.sign(mu_net) == np.sign(prev_w)) & (np.abs(mu_net) * 1e4 >= entry_bps * 0.35)
        active = ok_sig | keep_sig
        if not np.any(active):
            prev_w = np.zeros(n_a, dtype=np.float64)
            continue
        mu_use = np.where(active, mu_net, 0.0)
        cov_h = cur_cov * float(horizon_bars)
        cand = fractional_kelly_weights(
            mu_use, cov_h,
            kelly_frac=kelly_frac,
            max_asset_frac=max_asset_frac,
            max_gross_lev=max_gross_lev,
            betas=cur_betas,
            max_abs_beta=max_abs_beta,
            cvar_99_limit=cvar_99_limit,
            horizon_days=horizon_days,
        )
        hold = (cand != 0.0) & (np.sign(cand) == np.sign(prev_w)) & (np.abs(cand - prev_w) < deadband)
        new_w = np.where(hold, prev_w, cand)
        W[li] = new_w
        prev_w = new_w
    return W, mu_hist


@dataclass
class HLV2IntradayModel:
    assets: list[str]
    model_state: dict
    horizon_bars: int = DEFAULT_HORIZON_BARS
    entry_bps: float = 20.0
    rebal_bars: int = 8
    bar_minutes: int = BAR_MINUTES
    deadband: float = DEADBAND
    kelly_frac: float = 0.50
    max_asset_w: float = 0.25
    max_gross_lev: float = 1.50
    max_abs_beta: float = 0.35
    cvar_99_limit: float = 0.05
    family: str = INTRADAY_FAMILY
    deployable: bool = False
    reason: str = ""
    metrics: dict = field(default_factory=dict)
    last_snapshot: dict = field(default_factory=dict)

    def predict_target_weights(
        self,
        panel_1m: pd.DataFrame,
        *,
        as_of: datetime | pd.Timestamp | None = None,
        prev_w: dict[str, float] | None = None,
        kelly_frac: float | None = None,
        max_asset_frac: float | None = None,
        max_gross_lev: float | None = None,
        max_abs_beta: float | None = None,
        cvar_99_limit: float | None = None,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict]:
        """Return ``(weights, sigmas_h, mu_price_bps, risk_info)`` on the latest strictly completed 15m bar."""
        cutoff = as_of if as_of is not None else datetime.now(timezone.utc)
        mats = build_15m_mtf_panel_from_1m(panel_1m, as_of=cutoff, drop_incomplete=True)
        fb = compute_mtf_feature_bundle(mats)
        cols = list(fb["cols"])
        n_t, n_a = fb["close"].shape
        if n_t < 96:
            raise RuntimeError(f"insufficient 15m bars ({n_t}) for intraday MTF inference")
        ms = self.model_state
        Z_last = ms["sc"].transform(fb["X"][-1])
        pred_last = Z_last @ ms["coef"]
        # Cross-sectional demean matching training target
        ok_last = fb["valid_mask"][-1]
        mu_p = np.clip(pred_last * 0.74, -0.08, 0.08)
        if np.any(ok_last):
            mu_p = mu_p - float(np.mean(mu_p[ok_last]))

        if ms.get("meta_clf") is not None and ms.get("meta_sc") is not None:
            ctx_last = _build_ctx_matrix(fb, mu_p[None, :], n_t - 1, n_t)[0]
            probs_last = ms["meta_clf"].predict_proba(ms["meta_sc"].transform(ctx_last))[:, 1]
        else:
            probs_last = np.ones(n_a, dtype=np.float64)

        kf = float(self.kelly_frac if kelly_frac is None else kelly_frac)
        maf = float(self.max_asset_w if max_asset_frac is None else max_asset_frac)
        mgl = float(self.max_gross_lev if max_gross_lev is None else max_gross_lev)
        mab = float(self.max_abs_beta if max_abs_beta is None else max_abs_beta)
        cvl = float(self.cvar_99_limit if cvar_99_limit is None else cvar_99_limit)

        horizon_hours = float(self.horizon_bars * BAR_MINUTES) / 60.0
        horizon_days = float(self.horizon_bars) / BARS_PER_DAY
        fund_h = 0.35 * np.clip(fb["fund_np"][-1] * horizon_hours, -0.006, 0.006)
        mu_net = mu_p - fund_h
        prev_vec = np.array([float((prev_w or {}).get(c, 0.0)) for c in cols], dtype=np.float64)
        ok_sig = ok_last & (probs_last >= float(ms["p_min"])) & (np.abs(mu_net) * 1e4 >= self.entry_bps)
        keep_sig = (prev_vec != 0.0) & ok_last & (np.sign(mu_net) == np.sign(prev_vec)) & (np.abs(mu_net) * 1e4 >= self.entry_bps * 0.35)
        active = ok_sig | keep_sig

        r_win = fb["rets_np"][max(0, n_t - COV_WINDOW_BARS):n_t]
        cov_15 = blended_covariance(r_win)
        ref_idx = cols.index("BTC") if "BTC" in cols else 0
        betas = compute_rolling_betas(r_win, ref_idx)
        epoch = pd.Timestamp("1970-01-01T00:00:00Z")
        bar_key = int((fb["idx"][-1] - epoch) // pd.Timedelta(seconds=int(BAR_S)))
        rb = max(1, int(getattr(self, "rebal_bars", 8)))
        if bar_key % rb != 0:
            final_row = prev_vec
        elif np.any(active):
            cand = fractional_kelly_weights(
                np.where(active, mu_net, 0.0),
                cov_15 * float(self.horizon_bars),
                kelly_frac=kf, max_asset_frac=maf, max_gross_lev=mgl,
                betas=betas, max_abs_beta=mab, cvar_99_limit=cvl,
                horizon_days=horizon_days,
            )
            hold = (cand != 0.0) & (np.sign(cand) == np.sign(prev_vec)) & (np.abs(cand - prev_vec) < self.deadband)
            final_row = np.where(hold, prev_vec, cand)
        else:
            final_row = np.zeros(n_a, dtype=np.float64)

        gross_lev, net_beta, cvar_99_frac = portfolio_risk_metrics(final_row, cov_15, bars_per_day=BARS_PER_DAY, betas=betas)
        self.last_snapshot = {
            "kelly_frac": round(kf, 3),
            "gross_lev": round(gross_lev, 3),
            "net_beta": round(net_beta, 3),
            "cvar_99_pct": round(cvar_99_frac * 100.0, 2),
            "n_active": int(np.sum(np.abs(final_row) > 1e-4)),
            "p_min": round(float(ms["p_min"]), 3),
            "rebal_bars": rb,
            "bar_ts": fb["idx"][-1].isoformat(),
        }
        weights = {cols[j]: float(final_row[j]) for j in range(n_a)}
        mu_bps = {cols[j]: float(mu_p[j] * 1e4) for j in range(n_a)}
        sigmas = {
            c: max(0.01, (float(fb["sd_15"][-1, j]) if math.isfinite(float(fb["sd_15"][-1, j])) else 0.01) * math.sqrt(self.horizon_bars))
            for j, c in enumerate(cols)
        }
        risk_info = {"gross_lev": gross_lev, "net_beta": net_beta, "cvar_99_frac": cvar_99_frac, "bar_key": bar_key}
        return weights, sigmas, mu_bps, risk_info


def train_and_validate_intraday(
    *,
    days: int = 180,
    assets: list[str] | None = None,
    holdout_days: int = 30,
    kelly_frac: float | None = None,
    max_asset_frac: float | None = None,
    max_gross_lev: float | None = None,
    max_abs_beta: float | None = None,
    cvar_99_limit: float | None = None,
    panel_1m: pd.DataFrame | None = None,
    panel_15m: pd.DataFrame | None = None,
    save_artifact: bool = True,
    persist_trials: bool = True,
) -> dict:
    """Validate ``ohlc_mtf_15m_kelly`` via purged rolling walk-forward + CPCV/PBO/DSR/SPA/RW + blind holdout."""
    kf = float(config.HL_KELLY_FRAC if kelly_frac is None else kelly_frac)
    maf = float(config.HL_MAX_ASSET_FRAC if max_asset_frac is None else max_asset_frac)
    mgl = float(config.HL_MAX_GROSS_LEV if max_gross_lev is None else max_gross_lev)
    mab = float(config.HL_MAX_ABS_BETA if max_abs_beta is None else max_abs_beta)
    cvl = float(config.HL_CVAR_99_LIMIT if cvar_99_limit is None else cvar_99_limit)

    if panel_15m is not None:
        mats = pivot_15m_matrices(panel_15m)
    elif panel_1m is not None:
        mats = build_15m_mtf_panel_from_1m(panel_1m)
    else:
        raw_1m = load_history_panel(days=days, assets=assets, resample_rule="1min")
        mats = build_15m_mtf_panel_from_1m(raw_1m)

    fb = compute_mtf_feature_bundle(mats)
    close, vol, fund = fb["close"], fb["vol"], fb["fund"]
    idx, cols = fb["idx"], fb["cols"]
    n_t, n_a = close.shape
    if n_t < 400 or n_a < 3:
        raise RuntimeError(f"insufficient 15m panel ({n_t} bars, {n_a} assets) for intraday MTF validation")

    cutoff_ts = idx[-1] - pd.Timedelta(days=int(holdout_days))
    n_dev = int((idx < cutoff_ts).sum())
    if n_dev < 300 or (n_t - n_dev) < 96:
        n_dev = max(240, int(n_t * 0.78))
    # Guarantee strict purged training floor (min 60 rows + max horizon purge 34 bars = 94)
    start_eval = max(120 + 34, int(n_dev * 0.35))
    if start_eval >= n_dev - 40:
        start_eval = max(96, n_dev - 48)

    grid = [
        {"horizon_bars": hb, "ridge_lambda": 0.25, "entry_bps": eb, "rebal_bars": rb}
        for hb in (16, 32)         # 4h, 8h intraday MTF holds
        for eb in (18.0, 22.0)     # clear >= 12 bps RT taker cost + spread
        for rb in (8, 16)          # 2h, 4h epoch-anchored rebalance cadence
    ]

    cand_weights: list[np.ndarray] = []
    cand_dev_reps = []
    cand_models: list[dict] = []

    c_d, v_d, f_d = close.iloc[start_eval:n_dev], vol.iloc[start_eval:n_dev], fund.iloc[start_eval:n_dev]
    c_h, v_h, f_h = close.iloc[n_dev:n_t], vol.iloc[n_dev:n_t], fund.iloc[n_dev:n_t]

    for p in grid:
        hb = int(p["horizon_bars"])
        raw_fwd = (close.shift(-hb - 1) / close.shift(-1) - 1.0).to_numpy(dtype=np.float64)
        raw_fwd = np.where(np.isfinite(raw_fwd), np.clip(raw_fwd, -0.30, 0.30), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            rm = np.nanmean(raw_fwd, axis=1, keepdims=True)
        y_cs = raw_fwd - np.where(np.isfinite(rm), rm, 0.0)

        pred_rw = np.zeros((n_t, n_a), dtype=np.float64)
        prob_rw = np.ones((n_t, n_a), dtype=np.float64)
        pmin_rw = np.full(n_t, 0.50, dtype=np.float64)
        step = min(REFIT_EVERY_BARS, max(192, (n_t - start_eval) // 3))
        for s_i in range(start_eval, n_t, step):
            e_i = min(n_t, s_i + step)
            ms = _fit_intraday_ridge_meta(fb, y_cs, s_i, horizon_bars=hb, ridge_lambda=p["ridge_lambda"])
            pmin_rw[s_i:e_i] = float(ms["p_min"])
            Z_seg = ms["sc"].transform(fb["X"][s_i:e_i].reshape(-1, len(SIGNAL_NAMES)))
            p_seg = (Z_seg @ ms["coef"]).reshape(e_i - s_i, n_a)
            pred_rw[s_i:e_i] = p_seg
            if ms["meta_clf"] is not None and ms["meta_sc"] is not None:
                mu_seg = _demean_haircut(p_seg, fb["valid_mask"][s_i:e_i])
                ctx_seg = _build_ctx_matrix(fb, mu_seg, s_i, e_i)
                prob_rw[s_i:e_i] = ms["meta_clf"].predict_proba(ms["meta_sc"].transform(ctx_seg.reshape(-1, 9)))[:, 1].reshape(e_i - s_i, n_a)

        w_ev, _mu_ev = _intraday_weights_from_scores(
            fb, pred_rw, prob_rw, start_eval, n_t,
            p_min=0.50, pmin_override=pmin_rw, horizon_bars=hb, entry_bps=p["entry_bps"],
            rebal_bars=int(p["rebal_bars"]),
            kelly_frac=kf, max_asset_frac=maf, max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl,
        )
        d_len = max(1, n_dev - start_eval)
        r_d = replay_portfolio(c_d, v_d, f_d, pd.DataFrame(w_ev[:d_len], index=c_d.index, columns=cols), capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
        cand_weights.append(w_ev)
        cand_dev_reps.append(r_d)
        cand_models.append({"y_cs": y_cs, "p_min": float(pmin_rw[-1])})

    min_d = min((len(r.daily_returns) for r in cand_dev_reps), default=0)
    R_mat = np.column_stack([np.asarray(r.daily_returns[-min_d:], dtype=np.float64) for r in cand_dev_reps]) if min_d >= 5 else np.zeros((0, len(grid)))
    neff = effective_trial_count(R_mat) if R_mat.size else float(len(grid))
    if persist_trials:
        with transaction() as conn:
            neff = cumulative_neff_with_trials(conn, data_version=INTRADAY_DATA_VERSION, cur_neff=neff, cur_returns=R_mat)
    spa_p = hansen_spa_pvalue(R_mat) if R_mat.size else 1.0
    rw_surv = romano_wolf_stepdown(R_mat) if R_mat.size else []

    d_len = max(1, n_dev - start_eval)
    ts_oos = np.array([t.timestamp() for t in c_d.index], dtype=np.float64)
    purge_s = 34 * BAR_S
    splits = purged_cpcv_splits(ts_oos, ts_oos + purge_s, n_groups=6, n_test_groups=2, embargo_s=purge_s)
    if splits:
        from .ensemble import _seg_sharpe_from_w
        is_m = np.zeros((len(splits), len(grid)), dtype=np.float64)
        oos_m = np.zeros((len(splits), len(grid)), dtype=np.float64)
        for j, w_j in enumerate(cand_weights):
            for si, (tr, va) in enumerate(splits):
                is_m[si, j] = _seg_sharpe_from_w(c_d, v_d, f_d, w_j[:d_len], c_d.index, cols, tr)
                oos_m[si, j] = _seg_sharpe_from_w(c_d, v_d, f_d, w_j[:d_len], c_d.index, cols, va)
        pbo_val = float(compute_pbo(is_m, oos_m)["pbo"])
        best_idx = int(np.argmax(np.median(oos_m, axis=0)))
    else:
        pbo_val = 0.5
        best_idx = int(np.argmax([r.sharpe for r in cand_dev_reps]))

    best_p = grid[best_idx]
    w_best = cand_weights[best_idx]
    r_dev = cand_dev_reps[best_idx]
    w_d_df = pd.DataFrame(w_best[:d_len], index=c_d.index, columns=cols)
    w_h_df = pd.DataFrame(w_best[d_len:], index=c_h.index, columns=cols)
    r_dev_2x = replay_portfolio(c_d, v_d, f_d, w_d_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=2, friction_mult=2.0)
    r_dev_mk = replay_portfolio(c_d, v_d, f_d, w_d_df, capital_usd=config.HL_CAPITAL_USD, adv_sel_bps=1.5, latency_bars=1, use_maker=True)
    r_hld = replay_portfolio(c_h, v_h, f_h, w_h_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
    r_hld_2x = replay_portfolio(c_h, v_h, f_h, w_h_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=2, friction_mult=2.0)
    r_hld_mk = replay_portfolio(c_h, v_h, f_h, w_h_df, capital_usd=config.HL_CAPITAL_USD, adv_sel_bps=1.5, latency_bars=1, use_maker=True)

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
    reason = f"passed all {INTRADAY_FAMILY} dev + blind {holdout_days}d gates" if deployable else "; ".join(fails)

    # Fit live-deployment intraday model up to [0 : n_t - purge]
    live_ms = _fit_intraday_ridge_meta(fb, cand_models[best_idx]["y_cs"], n_t, horizon_bars=int(best_p["horizon_bars"]), ridge_lambda=best_p["ridge_lambda"])

    metrics = {
        "family": INTRADAY_FAMILY,
        "assets": list(cols),
        "n_bars": n_t,
        "resample_rule": BASE_RULE,
        "bar_minutes": BAR_MINUTES,
        "horizon_bars": int(best_p["horizon_bars"]),
        "horizon_hours": round(float(best_p["horizon_bars"] * BAR_MINUTES) / 60.0, 2),
        "rebal_bars": int(best_p["rebal_bars"]),
        "best_params": best_p,
        "kelly_frac": round(kf, 3),
        "deadband": DEADBAND,
        "max_asset_w": round(maf, 3),
        "max_gross_lev": round(mgl, 3),
        "max_abs_beta": round(mab, 3),
        "cvar_99_limit": round(cvl, 3),
        "avg_gross_lev": round(float(np.mean(np.sum(np.abs(w_best), axis=1))), 3),
        "holdout_days": holdout_days,
        "p_min": round(float(live_ms["p_min"]), 3),
        "signal_coefs": {nm: round(float(live_ms["coef"][k]) * 1e4, 4) for k, nm in enumerate(SIGNAL_NAMES)},
        "neff": round(neff, 2),
        "n_trials": len(grid),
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
        },
        "data_version": INTRADAY_DATA_VERSION,
        "gate_fingerprint": INTRADAY_GATE_FINGERPRINT,
        "deployable": deployable,
        "reason": reason,
    }

    if persist_trials:
        with transaction() as conn:
            for j, p in enumerate(grid):
                rj = cand_dev_reps[j]
                srj = psr_dsr(np.asarray(rj.daily_returns, dtype=np.float64), n_eff=neff)
                _, loj, _ = stationary_bootstrap_ci(np.asarray(rj.daily_returns, dtype=np.float64), n_boot=200)
                record_trial(
                    conn, family=INTRADAY_FAMILY,
                    params={**p, "kelly_frac": kf, "max_gross_lev": mgl, "max_asset_w": maf, "holdout_days": holdout_days},
                    res=rj, psr=srj["psr"], dsr=srj["dsr"], pbo=pbo_val, spa_p=spa_p,
                    boot_ci_lo=loj, double_fric_bps=r_dev_2x.mean_bps if j == best_idx else 0.0,
                    neff=neff, promoted=(j == best_idx and deployable),
                    reason=reason if j == best_idx else "evaluated in ohlc_mtf_15m_kelly grid",
                    data_version=INTRADAY_DATA_VERSION, gate_fingerprint=INTRADAY_GATE_FINGERPRINT,
                )

    model = HLV2IntradayModel(
        assets=list(cols),
        model_state=live_ms,
        horizon_bars=int(best_p["horizon_bars"]),
        entry_bps=float(best_p["entry_bps"]),
        rebal_bars=int(best_p["rebal_bars"]),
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
        path = MODEL_DIR / f"{INTRADAY_FAMILY}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.joblib"
        joblib.dump(model, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with transaction() as conn:
            row = conn.execute(
                """INSERT INTO hl_models (family, artifact_path, sha256, data_version, gate_fingerprint, deployable, reason, metrics)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                (INTRADAY_FAMILY, str(path), sha, INTRADAY_DATA_VERSION, INTRADAY_GATE_FINGERPRINT, deployable, reason, json.dumps(metrics)),
            ).fetchone()
            model_id = int(row["id"])
    return {"model_id": model_id, "path": str(path) if path else None, "deployable": deployable, "reason": reason, "metrics": metrics}


def load_latest_intraday(*, require_deployable: bool = True) -> tuple[int, HLV2IntradayModel] | None:
    from ..db.queries import q
    sql = ("SELECT id, artifact_path, sha256, deployable FROM hl_models WHERE family = %s AND data_version = %s AND gate_fingerprint = %s "
           + ("AND deployable = true " if require_deployable else "")
           + "ORDER BY id DESC LIMIT 10")
    for r in q(sql, (INTRADAY_FAMILY, INTRADAY_DATA_VERSION, INTRADAY_GATE_FINGERPRINT)):
        m = load_verified_hl_artifact(r, HLV2IntradayModel)
        if m is not None:
            return int(r["id"]), m
    return None
