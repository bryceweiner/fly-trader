"""Deterministic Go/No-Go TradingView + ForexFactory TMS (#334035) Entry & Exit Engine.

Single canonical code path shared by discrete-event backtesting and live ``hl_engine``:
  - Layer 1 — Hard NO_GO veto gate (chop/flat 5 EMA, blow-off >2x ATR7, late APB candle #4+, risk/cost bounds).
  - Layer 2 — 4 interacting deterministic entry playbooks (strictly causal, zero repaint):
      * ``tms_apb_tdi``             Britpip7 TMS (Synergy APB + 5 EMA shift+2 + TDI 13/2/7/34 + Stoch 8,3,3 + MTF RSI 10)
      * ``squeeze_reclaim_trend``   LazyBear Squeeze Fire + Reclaim Band/POC + Supertrend/PMax + HMA/SSL + CMF/CVD + LUBE
      * ``smc_aftershock_pullback`` LuxAlgo BOS/CHoCH + OB/FVG pullback + Aftershock Reload + Kalman/WaveTrend/StochRSI
      * ``sweep_fakeout_mr``        MSP/Rasta Sweep & Fakeout + Drift range filter + TDI 32/68 Sharkfin + BTC lead-lag
  - Layer 3 — Independent deterministic exit state machine (evaluated every tick & bar close):
      * Initial hard SL: ``max(confirmed swing, 1.5×ATR7)`` capped at ``2.0×ATR7``
      * Stepped exits: TP1 ``1.0×ATR7`` (close 50%, SL -> BE+fee), TP2 ``2.0×ATR7`` (close 25%, SL -> TP1)
      * Winner-only Add-On Candles (AOC): scale-in strictly AFTER TP1 hit & SL at BE (never into a loser)
      * Runner trail: tighten-only ``Chandelier(22,3)`` / ``UT Bot(10,1.5)`` / ``Grover Activator``
      * Signal invalidations: TDI crossback, APB color flip, opposing BOS/CHoCH, Supertrend flip, max-hold timeout
  - Layer 4 — Unified 0.50x half-Kelly / volatility risk sizing (``risk.py``) + maker-first ``Alo`` passive execution.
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

from .. import config
from ..db.connection import transaction
from .alpha import MODEL_DIR, load_verified_hl_artifact, save_hl_artifact
from .ensemble import compute_rolling_betas
from .features import mtf_align_asof, rsi, signed_delta_ratio
from .indicators import (
    adx_dmi,
    aftershock_reload,
    asset_strength_index,
    candle_reversal_patterns,
    causal_volume_profile_poc,
    chandelier_exit,
    cmf,
    confirmed_fractals,
    elder_ray,
    ema,
    ema_shifted,
    grover_llorens_activator,
    heiken_ashi_apb,
    hull_ma,
    hurst_exponent,
    ichimoku,
    kalman_ratchet,
    lube_time_at_price,
    mfi,
    pmax,
    reclaim_band,
    rolling_vwap_bands,
    smc_structure,
    sonic_shi_channel,
    squeeze_momentum,
    ssl_channel,
    stoch_full,
    stoch_rsi,
    supertrend,
    tdi,
    ut_bot_trail,
    wilder_atr,
)
from .recorder import _agg_source, load_history_panel, load_max_history_panel, resample_asset_frame
from .risk import blended_covariance, portfolio_risk_metrics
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

RULES_FAMILY = "tv_tms_rules_kelly"
RULES_DATA_VERSION = "hl-rules-v1"
RULES_GATE_FINGERPRINT = "hl-tv-tms-rules-cpcv-spa-rw-2x"

ALL_PLAYBOOKS: tuple[str, ...] = (
    "tms_apb_tdi",
    "squeeze_reclaim_trend",
    "smc_aftershock_pullback",
    "sweep_fakeout_mr",
)

TF_META: dict[str, dict] = {
    "15min": {"bar_minutes": 15, "bar_s": 900.0, "bars_per_day": 96.0, "max_hold_bars": 32, "htf_rules": ("1h", "4h", "1D"), "lube_win": 300, "poc_win": 96, "pivot_len": 5},
    "4h": {"bar_minutes": 240, "bar_s": 14400.0, "bars_per_day": 6.0, "max_hold_bars": 30, "htf_rules": ("1D",), "lube_win": 180, "poc_win": 60, "pivot_len": 5},
    "1D": {"bar_minutes": 1440, "bar_s": 86400.0, "bars_per_day": 1.0, "max_hold_bars": 20, "htf_rules": ("7D",), "lube_win": 120, "poc_win": 45, "pivot_len": 3},
}

BE_FEE_BUFFER = 0.0012  # 12 bps buffer covers RT fees on BE stop moves


def _pivot_ohlcv(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if panel.empty:
        raise RuntimeError("empty OHLCV panel for rules engine")
    work = panel.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    work["asset"] = work["asset"].astype(str).str.upper()
    close = work.pivot_table(index="ts", columns="asset", values="close", aggfunc="last").sort_index()
    ok_cols = close.columns[close.notna().mean() >= 0.45]
    close = close[ok_cols].ffill(limit=4)
    open_ = work.pivot_table(index="ts", columns="asset", values="open", aggfunc="first").reindex_like(close).fillna(close) if "open" in work.columns else close.copy()
    high = work.pivot_table(index="ts", columns="asset", values="high", aggfunc="max").reindex_like(close).fillna(close) if "high" in work.columns else close.copy()
    low = work.pivot_table(index="ts", columns="asset", values="low", aggfunc="min").reindex_like(close).fillna(close) if "low" in work.columns else close.copy()
    vol = work.pivot_table(index="ts", columns="asset", values="vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0) if "vol_usd" in work.columns else pd.DataFrame(0.0, index=close.index, columns=close.columns)
    buy_v = work.pivot_table(index="ts", columns="asset", values="buy_vol_usd", aggfunc=lambda s: s.sum(min_count=1)).reindex_like(close) if "buy_vol_usd" in work.columns else pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    sell_v = work.pivot_table(index="ts", columns="asset", values="sell_vol_usd", aggfunc=lambda s: s.sum(min_count=1)).reindex_like(close) if "sell_vol_usd" in work.columns else pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    fund = work.pivot_table(index="ts", columns="asset", values="funding_1h", aggfunc="mean").reindex_like(close).ffill().fillna(0.0) if "funding_1h" in work.columns else pd.DataFrame(0.0, index=close.index, columns=close.columns)
    out = {"open": open_, "high": high, "low": low, "close": close, "vol": vol, "buy_vol": buy_v, "sell_vol": sell_v, "funding": fund}
    if "source" in work.columns:
        out["source"] = work.pivot_table(index="ts", columns="asset", values="source", aggfunc="last").reindex_like(close)
    return out


def hansen_spa(
    returns_matrix: np.ndarray,
    *,
    total_evaluated_candidates: int = 1,
    n_boot: int = 500,
    seed: int = 42,
    max_lag: int | None = None,
) -> float:
    """Hansen (2005) SPA p-value enforcing full out-of-sample candidate-matrix dimensionality.

    Guards against data-snooping distortion where a caller passes a single pre-selected ``(T, 1)`` column
    after screening ``total_evaluated_candidates > 1`` strategies.
    """
    R = np.asarray(returns_matrix, dtype=np.float64)
    if R.ndim != 2:
        raise ValueError(f"hansen_spa requires a 2D (T_oos, M_candidates) matrix, got ndim={R.ndim}")
    tot = int(total_evaluated_candidates)
    if tot > 1 and R.shape[1] < tot:
        raise ValueError(
            f"hansen_spa requires all {tot} evaluated candidate columns (got M={R.shape[1]}); "
            "passing a pre-selected subset invalidates multiple-testing correction"
        )
    if R.shape[0] == 0 or R.shape[1] == 0:
        return 1.0
    return float(hansen_spa_pvalue(R, n_boot=n_boot, seed=seed, max_lag=max_lag))


def _epoch_resample_rule(rule: str) -> str:
    """Convert calendar day-based rules (e.g. ``'7D'``, ``'1D'``) to Tick-like equivalents so ``origin='epoch'`` applies."""
    td = pd.Timedelta(rule)
    secs = int(td.total_seconds())
    if secs > 0 and td == pd.Timedelta(seconds=secs):
        if secs % 3600 == 0:
            return f"{secs // 3600}h"
        if secs % 60 == 0:
            return f"{secs // 60}min"
        return f"{secs}s"
    return rule


def resample_panel_ohlcv(
    df: pd.DataFrame,
    rule: str,
    *,
    as_of: pd.Timestamp | None = None,
    drop_incomplete: bool = False,
) -> dict[str, pd.DataFrame]:
    """Resample any raw 1m/4h panel cleanly (left-labeled open-time, epoch-anchored for multi-day rules) into OHLCV matrices."""
    if df.empty:
        raise RuntimeError(f"empty panel for resample rule {rule}")
    work = df.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    work["asset"] = work["asset"].astype(str).str.upper()
    bar_td = pd.Timedelta(rule)
    use_epoch_direct = bar_td > pd.Timedelta("1D")
    tick_rule = _epoch_resample_rule(rule)
    cutoff: pd.Timestamp | None = None
    if drop_incomplete:
        cutoff = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    parts = []
    for asset, grp in work.groupby("asset"):
        if use_epoch_direct:
            g = grp.sort_values("ts").set_index("ts")
            agg = {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "vol_usd": lambda s: float(s.sum(min_count=1)),
                "buy_vol_usd": lambda s: float(s.sum(min_count=1)),
                "sell_vol_usd": lambda s: float(s.sum(min_count=1)),
                "n_trades": lambda s: float(s.sum(min_count=1)),
                "funding_1h": "mean",
                "premium_bps": "mean",
                "source": _agg_source,
            }
            rs = g.resample(tick_rule, label="left", closed="left", origin="epoch").agg(
                {k: v for k, v in agg.items() if k in g.columns}
            )
            rs = rs.dropna(subset=["close"])
            if cutoff is not None:
                rs = rs[(rs.index + bar_td) <= cutoff]
            rs["asset"] = str(asset).upper()
            rs = rs.reset_index()
        else:
            rs = resample_asset_frame(grp, str(asset), resample_rule=rule, as_of=as_of, drop_incomplete=drop_incomplete)
        if not rs.empty:
            parts.append(rs)
    if not parts:
        raise RuntimeError(f"no {rule} bars produced from panel")
    return _pivot_ohlcv(pd.concat(parts, ignore_index=True))


def _htf_rsi10(close: pd.DataFrame, rule: str, base_idx: pd.DatetimeIndex) -> pd.DataFrame:
    tick_rule = _epoch_resample_rule(rule)
    c_h = close.resample(tick_rule, label="left", closed="left", origin="epoch").last().dropna(how="all")
    r_h = rsi(c_h, period=10)
    return mtf_align_asof(base_idx, r_h, rule).fillna(50.0)


def _htf_ema_bias(close: pd.DataFrame, rule: str, base_idx: pd.DatetimeIndex, span: int = 50) -> pd.DataFrame:
    tick_rule = _epoch_resample_rule(rule)
    c_h = close.resample(tick_rule, label="left", closed="left", origin="epoch").last().dropna(how="all")
    e_h = ema(c_h, span)
    b_h = pd.DataFrame(np.where(c_h > e_h, 1.0, np.where(c_h < e_h, -1.0, 0.0)), index=c_h.index, columns=c_h.columns)
    return mtf_align_asof(base_idx, b_h, rule).fillna(0.0)


def compute_rules_bundle(mats: dict[str, pd.DataFrame], *, timeframe: str = "15min") -> dict:
    """Compute the full zero-repaint TMS + TradingView indicator bundle for ``timeframe`` (``15min`` | ``4h`` | ``1D``)."""
    meta = TF_META.get(timeframe)
    if meta is None:
        raise ValueError(f"unsupported timeframe {timeframe!r}; expected one of {tuple(TF_META)}")
    open_, high, low, close = mats["open"], mats["high"], mats["low"], mats["close"]
    vol, buy_v, sell_v, fund = mats["vol"], mats["buy_vol"], mats["sell_vol"], mats["funding"]
    idx, cols = close.index, list(close.columns)

    apb = heiken_ashi_apb(open_, high, low, close)
    tdi_d = tdi(close)
    ema5_s2 = ema_shifted(high, low, close, length=5, shift=2, use_typical=True)
    ema5_slope = ema5_s2 - ema5_s2.shift(1)
    ema100 = ema(close, 100)
    ema200 = ema(close, 200)
    st8_k, st8_d = stoch_full(high, low, close, k_len=8, smooth_k=3, smooth_d=3)
    pats = candle_reversal_patterns(open_, high, low, close)
    frac = confirmed_fractals(high, low, wing=2)
    shi = sonic_shi_channel(close, window=60)
    strength = asset_strength_index(close, windows=(8, 24, 72) if timeframe == "1D" else (16, 64, 192))

    atr7 = apb["atr7"]
    atr14 = wilder_atr(high, low, close, 14)
    st = supertrend(high, low, close, length=10, mult=3.0)
    hurst = hurst_exponent(close, window=min(100, max(40, len(close) // 4)))
    pm = pmax(high, low, close, ma_len=10, atr_len=10, mult=3.0)
    rc = reclaim_band(high, low, close, atr_len=14, mult=2.8)
    km = kalman_ratchet(close, high, low, wr_len=14)
    hma = hull_ma(close, 55)
    ssl = ssl_channel(high, low, close, length=10)
    ichi = ichimoku(high, low, close)
    sqz = squeeze_momentum(high, low, close)
    from .indicators import wavetrend
    wt = wavetrend(high, low, close)
    adx = adx_dmi(high, low, close, length=14)
    srsi_k, srsi_d = stoch_rsi(close)
    er = elder_ray(high, low, close, ema_len=20)
    smc = smc_structure(open_, high, low, close, pivot_len=int(meta["pivot_len"]))
    ash = aftershock_reload(open_, high, low, close, vol)

    cmf_df = cmf(high, low, close, vol, length=20).fillna(0.0)
    mfi_df = mfi(high, low, close, vol, length=14)
    vw_win = 96 if timeframe == "15min" else (24 if timeframe == "4h" else 20)
    vwap_b = rolling_vwap_bands(high, low, close, vol, window=vw_win)
    poc = causal_volume_profile_poc(high, low, close, vol, window=int(meta["poc_win"]), n_bins=16, step=4 if timeframe == "15min" else 2)
    lube = lube_time_at_price(close, atr14.fillna(atr7), window=int(meta["lube_win"]), band_mult=0.25)

    # Regime-aware causal volume normalization: prevents 5-20x Binance->HL seam drops from starving rel_vol breakouts
    src_df = mats.get("source")
    if src_df is not None and not src_df.empty:
        vol_ma = pd.DataFrame(np.nan, index=vol.index, columns=vol.columns, dtype=np.float64)
        for col in vol.columns:
            if col not in src_df.columns:
                vol_ma[col] = vol[col].rolling(20, min_periods=5).mean()
                continue
            s_col = src_df[col].ffill().fillna("__default__").astype(str)
            first_src = s_col.iloc[0] if len(s_col) else "__default__"
            for reg_val, grp_idx in s_col.groupby(s_col).groups.items():
                mp = 5 if reg_val == first_src else 2
                vol_ma.loc[grp_idx, col] = vol.loc[grp_idx, col].rolling(20, min_periods=mp).mean()
        vol_ma = vol_ma.replace(0.0, np.nan)
    else:
        vol_ma = vol.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    rel_vol = (vol / vol_ma).clip(0.0, 10.0).fillna(1.0)
    dr = signed_delta_ratio(buy_v, sell_v).fillna(0.0)
    cvd_ema = dr.ewm(span=4, min_periods=1).mean().fillna(0.0)

    # Strictly causal HTF Lawgirl RSI(10) & EMA bias
    htf_rsi_list = [_htf_rsi10(close, r, idx) for r in meta["htf_rules"]]
    htf_rsi_bias = sum((df > 50.0).astype(float) - (df < 50.0).astype(float) for df in htf_rsi_list) / float(len(htf_rsi_list))
    htf_ema_bias = _htf_ema_bias(close, meta["htf_rules"][-1], idx, span=21 if timeframe == "1D" else 50)

    # BTC lead-lag catch-up (NO extra shift!)
    rets = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    sd_r = rets.rolling(48, min_periods=12).std().replace(0.0, np.nan).fillna(0.01)
    ref_col = "BTC" if "BTC" in cols else cols[0]
    lb_k = 4 if timeframe == "15min" else 1
    btc_mv = close[ref_col].pct_change(lb_k).fillna(0.0)
    own_mv = close.pct_change(lb_k).fillna(0.0)
    btc_lead = (own_mv.rsub(btc_mv, axis=0) / (sd_r * math.sqrt(lb_k))).clip(-4.0, 4.0).fillna(0.0)

    # Exit trail levels
    ch_long, ch_short = chandelier_exit(high, low, close, length=22, mult=3.0)
    ut = ut_bot_trail(open_, high, low, close, key_value=1.5, atr_len=10, use_ha=False)
    grv = grover_llorens_activator(high, low, close, length=20, mult=2.0)

    # Precompute numpy arrays for fast deterministic evaluation in both backtest and live
    c_np = close.to_numpy(dtype=np.float64)
    o_np = open_.to_numpy(dtype=np.float64)
    h_np = high.to_numpy(dtype=np.float64)
    l_np = low.to_numpy(dtype=np.float64)
    a7_np = atr7.to_numpy(dtype=np.float64)
    a14_np = atr14.to_numpy(dtype=np.float64)
    a_ratio_np = apb["atr1_atr7_ratio"].to_numpy(dtype=np.float64)
    ha_col_np = apb["ha_color"].to_numpy(dtype=np.float64)
    ha_run_np = apb["ha_run_len"].to_numpy(dtype=np.float64)
    ha_body_np = apb["ha_body_ratio"].to_numpy(dtype=np.float64)
    ha_wsym_np = apb["ha_wick_sym"].to_numpy(dtype=np.float64)

    prev_bull_pat = (pats["doji"].shift(1).fillna(False) | pats["hammer"].shift(1).fillna(False) | pats["inside_bar"].shift(1).fillna(False) | pats["bull_engulf"].shift(1).fillna(False) | pats["bull_engulf"]).to_numpy(dtype=bool)
    prev_bear_pat = (pats["doji"].shift(1).fillna(False) | pats["shooting_star"].shift(1).fillna(False) | pats["inside_bar"].shift(1).fillna(False) | pats["bear_engulf"].shift(1).fillna(False) | pats["bear_engulf"]).to_numpy(dtype=bool)

    return {
        "timeframe": timeframe,
        "meta": meta,
        "idx": idx,
        "cols": cols,
        "open": open_, "high": high, "low": low, "close": close, "vol": vol, "funding": fund,
        "o_np": o_np, "h_np": h_np, "l_np": l_np, "c_np": c_np,
        "v_np": np.nan_to_num(vol.to_numpy(dtype=np.float64), nan=0.0),
        "f_np": np.nan_to_num(fund.to_numpy(dtype=np.float64), nan=0.0),
        "rets_np": rets.to_numpy(dtype=np.float64),
        "valid_np": close.notna().to_numpy(dtype=bool),
        "atr7": a7_np, "atr14": a14_np, "atr1_atr7": a_ratio_np,
        "ha_col": ha_col_np, "ha_run": ha_run_np, "ha_body": ha_body_np, "ha_wsym": ha_wsym_np,
        "tdi_g": tdi_d["green"].to_numpy(dtype=np.float64),
        "tdi_r": tdi_d["red"].to_numpy(dtype=np.float64),
        "tdi_y": tdi_d["yellow"].to_numpy(dtype=np.float64),
        "tdi_r_slope": tdi_d["red_slope"].to_numpy(dtype=np.float64),
        "tdi_cross_up": tdi_d["cross_up"].to_numpy(dtype=bool),
        "tdi_cross_dn": tdi_d["cross_dn"].to_numpy(dtype=bool),
        "tdi_mbl_up": tdi_d["mbl_bounce_up"].to_numpy(dtype=bool),
        "tdi_mbl_dn": tdi_d["mbl_bounce_dn"].to_numpy(dtype=bool),
        "tdi_shark_up": tdi_d["sharkfin_up"].to_numpy(dtype=bool),
        "tdi_shark_dn": tdi_d["sharkfin_dn"].to_numpy(dtype=bool),
        "tdi_hook_up": tdi_d["hook_up"].to_numpy(dtype=bool),
        "tdi_hook_dn": tdi_d["hook_dn"].to_numpy(dtype=bool),
        "ema5_s2": ema5_s2.to_numpy(dtype=np.float64),
        "ema5_slope": ema5_slope.to_numpy(dtype=np.float64),
        "ema100": ema100.to_numpy(dtype=np.float64),
        "ema200": ema200.to_numpy(dtype=np.float64),
        "st8_k": st8_k.to_numpy(dtype=np.float64),
        "st8_d": st8_d.to_numpy(dtype=np.float64),
        "prev_bull_pat": prev_bull_pat,
        "prev_bear_pat": prev_bear_pat,
        "frac_h": frac["frac_high"].to_numpy(dtype=np.float64),
        "frac_l": frac["frac_low"].to_numpy(dtype=np.float64),
        "shi_pos": shi["pos"].to_numpy(dtype=np.float64),
        "strength": strength.to_numpy(dtype=np.float64),
        "st_dir": st["dir"].to_numpy(dtype=np.float64),
        "st_flip_up": st["flip_up"].to_numpy(dtype=bool),
        "st_flip_dn": st["flip_dn"].to_numpy(dtype=bool),
        "pmax_dir": pm["dir"].to_numpy(dtype=np.float64),
        "reclaim_dir": rc["dir"].to_numpy(dtype=np.float64),
        "hurst": hurst.to_numpy(dtype=np.float64),
        "kalman_line": km["line"].to_numpy(dtype=np.float64),
        "kalman_dir": km["dir"].to_numpy(dtype=np.float64),
        "williams_r": km["williams_r"].to_numpy(dtype=np.float64),
        "hma_line": hma["hma"].to_numpy(dtype=np.float64),
        "ssl_dir": ssl["dir"].to_numpy(dtype=np.float64),
        "ichi_above": ichi["above_cloud"].to_numpy(dtype=bool),
        "ichi_below": ichi["below_cloud"].to_numpy(dtype=bool),
        "sqz_fired": sqz["sqz_fired"].to_numpy(dtype=bool),
        "sqz_on": sqz["sqz_on"].to_numpy(dtype=bool),
        "sqz_momo": sqz["momo"].to_numpy(dtype=np.float64),
        "sqz_momo_up": sqz["momo_rising"].to_numpy(dtype=bool),
        "wt1": wt["wt1"].to_numpy(dtype=np.float64),
        "wt2": wt["wt2"].to_numpy(dtype=np.float64),
        "wt_os_up": wt["os_cross_up"].to_numpy(dtype=bool),
        "wt_ob_dn": wt["ob_cross_dn"].to_numpy(dtype=bool),
        "adx": adx["adx"].to_numpy(dtype=np.float64),
        "plus_di": adx["plus_di"].to_numpy(dtype=np.float64),
        "minus_di": adx["minus_di"].to_numpy(dtype=np.float64),
        "srsi_k": srsi_k.to_numpy(dtype=np.float64),
        "srsi_d": srsi_d.to_numpy(dtype=np.float64),
        "elder_bull": er["bull"].to_numpy(dtype=np.float64),
        "elder_bear": er["bear"].to_numpy(dtype=np.float64),
        "smc_trend": smc["trend"].to_numpy(dtype=np.float64),
        "smc_sh": smc["swing_high"].to_numpy(dtype=np.float64),
        "smc_sl": smc["swing_low"].to_numpy(dtype=np.float64),
        "bos_up": smc["bos_up"].to_numpy(dtype=bool),
        "bos_dn": smc["bos_dn"].to_numpy(dtype=bool),
        "choch_up": smc["choch_up"].to_numpy(dtype=bool),
        "choch_dn": smc["choch_dn"].to_numpy(dtype=bool),
        "sweep_low": smc["sweep_low"].to_numpy(dtype=bool),
        "sweep_high": smc["sweep_high"].to_numpy(dtype=bool),
        "in_bull_fvg": smc["in_bull_fvg"].to_numpy(dtype=bool),
        "in_bear_fvg": smc["in_bear_fvg"].to_numpy(dtype=bool),
        "in_bull_ob": smc["in_bull_ob"].to_numpy(dtype=bool),
        "in_bear_ob": smc["in_bear_ob"].to_numpy(dtype=bool),
        "double_top": smc["double_top"].to_numpy(dtype=bool),
        "double_bot": smc["double_bot"].to_numpy(dtype=bool),
        "reload_long": ash["reload_long"].to_numpy(dtype=bool),
        "reload_short": ash["reload_short"].to_numpy(dtype=bool),
        "cmf": cmf_df.to_numpy(dtype=np.float64),
        "mfi": mfi_df.to_numpy(dtype=np.float64),
        "vwap": vwap_b["vwap"].to_numpy(dtype=np.float64),
        "vwap_z": vwap_b["z"].to_numpy(dtype=np.float64),
        "poc": poc.to_numpy(dtype=np.float64),
        "lube": lube.to_numpy(dtype=np.float64),
        "rel_vol": rel_vol.to_numpy(dtype=np.float64),
        "cvd": cvd_ema.to_numpy(dtype=np.float64),
        "htf_rsi_bias": htf_rsi_bias.to_numpy(dtype=np.float64),
        "htf_ema_bias": htf_ema_bias.to_numpy(dtype=np.float64),
        "btc_lead": btc_lead.to_numpy(dtype=np.float64),
        "ch_long": ch_long.to_numpy(dtype=np.float64),
        "ch_short": ch_short.to_numpy(dtype=np.float64),
        "ut_trail": ut["trail"].to_numpy(dtype=np.float64),
        "ut_dir": ut["dir"].to_numpy(dtype=np.float64),
        "grv_trail": grv["trail"].to_numpy(dtype=np.float64),
    }


def _finite(x: float, default: float = 0.0) -> float:
    return float(x) if math.isfinite(x) else default


def evaluate_bar_decisions(
    b: dict,
    t: int,
    *,
    playbooks: tuple[str, ...] = ALL_PLAYBOOKS,
) -> dict[str, dict]:
    """Evaluate deterministic Go/No-Go checklists, levels, AOC flags, and exits for ALL assets at bar ``t``."""
    out: dict[str, dict] = {}
    cols = b["cols"]
    pb_set = set(playbooks)
    for j, asset in enumerate(cols):
        if not b["valid_np"][t, j]:
            out[asset] = {"decision": "NO_GO", "side": 0, "playbook": None, "score": 0.0, "blocked_by": ["missing_bar"], "entry_reasons": [], "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False, "checklist": {}}
            continue
        c = float(b["c_np"][t, j])
        o = float(b["o_np"][t, j])
        h = float(b["h_np"][t, j])
        l = float(b["l_np"][t, j])
        a7 = _finite(b["atr7"][t, j], c * 0.01)
        a14 = _finite(b["atr14"][t, j], a7)
        if c <= 0 or a7 <= 0:
            out[asset] = {"decision": "NO_GO", "side": 0, "playbook": None, "score": 0.0, "blocked_by": ["invalid_price_or_atr"], "entry_reasons": [], "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False, "checklist": {}}
            continue

        ar = _finite(b["atr1_atr7"][t, j], 1.0)
        rng_atr14 = (h - l) / max(a14, 1e-12)
        adx_v = _finite(b["adx"][t, j], 0.0)
        ema5 = _finite(b["ema5_s2"][t, j], c)
        ema5_sl = _finite(b["ema5_slope"][t, j], 0.0)
        ema5_flat = abs(ema5_sl) < (0.04 * a7)
        ha_col = int(b["ha_col"][t, j])
        ha_run = int(b["ha_run"][t, j])
        tdi_g = _finite(b["tdi_g"][t, j], 50.0)
        tdi_r = _finite(b["tdi_r"][t, j], 50.0)
        tdi_r_sl = _finite(b["tdi_r_slope"][t, j], 0.0)
        st8_k = _finite(b["st8_k"][t, j], 50.0)
        st8_d = _finite(b["st8_d"][t, j], 50.0)
        hurst_v = _finite(b["hurst"][t, j], 0.5)
        lube_v = _finite(b["lube"][t, j], 0.5)
        poc_v = _finite(b["poc"][t, j], c)
        vwap_v = _finite(b["vwap"][t, j], c)
        vwap_z = _finite(b["vwap_z"][t, j], 0.0)
        rv_v = _finite(b["rel_vol"][t, j], 1.0)
        cmf_v = _finite(b["cmf"][t, j], 0.0)
        mfi_v = _finite(b["mfi"][t, j], 50.0)
        cvd_v = _finite(b["cvd"][t, j], 0.0)
        strength_v = _finite(b["strength"][t, j], 50.0)
        htf_rsi_b = _finite(b["htf_rsi_bias"][t, j], 0.0)
        htf_ema_b = _finite(b["htf_ema_bias"][t, j], 0.0)
        btc_lead_v = _finite(b["btc_lead"][t, j], 0.0)
        st_dir = int(b["st_dir"][t, j])
        pmax_dir = int(b["pmax_dir"][t, j])
        ssl_dir = int(b["ssl_dir"][t, j])
        hma_v = _finite(b["hma_line"][t, j], c)
        km_line = _finite(b["kalman_line"][t, j], c)
        km_dir = int(b["kalman_dir"][t, j])
        wr_v = _finite(b["williams_r"][t, j], -50.0)
        sqz_momo = _finite(b["sqz_momo"][t, j], 0.0)
        sqz_fired = bool(b["sqz_fired"][t, j])
        sqz_on = bool(b["sqz_on"][t, j])
        wt1 = _finite(b["wt1"][t, j], 0.0)
        wt2 = _finite(b["wt2"][t, j], 0.0)
        srsi_k = _finite(b["srsi_k"][t, j], 50.0)
        srsi_d = _finite(b["srsi_d"][t, j], 50.0)
        e_bull = _finite(b["elder_bull"][t, j], 0.0)
        e_bear = _finite(b["elder_bear"][t, j], 0.0)
        smc_tr = int(b["smc_trend"][t, j])
        sw_l = _finite(b["sweep_low"][t, j], 0.0) > 0
        sw_h = _finite(b["sweep_high"][t, j], 0.0) > 0
        drift_ok = rng_atr14 <= 2.0  # Drift / Britpip7 #5 wide-candle filter

        # ---- Layer 1: Hard NO_GO veto gate
        blocked: list[str] = []
        if not drift_ok:
            blocked.append("wide_blowoff_candle(>2xATR14)")
        chop_block = (adx_v < 18.0) and ema5_flat and (not sqz_fired) and (not sw_l) and (not sw_h)
        if chop_block:
            blocked.append("chop_flat(ADX<18&5EMA_flat)")
        # TP1 target = 1.0*ATR7 must clear 3x conservative taker RT (~27 bps) so trades aren't eaten by fees
        tp1_bps = (a7 / c) * 1e4
        if tp1_bps < 28.0:
            blocked.append(f"atr7_too_tight({tp1_bps:.0f}bps<28)")

        # ---- Layer 2: Interacting Deterministic Playbooks
        long_pbs: list[str] = []
        short_pbs: list[str] = []
        long_reasons: list[str] = []
        short_reasons: list[str] = []
        l_bonus = 0.0
        s_bonus = 0.0

        # Playbook A: Britpip7 TMS (Synergy APB + 5 EMA shift+2 + TDI 13/2/7/34 + Stoch 8,3,3 + Lawgirl MTF RSI 10)
        if "tms_apb_tdi" in pb_set:
            apb_ok_range = 0.75 <= ar <= 2.0
            tdi_l_trig = (bool(b["tdi_cross_up"][t, j]) or bool(b["tdi_mbl_up"][t, j])) and (tdi_r_sl >= -0.05) and (tdi_g > tdi_r)
            tdi_s_trig = (bool(b["tdi_cross_dn"][t, j]) or bool(b["tdi_mbl_dn"][t, j])) and (tdi_r_sl <= 0.05) and (tdi_g < tdi_r)
            stoch_l = (st8_k > st8_d) or (st8_k > 50.0 and st8_k >= _finite(b["st8_k"][max(0, t - 1), j], st8_k))
            stoch_s = (st8_k < st8_d) or (st8_k < 50.0 and st8_k <= _finite(b["st8_k"][max(0, t - 1), j], st8_k))
            htf_l_ok = (htf_rsi_b > 0) or (tdi_g <= 38.0 and bool(b["prev_bull_pat"][t, j]))
            htf_s_ok = (htf_rsi_b < 0) or (tdi_g >= 62.0 and bool(b["prev_bear_pat"][t, j]))
            if ha_col > 0 and ha_run in (1, 2) and apb_ok_range and c > ema5 and tdi_l_trig and stoch_l and htf_l_ok:
                long_pbs.append("tms_apb_tdi")
                long_reasons.append(f"APB#{ha_run}+5EMA+TDI_up+Stoch8")
                if bool(b["prev_bull_pat"][t, j]): l_bonus += 0.10; long_reasons.append("rev_candle")
                if strength_v >= 65.0: l_bonus += 0.08
                if math.isfinite(b["frac_h"][t, j]) and c > float(b["frac_h"][t, j]): l_bonus += 0.08; long_reasons.append("frac_break")
            if ha_col < 0 and ha_run in (1, 2) and apb_ok_range and c < ema5 and tdi_s_trig and stoch_s and htf_s_ok:
                short_pbs.append("tms_apb_tdi")
                short_reasons.append(f"APB#{ha_run}+5EMA+TDI_dn+Stoch8")
                if bool(b["prev_bear_pat"][t, j]): s_bonus += 0.10; short_reasons.append("rev_candle")
                if strength_v <= 35.0: s_bonus += 0.08
                if math.isfinite(b["frac_l"][t, j]) and c < float(b["frac_l"][t, j]): s_bonus += 0.08; short_reasons.append("frac_break")

        # Playbook B: LazyBear Squeeze Fire + Reclaim Band/POC + Supertrend/PMax + HMA/SSL + CMF/CVD + LUBE
        if "squeeze_reclaim_trend" in pb_set:
            # Overhead POC resistance check: avoid longing straight into heavy volume profile supply <0.5*ATR overhead
            poc_clear_l = not (poc_v > c and (poc_v - c) < 0.5 * a14)
            poc_clear_s = not (poc_v < c and (c - poc_v) < 0.5 * a14)
            trend_l = (st_dir > 0 or pmax_dir > 0) and (c > hma_v or ssl_dir > 0)
            trend_s = (st_dir < 0 or pmax_dir < 0) and (c < hma_v or ssl_dir < 0)
            momo_l = (sqz_fired or lube_v < 0.25) and sqz_momo > 0 and bool(b["sqz_momo_up"][t, j])
            momo_s = (sqz_fired or lube_v < 0.25) and sqz_momo < 0 and (not bool(b["sqz_momo_up"][t, j]))
            flow_l = rv_v >= 1.15 and cmf_v > 0 and cvd_v >= -0.05 and e_bull > 0 and c > vwap_v
            flow_s = rv_v >= 1.15 and cmf_v < 0 and cvd_v <= 0.05 and e_bear < 0 and c < vwap_v
            if momo_l and trend_l and flow_l and poc_clear_l and (adx_v >= 18.0 or sqz_fired):
                long_pbs.append("squeeze_reclaim_trend")
                long_reasons.append("SQZ_fire+ST/PMax+CMF/VWAP")
                if bool(b["ichi_above"][t, j]): l_bonus += 0.08
                if hurst_v > 0.52: l_bonus += 0.08
            if momo_s and trend_s and flow_s and poc_clear_s and (adx_v >= 18.0 or sqz_fired):
                short_pbs.append("squeeze_reclaim_trend")
                short_reasons.append("SQZ_fire+ST/PMax+CMF/VWAP")
                if bool(b["ichi_below"][t, j]): s_bonus += 0.08
                if hurst_v > 0.52: s_bonus += 0.08

        # Playbook C: LuxAlgo SMC (BOS/CHoCH + OB/FVG) + Aftershock Reload + Kalman Ratchet + WaveTrend/StochRSI
        if "smc_aftershock_pullback" in pb_set:
            zone_l = bool(b["in_bull_ob"][t, j]) or bool(b["in_bull_fvg"][t, j]) or (km_dir > 0 and l <= km_line * 1.003 and c > km_line)
            zone_s = bool(b["in_bear_ob"][t, j]) or bool(b["in_bear_fvg"][t, j]) or (km_dir < 0 and h >= km_line * 0.997 and c < km_line)
            osc_l = (wt1 > wt2 and wt1 < 15.0) or (srsi_k > srsi_d and srsi_k < 45.0) or (wr_v > -80.0 and _finite(b["williams_r"][max(0, t - 1), j], -50.0) <= -80.0)
            osc_s = (wt1 < wt2 and wt1 > -15.0) or (srsi_k < srsi_d and srsi_k > 55.0) or (wr_v < -20.0 and _finite(b["williams_r"][max(0, t - 1), j], -50.0) >= -20.0)
            trig_l = bool(b["reload_long"][t, j]) or (smc_tr > 0 and zone_l and osc_l and c > o)
            trig_s = bool(b["reload_short"][t, j]) or (smc_tr < 0 and zone_s and osc_s and c < o)
            if trig_l and drift_ok and htf_ema_b >= 0:
                long_pbs.append("smc_aftershock_pullback")
                long_reasons.append("SMC_reload/OB_FVG+Kalman+WT")
                if bool(b["bos_up"][t, j]) or bool(b["choch_up"][t, j]): l_bonus += 0.10
            if trig_s and drift_ok and htf_ema_b <= 0:
                short_pbs.append("smc_aftershock_pullback")
                short_reasons.append("SMC_reload/OB_FVG+Kalman+WT")
                if bool(b["bos_dn"][t, j]) or bool(b["choch_dn"][t, j]): s_bonus += 0.10

        # Playbook D: MSP Sweep & Rasta 4H Fakeout + TDI 32/68 Sharkfin + WaveTrend OS/OB + BTC Lead-Lag
        if "sweep_fakeout_mr" in pb_set:
            mr_l_setup = sw_l or bool(b["double_bot"][t, j]) or (vwap_z <= -1.8 and c > o)
            mr_s_setup = sw_h or bool(b["double_top"][t, j]) or (vwap_z >= 1.8 and c < o)
            mr_l_osc = bool(b["tdi_shark_up"][t, j]) or bool(b["tdi_hook_up"][t, j]) or bool(b["wt_os_up"][t, j]) or (mfi_v < 28.0 and c > o)
            mr_s_osc = bool(b["tdi_shark_dn"][t, j]) or bool(b["tdi_hook_dn"][t, j]) or bool(b["wt_ob_dn"][t, j]) or (mfi_v > 72.0 and c < o)
            if mr_l_setup and mr_l_osc and drift_ok and hurst_v < 0.56:
                long_pbs.append("sweep_fakeout_mr")
                long_reasons.append("Sweep/Fakeout+TDI_shark/WT_OS")
                if btc_lead_v > 0.5: l_bonus += 0.12; long_reasons.append("btc_lead_up")
                if cvd_v < -0.10: l_bonus += 0.08
            if mr_s_setup and mr_s_osc and drift_ok and hurst_v < 0.56:
                short_pbs.append("sweep_fakeout_mr")
                short_reasons.append("Sweep/Fakeout+TDI_shark/WT_OB")
                if btc_lead_v < -0.5: s_bonus += 0.12; short_reasons.append("btc_lead_dn")
                if cvd_v > 0.10: s_bonus += 0.08

        # ---- Winner-only Add-On Candle (AOC) flags (pause + resume break in same direction, never martingale!)
        prev_h = _finite(b["h_np"][max(0, t - 1), j], h)
        prev_l = _finite(b["l_np"][max(0, t - 1), j], l)
        aoc_long = (ha_col > 0) and (c > prev_h) and (c > ema5) and (tdi_g > tdi_r) and drift_ok
        aoc_short = (ha_col < 0) and (c < prev_l) and (c < ema5) and (tdi_g < tdi_r) and drift_ok

        # ---- Layer 3: Independent Deterministic Exit Signals
        long_exits: list[str] = []
        short_exits: list[str] = []
        if bool(b["tdi_cross_dn"][t, j]) or bool(b["tdi_hook_dn"][t, j]):
            long_exits.append("tdi_crossback_dn")
        if bool(b["tdi_cross_up"][t, j]) or bool(b["tdi_hook_up"][t, j]):
            short_exits.append("tdi_crossback_up")
        if ha_col < 0:
            long_exits.append("apb_flip_red")
        if ha_col > 0:
            short_exits.append("apb_flip_green")
        if bool(b["choch_dn"][t, j]) or bool(b["bos_dn"][t, j]):
            long_exits.append("opposing_smc_dn")
        if bool(b["choch_up"][t, j]) or bool(b["bos_up"][t, j]):
            short_exits.append("opposing_smc_up")
        if bool(b["st_flip_dn"][t, j]):
            long_exits.append("supertrend_flip_dn")
        if bool(b["st_flip_up"][t, j]):
            short_exits.append("supertrend_flip_up")

        # Resolve decision (conflicting active playbooks -> NO_GO!)
        if blocked:
            decision, side, pb_id, score, reasons = "NO_GO", 0, None, 0.0, []
        elif long_pbs and short_pbs:
            blocked.append(f"conflicting_playbooks(L:{','.join(long_pbs)} vs S:{','.join(short_pbs)})")
            decision, side, pb_id, score, reasons = "NO_GO", 0, None, 0.0, []
        elif long_pbs:
            decision, side = "GO_LONG", 1
            pb_id = "+".join(long_pbs)
            score = min(1.0, 0.55 + 0.18 * (len(long_pbs) - 1) + l_bonus)
            reasons = long_reasons
        elif short_pbs:
            decision, side = "GO_SHORT", -1
            pb_id = "+".join(short_pbs)
            score = min(1.0, 0.55 + 0.18 * (len(short_pbs) - 1) + s_bonus)
            reasons = short_reasons
        else:
            blocked.append("no_playbook_triggered")
            decision, side, pb_id, score, reasons = "NO_GO", 0, None, 0.0, []

        # Deterministic ATR-7 trade levels (Britpip7 #6434367)
        sw_lo_v = _finite(b["smc_sl"][t, j], c - 1.5 * a7)
        sw_hi_v = _finite(b["smc_sh"][t, j], c + 1.5 * a7)
        if side >= 0:
            raw_dist = max(1.5 * a7, c - sw_lo_v if sw_lo_v < c else 1.5 * a7)
            sl_dist = min(2.0 * a7, raw_dist)
            stop_px, tp1_px, tp2_px = c - sl_dist, c + 1.0 * a7, c + 2.0 * a7
        else:
            raw_dist = max(1.5 * a7, sw_hi_v - c if sw_hi_v > c else 1.5 * a7)
            sl_dist = min(2.0 * a7, raw_dist)
            stop_px, tp1_px, tp2_px = c + sl_dist, c - 1.0 * a7, c - 2.0 * a7

        # Tightest dynamic runner trail (tighten-only in position manager)
        t_long_cands = [x for x in (b["ch_long"][t, j], b["ut_trail"][t, j] if b["ut_dir"][t, j] > 0 else float("nan"), b["grv_trail"][t, j]) if math.isfinite(x) and x < c]
        t_short_cands = [x for x in (b["ch_short"][t, j], b["ut_trail"][t, j] if b["ut_dir"][t, j] < 0 else float("nan"), b["grv_trail"][t, j]) if math.isfinite(x) and x > c]
        trail_long = max(t_long_cands) if t_long_cands else stop_px
        trail_short = min(t_short_cands) if t_short_cands else stop_px

        out[asset] = {
            "decision": decision,
            "side": side,
            "playbook": pb_id,
            "score": round(float(score), 3),
            "entry_reasons": reasons,
            "blocked_by": blocked,
            "long_exit_reasons": long_exits,
            "short_exit_reasons": short_exits,
            "aoc_long": aoc_long,
            "aoc_short": aoc_short,
            "stop_px": float(stop_px),
            "tp1_px": float(tp1_px),
            "tp2_px": float(tp2_px),
            "atr7": float(a7),
            "trail_long": float(trail_long),
            "trail_short": float(trail_short),
            "checklist": {
                "ha_col": ha_col, "ha_run": ha_run, "atr1_atr7": round(ar, 2),
                "tdi_g": round(tdi_g, 1), "tdi_r": round(tdi_r, 1), "tdi_r_sl": round(tdi_r_sl, 2),
                "stoch8_k": round(st8_k, 1), "adx": round(adx_v, 1), "hurst": round(hurst_v, 2),
                "sqz_on": sqz_on, "sqz_fired": sqz_fired, "st_dir": st_dir, "pmax_dir": pmax_dir,
                "smc_trend": smc_tr, "sweep_l": sw_l, "sweep_h": sw_h,
                "cmf": round(cmf_v, 2), "mfi": round(mfi_v, 1), "vwap_z": round(vwap_z, 2),
                "lube": round(lube_v, 2), "rel_vol": round(rv_v, 2), "htf_rsi_b": round(htf_rsi_b, 2),
                "drift_ok": drift_ok, "strength": round(strength_v, 1),
            },
        }
    return out


# ---------------------------------------------------------------- Discrete-Event Intra-Bar Replay Engine
def replay_rules_slice(
    b: dict,
    start_i: int,
    end_i: int,
    *,
    playbooks: tuple[str, ...] = ALL_PLAYBOOKS,
    use_aoc: bool = False,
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
    """Conservative discrete-event trade replay with intra-bar SL-first tie-break, TP1->BE, TP2->TP1, AOC & funding."""
    idx = b["idx"][start_i:end_i]
    cols = b["cols"]
    n_t = end_i - start_i
    n_a = len(cols)
    if n_t < 5 or n_a == 0:
        return ReplayResult([capital_usd], [], 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), {"pb_counts": {}, "exit_counts": {}}

    mh = int(b["meta"]["max_hold_bars"] if max_hold_bars is None else max_hold_bars)
    bars_per_day = float(b["meta"]["bars_per_day"])
    ref_idx = cols.index("BTC") if "BTC" in cols else 0
    lat = max(1, int(latency_bars))

    cash = float(capital_usd)
    total_fees = 0.0
    total_fund = 0.0
    total_imp = 0.0
    total_gross = 0.0
    liquidation_deficit_usd = 0.0
    liquidated = False
    n_trades = 0
    pb_counts: dict[str, int] = {}
    exit_counts: dict[str, int] = {}
    pb_pnl: dict[str, float] = {}

    # Open position state per asset index j
    pos: dict[int, dict] = {}
    pending_entries: list[tuple[int, int, int, dict]] = []  # (fill_bar_gi, signal_bar_gi, j, dec)
    pending_aocs: list[tuple[int, int]] = []                # (fill_bar_gi, j) scheduled at gi+1 open taker
    eq_curve: list[float] = []
    ts_list = [t.timestamp() for t in idx]

    def _cost_rate(notional: float, vol_bar: float, sig_bar: float, *, passive: bool) -> tuple[float, float]:
        if passive:
            fee = notional * maker_fee * friction_mult
            imp = notional * (adv_sel_bps * 1e-4) * friction_mult
            return fee, imp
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
        # Refresh Ledoit-Wolf + tail covariance roughly once/day
        if li % max(1, int(bars_per_day)) == 0 and gi >= 30:
            r_win = b["rets_np"][max(0, gi - 180):gi]
            cur_cov = blended_covariance(r_win)
            cur_betas = compute_rolling_betas(r_win, ref_idx)

        # 1. Execute scheduled entries at bar gi open (strictly latency_bars after signal close!)
        still_pending: list[tuple[int, int, int, dict]] = []
        for fill_gi, sig_gi, j, dec in pending_entries:
            if fill_gi > gi:
                still_pending.append((fill_gi, sig_gi, j, dec))
                continue
            if fill_gi < gi or j in pos or not b["valid_np"][gi, j]:
                continue
            o_px = float(b["o_np"][gi, j])
            c_arr = float(b["c_np"][gi - 1, j]) if gi >= 1 else o_px
            c_sig = float(b["c_np"][sig_gi, j])
            if o_px <= 0 or c_arr <= 0 or c_sig <= 0:
                continue
            # Maker-first Alo check: quote limit at arrival quote c_np[gi-1, j] (fixes latency_bars=2 stale limit!)
            side = int(dec["side"])
            if use_maker:
                filled_maker = (float(b["l_np"][gi, j]) <= c_arr) if side > 0 else (float(b["h_np"][gi, j]) >= c_arr)
                if not filled_maker:
                    continue
                fill_px = c_arr
            else:
                fill_px = o_px

            # Equity & Half-Kelly / volatility-budgeted sizing
            unrl_now = sum(p["side"] * p["qty"] * (float(b["o_np"][gi, jj]) - p["entry_px"]) for jj, p in pos.items() if math.isfinite(b["o_np"][gi, jj]))
            eq = max(cash + unrl_now, 1.0)
            gross_now = sum(p["qty"] * float(b["o_np"][gi, jj]) for jj, p in pos.items() if math.isfinite(b["o_np"][gi, jj])) / eq
            beta_now = sum(p["side"] * p["qty"] * float(b["o_np"][gi, jj]) * float(cur_betas[jj]) for jj, p in pos.items() if math.isfinite(b["o_np"][gi, jj])) / eq
            room = max(0.0, max_gross_lev - gross_now)
            if room < 0.03:
                continue
            # Risk-budgeted weight scaled by 0.50x half-Kelly conviction & asset volatility (respecting caps)
            atr_frac = max(0.004, float(dec["atr7"]) / fill_px)
            risk_w = min(max_asset_w, (kelly_frac * 0.04 / atr_frac) * float(dec["score"]), room)
            # Soft beta cap veto
            cand_beta = side * risk_w * float(cur_betas[j])
            if abs(beta_now + cand_beta) > max_abs_beta and abs(beta_now + cand_beta) > abs(beta_now):
                continue
            # Exact quadratic CVaR99 cap check against existing portfolio weights
            w_exist = np.zeros(n_a, dtype=np.float64)
            for jj, p in pos.items():
                w_exist[jj] = p["side"] * p["qty"] * float(b["o_np"][gi, jj]) / eq
            risk_w = solve_cvar99_weight(
                w_exist, j, side, risk_w, cur_cov,
                bars_per_day=bars_per_day, cvar_99_limit=cvar_99_limit,
            )
            notional = risk_w * eq
            if notional < 10.0:
                continue
            qty = notional / fill_px
            fee, imp = _cost_rate(notional, float(b["v_np"][gi, j]), atr_frac, passive=use_maker)
            cash -= fee + imp
            total_fees += fee
            total_imp += imp
            n_trades += 1
            pb_name = str(dec["playbook"] or "unknown").split("+")[0]
            pb_counts[pb_name] = pb_counts.get(pb_name, 0) + 1
            a7 = float(dec["atr7"])
            sl_dist = min(2.0 * a7, max(1.5 * a7, abs(c_sig - float(dec["stop_px"]))))
            stop_px_anch = (fill_px - sl_dist) if side > 0 else (fill_px + sl_dist)
            tp1_px_anch = (fill_px + 1.0 * a7) if side > 0 else (fill_px - 1.0 * a7)
            tp2_px_anch = (fill_px + 2.0 * a7) if side > 0 else (fill_px - 2.0 * a7)
            pos[j] = {
                "side": side, "qty": qty, "orig_qty": qty, "entry_px": fill_px,
                "stop_px": stop_px_anch, "tp1_px": tp1_px_anch, "tp2_px": tp2_px_anch,
                "tp1_hit": False, "tp2_hit": False, "aoc_added": False,
                "entry_gi": gi, "playbook": pb_name, "atr7": a7,
                "net_acc": -(fee + imp),
            }
        pending_entries = still_pending

        # 1b. Execute scheduled winner-only AOC add-ons at gi+1 open as taker with full portfolio risk caps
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
            cand_beta = s * add_w * float(cur_betas[j])
            if abs(beta_now + cand_beta) > max_abs_beta and abs(beta_now + cand_beta) > abs(beta_now):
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
            sig_b = max(0.004, p["atr7"] / o_px)
            fee, imp = _cost_rate(add_not, float(b["v_np"][gi, j]), sig_b, passive=False)
            old_q = p["qty"]
            p["entry_px"] = (p["entry_px"] * old_q + o_px * add_q) / (old_q + add_q)
            p["qty"] = old_q + add_q
            p["aoc_added"] = True
            p["net_acc"] -= fee + imp
            cash -= fee + imp
            total_fees += fee
            total_imp += imp
            n_trades += 1
            pb_counts["aoc_addon"] = pb_counts.get("aoc_addon", 0) + 1
        pending_aocs = still_aocs

        # 2. Charge hourly funding across crossed hours on open positions
        if li > 0:
            hrs = max(0.0, min(24.0, float(int(ts_list[li] // 3600) - int(ts_list[li - 1] // 3600))))
            if hrs > 0:
                for j, p in pos.items():
                    px_f = float(b["o_np"][gi, j])
                    if not (math.isfinite(px_f) and px_f > 0):
                        continue
                    f_cash = -p["side"] * p["qty"] * px_f * float(b["f_np"][gi, j]) * hrs
                    cash += f_cash
                    total_fund += f_cash
                    p["net_acc"] += f_cash

        # 3. Intra-bar exits & stepped TP1/TP2 (CONSERVATIVE: SL checked strictly BEFORE TP!)
        decs_now = evaluate_bar_decisions(b, gi, playbooks=playbooks) if gi < end_i else {}
        for j in list(pos):
            p = pos[j]
            hi = float(b["h_np"][gi, j])
            lo = float(b["l_np"][gi, j])
            cl = float(b["c_np"][gi, j])
            vol_b = float(b["v_np"][gi, j])
            if not (math.isfinite(cl) and cl > 0):
                continue
            s = p["side"]
            sig_b = max(0.004, p["atr7"] / cl)

            def _exit_qty(q_ex: float, ex_px: float, reason_tag: str, *, passive: bool) -> None:
                nonlocal cash, total_fees, total_imp, total_gross, n_trades
                gross = s * q_ex * (ex_px - p["entry_px"])
                fee, imp = _cost_rate(q_ex * ex_px, vol_b, sig_b, passive=passive)
                cash += gross - fee - imp
                total_gross += gross
                total_fees += fee
                total_imp += imp
                n_trades += 1
                p["qty"] -= q_ex
                p["net_acc"] += gross - fee - imp
                exit_counts[reason_tag] = exit_counts.get(reason_tag, 0) + 1
                if p["qty"] <= 1e-12:
                    pb_pnl[p["playbook"]] = pb_pnl.get(p["playbook"], 0.0) + p["net_acc"]

            # 3a. Hard SL / trailing stop (IOC taker — always checked BEFORE TP!)
            sl_hit = (lo <= p["stop_px"]) if s > 0 else (hi >= p["stop_px"])
            if sl_hit:
                tag = "be_stop" if p["tp1_hit"] and not p["tp2_hit"] else ("tp1_trail_stop" if p["tp2_hit"] else "initial_sl")
                _exit_qty(p["qty"], p["stop_px"], tag, passive=False)
                del pos[j]
                continue

            # 3b. Stepped TP1 (close 50%, move SL -> breakeven + fee buffer).
            # Under use_maker=True, defer TP1/TP2 triggers strictly to gi > entry_gi (no same-bar high-before-low look-ahead).
            # Model TP1/TP2 consistently as conservative taker IOC (matching live engine._partial_exit_rules).
            allow_tp = (not use_maker) or (gi > p["entry_gi"])
            if allow_tp and not p["tp1_hit"]:
                tp1_hit = (hi >= p["tp1_px"]) if s > 0 else (lo <= p["tp1_px"])
                if tp1_hit:
                    _exit_qty(p["qty"] * 0.5, p["tp1_px"], "tp1", passive=False)
                    p["tp1_hit"] = True
                    be_px = p["entry_px"] * (1.0 + BE_FEE_BUFFER) if s > 0 else p["entry_px"] * (1.0 - BE_FEE_BUFFER)
                    p["stop_px"] = max(p["stop_px"], be_px) if s > 0 else min(p["stop_px"], be_px)

            # 3c. Stepped TP2 (close 50% of remaining = 25% orig, move SL -> TP1)
            if allow_tp and p["tp1_hit"] and not p["tp2_hit"] and p["qty"] > 1e-12:
                tp2_hit = (hi >= p["tp2_px"]) if s > 0 else (lo <= p["tp2_px"])
                if tp2_hit:
                    _exit_qty(p["qty"] * 0.5, p["tp2_px"], "tp2", passive=False)
                    p["tp2_hit"] = True
                    p["stop_px"] = max(p["stop_px"], p["tp1_px"]) if s > 0 else min(p["stop_px"], p["tp1_px"])

            # 3d. Close-of-bar runner trail tightening + deterministic invalidations + max-hold
            dec_j = decs_now.get(cols[j], {})
            if s > 0:
                tr_cand = float(dec_j.get("trail_long") or p["stop_px"])
                if math.isfinite(tr_cand) and tr_cand < cl:
                    p["stop_px"] = max(p["stop_px"], tr_cand)
                ex_reasons = dec_j.get("long_exit_reasons") or []
            else:
                tr_cand = float(dec_j.get("trail_short") or p["stop_px"])
                if math.isfinite(tr_cand) and tr_cand > cl:
                    p["stop_px"] = min(p["stop_px"], tr_cand)
                ex_reasons = dec_j.get("short_exit_reasons") or []

            if ex_reasons:
                _exit_qty(p["qty"], cl, ex_reasons[0], passive=False)
                del pos[j]
                continue
            if (gi - p["entry_gi"]) >= mh:
                _exit_qty(p["qty"], cl, "max_hold", passive=False)
                del pos[j]
                continue

            # 3e. Schedule winner-only Add-On Candle (AOC) for gi+1 open taker execution (strictly post-TP1+BE & unrealized > 0!)
            if use_aoc and (gi + 1 < end_i) and p["tp1_hit"] and (not p["aoc_added"]) and (s * (cl - p["entry_px"]) > 0):
                aoc_ok = bool(dec_j.get("aoc_long")) if s > 0 else bool(dec_j.get("aoc_short"))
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
                sig_l = max(0.004, float(p["atr7"]) / max(cl_l, 1e-12))
                gross_l = p["side"] * p["qty"] * (cl_l - p["entry_px"])
                fee_l, imp_l = _cost_rate(p["qty"] * cl_l, vol_l, sig_l, passive=False)
                cash += gross_l - fee_l - imp_l
                total_gross += gross_l
                total_fees += fee_l
                total_imp += imp_l
                n_trades += 1
                p["net_acc"] += gross_l - fee_l - imp_l
                pb_pnl[p["playbook"]] = pb_pnl.get(p["playbook"], 0.0) + p["net_acc"]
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

        # 5. Schedule new entries at gi + lat from bar gi GO decisions
        if gi + lat < end_i:
            for j, asset in enumerate(cols):
                if j in pos:
                    continue
                dec_j = decs_now.get(asset)
                if dec_j and dec_j["side"] != 0:
                    pending_entries.append((gi + lat, gi, j, dec_j))

        # 6. Mark-to-market equity
        eq_curve.append(eq_now_bar)

    # Compute daily returns (UTC day close-to-close; post-liquidation equity <= 0 emits 0.0 returns, never sign-inverted)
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

    # Conservation sanity (unrealized + exchange-absorbed liquidation deficit included)
    unrl_end = sum(p["side"] * p["qty"] * (float(b["c_np"][end_i - 1, j]) - p["entry_px"]) for j, p in pos.items() if math.isfinite(b["c_np"][end_i - 1, j]))
    cons_err = abs((capital_usd + total_gross + total_fund - total_fees - total_imp + liquidation_deficit_usd + unrl_end) - eq_curve[-1])

    res = ReplayResult(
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
        "pb_counts": pb_counts,
        "exit_counts": exit_counts,
        "pb_pnl": {k: round(v, 2) for k, v in pb_pnl.items()},
        "gross_pnl_usd": round(total_gross, 2),
        "conservation_err_usd": float(cons_err),
        "liquidated": liquidated,
        "liquidation_deficit_usd": round(liquidation_deficit_usd, 4),
    }
    return res, diag


@dataclass
class HLV2RulesModel:
    assets: list[str]
    timeframe: str = "4h"
    playbooks: tuple[str, ...] = ALL_PLAYBOOKS
    use_aoc: bool = False
    use_maker: bool = True
    kelly_frac: float = 0.50
    max_asset_w: float = 0.25
    max_gross_lev: float = 1.50
    max_abs_beta: float = 0.35
    cvar_99_limit: float = 0.05
    max_hold_bars: int = 30
    family: str = RULES_FAMILY
    deployable: bool = False
    reason: str = ""
    metrics: dict = field(default_factory=dict)
    last_snapshot: dict = field(default_factory=dict)
    last_checklists: dict = field(default_factory=dict)

    def predict_live_decisions(self, panel: pd.DataFrame, *, as_of=None) -> tuple[dict[str, dict], dict]:
        """Run the exact canonical Go/No-Go pipeline on the latest completed bar of ``panel``."""
        mats = resample_panel_ohlcv(panel, self.timeframe, as_of=as_of, drop_incomplete=(as_of is not None))
        b = compute_rules_bundle(mats, timeframe=self.timeframe)
        t_last = len(b["idx"]) - 1
        if t_last < 40:
            raise RuntimeError(f"insufficient {self.timeframe} bars ({t_last + 1}) for deterministic rules engine")
        decs = evaluate_bar_decisions(b, t_last, playbooks=self.playbooks)
        epoch = pd.Timestamp("1970-01-01T00:00:00Z")
        bar_key = int((b["idx"][t_last] - epoch) // pd.Timedelta(seconds=int(b["meta"]["bar_s"])))
        n_go = sum(1 for d in decs.values() if d["side"] != 0)
        self.last_checklists = decs
        self.last_snapshot = {
            "timeframe": self.timeframe,
            "playbooks": list(self.playbooks),
            "use_aoc": self.use_aoc,
            "use_maker": self.use_maker,
            "kelly_frac": round(self.kelly_frac, 3),
            "n_go": n_go,
            "n_assets": len(decs),
            "bar_ts": b["idx"][t_last].isoformat(),
            "bar_key": bar_key,
        }
        return decs, {"bar_key": bar_key, "bar_ts": b["idx"][t_last].isoformat(), "n_go": n_go}


def _evaluate_tf_candidates(
    b: dict,
    *,
    tf: str,
    holdout_days: int,
    use_aoc: bool,
    use_maker: bool,
    kf: float,
    maf: float,
    mgl: float,
    mab: float,
    cvl: float,
) -> dict:
    n_t = len(b["idx"])
    cutoff_ts = b["idx"][-1] - pd.Timedelta(days=int(holdout_days))
    n_dev = int((b["idx"] < cutoff_ts).sum())
    start_eval = min(n_dev - 40, max(60, int(n_dev * 0.15)))
    if start_eval < 30 or n_dev - start_eval < 30 or n_t - n_dev < 10:
        raise RuntimeError(f"insufficient {tf} panel ({n_t} bars, n_dev={n_dev}, start_eval={start_eval})")

    cand_specs = [
        ("ALL_4_PLAYBOOKS", ALL_PLAYBOOKS),
        ("A_tms_apb_tdi", ("tms_apb_tdi",)),
        ("B_squeeze_reclaim", ("squeeze_reclaim_trend",)),
        ("C_smc_aftershock", ("smc_aftershock_pullback",)),
        ("D_sweep_fakeout_mr", ("sweep_fakeout_mr",)),
    ]
    dev_reps: list[ReplayResult] = []
    dev_diags: list[dict] = []
    for _nm, pbs in cand_specs:
        r_d, d_d = replay_rules_slice(
            b, start_eval, n_dev, playbooks=pbs, use_aoc=use_aoc, use_maker=use_maker,
            capital_usd=config.HL_CAPITAL_USD, kelly_frac=kf, max_asset_w=maf,
            max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl,
        )
        dev_reps.append(r_d)
        dev_diags.append(d_d)

    min_d = min((len(r.daily_returns) for r in dev_reps), default=0)
    R_mat = np.column_stack([np.asarray(r.daily_returns[-min_d:], dtype=np.float64) for r in dev_reps]) if min_d >= 5 else np.zeros((0, len(cand_specs)))
    neff = effective_trial_count(R_mat) if R_mat.size else float(len(cand_specs))
    spa_p = hansen_spa(R_mat, total_evaluated_candidates=len(cand_specs)) if R_mat.size else 1.0
    rw_surv = romano_wolf_stepdown(R_mat) if R_mat.size else []
    best_idx = int(np.argmax([r.sharpe if r.n_trades >= 10 else -99.0 for r in dev_reps]))

    best_nm, best_pbs = cand_specs[best_idx]
    r_dev = dev_reps[best_idx]
    d_dev = dev_diags[best_idx]

    # Secondary runs: pure 2x-friction (1-bar), 2x-friction + 2-bar latency stress, taker-only, and blind holdout
    r_dev_2x, _ = replay_rules_slice(
        b, start_eval, n_dev, playbooks=best_pbs, use_aoc=use_aoc, use_maker=use_maker,
        capital_usd=config.HL_CAPITAL_USD, kelly_frac=kf, max_asset_w=maf,
        max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl, friction_mult=2.0, latency_bars=1,
    )
    r_dev_2x2, _ = replay_rules_slice(
        b, start_eval, n_dev, playbooks=best_pbs, use_aoc=use_aoc, use_maker=use_maker,
        capital_usd=config.HL_CAPITAL_USD, kelly_frac=kf, max_asset_w=maf,
        max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl, friction_mult=2.0, latency_bars=2,
    )
    r_dev_tk, _ = replay_rules_slice(
        b, start_eval, n_dev, playbooks=best_pbs, use_aoc=use_aoc, use_maker=False,
        capital_usd=config.HL_CAPITAL_USD, kelly_frac=kf, max_asset_w=maf,
        max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl,
    )
    r_hld, d_hld = replay_rules_slice(
        b, n_dev, n_t, playbooks=best_pbs, use_aoc=use_aoc, use_maker=use_maker,
        capital_usd=config.HL_CAPITAL_USD, kelly_frac=kf, max_asset_w=maf,
        max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl,
    )
    r_hld_2x, _ = replay_rules_slice(
        b, n_dev, n_t, playbooks=best_pbs, use_aoc=use_aoc, use_maker=use_maker,
        capital_usd=config.HL_CAPITAL_USD, kelly_frac=kf, max_asset_w=maf,
        max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl, friction_mult=2.0, latency_bars=1,
    )
    r_hld_2x2, _ = replay_rules_slice(
        b, n_dev, n_t, playbooks=best_pbs, use_aoc=use_aoc, use_maker=use_maker,
        capital_usd=config.HL_CAPITAL_USD, kelly_frac=kf, max_asset_w=maf,
        max_gross_lev=mgl, max_abs_beta=mab, cvar_99_limit=cvl, friction_mult=2.0, latency_bars=2,
    )

    # PBO over 6-group contiguous splits of daily returns
    pbo_val = float(cpcv_pbo_from_returns(R_mat, n_groups=6, n_test_groups=2, embargo_days=2.0)["pbo"])

    sr = psr_dsr(np.asarray(r_dev.daily_returns, dtype=np.float64), n_eff=neff)
    nw_t, nw_p = newey_west_tstat(np.asarray(r_dev.daily_returns, dtype=np.float64))
    boot_mu, boot_lo, boot_hi = stationary_bootstrap_ci(np.asarray(r_dev.daily_returns, dtype=np.float64))

    fails = []
    if r_dev.n_days < 30: fails.append(f"n_days {r_dev.n_days} < 30")
    if r_dev.n_trades < 30: fails.append(f"n_trades {r_dev.n_trades} < 30")
    if r_dev.net_pnl_usd <= 0: fails.append(f"dev OOS PnL ${r_dev.net_pnl_usd:.2f} <= 0")
    if r_dev_2x.net_pnl_usd <= 0: fails.append(f"dev 2x-friction PnL ${r_dev_2x.net_pnl_usd:.2f} <= 0")
    if r_dev.sharpe <= 0: fails.append(f"dev Sharpe {r_dev.sharpe:.2f} <= 0")
    if sr["psr"] < 0.90: fails.append(f"PSR {sr['psr']:.3f} < 0.90")
    if sr["dsr"] < 0.90: fails.append(f"DSR {sr['dsr']:.3f} < 0.90")
    if spa_p > 0.05: fails.append(f"SPA p={spa_p:.3f} > 0.05")
    if boot_lo <= 0: fails.append(f"bootstrap CI lower {boot_lo:.6f} <= 0")
    if best_idx not in rw_surv: fails.append("did not survive Romano-Wolf FWER 5%")
    if pbo_val >= 0.50: fails.append(f"PBO {pbo_val:.2f} >= 0.50")
    if r_hld.net_pnl_usd <= 0: fails.append(f"blind {holdout_days}d PnL ${r_hld.net_pnl_usd:.2f} <= 0")
    if r_hld_2x.net_pnl_usd <= 0: fails.append(f"blind {holdout_days}d 2x-friction PnL ${r_hld_2x.net_pnl_usd:.2f} <= 0")
    if d_dev["conservation_err_usd"] >= 1e-6: fails.append(f"conservation_err ${d_dev['conservation_err_usd']:.2e} >= 1e-6")

    deployable = len(fails) == 0
    reason = f"passed all {RULES_FAMILY} [{tf}:{best_nm}] dev + blind gates" if deployable else "; ".join(fails)

    table = []
    for (nm, _pbs), rj, dj in zip(cand_specs, dev_reps, dev_diags):
        table.append({
            "candidate": nm, "n_trades": rj.n_trades, "net_pnl_usd": rj.net_pnl_usd,
            "gross_pnl_usd": dj["gross_pnl_usd"], "fee_usd": rj.fee_usd, "impact_usd": rj.impact_usd,
            "funding_usd": rj.funding_usd, "sharpe": rj.sharpe, "max_dd_pct": rj.max_dd_pct,
        })

    return {
        "timeframe": tf,
        "best_candidate": best_nm,
        "best_playbooks": list(best_pbs),
        "deployable": deployable,
        "reason": reason,
        "dev_reps": dev_reps,
        "cand_specs": cand_specs,
        "best_idx": best_idx,
        "neff": neff, "pbo": pbo_val, "spa_p": spa_p, "rw_surv": rw_surv,
        "metrics": {
            "family": RULES_FAMILY,
            "timeframe": tf,
            "assets": list(b["cols"]),
            "playbooks": list(best_pbs),
            "best_candidate": best_nm,
            "use_aoc": use_aoc,
            "use_maker": use_maker,
            "kelly_frac": round(kf, 3),
            "holdout_days": holdout_days,
            "n_bars": n_t,
            "dev_n_days": r_dev.n_days,
            "dev_n_trades": r_dev.n_trades,
            "net_pnl_usd": r_dev.net_pnl_usd,
            "gross_pnl_usd": d_dev["gross_pnl_usd"],
            "taker_net_pnl_usd": r_dev_tk.net_pnl_usd,
            "double_fric_pnl_usd": r_dev_2x.net_pnl_usd,
            "double_fric_2bar_pnl_usd": r_dev_2x2.net_pnl_usd,
            "fee_usd": r_dev.fee_usd,
            "impact_usd": r_dev.impact_usd,
            "funding_usd": r_dev.funding_usd,
            "dev_mean_bps": r_dev.mean_bps,
            "sharpe": r_dev.sharpe,
            "sortino": r_dev.sortino,
            "max_dd_pct": r_dev.max_dd_pct,
            "neff": round(neff, 2),
            "n_trials": len(cand_specs),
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
            "pb_counts": d_dev["pb_counts"],
            "pb_pnl": d_dev["pb_pnl"],
            "exit_counts": d_dev["exit_counts"],
            "conservation_err_usd": d_dev["conservation_err_usd"],
            "ablation": table,
            "blind_holdout": {
                "n_days": r_hld.n_days, "n_trades": r_hld.n_trades,
                "net_pnl_usd": r_hld.net_pnl_usd, "double_fric_pnl_usd": r_hld_2x.net_pnl_usd,
                "double_fric_2bar_pnl_usd": r_hld_2x2.net_pnl_usd,
                "gross_pnl_usd": d_hld["gross_pnl_usd"], "fee_usd": r_hld.fee_usd,
                "impact_usd": r_hld.impact_usd, "funding_usd": r_hld.funding_usd,
                "sharpe": r_hld.sharpe, "max_dd_pct": r_hld.max_dd_pct, "mean_bps": r_hld.mean_bps,
                "pb_counts": d_hld["pb_counts"], "exit_counts": d_hld["exit_counts"],
            },
            "data_version": RULES_DATA_VERSION,
            "gate_fingerprint": RULES_GATE_FINGERPRINT,
            "deployable": deployable,
            "reason": reason,
        },
    }


def train_and_validate_rules(
    *,
    timeframes: tuple[str, ...] = ("15min", "4h", "1D"),
    days_15m: int = 180,
    holdout_days_15m: int = 30,
    holdout_days_htf: int = 180,
    use_aoc: bool = False,
    use_maker: bool = True,
    assets: list[str] | None = None,
    kelly_frac: float | None = None,
    max_asset_frac: float | None = None,
    max_gross_lev: float | None = None,
    max_abs_beta: float | None = None,
    cvar_99_limit: float | None = None,
    panel_4h: pd.DataFrame | None = None,
    panel_1m: pd.DataFrame | None = None,
    save_artifact: bool = True,
    persist_trials: bool = True,
) -> dict:
    """Validate deterministic Go/No-Go playbooks across ``15min``, ``4h``, and pure ``1D`` Britpip7 Day Charts."""
    kf = float(config.HL_KELLY_FRAC if kelly_frac is None else kelly_frac)
    maf = float(config.HL_MAX_ASSET_FRAC if max_asset_frac is None else max_asset_frac)
    mgl = float(config.HL_MAX_GROSS_LEV if max_gross_lev is None else max_gross_lev)
    mab = float(config.HL_MAX_ABS_BETA if max_abs_beta is None else max_abs_beta)
    cvl = float(config.HL_CVAR_99_LIMIT if cvar_99_limit is None else cvar_99_limit)

    raw_4h = load_max_history_panel(assets=assets) if (panel_4h is None and any(tf in ("4h", "1D") for tf in timeframes)) else panel_4h
    raw_1m = load_history_panel(days=days_15m, assets=assets, resample_rule="1min") if (panel_1m is None and "15min" in timeframes) else panel_1m

    tf_results: dict[str, dict] = {}
    for tf in timeframes:
        if tf == "15min":
            if raw_1m is None or raw_1m.empty:
                continue
            mats = resample_panel_ohlcv(raw_1m, "15min")
            hd = holdout_days_15m
        elif tf == "4h":
            if raw_4h is None or raw_4h.empty:
                continue
            mats = _pivot_ohlcv(raw_4h)
            hd = holdout_days_htf
        elif tf == "1D":
            if raw_4h is None or raw_4h.empty:
                continue
            mats = resample_panel_ohlcv(raw_4h, "1D")
            hd = holdout_days_htf
        else:
            continue
        b = compute_rules_bundle(mats, timeframe=tf)
        tf_results[tf] = _evaluate_tf_candidates(
            b, tf=tf, holdout_days=hd, use_aoc=use_aoc, use_maker=use_maker,
            kf=kf, maf=maf, mgl=mgl, mab=mab, cvl=cvl,
        )

    if not tf_results:
        raise RuntimeError("no timeframe panels available for hl-train-rules")

    # Select winning timeframe strictly by DEV Sharpe (never peeking at blind holdout!)
    best_tf = max(tf_results, key=lambda t: tf_results[t]["metrics"]["sharpe"] if tf_results[t]["metrics"]["dev_n_trades"] >= 30 else -99.0)
    win = tf_results[best_tf]
    win_metrics = dict(win["metrics"])
    win_deployable = bool(win["deployable"])
    win_reason = str(win["reason"])

    # When multiple timeframes were evaluated, re-run Hansen SPA / Romano-Wolf / Neff / DSR across the COMPLETE
    # multi-timeframe OOS candidate matrix (T_oos, M_all_candidates) so multi-timeframe selection never bypasses FWER.
    if len(tf_results) > 1:
        all_reps: list[ReplayResult] = []
        global_win_idx = -1
        for tf_k, res_t in tf_results.items():
            for j, rj in enumerate(res_t["dev_reps"]):
                if tf_k == best_tf and j == res_t["best_idx"]:
                    global_win_idx = len(all_reps)
                all_reps.append(rj)
        total_evaluated = len(all_reps)
        min_d_all = min((len(r.daily_returns) for r in all_reps), default=0)
        if min_d_all >= 5 and total_evaluated > 1:
            R_all = np.column_stack([np.asarray(r.daily_returns[-min_d_all:], dtype=np.float64) for r in all_reps])
            neff_all = effective_trial_count(R_all)
            spa_p_all = hansen_spa(R_all, total_evaluated_candidates=total_evaluated)
            rw_surv_all = romano_wolf_stepdown(R_all)
            pbo_all = float(cpcv_pbo_from_returns(
                R_all, n_groups=6, n_test_groups=2, embargo_days=2.0, default_pbo=float(win["pbo"]),
            )["pbo"])
        else:
            neff_all, spa_p_all, rw_surv_all, pbo_all = float(total_evaluated), 1.0, [], 0.5

        win_r = win["dev_reps"][win["best_idx"]]
        sr_all = psr_dsr(np.asarray(win_r.daily_returns, dtype=np.float64), n_eff=max(neff_all, float(win["neff"])))
        global_fails: list[str] = []
        if not win_deployable and win_reason:
            global_fails.append(win_reason)
        if sr_all["dsr"] < 0.90:
            global_fails.append(f"global DSR {sr_all['dsr']:.3f} < 0.90 (M={total_evaluated})")
        if spa_p_all > 0.05:
            global_fails.append(f"global SPA p={spa_p_all:.3f} > 0.05 (M={total_evaluated})")
        if global_win_idx not in rw_surv_all:
            global_fails.append(f"did not survive global Romano-Wolf FWER 5% (M={total_evaluated})")
        if pbo_all >= 0.50:
            global_fails.append(f"global PBO {pbo_all:.2f} >= 0.50 (M={total_evaluated})")
        win_deployable = len(global_fails) == 0
        if not win_deployable:
            win_reason = "; ".join(global_fails)
        win_metrics["neff"] = round(max(neff_all, float(win["neff"])), 2)
        win_metrics["n_trials"] = total_evaluated
        win_metrics["dsr"] = round(float(sr_all["dsr"]), 4)
        win_metrics["spa_p"] = round(float(spa_p_all), 4)
        win_metrics["pbo"] = round(float(pbo_all), 4)
        win_metrics["rw_survivors_global"] = rw_surv_all
        win_metrics["deployable"] = win_deployable
        win_metrics["reason"] = win_reason

    win_metrics["all_timeframes"] = {tf: dict(r["metrics"]) for tf, r in tf_results.items()}
    win = {**win, "deployable": win_deployable, "reason": win_reason, "metrics": win_metrics}

    if persist_trials:
        use_global = len(tf_results) > 1
        with transaction() as conn:
            for tf, res_t in tf_results.items():
                eff_neff = float(win_metrics["neff"]) if use_global else float(res_t["neff"])
                eff_pbo = float(win_metrics["pbo"]) if use_global else float(res_t["pbo"])
                eff_spa_p = float(win_metrics["spa_p"]) if use_global else float(res_t["spa_p"])
                for j, (nm, pbs) in enumerate(res_t["cand_specs"]):
                    rj = res_t["dev_reps"][j]
                    srj = psr_dsr(np.asarray(rj.daily_returns, dtype=np.float64), n_eff=eff_neff)
                    _, loj, _ = stationary_bootstrap_ci(np.asarray(rj.daily_returns, dtype=np.float64), n_boot=200)
                    is_global_win = (tf == best_tf and j == res_t["best_idx"])
                    trial_reason = (
                        win_reason if is_global_win
                        else (res_t["reason"] if j == res_t["best_idx"] else f"evaluated in {RULES_FAMILY} [{tf}] ablation")
                    )
                    record_trial(
                        conn, family=f"{RULES_FAMILY}_{tf}_{nm}",
                        params={"timeframe": tf, "playbooks": list(pbs), "use_aoc": use_aoc, "use_maker": use_maker, "kelly_frac": kf},
                        res=rj, psr=srj["psr"], dsr=srj["dsr"], pbo=eff_pbo, spa_p=eff_spa_p,
                        boot_ci_lo=loj, double_fric_bps=0.0, neff=eff_neff,
                        promoted=(is_global_win and win_deployable),
                        reason=trial_reason,
                        data_version=RULES_DATA_VERSION, gate_fingerprint=RULES_GATE_FINGERPRINT,
                    )

    model = HLV2RulesModel(
        assets=list(win["metrics"]["assets"]),
        timeframe=best_tf,
        playbooks=tuple(win["best_playbooks"]),
        use_aoc=use_aoc,
        use_maker=use_maker,
        kelly_frac=kf,
        max_asset_w=maf,
        max_gross_lev=mgl,
        max_abs_beta=mab,
        cvar_99_limit=cvl,
        max_hold_bars=int(TF_META[best_tf]["max_hold_bars"]),
        deployable=bool(win["deployable"]),
        reason=str(win["reason"]),
        metrics=win["metrics"],
    )

    model_id = None
    path = None
    if save_artifact:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        path = MODEL_DIR / f"{RULES_FAMILY}_{best_tf}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.skops"
        sha = save_hl_artifact(model, path)
        with transaction() as conn:
            row = conn.execute(
                """INSERT INTO hl_models (family, artifact_path, sha256, data_version, gate_fingerprint, deployable, reason, metrics)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                (RULES_FAMILY, str(path), sha, RULES_DATA_VERSION, RULES_GATE_FINGERPRINT, bool(win["deployable"]), str(win["reason"]), json.dumps(win["metrics"])),
            ).fetchone()
            model_id = int(row["id"])
    return {"model_id": model_id, "path": str(path) if path else None, "deployable": bool(win["deployable"]), "reason": str(win["reason"]), "metrics": win["metrics"]}


def load_latest_rules(*, require_deployable: bool = True) -> tuple[int, HLV2RulesModel] | None:
    from ..db.queries import q
    sql = ("SELECT id, artifact_path, sha256, deployable FROM hl_models WHERE family = %s AND data_version = %s AND gate_fingerprint = %s "
           + ("AND deployable = true " if require_deployable else "")
           + "ORDER BY id DESC LIMIT 10")
    for r in q(sql, (RULES_FAMILY, RULES_DATA_VERSION, RULES_GATE_FINGERPRINT)):
        p = Path(r["artifact_path"] or "")
        if p.is_file():
            try:
                m = load_verified_hl_artifact(r, HLV2RulesModel)
                if isinstance(m, HLV2RulesModel):
                    return int(r["id"]), m
            except Exception as e:
                log.warning("failed loading rules model %s: %s", p, e)
    return None
