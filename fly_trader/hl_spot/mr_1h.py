"""Hyperliquid Spot multi-timeframe strategies (``15m``, ``1h``, ``4h``, ``1d``): canonical signal math,
universe hygiene & causal point-in-time Top-K majors filtering, live-L2-calibrated cost model, causal
streaming bar state, execution simulator, inverse-ATR risk-parity portfolio engine, market-native
econometric gating, and SHA-256-verified snapshot loading.

Shared verbatim between offline walk-forward training (``hl_spot/mr_train.py``) and the live/paper
session so indicators, exclusions, fee-hurdle gates, execution costs, and stop-loss semantics never diverge.

Strategies (all long-only cash spot):
- ``rsi2_mr``: entry ``RSI_Wilder(2) < 10.0``, target ``SMA(5)``, exit ``close > SMA(5)``, ``max_hold = 16``.
- ``bollinger_mr``: entry ``close < SMA(20) - 2.0 * std20(ddof=0)``, target ``SMA(20)``,
  exit ``close >= SMA(20)``, ``max_hold = 24``.
- ``mom_informed_mr``: entry ``EMA(20) > EMA(50)`` AND trailing ``mom_lookback`` return ``> 0`` AND
  causal cross-sectional ``rs_rank >= 0.50`` across eligible Top-K majors AND ``ret_4(UBTC) > ubtc_crash_4b``
  AND (``RSI_Wilder(2) < 15.0`` OR ``close < SMA(20) - 1.5 * std20(ddof=0)``), target ``SMA(5)``,
  exit ``close > SMA(5)`` OR ``RSI_Wilder(2) > 70.0``, ``max_hold = 20``.
- ``xs_rel_mr``: entry ``(ret_4(pair) - ret_4(UBTC)) / (2.0 * max(std20(rel_r1), 0.005)) < -2.0`` AND
  ``RSI_Wilder(2) < 15.0`` AND ``ret_4(UBTC) > ubtc_crash_4b`` (excluding UBTC), target ``SMA(10)``,
  exit ``close >= SMA(10)``, ``max_hold = 24``.
- ``ts_momentum``: entry ``close > max(high[t-20:t])`` (strictly prior 20 bars) AND ``EMA(12) > EMA(36)``
  AND ``vol_usd >= 1.2 * SMA_vol(20)``, move hurdle ``atr_pct >= 1.5 * rt_est``, exit ``close < SMA(20)``,
  ``max_hold = 48``.
- ``xs_momentum_top``: on UTC-aligned rebalance bars, picks top-3 eligible Top-K majors ranked by
  ``ret_mom / max(vol_mom, 0.01)`` with ``ret_mom > 0`` AND ``UBTC`` close ``> UBTC SMA(50)`` (``SMA(20)``
  on ``1d``), move hurdle ``atr_pct >= 1.5 * rt_est``, exits on subsequent rebalance when dropped from top-3
  or ``UBTC`` trend breaks, ``max_hold = rebal_bars * 4``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import secrets
import tempfile
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .. import config
from ..train import model_io

log = logging.getLogger(__name__)

MR_VERSION = "hl-spot-mr-2"
SNAPSHOT_KIND = "hl_spot_mr_1h"
ENABLED_KEY = "hl_spot_mr_enabled"
STATUS_KEY = "hl_spot_mr_status"
MR_DIR = config.BRAIN_DIR / "hl_spot_mr"

MIN_HIST_BARS = 50
MIN_1H_MINUTE_COVERAGE = 50
SL_CANDIDATES: tuple[float, ...] = (0.0, 0.08, 0.15)
SL_DIAGNOSTIC: tuple[float, ...] = (0.05,)

TAKER_FEE = 0.00070  # 7.0 bps/side
MAKER_FEE = 0.00040  # 4.0 bps/side
CLIP_LO, CLIP_HI = -0.30, 0.30

UBTC_PAIR = "UBTC/USDC"
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
FOUR_H_MS = 14_400_000
FIFTEEN_M_MS = 900_000

STABLE_BASES = frozenset({
    "USDC", "USDT", "USDT0", "USDH", "USDE", "FEUSD", "DAI", "USDS", "USDP",
    "PYUSD", "TUSD", "FDUSD", "FRAX", "LUSD", "GHO", "CRVUSD", "RLUSD",
    "EURC", "EURT", "KEI", "WBRL", "BRLA", "XAUT0", "PAXG", "SUSDE", "SUSDS",
    "USDY", "USDM", "USD0", "USDR",
})

NON_CRYPTO_EQUITY_BASES = frozenset({
    "NVDAX", "QQQX", "SPYX", "CRCL", "EQMU", "EQNVDA", "EQSPCX", "EQANT",
    "EQGOOG", "MU", "SPCXD", "SKHYX", "AAPL", "TSLA", "AMZN", "GOOGL", "MSFT",
    "META", "COIN", "MSTR", "GLD", "SLV", "TSLAX", "AAPLX", "MSFTX", "AMZNX",
    "METAX", "GOOGLX",
})

WRAPPED_UNDERLYING_MAP: dict[str, str] = {
    "UBTC": "BTC", "UETH": "ETH", "USOL": "SOL", "UPUMP": "PUMP",
    "UENA": "ENA", "UFART": "FART", "UXPL": "XPL", "UZEC": "ZEC",
    "ZEC1": "ZEC", "ONEAR": "NEAR", "KHYPE": "HYPE", "XMR1": "XMR",
    "XMR2": "XMR", "FXMR": "XMR", "HXMR": "XMR", "ZXMR": "XMR",
    "XMRN": "XMR", "AVAX0": "AVAX", "UAVAX": "AVAX", "UANSEM": "ANSEM",
    "UUUSPX": "SPX", "UVIRT": "VIRT", "UDZ": "DZ", "UMON": "MON",
    "HSEI": "SEI", "HTAO": "TAO", "HPENGU": "PENGU",
}

COST_TIER_TABLE: tuple[tuple[float, float], ...] = (
    (5_000_000.0, 0.00005),
    (1_000_000.0, 0.00020),
    (250_000.0, 0.00060),
    (0.0, 0.00100),
)

REQUIRED_BAR_COLS = ("ts_ms", "pair", "hl_coin", "open", "high", "low", "close", "volume", "n_trades")


@dataclass(frozen=True)
class TimeframeSpec:
    name: str
    iv_ms: int
    bars_per_day: float
    holdout_days: int
    min_hist_bars: int
    mom_lookback: int
    rebal_bars: int
    ubtc_crash_4b: float
    ubtc_crash_6h: float
    diagnostic_only: bool
    min_dev_trades: int
    min_dev_days: int
    min_hld_trades: int
    min_hld_days: int
    embargo_bars: int
    ubtc_trend_sma: int


TIMEFRAME_SPECS: dict[str, TimeframeSpec] = {
    "15m": TimeframeSpec(
        name="15m", iv_ms=FIFTEEN_M_MS, bars_per_day=96.0, holdout_days=15,
        min_hist_bars=50, mom_lookback=96, rebal_bars=24,
        ubtc_crash_4b=-0.015, ubtc_crash_6h=-0.04, diagnostic_only=True,
        min_dev_trades=80, min_dev_days=30, min_hld_trades=20, min_hld_days=10,
        embargo_bars=96, ubtc_trend_sma=50,
    ),
    "1h": TimeframeSpec(
        name="1h", iv_ms=HOUR_MS, bars_per_day=24.0, holdout_days=45,
        min_hist_bars=50, mom_lookback=168, rebal_bars=24,
        ubtc_crash_4b=-0.03, ubtc_crash_6h=-0.04, diagnostic_only=False,
        min_dev_trades=80, min_dev_days=30, min_hld_trades=20, min_hld_days=18,
        embargo_bars=24, ubtc_trend_sma=50,
    ),
    "4h": TimeframeSpec(
        name="4h", iv_ms=FOUR_H_MS, bars_per_day=6.0, holdout_days=45,
        min_hist_bars=50, mom_lookback=42, rebal_bars=6,
        ubtc_crash_4b=-0.03, ubtc_crash_6h=-0.04, diagnostic_only=False,
        min_dev_trades=80, min_dev_days=30, min_hld_trades=20, min_hld_days=18,
        embargo_bars=6, ubtc_trend_sma=50,
    ),
    "1d": TimeframeSpec(
        name="1d", iv_ms=DAY_MS, bars_per_day=1.0, holdout_days=120,
        min_hist_bars=35, mom_lookback=14, rebal_bars=3,
        ubtc_crash_4b=-0.05, ubtc_crash_6h=-0.06, diagnostic_only=False,
        min_dev_trades=30, min_dev_days=120, min_hld_trades=10, min_hld_days=45,
        embargo_bars=1, ubtc_trend_sma=20,
    ),
}

GATE_THRESHOLDS: dict[str, float] = {
    "dev_pf_min": 1.15,
    "dev_nw_t_min": 2.0,
    "dev_dsr_min": 0.85,
    "dev_max_dd_pct": 30.0,
    "dev_cv_min_pos_folds": 3.0,
    "hld_pf_min": 1.05,
    "hld_max_dd_pct": 20.0,
    "hld_1d_p_max": 0.10,
}


def get_timeframe_spec(timeframe: str) -> TimeframeSpec:
    tf = TIMEFRAME_SPECS.get(timeframe)
    if tf is None:
        raise ValueError(f"unsupported timeframe {timeframe!r}; expected one of {tuple(TIMEFRAME_SPECS)}")
    return tf


def _scaled_min_active_bars(min_active_h24: int, tf: TimeframeSpec) -> int:
    bpd = int(round(tf.bars_per_day))
    scaled = int(math.floor(max(0, int(min_active_h24)) * (tf.bars_per_day / 24.0) + 0.5))
    return max(1, min(bpd, scaled))


@dataclass(frozen=True)
class MrStrategySpec:
    name: str
    kind: str                     # "mr" | "mom"
    target_kind: str              # "sma5" | "sma10" | "sma20" | "rebal"
    exit_op: str                  # "gt" | "ge" | "lt" | "rebal"
    max_hold_bars: int
    min_bars: int
    rsi_lt: float | None = None
    rsi_exit_gt: float | None = None
    bb_k: float | None = None
    bb_k_or: float | None = None
    ema_fast: int | None = None
    ema_slow: int | None = None
    donchian_n: int | None = None
    vol_mult: float | None = None
    rel_z_lt: float | None = None
    ubtc_crash_guard: bool = False
    require_mom_pos: bool = False
    rs_rank_ge: float | None = None
    rebal_top_k: int | None = None

    @property
    def max_hold_h(self) -> int:
        """Legacy ``1h``-equivalent bar count; use :meth:`max_hold_hours` for timeframe-scaled hours."""
        return self.max_hold_bars

    def max_hold_hours(self, timeframe: str = "1h") -> float:
        """Return max hold duration in hours for ``timeframe``."""
        tf = TIMEFRAME_SPECS.get(str(timeframe), TIMEFRAME_SPECS["1h"])
        bars = tf.rebal_bars * 4 if self.target_kind == "rebal" else self.max_hold_bars
        return float(bars) * (24.0 / float(tf.bars_per_day))


STRAT_SPECS: dict[str, MrStrategySpec] = {
    "rsi2_mr": MrStrategySpec(
        name="rsi2_mr", kind="mr", target_kind="sma5", exit_op="gt",
        max_hold_bars=16, min_bars=5, rsi_lt=10.0,
    ),
    "bollinger_mr": MrStrategySpec(
        name="bollinger_mr", kind="mr", target_kind="sma20", exit_op="ge",
        max_hold_bars=24, min_bars=20, bb_k=2.0,
    ),
    "mom_informed_mr": MrStrategySpec(
        name="mom_informed_mr", kind="mr", target_kind="sma5", exit_op="gt",
        max_hold_bars=20, min_bars=50, rsi_lt=15.0, rsi_exit_gt=70.0, bb_k_or=1.5,
        ema_fast=20, ema_slow=50, ubtc_crash_guard=True, require_mom_pos=True, rs_rank_ge=0.50,
    ),
    "xs_rel_mr": MrStrategySpec(
        name="xs_rel_mr", kind="mr", target_kind="sma10", exit_op="ge",
        max_hold_bars=24, min_bars=25, rsi_lt=15.0, rel_z_lt=-2.0, ubtc_crash_guard=True,
    ),
    "ts_momentum": MrStrategySpec(
        name="ts_momentum", kind="mom", target_kind="sma20", exit_op="lt",
        max_hold_bars=48, min_bars=36, ema_fast=12, ema_slow=36, donchian_n=20, vol_mult=1.2,
    ),
    "xs_momentum_top": MrStrategySpec(
        name="xs_momentum_top", kind="mom", target_kind="rebal", exit_op="rebal",
        max_hold_bars=96, min_bars=50, rebal_top_k=3,
    ),
}


def canonical_underlying(pair: str) -> str:
    """Map wrapped/bridged spot base tickers to their canonical underlying to avoid duplicate majors."""
    base = str(pair or "").split("/", 1)[0].strip().upper()
    return WRAPPED_UNDERLYING_MAP.get(base, base)


def is_excluded_pair(pair: str, closes_window: np.ndarray | None = None) -> tuple[bool, str]:
    """Static stable/equity check plus strictly causal trailing-168-bar $1.00 peg guard."""
    base = str(pair or "").split("/", 1)[0].strip().upper()
    if base in STABLE_BASES:
        return True, "stable"
    if base in NON_CRYPTO_EQUITY_BASES:
        return True, "equity"
    if closes_window is not None:
        arr = np.asarray(closes_window, dtype=np.float64)
        tail_raw = arr[-168:]
        valid = tail_raw[np.isfinite(tail_raw) & (tail_raw > 0.0)]
        if len(valid) >= 48:
            med = float(np.median(valid))
            if 0.97 <= med <= 1.03:
                lret = np.diff(np.log(valid))
                if len(lret) >= 2:
                    sd = float(np.std(lret, ddof=1))
                    if math.isfinite(sd) and sd < 0.0015:
                        return True, "peg"
    return False, ""


def is_stablecoin_pair(pair: str, closes: np.ndarray | None = None) -> bool:
    """Backward-compatible wrapper returning True when pair is stable, equity, or causally pegged."""
    return is_excluded_pair(pair, closes)[0]


def data_version(
    *,
    top_n: int | None = None,
    min_vol24_usd: float | None = None,
    capital_usd: float | None = None,
    max_positions: int | None = None,
    risk_budget: float | None = None,
) -> str:
    """Short SHA-256 fingerprint of the HL Spot MR definition, universe, costs, strategies, timeframes, and gates."""
    payload = {
        "mr_version": MR_VERSION,
        "taker_fee": TAKER_FEE,
        "maker_fee": MAKER_FEE,
        "clip_lo": CLIP_LO,
        "clip_hi": CLIP_HI,
        "cost_tier_table": [list(row) for row in COST_TIER_TABLE],
        "min_hist_bars": MIN_HIST_BARS,
        "sl_candidates": list(SL_CANDIDATES),
        "stable_bases": sorted(STABLE_BASES),
        "non_crypto_equity_bases": sorted(NON_CRYPTO_EQUITY_BASES),
        "wrapped_underlying_map": WRAPPED_UNDERLYING_MAP,
        "gate_thresholds": GATE_THRESHOLDS,
        "timeframes": {
            name: {
                "iv_ms": tf.iv_ms,
                "bars_per_day": tf.bars_per_day,
                "holdout_days": tf.holdout_days,
                "min_hist_bars": tf.min_hist_bars,
                "mom_lookback": tf.mom_lookback,
                "rebal_bars": tf.rebal_bars,
                "ubtc_crash_4b": tf.ubtc_crash_4b,
                "ubtc_crash_6h": tf.ubtc_crash_6h,
                "diagnostic_only": tf.diagnostic_only,
                "min_dev_trades": tf.min_dev_trades,
                "min_dev_days": tf.min_dev_days,
                "min_hld_trades": tf.min_hld_trades,
                "min_hld_days": tf.min_hld_days,
                "embargo_bars": tf.embargo_bars,
                "ubtc_trend_sma": tf.ubtc_trend_sma,
            }
            for name, tf in sorted(TIMEFRAME_SPECS.items())
        },
        "strats": {
            name: {
                "kind": sp.kind,
                "target_kind": sp.target_kind,
                "exit_op": sp.exit_op,
                "max_hold_bars": sp.max_hold_bars,
                "min_bars": sp.min_bars,
                "rsi_lt": sp.rsi_lt,
                "rsi_exit_gt": sp.rsi_exit_gt,
                "bb_k": sp.bb_k,
                "bb_k_or": sp.bb_k_or,
                "ema_fast": sp.ema_fast,
                "ema_slow": sp.ema_slow,
                "donchian_n": sp.donchian_n,
                "vol_mult": sp.vol_mult,
                "rel_z_lt": sp.rel_z_lt,
                "ubtc_crash_guard": sp.ubtc_crash_guard,
                "require_mom_pos": sp.require_mom_pos,
                "rs_rank_ge": sp.rs_rank_ge,
                "rebal_top_k": sp.rebal_top_k,
            }
            for name, sp in sorted(STRAT_SPECS.items())
        },
        "top_n": int(config.HL_SPOT_MR_TOP_N) if top_n is None else max(1, int(top_n)),
        "min_vol24_usd": float(config.HL_SPOT_MR_MIN_VOL24_USD) if min_vol24_usd is None else float(min_vol24_usd),
        "min_active_h24": int(config.HL_SPOT_MR_MIN_ACTIVE_H24),
        "min_trades24": int(config.HL_SPOT_MR_MIN_TRADES24),
        "capital_usd": float(config.HL_SPOT_CAPITAL_USD) if capital_usd is None else float(capital_usd),
        "max_positions": int(config.HL_SPOT_MR_MAX_POSITIONS) if max_positions is None else int(max_positions),
        "risk_budget": float(config.HL_SPOT_MR_RISK_BUDGET) if risk_budget is None else float(risk_budget),
        "fee_hurdle_mult": float(config.HL_SPOT_MR_FEE_HURDLE_MULT),
        "sl_gap_penalty_bps": float(config.HL_SPOT_MR_SL_GAP_PENALTY_BPS),
        "sl_cooldown_bars": int(config.HL_SPOT_MR_SL_COOLDOWN_BARS),
        "impact_eta": float(config.HL_SPOT_MR_IMPACT_ETA),
        "max_live_spread_bps": float(config.HL_SPOT_MR_MAX_LIVE_SPREAD_BPS),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"{MR_VERSION}:{digest}"


# ---------------------------------------------------------------- indicators (shared batch & streaming)
def rsi_wilder_series(close: pd.Series, period: int = 2) -> pd.Series:
    """Exact Wilder RSI matching ``pandas.ewm(alpha=1/period, min_periods=period, adjust=False)``."""
    d = close.astype(np.float64).diff()
    ag = d.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    al = (-d).clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = ag / al.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = np.where((al == 0.0) & (ag > 0.0), 100.0, out)
    out = np.where((al == 0.0) & (ag == 0.0), 50.0, out)
    return pd.Series(out, index=close.index, dtype=np.float64)


class WilderRSI:
    """Incremental Wilder RSI bit-equivalent to ``rsi_wilder_series(close, period)``."""
    __slots__ = ("period", "alpha", "prev", "ag", "al", "n_diffs")

    def __init__(self, period: int = 2):
        self.period = int(period)
        self.alpha = 1.0 / self.period
        self.prev: float | None = None
        self.ag: float | None = None
        self.al: float | None = None
        self.n_diffs = 0

    def update(self, close: float) -> float:
        c = float(close)
        if not math.isfinite(c):
            return float("nan")
        if self.prev is None:
            self.prev = c
            return float("nan")
        d = c - self.prev
        self.prev = c
        g = d if d > 0.0 else 0.0
        l = -d if d < 0.0 else 0.0
        if self.ag is None:
            self.ag = g
            self.al = l
        else:
            a = self.alpha
            self.ag = (1.0 - a) * self.ag + a * g
            self.al = (1.0 - a) * self.al + a * l
        self.n_diffs += 1
        if self.n_diffs < self.period:
            return float("nan")
        if self.al == 0.0:
            return 100.0 if self.ag > 0.0 else 50.0
        rs = self.ag / self.al
        return 100.0 - 100.0 / (1.0 + rs)


class WilderEMA:
    """Incremental EMA bit-equivalent to ``pandas.Series.ewm(span=span, min_periods=span, adjust=False).mean()``."""
    __slots__ = ("span", "alpha", "val", "n_bars")

    def __init__(self, span: int):
        self.span = int(span)
        self.alpha = 2.0 / (self.span + 1.0)
        self.val: float | None = None
        self.n_bars = 0

    def update(self, x: float) -> float:
        xf = float(x)
        if not math.isfinite(xf):
            return float("nan")
        if self.val is None:
            self.val = xf
        else:
            a = self.alpha
            self.val = (1.0 - a) * self.val + a * xf
        self.n_bars += 1
        if self.n_bars < self.span:
            return float("nan")
        return self.val


def atr14_pct_series(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Scale-invariant Wilder EMA(period) of fractional true range, bit-equivalent to ``WilderATR.update``."""
    h = high.to_numpy(dtype=np.float64)
    lo = low.to_numpy(dtype=np.float64)
    c = close.to_numpy(dtype=np.float64)
    n = len(c)
    if n == 0:
        return pd.Series([], index=close.index, dtype=np.float64)
    tr_pct = np.zeros(n, dtype=np.float64)
    tr_pct[0] = (h[0] - lo[0]) / c[0] if (math.isfinite(c[0]) and c[0] > 0.0 and math.isfinite(h[0]) and math.isfinite(lo[0])) else 0.0
    if n > 1:
        prev_c = c[:-1]
        tr_abs = np.maximum(
            h[1:] - lo[1:],
            np.maximum(np.abs(h[1:] - prev_c), np.abs(lo[1:] - prev_c)),
        )
        denom = np.where(
            np.isfinite(prev_c) & (prev_c > 0.0),
            prev_c,
            np.where(np.isfinite(c[1:]) & (c[1:] > 0.0), c[1:], np.nan),
        )
        raw = tr_abs / denom
        tr_pct[1:] = np.where(np.isfinite(raw) & (raw >= 0.0), raw, np.nan)
    return pd.Series(tr_pct, index=close.index, dtype=np.float64).ewm(
        alpha=1.0 / period, min_periods=period, adjust=False,
    ).mean()


class WilderATR:
    """Incremental scale-invariant Wilder ATR_pct bit-equivalent to ``atr14_pct_series``."""
    __slots__ = ("period", "alpha", "prev_close", "val", "n_bars")

    def __init__(self, period: int = 14):
        self.period = int(period)
        self.alpha = 1.0 / self.period
        self.prev_close: float | None = None
        self.val: float | None = None
        self.n_bars = 0

    def update(self, high: float, low: float, close: float) -> float:
        h = float(high)
        lo = float(low)
        c = float(close)
        if self.prev_close is None:
            tr_pct = (h - lo) / c if (math.isfinite(c) and c > 0.0 and math.isfinite(h) and math.isfinite(lo)) else 0.0
        else:
            pc = self.prev_close
            tr_abs = max(h - lo, abs(h - pc), abs(lo - pc))
            denom = pc if (math.isfinite(pc) and pc > 0.0) else (c if (math.isfinite(c) and c > 0.0) else float("nan"))
            raw = tr_abs / denom if math.isfinite(denom) and denom > 0.0 else float("nan")
            tr_pct = raw if (math.isfinite(raw) and raw >= 0.0) else float("nan")
        if math.isfinite(c) and c > 0.0:
            self.prev_close = c
        if math.isfinite(tr_pct):
            if self.val is None:
                self.val = tr_pct
            else:
                a = self.alpha
                self.val = (1.0 - a) * self.val + a * tr_pct
            self.n_bars += 1
        if self.n_bars < self.period or self.val is None:
            return float("nan")
        return self.val


# ---------------------------------------------------------------- cost model
def _spread_tier_floor(vol24_usd: float) -> float:
    for thr, floor in COST_TIER_TABLE:
        if vol24_usd >= thr:
            return floor
    return COST_TIER_TABLE[-1][1]


def side_cost_frac(
    vol24_usd: float,
    eff_vol1h_usd: float,
    atr_pct: float,
    order_usd: float,
    *,
    maker: bool = False,
    spread_bps: float | None = None,
    friction_mult: float = 1.0,
    bars_per_day: float = 24.0,
) -> float:
    """Live-L2-calibrated one-side HL Spot execution cost fraction.

    - Contractual Tier 0 fee is NEVER multiplied by ``friction_mult``; only stochastic
      half-spread + sqrt market impact are scaled.
    - ``maker=True`` is a passive-mid optimistic upper bound charging ``MAKER_FEE`` only
      (zero crossed half-spread and zero taker impact).
    """
    if maker:
        return float(MAKER_FEE)

    base_fee = TAKER_FEE
    try:
        bpd = float(bars_per_day)
    except (TypeError, ValueError):
        bpd = 24.0
    if not math.isfinite(bpd) or bpd <= 0.0:
        bpd = 24.0

    atr_valid = False
    atr_f = 0.0
    if atr_pct is not None:
        try:
            atr_f = float(atr_pct)
            atr_valid = math.isfinite(atr_f) and (atr_f >= 0.0)
        except (TypeError, ValueError):
            atr_valid = False
    # Convert bar-native ATR to 1h-equivalent (sqrt-time scaling); 0.015 fallback is already 1h-equivalent
    atr_1h_eq = (atr_f * math.sqrt(bpd / 24.0)) if atr_valid else 0.015

    try:
        v24 = float(vol24_usd)
    except (TypeError, ValueError):
        v24 = 0.0
    if not math.isfinite(v24) or v24 < 0.0:
        v24 = 0.0

    use_live_spread = False
    if spread_bps is not None:
        try:
            sp_val = float(spread_bps)
        except (TypeError, ValueError):
            sp_val = float("nan")
        if math.isfinite(sp_val) and sp_val > 0.0:
            half_spread = max(0.00005, sp_val / 2e4)
            use_live_spread = True

    if not use_live_spread:
        tier = _spread_tier_floor(v24)
        half_spread = min(
            tier * (1.0 + 0.5 * max(0.0, atr_1h_eq / 0.02 - 1.0)),
            min(2.5 * tier, 0.005),
        )

    try:
        ord_u = float(order_usd)
    except (TypeError, ValueError):
        ord_u = 0.0
    if not math.isfinite(ord_u) or ord_u < 0.0:
        ord_u = 0.0

    try:
        v1h_in = float(eff_vol1h_usd)
    except (TypeError, ValueError):
        v1h_in = 0.0
    if not math.isfinite(v1h_in) or v1h_in < 0.0:
        v1h_in = 0.0
    eff_vol1h = max(v1h_in, v24 / 24.0, 500.0)

    eta = max(0.0, float(config.HL_SPOT_MR_IMPACT_ETA))
    sigma_1h = max(atr_1h_eq / 1.5, 0.001)
    impact = min(0.01, eta * sigma_1h * math.sqrt(ord_u / eff_vol1h))

    try:
        fmult = float(friction_mult)
    except (TypeError, ValueError):
        fmult = 1.0
    if not math.isfinite(fmult) or fmult < 0.0:
        fmult = 1.0

    return float(base_fee + (half_spread + impact) * fmult)


def rt_est_frac(
    vol24_usd: float,
    eff_vol1h_usd: float,
    atr_pct: float,
    order_usd: float,
    *,
    maker: bool = False,
    spread_bps: float | None = None,
    friction_mult: float = 1.0,
    bars_per_day: float = 24.0,
) -> float:
    """Estimated round-trip cost fraction (2x conservative one-side cost)."""
    return 2.0 * side_cost_frac(
        vol24_usd, eff_vol1h_usd, atr_pct, order_usd,
        maker=maker, spread_bps=spread_bps, friction_mult=friction_mult,
        bars_per_day=bars_per_day,
    )


def _target_and_exit(
    sp: MrStrategySpec,
    close: float,
    sma5: float,
    sma10: float,
    sma20: float,
    rsi2: float,
    *,
    is_rebal_bar: bool = False,
    in_rebal_top: bool = False,
    ubtc_trend_ok: bool = False,
) -> tuple[float, bool]:
    if sp.target_kind == "rebal":
        ex_hit = bool(is_rebal_bar and ((not in_rebal_top) or (not ubtc_trend_ok)))
        return float("nan"), ex_hit
    if sp.target_kind == "sma5":
        tgt = sma5
    elif sp.target_kind == "sma10":
        tgt = sma10
    else:
        tgt = sma20
    if not math.isfinite(tgt):
        return float("nan"), False
    if sp.exit_op == "gt":
        hit = close > tgt
    elif sp.exit_op == "ge":
        hit = close >= tgt
    elif sp.exit_op == "lt":
        hit = close < tgt
    else:
        hit = False
    if sp.rsi_exit_gt is not None and math.isfinite(rsi2) and rsi2 > sp.rsi_exit_gt:
        hit = True
    return float(tgt), bool(hit)


def _cross_sectional_ranks(vals: dict[str, float]) -> dict[str, float]:
    """Compute tie-averaged percentile ranks in ``[0.0, 1.0]`` across finite entries."""
    items = sorted(((p, v) for p, v in vals.items() if math.isfinite(v)), key=lambda x: (x[1], x[0]))
    k = len(items)
    if k == 0:
        return {}
    if k == 1:
        return {items[0][0]: 0.5}
    out: dict[str, float] = {}
    i = 0
    while i < k:
        j = i
        while j + 1 < k and items[j + 1][1] == items[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j)
        pct = avg_rank / float(k - 1)
        for idx in range(i, j + 1):
            out[items[idx][0]] = pct
        i = j + 1
    return out


# ---------------------------------------------------------------- streaming causal 1h state
@dataclass(frozen=True)
class _ClosedBar:
    ts_ms: int
    open: float
    high: float
    low: float
    close: float
    vol_usd: float
    n_trades: int
    n_minutes: int = 0
    exchange_confirmed: bool = False


@dataclass(frozen=True)
class BarEvaluation:
    pair: str
    hl_coin: str
    sig_end_ms: int
    close: float
    atr14_pct: float
    vol24_usd: float
    med_vol1h_usd: float
    trades24: int
    rsi2: float
    sma5: float
    sma10: float
    sma20: float
    std20: float
    sma50: float
    ubtc_ret_4h: float
    ubtc_ret_6h: float
    entries: dict[str, dict]
    exits: dict[str, bool]
    ema12: float = float("nan")
    ema20: float = float("nan")
    ema36: float = float("nan")
    ema50: float = float("nan")
    donchian_hi20: float = float("nan")
    vol_sma20: float = float("nan")
    active_h24: int = 0
    eff_vol1h_usd: float = 0.0
    vol7d_usd: float = 0.0
    excluded: bool = False
    exclude_reason: str = ""
    rs_rank: float = float("nan")
    in_topk: bool = False


class _PairHourlyState:
    __slots__ = (
        "hl_coin", "rsi2", "atr14", "ema12", "ema20", "ema36", "ema50",
        "closes", "close_by_ts", "bar_ret_win", "prev_highs20", "vols20",
        "vol_win_24", "vol_win_7d", "rel_r1_win",
        "n_bars", "last_bar_ts_ms",
        "cur_h_ms", "cur_o", "cur_hi", "cur_lo", "cur_c", "cur_vol_usd", "cur_n_trades",
        "cur_min_count", "cur_exchange_confirmed",
        "min_ts_ms", "min_o", "min_hi", "min_lo", "min_c", "min_vol_usd", "min_n_trades",
        "min_exchange_confirmed",
        "last_folded_min_ts_ms", "pending_closed",
    )

    def __init__(self, hl_coin: str, *, bars_per_day: int = 24, mom_lookback: int = 168):
        bpd = max(1, int(bars_per_day))
        ml = max(1, int(mom_lookback))
        self.hl_coin = hl_coin
        self.rsi2 = WilderRSI(2)
        self.atr14 = WilderATR(14)
        self.ema12 = WilderEMA(12)
        self.ema20 = WilderEMA(20)
        self.ema36 = WilderEMA(36)
        self.ema50 = WilderEMA(50)
        self.closes: deque[float] = deque(maxlen=max(168, ml))
        self.close_by_ts: dict[int, float] = {}
        self.bar_ret_win: deque[float] = deque(maxlen=max(168, ml))
        self.prev_highs20: deque[float] = deque(maxlen=20)
        self.vols20: deque[float] = deque(maxlen=20)
        self.vol_win_24: deque[tuple[int, float, int]] = deque(maxlen=bpd)
        self.vol_win_7d: deque[tuple[int, float]] = deque(maxlen=7 * bpd)
        self.rel_r1_win: deque[float] = deque(maxlen=20)
        self.n_bars = 0
        self.last_bar_ts_ms: int | None = None
        # Committed closed-minutes subtotal for active hour
        self.cur_h_ms: int | None = None
        self.cur_o = 0.0
        self.cur_hi = 0.0
        self.cur_lo = 0.0
        self.cur_c = 0.0
        self.cur_vol_usd = 0.0
        self.cur_n_trades = 0
        self.cur_min_count = 0
        self.cur_exchange_confirmed = False
        # Active forming 1m candle (overwritten on progressive WS updates)
        self.min_ts_ms = -1
        self.min_o = 0.0
        self.min_hi = 0.0
        self.min_lo = 0.0
        self.min_c = 0.0
        self.min_vol_usd = 0.0
        self.min_n_trades = 0
        self.min_exchange_confirmed = False
        self.last_folded_min_ts_ms = -1
        self.pending_closed: deque[_ClosedBar] = deque()


class HourlyBarState:
    """Exact causal streaming bar aggregator and multi-strategy evaluator mirroring ``generate_signals``.

    Supports ``"1h"`` (default), ``"4h"``, and ``"1d"`` (plus ``"15m"``) natively.
    Progressive intra-minute ticks (``ts_ms == min_ts_ms``) overwrite the active forming 1m candle without
    double-counting. Completed UTC-aligned bars require minimum intra-hour coverage (``>= 50`` of 60 1m bars
    scaled by timeframe, or explicit exchange closed-candle confirmation) before parking in ``pending_closed``
    and emitting strictly inside ``finalize_due(now_s, grace_s=...)`` in deterministic
    ``(ts_ms, 0 if UBTC else 1, pair)`` order so ``UBTC/USDC`` and cross-sectional Top-K / ``rs_rank`` stay aligned.
    """

    def __init__(
        self,
        *,
        timeframe: str = "1h",
        order_usd: float = 165.0,
        fee_hurdle_mult: float | None = None,
        min_vol24_usd: float | None = None,
        min_trades24: int | None = None,
        min_active_h24: int | None = None,
        top_n: int | None = None,
        friction_mult: float = 1.0,
        maker: bool = False,
        min_minute_coverage: int = MIN_1H_MINUTE_COVERAGE,
    ):
        self.timeframe = timeframe
        self.tf = get_timeframe_spec(timeframe)
        self.iv_ms = self.tf.iv_ms
        self.bpd_i = max(1, int(round(self.tf.bars_per_day)))
        self.norm_1h = self.tf.bars_per_day / 24.0
        self.bars_6h = max(1, int(round(6.0 * self.tf.bars_per_day / 24.0)))
        self._close_keep_ms = max(240, self.tf.mom_lookback + 48, 7 * self.bpd_i + 48) * self.iv_ms
        self.order_usd = float(order_usd)
        self.fee_hurdle_mult = float(config.HL_SPOT_MR_FEE_HURDLE_MULT) if fee_hurdle_mult is None else float(fee_hurdle_mult)
        self.min_vol24_usd = float(config.HL_SPOT_MR_MIN_VOL24_USD) if min_vol24_usd is None else float(min_vol24_usd)
        self.min_trades24 = int(config.HL_SPOT_MR_MIN_TRADES24) if min_trades24 is None else int(min_trades24)
        self.min_active_h24 = int(config.HL_SPOT_MR_MIN_ACTIVE_H24) if min_active_h24 is None else int(min_active_h24)
        self.min_active_bars = _scaled_min_active_bars(self.min_active_h24, self.tf)
        self.top_n = int(config.HL_SPOT_MR_TOP_N) if top_n is None else max(1, int(top_n))
        self.friction_mult = float(friction_mult)
        self.maker = bool(maker)
        self.min_minute_coverage = max(1, int(min_minute_coverage))
        self.min_bar_minutes = max(1, int(math.ceil(self.min_minute_coverage * (self.iv_ms / float(HOUR_MS)))))
        self.dropped_partial_bars: int = 0
        self._pairs: dict[str, _PairHourlyState] = {}
        self._ubtc_closes: dict[int, float] = {}
        self._ubtc_sma50: dict[int, float] = {}

    def _get(self, pair: str, hl_coin: str) -> _PairHourlyState:
        st = self._pairs.get(pair)
        if st is None:
            st = _PairHourlyState(hl_coin, bars_per_day=self.bpd_i, mom_lookback=self.tf.mom_lookback)
            self._pairs[pair] = st
        elif hl_coin:
            st.hl_coin = hl_coin
        return st

    def _prune_close_map(self, cmap: dict[int, float], cur_ts_ms: int, keep_ms: int | None = None) -> None:
        cutoff = cur_ts_ms - (self._close_keep_ms if keep_ms is None else keep_ms)
        stale = [ts for ts in cmap if ts < cutoff]
        for ts in stale:
            cmap.pop(ts, None)

    def _ubtc_ret(self, ts_ms: int, horizon_bars: int, *, require_contiguous: bool = True) -> float:
        iv_ms = self.iv_ms
        c_now = self._ubtc_closes.get(ts_ms)
        c_prev = self._ubtc_closes.get(ts_ms - horizon_bars * iv_ms)
        if c_now is None or c_prev is None or c_prev <= 0.0:
            return float("nan")
        if require_contiguous:
            for k in range(1, horizon_bars):
                if (ts_ms - k * iv_ms) not in self._ubtc_closes:
                    return float("nan")
        return float(c_now / c_prev - 1.0)

    def _advance_pair_indicators(self, pair: str, st: _PairHourlyState, bar: _ClosedBar) -> dict[str, Any]:
        if st.last_bar_ts_ms is not None and bar.ts_ms <= st.last_bar_ts_ms:
            raise ValueError(f"non-monotonic {self.timeframe} bar for {pair}: {bar.ts_ms} <= {st.last_bar_ts_ms}")

        iv_ms = self.iv_ms
        ts_ms = int(bar.ts_ms)
        c = float(bar.close)
        vol_usd = max(0.0, float(bar.vol_usd))
        n_tr = max(0, int(bar.n_trades))

        prev_1 = st.close_by_ts.get(ts_ms - iv_ms)
        prev_4 = st.close_by_ts.get(ts_ms - 4 * iv_ms)
        has_pair_4 = prev_4 is not None and prev_4 > 0.0 and all(
            (ts_ms - k * iv_ms) in st.close_by_ts for k in range(1, 4)
        )
        pair_r1 = (c / prev_1 - 1.0) if (prev_1 is not None and prev_1 > 0.0) else float("nan")
        pair_r4 = (c / prev_4 - 1.0) if has_pair_4 else float("nan")

        prev_mom = st.close_by_ts.get(ts_ms - self.tf.mom_lookback * iv_ms)
        ret_mom = (c / prev_mom - 1.0) if (prev_mom is not None and prev_mom > 0.0) else float("nan")

        st.close_by_ts[ts_ms] = c
        self._prune_close_map(st.close_by_ts, ts_ms)

        st.closes.append(c)
        st.bar_ret_win.append(pair_r1)
        st.vol_win_24.append((ts_ms, vol_usd, n_tr))
        st.vol_win_7d.append((ts_ms, vol_usd))
        st.vols20.append(vol_usd)
        st.n_bars += 1
        st.last_bar_ts_ms = ts_ms
        # Clear any stale pre-gap forming or pending state superseded by this finalized bar.
        if st.min_ts_ms >= 0 and (st.min_ts_ms // iv_ms) * iv_ms <= ts_ms:
            st.last_folded_min_ts_ms = max(st.last_folded_min_ts_ms, st.min_ts_ms)
            st.min_ts_ms = -1
            st.min_exchange_confirmed = False
        if st.cur_h_ms is not None and st.cur_h_ms <= ts_ms:
            st.cur_h_ms = None
            st.cur_min_count = 0
            st.cur_exchange_confirmed = False
        while st.pending_closed and st.pending_closed[0].ts_ms <= ts_ms:
            st.pending_closed.popleft()

        donchian_hi20 = float(max(st.prev_highs20)) if len(st.prev_highs20) == 20 else float("nan")
        st.prev_highs20.append(float(bar.high))

        rsi2 = st.rsi2.update(c)
        atr14_pct = st.atr14.update(bar.high, bar.low, c)
        ema12 = st.ema12.update(c)
        ema20 = st.ema20.update(c)
        ema36 = st.ema36.update(c)
        ema50 = st.ema50.update(c)

        arr = np.fromiter(st.closes, dtype=np.float64, count=len(st.closes))
        sma5 = float(np.mean(arr[-5:])) if len(arr) >= 5 else float("nan")
        sma10 = float(np.mean(arr[-10:])) if len(arr) >= 10 else float("nan")
        sma20 = float(np.mean(arr[-20:])) if len(arr) >= 20 else float("nan")
        std20 = float(np.std(arr[-20:], ddof=0)) if len(arr) >= 20 else float("nan")
        sma50 = float(np.mean(arr[-50:])) if len(arr) >= 50 else float("nan")
        vol_sma20 = float(np.mean(st.vols20)) if len(st.vols20) == 20 else float("nan")

        if pair == UBTC_PAIR:
            self._ubtc_closes[ts_ms] = c
            self._prune_close_map(self._ubtc_closes, ts_ms)
            u_win = self.tf.ubtc_trend_sma
            u_sma_val = float(np.mean(arr[-u_win:])) if len(arr) >= u_win else float("nan")
            if math.isfinite(u_sma_val):
                self._ubtc_sma50[ts_ms] = u_sma_val
                self._prune_close_map(self._ubtc_sma50, ts_ms)

        cutoff_24 = ts_ms - (self.bpd_i - 1) * iv_ms
        vols_24 = [v for b_ts, v, _nt in st.vol_win_24 if b_ts >= cutoff_24]
        vol24_usd = float(sum(vols_24))
        pos_vols_24 = [v for v in vols_24 if v > 0.0]
        active_h24 = len(pos_vols_24)
        med_active_1h = (float(np.median(pos_vols_24)) * self.norm_1h) if pos_vols_24 else 0.0
        eff_vol1h_usd = max(med_active_1h, vol24_usd / 24.0)
        trades24 = int(sum(nt for b_ts, _v, nt in st.vol_win_24 if b_ts >= cutoff_24))

        cutoff_7d = ts_ms - (7 * self.bpd_i - 1) * iv_ms
        vol7d_usd = float(sum(v for b_ts, v in st.vol_win_7d if b_ts >= cutoff_7d))

        ubtc_r1 = self._ubtc_ret(ts_ms, 1, require_contiguous=True) if pair != UBTC_PAIR else float("nan")
        rel_r1 = (pair_r1 - ubtc_r1) if (math.isfinite(pair_r1) and math.isfinite(ubtc_r1)) else float("nan")
        st.rel_r1_win.append(rel_r1)
        rel_std20 = float("nan")
        if len(st.rel_r1_win) == 20:
            r_arr = np.fromiter(st.rel_r1_win, dtype=np.float64, count=20)
            if np.all(np.isfinite(r_arr)):
                rel_std20 = max(float(np.std(r_arr, ddof=0)), 0.005)

        ubtc_ret_4h = self._ubtc_ret(ts_ms, 4, require_contiguous=True)
        ubtc_ret_6h = self._ubtc_ret(ts_ms, self.bars_6h, require_contiguous=True)

        mom_rets = np.fromiter(st.bar_ret_win, dtype=np.float64, count=len(st.bar_ret_win))
        if len(mom_rets) > self.tf.mom_lookback:
            mom_rets = mom_rets[-self.tf.mom_lookback:]
        valid_mr = mom_rets[np.isfinite(mom_rets)]
        vol_mom = float(np.std(valid_mr, ddof=0)) if len(valid_mr) >= max(5, self.tf.mom_lookback // 2) else float("nan")
        vol_floor = 0.01 / math.sqrt(self.tf.bars_per_day)
        mom_score = (ret_mom / max(vol_mom, vol_floor)) if (math.isfinite(ret_mom) and ret_mom > 0.0 and math.isfinite(vol_mom)) else float("nan")

        excl, excl_reason = is_excluded_pair(pair, arr)
        base_elig = (
            (not excl)
            and st.n_bars >= self.tf.min_hist_bars
            and math.isfinite(c) and c > 0.0
            and vol_usd > 0.0
            and vol24_usd >= self.min_vol24_usd
            and active_h24 >= self.min_active_bars
            and trades24 >= self.min_trades24
        )
        return {
            "pair": pair, "hl_coin": st.hl_coin, "n_bars": st.n_bars,
            "ts_ms": ts_ms, "close": c, "vol_usd": vol_usd, "atr14_pct": atr14_pct,
            "vol24_usd": vol24_usd, "eff_vol1h_usd": eff_vol1h_usd, "vol7d_usd": vol7d_usd,
            "active_h24": active_h24, "trades24": trades24,
            "rsi2": rsi2, "sma5": sma5, "sma10": sma10, "sma20": sma20, "std20": std20, "sma50": sma50,
            "ema12": ema12, "ema20": ema20, "ema36": ema36, "ema50": ema50,
            "donchian_hi20": donchian_hi20, "vol_sma20": vol_sma20,
            "pair_r4": pair_r4, "rel_std20": rel_std20,
            "ubtc_ret_4h": ubtc_ret_4h, "ubtc_ret_6h": ubtc_ret_6h,
            "ret_mom": ret_mom, "mom_score": mom_score,
            "excluded": excl, "exclude_reason": excl_reason, "base_elig": base_elig,
        }

    def _evaluate_ts_group(self, snapshots: list[dict[str, Any]]) -> list[BarEvaluation]:
        if not snapshots:
            return []
        ts_ms = int(snapshots[0]["ts_ms"])
        # Deduplicate eligible pairs by canonical underlying, keep highest vol7d_usd then vol24_usd then pair
        by_canon: dict[str, dict[str, Any]] = {}
        for snap in snapshots:
            if not snap["base_elig"]:
                continue
            cu = canonical_underlying(snap["pair"])
            prev = by_canon.get(cu)
            cand_key = (-snap["vol7d_usd"], -snap["vol24_usd"], snap["pair"])
            if prev is None or cand_key < (-prev["vol7d_usd"], -prev["vol24_usd"], prev["pair"]):
                by_canon[cu] = snap
        ranked_elig = sorted(by_canon.values(), key=lambda x: (-x["vol7d_usd"], -x["vol24_usd"], x["pair"]))
        topk_pairs = {x["pair"] for x in ranked_elig[:self.top_n]}

        rs_vals = {x["pair"]: x["ret_mom"] for x in ranked_elig[:self.top_n] if math.isfinite(x["ret_mom"])}
        rs_ranks = _cross_sectional_ranks(rs_vals)

        is_rebal_bar = (ts_ms % (self.tf.rebal_bars * self.iv_ms) == 0)
        u_close = self._ubtc_closes.get(ts_ms)
        u_sma = self._ubtc_sma50.get(ts_ms)
        ubtc_present = (u_close is not None) or any(snap["pair"] == UBTC_PAIR for snap in snapshots)
        ubtc_trend_ok = bool(u_close is not None and u_sma is not None and u_close > u_sma)
        rebal_top3: set[str] = set()
        if is_rebal_bar and ubtc_trend_ok:
            mom_cands = [
                x for x in ranked_elig[:self.top_n]
                if math.isfinite(x["mom_score"]) and math.isfinite(x["ret_mom"]) and x["ret_mom"] > 0.0
            ]
            mom_cands.sort(key=lambda x: (-x["mom_score"], -x["vol24_usd"], x["pair"]))
            rebal_top3 = {x["pair"] for x in mom_cands[:3]}

        out: list[BarEvaluation] = []
        for snap in snapshots:
            pair = snap["pair"]
            c = snap["close"]
            atr14_pct = snap["atr14_pct"]
            vol24_usd = snap["vol24_usd"]
            eff_vol1h = snap["eff_vol1h_usd"]
            in_topk = pair in topk_pairs
            rs_rank = rs_ranks.get(pair, float("nan"))
            rt = rt_est_frac(
                vol24_usd, eff_vol1h, atr14_pct, self.order_usd,
                maker=self.maker, friction_mult=self.friction_mult, bars_per_day=self.tf.bars_per_day,
            ) if in_topk else float("nan")

            entries: dict[str, dict] = {}
            exits: dict[str, bool] = {}
            for sname, sp in STRAT_SPECS.items():
                if sp.target_kind == "rebal" and not ubtc_present:
                    # Partial-arrival guard: never falsely liquidate xs_momentum_top when UBTC is absent
                    exits[sname] = False
                    continue
                tgt, ex_hit = _target_and_exit(
                    sp, c, snap["sma5"], snap["sma10"], snap["sma20"], snap["rsi2"],
                    is_rebal_bar=is_rebal_bar,
                    in_rebal_top=(pair in rebal_top3),
                    ubtc_trend_ok=ubtc_trend_ok,
                )
                exits[sname] = ex_hit
                min_bars_req = self.tf.min_hist_bars if sname == "xs_momentum_top" else sp.min_bars
                if not in_topk or snap["n_bars"] < min_bars_req or not math.isfinite(rt):
                    continue
                if sp.kind == "mom":
                    if sname == "ts_momentum":
                        cond = (
                            math.isfinite(snap["donchian_hi20"]) and c > snap["donchian_hi20"]
                            and math.isfinite(snap["ema12"]) and math.isfinite(snap["ema36"]) and snap["ema12"] > snap["ema36"]
                            and math.isfinite(snap["vol_sma20"]) and snap["vol_sma20"] > 0.0
                            and snap["vol_usd"] >= (sp.vol_mult or 1.2) * snap["vol_sma20"]
                        )
                        max_hold = sp.max_hold_bars
                    else:
                        cond = is_rebal_bar and ubtc_trend_ok and (pair in rebal_top3)
                        max_hold = self.tf.rebal_bars * 4
                    if not cond:
                        continue
                    if not math.isfinite(atr14_pct) or atr14_pct < self.fee_hurdle_mult * rt:
                        continue
                    entries[sname] = {
                        "dist": float(atr14_pct),
                        "rt_est": float(rt),
                        "target": float("nan"),
                        "edge_ratio": float(atr14_pct / max(rt, 1e-6)),
                        "max_hold_h": round(max_hold * (24.0 / self.tf.bars_per_day), 2),
                        "max_hold_bars": max_hold,
                    }
                    continue

                # Mean-reversion strategies
                if not math.isfinite(tgt):
                    continue
                cond = True
                if sp.ema_fast == 20 and sp.ema_slow == 50:
                    cond = cond and math.isfinite(snap["ema20"]) and math.isfinite(snap["ema50"]) and snap["ema20"] > snap["ema50"]
                if sp.require_mom_pos:
                    cond = cond and math.isfinite(snap["ret_mom"]) and snap["ret_mom"] > 0.0
                if sp.rs_rank_ge is not None:
                    cond = cond and math.isfinite(rs_rank) and rs_rank >= sp.rs_rank_ge
                if sp.ubtc_crash_guard:
                    cond = cond and math.isfinite(snap["ubtc_ret_4h"]) and snap["ubtc_ret_4h"] > self.tf.ubtc_crash_4b
                if sp.bb_k_or is not None and sp.rsi_lt is not None:
                    c_rsi = math.isfinite(snap["rsi2"]) and snap["rsi2"] < sp.rsi_lt
                    c_bb = math.isfinite(snap["sma20"]) and math.isfinite(snap["std20"]) and c < snap["sma20"] - sp.bb_k_or * snap["std20"]
                    cond = cond and (c_rsi or c_bb)
                else:
                    if sp.rsi_lt is not None:
                        cond = cond and math.isfinite(snap["rsi2"]) and snap["rsi2"] < sp.rsi_lt
                    if sp.bb_k is not None:
                        cond = cond and math.isfinite(snap["sma20"]) and math.isfinite(snap["std20"]) and c < snap["sma20"] - sp.bb_k * snap["std20"]
                if sp.rel_z_lt is not None:
                    cond = cond and (pair != UBTC_PAIR) and math.isfinite(snap["pair_r4"]) and math.isfinite(snap["ubtc_ret_4h"]) and math.isfinite(snap["rel_std20"])
                    if cond:
                        z_rel = (snap["pair_r4"] - snap["ubtc_ret_4h"]) / (2.0 * snap["rel_std20"])
                        cond = z_rel < sp.rel_z_lt
                if not cond:
                    continue
                dist = (tgt - c) / c
                if dist >= self.fee_hurdle_mult * rt:
                    entries[sname] = {
                        "dist": float(dist),
                        "rt_est": float(rt),
                        "target": float(tgt),
                        "edge_ratio": float(dist / max(rt, 1e-6)),
                        "max_hold_h": round(sp.max_hold_bars * (24.0 / self.tf.bars_per_day), 2),
                        "max_hold_bars": sp.max_hold_bars,
                    }

            out.append(BarEvaluation(
                pair=pair,
                hl_coin=snap["hl_coin"],
                sig_end_ms=ts_ms + self.iv_ms,
                close=c,
                atr14_pct=atr14_pct,
                vol24_usd=vol24_usd,
                med_vol1h_usd=eff_vol1h,
                trades24=snap["trades24"],
                rsi2=snap["rsi2"],
                sma5=snap["sma5"],
                sma10=snap["sma10"],
                sma20=snap["sma20"],
                std20=snap["std20"],
                sma50=snap["sma50"],
                ubtc_ret_4h=snap["ubtc_ret_4h"],
                ubtc_ret_6h=snap["ubtc_ret_6h"],
                entries=entries,
                exits=exits,
                ema12=snap["ema12"],
                ema20=snap["ema20"],
                ema36=snap["ema36"],
                ema50=snap["ema50"],
                donchian_hi20=snap["donchian_hi20"],
                vol_sma20=snap["vol_sma20"],
                active_h24=snap["active_h24"],
                eff_vol1h_usd=eff_vol1h,
                vol7d_usd=snap["vol7d_usd"],
                excluded=snap["excluded"],
                exclude_reason=snap["exclude_reason"],
                rs_rank=rs_rank,
                in_topk=in_topk,
            ))
        return out

    def _push_bar(self, pair: str, st: _PairHourlyState, bar: _ClosedBar) -> BarEvaluation:
        """Push a single closed bar immediately (UBTC-first caller contract)."""
        snap = self._advance_pair_indicators(pair, st, bar)
        return self._evaluate_ts_group([snap])[0]

    def _df_to_closed_bars(
        self,
        df: pd.DataFrame,
        st: _PairHourlyState,
        *,
        max_bars: int | None = None,
    ) -> list[_ClosedBar]:
        work = df.sort_values("ts_ms", kind="mergesort").drop_duplicates(subset=["ts_ms"], keep="last")
        if max_bars is not None and max_bars > 0 and len(work) > max_bars:
            work = work.iloc[-max_bars:]
        ts_a = work["ts_ms"].to_numpy(dtype=np.int64)
        o_a = work["open"].to_numpy(dtype=np.float64)
        h_a = work["high"].to_numpy(dtype=np.float64)
        l_a = work["low"].to_numpy(dtype=np.float64)
        c_a = work["close"].to_numpy(dtype=np.float64)
        v_a = work["vol_usd"].to_numpy(dtype=np.float64) if "vol_usd" in work.columns else (work["volume"].to_numpy(dtype=np.float64) * c_a)
        nt_a = work["n_trades"].to_numpy(dtype=np.int64)
        bars: list[_ClosedBar] = []
        iv_ms = self.iv_ms
        for i in range(len(ts_a)):
            ts_i = int(ts_a[i])
            if (ts_i % iv_ms) != 0:
                continue
            if st.last_bar_ts_ms is not None and ts_i <= st.last_bar_ts_ms:
                continue
            if not (o_a[i] > 0.0 and h_a[i] > 0.0 and l_a[i] > 0.0 and c_a[i] > 0.0):
                continue
            if not all(math.isfinite(x) for x in (o_a[i], h_a[i], l_a[i], c_a[i], v_a[i])):
                continue
            bars.append(_ClosedBar(
                ts_ms=ts_i, open=float(o_a[i]), high=float(h_a[i]), low=float(l_a[i]),
                close=float(c_a[i]), vol_usd=max(0.0, float(v_a[i])), n_trades=max(0, int(nt_a[i])),
            ))
        return bars

    def hydrate_hourly_bars(
        self,
        pair: str,
        df_1h: pd.DataFrame,
        *,
        hl_coin: str | None = None,
        already_native: bool = False,
    ) -> list[BarEvaluation]:
        """Replay historical closed bars in ascending ``ts_ms`` order to warm up streaming state.

        When ``self.timeframe != "1h"`` and ``already_native=False``, resamples complete UTC buckets via
        ``resample_from_1h`` first. Pass ``already_native=True`` when supplying native ``4h`` / ``1d`` bars.
        For full cross-sectional parity (Top-K, ``rs_rank``, ``xs_momentum_top``), prefer
        ``hydrate_all_hourly_bars``.
        """
        if self.timeframe == "15m" and not already_native:
            raise ValueError("HourlyBarState(timeframe='15m') cannot hydrate from 1h bars; use native 15m bars or timeframe in ('1h', '4h', '1d')")
        if df_1h is None or df_1h.empty:
            return []
        src = df_1h
        if self.timeframe != "1h" and not already_native:
            res_map = resample_from_1h({pair: df_1h}, self.timeframe)
            src = res_map.get(pair)
            if src is None or src.empty:
                return []
        coin = hl_coin if hl_coin is not None else (str(df_1h["hl_coin"].iloc[-1]) if "hl_coin" in df_1h.columns else pair)
        st = self._get(pair, coin)
        bars = self._df_to_closed_bars(src, st)
        return [self._push_bar(pair, st, bar) for bar in bars]

    def hydrate_all_hourly_bars(
        self,
        bars_by_pair: dict[str, pd.DataFrame],
        *,
        max_bars: int | None = 200,
        already_native: bool = False,
    ) -> dict[str, list[BarEvaluation]]:
        """Hydrate ALL pairs' bars jointly so Top-K, ``rs_rank``, and ``xs_momentum_top`` match batch.

        When ``self.timeframe != "1h"`` and ``already_native=False``, aggregates complete UTC buckets via
        ``resample_from_1h`` first (using the exact same helper as batch training). Pass ``already_native=True``
        when ``bars_by_pair`` already holds native ``self.timeframe`` (``4h`` / ``1d``) bars.
        """
        if self.timeframe == "15m" and not already_native:
            raise ValueError("HourlyBarState(timeframe='15m') cannot hydrate from 1h bars; use native 15m bars or timeframe in ('1h', '4h', '1d')")
        if not bars_by_pair:
            return {}
        work_by_pair = bars_by_pair if (already_native or self.timeframe == "1h") else resample_from_1h(bars_by_pair, self.timeframe)
        by_ts: dict[int, list[tuple[str, _PairHourlyState, _ClosedBar]]] = {}
        for pair in sorted(work_by_pair.keys()):
            df = work_by_pair[pair]
            if df is None or df.empty:
                continue
            coin = str(df["hl_coin"].iloc[-1]) if "hl_coin" in df.columns else pair
            st = self._get(pair, coin)
            for bar in self._df_to_closed_bars(df, st, max_bars=max_bars):
                by_ts.setdefault(bar.ts_ms, []).append((pair, st, bar))

        out: dict[str, list[BarEvaluation]] = {}
        for ts_ms in sorted(by_ts.keys()):
            items = sorted(by_ts[ts_ms], key=lambda x: (0 if x[0] == UBTC_PAIR else 1, x[0]))
            snaps = [self._advance_pair_indicators(pair, st, bar) for pair, st, bar in items]
            for ev in self._evaluate_ts_group(snaps):
                out.setdefault(ev.pair, []).append(ev)
        return out

    def _park_cur(self, st: _PairHourlyState) -> None:
        if st.cur_h_ms is None:
            return
        cur_ts = st.cur_h_ms
        min_cnt = st.cur_min_count
        ex_conf = st.cur_exchange_confirmed
        has_coverage = ex_conf or (min_cnt >= self.min_bar_minutes)
        bar = _ClosedBar(
            ts_ms=cur_ts, open=st.cur_o, high=st.cur_hi, low=st.cur_lo, close=st.cur_c,
            vol_usd=st.cur_vol_usd, n_trades=st.cur_n_trades,
            n_minutes=min_cnt, exchange_confirmed=ex_conf,
        )
        st.cur_h_ms = None
        st.cur_min_count = 0
        st.cur_exchange_confirmed = False
        if st.last_bar_ts_ms is not None and cur_ts <= st.last_bar_ts_ms:
            return
        # Official exchange-confirmed WS candle already queued for this bucket supersedes partial 1m aggregation.
        if any(b.ts_ms == cur_ts and b.exchange_confirmed for b in st.pending_closed):
            return
        if not has_coverage:
            self.dropped_partial_bars += 1
            log.warning(
                "hl_spot_mr dropping partial %s bar for %s ts=%d (%d/%d 1m bars, unconfirmed)",
                self.timeframe, st.hl_coin, cur_ts, min_cnt, self.min_bar_minutes,
            )
            return
        if st.last_bar_ts_ms is None or bar.ts_ms > st.last_bar_ts_ms:
            if not st.pending_closed or bar.ts_ms > st.pending_closed[-1].ts_ms:
                st.pending_closed.append(bar)

    def _fold_active_minute(self, st: _PairHourlyState) -> None:
        if st.min_ts_ms < 0:
            return
        m_b_ms = (st.min_ts_ms // self.iv_ms) * self.iv_ms
        if st.cur_h_ms is not None and m_b_ms > st.cur_h_ms:
            self._park_cur(st)
        if st.cur_h_ms is None:
            st.cur_h_ms = m_b_ms
            st.cur_o = st.min_o
            st.cur_hi = st.min_hi
            st.cur_lo = st.min_lo
            st.cur_c = st.min_c
            st.cur_vol_usd = st.min_vol_usd
            st.cur_n_trades = st.min_n_trades
            st.cur_min_count = 1
            st.cur_exchange_confirmed = bool(st.min_exchange_confirmed)
        elif m_b_ms == st.cur_h_ms:
            st.cur_hi = max(st.cur_hi, st.min_hi)
            st.cur_lo = min(st.cur_lo, st.min_lo)
            st.cur_c = st.min_c
            st.cur_vol_usd += st.min_vol_usd
            st.cur_n_trades += st.min_n_trades
            st.cur_min_count += 1
            st.cur_exchange_confirmed = st.cur_exchange_confirmed or bool(st.min_exchange_confirmed)
        st.last_folded_min_ts_ms = max(st.last_folded_min_ts_ms, st.min_ts_ms)
        st.min_ts_ms = -1
        st.min_exchange_confirmed = False

    def push_official_closed_bar(
        self,
        pair: str,
        hl_coin: str,
        ts_ms: int,
        *,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        vol_usd: float,
        n_trades: int = 0,
    ) -> bool:
        """Accept an official exchange-confirmed closed ``self.timeframe`` candle into ``pending_closed``.

        Callers MUST only invoke this once bucket ``ts_ms`` is confirmed closed on the exchange (e.g.
        when a strictly newer bucket arrives on the same continuous WS session, or from REST
        ``candleSnapshot``). Never pass unclosed forming WS ``candle`` ticks directly here.
        """
        if not all(math.isfinite(x) for x in (open_px, high_px, low_px, close_px, vol_usd)):
            return False
        if not (open_px > 0.0 and high_px > 0.0 and low_px > 0.0 and close_px > 0.0 and high_px >= low_px):
            return False
        if high_px + 1e-12 < max(open_px, close_px) or low_px - 1e-12 > min(open_px, close_px):
            return False
        ts_i = int(ts_ms)
        if (ts_i % self.iv_ms) != 0:
            return False
        st = self._get(pair, hl_coin)
        if st.last_bar_ts_ms is not None and ts_i <= st.last_bar_ts_ms:
            return False
        # Fold/park any strictly older 1m bucket first, then supersede only this exact closed bucket.
        if st.min_ts_ms >= 0:
            min_b_ms = (st.min_ts_ms // self.iv_ms) * self.iv_ms
            if min_b_ms < ts_i:
                self._fold_active_minute(st)
            elif min_b_ms == ts_i:
                st.last_folded_min_ts_ms = max(st.last_folded_min_ts_ms, st.min_ts_ms)
                st.min_ts_ms = -1
                st.min_exchange_confirmed = False
        if st.cur_h_ms is not None:
            if st.cur_h_ms < ts_i:
                self._park_cur(st)
            elif st.cur_h_ms == ts_i:
                st.cur_h_ms = None
                st.cur_min_count = 0
                st.cur_exchange_confirmed = False
        st.last_folded_min_ts_ms = max(st.last_folded_min_ts_ms, ts_i + self.iv_ms - 60_000)
        bar = _ClosedBar(
            ts_ms=ts_i,
            open=float(open_px),
            high=float(high_px),
            low=float(low_px),
            close=float(close_px),
            vol_usd=max(0.0, float(vol_usd)),
            n_trades=max(0, int(n_trades)),
            n_minutes=self.min_bar_minutes,
            exchange_confirmed=True,
        )
        for idx, existing in enumerate(st.pending_closed):
            if existing.ts_ms == ts_i:
                st.pending_closed[idx] = bar
                return True
        if not st.pending_closed or ts_i > st.pending_closed[-1].ts_ms:
            st.pending_closed.append(bar)
            return True
        merged = list(st.pending_closed)
        merged.append(bar)
        merged.sort(key=lambda b: b.ts_ms)
        st.pending_closed = deque(merged)
        return True

    def update_minute(
        self,
        pair: str,
        hl_coin: str,
        ts_ms: int,
        *,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        vol_usd: float,
        n_trades: int = 0,
        exchange_confirmed: bool = False,
    ) -> BarEvaluation | None:
        """Feed one 1m candle tick (progressive updates for the same minute overwrite cleanly).

        Completed UTC-aligned buckets require ``>= self.min_bar_minutes`` distinct 1m bars (or
        ``exchange_confirmed=True``) before parking in ``pending_closed`` and emitting strictly via
        ``finalize_due(now_s, grace_s=...)`` so ``UBTC/USDC`` and cross-sectional Top-K / ``rs_rank`` stay aligned.
        """
        if not all(math.isfinite(x) for x in (open_px, high_px, low_px, close_px, vol_usd)):
            return None
        if not (open_px > 0.0 and high_px > 0.0 and low_px > 0.0 and close_px > 0.0 and high_px >= low_px):
            return None
        if high_px + 1e-12 < max(open_px, close_px) or low_px - 1e-12 > min(open_px, close_px):
            return None
        st = self._get(pair, hl_coin)
        ts_i = int(ts_ms)
        if ts_i <= st.last_folded_min_ts_ms:
            return None
        b_ms = (ts_i // self.iv_ms) * self.iv_ms
        if st.last_bar_ts_ms is not None and b_ms <= st.last_bar_ts_ms:
            return None
        if st.min_ts_ms >= 0 and ts_i < st.min_ts_ms:
            return None

        if st.min_ts_ms >= 0 and ts_i == st.min_ts_ms:
            # Progressive update for the active forming 1m candle — overwrite, never double-count
            st.min_o = float(open_px)
            st.min_hi = float(high_px)
            st.min_lo = float(low_px)
            st.min_c = float(close_px)
            st.min_vol_usd = max(0.0, float(vol_usd))
            st.min_n_trades = max(0, int(n_trades))
            st.min_exchange_confirmed = st.min_exchange_confirmed or bool(exchange_confirmed)
            return None

        # Advancing to a strictly newer minute: fold prior forming minute, then park closed bucket if rolling
        if st.min_ts_ms >= 0:
            self._fold_active_minute(st)
        if st.cur_h_ms is not None and b_ms > st.cur_h_ms:
            self._park_cur(st)

        st.min_ts_ms = ts_i
        st.min_o = float(open_px)
        st.min_hi = float(high_px)
        st.min_lo = float(low_px)
        st.min_c = float(close_px)
        st.min_vol_usd = max(0.0, float(vol_usd))
        st.min_n_trades = max(0, int(n_trades))
        st.min_exchange_confirmed = bool(exchange_confirmed)
        return None

    def finalize_due(self, now_s: float, *, grace_s: float = 0.0) -> list[BarEvaluation]:
        """Finalize every closed ``self.tf`` bar whose ``bar_end_ms <= now_s - grace_s`` in ``(ts_ms, UBTC-first, pair)`` order."""
        eff_now_ms = int((float(now_s) - max(0.0, float(grace_s))) * 1000.0)
        iv_ms = self.iv_ms
        bound_b_ms = (eff_now_ms // iv_ms) * iv_ms

        due_by_ts: dict[int, list[tuple[str, _PairHourlyState, _ClosedBar]]] = {}
        for pair, st in self._pairs.items():
            if st.min_ts_ms >= 0 and (st.min_ts_ms // iv_ms) * iv_ms < bound_b_ms:
                self._fold_active_minute(st)
            if st.cur_h_ms is not None and (st.cur_h_ms + iv_ms) <= bound_b_ms:
                self._park_cur(st)
            while st.pending_closed and (st.pending_closed[0].ts_ms + iv_ms) <= bound_b_ms:
                bar = st.pending_closed.popleft()
                if st.last_bar_ts_ms is not None and bar.ts_ms <= st.last_bar_ts_ms:
                    continue
                due_by_ts.setdefault(bar.ts_ms, []).append((pair, st, bar))

        out: list[BarEvaluation] = []
        for ts_ms in sorted(due_by_ts.keys()):
            items = sorted(due_by_ts[ts_ms], key=lambda x: (0 if x[0] == UBTC_PAIR else 1, x[0]))
            snaps = [self._advance_pair_indicators(pair, st, bar) for pair, st, bar in items]
            out.extend(self._evaluate_ts_group(snaps))
        return out


# ---------------------------------------------------------------- parquet loading & resampling
def _load_interval_parquet(
    interval: str,
    history_dir: Path | None = None,
    *,
    compute_atr: bool = True,
) -> dict[str, pd.DataFrame]:
    tf = get_timeframe_spec(interval)
    root = Path(history_dir) if history_dir is not None else (config.DATA_DIR / "hl_spot_history" / "v1")
    iv_dir = root / interval
    if not iv_dir.exists():
        log.warning("hl_spot_mr parquet directory does not exist: %s", iv_dir)
        return {}
    out: dict[str, pd.DataFrame] = {}
    for fp in sorted(iv_dir.glob("*.parquet")):
        try:
            df = pd.read_parquet(fp)
        except Exception as e:
            log.warning("hl_spot_mr skipping unreadable %s parquet %s: %s", interval, fp, e)
            continue
        missing = [col for col in REQUIRED_BAR_COLS if col not in df.columns]
        if missing:
            log.warning("hl_spot_mr skipping %s missing columns %s", fp, missing)
            continue
        if df.empty:
            continue
        work = df[list(REQUIRED_BAR_COLS)].copy()
        work["ts_ms"] = pd.to_numeric(work["ts_ms"], errors="coerce")
        for col in ("open", "high", "low", "close", "volume"):
            work[col] = pd.to_numeric(work[col], errors="coerce")
        work["n_trades"] = pd.to_numeric(work["n_trades"], errors="coerce").fillna(0).astype(np.int64)
        work = work.dropna(subset=["ts_ms", "open", "high", "low", "close", "volume"])
        if work.empty:
            continue
        work["ts_ms"] = work["ts_ms"].astype(np.int64)
        o_a = work["open"].to_numpy(dtype=np.float64)
        h_a = work["high"].to_numpy(dtype=np.float64)
        l_a = work["low"].to_numpy(dtype=np.float64)
        c_a = work["close"].to_numpy(dtype=np.float64)
        v_a = work["volume"].to_numpy(dtype=np.float64)
        ts_a = work["ts_ms"].to_numpy(dtype=np.int64)
        valid = (
            np.isfinite(o_a) & np.isfinite(h_a) & np.isfinite(l_a) & np.isfinite(c_a) & np.isfinite(v_a)
            & (o_a > 0.0) & (h_a > 0.0) & (l_a > 0.0) & (c_a > 0.0) & (v_a >= 0.0)
            & (h_a >= np.maximum(o_a, c_a) - 1e-12)
            & (l_a <= np.minimum(o_a, c_a) + 1e-12)
            & (h_a >= l_a)
            & ((ts_a % tf.iv_ms) == 0)
        )
        work = work.loc[valid].copy()
        if work.empty:
            continue
        work = work.sort_values("ts_ms", kind="mergesort").drop_duplicates(subset=["ts_ms"], keep="last").reset_index(drop=True)
        work["vol_usd"] = work["volume"].astype(np.float64) * work["close"].astype(np.float64)
        if compute_atr:
            work["atr14_pct"] = atr14_pct_series(work["high"], work["low"], work["close"], period=14)
        pair = str(work["pair"].iloc[-1])
        if pair in out:
            log.warning("hl_spot_mr skipping duplicate %s parquet for pair %s: %s", interval, pair, fp)
            continue
        out[pair] = work
    return out


def resample_from_1h(bars_1h: dict[str, pd.DataFrame], timeframe: str) -> dict[str, pd.DataFrame]:
    """Strictly causal UTC-aligned resampling from ``1h`` keeping complete contiguous buckets only."""
    if timeframe == "1h":
        return dict(bars_1h)
    if timeframe not in ("4h", "1d"):
        raise ValueError(f"resample_from_1h supports '1h', '4h', '1d'; got {timeframe!r}")
    tf = get_timeframe_spec(timeframe)
    bucket_ms = tf.iv_ms
    expected_bars = bucket_ms // HOUR_MS
    out: dict[str, pd.DataFrame] = {}
    for pair, df in bars_1h.items():
        if df is None or df.empty:
            continue
        work = df.sort_values("ts_ms", kind="mergesort").drop_duplicates(subset=["ts_ms"], keep="last")
        ts_a = work["ts_ms"].to_numpy(dtype=np.int64)
        b_id = (ts_a // bucket_ms) * bucket_ms
        o_a = work["open"].to_numpy(dtype=np.float64)
        h_a = work["high"].to_numpy(dtype=np.float64)
        l_a = work["low"].to_numpy(dtype=np.float64)
        c_a = work["close"].to_numpy(dtype=np.float64)
        v_a = work["volume"].to_numpy(dtype=np.float64)
        vu_a = work["vol_usd"].to_numpy(dtype=np.float64) if "vol_usd" in work.columns else (v_a * c_a)
        nt_a = work["n_trades"].to_numpy(dtype=np.int64)
        hl_coin = str(work["hl_coin"].iloc[-1]) if "hl_coin" in work.columns else pair

        rows: list[dict[str, Any]] = []
        n = len(ts_a)
        i = 0
        while i < n:
            cur_b = int(b_id[i])
            j = i
            while j < n and int(b_id[j]) == cur_b:
                j += 1
            if (j - i) == expected_bars and all(int(ts_a[i + k]) == cur_b + k * HOUR_MS for k in range(expected_bars)):
                rows.append({
                    "ts_ms": cur_b,
                    "pair": pair,
                    "hl_coin": hl_coin,
                    "open": float(o_a[i]),
                    "high": float(np.max(h_a[i:j])),
                    "low": float(np.min(l_a[i:j])),
                    "close": float(c_a[j - 1]),
                    "volume": float(np.sum(v_a[i:j])),
                    "vol_usd": float(np.sum(vu_a[i:j])),
                    "n_trades": int(np.sum(nt_a[i:j])),
                })
            i = j
        if not rows:
            continue
        res = pd.DataFrame(rows)
        res["atr14_pct"] = atr14_pct_series(res["high"], res["low"], res["close"], period=14)
        out[pair] = res
    return out


def resample_4h_from_1h(bars_1h: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Strictly causal UTC 00/04/08/12/16/20 4h resampling keeping complete 4-bar buckets only."""
    return resample_from_1h(bars_1h, "4h")


def load_hourly_parquet(history_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load, validate, deduplicate, and precompute ``vol_usd``/``atr14_pct`` for ``1h/*.parquet``."""
    return _load_interval_parquet("1h", history_dir=history_dir, compute_atr=True)


def load_15m_parquet(history_dir: Path | None = None, *, compute_atr: bool = False) -> dict[str, pd.DataFrame]:
    """Load, validate, and deduplicate ``15m/*.parquet`` (skips unused ``atr14_pct`` by default for crosscheck)."""
    return _load_interval_parquet("15m", history_dir=history_dir, compute_atr=compute_atr)


def load_4h_parquet(history_dir: Path | None = None, *, bars_1h: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """Load ``4h/*.parquet`` and fill any missing pairs by causally resampling complete 4-bar buckets from ``1h``."""
    direct = _load_interval_parquet("4h", history_dir=history_dir, compute_atr=True)
    if bars_1h is not None:
        src = bars_1h
    elif not direct:
        src = load_hourly_parquet(history_dir=history_dir)
    else:
        root = Path(history_dir) if history_dir is not None else (config.DATA_DIR / "hl_spot_history" / "v1")
        src = load_hourly_parquet(history_dir=history_dir) if (root / "1h").exists() else {}
    if not direct:
        return resample_4h_from_1h(src)
    missing = {p: df for p, df in src.items() if p not in direct}
    if missing:
        filled = resample_4h_from_1h(missing)
        out = dict(direct)
        out.update(filled)
        return out
    return direct


def load_daily_parquet(history_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load, validate, deduplicate, and precompute ``vol_usd``/``atr14_pct`` for ``1d/*.parquet``."""
    return _load_interval_parquet("1d", history_dir=history_dir, compute_atr=True)


# ---------------------------------------------------------------- batch signal generation
def _build_ubtc_close_map(bars_by_pair: dict[str, pd.DataFrame]) -> dict[int, float]:
    df = bars_by_pair.get(UBTC_PAIR)
    if df is None or df.empty:
        return {}
    ts_a = df["ts_ms"].to_numpy(dtype=np.int64)
    c_a = df["close"].to_numpy(dtype=np.float64)
    return {int(ts_a[i]): float(c_a[i]) for i in range(len(ts_a)) if math.isfinite(c_a[i]) and c_a[i] > 0.0}


def _rolling_liquidity(
    ts_a: np.ndarray,
    vol_usd_a: np.ndarray,
    n_trades_a: np.ndarray,
    tf: TimeframeSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal trailing 24h and 7d USD volume, effective 1h volume, active bar count, and 24h trades."""
    n = len(ts_a)
    vol24 = np.zeros(n, dtype=np.float64)
    vol7d = np.zeros(n, dtype=np.float64)
    eff1h = np.zeros(n, dtype=np.float64)
    active24 = np.zeros(n, dtype=np.int64)
    trades24 = np.zeros(n, dtype=np.int64)
    bpd_i = max(1, int(round(tf.bars_per_day)))
    win24_ms = (bpd_i - 1) * tf.iv_ms
    win7d_ms = (7 * bpd_i - 1) * tf.iv_ms
    norm_1h = tf.bars_per_day / 24.0
    lo24 = 0
    lo7d = 0
    for i in range(n):
        t_i = int(ts_a[i])
        cut24 = t_i - win24_ms
        while lo24 < i and int(ts_a[lo24]) < cut24:
            lo24 += 1
        cut7d = t_i - win7d_ms
        while lo7d < i and int(ts_a[lo7d]) < cut7d:
            lo7d += 1
        wv24 = vol_usd_a[lo24:i + 1]
        v24 = float(np.sum(wv24))
        vol24[i] = v24
        vol7d[i] = float(np.sum(vol_usd_a[lo7d:i + 1]))
        pos_v = wv24[wv24 > 0.0]
        active24[i] = int(len(pos_v))
        med_active_1h = (float(np.median(pos_v)) * norm_1h) if len(pos_v) else 0.0
        eff1h[i] = max(med_active_1h, v24 / 24.0)
        trades24[i] = int(np.sum(n_trades_a[lo24:i + 1]))
    return vol24, vol7d, eff1h, active24, trades24


def generate_signals(
    bars_by_pair: dict[str, pd.DataFrame],
    *,
    timeframe: str = "1h",
    order_usd: float = 165.0,
    fee_hurdle_mult: float | None = None,
    min_vol24_usd: float | None = None,
    min_trades24: int | None = None,
    min_active_h24: int | None = None,
    top_n: int | None = None,
    friction_mult: float = 1.0,
    maker: bool = False,
) -> tuple[list[dict], dict]:
    """Generate strictly causal Top-K major-filtered, hurdle-gated signals for all 6 strategies."""
    tf = get_timeframe_spec(timeframe)
    mult = float(config.HL_SPOT_MR_FEE_HURDLE_MULT) if fee_hurdle_mult is None else float(fee_hurdle_mult)
    min_v24 = float(config.HL_SPOT_MR_MIN_VOL24_USD) if min_vol24_usd is None else float(min_vol24_usd)
    min_tr = int(config.HL_SPOT_MR_MIN_TRADES24) if min_trades24 is None else int(min_trades24)
    min_act_cfg = int(config.HL_SPOT_MR_MIN_ACTIVE_H24) if min_active_h24 is None else int(min_active_h24)
    min_act_bars = _scaled_min_active_bars(min_act_cfg, tf)
    k_top = int(config.HL_SPOT_MR_TOP_N) if top_n is None else max(1, int(top_n))

    ubtc_map = _build_ubtc_close_map(bars_by_pair)
    ubtc_sma_map: dict[int, float] = {}
    if UBTC_PAIR in bars_by_pair and not bars_by_pair[UBTC_PAIR].empty:
        udf = bars_by_pair[UBTC_PAIR]
        uts = udf["ts_ms"].to_numpy(dtype=np.int64)
        uc = pd.Series(udf["close"].to_numpy(dtype=np.float64), dtype=np.float64)
        usma = uc.rolling(tf.ubtc_trend_sma, min_periods=tf.ubtc_trend_sma).mean().to_numpy(dtype=np.float64)
        ubtc_sma_map = {int(uts[i]): float(usma[i]) for i in range(len(uts)) if math.isfinite(usma[i])}

    skipped_static: list[str] = []
    skipped_short: list[str] = []
    per_pair: dict[str, dict[str, Any]] = {}
    # For causal Top-K and RS rank at each timestamp
    elig_candidates_by_ts: dict[int, list[tuple[str, float, float, float, float]]] = {}

    for pair in sorted(bars_by_pair.keys()):
        df = bars_by_pair[pair]
        if df.empty:
            continue
        excl_static, _why = is_excluded_pair(pair, None)
        if excl_static:
            skipped_static.append(pair)
            continue
        n = len(df)
        if n < tf.min_hist_bars:
            skipped_short.append(pair)
            continue

        ts_a = df["ts_ms"].to_numpy(dtype=np.int64)
        hl_coin = str(df["hl_coin"].iloc[-1])
        h_a = df["high"].to_numpy(dtype=np.float64)
        c_np = df["close"].to_numpy(dtype=np.float64)
        vol_usd_a = df["vol_usd"].to_numpy(dtype=np.float64) if "vol_usd" in df.columns else (df["volume"].to_numpy(dtype=np.float64) * c_np)
        n_tr_a = df["n_trades"].to_numpy(dtype=np.int64)
        atr_pct_a = (
            df["atr14_pct"].to_numpy(dtype=np.float64)
            if "atr14_pct" in df.columns
            else atr14_pct_series(df["high"], df["low"], df["close"], period=14).to_numpy(dtype=np.float64)
        )

        vol24_a, vol7d_a, eff1h_a, act24_a, tr24_a = _rolling_liquidity(ts_a, vol_usd_a, n_tr_a, tf)

        c_s = pd.Series(c_np, dtype=np.float64)
        sma5 = c_s.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
        sma10 = c_s.rolling(10, min_periods=10).mean().to_numpy(dtype=np.float64)
        sma20 = c_s.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
        std20 = c_s.rolling(20, min_periods=20).std(ddof=0).to_numpy(dtype=np.float64)
        ema12 = c_s.ewm(span=12, min_periods=12, adjust=False).mean().to_numpy(dtype=np.float64)
        ema20 = c_s.ewm(span=20, min_periods=20, adjust=False).mean().to_numpy(dtype=np.float64)
        ema36 = c_s.ewm(span=36, min_periods=36, adjust=False).mean().to_numpy(dtype=np.float64)
        ema50 = c_s.ewm(span=50, min_periods=50, adjust=False).mean().to_numpy(dtype=np.float64)
        rsi2 = rsi_wilder_series(c_s, period=2).to_numpy(dtype=np.float64)
        donchian_hi20 = pd.Series(h_a, dtype=np.float64).shift(1).rolling(20, min_periods=20).max().to_numpy(dtype=np.float64)
        vol_sma20 = pd.Series(vol_usd_a, dtype=np.float64).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)

        pair_close_map = {int(ts_a[i]): float(c_np[i]) for i in range(n) if math.isfinite(c_np[i]) and c_np[i] > 0.0}
        pair_r1 = np.full(n, np.nan, dtype=np.float64)
        pair_r4 = np.full(n, np.nan, dtype=np.float64)
        ubtc_r4 = np.full(n, np.nan, dtype=np.float64)
        ubtc_r6 = np.full(n, np.nan, dtype=np.float64)
        rel_r1 = np.full(n, np.nan, dtype=np.float64)
        ret_mom = np.full(n, np.nan, dtype=np.float64)
        is_ubtc = (pair == UBTC_PAIR)
        bars_6h = max(1, int(round(6.0 * tf.bars_per_day / 24.0)))

        for i in range(n):
            t_ms = int(ts_a[i])
            c_i = c_np[i]
            p_1 = pair_close_map.get(t_ms - tf.iv_ms)
            if p_1 is not None and p_1 > 0.0:
                pair_r1[i] = c_i / p_1 - 1.0
            p_m = pair_close_map.get(t_ms - tf.mom_lookback * tf.iv_ms)
            if p_m is not None and p_m > 0.0:
                ret_mom[i] = c_i / p_m - 1.0
            u_now = ubtc_map.get(t_ms)
            u_4 = ubtc_map.get(t_ms - 4 * tf.iv_ms)
            if u_now is not None and u_4 is not None and u_4 > 0.0 and all(
                (t_ms - k * tf.iv_ms) in ubtc_map for k in range(1, 4)
            ):
                ubtc_r4[i] = u_now / u_4 - 1.0
            u_6 = ubtc_map.get(t_ms - bars_6h * tf.iv_ms)
            if u_now is not None and u_6 is not None and u_6 > 0.0 and all(
                (t_ms - k * tf.iv_ms) in ubtc_map for k in range(1, bars_6h)
            ):
                ubtc_r6[i] = u_now / u_6 - 1.0
            if not is_ubtc:
                u_1 = ubtc_map.get(t_ms - tf.iv_ms)
                if math.isfinite(pair_r1[i]) and u_now is not None and u_1 is not None and u_1 > 0.0:
                    rel_r1[i] = pair_r1[i] - (u_now / u_1 - 1.0)
                p_4 = pair_close_map.get(t_ms - 4 * tf.iv_ms)
                if p_4 is not None and p_4 > 0.0 and all(
                    (t_ms - k * tf.iv_ms) in pair_close_map for k in range(1, 4)
                ):
                    pair_r4[i] = c_i / p_4 - 1.0

        rel_std20_raw = pd.Series(rel_r1, dtype=np.float64).rolling(20, min_periods=20).std(ddof=0).to_numpy(dtype=np.float64)
        rel_std20 = np.where(np.isfinite(rel_std20_raw), np.maximum(rel_std20_raw, 0.005), np.nan)
        min_vol_p = max(5, tf.mom_lookback // 2)
        vol_mom = pd.Series(pair_r1, dtype=np.float64).rolling(tf.mom_lookback, min_periods=min_vol_p).std(ddof=0).to_numpy(dtype=np.float64)
        vol_floor = 0.01 / math.sqrt(tf.bars_per_day)
        mom_score = np.where(
            np.isfinite(ret_mom) & (ret_mom > 0.0) & np.isfinite(vol_mom),
            ret_mom / np.maximum(vol_mom, vol_floor),
            np.nan,
        )

        # Strictly causal base eligibility + trailing-168-bar peg guard
        base_elig = (
            np.isfinite(c_np) & (c_np > 0.0)
            & (vol_usd_a > 0.0)
            & (vol24_a >= min_v24)
            & (act24_a >= min_act_bars)
            & (tr24_a >= min_tr)
        )
        base_elig[:tf.min_hist_bars - 1] = False
        base_elig[-1:] = False

        peg_flag = np.zeros(n, dtype=bool)
        for i in np.flatnonzero(base_elig):
            i_int = int(i)
            win_c = c_np[max(0, i_int - 167):i_int + 1]
            is_peg, _r = is_excluded_pair(pair, win_c)
            if is_peg:
                peg_flag[i_int] = True
                base_elig[i_int] = False
                continue
            t_ms = int(ts_a[i_int])
            elig_candidates_by_ts.setdefault(t_ms, []).append(
                (pair, float(vol7d_a[i_int]), float(vol24_a[i_int]), float(ret_mom[i_int]), float(mom_score[i_int]))
            )

        per_pair[pair] = {
            "pair": pair, "hl_coin": hl_coin, "n": n, "ts": ts_a, "close": c_np,
            "vol_usd": vol_usd_a, "atr14_pct": atr_pct_a,
            "vol24": vol24_a, "vol7d": vol7d_a, "eff1h": eff1h_a,
            "sma5": sma5, "sma10": sma10, "sma20": sma20, "std20": std20,
            "ema12": ema12, "ema20": ema20, "ema36": ema36, "ema50": ema50,
            "rsi2": rsi2, "donchian_hi20": donchian_hi20, "vol_sma20": vol_sma20,
            "pair_r4": pair_r4, "ubtc_r4": ubtc_r4, "ubtc_r6": ubtc_r6,
            "rel_std20": rel_std20, "ret_mom": ret_mom, "mom_score": mom_score,
            "base_elig": base_elig, "is_ubtc": is_ubtc,
        }

    # Build causal point-in-time Top-K, rs_rank, and xs_momentum_top rebalance picks
    eligible_topk_by_ts: dict[int, set[str]] = {}
    rs_rank_by_ts: dict[int, dict[str, float]] = {}
    xs_top3_by_ts: dict[int, set[str]] = {}
    rebal_period_ms = tf.rebal_bars * tf.iv_ms

    for t_ms, cands in elig_candidates_by_ts.items():
        by_canon: dict[str, tuple[str, float, float, float, float]] = {}
        for row in cands:
            p, v7, v24, _rm, _ms = row
            cu = canonical_underlying(p)
            prev = by_canon.get(cu)
            if prev is None or (-v7, -v24, p) < (-prev[1], -prev[2], prev[0]):
                by_canon[cu] = row
        ranked = sorted(by_canon.values(), key=lambda r: (-r[1], -r[2], r[0]))
        topk_rows = ranked[:k_top]
        eligible_topk_by_ts[t_ms] = {r[0] for r in topk_rows}
        rs_rank_by_ts[t_ms] = _cross_sectional_ranks({r[0]: r[3] for r in topk_rows if math.isfinite(r[3])})
        if (t_ms % rebal_period_ms) == 0:
            u_c = ubtc_map.get(t_ms)
            u_s = ubtc_sma_map.get(t_ms)
            if u_c is not None and u_s is not None and u_c > u_s:
                mc = [r for r in topk_rows if math.isfinite(r[4]) and math.isfinite(r[3]) and r[3] > 0.0]
                mc.sort(key=lambda r: (-r[4], -r[2], r[0]))
                xs_top3_by_ts[t_ms] = {r[0] for r in mc[:3]}

    sigs: list[dict] = []
    counts_by_strat: dict[str, int] = {name: 0 for name in STRAT_SPECS}

    for pair, pdata in sorted(per_pair.items()):
        base_elig = pdata["base_elig"]
        if not base_elig.any():
            continue
        n = pdata["n"]
        ts_a = pdata["ts"]
        c_np = pdata["close"]
        hl_coin = pdata["hl_coin"]
        vol_usd_a = pdata["vol_usd"]
        atr_pct_a = pdata["atr14_pct"]
        vol24_a = pdata["vol24"]
        eff1h_a = pdata["eff1h"]
        is_ubtc = pdata["is_ubtc"]

        # Timestamp-level membership in Top-K and causal RS rank
        topk_mask = np.zeros(n, dtype=bool)
        rs_rank_a = np.full(n, np.nan, dtype=np.float64)
        top3_mask = np.zeros(n, dtype=bool)
        rebal_mask = (ts_a % rebal_period_ms) == 0
        for i in np.flatnonzero(base_elig):
            i_int = int(i)
            t_ms = int(ts_a[i_int])
            tk = eligible_topk_by_ts.get(t_ms)
            if tk is not None and pair in tk:
                topk_mask[i_int] = True
                rm = rs_rank_by_ts.get(t_ms)
                if rm is not None and pair in rm:
                    rs_rank_a[i_int] = rm[pair]
                t3 = xs_top3_by_ts.get(t_ms)
                if t3 is not None and pair in t3:
                    top3_mask[i_int] = True

        if not topk_mask.any():
            continue

        for sname, sp in STRAT_SPECS.items():
            if sp.kind == "mom":
                if sname == "ts_momentum":
                    en_b = (
                        np.nan_to_num(c_np > pdata["donchian_hi20"], nan=False).astype(bool)
                        & np.nan_to_num(pdata["ema12"] > pdata["ema36"], nan=False).astype(bool)
                        & np.nan_to_num(pdata["vol_sma20"] > 0.0, nan=False).astype(bool)
                        & np.nan_to_num(vol_usd_a >= (sp.vol_mult or 1.2) * pdata["vol_sma20"], nan=False).astype(bool)
                    )
                    max_hold_bars = sp.max_hold_bars
                else:
                    en_b = rebal_mask & top3_mask
                    max_hold_bars = tf.rebal_bars * 4
                tgt_arr = np.full(n, np.nan, dtype=np.float64)
            else:
                tgt_arr = pdata["sma5"] if sp.target_kind == "sma5" else (pdata["sma10"] if sp.target_kind == "sma10" else pdata["sma20"])
                en_b = np.ones(n, dtype=bool)
                if sp.ema_fast == 20 and sp.ema_slow == 50:
                    en_b &= np.nan_to_num(pdata["ema20"] > pdata["ema50"], nan=False).astype(bool)
                if sp.require_mom_pos:
                    en_b &= np.nan_to_num(pdata["ret_mom"] > 0.0, nan=False).astype(bool)
                if sp.rs_rank_ge is not None:
                    en_b &= np.nan_to_num(rs_rank_a >= sp.rs_rank_ge, nan=False).astype(bool)
                if sp.ubtc_crash_guard:
                    en_b &= np.nan_to_num(pdata["ubtc_r4"] > tf.ubtc_crash_4b, nan=False).astype(bool)
                if sp.bb_k_or is not None and sp.rsi_lt is not None:
                    en_b &= (
                        np.nan_to_num(pdata["rsi2"] < sp.rsi_lt, nan=False).astype(bool)
                        | np.nan_to_num(c_np < pdata["sma20"] - sp.bb_k_or * pdata["std20"], nan=False).astype(bool)
                    )
                else:
                    if sp.rsi_lt is not None:
                        en_b &= np.nan_to_num(pdata["rsi2"] < sp.rsi_lt, nan=False).astype(bool)
                    if sp.bb_k is not None:
                        en_b &= np.nan_to_num(c_np < pdata["sma20"] - sp.bb_k * pdata["std20"], nan=False).astype(bool)
                if sp.rel_z_lt is not None:
                    if is_ubtc:
                        en_b[:] = False
                    else:
                        z_rel = (pdata["pair_r4"] - pdata["ubtc_r4"]) / (2.0 * pdata["rel_std20"])
                        en_b &= np.nan_to_num(z_rel < sp.rel_z_lt, nan=False).astype(bool)
                max_hold_bars = sp.max_hold_bars

            en_mask = topk_mask & en_b
            if not en_mask.any():
                continue

            for t in np.flatnonzero(en_mask):
                t_i = int(t)
                min_bars_req = tf.min_hist_bars if sname == "xs_momentum_top" else sp.min_bars
                if t_i + 1 < min_bars_req:
                    continue
                t_en = t_i + 1
                if t_en >= n or (int(ts_a[t_en]) - int(ts_a[t_i])) > tf.iv_ms + 60_000:
                    continue
                sig_px = float(c_np[t_i])
                if not math.isfinite(sig_px) or sig_px <= 0.0:
                    continue
                atr_t = float(atr_pct_a[t_i]) if math.isfinite(atr_pct_a[t_i]) else float("nan")
                rt = rt_est_frac(
                    float(vol24_a[t_i]), float(eff1h_a[t_i]), atr_t, order_usd,
                    maker=maker, friction_mult=friction_mult, bars_per_day=tf.bars_per_day,
                )
                if not math.isfinite(rt):
                    continue
                if sp.kind == "mom":
                    if not math.isfinite(atr_t) or atr_t < mult * rt:
                        continue
                    dist = atr_t
                    tgt = float("nan")
                else:
                    tgt = float(tgt_arr[t_i])
                    if not math.isfinite(tgt):
                        continue
                    dist = (tgt - sig_px) / sig_px
                    if dist < mult * rt:
                        continue
                edge_ratio = dist / max(rt, 1e-6)
                sig_ts_ms = int(ts_a[t_i])
                sig_end_ms = sig_ts_ms + tf.iv_ms
                day_str = datetime.fromtimestamp(sig_end_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                sigs.append({
                    "strat": sname,
                    "timeframe": timeframe,
                    "pair": pair,
                    "hl_coin": hl_coin,
                    "day": day_str,
                    "month": day_str[:7],
                    "sig_idx": t_i,
                    "sig_ts_ms": sig_ts_ms,
                    "sig_end_ms": sig_end_ms,
                    "max_hold_bars": max_hold_bars,
                    "dist": float(dist),
                    "rt_est": float(rt),
                    "edge_ratio": float(edge_ratio),
                    "target": float(tgt),
                    "atr14_pct": atr_t,
                    "vol24_usd": float(vol24_a[t_i]),
                    "eff_vol1h_usd": float(eff1h_a[t_i]),
                    "rs_rank": float(rs_rank_a[t_i]) if math.isfinite(rs_rank_a[t_i]) else float("nan"),
                    "ubtc_ret_6h": float(pdata["ubtc_r6"][t_i]) if math.isfinite(pdata["ubtc_r6"][t_i]) else float("nan"),
                })
                counts_by_strat[sname] += 1

    sigs.sort(key=lambda s: (s["strat"], s["pair"], s["sig_ts_ms"]))
    stats_out = {
        "timeframe": timeframe,
        "top_n": k_top,
        "min_vol24_usd": min_v24,
        "min_active_h24_bars": min_act_bars,
        "n_pairs_input": len(bars_by_pair),
        "n_pairs_skipped_stable": len(skipped_static),
        "skipped_stables": sorted(skipped_static),
        "n_pairs_skipped_short": len(skipped_short),
        "n_timestamps_with_topk": len(eligible_topk_by_ts),
        "has_ubtc": bool(ubtc_map),
        "n_signals": len(sigs),
        "counts_by_strat": counts_by_strat,
        "eligible_topk_by_ts": eligible_topk_by_ts,
        "xs_top3_by_ts": xs_top3_by_ts,
        "ubtc_sma_map": ubtc_sma_map,
        "ubtc_close_map": ubtc_map,
    }
    return sigs, stats_out


# ---------------------------------------------------------------- simulation
def _prepare_sim_arrays(
    bars_by_pair: dict[str, pd.DataFrame],
    tf: TimeframeSpec,
    *,
    xs_top3_by_ts: dict[int, set[str]] | None = None,
    ubtc_close_map: dict[int, float] | None = None,
    ubtc_sma_map: dict[int, float] | None = None,
) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    rebal_period_ms = tf.rebal_bars * tf.iv_ms
    u_cmap = ubtc_close_map if ubtc_close_map is not None else _build_ubtc_close_map(bars_by_pair)
    u_smap = ubtc_sma_map
    if u_smap is None:
        u_smap = {}
        udf = bars_by_pair.get(UBTC_PAIR)
        if udf is not None and not udf.empty:
            uts = udf["ts_ms"].to_numpy(dtype=np.int64)
            uc = pd.Series(udf["close"].to_numpy(dtype=np.float64), dtype=np.float64)
            usma = uc.rolling(tf.ubtc_trend_sma, min_periods=tf.ubtc_trend_sma).mean().to_numpy(dtype=np.float64)
            u_smap = {int(uts[i]): float(usma[i]) for i in range(len(uts)) if math.isfinite(usma[i])}

    for pair, df in bars_by_pair.items():
        if df.empty:
            continue
        ts_a = df["ts_ms"].to_numpy(dtype=np.int64)
        o_a = df["open"].to_numpy(dtype=np.float64)
        h_a = df["high"].to_numpy(dtype=np.float64)
        l_a = df["low"].to_numpy(dtype=np.float64)
        c_a = df["close"].to_numpy(dtype=np.float64)
        v_a = df["vol_usd"].to_numpy(dtype=np.float64) if "vol_usd" in df.columns else (df["volume"].to_numpy(dtype=np.float64) * c_a)
        nt_a = df["n_trades"].to_numpy(dtype=np.int64)
        atr_a = (
            df["atr14_pct"].to_numpy(dtype=np.float64)
            if "atr14_pct" in df.columns
            else atr14_pct_series(df["high"], df["low"], df["close"], period=14).to_numpy(dtype=np.float64)
        )
        vol24_a, _vol7d_a, eff1h_a, _act24, _tr24 = _rolling_liquidity(ts_a, v_a, nt_a, tf)
        c_s = pd.Series(c_a, dtype=np.float64)
        sma5 = c_s.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
        sma10 = c_s.rolling(10, min_periods=10).mean().to_numpy(dtype=np.float64)
        sma20 = c_s.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
        rsi2 = rsi_wilder_series(c_s, period=2).to_numpy(dtype=np.float64)

        ex_masks: dict[str, np.ndarray] = {}
        for sname, sp in STRAT_SPECS.items():
            if sp.target_kind == "rebal":
                m = np.zeros(len(ts_a), dtype=bool)
                if xs_top3_by_ts is not None:
                    for i in range(len(ts_a)):
                        t_ms = int(ts_a[i])
                        if (t_ms % rebal_period_ms) == 0:
                            if t_ms not in u_cmap:
                                continue
                            u_c = u_cmap.get(t_ms)
                            u_s = u_smap.get(t_ms)
                            u_ok = (u_c is not None and u_s is not None and u_c > u_s)
                            t3 = xs_top3_by_ts.get(t_ms)
                            if (not u_ok) or (t3 is None) or (pair not in t3):
                                m[i] = True
                ex_masks[sname] = m
            else:
                tgt = sma5 if sp.target_kind == "sma5" else (sma10 if sp.target_kind == "sma10" else sma20)
                if sp.exit_op == "gt":
                    m = c_a > tgt
                elif sp.exit_op == "ge":
                    m = c_a >= tgt
                elif sp.exit_op == "lt":
                    m = c_a < tgt
                else:
                    m = np.zeros(len(ts_a), dtype=bool)
                m = np.nan_to_num(m, nan=False).astype(bool)
                if sp.rsi_exit_gt is not None:
                    m |= np.nan_to_num(rsi2 > sp.rsi_exit_gt, nan=False).astype(bool)
                ex_masks[sname] = m

        cache[pair] = {
            "ts": ts_a, "open": o_a, "high": h_a, "low": l_a, "close": c_a,
            "atr": atr_a, "vol24": vol24_a, "eff1h": eff1h_a, "ex_masks": ex_masks,
        }
    return cache


def simulate_trades(
    bars_by_pair: dict[str, pd.DataFrame],
    sigs: list[dict],
    *,
    timeframe: str = "1h",
    stop_loss_frac: float = 0.0,
    order_usd: float = 165.0,
    friction_mult: float = 1.0,
    maker: bool = False,
    latency_bars: int = 0,
    sl_gap_penalty_bps: float | None = None,
    sl_cooldown_bars: int | None = None,
    btc_crash_guard_6h: float | None = None,
    max_exit_ts_ms: int | None = None,
    min_en_ts_ms: int | None = None,
    xs_top3_by_ts: dict[int, set[str]] | None = None,
    ubtc_close_map: dict[int, float] | None = None,
    ubtc_sma_map: dict[int, float] | None = None,
) -> list[dict]:
    """Causal bar-level execution simulator with post-slippage SL, post-SL cooldown, and strict windowing."""
    tf = get_timeframe_spec(timeframe)
    sl = float(stop_loss_frac or 0.0)
    if not math.isfinite(sl) or sl < 0.0 or sl >= 1.0:
        raise ValueError(f"invalid stop_loss_frac: {stop_loss_frac}")
    lat = max(0, int(latency_bars))
    gap_bps = float(config.HL_SPOT_MR_SL_GAP_PENALTY_BPS) if sl_gap_penalty_bps is None else float(sl_gap_penalty_bps)
    gap_frac = max(0.0, gap_bps) / 1e4
    sl_cd = int(config.HL_SPOT_MR_SL_COOLDOWN_BARS) if sl_cooldown_bars is None else max(0, int(sl_cooldown_bars))
    crash_thr = float(btc_crash_guard_6h) if btc_crash_guard_6h is not None else None

    cache = _prepare_sim_arrays(
        bars_by_pair, tf,
        xs_top3_by_ts=xs_top3_by_ts,
        ubtc_close_map=ubtc_close_map,
        ubtc_sma_map=ubtc_sma_map,
    )
    busy_ts: dict[tuple[str, str], int] = {}
    trades: list[dict] = []

    for s in sorted(sigs, key=lambda x: (x["strat"], x["pair"], x["sig_ts_ms"])):
        if crash_thr is not None:
            u6 = s.get("ubtc_ret_6h")
            if u6 is not None and math.isfinite(float(u6)) and float(u6) <= crash_thr:
                continue
        sname = s["strat"]
        pair = s["pair"]
        arr = cache.get(pair)
        if arr is None:
            continue
        ts_a = arr["ts"]
        o_a = arr["open"]
        l_a = arr["low"]
        c_a = arr["close"]
        atr_a = arr["atr"]
        vol24_a = arr["vol24"]
        eff1h_a = arr["eff1h"]
        ex_mask = arr["ex_masks"][sname]
        n = len(ts_a)

        sig_idx = int(s["sig_idx"])
        if sig_idx < 0 or sig_idx >= n or int(ts_a[sig_idx]) != int(s["sig_ts_ms"]):
            sig_idx = int(np.searchsorted(ts_a, int(s["sig_ts_ms"]), side="left"))
            if sig_idx >= n or int(ts_a[sig_idx]) != int(s["sig_ts_ms"]):
                continue

        en_idx = sig_idx + 1 + lat
        if en_idx >= n:
            continue
        if int(ts_a[en_idx]) - int(ts_a[sig_idx]) > tf.iv_ms * (1 + lat) + 60_000:
            continue
        en_ts_ms = int(ts_a[en_idx])
        if min_en_ts_ms is not None and en_ts_ms < int(min_en_ts_ms):
            continue
        key = (sname, pair)
        if busy_ts.get(key, -1) >= en_ts_ms:
            continue
        en_px = float(o_a[en_idx])
        if not math.isfinite(en_px) or en_px <= 0.0:
            continue

        en_c_idx = max(0, en_idx - 1)
        en_atr_cand = float(atr_a[en_c_idx]) if math.isfinite(atr_a[en_c_idx]) else float(s.get("atr14_pct", float("nan")))
        en_atr = en_atr_cand if (math.isfinite(en_atr_cand) and en_atr_cand >= 0.0) else float("nan")
        en_vol24 = float(vol24_a[en_c_idx])
        en_eff1h = float(eff1h_a[en_c_idx])
        en_cost = side_cost_frac(
            en_vol24, en_eff1h, en_atr, order_usd,
            maker=maker, friction_mult=friction_mult, bars_per_day=tf.bars_per_day,
        )
        en_fill_px = en_px * (1.0 + en_cost)

        max_hold_bars = int(s.get("max_hold_bars") or STRAT_SPECS[sname].max_hold_bars)
        t_max = min(n - 1, en_idx + max_hold_bars - 1)
        sl_px_level = en_fill_px * (1.0 - sl) if sl > 0.0 else -1.0

        ex_px = float("nan")
        ex_ts_ms = -1
        ex_bar_ts_ms = -1
        ex_cost_idx = en_c_idx
        exit_kind = "dead_end"
        hold_bars = 1

        for k in range(en_idx, t_max + 1):
            if sl > 0.0 and math.isfinite(l_a[k]) and l_a[k] <= sl_px_level:
                base_fill = min(float(o_a[k]), sl_px_level)
                ex_px = base_fill * (1.0 - gap_frac)
                ex_ts_ms = int(ts_a[k]) + tf.iv_ms
                ex_bar_ts_ms = int(ts_a[k])
                ex_cost_idx = max(0, k - 1)
                exit_kind = "stop_loss"
                hold_bars = k - en_idx + 1
                break
            hit_sig = bool(ex_mask[k])
            if hit_sig or k == t_max:
                if hit_sig:
                    exit_kind = "sig"
                elif t_max == en_idx + max_hold_bars - 1:
                    exit_kind = "timeout"
                else:
                    exit_kind = "dead_end"
                ex_bar_ts_ms = int(ts_a[k])
                ex_cost_idx = k
                if k + 1 < n and int(ts_a[k + 1]) - int(ts_a[k]) <= tf.iv_ms + 60_000:
                    ex_px = float(o_a[k + 1])
                    ex_ts_ms = int(ts_a[k + 1])
                else:
                    ex_px = float(c_a[k])
                    ex_ts_ms = int(ts_a[k]) + tf.iv_ms
                hold_bars = k - en_idx + 1
                break

        if not math.isfinite(ex_px) or ex_px <= 0.0 or ex_ts_ms <= en_ts_ms:
            continue
        # Reserve pair slot & post-SL cooldown even when a trade is purged across the DEV boundary.
        cooldown_ms = (sl_cd * tf.iv_ms) if exit_kind == "stop_loss" else 0
        busy_ts[key] = ex_ts_ms + cooldown_ms
        if max_exit_ts_ms is not None and ex_ts_ms > int(max_exit_ts_ms):
            continue

        ex_atr = float(atr_a[ex_cost_idx]) if math.isfinite(atr_a[ex_cost_idx]) else en_atr
        ex_vol24 = float(vol24_a[ex_cost_idx])
        ex_eff1h = float(eff1h_a[ex_cost_idx])
        ex_order_usd = float(order_usd) * max(ex_px / en_px, 0.0)
        ex_cost = side_cost_frac(
            ex_vol24, ex_eff1h, ex_atr, ex_order_usd,
            maker=maker, friction_mult=friction_mult, bars_per_day=tf.bars_per_day,
        )
        ex_fill_px = ex_px * (1.0 - ex_cost)
        net_ret = (ex_fill_px / en_fill_px) - 1.0
        if not math.isfinite(net_ret):
            continue

        day_str = datetime.fromtimestamp(en_ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        hold_h = hold_bars * (24.0 / tf.bars_per_day)
        trades.append({
            "strat": sname,
            "timeframe": timeframe,
            "pair": pair,
            "hl_coin": s["hl_coin"],
            "day": day_str,
            "month": day_str[:7],
            "sig_ts_ms": int(s["sig_ts_ms"]),
            "sig_end_ms": int(s["sig_end_ms"]),
            "en_ts_ms": en_ts_ms,
            "ex_ts_ms": ex_ts_ms,
            "ex_bar_ts_ms": ex_bar_ts_ms,
            "entry_px": float(en_px),
            "exit_px": float(ex_px),
            "en_cost": float(en_cost),
            "ex_cost": float(ex_cost),
            "en_vol24": en_vol24,
            "en_eff_vol1h": en_eff1h,
            "en_atr_pct": float(en_atr),
            "ex_vol24": ex_vol24,
            "ex_eff_vol1h": ex_eff1h,
            "ex_atr_pct": float(ex_atr),
            "edge_ratio": float(s.get("edge_ratio", 0.0)),
            "maker": bool(maker),
            "friction_mult": float(friction_mult),
            "bars_per_day": float(tf.bars_per_day),
            "exit_kind": exit_kind,
            "atr14_pct": float(en_atr),
            "hold_bars": int(hold_bars),
            "hold_h": float(hold_h),
            "ret": float(max(-1.0, net_ret)),
            "ubtc_ret_6h": s.get("ubtc_ret_6h", float("nan")),
        })

    return trades


def simulate_trades_1h(
    bars_by_pair: dict[str, pd.DataFrame],
    sigs: list[dict],
    **kwargs,
) -> list[dict]:
    """Backward-compatible alias forwarding to ``simulate_trades(..., timeframe='1h')``."""
    kwargs.setdefault("timeframe", "1h")
    return simulate_trades(bars_by_pair, sigs, **kwargs)


def simulate_trades_15m_crosscheck(
    bars_15m_by_pair: dict[str, pd.DataFrame],
    trades: list[dict],
    *,
    stop_loss_frac: float = 0.0,
    order_usd: float = 165.0,
    friction_mult: float = 1.0,
    sl_gap_penalty_bps: float | None = None,
) -> dict:
    """Replay trades inside exact timestamp-aligned 15m spans to cross-check intrabar SL firing and slippage."""
    sl = float(stop_loss_frac or 0.0)
    gap_bps = float(config.HL_SPOT_MR_SL_GAP_PENALTY_BPS) if sl_gap_penalty_bps is None else float(sl_gap_penalty_bps)
    gap_frac = max(0.0, gap_bps) / 1e4
    _ = (order_usd, friction_mult)

    arrays_15m: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pair, df in bars_15m_by_pair.items():
        if df.empty:
            continue
        arrays_15m[pair] = (
            df["ts_ms"].to_numpy(dtype=np.int64),
            df["open"].to_numpy(dtype=np.float64),
            df["low"].to_numpy(dtype=np.float64),
            df["close"].to_numpy(dtype=np.float64),
        )

    diffs_bp: list[float] = []
    sl_agree = 0
    sl_1h_count = 0
    sl_15m_count = 0
    for tr in trades:
        arr = arrays_15m.get(tr["pair"])
        if arr is None:
            continue
        ts15, o15, l15, c15 = arr
        en_ms = int(tr["en_ts_ms"])
        ex_ms = int(tr["ex_ts_ms"])
        i0 = int(np.searchsorted(ts15, en_ms, side="left"))
        if i0 >= len(ts15) or int(ts15[i0]) != en_ms:
            continue
        i1 = int(np.searchsorted(ts15, ex_ms, side="left"))
        ex_exact = (i1 < len(ts15) and int(ts15[i1]) == ex_ms)
        ex_at_last_end = (i1 == len(ts15) and i1 > i0 and (int(ts15[-1]) + FIFTEEN_M_MS) == ex_ms)
        if not (ex_exact or ex_at_last_end) or i1 <= i0:
            continue
        en_px = float(o15[i0])
        if not math.isfinite(en_px) or en_px <= 0.0:
            continue
        en_fill = en_px * (1.0 + float(tr["en_cost"]))
        hit_sl_15m = False
        ex_px = float("nan")
        if sl > 0.0:
            lvl = en_fill * (1.0 - sl)
            for k in range(i0, i1):
                if math.isfinite(l15[k]) and l15[k] <= lvl:
                    ex_px = min(float(o15[k]), lvl) * (1.0 - gap_frac)
                    hit_sl_15m = True
                    break
        if not hit_sl_15m:
            if ex_exact and int(ts15[i1]) - int(ts15[i1 - 1]) <= FIFTEEN_M_MS + 60_000:
                ex_px = float(o15[i1])
            else:
                ex_px = float(c15[i1 - 1])
        if not math.isfinite(ex_px) or ex_px <= 0.0:
            continue
        ex_fill = ex_px * (1.0 - float(tr["ex_cost"]))
        ret_15m = (ex_fill / en_fill) - 1.0
        diffs_bp.append((ret_15m - float(tr["ret"])) * 1e4)
        hit_sl_1h = (tr["exit_kind"] == "stop_loss")
        if hit_sl_1h:
            sl_1h_count += 1
        if hit_sl_15m:
            sl_15m_count += 1
        if hit_sl_1h == hit_sl_15m:
            sl_agree += 1

    n_chk = len(diffs_bp)
    if n_chk == 0:
        return {
            "n_checked": 0, "mean_diff_bp": None, "median_diff_bp": None,
            "p95_abs_diff_bp": None, "max_abs_diff_bp": None,
            "sl_agreement_pct": None, "sl_1h_count": 0, "sl_15m_count": 0,
        }
    abs_d = np.abs(np.asarray(diffs_bp, dtype=np.float64))
    return {
        "n_checked": n_chk,
        "mean_diff_bp": round(float(np.mean(diffs_bp)), 2),
        "median_diff_bp": round(float(np.median(diffs_bp)), 2),
        "p95_abs_diff_bp": round(float(np.percentile(abs_d, 95)), 2),
        "max_abs_diff_bp": round(float(np.max(abs_d)), 2),
        "sl_agreement_pct": round(100.0 * sl_agree / n_chk, 2),
        "sl_1h_count": sl_1h_count,
        "sl_15m_count": sl_15m_count,
    }


# ---------------------------------------------------------------- econometric stats helpers
def _skew_kurt(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 4:
        return 0.0, 3.0
    mu = float(np.mean(x))
    d = x - mu
    s2 = float(np.mean(d * d))
    if s2 <= 1e-18:
        return 0.0, 3.0
    skew = float(np.mean(d ** 3) / (s2 ** 1.5))
    kurt = float(np.mean(d ** 4) / (s2 ** 2))
    return skew, max(1.0, kurt)


def _newey_west_one_sided(returns: np.ndarray, max_lag: int | None = None) -> tuple[float, float]:
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5 or float(np.std(arr, ddof=1)) <= 1e-12:
        return 0.0, 1.0
    mu = float(np.mean(arr))
    u = arr - mu
    auto_lag = max(3, int(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
    lag_cap = min(auto_lag if max_lag is None else int(max_lag), n - 1)
    s = float(np.dot(u, u)) / n
    for lag in range(1, lag_cap + 1):
        w = 1.0 - lag / (lag_cap + 1.0)
        gam = float(np.dot(u[lag:], u[:-lag])) / n
        s += 2.0 * w * gam
    # Finite-sample n/(n-1) adjustment with Student t df=n-1
    var_mu = (s * (n / float(n - 1))) / float(n)
    se = math.sqrt(max(var_mu, 1e-18))
    t_val = mu / se
    p_val = float(1.0 - stats.t.cdf(t_val, df=n - 1))
    return float(t_val), p_val


def _psr_and_mintrl(returns: np.ndarray, *, sr_star: float = 0.0, alpha: float = 0.05) -> tuple[float, float | None]:
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return 0.0, None
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0, None
    sr = float(np.mean(arr)) / sd
    skew, kurt = _skew_kurt(arr)
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr)
    denom = math.sqrt(max(denom_sq, 1e-6))
    psr = float(stats.norm.cdf((sr - sr_star) * math.sqrt(n - 1) / denom))
    min_trl_days: float | None = None
    if sr > sr_star and denom_sq > 0.0:
        z_a = float(stats.norm.ppf(1.0 - alpha))
        raw_trl = 1.0 + denom_sq * ((z_a / (sr - sr_star)) ** 2)
        if math.isfinite(raw_trl) and raw_trl <= 1_000_000.0:
            min_trl_days = round(float(raw_trl), 1)
    return psr, min_trl_days


def _dsr_for_n_eff(returns: np.ndarray, n_eff: float) -> float:
    """Deflated Sharpe Ratio of ``returns`` against an already-computed effective trial count ``n_eff``."""
    target = np.asarray(returns, dtype=np.float64)
    target = target[np.isfinite(target)]
    n = len(target)
    if n < 5:
        return 0.0
    sd = float(np.std(target, ddof=1))
    if sd <= 1e-12:
        return 0.0
    ne = max(1.0, float(n_eff))
    sr = float(np.mean(target)) / sd
    skew, kurt = _skew_kurt(target)
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr)
    denom = math.sqrt(max(denom_sq, 1e-6))
    if ne <= 1.0001:
        sr_star = 0.0
    else:
        emc = 0.5772156649015329
        z_star = (1.0 - emc) * float(stats.norm.ppf(1.0 - 1.0 / ne)) + emc * float(stats.norm.ppf(1.0 - 1.0 / (ne * math.e)))
        sr_star = max(0.0, (1.0 / math.sqrt(max(n - 1, 1))) * z_star)
    return float(stats.norm.cdf((sr - sr_star) * math.sqrt(n - 1) / denom))


def compute_dsr(daily_returns_by_cand: dict[str, np.ndarray], target_key: str) -> tuple[float, float]:
    """Compute Deflated Sharpe Ratio and eigenvalue-entropy ``N_eff`` across candidate daily return series."""
    if target_key not in daily_returns_by_cand:
        raise KeyError(f"target_key {target_key!r} not in daily_returns_by_cand")
    target = np.asarray(daily_returns_by_cand[target_key], dtype=np.float64)
    target = target[np.isfinite(target)]
    n = len(target)
    if n < 5 or float(np.std(target, ddof=1)) <= 1e-12:
        return 0.0, 1.0

    arrays = [np.asarray(v, dtype=np.float64) for v in daily_returns_by_cand.values()]
    min_len = min((len(a) for a in arrays), default=0)
    n_eff = 1.0
    if len(arrays) > 1 and min_len >= 5:
        mat = np.column_stack([np.nan_to_num(a[-min_len:], nan=0.0) for a in arrays])
        stds = mat.std(axis=0, ddof=1)
        keep = stds > 1e-12
        if int(keep.sum()) > 1:
            z = (mat[:, keep] - mat[:, keep].mean(axis=0)) / stds[keep]
            corr = np.clip((z.T @ z) / max(len(z) - 1, 1), -1.0, 1.0)
            eig = np.maximum(np.linalg.eigvalsh(corr), 0.0)
            s = float(eig.sum())
            if s > 1e-12:
                p = eig / s
                p = p[p > 1e-15]
                n_eff = max(1.0, math.exp(-float(np.sum(p * np.log(p)))))

    dsr = _dsr_for_n_eff(target, n_eff)
    return float(dsr), float(n_eff)


# ---------------------------------------------------------------- portfolio simulation
def _day_range(first_day: str, last_day: str) -> list[str]:
    d0 = datetime.strptime(first_day, "%Y-%m-%d").date()
    d1 = datetime.strptime(last_day, "%Y-%m-%d").date()
    out: list[str] = []
    cur = d0
    while cur <= d1:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _day_end_ms(day_str: str) -> int:
    dt = datetime.strptime(day_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000.0) + DAY_MS - 1


def _latest_close_at_or_before(
    ts_map: dict[str, tuple[np.ndarray, np.ndarray]],
    pair: str,
    asof_ms: int,
    fallback: float,
    *,
    iv_ms: int = HOUR_MS,
) -> float:
    item = ts_map.get(pair)
    if item is None:
        return fallback
    ts_a, c_a = item
    idx = int(np.searchsorted(ts_a, asof_ms - iv_ms, side="right")) - 1
    if idx < 0:
        return fallback
    px = float(c_a[idx])
    return px if (math.isfinite(px) and px > 0.0) else fallback


def simulate_portfolio(
    trades: list[dict],
    bars_by_pair: dict[str, pd.DataFrame],
    *,
    timeframe: str = "1h",
    capital_usd: float = 1000.0,
    max_positions: int = 6,
    risk_budget: float | None = None,
    max_gross_frac: float = 0.85,
    start_day: str | None = None,
    end_day: str | None = None,
) -> dict:
    """Chronological event-driven risk-parity portfolio simulator with exact q_usd friction and UTC daily MtM."""
    tf = get_timeframe_spec(timeframe)
    cap = float(capital_usd)
    max_pos = max(1, int(max_positions))
    rb = float(config.HL_SPOT_MR_RISK_BUDGET) if risk_budget is None else max(0.0, float(risk_budget))
    mgf = max(0.0, float(max_gross_frac))

    if not trades and (start_day is None or end_day is None):
        return {
            "start_capital": round(cap, 2), "end_equity": round(cap, 2),
            "net_pnl_usd": 0.0, "net_return_pct": 0.0, "cagr_pct": 0.0, "ann_vol_pct": 0.0,
            "sharpe": 0.0, "sortino": 0.0, "max_dd_pct": 0.0, "calmar": 0.0,
            "turnover_yr": 0.0, "n_trades": 0, "n_skipped_cap": 0, "conservation_err": 0.0,
            "nw_t": 0.0, "nw_p": 1.0, "psr": 0.0, "min_trl_days": None,
            "daily_returns": [], "daily_dates": [],
        }

    if start_day is None:
        first_ms = min(int(t["en_ts_ms"]) for t in trades)
        start_day = datetime.fromtimestamp(first_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    if end_day is None:
        last_ms = max(int(t["ex_ts_ms"]) for t in trades)
        end_day = datetime.fromtimestamp(last_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    days = _day_range(start_day, end_day)

    close_lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pair, df in bars_by_pair.items():
        if not df.empty:
            close_lookup[pair] = (
                df["ts_ms"].to_numpy(dtype=np.int64),
                df["close"].to_numpy(dtype=np.float64),
            )

    # Events: CLOSE=0 before OPEN=1; OPEN ties broken causally by (-edge_ratio, -en_vol24, pair)
    events: list[tuple[int, int, int]] = []
    for idx, tr in enumerate(trades):
        events.append((int(tr["en_ts_ms"]), 1, idx))
        events.append((int(tr["ex_ts_ms"]), 0, idx))
    events.sort(
        key=lambda e: (
            e[0],
            e[1],
            0.0 if e[1] == 0 else -float(trades[e[2]].get("edge_ratio", 0.0)),
            0.0 if e[1] == 0 else -float(trades[e[2]].get("en_vol24", 0.0)),
            trades[e[2]]["pair"],
        )
    )

    cash = cap
    open_pos: dict[int, dict] = {}
    open_pairs: set[str] = set()
    realized_net_sum = 0.0
    turnover_usd = 0.0
    n_taken = 0
    n_skipped_cap = 0

    def _mark_equity(asof_ms: int) -> tuple[float, float, float]:
        open_ntl = 0.0
        unrl = 0.0
        for p in open_pos.values():
            mpx = _latest_close_at_or_before(close_lookup, p["pair"], asof_ms, p["entry_px"], iv_ms=tf.iv_ms)
            val = p["qty"] * mpx
            open_ntl += val
            unrl += val - p["q_usd"]
        return cash + open_ntl, open_ntl, unrl

    ev_ptr = 0
    n_ev = len(events)
    daily_eq: list[float] = []
    daily_dates: list[str] = []
    for d in days:
        bound_ms = _day_end_ms(d)
        while ev_ptr < n_ev and events[ev_ptr][0] <= bound_ms:
            ev_ms, kind_ord, tidx = events[ev_ptr]
            ev_ptr += 1
            tr = trades[tidx]
            if kind_ord == 0:
                pos = open_pos.pop(tidx, None)
                if pos is None:
                    continue
                open_pairs.discard(pos["pair"])
                ex_px = float(tr["exit_px"])
                ex_order_usd = pos["qty"] * ex_px
                if "ex_vol24" in tr and "ex_eff_vol1h" in tr:
                    ex_atr_raw = tr.get("ex_atr_pct", tr.get("atr14_pct"))
                    ex_atr_arg = float(ex_atr_raw) if (ex_atr_raw is not None and math.isfinite(float(ex_atr_raw))) else float("nan")
                    ex_cost_q = side_cost_frac(
                        float(tr["ex_vol24"]),
                        float(tr["ex_eff_vol1h"]),
                        ex_atr_arg,
                        ex_order_usd,
                        maker=bool(tr.get("maker", False)),
                        friction_mult=float(tr.get("friction_mult", 1.0)),
                        bars_per_day=float(tr.get("bars_per_day", tf.bars_per_day)),
                    )
                else:
                    ex_cost_q = float(tr.get("ex_cost", TAKER_FEE))
                proceeds = ex_order_usd * (1.0 - ex_cost_q)
                cash += proceeds
                realized_net_sum += proceeds - pos["q_usd"]
                turnover_usd += proceeds
            else:
                pair = tr["pair"]
                if pair in open_pairs or len(open_pos) >= max_pos:
                    n_skipped_cap += 1
                    continue
                eq_now, open_ntl, _unrl = _mark_equity(ev_ms)
                en_atr_raw = tr.get("en_atr_pct", tr.get("atr14_pct"))
                en_atr_arg = float(en_atr_raw) if (en_atr_raw is not None and math.isfinite(float(en_atr_raw))) else float("nan")
                atr_val = en_atr_arg if math.isfinite(en_atr_arg) else 0.02
                if atr_val < 0.005:
                    atr_val = 0.005
                en_cost_est = float(tr.get("en_cost", TAKER_FEE))
                if not math.isfinite(en_cost_est) or en_cost_est < 0.0:
                    en_cost_est = TAKER_FEE
                slot_cap = mgf * eq_now / max_pos
                q_usd = min(
                    eq_now * rb / atr_val,
                    slot_cap,
                    max(0.0, mgf * eq_now - open_ntl),
                    cash / (1.0 + en_cost_est),
                )
                if not math.isfinite(q_usd) or q_usd < 5.0:
                    n_skipped_cap += 1
                    continue
                en_px = float(tr["entry_px"])
                if "en_vol24" in tr and "en_eff_vol1h" in tr:
                    en_cost_q = side_cost_frac(
                        float(tr["en_vol24"]),
                        float(tr["en_eff_vol1h"]),
                        en_atr_arg,
                        q_usd,
                        maker=bool(tr.get("maker", False)),
                        friction_mult=float(tr.get("friction_mult", 1.0)),
                        bars_per_day=float(tr.get("bars_per_day", tf.bars_per_day)),
                    )
                else:
                    en_cost_q = en_cost_est
                en_fill = en_px * (1.0 + en_cost_q)
                qty = q_usd / en_fill
                cash -= q_usd
                turnover_usd += q_usd
                open_pos[tidx] = {
                    "pair": pair, "q_usd": q_usd, "qty": qty, "entry_px": en_px, "tr": tr,
                }
                open_pairs.add(pair)
                n_taken += 1
        eq_d, _ntl_d, _unrl_d = _mark_equity(bound_ms + 1)
        daily_eq.append(eq_d)
        daily_dates.append(d)

    # Close any remaining open positions cleanly at end_day mark (minus ex_cost) inside end_day
    if open_pos:
        end_bound_ms = _day_end_ms(end_day)
        for tidx in list(open_pos.keys()):
            pos = open_pos.pop(tidx)
            open_pairs.discard(pos["pair"])
            tr = pos["tr"]
            mpx = _latest_close_at_or_before(close_lookup, pos["pair"], end_bound_ms + 1, pos["entry_px"], iv_ms=tf.iv_ms)
            ex_order_usd = pos["qty"] * mpx
            if "en_vol24" in tr and "en_eff_vol1h" in tr:
                end_atr_raw = tr.get("en_atr_pct", tr.get("atr14_pct"))
                end_atr_arg = float(end_atr_raw) if (end_atr_raw is not None and math.isfinite(float(end_atr_raw))) else float("nan")
                ex_cost_q = side_cost_frac(
                    float(tr["en_vol24"]),
                    float(tr["en_eff_vol1h"]),
                    end_atr_arg,
                    ex_order_usd,
                    maker=bool(tr.get("maker", False)),
                    friction_mult=float(tr.get("friction_mult", 1.0)),
                    bars_per_day=float(tr.get("bars_per_day", tf.bars_per_day)),
                )
            else:
                ex_cost_q = float(tr.get("ex_cost", TAKER_FEE))
            proceeds = ex_order_usd * (1.0 - ex_cost_q)
            cash += proceeds
            realized_net_sum += proceeds - pos["q_usd"]
            turnover_usd += proceeds
        if daily_eq:
            daily_eq[-1] = cash

    final_eq = cash
    conservation_err = abs((final_eq - cap) - realized_net_sum)

    eq_arr = np.asarray(daily_eq, dtype=np.float64)
    prev_arr = np.concatenate([[cap], eq_arr[:-1]])
    d_rets = np.where(prev_arr > 1e-9, (eq_arr - prev_arr) / prev_arr, 0.0)
    n_days = len(d_rets)

    net_pnl = final_eq - cap
    net_ret_pct = (net_pnl / cap) * 100.0 if cap > 0 else 0.0
    yrs = max(n_days / 365.0, 1e-6)
    cagr_pct = (((final_eq / cap) ** (1.0 / yrs)) - 1.0) * 100.0 if (cap > 0 and final_eq > 0) else -100.0
    sd_d = float(np.std(d_rets, ddof=1)) if n_days > 1 else 0.0
    ann_vol_pct = sd_d * math.sqrt(365.0) * 100.0
    sharpe = (float(np.mean(d_rets)) / sd_d * math.sqrt(365.0)) if sd_d > 1e-12 else 0.0
    dn_sd = float(np.sqrt(np.mean(np.minimum(d_rets, 0.0) ** 2))) if n_days > 0 else 0.0
    sortino = (float(np.mean(d_rets)) / dn_sd * math.sqrt(365.0)) if dn_sd > 1e-12 else (sharpe if float(np.mean(d_rets)) > 0 else 0.0)

    eq_full = np.concatenate([[cap], eq_arr])
    peaks = np.maximum.accumulate(eq_full)
    max_dd_pct = float(np.max((peaks - eq_full) / np.maximum(peaks, 1e-9)) * 100.0)
    calmar = cagr_pct / max(max_dd_pct, 1.0)
    avg_eq = max(float(np.mean(eq_arr)) if n_days else cap, 1.0)
    turnover_yr = (turnover_usd / avg_eq) / yrs

    nw_t, nw_p = _newey_west_one_sided(d_rets, max_lag=None)
    psr, min_trl_days = _psr_and_mintrl(d_rets, sr_star=0.0, alpha=0.05)

    return {
        "start_capital": round(cap, 2),
        "end_equity": round(final_eq, 2),
        "net_pnl_usd": round(net_pnl, 2),
        "net_return_pct": round(net_ret_pct, 3),
        "cagr_pct": round(cagr_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(max_dd_pct, 3),
        "calmar": round(calmar, 3),
        "turnover_yr": round(turnover_yr, 2),
        "n_trades": int(n_taken),
        "n_skipped_cap": int(n_skipped_cap),
        "conservation_err": float(conservation_err),
        "nw_t": round(nw_t, 3),
        "nw_p": round(nw_p, 6),
        "psr": round(psr, 4),
        "min_trl_days": min_trl_days,
        "daily_returns": [float(x) for x in d_rets],
        "daily_dates": daily_dates,
    }


# ---------------------------------------------------------------- trade summary & promotion gate
def summarise_trades(trades: list[dict]) -> dict:
    """Trade-count-weighted Liang-Zeger day-clustered Student t-test, PF, winsorized/raw/median bp, exact RT cost."""
    if not trades:
        return {
            "n": 0, "days": 0, "clip_bp": 0.0, "raw_bp": 0.0, "med_bp": 0.0,
            "win": 0.0, "pf": 0.0, "sl_pct": 0.0, "avg_cost_bp": 0.0, "avg_hold_h": 0.0,
            "t": None, "p": None, "by_month": {}, "by_pair": {},
        }
    rv = np.array([t["ret"] for t in trades], dtype=np.float64)
    rc = np.clip(rv, CLIP_LO, CLIP_HI)
    ds = np.array([t["day"] for t in trades])
    uniq = np.unique(ds)
    n_tr = len(rc)
    d_cnt = len(uniq)
    mu = float(rc.mean())
    if d_cnt >= 3:
        s_d = np.array([float(np.sum(rc[ds == u] - mu)) for u in uniq], dtype=np.float64)
        var_mu = (d_cnt / (d_cnt - 1.0)) * (1.0 / (n_tr * n_tr)) * float(np.sum(s_d * s_d))
        if var_mu > 1e-24:
            ts = float(mu / math.sqrt(var_mu))
            ps = float(1.0 - stats.t.cdf(ts, df=d_cnt - 1))
        else:
            ts, ps = None, None
    else:
        ts, ps = None, None

    wins, losses = rc[rc > 0.0], rc[rc < 0.0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) else float("inf")

    by_month: dict[str, dict] = {}
    for m in sorted({t["month"] for t in trades}):
        mv = np.array([t["ret"] for t in trades if t["month"] == m], dtype=np.float64)
        mc = np.clip(mv, CLIP_LO, CLIP_HI)
        by_month[m] = {"n": int(len(mc)), "clip_bp": round(float(mc.mean() * 1e4), 1), "win": round(float((mv > 0.0).mean()), 3)}

    by_pair: dict[str, dict] = {}
    for p in sorted({t["pair"] for t in trades}):
        pv = np.array([t["ret"] for t in trades if t["pair"] == p], dtype=np.float64)
        pc = np.clip(pv, CLIP_LO, CLIP_HI)
        by_pair[p] = {"n": int(len(pc)), "clip_bp": round(float(pc.mean() * 1e4), 1), "win": round(float((pv > 0.0).mean()), 3)}

    avg_cost_bp = float(np.mean([
        (1.0 - (1.0 - float(t["ex_cost"])) / (1.0 + float(t["en_cost"]))) * 1e4
        for t in trades
    ]))
    avg_hold_h = float(np.mean([float(t["hold_h"]) for t in trades]))

    return {
        "n": int(n_tr),
        "days": int(d_cnt),
        "clip_bp": round(mu * 1e4, 2),
        "raw_bp": round(float(rv.mean() * 1e4), 2),
        "med_bp": round(float(np.median(rv) * 1e4), 2),
        "win": round(float((rv > 0.0).mean()), 4),
        "pf": round(pf, 3) if math.isfinite(pf) else 999.0,
        "sl_pct": round(float(np.mean([t["exit_kind"] == "stop_loss" for t in trades])), 4),
        "avg_cost_bp": round(avg_cost_bp, 2),
        "avg_hold_h": round(avg_hold_h, 2),
        "t": round(ts, 3) if (ts is not None and math.isfinite(ts)) else None,
        "p": round(ps, 6) if (ps is not None and math.isfinite(ps)) else None,
        "by_month": by_month,
        "by_pair": by_pair,
    }


def _fin(val) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def check_hl_spot_mr_gate(
    dev_trade: dict,
    hld_trade: dict,
    dev_port: dict,
    hld_port: dict,
    *,
    dsr: float,
    hld_2x_port: dict,
    dev_lat1_trade: dict,
    hld_lat1_port: dict,
    dev_2x_port: dict | None = None,
    cv_folds: list[dict] | None = None,
    timeframe: str = "1h",
    n_dev_trials: int = 18,
    n_holdout_strats: int = 6,
) -> tuple[bool, str]:
    """Timeframe-aware market-native HL Spot promotion gate."""
    tf = get_timeframe_spec(timeframe)
    if tf.diagnostic_only:
        return False, f"diagnostic_only: {timeframe} native span < 120d"

    _ = (n_dev_trials, n_holdout_strats)  # kept for backward-compatible caller signatures
    reasons: list[str] = []

    # DEV checks
    dn, dd = _fin(dev_trade.get("n")), _fin(dev_trade.get("days"))
    if dn is None or dd is None or dn < tf.min_dev_trades or dd < tf.min_dev_days:
        reasons.append(f"dev sample too small (n={dev_trade.get('n')}, days={dev_trade.get('days')})")
    d_clip = _fin(dev_trade.get("clip_bp"))
    if d_clip is None or d_clip <= 0.0:
        reasons.append(f"dev clip_bp={dev_trade.get('clip_bp')} <= 0")
    d_pf = _fin(dev_trade.get("pf"))
    if d_pf is None or d_pf < GATE_THRESHOLDS["dev_pf_min"]:
        reasons.append(f"dev PF={dev_trade.get('pf')} < {GATE_THRESHOLDS['dev_pf_min']:.2f}")
    d_nwt = _fin(dev_port.get("nw_t"))
    if d_nwt is None or d_nwt < GATE_THRESHOLDS["dev_nw_t_min"]:
        reasons.append(f"dev nw_t={dev_port.get('nw_t')} < {GATE_THRESHOLDS['dev_nw_t_min']:.1f}")
    dsr_v = _fin(dsr)
    if dsr_v is None or dsr_v < GATE_THRESHOLDS["dev_dsr_min"]:
        reasons.append(f"dsr={dsr} < {GATE_THRESHOLDS['dev_dsr_min']:.2f}")
    d_mdd = _fin(dev_port.get("max_dd_pct"))
    if d_mdd is None or d_mdd > GATE_THRESHOLDS["dev_max_dd_pct"]:
        reasons.append(f"dev max_dd_pct={dev_port.get('max_dd_pct')} > {GATE_THRESHOLDS['dev_max_dd_pct']:.1f}")
    d_lat1 = _fin(dev_lat1_trade.get("clip_bp"))
    if d_lat1 is None or d_lat1 <= 0.0:
        reasons.append(f"dev lat1 clip_bp={dev_lat1_trade.get('clip_bp')} <= 0")
    if dev_2x_port is not None:
        d2x_ret = _fin(dev_2x_port.get("net_return_pct"))
        if d2x_ret is None or d2x_ret <= 0.0:
            reasons.append(f"dev 2x_fric net_return_pct={dev_2x_port.get('net_return_pct')} <= 0")
    if cv_folds is not None:
        if len(cv_folds) < 4:
            reasons.append(f"cv_incomplete (len={len(cv_folds)} < 4)")
        else:
            pos_folds = sum(1 for f in cv_folds if (_fin(f.get("net_return_pct")) or -1.0) > 0.0)
            if pos_folds < int(GATE_THRESHOLDS["dev_cv_min_pos_folds"]):
                reasons.append(f"dev cv_folds_pos={pos_folds}/{len(cv_folds)} < {int(GATE_THRESHOLDS['dev_cv_min_pos_folds'])}")

    # Blind Holdout checks
    hn, hd = _fin(hld_trade.get("n")), _fin(hld_trade.get("days"))
    if hn is None or hd is None or hn < tf.min_hld_trades or hd < tf.min_hld_days:
        reasons.append(f"holdout sample too small (n={hld_trade.get('n')}, days={hld_trade.get('days')})")
    h_clip = _fin(hld_trade.get("clip_bp"))
    if h_clip is None or h_clip <= 0.0:
        reasons.append(f"holdout clip_bp={hld_trade.get('clip_bp')} <= 0")
    h_pf = _fin(hld_trade.get("pf"))
    if h_pf is None or h_pf < GATE_THRESHOLDS["hld_pf_min"]:
        reasons.append(f"holdout PF={hld_trade.get('pf')} < {GATE_THRESHOLDS['hld_pf_min']:.2f}")
    if timeframe == "1d":
        h_p = _fin(hld_trade.get("p"))
        if h_p is None or h_p > GATE_THRESHOLDS["hld_1d_p_max"]:
            reasons.append(f"holdout 1d p={hld_trade.get('p')} > {GATE_THRESHOLDS['hld_1d_p_max']:.2f}")
    h_ret = _fin(hld_port.get("net_return_pct"))
    if h_ret is None or h_ret <= 0.0:
        reasons.append(f"holdout net_return_pct={hld_port.get('net_return_pct')} <= 0")
    h_mdd = _fin(hld_port.get("max_dd_pct"))
    if h_mdd is None or h_mdd > GATE_THRESHOLDS["hld_max_dd_pct"]:
        reasons.append(f"holdout max_dd_pct={hld_port.get('max_dd_pct')} > {GATE_THRESHOLDS['hld_max_dd_pct']:.1f}")
    h2x_ret = _fin(hld_2x_port.get("net_return_pct"))
    if h2x_ret is None or h2x_ret <= 0.0:
        reasons.append(f"holdout 2x_fric net_return_pct={hld_2x_port.get('net_return_pct')} <= 0")
    hl1_ret = _fin(hld_lat1_port.get("net_return_pct"))
    if hl1_ret is None or hl1_ret <= 0.0:
        reasons.append(f"holdout lat1 net_return_pct={hld_lat1_port.get('net_return_pct')} <= 0")

    if reasons:
        return False, "; ".join(reasons)
    return True, (
        f"passed [{timeframe}] (dev {d_clip:+.1f}bp PF={d_pf:.2f} nw_t={d_nwt:.2f} DSR={dsr_v:.3f}; "
        f"hld {h_clip:+.1f}bp PF={h_pf:.2f} ret={h_ret:+.2f}% 2x={h2x_ret:+.2f}% lat1={hl1_ret:+.2f}%)"
    )


# ---------------------------------------------------------------- DB toggle & verified snapshot helpers
def enabled_state(conn) -> tuple[bool, str]:
    """Return ``(enabled, source)`` where ``source`` is ``'ui'`` when explicitly toggled via Safety page."""
    row = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (ENABLED_KEY,)).fetchone()
    if row is not None and row["value"] is not None:
        raw = row["value"]
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception as e:
                log.warning("hl_spot_mr malformed ui_settings value for %s: %s", ENABLED_KEY, e)
                raw = None
        if isinstance(raw, dict) and isinstance(raw.get("enabled"), bool):
            return raw["enabled"], "ui"
    return bool(config.HL_SPOT_MR_ENABLED), "default"


def is_enabled(conn) -> bool:
    """Whether HL Spot mean-reversion/momentum live trading is currently enabled."""
    return enabled_state(conn)[0]


def set_enabled(conn, enabled: bool, *, source: str = "safety") -> bool:
    """Persist the live HL Spot toggle in ``ui_settings`` and record an audit row in ``circuit_events``."""
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a boolean")
    payload = {"enabled": enabled, "source": source, "updated_at": datetime.now(timezone.utc).isoformat()}
    conn.execute(
        "INSERT INTO ui_settings (key, value) VALUES (%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
        (ENABLED_KEY, json.dumps(payload)),
    )
    conn.execute(
        "INSERT INTO circuit_events (kind, detail) VALUES ('hl_spot_mr_toggle', %s)",
        (json.dumps({"circuit": 7, "enabled": enabled, "source": source}),),
    )
    return enabled


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so strict JSON (``allow_nan=False``) succeeds."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    return obj


def save_artifact(payload: dict, *, out_dir: Path | None = None, stamp: str | None = None) -> tuple[Path, str]:
    target_dir = Path(out_dir) if out_dir is not None else MR_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    tag = stamp or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}_{secrets.token_hex(2)}"
    out_path = target_dir / f"hl_spot_mr_{tag}.json"
    raw = json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".hl_spot_mr_", suffix=".tmp", dir=str(target_dir))
    try:
        try:
            f_obj = os.fdopen(fd, "wb")
        except Exception:
            os.close(fd)
            raise
        with f_obj as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, out_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return out_path, _sha256_file(out_path)


def load_verified_artifact(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    allow_root: Path | None = None,
) -> dict:
    """Load and parse a JSON artifact from a single ``O_NOFOLLOW`` verified-bytes read (zero TOCTOU)."""
    root = Path(allow_root) if allow_root is not None else config.BRAIN_DIR
    if not isinstance(expected_sha256, str) or not expected_sha256.strip():
        raise ValueError(f"hl_spot_mr artifact sha256 mismatch for {path}: expected non-empty sha256")
    try:
        raw, _actual = model_io.load_verified_bytes(
            Path(path),
            allow_root=root,
            expected_sha256=expected_sha256,
        )
    except model_io.UnsafeModel as e:
        msg = str(e)
        if "escapes allowed root" in msg or "parent traversal" in msg:
            raise ValueError(f"artifact path {path} escapes allow_root {root}: {msg}") from e
        raise ValueError(f"hl_spot_mr artifact verification failed for {path}: {msg}") from e
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("kind") != SNAPSHOT_KIND:
        raise ValueError(f"invalid hl_spot_mr artifact payload in {path}")
    return data


def _note_dict(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        d = json.loads(raw)
        return d if isinstance(d, dict) else {}
    except Exception as e:
        log.warning("hl_spot_mr malformed snapshot note JSON: %s", e)
        return {}


def latest_current(conn, *, require_deployable: bool = True) -> dict | None:
    """Newest ``brain_snapshots`` row of kind ``hl_spot_mr_1h`` matching current ``data_version()`` (no LIMIT 50)."""
    cur = data_version()
    if require_deployable:
        row = conn.execute(
            "SELECT id, ts, path, sha256, note FROM brain_snapshots "
            "WHERE kind = %s AND (note::jsonb->>'data_version') = %s "
            "AND COALESCE((note::jsonb->>'deployable')::boolean, false) = true "
            "ORDER BY id DESC LIMIT 1",
            (SNAPSHOT_KIND, cur),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id, ts, path, sha256, note FROM brain_snapshots "
            "WHERE kind = %s AND (note::jsonb->>'data_version') = %s "
            "ORDER BY id DESC LIMIT 1",
            (SNAPSHOT_KIND, cur),
        ).fetchone()
    if row is None:
        return None
    return {"id": int(row["id"]), "ts": row["ts"], "path": row["path"], "sha256": row["sha256"], "note": _note_dict(row["note"])}


def can_trade_live(conn) -> tuple[bool, str, dict | None]:
    """Single canonical enforcement of the training-wheels rule for live HL Spot MR trading."""
    dep = latest_current(conn, require_deployable=True)
    if dep is None:
        return (False, "training wheels on: no deployable hl_spot_mr_1h model (paper only)", None)
    enabled, _src = enabled_state(conn)
    if not enabled:
        return (False, "HL Spot 1h MR live toggle is off on Safety (Circuit 7)", dep)
    return (True, "live allowed", dep)


def latest_for_paper(conn) -> tuple[dict | None, bool]:
    """Return ``(snapshot, is_deployable)`` so paper trading can run forward trials while ``deployable=False``."""
    dep = latest_current(conn, require_deployable=True)
    if dep is not None:
        return dep, True
    return latest_current(conn, require_deployable=False), False
