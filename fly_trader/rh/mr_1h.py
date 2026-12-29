"""Robinhood Chain 1-hour mean-reversion strategies: canonical signal math, cost gating, causal 1m simulation,
market-native statistical gating, and verified snapshot loading.

Shared verbatim between offline walk-forward training (``rh/mr_train.py``) and the live/paper book
(``agent/rh_mr_session.py``) so indicators, fee-hurdle gates, multihop ``quote_class`` costs, and stop-loss semantics
never diverge.

Strategies (all long-only, hourly bars aggregated causally from 1m UTC candles):
- ``rsi2_no_trend``: entry ``RSI_Wilder(2) < 10``, exit ``close > SMA(5)``, target ``SMA(5)``, ``max_hold = 16h``.
- ``bollinger_20_2``: entry ``close < SMA(20) - 2 * std20(ddof=0)``, exit ``close >= SMA(20)``, target ``SMA(20)``, ``max_hold = 24h``.
- ``connors_sma50``: entry ``(close > SMA(50)) & (RSI_Wilder(2) < 10)``, exit ``close > SMA(5)``, target ``SMA(5)``, ``max_hold = 16h``.

Every entry additionally requires the causal fee-hurdle gate ``(target - close) / close >= mult * rt_est`` where
``rt_est`` uses the mint's real ``quote_class`` cost model (``cost_label(PONS_LABEL, quote_class)``: ETH single-hop vs
non-ETH multihop via base).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .. import config
from ..market.exit_cost import PONS_LABEL, cost_label, exit_cost_fraction

log = logging.getLogger(__name__)

MR_VERSION = "rh-mr-1h-2"
SNAPSHOT_KIND = "rh_mr_1h"
ENABLED_KEY = "rh_mr_enabled"
MR_DIR = config.BRAIN_DIR / "rh_mr"
MIN_HIST_BARS = 35
SL_CANDIDATES: tuple[float, ...] = (0.0, 0.25, 0.35)
SL_DIAGNOSTIC: tuple[float, ...] = (0.05,)
CLIP_LO, CLIP_HI = -1.0, 3.0


def enabled_state(conn) -> tuple[bool, str]:
    """Return ``(enabled, source)`` where ``source`` is ``'ui'`` when explicitly toggled via Safety page, else ``'default'``."""
    row = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (ENABLED_KEY,)).fetchone()
    if row is not None and row["value"] is not None:
        raw = row["value"]
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception:
                raw = None
        if isinstance(raw, dict) and isinstance(raw.get("enabled"), bool):
            return raw["enabled"], "ui"
    return bool(config.RH_MR_ENABLED), "default"


def is_enabled(conn) -> bool:
    """Whether RH 1h mean-reversion trading is currently enabled (DB Safety toggle overrides ``config.RH_MR_ENABLED``)."""
    return enabled_state(conn)[0]


def set_enabled(conn, enabled: bool, *, source: str = "safety") -> bool:
    """Persist the live RH 1h mean-reversion toggle in ``ui_settings`` and record an audit event row."""
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a boolean")
    payload = {"enabled": enabled, "source": source, "updated_at": datetime.now(timezone.utc).isoformat()}
    conn.execute(
        "INSERT INTO ui_settings (key, value) VALUES (%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
        (ENABLED_KEY, json.dumps(payload)),
    )
    conn.execute(
        "INSERT INTO circuit_events (kind, detail) VALUES ('rh_mr_toggle', %s)",
        (json.dumps({"circuit": 6, "enabled": enabled, "source": source}),),
    )
    return enabled


@dataclass(frozen=True)
class MrStrategySpec:
    name: str
    target_kind: str       # "sma5" | "sma20"
    max_hold_h: int
    min_bars: int
    rsi_lt: float | None = None
    bb_k: float | None = None
    trend_sma: int | None = None


STRAT_SPECS: dict[str, MrStrategySpec] = {
    "rsi2_no_trend": MrStrategySpec(name="rsi2_no_trend", target_kind="sma5", max_hold_h=16, min_bars=5, rsi_lt=10.0),
    "bollinger_20_2": MrStrategySpec(name="bollinger_20_2", target_kind="sma20", max_hold_h=24, min_bars=20, bb_k=2.0),
    "connors_sma50": MrStrategySpec(name="connors_sma50", target_kind="sma5", max_hold_h=16, min_bars=50, rsi_lt=10.0, trend_sma=50),
}


def data_version() -> dict:
    """Version fingerprint of the RH 1h MR definition and cost constants (independent of ``SELECTOR_VERSIONS``)."""
    return {
        "mr": MR_VERSION,
        "rh_k": float(config.RH_ETH_PER_SOL),
        "hook_fee": float(config.RH_HOOK_FEE),
        "hop_fee": float(config.RH_HOP_FEE),
        "tx_fee": float(config.RH_TX_FEE_ETH),
        "tx_fee_mh": float(config.RH_TX_FEE_MULTIHOP_ETH),
        "fee_hurdle": float(config.RH_MR_FEE_HURDLE_MULT),
        "size_sol_eq": float(config.RH_MR_SIZE_SOL_EQ),
        "min_resq_sol_eq": float(config.RH_MR_MIN_RESQ_SOL_EQ),
        "min_vol15_sol_eq": float(config.RH_MR_MIN_VOL15_SOL_EQ),
        "strats": list(STRAT_SPECS.keys()),
    }


def side_cost_eth(val_eth: float, resq_eth: float, px_eth: float, fee_rate: float | None,
                  quote_class: str | None = None) -> float:
    """Exact one-side RH swap cost fraction (pool/hook fee + hop fee if non-ETH + gas + constant-product impact)."""
    mcap = px_eth * 1e9 if (px_eth > 0.0 and math.isfinite(px_eth)) else None
    pf = float(fee_rate) if (fee_rate is not None and math.isfinite(float(fee_rate)) and float(fee_rate) > 0.0) else None
    lbl = cost_label(PONS_LABEL, quote_class)
    return float(exit_cost_fraction(val_eth, resq_eth, mcap, lbl, pool_fee=pf, quote_class=quote_class))


def rt_est_eth(resq_eth: float, px_eth: float, fee_rate: float | None,
               quote_class: str | None = None, *, size_sol_eq: float | None = None) -> float:
    """Estimated round-trip cost fraction at ``size_sol_eq`` SOL-equivalent (defaults to ``config.RH_MR_SIZE_SOL_EQ``)."""
    sz_sol = float(config.RH_MR_SIZE_SOL_EQ) if size_sol_eq is None else float(size_sol_eq)
    sz_eth = sz_sol * float(config.RH_ETH_PER_SOL)
    return 2.0 * side_cost_eth(sz_eth, resq_eth, px_eth, fee_rate, quote_class)


def net_return_eth(sz_eth: float, en_px: float, en_rq: float, en_fr: float | None,
                   ex_px: float, ex_rq: float, ex_fr: float | None,
                   quote_class: str | None = None) -> float:
    """Realized net return fraction of buying ``sz_eth`` at entry and selling at exit under exact RH costs."""
    if sz_eth <= 0.0 or en_px <= 0.0 or ex_px <= 0.0 or en_rq <= 0.0 or ex_rq <= 0.0:
        return -1.0
    ce = side_cost_eth(sz_eth, en_rq, en_px, en_fr, quote_class)
    vx = sz_eth * (1.0 - ce) * (ex_px / en_px)
    if not math.isfinite(vx) or vx <= 0.0:
        return -1.0
    cx = side_cost_eth(vx, ex_rq, ex_px, ex_fr, quote_class)
    ret = (vx * (1.0 - cx) / sz_eth) - 1.0
    return max(-1.0, float(ret)) if math.isfinite(ret) else -1.0


def rsi_wilder_series(closes: pd.Series, n: int = 2) -> pd.Series:
    """Exact Wilder RSI matching ``pandas.ewm(alpha=1/n, min_periods=n, adjust=False)``."""
    d = closes.diff()
    ag = d.clip(lower=0.0).ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    al = (-d).clip(lower=0.0).ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = ag / al.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = np.where((al == 0.0) & (ag > 0.0), 100.0, out)
    out = np.where((al == 0.0) & (ag == 0.0), 50.0, out)
    return pd.Series(out, index=closes.index, dtype=np.float64)


class WilderRSI:
    """Incremental Wilder RSI bit-equivalent to ``rsi_wilder_series(closes, n)``."""
    __slots__ = ("n", "alpha", "prev", "ag", "al", "n_diffs")

    def __init__(self, n: int = 2):
        self.n = int(n)
        self.alpha = 1.0 / self.n
        self.prev: float | None = None
        self.ag: float | None = None
        self.al: float | None = None
        self.n_diffs = 0

    def update(self, close: float) -> float:
        if self.prev is None:
            self.prev = float(close)
            return float("nan")
        d = float(close) - self.prev
        self.prev = float(close)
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
        if self.n_diffs < self.n:
            return float("nan")
        if self.al == 0.0:
            return 100.0 if self.ag > 0.0 else 50.0
        rs = self.ag / self.al
        return 100.0 - 100.0 / (1.0 + rs)


@dataclass(frozen=True)
class HourlyBar:
    h_s: int
    open: float
    high: float
    low: float
    close: float
    vol_eth: float
    resq_eth: float
    fee_rate: float | None
    quote_class: str | None


@dataclass(frozen=True)
class BarEvaluation:
    mint: str
    h_s: int
    sig_end: int
    close: float
    resq_eth: float
    fee_rate: float | None
    quote_class: str | None
    rsi2: float
    sma5: float
    sma20: float
    std20: float
    sma50: float
    rt_est: float
    entries: dict[str, dict]   # strat -> {"dist", "rt_est", "target", "max_hold_h"}
    exits: dict[str, bool]     # strat -> whether exit condition fired at this hour's close


class _MintHourlyState:
    __slots__ = ("rsi2", "closes", "n_bars", "last_ts_s", "cur_h", "cur_o", "cur_hi", "cur_lo", "cur_c",
                 "cur_vol", "cur_rq", "cur_fr", "cur_qc", "last_h_s")

    def __init__(self):
        self.rsi2 = WilderRSI(2)
        self.closes: deque[float] = deque(maxlen=50)
        self.n_bars = 0
        self.last_ts_s = -1
        self.cur_h: int | None = None
        self.cur_o = 0.0
        self.cur_hi = 0.0
        self.cur_lo = 0.0
        self.cur_c = 0.0
        self.cur_vol = 0.0
        self.cur_rq = 0.0
        self.cur_fr: float | None = None
        self.cur_qc: str | None = None
        self.last_h_s: int | None = None


class HourlyBarState:
    """Causal per-mint 1h bar accumulator and indicator evaluator used by ``agent/rh_mr_session.py``."""

    def __init__(self, *, fee_hurdle_mult: float | None = None, size_sol_eq: float | None = None,
                 min_resq_sol_eq: float | None = None, min_vol15_sol_eq: float | None = None):
        self.fee_hurdle_mult = float(config.RH_MR_FEE_HURDLE_MULT) if fee_hurdle_mult is None else float(fee_hurdle_mult)
        self.size_sol_eq = float(config.RH_MR_SIZE_SOL_EQ) if size_sol_eq is None else float(size_sol_eq)
        self.min_resq_sol_eq = float(config.RH_MR_MIN_RESQ_SOL_EQ) if min_resq_sol_eq is None else float(min_resq_sol_eq)
        self.min_vol15_sol_eq = float(config.RH_MR_MIN_VOL15_SOL_EQ) if min_vol15_sol_eq is None else float(min_vol15_sol_eq)
        self._mints: dict[str, _MintHourlyState] = {}

    def _get(self, mint: str) -> _MintHourlyState:
        st = self._mints.get(mint)
        if st is None:
            st = self._mints[mint] = _MintHourlyState()
        return st

    def last_bar_h(self, mint: str) -> int | None:
        st = self._mints.get(mint)
        return st.last_h_s if st is not None else None

    def evict_idle(self, cutoff_ts_s: int, keep: set[str]) -> int:
        dead = [m for m, st in self._mints.items() if m not in keep and st.last_ts_s < cutoff_ts_s]
        for m in dead:
            self._mints.pop(m, None)
        return len(dead)

    def _push_bar(self, mint: str, st: _MintHourlyState, bar: HourlyBar) -> BarEvaluation:
        st.closes.append(bar.close)
        st.n_bars += 1
        st.last_h_s = bar.h_s
        rsi2 = st.rsi2.update(bar.close)
        arr = np.fromiter(st.closes, dtype=np.float64, count=len(st.closes))
        sma5 = float(np.mean(arr[-5:])) if len(arr) >= 5 else float("nan")
        sma20 = float(np.mean(arr[-20:])) if len(arr) >= 20 else float("nan")
        std20 = float(np.std(arr[-20:], ddof=0)) if len(arr) >= 20 else float("nan")
        sma50 = float(np.mean(arr[-50:])) if len(arr) >= 50 else float("nan")

        k = float(config.RH_ETH_PER_SOL)
        v15 = bar.vol_eth / 4.0
        elig = (
            st.n_bars >= MIN_HIST_BARS
            and math.isfinite(bar.close) and bar.close > 0.0
            and math.isfinite(bar.resq_eth) and bar.resq_eth >= self.min_resq_sol_eq * k
            and v15 >= self.min_vol15_sol_eq * k
        )
        rt = rt_est_eth(bar.resq_eth, bar.close, bar.fee_rate, bar.quote_class, size_sol_eq=self.size_sol_eq) if elig else float("nan")

        entries: dict[str, dict] = {}
        exits: dict[str, bool] = {}
        for sname, sp in STRAT_SPECS.items():
            if sp.target_kind == "sma5":
                tgt = sma5
                ex_hit = math.isfinite(sma5) and bar.close > sma5
            else:
                tgt = sma20
                ex_hit = math.isfinite(sma20) and bar.close >= sma20
            exits[sname] = bool(ex_hit)
            if not elig or st.n_bars < sp.min_bars or not math.isfinite(tgt) or not math.isfinite(rt):
                continue
            cond = True
            if sp.rsi_lt is not None:
                cond = cond and math.isfinite(rsi2) and (rsi2 < sp.rsi_lt)
            if sp.bb_k is not None:
                cond = cond and math.isfinite(sma20) and math.isfinite(std20) and (bar.close < sma20 - sp.bb_k * std20)
            if sp.trend_sma == 50:
                cond = cond and math.isfinite(sma50) and (bar.close > sma50)
            if not cond:
                continue
            dist = (tgt - bar.close) / bar.close
            if dist >= self.fee_hurdle_mult * rt:
                entries[sname] = {"dist": float(dist), "rt_est": float(rt), "target": float(tgt), "max_hold_h": sp.max_hold_h}

        return BarEvaluation(
            mint=mint, h_s=bar.h_s, sig_end=bar.h_s + 3600, close=bar.close,
            resq_eth=bar.resq_eth, fee_rate=bar.fee_rate, quote_class=bar.quote_class,
            rsi2=rsi2, sma5=sma5, sma20=sma20, std20=std20, sma50=sma50,
            rt_est=rt, entries=entries, exits=exits,
        )

    def _flush_open(self, mint: str, st: _MintHourlyState) -> BarEvaluation | None:
        if st.cur_h is None:
            return None
        bar = HourlyBar(
            h_s=st.cur_h, open=st.cur_o, high=st.cur_hi, low=st.cur_lo, close=st.cur_c,
            vol_eth=st.cur_vol, resq_eth=st.cur_rq, fee_rate=st.cur_fr, quote_class=st.cur_qc,
        )
        st.cur_h = None
        return self._push_bar(mint, st, bar)

    def update_minute(self, mint: str, ts_s: int, *, open_px: float, high_px: float, low_px: float, close_px: float,
                      vol_eth: float, resq_eth: float, fee_rate: float | None,
                      quote_class: str | None = None) -> BarEvaluation | None:
        """Feed one completed 1m candle (idempotent for ``ts_s <= last_ts_s``). Returns the closed hour's evaluation
        when this minute rolls into a later UTC hour, else None."""
        if not (open_px > 0 and high_px > 0 and low_px > 0 and close_px > 0 and resq_eth > 0):
            return None
        if not all(math.isfinite(v) for v in (open_px, high_px, low_px, close_px, vol_eth, resq_eth)):
            return None
        st = self._get(mint)
        ts_i = int(ts_s)
        if ts_i <= st.last_ts_s:
            return None
        st.last_ts_s = ts_i
        h_s = (ts_i // 3600) * 3600
        emitted: BarEvaluation | None = None
        if st.cur_h is not None and h_s > st.cur_h:
            emitted = self._flush_open(mint, st)
        fr_val = float(fee_rate) if (fee_rate is not None and math.isfinite(float(fee_rate)) and float(fee_rate) > 0.0) else None
        if st.cur_h is None:
            st.cur_h = h_s
            st.cur_o = float(open_px)
            st.cur_hi = float(high_px)
            st.cur_lo = float(low_px)
            st.cur_c = float(close_px)
            st.cur_vol = max(0.0, float(vol_eth))
            st.cur_rq = float(resq_eth)
            st.cur_fr = fr_val
            st.cur_qc = quote_class
        else:
            st.cur_hi = max(st.cur_hi, float(high_px))
            st.cur_lo = min(st.cur_lo, float(low_px))
            st.cur_c = float(close_px)
            st.cur_vol += max(0.0, float(vol_eth))
            st.cur_rq = float(resq_eth)
            if fr_val is not None:
                st.cur_fr = fr_val
            if quote_class is not None:
                st.cur_qc = quote_class
        return emitted

    def finalize_due(self, m1_epoch: float) -> list[BarEvaluation]:
        """Finalize every open hourly bar whose UTC hour has ended by ``m1_epoch`` (i.e. ``cur_h + 3600 <= m1_epoch``)."""
        bound_h = (int(m1_epoch) // 3600) * 3600
        out: list[BarEvaluation] = []
        for mint, st in self._mints.items():
            if st.cur_h is not None and st.cur_h < bound_h:
                ev = self._flush_open(mint, st)
                if ev is not None:
                    out.append(ev)
        return out


# ---------------------------------------------------------------- batch / training helpers
def load_quote_classes(conn) -> tuple[dict[str, str], int]:
    """Dominant ``quote_class`` per mint from ``rh_minutes``, falling back to ``rh_pools``/``rh_assets``."""
    qc: dict[str, str] = {}
    for r in conn.execute(
        "SELECT mint, quote_class, count(*) AS n FROM rh_minutes WHERE quote_class IS NOT NULL "
        "GROUP BY mint, quote_class ORDER BY mint, n DESC"
    ).fetchall():
        m = r["mint"] if isinstance(r, dict) else r[0]
        q = r["quote_class"] if isinstance(r, dict) else r[1]
        if m not in qc:
            qc[m] = str(q)
    fallback = 0
    for r in conn.execute(
        "SELECT p.token, a.class AS quote_class, count(*) AS n FROM rh_pools p "
        "JOIN rh_assets a ON a.asset = p.quote_asset WHERE (p.is_pons OR p.indexed) AND a.class IS NOT NULL "
        "GROUP BY p.token, a.class ORDER BY p.token, n DESC"
    ).fetchall():
        m = r["token"] if isinstance(r, dict) else r[0]
        q = r["quote_class"] if isinstance(r, dict) else r[1]
        if m not in qc:
            qc[m] = str(q)
            fallback += 1
    return qc, fallback


def load_hourly_duckdb(files: list[str], *, min_resq_sol_eq: float | None = None):
    """Load valid 1m bars into an in-memory DuckDB table and aggregate causal 1h bars.

    Computes universe eligibility strictly causally (zero full-corpus lookahead/survivorship filter on
    lifetime 1m bar count or future reserve counts; only drops mints that never accumulate ``MIN_HIST_BARS``
    distinct hourly bars, which can never fire a causal signal at any timestamp).
    """
    import duckdb

    _ = min_resq_sol_eq  # causal per-bar reserve filtering happens in generate_signals at each bar <= sig_end
    con = duckdb.connect()
    con.execute(
        """
        CREATE TEMP TABLE bars_1m AS
        SELECT
            r.mint,
            CAST(floor(epoch(r.ts)) AS BIGINT) AS ts_s,
            r.open, r.high, r.low, r.close,
            coalesce(r.buy_sol, 0.0) AS buy_sol,
            coalesce(r.sell_sol, 0.0) AS sell_sol,
            r.resq_sol,
            r.fee_rate
        FROM read_parquet(?) r
        WHERE r.close > 0 AND r.open > 0 AND r.high > 0 AND r.low > 0 AND r.resq_sol > 0
        ORDER BY r.mint, ts_s
        """,
        [files],
    )
    h_df = con.execute(
        f"""
        WITH hourly AS (
            SELECT
                mint,
                (ts_s // 3600) * 3600 AS h_s,
                arg_min(open, ts_s) AS open,
                max(high) AS high,
                min(low) AS low,
                arg_max(close, ts_s) AS close,
                sum(buy_sol + sell_sol) AS vol,
                arg_max(resq_sol, ts_s) AS resq,
                arg_max(fee_rate, ts_s) AS fee_rate
            FROM bars_1m
            GROUP BY mint, h_s
        ),
        elig_mints AS (
            SELECT mint FROM hourly GROUP BY mint HAVING count(*) >= {MIN_HIST_BARS}
        )
        SELECT h.*
        FROM hourly h
        JOIN elig_mints m ON m.mint = h.mint
        ORDER BY h.mint, h.h_s
        """
    ).df()
    n_mints = int(h_df["mint"].nunique()) if not h_df.empty else 0
    return con, h_df, n_mints


def generate_signals(
    h_df: pd.DataFrame,
    qc_map: dict[str, str],
    *,
    fee_hurdle_mult: float | None = None,
    size_sol_eq: float | None = None,
    min_resq_sol_eq: float | None = None,
    min_vol15_sol_eq: float | None = None,
    strats: tuple[str, ...] | None = None,
) -> tuple[list[dict], int]:
    """Generate all fee-hurdle-gated causal 1h MR candidate events (signals before per-SL busy filtering).

    Returns ``(signals, n_defaulted_eth)`` where each signal carries its hourly exit sequence so
    ``simulate_trades_1m`` can enforce exact causal ``busy_mode='actual'`` concurrency per stop-loss level.
    """
    k = float(config.RH_ETH_PER_SOL)
    mult = float(config.RH_MR_FEE_HURDLE_MULT) if fee_hurdle_mult is None else float(fee_hurdle_mult)
    sz_sol = float(config.RH_MR_SIZE_SOL_EQ) if size_sol_eq is None else float(size_sol_eq)
    min_rq = float(config.RH_MR_MIN_RESQ_SOL_EQ) if min_resq_sol_eq is None else float(min_resq_sol_eq)
    min_v15 = float(config.RH_MR_MIN_VOL15_SOL_EQ) if min_vol15_sol_eq is None else float(min_vol15_sol_eq)
    use_strats = tuple(STRAT_SPECS.keys()) if strats is None else tuple(strats)

    sigs: list[dict] = []
    defaulted = 0
    seen_default: set[str] = set()
    for mint, g in h_df.groupby("mint", sort=False):
        if len(g) < MIN_HIST_BARS:
            continue
        if mint not in qc_map and mint not in seen_default:
            seen_default.add(mint)
            defaulted += 1
        qcls = qc_map.get(mint, "eth")
        h_s = g["h_s"].to_numpy(dtype=np.int64)
        c = g["close"].reset_index(drop=True)
        c_np = c.to_numpy(dtype=np.float64)
        v15 = g["vol"].to_numpy(dtype=np.float64) / 4.0
        rq = g["resq"].to_numpy(dtype=np.float64)
        fr = g["fee_rate"].to_numpy()
        elig = (rq >= min_rq * k) & (v15 >= min_v15 * k) & np.isfinite(c_np) & (c_np > 0.0)
        elig[:MIN_HIST_BARS - 1] = False
        elig[-1:] = False
        if not elig.any():
            continue

        sma5 = c.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
        sma20 = c.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
        std20 = c.rolling(20, min_periods=20).std(ddof=0).to_numpy(dtype=np.float64)
        sma50 = c.rolling(50, min_periods=50).mean().to_numpy(dtype=np.float64)
        rsi2 = rsi_wilder_series(c, 2).to_numpy(dtype=np.float64)

        n = len(c_np)
        for sname in use_strats:
            sp = STRAT_SPECS[sname]
            if sp.target_kind == "sma5":
                tgt_arr = sma5
                ex_arr = np.nan_to_num(c_np > sma5, nan=False).astype(bool)
            else:
                tgt_arr = sma20
                ex_arr = np.nan_to_num(c_np >= sma20, nan=False).astype(bool)
            en_b = np.ones(n, dtype=bool)
            if sp.rsi_lt is not None:
                en_b &= np.nan_to_num(rsi2 < sp.rsi_lt, nan=False).astype(bool)
            if sp.bb_k is not None:
                en_b &= np.nan_to_num(c_np < sma20 - sp.bb_k * std20, nan=False).astype(bool)
            if sp.trend_sma == 50:
                en_b &= np.nan_to_num(c_np > sma50, nan=False).astype(bool)
            en_mask = elig & en_b
            if not en_mask.any():
                continue
            for t in np.flatnonzero(en_mask):
                t_en_h = t + 1
                if t_en_h >= n or (int(h_s[t_en_h]) - int(h_s[t])) > 7200:
                    continue
                sig_px = float(c_np[t])
                sig_rq = float(rq[t])
                sig_fr = None if (fr[t] is None or not math.isfinite(float(fr[t]))) else float(fr[t])
                tgt = float(tgt_arr[t])
                if not math.isfinite(tgt) or sig_px <= 0.0:
                    continue
                dist = (tgt - sig_px) / sig_px
                rt = rt_est_eth(sig_rq, sig_px, sig_fr, qcls, size_sol_eq=sz_sol)
                if dist < mult * rt:
                    continue
                sig_end = int(h_s[t]) + 3600
                max_ex_end = sig_end + int(sp.max_hold_h) * 3600
                ex_h_end = max_ex_end
                why = "timeout" if int(h_s[-1]) + 3600 >= max_ex_end else "dead_end"
                for x in range(t_en_h, n):
                    bar_end = int(h_s[x]) + 3600
                    if bar_end > max_ex_end:
                        break
                    if ex_arr[x]:
                        ex_h_end = bar_end
                        why = "sig"
                        break
                day_str = datetime.fromtimestamp(sig_end, tz=timezone.utc).strftime("%Y-%m-%d")
                sigs.append({
                    "strat": sname,
                    "mint": mint,
                    "qcls": qcls,
                    "day": day_str,
                    "month": day_str[:7],
                    "sig_end": sig_end,
                    "ex_end": ex_h_end,
                    "why": why,
                    "dist": float(dist),
                    "rt_est": float(rt),
                })
    sigs.sort(key=lambda s: (s["strat"], s["mint"], s["sig_end"]))
    return sigs, defaulted


def simulate_trades_1m(
    by_mint: dict[str, tuple[np.ndarray, ...]],
    sigs: list[dict],
    *,
    stop_loss_frac: float = 0.0,
    size_sol_eq: float | None = None,
    take_profit_x: float | None = None,
    take_profit_dip: float | None = None,
    max_positions: int = 0,
    entry_window_s: int = 3600,
    corpus_end_ts: int | None = None,
) -> list[dict]:
    """Causal 1m execution simulator matching ``agent/rh_mr_session.py``:
    - Enters at the first traded 1m bar ``>= sig_end + 60`` within ``entry_window_s`` (and ``< ex_end + 60``).
    - Checks ``stop_loss_frac`` (1m close ``<= (1 - sl) * en_px``) and dip-gated ``take_profit_x`` (armed ONLY when
      ``en_px <= high_since_grad * (1 - TAKE_PROFIT_DIP)``, matching ``agent/paper_trading.take_profit_x``) strictly
      after the entry bar and before exit.
    - Exits causally on target/timeout at the first tradeable 1m bar ``>= ex_end + 60`` (even across >2h mid-corpus
      illiquid gaps — NEVER backdating to ``i_ex_after - 1``); distinguishes genuine corpus-end mark-to-market
      (``ex_end + 60 > ts_a[-1]`` near ``corpus_end_ts``) from dead/rugged tokens (``dead_rug``, ``ret = -1.0``).
    - Enforces per-mint ``busy_ts`` and portfolio ``max_positions`` concurrency in a SINGLE chronological pass per
      strategy so capacity-dropped signals never phantom-suppress later entries on the same mint.
    """
    sl = float(stop_loss_frac or 0.0)
    if sl < 0.0 or sl >= 1.0 or not math.isfinite(sl):
        raise ValueError(f"invalid stop_loss_frac: {stop_loss_frac}")
    tp = float(take_profit_x) if (take_profit_x is not None and float(take_profit_x) > 0.0) else None
    tp_dip = float(config.TAKE_PROFIT_DIP) if take_profit_dip is None else float(take_profit_dip)
    sz_sol = float(config.RH_MR_SIZE_SOL_EQ) if size_sol_eq is None else float(size_sol_eq)
    sz_eth = sz_sol * float(config.RH_ETH_PER_SOL)

    cum_high_by_mint: dict[str, np.ndarray] = {}
    end_ts_corpus = int(corpus_end_ts) if corpus_end_ts is not None else 0
    for mint, arr in by_mint.items():
        ts_arr = arr[0]
        if len(ts_arr) > 0:
            if corpus_end_ts is None:
                last_t = int(ts_arr[-1])
                if last_t > end_ts_corpus:
                    end_ts_corpus = last_t
            src_hi = arr[4] if len(arr) >= 5 else arr[1]
            cum_high_by_mint[mint] = np.maximum.accumulate(np.asarray(src_hi, dtype=np.float64))

    # Resolve causal candidate entry index for each signal, then group per strategy in chronological entry order.
    by_strat: dict[str, list[tuple[int, str, int, int, dict]]] = {}
    win_s = max(60, int(entry_window_s))
    for s in sigs:
        arr = by_mint.get(s["mint"])
        if arr is None:
            continue
        ts_a, c_a, rq_a = arr[0], arr[1], arr[2]
        n = len(ts_a)
        en_lo = int(s["sig_end"]) + 60
        i_en = int(np.searchsorted(ts_a, en_lo, side="left"))
        en_hi = min(int(s["ex_end"]) + 60, int(s["sig_end"]) + win_s + 60)
        if i_en >= n or ts_a[i_en] >= en_hi:
            continue
        en_px = float(c_a[i_en])
        en_rq = float(rq_a[i_en])
        if en_px <= 0.0 or en_rq <= 0.0 or not (math.isfinite(en_px) and math.isfinite(en_rq)):
            continue
        by_strat.setdefault(s["strat"], []).append((int(ts_a[i_en]), s["mint"], int(s["sig_end"]), i_en, s))

    trades: list[dict] = []
    for strat, cands in by_strat.items():
        cands.sort(key=lambda item: (item[0], item[1], item[2]))
        busy_ts: dict[str, int] = {}
        active_ends: list[int] = []
        for en_ts, mint, sig_end, i_en, s in cands:
            en_lo = sig_end + 60
            if busy_ts.get(mint, -1) >= en_lo:
                continue
            if max_positions > 0:
                active_ends = [t for t in active_ends if t > en_ts]
                if len(active_ends) >= max_positions:
                    continue
            arr = by_mint[mint]
            ts_a, c_a, rq_a, fr_a = arr[0], arr[1], arr[2], arr[3]
            n = len(ts_a)
            en_px = float(c_a[i_en])
            en_rq = float(rq_a[i_en])
            en_fr = None if not math.isfinite(fr_a[i_en]) else float(fr_a[i_en])

            i_ex_after = int(np.searchsorted(ts_a, int(s["ex_end"]) + 60, side="left"))
            corpus_end_mtm = False
            if i_ex_after < n and i_ex_after > i_en and (ts_a[i_ex_after] <= int(s["ex_end"]) + 7200 or (i_ex_after - 1) > i_en):
                # Causal forward exit at the first tradeable bar >= ex_end + 60 (even across >2h mid-corpus gaps;
                # NEVER backdated to i_ex_after - 1). If zero swaps occurred during the entire hold AND past
                # ex_end + 7200 (i_ex_after == i_en + 1 and gap > 2h), falls through to dead_rug (-100%).
                i_base = i_ex_after
            elif i_ex_after >= n and (n - 1) > i_en and end_ts_corpus < int(s["ex_end"]) + 7200:
                # Genuine corpus-end mark-to-market: ex_end + 60 lies past the end of the corpus.
                i_base = n - 1
                corpus_end_mtm = True
            else:
                # Mid-corpus dead/rugged token with no subsequent swap ever following -> total loss (-100%).
                ex_ts = int(s["ex_end"])
                busy_ts[mint] = ex_ts
                if max_positions > 0:
                    active_ends.append(ex_ts)
                trades.append({
                    "strat": strat,
                    "mint": mint,
                    "qcls": s["qcls"],
                    "day": s["day"],
                    "month": s["month"],
                    "en_ts": en_ts,
                    "ex_ts": ex_ts,
                    "exit_kind": "dead_rug",
                    "ret": -1.0,
                    "hold_min": (ex_ts - en_ts) / 60.0,
                })
                continue

            exit_idx = i_base
            exit_kind = s["why"]
            hi_since_grad = float(cum_high_by_mint[mint][i_en])
            tp_armed = (tp is not None) and (hi_since_grad > 0.0) and (en_px <= hi_since_grad * (1.0 - tp_dip))
            sl_end = (i_base + 1) if corpus_end_mtm else i_base
            if i_en + 1 < sl_end and (sl > 0.0 or tp_armed):
                sub_c = c_a[i_en + 1:sl_end]
                sl_i = int(np.flatnonzero(sub_c <= en_px * (1.0 - sl))[0]) if (sl > 0.0 and np.any(sub_c <= en_px * (1.0 - sl))) else None
                tp_i = int(np.flatnonzero(sub_c >= en_px * tp)[0]) if (tp_armed and np.any(sub_c >= en_px * tp)) else None
                if sl_i is not None and (tp_i is None or sl_i <= tp_i):
                    exit_idx = i_en + 1 + sl_i
                    exit_kind = "stop_loss"
                elif tp_i is not None:
                    exit_idx = i_en + 1 + tp_i
                    exit_kind = "take_profit"

            ex_ts = int(ts_a[exit_idx])
            ex_px = float(c_a[exit_idx])
            ex_rq = float(rq_a[exit_idx])
            ex_fr = None if not math.isfinite(fr_a[exit_idx]) else float(fr_a[exit_idx])
            ret = net_return_eth(sz_eth, en_px, en_rq, en_fr, ex_px, ex_rq, ex_fr, s["qcls"])
            busy_ts[mint] = ex_ts
            if max_positions > 0:
                active_ends.append(ex_ts)
            trades.append({
                "strat": strat,
                "mint": mint,
                "qcls": s["qcls"],
                "day": s["day"],
                "month": s["month"],
                "en_ts": en_ts,
                "ex_ts": ex_ts,
                "exit_kind": exit_kind,
                "ret": ret,
                "hold_min": (ex_ts - en_ts) / 60.0,
            })

    return trades


def summarise_trades(trades: list[dict]) -> dict:
    """Daily-clustered one-sided Student t-test, PF, clipped/raw/median bp, drawdown tail, and exit counts."""
    if not trades:
        return {"n": 0, "days": 0, "clip_bp": 0.0, "raw_bp": 0.0, "med_bp": 0.0, "win": 0.0,
                "pf": 0.0, "d50": 0.0, "sl_pct": 0.0, "tp_pct": 0.0, "t": None, "p": None,
                "by_month": {}, "by_qcls": {}}
    rv = np.array([t["ret"] for t in trades], dtype=np.float64)
    rc = np.clip(rv, CLIP_LO, CLIP_HI)
    ds = np.array([t["day"] for t in trades])
    uniq = np.unique(ds)
    dm = np.array([rc[ds == u].mean() for u in uniq], dtype=np.float64)
    if len(dm) >= 3 and float(dm.std(ddof=1)) > 0.0:
        ts = float(dm.mean() / (dm.std(ddof=1) / math.sqrt(len(dm))))
        ps = float(1.0 - stats.t.cdf(ts, df=len(dm) - 1))
    else:
        ts, ps = None, None
    wins, losses = rc[rc > 0.0], rc[rc < 0.0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) else float("inf")

    by_month: dict[str, dict] = {}
    for m in sorted({t["month"] for t in trades}):
        mv = np.array([t["ret"] for t in trades if t["month"] == m], dtype=np.float64)
        mc = np.clip(mv, CLIP_LO, CLIP_HI)
        by_month[m] = {"n": int(len(mc)), "clip_bp": round(float(mc.mean() * 1e4), 1), "win": round(float((mv > 0).mean()), 3)}

    by_qcls: dict[str, dict] = {}
    for q in sorted({t["qcls"] for t in trades}):
        qv = np.array([t["ret"] for t in trades if t["qcls"] == q], dtype=np.float64)
        qc = np.clip(qv, CLIP_LO, CLIP_HI)
        by_qcls[q] = {"n": int(len(qc)), "clip_bp": round(float(qc.mean() * 1e4), 1), "win": round(float((qv > 0).mean()), 3)}

    return {
        "n": int(len(rc)),
        "days": int(len(uniq)),
        "clip_bp": round(float(rc.mean() * 1e4), 2),
        "raw_bp": round(float(rv.mean() * 1e4), 2),
        "med_bp": round(float(np.median(rv) * 1e4), 2),
        "win": round(float((rv > 0.0).mean()), 4),
        "pf": round(pf, 3) if math.isfinite(pf) else 999.0,
        "d50": round(float((rv <= -0.5).mean()), 4),
        "sl_pct": round(float(np.mean([t["exit_kind"] == "stop_loss" for t in trades])), 4),
        "tp_pct": round(float(np.mean([t["exit_kind"] == "take_profit" for t in trades])), 4),
        "t": round(ts, 3) if ts is not None and math.isfinite(ts) else None,
        "p": round(ps, 5) if ps is not None and math.isfinite(ps) else None,
        "by_month": by_month,
        "by_qcls": by_qcls,
    }


def check_per_strategy_gate(dev: dict, holdout: dict, *, n_dev_trials: int = 9, n_holdout_strats: int = 3,
                            min_trades: int = 80, min_days: int = 20, alpha: float = 0.05,
                            min_dev_pf: float = 1.15, min_holdout_pf: float = 1.05) -> tuple[bool, str]:
    """Independent per-strategy RH 1h MR promotion gate with Bonferroni correction on both DEV selection
    (``alpha / max(1, n_dev_trials)``) and blind holdout testing (``alpha / max(1, n_holdout_strats)``)."""
    adj_dev_alpha = float(alpha) / max(1, int(n_dev_trials))
    adj_holdout_alpha = float(alpha) / max(1, int(n_holdout_strats))
    reasons: list[str] = []
    if dev["n"] < min_trades or dev["days"] < min_days:
        reasons.append(f"dev sample too small (n={dev['n']}, days={dev['days']})")
    if not math.isfinite(dev["clip_bp"]) or dev["clip_bp"] <= 0.0:
        reasons.append(f"dev clip mean {dev['clip_bp']:+.1f}bp <= 0")
    if not math.isfinite(dev["pf"]) or dev["pf"] < min_dev_pf:
        reasons.append(f"dev PF {dev['pf']:.2f} < {min_dev_pf:.2f}")
    if dev["p"] is None or not math.isfinite(dev["p"]) or dev["p"] > adj_dev_alpha:
        reasons.append(f"dev p={dev['p']} > Bonferroni alpha={adj_dev_alpha:.4f}")
    if holdout["n"] < min_trades or holdout["days"] < min_days:
        reasons.append(f"holdout sample too small (n={holdout['n']}, days={holdout['days']})")
    if not math.isfinite(holdout["clip_bp"]) or holdout["clip_bp"] <= 0.0:
        reasons.append(f"holdout clip mean {holdout['clip_bp']:+.1f}bp <= 0")
    if not math.isfinite(holdout["pf"]) or holdout["pf"] < min_holdout_pf:
        reasons.append(f"holdout PF {holdout['pf']:.2f} < {min_holdout_pf:.2f}")
    if holdout["p"] is None or not math.isfinite(holdout["p"]) or holdout["p"] > adj_holdout_alpha:
        reasons.append(f"holdout p={holdout['p']} > Bonferroni holdout alpha={adj_holdout_alpha:.4f}")
    if reasons:
        return False, "; ".join(reasons)
    return True, (
        f"passed (dev {dev['clip_bp']:+.0f}bp PF={dev['pf']:.2f} p={dev['p']:.4f}; "
        f"holdout {holdout['clip_bp']:+.0f}bp PF={holdout['pf']:.2f} p={holdout['p']:.4f})"
    )


# ---------------------------------------------------------------- artifact I/O (SHA-256 verified JSON)
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_under_root(path: Path, allow_root: Path) -> Path:
    resolved = path.resolve(strict=True)
    root = allow_root.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"artifact path {resolved} escapes allow_root {root}")
    return resolved


def save_artifact(payload: dict, *, out_dir: Path | None = None, stamp: str | None = None) -> tuple[Path, str]:
    target_dir = Path(out_dir) if out_dir is not None else MR_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    tag = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = target_dir / f"rh_mr_{tag}.json"
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".rh_mr_", suffix=".tmp", dir=str(target_dir))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, out_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return out_path, _sha256_file(out_path)


def load_verified_artifact(path: str | Path, *, expected_sha256: str | None = None,
                           allow_root: Path | None = None) -> dict:
    p = _check_under_root(Path(path), allow_root or config.BRAIN_DIR)
    actual = _sha256_file(p)
    if not expected_sha256 or actual.lower() != expected_sha256.lower():
        raise ValueError(f"rh_mr artifact sha256 mismatch for {p}: expected {expected_sha256}, got {actual}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != SNAPSHOT_KIND:
        raise ValueError(f"invalid rh_mr artifact payload in {p}")
    return data


def _note_dict(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        d = json.loads(raw)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def latest_current(conn, *, require_deployable: bool = True) -> dict | None:
    """Newest ``brain_snapshots`` row of kind ``rh_mr_1h`` matching current ``data_version()``."""
    cur = data_version()
    rows = conn.execute(
        "SELECT id, ts, path, sha256, note FROM brain_snapshots WHERE kind = %s ORDER BY id DESC LIMIT 50",
        (SNAPSHOT_KIND,),
    ).fetchall()
    for r in rows:
        note = _note_dict(r["note"])
        if note.get("data_version") != cur:
            continue
        if require_deployable and not note.get("deployable"):
            continue
        return {"id": int(r["id"]), "ts": r["ts"], "path": r["path"], "sha256": r["sha256"], "note": note}
    return None


def can_trade_live(conn) -> tuple[bool, str, dict | None]:
    """Single canonical enforcement of the training-wheels rule for live RH 1h MR trading."""
    dep = latest_current(conn, require_deployable=True)
    if dep is None:
        return (False, "training wheels on: no deployable rh_mr_1h model (paper only)", None)
    enabled, _src = enabled_state(conn)
    if not enabled:
        return (False, "RH 1h MR live toggle is off on Safety (Circuit 6)", dep)
    return (True, "live allowed", dep)


def latest_for_paper(conn) -> tuple[dict | None, bool]:
    """Return ``(snapshot, is_deployable)`` so ``paper_rh_mr`` can run paper-only forward trials while ``deployable=False``."""
    dep = latest_current(conn, require_deployable=True)
    if dep is not None:
        return dep, True
    return latest_current(conn, require_deployable=False), False
