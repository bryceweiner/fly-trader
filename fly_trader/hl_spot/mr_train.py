"""Walk-forward multi-timeframe trainer for Hyperliquid Spot (``fly-trader hl-spot-train-mr``).

Evaluates all 6 ``STRAT_SPECS`` × ``SL_CANDIDATES`` (default ``0.0, 0.08, 0.15``) across requested
timeframes (default ``("15m", "1h", "4h", "1d")``) strictly inside separated chronological DEV
(``< split_day``, exits purged ``<= dev_end_ms``) and blind HOLDOUT (``>= split_day``, fresh empty
``busy_ts``) windows using the causal Top-K majors filter, live-L2-calibrated cost model, post-slippage
SL reference, and post-SL cooldown.

Selection discipline:
- Best stop-loss per ``(timeframe, strategy)`` AND the single winning ``(timeframe, strategy, sl)``
  across non-``diagnostic_only`` timeframes (``1h``, ``4h``, ``1d``) are chosen **strictly on DEV**
  using the exact DEV subset of ``check_hl_spot_mr_gate`` (including ``dev_lat1``, ``dev_2x``, and
  4-fold purged CV) BEFORE inspecting blind holdout metrics.
- Non-selectable diagnostic stop-losses (e.g. ``SL=5%``) are evaluated on DEV only (blind holdout omitted).
- ``15m`` is flagged ``diagnostic_only=True`` (native span ``< 120d``) and excluded from live promotion.
"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .. import config
from ..db.connection import transaction
from . import mr_1h

log = logging.getLogger(__name__)

DEFAULT_TIMEFRAMES: tuple[str, ...] = ("15m", "1h", "4h", "1d")


def _strip_series(port: dict) -> dict:
    """Drop raw daily return/date arrays so saved artifacts stay compact."""
    return {k: v for k, v in port.items() if k not in ("daily_returns", "daily_dates")}


def _compact_sig_stats(sig_stats: dict) -> dict:
    """Drop heavy per-timestamp lookup maps before serializing signal statistics."""
    drop = {"eligible_topk_by_ts", "xs_top3_by_ts", "ubtc_sma_map", "ubtc_close_map"}
    return {k: v for k, v in sig_stats.items() if k not in drop}


def _l2_spread_audit() -> dict:
    """Best-effort read-only audit of observed live L2 spreads from ``hl_spot_universe_snapshots``."""
    try:
        with transaction() as conn:
            row = conn.execute(
                """
                SELECT
                    count(*) AS n_rows,
                    count(DISTINCT pair) AS n_pairs,
                    percentile_cont(0.50) WITHIN GROUP (ORDER BY spread_bps) AS med_spread_bps,
                    percentile_cont(0.90) WITHIN GROUP (ORDER BY spread_bps) AS p90_spread_bps,
                    percentile_cont(0.50) WITHIN GROUP (ORDER BY l2_depth_usd) AS med_depth_usd
                FROM hl_spot_universe_snapshots
                WHERE spread_bps IS NOT NULL AND spread_bps > 0
                """
            ).fetchone()
        if not row or int(row["n_rows"] or 0) == 0:
            return {"available": False, "n_rows": 0}
        return {
            "available": True,
            "n_rows": int(row["n_rows"]),
            "n_pairs": int(row["n_pairs"]),
            "med_spread_bps": round(float(row["med_spread_bps"]), 2) if row["med_spread_bps"] is not None else None,
            "p90_spread_bps": round(float(row["p90_spread_bps"]), 2) if row["p90_spread_bps"] is not None else None,
            "med_depth_usd": round(float(row["med_depth_usd"]), 2) if row["med_depth_usd"] is not None else None,
        }
    except Exception as e:
        log.warning("hl_spot_mr L2 spread audit skipped: %s", e)
        return {"available": False, "error": str(e)}


def _latest_complete_utc_day(bars: dict[str, Any], tf: mr_1h.TimeframeSpec) -> datetime.date:
    """Return latest UTC date containing the final bar of the day (e.g. 23:00 on 1h, 20:00 on 4h)."""
    bpd_i = max(1, int(round(tf.bars_per_day)))
    last_offset_ms = (bpd_i - 1) * tf.iv_ms
    complete_days: set[Any] = set()
    for df in bars.values():
        if df.empty:
            continue
        ts_a = df["ts_ms"].to_numpy(dtype=np.int64)
        # Check bars at the end of a UTC day: ts_ms % DAY_MS == last_offset_ms
        end_hits = ts_a[(ts_a % mr_1h.DAY_MS) == last_offset_ms]
        if len(end_hits):
            max_end = int(end_hits[-1])
            complete_days.add(datetime.fromtimestamp(max_end / 1000.0, tz=timezone.utc).date())
    if complete_days:
        return max(complete_days)
    last_ms = max(int(df["ts_ms"].iloc[-1]) for df in bars.values() if not df.empty)
    return datetime.fromtimestamp(last_ms / 1000.0, tz=timezone.utc).date()


def _purged_dev_cv(
    dev_trades: list[dict],
    bars: dict,
    *,
    timeframe: str,
    first_day: str,
    dev_end_day: str,
    capital_usd: float,
    max_positions: int,
    risk_budget: float,
    n_folds: int = 4,
) -> list[dict]:
    """4-fold chronological purged CV inside DEV with trimmed effective ``[lo_eff, hi_eff]`` date bounds."""
    tf = mr_1h.get_timeframe_spec(timeframe)
    all_days = mr_1h._day_range(first_day, dev_end_day)
    if len(all_days) < n_folds:
        return []
    chunks = [list(c) for c in np.array_split(np.array(all_days, dtype=object), n_folds)]
    embargo_ms = tf.embargo_bars * tf.iv_ms
    folds: list[dict] = []
    for fi, chunk in enumerate(chunks):
        if len(chunk) == 0:
            continue
        f_start = str(chunk[0])
        f_end = str(chunk[-1])
        f_lo_ms = int(datetime.strptime(f_start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000.0)
        f_hi_ms = mr_1h._day_end_ms(f_end)
        lo_eff = f_lo_ms + (embargo_ms if fi > 0 else 0)
        hi_eff = f_hi_ms - (embargo_ms if fi < n_folds - 1 else 0)
        if hi_eff < lo_eff:
            continue
        eff_start_day = datetime.fromtimestamp(lo_eff / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        eff_end_day = datetime.fromtimestamp(hi_eff / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        if eff_end_day < eff_start_day:
            continue
        f_raw = [t for t in dev_trades if f_lo_ms <= int(t["en_ts_ms"]) <= f_hi_ms]
        f_tr = [
            t for t in f_raw
            if int(t["en_ts_ms"]) >= lo_eff and int(t["en_ts_ms"]) <= hi_eff and int(t["ex_ts_ms"]) <= hi_eff
        ]
        ts = mr_1h.summarise_trades(f_tr)
        port = mr_1h.simulate_portfolio(
            f_tr, bars,
            timeframe=timeframe,
            capital_usd=capital_usd, max_positions=max_positions, risk_budget=risk_budget,
            start_day=eff_start_day, end_day=eff_end_day,
        )
        folds.append({
            "fold": fi + 1,
            "start_day": eff_start_day,
            "end_day": eff_end_day,
            "n_purged": int(len(f_raw) - len(f_tr)),
            "n": ts["n"],
            "days": ts["days"],
            "clip_bp": ts["clip_bp"],
            "pf": ts["pf"],
            "win": ts["win"],
            "net_return_pct": port["net_return_pct"],
            "max_dd_pct": port["max_dd_pct"],
            "nw_t": port["nw_t"],
        })
    return folds


def _safe_float(val, default: float = -1e9) -> float:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _dev_gate_ok(c: dict, tf: mr_1h.TimeframeSpec) -> bool:
    """Exact DEV subset of ``mr_1h.check_hl_spot_mr_gate`` (zero holdout peeking)."""
    if tf.diagnostic_only:
        return False
    dt = c["dev_trade"]
    dp = c["dev_port"]
    dl1 = c["dev_lat1_trade"]
    d2x = c["dev_2x_port"]
    cv_folds = c.get("cv_4fold_purged") or []
    if len(cv_folds) < 4:
        cv_ok = False
    else:
        pos_folds = sum(1 for f in cv_folds if (_safe_float(f.get("net_return_pct"), -1.0) > 0.0))
        cv_ok = pos_folds >= int(mr_1h.GATE_THRESHOLDS["dev_cv_min_pos_folds"])
    return bool(
        dt["n"] >= tf.min_dev_trades
        and dt["days"] >= tf.min_dev_days
        and math.isfinite(dt["clip_bp"]) and dt["clip_bp"] > 0.0
        and math.isfinite(dt["pf"]) and dt["pf"] >= mr_1h.GATE_THRESHOLDS["dev_pf_min"]
        and math.isfinite(dp["nw_t"]) and dp["nw_t"] >= mr_1h.GATE_THRESHOLDS["dev_nw_t_min"]
        and math.isfinite(c["dsr"]) and c["dsr"] >= mr_1h.GATE_THRESHOLDS["dev_dsr_min"]
        and math.isfinite(dp["max_dd_pct"]) and dp["max_dd_pct"] <= mr_1h.GATE_THRESHOLDS["dev_max_dd_pct"]
        and math.isfinite(dl1["clip_bp"]) and dl1["clip_bp"] > 0.0
        and math.isfinite(d2x["net_return_pct"]) and d2x["net_return_pct"] > 0.0
        and cv_ok
    )


def _dev_rank_key(c: dict, tf: mr_1h.TimeframeSpec) -> tuple:
    return (
        _dev_gate_ok(c, tf),
        _safe_float(c["dev_port"].get("nw_t")),
        _safe_float(c["dev_trade"].get("clip_bp")),
    )


def _compute_global_n_eff(
    series_by_cand: dict[str, tuple[list[str], np.ndarray]],
) -> tuple[float, str]:
    """Compute eigenvalue-entropy ``N_eff`` across UTC-date-aligned candidate DEV daily returns.

    Prefers the strict UTC date intersection across all candidates (minimum 10 days) so each
    timeframe's correlation is measured on overlapping calendar days without zero-fill distortion;
    falls back to sorted union zero-filled when the intersection is shorter than 10 days.
    """
    if len(series_by_cand) <= 1:
        return 1.0, "single_candidate"

    date_maps = {k: {d: float(r) for d, r in zip(ds, rs)} for k, (ds, rs) in series_by_cand.items()}
    common_set: set[str] | None = None
    for dm in date_maps.values():
        keys = set(dm.keys())
        common_set = keys if common_set is None else (common_set & keys)
    if common_set and len(common_set) >= 10:
        dates = sorted(common_set)
        align_mode = "intersection"
    else:
        union_set: set[str] = set()
        for dm in date_maps.values():
            union_set |= set(dm.keys())
        dates = sorted(union_set)
        align_mode = "union_zero_filled"
    if len(dates) < 5:
        return 1.0, align_mode

    mat = np.column_stack([
        np.array([dm.get(d, 0.0) for d in dates], dtype=np.float64)
        for dm in date_maps.values()
    ])
    mat = np.nan_to_num(mat, nan=0.0)
    stds = mat.std(axis=0, ddof=1)
    keep = stds > 1e-12
    if int(keep.sum()) <= 1:
        return 1.0, align_mode
    z = (mat[:, keep] - mat[:, keep].mean(axis=0)) / stds[keep]
    corr = np.clip((z.T @ z) / max(len(z) - 1, 1), -1.0, 1.0)
    eig = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    s = float(eig.sum())
    if s <= 1e-12:
        return 1.0, align_mode
    p = eig / s
    p = p[p > 1e-15]
    return max(1.0, math.exp(-float(np.sum(p * np.log(p))))), align_mode


def _train_timeframe_dev(
    timeframe: str,
    bars: dict,
    *,
    holdout_days_override: int | None,
    cap: float,
    max_pos: int,
    rb: float,
    order_usd: float,
    min_v24: float,
    k_top: int,
    selectable_sls: tuple[float, ...],
    all_sls: tuple[float, ...],
) -> dict:
    """Phase 1: Strictly DEV-only evaluation across all strategies × SLs (zero holdout peeking)."""
    tf = mr_1h.get_timeframe_spec(timeframe)
    if not bars:
        return {"available": False, "timeframe": timeframe, "reason": f"no parquet data for {timeframe}"}

    sigs, sig_stats = mr_1h.generate_signals(
        bars, timeframe=timeframe, order_usd=order_usd, min_vol24_usd=min_v24, top_n=k_top,
    )
    if not sigs:
        return {
            "available": False,
            "timeframe": timeframe,
            "reason": f"no signals cleared Top-{k_top} liquidity and hurdle gates on {timeframe}",
            "signal_stats": _compact_sig_stats(sig_stats),
        }

    xs_top3_by_ts = sig_stats["xs_top3_by_ts"]
    ubtc_close_map = sig_stats["ubtc_close_map"]
    ubtc_sma_map = sig_stats["ubtc_sma_map"]
    eligible_topk_by_ts = sig_stats["eligible_topk_by_ts"]

    # first_day after warmup (earliest eligible Top-K timestamp); last_day = latest complete UTC day
    if eligible_topk_by_ts:
        first_ms = min(eligible_topk_by_ts.keys())
    else:
        first_ms = min(int(df["ts_ms"].iloc[0]) for df in bars.values() if not df.empty)
    first_day_dt = datetime.fromtimestamp(first_ms / 1000.0, tz=timezone.utc).date()
    last_day_dt = _latest_complete_utc_day(bars, tf)

    tf_holdout_days = tf.holdout_days if holdout_days_override is None else max(1, int(holdout_days_override))
    split_day_dt = last_day_dt - timedelta(days=tf_holdout_days - 1)
    dev_end_dt = split_day_dt - timedelta(days=1)
    if dev_end_dt < first_day_dt:
        return {
            "available": False,
            "timeframe": timeframe,
            "reason": (
                f"holdout_days={tf_holdout_days} leaves empty DEV window "
                f"(first_day={first_day_dt}, last_day={last_day_dt})"
            ),
        }

    first_day = first_day_dt.isoformat()
    dev_end_day = dev_end_dt.isoformat()
    split_day = split_day_dt.isoformat()
    last_day = last_day_dt.isoformat()
    dev_end_ms = mr_1h._day_end_ms(dev_end_day)
    split_ms = int(datetime.strptime(split_day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000.0)

    dev_sigs = [s for s in sigs if int(s["sig_end_ms"]) <= dev_end_ms]
    hld_sigs = [s for s in sigs if int(s["sig_end_ms"]) >= split_ms]

    log.info(
        "HL Spot train [%s]: %d pairs (%d skipped static), %s -> %s (blind holdout >= %s), "
        "%d dev sigs / %d hld sigs, top_n=%d",
        timeframe, len(bars), sig_stats["n_pairs_skipped_stable"],
        first_day, last_day, split_day, len(dev_sigs), len(hld_sigs), k_top,
    )

    sim_kwargs = {
        "timeframe": timeframe,
        "order_usd": order_usd,
        "xs_top3_by_ts": xs_top3_by_ts,
        "ubtc_close_map": ubtc_close_map,
        "ubtc_sma_map": ubtc_sma_map,
    }

    cand_dev_daily_rets: dict[str, np.ndarray] = {}
    cand_dev_daily_series: dict[str, tuple[list[str], np.ndarray]] = {}
    dev_trades_by_key: dict[tuple[str, float], list[dict]] = {}
    raw_candidates: list[dict] = []
    diagnostics: list[dict] = []

    for sl in all_sls:
        dev_tr_all = mr_1h.simulate_trades(bars, dev_sigs, stop_loss_frac=sl, max_exit_ts_ms=dev_end_ms, **sim_kwargs)
        is_sel = sl in selectable_sls
        dev_lat1_all = (
            mr_1h.simulate_trades(bars, dev_sigs, stop_loss_frac=sl, latency_bars=1, max_exit_ts_ms=dev_end_ms, **sim_kwargs)
            if is_sel else []
        )
        dev_2x_all = (
            mr_1h.simulate_trades(bars, dev_sigs, stop_loss_frac=sl, friction_mult=2.0, max_exit_ts_ms=dev_end_ms, **sim_kwargs)
            if is_sel else []
        )

        for sname in mr_1h.STRAT_SPECS:
            dev_tr = [t for t in dev_tr_all if t["strat"] == sname]
            dev_trade = mr_1h.summarise_trades(dev_tr)
            dev_port = mr_1h.simulate_portfolio(
                dev_tr, bars,
                timeframe=timeframe,
                capital_usd=cap, max_positions=max_pos, risk_budget=rb,
                start_day=first_day, end_day=dev_end_day,
            )
            cand_key = f"{timeframe}|{sname}|sl={sl:.4f}"
            if is_sel:
                rets_arr = np.asarray(dev_port["daily_returns"], dtype=np.float64)
                dates_list = list(dev_port["daily_dates"])
                cand_dev_daily_rets[cand_key] = rets_arr
                cand_dev_daily_series[cand_key] = (dates_list, rets_arr)
                dev_trades_by_key[(sname, sl)] = dev_tr
                d_l1_tr = [t for t in dev_lat1_all if t["strat"] == sname]
                d_2x_tr = [t for t in dev_2x_all if t["strat"] == sname]
                dev_lat1_trade = mr_1h.summarise_trades(d_l1_tr)
                dev_lat1_port = _strip_series(mr_1h.simulate_portfolio(
                    d_l1_tr, bars,
                    timeframe=timeframe,
                    capital_usd=cap, max_positions=max_pos, risk_budget=rb,
                    start_day=first_day, end_day=dev_end_day,
                ))
                dev_2x_trade = mr_1h.summarise_trades(d_2x_tr)
                dev_2x_port = _strip_series(mr_1h.simulate_portfolio(
                    d_2x_tr, bars,
                    timeframe=timeframe,
                    capital_usd=cap, max_positions=max_pos, risk_budget=rb,
                    start_day=first_day, end_day=dev_end_day,
                ))
                cv_folds = _purged_dev_cv(
                    dev_tr, bars,
                    timeframe=timeframe, first_day=first_day, dev_end_day=dev_end_day,
                    capital_usd=cap, max_positions=max_pos, risk_budget=rb,
                )
                raw_candidates.append({
                    "key": cand_key,
                    "timeframe": timeframe,
                    "strategy": sname,
                    "stop_loss_frac": sl,
                    "selectable": True,
                    "dev_trade": dev_trade,
                    "dev_port": _strip_series(dev_port),
                    "dev_lat1_trade": dev_lat1_trade,
                    "dev_lat1_port": dev_lat1_port,
                    "dev_2x_trade": dev_2x_trade,
                    "dev_2x_port": dev_2x_port,
                    "cv_4fold_purged": cv_folds,
                })
            else:
                # Diagnostic-only SL (e.g. SL=5%): strictly omit blind holdout metrics
                diagnostics.append({
                    "key": cand_key,
                    "timeframe": timeframe,
                    "strategy": sname,
                    "stop_loss_frac": sl,
                    "selectable": False,
                    "dev_trade": dev_trade,
                    "dev_port": _strip_series(dev_port),
                })

    # Attach within-timeframe DSR & N_eff across selectable DEV candidates in this timeframe
    n_eff_within = 1.0
    for row in raw_candidates:
        dsr_val, n_eff_val = mr_1h.compute_dsr(cand_dev_daily_rets, row["key"])
        row["dsr_within_tf"] = round(dsr_val, 4)
        row["n_eff_within_tf"] = round(n_eff_val, 3)
        row["dsr"] = round(dsr_val, 4)
        row["n_eff"] = round(n_eff_val, 3)
        row["global_n_eff"] = round(n_eff_val, 3)
        row["dev_gate_ok"] = _dev_gate_ok(row, tf)
        n_eff_within = max(n_eff_within, n_eff_val)

    return {
        "available": True,
        "timeframe": timeframe,
        "diagnostic_only": bool(tf.diagnostic_only),
        "corpus": {
            "first_day": first_day,
            "dev_end_day": dev_end_day,
            "split_day": split_day,
            "last_day": last_day,
            "holdout_days": tf_holdout_days,
            "n_pairs": len(bars),
            "signal_stats": _compact_sig_stats(sig_stats),
        },
        "n_dev_trials": len(mr_1h.STRAT_SPECS) * len(selectable_sls),
        "n_holdout_strats": len(mr_1h.STRAT_SPECS),
        "n_eff_within_tf": round(n_eff_within, 3),
        "n_eff": round(n_eff_within, 3),
        "global_n_eff": round(n_eff_within, 3),
        "candidates": raw_candidates,
        "diagnostics": diagnostics,
        # Transient state for Phase 2/3 (stripped before returning/saving)
        "_bars": bars,
        "_dev_sigs": dev_sigs,
        "_hld_sigs": hld_sigs,
        "_sim_kwargs": sim_kwargs,
        "_dev_trades_by_key": dev_trades_by_key,
        "_cand_dev_daily_series": cand_dev_daily_series,
    }


def _train_timeframe_holdout(
    dev_res: dict,
    *,
    bars_15m_xchk: dict,
    cap: float,
    max_pos: int,
    rb: float,
    order_usd: float,
    n_dev_trials_gate: int,
) -> dict:
    """Phase 2 & 3: Select best SL strictly on DEV (with final DSR), then evaluate blind holdout & full gate."""
    timeframe = dev_res["timeframe"]
    tf = mr_1h.get_timeframe_spec(timeframe)
    bars = dev_res.pop("_bars")
    dev_sigs = dev_res.pop("_dev_sigs")
    hld_sigs = dev_res.pop("_hld_sigs")
    sim_kwargs = dev_res.pop("_sim_kwargs")
    dev_trades_by_key = dev_res.pop("_dev_trades_by_key")
    dev_res.pop("_cand_dev_daily_series", None)

    raw_candidates = dev_res["candidates"]
    corpus = dev_res["corpus"]
    first_day = corpus["first_day"]
    dev_end_day = corpus["dev_end_day"]
    split_day = corpus["split_day"]
    last_day = corpus["last_day"]
    dev_end_ms = mr_1h._day_end_ms(dev_end_day)
    split_ms = int(datetime.strptime(split_day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000.0)

    # Phase 2: Select per-strategy best SL strictly on DEV BEFORE touching blind holdout
    best_by_strat: dict[str, dict] = {}
    for sname in mr_1h.STRAT_SPECS:
        strat_cands = [c for c in raw_candidates if c["strategy"] == sname]
        best_by_strat[sname] = max(strat_cands, key=lambda c: _dev_rank_key(c, tf))

    # Best strategy in this timeframe strictly on DEV
    tf_dev_winner_cand = max(best_by_strat.values(), key=lambda c: _dev_rank_key(c, tf))

    # Phase 3: Evaluate blind holdout & full gate (separate fresh busy_ts for holdout!)
    n_holdout_strats = dev_res["n_holdout_strats"]
    per_strategy: dict[str, dict] = {}
    for sname, best in best_by_strat.items():
        sl = best["stop_loss_frac"]
        strat_dev_sigs = [s for s in dev_sigs if s["strat"] == sname]
        strat_hld_sigs = [s for s in hld_sigs if s["strat"] == sname]
        dev_tr_base = dev_trades_by_key[(sname, sl)]

        hld_tr_base = mr_1h.simulate_trades(bars, strat_hld_sigs, stop_loss_frac=sl, min_en_ts_ms=split_ms, **sim_kwargs)
        hld_trade = mr_1h.summarise_trades(hld_tr_base)
        hld_port = _strip_series(mr_1h.simulate_portfolio(
            hld_tr_base, bars,
            timeframe=timeframe,
            capital_usd=cap, max_positions=max_pos, risk_budget=rb,
            start_day=split_day, end_day=last_day,
        ))

        hld_2x_tr = mr_1h.simulate_trades(bars, strat_hld_sigs, stop_loss_frac=sl, friction_mult=2.0, min_en_ts_ms=split_ms, **sim_kwargs)
        hld_2x_trade = mr_1h.summarise_trades(hld_2x_tr)
        hld_2x_port = _strip_series(mr_1h.simulate_portfolio(
            hld_2x_tr, bars,
            timeframe=timeframe,
            capital_usd=cap, max_positions=max_pos, risk_budget=rb,
            start_day=split_day, end_day=last_day,
        ))

        hld_lat1_tr = mr_1h.simulate_trades(bars, strat_hld_sigs, stop_loss_frac=sl, latency_bars=1, min_en_ts_ms=split_ms, **sim_kwargs)
        hld_lat1_trade = mr_1h.summarise_trades(hld_lat1_tr)
        hld_lat1_port = _strip_series(mr_1h.simulate_portfolio(
            hld_lat1_tr, bars,
            timeframe=timeframe,
            capital_usd=cap, max_positions=max_pos, risk_budget=rb,
            start_day=split_day, end_day=last_day,
        ))

        # Optimistic passive-mid fee-only maker diagnostic
        hld_maker_tr = mr_1h.simulate_trades(bars, strat_hld_sigs, stop_loss_frac=sl, maker=True, min_en_ts_ms=split_ms, **sim_kwargs)
        hld_maker_trade = mr_1h.summarise_trades(hld_maker_tr)
        hld_maker_port = _strip_series(mr_1h.simulate_portfolio(
            hld_maker_tr, bars,
            timeframe=timeframe,
            capital_usd=cap, max_positions=max_pos, risk_budget=rb,
            start_day=split_day, end_day=last_day,
        ))

        # BTC crash-regime guard ablation (ubtc_ret_6h <= tf.ubtc_crash_6h)
        dev_cg_tr = mr_1h.simulate_trades(
            bars, strat_dev_sigs, stop_loss_frac=sl, btc_crash_guard_6h=tf.ubtc_crash_6h,
            max_exit_ts_ms=dev_end_ms, **sim_kwargs,
        )
        hld_cg_tr = mr_1h.simulate_trades(
            bars, strat_hld_sigs, stop_loss_frac=sl, btc_crash_guard_6h=tf.ubtc_crash_6h,
            min_en_ts_ms=split_ms, **sim_kwargs,
        )
        dev_cg_trade = mr_1h.summarise_trades(dev_cg_tr)
        hld_cg_trade = mr_1h.summarise_trades(hld_cg_tr)
        dev_cg_port = _strip_series(mr_1h.simulate_portfolio(
            dev_cg_tr, bars, timeframe=timeframe, capital_usd=cap, max_positions=max_pos, risk_budget=rb,
            start_day=first_day, end_day=dev_end_day,
        ))
        hld_cg_port = _strip_series(mr_1h.simulate_portfolio(
            hld_cg_tr, bars, timeframe=timeframe, capital_usd=cap, max_positions=max_pos, risk_budget=rb,
            start_day=split_day, end_day=last_day,
        ))

        if bars_15m_xchk and timeframe in ("1h", "4h"):
            xchk_15m = mr_1h.simulate_trades_15m_crosscheck(
                bars_15m_xchk, dev_tr_base + hld_tr_base, stop_loss_frac=sl, order_usd=order_usd,
            )
        else:
            xchk_15m = {
                "n_checked": 0, "mean_diff_bp": None, "median_diff_bp": None,
                "p95_abs_diff_bp": None, "max_abs_diff_bp": None,
                "sl_agreement_pct": None, "sl_1h_count": 0, "sl_15m_count": 0,
            }

        deployable, reason = mr_1h.check_hl_spot_mr_gate(
            best["dev_trade"], hld_trade, best["dev_port"], hld_port,
            dsr=best["dsr"],
            hld_2x_port=hld_2x_port,
            dev_lat1_trade=best["dev_lat1_trade"],
            hld_lat1_port=hld_lat1_port,
            dev_2x_port=best["dev_2x_port"],
            cv_folds=best["cv_4fold_purged"],
            timeframe=timeframe,
            n_dev_trials=n_dev_trials_gate,
            n_holdout_strats=n_holdout_strats,
        )

        max_hold_bars = tf.rebal_bars * 4 if sname == "xs_momentum_top" else mr_1h.STRAT_SPECS[sname].max_hold_bars
        max_hold_h = round(max_hold_bars * (24.0 / tf.bars_per_day), 2)
        per_strategy[sname] = {
            "timeframe": timeframe,
            "strategy": sname,
            "stop_loss_frac": sl,
            "max_hold_bars": max_hold_bars,
            "max_hold_h": max_hold_h,
            "deployable": bool(deployable),
            "dev_gate_ok": bool(best["dev_gate_ok"]),
            "reason": reason,
            "dsr": best["dsr"],
            "dsr_within_tf": best["dsr_within_tf"],
            "n_eff": best["n_eff"],
            "n_eff_within_tf": best["n_eff_within_tf"],
            "global_n_eff": best["global_n_eff"],
            "min_trl_days": best["dev_port"]["min_trl_days"],
            "dev_trade": best["dev_trade"],
            "hld_trade": hld_trade,
            "dev_port": best["dev_port"],
            "hld_port": hld_port,
            "cv_4fold_purged": best["cv_4fold_purged"],
            "stress_2x": {
                "dev_trade": best["dev_2x_trade"], "hld_trade": hld_2x_trade,
                "dev_port": best["dev_2x_port"], "hld_port": hld_2x_port,
            },
            "stress_lat1": {
                "dev_trade": best["dev_lat1_trade"], "hld_trade": hld_lat1_trade,
                "dev_port": best["dev_lat1_port"], "hld_port": hld_lat1_port,
            },
            "diag_maker_fee_only_hld": {
                "maker_mode": "fee_only",
                "note": "passive_mid_optimistic_upper_bound",
                "hld_trade": hld_maker_trade,
                "hld_port": hld_maker_port,
            },
            "ablation_btc_crash_guard": {
                "threshold_6h": tf.ubtc_crash_6h,
                "dev_trade": dev_cg_trade, "hld_trade": hld_cg_trade,
                "dev_port": dev_cg_port, "hld_port": hld_cg_port,
            },
            "crosscheck_15m": xchk_15m,
        }

    dev_res["dev_winner_strategy"] = tf_dev_winner_cand["strategy"]
    dev_res["dev_winner_key"] = _dev_rank_key(tf_dev_winner_cand, tf)
    dev_res["per_strategy"] = per_strategy
    return dev_res


def _train_timeframe(
    timeframe: str,
    bars: dict,
    *,
    bars_15m_xchk: dict,
    holdout_days_override: int | None,
    cap: float,
    max_pos: int,
    rb: float,
    order_usd: float,
    min_v24: float,
    k_top: int,
    selectable_sls: tuple[float, ...],
    all_sls: tuple[float, ...],
) -> dict:
    dev_res = _train_timeframe_dev(
        timeframe,
        bars,
        holdout_days_override=holdout_days_override,
        cap=cap,
        max_pos=max_pos,
        rb=rb,
        order_usd=order_usd,
        min_v24=min_v24,
        k_top=k_top,
        selectable_sls=selectable_sls,
        all_sls=all_sls,
    )
    if not dev_res.get("available"):
        return dev_res
    return _train_timeframe_holdout(
        dev_res,
        bars_15m_xchk=bars_15m_xchk,
        cap=cap,
        max_pos=max_pos,
        rb=rb,
        order_usd=order_usd,
        n_dev_trials_gate=dev_res["n_dev_trials"],
    )


def train(
    *,
    history_dir: Path | None = None,
    timeframes: tuple[str, ...] = DEFAULT_TIMEFRAMES,
    holdout_days: int | None = None,
    capital_usd: float | None = None,
    max_positions: int | None = None,
    risk_budget: float | None = None,
    top_n: int | None = None,
    min_vol24_usd: float | None = None,
    stop_loss_override: float | None = None,
    allow_sl_5: bool = False,
    save: bool = True,
) -> dict:
    t0 = time.time()
    req_tfs = tuple(str(t).strip() for t in timeframes if str(t).strip())
    if not req_tfs:
        raise ValueError("timeframes must be non-empty")
    for tf_name in req_tfs:
        mr_1h.get_timeframe_spec(tf_name)

    cap = float(config.HL_SPOT_CAPITAL_USD) if capital_usd is None else float(capital_usd)
    max_pos = int(config.HL_SPOT_MR_MAX_POSITIONS) if max_positions is None else int(max_positions)
    rb = float(config.HL_SPOT_MR_RISK_BUDGET) if risk_budget is None else float(risk_budget)
    min_v24 = float(config.HL_SPOT_MR_MIN_VOL24_USD) if min_vol24_usd is None else float(min_vol24_usd)
    k_top = int(config.HL_SPOT_MR_TOP_N) if top_n is None else max(1, int(top_n))
    order_usd = cap / max(1, max_pos)

    if stop_loss_override is not None:
        selectable_sls = (float(stop_loss_override),)
    elif allow_sl_5:
        selectable_sls = tuple(sorted(set(mr_1h.SL_CANDIDATES) | set(mr_1h.SL_DIAGNOSTIC)))
    else:
        selectable_sls = mr_1h.SL_CANDIDATES
    all_sls = tuple(sorted(set(selectable_sls) | set(mr_1h.SL_DIAGNOSTIC)))

    # Load required datasets cleanly
    bars_1h = mr_1h.load_hourly_parquet(history_dir=history_dir) if ("1h" in req_tfs or "4h" in req_tfs) else {}
    bars_15m_xchk = mr_1h.load_15m_parquet(history_dir=history_dir, compute_atr=False) if ("1h" in req_tfs or "4h" in req_tfs) else {}
    l2_audit = _l2_spread_audit()

    dev_results: dict[str, dict] = {}
    for tf_name in req_tfs:
        if tf_name == "15m":
            bars = mr_1h.load_15m_parquet(history_dir=history_dir, compute_atr=True)
        elif tf_name == "1h":
            bars = bars_1h
        elif tf_name == "4h":
            bars = mr_1h.load_4h_parquet(history_dir=history_dir, bars_1h=bars_1h)
        elif tf_name == "1d":
            bars = mr_1h.load_daily_parquet(history_dir=history_dir)
        else:
            raise ValueError(f"unsupported timeframe {tf_name!r}")

        dev_results[tf_name] = _train_timeframe_dev(
            tf_name,
            bars,
            holdout_days_override=holdout_days,
            cap=cap,
            max_pos=max_pos,
            rb=rb,
            order_usd=order_usd,
            min_v24=min_v24,
            k_top=k_top,
            selectable_sls=selectable_sls,
            all_sls=all_sls,
        )

    avail_tfs = [t for t in req_tfs if dev_results[t].get("available")]
    if not avail_tfs:
        root = Path(history_dir) if history_dir is not None else (config.DATA_DIR / "hl_spot_history" / "v1")
        reasons = {t: dev_results[t].get("reason") for t in req_tfs}
        raise RuntimeError(f"no HL Spot timeframes produced evaluable signals under {root}: {reasons}")

    # Compute GLOBAL cross-timeframe N_eff / DSR across ALL non-diagnostic_only timeframes BEFORE holdout peeking
    non_diag_tfs = [t for t in avail_tfs if not dev_results[t].get("diagnostic_only")]
    global_series: dict[str, tuple[list[str], np.ndarray]] = {}
    global_n_dev_trials = 0
    for t in non_diag_tfs:
        global_series.update(dev_results[t]["_cand_dev_daily_series"])
        global_n_dev_trials += int(dev_results[t]["n_dev_trials"])
    global_n_eff, global_n_eff_align = _compute_global_n_eff(global_series)

    for t in non_diag_tfs:
        tf_spec = mr_1h.get_timeframe_spec(t)
        dev_res = dev_results[t]
        dev_res["global_n_eff"] = round(global_n_eff, 3)
        dev_res["n_eff"] = round(global_n_eff, 3)
        dev_res["global_n_dev_trials"] = global_n_dev_trials
        dev_res["global_n_eff_align"] = global_n_eff_align
        c_series = dev_res["_cand_dev_daily_series"]
        for row in dev_res["candidates"]:
            _dates, rets = c_series[row["key"]]
            dsr_g = mr_1h._dsr_for_n_eff(rets, global_n_eff)
            row["dsr"] = round(dsr_g, 4)
            row["global_n_eff"] = round(global_n_eff, 3)
            row["n_eff"] = round(global_n_eff, 3)
            row["dev_gate_ok"] = _dev_gate_ok(row, tf_spec)

    # Now select best SL per strategy strictly on DEV (using global DSR for non-diagnostic TFs) and evaluate blind holdout
    by_timeframe: dict[str, dict] = {}
    for tf_name in req_tfs:
        dr = dev_results[tf_name]
        if not dr.get("available"):
            by_timeframe[tf_name] = dr
            continue
        n_trials_gate = global_n_dev_trials if (not dr.get("diagnostic_only") and global_n_dev_trials > 0) else dr["n_dev_trials"]
        by_timeframe[tf_name] = _train_timeframe_holdout(
            dr,
            bars_15m_xchk=bars_15m_xchk,
            cap=cap,
            max_pos=max_pos,
            rb=rb,
            order_usd=order_usd,
            n_dev_trials_gate=n_trials_gate,
        )

    # Pick single winning (timeframe, strategy, sl) STRICTLY on DEV (excluding diagnostic_only 15m)
    elig_tfs = [t for t in avail_tfs if not by_timeframe[t].get("diagnostic_only")]
    if elig_tfs:
        win_tf = max(elig_tfs, key=lambda t: by_timeframe[t]["dev_winner_key"])
    else:
        win_tf = avail_tfs[0]
    win_entry = by_timeframe[win_tf]
    win_strat = win_entry["dev_winner_strategy"]
    selected = dict(win_entry["per_strategy"][win_strat])

    # Default top-level per_strategy/corpus to 1h if available (keeps existing UI cards populated), else win_tf
    primary_tf = "1h" if ("1h" in avail_tfs) else win_tf
    primary = by_timeframe[primary_tf]

    # Strip non-serializable tuple key from by_timeframe before saving
    by_tf_clean: dict[str, dict] = {}
    for t, entry in by_timeframe.items():
        if entry.get("available"):
            by_tf_clean[t] = {k: v for k, v in entry.items() if k != "dev_winner_key"}
        else:
            by_tf_clean[t] = entry

    dv = mr_1h.data_version(
        top_n=k_top,
        min_vol24_usd=min_v24,
        capital_usd=cap,
        max_positions=max_pos,
        risk_budget=rb,
    )
    payload = {
        "kind": mr_1h.SNAPSHOT_KIND,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_version": dv,
        "corpus": {
            **primary["corpus"],
            "primary_timeframe": primary_tf,
            "requested_timeframes": list(req_tfs),
            "available_timeframes": list(avail_tfs),
            "n_pairs_1h": len(bars_1h),
            "n_pairs_15m": len(bars_15m_xchk),
            "l2_spread_audit": l2_audit,
        },
        "config": {
            "capital_usd": cap,
            "max_positions": max_pos,
            "risk_budget": rb,
            "order_usd_ref": round(order_usd, 2),
            "top_n": k_top,
            "min_vol24_usd": min_v24,
            "min_active_h24": int(config.HL_SPOT_MR_MIN_ACTIVE_H24),
            "min_trades24": int(config.HL_SPOT_MR_MIN_TRADES24),
            "fee_hurdle_mult": float(config.HL_SPOT_MR_FEE_HURDLE_MULT),
            "sl_gap_penalty_bps": float(config.HL_SPOT_MR_SL_GAP_PENALTY_BPS),
            "sl_cooldown_bars": int(config.HL_SPOT_MR_SL_COOLDOWN_BARS),
            "impact_eta": float(config.HL_SPOT_MR_IMPACT_ETA),
            "selectable_sls": list(selectable_sls),
            "n_dev_trials": primary["n_dev_trials"],
            "global_n_dev_trials": global_n_dev_trials,
            "n_holdout_strats": primary["n_holdout_strats"],
            "n_eff": primary["n_eff"],
            "global_n_eff": round(global_n_eff, 3),
            "global_n_eff_align": global_n_eff_align,
        },
        "by_timeframe": by_tf_clean,
        "per_strategy": primary["per_strategy"],
        "selected": selected,
        "candidates": primary["candidates"],
        "diagnostics": primary["diagnostics"],
        "elapsed_s": round(time.time() - t0, 2),
    }

    snapshot_id = None
    art_path = None
    art_sha = None
    if save:
        art_path, art_sha = mr_1h.save_artifact(payload)
        note_per_strategy = {
            s: {
                "timeframe": primary_tf,
                "sl": v["stop_loss_frac"],
                "deployable": v["deployable"],
                "dev_bp": v["dev_trade"]["clip_bp"],
                "dev_pf": v["dev_trade"]["pf"],
                "dev_p": v["dev_trade"]["p"],
                "hld_bp": v["hld_trade"]["clip_bp"],
                "hld_pf": v["hld_trade"]["pf"],
                "hld_p": v["hld_trade"]["p"],
                "nw_t": v["dev_port"]["nw_t"],
                "dsr": v["dsr"],
                "min_trl_days": v["min_trl_days"],
                "hld_2x_pct": v["stress_2x"]["hld_port"]["net_return_pct"],
                "hld_lat1_pct": v["stress_lat1"]["hld_port"]["net_return_pct"],
                "dev_dd_pct": v["dev_port"]["max_dd_pct"],
                "hld_dd_pct": v["hld_port"]["max_dd_pct"],
                "reason": v["reason"],
            }
            for s, v in primary["per_strategy"].items()
        }
        note = {
            "venue": "hl_spot",
            "data_version": dv,
            "deployable": bool(selected["deployable"]),
            "timeframe": selected["timeframe"],
            "strategy": selected["strategy"],
            "stop_loss_frac": selected["stop_loss_frac"],
            "reason": selected["reason"],
            "dev_clip_bp": selected["dev_trade"]["clip_bp"],
            "dev_pf": selected["dev_trade"]["pf"],
            "dev_p": selected["dev_trade"]["p"],
            "nw_t": selected["dev_port"]["nw_t"],
            "dsr": selected["dsr"],
            "min_trl_days": selected["min_trl_days"],
            "holdout_clip_bp": selected["hld_trade"]["clip_bp"],
            "holdout_pf": selected["hld_trade"]["pf"],
            "holdout_p": selected["hld_trade"]["p"],
            "holdout_net_return_pct": selected["hld_port"]["net_return_pct"],
            "split_day": by_tf_clean[selected["timeframe"]]["corpus"]["split_day"],
            "last_day": by_tf_clean[selected["timeframe"]]["corpus"]["last_day"],
            "n_eff": by_tf_clean[selected["timeframe"]]["n_eff"],
            "per_strategy": note_per_strategy,
        }
        with transaction() as conn:
            row = conn.execute(
                "INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s,%s,%s,%s) RETURNING id",
                (str(art_path), art_sha, mr_1h.SNAPSHOT_KIND, json.dumps(note)),
            ).fetchone()
            snapshot_id = int(row["id"])
        payload["snapshot_id"] = snapshot_id
        payload["artifact_path"] = str(art_path)
        payload["artifact_sha256"] = art_sha

    log.info(
        "HL Spot multi-TF train done in %.1fs: selected=[%s] %s sl=%.2f deployable=%s (%s) snapshot_id=%s",
        payload["elapsed_s"], selected["timeframe"], selected["strategy"],
        selected["stop_loss_frac"], selected["deployable"], selected["reason"], snapshot_id,
    )
    return payload
