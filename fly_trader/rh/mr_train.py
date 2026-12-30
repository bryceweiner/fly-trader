"""Walk-forward trainer for the Robinhood Chain 1-hour mean-reversion track (``fly-trader rh-train-mr``).

Evaluates all ``STRAT_SPECS`` × ``SL_CANDIDATES`` (default ``0.0, 0.25, 0.35``) strictly on the selection window
(``< split_day``) using exact per-mint ``quote_class`` multihop costs and causal 1m execution. For each strategy
independently, picks its best stop-loss strictly on DEV and evaluates it on the blind holdout (``>= split_day``)
with Bonferroni correction on both DEV trials and tested strategies. Also computes diagnostic rows at
``stop_loss_frac = 0.05`` (never selectable unless ``--allow-sl-5`` is passed). Saves a SHA-256-verified JSON
artifact under ``data/brain/rh_mr/`` and records a ``brain_snapshots`` row (``kind='rh_mr_1h'``).
"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .. import config
from ..db.connection import transaction
from . import mr_1h

log = logging.getLogger(__name__)


def train(
    *,
    corpus_dir: Path | None = None,
    holdout_days: int = 45,
    size_sol_eq: float | None = None,
    max_positions: int | None = None,
    take_profit_x: float | None = None,
    stop_loss_override: float | None = None,
    allow_sl_5: bool = False,
    save: bool = True,
) -> dict:
    t0 = time.time()
    mdir = Path(corpus_dir) if corpus_dir is not None else (config.CORPUS_DIR / config.RH_DIR_NAME / "mature")
    files = [str(p) for p in sorted(mdir.glob("*.parquet"))]
    if not files:
        raise RuntimeError(f"no RH mature parquet files found in {mdir}")
    first_day = date.fromisoformat(Path(files[0]).stem)
    last_day = date.fromisoformat(Path(files[-1]).stem)
    split_day = (last_day - timedelta(days=max(1, int(holdout_days)) - 1)).isoformat()
    sz = float(config.RH_MR_SIZE_SOL_EQ) if size_sol_eq is None else float(size_sol_eq)
    max_pos = int(config.RH_MR_MAX_POSITIONS) if max_positions is None else int(max_positions)
    tp_x = float(config.TAKE_PROFIT_X) if take_profit_x is None else float(take_profit_x)
    tp_opt = tp_x if tp_x > 0.0 else None

    with transaction() as conn:
        qc_map, qc_fb = mr_1h.load_quote_classes(conn)
    log.info("RH MR train: %d days (%s -> %s), blind holdout >= %s, quote_class=%d mints (%d from rh_pools fallback)",
             len(files), first_day.isoformat(), last_day.isoformat(), split_day, len(qc_map), qc_fb)

    con, h_df, n_mints = mr_1h.load_hourly_duckdb(files)
    try:
        sigs, defaulted_eth = mr_1h.generate_signals(h_df, qc_map, size_sol_eq=sz)
        mints_needed = sorted({s["mint"] for s in sigs})
        if not mints_needed:
            raise RuntimeError("no RH 1h MR signals cleared the fee-hurdle gate")
        import pandas as pd
        con.register("need_mints", pd.DataFrame({"mint": mints_needed}))
        bars_df = con.execute(
            "SELECT b.mint, b.ts_s, b.close, b.resq_sol, b.fee_rate FROM bars_1m b "
            "JOIN need_mints n ON n.mint = b.mint ORDER BY b.mint, b.ts_s"
        ).df()
    finally:
        con.close()

    by_mint: dict[str, tuple[np.ndarray, ...]] = {}
    for mint, g in bars_df.groupby("mint", sort=False):
        by_mint[mint] = (
            g["ts_s"].to_numpy(dtype=np.int64),
            g["close"].to_numpy(dtype=np.float64),
            g["resq_sol"].to_numpy(dtype=np.float64),
            g["fee_rate"].to_numpy(dtype=np.float64),
        )

    if stop_loss_override is not None:
        selectable_sls = (float(stop_loss_override),)
    elif allow_sl_5:
        selectable_sls = tuple(sorted(set(mr_1h.SL_CANDIDATES) | set(mr_1h.SL_DIAGNOSTIC)))
    else:
        selectable_sls = mr_1h.SL_CANDIDATES
    all_sls = tuple(sorted(set(selectable_sls) | set(mr_1h.SL_DIAGNOSTIC)))

    split_ts = int(datetime.fromisoformat(f"{split_day}T00:00:00+00:00").timestamp())
    max_hold_h = max(int(sp["max_hold_h"]) for sp in mr_1h.STRAT_SPECS.values())
    dev_sigs = [s for s in sigs if int(s["sig_end"]) < split_ts - max_hold_h * 3600]
    hld_sigs = [s for s in sigs if int(s["sig_end"]) >= split_ts]

    candidates: list[dict] = []
    diagnostics: list[dict] = []
    n_trials = len(mr_1h.STRAT_SPECS) * len(selectable_sls)
    for sl in all_sls:
        # Strict 24h DEV->holdout embargo: DEV trades must fully exit before split_ts (ex_ts < split_ts),
        # and holdout simulation starts with fresh per-mint busy_ts and fresh concurrency slots at split_ts.
        tr_dev = [
            t for t in mr_1h.simulate_trades_1m(
                by_mint, dev_sigs, stop_loss_frac=sl, size_sol_eq=sz, take_profit_x=tp_opt, max_positions=0,
            )
            if int(t["ex_ts"]) < split_ts
        ]
        tr_hld = mr_1h.simulate_trades_1m(
            by_mint, hld_sigs, stop_loss_frac=sl, size_sol_eq=sz, take_profit_x=tp_opt, max_positions=0,
        )
        tr_hld_cap = mr_1h.simulate_trades_1m(
            by_mint, hld_sigs, stop_loss_frac=sl, size_sol_eq=sz, take_profit_x=tp_opt, max_positions=max_pos,
        ) if max_pos > 0 else tr_hld
        tr_hld_05 = mr_1h.simulate_trades_1m(
            by_mint, hld_sigs, stop_loss_frac=sl, size_sol_eq=sz * 5.0, take_profit_x=tp_opt, max_positions=0,
        )
        for sname in mr_1h.STRAT_SPECS:
            dev_s = mr_1h.summarise_trades([t for t in tr_dev if t["strat"] == sname])
            hld_s = mr_1h.summarise_trades([t for t in tr_hld if t["strat"] == sname])
            cap_hld_s = mr_1h.summarise_trades([t for t in tr_hld_cap if t["strat"] == sname])
            s05_hld_s = mr_1h.summarise_trades([t for t in tr_hld_05 if t["strat"] == sname])
            row = {
                "strategy": sname,
                "stop_loss_frac": sl,
                "selectable": sl in selectable_sls,
                "dev": dev_s,
                "holdout": hld_s,
                "holdout_capped": cap_hld_s,
                "holdout_5x_size": s05_hld_s,
            }
            if sl in selectable_sls:
                candidates.append(row)
            else:
                diagnostics.append(row)

    # Selection strictly on DEV (zero holdout leakage!)
    def _sel_key(c: dict) -> tuple:
        d = c["dev"]
        t_val = d["t"] if (d["t"] is not None and math.isfinite(d["t"])) else -1e9
        dev_ok = (d["n"] >= 80 and d["days"] >= 20 and d["clip_bp"] > 0.0 and d["pf"] >= 1.15
                  and d["p"] is not None and math.isfinite(d["p"]) and d["p"] <= 0.05 / max(1, n_trials))
        return (bool(dev_ok), float(t_val), float(d["clip_bp"]))

    n_holdout_strats = len(mr_1h.STRAT_SPECS)
    per_strategy: dict[str, dict] = {}
    for sname in mr_1h.STRAT_SPECS:
        strat_cands = [c for c in candidates if c["strategy"] == sname]
        best_s = max(strat_cands, key=_sel_key)
        dep_s, reason_s = mr_1h.check_per_strategy_gate(
            best_s["dev"],
            best_s["holdout"],
            n_dev_trials=n_trials,
            n_holdout_strats=n_holdout_strats,
        )
        # Require positive blind-holdout performance under the live concurrency cap when max_positions > 0
        capped_ok_s = True
        cap_bp = best_s["holdout_capped"]["clip_bp"]
        if max_pos > 0 and (not math.isfinite(cap_bp) or cap_bp <= 0.0):
            capped_ok_s = False
            dep_s = False
            reason_s = f"{reason_s}; failed capped(max_pos={max_pos}) holdout clip={cap_bp:+.1f}bp"
        per_strategy[sname] = {
            "strategy": sname,
            "stop_loss_frac": best_s["stop_loss_frac"],
            "max_hold_h": mr_1h.STRAT_SPECS[sname].max_hold_h,
            "deployable": bool(dep_s),
            "capped_holdout_positive": bool(capped_ok_s),
            "reason": reason_s,
            "dev": best_s["dev"],
            "holdout": best_s["holdout"],
            "holdout_capped": best_s["holdout_capped"],
            "holdout_5x_size": best_s["holdout_5x_size"],
        }

    # Rank strictly by DEV t-stat (tie-break: DEV clip_bp) — never rank passing strategies by holdout!
    def _rank_key(entry: dict) -> tuple:
        d = entry["dev"]
        t_val = d["t"] if (d["t"] is not None and math.isfinite(d["t"])) else -1e9
        return (float(t_val), float(d["clip_bp"]))

    passing = [v for v in per_strategy.values() if v["deployable"]]
    if passing:
        selected = dict(max(passing, key=_rank_key))
        selected["deployable"] = True
    else:
        selected = dict(max(per_strategy.values(), key=_rank_key))
        selected["deployable"] = False

    dv = mr_1h.data_version()
    payload = {
        "kind": mr_1h.SNAPSHOT_KIND,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_version": dv,
        "corpus": {"first_day": first_day.isoformat(), "last_day": last_day.isoformat(), "n_days": len(files),
                   "n_mints": n_mints, "split_day": split_day, "holdout_days": int(holdout_days),
                   "defaulted_eth_mints": defaulted_eth},
        "config": {"size_sol_eq": sz, "max_positions": max_pos, "take_profit_x": tp_opt,
                   "fee_hurdle_mult": float(config.RH_MR_FEE_HURDLE_MULT),
                   "min_resq_sol_eq": float(config.RH_MR_MIN_RESQ_SOL_EQ),
                   "min_vol15_sol_eq": float(config.RH_MR_MIN_VOL15_SOL_EQ),
                   "n_trials": n_trials,
                   "n_holdout_strats": n_holdout_strats},
        "per_strategy": per_strategy,
        "selected": selected,
        "candidates": candidates,
        "diagnostics": diagnostics,
        "elapsed_s": round(time.time() - t0, 2),
    }

    snapshot_id = None
    art_path = None
    art_sha = None
    if save:
        art_path, art_sha = mr_1h.save_artifact(payload)
        note_per_strategy = {
            s: {
                "sl": v["stop_loss_frac"],
                "deployable": v["deployable"],
                "dev_bp": v["dev"]["clip_bp"],
                "dev_pf": v["dev"]["pf"],
                "dev_p": v["dev"]["p"],
                "hld_bp": v["holdout"]["clip_bp"],
                "hld_pf": v["holdout"]["pf"],
                "hld_p": v["holdout"]["p"],
                "reason": v["reason"],
            }
            for s, v in per_strategy.items()
        }
        note = {
            "chain": "rh",
            "data_version": dv,
            "deployable": bool(selected["deployable"]),
            "strategy": selected["strategy"],
            "stop_loss_frac": selected["stop_loss_frac"],
            "reason": selected["reason"],
            "dev_clip_bp": selected["dev"]["clip_bp"],
            "dev_pf": selected["dev"]["pf"],
            "dev_p": selected["dev"]["p"],
            "holdout_clip_bp": selected["holdout"]["clip_bp"],
            "holdout_pf": selected["holdout"]["pf"],
            "holdout_p": selected["holdout"]["p"],
            "split_day": split_day,
            "last_day": last_day.isoformat(),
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

    log.info("RH MR train done in %.1fs: selected=%s sl=%.2f deployable=%s (%s) snapshot_id=%s",
             payload["elapsed_s"], selected["strategy"], selected["stop_loss_frac"], selected["deployable"],
             selected["reason"], snapshot_id)
    return payload
