"""Spot Trading console API (Robinhood Chain Spot 1h MR + Hyperliquid Spot 1h MR & data collection).

Topics: ``spot.overview``, ``spot.trades``, ``spot.model``, ``spot.data``
Actions (loopback-only): ``spot.train_rh_mr``, ``spot.train_hl_spot_mr``, ``spot.hl_backfill``
"""
from __future__ import annotations

import logging
import math
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone

from ... import config
from ...db.apilog import record_event
from ...db.connection import transaction
from ...db.queries import q, q1
from ...logging_setup import scrub
from .. import runtime
from ..hub import ActionError, TopicError, action, topic
from ..state import runs_elsewhere, setting
from .safety import _hl_spot_mr_status, _observer, _rh_mr_status, hl_spot_wallet_summary, wallet_summary

log = logging.getLogger(__name__)

RH_SPOT_BOOKS = ("paper_rh_mr", "live_rh_spot")
HL_SPOT_BOOKS = ("paper_hl_spot", "live_hl_spot")
_ALLOWED_TIMEFRAMES = frozenset({"15m", "1h", "4h", "1d"})
_PAIR_RE = re.compile(r"^[A-Za-z0-9/@._-]{1,40}$")
_UNI_FLOAT_COLS = (
    "mark_px", "mid_px", "prev_day_px", "day_ntl_vlm",
    "day_base_vlm", "circulating_supply", "spread_bps", "l2_depth_usd",
)
_RH_MR_TRAIN_LOCK = threading.Lock()
_RH_MR_PROC: subprocess.Popen | None = None
_LAST_RH_MR_ERROR: str | None = None
_HL_MR_TRAIN_LOCK = threading.Lock()
_HL_MR_PROC: subprocess.Popen | None = None
_LAST_HL_MR_ERROR: str | None = None
_HL_SPOT_BF_LOCK = threading.Lock()
_HL_SPOT_PROC: subprocess.Popen | None = None
_LAST_HL_BF_ERROR: str | None = None


def _table_exists(name: str) -> bool:
    r = q1("SELECT to_regclass(%s) AS t", (name,))
    return bool(r and r.get("t"))


def _hl_stream_connected(st: dict, upd) -> tuple[bool, float | None]:
    """Stale-aware connectivity check for ``hl_spot_stream`` (never trusts raw ``st.connected`` after crash)."""
    alive = runtime.sup().alive("hl_spot_stream") or (runs_elsewhere("hl_spot_stream") is not None)
    now = datetime.now(timezone.utc)
    upd_raw = (st or {}).get("updated_at")
    age: float | None = None
    if upd_raw:
        try:
            dt_upd = datetime.fromisoformat(str(upd_raw))
            if dt_upd.tzinfo is None:
                dt_upd = dt_upd.replace(tzinfo=timezone.utc)
            age = max(0.0, (now - dt_upd).total_seconds())
        except ValueError:
            age = None
    elif upd is not None:
        if upd.tzinfo is None:
            upd = upd.replace(tzinfo=timezone.utc)
        age = max(0.0, (now - upd).total_seconds())
    live_ok = bool(alive and (st or {}).get("connected") and age is not None and age < 120.0)
    return live_ok, age


def _fin(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _spot_chain(params: dict) -> str:
    c = str((params or {}).get("chain") or "rh").strip().lower()
    if c not in ("rh", "hl"):
        raise TopicError(f"unsupported spot chain {c!r} (expected 'rh' or 'hl')")
    return c


def _is_proc_running(proc: subprocess.Popen | None) -> bool:
    return proc is not None and proc.poll() is None


def _classify_exit(raw_kind: str | None, *, null_as: str = "mr_target") -> str:
    k = str(raw_kind or "").strip().lower()
    if not k:
        return null_as
    if "target" in k or k == "mr_target":
        return "mr_target"
    if "stop" in k or k == "sl":
        return "stop_loss"
    if "take" in k or "tp" in k:
        return "take_profit"
    if "time" in k or "hold" in k or "horizon" in k:
        return "timeout"
    return k


def _rh_book_summary(book: str) -> dict:
    w = q1(
        "SELECT wealth, peak, drawdown, exposure, n_open, sol_free, positions_value, ts "
        "FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 1",
        (book,),
    ) or {}
    c = q1(
        """SELECT count(*) AS n,
                  COALESCE(sum(realized_sol), 0) AS pnl,
                  count(*) FILTER (WHERE realized_sol > 0) AS wins,
                  COALESCE(sum(realized_sol) FILTER (WHERE realized_sol > 0), 0) AS gross_win,
                  COALESCE(sum(abs(realized_sol)) FILTER (WHERE realized_sol < 0), 0) AS gross_loss
           FROM positions
           WHERE book = %s AND status = 'closed' AND COALESCE(forced_exit_kind, '') <> 'aborted'""",
        (book,),
    ) or {}
    n_closed = int(c.get("n") or 0)
    wins = int(c.get("wins") or 0)
    gross_win = _fin(c.get("gross_win")) or 0.0
    gross_loss = _fin(c.get("gross_loss")) or 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (None if gross_win <= 0 else float("inf"))
    cap = float(config.RH_SPOT_CAPITAL_ETH)
    wealth = _fin(w.get("wealth"))
    return {
        "book": book,
        "unit": "ETH",
        "capital": cap,
        "wealth": wealth,
        "pnl_since_start": (wealth - cap) if wealth is not None else None,
        "realized_pnl": _fin(c.get("pnl")) or 0.0,
        "drawdown": _fin(w.get("drawdown")),
        "peak": _fin(w.get("peak")),
        "exposure": _fin(w.get("exposure")) or 0.0,
        "free_eth": _fin(w.get("sol_free")),
        "positions_value": _fin(w.get("positions_value")) or 0.0,
        "n_open": int(w.get("n_open") or 0),
        "closed": n_closed,
        "wins": wins,
        "win_rate": (wins / n_closed) if n_closed > 0 else None,
        "profit_factor": pf if (pf is not None and math.isfinite(pf)) else None,
        "ts": w.get("ts"),
    }


def _rh_closed_stats(book: str, limit: int = 200) -> dict:
    agg = q1(
        """SELECT count(*) AS n,
                  count(*) FILTER (WHERE realized_sol > 0) AS wins,
                  COALESCE(sum(realized_sol) FILTER (WHERE realized_sol > 0), 0) AS gross_win,
                  COALESCE(sum(abs(realized_sol)) FILTER (WHERE realized_sol < 0), 0) AS gross_loss,
                  COALESCE(sum(realized_sol), 0) AS pnl_eth,
                  avg(realized_sol / cost_sol * 10000.0) FILTER (WHERE cost_sol > 0 AND realized_sol IS NOT NULL) AS mean_net_bp,
                  avg(fees_sol / cost_sol * 10000.0) FILTER (WHERE cost_sol > 0 AND fees_sol IS NOT NULL) AS avg_fee_drag_bp,
                  avg(COALESCE(
                      hold_s / 3600.0,
                      CASE WHEN opened_at IS NOT NULL AND closed_at IS NOT NULL
                           THEN GREATEST(0.0, EXTRACT(EPOCH FROM (closed_at - opened_at)) / 3600.0)
                      END
                  )) AS avg_hold_h
           FROM positions
           WHERE book = %s AND status = 'closed' AND COALESCE(forced_exit_kind, '') <> 'aborted'""",
        (book,),
    ) or {}
    em_rows = q(
        """SELECT forced_exit_kind AS raw_kind,
                  count(*) AS n,
                  count(*) FILTER (WHERE realized_sol > 0) AS wins,
                  COALESCE(sum(realized_sol), 0) AS pnl_eth,
                  COALESCE(sum(realized_sol / cost_sol * 10000.0) FILTER (WHERE cost_sol > 0 AND realized_sol IS NOT NULL), 0) AS ret_bp_sum,
                  count(*) FILTER (WHERE cost_sol > 0 AND realized_sol IS NOT NULL) AS ret_bp_n
           FROM positions
           WHERE book = %s AND status = 'closed' AND COALESCE(forced_exit_kind, '') <> 'aborted'
           GROUP BY 1""",
        (book,),
    )
    qc_rows = q(
        """SELECT lower(COALESCE(NULLIF(t.quote_class, ''), 'unknown')) AS quote_class,
                  count(*) AS n,
                  count(*) FILTER (WHERE p.realized_sol > 0) AS wins,
                  COALESCE(sum(p.realized_sol), 0) AS pnl_eth,
                  COALESCE(sum(p.realized_sol / p.cost_sol * 10000.0) FILTER (WHERE p.cost_sol > 0 AND p.realized_sol IS NOT NULL), 0) AS ret_bp_sum,
                  count(*) FILTER (WHERE p.cost_sol > 0 AND p.realized_sol IS NOT NULL) AS ret_bp_n
           FROM positions p
           LEFT JOIN rh_tokens t ON t.token = p.mint
           WHERE p.book = %s AND p.status = 'closed' AND COALESCE(p.forced_exit_kind, '') <> 'aborted'
           GROUP BY 1""",
        (book,),
    )
    rows = q(
        """SELECT p.id, p.book, p.mint, p.strategy, p.quote_asset, p.opened_at, p.closed_at,
                  p.entry_price, p.exit_price, p.cost_sol, p.realized_sol, p.fees_sol,
                  p.hold_s, p.forced_exit_kind,
                  COALESCE(NULLIF(t.symbol, ''), left(p.mint, 8)) AS symbol,
                  COALESCE(NULLIF(t.quote_class, ''), 'unknown') AS quote_class
           FROM positions p
           LEFT JOIN rh_tokens t ON t.token = p.mint
           WHERE p.book = %s AND p.status = 'closed' AND COALESCE(p.forced_exit_kind, '') <> 'aborted'
           ORDER BY p.closed_at DESC NULLS LAST, p.id DESC
           LIMIT %s""",
        (book, limit),
    )

    exit_mix: dict[str, dict] = {}
    for r in em_rows:
        ex_kind = _classify_exit(r.get("raw_kind"))
        em = exit_mix.setdefault(ex_kind, {"kind": ex_kind, "n": 0, "wins": 0, "pnl_eth": 0.0, "ret_bp_sum": 0.0, "ret_bp_n": 0})
        em["n"] += int(r.get("n") or 0)
        em["wins"] += int(r.get("wins") or 0)
        em["pnl_eth"] += _fin(r.get("pnl_eth")) or 0.0
        em["ret_bp_sum"] += _fin(r.get("ret_bp_sum")) or 0.0
        em["ret_bp_n"] += int(r.get("ret_bp_n") or 0)

    qclass: dict[str, dict] = {}
    for r in qc_rows:
        qc = str(r.get("quote_class") or "unknown").lower()
        qb = qclass.setdefault(qc, {"quote_class": qc, "n": 0, "wins": 0, "pnl_eth": 0.0, "ret_bp_sum": 0.0, "ret_bp_n": 0})
        qb["n"] += int(r.get("n") or 0)
        qb["wins"] += int(r.get("wins") or 0)
        qb["pnl_eth"] += _fin(r.get("pnl_eth")) or 0.0
        qb["ret_bp_sum"] += _fin(r.get("ret_bp_sum")) or 0.0
        qb["ret_bp_n"] += int(r.get("ret_bp_n") or 0)

    out_rows = []
    for r in rows:
        cost = _fin(r.get("cost_sol")) or 0.0
        real = _fin(r.get("realized_sol")) or 0.0
        fees = _fin(r.get("fees_sol")) or 0.0
        ret_bp = (real / cost * 10_000.0) if (cost > 0 and r.get("realized_sol") is not None) else None
        fee_bp = (fees / cost * 10_000.0) if (cost > 0 and r.get("fees_sol") is not None) else None
        hold_h = (_fin(r.get("hold_s")) / 3600.0) if r.get("hold_s") is not None else None
        if hold_h is None and r.get("opened_at") and r.get("closed_at"):
            hold_h = max(0.0, (r["closed_at"] - r["opened_at"]).total_seconds() / 3600.0)
        ex_kind = _classify_exit(r.get("forced_exit_kind"))
        qc = str(r.get("quote_class") or "unknown").lower()

        out_rows.append({
            "id": int(r["id"]),
            "book": r["book"],
            "mint": r["mint"],
            "symbol": r["symbol"],
            "strategy": r.get("strategy") or "—",
            "quote_class": qc,
            "opened_at": r.get("opened_at"),
            "closed_at": r.get("closed_at"),
            "entry_px": _fin(r.get("entry_price")),
            "exit_px": _fin(r.get("exit_price")),
            "cost_eth": cost,
            "realized_eth": real,
            "fees_eth": fees,
            "net_bp": ret_bp,
            "fee_bp": fee_bp,
            "hold_h": hold_h,
            "exit_kind": ex_kind,
            "raw_exit_kind": r.get("forced_exit_kind"),
        })

    n = int(agg.get("n") or 0)
    wins = int(agg.get("wins") or 0)
    gross_win = _fin(agg.get("gross_win")) or 0.0
    gross_loss = _fin(agg.get("gross_loss")) or 0.0
    exit_list = sorted(
        (
            {
                "kind": v["kind"],
                "n": v["n"],
                "win_rate": (v["wins"] / v["n"]) if v["n"] else None,
                "pnl_eth": v["pnl_eth"],
                "mean_net_bp": (v["ret_bp_sum"] / v["ret_bp_n"]) if v["ret_bp_n"] else None,
            }
            for v in exit_mix.values()
        ),
        key=lambda x: -x["n"],
    )
    qclass_list = sorted(
        (
            {
                "quote_class": v["quote_class"],
                "n": v["n"],
                "win_rate": (v["wins"] / v["n"]) if v["n"] else None,
                "pnl_eth": v["pnl_eth"],
                "mean_net_bp": (v["ret_bp_sum"] / v["ret_bp_n"]) if v["ret_bp_n"] else None,
            }
            for v in qclass.values()
        ),
        key=lambda x: -x["n"],
    )
    pf = (gross_win / gross_loss) if gross_loss > 0 else None
    return {
        "rows": out_rows,
        "summary": {
            "n": n,
            "wins": wins,
            "win_rate": (wins / n) if n else None,
            "profit_factor": pf if (pf is not None and math.isfinite(pf)) else None,
            "mean_net_bp": _fin(agg.get("mean_net_bp")),
            "avg_fee_drag_bp": _fin(agg.get("avg_fee_drag_bp")),
            "avg_hold_h": _fin(agg.get("avg_hold_h")),
            "pnl_eth": _fin(agg.get("pnl_eth")) or 0.0,
        },
        "exit_mix": exit_list,
        "quote_class": qclass_list,
    }


def _rh_open_positions(mr_status: dict) -> list[dict]:
    from ...rh import mr_1h
    rows = q(
        """SELECT p.id, p.book, p.mint, p.strategy, p.quote_asset, p.opened_at,
                  p.entry_price, p.last_mark_price, p.cost_sol, p.hold_s,
                  (d.detail->>'stop_loss_frac')::float AS stop_loss_frac,
                  COALESCE(NULLIF(t.symbol, ''), left(p.mint, 8)) AS symbol,
                  COALESCE(NULLIF(t.quote_class, ''), 'unknown') AS quote_class
           FROM positions p
           LEFT JOIN rh_tokens t ON t.token = p.mint
           LEFT JOIN decisions d ON d.id = p.entry_decision_id
           WHERE p.book = ANY(%s) AND p.status = 'open'
           ORDER BY p.opened_at DESC""",
        (list(RH_SPOT_BOOKS),),
    )
    now = datetime.now(timezone.utc)
    default_sl = _fin(mr_status.get("stop_loss_frac"))
    cfg_sl = float(config.RH_MR_STOP_LOSS_FRAC)
    fallback_sl = cfg_sl if cfg_sl > 0 else default_sl
    out = []
    for r in rows:
        ep = _fin(r.get("entry_price"))
        mp = _fin(r.get("last_mark_price")) or ep
        ret_pct = ((mp - ep) / ep * 100.0) if (ep and ep > 0 and mp is not None) else None
        opened = r.get("opened_at")
        held_h = max(0.0, (now - opened).total_seconds() / 3600.0) if opened else None
        strat = str(r.get("strategy") or "")
        spec = mr_1h.STRAT_SPECS.get(strat)
        max_hold_h = float(spec.max_hold_h) if spec else ((_fin(r.get("hold_s")) / 3600.0) if r.get("hold_s") else None)
        row_sl = _fin(r.get("stop_loss_frac"))
        sl_frac = row_sl if row_sl is not None else fallback_sl
        out.append({
            "id": int(r["id"]),
            "book": r["book"],
            "mint": r["mint"],
            "symbol": r["symbol"],
            "strategy": strat or "—",
            "quote_class": str(r.get("quote_class") or "unknown").lower(),
            "entry_px": ep,
            "mark_px": mp,
            "cost_eth": _fin(r.get("cost_sol")) or 0.0,
            "ret_pct": ret_pct,
            "held_h": held_h,
            "max_hold_h": max_hold_h,
            "stop_loss_frac": sl_frac if (sl_frac is not None and sl_frac > 0) else None,
            "opened_at": opened,
        })
    return out


def _hl_paper_book_summary(book: str = "paper_hl_spot") -> dict:
    has_eq = _table_exists("hl_spot_equity")
    has_pos = _table_exists("hl_spot_positions")
    w = (
        q1(
            "SELECT equity_usd, cash_usd, positions_usd, peak_usd, drawdown, realized_usd, n_open, ts "
            "FROM hl_spot_equity WHERE book = %s ORDER BY ts DESC, id DESC LIMIT 1",
            (book,),
        )
        if has_eq
        else None
    ) or {}
    c = (
        q1(
            """SELECT count(*) AS n,
                      COALESCE(sum(realized_usd), 0) AS pnl,
                      count(*) FILTER (WHERE realized_usd > 0) AS wins,
                      COALESCE(sum(realized_usd) FILTER (WHERE realized_usd > 0), 0) AS gross_win,
                      COALESCE(sum(abs(realized_usd)) FILTER (WHERE realized_usd < 0), 0) AS gross_loss
               FROM hl_spot_positions
               WHERE book = %s AND status = 'closed' AND COALESCE(exit_kind, '') <> 'aborted'""",
            (book,),
        )
        if has_pos
        else None
    ) or {}
    if w.get("n_open") is not None:
        n_open = int(w.get("n_open") or 0)
    elif has_pos:
        op = q1("SELECT count(*) AS n FROM hl_spot_positions WHERE book = %s AND status = 'open'", (book,)) or {}
        n_open = int(op.get("n") or 0)
    else:
        n_open = 0
    n_closed = int(c.get("n") or 0)
    wins = int(c.get("wins") or 0)
    gross_win = _fin(c.get("gross_win")) or 0.0
    gross_loss = _fin(c.get("gross_loss")) or 0.0
    pf_infinite = bool(gross_loss == 0 and gross_win > 0)
    pf = (gross_win / gross_loss) if gross_loss > 0 else None
    cap = float(config.HL_SPOT_CAPITAL_USD)
    wealth = _fin(w.get("equity_usd"))
    return {
        "book": book,
        "unit": "USD",
        "capital": cap,
        "wealth": wealth,
        "pnl_since_start": (wealth - cap) if wealth is not None else None,
        "realized_pnl": _fin(c.get("pnl")) or 0.0,
        "drawdown": _fin(w.get("drawdown")),
        "peak": _fin(w.get("peak_usd")),
        "cash_usd": _fin(w.get("cash_usd")),
        "positions_usd": _fin(w.get("positions_usd")) or 0.0,
        "n_open": n_open,
        "closed": n_closed,
        "wins": wins,
        "win_rate": (wins / n_closed) if n_closed > 0 else None,
        "profit_factor": pf if (pf is not None and math.isfinite(pf)) else None,
        "pf_infinite": pf_infinite,
        "ts": w.get("ts"),
    }


def _hl_open_positions(book: str = "paper_hl_spot") -> list[dict]:
    if not _table_exists("hl_spot_positions"):
        return []
    import json
    from ...hl_spot import mr_1h
    rows = q(
        """SELECT id, book, pair, hl_coin, strategy, opened_at,
                  entry_px, mark_px, qty, notional_usd, stop_loss_frac, hold_s, detail
           FROM hl_spot_positions
           WHERE book = %s AND status = 'open'
           ORDER BY opened_at DESC, id DESC""",
        (book,),
    )
    now = datetime.now(timezone.utc)
    cfg_sl = float(config.HL_SPOT_MR_STOP_LOSS_FRAC)
    fallback_sl = cfg_sl if cfg_sl > 0 else None
    out = []
    for r in rows:
        ep = _fin(r.get("entry_px"))
        mp_raw = _fin(r.get("mark_px"))
        mp = mp_raw if (mp_raw is not None and mp_raw > 0) else ep
        ret_pct = ((mp - ep) / ep * 100.0) if (ep and ep > 0 and mp is not None) else None
        opened = r.get("opened_at")
        held_h = max(0.0, (now - opened).total_seconds() / 3600.0) if opened else None
        strat = str(r.get("strategy") or "")
        spec = mr_1h.STRAT_SPECS.get(strat)
        raw_detail = r.get("detail")
        if isinstance(raw_detail, dict):
            detail = raw_detail
        elif raw_detail:
            try:
                parsed = json.loads(raw_detail)
                detail = parsed if isinstance(parsed, dict) else {}
            except (TypeError, ValueError):
                detail = {}
        else:
            detail = {}
        detail_hold_s = _fin(detail.get("hold_s"))
        col_hold_s = _fin(r.get("hold_s"))
        if detail_hold_s is not None and detail_hold_s > 0.0:
            max_hold_h = detail_hold_s / 3600.0
        elif col_hold_s is not None and col_hold_s > 0.0:
            max_hold_h = col_hold_s / 3600.0
        elif spec is not None:
            max_hold_h = spec.max_hold_hours(str(detail.get("timeframe") or "1h"))
        else:
            max_hold_h = None
        row_sl = _fin(r.get("stop_loss_frac"))
        sl_frac = row_sl if row_sl is not None else fallback_sl
        out.append({
            "id": int(r["id"]),
            "book": r["book"],
            "pair": r["pair"],
            "hl_coin": r["hl_coin"],
            "strategy": strat or "—",
            "entry_px": ep,
            "mark_px": mp,
            "qty": _fin(r.get("qty")),
            "notional_usd": _fin(r.get("notional_usd")) or 0.0,
            "ret_pct": _fin(ret_pct),
            "held_h": _fin(held_h),
            "max_hold_h": _fin(max_hold_h),
            "stop_loss_frac": sl_frac if (sl_frac is not None and sl_frac > 0) else None,
            "opened_at": opened,
        })
    return out


def _hl_closed_stats(book: str = "paper_hl_spot", limit: int = 200) -> dict:
    if not _table_exists("hl_spot_positions"):
        return {
            "rows": [],
            "summary": {
                "n": 0,
                "wins": 0,
                "win_rate": None,
                "profit_factor": None,
                "pf_infinite": False,
                "mean_net_bp": None,
                "avg_fee_drag_bp": None,
                "avg_hold_h": None,
                "pnl_usd": 0.0,
            },
            "exit_mix": [],
        }
    net_bp_expr = (
        "COALESCE(net_ret * 10000.0, "
        "CASE WHEN notional_usd > 0 AND realized_usd IS NOT NULL "
        "THEN realized_usd / notional_usd * 10000.0 END)"
    )
    agg = q1(
        f"""SELECT count(*) AS n,
                   count(*) FILTER (WHERE realized_usd > 0) AS wins,
                   COALESCE(sum(realized_usd) FILTER (WHERE realized_usd > 0), 0) AS gross_win,
                   COALESCE(sum(abs(realized_usd)) FILTER (WHERE realized_usd < 0), 0) AS gross_loss,
                   COALESCE(sum(realized_usd), 0) AS pnl_usd,
                   avg({net_bp_expr}) FILTER (WHERE {net_bp_expr} IS NOT NULL) AS mean_net_bp,
                   avg((COALESCE(entry_fee_usd, 0) + COALESCE(exit_fee_usd, 0)) / notional_usd * 10000.0)
                       FILTER (WHERE notional_usd > 0) AS avg_fee_drag_bp,
                   avg(COALESCE(
                       hold_s / 3600.0,
                       CASE WHEN opened_at IS NOT NULL AND closed_at IS NOT NULL
                            THEN GREATEST(0.0, EXTRACT(EPOCH FROM (closed_at - opened_at)) / 3600.0)
                       END
                   )) AS avg_hold_h
            FROM hl_spot_positions
            WHERE book = %s AND status = 'closed' AND COALESCE(exit_kind, '') <> 'aborted'""",
        (book,),
    ) or {}
    em_rows = q(
        f"""SELECT exit_kind AS raw_kind,
                   count(*) AS n,
                   count(*) FILTER (WHERE realized_usd > 0) AS wins,
                   COALESCE(sum(realized_usd), 0) AS pnl_usd,
                   COALESCE(sum({net_bp_expr}) FILTER (WHERE {net_bp_expr} IS NOT NULL), 0) AS ret_bp_sum,
                   count(*) FILTER (WHERE {net_bp_expr} IS NOT NULL) AS ret_bp_n
            FROM hl_spot_positions
            WHERE book = %s AND status = 'closed' AND COALESCE(exit_kind, '') <> 'aborted'
            GROUP BY 1""",
        (book,),
    )
    rows = q(
        """SELECT id, book, pair, hl_coin, strategy, snapshot_id, opened_at, closed_at,
                  entry_px, exit_px, qty, notional_usd, entry_fee_usd, exit_fee_usd,
                  entry_slip_bps, exit_slip_bps, realized_usd, net_ret, hold_s, exit_kind
           FROM hl_spot_positions
           WHERE book = %s AND status = 'closed' AND COALESCE(exit_kind, '') <> 'aborted'
           ORDER BY closed_at DESC NULLS LAST, id DESC
           LIMIT %s""",
        (book, limit),
    )

    exit_mix: dict[str, dict] = {}
    for r in em_rows:
        ex_kind = _classify_exit(r.get("raw_kind"), null_as="unknown")
        em = exit_mix.setdefault(ex_kind, {"kind": ex_kind, "n": 0, "wins": 0, "pnl_usd": 0.0, "ret_bp_sum": 0.0, "ret_bp_n": 0})
        em["n"] += int(r.get("n") or 0)
        em["wins"] += int(r.get("wins") or 0)
        em["pnl_usd"] += _fin(r.get("pnl_usd")) or 0.0
        em["ret_bp_sum"] += _fin(r.get("ret_bp_sum")) or 0.0
        em["ret_bp_n"] += int(r.get("ret_bp_n") or 0)

    out_rows = []
    for r in rows:
        ntl = _fin(r.get("notional_usd")) or 0.0
        real = _fin(r.get("realized_usd"))
        en_fee = _fin(r.get("entry_fee_usd")) or 0.0
        ex_fee = _fin(r.get("exit_fee_usd")) or 0.0
        fees = en_fee + ex_fee
        net_ret = _fin(r.get("net_ret"))
        if net_ret is not None:
            ret_bp = _fin(net_ret * 10_000.0)
        elif ntl > 0 and real is not None:
            ret_bp = _fin(real / ntl * 10_000.0)
        else:
            ret_bp = None
        fee_bp = _fin(fees / ntl * 10_000.0) if ntl > 0 else None
        hold_raw = _fin(r.get("hold_s"))
        hold_h = _fin(hold_raw / 3600.0) if hold_raw is not None else None
        if hold_h is None and r.get("opened_at") and r.get("closed_at"):
            hold_h = _fin(max(0.0, (r["closed_at"] - r["opened_at"]).total_seconds() / 3600.0))
        ex_kind = _classify_exit(r.get("exit_kind"), null_as="unknown")
        out_rows.append({
            "id": int(r["id"]),
            "book": r["book"],
            "pair": r["pair"],
            "hl_coin": r["hl_coin"],
            "strategy": r.get("strategy") or "—",
            "snapshot_id": int(r["snapshot_id"]) if r.get("snapshot_id") is not None else None,
            "opened_at": r.get("opened_at"),
            "closed_at": r.get("closed_at"),
            "entry_px": _fin(r.get("entry_px")),
            "exit_px": _fin(r.get("exit_px")),
            "qty": _fin(r.get("qty")),
            "notional_usd": _fin(ntl),
            "entry_fee_usd": _fin(en_fee),
            "exit_fee_usd": _fin(ex_fee),
            "fees_usd": _fin(fees),
            "entry_slip_bps": _fin(r.get("entry_slip_bps")),
            "exit_slip_bps": _fin(r.get("exit_slip_bps")),
            "realized_usd": real,
            "net_ret": net_ret,
            "net_bp": ret_bp,
            "fee_bp": fee_bp,
            "hold_h": hold_h,
            "exit_kind": ex_kind,
            "raw_exit_kind": r.get("exit_kind"),
        })

    n = int(agg.get("n") or 0)
    wins = int(agg.get("wins") or 0)
    gross_win = _fin(agg.get("gross_win")) or 0.0
    gross_loss = _fin(agg.get("gross_loss")) or 0.0
    exit_list = sorted(
        (
            {
                "kind": v["kind"],
                "n": v["n"],
                "win_rate": (v["wins"] / v["n"]) if v["n"] else None,
                "pnl_usd": _fin(v["pnl_usd"]) or 0.0,
                "mean_net_bp": _fin(v["ret_bp_sum"] / v["ret_bp_n"]) if v["ret_bp_n"] else None,
            }
            for v in exit_mix.values()
        ),
        key=lambda x: -x["n"],
    )
    pf_infinite = bool(gross_loss == 0 and gross_win > 0)
    pf = (gross_win / gross_loss) if gross_loss > 0 else None
    return {
        "rows": out_rows,
        "summary": {
            "n": n,
            "wins": wins,
            "win_rate": (wins / n) if n else None,
            "profit_factor": pf if (pf is not None and math.isfinite(pf)) else None,
            "pf_infinite": pf_infinite,
            "mean_net_bp": _fin(agg.get("mean_net_bp")),
            "avg_fee_drag_bp": _fin(agg.get("avg_fee_drag_bp")),
            "avg_hold_h": _fin(agg.get("avg_hold_h")),
            "pnl_usd": _fin(agg.get("pnl_usd")) or 0.0,
        },
        "exit_mix": exit_list,
    }


def _hl_universe_latest(limit: int = 100) -> list[dict]:
    if not _table_exists("hl_spot_universe_snapshots"):
        return []
    rows = q(
        """SELECT DISTINCT ON (pair)
                  pair, hl_coin, spot_idx, base_token, quote_token,
                  sz_decimals, wei_decimals, mark_px, mid_px, prev_day_px,
                  day_ntl_vlm, day_base_vlm, circulating_supply,
                  spread_bps, l2_depth_usd, eligible, skip_reason, ts
           FROM hl_spot_universe_snapshots
           WHERE ts >= (SELECT max(ts) - interval '2 minutes' FROM hl_spot_universe_snapshots)
           ORDER BY pair, ts DESC"""
    )
    cleaned = [{**r, **{c: _fin(r.get(c)) for c in _UNI_FLOAT_COLS}} for r in rows]
    cleaned.sort(key=lambda r: (not bool(r.get("eligible")), -(r.get("day_ntl_vlm") or 0.0)))
    return cleaned[:limit]


def _hl_inventory() -> dict:
    from ...hl_spot.backfill import inventory_summary
    return inventory_summary()


def _hl_training_ready(inv: dict) -> dict:
    hist = inv.get("history") or {}
    ws = inv.get("ws") or {}
    h1 = hist.get("1h") or {}
    m15 = hist.get("15m") or {}
    m1 = hist.get("1m") or {}
    d1 = hist.get("1d") or {}
    n_pairs = len(inv.get("pairs") or [])
    ws_days = int(ws.get("n_days") or 0)
    bars_1h = int(h1.get("n_bars") or 0)
    bars_1d = int(d1.get("n_bars") or 0)
    bars_15m = int(m15.get("n_bars") or 0)
    bars_1m = int(m1.get("n_bars") or 0)
    has_1h = bars_1h > 0
    has_1d = bars_1d > 0
    has_15m = bars_15m > 0
    return {
        "ready": bool(n_pairs >= 10 and has_1h and has_1d and has_15m),
        "n_pairs": n_pairs,
        "ws_days": ws_days,
        "ws_days_target": 14,
        "bars_1m": bars_1m,
        "bars_15m": bars_15m,
        "bars_1h": bars_1h,
        "bars_1d": bars_1d,
        "has_1h": has_1h,
        "has_1d": has_1d,
        "has_15m": has_15m,
        "total_mb": float(inv.get("total_mb") or 0.0),
    }


@topic("spot.overview", every=5)
def overview(params: dict) -> dict:
    chain = _spot_chain(params)
    if chain == "rh":
        if not config.RH_SPOT_ENABLED:
            return {"enabled": False, "chain": "rh", "message": "Robinhood Chain Spot is disabled (RH_SPOT_ENABLED=0)."}
        mr = _rh_mr_status()
        paper_sum = _rh_book_summary("paper_rh_mr")
        live_sum = _rh_book_summary("live_rh_spot")
        active_book = "live_rh_spot" if (not mr["training_wheels"] and mr["enabled"] and not config.rh_spot_live_prerequisites_missing()) else "paper_rh_mr"
        marks = q(
            "SELECT ts, wealth, drawdown FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 180",
            (active_book,),
        )[::-1]
        closed = _rh_closed_stats(active_book, limit=200)
        open_pos = _rh_open_positions(mr)
        n_open_active = sum(1 for p in open_pos if p["book"] == active_book)
        max_pos = int(config.RH_MR_MAX_POSITIONS)
        return {
            "enabled": True,
            "chain": "rh",
            "active_book": active_book,
            "training_wheels": bool(mr["training_wheels"]),
            "mr_status": mr,
            "books": {"paper_rh_mr": paper_sum, "live_rh_spot": live_sum},
            "wealth_series": [[m["ts"], _fin(m["wealth"])] for m in marks if _fin(m["wealth"]) is not None],
            "drawdown_series": [[m["ts"], _fin(m["drawdown"])] for m in marks if _fin(m["drawdown"]) is not None],
            "stats": {
                **closed["summary"],
                "n_open": n_open_active,
                "max_positions": max_pos,
                "concurrency_label": f"{n_open_active} / {max_pos}" if max_pos > 0 else f"{n_open_active} / ∞",
            },
            "exit_mix": closed["exit_mix"],
            "quote_class": closed["quote_class"],
            "open_positions": open_pos,
            "wallet": wallet_summary("rh_spot"),
            "observer": _observer(),
        }

    # Hyperliquid Spot overview (paper 1h MR + data collection)
    if not config.HL_SPOT_ENABLED:
        return {"enabled": False, "chain": "hl", "message": "Hyperliquid Spot is disabled (HL_SPOT_ENABLED=0)."}
    st, upd = setting("hl_spot_stream_status")
    live_conn, hb_age = _hl_stream_connected(st, upd)
    alive = runtime.sup().alive("hl_spot_stream") or (runs_elsewhere("hl_spot_stream") is not None)
    uni = _hl_universe_latest(limit=500)
    eligible_n = sum(1 for u in uni if u.get("eligible"))
    top10 = sorted(uni, key=lambda r: -(float(r.get("day_ntl_vlm") or 0.0)))[:10]
    inv = _hl_inventory()
    hls_addr = (config.HL_SPOT_WALLET_ADDRESS or "").strip()
    mr = _hl_spot_mr_status()
    paper_book = _hl_paper_book_summary("paper_hl_spot")
    marks = (
        q(
            "SELECT ts, equity_usd, drawdown FROM hl_spot_equity "
            "WHERE book = 'paper_hl_spot' ORDER BY ts DESC, id DESC LIMIT 180"
        )[::-1]
        if _table_exists("hl_spot_equity")
        else []
    )
    closed = _hl_closed_stats("paper_hl_spot", limit=200)
    open_pos = _hl_open_positions("paper_hl_spot")
    n_open_active = len(open_pos)
    max_pos = int(config.HL_SPOT_MR_MAX_POSITIONS)
    mode = "paper" if mr["snapshot_id"] is not None else "collecting"
    return {
        "enabled": True,
        "chain": "hl",
        "mode": mode,
        "stream_status": {
            **st,
            "running": bool(alive),
            "connected": live_conn,
            "connected_raw": bool(st.get("connected")),
            "heartbeat_age_s": _fin(hb_age),
            "updated_at": st.get("updated_at") or (upd.isoformat() if upd else None),
        },
        "universe_summary": {
            "total_usdc_pairs": len(uni),
            "eligible": eligible_n,
            "top_pairs": top10,
        },
        "inventory": inv,
        "wallet": hl_spot_wallet_summary(hls_addr),
        "training_ready": _hl_training_ready(inv),
        "mr_status": mr,
        "paper_book": paper_book,
        "wealth_series": [[m["ts"], _fin(m["equity_usd"])] for m in marks if _fin(m["equity_usd"]) is not None],
        "drawdown_series": [[m["ts"], _fin(m["drawdown"])] for m in marks if _fin(m["drawdown"]) is not None],
        "open_positions": open_pos,
        "stats": {
            **closed["summary"],
            "n_open": n_open_active,
            "max_positions": max_pos,
            "concurrency_label": f"{n_open_active} / {max_pos}" if max_pos > 0 else f"{n_open_active} / ∞",
        },
        "exit_mix": closed["exit_mix"],
        "observer": _observer(),
    }


@topic("spot.trades", every=10)
def trades(params: dict) -> dict:
    chain = _spot_chain(params)
    if chain == "hl":
        if not config.HL_SPOT_ENABLED:
            return {
                "enabled": False,
                "chain": "hl",
                "book": "paper_hl_spot",
                "books": list(HL_SPOT_BOOKS),
                "rows": [],
                "summary": {
                    "n": 0, "wins": 0, "win_rate": None, "profit_factor": None, "pf_infinite": False,
                    "mean_net_bp": None, "avg_fee_drag_bp": None, "avg_hold_h": None, "pnl_usd": 0.0,
                },
                "exit_mix": [],
                "note": "Hyperliquid Spot is disabled (HL_SPOT_ENABLED=0).",
            }
        book = str((params or {}).get("book") or "paper_hl_spot").strip()
        if book not in HL_SPOT_BOOKS:
            raise TopicError(f"unsupported HL spot book {book!r}")
        raw_lim = (params or {}).get("limit")
        try:
            limit = max(1, min(500, int(raw_lim))) if raw_lim is not None else 200
        except (TypeError, ValueError):
            raise TopicError("limit must be an integer") from None
        has_tbl = _table_exists("hl_spot_positions")
        stats = _hl_closed_stats(book, limit=limit)
        if not has_tbl:
            note = "HL Spot positions table is not initialized yet."
        elif not stats["rows"]:
            note = f"No closed trades in {book} yet."
        else:
            note = None
        return {
            "enabled": True,
            "chain": "hl",
            "book": book,
            "books": list(HL_SPOT_BOOKS),
            **stats,
            "note": note,
        }
    if not config.RH_SPOT_ENABLED:
        return {"enabled": False, "chain": "rh", "rows": [], "message": "Robinhood Chain Spot is disabled (RH_SPOT_ENABLED=0)."}
    book = str((params or {}).get("book") or "paper_rh_mr").strip()
    if book not in RH_SPOT_BOOKS:
        raise TopicError(f"unsupported RH spot book {book!r}")
    raw_lim = (params or {}).get("limit")
    try:
        limit = max(1, min(500, int(raw_lim))) if raw_lim is not None else 200
    except (TypeError, ValueError):
        raise TopicError("limit must be an integer") from None
    stats = _rh_closed_stats(book, limit=limit)
    return {
        "enabled": True,
        "chain": "rh",
        "book": book,
        "books": list(RH_SPOT_BOOKS),
        **stats,
    }


@topic("spot.model", every=15)
def model(params: dict) -> dict:
    chain = _spot_chain(params)
    if chain == "hl":
        inv = _hl_inventory() if config.HL_SPOT_ENABLED else {"history": {}, "ws": {}, "total_mb": 0.0, "pairs": []}
        ready = _hl_training_ready(inv)
        checklist = [
            {"item": "USDC spot pairs tracked (≥ 10)", "ok": ready["n_pairs"] >= 10, "detail": f"{ready['n_pairs']} pairs"},
            {"item": "1d native candle backfill", "ok": ready["has_1d"], "detail": f"{ready['bars_1d']:,} bars"},
            {"item": "1h native candle backfill", "ok": ready["has_1h"], "detail": f"{ready['bars_1h']:,} bars"},
            {"item": "15m native candle backfill", "ok": ready["has_15m"], "detail": f"{ready['bars_15m']:,} bars"},
            {"item": "Live WS Parquet history (info)", "ok": ready["ws_days"] >= ready["ws_days_target"], "detail": f"{ready['ws_days']} / {ready['ws_days_target']} days"},
            {"item": "1m native candle backfill (info)", "ok": ready["bars_1m"] > 0, "detail": f"{ready['bars_1m']:,} bars"},
        ]
        if not config.HL_SPOT_ENABLED:
            return {
                "enabled": False,
                "chain": "hl",
                "mode": "collecting",
                "inventory": inv,
                "training_ready": ready,
                "checklist": checklist,
                "note": "Hyperliquid Spot is disabled (HL_SPOT_ENABLED=0).",
                "training_running": False,
                "last_error": _LAST_HL_MR_ERROR,
                "snapshot": None,
                "by_timeframe": None,
                "per_strategy": None,
                "candidates": [],
                "diagnostics": [],
                "artifact_error": None,
                "history": [],
                "observer": _observer(),
            }
        from ...hl_spot import mr_1h
        with transaction() as conn:
            latest = mr_1h.latest_current(conn, require_deployable=True) or mr_1h.latest_current(conn, require_deployable=False)
            hist_rows = conn.execute(
                "SELECT id, ts, path, sha256, note FROM brain_snapshots WHERE kind = %s ORDER BY id DESC LIMIT 25",
                (mr_1h.SNAPSHOT_KIND,),
            ).fetchall()
        note = (latest or {}).get("note") or {}
        candidates = []
        diagnostics = []
        artifact_error = None
        art_ps = None
        by_timeframe = None
        art_cfg: dict = {}
        if latest and latest.get("path"):
            try:
                art = mr_1h.load_verified_artifact(latest["path"], expected_sha256=latest.get("sha256"), allow_root=config.BRAIN_DIR)
                candidates = list(art.get("candidates") or [])
                diagnostics = list(art.get("diagnostics") or [])
                if isinstance(art.get("per_strategy"), dict):
                    art_ps = art["per_strategy"]
                if isinstance(art.get("by_timeframe"), dict):
                    by_timeframe = art["by_timeframe"]
                if isinstance(art.get("config"), dict):
                    art_cfg = art["config"]
            except Exception as e:
                artifact_error = scrub(f"{type(e).__name__}: {e}")[:240]
        note_ps = note.get("per_strategy") if isinstance(note.get("per_strategy"), dict) else None
        if art_ps is not None:
            per_strategy = {
                s: {**((note_ps or {}).get(s) or {}), **(art_ps[s] if isinstance(art_ps[s], dict) else {})}
                for s in art_ps
            }
        else:
            per_strategy = note_ps
        history = []
        for r in hist_rows:
            rn = mr_1h._note_dict(r["note"])
            history.append({
                "id": int(r["id"]),
                "ts": r["ts"],
                "deployable": bool(rn.get("deployable")),
                "timeframe": rn.get("timeframe"),
                "strategy": rn.get("strategy"),
                "stop_loss_frac": rn.get("stop_loss_frac"),
                "reason": rn.get("reason"),
                "per_strategy": rn.get("per_strategy"),
            })
        mode = "paper" if latest is not None else "collecting"
        return {
            "enabled": True,
            "chain": "hl",
            "mode": mode,
            "inventory": inv,
            "training_ready": ready,
            "checklist": checklist,
            "note": None if latest is not None else "No current hl_spot_mr_1h snapshot yet — run training once 1h backfill data is ready.",
            "training_running": _is_proc_running(_HL_MR_PROC) or _HL_MR_TRAIN_LOCK.locked(),
            "last_error": _LAST_HL_MR_ERROR,
            "snapshot": {
                "id": latest["id"],
                "ts": latest["ts"],
                "deployable": bool(note.get("deployable")),
                "timeframe": note.get("timeframe"),
                "top_n": note.get("top_n") if note.get("top_n") is not None else art_cfg.get("top_n"),
                "strategy": note.get("strategy"),
                "stop_loss_frac": note.get("stop_loss_frac"),
                "reason": note.get("reason"),
                "note": note,
            } if latest else None,
            "by_timeframe": by_timeframe,
            "per_strategy": per_strategy,
            "candidates": candidates,
            "diagnostics": diagnostics,
            "artifact_error": artifact_error,
            "history": history,
            "observer": _observer(),
        }
    if not config.RH_SPOT_ENABLED:
        return {"enabled": False, "chain": "rh", "message": "Robinhood Chain Spot is disabled (RH_SPOT_ENABLED=0)."}
    from ...rh import mr_1h
    with transaction() as conn:
        latest = mr_1h.latest_current(conn, require_deployable=True) or mr_1h.latest_current(conn, require_deployable=False)
        hist_rows = conn.execute(
            "SELECT id, ts, path, sha256, note FROM brain_snapshots WHERE kind = %s ORDER BY id DESC LIMIT 25",
            (mr_1h.SNAPSHOT_KIND,),
        ).fetchall()
    note = (latest or {}).get("note") or {}
    candidates = []
    diagnostics = []
    artifact_error = None
    if latest and latest.get("path"):
        try:
            art = mr_1h.load_verified_artifact(latest["path"], expected_sha256=latest.get("sha256"), allow_root=config.BRAIN_DIR)
            candidates = list(art.get("candidates") or [])
            diagnostics = list(art.get("diagnostics") or [])
        except Exception as e:
            artifact_error = scrub(f"{type(e).__name__}: {e}")[:240]
    history = []
    for r in hist_rows:
        rn = mr_1h._note_dict(r["note"])
        history.append({
            "id": int(r["id"]),
            "ts": r["ts"],
            "deployable": bool(rn.get("deployable")),
            "strategy": rn.get("strategy"),
            "stop_loss_frac": rn.get("stop_loss_frac"),
            "reason": rn.get("reason"),
            "per_strategy": rn.get("per_strategy"),
        })
    return {
        "enabled": True,
        "chain": "rh",
        "training_running": _is_proc_running(_RH_MR_PROC) or _RH_MR_TRAIN_LOCK.locked(),
        "last_error": _LAST_RH_MR_ERROR,
        "snapshot": {
            "id": latest["id"],
            "ts": latest["ts"],
            "deployable": bool(note.get("deployable")),
            "strategy": note.get("strategy"),
            "stop_loss_frac": note.get("stop_loss_frac"),
            "reason": note.get("reason"),
            "note": note,
        } if latest else None,
        "per_strategy": note.get("per_strategy"),
        "candidates": candidates,
        "diagnostics": diagnostics,
        "artifact_error": artifact_error,
        "history": history,
        "observer": _observer(),
    }


@topic("spot.data", every=15)
def data(params: dict) -> dict:
    chain = _spot_chain(params)
    if chain == "rh":
        if not config.RH_SPOT_ENABLED:
            return {"enabled": False, "chain": "rh", "message": "Robinhood Chain Spot is disabled (RH_SPOT_ENABLED=0)."}
        rng = q1(
            """SELECT count(*) AS n_min,
                      count(DISTINCT (mint, date_trunc('hour', ts))) AS n_hours,
                      count(DISTINCT mint) AS n_mints,
                      min(ts) AS earliest,
                      max(ts) AS latest
               FROM rh_minutes"""
        ) or {}
        qdist = q(
            """SELECT COALESCE(NULLIF(quote_class, ''), 'unknown') AS quote_class,
                      count(DISTINCT mint) AS n_mints,
                      count(*) AS n_minutes
               FROM rh_minutes
               GROUP BY 1
               ORDER BY 3 DESC"""
        )
        ix, ix_at = setting("rh_stream_status")
        return {
            "enabled": True,
            "chain": "rh",
            "minutes": {
                "n_minutes": int(rng.get("n_min") or 0),
                "n_hours": int(rng.get("n_hours") or 0),
                "n_mints": int(rng.get("n_mints") or 0),
                "earliest": rng.get("earliest"),
                "latest": rng.get("latest"),
            },
            "quote_class": qdist,
            "indexer": {**ix, "updated_at": ix_at.isoformat() if ix_at else None} if ix else None,
        }

    if not config.HL_SPOT_ENABLED:
        return {"enabled": False, "chain": "hl", "message": "Hyperliquid Spot is disabled (HL_SPOT_ENABLED=0)."}
    st, upd = setting("hl_spot_stream_status")
    live_conn, hb_age = _hl_stream_connected(st, upd)
    alive = runtime.sup().alive("hl_spot_stream") or (runs_elsewhere("hl_spot_stream") is not None)
    runs = (
        q("SELECT id, started_at, finished_at, status, intervals, n_pairs, n_bars, error, detail FROM hl_spot_backfill_runs ORDER BY id DESC LIMIT 20")
        if _table_exists("hl_spot_backfill_runs")
        else []
    )
    uni = _hl_universe_latest(limit=500)
    inv = _hl_inventory()
    return {
        "enabled": True,
        "chain": "hl",
        "stream_status": {
            **st,
            "running": bool(alive),
            "connected": live_conn,
            "connected_raw": bool(st.get("connected")),
            "heartbeat_age_s": _fin(hb_age),
            "updated_at": st.get("updated_at") or (upd.isoformat() if upd else None),
        },
        "backfill_runs": runs,
        "universe": uni,
        "inventory": inv,
        "backfill_running": _is_proc_running(_HL_SPOT_PROC) or _HL_SPOT_BF_LOCK.locked(),
        "last_error": _LAST_HL_BF_ERROR,
        "observer": _observer(),
    }


def _require_loopback(what: str) -> None:
    if _observer():
        raise runtime.ObserverMode(f"this console only observes (fly-trader ui --observe): {what} from the console that hosts the workers")


@action("spot.train_rh_mr")
def train_rh_mr(body: dict) -> dict:
    """Spawn ``fly_trader rh-train-mr`` as a background subprocess (loopback-only, single-flight)."""
    global _RH_MR_PROC, _LAST_RH_MR_ERROR
    _require_loopback("train RH 1h MR")
    raw_hd = (body or {}).get("holdout_days", 45)
    if isinstance(raw_hd, bool) or not isinstance(raw_hd, int) or not (1 <= raw_hd <= 180):
        raise ActionError("holdout_days must be an integer between 1 and 180", 400)
    if not _RH_MR_TRAIN_LOCK.acquire(blocking=False):
        raise ActionError("RH 1h MR training is already running.")
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = config.LOG_DIR / "rh_train_mr.log"
        cmd = [sys.executable, "-m", "fly_trader", "rh-train-mr", "--holdout-days", str(raw_hd)]
        _LAST_RH_MR_ERROR = None
        with open(log_path, "ab") as out:
            proc = subprocess.Popen(
                cmd,
                cwd=str(config.REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _RH_MR_PROC = proc
    except Exception:
        _RH_MR_TRAIN_LOCK.release()
        raise

    def _wait():
        global _RH_MR_PROC, _LAST_RH_MR_ERROR
        try:
            rc = proc.wait()
            if rc != 0:
                msg = f"RH 1h MR training exited with code {rc} (see {log_path.name})"
                _LAST_RH_MR_ERROR = msg
                log.error("%s (pid=%s)", msg, proc.pid)
                record_event("error", "spot", msg, {"rc": rc, "pid": proc.pid, "log": str(log_path)})
            else:
                _LAST_RH_MR_ERROR = None
        except Exception as e:
            msg = scrub(f"RH 1h MR training wait error: {type(e).__name__}: {e}")[:240]
            _LAST_RH_MR_ERROR = msg
            log.exception("RH 1h MR training wait failed")
            record_event("error", "spot", msg, {"pid": proc.pid})
        finally:
            _RH_MR_PROC = None
            _RH_MR_TRAIN_LOCK.release()

    try:
        threading.Thread(target=_wait, daemon=True, name="spot_rh_mr_wait").start()
    except Exception:
        _RH_MR_PROC = None
        _RH_MR_TRAIN_LOCK.release()
        raise
    record_event("info", "spot", "started RH 1h MR training", {"holdout_days": raw_hd, "pid": proc.pid})
    return {"message": f"Started RH 1h MR training in background (holdout {raw_hd}d, pid {proc.pid}).", "pid": proc.pid}


@action("spot.train_hl_spot_mr")
def train_hl_spot_mr(body: dict) -> dict:
    """Spawn ``fly_trader hl-spot-train-mr`` as a background subprocess (loopback-only, single-flight)."""
    global _HL_MR_PROC, _LAST_HL_MR_ERROR
    _require_loopback("train HL Spot MR")
    b = body or {}
    raw_tfs = b.get("timeframes", "15m,1h,4h,1d")
    if isinstance(raw_tfs, str):
        tf_parts = [t.strip() for t in raw_tfs.split(",") if t.strip()]
    elif isinstance(raw_tfs, list) and all(isinstance(x, str) for x in raw_tfs):
        tf_parts = [t.strip() for t in raw_tfs if t.strip()]
    else:
        raise ActionError("timeframes must be a comma-separated string or list of strings", 400)
    if not tf_parts:
        raise ActionError("timeframes cannot be empty", 400)
    bad_tfs = [t for t in tf_parts if t not in _ALLOWED_TIMEFRAMES]
    if bad_tfs:
        raise ActionError(
            f"unsupported timeframe(s): {', '.join(bad_tfs)} (expected subset of 15m, 1h, 4h, 1d)",
            400,
        )
    # Deduplicate preserving order
    tf_dedup = list(dict.fromkeys(tf_parts))
    tf_arg = ",".join(tf_dedup)

    raw_top_n = b.get("top_n")
    if raw_top_n is not None:
        if isinstance(raw_top_n, bool) or not isinstance(raw_top_n, int) or not (5 <= raw_top_n <= 30):
            raise ActionError("top_n must be an integer between 5 and 30", 400)

    raw_hd = b.get("holdout_days")
    if raw_hd is not None:
        if isinstance(raw_hd, bool) or not isinstance(raw_hd, int) or not (1 <= raw_hd <= 180):
            raise ActionError("holdout_days must be an integer between 1 and 180", 400)

    if not _HL_MR_TRAIN_LOCK.acquire(blocking=False):
        raise ActionError("HL Spot MR training is already running.")
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = config.LOG_DIR / "hl_spot_train_mr.log"
        cmd = [sys.executable, "-m", "fly_trader", "hl-spot-train-mr", "--timeframes", tf_arg]
        if raw_top_n is not None:
            cmd.extend(["--top-n", str(raw_top_n)])
        if raw_hd is not None:
            cmd.extend(["--holdout-days", str(raw_hd)])
        _LAST_HL_MR_ERROR = None
        with open(log_path, "ab") as out:
            proc = subprocess.Popen(
                cmd,
                cwd=str(config.REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _HL_MR_PROC = proc
    except Exception:
        _HL_MR_TRAIN_LOCK.release()
        raise

    def _wait():
        global _HL_MR_PROC, _LAST_HL_MR_ERROR
        try:
            rc = proc.wait()
            if rc != 0:
                msg = f"HL Spot MR training exited with code {rc} (see {log_path.name})"
                _LAST_HL_MR_ERROR = msg
                log.error("%s (pid=%s)", msg, proc.pid)
                record_event("error", "spot", msg, {"rc": rc, "pid": proc.pid, "log": str(log_path)})
            else:
                _LAST_HL_MR_ERROR = None
        except Exception as e:
            msg = scrub(f"HL Spot MR training wait error: {type(e).__name__}: {e}")[:240]
            _LAST_HL_MR_ERROR = msg
            log.exception("HL Spot MR training wait failed")
            record_event("error", "spot", msg, {"pid": proc.pid})
        finally:
            _HL_MR_PROC = None
            _HL_MR_TRAIN_LOCK.release()

    try:
        threading.Thread(target=_wait, daemon=True, name="spot_hl_mr_wait").start()
    except Exception:
        _HL_MR_PROC = None
        _HL_MR_TRAIN_LOCK.release()
        raise
    hd_desc = f"{raw_hd}d" if raw_hd is not None else "timeframe-native"
    top_desc = f", top_n {raw_top_n}" if raw_top_n is not None else ""
    record_event(
        "info",
        "spot",
        "started HL Spot MR training",
        {"timeframes": tf_arg, "top_n": raw_top_n, "holdout_days": raw_hd, "pid": proc.pid},
    )
    return {
        "message": f"Started HL Spot MTF training in background (tf={tf_arg}{top_desc}, holdout {hd_desc}, pid {proc.pid}).",
        "pid": proc.pid,
        "timeframes": tf_dedup,
        "top_n": raw_top_n,
        "holdout_days": raw_hd,
    }


@action("spot.hl_backfill")
def hl_backfill(body: dict) -> dict:
    """Spawn ``fly_trader hl-spot-backfill`` as a background subprocess (loopback-only, single-flight)."""
    global _HL_SPOT_PROC, _LAST_HL_BF_ERROR
    _require_loopback("run HL Spot backfill")
    intervals = (body or {}).get("intervals")
    pairs = (body or {}).get("pairs")
    min_vol = (body or {}).get("min_vol")
    max_pairs = (body or {}).get("max_pairs")
    cmd = [sys.executable, "-m", "fly_trader", "hl-spot-backfill"]
    if intervals is not None:
        if not isinstance(intervals, (str, list)):
            raise ActionError("intervals must be a string or list of strings", 400)
        parts = [str(x).strip() for x in (intervals if isinstance(intervals, list) else intervals.split(",")) if str(x).strip()]
        if not parts:
            raise ActionError("intervals cannot be empty", 400)
        allowed_ivs = {"1m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"}
        bad = [p for p in parts if p not in allowed_ivs]
        if bad:
            raise ActionError(f"unsupported interval(s): {', '.join(bad)}", 400)
        cmd.extend(["--intervals", ",".join(parts)])
    if pairs is not None:
        if not isinstance(pairs, (str, list)):
            raise ActionError("pairs must be a string or list of strings", 400)
        p_parts = [str(x).strip() for x in (pairs if isinstance(pairs, list) else pairs.split(",")) if str(x).strip()]
        if len(p_parts) > 200:
            raise ActionError("pairs cannot exceed 200 entries", 400)
        bad_pairs = [p for p in p_parts if p.startswith("-") or not _PAIR_RE.fullmatch(p)]
        if bad_pairs:
            raise ActionError(f"invalid pair(s): {', '.join(bad_pairs[:5])}", 400)
        if p_parts:
            cmd.append(f"--pairs={','.join(p_parts)}")
    if min_vol is not None:
        if isinstance(min_vol, bool) or not isinstance(min_vol, (int, float)) or not math.isfinite(float(min_vol)) or float(min_vol) < 0:
            raise ActionError("min_vol must be a finite number >= 0", 400)
        cmd.extend(["--min-vol", f"{float(min_vol):g}"])
    if max_pairs is not None:
        if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) or not (1 <= max_pairs <= 500):
            raise ActionError("max_pairs must be an integer between 1 and 500", 400)
        cmd.extend(["--max-pairs", str(max_pairs)])
    if not _HL_SPOT_BF_LOCK.acquire(blocking=False):
        raise ActionError("HL Spot backfill is already running.")
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = config.LOG_DIR / "hl_spot_backfill.log"
        _LAST_HL_BF_ERROR = None
        with open(log_path, "ab") as out:
            proc = subprocess.Popen(
                cmd,
                cwd=str(config.REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _HL_SPOT_PROC = proc
    except Exception:
        _HL_SPOT_BF_LOCK.release()
        raise

    def _wait():
        global _HL_SPOT_PROC, _LAST_HL_BF_ERROR
        try:
            rc = proc.wait()
            if rc != 0:
                msg = f"HL Spot backfill exited with code {rc} (see {log_path.name})"
                _LAST_HL_BF_ERROR = msg
                log.error("%s (pid=%s)", msg, proc.pid)
                record_event("error", "spot", msg, {"rc": rc, "pid": proc.pid, "log": str(log_path)})
            else:
                _LAST_HL_BF_ERROR = None
        except Exception as e:
            msg = scrub(f"HL Spot backfill wait error: {type(e).__name__}: {e}")[:240]
            _LAST_HL_BF_ERROR = msg
            log.exception("HL Spot backfill wait failed")
            record_event("error", "spot", msg, {"pid": proc.pid})
        finally:
            _HL_SPOT_PROC = None
            _HL_SPOT_BF_LOCK.release()

    try:
        threading.Thread(target=_wait, daemon=True, name="spot_hl_bf_wait").start()
    except Exception:
        _HL_SPOT_PROC = None
        _HL_SPOT_BF_LOCK.release()
        raise
    record_event("info", "spot", "started HL Spot backfill", {"pid": proc.pid, "cmd": cmd[3:]})
    return {"message": f"Started HL Spot backfill in background (pid {proc.pid}).", "pid": proc.pid}
