"""Single source of truth for per-book and per-chain memecoin statistics (Overview, Home, Trades, RH/Elysium wallets).

Every UI surface and total reads from these helpers rather than issuing its own SQL or recomputing win rates, open
counts, exposure, or P&L locally. Live wallet money comes strictly from ``ops/wallets.money``.
"""
from __future__ import annotations

import math
from datetime import datetime

CLOSED_FILTER = "status = 'closed' AND COALESCE(forced_exit_kind, '') <> 'aborted'"


def _fin(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def latest_mark(conn, book: str) -> dict | None:
    """Newest ``wealth_marks`` row for ``book``, or None before its first mark."""
    r = conn.execute(
        "SELECT wealth, exposure, n_open, drawdown, ts, positions_value "
        "FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 1",
        (book,),
    ).fetchone()
    return dict(r) if r else None


def open_summary(conn, book: str) -> dict:
    """Authoritative open position count and total cost straight from ``positions`` (never lagging ``wealth_marks``)."""
    r = conn.execute(
        "SELECT count(*) AS n, COALESCE(sum(cost_sol), 0) AS cost "
        "FROM positions WHERE book = %s AND status = 'open'",
        (book,),
    ).fetchone()
    return {"n": int(r["n"]), "cost": float(r["cost"])}


def closed_summary(conn, book: str, *, since: datetime | None = None, require_positive_cost: bool = False) -> dict:
    """Closed non-aborted trade stats for ``book`` (optionally from ``since`` or restricted to ``cost_sol > 0``)."""
    clauses = [f"book = %s AND {CLOSED_FILTER}"]
    args: list = [book]
    if since is not None:
        clauses.append("closed_at >= %s")
        args.append(since)
    if require_positive_cost:
        clauses.append("cost_sol > 0")
    r = conn.execute(
        f"SELECT count(*) AS n, sum(realized_sol) AS pnl, COALESCE(sum(cost_sol), 0) AS cost, "
        f"avg(realized_sol / NULLIF(cost_sol, 0)) AS avg_ret, "
        f"count(*) FILTER (WHERE realized_sol > 0) AS wins "
        f"FROM positions WHERE {' AND '.join(clauses)}",
        args,
    ).fetchone()
    n, wins = int(r["n"] or 0), int(r["wins"] or 0)
    cost = float(r["cost"] or 0.0)
    pnl = _fin(r["pnl"])
    return {
        "n": n,
        "wins": wins,
        "win_rate": (wins / n) if n else None,
        "pnl": pnl,
        "cost": cost,
        "ret": (pnl / cost) if (pnl is not None and cost > 0) else (0.0 if require_positive_cost else None),
        "avg_ret": _fin(r["avg_ret"]),
    }


_UNSET = object()


def money_summary(conn, mk, book: str, *, live: bool | None = None, wallet_money: object = _UNSET) -> dict:
    """Canonical per-book summary used by Overview, Home, and Trades (single source of truth)."""
    is_live = (book == mk.live_book) if live is None else bool(live)
    mark = latest_mark(conn, book)
    open_s = open_summary(conn, book)
    closed_s = closed_summary(conn, book)
    if is_live:
        if wallet_money is _UNSET:
            from . import wallets
            wallet = wallets.money(mk)
        else:
            wallet = wallet_money
    else:
        wallet = None
    cap = float(wallet["start"]) if wallet else float(mk.capital())
    wealth = _fin(mark.get("wealth")) if mark else None
    exposure = _fin(mark.get("exposure")) if (mark and mark.get("exposure") is not None) else open_s["cost"]
    drawdown = _fin(mark.get("drawdown")) if mark else None
    realized = _fin(wallet["realized"]) if wallet else closed_s["pnl"]
    pnl_since_start = _fin(wallet["pnl_since_start"]) if wallet else ((wealth - cap) if wealth is not None else None)
    return {
        "book": book,
        "live": is_live,
        "mark": mark or {},
        "marked": mark is not None,
        "capital": cap,
        "wealth": wealth,
        "exposure": exposure,
        "drawdown": drawdown,
        "n_open": open_s["n"],
        "open_cost": open_s["cost"],
        "closed": closed_s["n"],
        "wins": closed_s["wins"],
        "win_rate": closed_s["win_rate"],
        "avg_ret": closed_s["avg_ret"],
        "closed_pnl": closed_s["pnl"],
        "realized": realized,
        "pnl_since_start": pnl_since_start,
    }
