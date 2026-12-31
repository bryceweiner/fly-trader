"""Single source of truth for per-book and per-chain memecoin statistics (Overview, Home, Trades, RH/Elysium wallets).

Every UI surface and total reads from these helpers rather than issuing its own SQL or recomputing win rates, open
counts, exposure, or P&L locally. Live wallet money comes strictly from ``ops/wallets.money``.
"""
from __future__ import annotations

import math
from datetime import datetime

def closed_filter(alias: str = "") -> str:
    """Canonical SQL predicate for closed non-aborted positions (optionally table-aliased, e.g. ``'p'``)."""
    p = f"{alias}." if alias else ""
    return f"{p}status = 'closed' AND COALESCE({p}forced_exit_kind, '') <> 'aborted'"


CLOSED_FILTER = closed_filter()


def _fin(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def position_metrics(
    *,
    status: str,
    cost_sol,
    entry_price=None,
    last_mark_price=None,
    realized_sol=None,
    initial_cost_sol=None,
) -> dict[str, float | None]:
    """Canonical per-position cost, current/exit value, P&L, and return fraction (single source of truth).

    - Open positions: ``cost`` is the remaining open ``cost_sol``; when ``entry_price > 0`` and ``last_mark_price >= 0``
      are finite, ``ret = last_mark_price / entry_price - 1``, ``value = cost * (last_mark_price / entry_price)``, and
      ``pnl = value - cost`` (gross marked).
    - Closed positions: ``cost`` is ``COALESCE(initial_cost_sol, cost_sol)`` (falling back to ``cost_sol``); when
      ``realized_sol`` is finite, ``value = cost + realized_sol``, ``pnl = realized_sol``, and
      ``ret = realized_sol / cost`` when ``cost > 0``.
    """
    if status == "open":
        cost = _fin(cost_sol)
        ep = _fin(entry_price)
        mp = _fin(last_mark_price)
        if cost is not None and cost > 0 and ep is not None and ep > 0 and mp is not None and mp >= 0:
            ratio = mp / ep
            ret = ratio - 1.0
            value = cost * ratio
            pnl = value - cost
            if math.isfinite(value) and math.isfinite(ret) and math.isfinite(pnl):
                return {"cost": cost, "value": value, "pnl": pnl, "ret": ret}
        return {"cost": cost, "value": None, "pnl": None, "ret": None}
    init_c = _fin(initial_cost_sol)
    cost = init_c if (init_c is not None and init_c > 0) else _fin(cost_sol)
    real = _fin(realized_sol)
    if cost is not None and real is not None:
        value = cost + real
        ret = (real / cost) if cost > 0 else None
        return {
            "cost": cost,
            "value": value if math.isfinite(value) else None,
            "pnl": real,
            "ret": ret if (ret is not None and math.isfinite(ret)) else None,
        }
    return {"cost": cost, "value": None, "pnl": real, "ret": None}


def latest_mark(conn, book: str) -> dict | None:
    """Newest ``wealth_marks`` row for ``book``, or None before its first mark."""
    r = conn.execute(
        "SELECT wealth, peak, sol_free, exposure, n_open, drawdown, ts, positions_value "
        "FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 1",
        (book,),
    ).fetchone()
    return dict(r) if r else None


def open_summary(conn, book: str) -> dict:
    """Authoritative open position count, total cost, and partial realized P&L straight from ``positions`` (never lagging ``wealth_marks``)."""
    r = conn.execute(
        "SELECT count(*) AS n, COALESCE(sum(cost_sol), 0) AS cost, "
        "sum(realized_sol) FILTER (WHERE realized_sol IS NOT NULL) AS realized "
        "FROM positions WHERE book = %s AND status = 'open'",
        (book,),
    ).fetchone()
    return {"n": int(r["n"]), "cost": float(r["cost"]), "realized": _fin(r.get("realized") if isinstance(r, dict) else None)}


def closed_summary(conn, book: str, *, since: datetime | None = None, require_positive_cost: bool = False) -> dict:
    """Closed non-aborted trade stats for ``book`` (optionally from ``since`` or restricted to positive initial cost)."""
    clauses = [f"book = %s AND {CLOSED_FILTER}"]
    args: list = [book]
    if since is not None:
        clauses.append("closed_at >= %s")
        args.append(since)
    if require_positive_cost:
        clauses.append("COALESCE(initial_cost_sol, cost_sol) > 0")
    r = conn.execute(
        f"SELECT count(*) AS n, sum(realized_sol) AS pnl, COALESCE(sum(COALESCE(initial_cost_sol, cost_sol)), 0) AS cost, "
        f"avg(realized_sol / NULLIF(COALESCE(initial_cost_sol, cost_sol), 0)) AS avg_ret, "
        f"count(*) FILTER (WHERE realized_sol > 0) AS wins, "
        f"COALESCE(sum(realized_sol) FILTER (WHERE realized_sol > 0), 0) AS gross_win, "
        f"COALESCE(sum(abs(realized_sol)) FILTER (WHERE realized_sol < 0), 0) AS gross_loss "
        f"FROM positions WHERE {' AND '.join(clauses)}",
        args,
    ).fetchone()
    n, wins = int(r["n"] or 0), int(r["wins"] or 0)
    cost = float(r["cost"] or 0.0)
    pnl = _fin(r["pnl"])
    gross_win = _fin(r["gross_win"]) or 0.0
    gross_loss = _fin(r["gross_loss"]) or 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else None
    return {
        "n": n,
        "wins": wins,
        "win_rate": (wins / n) if n else None,
        "pnl": pnl,
        "cost": cost,
        "ret": (pnl / cost) if (pnl is not None and cost > 0) else (0.0 if require_positive_cost else None),
        "avg_ret": _fin(r["avg_ret"]),
        "gross_win": gross_win,
        "gross_loss": gross_loss,
        "profit_factor": pf if (pf is not None and math.isfinite(pf)) else None,
    }


_UNSET = object()


def money_summary(
    conn,
    mk,
    book: str,
    *,
    live: bool | None = None,
    wallet_money: object = _UNSET,
    capital: float | None = None,
) -> dict:
    """Canonical per-book summary used by Overview, Home, Trades, and Spot (single source of truth)."""
    live_books = getattr(mk, "all_live_books", (mk.live_book,))
    is_live = (book in live_books) if live is None else bool(live)
    mark = latest_mark(conn, book)
    open_s = open_summary(conn, book)
    closed_s = closed_summary(conn, book)
    if is_live:
        if wallet_money is _UNSET:
            from . import wallets
            wallet = wallets.money(mk) if book == mk.live_book else wallets.money(mk, book=book)
        else:
            wallet = wallet_money
    else:
        wallet = None
    if capital is not None:
        default_cap = float(capital)
    elif book in ("paper_rh_mr", "live_rh_spot"):
        from .. import config
        default_cap = float(config.RH_SPOT_CAPITAL_ETH)
    else:
        default_cap = float(mk.capital())
    cap = float(wallet["start"]) if wallet else default_cap
    wealth = _fin(mark.get("wealth")) if mark else None
    if open_s["n"] == 0:
        exposure = 0.0
    else:
        mark_exp = _fin(mark.get("exposure")) if mark else None
        exposure = mark_exp if mark_exp is not None else open_s["cost"]
    drawdown = _fin(mark.get("drawdown")) if mark else None
    if wallet:
        realized = _fin(wallet["realized"])
    elif not is_live:
        open_real = open_s.get("realized")
        if closed_s["pnl"] is not None or open_real is not None:
            realized = float(closed_s["pnl"] or 0.0) + float(open_real or 0.0)
        else:
            realized = None
    else:
        realized = closed_s["pnl"]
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
        "profit_factor": closed_s["profit_factor"],
        "closed_pnl": closed_s["pnl"],
        "realized": realized,
        "pnl_since_start": pnl_since_start,
    }
