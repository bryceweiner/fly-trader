"""Trades: closed trades with their results, the decision log (every buy, sell, already-held skip and pick not taken)
and fills, for either memecoin chain."""
from __future__ import annotations

from ... import markets
from ...db.connection import transaction
from ...db.queries import q
from ...ops.book_stats import CLOSED_FILTER, money_summary, position_metrics
from ...ops.wallets import dexscreener, explorer, money
from ..hub import TopicError, topic
from ..state import system_state, labels, market_param
from .ticker import action_of, evm_live_fills, held_why, is_held

# The decision log's "Show" pills: matched dynamically by suffix across all chains (*_enter / *_add / enter / add for
# Bought, *_exit / exit for Sold) so Solana, Robinhood Chain, Elysium, and re-pick adds are never dropped.
# ``blocked`` rows split by ``rail == 'held'`` (Already held) vs everything else (Not taken).
KINDS = ("Bought", "Sold", "Not taken", "Already held")
ACTION_LABEL = {"bought": "Bought", "added": "Added", "sold": "Sold", "already held": "Already held", "not taken": "Not taken"}
LIMIT = 300


def _book(params: dict, mk: markets.MarketSpec) -> str:
    """The book asked for when it belongs to this chain, else the chain's money book (ui/state.system_state: the wallet's
    while live money trades, else the paper book in the seat) — the Streamlit page reset its remembered book the same way
    when the chain changed under it."""
    b = params.get("book")
    excluded = set(mk.extra_books) | set(mk.extra_live_books)
    if not isinstance(b, str) or not b or len(b) > 64 or b in excluded or markets.for_book(b) is not mk:
        return system_state(mk)["money_book"]
    return b


@topic("trades.books", every=30)
def books(params: dict) -> dict:
    """The Book picker: the chain's own books first (even before their first trade), then any other book seen in
    positions or fills that belongs to this chain (replay_* test books count as Solana's)."""
    mk = market_param(params)
    seen = [r["book"] for r in q("SELECT DISTINCT book FROM positions UNION SELECT DISTINCT book FROM fills ORDER BY 1")]
    excluded = set(mk.extra_books) | set(mk.extra_live_books)
    out = list(mk.books) + [b for b in seen if b not in mk.books and b not in excluded and markets.for_book(b) is mk]
    s = system_state(mk); live = bool(s.get("live_wallet", s["live_money"]))     # the page opens on the money's book: live wallet, else the seat's paper book
    return {"chain": mk.chain, "unit": mk.unit, "books": out, "default": s["money_book"], "live": live,
            "help": f"{mk.selector_book} is the selector's paper book, {mk.fly_book} the fly's, {mk.live_book} the bot wallet; amounts in {mk.unit}."}


def _thin(points: list, n: int = 180) -> list:
    """At most ``n`` points of a series, evenly spaced, always keeping the last (sparklines and charts need no more)."""
    if len(points) <= n:
        return points
    step = len(points) / (n - 1)
    return [points[int(i * step)] for i in range(n - 1)] + [points[-1]]


@topic("trades.summary", every=15)
def summary(params: dict) -> dict:
    """The book's results at a glance: the closed-trade metrics, the open positions, realized P&L cumulated trade by
    trade and per day, and how the trades exited and which strategy took them. Uses ``ops/book_stats.money_summary``
    and ``ops/wallets.money`` (single source of truth matching Overview and Home)."""
    mk = market_param(params); book = _book(params, mk)
    wm = money(mk) if book == mk.live_book else None
    with transaction() as conn:
        ms = money_summary(conn, mk, book, live=(book == mk.live_book), wallet_money=wm)
    n, wins = ms["closed"], ms["wins"]
    cum, run = [], 0.0
    for r in q(f"SELECT closed_at, realized_sol FROM positions WHERE book = %s AND {CLOSED_FILTER} AND closed_at IS NOT NULL ORDER BY closed_at, id", (book,)):
        run += float(r["realized_sol"] or 0); cum.append([r["closed_at"], run])
    daily = list(reversed(q(f"SELECT (closed_at AT TIME ZONE 'UTC')::date AS day, count(*) AS n, sum(realized_sol) AS pnl, count(*) FILTER (WHERE realized_sol > 0) AS wins "
                            f"FROM positions WHERE book = %s AND {CLOSED_FILTER} AND closed_at IS NOT NULL GROUP BY 1 ORDER BY 1 DESC LIMIT 90", (book,))))
    exits = q(f"SELECT COALESCE(forced_exit_kind, 'time') AS kind, count(*) AS n, sum(realized_sol) AS pnl FROM positions WHERE book = %s AND {CLOSED_FILTER} "
              "GROUP BY 1 ORDER BY 2 DESC, 1", (book,))
    strategies = q(f"SELECT COALESCE(strategy, '') AS strategy, count(*) AS n, sum(realized_sol) AS pnl, count(*) FILTER (WHERE realized_sol > 0) AS wins "
                   f"FROM positions WHERE book = %s AND {CLOSED_FILTER} GROUP BY 1 ORDER BY 2 DESC, 1", (book,))
    return {"chain": mk.chain, "book": book, "unit": mk.unit,
            "metrics": {"n": n, "pnl": ms["closed_pnl"], "realized": ms["realized"], "avg_ret": ms["avg_ret"], "wins": wins, "win_rate": ms["win_rate"],
                        "open": ms["n_open"], "open_cost": ms["open_cost"]},
            "cum": _thin(cum), "daily": [{"day": d["day"].isoformat(), "n": d["n"], "pnl": float(d["pnl"] or 0), "wins": d["wins"]} for d in daily],
            "exits": [{"kind": e["kind"], "n": e["n"], "pnl": float(e["pnl"] or 0)} for e in exits],
            "strategies": [{"strategy": x["strategy"] or None, "n": x["n"], "pnl": float(x["pnl"] or 0), "wins": x["wins"]} for x in strategies]}


@topic("trades.closed", every=10)
def closed(params: dict) -> dict:
    mk = market_param(params); book = _book(params, mk)
    rows = q(f"SELECT mint, opened_at, closed_at, cost_sol, initial_cost_sol, realized_sol, forced_exit_kind, strategy FROM positions WHERE book = %s AND {CLOSED_FILTER} "
             "ORDER BY closed_at DESC LIMIT %s", (book, LIMIT))
    names = labels([r["mint"] for r in rows])
    out = []
    for r in rows:
        pm = position_metrics(
            status="closed",
            cost_sol=r["cost_sol"],
            initial_cost_sol=r.get("initial_cost_sol"),
            realized_sol=r["realized_sol"],
        )
        cost = pm["cost"] if pm["cost"] is not None else 0.0
        pnl = pm["pnl"] if pm["pnl"] is not None else 0.0
        out.append({"mint": r["mint"], "token": names.get(r["mint"], r["mint"][:6]), "dexscreener": dexscreener(mk.chain, r["mint"]),
                    "opened": r["opened_at"], "closed": r["closed_at"],
                    "held_min": (r["closed_at"] - r["opened_at"]).total_seconds() / 60 if r["closed_at"] else None, "cost": cost, "value": pm["value"], "pnl": pnl,
                    "ret": pm["ret"] * 100 if pm["ret"] is not None else None, "exit": r["forced_exit_kind"] or "time", "strategy": r["strategy"]})
    return {"chain": mk.chain, "book": book, "unit": mk.unit, "rows": out}


@topic("trades.decisions", every=10)
def decisions(params: dict) -> dict:
    mk = market_param(params); book = _book(params, mk)
    show = params.get("show", list(KINDS))
    if not isinstance(show, list) or not all(isinstance(s, str) for s in show):
        raise TopicError("show must be a list of " + ", ".join(KINDS))
    clauses = []
    if "Bought" in show:
        clauses.append("(right(kind, 6) = '_enter' OR right(kind, 4) = '_add' OR kind IN ('enter', 'add'))")
    if "Sold" in show:
        clauses.append("(right(kind, 5) = '_exit' OR kind = 'exit')")
    want_nt, want_held = "Not taken" in show, "Already held" in show
    if want_nt and want_held:
        clauses.append("kind = 'blocked'")
    elif want_nt:
        clauses.append("(kind = 'blocked' AND COALESCE(rail, '') <> 'held')")
    elif want_held:
        clauses.append("(kind = 'blocked' AND rail = 'held')")
    rows = q(f"SELECT ts, kind, mint, m_hat, size_sol, rail, reason FROM decisions WHERE ({' OR '.join(clauses)}) "
             "AND (detail->>'book' = %s OR %s = ANY(book_targets)) ORDER BY id DESC LIMIT %s",
             (book, book, LIMIT)) if clauses else []
    names = labels([r["mint"] for r in rows])
    out = []
    for r in rows:
        held = is_held(r["kind"], r["rail"])
        act_key = action_of(r["kind"], r["rail"])
        action = ACTION_LABEL.get(act_key, r["kind"])
        why = held_why(r["reason"]) if held else (f"{r['rail']}: " if r["rail"] else "") + (r["reason"] or "")
        out.append({"ts": r["ts"], "action": action, "kind": r["kind"], "mint": r["mint"], "token": names.get(r["mint"], (r["mint"] or "")[:6]),
                    "dexscreener": dexscreener(mk.chain, r["mint"]),
                    "score": float(r["m_hat"]) if r["m_hat"] is not None else None, "size": float(r["size_sol"] or 0), "why": why})
    return {"chain": mk.chain, "book": book, "unit": mk.unit, "show": [p for p in KINDS if p in show], "rows": out}


@topic("trades.fills", every=10)
def fills(params: dict) -> dict:
    mk = market_param(params); book = _book(params, mk)
    rows = q("SELECT ts, side, mint, sol_delta_lamports, price_sol, fee_lamports, verified_by, signature FROM fills WHERE book = %s ORDER BY id DESC LIMIT %s",
             (book, LIMIT))
    evm_rows: list[dict] = []
    if mk.chain in ("rh", "ely") and book == mk.live_book:
        from ... import evm
        evm_rows = evm_live_fills(evm.spec_for(mk.chain), book=book, limit=LIMIT, statuses=("mined_ok",))
    all_mints = [r["mint"] for r in rows if r.get("mint")] + [r["mint"] for r in evm_rows if r.get("mint")]
    names = labels(all_mints)
    seen_sigs: set[str] = set()
    out = []
    for r in rows:
        if r.get("signature"):
            seen_sigs.add(str(r["signature"]).lower())
        out.append({"ts": r["ts"], "side": r["side"], "mint": r["mint"], "token": names.get(r["mint"], (r["mint"] or "")[:6]),
                    "dexscreener": dexscreener(mk.chain, r["mint"]),
                    "amount": (r["sol_delta_lamports"] or 0) / 1e9,
                    "price": float(r["price_sol"]) if r["price_sol"] is not None else None, "fee": (r["fee_lamports"] or 0) / 1e9,
                    "source": "simulated" if r["verified_by"] == "model" else r["verified_by"], "signature": r["signature"],
                    "url": explorer(mk.chain, "tx", r["signature"]) if r["signature"] else None})
    for r in evm_rows:
        sig = r.get("signature")
        if sig and str(sig).lower() in seen_sigs:
            continue
        if sig:
            seen_sigs.add(str(sig).lower())
        tok = r["mint"] or ""
        out.append({"ts": r["ts"], "side": r["side"], "mint": r["mint"], "token": names.get(tok, tok[:6]),
                    "dexscreener": dexscreener(mk.chain, r["mint"]),
                    "amount": r["amount"],
                    "price": None, "fee": r["fee"], "source": r["source"], "signature": sig, "url": r["url"]})
    if evm_rows:
        out.sort(key=lambda x: x["ts"].timestamp() if x["ts"] is not None else 0.0, reverse=True)
        out = out[:LIMIT]
    return {"chain": mk.chain, "book": book, "unit": mk.unit, "rows": out}
