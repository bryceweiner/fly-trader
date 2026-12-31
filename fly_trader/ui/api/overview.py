"""Overview: what the system is doing in plain words, the book the money is in (live, else the selector's paper book), this minute's scoring, the race between the selector
and the plastic fly, the rising + clean test and its go-live, and the open positions, each live one with its Sell Now (``overview.sell_now``). (The brain at the top of the page is ui/api/brain.py.)"""
from __future__ import annotations

import csv
import json
import math
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ... import config, markets
from ...agent import rising_clean
from ...agent.selector_session import pinned_snapshot
from ...db.connection import transaction
from ...db.queries import q, q1
from ...logging_setup import scrub
from ...ops import book_stats, wallets

_SELL_LOCK = threading.Lock()
_SELL_INFLIGHT: set[tuple[str, int]] = set()
from .. import runtime, state as _ui_state
from ..cache import ttl_cache
from ..hub import ActionError, action, topic
from ..state import ago, backtest_line, labels, market_info, market_param, pct, runs_elsewhere, setting, system_state

MAX_POINTS = 1500             # a 240 px line chart cannot show more; a month of minute marks is ~45,000 per book
_ORIG_RUNS_ELSEWHERE = _ui_state.runs_elsewhere
_EXCLUDED_MEMECOIN_BOOKS = frozenset(
    b for m in markets.MARKETS.values() for b in (*m.extra_books, *m.extra_live_books)
)


def narrative(s: dict) -> str:
    m = s["model"]; lines = []; mk = s["market"]; u = mk.unit; rh = mk.chain != "sol"
    if m:
        run = m.get("run") or {}; meta = m["meta"]; mm = meta.get("model") or {}
        money = "No real money is at risk." if not s["live_money"] else f"Trades spend real {u} from the bot wallet."
        what = (f"graduated {'Montra' if mk.chain == 'ely' else 'Pons'} pool on {mk.name} (prices in {u}, a non-{u} quote converted at the minute's base price)"
                if rh else "PumpSwap token")
        resq = f"{mk.min_resq():.3g}" if rh else mm.get("min_resq_sol", "—"); vol = f"{mk.min_vol_15m():.3g}" if rh else mm.get("min_vol_15m_sol", "—")
        who = ("The selector picks what the bot wallet trades, live," if s["live_money"] and not s["handover"]
               else "The selector races the fly on paper" if s["live_money"] else "The selector is paper trading")
        lines.append(f"**{s['trading_why']}** {who} with model **#{m['id']}** (trained through {meta.get('trained_through', '—')}). "
                     f"Every minute it predicts the net {meta.get('horizon_min', '—')}-minute return of each {what} that traded, at least {mm.get('min_age_h', '—')} hours "
                     f"past graduation, with a pool of at least {resq} {u} and {vol} {u} traded in the last 15 minutes, and buys those predicted to make at least "
                     f"**{pct(float(run.get('threshold') or meta.get('threshold') or 0), 1)}** — sized by how certain the "
                     f"model is (up to {mk.max_position_fraction():.0%} of the bankroll, never the {mk.gas_reserve():g} {u} gas reserve) — "
                     f"and sells it **{run.get('horizon_min') or meta.get('horizon_min') or 30} minutes** later. {money}")
        lines.append(backtest_line(meta))
        if pinned_snapshot(mk.chain) == m["id"]:
            lines[-1] += (" **It trades because you pinned it** (`fly-trader pin-selector`); unpin it to let a current model take over"
                          + (f" on {mk.name}." if rh else "."))
    fly = s["fly"]
    if fly.get("stage") and fly.get("stage") != "not trading":
        if s["live_money"]:
            if s["handover"]:
                lines.append("**The plastic fly** holds the seat and trades the bot wallet live; its paper book is the mirror. It learns every minute from each scored token's realized return, "
                             "two hours later. The selector keeps racing it on paper and takes the seat back if it makes more.")
            elif s.get("selector_live"):
                lines.append("**The plastic fly** races the selector on its own paper book to earn the live seat: "
                             f"it buys at a predicted {pct(fly.get('line'), 1)} and learns every minute from each scored token's realized return, two hours later.")
            elif not m:
                lines.append("**The plastic fly** trades the bot wallet live as fallback (no selector model has qualified yet): "
                             f"it buys at a predicted {pct(fly.get('line'), 1)} and learns every minute from each scored token's realized return, two hours later; its paper book is the mirror.")
            else:
                lines.append("**The plastic fly** trades the bot wallet live: it buys what the selector buys and sizes it the same, unless its learning vetoes the row; "
                             "its paper book is the mirror. It learns every minute from each scored token's realized return, two hours later, and still races the selector for the seat.")
        else:
            lines.append("**The plastic fly** " + ("holds the seat" if s["handover"] else "races the selector on its own paper book")
                         + f": it buys at a predicted {pct(fly.get('line'), 1)} and learns every minute from each scored token's realized return, two hours later.")
    elif s.get("runner") and m:
        lines.append(f"**The plastic fly** is not racing yet ({fly.get('detail') or 'waiting for a healthy fly bootstrap'}).")
    else:
        lines.append(f"**{s['trading_why']}** Start the trading engine on the Processes page to trade.")
    if s["training"]:
        tr = s["train_status"]; step, total = tr.get("step"), tr.get("total")
        lines.append(f"Training is running: {tr.get('stage', '')}" + (f" ({step}/{total})" if step is not None and total else "") + ".")
    return "\n\n".join(lines)


def _fly_running(fly: dict) -> bool:
    return bool(fly.get("stage")) and fly.get("stage") != "not trading"


def marks(books: list[str], days: int | None = None, points: int = MAX_POINTS) -> list[dict]:
    """Wealth marks of the books (``days``: only the most recent), thinned to about ``points`` per book: the newest mark
    of each time bucket, so the line keeps its shape and ends at the latest mark."""
    win = " AND ts > now() - make_interval(days => %s)" if days else ""; args = (books, days) if days else (books,)
    span = q1(f"SELECT count(*) AS n, min(ts) AS lo, max(ts) AS hi FROM wealth_marks WHERE book = ANY(%s){win}", args) or {}
    if not span.get("n"):
        return []
    if span["n"] <= points * max(1, len(books)):
        return q(f"SELECT ts, book, wealth FROM wealth_marks WHERE book = ANY(%s){win} ORDER BY ts", args)
    width = max(60, math.ceil((span["hi"] - span["lo"]).total_seconds() / points))
    return q(f"""SELECT max(ts) AS ts, book, (array_agg(wealth ORDER BY ts DESC))[1] AS wealth FROM wealth_marks WHERE book = ANY(%s){win}
                 GROUP BY book, date_bin(make_interval(secs => %s), ts, timestamptz '2000-01-01') ORDER BY 1""", (*args, width))


def _series(rows: list[dict], books: list[str]) -> list[dict]:
    by: dict[str, list] = {}
    for r in rows:
        if r["wealth"] is not None:
            by.setdefault(r["book"], []).append([r["ts"], float(r["wealth"])])
    return [{"name": b, "data": by[b]} for b in books if b in by]


@topic("overview.summary", every=5)
def summary(params: dict) -> dict:
    """The narrative and the money's metrics — the live book while live money trades, else the paper book in the seat
    (the selector's, the fly's after its handover):
    wealth, realized P&L, closed (wins), open, drawdown, with sparklines (wealth and drawdown over the book's whole
    history, realized P&L cumulative over the last 180 trades). A live book's capital and realized P&L are its wallet's
    (ops/wallets.money), so they hold what the trade ledger never sees."""
    mk = market_param(params); s = system_state(mk); live = bool(s.get("live_wallet", s["live_money"])); BOOK = s["money_book"]; u = mk.unit
    wm = wallets.money(mk) if live else None
    with transaction() as conn:
        ms = book_stats.money_summary(conn, mk, BOOK, live=live, wallet_money=wm)
    cap = ms["capital"]
    spark = [float(r["wealth"]) for r in marks([BOOK], points=180) if r["wealth"] is not None]      # the book since it started, thinned
    peak, dd_spark = 0.0, []
    for x in spark:                         # drawdown below the running peak, on the same points
        peak = max(peak, x); dd_spark.append(1 - x / peak if peak > 0 else 0.0)
    trades = [float(r["realized_sol"] or 0) for r in q(f"SELECT realized_sol FROM positions WHERE book = %s AND {book_stats.CLOSED_FILTER} ORDER BY closed_at DESC NULLS LAST, id DESC LIMIT 180", (BOOK,))][::-1]
    pnl = ms["realized"]
    pnl_since_start = ms["pnl_since_start"]
    base = float(pnl or 0) - sum(trades); pnl_spark = []
    for r in trades:                        # cumulative realized P&L, ending at the total
        base += r; pnl_spark.append(base)
    return {"market": market_info(mk), "narrative": narrative(s), "marked": ms["marked"], "wealth": ms["wealth"], "exposure": ms["exposure"],
            "n_open": ms["n_open"], "open_cost": ms["open_cost"], "drawdown": ms["drawdown"], "capital": cap, "closed": ms["closed"], "pnl": pnl,
            "closed_pnl": ms["closed_pnl"], "pnl_since_start": pnl_since_start,
            "wins": ms["wins"], "win_rate": ms["win_rate"], "spark": spark, "pnl_spark": pnl_spark, "dd_spark": dd_spark, "live": live, "book": BOOK,
            "label": "Live wealth" if live else "Paper wealth",
            "reconcile": s.get("reconcile"),
            "wealth_help": (f"The bot wallet: {u} plus open positions net of exit costs; started at {cap:g} {u}." if live
                            else f"Started at {cap:g} {u}; open positions valued net of exit costs.")}


@topic("overview.minute", every=3)
def minute(params: dict) -> dict:
    """This minute's scoring from the selector's status blob: what traded, what was eligible, the best scores and the picks."""
    mk = market_param(params); s = system_state(mk); sel = s["selector"]; u = mk.unit
    top = [t for t in (sel.get("top_scores") or []) if t and t[0]]; names = labels([t[0] for t in top])
    return {"unit": u, "runner": s["runner"], "trading": s["trading"], "trading_why": s["trading_why"], "scored_at": s["selector_at"],
            "minute": sel.get("minute"), "minute_hm": str(sel["minute"])[11:16] if sel.get("minute") else None,
            "mints_traded": int(sel.get("mints_traded") or 0), "eligible": int(sel.get("eligible") or 0), "score_max": float(sel.get("score_max") or 0),
            "threshold": float(sel.get("threshold") or 0), "picks": int(sel.get("picks") or 0), "entered": int(sel.get("entered") or 0),
            "exited": int(sel.get("exited") or 0), "latency_s": sel.get("latency_s"),
            "top": [{"mint": t[0], "token": names.get(t[0], t[0][:6]), "score": float(t[1])} for t in top],
            "eligible_help": f"Pool ≥ {mk.min_resq():.3g} {u} and ≥ {mk.min_vol_15m():.3g} {u} traded in the last 15 minutes."}


@topic("overview.race", every=30)
def race(params: dict) -> dict:
    """The race: both paper books (and the wallet) over the same window, the seat review's (agent/fly_session._handover_check):
    the last ``HANDOVER_DAYS``, from the race's start and from the first review, when a selector book retired by the old
    one-way handover traded again. Until 2026-11-24 the card set the selector book's 14 days, frozen at the handover,
    beside the fly's 14 live ones ("the fly is losing, the selector isn't"). Each book: realized P&L, trades and return per
    unit staked, the figure the review compares (each book sizes from its own paper wealth)."""
    from ...agent import handover
    mk = market_param(params); s = system_state(mk); ho = s["handover"]; fly = s["fly"]; u = mk.unit; books = list(mk.books)
    rows = marks(books, days=30)
    if not rows and not _fly_running(fly):
        return {"hidden": True, "unit": u}
    now = datetime.now(timezone.utc); now_ts = now.timestamp()
    with transaction() as conn:
        rc = handover.race_context(conn, mk, fly, now=now_ts, include_live=True)
        since = rc["since"]
        daily_rows = handover.daily_pnl(conn, books, since)
    days = rc["days"]; race_started_at = rc["race_started_at"]; review = rc["review"]; pnl = rc["tally"]
    n_days = max(1, min(15, (now.date() - since.date()).days + 1))
    dates = [now.date() - timedelta(days=n_days - 1 - i) for i in range(n_days)]; daily = {b: [0.0] * n_days for b in books}   # each UTC calendar day's realized P&L (bar sparks)
    for r in daily_rows:
        if r["d"] in dates:
            daily[r["book"]][dates.index(r["d"])] = float(r["pnl"] or 0)
    span = f"{days} days" if days > 0 and since <= now - timedelta(days=days) + timedelta(minutes=5) else "since"     # the page adds the start in local time
    success = caption = None
    lead = "the fly" if rc["fly_leads"] else "the selector"
    if review and review.get("lead"):
        fr, sr = review.get("fly_return"), review.get("selector_return")
        tally = (f": the fly {100 * float(fr):+.2f} % per {u} staked vs the selector's {100 * float(sr):+.2f} %" if fr is not None and sr is not None else "")
        caption = (f"{lead[0].upper() + lead[1:]} leads, re-checked every {rc['review_hours']:g} h on return per {u} staked over the window "
                   f"(last check {ago(review.get('at_iso'))}{tally}). Both paper books trade throughout; the wallet trades the leader's decisions.")
    elif ho:
        live_env = f"{mk.chain.upper()}_LIVE_ENABLED" if mk.chain != "sol" else "LIVE_ENABLED"
        success = (f"The fly took the selector's seat {ago(ho.get('at'))}: {float(ho.get('fly_pnl_sol') or 0):+.4g} {u} vs {float(ho.get('selector_pnl_sol') or 0):+.4g} {u} "
                   f"over {ho.get('days')} days. " + ("It trades the bot wallet; its paper book is the mirror." if s["live_money"]
                                                      else f"Live trading waits for {live_env}=1, the live prerequisites and a funded wallet."))
    else:
        raced = rc["eval"]["raced_days"]
        min_race = rc["min_race_days"]
        wait = f" after {min_race:g} day{'s' if min_race != 1 else ''} of racing" if min_race > 0 else ""
        caption = (f"The fly takes the lead when it returns more per {u} staked than the selector over the last {days} days, with at least "
                   f"{rc['min_trades']} trades{wait}" + (f" · racing for {raced:.1f} days." if race_started_at is not None else " · the race starts when the fly first trades."))
    titles = ((mk.selector_book, f"Selector · {span}"), (mk.fly_book, f"Fly · {span}")) + (((mk.live_book, f"Live · {span}"),) if ho or s["live_money"] or s.get("live_wallet") else ())
    return {"hidden": False, "unit": u, "handover": bool(rc["fly_leads"]), "success": success, "caption": caption, "since": since.isoformat(),
            "metrics": [{"book": b, "title": t, "pnl": (pnl.get(b) or {}).get("pnl"), "n": int((pnl.get(b) or {}).get("n") or 0),
                         "ret": (pnl[b]["ret"] if (pnl.get(b) or {}).get("cost", 0) > 0 else None), "daily": daily[b]}
                        for b, t in titles],
            "days": dates,
            "series": _series(rows, books)}


@topic("overview.achievements", every=15)
def achievements(params: dict) -> dict:
    """Every gate this chain's plastic fly must clear before it is eligible to take the live seat.

    Uses ``agent/handover.window_since``, ``tally_books``, and ``evaluate`` so the UI matches ``FlyBook._handover_check``
    and ``try_start`` without importing ``torch`` at module load time."""
    from ...agent import handover
    from ...train import fly_selector
    mk = market_param(params); s = system_state(mk); fly = s["fly"]; u = mk.unit
    now = datetime.now(timezone.utc); now_ts = now.timestamp()
    with transaction() as conn:
        rc = handover.race_context(conn, mk, fly, now=now_ts, include_live=False)
        boot = fly_selector.latest_paper_admissible(conn, chain=mk.chain)
        boot_why = None
        if boot is None:
            for r in conn.execute("SELECT path, note FROM brain_snapshots WHERE kind = 'fly_selector' ORDER BY id DESC LIMIT 30").fetchall():
                try:
                    meta = json.loads(r["note"] or "{}")
                except ValueError:
                    continue
                if meta.get("chain", "sol") == mk.chain:
                    ok, why = fly_selector.paper_admissible(meta, chain=mk.chain)
                    boot_why = "bootstrap file missing" if ok and not Path(r["path"]).exists() else why
                    break
            if not boot_why:
                boot_why = "no bootstrap trained"
    days = rc["days"]; min_race_days = rc["min_race_days"]; min_trades = rc["min_trades"]
    beat_selector = rc["beat_selector"]; review_h = rc["review_hours"]
    race_started_at = rc["race_started_at"]; review = rc["review"]; fly_leads = rc["fly_leads"]
    fly_running = _fly_running(fly)
    since = rc["since"]; fb, sb = rc["tally"][mk.fly_book], rc["tally"][mk.selector_book]; ev = rc["eval"]
    win_label = "whole race" if days <= 0 else f"last {days} days"
    if min_race_days <= 0:
        holdout_detail = "no wait" if race_started_at is not None else "race not started"
    elif race_started_at is None:
        holdout_detail = f"not started (needs {min_race_days:g} d)"
    elif min_race_days < 1.5 and ev["raced_days"] < 1.5:
        holdout_detail = f"{ev['raced_days'] * 24:.1f} / {min_race_days * 24:g} h"
    else:
        holdout_detail = f"{ev['raced_days']:.1f} / {min_race_days:g} d"
    tie_pp = 100 * handover.SEAT_TIE
    diff_pp = 100 * ev["raw_gap"]
    if fb["n"] == 0:
        perf_detail = "no closed fly trades"
    elif sb["n"] == 0:
        perf_detail = f"{100 * ev['fly_ret']:+.2f}% vs 0.00% (0 sel)"
    elif ev["gap"] == 0.0:
        note = "tie holds seat" if fly_leads else ("tie qualifies" if not beat_selector else f"needs > {tie_pp:.2f} pp")
        perf_detail = f"{100 * ev['fly_ret']:+.2f}% vs {100 * ev['sel_ret']:+.2f}% ({diff_pp:+.2f} pp · {note})"
    elif ev["gap"] < 0.0 and fly_leads:
        perf_detail = f"{100 * ev['fly_ret']:+.2f}% vs {100 * ev['sel_ret']:+.2f}% ({diff_pp:+.2f} pp · will lose seat)"
    else:
        perf_detail = f"{100 * ev['fly_ret']:+.2f}% vs {100 * ev['sel_ret']:+.2f}% ({diff_pp:+.2f} pp)"
    tie_rule = (f"within the {tie_pp:.2f} pp tie band or ahead (holder keeps seat on a tie)" if fly_leads
                else f"more than {tie_pp:.2f} pp ahead" if beat_selector else f"tied within {tie_pp:.2f} pp or ahead")
    gates = [
        {
            "key": "bootstrap",
            "label": "Healthy bootstrap",
            "icon": "neurology",
            "passed": boot is not None,
            "detail": f"#{boot['id']} · gates ok" if boot is not None else boot_why,
            "help": "Current definitions and healthy network gates (MBON variance share, saturation, teacher slope).",
        },
        {
            "key": "racing",
            "label": "Paper racing",
            "icon": "pulse",
            "passed": fly_running,
            "detail": "active" if fly_running else (str(fly.get("stage") or "not trading")),
            "help": f"This chain's plastic fly is scoring and trading {mk.fly_book} every minute.",
        },
        {
            "key": "holdout",
            "label": "Holdout elapsed",
            "icon": "time",
            "passed": ev["raced"],
            "detail": holdout_detail,
            "help": f"Minimum race duration before a new fly can take the seat (HANDOVER_MIN_RACE_DAYS={min_race_days:g}).",
        },
        {
            "key": "trades",
            "label": "Closed trades",
            "icon": "count",
            "passed": ev["trades_ok"],
            "detail": f"{fb['n']} / {min_trades}",
            "help": f"Closed non-aborted fly-book trades in the {win_label} (HANDOVER_MIN_TRADES={min_trades}).",
        },
        {
            "key": "performance",
            "label": "Beats selector",
            "icon": "up",
            "passed": ev["beats_ok"],
            "detail": perf_detail,
            "help": f"Cost-weighted return per {u} staked over the {win_label} must be {tie_rule} of the selector.",
        },
    ]
    next_review_at = None
    review_due = False
    if review and review.get("at") is not None:
        nxt = float(review["at"]) + review_h * 3600.0
        next_review_at = datetime.fromtimestamp(nxt, timezone.utc).isoformat()
        review_due = now_ts >= nxt
    return {
        "hidden": False,
        "unit": u,
        "chain": mk.chain,
        "seat_held": fly_leads,
        "eligible": all(g["passed"] for g in gates),
        "cleared": sum(1 for g in gates if g["passed"]),
        "total": len(gates),
        "window_label": win_label,
        "review_hours": review_h,
        "last_review_at": review.get("at_iso") if review else None,
        "next_review_at": next_review_at,
        "review_due": review_due,
        "since": since.isoformat(),
        "gates": gates,
    }


@topic("overview.book", every=15)
def book(params: dict) -> dict:
    """The money's book — live while live money trades, else the paper book in the seat: its whole wealth history and
    its open positions (held, exits in, cost, gross return). A live position can be sold now (``sell_now``) at the exit's
    slippage stepping up to the forced one (``sell``, in percent)."""
    from ...agent import live_first
    mk = market_param(params); s = system_state(mk); live = bool(s.get("live_wallet", s["live_money"])); BOOK = s["money_book"]; u = mk.unit
    hist = _series(marks([BOOK]), [BOOK])
    rows = q("""SELECT p.id, p.mint, p.opened_at, COALESCE(d.ts, p.opened_at) AS exit_anchor, p.cost_sol, p.entry_price, p.last_mark_price, p.hold_s, p.strategy,
                       (d.detail->>'correctness')::float AS correctness
                FROM positions p LEFT JOIN decisions d ON d.id = p.entry_decision_id
                WHERE p.book = %s AND p.status = 'open' ORDER BY p.opened_at""", (BOOK,))
    out = []
    if rows:
        from ...ops.book_stats import position_metrics
        from ...ops.wallets import dexscreener
        hold = int((s.get("model") or {}).get("run", {}).get("horizon_min") or 30)
        now = datetime.now(timezone.utc); names = labels([r["mint"] for r in rows])
        for r in rows:
            held = (now - r["opened_at"]).total_seconds() / 60
            anchor = r.get("exit_anchor") or r["opened_at"]
            hold_min = float(r["hold_s"]) / 60 if r["hold_s"] else hold
            exits_in = max(0.0, hold_min - (now - anchor).total_seconds() / 60)
            pm = position_metrics(
                status="open",
                cost_sol=r["cost_sol"],
                entry_price=r["entry_price"],
                last_mark_price=r["last_mark_price"],
            )
            out.append({"id": int(r["id"]), "mint": r["mint"], "token": names.get(r["mint"], r["mint"][:6]), "strategy": r["strategy"] or "—", "held_min": held,
                        "exits_in_min": exits_in, "cost": float(r["cost_sol"]), "value": pm["value"], "pnl": pm["pnl"],
                        "dexscreener": dexscreener(mk.chain, r["mint"]),
                        "correctness": float(r["correctness"]) if r["correctness"] is not None else None,
                        "ret": pm["ret"] * 100 if pm["ret"] is not None else None})
    sup = runtime.sup()
    observer = isinstance(sup, runtime.Observer)
    runner_local = (not observer) and bool(
        sup.alive("runner") if hasattr(sup, "alive") else (sup.status().get("runner") or {}).get("alive", False)
    )
    signing_why = live_first.signing_refused(mk.chain)
    if signing_why and mk.chain == "sol":
        miss = config.live_prerequisites_missing()
        if miss:
            signing_why = ", ".join(miss)
    can_sell = bool(runner_local and signing_why is None)
    if can_sell:
        sell_why = None
    elif observer:
        sell_why = "This console only observes: sell from the console that hosts the trading engine."
    elif not runner_local:
        elsewhere = runs_elsewhere("runner")
        if elsewhere:
            sell_why = f"The trading engine runs outside this console ({elsewhere}): stop it and start it inside this console to sell."
        else:
            sell_why = "The trading engine is stopped: start it on Processes to sell."
    else:
        sell_why = f"Live signing is unavailable on {mk.name}: {signing_why}."
    return {"unit": u, "history": hist[0]["data"] if hist else [], "positions": out, "live": live, "book": BOOK,
            "title": "Live wealth" if live else "Paper wealth", "sub": "the bot wallet since it started trading" if live else ("the fly's paper book since it started" if BOOK == mk.fly_book else "the selector book since it started"),
            "observer": observer, "can_sell": can_sell, "sell_disabled_why": sell_why,
            "sell": {"from_pct": config.SLIPPAGE_EXIT_BPS / 100, "to_pct": config.SLIPPAGE_FORCED_BPS / 100}}


def ensure_local_sell_allowed(*, runner_elsewhere=None) -> None:
    """Refuse console live sells (HTTP 409) in observer mode or when ``runner`` runs outside this console so the
    console never constructs a competing ``LiveMirror`` alongside an external trading engine."""
    sup = runtime.sup()
    if isinstance(sup, runtime.Observer):
        raise runtime.ObserverMode(
            "this console only observes (fly-trader ui --observe): sell from the console that hosts the trading engine"
        )
    runner_local = bool(sup.alive("runner") if hasattr(sup, "alive") else (sup.status().get("runner") or {}).get("alive", False))
    if not runner_local:
        check_fn = runner_elsewhere if runner_elsewhere is not None else (
            runs_elsewhere if runs_elsewhere is not _ORIG_RUNS_ELSEWHERE else _ui_state.runs_elsewhere
        )
        if elsewhere := check_fn("runner"):
            raise ActionError(
                f"The trading engine runs outside this console ({elsewhere}): stop it and start it inside this console to sell.",
                409,
            )


def guarded_sell_now(chain: str, position_id: int, *, runner_elsewhere=None) -> dict:
    """Single shared live-sell entry point for ``overview.sell_now`` and ``safety.network_trading(..., liquidate=True)``.

    Enforces BOTH:
    1. ``runs_elsewhere('runner')`` + observer guard (409) so we never spawn a competing ``LiveMirror``.
    2. Process-wide per-``(chain, position_id)`` ``_SELL_LOCK`` / ``_SELL_INFLIGHT`` dedup lock so concurrent
       Sell Now and Emergency Liquidate calls can never double-broadcast the same sell.
    """
    ensure_local_sell_allowed(runner_elsewhere=runner_elsewhere)
    from ...agent import live_first
    key = (chain, int(position_id))
    with _SELL_LOCK:
        if key in _SELL_INFLIGHT:
            return {"booked": False, "error": None, "in_flight": True}
        _SELL_INFLIGHT.add(key)
    try:
        return live_first.sell_now(chain, int(position_id))
    finally:
        with _SELL_LOCK:
            _SELL_INFLIGHT.discard(key)


@action("overview.sell_now")
def sell_now(body: dict) -> dict:
    """The operator's Sell Now on the open positions: one open position of the chain's live book sold at once and booked
    (agent/live_first.sell_now), waiting for the sale; the message says what it brought, or why it was not sold."""
    if isinstance(runtime.sup(), runtime.Observer):
        raise runtime.ObserverMode("this console only observes (fly-trader ui --observe): sell from the console that hosts the trading engine")
    mk = market_param(body)
    try:
        pid = int(body.get("position_id"))
    except (TypeError, ValueError):
        raise ActionError("position_id must be a position id", 400)
    pos = q1("SELECT mint, status FROM positions WHERE id = %s AND book = %s", (pid, mk.live_book))
    if pos is None:
        raise ActionError(f"Position {pid} is not in the live book {mk.live_book}.", 404)
    if pos["status"] != "open":
        raise ActionError("This position is no longer open.")
    name = labels([pos["mint"]]).get(pos["mint"], pos["mint"][:6])
    try:
        out = guarded_sell_now(mk.chain, pid)
    except ValueError as e:
        raise ActionError(f"{name} was not sold: {scrub(str(e))[:300]}.")
    if out.get("in_flight"):
        return {**out, "message": f"Selling {name}: sale already in flight"}
    if out["booked"]:
        r, c = out["realized"], out["cost"]
        return {**out, "message": f"Sold {name}" + (f": {r:+.6g} {mk.unit}" + (f" ({r / c * 100:+.1f}%)" if c else "") if r is not None else "")}
    if out["error"]:
        raise ActionError(f"The sale of {name} failed: {scrub(str(out['error']))[:300]}. The position is still open.")
    return {**out, "message": f"Selling {name}: sent, booked when it fills"}


# ---------------------------------------------------------------- the rising + clean test (agent/rising_clean.py)
GO_LIVE_PAST_S = 120.0        # a go-live this far in the past is a typing mistake, not "now"


@topic("overview.rising", every=30)
def rising(params: dict) -> dict:
    """The paper test on Solana: the test book against the selector's since it started, its doubled trades and the rest,
    the market's breadth now and the go-live."""
    mk = market_param(params); observer = isinstance(runtime.sup(), runtime.Observer)
    if not mk.has("rising_clean"):
        return {"hidden": True}
    t, _ = setting(rising_clean.KEY)
    if not t:
        return {"hidden": False, "running": False, "days": rising_clean.TEST_DAYS, "observer": observer}
    since = datetime.fromisoformat(t["started_at"]); books = [rising_clean.BOOK, mk.selector_book]
    cf = book_stats.closed_filter("p")
    rows = q(f"""SELECT p.book, COALESCE((d.detail->>'stake_x')::float, 1) > 1 AS doubled, count(*) FILTER (WHERE {cf}) AS closed,
                        count(*) FILTER (WHERE p.status = 'open') AS open, COALESCE(sum(p.realized_sol) FILTER (WHERE {cf}), 0) AS pnl,
                        COALESCE(sum(p.cost_sol) FILTER (WHERE {cf}), 0) AS cost
                 FROM positions p LEFT JOIN decisions d ON d.id = p.entry_decision_id WHERE p.book = ANY(%s) AND p.opened_at >= %s GROUP BY 1, 2""", (books, since))

    def stat(pick) -> dict:
        got = [r for r in rows if pick(r)]; cost = sum(float(r["cost"]) for r in got); pnl = sum(float(r["pnl"]) for r in got)
        return {"closed": sum(int(r["closed"]) for r in got), "open": sum(int(r["open"]) for r in got), "pnl": pnl, "mean": pnl / cost if cost else None}

    series = []
    for s_ in _series([r for r in marks(books, days=math.ceil((datetime.now(timezone.utc) - since).total_seconds() / 86400) + 1) if r["ts"] >= since], books):
        w0 = s_["data"][0][1]; series.append({"name": s_["name"], "data": [[ts, w - w0] for ts, w in s_["data"]]})      # P&L since the test began
    st, _ = setting(rising_clean.STATUS_KEY); chg = st.get("breadth_chg")
    return {"hidden": False, "running": True, "observer": observer, "unit": mk.unit, "started_at": t["started_at"], "go_live_at": t.get("go_live_at"),
            "live_since": t.get("live_since"), "held": t.get("held"), "breadth_chg": chg, "rise": rising_clean.RISE_6H, "rising": None if chg is None else chg >= rising_clean.RISE_6H,
            "book": stat(lambda r: r["book"] == rising_clean.BOOK), "selector": stat(lambda r: r["book"] == mk.selector_book),
            "doubled": stat(lambda r: r["book"] == rising_clean.BOOK and r["doubled"]), "rest": stat(lambda r: r["book"] == rising_clean.BOOK and not r["doubled"]), "series": series}


@action("overview.rising_start")
def rising_start(body: dict) -> dict:
    with transaction() as conn:
        if rising_clean.state(conn) is not None:
            raise ActionError("The rising + clean test has already started.")
        v = rising_clean.start(conn)
    return {"message": "Rising + clean test started: its book joins within ten minutes", "go_live_at": v["go_live_at"]}


@action("overview.rising_go_live")
def rising_go_live(body: dict) -> dict:
    """The go-live moves to ``at`` (an ISO time with its zone), or is cleared (``at`` null). The wallet goes back to its plain
    stakes until the new time passes and the test is judged."""
    at = body.get("at")
    if at is not None:
        try:
            at = datetime.fromisoformat(at)
        except (TypeError, ValueError):
            raise ActionError("at must be an ISO time", 400)
        if at.tzinfo is None:
            raise ActionError("at must carry its time zone", 400)
        if at.timestamp() < datetime.now(timezone.utc).timestamp() - GO_LIVE_PAST_S:
            raise ActionError("That time has passed. Pick one from now on.")
    with transaction() as conn:
        if rising_clean.state(conn) is None:
            raise ActionError("The rising + clean test has not started.")
        rising_clean.set_go_live(conn, at)
    return {"message": "Go-live cleared: the wallet keeps its plain stakes" if at is None else "Go-live moved"}


# ---------------------------------------------------------------- trades by hour of day
def _utc_of(ts) -> datetime | None:
    """A timestamp in UTC: a datetime, or the text Postgres wrote into an archive ('2026-09-15 03:55:00+00')."""
    if ts is None or ts == "":
        return None
    if isinstance(ts, str):
        t = ts.strip().replace(" ", "T", 1)
        if re.search(r"[+-]\d\d$", t):
            t += ":00"
        try:
            ts = datetime.fromisoformat(t)
        except ValueError:
            return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _hour_of(ts) -> int | None:
    """The UTC hour of a timestamp (``_utc_of``)."""
    t = _utc_of(ts)
    return None if t is None else t.hour


def _num(v) -> float | None:
    try:
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return None


def _archive_signature(name: str = "positions.csv") -> tuple:
    """Every archived ``name`` file (a reset archives what it deletes): path, mtime, size — the cache key."""
    out = []
    for p in sorted(config.PG_ARCHIVE_DIR.glob(f"*/{name}")):
        try:
            st = p.stat(); out.append((str(p), st.st_mtime, st.st_size))
        except OSError:
            continue
    return tuple(out)


@ttl_cache(None, maxsize=2)
def _archived(signature: tuple) -> list[tuple[int, str, datetime, float | None, str | None]]:
    """(id, book, opened (UTC), realized, status) of every archived position: archives never change, a new reset adds a file.
    Legacy CSVs lacking a ``status`` column fall back to ``'closed'`` when ``realized_sol`` is non-null."""
    rows = []
    for path, _mtime, _size in signature:
        try:
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                has_status = "status" in (reader.fieldnames or ())
                for r in reader:
                    if (r.get("forced_exit_kind") or "") == "aborted":
                        continue
                    t = _utc_of(r.get("opened_at"))
                    if t is None or not r.get("id") or not r.get("book"):
                        continue
                    realized = _num(r.get("realized_sol"))
                    if has_status:
                        st = (r.get("status") or "").strip().lower() or None
                    else:
                        st = "closed" if realized is not None else "open"
                    rows.append((int(r["id"]), r["book"], t, realized, st))
        except (OSError, ValueError, csv.Error):
            continue
    return rows


def _empty_hours() -> list[dict]:
    return [{"hour": h, "trades": 0, "closed": 0, "wins": 0, "pnl": 0.0} for h in range(24)]


def hour_buckets(rows, live_books: set[str]) -> dict[str, dict[str, list[dict]]]:
    """``rows``: (book, UTC hour opened, realized or None, status) — or legacy 3-tuple (book, hour, realized).
    Per chain, 24 hourly buckets for every memecoin book ("all") and for the live books alone ("live"):
    trades entered, how many closed (strictly ``status == 'closed'`` matching ``ops/book_stats.CLOSED_FILTER``),
    winners, and realized P&L in the chain's unit."""
    out: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        if len(row) == 4:
            book, hour, realized, status = row
            is_closed = (status == "closed")
        else:
            book, hour, realized = row
            is_closed = (realized is not None)
        if hour is None or "kalshi" in book or book in _EXCLUDED_MEMECOIN_BOOKS:
            continue
        chain = markets.for_book(book).chain
        per = out.setdefault(chain, {"all": _empty_hours(), "live": _empty_hours()})
        for scope in ("all", "live") if book in live_books else ("all",):
            b = per[scope][hour]
            b["trades"] += 1
            if is_closed:
                b["closed"] += 1
                if realized is not None:
                    b["pnl"] += realized
                    b["wins"] += int(realized > 0)
    return out


@topic("overview.hours", every=60)
def hours(params: dict) -> dict:
    """Every memecoin trade ever made — the positions table and every reset's archive (data/pg_archive/*/positions.csv) —
    by the UTC hour it was entered, per chain (Solana, then Robinhood Chain when enabled), all books and live alone."""
    rows, n_archives = _every_position()
    enabled = markets.enabled()
    per = hour_buckets([(book, t.hour, realized, status) for book, t, realized, status in rows], {m.live_book for m in enabled})
    return {"tz": "UTC", "archives": n_archives,
            "chains": [{"chain": m.chain, "name": m.name, "unit": m.unit, **per.get(m.chain, {"all": _empty_hours(), "live": _empty_hours()})} for m in enabled]}


def _every_position(books: list[str] | None = None, since: datetime | None = None) -> tuple[list[tuple[str, datetime, float | None, str | None]], int]:
    """(book, opened (UTC), realized, status) of every memecoin position ever opened -- the positions table and every reset's
    archive, a row in both counted once -- of ``books`` (all memecoin books when None, excluding Spot extra books) opened
    since ``since``; and how many archives."""
    seen: set[int] = set(); rows = []
    clauses = ["opened_at IS NOT NULL", "COALESCE(forced_exit_kind, '') <> 'aborted'"]
    args: list = []
    if books:
        clauses.append("book = ANY(%s)"); args.append(books)
    elif _EXCLUDED_MEMECOIN_BOOKS:
        clauses.append("NOT (book = ANY(%s))"); args.append(list(_EXCLUDED_MEMECOIN_BOOKS))
    if since:
        clauses.append("opened_at >= %s"); args.append(since)
    for r in q(f"SELECT id, book, opened_at, realized_sol, status FROM positions WHERE {' AND '.join(clauses)}", tuple(args)):
        seen.add(int(r["id"]))
        st = (r.get("status") or "").strip().lower() or None
        rows.append((r["book"], _utc_of(r["opened_at"]), _num(r["realized_sol"]), st))
    sig = _archive_signature()
    for pid, book, t, realized, st in _archived(sig):
        if pid in seen:
            continue   # a row both archived and still in the table (a failed delete) counts once
        if books:
            if book not in books:
                continue
        elif book in _EXCLUDED_MEMECOIN_BOOKS:
            continue
        if since is not None and t < since:
            continue
        seen.add(pid); rows.append((book, t, realized, st))
    return rows, len(sig)


# ---------------------------------------------------------------- setups by day
SETUP_DAYS = 30
SETUP_GAP = timedelta(minutes=30)       # a token's picks closer than this are one setup


def _is_pick(kind: str, rail) -> bool:
    """A selector's pick of a token its book did not hold: an entry, or a pick it was kept from taking (a veto, a filter),
    never a re-pick of a token it still held."""
    return kind.endswith("_enter") or (kind == "blocked" and (rail or "") != "held")


@ttl_cache(None, maxsize=2)
def _archived_picks(signature: tuple, books: tuple) -> list[tuple[int, str, str, datetime, bool]]:
    """(id, book, token, minute (UTC), entered) of every archived pick (``_is_pick``) of ``books``."""
    rows = []
    for path, _mtime, _size in signature:
        try:
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    d, kind = r.get("detail") or "", r.get("kind") or ""
                    if not any(b in d for b in books) or not _is_pick(kind, r.get("rail")):
                        continue
                    try:
                        book = json.loads(d).get("book")
                    except ValueError:
                        continue
                    t = _utc_of(r.get("ts"))
                    if book in books and t is not None and r.get("id"):
                        rows.append((int(r["id"]), book, r.get("mint") or "", t, kind.endswith("_enter")))
        except (OSError, csv.Error):
            continue
    return rows


def selector_picks(books: list[str], since: datetime) -> list[tuple[str, str, datetime, bool]]:
    """(book, token, minute (UTC), entered) of the selector books' picks since ``since``: the decisions table and every
    reset's archive, a row in both counted once."""
    seen: set[int] = set(); out = []
    for r in q("SELECT id, detail->>'book' AS book, mint, ts, kind, rail FROM decisions WHERE ts >= %s AND detail->>'book' = ANY(%s) "
               "AND (right(kind, 6) = '_enter' OR (kind = 'blocked' AND COALESCE(rail, '') <> 'held'))", (since, books)):
        seen.add(int(r["id"])); out.append((r["book"], r["mint"], _utc_of(r["ts"]), r["kind"].endswith("_enter")))
    for pid, book, mint, t, entered in _archived_picks(_archive_signature("decisions.csv"), tuple(sorted(books))):
        if pid not in seen and t >= since:
            seen.add(pid); out.append((book, mint, t, entered))
    return out


def setups_by_day(picks) -> dict[tuple[str, object], dict]:
    """Per (book, UTC day): setups -- one token's picks, each within ``SETUP_GAP`` of the one before, dated by the first --
    and the trades among them (its entries)."""
    out: dict[tuple[str, object], dict] = {}; last: dict[tuple[str, str], datetime] = {}; day: dict[tuple[str, str], object] = {}
    for book, mint, t, entered in sorted(picks, key=lambda p: (p[2], p[0], p[1])):
        k = (book, mint)
        if k not in last or t - last[k] > SETUP_GAP:
            day[k] = t.date(); out.setdefault((book, day[k]), {"setups": 0, "trades": 0})["setups"] += 1
        last[k] = t
        if entered:
            out.setdefault((book, t.date()), {"setups": 0, "trades": 0})["trades"] += 1
    return out


def _seat(m) -> datetime | None:
    """When the chain's fly took the selector's seat (agent/handover.py), else None: the selector holds it."""
    from ...agent import handover
    with transaction() as conn:
        h = handover.state(conn, m.chain)
    at = _utc_of((h or {}).get("at"))
    return at


@topic("overview.setups", every=60)
def setups(params: dict) -> dict:
    """The trading book's setups per UTC day over the last ``SETUP_DAYS`` days, per chain (Solana, then Robinhood Chain): the
    buying chances its strategy stack found (``setups_by_day``), the trades its paper book took from them, and the live
    book's. The trading book is the selector's until the chain's handover and the fly's from then on (``seat``), which
    the selector book stops for (a paper-only install, 2026-11-04: its chart showed no setups after it while the fly traded every
    day). ``ran``: the share of the day's minutes that book ran (to the current minute today) -- a day it ran only part
    of says nothing of the market."""
    now = datetime.now(timezone.utc); today = now.date()
    days = [today - timedelta(days=SETUP_DAYS - 1 - i) for i in range(SETUP_DAYS)]
    since = datetime(days[0].year, days[0].month, days[0].day, tzinfo=timezone.utc)
    enabled = markets.enabled()
    seats = {m.chain: _seat(m) for m in enabled}
    ninf, pinf = datetime(1970, 1, 1, tzinfo=timezone.utc), datetime(9999, 1, 1, tzinfo=timezone.utc)
    spans = [(m.chain, m.selector_book, ninf, seats[m.chain] or pinf) for m in enabled] + \
            [(m.chain, m.fly_book, seats[m.chain], pinf) for m in enabled if seats[m.chain]]      # (chain, book, from, to): the seat's book
    picks = selector_picks(sorted({b for _, b, _, _ in spans}), since - SETUP_GAP)
    per = setups_by_day([(c, mint, t, e) for book, mint, t, e in picks for c, b, lo, hi in spans if b == book and lo <= t < hi])
    ran: dict[tuple[str, object], int] = {}
    if spans:
        vals = ", ".join(["(%s, %s, %s::timestamptz, %s::timestamptz)"] * len(spans))
        for r in q(f"""WITH w(chain, book, lo, hi) AS (VALUES {vals})
                       SELECT w.chain, (b.ts AT TIME ZONE 'UTC')::date AS d, count(DISTINCT b.ts) AS minutes FROM beats b JOIN runs r USING (run_id)
                       JOIN w ON w.book = r.config->>'book' WHERE b.ts >= %s AND b.ts >= w.lo AND b.ts < w.hi GROUP BY 1, 2""",
                   tuple(x for sp in spans for x in sp) + (since,)):
            ran[(r["chain"], r["d"])] = ran.get((r["chain"], r["d"]), 0) + int(r["minutes"])
    live: dict[tuple[str, object], int] = {}
    for book, t, _, _ in _every_position([m.live_book for m in enabled], since)[0]:
        live[(book, t.date())] = live.get((book, t.date()), 0) + 1
    out = []
    for m in enabled:
        rows = []
        for d in days:
            span = 1440 if d < today else max(1, now.hour * 60 + now.minute)
            share = min(1.0, ran.get((m.chain, d), 0) / span); c = per.get((m.chain, d)) or {"setups": 0, "trades": 0}
            rows.append({"day": d.isoformat(), "setups": c["setups"] if share > 0 else None, "trades": c["trades"] if share > 0 else None,
                         "live": live.get((m.live_book, d), 0), "ran": round(share, 3)})
        at = seats[m.chain]
        out.append({"chain": m.chain, "name": m.name, "setups": sum(r["setups"] or 0 for r in rows), "trades": sum(r["trades"] or 0 for r in rows),
                    "live": sum(r["live"] for r in rows), "days": rows,
                    "seat": {"book": "fly" if at else "selector", "since": at.isoformat() if at else None}})
    return {"tz": "UTC", "n_days": SETUP_DAYS, "gap_min": int(SETUP_GAP.total_seconds() // 60), "chains": out}
