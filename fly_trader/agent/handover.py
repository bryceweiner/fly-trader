"""The seat: whose decisions the live wallet trades on a chain, the plastic fly's or the selector's (agent/fly_session.py
reviews it; ui_settings['handover'] holds it while the fly leads, ui_settings['handover_review'] the last review).

Both paper books trade throughout, so the race stays like for like: every ``config.SEAT_REVIEW_HOURS`` the book that made
more over the window takes the lead, and a tie keeps the holder (Bryce, 2026-11-07). Until then the handover was one way:
the selector stopped entering, exited to flat and was dropped, so its book's P&L froze at the handover and later read as
"the selector beats the fly" against a fly that kept trading. While the fly leads, the weekly training schedule stops
(train/pipeline.due runs only on request). If no fly can trade (replaced definitions, a failed re-bootstrap), the
selector's decisions trade.
"""
from __future__ import annotations

import json
from datetime import datetime

KEY = "handover"
REVIEW_SUFFIX = "_review"
SEAT_TIE = 0.0025            # books within 0.25 points of return per unit staked are tied (the holder keeps the lead)


def chain_passed(v: dict, chain: str) -> tuple[bool, str]:
    """Whether the replay verdict lets ``chain``'s fly trade."""
    from .. import markets
    if "chains" in v:
        c = v["chains"].get(chain)
        return (bool(c and c.get("passed")), (c or {}).get("reason") or f"the replay has no {chain} verdict")
    if markets.for_chain(chain).has("chain_verdict"):
        return False, f"the replay judged no {chain} trades"
    return bool(v.get("passed")), v.get("reason") or ""


def window_since(now: float, race_started_at: float | None, window_from: float | None, days: int) -> float:
    """Start of the rolling seat-review window (epoch seconds), never before this race or ``window_from``."""
    if days <= 0:
        base = race_started_at if race_started_at is not None else now - 14 * 86400.0
    else:
        base = now - days * 86400.0
    if race_started_at is not None:
        base = max(base, race_started_at)
    if window_from:
        base = max(base, float(window_from))
    return base


def tally_book(conn, book: str, since: datetime) -> dict:
    """Closed non-aborted cost-weighted return inputs for one book since ``since`` (same filter as seat review)."""
    from ..ops.book_stats import closed_summary
    s = closed_summary(conn, book, since=since, require_positive_cost=True)
    return {"pnl": float(s["pnl"] or 0.0), "cost": s["cost"], "n": s["n"], "ret": float(s["ret"] or 0.0)}


def tally_books(conn, fly_book: str, sel_book: str, since: datetime) -> dict:
    """Closed non-aborted cost-weighted return inputs for a chain's fly and selector books since ``since``."""
    return {b: tally_book(conn, b, since) for b in (fly_book, sel_book)}


def daily_pnl(conn, books: list[str], since: datetime) -> list[dict]:
    """Per-day realized P&L across ``books`` using the exact seat-review filter so ``sum(daily) == pnl``."""
    from ..ops.book_stats import CLOSED_FILTER
    return conn.execute(
        f"SELECT book, (closed_at AT TIME ZONE 'UTC')::date AS d, COALESCE(sum(realized_sol), 0) AS pnl "
        f"FROM positions WHERE book = ANY(%s) AND {CLOSED_FILTER} AND closed_at >= %s AND cost_sol > 0 "
        f"GROUP BY 1, 2",
        (books, since),
    ).fetchall()


def evaluate(now: float, race_started_at: float | None, fly_pnl: float, fly_cost: float, n_fly: int,
             sel_pnl: float, sel_cost: float, n_sel: int, fly_leads: bool, *,
             days: int, min_race_days: float, min_trades: int, beat_selector: bool, tie: float = SEAT_TIE,
             fly_halted: bool = False, selector_halted: bool = False) -> dict:
    """Evaluate every seat-eligibility gate and the review outcome using one canonical rule.

    A challenger needs ``gap > 0`` (or ``gap == 0`` when ``beat_selector`` is False) to take the seat; an incumbent
    retains the seat on a tie (``gap == 0``), EXCEPT when the incumbent fly closed zero trades in the evaluation window
    (``n_fly == 0``) or is drawdown-halted while the selector is healthy (``fly_halted and not selector_halted``), in
    which case it yields the live seat unconditionally back to ``'selector'`` regardless of ``SEAT_TIE``."""
    min_race = max(0.0, float(min_race_days))
    fly_ret = fly_pnl / fly_cost if fly_cost > 0 else 0.0
    sel_ret = sel_pnl / sel_cost if sel_cost > 0 else 0.0
    raw_gap = fly_ret - sel_ret
    gap = raw_gap if abs(raw_gap) > tie else 0.0
    if race_started_at is None:
        raced_days = 0.0
        raced = False
    else:
        elapsed = now - race_started_at
        raced_days = max(0.0, elapsed / 86400.0)
        raced = elapsed >= min_race * 86400.0
    trades_ok = n_fly >= min_trades
    fly_unhealthy = bool(fly_halted and not selector_halted)
    incumbent_yields = bool(fly_leads and (n_fly == 0 or fly_unhealthy))
    beats_ok = (not fly_unhealthy) and n_fly > 0 and (gap > 0 or (gap == 0 and (fly_leads or not beat_selector)))
    fly_ahead = (not fly_unhealthy) and n_fly > 0 and raced and trades_ok and (gap > 0 or (gap == 0 and not beat_selector))
    if incumbent_yields:
        lead = "selector"
    elif fly_ahead:
        lead = "fly"
    elif gap < 0:
        lead = "selector"
    else:
        lead = "fly" if (fly_leads and not fly_unhealthy) else "selector"
    return {
        "fly_ret": fly_ret,
        "sel_ret": sel_ret,
        "raw_gap": raw_gap,
        "gap": gap,
        "raced_days": raced_days,
        "min_race_days": min_race,
        "raced": raced,
        "trades_ok": trades_ok,
        "beats_ok": beats_ok,
        "fly_ahead": fly_ahead,
        "fly_halted": bool(fly_halted),
        "selector_halted": bool(selector_halted),
        "lead": lead,
        "changed": (lead == "fly") != fly_leads,
        "days": days,
        "n_fly": n_fly,
        "n_sel": n_sel,
    }


def race_context(conn, mk, fly: dict, *, now: float, include_live: bool = False) -> dict:
    """Single canonical race snapshot shared by ``overview.race`` and ``overview.achievements``."""
    from datetime import timezone
    from .. import config
    from . import rails
    rs_raw = fly.get("race_started_at")
    race_started_at = float(rs_raw) if rs_raw is not None else None
    review = last_review(conn, mk.chain)
    fly_leads = state(conn, mk.chain) is not None
    days = config.HANDOVER_DAYS
    min_race_days = max(0.0, float(config.HANDOVER_MIN_RACE_DAYS))
    since_s = window_since(now, race_started_at, (review or {}).get("window_from"), days)
    since = datetime.fromtimestamp(since_s, timezone.utc)
    books = [mk.selector_book, mk.fly_book] + ([mk.live_book] if include_live else [])
    tally = {b: tally_book(conn, b, since) for b in books}
    fb, sb = tally[mk.fly_book], tally[mk.selector_book]
    fly_halted = rails.book_halted(conn, mk.fly_book)
    selector_halted = rails.book_halted(conn, mk.selector_book)
    ev = evaluate(now, race_started_at, fb["pnl"], fb["cost"], fb["n"], sb["pnl"], sb["cost"], sb["n"], fly_leads,
                  days=days, min_race_days=min_race_days, min_trades=config.HANDOVER_MIN_TRADES,
                  beat_selector=config.HANDOVER_BEAT_SELECTOR, tie=SEAT_TIE,
                  fly_halted=fly_halted, selector_halted=selector_halted)
    return {
        "race_started_at": race_started_at,
        "review": review,
        "fly_leads": fly_leads,
        "days": days,
        "min_race_days": min_race_days,
        "min_trades": config.HANDOVER_MIN_TRADES,
        "beat_selector": config.HANDOVER_BEAT_SELECTOR,
        "review_hours": config.SEAT_REVIEW_HOURS,
        "since": since,
        "tally": tally,
        "eval": ev,
    }


def _key(chain: str | None) -> str:
    """Each chain's fly takes its own chain's seat (fly_trader/markets: 'handover', 'handover_rh')."""
    if chain in (None, "sol"):
        return KEY
    from ..markets import for_chain
    return for_chain(chain).handover_key


def _get(conn, key: str) -> dict | None:
    r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (key,)).fetchone()
    if not r or r["value"] is None:
        return None
    v = r["value"] if isinstance(r["value"], dict) else json.loads(r["value"])
    return v or None


def _put(conn, key: str, detail: dict) -> None:
    conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                 (key, json.dumps(detail, default=str)))


def state(conn, chain: str | None = "sol") -> dict | None:
    return _get(conn, _key(chain))


def active_paper_book(conn, chain: str | None = "sol") -> str:
    """The paper book currently holding the live seat on ``chain``: the fly's paper book when a handover record
    is active (``state(conn, chain) is not None``), else the chain's selector paper book."""
    from ..markets import for_chain
    mk = for_chain(chain)
    return mk.fly_book if state(conn, mk.chain) is not None else mk.selector_book


def clear(conn, chain: str | None = "sol") -> None:
    """The chain's seat goes back to the selector (agent/fly_session.FlyBook._new_race, or a review the selector won)."""
    conn.execute("DELETE FROM ui_settings WHERE key = %s", (_key(chain),))


def record(conn, detail: dict, chain: str | None = "sol") -> None:
    _put(conn, _key(chain), detail)


def last_review(conn, chain: str | None = "sol") -> dict | None:
    """The chain's last seat review (``at``: epoch seconds, both books' P&L, who leads), None before the first."""
    return _get(conn, _key(chain) + REVIEW_SUFFIX)


def record_review(conn, detail: dict, chain: str | None = "sol") -> None:
    _put(conn, _key(chain) + REVIEW_SUFFIX, detail)
