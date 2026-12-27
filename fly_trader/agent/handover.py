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
    base = race_started_at if (days <= 0 and race_started_at is not None) else now - max(0, days) * 86400.0
    if race_started_at is not None:
        base = max(base, race_started_at)
    if window_from:
        base = max(base, float(window_from))
    return base


def tally_books(conn, fly_book: str, sel_book: str, since: datetime) -> dict:
    """Closed non-aborted cost-weighted return inputs for a chain's fly and selector books since ``since``."""
    out = {}
    for b in (fly_book, sel_book):
        r = conn.execute(
            "SELECT COALESCE(sum(realized_sol), 0) AS s, COALESCE(sum(cost_sol), 0) AS c, count(*) AS n "
            "FROM positions WHERE book = %s AND status = 'closed' AND closed_at >= %s "
            "AND cost_sol > 0 AND COALESCE(forced_exit_kind, '') <> 'aborted'",
            (b, since),
        ).fetchone()
        pnl, cost, n = float(r["s"]), float(r["c"]), int(r["n"])
        out[b] = {"pnl": pnl, "cost": cost, "n": n, "ret": pnl / cost if cost > 0 else 0.0}
    return out


def evaluate(now: float, race_started_at: float | None, fly_pnl: float, fly_cost: float, n_fly: int,
             sel_pnl: float, sel_cost: float, n_sel: int, fly_leads: bool, *,
             days: int, min_race_days: float, min_trades: int, beat_selector: bool, tie: float = SEAT_TIE) -> dict:
    """Evaluate every seat-eligibility gate and the review outcome using one canonical rule."""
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
    beats_ok = n_fly > 0 and (gap > 0 or (gap == 0 and not beat_selector))
    fly_ahead = raced and trades_ok and (gap > 0 or (gap == 0 and not beat_selector))
    lead = "fly" if fly_ahead else "selector" if gap < 0 else ("fly" if fly_leads else "selector")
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
        "lead": lead,
        "changed": (lead == "fly") != fly_leads,
        "days": days,
        "n_fly": n_fly,
        "n_sel": n_sel,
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
