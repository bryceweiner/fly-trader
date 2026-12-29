"""Risk rails outside the model. KillSwitch (−KILL_SWITCH_DRAWDOWN from peak wealth → no entries), CircuitBreaker
(CIRCUIT_THRESHOLD consecutive execution failures), the rolling 24 h notional ledger, and PauseEntries (console
toggle). State lives in circuit_state / circuit_events / notional_ledger; the trading engine reads it before entries.
One circuit per trading type: ``circuit_id`` 1 is the memecoin live book (the default everywhere), 2 the Kalshi live
books (``KALSHI_CIRCUIT``, fly_trader/kalshi), 3 the Robinhood Chain memecoin live book (``RH_CIRCUIT``,
fly_trader/rh); ``check_drawdown`` takes the drawdown limit of the caller's type.

The memecoin breakers (``HALF_OPEN``) re-arm themselves: a tripped one blocks live entries for ``CIRCUIT_COOLDOWN_S``
after its last failure (``breaker_blocks``), then entries may try again; a success clears the trip, a failure trips it
for another cooldown. Their paper books never stop, so a breaker waiting for a hand reset kept live and paper apart for
as long as nobody looked. Kalshi's stays tripped until reset.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone

from .. import config
from ..db.apilog import record_event
from ..db.connection import transaction

log = logging.getLogger(__name__)
SOLANA_CIRCUIT, KALSHI_CIRCUIT, RH_CIRCUIT, ELY_CIRCUIT, HYPERLIQUID_CIRCUIT = 1, 2, 3, 4, 5
RH_SPOT_CIRCUIT, HL_SPOT_CIRCUIT = 6, 7
HALF_OPEN = (SOLANA_CIRCUIT, RH_CIRCUIT, ELY_CIRCUIT, RH_SPOT_CIRCUIT)
DRAWDOWN_KEY = {SOLANA_CIRCUIT: "drawdown_sol", KALSHI_CIRCUIT: "drawdown_kalshi", RH_CIRCUIT: "drawdown_rh",
                ELY_CIRCUIT: "drawdown_ely", HYPERLIQUID_CIRCUIT: "drawdown_hl",
                RH_SPOT_CIRCUIT: "drawdown_rh_spot", HL_SPOT_CIRCUIT: "drawdown_hl_spot"}
DRAWDOWN_MIN, DRAWDOWN_MAX = 0.01, 0.99
_UNSET = object()


def default_drawdown_limit(circuit_id: int = SOLANA_CIRCUIT) -> float:
    """Configured .env drawdown limit for ``circuit_id`` (fraction of peak wealth, e.g. 0.30)."""
    if circuit_id == RH_CIRCUIT:
        return float(config.RH_KILL_SWITCH_DRAWDOWN)
    if circuit_id == ELY_CIRCUIT:
        return float(config.ELY_KILL_SWITCH_DRAWDOWN)
    if circuit_id == KALSHI_CIRCUIT:
        return float(config.KALSHI_KILL_SWITCH_DRAWDOWN)
    if circuit_id == RH_SPOT_CIRCUIT:
        return float(config.RH_SPOT_KILL_SWITCH_DRAWDOWN)
    if circuit_id == HL_SPOT_CIRCUIT:
        return float(config.HL_SPOT_KILL_SWITCH_DRAWDOWN)
    if circuit_id == HYPERLIQUID_CIRCUIT:
        return float(config.HL_DAILY_LOSS_PCT)
    return float(config.KILL_SWITCH_DRAWDOWN)


def circuit_for_book(book: str) -> int:
    """Which circuit owns ``book``: RH spot on 6, HL spot on 7, Kalshi on 2, RH on 3, Elysium on 4, Hyperliquid/perps on 5, every other book on 1."""
    if book in ("paper_rh_mr", "live_rh_spot") or "rh_spot" in book or "rh_mr" in book:
        return RH_SPOT_CIRCUIT
    if "hl_spot" in book:
        return HL_SPOT_CIRCUIT
    if "kalshi" in book:
        return KALSHI_CIRCUIT
    if "hl_v2" in book or "perp" in book:
        return HYPERLIQUID_CIRCUIT
    from .. import markets
    for m in markets.MARKETS.values():
        if m.circuit_id != SOLANA_CIRCUIT and (book in m.books or book.startswith(f"paper_{m.chain}_") or book == f"live_{m.chain}"):
            return m.circuit_id
    return SOLANA_CIRCUIT


def drawdown_policy(conn, circuit_id: int = SOLANA_CIRCUIT, fallback: float | None = None) -> dict:
    """Per-network drawdown halt policy from ``ui_settings`` (takes effect immediately without restart), falling back to
    ``fallback`` or the circuit's .env default. Returns ``{limit, default, custom_limit, ignore}``."""
    default = default_drawdown_limit(circuit_id)
    base = default if fallback is None else float(fallback)
    key = DRAWDOWN_KEY.get(circuit_id)
    val = None
    if key:
        r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (key,)).fetchone()
        if r and r["value"] is not None:
            raw = r["value"]
            val = json.loads(raw) if isinstance(raw, str) else raw
    custom: float | None = None
    ignore = False
    if isinstance(val, dict):
        if val.get("limit") is not None:
            try:
                lv = float(val["limit"])
                if DRAWDOWN_MIN <= lv <= DRAWDOWN_MAX:
                    custom = lv
            except (TypeError, ValueError):
                pass
        ignore = bool(val.get("ignore", False))
    return {"limit": custom if custom is not None else base, "default": default, "custom_limit": custom, "ignore": ignore}


def is_drawdown_kill(st: CircuitState) -> bool:
    """Whether ``st``'s kill switch was tripped by drawdown (not Telegram /panic or reconciliation)."""
    if not st.kill_switch:
        return False
    if st.kill_kind is not None:
        return st.kill_kind == "drawdown" and (st.kill_reason is None or st.kill_reason.startswith("wealth "))
    return (st.kill_reason or "").startswith("wealth ")


@dataclass
class CircuitState:
    fail_count: int = 0
    tripped: bool = False
    kill_switch: bool = False
    kill_reason: str | None = None
    peak_wealth: float | None = None
    entries_paused: bool = False
    last_failure_ts: datetime | None = None
    kill_kind: str | None = None


def load_circuit(conn, circuit_id: int = SOLANA_CIRCUIT) -> CircuitState:
    r = conn.execute("SELECT * FROM circuit_state WHERE id = %s", (circuit_id,)).fetchone()
    if not r:
        return CircuitState()
    return CircuitState(r["fail_count"], r["tripped"], r["kill_switch"], r["kill_reason"], r["peak_wealth"],
                        r["entries_paused"], r.get("last_failure_ts"), r.get("kill_kind"))


def breaker_blocks(c: CircuitState, now: datetime | None = None) -> bool:
    """Whether a tripped breaker still blocks live entries: until ``CIRCUIT_COOLDOWN_S`` after its last failure (without
    a recorded failure, until it is reset)."""
    if not c.tripped:
        return False
    if c.last_failure_ts is None:
        return True
    return ((now or datetime.now(timezone.utc)) - c.last_failure_ts).total_seconds() < config.CIRCUIT_COOLDOWN_S


def _event(conn, kind: str, detail: dict | None = None, circuit_id: int = SOLANA_CIRCUIT) -> None:
    conn.execute("INSERT INTO circuit_events (kind, detail) VALUES (%s, %s)", (kind, json.dumps({**(detail or {}), "circuit": circuit_id}, default=str)))


def record_failure(conn, reason: str, circuit_id: int = SOLANA_CIRCUIT) -> CircuitState:
    conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (circuit_id,))
    r = conn.execute(
        "UPDATE circuit_state c SET fail_count = c.fail_count + 1, last_failure_ts = now(), updated_at = now() FROM (SELECT last_failure_ts FROM circuit_state WHERE id = %s) o "
        "WHERE c.id = %s RETURNING c.fail_count, c.tripped, o.last_failure_ts AS prev, now() AS at", (circuit_id, circuit_id)
    ).fetchone()
    tripped = r["tripped"]
    if r["fail_count"] >= config.CIRCUIT_THRESHOLD and not tripped:
        conn.execute("UPDATE circuit_state SET tripped = true, updated_at = now() WHERE id = %s", (circuit_id,))
        _event(conn, "tripped", {"reason": reason, "fail_count": r["fail_count"]}, circuit_id)
        record_event("error", "rails", "circuit breaker tripped", {"reason": reason, "circuit": circuit_id})
    elif tripped and circuit_id in HALF_OPEN and (r["prev"] is None or (r["at"] - r["prev"]).total_seconds() >= config.CIRCUIT_COOLDOWN_S):
        _event(conn, "retripped", {"reason": reason, "fail_count": r["fail_count"]}, circuit_id)       # a retry after the cooldown failed too
        record_event("error", "rails", f"circuit breaker re-tripped: entries blocked for another {config.CIRCUIT_COOLDOWN_S / 60:.0f} min",
                     {"reason": reason, "circuit": circuit_id})
    return load_circuit(conn, circuit_id)


def record_success(conn, circuit_id: int = SOLANA_CIRCUIT, *, started_at: datetime | None = None) -> None:
    """A success resets the failure count; on a memecoin circuit (``HALF_OPEN``) it also clears a trip.
    When ``started_at`` is provided, a success from an attempt started before ``last_failure_ts`` will not clear
    the newer failure or breaker trip."""
    conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (circuit_id,))
    r = conn.execute(
        "UPDATE circuit_state c SET fail_count = 0, tripped = c.tripped AND NOT %s, updated_at = now() "
        "FROM (SELECT tripped FROM circuit_state WHERE id = %s) o "
        "WHERE c.id = %s AND (%s::timestamptz IS NULL OR c.last_failure_ts IS NULL OR %s::timestamptz >= c.last_failure_ts) "
        "RETURNING o.tripped AS was, c.tripped",
        (circuit_id in HALF_OPEN, circuit_id, circuit_id, started_at, started_at),
    ).fetchone()
    if r and r["was"] and not r["tripped"]:
        _event(conn, "rearmed", {}, circuit_id)
        record_event("info", "rails", "circuit breaker re-armed: an order succeeded", {"circuit": circuit_id})


def check_drawdown(conn, wealth: float, peak: float, circuit_id: int = SOLANA_CIRCUIT, drawdown: float | None = None, unit: str = "SOL") -> bool:
    """Trip the kill switch when ``wealth`` has fallen ``drawdown`` (overridden by the per-network Safety policy, default
    KILL_SWITCH_DRAWDOWN) below ``peak`` (the book's own peak: the trading engine passes the highest wealth mark of the
    current run). No-op when the operator has enabled ``ignore`` for ``circuit_id``. Fails closed (pauses entries and logs)
    on non-finite ``wealth``/``peak``. Returns whether the kill switch or pause is blocking entries."""
    if not (isinstance(wealth, (int, float)) and isinstance(peak, (int, float)) and math.isfinite(float(wealth)) and math.isfinite(float(peak))):
        log.error("check_drawdown: non-finite wealth/peak (%r/%r) on circuit %s; pausing entries", wealth, peak, circuit_id)
        pause_entries(conn, f"non-finite wealth/peak ({wealth!r}/{peak!r})", circuit_id=circuit_id)
        return True
    wealth = float(wealth); peak = float(peak)
    st = load_circuit(conn, circuit_id)
    if st.kill_switch:
        return True
    pol = drawdown_policy(conn, circuit_id, fallback=drawdown)
    if pol["ignore"]:
        return False
    dd = pol["limit"]
    if peak > 0 and wealth <= peak * (1.0 - dd):
        conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (circuit_id,))
        conn.execute("UPDATE circuit_state SET kill_switch = true, kill_kind = 'drawdown', kill_reason = %s, peak_wealth = %s, updated_at = now() WHERE id = %s",
                     (f"wealth {wealth:.4f} {unit} <= {1 - dd:.2f} x peak {peak:.4f} {unit}", peak, circuit_id))
        _event(conn, "kill_switch", {"wealth": wealth, "peak": peak, "limit": dd, "kill_kind": "drawdown"}, circuit_id)
        record_event("error", "rails", "kill switch tripped: entries blocked", {"wealth": wealth, "peak": peak, "limit": dd, "circuit": circuit_id})
        return True
    return False


def kill_rebase_at(conn, circuit_id: int = SOLANA_CIRCUIT):
    """When the kill switch was last cleared, money last withdrawn from the live wallet, or drawdown protection re-enabled:
    peaks are measured from marks after it, so clearing really re-bases and a withdrawal is never a drawdown. (Before this,
    the live book recomputed its peak from every wealth mark ever and re-tripped the next minute.)"""
    r = conn.execute("SELECT max(ts) AS ts FROM circuit_events WHERE ((kind = 'reset' AND (detail->>'kill')::boolean) OR kind IN ('withdrawal', 'drawdown_rebase')) "
                     "AND COALESCE((detail->>'circuit')::int, 1) = %s", (circuit_id,)).fetchone()
    return r["ts"] if r else None


def book_rebase_at(conn, book: str):
    """When ``book``'s drawdown halt was last cleared (or its circuit's drawdown protection re-enabled): peaks are measured
    from marks after it, so clearing a paper book halt re-bases instead of re-halting on the next minute."""
    cid = circuit_for_book(book)
    r = conn.execute("SELECT max(ts) AS ts FROM circuit_events WHERE (kind = 'book_resumed' AND detail->>'book' = %s) "
                     "OR (kind = 'drawdown_rebase' AND COALESCE((detail->>'circuit')::int, 1) = %s)", (book, cid)).fetchone()
    return r["ts"] if r else None


def record_withdrawal(conn, detail: dict, circuit_id: int = SOLANA_CIRCUIT) -> None:
    """The operator took money out of a live wallet (chain/withdraw.py, rh/withdraw.py): ``kill_rebase_at`` re-bases the
    live book's peak at it."""
    _event(conn, "withdrawal", detail, circuit_id)


def check_book_drawdown(conn, book: str, wealth: float, peak: float, drawdown: float | None = None, unit: str = "SOL") -> bool:
    """A paper race book's own kill switch: ``drawdown`` (overridden by the per-network Safety policy, default
    KILL_SWITCH_DRAWDOWN) below the book's peak halts that book's entries only, so one book's drawdown never stops the
    other during the race. Disabled when the operator ignores drawdown halts on the book's network. Fails closed on
    non-finite ``wealth``/``peak``."""
    cid = circuit_for_book(book)
    if not (isinstance(wealth, (int, float)) and isinstance(peak, (int, float)) and math.isfinite(float(wealth)) and math.isfinite(float(peak))):
        reason = f"non-finite wealth/peak ({wealth!r}/{peak!r})"
        log.error("%s: %s; halting book entries", book, reason)
        conn.execute("INSERT INTO book_state (book, halted, reason, peak, updated_at) VALUES (%s, true, %s, NULL, now()) "
                     "ON CONFLICT (book) DO UPDATE SET halted = true, reason = EXCLUDED.reason, updated_at = now()",
                     (book, reason))
        _event(conn, "book_halt", {"book": book, "reason": reason}, cid)
        record_event("error", "rails", f"{book}: non-finite wealth/peak, entries blocked", {"wealth": repr(wealth), "peak": repr(peak), "circuit": cid})
        return True
    wealth = float(wealth); peak = float(peak)
    pol = drawdown_policy(conn, cid, fallback=drawdown)
    if pol["ignore"]:
        return False
    if book_halted(conn, book):
        return True
    dd = pol["limit"]
    if peak > 0 and wealth <= peak * (1.0 - dd):
        reason = f"wealth {wealth:.4f} {unit} <= {1 - dd:.2f} x peak {peak:.4f} {unit}"
        conn.execute("INSERT INTO book_state (book, halted, reason, peak, updated_at) VALUES (%s, true, %s, %s, now()) "
                     "ON CONFLICT (book) DO UPDATE SET halted = true, reason = EXCLUDED.reason, peak = EXCLUDED.peak, updated_at = now()",
                     (book, reason, peak))
        _event(conn, "book_halt", {"book": book, "wealth": wealth, "peak": peak, "limit": dd}, cid)
        record_event("error", "rails", f"{book}: drawdown halt, entries blocked", {"wealth": wealth, "peak": peak, "limit": dd, "circuit": cid})
        return True
    return False


def book_halted(conn, book: str) -> bool:
    if drawdown_policy(conn, circuit_for_book(book))["ignore"]:
        return False
    r = conn.execute("SELECT halted FROM book_state WHERE book = %s", (book,)).fetchone()
    return bool(r and r["halted"])


def clear_book_halt(book: str) -> None:
    cid = circuit_for_book(book)
    with transaction() as conn:
        conn.execute("UPDATE book_state SET halted = false, reason = NULL, peak = NULL, updated_at = now() WHERE book = %s", (book,))
        _event(conn, "book_resumed", {"book": book}, cid)
    record_event("info", "rails", f"{book}: drawdown halt cleared (peak re-based)", {"circuit": cid})


def unhalt_drawdown(circuit_id: int = SOLANA_CIRCUIT) -> dict:
    """Un-halt everything halted due to drawdown on ``circuit_id`` (any halted paper books of that circuit plus a
    drawdown-tripped live kill switch), re-basing their peaks at current wealth. Non-drawdown kill switches (e.g.
    Telegram /panic or wallet reconciliation discrepancy) are left untouched."""
    cleared_books: list[str] = []
    kill_cleared = False
    with transaction() as conn:
        rows = conn.execute("SELECT book FROM book_state WHERE halted ORDER BY book").fetchall()
        for r in rows:
            book = r["book"]
            if circuit_for_book(book) != circuit_id:
                continue
            conn.execute("UPDATE book_state SET halted = false, reason = NULL, peak = NULL, updated_at = now() WHERE book = %s", (book,))
            _event(conn, "book_resumed", {"book": book}, circuit_id)
            cleared_books.append(book)
        st = load_circuit(conn, circuit_id)
        if is_drawdown_kill(st):
            conn.execute("UPDATE circuit_state SET fail_count = 0, tripped = false, kill_switch = false, kill_kind = NULL, kill_reason = NULL, peak_wealth = NULL, updated_at = now() WHERE id = %s",
                         (circuit_id,))
            _event(conn, "reset", {"kill": True}, circuit_id)
            kill_cleared = True
    if cleared_books or kill_cleared:
        parts = (["kill switch"] if kill_cleared else []) + cleared_books
        record_event("info", "rails", f"drawdown halt cleared ({', '.join(parts)}; peaks re-based)", {"circuit": circuit_id, "books": cleared_books, "kill_switch": kill_cleared})
    return {"books": cleared_books, "kill_switch": kill_cleared}


def set_drawdown_policy(circuit_id: int = SOLANA_CIRCUIT, *, limit=_UNSET, ignore: bool | None = None) -> dict:
    """Update the per-network drawdown threshold (fraction in [0.01, 0.99], or None to restore .env default) and/or
    ``ignore`` toggle for ``circuit_id``. Enabling ``ignore`` clears active drawdown halts on that network; disabling
    ``ignore`` records a peak rebase so drawdown is measured from now."""
    if circuit_id not in DRAWDOWN_KEY:
        raise ValueError(f"unknown circuit {circuit_id!r}")
    if limit is not _UNSET and limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            raise ValueError("drawdown limit must be a number")
        lf = float(limit)
        if not (DRAWDOWN_MIN <= lf <= DRAWDOWN_MAX):
            raise ValueError(f"drawdown limit must be between {DRAWDOWN_MIN:.0%} and {DRAWDOWN_MAX:.0%}")
        limit_val: float | None = round(lf, 4)
    else:
        limit_val = limit
    cleared_books: list[str] = []
    kill_cleared = False
    with transaction() as conn:
        conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (circuit_id,))
        conn.execute("SELECT id FROM circuit_state WHERE id = %s FOR UPDATE", (circuit_id,))
        cur = drawdown_policy(conn, circuit_id)
        new_custom = cur["custom_limit"] if limit_val is _UNSET else limit_val
        new_ignore = cur["ignore"] if ignore is None else bool(ignore)
        payload = {"limit": new_custom, "ignore": new_ignore}
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s::jsonb) "
                     "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                     (DRAWDOWN_KEY[circuit_id], json.dumps(payload)))
        if new_ignore and not cur["ignore"]:
            for r in conn.execute("SELECT book FROM book_state WHERE halted ORDER BY book").fetchall():
                if circuit_for_book(r["book"]) == circuit_id:
                    conn.execute("UPDATE book_state SET halted = false, reason = NULL, peak = NULL, updated_at = now() WHERE book = %s", (r["book"],))
                    _event(conn, "book_resumed", {"book": r["book"]}, circuit_id)
                    cleared_books.append(r["book"])
            st = load_circuit(conn, circuit_id)
            if is_drawdown_kill(st):
                conn.execute("UPDATE circuit_state SET kill_switch = false, kill_kind = NULL, kill_reason = NULL, peak_wealth = NULL, updated_at = now() WHERE id = %s", (circuit_id,))
                _event(conn, "reset", {"kill": True}, circuit_id)
                kill_cleared = True
        elif cur["ignore"] and not new_ignore:
            _event(conn, "drawdown_rebase", {"reason": "drawdown halt re-enabled"}, circuit_id)
        out = drawdown_policy(conn, circuit_id)
        _event(conn, "drawdown_policy", {"limit": out["limit"], "custom_limit": out["custom_limit"], "ignore": out["ignore"]}, circuit_id)
    desc = "ignored" if out["ignore"] else f"{out['limit']:.1%}"
    record_event("info", "rails", f"drawdown policy updated: {desc}",
                 {"circuit": circuit_id, **out, "cleared_books": cleared_books, "kill_cleared": kill_cleared})
    return {**out, "cleared_books": cleared_books, "kill_cleared": kill_cleared}


def notional_24h(conn, market: str = "sol") -> float:
    """The last 24 h of entries in ``market``'s unit (``sol`` holds ETH on the ``rh`` market's rows)."""
    r = conn.execute("SELECT COALESCE(sum(sol), 0) AS s FROM notional_ledger WHERE ts > now() - interval '24 hours' AND market = %s", (market,)).fetchone()
    return float(r["s"])


def record_notional(conn, sol: float, kind: str = "entry", market: str = "sol") -> None:
    if not math.isfinite(float(sol)):
        raise ValueError(f"non-finite notional: {sol!r}")
    conn.execute("INSERT INTO notional_ledger (sol, kind, market) VALUES (%s, %s, %s)", (float(sol), kind, market))


def reset_circuit(kill: bool = False, circuit_id: int = SOLANA_CIRCUIT) -> None:
    with transaction() as conn:
        conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (circuit_id,))
        conn.execute("UPDATE circuit_state SET fail_count = 0, tripped = false, updated_at = now() WHERE id = %s", (circuit_id,))
        _event(conn, "reset", {"kill": kill}, circuit_id)
        if kill:
            conn.execute("UPDATE circuit_state SET kill_switch = false, kill_kind = NULL, kill_reason = NULL, peak_wealth = NULL, updated_at = now() WHERE id = %s", (circuit_id,))
    record_event("info", "rails", "circuit reset" + (" incl. kill switch (peak re-based)" if kill else ""), {"circuit": circuit_id})
    print("circuit reset" + (" + kill switch cleared" if kill else ""))


def pause_entries(conn, reason: str, circuit_id: int = SOLANA_CIRCUIT) -> bool:
    """Pause entries on ``circuit_id`` inside the caller's transaction, recording ``reason`` only on transition."""
    conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (circuit_id,))
    r = conn.execute(
        "UPDATE circuit_state c SET entries_paused = true, updated_at = now() "
        "FROM (SELECT entries_paused FROM circuit_state WHERE id = %s) o "
        "WHERE c.id = %s RETURNING o.entries_paused AS was",
        (circuit_id, circuit_id),
    ).fetchone()
    if not r or not r["was"]:
        _event(conn, "paused", {"reason": reason}, circuit_id)
        record_event("error", "rails", f"entries paused: {reason}", {"circuit": circuit_id, "reason": reason})
        return True
    return False


def set_entries_paused(paused: bool, circuit_id: int = SOLANA_CIRCUIT) -> None:
    with transaction() as conn:
        conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (circuit_id,))
        conn.execute("UPDATE circuit_state SET entries_paused = %s, updated_at = now() WHERE id = %s", (paused, circuit_id))
        _event(conn, "paused" if paused else "resumed", {}, circuit_id)
    record_event("info", "rails", "entries paused" if paused else "entries resumed", {"circuit": circuit_id})
    print("entries paused" if paused else "entries resumed")
