"""Positions and fills bookkeeping per book (live, paper_selector).

Paper cash is derived, never stored: cash = CAPITAL_SOL + Σ realized_sol(all) − Σ cost_sol(open).
realized_sol accumulates per position: each partial sale books proceeds − the cost it retires (cost_sol
shrinks by that part) and the close adds proceeds − the remaining cost, so an open position may carry
realized P&L from partial sales.
Live cash is the on-chain SOL balance. Every open/close writes positions rows; every fill writes a
fills row (verified_by = 'balance_delta' for live, 'model' for paper).
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone

from .. import config

log = logging.getLogger(__name__)


def _require_finite(name: str, value, *, positive: bool = False, non_negative: bool = False) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and f <= 0.0:
        raise ValueError(f"{name} must be positive, got {f!r}")
    if non_negative and f < 0.0:
        raise ValueError(f"{name} must be non-negative, got {f!r}")
    return f


def open_positions(conn, book: str) -> list[dict]:
    """Open positions of ``book`` with what trading them needs; ``decision_ts`` is the entry decision's minute (its ``ts``,
    the minute end a paper position opens at): a live position's hold runs from it, not from its fill 10–20 s later.
    ``take_profit_x``: the entry decision's take-profit line, a multiple of the entry price (None: held its hold), which a
    live position shares with its paper entry (agent/paper_trading.take_profit_x)."""
    from ..markets import MARKETS, for_book

    rows = conn.execute(
        """SELECT p.*, COALESCE(t.decimals, CASE WHEN p.chain IN ('rh', 'ely') THEN 18 END) AS decimals, t.graduated_at,
                  COALESCE(wp.program_label, CASE WHEN p.chain = 'rh' THEN 'Pons v4' WHEN p.chain = 'ely' THEN 'Montra v4' END) AS program_label,
                  COALESCE(p.hold_s, (d.detail->>'hold_s')::float) AS hold_s, COALESCE(p.strategy, d.detail->>'strategy') AS strategy,
                  d.ts AS decision_ts, (d.detail->>'take_profit_x')::float AS take_profit_x,
                  (d.detail->>'stop_loss_frac')::float AS stop_loss_frac
           FROM positions p LEFT JOIN tokens t ON t.mint = p.mint
           LEFT JOIN watch_pools wp ON wp.pool = p.pool
           LEFT JOIN decisions d ON d.id = p.entry_decision_id
           WHERE p.book = %s AND p.status = 'open' ORDER BY p.opened_at""",
        (book,),
    ).fetchall()
    book_market = for_book(book)
    out = []
    for r in rows:
        d = dict(r)
        if d.get("decimals") is None or d.get("program_label") is None:
            ch = d.get("chain") or book_market.chain
            if ch == "sol" and book_market.chain != "sol":
                ch = book_market.chain
            spec = MARKETS.get(ch)
            if spec is not None and spec.chain != "sol":
                if d.get("decimals") is None:
                    d["decimals"] = 18
                if d.get("program_label") is None:
                    d["program_label"] = spec.program_label
        out.append(d)
    return out


def paper_cash(conn, book: str) -> float:
    r = conn.execute(
        """SELECT COALESCE(sum(realized_sol), 0) AS realized,
                  COALESCE(sum(cost_sol) FILTER (WHERE status = 'open'), 0) AS open_cost
           FROM positions WHERE book = %s""",
        (book,),
    ).fetchone()
    from ..markets import for_book
    cap = float(config.RH_SPOT_CAPITAL_ETH) if book == "paper_rh_mr" else for_book(book).capital()
    return cap + float(r["realized"]) - float(r["open_cost"])        # the book's own market's capital (SOL / ETH)


def record_fill(conn, *, order_id: int | None, book: str, mint: str, side: str, token_delta: int,
                sol_delta_lamports: int, price_sol: float, fee_lamports: int, verified_by: str,
                signature: str | None = None, slot: int | None = None, ts: datetime | None = None,
                pre: dict | None = None, post: dict | None = None) -> int:
    if price_sol is not None:
        price_sol = _require_finite("price_sol", price_sol, non_negative=True)
    row = conn.execute(
        """INSERT INTO fills (order_id, book, ts, signature, slot, mint, side, token_delta, sol_delta_lamports,
             price_sol, fee_lamports, verified_by, pre_snapshot, post_snapshot)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        (order_id, book, ts or datetime.now(timezone.utc), signature, slot, mint, side, token_delta, sol_delta_lamports,
         price_sol, fee_lamports, verified_by, json.dumps(pre) if pre else None, json.dumps(post) if post else None),
    ).fetchone()
    return int(row["id"])


def _chain_of(book: str) -> str:
    from ..markets import for_book
    return for_book(book).chain


def open_position(conn, *, book: str, mint: str, pool: str | None, qty_raw: int, cost_sol: float,
                  entry_price: float, decision_id: int | None, fees_sol: float, ts: datetime | None = None,
                  hold_s: float | None = None, strategy: str | None = None, deposit_sol: float = 0.0,
                  add_hold_s: float | None = None) -> int:
    """``deposit_sol``: what the buy put into the mint's token account (its rent, a first live buy), kept apart from
    ``cost_sol``: the account's close returns it (``refund_deposits``). ``add_hold_s``: a re-pick's add to the open
    position (agent/paper_trading.plan_minute): its new hold, counted from the position's entry decision as before."""
    if isinstance(qty_raw, bool) or not isinstance(qty_raw, (int, float)) or not math.isfinite(float(qty_raw)):
        raise ValueError(f"qty_raw must be a finite integer, got {qty_raw!r}")
    qty_raw = int(qty_raw)
    if qty_raw < 0:
        raise ValueError(f"qty_raw must be non-negative, got {qty_raw!r}")
    cost_sol = _require_finite("cost_sol", cost_sol, positive=qty_raw > 0, non_negative=True)
    entry_price = _require_finite("entry_price", entry_price, positive=qty_raw > 0, non_negative=True)
    fees_sol = _require_finite("fees_sol", fees_sol, non_negative=True)
    deposit_sol = _require_finite("deposit_sol", deposit_sol, non_negative=True)
    if hold_s is not None:
        hold_s = _require_finite("hold_s", hold_s, positive=True)
    if add_hold_s is not None:
        add_hold_s = _require_finite("add_hold_s", add_hold_s, positive=True)
    ts = ts or datetime.now(timezone.utc)
    existing = conn.execute("SELECT id, qty, cost_sol, entry_price FROM positions WHERE book=%s AND mint=%s AND status='open'",
                            (book, mint)).fetchone()
    if existing:  # add to an open position: average the entry
        q0, c0 = int(existing["qty"]), float(existing["cost_sol"])
        q1, c1 = q0 + qty_raw, c0 + cost_sol
        p0 = float(existing["entry_price"]) if existing["entry_price"] is not None and math.isfinite(float(existing["entry_price"])) else entry_price
        p1 = (p0 * q0 + entry_price * qty_raw) / max(q1, 1)
        _require_finite("averaged cost_sol", c1, non_negative=True)
        _require_finite("averaged entry_price", p1, non_negative=True)
        conn.execute("UPDATE positions SET qty=%s, cost_sol=%s, initial_cost_sol = COALESCE(initial_cost_sol, cost_sol::numeric) + (%s)::numeric, "
                     "entry_price=%s, fees_sol=fees_sol+%s, last_mark_price=%s, last_mark_ts=%s, "
                     "deposit_sol = NULLIF(COALESCE(deposit_sol, 0) + %s, 0), hold_s = COALESCE(%s, hold_s) WHERE id=%s",
                     (q1, c1, cost_sol, p1, fees_sol, entry_price, ts, deposit_sol, add_hold_s, existing["id"]))
        return int(existing["id"])
    row = conn.execute(
        """INSERT INTO positions (book, mint, pool, opened_at, entry_decision_id, qty, cost_sol, initial_cost_sol, entry_price, peak_price,
             last_mark_price, last_mark_ts, fees_sol, status, last_swap_ts, hold_s, strategy, chain, deposit_sol)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'open',%s,%s,%s,%s,%s) RETURNING id""",
        (book, mint, pool, ts, decision_id, qty_raw, cost_sol, cost_sol, entry_price, entry_price, entry_price, ts, fees_sol, ts, hold_s, strategy, _chain_of(book),
         deposit_sol or None),
    ).fetchone()
    return int(row["id"])


def refund_deposits(conn, book: str, mint: str) -> float:
    """The mint's token-account deposits not yet returned (paid by the buy that opened the account, whichever position
    of the mint closes it), marked returned; their total in SOL. 0 when none was booked apart (a position bought before
    deposits were: its cost holds the rent, so the whole refund is its own)."""
    rows = conn.execute("UPDATE positions SET deposit_refunded = true WHERE book = %s AND mint = %s AND COALESCE(deposit_sol, 0) > 0 AND NOT deposit_refunded "
                        "RETURNING deposit_sol", (book, mint)).fetchall()
    return sum(float(r["deposit_sol"]) for r in rows)


def deposits_held(conn, book: str) -> float:
    """SOL the book's token accounts hold as deposits (their rent) until their close returns it: part of its wealth."""
    r = conn.execute("SELECT COALESCE(sum(deposit_sol), 0) AS s FROM positions WHERE book = %s AND COALESCE(deposit_sol, 0) > 0 AND NOT deposit_refunded",
                     (book,)).fetchone()
    return float(r["s"])


def book_account_close(conn, book: str, mint: str, lamports: int, closed: bool = True) -> tuple[float, int | None]:
    """A close of the mint's token account moved ``lamports`` into the wallet (its rent less its share of the fee; only
    the fee, < 0, when it failed and ``closed`` is False): the deposit the buy that opened it booked apart comes back
    (``refund_deposits``) and the rest -- the fee, or the whole rent of a legacy account opened before deposits were
    booked apart (``deposit_sol IS NULL``) -- is the realized P&L of the mint's latest closed position, whose sale
    emptied it. Returns ``(SOL credited to a position, position_id)``; ``(0.0, None)`` when no position should be
    credited (the book never held the mint, or the mint's closed position already had its deposit tracked/refunded,
    such as an intermediate hop ATA)."""
    lamports = int(_require_finite("lamports", lamports))
    refunded = refund_deposits(conn, book, mint) if closed else 0.0
    rest = lamports / config.LAMPORTS_PER_SOL - refunded
    r = conn.execute(
        "SELECT id, deposit_sol, deposit_refunded FROM positions "
        "WHERE book = %s AND mint = %s AND status = 'closed' "
        "ORDER BY closed_at DESC NULLS LAST, id DESC LIMIT 1",
        (book, mint),
    ).fetchone()
    if r is None:
        return 0.0, None
    pid = int(r["id"])
    if closed and refunded == 0.0:
        if r["deposit_sol"] is not None or r["deposit_refunded"]:
            return 0.0, None
        conn.execute("UPDATE positions SET deposit_refunded = true WHERE id = %s", (pid,))
    elif closed and refunded > 0.0 and not r["deposit_refunded"]:
        conn.execute("UPDATE positions SET deposit_refunded = true WHERE id = %s", (pid,))
    credit(conn, pid, rest)
    return rest, pid


def realize_partial(conn, *, position_id: int, qty_raw: int, cost_part: float, proceeds_sol: float, fees_sol: float,
                    price: float, ts: datetime | None = None) -> float | None:
    """Shrink an open position by qty_raw / cost_part and book proceeds − cost_part into realized_sol.
    Returns this sale's realized P&L, or None when the position is no longer open (nothing booked)."""
    if isinstance(qty_raw, bool) or not isinstance(qty_raw, (int, float)) or not math.isfinite(float(qty_raw)):
        raise ValueError(f"qty_raw must be a finite integer, got {qty_raw!r}")
    qty_raw = int(qty_raw)
    if qty_raw <= 0:
        raise ValueError(f"qty_raw must be positive, got {qty_raw!r}")
    cost_part = _require_finite("cost_part", cost_part, non_negative=True)
    proceeds_sol = _require_finite("proceeds_sol", proceeds_sol)
    fees_sol = _require_finite("fees_sol", fees_sol, non_negative=True)
    price = _require_finite("price", price, non_negative=True)
    ts = ts or datetime.now(timezone.utc)
    realized = _require_finite("realized", proceeds_sol - cost_part)
    r = conn.execute(
        """UPDATE positions SET qty = qty - %s, initial_cost_sol = COALESCE(initial_cost_sol, cost_sol),
             cost_sol = cost_sol - %s, realized_sol = COALESCE(realized_sol, 0) + %s,
             fees_sol = fees_sol + %s, last_mark_price=%s, last_mark_ts=%s WHERE id=%s AND status='open' RETURNING id""",
        (qty_raw, cost_part, realized, fees_sol, price, ts, position_id)).fetchone()
    return realized if r else None


def close_position(conn, *, position_id: int, exit_price: float, proceeds_sol: float, fees_sol: float,
                   decision_id: int | None, forced_kind: str | None, ts: datetime | None = None) -> float | None:
    """Close an open position; realized_sol accumulates (earlier partial sales + proceeds − remaining cost).
    Returns this sale's realized P&L, or None when the position was not open (already closed: nothing booked)."""
    exit_price = _require_finite("exit_price", exit_price, non_negative=True)
    proceeds_sol = _require_finite("proceeds_sol", proceeds_sol)
    fees_sol = _require_finite("fees_sol", fees_sol, non_negative=True)
    ts = ts or datetime.now(timezone.utc)
    r = conn.execute(
        """UPDATE positions SET status='closed', closed_at=%s, exit_decision_id=%s, exit_price=%s,
             realized_sol=COALESCE(realized_sol, 0) + %s - cost_sol, fees_sol=fees_sol+%s, forced_exit_kind=%s,
             last_mark_price=%s, last_mark_ts=%s WHERE id=%s AND status='open' RETURNING %s - cost_sol AS realized""",
        (ts, decision_id, exit_price, proceeds_sol, fees_sol, forced_kind, exit_price, ts, position_id, proceeds_sol),
    ).fetchone()
    if r is None:
        log.warning("close_position: position %s is not open; nothing booked", position_id)
        return None
    return _require_finite("realized", r["realized"])


def credit(conn, position_id: int, sol: float) -> None:
    """Book ``sol`` that reached the wallet after a position closed (its token account's rent refunded, a dead-bag's tokens
    swept) onto that position's realized P&L."""
    sol = _require_finite("sol", sol)
    conn.execute("UPDATE positions SET realized_sol = COALESCE(realized_sol, 0) + %s WHERE id = %s", (sol, position_id))


def record_dead_bag_sweep(conn, *, position_id: int, exit_price: float, proceeds_sol: float, fees_sol: float = 0.0,
                          full: bool = True, ts: datetime | None = None) -> None:
    """Book a dead-bag sweep's proceeds onto ``position_id``. When ``full`` is True (sold the held balance), finalize
    ``exit_price``, ``closed_at`` and ``forced_exit_kind='dead_bag_sweep'`` so it no longer reports as an unsold -100%
    write-off while keeping ``realized_sol`` exact (``fees_sol`` is informational; Solana balance deltas include fees)."""
    exit_price = _require_finite("exit_price", exit_price, non_negative=True)
    proceeds_sol = _require_finite("proceeds_sol", proceeds_sol)
    fees_sol = _require_finite("fees_sol", fees_sol, non_negative=True)
    ts = ts or datetime.now(timezone.utc)
    if full:
        conn.execute(
            """UPDATE positions SET realized_sol = COALESCE(realized_sol, 0) + %s, fees_sol = fees_sol + %s,
                 exit_price = CASE WHEN %s > 0 THEN %s ELSE exit_price END,
                 closed_at = %s, forced_exit_kind = 'dead_bag_sweep',
                 last_mark_price = CASE WHEN %s > 0 THEN %s ELSE last_mark_price END, last_mark_ts = %s
               WHERE id = %s""",
            (proceeds_sol, fees_sol, exit_price, exit_price, ts, exit_price, exit_price, ts, position_id),
        )
    else:
        conn.execute(
            """UPDATE positions SET realized_sol = COALESCE(realized_sol, 0) + %s, fees_sol = fees_sol + %s,
                 last_mark_price = CASE WHEN %s > 0 THEN %s ELSE last_mark_price END, last_mark_ts = %s
               WHERE id = %s""",
            (proceeds_sol, fees_sol, exit_price, exit_price, ts, position_id),
        )


def last_dead_bag(conn, book: str, mint: str) -> int | None:
    """The most recent position of ``mint`` written off as a dead-bag in ``book`` (its later sweeps' proceeds are its)."""
    r = conn.execute("SELECT id FROM positions WHERE book = %s AND mint = %s AND forced_exit_kind = 'dead_bag' ORDER BY closed_at DESC NULLS LAST, id DESC LIMIT 1",
                     (book, mint)).fetchone()
    return int(r["id"]) if r else None


def mark_positions(conn, book: str, prices: dict[str, float], last_swaps: dict[str, float], ts: datetime,
                   dt_s: float = 0.0) -> None:
    """Mark to the last price; track the peak; accrue satiety = Σ max(unrealized return, 0) × dt while in profit."""
    dt_s = float(dt_s) if dt_s is not None and math.isfinite(float(dt_s)) and float(dt_s) >= 0.0 else 0.0
    rows = conn.execute("SELECT id, mint, peak_price, entry_price, satiety FROM positions WHERE book=%s AND status='open'", (book,)).fetchall()
    for r in rows:
        raw_p = prices.get(r["mint"])
        if raw_p is None:
            continue
        try:
            p = float(raw_p)
        except (TypeError, ValueError):
            log.warning("mark_positions(%s): ignoring non-numeric price %r for %s", book, raw_p, r["mint"])
            continue
        if not math.isfinite(p) or p <= 0.0:
            log.warning("mark_positions(%s): ignoring invalid price %r for %s", book, raw_p, r["mint"])
            continue
        raw_peak = float(r["peak_price"] or 0.0)
        peak = max(raw_peak if math.isfinite(raw_peak) else 0.0, p)
        entry = float(r["entry_price"] or 0.0)
        u = (p / entry - 1.0) if (math.isfinite(entry) and entry > 0.0) else 0.0
        raw_sat = float(r["satiety"] or 0.0)
        sat = (raw_sat if math.isfinite(raw_sat) else 0.0) + max(u, 0.0) * dt_s
        ls = last_swaps.get(r["mint"])
        ls_dt = datetime.fromtimestamp(ls, tz=timezone.utc) if (ls is not None and math.isfinite(float(ls))) else None
        conn.execute("UPDATE positions SET last_mark_price=%s, last_mark_ts=%s, peak_price=%s, satiety=%s, "
                     "last_swap_ts=COALESCE(%s, last_swap_ts) WHERE id=%s",
                     (p, ts, peak, sat, ls_dt, r["id"]))


def record_wealth_mark(conn, *, beat_id: int, book: str, ts: datetime, sol_free: float, positions_value: float,
                       exit_cost: float, wealth: float, peak: float, drawdown: float, exposure: float, n_open: int,
                       upsert: bool = False) -> None:
    """Persist a ``wealth_marks`` row with strict finite validation on every numeric column."""
    sol_free = _require_finite("sol_free", sol_free)
    positions_value = _require_finite("positions_value", positions_value)
    exit_cost = _require_finite("exit_cost", exit_cost, non_negative=True)
    wealth = _require_finite("wealth", wealth)
    peak = _require_finite("peak", peak)
    drawdown = _require_finite("drawdown", drawdown)
    exposure = _require_finite("exposure", exposure, non_negative=True)
    if isinstance(n_open, bool) or not isinstance(n_open, (int, float)) or not math.isfinite(float(n_open)) or int(n_open) < 0:
        raise ValueError(f"n_open must be a non-negative integer, got {n_open!r}")
    n_open = int(n_open)
    if upsert:
        conn.execute(
            "INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (beat_id, book) DO UPDATE SET sol_free = EXCLUDED.sol_free, positions_value = EXCLUDED.positions_value, "
            "exit_cost = EXCLUDED.exit_cost, wealth = EXCLUDED.wealth, peak = EXCLUDED.peak, drawdown = EXCLUDED.drawdown, "
            "exposure = EXCLUDED.exposure, n_open = EXCLUDED.n_open",
            (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open),
        )
    else:
        conn.execute(
            "INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open),
        )


def verify_fills() -> None:
    """Reconcile live positions against on-chain token balances; prints mismatches, writes wallet_events."""
    from ..chain.rpc import HttpSolanaRpc
    from ..db.connection import transaction
    from ..signer import client
    rpc = HttpSolanaRpc()
    pub = client.get().call("pubkeys")["trading"]
    accounts = rpc.get_token_accounts_by_owner(pub)
    onchain = {a["mint"]: int(a["amount"]) for a in accounts}
    with transaction() as conn:
        pos = open_positions(conn, "live")
        mismatches = []
        for p in pos:
            have = onchain.get(p["mint"], 0)
            if abs(have - int(p["qty"])) > max(1, int(p["qty"]) // 1000):
                mismatches.append({"mint": p["mint"], "db_qty": int(p["qty"]), "onchain": have})
        stray = [m for m, a in onchain.items() if a > 0 and m not in {p["mint"] for p in pos} and m != config.WSOL_MINT]
        conn.execute("INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('verify_fills', %s, %s)",
                     (pub, json.dumps({"mismatches": mismatches, "stray_mints": stray, "n_positions": len(pos)})))
    print(json.dumps({"positions": len(pos), "mismatches": mismatches, "stray_mints": stray}, indent=1))
