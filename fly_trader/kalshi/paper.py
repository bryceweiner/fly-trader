"""The Kalshi paper books' shared arithmetic (agent/paper_trading.py for prediction markets): cash and bankroll from the
capital cap, position sizing from the fly's certainty bands and a walk of the order book (``kalshi/fees.fill_budget``), the
taker arm's entries, settlement of positions when their market resolves, marks and wealth per minute (``wealth_marks``,
in USD), and the book's own drawdown halt. Every entry, block and settlement is a ``decisions`` row (``mint`` = ticker,
``pool`` = side, ``size_sol`` = dollars).

Books: ``paper_kalshi_taker`` (IOC at the worst level of the book walk) and ``paper_kalshi_maker`` (kalshi/maker.py);
their live mirrors ``live_kalshi_taker`` / ``live_kalshi_maker`` (kalshi/live.py) reuse ``settle`` and ``mark``.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone

from .. import config
from ..agent import rails, sizing
from .fees import BookLevel, OrderBook, effective_price_cents, fill_budget, kalshi_fee_rate_cents

log = logging.getLogger(__name__)
BOOKS = {"taker": "paper_kalshi_taker", "maker": "paper_kalshi_maker"}
LIVE_BOOKS = {"taker": "live_kalshi_taker", "maker": "live_kalshi_maker"}
MAX_POSITION_FRACTION = 0.10           # of the cap in one position
PAYOUT_CENTS = 100.0


def cap_cents() -> float:
    return float(config.KALSHI_CAPITAL_USD) * 100.0


def open_positions(conn, book: str) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM kalshi_positions WHERE book = %s AND status = 'open' ORDER BY opened_at ASC, id ASC", (book,)).fetchall()]


def realized_cents(conn, book: str) -> float:
    r = conn.execute("SELECT COALESCE(sum(realized_cents), 0) AS s FROM kalshi_positions WHERE book = %s AND status <> 'open'", (book,)).fetchone()
    return float(r["s"] or 0.0)


def open_cost_cents(conn, book: str) -> float:
    r = conn.execute("SELECT COALESCE(sum(cost_cents + fee_cents), 0) AS s FROM kalshi_positions WHERE book = %s AND status = 'open'", (book,)).fetchone()
    return float(r["s"] or 0.0)


def resting_cents(conn, book: str) -> float:
    """Collateral tied up by resting and in-flight buy orders (price × remaining contracts)."""
    r = conn.execute(
        "SELECT COALESCE(sum(price_cents * GREATEST(COALESCE(remaining, count), 0)), 0) AS s "
        "FROM kalshi_orders WHERE book = %s AND status IN ('resting', 'submitted', 'submitting', 'timeout') "
        "AND COALESCE(action, 'buy') = 'buy'",
        (book,),
    ).fetchone()
    return float(r["s"] or 0.0)


def cash_cents(conn, book: str) -> float:
    """A paper book's cash: the cap, plus what settled, minus what is out in positions and resting orders."""
    return cap_cents() + realized_cents(conn, book) - open_cost_cents(conn, book) - resting_cents(conn, book)


def side_quote(quotes: dict, ticker: str, side: str) -> tuple[float, float]:
    """(bid, ask) of ``side`` in cents from a YES quote (yes_bid, yes_ask); NaN where missing."""
    q = quotes.get(ticker)
    if not q:
        return math.nan, math.nan
    yb, ya = q[0], q[1]
    yb = yb if yb is not None and math.isfinite(yb) else math.nan; ya = ya if ya is not None and math.isfinite(ya) else math.nan
    return (yb, ya) if side == "yes" else (100.0 - ya, 100.0 - yb)


def top_of_book(quotes: dict, ticker: str, side: str) -> OrderBook:
    """The order book from the top of book alone (bid sizes are contracts): what the taker arm walks when no depth is held.
    Rejects crossed/locked quotes (``yb >= ya``) and fails closed to zero depth on missing/zero/non-finite sizes."""
    q = quotes.get(ticker)
    if not q or len(q) < 2:
        return OrderBook(yes_bids=(), no_bids=(), ticker=ticker)
    try:
        yb = float(q[0]) if q[0] is not None else math.nan
        ya = float(q[1]) if q[1] is not None else math.nan
    except (TypeError, ValueError):
        return OrderBook(yes_bids=(), no_bids=(), ticker=ticker)
    if math.isfinite(yb) and math.isfinite(ya) and yb >= ya:
        return OrderBook(yes_bids=(), no_bids=(), ticker=ticker)

    def _qty(val) -> int:
        if val is None or isinstance(val, bool):
            return 0
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(fv) or fv <= 0.0:
            return 0
        return int(math.floor(fv))

    bs = _qty(q[2]) if len(q) > 2 else 0
    as_ = _qty(q[3]) if len(q) > 3 else 0
    yes_px = int(round(yb)) if (math.isfinite(yb) and 1.0 <= yb <= 99.0) else None
    no_px = int(round(100.0 - ya)) if (math.isfinite(ya) and 1.0 <= ya <= 99.0) else None
    if yes_px is not None and no_px is not None and yes_px >= 100 - no_px:
        return OrderBook(yes_bids=(), no_bids=(), ticker=ticker)
    yes_bids = (BookLevel(yes_px, bs),) if (yes_px is not None and 1 <= yes_px <= 99 and bs > 0) else ()
    no_bids = (BookLevel(no_px, as_),) if (no_px is not None and 1 <= no_px <= 99 and as_ > 0) else ()
    return OrderBook(yes_bids=yes_bids, no_bids=no_bids, ticker=ticker)


def budget_cents(edge: float, line: float, table: list | None, bankroll: float, cash: float, deployed: float) -> tuple[float, str]:
    """Dollars (in cents) to put behind one pick: the certainty band's fractional Kelly (``config.KELLY_FRACTION`` × band
    Kelly) of the bankroll (agent/sizing.py), capped at ``MAX_POSITION_FRACTION`` of the cap, the slate fraction of the
    cap across every open position, and the cash above the floor."""
    band = sizing.band_for(table or [], float(edge) - float(line))
    k = float((band or {}).get("kelly") or 0.0)
    kf = float(config.KELLY_FRACTION)
    if not math.isfinite(k) or k <= 0 or not math.isfinite(kf) or kf <= 0:
        return 0.0, "no certainty band with an edge" if not band else f"band at margin ≥ {band['lo']:.3f} has no edge (kelly 0)"
    want = k * kf * bankroll
    cap = cap_cents(); room_slate = cap * config.KALSHI_MAX_SLATE_FRACTION - deployed
    room_cash = cash - config.KALSHI_CASH_FLOOR_USD * 100.0
    size = min(want, cap * MAX_POSITION_FRACTION, room_slate, room_cash)
    if size <= 0:
        return 0.0, "slate full" if room_slate <= 0 else "cash at the floor"
    return float(size), f"kelly {k:.2f} × {kf:g} × bankroll ${bankroll / 100:.2f}" + (" (capped)" if size < want else "")


def maker_fee_cents(price_cents: float, ticker: str, charged: bool) -> float:
    return config.KALSHI_MAKER_FEE_FACTOR / config.KALSHI_FEE_FACTOR * kalshi_fee_rate_cents(price_cents, ticker) if charged else 0.0


def order_maker_fee_cents(price_cents: float, quantity: float, ticker: str, charged: bool) -> float:
    """Ceiled per-order maker fee matching exchange cent rounding."""
    if not charged or quantity <= 0:
        return 0.0
    return float(math.ceil(round(maker_fee_cents(price_cents, ticker, True) * float(quantity), 6)))


def decision(conn, *, beat_id: int, run_id: str, ts: datetime, ticker: str, side: str, kind: str, edge: float | None, usd: float, reason: str, detail: dict,
             rail: str | None = None, book: str | None = None) -> int:
    return int(conn.execute("INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, rail, reason, detail, book_targets) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,false,%s,%s,%s,%s) RETURNING id",
                            (beat_id, run_id, ts, ticker, side, kind, edge, usd, rail, reason, json.dumps({**detail, "book": book}, default=str), [book] if book else None)).fetchone()["id"])


def open_position(conn, *, book: str, ticker: str, side: str, contracts: float, cost_cents: float, fee_cents: float, avg_price: float, decision_id: int | None,
                  order_id: str | None, strategy: str | None, arm: str, score: float | None, line: float | None, ts: datetime) -> int:
    return int(conn.execute("INSERT INTO kalshi_positions (book, ticker, side, contracts, cost_cents, fee_cents, avg_price_cents, opened_at, entry_decision_id, order_id, strategy, arm, score, line) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                            (book, ticker, side, contracts, cost_cents, fee_cents, avg_price, ts, decision_id, order_id, strategy, arm, score, line)).fetchone()["id"])


def blocked_reason(conn, book: str) -> str | None:
    c = rails.load_circuit(conn, rails.KALSHI_CIRCUIT)
    if c.kill_switch:
        return "kill switch"
    if c.entries_paused:
        return "paused"
    if rails.book_halted(conn, book):
        return "book halted"
    return None


def taker_entries(conn, **kw) -> dict:
    """The taker arm's entries for one minute: ``plan_taker_entries`` (its arguments), then ``book_taker_entries``."""
    return book_taker_entries(conn, plan_taker_entries(conn, **kw))


def book_taker_entries(conn, plan: dict) -> dict:
    """Opens the paper positions of ``plan`` (``plan_taker_entries``): after the live mirror has sent its orders.
    Re-verifies live cash balance reservation above ``KALSHI_CASH_FLOOR_USD`` before opening each lot."""
    book = plan["book"]
    floor = float(config.KALSHI_CASH_FLOOR_USD) * 100.0
    avail_cash = cash_cents(conn, book)
    booked = 0
    for e, r in zip(plan["entries"], plan.pop("rows", [])):
        needed = float(r["cost_cents"]) + float(r["fee_cents"])
        if needed > avail_cash + 1e-6 or (avail_cash - needed) < floor - 1e-6:
            log.warning(
                "paper taker booking refused for %s (%s): cost %.2fc exceeds available cash %.2fc above floor %.2fc",
                r["ticker"], r["side"], needed, avail_cash, floor,
            )
            e["skipped_cash"] = True
            continue
        e["position_id"] = open_position(conn, book=book, order_id=None, arm="taker", ts=plan["ts"], **r)
        avail_cash -= needed
        booked += 1
    plan["entered"] = booked
    plan["cash_cents"] = avail_cash
    return plan


def plan_taker_entries(conn, *, book: str, run_id: str, beat_id: int, ts: datetime, picks: list[dict], quotes: dict, orderbooks: dict | None = None,
                       kind: str = "kalshi_taker") -> dict:
    """The taker arm's entries for one minute, decided but not booked (live money first, CLAUDE.md: the live mirror buys
    from ``entries`` before ``book_taker_entries`` opens the paper positions). ``picks``: [{ticker, side, p, edge, line,
    table, strategy, hold_s}] at or above the line; each is sized (``budget_cents``) and walked through its order book
    (``orderbooks[ticker]`` when held, else the top of book) at ``p``; a fill is planned at its fee-inclusive VWAP with the
    walk's worst level as the limit (what the live mirror submits as an IOC). One position per (market, side); the other
    side of a held market is skipped. Every entry and blocked pick is a ``decisions`` row. Enforces strict cash balance
    reservation (including minute-0 entries and ceiled-fee fills) so cash never breaches ``KALSHI_CASH_FLOOR_USD``."""
    opens = open_positions(conn, book); held = {(p["ticker"], p["side"]) for p in opens}; held_markets = {p["ticker"] for p in opens}
    cash = cash_cents(conn, book); deployed = open_cost_cents(conn, book) + resting_cents(conn, book); bankroll = cash + deployed
    floor = float(config.KALSHI_CASH_FLOOR_USD) * 100.0
    blocked = blocked_reason(conn, book); entries = []; rows = []; n = 0
    for pk in picks:
        tk, side = pk["ticker"], pk["side"]; edge = float(pk["edge"]); usd0 = 0.0
        if (tk, side) in held or tk in held_markets or blocked:
            rail = blocked or ("held" if (tk, side) in held else "other side held")
            decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="blocked", edge=edge, usd=usd0, reason=f"{kind} pick not taken", rail=rail,
                     detail={"edge": edge, "line": pk["line"], "strategy": pk.get("strategy"), "p": pk.get("p")}, book=book)
            continue
        room_cash = cash - floor
        if room_cash <= 0.0:
            decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="blocked", edge=edge, usd=0.0, reason="cash at the floor", rail="cash",
                     detail={"edge": edge, "line": pk["line"], "strategy": pk.get("strategy"), "p": pk.get("p"), "cash_cents": cash, "floor_cents": floor}, book=book)
            continue
        size, why = budget_cents(edge, pk["line"], pk.get("table"), bankroll, cash, deployed)
        if size <= 0:
            decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="blocked", edge=edge, usd=0.0, reason=why, rail="sizing",
                     detail={"edge": edge, "line": pk["line"], "strategy": pk.get("strategy"), "p": pk.get("p")}, book=book)
            continue
        eff_budget = min(size, room_cash)
        ob = (orderbooks or {}).get(tk) or top_of_book(quotes, tk, side)
        fill = fill_budget(ob, side, float(pk["p"]), eff_budget, min_payout_cents=config.KALSHI_MIN_PAYOUT_CENTS)
        if fill.is_fillable and (fill.cost_cents > room_cash + 1e-9 or fill.cost_cents > cash + 1e-9):
            # Ceiled per-order fee can push fill.cost_cents slightly above eff_budget; tighten budget to preserve cash floor.
            tight = max(0.0, math.floor(room_cash) - (fill.cost_cents - math.floor(room_cash)))
            if tight > 0.0:
                fill = fill_budget(ob, side, float(pk["p"]), tight, min_payout_cents=config.KALSHI_MIN_PAYOUT_CENTS)
            if fill.is_fillable and (fill.cost_cents > room_cash + 1e-9 or fill.cost_cents > cash + 1e-9):
                decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="blocked", edge=edge, usd=fill.cost_cents / 100.0,
                         reason=f"cash reservation exceeded: cost {fill.cost_cents}c > available {room_cash:.1f}c", rail="cash",
                         detail={"edge": edge, "line": pk["line"], "strategy": pk.get("strategy"), "p": pk.get("p"), "cost_cents": fill.cost_cents, "room_cash_cents": room_cash}, book=book)
                continue
        if not fill.is_fillable:
            decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="blocked", edge=edge, usd=eff_budget / 100.0, reason=f"book walk: {fill.stopped_reason}",
                     rail="paper_fill", detail={"edge": edge, "line": pk["line"], "strategy": pk.get("strategy"), "p": pk.get("p"), "budget_cents": eff_budget, "best_ask": fill.best_ask_cents}, book=book)
            continue
        cost = fill.cost_cents - fill.fee_cents; fee = fill.fee_cents
        did = decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind=f"{kind}_enter", edge=edge, usd=fill.cost_cents / 100.0,
                       reason=f"{pk.get('strategy') or 'ev'}: edge {edge:.3f} ≥ {pk['line']:.3f}; {why}; {fill.quantity} × {fill.vwap_cents:.1f}c (limit {fill.limit_price_cents}c)",
                       detail={"edge": edge, "line": pk["line"], "strategy": pk.get("strategy"), "p": pk.get("p"), "contracts": fill.quantity, "vwap_cents": fill.vwap_cents,
                               "limit_price_cents": fill.limit_price_cents, "fee_cents": fee, "levels": fill.levels_taken, "budget_cents": eff_budget, "hold_s": pk.get("hold_s")}, book=book)
        rows.append(dict(ticker=tk, side=side, contracts=float(fill.quantity), cost_cents=float(cost), fee_cents=float(fee), avg_price=cost / fill.quantity, decision_id=did,
                         strategy=pk.get("strategy"), score=edge, line=pk["line"]))
        held.add((tk, side)); held_markets.add(tk); cash -= fill.cost_cents; deployed += fill.cost_cents; n += 1
        entries.append({"position_id": None, "decision_id": did, "ticker": tk, "side": side, "contracts": fill.quantity, "limit_price_cents": fill.limit_price_cents,
                        "vwap_cents": fill.vwap_cents, "cost_cents": fill.cost_cents, "p": pk.get("p"), "edge": edge, "line": pk["line"], "strategy": pk.get("strategy")})
    return {"entered": n, "entries": entries, "blocked": blocked, "cash_cents": cash, "book": book, "ts": ts, "rows": rows}


def settle(
    conn,
    *,
    book: str,
    results: dict,
    ts: datetime,
    run_id: str | None = None,
    beat_id: int | None = None,
    payouts: dict | None = None,
    contracts_by_ticker: dict[str, float] | None = None,
) -> list[dict]:
    """Close the book's open positions in markets that resolved (``results``: ticker → 'yes'|'no'); a contract on the
    winning side pays 100c ($1) and a losing contract pays 0c ($0).

    When multiple open lots exist for the same ticker (or when ``contracts_by_ticker`` requests partial settlement),
    contracts and ``payouts`` (ticker → ``(total_payout_cents, total_fee_cents)``) are allocated strictly **FIFO**
    (oldest ``opened_at, id`` first), never double-counting ticker-level payouts across lots."""
    by_ticker: dict[str, list[dict]] = {}
    for p in open_positions(conn, book):
        res = results.get(p["ticker"])
        if res not in ("yes", "no"):
            continue
        by_ticker.setdefault(p["ticker"], []).append(p)

    out: list[dict] = []
    for tk, lots in by_ticker.items():
        res = results[tk]
        # Determine FIFO slice of each lot being settled (full lots unless contracts_by_ticker specifies a partial cap).
        cap_q = None if (contracts_by_ticker is None or tk not in contracts_by_ticker) else max(0.0, float(contracts_by_ticker[tk]))
        slices: list[tuple[dict, float, bool]] = []   # (lot, qty_settling, is_full_lot)
        rem_q = cap_q
        for p in lots:
            lot_q = float(p["contracts"])
            if lot_q <= 0.0:
                continue
            if rem_q is None:
                slices.append((p, lot_q, True))
            else:
                if rem_q <= 1e-12:
                    break
                take = min(lot_q, rem_q)
                is_full = take >= lot_q - 1e-9
                slices.append((p, lot_q if is_full else take, is_full))
                rem_q -= take
        if not slices:
            continue

        tot_q = sum(q for _, q, _ in slices)
        winning_indices = [idx for idx, (p, _, _) in enumerate(slices) if p["side"] == res]
        has_override = bool(payouts and tk in payouts)
        if has_override:
            tot_payout = max(0.0, float(payouts[tk][0]))
            tot_fee = max(0.0, float(payouts[tk][1]))
        else:
            tot_payout = 0.0
            tot_fee = 0.0

        # Allocate binary $0/$1 payouts strictly FIFO across winning lots (losing lots always get 0c).
        lot_payouts = [0.0] * len(slices)
        if has_override:
            rem_p = tot_payout
            for w_pos, idx in enumerate(winning_indices):
                _p, q_i, _full = slices[idx]
                face_i = PAYOUT_CENTS * q_i
                if w_pos == len(winning_indices) - 1:
                    lot_payouts[idx] = rem_p
                    rem_p = 0.0
                else:
                    alloc = min(rem_p, face_i)
                    lot_payouts[idx] = alloc
                    rem_p -= alloc
        else:
            for idx in winning_indices:
                lot_payouts[idx] = PAYOUT_CENTS * slices[idx][1]

        # Allocate settlement fee proportionally by settled contract count with exact conservation.
        lot_fees = [0.0] * len(slices)
        if has_override and tot_fee > 0.0 and tot_q > 0.0:
            rem_f = tot_fee
            for idx, (_p, q_i, _full) in enumerate(slices):
                if idx == len(slices) - 1:
                    lot_fees[idx] = rem_f
                else:
                    alloc_f = tot_fee * (q_i / tot_q)
                    lot_fees[idx] = alloc_f
                    rem_f -= alloc_f

        for idx, (p, q_i, is_full) in enumerate(slices):
            won = p["side"] == res
            payout = lot_payouts[idx]
            fee_s = lot_fees[idx]
            lot_q = float(p["contracts"])
            frac = 1.0 if is_full else (q_i / max(lot_q, 1e-12))
            cost_part = float(p["cost_cents"]) if is_full else float(p["cost_cents"]) * frac
            fee_part = float(p["fee_cents"]) if is_full else float(p["fee_cents"]) * frac
            realized = payout - cost_part - fee_part - fee_s
            did = None
            if run_id is not None and beat_id is not None:
                did = decision(
                    conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=p["ticker"], side=p["side"], kind="kalshi_settle",
                    edge=p.get("score"), usd=payout / 100.0,
                    reason=f"settled {res}: {'won' if won else 'lost'} {realized / 100:+.2f} USD",
                    detail={"payout_cents": payout, "realized_cents": realized, "position": int(p["id"]), "contracts": q_i, "partial": not is_full},
                    book=book,
                )
            if is_full:
                conn.execute(
                    "UPDATE kalshi_positions SET status = 'settled', closed_at = %s, result = %s, "
                    "payout_cents = COALESCE(payout_cents, 0) + %s, "
                    "realized_cents = COALESCE(realized_cents, 0) + %s, "
                    "exit_decision_id = %s WHERE id = %s",
                    (ts, res, payout, realized, did, int(p["id"])),
                )
            else:
                rem_contracts = lot_q - q_i
                rem_cost = float(p["cost_cents"]) - cost_part
                rem_fee = float(p["fee_cents"]) - fee_part
                conn.execute(
                    "UPDATE kalshi_positions SET contracts = %s, cost_cents = %s, fee_cents = %s WHERE id = %s",
                    (rem_contracts, rem_cost, rem_fee, int(p["id"])),
                )
                conn.execute(
                    "INSERT INTO kalshi_positions (book, ticker, side, contracts, cost_cents, fee_cents, avg_price_cents, opened_at, closed_at, entry_decision_id, exit_decision_id, "
                    "order_id, status, result, payout_cents, realized_cents, strategy, arm, score, line) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'settled',%s,%s,%s,%s,%s,%s,%s)",
                    (book, p["ticker"], p["side"], q_i, cost_part, fee_part, p.get("avg_price_cents"), p.get("opened_at"), ts,
                     p.get("entry_decision_id"), did, p.get("order_id"), res, payout, realized, p.get("strategy"), p.get("arm"), p.get("score"), p.get("line")),
                )
            out.append({**p, "contracts": q_i, "cost_cents": cost_part, "fee_cents": fee_part, "result": res, "payout_cents": payout, "realized_cents": realized, "partial": not is_full})
    return out


def exit_value_cents(p: dict, quotes: dict) -> float:
    """What the position would fetch now: contracts × the side's bid, net of the taker fee (the training label's exit)."""
    bid, _ask = side_quote(quotes, p["ticker"], p["side"])
    if not math.isfinite(bid):
        bid = float(p.get("last_mark_cents") or p.get("avg_price_cents") or 0.0)
    bid = min(max(bid, 0.0), 100.0)
    fee = kalshi_fee_rate_cents(min(max(bid, 1.0), 99.0), p["ticker"]) if 0 < bid < 100 else 0.0
    return float(p["contracts"]) * max(bid - fee, 0.0)


def mark(conn, *, book: str, quotes: dict, ts: datetime, beat_id: int, cash: float | None = None) -> dict:
    """Marks, the wealth row (USD) and the book's own drawdown halt."""
    opens = open_positions(conn, book); value = 0.0; exposure = 0.0
    for p in opens:
        bid, _ = side_quote(quotes, p["ticker"], p["side"])
        if math.isfinite(bid):
            conn.execute("UPDATE kalshi_positions SET last_mark_cents = %s, last_mark_ts = %s WHERE id = %s", (bid, ts, int(p["id"])))
        value += exit_value_cents(p, quotes); exposure += float(p["cost_cents"]) + float(p["fee_cents"])
    cash = cash_cents(conn, book) if cash is None else float(cash)
    wealth = (cash + value + resting_cents(conn, book)) / 100.0
    rebase = rails.book_rebase_at(conn, book)
    pk = conn.execute("SELECT max(wealth) AS pk FROM wealth_marks WHERE book = %s AND (%s::timestamptz IS NULL OR ts > %s)", (book, rebase, rebase)).fetchone()
    peak = max(float(pk["pk"] or 0.0), wealth)
    conn.execute("INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                 "ON CONFLICT (beat_id, book) DO NOTHING",
                 (beat_id, book, ts, cash / 100.0, value / 100.0, 0.0, wealth, peak, (1.0 - wealth / peak) if peak > 0 else 0.0, exposure / 100.0, len(opens)))
    halted = rails.check_book_drawdown(conn, book, wealth, peak, drawdown=config.KALSHI_KILL_SWITCH_DRAWDOWN, unit="USD")
    return {"wealth": wealth, "peak": peak, "cash": cash / 100.0, "positions_value": value / 100.0, "open": len(opens), "halted": halted}


def eff_ask(ticker: str, ask: float) -> float:
    return effective_price_cents(min(max(ask, 1.0), 99.0), ticker)
