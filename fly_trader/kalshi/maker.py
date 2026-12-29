"""The maker arm (paper book ``paper_kalshi_maker``; mirrored live by kalshi/live.py): for every pick whose maker edge
clears the fly's line, a ``post_only`` bid one tick above the side's best bid and below its ask — the order the training
label assumes (kalshi/decisions.maker_rest / maker_filled). Each minute the plan is re-made:

- a new pick posts (``kalshi_orders`` status 'resting', expiring at min(close − ``KALSHI_MAKER_QUIET_MIN``, now +
  ``KALSHI_MAKER_TTL_H``)); nothing posts inside the quiet margin or beyond ``KALSHI_MAKER_MAX_RESTING`` open orders;
- a resting order stays at its price until it fills or expires, as the label's order does: re-pricing it when the book
  moves would be another order than the one trained on (and live, our own bid would be the best bid it chased);
- a resting order whose (market, side) the fly no longer picks is cancelled;
- paper adjudication against the minute's extremes (``kalshi_minutes``): a bid at ``r`` fills when the side's lowest ask
  reached ``r``, or a taker sold the side below ``r`` — or at ``r`` when the bid was first at its price (it improved on
  the best bid when posted); a fill opens a position with the maker fee where the series charges one; an order past its
  expiry expires.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone

from .. import config
from . import paper as P
from .decisions import maker_filled, maker_rest

log = logging.getLogger(__name__)
BOOK = P.BOOKS["maker"]


def quotes_cross(bid_cents: float, ask_cents: float) -> bool:
    """True when ``bid_cents >= ask_cents`` or either bound is non-finite (violates strict ``bid_cents < ask_cents``)."""
    if not (math.isfinite(bid_cents) and math.isfinite(ask_cents)):
        return True
    return float(bid_cents) >= float(ask_cents)


def opposing_quotes_cross(yes_price_cents: float, no_price_cents: float) -> bool:
    """On Kalshi's unified YES/NO book, a NO bid at ``no_price_cents`` is an effective YES ask at
    ``100 - no_price_cents``. Strict non-crossing requires ``yes_price_cents < 100 - no_price_cents``."""
    return quotes_cross(yes_price_cents, 100.0 - float(no_price_cents))


def rest_price(side_bid: float, side_ask: float) -> int:
    if quotes_cross(side_bid, side_ask) or not (1.0 <= float(side_bid) < float(side_ask) <= 99.0):
        raise ValueError(f"invalid or crossed quote for maker rest_price: bid={side_bid!r}, ask={side_ask!r}")
    r = int(maker_rest(side_bid, side_ask))
    if not (1 <= r < float(side_ask) <= 99):
        raise ValueError(f"maker rest price {r}c violates strict bid_cents < ask_cents ({side_ask}c)")
    return r


def resting(conn, book: str = BOOK) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM kalshi_orders WHERE book = %s AND status = 'resting' ORDER BY id", (book,)).fetchall()]


def _set_status(conn, oid: int, status: str, reason: str | None = None) -> None:
    conn.execute("UPDATE kalshi_orders SET status = %s, error = COALESCE(%s, error), updated_at = now() WHERE id = %s", (status, reason, oid))


def plan(conn, **kw) -> dict:
    """One minute of the maker arm: ``decide_plan`` (its arguments), then ``book_plan``."""
    return book_plan(conn, decide_plan(conn, **kw))


def book_plan(conn, d: dict) -> dict:
    """Books ``d`` (``decide_plan``): its cancelled orders leave 'resting' BEFORE any new post is inserted,
    enforcing the strict non-crossing invariant against opposing resting quotes."""
    for c in d["cancels"]:
        _set_status(conn, c["order_row"], "canceled", c.get("reason") or "no longer picked")
    for p in d["posted"]:
        row_vals = p.pop("row")
        book_p, tk_p, side_p, px_p = row_vals[0], row_vals[2], row_vals[3], float(row_vals[4])
        opp_side = "no" if side_p == "yes" else "yes"
        # Defensive invariant: enforce single active side per ticker (no opposing resting quote in this book).
        for opp in conn.execute(
            "SELECT id, price_cents FROM kalshi_orders WHERE book = %s AND ticker = %s AND side = %s AND status = 'resting'",
            (book_p, tk_p, opp_side),
        ).fetchall():
            yes_p, no_p = (px_p, float(opp["price_cents"])) if side_p == "yes" else (float(opp["price_cents"]), px_p)
            reason = "opposing quote self-cross prevention" if opposing_quotes_cross(yes_p, no_p) else "single active side per ticker"
            _set_status(conn, int(opp["id"]), "canceled", reason)
        p["order_row"] = int(conn.execute("INSERT INTO kalshi_orders (book, decision_id, ticker, side, action, price_cents, count, tif, post_only, expiration_ts, status, fill_count, "
                                          "remaining, fair_cents, margin_cents, strategy, request) VALUES (%s,%s,%s,%s,'buy',%s,%s,'good_till_canceled',true,%s,'resting',0,%s,%s,%s,%s,%s) "
                                          "RETURNING id", row_vals).fetchone()["id"])
    return d


def decide_plan(conn, *, book: str, run_id: str, beat_id: int, ts: datetime, now: float, picks: list[dict], quotes: dict, metas: dict, maker_fee: dict | None = None) -> dict:
    """One minute of the maker arm, decided but not booked: every cancel, post and blocked pick is a ``decisions`` row;
    ``cancels`` (the resting orders no longer picked, plus any opposing-side resting quote that would cross/match a new
    post) and ``posted`` are what the live mirror mirrors before ``book_plan`` writes them. ``picks``:
    [{ticker, side, p, edge, line, table, strategy}] with edge ≥ line (the maker strategies'); ``quotes``: ticker →
    (yes_bid, yes_ask, ...); ``metas``: ticker → MarketMeta (close_ts, maker_fee)."""
    have = resting(conn, book); by_key = {(o["ticker"], o["side"]): o for o in have}
    opens = P.open_positions(conn, book); held = {(p["ticker"], p["side"]) for p in opens}; held_markets = {p["ticker"] for p in opens}
    cash = P.cash_cents(conn, book); deployed = P.open_cost_cents(conn, book) + P.resting_cents(conn, book); bankroll = cash + deployed
    floor = float(config.KALSHI_CASH_FLOOR_USD) * 100.0
    blocked = P.blocked_reason(conn, book)
    wanted: dict[tuple, dict] = {}
    for pk in picks:
        key = (pk["ticker"], pk["side"]); meta = metas.get(pk["ticker"])
        if meta is None or meta.close_ts is None or key in held or pk["ticker"] in held_markets:
            continue
        if meta.close_ts - now <= config.KALSHI_MAKER_QUIET_MIN * 60.0:
            continue
        bid, ask = P.side_quote(quotes, pk["ticker"], pk["side"])
        if quotes_cross(bid, ask) or not (1 <= bid < ask <= 99):
            P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=pk["ticker"], side=pk["side"], kind="blocked", edge=float(pk["edge"]), usd=0.0,
                       reason=f"maker quote violates bid_cents < ask_cents (bid={bid}, ask={ask})", rail="self_cross",
                       detail={"edge": float(pk["edge"]), "line": pk["line"], "bid": bid, "ask": ask}, book=book)
            continue
        r_px = rest_price(bid, ask)
        wanted[key] = {**pk, "rest": r_px, "bid": bid, "ask": ask, "close_ts": meta.close_ts, "maker_fee": bool(meta.maker_fee)}

    # Same-minute single-active-side invariant: never post both YES and NO resting orders for one ticker
    # (prevents both crossing self-trades and simultaneous non-crossing fills violating single-position-per-market).
    for tk in sorted({k[0] for k in wanted}):
        wy = wanted.get((tk, "yes")); wn = wanted.get((tk, "no"))
        if wy is not None and wn is not None:
            crossing = opposing_quotes_cross(wy["rest"], wn["rest"])
            # Keep the side with higher edge (tie-break: existing resting order, else YES).
            y_score = (float(wy["edge"]), (tk, "yes") in by_key, 1)
            n_score = (float(wn["edge"]), (tk, "no") in by_key, 0)
            drop_side = "no" if y_score >= n_score else "yes"
            dropped = wanted.pop((tk, drop_side))
            P.decision(
                conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=drop_side, kind="blocked", edge=float(dropped["edge"]), usd=0.0,
                reason=(
                    f"opposing quote self-cross prevented (yes={wy['rest']}c, no={wn['rest']}c)"
                    if crossing else
                    f"single active side per ticker enforced (yes={wy['rest']}c, no={wn['rest']}c)"
                ),
                rail="self_cross" if crossing else "single_side",
                detail={"yes_rest": wy["rest"], "no_rest": wn["rest"], "kept_side": "yes" if drop_side == "no" else "no"},
                book=book,
            )

    posted, cancels, replaced = [], [], 0
    canceled_keys: set[tuple] = set()
    # cancellations: no longer picked (a picked order keeps its price: see the module docstring)
    for key, o in by_key.items():
        if wanted.get(key) is None:
            canceled_keys.add(key)
            cancels.append({"order_row": int(o["id"]), "decision_id": o.get("decision_id"), "ticker": o["ticker"], "side": o["side"], "reason": "no longer picked"})
            P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=o["ticker"], side=o["side"], kind="kalshi_maker_cancel", edge=None, usd=float(o["price_cents"]) * float(o["count"]) / 100.0,
                       reason="no longer picked", detail={"order": int(o["id"]), "price_cents": o["price_cents"]}, book=book)
            released = float(o["price_cents"]) * float(o["count"])
            cash += released
            deployed = max(0.0, deployed - released)

    n_rest = len(by_key) - len(canceled_keys)
    for key, w in wanted.items():
        if by_key.get(key) is not None and key not in canceled_keys:
            continue                                                    # still resting at the right price
        tk, side = key; edge = float(w["edge"])
        if blocked:
            P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="blocked", edge=edge, usd=0.0, reason="maker pick not posted", rail=blocked,
                       detail={"edge": edge, "line": w["line"], "strategy": w.get("strategy")}, book=book)
            continue
        # Enforce single active side per ticker: cancel any existing opposing resting order BEFORE posting.
        opp_key = (tk, "no" if side == "yes" else "yes")
        opp_order = by_key.get(opp_key)
        opp_canceled_now = False
        if opp_order is not None and opp_key not in canceled_keys:
            yes_p, no_p = (w["rest"], float(opp_order["price_cents"])) if side == "yes" else (float(opp_order["price_cents"]), w["rest"])
            crossing = opposing_quotes_cross(yes_p, no_p)
            cancel_reason = "opposing quote self-cross prevention" if crossing else "single active side per ticker"
            canceled_keys.add(opp_key)
            opp_canceled_now = True
            cancels.append({
                "order_row": int(opp_order["id"]),
                "decision_id": opp_order.get("decision_id"),
                "ticker": opp_order["ticker"],
                "side": opp_order["side"],
                "reason": cancel_reason,
            })
            P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=opp_order["ticker"], side=opp_order["side"], kind="kalshi_maker_cancel", edge=None,
                       usd=float(opp_order["price_cents"]) * float(opp_order["count"]) / 100.0,
                       reason=cancel_reason,
                       detail={"order": int(opp_order["id"]), "price_cents": opp_order["price_cents"], "new_side": side, "new_price_cents": w["rest"]}, book=book)
            n_rest -= 1
            released = float(opp_order["price_cents"]) * float(opp_order["count"])
            cash += released
            deployed = max(0.0, deployed - released)
        if n_rest >= config.KALSHI_MAKER_MAX_RESTING:
            P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="blocked", edge=edge, usd=0.0, reason="maker pick not posted", rail="max resting",
                       detail={"edge": edge, "line": w["line"], "resting": n_rest}, book=book)
            continue
        size, why = P.budget_cents(edge, w["line"], w.get("table"), bankroll, cash, deployed)
        rest = w["rest"]; fee1 = P.maker_fee_cents(rest, tk, w["maker_fee"]); eff = rest + fee1
        room_cash = max(0.0, cash - floor)
        spend_cap = min(max(0.0, size), room_cash)
        count = math.floor(spend_cap / eff) if (spend_cap > 0 and eff > 0) else 0
        # Account conservatively for ceiled per-order exchange maker fee so collateral never breaches budget/floor.
        while count >= 1 and (count * rest + P.order_maker_fee_cents(rest, count, tk, w["maker_fee"])) > spend_cap + 1e-9:
            count -= 1
        order_fee = P.order_maker_fee_cents(rest, count, tk, w["maker_fee"]) if count >= 1 else 0.0
        order_cost = count * rest + order_fee
        if count < 1 or (count * 100.0 - order_cost) < config.KALSHI_MIN_PAYOUT_CENTS:
            P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="blocked", edge=edge, usd=size / 100.0,
                       reason=why if size <= 0 else f"{count} contracts at {rest}c pay too little", rail="sizing", detail={"edge": edge, "line": w["line"], "budget_cents": size}, book=book)
            continue
        exp_ts = min(w["close_ts"] - config.KALSHI_MAKER_QUIET_MIN * 60.0, now + config.KALSHI_MAKER_TTL_H * 3600.0)
        did = P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=tk, side=side, kind="kalshi_maker_post", edge=edge, usd=count * rest / 100.0,
                         reason=f"{w.get('strategy') or 'ev'}: maker edge {edge:.3f} ≥ {w['line']:.3f}; {why}; {count} × {rest}c resting (bid {w['bid']:.0f}c, ask {w['ask']:.0f}c)",
                         detail={"edge": edge, "line": w["line"], "strategy": w.get("strategy"), "p": w.get("p"), "count": count, "rest_cents": rest, "fee_cents_each": fee1,
                                 "fee_cents_ceiled": order_fee, "expiration_ts": exp_ts, "canceled_opposing": opp_canceled_now}, book=book)
        row = (book, did, tk, side, rest, float(count), datetime.fromtimestamp(exp_ts, timezone.utc), float(count), float(w.get("p") or 0.0) * 100.0, float(w["ask"]) - rest,
               w.get("strategy"), json.dumps({"p": w.get("p"), "edge": edge, "line": w["line"], "bid": w["bid"], "ask": w["ask"]}, default=str))
        n_rest += 1; deployed += order_cost; cash -= order_cost
        posted.append({"order_row": None, "decision_id": did, "ticker": tk, "side": side, "price_cents": rest, "count": count, "expiration_ts": exp_ts, "p": w.get("p"), "edge": edge,
                       "line": w["line"], "strategy": w.get("strategy"), "maker_fee": w["maker_fee"], "row": row})
    return {"posted": posted, "cancels": cancels, "canceled": len(cancels), "replaced": replaced, "resting": n_rest, "blocked": blocked}


def side_extremes(ex: tuple, side: str) -> tuple[float, float]:
    """(lowest ask, lowest taker sale) of one side from a minute's ``(yes_ask_low, yes_bid_high, yes_sold_low,
    yes_bought_high)``: the NO ask is 100 − the YES bid, and a taker sold NO when it bought YES.
    Enforces strict ``0 < price < 100`` so sentinel empty-book 0/100 quotes never trigger phantom fills."""
    def _px(v) -> float:
        if v is None:
            return math.nan
        fv = float(v)
        return fv if (math.isfinite(fv) and 0.0 < fv < 100.0) else math.nan
    ask_low, bid_high, sold_low, bought_high = (tuple(ex) + (None, None))[:4]
    if side == "yes":
        return _px(ask_low), _px(sold_low)
    return 100.0 - _px(bid_high), 100.0 - _px(bought_high)


def adjudicate(conn, *, book: str, run_id: str, beat_id: int, ts: datetime, now: float, extremes: dict, metas: dict) -> dict:
    """Paper fills and expiries for the resting orders. ``extremes``: ticker → (yes_ask_low, yes_bid_high, yes_sold_low,
    yes_bought_high) of the minute (absent when the market had no message this minute: nothing traded)."""
    filled, expired = [], 0
    for o in resting(conn, book):
        exp = o["expiration_ts"].timestamp() if o.get("expiration_ts") else math.inf
        if now >= exp:
            _set_status(conn, int(o["id"]), "expired"); expired += 1
            continue
        ex = extremes.get(o["ticker"])
        if not ex:
            continue
        r = float(o["price_cents"]); ask_low, sold_low = side_extremes(ex, o["side"])
        bid_then = float((o.get("request") or {}).get("bid") or r)          # an order without its posting bid is taken as joining the queue
        if not bool(maker_filled(r, bid_then, ask_low, sold_low)):
            continue
        meta = metas.get(o["ticker"]); charged = bool(meta.maker_fee) if meta is not None else False
        count = float(o["count"])
        raw_fee = P.maker_fee_cents(r, o["ticker"], charged) * count
        fee = float(math.ceil(round(raw_fee, 6))) if (charged and raw_fee > 0) else 0.0
        cost = r * count
        conn.execute("UPDATE kalshi_orders SET status = 'filled', fill_count = %s, remaining = 0, avg_fill_cents = %s, fee_cents = %s, updated_at = now() WHERE id = %s", (count, r, fee, int(o["id"])))
        did = P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ts, ticker=o["ticker"], side=o["side"], kind="kalshi_maker_fill", edge=None, usd=cost / 100.0,
                         reason=f"resting {int(count)} × {int(r)}c filled (side ask low {ask_low:.0f}c, taker sale low {sold_low:.0f}c)", detail={"order": int(o["id"]), "fee_cents": fee}, book=book)
        pid = P.open_position(conn, book=book, ticker=o["ticker"], side=o["side"], contracts=count, cost_cents=cost, fee_cents=fee, avg_price=r, decision_id=o.get("decision_id"),
                              order_id=o.get("order_id"), strategy=o.get("strategy"), arm="maker", score=None, line=None, ts=ts)
        filled.append({"order_row": int(o["id"]), "position_id": pid, "decision_id": did, "ticker": o["ticker"], "side": o["side"], "count": count, "price_cents": r})
    return {"filled": filled, "expired": expired}
