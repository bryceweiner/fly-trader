"""Live execution for the Kalshi fly (books ``live_kalshi_taker`` / ``live_kalshi_maker``): the paper arms' decisions of
each minute mirrored on the dedicated subaccount, only when ``KALSHI_LIVE_ENABLED=1`` and every prerequisite holds
(config.kalshi_live_prerequisites_missing). Live money first (CLAUDE.md): ``orders`` runs the moment the fly has
decided, before any paper trade of the minute is booked -- the kill switch's liquidation, the taker's buys, the maker's
cancels and posts --, and ``after`` the minute's bookkeeping once the paper work is done (``minute``: both). Per minute:

- taker: every paper taker entry becomes an IOC order at the walk's worst level for as many contracts as the paper fill,
  sized down to the subaccount's cash (the cap is never exceeded); the exchange's fill count, cost and fees open the live
  position (``client_order_id`` 'fly-<decision id>', ``subaccount`` on every order);
- maker: every paper post becomes a GTC ``post_only`` order with the paper expiry; every paper cancel or replace cancels
  the live order carrying the same decision; fills arrive on the stream's ``fill`` channel (``kalshi_fills``, keyed by
  order id) and open live positions; resting orders are reconciled with ``GET /portfolio/orders`` every ``RECONCILE_S``;
- settlements: ``GET /portfolio/settlements`` closes live positions with the exchange's payout and fee; a market whose
  result the stream wrote settles at 100c per winning contract when the exchange row is late;
- wealth: subaccount cash + positions at the bid + resting collateral → ``wealth_marks`` per live book (USD); the kill
  switch (circuit 2, ``KALSHI_KILL_SWITCH_DRAWDOWN`` on the combined live wealth) blocks entries and, with
  ``KILL_SWITCH_LIQUIDATE``, from the next minute's orders cancels every resting order and sells every position IOC at
  the bid;
- gap: over the last ``GAP_TRADES`` settled live positions per arm, a mean return trailing the paper mirror's same
  decisions by more than ``GAP_MAX`` pauses entries (circuit 2) and raises an alert. Learning is unaffected.
Order failures feed the circuit breaker (``rails.record_failure``, circuit 2); a tripped circuit blocks entries.
"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timezone

import numpy as np

from .. import config
from ..agent import rails
from ..db.apilog import record_event
from . import paper as P
from .client import KalshiApiError
from .stream import normalize_fill_side_action
from .vendor.kalshi_client import kalshi_fee_rate_cents

log = logging.getLogger(__name__)
BOOKS = P.LIVE_BOOKS
MIRROR = P.BOOKS
GAP_TRADES, GAP_MAX = 50, 0.02
RECONCILE_S, SETTLE_LOOKBACK_S = 300.0, 3 * 86400.0
FILL_SYNC_LOOKBACK_S = 86400.0


def _is_order_gone_error(err: Exception) -> bool:
    """True when cancelling an order failed because it already filled, expired, or was cancelled on the exchange."""
    if not isinstance(err, KalshiApiError):
        return False
    msg = str(err).lower()
    return err.status == 404 or "not found" in msg or "already" in msg


def _c(v) -> float:
    try:
        return float(v) * 100.0 if v is not None else math.nan
    except (TypeError, ValueError):
        return math.nan


def _n(v, default=0.0) -> float:
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def order_facts(o: dict, side: str | None = None) -> dict:
    """What an exchange order object says about its fills: count, cost and fee in cents (handles both GET ``/portfolio/orders``
    ``*_dollars``/``*_fp`` objects and V2 ``POST /portfolio/events/orders`` responses without ``status``)."""
    filled = _n(o.get("fill_count_fp") if "fill_count_fp" in o else o.get("fill_count"))
    remaining = _n(o.get("remaining_count_fp") if "remaining_count_fp" in o else o.get("remaining_count"))
    eff_side = side or o.get("outcome_side") or o.get("side")
    cost = _c(o.get("taker_fill_cost_dollars")) if o.get("taker_fill_cost_dollars") is not None else _n(o.get("taker_fill_cost"), math.nan)
    if not math.isfinite(cost):
        cost = _c(o.get("maker_fill_cost_dollars")) if o.get("maker_fill_cost_dollars") is not None else _n(o.get("maker_fill_cost"), math.nan)
    if not math.isfinite(cost) and filled > 0 and o.get("average_fill_price") is not None:
        yes_px = _c(o.get("average_fill_price"))
        if math.isfinite(yes_px):
            cost = filled * ((100.0 - yes_px) if eff_side == "no" else yes_px)
    fee = _c(o.get("taker_fees_dollars")) if o.get("taker_fees_dollars") is not None else _n(o.get("taker_fees"), math.nan)
    if not math.isfinite(fee):
        fee = _c(o.get("maker_fees_dollars")) if o.get("maker_fees_dollars") is not None else _n(o.get("maker_fees"), math.nan)
    if not math.isfinite(fee) and filled > 0 and o.get("average_fee_paid") is not None:
        fee = _c(o.get("average_fee_paid")) * filled
    if not math.isfinite(fee):
        fee = 0.0
    price = _c(o.get("yes_price_dollars")) if o.get("yes_price_dollars") is not None else _n(o.get("yes_price"), math.nan)
    if eff_side == "no":
        np_ = _c(o.get("no_price_dollars")) if o.get("no_price_dollars") is not None else _n(o.get("no_price"), math.nan)
        price = np_ if math.isfinite(np_) else (100.0 - price if math.isfinite(price) else math.nan)
    status = o.get("status")
    if not status and o.get("order_id"):
        status = "resting" if remaining > 0 else ("executed" if filled > 0 else "canceled")
    return {"order_id": o.get("order_id"), "status": status, "filled": filled, "remaining": remaining, "cost_cents": cost, "fee_cents": fee,
            "price_cents": price}


class KalshiLiveMirror:
    def __init__(self, rest=None):
        if rest is None:
            from .client import rest as _rest
            rest = _rest()
        self.rest = rest; self.sub = config.KALSHI_SUBACCOUNT
        self.last_reconcile = 0.0; self.last_settle_ts = int(time.time() - SETTLE_LOOKBACK_S)
        self.last_fill_sync_ts = int(time.time() - FILL_SYNC_LOOKBACK_S)
        self.cash_cents: float | None = None; self.portfolio_value_cents: float | None = None

    # ---- exchange state ----
    def balance_snapshot(self) -> tuple[float, float | None]:
        """Return ``(cash_cents, portfolio_value_cents_or_None)`` from ``GET /portfolio/balance``."""
        b = self.rest.balance(self.sub)
        if b.get("balance_cents") is not None:
            cash = _n(b.get("balance_cents"), 0.0)
        elif b.get("balance_dollars") is not None:
            cash = _c(b.get("balance_dollars"))
        else:
            cash = _n(b.get("balance"), 0.0)
        pv: float | None = None
        if b.get("portfolio_value_cents") is not None:
            pv = _n(b.get("portfolio_value_cents"), 0.0)
        elif b.get("portfolio_value_dollars") is not None:
            pv = _c(b.get("portfolio_value_dollars"))
        elif b.get("portfolio_value") is not None:
            pv = _n(b.get("portfolio_value"), 0.0)
        return cash, pv

    def balance_cents(self) -> float:
        cash, pv = self.balance_snapshot()
        self.portfolio_value_cents = pv
        return cash

    def _record_order(self, conn, *, book: str, decision_id: int | None, ticker: str, side: str, price: int, count: float, tif: str, post_only: bool, exp_ts: float | None,
                      req: dict, resp: dict | None, error: str | None, strategy: str | None, action: str = "buy") -> int:
        f = order_facts(resp or {}, side=side)
        return int(conn.execute(
            "INSERT INTO kalshi_orders (book, order_id, client_order_id, decision_id, ticker, side, action, price_cents, count, tif, post_only, expiration_ts, status, fill_count, remaining, "
            "avg_fill_cents, fee_cents, subaccount, strategy, request, response, error) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (book, f["order_id"], req.get("client_order_id"), decision_id, ticker, side, action, price, count, tif, post_only,
             datetime.fromtimestamp(exp_ts, timezone.utc) if exp_ts else None, "error" if error else (f["status"] or "submitted"), f["filled"], f["remaining"],
             (f["cost_cents"] / f["filled"]) if f["filled"] and math.isfinite(f["cost_cents"]) else None, f["fee_cents"], self.sub, strategy,
             json.dumps(req, default=str), json.dumps(resp, default=str) if resp is not None else None, error)).fetchone()["id"])

    def _submit(self, conn, *, book: str, decision_id: int | None, ticker: str, side: str, price: int, count: float, tif: str, post_only: bool, exp_ts: float | None,
                strategy: str | None, action: str = "buy") -> tuple[dict | None, int]:
        coid = f"fly-{decision_id}" if decision_id is not None else None
        req = {"ticker": ticker, "side": side, "price_cents": price, "count": count, "tif": tif, "post_only": post_only, "expiration_ts": int(exp_ts) if exp_ts else None,
               "client_order_id": coid, "subaccount": self.sub, "action": action}
        try:
            resp = self.rest.create_order(ticker, side, price, count, tif=tif, post_only=post_only, expiration_ts=int(exp_ts) if exp_ts else None, client_order_id=coid,
                                          subaccount=self.sub, action=action)
            rails.record_success(conn, rails.KALSHI_CIRCUIT)
            return resp, self._record_order(conn, book=book, decision_id=decision_id, ticker=ticker, side=side, price=price, count=count, tif=tif, post_only=post_only, exp_ts=exp_ts,
                                            req=req, resp=resp, error=None, strategy=strategy, action=action)
        except (KalshiApiError, RuntimeError, OSError) as e:
            rails.record_failure(conn, f"kalshi order: {e}"[:300], rails.KALSHI_CIRCUIT)
            log.warning("kalshi order failed (%s %s %s x%s @%sc): %s", action, side, ticker, count, price, e)
            return None, self._record_order(conn, book=book, decision_id=decision_id, ticker=ticker, side=side, price=price, count=count, tif=tif, post_only=post_only, exp_ts=exp_ts,
                                            req=req, resp=None, error=str(e)[:300], strategy=strategy, action=action)

    # ---- the minute ----
    def minute(self, ctx, *, run_id: str, beat_id: int, taker_entries: list, maker_plan: dict) -> dict:
        """``orders`` then ``after`` in one call."""
        out = self.orders(ctx, run_id=run_id, beat_id=beat_id, taker_entries=taker_entries, maker_plan=maker_plan)
        return {**out, **self.after(ctx, run_id=run_id, beat_id=beat_id)}

    def orders(self, ctx, *, run_id: str, beat_id: int, taker_entries: list, maker_plan: dict) -> dict:
        """The minute's orders, the moment the fly has decided: with circuit 2's kill switch on and
        ``KILL_SWITCH_LIQUIDATE``, the liquidation; the taker's IOC buys (the subaccount's cash is read only when there
        are some); the maker's cancels (``maker_plan['cancels']``: the paper orders no longer picked) and posts."""
        conn = ctx.conn
        c = rails.load_circuit(conn, rails.KALSHI_CIRCUIT)
        blocked = "kill switch" if c.kill_switch else "circuit tripped" if c.tripped else "paused" if c.entries_paused else None
        out = {"stage": "trading live", "blocked": blocked, "liquidated": self.liquidate(conn, ctx, run_id, beat_id) if c.kill_switch and config.KILL_SWITCH_LIQUIDATE else 0}
        if taker_entries and config.KALSHI_TAKER_LIVE and not blocked:
            try:
                self.cash_cents = self.balance_cents()
            except Exception as e:
                log.warning("kalshi balance: %s", e)
        out["taker"] = self.taker(conn, ctx, run_id, beat_id, taker_entries, blocked) if config.KALSHI_TAKER_LIVE else {"skipped": "KALSHI_TAKER_LIVE=0"}
        out["maker"] = self.maker(conn, ctx, run_id, beat_id, maker_plan, blocked) if config.KALSHI_MAKER_LIVE else {"skipped": "KALSHI_MAKER_LIVE=0"}
        return out

    def after(self, ctx, *, run_id: str, beat_id: int) -> dict:
        """The minute's bookkeeping, once its orders are out and the paper books are written: the subaccount's cash, the
        exchange's settlements, maker fills, the resting-order reconcile, the wealth marks and the kill switch on their peak
        (its liquidation goes out with the next minute's orders), the gap monitor."""
        conn, m1, now = ctx.conn, ctx.m1, ctx.m1_epoch
        balance_ok = False
        try:
            self.cash_cents, self.portfolio_value_cents = self.balance_snapshot()
            balance_ok = self.cash_cents is not None and math.isfinite(float(self.cash_cents))
        except Exception as e:
            log.warning("kalshi balance: %s", e)
        out: dict = {"cash": (self.cash_cents / 100.0) if (balance_ok and self.cash_cents is not None) else None}
        did_reconcile = False
        if now - self.last_reconcile >= RECONCILE_S:
            self.last_reconcile = now; did_reconcile = True
            out["reconciled"] = self.reconcile(conn, now_s=now)
        out["maker_fills"] = self.maker_fills(conn, ctx, run_id, beat_id)
        out["settled"] = self.settlements(conn, ctx, run_id, beat_id)
        local_pv = sum(P.exit_value_cents(p, ctx.quotes) for b in BOOKS.values() for p in P.open_positions(conn, b))
        pv_diverged = balance_ok and self.portfolio_value_cents is not None and abs(self.portfolio_value_cents - local_pv) > 50.0
        if pv_diverged:
            synced = self._sync_fills_rest(conn, now_s=now)
            if synced:
                out["maker_fills"] += self.maker_fills(conn, ctx, run_id, beat_id)
                out["settled"] += self.settlements(conn, ctx, run_id, beat_id)
                out["fills_backfilled"] = synced
        if did_reconcile or pv_diverged:
            adopted = self._sync_positions_rest(conn, ctx)
            if adopted:
                out["positions_adopted"] = adopted
        if not balance_ok:
            # Never mark wealth or trigger drawdown kill switch when balance_snapshot() failed or cash_cents is None
            log.warning("kalshi balance unavailable; skipping wealth mark and drawdown check this minute")
            out.update(skipped_mark=True, balance_error=True, killed=False, gap={arm: self.gap(conn, arm) for arm in BOOKS})
            return out
        # Verify resting-collateral consistency against reported subaccount cash
        rest_coll = P.resting_cents(conn, BOOKS["maker"])
        if self.cash_cents is not None and rest_coll > 0 and self.cash_cents < 0:
            log.warning("kalshi negative cash_cents=%.1f against resting_collateral=%.1f; skipping wealth mark", self.cash_cents, rest_coll)
            out.update(skipped_mark=True, resting_inconsistent=True, killed=False, gap={arm: self.gap(conn, arm) for arm in BOOKS})
            return out
        wealth = 0.0
        for arm, book in BOOKS.items():
            cash_part = float(self.cash_cents) if arm == "taker" else 0.0
            m = P.mark(conn, book=book, quotes=ctx.quotes, ts=m1, beat_id=beat_id, cash=cash_part)
            arm_wealth = m["wealth"] - P.resting_cents(conn, book) / 100.0
            out[f"wealth_{arm}"] = arm_wealth; wealth += arm_wealth
        rebase = rails.kill_rebase_at(conn, rails.KALSHI_CIRCUIT)
        pk = conn.execute("SELECT max(wealth) AS pk FROM wealth_marks WHERE book = 'live_kalshi' AND (%s::timestamptz IS NULL OR ts > %s)", (rebase, rebase)).fetchone()
        peak = max(float(pk["pk"] or 0.0), wealth)
        cash_usd = float(self.cash_cents) / 100.0
        pos_val_usd = max(0.0, wealth - cash_usd)
        exp_usd = (P.open_cost_cents(conn, BOOKS["taker"]) + P.open_cost_cents(conn, BOOKS["maker"])) / 100.0
        n_open_live = len(P.open_positions(conn, BOOKS["taker"])) + len(P.open_positions(conn, BOOKS["maker"]))
        conn.execute("INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) VALUES (%s,'live_kalshi',%s,%s,%s,0,%s,%s,%s,%s,%s) "
                     "ON CONFLICT (beat_id, book) DO NOTHING", (beat_id, m1, cash_usd, pos_val_usd, wealth, peak,
                                                               (1.0 - wealth / peak) if peak > 0 else 0.0, exp_usd, n_open_live))
        out["wealth"] = wealth
        out["killed"] = rails.check_drawdown(conn, wealth, peak, rails.KALSHI_CIRCUIT, drawdown=config.KALSHI_KILL_SWITCH_DRAWDOWN, unit="USD")
        out["gap"] = {arm: self.gap(conn, arm) for arm in BOOKS}
        return out

    def taker(self, conn, ctx, run_id, beat_id, entries: list, blocked: str | None) -> dict:
        book = BOOKS["taker"]; opens = P.open_positions(conn, book); held = {p["ticker"] for p in opens}
        # Cross-book mutual exclusion: never take a ticker already held or resting in maker book
        for p in P.open_positions(conn, BOOKS["maker"]):
            held.add(p["ticker"])
        for ro in conn.execute("SELECT ticker FROM kalshi_orders WHERE book = %s AND status IN ('resting','submitted','gone')", (BOOKS["maker"],)).fetchall():
            held.add(ro["ticker"])
        cash = self.cash_cents if self.cash_cents is not None else 0.0
        floor = config.KALSHI_CASH_FLOOR_USD * 100.0; n = 0; skipped = []
        for e in entries:
            tk, side = e["ticker"], e["side"]
            if tk in held:
                skipped.append((tk, "held")); continue
            if blocked:
                skipped.append((tk, blocked)); continue
            price = int(e["limit_price_cents"] or round(e["vwap_cents"]))
            eff = price + kalshi_fee_rate_cents(price, tk)
            count = min(float(e["contracts"]), math.floor(max(cash - floor, 0.0) / eff))
            if count < 1:
                skipped.append((tk, "cash")); continue
            resp, row = self._submit(conn, book=book, decision_id=e["decision_id"], ticker=tk, side=side, price=price, count=count, tif="immediate_or_cancel", post_only=False,
                                     exp_ts=None, strategy=e.get("strategy"))
            if resp is None:
                continue
            f = order_facts(resp)
            if f["filled"] > 0:
                cost = f["cost_cents"] if math.isfinite(f["cost_cents"]) and f["cost_cents"] > 0 else f["filled"] * price
                P.open_position(conn, book=book, ticker=tk, side=side, contracts=f["filled"], cost_cents=cost, fee_cents=f["fee_cents"], avg_price=cost / f["filled"],
                                decision_id=e["decision_id"], order_id=f["order_id"], strategy=e.get("strategy"), arm="taker", score=e.get("edge"), line=e.get("line"), ts=ctx.m1)
                conn.execute("UPDATE decisions SET book_targets = array_append(COALESCE(book_targets, '{}'), %s) WHERE id = %s", (book, e["decision_id"]))
                cash -= cost + f["fee_cents"]; held.add(tk); n += 1
            else:
                skipped.append((tk, f"no fill ({f['status']})"))
        if self.cash_cents is not None or n:
            self.cash_cents = cash
        return {"entered": n, "skipped": skipped[:10]}

    def maker(self, conn, ctx, run_id, beat_id, plan: dict, blocked: str | None) -> dict:
        book = BOOKS["maker"]; n_post = n_cancel = 0; cancel_failed = False
        gone = plan.get("cancels")
        if gone is None:
            gone = conn.execute("SELECT o.decision_id, o.ticker FROM kalshi_orders o WHERE o.book = %s AND o.status IN ('canceled','replaced') AND o.updated_at >= %s",
                                (MIRROR["maker"], ctx.m0)).fetchall()
        for g in gone:
            for lo in conn.execute("SELECT id, order_id FROM kalshi_orders WHERE book = %s AND decision_id = %s AND status IN ('resting','submitted') AND order_id IS NOT NULL",
                                   (book, g["decision_id"])).fetchall():
                try:
                    self.rest.cancel_order(lo["order_id"], self.sub); rails.record_success(conn, rails.KALSHI_CIRCUIT)
                    conn.execute("UPDATE kalshi_orders SET status = 'canceled', updated_at = now() WHERE id = %s", (lo["id"],)); n_cancel += 1
                except (KalshiApiError, RuntimeError, OSError) as e:
                    if _is_order_gone_error(e):
                        log.info("cancel %s already gone on exchange (filled/expired); leaving for reconcile", lo["order_id"])
                        conn.execute("UPDATE kalshi_orders SET status = 'gone', updated_at = now() WHERE id = %s", (lo["id"],))
                    else:
                        cancel_failed = True
                        rails.record_failure(conn, f"kalshi cancel: {e}"[:300], rails.KALSHI_CIRCUIT); log.warning("cancel %s failed: %s", lo["order_id"], e)
        skipped = []
        # Cross-book mutual exclusion: never stack a ticker or mutually-exclusive event held by either live book
        metas = getattr(ctx, "metas", None) or {}
        opens = P.open_positions(conn, book)
        peer_opens = P.open_positions(conn, BOOKS["taker"])
        held = {p["ticker"] for p in opens} | {p["ticker"] for p in peer_opens}
        held_me_events = {
            m.event_ticker for p in (opens + peer_opens)
            if (m := metas.get(p["ticker"])) is not None and m.mutually_exclusive and m.event_ticker
        }
        for ro in conn.execute("SELECT ticker FROM kalshi_orders WHERE book = ANY(%s) AND status IN ('resting','submitted','gone')", (list(BOOKS.values()),)).fetchall():
            held.add(ro["ticker"])
            m = metas.get(ro["ticker"])
            if m is not None and m.mutually_exclusive and m.event_ticker:
                held_me_events.add(m.event_ticker)
        # Halt new posts whenever a cancel failed this minute (prevents exceeding subaccount exposure!)
        if cancel_failed:
            blocked = blocked or "cancel failed"
        cash = max(0.0, self.cash_cents - P.resting_cents(conn, book)) if self.cash_cents is not None else None
        floor = config.KALSHI_CASH_FLOOR_USD * 100.0
        for o in plan.get("posted") or []:
            if o["ticker"] in held:
                skipped.append((o["ticker"], "held")); continue
            om = metas.get(o["ticker"])
            ev_tk = om.event_ticker if om is not None and om.mutually_exclusive and om.event_ticker else None
            if ev_tk and ev_tk in held_me_events:
                skipped.append((o["ticker"], "event_cap")); continue
            if blocked:
                skipped.append((o["ticker"], blocked)); continue
            price = int(o["price_cents"])
            count = float(o["count"])
            if cash is not None:
                max_c = math.floor(max(cash - floor, 0.0) / max(price, 1))
                count = min(count, float(max_c))
                if count < 1:
                    skipped.append((o["ticker"], "cash")); continue
            resp, _row = self._submit(conn, book=book, decision_id=o["decision_id"], ticker=o["ticker"], side=o["side"], price=price, count=count,
                                      tif="good_till_canceled", post_only=True, exp_ts=o.get("expiration_ts"), strategy=o.get("strategy"))
            if resp is not None:
                n_post += 1
                if ev_tk:
                    held_me_events.add(ev_tk)
                if cash is not None:
                    cash -= price * count
                conn.execute("UPDATE decisions SET book_targets = array_append(COALESCE(book_targets, '{}'), %s) WHERE id = %s", (book, o["decision_id"]))
        return {"posted": n_post, "canceled": n_cancel, "skipped": skipped[:10]}

    def _sync_fills_rest(self, conn, now_s: float | None = None) -> int:
        """Backfill any WS-missed exchange fills from ``GET /portfolio/fills`` into ``kalshi_fills`` (idempotent on ``trade_id``)."""
        if not hasattr(self.rest, "fills"):
            return 0
        try:
            fills = self.rest.fills(self.sub, min_ts=self.last_fill_sync_ts) or []
        except Exception as e:
            log.debug("kalshi REST fill sync skipped: %s", e)
            return 0
        rows = []
        for f in fills:
            tid = f.get("trade_id") or f.get("fill_id")
            oid = f.get("order_id")
            tk = f.get("ticker") or f.get("market_ticker")
            if not (tid and oid and tk):
                continue
            px_c = _c(f.get("yes_price_dollars")) if f.get("yes_price_dollars") is not None else (_c(f.get("price")) if f.get("price") is not None else _n(f.get("yes_price"), math.nan))
            if not math.isfinite(px_c):
                continue
            cnt = _n(f.get("count_fp") if "count_fp" in f else f.get("count"), 0.0)
            fee_c = _c(f.get("fee_cost")) if f.get("fee_cost") is not None else 0.0
            side, act = normalize_fill_side_action(f)
            ts_v = _n(f.get("ts"), time.time())
            rows.append((str(tid), str(oid), str(tk), side, px_c, cnt, fee_c if math.isfinite(fee_c) else 0.0,
                         bool(f.get("is_taker")), act, datetime.fromtimestamp(ts_v, timezone.utc), json.dumps(f, default=str), str(oid)))
        if not rows:
            if now_s is not None:
                self.last_fill_sync_ts = int(now_s) - 3600
            return 0
        n_ins = 0
        for row in rows:
            res = conn.execute(
                "INSERT INTO kalshi_fills (trade_id, order_id, book, ticker, side, price_cents, count, fee_cents, is_taker, action, ts, raw) "
                "SELECT %s, %s, o.book, %s, %s, %s, %s, %s, %s, %s, %s, %s FROM (SELECT %s::text AS oid) q LEFT JOIN kalshi_orders o ON o.order_id = q.oid "
                "ON CONFLICT (trade_id) DO NOTHING RETURNING trade_id", row).fetchone()
            if res is not None:
                n_ins += 1
        if now_s is not None:
            self.last_fill_sync_ts = int(now_s) - 3600
        return n_ins

    def _sync_positions_rest(self, conn, ctx) -> int:
        """Adopt any open subaccount positions on the exchange that are not yet tracked in ``kalshi_positions``
        (e.g. after host migration or DB restore) so live equity, open tables, settlements, and the kill switch stay exact.
        Skips tickers with pending local orders awaiting their fill event so we never double-open a fresh fill."""
        if not hasattr(self.rest, "positions"):
            return 0
        try:
            pos_rows = self.rest.positions(self.sub) or []
        except Exception as e:
            log.debug("kalshi REST position sync skipped: %s", e)
            return 0
        if not pos_rows:
            return 0
        local_open = {
            (r["ticker"], r["side"])
            for r in conn.execute(
                "SELECT ticker, side FROM kalshi_positions WHERE book = ANY(%s) AND status = 'open'",
                (list(BOOKS.values()),),
            ).fetchall()
        }
        pending_orders = {
            (r["ticker"], r["side"])
            for r in conn.execute(
                "SELECT ticker, side FROM kalshi_orders WHERE book = ANY(%s) AND status IN ('resting','submitted','gone')",
                (list(BOOKS.values()),),
            ).fetchall()
        }
        adopted = 0
        for p in pos_rows:
            pos_val = _n(p.get("position_fp") if "position_fp" in p else p.get("position"), 0.0)
            if abs(pos_val) <= 1e-9:
                continue
            ticker = str(p.get("ticker") or p.get("market_ticker") or "").strip()
            if not ticker:
                continue
            side = "yes" if pos_val > 0 else "no"
            contracts = abs(pos_val)
            if (ticker, side) in local_open or (ticker, side) in pending_orders:
                continue
            fills = conn.execute(
                "SELECT order_id, is_taker, price_cents, count, fee_cents, ts FROM kalshi_fills "
                "WHERE ticker = %s AND side = %s AND action = 'buy' ORDER BY ts DESC",
                (ticker, side),
            ).fetchall()
            if fills:
                book = BOOKS["taker"] if any(bool(f["is_taker"]) for f in fills) else BOOKS["maker"]
                order_id = str(fills[0]["order_id"]) if fills[0]["order_id"] else None
                opened_ts = min(f["ts"] for f in fills if f["ts"] is not None) or ctx.m1
            else:
                book = BOOKS["taker"] if (not config.KALSHI_MAKER_LIVE and config.KALSHI_TAKER_LIVE) else BOOKS["maker"]
                order_id = None
                raw_ts = p.get("last_updated_ts")
                opened_ts = ctx.m1
                if isinstance(raw_ts, str) and raw_ts:
                    try:
                        opened_ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                    except ValueError:
                        opened_ts = ctx.m1
            cost_c = _c(p.get("market_exposure_dollars")) if p.get("market_exposure_dollars") is not None else _n(p.get("market_exposure"), math.nan)
            if (not math.isfinite(cost_c) or cost_c <= 0.0) and fills:
                cost_c = sum(float(f["count"]) * (float(f["price_cents"]) if side == "yes" else 100.0 - float(f["price_cents"])) for f in fills)
            if not math.isfinite(cost_c) or cost_c <= 0.0:
                # Refuse fabricated 50c cost basis fallback — alert operator and pause adoption until verified
                msg = f"refusing to adopt {ticker} ({side} x{contracts:g}) without verifiable exchange or fill cost basis"
                log.error(msg)
                record_event("error", "kalshi_live", msg, {"book": book, "ticker": ticker, "side": side, "contracts": contracts, "order_id": order_id})
                continue
            fee_c = _c(p.get("fees_paid_dollars")) if p.get("fees_paid_dollars") is not None else _n(p.get("fees_paid"), 0.0)
            if not math.isfinite(fee_c):
                fee_c = 0.0
            avg_px = cost_c / contracts
            arm = "taker" if book == BOOKS["taker"] else "maker"
            P.open_position(
                conn, book=book, ticker=ticker, side=side, contracts=contracts, cost_cents=cost_c, fee_cents=fee_c,
                avg_price=avg_px, decision_id=None, order_id=order_id, strategy="adopted", arm=arm,
                score=None, line=None, ts=opened_ts,
            )
            if order_id:
                conn.execute("UPDATE kalshi_fills SET book = %s WHERE order_id = %s AND book IS NULL", (book, order_id))
            local_open.add((ticker, side))
            adopted += 1
            record_event(
                "info", "kalshi_live",
                f"adopted open exchange position {ticker} ({side} x{contracts:g} @ {avg_px:.1f}c)",
                {"book": book, "ticker": ticker, "side": side, "contracts": contracts, "cost_cents": cost_c, "order_id": order_id},
            )
        return adopted

    def maker_fills(self, conn, ctx, run_id, beat_id) -> int:
        """Fills of our live maker orders (the stream writes ``kalshi_fills``; the fill row joins its order's book) open positions."""
        book = BOOKS["maker"]; n = 0
        rows = conn.execute("""SELECT f.trade_id, f.order_id, f.ticker, f.side, f.price_cents, f.count, f.fee_cents, f.ts, o.decision_id, o.strategy, o.id AS oid
                               FROM kalshi_fills f JOIN kalshi_orders o ON o.order_id = f.order_id WHERE o.book = %s AND f.action = 'buy'
                               AND NOT EXISTS (SELECT 1 FROM kalshi_positions p WHERE p.order_id = f.order_id AND p.book = %s)""", (book, book)).fetchall()
        by_order: dict[str, list] = {}
        for r in rows:
            by_order.setdefault(r["order_id"], []).append(r)
        for oid, fs in by_order.items():
            count = sum(float(f["count"]) for f in fs); px = float(fs[0]["price_cents"]) if fs[0]["side"] == "yes" else 100.0 - float(fs[0]["price_cents"])
            if fs[0]["side"] == "yes":
                px = float(fs[0]["price_cents"])
            cost = sum(float(f["count"]) * (float(f["price_cents"]) if f["side"] == "yes" else 100.0 - float(f["price_cents"])) for f in fs)
            fee = sum(float(f["fee_cents"] or 0.0) for f in fs)
            P.open_position(conn, book=book, ticker=fs[0]["ticker"], side=fs[0]["side"], contracts=count, cost_cents=cost, fee_cents=fee, avg_price=cost / count,
                            decision_id=fs[0]["decision_id"], order_id=oid, strategy=fs[0]["strategy"], arm="maker", score=None, line=None, ts=ctx.m1)
            conn.execute("UPDATE kalshi_orders SET fill_count = %s, status = CASE WHEN remaining IS NOT NULL AND remaining - %s <= 0 THEN 'filled' ELSE status END, updated_at = now() WHERE id = %s",
                         (count, count, fs[0]["oid"]))
            n += 1
        return n

    def reconcile(self, conn, now_s: float | None = None) -> dict:
        """Resting live maker orders against the exchange: gone or filled there → closed here, plus REST fill backfill."""
        book = BOOKS["maker"]
        backfilled = self._sync_fills_rest(conn, now_s=now_s)
        ours = conn.execute("SELECT id, order_id, side FROM kalshi_orders WHERE book = %s AND status IN ('resting','submitted','gone') AND order_id IS NOT NULL", (book,)).fetchall()
        if not ours:
            return {"resting": 0}
        try:
            live = {o.get("order_id"): o for o in self.rest.orders(status="resting", subaccount=self.sub)}
        except Exception as e:
            log.warning("kalshi orders: %s", e); return {"error": str(e)[:200]}
        closed = 0
        for r in ours:
            o = live.get(r["order_id"])
            if o is None:
                try:
                    o = self.rest.order(r["order_id"])
                except Exception as e:
                    log.warning("kalshi GET /portfolio/orders/%s failed: %s", r["order_id"], e)
                    continue
                f = order_facts(o.get("order") or o, side=r["side"])
                conn.execute(
                    "UPDATE kalshi_orders SET status = %s, fill_count = %s, remaining = %s, avg_fill_cents = %s, fee_cents = %s, updated_at = now() WHERE id = %s",
                    (f["status"] or "gone", f["filled"], f["remaining"],
                     (f["cost_cents"] / f["filled"]) if f["filled"] and math.isfinite(f["cost_cents"]) else None,
                     f["fee_cents"], r["id"]),
                )
                closed += 1
        return {"resting": len(ours) - closed, "closed": closed, "fills_backfilled": backfilled}

    def settlements(self, conn, ctx, run_id, beat_id) -> int:
        """Exchange settlement rows (payout and fee per market) close live positions; a market the stream marked resolved
        without a row yet settles at face value."""
        payouts: dict[str, tuple] = {}; results: dict[str, str] = {}
        try:
            for s in self.rest.settlements(self.sub, min_ts=self.last_settle_ts):
                tk = s.get("ticker"); res = s.get("market_result")
                if tk and res in ("yes", "no"):
                    rev = _c(s.get("revenue_dollars")) if s.get("revenue_dollars") is not None else _n(s.get("revenue"), math.nan)
                    fee = _c(s.get("fee_dollars")) if s.get("fee_dollars") is not None else _n(s.get("fee_cost") or s.get("fee"), 0.0)
                    if math.isfinite(rev):
                        payouts[tk] = (rev, fee)
                    results[tk] = res
            self.last_settle_ts = int(ctx.m1_epoch) - 3600
        except Exception as e:
            log.warning("kalshi settlements: %s", e)
        # Pro-rate subaccount (revenue, fee) across open books by contract share so no ticker is double-counted
        opens_by_book = {book: P.open_positions(conn, book) for book in BOOKS.values()}
        total_by_ticker: dict[str, float] = {}
        for opens in opens_by_book.values():
            for p in opens:
                total_by_ticker[p["ticker"]] = total_by_ticker.get(p["ticker"], 0.0) + float(p["contracts"])
        n = 0
        for book, opens in opens_by_book.items():
            res = {**ctx.settled([p["ticker"] for p in opens]), **results}
            book_qty: dict[str, float] = {}
            for p in opens:
                book_qty[p["ticker"]] = book_qty.get(p["ticker"], 0.0) + float(p["contracts"])
            book_payouts = {}
            for tk, (rev, fee) in payouts.items():
                tot_q = total_by_ticker.get(tk, 0.0)
                bq = book_qty.get(tk, 0.0)
                if tot_q > 0 and bq > 0:
                    share = bq / tot_q
                    book_payouts[tk] = (rev * share, fee * share)
            n += len(P.settle(conn, book=book, results=res, ts=ctx.m1, run_id=run_id, beat_id=beat_id, payouts=book_payouts))
        return n

    def liquidate(self, conn, ctx, run_id, beat_id) -> int:
        n = 0
        for lo in conn.execute("SELECT id, order_id FROM kalshi_orders WHERE book = %s AND status IN ('resting','submitted') AND order_id IS NOT NULL", (BOOKS["maker"],)).fetchall():
            try:
                self.rest.cancel_order(lo["order_id"], self.sub); conn.execute("UPDATE kalshi_orders SET status = 'canceled', error = 'kill switch', updated_at = now() WHERE id = %s", (lo["id"],))
            except Exception as e:
                log.warning("kill switch cancel %s: %s", lo["order_id"], e)
        for book in BOOKS.values():
            for p in P.open_positions(conn, book):
                bid, _ = P.side_quote(ctx.quotes, p["ticker"], p["side"])
                if not math.isfinite(bid) or not (1 <= bid <= 99):
                    continue
                did = P.decision(conn, beat_id=beat_id, run_id=run_id, ts=ctx.m1, ticker=p["ticker"], side=p["side"], kind="kalshi_exit", edge=None, usd=float(p["cost_cents"]) / 100.0,
                                 reason="kill switch: liquidating", detail={"position": int(p["id"])}, book=book)
                resp, _ = self._submit(conn, book=book, decision_id=did, ticker=p["ticker"], side=p["side"], price=int(bid), count=float(p["contracts"]), tif="immediate_or_cancel",
                                       post_only=False, exp_ts=None, strategy=p.get("strategy"), action="sell")
                if resp is not None:
                    f = order_facts(resp)
                    if f["filled"] > 0:
                        qty_total = float(p["contracts"])
                        frac = min(1.0, max(0.0, f["filled"] / max(qty_total, 1e-12)))
                        proceeds = f["cost_cents"] if math.isfinite(f["cost_cents"]) and f["cost_cents"] > 0 else f["filled"] * bid
                        realized = proceeds - float(p["cost_cents"]) * frac - float(p["fee_cents"]) * frac - f["fee_cents"]
                        if f["filled"] >= qty_total - 1e-9:
                            conn.execute("UPDATE kalshi_positions SET status = 'closed', closed_at = %s, payout_cents = %s, realized_cents = %s, exit_decision_id = %s WHERE id = %s",
                                         (ctx.m1, proceeds, realized, did, int(p["id"])))
                        else:
                            conn.execute(
                                "UPDATE kalshi_positions SET contracts = contracts - %s, cost_cents = cost_cents * (1 - %s), fee_cents = fee_cents * (1 - %s), "
                                "realized_cents = COALESCE(realized_cents, 0) + %s WHERE id = %s",
                                (f["filled"], frac, frac, realized, int(p["id"])),
                            )
                        n += 1
        if n:
            record_event("error", "kalshi_live", f"kill switch: liquidated {n} live position(s)", {"positions": n})
        return n

    def gap(self, conn, arm: str) -> dict:
        rows = conn.execute("""SELECT l.realized_cents / NULLIF(l.cost_cents + l.fee_cents, 0) AS rl, p.realized_cents / NULLIF(p.cost_cents + p.fee_cents, 0) AS rp
                               FROM kalshi_positions l JOIN kalshi_positions p ON p.entry_decision_id = l.entry_decision_id AND p.book = %s AND p.status <> 'open'
                               WHERE l.book = %s AND l.status <> 'open' AND l.entry_decision_id IS NOT NULL ORDER BY l.closed_at DESC LIMIT %s""", (MIRROR[arm], BOOKS[arm], GAP_TRADES)).fetchall()
        rl = np.array([r["rl"] for r in rows if r["rl"] is not None and r["rp"] is not None], dtype=np.float64)
        rp = np.array([r["rp"] for r in rows if r["rl"] is not None and r["rp"] is not None], dtype=np.float64)
        out = {"trades": int(len(rl)), "live_mean": float(rl.mean()) if len(rl) else None, "mirror_mean": float(rp.mean()) if len(rp) else None}
        if len(rl) >= GAP_TRADES and rl.mean() - rp.mean() < -GAP_MAX:
            c = rails.load_circuit(conn, rails.KALSHI_CIRCUIT)
            if not c.entries_paused:
                conn.execute("UPDATE circuit_state SET entries_paused = true, updated_at = now() WHERE id = %s", (rails.KALSHI_CIRCUIT,))
                conn.execute("INSERT INTO circuit_events (kind, detail) VALUES ('gap_pause', %s)", (json.dumps({**out, "arm": arm, "circuit": rails.KALSHI_CIRCUIT}),))
                record_event("error", "kalshi_live", f"{arm}: entries paused: live trails its paper mirror by {(rp.mean() - rl.mean()) * 100:.1f} points per trade over {len(rl)} trades", out)
            out["paused"] = True
        return out
