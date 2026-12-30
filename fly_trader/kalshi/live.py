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

from contextlib import contextmanager
import hashlib
import json
import logging
import math
import time
from datetime import datetime, timezone

import numpy as np

from .. import config
from ..agent import rails
from ..db.apilog import record_event
from ..db.connection import transaction
from . import paper as P
from .client import KalshiApiError
from .fees import kalshi_fee_rate_cents, kalshi_trading_fee_cents
from .stream import normalize_fill_side_action

log = logging.getLogger(__name__)
BOOKS = P.LIVE_BOOKS
MIRROR = P.BOOKS
GAP_TRADES, GAP_MAX = 50, 0.02
RECONCILE_S, SETTLE_LOOKBACK_S = 300.0, 3 * 86400.0
FILL_SYNC_LOOKBACK_S = 86400.0
TIMEOUT_GRACE_S = 60.0
_INFLIGHT_STATUSES = ("resting", "submitted", "submitting", "timeout", "gone")


@contextmanager
def _tx(conn):
    """Use an independent committed transaction when ``conn`` is None (canonical live-dispatch WAL path),
    or reuse the caller's ``conn`` when explicitly supplied."""
    if conn is None:
        with transaction() as c:
            yield c
    else:
        yield conn


def _deterministic_cloid(
    book: str,
    decision_id: int | None,
    ticker: str,
    side: str,
    action: str,
    price: int,
    count: float,
    exp_ts: float | None,
) -> str:
    """Deterministic ``client_order_id`` persisted in ``kalshi_orders`` BEFORE HTTP broadcast."""
    if decision_id is not None:
        return f"fly-{int(decision_id)}"
    raw = f"{book}|{ticker}|{side}|{action}|{int(price)}|{float(count):.4f}|{int(exp_ts) if exp_ts else 0}"
    return f"fly-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _is_ambiguous_submit_error(err: Exception) -> bool:
    """True when an order submission error leaves exchange acceptance uncertain (timeout / transport / 5xx)."""
    if isinstance(err, (TimeoutError, OSError)):
        return True
    if isinstance(err, KalshiApiError):
        return err.status is None or err.status == 408 or err.status >= 500
    msg = str(err).lower()
    return "timeout" in msg or "timed out" in msg or "connection" in msg


def _parse_iso_ts(val) -> datetime | None:
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0:
        return datetime.fromtimestamp(float(val), timezone.utc)
    if isinstance(val, str) and val.strip():
        try:
            dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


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


def _logical_order_side(o: dict, fallback: str = "yes") -> str:
    """Map Kalshi V1/V2 order side fields to logical outcome side ('yes'|'no').
    V2 unified YES-book: 'bid' + buy -> 'yes', 'ask' + buy -> 'no';
    'ask' + sell -> 'yes', 'bid' + sell -> 'no'."""
    out_side = o.get("outcome_side")
    if out_side in ("yes", "no"):
        return str(out_side)
    raw = str(o.get("side") or "").lower()
    if raw in ("yes", "no"):
        return raw
    act = str(o.get("action") or "buy").lower()
    if raw == "bid":
        return "yes" if act != "sell" else "no"
    if raw == "ask":
        return "no" if act != "sell" else "yes"
    return fallback


def _delta_fill_totals(fs: list, prev_fill: float) -> tuple[float, float, float]:
    """Return ``(delta_count, delta_cost_cents, delta_fee_cents)`` for fills past ``prev_fill`` contracts."""
    seen = 0.0
    d_cnt = d_cost = d_fee = 0.0
    for f in fs:
        cnt = float(f["count"] or 0.0)
        if cnt <= 0.0:
            continue
        px = float(f["price_cents"]) if f["side"] == "yes" else 100.0 - float(f["price_cents"])
        fee = float(f["fee_cents"] or 0.0)
        if seen + cnt <= prev_fill + 1e-9:
            seen += cnt
            continue
        if seen < prev_fill:
            take = (seen + cnt) - prev_fill
            frac = take / cnt
            d_cnt += take
            d_cost += take * px
            d_fee += fee * frac
        else:
            d_cnt += cnt
            d_cost += cnt * px
            d_fee += fee
        seen += cnt
    return d_cnt, d_cost, d_fee


def order_facts(o: dict, side: str | None = None) -> dict:
    """What an exchange order object says about its fills: count, cost and fee in cents (handles both GET ``/portfolio/orders``
    ``*_dollars``/``*_fp`` objects and V2 ``POST /portfolio/events/orders`` responses without ``status``).
    Sums BOTH taker and maker costs/fees so maker-only or hybrid orders never lose maker fill cost/fees when taker fields are 0."""
    filled = _n(o.get("fill_count_fp") if "fill_count_fp" in o else o.get("fill_count"))
    remaining = _n(o.get("remaining_count_fp") if "remaining_count_fp" in o else o.get("remaining_count"))
    eff_side = side or _logical_order_side(o, fallback="yes")
    t_cost = _c(o.get("taker_fill_cost_dollars")) if o.get("taker_fill_cost_dollars") is not None else _n(o.get("taker_fill_cost"), math.nan)
    m_cost = _c(o.get("maker_fill_cost_dollars")) if o.get("maker_fill_cost_dollars") is not None else _n(o.get("maker_fill_cost"), math.nan)
    cost_parts = [v for v in (t_cost, m_cost) if math.isfinite(v)]
    cost = float(sum(cost_parts)) if cost_parts else math.nan
    if (not math.isfinite(cost) or (cost == 0.0 and filled > 0)) and filled > 0 and o.get("average_fill_price") is not None:
        yes_px = _c(o.get("average_fill_price"))
        if math.isfinite(yes_px):
            cost = filled * ((100.0 - yes_px) if eff_side == "no" else yes_px)
    t_fee = _c(o.get("taker_fees_dollars")) if o.get("taker_fees_dollars") is not None else _n(o.get("taker_fees"), math.nan)
    m_fee = _c(o.get("maker_fees_dollars")) if o.get("maker_fees_dollars") is not None else _n(o.get("maker_fees"), math.nan)
    fee_parts = [v for v in (t_fee, m_fee) if math.isfinite(v)]
    fee = float(sum(fee_parts)) if fee_parts else math.nan
    if not math.isfinite(fee) and filled > 0 and o.get("average_fee_paid") is not None:
        fee = _c(o.get("average_fee_paid")) * filled
    if not math.isfinite(fee):
        fee = 0.0
    price = (
        _c(o.get("yes_price_dollars"))
        if o.get("yes_price_dollars") is not None
        else (_c(o.get("price")) if o.get("price") is not None else _n(o.get("yes_price"), math.nan))
    )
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
        self._startup_reconciled: bool = False
        self._last_submit_status: str | None = None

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

    def _insert_pending_order(
        self,
        conn,
        *,
        book: str,
        client_order_id: str,
        decision_id: int | None,
        ticker: str,
        side: str,
        price: int,
        count: float,
        tif: str,
        post_only: bool,
        exp_ts: float | None,
        req: dict,
        strategy: str | None,
        action: str = "buy",
    ) -> tuple[int, bool]:
        """Persist deterministic ``client_order_id`` BEFORE HTTP broadcast; returns ``(row_id, is_new)``."""
        row = conn.execute(
            "INSERT INTO kalshi_orders (book, order_id, client_order_id, decision_id, ticker, side, action, price_cents, count, tif, post_only, expiration_ts, status, fill_count, remaining, "
            "avg_fill_cents, fee_cents, subaccount, strategy, request, response, error) "
            "VALUES (%s,NULL,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'submitting',0,%s,NULL,0,%s,%s,%s,NULL,NULL) "
            "ON CONFLICT (book, client_order_id) WHERE client_order_id IS NOT NULL DO NOTHING RETURNING id",
            (book, client_order_id, decision_id, ticker, side, action, price, count, tif, post_only,
             datetime.fromtimestamp(exp_ts, timezone.utc) if exp_ts else None, count, self.sub, strategy,
             json.dumps(req, default=str)),
        ).fetchone()
        if row is not None:
            return int(row["id"]), True
        existing = conn.execute(
            "SELECT id FROM kalshi_orders WHERE book = %s AND client_order_id = %s",
            (book, client_order_id),
        ).fetchone()
        return int(existing["id"]), False

    def _update_order_row(
        self,
        conn,
        row_id: int,
        *,
        side: str,
        resp: dict | None,
        status_override: str | None = None,
        error: str | None = None,
    ) -> None:
        f = order_facts(resp or {}, side=side)
        status = status_override or ("error" if error else (f["status"] or "submitted"))
        avg_fill = (f["cost_cents"] / f["filled"]) if f["filled"] and math.isfinite(f["cost_cents"]) else None
        conn.execute(
            "UPDATE kalshi_orders SET order_id = COALESCE(%s, order_id), status = %s, fill_count = %s, remaining = %s, "
            "avg_fill_cents = COALESCE(%s, avg_fill_cents), fee_cents = %s, response = COALESCE(%s::jsonb, response), error = %s, updated_at = now() "
            "WHERE id = %s",
            (f["order_id"], status, f["filled"], f["remaining"], avg_fill, f["fee_cents"],
             json.dumps(resp, default=str) if resp is not None else None, error, int(row_id)),
        )

    def _submit(self, conn, *, book: str, decision_id: int | None, ticker: str, side: str, price: int, count: float, tif: str, post_only: bool, exp_ts: float | None,
                strategy: str | None, action: str = "buy") -> tuple[dict | None, int]:
        coid = _deterministic_cloid(book, decision_id, ticker, side, action, price, count, exp_ts)
        req = {"ticker": ticker, "side": side, "price_cents": price, "count": count, "tif": tif, "post_only": post_only, "expiration_ts": int(exp_ts) if exp_ts else None,
               "client_order_id": coid, "subaccount": self.sub, "action": action}
        # Persist deterministic client_order_id ('submitting') BEFORE HTTP broadcast in its own committed WAL tx
        # whenever conn is None (the canonical live-dispatch path outside any multi-order savepoint).
        with _tx(conn) as wal_conn:
            row_id, is_new = self._insert_pending_order(
                wal_conn, book=book, client_order_id=coid, decision_id=decision_id, ticker=ticker, side=side, price=price, count=count,
                tif=tif, post_only=post_only, exp_ts=exp_ts, req=req, strategy=strategy, action=action,
            )
            existing = None
            if not is_new:
                existing = wal_conn.execute("SELECT status, response FROM kalshi_orders WHERE id = %s", (row_id,)).fetchone()
        if not is_new:
            log.warning("kalshi order duplicate client_order_id %s in %s (status=%s); refusing duplicate broadcast", coid, book, existing["status"] if existing else "?")
            if existing and existing["status"] in ("submitting", "timeout"):
                with _tx(conn) as wal_conn:
                    self.reconcile_by_client_order_id(wal_conn, open_filled_taker=False)
                    existing = wal_conn.execute("SELECT status, response FROM kalshi_orders WHERE id = %s", (row_id,)).fetchone()
            self._last_submit_status = str(existing["status"]) if (existing and existing.get("status")) else "duplicate"
            resp_raw = existing["response"] if existing else None
            if isinstance(resp_raw, str):
                try:
                    resp_raw = json.loads(resp_raw)
                except ValueError:
                    resp_raw = None
            return (resp_raw if isinstance(resp_raw, dict) else None), row_id
        try:
            resp = self.rest.create_order(ticker, side, price, count, tif=tif, post_only=post_only, expiration_ts=int(exp_ts) if exp_ts else None, client_order_id=coid,
                                          subaccount=self.sub, action=action)
        except (KalshiApiError, TimeoutError, RuntimeError, OSError) as e:
            ambiguous = _is_ambiguous_submit_error(e)
            status_ov = "timeout" if ambiguous else "error"
            self._last_submit_status = status_ov
            log.warning("kalshi order %s (%s %s %s x%s @%sc, cloid=%s): %s",
                        "timed out" if ambiguous else "failed", action, side, ticker, count, price, coid, e)
            with _tx(conn) as wal_conn:
                rails.record_failure(wal_conn, f"kalshi order: {e}"[:300], rails.KALSHI_CIRCUIT)
                self._update_order_row(
                    wal_conn, row_id, side=side, resp=None,
                    status_override=status_ov,
                    error=str(e)[:300],
                )
            if ambiguous:
                with _tx(conn) as wal_conn:
                    rec = self.reconcile_by_client_order_id(wal_conn, open_filled_taker=False)
                adopted_resp = (rec.get("adopted_responses") or {}).get(coid)
                if adopted_resp is not None:
                    self._last_submit_status = "adopted"
                    return adopted_resp, row_id
            return None, row_id
        with _tx(conn) as wal_conn:
            rails.record_success(wal_conn, rails.KALSHI_CIRCUIT)
            self._update_order_row(wal_conn, row_id, side=side, resp=resp, error=None)
        self._last_submit_status = "ok"
        return resp, row_id

    @staticmethod
    def _book_taker_fill(
        conn,
        *,
        book: str,
        ticker: str,
        side: str,
        order_id: str | None,
        decision_id: int | None,
        strategy: str | None,
        fallback_price: float,
        facts: dict,
        score: float | None = None,
        line: float | None = None,
        ts: datetime | None = None,
    ) -> tuple[bool, float]:
        """Idempotently book a filled live taker buy into ``kalshi_positions`` and tag ``decisions.book_targets``.
        Returns ``(opened, total_spent_cents)``."""
        filled = float(facts.get("filled") or 0.0)
        if filled <= 0.0:
            return False, 0.0
        if order_id:
            if conn.execute("SELECT 1 FROM kalshi_positions WHERE book = %s AND order_id = %s LIMIT 1", (book, order_id)).fetchone() is not None:
                return False, 0.0
        if decision_id is not None:
            if conn.execute("SELECT 1 FROM kalshi_positions WHERE book = %s AND entry_decision_id = %s LIMIT 1", (book, int(decision_id))).fetchone() is not None:
                return False, 0.0
        cost = facts["cost_cents"] if math.isfinite(facts["cost_cents"]) and facts["cost_cents"] > 0 else filled * float(fallback_price)
        fee = float(facts.get("fee_cents") or 0.0)
        P.open_position(
            conn, book=book, ticker=ticker, side=side, contracts=filled, cost_cents=cost, fee_cents=fee,
            avg_price=cost / filled, decision_id=decision_id, order_id=order_id, strategy=strategy,
            arm="taker", score=score, line=line, ts=ts or datetime.now(timezone.utc),
        )
        if decision_id is not None:
            conn.execute(
                "UPDATE decisions SET book_targets = array_append(COALESCE(book_targets, '{}'), %s) "
                "WHERE id = %s AND NOT (%s = ANY(COALESCE(book_targets, '{}')))",
                (book, int(decision_id), book),
            )
        return True, cost + fee

    # ---- the minute ----
    def minute(self, ctx, *, run_id: str, beat_id: int, taker_entries: list, maker_plan: dict) -> dict:
        """``orders`` then ``after`` in one call."""
        out = self.orders(ctx, run_id=run_id, beat_id=beat_id, taker_entries=taker_entries, maker_plan=maker_plan)
        return {**out, **self.after(ctx, run_id=run_id, beat_id=beat_id)}

    def orders(self, ctx, *, run_id: str, beat_id: int, taker_entries: list, maker_plan: dict) -> dict:
        """The minute's orders, the moment the fly has decided: with circuit 2's kill switch on and
        ``KILL_SWITCH_LIQUIDATE``, the liquidation; the taker's IOC buys (the subaccount's cash is read whenever there
        are taker entries or new maker posts); the maker's cancels (``maker_plan['cancels']``: the paper orders no longer
        picked) and posts."""
        conn = getattr(ctx, "conn", None)
        if not self._startup_reconciled:
            self._startup_reconciled = True
            with _tx(conn) as c:
                has_inflight = c.execute(
                    "SELECT 1 FROM kalshi_orders WHERE book = ANY(%s) AND status IN ('submitting','timeout') AND client_order_id IS NOT NULL LIMIT 1",
                    (list(BOOKS.values()),),
                ).fetchone()
                if has_inflight is not None:
                    self.reconcile_by_client_order_id(c)
        with _tx(conn) as c:
            c_state = rails.load_circuit(c, rails.KALSHI_CIRCUIT)
        blocked = "kill switch" if c_state.kill_switch else "circuit tripped" if c_state.tripped else "paused" if c_state.entries_paused else None
        out = {"stage": "trading live", "blocked": blocked, "liquidated": self.liquidate(conn, ctx, run_id, beat_id) if c_state.kill_switch and config.KILL_SWITCH_LIQUIDATE else 0}
        has_taker = bool(taker_entries and config.KALSHI_TAKER_LIVE)
        has_maker_posts = bool((maker_plan or {}).get("posted") and config.KALSHI_MAKER_LIVE)
        if not blocked and (has_taker or has_maker_posts):
            try:
                self.cash_cents = self.balance_cents()
            except Exception as e:
                log.warning("kalshi balance: %s", e)
        out["taker"] = self.taker(conn, ctx, run_id, beat_id, taker_entries, blocked) if config.KALSHI_TAKER_LIVE else {"skipped": "KALSHI_TAKER_LIVE=0"}
        out["maker"] = self.maker(conn, ctx, run_id, beat_id, maker_plan, blocked) if config.KALSHI_MAKER_LIVE else {"skipped": "KALSHI_MAKER_LIVE=0"}
        return out

    def after(self, ctx, *, run_id: str, beat_id: int) -> dict:
        """The minute's bookkeeping, once its orders are out and the paper books are written: the subaccount's cash, the
        exchange's settlements, maker fills (before resting-order reconcile), the resting-order reconcile, the wealth marks
        and the kill switch on their peak (its liquidation goes out with the next minute's orders), the gap monitor."""
        conn, m1, now = ctx.conn, ctx.m1, ctx.m1_epoch
        balance_ok = False
        try:
            self.cash_cents, self.portfolio_value_cents = self.balance_snapshot()
            balance_ok = self.cash_cents is not None and math.isfinite(float(self.cash_cents))
        except Exception as e:
            log.warning("kalshi balance: %s", e)
        out: dict = {"cash": (self.cash_cents / 100.0) if (balance_ok and self.cash_cents is not None) else None}
        out["maker_fills"] = self.maker_fills(conn, ctx, run_id, beat_id)
        did_reconcile = False
        if now - self.last_reconcile >= RECONCILE_S:
            self.last_reconcile = now; did_reconcile = True
            rec = self.reconcile(conn, now_s=now)
            out["reconciled"] = rec
            if isinstance(rec, dict) and rec.get("fills_backfilled"):
                out["maker_fills"] += self.maker_fills(conn, ctx, run_id, beat_id)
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
        book = BOOKS["taker"]
        with _tx(conn) as c:
            opens = P.open_positions(c, book); held = {p["ticker"] for p in opens}
            # Cross-book mutual exclusion: never take a ticker already held or resting in maker book
            for p in P.open_positions(c, BOOKS["maker"]):
                held.add(p["ticker"])
            for ro in c.execute("SELECT ticker FROM kalshi_orders WHERE book = %s AND status = ANY(%s)", (BOOKS["maker"], list(_INFLIGHT_STATUSES))).fetchall():
                held.add(ro["ticker"])
            rest_coll = P.resting_cents(c, BOOKS["maker"])
        cash = max(0.0, float(self.cash_cents) - rest_coll) if self.cash_cents is not None else 0.0
        floor = config.KALSHI_CASH_FLOOR_USD * 100.0; n = 0; skipped = []
        for e in entries:
            tk, side = e["ticker"], e["side"]
            if tk in held:
                skipped.append((tk, "held")); continue
            if blocked:
                skipped.append((tk, blocked)); continue
            price = int(e["limit_price_cents"] or round(e["vwap_cents"]))
            room = max(cash - floor, 0.0)
            eff = price + kalshi_fee_rate_cents(price, tk)
            count = min(float(e["contracts"]), float(math.floor(room / eff))) if eff > 0 else 0.0
            while count >= 1.0 and (count * price + kalshi_trading_fee_cents(price, count, tk)) > room + 1e-9:
                count -= 1.0
            if count < 1.0:
                skipped.append((tk, "cash")); continue
            order_cost = count * price + kalshi_trading_fee_cents(price, count, tk)
            resp, row = self._submit(conn, book=book, decision_id=e["decision_id"], ticker=tk, side=side, price=price, count=count, tif="immediate_or_cancel", post_only=False,
                                     exp_ts=None, strategy=e.get("strategy"))
            if resp is None:
                # Ambiguous timeout / in-flight: still reserve local cash and mutual exclusion for the rest of this minute.
                if self._last_submit_status != "error":
                    cash = max(0.0, cash - order_cost)
                    if self.cash_cents is not None:
                        self.cash_cents = max(0.0, float(self.cash_cents) - order_cost)
                    held.add(tk)
                continue
            f = order_facts(resp, side=side)
            if f["filled"] > 0:
                with _tx(conn) as fill_conn:
                    _opened, spent = self._book_taker_fill(
                        fill_conn, book=book, ticker=tk, side=side, order_id=f["order_id"],
                        decision_id=e["decision_id"], strategy=e.get("strategy"), fallback_price=price,
                        facts=f, score=e.get("edge"), line=e.get("line"), ts=ctx.m1,
                    )
                if spent <= 0.0:
                    cost = f["cost_cents"] if math.isfinite(f["cost_cents"]) and f["cost_cents"] > 0 else f["filled"] * price
                    spent = cost + f["fee_cents"]
                cash = max(0.0, cash - spent)
                if self.cash_cents is not None:
                    self.cash_cents = max(0.0, float(self.cash_cents) - spent)
                held.add(tk); n += 1
            else:
                skipped.append((tk, f"no fill ({f['status']})"))
        return {"entered": n, "skipped": skipped[:10]}

    def maker(self, conn, ctx, run_id, beat_id, plan: dict, blocked: str | None) -> dict:
        book = BOOKS["maker"]; n_post = n_cancel = 0; cancel_failed = False
        gone = plan.get("cancels")
        if gone is None:
            with _tx(conn) as c:
                gone = c.execute("SELECT o.decision_id, o.ticker FROM kalshi_orders o WHERE o.book = %s AND o.status IN ('canceled','replaced') AND o.updated_at >= %s",
                                 (MIRROR["maker"], ctx.m0)).fetchall()
        for g in gone:
            with _tx(conn) as c:
                live_orders = c.execute("SELECT id, order_id FROM kalshi_orders WHERE book = %s AND decision_id = %s AND status IN ('resting','submitted') AND order_id IS NOT NULL",
                                        (book, g["decision_id"])).fetchall()
            for lo in live_orders:
                try:
                    self.rest.cancel_order(lo["order_id"], self.sub)
                    with _tx(conn) as c:
                        rails.record_success(c, rails.KALSHI_CIRCUIT)
                        c.execute("UPDATE kalshi_orders SET status = 'canceled', updated_at = now() WHERE id = %s", (lo["id"],))
                    n_cancel += 1
                except (KalshiApiError, RuntimeError, OSError) as e:
                    if _is_order_gone_error(e):
                        log.info("cancel %s already gone on exchange (filled/expired); leaving for reconcile", lo["order_id"])
                        with _tx(conn) as c:
                            c.execute("UPDATE kalshi_orders SET status = 'gone', updated_at = now() WHERE id = %s", (lo["id"],))
                    else:
                        cancel_failed = True
                        with _tx(conn) as c:
                            rails.record_failure(c, f"kalshi cancel: {e}"[:300], rails.KALSHI_CIRCUIT)
                        log.warning("cancel %s failed: %s", lo["order_id"], e)
        skipped = []
        # Cross-book mutual exclusion: never stack a ticker or mutually-exclusive event held by either live book
        metas = getattr(ctx, "metas", None) or {}
        with _tx(conn) as c:
            opens = P.open_positions(c, book)
            peer_opens = P.open_positions(c, BOOKS["taker"])
            inflight_rows = c.execute("SELECT ticker FROM kalshi_orders WHERE book = ANY(%s) AND status = ANY(%s)", (list(BOOKS.values()), list(_INFLIGHT_STATUSES))).fetchall()
            rest_coll = P.resting_cents(c, book)
        held = {p["ticker"] for p in opens} | {p["ticker"] for p in peer_opens}
        held_me_events = {
            m.event_ticker for p in (opens + peer_opens)
            if (m := metas.get(p["ticker"])) is not None and m.mutually_exclusive and m.event_ticker
        }
        for ro in inflight_rows:
            held.add(ro["ticker"])
            m = metas.get(ro["ticker"])
            if m is not None and m.mutually_exclusive and m.event_ticker:
                held_me_events.add(m.event_ticker)
        # Halt new posts whenever a cancel failed this minute (prevents exceeding subaccount exposure!)
        if cancel_failed:
            blocked = blocked or "cancel failed"
        if self.cash_cents is None:
            blocked = blocked or "cash unknown"
        cash = max(0.0, float(self.cash_cents) - rest_coll) if self.cash_cents is not None else 0.0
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
            charged = bool(o.get("maker_fee")) if "maker_fee" in o else (bool(om.maker_fee) if om is not None else False)
            room = max(cash - floor, 0.0)
            fee1 = P.maker_fee_cents(price, o["ticker"], charged)
            max_c = math.floor(room / max(price + fee1, 1e-9))
            count = min(count, float(max_c))
            while count >= 1.0 and (count * price + P.order_maker_fee_cents(price, count, o["ticker"], charged)) > room + 1e-9:
                count -= 1.0
            if count < 1.0:
                skipped.append((o["ticker"], "cash")); continue
            order_cost = count * price + P.order_maker_fee_cents(price, count, o["ticker"], charged)
            resp, _row = self._submit(conn, book=book, decision_id=o["decision_id"], ticker=o["ticker"], side=o["side"], price=price, count=count,
                                      tif="good_till_canceled", post_only=True, exp_ts=o.get("expiration_ts"), strategy=o.get("strategy"))
            if resp is not None:
                n_post += 1
                held.add(o["ticker"])
                if ev_tk:
                    held_me_events.add(ev_tk)
                cash = max(0.0, cash - order_cost)
                with _tx(conn) as c:
                    c.execute(
                        "UPDATE decisions SET book_targets = array_append(COALESCE(book_targets, '{}'), %s) "
                        "WHERE id = %s AND NOT (%s = ANY(COALESCE(book_targets, '{}')))",
                        (book, o["decision_id"], book),
                    )
            elif self._last_submit_status != "error":
                # Ambiguous timeout / in-flight: still reserve collateral and mutual exclusion for the rest of this minute.
                held.add(o["ticker"])
                if ev_tk:
                    held_me_events.add(ev_tk)
                cash = max(0.0, cash - order_cost)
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
            fee_c = (
                _c(f.get("fee_cost_dollars"))
                if f.get("fee_cost_dollars") is not None
                else (_c(f.get("fee_cost")) if f.get("fee_cost") is not None else 0.0)
            )
            side, act = normalize_fill_side_action(f)
            ts_dt = _parse_iso_ts(f.get("ts")) or datetime.fromtimestamp(time.time(), timezone.utc)
            rows.append((str(tid), str(oid), str(tk), side, px_c, cnt, fee_c if math.isfinite(fee_c) else 0.0,
                         bool(f.get("is_taker")), act, ts_dt, json.dumps(f, default=str), str(oid)))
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
        Skips tickers with pending local orders awaiting their fill event, already-settled markets, and stale exchange
        snapshots for positions already closed/settled locally (preventing position resurrection)."""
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
        closed_rows = conn.execute(
            "SELECT ticker, side, order_id, status, opened_at, closed_at FROM kalshi_positions "
            "WHERE book = ANY(%s) AND status <> 'open'",
            (list(BOOKS.values()),),
        ).fetchall()
        closed_order_ids: set[str] = {str(r["order_id"]) for r in closed_rows if r.get("order_id")}
        latest_closed_at: dict[tuple[str, str], datetime] = {}
        for r in closed_rows:
            ts_c = _parse_iso_ts(r.get("closed_at")) or _parse_iso_ts(r.get("opened_at"))
            if ts_c is None:
                continue
            k_cs = (str(r["ticker"]), str(r["side"]))
            prev = latest_closed_at.get(k_cs)
            if prev is None or ts_c > prev:
                latest_closed_at[k_cs] = ts_c

        pending_orders = {
            (r["ticker"], r["side"])
            for r in conn.execute(
                "SELECT ticker, side FROM kalshi_orders WHERE book = ANY(%s) AND status = ANY(%s)",
                (list(BOOKS.values()), list(_INFLIGHT_STATUSES)),
            ).fetchall()
        }
        cand_tickers = [str(p.get("ticker") or p.get("market_ticker") or "").strip() for p in pos_rows]
        cand_tickers = [t for t in cand_tickers if t]
        settled_tickers: set[str] = set()
        if cand_tickers:
            settled_tickers = {
                str(r["ticker"])
                for r in conn.execute(
                    "SELECT ticker FROM kalshi_markets WHERE ticker = ANY(%s) AND result IN ('yes','no')",
                    (cand_tickers,),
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
            if ticker in settled_tickers:
                log.info("skipping stale exchange position snapshot for already-settled market %s (%s)", ticker, side)
                continue

            closed_ts = latest_closed_at.get((ticker, side))
            snap_ts = _parse_iso_ts(p.get("last_updated_ts"))
            all_fills = conn.execute(
                "SELECT order_id, is_taker, price_cents, count, fee_cents, action, ts FROM kalshi_fills "
                "WHERE ticker = %s AND side = %s ORDER BY ts DESC",
                (ticker, side),
            ).fetchall()

            if closed_ts is not None:
                # Position was previously closed/settled locally: only adopt if genuinely new post-close buy fills exist
                # (with an order_id not already closed and positive net post-close quantity). Never resurrect from stale snapshots.
                post_fills = [
                    f for f in all_fills
                    if (f_ts := _parse_iso_ts(f.get("ts"))) is not None
                    and f_ts > closed_ts
                    and (not f.get("order_id") or str(f["order_id"]) not in closed_order_ids)
                ]
                post_buys = [f for f in post_fills if f.get("action") == "buy"]
                post_sells = [f for f in post_fills if f.get("action") == "sell"]
                net_post = sum(float(f["count"]) for f in post_buys) - sum(float(f["count"]) for f in post_sells)
                if not post_buys or net_post <= 1e-9:
                    log.info(
                        "prevented resurrection of closed/settled position %s (%s): closed_at=%s, snap_ts=%s, post_close_buys=%d",
                        ticker, side, closed_ts.isoformat(), snap_ts.isoformat() if snap_ts else None, len(post_buys),
                    )
                    continue
                fills = post_buys
            else:
                fills = [
                    f for f in all_fills
                    if f.get("action") == "buy"
                    and (not f.get("order_id") or str(f["order_id"]) not in closed_order_ids)
                ]
                # If all local fills for this (ticker, side) belong to closed orders or net out to <= 0, refuse adoption.
                if all_fills and not fills:
                    log.info("prevented resurrection of %s (%s): all local fills belong to closed orders", ticker, side)
                    continue
                if all_fills:
                    net_all = (
                        sum(float(f["count"]) for f in all_fills if f.get("action") == "buy")
                        - sum(float(f["count"]) for f in all_fills if f.get("action") == "sell")
                    )
                    if net_all <= 1e-9:
                        log.info("prevented resurrection of %s (%s): local fills net to %.4f <= 0", ticker, side, net_all)
                        continue

            if fills:
                book = BOOKS["taker"] if any(bool(f["is_taker"]) for f in fills) else BOOKS["maker"]
                order_id = str(fills[0]["order_id"]) if fills[0]["order_id"] else None
                opened_ts = min((_parse_iso_ts(f["ts"]) for f in fills if f["ts"] is not None), default=ctx.m1) or ctx.m1
            else:
                book = BOOKS["taker"] if (not config.KALSHI_MAKER_LIVE and config.KALSHI_TAKER_LIVE) else BOOKS["maker"]
                order_id = None
                opened_ts = snap_ts or ctx.m1
            if order_id and order_id in closed_order_ids:
                log.info("prevented resurrection of %s (%s): order_id %s already closed", ticker, side, order_id)
                continue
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

    def reconcile_by_client_order_id(
        self,
        conn,
        *,
        cancel_orphans: bool = False,
        now_s: float | None = None,
        open_filled_taker: bool = True,
    ) -> dict:
        """Reconcile timed-out / in-flight ``kalshi_orders`` (``status IN ('submitting','timeout')``) and any
        untracked resting ``fly-*`` exchange orders strictly by ``client_order_id`` against exchange resting and
        historical orders (adopting or cancelling resting orphan orders cleanly). Enforces ``TIMEOUT_GRACE_S`` before
        marking an absent order ``'error'``, and opens attributed ``kalshi_positions`` rows for reconciled taker fills."""
        pending = conn.execute(
            "SELECT id, book, client_order_id, order_id, ticker, side, action, tif, status, decision_id, strategy, price_cents, ts, updated_at "
            "FROM kalshi_orders "
            "WHERE book = ANY(%s) AND status IN ('submitting','timeout') AND client_order_id IS NOT NULL ORDER BY id",
            (list(BOOKS.values()),),
        ).fetchall()
        try:
            resting_orders = self.rest.orders(status="resting", subaccount=self.sub) or []
        except Exception as e:
            log.warning("kalshi cloid reconcile resting fetch failed: %s", e)
            return {"error": str(e)[:200], "adopted": 0, "canceled": 0, "not_found": 0, "still_pending": 0, "taker_positions_opened": 0, "adopted_responses": {}}

        all_orders: list[dict] = list(resting_orders)
        if pending:
            try:
                hist_orders = self.rest.orders(status=None, subaccount=self.sub) or []
                all_orders.extend(hist_orders)
            except Exception as e:
                log.warning("kalshi cloid reconcile historical fetch failed: %s", e)
                return {"error": str(e)[:200], "adopted": 0, "canceled": 0, "not_found": 0, "still_pending": 0, "taker_positions_opened": 0, "adopted_responses": {}}

        by_cloid: dict[str, dict] = {}
        for o in all_orders:
            coid = o.get("client_order_id")
            if coid and coid not in by_cloid:
                by_cloid[str(coid)] = o

        now_epoch = time.time() if now_s is None else float(now_s)
        adopted = canceled = not_found = still_pending = taker_positions_opened = 0
        adopted_responses: dict[str, dict] = {}
        for row in pending:
            coid = str(row["client_order_id"])
            o = by_cloid.get(coid)
            if o is None:
                ref_ts = _parse_iso_ts(row.get("ts")) or _parse_iso_ts(row.get("updated_at"))
                if ref_ts is not None and (now_epoch - ref_ts.timestamp()) < TIMEOUT_GRACE_S:
                    if row["status"] == "submitting":
                        conn.execute(
                            "UPDATE kalshi_orders SET status = 'timeout', updated_at = now() WHERE id = %s",
                            (int(row["id"]),),
                        )
                    still_pending += 1
                    continue
                conn.execute(
                    "UPDATE kalshi_orders SET status = 'error', error = COALESCE(error, 'not found on exchange after timeout'), updated_at = now() WHERE id = %s",
                    (int(row["id"]),),
                )
                not_found += 1
                continue
            f = order_facts(o, side=row["side"])
            if cancel_orphans and f["status"] == "resting" and f["order_id"]:
                try:
                    self.rest.cancel_order(f["order_id"], self.sub)
                    self._update_order_row(conn, int(row["id"]), side=row["side"], resp=o, status_override="canceled", error="orphan timeout order canceled")
                    canceled += 1
                    continue
                except Exception as e:
                    if not _is_order_gone_error(e):
                        log.warning("failed to cancel orphan order %s (cloid=%s): %s", f["order_id"], coid, e)
            self._update_order_row(conn, int(row["id"]), side=row["side"], resp=o, error=None)
            adopted_responses[coid] = o
            adopted += 1
            if open_filled_taker and row["book"] == BOOKS["taker"] and str(row.get("action") or "buy") == "buy" and f["filled"] > 0:
                score_v = line_v = None
                did_v = row.get("decision_id")
                if did_v is not None:
                    drow = conn.execute("SELECT m_hat, detail FROM decisions WHERE id = %s", (int(did_v),)).fetchone()
                    if drow is not None:
                        if drow.get("m_hat") is not None:
                            score_v = float(drow["m_hat"])
                        det = drow.get("detail")
                        if isinstance(det, str):
                            try:
                                det = json.loads(det)
                            except ValueError:
                                det = None
                        if isinstance(det, dict) and det.get("line") is not None:
                            try:
                                line_v = float(det["line"])
                            except (TypeError, ValueError):
                                line_v = None
                opened, _spent = self._book_taker_fill(
                    conn,
                    book=row["book"],
                    ticker=row["ticker"],
                    side=row["side"],
                    order_id=f["order_id"],
                    decision_id=did_v,
                    strategy=row.get("strategy"),
                    fallback_price=float(row.get("price_cents") or 50.0),
                    facts=f,
                    score=score_v,
                    line=line_v,
                    ts=_parse_iso_ts(row.get("ts")) or datetime.fromtimestamp(now_epoch, timezone.utc),
                )
                if opened:
                    taker_positions_opened += 1

        # Detect resting exchange orders with fly-* cloids that have no local tracking row at all (pre-commit crash orphans).
        tracked_cloids = {
            str(r["client_order_id"])
            for r in conn.execute(
                "SELECT client_order_id FROM kalshi_orders WHERE book = ANY(%s) AND client_order_id IS NOT NULL",
                (list(BOOKS.values()),),
            ).fetchall()
        }
        tracked_oids = {
            str(r["order_id"])
            for r in conn.execute(
                "SELECT order_id FROM kalshi_orders WHERE book = ANY(%s) AND order_id IS NOT NULL",
                (list(BOOKS.values()),),
            ).fetchall()
        }
        untracked_orphans = 0
        for o in resting_orders:
            coid = str(o.get("client_order_id") or "")
            oid = str(o.get("order_id") or "")
            if not coid.startswith("fly-"):
                continue
            if coid in tracked_cloids or (oid and oid in tracked_oids):
                continue
            untracked_orphans += 1
            if cancel_orphans and oid:
                try:
                    self.rest.cancel_order(oid, self.sub)
                    canceled += 1
                    record_event("warning", "kalshi_live", f"canceled untracked orphan resting order {oid} ({coid})", {"order_id": oid, "client_order_id": coid})
                except Exception as e:
                    log.warning("failed to cancel untracked orphan %s (%s): %s", oid, coid, e)
            elif oid:
                side = _logical_order_side(o, fallback="yes")
                f = order_facts(o, side=side)
                tk = str(o.get("ticker") or o.get("market_ticker") or "")
                px = int(round(f["price_cents"])) if math.isfinite(f["price_cents"]) and 1 <= f["price_cents"] <= 99 else 50
                cnt = max(f["filled"] + f["remaining"], 1.0)
                if tk:
                    conn.execute(
                        "INSERT INTO kalshi_orders (book, order_id, client_order_id, ticker, side, action, price_cents, count, tif, post_only, status, fill_count, remaining, subaccount, response) "
                        "VALUES (%s,%s,%s,%s,%s,'buy',%s,%s,'good_till_canceled',true,'resting',%s,%s,%s,%s::jsonb) "
                        "ON CONFLICT (book, client_order_id) WHERE client_order_id IS NOT NULL DO NOTHING",
                        (BOOKS["maker"], oid, coid, tk, side, px, cnt, f["filled"], f["remaining"], self.sub, json.dumps(o, default=str)),
                    )
                    adopted += 1
                    record_event("warning", "kalshi_live", f"adopted untracked orphan resting order {oid} ({coid})", {"order_id": oid, "client_order_id": coid, "ticker": tk})

        return {
            "adopted": adopted,
            "canceled": canceled,
            "not_found": not_found,
            "still_pending": still_pending,
            "taker_positions_opened": taker_positions_opened,
            "untracked_orphans": untracked_orphans,
            "adopted_responses": adopted_responses,
        }

    def maker_fills(self, conn, ctx, run_id, beat_id) -> int:
        """Fills of our live maker orders (the stream writes ``kalshi_fills``; the fill row joins its order's book).
        Computes incremental fill deltas exclusively against ``kalshi_orders.booked_fill_count`` (never ``fill_count``,
        which WS ``user_orders`` and REST ``reconcile()`` overwrite independently) so partial fills #2+ are never
        dropped and partial liquidations are never resurrected."""
        book = BOOKS["maker"]; n = 0
        rows = conn.execute(
            """SELECT f.trade_id, f.order_id, f.ticker, f.side, f.price_cents, f.count, f.fee_cents, f.ts,
                      o.decision_id, o.strategy, o.id AS oid, o.count AS order_count,
                      COALESCE(o.booked_fill_count, 0) AS prev_booked_fill_count,
                      o.remaining AS order_remaining, o.status AS order_status
               FROM kalshi_fills f JOIN kalshi_orders o ON o.order_id = f.order_id
               WHERE o.book = %s AND f.action = 'buy'
               ORDER BY f.ts ASC, f.trade_id ASC""",
            (book,),
        ).fetchall()
        by_order: dict[str, list] = {}
        for r in rows:
            by_order.setdefault(r["order_id"], []).append(r)
        for oid, fs in by_order.items():
            total_count = sum(float(f["count"] or 0.0) for f in fs)
            if total_count <= 0.0:
                continue
            pos_rows = conn.execute(
                "SELECT id, status, contracts, cost_cents, fee_cents FROM kalshi_positions WHERE book = %s AND order_id = %s ORDER BY id DESC",
                (book, oid),
            ).fetchall()
            prev_booked = float(fs[0]["prev_booked_fill_count"] or 0.0)
            if not pos_rows:
                d_cnt, d_cost, d_fee = _delta_fill_totals(fs, prev_booked)
                if d_cnt <= 1e-9:
                    continue
                P.open_position(
                    conn, book=book, ticker=fs[0]["ticker"], side=fs[0]["side"], contracts=d_cnt,
                    cost_cents=d_cost, fee_cents=d_fee, avg_price=d_cost / d_cnt,
                    decision_id=fs[0]["decision_id"], order_id=oid, strategy=fs[0]["strategy"],
                    arm="maker", score=None, line=None, ts=ctx.m1,
                )
            else:
                d_cnt, d_cost, d_fee = _delta_fill_totals(fs, prev_booked)
                if d_cnt <= 1e-9:
                    continue
                open_pos = next((p for p in pos_rows if p["status"] == "open"), None)
                if open_pos is not None:
                    new_contracts = float(open_pos["contracts"]) + d_cnt
                    new_cost = float(open_pos["cost_cents"]) + d_cost
                    new_fee = float(open_pos["fee_cents"]) + d_fee
                    conn.execute(
                        "UPDATE kalshi_positions SET contracts = %s, cost_cents = %s, fee_cents = %s, avg_price_cents = %s WHERE id = %s",
                        (new_contracts, new_cost, new_fee, new_cost / max(new_contracts, 1e-12), int(open_pos["id"])),
                    )
                else:
                    P.open_position(
                        conn, book=book, ticker=fs[0]["ticker"], side=fs[0]["side"], contracts=d_cnt,
                        cost_cents=d_cost, fee_cents=d_fee, avg_price=d_cost / d_cnt,
                        decision_id=fs[0]["decision_id"], order_id=oid, strategy=fs[0]["strategy"],
                        arm="maker", score=None, line=None, ts=ctx.m1,
                    )
            order_count = fs[0]["order_count"]
            order_rem = fs[0]["order_remaining"]
            order_status = fs[0]["order_status"]
            if order_count is not None:
                calc_rem = max(0.0, float(order_count) - total_count)
                new_rem = min(float(order_rem), calc_rem) if (order_rem is not None and order_status in ("canceled", "expired", "executed", "filled")) else calc_rem
                new_status = "filled" if (calc_rem <= 1e-9 and order_status not in ("canceled", "expired", "executed")) else order_status
            elif order_rem is not None:
                new_rem = max(0.0, float(order_rem) - d_cnt)
                new_status = "filled" if (new_rem <= 1e-9 and order_status not in ("canceled", "expired", "executed")) else order_status
            else:
                new_rem = None
                new_status = order_status
            conn.execute(
                "UPDATE kalshi_orders SET fill_count = GREATEST(COALESCE(fill_count, 0), %s), "
                "booked_fill_count = %s, remaining = COALESCE(%s, remaining), status = %s, updated_at = now() WHERE id = %s",
                (total_count, total_count, new_rem, new_status, fs[0]["oid"]),
            )
            n += 1
        return n

    def reconcile(self, conn, now_s: float | None = None, *, cancel_orphans: bool = False) -> dict:
        """Resting live maker orders against the exchange: gone or filled there → closed here, plus cloid orphan
        reconciliation and REST fill backfill. Updates ``fill_count`` freely without touching ``booked_fill_count``
        (which is reserved exclusively for ``maker_fills()``)."""
        book = BOOKS["maker"]
        cloid_res = self.reconcile_by_client_order_id(conn, cancel_orphans=cancel_orphans, now_s=now_s)
        backfilled = self._sync_fills_rest(conn, now_s=now_s)
        ours = conn.execute("SELECT id, order_id, side FROM kalshi_orders WHERE book = %s AND status IN ('resting','submitted','gone') AND order_id IS NOT NULL", (book,)).fetchall()
        if not ours:
            return {"resting": 0, "fills_backfilled": backfilled, "cloid_reconciled": {k: v for k, v in cloid_res.items() if k != "adopted_responses"}}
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
                except KalshiApiError as e:
                    if e.status == 404 or _is_order_gone_error(e):
                        log.info("kalshi order %s returned HTTP %s on reconcile; marking canceled", r["order_id"], e.status)
                        conn.execute(
                            "UPDATE kalshi_orders SET status = 'canceled', remaining = 0, error = COALESCE(error, %s), updated_at = now() WHERE id = %s",
                            (f"not found on exchange (HTTP {e.status})", r["id"]),
                        )
                        closed += 1
                        continue
                    log.warning("kalshi GET /portfolio/orders/%s failed: %s", r["order_id"], e)
                    continue
                except Exception as e:
                    log.warning("kalshi GET /portfolio/orders/%s failed: %s", r["order_id"], e)
                    continue
                f = order_facts(o.get("order") or o, side=r["side"])
                conn.execute(
                    "UPDATE kalshi_orders SET status = %s, fill_count = %s, remaining = %s, avg_fill_cents = %s, fee_cents = %s, updated_at = now() WHERE id = %s",
                    (f["status"] or "canceled", f["filled"], f["remaining"],
                     (f["cost_cents"] / f["filled"]) if f["filled"] and math.isfinite(f["cost_cents"]) else None,
                     f["fee_cents"], r["id"]),
                )
                closed += 1
        return {
            "resting": len(ours) - closed,
            "closed": closed,
            "fills_backfilled": backfilled,
            "cloid_reconciled": {k: v for k, v in cloid_res.items() if k != "adopted_responses"},
        }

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
        # Pro-rate subaccount revenue across WINNING-side contracts only (never across opposing losing-side contracts).
        opens_by_book = {book: P.open_positions(conn, book) for book in BOOKS.values()}
        all_tickers = [p["ticker"] for opens in opens_by_book.values() for p in opens]
        all_results = {**ctx.settled(all_tickers), **results}
        win_total_by_ticker: dict[str, float] = {}
        all_total_by_ticker: dict[str, float] = {}
        for opens in opens_by_book.values():
            for p in opens:
                tk = p["ticker"]
                q = float(p["contracts"])
                all_total_by_ticker[tk] = all_total_by_ticker.get(tk, 0.0) + q
                if all_results.get(tk) in ("yes", "no") and p["side"] == all_results[tk]:
                    win_total_by_ticker[tk] = win_total_by_ticker.get(tk, 0.0) + q
        n = 0
        for book, opens in opens_by_book.items():
            res = {**ctx.settled([p["ticker"] for p in opens]), **results}
            book_win_qty: dict[str, float] = {}
            book_all_qty: dict[str, float] = {}
            for p in opens:
                tk = p["ticker"]
                q = float(p["contracts"])
                book_all_qty[tk] = book_all_qty.get(tk, 0.0) + q
                if all_results.get(tk) in ("yes", "no") and p["side"] == all_results[tk]:
                    book_win_qty[tk] = book_win_qty.get(tk, 0.0) + q
            book_payouts = {}
            for tk, (rev, fee) in payouts.items():
                baq = book_all_qty.get(tk, 0.0)
                if baq <= 0.0:
                    continue
                win_tot = win_total_by_ticker.get(tk, 0.0)
                bwq = book_win_qty.get(tk, 0.0)
                if win_tot > 0.0:
                    rev_share = bwq / win_tot
                    fee_share = bwq / win_tot
                else:
                    all_tot = all_total_by_ticker.get(tk, 0.0)
                    rev_share = 0.0
                    fee_share = (baq / all_tot) if all_tot > 0.0 else 0.0
                book_payouts[tk] = (rev * rev_share, fee * fee_share)
            n += len(P.settle(conn, book=book, results=res, ts=ctx.m1, run_id=run_id, beat_id=beat_id, payouts=book_payouts))
        return n

    def liquidate(self, conn, ctx, run_id, beat_id) -> int:
        n = 0
        with _tx(conn) as c:
            has_unacked = c.execute(
                "SELECT 1 FROM kalshi_orders WHERE book = ANY(%s) AND status IN ('submitting','timeout') "
                "AND order_id IS NULL AND client_order_id IS NOT NULL LIMIT 1",
                (list(BOOKS.values()),),
            ).fetchone()
            if has_unacked is not None:
                self.reconcile_by_client_order_id(c, cancel_orphans=True)
            to_cancel = c.execute(
                "SELECT id, order_id FROM kalshi_orders "
                "WHERE book = ANY(%s) AND status IN ('resting','submitted','submitting','timeout') AND order_id IS NOT NULL",
                (list(BOOKS.values()),),
            ).fetchall()
        for lo in to_cancel:
            try:
                self.rest.cancel_order(lo["order_id"], self.sub)
                with _tx(conn) as c:
                    c.execute("UPDATE kalshi_orders SET status = 'canceled', error = 'kill switch', updated_at = now() WHERE id = %s", (lo["id"],))
            except Exception as e:
                if _is_order_gone_error(e):
                    log.info("kill switch cancel %s already gone on exchange; marking gone", lo["order_id"])
                    with _tx(conn) as c:
                        c.execute("UPDATE kalshi_orders SET status = 'gone', error = 'kill switch: order gone', updated_at = now() WHERE id = %s", (lo["id"],))
                else:
                    log.warning("kill switch cancel %s: %s", lo["order_id"], e)
        for book in BOOKS.values():
            with _tx(conn) as c:
                opens = P.open_positions(c, book)
            for p in opens:
                bid, _ = P.side_quote(ctx.quotes, p["ticker"], p["side"])
                if not math.isfinite(bid) or not (1 <= bid <= 99):
                    continue
                with _tx(conn) as c:
                    did = P.decision(c, beat_id=beat_id, run_id=run_id, ts=ctx.m1, ticker=p["ticker"], side=p["side"], kind="kalshi_exit", edge=None, usd=float(p["cost_cents"]) / 100.0,
                                     reason="kill switch: liquidating", detail={"position": int(p["id"])}, book=book)
                resp, _ = self._submit(conn, book=book, decision_id=did, ticker=p["ticker"], side=p["side"], price=int(bid), count=float(p["contracts"]), tif="immediate_or_cancel",
                                       post_only=False, exp_ts=None, strategy=p.get("strategy"), action="sell")
                if resp is not None:
                    f = order_facts(resp, side=p["side"])
                    if f["filled"] > 0:
                        qty_total = float(p["contracts"])
                        filled = min(float(f["filled"]), qty_total)
                        frac = min(1.0, max(0.0, filled / max(qty_total, 1e-12)))
                        proceeds = f["cost_cents"] if math.isfinite(f["cost_cents"]) and f["cost_cents"] > 0 else filled * bid
                        cost_part = float(p["cost_cents"]) * frac
                        fee_part = float(p["fee_cents"]) * frac
                        realized = proceeds - cost_part - fee_part - f["fee_cents"]
                        with _tx(conn) as c:
                            if f["filled"] >= qty_total - 1e-9:
                                c.execute(
                                    "UPDATE kalshi_positions SET status = 'closed', closed_at = %s, "
                                    "payout_cents = COALESCE(payout_cents, 0) + %s, "
                                    "realized_cents = COALESCE(realized_cents, 0) + %s, "
                                    "exit_decision_id = %s WHERE id = %s",
                                    (ctx.m1, proceeds, realized, did, int(p["id"])),
                                )
                            else:
                                # Split partial liquidation into a child 'closed' row (mirroring paper.settle) so
                                # realized_cents() sees the realized slice immediately and gap() never suffers
                                # denominator distortion on the remaining open slice.
                                rem_contracts = qty_total - filled
                                rem_cost = float(p["cost_cents"]) - cost_part
                                rem_fee = float(p["fee_cents"]) - fee_part
                                c.execute(
                                    "UPDATE kalshi_positions SET contracts = %s, cost_cents = %s, fee_cents = %s WHERE id = %s",
                                    (rem_contracts, rem_cost, rem_fee, int(p["id"])),
                                )
                                c.execute(
                                    "INSERT INTO kalshi_positions (book, ticker, side, contracts, cost_cents, fee_cents, avg_price_cents, "
                                    "opened_at, closed_at, entry_decision_id, exit_decision_id, order_id, status, payout_cents, "
                                    "realized_cents, strategy, arm, score, line) "
                                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'closed',%s,%s,%s,%s,%s,%s)",
                                    (book, p["ticker"], p["side"], filled, cost_part, fee_part, p.get("avg_price_cents"),
                                     p.get("opened_at"), ctx.m1, p.get("entry_decision_id"), did, p.get("order_id"),
                                     proceeds, realized, p.get("strategy"), p.get("arm"), p.get("score"), p.get("line")),
                                )
                        n += 1
        if n:
            record_event("error", "kalshi_live", f"kill switch: liquidated {n} live position(s)", {"positions": n})
        return n

    def gap(self, conn, arm: str) -> dict:
        rows = conn.execute(
            """WITH live_dec AS (
                   SELECT entry_decision_id,
                          SUM(realized_cents) / NULLIF(SUM(cost_cents + fee_cents), 0) AS rl,
                          MAX(closed_at) AS closed_at
                   FROM kalshi_positions
                   WHERE book = %s AND entry_decision_id IS NOT NULL
                   GROUP BY entry_decision_id
                   HAVING bool_and(status <> 'open')
               ),
               paper_dec AS (
                   SELECT entry_decision_id,
                          SUM(realized_cents) / NULLIF(SUM(cost_cents + fee_cents), 0) AS rp
                   FROM kalshi_positions
                   WHERE book = %s AND entry_decision_id IS NOT NULL
                   GROUP BY entry_decision_id
                   HAVING bool_and(status <> 'open')
               )
               SELECT l.rl, p.rp
               FROM live_dec l JOIN paper_dec p USING (entry_decision_id)
               ORDER BY l.closed_at DESC LIMIT %s""",
            (BOOKS[arm], MIRROR[arm], GAP_TRADES),
        ).fetchall()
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
