"""The live mirror both chains share: the fly's paper minute traded on the chain's wallet once it holds the seat, live
money first (CLAUDE.md, agent/live_first.py). agent/fly_live.LiveMirror (Solana: SOL, execution/worker.py) and
rh/live.RhLiveMirror (Robinhood Chain: ETH, rh/exec.py) are ``LiveMirrorBase`` with their chain's hooks; what each sale,
buy and minute does, and in which order, is written here once:
- ``exits`` (the live clock at the minute boundary, else ``minute``): once per minute, positions held their hold (from
  their entry decision's minute, paper's clock) are sold at the exit slippage, the forced ladder once ``OVERDUE_S`` late;
  while the kill switch liquidates (the chain's ``_liquidate``) every other open position at the forced slippage; one
  in flight is the queue's, one past ``DEAD_BAG_S`` is ``after``'s. The in-flight check comes before each sale.
- ``take_profits`` (the moment the engine reads a minute, before its features and scores): a position whose minute
  closed at its take-profit line is sold at the exit slippage, as a 'take_profit' exit.
- ``sell_now`` / ``sale_result``: the operator's Sell Now, one forced 'operator' sale, and its booked result.
- ``minute`` (the moment the fly has decided, before any paper trade, learning or bookkeeping): the queue's results
  drained first (a failed buy kept for another try), the minute's sales if the clock has not sent them, then the failed
  entries' retries, then the paper entries and re-pick adds; nothing in front of them but the reads they need (the open
  positions, the queue, the circuit, the wallet only when there is something to buy). A re-pick add (``of_entry``) buys
  only into the wallet's position of that same entry decision, sized with its cost (``held_cost``), never retried.
- ``after`` (once every chain's live orders are out): dead-bags written off, the live-vs-paper ``gap``.
- the wealth mark (``mark_due``): after the minute's orders, between minutes (``idle``) and after each booked order.

A chain's hooks: ``orders`` (its queue: pending, selling, drain, submit), ``_key`` (the queue's token key), ``_side`` /
``_token`` / ``_spent`` (a request's), ``read_balance`` and ``_funds`` (the wallet in its unit: bankroll and cash),
``_liquidate`` (the kill switch's sale of every position), ``_buy`` / ``_sell`` (a request built
and submitted), ``_route`` / ``_base_stale`` / ``_stale_why`` / ``_v4_refused`` (Robinhood Chain: a buy's pool and quote,
its quote's ETH mark, plain v4 coins), ``_stake`` (Solana: the wallet's doubled buys), ``_targeted`` (the paper entry
marked as the wallet's), ``_wealth`` / ``_drawdown`` (the mark), ``_dead_bag_detail``; and their ``idle``, ``sweep`` and
``stop``. Everything else a chain does is its own module's (Solana's crash exit and token-account close, Robinhood Chain's
reconcile and base lots).
"""
from __future__ import annotations

import copy
import json
import logging
import math
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import numpy as np

from .. import config, markets
from ..db.apilog import record_event
from ..db.connection import transaction
from ..execution import ledger
from . import handover, live_first, rails, regime, sizing
from .paper_trading import at_stop_loss, at_take_profit, cooling

_mod_log = logging.getLogger(__name__)
_SUBMIT_TLS = threading.local()
_MARK_SKIP = object()


def _new_batch() -> dict:
    return {"reqs": [], "sides": {}, "exits_through": None, "after_flush": []}


def has_deferred_scope() -> bool:
    """True when the current thread is inside an active ``defer_submits_scope()``."""
    return getattr(_SUBMIT_TLS, "batches", None) is not None


@contextmanager
def defer_submits_scope():
    """Thread-local scope buffering live order submissions across any ``LiveMirrorBase`` (even one lazily created
    mid-transaction) until Postgres commits the pre-trade decision rows and the caller calls ``flush_deferred_scope``.
    Nested scopes (e.g. around a DB savepoint) snapshot the buffer and roll back any entries added inside the nested
    block if an exception is raised."""
    prev = getattr(_SUBMIT_TLS, "batches", None)
    if prev is not None:
        snap = {
            mid: (
                len(b["reqs"]),
                {tok: list(sides) for tok, sides in b["sides"].items()},
                b.get("exits_through"),
                len(b["after_flush"]),
            )
            for mid, (_, b) in prev.items()
        }
        try:
            yield prev
        except BaseException:
            for mid in list(prev):
                if mid not in snap:
                    prev.pop(mid, None)
                else:
                    n_reqs, old_sides, old_ex, n_after = snap[mid]
                    _, b = prev[mid]
                    del b["reqs"][n_reqs:]
                    b["sides"].clear()
                    b["sides"].update(old_sides)
                    b["exits_through"] = old_ex
                    del b["after_flush"][n_after:]
            raise
        return
    batches: dict[int, tuple[object, dict]] = {}
    _SUBMIT_TLS.batches = batches
    try:
        yield batches
    except BaseException:
        batches.clear()
        raise
    finally:
        _SUBMIT_TLS.batches = None


def flush_deferred_scope(batches: dict | None) -> list[bool]:
    """Dispatch all buffered order submissions captured inside ``defer_submits_scope()`` after DB commit."""
    out: list[bool] = []
    if not batches:
        return out
    for mirror, batch in list(batches.values()):
        out.extend(mirror.flush_submits(batch))
    batches.clear()
    return out

DEAD_BAG_S, OVERDUE_S, SWEEP_S = 3 * 3600.0, 600.0, 3600.0
GAP_TRADES, GAP_MAX = 50, 0.02
MARK_WAIT_S = 2.0             # how long the wealth mark waits for the wallet and the books to agree (no order between its fill and its booking)
MAX_CATCHUP_ATTEMPTS = 3      # cap missed-entry catch-ups per paper position (avoids hammering an unbuyable coin)
CATCHUP_COOLDOWN_S = 600.0    # minimum gap between catch-up attempts for the same paper position (10 min)
SALE_WAIT_MAX_S = 300.0       # stale operator sell_now waiters purged after 5 min
HELD = "an order of this token is queued or in flight"
ADD_WHY = {"held": HELD, "add: no such position": "the wallet holds no position of this add's entry",
           "v4 paper only": "a plain v4 coin: the wallet waits for the operator (RH_V4_WALLET)"}


def gap(conn, *, book: str | None = None, live: str | None = None, mirror: str | None = None,
        add_kind: str | tuple[str, ...] | list[str] | None = None,
        circuit: int | None = None, source: str = "fly_live", alert: str = "", trades: int = GAP_TRADES,
        gap_max: float = GAP_MAX, reconciled: bool = False, tag_circuit: bool = False,
        chain: str | None = None, days: int | None = None) -> dict:
    """Live vs its paper mirror on the same decisions, over the last ``trades`` closed live trades: live trailing by more
    than ``gap_max`` per trade pauses entries on circuit ``circuit`` and raises an alert (``alert``, with the gap in points
    and the trades). When ``mirror`` is None, resolves the active live-seat paper book via
    ``handover.active_paper_book(conn, chain)`` (``paper_selector`` vs ``paper_fly``). Filters out any non-finite return
    pairs so NaN/Inf can never silently disable the gap monitor."""
    book = book or live
    if not book:
        raise ValueError("gap() requires book or live")
    from .. import markets
    mk = markets.for_chain(chain) if chain is not None else markets.for_book(book)
    ch = chain or mk.chain
    if circuit is None:
        circuit = mk.circuit_id
    if mirror is None:
        mirror = handover.active_paper_book(conn, ch)
    if add_kind is None:
        add_kinds = ["fly_add", "selector_add"] if ch == "sol" else ["fly_add", "selector_add", f"fly_{ch}_add", f"selector_{ch}_add"]
    else:
        add_kinds = [add_kind] if isinstance(add_kind, str) else list(add_kind)
    if not alert:
        prefix = "" if ch == "sol" else f"{ch.upper()} "
        alert = f"{prefix}entries paused: live trails its paper mirror by {{gap:.1f}} points per trade over {{n}} trades"
    taken = """AND NOT EXISTS (SELECT 1 FROM circuit_events e WHERE e.kind IN ('rh_reconcile', 'ely_reconcile') AND e.ts >= l.opened_at
                                              AND e.ts <= COALESCE(l.closed_at, now()) AND e.detail::text ILIKE '%%' || lower(l.mint) || '%%')""" if reconciled else ""
    rows = conn.execute(f"""SELECT l.realized_sol / NULLIF(l.cost_sol, 0) AS rl, p.realized_sol / NULLIF(p.cost_sol, 0) AS rp,
                                   l.closed_at AS closed_at
                            FROM positions l JOIN positions p ON p.entry_decision_id = l.entry_decision_id AND p.book = %s AND p.status = 'closed'
                            WHERE l.book = %s AND l.status = 'closed' AND l.entry_decision_id IS NOT NULL
                              AND COALESCE(l.forced_exit_kind, '') NOT IN ('operator', 'aborted')
                              AND COALESCE(p.forced_exit_kind, '') <> 'aborted'
                              AND l.cost_sol > 0 AND p.cost_sol > 0
                              AND l.realized_sol IS NOT NULL AND p.realized_sol IS NOT NULL
                              {taken}
                              AND NOT EXISTS (SELECT 1 FROM decisions a WHERE a.kind = ANY(%s) AND (a.detail->>'of_entry')::bigint = l.entry_decision_id)
                            ORDER BY l.closed_at DESC LIMIT %s""", (mirror, book, add_kinds, trades)).fetchall()
    if days is not None and days > 0 and rows:
        ts_vals = [r.get("closed_at") for r in rows if r.get("closed_at") is not None]
        if ts_vals:
            cutoff = max(ts_vals) - timedelta(days=int(days))
            rows = [r for r in rows if r.get("closed_at") is None or r["closed_at"] >= cutoff]
    pairs: list[tuple[float, float]] = []
    skipped_nonfinite = 0
    for r in rows:
        rl_v, rp_v = r["rl"], r["rp"]
        if rl_v is None or rp_v is None:
            continue
        try:
            a, b = float(rl_v), float(rp_v)
        except (TypeError, ValueError):
            skipped_nonfinite += 1
            continue
        if not (math.isfinite(a) and math.isfinite(b)):
            skipped_nonfinite += 1
            continue
        pairs.append((a, b))
    if skipped_nonfinite:
        _mod_log.error("gap(%s vs %s): skipped %d non-finite return pair(s)", book, mirror, skipped_nonfinite)
    rl = np.array([a for a, _ in pairs], dtype=np.float64); rp = np.array([b for _, b in pairs], dtype=np.float64)
    live_mean = float(rl.mean()) if len(rl) else None
    mirror_mean = float(rp.mean()) if len(rp) else None
    out = {"trades": int(len(rl)), "mirror": mirror, "live_mean": live_mean, "mirror_mean": mirror_mean}
    if (len(rl) >= trades and live_mean is not None and mirror_mean is not None
            and math.isfinite(live_mean) and math.isfinite(mirror_mean)
            and live_mean - mirror_mean < -gap_max):
        if not rails.load_circuit(conn, circuit).entries_paused:
            conn.execute("UPDATE circuit_state SET entries_paused = true, updated_at = now() WHERE id = %s", (circuit,))
            conn.execute("INSERT INTO circuit_events (kind, detail) VALUES ('gap_pause', %s)", (json.dumps({**out, "circuit": circuit} if tag_circuit else out),))
            record_event("error", source, alert.format(gap=(mirror_mean - live_mean) * 100, n=len(rl)), out)
        out["paused"] = True
    return out


class LiveMirrorBase:
    """One chain's live mirror (the module docstring). A subclass sets these and implements the hooks."""
    book: str                 # the live book ('live', 'live_rh')
    mirror_book: str          # its paper mirror, the fly's book ('paper_fly', 'paper_rh_fly')
    market = None             # fly_trader/markets.MarketSpec: the circuit and the sizing
    SOURCE: str               # the events' source ('fly_live', 'rh_live')
    WALLET: str               # the wallet's free balance: the attribute, and its key in ``minute``'s result and ``last_mark``
    LOG_NAME: str             # log lines' prefix ('live', 'live rh')
    ORDER: str                # what one queued request is called ('order', 'intent')
    WHAT: str                 # the kill switch's liquidation event: "open {WHAT} position(s)"
    log = None                # the chain module's logger

    def __init__(self, horizon_s: float | None = None):
        self.H = float(horizon_s) if horizon_s is not None else None   # the fly's longest hold, set once it runs (agent/live_first.mirror)
        self.last_sweep = -math.inf
        self.sent: dict[int, dict] = {}       # decision id -> {"e": its paper entry, "ts": its minute, "tries": n, "mono_ts": monotonic}: a buy queued or in flight
        self.failed: dict[int, dict] = {}     # the same for a buy that failed without moving anything: sent again while it may be
        self.exit_lock = threading.Lock()     # the live clock's thread and the engine's both send exits: once per minute
        self.exits_through: datetime | None = None
        self._last_exit_wall: datetime | None = None
        self._raw_exit_wall: datetime | None = None
        self._last_exit_mono: float | None = None
        self._submit_tls = threading.local()  # deferred submission buffer so pre-trade decisions commit BEFORE swaps broadcast
        self.due_mark: tuple | None = None    # (the minute, its beat id): the wealth mark waiting for an idle queue (``idle``)
        self.mark_ctx: tuple | None = None    # the latest minute's, marked again after each order (``_after_order``)
        self.mark_lock = threading.Lock()     # the queue's thread and the engine's both mark
        self._prepared_wealth = None
        self.last_mark: dict | None = None
        setattr(self, self.WALLET, None)
        self.sale_waits: dict[int, list] = {}   # decision id -> [Event, result, created_monotonic]
        self.sale_waits_lock = threading.Lock()
        self.orders.on_done = self._after_order

    def active_mirror_book(self, conn) -> str:
        """The paper book currently holding the live seat on this mirror's chain."""
        return handover.active_paper_book(conn, self.market.chain)

    @contextmanager
    def defer_submits(self):
        """Buffer order submissions made on the current thread inside an open DB transaction so callers commit the
        pre-trade decision rows to Postgres FIRST and only then dispatch live swaps via ``flush_submits(batch)``."""
        prev = getattr(self._submit_tls, "batch", None)
        if prev is not None:
            n_reqs = len(prev["reqs"])
            old_sides = {tok: list(sides) for tok, sides in prev["sides"].items()}
            old_ex = prev.get("exits_through")
            n_after = len(prev["after_flush"])
            try:
                yield prev
            except BaseException:
                del prev["reqs"][n_reqs:]
                prev["sides"].clear()
                prev["sides"].update(old_sides)
                prev["exits_through"] = old_ex
                del prev["after_flush"][n_after:]
                raise
            return
        batch = _new_batch()
        self._submit_tls.batch = batch
        try:
            yield batch
        except BaseException:
            batch["reqs"].clear()
            batch["sides"].clear()
            batch["exits_through"] = None
            batch["after_flush"].clear()
            raise
        finally:
            self._submit_tls.batch = None

    def _active_batch(self) -> dict | None:
        batch = getattr(self._submit_tls, "batch", None)
        if batch is not None:
            return batch
        batches = getattr(_SUBMIT_TLS, "batches", None)
        if batches is not None:
            entry = batches.get(id(self))
            if entry is None:
                batch = _new_batch()
                batches[id(self)] = (self, batch)
                return batch
            return entry[1]
        return None

    def _submit_order(self, req, on_commit=None) -> bool:
        """Submit ``req`` immediately, or buffer it inside ``defer_submits()`` / ``defer_submits_scope()`` enforcing
        the exact per-token queue rules. ``on_commit``, if provided, runs ONLY when ``self.orders.submit(req)``
        succeeds (after DB commit when deferred)."""
        batch = self._active_batch()
        if batch is None:
            ok = bool(self.orders.submit(req))
            if ok and on_commit is not None:
                on_commit()
            return ok
        tok = self._key(self._token(req))
        side = self._side(req)
        live_pending = self.orders.pending()
        live_selling = self.orders.selling() if hasattr(self.orders, "selling") else set()
        existing = ["sell"] if tok in live_selling else (["busy"] if tok in live_pending else [])
        combined = existing + list(batch["sides"].get(tok, []))
        if combined and not (side == "buy" and combined == ["sell"]):
            return False
        batch["sides"].setdefault(tok, []).append(side)
        batch["reqs"].append((req, on_commit))
        return True

    def _submit_buy(self, e: dict, size: float, route, *, retry: int = 0, on_commit=None) -> bool:
        """Submit a buy via ``self._buy(...)`` and attach ``on_commit`` to the buffered request (so state mutates
        only after DB commit and successful queue acceptance in ``flush_submits``), or invoke immediately when
        submitted synchronously."""
        batch = self._active_batch()
        n_before = len(batch["reqs"]) if batch is not None else 0
        ok = bool(self._buy(e, size, route, retry=retry)) if retry else bool(self._buy(e, size, route))
        if not ok:
            return False
        if on_commit is not None:
            if batch is not None and len(batch["reqs"]) > n_before:
                req, prev_cb = batch["reqs"][-1]
                if prev_cb is None:
                    batch["reqs"][-1] = (req, on_commit)
                else:
                    batch["reqs"][-1] = (req, lambda a=prev_cb, b=on_commit: (a(), b()))
            else:
                on_commit()
        return True

    def flush_submits(self, batch: dict | None) -> list[bool]:
        """Dispatch buffered requests AFTER Postgres has committed the pre-trade decision rows, running per-request
        ``on_commit`` callbacks strictly when ``orders.submit`` accepts each request and ``after_flush`` hooks only
        when their associated request range succeeded."""
        if not batch:
            return []
        reqs = list(batch.get("reqs") or ())
        after_flush = list(batch.get("after_flush") or ())
        batch["reqs"].clear()
        batch["sides"].clear()
        batch["exits_through"] = None
        batch["after_flush"].clear()
        out: list[bool] = []
        for entry in reqs:
            req, on_ok = entry if isinstance(entry, tuple) and len(entry) == 2 else (entry, None)
            ok = bool(self.orders.submit(req))
            if ok:
                if on_ok is not None:
                    on_ok()
            else:
                did = getattr(req, "decision_id", None)
                side = self._side(req)
                if side == "buy" and did is not None:
                    self.sent.pop(did, None)
                elif side == "sell" and did is not None:
                    with self.sale_waits_lock:
                        w = self.sale_waits.pop(did, None)
                    if w is not None:
                        w[0].set()
                _mod_log.warning("%s: deferred %s for %s was refused at flush time",
                                 self.LOG_NAME, side, self._token(req))
            out.append(ok)
        for req_start, req_end, cb in after_flush:
            if all(out[req_start:req_end]):
                cb()
        return out

    def _pending_tokens(self) -> set[str]:
        p = set(self.orders.pending())
        batch = self._active_batch()
        if batch is not None:
            p |= set(batch["sides"])
        return p

    def _selling_tokens(self) -> set[str]:
        s = set(self.orders.selling()) if hasattr(self.orders, "selling") else set()
        batch = self._active_batch()
        if batch is not None:
            live_pending = self.orders.pending()
            for tok, sides in batch["sides"].items():
                base = ["sell"] if tok in s else (["busy"] if tok in live_pending else [])
                if base + sides == ["sell"]:
                    s.add(tok)
                else:
                    s.discard(tok)
        return s

    # ---- the chain's hooks
    @property
    def orders(self):
        """The chain's queue (execution/worker.ExecutionWorker, rh/exec.RhExecutor)."""
        raise NotImplementedError

    @staticmethod
    def _key(mint: str) -> str:
        """A token as the queue keys it."""
        return mint

    @staticmethod
    def _side(req) -> str:
        """A request's side ('buy', 'sell', ...)."""
        raise NotImplementedError

    @staticmethod
    def _token(req) -> str:
        raise NotImplementedError

    @staticmethod
    def _spent(req) -> float:
        """What a buy request spends, in the book's unit."""
        raise NotImplementedError

    def read_balance(self) -> int:
        """The wallet's native balance in its smallest unit; started beside the minute's scoring by live_first.prefetch."""
        raise NotImplementedError

    def _funds(self, conn, ctx, opens: list, m1: datetime) -> tuple[float, float]:
        """(bankroll, cash) in the book's unit for the minute's buys, the wallet read now (``live_first.take_balance``)."""
        raise NotImplementedError

    def _liquidate(self, conn) -> bool:
        """Whether the kill switch sells every open position now."""
        raise NotImplementedError

    def _buy(self, e: dict, size: float, route, retry: int = 0) -> bool:
        raise NotImplementedError

    def _sell(self, conn, p: dict, did: int | None, slip, forced_kind: str | None = None) -> bool:
        raise NotImplementedError

    def _route(self, conn, e: dict):
        """What a buy of ``e`` goes through (Robinhood Chain: its pool and quote, read now)."""
        return None

    def _base_stale(self, conn, route) -> bool:
        """Whether the route's quote has no fresh mark (Robinhood Chain: a stock outside its hours)."""
        return False

    def _stale_why(self, route) -> str:
        return ""

    def _v4_refused(self, e: dict) -> bool:
        """Whether the wallet leaves ``e``'s coin to paper (Robinhood Chain's plain v4 coins, RH_V4_WALLET)."""
        return False

    def _stake(self, e: dict) -> dict:
        """Sizing's stake multiple for an entry or add (Solana: the wallet's doubled buys, agent/rising_clean.py)."""
        return {}

    def _targeted(self, conn, e: dict) -> None:
        """The paper entry the wallet bought: its decision marked as this book's too."""
        raise NotImplementedError

    def _wealth(self, conn, ctx) -> dict | None:
        """The book's wealth now: {native, value (positions net of exit cost, and the rest the wallet holds), exit_cost,
        wealth, exposure, n_open}; None when the wallet could not be read beside the books."""
        raise NotImplementedError

    def _drawdown(self, conn, m1: datetime, w: dict, peak: float, rebase) -> bool:
        """The kill switch on the book's peak; whether it is on."""
        return rails.check_drawdown(conn, w["wealth"], peak, circuit_id=self.market.circuit_id, drawdown=self.market.kill_drawdown(), unit=self.market.unit)

    def _dead_bag_detail(self, p: dict) -> dict:
        return {"position": int(p["id"])}

    def _is_unsellable(self, conn, p: dict) -> bool:
        """Whether a position overdue by ``DEAD_BAG_S`` is genuinely unsellable (vs blocked by signer/RPC outages)."""
        return True

    # ---- shared
    def _decision(self, conn, m1, run_id, beat_id, p, reason: str, forced: bool) -> int:
        return int(conn.execute("INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced, reason, detail) VALUES (%s,%s,%s,%s,%s,'fly_exit',%s,%s,%s,%s) RETURNING id",
                                (beat_id, run_id, m1, p["mint"], p["pool"], float(p["cost_sol"]), forced, reason, json.dumps({"book": self.book}))).fetchone()["id"])

    def _blocked(self, conn, ctx, run_id, beat_id, e: dict, rail: str, reason: str, size: float = 0.0, **detail) -> None:
        """A paper entry the wallet did not take (or not yet): a decisions row of this book, so live and paper can be told apart."""
        conn.execute("INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, rail, reason, detail) VALUES (%s,%s,%s,%s,%s,'blocked',%s,%s,false,%s,%s,%s)",
                     (beat_id, run_id, ctx.m1, e["mint"], e["info"].get("pool"), float(e["score"]), float(size), rail, reason,
                      json.dumps({"book": self.book, "of_decision": e["decision_id"], **detail}, default=str)))

    def _settled(self, conn, ctx, run_id, beat_id, r) -> None:
        """A drained buy this mirror sent: done when it filled; else recorded, and kept for another try when it moved
        nothing (no fill, no unknown outcome, no swap left open)."""
        did = r.request.decision_id
        f = self.sent.pop(did, None) if self._side(r.request) == "buy" and did is not None else None
        if f is None or r.ok:
            return
        rail = "price ran" if (r.error or "").startswith("price ran") else "entry failed"
        add = f["e"].get("of_entry") is not None                 # a re-pick add is not tried again
        self._blocked(conn, ctx, run_id, beat_id, f["e"], rail, (r.error or "failed")[:300], self._spent(r.request), attempt=f["tries"], retry=bool(r.retryable) and not add)
        if r.retryable and not add:
            self.failed[did] = {**f, "error": r.error}

    def _retry_over(self, conn, ctx, did: int, f: dict) -> str | None:
        """Why a failed entry is not tried again (None: it may be)."""
        elapsed_wall = (ctx.m1 - f["ts"]).total_seconds()
        elapsed_mono = time.monotonic() - f["mono_ts"] if "mono_ts" in f else 0.0
        if max(elapsed_wall, elapsed_mono) > config.ENTRY_RETRY_MIN * 60.0:
            return f"not filled within {config.ENTRY_RETRY_MIN:g} min of its decision"
        paper_did = f["e"].get("catchup_of") or did
        if not conn.execute("SELECT 1 FROM positions WHERE book = ANY(%s) AND entry_decision_id = %s AND status = 'open'",
                            ([self.mirror_book, self.market.selector_book], paper_did)).fetchone():
            return "its paper position is closed"
        return None

    def _enter_kind(self, conn=None, paper_book: str | None = None) -> str:
        """Entry decision kind for catch-ups, derived from the active seat holder (or ``paper_book`` when given):
        ``selector[_<chain>]_enter`` when selector holds the seat, ``fly[_<chain>]_enter`` when fly holds it."""
        ch = self.market.chain
        if paper_book is not None:
            is_sel = (paper_book == self.market.selector_book)
        elif conn is not None:
            is_sel = (handover.active_paper_book(conn, ch) == self.market.selector_book)
        else:
            is_sel = False
        prefix = "selector" if is_sel else "fly"
        return f"{prefix}_enter" if ch == "sol" else f"{prefix}_{ch}_enter"

    def _enter_kinds(self) -> list[str]:
        ch = self.market.chain
        if ch == "sol":
            return ["fly_enter", "selector_enter"]
        return [f"fly_{ch}_enter", f"selector_{ch}_enter"]

    def _catchup_decision(self, conn, m1, run_id, beat_id, e: dict, size: float, why: str) -> int:
        """Live-only entry decision for a missed-entry catch-up: fresh clock, fresh take-profit line, tagged ``catchup_of``
        the paper position's entry decision so ``gap()`` never compares a late fill against paper's earlier entry."""
        info = e["info"]; strat = e.get("strategy"); sc = float(e["score"]); thr = float(e["threshold"]); paper_did = int(e["catchup_of"])
        reason = f"catch-up entry (paper #{paper_did}): {strat + ': ' if strat else ''}score {sc:.3f} ≥ {thr:.3f}; {why}"
        detail = {"book": self.book, "live_only": True, "catchup_of": paper_did, "score": sc, "threshold": thr, "size_sol": float(size),
                  "sizing": why, "resq": info.get("resq"), "age_h": info.get("age_h"), "price": info.get("price"), "strategy": strat,
                  "hold_s": e.get("hold_s"), "take_profit_x": e.get("take_profit_x"), "tp_base_x": e.get("tp_base_x"),
                  "stop_loss_frac": e.get("stop_loss_frac"),
                  **{k: e[k] for k in ("correctness", "size_margin", "stake_x", "rotator_mult") if k in e}}
        return int(conn.execute("INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, book_targets, detail) "
                                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,false,%s,%s,%s) RETURNING id",
                                (beat_id, run_id, m1, e["mint"], info.get("pool"), self._enter_kind(conn, e.get("paper_book")), sc, float(size), reason, [self.book],
                                 json.dumps(detail, default=str))).fetchone()["id"])

    def _unsettled_buy_mints(self, conn, mints: list[str], m1: datetime) -> set[str]:
        """Mints with an unverified/orphan buy fill or an unsettled buy order (Solana ``fills``/``orders``).
        EVM mirrors override this to query their chain-specific intents/txs tables."""
        if not mints:
            return set()
        inflight_statuses = list(markets.SOL_INFLIGHT_ORDER_STATUSES)
        verified_methods = list(markets.SOL_VERIFIED_FILL_METHODS)
        unknown = {self._key(r["mint"]) for r in conn.execute(
            """SELECT DISTINCT mint FROM fills
               WHERE book = %s AND side = 'buy' AND mint = ANY(%s) AND ts > %s - interval '1 day'
                 AND (verified_by IN ('unknown', 'unverified')
                      OR (verified_by = ANY(%s)
                          AND NOT EXISTS (SELECT 1 FROM positions p WHERE p.book = fills.book AND p.mint = fills.mint
                                          AND p.opened_at >= fills.ts - interval '5 minutes')))""",
            (self.book, mints, m1, verified_methods)).fetchall()}
        unsettled = {self._key(r["mint"]) for r in conn.execute(
            """SELECT DISTINCT output_mint AS mint FROM orders
               WHERE book = %s AND side = 'buy' AND output_mint = ANY(%s)
                 AND (status = ANY(%s)
                      OR (status = 'confirmed'
                          AND NOT EXISTS (SELECT 1 FROM fills f WHERE f.order_id = orders.id
                                          AND f.verified_by = ANY(%s))))""",
            (self.book, mints, inflight_statuses, verified_methods)).fetchall()}
        return unknown | unsettled

    def _eligible_catchups(self, conn, m1: datetime, candidates: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
        """Filter ``rebuy`` candidates down to paper positions the wallet has never traded (open or closed, directly or via a
        prior catch-up), whose paper position is still open, with no unverified unknown buy fill, outside live take-profit /
        crash cooldowns, and within the per-position catch-up attempt cap and cooldown."""
        if not candidates:
            return []
        paper_dids = list({int(v["paper_entry_id"]) for _, v in candidates})
        mints = list({m for m, _ in candidates})
        open_paper = {int(r["entry_decision_id"]) for r in conn.execute(
            "SELECT entry_decision_id FROM positions WHERE book = ANY(%s) AND status = 'open' AND entry_decision_id = ANY(%s)",
            ([self.mirror_book, self.market.selector_book], paper_dids)).fetchall()}
        if not open_paper:
            return []
        traded = {int(r["paper_did"]) for r in conn.execute(
            """SELECT DISTINCT COALESCE((d.detail->>'catchup_of')::bigint, p.entry_decision_id) AS paper_did
               FROM positions p LEFT JOIN decisions d ON d.id = p.entry_decision_id
               WHERE p.book = %s AND (p.entry_decision_id = ANY(%s) OR (d.detail->>'catchup_of')::bigint = ANY(%s))""",
            (self.book, paper_dids, paper_dids)).fetchall()}
        prior = {int(r["paper_did"]): (int(r["n"]), r["last_ts"]) for r in conn.execute(
            """SELECT (detail->>'catchup_of')::bigint AS paper_did, count(*) AS n, max(ts) AS last_ts
               FROM decisions WHERE mint = ANY(%s) AND kind = ANY(%s) AND detail->>'book' = %s AND (detail->>'catchup_of')::bigint = ANY(%s)
               GROUP BY 1""",
            (mints, self._enter_kinds(), self.book, paper_dids)).fetchall()}
        unknown = self._unsettled_buy_mints(conn, mints, m1)
        tp_cool, crash_cool = cooling(conn, self.book, self.market, m1, self.H or 0.0)
        cooled = {self._key(x) for x in tp_cool | crash_cool}
        out = []
        for m, v in candidates:
            pid = int(v["paper_entry_id"]); mk = self._key(m)
            if pid not in open_paper or pid in traded or mk in unknown or mk in cooled:
                continue
            prev = prior.get(pid)
            if prev is not None and (prev[0] >= MAX_CATCHUP_ATTEMPTS or (m1 - prev[1]).total_seconds() < CATCHUP_COOLDOWN_S):
                continue
            out.append((m, v))
        return out

    def _held(self, p: dict, m1: datetime) -> tuple[float, float]:
        """(seconds held, its hold): from its entry decision's minute (paper's clock), not from its fill (10–20 s later on
        Solana, ~10 s on Robinhood Chain, a lagging minute later still). A position that carries no hold of its own takes
        the fly's longest, and none (never due) before the fly has run."""
        H = p.get("hold_s") or self.H
        return (m1 - (p.get("decision_ts") or p["opened_at"])).total_seconds(), float(H) if H else math.inf

    def _dead(self, p: dict, m1: datetime) -> bool:
        held, H = self._held(p, m1)
        return held >= H + DEAD_BAG_S

    def _at_cost(self, opens: list, m1: datetime) -> float:
        """The open positions at cost, sized on as bankroll: not a dead-bag ``after`` writes off this minute."""
        total = 0.0
        for p in opens:
            if self._dead(p, m1):
                continue
            c = float(p["cost_sol"] or 0.0)
            if math.isfinite(c) and c > 0.0:
                total += c
        return total

    def _size(self, e: dict, line: float, table: list | None, bankroll: float, cash: float, resq, **kw) -> tuple[float, str]:
        return sizing.size_position(e["score"], e.get("threshold", line), e.get("table") or table or [], bankroll, cash, resq, flat=config.FLY_SIZING == "flat",
                                    market=self.market, margin=e.get("size_margin"), creator_heavy=bool(e["info"].get("creator_heavy")), **kw)

    def _monotonic_exit_m1(self, m1: datetime) -> datetime:
        """Monotonic UTC watermark for ``exits_through``: logs CRITICAL if wall clock steps backwards by > 2.0 s
        and advances by elapsed whole monotonic minutes while wall clock lags behind the watermark so due exits
        and kill-switch liquidations never freeze on NTP backward steps."""
        mono = time.monotonic()
        raw_prev = getattr(self, "_raw_exit_wall", None)
        if raw_prev is not None:
            step_back = (raw_prev - m1).total_seconds()
            if step_back > live_first.CLOCK_STEP_BACK_CRIT_S:
                self.log.critical(
                    "%s: wall clock stepped backwards by %.3fs in exits() (prev=%s now=%s); "
                    "clamping to monotonic UTC watermark so exits and liquidations never freeze",
                    self.LOG_NAME, step_back, raw_prev.isoformat(), m1.isoformat(),
                )
        self._raw_exit_wall = m1
        if self._last_exit_wall is not None:
            if m1 < self._last_exit_wall:
                base_mono = self._last_exit_mono if self._last_exit_mono is not None else mono
                dt_mono = max(0.0, mono - base_mono)
                step_min = math.floor(dt_mono / 60.0) * 60.0
                if step_min >= 60.0:
                    eff = self._last_exit_wall + timedelta(seconds=step_min)
                    self._last_exit_wall = eff
                    self._last_exit_mono = base_mono + step_min
                    return eff
                return self._last_exit_wall
            if m1 > self._last_exit_wall:
                self._last_exit_wall = m1
                self._last_exit_mono = mono
                return m1
            return m1
        self._last_exit_wall = m1
        self._last_exit_mono = mono
        return m1

    def exits(self, conn, *, m1: datetime, run_id: str, beat_id: int | None = None) -> dict:
        """The sales due at minute ``m1``, sent once per minute: by the live clock at the boundary (agent/live_first.py),
        or by ``minute`` when the clock has not. A position past ``DEAD_BAG_S`` is left to ``after`` only once it is
        genuinely unsellable (``_is_unsellable``); otherwise it keeps retrying at forced slippage."""
        n_exit = n_liq = 0
        with self.exit_lock:
            m1 = self._monotonic_exit_m1(m1)
            batch = self._active_batch()
            eff_through = self.exits_through
            if batch is not None and batch.get("exits_through") is not None:
                if eff_through is None or batch["exits_through"] > eff_through:
                    eff_through = batch["exits_through"]
            if eff_through is not None and m1 <= eff_through:
                return {"exited": 0, "liquidated": 0}
            if batch is None:
                self.exits_through = m1
            else:
                batch["exits_through"] = m1
            n_before = len(batch["reqs"]) if batch is not None else 0
            inflight = self._pending_tokens(); liquidate = self._liquidate(conn)
            for p in ledger.open_positions(conn, self.book):
                if self._key(p["mint"]) in inflight:
                    continue
                held, H = self._held(p, m1)
                if held >= H and (held < H + DEAD_BAG_S or not self._is_unsellable(conn, p)):
                    overdue = held >= H + OVERDUE_S
                    did = self._decision(conn, m1, run_id, beat_id, p, f"held {held / 60:.0f} min" + (" (retrying)" if overdue else ""), False)
                    n_exit += self._sell(conn, p, did, config.SLIPPAGE_FORCED_BPS if overdue else config.SLIPPAGE_EXIT_BPS)
                elif liquidate and held < H:         # the kill switch stops holding, not only entering
                    did = self._decision(conn, m1, run_id, beat_id, p, "kill switch: liquidating", True)
                    n_liq += self._sell(conn, p, did, config.SLIPPAGE_FORCED_BPS, "liquidation")
            if batch is not None:
                n_after = len(batch["reqs"])
                def _commit_exits(ts=m1):
                    with self.exit_lock:
                        if self.exits_through is None or ts > self.exits_through:
                            self.exits_through = ts
                batch["after_flush"].append((n_before, n_after, _commit_exits))
        if n_liq:
            record_event("error", self.SOURCE, f"kill switch: liquidating {n_liq} open {self.WHAT} position(s)", {"positions": n_liq})
        return {"exited": n_exit, "liquidated": n_liq}

    def take_profits(self, conn, *, m1: datetime, prices: dict, run_id: str | None, beat_id: int | None = None) -> int:
        """The positions whose minute ``m1`` closed at their take-profit line (``prices``: the minute's closes), sold at the
        exit slippage as 'take_profit' exits; how many went out. A position due by its hold is the clock's to sell, one in
        flight the queue's."""
        n = 0
        with self.exit_lock:
            inflight = self._pending_tokens()
            for p in ledger.open_positions(conn, self.book):
                px = prices.get(p["mint"])
                if self._key(p["mint"]) in inflight or not at_take_profit(p, px):
                    continue
                held, H = self._held(p, m1)
                if held >= H:
                    continue
                did = self._decision(conn, m1, run_id, beat_id, p, f"took profit: {px / float(p['entry_price']) - 1:+.0%} over its entry (its ×{float(p['take_profit_x']):g} line)", False)
                n += self._sell(conn, p, did, config.SLIPPAGE_EXIT_BPS, "take_profit")
        return n

    def stop_losses(self, conn, *, m1: datetime, prices: dict, run_id: str | None, beat_id: int | None = None) -> int:
        """The positions whose minute ``m1`` closed at or below their ``stop_loss_frac`` line (``prices``: the minute's closes),
        sold at forced exit slippage as 'stop_loss' exits; how many went out. A position due by its hold is the clock's to
        sell, one in flight the queue's."""
        n = 0
        with self.exit_lock:
            inflight = self._pending_tokens()
            for p in ledger.open_positions(conn, self.book):
                px = prices.get(p["mint"])
                if self._key(p["mint"]) in inflight or not at_stop_loss(p, px):
                    continue
                held, H = self._held(p, m1)
                if held >= H:
                    continue
                did = self._decision(conn, m1, run_id, beat_id, p, f"stop loss: {px / float(p['entry_price']) - 1:+.0%} from its entry (its -{float(p['stop_loss_frac']):.0%} stop)", True)
                n += self._sell(conn, p, did, config.SLIPPAGE_FORCED_BPS, "stop_loss")
        return n

    def _prune_sale_waits(self, now_mono: float | None = None) -> None:
        now_mono = time.monotonic() if now_mono is None else now_mono
        with self.sale_waits_lock:
            for k in [k for k, v in self.sale_waits.items() if len(v) >= 3 and now_mono - v[2] >= SALE_WAIT_MAX_S]:
                self.sale_waits.pop(k, None)

    def sell_now(self, conn, position_id: int) -> int:
        """The operator's Sell Now (the console's open positions, agent/live_first.sell_now): one open position of this book
        sold at once, at the exit's slippage stepping up to the forced one, and booked by the queue like any exit, as a
        forced 'operator' exit (the live-vs-paper gap and the fly's fill pathway leave it out). Its decision id; ValueError
        with the reason when nothing was sent (the caller's transaction then rolls its decision back)."""
        self._prune_sale_waits()
        with self.exit_lock:                     # the clock's boundary sales check the same in-flight set: one sale per position
            p = next((p for p in ledger.open_positions(conn, self.book) if int(p["id"]) == int(position_id)), None)
            if p is None:
                raise ValueError("this position is no longer open")
            if self._key(p["mint"]) in self._pending_tokens():
                raise ValueError("an order of this token is already queued or in flight")
            did = self._decision(conn, datetime.now(timezone.utc), None, None, p, "sold now by the operator", True)
            with self.sale_waits_lock:
                self.sale_waits[did] = [threading.Event(), None, time.monotonic()]
            if not self._sell(conn, p, did, config.SLIPPAGE_EXIT_BPS, "operator"):
                with self.sale_waits_lock:
                    self.sale_waits.pop(did, None)
                raise ValueError("an order of this token is already queued or in flight")
        return did

    def sale_result(self, did: int, timeout: float):
        """The queue's result of a ``sell_now`` sale once booked, waiting at most ``timeout`` s (None: not yet)."""
        with self.sale_waits_lock:
            w = self.sale_waits.get(did)
        if w is None:
            return None
        try:
            w[0].wait(timeout)
            return w[1]
        finally:
            with self.sale_waits_lock:
                self.sale_waits.pop(did, None)

    def _minute(self, ctx, *, run_id: str, beat_id: int, entries: list, rebuy: dict | None, line: float, table: list | None) -> dict:
        """The minute's entries, sent the moment the fly has decided (agent/fly_session.FlyBook.on_minute): the queue's
        results first (a failed buy is kept for another try), the minute's sales if the clock has not sent them, then the
        retries and the paper entries. A retry goes out only where this minute would buy its token again (``rebuy``,
        agent/paper_trading.plan_minute), on this minute's score and against this minute's price, never its decision's.
        The wallet is read only when there is something to buy; the wealth mark waits for ``idle``. ``line`` / ``table``:
        the fly's line and sizing table, for an entry that carries none of its own."""
        conn, m1 = ctx.conn, ctx.m1
        drained = self.orders.drain()
        for r in drained:
            if not r.ok:
                self.log.warning("%s %s %s failed: %s", self.LOG_NAME, self._side(r.request), self._token(r.request), r.error)
            self._settled(conn, ctx, run_id, beat_id, r)
        ex = self.exits(conn, m1=m1, run_id=run_id, beat_id=beat_id)
        # a token whose only order is its sale is not held: a buy queues behind the sale (paper sold and bought it again)
        opens = ledger.open_positions(conn, self.book); inflight = self._pending_tokens(); selling = self._selling_tokens()
        check_mints = list({e["mint"] for e in entries} | {f["e"]["mint"] for f in self.failed.values()})
        unsettled_buys = self._unsettled_buy_mints(conn, check_mints, m1) if check_mints else set()
        held_mints = {self._key(p["mint"]) for p in opens if self._key(p["mint"]) not in selling} | (inflight - selling) | unsettled_buys
        c = rails.load_circuit(conn, self.market.circuit_id)
        blocked = "kill switch" if c.kill_switch else "circuit tripped" if rails.breaker_blocks(c) else "paused" if c.entries_paused else None
        n_enter = n_retry = n_add = n_catchup = 0; skipped = []
        pending_popped_failed: set[int] = set()
        retry_mints = {self._key(f["e"]["mint"]) for f in self.failed.values()}
        entry_mints = {self._key(e["mint"]) for e in entries}
        def _cur_lag() -> float:
            return ctx.current_lag_s() if hasattr(ctx, "current_lag_s") else ctx.lag_s

        stale = _cur_lag() > config.ENTRY_MAX_LAG_S
        catchups = [] if (blocked or stale or not rebuy) else [
            (m, v) for m, v in rebuy.items()
            if "ref_price" in v and v.get("info") is not None and v.get("paper_entry_id") is not None
            and self._key(m) not in held_mints and self._key(m) not in retry_mints and self._key(m) not in entry_mints
        ]
        if catchups:
            catchups = self._eligible_catchups(conn, m1, catchups)
        if self.failed or entries or catchups:
            rot = regime.rotator_for(ctx, self.book)
            bankroll, cash = self._funds(conn, ctx, opens, m1)
            budget = live_first.begin_tick_reserve(self.market.chain, ctx.m1_epoch, cash, self.market.gas_reserve())
            # Recompute lag right before submitting live entries in case drain/exits/_funds spent seconds.
            stale = _cur_lag() > config.ENTRY_MAX_LAG_S
            for did, f in list(self.failed.items()):     # failed entries first (older decisions), each against every rail again
                e = f["e"]; mint = self._key(e["mint"]); over = self._retry_over(conn, ctx, did, f)
                if over:
                    pending_popped_failed.add(did)
                    batch = self._active_batch()
                    if batch is None:
                        self.failed.pop(did, None)
                    else:
                        n_cur = len(batch["reqs"])
                        batch["after_flush"].append((n_cur, n_cur, lambda d=did: self.failed.pop(d, None)))
                    skipped.append((mint, "retries exhausted"))
                    self._blocked(conn, ctx, run_id, beat_id, e, "retries exhausted", f"{over}; last error: {(f.get('error') or '')[:200]}", tries=f["tries"]); continue
                v = (rebuy or {}).get(e["mint"]) or {"why": "not scored this minute"}       # this minute's verdict on buying it again
                e = {**e, **{k: v[k] for k in ("score", "threshold", "table", "ref_price", "size_margin", "correctness") if k in v}}   # its score and price now, not its decision's
                rot_mult = rot.multiplier(e.get("strategy")) if rot is not None else 1.0
                rot_rail = "rotator_paused" if rot_mult <= 0.0 else None
                rot_detail = {"rotator_mult": rot_mult} if rot is not None else {}
                route = self._route(conn, e)
                stale = _cur_lag() > config.ENTRY_MAX_LAG_S
                rail = (blocked or ("stale minute" if stale else None) or ("held" if mint in held_mints else None) or (None if "ref_price" in v else "no longer a buy")
                        or ("base mark stale" if self._base_stale(conn, route) else None) or rot_rail)
                size, why = (0.0, "") if rail else self._size(e, line, table, bankroll, budget.remaining_cash, ctx.resqs.get(e["mint"]) or e["info"]["resq"], rotator_mult=rot_mult)
                if rail or size <= 0 or not budget.can_approve(size):
                    why = rot.pause_reason(e.get("strategy")) if rail == "rotator_paused" else (v["why"] if rail == "no longer a buy" else rail or (why or "gas reserve"))
                    skipped.append((mint, why)); self._blocked(conn, ctx, run_id, beat_id, e, rail or "sizing", f"retry not sent: {why}", size, retry=True, **rot_detail); continue
                next_sent = {**f, "e": e, "tries": f["tries"] + 1}
                def _commit_retry(d=did, val=next_sent):
                    self.failed.pop(d, None)
                    self.sent[d] = val
                if self._submit_buy(e, size, route, retry=f["tries"], on_commit=_commit_retry):
                    budget.approve(size)
                    pending_popped_failed.add(did)
                    n_enter += 1; n_retry += 1; held_mints.add(mint)
            for e in entries:
                mint = self._key(e["mint"])
                rot_mult = rot.multiplier(e.get("strategy")) if rot is not None else 1.0
                rot_rail = "rotator_paused" if rot_mult <= 0.0 else None
                rot_detail = {"rotator_mult": rot_mult} if rot is not None else {}
                stale = _cur_lag() > config.ENTRY_MAX_LAG_S
                if stale and not blocked:
                    skipped.append((mint, "stale minute")); self._blocked(conn, ctx, run_id, beat_id, e, "stale minute", "lag exceeded ENTRY_MAX_LAG_S before submit"); continue
                if e.get("of_entry") is not None:            # a paper re-pick add: into the wallet's position of the same entry decision
                    p = next((q for q in opens if self._key(q["mint"]) == mint), None)
                    route = self._route(conn, e)
                    rail = blocked or ("add: no such position" if p is None or p.get("entry_decision_id") != e["of_entry"] else None) \
                        or ("held" if (mint in inflight or mint in unsettled_buys) else None) or ("v4 paper only" if self._v4_refused(e) else None) \
                        or ("base mark stale" if self._base_stale(conn, route) else None) or rot_rail
                    size, why = (0.0, "") if rail else self._size(e, line, table, bankroll, budget.remaining_cash, e["info"]["resq"], **self._stake(e), held_cost=float(p["cost_sol"]), rotator_mult=rot_mult)
                    if rail or size <= 0 or not budget.can_approve(size):
                        why = rot.pause_reason(e.get("strategy")) if rail == "rotator_paused" else (self._stale_why(route) if rail == "base mark stale" else ADD_WHY.get(rail, rail or (why or "gas reserve")))
                        skipped.append((mint, rail or why)); self._blocked(conn, ctx, run_id, beat_id, e, rail or "sizing", why, size, add=True, **rot_detail); continue
                    add_sent = {"e": e, "ts": m1, "tries": 1, "mono_ts": time.monotonic()}
                    if self._submit_buy(e, size, route, on_commit=lambda d=e["decision_id"], val=add_sent: self.sent.__setitem__(d, val)):
                        budget.approve(size)
                        n_add += 1
                        self._targeted(conn, e)
                    else:
                        skipped.append((mint, "held")); self._blocked(conn, ctx, run_id, beat_id, e, "held", HELD, size, add=True, **rot_detail)
                    continue
                if mint in held_mints:
                    skipped.append((mint, "held")); self._blocked(conn, ctx, run_id, beat_id, e, "held", "the wallet holds this token or has an order of it queued"); continue
                if self._v4_refused(e):
                    skipped.append((mint, "v4 paper only")); self._blocked(conn, ctx, run_id, beat_id, e, "v4 paper only", ADD_WHY["v4 paper only"]); continue
                route = self._route(conn, e)
                if self._base_stale(conn, route):
                    skipped.append((mint, "base mark stale")); self._blocked(conn, ctx, run_id, beat_id, e, "base mark stale", self._stale_why(route)); continue
                if rot_rail and not blocked:
                    why = rot.pause_reason(e.get("strategy"))
                    skipped.append((mint, why)); self._blocked(conn, ctx, run_id, beat_id, e, rot_rail, why, 0.0, **rot_detail); continue
                size, why = self._size(e, line, table, bankroll, budget.remaining_cash, e["info"]["resq"], **self._stake(e), rotator_mult=rot_mult)
                if blocked or size <= 0 or not budget.can_approve(size):
                    skipped.append((mint, blocked or (why or "gas reserve"))); self._blocked(conn, ctx, run_id, beat_id, e, blocked or "sizing", why or "gas reserve", size, **rot_detail); continue
                ent_sent = {"e": e, "ts": m1, "tries": 1, "mono_ts": time.monotonic()}
                if self._submit_buy(e, size, route, on_commit=lambda d=e["decision_id"], val=ent_sent: self.sent.__setitem__(d, val)):
                    budget.approve(size)
                    n_enter += 1; held_mints.add(mint)
                    self._targeted(conn, e)
                else:
                    skipped.append((mint, "held")); self._blocked(conn, ctx, run_id, beat_id, e, "held", HELD, size, **rot_detail)
            for m, v in catchups:                        # missed-entry catch-up: fresh buy on a paper position the wallet never filled
                if _cur_lag() > config.ENTRY_MAX_LAG_S:
                    break
                mint = self._key(m)
                if mint in held_mints:
                    continue
                rot_mult = rot.multiplier(v.get("strategy")) if rot is not None else 1.0
                if rot_mult <= 0.0:
                    continue
                info = v["info"]; paper_did = int(v["paper_entry_id"]); hold_s = v.get("hold_s")
                if hold_s is None and self.H is not None:
                    hold_s = self.H
                e = {"mint": m, "score": float(v["score"]), "threshold": float(v.get("threshold", line)), "table": v.get("table"),
                     "info": info, "ref_price": v["ref_price"], "hold_s": hold_s, "strategy": v.get("strategy"),
                     "take_profit_x": v.get("take_profit_x"), "tp_base_x": v.get("tp_base_x"),
                     "stop_loss_frac": v.get("stop_loss_frac"),
                     "catchup_of": paper_did, "paper_book": v.get("paper_book"), "live_only": True,
                     **{k: v[k] for k in ("size_margin", "correctness", "stake_x") if k in v},
                     **({"rotator_mult": rot_mult} if rot is not None else {})}
                if self._v4_refused(e):
                    continue
                route = self._route(conn, e)
                if self._base_stale(conn, route):
                    continue
                size, why = self._size(e, line, table, bankroll, budget.remaining_cash, ctx.resqs.get(m) or info["resq"], **self._stake(e), rotator_mult=rot_mult)
                if size <= 0 or not budget.can_approve(size):
                    continue
                did_cu = self._catchup_decision(conn, m1, run_id, beat_id, e, size, why)
                e["decision_id"] = did_cu
                cu_sent = {"e": e, "ts": m1, "tries": 1, "mono_ts": time.monotonic()}
                if self._submit_buy(e, size, route, on_commit=lambda d=did_cu, val=cu_sent: self.sent.__setitem__(d, val)):
                    budget.approve(size)
                    n_enter += 1; n_catchup += 1; held_mints.add(mint)
                else:
                    conn.execute("UPDATE decisions SET kind = 'blocked', rail = 'held', reason = %s WHERE id = %s", (HELD, did_cu))
                    skipped.append((mint, "held"))
        batch = self._active_batch()
        if batch is None:
            self.due_mark = self.mark_ctx = (ctx, beat_id)
        else:
            def _commit_mark(c=ctx, b=beat_id):
                self.due_mark = self.mark_ctx = (c, b)
            batch["after_flush"].append((0, 0, _commit_mark))
        return {"stage": "trading live", self.WALLET: getattr(self, self.WALLET), "entered": n_enter, "retried": n_retry, "added": n_add, "catchups": n_catchup,
                "exited": ex["exited"], "liquidated": ex["liquidated"], "in_flight": len(inflight), "blocked": blocked, "skipped": skipped[:10],
                "failed_orders": sum(1 for r in drained if not r.ok), "awaiting_retry": len(set(self.failed) - pending_popped_failed)}

    def gap(self, conn, days: int | None = None) -> dict:
        """Live vs the active live-seat paper book (``handover.active_paper_book(conn, self.market.chain)``:
        selector book when selector holds the seat, fly book when fly holds the seat); pauses entries on this
        market's circuit when live trails by more than ``GAP_MAX`` per trade."""
        ch = self.market.chain
        mod = sys.modules.get(type(self).__module__)
        trades = getattr(mod, "GAP_TRADES", GAP_TRADES)
        gap_max = getattr(mod, "GAP_MAX", GAP_MAX)
        reconciled = ch != "sol"
        tag_circuit = ch != "sol"
        mirror_arg = self.mirror_book if self.market.selector_book == self.market.fly_book else None
        res = gap(
            conn, live=self.book, mirror=mirror_arg, chain=ch, days=days,
            circuit=self.market.circuit_id, source=self.SOURCE,
            trades=trades, gap_max=gap_max,
            reconciled=reconciled, tag_circuit=tag_circuit,
        )
        if res["trades"] == 0 and res.get("mirror") != self.mirror_book:
            fb = gap(
                conn, live=self.book, mirror=self.mirror_book, chain=ch, days=days,
                circuit=self.market.circuit_id, source=self.SOURCE,
                trades=trades, gap_max=gap_max,
                reconciled=reconciled, tag_circuit=tag_circuit,
            )
            if fb["trades"] > 0:
                return fb
        return res

    def after(self, conn, ctx, *, run_id: str, beat_id: int) -> dict:
        """The minute's bookkeeping, once every chain's live orders are out: dead-bags written off, the gap monitor."""
        n_dead = 0; inflight = self.orders.pending()
        for p in ledger.open_positions(conn, self.book):
            held, H = self._held(p, ctx.m1)
            if held < H + DEAD_BAG_S or self._key(p["mint"]) in inflight or not self._is_unsellable(conn, p):
                continue
            did = self._decision(conn, ctx.m1, run_id, beat_id, p, f"dead-bag: unsold {held / 3600:.1f} h after entry", True)
            ledger.close_position(conn, position_id=int(p["id"]), exit_price=0.0, proceeds_sol=0.0, fees_sol=0.0, decision_id=did, forced_kind="dead_bag", ts=ctx.m1)
            record_event("warning", self.SOURCE, f"dead-bag: {p['mint']} could not be sold; written off, its tokens are swept hourly", self._dead_bag_detail(p))
            n_dead += 1
        return {"dead_bags": n_dead, "gap": self.gap(conn), "wealth": (self.last_mark or {}).get("wealth"), "last_mark": self.last_mark}

    def _mark_when_idle(self, now: float) -> None:
        """``idle``'s first step: the waiting wealth mark once the queue has nothing queued or in flight, not just before a
        boundary; then the console is told."""
        if self.due_mark is not None and live_first.may_mark(now) and not self.orders.pending() and self.mark_due() is not None:
            live_first.changed()

    def _after_order(self, res) -> None:
        """In the queue's thread, once an order is booked: the live stats come before anything else. With no order waiting
        (none ever waits for this) and not just before a boundary, the latest minute is marked again on the wallet as it
        now stands; then the console is told (live_first.changed)."""
        if not self.orders.pending() and live_first.may_mark():
            try:
                self.mark_due(force=True)
            except Exception:
                self.log.warning("%s mark after an %s failed", self.LOG_NAME, self.ORDER, exc_info=True)
        live_first.changed()
        self._prune_sale_waits()
        with self.sale_waits_lock:
            w = self.sale_waits.get(res.request.decision_id) if res is not None else None
        if w is not None:                        # an operator's Sell Now waiting for this sale (``sell_now``)
            w[1] = res; w[0].set()

    def _prepare_wealth(self, ctx):
        """Optional pre-transaction hook executed by ``mark_due()`` before opening a Postgres transaction or acquiring
        row locks on open ``positions``. Return ``_MARK_SKIP`` to skip the mark without opening a DB transaction."""
        return None

    def mark_due(self, conn=None, force: bool = False) -> dict | None:
        """The waiting minute's wealth mark (the chain's ``_wealth`` at the minute's prices) and the kill switch on the
        book's peak. ``force``: the latest minute again, marked or not (an order moved the wallet). None when an order was
        between its fill and its booking or the balance could not be read: that minute goes unmarked."""
        pending = self.due_mark if self.due_mark is not None else (self.mark_ctx if force else None)
        if pending is None:
            return None
        with self.mark_lock:
            pending = self.due_mark if self.due_mark is not None else (self.mark_ctx if force else None)
            if pending is None:
                return None
            prepared = self._prepare_wealth(pending[0]) if conn is None else None
            if prepared is _MARK_SKIP:
                self.due_mark = None
                return None
            self._prepared_wealth = prepared
            try:
                if conn is None:
                    with transaction() as c:
                        return self._mark_minute(c, *pending)
                return self._mark_minute(conn, *pending)
            finally:
                self._prepared_wealth = None

    def _mark_minute(self, conn, ctx, beat_id: int) -> dict | None:
        ctx = copy.copy(ctx); ctx.conn = conn; m1 = ctx.m1         # the minute's prices, read on this transaction
        ledger.mark_positions(conn, self.book, ctx.prices, {}, m1)
        w = self._wealth(conn, ctx); self.due_mark = None
        if w is None:
            return None
        rebase = rails.kill_rebase_at(conn, self.market.circuit_id)
        pk = conn.execute("SELECT max(wealth) AS pk FROM wealth_marks WHERE book = %s AND (%s::timestamptz IS NULL OR ts > %s)", (self.book, rebase, rebase)).fetchone()
        pk_raw = float(pk["pk"] or 0.0) if pk else 0.0
        pk_val = pk_raw if math.isfinite(pk_raw) else 0.0
        wealth_val = float(w["wealth"])
        if not math.isfinite(wealth_val):
            self.log.error("%s: non-finite wealth (%r) at mark %s; pausing entries", self.LOG_NAME, w["wealth"], m1.isoformat())
            self._drawdown(conn, m1, w, pk_val, rebase)
            return None
        peak = max(pk_val, wealth_val)
        ledger.record_wealth_mark(
            conn, beat_id=beat_id, book=self.book, ts=m1,
            sol_free=w["native"], positions_value=w["value"], exit_cost=w["exit_cost"],
            wealth=wealth_val, peak=peak, drawdown=(1.0 - wealth_val / peak) if peak > 0 else 0.0,
            exposure=w["exposure"], n_open=w["n_open"], upsert=True,
        )
        killed = self._drawdown(conn, m1, w, peak, rebase)
        setattr(self, self.WALLET, w["native"])
        self.last_mark = {"minute": m1.isoformat(), "wealth": w["wealth"], self.WALLET: w["native"], "killed": bool(killed)}
        return self.last_mark
