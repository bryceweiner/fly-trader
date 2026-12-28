"""Live money first and fast over paper, always (CLAUDE.md): when the live books' work runs.

- ``LiveClock``: the live chains' sales due at a minute boundary go out the moment it passes, from a thread of their own
  (``runner-live-clock``), every chain's side by side, started with the runner -- before its books load and the engine
  warms up, so a restart never holds a sale back -- and at once for the minute it starts in (a restart may have
  straddled a boundary).
- ``chain_take_profits``: a live position's take-profit sale depends on its minute's close alone, so it goes out the
  moment the engine reads the minute, before the minute's features and the fly's scores (agent/minute_engine.live_phase).
- ``crash_sale``: a held Solana coin 25 % under its 5-minute high (agent/crash_exit.py) is sold the moment the stream
  sees the price, from the crash watcher's thread, not at a minute.
- Anything that can run beside a live order does: the engine wakes the moment a stream writes a minute
  (``minute_published``), each chain's wallet balance is read while its minute's features and scores are computed
  (``prefetch``), and the chains' live phases run at once (agent/minute_engine.run_ready).
- One live mirror per chain per process (``mirror``): made by whichever comes first, the clock at a boundary or the
  fly's first live minute, and stopped by the runner when it stops (``stop_mirrors``), never by a book.
- The engine runs every chain's newest minute for its live books first (the fly scores, its paper book plans, the
  wallet's entries go out, committed at once), and only then any book's paper trades, learning and bookkeeping
  (agent/minute_engine.main).
- ``may_mark``: a wealth mark reads the wallet under the worker's lock, so it is taken between minutes once no order is
  queued or in flight, and never within ``MARK_QUIET_S`` of a boundary, when the clock's sales go out.
- ``mid_minute``: slow wallet bookkeeping (dead-bag sweeps, the RH reconcile) runs mid-minute, after the minute's
  entries and done before the next boundary's sales.
- The live stats follow the live orders, before anything else: once an order is booked and none waits, its mirror marks
  the wallet at once and ``changed`` tells every listener (the console pushes its panels then, not at its next poll).
"""
from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone

from .. import config, markets
from ..db.apilog import record_event
from ..db.connection import transaction

log = logging.getLogger(__name__)
MARK_QUIET_S = 3.0            # no wallet read for a mark this close to a minute boundary: the clock's sales must not wait for it
MID_MINUTE = (20.0, 40.0)     # seconds into a minute when slow wallet bookkeeping may start
BALANCE_PREFETCH_TIMEOUT_S = 10.0
_MIRRORS: dict[str, object] = {}
_MIRRORS_LOCK = threading.Lock()
_LISTENERS: list = []
_PUB_COND = threading.Condition()
_PUB_SEQ = 0
_CONSUMED_SEQ = 0
_PREFETCH = ThreadPoolExecutor(max_workers=max(3, len(markets.MARKETS)), thread_name_prefix="runner-prefetch")   # one worker per market minimum
_CLOCK = ThreadPoolExecutor(max_workers=max(4, len(markets.MARKETS)), thread_name_prefix="runner-live-clock")    # every chain's boundary sales at once


def published_seq() -> int:
    """Monotonic sequence number incremented on every ``minute_published()`` (prevents lost wakeups)."""
    with _PUB_COND:
        return _PUB_SEQ


def minute_published() -> None:
    """A chain's stream has written a minute (ingest/pumpstream.py, rh/minutes.py): the engine's loop wakes at once."""
    global _PUB_SEQ
    with _PUB_COND:
        _PUB_SEQ += 1
        _PUB_COND.notify_all()


def wait_published(timeout: float, last_seq: int | None = None) -> int:
    """The engine's loop between polls: returns immediately if a publish arrived since ``last_seq`` (or since the
    previous unsequenced wait), else after ``timeout``."""
    global _CONSUMED_SEQ
    with _PUB_COND:
        target = _CONSUMED_SEQ if last_seq is None else last_seq
        if _PUB_SEQ == target:
            _PUB_COND.wait(timeout)
        _CONSUMED_SEQ = _PUB_SEQ
        return _PUB_SEQ


def prefetch(chain: str, live: bool, m1_epoch: float) -> None:
    """At a live minute's start, the chain's wallet balance read starts on its own thread, beside the minute's features
    and the fly's scoring; the mirror sizes the minute's entries on it (``take_balance``)."""
    m = _MIRRORS.get(chain)
    if m is None or not live or not hasattr(m, "read_balance") or signing_refused(chain):
        return
    m.balance_ahead = (m1_epoch, _PREFETCH.submit(m.read_balance))


def take_balance(m, m1_epoch: float, timeout: float = BALANCE_PREFETCH_TIMEOUT_S):
    """The balance ``prefetch`` started for this minute (bounded wait; falls back to direct read on timeout), else read now."""
    ahead, m.balance_ahead = getattr(m, "balance_ahead", None), None
    if ahead is not None and ahead[0] == m1_epoch:
        fut = ahead[1]
        try:
            return fut.result(timeout=timeout)
        except FuturesTimeoutError:
            fut.cancel()
            log.warning("balance prefetch timed out after %.1fs; reading balance directly", timeout)
    return m.read_balance()


def may_mark(now: float | None = None) -> bool:
    now = time.time() if now is None else now
    return now % 60.0 < 60.0 - MARK_QUIET_S


def mid_minute(now: float | None = None) -> bool:
    now = time.time() if now is None else now
    return MID_MINUTE[0] <= now % 60.0 < MID_MINUTE[1]


def on_change(fn) -> None:
    """``fn()`` runs after every live order booked and every live wealth mark (from the thread that did it)."""
    _LISTENERS.append(fn)


def off_change(fn) -> None:
    if fn in _LISTENERS:
        _LISTENERS.remove(fn)


def changed() -> None:
    for fn in list(_LISTENERS):
        try:
            fn()
        except Exception:
            log.debug("a live change listener failed", exc_info=True)


def signing_refused(chain: str) -> str | None:
    """Why the chain's wallet may not sign now (None: it may)."""
    if chain == "rh_spot":
        missing = config.rh_spot_live_prerequisites_missing()
        return ", ".join(missing) if missing else None
    if chain != "sol":
        from .. import evm
        missing = evm.spec_for(chain).live_prerequisites_missing()
        return ", ".join(missing) if missing else None
    from ..chain.cluster_guard import signing_allowed
    return None if signing_allowed() else "signing is not allowed (LIVE_ENABLED=1 and the live prerequisites)"


def trades_live(conn, chain: str, live: bool) -> bool:
    """The chain's wallet trades: the runner may sign (``live``), and the chain's fly holds the seat or
    LIVE_WITHOUT_HANDOVER says live money trades whoever holds it (the signing gates still apply).
    For ``rh_spot``, already-open positions must always exit even if the live toggle is off; ``RhSpotLiveMirror``
    enforces ``mr_1h.can_trade_live(conn)`` strictly on entries."""
    if chain == "rh_spot":
        return bool(live) and not signing_refused("rh_spot")
    from . import handover
    return bool(live) and (config.LIVE_WITHOUT_HANDOVER or handover.state(conn, chain) is not None)


def mirror(chain: str, horizon_s: float | None = None):
    """The chain's live mirror (agent/fly_live.LiveMirror, rh/live.RhLiveMirror), one per process. ``horizon_s``: the fly's
    longest hold, the hold of a position that carries none; the fly sets it when it runs a live minute (until then such
    a position is not sold)."""
    with _MIRRORS_LOCK:
        m = _MIRRORS.get(chain)
        if m is None:
            if chain == "sol":
                from .fly_live import LiveMirror
                m = LiveMirror(horizon_s)
                record_event("info", "fly_live", "the fly trades the bot wallet", {"chain": chain})
            elif chain == "ely":
                from .. import ely
                m = ely.live_mirror(horizon_s)
                record_event("info", "ely_live", "the Elysium fly trades the HYPE wallet", {"chain": chain})
            elif chain == "rh_spot":
                from ..rh.spot_live import RhSpotLiveMirror
                m = RhSpotLiveMirror(horizon_s)
                record_event("info", "rh_spot_live", "RH Spot trades the dedicated ETH wallet", {"chain": chain})
            else:
                from ..rh.live import RhLiveMirror
                m = RhLiveMirror(horizon_s)
                record_event("info", "rh_live", "the RH fly trades the ETH wallet", {"chain": chain})
            _MIRRORS[chain] = m
        elif horizon_s is not None:
            m.H = float(horizon_s)
        return m


def mirror_of(chain: str):
    """The chain's live mirror once made, else None."""
    return _MIRRORS.get(chain)


def has_open_rh_spot(conn=None) -> bool:
    """True when ``live_rh_spot`` has any open position or unsettled ``rh_spot_txs``/``rh_spot_intents`` row.

    Fails safe to ``True`` on transient DB errors so disabling ``RH_SPOT_ENABLED`` never silently orphans live positions.
    """
    def _check(c) -> bool:
        if c.execute("SELECT 1 FROM positions WHERE book = 'live_rh_spot' AND status = 'open' LIMIT 1").fetchone():
            return True
        if c.execute("SELECT to_regclass('rh_spot_txs') AS t").fetchone()["t"] is not None:
            if c.execute("SELECT 1 FROM rh_spot_txs WHERE applied_at IS NULL AND status IN ('signed', 'sent') LIMIT 1").fetchone():
                return True
        if c.execute("SELECT to_regclass('rh_spot_intents') AS t").fetchone()["t"] is not None:
            if c.execute("SELECT 1 FROM rh_spot_intents WHERE state NOT IN ('done', 'failed', 'aborted') LIMIT 1").fetchone():
                return True
        return False

    try:
        if conn is not None:
            with conn.transaction():
                return _check(conn)
        with transaction() as c:
            return _check(c)
    except Exception:
        log.warning("has_open_rh_spot: DB check failed; assuming open RH Spot exposure to avoid orphaning positions", exc_info=True)
        return True


def chain_exits(chain: str, m1_epoch: float, live: bool, run_id: str | None = None) -> dict | None:
    """The chain's live sales due at the minute boundary ``m1_epoch``, while its wallet trades, from the chain's mirror
    (made now when the fly has not run a live minute yet: its book may still be loading). For ``rh_spot``, skips
    eagerly constructing the mirror/executor when no open position or unsettled tx/intent exists."""
    if not live or signing_refused(chain):
        return None
    with transaction() as conn:
        if not trades_live(conn, chain, live):
            return None
        if chain == "rh_spot" and mirror_of("rh_spot") is None and not has_open_rh_spot(conn):
            return None
        return mirror(chain).exits(conn, m1=datetime.fromtimestamp(m1_epoch, timezone.utc), run_id=run_id)


def chain_take_profits(chain: str, m1_epoch: float, prices: dict, live: bool, run_id: str | None = None) -> int:
    """The chain's live sales of positions whose minute closed at their take-profit line (``prices``: the minute's closes;
    its mirror's ``take_profits``), in a transaction of their own while its wallet trades; how many went out. The line is
    each position's own, set at its entry (agent/paper_trading.take_profit_x): a position bought without one is held."""
    if not live or signing_refused(chain):
        return 0
    m = mirror_of(chain)
    if m is None:
        return 0
    with transaction() as conn:
        if not trades_live(conn, chain, live):
            return 0
        return m.take_profits(conn, m1=datetime.fromtimestamp(m1_epoch, timezone.utc), prices=prices, run_id=run_id)


def chain_stop_losses(chain: str, m1_epoch: float, prices: dict, live: bool, run_id: str | None = None) -> int:
    """The chain's live sales of positions whose minute closed at or below their ``stop_loss_frac`` line (``prices``: the
    minute's closes; its mirror's ``stop_losses``), in a transaction of their own while its wallet trades; how many went out."""
    if not live or signing_refused(chain):
        return 0
    m = mirror_of(chain)
    if m is None or not hasattr(m, "stop_losses"):
        return 0
    with transaction() as conn:
        if not trades_live(conn, chain, live):
            return 0
        return m.stop_losses(conn, m1=datetime.fromtimestamp(m1_epoch, timezone.utc), prices=prices, run_id=run_id)


SELL_NOW_WAIT_S = 90.0        # how long the operator's Sell Now waits for its sale to be booked (an RH sale can take a minute)


def sell_now(chain: str, position_id: int, wait_s: float = SELL_NOW_WAIT_S) -> dict:
    """The operator's Sell Now (the console's open positions, ui/api/overview.py): the chain's mirror sells one open live
    position at once (its ``sell_now``), then this waits up to ``wait_s`` for the sale to be booked. {"booked", "realized",
    "cost", "error"} (not booked and no error: not filled yet); ValueError with the reason when nothing was sent."""
    m = mirror_of(chain)
    if m is None:
        raise ValueError("this chain's live mirror is not running in this console")
    why = signing_refused(chain)
    if why:
        raise ValueError(f"its wallet may not sign: {why}")
    with transaction() as conn:
        did = m.sell_now(conn, position_id)
    res = m.sale_result(did, wait_s)
    with transaction() as conn:
        p = conn.execute("SELECT status, realized_sol, cost_sol FROM positions WHERE id = %s", (position_id,)).fetchone()
    booked = p is not None and p["status"] == "closed"
    return {"booked": booked, "realized": float(p["realized_sol"]) if booked and p["realized_sol"] is not None else None,
            "cost": float(p["cost_sol"]) if p is not None else None,
            "error": None if booked or res is None else (res.error or "it sold only part of the position: the rest stays open")}



def crash_sale(chain: str, mint: str, why: str) -> int:
    """A coin the wallet holds crashed (agent/crash_exit.py): the chain's mirror sells it at once (its ``crash_exit``),
    from the crash watcher's own thread, not waiting for any minute. How many sales went out (0: none held, one in
    flight, or the wallet may not sign)."""
    m = mirror_of(chain)
    if m is None or signing_refused(chain):
        return 0
    with transaction() as conn:
        return m.crash_exit(conn, mint, why)

def idle_mirrors() -> None:
    """Between minutes: each mirror's bookkeeping that waits for an idle wallet (the wealth mark, sweeps, the reconcile)."""
    for chain, m in list(_MIRRORS.items()):
        try:
            m.idle()
        except Exception:
            log.exception("%s live mirror: idle bookkeeping failed", chain)


def stop_mirrors() -> None:
    """Stop every mirror (each waits for its order in flight) and forget them: a runner started again in this process
    makes new ones."""
    with _MIRRORS_LOCK:
        ms = list(_MIRRORS.items()); _MIRRORS.clear()
    for chain, m in ms:
        try:
            m.stop()
        except Exception:
            log.exception("%s live mirror failed to stop", chain)


class LiveClock:
    """Sends every live chain's sales due at each minute boundary (``chain_exits``). ``books``: the runner's list; a
    chain's live book lends its run id to the sales once it has loaded."""

    def __init__(self, books: list, chains: list[str], live: bool, stop_event: threading.Event | None = None):
        self.books, self.chains, self.live = books, list(chains), bool(live)
        self.outer, self.stop_flag = stop_event, threading.Event()
        self._inflight: set[str] = set()
        self._inflight_lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, name="runner-live-clock", daemon=True)   # routed to the runner's log

    def start(self) -> "LiveClock":
        self.thread.start()
        return self

    def stopped(self) -> bool:
        return self.stop_flag.is_set() or (self.outer is not None and self.outer.is_set())

    def _loop(self) -> None:
        self.tick(math.floor(time.time() / 60.0) * 60.0)               # the boundary a restart may have straddled
        while not self.stopped():
            nxt = math.floor(time.time() / 60.0) * 60.0 + 60.0
            while not self.stopped() and time.time() < nxt:
                # Poll in short slices so setting self.outer wakes _loop promptly instead of sleeping up to 60 s.
                self.stop_flag.wait(min(0.25, max(0.0, nxt - time.time())))
            if self.stopped():
                break
            self.tick(math.floor(time.time() / 60.0) * 60.0)        # the boundary just passed (a late wake takes the newest)

    def _run_tick(self, chain: str, m1_epoch: float) -> None:
        try:
            self._tick(chain, m1_epoch)
        finally:
            with self._inflight_lock:
                self._inflight.discard(chain)

    def tick(self, m1_epoch: float) -> None:
        """Dispatch each live chain's boundary sales non-blockingly with a per-chain in-flight guard so a slow chain
        never blocks another chain or stalls the next minute's boundary."""
        for chain in self.chains:
            with self._inflight_lock:
                if chain in self._inflight:
                    log.warning("%s: previous live-clock exit tick still in flight; skipping overlapping tick", chain)
                    continue
                self._inflight.add(chain)
            try:
                _CLOCK.submit(self._run_tick, chain, m1_epoch)
            except Exception:
                with self._inflight_lock:
                    self._inflight.discard(chain)
                raise

    def _tick(self, chain: str, m1_epoch: float) -> None:
        if chain == "rh_spot":
            run_id = next((b.run_id for b in list(self.books) if getattr(b, "name", "") == "rh_mr"), None)
        else:
            run_id = next((b.run_id for b in list(self.books) if getattr(b, "LIVE", False) and getattr(b, "chain", "sol") == chain), None)
        try:
            out = chain_exits(chain, m1_epoch, self.live, run_id)
            n = (out or {}).get("exited", 0) + (out or {}).get("liquidated", 0)
            if n:
                log.info("%s: %d live sale(s) sent at the minute boundary", chain, n)
        except Exception as e:
            log.exception("%s: live exits at the minute boundary failed", chain)
            record_event("error", "fly_live" if chain == "sol" else f"{chain}_live", f"live exits at the minute boundary failed: {type(e).__name__}: {str(e)[:160]}",
                         {"chain": chain})

    def close(self, timeout: float = 10.0) -> None:
        self.stop_flag.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout)
