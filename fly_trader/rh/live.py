"""The Robinhood Chain fly's live book (``live_rh``): the paper RH fly's minute mirrored on the bot's ETH wallet once
the fly holds the RH seat (handover_rh) and signing is allowed (config.rh_live_prerequisites_missing, rh/guard.py).

``RhLiveMirror`` — agent/live_mirror.LiveMirrorBase with Robinhood Chain's hooks (agent/fly_live.LiveMirror is Solana's),
in ETH, through rh/exec.RhExecutor, live money first (CLAUDE.md, agent/live_first.py):
- exits (``exits``: at the minute boundary from the engine's live clock — the RH stream writes a minute seconds to
  minutes after its end, and paper's exit price is that minute's close —; ``minute`` sends them when the clock has
  not): positions held their hold — from their entry decision's minute, as paper counts it — are sold (exit slippage,
  the forced ladder once ``OVERDUE_S`` late); with circuit 3's kill switch on and ``KILL_SWITCH_LIQUIDATE`` every other
  open position is sold at the forced slippage;
- take-profits (``take_profits``: the moment the engine reads a minute, before its features and the fly's scores,
  agent/live_first.chain_take_profits): a position whose minute closed at its take-profit line (set at its entry,
  agent/paper_trading.take_profit_x) is sold at the exit slippage, as a 'take_profit' exit;
- entries (``minute``: the moment the fly has decided, before any paper trade, learning or bookkeeping): the executor
  drained (one intent at a time; each booked by rh/accounting.py from measured balance deltas); this minute's paper RH
  entries, sized from the wallet (native ETH + open positions at cost as the bankroll, native − committed buys as cash,
  the RH gas reserve never spent), one position per token (a buy may queue behind the sale of the same token), never
  more than ``MAX_ENTRY_CHASE`` above its paper fill price (rh/exec.py); blocked by circuit 3 (kill switch, a trip until
  ``CIRCUIT_COOLDOWN_S`` after its last failure, paused entries) or a stale mark of the pool's base asset (a stock
  outside its trading hours); a plain v4 coin stays paper's until RH_V4_WALLET (markets.RULES 'v4_wallet'). A buy that
  failed without buying anything is sent again, re-sized, while its paper position is open, up to ``ENTRY_RETRY_MIN``
  after its decision. A paper re-pick add (``of_entry``) buys into the wallet's position of that same entry decision,
  sized with its cost, never retried; its rails in order: circuit 3, no such position, an intent in flight, plain v4,
  the base mark (rh/accounting.aborted_beside books a failed add as its own closed row). Every paper entry the wallet
  did not take is a decisions row of this book (kind 'blocked', the reason as its rail, ``of_decision`` the paper entry);
- bookkeeping (``after``: once every chain's live orders are out): ``DEAD_BAG_S`` past the hold an unsellable position
  is written off (its tokens swept hourly, what they fetch booked onto it); the gap: live trailing its paper mirror by
  more than ``GAP_MAX`` per trade pauses circuit 3's entries;
- between minutes (``idle``), never in front of an intent: the wealth mark — native + positions net of the Pons exit
  cost + base lots → ``wealth_marks`` (book live_rh), read under the wallet lock once no intent is queued or in flight
  and not just before a boundary; the kill switch on its own peak (circuit 3, ``RH_KILL_SWITCH_DRAWDOWN``); mid-minute,
  hourly, dead-bag tokens swept and base lots sold back to ETH, and every ``RECONCILE_S`` the chain reconciled with the
  books (rh/accounting.reconcile).
"""
from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timedelta, timezone

from .. import config
from ..agent import live_first, live_mirror, rails
from ..agent.live_mirror import GAP_MAX, GAP_TRADES, MARK_WAIT_S, SWEEP_S, LiveMirrorBase
from ..db.connection import transaction
from ..evm.live import RECOVER_S, has_unsettled_db, unsettled_buy_mints
from ..evm.spec import spec_for
from ..evm.wallet import chain_lock
from ..execution import ledger
from ..markets import RH, RH_CIRCUIT
from . import accounting as A
from .exec import ZERO, RhExecutor, RhRequest

log = logging.getLogger(__name__)
BOOK, MIRROR = RH.live_book, RH.fly_book
RECONCILE_S = 600.0
SWEEP_GIVE_UP = 3              # failed sweeps of a written-off token before it is left alone (0x493f2e7b, 2026-11-05: its contract
                               # reports a balance it never lets move; the sweep's approve cost gas every hour)


def pool_of(conn, pool_id: str | None) -> dict | None:
    if not pool_id:
        return None
    r = conn.execute("SELECT pool_id, token, currency0, currency1, fee, tick_spacing, hooks, quote_asset FROM rh_pools WHERE pool_id = %s", (pool_id,)).fetchone()
    return dict(r) if r else None


class RhLiveMirror(LiveMirrorBase):
    book, mirror_book, market = BOOK, MIRROR, RH
    SOURCE, WALLET, LOG_NAME, ORDER, WHAT = "rh_live", "wallet_eth", "live rh", "intent", "live RH"
    log = log

    def __init__(self, horizon_s: float | None = None, executor: RhExecutor | None = None):
        if executor is None:
            from .rpc import RhRpc
            from .wallet import RhWallet
            executor = RhExecutor(RhWallet(RhRpc()))
        self.ex = executor
        self.last_reconcile = 0.0
        self.last_recover = -math.inf
        self.last_reconciled: dict | None = None
        super().__init__(horizon_s)

    @property
    def orders(self):
        return self.ex

    @property
    def wallet(self):
        return self.ex.wallet

    @staticmethod
    def _key(mint: str) -> str:
        return mint.lower()

    @staticmethod
    def _side(req) -> str:
        return req.kind

    @staticmethod
    def _token(req) -> str:
        return req.token

    @staticmethod
    def _spent(req) -> float:
        return req.amount_in / A.WEI

    def read_balance(self) -> int:
        """The wallet's ETH (wei); started beside the minute's scoring by live_first.prefetch."""
        return int(self.wallet.balance())

    def _funds(self, conn, ctx, opens: list, m1: datetime) -> tuple[float, float]:
        """Native ETH + open positions at cost as the bankroll, native − committed buys as cash."""
        native_eth = live_first.take_balance(self, ctx.m1_epoch) / A.WEI; self.wallet_eth = native_eth
        committed = self.ex.committed_wei() / A.WEI
        return native_eth + self._at_cost(opens, m1), native_eth - committed

    def _liquidate(self, conn) -> bool:
        """Circuit 3's kill switch with ``KILL_SWITCH_LIQUIDATE``."""
        return rails.load_circuit(conn, RH_CIRCUIT).kill_switch and config.KILL_SWITCH_LIQUIDATE

    def _route(self, conn, e: dict) -> tuple:
        """(its pool's rh_pools row, the pool's quote asset, lower case; ZERO: native ETH)."""
        pool = pool_of(conn, e["info"].get("pool"))
        return pool, ((pool or {}).get("quote_asset") or ZERO).lower()

    def _base_stale(self, conn, route) -> bool:
        return A.base_mark(conn, route[1])[1]

    def _stale_why(self, route) -> str:
        return f"no fresh ETH mark of its quote {route[1]}"

    def _v4_refused(self, e: dict) -> bool:
        return e["info"].get("source") == "v4" and not RH.has("v4_wallet")

    def _unsettled_buy_mints(self, conn, mints: list[str], m1: datetime) -> set[str]:
        return unsettled_buy_mints(conn, spec_for("rh"), mints, m1)

    def _buy(self, e: dict, size: float, route, retry: int = 0) -> bool:
        pool, quote = route
        return self._submit_order(RhRequest(kind="buy", token=e["mint"].lower(), quote_asset=quote, amount_in=int(size * A.WEI), slippage_bps=config.SLIPPAGE_ENTRY_BPS,
                                            max_slippage_bps=config.MAX_SLIPPAGE_ENTRY_BPS, pool=pool, decision_id=e["decision_id"], hold_s=e.get("hold_s"),
                                            strategy=e.get("strategy"), decimals=int(e["info"].get("decimals") or 18), ref_price=e.get("ref_price"), retry=retry,
                                            add=e.get("of_entry") is not None))

    def _sell(self, conn, p: dict, did: int | None, slip: float, forced_kind: str | None = None) -> bool:
        pool = pool_of(conn, p.get("pool"))
        return self._submit_order(RhRequest(kind="sell", token=p["mint"], quote_asset=(p.get("quote_asset") or (pool or {}).get("quote_asset") or ZERO), amount_in=int(p["qty"]),
                                            slippage_bps=slip, max_slippage_bps=config.SLIPPAGE_FORCED_BPS, pool=pool, decision_id=did, position_id=int(p["id"]),
                                            forced_kind=forced_kind, decimals=int(p.get("decimals") or 18)))

    def _targeted(self, conn, e: dict) -> None:
        conn.execute("UPDATE decisions SET book_targets = array_append(COALESCE(book_targets, '{}'), %s) WHERE id = %s", (BOOK, e["decision_id"]))

    def minute(self, ctx, *, run_id: str, beat_id: int, entries: list, rebuy: dict | None = None) -> dict:
        """The minute's entries, sent the moment the fly has decided (agent/live_mirror.LiveMirrorBase._minute); an entry
        carries its own line and sizing table."""
        return self._minute(ctx, run_id=run_id, beat_id=beat_id, entries=entries, rebuy=rebuy, line=0.0, table=None)

    def after(self, conn, ctx, *, run_id: str, beat_id: int) -> dict:
        """The minute's bookkeeping (agent/live_mirror.LiveMirrorBase.after) and the latest reconcile."""
        return {**super().after(conn, ctx, run_id=run_id, beat_id=beat_id), "reconcile": self.last_reconciled}

    def _maybe_recover(self, now: float) -> None:
        if now - self.last_recover < RECOVER_S or not hasattr(self.ex, "recover"):
            return
        need = bool(self.ex.pending())
        if not need:
            try:
                need = has_unsettled_db(spec_for("rh"), getattr(self.wallet, "address", None))
            except Exception:
                log.debug("live rh unsettled DB check failed", exc_info=True)
                return
        self.last_recover = now
        if not need:
            return
        try:
            self.ex.recover()
        except Exception:
            log.warning("live rh periodic recover failed", exc_info=True)

    def idle(self) -> None:
        """Between minutes, never in front of an intent (agent/live_first.py): periodic recovery for unsettled txs,
        the waiting wealth mark once the executor has nothing queued or in flight; mid-minute, the hourly sweep and
        the reconcile every ``RECONCILE_S``."""
        now = time.time()
        self._maybe_recover(now)
        self._mark_when_idle(now)
        if not live_first.mid_minute(now) or self.ex.pending():
            return
        if now - self.last_sweep >= SWEEP_S:
            self.last_sweep = now
            with transaction() as conn:
                self.sweep(conn, datetime.now(timezone.utc))
        elif now - self.last_reconcile >= RECONCILE_S and self.wallet.lock.acquire(blocking=False):
            try:
                with chain_lock("rh"):
                    self.last_reconcile = now
                    with transaction() as conn:
                        self.last_reconciled = A.reconcile(conn, self.wallet)
            finally:
                self.wallet.lock.release()

    def _wealth(self, conn, ctx) -> dict | None:
        """rh/accounting.wealth at the minute's prices; its positions and base lots together are the marked value."""
        w = self._mark(conn, ctx, 0)
        return None if w is None else {**w, "value": w["positions"] + w["lots"]}

    def _mark(self, conn, ctx, reserved: int) -> dict | None:
        """The book's wealth (rh/accounting.wealth) with the native balance and the books read together under the wallet
        lock: the executor holds it from an intent's balance snapshot to its booking, and a balance read beside a booking
        in progress counts that trade twice or not at all. Quiet coins are valued at their last known reserve and pool fee.
        None when an intent kept the lock ``MARK_WAIT_S``."""
        if not self.wallet.lock.acquire(timeout=MARK_WAIT_S):
            return None
        try:
            try:
                native = self.wallet.balance()
            except Exception as e:
                log.warning("live rh mark skipped: the wallet balance could not be read: %s", type(e).__name__)
                return None
            return A.wealth(conn, native, reserved, ctx.prices, lambda m: ctx.resqs.get(m) or ctx.last_resq(m), ctx.fee)
        finally:
            self.wallet.lock.release()

    def sweep(self, conn, m1) -> int:
        """Sell the last week's dead-bag tokens (their proceeds are booked onto the latest dead-bag of the token,
        rh/exec.py) and every open base lot (exit legs that stopped half way, stray base). Never a token the book holds
        again (its balance is that position's), nor one whose sweep failed ``SWEEP_GIVE_UP`` times since its write-off."""
        n = 0; inflight = self.ex.pending(); held = {p["mint"].lower() for p in ledger.open_positions(conn, BOOK)}
        for r in conn.execute("""SELECT p.mint, any_value(p.pool) AS pool, any_value(p.quote_asset) AS quote_asset,
                                        (SELECT count(*) FROM rh_intents i WHERE i.kind = 'sweep' AND i.state IN ('failed', 'aborted') AND lower(i.token) = lower(p.mint)
                                           AND i.created_at > max(p.closed_at)) AS failed
                                 FROM positions p WHERE p.book = %s AND p.forced_exit_kind = 'dead_bag' AND p.closed_at > %s GROUP BY p.mint""",
                              (BOOK, m1 - timedelta(days=7))).fetchall():
            if r["mint"].lower() in held or r["mint"].lower() in inflight or r["failed"] >= SWEEP_GIVE_UP:
                continue
            amt = self.wallet.balance_of(r["mint"])
            if amt > 0:
                n += self.ex.submit(RhRequest(kind="sweep", token=r["mint"], quote_asset=r["quote_asset"] or ZERO, amount_in=amt, slippage_bps=config.SLIPPAGE_FORCED_BPS,
                                              max_slippage_bps=config.SLIPPAGE_FORCED_BPS, pool=pool_of(conn, r["pool"]), forced_kind="dead_bag_sweep"))
        for lot in A.open_lots(conn):
            if lot["asset"] == A.NATIVE or lot["asset"].lower() in inflight:
                continue
            mark, _ = A.base_mark(conn, lot["asset"])
            if mark is None or not math.isfinite(mark) or mark <= 0.0:
                log.warning("live rh sweep: skipping lot %s (%s): missing or non-finite base mark (%r)",
                            lot["id"], lot["asset"], mark)
                continue
            value = int(lot["qty_raw"]) / 10 ** A._decimals(conn, lot["asset"]) * mark
            if not math.isfinite(value):
                log.warning("live rh sweep: skipping lot %s (%s): non-finite lot value (%r)",
                            lot["id"], lot["asset"], value)
                continue
            if value < config.RH_MIN_SWEEP_ETH:
                conn.execute("UPDATE rh_base_lots SET status = 'dust', closed_at = now() WHERE id = %s", (lot["id"],)); continue
            n += self.ex.submit(RhRequest(kind="liquidate", token=lot["asset"], amount_in=int(lot["qty_raw"]), slippage_bps=config.SLIPPAGE_EXIT_BPS,
                                          max_slippage_bps=config.SLIPPAGE_FORCED_BPS, lot_id=int(lot["id"])))
        return n

    def stop(self) -> None:
        """Waits for the intent in flight (bounded, rh/exec.STOP_JOIN_S); queued intents are dropped."""
        self.ex.stop()
