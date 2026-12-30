"""Live execution for the fly once it holds the selector's seat: its decisions also trade the bot wallet (book 'live').

The paper book ``paper_fly`` keeps running as the mirror. Only after the handover and while signing is allowed
(LIVE_ENABLED=1 and the live prerequisites, chain/cluster_guard.py), and live money first (CLAUDE.md, agent/live_first.py):
- exits (``exits``: at the minute boundary from the engine's live clock, before the stream has written the minute;
  ``minute`` sends them when the clock has not): live positions held the hold — counted from their entry decision's
  minute, as paper counts it, not from the fill 10–20 s later — are sold (exit slippage, the forced ladder once
  ``OVERDUE_S`` late), retried every minute; while the kill switch is on with ``KILL_SWITCH_LIQUIDATE``,
  every other open position is sold at the forced slippage, retried until the book is flat;
- take-profits (``take_profits``: the moment the engine reads a minute, before its features and the fly's scores,
  agent/live_first.chain_take_profits): a position whose minute closed at its take-profit line (set at its entry on a
  coin bought far below its high, agent/paper_trading.take_profit_x) is sold at the exit slippage, as a 'take_profit'
  exit, tried again each minute that closes at the line;
- crash exits (``crash_exit``, agent/crash_exit.py: any moment, from the crash watcher's thread): a held coin 25 % under
  its 5-minute high is sold at once at the forced slippage, as a 'crash' exit;
- entries (``minute``: the moment the fly has decided, before any paper trade, learning or bookkeeping of the minute):
  the execution worker's results are drained (execution/worker.py books live positions from balance-verified fills);
  every paper entry of this minute is mirrored with the same score, line and certainty bands, sized from the wallet
  (SOL balance + open live positions at cost as the bankroll, the SOL balance as cash; the gas reserve is never spent —
  agent/sizing.py), one position per token (a buy may queue behind the sale of the same token: paper sold and bought it
  again this minute), never more than ``MAX_ENTRY_CHASE`` above its paper fill price, unless the kill switch, the
  circuit breaker (until ``CIRCUIT_COOLDOWN_S`` after its last failure) or paused entries block. A buy that failed
  without moving anything is sent again, re-sized, on the next minutes while its paper position is open, up to
  ``ENTRY_RETRY_MIN`` after its decision. A paper re-pick add (``of_entry``, agent/paper_trading.plan_minute) buys into the
  wallet's open position of that same entry decision, sized from the wallet with that position's cost against the caps,
  never while an order of the token is queued or in flight, never retried; the position is then held its new hold. Every
  paper entry the wallet did not take is a decisions row of this book (kind 'blocked', the reason as its rail,
  ``of_decision`` the paper entry);
- bookkeeping (``after``: once every chain's live orders are out): ``DEAD_BAG_S`` past the hold a position that could
  not be sold is written off (dead-bag: closed at 0, so it leaves wealth); the gap: over the last ``GAP_TRADES`` closed
  live trades, the mean return per trade trailing the paper mirror's same decisions by more than ``GAP_MAX`` pauses
  entries and raises an alert;
- between minutes (``idle``), never in front of an order: the wealth mark — wallet SOL + open positions net of exit cost
  + the token accounts' deposits not yet returned (a first buy's rent, ledger.deposits_held)
  → ``wealth_marks`` (book 'live'), read once the worker has nothing queued or in flight (a balance read beside a
  booking counts that trade twice or not at all) and not just before a boundary; the kill switch on its own peak;
  every ``SWEEP_S``, mid-minute, the written-off tokens are swept (what they fetch is booked onto their dead-bag); and
  mid-minute, after a sale emptied a token account and every ``CLOSE_S`` (from the start), the wallet's empty token
  accounts are closed (``close_accounts``: their rent back, booked).
Learning is unaffected: it learns from market labels and the book's outcomes, not from these orders.

What both chains do alike (exits, take-profits, Sell Now, the minute's retries, adds and entries, dead-bags, the gap,
the mark) is agent/live_mirror.LiveMirrorBase; this module is Solana's side of it: the execution worker's requests, the
wallet's SOL, the doubled buys' stake, the crash exit and the token accounts.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from .. import config
from ..chain import withdraw as sol_withdraw
from ..chain.balances import snapshot_balances
from ..db.apilog import record_event
from ..db.connection import transaction
from ..execution import ledger
from ..execution.worker import ExecRequest
from ..market.exit_cost import exit_cost_fraction
from ..markets import SOL
from . import handover, live_first, live_mirror, rails
from .live_mirror import DEAD_BAG_S, GAP_MAX, GAP_TRADES, MARK_WAIT_S, SWEEP_S, LiveMirrorBase  # noqa: F401  (DEAD_BAG_S: read as fly_live's by callers)

log = logging.getLogger(__name__)
BOOK, MIRROR = SOL.live_book, SOL.fly_book
CLOSE_S = 3600.0              # every hour (and once after a start) the wallet's empty token accounts are looked for, not only after a sale
CLOSE_GUARD_S = 5.0           # no wait on a token-account close comes this close to the next minute boundary
RECONCILE_S = 600.0           # every 10 min, mid-minute and non-blocking, compare on-chain wallet vs live ledger
RECONCILE_SOL_TOL = 0.001     # SOL gap between wallet and latest wealth_mark that triggers a visible reconcile warning
RECONCILE_KEY = "sol_reconcile"
MARK_RPC_TIMEOUT_S = 5.0      # bounded timeout for settle_closes / get_balance during live wealth marks
_MARK_RPC_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fly-live-mark")
INFRA_SELL_STATUSES = frozenset({"sign_refused", "sign_error", "unsent", "execute_error", "ordered", "quote_degraded"})
_NON_FAIL_SELL_STATUSES = frozenset({"confirmed", "unknown", "pending", "submitted", "confirming"})
_INFRA_ORDER_ERR_RE = re.compile(
    r"connecterror|connecttimeout|readtimeout|writetimeout|pooltimeout|"
    r"name resolution|temporary failure|network is unreachable|"
    r"http\s*(?:429|50[0234])|service unavailable|bad gateway|gateway timeout|"
    r"too many requests|rate limit",
    re.IGNORECASE,
)


class LiveMirror(LiveMirrorBase):
    book, mirror_book, market = BOOK, MIRROR, SOL
    SOURCE, WALLET, LOG_NAME, ORDER, WHAT = "fly_live", "wallet_sol", "live", "order", "live"
    log = log

    def __init__(self, horizon_s: float | None = None, broker=None, worker=None):
        if broker is None:
            from ..execution.broker_live import LiveBroker
            broker = LiveBroker()
        if worker is None:
            from ..execution.worker import ExecutionWorker
            worker = ExecutionWorker(broker)
        self.broker, self.worker = broker, worker
        if getattr(self.broker, "rpc", None) is not None and hasattr(self.worker, "reconcile_startup"):
            try:
                self.worker.reconcile_startup()
            except Exception:
                log.exception("live sol startup reconcile failed")
        self.last_close = -math.inf
        self.last_reconcile = -math.inf
        self.last_reconciled: dict | None = None
        self._reconcile_sig: tuple | None = None
        self._reconcile_warn_at = -math.inf
        self._infra_warn_at: dict[int, float] = {}
        self._wall_clock = live_first.MonotonicUtcClock()
        self.closer: threading.Thread | None = None   # the token-account close running (``close_accounts``)
        self._sweeper: threading.Thread | None = None
        self._reconciler: threading.Thread | None = None
        self.stopping = False
        super().__init__(horizon_s)

    @property
    def orders(self):
        return self.worker

    @staticmethod
    def _side(req) -> str:
        return req.side

    @staticmethod
    def _token(req) -> str:
        return req.mint

    @staticmethod
    def _spent(req) -> float:
        return req.size_sol

    def read_balance(self) -> int:
        """The wallet's SOL (lamports); started beside the minute's scoring by live_first.prefetch."""
        return int(self.broker.rpc.get_balance(self.broker.pubkey))

    def _funds(self, conn, ctx, opens: list, m1: datetime) -> tuple[float, float]:
        """SOL balance + open live positions at cost as the bankroll, the SOL balance less committed in-flight buys as
        cash (the gas reserve is never spent, agent/sizing.py)."""
        sol_free = live_first.take_balance(self, ctx.m1_epoch) / config.LAMPORTS_PER_SOL; self.wallet_sol = sol_free
        committed = self.worker.committed_lamports() / config.LAMPORTS_PER_SOL if hasattr(self.worker, "committed_lamports") else 0.0
        # sized on the whole book (not a dead-bag ``after`` writes off this minute), spent only from the trading wallet's own float (cash)
        return sol_free + self._at_cost(opens, m1), sol_free - committed

    def _liquidate(self, conn) -> bool:
        """The kill switch with ``KILL_SWITCH_LIQUIDATE``."""
        return rails.load_circuit(conn).kill_switch and config.KILL_SWITCH_LIQUIDATE

    def _buy(self, e: dict, size: float, route=None, retry: int = 0) -> bool:
        d = e["info"]["decimals"]
        dec = 6 if d is None else int(d)
        return self._submit_order(ExecRequest(decision_id=e["decision_id"], mint=e["mint"], pool=e["info"]["pool"], side="buy", amount_in=int(size * config.LAMPORTS_PER_SOL),
                                              slippage_bps=config.SLIPPAGE_ENTRY_BPS, max_slippage_bps=config.MAX_SLIPPAGE_ENTRY_BPS, decimals=dec,
                                              size_sol=size, hold_s=e.get("hold_s"), strategy=e.get("strategy"), ref_price=e.get("ref_price"), retry=retry,
                                              add=e.get("of_entry") is not None))

    def _sell(self, conn, p: dict, did: int | None, slip: int, forced_kind: str | None = None) -> bool:
        d = p.get("decimals")
        dec = 6 if d is None else int(d)
        return self._submit_order(ExecRequest(decision_id=did, mint=p["mint"], pool=p["pool"], side="sell", amount_in=int(p["qty"]), slippage_bps=slip,
                                              max_slippage_bps=config.SLIPPAGE_FORCED_BPS, decimals=dec, position_id=int(p["id"]),
                                              forced_kind=forced_kind))

    def _stake(self, e: dict) -> dict:
        return {"stake_x": e.get("stake_x", 1.0)}

    def _targeted(self, conn, e: dict) -> None:
        conn.execute("UPDATE decisions SET book_targets = array_append(COALESCE(book_targets, '{}'), 'live'), detail = detail || %s::jsonb WHERE id = %s",
                     (json.dumps({"live_stake_x": e["stake_x"]} if "stake_x" in e else {}), e["decision_id"]))       # which buys the go-live doubled (agent/rising_clean.py)

    def _dead_bag_detail(self, p: dict) -> dict:
        return {"position": int(p["id"]), "cost_sol": float(p["cost_sol"])}

    def _is_unsellable(self, conn, p: dict) -> bool:
        """Do not write off a healthy position as -100% ``dead_bag`` when no sell was ever attempted
        (e.g. runner was down past ``DEAD_BAG_S``) or its sells only failed due to signer/RPC/network outages."""
        rows = conn.execute(
            "SELECT status, error FROM orders WHERE book = %s AND side = 'sell' AND input_mint = %s AND ts >= %s",
            (BOOK, p["mint"], p["opened_at"]),
        ).fetchall()
        statuses = {str(r["status"]) for r in rows if r.get("status")}
        real_fail = [
            r for r in rows
            if (st := str(r.get("status") or ""))
            and st not in INFRA_SELL_STATUSES
            and st not in _NON_FAIL_SELL_STATUSES
            and not (st == "order_error" and _INFRA_ORDER_ERR_RE.search(str(r.get("error") or "")))
        ]
        if not real_fail:
            pid = int(p["id"]); now = time.monotonic()
            if now - self._infra_warn_at.get(pid, -math.inf) >= 3600.0:
                self._infra_warn_at[pid] = now
                why = (f"sells only failed with {sorted(statuses)}" if statuses
                       else "no sell attempt recorded yet")
                record_event("warning", self.SOURCE,
                             f"keeping position #{pid} ({p['mint'][:10]}) open past dead-bag cutoff: {why}",
                             {"position": pid, "mint": p["mint"], "statuses": sorted(statuses)})
            return False
        return True

    def reconcile(self, conn, snap=None, now: datetime | None = None) -> dict:
        """Read-only comparison of the live Solana wallet against ``positions`` and ``wealth_marks``. Never mutates
        positions automatically (a stale RPC read must not corrupt the ledger); writes ``ui_settings['sol_reconcile']``
        and raises a warning event whenever holdings or SOL drift beyond tolerance."""
        now = now or datetime.now(timezone.utc)
        snap = snap or snapshot_balances(self.broker.rpc, self.broker.pubkey)
        opens = ledger.open_positions(conn, BOOK)
        open_mints = {p["mint"] for p in opens}
        missing = []
        for p in opens:
            have = snap.token(p["mint"]); want = int(p["qty"])
            if have < max(1, want * 995 // 1000):
                missing.append({"position": int(p["id"]), "mint": p["mint"], "db_qty": want, "onchain_qty": have})
        recent_dead = conn.execute(
            "SELECT id, mint, qty FROM positions WHERE book = %s AND forced_exit_kind = 'dead_bag' AND closed_at > %s ORDER BY id",
            (BOOK, now - timedelta(days=30)),
        ).fetchall()
        dead_held = [{"position": int(r["id"]), "mint": r["mint"], "onchain_qty": snap.token(r["mint"])}
                     for r in recent_dead
                     if r["mint"] not in open_mints and snap.token(r["mint"]) > max(1, int(r["qty"] or 0) // 200)]
        dead_mints = {r["mint"] for r in recent_dead}
        recent_closed = conn.execute(
            """SELECT DISTINCT ON (mint) mint, qty FROM positions
               WHERE book = %s AND status = 'closed' AND COALESCE(forced_exit_kind, '') <> 'dead_bag' AND closed_at > %s
               ORDER BY mint, closed_at DESC NULLS LAST, id DESC""",
            (BOOK, now - timedelta(days=30)),
        ).fetchall()
        # Match worker.py's 0.5% close-dust threshold so tiny airdrop/rebate/rounding remainders never trigger false drift alerts.
        stray = [{"mint": r["mint"], "onchain_qty": snap.token(r["mint"])}
                 for r in recent_closed
                 if r["mint"] not in open_mints and r["mint"] not in dead_mints
                 and snap.token(r["mint"]) > max(1, int(r["qty"] or 0) // 200)]
        wm = conn.execute("SELECT ts, sol_free FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 1", (BOOK,)).fetchone()
        wallet_sol = snap.lamports / config.LAMPORTS_PER_SOL
        last_mark_sol = float(wm["sol_free"]) if wm and wm["sol_free"] is not None else None
        sol_gap = (wallet_sol - last_mark_sol) if last_mark_sol is not None else 0.0
        sol_drift = last_mark_sol is not None and abs(sol_gap) > RECONCILE_SOL_TOL
        ok = not missing and not dead_held and not stray and not sol_drift
        report = {
            "ok": ok,
            "ts": now.isoformat(),
            "wallet_sol": wallet_sol,
            "last_mark_sol": last_mark_sol,
            "last_mark_ts": wm["ts"].isoformat() if wm and wm["ts"] is not None else None,
            "sol_gap": sol_gap,
            "missing_mints": missing,
            "dead_bag_held": dead_held,
            "stray_mints": stray,
        }
        conn.execute(
            "INSERT INTO ui_settings (key, value, updated_at) VALUES (%s, %s::jsonb, now()) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (RECONCILE_KEY, json.dumps(report)),
        )
        sig = (ok, tuple(m["mint"] for m in missing), tuple(d["mint"] for d in dead_held), tuple(s["mint"] for s in stray), sol_drift)
        tnow = time.monotonic()
        if not ok and (sig != self._reconcile_sig or tnow - self._reconcile_warn_at >= 3600.0):
            self._reconcile_warn_at = tnow
            record_event("warning", self.SOURCE,
                         f"wallet reconcile drift: sol_gap={sol_gap:+.6f} SOL, missing={len(missing)}, dead_bag_held={len(dead_held)}, stray={len(stray)}",
                         report)
        self._reconcile_sig = sig
        self.last_reconciled = report
        return report

    def minute(self, ctx, *, run_id: str, beat_id: int, entries: list, line: float, table: list | None, rebuy: dict | None = None) -> dict:
        """The minute's entries, sent the moment the fly has decided (agent/live_mirror.LiveMirrorBase._minute); ``line`` and
        ``table`` size an entry that carries no line or table of its own."""
        return self._minute(ctx, run_id=run_id, beat_id=beat_id, entries=entries, rebuy=rebuy, line=line, table=table)

    def crash_exit(self, conn, mint: str, why: str) -> int:
        """``mint`` crashed (agent/crash_exit.py): its open position sold at once at the forced slippage, as a forced
        'crash' exit (paper sells it the same way: in the gap like any exit); how many went out (0: none open, or an order
        of it already queued or in flight)."""
        n = 0
        with self.exit_lock:
            if mint in self._pending_tokens():
                return 0
            for p in ledger.open_positions(conn, BOOK):
                if p["mint"] == mint:
                    did = self._decision(conn, datetime.now(timezone.utc), None, None, p, why, True)
                    n += self._sell(conn, p, did, config.SLIPPAGE_FORCED_BPS, "crash")
        return n

    def _swap_seq(self) -> tuple[int, int]:
        """Current (active, started) Solana swap counters from ``broker_live`` (detects swaps running across RPCs)."""
        from ..execution import broker_live
        with broker_live._SWAPS_LOCK:
            return int(broker_live._SWAPS["active"]), int(broker_live._SWAPS["started"])

    def _run_sweep(self) -> None:
        """Background dead-bag sweep: takes ``snapshot_balances`` OUTSIDE ``worker.busy`` and skips if any swap ran."""
        if self.stopping or self.worker.pending():
            return
        swaps_before = self._swap_seq()
        if swaps_before[0] > 0:
            return
        try:
            snap = snapshot_balances(self.broker.rpc, self.broker.pubkey)
        except Exception as e:
            log.warning("live sol sweep snapshot failed: %s: %s", type(e).__name__, e)
            return
        if self.stopping or self.worker.pending() or self._swap_seq() != swaps_before:
            log.debug("live sol sweep skipped: swap activity during balance snapshot")
            return
        if not self.worker.busy.acquire(blocking=False):
            log.debug("live sol sweep skipped: worker busy during booking")
            return
        try:
            if self.stopping or self.worker.pending() or self._swap_seq() != swaps_before:
                return
            with transaction() as conn:
                self.sweep(conn, snap, self.worker.pending(), datetime.now(timezone.utc))
        except Exception as e:
            log.warning("live sol sweep failed: %s: %s", type(e).__name__, e)
        finally:
            self.worker.busy.release()

    def _run_reconcile(self) -> None:
        """Background read-only reconcile: takes ``snapshot_balances`` OUTSIDE ``worker.busy`` and skips if any swap ran."""
        if self.stopping or self.worker.pending():
            return
        swaps_before = self._swap_seq()
        if swaps_before[0] > 0:
            return
        try:
            snap = snapshot_balances(self.broker.rpc, self.broker.pubkey)
        except Exception as e:
            log.warning("live sol reconcile snapshot failed: %s: %s", type(e).__name__, e)
            return
        if self.stopping or self.worker.pending() or self._swap_seq() != swaps_before:
            log.debug("live sol reconcile skipped: swap activity during balance snapshot")
            return
        if not self.worker.busy.acquire(blocking=False):
            log.debug("live sol reconcile skipped: worker busy during booking")
            return
        try:
            if self.stopping or self.worker.pending() or self._swap_seq() != swaps_before:
                return
            with transaction() as conn:
                self.reconcile(conn, snap=snap)
        except Exception as e:
            log.warning("live sol reconcile failed: %s: %s", type(e).__name__, e)
        finally:
            self.worker.busy.release()

    def idle(self) -> None:
        """Between minutes, never in front of an order (agent/live_first.py): the waiting wealth mark once the worker has
        nothing queued or in flight; every ``SWEEP_S``, mid-minute, the dead-bag sweep on a background thread; mid-minute,
        once a sale emptied a token account or ``CLOSE_S`` passed, the empty token accounts' close on a thread of its own
        (``close_accounts``); and every ``RECONCILE_S``, mid-minute, read-only reconciliation on a background thread
        without holding ``worker.busy`` across network RPCs."""
        wall_now = self._wall_clock.now()
        mono_now = time.monotonic()
        self._mark_when_idle(wall_now)
        if not live_first.mid_minute(wall_now) or self.worker.pending():
            return
        sweeper_alive = self._sweeper is not None and self._sweeper.is_alive()
        if mono_now - self.last_sweep >= SWEEP_S and not sweeper_alive:
            self.last_sweep = mono_now
            self._sweeper = threading.Thread(target=self._run_sweep, name="runner-sweep", daemon=True)
            self._sweeper.start()
            sweeper_alive = True
        closer_alive = self.closer is not None and self.closer.is_alive()
        if not closer_alive:
            emptied = self.worker.take_emptied()
            if emptied or mono_now - self.last_close >= CLOSE_S:
                self.last_close = mono_now
                self.closer = threading.Thread(target=self.close_accounts, args=(wall_now, emptied), name="runner-close", daemon=True)
                self.closer.start()
                return
        if not closer_alive and not sweeper_alive and mono_now - self.last_reconcile >= RECONCILE_S \
                and not (self._reconciler is not None and self._reconciler.is_alive()):
            self.last_reconcile = mono_now
            self._reconciler = threading.Thread(target=self._run_reconcile, name="runner-reconcile", daemon=True)
            self._reconciler.start()

    def close_accounts(self, now: float | None = None, emptied: set[str] | None = None) -> dict | None:
        """Close the wallet's empty token accounts, their rent back to it and booked (execution/broker_live.close_empty_atas).
        Does NOT hold ``worker.busy`` across RPC/signer/send calls; takes ``worker.busy`` only briefly during DB booking.
        Re-checks ``until`` (on ``time.monotonic()``) before signing, before sending, and while awaiting confirmation."""
        from ..execution.broker_live import close_empty_atas
        wall = self._wall_clock.now() if now is None else float(now)
        rem_s = max(0.0, (math.floor(wall / 60.0) * 60.0 + 60.0 - CLOSE_GUARD_S) - wall)
        mono_deadline = time.monotonic() + rem_s
        if self.worker.pending():
            if emptied:
                self.worker.restore_emptied(emptied)
            return None
        try:
            with transaction() as conn:
                held = {p["mint"] for p in ledger.open_positions(conn, BOOK)}
            out = close_empty_atas(rpc=self.broker.rpc, signer=self.broker.signer, skip_mints=held | self.worker.pending(),
                                   until=lambda: self.stopping or time.monotonic() >= mono_deadline or bool(self.worker.pending()),
                                   book_lock=self.worker.busy)
        except Exception as e:
            log.warning("closing the empty token accounts failed (tried again within the hour): %s: %s", type(e).__name__, e)
            if emptied:
                self.worker.restore_emptied(emptied)
            return None
        if out["closed"] or out["failed"]:
            record_event("info" if not out["failed"] else "warning", "fly_live",
                         f"closed {out['closed']} empty token account(s): {out['credited']:+.6f} SOL booked" + (f", {len(out['failed'])} failed" if out["failed"] else ""),
                         {"signatures": out["signatures"], "pending": out["pending"], "failed": out["failed"][:5]})
        if out["closed"]:
            if not self.worker.pending() and live_first.may_mark():
                try:
                    self.mark_due(force=True)
                except Exception:
                    log.warning("live mark after the token-account close failed", exc_info=True)
            live_first.changed()
        return out

    def _wealth(self, conn, ctx) -> dict | None:
        """Wallet SOL + open positions net of exit cost at the minute's prices + token-account deposits held +
        in-flight ``withdrawal_pending`` SOL (so an unconfirmed withdrawal is never mistaken for trading drawdown)."""
        mark = self._mark(conn, ctx)
        if mark is None:
            return None
        lamports, gross_v, exit_cost, exposure, n_open, deposits, pending_wd = mark
        sol_now = lamports / config.LAMPORTS_PER_SOL
        return {"native": sol_now, "value": deposits + pending_wd + gross_v - exit_cost, "exit_cost": exit_cost,
                "wealth": sol_now + deposits + pending_wd + gross_v - exit_cost,
                "exposure": exposure, "n_open": n_open, "lamports": lamports, "gross": gross_v,
                "deposits": deposits, "pending_withdrawals": pending_wd}

    def _drawdown(self, conn, m1: datetime, w: dict, peak: float, rebase) -> bool:
        return rails.check_drawdown(conn, w["wealth"], peak)

    def _read_mark_lamports(self) -> tuple[int, tuple[int, int]] | None:
        """Settle pending closes and read wallet lamports OUTSIDE both ``worker.busy`` and any Postgres transaction,
        bounded by ``MARK_RPC_TIMEOUT_S``. Returns ``(lamports, swaps_before)`` or ``None`` if the worker is busy,
        ``SOL_WALLET_TX_LOCK`` is held exclusively, a swap ran mid-read, or the RPC failed/timed out."""
        if not self.worker.busy.acquire(timeout=MARK_WAIT_S):
            return None
        self.worker.busy.release()
        swaps_before = self._swap_seq()
        if swaps_before[0] > 0:
            return None
        pending_before = set(self.worker.pending()) if hasattr(self.worker, "pending") else set()
        from ..execution import broker_live
        try:
            lock_ctx = broker_live.sol_wallet_tx_lock(shared=True, timeout_s=0.0)
            lock_ctx.__enter__()
        except broker_live.WalletLockBusy:
            log.debug("live mark skipped: SOL_WALLET_TX_LOCK held exclusively (withdrawal or ATA close in flight)")
            return None
        try:
            try:
                if broker_live.unsettled_closes():         # a close that landed since is booked (and committed) before its rent is counted
                    _MARK_RPC_POOL.submit(broker_live.settle_closes, self.broker.rpc).result(timeout=MARK_RPC_TIMEOUT_S)
                lamports = int(_MARK_RPC_POOL.submit(self.broker.rpc.get_balance, self.broker.pubkey).result(timeout=MARK_RPC_TIMEOUT_S))
            except Exception as e:
                log.warning("live mark skipped: the wallet balance could not be read: %s", type(e).__name__)
                return None
        finally:
            lock_ctx.__exit__(None, None, None)
        pending_after = set(self.worker.pending()) if hasattr(self.worker, "pending") else set()
        if self._swap_seq() != swaps_before or pending_after != pending_before:
            log.debug("live mark skipped: swap activity during balance read")
            return None
        return lamports, swaps_before, pending_before

    def _prepare_wealth(self, ctx):
        """Pre-transaction hook run by ``LiveMirrorBase.mark_due()`` BEFORE opening a Postgres transaction or
        acquiring row locks on open live ``positions``."""
        res = self._read_mark_lamports()
        return live_mirror._MARK_SKIP if res is None else res

    def _mark(self, conn, ctx) -> tuple | None:
        """(wallet lamports, open positions' gross value, their exit cost, exposure at cost, open positions, the token
        accounts' deposits held in SOL, pending withdrawals in SOL). Network RPCs (``settle_closes`` + ``get_balance``)
        always run OUTSIDE ``worker.busy`` and (when called via ``mark_due()``) BEFORE opening the Postgres transaction;
        ``worker.busy`` is held only briefly across the local DB read to verify no swap landed in between."""
        prep = getattr(self, "_prepared_wealth", None)
        if prep is not None:
            lamports, swaps_before, pending_before = prep
        else:
            res = self._read_mark_lamports()
            if res is None:
                return None
            lamports, swaps_before, pending_before = res
        if not self.worker.busy.acquire(timeout=MARK_WAIT_S):
            return None
        try:
            pending_now = set(self.worker.pending()) if hasattr(self.worker, "pending") else set()
            if self._swap_seq() != swaps_before or pending_now != pending_before:
                return None
            opens = ledger.open_positions(conn, BOOK); gross_v = exit_cost = exposure = 0.0
            for p in opens:
                px = 0.0
                for raw in (p.get("last_mark_price"), p.get("entry_price")):
                    if raw is None or isinstance(raw, bool):
                        continue
                    try:
                        val = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(val) and val > 0.0:
                        px = val
                        break
                d = p.get("decimals")
                gross = int(p["qty"]) / 10 ** (6 if d is None else int(d)) * px
                if not math.isfinite(gross) or gross < 0.0:
                    gross = 0.0
                cost_v = float(p["cost_sol"] or 0.0)
                gross_v += gross
                if math.isfinite(cost_v) and cost_v > 0.0:
                    exposure += cost_v
                exit_cost += gross * exit_cost_fraction(gross, ctx.resqs.get(p["mint"]) or ctx.last_resq(p["mint"]), ctx.mcap(p["mint"], px), p.get("program_label"), ctx.fee(p["mint"]))
            pending_wd = sol_withdraw.pending_withdrawal_sol(conn, getattr(self.broker, "pubkey", None))
            return lamports, gross_v, exit_cost, exposure, len(opens), ledger.deposits_held(conn, BOOK), pending_wd
        finally:
            self.worker.busy.release()

    def sweep(self, conn, snap, inflight: set, m1: datetime) -> int:
        """Sell whatever is left of the last week's dead-bag tokens (forced slippage; the proceeds are booked onto the
        latest dead-bag of the mint, execution/worker.py). Never a token the book holds again: its balance is that position's."""
        n = 0; held = {p["mint"] for p in ledger.open_positions(conn, BOOK)}
        for r in conn.execute("SELECT DISTINCT mint FROM positions WHERE book = %s AND forced_exit_kind = 'dead_bag' AND closed_at > %s",
                              (BOOK, m1 - timedelta(days=7))).fetchall():
            amt = snap.token(r["mint"])
            if amt > 0 and r["mint"] not in inflight and r["mint"] not in held:
                d = snap.decimals.get(r["mint"])
                dec = 6 if d is None else int(d)
                n += bool(self.worker.submit(ExecRequest(decision_id=None, mint=r["mint"], pool=None, side="sell", amount_in=amt, slippage_bps=config.SLIPPAGE_FORCED_BPS,
                                                         max_slippage_bps=config.SLIPPAGE_FORCED_BPS, decimals=dec, forced_kind="dead_bag_sweep")))
        return n

    def stop(self) -> None:
        """Waits for the order in flight (bounded, execution/worker.STOP_JOIN_S) and background idle threads; queued
        orders are dropped."""
        self.stopping = True
        for t, join_s in (
            (getattr(self, "closer", None), 30.0),
            (getattr(self, "_sweeper", None), 5.0),
            (getattr(self, "_reconciler", None), 5.0),
        ):
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(join_s)
        self.worker.stop()
