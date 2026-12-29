"""The dedicated Robinhood Chain Spot live mirror (``live_rh_spot``, circuit ``RH_SPOT_CIRCUIT`` = 6).

Mirrors ``paper_rh_mr`` onto the dedicated RH Spot ETH wallet (``spot_guard`` / ``RhSpotWallet`` / ``RhSpotExecutor`` /
``spot_accounting``) with strict isolation from ``live_rh`` and Circuit 3:
- **Training-wheels hard gate:** on EVERY live buy (including retries), calls ``mr_1h.can_trade_live(conn)`` BEFORE
  sizing or submitting. When ``not ok_live``, refuses the buy and logs a ``blocked`` decision with
  ``rail="training_wheels"``, ``reason=why_live`` — even if the RH Spot wallet is funded.
- **Impact-safe fixed sizing:** sizes every entry at
  ``min(RH_MR_SIZE_SOL_EQ * RH_ETH_PER_SOL, MAX_POOL_SHARE * resq_eth)``, never using memecoin Kelly tables, enforcing
  ``RH_MIN_POSITION_ETH``, ``RH_GAS_RESERVE_ETH``, and ``RH_MR_MAX_POSITIONS``.
- **Exits always run:** hold timeout, Circuit 6 kill-switch liquidation, ``stop_losses``, ``take_profits``, and
  ``mr_target_exits`` continue to manage any already-open ``live_rh_spot`` positions regardless of training-wheels or
  toggle state.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from .. import config
from ..agent import live_first, live_mirror, rails
from ..agent.live_mirror import GAP_MAX, GAP_TRADES, MARK_WAIT_S, SWEEP_S, LiveMirrorBase
from ..db.connection import transaction
from ..evm.wallet import chain_lock
from ..execution import ledger
from ..markets import RH, RH_SPOT_CIRCUIT
from . import mr_1h, spot_accounting as A
from .live import RECONCILE_S, SWEEP_GIVE_UP, pool_of
from .spot_exec import ZERO, RhRequest, RhSpotExecutor

log = logging.getLogger(__name__)
BOOK, MIRROR = "live_rh_spot", "paper_rh_mr"
CIRCUIT = RH_SPOT_CIRCUIT
SPOT_MARKET = replace(
    RH,
    circuit_id=RH_SPOT_CIRCUIT,
    selector_book=MIRROR,
    fly_book=MIRROR,
    live_book=BOOK,
    handover_key="rh_spot_handover",
    fly_status_key="rh_mr_status",
    selector_status_key="rh_mr_status",
    _capital="RH_SPOT_CAPITAL_ETH",
    _kill_drawdown="RH_SPOT_KILL_SWITCH_DRAWDOWN",
)


class RhSpotLiveMirror(LiveMirrorBase):
    book, mirror_book, market = BOOK, MIRROR, SPOT_MARKET
    circuit_id = RH_SPOT_CIRCUIT
    SOURCE, WALLET, LOG_NAME, ORDER, WHAT = "rh_spot_live", "wallet_eth", "live rh spot", "intent", "live RH spot"
    log = log

    def __init__(self, horizon_s: float | None = None, executor: RhSpotExecutor | None = None):
        if executor is None:
            from .rpc import RhRpc
            from .spot_wallet import RhSpotWallet
            executor = RhSpotExecutor(RhSpotWallet(RhRpc()))
        self.ex = executor
        self.last_reconcile = 0.0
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
        return int(self.wallet.balance())

    def _funds(self, conn, ctx, opens: list, m1: datetime) -> tuple[float, float]:
        native_eth = live_first.take_balance(self, ctx.m1_epoch) / A.WEI
        self.wallet_eth = native_eth
        committed = self.ex.committed_wei() / A.WEI
        return native_eth + self._at_cost(opens, m1), native_eth - committed

    def _liquidate(self, conn) -> bool:
        return rails.load_circuit(conn, RH_SPOT_CIRCUIT).kill_switch and config.KILL_SWITCH_LIQUIDATE

    def _drawdown(self, conn, m1: datetime, w: dict, peak: float, rebase) -> bool:
        return rails.check_drawdown(
            conn, w["wealth"], peak,
            circuit_id=RH_SPOT_CIRCUIT,
            drawdown=float(config.RH_SPOT_KILL_SWITCH_DRAWDOWN),
            unit="ETH",
        )

    def _decision(self, conn, m1, run_id, beat_id, p, reason: str, forced: bool) -> int:
        return int(conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced, reason, detail) "
            "VALUES (%s,%s,%s,%s,%s,'rh_mr_exit',%s,%s,%s,%s) RETURNING id",
            (beat_id, run_id, m1, p["mint"], p["pool"], float(p["cost_sol"]), forced, reason,
             json.dumps({"book": self.book, "source": self.SOURCE})),
        ).fetchone()["id"])

    def _route(self, conn, e: dict) -> tuple:
        pool = pool_of(conn, (e.get("info") or {}).get("pool"))
        return pool, ((pool or {}).get("quote_asset") or ZERO).lower()

    def _base_stale(self, conn, route) -> bool:
        return A.base_mark(conn, route[1])[1]

    def _stale_why(self, route) -> str:
        return f"no fresh ETH mark of its quote {route[1]}"

    def _v4_refused(self, e: dict) -> bool:
        return (e.get("info") or {}).get("source") == "v4" and not SPOT_MARKET.has("v4_wallet")

    def _size(self, e: dict, line: float, table: list | None, bankroll: float, cash: float, resq, **kw) -> tuple[float, str]:
        """Impact-safe fixed sizing for RH Spot MR (never uses memecoin Kelly tables)."""
        try:
            rq = float(resq)
            cash_f = float(cash)
            size_sol_eq = float(config.RH_MR_SIZE_SOL_EQ)
            eth_per_sol = float(config.RH_ETH_PER_SOL)
            max_share = float(config.MAX_POOL_SHARE)
            min_eth = float(config.RH_MIN_POSITION_ETH)
            gas_res = float(config.RH_GAS_RESERVE_ETH)
            cap_eth = float(config.RH_SPOT_CAPITAL_ETH)
        except (TypeError, ValueError):
            return 0.0, "invalid sizing input"
        if not math.isfinite(rq) or rq <= 0.0:
            return 0.0, "invalid/no pool reserve"
        if not all(math.isfinite(v) for v in (cash_f, size_sol_eq, eth_per_sol, max_share, min_eth, gas_res, cap_eth)):
            return 0.0, "non-finite sizing input"
        if size_sol_eq <= 0.0 or eth_per_sol <= 0.0 or max_share <= 0.0 or cap_eth <= 0.0:
            return 0.0, "invalid sizing config"
        max_pos = int(config.RH_MR_MAX_POSITIONS)
        n_open = kw.get("n_open")
        open_exposure = kw.get("open_exposure")
        if (n_open is None and max_pos > 0) or open_exposure is None:
            with transaction() as conn:
                opens = ledger.open_positions(conn, self.book)
                if n_open is None:
                    n_open = len(opens)
                if open_exposure is None:
                    open_exposure = sum(float(p["cost_sol"] or 0.0) for p in opens)
        if max_pos > 0 and int(n_open or 0) >= max_pos:
            return 0.0, f"at max positions ({max_pos})"
        try:
            exp_f = float(open_exposure)
        except (TypeError, ValueError):
            return 0.0, "invalid open exposure"
        if not math.isfinite(exp_f) or exp_f < 0.0:
            return 0.0, "invalid open exposure"
        sz = min(size_sol_eq * eth_per_sol, max_share * rq)
        if not math.isfinite(sz) or sz <= 0.0:
            return 0.0, "invalid computed size"
        if sz < min_eth:
            return 0.0, f"size {sz:.6f} ETH < min {min_eth:g} ETH"
        if exp_f + sz > cap_eth:
            return 0.0, f"capital cap ({exp_f:.6f} + {sz:.6f} > {cap_eth:g} ETH)"
        free = cash_f - gas_res
        if not math.isfinite(free) or free < sz:
            return 0.0, f"cash after gas reserve ({free:.6f} ETH) < {sz:.6f} ETH"
        return sz, f"fixed {size_sol_eq:g} SOL-eq capped by {max_share:.0%} of reserve"

    def _buy(self, e: dict, size: float, route, retry: int = 0) -> bool:
        pool, quote = route
        return self.ex.submit(RhRequest(
            kind="buy",
            token=e["mint"].lower(),
            quote_asset=quote,
            amount_in=int(size * A.WEI),
            slippage_bps=config.SLIPPAGE_ENTRY_BPS,
            max_slippage_bps=config.MAX_SLIPPAGE_ENTRY_BPS,
            pool=pool,
            decision_id=e["decision_id"],
            hold_s=e.get("hold_s"),
            strategy=e.get("strategy"),
            decimals=int((e.get("info") or {}).get("decimals") or 18),
            ref_price=e.get("ref_price"),
            retry=retry,
            add=False,
        ))

    def _sell(self, conn, p: dict, did: int | None, slip: float, forced_kind: str | None = None) -> bool:
        pool = pool_of(conn, p.get("pool"))
        return self.ex.submit(RhRequest(
            kind="sell",
            token=p["mint"],
            quote_asset=(p.get("quote_asset") or (pool or {}).get("quote_asset") or ZERO),
            amount_in=int(p["qty"]),
            slippage_bps=slip,
            max_slippage_bps=config.SLIPPAGE_FORCED_BPS,
            pool=pool,
            decision_id=did,
            position_id=int(p["id"]),
            forced_kind=forced_kind,
            decimals=int(p.get("decimals") or 18),
        ))

    def _targeted(self, conn, e: dict) -> None:
        conn.execute("UPDATE decisions SET book_targets = array_append(COALESCE(book_targets, '{}'), %s) WHERE id = %s", (BOOK, e["decision_id"]))

    def mr_target_exits(self, conn, *, m1: datetime, targets: set[str], run_id: str | None, beat_id: int | None = None) -> int:
        """Sell open ``live_rh_spot`` positions whose hourly MR exit target fired (``close > SMA5`` or ``close >= SMA20``)."""
        if not targets:
            return 0
        t_lo = {t.lower() for t in targets}
        n = 0
        with self.exit_lock:
            inflight = self.orders.pending()
            for p in ledger.open_positions(conn, self.book):
                mk = self._key(p["mint"])
                if mk not in t_lo or mk in inflight:
                    continue
                held, H = self._held(p, m1)
                if held >= H:
                    continue
                strat = p.get("strategy") or "mr"
                did = self._decision(conn, m1, run_id, beat_id, p, f"MR target exit ({strat})", False)
                n += self._sell(conn, p, did, config.SLIPPAGE_EXIT_BPS, "mr_target")
        return n

    def _minute(self, ctx, *, run_id: str, beat_id: int, entries: list, rebuy: dict | None, line: float, table: list | None) -> dict:
        """Strict RH Spot minute execution on Circuit 6 with the training-wheels hard gate BEFORE sizing or submitting."""
        conn, m1 = ctx.conn, ctx.m1
        drained = self.orders.drain()
        for r in drained:
            if not r.ok:
                self.log.warning("%s %s %s failed: %s", self.LOG_NAME, self._side(r.request), self._token(r.request), r.error)
            self._settled(conn, ctx, run_id, beat_id, r)
        ex = self.exits(conn, m1=m1, run_id=run_id, beat_id=beat_id)
        opens = ledger.open_positions(conn, self.book)
        inflight = self.orders.pending()
        selling = self.orders.selling()
        held_mints = {self._key(p["mint"]) for p in opens if self._key(p["mint"]) not in selling} | (inflight - selling)
        n_open_cur = len(opens) + sum(
            1 for r in list(self.sent.values())
            if self._key(r["e"]["mint"]) not in {self._key(p["mint"]) for p in opens}
        )

        # ---- TRAINING-WHEELS HARD GATE (enforced on EVERY live buy and retry, BEFORE sizing or submitting)
        ok_live, why_live, _dep = mr_1h.can_trade_live(conn)
        c = rails.load_circuit(conn, RH_SPOT_CIRCUIT)
        blocked = (
            "training_wheels" if not ok_live
            else "kill switch" if c.kill_switch
            else "circuit tripped" if rails.breaker_blocks(c)
            else "paused" if c.entries_paused
            else None
        )
        n_enter = n_retry = 0
        skipped: list[tuple[str, str]] = []

        if not ok_live:
            for did, f in list(self.failed.items()):
                e = f["e"]
                self.failed.pop(did, None)
                skipped.append((self._key(e["mint"]), why_live))
                self._blocked(conn, ctx, run_id, beat_id, e, "training_wheels", why_live, 0.0, retry=True)
            for e in entries:
                skipped.append((self._key(e["mint"]), why_live))
                self._blocked(conn, ctx, run_id, beat_id, e, "training_wheels", why_live, 0.0)
            self.due_mark = self.mark_ctx = (ctx, beat_id)
            return {
                "stage": "paper only (training wheels)",
                self.WALLET: getattr(self, self.WALLET),
                "entered": 0, "retried": 0, "added": 0, "catchups": 0,
                "exited": ex["exited"], "liquidated": ex["liquidated"],
                "in_flight": len(inflight), "blocked": "training_wheels", "blocked_reason": why_live,
                "skipped": skipped[:10], "failed_orders": sum(1 for r in drained if not r.ok),
                "awaiting_retry": 0,
            }

        def _cur_lag() -> float:
            return ctx.current_lag_s() if hasattr(ctx, "current_lag_s") else ctx.lag_s

        if self.failed or entries:
            bankroll, cash = self._funds(conn, ctx, opens, m1)
            open_exp_cur = sum(float(p["cost_sol"] or 0.0) for p in opens) + (self.ex.committed_wei() / A.WEI)
            for did, f in list(self.failed.items()):
                e = f["e"]
                mint = self._key(e["mint"])
                over = self._retry_over(conn, ctx, did, f)
                if over:
                    self.failed.pop(did)
                    skipped.append((mint, "retries exhausted"))
                    self._blocked(conn, ctx, run_id, beat_id, e, "retries exhausted", f"{over}; last error: {(f.get('error') or '')[:200]}", tries=f["tries"])
                    continue
                route = self._route(conn, e)
                stale = _cur_lag() > config.ENTRY_MAX_LAG_S
                rail = (
                    blocked
                    or ("stale minute" if stale else None)
                    or ("held" if mint in held_mints else None)
                    or ("base mark stale" if self._base_stale(conn, route) else None)
                )
                size, why = (0.0, "") if rail else self._size(
                    e, line, table, bankroll, cash, ctx.resqs.get(e["mint"]) or e["info"]["resq"],
                    n_open=n_open_cur, open_exposure=open_exp_cur,
                )
                if rail or size <= 0:
                    why_out = self._stale_why(route) if rail == "base mark stale" else (rail or why)
                    skipped.append((mint, why_out))
                    self._blocked(conn, ctx, run_id, beat_id, e, rail or "sizing", f"retry not sent: {why_out}", size, retry=True)
                    continue
                if self._buy(e, size, route, retry=f["tries"]):
                    self.failed.pop(did)
                    self.sent[did] = {**f, "e": e, "tries": f["tries"] + 1}
                    n_enter += 1
                    n_retry += 1
                    n_open_cur += 1
                    open_exp_cur += size
                    cash -= size
                    held_mints.add(mint)

            for e in entries:
                mint = self._key(e["mint"])
                stale = _cur_lag() > config.ENTRY_MAX_LAG_S
                if stale and not blocked:
                    skipped.append((mint, "stale minute"))
                    self._blocked(conn, ctx, run_id, beat_id, e, "stale minute", "lag exceeded ENTRY_MAX_LAG_S before submit")
                    continue
                if mint in held_mints:
                    skipped.append((mint, "held"))
                    self._blocked(conn, ctx, run_id, beat_id, e, "held", "the spot wallet holds this token or has an intent queued")
                    continue
                if self._v4_refused(e):
                    skipped.append((mint, "v4 paper only"))
                    self._blocked(conn, ctx, run_id, beat_id, e, "v4 paper only", "a plain v4 coin: the wallet waits for RH_V4_WALLET")
                    continue
                route = self._route(conn, e)
                if self._base_stale(conn, route):
                    skipped.append((mint, "base mark stale"))
                    self._blocked(conn, ctx, run_id, beat_id, e, "base mark stale", self._stale_why(route))
                    continue
                size, why = self._size(
                    e, line, table, bankroll, cash, ctx.resqs.get(e["mint"]) or e["info"]["resq"],
                    n_open=n_open_cur, open_exposure=open_exp_cur,
                )
                if blocked or size <= 0:
                    skipped.append((mint, blocked or why))
                    self._blocked(conn, ctx, run_id, beat_id, e, blocked or "sizing", why, size)
                    continue
                if self._buy(e, size, route):
                    n_enter += 1
                    n_open_cur += 1
                    open_exp_cur += size
                    cash -= size
                    held_mints.add(mint)
                    self.sent[e["decision_id"]] = {"e": e, "ts": m1, "tries": 1}
                    self._targeted(conn, e)
                else:
                    skipped.append((mint, "held"))
                    self._blocked(conn, ctx, run_id, beat_id, e, "held", "an order of this token is queued or in flight", size)

        self.due_mark = self.mark_ctx = (ctx, beat_id)
        return {
            "stage": "trading live",
            self.WALLET: getattr(self, self.WALLET),
            "entered": n_enter, "retried": n_retry, "added": 0, "catchups": 0,
            "exited": ex["exited"], "liquidated": ex["liquidated"],
            "in_flight": len(inflight), "blocked": blocked, "skipped": skipped[:10],
            "failed_orders": sum(1 for r in drained if not r.ok), "awaiting_retry": len(self.failed),
        }

    def minute(self, ctx, *, run_id: str, beat_id: int, entries: list, rebuy: dict | None = None) -> dict:
        return self._minute(ctx, run_id=run_id, beat_id=beat_id, entries=entries, rebuy=rebuy, line=0.0, table=None)

    def submit_entries(self, conn, ctx, *, run_id: str, beat_id: int, entries: list) -> dict:
        """Hand live entry dicts from ``RhMrBook`` to ``RhSpotLiveMirror`` on ``conn``."""
        c_ctx = copy.copy(ctx)
        c_ctx.conn = conn
        return self.minute(c_ctx, run_id=run_id, beat_id=beat_id, entries=entries)

    def after(self, conn, ctx, *, run_id: str, beat_id: int) -> dict:
        return {**super().after(conn, ctx, run_id=run_id, beat_id=beat_id), "reconcile": self.last_reconciled}

    def _after_order(self, res) -> None:
        super()._after_order(res)
        if res is not None and res.ok and self._side(res.request) != "buy":
            try:
                with transaction() as conn:
                    self.gap(conn)
            except Exception:
                self.log.warning("%s gap check after settled exit failed", self.LOG_NAME, exc_info=True)

    def idle(self) -> None:
        now = time.time()
        self._mark_when_idle(now)
        if not live_first.mid_minute(now) or self.ex.pending():
            return
        if now - self.last_sweep >= SWEEP_S:
            self.last_sweep = now
            with transaction() as conn:
                self.sweep(conn, datetime.now(timezone.utc))
        elif now - self.last_reconcile >= RECONCILE_S and self.wallet.lock.acquire(blocking=False):
            try:
                with chain_lock("rh_spot"):
                    self.last_reconcile = now
                    with transaction() as conn:
                        self.last_reconciled = A.reconcile(conn, self.wallet)
            finally:
                self.wallet.lock.release()

    def _wealth(self, conn, ctx) -> dict | None:
        w = self._mark(conn, ctx, 0)
        return None if w is None else {**w, "value": w["positions"] + w["lots"]}

    def _mark(self, conn, ctx, reserved: int) -> dict | None:
        if not self.wallet.lock.acquire(timeout=MARK_WAIT_S):
            return None
        try:
            try:
                native = self.wallet.balance()
            except Exception as e:
                log.warning("live rh spot mark skipped: wallet balance read failed: %s", type(e).__name__)
                return None
            return A.wealth(conn, native, reserved, ctx.prices, lambda m: ctx.resqs.get(m) or ctx.last_resq(m), ctx.fee)
        finally:
            self.wallet.lock.release()

    def _mark_minute(self, conn, ctx, beat_id: int) -> dict | None:
        """Override to strictly isolate ``wealth_marks`` rebase lookup to Circuit 6 (``RH_SPOT_CIRCUIT``)."""
        ctx = copy.copy(ctx)
        ctx.conn = conn
        m1 = ctx.m1
        ledger.mark_positions(conn, self.book, ctx.prices, {}, m1)
        w = self._wealth(conn, ctx)
        self.due_mark = None
        if w is None:
            return None
        rebase = rails.kill_rebase_at(conn, RH_SPOT_CIRCUIT)
        pk = conn.execute(
            "SELECT max(wealth) AS pk FROM wealth_marks WHERE book = %s AND (%s::timestamptz IS NULL OR ts > %s)",
            (self.book, rebase, rebase),
        ).fetchone()
        peak = max(float(pk["pk"] or 0.0), w["wealth"])
        conn.execute(
            "INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (beat_id, book) DO UPDATE SET sol_free = EXCLUDED.sol_free, positions_value = EXCLUDED.positions_value, "
            "exit_cost = EXCLUDED.exit_cost, wealth = EXCLUDED.wealth, peak = EXCLUDED.peak, drawdown = EXCLUDED.drawdown, "
            "exposure = EXCLUDED.exposure, n_open = EXCLUDED.n_open",
            (beat_id, self.book, m1, w["native"], w["value"], w["exit_cost"], w["wealth"], peak,
             (1.0 - w["wealth"] / peak) if peak > 0 else 0.0, w["exposure"], w["n_open"]),
        )
        killed = self._drawdown(conn, m1, w, peak, rebase)
        setattr(self, self.WALLET, w["native"])
        self.last_mark = {"minute": m1.isoformat(), "wealth": w["wealth"], self.WALLET: w["native"], "killed": bool(killed)}
        return self.last_mark

    def gap(self, conn) -> dict:
        return live_mirror.gap(
            conn, book=BOOK, mirror=MIRROR, add_kind="rh_mr_add", circuit=RH_SPOT_CIRCUIT, source=self.SOURCE,
            trades=GAP_TRADES, gap_max=GAP_MAX,
            alert="RH Spot entries paused: live trails its paper mirror by {gap:.1f} points per trade",
            reconciled=True, tag_circuit=True,
        )

    def sweep(self, conn, m1) -> int:
        n = 0
        inflight = self.ex.pending()
        held = {p["mint"].lower() for p in ledger.open_positions(conn, BOOK)}
        for r in conn.execute(
            """SELECT p.mint, any_value(p.pool) AS pool, any_value(p.quote_asset) AS quote_asset,
                      (SELECT count(*) FROM rh_spot_intents i WHERE i.kind = 'sweep' AND i.state IN ('failed', 'aborted')
                         AND lower(i.token) = lower(p.mint) AND i.created_at > max(p.closed_at)) AS failed
               FROM positions p WHERE p.book = %s AND p.forced_exit_kind = 'dead_bag' AND p.closed_at > %s GROUP BY p.mint""",
            (BOOK, m1 - timedelta(days=7)),
        ).fetchall():
            if r["mint"].lower() in held or r["mint"].lower() in inflight or r["failed"] >= SWEEP_GIVE_UP:
                continue
            amt = self.wallet.balance_of(r["mint"])
            if amt > 0:
                n += self.ex.submit(RhRequest(
                    kind="sweep", token=r["mint"], quote_asset=r["quote_asset"] or ZERO, amount_in=amt,
                    slippage_bps=config.SLIPPAGE_FORCED_BPS, max_slippage_bps=config.SLIPPAGE_FORCED_BPS,
                    pool=pool_of(conn, r["pool"]), forced_kind="dead_bag_sweep",
                ))
        for lot in A.open_lots(conn):
            if lot["asset"] == A.NATIVE or lot["asset"].lower() in inflight:
                continue
            mark, _ = A.base_mark(conn, lot["asset"])
            if mark is None or not math.isfinite(mark) or mark <= 0.0:
                log.warning("live rh spot sweep: skipping lot %s (%s): missing or non-finite base mark (%r)",
                            lot["id"], lot["asset"], mark)
                continue
            value = int(lot["qty_raw"]) / 10 ** A._decimals(conn, lot["asset"]) * mark
            if not math.isfinite(value):
                log.warning("live rh spot sweep: skipping lot %s (%s): non-finite lot value (%r)",
                            lot["id"], lot["asset"], value)
                continue
            if value < config.RH_MIN_SWEEP_ETH:
                conn.execute("UPDATE rh_spot_base_lots SET status = 'dust', closed_at = now() WHERE id = %s", (lot["id"],))
                continue
            n += self.ex.submit(RhRequest(
                kind="liquidate", token=lot["asset"], amount_in=int(lot["qty_raw"]),
                slippage_bps=config.SLIPPAGE_EXIT_BPS, max_slippage_bps=config.SLIPPAGE_FORCED_BPS, lot_id=int(lot["id"]),
            ))
        return n

    def stop(self) -> None:
        self.ex.stop()


def submit_entries(conn, ctx, *, run_id: str, beat_id: int, entries: list) -> dict:
    """Module-level helper to route ``RhMrBook`` live entries into the process-wide ``rh_spot`` mirror."""
    return live_first.mirror("rh_spot").submit_entries(conn, ctx, run_id=run_id, beat_id=beat_id, entries=entries)
