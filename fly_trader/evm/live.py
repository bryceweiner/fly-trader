"""Generalized live EVM mirror (``LiveMirrorBase`` subclass bound to any ``EvmChainSpec``)."""
from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timedelta, timezone

from .. import config
from ..agent import live_first, rails
from ..agent.live_mirror import MARK_WAIT_S, SWEEP_S, LiveMirrorBase
from ..db.connection import transaction
from ..execution import ledger
from . import accounting as A
from .exec import ZERO, EvmExecutor, EvmRequest
from .rpc import EvmChainRpc
from .spec import EvmChainSpec
from .wallet import EvmWallet, chain_lock

log = logging.getLogger(__name__)
RECONCILE_S = 600.0
RECOVER_S = 30.0
SWEEP_GIVE_UP = 3


def pool_of(conn, spec: EvmChainSpec, pool_id: str | None) -> dict | None:
    if not pool_id:
        return None
    r = conn.execute(
        f"SELECT pool_id, token, currency0, currency1, fee, tick_spacing, hooks, quote_asset FROM {spec.t('pools')} WHERE pool_id = %s",
        (pool_id,),
    ).fetchone()
    return dict(r) if r else None


def unsettled_buy_mints(conn, spec: EvmChainSpec, mints: list[str], m1: datetime) -> set[str]:
    """Mints in ``mints`` that currently have an open buy intent or unsettled buy tx on ``spec``."""
    _ = m1
    if not mints:
        return set()
    mints_lo = sorted({m.lower() for m in mints if m})
    if not mints_lo:
        return set()
    i_tbl = spec.t("intents")
    t_tbl = spec.t("txs")
    book = spec.market.live_book
    out = {
        str(r["token"]).lower()
        for r in conn.execute(
            f"SELECT DISTINCT lower(token) AS token FROM {i_tbl} "
            "WHERE book = %s AND kind = 'buy' AND state NOT IN ('done', 'failed', 'aborted') "
            "AND lower(token) = ANY(%s)",
            (book, mints_lo),
        ).fetchall()
        if r.get("token")
    }
    out |= {
        str(r["token"]).lower()
        for r in conn.execute(
            f"SELECT DISTINCT lower(i.token) AS token FROM {t_tbl} t "
            f"JOIN {i_tbl} i ON i.id = t.intent_id "
            "WHERE i.book = %s AND i.kind = 'buy' AND t.applied_at IS NULL "
            "AND t.status IN ('signed', 'sent', 'broadcast_unknown') AND lower(i.token) = ANY(%s)",
            (book, mints_lo),
        ).fetchall()
        if r.get("token")
    }
    return out


def has_unsettled_db(spec: EvmChainSpec, wallet_addr: str | None) -> bool:
    """True when Postgres holds any unsettled tx or non-terminal intent for ``spec``."""
    t_tbl = spec.t("txs")
    i_tbl = spec.t("intents")
    book = spec.market.live_book
    with transaction() as conn:
        if wallet_addr:
            r_tx = conn.execute(
                f"SELECT 1 FROM {t_tbl} WHERE lower(from_addr) = %s AND applied_at IS NULL "
                "AND status IN ('signed', 'sent', 'broadcast_unknown') LIMIT 1",
                (wallet_addr.lower(),),
            ).fetchone()
            if r_tx is not None:
                return True
        r_it = conn.execute(
            f"SELECT 1 FROM {i_tbl} WHERE book = %s AND state NOT IN ('done', 'failed', 'aborted') LIMIT 1",
            (book,),
        ).fetchone()
        return r_it is not None


class EvmLiveMirror(LiveMirrorBase):
    log = log
    _request_cls = EvmRequest

    def __init__(self, spec: EvmChainSpec, horizon_s: float | None = None, executor: EvmExecutor | None = None):
        self.spec = spec
        self.book = spec.market.live_book
        self.mirror_book = spec.market.fly_book
        self.market = spec.market
        self.SOURCE = f"{spec.scope}_live"
        self.WALLET = f"wallet_{spec.u}"
        self.LOG_NAME = f"live {spec.scope}"
        self.ORDER = "intent"
        self.WHAT = f"live {spec.market.name}"
        if executor is None:
            executor = EvmExecutor(spec, EvmWallet(spec, EvmChainRpc(spec)))
        self.ex = executor
        self.last_reconcile = 0.0
        self.last_recover = -math.inf
        self.last_reconciled: dict | None = None
        super().__init__(horizon_s)

    def _base_mark(self, conn, asset: str | None) -> tuple[float | None, bool]:
        return A.base_mark(conn, self.spec, asset)

    def _open_lots(self, conn) -> list[dict]:
        return A.open_lots(conn, self.spec)

    def _asset_decimals(self, conn, asset: str) -> int:
        return A._decimals(conn, self.spec, asset)

    def _reconcile_wallet(self, conn) -> dict:
        return A.reconcile(conn, self.spec, self.wallet)

    def _wealth_calc(self, conn, native: int, reserved: int, prices: dict, resqs, fees) -> dict:
        return A.wealth(conn, self.spec, native, reserved, prices, resqs, fees)

    def _mark_wait_s(self) -> float:
        return MARK_WAIT_S

    def _sweep_give_up(self) -> int:
        return SWEEP_GIVE_UP

    def _reconcile_s(self) -> float:
        return RECONCILE_S

    @property
    def orders(self):
        return self.ex

    @property
    def wallet(self):
        return self.ex.wallet

    @staticmethod
    def _key(mint: str) -> str: return mint.lower()
    @staticmethod
    def _side(req) -> str: return req.kind
    @staticmethod
    def _token(req) -> str: return req.token
    @staticmethod
    def _spent(req) -> float: return req.amount_in / A.WEI

    def read_balance(self) -> int:
        return int(self.wallet.balance())

    def _funds(self, conn, ctx, opens: list, m1: datetime) -> tuple[float, float]:
        native = live_first.take_balance(self, ctx.m1_epoch) / A.WEI
        setattr(self, self.WALLET, native)
        committed = self.ex.committed_wei() / A.WEI
        return native + self._at_cost(opens, m1), max(0.0, native - committed)

    def _liquidate(self, conn) -> bool:
        return rails.load_circuit(conn, self.market.circuit_id).kill_switch and config.KILL_SWITCH_LIQUIDATE

    def _route(self, conn, e: dict) -> tuple:
        pool = pool_of(conn, self.spec, (e.get("info") or {}).get("pool"))
        return pool, ((pool or {}).get("quote_asset") or ZERO).lower()

    def _base_stale(self, conn, route) -> bool:
        return self._base_mark(conn, route[1])[1]

    def _stale_why(self, route) -> str:
        return f"no fresh {self.market.unit} mark of its quote {route[1]}"

    def _v4_refused(self, e: dict) -> bool:
        return (e.get("info") or {}).get("source") == "v4" and not self.spec.v4_wallet()

    def _unsettled_buy_mints(self, conn, mints: list[str], m1: datetime) -> set[str]:
        return unsettled_buy_mints(conn, self.spec, mints, m1)

    def _can_buy(self, conn, mint: str, m1: datetime) -> str | None:
        m = conn.execute(f"SELECT source, quote_asset FROM {self.spec.t('meta')} WHERE mint = %s", (mint.lower(),)).fetchone()
        if m and m["source"] == "v4" and not self.spec.v4_wallet():
            return "plain v4 wallet off"
        if m and m["quote_asset"] and int(m["quote_asset"], 16) != 0 and m["quote_asset"].lower() != self.spec.wrapped_native():
            from . import prices
            px, stale = prices.base_native(conn, self.spec, m["quote_asset"], m1)
            if px is None or stale:
                return "stale quote mark"
        return None

    def _make_buy(self, conn, *, mint: str, pool: str | None, amount: float, decision_id: int | None, hold_s: float | None,
                  strategy: str | None, expected_price: float | None = None, add: bool = False) -> EvmRequest:
        p = pool_of(conn, self.spec, pool)
        qa = (p or {}).get("quote_asset") or ZERO
        return EvmRequest(kind="buy", token=mint.lower(), quote_asset=qa, amount_in=int(amount * A.WEI),
                          slippage_bps=config.SLIPPAGE_ENTRY_BPS, max_slippage_bps=config.MAX_SLIPPAGE_ENTRY_BPS,
                          pool=p, decision_id=decision_id, hold_s=hold_s, strategy=strategy, expected_price=expected_price, add=add)

    def _make_sell(self, conn, pos: dict, *, forced_kind: str | None = None, decision_id: int | None = None, urgent: bool = False) -> EvmRequest:
        p = pool_of(conn, self.spec, pos.get("pool"))
        qa = pos.get("quote_asset") or (p or {}).get("quote_asset") or ZERO
        slip = config.SLIPPAGE_FORCED_BPS if urgent else config.SLIPPAGE_EXIT_BPS
        return EvmRequest(kind="sell", token=pos["mint"].lower(), quote_asset=qa, amount_in=int(pos["qty"]),
                          slippage_bps=slip, max_slippage_bps=max(slip, config.SLIPPAGE_FORCED_BPS),
                          pool=p, decision_id=decision_id, position_id=int(pos["id"]), strategy=pos.get("strategy"), forced_kind=forced_kind)

    def _buy(self, e: dict, size: float, route, retry: int = 0) -> bool:
        pool, quote = route
        return self._submit_order(self._request_cls(
            kind="buy", token=e["mint"].lower(), quote_asset=quote, amount_in=int(size * A.WEI),
            slippage_bps=config.SLIPPAGE_ENTRY_BPS, max_slippage_bps=config.MAX_SLIPPAGE_ENTRY_BPS,
            pool=pool, decision_id=e["decision_id"], hold_s=e.get("hold_s"),
            strategy=e.get("strategy"), decimals=int((e.get("info") or {}).get("decimals") or 18),
            ref_price=e.get("ref_price"), retry=retry, add=e.get("of_entry") is not None,
        ))

    def _sell(self, conn, p: dict, did: int | None, slip: float, forced_kind: str | None = None) -> bool:
        pool = pool_of(conn, self.spec, p.get("pool"))
        return self._submit_order(self._request_cls(
            kind="sell", token=p["mint"].lower(), quote_asset=(p.get("quote_asset") or (pool or {}).get("quote_asset") or ZERO),
            amount_in=int(p["qty"]), slippage_bps=slip, max_slippage_bps=max(float(slip), float(config.SLIPPAGE_FORCED_BPS)),
            pool=pool, decision_id=did, position_id=int(p["id"]), strategy=p.get("strategy"),
            forced_kind=forced_kind, decimals=int(p.get("decimals") or 18),
        ))

    def _targeted(self, conn, e: dict) -> None:
        conn.execute("UPDATE decisions SET book_targets = array_append(COALESCE(book_targets, '{}'), %s) WHERE id = %s",
                     (self.book, e["decision_id"]))

    def minute(self, ctx, *, run_id: str, beat_id: int, entries: list, rebuy: dict | None = None) -> dict:
        return self._minute(ctx, run_id=run_id, beat_id=beat_id, entries=entries, rebuy=rebuy, line=0.0, table=None)

    def after(self, conn, ctx, *, run_id: str, beat_id: int) -> dict:
        return {**super().after(conn, ctx, run_id=run_id, beat_id=beat_id), "reconcile": self.last_reconciled}

    def _maybe_recover(self, now: float) -> None:
        if now - self.last_recover < RECOVER_S or not hasattr(self.ex, "recover"):
            return
        need = bool(self.ex.pending())
        if not need:
            try:
                need = has_unsettled_db(self.spec, getattr(self.wallet, "address", None))
            except Exception:
                log.debug("%s unsettled DB check failed", self.LOG_NAME, exc_info=True)
                return
        self.last_recover = now
        if not need:
            return
        try:
            self.ex.recover()
        except Exception:
            log.warning("%s periodic recover failed", self.LOG_NAME, exc_info=True)

    def idle(self) -> None:
        now = time.time()
        self._maybe_recover(now)
        self._mark_when_idle(now)
        if not live_first.mid_minute(now) or self.ex.pending():
            return
        if now - self.last_sweep >= SWEEP_S:
            self.last_sweep = now
            with transaction() as conn:
                self.sweep(conn, datetime.now(timezone.utc))
        elif now - self.last_reconcile >= self._reconcile_s() and self.wallet.lock.acquire(blocking=False):
            try:
                with chain_lock(self.spec.scope):
                    self.last_reconcile = now
                    with transaction() as conn:
                        self.last_reconciled = self._reconcile_wallet(conn)
            except Exception as e:
                log.warning("%s reconcile failed: %s", self.spec.scope, str(e)[:160])
            finally:
                self.wallet.lock.release()

    def _wealth(self, conn, ctx) -> dict | None:
        w = self._mark(conn, ctx, 0)
        return None if w is None else {**w, "value": w["positions"] + w["lots"]}

    def _mark(self, conn, ctx, reserved: int = 0) -> dict | None:
        if not self.wallet.lock.acquire(timeout=self._mark_wait_s()):
            return None
        try:
            try:
                native = self.wallet.balance()
            except Exception as e:
                log.warning("%s mark skipped: wallet balance read failed: %s", self.LOG_NAME, type(e).__name__)
                return None
            return self._wealth_calc(conn, native, reserved, ctx.prices, lambda m: ctx.resqs.get(m) or ctx.last_resq(m), ctx.fee)
        finally:
            self.wallet.lock.release()

    def sweep(self, conn, m1: datetime) -> int:
        """Sell recent dead-bag tokens and open base lots; skip lots whose base mark is missing or non-finite."""
        n = 0
        inflight = self.ex.pending()
        held = {p["mint"].lower() for p in ledger.open_positions(conn, self.book)}
        i_tbl = self.spec.t("intents")
        lots_tbl = self.spec.t("base_lots")
        give_up = self._sweep_give_up()
        for r in conn.execute(
            f"""SELECT p.mint, any_value(p.pool) AS pool, any_value(p.quote_asset) AS quote_asset,
                       (SELECT count(*) FROM {i_tbl} i WHERE i.kind = 'sweep' AND i.state IN ('failed', 'aborted')
                          AND lower(i.token) = lower(p.mint) AND i.created_at > max(p.closed_at)) AS failed
                FROM positions p WHERE p.book = %s AND p.forced_exit_kind = 'dead_bag' AND p.closed_at > %s GROUP BY p.mint""",
            (self.book, m1 - timedelta(days=7)),
        ).fetchall():
            if r["mint"].lower() in held or r["mint"].lower() in inflight or r["failed"] >= give_up:
                continue
            amt = self.wallet.balance_of(r["mint"])
            if amt > 0:
                n += self.ex.submit(self._request_cls(
                    kind="sweep", token=r["mint"], quote_asset=r["quote_asset"] or ZERO, amount_in=amt,
                    slippage_bps=config.SLIPPAGE_FORCED_BPS, max_slippage_bps=config.SLIPPAGE_FORCED_BPS,
                    pool=pool_of(conn, self.spec, r["pool"]), forced_kind="dead_bag_sweep",
                ))
        min_sweep = self.spec.min_sweep()
        for lot in self._open_lots(conn):
            if lot["asset"] == self.spec.u or lot["asset"].lower() in inflight:
                continue
            mark, _ = self._base_mark(conn, lot["asset"])
            if mark is None or not math.isfinite(mark) or mark <= 0.0:
                log.warning("%s sweep: skipping lot %s (%s): missing or non-finite base mark (%r)",
                            self.LOG_NAME, lot["id"], lot["asset"], mark)
                continue
            value = int(lot["qty_raw"]) / 10 ** self._asset_decimals(conn, lot["asset"]) * mark
            if not math.isfinite(value):
                log.warning("%s sweep: skipping lot %s (%s): non-finite lot value (%r)",
                            self.LOG_NAME, lot["id"], lot["asset"], value)
                continue
            if value < min_sweep:
                conn.execute(f"UPDATE {lots_tbl} SET status = 'dust', closed_at = now() WHERE id = %s", (lot["id"],))
                continue
            n += self.ex.submit(self._request_cls(
                kind="liquidate", token=lot["asset"], quote_asset=ZERO, amount_in=int(lot["qty_raw"]),
                slippage_bps=config.SLIPPAGE_EXIT_BPS, max_slippage_bps=config.SLIPPAGE_FORCED_BPS,
                lot_id=int(lot["id"]),
            ))
        return n

    def _reconcile_due(self) -> None:
        if time.monotonic() - self.last_reconcile < RECONCILE_S or self.ex.inflight() > 0:
            return
        if not self.wallet.lock.acquire(blocking=False):
            return
        try:
            with chain_lock(self.spec.scope):
                self.last_reconcile = time.monotonic()
                try:
                    with transaction() as conn:
                        self.last_reconciled = A.reconcile(conn, self.spec, self.wallet)
                except Exception as e:
                    log.warning("%s reconcile failed: %s", self.spec.scope, str(e)[:160])
        finally:
            self.wallet.lock.release()

    def stop(self) -> None:
        self.ex.stop()
