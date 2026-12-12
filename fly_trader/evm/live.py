"""Generalized live EVM mirror (``LiveMirrorBase`` subclass bound to any ``EvmChainSpec``)."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from .. import config
from ..agent import live_first, rails
from ..agent.live_mirror import LiveMirrorBase
from ..db.connection import transaction
from . import accounting as A
from .exec import ZERO, EvmExecutor, EvmRequest
from .rpc import EvmChainRpc
from .spec import EvmChainSpec
from .wallet import EvmWallet

log = logging.getLogger(__name__)
RECONCILE_S = 600.0


def pool_of(conn, spec: EvmChainSpec, pool_id: str | None) -> dict | None:
    if not pool_id:
        return None
    r = conn.execute(f"SELECT pool_id, token, currency0, currency1, fee, tick_spacing, hooks, quote_asset FROM {spec.t('pools')} WHERE pool_id = %s",
                     (pool_id,)).fetchone()
    return dict(r) if r else None


class EvmLiveMirror(LiveMirrorBase):
    log = log

    def __init__(self, spec: EvmChainSpec, horizon_s: float | None = None, executor: EvmExecutor | None = None):
        self.spec = spec
        self.book = spec.market.live_book
        self.mirror_book = spec.market.fly_book
        self.market = spec.market
        self.SOURCE = f"{spec.chain}_live"
        self.WALLET = f"wallet_{spec.u}"
        self.LOG_NAME = f"live {spec.chain}"
        self.ORDER = "intent"
        self.WHAT = f"live {spec.market.name}"
        if executor is None:
            executor = EvmExecutor(spec, EvmWallet(spec, EvmChainRpc(spec)))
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
        cost = sum(float(p["cost_sol"] or 0.0) for p in opens)
        return native + cost, max(0.0, native - committed)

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
                          slippage_bps=config.ENTRY_SLIPPAGE_BPS, max_slippage_bps=config.MAX_SLIPPAGE_BPS,
                          pool=p, decision_id=decision_id, hold_s=hold_s, strategy=strategy, expected_price=expected_price, add=add)

    def _make_sell(self, conn, pos: dict, *, forced_kind: str | None = None, decision_id: int | None = None, urgent: bool = False) -> EvmRequest:
        p = pool_of(conn, self.spec, pos.get("pool"))
        qa = pos.get("quote_asset") or (p or {}).get("quote_asset") or ZERO
        slip = config.FORCED_EXIT_SLIPPAGE_BPS if urgent else config.EXIT_SLIPPAGE_BPS
        return EvmRequest(kind="sell", token=pos["mint"].lower(), quote_asset=qa, amount_in=int(pos["qty"]),
                          slippage_bps=slip, max_slippage_bps=max(slip, config.MAX_SLIPPAGE_BPS),
                          pool=p, decision_id=decision_id, position_id=int(pos["id"]), strategy=pos.get("strategy"), forced_kind=forced_kind)

    def _mark(self, conn, now: datetime) -> dict:
        nat = self.wallet.balance()
        wm = A.wealth(conn, self.spec, nat)
        conn.execute("INSERT INTO wealth_marks (ts, book, cash_sol, positions_sol, wealth_sol, n_open) VALUES (%s,%s,%s,%s,%s,%s)",
                     (now, self.book, wm["native"], wm["positions"], wm["wealth"],
                      int(conn.execute("SELECT count(*) AS n FROM positions WHERE book = %s AND status = 'open'", (self.book,)).fetchone()["n"])))
        rails.check_drawdown(conn, wm["wealth"], self.market.circuit_id, self.market.kill_drawdown())
        return wm

    def _reconcile_due(self) -> None:
        if time.monotonic() - self.last_reconcile < RECONCILE_S or self.ex.inflight() > 0:
            return
        self.last_reconcile = time.monotonic()
        try:
            with transaction() as conn:
                self.last_reconciled = A.reconcile(conn, self.spec, self.wallet)
        except Exception as e:
            log.warning("%s reconcile failed: %s", self.spec.chain, str(e)[:160])
