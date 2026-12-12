"""Generalized serialized EVM swap executor (one intent at a time, eth_call simulated before signing)."""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from .. import config
from ..db.connection import transaction
from ..chain.evm import EvmRpcError
from . import accounting as A, router
from .spec import EvmChainSpec
from .wallet import EvmWallet, FeeTooHigh, SendFailed

log = logging.getLogger(__name__)
ZERO = "0x" + "00" * 20
RECEIPT_WAIT_S = 120.0
SIM_TRIES = 3


@dataclass
class EvmRequest:
    kind: str                                  # 'buy' | 'sell' | 'sweep'
    token: str
    quote_asset: str
    amount_in: int
    slippage_bps: float = 200.0
    max_slippage_bps: float = 800.0
    pool: dict | None = None
    decision_id: int | None = None
    position_id: int | None = None
    hold_s: float | None = None
    strategy: str | None = None
    forced_kind: str | None = None
    expected_price: float | None = None
    add: bool = False


@dataclass
class EvmResult:
    ok: bool
    intent_id: int | None = None
    position_id: int | None = None
    route: str | None = None
    realized: float | None = None
    error: str | None = None
    req: EvmRequest | None = None


def settle_tx(spec: EvmChainSpec, w: EvmWallet, tx: dict) -> None:
    rc = w.rpc.receipt(tx["hash"])
    if rc and rc.get("blockNumber"):
        with transaction() as conn:
            w.record_receipt(conn, int(tx["id"]), rc)
        return
    chain_n = w.rpc.tx_count(w.address, "latest")
    if chain_n > int(tx["nonce"]):
        with transaction() as conn:
            conn.execute(f"UPDATE {spec.t('txs')} SET status = 'replaced', updated_at = now() WHERE id = %s AND applied_at IS NULL", (int(tx["id"]),))
        return
    try:
        w.rpc.send_raw(tx["raw"])
    except EvmRpcError:
        pass


class EvmExecutor:
    def __init__(self, spec: EvmChainSpec, wallet: EvmWallet, *, planner=None, start: bool = True):
        self.spec = spec
        self.wallet = wallet
        self.planner = planner or (lambda account, tin, tout, amt, slip, rpc=None, pool=None: router.plan_swap(spec, account, tin, tout, amt, slip, rpc=rpc, pool=pool))
        self._q: queue.Queue[EvmRequest | None] = queue.Queue()
        self._done: queue.Queue[EvmResult] = queue.Queue()
        self._inflight = 0
        self._committed = 0
        self._mu = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start:
            self._thread = threading.Thread(target=self._loop, name=f"{spec.chain}_exec", daemon=True)
            self._thread.start()

    def submit(self, req: EvmRequest) -> None:
        with self._mu:
            self._inflight += 1
            if req.kind == "buy":
                self._committed += int(req.amount_in)
        self._q.put(req)

    def drain(self) -> list[EvmResult]:
        out = []
        while True:
            try:
                out.append(self._done.get_nowait())
            except queue.Empty:
                return out

    def inflight(self) -> int:
        with self._mu:
            return self._inflight

    def committed_wei(self) -> int:
        with self._mu:
            return self._committed

    def stop(self) -> None:
        self._stop.set(); self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            req = self._q.get()
            if req is None:
                break
            try:
                res = self.execute(req)
            except Exception as e:
                log.exception("%s executor error on %s %s", self.spec.chain, req.kind, req.token)
                res = EvmResult(False, error=str(e)[:200], req=req)
            finally:
                with self._mu:
                    self._inflight = max(0, self._inflight - 1)
                    if req.kind == "buy":
                        self._committed = max(0, self._committed - int(req.amount_in))
            self._done.put(res)

    def execute(self, req: EvmRequest) -> EvmResult:
        spec = self.spec; w = self.wallet; book = spec.market.live_book
        tin = ZERO if req.kind == "buy" else req.token.lower()
        tout = req.token.lower() if req.kind == "buy" else ZERO
        with transaction() as conn:
            it = conn.execute(
                f"INSERT INTO {spec.t('intents')} (book, decision_id, position_id, kind, token, quote_asset, amount_in_raw, state, committed_wei) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,'new',%s) RETURNING id",
                (book, req.decision_id, req.position_id, req.kind, req.token.lower(), req.quote_asset.lower(),
                 int(req.amount_in), int(req.amount_in) if req.kind == "buy" else 0)).fetchone()
            iid = int(it["id"])
        slip = float(req.slippage_bps); last_err = None; route_name = None
        with w.lock:
            for attempt in range(SIM_TRIES):
                try:
                    plan = self.planner(w.address, tin, tout, int(req.amount_in), slip, rpc=w.rpc, pool=req.pool)
                    route_name = plan.route
                    if req.kind == "buy" and req.expected_price and plan.expected_out > 0:
                        quoted_px = (req.amount_in / A.WEI) / (plan.expected_out / A.WEI)
                        if quoted_px > req.expected_price * (1.0 + config.MAX_ENTRY_CHASE):
                            last_err = f"price chased {(quoted_px / req.expected_price - 1) * 100:.1f}% above paper"
                            break
                    for tok_a, spender, amt in plan.approvals:
                        w.approve_exact(tok_a, spender, amt, intent_id=iid, position_id=req.position_id)
                    for pc in plan.pre_calls:
                        pr = w.send_and_wait(to=pc.to, data=pc.data, value=pc.value, kind=pc.kind, intent_id=iid, position_id=req.position_id)
                        if not pr.get("ok"):
                            raise SendFailed("pre-call failed")
                    # Always simulate the swap via eth_call before signing
                    w.simulate(plan.swap.to, plan.swap.data, plan.swap.value)
                    nat_before = w.balance(); tok_before = w.balance_of(req.token)
                    txr = w.send_and_wait(timeout_s=RECEIPT_WAIT_S, to=plan.swap.to, data=plan.swap.data, value=plan.swap.value,
                                          kind="swap", intent_id=iid, position_id=req.position_id, router=plan.swap.to,
                                          quote=plan.quote, build=plan.build)
                    if not txr.get("ok"):
                        last_err = "swap reverted" if txr.get("ok") is False else "swap timed out"
                        slip = min(req.max_slippage_bps, slip + config.SLIPPAGE_STEP_BPS)
                        continue
                    nat_after = w.balance(); tok_after = w.balance_of(req.token)
                    gas_wei = int(txr.get("fee_wei") or 0)
                    ts = datetime.now(timezone.utc)
                    with transaction() as conn:
                        conn.execute(f"UPDATE {spec.t('intents')} SET state = 'done', route = %s, min_out_raw = %s, updated_at = now() WHERE id = %s",
                                     (plan.route, int(plan.min_out), iid))
                        if req.kind == "buy":
                            spent_wei = max(0, nat_before - nat_after - gas_wei)
                            got_tok = max(0, tok_after - tok_before)
                            A.add_leg(conn, spec, intent_id=iid, tx_id=txr["id"], position_id=req.position_id, leg_no=1,
                                      asset_in=spec.u, asset_out=req.token.lower(), amount_in=spent_wei, amount_out=got_tok,
                                      native_in=spent_wei / A.WEI, native_out=None)
                            pid, real = A.book_buy(conn, spec, intent_id=iid, token=req.token.lower(), pool=(req.pool or {}).get("pool_id"),
                                                   quote_asset=req.quote_asset.lower(), native_spent_wei=spent_wei, tokens_raw=got_tok,
                                                   decision_id=req.decision_id, ts=ts, hold_s=req.hold_s, strategy=req.strategy, add=req.add)
                            return EvmResult(got_tok > 0, intent_id=iid, position_id=pid, route=plan.route, realized=real, req=req)
                        else:
                            got_nat = max(0, nat_after - nat_before + gas_wei)
                            sold_tok = max(0, tok_before - tok_after)
                            A.add_leg(conn, spec, intent_id=iid, tx_id=txr["id"], position_id=req.position_id, leg_no=1,
                                      asset_in=req.token.lower(), asset_out=spec.u, amount_in=sold_tok, amount_out=got_nat,
                                      native_in=None, native_out=got_nat / A.WEI)
                            if req.kind == "sweep":
                                real = A.book_sweep(conn, spec, intent_id=iid, position_id=int(req.position_id), native_in_wei=got_nat)
                            else:
                                pos = dict(conn.execute("SELECT * FROM positions WHERE id = %s", (req.position_id,)).fetchone())
                                real = A.book_sell(conn, spec, intent_id=iid, position=pos, native_in_wei=got_nat, tokens_sold_raw=sold_tok,
                                                   decision_id=req.decision_id, ts=ts, forced_kind=req.forced_kind)
                            return EvmResult(sold_tok > 0, intent_id=iid, position_id=req.position_id, route=plan.route, realized=real, req=req)
                except (router.NoRoute, FeeTooHigh, SendFailed, EvmRpcError) as e:
                    last_err = str(e)[:200]
                    slip = min(req.max_slippage_bps, slip + config.SLIPPAGE_STEP_BPS)
                    time.sleep(0.5)
        with transaction() as conn:
            conn.execute(f"UPDATE {spec.t('intents')} SET state = 'failed', route = %s, error = %s, updated_at = now() WHERE id = %s",
                         (route_name, last_err, iid))
            A.charge_gas(conn, spec, iid, req.position_id)
        return EvmResult(False, intent_id=iid, position_id=req.position_id, route=route_name, error=last_err, req=req)
