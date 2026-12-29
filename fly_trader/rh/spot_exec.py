"""The RH Spot executor: swap intents for ``live_rh_spot``, one at a time, on the dedicated RH Spot ETH wallet.

Shares canonical pre-sim, pinned balance reads, independent output floor enforcement (``enforce_plan_floor``),
confirmation-safe settlement (``settle_tx_core``), and chain-scoped locking with ``evm/exec.py``, while persisting
strictly into ``rh_spot_*`` tables and recording outcomes strictly on Circuit 6 (``RH_SPOT_CIRCUIT``).
"""
from __future__ import annotations

import json
import logging
import queue
import threading
from dataclasses import asdict, fields

from .. import config
from ..agent import rails
from ..chain.evm import EvmRpcError
from ..db.apilog import record_event
from ..db.connection import transaction
from ..evm.exec import enforce_plan_floor, pre_sim_swap, read_balances_at, settle_tx_core
from ..evm.wallet import chain_lock
from ..execution import ledger
from ..markets import RH_SPOT_CIRCUIT
from . import kyber as K, mr_1h, router, spot_accounting as A
from .exec import (
    DUPLICATE,
    REBROADCAST_S,
    REFUSED,
    STOP_JOIN_S,
    TERMINAL,
    ZERO,
    PriceRan,
    RhRequest,
    RhResult,
    SwapReverted,
    _native,
)
from .wallet import KNOWN_TX_PHRASES, FeeTooHigh, NoReceipt, SendFailed

log = logging.getLogger(__name__)

__all__ = [
    "RhSpotExecutor",
    "RhRequest",
    "RhResult",
    "SwapReverted",
    "PriceRan",
    "ZERO",
    "REBROADCAST_S",
    "TERMINAL",
    "STOP_JOIN_S",
    "DUPLICATE",
    "REFUSED",
    "settle_tx",
]


class RhSpotExecutor:
    def __init__(self, wallet, planner=None, start: bool = True, recover: bool = True):
        self.wallet = wallet
        self.planner = planner or router.plan_swap
        self.q: queue.Queue = queue.Queue()
        self.results: list[RhResult] = []
        self._pending: dict[str, list[RhRequest]] = {}
        self._mu = threading.Lock()
        self._stop = threading.Event()
        self.thread = None
        self.on_done = None
        if recover:
            self.recover()
        if start:
            self.thread = threading.Thread(target=self._loop, name="rh-spot-exec", daemon=True)
            self.thread.start()

    # ---- queue
    def submit(self, req: RhRequest) -> bool:
        key = req.token.lower()
        with self._mu:
            q = self._pending.get(key)
            if self._stop.is_set() or (q and not (req.kind == "buy" and [r.kind for r in q] == ["sell"])):
                return False
            self._pending.setdefault(key, []).append(req)
        self.q.put(req)
        return True

    def pending(self) -> set[str]:
        with self._mu:
            return set(self._pending)

    def selling(self) -> set[str]:
        with self._mu:
            return {k for k, q in self._pending.items() if [r.kind for r in q] == ["sell"]}

    def committed_wei(self) -> int:
        with self._mu:
            return sum(r.amount_in for q in self._pending.values() for r in q if r.kind == "buy")

    def drain(self) -> list[RhResult]:
        with self._mu:
            out, self.results = self.results, []
        return out

    def _unqueue(self, req: RhRequest) -> None:
        key = req.token.lower()
        q = self._pending.get(key) or []
        i = next((i for i, r in enumerate(q) if r.kind == req.kind), None)
        if i is not None:
            q.pop(i)
        if not q:
            self._pending.pop(key, None)

    def _release(self, req: RhRequest) -> None:
        with self._mu:
            self._unqueue(req)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                req = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if self._stop.is_set():
                self._release(req)
                break
            try:
                res = self.execute(req)
            except Exception as e:
                log.exception("rh_spot %s %s could not be started", req.kind, req.token)
                res = RhResult(req, False, f"not started: {type(e).__name__}: {str(e)[:200]}")
            if (res.error or "").startswith("no receipt"):
                try:
                    self.recover()
                except Exception:
                    log.exception("rh_spot recovery after a missing receipt failed; the intent stays open until the next start")
            else:
                with self._mu:
                    self.results.append(res)
                    self._unqueue(req)
            if self.on_done is not None:
                try:
                    self.on_done(res)
                except Exception:
                    log.exception("rh_spot: the after-intent hook failed (the intent stands)")

    def stop(self, timeout: float = STOP_JOIN_S) -> None:
        self._stop.set()
        while True:
            try:
                self._release(self.q.get_nowait())
            except queue.Empty:
                break
        if self.thread is not None and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout)
            if self.thread.is_alive():
                log.error("rh_spot executor: intent in flight did not finish within %.0f s of stop", timeout)

    # ---- one intent
    def execute(self, req: RhRequest) -> RhResult:
        res = self._execute(req)
        self._circuit(res)
        return res

    def _circuit(self, res: RhResult) -> None:
        if res.request.kind not in ("buy", "sell") or (res.error or "").startswith("no receipt"):
            return
        if not res.ok and ((res.error or "").startswith((*REFUSED, "training wheels:")) or res.request.retry):
            return
        try:
            with transaction() as conn:
                if res.ok:
                    rails.record_success(conn, RH_SPOT_CIRCUIT)
                else:
                    rails.record_failure(conn, f"rh_spot {res.request.kind}: {res.error or 'failed'}"[:300], RH_SPOT_CIRCUIT)
        except Exception:
            log.exception("rh_spot: could not record intent outcome on circuit %d", RH_SPOT_CIRCUIT)

    def _execute(self, req: RhRequest) -> RhResult:
        with self.wallet.lock, chain_lock("rh_spot"):
            if req.kind == "buy":
                with transaction() as conn:
                    ok_live, why_live, _dep = mr_1h.can_trade_live(conn)
                    if not ok_live:
                        return RhResult(req, False, f"training wheels: {why_live}", retryable=False)
                    held = conn.execute(
                        "SELECT 1 FROM positions WHERE book = %s AND mint = %s AND status = 'open'",
                        (A.BOOK, req.token.lower()),
                    ).fetchone()
                if held and not req.add:
                    return RhResult(req, False, "held: the live spot book still holds this token", retryable=True)
                if req.add and not held:
                    return RhResult(req, False, "held: the position this add was for is closed", retryable=False)
            iid = self._open_intent(req)
            if iid is None:
                return RhResult(req, False, DUPLICATE)
            try:
                if req.kind == "buy":
                    return self._buy(req, iid)
                return self._sell(req, iid)
            except NoReceipt as e:
                return RhResult(req, False, f"no receipt: {e}", detail={"intent": iid})
            except Exception as e:
                log.warning("rh_spot %s %s failed: %s", req.kind, req.token, e)
                with transaction() as conn:
                    mined = conn.execute(
                        "SELECT count(*) AS n FROM rh_spot_txs WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok'",
                        (iid,),
                    ).fetchone()["n"]
                    unsettled = conn.execute(
                        "SELECT count(*) AS n FROM rh_spot_txs WHERE intent_id = %s AND kind IN ('approve', 'swap') "
                        "AND status IN ('signed', 'sent', 'broadcast_unknown')",
                        (iid,),
                    ).fetchone()["n"]
                if unsettled:
                    return RhResult(req, False, f"no receipt: {str(e)[:250]}", detail={"intent": iid})
                if mined:
                    res = self._finish(req, iid, "partial")
                    res.error = res.error or str(e)[:300]
                    return res
                with transaction() as conn:
                    conn.execute("UPDATE rh_spot_intents SET state = 'failed', error = %s, updated_at = now() WHERE id = %s", (str(e)[:300], iid))
                    gas = A.charge_gas(conn, iid, req.position_id if req.kind == "sell" else None)
                    conn.execute(
                        "UPDATE rh_spot_txs SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')",
                        (iid,),
                    )
                return RhResult(req, False, str(e)[:300], detail={"gas_eth": gas}, retryable=req.kind == "buy")

    def _open_intent(self, req: RhRequest) -> int | None:
        assets = [req.token] + ([] if _native(req.quote_asset) else [req.quote_asset])
        pre = {"native": self.wallet.balance(), **{a.lower(): self.wallet.balance_of(a) for a in assets}}
        committed = req.amount_in if req.kind == "buy" else 0
        with transaction() as conn:
            if req.retry and conn.execute(
                "SELECT 1 FROM rh_spot_intents WHERE kind = %s AND state NOT IN ('failed', 'aborted') "
                "AND (decision_id = %s OR (plan->'req'->>'decision_id')::bigint = %s) LIMIT 1",
                (req.kind, req.decision_id, req.decision_id),
            ).fetchone():
                return None
            r = conn.execute(
                "INSERT INTO rh_spot_intents (book, decision_id, position_id, kind, token, quote_asset, amount_in_raw, committed_wei, plan) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT (decision_id, kind) WHERE decision_id IS NOT NULL DO NOTHING RETURNING id",
                (A.BOOK, None if req.retry else req.decision_id, req.position_id, req.kind, req.token.lower(),
                 (req.quote_asset or ZERO).lower(), req.amount_in, committed,
                 json.dumps({"req": asdict(req), "pre": {k: str(v) for k, v in pre.items()}})),
            ).fetchone()
        return int(r["id"]) if r else None

    def _route(self, iid: int, route: str, state: str | None = None) -> None:
        with transaction() as conn:
            conn.execute(
                "UPDATE rh_spot_intents SET route = %s, state = COALESCE(%s, state), attempts = attempts + 1, updated_at = now() WHERE id = %s",
                (route, state, iid),
            )

    def _run_plan(self, plan, iid: int, position_id: int | None, *, liquidation: bool = False) -> dict:
        pre_sim_swap(self.wallet, plan)
        for token, spender, amt in plan.approvals:
            self.wallet.approve_exact(token, spender, amt, intent_id=iid, position_id=position_id, liquidation=liquidation)
        for c in plan.pre_calls:
            r = self.wallet.send_and_wait(
                to=c.to, data=c.data, value=c.value, kind=c.kind,
                intent_id=iid, position_id=position_id, liquidation=liquidation,
            )
            if r.get("ok") is None:
                raise NoReceipt(r["hash"], tx_hash=r["hash"], tx_id=r.get("id"))
            if not r["ok"]:
                raise SwapReverted(f"{c.kind} before the swap reverted")
        if plan.approvals or plan.pre_calls:
            try:
                self.wallet.simulate(plan.swap.to, plan.swap.data, plan.swap.value)
            except EvmRpcError as e:
                raise SwapReverted(f"simulation: {str(e)[:200]}") from None
        r = self.wallet.send_and_wait(
            to=plan.swap.to, data=plan.swap.data, value=plan.swap.value, kind="swap",
            intent_id=iid, position_id=position_id, router=plan.route, quote=plan.quote, build=plan.build,
            liquidation=liquidation,
        )
        if r.get("ok") is None:
            raise NoReceipt(r["hash"], tx_hash=r["hash"], tx_id=r.get("id"))
        if not r["ok"]:
            raise SwapReverted(f"swap {r['hash']} reverted")
        return r

    def _plan(self, token_in: str, token_out: str, amount: int, slip: float, pool: dict | None):
        return self.planner(self.wallet.address, token_in, token_out, amount, slip, rpc=self.wallet.rpc, pool=pool)

    def _check_floor(self, plan, token_in: str, token_out: str, amount_in: int, slip_bps: float, req: RhRequest, pool: dict | None, *, require_floor: bool = True) -> int | None:
        return enforce_plan_floor(
            self.wallet, plan,
            token_in=token_in, token_out=token_out, amount_in=amount_in,
            max_slippage_bps=max(float(slip_bps), float(req.max_slippage_bps)),
            req=req, book=A.BOOK, pool=pool, spec=None,
            require_floor=require_floor, native_label="ETH",
        )

    def _ladder(self, req: RhRequest) -> list[float]:
        out, s = [], float(req.slippage_bps)
        while s < req.max_slippage_bps:
            out.append(s)
            if config.SLIPPAGE_STEP_BPS <= 0:
                break
            s += config.SLIPPAGE_STEP_BPS
        return out + [float(req.max_slippage_bps)]

    def _price_guard(self, req: RhRequest, amount_in: int, tokens_out: int) -> None:
        if not req.ref_price:
            return
        px = (amount_in / A.WEI) / (tokens_out / 10 ** req.decimals) if tokens_out > 0 else float("inf")
        if px > req.ref_price * (1.0 + config.MAX_ENTRY_CHASE):
            raise PriceRan(
                f"price ran: quoted {px:.6g} ETH per token, {px / req.ref_price - 1:+.1%} over the decision's {req.ref_price:.6g} "
                f"(at most +{config.MAX_ENTRY_CHASE:.0%})"
            )

    def _buy(self, req: RhRequest, iid: int) -> RhResult:
        eth_q = _native(req.quote_asset)
        last = None
        for slip in self._ladder(req):
            try:
                plan = self._plan(K.NATIVE, req.token, req.amount_in, slip, req.pool if eth_q else None)
            except router.NoRoute:
                if eth_q:
                    raise
                return self._buy_two_leg(req, iid)
            self._price_guard(req, req.amount_in, plan.expected_out)
            self._check_floor(plan, K.NATIVE, req.token, req.amount_in, slip, req, req.pool if eth_q else None, require_floor=False)
            self._route(iid, plan.route, "leg1")
            try:
                self._run_plan(plan, iid, None, liquidation=False)
                return self._finish(req, iid, plan.route)
            except SwapReverted as e:
                last = e
                log.info("rh_spot buy %s reverted at %.0f bps: %s", req.token, slip, e)
        raise last or SwapReverted("no attempt")

    def _buy_two_leg(self, req: RhRequest, iid: int) -> RhResult:
        p1 = self._plan(K.NATIVE, req.quote_asset, req.amount_in, req.slippage_bps, None)
        if req.ref_price:
            self._price_guard(
                req, req.amount_in,
                self._plan(req.quote_asset, req.token, p1.expected_out, req.slippage_bps, req.pool).expected_out,
            )
        self._route(iid, "two_leg", "leg1")
        self._run_plan(p1, iid, None, liquidation=False)
        bal_base = int(self.wallet.balance_of(req.quote_asset))
        got = min(bal_base, bal_base - self._pre(iid).get(req.quote_asset.lower(), 0))
        self._route(iid, "two_leg", "leg2")
        err = None
        if got > 0:
            for slip in self._ladder(req):
                try:
                    p2 = self._plan(req.quote_asset, req.token, got, slip, req.pool)
                    self._check_floor(p2, req.quote_asset, req.token, got, slip, req, req.pool, require_floor=True)
                    self._run_plan(p2, iid, None, liquidation=False)
                    return self._finish(req, iid, "two_leg")
                except SwapReverted as e:
                    err = e
                    log.info("rh_spot two-leg buy %s: meme leg reverted at %.0f bps: %s", req.token, slip, e)
                except (router.NoRoute, EvmRpcError, K.KyberError) as e:
                    err = e
                    break
        else:
            err = SwapReverted("base leg delivered 0 quote tokens")
        log.warning("rh_spot two-leg buy of %s stopped after base leg: %s", req.token, err)
        if got > 0:
            try:
                p_ref = self._plan(req.quote_asset, K.NATIVE, got, config.SLIPPAGE_FORCED_BPS, None)
                self._check_floor(p_ref, req.quote_asset, K.NATIVE, got, config.SLIPPAGE_FORCED_BPS, req, None, require_floor=True)
                self._run_plan(p_ref, iid, None, liquidation=True)
            except (SwapReverted, router.NoRoute, EvmRpcError, K.KyberError) as e2:
                log.warning("rh_spot: returning base of %s to ETH failed too (%s): stays a lot", req.token, e2)
        return self._finish(req, iid, "two_leg")

    def _sell(self, req: RhRequest, iid: int) -> RhResult:
        live_bal = int(self.wallet.balance_of(req.token))
        sell_amt = min(int(req.amount_in), live_bal)
        if sell_amt < int(req.amount_in):
            log.warning("rh_spot %s %s: clamping sell qty from %d to on-chain balanceOf %d",
                        req.kind, req.token, req.amount_in, live_bal)
        if sell_amt <= 0:
            raise SwapReverted(f"cannot sell {req.token}: on-chain balanceOf is 0 (requested {req.amount_in})")
        eth_q = _native(req.quote_asset) or req.kind == "liquidate"
        last = None
        pool_use = req.pool if eth_q and req.kind != "liquidate" else None
        for slip in self._ladder(req):
            try:
                plan = self._plan(req.token, K.NATIVE, sell_amt, slip, pool_use)
            except router.NoRoute:
                if eth_q:
                    raise
                return self._sell_two_leg(req, iid, sell_amt)
            self._check_floor(plan, req.token, K.NATIVE, sell_amt, slip, req, pool_use, require_floor=True)
            self._route(iid, plan.route, "leg1")
            try:
                self._run_plan(plan, iid, req.position_id, liquidation=True)
                return self._finish(req, iid, plan.route)
            except SwapReverted as e:
                last = e
                log.info("rh_spot sell %s reverted at %.0f bps: %s", req.token, slip, e)
        raise last or SwapReverted("no attempt")

    def _sell_two_leg(self, req: RhRequest, iid: int, sell_amt: int | None = None) -> RhResult:
        amt = int(sell_amt) if sell_amt is not None else min(int(req.amount_in), int(self.wallet.balance_of(req.token)))
        if amt <= 0:
            raise SwapReverted(f"cannot sell {req.token}: on-chain balanceOf is 0 (requested {req.amount_in})")
        self._route(iid, "two_leg", "leg1")
        p1 = self._plan(req.token, req.quote_asset, amt, req.max_slippage_bps, req.pool)
        self._check_floor(p1, req.token, req.quote_asset, amt, req.max_slippage_bps, req, req.pool, require_floor=True)
        self._run_plan(p1, iid, req.position_id, liquidation=True)
        bal_base = int(self.wallet.balance_of(req.quote_asset))
        got = min(bal_base, bal_base - self._pre(iid).get(req.quote_asset.lower(), 0))
        self._route(iid, "two_leg", "leg2")
        if got > 0:
            try:
                p2 = self._plan(req.quote_asset, K.NATIVE, got, req.max_slippage_bps, None)
                self._check_floor(p2, req.quote_asset, K.NATIVE, got, req.max_slippage_bps, req, None, require_floor=True)
                self._run_plan(p2, iid, req.position_id, liquidation=True)
            except (SwapReverted, router.NoRoute, EvmRpcError, K.KyberError) as e:
                log.warning("rh_spot two-leg sale of %s: base leg failed (%s); kept as a lot", req.token, e)
        return self._finish(req, iid, "two_leg")

    def _pre(self, iid: int) -> dict:
        with transaction() as conn:
            r = conn.execute("SELECT plan FROM rh_spot_intents WHERE id = %s", (iid,)).fetchone()
        return {k: int(v) for k, v in (r["plan"] or {}).get("pre", {}).items()}

    # ---- measure and book
    def _finish(self, req: RhRequest, iid: int, route: str | None) -> RhResult:
        pre = self._pre(iid)
        tok = req.token.lower()
        base = None if _native(req.quote_asset) or req.kind == "liquidate" else req.quote_asset.lower()
        with transaction() as conn:
            blk_r = conn.execute(
                "SELECT max(block) AS b FROM rh_spot_txs WHERE intent_id = %s AND status IN ('mined_ok', 'reverted') AND block IS NOT NULL",
                (iid,),
            ).fetchone()
            rc_block = hex(int(blk_r["b"])) if blk_r and blk_r["b"] is not None else None
            swap_hashes = [
                r["hash"] for r in conn.execute(
                    "SELECT hash FROM rh_spot_txs WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok' ORDER BY id",
                    (iid,),
                ).fetchall()
            ]
        # Perform ALL RPC reads strictly BEFORE opening the Postgres booking transaction.
        toks_read = [tok] + ([base] if base else [])
        post_native, post_bals = read_balances_at(self.wallet, toks_read, rc_block)
        post_tok = post_bals[tok]
        post_base = post_bals[base] if base else 0
        receipts_tok = self._receipt_tokens(swap_hashes, tok)
        with transaction() as conn:
            now = A._db_now(conn)
            gas = A.intent_gas_wei(conn, iid)
            eth_delta = post_native - pre["native"] + gas
            tok_delta = post_tok - pre.get(tok, 0)
            base_left = (post_base - pre.get(base, 0)) if base else 0
            swaps = conn.execute(
                "SELECT id, hash FROM rh_spot_txs WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok' ORDER BY id",
                (iid,),
            ).fetchall()
            tx_id = int(swaps[-1]["id"]) if swaps else None
            left_eth = 0.0
            if base_left > 0:
                mark, _ = A.base_mark(conn, base)
                left_eth = base_left / 10 ** A._decimals(conn, base) * (mark or 0.0)
            realized = None
            pid = req.position_id
            if req.kind == "buy":
                raw_spent = -eth_delta
                if raw_spent < 0:
                    log.warning("rh_spot intent %d: negative eth spent (%d wei); clamping to 0", iid, raw_spent)
                spent = max(0, raw_spent)
                A.add_leg(
                    conn, intent_id=iid, tx_id=tx_id, position_id=None, leg_no=1,
                    asset_in=A.NATIVE, asset_out=tok, amount_in=spent, amount_out=max(tok_delta, 0),
                    eth_in=spent / A.WEI, eth_out=None,
                )
                if base_left > 0:
                    A.open_lot(conn, asset=base, qty_raw=base_left, basis_eth=left_eth, source="stray", intent_id=iid)
                net_spent = max(0, int(spent - left_eth * A.WEI))
                pid, realized = A.book_buy(
                    conn, intent_id=iid, token=tok, pool=(req.pool or {}).get("pool_id"),
                    quote_asset=(req.quote_asset or ZERO).lower(), eth_spent_wei=net_spent,
                    tokens_raw=max(tok_delta, 0), decision_id=req.decision_id, ts=now,
                    hold_s=req.hold_s, strategy=req.strategy, decimals=req.decimals, add=req.add,
                )
            else:
                sold = -tok_delta
                A.add_leg(
                    conn, intent_id=iid, tx_id=tx_id, position_id=req.position_id, leg_no=1,
                    asset_in=tok, asset_out=A.NATIVE, amount_in=max(sold, 0),
                    amount_out=max(eth_delta, 0), eth_in=None, eth_out=max(eth_delta, 0) / A.WEI,
                )
                if req.kind == "liquidate" and req.lot_id is not None:
                    realized = A.liquidate_lot(conn, req.lot_id, max(eth_delta, 0) / A.WEI, gas / A.WEI)
                elif req.kind == "sweep" and (pid := ledger.last_dead_bag(conn, A.BOOK, tok)) is not None:
                    if base_left > 0:
                        A.open_lot(conn, asset=base, qty_raw=base_left, basis_eth=left_eth, source="exit_leg", position_id=pid, intent_id=iid)
                    realized = A.book_sweep(conn, intent_id=iid, position_id=pid, eth_in_wei=max(eth_delta, 0), lot_value_eth=left_eth)
                elif req.position_id is not None:
                    pos = next((p for p in ledger.open_positions(conn, A.BOOK) if int(p["id"]) == req.position_id), None)
                    if pos is not None:
                        if base_left > 0:
                            A.open_lot(conn, asset=base, qty_raw=base_left, basis_eth=left_eth, source="exit_leg", position_id=req.position_id, intent_id=iid)
                        realized = A.book_sell(
                            conn, intent_id=iid, position=pos, eth_in_wei=max(eth_delta, 0),
                            tokens_sold_raw=max(sold, 0), decision_id=req.decision_id, ts=now,
                            forced_kind=req.forced_kind, lot_value_eth=left_eth,
                        )
            ok = (tok_delta > 0) if req.kind == "buy" else (tok_delta < 0 or req.kind == "liquidate")
            conn.execute(
                "UPDATE rh_spot_intents SET state = %s, position_id = COALESCE(%s, position_id), updated_at = now() WHERE id = %s",
                ("done" if ok else "aborted", pid, iid),
            )
            conn.execute(
                "UPDATE rh_spot_txs SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')",
                (iid,),
            )
        if receipts_tok is not None and receipts_tok != tok_delta and req.kind != "liquidate":
            record_event(
                "warning", "rh_spot_live",
                f"{tok}: balance moved {tok_delta} but receipts' Transfer logs say {receipts_tok} (fee-on-transfer or foreign transfer)",
                {"intent": iid},
            )
        return RhResult(
            req, ok, None if ok else "no tokens moved", position_id=pid, realized=realized, route=route,
            detail={"eth_delta_wei": eth_delta, "token_delta": tok_delta, "gas_wei": gas, "base_left": base_left},
        )

    def _receipt_tokens(self, swap_hashes: list[str], token: str) -> int | None:
        if not swap_hashes:
            return None
        n = 0
        try:
            for h in swap_hashes:
                rc = self.wallet.rpc.receipt(h)
                if rc is None:
                    return None
                n += A.transfer_delta(rc, token, self.wallet.address)
            return n
        except EvmRpcError as e:
            log.warning("rh_spot _receipt_tokens RPC error for %s: %s; proceeding with balance delta", token, e)
            return None

    # ---- crash recovery
    def recover(self) -> dict:
        valid_fields = {f.name for f in fields(RhRequest)}
        out = {"txs": 0, "intents": 0}
        with self.wallet.lock, chain_lock("rh_spot"):
            with transaction() as conn:
                if hasattr(self.wallet, "verify_reorgs"):
                    self.wallet.verify_reorgs(conn)
                txs = [dict(r) for r in conn.execute(
                    "SELECT * FROM rh_spot_txs WHERE from_addr = %s AND applied_at IS NULL "
                    "AND status IN ('signed', 'sent', 'broadcast_unknown') "
                    "ORDER BY nonce, (CASE WHEN kind = 'cancel' THEN 1 ELSE 0 END), id",
                    (self.wallet.address,),
                ).fetchall()]
            for tx in txs:
                settle_tx(self.wallet, tx)
                out["txs"] += 1
            with transaction() as conn:
                intents = [dict(r) for r in conn.execute(
                    "SELECT * FROM rh_spot_intents WHERE book = %s AND state NOT IN ('done', 'failed', 'aborted') ORDER BY id",
                    (A.BOOK,),
                ).fetchall()]
            for it in intents:
                saved = (it["plan"] or {}).get("req") or {"kind": it["kind"], "token": it["token"]}
                req = RhRequest(**{k: v for k, v in saved.items() if k in valid_fields})
                with transaction() as conn:
                    mined = conn.execute(
                        "SELECT count(*) AS n FROM rh_spot_txs WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok'",
                        (it["id"],),
                    ).fetchone()["n"]
                    unsettled = conn.execute(
                        "SELECT count(*) AS n FROM rh_spot_txs WHERE intent_id = %s AND kind IN ('approve', 'swap') "
                        "AND status IN ('signed', 'sent', 'broadcast_unknown')",
                        (it["id"],),
                    ).fetchone()["n"]
                if unsettled:
                    log.warning("rh_spot recover: intent %s still has %d unsettled tx(s); keeping open", it["id"], unsettled)
                    continue
                if mined:
                    res = self._finish(req, int(it["id"]), it.get("route"))
                else:
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE rh_spot_intents SET state = 'failed', error = 'recovered: no swap mined', updated_at = now() WHERE id = %s",
                            (it["id"],),
                        )
                        A.charge_gas(conn, int(it["id"]), req.position_id if req.kind == "sell" else None)
                        conn.execute(
                            "UPDATE rh_spot_txs SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')",
                            (it["id"],),
                        )
                    res = RhResult(req, False, "recovered: no swap mined")
                with self._mu:
                    self.results.append(res)
                    self._unqueue(req)
                out["intents"] += 1
        if out["txs"] or out["intents"]:
            record_event("warning", "rh_spot_live", "recovered unfinished RH Spot transactions/intents", out)
        return out


def settle_tx(w, tx: dict) -> None:
    """Settle one unconfirmed ``rh_spot_txs`` row safely. Under the wallet's lock."""
    settle_tx_core(
        w, tx,
        tx_table="rh_spot_txs",
        flow_table="rh_spot_wallet_flows",
        confirmations=config.RH_CONFIRMATIONS,
        source="rh_spot_live",
    )
