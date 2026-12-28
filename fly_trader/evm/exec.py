"""Generalized serialized EVM swap executor unified onto the canonical safety invariants of ``rh/exec.py``."""
from __future__ import annotations

import json
import logging
import queue
import threading
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone

from .. import config
from ..agent import rails
from ..chain.evm import EvmRpcError, keccak256
from ..db.apilog import record_event
from ..db.connection import transaction
from ..execution import ledger
from . import accounting as A, kyber as K, router
from .spec import EvmChainSpec
from .wallet import KNOWN_TX_PHRASES, EvmWallet, FeeTooHigh, NoReceipt, SendFailed

log = logging.getLogger(__name__)
ZERO = "0x" + "00" * 20
RECEIPT_WAIT_S = 120.0
REBROADCAST_S = 300.0
STOP_JOIN_S = 120.0
DUPLICATE = "this decision already has an intent"
REFUSED = ("price ran", "held:", DUPLICATE)
_ALLOWANCE_REVERT_HINTS = (
    "invalid argument", "too many arguments", "unsupported", "state override",
    "allowance", "permit", "transfer_from", "transferfrom", "stf",
    "0xfb8f41b2", "0x7939f424", "0xd81b2f2e",
)


class SwapReverted(RuntimeError):
    pass


class PriceRan(RuntimeError):
    pass


@dataclass
class EvmRequest:
    kind: str                                  # 'buy' | 'sell' | 'sweep'
    token: str
    quote_asset: str
    amount_in: int = 0
    slippage_bps: float = 200.0
    max_slippage_bps: float = 800.0
    pool: dict | None = None
    decision_id: int | None = None
    position_id: int | None = None
    lot_id: int | None = None
    hold_s: float | None = None
    strategy: str | None = None
    forced_kind: str | None = None
    decimals: int = 18
    ref_price: float | None = None
    expected_price: float | None = None
    retry: int = 0
    add: bool = False


@dataclass
class EvmResult:
    ok: bool
    intent_id: int | None = None
    position_id: int | None = None
    route: str | None = None
    realized: float | None = None
    error: str | None = None
    request: EvmRequest | None = None
    req: EvmRequest | None = None
    retryable: bool = False
    detail: dict | None = None

    def __post_init__(self) -> None:
        r = self.request if self.request is not None else self.req
        self.request = r
        self.req = r
        if self.detail is None:
            self.detail = {}


def _native(a: str | None) -> bool:
    return (a or ZERO).lower() in (ZERO, K.NATIVE)


def _allowance_override(wallet, plan) -> dict | None:
    if not plan.approvals or plan.pre_calls:
        return None
    overrides: dict = {}
    owner_b = bytes(12) + bytes.fromhex(wallet.address.lower()[2:])
    for tok, spender, amt in plan.approvals:
        spender_b = bytes(12) + bytes.fromhex(spender.lower()[2:])
        inner = keccak256(owner_b + (1).to_bytes(32, "big"))
        slot = "0x" + keccak256(spender_b + inner).hex()
        overrides.setdefault(tok.lower(), {"stateDiff": {}})["stateDiff"][slot] = "0x" + format(int(amt), "064x")
    return overrides


def pre_sim_swap(wallet, plan) -> None:
    """Simulate ``plan.swap`` BEFORE broadcasting ``approve_exact()`` or ``pre_calls``."""
    if not plan.approvals and not plan.pre_calls:
        try:
            wallet.simulate(plan.swap.to, plan.swap.data, plan.swap.value)
        except EvmRpcError as e:
            raise SwapReverted(f"simulation: {str(e)[:200]}") from None
        return
    overrides = _allowance_override(wallet, plan)
    try:
        wallet.simulate(plan.swap.to, plan.swap.data, plan.swap.value, state_overrides=overrides)
    except EvmRpcError as e:
        msg = (e.message or str(e)).lower()
        if overrides is None or e.code == -32602 or any(h in msg for h in _ALLOWANCE_REVERT_HINTS):
            log.info("pre-approve swap simulation inconclusive (%s); falling back to post-approve simulation", msg[:120])
            return
        raise SwapReverted(f"pre-approve simulation: {str(e)[:200]}") from None


def read_balances_at(wallet, tokens: list[str], block_hex: str | None) -> tuple[int, dict[str, int]]:
    """Read native + ERC-20 balances pinned to ``block_hex`` (falling back to 'latest' if archive state is absent)."""
    tag = block_hex or "latest"
    try:
        nat = wallet.balance(tag)
        bals = {t.lower(): wallet.balance_of(t, block=tag) for t in tokens}
        return nat, bals
    except EvmRpcError as e:
        if tag != "latest":
            log.warning("balance read at %s failed (%s); falling back to latest", tag, e)
            nat = wallet.balance("latest")
            bals = {t.lower(): wallet.balance_of(t, block="latest") for t in tokens}
            return nat, bals
        raise


def settle_tx(spec: EvmChainSpec, w: EvmWallet, tx: dict) -> None:
    """Settle one unconfirmed transaction safely without premature 'replaced' marks or FeeTooHigh crashes."""
    rpc = w.rpc; tbl = spec.t("txs")
    rc = rpc.receipt(tx["hash"])
    if rc is not None and rc.get("blockNumber"):
        with transaction() as conn:
            w.record_receipt(conn, int(tx["id"]), rc)
        return
    if rpc.tx_count(w.address, "latest") > int(tx["nonce"]):
        rc_chk = rpc.receipt(tx["hash"])
        with transaction() as conn:
            if rc_chk is not None and rc_chk.get("blockNumber"):
                w.record_receipt(conn, int(tx["id"]), rc_chk)
            else:
                conn.execute(f"UPDATE {tbl} SET status = 'replaced', applied_at = now(), updated_at = now() WHERE id = %s AND applied_at IS NULL",
                             (int(tx["id"]),))
        return
    created_at = tx.get("created_at")
    age = (datetime.now(timezone.utc) - created_at).total_seconds() if created_at is not None else 0.0
    if age < REBROADCAST_S:
        try:
            rpc.send_raw(tx["raw"])
        except EvmRpcError as e:
            msg = (e.message or "").lower()
            if not any(p in msg for p in KNOWN_TX_PHRASES):
                log.warning("%s rebroadcast of %s failed: %s", spec.chain, tx["hash"], e)
        rc = w.wait(tx["hash"], timeout_s=60.0)
        if rc is not None:
            with transaction() as conn:
                w.record_receipt(conn, int(tx["id"]), rc)
            return
    try:
        c = w.cancel(int(tx["nonce"]), int(tx.get("max_fee_wei") or 0))
    except (FeeTooHigh, SendFailed) as e:
        log.error("%s settle_tx: could not cancel %s (nonce %s): %s; leaving status sent", spec.chain, tx["hash"], tx["nonce"], e)
        record_event("error", f"{spec.chain}_live", f"could not cancel stuck tx {tx['hash']}: {type(e).__name__}",
                     {"tx_id": tx["id"], "nonce": tx["nonce"], "error": str(e)[:200]})
        return
    with transaction() as conn:
        conn.execute(f"UPDATE {tbl} SET intent_id = %s, position_id = %s WHERE id = %s",
                     (tx.get("intent_id"), tx.get("position_id"), c["id"]))
    rc_c = w.wait(c["hash"], timeout_s=120.0)
    rc = rpc.receipt(tx["hash"])
    with transaction() as conn:
        if rc_c is not None and rc_c.get("blockNumber"):
            w.record_receipt(conn, int(c["id"]), rc_c)
        if rc is not None and rc.get("blockNumber"):
            w.record_receipt(conn, int(tx["id"]), rc)
        elif rc_c is not None and rc_c.get("blockNumber"):
            conn.execute(f"UPDATE {tbl} SET status = 'replaced', applied_at = now(), updated_at = now() WHERE id = %s AND applied_at IS NULL",
                         (int(tx["id"]),))
        elif rpc.tx_count(w.address, "latest") > int(tx["nonce"]):
            rc2 = rpc.receipt(tx["hash"])
            if rc2 is not None and rc2.get("blockNumber"):
                w.record_receipt(conn, int(tx["id"]), rc2)
            else:
                conn.execute(f"UPDATE {tbl} SET status = 'replaced', applied_at = now(), updated_at = now() WHERE id = %s AND applied_at IS NULL",
                             (int(tx["id"]),))
        else:
            log.warning("%s settle_tx: %s cancel unconfirmed and nonce not consumed; staying sent", spec.chain, tx["hash"])


class EvmExecutor:
    def __init__(self, spec: EvmChainSpec, wallet: EvmWallet, *, planner=None, start: bool = True, recover: bool = True):
        self.spec = spec
        self.wallet = wallet
        self.planner = planner or (lambda account, tin, tout, amt, slip, rpc=None, pool=None: router.plan_swap(spec, account, tin, tout, amt, slip, rpc=rpc, pool=pool))
        self._q: queue.Queue[EvmRequest | None] = queue.Queue()
        self._done: queue.Queue[EvmResult] = queue.Queue()
        self._pending: dict[str, list[EvmRequest]] = {}
        self._mu = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.on_done = None
        if recover:
            self.recover()
        if start:
            self._thread = threading.Thread(target=self._loop, name=f"{spec.chain}_exec", daemon=True)
            self._thread.start()

    def submit(self, req: EvmRequest) -> bool:
        key = req.token.lower()
        with self._mu:
            q = self._pending.get(key)
            if self._stop.is_set() or (q and not (req.kind == "buy" and [r.kind for r in q] == ["sell"])):
                return False
            self._pending.setdefault(key, []).append(req)
        self._q.put(req)
        return True

    def pending(self) -> set[str]:
        with self._mu:
            return set(self._pending)

    def selling(self) -> set[str]:
        with self._mu:
            return {k for k, q in self._pending.items() if [r.kind for r in q] == ["sell"]}

    def drain(self) -> list[EvmResult]:
        out = []
        while True:
            try:
                out.append(self._done.get_nowait())
            except queue.Empty:
                return out

    def inflight(self) -> int:
        with self._mu:
            return sum(len(q) for q in self._pending.values())

    def committed_wei(self) -> int:
        with self._mu:
            return sum(int(r.amount_in) for q in self._pending.values() for r in q if r.kind == "buy")

    def _unqueue(self, req: EvmRequest) -> None:
        key = req.token.lower(); q = self._pending.get(key) or []
        i = next((i for i, r in enumerate(q) if r.kind == req.kind), None)
        if i is not None:
            q.pop(i)
        if not q:
            self._pending.pop(key, None)

    def _release(self, req: EvmRequest) -> None:
        with self._mu:
            self._unqueue(req)

    def stop(self, timeout: float = STOP_JOIN_S) -> None:
        self._stop.set()
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                self._release(item)
        self._q.put(None)
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                req = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if req is None:
                break
            if self._stop.is_set():
                self._release(req)
                break
            try:
                res = self.execute(req)
            except Exception as e:
                log.exception("%s executor error on %s %s", self.spec.chain, req.kind, req.token)
                res = EvmResult(False, error=str(e)[:200], request=req, retryable=False)
            if (res.error or "").startswith("no receipt"):
                try:
                    self.recover()
                except Exception:
                    log.exception("%s recovery after missing receipt failed; intent remains open", self.spec.chain)
            else:
                self._release(req)
                self._done.put(res)
            if self.on_done is not None:
                try:
                    self.on_done(res)
                except Exception:
                    log.exception("%s: the after-intent hook failed (the intent stands)", self.spec.chain)

    def _circuit(self, res: EvmResult) -> None:
        req = res.request
        if req is None or req.kind not in ("buy", "sell") or (res.error or "").startswith("no receipt"):
            return
        if not res.ok and ((res.error or "").startswith(REFUSED) or req.retry):
            return
        try:
            cid = self.spec.market.circuit_id
            with transaction() as conn:
                if res.ok:
                    rails.record_success(conn, cid)
                else:
                    rails.record_failure(conn, f"{self.spec.chain} {req.kind}: {res.error or 'failed'}"[:300], cid)
        except Exception:
            log.exception("%s: the intent's outcome could not be recorded on circuit %s", self.spec.chain, self.spec.market.circuit_id)

    def execute(self, req: EvmRequest) -> EvmResult:
        res = self._execute(req)
        self._circuit(res)
        return res

    def _execute(self, req: EvmRequest) -> EvmResult:
        spec = self.spec; book = spec.market.live_book; i_tbl = spec.t("intents"); t_tbl = spec.t("txs")
        with self.wallet.lock:
            if req.kind == "buy":
                with transaction() as conn:
                    held = conn.execute("SELECT 1 FROM positions WHERE book = %s AND mint = %s AND status = 'open'",
                                        (book, req.token.lower())).fetchone()
                if held and not req.add:
                    return EvmResult(False, error="held: the live book still holds this token", request=req, retryable=True)
                if req.add and not held:
                    return EvmResult(False, error="held: the position this add was for is closed", request=req, retryable=False)
            iid = self._open_intent(req)
            if iid is None:
                return EvmResult(False, error=DUPLICATE, request=req)
            try:
                if req.kind == "buy":
                    return self._buy(req, iid)
                return self._sell(req, iid)
            except NoReceipt as e:
                return EvmResult(False, intent_id=iid, error=f"no receipt: {e}", request=req, detail={"intent": iid})
            except Exception as e:
                log.warning("%s %s %s failed: %s", spec.chain, req.kind, req.token, e)
                with transaction() as conn:
                    mined = conn.execute(f"SELECT count(*) AS n FROM {t_tbl} WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok'", (iid,)).fetchone()["n"]
                    unsettled = conn.execute(f"SELECT count(*) AS n FROM {t_tbl} WHERE intent_id = %s AND kind IN ('approve', 'swap') AND status IN ('signed', 'sent')", (iid,)).fetchone()["n"]
                if unsettled:
                    return EvmResult(False, intent_id=iid, error=f"no receipt: {str(e)[:250]}", request=req, detail={"intent": iid})
                if mined:
                    res = self._finish(req, iid, "partial")
                    res.error = res.error or str(e)[:300]
                    return res
                with transaction() as conn:
                    conn.execute(f"UPDATE {i_tbl} SET state = 'failed', error = %s, updated_at = now() WHERE id = %s", (str(e)[:300], iid))
                    gas = A.charge_gas(conn, spec, iid, req.position_id if req.kind == "sell" else None)
                    conn.execute(f"UPDATE {t_tbl} SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')", (iid,))
                return EvmResult(False, intent_id=iid, position_id=req.position_id, error=str(e)[:300], request=req,
                                 detail={f"gas_{spec.u}": gas}, retryable=req.kind == "buy")

    def _open_intent(self, req: EvmRequest) -> int | None:
        spec = self.spec; i_tbl = spec.t("intents"); book = spec.market.live_book
        assets = [req.token] + ([] if _native(req.quote_asset) else [req.quote_asset])
        nat_pre, tok_pre = read_balances_at(self.wallet, assets, None)
        pre = {"native": nat_pre, **tok_pre}
        committed = int(req.amount_in) if req.kind == "buy" else 0
        with transaction() as conn:
            if req.retry and conn.execute(
                f"SELECT 1 FROM {i_tbl} WHERE kind = %s AND state NOT IN ('failed', 'aborted') "
                "AND (decision_id = %s OR (plan->'req'->>'decision_id')::bigint = %s) LIMIT 1",
                (req.kind, req.decision_id, req.decision_id),
            ).fetchone():
                return None
            r = conn.execute(
                f"INSERT INTO {i_tbl} (book, decision_id, position_id, kind, token, quote_asset, amount_in_raw, committed_wei, plan) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT (decision_id, kind) WHERE decision_id IS NOT NULL DO NOTHING RETURNING id",
                (book, None if req.retry else req.decision_id, req.position_id, req.kind, req.token.lower(),
                 (req.quote_asset or ZERO).lower(), int(req.amount_in), committed,
                 json.dumps({"req": asdict(req), "pre": {k: str(v) for k, v in pre.items()}})),
            ).fetchone()
        return int(r["id"]) if r else None

    def _route(self, iid: int, route: str, state: str | None = None) -> None:
        with transaction() as conn:
            conn.execute(f"UPDATE {self.spec.t('intents')} SET route = %s, state = COALESCE(%s, state), attempts = attempts + 1, updated_at = now() WHERE id = %s",
                         (route, state, iid))

    def _run_plan(self, plan, iid: int, position_id: int | None) -> dict:
        pre_sim_swap(self.wallet, plan)
        for token, spender, amt in plan.approvals:
            self.wallet.approve_exact(token, spender, amt, intent_id=iid, position_id=position_id)
        for c in plan.pre_calls:
            r = self.wallet.send_and_wait(timeout_s=RECEIPT_WAIT_S, to=c.to, data=c.data, value=c.value, kind=c.kind, intent_id=iid, position_id=position_id)
            if r.get("ok") is None:
                raise NoReceipt(r["hash"])
            if not r["ok"]:
                raise SwapReverted(f"{c.kind} before the swap reverted")
        if plan.approvals or plan.pre_calls:
            try:
                self.wallet.simulate(plan.swap.to, plan.swap.data, plan.swap.value)
            except EvmRpcError as e:
                raise SwapReverted(f"simulation: {str(e)[:200]}") from None
        r = self.wallet.send_and_wait(timeout_s=RECEIPT_WAIT_S, to=plan.swap.to, data=plan.swap.data, value=plan.swap.value,
                                      kind="swap", intent_id=iid, position_id=position_id, router=plan.route, quote=plan.quote, build=plan.build)
        if r.get("ok") is None:
            raise NoReceipt(r["hash"])
        if not r["ok"]:
            raise SwapReverted(f"swap {r['hash']} reverted")
        return r

    def _plan(self, token_in: str, token_out: str, amount: int, slip: float, pool: dict | None):
        return self.planner(self.wallet.address, token_in, token_out, amount, slip, rpc=self.wallet.rpc, pool=pool)

    def _ladder(self, req: EvmRequest) -> list[float]:
        out, s = [], float(req.slippage_bps)
        while s < req.max_slippage_bps:
            out.append(s)
            if config.SLIPPAGE_STEP_BPS <= 0:
                break
            s += config.SLIPPAGE_STEP_BPS
        return out + [float(req.max_slippage_bps)]

    def _price_guard(self, req: EvmRequest, amount_in: int, tokens_out: int) -> None:
        ref_price = req.ref_price if req.ref_price is not None else req.expected_price
        if not ref_price:
            return
        px = (amount_in / A.WEI) / (tokens_out / 10 ** int(req.decimals or 18)) if tokens_out > 0 else float("inf")
        if px > ref_price * (1.0 + config.MAX_ENTRY_CHASE):
            raise PriceRan(f"price ran: quoted {px:.6g} {self.spec.market.unit} per token, {px / ref_price - 1:+.1%} over {ref_price:.6g}")

    def _buy(self, req: EvmRequest, iid: int) -> EvmResult:
        nat_q = _native(req.quote_asset); last = None
        for slip in self._ladder(req):
            try:
                plan = self._plan(K.NATIVE, req.token, req.amount_in, slip, req.pool if nat_q else None)
            except router.NoRoute:
                if nat_q:
                    raise
                return self._buy_two_leg(req, iid)
            self._price_guard(req, req.amount_in, plan.expected_out)
            self._route(iid, plan.route, "leg1")
            try:
                self._run_plan(plan, iid, None)
                return self._finish(req, iid, plan.route)
            except SwapReverted as e:
                last = e; log.info("%s buy %s reverted at %.0f bps: %s", self.spec.chain, req.token, slip, e)
        raise last or SwapReverted("no attempt")

    def _buy_two_leg(self, req: EvmRequest, iid: int) -> EvmResult:
        p1 = self._plan(K.NATIVE, req.quote_asset, req.amount_in, req.slippage_bps, None)
        ref_price = req.ref_price if req.ref_price is not None else req.expected_price
        if ref_price:
            self._price_guard(req, req.amount_in, self._plan(req.quote_asset, req.token, p1.expected_out, req.slippage_bps, req.pool).expected_out)
        self._route(iid, "two_leg", "leg1")
        self._run_plan(p1, iid, None)
        got = self.wallet.balance_of(req.quote_asset) - self._pre(iid).get(req.quote_asset.lower(), 0)
        self._route(iid, "two_leg", "leg2"); err = None
        for slip in self._ladder(req):
            try:
                self._run_plan(self._plan(req.quote_asset, req.token, got, slip, req.pool), iid, None)
                return self._finish(req, iid, "two_leg")
            except SwapReverted as e:
                err = e; log.info("%s two-leg buy %s reverted at %.0f bps: %s", self.spec.chain, req.token, slip, e)
            except (router.NoRoute, EvmRpcError) as e:
                err = e; break
        log.warning("%s two-leg buy of %s stopped after base leg: %s", self.spec.chain, req.token, err)
        try:
            self._run_plan(self._plan(req.quote_asset, K.NATIVE, got, config.SLIPPAGE_FORCED_BPS, None), iid, None)
        except (SwapReverted, router.NoRoute, EvmRpcError) as e2:
            log.warning("%s returning base of %s failed too (%s): stays a lot", self.spec.chain, req.token, e2)
        return self._finish(req, iid, "two_leg")

    def _sell(self, req: EvmRequest, iid: int) -> EvmResult:
        nat_q = _native(req.quote_asset) or req.kind == "liquidate"; last = None
        for slip in self._ladder(req):
            try:
                plan = self._plan(req.token, K.NATIVE, req.amount_in, slip, req.pool if nat_q and req.kind != "liquidate" else None)
            except router.NoRoute:
                if nat_q:
                    raise
                return self._sell_two_leg(req, iid)
            self._route(iid, plan.route, "leg1")
            try:
                self._run_plan(plan, iid, req.position_id)
                return self._finish(req, iid, plan.route)
            except SwapReverted as e:
                last = e; log.info("%s sell %s reverted at %.0f bps: %s", self.spec.chain, req.token, slip, e)
        raise last or SwapReverted("no attempt")

    def _sell_two_leg(self, req: EvmRequest, iid: int) -> EvmResult:
        self._route(iid, "two_leg", "leg1")
        self._run_plan(self._plan(req.token, req.quote_asset, req.amount_in, req.max_slippage_bps, req.pool), iid, req.position_id)
        got = self.wallet.balance_of(req.quote_asset) - self._pre(iid).get(req.quote_asset.lower(), 0)
        self._route(iid, "two_leg", "leg2")
        try:
            self._run_plan(self._plan(req.quote_asset, K.NATIVE, got, req.max_slippage_bps, None), iid, req.position_id)
        except (SwapReverted, router.NoRoute, EvmRpcError) as e:
            log.warning("%s two-leg sale of %s: base leg failed (%s); kept as lot", self.spec.chain, req.token, e)
        return self._finish(req, iid, "two_leg")

    def _pre(self, iid: int) -> dict:
        with transaction() as conn:
            r = conn.execute(f"SELECT plan FROM {self.spec.t('intents')} WHERE id = %s", (iid,)).fetchone()
        return {k: int(v) for k, v in (r["plan"] or {}).get("pre", {}).items()}

    def _finish(self, req: EvmRequest, iid: int, route: str | None) -> EvmResult:
        spec = self.spec; t_tbl = spec.t("txs"); i_tbl = spec.t("intents"); book = spec.market.live_book
        pre = self._pre(iid); tok = req.token.lower()
        base = None if _native(req.quote_asset) or req.kind == "liquidate" else req.quote_asset.lower()
        with transaction() as conn:
            blk_r = conn.execute(f"SELECT max(block) AS b FROM {t_tbl} WHERE intent_id = %s AND status IN ('mined_ok', 'reverted') AND block IS NOT NULL",
                                 (iid,)).fetchone()
            rc_block = hex(int(blk_r["b"])) if blk_r and blk_r["b"] is not None else None
        toks_read = [tok] + ([base] if base else [])
        post_native, post_bals = read_balances_at(self.wallet, toks_read, rc_block)
        post_tok = post_bals[tok]; post_base = post_bals[base] if base else 0
        with transaction() as conn:
            now = A._db_now(conn)
            gas = A.intent_gas_wei(conn, spec, iid)
            nat_delta = post_native - pre["native"] + gas
            tok_delta = post_tok - pre.get(tok, 0)
            base_left = (post_base - pre.get(base, 0)) if base else 0
            swaps = conn.execute(f"SELECT id, hash FROM {t_tbl} WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok' ORDER BY id", (iid,)).fetchall()
            tx_id = int(swaps[-1]["id"]) if swaps else None
            left_nat = 0.0
            if base_left > 0:
                mark, _ = A.base_mark(conn, spec, base)
                left_nat = base_left / 10 ** A._decimals(conn, spec, base) * (mark or 0.0)
            realized = None; pid = req.position_id
            if req.kind == "buy":
                raw_spent = -nat_delta
                if raw_spent < 0:
                    log.warning("%s intent %d: negative native spent (%d wei); clamping to 0", spec.chain, iid, raw_spent)
                spent = max(0, raw_spent)
                A.add_leg(conn, spec, intent_id=iid, tx_id=tx_id, position_id=None, leg_no=1, asset_in=spec.u, asset_out=tok,
                          amount_in=spent, amount_out=max(tok_delta, 0), native_in=spent / A.WEI, native_out=None)
                if base_left > 0:
                    A.open_lot(conn, spec, asset=base, qty_raw=base_left, basis=left_nat, source="stray", intent_id=iid)
                net_spent = max(0, int(spent - left_nat * A.WEI))
                pid, realized = A.book_buy(conn, spec, intent_id=iid, token=tok, pool=(req.pool or {}).get("pool_id"),
                                           quote_asset=(req.quote_asset or ZERO).lower(), native_spent_wei=net_spent,
                                           tokens_raw=max(tok_delta, 0), decision_id=req.decision_id, ts=now,
                                           hold_s=req.hold_s, strategy=req.strategy, decimals=int(req.decimals or 18), add=req.add)
            else:
                sold = max(0, -tok_delta)
                nat_in = max(0, nat_delta)
                A.add_leg(conn, spec, intent_id=iid, tx_id=tx_id, position_id=req.position_id, leg_no=1, asset_in=tok, asset_out=spec.u,
                          amount_in=sold, amount_out=nat_in, native_in=None, native_out=nat_in / A.WEI)
                if req.kind == "liquidate" and req.lot_id is not None:
                    realized = A.liquidate_lot(conn, spec, int(req.lot_id), nat_in / A.WEI, gas / A.WEI)
                elif req.kind == "sweep" and (pid := ledger.last_dead_bag(conn, book, tok)) is not None:
                    if base_left > 0:
                        A.open_lot(conn, spec, asset=base, qty_raw=base_left, basis=left_nat, source="exit_leg", position_id=pid, intent_id=iid)
                    realized = A.book_sweep(conn, spec, intent_id=iid, position_id=pid, native_in_wei=nat_in, lot_value=left_nat)
                elif req.position_id is not None:
                    pos = next((p for p in ledger.open_positions(conn, book) if int(p["id"]) == req.position_id), None)
                    if pos is not None:
                        if base_left > 0:
                            A.open_lot(conn, spec, asset=base, qty_raw=base_left, basis=left_nat, source="exit_leg", position_id=req.position_id, intent_id=iid)
                        realized = A.book_sell(conn, spec, intent_id=iid, position=pos, native_in_wei=nat_in, tokens_sold_raw=sold,
                                               decision_id=req.decision_id, ts=now, forced_kind=req.forced_kind, lot_value=left_nat)
            ok = (tok_delta > 0) if req.kind == "buy" else (tok_delta < 0 or req.kind == "liquidate")
            conn.execute(f"UPDATE {i_tbl} SET state = %s, route = %s, position_id = COALESCE(%s, position_id), updated_at = now() WHERE id = %s",
                         ("done" if ok else "aborted", route, pid, iid))
            conn.execute(f"UPDATE {t_tbl} SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')", (iid,))
            receipts_tok = self._receipt_tokens(conn, iid, tok)
        if receipts_tok is not None and receipts_tok != tok_delta and req.kind != "liquidate":
            record_event("warning", f"{spec.chain}_live",
                         f"{tok}: balance moved {tok_delta} but receipts' Transfer logs say {receipts_tok}", {"intent": iid})
        return EvmResult(ok, intent_id=iid, position_id=pid, route=route, realized=realized,
                         error=None if ok else "no tokens moved", request=req,
                         detail={"native_delta_wei": nat_delta, "token_delta": tok_delta, "gas_wei": gas, "base_left": base_left})

    def _receipt_tokens(self, conn, iid: int, token: str) -> int | None:
        rows = conn.execute(f"SELECT hash FROM {self.spec.t('txs')} WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok'", (iid,)).fetchall()
        if not rows:
            return None
        n = 0
        for r in rows:
            rc = self.wallet.rpc.receipt(r["hash"])
            if rc is None:
                return None
            n += A.transfer_delta(rc, token, self.wallet.address)
        return n

    def recover(self) -> dict:
        spec = self.spec; t_tbl = spec.t("txs"); i_tbl = spec.t("intents"); book = spec.market.live_book
        valid_fields = {f.name for f in fields(EvmRequest)}
        out = {"txs": 0, "intents": 0}
        with self.wallet.lock:
            with transaction() as conn:
                txs = [dict(r) for r in conn.execute(
                    f"SELECT * FROM {t_tbl} WHERE from_addr = %s AND applied_at IS NULL AND status IN ('signed', 'sent') ORDER BY nonce, id",
                    (self.wallet.address,),
                ).fetchall()]
            for tx in txs:
                settle_tx(spec, self.wallet, tx); out["txs"] += 1
            with transaction() as conn:
                intents = [dict(r) for r in conn.execute(
                    f"SELECT * FROM {i_tbl} WHERE book = %s AND state NOT IN ('done', 'failed', 'aborted') ORDER BY id",
                    (book,),
                ).fetchall()]
            for it in intents:
                saved = (it["plan"] or {}).get("req") or {"kind": it["kind"], "token": it["token"]}
                req = EvmRequest(**{k: v for k, v in saved.items() if k in valid_fields})
                with transaction() as conn:
                    mined = conn.execute(f"SELECT count(*) AS n FROM {t_tbl} WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok'", (it["id"],)).fetchone()["n"]
                    unsettled = conn.execute(f"SELECT count(*) AS n FROM {t_tbl} WHERE intent_id = %s AND kind IN ('approve', 'swap') AND status IN ('signed', 'sent')", (it["id"],)).fetchone()["n"]
                if unsettled:
                    log.warning("%s recover: intent %s still has %d unsettled tx(s); keeping open", spec.chain, it["id"], unsettled)
                    continue
                if mined:
                    res = self._finish(req, int(it["id"]), it.get("route"))
                else:
                    with transaction() as conn:
                        conn.execute(f"UPDATE {i_tbl} SET state = 'failed', error = 'recovered: no swap mined', updated_at = now() WHERE id = %s", (it["id"],))
                        A.charge_gas(conn, spec, int(it["id"]), req.position_id if req.kind == "sell" else None)
                        conn.execute(f"UPDATE {t_tbl} SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')", (it["id"],))
                    res = EvmResult(False, intent_id=int(it["id"]), error="recovered: no swap mined", request=req)
                with self._mu:
                    self._done.put(res); self._unqueue(req)
                out["intents"] += 1
        if out["txs"] or out["intents"]:
            record_event("warning", f"{spec.chain}_live", f"recovered unfinished {spec.market.name} transactions/intents", out)
        return out
