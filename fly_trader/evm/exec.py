"""Generalized serialized EVM swap executor unified onto the canonical safety invariants of ``rh/exec.py``."""
from __future__ import annotations

import json
import logging
import math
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
from . import abi, accounting as A, kyber as K, router, univ4 as U
from .spec import EvmChainSpec
from .wallet import (
    KNOWN_TX_PHRASES,
    EvmWallet,
    FeeTooHigh,
    NoReceipt,
    SendFailed,
    _mark_tx_replaced,
    chain_lock,
    confirmed_receipt,
    is_confirmed_replaced,
)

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
    kind: str                                  # 'buy' | 'sell' | 'sweep' | 'liquidate'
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
    return (a or ZERO).lower() in (ZERO, K.NATIVE, "eth", "hype")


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


# ---------------------------------------------------------------- shared independent output floor (CRYPTO-03)
def _quote_onchain_pool(rpc, pool: dict | None, tin: str, tout: str, amount_in: int, spec: EvmChainSpec | None) -> tuple[int | None, str | None]:
    if not pool or rpc is None or amount_in <= 0:
        return None, None
    c0 = (pool.get("currency0") or "").lower()
    c1 = (pool.get("currency1") or "").lower()
    if not c0 or not c1 or {tin, tout} != {c0, c1}:
        return None, None
    try:
        if spec is not None:
            key = U.pool_key(c0, c1, pool.get("fee", 0), pool.get("tick_spacing", 200), pool.get("hooks"))
            if spec.adapter is not None and (pool.get("hooks") or "").lower() == config.MONTRA_HOOK.lower():
                from ..ely import launch_router
                q = int(launch_router.quote(rpc, key, tin, amount_in))
                if q > 0:
                    return q, "launch_router"
            q, _ = U.quote(rpc, spec, key, tin, amount_in)
            if int(q) > 0:
                return int(q), "v4_quoter"
        else:
            from ..rh import univ4 as rh_u
            key = rh_u.pool_key(c0, c1, pool.get("fee", 0), pool.get("tick_spacing", 200), pool.get("hooks"))
            q, _ = rh_u.quote(rpc, key, tin, amount_in)
            if int(q) > 0:
                return int(q), "v4_quoter"
    except (EvmRpcError, ValueError, KeyError, AttributeError, AssertionError, TypeError) as e:
        log.debug("independent on-chain quote unavailable for %s->%s: %s", tin, tout, e)
    return None, None


def _db_token_native_price(conn, *, minutes_tbl: str, book: str, mint: str, req) -> tuple[float | None, int]:
    dec = int(getattr(req, "decimals", None) or 18)
    r = conn.execute(
        f"SELECT close FROM {minutes_tbl} WHERE lower(mint) = %s AND close IS NOT NULL AND close > 0 ORDER BY ts DESC LIMIT 1",
        (mint.lower(),),
    ).fetchone()
    if r is not None:
        px = float(r["close"])
        if math.isfinite(px) and px > 0.0:
            return px, dec
    pid = getattr(req, "position_id", None)
    if pid is not None:
        pr = conn.execute("SELECT last_mark_price, entry_price FROM positions WHERE id = %s", (int(pid),)).fetchone()
        if pr is not None:
            for k in ("last_mark_price", "entry_price"):
                v = pr[k]
                if v is not None and math.isfinite(float(v)) and float(v) > 0.0:
                    return float(v), dec
    pr2 = conn.execute(
        "SELECT last_mark_price, entry_price FROM positions WHERE book = %s AND lower(mint) = %s ORDER BY id DESC LIMIT 1",
        (book, mint.lower()),
    ).fetchone()
    if pr2 is not None:
        for k in ("last_mark_price", "entry_price"):
            v = pr2[k]
            if v is not None and math.isfinite(float(v)) and float(v) > 0.0:
                return float(v), dec
    for attr in ("ref_price", "expected_price"):
        v = getattr(req, attr, None)
        if v is not None and math.isfinite(float(v)) and float(v) > 0.0:
            return float(v), dec
    return None, dec


def compute_independent_ref_out(
    wallet,
    *,
    token_in: str,
    token_out: str,
    amount_in: int,
    req,
    book: str,
    pool: dict | None = None,
    spec: EvmChainSpec | None = None,
) -> tuple[int | None, str | None]:
    """Compute an independent reference output amount from on-chain ``V4Quoter``/``LaunchRouter`` or confirmed DB marks."""
    if amount_in <= 0:
        return None, None
    tin = ZERO if _native(token_in) else token_in.lower()
    tout = ZERO if _native(token_out) else token_out.lower()
    q_chain, q_src = _quote_onchain_pool(wallet.rpc, pool, tin, tout, amount_in, spec)
    if q_chain is not None and q_chain > 0:
        return q_chain, q_src

    minutes_tbl = spec.t("minutes") if spec is not None else "rh_minutes"
    if spec is not None:
        base_mark_fn = lambda c, a: A.base_mark(c, spec, a)
        dec_fn = lambda c, a: A._decimals(c, spec, a)
    else:
        from ..rh import accounting as rh_A
        base_mark_fn = lambda c, a: rh_A.base_mark(c, a)
        dec_fn = lambda c, a: rh_A._decimals(c, a)

    with transaction() as conn:
        req_tok = (getattr(req, "token", "") or "").lower()
        req_qa = (getattr(req, "quote_asset", None) or ZERO).lower()
        # Non-native quote pool on-chain reference: quote token <-> quote_asset via V4Quoter/LaunchRouter
        # and convert using base_mark(quote_asset) so the floor tracks live on-chain price rather than stale DB bars.
        if pool and (tout == ZERO or tin == ZERO):
            c0 = (pool.get("currency0") or "").lower()
            c1 = (pool.get("currency1") or "").lower()
            if c0 and c1 and c0 != ZERO and c1 != ZERO:
                if tout == ZERO and tin in (c0, c1):
                    other = c1 if tin == c0 else c0
                    q_quote, q_src2 = _quote_onchain_pool(wallet.rpc, pool, tin, other, amount_in, spec)
                    if q_quote is not None and q_quote > 0:
                        mark, _ = base_mark_fn(conn, other)
                        if mark is not None and math.isfinite(mark) and mark > 0.0:
                            dec_q = dec_fn(conn, other)
                            ref = int((q_quote / (10 ** dec_q)) * mark * A.WEI)
                            if ref > 0:
                                return ref, f"{q_src2}_x_base_mark"
                elif tin == ZERO and tout in (c0, c1):
                    other = c1 if tout == c0 else c0
                    mark, _ = base_mark_fn(conn, other)
                    if mark is not None and math.isfinite(mark) and mark > 0.0:
                        dec_q = dec_fn(conn, other)
                        q_in = int(((amount_in / A.WEI) / mark) * (10 ** dec_q))
                        if q_in > 0:
                            q_tok, q_src2 = _quote_onchain_pool(wallet.rpc, pool, other, tout, q_in, spec)
                            if q_tok is not None and q_tok > 0:
                                return q_tok, f"base_mark_x_{q_src2}"
        if tout == ZERO:
            is_base = (getattr(req, "kind", None) == "liquidate") or (not _native(req_qa) and tin == req_qa)
            if is_base:
                mark, _ = base_mark_fn(conn, tin)
                if mark is not None and math.isfinite(mark) and mark > 0.0:
                    dec_in = dec_fn(conn, tin)
                    ref = int((amount_in / (10 ** dec_in)) * mark * A.WEI)
                    if ref > 0:
                        return ref, "db_base_mark"
            else:
                px, dec_in = _db_token_native_price(conn, minutes_tbl=minutes_tbl, book=book, mint=tin, req=req)
                if px is not None and math.isfinite(px) and px > 0.0:
                    ref = int((amount_in / (10 ** dec_in)) * px * A.WEI)
                    if ref > 0:
                        return ref, "db_mark"
        elif tin == ZERO and tout != ZERO:
            is_base = not _native(req_qa) and tout == req_qa
            if is_base:
                mark, _ = base_mark_fn(conn, tout)
                if mark is not None and math.isfinite(mark) and mark > 0.0:
                    dec_out = dec_fn(conn, tout)
                    ref = int(((amount_in / A.WEI) / mark) * (10 ** dec_out))
                    if ref > 0:
                        return ref, "db_base_mark"
            else:
                px, dec_out = _db_token_native_price(conn, minutes_tbl=minutes_tbl, book=book, mint=tout, req=req)
                if px is not None and math.isfinite(px) and px > 0.0:
                    ref = int(((amount_in / A.WEI) / px) * (10 ** dec_out))
                    if ref > 0:
                        return ref, "db_mark"
        elif tin != ZERO and tout != ZERO:
            if tin == req_tok:
                px_tok, dec_in = _db_token_native_price(conn, minutes_tbl=minutes_tbl, book=book, mint=tin, req=req)
                px_base, _ = base_mark_fn(conn, tout)
                if px_tok and px_base and math.isfinite(px_tok) and math.isfinite(px_base) and px_tok > 0.0 and px_base > 0.0:
                    dec_out = dec_fn(conn, tout)
                    ref = int(((amount_in / (10 ** dec_in)) * px_tok / px_base) * (10 ** dec_out))
                    if ref > 0:
                        return ref, "db_cross_mark"
            elif tout == req_tok:
                px_tok, dec_out = _db_token_native_price(conn, minutes_tbl=minutes_tbl, book=book, mint=tout, req=req)
                px_base, _ = base_mark_fn(conn, tin)
                if px_tok and px_base and math.isfinite(px_tok) and math.isfinite(px_base) and px_tok > 0.0 and px_base > 0.0:
                    dec_in = dec_fn(conn, tin)
                    ref = int(((amount_in / (10 ** dec_in)) * px_base / px_tok) * (10 ** dec_out))
                    if ref > 0:
                        return ref, "db_cross_mark"
    return None, None


def enforce_plan_floor(
    wallet,
    plan,
    *,
    token_in: str,
    token_out: str,
    amount_in: int,
    max_slippage_bps: float,
    req,
    book: str,
    pool: dict | None = None,
    spec: EvmChainSpec | None = None,
    require_floor: bool = True,
    native_label: str = "native",
) -> int | None:
    """Enforce an independent output floor (and canonical Kyber calldata check) BEFORE signing any approval or swap."""
    slip_eff = K.clamp_slippage(max_slippage_bps)
    ref_out, ref_src = compute_independent_ref_out(
        wallet, token_in=token_in, token_out=token_out, amount_in=amount_in, req=req, book=book, pool=pool, spec=spec,
    )
    min_out_floor = max(1, ref_out * (10_000 - slip_eff) // 10_000) if (ref_out is not None and ref_out > 0) else None

    cd = bytes(plan.swap.data)
    is_kyber_cd = len(cd) >= 4 and cd[:4] in (abi.selector(K.SWAP_SIG), abi.selector(K.SWAP_SIMPLE_SIG))
    is_real_kyber = (plan.route == "atomic_kyber") and (is_kyber_cd or bool(plan.build))

    if require_floor and min_out_floor is None and is_real_kyber:
        raise K.KyberError(
            f"refusing unfloored Kyber swap ({token_in}->{token_out}): no independent on-chain quote or DB mark price"
        )
    if min_out_floor is not None:
        if int(plan.min_out) < min_out_floor or int(plan.expected_out) < min_out_floor:
            raise K.KyberError(
                f"refusing swap ({token_in}->{token_out}): output/min_out ({plan.expected_out}/{plan.min_out}) "
                f"below independent {ref_src} floor {min_out_floor} (ref={ref_out}, max_slip={slip_eff} bps)"
            )
    if is_kyber_cd:
        kin = K.NATIVE if _native(token_in) else token_in.lower()
        kout = K.NATIVE if _native(token_out) else token_out.lower()
        K.verify_calldata(
            cd,
            account=wallet.address,
            token_in=kin,
            token_out=kout,
            amount_in=amount_in,
            min_out_floor=min_out_floor,
            tx_value=int(plan.swap.value),
            native_label=native_label,
        )
    return min_out_floor


# ---------------------------------------------------------------- shared confirmation-safe settle_tx (CONS-03 / CONS-06)
def settle_tx_core(
    w,
    tx: dict,
    *,
    tx_table: str,
    flow_table: str,
    confirmations: int,
    source: str,
) -> None:
    """Settle one unconfirmed transaction safely with confirmation depth, concrete-block replaced checks, and
    at-most-one active cancel row per ``(from_addr, nonce)``."""
    rpc = w.rpc
    tx_id = int(tx["id"])
    tx_hash = tx["hash"]
    nonce = int(tx["nonce"])
    tx_kind = tx.get("kind")

    with transaction() as conn:
        cur = conn.execute(f"SELECT status, applied_at FROM {tx_table} WHERE id = %s", (tx_id,)).fetchone()
        if cur is None or cur["applied_at"] is not None or cur["status"] not in ("signed", "sent", "broadcast_unknown"):
            return

    # 1. Check for a receipt meeting confirmation depth (NEVER book at 0-conf!)
    try:
        rc, ok_conf = confirmed_receipt(rpc, tx_hash, confirmations)
    except EvmRpcError as e:
        log.warning("%s settle_tx: receipt check failed for %s: %s; leaving unsettled", source, tx_hash, e)
        return
    if ok_conf and rc is not None:
        with transaction() as conn:
            w.record_receipt(conn, tx_id, rc)
        return
    if rc is not None:
        try:
            rc_wait = w.wait(tx_hash, timeout_s=60.0, confirmations=confirmations)
        except EvmRpcError as e:
            log.warning("%s settle_tx: wait failed for mined tx %s: %s; leaving unsettled", source, tx_hash, e)
            return
        if rc_wait is not None:
            with transaction() as conn:
                w.record_receipt(conn, tx_id, rc_wait)
        return

    # 2. Concrete-block replaced check & existing active cancel lookup
    try:
        with transaction() as conn:
            replaced, rc_orig = is_confirmed_replaced(conn, rpc, tx_table, w.address, tx_hash, nonce, confirmations)
            if rc_orig is not None:
                w.record_receipt(conn, tx_id, rc_orig)
                return
            if replaced:
                _mark_tx_replaced(conn, tx_table, flow_table, tx_id, tx_hash, tx_kind)
                return
            active_cancel_row = conn.execute(
                f"SELECT * FROM {tx_table} WHERE from_addr = %s AND nonce = %s AND kind = 'cancel' "
                "AND status IN ('signed', 'sent', 'broadcast_unknown') AND applied_at IS NULL "
                "ORDER BY id DESC LIMIT 1",
                (w.address, nonce),
            ).fetchone()
            active_cancel = dict(active_cancel_row) if active_cancel_row else None
    except EvmRpcError as e:
        log.warning("%s settle_tx: replaced check failed for %s: %s; leaving unsettled", source, tx_hash, e)
        return

    # 3. Never insert a duplicate cancel row while fresh; when an active cancel is older than REBROADCAST_S and still
    #    unmined, perform a bounded fee-bump replacement (capped by EVM_CANCEL_CAP_MULT in compute_cancel_fees).
    #    Operate strictly on the newest active cancel and skip superseded older cancel rows in the same pass.
    if tx_kind == "cancel" or active_cancel is not None:
        if active_cancel is None:
            return
        if tx_kind == "cancel" and int(active_cancel["id"]) != tx_id:
            return
        c_row = active_cancel
        c_id = int(c_row["id"])
        c_hash = c_row["hash"]
        try:
            rc_c, c_conf = confirmed_receipt(rpc, c_hash, confirmations)
        except EvmRpcError as e:
            log.warning("%s settle_tx: cancel receipt check failed for %s: %s; leaving unsettled", source, c_hash, e)
            return
        c_created = c_row.get("created_at")
        c_age = (datetime.now(timezone.utc) - c_created).total_seconds() if c_created is not None else 0.0
        if not c_conf and rc_c is None and c_age >= REBROADCAST_S:
            # Active cancel is stuck past REBROADCAST_S: bounded fee-bump replacement
            prev_max = max(int(c_row.get("max_fee_wei") or 0), int(tx.get("max_fee_wei") or 0))
            prev_prio = max(int(c_row.get("max_prio_wei") or 0), int(tx.get("max_prio_wei") or 0))
            try:
                c_new = w.cancel(
                    nonce,
                    prev_max,
                    prev_prio,
                    intent_id=c_row.get("intent_id") or tx.get("intent_id"),
                    position_id=c_row.get("position_id") or tx.get("position_id"),
                )
            except (FeeTooHigh, SendFailed, NoReceipt, EvmRpcError) as e:
                log.error("%s settle_tx: could not fee-bump stuck cancel %s (nonce %s): %s; leaving unsettled", source, c_hash, nonce, e)
                record_event("error", source, f"could not fee-bump stuck cancel {c_hash}: {type(e).__name__}",
                             {"tx_id": c_id, "nonce": nonce, "error": str(e)[:200]})
                return
            try:
                rc_new = w.wait(c_new["hash"], timeout_s=60.0, confirmations=confirmations)
                rc_old, old_conf = confirmed_receipt(rpc, c_hash, confirmations)
                if not old_conf and rc_old is not None:
                    rc_old = w.wait(c_hash, timeout_s=60.0, confirmations=confirmations)
                    old_conf = rc_old is not None
                rc_orig2, orig_conf2 = confirmed_receipt(rpc, tx_hash, confirmations) if tx_kind != "cancel" else (None, False)
                if not orig_conf2 and rc_orig2 is not None:
                    rc_orig2 = w.wait(tx_hash, timeout_s=60.0, confirmations=confirmations)
                    orig_conf2 = rc_orig2 is not None
            except EvmRpcError as e:
                log.warning("%s settle_tx: transient RPC error awaiting bumped cancel %s: %s; leaving both cancels unsettled", source, c_new["hash"], e)
                return
            with transaction() as conn:
                if rc_new is not None and rc_new.get("blockNumber"):
                    w.record_receipt(conn, int(c_new["id"]), rc_new)
                    if int(c_new["id"]) != c_id:
                        _mark_tx_replaced(conn, tx_table, flow_table, c_id, c_hash, "cancel")
                    if orig_conf2 and rc_orig2 is not None:
                        w.record_receipt(conn, tx_id, rc_orig2)
                    elif tx_kind != "cancel":
                        _mark_tx_replaced(conn, tx_table, flow_table, tx_id, tx_hash, tx_kind)
                elif old_conf and rc_old is not None:
                    w.record_receipt(conn, c_id, rc_old)
                    if int(c_new["id"]) != c_id:
                        _mark_tx_replaced(conn, tx_table, flow_table, int(c_new["id"]), c_new["hash"], "cancel")
                    if orig_conf2 and rc_orig2 is not None:
                        w.record_receipt(conn, tx_id, rc_orig2)
                    elif tx_kind != "cancel":
                        _mark_tx_replaced(conn, tx_table, flow_table, tx_id, tx_hash, tx_kind)
                elif orig_conf2 and rc_orig2 is not None:
                    w.record_receipt(conn, tx_id, rc_orig2)
                    _mark_tx_replaced(conn, tx_table, flow_table, c_id, c_hash, "cancel")
                    if int(c_new["id"]) != c_id:
                        _mark_tx_replaced(conn, tx_table, flow_table, int(c_new["id"]), c_new["hash"], "cancel")
                else:
                    try:
                        old_repl, rc_old_chk = is_confirmed_replaced(conn, rpc, tx_table, w.address, c_hash, nonce, confirmations)
                    except EvmRpcError as e:
                        log.warning("%s settle_tx: post-bump replaced check failed for %s: %s; leaving unsettled", source, c_hash, e)
                        return
                    if rc_old_chk is not None:
                        w.record_receipt(conn, c_id, rc_old_chk)
                        if int(c_new["id"]) != c_id:
                            _mark_tx_replaced(conn, tx_table, flow_table, int(c_new["id"]), c_new["hash"], "cancel")
                    elif old_repl:
                        _mark_tx_replaced(conn, tx_table, flow_table, c_id, c_hash, "cancel")
                    else:
                        log.warning("%s settle_tx: bumped cancel %s unconfirmed and %s not proven replaced; leaving both unsettled", source, c_new["hash"], c_hash)
            return
        try:
            if not c_conf and rc_c is None:
                in_pool = False
                if hasattr(rpc, "tx_by_hash"):
                    try:
                        in_pool = rpc.tx_by_hash(c_hash) is not None
                    except EvmRpcError:
                        in_pool = False
                if not in_pool and c_row.get("raw"):
                    try:
                        rpc.send_raw(c_row["raw"])
                    except EvmRpcError as e:
                        msg = (e.message or "").lower()
                        if not any(p in msg for p in KNOWN_TX_PHRASES):
                            log.warning("%s rebroadcast of cancel %s failed: %s", source, c_hash, e)
                rc_c = w.wait(c_hash, timeout_s=60.0, confirmations=confirmations)
                c_conf = rc_c is not None
            elif not c_conf and rc_c is not None:
                rc_c = w.wait(c_hash, timeout_s=60.0, confirmations=confirmations)
                c_conf = rc_c is not None
            rc_orig2, orig_conf2 = confirmed_receipt(rpc, tx_hash, confirmations) if tx_kind != "cancel" else (None, False)
            if not orig_conf2 and rc_orig2 is not None:
                rc_orig2 = w.wait(tx_hash, timeout_s=60.0, confirmations=confirmations)
                orig_conf2 = rc_orig2 is not None
        except EvmRpcError as e:
            log.warning("%s settle_tx: transient RPC error settling cancel %s: %s; leaving unsettled", source, c_hash, e)
            return
        with transaction() as conn:
            if c_conf and rc_c is not None:
                w.record_receipt(conn, c_id, rc_c)
            if orig_conf2 and rc_orig2 is not None:
                w.record_receipt(conn, tx_id, rc_orig2)
            elif c_conf and rc_c is not None and tx_kind != "cancel":
                _mark_tx_replaced(conn, tx_table, flow_table, tx_id, tx_hash, tx_kind)
        return

    # 4. For broadcast_unknown: inspect mempool before rebroadcasting same raw bytes
    in_mempool = False
    if tx.get("status") == "broadcast_unknown" and hasattr(rpc, "tx_by_hash"):
        try:
            in_mempool = rpc.tx_by_hash(tx_hash) is not None
        except EvmRpcError as e:
            log.warning("%s settle_tx tx_by_hash(%s) failed: %s", source, tx_hash, e)

    created_at = tx.get("created_at")
    age = (datetime.now(timezone.utc) - created_at).total_seconds() if created_at is not None else 0.0
    if age < REBROADCAST_S:
        if not in_mempool and tx.get("raw"):
            try:
                rpc.send_raw(tx["raw"])
                with transaction() as conn:
                    conn.execute(
                        f"UPDATE {tx_table} SET status = 'sent', updated_at = now() "
                        "WHERE id = %s AND status IN ('signed', 'broadcast_unknown')",
                        (tx_id,),
                    )
            except EvmRpcError as e:
                msg = (e.message or "").lower()
                if any(p in msg for p in KNOWN_TX_PHRASES):
                    with transaction() as conn:
                        conn.execute(
                            f"UPDATE {tx_table} SET status = 'sent', updated_at = now() "
                            "WHERE id = %s AND status IN ('signed', 'broadcast_unknown')",
                            (tx_id,),
                        )
                else:
                    log.warning("%s rebroadcast of %s failed: %s", source, tx_hash, e)
        try:
            rc_w = w.wait(tx_hash, timeout_s=60.0, confirmations=confirmations)
        except EvmRpcError as e:
            log.warning("%s settle_tx: wait(%s) RPC error: %s; leaving unsettled", source, tx_hash, e)
            return
        if rc_w is not None:
            with transaction() as conn:
                w.record_receipt(conn, tx_id, rc_w)
            return

    # 5. Re-check receipt before cancelling (may have mined during wait)
    try:
        rc_pre, ok_pre = confirmed_receipt(rpc, tx_hash, confirmations)
    except EvmRpcError as e:
        log.warning("%s settle_tx: pre-cancel receipt check failed for %s: %s; leaving unsettled", source, tx_hash, e)
        return
    if ok_pre and rc_pre is not None:
        with transaction() as conn:
            w.record_receipt(conn, tx_id, rc_pre)
        return
    if rc_pre is not None:
        return  # mined on-chain awaiting confirmation depth — never cancel

    # 6. Insert the single active cancel row at (from_addr, nonce)
    try:
        c = w.cancel(
            nonce,
            int(tx.get("max_fee_wei") or 0),
            int(tx.get("max_prio_wei") or 0),
            intent_id=tx.get("intent_id"),
            position_id=tx.get("position_id"),
        )
    except (FeeTooHigh, SendFailed, NoReceipt, EvmRpcError) as e:
        log.error("%s settle_tx: could not cancel %s (nonce %s): %s; leaving unsettled", source, tx_hash, nonce, e)
        record_event("error", source, f"could not cancel stuck tx {tx_hash}: {type(e).__name__}",
                     {"tx_id": tx_id, "nonce": nonce, "error": str(e)[:200]})
        return
    try:
        rc_c = w.wait(c["hash"], timeout_s=120.0, confirmations=confirmations)
        rc_orig, orig_conf = confirmed_receipt(rpc, tx_hash, confirmations)
        if not orig_conf and rc_orig is not None:
            rc_orig = w.wait(tx_hash, timeout_s=60.0, confirmations=confirmations)
            orig_conf = rc_orig is not None
    except EvmRpcError as e:
        log.warning("%s settle_tx: transient RPC error awaiting cancel %s for %s: %s; leaving unsettled", source, c["hash"], tx_hash, e)
        return
    with transaction() as conn:
        if rc_c is not None and rc_c.get("blockNumber"):
            w.record_receipt(conn, int(c["id"]), rc_c)
        if orig_conf and rc_orig is not None:
            w.record_receipt(conn, tx_id, rc_orig)
        elif rc_c is not None and rc_c.get("blockNumber"):
            _mark_tx_replaced(conn, tx_table, flow_table, tx_id, tx_hash, tx_kind)
        else:
            try:
                replaced2, rc_orig2 = is_confirmed_replaced(conn, rpc, tx_table, w.address, tx_hash, nonce, confirmations)
            except EvmRpcError as e:
                log.warning("%s settle_tx: post-cancel replaced check failed for %s: %s; staying unsettled", source, tx_hash, e)
                return
            if rc_orig2 is not None:
                w.record_receipt(conn, tx_id, rc_orig2)
            elif replaced2:
                _mark_tx_replaced(conn, tx_table, flow_table, tx_id, tx_hash, tx_kind)
            else:
                log.warning("%s settle_tx: %s cancel unconfirmed and nonce not confirmed consumed; staying unsettled", source, tx_hash)


def settle_tx(spec: EvmChainSpec, w: EvmWallet, tx: dict) -> None:
    """Settle one unconfirmed transaction safely without premature 'replaced' marks or 0-conf booking."""
    settle_tx_core(
        w, tx,
        tx_table=spec.t("txs"),
        flow_table=spec.t("wallet_flows"),
        confirmations=spec.confirmations(),
        source=f"{spec.scope}_live",
    )


class EvmExecutor:
    def __init__(
        self,
        spec: EvmChainSpec,
        wallet: EvmWallet,
        *,
        planner=None,
        start: bool = True,
        recover: bool = True,
        pre_buy_gate=None,
        request_cls=EvmRequest,
        result_cls=EvmResult,
        native_label: str | None = None,
        extra_refused: tuple[str, ...] = (),
        thread_name: str | None = None,
        settle_tx_fn=None,
    ):
        self.spec = spec
        self.wallet = wallet
        self.planner = planner or (lambda account, tin, tout, amt, slip, rpc=None, pool=None: router.plan_swap(spec, account, tin, tout, amt, slip, rpc=rpc, pool=pool))
        self._pre_buy_gate = pre_buy_gate
        self._request_cls = request_cls
        self._result_cls = result_cls
        self._native_label = native_label or spec.market.unit
        self._refused = (*REFUSED, *extra_refused)
        self._settle_tx_fn = settle_tx_fn
        self._q: queue.Queue = queue.Queue()
        self.q = self._q
        self.results: list = []
        self._pending: dict[str, list] = {}
        self._mu = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_recovered: list = []
        self.on_done = None
        if recover:
            self.recover()
        if start:
            self._thread = threading.Thread(target=self._loop, name=thread_name or f"{spec.scope}_exec", daemon=True)
            self._thread.start()

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    def _make_result(
        self,
        req,
        ok: bool,
        *,
        intent_id: int | None = None,
        position_id: int | None = None,
        route: str | None = None,
        realized: float | None = None,
        error: str | None = None,
        retryable: bool = False,
        detail: dict | None = None,
    ):
        if self._result_cls is EvmResult:
            return EvmResult(
                ok, intent_id=intent_id, position_id=position_id, route=route, realized=realized,
                error=error, request=req, retryable=retryable, detail=detail,
            )
        return self._result_cls(
            req, ok, error=error, position_id=position_id, realized=realized, route=route,
            detail=detail if detail is not None else {}, retryable=retryable,
        )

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

    def drain(self) -> list:
        with self._mu:
            out, self.results = self.results, []
        return out

    def inflight(self) -> int:
        with self._mu:
            return sum(len(q) for q in self._pending.values())

    def committed_wei(self) -> int:
        with self._mu:
            return sum(int(r.amount_in) for q in self._pending.values() for r in q if r.kind == "buy")

    def _unqueue(self, req) -> None:
        key = req.token.lower(); q = self._pending.get(key) or []
        i = next((i for i, r in enumerate(q) if r.kind == req.kind), None)
        if i is not None:
            q.pop(i)
        if not q:
            self._pending.pop(key, None)

    def _release(self, req) -> None:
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
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._q.put(None)
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                log.error("%s executor: intent in flight did not finish within %.0f s of stop", self.spec.scope, timeout)

    def _notify_done(self, res) -> None:
        if self.on_done is not None:
            try:
                self.on_done(res)
            except Exception:
                log.exception("%s: the after-intent hook failed (the intent stands)", self.spec.scope)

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
                log.exception("%s executor error on %s %s", self.spec.scope, req.kind, req.token)
                res = self._make_result(req, False, error=f"not started: {type(e).__name__}: {str(e)[:200]}", retryable=False)
            hook_res = res
            extra_done: list = []
            if (res.error or "").startswith("no receipt"):
                try:
                    self.recover(_invoke_on_done=False)
                    recovered = list(self._last_recovered)
                    want_iid = getattr(res, "intent_id", None) or (res.detail or {}).get("intent")
                    matched = None
                    for r in recovered:
                        r_iid = getattr(r, "intent_id", None) or (r.detail or {}).get("intent")
                        if want_iid is not None and r_iid == want_iid:
                            matched = r
                        elif matched is None and want_iid is None and r.request is not None and r.request.token.lower() == req.token.lower() and r.request.kind == req.kind:
                            matched = r
                        else:
                            extra_done.append(r)
                    if matched is not None:
                        self._release(req)
                        hook_res = matched
                except Exception:
                    log.exception("%s recovery after missing receipt failed; intent remains open", self.spec.scope)
            else:
                with self._mu:
                    self.results.append(res); self._unqueue(req)
            for other in extra_done:
                self._notify_done(other)
            self._notify_done(hook_res)

    def _circuit(self, res) -> None:
        req = res.request
        if req is None or req.kind not in ("buy", "sell") or (res.error or "").startswith("no receipt"):
            return
        if not res.ok and ((res.error or "").startswith(self._refused) or req.retry):
            return
        try:
            cid = self.spec.market.circuit_id
            with transaction() as conn:
                if res.ok:
                    rails.record_success(conn, cid)
                else:
                    rails.record_failure(conn, f"{self.spec.scope} {req.kind}: {res.error or 'failed'}"[:300], cid)
        except Exception:
            log.exception("%s: the intent's outcome could not be recorded on circuit %s", self.spec.scope, self.spec.market.circuit_id)

    def execute(self, req):
        res = self._execute(req)
        self._circuit(res)
        return res

    def _execute(self, req):
        spec = self.spec; book = spec.market.live_book; i_tbl = spec.t("intents"); t_tbl = spec.t("txs")
        with self.wallet.lock, chain_lock(spec.scope):
            if req.kind == "buy":
                with transaction() as conn:
                    if self._pre_buy_gate is not None:
                        refuse_msg = self._pre_buy_gate(conn, req)
                        if refuse_msg:
                            return self._make_result(req, False, error=refuse_msg, retryable=False)
                    held = conn.execute("SELECT 1 FROM positions WHERE book = %s AND mint = %s AND status = 'open'",
                                        (book, req.token.lower())).fetchone()
                    unsettled_buy = conn.execute(
                        f"SELECT 1 FROM {i_tbl} WHERE book = %s AND lower(token) = %s "
                        "AND kind = 'buy' AND state NOT IN ('done', 'failed', 'aborted') LIMIT 1",
                        (book, req.token.lower()),
                    ).fetchone()
                if unsettled_buy is not None:
                    return self._make_result(req, False, error="held: unsettled buy intent exists", retryable=True)
                if held and not req.add:
                    return self._make_result(req, False, error="held: the live book still holds this token", retryable=True)
                if req.add and not held:
                    return self._make_result(req, False, error="held: the position this add was for is closed", retryable=False)
            iid = self._open_intent(req)
            if iid is None:
                return self._make_result(req, False, error=DUPLICATE)
            try:
                if req.kind == "buy":
                    return self._buy(req, iid)
                return self._sell(req, iid)
            except NoReceipt as e:
                return self._make_result(req, False, intent_id=iid, error=f"no receipt: {e}", detail={"intent": iid})
            except Exception as e:
                log.warning("%s %s %s failed: %s", spec.scope, req.kind, req.token, e)
                with transaction() as conn:
                    mined = conn.execute(f"SELECT count(*) AS n FROM {t_tbl} WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok'", (iid,)).fetchone()["n"]
                    unsettled = conn.execute(
                        f"SELECT count(*) AS n FROM {t_tbl} WHERE intent_id = %s AND kind IN ('approve', 'swap') AND status IN ('signed', 'sent', 'broadcast_unknown')",
                        (iid,),
                    ).fetchone()["n"]
                if unsettled:
                    return self._make_result(req, False, intent_id=iid, error=f"no receipt: {str(e)[:250]}", detail={"intent": iid})
                if mined:
                    res = self._finish(req, iid, "partial")
                    res.error = res.error or str(e)[:300]
                    return res
                with transaction() as conn:
                    conn.execute(f"UPDATE {i_tbl} SET state = 'failed', error = %s, updated_at = now() WHERE id = %s", (str(e)[:300], iid))
                    gas = A.charge_gas(conn, spec, iid, req.position_id if req.kind == "sell" else None)
                    conn.execute(f"UPDATE {t_tbl} SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')", (iid,))
                return self._make_result(req, False, intent_id=iid, position_id=req.position_id, error=str(e)[:300],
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

    def _run_plan(self, plan, iid: int, position_id: int | None, *, liquidation: bool = False) -> dict:
        pre_sim_swap(self.wallet, plan)
        for token, spender, amt in plan.approvals:
            self.wallet.approve_exact(token, spender, amt, intent_id=iid, position_id=position_id, liquidation=liquidation)
        for c in plan.pre_calls:
            r = self.wallet.send_and_wait(
                timeout_s=RECEIPT_WAIT_S, to=c.to, data=c.data, value=c.value, kind=c.kind,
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
            timeout_s=RECEIPT_WAIT_S, to=plan.swap.to, data=plan.swap.data, value=plan.swap.value,
            kind="swap", intent_id=iid, position_id=position_id, router=plan.route, quote=plan.quote, build=plan.build,
            liquidation=liquidation,
        )
        if r.get("ok") is None:
            raise NoReceipt(r["hash"], tx_hash=r["hash"], tx_id=r.get("id"))
        if not r["ok"]:
            raise SwapReverted(f"swap {r['hash']} reverted")
        return r

    def _plan(self, token_in: str, token_out: str, amount: int, slip: float, pool: dict | None):
        return self.planner(self.wallet.address, token_in, token_out, amount, slip, rpc=self.wallet.rpc, pool=pool)

    def _check_floor(self, plan, token_in: str, token_out: str, amount_in: int, slip_bps: float, req, pool: dict | None, *, require_floor: bool = True) -> int | None:
        return enforce_plan_floor(
            self.wallet, plan,
            token_in=token_in, token_out=token_out, amount_in=amount_in,
            max_slippage_bps=max(float(slip_bps), float(req.max_slippage_bps)),
            req=req, book=self.spec.market.live_book, pool=pool, spec=self.spec,
            require_floor=require_floor, native_label=self._native_label,
        )

    def _ladder(self, req: EvmRequest) -> list[float]:
        out, s = [], float(req.slippage_bps)
        while s < req.max_slippage_bps:
            out.append(s)
            if config.SLIPPAGE_STEP_BPS <= 0:
                break
            s += config.SLIPPAGE_STEP_BPS
        return out + [float(req.max_slippage_bps)]

    def _price_guard(self, req, amount_in: int, tokens_out: int) -> None:
        ref_price = getattr(req, "ref_price", None)
        if ref_price is None:
            ref_price = getattr(req, "expected_price", None)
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
            self._check_floor(plan, K.NATIVE, req.token, req.amount_in, slip, req, req.pool, require_floor=True)
            self._route(iid, plan.route, "leg1")
            try:
                self._run_plan(plan, iid, None, liquidation=False)
                return self._finish(req, iid, plan.route)
            except SwapReverted as e:
                last = e; log.info("%s buy %s reverted at %.0f bps: %s", self.spec.chain, req.token, slip, e)
        raise last or SwapReverted("no attempt")

    def _buy_two_leg(self, req, iid: int):
        p1 = self._plan(K.NATIVE, req.quote_asset, req.amount_in, req.slippage_bps, None)
        ref_price = getattr(req, "ref_price", None)
        if ref_price is None:
            ref_price = getattr(req, "expected_price", None)
        if ref_price:
            self._price_guard(req, req.amount_in, self._plan(req.quote_asset, req.token, p1.expected_out, req.slippage_bps, req.pool).expected_out)
        self._check_floor(p1, K.NATIVE, req.quote_asset, req.amount_in, req.slippage_bps, req, None, require_floor=True)
        self._route(iid, "two_leg", "leg1")
        self._run_plan(p1, iid, None, liquidation=False)
        bal_base = int(self.wallet.balance_of(req.quote_asset))
        got = min(bal_base, bal_base - self._pre(iid).get(req.quote_asset.lower(), 0))
        self._route(iid, "two_leg", "leg2"); err = None
        if got > 0:
            for slip in self._ladder(req):
                try:
                    p2 = self._plan(req.quote_asset, req.token, got, slip, req.pool)
                    self._check_floor(p2, req.quote_asset, req.token, got, slip, req, req.pool, require_floor=True)
                    self._run_plan(p2, iid, None, liquidation=False)
                    return self._finish(req, iid, "two_leg")
                except SwapReverted as e:
                    err = e; log.info("%s two-leg buy %s reverted at %.0f bps: %s", self.spec.chain, req.token, slip, e)
                except (router.NoRoute, EvmRpcError, K.KyberError) as e:
                    err = e; break
        else:
            err = SwapReverted("base leg delivered 0 quote tokens")
        log.warning("%s two-leg buy of %s stopped after base leg: %s", self.spec.chain, req.token, err)
        if got > 0:
            try:
                p_ref = self._plan(req.quote_asset, K.NATIVE, got, config.SLIPPAGE_FORCED_BPS, None)
                self._check_floor(p_ref, req.quote_asset, K.NATIVE, got, config.SLIPPAGE_FORCED_BPS, req, None, require_floor=True)
                self._run_plan(p_ref, iid, None, liquidation=True)
            except (SwapReverted, router.NoRoute, EvmRpcError, K.KyberError) as e2:
                log.warning("%s returning base of %s failed too (%s): stays a lot", self.spec.chain, req.token, e2)
        return self._finish(req, iid, "two_leg")

    def _sell(self, req: EvmRequest, iid: int) -> EvmResult:
        live_bal = int(self.wallet.balance_of(req.token))
        sell_amt = min(int(req.amount_in), live_bal)
        if sell_amt < int(req.amount_in):
            log.warning("%s %s %s: clamping sell qty from %d to on-chain balanceOf %d",
                        self.spec.chain, req.kind, req.token, req.amount_in, live_bal)
        if sell_amt <= 0:
            raise SwapReverted(f"cannot sell {req.token}: on-chain balanceOf is 0 (requested {req.amount_in})")
        nat_q = _native(req.quote_asset) or req.kind == "liquidate"; last = None
        pool_use = req.pool if nat_q and req.kind != "liquidate" else None
        pool_for_floor = req.pool if req.kind != "liquidate" else None
        for slip in self._ladder(req):
            try:
                plan = self._plan(req.token, K.NATIVE, sell_amt, slip, pool_use)
            except router.NoRoute:
                if nat_q:
                    raise
                return self._sell_two_leg(req, iid, sell_amt)
            try:
                self._check_floor(plan, req.token, K.NATIVE, sell_amt, slip, req, pool_for_floor, require_floor=True)
            except K.KyberError as e:
                if not nat_q and req.pool:
                    log.warning("%s sell %s atomic floor check failed (%s); falling back to two-leg pool exit",
                                self.spec.chain, req.token, e)
                    return self._sell_two_leg(req, iid, sell_amt)
                raise
            self._route(iid, plan.route, "leg1")
            try:
                self._run_plan(plan, iid, req.position_id, liquidation=True)
                return self._finish(req, iid, plan.route)
            except SwapReverted as e:
                last = e; log.info("%s sell %s reverted at %.0f bps: %s", self.spec.chain, req.token, slip, e)
        raise last or SwapReverted("no attempt")

    def _sell_two_leg(self, req: EvmRequest, iid: int, sell_amt: int | None = None) -> EvmResult:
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
            swap_hashes = [
                r["hash"] for r in conn.execute(
                    f"SELECT hash FROM {t_tbl} WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok' ORDER BY id",
                    (iid,),
                ).fetchall()
            ]
        # Perform ALL RPC reads strictly BEFORE opening the Postgres booking transaction.
        toks_read = [tok] + ([base] if base else [])
        post_native, post_bals = read_balances_at(self.wallet, toks_read, rc_block)
        post_tok = post_bals[tok]; post_base = post_bals[base] if base else 0
        receipts_tok = self._receipt_tokens(swap_hashes, tok)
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
                if tok_delta > 0 and spent > 0 and base_left > 0 and left_nat * A.WEI >= spent:
                    orig_left_nat = left_nat
                    left_nat = max(0.0, min((spent - 1) / A.WEI, math.nextafter(spent / A.WEI, 0.0)))
                    while left_nat > 0.0 and int(left_nat * A.WEI) >= spent:
                        left_nat = math.nextafter(left_nat, 0.0)
                    log.warning(
                        "%s intent %d: stray base lot mark %.8f >= spent %.8f; clamping lot basis to %.17g to keep net_spent >= 1 wei",
                        spec.chain, iid, orig_left_nat, spent / A.WEI, left_nat,
                    )
                A.add_leg(conn, spec, intent_id=iid, tx_id=tx_id, position_id=None, leg_no=1, asset_in=spec.u, asset_out=tok,
                          amount_in=spent, amount_out=max(tok_delta, 0), native_in=spent / A.WEI, native_out=None)
                if base_left > 0:
                    A.open_lot(conn, spec, asset=base, qty_raw=base_left, basis=left_nat, source="stray", intent_id=iid)
                if tok_delta > 0 and spent > 0:
                    net_spent = max(1, spent - int(left_nat * A.WEI))
                else:
                    net_spent = max(0, spent - int(left_nat * A.WEI))
                fallback_price: float | None = None
                if tok_delta > 0 and net_spent <= 0:
                    dec = int(req.decimals or 18)
                    tok_whole = tok_delta / (10 ** dec)
                    req_in = int(getattr(req, "amount_in", 0) or 0)
                    if req_in > 0:
                        fallback_price = (req_in / A.WEI) / tok_whole
                    else:
                        rp = getattr(req, "ref_price", None)
                        if rp is None:
                            rp = getattr(req, "expected_price", None)
                        if rp is not None and math.isfinite(float(rp)) and float(rp) > 0.0:
                            fallback_price = float(rp)
                        else:
                            fallback_price = (1.0 / A.WEI) / tok_whole
                    log.warning(
                        "%s intent %d: zero net native spent with tok_delta=%d (concurrent deposit?); using fallback entry_price=%.12g",
                        spec.chain, iid, tok_delta, fallback_price,
                    )
                    record_event(
                        "warning", f"{spec.scope}_live",
                        f"{tok}: zero net native delta on buy intent #{iid}; using fallback entry_price",
                        {"intent": iid, "raw_spent": raw_spent, "tok_delta": tok_delta, "fallback_entry_price": fallback_price},
                    )
                pid, realized = A.book_buy(conn, spec, intent_id=iid, token=tok, pool=(req.pool or {}).get("pool_id"),
                                           quote_asset=(req.quote_asset or ZERO).lower(), native_spent_wei=net_spent,
                                           tokens_raw=max(tok_delta, 0), decision_id=req.decision_id, ts=now,
                                           hold_s=req.hold_s, strategy=req.strategy, decimals=int(req.decimals or 18),
                                           add=req.add, fallback_entry_price=fallback_price)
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
        if receipts_tok is not None and receipts_tok != tok_delta and req.kind != "liquidate":
            record_event("warning", f"{spec.scope}_live",
                         f"{tok}: balance moved {tok_delta} but receipts' Transfer logs say {receipts_tok}", {"intent": iid})
        det = {f"{spec.u}_delta_wei": nat_delta, "native_delta_wei": nat_delta, "token_delta": tok_delta,
               "gas_wei": gas, "base_left": base_left, "intent": iid}
        return self._make_result(req, ok, intent_id=iid, position_id=pid, route=route, realized=realized,
                                 error=None if ok else "no tokens moved", detail=det)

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
            log.warning("%s _receipt_tokens RPC error for %s: %s; proceeding with balance delta", self.spec.scope, token, e)
            return None

    def _settle_tx(self, tx: dict) -> None:
        if self._settle_tx_fn is not None:
            self._settle_tx_fn(self.wallet, tx)
        else:
            settle_tx(self.spec, self.wallet, tx)

    def recover(self, *, _invoke_on_done: bool = True) -> dict:
        spec = self.spec; t_tbl = spec.t("txs"); i_tbl = spec.t("intents"); book = spec.market.live_book
        valid_fields = {f.name for f in fields(self._request_cls)}
        out = {"txs": 0, "intents": 0}
        recovered_results: list = []
        with self.wallet.lock, chain_lock(spec.scope):
            with transaction() as conn:
                if hasattr(self.wallet, "verify_reorgs"):
                    self.wallet.verify_reorgs(conn)
                txs = [dict(r) for r in conn.execute(
                    f"SELECT * FROM {t_tbl} WHERE from_addr = %s AND applied_at IS NULL "
                    "AND status IN ('signed', 'sent', 'broadcast_unknown') "
                    "ORDER BY nonce, (CASE WHEN kind = 'cancel' THEN 1 ELSE 0 END), id",
                    (self.wallet.address,),
                ).fetchall()]
            for tx in txs:
                self._settle_tx(tx); out["txs"] += 1
            with transaction() as conn:
                intents = [dict(r) for r in conn.execute(
                    f"SELECT * FROM {i_tbl} WHERE book = %s AND state NOT IN ('done', 'failed', 'aborted') ORDER BY id",
                    (book,),
                ).fetchall()]
            for it in intents:
                plan_obj = it["plan"] or {}
                saved = plan_obj.get("req") or {"kind": it["kind"], "token": it["token"]}
                req = self._request_cls(**{k: v for k, v in saved.items() if k in valid_fields})
                iid = int(it["id"])
                with transaction() as conn:
                    mined = conn.execute(f"SELECT count(*) AS n FROM {t_tbl} WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok'", (iid,)).fetchone()["n"]
                    unsettled = conn.execute(
                        f"SELECT count(*) AS n FROM {t_tbl} WHERE intent_id = %s AND kind IN ('approve', 'swap') AND status IN ('signed', 'sent', 'broadcast_unknown')",
                        (iid,),
                    ).fetchone()["n"]
                if unsettled:
                    log.warning("%s recover: intent %s still has %d unsettled tx(s); keeping open", spec.scope, iid, unsettled)
                    continue
                if plan_obj.get("reorged_out") and it.get("position_id") is not None:
                    pid_existing = int(it["position_id"])
                    if mined:
                        with transaction() as conn:
                            conn.execute(f"UPDATE {i_tbl} SET state = 'done', error = NULL, updated_at = now() WHERE id = %s", (iid,))
                            conn.execute(f"UPDATE {t_tbl} SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')", (iid,))
                        res = self._make_result(req, True, intent_id=iid, position_id=pid_existing, route=it.get("route"), detail={"intent": iid, "remined": True})
                    else:
                        reopened = False
                        if it["kind"] == "sell":
                            try:
                                bal_tok = int(self.wallet.balance_of(req.token))
                            except EvmRpcError:
                                bal_tok = 1
                            with transaction() as conn:
                                if bal_tok > 0:
                                    reopened = A.reopen_reorged_sell_position(
                                        conn, spec, intent_table=i_tbl, intent_id=iid, position_id=pid_existing,
                                    ) is not None
                                conn.execute(
                                    f"UPDATE {i_tbl} SET state = 'failed', error = %s, updated_at = now() WHERE id = %s",
                                    ("reorged_out: sell did not re-mine; position reopened" if reopened else "reorged_out: sell did not re-mine", iid),
                                )
                                A.charge_gas(conn, spec, iid, pid_existing)
                                conn.execute(f"UPDATE {t_tbl} SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')", (iid,))
                        else:
                            with transaction() as conn:
                                conn.execute(f"UPDATE {i_tbl} SET state = 'failed', error = 'reorged_out: buy did not re-mine; reconcile required', updated_at = now() WHERE id = %s", (iid,))
                                A.charge_gas(conn, spec, iid, pid_existing)
                                conn.execute(f"UPDATE {t_tbl} SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')", (iid,))
                            record_event("error", f"{spec.scope}_live", f"reorged_out buy intent #{iid} (position #{pid_existing}) did not re-mine; reconciliation required",
                                         {"intent_id": iid, "position_id": pid_existing, "token": req.token})
                        res = self._make_result(req, False, intent_id=iid, position_id=pid_existing, error="reorged_out: no swap mined",
                                                detail={"intent": iid, "position_reopened": reopened})
                elif mined:
                    res = self._finish(req, iid, it.get("route"))
                else:
                    with transaction() as conn:
                        conn.execute(f"UPDATE {i_tbl} SET state = 'failed', error = 'recovered: no swap mined', updated_at = now() WHERE id = %s", (iid,))
                        A.charge_gas(conn, spec, iid, req.position_id if req.kind == "sell" else None)
                        conn.execute(f"UPDATE {t_tbl} SET applied_at = now() WHERE intent_id = %s AND applied_at IS NULL AND status IN ('mined_ok', 'reverted')", (iid,))
                    res = self._make_result(req, False, intent_id=iid, error="recovered: no swap mined", detail={"intent": iid})
                with self._mu:
                    self.results.append(res); self._unqueue(req)
                recovered_results.append(res)
                out["intents"] += 1
        self._last_recovered = recovered_results
        for res in recovered_results:
            self._circuit(res)
            if _invoke_on_done:
                self._notify_done(res)
        if out["txs"] or out["intents"]:
            record_event("warning", f"{spec.scope}_live", f"recovered unfinished {spec.market.name} transactions/intents", out)
        return out
