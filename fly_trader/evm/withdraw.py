"""Native-currency withdrawals for any EVM chain spec (to operator-allowlisted ``*_FUNDING_ADDRESSES`` only).

Holds the wallet lock and chain-scoped Postgres advisory lock shared with live swaps/reconcile, and persists a
``status='pending'`` row in ``{p}wallet_flows`` (keyed by ``tx_hash``) in the same transaction as ``{p}txs`` BEFORE
broadcasting — updating it to ``'confirmed'`` or ``'failed'`` upon settlement.
"""
from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation

from ..agent import rails
from ..chain.evm import is_address
from ..db.apilog import record_event
from ..db.connection import transaction
from . import guard
from .rpc import EvmChainRpc
from .spec import EvmChainSpec
from .wallet import EvmWallet, NoReceipt, chain_lock

WEI = 10 ** 18
RECEIPT_WAIT_S = 120.0


class WithdrawRefused(RuntimeError):
    pass


def destinations(spec: EvmChainSpec) -> list[str]:
    return [a.lower() for a in spec.funding_addresses() if is_address(a)]


def wallet(spec: EvmChainSpec, to: str, rpc=None, *, guard_mod=None, wallet_cls=None, rpc_cls=None) -> EvmWallet:
    rpc = rpc or (rpc_cls() if rpc_cls is not None else EvmChainRpc(spec))
    if guard_mod is not None:
        key, addr = guard_mod.check_withdrawal(rpc, to)
    else:
        key, addr = guard.check_withdrawal(spec, rpc, to)
    if wallet_cls is not None:
        return wallet_cls(rpc, key, addr)
    return EvmWallet(spec, rpc, key, addr)


def limits(spec: EvmChainSpec, w: EvmWallet, to: str) -> dict:
    balance = w.balance(); mx, tip = w.fees(); gas = w.estimate(to, b"", 0)
    with transaction() as conn:
        n_open = int(conn.execute(f"SELECT (SELECT count(*) FROM positions WHERE book = %s AND status = 'open') + "
                                  f"(SELECT count(*) FROM {spec.t('base_lots')} WHERE status = 'open') AS n",
                                  (spec.market.live_book,)).fetchone()["n"])
    keep = int(spec.market.gas_reserve() * WEI) if n_open else 0
    return {"balance": balance, "gas": gas, "max_fee": mx, "tip": tip, "fee": gas * mx, "keep": keep, "n_open": n_open,
            "max": max(0, balance - gas * mx - keep)}


def plan(spec: EvmChainSpec, lim: dict, amount: float | None) -> tuple[int, str | None]:
    unit = spec.market.unit
    if amount is None:
        wei = lim["max"]
    else:
        if isinstance(amount, bool):
            return 0, "invalid amount"
        try:
            af = float(amount)
        except (TypeError, ValueError):
            return 0, "invalid amount"
        if not math.isfinite(af):
            return 0, "invalid amount"
        try:
            wei = int(Decimal(str(amount)) * WEI)
        except (InvalidOperation, ValueError):
            return 0, "invalid amount"
    if wei <= 0:
        return 0, "nothing to withdraw" if amount is None else "enter an amount"
    if wei > lim["max"]:
        return wei, (f"at most {lim['max'] / WEI:.6f} {unit} can go out"
                     + (f": {lim['keep'] / WEI:g} {unit} stays for the gas of {lim['n_open']} open live position(s)" if lim["keep"] else " after gas"))
    return wei, None


def _persist_pending_flow(conn, spec: EvmChainSpec, tx_id: int) -> None:
    tx_tbl = spec.t("txs")
    flow_tbl = spec.t("wallet_flows")
    tx = conn.execute(f"SELECT hash, value_wei, to_addr FROM {tx_tbl} WHERE id = %s", (tx_id,)).fetchone()
    if tx is None:
        return
    conn.execute(
        f"INSERT INTO {flow_tbl} (direction, kind, wei, note, tx_hash, status) "
        "VALUES ('out', 'withdrawal', %s, %s, %s, 'pending') "
        "ON CONFLICT (tx_hash) WHERE tx_hash IS NOT NULL DO UPDATE "
        f"SET status = CASE WHEN {flow_tbl}.status = 'failed' THEN 'pending' ELSE {flow_tbl}.status END",
        (int(tx["value_wei"]), f"to {tx['to_addr']} ({tx['hash']})", tx["hash"]),
    )


def book(conn, spec: EvmChainSpec, tx_id: int, ok: bool) -> None:
    flow_tbl = spec.t("wallet_flows")
    tx = conn.execute(f"UPDATE {spec.t('txs')} SET applied_at = now() WHERE id = %s AND applied_at IS NULL RETURNING value_wei, to_addr, hash, block",
                      (tx_id,)).fetchone()
    if tx is None:
        return
    if not ok:
        conn.execute(
            f"UPDATE {flow_tbl} SET status = 'failed', block = COALESCE(block, %s) WHERE tx_hash = %s AND status = 'pending'",
            (tx["block"], tx["hash"]),
        )
        return
    updated = conn.execute(
        f"UPDATE {flow_tbl} SET status = 'confirmed', block = %s WHERE tx_hash = %s AND status = 'pending' RETURNING id",
        (tx["block"], tx["hash"]),
    ).fetchone()
    transitioned = updated is not None
    if not transitioned:
        exists = conn.execute(
            f"SELECT id, status FROM {flow_tbl} WHERE tx_hash = %s",
            (tx["hash"],),
        ).fetchone()
        if exists is None:
            conn.execute(
                f"INSERT INTO {flow_tbl} (block, direction, kind, wei, note, tx_hash, status) "
                "VALUES (%s, 'out', 'withdrawal', %s, %s, %s, 'confirmed')",
                (tx["block"], int(tx["value_wei"]), f"to {tx['to_addr']} ({tx['hash']})", tx["hash"]),
            )
            transitioned = True
    if transitioned:
        already = conn.execute(
            "SELECT 1 FROM circuit_events WHERE kind = 'withdrawal' AND detail->>'hash' = %s LIMIT 1",
            (tx["hash"],),
        ).fetchone()
        if already is None:
            rails.record_withdrawal(conn, {spec.u: int(tx["value_wei"]) / WEI, "to": tx["to_addr"], "hash": tx["hash"]}, spec.market.circuit_id)


def settle_pending(spec: EvmChainSpec, w: EvmWallet, *, settle_tx_fn=None) -> list[str]:
    from .exec import settle_tx
    q = (
        f"SELECT * FROM {spec.t('txs')} WHERE from_addr = %s AND kind = 'transfer' AND applied_at IS NULL "
        "AND status IN ('signed', 'sent', 'broadcast_unknown') ORDER BY nonce, id"
    )
    with transaction() as conn:
        rows = [dict(r) for r in conn.execute(q, (w.address,)).fetchall()]
    for tx in rows:
        if settle_tx_fn is not None:
            settle_tx_fn(w, tx)
        else:
            settle_tx(spec, w, tx)
    with transaction() as conn:
        return [r["hash"] for r in conn.execute(q, (w.address,)).fetchall()]


def withdraw(
    spec: EvmChainSpec,
    amount: float | None,
    to: str,
    rpc=None,
    w: EvmWallet | None = None,
    *,
    guard_mod=None,
    wallet_cls=None,
    rpc_cls=None,
    settle_tx_fn=None,
    receipt_wait_s: float | None = None,
) -> dict:
    to = to.lower()
    if w is None:
        w = wallet(spec, to, rpc, guard_mod=guard_mod, wallet_cls=wallet_cls, rpc_cls=rpc_cls)
    elif guard_mod is not None:
        guard_mod.check_withdrawal(w.rpc, to)
    else:
        guard.check_withdrawal(spec, w.rpc, to)
    wait_s = RECEIPT_WAIT_S if receipt_wait_s is None else float(receipt_wait_s)
    with w.lock, chain_lock(spec.scope):
        if left := settle_pending(spec, w, settle_tx_fn=settle_tx_fn):
            raise WithdrawRefused(f"an earlier withdrawal ({left[0]}) has not landed yet: try again in a few minutes")
        lim = limits(spec, w, to)
        wei, why = plan(spec, lim, amount)
        if why:
            raise WithdrawRefused(why)
        try:
            s = w.send(
                to=to, data=b"", value=wei, kind="transfer", gas=lim["gas"], fees=(lim["max_fee"], lim["tip"]),
                on_persist=lambda conn, tid: _persist_pending_flow(conn, spec, tid),
            )
        except NoReceipt as e:
            return {"status": "pending", "hash": e.tx_hash, "wei": wei, "to": to, "block": None}
        rc = w.wait(s["hash"], wait_s)
        if rc is None:
            return {"status": "pending", "hash": s["hash"], "wei": wei, "to": to, "block": None}
        with transaction() as conn:
            res = w.record_receipt(conn, s["id"], rc)
    status = "mined_ok" if res["ok"] else "reverted"
    record_event("info" if res["ok"] else "warning", f"{spec.scope}_wallet",
                 f"withdrawal of {wei / WEI:.6f} {spec.market.unit} to {to}: {status}", {"hash": s["hash"]})
    return {"status": status, "hash": s["hash"], "wei": wei, "to": to, "block": res["block"]}
