"""The dedicated RH Spot ETH wallet: nonces, fees, signing, persist-before-broadcast, finality/reorg checks, exact ERC-20 approvals.

Delegates broadcast classification, concrete-block replacement detection, post-confirmation reorg checks, bounded
cancel fee calculation, and dynamic live/circuit gating to ``evm/wallet.py``, while guarding with ``rh/spot_guard``
and persisting strictly into ``rh_spot_txs`` (never ``rh_txs``).
"""
from __future__ import annotations

import hashlib
import json
import logging
import time

from .. import config
from ..chain.evm import EvmRpcError
from ..db.connection import transaction
from ..evm.wallet import (
    FINALITY_BLOCKS,
    GAS_MARGIN_ADD,
    GAS_MARGIN_DEN,
    GAS_MARGIN_NUM,
    KNOWN_TX_PHRASES,
    MAX_UINT,
    UNSETTLED_STATUSES,
    FeeTooHigh,
    NoReceipt,
    SendFailed,
    _calldata,
    _mark_tx_replaced,
    assert_send_allowed,
    chain_lock,
    compute_cancel_fees,
    confirmed_receipt,
    is_confirmed_replaced,
    is_deterministic_send_rejection,
    verify_recent_mined,
)
from ..markets import RH_SPOT_CIRCUIT
from . import abi, spot_guard
from .tx import Eip1559Tx, sign
from .wallet import wallet_lock

log = logging.getLogger(__name__)
RECEIPT_POLL_S = 1.0

__all__ = [
    "RhSpotWallet",
    "KNOWN_TX_PHRASES",
    "UNSETTLED_STATUSES",
    "FeeTooHigh",
    "NoReceipt",
    "SendFailed",
    "wallet_lock",
    "chain_lock",
]


class RhSpotWallet:
    """Dedicated RH Spot wallet persisting every transaction strictly to ``rh_spot_txs``."""

    def __init__(self, rpc, key: bytes | None = None, address: str | None = None):
        self.rpc = rpc
        if key is None:
            key, address = spot_guard.check(rpc)
        self._key = key
        self.address = (address or "").lower()
        self.lock = wallet_lock(self.address)

    # ---- chain reads
    def balance(self, block: str = "latest") -> int:
        return self.rpc.get_balance(self.address, block)

    def balance_of(self, token: str, owner: str | None = None, block: str = "latest") -> int:
        return abi.decode(
            ["uint256"],
            bytes.fromhex(self.rpc.eth_call(token, "0x" + abi.encode_call("balanceOf(address)", owner or self.address).hex(), block)[2:]),
        )[0]

    def allowance(self, token: str, spender: str, owner: str | None = None) -> int:
        data = abi.encode_call("allowance(address,address)", owner or self.address, spender)
        return abi.decode(["uint256"], bytes.fromhex(self.rpc.eth_call(token, "0x" + data.hex())[2:]))[0]

    def decimals(self, token: str) -> int:
        return abi.decode(["uint8"], bytes.fromhex(self.rpc.eth_call(token, "0x" + abi.selector("decimals()").hex())[2:]))[0]

    # ---- fees, gas, nonces
    def fees(self) -> tuple[int, int]:
        """(max fee, tip) per gas in wei."""
        cap = int(config.RH_MAX_FEE_GWEI * 1e9)
        base = self.rpc.base_fee()
        tip = self.rpc.max_priority_fee()
        if base + tip > cap:
            raise FeeTooHigh(f"base fee {base / 1e9:.3f} gwei + tip over the {config.RH_MAX_FEE_GWEI} gwei cap")
        mx = min(2 * base + tip, cap)
        return mx, min(tip, mx)

    def estimate(self, to: str, data: bytes, value: int = 0) -> int:
        g = self.rpc.estimate_gas({"from": self.address, "to": to, "data": "0x" + data.hex(), "value": hex(value)})
        return g * GAS_MARGIN_NUM // GAS_MARGIN_DEN + GAS_MARGIN_ADD

    def simulate(self, to: str, data: bytes, value: int = 0, block: str = "latest", state_overrides: dict | None = None) -> str:
        """``eth_call`` as this wallet; raises ``EvmRpcError`` on revert."""
        params: list = [{"from": self.address, "to": to, "data": "0x" + data.hex(), "value": hex(value)}, block]
        if state_overrides is not None:
            params.append(state_overrides)
        return self.rpc.call("eth_call", params)

    def verify_reorgs(self, conn, *, finality_blocks: int = FINALITY_BLOCKS) -> list[dict]:
        return verify_recent_mined(
            conn, self.rpc, "rh_spot_txs", self.address,
            finality_blocks=finality_blocks, source="rh_spot_live",
            circuit_id=RH_SPOT_CIRCUIT, flow_table="rh_spot_wallet_flows",
        )

    def _settle_unconfirmed(self, conn) -> None:
        conf = config.RH_CONFIRMATIONS
        self.verify_reorgs(conn)
        rows = conn.execute(
            "SELECT id, hash, nonce, kind FROM rh_spot_txs WHERE from_addr = %s AND status IN ('signed', 'sent', 'broadcast_unknown') ORDER BY nonce, id",
            (self.address,),
        ).fetchall()
        for row in rows:
            try:
                rc, ok_conf = confirmed_receipt(self.rpc, row["hash"], conf)
                if ok_conf and rc is not None:
                    self.record_receipt(conn, int(row["id"]), rc)
                    continue
                if rc is not None:
                    continue
                replaced, rc_orig = is_confirmed_replaced(conn, self.rpc, "rh_spot_txs", self.address, row["hash"], int(row["nonce"]), conf)
                if rc_orig is not None:
                    self.record_receipt(conn, int(row["id"]), rc_orig)
                elif replaced:
                    _mark_tx_replaced(conn, "rh_spot_txs", "rh_spot_wallet_flows", int(row["id"]), row["hash"], row["kind"])
            except EvmRpcError as e:
                log.warning("rh_spot next_nonce: could not check unconfirmed tx %s: %s", row["hash"], e)

    def next_nonce(self, conn) -> int:
        self._settle_unconfirmed(conn)
        chain = self.rpc.tx_count(self.address, "pending")
        r = conn.execute(
            "SELECT max(nonce) AS n FROM rh_spot_txs WHERE from_addr = %s AND status NOT IN ('dropped', 'replaced')",
            (self.address,),
        ).fetchone()
        return max(chain, (int(r["n"]) + 1) if r and r["n"] is not None else 0)

    # ---- send
    def send(
        self,
        *,
        to: str,
        data=b"",
        value: int = 0,
        kind: str,
        intent_id: int | None = None,
        position_id: int | None = None,
        gas: int | None = None,
        nonce: int | None = None,
        fees: tuple[int, int] | None = None,
        router: str | None = None,
        quote: dict | None = None,
        build: dict | None = None,
        on_persist=None,
        liquidation: bool = False,
    ) -> dict:
        """Sign, persist to ``rh_spot_txs``, and broadcast with dynamic live/Circuit-6 gating and safe error status."""
        data = _calldata(data)
        with self.lock:
            if kind not in ("transfer", "cancel") and not liquidation and not config.RH_SPOT_LIVE_ENABLED:
                raise spot_guard.SigningRefused("RH_SPOT_LIVE_ENABLED is off")
            gas = gas or self.estimate(to, data, value)
            mx, tip = fees or self.fees()
            with transaction() as conn:
                assert_send_allowed(
                    conn,
                    live_enabled=bool(config.RH_SPOT_LIVE_ENABLED),
                    live_flag_name="RH_SPOT_LIVE_ENABLED",
                    circuit_id=RH_SPOT_CIRCUIT,
                    kind=kind,
                    liquidation=liquidation,
                    signing_refused_cls=spot_guard.SigningRefused,
                )
                n = self.next_nonce(conn) if nonce is None else nonce
                stx = sign(
                    Eip1559Tx(
                        chain_id=self.rpc.chain_id, nonce=n, max_priority_fee_per_gas=tip, max_fee_per_gas=mx,
                        gas=gas, to=to.lower(), value=value, data=data,
                    ),
                    self._key,
                )
                row = conn.execute(
                    "INSERT INTO rh_spot_txs (intent_id, position_id, kind, from_addr, nonce, hash, raw, to_addr, value_wei, "
                    "data_sha256, gas_limit, max_fee_wei, max_prio_wei, router, quote, build) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT (hash) DO UPDATE SET status = CASE WHEN rh_spot_txs.status = 'dropped' THEN 'signed' ELSE rh_spot_txs.status END, "
                    "error = NULL, updated_at = now() RETURNING id",
                    (intent_id, position_id, kind, self.address, n, stx.hash, stx.raw_hex, to.lower(), value,
                     hashlib.sha256(data).hexdigest(), gas, mx, tip, router,
                     json.dumps(quote) if quote else None, json.dumps(build) if build else None),
                ).fetchone()
                if on_persist is not None:
                    on_persist(conn, int(row["id"]))
            tid = int(row["id"])
            try:
                self.rpc.send_raw(stx.raw_hex)
            except Exception as e:
                msg = ((e.message if isinstance(e, EvmRpcError) else str(e)) or "").lower()
                if isinstance(e, EvmRpcError) and any(p in msg for p in KNOWN_TX_PHRASES):
                    pass
                elif is_deterministic_send_rejection(e, self.rpc, self.address, n, stx.hash):
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE rh_spot_txs SET status = 'dropped', error = %s, updated_at = now() WHERE id = %s",
                            (str(e)[:300], tid),
                        )
                        if kind == "transfer":
                            conn.execute(
                                "UPDATE rh_spot_wallet_flows SET status = 'failed' WHERE tx_hash = %s AND status = 'pending'",
                                (stx.hash,),
                            )
                    raise SendFailed(str(e)) from None
                else:
                    log.warning("rh_spot send_raw ambiguous error for %s (nonce %d): %s; marking broadcast_unknown", stx.hash, n, e)
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE rh_spot_txs SET status = 'broadcast_unknown', error = %s, updated_at = now() WHERE id = %s AND status = 'signed'",
                            (str(e)[:300], tid),
                        )
                    raise NoReceipt(f"broadcast unknown ({stx.hash}): {str(e)[:200]}", tx_hash=stx.hash, tx_id=tid) from None
            with transaction() as conn:
                conn.execute("UPDATE rh_spot_txs SET status = 'sent', updated_at = now() WHERE id = %s AND status = 'signed'", (tid,))
            return {"id": tid, "hash": stx.hash, "nonce": n, "gas": gas, "max_fee": mx, "max_prio": tip}

    def wait(self, tx_hash: str, timeout_s: float = 120.0, confirmations: int | None = None) -> dict | None:
        """Receipt once it has ``confirmations`` blocks on top (``RH_CONFIRMATIONS``), or None on timeout."""
        conf = config.RH_CONFIRMATIONS if confirmations is None else confirmations
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rc, ok_conf = confirmed_receipt(self.rpc, tx_hash, conf)
            if ok_conf and rc is not None:
                return rc
            time.sleep(RECEIPT_POLL_S)
        return None

    @staticmethod
    def record_receipt(conn, tx_id: int, rc: dict) -> dict:
        """Store a receipt's outcome on its ``rh_spot_txs`` row. Books withdrawals via ``spot_withdraw.book``."""
        gas_used = int(rc["gasUsed"], 16)
        price = int(rc.get("effectiveGasPrice") or "0x0", 16)
        fee = gas_used * price
        ok = int(rc.get("status", "0x0"), 16) == 1
        row = conn.execute(
            "UPDATE rh_spot_txs SET status = %s, block = %s, block_hash = %s, gas_used = %s, eff_gas_price_wei = %s, fee_wei = %s, "
            "fee_at = COALESCE(fee_at, now()), updated_at = now() WHERE id = %s RETURNING kind",
            ("mined_ok" if ok else "reverted", int(rc["blockNumber"], 16), rc.get("blockHash"), gas_used, price, fee, tx_id),
        ).fetchone()
        if row is not None and row["kind"] == "transfer":
            from .spot_withdraw import book
            book(conn, tx_id, ok)
        return {"ok": ok, "fee_wei": fee, "gas_used": gas_used, "block": int(rc["blockNumber"], 16)}

    def send_and_wait(self, timeout_s: float = 120.0, **kw) -> dict:
        with self.lock:
            s = self.send(**kw)
            rc = self.wait(s["hash"], timeout_s)
            if rc is None:
                return {**s, "ok": None, "receipt": None}
            with transaction() as conn:
                out = self.record_receipt(conn, s["id"], rc)
            return {**s, **out, "receipt": rc}

    def cancel(
        self,
        nonce: int,
        prev_max_fee: int,
        prev_prio_fee: int = 0,
        *,
        intent_id: int | None = None,
        position_id: int | None = None,
    ) -> dict:
        """Replace whatever sits at ``nonce`` with a 0-value self-transfer bumping both prio and max fee by >=25% + 1 wei."""
        with self.lock:
            with transaction() as conn:
                prev = conn.execute(
                    "SELECT COALESCE(max(max_fee_wei), 0) AS mf, COALESCE(max(max_prio_wei), 0) AS mp "
                    "FROM rh_spot_txs WHERE from_addr = %s AND nonce = %s AND status <> 'dropped'",
                    (self.address, int(nonce)),
                ).fetchone()
            old_max = max(int(prev_max_fee or 0), int(prev["mf"] or 0) if prev else 0)
            old_prio = max(int(prev_prio_fee or 0), int(prev["mp"] or 0) if prev else 0)
            mx, tip = compute_cancel_fees(old_max, old_prio, self.rpc.base_fee(), self.rpc.max_priority_fee(), config.RH_MAX_FEE_GWEI)
            return self.send(
                to=self.address, data=b"", value=0, kind="cancel",
                intent_id=intent_id, position_id=position_id,
                gas=21_000, nonce=nonce, fees=(mx, tip),
            )

    # ---- ERC-20 approvals: exact, never unlimited
    def approve_exact(
        self,
        token: str,
        spender: str,
        amount: int,
        *,
        intent_id: int | None = None,
        position_id: int | None = None,
        liquidation: bool = False,
    ) -> dict | None:
        if amount <= 0 or amount >= MAX_UINT // 2:
            raise ValueError(f"refusing an approval of {amount}: exact amounts only, never unlimited")
        with self.lock:
            cur = self.allowance(token, spender)
            if cur >= amount:
                return None
            data = abi.encode_call("approve(address,uint256)", spender, amount)
            if cur > 0:
                try:
                    self.simulate(token, data)
                except EvmRpcError:
                    z = self.send_and_wait(
                        to=token, data=abi.encode_call("approve(address,uint256)", spender, 0),
                        kind="approve", intent_id=intent_id, position_id=position_id, liquidation=liquidation,
                    )
                    if z.get("ok") is None:
                        raise NoReceipt(z["hash"], tx_hash=z["hash"], tx_id=z.get("id"))
                    if not z.get("ok"):
                        raise SendFailed(f"resetting the allowance of {token} failed")
            r = self.send_and_wait(
                to=token, data=data, kind="approve",
                intent_id=intent_id, position_id=position_id, liquidation=liquidation,
            )
            if r.get("ok") is None:
                raise NoReceipt(r["hash"], tx_hash=r["hash"], tx_id=r.get("id"))
            if not r.get("ok"):
                raise SendFailed(f"approve {token} -> {spender} reverted")
            return r
