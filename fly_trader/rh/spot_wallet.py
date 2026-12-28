"""The dedicated RH Spot ETH wallet: nonces, fees, signing, persist-before-broadcast, receipts, exact ERC-20 approvals.

Reuses ``rh.wallet`` primitives (``wallet_lock``, ``Eip1559Tx``, ``sign``, RPC reads, fee/gas helpers, errors), while
guarding with ``rh.spot_guard`` and persisting strictly into ``rh_spot_txs`` (never ``rh_txs``).
"""
from __future__ import annotations

import hashlib
import json
import logging
import time

from .. import config
from ..db.connection import transaction
from ..chain.evm import EvmRpcError
from . import abi, spot_guard
from .tx import Eip1559Tx, sign
from .wallet import (
    GAS_MARGIN_ADD,
    GAS_MARGIN_DEN,
    GAS_MARGIN_NUM,
    KNOWN_TX_PHRASES,
    MAX_UINT,
    RECEIPT_POLL_S,
    FeeTooHigh,
    NoReceipt,
    SendFailed,
    _calldata,
    wallet_lock,
)

log = logging.getLogger(__name__)

__all__ = [
    "RhSpotWallet",
    "KNOWN_TX_PHRASES",
    "FeeTooHigh",
    "NoReceipt",
    "SendFailed",
    "wallet_lock",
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

    def _settle_unconfirmed(self, conn) -> None:
        rows = conn.execute(
            "SELECT id, hash, nonce FROM rh_spot_txs WHERE from_addr = %s AND status IN ('signed', 'sent') ORDER BY nonce, id",
            (self.address,),
        ).fetchall()
        for row in rows:
            try:
                rc = self.rpc.receipt(row["hash"])
                if rc is not None and rc.get("blockNumber"):
                    self.record_receipt(conn, int(row["id"]), rc)
                    continue
                if self.rpc.tx_count(self.address, "latest") > int(row["nonce"]):
                    rc2 = self.rpc.receipt(row["hash"])
                    if rc2 is not None and rc2.get("blockNumber"):
                        self.record_receipt(conn, int(row["id"]), rc2)
                    else:
                        conn.execute(
                            "UPDATE rh_spot_txs SET status = 'replaced', applied_at = now(), updated_at = now() "
                            "WHERE id = %s AND status IN ('signed', 'sent')",
                            (int(row["id"]),),
                        )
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
    def send(self, *, to: str, data=b"", value: int = 0, kind: str, intent_id: int | None = None, position_id: int | None = None,
             gas: int | None = None, nonce: int | None = None, fees: tuple[int, int] | None = None, router: str | None = None,
             quote: dict | None = None, build: dict | None = None, on_persist=None) -> dict:
        """Sign, persist to ``rh_spot_txs``, and broadcast. Returns ``{id, hash, nonce, gas, max_fee}``."""
        data = _calldata(data)
        with self.lock:
            gas = gas or self.estimate(to, data, value)
            mx, tip = fees or self.fees()
            with transaction() as conn:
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
            except EvmRpcError as e:
                msg = (e.message or "").lower()
                if any(p in msg for p in KNOWN_TX_PHRASES):
                    pass
                else:
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE rh_spot_txs SET status = 'dropped', error = %s, updated_at = now() WHERE id = %s",
                            (str(e)[:300], tid),
                        )
                    raise SendFailed(str(e)) from None
            with transaction() as conn:
                conn.execute("UPDATE rh_spot_txs SET status = 'sent', updated_at = now() WHERE id = %s AND status = 'signed'", (tid,))
            return {"id": tid, "hash": stx.hash, "nonce": n, "gas": gas, "max_fee": mx}

    def wait(self, tx_hash: str, timeout_s: float = 120.0, confirmations: int | None = None) -> dict | None:
        """Receipt once it has ``confirmations`` blocks on top (``RH_CONFIRMATIONS``), or None on timeout."""
        conf = config.RH_CONFIRMATIONS if confirmations is None else confirmations
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rc = self.rpc.receipt(tx_hash)
            if rc is not None and rc.get("blockNumber"):
                if self.rpc.block_number("latest") - int(rc["blockNumber"], 16) >= conf:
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

    def cancel(self, nonce: int, prev_max_fee: int) -> dict:
        """Replace whatever sits at ``nonce`` with a 0-value self-transfer at >= 1.25x its fee."""
        mx, tip = self.fees()
        mx = max(mx, prev_max_fee * 5 // 4 + 1)
        tip = min(max(tip, 1), mx)
        return self.send(to=self.address, data=b"", value=0, kind="cancel", gas=21_000, nonce=nonce, fees=(mx, tip))

    # ---- ERC-20 approvals: exact, never unlimited
    def approve_exact(self, token: str, spender: str, amount: int, *, intent_id: int | None = None, position_id: int | None = None) -> dict | None:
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
                        kind="approve", intent_id=intent_id, position_id=position_id,
                    )
                    if z.get("ok") is None:
                        raise NoReceipt(z["hash"])
                    if not z.get("ok"):
                        raise SendFailed(f"resetting the allowance of {token} failed")
            r = self.send_and_wait(to=token, data=data, kind="approve", intent_id=intent_id, position_id=position_id)
            if r.get("ok") is None:
                raise NoReceipt(r["hash"])
            if not r.get("ok"):
                raise SendFailed(f"approve {token} -> {spender} reverted")
            return r
