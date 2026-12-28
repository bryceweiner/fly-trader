"""Generalized EVM bot wallet (nonces, gas caps, persist-before-broadcast, exact ERC-20 approvals)."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time

from ..db.connection import transaction
from ..chain.evm import EvmRpcError
from . import abi, guard
from .spec import EvmChainSpec
from .tx import Eip1559Tx, sign

log = logging.getLogger(__name__)
GAS_MARGIN_NUM, GAS_MARGIN_DEN, GAS_MARGIN_ADD = 13, 10, 10_000
RECEIPT_POLL_S = 1.0
MAX_UINT = 2 ** 256 - 1
KNOWN_TX_PHRASES = ("already known", "known transaction", "already in mempool", "transaction already imported")


class FeeTooHigh(RuntimeError):
    pass


class SendFailed(RuntimeError):
    pass


class NoReceipt(RuntimeError):
    """Sent, no receipt within the wait: left to ``recover`` (the intent stays open, its token pending)."""


class WalletLock:
    """One (chain, address) -> one transaction in flight across threads and processes."""

    def __init__(self, chain: str, address: str):
        self.key = int.from_bytes(hashlib.sha256((f"{chain}-wallet:" + address.lower()).encode()).digest()[:8], "big", signed=True)
        self._t = threading.RLock(); self._depth = 0; self._conn = None

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if not self._t.acquire(blocking, timeout):
            return False
        if self._depth == 0:
            from ..db.connection import connect
            conn = connect(autocommit=True)
            deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            while not conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (self.key,)).fetchone()["ok"]:
                if not blocking or (deadline is not None and time.monotonic() > deadline):
                    conn.close(); self._t.release()
                    return False
                time.sleep(0.2)
            self._conn = conn
        self._depth += 1
        return True

    def release(self) -> None:
        self._depth -= 1
        if self._depth == 0 and self._conn is not None:
            try:
                self._conn.execute("SELECT pg_advisory_unlock(%s)", (self.key,))
            finally:
                self._conn.close(); self._conn = None
        self._t.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


_LOCKS: dict[tuple[str, str], WalletLock] = {}
_LOCKS_MU = threading.Lock()


def wallet_lock(chain: str, address: str) -> WalletLock:
    with _LOCKS_MU:
        return _LOCKS.setdefault((chain, address.lower()), WalletLock(chain, address))


def _calldata(d) -> bytes:
    if isinstance(d, (bytes, bytearray)):
        return bytes(d)
    return bytes.fromhex(d[2:] if d.startswith("0x") else d)


class EvmWallet:
    def __init__(self, spec: EvmChainSpec, rpc, key: bytes | None = None, address: str | None = None):
        self.spec = spec
        self.rpc = rpc
        if key is None:
            key, address = guard.check(spec, rpc)
        self._key = key
        self.address = (address or "").lower()
        self.lock = wallet_lock(spec.chain, self.address)

    def balance(self, block: str = "latest") -> int:
        return self.rpc.get_balance(self.address, block)

    def balance_of(self, token: str, owner: str | None = None, block: str = "latest") -> int:
        return abi.decode(["uint256"], bytes.fromhex(self.rpc.eth_call(token, "0x" + abi.encode_call("balanceOf(address)", owner or self.address).hex(), block)[2:]))[0]

    def allowance(self, token: str, spender: str, owner: str | None = None) -> int:
        data = abi.encode_call("allowance(address,address)", owner or self.address, spender)
        return abi.decode(["uint256"], bytes.fromhex(self.rpc.eth_call(token, "0x" + data.hex())[2:]))[0]

    def decimals(self, token: str) -> int:
        return abi.decode(["uint8"], bytes.fromhex(self.rpc.eth_call(token, "0x" + abi.selector("decimals()").hex())[2:]))[0]

    def fees(self) -> tuple[int, int]:
        cap = int(self.spec.max_fee_gwei() * 1e9)
        base = self.rpc.base_fee(); tip = self.rpc.max_priority_fee()
        if base + tip > cap:
            raise FeeTooHigh(f"base fee {base / 1e9:.3f} gwei + tip over the {self.spec.max_fee_gwei()} gwei cap")
        mx = min(2 * base + tip, cap)
        return mx, min(tip, mx)

    def estimate(self, to: str, data: bytes, value: int = 0) -> int:
        g = self.rpc.estimate_gas({"from": self.address, "to": to, "data": "0x" + data.hex(), "value": hex(value)})
        return g * GAS_MARGIN_NUM // GAS_MARGIN_DEN + GAS_MARGIN_ADD

    def simulate(self, to: str, data: bytes, value: int = 0, block: str = "latest", state_overrides: dict | None = None) -> str:
        params: list = [{"from": self.address, "to": to, "data": "0x" + data.hex(), "value": hex(value)}, block]
        if state_overrides is not None:
            params.append(state_overrides)
        return self.rpc.call("eth_call", params)

    def _settle_unconfirmed(self, conn) -> None:
        tbl = self.spec.t("txs")
        rows = conn.execute(f"SELECT id, hash, nonce FROM {tbl} WHERE from_addr = %s AND status IN ('signed', 'sent') ORDER BY nonce, id",
                            (self.address,)).fetchall()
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
                        conn.execute(f"UPDATE {tbl} SET status = 'replaced', applied_at = now(), updated_at = now() WHERE id = %s AND status IN ('signed', 'sent')",
                                     (int(row["id"]),))
            except EvmRpcError as e:
                log.warning("%s next_nonce: could not check unconfirmed tx %s: %s", self.spec.chain, row["hash"], e)

    def next_nonce(self, conn) -> int:
        self._settle_unconfirmed(conn)
        chain = self.rpc.tx_count(self.address, "pending")
        r = conn.execute(f"SELECT max(nonce) AS n FROM {self.spec.t('txs')} WHERE from_addr = %s AND status NOT IN ('dropped', 'replaced')",
                         (self.address,)).fetchone()
        return max(chain, (int(r["n"]) + 1) if r and r["n"] is not None else 0)

    def send(self, *, to: str, data=b"", value: int = 0, kind: str, intent_id: int | None = None, position_id: int | None = None,
             gas: int | None = None, nonce: int | None = None, fees: tuple[int, int] | None = None, router: str | None = None,
             quote: dict | None = None, build: dict | None = None, on_persist=None) -> dict:
        data = _calldata(data); tbl = self.spec.t("txs")
        with self.lock:
            gas = gas or self.estimate(to, data, value)
            mx, tip = fees or self.fees()
            with transaction() as conn:
                n = self.next_nonce(conn) if nonce is None else nonce
                stx = sign(Eip1559Tx(chain_id=self.rpc.chain_id, nonce=n, max_priority_fee_per_gas=tip, max_fee_per_gas=mx, gas=gas,
                                     to=to.lower(), value=value, data=data), self._key)
                row = conn.execute(
                    f"INSERT INTO {tbl} (intent_id, position_id, kind, from_addr, nonce, hash, raw, to_addr, value_wei, data_sha256, gas_limit, "
                    "max_fee_wei, max_prio_wei, router, quote, build) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                    f"ON CONFLICT (hash) DO UPDATE SET status = CASE WHEN {tbl}.status = 'dropped' THEN 'signed' ELSE {tbl}.status END, "
                    "error = NULL, updated_at = now() RETURNING id",
                    (intent_id, position_id, kind, self.address, n, stx.hash, stx.raw_hex, to.lower(), value, hashlib.sha256(data).hexdigest(), gas,
                     mx, tip, router, json.dumps(quote) if quote else None, json.dumps(build) if build else None)).fetchone()
                if on_persist is not None:
                    on_persist(conn, int(row["id"]))
            tid = int(row["id"])
            try:
                self.rpc.send_raw(stx.raw_hex)
            except EvmRpcError as e:
                msg = (e.message or "").lower()
                if not any(p in msg for p in KNOWN_TX_PHRASES):
                    with transaction() as conn:
                        conn.execute(f"UPDATE {tbl} SET status = 'dropped', error = %s, updated_at = now() WHERE id = %s", (str(e)[:300], tid))
                    raise SendFailed(str(e)) from None
            with transaction() as conn:
                conn.execute(f"UPDATE {tbl} SET status = 'sent', updated_at = now() WHERE id = %s AND status = 'signed'", (tid,))
            return {"id": tid, "hash": stx.hash, "nonce": n, "gas": gas, "max_fee": mx}

    def wait(self, tx_hash: str, timeout_s: float = 120.0, confirmations: int | None = None) -> dict | None:
        conf = self.spec.confirmations() if confirmations is None else confirmations
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rc = self.rpc.receipt(tx_hash)
            if rc is not None and rc.get("blockNumber"):
                if self.rpc.block_number("latest") - int(rc["blockNumber"], 16) >= conf:
                    return rc
            time.sleep(RECEIPT_POLL_S)
        return None

    def record_receipt(self, conn, tx_id: int, rc: dict) -> dict:
        tbl = self.spec.t("txs")
        gas_used = int(rc["gasUsed"], 16); price = int(rc.get("effectiveGasPrice") or "0x0", 16); fee = gas_used * price
        ok = int(rc.get("status", "0x0"), 16) == 1
        row = conn.execute(f"UPDATE {tbl} SET status = %s, block = %s, block_hash = %s, gas_used = %s, eff_gas_price_wei = %s, fee_wei = %s, "
                           "fee_at = COALESCE(fee_at, now()), updated_at = now() WHERE id = %s RETURNING kind",
                           ("mined_ok" if ok else "reverted", int(rc["blockNumber"], 16), rc.get("blockHash"), gas_used, price, fee, tx_id)).fetchone()
        if row is not None and row["kind"] == "transfer":
            from .withdraw import book
            book(conn, self.spec, tx_id, ok)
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
        mx, tip = self.fees()
        mx = max(mx, prev_max_fee * 5 // 4 + 1); tip = min(max(tip, 1), mx)
        return self.send(to=self.address, data=b"", value=0, kind="cancel", gas=21_000, nonce=nonce, fees=(mx, tip))

    def approve_exact(self, token: str, spender: str, amount: int, *, intent_id: int | None = None, position_id: int | None = None) -> dict | None:
        if amount <= 0 or amount >= MAX_UINT // 2:
            raise ValueError(f"refusing an approval of {amount}: exact amounts only")
        with self.lock:
            cur = self.allowance(token, spender)
            if cur >= amount:
                return None
            data = abi.encode_call("approve(address,uint256)", spender, amount)
            if cur > 0:
                try:
                    self.simulate(token, data)
                except EvmRpcError:
                    z = self.send_and_wait(to=token, data=abi.encode_call("approve(address,uint256)", spender, 0), kind="approve",
                                           intent_id=intent_id, position_id=position_id)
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
