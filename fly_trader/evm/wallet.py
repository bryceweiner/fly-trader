"""Generalized EVM bot wallet (nonces, gas caps, persist-before-broadcast, finality/reorg checks, exact ERC-20 approvals).

Also hosts the canonical broadcast classification, concrete-block replacement detection, post-confirmation reorg
verification, bounded cancel fee computation, dynamic live/circuit gating, and chain-scoped Postgres advisory lock
shared by ``evm/wallet.py``, ``rh/wallet.py``, and ``rh/spot_wallet.py`` (zero cross-chain drift).
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time

from .. import config
from ..agent import rails
from ..chain.evm import EvmRpcError
from ..db.apilog import record_event
from ..db.connection import transaction
from . import abi, guard
from .spec import EvmChainSpec
from .tx import Eip1559Tx, sign

log = logging.getLogger(__name__)
GAS_MARGIN_NUM, GAS_MARGIN_DEN, GAS_MARGIN_ADD = 13, 10, 10_000
RECEIPT_POLL_S = 1.0
MAX_UINT = 2 ** 256 - 1
FINALITY_BLOCKS = 64
UNSETTLED_STATUSES = ("signed", "sent", "broadcast_unknown")
KNOWN_TX_PHRASES = ("already known", "known transaction", "already in mempool", "transaction already imported")
DETERMINISTIC_SEND_REJECTIONS = (
    "insufficient funds",
    "intrinsic gas too low",
    "exceeds block gas limit",
    "max fee per gas less than block base fee",
    "fee cap less than block base fee",
    "max priority fee per gas higher than max fee per gas",
    "invalid sender",
    "invalid chain id",
    "wrong chain id",
    "oversized data",
    "transaction too large",
    "gas too low",
    "replacement transaction underpriced",
    "transaction underpriced",
    "tx type not supported",
    "invalid transaction",
    "rlp:",
)
_TRANSPORT_AMBIGUOUS_HINTS = (
    "timeout", "timed out", "readtimeout", "connecttimeout", "connecterror", "httpstatuserror",
    "remoteprotocolerror", "networkerror", "connection", "eof", "reset", "broken pipe",
    "bad gateway", "service unavailable", "gateway timeout", "rate limit", "too many requests",
    " 500", " 502", " 503", " 504", " 429", "http 5", "send error",
)


class FeeTooHigh(RuntimeError):
    pass


class SendFailed(RuntimeError):
    pass


class NonceBlocked(SendFailed):
    """Refused because an earlier non-cancel transaction for this wallet is still unsettled."""


class NoReceipt(RuntimeError):
    """Sent or broadcast outcome unknown: left to ``recover`` (the intent stays open, nonce stays locked)."""

    def __init__(self, msg: str = "", *, tx_hash: str | None = None, tx_id: int | None = None):
        super().__init__(msg)
        self.tx_hash = tx_hash
        self.tx_id = tx_id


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


class ChainAdvisoryLock:
    """Chain-scoped Postgres advisory lock shared across live swaps, reconciler, and withdrawals.

    Always acquire INSIDE ``WalletLock`` when both locks are held (strict lock ordering: ``WalletLock`` ->
    ``ChainAdvisoryLock`` -> DB ``transaction()``) to prevent deadlocks.
    """

    def __init__(self, chain: str):
        self.chain = chain.lower()
        self.key = int.from_bytes(hashlib.sha256(f"evm-chain-lock:{self.chain}".encode()).digest()[:8], "big", signed=True)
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
_CHAIN_LOCKS: dict[str, ChainAdvisoryLock] = {}
_CHAIN_LOCKS_MU = threading.Lock()


def wallet_lock(chain: str, address: str) -> WalletLock:
    with _LOCKS_MU:
        return _LOCKS.setdefault((chain, address.lower()), WalletLock(chain, address))


def chain_lock(chain: str) -> ChainAdvisoryLock:
    with _CHAIN_LOCKS_MU:
        return _CHAIN_LOCKS.setdefault(chain.lower(), ChainAdvisoryLock(chain))


def _calldata(d) -> bytes:
    if isinstance(d, (bytes, bytearray)):
        return bytes(d)
    return bytes.fromhex(d[2:] if d.startswith("0x") else d)


def _erc20_bool_ok(raw_hex: str | None) -> bool:
    """True when an ERC-20 call's return payload is empty (USDT-style) or decodes to non-zero bool."""
    if raw_hex is None:
        return True
    s = str(raw_hex).strip()
    if not s or s in ("0x", "0X"):
        return True
    body = s[2:] if s.lower().startswith("0x") else s
    try:
        return int(body, 16) != 0
    except ValueError:
        return False


def _infer_spec_from_tx_table(tx_table: str) -> EvmChainSpec | None:
    from .spec import rh_spot_spec, spec_for
    if tx_table == "rh_spot_txs":
        return rh_spot_spec()
    if tx_table.endswith("_txs"):
        ch = tx_table[:-4]
        try:
            return spec_for(ch)
        except KeyError:
            return None
    return None


# ---------------------------------------------------------------- shared broadcast / finality / cancel helpers
def is_deterministic_send_rejection(err: Exception, rpc, from_addr: str, nonce: int, tx_hash: str) -> bool:
    """True ONLY for explicit deterministic pre-mempool JSON-RPC rejections where the tx cannot have entered mempool.

    Transport timeouts, HTTP 5xx, disconnects, and unrecognized RPC errors return False so the row transitions to
    ``'broadcast_unknown'`` (keeping the nonce locked for ``recover()``). ``nonce too low`` is accepted only after
    verifying our tx is absent on-chain AND on-chain nonce > ``nonce``.
    """
    if not isinstance(err, EvmRpcError):
        return False
    msg = (err.message or str(err)).lower()
    if any(h in msg for h in _TRANSPORT_AMBIGUOUS_HINTS):
        return False
    if any(p in msg for p in DETERMINISTIC_SEND_REJECTIONS):
        return True
    if "nonce too low" in msg:
        try:
            if rpc.receipt(tx_hash) is not None:
                return False
            if hasattr(rpc, "tx_by_hash") and rpc.tx_by_hash(tx_hash) is not None:
                return False
            return int(rpc.tx_count(from_addr, "latest")) > int(nonce)
        except Exception as exc:
            log.warning("nonce-too-low on-chain verification failed for %s: %s; treating as broadcast_unknown", tx_hash, exc)
            return False
    return False


def head_block(rpc) -> tuple[int, str | None]:
    """Return ``(block_number, block_hash)`` for a single concrete head snapshot."""
    if hasattr(rpc, "block"):
        b = rpc.block("latest")
        if isinstance(b, dict) and b.get("number") is not None:
            num = int(b["number"], 16) if isinstance(b["number"], str) else int(b["number"])
            return num, b.get("hash")
    if hasattr(rpc, "block_number"):
        return int(rpc.block_number("latest")), None
    return 0, None


def confirmed_receipt(rpc, tx_hash: str, confirmations: int, *, head_num: int | None = None) -> tuple[dict | None, bool]:
    """Return ``(receipt, is_confirmed)`` enforcing ``head - tx_block >= confirmations`` and canonical block hash."""
    rc = rpc.receipt(tx_hash)
    if rc is None or not rc.get("blockNumber"):
        return None, False
    tx_block = int(rc["blockNumber"], 16) if isinstance(rc["blockNumber"], str) else int(rc["blockNumber"])
    if confirmations > 0:
        cur_head = head_num if head_num is not None else head_block(rpc)[0]
        if cur_head - tx_block < confirmations:
            return rc, False
    if hasattr(rpc, "block") and rc.get("blockHash"):
        blk = rpc.block(tx_block)
        if isinstance(blk, dict) and blk.get("hash") and blk["hash"].lower() != rc["blockHash"].lower():
            log.warning(
                "receipt blockHash mismatch at block %d for %s (receipt=%s canonical=%s); deferring confirmation",
                tx_block, tx_hash, rc["blockHash"], blk["hash"],
            )
            return rc, False
    return rc, True


def is_confirmed_replaced(
    conn, rpc, tx_table: str, address: str, tx_hash: str, nonce: int, confirmations: int,
) -> tuple[bool, dict | None]:
    """Safely determine whether ``tx_hash`` at ``nonce`` was replaced without falling prey to LB node skew.

    Returns ``(replaced, confirmed_original_receipt)``:
    - Never marks ``'replaced'`` from two unsynchronized ``"latest"`` calls across load-balanced nodes.
    - Requires either (a) another confirmed tx from ``address`` at ``nonce`` already recorded in DB (with
      ``>= confirmations`` blocks and ``receipt(tx_hash) is None``), OR (b) querying a single concrete head block
      ``cur_head``, checking ``eth_getTransactionCount(address, hex(cur_head - confirmations)) > nonce`` (proving
      ``cur_head >= nonce_consumed_block + confirmations``), and verifying ``receipt(tx_hash) is None`` and
      ``tx_by_hash(tx_hash)`` is not mined.
    """
    rc, ok_conf = confirmed_receipt(rpc, tx_hash, confirmations)
    if ok_conf and rc is not None:
        return False, rc
    if rc is not None:
        return False, None

    other = conn.execute(
        f"SELECT id, hash, block FROM {tx_table} WHERE from_addr = %s AND nonce = %s AND hash <> %s "
        "AND status IN ('mined_ok', 'reverted') AND block IS NOT NULL ORDER BY id DESC LIMIT 1",
        (address.lower(), int(nonce), tx_hash),
    ).fetchone()
    if other is not None:
        cur_head, _ = head_block(rpc)
        if confirmations <= 0 or (cur_head - int(other["block"]) >= confirmations):
            rc_chk, ok_chk = confirmed_receipt(rpc, tx_hash, confirmations, head_num=cur_head)
            if ok_chk and rc_chk is not None:
                return False, rc_chk
            if rc_chk is None:
                return True, None
        return False, None

    cur_head, cur_hash = head_block(rpc)
    safe_block = cur_head - max(int(confirmations), 0)
    if safe_block < 0:
        return False, None
    if hasattr(rpc, "block") and cur_head == 0 and cur_hash is None:
        return False, None

    safe_tag = hex(safe_block)
    cnt = int(rpc.tx_count(address, safe_tag))
    if cnt <= int(nonce):
        return False, None

    if hasattr(rpc, "block"):
        sb = rpc.block(safe_block)
        if not isinstance(sb, dict) or not sb.get("hash"):
            return False, None

    rc2, ok_conf2 = confirmed_receipt(rpc, tx_hash, confirmations, head_num=cur_head)
    if ok_conf2 and rc2 is not None:
        return False, rc2
    if rc2 is not None:
        return False, None
    if hasattr(rpc, "tx_by_hash"):
        tx_obj = rpc.tx_by_hash(tx_hash)
        if isinstance(tx_obj, dict) and tx_obj.get("blockNumber"):
            return False, None
    return True, None


def verify_recent_mined(
    conn,
    rpc,
    tx_table: str,
    from_addr: str,
    *,
    finality_blocks: int = FINALITY_BLOCKS,
    source: str = "evm_live",
    circuit_id: int | None = None,
    flow_table: str | None = None,
    intent_table: str | None = None,
    spec: EvmChainSpec | None = None,
) -> list[dict]:
    """Verify ``block_hash`` of recently ``mined_ok`` txs against canonical block headers until finality."""
    if not hasattr(rpc, "block"):
        return []
    if intent_table is None and tx_table.endswith("_txs"):
        intent_table = tx_table[:-4] + "_intents"
    eff_spec = spec if spec is not None else _infer_spec_from_tx_table(tx_table)
    try:
        cur_head, _ = head_block(rpc)
    except EvmRpcError as e:
        log.warning("%s verify_recent_mined: head_block failed: %s", source, e)
        return []
    cutoff = max(0, cur_head - max(int(finality_blocks), 1))
    rows = conn.execute(
        f"SELECT id, hash, nonce, kind, block, block_hash, intent_id, position_id FROM {tx_table} "
        "WHERE from_addr = %s AND status = 'mined_ok' AND block IS NOT NULL AND block_hash IS NOT NULL AND block > %s "
        "ORDER BY block, id",
        (from_addr.lower(), cutoff),
    ).fetchall()
    if not rows:
        return []
    block_cache: dict[int, dict | None] = {}
    reorgs: list[dict] = []
    for row in rows:
        blk_num = int(row["block"])
        if blk_num not in block_cache:
            try:
                block_cache[blk_num] = rpc.block(blk_num)
            except EvmRpcError as e:
                log.warning("%s verify_recent_mined: block(%d) failed: %s", source, blk_num, e)
                block_cache[blk_num] = None
        blk = block_cache[blk_num]
        if not isinstance(blk, dict) or not blk.get("hash"):
            continue
        canon_hash = str(blk["hash"]).lower()
        stored_hash = str(row["block_hash"]).lower()
        if canon_hash == stored_hash:
            continue
        tx_id = int(row["id"])
        tx_hash = row["hash"]
        iid = int(row["intent_id"]) if row["intent_id"] is not None else None
        pid_row = int(row["position_id"]) if row["position_id"] is not None else None
        reconcile_required = False
        reopened_pid: int | None = None
        try:
            rc = rpc.receipt(tx_hash)
        except EvmRpcError as e:
            log.warning("%s verify_recent_mined: receipt(%s) failed after reorg: %s", source, tx_hash, e)
            rc = None
        if rc is not None and rc.get("blockNumber"):
            new_blk = int(rc["blockNumber"], 16)
            new_hash = rc.get("blockHash")
            gas_used = int(rc["gasUsed"], 16)
            price = int(rc.get("effectiveGasPrice") or "0x0", 16)
            fee = gas_used * price
            ok_new = int(rc.get("status", "0x0"), 16) == 1
            new_status = "mined_ok" if ok_new else "reverted"
            conn.execute(
                f"UPDATE {tx_table} SET status = %s, block = %s, block_hash = %s, gas_used = %s, "
                "eff_gas_price_wei = %s, fee_wei = %s, applied_at = CASE WHEN %s THEN applied_at ELSE NULL END, "
                "updated_at = now() WHERE id = %s",
                (new_status, new_blk, new_hash, gas_used, price, fee, ok_new, tx_id),
            )
            action = "remined_ok" if ok_new else "reorg_reverted"
            if not ok_new:
                reconcile_required = True
                if row["kind"] == "transfer" and flow_table:
                    conn.execute(f"UPDATE {flow_table} SET status = 'failed' WHERE tx_hash = %s", (tx_hash,))
                if circuit_id is not None:
                    conn.execute("UPDATE circuit_state SET entries_paused = true, updated_at = now() WHERE id = %s", (circuit_id,))
                if iid is not None and intent_table:
                    it = conn.execute(
                        f"SELECT id, kind, state, token, position_id FROM {intent_table} WHERE id = %s",
                        (iid,),
                    ).fetchone()
                    if it is not None:
                        other_ok = int(conn.execute(
                            f"SELECT count(*) AS n FROM {tx_table} WHERE intent_id = %s AND kind = 'swap' AND status = 'mined_ok'",
                            (iid,),
                        ).fetchone()["n"])
                        eff_pid = pid_row if pid_row is not None else (int(it["position_id"]) if it["position_id"] is not None else None)
                        if it["kind"] == "sell" and eff_pid is not None and other_ok == 0:
                            from . import accounting as A
                            reopened_pid = A.reopen_reorged_sell_position(
                                conn, eff_spec, intent_table=intent_table, intent_id=iid, position_id=eff_pid,
                            )
                            if eff_spec is not None:
                                A.charge_gas(conn, eff_spec, iid, eff_pid)
                            conn.execute(
                                f"UPDATE {tx_table} SET applied_at = now(), updated_at = now() "
                                "WHERE id = %s AND applied_at IS NULL",
                                (tx_id,),
                            )
                            conn.execute(
                                f"UPDATE {intent_table} SET state = 'failed', "
                                "error = 'reorg_reverted: sell reverted on canonical chain; position reopened', "
                                "plan = COALESCE(plan, '{}'::jsonb) || '{\"reorg_reverted\": true}'::jsonb, "
                                "updated_at = now() WHERE id = %s",
                                (iid,),
                            )
                        else:
                            conn.execute(
                                f"UPDATE {intent_table} SET state = CASE WHEN state = 'done' THEN 'aborted' ELSE state END, "
                                "error = 'reorg_reverted: requires reconciliation', "
                                "plan = COALESCE(plan, '{}'::jsonb) || '{\"reorg_reverted\": true}'::jsonb, "
                                "updated_at = now() WHERE id = %s",
                                (iid,),
                            )
        else:
            reconcile_required = True
            conn.execute(
                f"UPDATE {tx_table} SET status = 'broadcast_unknown', block = NULL, block_hash = NULL, "
                "gas_used = NULL, eff_gas_price_wei = NULL, fee_wei = NULL, fee_at = NULL, applied_at = NULL, "
                "error = 'reorged out of canonical chain', updated_at = now() WHERE id = %s",
                (tx_id,),
            )
            action = "reorged_out"
            if row["kind"] == "transfer" and flow_table:
                conn.execute(f"UPDATE {flow_table} SET status = 'pending', block = NULL WHERE tx_hash = %s", (tx_hash,))
            if circuit_id is not None:
                conn.execute("UPDATE circuit_state SET entries_paused = true, updated_at = now() WHERE id = %s", (circuit_id,))
            if iid is not None and intent_table:
                conn.execute(
                    f"UPDATE {intent_table} SET state = CASE WHEN state = 'done' THEN 'leg1' ELSE state END, "
                    "error = 'reorged_out: tx dropped from canonical chain', "
                    "plan = COALESCE(plan, '{}'::jsonb) || '{\"reorged_out\": true}'::jsonb, "
                    "updated_at = now() WHERE id = %s",
                    (iid,),
                )
        info = {
            "tx_id": tx_id, "hash": tx_hash, "kind": row["kind"],
            "intent_id": iid, "position_id": pid_row,
            "old_block": blk_num, "old_block_hash": stored_hash,
            "canonical_block_hash": canon_hash, "action": action,
            "reconcile_required": reconcile_required,
        }
        if reopened_pid is not None:
            info["position_reopened"] = reopened_pid
        reorgs.append(info)
        log.error("%s REORG detected for tx %s (block %d, intent=%s, pos=%s): %s", source, tx_hash, blk_num, iid, pid_row, action)
        record_event("error", source, f"reorg detected for mined tx {tx_hash} at block {blk_num}: {action}", info)
    return reorgs


def compute_cancel_fees(
    old_max_fee: int,
    old_prio_fee: int,
    base_fee: int,
    suggested_prio: int,
    max_fee_gwei: float,
) -> tuple[int, int]:
    """Compute replacement cancel ``(new_max_fee, new_prio_fee)`` bumping both by >=25% + 1 wei, bounded by cancel cap."""
    old_max = max(0, int(old_max_fee or 0))
    old_prio = max(0, int(old_prio_fee or 0))
    base = max(0, int(base_fee or 0))
    sugg_prio = max(0, int(suggested_prio or 0))
    cancel_cap = int(float(max_fee_gwei) * 1e9 * float(config.EVM_CANCEL_CAP_MULT))
    new_prio = max((old_prio * 5) // 4 + 1, sugg_prio)
    new_max = max((old_max * 5) // 4 + 1, base * 2 + new_prio)
    if new_prio > cancel_cap or new_max > cancel_cap:
        raise FeeTooHigh(
            f"cancel fee {new_max / 1e9:.3f} gwei (prio {new_prio / 1e9:.3f} gwei) "
            f"exceeds cancel cap {cancel_cap / 1e9:.3f} gwei ({config.EVM_CANCEL_CAP_MULT:g}x {max_fee_gwei:g} gwei)"
        )
    return new_max, min(new_prio, new_max)


def assert_send_allowed(
    conn,
    *,
    live_enabled: bool,
    live_flag_name: str,
    circuit_id: int,
    kind: str,
    liquidation: bool = False,
    signing_refused_cls=None,
) -> None:
    """Dynamically enforce ``*_LIVE_ENABLED`` and DB ``circuit_state`` on every non-liquidation broadcast."""
    if kind in ("transfer", "cancel") or liquidation:
        return
    err_cls = signing_refused_cls or guard.SigningRefused
    if not live_enabled:
        raise err_cls(f"{live_flag_name} is off")
    c = rails.load_circuit(conn, circuit_id)
    if c.kill_switch:
        raise err_cls(f"circuit {circuit_id} kill_switch is active")
    if c.entries_paused:
        raise err_cls(f"circuit {circuit_id} entries_paused is active")


def _mark_tx_replaced(conn, tx_table: str, flow_table: str, tx_id: int, tx_hash: str, kind: str | None) -> None:
    conn.execute(
        f"UPDATE {tx_table} SET status = 'replaced', applied_at = now(), updated_at = now() "
        "WHERE id = %s AND status IN ('signed', 'sent', 'broadcast_unknown')",
        (tx_id,),
    )
    if kind == "transfer":
        conn.execute(
            f"UPDATE {flow_table} SET status = 'failed' WHERE tx_hash = %s AND status = 'pending'",
            (tx_hash,),
        )


class EvmWallet:
    def __init__(self, spec: EvmChainSpec, rpc, key: bytes | None = None, address: str | None = None, *, guard_mod=None):
        self.spec = spec
        self.rpc = rpc
        self._signing_refused_cls = getattr(guard_mod, "SigningRefused", guard.SigningRefused)
        if key is None:
            key, address = guard_mod.check(rpc) if guard_mod is not None else guard.check(spec, rpc)
        self._key = key
        self.address = (address or "").lower()
        self.lock = wallet_lock(spec.chain, self.address)

    def _receipt_poll_s(self) -> float:
        return RECEIPT_POLL_S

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

    def verify_reorgs(self, conn, *, finality_blocks: int = FINALITY_BLOCKS) -> list[dict]:
        return verify_recent_mined(
            conn, self.rpc, self.spec.t("txs"), self.address,
            finality_blocks=finality_blocks, source=f"{self.spec.scope}_live",
            circuit_id=self.spec.market.circuit_id, flow_table=self.spec.t("wallet_flows"),
            intent_table=self.spec.t("intents"), spec=self.spec,
        )

    def _settle_unconfirmed(self, conn) -> None:
        tbl = self.spec.t("txs")
        flow_tbl = self.spec.t("wallet_flows")
        conf = self.spec.confirmations()
        self.verify_reorgs(conn)
        rows = conn.execute(
            f"SELECT id, hash, nonce, kind FROM {tbl} WHERE from_addr = %s AND status IN ('signed', 'sent', 'broadcast_unknown') ORDER BY nonce, id",
            (self.address,),
        ).fetchall()
        for row in rows:
            try:
                rc, ok_conf = confirmed_receipt(self.rpc, row["hash"], conf)
                if ok_conf and rc is not None:
                    self.record_receipt(conn, int(row["id"]), rc)
                    continue
                if rc is not None:
                    continue  # mined, waiting for confirmations
                replaced, rc_orig = is_confirmed_replaced(conn, self.rpc, tbl, self.address, row["hash"], int(row["nonce"]), conf)
                if rc_orig is not None:
                    self.record_receipt(conn, int(row["id"]), rc_orig)
                elif replaced:
                    _mark_tx_replaced(conn, tbl, flow_tbl, int(row["id"]), row["hash"], row["kind"])
            except EvmRpcError as e:
                log.warning("%s next_nonce: could not check unconfirmed tx %s: %s", self.spec.scope, row["hash"], e)

    def next_nonce(self, conn, *, settle: bool = True) -> int:
        if settle:
            self._settle_unconfirmed(conn)
        chain = self.rpc.tx_count(self.address, "pending")
        r = conn.execute(f"SELECT max(nonce) AS n FROM {self.spec.t('txs')} WHERE from_addr = %s AND status NOT IN ('dropped', 'replaced')",
                         (self.address,)).fetchone()
        return max(chain, (int(r["n"]) + 1) if r and r["n"] is not None else 0)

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
        data = _calldata(data); tbl = self.spec.t("txs"); flow_tbl = self.spec.t("wallet_flows")
        with self.lock:
            if kind not in ("transfer", "cancel") and not liquidation and not self.spec.live_enabled():
                raise self._signing_refused_cls(f"{self.spec._live_enabled} is off")
            # Settle unconfirmed txs & check reorgs in an independent committed tx BEFORE gating so a detected
            # reorg commits entries_paused=true and immediately blocks this send without rolling back the pause.
            with transaction() as conn:
                self._settle_unconfirmed(conn)
            gas = gas or self.estimate(to, data, value)
            mx, tip = fees or self.fees()
            with transaction() as conn:
                assert_send_allowed(
                    conn,
                    live_enabled=self.spec.live_enabled(),
                    live_flag_name=self.spec._live_enabled,
                    circuit_id=self.spec.market.circuit_id,
                    kind=kind,
                    liquidation=liquidation,
                    signing_refused_cls=self._signing_refused_cls,
                )
                if kind != "cancel":
                    stuck = conn.execute(
                        f"SELECT id, hash, nonce, kind, status FROM {tbl} "
                        "WHERE from_addr = %s AND status IN ('signed', 'sent', 'broadcast_unknown') "
                        "ORDER BY nonce, id LIMIT 1",
                        (self.address,),
                    ).fetchone()
                    if stuck is not None:
                        raise NonceBlocked(
                            f"refusing new {kind} tx while nonce {stuck['nonce']} ({stuck['kind']} {stuck['hash']}, "
                            f"status={stuck['status']}) is unsettled"
                        )
                n = self.next_nonce(conn, settle=False) if nonce is None else nonce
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
            except Exception as e:
                msg = ((e.message if isinstance(e, EvmRpcError) else str(e)) or "").lower()
                if isinstance(e, EvmRpcError) and any(p in msg for p in KNOWN_TX_PHRASES):
                    pass
                elif is_deterministic_send_rejection(e, self.rpc, self.address, n, stx.hash):
                    with transaction() as conn:
                        conn.execute(f"UPDATE {tbl} SET status = 'dropped', error = %s, updated_at = now() WHERE id = %s", (str(e)[:300], tid))
                        if kind == "transfer":
                            conn.execute(f"UPDATE {flow_tbl} SET status = 'failed' WHERE tx_hash = %s AND status = 'pending'", (stx.hash,))
                    raise SendFailed(str(e)) from None
                else:
                    log.warning("%s send_raw ambiguous error for %s (nonce %d): %s; marking broadcast_unknown", self.spec.scope, stx.hash, n, e)
                    with transaction() as conn:
                        conn.execute(
                            f"UPDATE {tbl} SET status = 'broadcast_unknown', error = %s, updated_at = now() WHERE id = %s AND status = 'signed'",
                            (str(e)[:300], tid),
                        )
                    raise NoReceipt(f"broadcast unknown ({stx.hash}): {str(e)[:200]}", tx_hash=stx.hash, tx_id=tid) from None
            with transaction() as conn:
                conn.execute(f"UPDATE {tbl} SET status = 'sent', updated_at = now() WHERE id = %s AND status = 'signed'", (tid,))
            return {"id": tid, "hash": stx.hash, "nonce": n, "gas": gas, "max_fee": mx, "max_prio": tip}

    def wait(self, tx_hash: str, timeout_s: float = 120.0, confirmations: int | None = None) -> dict | None:
        conf = self.spec.confirmations() if confirmations is None else confirmations
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rc, ok_conf = confirmed_receipt(self.rpc, tx_hash, conf)
            if ok_conf and rc is not None:
                return rc
            time.sleep(self._receipt_poll_s())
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

    def cancel(
        self,
        nonce: int,
        prev_max_fee: int,
        prev_prio_fee: int = 0,
        *,
        intent_id: int | None = None,
        position_id: int | None = None,
    ) -> dict:
        with self.lock:
            with transaction() as conn:
                prev = conn.execute(
                    f"SELECT COALESCE(max(max_fee_wei), 0) AS mf, COALESCE(max(max_prio_wei), 0) AS mp "
                    f"FROM {self.spec.t('txs')} WHERE from_addr = %s AND nonce = %s AND status <> 'dropped'",
                    (self.address, int(nonce)),
                ).fetchone()
            old_max = max(int(prev_max_fee or 0), int(prev["mf"] or 0) if prev else 0)
            old_prio = max(int(prev_prio_fee or 0), int(prev["mp"] or 0) if prev else 0)
            mx, tip = compute_cancel_fees(old_max, old_prio, self.rpc.base_fee(), self.rpc.max_priority_fee(), self.spec.max_fee_gwei())
            return self.send(
                to=self.address, data=b"", value=0, kind="cancel",
                intent_id=intent_id, position_id=position_id,
                gas=21_000, nonce=nonce, fees=(mx, tip),
            )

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
            raise ValueError(f"refusing an approval of {amount}: exact amounts only")
        with self.lock:
            cur = self.allowance(token, spender)
            if cur >= amount:
                return None
            data = abi.encode_call("approve(address,uint256)", spender, amount)
            if cur > 0:
                needs_reset = False
                try:
                    sim_res = self.simulate(token, data)
                    if not _erc20_bool_ok(sim_res):
                        needs_reset = True
                except EvmRpcError:
                    needs_reset = True
                if needs_reset:
                    z = self.send_and_wait(
                        to=token, data=abi.encode_call("approve(address,uint256)", spender, 0), kind="approve",
                        intent_id=intent_id, position_id=position_id, liquidation=liquidation,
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
            post_allow = self.allowance(token, spender)
            if post_allow < amount:
                raise SendFailed(f"approve {token} -> {spender} mined but allowance is {post_allow} < {amount}")
            return r
