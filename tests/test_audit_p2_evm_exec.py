"""Comprehensive remediation tests for Audit Wave P2 (EVM/RH/RH-Spot ABI, RLP, Kyber, Wallet, Exec, Live, Withdraw, Session).

Closes and verifies:
- [CRYPTO-03] Canonical byte-for-byte ABI decode_call_exact, unified KyberSwap check_build/verify_calldata
              (flags==0, srcReceivers/srcAmounts integrity, callTarget/approveTarget, min_out_floor), and
              independent on-chain / DB-mark output floor enforcement in evm/rh/rh_spot executors.
- [CRYPTO-09] Strict Yellow-Paper canonical RLP decoding in evm/tx.py (bounds, single-byte, length, trailing, uints).
- [CONS-03] & [CONS-06] & [STRUCT-14] Transport-ambiguous 'broadcast_unknown' vs deterministic 'dropped',
              LB-skew-safe concrete-block 'replaced' check, confirmation depth enforcement, post-confirmation
              block_hash reorg verification, bounded cancel fee bumping + single-active-cancel dedup, and dynamic
              *_LIVE_ENABLED + DB circuit_state gating inside send().
- [STRUCT-07] & [GAP-07] _receipt_tokens() outside DB transaction, _sell() clamped to balanceOf, sweep() skipping
              missing/non-finite base_mark, atomic pending wallet_flows + chain advisory lock on withdrawals.
- [GAP-02] & [STRUCT-08] RhSpotLiveMirror.after() / gap() wired into rh_mr_session.py + atomic file write helper.
"""
from __future__ import annotations

import inspect
import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

import pytest

from fly_trader import config, ely
from fly_trader.agent import live_first, rails, rh_mr_session
from fly_trader.chain.evm import EvmRpcError
from fly_trader.db.connection import transaction
from fly_trader.evm import (
    abi,
    accounting as EA,
    exec as EE,
    guard as EG,
    kyber as EK,
    live as EL,
    router as ER,
    tx as ET,
    univ4 as EU,
    wallet as EW,
    withdraw as EWD,
)
from fly_trader.execution import ledger
from fly_trader.markets import ELY_CIRCUIT, RH_CIRCUIT, RH_SPOT_CIRCUIT
from fly_trader.rh import (
    accounting as RA,
    exec as RE,
    guard as RG,
    kyber as RK,
    live as RL,
    mr_1h,
    router as RR,
    spot_accounting as SA,
    spot_exec as SE,
    spot_guard as SG,
    spot_live as SL,
    spot_wallet as SW,
    spot_withdraw as SWD,
    wallet as RW,
    withdraw as RWD,
)

KEY1 = bytes.fromhex("4c0883a69102937d6231471b5dbb6204fe5129617082792ae468d01a3f362318")
ADDR1 = ET.address_of(KEY1)
KEY2 = bytes.fromhex("59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d")
ADDR2 = ET.address_of(KEY2)
DEST = "0x" + "d1" * 20
TOK = "0x" + "ab" * 20
BASE = "0x" + "cd" * 20
EXEC_TARGET = "0x" + "e1" * 20
SWAP_ADDR = "0x" + "5a" * 20
ZERO = "0x" + "00" * 20
WEI = 10 ** 18


def _kyber_cd(
    *,
    simple: bool = False,
    src: str = EK.NATIVE,
    dst: str = TOK,
    src_receivers: list[str] | None = None,
    src_amounts: list[int] | None = None,
    fee_receivers: list[str] | None = None,
    fee_amounts: list[int] | None = None,
    receiver: str = ADDR1,
    amount: int = 10 ** 16,
    min_ret: int = 990,
    flags: int = 0,
    permit: bytes = b"",
    call_target: str = EXEC_TARGET,
    approve_target: str = EXEC_TARGET,
) -> str:
    sr = [EXEC_TARGET] if src_receivers is None else src_receivers
    sa = [amount] if src_amounts is None else src_amounts
    fr = [] if fee_receivers is None else fee_receivers
    fa = [] if fee_amounts is None else fee_amounts
    desc = (src, dst, sr, sa, fr, fa, receiver, amount, min_ret, flags, permit)
    if simple:
        return "0x" + abi.encode_call(EK.SWAP_SIMPLE_SIG, call_target, desc, b"\x01", b"").hex()
    return "0x" + abi.encode_call(EK.SWAP_SIG, (call_target, approve_target, b"\x02", desc, b"")).hex()


def _route(src: str = EK.NATIVE, dst: str = TOK, amount: int = 10 ** 16, out: int = 1000, router_addr: str | None = None) -> dict:
    return {
        "routeSummary": {"tokenIn": src, "tokenOut": dst, "amountIn": str(amount), "amountOut": str(out)},
        "routerAddress": router_addr or config.KYBER_ROUTER,
    }


def _built(route: dict, data: str, out: int | None = None, value: int | None = None, router_addr: str | None = None, **extra) -> dict:
    rs = route["routeSummary"]
    amt = int(rs["amountIn"])
    b_out = int(rs["amountOut"]) if out is None else out
    val = amt if (value is None and rs["tokenIn"].lower() == EK.NATIVE) else (value or 0)
    return {
        "amountIn": str(amt),
        "amountOut": str(b_out),
        "data": data,
        "routerAddress": router_addr or route.get("routerAddress") or config.KYBER_ROUTER,
        "transactionValue": str(val),
        **extra,
    }


# ================================================================ 1. [CRYPTO-03] ABI decode_call_exact
def test_decode_call_exact_rejects_aliased_offsets_dirty_padding_and_trailing():
    sig = "foo(bytes,bytes)"
    canon = abi.encode_call(sig, b"hello", b"world")
    assert abi.decode_call_exact(sig, canon) == [b"hello", b"world"]

    # Trailing bytes rejected
    with pytest.raises(ValueError, match="non-canonical|trailing|aliased"):
        abi.decode_call_exact(sig, canon + b"\x00")

    # Swapped tail order with IDENTICAL byte length -> rejected by exact round-trip check
    sel = abi.selector(sig)
    # Canonical layout: head0=64, head1=128, tail0=(len 5 + "hello" padded), tail1=(len 5 + "world" padded)
    t_hello = (5).to_bytes(32, "big") + b"hello" + bytes(27)
    t_world = (5).to_bytes(32, "big") + b"world" + bytes(27)
    swapped = sel + (128).to_bytes(32, "big") + (64).to_bytes(32, "big") + t_world + t_hello
    assert len(swapped) == len(canon)
    assert abi.decode_call(sig, swapped) == [b"hello", b"world"]
    with pytest.raises(ValueError):
        abi.decode_call_exact(sig, swapped)

    # Aliased dynamic offsets pointing both fields to offset 64 + junk 64 bytes keeping same total length -> rejected
    aliased = sel + (64).to_bytes(32, "big") + (64).to_bytes(32, "big") + t_hello + bytes(64)
    assert len(aliased) == len(canon)
    assert abi.decode_call(sig, aliased) == [b"hello", b"hello"]
    with pytest.raises(ValueError):
        abi.decode_call_exact(sig, aliased)

    # Dirty right-padding bytes on dynamic bytes tail (same length!) -> rejected
    dirty_pad = sel + (64).to_bytes(32, "big") + (128).to_bytes(32, "big") + ((5).to_bytes(32, "big") + b"hello" + b"\xff" + bytes(26)) + t_world
    assert len(dirty_pad) == len(canon)
    with pytest.raises(ValueError):
        abi.decode_call_exact(sig, dirty_pad)

    # Dirty right-padding on bytes4 static value (same length!) -> rejected
    sig_b4 = "bar(bytes4)"
    canon_b4 = abi.encode_call(sig_b4, b"\x11\x22\x33\x44")
    dirty_b4 = canon_b4[:-1] + b"\x01"
    assert len(dirty_b4) == len(canon_b4)
    with pytest.raises(ValueError):
        abi.decode_call_exact(sig_b4, dirty_b4)


# ================================================================ 2. [CRYPTO-03] Kyber check_build hardening
@pytest.mark.parametrize("bad_flag", [0x01, 0x02, 0x04, 0x05, 0x10])
@pytest.mark.parametrize("simple", [False, True])
def test_kyber_rejects_nonzero_flags_in_evm_and_rh(bad_flag, simple):
    r = _route()
    b = _built(r, _kyber_cd(simple=simple, flags=bad_flag))
    with pytest.raises(EK.KyberError, match="non-zero flags"):
        EK.check_build(b, r, ADDR1, 100)
    with pytest.raises(RK.KyberError, match="non-zero flags"):
        RK.check_build(b, r, ADDR1, 100)


def test_kyber_rejects_src_receivers_amounts_targets_and_100_wei_sell_below_floor():
    # Mismatched srcReceivers / srcAmounts lengths
    r = _route()
    with pytest.raises(EK.KyberError, match="mismatched srcReceivers"):
        EK.check_build(_built(r, _kyber_cd(src_receivers=[EXEC_TARGET, "0x" + "e2" * 20], src_amounts=[10 ** 16])), r, ADDR1, 100)
    with pytest.raises(EK.KyberError, match="mismatched srcReceivers"):
        EK.check_build(_built(r, _kyber_cd(src_receivers=[], src_amounts=[10 ** 16])), r, ADDR1, 100)
    with pytest.raises(EK.KyberError, match="do not sum"):
        EK.check_build(_built(r, _kyber_cd(src_receivers=[EXEC_TARGET], src_amounts=[10 ** 16 - 1])), r, ADDR1, 100)
    with pytest.raises(EK.KyberError, match="srcReceiver"):
        EK.check_build(_built(r, _kyber_cd(src_receivers=[ZERO], src_amounts=[10 ** 16])), r, ADDR1, 100)

    # Zero or invalid callTarget / approveTarget
    with pytest.raises(EK.KyberError, match="callTarget"):
        EK.check_build(_built(r, _kyber_cd(call_target=ZERO)), r, ADDR1, 100)
    with pytest.raises(EK.KyberError, match="approveTarget"):
        EK.check_build(_built(r, _kyber_cd(approve_target=ZERO)), r, ADDR1, 100)
    with pytest.raises(EK.KyberError, match="callTarget"):
        EK.check_build(_built(r, _kyber_cd(simple=True, call_target=ZERO)), r, ADDR1, 100)
    with pytest.raises(EK.KyberError, match="callTarget"):
        EK.check_build(_built(r, _kyber_cd(), callTarget="0x" + "99" * 20), r, ADDR1, 100)
    with pytest.raises(EK.KyberError, match="allowlisted"):
        RK.check_build(_built(r, _kyber_cd(), router_addr="0x" + "99" * 20), r, ADDR1, 100)

    # Inverted Suite 2 attack: compromised KyberSwap returns 100-wei sell with minReturnAmount=95
    sell_amt = 10 ** 22
    r_attack = _route(src=TOK, dst=EK.NATIVE, amount=sell_amt, out=100)
    b_attack = _built(r_attack, _kyber_cd(src=TOK, dst=EK.NATIVE, amount=sell_amt, min_ret=95), out=100, value=0)
    # Without floor it would look "consistent" with Kyber's own 100-wei quote, but WITH min_out_floor it MUST fail!
    independent_floor = 95 * 10 ** 15  # 0.095 ETH
    with pytest.raises(EK.KyberError, match="independent output floor"):
        EK.check_build(b_attack, r_attack, ADDR1, 500, min_out_floor=independent_floor)
    with pytest.raises(RK.KyberError, match="independent output floor"):
        RK.check_build(b_attack, r_attack, ADDR1, 500, min_out_floor=independent_floor)

    # Same exception class shared across evm.kyber and rh.kyber (STRUCT-14)
    assert EK.KyberError is RK.KyberError


# ================================================================ 3. [CRYPTO-09] Canonical RLP decoding
def test_rlp_decode_strict_canonical_yellow_paper():
    # Truncated short string
    with pytest.raises(ValueError, match="truncated"):
        ET.rlp_decode(b"\x85abc")
    # Non-canonical single-byte prefix (< 0x80 must be encoded directly)
    for b in (b"\x81\x00", b"\x81\x05", b"\x81\x7f"):
        with pytest.raises(ValueError, match="non-canonical"):
            ET.rlp_decode(b)
    # Single byte >= 0x80 WITH 0x81 prefix IS canonical
    assert ET.rlp_decode(b"\x81\x80") == b"\x80"
    assert ET.rlp_decode(b"\x81\xff") == b"\xff"

    # Multi-byte length with leading 0x00 (string and list)
    with pytest.raises(ValueError, match="leading zero"):
        ET.rlp_decode(b"\xb8\x00")
    with pytest.raises(ValueError, match="leading zero"):
        ET.rlp_decode(b"\xb9\x00\x38" + b"a" * 56)
    with pytest.raises(ValueError, match="leading zero"):
        ET.rlp_decode(b"\xf9\x00\x38" + b"\x01" * 56)

    # Multi-byte length < 56 (string and list)
    with pytest.raises(ValueError, match="< 56"):
        ET.rlp_decode(b"\xb8\x37" + b"a" * 55)
    with pytest.raises(ValueError, match="< 56"):
        ET.rlp_decode(b"\xf8\x37" + b"\x01" * 55)

    # Truncated list & trailing bytes
    with pytest.raises(ValueError, match="truncated"):
        ET.rlp_decode(b"\xc5\x01\x02")
    with pytest.raises(ValueError, match="trailing"):
        ET.rlp_decode(b"\x01\x02")
    with pytest.raises(ValueError, match="empty"):
        ET.rlp_decode(b"")

    # decode_raw rejects non-canonical leading-zero integer field (e.g. nonce=b"\x00")
    stx = ET.sign(ET.Eip1559Tx(4663, 0, 1, 10, 21_000, DEST, 0, b""), KEY1)
    assert ET.decode_raw(stx.raw).tx.nonce == 0
    bad_fields = stx.tx.fields() + [stx.y_parity, stx.r, stx.s]
    bad_fields[1] = b"\x00"  # non-canonical 0 (must be b"")
    bad_raw = b"\x02" + ET.rlp_encode(bad_fields)
    with pytest.raises(ValueError, match="leading zero"):
        ET.decode_raw(bad_raw)


# ================================================================ 4. [CONS-03 / CONS-06] Wallet broadcast, LB skew, finality, reorg, cancel, dynamic gate
class SkewedRpc:
    """Configurable fake RPC supporting concrete block headers, historical tx_count, tx_by_hash, and LB skew."""

    def __init__(self, chain_id: int = 4663):
        self.chain_id = chain_id
        self.head = 100
        self.blocks: dict[int, dict] = {
            b: {"number": hex(b), "hash": f"0x{b:064x}", "parentHash": f"0x{max(0, b-1):064x}", "baseFeePerGas": hex(10_000_000)}
            for b in range(0, 130)
        }
        self.base = 10_000_000
        self.tip = 1_000_000
        self.nonce_by_block: dict[int, int] = {}
        self.pending_nonce = 0
        self.receipts: dict[str, dict] = {}
        self.txs_by_hash: dict[str, dict] = {}
        self.sent: list[ET.SignedTx] = []
        self.send_exc: Exception | None = None
        self.balances: dict[str, int] = {}
        self.tokens: dict[str, int] = {}
        self.allow: dict[tuple[str, str], int] = {}
        self.quoter_out: int | None = None
        self.receipt_exc: Exception | None = None
        self.tx_count_calls: list[str] = []

    def chain(self): return self.chain_id
    def base_fee(self): return self.base
    def max_priority_fee(self): return self.tip
    def estimate_gas(self, tx): return 50_000
    def get_balance(self, a, tag="latest"): return self.balances.get(a.lower(), 10 * WEI)

    def block(self, tag):
        if tag == "latest":
            b = self.blocks[self.head]
            return {**b, "baseFeePerGas": hex(self.base)}
        num = int(tag, 16) if isinstance(tag, str) else int(tag)
        return self.blocks.get(num)

    def block_number(self, tag="latest"):
        return self.head

    def tx_count(self, a, tag="pending"):
        self.tx_count_calls.append(str(tag))
        if tag == "pending":
            return self.pending_nonce
        if tag == "latest":
            return self.nonce_by_block.get(self.head, self.pending_nonce)
        num = int(tag, 16) if isinstance(tag, str) and tag.startswith("0x") else int(tag)
        # Highest recorded nonce at or before `num`
        best = 0
        for b, cnt in sorted(self.nonce_by_block.items()):
            if b <= num:
                best = cnt
        return best

    def receipt(self, h):
        if self.receipt_exc is not None:
            raise self.receipt_exc
        return self.receipts.get(h)

    def tx_by_hash(self, h):
        return self.txs_by_hash.get(h)

    def send_raw(self, raw):
        if self.send_exc is not None:
            raise self.send_exc
        stx = ET.decode_raw(bytes.fromhex(raw[2:]))
        self.sent.append(stx)
        return stx.hash

    def eth_call(self, to, data, block="latest"):
        d = bytes.fromhex(data[2:])
        if d[:4] == abi.selector("balanceOf(address)"):
            return "0x" + abi.encode(["uint256"], [self.tokens.get(to.lower(), 0)]).hex()
        if d[:4] == abi.selector("allowance(address,address)"):
            _, sp = abi.decode(["address", "address"], d[4:])
            return "0x" + abi.encode(["uint256"], [self.allow.get((to.lower(), sp), 0)]).hex()
        if self.quoter_out is not None:
            if d[:4] == abi.selector(f"quoteExactInputSingle({EU.QUOTE_SINGLE})"):
                return "0x" + abi.encode(["uint256", "uint256"], [self.quoter_out, 85_000]).hex()
            if d[:4] == abi.selector("quoteExactIn((address,address,uint24,int24,address),bool,uint128)"):
                return "0x" + abi.encode(["uint256"], [self.quoter_out]).hex()
        raise EvmRpcError("eth_call", {"message": "unsupported eth_call"})

    def call(self, method, params):
        return "0x"


def _wipe_wallet_tables():
    with transaction() as conn:
        for t in ("rh_legs", "rh_base_lots", "rh_wallet_marks", "rh_wallet_flows",
                  "rh_spot_legs", "rh_spot_base_lots", "rh_spot_wallet_marks", "rh_spot_wallet_flows",
                  "ely_legs", "ely_base_lots", "ely_wallet_marks", "ely_wallet_flows"):
            conn.execute(f"DELETE FROM {t}")
        for t in ("rh_txs", "rh_spot_txs", "ely_txs"):
            conn.execute(f"DELETE FROM {t} WHERE from_addr IN (%s, %s)", (ADDR1, ADDR2))
        for t in ("rh_intents", "rh_spot_intents", "ely_intents"):
            conn.execute(f"DELETE FROM {t}")
        conn.execute("DELETE FROM positions WHERE book IN ('live_rh', 'live_rh_spot', 'live_ely', 'paper_rh_mr')")
        conn.execute("DELETE FROM wealth_marks WHERE book IN ('live_rh', 'live_rh_spot', 'live_ely', 'paper_rh_mr')")
        conn.execute("DELETE FROM rh_base_prices WHERE asset = %s", (BASE,))
        conn.execute("DELETE FROM ely_base_prices WHERE asset = %s", (BASE,))
        conn.execute("DELETE FROM rh_minutes WHERE mint = %s", (TOK,))
        conn.execute("DELETE FROM ely_minutes WHERE mint = %s", (TOK,))
        conn.execute("DELETE FROM circuit_events WHERE kind IN ('withdrawal', 'gap_pause', 'rh_reconcile', 'rh_spot_reconcile', 'ely_reconcile')")
        conn.execute(
            "UPDATE circuit_state SET fail_count=0, tripped=false, kill_switch=false, kill_reason=NULL, entries_paused=false WHERE id IN (%s, %s, %s)",
            (RH_CIRCUIT, RH_SPOT_CIRCUIT, ELY_CIRCUIT),
        )


@pytest.fixture
def clean_db(monkeypatch):
    _wipe_wallet_tables()
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "ELY_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "RH_CONFIRMATIONS", 3)
    monkeypatch.setattr(config, "ELY_CONFIRMATIONS", 3)
    monkeypatch.setattr(config, "RH_MAX_FEE_GWEI", 5.0)
    monkeypatch.setattr(config, "ELY_MAX_FEE_GWEI", 5.0)
    monkeypatch.setattr(config, "EVM_CANCEL_CAP_MULT", 2.5)
    monkeypatch.setattr("fly_trader.rh.wallet.RECEIPT_POLL_S", 0.0)
    monkeypatch.setattr("fly_trader.rh.spot_wallet.RECEIPT_POLL_S", 0.0)
    monkeypatch.setattr("fly_trader.evm.wallet.RECEIPT_POLL_S", 0.0)
    yield
    _wipe_wallet_tables()


def test_broadcast_unknown_vs_dropped_holds_nonce_locked_across_all_wallets(clean_db):
    for label, make_wallet, tbl in (
        ("rh", lambda rpc: RW.RhWallet(rpc, KEY1, ADDR1), "rh_txs"),
        ("rh_spot", lambda rpc: SW.RhSpotWallet(rpc, KEY2, ADDR2), "rh_spot_txs"),
        ("ely", lambda rpc: EW.EvmWallet(ely.ELY_SPEC, rpc, KEY1, ADDR1), "ely_txs"),
    ):
        rpc = SkewedRpc(chain_id=99901 if label == "ely" else 4663)
        w = make_wallet(rpc)

        # 1. Transport timeout -> broadcast_unknown (NOT dropped!), raises NoReceipt, nonce 0 stays locked!
        rpc.send_exc = EvmRpcError("eth_sendRawTransaction", {"message": "ReadTimeout"})
        with pytest.raises(EW.NoReceipt) as exc_to:
            w.send(to=DEST, kind="swap")
        assert exc_to.value.tx_hash is not None
        with transaction() as conn:
            row0 = conn.execute(f"SELECT status, nonce FROM {tbl} WHERE hash = %s", (exc_to.value.tx_hash,)).fetchone()
            nxt = w.next_nonce(conn)
        assert row0["status"] == "broadcast_unknown" and row0["nonce"] == 0
        assert nxt == 1  # nonce 0 HELD LOCKED, never reused!
        # HIGH-20: new non-cancel send is refused while nonce 0 is unsettled (prevents nonce gaps)
        with pytest.raises(EW.NonceBlocked):
            w.send(to=DEST, kind="swap")
        with transaction() as conn:
            conn.execute(f"UPDATE {tbl} SET status = 'mined_ok', block = %s, block_hash = %s WHERE hash = %s",
                         (rpc.head - 5, rpc.blocks[rpc.head - 5]["hash"], exc_to.value.tx_hash))

        # 2. HTTP 502 -> also broadcast_unknown, nonce 1 stays locked
        rpc.send_exc = EvmRpcError("eth_sendRawTransaction", {"message": "HTTPStatusError 502"})
        with pytest.raises(EW.NoReceipt) as exc_502:
            w.send(to=DEST, kind="swap")
        with transaction() as conn:
            row1 = conn.execute(f"SELECT status, nonce FROM {tbl} WHERE hash = %s", (exc_502.value.tx_hash,)).fetchone()
            conn.execute(f"UPDATE {tbl} SET status = 'mined_ok', block = %s, block_hash = %s WHERE hash = %s",
                         (rpc.head - 5, rpc.blocks[rpc.head - 5]["hash"], exc_502.value.tx_hash))
        assert row1["status"] == "broadcast_unknown" and row1["nonce"] == 1

        # 3. Unrecognized EvmRpcError -> broadcast_unknown (safe default)
        rpc.send_exc = EvmRpcError("eth_sendRawTransaction", {"code": -32099, "message": "transient sequencer busy"})
        with pytest.raises(EW.NoReceipt) as exc_unrec:
            w.send(to=DEST, kind="swap")
        with transaction() as conn:
            row2 = conn.execute(f"SELECT status FROM {tbl} WHERE from_addr = %s AND nonce = 2", (w.address,)).fetchone()
            conn.execute(f"UPDATE {tbl} SET status = 'mined_ok', block = %s, block_hash = %s WHERE hash = %s",
                         (rpc.head - 5, rpc.blocks[rpc.head - 5]["hash"], exc_unrec.value.tx_hash))
        assert row2["status"] == "broadcast_unknown"

        # 4. Deterministic pre-mempool rejection -> dropped, raises SendFailed, nonce 3 IS reused
        rpc.send_exc = EvmRpcError("eth_sendRawTransaction", {"code": -32000, "message": "insufficient funds for gas * price + value"})
        with pytest.raises(EW.SendFailed):
            w.send(to=DEST, kind="swap")
        with transaction() as conn:
            row3 = conn.execute(f"SELECT status FROM {tbl} WHERE from_addr = %s AND nonce = 3", (w.address,)).fetchone()
        assert row3["status"] == "dropped"

        # 5. 'nonce too low' when on-chain nonce is NOT > 3 -> NOT dropped (broadcast_unknown)
        rpc.send_exc = EvmRpcError("eth_sendRawTransaction", {"code": -32000, "message": "nonce too low"})
        rpc.nonce_by_block[rpc.head] = 0
        with pytest.raises(EW.NoReceipt) as exc_ntl:
            w.send(to=DEST, kind="swap")
        with transaction() as conn:
            row3b = conn.execute(
                f"SELECT status FROM {tbl} WHERE from_addr = %s AND nonce = 3 ORDER BY id DESC LIMIT 1", (w.address,)
            ).fetchone()
            conn.execute(f"UPDATE {tbl} SET status = 'mined_ok', block = %s, block_hash = %s WHERE hash = %s",
                         (rpc.head - 5, rpc.blocks[rpc.head - 5]["hash"], exc_ntl.value.tx_hash))
        assert row3b["status"] == "broadcast_unknown"

        # 6. 'nonce too low' verified against on-chain nonce (chain > 4 and tx absent) -> dropped!
        rpc.nonce_by_block[rpc.head] = 5
        rpc.pending_nonce = 0
        with pytest.raises(EW.SendFailed):
            w.send(to=DEST, kind="swap", nonce=4)
        with transaction() as conn:
            row4 = conn.execute(f"SELECT status FROM {tbl} WHERE from_addr = %s AND nonce = 4", (w.address,)).fetchone()
        assert row4["status"] == "dropped"


def test_lb_skew_does_not_mark_mined_tx_replaced_and_enforces_confirmations(clean_db, monkeypatch):
    rpc = SkewedRpc()
    rpc.head = 105
    w = RW.RhWallet(rpc, KEY1, ADDR1)
    real_wait = RW.RhWallet.wait
    monkeypatch.setattr(RW.RhWallet, "wait", lambda self, h, timeout_s=120.0, confirmations=None: real_wait(self, h, min(timeout_s, 0.02), confirmations))

    s = w.send(to=DEST, kind="swap")
    tx_hash = s["hash"]

    # LB skew: head=105, tx nonce 0 mined at block 105 (so tx_count("latest")=1, tx_count(block 102)=0),
    # while lagging LB node returns receipt=None!
    rpc.nonce_by_block = {102: 0, 105: 1}
    rpc.receipts.clear()
    with transaction() as conn:
        w._settle_unconfirmed(conn)
        st = conn.execute("SELECT status FROM rh_txs WHERE id = %s", (s["id"],)).fetchone()["status"]
    assert st == "sent"  # MUST NOT be falsely marked 'replaced'!
    assert hex(102) in rpc.tx_count_calls  # concrete safe_block queried, NOT "latest"!

    # 0-conf / < CONFIRMATIONS receipt MUST NOT be booked prematurely
    rpc.receipts[tx_hash] = {
        "blockNumber": hex(104), "blockHash": rpc.blocks[104]["hash"],
        "gasUsed": hex(40_000), "effectiveGasPrice": hex(10_000_000), "status": "0x1", "logs": [],
    }
    with transaction() as conn:
        w._settle_unconfirmed(conn)
        st_unconf = conn.execute("SELECT status FROM rh_txs WHERE id = %s", (s["id"],)).fetchone()["status"]
    assert st_unconf == "sent"  # 105 - 104 = 1 < 3 confirmations -> NOT booked yet!

    # Same for settle_tx: does NOT book at 1-conf and does NOT spawn cancel!
    RE.settle_tx(w, {"id": s["id"], "hash": tx_hash, "nonce": 0, "raw": "0x02", "max_fee_wei": s["max_fee"],
                     "max_prio_wei": s["max_prio"], "created_at": datetime.now(timezone.utc) - timedelta(minutes=10),
                     "kind": "swap", "intent_id": None, "position_id": None, "status": "sent"})
    with transaction() as conn:
        rows = conn.execute("SELECT kind, status FROM rh_txs WHERE from_addr = %s ORDER BY id", (ADDR1,)).fetchall()
    assert [(r["kind"], r["status"]) for r in rows] == [("swap", "sent")]

    # Once head advances to 107 (107 - 104 = 3 >= CONFIRMATIONS), it IS booked as mined_ok!
    rpc.head = 107
    RE.settle_tx(w, {"id": s["id"], "hash": tx_hash, "nonce": 0, "raw": "0x02", "max_fee_wei": s["max_fee"],
                     "max_prio_wei": s["max_prio"], "created_at": datetime.now(timezone.utc),
                     "kind": "swap", "intent_id": None, "position_id": None, "status": "sent"})
    with transaction() as conn:
        st_conf = conn.execute("SELECT status, block_hash FROM rh_txs WHERE id = %s", (s["id"],)).fetchone()
    assert st_conf["status"] == "mined_ok" and st_conf["block_hash"] == rpc.blocks[104]["hash"]

    # Post-confirmation reorg detection: block 104's canonical hash changes and tx vanishes!
    rpc.blocks[104] = {**rpc.blocks[104], "hash": "0x" + "ff" * 32}
    rpc.receipts.pop(tx_hash)
    with transaction() as conn:
        reorgs = w.verify_reorgs(conn)
        st_reorg = conn.execute("SELECT status, block, block_hash FROM rh_txs WHERE id = %s", (s["id"],)).fetchone()
        paused = rails.load_circuit(conn, RH_CIRCUIT).entries_paused
    assert len(reorgs) == 1 and reorgs[0]["action"] == "reorged_out"
    assert st_reorg["status"] == "broadcast_unknown" and st_reorg["block"] is None and st_reorg["block_hash"] is None
    assert paused is True


def test_cancel_fee_bumping_cap_and_single_active_cancel_dedup(clean_db, monkeypatch):
    rpc = SkewedRpc()
    rpc.base = 100_000_000     # 0.1 gwei
    rpc.tip = 10_000_000       # 0.01 gwei
    w = RW.RhWallet(rpc, KEY1, ADDR1)
    real_wait = RW.RhWallet.wait
    monkeypatch.setattr(RW.RhWallet, "wait", lambda self, h, timeout_s=120.0, confirmations=None: real_wait(self, h, min(timeout_s, 0.02), confirmations))

    old_prio = 200_000_000     # 0.2 gwei
    old_max = 1_000_000_000    # 1.0 gwei
    s = w.send(to=DEST, kind="swap", fees=(old_max, old_prio))
    c = w.cancel(s["nonce"], old_max, old_prio)
    cancel_tx = rpc.sent[-1].tx
    assert cancel_tx.max_priority_fee_per_gas == max(int(old_prio * 1.25) + 1, rpc.tip)
    assert cancel_tx.max_fee_per_gas == max(int(old_max * 1.25) + 1, rpc.base * 2 + cancel_tx.max_priority_fee_per_gas)

    # Cancel can bump above 1.0x RH_MAX_FEE_GWEI (5 gwei) up to 2.5x = 12.5 gwei
    c2 = w.cancel(1, 5_000_000_000, 1_000_000_000)
    assert rpc.sent[-1].tx.max_fee_per_gas == 6_250_000_001
    assert c2["nonce"] == 1

    # Exceeding int(RH_MAX_FEE_GWEI * 1e9 * EVM_CANCEL_CAP_MULT) = 12.5 gwei -> FeeTooHigh!
    with pytest.raises(EW.FeeTooHigh, match="cancel cap"):
        w.cancel(2, 11_000_000_000, 1_000_000_000)

    # Recover deduplication: running recover() repeatedly on a stuck tx inserts AT MOST ONE active cancel row per (from_addr, nonce)!
    with transaction() as conn:
        conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR1,))
    s_stuck = w.send(to=DEST, kind="swap")
    with transaction() as conn:
        conn.execute("UPDATE rh_txs SET created_at = now() - interval '10 minutes' WHERE id = %s", (s_stuck["id"],))
    ex = RE.RhExecutor(w, start=False, recover=False)
    ex.recover()
    ex.recover()
    ex.recover()
    with transaction() as conn:
        cancels = conn.execute(
            "SELECT id, status FROM rh_txs WHERE from_addr = %s AND nonce = %s AND kind = 'cancel' "
            "AND status IN ('signed', 'sent', 'broadcast_unknown')",
            (ADDR1, s_stuck["nonce"]),
        ).fetchall()
    assert len(cancels) == 1


def test_send_dynamically_checks_live_flag_and_circuit_state(clean_db, monkeypatch):
    # Test across RH, RH Spot, and Elysium wallets
    cases = [
        ("RH_LIVE_ENABLED", RH_CIRCUIT, lambda rpc: RW.RhWallet(rpc, KEY1, ADDR1), RG.SigningRefused, "rh_txs"),
        ("RH_SPOT_LIVE_ENABLED", RH_SPOT_CIRCUIT, lambda rpc: SW.RhSpotWallet(rpc, KEY2, ADDR2), SG.SigningRefused, "rh_spot_txs"),
        ("ELY_LIVE_ENABLED", ELY_CIRCUIT, lambda rpc: EW.EvmWallet(ely.ELY_SPEC, rpc, KEY1, ADDR1), EG.SigningRefused, "ely_txs"),
    ]
    for flag_name, cid, make_w, err_cls, tbl in cases:
        rpc = SkewedRpc(chain_id=99901 if cid == ELY_CIRCUIT else 4663)
        w = make_w(rpc)

        # Live flag flipped OFF after __init__ -> non-liquidation send refused dynamically!
        monkeypatch.setattr(config, flag_name, False)
        with pytest.raises(err_cls, match=flag_name):
            w.send(to=DEST, kind="swap")
        assert rpc.sent == []

        def _confirm(tx_hash: str) -> None:
            rpc.receipts[tx_hash] = {
                "blockNumber": hex(rpc.head - 5), "blockHash": rpc.blocks[rpc.head - 5]["hash"],
                "gasUsed": hex(21_000), "effectiveGasPrice": hex(rpc.base), "status": "0x1", "logs": [],
            }

        # Liquidation, withdrawal ('transfer'), and 'cancel' still allowed when live flag is off
        s_liq = w.send(to=DEST, kind="swap", liquidation=True)
        assert s_liq["nonce"] == 0
        _confirm(s_liq["hash"])
        s_wd = w.send(to=DEST, kind="transfer", value=1)
        assert s_wd["nonce"] == 1
        # Cancel explicitly allowed while s_wd at nonce 1 is still unsettled!
        s_can = w.send(to=w.address, kind="cancel", gas=21_000, nonce=1, fees=(s_wd["max_fee"] * 2, s_wd["max_prio"] * 2 + 1))
        assert s_can["nonce"] == 1
        _confirm(s_can["hash"])
        with transaction() as conn:
            conn.execute(f"UPDATE {tbl} SET status = 'replaced' WHERE hash = %s", (s_wd["hash"],))

        # Live flag ON, DB circuit kill_switch=True -> non-liquidation send refused!
        monkeypatch.setattr(config, flag_name, True)
        with transaction() as conn:
            conn.execute("UPDATE circuit_state SET kill_switch = true, entries_paused = false WHERE id = %s", (cid,))
        with pytest.raises(err_cls, match="kill_switch"):
            w.send(to=DEST, kind="swap")

        # DB entries_paused=True -> non-liquidation send refused!
        with transaction() as conn:
            conn.execute("UPDATE circuit_state SET kill_switch = false, entries_paused = true WHERE id = %s", (cid,))
        with pytest.raises(err_cls, match="entries_paused"):
            w.send(to=DEST, kind="swap")

        # Liquidation still allowed under entries_paused / kill_switch
        s_liq2 = w.send(to=DEST, kind="swap", liquidation=True)
        assert s_liq2["nonce"] == 2
        _confirm(s_liq2["hash"])

        # Re-enable circuit -> normal swap succeeds
        with transaction() as conn:
            conn.execute("UPDATE circuit_state SET kill_switch = false, entries_paused = false WHERE id = %s", (cid,))
        s_ok = w.send(to=DEST, kind="swap")
        assert s_ok["nonce"] == 3


# ================================================================ 5. [STRUCT-07 / GAP-07 / CRYPTO-03] Exec floor, balanceOf clamp, _receipt_tokens outside tx
class ExecFakeRpc(SkewedRpc):
    def __init__(self, addr: str, chain_id: int = 4663):
        super().__init__(chain_id=chain_id)
        self.addr = addr.lower()
        self.ops: dict[bytes, dict] = {}
        self.balances[self.addr] = 10 * WEI

    def send_raw(self, raw):
        stx = ET.decode_raw(bytes.fromhex(raw[2:]))
        self.sent.append(stx)
        tx = stx.tx
        fee = 40_000 * self.base
        self.balances[self.addr] -= fee
        logs = []
        if tx.to in (SWAP_ADDR, config.KYBER_ROUTER.lower(), config.ELY_KYBER_ROUTER.lower()):
            op = self.ops[tx.data]
            if op["tin"] == EK.NATIVE:
                self.balances[self.addr] -= op["amount"]
            else:
                assert self.tokens.get(op["tin"], 0) >= op["amount"], "insufficient token balance (unclamped sell!)"
                self.tokens[op["tin"]] -= op["amount"]
                logs.append({"address": op["tin"], "topics": [RA.TRANSFER, "0x" + "0" * 24 + self.addr[2:], "0x" + "0" * 24 + tx.to[2:]], "data": hex(op["amount"])})
            if op["tout"] == EK.NATIVE:
                self.balances[self.addr] += op["out"]
            else:
                self.tokens[op["tout"]] = self.tokens.get(op["tout"], 0) + op["out"]
                logs.append({"address": op["tout"], "topics": [RA.TRANSFER, "0x" + "0" * 24 + tx.to[2:], "0x" + "0" * 24 + self.addr[2:]], "data": hex(op["out"])})
        elif tx.data[:4] == abi.selector("approve(address,uint256)"):
            sp, amt = abi.decode(["address", "uint256"], tx.data[4:])
            self.allow[(tx.to, sp)] = amt
        self.pending_nonce += 1
        self.nonce_by_block[self.head - 5] = self.pending_nonce
        self.receipts[stx.hash] = {
            "blockNumber": hex(self.head - 5), "blockHash": self.blocks[self.head - 5]["hash"],
            "gasUsed": hex(40_000), "effectiveGasPrice": hex(self.base), "status": "0x1", "logs": logs,
        }
        return stx.hash


def test_exec_sell_clamps_to_balanceof_and_enforces_independent_floor_and_receipt_tokens_outside_tx(clean_db, monkeypatch):
    rpc = ExecFakeRpc(ADDR1)
    w = RW.RhWallet(rpc, KEY1, ADDR1)
    seen_sell_amounts: list[int] = []
    override_out: dict[tuple[str, str], int] = {}
    use_real_kyber_cd = [False]

    def planner(account, tin, tout, amount, slip, rpc=None, pool=None):
        tin_n = EK.NATIVE if tin in (EK.NATIVE, ZERO) else tin.lower()
        tout_n = EK.NATIVE if tout in (EK.NATIVE, ZERO) else tout.lower()
        if tin_n == TOK:
            seen_sell_amounts.append(amount)
        if (tin_n, tout_n) in override_out:
            out = override_out[(tin_n, tout_n)]
        elif tin_n == EK.NATIVE and tout_n == TOK:
            out = amount * 10 ** 6
        elif tin_n == TOK and tout_n == EK.NATIVE:
            out = amount // 10 ** 6
        elif tin_n == EK.NATIVE and tout_n == BASE:
            out = amount * 2000
        elif tin_n == BASE and tout_n == TOK:
            out = amount * 500
        elif tin_n == TOK and tout_n == BASE:
            out = amount // 500
        elif tin_n == BASE and tout_n == EK.NATIVE:
            out = amount // 2000
        else:
            raise RR.NoRoute(f"{tin_n}->{tout_n}")
        mn = EK.min_received(out, slip)
        if use_real_kyber_cd[0]:
            cd_hex = _kyber_cd(src=tin_n, dst=tout_n, receiver=account, amount=amount, min_ret=mn)
            cd = bytes.fromhex(cd_hex[2:])
            to_addr = config.KYBER_ROUTER.lower()
            build = {"amountIn": str(amount), "amountOut": str(out), "routerAddress": to_addr, "transactionValue": str(amount if tin_n == EK.NATIVE else 0)}
        else:
            cd = f"{tin_n}{tout_n}{amount}{slip}".encode()
            to_addr = SWAP_ADDR
            build = None
        rpc.ops[cd] = {"tin": tin_n, "tout": tout_n, "amount": amount, "out": out}
        approvals = [] if tin_n == EK.NATIVE else [(tin_n, to_addr, amount)]
        return RR.Plan("atomic_kyber", tin_n, tout_n, amount, out, mn, RR.Call(to_addr, cd, amount if tin_n == EK.NATIVE else 0), approvals=approvals, build=build)

    ex = RE.RhExecutor(w, planner=planner, start=False, recover=False)

    # 1. Buy a position (0.1 ETH -> 1e23 tokens)
    amt_buy = WEI // 10
    b = ex.execute(RE.RhRequest(kind="buy", token=TOK, amount_in=amt_buy, hold_s=600.0))
    assert b.ok and b.position_id is not None

    # 2. Simulate compromised KyberSwap returning 100 wei for sell against DB mark price -> REFUSED BEFORE SIGNING!
    use_real_kyber_cd[0] = True
    override_out[(TOK, EK.NATIVE)] = 100
    sent_before = len(rpc.sent)
    s_bad = ex.execute(RE.RhRequest(kind="sell", token=TOK, amount_in=amt_buy * 10 ** 6, position_id=b.position_id, slippage_bps=300, max_slippage_bps=500))
    assert not s_bad.ok and "independent" in (s_bad.error or "").lower()
    assert len(rpc.sent) == sent_before  # ZERO approve or swap signed!

    # 3. Also test V4Quoter on-chain floor rejects tampered Kyber build even without DB minutes
    rpc.quoter_out = amt_buy  # V4Quoter says pool outputs 0.1 ETH
    pool_eth = {"currency0": ZERO, "currency1": TOK, "fee": 0, "tick_spacing": 200, "hooks": ZERO}
    s_bad_q = ex.execute(RE.RhRequest(kind="sell", token=TOK, amount_in=amt_buy * 10 ** 6, position_id=b.position_id, pool=pool_eth, slippage_bps=300, max_slippage_bps=500))
    assert not s_bad_q.ok and "v4_quoter" in (s_bad_q.error or "")
    assert len(rpc.sent) == sent_before
    rpc.quoter_out = None
    override_out.clear()

    # 4. Simulate fee-on-transfer / rebasing token where on-chain balanceOf is 95% of DB qty -> _sell clamps to balanceOf!
    db_qty = amt_buy * 10 ** 6
    clamped_qty = db_qty * 95 // 100
    rpc.tokens[TOK] = clamped_qty
    seen_sell_amounts.clear()
    # ALSO make _receipt_tokens RPC call fail inside _finish -> booking MUST STILL COMMIT (not roll back)!
    orig_receipt = rpc.receipt
    receipt_calls_during_finish = []

    def fail_on_finish_receipt(h):
        # Allow wait() to succeed once, then raise EvmRpcError on the diagnostic _receipt_tokens call!
        if len(receipt_calls_during_finish) >= 1 and rpc.sent and h == rpc.sent[-1].hash:
            raise EvmRpcError("eth_getTransactionReceipt", {"message": "transient RPC 503 during _receipt_tokens"})
        if rpc.sent and h == rpc.sent[-1].hash and rpc.sent[-1].tx.to != TOK:
            receipt_calls_during_finish.append(h)
        return orig_receipt(h)

    monkeypatch.setattr(rpc, "receipt", fail_on_finish_receipt)
    s_ok = ex.execute(RE.RhRequest(kind="sell", token=TOK, amount_in=db_qty, position_id=b.position_id, slippage_bps=300, max_slippage_bps=500))
    assert s_ok.ok
    assert seen_sell_amounts[-1] == clamped_qty  # Clamped to balanceOf BEFORE building calldata!
    with transaction() as conn:
        it = conn.execute("SELECT state FROM rh_intents WHERE id = (SELECT max(id) FROM rh_intents)").fetchone()
        pos = conn.execute("SELECT qty, status FROM positions WHERE id = %s", (b.position_id,)).fetchone()
    # Mined swap was committed in Postgres even though _receipt_tokens RPC raised EvmRpcError!
    assert it["state"] == "done" and pos is not None

    # 5. Verify _buy_two_leg leg-2 floor enforcement on tampered 100-wei output
    monkeypatch.setattr(rpc, "receipt", orig_receipt)
    with transaction() as conn:
        conn.execute("INSERT INTO rh_base_prices (asset, ts, price_eth) VALUES (%s, now(), 0.0005)", (BASE,))
        conn.execute("INSERT INTO rh_minutes (mint, ts, close, buy_eth, sell_eth, resq_eth) VALUES (%s, now(), 1e-6, 1.0, 1.0, 10.0)", (TOK,))
        conn.execute("UPDATE positions SET status = 'closed' WHERE book = 'live_rh'")
    override_out[(BASE, TOK)] = 100  # Tampered leg-2 output: 100 raw tokens instead of ~1e22!

    def planner_two_leg(account, tin, tout, amount, slip, rpc=None, pool=None):
        tin_n = EK.NATIVE if tin in (EK.NATIVE, ZERO) else tin.lower()
        tout_n = EK.NATIVE if tout in (EK.NATIVE, ZERO) else tout.lower()
        if (tin_n, tout_n) == (EK.NATIVE, TOK):
            raise RR.NoRoute("force two-leg")
        return planner(account, tin, tout, amount, slip, rpc=rpc, pool=pool)

    ex2 = RE.RhExecutor(w, planner=planner_two_leg, start=False, recover=False)
    b2 = ex2.execute(RE.RhRequest(kind="buy", token=TOK, quote_asset=BASE, amount_in=WEI // 100, slippage_bps=150, max_slippage_bps=300))
    # Leg 2 was rejected by independent output floor -> zero TOK bought!
    assert not b2.ok and b2.detail["token_delta"] == 0


def test_elysium_evm_executor_floor_and_balance_clamp(clean_db):
    rpc = ExecFakeRpc(ADDR1, chain_id=99901)
    w = EW.EvmWallet(ely.ELY_SPEC, rpc, KEY1, ADDR1)
    tok_qty = 10 ** 22
    rpc.tokens[TOK] = 9 * 10 ** 21  # 90% on-chain (fee-on-transfer)

    with transaction() as conn:
        conn.execute("INSERT INTO ely_minutes (mint, ts, close, buy_hype, sell_hype, resq_hype) VALUES (%s, now(), 1e-5, 1.0, 1.0, 10.0)", (TOK,))
        pid = conn.execute(
            "INSERT INTO positions (book, mint, opened_at, qty, cost_sol, entry_price, status, chain) "
            "VALUES ('live_ely', %s, now(), %s, 0.1, 1e-5, 'open', 'ely') RETURNING id",
            (TOK, tok_qty),
        ).fetchone()["id"]

    seen = []

    def bad_planner(account, tin, tout, amount, slip, rpc=None, pool=None):
        seen.append(amount)
        cd = bytes.fromhex(_kyber_cd(src=TOK, dst=EK.NATIVE, receiver=account, amount=amount, min_ret=95)[2:])
        return ER.Plan(
            "atomic_kyber", TOK, EK.NATIVE, amount, 100, 95,
            ER.Call(config.ELY_KYBER_ROUTER.lower(), cd, 0),
            approvals=[(TOK, config.ELY_KYBER_ROUTER.lower(), amount)],
            build={"amountIn": str(amount), "amountOut": "100", "routerAddress": config.ELY_KYBER_ROUTER.lower(), "transactionValue": "0"},
        )

    ex = EE.EvmExecutor(ely.ELY_SPEC, w, planner=bad_planner, start=False, recover=False)
    res = ex.execute(EE.EvmRequest(kind="sell", token=TOK, quote_asset=ZERO, amount_in=tok_qty, position_id=pid, slippage_bps=300, max_slippage_bps=500))
    assert not res.ok and "independent" in (res.error or "").lower()
    assert seen == [9 * 10 ** 21]  # Clamped to balanceOf BEFORE planning!
    assert rpc.sent == []  # Never signed!


# ================================================================ 6. [STRUCT-07] sweep() skips missing/non-finite base_mark
def test_sweep_skips_missing_or_nonfinite_base_mark_across_all_mirrors(clean_db, monkeypatch):
    class DummyEx:
        def __init__(self):
            self.submitted = []
            self.wallet = SimpleNamespace(balance_of=lambda t: 0)
        def pending(self): return set()
        def submit(self, req): self.submitted.append(req); return True

    now = datetime.now(timezone.utc)
    with transaction() as conn:
        # Insert open lots across rh, rh_spot, ely
        rh_lot = conn.execute("INSERT INTO rh_base_lots (asset, qty_raw, basis_eth, source) VALUES (%s, %s, 0.5, 'exit_leg') RETURNING id", (BASE, WEI)).fetchone()["id"]
        sp_lot = conn.execute("INSERT INTO rh_spot_base_lots (asset, qty_raw, basis_eth, source) VALUES (%s, %s, 0.5, 'exit_leg') RETURNING id", (BASE, WEI)).fetchone()["id"]
        el_lot = conn.execute("INSERT INTO ely_base_lots (asset, qty_raw, basis_hype, source) VALUES (%s, %s, 0.5, 'exit_leg') RETURNING id", (BASE, WEI)).fetchone()["id"]

        for bad_mark in (None, float("nan"), float("inf"), float("-inf")):
            monkeypatch.setattr(RL.A, "base_mark", lambda c, a, m=bad_mark: (m, True))
            monkeypatch.setattr(SL.A, "base_mark", lambda c, a, m=bad_mark: (m, True))
            monkeypatch.setattr(EL.A, "base_mark", lambda c, s, a, m=bad_mark: (m, True))

            ex_rh, ex_sp, ex_el = DummyEx(), DummyEx(), DummyEx()
            assert RL.RhLiveMirror(600.0, executor=ex_rh).sweep(conn, now) == 0
            assert SL.RhSpotLiveMirror(600.0, executor=ex_sp).sweep(conn, now) == 0
            assert EL.EvmLiveMirror(ely.ELY_SPEC, 600.0, executor=ex_el).sweep(conn, now) == 0

            # NONE of the lots may be written off as 'dust' when base_mark is None/non-finite!
            assert conn.execute("SELECT status FROM rh_base_lots WHERE id = %s", (rh_lot,)).fetchone()["status"] == "open"
            assert conn.execute("SELECT status FROM rh_spot_base_lots WHERE id = %s", (sp_lot,)).fetchone()["status"] == "open"
            assert conn.execute("SELECT status FROM ely_base_lots WHERE id = %s", (el_lot,)).fetchone()["status"] == "open"
            assert ex_rh.submitted == [] and ex_sp.submitted == [] and ex_el.submitted == []

        # With a genuine valid dust mark -> IS marked 'dust'
        monkeypatch.setattr(RL.A, "base_mark", lambda c, a: (1e-9, False))
        assert RL.RhLiveMirror(600.0, executor=DummyEx()).sweep(conn, now) == 0
        assert conn.execute("SELECT status FROM rh_base_lots WHERE id = %s", (rh_lot,)).fetchone()["status"] == "dust"


# ================================================================ 7. [STRUCT-07] Atomic pending withdrawal flow + advisory lock
def test_withdraw_persists_pending_flow_before_broadcast_and_updates_on_settlement(clean_db, monkeypatch):
    monkeypatch.setattr(config, "RH_FUNDING_ADDRESSES", [DEST])
    monkeypatch.setattr(config, "RH_SPOT_FUNDING_ADDRESSES", [DEST])
    monkeypatch.setattr(config, "ELY_FUNDING_ADDRESSES", [DEST])
    monkeypatch.setenv("RH_BOT_PRIVATE_KEY", "0x" + KEY1.hex())
    monkeypatch.setattr(config, "RH_BOT_ADDRESS", ADDR1)
    monkeypatch.setenv("RH_SPOT_BOT_PRIVATE_KEY", "0x" + KEY2.hex())
    monkeypatch.setattr(config, "RH_SPOT_BOT_ADDRESS", ADDR2)
    monkeypatch.setenv("ELY_BOT_PRIVATE_KEY", "0x" + KEY1.hex())
    monkeypatch.setattr(config, "ELY_BOT_ADDRESS", ADDR1)

    for label, mod, make_w, flow_tbl, tx_tbl, chain_id in (
        ("rh", RWD, lambda rpc: RW.RhWallet(rpc, KEY1, ADDR1), "rh_wallet_flows", "rh_txs", 4663),
        ("rh_spot", SWD, lambda rpc: SW.RhSpotWallet(rpc, KEY2, ADDR2), "rh_spot_wallet_flows", "rh_spot_txs", 4663),
        ("ely", EWD, lambda rpc: EW.EvmWallet(ely.ELY_SPEC, rpc, KEY1, ADDR1), "ely_wallet_flows", "ely_txs", 99901),
    ):
        rpc = ExecFakeRpc(ADDR2 if label == "rh_spot" else ADDR1, chain_id=chain_id)
        seen_flow_at_broadcast = []
        orig_send = rpc.send_raw

        def spy_send(raw, orig=orig_send, ft=flow_tbl, seen=seen_flow_at_broadcast):
            with transaction() as conn:
                r = conn.execute(f"SELECT status, tx_hash, wei FROM {ft} WHERE kind = 'withdrawal' ORDER BY id DESC LIMIT 1").fetchone()
            seen.append(dict(r) if r else None)
            return orig(raw)

        rpc.send_raw = spy_send
        w = make_w(rpc)
        res = mod.withdraw(ely.ELY_SPEC, 0.25, DEST, w=w) if label == "ely" else mod.withdraw(0.25, DEST, w=w)
        assert res["status"] == "mined_ok"
        # Pending flow with tx_hash existed in DB BEFORE send_raw broadcast!
        assert len(seen_flow_at_broadcast) == 1
        assert seen_flow_at_broadcast[0]["status"] == "pending"
        assert seen_flow_at_broadcast[0]["tx_hash"] == res["hash"]
        assert int(seen_flow_at_broadcast[0]["wei"]) == WEI // 4
        # After settlement, updated in-place to 'confirmed' (1 row total, no duplicate!)
        with transaction() as conn:
            rows = conn.execute(f"SELECT status, tx_hash, block FROM {flow_tbl} WHERE kind = 'withdrawal'").fetchall()
        assert len(rows) == 1 and rows[0]["status"] == "confirmed" and rows[0]["tx_hash"] == res["hash"] and rows[0]["block"] is not None

        # Transport error during withdrawal send_raw -> status='pending' returned, flow stays 'pending', tx is 'broadcast_unknown'
        rpc.send_raw = lambda raw: (_ for _ in ()).throw(EvmRpcError("eth_sendRawTransaction", {"message": "ReadTimeout"}))
        res_to = mod.withdraw(ely.ELY_SPEC, 0.1, DEST, w=w) if label == "ely" else mod.withdraw(0.1, DEST, w=w)
        assert res_to["status"] == "pending" and res_to["hash"] is not None
        with transaction() as conn:
            f_pend = conn.execute(f"SELECT status FROM {flow_tbl} WHERE tx_hash = %s", (res_to["hash"],)).fetchone()
            t_unk = conn.execute(f"SELECT status FROM {tx_tbl} WHERE hash = %s", (res_to["hash"],)).fetchone()
        assert f_pend["status"] == "pending" and t_unk["status"] == "broadcast_unknown"


# ================================================================ 8. [GAP-02 / STRUCT-08] RhSpotLiveMirror.after()/gap() wired + atomic state helper
def test_rh_mr_session_wires_spot_mirror_after_dead_bag_and_gap_and_atomic_write(clean_db, monkeypatch, tmp_path):
    # Static check: no static 'state.tmp' in rh_mr_session.py
    src = Path(inspect.getsourcefile(rh_mr_session)).read_text(encoding="utf-8")
    assert "state.tmp" not in src
    out_file = tmp_path / "rh_mr_state.json"
    rh_mr_session._atomic_write_json(out_file, {"ok": True, "v": 1})
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"ok": True, "v": 1}
    assert list(tmp_path.iterdir()) == [out_file]  # no leftover .tmp files

    # Wire check: RhMrBook.on_minute invokes m_live.after() which closes live_rh_spot dead-bags AND calls gap() on Circuit 6!
    art = {"kind": mr_1h.SNAPSHOT_KIND, "selected": {"strategy": "rsi2_no_trend", "stop_loss_frac": 0.0}}
    snap = {"id": 999, "path": "/tmp/fake.json", "sha256": "0" * 64, "note": {"deployable": True}}
    book = rh_mr_session.RhMrBook(snapshot=snap, artifact=art, live=True)
    book._attached = True

    class FakeEx:
        def __init__(self):
            self.on_done = None
            self.wallet = SimpleNamespace(balance=lambda: WEI, balance_of=lambda t: 0)
        def pending(self): return set()
        def selling(self): return set()
        def drain(self): return []
        def committed_wei(self): return 0
        def submit(self, req): return True

    ex = FakeEx()
    mir = SL.RhSpotLiveMirror(horizon_s=book.hold_s, executor=ex)
    gap_calls = []
    orig_gap = mir.gap

    def spy_gap(conn):
        res = orig_gap(conn)
        gap_calls.append(res)
        return res

    monkeypatch.setattr(mir, "gap", spy_gap)
    monkeypatch.setattr(live_first, "mirror_of", lambda ch: mir if ch == "rh_spot" else None)
    monkeypatch.setattr(live_first, "signing_refused", lambda ch: False)
    monkeypatch.setattr(mr_1h, "can_trade_live", lambda conn: (False, "training wheels", None))
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)

    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    with transaction() as conn:
        # Insert an overdue dead-bag position on live_rh_spot (> hold_s + DEAD_BAG_S = 19h old)
        old_open = now - timedelta(hours=25)
        dead_pid = conn.execute(
            "INSERT INTO positions (book, mint, pool, opened_at, qty, cost_sol, entry_price, status, chain, hold_s) "
            "VALUES ('live_rh_spot', %s, '0xp', %s, 1000, 0.01, 1e-5, 'open', 'rh', %s) RETURNING id",
            (TOK, old_open, book.hold_s),
        ).fetchone()["id"]
        ctx = SimpleNamespace(
            conn=conn, m1=now, m1_epoch=now.timestamp(), t_start=now.timestamp() - 60,
            agg={}, prices={}, resqs={}, fees={},
            last_resq=lambda m: 10.0, mcap=lambda m, p: 100.0, fee=lambda m: 0.0099,
            quote_class=lambda m: "eth", cost_label=lambda m, lbl: "pons",
            high=lambda m: None, lag_s=0.0, trade=True,
        )
        res = book.on_minute(ctx)
        dead_row = conn.execute("SELECT status, forced_exit_kind FROM positions WHERE id = %s", (dead_pid,)).fetchone()
    assert res.get("live_after") is not None
    assert res["live_after"]["dead_bags"] == 1
    assert dead_row["status"] == "closed" and dead_row["forced_exit_kind"] == "dead_bag"
    assert len(gap_calls) == 1

    # Also verify _after_order invokes gap() immediately upon settled exit fill
    gap_calls.clear()
    monkeypatch.setattr(live_first, "may_mark", lambda now=None: False)
    mir._after_order(SE.RhResult(SE.RhRequest(kind="sell", token=TOK, amount_in=100), ok=True))
    assert len(gap_calls) == 1

    # Verify Circuit 6 gap pause ACTUALLY pauses entries_paused when live trails paper_rh_mr by > GAP_MAX
    monkeypatch.setattr(SL, "GAP_TRADES", 2)
    with transaction() as conn:
        for idx in range(2):
            did = conn.execute(
                "INSERT INTO decisions (kind, mint, ts, size_sol) VALUES ('rh_mr_enter', %s, now(), 0.01) RETURNING id",
                (f"0x{idx + 1:040x}",),
            ).fetchone()["id"]
            conn.execute(
                "INSERT INTO positions (book, mint, opened_at, closed_at, entry_decision_id, qty, cost_sol, realized_sol, status, chain) VALUES "
                "('paper_rh_mr', %s, now() - interval '2 hour', now() - interval '1 hour', %s, 100, 0.1, 0.01, 'closed', 'rh'), "
                "('live_rh_spot', %s, now() - interval '2 hour', now() - interval '1 hour', %s, 100, 0.1, -0.01, 'closed', 'rh')",
                (f"0x{idx + 1:040x}", did, f"0x{idx + 1:040x}", did),
            )
        g = mir.gap(conn)
        c6 = rails.load_circuit(conn, RH_SPOT_CIRCUIT)
        c3 = rails.load_circuit(conn, RH_CIRCUIT)
        conn.execute("DELETE FROM decisions WHERE kind = 'rh_mr_enter' AND mint IN (%s, %s)", (f"0x{1:040x}", f"0x{2:040x}"))
    assert g.get("paused") is True and c6.entries_paused is True and c3.entries_paused is False


def test_rh_spot_exec_floor_balance_clamp_and_recover_broadcast_unknown(clean_db, monkeypatch):
    rpc = ExecFakeRpc(ADDR2)
    w = SW.RhSpotWallet(rpc, KEY2, ADDR2)
    real_wait = SW.RhSpotWallet.wait
    monkeypatch.setattr(SW.RhSpotWallet, "wait", lambda self, h, timeout_s=120.0, confirmations=None: real_wait(self, h, min(timeout_s, 0.02), confirmations))

    # 1. Seed a live_rh_spot open position + DB mark; test 100-wei sell rejection & balanceOf clamp
    db_qty = 10 ** 22
    rpc.tokens[TOK] = 8 * 10 ** 21  # 80% on-chain
    with transaction() as conn:
        conn.execute("INSERT INTO rh_minutes (mint, ts, close, buy_eth, sell_eth, resq_eth) VALUES (%s, now(), 1e-5, 1.0, 1.0, 10.0)", (TOK,))
        pid = conn.execute(
            "INSERT INTO positions (book, mint, opened_at, qty, cost_sol, entry_price, status, chain) "
            "VALUES ('live_rh_spot', %s, now(), %s, 0.1, 1e-5, 'open', 'rh') RETURNING id",
            (TOK, db_qty),
        ).fetchone()["id"]

    tamper = [True]
    seen_amt = []

    def spot_planner(account, tin, tout, amount, slip, rpc=None, pool=None):
        seen_amt.append(amount)
        out = 100 if tamper[0] else int(amount * 1e-5)
        mn = EK.min_received(out, slip)
        cd = bytes.fromhex(_kyber_cd(src=TOK, dst=EK.NATIVE, receiver=account, amount=amount, min_ret=mn)[2:])
        to_addr = config.KYBER_ROUTER.lower()
        rpc.ops[cd] = {"tin": TOK, "tout": EK.NATIVE, "amount": amount, "out": out}
        return RR.Plan(
            "atomic_kyber", TOK, EK.NATIVE, amount, out, mn,
            RR.Call(to_addr, cd, 0), approvals=[(TOK, to_addr, amount)],
            build={"amountIn": str(amount), "amountOut": str(out), "routerAddress": to_addr, "transactionValue": "0"},
        )

    ex = SE.RhSpotExecutor(w, planner=spot_planner, start=False, recover=False)
    r_bad = ex.execute(SE.RhRequest(kind="sell", token=TOK, quote_asset=ZERO, amount_in=db_qty, position_id=pid, slippage_bps=300, max_slippage_bps=500))
    assert not r_bad.ok and "independent" in (r_bad.error or "").lower()
    assert seen_amt == [8 * 10 ** 21] and rpc.sent == []

    # 2. Legitimate sell succeeds with clamped balanceOf qty AND resolves even if _receipt_tokens RPC fails
    tamper[0] = False
    orig_rc = rpc.receipt
    fail_after = []

    def fail_diag(h):
        if len(fail_after) >= 1 and rpc.sent and h == rpc.sent[-1].hash:
            raise EvmRpcError("eth_getTransactionReceipt", {"message": "502"})
        if rpc.sent and h == rpc.sent[-1].hash and rpc.sent[-1].tx.to != TOK:
            fail_after.append(h)
        return orig_rc(h)

    monkeypatch.setattr(rpc, "receipt", fail_diag)
    r_ok = ex.execute(SE.RhRequest(kind="sell", token=TOK, quote_asset=ZERO, amount_in=db_qty, position_id=pid, slippage_bps=300, max_slippage_bps=500))
    assert r_ok.ok and seen_amt[-1] == 8 * 10 ** 21
    monkeypatch.setattr(rpc, "receipt", orig_rc)

    # 3. Recover resolves a 'broadcast_unknown' tx via eth_getTransactionReceipt without double-spending
    rpc.send_exc = EvmRpcError("eth_sendRawTransaction", {"message": "ReadTimeout"})
    orig_send_raw = rpc.send_raw
    rpc.send_raw = SkewedRpc.send_raw.__get__(rpc, SkewedRpc)
    with pytest.raises(EW.NoReceipt) as exc_unk:
        w.send(to=DEST, kind="swap")
    unk_hash = exc_unk.value.tx_hash
    # The tx actually mined on-chain despite ReadTimeout!
    rpc.receipts[unk_hash] = {
        "blockNumber": hex(rpc.head - 5), "blockHash": rpc.blocks[rpc.head - 5]["hash"],
        "gasUsed": hex(40_000), "effectiveGasPrice": hex(rpc.base), "status": "0x1", "logs": [],
    }
    rpc.send_exc = None
    rpc.send_raw = orig_send_raw
    rec = ex.recover()
    assert rec["txs"] == 1
    with transaction() as conn:
        st = conn.execute("SELECT status FROM rh_spot_txs WHERE hash = %s", (unk_hash,)).fetchone()["status"]
    assert st == "mined_ok"


def test_elysium_launch_router_onchain_floor_and_withdraw_revert_marks_flow_failed(clean_db, monkeypatch):
    # 1. Elysium Montra pool uses LaunchRouter quoteExactIn as independent output floor!
    rpc = ExecFakeRpc(ADDR1, chain_id=99901)
    rpc.quoter_out = WEI // 2  # LaunchRouter says pool returns 0.5 HYPE
    rpc.tokens[TOK] = 10 ** 22
    w = EW.EvmWallet(ely.ELY_SPEC, rpc, KEY1, ADDR1)
    montra_pool = {"currency0": ZERO, "currency1": TOK, "fee": 0x800000, "tick_spacing": 200, "hooks": config.MONTRA_HOOK.lower()}

    def low_kyber_planner(account, tin, tout, amount, slip, rpc=None, pool=None):
        cd = bytes.fromhex(_kyber_cd(src=TOK, dst=EK.NATIVE, receiver=account, amount=amount, min_ret=95)[2:])
        return ER.Plan(
            "atomic_kyber", TOK, EK.NATIVE, amount, 100, 95,
            ER.Call(config.ELY_KYBER_ROUTER.lower(), cd, 0),
            approvals=[(TOK, config.ELY_KYBER_ROUTER.lower(), amount)],
            build={"amountIn": str(amount), "amountOut": "100", "routerAddress": config.ELY_KYBER_ROUTER.lower(), "transactionValue": "0"},
        )

    ex = EE.EvmExecutor(ely.ELY_SPEC, w, planner=low_kyber_planner, start=False, recover=False)
    res = ex.execute(EE.EvmRequest(kind="sell", token=TOK, quote_asset=ZERO, amount_in=10 ** 22, pool=montra_pool, slippage_bps=300, max_slippage_bps=500))
    assert not res.ok and "launch_router" in (res.error or "") and rpc.sent == []

    # 2. Reverted & deterministically dropped withdrawals mark their pending wallet_flows row 'failed'
    monkeypatch.setattr(config, "RH_FUNDING_ADDRESSES", [DEST])
    monkeypatch.setenv("RH_BOT_PRIVATE_KEY", "0x" + KEY1.hex())
    monkeypatch.setattr(config, "RH_BOT_ADDRESS", ADDR1)
    rpc_rh = ExecFakeRpc(ADDR1, chain_id=4663)
    w_rh = RW.RhWallet(rpc_rh, KEY1, ADDR1)

    # Deterministic drop -> flow transitions pending -> failed
    rpc_rh.send_raw = lambda raw: (_ for _ in ()).throw(EvmRpcError("eth_sendRawTransaction", {"message": "insufficient funds"}))
    with pytest.raises(EW.SendFailed):
        RWD.withdraw(0.1, DEST, w=w_rh)
    with transaction() as conn:
        st_drop = conn.execute("SELECT status FROM rh_wallet_flows WHERE kind = 'withdrawal' ORDER BY id DESC LIMIT 1").fetchone()["status"]
    assert st_drop == "failed"

    # On-chain revert (status 0x0) -> flow transitions pending -> failed (and does not rebase kill switch)
    def send_reverted(raw):
        stx = ET.decode_raw(bytes.fromhex(raw[2:]))
        rpc_rh.receipts[stx.hash] = {
            "blockNumber": hex(rpc_rh.head - 5), "blockHash": rpc_rh.blocks[rpc_rh.head - 5]["hash"],
            "gasUsed": hex(21_000), "effectiveGasPrice": hex(rpc_rh.base), "status": "0x0", "logs": [],
        }
        return stx.hash

    rpc_rh.send_raw = send_reverted
    r_rev = RWD.withdraw(0.1, DEST, w=w_rh)
    assert r_rev["status"] == "reverted"
    with transaction() as conn:
        st_rev = conn.execute("SELECT status FROM rh_wallet_flows WHERE tx_hash = %s", (r_rev["hash"],)).fetchone()["status"]
        n_wd_ev = conn.execute("SELECT count(*) AS n FROM circuit_events WHERE kind = 'withdrawal'").fetchone()["n"]
    assert st_rev == "failed" and n_wd_ev == 0


def test_reconcile_defers_while_withdrawal_pending_across_evm_rh_rh_spot(clean_db):
    """While an outbound withdrawal is still pending/unmined, reconcile() MUST defer instead of booking a fake deposit
    that would later trip the reconcile kill switch when the withdrawal mines."""
    from datetime import timedelta
    from fly_trader.evm import accounting as EA
    from fly_trader.rh import accounting as RA, spot_accounting as RSA

    class _W:
        def __init__(self, bal):
            self._bal = bal
        def balance(self):
            return self._bal
        def balance_of(self, _tok):
            return 0

    t0 = datetime.now(timezone.utc) - timedelta(minutes=5)
    t1 = t0 + timedelta(seconds=30)
    t2 = t1 + timedelta(seconds=30)
    start_bal = 10 * WEI
    wd_amt = 2 * WEI

    with transaction() as conn:
        # 1. RH
        assert RA.reconcile(conn, _W(start_bal), now=t0)["ok"] is True
        conn.execute(
            "INSERT INTO rh_wallet_flows (ts, direction, kind, wei, tx_hash, status, note) "
            "VALUES (%s, 'out', 'withdrawal', %s, %s, 'pending', 'unmined wd')",
            (t1, wd_amt, "0x" + "11" * 32),
        )
        r_rh = RA.reconcile(conn, _W(start_bal), now=t2)
        assert r_rh["ok"] is True and r_rh.get("skipped") == "pending_tx"
        n_fake_rh = conn.execute("SELECT count(*) AS n FROM rh_wallet_flows WHERE note LIKE '%unexplained increase%'").fetchone()["n"]
        assert n_fake_rh == 0

        # 2. RH Spot
        assert RSA.reconcile(conn, _W(start_bal), now=t0)["ok"] is True
        conn.execute(
            "INSERT INTO rh_spot_wallet_flows (ts, direction, kind, wei, tx_hash, status, note) "
            "VALUES (%s, 'out', 'withdrawal', %s, %s, 'pending', 'unmined spot wd')",
            (t1, wd_amt, "0x" + "22" * 32),
        )
        r_spot = RSA.reconcile(conn, _W(start_bal), now=t2)
        assert r_spot["ok"] is True and r_spot.get("skipped") == "pending_tx"
        n_fake_spot = conn.execute("SELECT count(*) AS n FROM rh_spot_wallet_flows WHERE note LIKE '%unexplained increase%'").fetchone()["n"]
        assert n_fake_spot == 0

        # 3. Elysium (generic EVM)
        assert EA.reconcile(conn, ely.ELY_SPEC, _W(start_bal), now=t0)["ok"] is True
        conn.execute(
            "INSERT INTO ely_wallet_flows (ts, direction, kind, wei, tx_hash, status, note) "
            "VALUES (%s, 'out', 'withdrawal', %s, %s, 'pending', 'unmined ely wd')",
            (t1, wd_amt, "0x" + "33" * 32),
        )
        r_ely = EA.reconcile(conn, ely.ELY_SPEC, _W(start_bal), now=t2)
        assert r_ely["ok"] is True and r_ely.get("skipped") == "pending_tx"
        n_fake_ely = conn.execute("SELECT count(*) AS n FROM ely_wallet_flows WHERE note LIKE '%unexplained increase%'").fetchone()["n"]
        assert n_fake_ely == 0

