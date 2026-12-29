"""Audit remediation regression tests for [CRYPTO-01], [CRYPTO-05], and [CRYPTO-07]:

- [CRYPTO-01] Solana Signer Jupiter policy hardening (policy.py, core.py, ledger.py):
  * quoted_out enforcement across all 6 Jupiter v6 swap discriminators
  * strict Borsh parsing for Jupiter v1 routes (zero trailing-byte smuggling) + src/in_mint + set_token_ledger
  * ComputeBudget CU default 7x priority-fee bypass remediation
  * Classic SPL freeze_authority & Token-2022 TLV mint safety + unpriced memecoin bounds in check_value()
  * Atomic SQLite Ledger reservations (PRAGMA busy_timeout=5000, BEGIN IMMEDIATE, reserve/finalize/abort)
  * Single-call atomic simulation for bot accounts + newly opened vault candidates
- [CRYPTO-05] cluster_guard.py genesis check bypass & cache poisoning remediation
- [CRYPTO-07] chain/keys.py create_wallet lock + atomic 0600 write + symlink refusal
"""
from __future__ import annotations

import base64
import os
import stat
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import MessageV0
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import TransferParams, transfer
from solders.transaction import VersionedTransaction

from fly_trader import config
from fly_trader.chain import cluster_guard, keys
from fly_trader.ops import secret_io
from fly_trader.signer import core, policy
from fly_trader.signer.ledger import Ledger
from fly_trader.signer.policy import (
    COMPUTE_BUDGET,
    JUPITER_V6,
    NATIVE_MINT,
    TOKEN,
    TOKEN_2022,
    USDC_MINT,
    PolicyError,
    Snapshot,
)

TRADING = Keypair.from_seed(bytes([31]) * 32)
ME = TRADING.pubkey()
MEME = Keypair.from_seed(bytes([32]) * 32).pubkey()
OTHER = Keypair.from_seed(bytes([33]) * 32).pubkey()
LEDGER_ACC = Keypair.from_seed(bytes([34]) * 32).pubkey()
PROG_AUTH = Keypair.from_seed(bytes([35]) * 32).pubkey()
PROG_SRC = Keypair.from_seed(bytes([36]) * 32).pubkey()
PROG_DST = Keypair.from_seed(bytes([37]) * 32).pubkey()
BH = "11111111111111111111111111111111"


def _token_data(mint: Pubkey, owner: Pubkey, amount: int) -> bytes:
    return bytes(mint) + bytes(owner) + struct.pack("<Q", amount) + bytes(165 - 72)


def _mint_data(decimals: int = 6, *, freeze_tag: int = 0) -> bytes:
    buf = bytearray(82)
    buf[44] = decimals
    buf[45] = 1
    struct.pack_into("<I", buf, 46, freeze_tag)
    if freeze_tag == 1:
        buf[50:82] = bytes(OTHER)
    return bytes(buf)


def _t22_mint_data(extensions: list[tuple[int, bytes]], *, decimals: int = 6, freeze_tag: int = 0) -> bytes:
    buf = bytearray(166)
    buf[:82] = _mint_data(decimals=decimals, freeze_tag=freeze_tag)
    buf[165] = policy.T22_ACCOUNT_TYPE_MINT
    for ext_type, payload in extensions:
        buf += struct.pack("<HH", ext_type, len(payload)) + payload
    return bytes(buf)


def _compile_tx(ixs: list[Instruction], payer: Pubkey = ME) -> str:
    msg = MessageV0.try_compile(payer, ixs, [], Hash.from_string(BH))
    tx = VersionedTransaction.populate(msg, [Signature.default()] * msg.header.num_required_signatures)
    return base64.b64encode(bytes(tx)).decode()


class _FakeRpc:
    def __init__(self, *, meme_owner: Pubkey = TOKEN, meme_data: bytes | None = None, meme_price: float | None = 7.5):
        self.acc: dict[Pubkey, dict] = {
            ME: {"lamports": 3 * 10**9, "owner": policy.SYSTEM, "data": b""},
            NATIVE_MINT: {"lamports": 1_000_000, "owner": TOKEN, "data": _mint_data(9)},
            MEME: {"lamports": 1_461_600, "owner": meme_owner, "data": meme_data if meme_data is not None else _mint_data(6)},
        }
        self.post: dict[Pubkey, dict | None] = {}
        self.sim_calls: list[list[Pubkey]] = []
        self.prices: dict[str, float] = {str(NATIVE_MINT): 150.0}
        if meme_price is not None:
            self.prices[str(MEME)] = meme_price

    def set_buy_post(self, spent: int = 50_005_000, got: int = 1_000_000, out_prog: Pubkey = TOKEN):
        self.post[ME] = {**self.acc[ME], "lamports": self.acc[ME]["lamports"] - spent - 2_039_280}
        dst = policy.ata(ME, MEME, out_prog)
        self.post[dst] = {"lamports": 2_039_280, "owner": out_prog, "data": _token_data(MEME, ME, got)}

    def set_sell_state(self, sell_tokens: int = 1_000_000, sol_received: int = 40_000_000):
        src = policy.ata(ME, MEME, TOKEN)
        self.acc[src] = {"lamports": 2_039_280, "owner": TOKEN, "data": _token_data(MEME, ME, sell_tokens)}
        self.post[ME] = {**self.acc[ME], "lamports": self.acc[ME]["lamports"] + sol_received}
        self.post[src] = {"lamports": 2_039_280, "owner": TOKEN, "data": _token_data(MEME, ME, 0)}

    def account(self, k, commitment="confirmed"):
        return self.acc.get(k)

    def accounts(self, keys, commitment="confirmed"):
        return [self.acc.get(k) for k in keys]

    def token_accounts(self, owner, program):
        return [k for k, a in self.acc.items()
                if a["owner"] == program and len(a["data"]) >= 165 and bytes(a["data"][32:64]) == bytes(owner)]

    def blockhash(self):
        return BH, 150

    def simulate(self, tx, addresses):
        self.sim_calls.append(list(addresses))
        out = []
        for a in addresses:
            v = self.post[a] if a in self.post else self.acc.get(a)
            out.append(None if v is None else {
                "lamports": v["lamports"],
                "owner": str(v["owner"]),
                "data": [base64.b64encode(v["data"]).decode(), "base64"],
            })
        return {"err": None, "logs": [], "accounts": out}

    def usd_prices(self, mints):
        return {m: self.prices[m] for m in mints if m in self.prices}


def _signer(rpc: _FakeRpc, ledger: Ledger | None = None, **cfg) -> core.Signer:
    return core.Signer(TRADING, rpc, core.SignerConfig(**cfg), ledger or Ledger())


def _jup_ix_for_variant(
    variant: str,
    *,
    in_mint: Pubkey = NATIVE_MINT,
    out_mint: Pubkey = MEME,
    in_prog: Pubkey = TOKEN,
    out_prog: Pubkey = TOKEN,
    in_amount: int = 50_000_000,
    quoted_out: int = 1_000_000,
    slip_bps: int = 300,
    plat_bps: int = 10,
    trailing: bytes = b"",
    swap_step_bytes: bytes | None = None,
    src_override: Pubkey | None = None,
    ledger_acc: Pubkey = LEDGER_ACC,
    extra_accounts: list[AccountMeta] | None = None,
) -> list[Instruction]:
    src = src_override or policy.ata(ME, in_mint, in_prog)
    dst = policy.ata(ME, out_mint, out_prog)
    step = swap_step_bytes if swap_step_bytes is not None else (b"\x07\x64\x00\x01")  # Raydium(7), 100%, 0->1

    if variant == "route_v2":
        data = (policy.JUP_DISC_ROUTE_V2
                + struct.pack("<QQHHHI", in_amount, quoted_out, slip_bps, plat_bps, 0, 1)
                + b"\x11\x01\x10\x27\x00\x01" + trailing)
        accs = [
            AccountMeta(ME, True, True),
            AccountMeta(src, False, True),
            AccountMeta(dst, False, True),
            AccountMeta(in_mint, False, False),
            AccountMeta(out_mint, False, False),
            AccountMeta(in_prog, False, False),
            AccountMeta(out_prog, False, False),
            *(extra_accounts or []),
        ]
        return [Instruction(JUPITER_V6, data, accs)]

    if variant == "shared_accounts_route_v2":
        data = (policy.JUP_DISC_SHARED_ROUTE_V2
                + struct.pack("<BQQHHHI", 1, in_amount, quoted_out, slip_bps, plat_bps, 0, 1)
                + b"\x11\x01\x10\x27\x00\x01" + trailing)
        accs = [
            AccountMeta(PROG_AUTH, False, False),
            AccountMeta(ME, True, True),
            AccountMeta(src, False, True),
            AccountMeta(PROG_SRC, False, True),
            AccountMeta(PROG_DST, False, True),
            AccountMeta(dst, False, True),
            AccountMeta(in_mint, False, False),
            AccountMeta(out_mint, False, False),
            AccountMeta(in_prog, False, False),
            AccountMeta(out_prog, False, False),
            *(extra_accounts or []),
        ]
        return [Instruction(JUPITER_V6, data, accs)]

    if variant == "route":
        data = (policy.JUP_DISC_ROUTE
                + struct.pack("<I", 1) + step
                + struct.pack("<QQHB", in_amount, quoted_out, slip_bps, plat_bps)
                + trailing)
        accs = [
            AccountMeta(out_prog, False, False),
            AccountMeta(ME, True, True),
            AccountMeta(src, False, True),
            AccountMeta(dst, False, True),
            AccountMeta(JUPITER_V6, False, False),
            AccountMeta(out_mint, False, False),
            *(extra_accounts or []),
        ]
        return [Instruction(JUPITER_V6, data, accs)]

    if variant == "shared_accounts_route":
        data = (policy.JUP_DISC_SHARED_ROUTE
                + struct.pack("<BI", 1, 1) + step
                + struct.pack("<QQHB", in_amount, quoted_out, slip_bps, plat_bps)
                + trailing)
        accs = [
            AccountMeta(out_prog, False, False),
            AccountMeta(PROG_AUTH, False, False),
            AccountMeta(ME, True, True),
            AccountMeta(src, False, True),
            AccountMeta(PROG_SRC, False, True),
            AccountMeta(PROG_DST, False, True),
            AccountMeta(dst, False, True),
            AccountMeta(in_mint, False, False),
            AccountMeta(out_mint, False, False),
            *(extra_accounts or []),
        ]
        return [Instruction(JUPITER_V6, data, accs)]

    if variant == "route_with_token_ledger":
        set_ledger = Instruction(
            JUPITER_V6,
            policy.JUP_DISC_SET_TOKEN_LEDGER,
            [AccountMeta(ledger_acc, False, True), AccountMeta(src, False, False)],
        )
        data = (policy.JUP_DISC_ROUTE_LEDGER
                + struct.pack("<I", 1) + step
                + struct.pack("<QHB", quoted_out, slip_bps, plat_bps)
                + trailing)
        accs = [
            AccountMeta(out_prog, False, False),
            AccountMeta(ME, True, True),
            AccountMeta(src, False, True),
            AccountMeta(dst, False, True),
            AccountMeta(JUPITER_V6, False, False),
            AccountMeta(out_mint, False, False),
            AccountMeta(JUPITER_V6, False, False),  # optional platform_fee_account
            AccountMeta(ledger_acc, False, False),
            *(extra_accounts or []),
        ]
        return [set_ledger, Instruction(JUPITER_V6, data, accs)]

    if variant == "shared_accounts_route_with_token_ledger":
        set_ledger = Instruction(
            JUPITER_V6,
            policy.JUP_DISC_SET_TOKEN_LEDGER,
            [AccountMeta(ledger_acc, False, True), AccountMeta(src, False, False)],
        )
        data = (policy.JUP_DISC_SHARED_ROUTE_LEDGER
                + struct.pack("<BI", 1, 1) + step
                + struct.pack("<QHB", quoted_out, slip_bps, plat_bps)
                + trailing)
        accs = [
            AccountMeta(out_prog, False, False),
            AccountMeta(PROG_AUTH, False, False),
            AccountMeta(ME, True, True),
            AccountMeta(src, False, True),
            AccountMeta(PROG_SRC, False, True),
            AccountMeta(PROG_DST, False, True),
            AccountMeta(dst, False, True),
            AccountMeta(in_mint, False, False),
            AccountMeta(out_mint, False, False),
            AccountMeta(JUPITER_V6, False, False),  # optional platform_fee_account
            AccountMeta(JUPITER_V6, False, False),  # optional token_2022_program
            AccountMeta(ledger_acc, False, False),
            *(extra_accounts or []),
        ]
        return [set_ledger, Instruction(JUPITER_V6, data, accs)]

    raise ValueError(variant)


def _swap_tx_for_variant(variant: str, *, include_cu_limit: bool = True, cu_price: int = 1000,
                         extra_ixs: list[Instruction] | None = None, **kw) -> str:
    wsol = policy.ata(ME, NATIVE_MINT)
    ixs: list[Instruction] = []
    if include_cu_limit:
        ixs.append(Instruction(COMPUTE_BUDGET, bytes([2]) + struct.pack("<I", 300_000), []))
    ixs.append(Instruction(COMPUTE_BUDGET, bytes([3]) + struct.pack("<Q", cu_price), []))
    if kw.get("in_mint", NATIVE_MINT) == NATIVE_MINT:
        ixs.append(transfer(TransferParams(from_pubkey=ME, to_pubkey=wsol, lamports=kw.get("in_amount", 50_000_000))))
        ixs.append(Instruction(TOKEN, bytes([17]), [AccountMeta(wsol, False, True)]))
    ixs.extend(_jup_ix_for_variant(variant, **kw))
    ixs.append(Instruction(TOKEN, bytes([9]), [AccountMeta(wsol, False, True), AccountMeta(ME, False, True), AccountMeta(ME, True, False)]))
    if extra_ixs:
        ixs.extend(extra_ixs)
    return _compile_tx(ixs)


ALL_6_VARIANTS = (
    "route_v2",
    "shared_accounts_route_v2",
    "route",
    "shared_accounts_route",
    "route_with_token_ledger",
    "shared_accounts_route_with_token_ledger",
)


# =====================================================================
# 1a. [CRYPTO-01] quoted_out enforcement across ALL 6 Jupiter variants
# =====================================================================
@pytest.mark.parametrize("variant", ALL_6_VARIANTS)
def test_crypto01_quoted_out_enforced_all_6_discriminators(variant):
    # Inverted Suite 1 test: quoted_out=1 must be REJECTED (prevents MEV sandwich drain to 1 raw unit)
    rpc = _FakeRpc()
    rpc.set_buy_post(spent=50_005_000, got=1_000_000)
    tx_bad_one = _swap_tx_for_variant(variant, quoted_out=1, slip_bps=300)
    with pytest.raises(PolicyError, match="quoted_out"):
        _signer(rpc).sign_swap(tx_bad_one, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)

    # quoted_out=0 is rejected statically before simulation
    tx_zero = _swap_tx_for_variant(variant, quoted_out=0, slip_bps=300)
    with pytest.raises(PolicyError, match="quoted_out"):
        _signer(rpc).sign_swap(tx_zero, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)

    # Boundary (HIGH-01, no double-compounding): sim_out=1_000_000, cap_slip=500 -> min_sim_floor=950_000.
    # With slip_bps=300, onchain_min=(quoted_out*9700)//10_000: 970_000 (onchain_min=940_900) and 979_381 (949_999) fail;
    # 979_382 (onchain_min=950_000 >= 950_000 and >= min_out=900_000) passes.
    tx_compounded = _swap_tx_for_variant(variant, quoted_out=970_000, slip_bps=300)
    with pytest.raises(PolicyError, match="quoted_out"):
        _signer(rpc, max_slippage_bps=500).sign_swap(tx_compounded, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)

    tx_below = _swap_tx_for_variant(variant, quoted_out=979_381, slip_bps=300)
    with pytest.raises(PolicyError, match="quoted_out"):
        _signer(rpc, max_slippage_bps=500).sign_swap(tx_below, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)

    tx_ok = _swap_tx_for_variant(variant, quoted_out=979_382, slip_bps=300)
    out = _signer(rpc, max_slippage_bps=500).sign_swap(tx_ok, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    assert out["signature"] and out["simulated"]["token"] == 1_000_000


def test_crypto01_quoted_out_enforced_on_sells_and_rejects_duplicate_jup_swaps():
    rpc = _FakeRpc()
    rpc.set_sell_state(sell_tokens=1_000_000, sol_received=40_000_000)
    # Sell with quoted_out=1 (against simulated SOL output 40M lamports) must be rejected
    tx_bad_sell = _swap_tx_for_variant(
        "route_v2", in_mint=MEME, out_mint=NATIVE_MINT, in_amount=1_000_000, quoted_out=1, slip_bps=300,
    )
    with pytest.raises(PolicyError, match="quoted_out"):
        _signer(rpc).sign_swap(tx_bad_sell, str(MEME), str(NATIVE_MINT), 1_000_000, 38_000_000)

    # Valid sell quoted_out passes
    tx_ok_sell = _swap_tx_for_variant(
        "route_v2", in_mint=MEME, out_mint=NATIVE_MINT, in_amount=1_000_000, quoted_out=39_500_000, slip_bps=300,
    )
    out = _signer(rpc).sign_swap(tx_ok_sell, str(MEME), str(NATIVE_MINT), 1_000_000, 38_000_000)
    assert out["simulated"]["sol"] == 40_000_000

    # Two Jupiter swap instructions in one transaction must be rejected
    rpc2 = _FakeRpc()
    rpc2.set_buy_post()
    second_swap = _jup_ix_for_variant("route_v2", quoted_out=1)
    tx_double = _swap_tx_for_variant("route_v2", quoted_out=1_000_000, extra_ixs=second_swap)
    with pytest.raises(PolicyError, match="at most one Jupiter"):
        _signer(rpc2).sign_swap(tx_double, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)


# =====================================================================
# 1b. [CRYPTO-01] Jupiter v1 trailing-byte smuggling + src/in_mint + token ledger
# =====================================================================
@pytest.mark.parametrize("variant", ("route", "shared_accounts_route"))
def test_crypto01_v1_trailing_byte_smuggling_rejected(variant):
    # Inverted Suite 1 test: real Borsh payload has malicious quoted_out=1, slip=10000, plat=255,
    # followed by 19 forged trailing bytes with innocent (50_000_000, 1_000_000, 100, 0).
    forged_tail = struct.pack("<QQHB", 50_000_000, 1_000_000, 100, 0)
    tx_smuggled = _swap_tx_for_variant(
        variant, in_amount=50_000_000, quoted_out=1, slip_bps=10_000, plat_bps=255, trailing=forged_tail,
    )
    vt = VersionedTransaction.from_bytes(base64.b64decode(tx_smuggled))
    with pytest.raises(PolicyError, match="trailing byte"):
        policy.check_swap_static(vt, ME, lambda k: [], 5_000_000, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000)

    # Even 1 extra trailing byte on an otherwise valid v1 instruction is refused
    tx_1b = _swap_tx_for_variant(variant, quoted_out=1_000_000, slip_bps=300, plat_bps=10, trailing=b"\x00")
    vt_1b = VersionedTransaction.from_bytes(base64.b64decode(tx_1b))
    with pytest.raises(PolicyError, match="trailing byte"):
        policy.check_swap_static(vt_1b, ME, lambda k: [], 5_000_000, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000)

    # Unknown v1 Swap enum variant fails closed
    tx_unk = _swap_tx_for_variant(variant, swap_step_bytes=b"\xfe\x64\x00\x01")
    vt_unk = VersionedTransaction.from_bytes(base64.b64decode(tx_unk))
    with pytest.raises(PolicyError, match="unsupported Jupiter v1 Swap"):
        policy.check_swap_static(vt_unk, ME, lambda k: [], 5_000_000, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000)

    # Variable-length WhirlpoolSwapV2 (tag 47) with Some(RemainingAccountsInfo) decodes cleanly at exact length
    whirlpool_v2_step = b"\x2f\x01\x01" + struct.pack("<I", 2) + b"\x00\x03\x01\x02" + b"\x64\x00\x01"
    tx_wp2 = _swap_tx_for_variant(variant, swap_step_bytes=whirlpool_v2_step)
    vt_wp2 = VersionedTransaction.from_bytes(base64.b64decode(tx_wp2))
    chk = policy.check_swap_static(vt_wp2, ME, lambda k: [], 5_000_000, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000)
    assert chk.quoted_out == 1_000_000


@pytest.mark.parametrize("variant", ("route", "shared_accounts_route"))
def test_crypto01_v1_validates_source_account(variant):
    # Wrong source token account (not trading wallet's ATA for in_mint) must be rejected
    bad_src = policy.ata(OTHER, NATIVE_MINT)
    tx_bad_src = _swap_tx_for_variant(variant, src_override=bad_src)
    vt = VersionedTransaction.from_bytes(base64.b64decode(tx_bad_src))
    with pytest.raises(PolicyError, match="source is not the trading wallet"):
        policy.check_swap_static(vt, ME, lambda k: [], 5_000_000, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000)


@pytest.mark.parametrize("variant", ("route_with_token_ledger", "shared_accounts_route_with_token_ledger"))
def test_crypto01_token_ledger_requires_matching_preceding_set_token_ledger_and_sim_delta(variant):
    wsol = policy.ata(ME, NATIVE_MINT)
    set_ix, swap_ix = _jup_ix_for_variant(variant)

    # 1. Missing set_token_ledger -> rejected
    tx_no_set = _compile_tx([swap_ix])
    with pytest.raises(PolicyError, match="preceding set_token_ledger"):
        policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_no_set)), ME, lambda k: [], 5_000_000,
                                 in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000)

    # 2. set_token_ledger AFTER swap -> rejected
    tx_after = _compile_tx([swap_ix, set_ix])
    with pytest.raises(PolicyError, match="preceding set_token_ledger"):
        policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_after)), ME, lambda k: [], 5_000_000,
                                 in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000)

    # 3. set_token_ledger referencing a DIFFERENT ledger account -> rejected
    wrong_ledger = Keypair.from_seed(bytes([99]) * 32).pubkey()
    bad_set = Instruction(JUPITER_V6, policy.JUP_DISC_SET_TOKEN_LEDGER,
                          [AccountMeta(wrong_ledger, False, True), AccountMeta(wsol, False, False)])
    tx_mismatch = _compile_tx([bad_set, swap_ix])
    with pytest.raises(PolicyError, match="preceding set_token_ledger"):
        policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_mismatch)), ME, lambda k: [], 5_000_000,
                                 in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000)

    # 4. Simulated overspend on token-ledger buy -> rejected in check_swap_effects
    rpc = _FakeRpc()
    rpc.set_buy_post(spent=80_000_000, got=1_000_000)
    tx_valid = _swap_tx_for_variant(variant)
    with pytest.raises(PolicyError, match="spends"):
        _signer(rpc).sign_swap(tx_valid, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)

    # 5. Simulated underspend (< in_amount) on token-ledger buy -> rejected in check_swap_effects
    rpc_under = _FakeRpc()
    rpc_under.set_buy_post(spent=10_000_000, got=1_000_000)
    with pytest.raises(PolicyError, match="token-ledger buy spends"):
        _signer(rpc_under).sign_swap(tx_valid, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)


# =====================================================================
# 1c. [CRYPTO-01] ComputeBudget CU default 7x priority-fee bypass
# =====================================================================
def test_crypto01_compute_budget_7x_default_cu_bypass_rejected():
    # Inverted Suite 1 test: omit SetComputeUnitLimit with 7 non-ComputeBudget instructions.
    # cu_price=25_000_000 micro-lamports/CU: naive 200k CU -> 5_000_000 (passes cap),
    # real Solana default min(1_400_000, 200_000 * 7) = 1_400_000 CU -> 35_000_000 (7x cap -> REJECTED!).
    wsol = policy.ata(ME, NATIVE_MINT)
    extra_syncs = [Instruction(TOKEN, bytes([17]), [AccountMeta(wsol, False, True)]) for _ in range(3)]
    # Total non-CB instructions: System transfer (1) + SyncNative (1) + Jupiter (1) + Close (1) + 3 SyncNative = 7
    tx_7x = _swap_tx_for_variant("route_v2", include_cu_limit=False, cu_price=25_000_000, extra_ixs=extra_syncs)
    vt_7x = VersionedTransaction.from_bytes(base64.b64decode(tx_7x))
    with pytest.raises(PolicyError, match="priority fee 35000000"):
        policy.check_swap_static(vt_7x, ME, lambda k: [], 5_000_000)

    # With 4 non-CB instructions (default wrap + sync + jup + close) -> 800_000 CUs
    # At cu_price=6_250_000 -> 800_000 * 6_250_000 / 1e6 = 5_000_000 (exact cap passes)
    tx_4_ok = _swap_tx_for_variant("route_v2", include_cu_limit=False, cu_price=6_250_000)
    chk = policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_4_ok)), ME, lambda k: [], 5_000_000)
    assert chk.priority_lamports == 5_000_000

    # At cu_price=6_250_001 -> ceiling rounds up to 5_000_001 -> REJECTED!
    tx_4_over = _swap_tx_for_variant("route_v2", include_cu_limit=False, cu_price=6_250_001)
    with pytest.raises(PolicyError, match="priority fee"):
        policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_4_over)), ME, lambda k: [], 5_000_000)

    # Duplicate SetComputeUnitLimit rejected
    dup_cu = [Instruction(COMPUTE_BUDGET, bytes([2]) + struct.pack("<I", 200_000), [])]
    tx_dup = _swap_tx_for_variant("route_v2", include_cu_limit=True, extra_ixs=dup_cu)
    with pytest.raises(PolicyError, match="duplicate SetComputeUnitLimit"):
        policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_dup)), ME, lambda k: [], 5_000_000)


# =====================================================================
# 1d. [CRYPTO-01] SPL & Token-2022 mint safety + unpriced memecoin bounds
# =====================================================================
def test_crypto01_spl_freeze_authority_and_token2022_extensions_rejected():
    # Classic SPL mint with active freeze_authority (COption tag == 1) -> REJECTED on buy
    rpc_freeze = _FakeRpc(meme_owner=TOKEN, meme_data=_mint_data(6, freeze_tag=1))
    rpc_freeze.set_buy_post()
    with pytest.raises(PolicyError, match="freeze_authority"):
        _signer(rpc_freeze).sign_swap(_swap_tx_for_variant("route_v2"), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)

    # Also enforced directly inside check_swap_effects when out_mint_account is supplied
    pre = Snapshot(10**9, {})
    post = Snapshot(10**9 - 50_005_000 - 2_039_280, {policy.ata(ME, MEME): (MEME, 1_000_000, 2_039_280)})
    with pytest.raises(PolicyError, match="freeze_authority"):
        policy.check_swap_effects(
            pre, post, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=900_000, slack_lamports=20_000,
            out_mint_account={"owner": TOKEN, "data": _mint_data(6, freeze_tag=1)},
        )

    # ESTABLISHED_MINTS (e.g. USDC) with freeze_authority are still allowed
    policy.check_mint_safety(USDC_MINT, TOKEN, _mint_data(6, freeze_tag=1))

    # Token-2022 unsafe extensions: NonTransferable (9), PermanentDelegate (12), TransferHook (14),
    # DefaultAccountState::Frozen (6), Pausable (26), high/mutable TransferFeeConfig (1), unknown (35, 36)
    high_fee_cfg = bytearray(108)
    struct.pack_into("<H", high_fee_cfg, 88, 600)   # 6% > max_slippage_bps / max_transfer_fee_bps
    struct.pack_into("<H", high_fee_cfg, 106, 600)
    unsafe_cases = [
        ("NonTransferable", [(policy.T22_EXT_NON_TRANSFERABLE, b"")], "NonTransferable"),
        ("PermanentDelegate", [(policy.T22_EXT_PERMANENT_DELEGATE, bytes(OTHER))], "PermanentDelegate"),
        ("TransferHook", [(policy.T22_EXT_TRANSFER_HOOK, bytes(OTHER) + bytes(OTHER))], "TransferHook"),
        ("FrozenDefault", [(policy.T22_EXT_DEFAULT_ACCOUNT_STATE, bytes([2]))], "DefaultAccountState"),
        ("Pausable", [(policy.T22_EXT_PAUSABLE, bytes(OTHER) + bytes([0]))], "Pausable"),
        ("HighTransferFee", [(policy.T22_EXT_TRANSFER_FEE_CONFIG, bytes(high_fee_cfg))], "transfer fee"),
        ("UnknownExt35", [(35, bytes(32))], "unsupported or unsafe TLV extension 35"),
        ("UnknownExt36", [(36, bytes(32))], "unsupported or unsafe TLV extension 36"),
    ]
    for _label, exts, err_pat in unsafe_cases:
        t22_data = _t22_mint_data(exts)
        rpc_t22 = _FakeRpc(meme_owner=TOKEN_2022, meme_data=t22_data)
        rpc_t22.set_buy_post(out_prog=TOKEN_2022)
        tx_t22 = _swap_tx_for_variant("route_v2", out_prog=TOKEN_2022)
        with pytest.raises(PolicyError, match=err_pat):
            _signer(rpc_t22).sign_swap(tx_t22, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)

    # Benign Token-2022 mint (MetadataPointer=18 + TokenMetadata=19, no freeze_authority) PASSES
    benign_t22 = _t22_mint_data([(policy.T22_EXT_METADATA_POINTER, bytes(64)), (policy.T22_EXT_TOKEN_METADATA, b"\x00" * 16)])
    rpc_ok = _FakeRpc(meme_owner=TOKEN_2022, meme_data=benign_t22)
    rpc_ok.set_buy_post(out_prog=TOKEN_2022)
    out = _signer(rpc_ok).sign_swap(_swap_tx_for_variant("route_v2", out_prog=TOKEN_2022), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    assert out["signature"]


def test_crypto01_check_value_enforces_bounds_on_unpriced_memecoins():
    # Unpriced buy exceeding max_buy_lamports -> REJECTED (never silently skipped!)
    with pytest.raises(PolicyError, match="max_buy_lamports"):
        policy.check_value("buy", -2_000_000_000, 1_000_000, 6, None, 150.0, 0.6,
                           max_buy_lamports=1_000_000_000, in_lamports=2_000_000_000)
    # Unpriced buy with sim_out == 0 -> REJECTED
    with pytest.raises(PolicyError, match="simulated output must be positive"):
        policy.check_value("buy", -50_000_000, 0, 6, None, 150.0, 0.6,
                           max_buy_lamports=1_000_000_000, in_lamports=50_000_000)
    # Unpriced sell with sim_sol_out <= 0 -> REJECTED
    with pytest.raises(PolicyError, match="simulated SOL output must be positive"):
        policy.check_value("sell", 0, 1_000_000, 6, None, 150.0, 0.6)
    with pytest.raises(PolicyError, match="simulated SOL output must be positive"):
        policy.check_value("sell", -100, 1_000_000, 6, None, 150.0, 0.6)
    # Valid unpriced buy/sell within bounds return None cleanly
    assert policy.check_value("buy", -50_000_000, 1_000_000, 6, None, 150.0, 0.6,
                              max_buy_lamports=1_000_000_000, in_lamports=50_000_000) is None
    assert policy.check_value("sell", 40_000_000, 1_000_000, 6, None, 150.0, 0.6) is None


# =====================================================================
# 1e. [CRYPTO-01] Atomic SQLite Ledger reservation (no multi-process TOCTOU)
# =====================================================================
def test_crypto01_ledger_atomic_reservation_blocks_concurrent_toctou(tmp_path):
    db_path = tmp_path / "ledger.sqlite"
    l0 = Ledger(db_path)
    assert l0.db.isolation_level is None
    assert l0.db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    l0.close()

    # 8 concurrent connections racing on daily_buy_lamports=100M with 60M buys: ONLY ONE may reserve!
    barrier = threading.Barrier(8)

    def _attempt(i: int):
        led = Ledger(db_path)
        try:
            barrier.wait(timeout=5.0)
            return led.reserve("buy", 60_000_000, max_per_min=100, max_daily_lamports=100_000_000, ttl_s=30.0)
        except PolicyError as e:
            return e.code
        finally:
            led.close()

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_attempt, range(8)))

    ok_ids = [r for r in results if isinstance(r, int)]
    caps = [r for r in results if r == "cap"]
    assert len(ok_ids) == 1 and len(caps) == 7

    # Aborting releases capacity immediately; finalizing records swap and appears in swaps_since
    led = Ledger(db_path)
    try:
        led.abort(ok_ids[0])
        assert led.swaps_since(0.0) == []
        res2 = led.reserve("buy", 60_000_000, max_per_min=100, max_daily_lamports=100_000_000, ttl_s=0.05)
        # Stale reservation expires after ttl_s and frees cap
        import time
        time.sleep(0.08)
        res3 = led.reserve("buy", 60_000_000, max_per_min=100, max_daily_lamports=100_000_000, ttl_s=30.0)
        assert res3 > res2
        led.finalize(res3, "sig-finalized", sol_spent=60_005_000)
        rows = led.swaps_since(0.0)
        assert len(rows) == 1 and rows[0]["signature"] == "sig-finalized"
    finally:
        led.close()

    # Signer aborts its reservation when simulation/policy fails so failed attempts do not leak cap
    rpc_fail = _FakeRpc()
    rpc_fail.set_buy_post(spent=50_005_000, got=1)  # below min_out -> fails in check_swap_effects
    led_s = Ledger(tmp_path / "signer_abort.sqlite")
    try:
        s = _signer(rpc_fail, ledger=led_s, daily_buy_lamports=60_000_000)
        with pytest.raises(PolicyError, match="below the minimum"):
            s.sign_swap(_swap_tx_for_variant("route_v2"), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
        # Reservation was aborted -> a valid buy immediately succeeds within the 60M daily cap
        rpc_fail.set_buy_post(spent=50_005_000, got=1_000_000)
        out = s.sign_swap(_swap_tx_for_variant("route_v2"), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
        assert out["signature"]
    finally:
        led_s.close()


# =====================================================================
# 1f. [CRYPTO-01] Single-call atomic simulation
# =====================================================================
def test_crypto01_single_call_atomic_simulation_with_many_wallet_and_pool_accounts():
    rpc = _FakeRpc()
    rpc.set_buy_post(spent=50_005_000 + 1_488_440, got=1_000_000)

    # Wallet holds 25 unrelated dust token accounts (not writable in this tx)
    for i in range(25):
        m = Keypair.from_seed(bytes([60 + i]) * 32).pubkey()
        a = policy.ata(ME, m)
        rpc.acc[a] = {"lamports": 2_039_280, "owner": TOKEN, "data": _token_data(m, ME, 100)}

    # Route touches 25 existing writable pool accounts + 1 newly opened fee vault
    existing_pools = [Keypair.from_seed(bytes([100 + i]) * 32).pubkey() for i in range(25)]
    for p in existing_pools:
        rpc.acc[p] = {"lamports": 5_000_000, "owner": JUPITER_V6, "data": b"\x01" * 64}
    new_vault = Keypair.from_seed(bytes([180]) * 32).pubkey()
    vault_owner = Pubkey.find_program_address([b"fee_vault"], JUPITER_V6)[0]
    rpc.post[new_vault] = {"lamports": 1_488_440, "owner": TOKEN, "data": _token_data(NATIVE_MINT, vault_owner, 0)}

    extra_metas = [AccountMeta(p, False, True) for p in existing_pools] + [AccountMeta(new_vault, False, True)]
    tx = _swap_tx_for_variant("route_v2", extra_accounts=extra_metas)
    out = _signer(rpc).sign_swap(tx, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    assert out["signature"] and out["vault_rent"] == 1_488_440
    # Strictly ONE atomic simulateTransaction call with <= 10 accounts (zero multi-slot chunking!)
    assert len(rpc.sim_calls) == 1
    assert len(rpc.sim_calls[0]) <= 10

    # If a malicious tx marks another existing bot holding writable and drains it, it IS caught!
    victim_mint = Keypair.from_seed(bytes([60]) * 32).pubkey()
    victim_ata = policy.ata(ME, victim_mint)
    rpc.post[victim_ata] = {"lamports": 2_039_280, "owner": TOKEN, "data": _token_data(victim_mint, ME, 0)}
    tx_drain = _swap_tx_for_variant("route_v2", extra_accounts=[AccountMeta(victim_ata, False, True)])
    with pytest.raises(PolicyError, match="reduce another holding"):
        _signer(rpc).sign_swap(tx_drain, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)


# =====================================================================
# 2. [CRYPTO-05] cluster_guard.py genesis bypass & cache poisoning
# =====================================================================
def _clear_rpc_config(monkeypatch):
    cluster_guard.clear_genesis_cache()
    monkeypatch.setattr(config, "SOLANA_CLUSTER", "mainnet-beta")
    monkeypatch.setattr(config, "LIVE_ENABLED", True)
    monkeypatch.setattr(config, "live_prerequisites_missing", lambda: [])
    monkeypatch.setattr(config, "SOLANA_RPC_URL", None, raising=False)
    monkeypatch.setattr(config, "SOLANA_TX_RPC_URL", None, raising=False)
    monkeypatch.setattr(config, "SIGNER_RPC_URL", None)
    monkeypatch.setattr(config, "HELIUS_API_KEY", None)
    monkeypatch.setattr(config, "SOLANA_RPC_FALLBACK_URLS", [])
    monkeypatch.setattr(config, "SIGNER_RPC_FALLBACK_URLS", [])


def test_crypto05_empty_rpc_urls_fails_closed(monkeypatch):
    _clear_rpc_config(monkeypatch)
    with pytest.raises(RuntimeError, match="no Solana RPC URLs"):
        cluster_guard._effective_rpc_urls()
    with pytest.raises(cluster_guard.SigningRefused, match="no Solana RPC URLs"):
        cluster_guard.assert_signing_allowed()
    assert cluster_guard.signing_allowed() is False
    monkeypatch.setattr(config, "FUNDING_ADDRESSES", [str(OTHER)])
    with pytest.raises(cluster_guard.SigningRefused, match="no Solana RPC URLs"):
        cluster_guard.assert_withdraw_allowed(str(OTHER))


def test_crypto05_default_helius_probes_genesis_instead_of_zero_rpc_bypass(monkeypatch):
    _clear_rpc_config(monkeypatch)
    monkeypatch.setattr(config, "HELIUS_API_KEY", "test-helius-key")
    probed: list[str] = []

    class _StubRpc:
        def __init__(self, url: str):
            self._url = url

        def call(self, method: str, params=None):
            assert method == "getGenesisHash"
            probed.append(self._url)
            return cluster_guard.MAINNET_GENESIS_HASH

    monkeypatch.setattr("fly_trader.chain.rpc.HttpSolanaRpc", _StubRpc)
    urls = cluster_guard._effective_rpc_urls()
    assert urls == ["https://mainnet.helius-rpc.com/?api-key=test-helius-key"]
    cluster_guard.assert_signing_allowed()
    assert probed == ["https://mainnet.helius-rpc.com/?api-key=test-helius-key"]
    cluster_guard.clear_genesis_cache()


def test_crypto05_devnet_tx_url_cannot_be_poisoned_by_mainnet_rpc_client(monkeypatch):
    # Inverted Suite 1 test: SOLANA_RPC_URL=mainnet, SOLANA_TX_RPC_URL=devnet, SIGNER_RPC_URL=mainnet.
    # Passing a mainnet rpc client into assert_signing_allowed(rpc=mainnet_rpc) MUST probe devnet
    # independently, reject it, and NEVER cache MAINNET_GENESIS_HASH under the devnet URL!
    _clear_rpc_config(monkeypatch)
    mainnet_url = "https://mainnet-rpc.example.invalid"
    devnet_url = "https://devnet-tx.example.invalid"
    signer_url = "https://signer-rpc.example.invalid"
    monkeypatch.setattr(config, "SOLANA_RPC_URL", mainnet_url, raising=False)
    monkeypatch.setattr(config, "SOLANA_TX_RPC_URL", devnet_url, raising=False)
    monkeypatch.setattr(config, "SIGNER_RPC_URL", signer_url)

    probed_urls: list[str] = []

    class _UrlAwareRpc:
        def __init__(self, url: str):
            self._url = url

        def call(self, method: str, params=None):
            assert method == "getGenesisHash"
            probed_urls.append(self._url)
            if "devnet" in self._url:
                return cluster_guard.DEVNET_GENESIS_HASH
            return cluster_guard.MAINNET_GENESIS_HASH

    monkeypatch.setattr("fly_trader.chain.rpc.HttpSolanaRpc", _UrlAwareRpc)

    # Case A: rpc client bound to mainnet_url
    mainnet_client = _UrlAwareRpc(mainnet_url)
    with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
        cluster_guard.assert_signing_allowed(rpc=mainnet_client)
    assert devnet_url in probed_urls
    assert cluster_guard._normalize_url(devnet_url) not in cluster_guard._GENESIS_CACHE

    # Case B: unbound fake rpc client (no .url attribute) with multiple configured URLs
    cluster_guard.clear_genesis_cache()
    probed_urls.clear()

    class _UnboundMainnetRpc:
        def call(self, method: str, params=None):
            return cluster_guard.MAINNET_GENESIS_HASH

    with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
        cluster_guard.assert_signing_allowed(rpc=_UnboundMainnetRpc())
    assert devnet_url in probed_urls
    assert cluster_guard._normalize_url(devnet_url) not in cluster_guard._GENESIS_CACHE

    # Case C: direct verify_rpc_genesis(devnet_url, ..., rpc=mainnet_client) refuses cross-URL attestation
    cluster_guard.clear_genesis_cache()
    probed_urls.clear()
    with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
        cluster_guard.verify_rpc_genesis(devnet_url, "mainnet-beta", rpc=mainnet_client)
    assert probed_urls == [devnet_url]
    cluster_guard.clear_genesis_cache()


def test_crypto05_genesis_cache_respects_ttl(monkeypatch):
    cluster_guard.clear_genesis_cache()
    now = [1000.0]
    monkeypatch.setattr(cluster_guard.time, "monotonic", lambda: now[0])
    calls = []

    class _Rpc:
        def __init__(self, url: str):
            self._url = url

        def call(self, method: str, params=None):
            calls.append(now[0])
            return cluster_guard.MAINNET_GENESIS_HASH

    url = "https://ttl-test.example.invalid"
    assert cluster_guard.verify_rpc_genesis(url, "mainnet-beta", rpc=_Rpc(url)) == cluster_guard.MAINNET_GENESIS_HASH
    now[0] += 60.0
    assert cluster_guard.verify_rpc_genesis(url, "mainnet-beta", rpc=_Rpc(url)) == cluster_guard.MAINNET_GENESIS_HASH
    assert len(calls) == 1
    now[0] += cluster_guard.GENESIS_CACHE_TTL_S + 1.0
    assert cluster_guard.verify_rpc_genesis(url, "mainnet-beta", rpc=_Rpc(url)) == cluster_guard.MAINNET_GENESIS_HASH
    assert len(calls) == 2
    cluster_guard.clear_genesis_cache()


# =====================================================================
# 3. [CRYPTO-07] chain/keys.py create_wallet lock, atomic 0600, symlink refusal
# =====================================================================
def test_crypto07_create_wallet_atomic_0600_no_world_readable_window_and_symlink_refusal(tmp_path, monkeypatch):
    monkeypatch.delenv("BOT_PRIVATE_KEY", raising=False)
    # 1. Pre-existing 0644 .env is replaced atomically (new inode, mode 0600, zero world-readable window)
    env = tmp_path / ".env"
    env.write_bytes(b"FOO=1")
    os.chmod(env, 0o644)
    old_ino = env.stat().st_ino

    lock_seen = []
    atomic_seen = []
    real_lock = secret_io.file_lock
    real_atomic = secret_io.atomic_write_secret

    def _spy_lock(lock_path):
        lock_seen.append(lock_path)
        return real_lock(lock_path)

    def _spy_atomic(path, content, *, mode=0o600, fsync_dir=True):
        atomic_seen.append((path, mode))
        return real_atomic(path, content, mode=mode, fsync_dir=fsync_dir)

    monkeypatch.setattr(secret_io, "file_lock", _spy_lock)
    monkeypatch.setattr(secret_io, "atomic_write_secret", _spy_atomic)

    pub = keys.create_wallet(env_path=env)
    st = env.stat()
    assert stat.S_IMODE(st.st_mode) == 0o600
    assert st.st_ino != old_ino  # atomic os.replace swapped in a fresh 0600 inode
    assert lock_seen == [env.with_name(f".{env.name}.lock")]
    assert atomic_seen == [(env, 0o600)]
    text = env.read_text(encoding="utf-8")
    assert text.startswith("FOO=1\nBOT_PRIVATE_KEY=") and text.endswith("\n")
    line = next(ln for ln in text.splitlines() if ln.startswith("BOT_PRIVATE_KEY="))
    assert keys.bot_pubkey(line.split("=", 1)[1]) == pub

    # 2. Live symlink target is refused and untouched
    target = tmp_path / "victim.txt"
    target.write_text("KEEP_ME\n", encoding="utf-8")
    sym = tmp_path / ".env.sym"
    sym.symlink_to(target)
    with pytest.raises(OSError, match="symlink"):
        keys.create_wallet(env_path=sym)
    assert target.read_text(encoding="utf-8") == "KEEP_ME\n"

    # 3. Dangling symlink target is also refused
    dangling = tmp_path / ".env.dangling"
    dangling.symlink_to(tmp_path / "does_not_exist")
    with pytest.raises(OSError, match="symlink"):
        keys.create_wallet(env_path=dangling)
    assert not (tmp_path / "does_not_exist").exists()


def test_crypto07_create_wallet_concurrent_toctou_blocked(tmp_path, monkeypatch):
    monkeypatch.delenv("BOT_PRIVATE_KEY", raising=False)
    env = tmp_path / ".env.race"
    env.write_text("OTHER=1\n", encoding="utf-8")
    barrier = threading.Barrier(6)

    def _race(_):
        barrier.wait(timeout=5.0)
        try:
            return ("ok", keys.create_wallet(env_path=env))
        except keys.WalletExists:
            return ("exists", None)

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_race, range(6)))

    created = [pub for kind, pub in results if kind == "ok"]
    refused = [kind for kind, _ in results if kind == "exists"]
    assert len(created) == 1 and len(refused) == 5
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    text = env.read_text(encoding="utf-8")
    key_lines = [ln for ln in text.splitlines() if ln.startswith("BOT_PRIVATE_KEY=")]
    assert len(key_lines) == 1
    assert keys.bot_pubkey(key_lines[0].split("=", 1)[1]) == created[0]


def test_crypto01_ledger_migrates_legacy_schema_and_respects_prior_swaps(tmp_path):
    import sqlite3
    import time
    db_path = tmp_path / "legacy_ledger.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE swaps (ts REAL NOT NULL, direction TEXT NOT NULL, in_mint TEXT, out_mint TEXT, "
        "in_amount INTEGER, sol_spent INTEGER, signature TEXT)"
    )
    conn.execute(
        "INSERT INTO swaps VALUES (?, 'buy', ?, ?, ?, ?, 'legacy-sig')",
        (time.time(), str(NATIVE_MINT), str(MEME), 70_000_000, 70_005_000),
    )
    conn.commit()
    conn.close()

    led = Ledger(db_path)
    try:
        assert len(led.swaps_since(0.0)) == 1
        with pytest.raises(PolicyError, match="daily") as exc:
            led.reserve("buy", 40_000_000, max_per_min=10, max_daily_lamports=100_000_000)
        assert exc.value.code == "cap"
        res_id = led.reserve("buy", 20_000_000, max_per_min=10, max_daily_lamports=100_000_000)
        led.finalize(res_id, "new-sig", sol_spent=20_005_000)
        assert len(led.swaps_since(0.0)) == 2
    finally:
        led.close()


def test_crypto05_fallback_urls_probed_independently_and_reject_devnet_fallback(monkeypatch):
    _clear_rpc_config(monkeypatch)
    monkeypatch.setattr(config, "HELIUS_API_KEY", "test-key")
    monkeypatch.setattr(config, "SIGNER_RPC_URL", "https://signer.example.invalid")
    monkeypatch.setattr(config, "SOLANA_RPC_FALLBACK_URLS", ["https://ok-fb.example.invalid"])
    monkeypatch.setattr(config, "SIGNER_RPC_FALLBACK_URLS", ["https://devnet-fb.example.invalid"])

    probed: list[str] = []

    class _StubRpc:
        def __init__(self, url: str):
            self._url = url

        def call(self, method: str, params=None):
            probed.append(self._url)
            if "devnet-fb" in self._url:
                return cluster_guard.DEVNET_GENESIS_HASH
            return cluster_guard.MAINNET_GENESIS_HASH

    monkeypatch.setattr("fly_trader.chain.rpc.HttpSolanaRpc", _StubRpc)
    urls = cluster_guard._effective_rpc_urls()
    assert len(urls) == 4
    with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
        cluster_guard.assert_signing_allowed()
    assert "https://devnet-fb.example.invalid" in probed
    cluster_guard.clear_genesis_cache()
