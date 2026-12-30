"""What the signer will sign for a swap. Two layers, both required:

1. Static: every top-level instruction of the Jupiter transaction is one we expect from a Metis route
   (tools: ComputeBudget, System wrap, SPL Token sync/close, ATA create, Jupiter v6), each with the trading wallet in
   the only roles it may have; the priority fee is capped. Program ids are always static keys in a v0 message, so a
   lookup table can hide an account but never a program.
2. Simulated: the signer simulates the transaction itself (its own RPC) and compares the trading wallet's SOL and every
   token account it owns before and after (those the transaction opens for it included: a multi-hop route's token
   accounts for its intermediate tokens hold their rent for the wallet). A buy may spend at most the ordered SOL (+ fees) and must deliver
   the bought token to the trading wallet; a sell may spend at most the ordered tokens and must return SOL to it; no
   other holding may shrink. So a route that pays someone else, drains another holding or overspends is refused
   whatever the brain claimed. One cost to others is allowed: the rent of an empty token account the route opens inside
   itself for a program's vault (a pool's fee vault opened at the buyer's expense; ``rent_opened_for_others``).

Pure functions only: the RPC calls live in core.py, which passes their results in here.
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field

from solders.message import MessageV0
from solders.pubkey import Pubkey
from solders.transaction import VersionedTransaction

from .. import config

SYSTEM = Pubkey.from_string("11111111111111111111111111111111")
COMPUTE_BUDGET = Pubkey.from_string("ComputeBudget111111111111111111111111111111")
TOKEN = Pubkey.from_string("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA")
TOKEN_2022 = Pubkey.from_string("TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb")
ATA = Pubkey.from_string("ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL")
JUPITER_V6 = Pubkey.from_string("JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4")
NATIVE_MINT = Pubkey.from_string("So11111111111111111111111111111111111111112")
USDC_MINT = Pubkey.from_string("EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v")
USDT_MINT = Pubkey.from_string("Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB")
ESTABLISHED_MINTS = frozenset({NATIVE_MINT, USDC_MINT, USDT_MINT})
MEMO = Pubkey.from_string("MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr")
SWAP_PROGRAMS = frozenset({SYSTEM, COMPUTE_BUDGET, TOKEN, TOKEN_2022, ATA, JUPITER_V6})
# the Jupiter routers the broker asks for (Metis only): every other router brings programs we have not pinned
EXCLUDE_ROUTERS = "jupiterz,dflow,okx"
ATA_RENT_LAMPORTS = 2_039_280
TOKEN_ACCOUNT_SIZE = 165
BASE_FEE_LAMPORTS = 5_000
OPENED_FOR_OTHERS_MAX = 2            # empty vault accounts a swap may open at the wallet's expense
MAX_ATA_CREATES = 4                  # wSOL + output + up to 2 intermediate hops
MAX_TOKEN_ACCOUNT_RENT_LAMPORTS = ATA_RENT_LAMPORTS + 1_000_000  # covers Token-2022 account extensions while blocking SOL stuffing
MAX_TOTAL_RENT_CREDIT_LAMPORTS = MAX_ATA_CREATES * MAX_TOKEN_ACCOUNT_RENT_LAMPORTS
MAX_JUPITER_PLATFORM_FEE_BPS = 100   # 1.0%: blocks abusive platform-fee skimming
MAX_JUPITER_SLIPPAGE_BPS = 1_500     # 15.0%: covers forced exits + retries while blocking 100%-slippage drains
MAX_TOKEN2022_TRANSFER_FEE_BPS = 100 # 1.0%: immutable transfer fee ceiling unless mint is explicitly allowlisted

_ZERO_KEY = bytes(32)


def _disc(name: str) -> bytes:
    return hashlib.sha256(f"global:{name}".encode()).digest()[:8]


JUP_DISC_SET_TOKEN_LEDGER = _disc("set_token_ledger")
JUP_DISC_ROUTE = _disc("route")
JUP_DISC_ROUTE_LEDGER = _disc("route_with_token_ledger")
JUP_DISC_SHARED_ROUTE = _disc("shared_accounts_route")
JUP_DISC_SHARED_ROUTE_LEDGER = _disc("shared_accounts_route_with_token_ledger")
JUP_DISC_ROUTE_V2 = _disc("route_v2")
JUP_DISC_SHARED_ROUTE_V2 = _disc("shared_accounts_route_v2")
JUPITER_SWAP_DISCS = frozenset({
    JUP_DISC_ROUTE, JUP_DISC_ROUTE_LEDGER,
    JUP_DISC_SHARED_ROUTE, JUP_DISC_SHARED_ROUTE_LEDGER,
    JUP_DISC_ROUTE_V2, JUP_DISC_SHARED_ROUTE_V2,
})

# Jupiter v6 `Swap` enum Borsh payload layouts for strict v1 `RoutePlanStep` decoding.
# Unknown variants fail closed on v1 routes to prevent trailing-byte smuggling.
_JUP_SWAP_ZERO_PAYLOAD = frozenset({
    0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 19, 20, 22, 25, 26, 30, 31, 32,
    34, 35, 36, 37, 38, 40, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 59,
    62, 63, 65, 66, 67, 68, 69, 70, 72, 73, 74, 76, 77, 78, 79, 80, 83, 84,
    88, 90, 91, 92, 93, 96, 97, 98, 99, 100,
})
_JUP_SWAP_BOOL_OR_SIDE = frozenset({
    8, 12, 15, 16, 17, 18, 21, 23, 24, 27, 28, 39, 58, 60, 61, 64, 85, 89, 94, 95,
})
_JUP_SWAP_FIXED_PAYLOAD: dict[int, int] = {
    29: 16,   # Symmetry { from_token_id: u64, to_token_id: u64 }
    33: 4,    # StakeDexSwapViaStake { bridge_stake_seed: u32 }
    41: 4,    # StakeDexPrefundWithdrawStakeAndDepositStake { bridge_stake_seed: u32 }
    42: 3,    # Clone { pool_index: u8, quantity_is_input: bool, quantity_is_collateral: bool }
    43: 10,   # SanctumS { src_accs: u8, dst_accs: u8, src_idx: u32, dst_idx: u32 }
    44: 5,    # SanctumSAddLiquidity { accs: u8, idx: u32 }
    45: 5,    # SanctumSRemoveLiquidity { accs: u8, idx: u32 }
    71: 2,    # Perena { in_index: u8, out_index: u8 }
    81: 8,    # RaydiumLaunchlabBuy { share_fee_rate: u64 }
    82: 8,    # RaydiumLaunchlabSell { share_fee_rate: u64 }
    86: 2,    # GoonFi { is_bid: bool, blacklist_bump: u8 }
    87: 9,    # HumidiFi { swap_id: u64, is_base_to_quote: bool }
}
_JUP_SWAP_WHIRLPOOL_V2 = 47
_JUP_SWAP_METEORA_DLMM_V2 = 75

# SPL Token-2022 ExtensionType discriminators (spl_token_2022::extension::ExtensionType)
T22_EXT_UNINITIALIZED = 0
T22_EXT_TRANSFER_FEE_CONFIG = 1
T22_EXT_MINT_CLOSE_AUTHORITY = 3
T22_EXT_DEFAULT_ACCOUNT_STATE = 6
T22_EXT_IMMUTABLE_OWNER = 7
T22_EXT_MEMO_TRANSFER = 8
T22_EXT_NON_TRANSFERABLE = 9
T22_EXT_INTEREST_BEARING_CONFIG = 10
T22_EXT_CPI_GUARD = 11
T22_EXT_PERMANENT_DELEGATE = 12
T22_EXT_TRANSFER_HOOK = 14
T22_EXT_CONFIDENTIAL_TRANSFER_FEE_CONFIG = 16
T22_EXT_METADATA_POINTER = 18
T22_EXT_TOKEN_METADATA = 19
T22_EXT_GROUP_POINTER = 20
T22_EXT_TOKEN_GROUP = 21
T22_EXT_GROUP_MEMBER_POINTER = 22
T22_EXT_TOKEN_GROUP_MEMBER = 23
T22_EXT_SCALED_UI_AMOUNT = 25
T22_EXT_PAUSABLE = 26
# Benign Token-2022 extensions that cannot freeze, tax, hook, or claw back tokens
T22_BENIGN_EXTENSIONS = frozenset({
    T22_EXT_MINT_CLOSE_AUTHORITY,
    T22_EXT_IMMUTABLE_OWNER,
    T22_EXT_MEMO_TRANSFER,
    T22_EXT_INTEREST_BEARING_CONFIG,
    T22_EXT_CPI_GUARD,
    T22_EXT_METADATA_POINTER,
    T22_EXT_TOKEN_METADATA,
    T22_EXT_GROUP_POINTER,
    T22_EXT_TOKEN_GROUP,
    T22_EXT_GROUP_MEMBER_POINTER,
    T22_EXT_TOKEN_GROUP_MEMBER,
    T22_EXT_SCALED_UI_AMOUNT,
})
T22_ACCOUNT_TYPE_MINT = 1
T22_ACCOUNT_TYPE_ACCOUNT = 2
MINT_ACCOUNT_BASE_SIZE = 82
SOLANA_MAX_COMPUTE_UNITS = 1_400_000
SOLANA_DEFAULT_CU_PER_IX = 200_000


class PolicyError(RuntimeError):
    """``code``: 'policy' (refused: never retry as is), 'cap' (a limit's period is used up: wait), 'in_flight' (the swap
    failed in simulation: retry with a fresh route)."""

    def __init__(self, msg: str, code: str = "policy"):
        super().__init__(msg)
        self.code = code


def ata(owner: Pubkey, mint: Pubkey, token_program: Pubkey = TOKEN) -> Pubkey:
    return Pubkey.find_program_address([bytes(owner), bytes(token_program), bytes(mint)], ATA)[0]


def account_keys(msg: MessageV0, resolve_alt) -> list[Pubkey]:
    """Static keys, then every lookup table's writable, then readonly addresses (the v0 message order).
    ``resolve_alt(table) -> list[Pubkey]`` reads a lookup table (the signer's own RPC)."""
    keys = list(msg.account_keys)
    lookups = list(msg.address_table_lookups)
    tables = {lk.account_key: resolve_alt(lk.account_key) for lk in lookups}
    try:
        keys += [tables[lk.account_key][i] for lk in lookups for i in bytes(lk.writable_indexes)]
        keys += [tables[lk.account_key][i] for lk in lookups for i in bytes(lk.readonly_indexes)]
    except IndexError as e:
        raise PolicyError("a lookup table index is out of range") from e
    return keys


@dataclass(frozen=True)
class JupiterIxInfo:
    quoted_out: int
    slippage_bps: int
    platform_fee_bps: int
    in_amount: int | None
    in_mint: Pubkey | None = None
    out_mint: Pubkey | None = None
    uses_token_ledger: bool = False
    token_ledger: Pubkey | None = None
    ledger_source_accounts: tuple[Pubkey, ...] = ()


@dataclass
class SwapCheck:
    signer_index: int
    fee_payer: Pubkey
    priority_lamports: int
    creates_atas: int
    opens: list[Pubkey] = field(default_factory=list)   # the token accounts its ATA instructions open for the trading wallet
    closes: list[Pubkey] = field(default_factory=list)  # the token accounts its CloseAccount instructions close for the trading wallet
    writable: list[Pubkey] = field(default_factory=list)  # every account the transaction may write (lookup tables resolved)
    quoted_out: int = 0
    slippage_bps: int = 0
    uses_token_ledger: bool = False


def _skip_remaining_accounts_info(data: bytes, off: int) -> int:
    if off + 4 > len(data):
        raise PolicyError("truncated Jupiter v1 RemainingAccountsInfo")
    n_slices = struct.unpack_from("<I", data, off)[0]
    off += 4
    if n_slices > 32 or off + 2 * n_slices > len(data):
        raise PolicyError("malformed Jupiter v1 RemainingAccountsInfo")
    return off + 2 * n_slices


def _parse_v1_route_data(data: bytes, *, is_shared: bool, has_in_amt: bool) -> tuple[int | None, int, int, int]:
    """Strict Borsh decoder for Jupiter v1 ``route`` / ``shared_accounts_route`` (and ``*_with_token_ledger``).

    Parses ``[id: u8]?``, ``Vec<RoutePlanStep>``, and trailing swap arguments sequentially from offset 8, then
    requires exact end-of-buffer (zero trailing bytes) so trailing-byte smuggling is impossible.
    """
    off = 8
    if is_shared:
        if off + 1 > len(data):
            raise PolicyError("malformed Jupiter v1 shared_accounts_route instruction")
        off += 1
    if off + 4 > len(data):
        raise PolicyError("malformed Jupiter v1 route instruction")
    n_steps = struct.unpack_from("<I", data, off)[0]
    off += 4
    if n_steps == 0 or n_steps > 16:
        raise PolicyError("malformed Jupiter v1 route plan")
    for _ in range(n_steps):
        if off >= len(data):
            raise PolicyError("truncated Jupiter v1 route plan step")
        tag = data[off]
        off += 1
        if tag in _JUP_SWAP_ZERO_PAYLOAD:
            pass
        elif tag in _JUP_SWAP_BOOL_OR_SIDE:
            if off >= len(data) or data[off] not in (0, 1):
                raise PolicyError(f"malformed Jupiter v1 Swap variant {tag} bool/side payload")
            off += 1
        elif tag in _JUP_SWAP_FIXED_PAYLOAD:
            sz = _JUP_SWAP_FIXED_PAYLOAD[tag]
            if off + sz > len(data):
                raise PolicyError(f"truncated Jupiter v1 Swap variant {tag} payload")
            if tag == 42 and (data[off + 1] not in (0, 1) or data[off + 2] not in (0, 1)):
                raise PolicyError("malformed Jupiter v1 Clone Swap payload")
            if tag == 86 and data[off] not in (0, 1):
                raise PolicyError("malformed Jupiter v1 GoonFi Swap payload")
            if tag == 87 and data[off + 8] not in (0, 1):
                raise PolicyError("malformed Jupiter v1 HumidiFi Swap payload")
            off += sz
        elif tag == _JUP_SWAP_WHIRLPOOL_V2:
            if off + 2 > len(data) or data[off] not in (0, 1) or data[off + 1] not in (0, 1):
                raise PolicyError("malformed Jupiter v1 WhirlpoolSwapV2 payload")
            has_rem = data[off + 1]
            off += 2
            if has_rem == 1:
                off = _skip_remaining_accounts_info(data, off)
        elif tag == _JUP_SWAP_METEORA_DLMM_V2:
            off = _skip_remaining_accounts_info(data, off)
        else:
            raise PolicyError(f"unsupported Jupiter v1 Swap variant {tag}")
        if off + 3 > len(data):
            raise PolicyError("truncated Jupiter v1 route plan step fields")
        percent = data[off]
        if percent > 100:
            raise PolicyError(f"invalid Jupiter v1 route step percent {percent}")
        off += 3
    if has_in_amt:
        if off + 19 > len(data):
            raise PolicyError("truncated Jupiter v1 route trailing fields")
        ix_in, quoted_out, slip_bps, plat_fee_bps = struct.unpack_from("<QQHB", data, off)
        off += 19
    else:
        if off + 11 > len(data):
            raise PolicyError("truncated Jupiter v1 token-ledger trailing fields")
        ix_in = None
        quoted_out, slip_bps, plat_fee_bps = struct.unpack_from("<QHB", data, off)
        off += 11
    if off != len(data):
        raise PolicyError(f"Jupiter v1 route instruction has {len(data) - off} unexpected trailing byte(s)")
    return ix_in, quoted_out, slip_bps, plat_fee_bps


def check_jupiter_ix(data: bytes, acc: list[Pubkey], trading: Pubkey, *,
                     in_mint: Pubkey | None = None, out_mint: Pubkey | None = None,
                     in_amount: int | None = None,
                     in_program: Pubkey | None = None, out_program: Pubkey | None = None,
                     max_platform_fee_bps: int = MAX_JUPITER_PLATFORM_FEE_BPS,
                     max_slippage_bps: int = MAX_JUPITER_SLIPPAGE_BPS) -> JupiterIxInfo:
    """Validate a Jupiter v6 swap instruction's discriminator, fee/slippage caps, quoted_out, amount, and accounts."""
    if len(data) < 8:
        raise PolicyError("Jupiter instruction data too short")
    disc = data[:8]
    if disc not in JUPITER_SWAP_DISCS:
        raise PolicyError(f"Jupiter instruction discriminator {disc.hex()} is not an allowlisted swap")

    if disc == JUP_DISC_ROUTE_V2:
        if len(data) < 34 or len(acc) < 7:
            raise PolicyError("malformed Jupiter route_v2 instruction")
        ix_in, quoted_out, slip_bps, plat_fee_bps, extra_bps, n_steps = struct.unpack_from("<QQHHHI", data, 8)
        if n_steps == 0 or n_steps > 16 or len(data) < 34 + 5 * n_steps:
            raise PolicyError("malformed Jupiter route_v2 route plan")
        if quoted_out <= 0:
            raise PolicyError(f"Jupiter route_v2 quoted_out must be positive (got {quoted_out})")
        user, src, dst, ix_in_m, ix_out_m, in_prog, out_prog = acc[:7]
        if user != trading:
            raise PolicyError("Jupiter route_v2 transfer authority is not the trading wallet")
        if in_prog not in (TOKEN, TOKEN_2022) or out_prog not in (TOKEN, TOKEN_2022):
            raise PolicyError("Jupiter route_v2 uses an unexpected token program")
        if in_program is not None and in_prog != in_program:
            raise PolicyError("Jupiter route_v2 input token program mismatch")
        if out_program is not None and out_prog != out_program:
            raise PolicyError("Jupiter route_v2 output token program mismatch")
        if dst != ata(trading, ix_out_m, out_prog):
            raise PolicyError("Jupiter route_v2 destination is not the trading wallet's ATA")
        if in_mint is not None and ix_in_m != in_mint:
            raise PolicyError("Jupiter route_v2 input mint mismatch")
        if out_mint is not None and ix_out_m != out_mint:
            raise PolicyError("Jupiter route_v2 output mint mismatch")
        if src != ata(trading, ix_in_m, in_prog):
            raise PolicyError("Jupiter route_v2 source is not the trading wallet's ATA")
        if in_amount is not None and ix_in != in_amount:
            raise PolicyError(f"Jupiter route_v2 in_amount {ix_in} != ordered {in_amount}")
        if plat_fee_bps > max_platform_fee_bps or extra_bps > max_platform_fee_bps:
            raise PolicyError(f"Jupiter route_v2 platform fee {plat_fee_bps} bps exceeds cap {max_platform_fee_bps}")
        if slip_bps > max_slippage_bps:
            raise PolicyError(f"Jupiter route_v2 slippage {slip_bps} bps exceeds cap {max_slippage_bps}")
        return JupiterIxInfo(quoted_out=quoted_out, slippage_bps=slip_bps,
                             platform_fee_bps=max(plat_fee_bps, extra_bps), in_amount=ix_in,
                             in_mint=ix_in_m, out_mint=ix_out_m)

    if disc == JUP_DISC_SHARED_ROUTE_V2:
        if len(data) < 35 or len(acc) < 10:
            raise PolicyError("malformed Jupiter shared_accounts_route_v2 instruction")
        _rid, ix_in, quoted_out, slip_bps, plat_fee_bps, extra_bps, n_steps = struct.unpack_from("<BQQHHHI", data, 8)
        if n_steps == 0 or n_steps > 16 or len(data) < 35 + 5 * n_steps:
            raise PolicyError("malformed Jupiter shared_accounts_route_v2 route plan")
        if quoted_out <= 0:
            raise PolicyError(f"Jupiter shared_accounts_route_v2 quoted_out must be positive (got {quoted_out})")
        user, src, dst, ix_in_m, ix_out_m, in_prog, out_prog = acc[1], acc[2], acc[5], acc[6], acc[7], acc[8], acc[9]
        if user != trading:
            raise PolicyError("Jupiter shared_accounts_route_v2 transfer authority is not the trading wallet")
        if in_prog not in (TOKEN, TOKEN_2022) or out_prog not in (TOKEN, TOKEN_2022):
            raise PolicyError("Jupiter shared_accounts_route_v2 uses an unexpected token program")
        if in_program is not None and in_prog != in_program:
            raise PolicyError("Jupiter shared_accounts_route_v2 input token program mismatch")
        if out_program is not None and out_prog != out_program:
            raise PolicyError("Jupiter shared_accounts_route_v2 output token program mismatch")
        if dst != ata(trading, ix_out_m, out_prog):
            raise PolicyError("Jupiter shared_accounts_route_v2 destination is not the trading wallet's ATA")
        if in_mint is not None and ix_in_m != in_mint:
            raise PolicyError("Jupiter shared_accounts_route_v2 input mint mismatch")
        if out_mint is not None and ix_out_m != out_mint:
            raise PolicyError("Jupiter shared_accounts_route_v2 output mint mismatch")
        if src != ata(trading, ix_in_m, in_prog):
            raise PolicyError("Jupiter shared_accounts_route_v2 source is not the trading wallet's ATA")
        if in_amount is not None and ix_in != in_amount:
            raise PolicyError(f"Jupiter shared_accounts_route_v2 in_amount {ix_in} != ordered {in_amount}")
        if plat_fee_bps > max_platform_fee_bps or extra_bps > max_platform_fee_bps:
            raise PolicyError(f"Jupiter shared_accounts_route_v2 platform fee {plat_fee_bps} bps exceeds cap {max_platform_fee_bps}")
        if slip_bps > max_slippage_bps:
            raise PolicyError(f"Jupiter shared_accounts_route_v2 slippage {slip_bps} bps exceeds cap {max_slippage_bps}")
        return JupiterIxInfo(quoted_out=quoted_out, slippage_bps=slip_bps,
                             platform_fee_bps=max(plat_fee_bps, extra_bps), in_amount=ix_in,
                             in_mint=ix_in_m, out_mint=ix_out_m)

    # v1 route / shared_accounts_route (and *_with_token_ledger variants)
    is_shared = disc in (JUP_DISC_SHARED_ROUTE, JUP_DISC_SHARED_ROUTE_LEDGER)
    has_in_amt = disc in (JUP_DISC_ROUTE, JUP_DISC_SHARED_ROUTE)
    ix_in, quoted_out, slip_bps, plat_fee_bps = _parse_v1_route_data(data, is_shared=is_shared, has_in_amt=has_in_amt)
    if quoted_out <= 0:
        raise PolicyError(f"Jupiter v1 quoted_out must be positive (got {quoted_out})")
    if has_in_amt and in_amount is not None and ix_in != in_amount:
        raise PolicyError(f"Jupiter v1 route in_amount {ix_in} != ordered {in_amount}")
    if plat_fee_bps > max_platform_fee_bps:
        raise PolicyError(f"Jupiter v1 platform fee {plat_fee_bps} bps exceeds cap {max_platform_fee_bps}")
    if slip_bps > max_slippage_bps:
        raise PolicyError(f"Jupiter v1 slippage {slip_bps} bps exceeds cap {max_slippage_bps}")
    if is_shared:
        min_accs = 12 if not has_in_amt else 9
        if len(acc) < min_accs:
            raise PolicyError("malformed Jupiter shared_accounts_route accounts")
        tok_prog, user, src, prog_src, dst, ix_in_m, ix_out_m = acc[0], acc[2], acc[3], acc[4], acc[6], acc[7], acc[8]
        if tok_prog not in (TOKEN, TOKEN_2022) or user != trading:
            raise PolicyError("Jupiter shared_accounts_route authority or token program invalid")
        in_p = TOKEN if ix_in_m == NATIVE_MINT else (in_program or tok_prog)
        out_p = TOKEN if ix_out_m == NATIVE_MINT else (out_program or tok_prog)
        if src != ata(trading, ix_in_m, in_p):
            raise PolicyError("Jupiter shared_accounts_route source is not the trading wallet's ATA")
        if dst != ata(trading, ix_out_m, out_p):
            raise PolicyError("Jupiter shared_accounts_route destination is not the trading wallet's ATA")
        if in_mint is not None and ix_in_m != in_mint:
            raise PolicyError("Jupiter shared_accounts_route input mint mismatch")
        if out_mint is not None and ix_out_m != out_mint:
            raise PolicyError("Jupiter shared_accounts_route output mint mismatch")
        token_ledger = None if has_in_amt else acc[11]
        return JupiterIxInfo(quoted_out=quoted_out, slippage_bps=slip_bps, platform_fee_bps=plat_fee_bps,
                             in_amount=ix_in, in_mint=ix_in_m, out_mint=ix_out_m,
                             uses_token_ledger=(not has_in_amt), token_ledger=token_ledger,
                             ledger_source_accounts=(src, prog_src) if not has_in_amt else ())
    else:
        min_accs = 8 if not has_in_amt else 6
        if len(acc) < min_accs:
            raise PolicyError("malformed Jupiter route accounts")
        tok_prog, user, src, user_dst, opt_dst, ix_out_m = acc[:6]
        if tok_prog not in (TOKEN, TOKEN_2022) or user != trading:
            raise PolicyError("Jupiter route authority or token program invalid")
        if opt_dst != JUPITER_V6 and opt_dst != user_dst:
            raise PolicyError("Jupiter route redirects output to a third-party destination account")
        out_p = TOKEN if ix_out_m == NATIVE_MINT else (out_program or tok_prog)
        if user_dst != ata(trading, ix_out_m, out_p):
            raise PolicyError("Jupiter route destination is not the trading wallet's ATA")
        if out_mint is not None and ix_out_m != out_mint:
            raise PolicyError("Jupiter route output mint mismatch")
        if in_mint is not None:
            in_p = TOKEN if in_mint == NATIVE_MINT else (in_program or tok_prog)
            if src != ata(trading, in_mint, in_p):
                raise PolicyError("Jupiter route source is not the trading wallet's ATA for the input mint")
        token_ledger = None if has_in_amt else acc[7]
        return JupiterIxInfo(quoted_out=quoted_out, slippage_bps=slip_bps, platform_fee_bps=plat_fee_bps,
                             in_amount=ix_in, in_mint=in_mint, out_mint=ix_out_m,
                             uses_token_ledger=(not has_in_amt), token_ledger=token_ledger,
                             ledger_source_accounts=(src,) if not has_in_amt else ())


def check_token2022_mint(mint: Pubkey, data: bytes, *,
                         allowed_mints: set[str] | tuple[str, ...] | frozenset[str] = (),
                         max_transfer_fee_bps: int = MAX_TOKEN2022_TRANSFER_FEE_BPS) -> None:
    """Screen a Token-2022 mint's TLV extensions before buying. Refuses NonTransferable, PermanentDelegate,
    TransferHook, DefaultAccountState::Frozen, Pausable, ConfidentialTransferFeeConfig, mutable or high
    TransferFeeConfig, and unrecognized extensions unless ``mint`` is explicitly allowlisted."""
    if str(mint) in set(allowed_mints):
        return
    if len(data) == MINT_ACCOUNT_BASE_SIZE:
        return
    if len(data) <= TOKEN_ACCOUNT_SIZE or data[TOKEN_ACCOUNT_SIZE] != T22_ACCOUNT_TYPE_MINT:
        raise PolicyError(f"Token-2022 mint {mint} has invalid layout (len={len(data)})")
    off = TOKEN_ACCOUNT_SIZE + 1
    while off + 4 <= len(data):
        ext_type, ext_len = struct.unpack_from("<HH", data, off)
        off += 4
        if ext_type == T22_EXT_UNINITIALIZED:
            break
        if off + ext_len > len(data):
            raise PolicyError(f"Token-2022 mint {mint} has truncated TLV extension {ext_type}")
        val = bytes(data[off:off + ext_len])
        off += ext_len
        if ext_type == T22_EXT_NON_TRANSFERABLE:
            raise PolicyError(f"Token-2022 mint {mint} has NonTransferable extension")
        elif ext_type == T22_EXT_PERMANENT_DELEGATE:
            if len(val) < 32 or val[:32] != _ZERO_KEY:
                raise PolicyError(f"Token-2022 mint {mint} has PermanentDelegate extension")
        elif ext_type == T22_EXT_TRANSFER_HOOK:
            if len(val) < 64 or val[:32] != _ZERO_KEY or val[32:64] != _ZERO_KEY:
                raise PolicyError(f"Token-2022 mint {mint} has TransferHook extension or hook authority")
        elif ext_type == T22_EXT_DEFAULT_ACCOUNT_STATE:
            if len(val) < 1 or val[0] != 1:
                raise PolicyError(f"Token-2022 mint {mint} has unsafe DefaultAccountState ({val[0] if val else 'empty'})")
        elif ext_type == T22_EXT_PAUSABLE:
            if len(val) < 33 or val[:32] != _ZERO_KEY or val[32] != 0:
                raise PolicyError(f"Token-2022 mint {mint} has Pausable extension with active authority or paused state")
        elif ext_type == T22_EXT_CONFIDENTIAL_TRANSFER_FEE_CONFIG:
            raise PolicyError(f"Token-2022 mint {mint} has ConfidentialTransferFeeConfig extension")
        elif ext_type == T22_EXT_TRANSFER_FEE_CONFIG:
            if len(val) < 108:
                raise PolicyError(f"Token-2022 mint {mint} has malformed TransferFeeConfig")
            cfg_auth = val[:32]
            older_bps = struct.unpack_from("<H", val, 88)[0]
            newer_bps = struct.unpack_from("<H", val, 106)[0]
            if cfg_auth != _ZERO_KEY:
                raise PolicyError(f"Token-2022 mint {mint} has mutable TransferFeeConfig authority")
            if max(older_bps, newer_bps) > max_transfer_fee_bps:
                raise PolicyError(f"Token-2022 mint {mint} transfer fee {max(older_bps, newer_bps)} bps exceeds cap {max_transfer_fee_bps}")
        elif ext_type not in T22_BENIGN_EXTENSIONS:
            raise PolicyError(f"Token-2022 mint {mint} has unsupported or unsafe TLV extension {ext_type}")
    else:
        if off < len(data) and any(data[off:]):
            raise PolicyError(f"Token-2022 mint {mint} has trailing non-zero TLV bytes")


def check_mint_safety(mint: Pubkey, owner: Pubkey, data: bytes, *,
                      allowed_mints: set[str] | tuple[str, ...] | frozenset[str] = (),
                      max_transfer_fee_bps: int = MAX_TOKEN2022_TRANSFER_FEE_BPS,
                      max_slippage_bps: int | None = None) -> None:
    """Screen a classic SPL or Token-2022 mint before buying a non-established token.

    Rejects non-None ``freeze_authority`` (COption tag at bytes 46..50 != 0) on both classic SPL and
    Token-2022 mints, plus unsafe Token-2022 TLV extensions.
    """
    if mint in ESTABLISHED_MINTS or str(mint) in set(allowed_mints):
        return
    if owner not in (TOKEN, TOKEN_2022):
        raise PolicyError(f"mint {mint} has unexpected owner program {owner}")
    if len(data) < MINT_ACCOUNT_BASE_SIZE:
        raise PolicyError(f"mint {mint} account data too short (len={len(data)})")
    freeze_tag = struct.unpack_from("<I", data, 46)[0]
    if freeze_tag != 0:
        raise PolicyError(f"mint {mint} has an active freeze_authority (COption tag={freeze_tag})")
    if owner == TOKEN_2022:
        fee_cap = max_transfer_fee_bps if max_slippage_bps is None else min(max_transfer_fee_bps, max_slippage_bps)
        check_token2022_mint(mint, data, allowed_mints=allowed_mints, max_transfer_fee_bps=fee_cap)


def check_swap_static(tx: VersionedTransaction, trading: Pubkey, resolve_alt, max_priority_lamports: int, *,
                      in_mint: Pubkey | None = None, out_mint: Pubkey | None = None,
                      in_amount: int | None = None,
                      in_program: Pubkey | None = None, out_program: Pubkey | None = None,
                      max_slippage_bps: int = MAX_JUPITER_SLIPPAGE_BPS) -> SwapCheck:
    msg = tx.message
    if not isinstance(msg, MessageV0) and not hasattr(msg, "account_keys"):
        raise PolicyError("not a transaction message")
    static = list(msg.account_keys)
    n_sign = msg.header.num_required_signatures
    if len(tx.signatures) != n_sign:
        raise PolicyError(f"transaction has {len(tx.signatures)} signature slot(s), expected {n_sign}")
    try:
        idx = static.index(trading)
    except ValueError:
        raise PolicyError("the trading wallet does not sign this transaction") from None
    if idx != 0 or n_sign != 1:
        raise PolicyError("the trading wallet must be the sole signer and fee payer (index 0)")
    keys = account_keys(msg, resolve_alt) if hasattr(msg, "address_table_lookups") else static
    wsol = ata(trading, NATIVE_MINT)
    cu_limit: int | None = None
    cu_price = 0
    cu_price_seen = False
    creates, jup_ixs, opens, closes = 0, 0, [], []
    wrap_lamports, sys_transfers = 0, 0
    seen_ledgers: dict[Pubkey, Pubkey] = {}
    jup_info: JupiterIxInfo | None = None
    n_non_cb = 0
    for ix in msg.instructions:
        if not (0 <= ix.program_id_index < len(static)):
            raise PolicyError(f"instruction program_id_index {ix.program_id_index} is out of range")
        if static[ix.program_id_index] != COMPUTE_BUDGET:
            n_non_cb += 1
    for ix in msg.instructions:
        prog = static[ix.program_id_index]
        if prog not in SWAP_PROGRAMS:
            raise PolicyError(f"program {prog} is not one a swap may call")
        data = bytes(ix.data)
        ix_accs = bytes(ix.accounts)
        if any(i >= len(keys) for i in ix_accs):
            raise PolicyError("instruction account index is out of range")
        acc = [keys[i] for i in ix_accs]
        tag = data[0] if data else None
        if prog == COMPUTE_BUDGET:
            if tag == 2:
                if len(data) != 5:
                    raise PolicyError("malformed SetComputeUnitLimit instruction")
                if cu_limit is not None:
                    raise PolicyError("duplicate SetComputeUnitLimit instruction")
                cu_limit = struct.unpack("<I", data[1:5])[0]
            elif tag == 3:
                if len(data) != 9:
                    raise PolicyError("malformed SetComputeUnitPrice instruction")
                if cu_price_seen:
                    raise PolicyError("duplicate SetComputeUnitPrice instruction")
                cu_price = struct.unpack("<Q", data[1:9])[0]
                cu_price_seen = True
            elif tag not in (1, 4):                        # heap frame, loaded-accounts limit: harmless
                raise PolicyError(f"compute-budget instruction {tag} not expected")
        elif prog == SYSTEM:
            if len(data) != 12 or struct.unpack_from("<I", data, 0)[0] != 2 or len(acc) != 2:
                raise PolicyError("only a SOL wrap into the trading wallet's wSOL account may use the System program")
            if acc[0] != trading or acc[1] != wsol:
                raise PolicyError("a System transfer that is not the trading wallet's own SOL wrap")
            if in_mint is not None and in_mint != NATIVE_MINT:
                raise PolicyError("System SOL wrap transfer is only permitted on buys (in_mint == wSOL)")
            sys_transfers += 1
            wrap_lamports += struct.unpack_from("<Q", data, 4)[0]
        elif prog in (TOKEN, TOKEN_2022):
            if tag == 17:                                    # SyncNative
                continue
            if tag == 9 and len(acc) >= 3:                   # CloseAccount(account, destination, owner)
                if acc[1] != trading or acc[2] != trading:
                    raise PolicyError("a token account close that does not return its rent to the trading wallet")
                if acc[0] not in closes:
                    closes.append(acc[0])
                continue
            raise PolicyError(f"token instruction {tag} is not part of a swap (transfer, approve, authority changes are refused)")
        elif prog == ATA:
            if tag not in (None, 0, 1) or len(data) > 1 or len(acc) < 3 or acc[2] != trading:   # Create / CreateIdempotent for our wallet
                raise PolicyError("an associated-token-account instruction for another wallet")
            if len(acc) < 6:
                raise PolicyError("malformed associated-token-account instruction (expected at least 6 accounts)")
            if acc[0] != trading:
                raise PolicyError("associated-token-account payer is not the trading wallet")
            if acc[4] != SYSTEM or acc[5] not in (TOKEN, TOKEN_2022):
                raise PolicyError("malformed associated-token-account instruction system/token program accounts")
            if acc[1] != ata(trading, acc[3], acc[5]):
                raise PolicyError("associated-token-account address does not match derived ATA")
            creates += 1
            if creates > MAX_ATA_CREATES:
                raise PolicyError(f"swap creates {creates} associated token accounts (cap {MAX_ATA_CREATES})")
            if acc[1] not in opens:                          # (payer, the account, wallet, mint, ...)
                opens.append(acc[1])
        elif prog == JUPITER_V6:
            if len(data) < 8:
                raise PolicyError("Jupiter instruction data too short")
            if data[:8] == JUP_DISC_SET_TOKEN_LEDGER:
                if jup_ixs > 0:
                    raise PolicyError("set_token_ledger must precede the Jupiter swap instruction")
                if len(data) != 8 or len(acc) != 2:
                    raise PolicyError("malformed Jupiter set_token_ledger instruction")
                seen_ledgers[acc[0]] = acc[1]
                continue
            info = check_jupiter_ix(
                data, acc, trading, in_mint=in_mint, out_mint=out_mint, in_amount=in_amount,
                in_program=in_program, out_program=out_program, max_slippage_bps=max_slippage_bps,
            )
            if info.uses_token_ledger:
                if info.token_ledger is None or info.token_ledger not in seen_ledgers:
                    raise PolicyError("Jupiter *_with_token_ledger requires a preceding set_token_ledger for the same ledger account")
                if info.ledger_source_accounts and seen_ledgers[info.token_ledger] not in info.ledger_source_accounts:
                    raise PolicyError("Jupiter set_token_ledger token account does not match swap source account")
            jup_ixs += 1
            if jup_ixs > 1:
                raise PolicyError("swap transaction may contain at most one Jupiter v6 swap instruction")
            jup_info = info
    if jup_ixs == 0 or jup_info is None:
        raise PolicyError("swap transaction contains no Jupiter v6 swap instruction")
    if sys_transfers > 0:
        eff_in_mint = in_mint if in_mint is not None else jup_info.in_mint
        eff_out_mint = out_mint if out_mint is not None else jup_info.out_mint
        eff_in_amount = in_amount if in_amount is not None else jup_info.in_amount
        if (eff_in_mint is not None and eff_in_mint != NATIVE_MINT) or eff_out_mint == NATIVE_MINT:
            raise PolicyError("System SOL wrap transfer is only permitted on buys (in_mint == wSOL)")
        if eff_in_amount is not None and wrap_lamports > eff_in_amount:
            raise PolicyError(f"System SOL wrap total {wrap_lamports} lamports exceeds ordered in_amount {eff_in_amount}")
    effective_cu = cu_limit if cu_limit is not None else min(SOLANA_MAX_COMPUTE_UNITS, SOLANA_DEFAULT_CU_PER_IX * max(1, n_non_cb))
    prio = (effective_cu * cu_price + 999_999) // 1_000_000
    if prio > max_priority_lamports:
        raise PolicyError(f"priority fee {prio} lamports is above the cap {max_priority_lamports}")
    return SwapCheck(
        signer_index=idx, fee_payer=static[0], priority_lamports=prio, creates_atas=creates, opens=opens, closes=closes,
        writable=writable_keys(msg, keys), quoted_out=jup_info.quoted_out, slippage_bps=jup_info.slippage_bps,
        uses_token_ledger=jup_info.uses_token_ledger,
    )


def writable_keys(msg, keys: list[Pubkey]) -> list[Pubkey]:
    """The accounts of ``keys`` (``account_keys`` order) the message may write: the writable signers, the writable
    non-signers, then each lookup table's writable addresses."""
    h = msg.header; ns = len(msg.account_keys)
    n_sign, ro_sign, ro_unsigned = h.num_required_signatures, h.num_readonly_signed_accounts, h.num_readonly_unsigned_accounts
    out = [k for i, k in enumerate(keys[:ns]) if i < n_sign - ro_sign or n_sign <= i < ns - ro_unsigned]
    n_alt_w = sum(len(bytes(lk.writable_indexes)) for lk in getattr(msg, "address_table_lookups", []))
    return out + list(keys[ns:ns + n_alt_w])


def token_amount(data: bytes | None) -> int:
    """SPL token account amount (Token and Token-2022 share the base layout); a closed account holds 0."""
    if not data or len(data) < 72:
        return 0
    return struct.unpack("<Q", bytes(data[64:72]))[0]


def token_mint(data: bytes) -> Pubkey:
    return Pubkey.from_bytes(bytes(data[0:32]))


def token_owner(data: bytes) -> Pubkey:
    """The wallet a token account belongs to (its authority)."""
    return Pubkey.from_bytes(bytes(data[32:64]))


@dataclass
class Snapshot:
    """The trading wallet's lamports and each of its token accounts: address -> (mint, amount, lamports)."""
    lamports: int
    tokens: dict


def rent_opened_for_others(pre_accounts: list[dict | None], post_accounts: list[dict | None],
                           allowed_mints: tuple[Pubkey, ...] | set[Pubkey] | frozenset[Pubkey] | None = None) -> int:
    """Lamports a swap put into 165-byte SPL Token accounts it opened for a program's vault, in the simulation
    (``pre_accounts`` and ``post_accounts`` side by side). Restricted to ``owner == TOKEN`` (no arbitrary-size
    Token-2022 extensions), capped at standard 165-byte rent exemption (``ATA_RENT_LAMPORTS``), and restricted to
    ``allowed_mints`` (default: ``(NATIVE_MINT,)``)."""
    mints = set(allowed_mints) if allowed_mints is not None else {NATIVE_MINT}
    rents = []
    for a0, a1 in zip(pre_accounts, post_accounts):
        if (a0 and a0["lamports"]) or not a1 or a1["owner"] != TOKEN or len(a1["data"]) != TOKEN_ACCOUNT_SIZE:
            continue
        if token_mint(a1["data"]) not in mints:
            continue
        if token_owner(a1["data"]).is_on_curve() or token_amount(a1["data"]) != 0:
            continue
        if 0 < a1["lamports"] <= ATA_RENT_LAMPORTS:
            rents.append(a1["lamports"])
    return sum(sorted(rents)[:OPENED_FOR_OTHERS_MAX])


def check_swap_effects(pre: Snapshot, post: Snapshot, *, in_mint: Pubkey, out_mint: Pubkey, in_amount: int, min_out: int,
                       slack_lamports: int, quoted_out: int | None = None, ix_slippage_bps: int | None = None,
                       max_slippage_bps: int | None = None, uses_token_ledger: bool = False,
                       out_mint_account: dict | None = None,
                       allowed_t22_mints: set[str] | tuple[str, ...] | frozenset[str] = (),
                       max_transfer_fee_bps: int = MAX_TOKEN2022_TRANSFER_FEE_BPS) -> dict:
    """The balance changes a simulation produced, against what was ordered. Returns the deltas; raises PolicyError."""
    if (in_mint == NATIVE_MINT) == (out_mint == NATIVE_MINT):
        raise PolicyError("only SOL <-> token swaps are signed")
    if (not isinstance(in_amount, int) or isinstance(in_amount, bool)
            or not isinstance(min_out, int) or isinstance(min_out, bool)
            or not isinstance(slack_lamports, int) or isinstance(slack_lamports, bool)):
        raise PolicyError("order amounts must be integers")
    if in_amount <= 0 or min_out <= 0 or slack_lamports < 0:
        raise PolicyError("an order needs a positive amount, a positive minimum out, and non-negative slack")

    cap_slip = config.SIGNER_MAX_SLIPPAGE_BPS if max_slippage_bps is None else max_slippage_bps
    if not isinstance(cap_slip, int) or isinstance(cap_slip, bool) or not (0 <= cap_slip < 10_000):
        raise PolicyError(f"invalid max_slippage_bps {cap_slip!r}")
    cap_slip = min(cap_slip, MAX_JUPITER_SLIPPAGE_BPS)

    if in_mint == NATIVE_MINT and out_mint_account is not None and out_mint not in ESTABLISHED_MINTS:
        check_mint_safety(
            out_mint, out_mint_account["owner"], out_mint_account["data"],
            allowed_mints=allowed_t22_mints, max_transfer_fee_bps=max_transfer_fee_bps,
            max_slippage_bps=cap_slip,
        )

    sol = post.lamports - pre.lamports
    wsol_delta = 0
    rent_credit_total = 0
    rent_credit_accounts = 0
    by_mint: dict[Pubkey, int] = {}
    for addr in set(pre.tokens) | set(post.tokens):
        mint = (pre.tokens.get(addr) or post.tokens.get(addr))[0]
        a0 = (pre.tokens.get(addr) or (mint, 0, 0))
        a1 = (post.tokens.get(addr) or (mint, 0, 0))
        d_lam = a1[2] - a0[2]
        if mint == NATIVE_MINT:                               # wrapped SOL counts as SOL: by lamports
            sol += d_lam
            wsol_delta += d_lam
        else:
            by_mint[mint] = by_mint.get(mint, 0) + (a1[1] - a0[1])
            if d_lam > 0:
                if d_lam > MAX_TOKEN_ACCOUNT_RENT_LAMPORTS:
                    raise PolicyError(
                        f"token account {addr} lamport increase {d_lam} exceeds rent cap {MAX_TOKEN_ACCOUNT_RENT_LAMPORTS}"
                    )
                rent_credit_accounts += 1
                rent_credit_total += d_lam
                if rent_credit_accounts > MAX_ATA_CREATES or rent_credit_total > MAX_TOTAL_RENT_CREDIT_LAMPORTS:
                    raise PolicyError(
                        f"swap token-account rent credit ({rent_credit_accounts} account(s), {rent_credit_total} lamports) "
                        f"exceeds cap ({MAX_ATA_CREATES} accounts, {MAX_TOTAL_RENT_CREDIT_LAMPORTS} lamports)"
                    )
            sol += d_lam                                      # rent of token accounts opened or closed
    if wsol_delta > ATA_RENT_LAMPORTS:
        raise PolicyError(
            f"the swap leaves {wsol_delta} extra lamports stranded in wrapped SOL (cap {ATA_RENT_LAMPORTS})"
        )
    for mint, d in by_mint.items():
        if d < 0 and mint != in_mint:
            raise PolicyError(f"the swap would reduce another holding ({mint})")

    if in_mint == NATIVE_MINT:                                 # buy
        got = by_mint.get(out_mint, 0)
        if -sol <= 0:
            raise PolicyError("the buy swap does not spend positive SOL in simulation")
        if -sol > in_amount + slack_lamports:
            raise PolicyError(f"the swap spends {-sol} lamports, more than the {in_amount} ordered (+{slack_lamports} fees and rent)")
        if uses_token_ledger and -sol < in_amount:
            raise PolicyError(f"token-ledger buy spends {-sol} lamports, below ordered {in_amount}")
        if got < min_out:
            raise PolicyError(f"the trading wallet would receive {got} of the token, below the minimum {min_out}")
        sim_out = got
        result = {"sol": sol, "token": got}
    else:                                                      # sell
        spent = -by_mint.get(in_mint, 0)
        if spent <= 0:
            raise PolicyError("the sell swap does not spend positive tokens in simulation")
        if spent > in_amount:
            raise PolicyError(f"the swap sells {spent} tokens, more than the {in_amount} ordered")
        if sol <= 0:
            raise PolicyError(f"the trading wallet would receive {sol} lamports (non-positive) on sell")
        if sol < min_out - slack_lamports:
            raise PolicyError(f"the trading wallet would receive {sol} lamports, below the minimum {min_out}")
        sim_out = sol
        result = {"sol": sol, "token": -spent}

    if quoted_out is not None:
        if not isinstance(quoted_out, int) or isinstance(quoted_out, bool) or quoted_out <= 0:
            raise PolicyError("Jupiter instruction quoted_out must be a positive integer")
        if ix_slippage_bps is not None:
            if not isinstance(ix_slippage_bps, int) or isinstance(ix_slippage_bps, bool) or not (0 <= ix_slippage_bps < 10_000):
                raise PolicyError(f"invalid Jupiter slippage_bps {ix_slippage_bps!r}")
            if ix_slippage_bps > cap_slip:
                raise PolicyError(f"Jupiter slippage {ix_slippage_bps} bps exceeds cap {cap_slip}")
            eff_slip = ix_slippage_bps
        else:
            eff_slip = cap_slip
        onchain_min = (quoted_out * (10_000 - eff_slip)) // 10_000
        if onchain_min < min_out:
            raise PolicyError(
                f"Jupiter on-chain minimum {onchain_min} (quoted_out={quoted_out}, slippage_bps={eff_slip}) "
                f"is below ordered min_out {min_out}"
            )
        min_sim_floor = max(1, (sim_out * (10_000 - cap_slip)) // 10_000)
        if onchain_min < min_sim_floor:
            raise PolicyError(
                f"Jupiter on-chain minimum {onchain_min} (quoted_out={quoted_out}, slippage_bps={eff_slip}) "
                f"is below simulated output floor {min_sim_floor} (sim_out={sim_out}, max_slippage_bps={cap_slip})",
                code="in_flight",
            )
    return result


def _valid_price(p: float | None) -> bool:
    return p is not None and not isinstance(p, bool) and math.isfinite(float(p)) and float(p) > 0.0


def check_value(direction: str, sol_moved: int, token_moved: int, token_decimals: int, token_usd: float | None, sol_usd: float | None,
                min_ratio: float, *, require_sol: bool = False, require_token: bool = False,
                max_buy_lamports: int | None = None, in_lamports: int | None = None) -> float | None:
    """Value out / value in at independent prices (the signer's own Jupiter price query); None if an optional price is
    missing. Always enforces directional simulation & buy-cap bounds even for unpriced memecoins."""
    if direction not in ("buy", "sell"):
        raise PolicyError(f"invalid swap direction {direction!r}")
    sol_ok = _valid_price(sol_usd)
    tok_ok = _valid_price(token_usd)
    if require_sol and not sol_ok:
        raise PolicyError("SOL USD price unavailable for swap value check", code="in_flight")
    if require_token and not tok_ok:
        raise PolicyError("token USD price unavailable for swap value check", code="in_flight")
    if direction == "buy":
        if token_moved <= 0:
            raise PolicyError("buy swap simulated output must be positive")
        spent_lamports = in_lamports if in_lamports is not None else -sol_moved
        if sol_moved >= 0 or spent_lamports <= 0:
            raise PolicyError("buy swap must spend positive SOL")
        if max_buy_lamports is not None and spent_lamports > max_buy_lamports:
            raise PolicyError(f"buy spend {spent_lamports} lamports exceeds max_buy_lamports {max_buy_lamports}")
    else:
        if sol_moved <= 0:
            raise PolicyError("sell swap simulated SOL output must be positive")
        if token_moved <= 0:
            raise PolicyError("sell swap must spend positive tokens")
    if not tok_ok or not sol_ok:
        return None
    tok_value = token_moved / 10 ** token_decimals * float(token_usd)
    sol_value = abs(sol_moved) / 1e9 * float(sol_usd)
    ratio = tok_value / sol_value if direction == "buy" else sol_value / tok_value
    if not math.isfinite(ratio) or ratio < min_ratio:
        raise PolicyError(f"the swap returns {ratio:.0%} of the value it gives (floor {min_ratio:.0%})")
    return ratio
