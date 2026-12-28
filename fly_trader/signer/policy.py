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
MAX_JUPITER_PLATFORM_FEE_BPS = 100   # 1.0%: blocks abusive platform-fee skimming
MAX_JUPITER_SLIPPAGE_BPS = 1_500     # 15.0%: covers forced exits + retries while blocking 100%-slippage drains
MAX_TOKEN2022_TRANSFER_FEE_BPS = 100 # 1.0%: immutable transfer fee ceiling unless mint is explicitly allowlisted

_ZERO_KEY = bytes(32)


def _disc(name: str) -> bytes:
    return hashlib.sha256(f"global:{name}".encode()).digest()[:8]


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

# SPL Token-2022 ExtensionType discriminators (spl_token_2022::extension::ExtensionType)
T22_EXT_UNINITIALIZED = 0
T22_EXT_TRANSFER_FEE_CONFIG = 1
T22_EXT_DEFAULT_ACCOUNT_STATE = 6
T22_EXT_PERMANENT_DELEGATE = 12
T22_EXT_TRANSFER_HOOK = 14
T22_ACCOUNT_TYPE_MINT = 1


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


@dataclass
class SwapCheck:
    signer_index: int
    fee_payer: Pubkey
    priority_lamports: int
    creates_atas: int
    opens: list[Pubkey] = field(default_factory=list)   # the token accounts its ATA instructions open for the trading wallet
    writable: list[Pubkey] = field(default_factory=list)  # every account the transaction may write (lookup tables resolved)


def check_jupiter_ix(data: bytes, acc: list[Pubkey], trading: Pubkey, *,
                     in_mint: Pubkey | None = None, out_mint: Pubkey | None = None,
                     in_amount: int | None = None,
                     max_platform_fee_bps: int = MAX_JUPITER_PLATFORM_FEE_BPS,
                     max_slippage_bps: int = MAX_JUPITER_SLIPPAGE_BPS) -> None:
    """Validate a Jupiter v6 swap instruction's discriminator, fee/slippage caps, amount, and destination accounts."""
    if len(data) < 8:
        raise PolicyError("Jupiter instruction data too short")
    disc = data[:8]
    if disc not in JUPITER_SWAP_DISCS:
        raise PolicyError(f"Jupiter instruction discriminator {disc.hex()} is not an allowlisted swap")

    if disc == JUP_DISC_ROUTE_V2:
        if len(data) < 34 or len(acc) < 7:
            raise PolicyError("malformed Jupiter route_v2 instruction")
        ix_in, _quoted_out, slip_bps, plat_fee_bps, extra_bps, n_steps = struct.unpack_from("<QQHHHI", data, 8)
        if n_steps == 0 or n_steps > 16 or len(data) < 34 + n_steps:
            raise PolicyError("malformed Jupiter route_v2 route plan")
        user, src, dst, ix_in_m, ix_out_m, in_prog, out_prog = acc[:7]
        if user != trading:
            raise PolicyError("Jupiter route_v2 transfer authority is not the trading wallet")
        if in_prog not in (TOKEN, TOKEN_2022) or out_prog not in (TOKEN, TOKEN_2022):
            raise PolicyError("Jupiter route_v2 uses an unexpected token program")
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
        return

    if disc == JUP_DISC_SHARED_ROUTE_V2:
        if len(data) < 35 or len(acc) < 10:
            raise PolicyError("malformed Jupiter shared_accounts_route_v2 instruction")
        _rid, ix_in, _quoted_out, slip_bps, plat_fee_bps, extra_bps, n_steps = struct.unpack_from("<BQQHHHI", data, 8)
        if n_steps == 0 or n_steps > 16 or len(data) < 35 + n_steps:
            raise PolicyError("malformed Jupiter shared_accounts_route_v2 route plan")
        user, src, dst, ix_in_m, ix_out_m, in_prog, out_prog = acc[1], acc[2], acc[5], acc[6], acc[7], acc[8], acc[9]
        if user != trading:
            raise PolicyError("Jupiter shared_accounts_route_v2 transfer authority is not the trading wallet")
        if in_prog not in (TOKEN, TOKEN_2022) or out_prog not in (TOKEN, TOKEN_2022):
            raise PolicyError("Jupiter shared_accounts_route_v2 uses an unexpected token program")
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
        return

    # v1 route / shared_accounts_route (and *_with_token_ledger variants)
    is_shared = disc in (JUP_DISC_SHARED_ROUTE, JUP_DISC_SHARED_ROUTE_LEDGER)
    has_in_amt = disc in (JUP_DISC_ROUTE, JUP_DISC_SHARED_ROUTE)
    tail_len = 19 if has_in_amt else 11
    min_len = 8 + (1 if is_shared else 0) + 4 + tail_len
    if len(data) < min_len:
        raise PolicyError("malformed Jupiter v1 route instruction")
    n_steps = struct.unpack_from("<I", data, 9 if is_shared else 8)[0]
    if n_steps == 0 or n_steps > 16:
        raise PolicyError("malformed Jupiter v1 route plan")
    if has_in_amt:
        ix_in, _quoted_out, slip_bps, plat_fee_bps = struct.unpack_from("<QQHB", data, len(data) - 19)
        if in_amount is not None and ix_in != in_amount:
            raise PolicyError(f"Jupiter v1 route in_amount {ix_in} != ordered {in_amount}")
    else:
        _quoted_out, slip_bps, plat_fee_bps = struct.unpack_from("<QHB", data, len(data) - 11)
    if plat_fee_bps > max_platform_fee_bps:
        raise PolicyError(f"Jupiter v1 platform fee {plat_fee_bps} bps exceeds cap {max_platform_fee_bps}")
    if slip_bps > max_slippage_bps:
        raise PolicyError(f"Jupiter v1 slippage {slip_bps} bps exceeds cap {max_slippage_bps}")
    if is_shared:
        if len(acc) < 9:
            raise PolicyError("malformed Jupiter shared_accounts_route accounts")
        tok_prog, user, dst, ix_in_m, ix_out_m = acc[0], acc[2], acc[6], acc[7], acc[8]
        if tok_prog not in (TOKEN, TOKEN_2022) or user != trading:
            raise PolicyError("Jupiter shared_accounts_route authority or token program invalid")
        if dst != ata(trading, ix_out_m, tok_prog):
            raise PolicyError("Jupiter shared_accounts_route destination is not the trading wallet's ATA")
        if in_mint is not None and ix_in_m != in_mint:
            raise PolicyError("Jupiter shared_accounts_route input mint mismatch")
        if out_mint is not None and ix_out_m != out_mint:
            raise PolicyError("Jupiter shared_accounts_route output mint mismatch")
    else:
        if len(acc) < 6:
            raise PolicyError("malformed Jupiter route accounts")
        tok_prog, user, _src, user_dst, opt_dst, ix_out_m = acc[:6]
        if tok_prog not in (TOKEN, TOKEN_2022) or user != trading:
            raise PolicyError("Jupiter route authority or token program invalid")
        if opt_dst != JUPITER_V6 and opt_dst != user_dst:
            raise PolicyError("Jupiter route redirects output to a third-party destination account")
        if user_dst != ata(trading, ix_out_m, tok_prog):
            raise PolicyError("Jupiter route destination is not the trading wallet's ATA")
        if out_mint is not None and ix_out_m != out_mint:
            raise PolicyError("Jupiter route output mint mismatch")


def check_token2022_mint(mint: Pubkey, data: bytes, *,
                         allowed_mints: set[str] | tuple[str, ...] | frozenset[str] = (),
                         max_transfer_fee_bps: int = MAX_TOKEN2022_TRANSFER_FEE_BPS) -> None:
    """Screen a Token-2022 mint's TLV extensions before buying. Refuses PermanentDelegate, TransferHook,
    DefaultAccountState::Frozen, and mutable or high TransferFeeConfig unless ``mint`` is explicitly allowlisted."""
    if str(mint) in set(allowed_mints):
        return
    if len(data) == 82:
        return
    if len(data) <= 165 or data[165] != T22_ACCOUNT_TYPE_MINT:
        raise PolicyError(f"Token-2022 mint {mint} has invalid layout (len={len(data)})")
    off = 166
    while off + 4 <= len(data):
        ext_type, ext_len = struct.unpack_from("<HH", data, off)
        off += 4
        if ext_type == T22_EXT_UNINITIALIZED:
            break
        if off + ext_len > len(data):
            raise PolicyError(f"Token-2022 mint {mint} has truncated TLV extension {ext_type}")
        val = bytes(data[off:off + ext_len])
        off += ext_len
        if ext_type == T22_EXT_PERMANENT_DELEGATE:
            if len(val) < 32 or val[:32] != _ZERO_KEY:
                raise PolicyError(f"Token-2022 mint {mint} has PermanentDelegate extension")
        elif ext_type == T22_EXT_TRANSFER_HOOK:
            if len(val) < 64 or val[:32] != _ZERO_KEY or val[32:64] != _ZERO_KEY:
                raise PolicyError(f"Token-2022 mint {mint} has TransferHook extension or hook authority")
        elif ext_type == T22_EXT_DEFAULT_ACCOUNT_STATE:
            if len(val) < 1 or val[0] != 1:
                raise PolicyError(f"Token-2022 mint {mint} has unsafe DefaultAccountState ({val[0] if val else 'empty'})")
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
    else:
        if off < len(data) and any(data[off:]):
            raise PolicyError(f"Token-2022 mint {mint} has trailing non-zero TLV bytes")


def check_swap_static(tx: VersionedTransaction, trading: Pubkey, resolve_alt, max_priority_lamports: int, *,
                      in_mint: Pubkey | None = None, out_mint: Pubkey | None = None,
                      in_amount: int | None = None) -> SwapCheck:
    msg = tx.message
    if not isinstance(msg, MessageV0) and not hasattr(msg, "account_keys"):
        raise PolicyError("not a transaction message")
    static = list(msg.account_keys)
    n_sign = msg.header.num_required_signatures
    try:
        idx = static.index(trading)
    except ValueError:
        raise PolicyError("the trading wallet does not sign this transaction") from None
    if idx != 0 or n_sign != 1:
        raise PolicyError("the trading wallet must be the sole signer and fee payer (index 0)")
    keys = account_keys(msg, resolve_alt) if hasattr(msg, "address_table_lookups") else static
    wsol = ata(trading, NATIVE_MINT)
    cu_limit, cu_price, creates, jup_ixs, opens = 200_000, 0, 0, 0, []
    for ix in msg.instructions:
        prog = static[ix.program_id_index]
        if prog not in SWAP_PROGRAMS:
            raise PolicyError(f"program {prog} is not one a swap may call")
        data = bytes(ix.data); acc = [keys[i] for i in bytes(ix.accounts)]
        tag = data[0] if data else None
        if prog == COMPUTE_BUDGET:
            if tag == 2 and len(data) >= 5:
                cu_limit = struct.unpack("<I", data[1:5])[0]
            elif tag == 3 and len(data) >= 9:
                cu_price = struct.unpack("<Q", data[1:9])[0]
            elif tag not in (1, 4):                        # heap frame, loaded-accounts limit: harmless
                raise PolicyError(f"compute-budget instruction {tag} not expected")
        elif prog == SYSTEM:
            if tag != 2 or len(acc) < 2:                    # only Transfer: wrapping SOL into our own wSOL account
                raise PolicyError("only a SOL wrap into the trading wallet's wSOL account may use the System program")
            if acc[0] != trading or acc[1] != wsol:
                raise PolicyError("a System transfer that is not the trading wallet's own SOL wrap")
        elif prog in (TOKEN, TOKEN_2022):
            if tag == 17:                                    # SyncNative
                continue
            if tag == 9 and len(acc) >= 3:                   # CloseAccount(account, destination, owner)
                if acc[1] != trading or acc[2] != trading:
                    raise PolicyError("a token account close that does not return its rent to the trading wallet")
                continue
            raise PolicyError(f"token instruction {tag} is not part of a swap (transfer, approve, authority changes are refused)")
        elif prog == ATA:
            if tag not in (None, 0, 1) or len(acc) < 3 or acc[2] != trading:   # Create / CreateIdempotent for our wallet
                raise PolicyError("an associated-token-account instruction for another wallet")
            creates += 1
            if acc[1] not in opens:                          # (payer, the account, wallet, mint, ...)
                opens.append(acc[1])
        elif prog == JUPITER_V6:
            check_jupiter_ix(data, acc, trading, in_mint=in_mint, out_mint=out_mint, in_amount=in_amount)
            jup_ixs += 1
    if jup_ixs == 0:
        raise PolicyError("swap transaction contains no Jupiter v6 swap instruction")
    prio = cu_limit * cu_price // 1_000_000
    if prio > max_priority_lamports:
        raise PolicyError(f"priority fee {prio} lamports is above the cap {max_priority_lamports}")
    return SwapCheck(signer_index=idx, fee_payer=static[0], priority_lamports=prio, creates_atas=creates, opens=opens,
                     writable=writable_keys(msg, keys))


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
                       slack_lamports: int) -> dict:
    """The balance changes a simulation produced, against what was ordered. Returns the deltas; raises PolicyError."""
    if (in_mint == NATIVE_MINT) == (out_mint == NATIVE_MINT):
        raise PolicyError("only SOL <-> token swaps are signed")
    if (not isinstance(in_amount, int) or isinstance(in_amount, bool)
            or not isinstance(min_out, int) or isinstance(min_out, bool)):
        raise PolicyError("order amounts must be integers")
    if in_amount <= 0 or min_out <= 0:
        raise PolicyError("an order needs a positive amount and a positive minimum out")
    sol = post.lamports - pre.lamports
    by_mint: dict[Pubkey, int] = {}
    for addr in set(pre.tokens) | set(post.tokens):
        mint = (pre.tokens.get(addr) or post.tokens.get(addr))[0]
        a0 = (pre.tokens.get(addr) or (mint, 0, 0))
        a1 = (post.tokens.get(addr) or (mint, 0, 0))
        if mint == NATIVE_MINT:                               # wrapped SOL counts as SOL: by lamports
            sol += a1[2] - a0[2]
        else:
            by_mint[mint] = by_mint.get(mint, 0) + (a1[1] - a0[1])
            sol += a1[2] - a0[2]                               # rent of token accounts opened or closed
    for mint, d in by_mint.items():
        if d < 0 and mint != in_mint:
            raise PolicyError(f"the swap would reduce another holding ({mint})")
    if in_mint == NATIVE_MINT:                                 # buy
        got = by_mint.get(out_mint, 0)
        if -sol > in_amount + slack_lamports:
            raise PolicyError(f"the swap spends {-sol} lamports, more than the {in_amount} ordered (+{slack_lamports} fees and rent)")
        if got < min_out:
            raise PolicyError(f"the trading wallet would receive {got} of the token, below the minimum {min_out}")
        return {"sol": sol, "token": got}
    spent = -by_mint.get(in_mint, 0)                           # sell
    if spent > in_amount:
        raise PolicyError(f"the swap sells {spent} tokens, more than the {in_amount} ordered")
    if sol < min_out - slack_lamports:
        raise PolicyError(f"the trading wallet would receive {sol} lamports, below the minimum {min_out}")
    return {"sol": sol, "token": -spent}


def _valid_price(p: float | None) -> bool:
    return p is not None and not isinstance(p, bool) and math.isfinite(float(p)) and float(p) > 0.0


def check_value(direction: str, sol_moved: int, token_moved: int, token_decimals: int, token_usd: float | None, sol_usd: float | None,
                min_ratio: float, *, require_sol: bool = False, require_token: bool = False) -> float | None:
    """Value out / value in at independent prices (the signer's own Jupiter price query); None if an optional price is
    missing. Refuses a swap that gives away more than ``1 - min_ratio`` of its value, or lacks required finite prices."""
    sol_ok = _valid_price(sol_usd)
    tok_ok = _valid_price(token_usd)
    if require_sol and not sol_ok:
        raise PolicyError("SOL USD price unavailable for swap value check", code="in_flight")
    if require_token and not tok_ok:
        raise PolicyError("token USD price unavailable for swap value check", code="in_flight")
    if not tok_ok or not sol_ok or token_moved <= 0 or sol_moved == 0:
        return None
    tok_value = token_moved / 10 ** token_decimals * float(token_usd)
    sol_value = abs(sol_moved) / 1e9 * float(sol_usd)
    ratio = tok_value / sol_value if direction == "buy" else sol_value / tok_value
    if not math.isfinite(ratio) or ratio < min_ratio:
        raise PolicyError(f"the swap returns {ratio:.0%} of the value it gives (floor {min_ratio:.0%})")
    return ratio
