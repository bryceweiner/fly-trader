"""Direct Uniswap v4 swaps through the UniversalRouter on Robinhood Chain (thin wrapper over ``evm/univ4.py``)."""
from __future__ import annotations

from .. import config
from ..evm import univ4 as _core
from ..evm.spec import spec_for
from ..evm.univ4 import (
    DEADLINE_S,
    EXACT_IN_SINGLE,
    EXECUTE_SIG,
    PERMIT2_APPROVE_SIG,
    PERMIT_EXPIRY_S,
    POOL_KEY,
    QUOTE_SINGLE,
    SETTLE_ALL,
    SWAP_EXACT_IN_SINGLE,
    TAKE_ALL,
    V4_SWAP,
    ZERO,
    pool_id,
    quote_calldata,
)

__all__ = [
    "ZERO", "V4_SWAP", "SWAP_EXACT_IN_SINGLE", "SETTLE_ALL", "TAKE_ALL",
    "POOL_KEY", "EXACT_IN_SINGLE", "QUOTE_SINGLE", "EXECUTE_SIG", "PERMIT2_APPROVE_SIG",
    "DEADLINE_S", "PERMIT_EXPIRY_S",
    "pool_key", "pool_id", "swap_calldata", "decode_swap", "quote_calldata", "quote", "permit2_approve_calldata",
]


def pool_key(currency0: str, currency1: str, fee: int = 0, tick_spacing: int = 200, hooks: str | None = None) -> tuple:
    return _core.pool_key(currency0, currency1, fee, tick_spacing, hooks or config.PONS_HOOK)


def swap_calldata(key: tuple, token_in: str, amount_in: int, min_out: int, deadline: int | None = None, hook_data: bytes = b"") -> tuple[bytes, int]:
    return _core.swap_calldata(key, token_in, amount_in, min_out, deadline=deadline, hook_data=hook_data, has_hop_price=False)


def decode_swap(data: bytes) -> dict:
    return _core.decode_swap(data, has_hop_price=False)


def quote(rpc, key: tuple, token_in: str, amount_in: int) -> tuple[int, int]:
    """(amountOut, gasEstimate) from the V4Quoter."""
    return _core.quote(rpc, spec_for("rh"), key, token_in, amount_in)


def permit2_approve_calldata(token: str, amount: int, now_s: int | None = None) -> bytes:
    return _core.permit2_approve_calldata(spec_for("rh"), token, amount, now_s=now_s)
