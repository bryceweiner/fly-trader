"""Direct Uniswap v4 swaps through UniversalRouter + V4Quoter + Permit2.

Supports both standard v4 ``ExactInputSingleParams`` (RH) and the Elysium UniversalRouter build
(``has_hop_price=True``) which expects ``uint256 minHopPriceX36`` before ``hookData`` (0 disables per-hop check).
"""
from __future__ import annotations

import time

from ..chain.evm import keccak256
from . import abi
from .spec import EvmChainSpec

ZERO = "0x" + "00" * 20
V4_SWAP = 0x10
SWAP_EXACT_IN_SINGLE, SETTLE_ALL, TAKE_ALL = 0x06, 0x0C, 0x0F
POOL_KEY = "(address,address,uint24,int24,address)"
EXACT_IN_SINGLE = f"({POOL_KEY},bool,uint128,uint128,bytes)"
EXACT_IN_SINGLE_HP = f"({POOL_KEY},bool,uint128,uint128,uint256,bytes)"
QUOTE_SINGLE = f"({POOL_KEY},bool,uint128,bytes)"
EXECUTE_SIG = "execute(bytes,bytes[],uint256)"
PERMIT2_APPROVE_SIG = "approve(address,address,uint160,uint48)"
DEADLINE_S = 180
PERMIT_EXPIRY_S = 600


def pool_key(currency0: str, currency1: str, fee: int = 0, tick_spacing: int = 200, hooks: str | None = None) -> tuple:
    c0, c1 = currency0.lower(), currency1.lower()
    if int(c0, 16) >= int(c1, 16):
        raise ValueError("currency0 must sort below currency1")
    return (c0, c1, int(fee), int(tick_spacing), (hooks or ZERO).lower())


def pool_id(key: tuple) -> str:
    return "0x" + keccak256(abi.encode([POOL_KEY], [key])).hex()


def swap_calldata(key: tuple, token_in: str, amount_in: int, min_out: int, deadline: int | None = None,
                  hook_data: bytes = b"", *, has_hop_price: bool = False) -> tuple[bytes, int]:
    tin = token_in.lower()
    if tin not in (key[0], key[1]):
        raise ValueError("token_in is not in the pool")
    zero_for_one = tin == key[0]
    tout = key[1] if zero_for_one else key[0]
    if isinstance(amount_in, bool) or isinstance(min_out, bool) or not (0 < amount_in < 2 ** 128 and 0 < min_out < 2 ** 128):
        raise ValueError("amounts out of positive uint128 range")
    actions = bytes([SWAP_EXACT_IN_SINGLE, SETTLE_ALL, TAKE_ALL])
    p0 = abi.encode([EXACT_IN_SINGLE_HP], [(key, zero_for_one, amount_in, min_out, 0, hook_data)]) if has_hop_price \
        else abi.encode([EXACT_IN_SINGLE], [(key, zero_for_one, amount_in, min_out, hook_data)])
    params = [p0, abi.encode(["address", "uint256"], [tin, amount_in]), abi.encode(["address", "uint256"], [tout, min_out])]
    inp = abi.encode(["bytes", "bytes[]"], [actions, params])
    dl = deadline if deadline is not None else int(time.time()) + DEADLINE_S
    data = abi.encode_call(EXECUTE_SIG, bytes([V4_SWAP]), [inp], dl)
    return data, (amount_in if tin == ZERO else 0)


def decode_swap(data: bytes, *, has_hop_price: bool = False) -> dict:
    commands, inputs, deadline = abi.decode_call_exact(EXECUTE_SIG, data)
    if commands != bytes([V4_SWAP]) or len(inputs) != 1:
        raise ValueError("not a single V4_SWAP")
    actions, params = abi.decode(["bytes", "bytes[]"], inputs[0])
    if len(abi.encode(["bytes", "bytes[]"], [actions, params])) != len(inputs[0]):
        raise ValueError("trailing bytes in V4_SWAP input")
    if actions != bytes([SWAP_EXACT_IN_SINGLE, SETTLE_ALL, TAKE_ALL]) or len(params) != 3:
        raise ValueError("unexpected v4 actions")
    if has_hop_price:
        (key, zfo, amt, mn, hop_px, hook_data), = abi.decode([EXACT_IN_SINGLE_HP], params[0])
    else:
        (key, zfo, amt, mn, hook_data), = abi.decode([EXACT_IN_SINGLE], params[0])
        hop_px = None
    settle = abi.decode(["address", "uint256"], params[1]); take = abi.decode(["address", "uint256"], params[2])
    out = {"key": key, "zero_for_one": zfo, "amount_in": amt, "min_out": mn, "settle": settle, "take": take, "deadline": deadline}
    if has_hop_price:
        out["min_hop_price_x36"] = hop_px
    return out


def quote_calldata(key: tuple, token_in: str, amount_in: int, hook_data: bytes = b"") -> bytes:
    if isinstance(amount_in, bool) or not isinstance(amount_in, int) or amount_in <= 0:
        raise ValueError("amount_in must be a positive integer")
    tin = token_in.lower()
    if tin not in (key[0], key[1]):
        raise ValueError("token_in is not in the pool")
    zfo = tin == key[0]
    return abi.encode_call(f"quoteExactInputSingle({QUOTE_SINGLE})", (key, zfo, amount_in, hook_data))


def quote(rpc, spec: EvmChainSpec, key: tuple, token_in: str, amount_in: int) -> tuple[int, int]:
    out = rpc.eth_call(spec.v4_quoter(), "0x" + quote_calldata(key, token_in, amount_in).hex())
    a, g = abi.decode(["uint256", "uint256"], bytes.fromhex(out[2:]))
    if a <= 0:
        raise ValueError(f"non-positive quote output: {a}")
    return a, g


def permit2_approve_calldata(spec: EvmChainSpec, token: str, amount: int, now_s: int | None = None) -> bytes:
    if isinstance(amount, bool) or not isinstance(amount, int) or not 0 < amount < 2 ** 160:
        raise ValueError("Permit2 amounts are uint160 and must be exact")
    exp = (int(time.time()) if now_s is None else now_s) + PERMIT_EXPIRY_S
    return abi.encode_call(PERMIT2_APPROVE_SIG, token.lower(), spec.universal_router(), amount, exp)
