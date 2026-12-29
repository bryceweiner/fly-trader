"""Montra LaunchRouter single-pool exact-input quoting and swapping on Elysium (no Permit2 required)."""
from __future__ import annotations

import time

from .. import config
from ..evm import abi, kyber as K, univ4 as U

POOL_KEY = "(address,address,uint24,int24,address)"
QUOTE_SIG = f"quoteExactIn({POOL_KEY},bool,uint128)"
SWAP_STRUCT = f"({POOL_KEY},bool,uint128,uint128,address,uint256)"
SWAP_SIG = f"swapExactIn({SWAP_STRUCT})"
DEADLINE_S = 180


def quote_calldata(key: tuple, token_in: str, amount_in: int) -> bytes:
    if isinstance(amount_in, bool) or not isinstance(amount_in, int) or amount_in <= 0:
        raise ValueError("amount_in must be a positive integer")
    tin = token_in.lower()
    if tin not in (key[0], key[1]):
        raise ValueError("token_in is not in the pool")
    zfo = tin == key[0]
    return abi.encode_call(QUOTE_SIG, key, zfo, amount_in)


def quote(rpc, key: tuple, token_in: str, amount_in: int, router_addr: str | None = None) -> int:
    """Exact output after all Montra hook + LP + anti-snipe fees via eth_call."""
    addr = (router_addr or config.MONTRA_ROUTER).lower()
    out = rpc.eth_call(addr, "0x" + quote_calldata(key, token_in, amount_in).hex())
    res = int(abi.decode(["uint256"], bytes.fromhex(out[2:]))[0])
    if res <= 0:
        raise ValueError(f"non-positive LaunchRouter quote output: {res}")
    return res


def swap_calldata(key: tuple, token_in: str, amount_in: int, min_out: int, recipient: str,
                  deadline: int | None = None) -> tuple[bytes, int]:
    tin = token_in.lower()
    if tin not in (key[0], key[1]):
        raise ValueError("token_in is not in the pool")
    zfo = tin == key[0]
    if isinstance(amount_in, bool) or isinstance(min_out, bool) or not (0 < amount_in < 2 ** 128 and 0 < min_out < 2 ** 128):
        raise ValueError("amounts out of positive uint128 range")
    dl = deadline if deadline is not None else int(time.time()) + DEADLINE_S
    data = abi.encode_call(SWAP_SIG, (key, zfo, amount_in, min_out, recipient.lower(), int(dl)))
    return data, (amount_in if tin == U.ZERO else 0)


def decode_swap(data: bytes) -> dict:
    (key, zfo, amt, mn, rcpt, dl), = abi.decode_call_exact(SWAP_SIG, data)
    return {"key": key, "zero_for_one": zfo, "amount_in": amt, "min_out": mn, "recipient": rcpt, "deadline": dl}


def build_plan(rpc, pool: dict, account: str, tin: str, tout: str, amount_in: int, slippage_bps: float,
               router_addr: str | None = None):
    from ..evm.router import Call, Plan
    if isinstance(amount_in, bool) or not isinstance(amount_in, int) or amount_in <= 0:
        raise ValueError("amount_in must be a positive integer")
    key = U.pool_key(pool["currency0"], pool["currency1"], pool.get("fee", 0x800000), pool.get("tick_spacing", 200), pool.get("hooks"))
    if {tin, tout} != {key[0], key[1]}:
        return None
    addr = (router_addr or config.MONTRA_ROUTER).lower()
    exp = quote(rpc, key, tin, amount_in, router_addr=addr)
    mn = K.min_received(exp, slippage_bps)
    if mn <= 0:
        raise ValueError("computed min_out must be positive")
    data, value = swap_calldata(key, tin, amount_in, mn, account)
    approvals = [] if tin == U.ZERO else [(tin, addr, amount_in)]
    return Plan("atomic_lr", tin, tout, amount_in, exp, mn, Call(addr, data, value),
                approvals=approvals, pre_calls=[], gas_hint=None, quote={"launch_router_quote": str(exp)})
