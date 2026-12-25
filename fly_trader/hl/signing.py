"""Hyperliquid L1 EIP-712 phantomAgent signer, canonical MessagePack encoder, and deterministic 128-bit ``cloid``.

Uses only packages already in ``pyproject.toml`` (``coincurve`` for secp256k1, ``pycryptodome`` via
``fly_trader.chain.evm.keccak256``) — zero extra runtime dependencies required.
"""
from __future__ import annotations

import hashlib
import struct
from decimal import Decimal, InvalidOperation
from typing import Any

from coincurve import PrivateKey
from Crypto.Hash import keccak as _keccak


def keccak256(data: bytes) -> bytes:
    h = _keccak.new(digest_bits=256)
    h.update(data)
    return h.digest()

DOMAIN_TYPEHASH = keccak256(b"EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)")
AGENT_TYPEHASH = keccak256(b"Agent(string source,bytes32 connectionId)")
EXCHANGE_DOMAIN_SEPARATOR = keccak256(
    DOMAIN_TYPEHASH
    + keccak256(b"Exchange")
    + keccak256(b"1")
    + (1337).to_bytes(32, "big")
    + bytes(32)  # verifyingContract = 0x0000...0000
)


# ---------------------------------------------------------------- canonical MessagePack encoder
def pack_msgpack(obj: Any) -> bytes:
    """Minimal canonical MessagePack serializer preserving dict key insertion order (Hyperliquid L1 signing spec)."""
    buf = bytearray()
    _pack_into(buf, obj)
    return bytes(buf)


def _pack_into(buf: bytearray, obj: Any) -> None:
    if obj is None:
        buf.append(0xC0)
    elif isinstance(obj, bool):
        buf.append(0xC3 if obj else 0xC2)
    elif isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            buf.append(obj)
        elif -32 <= obj < 0:
            buf.append(0x100 + obj)
        elif 0 <= obj <= 0xFF:
            buf.extend((0xCC, obj))
        elif 0 <= obj <= 0xFFFF:
            buf.append(0xCD); buf.extend(struct.pack(">H", obj))
        elif 0 <= obj <= 0xFFFFFFFF:
            buf.append(0xCE); buf.extend(struct.pack(">I", obj))
        elif 0 <= obj <= 0xFFFFFFFFFFFFFFFF:
            buf.append(0xCF); buf.extend(struct.pack(">Q", obj))
        elif -128 <= obj < 0:
            buf.append(0xD0); buf.extend(struct.pack(">b", obj))
        elif -32768 <= obj < 0:
            buf.append(0xD1); buf.extend(struct.pack(">h", obj))
        elif -2147483648 <= obj < 0:
            buf.append(0xD2); buf.extend(struct.pack(">i", obj))
        elif -9223372036854775808 <= obj < 0:
            buf.append(0xD3); buf.extend(struct.pack(">q", obj))
        else:
            raise ValueError(f"int out of msgpack range: {obj}")
    elif isinstance(obj, str):
        raw = obj.encode("utf-8")
        n = len(raw)
        if n <= 31:
            buf.append(0xA0 | n)
        elif n <= 0xFF:
            buf.extend((0xD9, n))
        elif n <= 0xFFFF:
            buf.append(0xDA); buf.extend(struct.pack(">H", n))
        else:
            buf.append(0xDB); buf.extend(struct.pack(">I", n))
        buf.extend(raw)
    elif isinstance(obj, (bytes, bytearray)):
        raw = bytes(obj)
        n = len(raw)
        if n <= 0xFF:
            buf.extend((0xC4, n))
        elif n <= 0xFFFF:
            buf.append(0xC5); buf.extend(struct.pack(">H", n))
        else:
            buf.append(0xC6); buf.extend(struct.pack(">I", n))
        buf.extend(raw)
    elif isinstance(obj, (list, tuple)):
        n = len(obj)
        if n <= 15:
            buf.append(0x90 | n)
        elif n <= 0xFFFF:
            buf.append(0xDC); buf.extend(struct.pack(">H", n))
        else:
            buf.append(0xDD); buf.extend(struct.pack(">I", n))
        for item in obj:
            _pack_into(buf, item)
    elif isinstance(obj, dict):
        n = len(obj)
        if n <= 15:
            buf.append(0x80 | n)
        elif n <= 0xFFFF:
            buf.append(0xDE); buf.extend(struct.pack(">H", n))
        else:
            buf.append(0xDF); buf.extend(struct.pack(">I", n))
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"msgpack action dict keys must be str, got {type(k).__name__}")
            _pack_into(buf, k)
            _pack_into(buf, v)
    else:
        raise TypeError(f"unsupported msgpack type for Hyperliquid action: {type(obj).__name__}")


# ---------------------------------------------------------------- wire formatting & deterministic cloid
def float_to_wire(x: float | Decimal | str) -> str:
    """Hyperliquid canonical decimal string: no trailing zeros, no exponent, ``-0`` normalized to ``0``."""
    try:
        d = x if isinstance(x, Decimal) else Decimal(str(x))
    except InvalidOperation as e:
        raise ValueError(f"invalid numeric wire value {x!r}") from e
    if not d.is_finite():
        raise ValueError(f"non-finite numeric wire value {x!r}")
    if d == 0:
        return "0"
    d = d.normalize()
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def make_cloid(run_id: str, strategy: str, asset_idx: int, signal_ts_ms: int, leg_idx: int = 0, seq: int = 0) -> str:
    """Deterministic 128-bit hex client order ID (``0x`` + 32 hex chars = 16 bytes) per Hyperliquid spec."""
    material = f"{run_id}|{strategy}|{int(asset_idx)}|{int(signal_ts_ms)}|{int(leg_idx)}|{int(seq)}".encode("utf-8")
    return "0x" + hashlib.sha256(material).hexdigest()[:32]


def is_valid_cloid(cloid: str) -> bool:
    if not isinstance(cloid, str) or len(cloid) != 34 or not cloid.startswith("0x"):
        return False
    try:
        int(cloid[2:], 16)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------- key handling & EIP-712 phantomAgent signing
def _key_bytes(private_key_hex: str) -> bytes:
    clean = (private_key_hex or "").strip()
    if clean.startswith(("0x", "0X")):
        clean = clean[2:]
    if len(clean) != 64:
        raise ValueError("private key must be 32-byte hex (64 chars)")
    return bytes.fromhex(clean)


def address_from_key(private_key_hex: str) -> str:
    """Derive lowercase Ethereum address from a 32-byte secp256k1 hex private key."""
    pk = PrivateKey(_key_bytes(private_key_hex))
    pub_uncompressed = pk.public_key.format(compressed=False)  # 65 bytes: 0x04 || X || Y
    return "0x" + keccak256(pub_uncompressed[1:])[-20:].hex()


def action_connection_id(
    action: dict[str, Any],
    nonce: int,
    vault_address: str | None = None,
    expires_after: int | None = None,
) -> bytes:
    """Compute Hyperliquid ``connectionId = keccak256(msgpack(action) || u64_be(nonce) || vault || [expires])``."""
    data = bytearray(pack_msgpack(action))
    data.extend(struct.pack(">Q", int(nonce)))
    if vault_address:
        clean = vault_address[2:] if vault_address.startswith(("0x", "0X")) else vault_address
        raw = bytes.fromhex(clean)
        if len(raw) != 20:
            raise ValueError(f"vault_address must be 20 bytes, got {len(raw)}")
        data.append(0x01)
        data.extend(raw)
    else:
        data.append(0x00)
    if expires_after is not None:
        data.append(0x00)
        data.extend(struct.pack(">Q", int(expires_after)))
    return keccak256(bytes(data))


def agent_eip712_digest(connection_id: bytes, is_mainnet: bool) -> bytes:
    """EIP-712 digest for Hyperliquid ``Agent(source, connectionId)`` under the Exchange(chainId=1337) domain."""
    if len(connection_id) != 32:
        raise ValueError("connection_id must be 32 bytes")
    source = b"a" if is_mainnet else b"b"
    struct_hash = keccak256(AGENT_TYPEHASH + keccak256(source) + connection_id)
    return keccak256(b"\x19\x01" + EXCHANGE_DOMAIN_SEPARATOR + struct_hash)


def sign_l1_action(
    private_key_hex: str,
    action: dict[str, Any],
    nonce: int,
    *,
    vault_address: str | None = None,
    expires_after: int | None = None,
    is_mainnet: bool = True,
) -> dict[str, Any]:
    """Sign any Hyperliquid L1 exchange action and return ``{"r": "0x...", "s": "0x...", "v": 27|28}``."""
    conn_id = action_connection_id(action, nonce, vault_address=vault_address, expires_after=expires_after)
    digest = agent_eip712_digest(conn_id, is_mainnet=is_mainnet)
    pk = PrivateKey(_key_bytes(private_key_hex))
    sig = pk.sign_recoverable(digest, hasher=None)  # 65 bytes: r[32] || s[32] || rec_id[1]
    return {
        "r": "0x" + sig[:32].hex(),
        "s": "0x" + sig[32:64].hex(),
        "v": 27 + sig[64],
    }


def recover_l1_signer(
    action: dict[str, Any],
    nonce: int,
    signature: dict[str, Any],
    *,
    vault_address: str | None = None,
    expires_after: int | None = None,
    is_mainnet: bool = True,
) -> str:
    """Recover the signer address from a Hyperliquid L1 signature (for tests & verification)."""
    from coincurve import PublicKey

    conn_id = action_connection_id(action, nonce, vault_address=vault_address, expires_after=expires_after)
    digest = agent_eip712_digest(conn_id, is_mainnet=is_mainnet)
    r_b = bytes.fromhex(signature["r"][2:]).rjust(32, b"\x00")
    s_b = bytes.fromhex(signature["s"][2:]).rjust(32, b"\x00")
    v_b = int(signature["v"]) - 27
    if v_b not in (0, 1):
        raise ValueError(f"invalid recovery id derived from v={signature['v']}")
    pub = PublicKey.from_signature_and_message(r_b + s_b + bytes([v_b]), digest, hasher=None)
    return "0x" + keccak256(pub.format(compressed=False)[1:])[-20:].hex()


# ---------------------------------------------------------------- exact action payload builders (canonical key order)
def build_order_action(
    asset_idx: int,
    is_buy: bool,
    limit_px_wire: str,
    sz_wire: str,
    reduce_only: bool,
    tif: str,
    cloid: str,
    grouping: str = "na",
) -> dict[str, Any]:
    """Build Hyperliquid ``order`` action with exact field order ``a, b, p, s, r, t, c``."""
    if tif not in ("Alo", "Ioc", "Gtc"):
        raise ValueError(f"invalid tif {tif!r}; expected Alo, Ioc, or Gtc")
    if not is_valid_cloid(cloid):
        raise ValueError(f"invalid 128-bit cloid {cloid!r}")
    return {
        "type": "order",
        "orders": [{
            "a": int(asset_idx),
            "b": bool(is_buy),
            "p": str(limit_px_wire),
            "s": str(sz_wire),
            "r": bool(reduce_only),
            "t": {"limit": {"tif": tif}},
            "c": cloid.lower(),
        }],
        "grouping": grouping,
    }


def build_cancel_by_cloid_action(asset_idx: int, cloid: str) -> dict[str, Any]:
    if not is_valid_cloid(cloid):
        raise ValueError(f"invalid 128-bit cloid {cloid!r}")
    return {
        "type": "cancelByCloid",
        "cancels": [{"asset": int(asset_idx), "cloid": cloid.lower()}],
    }


def build_cancel_action(asset_idx: int, oid: int) -> dict[str, Any]:
    return {
        "type": "cancel",
        "cancels": [{"a": int(asset_idx), "o": int(oid)}],
    }


def build_schedule_cancel_action(time_ms: int | None) -> dict[str, Any]:
    """Dead-man's switch payload (``time_ms`` >= now + 5000, or ``None`` to clear)."""
    if time_ms is None:
        return {"type": "scheduleCancel"}
    return {"type": "scheduleCancel", "time": int(time_ms)}


def build_update_leverage_action(asset_idx: int, is_cross: bool, leverage: int) -> dict[str, Any]:
    return {
        "type": "updateLeverage",
        "asset": int(asset_idx),
        "isCross": bool(is_cross),
        "leverage": int(leverage),
    }
