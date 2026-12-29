"""EIP-1559 (type-2) transactions for Robinhood Chain: RLP, the signing hash, secp256k1 signatures and sender recovery.

Signed with ``coincurve`` (libsecp256k1: deterministic RFC 6979 nonces, low-s) over keccak(0x02 ‖ rlp(fields)); the
wire form is 0x02 ‖ rlp(fields + [yParity, r, s]) and the hash is keccak of it. Checked against viem's serializer
(tests/vectors/evm_tx_v1.json) — the repo carries no web3/eth_account next to a hot key.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import coincurve

from ..chain.evm import keccak256

SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


# ---------------------------------------------------------------- RLP
def _int_bytes(n: int) -> bytes:
    if n < 0:
        raise ValueError("RLP cannot encode a negative integer")
    return b"" if n == 0 else n.to_bytes((n.bit_length() + 7) // 8, "big")


def rlp_encode(item) -> bytes:
    """RLP of bytes / int / nested lists (ints as minimal big-endian, 0 as the empty string)."""
    if isinstance(item, int):
        item = _int_bytes(item)
    if isinstance(item, (bytes, bytearray)):
        b = bytes(item)
        if len(b) == 1 and b[0] < 0x80:
            return b
        return _len_prefix(len(b), 0x80) + b
    if isinstance(item, (list, tuple)):
        body = b"".join(rlp_encode(x) for x in item)
        return _len_prefix(len(body), 0xC0) + body
    raise TypeError(f"cannot RLP-encode {type(item).__name__}")


def _len_prefix(n: int, offset: int) -> bytes:
    if n < 56:
        return bytes([offset + n])
    ln = _int_bytes(n)
    return bytes([offset + 55 + len(ln)]) + ln


MAX_RLP_DEPTH = 64


def rlp_decode(data: bytes):
    """Strict Ethereum Yellow-Paper canonical RLP decoder."""
    buf = bytes(data)
    if not buf:
        raise ValueError("empty RLP")
    item, end = _rlp_decode_at(buf, 0, 0)
    if end != len(buf):
        raise ValueError("trailing RLP bytes")
    return item


def _rlp_decode_at(buf: bytes, i: int, depth: int):
    if depth > MAX_RLP_DEPTH:
        raise ValueError("RLP nesting too deep")
    n_buf = len(buf)
    if i >= n_buf:
        raise ValueError("truncated RLP")
    p = buf[i]
    if p < 0x80:
        return buf[i:i + 1], i + 1
    if p < 0xB8:
        n = p - 0x80
        start = i + 1
        end = start + n
        if end > n_buf:
            raise ValueError("truncated RLP string")
        if n == 1 and buf[start] < 0x80:
            raise ValueError("non-canonical single-byte RLP string")
        return buf[start:end], end
    if p < 0xC0:
        ll = p - 0xB7
        len_start = i + 1
        len_end = len_start + ll
        if len_end > n_buf:
            raise ValueError("truncated RLP string length")
        if buf[len_start] == 0:
            raise ValueError("non-canonical RLP string length (leading zero)")
        n = int.from_bytes(buf[len_start:len_end], "big")
        if n < 56:
            raise ValueError("non-canonical RLP string length (< 56)")
        end = len_end + n
        if end > n_buf:
            raise ValueError("truncated RLP string")
        return buf[len_end:end], end
    if p < 0xF8:
        n = p - 0xC0
        start = i + 1
        end = start + n
        if end > n_buf:
            raise ValueError("truncated RLP list")
    else:
        ll = p - 0xF7
        len_start = i + 1
        len_end = len_start + ll
        if len_end > n_buf:
            raise ValueError("truncated RLP list length")
        if buf[len_start] == 0:
            raise ValueError("non-canonical RLP list length (leading zero)")
        n = int.from_bytes(buf[len_start:len_end], "big")
        if n < 56:
            raise ValueError("non-canonical RLP list length (< 56)")
        start = len_end
        end = start + n
        if end > n_buf:
            raise ValueError("truncated RLP list")
    out = []
    cur = start
    while cur < end:
        x, cur = _rlp_decode_at(buf, cur, depth + 1)
        out.append(x)
    if cur != end:
        raise ValueError("RLP list element overrun")
    return out, end


# ---------------------------------------------------------------- EIP-1559
def _addr_bytes(a: str | None) -> bytes:
    if a is None or a == "":
        return b""                                  # contract creation (never used here)
    h = a[2:] if a.startswith("0x") else a
    if len(h) != 40:
        raise ValueError(f"not an address: {a!r}")
    return bytes.fromhex(h)


@dataclass(frozen=True)
class Eip1559Tx:
    chain_id: int
    nonce: int
    max_priority_fee_per_gas: int
    max_fee_per_gas: int
    gas: int
    to: str
    value: int = 0
    data: bytes = b""
    access_list: list = field(default_factory=list)

    def fields(self) -> list:
        al = [[_addr_bytes(a), [bytes.fromhex(k[2:]) for k in keys]] for a, keys in self.access_list]
        return [self.chain_id, self.nonce, self.max_priority_fee_per_gas, self.max_fee_per_gas, self.gas, _addr_bytes(self.to),
                self.value, bytes(self.data), al]

    def signing_hash(self) -> bytes:
        return keccak256(b"\x02" + rlp_encode(self.fields()))


@dataclass(frozen=True)
class SignedTx:
    tx: Eip1559Tx
    y_parity: int
    r: int
    s: int
    raw: bytes

    @property
    def hash(self) -> str:
        return "0x" + keccak256(self.raw).hex()

    @property
    def raw_hex(self) -> str:
        return "0x" + self.raw.hex()


def address_of(private_key: bytes) -> str:
    """The lowercase 0x address of a 32-byte secp256k1 private key."""
    pub = coincurve.PrivateKey(private_key).public_key.format(compressed=False)[1:]
    return "0x" + keccak256(pub)[-20:].hex()


def sign(tx: Eip1559Tx, private_key: bytes) -> SignedTx:
    if tx.max_priority_fee_per_gas > tx.max_fee_per_gas:
        raise ValueError("priority fee above the max fee")
    sig = coincurve.PrivateKey(private_key).sign_recoverable(tx.signing_hash(), hasher=None)
    r, s, v = int.from_bytes(sig[:32], "big"), int.from_bytes(sig[32:64], "big"), sig[64]
    if s > SECP256K1_N // 2:                         # libsecp256k1 already normalises; refuse rather than send a malleable one
        raise ValueError("high-s signature")
    raw = b"\x02" + rlp_encode(tx.fields() + [v, r, s])
    return SignedTx(tx, v, r, s, raw)


def _validate_sig(y_parity: int, r: int, s: int) -> None:
    if y_parity not in (0, 1):
        raise ValueError(f"invalid y_parity: {y_parity}")
    if not (1 <= r < SECP256K1_N):
        raise ValueError("signature r out of range")
    if not (1 <= s <= SECP256K1_N // 2):
        raise ValueError("signature s out of low-s range")


def _dec_uint(b) -> int:
    if not isinstance(b, (bytes, bytearray)):
        raise ValueError("expected bytes RLP field")
    if b and b[0] == 0:
        raise ValueError("non-canonical RLP integer (leading zero)")
    return int.from_bytes(b, "big")


def decode_raw(raw: bytes) -> SignedTx:
    """Parse a signed type-2 transaction (the inverse of ``sign``), enforcing canonical RLP."""
    raw = bytes(raw)
    if not raw or raw[0] != 0x02:
        raise ValueError("not a type-2 transaction")
    f = rlp_decode(raw[1:])
    if not isinstance(f, list) or len(f) != 12:
        raise ValueError("a type-2 transaction has 12 fields")
    if not isinstance(f[5], (bytes, bytearray)) or len(f[5]) not in (0, 20):
        raise ValueError(f"invalid recipient length: {len(f[5]) if isinstance(f[5], (bytes, bytearray)) else type(f[5]).__name__}")
    if not isinstance(f[7], (bytes, bytearray)):
        raise ValueError("invalid tx data field")
    if not isinstance(f[8], list):
        raise ValueError("invalid access_list")
    al = []
    for entry in f[8]:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError("invalid access_list entry")
        a, keys = entry
        if not isinstance(a, (bytes, bytearray)) or len(a) != 20 or not isinstance(keys, list):
            raise ValueError("invalid access_list address or keys")
        k_hex = []
        for k in keys:
            if not isinstance(k, (bytes, bytearray)) or len(k) != 32:
                raise ValueError("invalid access_list storage key")
            k_hex.append("0x" + bytes(k).hex())
        al.append(("0x" + bytes(a).hex(), k_hex))
    to_addr = "0x" + bytes(f[5]).hex() if f[5] else ""
    tx = Eip1559Tx(
        chain_id=_dec_uint(f[0]), nonce=_dec_uint(f[1]),
        max_priority_fee_per_gas=_dec_uint(f[2]), max_fee_per_gas=_dec_uint(f[3]),
        gas=_dec_uint(f[4]), to=to_addr, value=_dec_uint(f[6]),
        data=bytes(f[7]), access_list=al,
    )
    y_parity, r, s = _dec_uint(f[9]), _dec_uint(f[10]), _dec_uint(f[11])
    _validate_sig(y_parity, r, s)
    return SignedTx(tx, y_parity, r, s, raw)


def recover_sender(stx: SignedTx) -> str:
    _validate_sig(stx.y_parity, stx.r, stx.s)
    sig = stx.r.to_bytes(32, "big") + stx.s.to_bytes(32, "big") + bytes([stx.y_parity])
    pub = coincurve.PublicKey.from_signature_and_message(sig, stx.tx.signing_hash(), hasher=None).format(compressed=False)[1:]
    return "0x" + keccak256(pub)[-20:].hex()
