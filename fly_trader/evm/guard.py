"""Signing guard for any EVM chain spec: live flag, pinned key->address match, expected chain id, withdrawal allowlist."""
from __future__ import annotations

from .. import config
from .spec import EvmChainSpec
from .tx import address_of


class SigningRefused(RuntimeError):
    pass


def load_key(spec: EvmChainSpec) -> bytes:
    env_name = spec._bot_key_env
    raw = (config.env_str(env_name) or "").strip()
    if not raw:
        raise SigningRefused(f"{env_name} is not set")
    h = raw[2:] if raw.lower().startswith("0x") else raw
    try:
        key = bytes.fromhex(h)
    except ValueError:
        raise SigningRefused(f"{env_name} is not hex") from None
    if len(key) != 32:
        raise SigningRefused(f"{env_name} must be 32 bytes")
    return key


def pinned_key(
    spec: EvmChainSpec,
    *,
    forbid_address: str | None = None,
    forbid_key_env: str | None = None,
    forbid_msg: str | None = None,
) -> tuple[bytes, str]:
    key = load_key(spec); addr = address_of(key).lower()
    want = (spec.bot_address() or "").lower()
    if not want:
        raise SigningRefused(f"{spec._bot_address} is not set: the key's address must be pinned")
    if addr != want:
        raise SigningRefused(f"{spec._bot_key_env} derives to {addr}, not {spec._bot_address}")
    forbid = (forbid_address or "").lower()
    if not forbid and forbid_key_env:
        raw = (config.env_str(forbid_key_env) or "").strip()
        if raw:
            hx = raw[2:] if raw.lower().startswith("0x") else raw
            try:
                fk = bytes.fromhex(hx)
            except ValueError:
                fk = b""
            if len(fk) == 32:
                forbid = address_of(fk).lower()
    if forbid and addr == forbid:
        raise SigningRefused(forbid_msg or f"{spec._bot_address} matches forbidden wallet {forbid}")
    return key, addr


def _on_expected_chain(spec: EvmChainSpec, rpc) -> None:
    cid = rpc.chain()
    exp = spec.expected_chain_id()
    if cid != exp:
        raise SigningRefused(f"the RPC is chain {cid}; this install signs only on {exp}")


def check(spec: EvmChainSpec, rpc, **pin_kw) -> tuple[bytes, str]:
    if not spec.live_enabled():
        raise SigningRefused(f"{spec._live_enabled} is off")
    key, addr = pinned_key(spec, **pin_kw)
    _on_expected_chain(spec, rpc)
    return key, addr


def check_withdrawal(spec: EvmChainSpec, rpc, dest: str, **pin_kw) -> tuple[bytes, str]:
    if (dest or "").lower() not in {a.lower() for a in spec.funding_addresses()}:
        raise SigningRefused(f"refusing: {dest} is not one of your {spec._funding_addresses} (.env)")
    key, addr = pinned_key(spec, **pin_kw)
    _on_expected_chain(spec, rpc)
    return key, addr
