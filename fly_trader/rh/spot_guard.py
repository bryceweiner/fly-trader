"""Signing guard for the dedicated Robinhood Chain Spot ETH wallet (``live_rh_spot``).

Nothing signs an RH Spot transaction unless every check here passes, every time (not once at start):
- ``RH_SPOT_LIVE_ENABLED`` is on — except a withdrawal to one of the operator's own ``RH_SPOT_FUNDING_ADDRESSES``
  (``check_withdrawal``);
- the RPC answers the chain id this install expects (``RH_EXPECTED_CHAIN_ID``: 4663, or 46630 with ``RH_TESTNET``);
- ``RH_SPOT_BOT_PRIVATE_KEY`` is set, derives to ``RH_SPOT_BOT_ADDRESS``, and is STRICTLY distinct from
  ``RH_BOT_ADDRESS`` (the spot executor can never sign with the memecoin wallet).
"""
from __future__ import annotations

from .. import config
from .tx import address_of


class SigningRefused(RuntimeError):
    pass


def load_key() -> bytes:
    raw = (config.env_str("RH_SPOT_BOT_PRIVATE_KEY") or "").strip()
    if not raw:
        raise SigningRefused("RH_SPOT_BOT_PRIVATE_KEY is not set")
    h = raw[2:] if raw.lower().startswith("0x") else raw
    try:
        key = bytes.fromhex(h)
    except ValueError:
        raise SigningRefused("RH_SPOT_BOT_PRIVATE_KEY is not hex") from None
    if len(key) != 32:
        raise SigningRefused("RH_SPOT_BOT_PRIVATE_KEY must be 32 bytes")
    return key


def pinned_key() -> tuple[bytes, str]:
    """(private key, address) when ``RH_SPOT_BOT_PRIVATE_KEY`` derives to ``RH_SPOT_BOT_ADDRESS`` and is distinct from ``RH_BOT_ADDRESS`` (or derived ``RH_BOT_PRIVATE_KEY``)."""
    key = load_key()
    addr = address_of(key).lower()
    want = (config.RH_SPOT_BOT_ADDRESS or "").lower()
    if not want:
        raise SigningRefused("RH_SPOT_BOT_ADDRESS is not set: the spot key's address must be pinned")
    if addr != want:
        raise SigningRefused(f"RH_SPOT_BOT_PRIVATE_KEY derives to {addr}, not RH_SPOT_BOT_ADDRESS")
    meme_addr = (config.RH_BOT_ADDRESS or "").lower()
    if not meme_addr:
        meme_raw = (config.env_str("RH_BOT_PRIVATE_KEY") or "").strip()
        if meme_raw:
            meme_hex = meme_raw[2:] if meme_raw.lower().startswith("0x") else meme_raw
            try:
                meme_key = bytes.fromhex(meme_hex)
            except ValueError:
                meme_key = b""
            if len(meme_key) == 32:
                meme_addr = address_of(meme_key).lower()
    if meme_addr and addr == meme_addr:
        raise SigningRefused("RH_SPOT_BOT_ADDRESS matches memecoin wallet: spot wallet must be separate from the memecoin wallet")
    return key, addr


def _on_expected_chain(rpc) -> None:
    cid = rpc.chain()
    if cid != config.RH_EXPECTED_CHAIN_ID:
        raise SigningRefused(f"the RPC is chain {cid}; this install signs only on {config.RH_EXPECTED_CHAIN_ID}")


def check(rpc) -> tuple[bytes, str]:
    """(private key, address) when RH Spot signing is allowed; raises ``SigningRefused`` otherwise."""
    if not config.RH_SPOT_LIVE_ENABLED:
        raise SigningRefused("RH_SPOT_LIVE_ENABLED is off")
    key, addr = pinned_key()
    _on_expected_chain(rpc)
    return key, addr


def check_withdrawal(rpc, dest: str) -> tuple[bytes, str]:
    """(private key, address) for a withdrawal from the RH Spot wallet to ``dest``: every check except
    ``RH_SPOT_LIVE_ENABLED``, and ``dest`` must be listed in ``RH_SPOT_FUNDING_ADDRESSES``. Refuses if the key matches
    ``RH_BOT_ADDRESS``."""
    if (dest or "").lower() not in {a.lower() for a in config.RH_SPOT_FUNDING_ADDRESSES}:
        raise SigningRefused(f"refusing: {dest} is not one of your RH_SPOT_FUNDING_ADDRESSES (.env)")
    key, addr = pinned_key()
    meme_addr = (config.RH_BOT_ADDRESS or "").lower()
    if meme_addr and addr == meme_addr:
        raise SigningRefused("refusing: spot wallet matches RH_BOT_ADDRESS")
    _on_expected_chain(rpc)
    return key, addr
