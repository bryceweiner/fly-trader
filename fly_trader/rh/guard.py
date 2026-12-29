"""Signing guard for the Robinhood Chain memecoin bot wallet (thin wrapper over ``fly_trader/evm/guard.py``)."""
from __future__ import annotations

from ..evm import guard as _core
from ..evm.guard import SigningRefused
from ..evm.spec import spec_for

__all__ = ["SigningRefused", "load_key", "pinned_key", "_on_expected_chain", "check", "check_withdrawal"]


def load_key() -> bytes:
    return _core.load_key(spec_for("rh"))


def pinned_key() -> tuple[bytes, str]:
    """(private key, address) when RH_BOT_PRIVATE_KEY is set and derives to RH_BOT_ADDRESS (no RPC needed)."""
    return _core.pinned_key(spec_for("rh"))


def _on_expected_chain(rpc) -> None:
    _core._on_expected_chain(spec_for("rh"), rpc)


def check(rpc) -> tuple[bytes, str]:
    """(private key, address) when signing is allowed; raises ``SigningRefused`` with the reason otherwise."""
    return _core.check(spec_for("rh"), rpc)


def check_withdrawal(rpc, dest: str) -> tuple[bytes, str]:
    """(private key, address) for a withdrawal to ``dest`` (must be in ``RH_FUNDING_ADDRESSES``)."""
    return _core.check_withdrawal(spec_for("rh"), rpc, dest)
