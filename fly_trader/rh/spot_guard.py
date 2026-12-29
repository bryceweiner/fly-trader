"""Signing guard for the dedicated Robinhood Chain Spot ETH wallet (``live_rh_spot``).

Thin wrapper over ``fly_trader/evm/guard.py`` bound to ``rh_spot_spec()`` and strictly forbidding
collision with ``RH_BOT_ADDRESS`` / ``RH_BOT_PRIVATE_KEY``.
"""
from __future__ import annotations

from .. import config
from ..evm import guard as _core
from ..evm.guard import SigningRefused
from ..evm.spec import rh_spot_spec

__all__ = ["SigningRefused", "load_key", "pinned_key", "_on_expected_chain", "check", "check_withdrawal"]

_FORBID_MSG = "RH_SPOT_BOT_ADDRESS matches memecoin wallet: spot wallet must be separate from the memecoin wallet"


def _pin_kw() -> dict:
    return {
        "forbid_address": config.RH_BOT_ADDRESS,
        "forbid_key_env": "RH_BOT_PRIVATE_KEY",
        "forbid_msg": _FORBID_MSG,
    }


def load_key() -> bytes:
    return _core.load_key(rh_spot_spec())


def pinned_key() -> tuple[bytes, str]:
    """(private key, address) when ``RH_SPOT_BOT_PRIVATE_KEY`` derives to ``RH_SPOT_BOT_ADDRESS`` and is distinct from ``RH_BOT_ADDRESS``."""
    return _core.pinned_key(rh_spot_spec(), **_pin_kw())


def _on_expected_chain(rpc) -> None:
    _core._on_expected_chain(rh_spot_spec(), rpc)


def check(rpc) -> tuple[bytes, str]:
    """(private key, address) when RH Spot signing is allowed; raises ``SigningRefused`` otherwise."""
    return _core.check(rh_spot_spec(), rpc, **_pin_kw())


def check_withdrawal(rpc, dest: str) -> tuple[bytes, str]:
    """(private key, address) for a withdrawal from the RH Spot wallet to ``dest``."""
    return _core.check_withdrawal(rh_spot_spec(), rpc, dest, **_pin_kw())
