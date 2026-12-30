"""The dedicated RH Spot ETH wallet: thin subclass of ``fly_trader/evm/wallet.py:EvmWallet`` bound to ``rh_spot_spec()``."""
from __future__ import annotations

from ..evm import wallet as _core
from ..evm.spec import rh_spot_spec
from ..evm.wallet import (
    FINALITY_BLOCKS,
    GAS_MARGIN_ADD,
    GAS_MARGIN_DEN,
    GAS_MARGIN_NUM,
    KNOWN_TX_PHRASES,
    MAX_UINT,
    UNSETTLED_STATUSES,
    EvmWallet,
    FeeTooHigh,
    NonceBlocked,
    NoReceipt,
    SendFailed,
    chain_lock,
)
from . import spot_guard
from .wallet import wallet_lock

RECEIPT_POLL_S = 1.0
_DEFAULT_POLL_S = 1.0

__all__ = [
    "RhSpotWallet",
    "KNOWN_TX_PHRASES",
    "UNSETTLED_STATUSES",
    "FeeTooHigh",
    "NonceBlocked",
    "NoReceipt",
    "SendFailed",
    "wallet_lock",
    "chain_lock",
    "GAS_MARGIN_NUM",
    "GAS_MARGIN_DEN",
    "GAS_MARGIN_ADD",
    "RECEIPT_POLL_S",
    "MAX_UINT",
    "FINALITY_BLOCKS",
]


class RhSpotWallet(EvmWallet):
    """Dedicated RH Spot wallet persisting every transaction strictly to ``rh_spot_txs``."""

    def __init__(self, rpc, key: bytes | None = None, address: str | None = None):
        super().__init__(rh_spot_spec(), rpc, key=key, address=address, guard_mod=spot_guard)

    def _receipt_poll_s(self) -> float:
        return RECEIPT_POLL_S if RECEIPT_POLL_S != _DEFAULT_POLL_S else _core.RECEIPT_POLL_S
