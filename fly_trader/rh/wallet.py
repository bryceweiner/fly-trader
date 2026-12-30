"""The RH bot wallet: thin subclass of ``fly_trader/evm/wallet.py:EvmWallet`` sharing the unified ``WalletLock`` registry."""
from __future__ import annotations

from ..evm import wallet as _core
from ..evm.spec import spec_for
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
    WalletLock,
    _calldata,
    _mark_tx_replaced,
    assert_send_allowed,
    chain_lock,
    compute_cancel_fees,
    confirmed_receipt,
    is_confirmed_replaced,
    is_deterministic_send_rejection,
    verify_recent_mined,
)
from . import guard

RECEIPT_POLL_S = 1.0
_DEFAULT_POLL_S = 1.0

__all__ = [
    "RhWallet", "WalletLock", "wallet_lock", "chain_lock",
    "GAS_MARGIN_NUM", "GAS_MARGIN_DEN", "GAS_MARGIN_ADD", "RECEIPT_POLL_S",
    "MAX_UINT", "FINALITY_BLOCKS", "UNSETTLED_STATUSES", "KNOWN_TX_PHRASES",
    "FeeTooHigh", "SendFailed", "NonceBlocked", "NoReceipt",
    "assert_send_allowed", "compute_cancel_fees", "confirmed_receipt",
    "is_confirmed_replaced", "is_deterministic_send_rejection", "verify_recent_mined",
    "_calldata", "_mark_tx_replaced",
]


def wallet_lock(address: str) -> WalletLock:
    """Unified per-address ``WalletLock`` in ``evm.wallet._LOCKS`` (keyed by ``('rh', address.lower())``)."""
    return _core.wallet_lock("rh", address)


class RhWallet(EvmWallet):
    def __init__(self, rpc, key: bytes | None = None, address: str | None = None):
        super().__init__(spec_for("rh"), rpc, key=key, address=address, guard_mod=guard)

    def _receipt_poll_s(self) -> float:
        return RECEIPT_POLL_S if RECEIPT_POLL_S != _DEFAULT_POLL_S else _core.RECEIPT_POLL_S
