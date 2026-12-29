"""Withdraw ETH from the dedicated RH Spot wallet (thin wrapper over ``fly_trader/evm/withdraw.py``)."""
from __future__ import annotations

from ..evm import withdraw as _core
from ..evm.spec import rh_spot_spec
from ..evm.withdraw import WEI, WithdrawRefused
from . import spot_guard

RECEIPT_WAIT_S = _core.RECEIPT_WAIT_S
BOOK = "live_rh_spot"

__all__ = ["WEI", "RECEIPT_WAIT_S", "BOOK", "WithdrawRefused", "destinations", "wallet", "limits", "plan", "book", "settle_pending", "withdraw"]


def destinations() -> list[str]:
    return _core.destinations(rh_spot_spec())


def wallet(to: str, rpc=None):
    from .rpc import RhRpc
    from .spot_wallet import RhSpotWallet
    return _core.wallet(rh_spot_spec(), to, rpc=rpc, guard_mod=spot_guard, wallet_cls=RhSpotWallet, rpc_cls=RhRpc)


def limits(w, to: str) -> dict:
    return _core.limits(rh_spot_spec(), w, to)


def plan(lim: dict, eth: float | None) -> tuple[int, str | None]:
    return _core.plan(rh_spot_spec(), lim, eth)


def _persist_pending_flow(conn, tx_id: int) -> None:
    _core._persist_pending_flow(conn, rh_spot_spec(), tx_id)


def book(conn, tx_id: int, ok: bool) -> None:
    _core.book(conn, rh_spot_spec(), tx_id, ok)


def settle_pending(w) -> list[str]:
    from .spot_exec import settle_tx
    return _core.settle_pending(rh_spot_spec(), w, settle_tx_fn=settle_tx)


def withdraw(eth: float | None, to: str, rpc=None, w=None) -> dict:
    from .rpc import RhRpc
    from .spot_exec import settle_tx
    from .spot_wallet import RhSpotWallet
    return _core.withdraw(
        rh_spot_spec(), eth, to, rpc=rpc, w=w,
        guard_mod=spot_guard, wallet_cls=RhSpotWallet, rpc_cls=RhRpc,
        settle_tx_fn=settle_tx, receipt_wait_s=RECEIPT_WAIT_S,
    )
