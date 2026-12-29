"""Withdraw ETH from the RH bot wallet (thin wrapper over ``fly_trader/evm/withdraw.py``)."""
from __future__ import annotations

from ..evm import withdraw as _core
from ..evm.spec import spec_for
from ..evm.withdraw import WEI, WithdrawRefused
from . import guard

RECEIPT_WAIT_S = _core.RECEIPT_WAIT_S

__all__ = ["WEI", "RECEIPT_WAIT_S", "WithdrawRefused", "destinations", "wallet", "limits", "plan", "book", "settle_pending", "withdraw"]


def destinations() -> list[str]:
    return _core.destinations(spec_for("rh"))


def wallet(to: str, rpc=None):
    from .rpc import RhRpc
    from .wallet import RhWallet
    return _core.wallet(spec_for("rh"), to, rpc=rpc, guard_mod=guard, wallet_cls=RhWallet, rpc_cls=RhRpc)


def limits(w, to: str) -> dict:
    return _core.limits(spec_for("rh"), w, to)


def plan(lim: dict, eth: float | None) -> tuple[int, str | None]:
    return _core.plan(spec_for("rh"), lim, eth)


def _persist_pending_flow(conn, tx_id: int) -> None:
    _core._persist_pending_flow(conn, spec_for("rh"), tx_id)


def book(conn, tx_id: int, ok: bool) -> None:
    _core.book(conn, spec_for("rh"), tx_id, ok)


def settle_pending(w) -> list[str]:
    from .exec import settle_tx
    return _core.settle_pending(spec_for("rh"), w, settle_tx_fn=settle_tx)


def withdraw(eth: float | None, to: str, rpc=None, w=None) -> dict:
    from .exec import settle_tx
    from .rpc import RhRpc
    from .wallet import RhWallet
    return _core.withdraw(
        spec_for("rh"), eth, to, rpc=rpc, w=w,
        guard_mod=guard, wallet_cls=RhWallet, rpc_cls=RhRpc,
        settle_tx_fn=settle_tx, receipt_wait_s=RECEIPT_WAIT_S,
    )
