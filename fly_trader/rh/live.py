"""The Robinhood Chain fly's live book (``live_rh``): thin subclass of ``fly_trader/evm/live.py:EvmLiveMirror``."""
from __future__ import annotations

import logging

from ..agent.live_mirror import GAP_MAX, GAP_TRADES, MARK_WAIT_S, SWEEP_S  # noqa: F401
from ..evm import live as _core
from ..evm.live import RECONCILE_S, RECOVER_S, SWEEP_GIVE_UP, EvmLiveMirror  # noqa: F401
from ..evm.spec import spec_for
from ..markets import RH, RH_CIRCUIT  # noqa: F401
from . import accounting as A
from .exec import ZERO, RhExecutor, RhRequest  # noqa: F401

log = logging.getLogger(__name__)
BOOK, MIRROR = RH.live_book, RH.fly_book


def pool_of(conn, pool_id: str | None) -> dict | None:
    return _core.pool_of(conn, spec_for("rh"), pool_id)


class RhLiveMirror(EvmLiveMirror):
    book, mirror_book, market = BOOK, MIRROR, RH
    SOURCE, WALLET, LOG_NAME, ORDER, WHAT = "rh_live", "wallet_eth", "live rh", "intent", "live RH"
    log = log
    _request_cls = RhRequest

    def __init__(self, horizon_s: float | None = None, executor: RhExecutor | None = None):
        if executor is None:
            from .rpc import RhRpc
            from .wallet import RhWallet
            executor = RhExecutor(RhWallet(RhRpc()))
        super().__init__(spec_for("rh"), horizon_s=horizon_s, executor=executor)

    def _base_mark(self, conn, asset: str | None) -> tuple[float | None, bool]:
        return A.base_mark(conn, asset)

    def _open_lots(self, conn) -> list[dict]:
        return A.open_lots(conn)

    def _asset_decimals(self, conn, asset: str) -> int:
        return A._decimals(conn, asset)

    def _reconcile_wallet(self, conn) -> dict:
        return A.reconcile(conn, self.wallet)

    def _wealth_calc(self, conn, native: int, reserved: int, prices: dict, resqs, fees) -> dict:
        return A.wealth(conn, native, reserved, prices, resqs, fees)

    def _mark_wait_s(self) -> float:
        return MARK_WAIT_S

    def _sweep_give_up(self) -> int:
        return SWEEP_GIVE_UP

    def _reconcile_s(self) -> float:
        return RECONCILE_S
