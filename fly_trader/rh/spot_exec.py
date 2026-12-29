"""The RH Spot executor: thin wrapper over ``fly_trader/evm/exec.py:EvmExecutor`` bound to ``rh_spot_spec()``."""
from __future__ import annotations

from .. import config
from ..evm.exec import (
    DUPLICATE,
    REBROADCAST_S,
    REFUSED,
    STOP_JOIN_S,
    ZERO,
    EvmExecutor,
    PriceRan,
    SwapReverted,
    _native,
    settle_tx_core,
)
from ..evm.spec import rh_spot_spec
from . import mr_1h, router
from .exec import TERMINAL, RhRequest, RhResult

__all__ = [
    "RhSpotExecutor",
    "RhRequest",
    "RhResult",
    "SwapReverted",
    "PriceRan",
    "ZERO",
    "REBROADCAST_S",
    "TERMINAL",
    "STOP_JOIN_S",
    "DUPLICATE",
    "REFUSED",
    "_native",
    "settle_tx",
]


def _spot_pre_buy_gate(conn, _req) -> str | None:
    ok_live, why_live, _dep = mr_1h.can_trade_live(conn)
    return None if ok_live else f"training wheels: {why_live}"


def settle_tx(w, tx: dict) -> None:
    """Settle one unconfirmed ``rh_spot_txs`` row safely. Under the wallet's lock."""
    settle_tx_core(
        w, tx,
        tx_table="rh_spot_txs",
        flow_table="rh_spot_wallet_flows",
        confirmations=config.RH_CONFIRMATIONS,
        source="rh_spot_live",
    )


class RhSpotExecutor(EvmExecutor):
    def __init__(self, wallet, planner=None, start: bool = True, recover: bool = True):
        super().__init__(
            rh_spot_spec(),
            wallet,
            planner=planner or router.plan_swap,
            start=start,
            recover=recover,
            pre_buy_gate=_spot_pre_buy_gate,
            request_cls=RhRequest,
            result_cls=RhResult,
            native_label="ETH",
            extra_refused=("training wheels:",),
            thread_name="rh-spot-exec",
            settle_tx_fn=settle_tx,
        )
