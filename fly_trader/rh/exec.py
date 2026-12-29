"""The RH executor: thin wrapper over canonical ``fly_trader/evm/exec.py:EvmExecutor`` bound to ``spec_for('rh')``."""
from __future__ import annotations

from dataclasses import dataclass, field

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
    enforce_plan_floor,
    pre_sim_swap,
    read_balances_at,
    settle_tx_core,
)
from ..evm.spec import spec_for
from . import router
from .wallet import KNOWN_TX_PHRASES, FeeTooHigh, NoReceipt, SendFailed  # noqa: F401

TERMINAL = ("done", "failed", "aborted")

__all__ = [
    "ZERO", "REBROADCAST_S", "TERMINAL", "STOP_JOIN_S", "DUPLICATE", "REFUSED",
    "SwapReverted", "PriceRan", "RhRequest", "RhResult", "RhExecutor",
    "_native", "settle_tx", "enforce_plan_floor", "pre_sim_swap", "read_balances_at",
]


@dataclass
class RhRequest:
    kind: str                                  # 'buy' | 'sell' | 'sweep' | 'liquidate'
    token: str                                 # the memecoin (a base asset for 'liquidate')
    quote_asset: str = ZERO                    # the pool's quote (ZERO: native ETH)
    amount_in: int = 0                         # wei for a buy; raw token units otherwise
    slippage_bps: float = 150.0
    max_slippage_bps: float = 300.0
    pool: dict | None = None                   # rh_pools row: currency0/1, fee, tick_spacing, hooks, pool_id
    decision_id: int | None = None
    position_id: int | None = None
    lot_id: int | None = None
    hold_s: float | None = None
    strategy: str | None = None
    forced_kind: str | None = None
    decimals: int = 18
    ref_price: float | None = None             # a buy: its decision's paper fill price (ETH per token)
    retry: int = 0
    add: bool = False


@dataclass
class RhResult:
    request: RhRequest
    ok: bool
    error: str | None = None
    position_id: int | None = None
    realized: float | None = None
    route: str | None = None
    detail: dict = field(default_factory=dict)
    retryable: bool = False


def settle_tx(w, tx: dict) -> None:
    """Settle one of ``w``'s unconfirmed ``rh_txs`` rows safely. Under the wallet's lock."""
    settle_tx_core(
        w, tx,
        tx_table="rh_txs",
        flow_table="rh_wallet_flows",
        confirmations=config.RH_CONFIRMATIONS,
        source="rh_live",
    )


class RhExecutor(EvmExecutor):
    def __init__(self, wallet, planner=None, start: bool = True, recover: bool = True):
        super().__init__(
            spec_for("rh"),
            wallet,
            planner=planner or router.plan_swap,
            start=start,
            recover=recover,
            request_cls=RhRequest,
            result_cls=RhResult,
            native_label="ETH",
            thread_name="rh-exec",
            settle_tx_fn=settle_tx,
        )
