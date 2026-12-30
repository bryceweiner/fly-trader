"""KyberSwap aggregator on Robinhood Chain: thin wrapper over ``fly_trader/evm/kyber.py``."""
from __future__ import annotations

from collections.abc import Iterable

import httpx

from .. import config
from ..evm import kyber as _K
from ..evm.kyber import (
    BUILD_DRIFT_BPS,
    DEADLINE_S,
    MAX_SLIPPAGE_BPS,
    MIN_SLIPPAGE_BPS,
    NATIVE,
    SWAP_SIG,
    SWAP_SIMPLE_SIG,
    ZERO,
    KyberError,
    _DESC,
    _big,
    _same,
    clamp_slippage,
    decode_desc,
    decode_swap_call,
    min_received,
    verify_calldata,
)
from ..evm.spec import spec_for

__all__ = [
    "ZERO", "NATIVE", "MIN_SLIPPAGE_BPS", "MAX_SLIPPAGE_BPS", "BUILD_DRIFT_BPS", "DEADLINE_S",
    "_DESC", "SWAP_SIG", "SWAP_SIMPLE_SIG", "KyberError", "Kyber",
    "_same", "_big", "clamp_slippage", "min_received", "_allowed_router",
    "decode_desc", "decode_swap_call", "verify_calldata", "check_build",
]


def _allowed_router(addr: str | None, expected: str | None = None) -> str:
    return _K._allowed_router(addr, expected or config.KYBER_ROUTER)


def check_build(
    built: dict,
    route: dict,
    account: str,
    slippage_bps: float,
    *,
    min_out_floor: int | None = None,
    expected_router: str | None = None,
    allowed_routers: Iterable[str] | None = None,
    allowed_call_targets: Iterable[str] | None = None,
) -> None:
    _K.check_build(
        built, route, account, slippage_bps,
        min_out_floor=min_out_floor,
        expected_router=config.KYBER_ROUTER if (expected_router is None and allowed_routers is None) else expected_router,
        allowed_routers=allowed_routers,
        allowed_call_targets=allowed_call_targets,
        native_label="ETH",
    )


class Kyber(_K.Kyber):
    def __init__(self, base: str | None = None, client: httpx.Client | None = None):
        super().__init__(spec_for("rh"), base=base, client=client, service="kyber")
