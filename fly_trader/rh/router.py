"""One swap's transaction plan on Robinhood Chain: thin wrapper over ``fly_trader/evm/router.py``."""
from __future__ import annotations

from ..evm import router as _core
from ..evm.router import Call, NoRoute, Plan, _is_native  # noqa: F401
from ..evm.spec import spec_for
from . import kyber as K, univ4 as U  # noqa: F401


def plan_swap(
    account: str,
    token_in: str,
    token_out: str,
    amount_in: int,
    slippage_bps: float,
    *,
    kyber: K.Kyber | None = None,
    rpc=None,
    pool: dict | None = None,
) -> Plan:
    return _core.plan_swap(
        spec_for("rh"), account, token_in, token_out, amount_in, slippage_bps,
        kyber=kyber, rpc=rpc, pool=pool,
    )
