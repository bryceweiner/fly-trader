"""JSON-RPC for the RH trading path (thin wrapper over ``fly_trader/evm/rpc.py`` bound to ``spec_for('rh')``)."""
from __future__ import annotations

from .. import config
from ..chain.evm import EvmRpc, EvmRpcError  # noqa: F401
from ..evm.rpc import RATE_LIMIT_TRIES, EvmChainRpc, StitchHashMismatchError, _rate_limited  # noqa: F401
from ..evm.spec import spec_for

__all__ = ["RATE_LIMIT_TRIES", "EvmRpc", "EvmRpcError", "StitchHashMismatchError", "_rate_limited", "RhRpc", "logs_rpc"]


class RhRpc(EvmChainRpc):
    """Without an explicit ``url``: ``RH_RPC_URL_TX``, else ``RH_RPC_URL``."""

    def __init__(self, url: str | None = None, chain_id: int | None = None, service: str = "rh_rpc", timeout: float = 20.0):
        super().__init__(spec_for("rh"), url=url, chain_id=chain_id, service=service, timeout=timeout)


def logs_rpc() -> RhRpc:
    """The endpoint for heavy reads (getLogs, tx lookups): ``RH_RPC_URL_LOGS`` when set, else ``RH_RPC_URL``."""
    if config.env_str("ENVIO_API_TOKEN"):
        from .hypersync import HyperRpc, HyperSync
        r: RhRpc = HyperRpc(
            HyperSync(config.env_str("ENVIO_API_TOKEN")),
            url=config.RH_RPC_URL_LOGS or config.RH_RPC_URL,
            service="rh_logs",
        )
    else:
        r = RhRpc(config.RH_RPC_URL_LOGS or config.RH_RPC_URL, service="rh_logs")
    r.blocks = RhRpc(config.RH_RPC_URL_BLOCKS, service="rh_blocks") if config.RH_RPC_URL_BLOCKS else r
    return r
