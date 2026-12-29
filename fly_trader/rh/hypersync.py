"""Envio HyperSync client and stitch-verified ``HyperRpc`` for Robinhood Chain.

Thin wrapper delegating to canonical ``fly_trader/evm/hypersync.py`` and ``fly_trader/evm/rpc.py`` while
preserving module-level ``_pace`` hookability for ``rh/v4_facts.py``.
"""
from __future__ import annotations

import logging

import httpx

from .. import config
from ..evm import hypersync as _core_hs, rpc as _core_rpc
from ..evm.hypersync import (
    _LAST,
    _PACE_LOCK,
    LIVE_SPAN,
    LIVE_TIMEOUT_S,
    LOG_FIELDS,
    TRIES,
    HyperSyncError,
    _topics,
    selection,
    to_rpc_log,
)
from ..evm.spec import spec_for
from .rpc import RhRpc

log = logging.getLogger(__name__)

__all__ = [
    "LOG_FIELDS", "TRIES", "LIVE_TIMEOUT_S", "LIVE_SPAN",
    "_PACE_LOCK", "_LAST", "_pace", "HyperSyncError", "_topics",
    "to_rpc_log", "selection", "HyperSync", "HyperRpc", "RhRpc",
]


def _pace(live: bool = False) -> None:
    """Shared Envio HyperSync pacer across all EVM chains (overrideable per-process by ``rh/v4_facts.py``)."""
    _core_hs.pace(live=live)


class HyperSync(_core_hs.HyperSync):
    def __init__(self, token: str, url: str | None = None, client: httpx.Client | None = None):
        super().__init__(token, url or config.RH_HYPERSYNC_URL, service="rh_hypersync", client=client)

    def _pace(self, live: bool = False) -> None:
        _pace(live=live)


class HyperRpc(_core_rpc.HyperRpc, RhRpc):
    """An ``RhRpc`` whose log reads come from HyperSync up to archive height, and RPC beyond with stitch verification."""

    def __init__(self, hs: HyperSync, **kw):
        RhRpc.__init__(self, **kw)
        self.spec = spec_for("rh")
        self.hs = hs
