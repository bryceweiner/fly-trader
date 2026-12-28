"""Hyperliquid Spot market-data ingestion: dynamic universe sync, native candle backfill, and WS recorder."""
from __future__ import annotations

import importlib

from .backfill import backfill_spot, history_dir, inventory_summary, safe_pair_name, ws_dir
from .schema import HL_SPOT_DDL
from .stream import SpotWsRecorder, main as run_stream, parse_ws_message, parse_ws_messages
from .venue import SpotPairSpec, parse_spot_meta_and_ctxs, persist_spot_universe, sync_spot_universe, ws_url_for_api

_LAZY_SUBMODULES = frozenset({"mr_1h", "mr_train", "mr_session"})

__all__ = [
    "HL_SPOT_DDL",
    "SpotPairSpec",
    "SpotWsRecorder",
    "backfill_spot",
    "history_dir",
    "inventory_summary",
    "mr_1h",
    "mr_session",
    "mr_train",
    "parse_spot_meta_and_ctxs",
    "parse_ws_message",
    "parse_ws_messages",
    "persist_spot_universe",
    "run_stream",
    "safe_pair_name",
    "sync_spot_universe",
    "ws_dir",
    "ws_url_for_api",
]


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
