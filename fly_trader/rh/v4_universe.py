"""Robinhood Chain plain Uniswap v4 pool discovery: thin wrapper over ``fly_trader/evm/v4_universe.py``."""
from __future__ import annotations

import threading

from .. import config
from ..evm import v4_universe as _core
from ..evm.spec import spec_for
from ..evm.v4_universe import (
    BUCKET_S,
    CREATOR_MOVES,
    DYNAMIC_FEE,
    FORGET_S,
    HISTORY_CHUNK,
    KEEP_SWAPS,
    KEYS_STEP,
    MAX_ATTEMPTS,
    MIN_SWAPS,
    RECHECK_S,
    RETEMPLATE_PER_SLOT,
    SLOT_TIMEOUT_S,
    ZERO,
    SlotOver,
    activity,
)
from . import templates, token_check, v4  # noqa: F401

_st = _core._st(spec_for("rh"))
_STASH: dict = _st["stash"]
_ACT: dict[str, list] = _st["act"]
_KNOWN: set[str] = _st["known"]
_SEEN: dict[str, float] = _st["seen"]
_RPC: dict = _st["rpc"]
_RETEMPLATED: dict = _st["retemplated"]


class SlotRpc(_core.SlotRpc):
    def __init__(self, url: str):
        super().__init__(spec_for("rh"), url)


def slot_rpc(deadline: float) -> _core.SlotRpc:
    return _core.slot_rpc(spec_for("rh"), deadline)


def quote_ok_v4(asset: str) -> bool:
    return _core.quote_ok_v4(spec_for("rh"), asset)


def hook_ok(hooks: str | None) -> bool:
    return _core.hook_ok(spec_for("rh"), hooks)


def classify(key: dict, assets: dict[str, dict], pons: dict[str, str]) -> dict | None:
    return _core.classify(spec_for("rh"), key, assets, pons)


def floors() -> tuple[float, float]:
    return _core.floors(spec_for("rh"))


def clears(a: list, bucket: int, token_is_0: bool, qdec: int, base: float) -> tuple[bool, float, float]:
    return _core.clears(spec_for("rh"), a, bucket, token_is_0, qdec, base)


def note(logs: list[dict]) -> None:
    _core.note(spec_for("rh"), logs)


def tally(swaps: list[dict], now: float) -> int:
    return _core.tally(spec_for("rh"), swaps, now)


def save_keys(conn, rpc, inits: list[dict]) -> int:
    return _core.save_keys(conn, rpc, spec_for("rh"), inits)


def discover(conn, now: float) -> dict:
    return _core.discover(conn, spec_for("rh"), now)


def register(conn, key: dict, c: dict, swaps: int) -> None:
    _core.register(conn, spec_for("rh"), key, c, swaps)


def refresh_activity(conn, now: float) -> None:
    _core.refresh_activity(conn, spec_for("rh"), now)


def run_checks(conn, rpc, limit: int | None = None) -> dict:
    return _core.run_checks(conn, rpc, spec_for("rh"), limit=limit, token_check_mod=token_check, templates_mod=templates)


def retemplate(conn, rpc, limit: int = RETEMPLATE_PER_SLOT) -> dict:
    return _core.retemplate(conn, rpc, spec_for("rh"), limit=limit, token_check_mod=token_check, templates_mod=templates)


def go_live(conn, cursor: int) -> int:
    return _core.go_live(conn, spec_for("rh"), cursor)


def slot(deadline: float, now: float | None = None) -> dict:
    return _core.slot(spec_for("rh"), deadline, now=now, token_check_mod=token_check, templates_mod=templates)


def status(conn) -> dict:
    return _core.status(conn, spec_for("rh"))


def import_keys(rpc, stop: threading.Event) -> int:
    return _core.import_keys(spec_for("rh"), rpc, stop)


def backfill_pool(conn, rpc, p: dict, hi: int) -> dict:
    return _core.backfill_pool(conn, rpc, spec_for("rh"), p, hi)


def backfill_history(rpc, stop: threading.Event) -> dict:
    return _core.backfill_history(spec_for("rh"), rpc=rpc, stop=stop)


def backfill_main(stop_event: threading.Event | None = None, keys: bool = True, history: bool = True) -> dict:
    from ..logging_setup import setup
    setup("rh_v4_backfill")
    config.RH_HYPERSYNC_RPM = config.RH_V4_BACKFILL_RPM
    return _core.backfill_main(spec_for("rh"), stop_event=stop_event, keys=keys, history=history)
