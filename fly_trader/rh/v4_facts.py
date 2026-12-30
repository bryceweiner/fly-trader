"""Robinhood Chain plain v4 launch facts: thin wrapper over ``fly_trader/evm/v4_facts.py``."""
from __future__ import annotations

import time
from datetime import datetime

from .. import config
from ..evm import v4_facts as _core
from ..evm.spec import spec_for
from ..evm.v4_facts import (
    AFTER_INIT,
    AFTER_L,
    BIG,
    CODE_BATCH,
    DEAD,
    EARLY_H,
    FIELDS,
    LAG_BLOCKS,
    MARKET_PAYEES,
    MAX_COINS,
    MIN_SHARE,
    RETRY_H,
    RUN_S,
    SLOT_CALLS,
    SLOT_S,
    SLOT_WAIT_S,
    WALLET_CODE,
    WINDOWS,
    ZERO,
    block_time,
)
from . import hypersync  # noqa: F401

_SLOT: dict = _core._slot_state(spec_for("rh"))
LOCK = config.DATA_DIR / ".rh_v4_facts.lock"


class Codes(_core.Codes):
    def __init__(self, rpc):
        super().__init__(rpc, config.V4_POOL_MANAGER.lower())


def launch(token: str, rows: list[tuple], codes: _core.Codes) -> dict | None:
    return _core.launch(token, rows, codes, config.V4_POOL_MANAGER.lower())


def find_launch(rpc, codes: _core.Codes, token: str, init: int, head: int) -> dict | None:
    return _core.find_launch(rpc, codes, token, init, head, config.V4_POOL_MANAGER.lower())


def first_swap(rpc, pools: list[str], lo: int, head: int) -> dict | None:
    return _core.first_swap(rpc, pools, lo, head, config.V4_POOL_MANAGER.lower())


def facts(rpc, codes: _core.Codes, c: dict, head: int) -> dict:
    return _core.facts(rpc, codes, c, head, spec_for("rh"))


def check_creator_safe(conn, rpc, token: str, creator: str | None) -> bool:
    return _core.check_creator_safe(conn, rpc, spec_for("rh"), token, creator)


def write(conn, token: str, f: dict) -> bool:
    return _core.write(conn, spec_for("rh"), token, f)


def note_failure(conn, token: str, why: str) -> None:
    _core.note_failure(conn, spec_for("rh"), token, why)


def due(conn, limit: int = MAX_COINS, now: datetime | None = None) -> list[dict]:
    return _core.due(conn, spec_for("rh"), limit=limit, now=now)


def live_trouble(conn) -> str | None:
    return _core.live_trouble(conn, spec_for("rh"))


def _minute_written(end: int) -> bool:
    return _core._minute_written(spec_for("rh"), end)


def _slot(live: bool = False, clock=time.time, sleep=time.sleep) -> None:
    _core._slot(spec_for("rh"), live=live, clock=clock, sleep=sleep, minute_written_fn=_minute_written)


def run_once(limit: int = MAX_COINS) -> dict:
    hypersync._pace = _slot
    return _core.run_once(spec_for("rh"), limit=limit, slot_fn=_slot)


def run_locked(limit: int = MAX_COINS) -> dict:
    return _core.run_locked(spec_for("rh"), limit=limit, lock_path=LOCK, run_once_fn=run_once)
