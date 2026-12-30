"""Adaptive block-range cursors for Robinhood Chain (``rh_scan``): thin wrapper over ``fly_trader/evm/scan.py``."""
from __future__ import annotations

from ..evm import scan as _core
from ..evm.scan import BACKOFF_S, MIN_RANGE, START_RANGE, is_rate_limit, next_range, shrink  # noqa: F401
from ..evm.spec import spec_for

MAX_RANGE = 20_000
MAX_RANGE_FAST = 50_000
PAUSE_S = 0.8


def fast() -> bool:
    return _core.fast(spec_for("rh"))


def max_range() -> int:
    return _core.max_range(max_range_val=MAX_RANGE, max_range_fast_val=MAX_RANGE_FAST)


def pause() -> None:
    _core.pause(spec_for("rh"), pause_s=PAUSE_S)


def cursor(conn, name: str, default: int) -> tuple[int, int]:
    return _core.cursor(conn, spec_for("rh"), name, default)


def set_cursor(conn, name: str, block: int, rng: int, detail: dict | None = None) -> None:
    _core.set_cursor(conn, spec_for("rh"), name, block, rng, detail)


def grow(rng: int) -> int:
    return min(max_range(), int(rng * 1.5) + 1)
