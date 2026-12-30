"""Block -> time on Robinhood Chain: thin wrapper over ``fly_trader/evm/blocktime.py``."""
from __future__ import annotations

from ..evm import blocktime as _core
from ..evm.blocktime import HDR_MAX, SAMPLE, _from_starts  # noqa: F401
from . import scan

BATCH = 100
_CACHE: dict[str, dict] = _core._CACHE


def _cache_for(rpc) -> dict | None:
    return _core._cache_for(rpc, cache=_CACHE)


def evict_from(block_num: int, rpc=None) -> int:
    return _core.evict_from(block_num, rpc, cache=_CACHE)


def _fetch(rpc, blocks: list[int], cache: dict[int, int]) -> None:
    _core._fetch(rpc, blocks, cache, batch_size=BATCH, pause_fn=scan.pause)


def times(rpc, lo: int, hi: int, wanted: list[int], sample: int = SAMPLE) -> dict[int, float]:
    return _core.times(rpc, lo, hi, wanted, sample=sample, batch_size=BATCH, pause_fn=scan.pause, cache=_CACHE)
