"""Single-query live prefetch on Robinhood Chain: thin wrapper over ``fly_trader/evm/prefetch.py``."""
from __future__ import annotations

from ..db.apilog import record_event
from ..evm import prefetch as _core
from ..evm.prefetch import (
    COOLDOWN_S,
    LIVE_TRIES,
    RPC_SPAN,
    RPC_SPAN_MIN,
    _sets,
    _too_big,
    covered,
    matches,
)
from ..evm.spec import spec_for
from .rpc import RhRpc

_STATE: dict = _core._st(spec_for("rh"))


class Prefetch(_core.Prefetch):
    def __init__(self, rpc, lo: int, hi: int, logs: list[dict], times: dict[int, int], sels: list[dict], source: str,
                 blocks: dict[int, dict] | None = None):
        super().__init__(rpc, lo, hi, logs, times, sels, source, blocks=blocks, rpc_cls=RhRpc)


def hypersync_down() -> bool:
    return _core.hypersync_down(spec_for("rh"))


def status() -> dict:
    return _core.status(spec_for("rh"))


def _failed(e: Exception) -> None:
    _core._failed(spec_for("rh"), e, record_event_fn=record_event)


def _recovered() -> None:
    _core._recovered(spec_for("rh"), record_event_fn=record_event)


def selections(conn) -> list[dict]:
    return _core.selections(conn, spec_for("rh"))


def fetch(rpc, lo: int, hi: int) -> _core.Prefetch:
    return _core.fetch(
        spec_for("rh"), rpc, lo, hi,
        selections_fn=selections, rpc_cls=RhRpc, record_event_fn=record_event,
    )
