"""The ``rh_stream`` worker: thin wrapper over ``fly_trader/evm/stream.py`` bound to ``spec_for('rh')``."""
from __future__ import annotations

import subprocess
import threading
import time

from ..evm import stream as _core
from ..evm.spec import spec_for
from ..evm.stream import BACKFILL_RANGES, FACTS_EVERY_S, LIVE_LAG_BLOCKS, RPC_CATCHUP_S, SLOW_EVERY_S  # noqa: F401
from . import index, minutes, prefetch, prices, scan
from .rpc import logs_rpc  # noqa: F401

_st = _core._st(spec_for("rh"))
_SLOW: dict = _st["slow"]
_V4: dict = _st["v4"]
_FACTS: dict = _st["facts"]
_CORPUS: dict = _st["corpus"]


def _status(**kv) -> None:
    _core._status(spec_for("rh"), **kv)


def _head(rpc) -> int:
    return _core._head(rpc)


def corpus_apart() -> dict:
    from . import corpus
    return _core.corpus_apart(spec_for("rh"), due_fn=corpus.due, popen_fn=subprocess.Popen)


def _stop_corpus() -> None:
    _core._stop_corpus(spec_for("rh"))


def _orders_pending() -> bool:
    return _core._orders_pending(spec_for("rh"))


def facts_apart() -> dict:
    return _core.facts_apart(spec_for("rh"), popen_fn=subprocess.Popen, monotonic_fn=time.monotonic)


def v4_slot(out: dict, now: float | None = None) -> dict:
    from . import v4_universe
    return _core.v4_slot(
        spec_for("rh"), out, now=now,
        slot_fn=v4_universe.slot,
        facts_fn=facts_apart,
        status_fn=_status,
        orders_pending_fn=_orders_pending,
        hypersync_down_fn=prefetch.hypersync_down,
    )


def one_pass(rpc, skill=None) -> dict:
    from . import meta, v4_universe, wallet_skill
    return _core.one_pass(
        spec_for("rh"), rpc, skill=skill,
        head_fn=_head,
        prefetch_fetch_fn=prefetch.fetch,
        hypersync_down_fn=prefetch.hypersync_down,
        prefetch_status_fn=prefetch.status,
        index_run_fn=index.run_once,
        prices_run_fn=prices.run_once,
        skill_daily_fn=wallet_skill.daily,
        skill_load_fn=wallet_skill.load_today,
        minutes_run_fn=minutes.run_once,
        v4_note_fn=v4_universe.note,
        meta_run_fn=meta.run_once,
        corpus_apart_fn=corpus_apart,
        status_fn=_status,
    )


def _wait_s(written_through: int | None, now: float | None = None) -> float:
    return _core._wait_s(spec_for("rh"), written_through, now=now)


def main(stop_event: threading.Event | None = None) -> None:
    from . import curves
    _core.main(spec_for("rh"), stop_event=stop_event, on_start=curves.start)


def status() -> dict:
    return _core.status(spec_for("rh"))


if __name__ == "__main__":
    main()
    time.sleep(0)
