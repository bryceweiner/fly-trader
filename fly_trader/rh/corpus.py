"""Robinhood Chain training corpus: thin wrapper over ``fly_trader/evm/corpus.py``."""
from __future__ import annotations

from datetime import date

from ..evm import corpus as _core
from ..evm.corpus import AGG_COLS, RH_AGG_VERSION, _quiet  # noqa: F401
from ..evm.spec import spec_for
from .wallet_skill import FEAT_DIR, MATURE_DIR


def aggregate(d: date) -> int:
    return _core.aggregate(spec_for("rh"), d, mat_dir=MATURE_DIR)


def _meta_extra() -> tuple[dict, dict, dict]:
    return _core._meta_extra(spec_for("rh"))


def build_day(d: date, meta: tuple | None = None) -> int:
    return _core.build_day(spec_for("rh"), d, meta=meta, mat_dir=MATURE_DIR, feat_dir=FEAT_DIR)


def part_current(path) -> bool:
    return _core.part_current(spec_for("rh"), path, src_dir=MATURE_DIR)


def complete_through() -> date | None:
    return _core.complete_through(spec_for("rh"))


def run_once(max_days: int = 3) -> dict:
    return _core.run_once(spec_for("rh"), max_days=max_days)


def due(days: int = 3) -> bool:
    return _core.due(spec_for("rh"), days=days)


def run_locked(max_days: int = 3) -> dict:
    return _core.run_locked(spec_for("rh"), max_days=max_days)
