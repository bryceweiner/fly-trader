"""Wallet skill on Robinhood Chain: thin wrapper over ``fly_trader/evm/wallet_skill.py``."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from .. import config
from ..evm import wallet_skill as _core
from ..evm.spec import spec_for

ROOT = config.CORPUS_DIR / config.RH_DIR_NAME
DAY_DIR = ROOT / "wallet_day"
SKILL_DIR = ROOT / "wallet_skill"
MATURE_DIR = ROOT / "mature"
FEAT_DIR = ROOT / "features_mature"
_TODAY: dict = _core._TODAY.setdefault("rh", {"key": None, "table": None})


def skill_version() -> str:
    return _core.skill_version(spec_for("rh"))


def legs(conn, d: date):
    return _core.legs(conn, spec_for("rh"), d)


def build_wallet_day(d: date) -> int:
    return _core.build_wallet_day(spec_for("rh"), d, day_dir=DAY_DIR, mat_dir=MATURE_DIR, feat_dir=FEAT_DIR)


def write_table(d: date) -> bool:
    return _core.write_table(spec_for("rh"), d, day_dir=DAY_DIR, skill_dir=SKILL_DIR)


def table_for(d: date) -> dict | None:
    return _core.table_for(spec_for("rh"), d, skill_dir=SKILL_DIR)


def load_today() -> dict | None:
    return _core.load_today(spec_for("rh"), skill_dir=SKILL_DIR)


def window_ready(d: date, L: int) -> bool:
    return _core.window_ready(spec_for("rh"), d, L, day_dir=DAY_DIR)


def daily(through: date | None = None) -> int:
    return _core.daily(spec_for("rh"), through=through, day_dir=DAY_DIR, skill_dir=SKILL_DIR)


def path_of(d: date) -> Path:
    return SKILL_DIR / f"{d.isoformat()}.parquet"
