"""The RH bot wallet's key and tiny mainnet smoke test (thin wrapper over ``fly_trader/evm/smoke.py``)."""
from __future__ import annotations

from pathlib import Path

from ..evm import smoke as _core
from ..evm.smoke import SMOKE, WEI
from ..evm.spec import spec_for

__all__ = ["WEI", "SMOKE", "new_key", "run"]


def new_key(env_path: Path | None = None) -> str:
    return _core.new_key(spec_for("rh"), env_path=env_path)


def run(size_eth: float = 0.002, cap_eth: float = 0.01) -> dict:
    res = _core.run(spec_for("rh"), size=size_eth, cap=cap_eth)
    return {**res, "start_eth": res["start"], "end_eth": res["end"]}
