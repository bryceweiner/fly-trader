"""RH minutes (``rh_minutes``): thin wrapper over ``fly_trader/evm/minutes.py``."""
from __future__ import annotations

from ..evm import minutes as _core
from ..evm.minutes import GRACE_S, PRICE_BAND, REF_LEGS, RESQ_BAND_SOL  # noqa: F401
from ..evm.spec import spec_for


def aggregate(conn, t0: int, t1: int, skill: dict | None = None, quote_asset: str | None = None, tokens: list[str] | None = None) -> list[tuple]:
    return _core.aggregate(conn, spec_for("rh"), t0, t1, skill, quote_asset=quote_asset, tokens=tokens)


def write(conn, rows: list[tuple]) -> int:
    return _core.write(conn, spec_for("rh"), rows)


def indexed_through_s(conn, rpc) -> float | None:
    return _core.indexed_through_s(conn, rpc, spec_for("rh"))


def run_once(rpc, skill: dict | None = None, max_minutes: int = 240) -> dict:
    return _core.run_once(spec_for("rh"), rpc, skill=skill, max_minutes=max_minutes)
