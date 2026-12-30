"""Per-launch facts for graduated Pons launches (``rh_meta``): thin wrapper over ``fly_trader/evm/meta.py``."""
from __future__ import annotations

from ..evm import meta as _core
from ..evm.meta import COLS, TOKEN, V4_COLS, _qty  # noqa: F401
from ..evm.spec import spec_for

SUPPLY = 1e9


def build(conn, token: str) -> dict | None:
    return _core.build(conn, spec_for("rh"), token)


def outcomes(conn, token: str, graduated_at) -> tuple[float, float] | None:
    return _core.outcomes(conn, spec_for("rh"), token, graduated_at)


def _history(conn, creator: str | None, since, g, mint: str) -> dict:
    return _core._history(conn, spec_for("rh"), creator, since, g, mint)


def build_v4(conn, token: str) -> dict | None:
    return _core.build_v4(conn, spec_for("rh"), token)


def write_v4(conn, token: str) -> bool:
    return _core.write_v4(conn, spec_for("rh"), token)


def run_once(limit: int = 500) -> dict:
    return _core.run_once(spec_for("rh"), limit=limit, build_fn=build)


def load_features():
    return _core.load_features(spec_for("rh"))
