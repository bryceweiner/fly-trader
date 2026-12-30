"""Adaptive block-range cursors for any EVM chain spec (``<prefix>scan``)."""
from __future__ import annotations

import json
import time

from .. import config
from .spec import EvmChainSpec

MIN_RANGE, MAX_RANGE, START_RANGE = 250, 10_000, 5_000
MAX_RANGE_FAST = 200_000
PAUSE_S = 0.8
BACKOFF_S = 3.0


def fast(spec: EvmChainSpec | None = None) -> bool:
    return bool((spec.rpc_url_logs() if spec else None) or config.env_str("ENVIO_API_TOKEN"))


def max_range(*, max_range_val: int | None = None, max_range_fast_val: int | None = None) -> int:
    hi_fast = MAX_RANGE_FAST if max_range_fast_val is None else int(max_range_fast_val)
    hi_slow = MAX_RANGE if max_range_val is None else int(max_range_val)
    return hi_fast if config.env_str("ENVIO_API_TOKEN") else hi_slow


def pause(spec: EvmChainSpec | None = None, *, pause_s: float | None = None) -> None:
    p = PAUSE_S if pause_s is None else float(pause_s)
    time.sleep(p if not fast(spec) else 0.05)


def cursor(conn, spec: EvmChainSpec, name: str, default: int) -> tuple[int, int]:
    tbl = spec.t("scan")
    r = conn.execute(f"SELECT block, range_blocks FROM {tbl} WHERE name = %s", (name,)).fetchone()
    if r is None:
        conn.execute(f"INSERT INTO {tbl} (name, block, range_blocks) VALUES (%s, %s, %s) ON CONFLICT (name) DO NOTHING",
                     (name, default, START_RANGE))
        return default, START_RANGE
    return int(r["block"]), int(r["range_blocks"])


def set_cursor(conn, spec: EvmChainSpec, name: str, block: int, rng: int, detail: dict | None = None) -> None:
    tbl = spec.t("scan")
    conn.execute(f"UPDATE {tbl} SET block = %s, range_blocks = %s, detail = COALESCE(%s::jsonb, detail), updated_at = now() WHERE name = %s",
                 (block, rng, json.dumps(detail) if detail else None, name))


def next_range(done_through: int, rng: int, head: int) -> tuple[int, int] | None:
    lo = done_through + 1
    if lo > head:
        return None
    return lo, min(head, lo + rng - 1)


def grow(rng: int) -> int:
    return min(max_range(), int(rng * 1.5) + 1)


def shrink(rng: int) -> int:
    return max(MIN_RANGE, rng // 2)


def is_rate_limit(e: Exception) -> bool:
    s = str(e)
    return "429" in s or "rate" in s.lower() or "Too Many" in s
