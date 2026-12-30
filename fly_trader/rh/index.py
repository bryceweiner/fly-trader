"""Robinhood Chain indexer (Pons + Uniswap v4): thin wrapper over ``fly_trader/evm/index.py`` + Pons curve chunking."""
from __future__ import annotations

from .. import config
from ..evm import index as _core
from ..evm.index import (
    FEE_FRAC,
    FEE_OBS,
    IDS_PER_REQUEST,
    IDS_PER_REQUEST_BULK,
    LIVE_SPAN_BULK,
    STABLES,
    TOKENS_PER_REQUEST,
    TOKENS_PER_REQUEST_BULK,
    TRANSFER,
    V4_TOPICS0,
    DeepReorgError,
    ForkMismatchError,
    _order,
    block_at,
)
from ..evm.spec import spec_for
from . import blocktime, pons, scan, v4  # noqa: F401
from .rpc import RhRpc, logs_rpc

CURSOR = "rh"
TX_BATCH = 100
PONS_TOPICS = [[pons.TOPIC[k] for k in (*pons.FACTORY_EVENTS, "Launched", *pons.HOOK_EVENTS) if k != "HookFeeCollected"]]
FEE_TOPIC = pons.TOPIC["HookFeeCollected"]
PONS_DECIMALS = 18


def ensure_asset(conn, rpc, asset: str) -> dict:
    return _core.ensure_asset(conn, rpc, spec_for("rh"), asset)


def _get_logs(rpc, addresses, lo: int, hi: int, topics):
    return _core._get_logs(rpc, addresses, lo, hi, topics, pause_fn=scan.pause)


def _not_trader() -> set[str]:
    return _core._not_trader(spec_for("rh"))


def traders_from_transfers(transfers: list[dict], swaps: list[dict], tokens: dict[str, str]) -> dict[tuple, str]:
    return _core.traders_from_transfers(transfers, swaps, tokens, spec_for("rh"))


def fill_timestamps(rpc, events: list[dict], lo: int, hi: int) -> None:
    need = [e for e in events if not e.get("ts")]
    if not need:
        return
    t = blocktime.times(rpc, lo, hi, sorted({e["block"] for e in need}))
    for e in need:
        e["ts"] = t[e["block"]]


def index_curve_chunk(conn, rpc, token: str) -> tuple[int, bool]:
    """One chunk (``scan.MAX_RANGE`` blocks) of a Pons graduate's curve trades (run off-stream by ``rh/curves.py``)."""
    r = conn.execute(
        "SELECT curve, launch_block, COALESCE(curve_until, grad_block) AS until, curve_through, curve_indexed "
        "FROM rh_tokens WHERE token = %s",
        (token,),
    ).fetchone()
    if not r or not r["curve"] or r["launch_block"] is None or r["until"] is None or r["curve_indexed"]:
        return 0, True
    router = config.PONS_ROUTER.lower()
    n = 0
    lo = int(r["launch_block"]) if r["curve_through"] is None else int(r["curve_through"]) + 1
    until = int(r["until"])
    hi = min(until, lo + scan.MAX_RANGE - 1)
    if lo <= until:
        logs = _get_logs(rpc, [r["curve"]], lo, hi, [[pons.TOPIC["CurveBuy"], pons.TOPIC["CurveSell"]]])
        evs = [e for e in (pons.decode(x) for x in _order(logs)) if e]
        fill_timestamps(rpc, evs, lo, hi)
        for e in evs:
            trader = e["recipient"] if e["trader"] == router else e["trader"]
            conn.execute(
                "INSERT INTO rh_curve_trades (block, log_index, tx_hash, ts, token, side, trader, recipient, quote_raw, tokens_raw, fee_raw, tax_raw) "
                "VALUES (%s, %s, %s, to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (e["block"], e["log_index"], e["tx_hash"], e["ts"], token, e["side"], trader, e["recipient"],
                 e["quote_raw"], e["tokens_raw"], e["fee_raw"], e["tax_raw"]),
            )
            n += 1
    done = hi >= until
    conn.execute("UPDATE rh_tokens SET curve_through = %s, curve_indexed = %s WHERE token = %s", (max(hi, lo - 1), done, token))
    return n, done


def apply_pons(conn, rpc, events: list[dict]) -> dict:
    spec = spec_for("rh")
    assert spec.adapter is not None
    return spec.adapter.apply_launchpad(conn, rpc, events, spec)


def apply_v4(conn, rpc, logs: list[dict], fees: list[dict], pool_ids: list[str] | None = None) -> dict:
    return _core.apply_v4(conn, rpc, spec_for("rh"), logs, fees, pool_ids=pool_ids, pause_fn=scan.pause, get_logs_fn=_get_logs)


def step(conn, rpc, lo: int, hi: int) -> dict:
    return _core.step(conn, rpc, spec_for("rh"), lo, hi, pause_fn=scan.pause, get_logs_fn=_get_logs)


def start_block(rpc) -> int:
    return _core.start_block(rpc, spec_for("rh"))


def run_once(rpc: RhRpc | None = None, *, head_margin: int | None = None, max_ranges: int = 1, head: int | None = None) -> dict:
    return _core.run_once(
        spec_for("rh"), rpc or logs_rpc(),
        head_margin=head_margin, max_ranges=max_ranges, head=head,
        grow_fn=scan.grow, pause_fn=scan.pause,
    )
