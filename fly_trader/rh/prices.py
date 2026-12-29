"""Each RH quote asset's value in ETH per minute (``rh_base_prices``): thin wrapper over ``fly_trader/evm/prices.py``."""
from __future__ import annotations

from .. import config
from ..evm import prices as _core
from ..evm.prices import (
    MAX_SQRT_PRICE,
    MIN_SQRT_PRICE,
    OUTLIER_MAX_RATIO,
    OUTLIER_MIN_RATIO,
    STALE_S,
    SWAP_V3,
    V4_SWAP_DATA_LEN,
    V4_SWAP_TOPIC0,
    ZERO as ETH_ASSET,
    _V3_SLOT0_DATA,
    _V4_GET_SLOT0_SEL,
    _decode,
    _decode_sqrt_price_word,
    _hop_key,
    _is_id,
    hop_price,
)
from ..evm.spec import spec_for
from .rpc import logs_rpc

REF_SOURCES = ("uniswapv3,slipstream", "uniswapv3,uniswap-v4,slipstream,pancake-infinity-cl,orvex-cl-feemanager")


def chain_route(asset: str, route: list) -> list[dict]:
    return _core.chain_route(spec_for("rh"), asset, route)


def path_reaches_weth(asset: str, hops: list[dict]) -> bool:
    return _core.path_reaches_native(spec_for("rh"), asset, hops)


def discover(conn, rpc, asset: str, decimals: int, kyber=None) -> list[dict]:
    return _core.discover(conn, rpc, spec_for("rh"), asset, decimals, kyber=kyber, ref_sources=REF_SOURCES)


def _read_slot0_sqrt_price(rpc, h: dict, *, state_view: str | None = None) -> int | None:
    sv = config.V4_STATE_VIEW if state_view is None else state_view
    return _core._read_slot0_sqrt_price(rpc, h, state_view=sv, pool_manager=config.V4_POOL_MANAGER)


def _filter_hop_outliers(rpc, h: dict, seq: list[tuple[float, int, int, int]], state: dict, hop_idx: int) -> list[tuple[float, int, int, int]]:
    return _core._filter_hop_outliers(rpc, h, seq, state, hop_idx, read_slot0_fn=_read_slot0_sqrt_price)


def _logs(rpc, addresses, lo: int, hi: int, topics) -> list[dict]:
    from .index import _get_logs
    return _get_logs(rpc, addresses, lo, hi, topics)


def _swap_logs(rpc, h: dict, lo: int, hi: int) -> list[dict]:
    if _is_id(h["pool"]):
        return _logs(rpc, [h["emitter"]], lo, hi, [V4_SWAP_TOPIC0, h["pool"]])
    return _logs(rpc, [h["emitter"]], lo, hi, [SWAP_V3])


def fetch_pool_logs(rpc, pools: dict, lo: int, hi: int) -> dict:
    return _core.fetch_pool_logs(rpc, pools, lo, hi, logs_fn=_logs)


def scan_asset(conn, rpc, asset: str, hops: list[dict], lo: int, hi: int, state: dict, times, logs_by_hop: dict | None = None,
               *, stable_asset: str | None = None, stable_px_fn=None) -> int:
    return _core.scan_asset(
        conn, rpc, spec_for("rh"), asset, hops, lo, hi, state, times, logs_by_hop,
        stable_asset=stable_asset, stable_px_fn=stable_px_fn,
        logs_fn=_logs, read_slot0_fn=_read_slot0_sqrt_price,
    )


def base_eth(conn, asset: str | None, ts) -> tuple[float | None, bool]:
    return _core.base_native(conn, spec_for("rh"), asset, ts)


def run_once(max_ranges: int = 1, rpc=None) -> dict:
    from . import blocktime
    return _core.run_once(
        spec_for("rh"),
        max_ranges=max_ranges,
        rpc=rpc,
        logs_fn=_logs,
        logs_rpc_fn=logs_rpc,
        discover_fn=discover,
        blocktime_times_fn=blocktime.times,
        read_slot0_fn=_read_slot0_sqrt_price,
    )
