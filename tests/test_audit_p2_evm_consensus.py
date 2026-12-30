"""Audit P2 regression tests: EVM/RH consensus, oracle hardening, honeypot checks, and RH 1h MR simulation.

Covers:
1. [CONS-01] Permissionless ModifyLiquidity oracle corruption blocked in rh/prices.py & rh/prefetch.py,
   strict V4_SWAP_TOPIC0 / exact length / uint160 / TickMath bounds / 5x-0.2x outlier sanity guard.
2. [CONS-05] & [STRUCT-07] HyperSync-vs-RPC fork mixing, canonical RPC tip cap, {p}block_hashes parent-hash
   continuity, HyperRpc stitch boundary verification, unconditional same-height reorg_check, Prefetch invalidation,
   blocktime.evict_from, full DB state rollback (pools/tokens/base_prices/price:* cursors/0-swap minutes),
   DeepReorgError (> 128 blocks), and malformed ERC-20 Transfer DoS hardening.
3. [GAP-07] Dynamic eth_call honeypot/tax simulation (MAX_TOKEN_TAX_BPS) and fail-closed creator_can_move
   inspecting deployer, owner(), admin(), and EIP-1967 ADMIN_SLOT/IMPL_SLOT across token_check, v4_universe, v4_facts.
4. [GAP-06] rh/mr_1h dead-token total loss (dead_rug, ret=-1.0), causal zero-survivorship DuckDB loader,
   and UTC wall-clock max_hold_h parity with live rh_mr_session.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fly_trader import config, ely
from fly_trader.chain.evm import EvmRpcError
from fly_trader.db.connection import transaction
from fly_trader.evm import (
    abi,
    blocktime as evm_bt,
    index as evm_index,
    rpc as evm_rpc,
    token_check as evm_tc,
    univ4 as evm_u4,
    v4,
)
from fly_trader.rh import (
    blocktime as rh_bt,
    index as rh_index,
    mr_1h,
    prefetch as rh_prefetch,
    prices as rh_prices,
    templates as rh_tpl,
    v4_facts as rh_facts,
    v4_universe as rh_u4_univ,
)

ZERO = "0x" + "00" * 20
WETH = config.RH_WETH.lower()
PM = config.V4_POOL_MANAGER.lower()
TOK = "0x" + "ab" * 20
USDG = "0x" + "5f" * 20
PID = "0x" + "d1" * 32


def _pad32(val: int) -> str:
    return format(val & ((1 << 256) - 1), "064x")


def _addr_word(addr: str) -> str:
    return "0x" + "0" * 24 + addr.lower().removeprefix("0x")


def _v4_swap_log(pool_id: str, block: int, sqrt_p: int, *, li: int = 0, emitter: str = PM, ts: int | None = None) -> dict:
    # Swap(bytes32 indexed id, address indexed sender, int128 amount0, int128 amount1, uint160 sqrtPriceX96, uint128 liquidity, int24 tick, uint24 fee)
    words = [_pad32(-1000), _pad32(1000), _pad32(sqrt_p), _pad32(10 ** 18), _pad32(0), _pad32(3000)]
    return {
        "address": emitter.lower(),
        "topics": [rh_prices.V4_SWAP_TOPIC0, pool_id.lower(), _addr_word("0x" + "11" * 20)],
        "data": "0x" + "".join(words),
        "blockNumber": hex(block),
        "logIndex": hex(li),
        "transactionHash": f"0x{block:064x}",
        "blockHash": f"0x{(block + 1000):064x}",
        "blockTimestamp": hex(ts if ts is not None else 1_790_000_000 + block),
    }


def _v4_modify_liq_log(pool_id: str, block: int, delta: int = -1000, *, li: int = 0, emitter: str = PM) -> dict:
    # ModifyLiquidity(bytes32 indexed id, address indexed sender, int24 tickLower, int24 tickUpper, int256 liquidityDelta, bytes32 salt)
    words = [_pad32(-600), _pad32(600), _pad32(delta), _pad32(0)]
    return {
        "address": emitter.lower(),
        "topics": [v4.TOPIC["ModifyLiquidity"], pool_id.lower(), _addr_word("0x" + "22" * 20)],
        "data": "0x" + "".join(words),
        "blockNumber": hex(block),
        "logIndex": hex(li),
        "transactionHash": f"0x{block:064x}",
        "blockHash": f"0x{(block + 2000):064x}",
        "blockTimestamp": hex(1_790_000_000 + block),
    }


def _h(n: int, fork: str = "a") -> str:
    return "0x" + f"{fork}{n:063x}"


# ==============================================================================
# 1. [CONS-01] Permissionless ModifyLiquidity oracle corruption & outlier guard
# ==============================================================================
def test_cons01_modify_liquidity_rejected_by_decode_and_scan_asset(db_conn):
    """Suite 2 Test 1 (inverted): ModifyLiquidity(delta=-1000) on singleton PoolManager MUST be rejected."""
    hop = {"pool": PID, "emitter": PM, "token0": ZERO, "token1": USDG, "dec0": 18, "dec1": 18, "token_in": USDG}
    mod_log = _v4_modify_liq_log(PID, block=500, delta=-1000)
    assert rh_prices._decode(mod_log, is_v4=True, pool_id=PID) is None

    # Wrong data length (e.g. 4 words instead of 6, even with V4_SWAP_TOPIC0 forged)
    short_swap = {**mod_log, "topics": [rh_prices.V4_SWAP_TOPIC0, PID, _addr_word("0x" + "11" * 20)]}
    assert rh_prices._decode(short_swap, is_v4=True, pool_id=PID) is None

    # 7 words (oversized) rejected
    good_swap = _v4_swap_log(PID, block=500, sqrt_p=v4.Q96)
    assert rh_prices._decode(good_swap, is_v4=True, pool_id=PID) == v4.Q96
    assert rh_prices._decode({**good_swap, "data": good_swap["data"] + "00" * 32}, is_v4=True, pool_id=PID) is None

    # Upper 96 bits non-zero in sqrtPriceX96 word rejected
    dirty_sp = (1 << 160) | v4.Q96
    assert rh_prices._decode(_v4_swap_log(PID, block=500, sqrt_p=dirty_sp), is_v4=True, pool_id=PID) is None

    # TickMath MIN_SQRT_PRICE / MAX_SQRT_PRICE exact bounds
    assert rh_prices._decode(_v4_swap_log(PID, block=500, sqrt_p=rh_prices.MIN_SQRT_PRICE - 1), is_v4=True, pool_id=PID) is None
    assert rh_prices._decode(_v4_swap_log(PID, block=500, sqrt_p=rh_prices.MIN_SQRT_PRICE), is_v4=True, pool_id=PID) == rh_prices.MIN_SQRT_PRICE
    assert rh_prices._decode(_v4_swap_log(PID, block=500, sqrt_p=rh_prices.MAX_SQRT_PRICE), is_v4=True, pool_id=PID) == rh_prices.MAX_SQRT_PRICE
    assert rh_prices._decode(_v4_swap_log(PID, block=500, sqrt_p=rh_prices.MAX_SQRT_PRICE + 1), is_v4=True, pool_id=PID) is None

    # End-to-end scan_asset: valid swap at block 500 followed by ModifyLiquidity(delta=-1000) at block 501
    state: dict = {}
    asset = "0x" + "c1" * 20
    with transaction() as conn:
        conn.execute("DELETE FROM rh_base_prices WHERE asset = %s", (asset,))
        n = rh_prices.scan_asset(
            conn, None, asset, [hop], 500, 505, state,
            lambda bs: {b: 1_790_000_000 + b * 60 for b in bs},
            logs_by_hop={(PM, PID): [good_swap, _v4_modify_liq_log(PID, block=501, delta=-1000)]},
        )
        rows = conn.execute("SELECT price_eth FROM rh_base_prices WHERE asset = %s ORDER BY ts", (asset,)).fetchall()
        conn.rollback()
    assert n == 1 and len(rows) == 1
    assert rows[0]["price_eth"] == pytest.approx(1.0)
    assert int(state["0"][1]) == v4.Q96


def test_cons01_explicit_v4_swap_topic0_in_prices_and_prefetch(db_conn, monkeypatch):
    """Both rh/prices.py and rh/prefetch.py MUST pass explicit V4_SWAP_TOPIC0 (never None) for singleton PoolManager."""
    hop = {"pool": PID, "emitter": PM, "token0": ZERO, "token1": USDG, "dec0": 18, "dec1": 18, "token_in": USDG}
    seen_topics = []

    def fake_logs(rpc, addrs, lo, hi, topics):
        seen_topics.append(topics)
        return [_v4_modify_liq_log(PID, block=100, delta=-1000), _v4_swap_log(PID, block=101, sqrt_p=v4.Q96)]

    monkeypatch.setattr(rh_prices, "_logs", fake_logs)
    got = rh_prices.fetch_pool_logs(None, {(PM, PID): hop}, 100, 110)
    assert seen_topics == [[rh_prices.V4_SWAP_TOPIC0, [PID]]]
    # Even if RPC misbehaves and returns ModifyLiquidity, fetch_pool_logs drops it
    assert len(got[(PM, PID)]) == 1 and got[(PM, PID)][0]["topics"][0].lower() == rh_prices.V4_SWAP_TOPIC0

    seen_topics.clear()
    rh_prices._swap_logs(None, hop, 100, 110)
    assert seen_topics == [[rh_prices.V4_SWAP_TOPIC0, PID]]

    # rh/prefetch.selections MUST emit [[V4_SWAP_TOPIC0], [PID]] (never [None, ...])
    asset = "0x" + "c2" * 20
    with transaction() as conn:
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals, ref_path) VALUES (%s, 'T', 'stock', 18, %s) "
                     "ON CONFLICT (asset) DO UPDATE SET ref_path = EXCLUDED.ref_path, class = 'stock'", (asset, json.dumps([hop])))
        conn.execute("INSERT INTO rh_pools (pool_id, token, currency0, currency1, quote_asset, is_pons) VALUES (%s, %s, %s, %s, %s, true) "
                     "ON CONFLICT (pool_id) DO NOTHING", ("0x" + "e9" * 32, TOK, asset, TOK, asset))
        sels = rh_prefetch.selections(conn)
        conn.rollback()
    mgr_sels = [s for s in sels if s.get("address") == [PM] and len(s.get("topics") or []) == 2 and PID in s["topics"][1]]
    assert len(mgr_sels) == 1
    assert mgr_sels[0]["topics"][0] == [rh_prices.V4_SWAP_TOPIC0]


def test_cons01_outlier_guard_single_block_vs_two_blocks_vs_slot0(db_conn):
    """Outlier jumps > 5.0x or < 0.2x are rejected unless corroborated in >= 2 separate blocks or via on-chain slot0."""
    hop = {"pool": PID, "emitter": PM, "token0": ZERO, "token1": USDG, "dec0": 18, "dec1": 18, "token_in": ZERO}
    # token_in == token0 => hop_price = (sqrtP / Q96)^2
    sp_1x = v4.Q96
    sp_10x = int(math.sqrt(10.0) * v4.Q96)
    sp_0p1x = int(math.sqrt(0.1) * v4.Q96)
    asset = "0x" + "c3" * 20

    # 1. Two outlier swaps in the SAME block (flash-loan attack) MUST be rejected
    state: dict = {"0": [1_790_000_000, sp_1x]}
    same_blk = [_v4_swap_log(PID, 100, sp_10x, li=0), _v4_swap_log(PID, 100, sp_10x, li=1)]
    with transaction() as conn:
        n = rh_prices.scan_asset(conn, None, asset, [hop], 100, 105, state, lambda bs: {b: 1_790_000_060 + b for b in bs},
                                 logs_by_hop={(PM, PID): same_blk})
        conn.rollback()
    assert n == 0 and int(state["0"][1]) == sp_1x

    # 2. Single drop < 0.2x rejected
    state_drop: dict = {"0": [1_790_000_000, sp_1x]}
    with transaction() as conn:
        n_d = rh_prices.scan_asset(conn, None, asset, [hop], 100, 105, state_drop, lambda bs: {b: 1_790_000_060 + b for b in bs},
                                   logs_by_hop={(PM, PID): [_v4_swap_log(PID, 100, sp_0p1x)]})
        conn.rollback()
    assert n_d == 0 and int(state_drop["0"][1]) == sp_1x

    # 3. Two consistent outlier swaps in SEPARATE blocks corroborate and are accepted
    state_2blk: dict = {"0": [1_790_000_000, sp_1x]}
    two_blk = [_v4_swap_log(PID, 100, sp_10x), _v4_swap_log(PID, 101, sp_10x)]
    with transaction() as conn:
        n2 = rh_prices.scan_asset(conn, None, asset, [hop], 100, 105, state_2blk, lambda bs: {b: 1_790_000_060 + b * 60 for b in bs},
                                  logs_by_hop={(PM, PID): two_blk})
        row = conn.execute("SELECT price_eth FROM rh_base_prices WHERE asset = %s ORDER BY ts DESC LIMIT 1", (asset,)).fetchone()
        conn.rollback()
    assert n2 == 1 and row["price_eth"] == pytest.approx(10.0, rel=1e-4)

    # 4. Contradictory outliers in separate blocks (10x then 0.1x) do NOT corroborate each other
    state_contra: dict = {"0": [1_790_000_000, sp_1x]}
    contra = [_v4_swap_log(PID, 100, sp_10x), _v4_swap_log(PID, 101, sp_0p1x)]
    with transaction() as conn:
        nc = rh_prices.scan_asset(conn, None, asset, [hop], 100, 105, state_contra, lambda bs: {b: 1_790_000_060 + b * 60 for b in bs},
                                  logs_by_hop={(PM, PID): contra})
        conn.rollback()
    assert nc == 0 and int(state_contra["0"][1]) == sp_1x

    # 5. Single outlier corroborated by on-chain StateView.getSlot0 RPC read IS accepted
    class Slot0Rpc:
        def __init__(self, sp_val):
            self.sp_val = sp_val
            self.calls = []

        def eth_call(self, to, data):
            self.calls.append((to, data))
            return "0x" + _pad32(self.sp_val) + _pad32(0)

    state_s0: dict = {"0": [1_790_000_000, sp_1x]}
    rpc_confirm = Slot0Rpc(sp_10x)
    with transaction() as conn:
        ns = rh_prices.scan_asset(conn, rpc_confirm, asset, [hop], 100, 105, state_s0, lambda bs: {b: 1_790_000_060 + b * 60 for b in bs},
                                  logs_by_hop={(PM, PID): [_v4_swap_log(PID, 100, sp_10x)]})
        row_s = conn.execute("SELECT price_eth FROM rh_base_prices WHERE asset = %s ORDER BY ts DESC LIMIT 1", (asset,)).fetchone()
        conn.rollback()
    assert ns == 1 and row_s["price_eth"] == pytest.approx(10.0, rel=1e-4)
    assert len(rpc_confirm.calls) == 1 and rpc_confirm.calls[0][0] == config.V4_STATE_VIEW

    # 6. Single outlier where on-chain slot0 still shows 1x is REJECTED
    state_s0_rej: dict = {"0": [1_790_000_000, sp_1x]}
    with transaction() as conn:
        ns_r = rh_prices.scan_asset(conn, Slot0Rpc(sp_1x), asset, [hop], 100, 105, state_s0_rej,
                                    lambda bs: {b: 1_790_000_060 + b * 60 for b in bs},
                                    logs_by_hop={(PM, PID): [_v4_swap_log(PID, 100, sp_10x)]})
        conn.rollback()
    assert ns_r == 0 and int(state_s0_rej["0"][1]) == sp_1x


# ==============================================================================
# 2. [CONS-05] & [STRUCT-07] Reorg Consensus, Stitch Checks, Rollback & Transfer DoS
# ==============================================================================
def test_cons05_reorg_check_refuses_fork_b_on_lagging_rpc_and_invalidates_prefetch(db_conn):
    """Suite 2 Test 3 (inverted): HyperSync on Fork B (101..110) while canonical RPC lags at 100 (Fork A)
    MUST NEVER return None; it invalidates Prefetch and raises ForkMismatchError."""
    class LaggingRpc:
        url = "https://lagging.rpc.test"

        def block_number(self):
            return 100

        def block(self, n, full=False):
            if n <= 100:
                return {"number": hex(n), "timestamp": hex(1_790_000_000 + n), "hash": _h(n, "a"), "parentHash": _h(n - 1, "a")}
            return None

    blks_fork_b = {
        n: {"number": hex(n), "timestamp": hex(1_790_000_000 + n), "hash": _h(n, "b"), "parentHash": _h(n - 1, "b")}
        for n in range(101, 111)
    }
    pre = rh_prefetch.Prefetch(
        LaggingRpc(), 101, 110, [_v4_swap_log(PID, 101, v4.Q96)], {101: 1_790_000_101},
        [{"address": [PM], "topics": [[rh_prices.V4_SWAP_TOPIC0]]}], "hypersync", blocks=blks_fork_b,
    )
    detail = {"tip_block": 100, "tip_hash": _h(100, "a"), "tip_hashes": {"100": _h(100, "a")}}
    with transaction() as conn:
        with pytest.raises(evm_index.ForkMismatchError):
            evm_index.reorg_check(conn, pre, scan_tbl="rh_scan", swaps_tbl="rh_swaps", liq_tbl="rh_liquidity",
                                  minutes_tbl="rh_minutes", minutes_cursor="rh_minutes", at=100, detail=detail, chain="rh")
        conn.rollback()
    assert pre.invalidated is True and pre.logs == [] and pre._blocks == {} and pre.hi < pre.lo

    # Even without block_number() on RPC, Fork B parentHash mismatch + rpc.block(101) == None MUST STILL raise!
    class LaggingNoTipRpc:
        def block(self, n, full=False):
            return {"number": hex(n), "hash": _h(n, "a"), "parentHash": _h(n - 1, "a")} if n <= 100 else None

    pre2 = rh_prefetch.Prefetch(LaggingNoTipRpc(), 101, 110, [], {}, [], "hypersync", blocks=blks_fork_b)
    with transaction() as conn:
        with pytest.raises(evm_index.ForkMismatchError):
            evm_index.reorg_check(conn, pre2, scan_tbl="rh_scan", swaps_tbl="rh_swaps", liq_tbl="rh_liquidity",
                                  minutes_tbl="rh_minutes", minutes_cursor="rh_minutes", at=100, detail=detail, chain="rh")
        conn.rollback()
    assert pre2.invalidated is True


def test_cons05_run_once_caps_ingestion_to_min_hs_rpc_tip_and_checks_same_height_reorg(db_conn, monkeypatch):
    """run_once caps ingestion strictly to min(hs_tip, rpc_tip) and runs reorg_check unconditionally even when rng is None."""
    class CanonicalRpc:
        def __init__(self, tip: int, fork_from: int | None = None):
            self.tip = tip
            self.fork_from = fork_from

        def block_number(self):
            return self.tip

        def block(self, n, full=False):
            if n > self.tip:
                return None
            fk = "b" if (self.fork_from is not None and n >= self.fork_from) else "a"
            pfk = "b" if (self.fork_from is not None and n - 1 >= self.fork_from) else "a"
            return {"number": hex(n), "timestamp": hex(1_790_000_000 + n * 10), "hash": _h(n, fk), "parentHash": _h(n - 1, pfk)}

        def get_logs_multi(self, *a, **k):
            return []

    blks = {
        n: {"number": hex(n), "timestamp": hex(1_790_000_000 + n * 10), "hash": _h(n, "a"), "parentHash": _h(n - 1, "a")}
        for n in range(101, 111)
    }
    monkeypatch.setattr(rh_index, "step", lambda conn, rpc, lo, hi: {"swaps": 0})

    # Seed cursor at 100 on Fork A
    with transaction() as conn:
        old_scan = conn.execute("SELECT block, range_blocks, detail FROM rh_scan WHERE name = 'rh'").fetchone()
        conn.execute("DELETE FROM rh_block_hashes WHERE block BETWEEN 95 AND 120")
        conn.execute("INSERT INTO rh_block_hashes (block, hash, parent_hash) VALUES (99, %s, %s), (100, %s, %s)",
                     (_h(99, "a"), _h(98, "a"), _h(100, "a"), _h(99, "a")))
        det = {"tip_block": 100, "tip_hash": _h(100, "a"), "tip_hashes": {"99": _h(99, "a"), "100": _h(100, "a")}}
        conn.execute("INSERT INTO rh_scan (name, block, range_blocks, detail) VALUES ('rh', 100, 500, %s::jsonb) "
                     "ON CONFLICT (name) DO UPDATE SET block = 100, range_blocks = 500, detail = EXCLUDED.detail", (json.dumps(det),))
    try:
        # 1. HyperSync Prefetch offers 101..110, but canonical RPC is at 105 -> capped strictly to 105!
        pre = rh_prefetch.Prefetch(CanonicalRpc(tip=105), 101, 110, [], {}, [], "hypersync", blocks=blks)
        res = rh_index.run_once(pre, max_ranges=1, head=110)
        assert res["through"] == 105 and res["head"] == 105 and res["ranges"] == 1
        with transaction() as conn:
            bh_max = conn.execute("SELECT max(block) AS m FROM rh_block_hashes WHERE block BETWEEN 95 AND 120").fetchone()["m"]
            assert int(bh_max) == 105

        # 2. Same-height reorg at block 105 while head == 105 (next_range is None!): reorg_check MUST still catch it!
        rpc_reorg = CanonicalRpc(tip=105, fork_from=104)
        res2 = rh_index.run_once(rpc_reorg, max_ranges=0, head=105)
        assert res2["through"] == 103
        with transaction() as conn:
            cur = conn.execute("SELECT block, detail FROM rh_scan WHERE name = 'rh'").fetchone()
            assert int(cur["block"]) == 103 and cur["detail"]["tip_hash"] == _h(103, "a")
            bh_left = [int(r["block"]) for r in conn.execute("SELECT block FROM rh_block_hashes WHERE block BETWEEN 95 AND 120 ORDER BY block").fetchall()]
            assert max(bh_left) == 103
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_block_hashes WHERE block BETWEEN 95 AND 120")
            if old_scan is None:
                conn.execute("DELETE FROM rh_scan WHERE name = 'rh'")
            else:
                conn.execute("UPDATE rh_scan SET block = %s, range_blocks = %s, detail = %s WHERE name = 'rh'",
                             (old_scan["block"], old_scan["range_blocks"], json.dumps(old_scan["detail"]) if old_scan["detail"] is not None else None))


def test_cons05_block_hashes_parent_continuity_and_hyperrpc_stitch_boundary(db_conn):
    """record_block_hashes detects parentHash breaks; HyperRpc verifies hash continuity across HyperSync+RPC stitch."""
    # 1. record_block_hashes detects broken parentHash against stored block_hashes
    with transaction() as conn:
        conn.execute("DELETE FROM ely_block_hashes WHERE block BETWEEN 200 AND 205")
        conn.execute("INSERT INTO ely_block_hashes (block, hash, parent_hash) VALUES (200, %s, %s)", (_h(200, "a"), _h(199, "a")))
        bad_blks = {201: {"hash": _h(201, "b"), "parentHash": _h(200, "b")}}
        pre_bad = SimpleNamespace(_blocks=bad_blks, logs=[], sels=[], lo=201, hi=201)
        with pytest.raises(evm_index.ForkMismatchError, match="parentHash discontinuity"):
            evm_index.record_block_hashes(conn, pre_bad, "ely_block_hashes", 201, 201)
        conn.rollback()

    # 2. HyperRpc stitch boundary verification (matching vs diverging forks)
    class FakeHs:
        height = 100

        def __init__(self, hs_fork: str):
            self.hs_fork = hs_fork
            self.last_blocks = {100: {"number": hex(100), "hash": _h(100, hs_fork), "parentHash": _h(99, hs_fork)}}

        def get_logs(self, addresses, lo, hi, topics=None, upto=False):
            return ([{"blockNumber": hex(100), "logIndex": "0x0", "blockHash": _h(100, self.hs_fork)}], 100)

    def _make_hrpc(hs_fork: str, rpc_fork: str):
        hrpc = object.__new__(evm_rpc.HyperRpc)
        hrpc.spec = SimpleNamespace(rpc_url_logs=lambda: None)
        hrpc.hs = FakeHs(hs_fork)
        hrpc.call = lambda method, params=None: (
            [{"blockNumber": hex(101), "logIndex": "0x0", "blockHash": _h(101, rpc_fork)}]
            if method == "eth_getLogs"
            else {"number": params[0], "hash": _h(int(params[0], 16), rpc_fork), "parentHash": _h(int(params[0], 16) - 1, rpc_fork)}
        )
        return hrpc

    # Matching fork across stitch 100 -> 101 succeeds
    merged = _make_hrpc("a", "a").get_logs_multi([PM], 95, 105)
    assert [int(g["blockNumber"], 16) for g in merged] == [100, 101]

    # Diverging fork across stitch (HyperSync Fork A at 100, RPC Fork B at 100..101) raises StitchHashMismatchError
    with pytest.raises(evm_rpc.StitchHashMismatchError, match="fork mismatch"):
        _make_hrpc("a", "b").get_logs_multi([PM], 95, 105)


def test_cons05_rollback_completeness_blocktime_pools_tokens_prices_zero_swap_minutes(db_conn):
    """Rollback at R = fork_block + 1 evicts blocktime caches, resets pools/tokens/base_prices/price:* cursors and 0-swap minutes."""
    t_base = 1_790_000_040 - (1_790_000_040 % 60)  # minute-aligned
    pid_keep = "0x" + "71" * 32
    pid_orphan = "0x" + "72" * 32
    tok_canon = "0x" + "81" * 20
    tok_orphan = "0x" + "82" * 20
    asset_usdg = "0x" + "83" * 20
    url = "https://bt-evict-test.example"

    # Seed both evm & rh blocktime _CACHE entries spanning < 101 and >= 101
    evm_bt._CACHE[url] = {"hdr": {99: t_base, 100: t_base + 10, 101: t_base + 70, 102: t_base + 130},
                          "starts": {t_base: 99, t_base + 60: 101, t_base + 120: 102}}
    rh_bt._CACHE[url] = {"hdr": {99: t_base, 100: t_base + 10, 101: t_base + 70, 102: t_base + 130},
                         "starts": {t_base: 99, t_base + 60: 101, t_base + 120: 102}}

    class ReorgAt101Rpc:
        def __init__(self):
            self.url = url

        def block(self, n, full=False):
            fk = "b" if n >= 101 else "a"
            pfk = "b" if n - 1 >= 101 else "a"
            return {"number": hex(n), "timestamp": hex(t_base + (n - 100) * 60), "hash": _h(n, fk), "parentHash": _h(n - 1, pfk)}

    pre = rh_prefetch.Prefetch(
        ReorgAt101Rpc(), 103, 105, [_v4_swap_log(pid_keep, 103, v4.Q96)], {103: t_base + 180}, [], "hypersync",
        blocks={103: {"hash": _h(103, "b"), "parentHash": _h(102, "b")}},
    )
    try:
        with transaction() as conn:
            # Canonical state <= 100 and orphaned state at 101..102 (NO swaps at 101..102 to test 0-swap minutes too!)
            conn.execute("INSERT INTO rh_block_hashes (block, hash, parent_hash) VALUES (100, %s, %s), (101, %s, %s), (102, %s, %s) "
                         "ON CONFLICT (block) DO UPDATE SET hash = EXCLUDED.hash, parent_hash = EXCLUDED.parent_hash",
                         (_h(100, "a"), _h(99, "a"), _h(101, "a"), _h(100, "a"), _h(102, "a"), _h(101, "a")))
            conn.execute("INSERT INTO rh_pools (pool_id, token, currency0, currency1, token_is_0, quote_asset, init_block, is_pons, updated_block, fee_obs, hook_fee, sqrt_price_x96, tick) "
                         "VALUES (%s, %s, %s, %s, false, %s, 90, true, 102, 25, 0.02, 999, 50), "
                         "(%s, %s, %s, %s, false, %s, 101, true, 101, 1, NULL, 123, 1)",
                         (pid_keep, tok_canon, ZERO, tok_canon, ZERO, pid_orphan, tok_orphan, ZERO, tok_orphan, ZERO))
            conn.execute("INSERT INTO rh_swaps (block, log_index, tx_hash, block_hash, ts, pool_id, token, side, sqrt_price_x96, liquidity, tick, hook_fee_raw, fee_frac, fee_v) "
                         "VALUES (100, 0, '0xsw100', %s, to_timestamp(%s), %s, %s, 1, 555, 777, 10, 100, 0.01, 2)",
                         (_h(100, "a"), t_base, pid_keep, tok_canon))
            conn.execute("INSERT INTO rh_tokens (token, launch_block, dev_quote_in_raw, status, grad_block, pool_id) "
                         "VALUES (%s, 90, 1000, 'graduated', 101, %s), (%s, 101, 5000, 'curve', NULL, NULL)",
                         (tok_canon, pid_keep, tok_orphan))
            conn.execute("INSERT INTO rh_minutes (mint, ts, close) VALUES (%s, to_timestamp(%s), 1.0), (%s, to_timestamp(%s), 1.5)",
                         (tok_canon, t_base - 60, tok_canon, t_base + 60))
            conn.execute("INSERT INTO rh_scan (name, block, detail) VALUES ('rh_minutes', 0, %s::jsonb) "
                         "ON CONFLICT (name) DO UPDATE SET detail = EXCLUDED.detail", (json.dumps({"through": t_base + 180}),))
            conn.execute("INSERT INTO rh_base_prices (asset, ts, price_eth) VALUES (%s, to_timestamp(%s), 0.0004), (%s, to_timestamp(%s), 0.0009)",
                         (asset_usdg, t_base - 60, asset_usdg, t_base + 60))
            conn.execute("INSERT INTO rh_scan (name, block, range_blocks, detail) VALUES (%s, 102, 1000, %s::jsonb) "
                         "ON CONFLICT (name) DO UPDATE SET block = EXCLUDED.block, detail = EXCLUDED.detail",
                         (f"price:{asset_usdg}", json.dumps({"state": {"0": [t_base + 60, 999], "pending:0": [[102, 9.0]]}})))

            detail = {"tip_block": 102, "tip_hash": _h(102, "a"),
                      "tip_hashes": {"100": _h(100, "a"), "101": _h(101, "a"), "102": _h(102, "a")}}
            res = evm_index.reorg_check(conn, pre, scan_tbl="rh_scan", swaps_tbl="rh_swaps", liq_tbl="rh_liquidity",
                                        minutes_tbl="rh_minutes", minutes_cursor="rh_minutes", at=102, detail=detail, chain="rh")
            assert res is not None and res[0] == 100 and res[1]["tip_hash"] == _h(100, "a")
            assert pre.invalidated is True and pre.logs == []
            # blocktime._CACHE evicted >= 101, kept <= 100
            assert set(evm_bt._CACHE[url]["hdr"]) == {99, 100} and set(evm_bt._CACHE[url]["starts"]) == {t_base}
            assert set(rh_bt._CACHE[url]["hdr"]) == {99, 100} and set(rh_bt._CACHE[url]["starts"]) == {t_base}
            # Pools: orphan pool deleted; kept pool reset to canonical block 100 & fee_obs=1 & hook_fee=NULL
            assert conn.execute("SELECT 1 FROM rh_pools WHERE pool_id = %s", (pid_orphan,)).fetchone() is None
            pk_row = conn.execute("SELECT updated_block, fee_obs, hook_fee, sqrt_price_x96, tick FROM rh_pools WHERE pool_id = %s", (pid_keep,)).fetchone()
            assert int(pk_row["updated_block"]) == 100 and int(pk_row["fee_obs"]) == 1 and pk_row["hook_fee"] is None and int(pk_row["sqrt_price_x96"]) == 555
            # Tokens: orphan launch (dev_quote_in_raw=5000) deleted; canonical launch grad_block=101 reset back to curve
            assert conn.execute("SELECT 1 FROM rh_tokens WHERE token = %s", (tok_orphan,)).fetchone() is None
            tc_row = conn.execute("SELECT status, grad_block, dev_quote_in_raw FROM rh_tokens WHERE token = %s", (tok_canon,)).fetchone()
            assert tc_row["status"] == "curve" and tc_row["grad_block"] is None and int(tc_row["dev_quote_in_raw"]) == 1000
            # 0-swap minutes & cursor rewound to t_base
            mins_left = [int(r["ts"].timestamp()) for r in conn.execute("SELECT ts FROM rh_minutes WHERE mint = %s ORDER BY ts", (tok_canon,)).fetchall()]
            assert mins_left == [t_base - 60]
            mc = conn.execute("SELECT detail FROM rh_scan WHERE name = 'rh_minutes'").fetchone()["detail"]
            assert int(mc["through"]) == t_base
            # base_prices & price:* cursor rewound
            bps_left = [int(r["ts"].timestamp()) for r in conn.execute("SELECT ts FROM rh_base_prices WHERE asset = %s ORDER BY ts", (asset_usdg,)).fetchall()]
            assert bps_left == [t_base - 60]
            pc = conn.execute("SELECT block, detail FROM rh_scan WHERE name = %s", (f"price:{asset_usdg}",)).fetchone()
            assert int(pc["block"]) == 100 and pc["detail"]["state"] == {}
            conn.rollback()
    finally:
        evm_bt._CACHE.pop(url, None)
        rh_bt._CACHE.pop(url, None)


def test_cons05_deep_reorg_over_128_blocks_records_critical_and_raises(db_conn, monkeypatch):
    """Deep reorgs > MAX_REORG_LOOKBACK (128) MUST record a CRITICAL event and raise DeepReorgError."""
    recorded = []
    monkeypatch.setattr(evm_index, "record_event", lambda lvl, src, msg, det=None: recorded.append((lvl, src, msg, det)))

    class DeepForkRpc:
        def block(self, n, full=False):
            return {"number": hex(n), "timestamp": hex(1_790_000_000 + n), "hash": _h(n, "b"), "parentHash": _h(n - 1, "b")}

    at = 300
    detail = {"tip_block": at, "tip_hash": _h(at, "a"), "tip_hashes": {str(b): _h(b, "a") for b in range(at - 60, at + 1)}}
    with transaction() as conn:
        for b in range(at - 140, at + 1):
            conn.execute("INSERT INTO ely_block_hashes (block, hash, parent_hash) VALUES (%s, %s, %s) "
                         "ON CONFLICT (block) DO UPDATE SET hash = EXCLUDED.hash, parent_hash = EXCLUDED.parent_hash",
                         (b, _h(b, "a"), _h(b - 1, "a")))
        with pytest.raises(evm_index.DeepReorgError, match="deep reorg"):
            evm_index.reorg_check(conn, DeepForkRpc(), scan_tbl="ely_scan", swaps_tbl="ely_swaps", liq_tbl="ely_liquidity",
                                  minutes_tbl="ely_minutes", minutes_cursor="ely_minutes", at=at, detail=detail, chain="ely")
        conn.rollback()
    assert len(recorded) == 1 and recorded[0][0] == "critical" and recorded[0][1] == "ely_index"


def test_struct07_traders_from_transfers_skips_malformed_logs_without_crashing():
    """Suite 2 Test 4 (inverted): malformed Transfer logs (data='0x', short topics, non-hex) skip cleanly."""
    alice = "0x" + "aa" * 20
    pm = config.V4_POOL_MANAGER.lower()
    good = {"address": TOK, "transactionHash": "0xtx1",
            "topics": [rh_index.TRANSFER, _addr_word(pm), _addr_word(alice)], "data": "0x" + _pad32(1000)}
    malformed = [
        {"address": TOK, "transactionHash": "0xtx1", "topics": [rh_index.TRANSFER, _addr_word(pm), _addr_word(alice)], "data": "0x"},
        {"address": TOK, "transactionHash": "0xtx1", "topics": [rh_index.TRANSFER, _addr_word(pm), _addr_word(alice)], "data": "0x1"},
        {"address": TOK, "transactionHash": "0xtx1", "topics": [rh_index.TRANSFER, _addr_word(pm), _addr_word(alice)], "data": "0xzzzz"},
        {"address": TOK, "transactionHash": "0xtx1", "topics": [rh_index.TRANSFER, _addr_word(pm)], "data": "0x" + _pad32(500)},
        {"address": TOK, "transactionHash": "0xtx1", "topics": [rh_index.TRANSFER, _addr_word(pm), _addr_word(alice)], "data": None},
        "not-a-dict",
    ]
    swaps = [{"tx_hash": "0xtx1", "pool_id": PID, "side": 1}]
    assert rh_index.traders_from_transfers([*malformed, good], swaps, {PID: TOK}) == {("0xtx1", PID): alice}
    assert evm_index.traders_from_transfers([*malformed, good], swaps, {PID: TOK}, ely.ELY_SPEC) == {("0xtx1", PID): alice}


# ==============================================================================
# 3. [GAP-07] Dynamic honeypot/tax simulation & fail-closed creator_can_move
# ==============================================================================
def test_gap07_simulate_round_trip_flags_revert_on_sell_and_high_tax():
    """eth_call round-trip simulation flags revert-on-sell and transfer tax > MAX_TOKEN_TAX_BPS while passing clean tokens."""
    pk = evm_u4.pool_key(ZERO, TOK, 3000, 60, ZERO)  # 30 bps static LP fee each way => 60 bps round trip
    quoter = config.V4_QUOTER.lower()
    amt_in = 10 ** 15

    class SimRpc:
        def __init__(self, *, sell_reverts: bool = False, sell_return_ratio: float = 0.99, approve_reverts: bool = False):
            self.sell_reverts = sell_reverts
            self.sell_return_ratio = sell_return_ratio
            self.approve_reverts = approve_reverts

        def call(self, method, params):
            assert method == "eth_call"
            tx = params[0]
            to = tx["to"].lower()
            data = tx["data"]
            if to == quoter:
                # Buy quote has zeroForOne=True (input=ZERO); sell quote has zeroForOne=False (input=TOK)
                buy_prefix = "0x" + evm_u4.quote_calldata(pk, ZERO, amt_in).hex()
                if data == buy_prefix:
                    return "0x" + abi.encode(["uint256", "uint256"], [10 ** 20, 120_000]).hex()
                if self.sell_reverts:
                    raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted: sell blocked"})
                out_amt = int(amt_in * self.sell_return_ratio)
                return "0x" + abi.encode(["uint256", "uint256"], [out_amt, 130_000]).hex()
            if data.startswith("0x" + evm_tc.APPROVE_SEL):
                if self.approve_reverts:
                    raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted: approve blocked"})
                return "0x" + _pad32(1)
            if data.startswith("0x" + evm_tc.BALANCE_OF_SEL):
                return "0x" + _pad32(10 ** 21)
            if data.startswith("0x" + evm_tc.TRANSFER_SEL):
                return "0x" + _pad32(1)
            raise AssertionError(f"unexpected call {tx}")

    # 1. Clean token (1% total RT loss - 0.60% LP = 40 bps <= 500 bps) passes
    ok_res = evm_tc.simulate_round_trip(SimRpc(sell_return_ratio=0.99), TOK, pool_key=pk, quoter=quoter, quote_asset=ZERO, holder=PM)
    assert ok_res["ok"] is True and ok_res["skipped"] is False and ok_res["tax_bps"] == pytest.approx(40.0, abs=1.0)

    # 2. Revert-on-sell honeypot is refused
    rev_res = evm_tc.simulate_round_trip(SimRpc(sell_reverts=True), TOK, pool_key=pk, quoter=quoter, quote_asset=ZERO, holder=PM)
    assert rev_res["ok"] is False and rev_res["revert_on_sell"] is True and "sell" in rev_res["reason"].lower()

    # 3. Excessive transfer tax (20% RT loss - 0.60% LP = 1940 bps > MAX_TOKEN_TAX_BPS=500) is refused
    tax_res = evm_tc.simulate_round_trip(SimRpc(sell_return_ratio=0.80), TOK, pool_key=pk, quoter=quoter, quote_asset=ZERO, holder=PM)
    assert tax_res["ok"] is False and tax_res["tax_bps"] > evm_tc.MAX_TOKEN_TAX_BPS and "tax" in tax_res["reason"].lower()

    # 4. Approve-revert honeypot is refused even without quoter
    app_res = evm_tc.simulate_round_trip(SimRpc(approve_reverts=True), TOK, holder=PM)
    assert app_res["ok"] is False and "approve" in app_res["reason"].lower()

    # 5. Pure static mode (no RPC) skips cleanly
    skip_res = evm_tc.simulate_round_trip(None, TOK)
    assert skip_res["ok"] is True and skip_res["skipped"] is True


def test_gap07_creator_can_move_inspects_all_privileged_actors_and_fails_closed(db_conn, monkeypatch):
    """creator_can_move checks deployer, owner(), admin(), EIP-1967 ADMIN_SLOT, fails CLOSED on RPC error,
    and is enforced identically in rh/v4_universe.py and rh/v4_facts.py."""
    pool_init = "0x" + "11" * 20
    deployer = "0x" + "22" * 20
    owner_addr = "0x" + "33" * 20
    admin_addr = "0x" + "44" * 20
    eip1967_admin = "0x" + "55" * 20

    class ActorRpc:
        def __init__(self, *, moves: set[str] | None = None, owner: str | None = None, admin: str | None = None,
                     slot_admin: str | None = None, rpc_err_on: str | None = None, tx_sender: str | None = pool_init):
            self.moves = {a.lower() for a in (moves or set())}
            self.owner = owner
            self.admin = admin
            self.slot_admin = slot_admin
            self.rpc_err_on = rpc_err_on
            self.tx_sender = tx_sender

        def tx_by_hash(self, h):
            if self.rpc_err_on == "tx":
                raise EvmRpcError("eth_getTransactionByHash", {"code": -32000, "message": "timeout"})
            return {"from": self.tx_sender} if self.tx_sender else None

        def call(self, method, params):
            if method == "eth_getStorageAt":
                slot = params[1].lower()
                if self.rpc_err_on == "storage":
                    raise EvmRpcError("eth_getStorageAt", {"code": -32000, "message": "node down"})
                if slot == evm_tc.ADMIN_SLOT and self.slot_admin:
                    return _addr_word(self.slot_admin)
                return "0x" + "00" * 32
            assert method == "eth_call"
            tx = params[0]
            data = tx["data"]
            if data == "0x" + evm_tc.OWNER_SEL:
                if self.rpc_err_on == "owner":
                    raise EvmRpcError("eth_call", {"code": -32000, "message": "header not found"})
                if self.owner:
                    return _addr_word(self.owner)
                raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted"})
            if data == "0x" + evm_tc.ADMIN_GETTER_SEL:
                if self.admin:
                    return _addr_word(self.admin)
                raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted"})
            if data.startswith("0x" + evm_tc.TRANSFER_FROM):
                if self.rpc_err_on == "transferFrom":
                    raise EvmRpcError("eth_call", {"code": -32000, "message": "header not found"})
                if tx["from"].lower() in self.moves:
                    return "0x" + _pad32(1)
                raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted"})
            raise AssertionError(f"unexpected call {method} {params}")

    # Safe when NO privileged actor can move
    assert evm_tc.creator_can_move(ActorRpc(owner=owner_addr, admin=admin_addr), TOK, pool_init, PM, deployer=deployer) is False
    # Unsafe when actual contract deployer (NOT pool initializer!) can move
    assert evm_tc.creator_can_move(ActorRpc(moves={deployer}), TOK, pool_init, PM, deployer=deployer) is True
    # Unsafe when owner() can move
    assert evm_tc.creator_can_move(ActorRpc(moves={owner_addr}, owner=owner_addr), TOK, pool_init, PM) is True
    # Unsafe when admin() can move
    assert evm_tc.creator_can_move(ActorRpc(moves={admin_addr}, admin=admin_addr), TOK, pool_init, PM) is True
    # Unsafe when EIP-1967 ADMIN_SLOT holder can move
    assert evm_tc.creator_can_move(ActorRpc(moves={eip1967_admin}, slot_admin=eip1967_admin), TOK, pool_init, PM) is True
    # FAIL CLOSED on ANY non-revert RPC error or unknown creator
    assert evm_tc.creator_can_move(ActorRpc(rpc_err_on="transferFrom"), TOK, pool_init, PM) is True
    assert evm_tc.creator_can_move(ActorRpc(rpc_err_on="storage"), TOK, pool_init, PM) is True
    assert evm_tc.creator_can_move(ActorRpc(rpc_err_on="owner"), TOK, pool_init, PM) is True
    assert evm_tc.creator_can_move(ActorRpc(), TOK, None, PM) is True

    # Wired into rh/v4_universe.run_checks: RPC error fails CLOSED -> status='refused' (NEVER 'ok')
    tok_u = "0x" + "91" * 20
    monkeypatch.setattr(rh_u4_univ.token_check, "check", lambda rpc, t: {
        "ok": True, "reason": "no owner or admin powers", "symbol": "TST", "name": "Test",
        "decimals": 18, "supply_raw": 10 ** 27, "powers": [], "owner": None, "template": next(iter(rh_tpl.KNOWN_GOOD)),
    })
    with transaction() as conn:
        conn.execute("DELETE FROM rh_v4_tokens WHERE token = %s", (tok_u,))
        conn.execute("DELETE FROM rh_v4_keys WHERE pool_id = 'POOL_GAP07'")
        conn.execute("INSERT INTO rh_v4_keys (pool_id, currency0, currency1, init_block, init_tx) VALUES ('POOL_GAP07', %s, %s, 1, '0xinit_g7')", (ZERO, tok_u))
        conn.execute("INSERT INTO rh_v4_tokens (token, first_pool, status, quote_asset) VALUES (%s, 'POOL_GAP07', 'pending', %s)", (tok_u, ZERO))
        out = rh_u4_univ.run_checks(conn, ActorRpc(rpc_err_on="transferFrom"), limit=5)
        row = conn.execute("SELECT status, reason FROM rh_v4_tokens WHERE token = %s", (tok_u,)).fetchone()
        conn.rollback()
    assert out["refused"] == 1 and out["ok"] == 0 and row["status"] == "refused"

    # Wired into rh/v4_facts.check_creator_safe: backdoored mint deployer refuses token & disables pool indexing
    tok_f = "0x" + "92" * 20
    pid_f = "0x" + "93" * 32
    with transaction() as conn:
        conn.execute("INSERT INTO rh_v4_tokens (token, status) VALUES (%s, 'ok') ON CONFLICT (token) DO UPDATE SET status = 'ok'", (tok_f,))
        conn.execute("INSERT INTO rh_pools (pool_id, token, currency0, currency1, token_is_0, quote_asset, is_pons, kind, indexed) "
                     "VALUES (%s, %s, %s, %s, false, %s, false, 'v4', true) ON CONFLICT (pool_id) DO UPDATE SET indexed = true",
                     (pid_f, tok_f, ZERO, tok_f, ZERO))
        safe = rh_facts.check_creator_safe(conn, ActorRpc(moves={deployer}), tok_f, deployer)
        v4_row = conn.execute("SELECT status, reason FROM rh_v4_tokens WHERE token = %s", (tok_f,)).fetchone()
        p_row = conn.execute("SELECT indexed FROM rh_pools WHERE pool_id = %s", (pid_f,)).fetchone()
        conn.rollback()
    assert safe is False and v4_row["status"] == "refused" and p_row["indexed"] is False


# ==============================================================================
# 4. [GAP-06] rh/mr_1h.py Dead-Token Loss, Survivorship Leakage & Wall-Clock Hold
# ==============================================================================
def test_gap06_dead_token_zero_post_entry_bars_books_total_loss():
    """Suite 3 Test 5 (inverted): token with 0 1m bars strictly after i_en up to ex_end + 7200 books dead_rug (-1.0)."""
    t0 = 1_760_000_000 - (1_760_000_000 % 3600)
    ex_end = t0 + 16 * 3600
    # Only a single entry bar at t0 + 60, then token rugs and dies (zero bars after i_en!)
    ts_dead = np.array([t0 + 60], dtype=np.int64)
    c_dead = np.array([1.0], dtype=np.float64)
    rq_dead = np.array([50.0 * config.RH_ETH_PER_SOL], dtype=np.float64)
    fr_dead = np.array([0.0099], dtype=np.float64)

    # Also test token with next bar WAY past ex_end + 7200 (still zero bars strictly after i_en up to ex_end + 7200)
    ts_zombie = np.array([t0 + 60, ex_end + 10_000], dtype=np.int64)
    c_zombie = np.array([1.0, 1.0], dtype=np.float64)
    rq_zombie = np.full(2, 50.0 * config.RH_ETH_PER_SOL, dtype=np.float64)
    fr_zombie = np.full(2, 0.0099, dtype=np.float64)

    sigs = [
        {"strat": "rsi2_no_trend", "mint": "DEAD", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
         "sig_end": t0, "ex_end": ex_end, "why": "dead_end", "dist": 0.12, "rt_est": 0.02},
        {"strat": "rsi2_no_trend", "mint": "ZOMBIE", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
         "sig_end": t0, "ex_end": ex_end, "why": "timeout", "dist": 0.12, "rt_est": 0.02},
    ]
    trades = mr_1h.simulate_trades_1m(
        {"DEAD": (ts_dead, c_dead, rq_dead, fr_dead), "ZOMBIE": (ts_zombie, c_zombie, rq_zombie, fr_zombie)},
        sigs, stop_loss_frac=0.0, size_sol_eq=0.1,
    )
    assert len(trades) == 2
    for tr in trades:
        assert tr["exit_kind"] == "dead_rug"
        assert tr["ret"] == -1.0
        assert tr["ex_ts"] == ex_end
        assert tr["hold_min"] == pytest.approx((ex_end - (t0 + 60)) / 60.0)
        assert tr["hold_min"] > 0.0


def test_gap06_wall_clock_max_hold_h_not_active_bar_index():
    """max_hold_h uses UTC wall-clock seconds (sig_end + max_hold_h * 3600), not active hourly bar index."""
    base_h = int(datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc).timestamp())
    rq = 50.0 * config.RH_ETH_PER_SOL
    vol = 40.0 * config.RH_ETH_PER_SOL
    rows = []
    # 35 contiguous warm bars: steady at 1e-5, then sharp drop on bar 34 triggering rsi2_no_trend
    for i in range(35):
        px = 1e-5 if i < 32 else (0.85e-5 if i == 32 else (0.65e-5 if i == 33 else 0.40e-5))
        rows.append({"mint": "SPARSE", "h_s": base_h + i * 3600, "open": px, "high": px, "low": px, "close": px,
                     "vol": vol, "resq": rq, "fee_rate": 0.0099})
    sig_end = base_h + 34 * 3600 + 3600  # bar 34 ends at base_h + 35*3600
    # Bar 35 (entry hour, immediately after sig_end): still depressed (below SMA5)
    rows.append({"mint": "SPARSE", "h_s": sig_end, "open": 0.40e-5, "high": 0.40e-5, "low": 0.40e-5, "close": 0.40e-5,
                 "vol": vol, "resq": rq, "fee_rate": 0.0099})
    # Bar 36 is 48 UTC hours later (WELL past 16h max_hold_h!) and rebounds strongly above SMA5!
    # Under the old active-bar-index bug (t_en_h + 16), bar 36 would have been used as a "sig" exit at +48h!
    rows.append({"mint": "SPARSE", "h_s": sig_end + 48 * 3600, "open": 2.0e-5, "high": 2.0e-5, "low": 2.0e-5, "close": 2.0e-5,
                 "vol": vol, "resq": rq, "fee_rate": 0.0099})

    sigs, _ = mr_1h.generate_signals(pd.DataFrame(rows), {"SPARSE": "eth"}, strats=("rsi2_no_trend",))
    matching = [s for s in sigs if s["sig_end"] == sig_end]
    assert len(matching) == 1
    assert matching[0]["ex_end"] == sig_end + 16 * 3600
    assert matching[0]["why"] == "timeout"


def test_gap06_causal_universe_no_full_corpus_survivorship_leakage(tmp_path):
    """load_hourly_duckdb keeps short-lived (< 600 1m bars) rugged tokens causally; future bars never alter past signals."""
    base_ts = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    rq = 50.0 * config.RH_ETH_PER_SOL
    recs = []
    # Token SHORT_RUG has ONLY 36 1m bars total (1 per hour for 36 hours -> < 600 1m bars!), triggers signal on hour 34, dies on hour 35
    for i in range(36):
        px = 1e-5 if i < 32 else (0.85e-5 if i == 32 else (0.65e-5 if i == 33 else 0.40e-5))
        ts = base_ts + timedelta(hours=i, minutes=1)
        recs.append({"mint": "SHORT_RUG", "ts": ts, "open": px, "high": px, "low": px, "close": px,
                     "buy_sol": 20.0 * config.RH_ETH_PER_SOL, "sell_sol": 20.0 * config.RH_ETH_PER_SOL,
                     "resq_sol": rq, "fee_rate": 0.0099})
    p_day1 = tmp_path / "2026-10-01.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(recs)), p_day1)

    # Second file extends SHORT_RUG by 700 future 1m bars (would have crossed the old 600-bar full-corpus threshold!)
    fut_recs = []
    for m in range(700):
        ts = base_ts + timedelta(hours=40, minutes=m)
        fut_recs.append({"mint": "SHORT_RUG", "ts": ts, "open": 1e-5, "high": 1e-5, "low": 1e-5, "close": 1e-5,
                         "buy_sol": 1.0 * config.RH_ETH_PER_SOL, "sell_sol": 1.0 * config.RH_ETH_PER_SOL,
                         "resq_sol": rq, "fee_rate": 0.0099})
    p_day2 = tmp_path / "2026-10-02.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(fut_recs)), p_day2)

    con1, h1, n1 = mr_1h.load_hourly_duckdb([str(p_day1)])
    con1.close()
    con2, h2, n2 = mr_1h.load_hourly_duckdb([str(p_day1), str(p_day2)])
    con2.close()

    assert n1 == 1 and n2 == 1
    sig_end_target = int((base_ts + timedelta(hours=35)).timestamp())
    s1, _ = mr_1h.generate_signals(h1, {"SHORT_RUG": "eth"}, strats=("rsi2_no_trend",))
    s2, _ = mr_1h.generate_signals(h2, {"SHORT_RUG": "eth"}, strats=("rsi2_no_trend",))
    assert [s["sig_end"] for s in s1 if s["sig_end"] <= sig_end_target] == [s["sig_end"] for s in s2 if s["sig_end"] <= sig_end_target]
    assert sig_end_target in [s["sig_end"] for s in s1]
    assert mr_1h.MR_VERSION == "rh-mr-1h-2"


def test_cons01_discover_and_cross_range_outlier_corroboration_and_v3_slot0(db_conn):
    """discover() passes V4_SWAP_TOPIC0 and skips ModifyLiquidity; cross-range separate-block outliers corroborate; V3 slot0 verifies."""
    pool_v3 = "0x" + "b7" * 20
    hop_v3 = {"pool": pool_v3, "emitter": pool_v3, "token0": ZERO, "token1": USDG, "dec0": 18, "dec1": 18, "token_in": ZERO}
    hop_v4 = {"pool": PID, "emitter": PM, "token0": ZERO, "token1": USDG, "dec0": 18, "dec1": 18, "token_in": ZERO}
    sp_1x = v4.Q96
    sp_10x = int(math.sqrt(10.0) * v4.Q96)

    # 1. discover() sends V4_SWAP_TOPIC0 and ignores ModifyLiquidity emitted by attacker contract
    seen_disc_topics = []
    attacker_em = "0x" + "de" * 20

    class DiscoverRpc:
        def block_number(self):
            return 500_000

        def get_logs_multi(self, addrs, lo, hi, topics):
            seen_disc_topics.append(topics)
            return [_v4_modify_liq_log(PID, lo, delta=-1000, emitter=attacker_em), _v4_swap_log(PID, lo + 1, sp_1x, emitter=PM)]

        def eth_call(self, to, data):
            return "0x" + _pad32(18)

    class FakeKyber:
        def get_route(self, asset, dst, amt, included_sources=None):
            return {"routeSummary": {"route": [[{"tokenIn": asset, "tokenOut": WETH, "pool": PID, "poolType": "uniswap-v4"}]]}}

    asset_d = "0x" + "c4" * 20
    with transaction() as conn:
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'D', 'stock', 18) ON CONFLICT DO NOTHING", (asset_d,))
        hops = rh_prices.discover(conn, DiscoverRpc(), asset_d, 18, kyber=FakeKyber())
        conn.rollback()
    assert seen_disc_topics and seen_disc_topics[0] == [rh_prices.V4_SWAP_TOPIC0, PID]
    assert hops[0]["emitter"] == PM  # ignored attacker_em's ModifyLiquidity

    # 2. Cross-range corroboration across two separate scan_asset calls (block 100 in range 1, block 101 in range 2)
    state: dict = {"0": [1_790_000_000, sp_1x]}
    with transaction() as conn:
        n1 = rh_prices.scan_asset(conn, None, asset_d, [hop_v4], 100, 100, state,
                                  lambda bs: {b: 1_790_000_060 + b * 60 for b in bs},
                                  logs_by_hop={(PM, PID): [_v4_swap_log(PID, 100, sp_10x)]})
        assert n1 == 0 and int(state["0"][1]) == sp_1x and "pending:0" in state
        n2 = rh_prices.scan_asset(conn, None, asset_d, [hop_v4], 101, 101, state,
                                  lambda bs: {b: 1_790_000_060 + b * 60 for b in bs},
                                  logs_by_hop={(PM, PID): [_v4_swap_log(PID, 101, sp_10x)]})
        assert n2 == 1 and int(state["0"][1]) == sp_10x and "pending:0" not in state
        conn.rollback()

    # 3. V3 standalone pool slot0() verification confirms an outlier jump
    v3_swap = {"address": pool_v3, "topics": [rh_prices.SWAP_V3], "blockNumber": hex(200), "logIndex": "0x0",
               "data": "0x" + _pad32(-1) + _pad32(1) + _pad32(sp_10x) + _pad32(10 ** 18) + _pad32(0)}

    class V3Slot0Rpc:
        def __init__(self):
            self.called = []

        def eth_call(self, to, data):
            self.called.append((to, data))
            return "0x" + _pad32(sp_10x) + _pad32(0)

    state_v3: dict = {"0": [1_790_000_000, sp_1x]}
    rpc_v3 = V3Slot0Rpc()
    with transaction() as conn:
        nv3 = rh_prices.scan_asset(conn, rpc_v3, asset_d, [hop_v3], 200, 200, state_v3,
                                   lambda bs: {b: 1_790_000_060 + b * 60 for b in bs},
                                   logs_by_hop={(pool_v3, pool_v3): [v3_swap]})
        conn.rollback()
    assert nv3 == 1 and rpc_v3.called == [(pool_v3, rh_prices._V3_SLOT0_DATA)]


def test_cons05_run_once_stops_on_prefetch_reorg_and_ely_rollback_and_stitch_errors(db_conn, monkeypatch):
    """run_once never consumes orphaned Prefetch logs after reorg; ely rollback handles anti-snipe fee_obs; stitch fails closed."""
    step_called = []
    monkeypatch.setattr(rh_index, "step", lambda *a, **k: step_called.append(a) or {"swaps": 99})

    class ReorgRpc:
        def block_number(self):
            return 105

        def block(self, n, full=False):
            fk = "b" if n >= 100 else "a"
            pfk = "b" if n - 1 >= 100 else "a"
            return {"number": hex(n), "timestamp": hex(1_790_000_000 + n * 10), "hash": _h(n, fk), "parentHash": _h(n - 1, pfk)}

    blks = {n: {"number": hex(n), "timestamp": hex(1_790_000_000 + n * 10), "hash": _h(n, "b"), "parentHash": _h(n - 1, "b")}
            for n in range(101, 106)}
    pre = rh_prefetch.Prefetch(ReorgRpc(), 101, 105, [_v4_swap_log(PID, 101, v4.Q96)], {}, [], "hypersync", blocks=blks)

    with transaction() as conn:
        old = conn.execute("SELECT block, range_blocks, detail FROM rh_scan WHERE name = 'rh'").fetchone()
        conn.execute("DELETE FROM rh_block_hashes WHERE block BETWEEN 95 AND 110")
        conn.execute("INSERT INTO rh_block_hashes (block, hash, parent_hash) VALUES (99, %s, %s), (100, %s, %s)",
                     (_h(99, "a"), _h(98, "a"), _h(100, "a"), _h(99, "a")))
        det = {"tip_block": 100, "tip_hash": _h(100, "a"), "tip_hashes": {"99": _h(99, "a"), "100": _h(100, "a")}}
        conn.execute("INSERT INTO rh_scan (name, block, range_blocks, detail) VALUES ('rh', 100, 500, %s::jsonb) "
                     "ON CONFLICT (name) DO UPDATE SET block = 100, range_blocks = 500, detail = EXCLUDED.detail", (json.dumps(det),))
    try:
        res = rh_index.run_once(pre, max_ranges=1, head=105)
        assert res["through"] == 99 and res["ranges"] == 0 and res.get("reorg") is True
        assert pre.invalidated is True and pre.logs == []
        assert step_called == []  # orphaned Prefetch logs were NEVER passed to step()!
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_block_hashes WHERE block BETWEEN 95 AND 110")
            if old is None:
                conn.execute("DELETE FROM rh_scan WHERE name = 'rh'")
            else:
                conn.execute("UPDATE rh_scan SET block = %s, range_blocks = %s, detail = %s WHERE name = 'rh'",
                             (old["block"], old["range_blocks"], json.dumps(old["detail"]) if old["detail"] is not None else None))

    # HyperRpc stitch fails closed when HyperSync hash is missing or canonical RPC lacks block through+1
    class NoHashHs:
        height = 100
        last_blocks: dict = {}

        def get_logs(self, addresses, lo, hi, topics=None, upto=False):
            return ([], 100)

    hrpc_no_hash = object.__new__(evm_rpc.HyperRpc)
    hrpc_no_hash.spec = SimpleNamespace(rpc_url_logs=lambda: None)
    hrpc_no_hash.hs = NoHashHs()
    hrpc_no_hash.call = lambda m, p=None: [] if m == "eth_getLogs" else {"hash": _h(100, "a"), "parentHash": _h(99, "a")}
    with pytest.raises(evm_rpc.StitchHashMismatchError, match="missing HyperSync block hash"):
        hrpc_no_hash.get_logs_multi([PM], 95, 105)

    class LagStitchHs:
        height = 100
        last_blocks = {100: {"hash": _h(100, "a"), "parentHash": _h(99, "a")}}

        def get_logs(self, addresses, lo, hi, topics=None, upto=False):
            return ([], 100)

    hrpc_lag = object.__new__(evm_rpc.HyperRpc)
    hrpc_lag.spec = SimpleNamespace(rpc_url_logs=lambda: None)
    hrpc_lag.hs = LagStitchHs()
    hrpc_lag.call = lambda m, p=None: (
        [] if m == "eth_getLogs"
        else ({"hash": _h(100, "a"), "parentHash": _h(99, "a")} if int(p[0], 16) == 100 else None)
    )
    with pytest.raises(evm_rpc.StitchHashMismatchError, match="missing block 101"):
        hrpc_lag.get_logs_multi([PM], 95, 105)

    # Direct evict_from(block_num) with rpc=None purges across all cached URLs (rh_bt shares evm_bt._CACHE)
    evm_bt._CACHE["u_evict"] = {"hdr": {10: 100, 11: 110, 12: 120}, "starts": {60: 10, 120: 11}}
    try:
        assert evm_bt.evict_from(11) == 3 and set(evm_bt._CACHE["u_evict"]["hdr"]) == {10} and set(evm_bt._CACHE["u_evict"]["starts"]) == {60}
        rh_bt._CACHE["u_evict"] = {"hdr": {10: 100, 11: 110, 12: 120}, "starts": {60: 10, 120: 11}}
        assert rh_bt.evict_from(11) == 3 and set(rh_bt._CACHE["u_evict"]["hdr"]) == {10} and set(rh_bt._CACHE["u_evict"]["starts"]) == {60}
    finally:
        evm_bt._CACHE.pop("u_evict", None)
        rh_bt._CACHE.pop("u_evict", None)


def test_gap07_check_with_simulation_and_eip1967_impl_admin_and_missing_init_tx(db_conn, monkeypatch):
    """token_check.check integrates round-trip simulation; creator_can_move follows EIP-1967 IMPL_SLOT; v4_universe/v4_facts fail closed."""
    impl_addr = "0x" + "66" * 20
    impl_admin = "0x" + "77" * 20
    pool_init = "0x" + "11" * 20
    pk = evm_u4.pool_key(ZERO, TOK, 3000, 60, ZERO)
    quoter = config.V4_QUOTER.lower()

    # 1. creator_can_move follows EIP-1967 IMPL_SLOT to inspect implementation's admin()
    class ImplProxyRpc:
        def call(self, method, params):
            if method == "eth_getStorageAt":
                target, slot = params[0].lower(), params[1].lower()
                if target == TOK and slot == evm_tc.IMPL_SLOT:
                    return _addr_word(impl_addr)
                return "0x" + "00" * 32
            tx = params[0]
            if tx["data"] == "0x" + evm_tc.ADMIN_GETTER_SEL and tx["to"].lower() == impl_addr:
                return _addr_word(impl_admin)
            if tx["data"].startswith("0x" + evm_tc.TRANSFER_FROM):
                if tx["from"].lower() == impl_admin:
                    return "0x" + _pad32(1)
                raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted"})
            raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted"})

    assert evm_tc.creator_can_move(ImplProxyRpc(), TOK, pool_init, PM) is True

    # 2. token_check.check with simulate=True flags honeypot revert-on-sell even when static bytecode looks clean
    word0 = "0x" + "00" * 32
    clean_code = "0x60006000"

    class StaticAndSimRpc:
        def batch(self, calls):
            return [clean_code, word0, word0, "0x" + _pad32(18), None, None, "0x" + _pad32(10 ** 27), word0]

        def call(self, method, params):
            tx = params[0]
            if tx["to"].lower() == quoter:
                buy_cd = "0x" + evm_u4.quote_calldata(pk, ZERO, 10 ** 15).hex()
                if tx["data"] == buy_cd:
                    return "0x" + abi.encode(["uint256", "uint256"], [10 ** 20, 100_000]).hex()
                raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted: sell blocked"})
            return "0x" + _pad32(1)

    res_hp = evm_tc.check(StaticAndSimRpc(), TOK, pool_key=pk, quoter=quoter, quote_asset=ZERO, holder=PM)
    assert res_hp["ok"] is False and res_hp["simulation"]["revert_on_sell"] is True

    # 3. rh/v4_universe.run_checks fails CLOSED when init_tx is NULL (cannot skip creator_can_move!)
    tok_null = "0x" + "94" * 20
    monkeypatch.setattr(rh_u4_univ.token_check, "check", lambda rpc, t: {
        "ok": True, "reason": "no owner or admin powers", "symbol": "NUL", "name": "NullTx",
        "decimals": 18, "supply_raw": 10 ** 27, "powers": [], "owner": None, "template": next(iter(rh_tpl.KNOWN_GOOD)),
    })
    with transaction() as conn:
        conn.execute("DELETE FROM rh_v4_tokens WHERE token = %s", (tok_null,))
        conn.execute("DELETE FROM rh_v4_keys WHERE pool_id = 'POOL_NULL_TX'")
        conn.execute("INSERT INTO rh_v4_keys (pool_id, currency0, currency1, init_block, init_tx) VALUES ('POOL_NULL_TX', %s, %s, 1, NULL)", (ZERO, tok_null))
        conn.execute("INSERT INTO rh_v4_tokens (token, first_pool, status, quote_asset) VALUES (%s, 'POOL_NULL_TX', 'pending', %s)", (tok_null, ZERO))
        out = rh_u4_univ.run_checks(conn, SimpleNamespace(), limit=5)
        row = conn.execute("SELECT status, reason FROM rh_v4_tokens WHERE token = %s", (tok_null,)).fetchone()
        conn.rollback()
    assert out["refused"] == 1 and out["ok"] == 0 and row["status"] == "refused" and "missing init_tx" in row["reason"]

    # 4. rh/v4_facts.check_creator_safe fails CLOSED on RPC error
    class ErrRpc:
        def call(self, method, params):
            raise EvmRpcError(method, {"code": -32000, "message": "upstream 503"})

    tok_fe = "0x" + "95" * 20
    with transaction() as conn:
        conn.execute("INSERT INTO rh_v4_tokens (token, status) VALUES (%s, 'ok') ON CONFLICT (token) DO UPDATE SET status = 'ok'", (tok_fe,))
        assert rh_facts.check_creator_safe(conn, ErrRpc(), tok_fe, pool_init) is False
        assert conn.execute("SELECT status FROM rh_v4_tokens WHERE token = %s", (tok_fe,)).fetchone()["status"] == "refused"
        conn.rollback()


def test_gap06_dead_rug_with_stop_loss_and_bollinger_24h_wall_clock():
    """dead_rug still books ret=-1.0 when stop_loss_frac > 0 and sets busy_ts; bollinger_20_2 enforces 24h UTC wall-clock hold."""
    t0 = 1_760_000_000 - (1_760_000_000 % 3600)
    ex_end = t0 + 24 * 3600
    ts_a = np.array([t0 + 60], dtype=np.int64)
    c_a = np.array([1.0], dtype=np.float64)
    rq_a = np.array([50.0 * config.RH_ETH_PER_SOL], dtype=np.float64)
    fr_a = np.array([0.0099], dtype=np.float64)
    sigs = [
        {"strat": "bollinger_20_2", "mint": "D2", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
         "sig_end": t0, "ex_end": ex_end, "why": "dead_end", "dist": 0.15, "rt_est": 0.02},
        # Overlapping signal inside dead_rug hold window must be skipped by busy_ts
        {"strat": "bollinger_20_2", "mint": "D2", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
         "sig_end": t0 + 3600, "ex_end": ex_end + 3600, "why": "dead_end", "dist": 0.15, "rt_est": 0.02},
    ]
    trs = mr_1h.simulate_trades_1m({"D2": (ts_a, c_a, rq_a, fr_a)}, sigs, stop_loss_frac=0.25, size_sol_eq=0.1)
    assert len(trs) == 1 and trs[0]["exit_kind"] == "dead_rug" and trs[0]["ret"] == -1.0 and trs[0]["ex_ts"] == ex_end

