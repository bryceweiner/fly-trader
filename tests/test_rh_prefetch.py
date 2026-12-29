"""A live RH pass reads its logs once (rh/prefetch.py): eth_getLogs coverage and matching, the index step and the price
scan answered from memory (only the swappers' Transfers go out), HyperSync's multi-selection query, the RPC taking a pass
over while HyperSync fails and handing it back, the RPC's span halving under its log cap, and the next pass timed to the
moment a minute can be written."""
import json
from pathlib import Path

import httpx
import pytest

from fly_trader import config
from fly_trader.db.connection import transaction
from fly_trader.rh import hypersync as H, index, prefetch, prices, stream, v4

LOGS = json.loads((Path(__file__).parent / "fixtures" / "rh_logs.json").read_text())
ETH = "0x" + "00" * 20


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(config, "RH_HYPERSYNC_RPM", 1e6)
    prefetch._STATE.update(down_until=0.0, down_since=None, last_error=None, rpc_span=prefetch.RPC_SPAN)
    yield
    prefetch._STATE.update(down_until=0.0, down_since=None, last_error=None, rpc_span=prefetch.RPC_SPAN)


def _log(addr, topics, block, li=0, data="0x"):
    return {"address": addr, "topics": topics, "data": data, "blockNumber": hex(block), "logIndex": hex(li), "transactionHash": f"0x{block:064x}",
            "blockHash": "0xbb", "blockTimestamp": hex(1_790_000_000 + block)}


def test_coverage_follows_eth_getlogs_semantics():
    sels = [{"address": ["0xaa", "0xbb"], "topics": [["0xt1", "0xt2"]]}, {"address": ["0xcc"], "topics": [[], ["0xid1", "0xid2"]]}]
    assert prefetch.covered(["0xAA"], [["0xT1"]], sels)                      # a narrower request is covered
    assert prefetch.covered(["0xaa"], ["0xt2", "0xanything"], sels)          # a constraint the selection lacks is applied locally
    assert not prefetch.covered(["0xaa"], [["0xt3"]], sels)                  # a topic the selection did not fetch
    assert not prefetch.covered(["0xaa"], None, sels)                        # any topic0: more than was fetched
    assert not prefetch.covered(["0xaa", "0xdd"], [["0xt1"]], sels)          # an address outside the fetch
    assert not prefetch.covered(None, [["0xt1"]], sels)                      # any address: never from memory
    assert prefetch.covered(["0xcc"], [None, ["0xid2"]], sels) and not prefetch.covered(["0xcc"], [None, ["0xid3"]], sels)
    g = _log("0xAA", ["0xT1", "0xX"], 5)
    assert prefetch.matches(g, {"0xaa"}, prefetch._sets([["0xt1"], "0xx"])) and not prefetch.matches(g, {"0xaa"}, prefetch._sets([None, "0xy"]))


def test_hypersync_one_query_for_many_selections_each_log_once():
    bodies = []

    def handle(request):
        body = json.loads(request.content); bodies.append(body)
        lg = {"block_number": 10, "log_index": 1, "transaction_hash": "0x1", "block_hash": "0xb", "address": "0xAA", "data": "0x", "topic0": "0xt0"}
        return httpx.Response(200, json={"data": [{"logs": [lg, dict(lg)], "blocks": [{"number": b, "timestamp": hex(1000 + b)} for b in range(10, 21)]}],
                                         "next_block": 21, "archive_height": 20})
    hs = H.HyperSync("tok", url="https://hs.test", client=httpx.Client(transport=httpx.MockTransport(handle)))
    logs, through, ts = hs.get_logs_sel([H.selection(["0xAA"], [["0xT0"]]), H.selection(["0xaa"], [None, "0xID"])], 10, 30, upto=True, tries=1, all_blocks=True)
    assert len(bodies) == 1 and len(bodies[0]["logs"]) == 2 and bodies[0]["include_all_blocks"] is True
    assert bodies[0]["logs"][1] == {"address": ["0xaa"], "topics": [[], ["0xid"]]}
    assert len(logs) == 1 and through == 20 and ts[20] == 1020                 # the duplicate once; covered to the archive height


class FakeRpc:
    def __init__(self, hs=None):
        self.hs = hs; self.calls = []; self.url = "https://rpc.test"

    def get_logs_multi(self, addresses, lo, hi, topics=None):
        self.calls.append((tuple(addresses or ()), lo, hi, topics)); return []

    def block(self, tag, full=False):
        self.calls.append(("block", tag)); return {"number": hex(tag), "timestamp": hex(1)}


def test_a_live_index_step_reads_only_the_transfers_beyond_memory(monkeypatch):
    sw = dict(LOGS["v4_Swap"]); d = v4.decode(sw); b = d["block"]
    sw["blockTimestamp"] = hex(1_790_000_000)
    meme = "0x" + "a7" * 20
    with transaction() as conn:
        for t in ("rh_swaps", "rh_liquidity", "rh_pools"):
            conn.execute(f"DELETE FROM {t}")
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'ETH', 'eth', 18) ON CONFLICT (asset) DO NOTHING", (ETH,))
        conn.execute("INSERT INTO rh_pools (pool_id, token, currency0, currency1, token_is_0, quote_asset, is_pons) VALUES (%s, %s, %s, %s, false, %s, true)",
                     (d["pool_id"], meme, ETH, meme, ETH))
    rpc = FakeRpc(hs=object())
    sels = [H.selection([config.PONS_FACTORY, config.PONS_ROUTER, config.PONS_HOOK], index.PONS_TOPICS),
            H.selection([config.V4_POOL_MANAGER], [index.V4_TOPICS0]), H.selection([config.PONS_HOOK], [[index.FEE_TOPIC]])]
    pre = prefetch.Prefetch(rpc, b - 5, b + 5, [sw], {b + 5: 1_790_000_009}, sels, "hypersync")
    try:
        with transaction() as conn:
            n = index.step(conn, pre, b - 5, b + 5)
            row = conn.execute("SELECT pool_id, side FROM rh_swaps WHERE block = %s", (b,)).fetchone()
        assert n["swaps"] == 1 and row["pool_id"] == d["pool_id"]
        assert pre.served == 3 and pre.passed == 1                                # Pons, PoolManager and fee reads from memory
        assert rpc.calls == [((meme,), b, b, [index.TRANSFER])]                   # only the swappers' Transfers went out
        assert pre.block(b + 5)["timestamp"] == hex(1_790_000_009) and len(rpc.calls) == 1    # the last block's time from the fetch
    finally:
        with transaction() as conn:
            for t in ("rh_swaps", "rh_pools"):
                conn.execute(f"DELETE FROM {t}")


def test_the_price_scan_reads_from_memory(monkeypatch):
    plain = {"pool": "0x" + "b1" * 20, "emitter": "0x" + "b1" * 20, "token0": ETH, "token1": "0x" + "c1" * 20, "dec0": 18, "dec1": 18, "token_in": ETH}
    pid = "0x" + "d1" * 32
    mgr = {"pool": pid, "emitter": "0x" + "e1" * 20, "token0": ETH, "token1": "0x" + "c2" * 20, "dec0": 18, "dec1": 18, "token_in": ETH}
    with transaction() as conn:
        conn.execute("DELETE FROM rh_pools")
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals, ref_path) VALUES (%s, 'SPY', 'stock', 18, %s) "
                     "ON CONFLICT (asset) DO UPDATE SET ref_path = EXCLUDED.ref_path, class = 'stock'", ("0x" + "c1" * 20, json.dumps([plain, mgr])))
        conn.execute("INSERT INTO rh_pools (pool_id, token, currency0, currency1, quote_asset, is_pons) VALUES ('px', '0xt', %s, '0xt', %s, true)",
                     ("0x" + "c1" * 20, "0x" + "c1" * 20))
        sels = prefetch.selections(conn)
    try:
        swap_data = "0x" + ("0" * 64) * 2 + f"{2 ** 96:064x}" + ("0" * 64) * 3
        logs = [
            _log(plain["emitter"], [prices.SWAP_V3], 100, data=swap_data),
            _log(mgr["emitter"], [prices.V4_SWAP_TOPIC0, pid], 101, data=swap_data),
            _log(mgr["emitter"], [prices.V4_SWAP_TOPIC0, "0x" + "ee" * 32], 102, data=swap_data),
        ]
        rpc = FakeRpc(hs=object())
        pre = prefetch.Prefetch(rpc, 90, 110, logs, {}, sels, "hypersync")
        got = prices.fetch_pool_logs(pre, {prices._hop_key(plain): plain, prices._hop_key(mgr): mgr}, 95, 110)
        assert pre.passed == 0 and rpc.calls == []
        assert len(got[prices._hop_key(plain)]) == 1 and len(got[prices._hop_key(mgr)]) == 1     # the other pool's swap is not this hop's
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_pools"); conn.execute("UPDATE rh_assets SET ref_path = NULL WHERE asset = %s", ("0x" + "c1" * 20,))


class FailingHs:
    height = 0

    def __init__(self):
        self.fail = True; self.asked = 0

    def get_logs_sel(self, sels, lo, hi, upto=False, tries=3, all_blocks=False):
        self.asked += 1
        if self.fail:
            raise H.HyperSyncError("HyperSync failed 3 times: ConnectTimeout")
        return [], hi, {}


def test_hypersync_failing_moves_live_passes_to_the_rpc_and_back(monkeypatch):
    monkeypatch.setattr(prefetch, "selections", lambda conn: [H.selection([config.V4_POOL_MANAGER], [index.V4_TOPICS0])])
    events = []
    monkeypatch.setattr(prefetch, "record_event", lambda level, src, msg, detail=None: events.append((level, msg)))
    asked = []
    monkeypatch.setattr(prefetch.RhRpc, "get_logs_multi", lambda self, a, lo, hi, t=None: asked.append((tuple(a), lo, hi, t)) or [_log(config.V4_POOL_MANAGER, [index.V4_TOPICS0[1], "0xid"], lo)])
    hs = FailingHs(); rpc = FakeRpc(hs=hs)
    pre = prefetch.fetch(rpc, 1000, 5000)
    assert pre.source == "rpc" and (pre.lo, pre.hi) == (1000, 1000 + prefetch.RPC_SPAN - 1) and prefetch.hypersync_down()
    assert asked == [((config.V4_POOL_MANAGER.lower(),), 1000, 1399, None)]     # one read, every address, any topic
    assert pre.get_logs_multi([config.V4_POOL_MANAGER], 1000, 1399, [index.V4_TOPICS0]) and asked[1:] == []
    assert [e[0] for e in events] == ["warning"]
    pre2 = prefetch.fetch(rpc, 1400, 5000)                                     # inside the cooldown HyperSync is not asked
    assert pre2.source == "rpc" and hs.asked == 1 and len(events) == 1
    prefetch._STATE["down_until"] = 0.0; hs.fail = False                       # the cooldown is over and HyperSync answers
    pre3 = prefetch.fetch(rpc, 1800, 5000)
    assert pre3.source == "hypersync" and (pre3.lo, pre3.hi) == (1800, 5000) and not prefetch.hypersync_down()
    assert [e[0] for e in events] == ["warning", "info"]


def test_the_rpc_span_halves_under_its_log_cap(monkeypatch):
    monkeypatch.setattr(prefetch, "selections", lambda conn: [H.selection([config.V4_POOL_MANAGER], [index.V4_TOPICS0])])
    monkeypatch.setattr(prefetch, "record_event", lambda *a, **k: None)
    spans = []

    def rpc_logs(self, a, lo, hi, t=None):
        spans.append(hi - lo + 1)
        if hi - lo + 1 > 100:
            raise RuntimeError("evm rpc eth_getLogs error -32005: query exceeds limit of 10000 results")
        return []
    monkeypatch.setattr(prefetch.RhRpc, "get_logs_multi", rpc_logs)
    pre = prefetch.fetch(FakeRpc(hs=None), 0, 10_000)
    assert spans == [400, 200, 100] and pre.hi == 99 and prefetch._STATE["rpc_span"] == 200     # back up once a read succeeds


def test_the_next_pass_starts_when_a_minute_can_be_written(monkeypatch):
    monkeypatch.setattr(config, "RH_STREAM_POLL_S", 2.0)
    m = 1_790_000_040 - (1_790_000_040 % 60)
    assert stream._wait_s(m - 60, now=m + 1.0) == pytest.approx(1.5)            # the minute that just ended: at its grace
    assert stream._wait_s(m - 60, now=m + 30.0) == pytest.approx(0.05)          # overdue: at once
    assert stream._wait_s(m, now=m + 30.0) == pytest.approx(2.0)                # written: the poll, at most
    assert stream._wait_s(m, now=m + 59.0) == pytest.approx(2.0)


def test_hypersync_all_blocks_populates_block_hashes_for_prefetch():
    from fly_trader.evm import hypersync as EH, prefetch as EP
    for hs_mod, pre_cls, hs_factory in (
        (H, prefetch.Prefetch, lambda client: H.HyperSync("tok", url="https://hs.test", client=client)),
        (EH, EP.Prefetch, lambda client: EH.HyperSync("tok", url="https://hs.test", service="ely_hypersync", client=client)),
    ):
        bodies = []

        def handle(request):
            body = json.loads(request.content); bodies.append(body)
            blks = [
                {"number": b, "timestamp": hex(1000 + b), "hash": f"0x{b:064x}", "parent_hash": f"0x{b - 1:064x}"}
                for b in range(10, 13)
            ]
            return httpx.Response(200, json={"data": [{"logs": [], "blocks": blks}], "next_block": 13, "archive_height": 12})

        hs = hs_factory(httpx.Client(transport=httpx.MockTransport(handle)))
        _, through, ts = hs.get_logs_sel([hs_mod.selection(["0xaa"], [["0xt0"]])], 10, 12, upto=True, tries=1, all_blocks=True)
        assert through == 12 and ts[12] == 1012
        assert set(bodies[0]["field_selection"]["block"]) >= {"number", "timestamp", "hash", "parent_hash"}
        assert hs.last_blocks[12]["hash"] == f"0x{12:064x}"
        assert hs.last_blocks[12]["parentHash"] == f"0x{11:064x}"
        pre = pre_cls(FakeRpc(hs=hs), 10, 12, [], ts, [], "hypersync", blocks=hs.last_blocks)
        assert pre.block(12)["hash"] == f"0x{12:064x}" and pre.block(11)["parentHash"] == f"0x{10:064x}"


def test_stream_one_pass_skips_index_when_prefetch_at_archive_tip(monkeypatch):
    """When HyperSync archive_height == cursor (pre.hi < rng[0]), one_pass must call index.run_once with
    max_ranges=0 (zero range indexing; reorg check only) and clear any prior transient error in rh_stream_status."""
    index_calls = []
    status_writes = []

    class EmptyPre(prefetch.Prefetch):
        pass

    class StubRpc:
        hs = object()

        def block_number(self):
            return 200

    monkeypatch.setattr(stream, "_head", lambda rpc: 200)
    monkeypatch.setattr(prefetch, "fetch", lambda rpc, lo, hi: EmptyPre(rpc, lo, lo - 1, [], {}, [], "hypersync"))
    monkeypatch.setattr(index, "run_once", lambda *a, **k: index_calls.append((a, k)) or {"through": 195})
    monkeypatch.setattr(prices, "run_once", lambda *a, **k: {})
    monkeypatch.setattr("fly_trader.rh.wallet_skill.daily", lambda: 0)
    monkeypatch.setattr("fly_trader.rh.wallet_skill.load_today", lambda: {})
    monkeypatch.setattr(stream.minutes, "run_once", lambda *a, **k: {"minutes": 0, "through": 1_790_000_000})
    monkeypatch.setattr("fly_trader.rh.v4_universe.note", lambda logs: None)
    monkeypatch.setattr("fly_trader.rh.meta.run_once", lambda: {})
    monkeypatch.setattr(stream, "corpus_apart", lambda: {})
    monkeypatch.setattr(stream, "_status", lambda **kv: status_writes.append(kv))

    with transaction() as conn:
        old = conn.execute("SELECT block, range_blocks, detail FROM rh_scan WHERE name = %s", (index.CURSOR,)).fetchone()
        conn.execute("INSERT INTO rh_scan (name, block, range_blocks) VALUES (%s, 195, 500) "
                     "ON CONFLICT (name) DO UPDATE SET block = 195, range_blocks = 500", (index.CURSOR,))
    try:
        out = stream.one_pass(StubRpc())
        assert len(index_calls) == 1 and index_calls[0][1] == {"max_ranges": 0, "head": 200 - config.RH_CONFIRMATIONS}
        assert out["index_through"] == 195 and out["behind_blocks"] == 5
        assert status_writes and status_writes[-1]["error"] is None
    finally:
        with transaction() as conn:
            if old is None:
                conn.execute("DELETE FROM rh_scan WHERE name = %s", (index.CURSOR,))
            else:
                conn.execute("UPDATE rh_scan SET block = %s, range_blocks = %s, detail = %s WHERE name = %s",
                             (old["block"], old["range_blocks"], json.dumps(old["detail"]) if old["detail"] is not None else None, index.CURSOR))
