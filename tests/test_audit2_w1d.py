"""Regression tests for Audit 2 Wave 1 / Track 1D (stream relay & ingest feeds).

Covers:
- HIGH-09: Relay.trade_feed_up() post-outage reconnect grace (monotonic & wall-clock timestamps, PoC-11 flip)
- MED-06:  HeliusFeed.up() tracks last_amm_trade updated only when _deliver() advances wm
- MED-07:  Pools.resolve(None) never caches ('', ''), CreatePoolEvent overwrites ('', '') (PoC 4 flip)
- MED-12:  pumpstream.py offloads blocking DB/Parquet I/O off the asyncio event loop without racing Aggregator state
- LOW-02e: discovery.py runs rate-limited HTTP outside Postgres transactions while preserving refresh_stats(conn, client)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import socket
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import base58
import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import websockets

from fly_trader.ingest import discovery, helius_feed as hf, pumpstream
from fly_trader.train import mature
from tests.test_helius_feed import BUY, BUY_MINT, BUY_POOL, MIGRATION, MIG_PAYER, SELL, SELL_MINT, SELL_POOL, _logs, _note, _tx

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("stream_relay_relay_w1d", ROOT / "stream_relay" / "relay.py")
relay = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(relay)

WSOL = relay.WSOL


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _amm_trade(now_s: float, *, mint: str = BUY_MINT, price: float = 1.0, sig: str = "sig1", pool_id: str = BUY_POOL) -> dict:
    return {
        "action": "buy",
        "pool": "pump-amm",
        "mint": mint,
        "quoteMint": WSOL,
        "poolId": pool_id,
        "timestamp": now_s * 1000.0,
        "price": price,
        "quoteInPool": 80.0,
        "quoteAmount": 1.0,
        "txSigner": "Trader1111111111111111111111111111111111111",
        "signature": sig,
        "breakdown": [{"action": "buy", "trader": "Trader1", "quoteAmount": 1.0}],
    }


# ====================================================================
# 1. [HIGH-09] Relay.trade_feed_up() post-outage reconnect grace
# ====================================================================

def test_high09_relay_trade_feed_up_post_outage_monotonic_and_wall_clock(monkeypatch):
    """PoC-11 flip: after a >30s upstream outage, reconnecting resets _connected_at and MUST grant a fresh
    TRADE_STALE_S grace window even though last_trade_event_ts retains its pre-outage timestamp (both monotonic
    and wall-clock epoch timestamps)."""
    mono = [100.0]
    wall = [1_798_500_000.0]
    monkeypatch.setattr(relay.time, "monotonic", lambda: mono[0])
    monkeypatch.setattr(relay.time, "time", lambda: wall[0])

    r = relay.Relay(size=16)
    r.connected = True
    r._connected_at = 100.0

    # Receive a trade before the outage at t=110
    mono[0] = 110.0
    assert r.add(_amm_trade(wall[0], sig="pre_outage")) is True
    assert r.last_trade_event_ts == 110.0
    assert r.trade_feed_up() is True
    assert r.up() is True

    # Outage lasts 60s (> TRADE_STALE_S=30s)
    r.connected = False
    r._connected_at = 0.0
    mono[0] = 170.0
    wall[0] += 60.0

    # Reconnect at t=170: frame #1 is a non-trade keepalive/transfer at t=170.1
    r._connected_at = mono[0]
    r.connected = True
    mono[0] = 170.1
    assert r.add({"action": "ping"}) is False
    assert r.last_trade_event_ts == 110.0            # still pre-outage
    assert r.trade_feed_up() is True                 # must NOT spiral on frame #1
    assert r.up() is True

    # If the new connection stays silent on trades past TRADE_STALE_S, trade_feed_up turns False
    mono[0] = 170.0 + relay.TRADE_STALE_S + 0.5
    assert r.trade_feed_up() is False
    assert r.up() is False

    # A trade arriving on the new connection keeps trade_feed_up True even after _connected_at ages past TRADE_STALE_S
    mono[0] = 180.0
    r._connected_at = 170.0
    assert r.add(_amm_trade(wall[0], sig="post_outage")) is True
    assert r.last_trade_event_ts == 180.0
    mono[0] = 205.0                                  # _connected_at is 35s old, trade is 25s old
    assert r.trade_feed_up() is True
    mono[0] = 211.0                                  # both are >30s old
    assert r.trade_feed_up() is False

    # Wall-clock injected last_trade_event_ts (>= 1e9) alongside monotonic _connected_at
    r._connected_at = 210.0
    mono[0] = 211.0
    r.last_trade_event_ts = wall[0] - (relay.TRADE_STALE_S + 45.0)
    assert r.trade_feed_up() is True                 # fresh reconnect overrides stale wall-clock trade ts

    r._connected_at = 100.0                          # long-lived connection (111s old)
    r.last_trade_event_ts = wall[0] - 2.0            # fresh wall-clock trade ts
    assert r.trade_feed_up() is True

    r.last_trade_event_ts = wall[0] - (relay.TRADE_STALE_S + 5.0)
    assert r.trade_feed_up() is False                # both stale


def test_high09_relay_upstream_does_not_reconnect_spiral_after_outage(monkeypatch):
    """End-to-end PoC-11 flip: after an upstream disconnect longer than TRADE_STALE_S, receiving non-trade
    frames first on reconnect must NOT trigger a disconnect/reconnect death spiral."""
    up_port = _free_port()
    state = {"conns": 0, "conn2_completed": False}

    async def fake_upstream(ws):
        state["conns"] += 1
        now_s = time.time()
        if state["conns"] == 1:
            await ws.send(orjson.dumps(_amm_trade(now_s, sig="c1_trade")).decode())
            await ws.close()
        else:
            # First frames after reconnect are non-trade frames (would previously kill conn #2 on frame #1)
            for i in range(3):
                await ws.send(orjson.dumps({"action": "transfer", "timestamp": int(now_s * 1000), "transfers": []}).decode())
                await asyncio.sleep(0.03)
            await ws.send(orjson.dumps(_amm_trade(time.time(), sig="c2_trade")).decode())
            state["conn2_completed"] = True
            await ws.wait_closed()

    async def scenario():
        monkeypatch.setattr(relay, "UPSTREAM", f"ws://127.0.0.1:{up_port}")
        monkeypatch.setattr(relay, "ALLOW_PLAIN", True)
        # Outage sleep is backoff=1.0s > TRADE_STALE_S=0.35s, guaranteeing a >TRADE_STALE_S disconnect
        monkeypatch.setattr(relay, "TRADE_STALE_S", 0.35)
        r = relay.Relay(size=32)
        stop = asyncio.Event()
        async with websockets.serve(fake_upstream, "127.0.0.1", up_port):
            task = asyncio.create_task(r.upstream(stop))
            t0 = time.monotonic()
            while not (state["conn2_completed"] and r.stats["forwarded"] >= 2) and time.monotonic() - t0 < 6.0:
                await asyncio.sleep(0.02)
            # Let conn #2 sit briefly to verify it doesn't bounce
            await asyncio.sleep(0.1)
            stop.set()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        return r

    r = asyncio.run(scenario())
    assert state["conns"] == 2
    assert state["conn2_completed"] is True
    assert r.stats["reconnects"] == 1
    assert r.stats["forwarded"] == 2


# ====================================================================
# 2. [MED-06] HeliusFeed.up() tracks last_amm_trade on wm advance
# ====================================================================

class _FakeRpc:
    def __init__(self, accounts=None, txs=None):
        self.accounts = accounts or {}
        self.txs = txs or {}
        self.calls = []

    def call(self, method, params):
        self.calls.append((method, list(params[0])))
        return {"value": [self.accounts.get(k) for k in params[0]]}

    def batch(self, calls):
        return [self.txs.get(p[0]) for _, p in calls]


def test_med06_helius_up_false_on_error_logs_and_unresolved_pools(monkeypatch):
    mono = [100.0]
    monkeypatch.setattr(hf.time, "monotonic", lambda: mono[0])

    emitted = []
    rpc = _FakeRpc(accounts={})
    feed = hf.HeliusFeed(lambda evs, src: emitted.extend(evs), rpc=rpc)
    feed.connected[hf.AMM] = True

    # 1. Errored AMM logs bump last_amm telemetry, NEVER last_amm_trade -> up() stays False
    err_note = {
        "params": {
            "result": {
                "context": {"slot": 10},
                "value": {"signature": "errSig1", "err": {"InstructionError": [0, "Custom"]}, "logs": _logs(BUY)},
            }
        }
    }
    feed.on_logs(hf.AMM, err_note)
    assert feed.last_amm == 100.0
    assert feed.last_amm_trade == 0.0
    assert feed.wm == 0.0
    assert feed.up() is False

    # 2. Valid AMM buy log for an unresolved pool waits in queue -> last_amm_trade stays 0.0 -> up() stays False
    mono[0] = 101.0
    feed.on_logs(hf.AMM, _note("buyWait", _logs(BUY)))
    assert feed.last_amm == 101.0
    assert feed.last_amm_trade == 0.0
    assert len(feed.waiting) == 1
    assert feed.up() is False

    # 3. Once the pool resolves and _deliver() emits and advances wm, last_amm_trade updates -> up() becomes True
    data = bytearray(300)
    data[43:75] = base58.b58decode(BUY_MINT)
    data[75:107] = base58.b58decode(WSOL)
    rpc.accounts[BUY_POOL] = {"owner": hf.AMM, "data": [base64.b64encode(bytes(data)).decode(), "base64"]}
    mono[0] = 102.0
    asyncio.run(feed._resolve_round())
    assert feed.wm > 0.0
    assert feed.last_amm_trade == 102.0
    assert feed.up() is True
    assert len(emitted) == 1

    # 4. Subsequent errored logs past STALE_S keep last_amm fresh, but up() MUST go False because last_amm_trade is stale
    mono[0] = 102.0 + hf.STALE_S + 0.5
    feed.on_logs(hf.AMM, err_note)
    assert feed.last_amm == mono[0]
    assert feed.last_amm_trade == 102.0
    assert feed.up() is False
    st = feed.status()
    assert st["up"] is False and st["amm_trade_age_s"] >= hf.STALE_S

    # 5. Replaying an older trade (ts <= wm) or a non-trade CreatePoolEvent does NOT advance wm or last_amm_trade
    feed.pools.map[SELL_POOL] = (SELL_MINT, WSOL)
    # BUY and SELL fixtures are from the same slot/second; check whether SELL advances or not, and test explicit older ts
    old_wm = feed.wm
    feed.wm = old_wm + 100.0
    feed.on_logs(hf.AMM, _note("staleSell", _logs(SELL)))
    assert feed.wm == old_wm + 100.0
    assert feed.last_amm_trade == 102.0
    assert feed.up() is False


# ====================================================================
# 3. [MED-07] Pools.resolve(None) & CreatePoolEvent conflict fix
# ====================================================================

def _make_create_pool_event(pool_b58: str, base_b58: str, quote_b58: str, ts: int = 1_798_500_000) -> tuple[str, bytes]:
    cp = bytearray(200)
    cp[0:8] = ts.to_bytes(8, "little")
    cp[10:42] = b"\x05" * 32
    cp[42:74] = base58.b58decode(base_b58)
    cp[74:106] = base58.b58decode(quote_b58)
    cp[132:140] = (50 * 10**9).to_bytes(8, "little")
    cp[165:197] = base58.b58decode(pool_b58)
    return ("CreatePoolEvent", bytes(cp))


def test_med07_resolve_none_does_not_poison_pool_map_and_create_pool_overwrites_empty(monkeypatch):
    """PoC 4 flip: getMultipleAccounts returning None must NOT cache ('', '') in Pools.map; and CreatePoolEvent
    must overwrite any cached ('', '') sentinel while still rejecting real conflicts."""
    mono = [50.0]
    monkeypatch.setattr(hf.time, "monotonic", lambda: mono[0])

    # 1. Missing account (acc is None) is NOT cached in Pools.map
    rpc = _FakeRpc(accounts={BUY_POOL: None, "NonAmmPool111111111111111111111111111111111": {"owner": "11111111111111111111111111111111", "data": ["", "base64"]}})
    pools = hf.Pools()
    resolved = pools.resolve(rpc, [BUY_POOL, "NonAmmPool111111111111111111111111111111111"])
    assert resolved == 1
    assert BUY_POOL not in pools.map
    assert pools.map["NonAmmPool111111111111111111111111111111111"] == ("", "")

    # 2. A real CreatePoolEvent overwrites a cached ('', '') entry cleanly
    pools.map[BUY_POOL] = ("", "")
    cp_ev = _make_create_pool_event(BUY_POOL, BUY_MINT, WSOL)
    out, unknown = hf.build("sigCP1", 100, [cp_ev], pools.map)
    assert not unknown and len(out) == 1
    assert pools.map[BUY_POOL] == (BUY_MINT, WSOL)

    # 3. A conflicting CreatePoolEvent with a DIFFERENT real pair is STILL ignored
    cp_conflict = _make_create_pool_event(BUY_POOL, SELL_MINT, WSOL)
    hf.build("sigCP2", 101, [cp_conflict], pools.map)
    assert pools.map[BUY_POOL] == (BUY_MINT, WSOL)

    # 4. End-to-end HeliusFeed: trade arrives before RPC indexes pool -> resolve returns None -> CreatePoolEvent resolves it -> trade emits
    emitted = []
    feed = hf.HeliusFeed(lambda evs, src: emitted.extend(evs), rpc=_FakeRpc(accounts={BUY_POOL: None}))
    feed.on_logs(hf.AMM, _note("sigEarlyBuy", _logs(BUY)))
    assert len(feed.waiting) == 1
    asyncio.run(feed._resolve_round())
    assert BUY_POOL not in feed.pools.map
    assert len(feed.waiting) == 1 and not emitted

    # Migration/CreatePoolEvent arrives and populates the pool map
    out_cp, _ = hf.build("sigMigPool", 102, [cp_ev], feed.pools.map)
    assert feed.pools.map[BUY_POOL] == (BUY_MINT, WSOL)
    asyncio.run(feed._resolve_round())
    assert not feed.waiting and not feed.pending
    assert len(emitted) == 1 and emitted[0]["mint"] == BUY_MINT

    # 5. Non-AMM pool mapped to ('', '') drops trades without advancing wm or last_amm_trade
    non_amm_out, non_amm_unk = hf.build("sigNonAmm", 103, hf.log_events(_logs(SELL)), {SELL_POOL: ("", "")})
    assert non_amm_out == [] and non_amm_unk == set()

    # 6. Dropped-fork pool that keeps returning None expires cleanly after BACKFILL_GIVE_UP_S
    feed2 = hf.HeliusFeed(lambda evs, src: None, rpc=_FakeRpc(accounts={BUY_POOL: None}))
    feed2.on_logs(hf.AMM, _note("sigForkDrop", _logs(BUY)))
    assert len(feed2.waiting) == 1 and sum(feed2.pending.values()) == 1
    mono[0] += hf.BACKFILL_GIVE_UP_S + 1.0
    asyncio.run(feed2._resolve_round())
    assert not feed2.waiting and not feed2.pending
    assert feed2.stats["resolve_lost"] == 1


# ====================================================================
# 4. [MED-12] pumpstream.py offloads blocking DB/Parquet I/O
# ====================================================================

def test_med12_pumpstream_offloads_db_and_parquet_io_off_event_loop(tmp_path, monkeypatch):
    """Verify load_skill, _load_insiders, _load_blocked, _graduation/write_creates, and flush run
    their blocking Parquet/DB work in worker threads without stalling the asyncio event loop."""
    monkeypatch.setattr(mature, "SKILL_DIR", tmp_path / "skill")
    (tmp_path / "skill").mkdir()
    day_ts = datetime(2026, 9, 25, 12, tzinfo=timezone.utc).timestamp()
    pq.write_table(
        pa.table({"wallet": ["W1", "W2"], "bucket": pa.array([9, 3], pa.int8())}),
        tmp_path / "skill" / "2026-09-25.parquet",
    )

    recorded_threads: dict[str, int] = {}
    call_order: list[str] = []
    real_read_table = pq.read_table

    def slow_read_table(path, *a, **kw):
        recorded_threads["skill"] = threading.get_ident()
        time.sleep(0.05)
        return real_read_table(path, *a, **kw)

    monkeypatch.setattr(pumpstream.pq, "read_table", slow_read_table)

    class _FakeCursor:
        def executemany(self, sql, params):
            tid = threading.get_ident()
            if "INSERT INTO pump_events" in sql:
                recorded_threads["creates"] = tid
                call_order.append("creates")
            elif "INSERT INTO pump_minutes" in sql:
                recorded_threads["flush"] = tid
                call_order.append("flush")
            elif "INSERT INTO pump_pools" in sql:
                recorded_threads["pools"] = tid
            elif "INSERT INTO token_insiders" in sql:
                recorded_threads["grad_insiders"] = tid
            time.sleep(0.04)

    class _FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def fetchall(self):
            return self._rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

        def execute(self, sql, params=None):
            tid = threading.get_ident()
            if "FROM token_insiders" in sql:
                recorded_threads["insiders"] = tid
                time.sleep(0.04)
                return _FakeResult([{"mint": "M1pump", "wallet": "Ins1"}])
            if "INSERT INTO corpus_meta" in sql:
                recorded_threads["graduation"] = tid
                call_order.append("graduation")
                time.sleep(0.04)
            if "INSERT INTO ui_settings" in sql:
                recorded_threads["status"] = tid
            return _FakeResult([])

    @contextmanager
    def fake_tx():
        yield _FakeConn()

    monkeypatch.setattr(pumpstream, "transaction", fake_tx)
    monkeypatch.setattr(pumpstream, "blocked_pool_ids", lambda conn: (recorded_threads.setdefault("blocked", threading.get_ident()), {"BP1"})[1])
    monkeypatch.setattr(pumpstream, "pumpfun_graduates", lambda conn: {"Grad1"})
    monkeypatch.setattr(pumpstream, "creator_history", lambda *a, **k: {
        "prior_launches": 0, "prior_grads": 0, "prior_known": 0, "prior_rug_share": None, "prior_moon_share": None,
    })
    monkeypatch.setattr(pumpstream.crash_exit.WATCH, "observe", lambda *a, **k: None)

    async def scenario():
        loop_tid = threading.get_ident()
        ticks = 0
        stop_ticks = asyncio.Event()

        async def ticker():
            nonlocal ticks
            while not stop_ticks.is_set():
                ticks += 1
                await asyncio.sleep(0.01)

        tick_task = asyncio.create_task(ticker())
        agg = pumpstream.Aggregator()
        now_s = time.time()
        m = (int(now_s) // 60 - 2) * 60

        # Seed a trade and create + curve + migrate inside the running asyncio event loop
        agg.ingest(_amm_trade(m + 5, mint="M1pump", sig="tr1"))
        agg.ingest({
            "action": "create", "pool": "pump", "mint": "GradMintpump", "timestamp": (m + 10) * 1000,
            "block": 100, "txSigner": "Creator1", "supply": 1e9, "initialBuy": 1e6, "quoteAmount": 0.5, "signature": "sigCreate1",
        })
        agg.ingest({
            "action": "buy", "pool": "pump", "mint": "GradMintpump", "timestamp": (m + 11) * 1000,
            "block": 100, "txSigner": "Bundler1", "tokenAmount": 2e6,
        })

        # ingest(migrate) must return immediately without blocking the loop and immediately populate curve insiders
        t_mig0 = time.monotonic()
        agg.ingest({
            "action": "migrate", "pool": "pump-amm", "mint": "GradMintpump", "timestamp": (m + 20) * 1000,
            "block": 120, "poolId": "PGrad", "txSigner": "Creator1", "quoteInPool": 70.0, "signature": "sigMig1",
        })
        mig_ingest_elapsed = time.monotonic() - t_mig0
        assert "GradMintpump" in agg.insiders and "Bundler1" in agg.insiders["GradMintpump"]

        # Run all async offloaded loaders & writers concurrently while the event-loop ticker keeps advancing
        await asyncio.gather(
            pumpstream._load_skill_async(agg, day_ts),
            pumpstream._load_insiders_async(agg),
            pumpstream._load_blocked_async(agg),
            agg.flush_async(m + 60),
            agg.drain_graduations(),
            pumpstream._status_async(agg, {"connected": True}),
        )
        stop_ticks.set()
        await tick_task
        return loop_tid, ticks, mig_ingest_elapsed, agg

    loop_tid, ticks, mig_ingest_elapsed, agg = asyncio.run(scenario())

    # Event loop stayed responsive while worker threads slept 40-50ms each
    assert mig_ingest_elapsed < 0.03
    assert ticks >= 4
    # Every blocking DB / Parquet call executed on a non-event-loop thread
    for key in ("skill", "insiders", "blocked", "creates", "graduation", "flush", "status"):
        assert key in recorded_threads, f"missing {key}"
        assert recorded_threads[key] != loop_tid, f"{key} ran on the asyncio event loop thread!"
    # Creates committed BEFORE graduation ran creator_history/upsert
    assert call_order.index("creates") < call_order.index("graduation")
    assert agg.skill == {"W1": 9, "W2": 3}
    assert agg.insiders["M1pump"] == frozenset({"Ins1"})
    assert "BP1" in agg.blocked and "Grad1" in agg.grads
    assert agg.stats["flushed_rows"] == 1 and not agg.minutes


def test_med12_flush_async_keeps_minutes_on_db_failure_and_serializes(monkeypatch):
    """If DB flush fails in worker thread, rows stay in memory; concurrent flush_async calls serialize cleanly."""
    fail = {"on": True}
    flushes = []

    def fake_persist(rows):
        flushes.append(len(rows))
        time.sleep(0.03)
        if fail["on"]:
            raise RuntimeError("transient db error")

    monkeypatch.setattr(pumpstream, "_persist_minutes", fake_persist)
    monkeypatch.setattr(pumpstream.crash_exit.WATCH, "observe", lambda *a, **k: None)

    agg = pumpstream.Aggregator()
    m = (int(time.time()) // 60 - 2) * 60
    agg.ingest(_amm_trade(m + 5, mint="M2pump", sig="f1"))

    async def scenario():
        with pytest.raises(RuntimeError, match="transient db error"):
            await agg.flush_async(m + 60)
        assert m in agg.minutes and agg.flushed_through is None

        fail["on"] = False
        r1, r2 = await asyncio.gather(agg.flush_async(m + 60), agg.flush_async(m + 60))
        return r1, r2

    r1, r2 = asyncio.run(scenario())
    assert sorted([r1, r2]) == [0, 1]                # second serialized caller sees minute already committed
    assert not agg.minutes and agg.stats["flushed_rows"] == 1


# ====================================================================
# 5. [LOW-02e] discovery.py runs HTTP outside Postgres transactions
# ====================================================================

def test_low02e_discovery_runs_http_outside_postgres_transactions(monkeypatch):
    """refresh_stats(None, client) and run_forever() must close the read transaction BEFORE calling
    client.search_many(mints), execute HTTP with zero active DB transactions, and open a separate short
    write transaction afterward."""
    events: list[str] = []
    active_tx = {"depth": 0}
    inserted: list[str] = []

    class _FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def fetchall(self):
            return self._rows

    class _FakeConn:
        def execute(self, sql, params=None):
            if "SELECT DISTINCT mint FROM pump_minutes" in sql:
                events.append("db_read")
                return _FakeResult([{"mint": "MintA"}, {"mint": "MintB"}])
            if "INSERT INTO token_stats" in sql:
                events.append("db_write")
                inserted.append(params[0])
                return _FakeResult([])
            raise AssertionError(f"unexpected sql: {sql}")

    @contextmanager
    def fake_tx():
        active_tx["depth"] += 1
        events.append("tx_enter")
        try:
            yield _FakeConn()
        finally:
            events.append("tx_exit")
            active_tx["depth"] -= 1

    monkeypatch.setattr(discovery, "transaction", fake_tx)

    class _Client:
        def search_many(self, mints):
            assert active_tx["depth"] == 0, "HTTP search_many called while Postgres transaction is open!"
            events.append(f"http:{','.join(mints)}")
            return [{"id": "MintA", "organicScore": 55.0}, {"id": "MintB", "organicScore": 77.0}]

    res = discovery.refresh_stats(None, _Client())
    assert res == {"universe": 2, "refreshed": 2}
    assert inserted == ["MintA", "MintB"]
    assert events == [
        "tx_enter", "db_read", "tx_exit",
        "http:MintA,MintB",
        "tx_enter", "db_write", "db_write", "tx_exit",
    ]

    # When HTTP returns no tokens, no write transaction is opened
    events.clear()

    class _EmptyClient:
        def search_many(self, mints):
            assert active_tx["depth"] == 0
            events.append("http_empty")
            return []

    res2 = discovery.refresh_stats(None, _EmptyClient())
    assert res2 == {"universe": 2, "refreshed": 0}
    assert events == ["tx_enter", "db_read", "tx_exit", "http_empty"]

    # run_forever executes one split-tx refresh cleanly without wrapping refresh_stats in an outer transaction
    events.clear()
    inserted.clear()
    stop_ev = threading.Event()

    class _OnceClient:
        def search_many(self, mints):
            assert active_tx["depth"] == 0, "run_forever held a Postgres transaction open across HTTP!"
            events.append("http_forever")
            stop_ev.set()
            return [{"id": "MintA", "organicScore": 91.0}]

    monkeypatch.setattr(discovery, "setup", lambda *a, **k: None)
    monkeypatch.setattr(discovery, "record_event", lambda *a, **k: None)
    monkeypatch.setattr(discovery, "JupiterTokens", lambda: _OnceClient())
    discovery.run_forever(stop_event=stop_ev)
    assert events == ["tx_enter", "db_read", "tx_exit", "http_forever", "tx_enter", "db_write", "tx_exit"]
    assert inserted == ["MintA"]
