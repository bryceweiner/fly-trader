"""Regression tests for Audit P2 (feeds, stream relay, corpus/replay paths, crash exit).

Closes CONS-07, CONS-08, CRYPTO-06, STRUCT-12 on the public distribution track.
Synthetic test fixtures only; zero live RPC calls or real secrets.
"""
from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import importlib.util
import json
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import base58
import httpx
import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fly_trader import config
from fly_trader.agent import crash_exit, live_first
from fly_trader.db.connection import transaction
from fly_trader.ingest import corpus_pull, helius_feed as hf, pumpstream, relay_feed
from fly_trader.train import replay_assemble

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("stream_relay_relay_p2", ROOT / "stream_relay" / "relay.py")
relay = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(relay)

WSOL = relay.WSOL
VALID_MINT_A = "pHW26J5oCRgr591wU5BbydvbF4p3zm64QEGDx6spump"
VALID_MINT_B = "wtfdg6xwKYfEnoa16JArycTZ612gzgMGshbBqnwpump"
POOL_MAIN = "AHeZiehLfP7cX8qYNoT1SM45CMdN3XGzMH2vfUq738gG"
POOL_OTHER = "Cw8936xr1GHo16nuqi5yVjEbdTCC4ioCSB86bbPePZjs"


def _amm_trade(now_s: float, *, mint: str = VALID_MINT_A, price: float = 1.0, sig: str = "sig1",
               pool_id: str = POOL_MAIN, legs: list[dict] | None = None, quote_sol: float = 1.0,
               commitment: str | None = None) -> dict:
    ev = {
        "action": "buy",
        "pool": "pump-amm",
        "mint": mint,
        "quoteMint": WSOL,
        "poolId": pool_id,
        "timestamp": now_s * 1000.0,
        "price": price,
        "quoteInPool": 80.0,
        "quoteAmount": quote_sol,
        "txSigner": "Trader1111111111111111111111111111111111111",
        "signature": sig,
        "breakdown": legs if legs is not None else [{"action": "buy", "trader": "Trader1", "quoteAmount": quote_sol}],
    }
    if commitment is not None:
        ev["commitment"] = commitment
    return ev


# ====================================================================
# 1. [CONS-07] & [STRUCT-12] Stream Relay & RelayFeed
# ====================================================================

def test_relay_rejects_year_2099_and_past_skew_and_preserves_archives(tmp_path):
    """Inverted Suite 1 test 8: forged year-2099 events cannot latch Relay.wm or wipe TransferTap archives."""
    now_s = time.time()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    yesterday_str = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    ancient_str = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")

    # Pre-seed legitimate recent archives and one genuinely expired archive
    recent_file = tmp_path / f"transfers-{yesterday_str}.jsonl.gz"
    old_file = tmp_path / f"transfers-{ancient_str}.jsonl.gz"
    recent_file.write_bytes(b"legit-recent")
    old_file.write_bytes(b"genuinely-old")

    tap = relay.TransferTap(str(tmp_path), start=False, keep_days=14)
    r = relay.Relay(size=32, tap=tap)

    # 1. Legitimate current trade latches wm and notes graduated mint
    assert r.push(_amm_trade(now_s - 2.0, sig="legit1")) is True
    wm_after_legit = r.wm
    assert wm_after_legit == pytest.approx(now_s - 2.0, abs=1e-3)
    assert r.next_seq == 2

    # 2. Forged year-2099 trade (4_070_908_800s = 2099-01-01) is rejected; wm & next_seq unchanged
    ts_2099_s = datetime(2099, 1, 1, tzinfo=timezone.utc).timestamp()
    assert r.push(_amm_trade(ts_2099_s, sig="forged2099")) is False
    assert r.wm == wm_after_legit
    assert r.next_seq == 2
    assert r.stats["rejected_skew"] == 1

    # 3. Mild future skew (> +30s) and stale past skew (< -3600s) are rejected
    assert r.push(_amm_trade(now_s + relay.MAX_FUTURE_SKEW_S + 5.0, sig="fut35")) is False
    assert r.push(_amm_trade(now_s - relay.MAX_PAST_SKEW_S - 60.0, sig="past3660")) is False
    assert r.wm == wm_after_legit
    assert r.next_seq == 2
    assert r.stats["rejected_skew"] == 3

    # 4. Legitimate transfer writes today's archive; forged year-2099 transfer is rejected and preserves archives
    legit_xfer = {
        "action": "transfer",
        "signature": "x1",
        "timestamp": (now_s - 1.0) * 1000.0,
        "transfers": [{"mint": VALID_MINT_A, "amount": 10}],
    }
    forged_xfer = {
        "action": "transfer",
        "signature": "x2099",
        "timestamp": ts_2099_s * 1000.0,
        "transfers": [{"mint": VALID_MINT_A, "amount": 10}],
    }
    r.push(legit_xfer)
    r.push(forged_xfer)
    assert r.stats["rejected_skew"] == 4
    while not tap.q.empty():
        tap.write(tap.q.get_nowait())
    # Also call tap.write directly with forged year-2099 transfer
    tap.write(forged_xfer)
    assert tap.stats["rejected_skew"] == 1
    assert tap.stats["tap_dropped"] == 1
    assert tap.stats["tap_written"] == 1

    # 5. Calling tap.prune("2099-01-01") must drive cutoff strictly from UTC wall clock, never from input arg
    tap.prune("2099-01-01")
    tap.close()

    assert (tmp_path / f"transfers-{today_str}.jsonl.gz").exists()
    assert recent_file.exists()
    assert not old_file.exists()
    assert not (tmp_path / "transfers-2099-01-01.jsonl.gz").exists()
    with gzip.open(tmp_path / f"transfers-{today_str}.jsonl.gz") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 1 and rows[0]["signature"] == "x1"


def test_relay_trim_enforces_string_and_breakdown_caps():
    huge_str = "X" * 5000
    huge_legs = [{"action": "buy", "trader": "T" * 1000, "quoteAmount": 0.1, "tokenAmount": 1.0, "extra": "drop"} for _ in range(200)]
    huge_legs.append("not-a-dict")
    raw = {
        "action": "buy",
        "pool": "pump-amm",
        "mint": VALID_MINT_A,
        "name": huge_str,
        "symbol": huge_str,
        "uri": huge_str,
        "signature": huge_str,
        "breakdown": huge_legs,
        "price": 1.0,
        "quoteInPool": 50.0,
        "poolCreatedBy": ["not", "a", "scalar"],
        "unknown_huge": "Y" * 10000,
    }
    trimmed = relay.trim(raw)
    assert len(trimmed["name"]) == relay.MAX_STR_LEN == 256
    assert len(trimmed["symbol"]) == 256
    assert len(trimmed["uri"]) == 256
    assert len(trimmed["signature"]) == 256
    assert "poolCreatedBy" not in trimmed
    assert "unknown_huge" not in trimmed
    assert len(trimmed["breakdown"]) == relay.MAX_BREAKDOWN_LEN == 32
    assert all(len(leg["trader"]) == 256 and set(leg) <= relay.LEG_FIELDS for leg in trimmed["breakdown"])


def test_relay_batch_caps_serialized_bytes_and_reports_lapped_gap():
    now_s = time.time()
    r = relay.Relay(size=512)
    r.connected = True
    # Fill 300 trimmed events with max-size strings + 32-leg breakdowns (~10 KB each => ~3 MiB total > 2 MiB)
    big_legs = [{"action": "buy", "trader": "T" * 256, "quoteAmount": 0.1, "tokenAmount": 1.0} for _ in range(32)]
    n_events = 300
    for i in range(n_events):
        ev = _amm_trade(now_s - 10.0 + i * 0.01, sig=f"s{i}_" + "a" * 250, legs=big_legs)
        ev["name"] = "N" * 256
        ev["uri"] = "U" * 256
        assert r.push(ev) is True

    nxt = 1
    batches = 0
    seen_sigs = []
    while nxt < r.next_seq:
        msg, nxt = r.batch(nxt)
        assert len(msg) <= relay.MAX_BATCH_BYTES
        parsed = orjson.loads(msg)
        seen_sigs.extend(e["signature"] for e in parsed["events"])
        batches += 1
    assert batches >= 2
    assert len(seen_sigs) == n_events

    # Lapped consumer gets explicit gap frame from batch() under the ring lock
    small = relay.Relay(size=4)
    for i in range(10):
        small.push(_amm_trade(now_s - 5.0 + i * 0.1, sig=f"lap{i}"))
    assert small.oldest() == 7
    gap_msg, new_nxt = small.batch(2)
    assert orjson.loads(gap_msg) == {"gap": [2, 7]}
    assert new_nxt == 7

    # Single oversized entry already in ring emits explicit gap instead of PayloadTooBig DoS
    small.ring[7 % small.size] = b'{"x":"' + b"A" * (relay.MAX_BATCH_BYTES + 100) + b'"}'
    skip_msg, skip_nxt = small.batch(7)
    assert orjson.loads(skip_msg) == {"gap": [7, 8]}
    assert skip_nxt == 8
    assert small.stats["dropped_oversized"] == 1


def test_relay_tracks_last_trade_event_ts_separately_from_keepalive(monkeypatch):
    mono = [1000.0]
    monkeypatch.setattr(relay.time, "monotonic", lambda: mono[0])
    now_s = time.time()

    r = relay.Relay(size=16)
    r.connected = True
    r._connected_at = mono[0]
    assert r.push(_amm_trade(now_s, sig="t1")) is True
    assert r.last_upstream == 1000.0
    assert r.last_trade_event_ts == 1000.0
    assert r.up() is True and r.trade_feed_up() is True

    # Advance monotonic clock past TRADE_STALE_S while keepalive/non-trade messages keep arriving
    mono[0] += relay.TRADE_STALE_S + 5.0
    r.push({"action": "ping"})
    assert r.last_upstream == mono[0]
    assert r.last_trade_event_ts == 1000.0
    assert r.trade_feed_up() is False
    assert r.up() is False
    h = r.health()
    assert h["ok"] is False and h["trade_feed_up"] is False and h["trade_lag_s"] >= relay.TRADE_STALE_S


def test_relay_feed_uses_monotonic_clock_for_staleness(monkeypatch):
    mono = [500.0]
    wall = [1_798_500_000.0]
    monkeypatch.setattr(relay_feed.time, "monotonic", lambda: mono[0])
    monkeypatch.setattr(relay_feed.time, "time", lambda: wall[0])

    rf = relay_feed.RelayFeed(lambda evs, src: None)
    rf.connected = True
    rf.on_message({"from": 1, "events": [], "wm": wall[0] - 1.0, "up": True})
    assert rf.up() is True

    # Huge backward wall-clock NTP step does NOT confuse monotonic staleness
    wall[0] -= 7200.0
    assert rf.up() is True
    # Even if a legacy caller passes wall-clock now, monotonic clock governs staleness
    assert rf.up(now=wall[0]) is True

    # Advancing monotonic clock past STALE_S marks relay down
    mono[0] += relay_feed.STALE_S + 1.0
    assert rf.up() is False


# ====================================================================
# 2. [CONS-07] & [CONS-08] & [CRYPTO-06] Pumpstream, Helius, Corpus, Replay
# ====================================================================

def test_pumpstream_clock_skew_ref_day_rollover_and_leg_cap(monkeypatch):
    # Start 10 s before UTC midnight on a synthetic day
    midnight = 20_834 * 86400
    wall = [float(midnight - 10)]
    monkeypatch.setattr(pumpstream.time, "time", lambda: wall[0])
    # Suppress live crash_exit side effects during aggregator unit test
    monkeypatch.setattr(pumpstream.crash_exit.WATCH, "observe", lambda *a, **k: None)

    agg = pumpstream.Aggregator()

    # 1. Clock-skew rejection: > +30s future (including year 2099) and < -3600s past
    agg.ingest(_amm_trade(wall[0] + 35.0, sig="fut35"))
    agg.ingest(_amm_trade(datetime(2099, 1, 1, tzinfo=timezone.utc).timestamp(), sig="y2099"))
    agg.ingest(_amm_trade(wall[0] - 3700.0, sig="past3700"))
    assert agg.stats["dropped_skew"] == 3
    assert agg.stats["trades"] == 0 and agg.max_event_s == 0.0 and not agg.ref

    # 2. Per-tx leg cap prevents 200-leg tx from evicting legitimate median history
    for i in range(5):
        agg.ingest(_amm_trade(wall[0] + i * 0.5, mint=VALID_MINT_A, price=1.0, sig=f"ok{i}"))
    assert agg.ref_day == int((midnight - 10) // 86400)
    assert len(agg.ref[VALID_MINT_A]) == 5

    # One malicious 200-leg tx at 40x (just inside 50x band)
    legs_200 = [{"action": "buy", "trader": f"bot{i}", "quoteAmount": 0.01} for i in range(200)]
    agg.ingest(_amm_trade(wall[0] + 3.0, mint=VALID_MINT_A, price=40.0, sig="spam200", legs=legs_200))
    assert len(agg.ref[VALID_MINT_A]) <= 5 + 8
    assert len(agg.ref[VALID_MINT_A]) == 6  # aggregated per-tx (1 entry)

    # Next attack tx at 100x must STILL be rejected because median stayed 1.0 (not shifted to 40.0)
    agg.ingest(_amm_trade(wall[0] + 4.0, mint=VALID_MINT_A, price=100.0, sig="escape100"))
    assert agg.stats["dropped_band"] == 1

    # 3. UTC midnight rollover cleanly resets agg.ref and advances agg.ref_day
    wall[0] = float(midnight + 5)
    agg.ingest(_amm_trade(float(midnight + 2), mint=VALID_MINT_B, price=2.0, sig="day2_1"))
    assert agg.ref_day == int(midnight // 86400)
    assert VALID_MINT_A not in agg.ref
    assert list(agg.ref[VALID_MINT_B]) == [2.0]

    # 4. Late straggler from previous UTC day does NOT clear new day's ref_day or ref
    agg.ingest(_amm_trade(float(midnight - 1), mint=VALID_MINT_B, price=2.0, sig="late_day1"))
    assert agg.ref_day == int(midnight // 86400)
    agg.ingest(_amm_trade(float(midnight + 4), mint=VALID_MINT_B, price=200.0, sig="day2_outlier"))
    assert agg.stats["dropped_band"] == 2


def test_helius_backfill_skips_meta_err_populates_migrate_quote_mint_and_uses_monotonic(monkeypatch):
    # 1. Backfill rejects tx with meta.err != None (both cpi_events and _fetch_round)
    disc_cp = hashlib.sha256(b"event:CreatePoolEvent").digest()[:8]
    disc_mig = hashlib.sha256(b"event:CompletePumpAmmMigrationEvent").digest()[:8]

    pool_pk = base58.b58decode(POOL_MAIN)
    mint_pk = base58.b58decode(VALID_MINT_A)
    quote_pk = base58.b58decode(WSOL)
    user_pk = b"\x07" * 32

    cp = bytearray(200)
    cp[0:8] = (1_798_500_000).to_bytes(8, "little")
    cp[10:42] = user_pk
    cp[42:74] = mint_pk
    cp[74:106] = quote_pk
    cp[132:140] = (50 * 10**9).to_bytes(8, "little")
    cp[165:197] = pool_pk

    mig = bytearray(160)
    mig[0:32] = user_pk
    mig[32:64] = mint_pk
    mig[72:80] = (50 * 10**9).to_bytes(8, "little")
    mig[120:128] = (1_798_500_000).to_bytes(8, "little")
    mig[128:160] = pool_pk

    cpi_cp = base58.b58encode(hf.EVENT_IX_TAG + disc_cp + bytes(cp)).decode()
    cpi_mig = base58.b58encode(hf.EVENT_IX_TAG + disc_mig + bytes(mig)).decode()

    def _mk_tx(err):
        return {
            "slot": 123,
            "transaction": {"message": {"accountKeys": ["PAYER1", hf.AMM, hf.PUMP]}},
            "meta": {
                "err": err,
                "loadedAddresses": {},
                "innerInstructions": [
                    {
                        "index": 0,
                        "instructions": [
                            {"programIdIndex": 1, "data": cpi_cp},
                            {"programIdIndex": 2, "data": cpi_mig},
                        ],
                    }
                ],
            },
        }

    # Failed tx must yield zero CPI events
    failed_tx = _mk_tx({"InstructionError": [0, {"Custom": 6001}]})
    assert hf.cpi_events(failed_tx) == []

    # Succeeded tx decodes migrate event WITH quoteMint populated
    ok_tx = _mk_tx(None)
    evs_ok = hf.cpi_events(ok_tx)
    out, unknown = hf.build("sigMig", 123, evs_ok, {}, payer="PAYER1")
    assert not unknown and len(out) == 1
    assert out[0]["action"] == "migrate"
    assert out[0]["mint"] == VALID_MINT_A
    assert out[0]["quoteMint"] == WSOL

    # _fetch_round skips meta.err != None, clears pending, increments backfill_failed_tx, emits nothing
    emitted = []

    class _FakeRpc:
        def __init__(self, txs):
            self.txs = txs

        def batch(self, calls):
            return [self.txs.get(p[0]) for _, p in calls]

    mono = [100.0]
    wall = [1_798_500_000.0]
    monkeypatch.setattr(hf.time, "monotonic", lambda: mono[0])
    monkeypatch.setattr(hf.time, "time", lambda: wall[0])

    feed = hf.HeliusFeed(lambda evs, src: emitted.extend(evs), rpc=_FakeRpc({"sigFail": failed_tx, "sigOk": ok_tx}))
    m_bucket = 1_798_500_000 // 60 * 60
    feed.fetching["sigFail"] = {"slot": 123, "minute": m_bucket, "first": mono[0], "n": 0}
    feed.fetching["sigOk"] = {"slot": 123, "minute": m_bucket, "first": mono[0], "n": 0}
    feed.pending[m_bucket] = 2

    asyncio.run(feed._fetch_round())
    assert feed.stats["backfill_failed_tx"] == 1
    assert feed.stats["backfilled"] == 1
    assert not feed.fetching and not feed.pending
    assert len(emitted) == 1 and emitted[0]["signature"] == "sigOk" and emitted[0]["quoteMint"] == WSOL
    assert emitted[0]["commitment"] == "confirmed"

    # Monotonic staleness & give-up timers immune to wall-clock jump (MED-06: requires valid AMM trade)
    feed.connected[hf.AMM] = True
    feed.last_amm = mono[0]
    assert feed.up() is False
    feed.last_amm_trade = mono[0]
    assert feed.up() is True
    wall[0] -= 3600.0
    assert feed.up() is True
    assert feed.up(now=wall[0]) is True
    mono[0] += hf.STALE_S + 1.0
    assert feed.up() is False


def test_corpus_pull_rejects_path_traversal_and_scrubs_helius_api_key(tmp_path, monkeypatch, caplog):
    # 1. Strict Base58 validation + path containment
    for bad in ("../../evil", "../etc/passwd", "foo/bar", "bad..mint", "0" * 44, "O" * 44, "I" * 44, "l" * 44, "short", "A" * 50, "", None):
        with pytest.raises(ValueError):
            corpus_pull.validate_mint(bad)
        with pytest.raises(ValueError):
            corpus_pull.safe_mint_path(tmp_path, bad)

    ok_path = corpus_pull.safe_mint_path(tmp_path, VALID_MINT_A)
    assert ok_path == (tmp_path / f"{VALID_MINT_A}.parquet").resolve()

    # pull_token rejects mint='../../evil' before making any HTTP request or writing any file
    monkeypatch.setattr(config, "CORPUS_DIR", tmp_path)
    (tmp_path / "candles").mkdir()
    (tmp_path / "trades").mkdir()
    http_called = []

    class _NoHttp:
        def candles(self, *a, **k):
            http_called.append("candles")
            return []

    with pytest.raises(ValueError, match="invalid Solana mint"):
        corpus_pull.pull_token(_NoHttp(), {"mint": "../../evil", "graduated_at": datetime.now(timezone.utc), "grad_slot": 1}, corpus_pull.Status())
    assert http_called == []
    assert not (tmp_path.parent / "evil.parquet").exists()

    # _graduations_from_page filters out non-Base58/traversal mints from external RPC pages
    bad_page = [{
        "blockTime": 1_798_500_000,
        "slot": 100,
        "transaction": {"signatures": ["s1"], "message": {"accountKeys": [], "instructions": [{"programId": corpus_pull.PUMP_PROGRAM}]}},
        "meta": {"postTokenBalances": [{"mint": "../../evil"}]},
    }]
    assert corpus_pull._graduations_from_page(bad_page) == []

    # 2. CRYPTO-06: Helius HTTPError message with ?api-key=... is scrubbed before logging
    secret_key = "helius_super_secret_audit_key_987654321"
    monkeypatch.setattr(config, "HELIUS_API_KEY", secret_key)
    monkeypatch.setattr(config, "HELIUS_HTTP", "https://mainnet.helius-rpc.com")
    monkeypatch.setattr(corpus_pull, "_sleep", lambda s, stop: None)

    hel = corpus_pull.Helius(stop=None)

    def _boom(req):
        raise httpx.ConnectTimeout(f"timed out connecting to https://mainnet.helius-rpc.com/?api-key={secret_key}")

    hel.c = httpx.Client(transport=httpx.MockTransport(_boom))
    with caplog.at_level("WARNING", logger=corpus_pull.log.name):
        with pytest.raises(RuntimeError, match="gave up after retries"):
            hel.gtfa("Addr111111111111111111111111111111111111111", {})

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert secret_key not in logged
    assert "<redacted>" in logged


def test_replay_assemble_rejects_path_traversal_mint(tmp_path, monkeypatch, db_conn):
    d = date(2031, 6, 15)
    t0 = datetime(2031, 6, 15, 0, 10, tzinfo=timezone.utc)
    rdir = tmp_path / "replay" / d.isoformat()
    rdir.mkdir(parents=True)
    cdir = tmp_path / "corpus"

    ev_tab = pa.table({
        "ts": pa.array([t0, t0], pa.timestamp("ms", tz="UTC")),
        "slot": pa.array([10, 11], pa.int64()),
        "action": ["migrate", "migrate"],
        "pool": ["pump-amm", "pump-amm"],
        "mint": ["../../evil", VALID_MINT_A],
        "quote_in_pool": [50.0, 50.0],
    })
    tr_tab = pa.table({
        "ts": pa.array([t0 + timedelta(seconds=5), t0 + timedelta(seconds=5)], pa.timestamp("ms", tz="UTC")),
        "slot": pa.array([12, 13], pa.int64()),
        "pool": ["pump-amm", "pump-amm"],
        "mint": ["../../evil", VALID_MINT_A],
        "trader": ["T1", "T1"],
        "side": pa.array([1, 1], pa.int8()),
        "sol": [1.0, 1.0],
        "tokens": [100.0, 100.0],
        "price": [0.01, 0.01],
        "quote_in_pool": [50.0, 50.0],
    })
    pq.write_table(ev_tab, rdir / "00_events.parquet")
    pq.write_table(tr_tab, rdir / "00_trades.parquet")

    monkeypatch.setattr(config, "REPLAY_DIR", tmp_path / "replay")
    monkeypatch.setattr(config, "CORPUS_DIR", cdir)

    try:
        n_grads, n_written = replay_assemble.assemble_day(d)
        assert (n_grads, n_written) == (1, 1)
        assert (cdir / "candles" / f"{VALID_MINT_A}.parquet").exists()
        assert (cdir / "trades" / f"{VALID_MINT_A}.parquet").exists()
        assert not (tmp_path / "evil.parquet").exists()
        assert not (cdir / "evil.parquet").exists()
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM corpus_tokens WHERE mint = %s", (VALID_MINT_A,))
            conn.execute("DELETE FROM replay_days WHERE day = %s", (d,))


# ====================================================================
# 3. [CONS-07] & [CONS-08] Hardened crash_exit.py
# ====================================================================

class _SyncPool:
    def __init__(self, execute: bool = False):
        self.calls = []
        self.execute = execute

    def submit(self, fn, *a):
        self.calls.append((fn.__name__, a))
        if self.execute:
            fn(*a)


def test_crash_exit_enforces_exact_pool_and_rejects_tiny_unconfirmed_ticks(monkeypatch):
    pool = _SyncPool(execute=False)
    monkeypatch.setattr(crash_exit, "_SELL_POOL", pool)
    monkeypatch.setattr(crash_exit, "_REFRESH_POOL", pool)

    t0 = 1_798_500_000.0
    w = crash_exit.Watch()
    w.held = {VALID_MINT_A: (t0, 1.0)}
    w.pool_of = {VALID_MINT_A: {POOL_MAIN}}
    w.refreshed = 10_000.0

    # 1. Wrong pool or missing pool is strictly ignored (even if confirmed and -50%)
    w.observe(VALID_MINT_A, t0 + 10, 0.50, now=100.0, pool=POOL_OTHER, commitment="confirmed", trade_sol=10.0, signature="wrong1")
    w.observe(VALID_MINT_A, t0 + 12, 0.50, now=102.0, pool=None, commitment="confirmed", trade_sol=10.0, signature="wrong2")
    assert pool.calls == [] and not w.crashes and w.stats["ignored_pool"] == 2

    # 2. Tiny unconfirmed upside tick cannot manufacture a fake high
    w.observe(VALID_MINT_A, t0 + 15, 2.0, now=105.0, pool=POOL_MAIN, commitment="processed", trade_sol=0.005, signature="upside_spoof")
    w.observe(VALID_MINT_A, t0 + 16, 1.0, now=106.0, pool=POOL_MAIN, commitment="confirmed", trade_sol=1.0, signature="normal1")
    assert pool.calls == [] and not w.crashes

    # 3. Single unconfirmed $1 tick (0.005 SOL) on exact pool is rejected
    w.observe(VALID_MINT_A, t0 + 20, 0.60, now=110.0, pool=POOL_MAIN, commitment="processed", trade_sol=0.005, signature="tiny1")
    assert pool.calls == [] and not w.crashes and w.stats["ignored_unconfirmed"] == 1

    # 4. Same signature replayed twice cannot self-corroborate
    w.observe(VALID_MINT_A, t0 + 21, 0.60, now=111.0, pool=POOL_MAIN, commitment="processed", trade_sol=0.005, signature="tiny1")
    assert pool.calls == [] and not w.crashes and w.stats["ignored_unconfirmed"] == 2

    # 5. Two distinct tiny $1 ticks still below MIN_CRASH_TRADE_SOL do not dump
    w.observe(VALID_MINT_A, t0 + 22, 0.60, now=112.0, pool=POOL_MAIN, commitment="processed", trade_sol=0.005, signature="tiny2")
    assert pool.calls == [] and not w.crashes

    # 6. Confirmed tick on exact pool triggers crash exit
    w.observe(VALID_MINT_A, t0 + 25, 0.70, now=115.0, pool=POOL_MAIN, commitment="confirmed", trade_sol=0.1, signature="conf1")
    assert len(pool.calls) == 1 and pool.calls[0] == ("_sell", (VALID_MINT_A, 0.70, 1.0, True, "sol"))


def test_crash_exit_corroborates_two_distinct_swaps_or_large_trade(monkeypatch):
    pool = _SyncPool(execute=False)
    monkeypatch.setattr(crash_exit, "_SELL_POOL", pool)
    monkeypatch.setattr(crash_exit, "_REFRESH_POOL", pool)

    t0 = 1_798_500_000.0
    # Case A: Two distinct unconfirmed swaps summing >= MIN_CRASH_TRADE_SOL
    w1 = crash_exit.Watch()
    w1.held = {VALID_MINT_A: (t0, 1.0)}
    w1.pool_of = {VALID_MINT_A: POOL_MAIN}
    w1.refreshed = 10_000.0
    w1.observe(VALID_MINT_A, t0 + 10, 0.70, now=100.0, pool=POOL_MAIN, commitment="processed", trade_sol=0.30, signature="s1")
    assert pool.calls == []
    w1.observe(VALID_MINT_A, t0 + 12, 0.68, now=102.0, pool=POOL_MAIN, commitment="processed", trade_sol=0.30, signature="s2")
    assert len(pool.calls) == 1 and pool.calls[0][1][0] == VALID_MINT_A

    # Case B: Single substantial unconfirmed swap (>= MIN_CRASH_TRADE_SOL)
    pool.calls.clear()
    w2 = crash_exit.Watch()
    w2.held = {VALID_MINT_B: (t0, 1.0)}
    w2.pool_of = {VALID_MINT_B: POOL_MAIN}
    w2.refreshed = 10_000.0
    w2.observe(VALID_MINT_B, t0 + 10, 0.70, now=100.0, pool=POOL_MAIN, commitment="processed", trade_sol=1.0, signature="big1")
    assert len(pool.calls) == 1 and pool.calls[0][1][0] == VALID_MINT_B


def test_crash_exit_verifies_live_sell_quote_and_uses_monotonic_clock(monkeypatch, db_conn):
    sales_called = []
    monkeypatch.setattr(live_first, "crash_sale", lambda chain, mint, why: sales_called.append((chain, mint, why)) or 1)
    monkeypatch.setattr(crash_exit, "record_event", lambda *a, **k: None)

    # 1. Live quote callback refuses forced sell when quote is NOT crashed (0.95 > 0.75)
    t0 = 1_798_500_000.0
    w = crash_exit.Watch(quote_fn=lambda m, c: 0.95)
    w.crashes[VALID_MINT_A] = [t0 + 10, 0.70, 1.0, None]
    w._sell(VALID_MINT_A, 0.70, 1.0, True, "sol")
    assert sales_called == []
    assert w.stats["quote_rejected"] == 1
    assert VALID_MINT_A not in w.crashes  # false crash cleaned up

    # 2. Live quote callback confirms forced sell when quote <= (1 - DROP) * high
    w_ok = crash_exit.Watch(quote_fn=lambda m, c: 0.65)
    w_ok._sell(VALID_MINT_A, 0.70, 1.0, True, "sol")
    assert len(sales_called) == 1 and sales_called[0][1] == VALID_MINT_A
    assert w_ok.stats["quote_confirmed"] == 1

    # 3. Monotonic clock: wall-clock jumping backward by 10 hours does not break REFRESH_S or RETRY_S
    mono = [1000.0]
    wall = [1_798_500_000.0]
    monkeypatch.setattr(crash_exit.time, "monotonic", lambda: mono[0])
    monkeypatch.setattr(crash_exit.time, "time", lambda: wall[0])
    pool = _SyncPool(execute=False)
    monkeypatch.setattr(crash_exit, "_SELL_POOL", pool)
    monkeypatch.setattr(crash_exit, "_REFRESH_POOL", pool)

    wm = crash_exit.Watch()
    wm.held = {VALID_MINT_A: (t0, 1.0)}
    wm.pool_of = {VALID_MINT_A: {POOL_MAIN}}
    wm.refreshed = mono[0]

    wm.observe(VALID_MINT_A, t0 + 10, 0.70, pool=POOL_MAIN, commitment="confirmed", signature="m1")
    assert len([c for c in pool.calls if c[0] == "_sell"]) == 1

    # Jump wall clock backward 10 hours; monotonic advances only 5s (< RETRY_S=15s) -> no retry yet
    wall[0] -= 36_000.0
    mono[0] += 5.0
    wm.observe(VALID_MINT_A, t0 + 15, 0.68, pool=POOL_MAIN, commitment="confirmed", signature="m2")
    assert len([c for c in pool.calls if c[0] == "_sell"]) == 1
    assert len([c for c in pool.calls if c[0] == "_refresh"]) == 1  # REFRESH_S=5s triggered by monotonic

    # Advance monotonic another 11s (total 16s >= RETRY_S) -> retry fires
    mono[0] += 11.0
    wm.observe(VALID_MINT_A, t0 + 26, 0.65, pool=POOL_MAIN, commitment="confirmed", signature="m3")
    assert len([c for c in pool.calls if c[0] == "_sell"]) == 2

    # 4. _refresh populates pool_of from open positions in DB
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE mint = %s", (VALID_MINT_A,))
        conn.execute(
            "INSERT INTO positions (book, mint, pool, opened_at, qty, cost_sol, entry_price, status, chain) "
            "VALUES ('live', %s, %s, now() - interval '2 minutes', 1000000, 0.1, 1.0, 'open', 'sol')",
            (VALID_MINT_A, POOL_MAIN),
        )
    try:
        w_db = crash_exit.Watch()
        w_db._refresh()
        assert w_db.pool_of.get(VALID_MINT_A) == {POOL_MAIN}
        assert w_db.refreshed == mono[0]

        # 5. Live mirror broker.jup.order quote verification (non-crashed quote blocks forced sell; crashed quote confirms)
        sales_jup = []
        monkeypatch.setattr(live_first, "crash_sale", lambda chain, mint, why: sales_jup.append((chain, mint, why)) or 1)
        quote_out = {"lamports": 950_000_000}  # 0.95 SOL for 1 whole token (1e6 raw, 6 dec) => price 0.95 (> 0.75)

        class _FakeJup:
            def order(self, inp, outp, amt):
                assert inp == VALID_MINT_A and outp == config.WSOL_MINT and amt == 1_000_000
                return {"outAmount": str(quote_out["lamports"])}

        fake_mirror = SimpleNamespace(broker=SimpleNamespace(jup=_FakeJup()))
        monkeypatch.setattr(live_first, "mirror_of", lambda chain: fake_mirror if chain == "sol" else None)

        w_jup = crash_exit.Watch()
        w_jup._sell(VALID_MINT_A, 0.70, 1.0, True, "sol")
        assert sales_jup == [] and w_jup.stats["quote_rejected"] == 1

        quote_out["lamports"] = 600_000_000  # 0.60 SOL/token <= 0.75 confirms crash
        w_jup._sell(VALID_MINT_A, 0.70, 1.0, True, "sol")
        assert len(sales_jup) == 1 and w_jup.stats["quote_confirmed"] == 1
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint = %s", (VALID_MINT_A,))


def test_relay_concurrent_push_and_batch_under_ring_lock():
    """Concurrent producer pushes and consumer batch reads never corrupt frames or silently drop without gap."""
    now_s = time.time()
    r = relay.Relay(size=32)
    r.connected = True
    errors: list[Exception] = []
    done = threading.Event()

    def producer():
        try:
            for i in range(400):
                r.push(_amm_trade(now_s - 5.0 + i * 0.001, sig=f"conc{i}"))
        except Exception as ex:
            errors.append(ex)
        finally:
            done.set()

    def consumer():
        nxt = 1
        try:
            while not done.is_set() or nxt < r.next_seq:
                msg, new_nxt = r.batch(nxt)
                parsed = orjson.loads(msg)
                assert len(msg) <= relay.MAX_BATCH_BYTES
                if "gap" in parsed:
                    a, b = parsed["gap"]
                    assert a == nxt and b == new_nxt and b > a
                else:
                    assert parsed["from"] == nxt
                    assert new_nxt == nxt + len(parsed["events"])
                nxt = new_nxt
        except Exception as ex:
            errors.append(ex)

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_prod.start(); t_cons.start()
    t_prod.join(timeout=10); t_cons.join(timeout=10)
    assert not errors and r.next_seq == 401

