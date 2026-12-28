"""Tests for native Hyperliquid Spot data collection: shifted spotMetaAndAssetCtxs parsing,
safe_pair_name traversal protection, backfill atomic fsync writes & inventory row-group cache,
SpotWsRecorder bounded buffer + exponential backoff, parse_ws_messages, hl/venue _post_json 418/Retry-After,
and supervisor/autostart registration."""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fly_trader import config
from fly_trader.hl import venue as hl_venue
from fly_trader.hl_spot import backfill, stream, venue as spot_venue
from fly_trader.ops import procs, supervisor


def test_parse_spot_meta_and_ctxs_handles_shift_dedup_and_malformed_decimals():
    tokens = [
        {"name": "USDC", "index": 0, "szDecimals": 8, "weiDecimals": 8},
        {"name": "PURR", "index": 1, "szDecimals": 0, "weiDecimals": 5},
        {"name": "HYPE", "index": 150, "szDecimals": 2, "weiDecimals": 8},
        {"name": "BAD", "index": "oops", "szDecimals": 2, "weiDecimals": 8},
        {"name": "WEIRD", "index": 200, "szDecimals": "nan", "weiDecimals": 8},
        {"name": "QUOTE_NOT_USDC", "index": 201, "szDecimals": 2, "weiDecimals": 8},
    ]
    universe = [
        {"name": "PURR/USDC", "tokens": [1, 0], "index": 0, "isCanonical": True},
        {"name": "@72", "tokens": [150, 0], "index": 72, "isCanonical": False},
        {"name": "@107", "tokens": [150, 0], "index": 107, "isCanonical": False},
        {"name": "@900", "tokens": [200, 0], "index": 900, "isCanonical": False},
        {"name": "@901", "tokens": [1, 201], "index": 901, "isCanonical": False},
    ]
    # Live-style shifted ctxs where @107 is at a different position than universe
    ctxs = [
        {"coin": "PURR/USDC", "markPx": "0.25", "midPx": "0.25", "dayNtlVlm": "50000"},
        {"coin": "@71", "markPx": "999.0", "midPx": "999.0", "dayNtlVlm": "1000000"},
        {"coin": "@72", "markPx": "10.0", "midPx": "10.0", "dayNtlVlm": "500"},
        {"coin": "@107", "markPx": "35.5", "midPx": "35.6", "dayNtlVlm": "2500000"},
    ]
    parsed = spot_venue.parse_spot_meta_and_ctxs([{"tokens": tokens, "universe": universe}, ctxs], min_day_vol_usd=10_000.0, max_stream_pairs=40)
    assert set(parsed.keys()) == {"PURR/USDC", "HYPE/USDC"}
    hype = parsed["HYPE/USDC"]
    assert hype.hl_coin == "@107"
    assert math.isclose(hype.mark_px, 35.5, rel_tol=1e-12)
    assert math.isclose(hype.day_ntl_vlm, 2_500_000.0, rel_tol=1e-12)
    assert hype.eligible is True
    assert parsed["PURR/USDC"].eligible is True

    # Positional fallback when ctx lacks 'coin'
    pos_only = [
        {"tokens": tokens[:2], "universe": [universe[0]]},
        [{"markPx": "0.33", "midPx": "0.33", "dayNtlVlm": "20000"}],
    ]
    p2 = spot_venue.parse_spot_meta_and_ctxs(pos_only, min_day_vol_usd=10_000.0, max_stream_pairs=10)
    assert math.isclose(p2["PURR/USDC"].mark_px, 0.33, rel_tol=1e-12)


def test_safe_pair_name_and_ws_url_for_api(monkeypatch):
    assert backfill.safe_pair_name("HYPE/USDC") == "HYPE_USDC"
    assert backfill.safe_pair_name("@107") == "107"
    for bad in ("../etc/passwd", "A..B/USDC", "HYPE\x00/USDC", "", "///"):
        with pytest.raises(ValueError):
            backfill.safe_pair_name(bad)

    monkeypatch.setattr(config, "HL_API_URL", "https://api.hyperliquid-testnet.xyz/info")
    assert spot_venue.ws_url_for_api() == "wss://api.hyperliquid-testnet.xyz/ws"
    assert spot_venue.ws_url_for_api("http://127.0.0.1:8080/info") == "ws://127.0.0.1:8080/ws"


def test_atomic_write_parquet_fsyncs_and_inventory_summary_uses_stats_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    backfill.clear_inventory_cache()
    fsync_calls = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: fsync_calls.append(fd) or real_fsync(fd))

    df = pd.DataFrame({
        "ts_ms": [1_700_000_000_000, 1_700_000_060_000, 1_700_000_120_000],
        "pair": ["HYPE/USDC"] * 3,
        "hl_coin": ["@107"] * 3,
        "interval": ["1m"] * 3,
        "open": [10.0, 10.1, 10.2],
        "high": [10.2, 10.3, 10.4],
        "low": [9.9, 10.0, 10.1],
        "close": [10.1, 10.2, 10.3],
        "volume": [100.0, 110.0, 120.0],
        "n_trades": [5, 6, 7],
        "source": ["hl_spot"] * 3,
    })
    out_p = backfill.history_dir() / "1m" / "HYPE_USDC.parquet"
    backfill._atomic_write_parquet(df, out_p)
    assert out_p.exists() and len(fsync_calls) >= 1

    # inventory_summary must NOT call pq.read_table when row-group stats exist
    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should use row-group stats")))
    inv1 = backfill.inventory_summary()
    assert inv1["history"]["1m"]["n_pairs"] == 1
    assert inv1["history"]["1m"]["n_bars"] == 3
    assert inv1["history"]["1m"]["earliest"] is not None
    assert inv1["history"]["1m"]["latest"] is not None

    # Deep-copied cache hit
    inv1["history"]["1m"]["n_bars"] = 999999
    inv2 = backfill.inventory_summary()
    assert inv2["history"]["1m"]["n_bars"] == 3
    backfill.clear_inventory_cache()


def test_post_json_retries_418_respects_retry_after_and_aborts_on_stop_event(monkeypatch):
    sleeps = []
    monkeypatch.setattr(hl_venue.time, "sleep", lambda s: sleeps.append(s))
    calls = {"n": 0}

    class FakeClient:
        def post(self, url, json=None):
            calls["n"] += 1
            req = httpx.Request("POST", url)
            if calls["n"] == 1:
                return httpx.Response(418, request=req, headers={"Retry-After": "120"}, text="teapot rate limit")
            if calls["n"] == 2:
                return httpx.Response(429, request=req, headers={"Retry-After": "0.1"}, text="slow down")
            return httpx.Response(200, request=req, json={"ok": True})

    out = hl_venue._post_json(FakeClient(), "https://hl.test/info", {"type": "meta"})
    assert out == {"ok": True} and calls["n"] == 3
    assert sleeps == [90.0, 1.0]

    # Stop event aborts promptly
    ev = threading.Event()
    ev.set()
    with pytest.raises(RuntimeError):
        hl_venue._post_json(FakeClient(), "https://hl.test/info", {"type": "meta"}, stop_event=ev)


def test_spot_ws_recorder_caps_buffer_fsyncs_and_backs_off_on_flush_error(tmp_path, monkeypatch):
    rec = stream.SpotWsRecorder(root=tmp_path / "ws", flush_every=5, flush_interval_s=60.0, max_buf_rows=5)
    # Force flush failure by making mkdir raise
    monkeypatch.setattr(Path, "mkdir", lambda self, *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    for i in range(105):
        rec.record("trades", {"ts_ms": 1_700_000_000_000 + i, "px": 1.0, "sz": 1.0}, ts_ms=1_700_000_000_000 + i)
    assert rec.flush_failures >= 1
    assert rec.dropped_rows >= 1
    assert rec.next_flush_retry_mono > time.monotonic()

    # Restore mkdir & verify atomic fsync flush succeeds
    monkeypatch.undo()
    fsync_calls = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: fsync_calls.append(fd) or real_fsync(fd))
    n = rec.flush()
    assert n == 5 and len(fsync_calls) >= 1
    files = list((tmp_path / "ws").rglob("*.parquet"))
    assert len(files) == 1 and pq.read_table(files[0]).num_rows == 5


def test_parse_ws_messages_handles_candle_trades_and_l2book():
    c2p = {"@107": "HYPE/USDC"}
    c_rows = stream.parse_ws_messages({
        "channel": "candle",
        "data": {"s": "@107", "t": 1_700_000_000_000, "T": 1_700_000_059_999, "i": "1m", "o": "10", "h": "11", "l": "9.5", "c": "10.5", "v": "50", "n": 12},
    }, c2p, recv_ms=1_700_000_060_000)
    assert len(c_rows) == 1 and c_rows[0][0] == "candles_1m" and c_rows[0][1]["pair"] == "HYPE/USDC"

    t_rows = stream.parse_ws_messages({
        "channel": "trades",
        "data": [{"coin": "@107", "time": 1_700_000_001_000, "side": "B", "px": "10.5", "sz": "2", "tid": 123, "hash": "0x1"}],
    }, c2p, recv_ms=1_700_000_001_100)
    assert len(t_rows) == 1 and t_rows[0][0] == "trades" and math.isclose(t_rows[0][1]["notional_usd"], 21.0)

    l_rows = stream.parse_ws_messages({
        "channel": "l2Book",
        "data": {
            "coin": "@107",
            "time": 1_700_000_002_000,
            "levels": [[{"px": "10.4", "sz": "500"}], [{"px": "10.6", "sz": "500"}]],
        },
    }, c2p, recv_ms=1_700_000_002_100)
    assert len(l_rows) == 1 and l_rows[0][0] == "l2" and math.isclose(l_rows[0][1]["mid"], 10.5)


def test_hl_spot_stream_registered_in_supervisor_and_procs():
    assert "hl_spot_stream" in procs.WORKERS
    assert "hl_spot_stream" in supervisor.WORKERS
