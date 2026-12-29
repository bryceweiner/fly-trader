"""Empirical security & financial-correctness regression tests for Wave P2 Hyperliquid remediation.

Covers:
  - [CONS-10] Router persisted monotonic nonce, hard clock-skew pre-trade gate, no expiresAfter on cancels/flattens,
    vaultAddress account routing, WS per-asset staleness health, BBO->L2 depth invalidation, no synthetic flat bars.
  - [STRUCT-06] Exact Decimal lot sizing (0.3 - 0.1 == 0.2, zero stranding), neutralize_portfolio_betas inf sanitization
    & iterative joint projection, signed liquidation buffer check & Tier-3 reduce_only allowance.
  - [STRUCT-04] & [GAP-02 HL] Single tid-idempotent apply_fill_tx blocking WS-vs-HTTP double-accounting, atomic swing
    _drain_live_fills, exchange-level live flatten in _poll_flatten_request & act_flatten, cancel_all_orders on
    Tier-2/drift/WS-drop/pause, Circuit-5 kill_switch trip on Tier-3, scheduleCancel TTL<=300s / refresh<=60s.
  - [CONS-11 public], [CRYPTO-02 hl/fly], [GAP-05 public] Epoch-anchored 7D resampling, dropping incomplete forming 15m
    stubs, hl_spot >=50/60 1m bar coverage & entry-hour 1m SL restart recovery, load_bootstrap BRAIN_DIR+SHA-256 gate,
    and full-matrix OOS hansen_spa enforcement.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.db.connection import transaction
from fly_trader.hl import LIVE_BOOK, SHADOW_BOOK
from fly_trader.hl import engine as hl_engine
from fly_trader.hl import ensemble as hl_ensemble
from fly_trader.hl import fly as hl_fly
from fly_trader.hl import fly_replay as hl_fly_replay
from fly_trader.hl import intraday as hl_intraday
from fly_trader.hl import risk as hl_risk
from fly_trader.hl import router as hl_router
from fly_trader.hl import rules_engine as hl_rules
from fly_trader.hl import venue as hl_venue
from fly_trader.hl import ws_feed as hl_ws
from fly_trader.hl_spot import mr_1h, mr_session
from fly_trader.hl_spot.backfill import safe_pair_name
from fly_trader.train import model_io
from fly_trader.ui.api import hl_v2 as api_hl_v2
from fly_trader.ui.hub import ActionError


# =====================================================================
# [CONS-10] Router Nonce Persistence, Clock Skew Gate, expiresAfter & Vault
# =====================================================================


def test_router_nonce_persists_across_restarts_and_backward_clock_step(monkeypatch):
    wallet = f"0x{uuid.uuid4().hex[:40]}"
    try:
        t_now = [1_750_000_000.0]
        monkeypatch.setattr(hl_router.time, "time", lambda: t_now[0])

        r1 = hl_router.OrderRouter(book=f"t_nonce_{uuid.uuid4().hex[:6]}", wallet=wallet, persist_nonce=True)
        n1 = r1._next_nonce()
        n2 = r1._next_nonce()
        assert n2 > n1

        with transaction() as conn:
            row = conn.execute("SELECT last_nonce FROM hl_router_nonce WHERE wallet = %s", (wallet.lower(),)).fetchone()
        assert row is not None and int(row["last_nonce"]) == n2

        # Simulate process restart + 5-minute backward NTP clock jump!
        t_now[0] -= 300.0
        r2 = hl_router.OrderRouter(book=f"t_nonce_{uuid.uuid4().hex[:6]}", wallet=wallet, persist_nonce=True)
        n3 = r2._next_nonce()
        assert n3 >= n2 + 1000, f"restarted nonce {n3} must jump >= persisted+1000 ({n2 + 1000}) despite backward clock"
        n4 = r2._next_nonce()
        assert n4 > n3

        with transaction() as conn:
            row2 = conn.execute("SELECT last_nonce FROM hl_router_nonce WHERE wallet = %s", (wallet.lower(),)).fetchone()
        assert int(row2["last_nonce"]) == n4

        # In live mode (live_broadcast=True), DB nonce persistence failure MUST raise loudly (never swallow silently)
        def _boom(*_a, **_kw):
            raise RuntimeError("db unavailable")

        monkeypatch.setattr(hl_router, "transaction", _boom)
        r3 = hl_router.OrderRouter(book=f"t_nonce_{uuid.uuid4().hex[:6]}", wallet=wallet, persist_nonce=True)
        with pytest.raises(RuntimeError, match="db unavailable"):
            r3._next_nonce(live_mode=True)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_router_nonce WHERE wallet = %s", (wallet.lower(),))


def test_router_clock_skew_hard_gate_blocks_entry_allows_reduce_only_and_cancel(monkeypatch):
    import fly_trader.netguard as ng

    book = LIVE_BOOK
    run_id = f"skew-{uuid.uuid4().hex[:8]}"
    router = hl_router.OrderRouter(
        book=book,
        wallet="0x1111111111111111111111111111111111111111",
        private_key="0x" + "11" * 32,
        expires_after_ms=30_000,
        persist_nonce=False,
    )
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "HL_CLOCK_SKEW_MS", 500)
    monkeypatch.setattr(ng, "refuse_broadcast", lambda *_a, **_kw: None)
    router.clock_skew_ms = 1200.0
    router.clock_skew_ok = False

    sent_payloads: list[dict] = []

    class _FakeResp:
        headers: dict = {}
        status_code: int = 200
        def __init__(self, body):
            self._body = body
        def raise_for_status(self):
            return None
        def json(self):
            return self._body

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def post(self, url, json=None):
            sent_payloads.append(dict(json or {}))
            act = (json or {}).get("action") or {}
            if act.get("type") == "order":
                return _FakeResp({"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "1.0", "avgPx": "100.0", "oid": 42}}]}}})
            return _FakeResp({"status": "ok", "response": {"data": {"statuses": ["success"]}}})

    monkeypatch.setattr(hl_router.httpx, "Client", _FakeClient)
    monkeypatch.setattr(hl_router, "sign_l1_action", lambda *a, **kw: {"r": "0x1", "s": "0x2", "v": 27})

    try:
        # 1. Risk-increasing entry MUST be rejected by hard clock-skew gate without touching network
        entry_intent = hl_router.OrderIntent(
            book=book, run_id=run_id, asset="BTC", asset_idx=0, sz_decimals=3,
            side=1, qty=1.0, limit_px=100.0, tif="Ioc", reduce_only=False,
            strategy="test_entry", signal_ts_ms=1_750_000_000_000, seq=1,
        )
        res_entry = router.submit(entry_intent, best_bid=99.9, best_ask=100.1, live_broadcast=True)
        assert res_entry["state"] == "rejected"
        assert "clock skew" in str(res_entry.get("reason") or res_entry.get("error") or "").lower()
        assert len(sent_payloads) == 0

        # 2. reduce_only flatten order MUST STILL BE ALLOWED under high clock skew (and never carry expiresAfter)!
        reduce_intent = hl_router.OrderIntent(
            book=book, run_id=run_id, asset="BTC", asset_idx=0, sz_decimals=3,
            side=-1, qty=1.0, limit_px=99.0, tif="Ioc", reduce_only=True,
            strategy="test_flatten", signal_ts_ms=1_750_000_000_001, seq=2,
        )
        res_red = router.submit(reduce_intent, best_bid=99.9, best_ask=100.1, live_broadcast=True)
        assert res_red["state"] == "filled"
        assert len(sent_payloads) == 1
        assert "expiresAfter" not in sent_payloads[0]

        # 3. Cancel order MUST STILL BE ALLOWED under high clock skew (and never carry expiresAfter)!
        res_cxl = router.cancel_by_cloid(0, entry_intent.resolve_cloid(), live_broadcast=True)
        assert res_cxl["ok"] is True
        assert len(sent_payloads) == 2
        assert "expiresAfter" not in sent_payloads[1]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_order_intents WHERE run_id = %s", (run_id,))


def test_router_expires_after_only_on_risk_increasing_entries(monkeypatch):
    router = hl_router.OrderRouter(
        book=f"t_exp_{uuid.uuid4().hex[:6]}",
        wallet="0x2222222222222222222222222222222222222222",
        private_key="0x" + "22" * 32,
        expires_after_ms=30_000,
        persist_nonce=False,
    )
    captured_sign_expires: list[int | None] = []

    def _spy_sign(pk, action, nonce, *, vault_address=None, expires_after=None, is_mainnet=True):
        captured_sign_expires.append(expires_after)
        return {"r": "0x1", "s": "0x2", "v": 27}

    monkeypatch.setattr(hl_router, "sign_l1_action", _spy_sign)
    nonce = 1_750_000_000_000

    # Risk-increasing entry -> expiresAfter attached
    entry_act = {"type": "order", "orders": [{"a": 0, "b": True, "p": "100", "s": "1", "r": False, "t": {"limit": {"tif": "Alo"}}}], "grouping": "na"}
    env_entry = router._sign_and_envelope(entry_act, nonce)
    assert "expiresAfter" in env_entry and env_entry["expiresAfter"] > nonce
    assert captured_sign_expires[-1] == env_entry["expiresAfter"]

    # reduce_only flatten -> NEVER attach expiresAfter
    red_act = {"type": "order", "orders": [{"a": 0, "b": False, "p": "99", "s": "1", "r": True, "t": {"limit": {"tif": "Ioc"}}}], "grouping": "na"}
    env_red = router._sign_and_envelope(red_act, nonce + 1)
    assert "expiresAfter" not in env_red
    assert captured_sign_expires[-1] is None

    # cancel / cancelByCloid -> NEVER attach expiresAfter
    cxl_act = {"type": "cancelByCloid", "cancels": [{"asset": 0, "cloid": "0x" + "ab" * 16}]}
    env_cxl = router._sign_and_envelope(cxl_act, nonce + 2)
    assert "expiresAfter" not in env_cxl
    assert captured_sign_expires[-1] is None

    cxl_oid_act = {"type": "cancel", "cancels": [{"a": 0, "o": 12345}]}
    env_cxl_oid = router._sign_and_envelope(cxl_oid_act, nonce + 3)
    assert "expiresAfter" not in env_cxl_oid
    assert captured_sign_expires[-1] is None

    # scheduleCancel -> NEVER attach expiresAfter
    sc_act = {"type": "scheduleCancel", "time": nonce + 120_000}
    env_sc = router._sign_and_envelope(sc_act, nonce + 4)
    assert "expiresAfter" not in env_sc
    assert captured_sign_expires[-1] is None


def test_router_and_venue_vault_address_routes_all_info_queries(monkeypatch):
    wallet = "0x1111111111111111111111111111111111111111"
    vault = "0x9999999999999999999999999999999999999999"
    router = hl_router.OrderRouter(
        book=f"t_vault_{uuid.uuid4().hex[:6]}",
        wallet=wallet,
        vault_address=vault,
        persist_nonce=False,
    )
    assert router.effective_account == vault

    seen_reqs: list[dict] = []

    class _FakeResp:
        headers: dict = {}
        def __init__(self, data):
            self._data = data
        def raise_for_status(self):
            return None
        def json(self):
            return self._data

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def post(self, url, json=None):
            seen_reqs.append(dict(json or {}))
            t = (json or {}).get("type")
            if t == "clearinghouseState":
                return _FakeResp({"marginSummary": {"accountValue": "5000"}, "assetPositions": []})
            if t in ("openOrders", "userFillsByTime"):
                return _FakeResp([])
            if t == "orderStatus":
                return _FakeResp({"status": "order", "order": {"status": "open"}})
            if t == "metaAndAssetCtxs":
                return _FakeResp([{"universe": [{"name": "BTC", "szDecimals": 3, "maxLeverage": 50}]}, [{"markPx": "100000", "oraclePx": "100000", "midPx": "100000", "funding": "0.0001", "openInterest": "100", "dayNtlVlm": "50000000"}]])
            if t == "userFees":
                return _FakeResp({"userAddRate": "0.00015", "userCrossRate": "0.00045", "dailyUserVlm": []})
            return _FakeResp({})

    monkeypatch.setattr(hl_router.httpx, "Client", _FakeClient)
    monkeypatch.setattr(hl_venue.httpx, "Client", _FakeClient)

    router.query_clearinghouse_state()
    router.query_open_orders()
    router.query_user_fills(start_time_ms=1000)
    router.query_order_status("0x" + "aa" * 16)
    router.query_user_fills_by_cloid("0x" + "aa" * 16)
    st = hl_venue.sync_venue_state(wallet=wallet, vault_address=vault, fetch_l2=False)

    acct_reqs = [r for r in seen_reqs if "user" in r]
    assert len(acct_reqs) >= 7
    assert all(r["user"] == vault for r in acct_reqs), f"expected all user queries routed to vault, got {acct_reqs}"
    assert st.account.wallet == vault


# =====================================================================
# [CONS-10] WS Health Per-Asset Staleness, BBO->L2 Invalidation, _flush_bars
# =====================================================================


def test_ws_feed_healthy_detects_single_and_majority_stale_assets():
    assets = [f"A{i}" for i in range(18)]
    feed = hl_ws.HLWebSocketFeed(assets, stale_ms=5000.0)
    feed.connected_hl = True
    t_wall = 1_750_000_000_000.0
    t_mono = 100_000.0

    # 17/18 fresh, 1/18 stale -> MUST be unhealthy!
    for a in assets[:-1]:
        feed.states[a].update_l2([(100.0, 1.0)], [(101.0, 1.0)], t_wall, t_wall, recv_mono_ms=t_mono)
    feed.states[assets[-1]].update_l2([(100.0, 1.0)], [(101.0, 1.0)], t_wall - 10_000.0, t_wall - 10_000.0, recv_mono_ms=t_mono - 10_000.0)
    ok, why = feed.healthy(t_wall, now_mono_ms=t_mono)
    assert ok is False
    assert "1/18" in why and assets[-1] in why
    assert feed.last_stale_count == 1
    assert feed.stale_assets(t_wall, now_mono_ms=t_mono) == [assets[-1]]

    # 1/18 fresh, 17/18 stale -> MUST be unhealthy (previously returned True!)
    for a in assets[1:]:
        feed.states[a].update_l2([(100.0, 1.0)], [(101.0, 1.0)], t_wall, t_wall, recv_mono_ms=t_mono - 10_000.0)
    ok2, why2 = feed.healthy(t_wall, now_mono_ms=t_mono)
    assert ok2 is False
    assert "17/18" in why2
    assert feed.last_stale_count == 17

    # All 18/18 fresh -> healthy!
    for a in assets:
        feed.states[a].update_l2([(100.0, 1.0)], [(101.0, 1.0)], t_wall + 10.0, t_wall + 10.0, recv_mono_ms=t_mono)
    ok3, why3 = feed.healthy(t_wall + 10.0, now_mono_ms=t_mono)
    assert ok3 is True and why3 == "ok"
    assert feed.last_stale_count == 0


def test_ws_feed_update_bbo_invalidates_crossed_or_drifted_l2_depth():
    t0 = 1_750_000_000_000.0
    m0 = 50_000.0

    # 1. Bid drops below cached L2 bid level[1] -> deeper L2 levels invalidated
    st = hl_ws.AssetBookState("BTC")
    assert st.update_l2([(100.0, 1.0), (99.0, 10.0)], [(101.0, 1.0), (102.0, 10.0)], t0, t0, recv_mono_ms=m0)
    assert len(st.bids) == 2 and len(st.asks) == 2
    assert st.update_bbo(98.5, 2.0, 99.5, 2.0, t0 + 100.0, t0 + 100.0, recv_mono_ms=m0 + 100.0)
    assert st.bids == [(98.5, 2.0)]
    assert st.asks == [(99.5, 2.0)]
    assert st.l2_depth_invalidated is True

    # 2. Ask rises above cached L2 ask level[1] -> deeper L2 levels invalidated
    st2 = hl_ws.AssetBookState("ETH")
    assert st2.update_l2([(100.0, 1.0), (99.0, 10.0)], [(101.0, 1.0), (102.0, 10.0)], t0, t0, recv_mono_ms=m0)
    assert st2.update_bbo(101.5, 2.0, 102.5, 2.0, t0 + 100.0, t0 + 100.0, recv_mono_ms=m0 + 100.0)
    assert st2.bids == [(101.5, 2.0)]
    assert st2.asks == [(102.5, 2.0)]
    assert st2.l2_depth_invalidated is True

    # 3. Non-crossing BBO arrives > L2_MAX_DRIFT_S after last L2 snapshot -> deeper L2 levels invalidated
    st3 = hl_ws.AssetBookState("SOL")
    assert st3.update_l2([(100.0, 1.0), (99.0, 10.0)], [(101.0, 1.0), (102.0, 10.0)], t0, t0, recv_mono_ms=m0)
    drift_ms = (hl_ws.L2_MAX_DRIFT_S + 1.0) * 1000.0
    assert st3.update_bbo(100.1, 2.0, 100.9, 2.0, t0 + drift_ms, t0 + drift_ms, recv_mono_ms=m0 + drift_ms)
    assert st3.bids == [(100.1, 2.0)]
    assert st3.asks == [(100.9, 2.0)]
    assert st3.l2_depth_invalidated is True

    # 4. Fresh non-crossing BBO within L2_MAX_DRIFT_S preserves deeper levels
    st4 = hl_ws.AssetBookState("AVAX")
    assert st4.update_l2([(100.0, 1.0), (99.0, 10.0)], [(101.0, 1.0), (102.0, 10.0)], t0, t0, recv_mono_ms=m0)
    assert st4.update_bbo(100.2, 3.0, 100.8, 3.0, t0 + 500.0, t0 + 500.0, recv_mono_ms=m0 + 500.0)
    assert len(st4.bids) == 2 and len(st4.asks) == 2
    assert st4.l2_depth_invalidated is False


def test_flush_bars_omits_zero_tick_and_stale_assets():
    book = f"t_flush_{uuid.uuid4().hex[:6]}"
    a1, a2 = f"T1{uuid.uuid4().hex[:4].upper()}", f"T2{uuid.uuid4().hex[:4].upper()}"
    eng = hl_engine.HyperliquidV2Engine(book=book)
    eng.ws = hl_ws.HLWebSocketFeed([a1, a2], stale_ms=60_000.0)
    eng.state = hl_venue.VenueState(ts=datetime.now(timezone.utc), assets={}, account=hl_venue.AccountState(wallet=""))

    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    now_ms = now.timestamp() * 1000.0
    mono_ms = hl_engine.time.monotonic() * 1000.0

    # Minute 1: both assets get real L2 ticks -> both flush
    eng.ws.states[a1].update_l2([(100.0, 1.0)], [(100.2, 1.0)], now_ms, now_ms, recv_mono_ms=mono_ms)
    eng.ws.states[a2].update_l2([(50.0, 2.0)], [(50.2, 2.0)], now_ms, now_ms, recv_mono_ms=mono_ms)
    mids1 = eng._flush_bars(now)
    assert a1 in mids1 and a2 in mids1

    # Minute 2: ONLY a1 receives a new tick; a2 gets zero ticks -> a2 MUST be omitted (no synthetic flat bar!)
    now2 = now + timedelta(minutes=1)
    now2_ms = now2.timestamp() * 1000.0
    eng.ws.states[a1].update_bbo(100.5, 1.0, 100.7, 1.0, now2_ms, now2_ms, recv_mono_ms=hl_engine.time.monotonic() * 1000.0)
    mids2 = eng._flush_bars(now2)
    assert a1 in mids2
    assert a2 not in mids2

    with transaction() as conn:
        rows_a2 = conn.execute("SELECT ts FROM hl_bars WHERE asset = %s ORDER BY ts", (a2,)).fetchall()
        conn.execute("DELETE FROM hl_bars WHERE asset IN (%s, %s)", (a1, a2))
    assert len(rows_a2) == 1, f"expected no synthetic flat bar for zero-tick {a2}, got {len(rows_a2)} rows"


# =====================================================================
# [STRUCT-06] Decimal Lot Sizing, Inf-Safe Beta Projection, Signed Liq & Tier-3
# =====================================================================


def test_decimal_lot_sizing_eliminates_0_3_minus_0_1_stranding():
    # Prove IEEE-754 float trap exists in raw Python, and our Decimal helpers close cleanly with 0 stranded lot
    assert (0.3 - 0.1) < 0.2  # 0.19999999999999998
    assert hl_venue.format_size(0.3 - 0.1, 1) == 0.2
    assert hl_venue.format_size(0.3 - 0.1, 1, reduce_only=True) == 0.2
    assert hl_venue.sub_size(0.3, 0.1, sz_decimals=1) == 0.2
    assert hl_venue.sub_size(0.2, 0.2, sz_decimals=1) == 0.0
    # Risk-increasing open sizing still uses ROUND_DOWN (never oversizes margin)
    assert hl_venue.format_size(0.199, 1) == 0.1
    assert hl_venue.format_size(0.299, 1) == 0.2

    # End-to-end engine round-trip with 0.3 -> trim 0.1 -> close 0.2 (sz_decimals=1)
    book = f"t_dec_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
    eng.state = hl_venue.VenueState(
        ts=now,
        assets={"BTC": hl_venue.AssetSpec("BTC", 0, 1, 20.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1e7, 1e8, eligible=True)},
        account=hl_venue.AccountState(wallet="", maker_fee=0.00015, taker_fee=0.00045),
    )
    try:
        r_open = eng._ingest_fill({
            "tid": f"dec-open-{uuid.uuid4().hex[:8]}",
            "cloid": f"0x{uuid.uuid4().hex}",
            "asset": "BTC", "side": 1, "qty": 0.3, "px": 100.0, "fee_usd": 0.01,
            "reduce_only": False, "fill_ts": now, "source": "http_submit",
        })
        assert r_open["applied"] is True and eng.open_pos["BTC"]["qty"] == 0.3

        r_trim = eng._ingest_fill({
            "tid": f"dec-trim-{uuid.uuid4().hex[:8]}",
            "cloid": f"0x{uuid.uuid4().hex}",
            "asset": "BTC", "side": -1, "qty": 0.1, "px": 105.0, "fee_usd": 0.005,
            "reduce_only": True, "fill_ts": now + timedelta(seconds=1), "source": "http_submit",
        })
        assert r_trim["applied"] is True and not r_trim["closed"]
        assert eng.open_pos["BTC"]["qty"] == 0.2
        assert hl_venue.format_size(eng.open_pos["BTC"]["qty"], 1, reduce_only=True) == 0.2

        eng._close_position("BTC", 110.0, now + timedelta(seconds=2), reason="tp")
        assert "BTC" not in eng.open_pos
        with transaction() as conn:
            row = conn.execute("SELECT status, qty FROM hl_positions WHERE book = %s", (book,)).fetchone()
        assert row["status"] == "closed" and float(row["qty"]) == 0.0
    finally:
        with transaction() as conn:
            for tbl in ("hl_fills", "hl_positions", "hl_order_intents", "hl_markouts"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book,))


def test_neutralize_portfolio_betas_inf_sanitization_and_joint_projection():
    # Suite 2 Test 7 inverted: +inf must be sanitized to 0, NEVER producing 200% single-asset leverage!
    w_inf = hl_risk.neutralize_portfolio_betas(
        np.array([0.1, np.inf]),
        np.array([1.0, 1.0]),
        max_abs_beta=0.35,
        max_asset_w=0.25,
        max_gross_lev=1.50,
    )
    assert np.all(np.isfinite(w_inf))
    assert float(np.max(np.abs(w_inf))) <= 0.25 + 1e-9
    assert float(np.sum(np.abs(w_inf))) <= 1.50 + 1e-9
    assert abs(float(np.dot(w_inf, np.array([1.0, 1.0])))) <= 0.35 + 1e-6

    # Post-clip renormalization MUST preserve |w @ betas| <= max_abs_beta + 1e-6!
    w_vec = np.array([0.0, 0.5, 0.5, 0.5])
    b_vec = np.array([1.0, 1.0, 1.0, 1.0])
    w_proj = hl_risk.neutralize_portfolio_betas(
        w_vec, b_vec, max_abs_beta=0.35, max_asset_w=0.25, max_gross_lev=1.50,
    )
    assert np.all(np.isfinite(w_proj))
    assert float(np.max(np.abs(w_proj))) <= 0.25 + 1e-9
    assert float(np.sum(np.abs(w_proj))) <= 1.50 + 1e-9
    assert abs(float(np.dot(w_proj, b_vec))) <= 0.35 + 1e-6

    # Also test compute_static_kelly_step in ensemble.py with +inf/-inf/NaN inputs
    w_s = [
        np.array([0.0, np.inf, 0.5, 0.5]),
        np.array([0.0, 0.5, -np.inf, 0.5]),
        np.array([0.0, 0.5, 0.5, np.nan]),
    ]
    cov = np.eye(4) * 1e-4
    w_out, _ = hl_ensemble.compute_static_kelly_step(
        w_sleeves=tuple(w_s),
        cov_4h=cov,
        betas=b_vec,
        active_mask=np.ones(4, dtype=bool),
        kelly_frac=0.50,
        max_asset_frac=0.25,
        max_gross_lev=1.50,
        max_abs_beta=0.35,
        cvar_99_limit=0.05,
    )
    assert np.all(np.isfinite(w_out))
    assert float(np.max(np.abs(w_out))) <= 0.25 + 1e-9
    assert float(np.sum(np.abs(w_out))) <= 1.50 + 1e-9
    assert abs(float(np.dot(w_out, b_vec))) <= 0.35 + 1e-6


def test_check_order_risk_signed_liquidation_buffer_and_tier3_reduce_only():
    # Suite 2 Test 8 inverted: underwater long (mark=90 < liq_px=100) MUST reject adding risk specifically
    # via the SIGNED liquidation buffer check (even when entry_px < mark_px so martingale check does not mask it)!
    v_uw_long = hl_risk.check_order_risk(
        asset="BTC", target_weight=0.20, cur_signed_qty=1.0,
        entry_px=80.0, mark_px=90.0, liq_px=100.0, sigma_jump=0.02,
        daily_pnl_pct=0.0, daily_loss_limit_pct=0.04, kill_tier=0,
        cur_weight=0.10, reduce_only=False,
    )
    assert v_uw_long.allowed is False
    assert "liq" in v_uw_long.reason.lower()

    # Also test underwater long when mark < entry < liq (still strictly rejected)
    v_uw_long2 = hl_risk.check_order_risk(
        asset="BTC", target_weight=0.20, cur_signed_qty=1.0,
        entry_px=110.0, mark_px=90.0, liq_px=100.0, sigma_jump=0.02,
        daily_pnl_pct=0.0, daily_loss_limit_pct=0.04, kill_tier=0,
        cur_weight=0.10, reduce_only=False,
    )
    assert v_uw_long2.allowed is False

    # Underwater short (mark=110 > liq_px=100) MUST reject adding short risk via signed liq buffer!
    v_uw_short = hl_risk.check_order_risk(
        asset="BTC", target_weight=-0.20, cur_signed_qty=-1.0,
        entry_px=120.0, mark_px=110.0, liq_px=100.0, sigma_jump=0.02,
        daily_pnl_pct=0.0, daily_loss_limit_pct=0.04, kill_tier=0,
        cur_weight=-0.10, reduce_only=False,
    )
    assert v_uw_short.allowed is False
    assert "liq" in v_uw_short.reason.lower()

    # Tier 3 MUST block risk-increasing entries
    v_t3_inc = hl_risk.check_order_risk(
        asset="BTC", target_weight=0.15, cur_signed_qty=0.0,
        entry_px=100.0, mark_px=100.0, liq_px=50.0, sigma_jump=0.02,
        daily_pnl_pct=-0.05, daily_loss_limit_pct=0.04, kill_tier=3,
        reduce_only=False,
    )
    assert v_t3_inc.allowed is False

    # Tier 3 MUST EXPLICITLY ALLOW reduce_only exits even when underwater past liq_px & past daily loss limit!
    v_t3_red = hl_risk.check_order_risk(
        asset="BTC", target_weight=0.0, cur_signed_qty=1.0,
        entry_px=110.0, mark_px=90.0, liq_px=100.0, sigma_jump=0.02,
        daily_pnl_pct=-0.10, daily_loss_limit_pct=0.04, kill_tier=3,
        cur_weight=0.20, reduce_only=True,
    )
    assert v_t3_red.allowed is True
    assert v_t3_red.clipped_weight == 0.0


# =====================================================================
# [STRUCT-04] & [GAP-02 HL] tid-Idempotent Fills, swing Drain, Flatten & Rails
# =====================================================================


def test_apply_fill_tx_tid_idempotency_blocks_ws_vs_http_double_accounting():
    book = f"t_idem_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
    eng.state = hl_venue.VenueState(
        ts=now,
        assets={"ETH": hl_venue.AssetSpec("ETH", 1, 3, 20.0, 2000.0, 2000.0, 2000.0, 0.0, 0.0, 1e7, 1e8, eligible=True)},
        account=hl_venue.AccountState(wallet="", maker_fee=0.00015, taker_fee=0.00045),
    )
    try:
        # Case 1: WS userFills arrives BEFORE HTTP submit() for the SAME cloid (different tid vs synthetic http:cloid)
        cloid_open = f"0x{uuid.uuid4().hex}"
        r_ws = eng._apply_fill_event(
            fill_id=f"ws-tid-{uuid.uuid4().hex[:8]}",
            cloid=cloid_open, asset="ETH", side=1, filled_qty=0.5, fill_px=2000.0,
            fee_usd=0.45, reduce_only=False, strategy="test", now=now, source="ws_fill",
        )
        assert r_ws["applied"] is True
        assert eng.open_pos["ETH"]["qty"] == pytest.approx(0.5)
        assert eng.fees == pytest.approx(0.45)

        r_http_late = eng._ingest_fill({
            "tid": f"http:{cloid_open}",
            "cloid": cloid_open, "asset": "ETH", "side": 1, "qty": 0.5, "px": 2000.0,
            "fee_usd": 0.45, "reduce_only": False, "fill_ts": now, "source": "http_submit",
        })
        assert r_http_late["applied"] is False and r_http_late["duplicate"] is True
        assert eng.open_pos["ETH"]["qty"] == pytest.approx(0.5)
        assert eng.fees == pytest.approx(0.45)

        # Case 2: HTTP close arrives BEFORE WS userFills for the SAME cloid -> zero double-accounting & zero KeyError!
        cloid_close = f"0x{uuid.uuid4().hex}"
        r_http_close = eng._ingest_fill({
            "tid": f"http:{cloid_close}",
            "cloid": cloid_close, "asset": "ETH", "side": -1, "qty": 0.5, "px": 2100.0,
            "fee_usd": 0.47, "reduce_only": True, "fill_ts": now + timedelta(seconds=5), "source": "http_submit",
        })
        assert r_http_close["applied"] is True and r_http_close["closed"] is True
        assert "ETH" not in eng.open_pos
        cash_after_close = eng.cash
        real_after_close = eng.realized
        fees_after_close = eng.fees

        ws_close_tid = f"ws-close-{uuid.uuid4().hex[:8]}"
        r_ws_late = eng._apply_fill_event(
            fill_id=ws_close_tid,
            cloid=cloid_close, asset="ETH", side=-1, filled_qty=0.5, fill_px=2100.0,
            fee_usd=0.47, reduce_only=True, strategy="close", now=now + timedelta(seconds=5), source="ws_fill",
        )
        assert r_ws_late["applied"] is False and r_ws_late["duplicate"] is True
        assert eng.cash == pytest.approx(cash_after_close)
        assert eng.realized == pytest.approx(real_after_close)
        assert eng.fees == pytest.approx(fees_after_close)

        # Case 3: Duplicate exact tid from REST recovery is strictly ignored
        r_dup = eng._ingest_fill({
            "tid": ws_close_tid, "cloid": cloid_close, "asset": "ETH", "side": -1,
            "qty": 0.5, "px": 2100.0, "fee_usd": 0.47, "reduce_only": True,
            "fill_ts": now + timedelta(seconds=5), "source": "rest_recovery",
        })
        assert r_dup["applied"] is False and r_dup["duplicate"] is True
    finally:
        with transaction() as conn:
            for tbl in ("hl_fills", "hl_positions", "hl_order_intents", "hl_markouts"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book,))


def test_swing_drain_live_fills_applies_recovered_fills_atomically():
    book = f"t_drain_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    t_ms = int(now.timestamp() * 1000)
    eng = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0, track="swing")
    eng.state = hl_venue.VenueState(
        ts=now,
        assets={"SOL": hl_venue.AssetSpec("SOL", 2, 2, 20.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1e7, 1e8, eligible=True)},
        account=hl_venue.AccountState(wallet="", maker_fee=0.00015, taker_fee=0.00045),
    )
    tid1 = f"rec-open-{uuid.uuid4().hex[:8]}"
    tid2 = f"rec-trim-{uuid.uuid4().hex[:8]}"
    fills = [
        {"tid": tid1, "coin": "SOL", "side": "B", "sz": "1.0", "px": "100.0", "fee": "0.045", "time": t_ms, "dir": "Open Long"},
        {"tid": tid2, "coin": "SOL", "side": "A", "sz": "0.4", "px": "110.0", "fee": "0.020", "time": t_ms + 1000, "dir": "Close Long", "reduce_only": True},
    ]
    try:
        n1 = eng._drain_live_fills(fills=fills)
        assert n1 == 2
        assert "SOL" in eng.open_pos
        assert eng.open_pos["SOL"]["qty"] == pytest.approx(0.6)
        assert eng.realized == pytest.approx(4.0)
        assert eng.fees == pytest.approx(0.065)
        assert eng.cash == pytest.approx(1000.0 + 4.0 - 0.065)

        with transaction() as conn:
            n_fills = int(conn.execute("SELECT count(*) AS n FROM hl_fills WHERE book = %s", (book,)).fetchone()["n"])
            p_row = conn.execute("SELECT qty, status FROM hl_positions WHERE book = %s", (book,)).fetchone()
        assert n_fills == 2
        assert p_row["status"] == "open" and float(p_row["qty"]) == pytest.approx(0.6)

        # Replaying same recovered fills MUST be a strict no-op (0 applied)
        n2 = eng._drain_live_fills(fills=fills)
        assert n2 == 0
        assert eng.open_pos["SOL"]["qty"] == pytest.approx(0.6)

        # Atomicity check: an error mid-batch rolls back ALL DB claims & leaves in-memory state untouched!
        tid_ok = f"rec-rb-ok-{uuid.uuid4().hex[:8]}"
        tid_bad = f"rec-rb-bad-{uuid.uuid4().hex[:8]}"
        bad_fills = [
            {"tid": tid_ok, "coin": "SOL", "side": "A", "sz": "0.1", "px": "115.0", "fee": "0.01", "time": t_ms + 2000, "reduce_only": True},
            {"tid": tid_bad, "coin": "SOL", "side": "INVALID_SIDE", "sz": "0.1", "px": "115.0", "fee": "0.01", "time": t_ms + 3000, "reduce_only": True},
        ]
        with pytest.raises(ValueError, match="unrecognized fill side"):
            eng._drain_live_fills(fills=bad_fills)
        assert eng.open_pos["SOL"]["qty"] == pytest.approx(0.6)
        with transaction() as conn:
            rb_row = conn.execute("SELECT 1 FROM hl_fills WHERE tid = %s", (tid_ok,)).fetchone()
        assert rb_row is None, "first fill in failed batch MUST be rolled back atomically with second fill"
    finally:
        with transaction() as conn:
            for tbl in ("hl_fills", "hl_positions", "hl_order_intents", "hl_markouts"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book,))
            conn.execute("DELETE FROM ui_settings WHERE key = %s", (hl_engine._state_key("cursor", book),))


def test_act_flatten_refuses_silent_paper_fallback_when_live_enabled(monkeypatch):
    monkeypatch.setattr(api_hl_v2, "hl_enabled", lambda: True)
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "0x1111111111111111111111111111111111111111")
    monkeypatch.setattr(config, "HL_PRIVATE_KEY", "")  # missing real signer!
    monkeypatch.delenv("HL_VAULT_ADDRESS", raising=False)
    monkeypatch.setattr(api_hl_v2.runtime, "sup", lambda: SimpleNamespace(alive=lambda _n: False))
    monkeypatch.setattr(api_hl_v2, "runs_elsewhere", lambda _n: False)

    # 1. Missing private key while HL_LIVE_ENABLED=True MUST fail loudly (503), NEVER silently run live_mode=False!
    with pytest.raises(ActionError) as ei:
        api_hl_v2.act_flatten({})
    assert ei.value.status == 503
    assert "paper-only" in str(ei.value).lower()

    # 2. Valid credentials, but exchange unreachable -> MUST fail loudly (502)
    monkeypatch.setattr(config, "HL_PRIVATE_KEY", "0x" + "33" * 32)
    monkeypatch.setattr(hl_venue, "sync_venue_state", lambda **_kw: (_ for _ in ()).throw(RuntimeError("exchange timeout")))
    with pytest.raises(ActionError) as ei2:
        api_hl_v2.act_flatten({"book": LIVE_BOOK})
    assert ei2.value.status == 502

    # 3. Valid credentials + reachable live exchange -> executes live cancel_all + reduce_only close from clearinghouseState
    now = datetime.now(timezone.utc)
    fake_state = hl_venue.VenueState(
        ts=now,
        assets={"BTC": hl_venue.AssetSpec("BTC", 0, 3, 20.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1e7, 1e8, eligible=True)},
        account=hl_venue.AccountState(wallet="0x1111111111111111111111111111111111111111", maker_fee=0.00015, taker_fee=0.00045),
    )
    monkeypatch.setattr(hl_venue, "sync_venue_state", lambda **_kw: fake_state)
    submitted_live: list[tuple[hl_router.OrderIntent, bool]] = []
    ch_calls = [0]

    def _fake_ch(self):
        ch_calls[0] += 1
        if ch_calls[0] == 1:
            return {"assetPositions": [{"position": {"coin": "BTC", "szi": "0.5", "positionValue": "50.0", "entryPx": "100.0"}}]}
        return {"assetPositions": []}

    def _fake_cxl_all(self, *, live_broadcast=False, asset_idx_map=None):
        assert live_broadcast is True
        assert asset_idx_map and asset_idx_map.get("BTC") == 0
        return {"cancelled": 2, "errors": []}

    def _fake_submit(self, intent, **kw):
        submitted_live.append((intent, bool(kw.get("live_broadcast"))))
        return {"state": "filled", "cloid": intent.cloid, "oid": 77, "filled_qty": intent.qty, "avg_fill_px": 100.0, "fee_usd": 0.02}

    monkeypatch.setattr(hl_router.OrderRouter, "query_clearinghouse_state", _fake_ch)
    monkeypatch.setattr(hl_router.OrderRouter, "cancel_all_exchange_orders", _fake_cxl_all)
    monkeypatch.setattr(hl_router.OrderRouter, "submit", _fake_submit)
    try:
        out = api_hl_v2.act_flatten({})
        assert out["ok"] is True and out["live"] is True
        assert out["cancelled"] == 2 and out["closed"] == 1
        assert len(submitted_live) == 1
        intent_sent, was_live = submitted_live[0]
        assert was_live is True and intent_sent.reduce_only is True and intent_sent.side == -1 and intent_sent.qty == 0.5
    finally:
        rails.reset_circuit(kill=True, circuit_id=rails.HYPERLIQUID_CIRCUIT)
        with transaction() as conn:
            for tbl in ("hl_fills", "hl_positions", "hl_order_intents", "hl_markouts"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (LIVE_BOOK,))
            conn.execute("DELETE FROM ui_settings WHERE key = 'hl_flatten_request'")


def test_poll_flatten_request_executes_live_clearinghouse_close():
    now = datetime.now(timezone.utc)
    book = f"t_poll_{uuid.uuid4().hex[:6]}"
    sw = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
    sw.live_mode = True
    sw.state = hl_venue.VenueState(
        ts=now,
        assets={"SOL": hl_venue.AssetSpec("SOL", 2, 2, 20.0, 50.0, 50.0, 50.0, 0.0, 0.0, 1e7, 1e8, eligible=True)},
        account=hl_venue.AccountState(wallet="0xabc", maker_fee=0.00015, taker_fee=0.00045),
    )
    called_cancel = [0]
    submitted_red: list[hl_router.OrderIntent] = []
    ch_n = [0]

    def _ch():
        ch_n[0] += 1
        if ch_n[0] == 1:
            return {"assetPositions": [{"position": {"coin": "SOL", "szi": "-2.0", "positionValue": "100.0", "entryPx": "50.0"}}]}
        return {"assetPositions": []}

    sw.router.query_clearinghouse_state = _ch
    sw.router.cancel_all_exchange_orders = lambda live_broadcast=False, asset_idx_map=None: (called_cancel.__setitem__(0, called_cancel[0] + 1), {"cancelled": 1, "errors": []})[1]
    sw.router.submit = lambda intent, **kw: (
        submitted_red.append(intent),
        {"state": "filled", "cloid": intent.cloid, "oid": 99, "filled_qty": intent.qty, "avg_fill_px": 50.0, "fee_usd": 0.02},
    )[1]

    intra = SimpleNamespace(book=f"{book}_in", _resolve_mark_mids=lambda m: dict(m), flatten_all=lambda m, reason="": 0)
    try:
        with transaction() as conn:
            hl_engine._save_ui_json(conn, hl_engine.FLATTEN_REQUEST_KEY, {
                "book": "all", "reason": "operator_flatten", "exchange_flatten": True, "status": "pending",
            })
        n = hl_engine._poll_flatten_request(sw, intra, {"SOL": 50.0})
        assert n == 1 and called_cancel[0] == 1
        assert len(submitted_red) == 1 and submitted_red[0].reduce_only is True and submitted_red[0].side == 1 and submitted_red[0].qty == 2.0
        with transaction() as conn:
            req_after = hl_engine._load_ui_json(conn, hl_engine.FLATTEN_REQUEST_KEY)
        assert req_after["status"] == "done"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM ui_settings WHERE key = %s", (hl_engine.FLATTEN_REQUEST_KEY,))
            for tbl in ("hl_fills", "hl_positions", "hl_order_intents", "hl_markouts"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book,))


def test_engine_safety_rails_cancel_on_pause_tier3_kill_switch_and_schedule_cancel(monkeypatch):
    book = f"t_rails_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
    eng.state = hl_venue.VenueState(
        ts=now,
        assets={"BTC": hl_venue.AssetSpec("BTC", 0, 3, 20.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1e7, 1e8, eligible=True)},
        account=hl_venue.AccountState(wallet="0xabc", maker_fee=0.00015, taker_fee=0.00045),
        schedule_cancel_supported=True,
    )
    eng.ws = hl_ws.HLWebSocketFeed(["BTC"], stale_ms=5000.0)
    eng.ws.connected_hl = False  # WS drop!

    cancels: list[str] = []
    orig_cancel = eng.cancel_all_orders
    eng.cancel_all_orders = lambda *, reason="": (cancels.append(reason), orig_cancel(reason=reason))[1]

    try:
        rails.reset_circuit(kill=True, circuit_id=rails.HYPERLIQUID_CIRCUIT)
        # 1. WS drop -> cancel_all_orders MUST fire!
        eng._portfolio_step(now, {})
        assert len(cancels) >= 1 and cancels[-1] == "ws_drop"

        # 2. Operator pause with healthy WS -> cancel_all_orders MUST fire!
        eng.ws.connected_hl = True
        now_ms = now.timestamp() * 1000.0
        eng.ws.states["BTC"].update_l2([(99.9, 1.0)], [(100.1, 1.0)], now_ms, now_ms, recv_mono_ms=hl_engine.time.monotonic() * 1000.0)
        eng._orders_cancelled_for_pause = False
        with transaction() as conn:
            rails.pause_entries(conn, "test operator pause", circuit_id=rails.HYPERLIQUID_CIRCUIT)
        eng._portfolio_step(now, {"BTC": 100.0})
        assert cancels[-1] == "operator_pause"

        # 3a. Tier-3 daily loss on a SHADOW book must flatten itself WITHOUT tripping live Circuit 5!
        rails.reset_circuit(kill=True, circuit_id=rails.HYPERLIQUID_CIRCUIT)
        eng.live_mode = False
        eng.day_start_eq = 1000.0
        eng.cash = 900.0  # -10% drawdown <= -HL_DAILY_LOSS_PCT
        eng._portfolio_step(now, {"BTC": 100.0})
        assert eng.kill.tier >= 3
        with transaction() as conn:
            c5_shadow = rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT)
        assert c5_shadow.kill_switch is False

        # 3b. Tier-3 daily loss on the LIVE book MUST persistently trip circuit_state.kill_switch on Circuit 5!
        eng.live_mode = True
        eng._portfolio_step(now, {"BTC": 100.0})
        assert eng.kill.tier >= 3
        with transaction() as conn:
            c5 = rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT)
        assert c5.kill_switch is True

        # 4. scheduleCancel TTL <= 300s, refresh <= 60s, and NEVER advances last_schedule_cancel_ts on failure!
        eng.live_mode = True
        monkeypatch.setattr(config, "HL_SCHEDULE_CANCEL_TTL_S", 300)
        seen_leads: list[float] = []
        resp_queue = [{"ok": False, "error": "network timeout"}, {"ok": True}, {"ok": True}]

        def _fake_sc(lead_s=None):
            seen_leads.append(float(lead_s))
            return resp_queue.pop(0)

        eng.router.schedule_cancel = _fake_sc
        assert eng.last_schedule_cancel_ts == 0.0
        assert eng._maybe_refresh_schedule_cancel(1000.0) is False
        assert eng.last_schedule_cancel_ts == 0.0  # MUST NOT advance on failure!
        assert eng.watchdog is not None  # Defense-in-depth LocalCancelWatchdog auto-started!
        assert seen_leads[-1] <= 300.0

        assert eng._maybe_refresh_schedule_cancel(1005.0) is True
        assert eng.last_schedule_cancel_ts == 1005.0
        # Within 60s window -> no refresh yet
        assert eng._maybe_refresh_schedule_cancel(1050.0) is False
        # At >= 60s -> refreshes!
        assert eng._maybe_refresh_schedule_cancel(1065.0) is True
        assert eng.last_schedule_cancel_ts == 1065.0
        assert all(ld <= 300.0 for ld in seen_leads)
    finally:
        if eng.watchdog is not None:
            eng.watchdog.stop()
        rails.reset_circuit(kill=True, circuit_id=rails.HYPERLIQUID_CIRCUIT)
        with transaction() as conn:
            for tbl in ("hl_equity", "hl_drift_events"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book,))
            conn.execute("DELETE FROM ui_settings WHERE key = %s", (hl_engine._state_key("cursor", book),))


def test_hl_alpha_load_verified_artifact_blocks_symlink_and_loads_from_verified_bytes(tmp_path, monkeypatch):
    import hashlib
    import joblib
    from fly_trader.hl import alpha as hl_alpha

    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    real_dir = tmp_path / "models"
    real_dir.mkdir()
    art = real_dir / "ok.joblib"
    payload = {"k": 42}
    joblib.dump(payload, art)
    sha = hashlib.sha256(art.read_bytes()).hexdigest()

    # 1. Valid in-root artifact loads from verified bytes (no path re-open TOCTOU)
    loaded = hl_alpha.load_verified_hl_artifact({"id": 1, "artifact_path": str(art), "sha256": sha}, dict)
    assert loaded == payload

    # 2. Intermediate directory symlink inside BRAIN_DIR MUST be rejected by O_NOFOLLOW traversal
    link_dir = tmp_path / "sym_models"
    link_dir.symlink_to(real_dir)
    via_link = link_dir / "ok.joblib"
    assert hl_alpha.load_verified_hl_artifact({"id": 2, "artifact_path": str(via_link), "sha256": sha}, dict) is None

    # 3. SHA mismatch MUST be rejected
    assert hl_alpha.load_verified_hl_artifact({"id": 3, "artifact_path": str(art), "sha256": "0" * 64}, dict) is None


# =====================================================================
# [CONS-11 public], [CRYPTO-02 hl/fly], [GAP-05 public]
# =====================================================================


def test_rules_engine_7d_epoch_anchored_no_window_drift():
    rng = np.random.default_rng(7)
    # 1000 daily bars (~143 epoch-anchored 7D weeks) so EWM initial-condition decay is negligible (< 1e-6)
    idx_full = pd.date_range("2022-01-01", periods=1000, freq="1D", tz="UTC")
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=len(idx_full))))
    df_full = pd.DataFrame({"BTC": prices}, index=idx_full)

    # 1. Verify 7D bucket boundaries are strictly identical across +1, +2, +3, +4, +5, +6 day window shifts!
    tick_7d = hl_rules._epoch_resample_rule("7D")
    b0 = df_full.resample(tick_7d, label="left", closed="left", origin="epoch").last().dropna(how="all")
    for shift in (1, 2, 3, 4, 5, 6):
        bs = df_full.iloc[shift:].resample(tick_7d, label="left", closed="left", origin="epoch").last().dropna(how="all")
        # Every overlapping complete bucket (skipping only the potentially truncated initial partial bucket) MUST match exactly!
        common = b0.index.intersection(bs.index)[1:]
        assert len(common) >= 130
        assert np.allclose(b0.loc[common, "BTC"], bs.loc[common, "BTC"], atol=1e-12), f"7D bucket boundary drifted on shift={shift}"

    # 2. Verify _htf_rsi10 and _htf_ema_bias stay invariant on sliding live windows with ZERO RuntimeWarnings!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rsi_0 = hl_rules._htf_rsi10(df_full, "7D", df_full.index)
        ema_0 = hl_rules._htf_ema_bias(df_full, "7D", df_full.index, span=10)
        for shift in (1, 2, 3, 4, 5, 6):
            sub = df_full.iloc[shift:]
            rsi_s = hl_rules._htf_rsi10(sub, "7D", sub.index)
            ema_s = hl_rules._htf_ema_bias(sub, "7D", sub.index, span=10)
            tail_idx = df_full.index[-40:]
            assert np.allclose(rsi_0.loc[tail_idx, "BTC"], rsi_s.loc[tail_idx, "BTC"], atol=1e-4), f"7D RSI drifted on shift={shift}"
            assert np.allclose(ema_0.loc[tail_idx, "BTC"], ema_s.loc[tail_idx, "BTC"], atol=1e-9), f"7D EMA drifted on shift={shift}"
    origin_warns = [w for w in caught if "origin" in str(w.message).lower()]
    assert not origin_warns, f"unexpected resample origin RuntimeWarning: {origin_warns}"


def test_intraday_strictly_drops_forming_15m_candle_stub():
    # Build 120 completed 15m bars (= 1800 1m bars) ending cleanly at 2025-02-01T12:00:00Z,
    # PLUS a still-forming 5-minute stub inside [12:00, 12:15) when as_of = 12:05:00Z.
    t_end_complete = pd.Timestamp("2025-02-01T12:00:00Z")
    n_1m_complete = 120 * 15
    t_start = t_end_complete - pd.Timedelta(minutes=n_1m_complete)
    ts_all = pd.date_range(t_start, periods=n_1m_complete + 5, freq="1min", tz="UTC")
    rng = np.random.default_rng(11)
    rows = []
    for asset, base in (("BTC", 50000.0), ("ETH", 3000.0), ("SOL", 150.0)):
        px = base * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=len(ts_all))))
        for i, ts in enumerate(ts_all):
            rows.append({
                "asset": asset, "ts": ts, "open": px[i], "high": px[i] * 1.001,
                "low": px[i] * 0.999, "close": px[i], "vol_usd": 10000.0,
                "buy_vol_usd": 5200.0, "sell_vol_usd": 4800.0,
                "funding_1h": 0.00001, "premium_bps": 1.0,
            })
    df_1m = pd.DataFrame(rows)
    as_of = pd.Timestamp("2025-02-01T12:05:00Z")

    mats = hl_intraday.build_15m_mtf_panel_from_1m(df_1m, as_of=as_of, drop_incomplete=True)
    last_bar_ts = mats["close"].index[-1]
    assert last_bar_ts == pd.Timestamp("2025-02-01T11:45:00Z")
    assert (last_bar_ts + pd.Timedelta("15min")) <= as_of

    # Also verify HLV2IntradayModel.predict_target_weights drops the forming 12:00 stub automatically!
    sc = hl_intraday.RobustZScaler(clip=4.0).fit(np.zeros((10, len(hl_intraday.SIGNAL_NAMES))))
    model = hl_intraday.HLV2IntradayModel(
        assets=["BTC", "ETH", "SOL"],
        model_state={"sc": sc, "coef": np.zeros(len(hl_intraday.SIGNAL_NAMES)), "meta_sc": None, "meta_clf": None, "p_min": 0.5},
        rebal_bars=1,
    )
    model.predict_target_weights(df_1m, as_of=as_of)
    assert model.last_snapshot["bar_ts"] == pd.Timestamp("2025-02-01T11:45:00Z").isoformat()


def test_hl_spot_rejects_partial_1h_finalize_and_recovers_entry_hour_1m_sl(tmp_path, monkeypatch):
    # 1. Partial 1-min and 49-min bars MUST NOT finalize into a 1h BarEvaluation
    hb = mr_1h.HourlyBarState(timeframe="1h", order_usd=165.0)
    h0 = 1_700_000_000_000 // mr_1h.HOUR_MS * mr_1h.HOUR_MS
    hb.update_minute("HYPE/USDC", "@107", h0, open_px=10.0, high_px=10.5, low_px=9.8, close_px=10.2, vol_usd=5000.0, n_trades=12)
    ev1 = hb.finalize_due((h0 + mr_1h.HOUR_MS) / 1000.0 + 5.0)
    assert ev1 == [], "1-minute partial 1h bar MUST be rejected"
    assert hb.dropped_partial_bars == 1

    # 49 distinct minutes -> still below MIN_1H_MINUTE_COVERAGE=50 -> rejected!
    h1 = h0 + mr_1h.HOUR_MS
    for m in range(49):
        hb.update_minute("HYPE/USDC", "@107", h1 + m * 60_000, open_px=10.0, high_px=10.2, low_px=9.9, close_px=10.1, vol_usd=1000.0, n_trades=5)
    ev49 = hb.finalize_due((h1 + mr_1h.HOUR_MS) / 1000.0 + 5.0)
    assert ev49 == [], "49-minute partial 1h bar MUST be rejected"
    assert hb.dropped_partial_bars == 2

    # 50 distinct minutes -> accepted!
    h2 = h1 + mr_1h.HOUR_MS
    for m in range(50):
        hb.update_minute("HYPE/USDC", "@107", h2 + m * 60_000, open_px=10.0, high_px=10.2, low_px=9.9, close_px=10.1, vol_usd=1000.0, n_trades=5)
    ev50 = hb.finalize_due((h2 + mr_1h.HOUR_MS) / 1000.0 + 5.0)
    assert len(ev50) == 1 and ev50[0].pair == "HYPE/USDC"

    # Official exchange-confirmed closed bar -> accepted even without 50 1m bars!
    h3 = h2 + mr_1h.HOUR_MS
    assert hb.push_official_closed_bar("HYPE/USDC", "@107", h3, open_px=10.1, high_px=10.3, low_px=10.0, close_px=10.2, vol_usd=50_000.0, n_trades=200)
    ev_off = hb.finalize_due((h3 + mr_1h.HOUR_MS) / 1000.0 + 5.0)
    assert len(ev_off) == 1 and ev_off[0].close == pytest.approx(10.2)

    # 2. Entry-hour 1m stop-loss recovery across process restart even after the entry hour's 1h bar closed!
    hist_dir = tmp_path / "hl_spot_hist"
    (hist_dir / "1h").mkdir(parents=True)
    (hist_dir / "1m").mkdir(parents=True)
    pair = "HYPE/USDC"
    # Entry occurred at h0 + 5min at entry_px=100.0 with 8% SL (sl_lvl = 92.0)
    opened_ms = h0 + 5 * 60_000
    # 1h parquet has the CLOSED entry hour (ts_ms == h0 < opened_ms, so 1h scan skips it!) and next hour h1 (rebounded to 98!)
    df_1h = pd.DataFrame([
        {"ts_ms": h0, "pair": pair, "hl_coin": "@107", "open": 100.0, "high": 101.0, "low": 88.0, "close": 96.0, "volume": 1000.0, "n_trades": 50},
        {"ts_ms": h1, "pair": pair, "hl_coin": "@107", "open": 96.0, "high": 99.0, "low": 95.0, "close": 98.0, "volume": 1000.0, "n_trades": 50},
    ])
    df_1h.to_parquet(hist_dir / "1h" / f"{safe_pair_name(pair)}.parquet", index=False)

    # 1m parquet: pre-entry minute at h0+2m dipped to 85 (MUST NOT trigger!), post-entry minute at h0+20m breached 90.0 <= 92.0!
    df_1m = pd.DataFrame([
        {"ts_ms": h0 + 2 * 60_000, "pair": pair, "hl_coin": "@107", "open": 100.0, "high": 100.0, "low": 85.0, "close": 99.5, "volume": 10.0, "n_trades": 5},
        {"ts_ms": h0 + 20 * 60_000, "pair": pair, "hl_coin": "@107", "open": 95.0, "high": 95.0, "low": 90.0, "close": 91.5, "volume": 10.0, "n_trades": 5},
    ])
    df_1m.to_parquet(hist_dir / "1m" / f"{safe_pair_name(pair)}.parquet", index=False)

    test_book = f"t_spot_sl_{uuid.uuid4().hex[:6]}"
    monkeypatch.setattr(mr_session, "BOOK", test_book)
    opened_dt = datetime.fromtimestamp(opened_ms / 1000.0, tz=timezone.utc)
    try:
        with transaction() as conn:
            conn.execute(
                """INSERT INTO hl_spot_positions (
                    book, pair, hl_coin, strategy, status, opened_at,
                    entry_px, mark_px, qty, notional_usd, entry_fee_usd, entry_slip_bps, stop_loss_frac, detail
                ) VALUES (%s,%s,'@107','rsi2_mr','open',%s,100.0,100.0,1.0,100.0,0.07,1.0,0.08,'{}'::jsonb)""",
                (test_book, pair, opened_dt),
            )
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert pair in sess.pending_sl_exit, "restart MUST recover entry-hour 1m SL breach after 1h bar closed"
        assert sess.pending_sl_exit[pair] <= 92.0

        # Also verify pre-entry 1m wick alone does NOT trigger false SL!
        df_1m_pre_only = df_1m.iloc[:1].copy()
        df_1m_pre_only.to_parquet(hist_dir / "1m" / f"{safe_pair_name(pair)}.parquet", index=False)
        sess2 = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert pair not in sess2.pending_sl_exit, "pre-entry 1m wick before opened_at MUST NOT trigger SL"
    finally:
        with transaction() as conn:
            for tbl in ("hl_spot_positions", "hl_spot_decisions", "hl_spot_equity"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (test_book,))


def test_hl_fly_load_bootstrap_enforces_brain_dir_and_sha256(tmp_path, monkeypatch):
    brain_dir = tmp_path / "brain"
    outside_dir = tmp_path / "outside"
    (brain_dir / "hl_policies").mkdir(parents=True)
    outside_dir.mkdir(parents=True)
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)

    # Create a tiny valid weights_only checkpoint inside BRAIN_DIR and one outside
    in_path = brain_dir / "hl_policies" / "test_boot.pt"
    out_path = outside_dir / "evil_boot.pt"
    payload = {"state_dict": {"w": torch.tensor([1.0])}, "channels": list(hl_fly.CHANNELS), "timeframe": "1D"}
    model_io.torch_save(payload, in_path)
    model_io.torch_save(payload, out_path)
    in_sha = hashlib.sha256(in_path.read_bytes()).hexdigest()
    out_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    # 1. Missing expected_sha256 -> REJECTED
    with pytest.raises(model_io.UnsafeModel):
        hl_fly.load_bootstrap(in_path)

    # 2. Wrong expected_sha256 -> REJECTED
    with pytest.raises(model_io.UnsafeModel):
        hl_fly.load_bootstrap(in_path, expected_sha256="0" * 64)

    # 3. Outside config.BRAIN_DIR -> REJECTED
    with pytest.raises(model_io.UnsafeModel):
        hl_fly.load_bootstrap(out_path, expected_sha256=out_sha)

    # 4. allow_root attempting to widen outside BRAIN_DIR -> REJECTED
    with pytest.raises(model_io.UnsafeModel):
        hl_fly.load_bootstrap(out_path, expected_sha256=out_sha, allow_root=outside_dir)

    # 5. Symlink inside BRAIN_DIR pointing outside -> REJECTED
    sym_path = brain_dir / "hl_policies" / "link_boot.pt"
    sym_path.symlink_to(out_path)
    with pytest.raises(model_io.UnsafeModel):
        hl_fly.load_bootstrap(sym_path, expected_sha256=out_sha)

    # 6. Verified in-root path with matching sha256 reaches model construction cleanly
    class _FakeNet:
        def __init__(self, g, n_strategies=2, device=None):
            self.loaded = None
        def load_state_dict(self, sd, strict=True):
            self.loaded = sd
        def eval(self):
            return self

    monkeypatch.setattr(hl_fly, "HLFlyNet", _FakeNet)
    m = hl_fly.load_bootstrap(in_path, expected_sha256=in_sha, g=object(), device="cpu")
    assert isinstance(m, hl_fly.HLFlyModel)
    assert m.net.loaded is not None and "w" in m.net.loaded


def test_hansen_spa_rejects_single_column_and_fly_replay_uses_oos_eval_matrix():
    rng = np.random.default_rng(42)
    R_full = rng.normal(0.002, 0.01, size=(60, 5))

    # Passing a single pre-selected (T, 1) column when total_evaluated_candidates > 1 MUST raise ValueError!
    with pytest.raises(ValueError, match="evaluated candidate columns"):
        hl_rules.hansen_spa(R_full[:, :1], total_evaluated_candidates=5)

    with pytest.raises(ValueError, match="evaluated candidate columns"):
        hl_fly_replay.hansen_spa(R_full[:, :2], total_evaluated_candidates=5)

    # Passing a 1D vector MUST raise ValueError
    with pytest.raises(ValueError, match="2D"):
        hl_rules.hansen_spa(R_full[:, 0], total_evaluated_candidates=1)

    # Passing the complete (T_oos, M_all) matrix succeeds cleanly
    p_val = hl_rules.hansen_spa(R_full, total_evaluated_candidates=5)
    assert 0.0 <= p_val <= 1.0

    # Verify fly_replay source computes R_oos strictly from eval_reps (NEVER sel_reps) with full PLASTIC_CONFIGS width
    src = Path(hl_fly_replay.__file__).read_text()
    assert "hansen_spa(R_oos, total_evaluated_candidates=total_evaluated)" in src
    assert "for x in eval_reps" in src
    assert "for x in sel_reps" not in src
