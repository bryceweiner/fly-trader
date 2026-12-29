"""Wave 2 / Track 2C audit remediation regression tests for Hyperliquid v2 (`fly_trader/hl`).

Covers HIGH-20..25, MED-19..24, LOW-03d, and CLEAN-05b (including PoC-05/06/07/15 flip checks).
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import threading
import time
import types
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.brain import plastic
from fly_trader.brain.connectome import Connectome, SubConnectome
from fly_trader.db import schema as db_schema
from fly_trader.db.connection import transaction
from fly_trader.hl import INTRADAY_SHADOW_BOOK, LIVE_BOOK, SHADOW_BOOK
from fly_trader.hl import alpha as hl_alpha
from fly_trader.hl import engine as hl_engine
from fly_trader.hl import ensemble as hl_ens
from fly_trader.hl import features as hl_feat
from fly_trader.hl import fly as hl_fly
from fly_trader.hl import fly_replay as hl_fly_replay
from fly_trader.hl import fly_session as hl_fly_session
from fly_trader.hl import monitor as hl_monitor
from fly_trader.hl import reconciler as hl_recon
from fly_trader.hl import recorder as hl_rec
from fly_trader.hl import risk as hl_risk
from fly_trader.hl import router as hl_router
from fly_trader.hl import rules_engine as hl_rules
from fly_trader.hl import validation as hl_val
from fly_trader.hl import venue as hl_venue
from fly_trader.hl import ws_feed as hl_ws


def _cpu_connectome():
    try:
        return SubConnectome(Connectome.load(device="cpu"), exclude=("VISUAL",))
    except FileNotFoundError:
        # Lightweight deterministic connectome stub so HIGH-25 always executes even without a local connectome .pt artifact.
        pop_ranges = {
            "GRN_SWEET": (0, 4),
            "GRN_BITTER": (4, 8),
            "ORN_FOOD": (8, 12),
            "KC": (12, 24),
            "MBON_APP": (24, 28),
            "MBON_AV": (28, 32),
            "MBON_OTHER": (32, 34),
            "DESCENDING": (34, 40),
        }
        pre_l, post_l, val_l = [], [], []
        for s_i in range(0, 12):
            for k_i in range(12, 24):
                pre_l.append(s_i)
                post_l.append(k_i)
                val_l.append(0.3)
        for m_i in range(24, 34):
            for d_i in range(34, 40):
                pre_l.append(m_i)
                post_l.append(d_i)
                val_l.append(0.25)
        indices = torch.tensor([post_l, pre_l], dtype=torch.long)
        values_raw = torch.tensor(val_l, dtype=torch.float32)
        M_KM = torch.ones((12, 10), dtype=torch.bool)
        W_KM0 = torch.full((12, 10), 0.2, dtype=torch.float32)
        return types.SimpleNamespace(
            N=40,
            device=torch.device("cpu"),
            pop_ranges=pop_ranges,
            indices=indices,
            values_raw=values_raw,
            s=0.5,
            s_km=0.5,
            M_KM=M_KM,
            W_KM0=W_KM0,
            mbon_compartment=None,
            path=None,
        )


# ---------------------------------------------------------------- HIGH-20
def test_high20_schedule_cancel_unlimited_refreshes_and_watchdog_fallback(monkeypatch):
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", True)
    monkeypatch.setattr("fly_trader.netguard.refuse_broadcast", lambda *a, **kw: None)
    monkeypatch.setattr("fly_trader.hl.router.sign_l1_action", lambda *a, **kw: {"r": "0x0", "s": "0x0", "v": 27})

    r = hl_router.OrderRouter(book=LIVE_BOOK, private_key="0x" + "22" * 32)
    assert not hasattr(hl_router, "SCHEDULE_CANCEL_DAILY_LIMIT")

    class _FakeCli:
        def __init__(self, resp):
            self._resp = resp

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            return self._resp

    ok_resp = MagicMock(status_code=200, headers={})
    ok_resp.json.return_value = {"status": "ok"}
    monkeypatch.setattr("fly_trader.hl.router.httpx.Client", lambda **kw: _FakeCli(ok_resp))
    # 25 consecutive deadline refreshes must ALL succeed (HL limits triggered cancels, not pushes).
    for _ in range(25):
        out = r.schedule_cancel(lead_s=60.0)
        assert out["ok"] is True

    # Exchange error response is reported cleanly with ok=False and reason.
    err_resp = MagicMock(status_code=200, headers={})
    err_resp.json.return_value = {"status": "err", "response": "Too many scheduled cancels"}
    monkeypatch.setattr("fly_trader.hl.router.httpx.Client", lambda **kw: _FakeCli(err_resp))
    bad = r.schedule_cancel(lead_s=60.0)
    assert bad["ok"] is False and "Too many" in bad["reason"]

    # Non-200 HTTP response is handled cleanly without crashing.
    http_err = MagicMock(status_code=503, headers={}, text="service unavailable")
    monkeypatch.setattr("fly_trader.hl.router.httpx.Client", lambda **kw: _FakeCli(http_err))
    bad_http = r.schedule_cancel(lead_s=60.0)
    assert bad_http["ok"] is False and "503" in bad_http["reason"]

    # Engine auto-starts LocalCancelWatchdog as defense-in-depth fallback when schedule_cancel fails.
    eng = hl_engine.HyperliquidV2Engine(book=f"t_h20_{uuid.uuid4().hex[:6]}", capital_usd=1000.0)
    eng.live_mode = True
    eng.state = hl_venue.VenueState(
        ts=datetime.now(timezone.utc),
        assets={},
        account=hl_venue.AccountState(wallet="0xabc"),
        schedule_cancel_supported=True,
    )
    eng.router.schedule_cancel = lambda lead_s=None: {"ok": False, "reason": "exchange err"}
    try:
        assert eng.watchdog._thread is None
        assert eng._maybe_refresh_schedule_cancel(1000.0) is False
        assert eng.last_schedule_cancel_ts == 0.0
        assert eng.watchdog._thread is not None and eng.watchdog._thread.is_alive()
    finally:
        eng.watchdog.stop()


# ---------------------------------------------------------------- HIGH-21
def test_high21_shadow_drift_never_pauses_live_circuit5_or_blocks_autoresume():
    with transaction() as conn:
        prev = conn.execute("SELECT * FROM circuit_state WHERE id = %s", (rails.HYPERLIQUID_CIRCUIT,)).fetchone()
        max_ev = int(conn.execute("SELECT COALESCE(max(id), 0) AS m FROM circuit_events").fetchone()["m"])
        max_dr = int(conn.execute("SELECT COALESCE(max(id), 0) AS m FROM hl_drift_events").fetchone()["m"])
        max_rc = int(conn.execute("SELECT COALESCE(max(id), 0) AS m FROM hl_reconcile_events").fetchone()["m"])
    try:
        with transaction() as conn:
            conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (rails.HYPERLIQUID_CIRCUIT,))
            conn.execute(
                "UPDATE circuit_state SET entries_paused = false, kill_switch = false, tripped = false WHERE id = %s",
                (rails.HYPERLIQUID_CIRCUIT,),
            )
            # Shadow books MUST NEVER pause Circuit 5 even on tier >= 2 drift.
            hl_monitor.persist_drift_event(conn, SHADOW_BOOK, "ws_gap", 2, 1.0, 0.0, "shadow ws gap")
            hl_monitor.persist_drift_event(conn, INTRADAY_SHADOW_BOOK, "e_value", 2, 30.0, 20.0, "intraday e_value")
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is False

            # Live book tier-2 drift DOES pause Circuit 5.
            hl_monitor.persist_drift_event(conn, LIVE_BOOK, "ws_gap", 2, 1.0, 0.0, "WebSocket feed degraded or sequence gap")
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is True

            # Subsequent shadow drift & shadow reconcile failure must NOT block Circuit 5 auto-resume.
            hl_monitor.persist_drift_event(conn, SHADOW_BOOK, "e_value", 2, 50.0, 20.0, "shadow e_value")
            conn.execute(
                "INSERT INTO hl_reconcile_events (book, ok, equity_gap_usd, pos_drift, orphan_orders) VALUES (%s, false, 100.0, '{}', 1)",
                (SHADOW_BOOK,),
            )
            assert hl_monitor.maybe_auto_resume_ws_pause(conn) is True
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is False

            # Live reconcile failure AFTER a live ws_gap pause MUST block auto-resume!
            hl_monitor.persist_drift_event(conn, LIVE_BOOK, "ws_gap", 2, 1.0, 0.0, "WebSocket feed degraded or sequence gap")
            conn.execute(
                "INSERT INTO hl_reconcile_events (book, ok, equity_gap_usd, pos_drift, orphan_orders) VALUES (%s, false, 100.0, '{}', 1)",
                (LIVE_BOOK,),
            )
            assert hl_monitor.maybe_auto_resume_ws_pause(conn) is False
            assert rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT).entries_paused is True
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_drift_events WHERE id > %s", (max_dr,))
            conn.execute("DELETE FROM hl_reconcile_events WHERE id > %s", (max_rc,))
            conn.execute("DELETE FROM circuit_events WHERE id > %s", (max_ev,))
            if prev:
                conn.execute(
                    "UPDATE circuit_state SET fail_count=%s, tripped=%s, kill_switch=%s, kill_reason=%s, "
                    "peak_wealth=%s, entries_paused=%s, last_failure_ts=%s WHERE id=%s",
                    (prev["fail_count"], prev["tripped"], prev["kill_switch"], prev["kill_reason"],
                     prev["peak_wealth"], prev["entries_paused"], prev["last_failure_ts"], rails.HYPERLIQUID_CIRCUIT),
                )
            else:
                conn.execute("DELETE FROM circuit_state WHERE id = %s", (rails.HYPERLIQUID_CIRCUIT,))


# ---------------------------------------------------------------- HIGH-22
def test_high22_ws_l2book_recovery_and_superseded_rest_rebuild():
    st = hl_ws.AssetBookState("ETH")
    assert st.update_l2([(3000.0, 2.0)], [(3001.0, 2.0)], 1000.0, 1010.0) is True
    assert not st.degraded

    # 1. Sequence regression degrades book; valid newer uncrossed WS l2Book immediately recovers!
    assert st.update_l2([(3000.0, 2.0)], [(3001.0, 2.0)], 950.0, 1020.0) is False
    assert st.degraded and st.seq_gaps == 1
    st.hl_bbo_last_seq_ms = 999.0
    assert st.update_l2([(3000.5, 3.0)], [(3001.5, 3.0)], 1050.0, 1060.0) is True
    assert st.degraded is False and st.degraded_reason is None and st.hl_bbo_last_seq_ms == 0.0

    # 2. Crossed BBO degrades book; valid newer WS l2Book clears degraded!
    assert st.update_bbo(3005.0, 1.0, 3001.0, 1.0, 1070.0, 1075.0) is False
    assert st.degraded
    assert st.update_l2([(3001.0, 2.0)], [(3002.0, 2.0)], 1100.0, 1105.0) is True
    assert st.degraded is False and st.degraded_reason is None

    # 3. Superseded REST rebuild (ex_ts_ms < hl_last_seq_ms) when book already holds newer valid uncrossed L2 clears degraded!
    st.degraded = True
    st.degraded_reason = "bbo seq regression"
    assert st.update_l2([(3000.0, 1.0)], [(3001.0, 1.0)], 1080.0, 1120.0, is_rest_rebuild=True) is True
    assert st.degraded is False and st.degraded_reason is None
    assert st.bids == [(3001.0, 2.0)] and st.hl_last_seq_ms == 1100.0  # kept newer snapshot!


# ---------------------------------------------------------------- HIGH-23
def test_high23_reconciler_zero_stale_mark_snapshot_and_notional_scaled_tolerance(monkeypatch):
    book = f"t_h23_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    # Gross notional = 0.2 * 50,000 = $10,000 -> 0.002 * 10,000 = $20.0 effective tolerance!
    vs_ok = hl_venue.VenueState(
        ts=now,
        assets={"BTC": hl_venue.AssetSpec("BTC", 0, 5, 40.0, 50000.0, 50000.0, 50000.0, 0.0, 0.0, 1e8, 1e9, eligible=True)},
        account=hl_venue.AccountState(
            wallet="0xabc",
            equity_usd=1015.0,  # $15 drift vs ledger $1000 -> within $20 notional-scaled tol
            positions={"BTC": {"szi": 0.2, "entry_px": 50000.0, "position_value": 10000.0}},
            open_orders=[],
        ),
    )
    vs_bad = hl_venue.VenueState(
        ts=now,
        assets=vs_ok.assets,
        account=hl_venue.AccountState(
            wallet="0xabc",
            equity_usd=1025.0,  # $25 drift > $20 eff_tol -> drift flagged!
            positions={"BTC": {"szi": 0.2, "entry_px": 50000.0, "position_value": 10000.0}},
            open_orders=[],
        ),
    )
    try:
        with transaction() as conn:
            conn.execute(
                "INSERT INTO hl_equity (book, ts, equity_usd, cash_usd) VALUES (%s,%s,1000.0,1000.0)",
                (book, now - timedelta(minutes=1)),
            )
            conn.execute(
                """INSERT INTO hl_positions (
                    book, asset, side, qty, notional_usd, entry_px, mark_px, status, strategy, entry_cloid, opened_at
                ) VALUES (%s,'BTC',1,0.2,10000.0,50000.0,50000.0,'open','test',%s,%s)""",
                (book, f"h23-{uuid.uuid4().hex[:6]}", now),
            )
        r_ok = hl_recon.reconcile_live_account(vs_ok, book=book, equity_tol_usd=5.0, pause_on_drift=False)
        assert r_ok["ok"] is True
        assert r_ok["gross_notional_usd"] == pytest.approx(10000.0)
        assert r_ok["eff_equity_tol_usd"] == pytest.approx(20.0)

        r_bad = hl_recon.reconcile_live_account(vs_bad, book=book, equity_tol_usd=5.0, pause_on_drift=False)
        assert r_bad["ok"] is False and r_bad["equity_gap_usd"] == pytest.approx(25.0)

        # _reconcile_live_now snapshots 0s-stale equity marked at fresh_vs.assets[a].mark_px before reconciling!
        eng = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
        eng.live_mode = True
        eng.cash = 1000.0
        eng.open_pos["BTC"] = {"id": 1, "asset": "BTC", "side": 1, "qty": 0.2, "entry_px": 50000.0, "mark_px": 50000.0}
        eng.state = vs_ok
        # Suppose BTC rallied +$200 ($40 unrealized PnL) since the 45s-stale snapshot!
        fresh_vs = hl_venue.VenueState(
            ts=now,
            assets={"BTC": hl_venue.AssetSpec("BTC", 0, 5, 40.0, 50200.0, 50200.0, 50200.0, 0.0, 0.0, 1e8, 1e9, eligible=True)},
            account=hl_venue.AccountState(
                wallet="0xabc",
                equity_usd=1040.0,  # Exact mark-to-market equity at 50200!
                positions={"BTC": {"szi": 0.2, "entry_px": 50000.0, "position_value": 10040.0}},
                open_orders=[],
            ),
        )
        monkeypatch.setattr(hl_engine, "sync_venue_state", lambda **kw: fresh_vs)
        monkeypatch.setattr(eng, "_drain_live_fills", lambda **kw: 0)
        monkeypatch.setattr(eng, "_sync_live_funding", lambda **kw: 0)
        rec_now = eng._reconcile_live_now(now + timedelta(minutes=1))
        assert rec_now["ok"] is True and rec_now["equity_gap_usd"] == pytest.approx(0.0)
    finally:
        with transaction() as conn:
            for tbl in ("hl_reconcile_events", "hl_positions", "hl_equity"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book,))


# ---------------------------------------------------------------- HIGH-24
def test_high24_durable_funding_dedup_and_startup_equity_seed(monkeypatch):
    db_schema.apply_schema()
    book = f"t_h24_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    try:
        # 1. hl_fundings table exists & durably deduplicates across fresh engine restarts!
        with transaction() as conn:
            has_tbl = conn.execute("SELECT to_regclass('public.hl_fundings') AS t").fetchone()["t"]
            assert has_tbl is not None
            pid = conn.execute(
                """INSERT INTO hl_positions (
                    book, asset, side, qty, notional_usd, entry_px, mark_px, funding_usd, status, strategy, entry_cloid, opened_at
                ) VALUES (%s,'BTC',1,0.1,5000.0,50000.0,50000.0,0.0,'open','test',%s,%s) RETURNING id""",
                (book, f"h24-{uuid.uuid4().hex[:6]}", now),
            ).fetchone()["id"]

        eng1 = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
        eng1.open_pos["BTC"] = {"id": int(pid), "asset": "BTC", "side": 1, "qty": 0.1, "entry_px": 50000.0, "funding_usd": 0.0}
        fkey = f"tx_fund_{uuid.uuid4().hex[:10]}"
        assert eng1._apply_funding_entry(fkey, "BTC", -1.25, now_ms) is True
        assert eng1.funding == pytest.approx(-1.25)
        assert eng1.cash == pytest.approx(998.75)
        assert eng1.open_pos["BTC"]["funding_usd"] == pytest.approx(-1.25)

        # Replay on SAME instance -> no-op
        assert eng1._apply_funding_entry(fkey, "BTC", -1.25, now_ms) is False
        assert eng1.funding == pytest.approx(-1.25)

        # Simulated process restart -> fresh engine instance with empty in-memory state still deduplicates via Postgres!
        eng2 = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
        with transaction() as conn:
            eng2.restore(conn)
        eng2.cash = 998.75
        eng2.funding = -1.25
        assert eng2._apply_funding_entry(fkey, "BTC", -1.25, now_ms) is False
        assert eng2.funding == pytest.approx(-1.25)
        assert eng2.cash == pytest.approx(998.75)
        with transaction() as conn:
            p_fund = float(conn.execute("SELECT funding_usd FROM hl_positions WHERE id = %s", (pid,)).fetchone()["funding_usd"])
        assert p_fund == pytest.approx(-1.25)

        # 2. seed_live_equity_if_empty seeds brand-new live book BEFORE _drain_live_fills/_sync_live_funding
        book_new = f"t_h24_new_{uuid.uuid4().hex[:6]}"
        call_order: list[str] = []
        eng_new = hl_engine.HyperliquidV2Engine(book=book_new, capital_usd=500.0)
        eng_new.live_mode = True
        fake_vs = hl_venue.VenueState(
            ts=now,
            assets={"BTC": hl_venue.AssetSpec("BTC", 0, 5, 40.0, 50000.0, 50000.0, 50000.0, 0.0, 0.0, 1e8, 1e9, eligible=True)},
            account=hl_venue.AccountState(wallet="0xabc", equity_usd=2500.0, withdrawable_usd=2500.0),
        )
        monkeypatch.setattr(hl_engine, "sync_venue_state", lambda **kw: fake_vs)
        monkeypatch.setattr(hl_engine, "persist_universe", lambda *a, **kw: None)
        orig_seed = eng_new.seed_live_equity_if_empty

        def _wrapped_seed(*a, **kw):
            call_order.append("seed")
            return orig_seed(*a, **kw)

        monkeypatch.setattr(eng_new, "seed_live_equity_if_empty", _wrapped_seed)
        monkeypatch.setattr(eng_new, "_drain_live_fills", lambda **kw: (call_order.append("fills"), 0)[1])
        monkeypatch.setattr(eng_new, "_sync_live_funding", lambda **kw: (call_order.append("funding"), 0)[1])

        class _FakeWS:
            def __init__(self, *a, **kw):
                self.states = {}

            def start(self):
                call_order.append("ws_start")

        monkeypatch.setattr(hl_engine, "HLWebSocketFeed", _FakeWS)
        try:
            eng_new._sync_and_start_ws()
            assert call_order[:3] == ["seed", "fills", "funding"]
            assert eng_new.cash == pytest.approx(2500.0)
            assert eng_new.day_start_eq == pytest.approx(2500.0)
            assert eng_new._last_fill_sync_ms > 0 and eng_new._last_funding_sync_ms > 0
            # Second call is a no-op once hl_equity exists
            assert orig_seed(now=now + timedelta(minutes=1)) is False
        finally:
            with transaction() as conn:
                conn.execute("DELETE FROM hl_equity WHERE book = %s", (book_new,))
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_fundings WHERE book = %s", (book,))
            conn.execute("DELETE FROM hl_positions WHERE book = %s", (book,))
            conn.execute("DELETE FROM hl_equity WHERE book = %s", (book,))


# ---------------------------------------------------------------- HIGH-25 (PoC-07 flip + censoring + directional AOC)
def test_high25_fly_live_plastic_parity_directional_aoc_and_censoring(monkeypatch):
    g = _cpu_connectome()
    rng = np.random.default_rng(11)
    ts = pd.date_range("2025-01-01", periods=140 * 6, freq="4h", tz="UTC")
    parts = []
    for a in ("BTC", "ETH"):
        c = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, len(ts))))
        o = np.r_[c[0], c[:-1]]
        parts.append(pd.DataFrame({
            "asset": a, "ts": ts, "open": o,
            "high": np.maximum(o, c) * 1.006, "low": np.minimum(o, c) * 0.994, "close": c,
            "vol_usd": 5e6, "buy_vol_usd": 2.6e6, "sell_vol_usd": 2.4e6, "funding_1h": 1e-5,
        }))
    panel = pd.concat(parts, ignore_index=True)

    monkeypatch.setattr(hl_fly, "graph", lambda: g)
    net = hl_fly.HLFlyNet(g, n_strategies=len(hl_fly.CHANNELS), device="cpu")
    net.eval()
    fm = hl_fly.HLFlyModel(net=net, assets=["BTC", "ETH"], timeframe="1D")

    # Non-zero plasticity matrix D (simulating accumulated PAM/PPL1 synaptic changes)
    D = torch.full((net.n_kc, net.n_mbon), 0.15, dtype=torch.float32)
    decs, _meta = fm.predict_live_decisions(panel, D=D, cost_floor_bps=0.0)
    assert "BTC" in decs and "ETH" in decs

    # Parity check against PlasticBank.predict (exact same u0, k, y_dn, D -> identical net_score!)
    bank = plastic.PlasticBank(
        net, [(0.05, math.inf)], hl_fly.SCALE, nu=1.0, beta_pot=1.0,
        learn=net.learn.numpy(), read=net.read.numpy(),
    )
    bank.D[0].copy_(D)
    for a in ("BTC", "ETH"):
        d = decs[a]
        assert "aoc_long" in d and "aoc_short" in d
        yd = torch.tensor([d["y_dn"]], dtype=torch.float32)
        u0 = torch.as_tensor(d["u0"], dtype=torch.float32).unsqueeze(0)
        k = torch.as_tensor(d["k"], dtype=torch.float32).unsqueeze(0)
        p_bank, _ = bank.predict(yd, u0, k, s=np.array([d["channel_idx"]]))
        assert float(p_bank[0, 0]) == pytest.approx(d["net_score"], abs=1e-3)

    # Right-censoring check in compute_directional_labels: entry on penultimate bar with no SL/TP hit MUST be NaN!
    b = hl_rules.compute_rules_bundle(hl_rules._pivot_ohlcv(panel), timeframe="4h")
    n_t = len(b["idx"])
    # Create a calm tail where SL/TP won't trigger on the final bar (gi == n_t - 1)
    for k_arr in ("o_np", "h_np", "l_np", "c_np"):
        b[k_arr] = b[k_arr].copy()
    last_c = float(b["c_np"][n_t - 2, 0])
    b["o_np"][n_t - 1, 0] = last_c
    b["h_np"][n_t - 1, 0] = last_c * 1.0005
    b["l_np"][n_t - 1, 0] = last_c * 0.9995
    b["c_np"][n_t - 1, 0] = last_c
    ds_tail = {
        "t_idx": np.array([n_t - 2], dtype=np.int64),
        "j_idx": np.array([0], dtype=np.int64),
        "side": np.array([1], dtype=np.int64),
        "sl_frac": np.array([0.05], dtype=np.float32),
        "atr7": np.array([last_c * 0.03], dtype=np.float32),
    }
    lbl = hl_fly.compute_directional_labels(b, ds_tail, use_maker=False)
    assert int(lbl["exit_gi"][0]) == -1
    assert math.isnan(float(lbl["r_net"][0]))
    assert math.isnan(float(lbl["r_norm"][0]))

    # Directional AOC check in engine._evaluate_fly_step: open LONG must NOT add on when only aoc_short=True!
    book = f"t_h25_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
    eng.model = fm
    eng.fly_session = types.SimpleNamespace(
        bank=None,
        record_decisions=lambda *a, **kw: None,
        record_trade_outcome=lambda *a, **kw: None,
    )
    eng.state = hl_venue.VenueState(
        ts=now,
        assets={"BTC": hl_venue.AssetSpec("BTC", 0, 5, 40.0, 110.0, 110.0, 110.0, 0.0, 0.0, 1e8, 1e9, eligible=True)},
        account=hl_venue.AccountState(wallet=""),
    )
    eng.ws = hl_ws.HLWebSocketFeed(["BTC"])
    eng.open_pos["BTC"] = {
        "id": 1, "asset": "BTC", "side": 1, "qty": 1.0, "entry_px": 100.0, "mark_px": 110.0,
        "stop_px": 100.5, "tp_px": 120.0,
        "detail": {"fly_managed": True, "rules_managed": True, "tp1_hit": True, "tp2_hit": False, "aoc_added": False, "orig_qty": 1.0, "atr7": 5.0},
    }
    monkeypatch.setattr(hl_engine, "load_live_4h_panel", lambda *a, **kw: panel)
    monkeypatch.setattr(
        fm,
        "predict_live_decisions",
        lambda *a, **kw: (
            {
                "BTC": {
                    "decision": "NO_GO", "side": 0, "channel": "squeeze_reclaim_trend", "channel_idx": 0,
                    "sweet_score": 0.4, "bitter_score": 0.2, "net_score": 0.1, "threshold": 0.0,
                    "stop_px": 95.0, "tp1_px": 115.0, "tp2_px": 120.0, "atr7": 5.0, "sl_frac": 0.05,
                    "aoc_ok": True, "aoc_long": False, "aoc_short": True,  # ONLY short AOC is true!
                    "long_exit_reasons": [], "short_exit_reasons": [], "trail_long": 101.0, "trail_short": 119.0,
                }
            },
            {"bar_key": 99999, "bar_ts": now.isoformat(), "n_go": 0},
        ),
    )
    submitted: list = []
    monkeypatch.setattr(eng.router, "submit", lambda it, **kw: (submitted.append(it), {"state": "rejected"})[1])
    eng._evaluate_fly_step(now, {"BTC": 110.0}, {"BTC": 110.0}, daily_loss_pct=0.0)
    assert submitted == []  # open long must NOT add on when aoc_long=False even if aoc_short=True & aoc_ok=True!


# ---------------------------------------------------------------- MED-19
def test_med19_source_regime_rel_vol_across_binance_to_hl_seam():
    ts = pd.date_range("2026-01-01", periods=60, freq="4h", tz="UTC")
    px = np.linspace(100.0, 110.0, 60)
    vols = np.concatenate([np.full(50, 100e6), np.full(10, 5e6)])
    vols[55] = 10e6  # 2x breakout on HL regime!
    srcs = ["binance_4h"] * 50 + ["hl_ws_4h"] * 10
    panel = pd.DataFrame({
        "ts": ts, "asset": "BTC", "open": px, "high": px * 1.005, "low": px * 0.995, "close": px,
        "vol_usd": vols, "buy_vol_usd": vols * 0.55, "sell_vol_usd": vols * 0.45,
        "funding_1h": np.zeros(60), "source": srcs,
    })
    mats_full = hl_rules._pivot_ohlcv(panel)
    assert "source" in mats_full
    b_full = hl_rules.compute_rules_bundle(mats_full, timeframe="4h")
    rv = b_full["rel_vol"][:, 0]
    # Without source-regime normalization, bar 52 would be ~0.05 (starving breakouts for 20 days); with fix it is ~1.0!
    assert rv[52] == pytest.approx(1.0, abs=0.05)
    assert rv[55] > 1.5  # 2x HL breakout triggers cleanly!

    # Strictly causal (zero repaint) across the seam
    mats_cut = hl_rules._pivot_ohlcv(panel.iloc[:55].copy())
    b_cut = hl_rules.compute_rules_bundle(mats_cut, timeframe="4h")
    np.testing.assert_allclose(b_full["rel_vol"][:55, 0], b_cut["rel_vol"][:, 0], rtol=1e-9, atol=1e-9, equal_nan=True)


# ---------------------------------------------------------------- MED-20
def test_med20_funding_left_labeled_bar_alignment_and_mean_agg():
    idx = pd.date_range("2026-01-01", periods=6, freq="4h", tz="UTC")
    close = pd.DataFrame({"BTC": np.full(6, 100.0)}, index=idx)
    vol = pd.DataFrame({"BTC": np.full(6, 1e8)}, index=idx)
    w = pd.DataFrame({"BTC": np.full(6, 0.5)}, index=idx)
    # Spike funding ONLY on bar 2 (08:00..12:00) vs ONLY on bar 5 (20:00..24:00, which is AFTER last price close!)
    fr_bar2 = pd.DataFrame({"BTC": [0.0, 0.0, 0.01, 0.0, 0.0, 0.0]}, index=idx)
    fr_bar5 = pd.DataFrame({"BTC": [0.0, 0.0, 0.0, 0.0, 0.0, 0.01]}, index=idx)
    r2 = hl_val.replay_portfolio(close, vol, fr_bar2, w, capital_usd=1000.0, latency_bars=1)
    r5 = hl_val.replay_portfolio(close, vol, fr_bar5, w, capital_usd=1000.0, latency_bars=1)
    # Left-labeled fr[i-1]: bar 2 is settled at step i=3 -> charged; bar 5 is never settled (no step i=6)!
    assert r2.funding_usd < -10.0
    assert r5.funding_usd == pytest.approx(0.0)

    # ensemble._sleeve_net_bar_rets uses fund_np[i - 1]
    W = np.full((6, 1), 0.5)
    rets = np.zeros((6, 1))
    hrs = np.full(6, 4.0)
    out2 = hl_ens._sleeve_net_bar_rets(W, rets, fr_bar2.to_numpy(), hrs)
    out5 = hl_ens._sleeve_net_bar_rets(W, rets, fr_bar5.to_numpy(), hrs)
    assert out2[3] < -0.01  # bar 2 funding charged at step 3!
    assert out5[-1] == pytest.approx(0.0)  # bar 5 funding NOT prematurely charged at step 5!

    # Multi-bar resample aggregates funding_1h & premium_bps by MEAN, not LAST!
    ts_4h = pd.date_range("2026-01-01", periods=6, freq="4h", tz="UTC")
    raw_df = pd.DataFrame({
        "ts": ts_4h, "asset": "BTC", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "vol_usd": 1e6, "buy_vol_usd": 5e5, "sell_vol_usd": 5e5,
        "funding_1h": [0.001, 0.001, 0.001, 0.001, 0.001, 0.007],  # mean=0.002, last=0.007
        "premium_bps": [1.0, 1.0, 1.0, 1.0, 1.0, 7.0],  # mean=2.0, last=7.0
    })
    rs_rec = hl_rec.resample_asset_frame(raw_df, "BTC", resample_rule="1D", drop_incomplete=False)
    assert float(rs_rec["funding_1h"].iloc[0]) == pytest.approx(0.002)
    assert float(rs_rec["premium_bps"].iloc[0]) == pytest.approx(2.0)

    rs_rules = hl_rules.resample_panel_ohlcv(raw_df, "1D")
    assert float(rs_rules["funding"]["BTC"].iloc[0]) == pytest.approx(0.002)
    # Multi-day epoch-direct branch (bar_td > 1D) also uses mean for funding_1h!
    rs_rules_3d = hl_rules.resample_panel_ohlcv(raw_df, "3D")
    assert float(rs_rules_3d["funding"]["BTC"].iloc[0]) == pytest.approx(0.002)

    # alpha.prepare_matrices pivots duplicate (ts, asset) funding_1h & premium_bps by MEAN (not LAST)!
    dup_df = raw_df.copy()
    dup_df["ts"] = pd.Timestamp("2026-01-01T00:00:00Z")
    mats_alpha = hl_alpha.prepare_matrices(dup_df, min_obs=1)
    assert float(mats_alpha["funding"]["BTC"].iloc[0]) == pytest.approx(0.002)
    assert float(mats_alpha["premium"]["BTC"].iloc[0]) == pytest.approx(2.0)


# ---------------------------------------------------------------- MED-21
def test_med21_psr_dsr_clamped_and_rules_global_trial_logging(monkeypatch):
    rng = np.random.default_rng(19)
    rets = rng.normal(0.002, 0.01, 120)
    for n_eff in (1.0, 1.01, 1.05, 1.1, 1.2, 1.5, 2.0, 10.0, 50.0):
        out = hl_val.psr_dsr(rets, n_eff=n_eff, sr_benchmark=0.0)
        assert out["sr_star_per"] >= 0.0, f"negative sr_star for n_eff={n_eff}: {out}"
        assert out["dsr"] <= out["psr"] + 1e-12, f"DSR > PSR for n_eff={n_eff}: {out}"

    # rules_engine.train_and_validate_rules logs post-global deployable/reason & passes full multi-TF R_mat to hansen_spa!
    ts = pd.date_range("2025-01-01", periods=150 * 6, freq="4h", tz="UTC")
    parts = []
    for a, p0 in (("BTC", 50000.0), ("ETH", 3000.0), ("SOL", 150.0)):
        px = p0 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, len(ts))))
        op = np.r_[px[0], px[:-1]]
        parts.append(pd.DataFrame({
            "ts": ts, "asset": a, "open": op,
            "high": np.maximum(op, px) * 1.008, "low": np.minimum(op, px) * 0.992, "close": px,
            "vol_usd": 1e7, "buy_vol_usd": 5e6, "sell_vol_usd": 5e6, "funding_1h": 0.0,
        }))
    panel = pd.concat(parts, ignore_index=True)

    spa_widths: list[int] = []
    orig_spa = hl_rules.hansen_spa

    def _spy_spa(R_mat, **kw):
        spa_widths.append(int(R_mat.shape[1]))
        return orig_spa(R_mat, **kw)

    recorded: list[dict] = []

    def _spy_record_trial(conn, **kw):
        recorded.append(kw)

    class _Ctx:
        def __enter__(self):
            return MagicMock()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(hl_rules, "hansen_spa", _spy_spa)
    monkeypatch.setattr(hl_rules, "record_trial", _spy_record_trial)
    monkeypatch.setattr(hl_rules, "transaction", lambda: _Ctx())

    # Force single-TF candidate to appear deployable while global multi-TF DSR/SPA fails -> record_trial MUST log post-global False!
    orig_eval = hl_rules._evaluate_tf_candidates

    def _patched_eval(*a, **kw):
        out = orig_eval(*a, **kw)
        out["deployable"] = True
        out["reason"] = "single_tf_only_pass"
        return out

    monkeypatch.setattr(hl_rules, "_evaluate_tf_candidates", _patched_eval)
    res = hl_rules.train_and_validate_rules(
        timeframes=("4h", "1D"), holdout_days_htf=15, panel_4h=panel, save_artifact=False, persist_trials=True,
    )
    assert 10 in spa_widths  # 5 candidates * 2 timeframes passed to global Hansen SPA!
    assert res["deployable"] is False
    assert all(not r["promoted"] for r in recorded)
    assert any("global" in r["reason"] for r in recorded)


# ---------------------------------------------------------------- MED-22
def test_med22_router_cancel_precedence_and_unknown_oid_expiry(monkeypatch):
    r_parse = hl_router.OrderRouter(book=LIVE_BOOK)
    # 1. siblingFilledCanceled (even with sz=None) MUST map to "cancelled" with filled_qty=0.0 (never "filled" or fabricated origSz!)
    st_sib = r_parse._parse_order_status(
        {"status": "order", "order": {"status": "siblingFilledCanceled", "order": {"oid": 11, "origSz": "1.5", "sz": None, "limitPx": "100.0"}}},
        1.5, 100.0,
    )
    assert st_sib["state"] == "cancelled"
    assert st_sib["filled_qty"] == 0.0

    # 2. marginCanceled with partial fill MUST map to terminal "cancelled" preserving actual filled_qty (never "partial"!)
    st_mc = r_parse._parse_order_status(
        {"status": "order", "order": {"status": "marginCanceled", "order": {"oid": 12, "origSz": "1.0", "sz": "0.6", "limitPx": "100.0"}}},
        1.0, 100.0,
    )
    assert st_mc["state"] == "cancelled"
    assert st_mc["filled_qty"] == pytest.approx(0.4)

    # 3. Rejected variants map to "rejected"
    st_rej = r_parse._parse_order_status(
        {"status": "order", "order": {"status": "minTradeNtlRejected", "order": {"oid": 13, "origSz": "0.01", "sz": "0.01", "limitPx": "100.0"}}},
        0.01, 100.0,
    )
    assert st_rej["state"] == "rejected"

    # 4. unknownOid expires after 5 minutes to "expired", while fresh < 5m stays open
    now = datetime.now(timezone.utc)
    tag = uuid.uuid4().hex[:8]
    cloid_old = hl_router.make_cloid(f"m22_{tag}", "old", 0, 1000, seq=1)
    cloid_new = hl_router.make_cloid(f"m22_{tag}", "new", 0, 2000, seq=2)
    try:
        with transaction() as conn:
            for cid, ts_c in ((cloid_old, now - timedelta(minutes=6)), (cloid_new, now - timedelta(minutes=1))):
                conn.execute(
                    """INSERT INTO hl_order_intents (
                        cloid, book, run_id, asset, asset_idx, side, qty, limit_px, order_type, tif, reduce_only, state, created_at
                    ) VALUES (%s,%s,'r','BTC',0,1,0.1,50000.0,'limit','Alo',false,'pending',%s)""",
                    (cid, LIVE_BOOK, ts_c),
                )
        router = hl_router.OrderRouter(book=LIVE_BOOK)
        monkeypatch.setattr(router, "query_order_status", lambda c, timeout=8.0: {"status": "unknownOid"})
        reconciled = router.reconcile_pending_intents()
        by_cid = {x["cloid"]: x["state"] for x in reconciled}
        assert by_cid.get(cloid_old) == "expired"
        assert by_cid.get(cloid_new) == "unknown"
        with transaction() as conn:
            s_old = conn.execute("SELECT state FROM hl_order_intents WHERE cloid = %s", (cloid_old,)).fetchone()["state"]
            s_new = conn.execute("SELECT state FROM hl_order_intents WHERE cloid = %s", (cloid_new,)).fetchone()["state"]
        assert s_old == "expired"
        assert s_new == "pending"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_order_intents WHERE cloid IN (%s, %s)", (cloid_old, cloid_new))


# ---------------------------------------------------------------- MED-23
def test_med23_ws_queue_isolation_order_updates_ws_beats_http_reconnect_and_flatten_order(monkeypatch):
    book = f"t_m23_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
    eng.live_mode = True
    eng.state = hl_venue.VenueState(
        ts=now,
        assets={"BTC": hl_venue.AssetSpec("BTC", 0, 5, 40.0, 50000.0, 50000.0, 50000.0, 0.0, 0.0, 1e8, 1e9, eligible=True)},
        account=hl_venue.AccountState(wallet="0xabc", maker_fee=0.00015, taker_fee=0.00045),
    )
    cloid = hl_router.make_cloid("m23", "entry", 0, int(now.timestamp() * 1000), seq=1)
    try:
        with transaction() as conn:
            conn.execute(
                """INSERT INTO hl_order_intents (
                    cloid, book, run_id, asset, asset_idx, side, qty, limit_px, order_type, tif, reduce_only, state
                ) VALUES (%s,%s,'r','BTC',0,1,0.01,50000.0,'limit','Ioc',false,'acked')""",
                (cloid, book),
            )
        # 1. orderUpdates with status="filled" does NOT prematurely write state='filled' with filled_qty=0!
        eng._on_user_event("orderUpdates", {"items": [{"status": "filled", "order": {"cloid": cloid, "oid": 55}}]})
        eng._drain_ws_queues()
        with transaction() as conn:
            row_oi = conn.execute("SELECT state, oid, filled_qty FROM hl_order_intents WHERE cloid = %s", (cloid,)).fetchone()
        assert row_oi["state"] == "acked" and int(row_oi["oid"]) == 55 and float(row_oi["filled_qty"]) == 0.0

        # 2. userFills queues ONLY (zero open_pos / DB mutation on WS callback thread) until _drain_ws_queues() runs!
        eng._on_user_event("userFills", {"fills": [{
            "coin": "BTC", "cloid": cloid, "oid": 55, "tid": "tid_ws_1",
            "side": "B", "sz": "0.01", "px": "50000.0", "fee": "0.225", "time": int(now.timestamp() * 1000),
        }]})
        assert "BTC" not in eng.open_pos  # NOT mutated on WS thread!
        drained = eng._drain_ws_queues()
        assert drained["fills"] == 1 and "BTC" in eng.open_pos
        assert eng.open_pos["BTC"]["qty"] == pytest.approx(0.01)

        # 3. WS-beats-HTTP: subsequent HTTP submit ingest with same cloid patches stop_px/tp_px/detail WITHOUT double-adding qty!
        eng._ingest_fill(
            {
                "tid": "tid_ws_1", "cloid": cloid, "oid": 55, "asset": "BTC",
                "side": 1, "qty": 0.01, "px": 50000.0, "fee_usd": 0.225,
                "reduce_only": False, "fill_ts": now, "source": "http_submit",
            },
            stop_px=48500.0, tp_px=53000.0, strategy="rules_long",
            detail_extra={"rules_managed": True, "tp1_px": 51500.0},
        )
        assert eng.open_pos["BTC"]["qty"] == pytest.approx(0.01)  # NO double count!
        assert eng.open_pos["BTC"]["stop_px"] == pytest.approx(48500.0)
        assert eng.open_pos["BTC"]["tp_px"] == pytest.approx(53000.0)
        assert eng.open_pos["BTC"]["detail"]["rules_managed"] is True

        # 4. restore(conn) must NOT call reconcile_pending_intents inside the DB transaction!
        recon_called = [0]
        monkeypatch.setattr(eng.router, "reconcile_pending_intents", lambda *a, **kw: recon_called.__setitem__(0, recon_called[0] + 1))
        with transaction() as conn:
            eng.restore(conn)
        assert recon_called[0] == 0

        # 5. ws_feed._hl_loop dispatches on_reconnect on a daemon thread, NOT the asyncio event loop thread!
        loop_tid = threading.get_ident()
        cb_tids: list[int] = []
        cb_done = threading.Event()

        def _on_rec():
            cb_tids.append(threading.get_ident())
            cb_done.set()

        feed = hl_ws.HLWebSocketFeed(["BTC"], on_reconnect=_on_rec, idle_reconnect_s=5.0, data_reconnect_s=5.0)
        conns = [0]

        class _FakeWS:
            def __init__(self, idx: int):
                self.idx = idx

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

            async def send(self, _raw: str):
                return None

            async def recv(self) -> str:
                if self.idx == 1:
                    raise RuntimeError("drop first conn")
                feed._stop.set()
                return json.dumps({"channel": "pong"})

        orig_ws_mod = sys.modules.get("websockets")
        sys.modules["websockets"] = types.SimpleNamespace(connect=lambda *a, **kw: (conns.__setitem__(0, conns[0] + 1), _FakeWS(conns[0]))[1])
        try:
            async def _go():
                nonlocal loop_tid
                loop_tid = threading.get_ident()
                await asyncio.wait_for(feed._hl_loop(), timeout=5.0)

            asyncio.run(_go())
            assert cb_done.wait(2.0)
            assert len(cb_tids) == 1 and cb_tids[0] != loop_tid
        finally:
            if orig_ws_mod is not None:
                sys.modules["websockets"] = orig_ws_mod
            else:
                sys.modules.pop("websockets", None)

        # 6. close_all_exchange_positions syncs self.state BEFORE calling cancel_all_orders (and passes asset_idx_map)!
        eng_fl = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
        eng_fl.live_mode = True
        eng_fl.state = None  # Simulate uninitialized state!
        seq_ops: list[str] = []

        def _fake_sync(**kw):
            seq_ops.append("sync_venue_state")
            return eng.state

        def _fake_cxl_all(*, live_broadcast=False, asset_idx_map=None):
            seq_ops.append("cancel_all")
            assert asset_idx_map == {"BTC": 0}
            return {"cancelled": 0, "errors": []}

        monkeypatch.setattr(hl_engine, "sync_venue_state", _fake_sync)
        monkeypatch.setattr(eng_fl.router, "cancel_all_exchange_orders", _fake_cxl_all)
        monkeypatch.setattr(eng_fl.router, "query_clearinghouse_state", lambda: {"assetPositions": []})
        res_fl = eng_fl.close_all_exchange_positions({}, reason="test_order")
        assert res_fl["ok"] is True
        assert seq_ops[:2] == ["sync_venue_state", "cancel_all"]
    finally:
        with transaction() as conn:
            for tbl in ("hl_fills", "hl_positions", "hl_order_intents", "hl_markouts"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book,))


# ---------------------------------------------------------------- MED-24a/b/c/d/e
def test_med24_rules_arrival_quote_risk_caps_fly_session_alpha_skops(tmp_path, monkeypatch):
    # MED-24a: rules_engine defaults use_aoc=False; latency_bars=2 quotes maker limit at c_np[gi - 1]
    assert hl_rules.HLV2RulesModel(assets=["BTC"]).use_aoc is False
    import inspect
    assert inspect.signature(hl_rules.replay_rules_slice).parameters["use_aoc"].default is False
    assert inspect.signature(hl_rules.train_and_validate_rules).parameters["use_aoc"].default is False

    # Construct a controlled 12-bar bundle where signal fires on bar 5, latency=2 -> fills on bar 7.
    # c[5]=100 (signal bar), c[6]=110 (arrival quote!), bar 7 low=105 (touches 110, does NOT touch 100!).
    idx = pd.date_range("2026-01-01", periods=12, freq="4h", tz="UTC")
    c_arr = np.array([100, 100, 100, 100, 100, 100, 110, 112, 113, 114, 115, 116], dtype=float)
    l_arr = np.array([99, 99, 99, 99, 99, 99, 108, 105, 111, 112, 113, 114], dtype=float)
    h_arr = c_arr + 2.0
    o_arr = np.r_[c_arr[0], c_arr[:-1]]
    b_mock = {
        "idx": idx, "cols": ["BTC"], "timeframe": "4h", "meta": hl_rules.TF_META["4h"],
        "o_np": o_arr[:, None], "h_np": h_arr[:, None], "l_np": l_arr[:, None], "c_np": c_arr[:, None],
        "v_np": np.full((12, 1), 1e8), "f_np": np.zeros((12, 1)),
        "rets_np": np.zeros((12, 1)), "valid_np": np.ones((12, 1), dtype=bool),
    }

    def _fake_eval(b, gi, playbooks=hl_rules.ALL_PLAYBOOKS):
        if gi == 5:
            return {"BTC": {
                "side": 1, "score": 1.0, "playbook": "tms_apb_tdi",
                "atr7": 2.0, "stop_px": 96.0, "tp1_px": 102.0, "tp2_px": 104.0,
                "trail_long": 96.0, "trail_short": 120.0,
                "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False,
            }}
        return {"BTC": {
            "side": 0, "score": 0.0, "playbook": None,
            "atr7": 2.0, "stop_px": 96.0, "tp1_px": 102.0, "tp2_px": 104.0,
            "trail_long": 96.0, "trail_short": 120.0,
            "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False,
        }}

    monkeypatch.setattr(hl_rules, "evaluate_bar_decisions", _fake_eval)
    rep_lat2, diag_lat2 = hl_rules.replay_rules_slice(b_mock, 4, 12, use_maker=True, latency_bars=2, capital_usd=1000.0)
    # With arrival quote c[6]=110 and l[7]=105 <= 110, trade MUST fill at 110 (would miss if using stale c[5]=100!)
    assert rep_lat2.n_trades >= 1 and diag_lat2["conservation_err_usd"] < 1e-6

    # MED-24b: clip_weight_with_beta + _reanchor_sl_tp
    w_clip = hl_risk.clip_weight_with_beta(0.25, side=1, cur_beta=0.30, asset_beta=1.0, max_abs_beta=0.35)
    assert w_clip == pytest.approx(0.05)
    assert hl_risk.clip_weight_with_beta(0.25, side=1, cur_beta=0.40, asset_beta=1.0, max_abs_beta=0.35) == 0.0
    # Reducing beta exposure is always allowed
    assert hl_risk.clip_weight_with_beta(0.25, side=-1, cur_beta=0.40, asset_beta=1.0, max_abs_beta=0.35) == pytest.approx(0.25)

    sl_r, tp1_r, tp2_r = hl_engine._reanchor_sl_tp(1, 105.0, atr7=2.0, raw_stop_px=97.0, raw_ref_px=100.0)
    assert sl_r == pytest.approx(102.0)  # sl_dist = clamp(3.0, [3.0, 4.0]) = 3.0 -> 105 - 3 = 102
    assert tp1_r == pytest.approx(107.0) and tp2_r == pytest.approx(109.0)

    # MED-24c: HLFlySession has NO dead `pending` attribute!
    assert "self.pending" not in inspect.getsource(hl_fly_session.HLFlySession)

    # MED-24e: alpha.prepare_matrices keeps late-listed assets causally + .skops round-trip!
    ts_a = pd.date_range("2026-01-01", periods=100, freq="4h", tz="UTC")
    p_btc = pd.DataFrame({
        "ts": ts_a, "asset": "BTC", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "vol_usd": 1e7, "buy_vol_usd": 5e6, "sell_vol_usd": 5e6, "funding_1h": 1e-5, "premium_bps": 0.5,
    })
    p_late = pd.DataFrame({
        "ts": ts_a[70:], "asset": "LATE", "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0,
        "vol_usd": 1e7, "buy_vol_usd": 5e6, "sell_vol_usd": 5e6, "funding_1h": 1e-5, "premium_bps": 0.5,
    })
    mats_a = hl_alpha.prepare_matrices(pd.concat([p_btc, p_late], ignore_index=True))
    assert "LATE" in mats_a["close"].columns  # 30% coverage is NOT dropped full-sample!
    assert bool(mats_a["eligible"]["LATE"].iloc[0]) is False
    assert bool(mats_a["eligible"]["LATE"].iloc[-1]) is True

    # .skops save/load round-trip (no pickle!)
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    rm_orig = hl_rules.HLV2RulesModel(assets=["BTC", "ETH"], timeframe="1D", use_aoc=False)
    sk_path = tmp_path / "rules_test.skops"
    sha = hl_alpha.save_hl_artifact(rm_orig, sk_path)
    loaded = hl_alpha.load_verified_hl_artifact({"id": 99, "artifact_path": str(sk_path), "sha256": sha}, hl_rules.HLV2RulesModel)
    assert isinstance(loaded, hl_rules.HLV2RulesModel)
    assert loaded.assets == ["BTC", "ETH"] and loaded.timeframe == "1D" and loaded.use_aoc is False


# ---------------------------------------------------------------- LOW-03d & CLEAN-05b
def test_low03d_oracle_fallback_strict_resting_fill_and_clean05b_dead_code():
    # LOW-03d: oracle_px fallback when n_cex == 0
    st = hl_ws.AssetBookState("BTC")
    st.oracle_px = 100.0
    div_bps = hl_engine._cex_or_oracle_div_bps(100.5, st, 10000.0)
    assert div_bps == pytest.approx(50.0)  # (100.5 - 100.0) / 100.0 * 1e4 = 50 bps!

    st_no_oracle = hl_ws.AssetBookState("BTC")
    assert hl_engine._cex_or_oracle_div_bps(100.5, st_no_oracle, 10000.0) == pytest.approx(0.0)

    # LOW-03d: fill_shadow_resting requires strict < / > (exact touch mid == limit_px MUST NOT fill!)
    r = hl_router.OrderRouter(book=SHADOW_BOOK)
    r._wal_insert = lambda _i: {"state": "pending"}
    r._wal_update = lambda *_a, **_kw: None
    it = hl_router.OrderIntent(
        book=SHADOW_BOOK, run_id="l03", asset="BTC", asset_idx=0, sz_decimals=5,
        side=1, qty=0.2, limit_px=100.0, tif="Alo", reduce_only=False, strategy="t", signal_ts_ms=1000, seq=1,
    )
    assert r.submit(it, best_bid=100.1, best_ask=100.2, live_broadcast=False)["state"] == "acked"
    assert r.fill_shadow_resting({"BTC": 100.0}) == []  # exact touch does NOT fill!
    fills = r.fill_shadow_resting({"BTC": 99.99})       # strictly below fills!
    assert len(fills) == 1

    # CLEAN-05b: dead helpers & retired intraday path removed
    assert not hasattr(hl_risk, "almgren_chriss_schedule")
    assert not hasattr(hl_risk, "avellaneda_stoikov_quote")
    assert not hasattr(hl_router.OrderRouter, "execute_pair_atomic")
    assert not hasattr(hl_venue, "breakeven_days")
    assert not hasattr(hl_val, "diebold_mariano")
    for fn_name in ("build_dollar_bars", "compute_multi_level_ofi", "refresh_time_align", "hayashi_yoshida_corr"):
        assert not hasattr(hl_feat, fn_name)
    assert not hasattr(hl_engine.HyperliquidV2Engine, "_mark_sync_handled_cloid")
    assert not hasattr(hl_engine.HyperliquidV2Engine, "_evaluate_intraday_step")
    import inspect
    assert "static_33" in inspect.getsource(hl_ens.train_and_validate_ensemble)
    assert "1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0" in inspect.getsource(hl_ens.train_and_validate_ensemble)


def test_med23_partial_fills_and_med24b_rules_step_caps_and_reanchor(monkeypatch):
    book = f"t_m24b_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=book, capital_usd=1000.0)
    eng.live_mode = False
    rm = hl_rules.HLV2RulesModel(
        assets=["BTC", "ETH"], timeframe="4h", use_aoc=False, use_maker=False,
        kelly_frac=0.50, max_asset_w=0.12, max_gross_lev=0.20, max_abs_beta=0.10, cvar_99_limit=0.05,
    )
    eng.model = rm
    eng.state = hl_venue.VenueState(
        ts=now,
        assets={
            "BTC": hl_venue.AssetSpec("BTC", 0, 4, 20.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1e8, 1e9, eligible=True),
            "ETH": hl_venue.AssetSpec("ETH", 1, 4, 20.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1e8, 1e9, eligible=True),
        },
        account=hl_venue.AccountState(wallet="", maker_fee=0.00015, taker_fee=0.00045),
    )
    eng.ws = hl_ws.HLWebSocketFeed(["BTC", "ETH"])
    # Build tiny synthetic panel for _panel_cov_and_betas
    ts = pd.date_range("2026-01-01", periods=60, freq="4h", tz="UTC")
    rng = np.random.default_rng(3)
    p_btc = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(ts))))
    p_eth = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(ts))))
    panel = pd.concat([
        pd.DataFrame({"ts": ts, "asset": "BTC", "open": p_btc, "high": p_btc * 1.01, "low": p_btc * 0.99, "close": p_btc, "vol_usd": 1e7, "buy_vol_usd": 5e6, "sell_vol_usd": 5e6, "funding_1h": 0.0}),
        pd.DataFrame({"ts": ts, "asset": "ETH", "open": p_eth, "high": p_eth * 1.01, "low": p_eth * 0.99, "close": p_eth, "vol_usd": 1e7, "buy_vol_usd": 5e6, "sell_vol_usd": 5e6, "funding_1h": 0.0}),
    ], ignore_index=True)

    monkeypatch.setattr(hl_engine, "load_live_4h_panel", lambda *a, **kw: panel)
    monkeypatch.setattr(
        rm,
        "predict_live_decisions",
        lambda *a, **kw: (
            {
                "BTC": {
                    "decision": "GO_LONG", "side": 1, "score": 1.0, "playbook": "tms_apb_tdi",
                    "entry_reasons": ["test"], "atr7": 2.0, "stop_px": 96.0, "tp1_px": 102.0, "tp2_px": 104.0,
                    "trail_long": 96.0, "trail_short": 120.0, "long_exit_reasons": [], "short_exit_reasons": [],
                    "aoc_long": False, "aoc_short": False,
                },
            },
            {"bar_key": 77777, "bar_ts": now.isoformat(), "n_go": 1},
        ),
    )

    submitted_qtys: list[float] = []

    def _fake_partial_submit(intent, **kw):
        submitted_qtys.append(intent.qty)
        # Return PARTIAL fill at 105.0 (slipped +5 from 100.0 mid!) -> must ingest partial qty AND re-anchor SL/TP!
        f_q = round(intent.qty * 0.5, 4)
        return {
            "ok": True, "state": "partial", "cloid": intent.resolve_cloid(), "oid": 88,
            "filled_qty": f_q, "avg_fill_px": 105.0, "fee_usd": f_q * 105.0 * 0.00045,
        }

    monkeypatch.setattr(eng.router, "submit", _fake_partial_submit)
    try:
        eng._evaluate_rules_step(now, {"BTC": 100.0, "ETH": 100.0}, {"BTC": 100.0, "ETH": 100.0}, daily_loss_pct=0.0)
        assert len(submitted_qtys) == 1
        # Weight capped by model.max_abs_beta=0.10 (<= model.max_asset_w=0.12) -> notional <= $100 -> qty <= 1.0!
        assert submitted_qtys[0] <= 1.0 + 1e-4
        assert "BTC" in eng.open_pos
        pos = eng.open_pos["BTC"]
        # Partial fill ingested cleanly
        assert pos["qty"] == pytest.approx(round(submitted_qtys[0] * 0.5, 4))
        # SL/TP re-anchored to actual fill_px=105.0 (not stale 100.0 signal bar!)
        assert pos["entry_px"] == pytest.approx(105.0)
        assert pos["stop_px"] == pytest.approx(101.0)  # sl_dist = clamp(100-96=4.0, [3.0, 4.0]) = 4.0 -> 105 - 4 = 101
        assert pos["detail"]["tp1_px"] == pytest.approx(107.0)
        assert pos["detail"]["tp2_px"] == pytest.approx(109.0)
    finally:
        with transaction() as conn:
            for tbl in ("hl_fills", "hl_positions", "hl_order_intents", "hl_markouts"):
                conn.execute(f"DELETE FROM {tbl} WHERE book = %s", (book,))


def test_med24e_alpha_prior_haircut_consistency_and_oof_meta(monkeypatch):
    rng = np.random.default_rng(42)
    T, N, K = 200, 4, len(hl_alpha.SIGNAL_NAMES)
    idx = pd.date_range("2026-01-01", periods=T, freq="15min", tz="UTC")
    cols = ["BTC", "ETH", "SOL", "ARB"]
    close = pd.DataFrame(
        {a: 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, T))) for a in cols},
        index=idx,
    )
    stacked = rng.normal(0.0, 1.0, (T, N, K))
    sc = hl_feat.RobustZScaler(clip=4.0).fit(stacked.reshape(-1, K))
    coef = np.zeros(K, dtype=np.float64)
    coef[0] = 0.004
    seen_mu_col: list[np.ndarray] = []
    orig_oof = hl_alpha._oof_meta_p_min

    def _spy_oof(ctx_m, y_m, **kw):
        seen_mu_col.append(ctx_m[:, -1].copy())
        return orig_oof(ctx_m, y_m, **kw)

    monkeypatch.setattr(hl_alpha, "_oof_meta_p_min", _spy_oof)
    meta_1, p_min_1 = hl_alpha._fit_fold_meta_model(
        close, stacked, np.arange(0, 150), sc, coef, 0.0, horizon_bars=8, haircut=hl_alpha.PRIOR_HAIRCUT,
    )
    meta_2, _ = hl_alpha._fit_fold_meta_model(
        close, stacked, np.arange(0, 150), sc, coef, 0.0, horizon_bars=8, haircut=1.0,
    )
    assert meta_1 is not None and 0.50 <= p_min_1 <= 0.65
    assert len(seen_mu_col) == 2
    # Last feature column scales linearly by PRIOR_HAIRCUT (matching _build_target_weights inference scaling!)
    np.testing.assert_allclose(seen_mu_col[0], seen_mu_col[1] * hl_alpha.PRIOR_HAIRCUT, rtol=1e-9, atol=1e-12)
    # OOF scoring on unseen rows [150:200] produces valid weights
    W_oof = hl_alpha._build_target_weights(
        stacked[150:], idx[150:], pd.Index(cols), np.zeros((50, N)),
        coef, 0.0, sc, meta_model=meta_1, p_min=p_min_1,
    )
    assert W_oof.shape == (50, N) and np.all(np.isfinite(W_oof.to_numpy()))
