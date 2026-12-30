"""Hermetic offline regression tests for Wave 2 Track P2-B (Public Hyperliquid Core).

Covers every public P2-B finding:
  CRIT-01, CRIT-02, HIGH-06, HIGH-07, HIGH-08, HIGH-09, HIGH-10, HIGH-15, HIGH-16,
  HIGH-18, HIGH-26, HIGH-30 (engine hook), MED-05, MED-07, MED-08, MED-09, MED-12,
  MED-13, LOW-02, CLEAN-02, CLEAN-03, CLEAN-04.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.brain.plastic import PlasticBank, Tags
from fly_trader.hl import LIVE_BOOK, SHADOW_BOOK
from fly_trader.hl import alpha as hl_alpha
from fly_trader.hl import engine as hl_engine
from fly_trader.hl import ensemble as hl_ensemble
from fly_trader.hl import fly as hl_fly
from fly_trader.hl import fly_replay as hl_fly_replay
from fly_trader.hl import fly_session as hl_fly_session
from fly_trader.hl import reconciler as hl_reconciler
from fly_trader.hl import recorder as hl_recorder
from fly_trader.hl import risk as hl_risk
from fly_trader.hl import router as hl_router
from fly_trader.hl import rules_engine as hl_rules
from fly_trader.hl import validation as hl_val
from fly_trader.hl import venue as hl_venue
from fly_trader.hl.ws_feed import AssetBookState
from fly_trader.train import model_io


class _FakeResult:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _InMemoryHLDB:
    """Deterministic hermetic in-memory store for HL tables (zero Postgres, zero network)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.intents: dict[str, dict] = {}
        self.fills: list[dict] = []
        self.fills_by_tid: dict[str, dict] = {}
        self.positions: dict[int, dict] = {}
        self.next_pos_id = 1
        self.fundings: dict[str, dict] = {}
        self.ui_settings: dict[str, str] = {}
        self.equity: list[dict] = []
        self.drift_events: list[dict] = []

    @contextmanager
    def transaction(self):
        with self.lock:
            yield self

    def execute(self, sql: str, params=()):
        s = " ".join(sql.strip().split())
        su = s.upper()
        if su.startswith("SELECT PG_ADVISORY"):
            return _FakeResult([{"ok": True}])
        if "INSERT INTO HL_ORDER_INTENTS" in su:
            cloid, book, run_id, asset, asset_idx, side, qty, limit_px, reduce_only, tif, exp_cost, exp_edge, strategy, sig_dt = params
            if cloid not in self.intents:
                self.intents[cloid] = {
                    "cloid": cloid, "book": book, "run_id": run_id, "asset": asset,
                    "asset_idx": asset_idx, "side": side, "qty": qty, "limit_px": limit_px,
                    "tif": tif, "reduce_only": reduce_only, "strategy": strategy,
                    "signal_ts": sig_dt, "state": "pending", "oid": None,
                    "filled_qty": 0.0, "avg_fill_px": None, "fee_usd": 0.0, "error": None,
                    "sent_at": None, "acked_at": None, "created_at": datetime.now(timezone.utc),
                    "detail": {},
                }
            return _FakeResult([dict(self.intents[cloid])])
        if su.startswith("SELECT * FROM HL_ORDER_INTENTS WHERE CLOID ="):
            row = self.intents.get(params[0])
            return _FakeResult([dict(row)] if row else [])
        if su.startswith("SELECT QTY, STATE FROM HL_ORDER_INTENTS WHERE CLOID ="):
            row = self.intents.get(params[0])
            return _FakeResult([dict(row)] if row else [])
        if su.startswith("SELECT REDUCE_ONLY, STRATEGY FROM HL_ORDER_INTENTS WHERE CLOID ="):
            row = self.intents.get(params[0])
            return _FakeResult([dict(row)] if row else [])
        if su.startswith("UPDATE HL_ORDER_INTENTS SET "):
            cloid = params[-1]
            row = self.intents.get(cloid)
            if row is not None:
                if "COALESCE(" in su:
                    new_st, tot_q, vwap_px, tot_f, oid, fill_ts, _ = params
                    row["state"] = new_st
                    row["filled_qty"] = tot_q
                    row["avg_fill_px"] = vwap_px
                    row["fee_usd"] = tot_f
                    if oid is not None:
                        row["oid"] = oid
                    if row.get("acked_at") is None:
                        row["acked_at"] = fill_ts
                else:
                    set_part = s[s.upper().index("SET ") + 4 : s.upper().index(" WHERE ")]
                    cols = [c.strip().split("=")[0].strip() for c in set_part.split(",")]
                    pi = 0
                    for c in cols:
                        if c == "updated_at":
                            continue
                        row[c] = params[pi]
                        pi += 1
            return _FakeResult([])
        if "SELECT TID, QTY, SOURCE, RAW FROM HL_FILLS WHERE BOOK =" in su:
            book, cloid = params
            return _FakeResult([dict(f) for f in self.fills if f["book"] == book and f["cloid"] == cloid])
        if "SELECT COALESCE(SUM(QTY), 0) AS Q" in su and "FROM HL_FILLS" in su:
            book, cloid = params
            rows = [f for f in self.fills if f["book"] == book and f["cloid"] == cloid and not str(f["source"]).endswith("_reconciled")]
            return _FakeResult([{"q": sum(f["qty"] for f in rows), "ntl": sum(f["qty"] * f["px"] for f in rows), "f": sum(f["fee_usd"] for f in rows)}])
        if "INSERT INTO HL_FILLS" in su:
            tid, book, cloid, oid, asset, side, qty, px, fee_usd, closed_pnl, fill_ts, source, raw = params
            if tid in self.fills_by_tid:
                return _FakeResult([])
            rec = {
                "tid": tid, "book": book, "cloid": cloid, "oid": oid, "asset": asset,
                "side": side, "qty": qty, "px": px, "fee_usd": fee_usd,
                "closed_pnl": closed_pnl, "fill_ts": fill_ts, "source": source, "raw": raw,
            }
            self.fills.append(rec)
            self.fills_by_tid[tid] = rec
            return _FakeResult([{"tid": tid}])
        if "SELECT * FROM HL_POSITIONS WHERE BOOK = %S AND ASSET = %S AND STATUS = 'OPEN'" in su:
            book, asset = params
            matches = [dict(p) for p in self.positions.values() if p["book"] == book and p["asset"] == asset and p["status"] == "open"]
            matches.sort(key=lambda r: r["id"], reverse=True)
            return _FakeResult(matches[:1])
        if "SELECT * FROM HL_POSITIONS WHERE BOOK = %S AND STATUS = 'OPEN'" in su:
            book = params[0]
            matches = [dict(p) for p in self.positions.values() if p["book"] == book and p["status"] == "open"]
            return _FakeResult(matches)
        if "INSERT INTO HL_POSITIONS" in su:
            pid = self.next_pos_id
            self.next_pos_id += 1
            book, asset, side, qty, notional, entry_px, mark_px, stop_px, tp_px, fee_usd, strat, entry_cloid, opened_at, due_at, det = params
            self.positions[pid] = {
                "id": pid, "book": book, "asset": asset, "side": side, "qty": qty,
                "notional_usd": notional, "entry_px": entry_px, "mark_px": mark_px,
                "stop_px": stop_px, "tp_px": tp_px, "fee_usd": fee_usd,
                "funding_usd": 0.0, "realized_usd": 0.0, "status": "open",
                "strategy": strat, "entry_cloid": entry_cloid, "opened_at": opened_at,
                "due_at": due_at, "detail": json.loads(det) if isinstance(det, str) else det,
            }
            return _FakeResult([{"id": pid}])
        if "UPDATE HL_POSITIONS SET STATUS='CLOSED'" in su:
            px, mark_px, total_fee, lifetime_fund, net_lifetime, reason, cloid, closed_at, det, pid = params
            p = self.positions[pid]
            p.update({
                "status": "closed", "qty": 0.0, "exit_px": px, "mark_px": mark_px,
                "fee_usd": total_fee, "funding_usd": lifetime_fund, "realized_usd": net_lifetime,
                "exit_reason": reason, "exit_cloid": cloid, "closed_at": closed_at,
                "detail": json.loads(det) if isinstance(det, str) else det,
            })
            return _FakeResult([])
        if "UPDATE HL_POSITIONS SET QTY=%S, ENTRY_PX=%S" in su:
            qty, entry_px, ntl, mark_px, stop_px, fee_usd, det, pid = params
            p = self.positions[pid]
            p.update({"qty": qty, "entry_px": entry_px, "notional_usd": ntl, "mark_px": mark_px, "stop_px": stop_px, "fee_usd": fee_usd, "detail": json.loads(det) if isinstance(det, str) else det})
            return _FakeResult([])
        if "UPDATE HL_POSITIONS SET FUNDING_USD = FUNDING_USD + %S WHERE ID = %S" in su:
            delta, pid = params
            p = self.positions[pid]
            p["funding_usd"] = float(p.get("funding_usd") or 0.0) + float(delta)
            return _FakeResult([{"funding_usd": p["funding_usd"]}])
        if "UPDATE HL_POSITIONS SET MARK_PX = %S WHERE ID = %S" in su:
            mk, pid = params
            self.positions[pid]["mark_px"] = mk
            return _FakeResult([])
        if "INSERT INTO HL_FUNDINGS" in su:
            key, book, asset, usdc, f_ts = params
            if key in self.fundings:
                return _FakeResult([])
            self.fundings[key] = {"funding_key": key, "book": book, "asset": asset, "usdc_delta": usdc, "funding_ts": f_ts}
            return _FakeResult([{"funding_key": key}])
        if "SELECT TS, EQUITY_USD" in su and "FROM HL_EQUITY" in su:
            book = params[0]
            rows = [r for r in self.equity if r["book"] == book]
            rows.sort(key=lambda r: r["ts"], reverse=True)
            return _FakeResult(rows[:1])
        if "SELECT EQUITY_USD FROM HL_EQUITY WHERE BOOK = %S AND TS >= %S" in su:
            book, anchor = params
            rows = [r for r in self.equity if r["book"] == book and r["ts"] >= anchor]
            rows.sort(key=lambda r: r["ts"])
            return _FakeResult(rows[:1])
        if "INSERT INTO HL_EQUITY" in su:
            self.equity.append({"book": params[0], "ts": params[1], "equity_usd": params[2], "cash_usd": params[3], "unrealized_usd": params[4], "realized_usd": params[5], "fee_usd": params[6], "funding_usd": params[7], "kill_tier": params[12], "net_beta": params[9], "cvar_99_usd": params[10]})
            return _FakeResult([])
        if "INSERT INTO HL_DRIFT_EVENTS" in su:
            self.drift_events.append(params)
            return _FakeResult([])
        if "SELECT VALUE FROM UI_SETTINGS WHERE KEY = %S" in su:
            val = self.ui_settings.get(params[0])
            return _FakeResult([{"value": val}] if val is not None else [])
        if "INSERT INTO UI_SETTINGS" in su:
            self.ui_settings[params[0]] = params[1]
            return _FakeResult([])
        return _FakeResult([])


def _patch_db(monkeypatch, db: _InMemoryHLDB):
    monkeypatch.setattr(hl_router, "transaction", db.transaction)
    monkeypatch.setattr(hl_engine, "transaction", db.transaction)


def _make_state(now: datetime, positions: dict | None = None) -> hl_venue.VenueState:
    return hl_venue.VenueState(
        ts=now,
        assets={
            "BTC": hl_venue.AssetSpec("BTC", 0, 3, 20.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1e7, 1e8, eligible=True),
            "ETH": hl_venue.AssetSpec("ETH", 1, 3, 20.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1e7, 1e8, eligible=True),
        },
        account=hl_venue.AccountState(
            wallet="0x1111111111111111111111111111111111111111",
            equity_usd=1000.0,
            maker_fee=0.00015,
            taker_fee=0.00045,
            positions=positions or {},
        ),
    )


def _ok_book(sym: str, px: float) -> AssetBookState:
    st = AssetBookState(sym)
    st.update_l2([(px * 0.9999, 1000.0)], [(px * 1.0001, 1000.0)], time.time() * 1000.0, time.monotonic() * 1000.0)
    return st


class _TinyGraph:
    def __init__(self):
        self.device = torch.device("cpu")
        self.pop_ranges = {
            "GRN_SWEET": (0, 8), "GRN_BITTER": (8, 16),
            "ORN_FOOD": (16, 20), "ORN_DANGER": (20, 24),
            "MECH_JO": (24, 28), "THERMO_WARM": (28, 32), "THERMO_COOL": (32, 36),
            "KC": (36, 56), "MBON_APP": (56, 62), "MBON_AV": (62, 68),
            "MBON_OTHER": (68, 70), "DESCENDING": (70, 78),
        }
        self.N = 78
        pre, post, vals = [], [], []
        rng = np.random.default_rng(1)
        for s in range(0, 36):
            for k in range(36, 56):
                pre.append(s); post.append(k); vals.append(float(rng.normal(0.5, 0.2)))
        for m in range(56, 70):
            for d in range(70, 78):
                pre.append(m); post.append(d); vals.append(float(rng.normal(0.5, 0.2)))
        self.indices = torch.tensor([post, pre], dtype=torch.long)
        self.values_raw = torch.tensor(vals, dtype=torch.float32)
        self.s = 0.05
        self.spectral_radius_raw = 20.0
        self.M_KM = torch.ones(20, 14, dtype=torch.bool)
        self.W_KM0 = torch.full((20, 14), 0.1, dtype=torch.float32)
        self.s_km = 0.1
        self.mbon_compartment = np.array([i % 4 for i in range(14)], dtype=int)


# ------------------------------------------------------------------ CRIT-01 & HIGH-30
def test_hl_live_toggle_never_shadows(monkeypatch):
    import fly_trader.netguard as ng

    db = _InMemoryHLDB()
    _patch_db(monkeypatch, db)
    monkeypatch.setattr(ng, "refuse_broadcast", lambda *_a, **_kw: None)
    monkeypatch.setattr(hl_router, "sign_l1_action", lambda *a, **kw: {"r": "0x1", "s": "0x2", "v": 27})

    http_calls: list[dict] = []

    class _FakeResp:
        headers: dict = {}
        status_code: int = 200
        def __init__(self, body): self._body = body
        def raise_for_status(self): pass
        def json(self): return self._body

    class _FakeCli:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, json=None):
            http_calls.append({"url": url, "body": dict(json or {})})
            if url.endswith("/info") and (json or {}).get("type") == "openOrders":
                return _FakeResp([{"coin": "BTC", "oid": 999}])
            act = (json or {}).get("action") or {}
            if act.get("type") == "order":
                return _FakeResp({"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "1.0", "avgPx": "99.5", "oid": 42, "tid": 777}}]}}})
            return _FakeResp({"status": "ok", "response": {"data": {"statuses": ["success"]}}})

    monkeypatch.setattr(hl_router.httpx, "Client", _FakeCli)
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "0x" + "11" * 20)
    monkeypatch.setattr(config, "HL_PRIVATE_KEY", "0x" + "22" * 32)
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", False)

    router = hl_router.OrderRouter(
        book=LIVE_BOOK, wallet=config.HL_WALLET_ADDRESS, private_key=config.HL_PRIVATE_KEY, persist_nonce=False,
    )
    cloid_rest = "0x" + "aa" * 16
    router._resting[cloid_rest] = {
        "asset": "BTC", "asset_idx": 0, "side": 1, "px": 99.0, "qty": 1.0,
        "filled_qty": 0.0, "reduce_only": False, "strategy": "swing", "ts": time.monotonic(),
    }

    # 1) Risk-increasing entry rejected with HL_LIVE_ENABLED=False (0 HTTP calls, NEVER shadow=True!)
    intent_open = hl_router.OrderIntent(
        book=LIVE_BOOK, run_id="r1", asset="BTC", asset_idx=0, sz_decimals=3,
        side=1, qty=1.0, limit_px=100.0, tif="Ioc", reduce_only=False,
        strategy="entry", signal_ts_ms=1_750_000_000_000, seq=1,
    )
    r_open = router.submit(intent_open, best_bid=99.9, best_ask=100.1, live_broadcast=True)
    assert r_open["ok"] is False and r_open["state"] == "rejected"
    assert r_open["reason"] == "HL_LIVE_ENABLED=False"
    assert "shadow" not in r_open and len(http_calls) == 0

    # 2) live_broadcast=False on LIVE_BOOK ALSO fails closed (NEVER shadow!)
    intent_close_no_bc = hl_router.OrderIntent(
        book=LIVE_BOOK, run_id="r1", asset="BTC", asset_idx=0, sz_decimals=3,
        side=-1, qty=1.0, limit_px=95.0, tif="Ioc", reduce_only=True,
        strategy="close", signal_ts_ms=1_750_000_000_001, seq=2,
    )
    r_nobc = router.submit(intent_close_no_bc, best_bid=99.9, best_ask=100.1, live_broadcast=False)
    assert r_nobc["ok"] is False and "shadow" not in r_nobc

    # 3) reduce_only=True close with live_broadcast=True executes REAL exchange order even when HL_LIVE_ENABLED=False!
    r_close = router.submit(intent_close_no_bc, best_bid=99.9, best_ask=100.1, live_broadcast=True)
    assert r_close["ok"] is True and r_close["state"] == "filled"
    assert "shadow" not in r_close
    assert "tid" not in r_close and r_close["exchange_tid"] == "777"
    assert len(http_calls) == 1 and http_calls[0]["url"].endswith("/exchange")

    # 4) cancel_all_exchange_orders hits REAL exchange cancels + openOrders even when HL_LIVE_ENABLED=False!
    r_cxl = router.cancel_all_exchange_orders({"BTC": 0}, live_broadcast=True)
    assert r_cxl["ok"] is True and r_cxl["cancelled"] == 2 and not r_cxl["errors"]
    assert any(c["url"].endswith("/info") for c in http_calls)
    assert sum(1 for c in http_calls if c["url"].endswith("/exchange")) == 3  # 1 order + 1 cancelByCloid + 1 cancelByOid

    # 5) HyperliquidV2Engine allow_live_exit_only=True sets live_mode=True on LIVE_BOOK even when HL_LIVE_ENABLED=False
    e_default = hl_engine.HyperliquidV2Engine(book=LIVE_BOOK)
    assert e_default.live_mode is False
    e_exit_only = hl_engine.HyperliquidV2Engine(book=LIVE_BOOK, allow_live_exit_only=True)
    assert e_exit_only.live_mode is True and e_exit_only.book == LIVE_BOOK


# ------------------------------------------------------------------ CRIT-02
def test_hl_funding_snapshot_and_zero_hash(monkeypatch):
    db = _InMemoryHLDB()
    _patch_db(monkeypatch, db)
    now = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=LIVE_BOOK, capital_usd=1000.0, track="swing")
    eng.live_mode = True
    eng.router = hl_router.OrderRouter(book=LIVE_BOOK, wallet="0x" + "11" * 20, persist_nonce=False)
    eng.state = _make_state(now)

    # A) isSnapshot=True MUST be ignored for both userFundings and userFills
    eng._on_user_event("userFundings", {"isSnapshot": True, "fundings": [{"time": 1_700_000_000_000, "coin": "BTC", "usdc": "-12.50"}]})
    eng._on_user_event("userFills", {"isSnapshot": True, "fills": [{"coin": "BTC", "side": "B", "sz": "1.0", "px": "100.0", "tid": "snap1"}]})
    eng._drain_ws_queues()
    assert eng.funding == 0.0 and eng.cash == 1000.0 and not eng.open_pos

    # B) Real-time WS H1 (no hash)
    t_h1 = 1_770_000_000_000
    t_h2 = t_h1 + 3_600_000
    eng._on_user_event("userFundings", {"isSnapshot": False, "fundings": [{"time": t_h1, "coin": "BTC", "usdc": "-5.00"}]})
    eng._drain_ws_queues()
    assert eng.funding == pytest.approx(-5.0)

    # C) REST returns H1 + H2 both with Hyperliquid's all-zero hash -> H1 deduplicated, H2 applied!
    zero_hash = "0x" + "00" * 32
    rest_items = [
        {"time": t_h1, "hash": zero_hash, "delta": {"type": "funding", "coin": "BTC", "usdc": "-5.00"}},
        {"time": t_h2, "hash": zero_hash, "delta": {"type": "funding", "coin": "ETH", "usdc": "-8.00"}},
    ]

    class _FakeResp:
        def raise_for_status(self): pass
        def json(self): return rest_items

    class _FakeCli:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, *a, **kw): return _FakeResp()

    monkeypatch.setattr(hl_engine.httpx, "Client", _FakeCli)
    n_rest = eng._sync_live_funding(start_ms=t_h1 - 1000)
    assert n_rest == 1
    assert eng.funding == pytest.approx(-13.0)
    assert eng.cash == pytest.approx(987.0)
    assert zero_hash not in db.fundings
    assert f"{LIVE_BOOK}|{t_h1}|BTC|-5.00000000" in db.fundings
    assert f"{LIVE_BOOK}|{t_h2}|ETH|-8.00000000" in db.fundings


# ------------------------------------------------------------------ HIGH-06
def test_live_flip_ignores_opposite_side_liq_px():
    now = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=LIVE_BOOK, capital_usd=1000.0, track="swing")
    eng.live_mode = True
    eng.state = _make_state(now, positions={"BTC": {"szi": 1.0, "entry_px": 100.0, "liq_px": 60.0}})
    eng.open_pos["BTC"] = {"id": 1, "asset": "BTC", "side": 1, "qty": 1.0, "entry_px": 100.0, "mark_px": 100.0}

    # Same-side LONG -> uses real exchange liq_px (60.0)
    assert eng._estimated_or_live_liq_px("BTC", 1, 100.0) == pytest.approx(60.0)
    # Opposite-side SHORT flip -> ignores LONG's 60.0, computes side-aware SHORT estimate (> 100.0)
    short_liq = eng._estimated_or_live_liq_px("BTC", -1, 100.0)
    assert short_liq is not None and short_liq > 120.0
    rv = hl_risk.check_order_risk(
        asset="BTC", target_weight=-0.20, cur_signed_qty=0.0, entry_px=100.0, mark_px=100.0,
        liq_px=short_liq, sigma_jump=0.02, daily_pnl_pct=0.0, kill_tier=0, max_asset_frac=0.30,
    )
    assert rv.allowed is True

    # Closed in open_pos (stale account snapshot still has szi=+1.0) -> ignores stale liq_px even for side=+1!
    eng.open_pos.clear()
    est_long = eng._estimated_or_live_liq_px("BTC", 1, 100.0)
    assert est_long is not None and est_long != 60.0 and est_long < 100.0


# ------------------------------------------------------------------ HIGH-07
def test_cross_book_cloid_isolation(monkeypatch):
    db = _InMemoryHLDB()
    _patch_db(monkeypatch, db)
    monkeypatch.setattr(hl_engine.time, "time", lambda: 1_770_000_000.1)
    e1 = hl_engine.HyperliquidV2Engine(book="shadow_hl_intraday", capital_usd=1000.0, track="intraday")
    e2 = hl_engine.HyperliquidV2Engine(book="shadow_hl_fly", capital_usd=1000.0, track="fly")
    assert e1.run_id != e2.run_id and "shadow_hl_intraday" in e1.run_id and "shadow_hl_fly" in e2.run_id

    # Same tick & seq produce distinct cloids across books
    i1 = hl_router.OrderIntent(
        book=e1.book, run_id=e1.run_id, asset="BTC", asset_idx=0, sz_decimals=3,
        side=-1, qty=1.0, limit_px=95.0, tif="Ioc", reduce_only=True,
        strategy="close_stop", signal_ts_ms=1_770_000_000_000, seq=1,
    )
    i2 = hl_router.OrderIntent(
        book=e2.book, run_id=e2.run_id, asset="BTC", asset_idx=0, sz_decimals=3,
        side=-1, qty=2.0, limit_px=95.0, tif="Ioc", reduce_only=True,
        strategy="close_stop", signal_ts_ms=1_770_000_000_000, seq=1,
    )
    assert i1.resolve_cloid() != i2.resolve_cloid()
    r1 = e1.router.submit(i1, best_bid=99.0, best_ask=100.0, live_broadcast=False)
    r2 = e2.router.submit(i2, best_bid=99.0, best_ask=100.0, live_broadcast=False)
    assert r1["state"] == "filled" and r2["state"] == "filled"

    # Even if forced to the exact same cloid, WAL replay verifies existing["book"] == self.book!
    i2_collide = hl_router.OrderIntent(
        book=e2.book, run_id=e2.run_id, asset="BTC", asset_idx=0, sz_decimals=3,
        side=-1, qty=2.0, limit_px=95.0, tif="Ioc", reduce_only=True,
        strategy="close_stop", signal_ts_ms=1_770_000_000_000, seq=2, cloid=i1.cloid,
    )
    with pytest.raises(hl_router.CrossBookCloidError):
        e2.router._wal_insert(i2_collide)
    r_col = e2.router.submit(i2_collide, best_bid=99.0, best_ask=100.0, live_broadcast=False)
    assert r_col["ok"] is False and r_col["state"] == "rejected" and "idempotent_replay" not in r_col


# ------------------------------------------------------------------ HIGH-08
def test_http_submit_synthetic_tid_preserves_ws_partials(monkeypatch):
    db = _InMemoryHLDB()
    _patch_db(monkeypatch, db)
    now = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)

    # Case A: In-order HTTP(0.4, even if raw tid="101" passed!) + WS1(0.4, tid="101") + WS2(0.6, tid="102") -> qty=1.0
    cloid_a = "0x" + "cc" * 16
    with db.transaction() as conn:
        r_http = hl_engine.apply_fill_tx(
            conn,
            {"tid": "101", "cloid": cloid_a, "asset": "BTC", "side": 1, "qty": 0.4, "px": 100.0,
             "fee_usd": 0.018, "reduce_only": False, "fill_ts": now, "source": "http_submit"},
            book=LIVE_BOOK, sz_decimals=3, track="swing",
        )
        assert r_http["applied"] is True and r_http["tid"] == f"http:{cloid_a}"
        r_ws1 = hl_engine.apply_fill_tx(
            conn,
            {"tid": "101", "cloid": cloid_a, "asset": "BTC", "side": 1, "qty": 0.4, "px": 100.0,
             "fee_usd": 0.018, "reduce_only": False, "fill_ts": now, "source": "ws_fill"},
            book=LIVE_BOOK, sz_decimals=3, track="swing",
        )
        assert r_ws1["applied"] is False and r_ws1["reason"] == "covered_by_http_submit"
        r_ws2 = hl_engine.apply_fill_tx(
            conn,
            {"tid": "102", "cloid": cloid_a, "asset": "BTC", "side": 1, "qty": 0.6, "px": 100.0,
             "fee_usd": 0.027, "reduce_only": False, "fill_ts": now + timedelta(seconds=1), "source": "ws_fill"},
            book=LIVE_BOOK, sz_decimals=3, track="swing",
        )
        assert r_ws2["applied"] is True and r_ws2["qty"] == pytest.approx(0.6)
    pos_a = next(p for p in db.positions.values() if p["asset"] == "BTC")
    assert pos_a["qty"] == pytest.approx(1.0)

    # Case B: Out-of-order HTTP(0.4) + WS2(0.6, tid="202") + WS1(0.4, tid="201") -> STILL exact qty=1.0!
    cloid_b = "0x" + "dd" * 16
    with db.transaction() as conn:
        hl_engine.apply_fill_tx(
            conn,
            {"tid": "201", "cloid": cloid_b, "asset": "ETH", "side": 1, "qty": 0.4, "px": 100.0,
             "fee_usd": 0.018, "reduce_only": False, "fill_ts": now, "source": "http_submit"},
            book=LIVE_BOOK, sz_decimals=3, track="swing",
        )
        r_o1 = hl_engine.apply_fill_tx(
            conn,
            {"tid": "202", "cloid": cloid_b, "asset": "ETH", "side": 1, "qty": 0.6, "px": 100.0,
             "fee_usd": 0.027, "reduce_only": False, "fill_ts": now, "source": "ws_fill"},
            book=LIVE_BOOK, sz_decimals=3, track="swing",
        )
        r_o2 = hl_engine.apply_fill_tx(
            conn,
            {"tid": "201", "cloid": cloid_b, "asset": "ETH", "side": 1, "qty": 0.4, "px": 100.0,
             "fee_usd": 0.018, "reduce_only": False, "fill_ts": now, "source": "ws_fill"},
            book=LIVE_BOOK, sz_decimals=3, track="swing",
        )
    assert r_o1["qty"] == pytest.approx(0.2) and r_o2["qty"] == pytest.approx(0.4)
    pos_b = next(p for p in db.positions.values() if p["asset"] == "ETH")
    assert pos_b["qty"] == pytest.approx(1.0)


# ------------------------------------------------------------------ HIGH-09
def test_shadow_alo_trade_through_no_double_fill_or_ws_block(monkeypatch):
    db = _InMemoryHLDB()
    _patch_db(monkeypatch, db)
    now = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=SHADOW_BOOK, capital_usd=1000.0, track="swing")
    eng.state = _make_state(now)
    intent = hl_router.OrderIntent(
        book=SHADOW_BOOK, run_id=eng.run_id, asset="BTC", asset_idx=0, sz_decimals=3,
        side=1, qty=1.0, limit_px=100.0, tif="Alo", reduce_only=False,
        strategy="test_alo", signal_ts_ms=int(now.timestamp() * 1000), seq=1,
    )
    sub = eng.router.submit(intent, best_bid=100.0, best_ask=100.5, live_broadcast=False)
    assert sub["state"] == "acked"

    # Part A: Concurrent fill_shadow_resting + simulate_trade_through MUST NEVER double-fill!
    start_ev = threading.Event()
    got_main, got_ws = [], []

    def _t_main():
        start_ev.wait()
        for fl in eng.router.fill_shadow_resting({"BTC": 99.0}):
            got_main.append(eng._apply_shadow_fill_with_meta(
                fl, fill_id=f"shadow_alo:{fl['cloid']}", fill_ts=fl["fill_ts"],
                decision_mid=99.0, is_final=True, source="shadow_alo",
            ))

    def _t_ws():
        start_ev.wait()
        for fl in eng.router.simulate_trade_through("BTC", 99.0, 5.0):
            got_ws.append(eng._apply_shadow_fill_with_meta(
                fl, fill_id=f"shadow|{fl['cloid']}|999|1770000000000", fill_ts=now,
                decision_mid=99.0, is_final=True, source="shadow_trade_through",
            ))

    th1 = threading.Thread(target=_t_main)
    th2 = threading.Thread(target=_t_ws)
    th1.start(); th2.start(); start_ev.set(); th1.join(); th2.join()
    assert eng.open_pos["BTC"]["qty"] == pytest.approx(1.0)
    assert len(got_main) + len(got_ws) == 1

    # Part B: _on_trade enqueues ONLY (zero DB I/O on WS thread); _drain_ws_queues applies on main loop with metadata!
    eng2 = hl_engine.HyperliquidV2Engine(book="shadow_hl_intraday", capital_usd=1000.0, track="intraday")
    eng2.state = _make_state(now)
    eng2._owns_bars = False
    i2 = hl_router.OrderIntent(
        book=eng2.book, run_id=eng2.run_id, asset="ETH", asset_idx=1, sz_decimals=3,
        side=1, qty=2.0, limit_px=100.0, tif="Alo", reduce_only=False,
        strategy="rules_alo", signal_ts_ms=int(now.timestamp() * 1000), seq=1,
    )
    res2 = eng2.router.submit(i2, best_bid=100.0, best_ask=100.5, live_broadcast=False)
    eng2._pending_rules_meta[res2["cloid"]] = {
        "playbook": "squeeze_reclaim_trend", "entry_reasons": ["test"], "strategy": "rules_alo",
        "stop_px": 97.0, "tp1_px": 102.0, "tp2_px": 104.0, "ref_px": 100.0, "atr7": 2.0,
        "due_at": now + timedelta(days=5), "checklist": {},
    }
    trade_ev = SimpleNamespace(venue="hyperliquid", asset="ETH", px=99.0, sz=5.0, usd=495.0, is_buy=False, is_liq=False, tid="t1", ex_ts_ms=int(now.timestamp() * 1000), recv_ts_ms=int(now.timestamp() * 1000))
    eng2._on_trade(trade_ev)
    assert "ETH" not in eng2.open_pos  # NOT mutated on WS thread!
    drained = eng2._drain_ws_queues()
    assert drained["shadow_fills"] == 1
    assert eng2.open_pos["ETH"]["qty"] == pytest.approx(2.0)
    assert eng2.open_pos["ETH"]["detail"]["rules_managed"] is True


# ------------------------------------------------------------------ HIGH-10
def test_live_swing_alo_cancel_replace_and_ttl(monkeypatch):
    db = _InMemoryHLDB()
    _patch_db(monkeypatch, db)
    now = datetime(2026, 2, 1, 0, 5, tzinfo=timezone.utc)
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", True)
    eng = hl_engine.HyperliquidV2Engine(book=LIVE_BOOK, capital_usd=1000.0, track="swing")
    eng.live_mode = True
    eng.state = _make_state(now)
    eng.ws = SimpleNamespace(states={"BTC": _ok_book("BTC", 100.0)}, healthy=lambda _ms: (True, "ok"))
    eng._ensure_asset_leverage = lambda a: None

    cxl_calls: list[str] = []

    def _ack_submit(intent, **kw):
        cloid = intent.resolve_cloid()
        with eng.router._lock:
            eng.router._resting[cloid] = {
                "asset": intent.asset, "asset_idx": intent.asset_idx, "side": intent.side,
                "px": intent.limit_px, "qty": intent.qty, "filled_qty": 0.0,
                "reduce_only": intent.reduce_only, "strategy": intent.strategy, "ts": time.monotonic(),
            }
        return {"ok": True, "state": "acked", "cloid": cloid, "oid": len(eng.router._resting)}

    def _fake_cxl(asset_idx, cloid, *, urgent=False, live_broadcast=False):
        cxl_calls.append(cloid)
        eng.router.mark_resting_removed(cloid)
        return {"ok": True, "state": "cancelled", "cloid": cloid}

    eng.router.submit = _ack_submit
    eng.router.cancel_by_cloid = _fake_cxl

    # 3 consecutive 4h bars cancel/replace stale same-side resting Alo -> strictly 1 resting order!
    for bar_i in range(3):
        eng._rebalance_target_weights(
            now=now + timedelta(hours=4 * bar_i),
            ws_mids={"BTC": 100.0}, mark_mids={"BTC": 100.0},
            target_w={"BTC": 0.25}, sig_h={"BTC": 0.02}, mu_price_bps={"BTC": 120.0},
            daily_loss_pct=0.0, strategy="swing_4h", deadband=0.02,
            horizon_hours=72.0, max_hold_days=7.0, bars_per_day=6.0, stop_floor=0.05,
        )
    assert len(eng.router.get_resting_snapshot()) == 1
    assert len(cxl_calls) == 2

    # Live TTL expiry runs inside _portfolio_step too
    only_cloid = next(iter(eng.router._resting))
    eng.router._resting[only_cloid]["ts"] = time.monotonic() - (eng._alo_ttl_s() + 10.0)
    monkeypatch.setattr(rails, "kill_rebase_at", lambda _c, _id: None)
    monkeypatch.setattr(rails, "load_circuit", lambda _c, _id: SimpleNamespace(entries_paused=False, kill_switch=False))
    eng._portfolio_step(now + timedelta(hours=13), {"BTC": 100.0})
    assert len(eng.router.get_resting_snapshot()) == 0
    assert only_cloid in cxl_calls


# ------------------------------------------------------------------ HIGH-18 & CLEAN-03 & Decision #1
def test_hl_rules_fly_alo_ttl_and_parity(tmp_path, monkeypatch):
    # 1) Bar-length Alo TTL for 1D/4h rules & fly models
    eng_r = hl_engine.HyperliquidV2Engine(book="shadow_hl_intraday", capital_usd=1000.0, track="intraday")
    eng_r.model = hl_rules.HLV2RulesModel(assets=["BTC"], timeframe="1D")
    assert eng_r._alo_ttl_s() == pytest.approx(86340.0)
    eng_r.model = hl_rules.HLV2RulesModel(assets=["BTC"], timeframe="4h")
    assert eng_r._alo_ttl_s() == pytest.approx(14340.0)

    # 2) Unchanged-bar guard in _evaluate_rules_step never skips a late-flushed 4h bar!
    db = _InMemoryHLDB()
    _patch_db(monkeypatch, db)
    eng_r.state = _make_state(datetime(2026, 2, 1, 4, 0, tzinfo=timezone.utc))
    eng_r.ws = SimpleNamespace(states={"BTC": _ok_book("BTC", 100.0)})
    panel_dummy = pd.DataFrame({"ts": [pd.Timestamp("2026-01-31T20:00:00Z")], "asset": ["BTC"], "close": [100.0]})
    monkeypatch.setattr(hl_engine, "load_live_4h_panel", lambda *_a, **_kw: panel_dummy)
    seen_bars: list[str] = []
    cur_bar = ["2026-01-31T20:00:00+00:00"]

    def _fake_predict(_panel, as_of=None):
        seen_bars.append(cur_bar[0])
        return {"BTC": {"side": 0}}, {"bar_ts": cur_bar[0], "bar_key": 1, "n_go": 0}

    eng_r.model.predict_live_decisions = _fake_predict
    # First bar at 00:05 processes 20:00
    eng_r._evaluate_rules_step(datetime(2026, 2, 1, 0, 5, tzinfo=timezone.utc), {"BTC": 100.0}, {"BTC": 100.0}, 0.0)
    assert eng_r._last_rules_bar_ts == "2026-01-31T20:00:00+00:00"
    # At 04:00:02, hl_bars hasn't flushed 00:00 yet -> returns 20:00 -> MUST NOT advance _last_rules_key to 04:00 bucket!
    t_0400 = datetime(2026, 2, 1, 4, 0, 2, tzinfo=timezone.utc)
    eng_r._evaluate_rules_step(t_0400, {"BTC": 100.0}, {"BTC": 100.0}, 0.0)
    assert eng_r._last_rules_key != int(t_0400.timestamp()) // 14400
    # At 04:01:02, hl_bars has flushed 00:00 -> catches 00:00 bar!
    cur_bar[0] = "2026-02-01T00:00:00+00:00"
    eng_r._evaluate_rules_step(datetime(2026, 2, 1, 4, 1, 2, tzinfo=timezone.utc), {"BTC": 100.0}, {"BTC": 100.0}, 0.0)
    assert eng_r._last_rules_bar_ts == "2026-02-01T00:00:00+00:00"
    assert eng_r._last_rules_key == int(t_0400.timestamp()) // 14400

    # 3) HLFlyNet has no dead eff_norm/dec/heads, score_batch matches decompose_scores identically,
    #    and load_bootstrap cleanly loads a legacy checkpoint carrying unused eff_rows/eff_norm/dec/heads keys!
    torch.manual_seed(0)
    g = _TinyGraph()
    net = hl_fly.HLFlyNet(g, n_strategies=2, device="cpu")
    assert not hasattr(net, "eff_norm") and not hasattr(net, "dec") and not hasattr(net, "heads")
    fm = hl_fly.HLFlyModel(net=net, assets=["BTC"])
    xs = np.full((6, 18), 0.5, dtype=np.float32)
    xb = np.full((6, 16), 0.2, dtype=np.float32)
    xc = np.zeros((6, 8), dtype=np.float32)
    ch = np.zeros(6, dtype=np.int64)
    tp = np.full(6, 0.12, dtype=np.float32)
    sb = fm.score_batch(xs, xb, xc, ch, teacher_prior=tp)
    _, u, k, _ = fm.parts_and_h(xs, xb, xc)
    with torch.no_grad():
        canon = net.decompose_scores(torch.as_tensor(tp * net.scale), u, k, torch.as_tensor(ch), use_running_stats=True)
    np.testing.assert_allclose(sb["net_score"], canon["net_score"].numpy(), atol=1e-6)

    # Legacy checkpoint compatibility (Decision #1)
    brain_dir = tmp_path / "brain"
    (brain_dir / "hl_policies").mkdir(parents=True)
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    ckpt_path = brain_dir / "hl_policies" / "legacy_fly.pt"
    legacy_sd = {k_s: v.detach().cpu() for k_s, v in net.state_dict().items()}
    legacy_sd["eff_rows"] = torch.arange(70, 78)
    legacy_sd["eff_norm.weight"] = torch.ones(8)
    legacy_sd["dec.0.weight"] = torch.zeros(64, 8)
    legacy_sd["heads.0.weight"] = torch.zeros(1, 64)
    model_io.torch_save({"state_dict": legacy_sd, "assets": ["BTC"], "timeframe": "1D", "channels": list(hl_fly.CHANNELS)}, ckpt_path)
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    loaded = hl_fly.load_bootstrap(ckpt_path, expected_sha256=sha, g=g, device="cpu")
    assert isinstance(loaded, hl_fly.HLFlyModel) and loaded.assets == ["BTC"]

    # 4) fly_replay AOC executes on gi+1 open as taker (not same-bar close maker) with asset/gross caps!
    n_a = 15
    idx_a = pd.date_range("2025-01-01", periods=n_a, freq="1D", tz="UTC")
    o_a = np.full((n_a, 1), 100.0)
    h_a = np.full((n_a, 1), 100.5)
    l_a = np.full((n_a, 1), 99.5)
    c_a = np.full((n_a, 1), 100.0)
    # Bar 6: entry at open 100 (taker)
    # Bar 7: rallies to 105 -> hits TP1 (102), closes at 105, triggers aoc_long=True
    o_a[7, 0], h_a[7, 0], l_a[7, 0], c_a[7, 0] = 100.5, 105.0, 100.0, 105.0
    # Bar 8: opens at 110 (gap up!) and closes at 110 -> AOC MUST execute at bar-8 open ~110 (taker), NOT bar-7 close 105!
    o_a[8:, 0], h_a[8:, 0], l_a[8:, 0], c_a[8:, 0] = 110.0, 110.5, 109.5, 110.0
    b_aoc = {
        "timeframe": "1D", "meta": hl_rules.TF_META["1D"], "idx": idx_a, "cols": ["BTC"],
        "o_np": o_a, "h_np": h_a, "l_np": l_a, "c_np": c_a,
        "v_np": np.full((n_a, 1), 1e8), "f_np": np.zeros((n_a, 1)),
        "rets_np": np.zeros((n_a, 1)), "valid_np": np.ones((n_a, 1), dtype=bool),
        "atr7": np.full((n_a, 1), 2.0),
    }
    dec_aoc = {
        5: {"BTC": {"side": 1, "net_score": 0.5, "threshold": 0.0, "channel": "squeeze_reclaim_trend", "atr7": 2.0, "sl_frac": 0.03,
                    "trail_long": 97.0, "trail_short": 200.0, "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False}},
        7: {"BTC": {"side": 0, "net_score": 0.0, "threshold": 0.0, "channel": "squeeze_reclaim_trend", "atr7": 2.0, "sl_frac": 0.03,
                    "trail_long": 97.0, "trail_short": 200.0, "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": True, "aoc_short": False}},
    }
    rep_aoc, diag_aoc = hl_fly_replay._replay_hl_fly_portfolio(
        b_aoc, 0, n_a, dec_aoc, use_maker=False, use_aoc=True,
        kelly_frac=0.5, max_asset_w=0.35, max_gross_lev=1.0, max_abs_beta=2.0, cvar_99_limit=1.0,
    )
    assert diag_aoc["ch_counts"].get("aoc_addon") == 1
    assert diag_aoc["conservation_err_usd"] < 1e-6
    # Verify AOC bought at bar-8 open (~110, flat to bar-14 close 110 -> ~0 PnL on add-on), NOT bar-7 close (~105, which would add +4.7% windfall!)
    rep_no_aoc, _ = hl_fly_replay._replay_hl_fly_portfolio(
        b_aoc, 0, n_a, dec_aoc, use_maker=False, use_aoc=False,
        kelly_frac=0.5, max_asset_w=0.35, max_gross_lev=1.0, max_abs_beta=2.0, cvar_99_limit=1.0,
    )
    assert rep_aoc.net_pnl_usd < rep_no_aoc.net_pnl_usd  # paid taker fee/slippage at bar-8 open 110 with 0 post-open price drift!


# ------------------------------------------------------------------ HIGH-15
def test_no_same_bar_maker_tp_lookahead():
    n = 80
    idx = pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC")
    cols = ["BTC", "ETH"]
    c = np.full((n, 2), 100.0, dtype=np.float64)
    o = c.copy()
    h = np.full((n, 2), 100.5, dtype=np.float64)
    l = np.full((n, 2), 99.5, dtype=np.float64)
    # Bar 61: rallies to 112 (above TP1=102, TP2=104), then drops to 99.90 (fills BUY limit at 100)
    o[61, 0], h[61, 0], l[61, 0], c[61, 0] = 100.0, 112.0, 99.90, 99.90
    # Bar 62: crashes to 90 -> MUST hit initial SL at 97 for a loss (NEVER book bar-61 TP1/TP2!)
    o[62, 0], h[62, 0], l[62, 0], c[62, 0] = 99.90, 99.90, 90.0, 90.0
    v = np.full((n, 2), 1e8)
    f = np.zeros((n, 2))
    rets = np.zeros((n, 2))
    val = np.ones((n, 2), dtype=bool)
    a7 = np.full((n, 2), 2.0)

    b_rules = {
        "timeframe": "1D", "meta": hl_rules.TF_META["1D"], "idx": idx, "cols": cols,
        "o_np": o, "h_np": h, "l_np": l, "c_np": c, "v_np": v, "f_np": f,
        "rets_np": rets, "valid_np": val, "atr7": a7,
    }
    def _fake_eval(b, gi, **kwargs):
        if gi == 60:
            return {"BTC": {"side": 1, "playbook": "squeeze_reclaim_trend", "score": 0.5, "atr7": 2.0,
                            "stop_px": 97.0, "trail_long": 97.0, "trail_short": 103.0,
                            "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False}}
        return {"BTC": {"side": 0, "trail_long": 97.0, "trail_short": 103.0,
                        "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False}}
    with patch("fly_trader.hl.rules_engine.evaluate_bar_decisions", side_effect=_fake_eval):
        rep_r, diag_r = hl_rules.replay_rules_slice(b_rules, 55, 70, use_maker=True)
    assert rep_r.net_pnl_usd < 0.0 and "tp1" not in diag_r["exit_counts"] and "tp2" not in diag_r["exit_counts"]
    assert diag_r["exit_counts"].get("initial_sl", 0) == 1

    b_fly = {
        **b_rules,
        "smc_sl": np.full((n, 2), np.nan), "smc_sh": np.full((n, 2), np.nan),
        "ch_long": np.full((n, 2), np.nan), "ch_short": np.full((n, 2), np.nan),
        "ut_trail": np.full((n, 2), np.nan), "ut_dir": np.zeros((n, 2)),
        "grv_trail": np.full((n, 2), np.nan),
        "tdi_cross_up": np.zeros((n, 2), dtype=bool), "tdi_cross_dn": np.zeros((n, 2), dtype=bool),
        "tdi_hook_up": np.zeros((n, 2), dtype=bool), "tdi_hook_dn": np.zeros((n, 2), dtype=bool),
        "ha_col": np.ones((n, 2)),
        "choch_up": np.zeros((n, 2), dtype=bool), "choch_dn": np.zeros((n, 2), dtype=bool),
        "bos_up": np.zeros((n, 2), dtype=bool), "bos_dn": np.zeros((n, 2), dtype=bool),
        "st_flip_up": np.zeros((n, 2), dtype=bool), "st_flip_dn": np.zeros((n, 2), dtype=bool),
    }
    ds_fly = {"t_idx": np.array([60], dtype=np.int32), "j_idx": np.array([0], dtype=np.int16), "side": np.array([1], dtype=np.int8)}
    lbl = hl_fly.compute_directional_labels(b_fly, ds_fly, use_maker=True)
    assert bool(lbl["filled"][0]) is True and float(lbl["r_net"][0]) < 0.0 and int(lbl["exit_gi"][0]) == 62

    dec_by_bar = {
        60: {"BTC": {"side": 1, "net_score": 0.5, "threshold": 0.0, "channel": "squeeze_reclaim_trend", "atr7": 2.0, "sl_frac": 0.03,
                     "trail_long": 97.0, "trail_short": 103.0, "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False}},
    }
    rep_f, diag_f = hl_fly_replay._replay_hl_fly_portfolio(b_fly, 55, 70, dec_by_bar, use_maker=True)
    assert rep_f.net_pnl_usd < 0.0 and "tp1" not in diag_f["exit_counts"] and "tp2" not in diag_f["exit_counts"]
    assert diag_f["exit_counts"].get("initial_sl", 0) == 1

    # Protective SL on entry bar MUST still stay active!
    l_sl = l.copy()
    l_sl[61, 0] = 95.0
    b_sl = {**b_fly, "l_np": l_sl}
    lbl_sl = hl_fly.compute_directional_labels(b_sl, ds_fly, use_maker=True)
    assert int(lbl_sl["exit_gi"][0]) == 61 and float(lbl_sl["r_net"][0]) < 0.0


# ------------------------------------------------------------------ HIGH-16
def test_hl_liquidation_prevents_neg_equity_inversion():
    n = 30
    idx = pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC")
    cols = ["BTC"]
    c = np.full((n, 1), 100.0)
    o = np.full((n, 1), 100.0)
    h = np.full((n, 1), 100.5)
    l = np.full((n, 1), 99.5)
    # 5x leveraged position enters on bar 6, crashes on bar 7 to $60 (equity < 0!), then $40, then $20.
    # Wide stop ($10) does not trigger, so maintenance-margin liquidation MUST trigger on bar 7!
    o[7:, 0] = 60.0; h[7:, 0] = 60.0; l[7:, 0] = 60.0; c[7:, 0] = 60.0
    o[8:, 0] = 40.0; h[8:, 0] = 40.0; l[8:, 0] = 40.0; c[8:, 0] = 40.0
    o[9:, 0] = 20.0; h[9:, 0] = 20.0; l[9:, 0] = 20.0; c[9:, 0] = 20.0
    b = {
        "timeframe": "1D", "meta": hl_rules.TF_META["1D"], "idx": idx, "cols": cols,
        "o_np": o, "h_np": h, "l_np": l, "c_np": c,
        "v_np": np.full((n, 1), 1e8), "f_np": np.zeros((n, 1)),
        "rets_np": np.zeros((n, 1)), "valid_np": np.ones((n, 1), dtype=bool),
        "atr7": np.full((n, 1), 45.0),
    }

    def _eval(_b, gi, **kw):
        if gi == 5:
            return {"BTC": {"side": 1, "playbook": "squeeze_reclaim_trend", "score": 1.0, "atr7": 45.0,
                            "stop_px": 10.0, "trail_long": 10.0, "trail_short": 200.0,
                            "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False}}
        return {"BTC": {"side": 0, "trail_long": 10.0, "trail_short": 200.0,
                        "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False}}

    with patch("fly_trader.hl.rules_engine.evaluate_bar_decisions", side_effect=_eval):
        rep_r, diag_r = hl_rules.replay_rules_slice(
            b, 0, n, use_maker=False, kelly_frac=100.0, max_asset_w=5.0, max_gross_lev=5.0,
            max_abs_beta=10.0, cvar_99_limit=10.0,
        )
    assert diag_r["liquidated"] is True and diag_r["exit_counts"].get("liquidation", 0) == 1
    assert min(rep_r.equity_curve) >= 0.0 and rep_r.max_dd_pct <= 100.0 + 1e-6
    assert all(r <= 1e-9 for r in rep_r.daily_returns)
    assert all(abs(r) <= 1e-12 for r in rep_r.daily_returns[8:])
    assert diag_r["conservation_err_usd"] < 1e-6

    dec_map = {
        5: {"BTC": {"side": 1, "net_score": 1.0, "threshold": 0.0, "channel": "squeeze_reclaim_trend", "atr7": 45.0, "sl_frac": 0.90,
                    "trail_long": 10.0, "trail_short": 200.0, "long_exit_reasons": [], "short_exit_reasons": [], "aoc_long": False, "aoc_short": False}},
    }
    rep_f, diag_f = hl_fly_replay._replay_hl_fly_portfolio(
        b, 0, n, dec_map, use_maker=False, kelly_frac=100.0, max_asset_w=5.0, max_gross_lev=5.0,
        max_abs_beta=10.0, cvar_99_limit=10.0,
    )
    assert diag_f["liquidated"] is True and diag_f["exit_counts"].get("liquidation", 0) == 1
    assert min(rep_f.equity_curve) >= 0.0
    assert all(abs(r) <= 1e-12 for r in rep_f.daily_returns[8:])
    assert diag_f["conservation_err_usd"] < 1e-6


# ------------------------------------------------------------------ HIGH-26
def test_hl_fly_plastic_decay_before_predict(monkeypatch, tmp_path):
    g = _TinyGraph()
    net = hl_fly.HLFlyNet(g, n_sweet=4, n_bitter=4, n_ctx=4, n_strategies=1, device="cpu")
    net.eval()
    bank = PlasticBank(net, [(0.02, 14.0)], hl_fly.SCALE, nu=1.0, beta_pot=0.85, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
    xs, xb, xc = torch.rand(1, 4), torch.rand(1, 4), torch.rand(1, 4)
    with torch.no_grad():
        _, u0, k, _ = net.forward_parts_all_h(xs, xb, xc)
    tags = Tags(keys=["t0"], ts=np.array([1_700_000_000.0]), y_dn=torch.zeros(1), u0=u0, k=k, w=torch.ones(1, 1), s=np.array([0], dtype=np.int64))
    bank.update(tags, torch.tensor([1.0]), t=1_700_000_000.0)
    drift_t0 = float(bank.drift()[0])
    assert drift_t0 > 0.0

    # HLFlySession.evaluate_bar MUST decay bank to now BEFORE predict_live_decisions!
    sess = hl_fly_session.HLFlySession()
    sess.boot_id = 1
    sess.bank = bank
    sess.state_path = tmp_path / "state.pt"
    sess.act_dir = tmp_path / "act"
    seen_drift: list[float] = []

    class _FakeFly:
        timeframe = "1D"
        theta_exec = {"squeeze_reclaim_trend": 0.06}
        bitter_max = {"squeeze_reclaim_trend": 0.62}
        sweet_min = 0.42
        use_aoc = True
        use_maker = True
        def predict_live_decisions(self, panel, *, as_of=None, D=None, cost_floor_bps=6.0):
            seen_drift.append(float(bank.drift()[0]))
            return {}, {"bar_ts": as_of.isoformat(), "bar_key": 1, "n_go": 0, "n_assets": 0, "h_mean": None}

    sess.fly = _FakeFly()
    db = _InMemoryHLDB()
    monkeypatch.setattr(hl_fly_session, "transaction", db.transaction)
    sess.last_snap_s = 1_700_000_000.0 + 28.0 * 86400.0  # skip snap file write
    t_28d = datetime.fromtimestamp(1_700_000_000.0 + 28.0 * 86400.0, tz=timezone.utc)
    sess.evaluate_bar(pd.DataFrame(), t_28d)
    assert len(seen_drift) == 1
    assert seen_drift[0] / drift_t0 == pytest.approx(0.25, rel=1e-4)

    # Verify fly_replay source explicitly calls bank.decay_to(now_s) right before bank.predict
    src = Path(hl_fly_replay.__file__).read_text()
    idx_decay = src.index("bank.decay_to(now_s)")
    idx_pred = src.index("bank.predict(yd_b, u0_b, k_b, s=ch_b)")
    assert idx_decay < idx_pred


# ------------------------------------------------------------------ MED-05
def test_hl_reset_kill_rebases_day_start_eq(monkeypatch):
    db = _InMemoryHLDB()
    _patch_db(monkeypatch, db)
    now = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    eng = hl_engine.HyperliquidV2Engine(book=SHADOW_BOOK, capital_usd=1000.0, track="swing")
    eng.state = _make_state(now)
    eng.ws = SimpleNamespace(states={}, healthy=lambda _ms: (True, "ok"))
    eng.day_start_eq = 1000.0
    eng.cash = 900.0
    eng.last_day = now.date()
    eng.kill.tier = 3
    eng.kill.reason = "daily loss -10.0%"
    eng._last_rail_reset_ts = now - timedelta(hours=1)
    reset_ts = now - timedelta(seconds=5)

    monkeypatch.setattr(rails, "kill_rebase_at", lambda _conn, _cid: reset_ts)
    monkeypatch.setattr(rails, "load_circuit", lambda _conn, _cid: SimpleNamespace(entries_paused=False, kill_switch=False))
    eng._portfolio_step(now, {})
    assert eng.day_start_eq == pytest.approx(900.0)
    assert eng.kill.tier == 0

    # Restart restore() MUST ignore pre-reset hl_equity and stale pre-reset cached day_start_eq!
    db2 = _InMemoryHLDB()
    _patch_db(monkeypatch, db2)
    t_morning = datetime(2026, 2, 1, 0, 5, tzinfo=timezone.utc)
    t_reset = datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc)
    t_after = datetime(2026, 2, 1, 10, 5, tzinfo=timezone.utc)
    db2.equity.append({"book": SHADOW_BOOK, "ts": t_morning, "equity_usd": 1000.0, "cash_usd": 1000.0, "realized_usd": 0.0, "fee_usd": 0.0, "funding_usd": 0.0, "kill_tier": 0, "net_beta": 0.0, "cvar_99_usd": 0.0})
    db2.equity.append({"book": SHADOW_BOOK, "ts": t_after, "equity_usd": 900.0, "cash_usd": 900.0, "realized_usd": -100.0, "fee_usd": 0.0, "funding_usd": 0.0, "kill_tier": 0, "net_beta": 0.0, "cvar_99_usd": 0.0})
    db2.ui_settings[hl_engine.ENGINE_STATE_KEY] = json.dumps({
        SHADOW_BOOK: {"day_start_eq": 1000.0, "last_day": "2026-02-01", "updated_at": (t_reset - timedelta(minutes=5)).isoformat()}
    })
    monkeypatch.setattr(rails, "kill_rebase_at", lambda _conn, _cid: t_reset)
    eng_r = hl_engine.HyperliquidV2Engine(book=SHADOW_BOOK, capital_usd=1000.0, track="swing")
    with db2.transaction() as conn:
        eng_r.restore(conn)
    assert eng_r.day_start_eq == pytest.approx(900.0)


# ------------------------------------------------------------------ MED-07
def test_hl_reconnect_main_loop_and_parquet_lock(tmp_path):
    eng = hl_engine.HyperliquidV2Engine(book=LIVE_BOOK, capital_usd=1000.0, track="swing")
    eng.live_mode = True
    called = []
    eng.router.reconcile_pending_intents = lambda: called.append("intents")
    eng._reconcile_live_now = lambda now=None: (called.append("reconcile"), {"ok": True})[1]

    # _on_ws_reconnect ONLY sets flag (zero blocking DB/HTTP on background thread!)
    eng._on_ws_reconnect()
    assert eng._reconnect_pending.is_set() and called == []
    assert eng._drain_reconnect_if_pending() is True
    assert not eng._reconnect_pending.is_set() and called == ["intents", "reconcile"]

    # Concurrent DailyParquetRecorder thread safety + atomic writes (no .tmp leftovers)
    rec = hl_recorder.DailyParquetRecorder(root=tmp_path, flush_every=15)
    errs: list[Exception] = []

    def _writer(tid: int):
        try:
            for i in range(60):
                rec.record("trades", {"tid": tid, "i": i, "px": 100.0 + i}, ts_s=1_770_000_000.0)
                if i % 10 == 0:
                    rec.flush()
        except Exception as e:
            errs.append(e)

    threads = [threading.Thread(target=_writer, args=(k,)) for k in range(4)]
    for th in threads: th.start()
    for th in threads: th.join()
    rec.flush()
    assert not errs
    files = list(tmp_path.rglob("*.parquet"))
    tmps = list(tmp_path.rglob("*.tmp"))
    assert len(tmps) == 0 and len(files) >= 1
    tot_rows = sum(pq.read_table(f).num_rows for f in files)
    assert tot_rows == 240


# ------------------------------------------------------------------ MED-08
def test_cvar99_exact_quadratic_bound():
    cov_bar = np.array([[0.03**2, 0.85 * 0.03**2], [0.85 * 0.03**2, 0.03**2]])
    cvar_lim = 0.065

    # 1) Existing portfolio ALREADY above limit (0.06796 > 0.065): risk-increasing candidate MUST be rejected (0.0)
    w_high = np.array([0.85, 0.0])
    w_res = hl_val.solve_cvar99_weight(w_high, 1, +1, 0.30, cov_bar, bars_per_day=1.0, cvar_99_limit=cvar_lim)
    assert w_res == 0.0

    # 2) Existing portfolio below limit (0.04797 < 0.065): scales candidate EXACTLY to cvar_99_limit
    w_low = np.array([0.60, 0.0])
    alpha = hl_val.solve_cvar99_weight(w_low, 1, +1, 0.30, cov_bar, bars_per_day=1.0, cvar_99_limit=cvar_lim)
    assert 0.0 < alpha < 0.30
    _, _, cv_after = hl_risk.portfolio_risk_metrics(np.array([0.60, alpha]), cov_bar, bars_per_day=1.0)
    assert cv_after == pytest.approx(cvar_lim, rel=1e-6)

    # 3) Hedge direction reduces portfolio CVaR below limit -> allowed!
    w_hedge = hl_val.solve_cvar99_weight(w_high, 1, -1, 0.50, cov_bar, bars_per_day=1.0, cvar_99_limit=cvar_lim)
    assert w_hedge == pytest.approx(0.50)
    _, _, cv_hedged = hl_risk.portfolio_risk_metrics(np.array([0.85, -w_hedge]), cov_bar, bars_per_day=1.0)
    assert cv_hedged <= cvar_lim


# ------------------------------------------------------------------ MED-09
def test_effective_trial_count_psd_exact():
    rng = np.random.default_rng(123)
    T, N = 35, 10
    common = rng.normal(0, 0.01, size=(T, 1))
    R = 0.85 * common + 0.15 * rng.normal(0, 0.01, size=(T, N))
    neff = hl_val.effective_trial_count(R)

    corr_exact = np.corrcoef(R, rowvar=False)
    eig = np.maximum(np.linalg.eigvalsh(corr_exact), 0.0)
    p = eig / eig.sum()
    p = p[p > 1e-15]
    neff_exact = math.exp(-float(np.sum(p * np.log(p))))
    assert neff == pytest.approx(neff_exact, rel=1e-9)


# ------------------------------------------------------------------ MED-12 & CLEAN-02
def test_cagr_calmar_canonical_and_cpcv_pbo_helper():
    # 6-year (2190d) +100% return, 20% DD -> true CAGR/DD = 0.612 (NOT 5.000!)
    eq = [1000.0, 2000.0]
    cal = hl_val.cagr_calmar(eq, 2190, 20.0, capital_usd=1000.0, dd_floor_pct=1.0)
    expected = (((2000.0 / 1000.0) ** (365.0 / 2190.0) - 1.0) * 100.0) / 20.0
    assert cal == pytest.approx(expected, rel=1e-9)
    assert cal < 0.65

    # Shared CPCV PBO helper works cleanly on strong vs overfit matrices
    rng = np.random.default_rng(42)
    R_strong = rng.normal(0.0, 0.01, size=(300, 4))
    R_strong[:, 0] = rng.normal(0.002, 0.008, size=300)
    res_pbo = hl_val.cpcv_pbo_from_returns(R_strong, n_groups=6, n_test_groups=2, embargo_days=2.0)
    assert res_pbo["n_splits"] > 0 and 0.0 <= res_pbo["pbo"] <= 1.0
    assert res_pbo["pbo"] < 0.25


# ------------------------------------------------------------------ MED-13, LOW-02, CLEAN-03, CLEAN-04
def test_hl_legacy_hygiene_and_guards(tmp_path, monkeypatch):
    # 1) hl.intraday deleted, removed from HL_TRUSTED_TYPES and CLI
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("fly_trader.hl.intraday")
    assert all("intraday" not in t for t in hl_alpha.HL_TRUSTED_TYPES)
    import fly_trader.__main__ as main_mod
    assert not hasattr(main_mod, "_cmd_hl_train_intraday")

    # 2) ensemble.build_expanding_matrices uses mean (not last) for funding_1h & premium_bps
    ts = pd.date_range("2025-01-01", periods=100, freq="4h", tz="UTC")
    rows = []
    for a in ("BTC", "ETH"):
        for t in ts:
            rows.append({"ts": t, "asset": a, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "vol_usd": 1e6, "funding_1h": 0.0001, "premium_bps": 2.0})
    # Duplicate last BTC row with higher funding/premium -> mean must be midpoint (0.0003, 6.0), NOT last (0.0005, 10.0)
    rows.append({"ts": ts[-1], "asset": "BTC", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "vol_usd": 1e6, "funding_1h": 0.0005, "premium_bps": 10.0})
    mats, _ = hl_ensemble.build_expanding_matrices(pd.DataFrame(rows), warmup_bars=10, min_assets_start=2)
    assert mats["funding"].loc[ts[-1], "BTC"] == pytest.approx(0.0003)
    assert mats["premium"].loc[ts[-1], "BTC"] == pytest.approx(6.0)

    # 3) alpha.py includes psr >= DSR_MIN and best_j in rw_pass in fails
    alpha_src = inspect.getsource(hl_alpha.train_and_validate)
    assert 'stat_r["psr"] < DSR_MIN' in alpha_src
    assert "best_j not in rw_pass" in alpha_src

    # 4) fly_replay handles gi == 0 safely (no wrap-around to c_np[-1])
    b_tiny = {
        "timeframe": "1D", "meta": hl_rules.TF_META["1D"],
        "idx": pd.date_range("2025-01-01", periods=8, freq="1D", tz="UTC"),
        "cols": ["BTC"],
        "o_np": np.full((8, 1), 100.0), "h_np": np.full((8, 1), 101.0),
        "l_np": np.full((8, 1), 99.0), "c_np": np.array([[100.0], [100.0], [100.0], [100.0], [100.0], [100.0], [100.0], [9999.0]]),
        "v_np": np.full((8, 1), 1e8), "f_np": np.zeros((8, 1)),
        "rets_np": np.zeros((8, 1)), "valid_np": np.ones((8, 1), dtype=bool),
        "atr7": np.full((8, 1), 2.0),
    }
    rep0, _ = hl_fly_replay._replay_hl_fly_portfolio(b_tiny, 0, 8, {}, use_maker=True)
    assert rep0.net_pnl_usd == 0.0

    # 5) 4h HLV2RulesModel.predict_live_decisions resamples finer 15min bars cleanly!
    ts_15 = pd.date_range("2025-01-01", periods=60 * 16, freq="15min", tz="UTC")
    rng = np.random.default_rng(5)
    p15 = []
    for a in ("BTC", "ETH"):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, len(ts_15))))
        p15.append(pd.DataFrame({"ts": ts_15, "asset": a, "open": px, "high": px * 1.002, "low": px * 0.998, "close": px, "vol_usd": 1e5, "funding_1h": 0.0}))
    rm4h = hl_rules.HLV2RulesModel(assets=["BTC", "ETH"], timeframe="4h")
    decs4h, meta4h = rm4h.predict_live_decisions(pd.concat(p15, ignore_index=True), as_of=ts_15[-1] + pd.Timedelta("15min"))
    assert pd.Timestamp(meta4h["bar_ts"]).hour % 4 == 0 and pd.Timestamp(meta4h["bar_ts"]).minute == 0
    assert set(decs4h.keys()) == {"BTC", "ETH"}

    # 6) LOW-02a: load_max_history_panel anchors lookback_days to as_of!
    hist_dir = tmp_path / "hl_max"
    hist_dir.mkdir()
    old_ts = pd.date_range("2022-01-01", periods=20, freq="4h", tz="UTC")
    pd.DataFrame({"ts": old_ts, "asset": "BTC", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "vol_usd": 1e6}).to_parquet(hist_dir / "BTC.parquet", index=False)
    df_hist = hl_recorder.load_max_history_panel(assets=["BTC"], lookback_days=10, src_dir=hist_dir, as_of=datetime(2022, 1, 5, tzinfo=timezone.utc))
    assert len(df_hist) == 20

    # 7) LOW-02b: backfill_universe resolves case-sensitive hl_coin (kPEPE) from st.hl_coin_map!
    seen_hl_coins: list[str] = []
    fake_st = hl_venue.VenueState(
        ts=datetime.now(timezone.utc),
        assets={"KPEPE": hl_venue.AssetSpec("KPEPE", 0, 0, 10.0, 0.01, 0.01, 0.01, 0.0, 0.0, 1e7, 1e8, eligible=True, hl_coin="kPEPE")},
        account=hl_venue.AccountState(wallet=""),
    )
    monkeypatch.setattr(hl_recorder, "sync_venue_state", lambda **kw: fake_st)
    monkeypatch.setattr(hl_recorder, "_fetch_hl_funding", lambda cli, url, coin, s, e: (seen_hl_coins.append(f"fund:{coin}"), [])[1])
    monkeypatch.setattr(hl_recorder, "_fetch_binance_klines_1m", lambda *a, **kw: [])
    monkeypatch.setattr(hl_recorder, "_fetch_bybit_klines_1m", lambda *a, **kw: [])
    monkeypatch.setattr(hl_recorder, "_fetch_hl_candles_1m", lambda cli, url, coin, s, e: (seen_hl_coins.append(f"candle:{coin}"), [])[1])
    hl_recorder.backfill_universe(days=1, out_dir=tmp_path / "bf_out")
    assert seen_hl_coins == ["fund:kPEPE", "candle:kPEPE"]

    # 8) CLEAN-04: reconciler falls back to HL_VAULT_ADDRESS when HL_WALLET_ADDRESS is empty
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "")
    monkeypatch.setenv("HL_VAULT_ADDRESS", "0x" + "99" * 20)
    fetched_addrs: list[str] = []
    monkeypatch.setattr(
        hl_reconciler,
        "_fetch_fresh_account_snapshot",
        lambda addr, url, **kw: (fetched_addrs.append(addr), (hl_venue.AccountState(wallet=addr, equity_usd=100.0), "mock_stop"))[1],
    )
    db_rec = _InMemoryHLDB()
    monkeypatch.setattr(hl_reconciler, "transaction", db_rec.transaction)
    hl_reconciler.reconcile_live_account(state=None, pause_on_drift=False)
    assert fetched_addrs == ["0x" + "99" * 20]
