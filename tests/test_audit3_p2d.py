"""Wave 2 Track P2-D (audit3) regression test suite for Public Kalshi — Retired Venue Hardening.

Covers 100% of Track P2-D findings:
  - CRIT-04:  Dedicated kalshi_orders.booked_fill_count watermark prevents dropped partial maker fills
              when WS user_orders or REST reconcile() overwrite fill_count; maker_fills() runs before reconcile().
  - HIGH-34:  Persist-before-broadcast ('submitting') commits on its own independent transaction BEFORE
              HTTP create_order; per-order post-response / position updates commit outside multi-order savepoints.
  - HIGH-36:  decisions.eligible_mask rejects crossed/locked books; paper.top_of_book rejects crossed/locked
              quotes & fails closed to 0 depth on missing/zero/non-finite sizes (no 10_000 fallback);
              paper.budget_cents multiplies Kelly by config.KELLY_FRACTION.
  - HIGH-38:  mature._events_todo selects COALESCE(m.settlement_ts, c.settled_ts); history.fetch_market_details
              syncs kalshi_corpus.settled_ts from authoritative kalshi_markets.settlement_ts.
  - MED-38:   paper.resting_cents sums price_cents * COALESCE(remaining, count) over
              status IN ('resting', 'submitted', 'submitting', 'timeout') for buy orders only.
  - MED-39:   live.liquidate() splits partial liquidations into child 'closed' rows so realized_cents()
              updates immediately and live.gap() never suffers 10x denominator distortion.
  - MED-40:   Timeout grace age before 'timeout'->'error'; reconciled taker fills open attributed
              kalshi_positions; ambiguous _submit() reserves cash & mutual-exclusion for the minute;
              balance_cents() refreshes on has_maker_posts; liquidate() cancels submitting/timeout & marks 404 'gone'.
  - MED-41:   kalshi/fly.load threads expected_sha256 & allow_root; fly_session passes boot['sha256'],
              saves/loads state & snapshots atomically via model_io with sha256 & BRAIN_DIR containment,
              and safely skips tampered/untrusted snapshots during _rollback().
  - MED-42:   fly_session._learn guards st.get('n', 0) > 0 and 'mean_delta' in st; _calibrate warns & falls
              back to 'significance' when rule=='match' and teacher is None, and filters teacher_picks to resolved tickers.
  - LOW-13:   client.cents() returns None on NaN/Inf; client._call() preserves {"raw": text[:300]} on non-JSON 5xx.
  - CLEAN-06: Dead KalshiLiveMirror._record_order and unused fees.kelly_allocation_cents removed.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.brain import plastic
from fly_trader.db.connection import transaction
from fly_trader.kalshi import (
    client as k_client,
    decisions as k_dec,
    engine as k_eng,
    features as k_feat,
    fees as k_fees,
    fly as k_fly,
    fly_session as k_session,
    history as k_hist,
    live as k_live,
    mature as k_mature,
    paper as k_paper,
    stream as k_stream,
)
from fly_trader.train import fly_calibrate, fly_selector, model_io
from tests.test_kalshi_fly import _boot, _ds, _graph


def _beat(conn):
    run = str(uuid.uuid4())
    conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'kalshi_fly', 'running')", (run,))
    m1 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    beat = conn.execute(
        "INSERT INTO beats (run_id, ts, beat_no, n_slots_active) VALUES (%s,%s,1,0) RETURNING id",
        (run, m1),
    ).fetchone()["id"]
    return run, beat, m1


def _clean_kalshi(conn):
    for tbl in ("kalshi_positions", "kalshi_orders", "kalshi_fills"):
        conn.execute(f"DELETE FROM {tbl}")
    conn.execute("DELETE FROM wealth_marks WHERE book LIKE '%kalshi%'")
    conn.execute("DELETE FROM book_state WHERE book LIKE '%kalshi%'")
    conn.execute(
        "UPDATE circuit_state SET kill_switch = false, tripped = false, entries_paused = false, fail_count = 0 WHERE id = %s",
        (rails.KALSHI_CIRCUIT,),
    )


# =====================================================================
# CRIT-04: Dedicated booked_fill_count watermark + maker_fills before reconcile
# =====================================================================


def test_kalshi_maker_partial_fills_booked_watermark(db_conn, monkeypatch):
    _clean_kalshi(db_conn)
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    run, beat, m1 = _beat(db_conn)
    book = k_live.BOOKS["maker"]

    # Seed a resting 10-contract live maker order (fill_count=0, booked_fill_count=0).
    db_conn.execute(
        "INSERT INTO kalshi_orders (book, order_id, client_order_id, ticker, side, action, price_cents, count, tif, post_only, status, fill_count, booked_fill_count, remaining, subaccount) "
        "VALUES (%s, 'p2d-mk-1', 'fly-p2d-mk-1', 'P2D-MK1', 'yes', 'buy', 50, 10, 'good_till_canceled', true, 'resting', 0, 0, 10, 7)",
        (book,),
    )
    # Fill #1 (4 contracts) arrives AND WS user_orders overwrites kalshi_orders.fill_count = 4, remaining = 6!
    db_conn.execute(
        "INSERT INTO kalshi_fills (trade_id, order_id, book, ticker, side, price_cents, count, fee_cents, is_taker, action, ts) "
        "VALUES ('p2d-f1', 'p2d-mk-1', %s, 'P2D-MK1', 'yes', 50, 4, 2, false, 'buy', %s)",
        (book, m1),
    )
    db_conn.execute("UPDATE kalshi_orders SET fill_count = 4, remaining = 6 WHERE order_id = 'p2d-mk-1'")

    class ReconcileExecRest:
        def orders(self, status=None, subaccount=None, **kw):
            return []

        def order(self, oid):
            return {
                "order": {
                    "order_id": oid, "status": "executed", "side": "yes",
                    "fill_count_fp": "10.00", "remaining_count_fp": "0.00",
                    "maker_fill_cost_dollars": "5.0000", "maker_fees_dollars": "0.0500",
                }
            }

        def fills(self, sub=None, **kw):
            return []

    mirror = k_live.KalshiLiveMirror(rest=ReconcileExecRest())
    ctx = SimpleNamespace(conn=db_conn, m1=m1, m1_epoch=m1.timestamp(), quotes={"P2D-MK1": (49.0, 51.0)})

    # Book Fill #1 -> position opens with 4 contracts and booked_fill_count advances to 4.
    assert mirror.maker_fills(db_conn, ctx, run, beat) == 1
    pos1 = k_paper.open_positions(db_conn, book)
    assert len(pos1) == 1 and pos1[0]["contracts"] == pytest.approx(4.0)
    ord1 = db_conn.execute("SELECT fill_count, booked_fill_count FROM kalshi_orders WHERE order_id = 'p2d-mk-1'").fetchone()
    assert float(ord1["booked_fill_count"]) == pytest.approx(4.0)

    # Fill #2 (6 contracts) arrives, AND reconcile() overwrites fill_count=10, remaining=0, status='executed' BEFORE maker_fills()!
    db_conn.execute(
        "INSERT INTO kalshi_fills (trade_id, order_id, book, ticker, side, price_cents, count, fee_cents, is_taker, action, ts) "
        "VALUES ('p2d-f2', 'p2d-mk-1', %s, 'P2D-MK1', 'yes', 50, 6, 3, false, 'buy', %s)",
        (book, m1 + timedelta(seconds=30)),
    )
    mirror.reconcile(db_conn, now_s=m1.timestamp() + 30)
    ord_after_rec = db_conn.execute("SELECT status, fill_count, booked_fill_count, remaining FROM kalshi_orders WHERE order_id = 'p2d-mk-1'").fetchone()
    # reconcile() updated fill_count to 10 & status to 'executed', but MUST NOT clobber booked_fill_count (still 4.0)!
    assert ord_after_rec["status"] == "executed"
    assert float(ord_after_rec["fill_count"]) == pytest.approx(10.0)
    assert float(ord_after_rec["booked_fill_count"]) == pytest.approx(4.0)

    # maker_fills() MUST still book the 6-contract partial fill #2 using booked_fill_count=4 -> total 10 contracts!
    assert mirror.maker_fills(db_conn, ctx, run, beat) == 1
    pos2 = k_paper.open_positions(db_conn, book)
    assert len(pos2) == 1 and pos2[0]["contracts"] == pytest.approx(10.0)
    assert pos2[0]["cost_cents"] == pytest.approx(500.0) and pos2[0]["fee_cents"] == pytest.approx(5.0)
    ord_final = db_conn.execute("SELECT booked_fill_count, status, remaining FROM kalshi_orders WHERE order_id = 'p2d-mk-1'").fetchone()
    assert float(ord_final["booked_fill_count"]) == pytest.approx(10.0)
    assert ord_final["status"] == "executed" and float(ord_final["remaining"]) == pytest.approx(0.0)
    # Re-running maker_fills() is an idempotent no-op.
    assert mirror.maker_fills(db_conn, ctx, run, beat) == 0

    # Verify stream.Aggregator.write_private() ALSO leaves booked_fill_count untouched!
    with transaction() as c:
        c.execute("DELETE FROM kalshi_orders WHERE order_id = 'p2d-ws-1'")
        c.execute(
            "INSERT INTO kalshi_orders (book, order_id, ticker, side, action, price_cents, count, tif, post_only, status, fill_count, booked_fill_count, remaining, subaccount) "
            "VALUES (%s, 'p2d-ws-1', 'P2D-WS1', 'yes', 'buy', 50, 10, 'good_till_canceled', true, 'resting', 4, 4, 6, 7)",
            (book,),
        )
    try:
        agg = k_stream.Aggregator()
        agg.ingest({
            "type": "user_order",
            "msg": {"order_id": "p2d-ws-1", "status": "executed", "fill_count_fp": "10.00", "remaining_count_fp": "0.00"},
        })
        assert agg.write_private() == 1
        with transaction() as c:
            ws_ord = c.execute("SELECT fill_count, booked_fill_count, status FROM kalshi_orders WHERE order_id = 'p2d-ws-1'").fetchone()
            assert float(ws_ord["fill_count"]) == pytest.approx(10.0)
            assert float(ws_ord["booked_fill_count"]) == pytest.approx(4.0)
            assert ws_ord["status"] == "executed"
    finally:
        with transaction() as c:
            c.execute("DELETE FROM kalshi_orders WHERE order_id = 'p2d-ws-1'")

    # Verify after() invokes maker_fills() BEFORE reconcile(), and re-runs maker_fills() if reconcile backfilled fills.
    call_order: list[str] = []
    mirror_ord = k_live.KalshiLiveMirror(rest=SimpleNamespace(balance=lambda sub=None: {"balance_dollars": "100.00"}))
    mirror_ord.last_reconcile = 0.0
    monkeypatch.setattr(mirror_ord, "maker_fills", lambda *a, **kw: (call_order.append("maker_fills"), 0)[1])
    monkeypatch.setattr(mirror_ord, "reconcile", lambda *a, **kw: (call_order.append("reconcile"), {"fills_backfilled": 2})[1])
    monkeypatch.setattr(mirror_ord, "settlements", lambda *a, **kw: 0)
    monkeypatch.setattr(mirror_ord, "_sync_fills_rest", lambda *a, **kw: 0)
    monkeypatch.setattr(mirror_ord, "_sync_positions_rest", lambda *a, **kw: 0)
    monkeypatch.setattr(mirror_ord, "gap", lambda *a, **kw: {})
    monkeypatch.setattr(k_paper, "mark", lambda *a, **kw: {"wealth": 100.0})
    ctx_after = SimpleNamespace(conn=db_conn, m1=m1, m1_epoch=m1.timestamp(), quotes={}, metas={})
    mirror_ord.after(ctx_after, run_id=run, beat_id=beat)
    assert call_order == ["maker_fills", "reconcile", "maker_fills"]


# =====================================================================
# HIGH-34: Persist-before-broadcast commits independently before HTTP & per order
# =====================================================================


def test_kalshi_persist_before_broadcast_commits_early(monkeypatch):
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 100.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 5.0)
    monkeypatch.setattr(config, "KALSHI_TAKER_LIVE", True)
    monkeypatch.setattr(config, "KALSHI_MAKER_LIVE", True)

    tag = uuid.uuid4().hex[:8]
    tk1, tk2 = f"P2D-WAL1-{tag}", f"P2D-WAL2-{tag}"
    oid1 = f"wal-ord1-{tag}"
    m1 = datetime(2026, 12, 20, 12, 5, tzinfo=timezone.utc)

    with transaction() as c:
        c.execute(
            "UPDATE circuit_state SET kill_switch = false, tripped = false, entries_paused = false, fail_count = 0 WHERE id = %s",
            (rails.KALSHI_CIRCUIT,),
        )
        run = str(uuid.uuid4())
        c.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'kalshi_fly', 'running')", (run,))
        beat = c.execute(
            "INSERT INTO beats (run_id, ts, beat_no, n_slots_active) VALUES (%s,%s,1,0) RETURNING id",
            (run, m1),
        ).fetchone()["id"]
        did1 = c.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) VALUES (%s,%s,%s,%s,'yes','kalshi_taker_enter',1.0,false) RETURNING id",
            (beat, run, m1, tk1),
        ).fetchone()["id"]
        did2 = c.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) VALUES (%s,%s,%s,%s,'yes','kalshi_taker_enter',1.0,false) RETURNING id",
            (beat, run, m1, tk2),
        ).fetchone()["id"]

    saw_committed_before_http: list[tuple[str, str]] = []

    class CrashOnSecondOrderRest:
        def balance(self, sub=None):
            return {"balance_dollars": "100.00"}

        def create_order(self, ticker, side, price_cents, count, *, client_order_id, **kw):
            # Verify from an INDEPENDENT Postgres connection that 'submitting' is ALREADY COMMITTED before HTTP!
            with transaction() as probe:
                r = probe.execute(
                    "SELECT status, client_order_id FROM kalshi_orders WHERE book = %s AND client_order_id = %s",
                    (k_live.BOOKS["taker"], client_order_id),
                ).fetchone()
                assert r is not None, f"WAL row not committed before broadcast for {client_order_id}"
                saw_committed_before_http.append((ticker, r["status"]))
            if ticker == tk1:
                return {
                    "order_id": oid1, "status": "executed",
                    "fill_count_fp": f"{count:.2f}", "remaining_count_fp": "0.00",
                    "taker_fill_cost_dollars": f"{count * price_cents / 100.0:.4f}",
                    "taker_fees_dollars": "0.0200", "side": side,
                }
            # Simulate a fatal unhandled crash mid-minute on order #2 (BaseException-like/KeyError not caught by _submit).
            raise KeyError("simulated mid-minute crash on order #2")

    try:
        # 1. Verify KalshiMinuteEngine.live_phase() commits book.on_minute() FIRST, then runs dispatch_live(conn=None).
        mirror = k_live.KalshiLiveMirror(rest=CrashOnSecondOrderRest())
        phase_conns: list[object] = []

        class LiveBookHarness:
            name, LIVE, done = "kalshi_fly", True, False

            def on_minute(self, ctx):
                phase_conns.append(ctx.conn)
                assert ctx.conn is not None
                return {"minute": ctx.m1.isoformat(), "picks": 2, "live": None}

            def dispatch_live(self, ctx):
                phase_conns.append(ctx.conn)
                assert ctx.conn is None  # Outside any outer uncommitted tx/savepoint!
                entries = [
                    {"ticker": tk1, "side": "yes", "contracts": 2, "limit_price_cents": 50, "vwap_cents": 51.0,
                     "cost_cents": 102, "decision_id": did1, "edge": 0.08, "line": 0.02, "strategy": "ev"},
                    {"ticker": tk2, "side": "yes", "contracts": 2, "limit_price_cents": 50, "vwap_cents": 51.0,
                     "cost_cents": 102, "decision_id": did2, "edge": 0.08, "line": 0.02, "strategy": "ev"},
                ]
                return mirror.orders(ctx, run_id=run, beat_id=beat, taker_entries=entries, maker_plan={"posted": [], "cancels": []})

            def tickers_watched(self):
                return set()

        eng = k_eng.KalshiMinuteEngine([LiveBookHarness()])
        monkeypatch.setattr(eng, "stream_fresh", lambda t: True)
        # live_phase catches the unhandled KeyError from dispatch_live; Order #1 & Order #2 WAL MUST survive!
        eng.live_phase(m1.timestamp(), trade=True)

        assert phase_conns[0] is not None and phase_conns[1] is None
        assert saw_committed_before_http == [(tk1, "submitting"), (tk2, "submitting")]

        # Probe from a fresh Postgres connection: Order #1 executed + position opened AND Order #2 WAL 'submitting' survived!
        with transaction() as probe:
            o1 = probe.execute("SELECT status, order_id FROM kalshi_orders WHERE ticker = %s", (tk1,)).fetchone()
            o2 = probe.execute("SELECT status, client_order_id FROM kalshi_orders WHERE ticker = %s", (tk2,)).fetchone()
            p1 = probe.execute("SELECT status, contracts, order_id FROM kalshi_positions WHERE ticker = %s", (tk1,)).fetchone()
            assert o1 is not None and o1["status"] == "executed" and o1["order_id"] == oid1
            assert o2 is not None and o2["status"] == "submitting" and o2["client_order_id"] == f"fly-{did2}"
            assert p1 is not None and p1["status"] == "open" and float(p1["contracts"]) == pytest.approx(2.0) and p1["order_id"] == oid1
    finally:
        with transaction() as c:
            c.execute("DELETE FROM kalshi_positions WHERE ticker IN (%s, %s)", (tk1, tk2))
            c.execute("DELETE FROM kalshi_orders WHERE ticker IN (%s, %s)", (tk1, tk2))
            c.execute("DELETE FROM decisions WHERE id IN (%s, %s)", (did1, did2))
            c.execute("DELETE FROM beats WHERE id = %s", (beat,))
            c.execute("DELETE FROM runs WHERE run_id = %s", (run,))


# =====================================================================
# HIGH-36 (public): Crossed/locked book guards, zero depth fail-closed, fractional Kelly
# =====================================================================


def test_kalshi_book_guards_and_fractional_kelly(monkeypatch):
    # 1. decisions.eligible_mask rejects crossed, locked, and one-sided books; admits valid book.
    X = np.zeros((5, len(k_feat.K_COLS)), dtype=np.float32)
    cases = [
        (55.0, 50.0, -5.0),  # crossed
        (50.0, 50.0, 0.0),   # locked
        (48.0, 52.0, 0.0),   # zero spread feature
        (0.0, 50.0, 50.0),   # one-sided bid=0
        (48.0, 52.0, 4.0),   # valid
    ]
    for i, (bid, ask, spr) in enumerate(cases):
        X[i, k_feat.KIDX["side_bid"]] = bid
        X[i, k_feat.KIDX["side_ask"]] = ask
        X[i, k_feat.KIDX["spread"]] = spr
        X[i, k_feat.KIDX["log_oi"]] = math.log1p(1000.0)
        X[i, k_feat.KIDX["log_vol_24h"]] = math.log1p(1000.0)
    mask = k_dec.eligible_mask(X, list(k_feat.K_COLS), np.full(len(cases), 3600.0))
    assert mask.tolist() == [False, False, False, False, True]

    # 2. paper.top_of_book rejects crossed/locked quotes and fails closed to 0 depth (no 10_000 fallback, NaN safe).
    assert k_paper.top_of_book({"M1": (55.0, 50.0, 10.0, 10.0)}, "M1", "yes").is_empty
    assert k_paper.top_of_book({"M1": (50.0, 50.0, 10.0, 10.0)}, "M1", "yes").is_empty
    assert k_paper.top_of_book({"M1": (49.6, 50.4, 10.0, 10.0)}, "M1", "yes").is_empty
    assert k_paper.top_of_book({"M1": (48.0, 52.0, 0.0, 0.0)}, "M1", "yes").is_empty
    assert k_paper.top_of_book({"M1": (48.0, 52.0)}, "M1", "yes").is_empty
    assert k_paper.top_of_book({"M1": (48.0, 52.0, float("nan"), float("inf"))}, "M1", "yes").is_empty
    assert k_paper.top_of_book({"M1": (48.0, 52.0, -5.0, 0.4)}, "M1", "yes").is_empty

    ob_ok = k_paper.top_of_book({"M1": (48.0, 52.0, 12.7, 25.0)}, "M1", "yes")
    assert ob_ok.yes_bids == (k_fees.BookLevel(48, 12),)
    assert ob_ok.no_bids == (k_fees.BookLevel(48, 25),)
    assert ob_ok.depth("yes") == 25 and ob_ok.depth("no") == 12

    # 3. paper.budget_cents applies config.KELLY_FRACTION (0.25) instead of full 1.0x Kelly.
    table = [{"lo": 0.0, "n": 50, "mean": 0.08, "win": 0.60, "kelly": 0.20}]
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 1000.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 0.0)
    monkeypatch.setattr(config, "KELLY_FRACTION", 0.25)
    sz, why = k_paper.budget_cents(0.10, 0.05, table, bankroll=10_000.0, cash=10_000.0, deployed=0.0)
    assert sz == pytest.approx(500.0)  # 0.20 * 0.25 * 10_000 = 500c (not 2000c!)
    assert "0.25" in why


# =====================================================================
# HIGH-38 (public): True settlement_ts in mature._events_todo & history.fetch_market_details
# =====================================================================


def test_kalshi_corpus_uses_true_settlement_ts(db_conn):
    t_close = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    t_settle = datetime(2026, 11, 5, 18, 30, tzinfo=timezone.utc)
    t_exp = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)

    # 1. mature._events_todo prefers kalshi_markets.settlement_ts over stale kalshi_corpus.settled_ts.
    db_conn.execute("DELETE FROM kalshi_corpus WHERE ticker LIKE 'P2D-H38-%'")
    db_conn.execute("DELETE FROM kalshi_markets WHERE ticker LIKE 'P2D-H38-%'")
    db_conn.execute(
        "INSERT INTO kalshi_markets (ticker, event_ticker, status, close_time, settlement_ts, result, source) "
        "VALUES ('P2D-H38-1', 'P2D-H38-EV', 'settled', %s, %s, 'yes', 'test'), "
        "       ('P2D-H38-2', 'P2D-H38-EV', 'settled', %s, NULL, 'no', 'test')",
        (t_close, t_settle, t_close),
    )
    db_conn.execute(
        "INSERT INTO kalshi_corpus (ticker, status, candle_path, settled_ts, close_time, result) "
        "VALUES ('P2D-H38-1', 'done', '/tmp/c1.parquet', %s, %s, 'yes'), "
        "       ('P2D-H38-2', 'done', '/tmp/c2.parquet', %s, %s, 'no')",
        (t_close, t_close, t_close, t_close),
    )
    todo = k_mature._events_todo(db_conn, 500)
    by_tk = {m["ticker"]: m for m in todo.get("P2D-H38-EV", [])}
    assert by_tk["P2D-H38-1"]["settled_ts"] == t_settle
    assert by_tk["P2D-H38-2"]["settled_ts"] == t_close  # fallback when m.settlement_ts is NULL

    # 2. history.fetch_market_details syncs kalshi_corpus.settled_ts from authoritative settlement_ts.
    with transaction() as c:
        c.execute("DELETE FROM kalshi_corpus WHERE ticker = 'P2D-H38-DET'")
        c.execute("DELETE FROM kalshi_markets WHERE ticker = 'P2D-H38-DET'")
        c.execute(
            "INSERT INTO kalshi_markets (ticker, event_ticker, status, close_time, expected_expiration_time, settlement_ts, result, source) "
            "VALUES ('P2D-H38-DET', 'P2D-H38-DETEV', 'settled', %s, NULL, NULL, 'yes', 'dataset')",
            (t_close,),
        )
        c.execute(
            "INSERT INTO kalshi_corpus (ticker, status, settled_ts, close_time, result) "
            "VALUES ('P2D-H38-DET', 'done', %s, %s, 'yes')",
            (t_close, t_close),
        )

    class DetailsRest:
        def pages(self, path, key, params=None, limit=1000):
            if path == "/markets" and (params or {}).get("event_ticker") == "P2D-H38-DETEV":
                yield [{
                    "ticker": "P2D-H38-DET",
                    "event_ticker": "P2D-H38-DETEV",
                    "status": "settled",
                    "result": "yes",
                    "close_time": t_close.isoformat(),
                    "expected_expiration_time": t_exp.isoformat(),
                    "settlement_ts": t_settle.isoformat(),
                }]

    try:
        n_ev = k_hist.fetch_market_details(DetailsRest(), threads=1)
        assert n_ev >= 1
        with transaction() as c:
            m_row = c.execute("SELECT settlement_ts FROM kalshi_markets WHERE ticker = 'P2D-H38-DET'").fetchone()
            c_row = c.execute("SELECT settled_ts FROM kalshi_corpus WHERE ticker = 'P2D-H38-DET'").fetchone()
            assert m_row["settlement_ts"] == t_settle
            assert c_row["settled_ts"] == t_settle
    finally:
        with transaction() as c:
            c.execute("DELETE FROM kalshi_corpus WHERE ticker = 'P2D-H38-DET'")
            c.execute("DELETE FROM kalshi_markets WHERE ticker = 'P2D-H38-DET'")


# =====================================================================
# MED-38: resting_cents uses COALESCE(remaining, count) across in-flight statuses
# =====================================================================


def test_kalshi_resting_cents_remaining_and_inflight(db_conn):
    _clean_kalshi(db_conn)
    book = k_live.BOOKS["maker"]
    rows = [
        # Partially filled resting order: remaining=6 @ 50c -> 300c (not 10*50=500c!)
        (book, "buy", 50, 10.0, 6.0, "resting"),
        # Submitted with remaining=None -> falls back to count=4 @ 40c -> 160c
        (book, "buy", 40, 4.0, None, "submitted"),
        # Submitting in-flight -> 3 @ 60c -> 180c
        (book, "buy", 60, 3.0, 3.0, "submitting"),
        # Timed-out in-flight -> 2 @ 55c -> 110c
        (book, "buy", 55, 2.0, 2.0, "timeout"),
        # Terminal / sell orders MUST NOT count as locked buy collateral
        (book, "buy", 50, 10.0, 10.0, "canceled"),
        (book, "buy", 50, 10.0, 10.0, "error"),
        (book, "buy", 50, 10.0, 0.0, "filled"),
        (book, "sell", 50, 8.0, 8.0, "timeout"),
    ]
    for i, (b, act, px, cnt, rem, st) in enumerate(rows):
        db_conn.execute(
            "INSERT INTO kalshi_orders (book, ticker, side, action, price_cents, count, remaining, tif, post_only, status) "
            "VALUES (%s, %s, 'yes', %s, %s, %s, %s, 'good_till_canceled', true, %s)",
            (b, f"R38-{i}", act, px, cnt, rem, st),
        )
    expected = 50 * 6 + 40 * 4 + 60 * 3 + 55 * 2  # 300 + 160 + 180 + 110 = 750
    assert k_paper.resting_cents(db_conn, book) == pytest.approx(expected)


# =====================================================================
# MED-39: Partial liquidation splits child 'closed' row -> exact gap() & realized_cents()
# =====================================================================


def test_kalshi_partial_liquidation_splits_row_no_gap_distortion(db_conn, monkeypatch):
    _clean_kalshi(db_conn)
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    run, beat, m1 = _beat(db_conn)
    did = db_conn.execute(
        "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) "
        "VALUES (%s,%s,%s,'G39-1','yes','kalshi_taker_enter',5.1,false) RETURNING id",
        (beat, run, m1),
    ).fetchone()["id"]

    # Open identical 10-contract positions (cost=500c, fee=10c) on live and paper mirrors.
    pid_live = k_paper.open_position(
        db_conn, book=k_live.BOOKS["taker"], ticker="G39-1", side="yes",
        contracts=10.0, cost_cents=500.0, fee_cents=10.0, avg_price=50.0,
        decision_id=did, order_id="g39-o1", strategy="ev", arm="taker", score=0.1, line=0.0, ts=m1,
    )
    k_paper.open_position(
        db_conn, book=k_paper.BOOKS["taker"], ticker="G39-1", side="yes",
        contracts=10.0, cost_cents=500.0, fee_cents=10.0, avg_price=50.0,
        decision_id=did, order_id=None, strategy="ev", arm="taker", score=0.1, line=0.0, ts=m1,
    )

    class PartialSell9Rest:
        def create_order(self, ticker, side, price_cents, count, **kw):
            return {
                "order_id": "g39-sell-9", "status": "executed",
                "fill_count_fp": "9.00", "remaining_count_fp": "1.00",
                "taker_fill_cost_dollars": "3.6000", "taker_fees_dollars": "0.0200",
            }

    mirror = k_live.KalshiLiveMirror(rest=PartialSell9Rest())
    ctx = SimpleNamespace(conn=db_conn, m1=m1, m1_epoch=m1.timestamp(), quotes={"G39-1": (40.0, 42.0)})
    assert mirror.liquidate(db_conn, ctx, run, beat) == 1

    # Child 'closed' row: 9 contracts, cost=450, fee=9, proceeds=360, exit_fee=2 -> realized = -101c!
    # Parent 'open' row: 1 contract, cost=50, fee=1, realized=None!
    parent = db_conn.execute("SELECT status, contracts, cost_cents, fee_cents, realized_cents FROM kalshi_positions WHERE id = %s", (pid_live,)).fetchone()
    assert parent["status"] == "open" and parent["contracts"] == pytest.approx(1.0)
    assert parent["cost_cents"] == pytest.approx(50.0) and parent["fee_cents"] == pytest.approx(1.0)
    assert parent["realized_cents"] is None
    assert k_paper.realized_cents(db_conn, k_live.BOOKS["taker"]) == pytest.approx(-101.0)

    # Settle losing ('no'): remaining 1 live contract loses -51c (total live realized = -152c on 510c cost = -29.8039%).
    # Paper 10 contracts lose -510c on 510c cost = -100%.
    k_paper.settle(db_conn, book=k_live.BOOKS["taker"], results={"G39-1": "no"}, ts=m1 + timedelta(hours=1), run_id=run, beat_id=beat)
    k_paper.settle(db_conn, book=k_paper.BOOKS["taker"], results={"G39-1": "no"}, ts=m1 + timedelta(hours=1), run_id=run, beat_id=beat)

    gap = mirror.gap(db_conn, "taker")
    assert gap["trades"] == 1
    assert gap["live_mean"] == pytest.approx(-152.0 / 510.0)  # Exact -29.8%, NOT -298% (10x distortion)!
    assert gap["mirror_mean"] == pytest.approx(-1.0)


# =====================================================================
# MED-40: Timeout grace, reconciled taker fill, ambiguous cash/ME reserve, balance refresh, 404 cancel
# =====================================================================


def test_kalshi_timeout_grace_cash_reserve_and_404_cancel(db_conn, monkeypatch):
    _clean_kalshi(db_conn)
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 100.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 5.0)
    monkeypatch.setattr(config, "KALSHI_TAKER_LIVE", True)
    monkeypatch.setattr(config, "KALSHI_MAKER_LIVE", True)
    run, beat, m1 = _beat(db_conn)

    # 1. Timeout grace age before 'timeout' -> 'error'.
    did_g = db_conn.execute(
        "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) "
        "VALUES (%s,%s,%s,'GRACE-1','yes','kalshi_maker_post',1.0,false) RETURNING id",
        (beat, run, m1),
    ).fetchone()["id"]
    db_conn.execute(
        "INSERT INTO kalshi_orders (book, client_order_id, decision_id, ticker, side, action, price_cents, count, tif, post_only, status, ts, updated_at, subaccount) "
        "VALUES (%s, 'fly-grace-1', %s, 'GRACE-1', 'yes', 'buy', 50, 2, 'good_till_canceled', true, 'timeout', %s, %s, 7)",
        (k_live.BOOKS["maker"], did_g, m1, m1),
    )

    class EmptyOrdersRest:
        def orders(self, status=None, subaccount=None, **kw):
            return []

    mirror_g = k_live.KalshiLiveMirror(rest=EmptyOrdersRest())
    # Only 10s old (< TIMEOUT_GRACE_S=60s): MUST stay 'timeout', NOT flip to 'error'!
    r_early = mirror_g.reconcile_by_client_order_id(db_conn, now_s=m1.timestamp() + 10.0)
    assert r_early["still_pending"] == 1 and r_early["not_found"] == 0
    assert db_conn.execute("SELECT status FROM kalshi_orders WHERE client_order_id = 'fly-grace-1'").fetchone()["status"] == "timeout"
    # 90s old (>= TIMEOUT_GRACE_S): now flips to 'error'!
    r_late = mirror_g.reconcile_by_client_order_id(db_conn, now_s=m1.timestamp() + 90.0)
    assert r_late["not_found"] == 1 and r_late["still_pending"] == 0
    assert db_conn.execute("SELECT status FROM kalshi_orders WHERE client_order_id = 'fly-grace-1'").fetchone()["status"] == "error"

    # 2. Timed-out taker order later reconciles as filled -> opens attributed kalshi_positions row (idempotently).
    did_t = db_conn.execute(
        "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, detail) "
        "VALUES (%s,%s,%s,'TFILL-1','yes','kalshi_taker_enter',0.09,2.04,false,%s) RETURNING id",
        (beat, run, m1, json.dumps({"line": 0.03})),
    ).fetchone()["id"]
    db_conn.execute(
        "INSERT INTO kalshi_orders (book, client_order_id, decision_id, ticker, side, action, price_cents, count, tif, post_only, status, strategy, ts, updated_at, subaccount) "
        "VALUES (%s, %s, %s, 'TFILL-1', 'yes', 'buy', 50, 4, 'immediate_or_cancel', false, 'timeout', 'favorite', %s, %s, 7)",
        (k_live.BOOKS["taker"], f"fly-{did_t}", did_t, m1, m1),
    )

    class TakerFilledLaterRest:
        def orders(self, status=None, subaccount=None, **kw):
            if status == "resting":
                return []
            return [{
                "order_id": "ex-tfill-1", "client_order_id": f"fly-{did_t}", "ticker": "TFILL-1",
                "side": "yes", "status": "executed", "fill_count_fp": "4.00", "remaining_count_fp": "0.00",
                "taker_fill_cost_dollars": "2.0000", "taker_fees_dollars": "0.0400",
            }]

    mirror_tf = k_live.KalshiLiveMirror(rest=TakerFilledLaterRest())
    rec_tf = mirror_tf.reconcile_by_client_order_id(db_conn, now_s=m1.timestamp() + 5.0)
    assert rec_tf["adopted"] == 1 and rec_tf["taker_positions_opened"] == 1
    pos_tf = db_conn.execute("SELECT * FROM kalshi_positions WHERE book = %s AND ticker = 'TFILL-1'", (k_live.BOOKS["taker"],)).fetchall()
    assert len(pos_tf) == 1
    assert pos_tf[0]["contracts"] == pytest.approx(4.0)
    assert pos_tf[0]["cost_cents"] == pytest.approx(200.0) and pos_tf[0]["fee_cents"] == pytest.approx(4.0)
    assert pos_tf[0]["entry_decision_id"] == did_t and pos_tf[0]["strategy"] == "favorite"
    assert pos_tf[0]["order_id"] == "ex-tfill-1" and pos_tf[0]["arm"] == "taker"
    d_bt = db_conn.execute("SELECT book_targets FROM decisions WHERE id = %s", (did_t,)).fetchone()["book_targets"]
    assert k_live.BOOKS["taker"] in (d_bt or [])

    # 3. Ambiguous timeout in taker() and maker() STILL deducts local cash & marks ticker/event held for the rest of the minute!
    _clean_kalshi(db_conn)
    dids = [
        db_conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) VALUES (%s,%s,%s,%s,'yes','kalshi_taker_enter',1.0,false) RETURNING id",
            (beat, run, m1, f"AMB-{i}"),
        ).fetchone()["id"]
        for i in range(6)
    ]

    class AmbiguousTimeoutRest:
        def __init__(self, bal="6.20"):
            self.bal = bal
            self.create_calls = []
            self.balance_calls = 0

        def balance(self, sub=None):
            self.balance_calls += 1
            return {"balance_dollars": self.bal}

        def create_order(self, ticker, side, price_cents, count, **kw):
            self.create_calls.append(ticker)
            raise TimeoutError("read timed out")

        def orders(self, status=None, subaccount=None, **kw):
            return []

    # Cash=$6.20 (620c), floor=$5.00 (500c) -> room=120c. Order 1 wants 2 @ 50c (+4c fee = 104c).
    # Order 1 times out ambiguously -> room left = 16c -> Order 2 (different ticker) MUST be skipped as 'cash',
    # and Order 3 (same ticker) skipped as 'held'!
    rest_amb_t = AmbiguousTimeoutRest(bal="6.20")
    mirror_at = k_live.KalshiLiveMirror(rest=rest_amb_t)
    ctx_at = SimpleNamespace(conn=db_conn, m0=m1 - timedelta(minutes=1), m1=m1, m1_epoch=m1.timestamp(), quotes={}, metas={})
    out_at = mirror_at.orders(
        ctx_at, run_id=run, beat_id=beat,
        taker_entries=[
            {"ticker": "AMB-0", "side": "yes", "contracts": 2, "limit_price_cents": 50, "vwap_cents": 52, "cost_cents": 104, "decision_id": dids[0], "edge": 0.1, "line": 0.0, "strategy": "ev"},
            {"ticker": "AMB-0", "side": "yes", "contracts": 1, "limit_price_cents": 10, "vwap_cents": 11, "cost_cents": 11, "decision_id": dids[1], "edge": 0.1, "line": 0.0, "strategy": "ev"},
            {"ticker": "AMB-2", "side": "yes", "contracts": 1, "limit_price_cents": 50, "vwap_cents": 52, "cost_cents": 52, "decision_id": dids[2], "edge": 0.1, "line": 0.0, "strategy": "ev"},
        ],
        maker_plan={"posted": [], "cancels": []},
    )
    assert rest_amb_t.create_calls == ["AMB-0"]
    assert ("AMB-0", "held") in out_at["taker"]["skipped"]
    assert ("AMB-2", "cash") in out_at["taker"]["skipped"]

    # Maker ambiguous timeout: reserves BOTH mutually-exclusive event AND cash for remaining posts!
    _clean_kalshi(db_conn)
    metas_me = {
        "AMB-3": k_feat.MarketMeta("AMB-3", event_ticker="EV-ME", mutually_exclusive=1.0, maker_fee=0.0),
        "AMB-4": k_feat.MarketMeta("AMB-4", event_ticker="EV-ME", mutually_exclusive=1.0, maker_fee=0.0),
        "AMB-5": k_feat.MarketMeta("AMB-5", event_ticker="EV-OTHER", mutually_exclusive=0.0, maker_fee=0.0),
    }
    rest_amb_m = AmbiguousTimeoutRest(bal="6.10")  # room = 110c; AMB-3 costs 2*50 = 100c -> 10c left!
    mirror_am = k_live.KalshiLiveMirror(rest=rest_amb_m)
    ctx_am = SimpleNamespace(conn=db_conn, m0=m1 - timedelta(minutes=1), m1=m1, m1_epoch=m1.timestamp(), quotes={}, metas=metas_me)
    out_am = mirror_am.orders(
        ctx_am, run_id=run, beat_id=beat, taker_entries=[],
        maker_plan={
            "posted": [
                {"decision_id": dids[3], "ticker": "AMB-3", "side": "yes", "price_cents": 50, "count": 2, "expiration_ts": m1.timestamp() + 3600, "strategy": "ev"},
                {"decision_id": dids[4], "ticker": "AMB-4", "side": "yes", "price_cents": 5, "count": 1, "expiration_ts": m1.timestamp() + 3600, "strategy": "ev"},
                {"decision_id": dids[5], "ticker": "AMB-5", "side": "yes", "price_cents": 50, "count": 1, "expiration_ts": m1.timestamp() + 3600, "strategy": "ev"},
            ],
            "cancels": [],
        },
    )
    assert rest_amb_m.create_calls == ["AMB-3"]
    assert ("AMB-4", "event_cap") in out_am["maker"]["skipped"]
    assert ("AMB-5", "cash") in out_am["maker"]["skipped"]

    # 4. Balance refreshes on EVERY minute with has_maker_posts (even when self.cash_cents is already cached!).
    _clean_kalshi(db_conn)

    class BalanceShiftRest:
        def __init__(self):
            self.bal = "100.00"
            self.bal_calls = 0
            self.n = 0

        def balance(self, sub=None):
            self.bal_calls += 1
            return {"balance_dollars": self.bal}

        def create_order(self, ticker, side, price_cents, count, **kw):
            self.n += 1
            return {"order_id": f"bshift-{self.n}", "status": "resting", "fill_count_fp": "0.00", "remaining_count_fp": f"{count:.2f}"}

    rest_bs = BalanceShiftRest()
    mirror_bs = k_live.KalshiLiveMirror(rest=rest_bs)
    ctx_bs = SimpleNamespace(conn=db_conn, m0=m1 - timedelta(minutes=1), m1=m1, m1_epoch=m1.timestamp(), quotes={}, metas={})
    mirror_bs.orders(
        ctx_bs, run_id=run, beat_id=beat, taker_entries=[],
        maker_plan={"posted": [{"decision_id": dids[0], "ticker": "BS-1", "side": "yes", "price_cents": 50, "count": 1, "expiration_ts": m1.timestamp() + 3600}], "cancels": []},
    )
    assert rest_bs.bal_calls == 1 and mirror_bs.cash_cents == pytest.approx(10_000.0)
    rest_bs.bal = "42.00"
    mirror_bs.orders(
        ctx_bs, run_id=run, beat_id=beat, taker_entries=[],
        maker_plan={"posted": [{"decision_id": dids[1], "ticker": "BS-2", "side": "yes", "price_cents": 50, "count": 1, "expiration_ts": m1.timestamp() + 3600}], "cancels": []},
    )
    assert rest_bs.bal_calls == 2 and mirror_bs.cash_cents == pytest.approx(4_200.0)

    # 5. liquidate() cancels 'resting', 'submitted', 'submitting', 'timeout' orders AND marks 404 cancel as 'gone'.
    _clean_kalshi(db_conn)
    for oid, st in (("lq-rest", "resting"), ("lq-subd", "submitted"), ("lq-subg", "submitting"), ("lq-tout", "timeout")):
        db_conn.execute(
            "INSERT INTO kalshi_orders (book, order_id, ticker, side, action, price_cents, count, tif, post_only, status, subaccount) "
            "VALUES (%s, %s, %s, 'yes', 'buy', 50, 2, 'good_till_canceled', true, %s, 7)",
            (k_live.BOOKS["maker"], oid, f"TK-{oid}", st),
        )
    canceled_oids: list[str] = []

    class LiqCancel404Rest:
        def cancel_order(self, order_id, sub=None):
            canceled_oids.append(order_id)
            if order_id == "lq-tout":
                raise k_client.KalshiApiError("DELETE", f"/portfolio/events/orders/{order_id}", 404, {"message": "not found"})
            return {"order_id": order_id, "status": "canceled"}

    mirror_lq = k_live.KalshiLiveMirror(rest=LiqCancel404Rest())
    mirror_lq.liquidate(db_conn, ctx_bs, run, beat)
    assert set(canceled_oids) == {"lq-rest", "lq-subd", "lq-subg", "lq-tout"}
    statuses = {
        r["order_id"]: r["status"]
        for r in db_conn.execute("SELECT order_id, status FROM kalshi_orders WHERE order_id LIKE 'lq-%'").fetchall()
    }
    assert statuses == {"lq-rest": "canceled", "lq-subd": "canceled", "lq-subg": "canceled", "lq-tout": "gone"}


# =====================================================================
# MED-41: SHA-256 verification & model_io atomic containment in fly.py & fly_session.py
# =====================================================================


def test_kalshi_fly_sha256_and_atomic_model_io(db_conn, tmp_path, monkeypatch):
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(k_fly.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "EPOCHS", 2)
    brain_root = tmp_path / "brain"
    brain_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(config, "BRAIN_DIR", brain_root)
    monkeypatch.setattr(k_fly, "graph", lambda: _graph())
    monkeypatch.setattr(k_fly, "_GRAPH", None)
    monkeypatch.setattr(k_session, "kalshi_fly_state_dir", lambda: brain_root / "plastic_kalshi")
    monkeypatch.setattr(k_session, "kalshi_activity_dir", lambda: brain_root / "activity_kalshi")

    ds = _ds(days=12, per_day=300)
    fly, info = _boot(ds, 10)
    info["gates_ok"] = True
    info["calibration"] = {"trades": 150, "mean": 0.02}
    path, sid = k_fly.save(fly, info)
    row = db_conn.execute("SELECT id, path, sha256, note FROM brain_snapshots WHERE id = %s", (sid,)).fetchone()
    good_sha = row["sha256"]
    assert good_sha and len(good_sha) == 64

    # 1. KF.load accepts valid SHA-256 and rejects tampered SHA-256 or path outside BRAIN_DIR.
    loaded = k_fly.load(path, g=_graph(), device="cpu", expected_sha256=good_sha)
    assert isinstance(loaded, k_fly.KalshiFlyModel)
    with pytest.raises(model_io.UnsafeModel):
        k_fly.load(path, g=_graph(), device="cpu", expected_sha256="0" * 64)
    escaped = outside / "escaped.pt"
    escaped.write_bytes(path.read_bytes())
    with pytest.raises(model_io.UnsafeModel):
        k_fly.load(escaped, g=_graph(), device="cpu", expected_sha256=good_sha)

    # 2. fly_session._load_bootstrap passes expected_sha256=boot.get("sha256") and refuses tampered bootstrap.
    verdict = {"passed": True, "data": k_fly.KALSHI_FLY_VERSION, "per_strategy": {k: {"alpha": 1e-3, "half_life_days": 3.0} for k in fly.strategies}}
    boot_good = {"id": sid, "path": str(path), "sha256": good_sha, "meta": json.loads(row["note"])}
    boot_bad = {**boot_good, "sha256": "f" * 64}
    with pytest.raises(model_io.UnsafeModel):
        k_session.KalshiFlyBook(boot_bad, verdict)

    fb = k_session.KalshiFlyBook(boot_good, verdict)
    # 3. _write_state & _read_state use model_io with BRAIN_DIR containment.
    fb._write_state()
    st_read = fb._read_state()
    assert st_read is not None and st_read["bootstrap_id"] == sid
    # State file outside BRAIN_DIR is refused cleanly (returns None, does not crash).
    outside_state = outside / "evil_state.pt"
    model_io.torch_save(fb._state(), outside_state)
    fb.state_path = outside_state
    assert fb._read_state() is None
    fb.state_path = brain_root / "plastic_kalshi" / "state.pt"

    # 4. _snapshot stores sha256 atomically; _rollback skips tampered/untrusted newest snapshot and restores older good one!
    db_conn.execute("DELETE FROM brain_snapshots WHERE kind = %s", (k_session.SNAP_KIND,))
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc).timestamp()
    cols0 = fb.bank.learn[0]
    fb.bank.D[0][:, cols0] = 0.125
    sid_old = fb._snapshot(db_conn, now - 48 * 3600.0, True, {fb.names[0]: {"drift": 0.0, "triggers": []}})
    db_conn.execute("UPDATE brain_snapshots SET ts = %s WHERE id = %s", (datetime.fromtimestamp(now - 48 * 3600.0, timezone.utc), sid_old))
    old_snap_row = db_conn.execute("SELECT path, sha256 FROM brain_snapshots WHERE id = %s", (sid_old,)).fetchone()
    assert old_snap_row["sha256"] == hashlib.sha256(Path(old_snap_row["path"]).read_bytes()).hexdigest()

    fb.bank.D[0][:, cols0] = 0.25
    sid_new = fb._snapshot(db_conn, now - 30 * 3600.0, True, {fb.names[0]: {"drift": 0.0, "triggers": []}})
    db_conn.execute("UPDATE brain_snapshots SET ts = %s WHERE id = %s", (datetime.fromtimestamp(now - 30 * 3600.0, timezone.utc), sid_new))
    new_snap_path = Path(db_conn.execute("SELECT path FROM brain_snapshots WHERE id = %s", (sid_new,)).fetchone()["path"])
    # Tamper newest snapshot on disk so its SHA-256 fails verification!
    new_snap_path.write_bytes(b"corrupted-tampered-bytes")

    fb.bank.D[0][:, cols0] = 0.99
    fb._rollback(db_conn, now, {"triggers": ["drift"], "drift": 0.99}, None, count=False, name=fb.names[0])
    # Must NOT crash; must skip tampered sid_new and restore verified sid_old (D == 0.125 on masked entries)!
    expected_mask = fb.bank.mask[:, cols0].bool()
    assert torch.allclose(fb.bank.D[0][:, cols0][expected_mask].cpu(), torch.full((int(expected_mask.sum()),), 0.125))
    rb_row = db_conn.execute("SELECT to_snapshot FROM kalshi_fly_rollbacks ORDER BY id DESC LIMIT 1").fetchone()
    assert int(rb_row["to_snapshot"]) == sid_old
    fb.finish()


# =====================================================================
# MED-42: Non-finite PlasticBank.update guard, match fallback warning & resolved teacher_picks filter
# =====================================================================


def test_kalshi_fly_session_nonfinite_update_and_calib_fallback(db_conn, monkeypatch, caplog):
    # 1. _learn() handles bank.update() returning {'n': 0, 'skipped_nonfinite': 1} without KeyError('mean_delta').
    fb = object.__new__(k_session.KalshiFlyBook)
    fb.names = ["ev"]
    fb.arms = {"ev": "taker"}
    fb.frozen = []
    fb.learning_frozen = False
    fb.watch = {"NF-1": 1}
    fb.hour_stats = k_session.KalshiFlyBook._empty_stats()
    fb.applied_through = -math.inf
    fb.idx = np.arange(len(k_feat.K_COLS))

    fake_net = SimpleNamespace(
        w_km=lambda: torch.ones(4, 2),
        mask=torch.ones(4, 2, dtype=torch.bool),
        c=torch.ones(2),
        gain=torch.ones(2),
        mb0=0, mb1=2,
        mbon_stats=lambda: (torch.zeros(2), torch.ones(2)),
        scale=1.0, dev=torch.device("cpu"),
    )
    fb.bank = plastic.PlasticBank(fake_net, [(0.01, math.inf)], scale=1.0)
    fb.pending = plastic.PendingTags(n_kc=4, k_active=2)
    t0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc).timestamp()
    fb.pending.push(
        [(t0, "NF-1", "yes", "ev")],
        np.array([t0]),
        t0 + 60.0,
        torch.zeros(1),
        torch.zeros(1, 2),
        torch.ones(1, 4),
        torch.ones(1, 1),
        s=0,
    )
    # Force bank.update() to return the exact all-NaN response dict lacking 'mean_delta'.
    monkeypatch.setattr(fb.bank, "update", lambda *a, **kw: {"n": 0, "skipped_nonfinite": 1})
    ctx = SimpleNamespace(
        m1_epoch=t0 + 120.0,
        metas={},
        settled=lambda tks: {"NF-1": "yes"},
    )
    st = fb._learn(db_conn, ctx)
    assert st["n"] == 0 and st.get("skipped_nonfinite") == 1
    assert fb.hour_stats["n"] == 0

    # 2. _calibrate() with rule=='match' and teacher is None logs warning and falls back to 'significance'.
    fb.boot_id = 999
    fb.lines = {"plastic": {"ev": 0.05}, "frozen": {"ev": 0.05}}
    fb.sizing = {"plastic": {"ev": []}, "frozen": {"ev": []}}
    fb.teacher = None
    fb.teacher_picks = {}

    now = datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc).timestamp()
    resolved_rows = [
        {
            "ts": datetime.fromtimestamp(now - 3600.0 * (i + 2), timezone.utc),
            "ticker": f"RES-{i}",
            "side": "yes",
            "score": 0.06 + 0.001 * i,
            "frozen_score": 0.06 + 0.001 * i,
            "label": 0.25 if i % 2 == 0 else -0.10,
            "due_ts": datetime.fromtimestamp(now - 3600.0 * (i + 1), timezone.utc),
        }
        for i in range(4)
    ]
    monkeypatch.setattr(fb, "_resolved", lambda *a, **kw: resolved_rows)
    monkeypatch.setattr(config, "KALSHI_FLY_CALIB_RULE", "match", raising=False)

    cal_calls: list[dict] = []

    def spy_cal(*args, **kwargs):
        cal_calls.append(dict(kwargs))
        return fly_calibrate.Calibration(line=0.04, sizing=[], trades=4, mean=0.05, total=0.20, changed=True, lines=[])

    monkeypatch.setattr(fly_calibrate, "calibrate", spy_cal)
    with caplog.at_level(logging.WARNING, logger=k_session.log.name):
        fb._calibrate(db_conn, now)
    assert len(cal_calls) == 1 and cal_calls[0]["rule"] == "significance"
    assert any("falling back to 'significance'" in rec.message for rec in caplog.records)
    assert fb.lines["plastic"]["ev"] == pytest.approx(0.04)

    # 3. _calibrate() with rule=='match' and teacher present filters teacher_picks to RESOLVED tickers in rows!
    cal_calls.clear()
    fb.teacher = object()
    fb.teacher_picks = {
        "ev": [
            (now - 7200.0, "RES-0", 3600.0, now - 3600.0),      # resolved -> COUNTED
            (now - 7200.0, "UNRES-1", 3600.0, now - 3600.0),    # due_ts <= now but NOT in resolved rows -> EXCLUDED!
            (now - 7200.0, "UNRES-2", 3600.0, now - 1800.0),    # NOT in resolved rows -> EXCLUDED!
        ]
    }
    fb._calibrate(db_conn, now)
    assert len(cal_calls) == 1 and cal_calls[0]["rule"] == "match"
    assert cal_calls[0]["target_trades"] == 1


# =====================================================================
# LOW-13 & CLEAN-06: client.cents NaN/Inf, non-JSON 5xx preservation, dead helpers removed
# =====================================================================


def test_kalshi_client_nan_cents_and_nonjson_5xx():
    # 1. cents() handles NaN / Inf / bool / empty / None safely without raising ValueError/OverflowError.
    for bad in ("NaN", "nan", "inf", "-inf", "Infinity", float("nan"), float("inf"), float("-inf"), True, False, "", None, "abc"):
        assert k_client.cents(bad) is None
    assert k_client.cents("0.5600") == 56
    assert k_client.cents(0.01) == 1

    # 2. _call() preserves {"raw": text[:300]} on non-JSON 5xx HTML error pages and returns {} on empty body.
    class FakeResp:
        def __init__(self, status: int, body: bytes):
            self.status = status
            self._body = body

        async def read(self):
            return self._body

    class FakeSdk:
        def __init__(self, resp):
            self._resp = resp

        async def call_api(self, method, url, body=None, header_params=None):
            return self._resp

    cli = k_client.KalshiRest(subaccount=1, base_url="http://127.0.0.1:9")
    html = b"<html><body><h1>502 Bad Gateway</h1>" + b"x" * 400 + b"</body></html>"
    cli._client = FakeSdk(FakeResp(502, html))
    status, parsed = asyncio.run(cli._call("GET", "http://127.0.0.1:9/test", None))
    assert status == 502
    assert isinstance(parsed, dict) and "raw" in parsed
    assert parsed["raw"].startswith("<html><body><h1>502 Bad Gateway</h1>")
    assert len(parsed["raw"]) == 300

    cli._client = FakeSdk(FakeResp(204, b"   "))
    status2, parsed2 = asyncio.run(cli._call("DELETE", "http://127.0.0.1:9/test", None))
    assert status2 == 204 and parsed2 == {}

    # 3. CLEAN-06: dead KalshiLiveMirror._record_order and unused fees.kelly_allocation_cents removed.
    assert not hasattr(k_live.KalshiLiveMirror, "_record_order")
    assert not hasattr(k_fees, "kelly_allocation_cents")
