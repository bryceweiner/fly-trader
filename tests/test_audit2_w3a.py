"""Wave 3 Track 3A (audit2) regression test suite for Kalshi core fixes & vendor/stub pruning.

Covers 100% of assigned findings:
  - CLEAN-03: Pure kalshi/fees.py extraction, dead kalshi/vendor/ & tools/kalshi_*.sh deletion
  - RET-K01:  Below-line triggered rows tracked & resolved out of 'pending'; _restore_tags slices [:, self.idx]
  - RET-K02:  End-to-end D propagation (parts_all(..., D=bank.D[c]) + y_pred) in kalshi/fly_replay.py
  - RET-K03:  order_facts() sums BOTH taker and maker costs & fees (never short-circuiting on 0.0)
  - RET-K04:  Accumulate realized_cents & payout_cents across partial liquidation -> close/settle;
              maker_fills() computes delta against kalshi_orders.fill_count (never resurrects liquidated qty)
  - RET-K05:  Reject 0/100 empty-book & crossed (bid >= ask) WS ticker frames; strict (0, 100) in _maker_filled()
  - RET-K07:  Fetch balance on maker-only startup; fail-closed on unknown cash; ceiled fees & resting collateral;
              single active side per ticker (including non-crossing YES+NO)
  - RET-K08:  V2 'ask' -> 'no' orphan reconciliation; settlement pro-ration over winning-side contracts only;
              HTTP 404 reconciliation closes resting order
  - RET-K09:  return_cap=None explicitly passed on all 4 fly_calibrate.calibrate() calls in fly.py & fly_session.py
  - RET-K10:  KALSHI_MINUTES_KEEP_DAYS >= 12 (14); DB close_ts fallback in _maker_filled;
              teacher_picks aligned to settlement window; teacher.decide_all() moved to after_minute
  - RET-K11:  Settlement-horizon purge gap between sel_days and ev_days in kalshi/fly_replay.py
  - RET-K12:  _io_lock guards Aggregator shared containers under concurrent WS ingest & flush swaps
  - RET-K13:  pipeline.run respects stored segment; maker.py releases canceled collateral;
              features.py drops YES-mid fallback for NO last; mature.py requires strict taker_side == 'no';
              client.py validates usd/count > 0 & finite, fails closed on shard lookup, fixed docstring;
              decisions.py drops unused kc import
"""
from __future__ import annotations

import ast
import importlib
import inspect
import json
import math
import threading
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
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
    fly_replay as k_replay,
    fly_session as k_session,
    live as k_live,
    maker as k_maker,
    mature as k_mature,
    paper as k_paper,
    pipeline as k_pipe,
    selector as k_sel,
    stream as k_stream,
)
from fly_trader.train import fly_calibrate, fly_selector
from tests.test_kalshi_fly import _boot, _ds, _graph

ROOT = Path(__file__).resolve().parents[1]


def _beat(conn):
    run = str(uuid.uuid4())
    conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'kalshi_fly', 'running')", (run,))
    m1 = datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc)
    beat = conn.execute(
        "INSERT INTO beats (run_id, ts, beat_no, n_slots_active) VALUES (%s,%s,1,0) RETURNING id",
        (run, m1),
    ).fetchone()["id"]
    return run, beat, m1


def _clean_kalshi_tables(conn):
    for tbl in ("kalshi_positions", "kalshi_orders", "kalshi_fills"):
        conn.execute(f"DELETE FROM {tbl}")
    conn.execute("DELETE FROM wealth_marks WHERE book LIKE '%kalshi%'")
    conn.execute("DELETE FROM book_state WHERE book LIKE '%kalshi%'")
    conn.execute(
        "UPDATE circuit_state SET kill_switch = false, tripped = false, entries_paused = false, fail_count = 0 WHERE id = %s",
        (rails.KALSHI_CIRCUIT,),
    )


# =====================================================================
# CLEAN-03: Dead vendor & stub scripts pruned; pure fees.py intact
# =====================================================================


def test_clean03_vendor_and_stub_scripts_removed_and_fees_pure():
    assert not (ROOT / "fly_trader" / "kalshi" / "vendor").exists()
    for stub in (
        "kalshi_fly_after_selector.sh",
        "kalshi_selector_run.sh",
        "kalshi_selector_when_room.sh",
    ):
        assert not (ROOT / "tools" / stub).exists(), stub

    # Pure math helpers exist in fees.py with no private-key loader or HTTP client.
    for sym in (
        "effective_price_cents",
        "kalshi_fee_rate_cents",
        "kalshi_trading_fee_cents",
        "_series_fee_cache",
        "DEFAULT_FEE_MULTIPLIER",
        "warm_fees",
        "BookLevel",
        "OrderBook",
        "fill_budget",
        "walk_book",
        "net_odds_at",
        "parse_kalshi_orderbook",
    ):
        assert hasattr(k_fees, sym), sym
    for forbidden in ("_load_private_key", "_build_client", "get_orderbook_sync"):
        assert not hasattr(k_fees, forbidden), forbidden

    # No file under fly_trader/kalshi/ references the deleted vendor package.
    for p in (ROOT / "fly_trader" / "kalshi").glob("*.py"):
        src = p.read_text()
        assert "from .vendor" not in src and "kalshi.vendor" not in src, p.name


# =====================================================================
# RET-K01: Below-line triggered rows tracked & resolved; _restore_tags slices self.idx
# =====================================================================


def test_ret_k01_below_line_rows_resolve_and_restore_tags_slices_subset(db_conn, tmp_path, monkeypatch):
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(k_fly.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "EPOCHS", 2)
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    monkeypatch.setattr(config, "KALSHI_LIVE_ENABLED", False)
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 100.0)
    monkeypatch.setattr(k_fly, "graph", lambda: _graph())
    monkeypatch.setattr(k_fly, "_GRAPH", None)
    monkeypatch.setattr(k_session, "kalshi_fly_state_dir", lambda: tmp_path / "plastic_kalshi")
    monkeypatch.setattr(k_session, "kalshi_activity_dir", lambda: tmp_path / "activity_kalshi")

    ds = _ds(days=12, per_day=300)
    fly, info = _boot(ds, 10)
    # Set lines impossibly HIGH (+10.0) so EVERY triggered row is BELOW the line (w[0] == 0).
    for k in fly.lines:
        fly.lines[k] = 10.0
    info["lines"] = dict(fly.lines)
    info["gates_ok"] = True
    info["calibration"] = {"trades": 150, "mean": 0.02}
    _path, _sid = k_fly.save(fly, info)

    with transaction() as c:
        c.execute(
            "INSERT INTO ui_settings (key, value) VALUES ('kalshi_fly_replay', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (json.dumps({"passed": True, "data": k_fly.KALSHI_FLY_VERSION, "per_strategy": {k: {"alpha": 1e-3, "half_life_days": 3.0} for k in fly.strategies}}),),
        )
        for tbl in ("kalshi_markets", "kalshi_fly_scored", "kalshi_positions", "kalshi_orders"):
            c.execute(f"DELETE FROM {tbl} WHERE ticker LIKE 'W3K01-%'")
        c.execute("DELETE FROM ui_settings WHERE key = 'kalshi_fly_command'")

    book, why = k_session.try_start()
    assert book is not None, why
    m1 = datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc)
    close = m1 + timedelta(hours=2)
    metas = {"W3K01-1": k_feat.MarketMeta("W3K01-1", event_ticker="E1", category="politics", close_ts=close.timestamp(), maker_fee=0.0)}
    X = ds.X[:2].copy()
    keys = [("W3K01-1", "yes"), ("W3K01-1", "no")]
    for i in range(2):
        X[i, k_feat.KIDX["side_ask"]] = 75.0
        X[i, k_feat.KIDX["side_bid"]] = 73.0
        X[i, k_feat.KIDX["eff_price"]] = 76.0
    quotes = {"W3K01-1": (73.0, 75.0, 50.0, 50.0)}
    hold = np.full(2, close.timestamp() - (m1.timestamp() - 60.0))

    ctx1 = k_eng.KMinute(
        conn=db_conn, m0=m1 - timedelta(minutes=1), m1=m1, m1_epoch=m1.timestamp(),
        X=X, keys=keys, hold_s=hold, metas=metas, quotes=quotes, extremes={},
        n_rows=2, fresh=True, trade=True, engine=None,
    )
    book.on_minute(ctx1)
    out1 = book.after_minute(ctx1)
    # Zero picks (all below line), YET all triggered rows MUST be in pending!
    assert out1["picks"] == 0
    assert out1["pending"] > 0
    pending_db = db_conn.execute(
        "SELECT count(*) AS n FROM kalshi_fly_scored WHERE ticker = 'W3K01-1' AND state = 'pending'"
    ).fetchone()["n"]
    assert pending_db == out1["pending"]

    # Settle the market: ALL below-line rows leave 'pending', clear x=NULL, and do NOT mutate D (w == 0).
    db_conn.execute("INSERT INTO kalshi_markets (ticker, status, result, source) VALUES ('W3K01-1', 'settled', 'yes', 'test')")
    d_before = float(book.bank.drift()[0])
    m2 = close + timedelta(minutes=5)
    ctx2 = k_eng.KMinute(
        conn=db_conn, m0=m2 - timedelta(minutes=1), m1=m2, m1_epoch=m2.timestamp(),
        X=np.zeros((0, len(k_feat.K_COLS)), np.float32), keys=[], hold_s=np.zeros(0),
        metas=metas, quotes=quotes, extremes={}, n_rows=0, fresh=True, trade=True, engine=None,
    )
    book.on_minute(ctx2)
    out2 = book.after_minute(ctx2)
    assert out2["pending"] == 0
    assert out2["learned"]["n"] == 0
    assert out2["learned"]["resolved"] == pending_db
    assert float(book.bank.drift()[0]) == pytest.approx(d_before)
    still_pending = db_conn.execute(
        "SELECT count(*) AS n FROM kalshi_fly_scored WHERE ticker = 'W3K01-1' AND (state = 'pending' OR x IS NOT NULL)"
    ).fetchone()["n"]
    assert still_pending == 0

    # Verify _restore_tags slices X[:, self.idx] matching a strict subset of K_COLS!
    subset_cols = list(k_feat.K_COLS[:5])
    subset_idx = np.asarray([k_feat.K_COLS.index(c) for c in subset_cols], dtype=int)
    seen_shapes = []
    fake_book = object.__new__(k_session.KalshiFlyBook)
    fake_book.boot_id = book.boot_id
    fake_book.names = ["ev"]
    fake_book.arms = {"ev": "taker"}
    fake_book.idx = subset_idx
    fake_book.pending = plastic.PendingTags(n_kc=4, k_active=2)
    fake_book.watch = {}

    def _fake_parts_all(X_in):
        seen_shapes.append(X_in.shape)
        assert X_in.shape[1] == len(subset_cols)
        B = X_in.shape[0]
        return torch.zeros(B, 1), torch.zeros(B, 2), torch.ones(B, 4)

    fake_book.fly = SimpleNamespace(parts_all=_fake_parts_all)
    db_conn.execute(
        "INSERT INTO kalshi_fly_scored (ts, ticker, side, strategy, x, score, frozen_score, line, frozen_line, due_ts, state, bootstrap_id) "
        "VALUES (%s, 'W3K01-SUB', 'yes', 'ev', %s, 0.05, 0.05, 0.02, 0.02, %s, 'pending', %s)",
        (m1, X[0].tolist(), close, book.boot_id),
    )
    fake_book._restore_tags(db_conn)
    assert seen_shapes == [(1, 5)]
    assert len(fake_book.pending) == 1
    assert fake_book.watch["W3K01-SUB"] == 1

    book.finish()
    with transaction() as c:
        for tbl in ("kalshi_markets", "kalshi_fly_scored"):
            c.execute(f"DELETE FROM {tbl} WHERE ticker LIKE 'W3K01-%'")


# =====================================================================
# RET-K02: kalshi/fly_replay.py propagates D end-to-end (parts_all + y_pred)
# =====================================================================


def test_ret_k02_kalshi_fly_replay_propagates_D_end_to_end(monkeypatch):
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(k_fly.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(k_replay.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_selector, "EPOCHS", 2)

    ds = _ds(days=14, per_day=60, seed=4, settle_h=2.0)
    fly, boot = _boot(ds, 9)
    # Lower lines so plastic updates fire early and D becomes non-zero.
    for k in fly.lines:
        fly.lines[k] = -1.0

    parts_calls_with_D = 0
    orig_parts_all = fly.parts_all

    def spy_parts_all(X, D=None):
        nonlocal parts_calls_with_D
        if D is not None and bool((D != 0).any()):
            parts_calls_with_D += 1
        return orig_parts_all(X, D=D)

    y_pred_received = []
    orig_update = plastic.PlasticBank.update

    def spy_update(self, tags, r, t, pathway="outcome", y_pred=None):
        y_pred_received.append(y_pred)
        return orig_update(self, tags, r, t, pathway=pathway, y_pred=y_pred)

    monkeypatch.setattr(fly, "parts_all", spy_parts_all)
    monkeypatch.setattr(plastic.PlasticBank, "update", spy_update)

    k_replay.run(
        ds=ds, fly=fly, boot=boot, start_day=9,
        configs=[(0.0, math.inf), (3e-3, 7.0)], save_verdict=False,
    )
    assert parts_calls_with_D > 0, "expected end-to-end fly.parts_all(..., D=bank.D[c]) calls once D != 0"
    assert y_pred_received and all(yp is not None for yp in y_pred_received), "expected propagated y_pred passed to PlasticBank.update"


# =====================================================================
# RET-K03: order_facts() sums BOTH taker and maker costs & fees
# =====================================================================


def test_ret_k03_order_facts_sums_taker_and_maker_costs_and_fees():
    # Maker-only order with taker fields explicitly zero ("0.0000" / 0): must NOT drop maker cost/fees!
    f_maker = k_live.order_facts({
        "order_id": "o-m", "status": "executed", "side": "yes",
        "fill_count_fp": "3.00", "remaining_count_fp": "0.00",
        "taker_fill_cost_dollars": "0.0000", "maker_fill_cost_dollars": "2.0700",
        "taker_fees_dollars": "0.0000", "maker_fees_dollars": "0.0200",
    })
    assert f_maker["cost_cents"] == pytest.approx(207.0)
    assert f_maker["fee_cents"] == pytest.approx(2.0)

    # Hybrid order (partial taker + partial maker fill) in dollars: must sum BOTH!
    f_hybrid = k_live.order_facts({
        "order_id": "o-h", "status": "executed", "side": "yes",
        "fill_count_fp": "5.00", "remaining_count_fp": "0.00",
        "taker_fill_cost_dollars": "1.0000", "maker_fill_cost_dollars": "1.4400",
        "taker_fees_dollars": "0.0400", "maker_fees_dollars": "0.0100",
    })
    assert f_hybrid["cost_cents"] == pytest.approx(244.0)
    assert f_hybrid["fee_cents"] == pytest.approx(5.0)

    # Integer cents variant with taker=0 and maker>0.
    f_int = k_live.order_facts({
        "order_id": "o-i", "status": "executed", "side": "yes",
        "fill_count": 2, "remaining_count": 0,
        "taker_fill_cost": 0, "maker_fill_cost": 120,
        "taker_fees": 0, "maker_fees": 3,
    })
    assert f_int["cost_cents"] == pytest.approx(120.0)
    assert f_int["fee_cents"] == pytest.approx(3.0)


# =====================================================================
# RET-K04: Accumulate partial liquidation -> close/settle; maker_fills delta
# =====================================================================


def test_ret_k04_partial_liquidation_accumulates_pnl_and_maker_fills_uses_delta(db_conn, monkeypatch):
    _clean_kalshi_tables(db_conn)
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 100.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 5.0)
    run, beat, m1 = _beat(db_conn)

    # 1. Partial liquidation -> final close via liquidate() accumulates payout_cents and realized_cents.
    pid1 = k_paper.open_position(
        db_conn, book=k_live.BOOKS["taker"], ticker="PLIQ-1", side="yes",
        contracts=10.0, cost_cents=500.0, fee_cents=10.0, avg_price=50.0,
        decision_id=None, order_id="o-pliq-1", strategy="ev", arm="taker", score=0.1, line=0.0, ts=m1,
    )

    class PartialLiqRest:
        def __init__(self, fill_qtys, prefix="liq"):
            self.fill_qtys = list(fill_qtys)
            self.prefix = prefix
            self.n = 0

        def create_order(self, ticker, side, price_cents, count, **kw):
            self.n += 1
            q = self.fill_qtys.pop(0)
            return {
                "order_id": f"{self.prefix}-{self.n}", "status": "executed",
                "fill_count_fp": f"{q:.2f}", "remaining_count_fp": f"{count - q:.2f}",
                "taker_fill_cost_dollars": f"{q * price_cents / 100.0:.4f}",
                "taker_fees_dollars": "0.0200",
            }

    rest1 = PartialLiqRest([4.0, 6.0], prefix="liq1")
    mirror1 = k_live.KalshiLiveMirror(rest=rest1)
    ctx_liq1 = SimpleNamespace(conn=db_conn, m1=m1, m1_epoch=m1.timestamp(), quotes={"PLIQ-1": (40.0, 42.0)})
    assert mirror1.liquidate(db_conn, ctx_liq1, run, beat) == 1
    mid_row = db_conn.execute("SELECT status, contracts, cost_cents, fee_cents, payout_cents, realized_cents FROM kalshi_positions WHERE id = %s", (pid1,)).fetchone()
    # Partial sell 4 @ 40c splits into a child 'closed' row (payout=160, cost=200, fee=4, exit_fee=2 -> realized=-46c)
    # while leaving the remaining 6-contract open parent row cleanly un-polluted (MED-39).
    assert mid_row["status"] == "open" and mid_row["contracts"] == pytest.approx(6.0)
    assert mid_row["cost_cents"] == pytest.approx(300.0) and mid_row["fee_cents"] == pytest.approx(6.0)
    assert mid_row["payout_cents"] is None and mid_row["realized_cents"] is None
    child1 = db_conn.execute(
        "SELECT status, contracts, cost_cents, fee_cents, payout_cents, realized_cents FROM kalshi_positions WHERE ticker = 'PLIQ-1' AND status = 'closed'"
    ).fetchone()
    assert child1 is not None and child1["contracts"] == pytest.approx(4.0)
    assert child1["payout_cents"] == pytest.approx(160.0) and child1["realized_cents"] == pytest.approx(-46.0)
    assert k_paper.realized_cents(db_conn, k_live.BOOKS["taker"]) == pytest.approx(-46.0)

    # Final liquidation of remaining 6 @ 45c = 270c proceeds, cost_part=300, fee_part=6, exit_fee=2 -> realized2 = -38c.
    ctx_liq2 = SimpleNamespace(conn=db_conn, m1=m1 + timedelta(minutes=1), m1_epoch=m1.timestamp() + 60, quotes={"PLIQ-1": (45.0, 47.0)})
    assert mirror1.liquidate(db_conn, ctx_liq2, run, beat) == 1
    final_row = db_conn.execute("SELECT status, payout_cents, realized_cents FROM kalshi_positions WHERE id = %s", (pid1,)).fetchone()
    assert final_row["status"] == "closed"
    assert final_row["payout_cents"] == pytest.approx(270.0)
    assert final_row["realized_cents"] == pytest.approx(-38.0)
    totals1 = db_conn.execute(
        "SELECT SUM(payout_cents) AS p, SUM(realized_cents) AS r, SUM(cost_cents) AS c, SUM(fee_cents) AS f "
        "FROM kalshi_positions WHERE ticker = 'PLIQ-1' AND status <> 'open'"
    ).fetchone()
    # Total conservation across split rows: proceeds = 160+270 = 430; total cost+fees = 500+10+2+2 = 514; total realized = 430-514 = -84c!
    assert totals1["p"] == pytest.approx(430.0) and totals1["r"] == pytest.approx(-84.0)
    assert totals1["c"] == pytest.approx(500.0) and totals1["f"] == pytest.approx(10.0)

    # 2. Partial liquidation -> final settlement via paper.settle() conserves total PnL across split rows!
    pid2 = k_paper.open_position(
        db_conn, book=k_live.BOOKS["taker"], ticker="PLIQ-2", side="yes",
        contracts=10.0, cost_cents=500.0, fee_cents=10.0, avg_price=50.0,
        decision_id=None, order_id="o-pliq-2", strategy="ev", arm="taker", score=0.1, line=0.0, ts=m1,
    )
    rest2 = PartialLiqRest([4.0], prefix="liq2")
    mirror2 = k_live.KalshiLiveMirror(rest=rest2)
    ctx_liq_s = SimpleNamespace(conn=db_conn, m1=m1, m1_epoch=m1.timestamp(), quotes={"PLIQ-2": (40.0, 42.0)})
    assert mirror2.liquidate(db_conn, ctx_liq_s, run, beat) == 1
    # Remaining 6 contracts settle winning YES (+600c payout, cost=300, fee=6 -> realized2=+294c).
    k_paper.settle(db_conn, book=k_live.BOOKS["taker"], results={"PLIQ-2": "yes"}, ts=m1 + timedelta(hours=1), run_id=run, beat_id=beat)
    settled_row = db_conn.execute("SELECT status, payout_cents, realized_cents FROM kalshi_positions WHERE id = %s", (pid2,)).fetchone()
    assert settled_row["status"] == "settled"
    assert settled_row["payout_cents"] == pytest.approx(600.0)
    assert settled_row["realized_cents"] == pytest.approx(294.0)
    totals2 = db_conn.execute(
        "SELECT SUM(payout_cents) AS p, SUM(realized_cents) AS r FROM kalshi_positions WHERE ticker = 'PLIQ-2' AND status <> 'open'"
    ).fetchone()
    # Total conservation: payout = 160+600 = 760; cost+fees = 500+10+2 = 512; realized = -46 + 294 = +248c!
    assert totals2["p"] == pytest.approx(760.0)
    assert totals2["r"] == pytest.approx(248.0)

    # 3. maker_fills() incremental delta against kalshi_orders.fill_count after partial liquidation!
    db_conn.execute(
        "INSERT INTO kalshi_orders (book, order_id, ticker, side, action, price_cents, count, tif, post_only, status, fill_count, remaining, subaccount) "
        "VALUES (%s, 'mk-delta-1', 'MKD-1', 'yes', 'buy', 50, 10, 'good_till_canceled', true, 'resting', 0, 10, 7)",
        (k_live.BOOKS["maker"],),
    )
    # Fill 1: 4 contracts @ 50c, fee 2c.
    db_conn.execute(
        "INSERT INTO kalshi_fills (trade_id, order_id, book, ticker, side, price_cents, count, fee_cents, is_taker, action, ts) "
        "VALUES ('mf-1', 'mk-delta-1', %s, 'MKD-1', 'yes', 50, 4, 2, false, 'buy', %s)",
        (k_live.BOOKS["maker"], m1),
    )
    mirror_mk = k_live.KalshiLiveMirror(rest=PartialLiqRest([2.0], prefix="liq3"))
    ctx_mk = SimpleNamespace(conn=db_conn, m1=m1, m1_epoch=m1.timestamp(), quotes={"MKD-1": (48.0, 50.0)})
    assert mirror_mk.maker_fills(db_conn, ctx_mk, run, beat) == 1
    p_after_f1 = k_paper.open_positions(db_conn, k_live.BOOKS["maker"])[0]
    assert p_after_f1["contracts"] == pytest.approx(4.0)
    o_after_f1 = db_conn.execute("SELECT fill_count, remaining, status FROM kalshi_orders WHERE order_id = 'mk-delta-1'").fetchone()
    assert o_after_f1["fill_count"] == pytest.approx(4.0) and o_after_f1["remaining"] == pytest.approx(6.0) and o_after_f1["status"] == "resting"

    # Partially liquidate 2 of those 4 open contracts -> open position drops to 2 contracts!
    assert mirror_mk.liquidate(db_conn, ctx_mk, run, beat) == 1
    p_after_liq = k_paper.open_positions(db_conn, k_live.BOOKS["maker"])[0]
    assert p_after_liq["contracts"] == pytest.approx(2.0)

    # Fill 2: remaining 6 contracts @ 50c, fee 3c arrive on the SAME resting order!
    db_conn.execute(
        "INSERT INTO kalshi_fills (trade_id, order_id, book, ticker, side, price_cents, count, fee_cents, is_taker, action, ts) "
        "VALUES ('mf-2', 'mk-delta-1', %s, 'MKD-1', 'yes', 50, 6, 3, false, 'buy', %s)",
        (k_live.BOOKS["maker"], m1 + timedelta(seconds=30)),
    )
    assert mirror_mk.maker_fills(db_conn, ctx_mk, run, beat) == 1
    p_after_f2 = k_paper.open_positions(db_conn, k_live.BOOKS["maker"])[0]
    # MUST be 2 (remaining after partial liq) + 6 (delta fill) = 8 contracts, NEVER overwritten to cumulative 10!
    assert p_after_f2["contracts"] == pytest.approx(8.0)
    assert p_after_f2["cost_cents"] == pytest.approx(100.0 + 300.0)
    assert p_after_f2["fee_cents"] == pytest.approx(1.0 + 3.0)
    o_after_f2 = db_conn.execute("SELECT fill_count, remaining, status FROM kalshi_orders WHERE order_id = 'mk-delta-1'").fetchone()
    assert o_after_f2["fill_count"] == pytest.approx(10.0) and o_after_f2["remaining"] == pytest.approx(0.0) and o_after_f2["status"] == "filled"
    # Re-running maker_fills with no new fills is a clean no-op!
    assert mirror_mk.maker_fills(db_conn, ctx_mk, run, beat) == 0


# =====================================================================
# RET-K05: Empty-book 0/100 & crossed ticker rejection + _maker_filled bounds
# =====================================================================


def test_ret_k05_rejects_empty_book_and_crossed_tickers_and_enforces_maker_filled_bounds(db_conn):
    agg = k_stream.Aggregator()
    t0 = 1790089800.0
    # Valid quote establishes ask_low=55, bid_high=50.
    agg.ingest({"type": "ticker", "msg": {"market_ticker": "W3K05-1", "yes_bid_dollars": "0.5000", "yes_ask_dollars": "0.5500", "ts": int(t0 + 5)}})
    # Empty-book 0.0000 / 1.0000, all-zero 0.0000 / 0.0000, and crossed 0.6000 / 0.5500 or 0.5200 / 0.5200 MUST be rejected!
    agg.ingest({"type": "ticker", "msg": {"market_ticker": "W3K05-1", "yes_bid_dollars": "0.0000", "yes_ask_dollars": "1.0000", "ts": int(t0 + 10)}})
    agg.ingest({"type": "ticker", "msg": {"market_ticker": "W3K05-1", "yes_bid_dollars": "0.0000", "yes_ask_dollars": "0.0000", "ts": int(t0 + 11)}})
    agg.ingest({"type": "ticker", "msg": {"market_ticker": "W3K05-1", "yes_bid_dollars": "1.0000", "yes_ask_dollars": "1.0000", "ts": int(t0 + 12)}})
    agg.ingest({"type": "ticker", "msg": {"market_ticker": "W3K05-1", "yes_bid_dollars": "0.6000", "yes_ask_dollars": "0.5500", "ts": int(t0 + 13)}})
    agg.ingest({"type": "ticker", "msg": {"market_ticker": "W3K05-1", "yes_bid_dollars": "0.5200", "yes_ask_dollars": "0.5200", "ts": int(t0 + 14)}})
    row = agg.minutes[int(t0)]["W3K05-1"]
    assert row.ask_low == pytest.approx(55.0)
    assert row.bid_high == pytest.approx(50.0)
    assert agg.stats["dropped_bad_quote"] == 5

    # One-sided book with valid ask 53c and empty bid 0.0000: updates ask_low=53 without corrupting bid_high!
    agg.ingest({"type": "ticker", "msg": {"market_ticker": "W3K05-1", "yes_bid_dollars": "0.0000", "yes_ask_dollars": "0.5300", "ts": int(t0 + 20)}})
    assert row.ask_low == pytest.approx(53.0)
    assert row.bid_high == pytest.approx(50.0)
    assert math.isnan(row.yes_bid) and row.yes_ask == pytest.approx(53.0)

    # _maker_filled() ignores sentinel 0 / 100 rows already in kalshi_minutes!
    db_conn.execute("DELETE FROM kalshi_minutes WHERE ticker = 'W3K05-DB'")
    t_dec = datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc)
    # Sentinel yes_ask_low=0, yes_bid_high=100, yes_sold_low=0, yes_bought_high=100 would trigger phantom fills if unfiltered!
    db_conn.execute(
        "INSERT INTO kalshi_minutes (ticker, ts, yes_bid, yes_ask, yes_ask_low, yes_bid_high, yes_sold_low, yes_bought_high) "
        "VALUES ('W3K05-DB', %s, 50, 55, 0, 100, 0, 100)",
        (t_dec + timedelta(minutes=2),),
    )
    book = object.__new__(k_session.KalshiFlyBook)
    x = np.zeros(len(k_feat.K_COLS), dtype=np.float32)
    x[k_feat.KIDX["side_bid"]] = 50.0
    x[k_feat.KIDX["side_ask"]] = 55.0
    close_ts = (t_dec + timedelta(hours=4)).timestamp()
    assert book._maker_filled(db_conn, "W3K05-DB", "yes", t_dec.timestamp(), x, close_ts) is False
    assert book._maker_filled(db_conn, "W3K05-DB", "no", t_dec.timestamp(), x, close_ts) is False
    # Add a legitimate fill extreme (yes_ask_low=51 <= rest 51): NOW YES fills cleanly!
    db_conn.execute(
        "INSERT INTO kalshi_minutes (ticker, ts, yes_bid, yes_ask, yes_ask_low, yes_bid_high) "
        "VALUES ('W3K05-DB', %s, 49, 51, 51, 49)",
        (t_dec + timedelta(minutes=3),),
    )
    assert book._maker_filled(db_conn, "W3K05-DB", "yes", t_dec.timestamp(), x, close_ts) is True
    db_conn.execute("DELETE FROM kalshi_minutes WHERE ticker = 'W3K05-DB'")


# =====================================================================
# RET-K07: Maker-only startup balance fetch, ceiled fees & collateral, single active side
# =====================================================================


def test_ret_k07_maker_startup_balance_ceiled_fees_and_single_active_side(db_conn, monkeypatch):
    _clean_kalshi_tables(db_conn)
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 100.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 5.0)
    monkeypatch.setattr(config, "KALSHI_TAKER_LIVE", True)
    monkeypatch.setattr(config, "KALSHI_MAKER_LIVE", True)
    monkeypatch.setattr(config, "KALSHI_MAKER_QUIET_MIN", 30.0)
    monkeypatch.setattr(config, "KALSHI_MAKER_TTL_H", 6.0)
    run, beat, m1 = _beat(db_conn)
    now = m1.timestamp()
    did1 = db_conn.execute(
        "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) VALUES (%s,%s,%s,'K7A','yes','kalshi_maker_post',1.0,false) RETURNING id",
        (beat, run, m1),
    ).fetchone()["id"]
    did2 = db_conn.execute(
        "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) VALUES (%s,%s,%s,'K7A','no','kalshi_maker_post',1.0,false) RETURNING id",
        (beat, run, m1),
    ).fetchone()["id"]

    # 1. Maker-only startup fetches exchange balance and enforces cash floor + ceiled maker fees + single side per ticker!
    class CapRest:
        def __init__(self, bal_str="5.50", fail_bal=False):
            self.bal_str = bal_str
            self.fail_bal = fail_bal
            self.calls = []
            self.n = 0

        def balance(self, sub=None):
            self.calls.append(("balance", sub))
            if self.fail_bal:
                raise RuntimeError("balance down")
            return {"balance_dollars": self.bal_str}

        def create_order(self, ticker, side, price_cents, count, **kw):
            self.n += 1
            self.calls.append(("create", ticker, side, price_cents, count))
            return {"order_id": f"mk7-{self.n}", "status": "resting", "fill_count_fp": "0.00", "remaining_count_fp": f"{count:.2f}"}

    # Cash = $5.50, floor = $5.00 -> room = 50c.
    # Order wants 1 contract @ 50c with maker_fee=True -> ceiled fee = 1c -> total 51c > 50c room -> MUST be skipped!
    rest_tight = CapRest(bal_str="5.50")
    mirror_tight = k_live.KalshiLiveMirror(rest=rest_tight)
    ctx_k7 = SimpleNamespace(conn=db_conn, m0=m1 - timedelta(minutes=1), m1=m1, m1_epoch=now, quotes={"K7A": (40.0, 50.0)}, metas={})
    out_tight = mirror_tight.orders(
        ctx_k7, run_id=run, beat_id=beat, taker_entries=[],
        maker_plan={"posted": [{"decision_id": did1, "ticker": "K7A", "side": "yes", "price_cents": 50, "count": 5, "maker_fee": True, "expiration_ts": now + 3600}], "cancels": []},
    )
    assert ("balance", 7) in rest_tight.calls
    assert out_tight["maker"]["posted"] == 0 and out_tight["maker"]["skipped"] == [("K7A", "cash")]

    # If balance fetch fails at startup (cash_cents stays None), maker MUST fail closed (not post uncapped)!
    rest_fail = CapRest(fail_bal=True)
    mirror_fail = k_live.KalshiLiveMirror(rest=rest_fail)
    out_fail = mirror_fail.orders(
        ctx_k7, run_id=run, beat_id=beat, taker_entries=[],
        maker_plan={"posted": [{"decision_id": did1, "ticker": "K7A", "side": "yes", "price_cents": 41, "count": 2, "maker_fee": False, "expiration_ts": now + 3600}], "cancels": []},
    )
    assert out_fail["maker"]["posted"] == 0 and out_fail["maker"]["skipped"] == [("K7A", "cash unknown")]

    # Same-minute non-crossing YES + NO posts for same ticker in live maker(): ONLY first side posts (held.add)!
    rest_ok = CapRest(bal_str="100.00")
    mirror_ok = k_live.KalshiLiveMirror(rest=rest_ok)
    out_single = mirror_ok.orders(
        ctx_k7, run_id=run, beat_id=beat, taker_entries=[],
        maker_plan={
            "posted": [
                {"decision_id": did1, "ticker": "K7A", "side": "yes", "price_cents": 41, "count": 2, "maker_fee": False, "expiration_ts": now + 3600},
                {"decision_id": did2, "ticker": "K7A", "side": "no", "price_cents": 51, "count": 2, "maker_fee": False, "expiration_ts": now + 3600},
            ],
            "cancels": [],
        },
    )
    assert out_single["maker"]["posted"] == 1
    assert out_single["maker"]["skipped"] == [("K7A", "held")]

    # Taker sizing accounts for BOTH resting maker collateral AND ceiled taker fee!
    # Existing resting maker order on K7A holds 2 * 41c = 82c; cash=$6.33 (633c), floor=$5.00 (500c):
    # avail above floor after resting collateral = 633 - 82 - 500 = 51c.
    # Taker buy @ 50c has marginal fee 1.75c -> ceiled 1-contract fee = 2c -> total 52c > 51c -> MUST skip!
    did_tk = db_conn.execute(
        "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) VALUES (%s,%s,%s,'K7T','yes','kalshi_taker_enter',0.5,false) RETURNING id",
        (beat, run, m1),
    ).fetchone()["id"]
    rest_tk = CapRest(bal_str="6.33")
    mirror_tk = k_live.KalshiLiveMirror(rest=rest_tk)
    out_tk = mirror_tk.orders(
        ctx_k7, run_id=run, beat_id=beat,
        taker_entries=[{"ticker": "K7T", "side": "yes", "contracts": 2, "limit_price_cents": 50, "vwap_cents": 51.75, "cost_cents": 104, "decision_id": did_tk, "edge": 0.1, "line": 0.0, "strategy": "ev"}],
        maker_plan={"posted": [], "cancels": []},
    )
    assert out_tk["taker"]["entered"] == 0 and out_tk["taker"]["skipped"] == [("K7T", "cash")]

    # 2. Paper maker.decide_plan enforces single active side per ticker even for NON-CROSSING quotes (41 + 51 = 92 < 100)!
    db_conn.execute("DELETE FROM kalshi_orders")
    book = k_paper.BOOKS["maker"]
    table = [{"lo": 0.0, "n": 50, "mean": 0.05, "win": 0.7, "kelly": 0.10}]
    metas = {"WIDE-1": k_feat.MarketMeta("WIDE-1", close_ts=now + 2 * 86400, maker_fee=0.0)}
    # Wide spread quote (40, 50): YES rest = 41, NO bid=50 ask=60 -> NO rest = 51 -> 41 + 51 = 92 < 100 (non-crossing!).
    d1 = k_maker.plan(
        db_conn, book=book, run_id=run, beat_id=beat, ts=m1, now=now,
        picks=[
            {"ticker": "WIDE-1", "side": "yes", "p": 0.60, "edge": 0.08, "line": 0.02, "table": table, "strategy": "ev"},
            {"ticker": "WIDE-1", "side": "no", "p": 0.60, "edge": 0.05, "line": 0.02, "table": table, "strategy": "ev"},
        ],
        quotes={"WIDE-1": (40.0, 50.0)}, metas=metas,
    )
    assert len(d1["posted"]) == 1 and d1["posted"][0]["side"] == "yes"
    assert len(k_maker.resting(db_conn, book)) == 1

    # Next minute: NO alone picked (still non-crossing against resting YES @ 41c): resting YES MUST be canceled before NO posts!
    d2 = k_maker.plan(
        db_conn, book=book, run_id=run, beat_id=beat, ts=m1, now=now + 60,
        picks=[{"ticker": "WIDE-1", "side": "no", "p": 0.65, "edge": 0.10, "line": 0.02, "table": table, "strategy": "ev"}],
        quotes={"WIDE-1": (40.0, 50.0)}, metas=metas,
    )
    assert d2["canceled"] == 1 and len(d2["posted"]) == 1 and d2["posted"][0]["side"] == "no"
    rest_rows = k_maker.resting(db_conn, book)
    assert [(r["side"], int(r["price_cents"])) for r in rest_rows] == [("no", 51)]


# =====================================================================
# RET-K08: V2 'ask' -> 'no', winning-side settlement pro-ration, HTTP 404 close
# =====================================================================


def test_ret_k08_v2_ask_orphan_winning_side_proration_and_404_reconcile(db_conn, monkeypatch):
    _clean_kalshi_tables(db_conn)
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    run, beat, m1 = _beat(db_conn)

    # 1. V2 resting orphan with side='ask' and price='0.3500' (YES price 35c) MUST adopt as side='no' @ 65c!
    class ReconcileRest:
        def orders(self, status=None, subaccount=None, **kw):
            if status == "resting":
                return [{
                    "order_id": "ex-v2-ask", "client_order_id": "fly-orphan-ask",
                    "ticker": "V2-ASK-1", "side": "ask", "price": "0.3500",
                    "status": "resting", "fill_count_fp": "0.00", "remaining_count_fp": "4.00",
                }]
            return []

        def order(self, oid):
            raise k_client.KalshiApiError("GET", f"/portfolio/orders/{oid}", 404, {"message": "order not found"})

        def fills(self, sub=None, **kw):
            return []

        def settlements(self, sub=None, **kw):
            # 5 winning YES contracts settled at $5.00 revenue, $0.10 fee.
            return [{"ticker": "PRO-1", "market_result": "yes", "revenue_dollars": "5.00", "fee_dollars": "0.10"}]

    mirror = k_live.KalshiLiveMirror(rest=ReconcileRest())
    # Seed a stale resting order that will 404 during reconcile().
    db_conn.execute(
        "INSERT INTO kalshi_orders (book, order_id, client_order_id, ticker, side, action, price_cents, count, tif, post_only, status, remaining, subaccount) "
        "VALUES (%s, 'ord-404', 'fly-404', 'GONE-1', 'yes', 'buy', 50, 2, 'good_till_canceled', true, 'resting', 2, 7)",
        (k_live.BOOKS["maker"],),
    )
    rec = mirror.reconcile(db_conn, now_s=m1.timestamp())
    assert rec["closed"] == 1
    row_404 = db_conn.execute("SELECT status, remaining, error FROM kalshi_orders WHERE order_id = 'ord-404'").fetchone()
    assert row_404["status"] == "canceled" and row_404["remaining"] == pytest.approx(0.0) and "404" in (row_404["error"] or "")

    adopted_ask = db_conn.execute("SELECT side, price_cents, count, status FROM kalshi_orders WHERE order_id = 'ex-v2-ask'").fetchone()
    assert adopted_ask is not None
    assert adopted_ask["side"] == "no"
    assert adopted_ask["price_cents"] == 65
    assert adopted_ask["count"] == pytest.approx(4.0)

    # 2. Winning-side-only settlement pro-ration:
    #    live_kalshi_taker holds 5 YES (winning), live_kalshi_maker holds 5 NO (losing) on PRO-1 -> settles YES for 500c!
    #    Taker MUST receive 100% of 500c revenue (not 50% = 250c!), maker receives 0c!
    k_paper.open_position(
        db_conn, book=k_live.BOOKS["taker"], ticker="PRO-1", side="yes",
        contracts=5.0, cost_cents=300.0, fee_cents=5.0, avg_price=60.0,
        decision_id=None, order_id="pro-t", strategy="ev", arm="taker", score=0.1, line=0.0, ts=m1,
    )
    k_paper.open_position(
        db_conn, book=k_live.BOOKS["maker"], ticker="PRO-1", side="no",
        contracts=5.0, cost_cents=200.0, fee_cents=2.0, avg_price=40.0,
        decision_id=None, order_id="pro-m", strategy="ev", arm="maker", score=0.1, line=0.0, ts=m1,
    )
    ctx_s = SimpleNamespace(conn=db_conn, m1=m1, m1_epoch=m1.timestamp(), settled=lambda tks: {})
    assert mirror.settlements(db_conn, ctx_s, run, beat) == 2
    by_book = {
        r["book"]: r
        for r in db_conn.execute("SELECT book, payout_cents, realized_cents FROM kalshi_positions WHERE ticker = 'PRO-1'").fetchall()
    }
    assert by_book[k_live.BOOKS["taker"]]["payout_cents"] == pytest.approx(500.0)
    assert by_book[k_live.BOOKS["taker"]]["realized_cents"] == pytest.approx(500.0 - 300.0 - 5.0 - 10.0)
    assert by_book[k_live.BOOKS["maker"]]["payout_cents"] == pytest.approx(0.0)
    assert by_book[k_live.BOOKS["maker"]]["realized_cents"] == pytest.approx(-202.0)


# =====================================================================
# RET-K09: All 4 fly_calibrate.calibrate() calls pass return_cap=None
# =====================================================================


def test_ret_k09_all_kalshi_calibrate_calls_pass_return_cap_none():
    for rel in ("fly_trader/kalshi/fly.py", "fly_trader/kalshi/fly_session.py", "fly_trader/kalshi/fly_replay.py"):
        tree = ast.parse((ROOT / rel).read_text())
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "calibrate":
                calls.append(node)
        assert len(calls) == 2, f"expected 2 calibrate calls in {rel}, got {len(calls)}"
        for call in calls:
            kw = {k.arg: k.value for k in call.keywords}
            assert "return_cap" in kw, f"missing return_cap=None in {rel}:{call.lineno}"
            assert isinstance(kw["return_cap"], ast.Constant) and kw["return_cap"].value is None

    # Functional check: a binary longshot (+900% return at 10c) is NOT clipped to +300% under rule='match' with return_cap=None!
    ts = np.arange(10, dtype=np.float64) * 3600.0
    mint = np.array([f"M{i}" for i in range(10)], dtype=object)
    scores = np.linspace(0.05, 0.20, 10)
    rets = np.full(10, 9.0)  # +900% binary longshot return
    cal_unclipped = fly_calibrate.calibrate(ts, mint, 60.0, scores, rets, rule="match", target_trades=5, return_cap=None)
    cal_clipped = fly_calibrate.calibrate(ts, mint, 60.0, scores, rets, rule="match", target_trades=5)
    assert cal_unclipped.mean == pytest.approx(9.0)
    assert cal_clipped.mean == pytest.approx(3.0)


# =====================================================================
# RET-K10: Retention >= 12d, DB close_ts fallback, teacher_picks window, after_minute ordering
# =====================================================================


def test_ret_k10_retention_db_close_ts_teacher_window_and_after_minute(db_conn, monkeypatch):
    # 1. Retention default >= 12 (> 10d max hold).
    assert config.KALSHI_MINUTES_KEEP_DAYS >= 12

    # 2. _maker_filled loads close_ts from kalshi_markets when absent from ctx.metas (30m quiet window enforced!).
    db_conn.execute("DELETE FROM kalshi_minutes WHERE ticker = 'W3K10-Q'")
    db_conn.execute("DELETE FROM kalshi_markets WHERE ticker = 'W3K10-Q'")
    t_dec = datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc)
    close_dt = t_dec + timedelta(minutes=45)  # quiet window starts at 12:15!
    db_conn.execute(
        "INSERT INTO kalshi_markets (ticker, status, close_time, expected_expiration_time, source) "
        "VALUES ('W3K10-Q', 'settled', %s, %s, 'test')",
        (close_dt, close_dt),
    )
    # Price dips at 12:25 (INSIDE the 30-min quiet window [12:15..12:45]!): MUST NOT count as filled!
    db_conn.execute(
        "INSERT INTO kalshi_minutes (ticker, ts, yes_bid, yes_ask, yes_ask_low, yes_bid_high) "
        "VALUES ('W3K10-Q', %s, 45, 48, 48, 45)",
        (t_dec + timedelta(minutes=25),),
    )
    book = object.__new__(k_session.KalshiFlyBook)
    x = np.zeros(len(k_feat.K_COLS), dtype=np.float32)
    x[k_feat.KIDX["side_bid"]] = 50.0
    x[k_feat.KIDX["side_ask"]] = 54.0
    # Pass close_ts=None (simulating missing ctx.metas): DB lookup enforces quiet window -> False!
    assert book._maker_filled(db_conn, "W3K10-Q", "yes", t_dec.timestamp(), x, None) is False
    # Add a dip BEFORE quiet window (12:05 <= 12:15): NOW fills!
    db_conn.execute(
        "INSERT INTO kalshi_minutes (ticker, ts, yes_bid, yes_ask, yes_ask_low, yes_bid_high) "
        "VALUES ('W3K10-Q', %s, 45, 50, 50, 45)",
        (t_dec + timedelta(minutes=5),),
    )
    assert book._maker_filled(db_conn, "W3K10-Q", "yes", t_dec.timestamp(), x, None) is True
    db_conn.execute("DELETE FROM kalshi_minutes WHERE ticker = 'W3K10-Q'")
    db_conn.execute("DELETE FROM kalshi_markets WHERE ticker = 'W3K10-Q'")

    # 3. teacher.decide_all() runs ONLY in after_minute (never in on_minute/_score ahead of live orders),
    #    and teacher_picks stores actual settlement due_ts (not TTL-truncated t + 6h)!
    order_log: list[str] = []
    fb = object.__new__(k_session.KalshiFlyBook)
    fb.names = ["mk_ev"]
    fb.arms = {"mk_ev": "maker"}
    fb.teacher_picks = {}
    fb.teacher = SimpleNamespace(
        decide_all=lambda X, cols, ts: (order_log.append("teacher_decide_all"), {"mk_ev": {"allow": np.array([True])}})[1]
    )
    t_s = t_dec.timestamp()
    close_5d = t_s + 5 * 86400.0
    ctx_t = SimpleNamespace(
        X=np.zeros((1, len(k_feat.K_COLS)), dtype=np.float32),
        keys=[("W3K10-M", "yes")],
        t_start=t_s,
        hold_s=np.array([5 * 86400.0]),
        metas={"W3K10-M": k_feat.MarketMeta("W3K10-M", close_ts=close_5d)},
    )
    # Confirm _score does NOT reference teacher.decide_all at all (live money first!).
    assert "teacher.decide_all" not in inspect.getsource(k_session.KalshiFlyBook._score)
    assert "_record_teacher_picks" in inspect.getsource(k_session.KalshiFlyBook.after_minute)

    fb._record_teacher_picks(ctx_t)
    assert order_log == ["teacher_decide_all"]
    rec_tp = fb.teacher_picks["mk_ev"]
    assert len(rec_tp) == 1
    assert rec_tp[0][3] == pytest.approx(close_5d + k_session.LABEL_LAG_S)
    # Lockup hold for taken_idx stays capped at maker TTL (6h), while settlement due_ts is 5 days!
    assert rec_tp[0][2] == pytest.approx(config.KALSHI_MAKER_TTL_H * 3600.0)


# =====================================================================
# RET-K11: Settlement-horizon purge gap between sel_days and ev_days
# =====================================================================


def test_ret_k11_fly_replay_enforces_settlement_purge_gap():
    # Build 40-day corpus with 10-day contract holds (KALSHI_MAX_DAYS_TO_CLOSE=10).
    ds = _ds(days=40, per_day=20, seed=5, settle_h=24.0 * 10.0)
    order = np.argsort(ds.ts, kind="stable")
    scores = np.full((1, 1, len(order)), 0.05, dtype=np.float32)
    fake_fly = SimpleNamespace(lines={"ev": 0.0})

    out = k_replay._verdict(
        ds, order, ds.ts[order], live_from=0, scores=scores, line_log={},
        configs=[(0.0, math.inf)], bank=None, gov_counts={}, boot={},
        Sday=ds.days[0], save_verdict=False, secs=0.1, fly=fake_fly,
        names=["ev"], arms=["taker"], learn={},
    )
    assert out["purge_days"] >= 10
    assert out["selection_days"] is not None and out["evaluation_days"] is not None
    sel_end = date.fromisoformat(out["selection_days"][1])
    ev_start = date.fromisoformat(out["evaluation_days"][0])
    # Strictly > 10 days between sel_end and ev_start (at least 10 full calendar days purged!).
    assert (ev_start - sel_end).days > 10


# =====================================================================
# RET-K12: Cross-thread Aggregator _io_lock prevents dropped settlements & corrupted stats
# =====================================================================


def test_ret_k12_aggregator_threadsafe_settlements_quotes_and_stats(monkeypatch):
    agg = k_stream.Aggregator()
    t0 = 1790089800.0
    n_threads = 6
    per_thread = 100
    written_settlements: list[str] = []
    written_lock = threading.Lock()

    class FakeCur:
        def executemany(self, sql, rows):
            pass

    class FakeConn:
        def cursor(self):
            return FakeCur()

        def execute(self, sql, params=None):
            if "INSERT INTO kalshi_markets" in sql and params:
                with written_lock:
                    written_settlements.append(params[0])
            return SimpleNamespace(fetchone=lambda: None, fetchall=lambda: [])

    class FakeTx:
        def __enter__(self):
            return FakeConn()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(k_stream, "transaction", lambda: FakeTx())
    stop = threading.Event()
    errors: list[Exception] = []

    def flusher():
        try:
            while not stop.is_set():
                agg.write_settlements()
                agg.write_quotes()
                agg.pop_catalogue_todo(50)
                agg.stats_snapshot()
        except Exception as e:
            errors.append(e)

    def producer(tid: int):
        try:
            for i in range(per_thread):
                tk = f"THR-{tid}-{i}"
                agg.ingest({"type": "ticker", "msg": {"market_ticker": tk, "yes_bid_dollars": "0.4000", "yes_ask_dollars": "0.4500", "ts": int(t0 + (i % 50))}})
                agg.ingest({"type": "market_lifecycle_v2", "msg": {"market_ticker": tk, "event_type": "settled", "result": "yes", "settled_ts": int(t0 + 10)}})
                agg.ingest({"type": "market_lifecycle_v2", "msg": {"market_ticker": f"CAT-{tid}-{i}", "event_type": "created"}})
        except Exception as e:
            errors.append(e)

    f_threads = [threading.Thread(target=flusher) for _ in range(2)]
    p_threads = [threading.Thread(target=producer, args=(tid,)) for tid in range(n_threads)]
    for t in f_threads + p_threads:
        t.start()
    for t in p_threads:
        t.join()
    stop.set()
    for t in f_threads:
        t.join()
    # Final drain
    agg.write_settlements()
    agg.write_quotes()

    assert not errors, errors
    expected = n_threads * per_thread
    assert len(written_settlements) == expected
    assert len(set(written_settlements)) == expected
    snap = agg.stats_snapshot()
    assert snap["settled"] == expected
    assert snap["tickers"] == expected
    assert snap["lifecycle"] == 2 * expected


# =====================================================================
# RET-K13: pipeline segment, maker cancel collateral, features NO last,
#          mature strict taker_side, client validation/shard/docstring, decisions import
# =====================================================================


def test_ret_k13_pipeline_respects_stored_segment(monkeypatch):
    stored = {"run_requested": True, "fly_requested": True, "segment": "politics"}
    monkeypatch.setattr(k_mature, "build_complete", lambda: (True, "ok"))
    monkeypatch.setattr(k_pipe, "state", lambda: dict(stored))
    saved_history = []

    def fake_save(**kv):
        stored.update(kv)
        saved_history.append(dict(stored))
        return dict(stored)

    monkeypatch.setattr(k_pipe, "_save", fake_save)
    monkeypatch.setattr(k_pipe, "record_event", lambda *a, **kw: None)
    seen_sel, seen_fly = [], []
    monkeypatch.setattr(k_sel, "main", lambda stop_event=None, segment=None: (seen_sel.append(segment), {"snapshot_id": 11, "deployable": True, "deploy_reason": "ok"})[1])
    monkeypatch.setattr(k_fly, "main", lambda stop_event=None, segment=None: (seen_fly.append(segment), {"snapshot_id": 22})[1])
    monkeypatch.setattr(k_fly, "latest_current", lambda conn: {"id": 9})

    class FakeTx:
        def __enter__(self):
            return SimpleNamespace()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(k_pipe, "transaction", lambda: FakeTx())
    out = k_pipe.run()
    assert seen_sel == ["politics"]
    assert seen_fly == ["politics"]
    assert out["last_segment"] == "politics"
    assert out["segment"] is None


def test_ret_k13_maker_releases_collateral_on_cancel(db_conn, monkeypatch):
    _clean_kalshi_tables(db_conn)
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 10.0)       # 1000c cap -> slate cap 500c (50%)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 2.0)     # 200c floor
    monkeypatch.setattr(config, "KALSHI_MAX_SLATE_FRACTION", 0.50)
    monkeypatch.setattr(config, "KALSHI_MIN_PAYOUT_CENTS", 10)
    run, beat, m1 = _beat(db_conn)
    now = m1.timestamp()
    book = k_paper.BOOKS["maker"]
    # Existing resting order uses 500c (100% of slate cap!).
    db_conn.execute(
        "INSERT INTO kalshi_orders (book, ticker, side, action, price_cents, count, tif, post_only, status, remaining, expiration_ts) "
        "VALUES (%s, 'OLD-1', 'yes', 'buy', 50, 10, 'good_till_canceled', true, 'resting', 10, %s)",
        (book, m1 + timedelta(hours=3)),
    )
    table = [{"lo": 0.0, "n": 50, "mean": 0.05, "win": 0.7, "kelly": 0.20}]
    metas = {"NEW-1": k_feat.MarketMeta("NEW-1", close_ts=now + 2 * 86400, maker_fee=0.0)}
    # OLD-1 is no longer picked -> canceled -> releases 500c collateral -> NEW-1 MUST be posted in the SAME minute!
    d = k_maker.decide_plan(
        db_conn, book=book, run_id=run, beat_id=beat, ts=m1, now=now,
        picks=[{"ticker": "NEW-1", "side": "yes", "p": 0.70, "edge": 0.10, "line": 0.02, "table": table, "strategy": "ev"}],
        quotes={"NEW-1": (48.0, 52.0)}, metas=metas,
    )
    assert d["canceled"] == 1
    assert len(d["posted"]) == 1 and d["posted"][0]["ticker"] == "NEW-1" and d["posted"][0]["count"] >= 1


def test_ret_k13_features_no_last_nan_and_mature_strict_taker_side(tmp_path):
    # 1. features.py: when bar.last is NaN, NO side 'last' MUST be NaN (never YES mid!).
    st = k_feat.MarketState("TST-F")
    bar = k_feat.Bar(
        t_end=1790089860.0, yes_bid=78.0, yes_ask=82.0, last=float("nan"),
        bid_size=10.0, ask_size=10.0, volume=0.0, oi=500.0,
        taker_yes=0.0, taker_no=0.0, n_trades=0.0, max_trade=0.0, block=0.0,
    )
    st.append(bar)
    meta = k_feat.MarketMeta("TST-F", close_ts=1790089860.0 + 3600.0)
    f_no = st.features(1790089860.0, meta, "no")
    f_yes = st.features(1790089860.0, meta, "yes")
    assert math.isnan(f_no[k_feat.KIDX["last"]])
    assert math.isnan(f_yes[k_feat.KIDX["last"]])
    # When bar.last IS present (80c), YES last=80c and NO last=20c.
    st.append(bar._replace(t_end=1790089920.0, last=80.0))
    assert st.features(1790089920.0, meta, "yes")[k_feat.KIDX["last"]] == pytest.approx(80.0)
    assert st.features(1790089920.0, meta, "no")[k_feat.KIDX["last"]] == pytest.approx(20.0)

    # 2. mature.py: blank / NULL / unknown taker_side MUST NOT be counted as taker_no!
    c_path = tmp_path / "c.parquet"
    t_path = tmp_path / "t.parquet"
    t0 = 1790089800
    pq.write_table(pa.table({
        "end_ts": np.array([t0 + 60], np.int64),
        "yes_bid_close": [45.0], "yes_ask_close": [47.0], "price_close": [46.0],
        "volume": [10.0], "open_interest": [100.0],
    }), c_path)
    pq.write_table(pa.table({
        "ts": pa.array([datetime.fromtimestamp(t0 + k, timezone.utc) for k in (10, 15, 20, 25, 30)], pa.timestamp("ms", tz="UTC")),
        "count": [3.0, 4.0, 5.0, 6.0, 7.0],
        "taker_side": ["yes", "no", "", None, "unknown"],
        "is_block": [False, False, False, False, False],
    }), t_path)
    bars = k_mature.bars_from_files(str(c_path), str(t_path))
    assert len(bars) == 1
    assert bars[0].taker_yes == pytest.approx(3.0)
    assert bars[0].taker_no == pytest.approx(4.0)
    assert bars[0].n_trades == pytest.approx(2.0)


def test_ret_k13_client_validation_shard_failclosed_docstring_and_decisions_import(monkeypatch):
    # 1. fund() rejects usd <= 0, NaN, inf, bool, and sub-cent values.
    monkeypatch.setattr(config, "KALSHI_DEPRECATED", False)
    monkeypatch.setattr(config, "KALSHI_ENABLED", True)
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    for bad_usd in (0, -5.0, float("nan"), float("inf"), float("-inf"), 0.001, True):
        with pytest.raises(ValueError):
            k_client.fund(bad_usd)

    cli = k_client.KalshiRest(subaccount=1, base_url="http://127.0.0.1:9")
    for bad_amt in (0, -100, True):
        with pytest.raises(ValueError):
            cli.transfer_between_subaccounts(0, 1, bad_amt)
    for bad_cnt in (0, -2.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            cli.create_order("KXTEST-1", "yes", 50, bad_cnt, exchange_index=0)
        with pytest.raises(ValueError):
            cli.amend_order("o1", "KXTEST-1", "yes", 50, bad_cnt, "c1", exchange_index=0)

    # 2. exchange_index_of() MUST fail closed (never silently return 0) on lookup failure or missing field.
    monkeypatch.setattr(cli, "market", lambda tk: (_ for _ in ()).throw(k_client.KalshiApiError("GET", f"/markets/{tk}", 503, {"message": "down"})))
    with pytest.raises(k_client.KalshiApiError):
        cli.exchange_index_of("KXERR-1")
    monkeypatch.setattr(cli, "market", lambda tk: {"ticker": tk})  # missing exchange_index
    with pytest.raises(RuntimeError, match="missing exchange_index"):
        cli.exchange_index_of("KXMISS-1")

    # 3. client.py docstring accurately reflects V2 /portfolio/events/orders and has no vendor reference.
    doc = k_client.__doc__ or ""
    assert "/portfolio/events/orders" in doc
    assert "POST /portfolio/orders" not in doc
    assert "vendor" not in doc.lower()

    # 4. decisions.py no longer imports unused kc.
    assert not hasattr(k_dec, "kc")
