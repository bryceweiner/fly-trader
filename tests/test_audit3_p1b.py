"""Comprehensive offline regression tests for Audit 3 Wave 1 / Track P1-B.

Covers:
- HIGH-04: fly_live.idle() background reconcile/sweep outside worker.busy; mark_due() settles closes and reads
  bounded wallet balance BEFORE opening Postgres tx or acquiring positions row locks.
- CRIT-03 & HIGH-21 (mirror side): _unsettled_buy_mints includes Solana 'confirmed' orders lacking a verified fill,
  and LiveMirrorBase._minute folds _unsettled_buy_mints into held_mints for regular entries, retries, and adds.
- HIGH-05: live_mirror.gap() excludes aborted/zero-cost/null-realized rows in SQL before LIMIT, and
  LiveMirrorBase.gap() defaults to days=None so slow-cadence books still evaluate trailing GAP_TRADES.
- HIGH-26, MED-03, MED-26: FlyBook._learn/_decide_autonomous/_decide/_score unconditionally call decay_to(now);
  FlyBook pre-handover fallback passes chain-scoped selector kind and flat=False; _apply_plastic_init sets _fill_rate_x.
- MED-02, MED-33, LOW-04, CLEAN-04: RhMrBook registers kind='rh_mr' in runs, splits live_phase vs paper_phase in
  MinuteEngine, gates live SL/TP on ENTRY_MAX_LAG_S, sanitizes non-finite mark prices via ledger.record_wealth_mark,
  sets expire_s = sig_end + 3600, and removes dead _atomic_write_json / _last_check / config.RH_MR_LIVE_ENABLED.
- MED-04: crash_exit.Watch._refresh() & observe() anchor high across ALL open books' entries within WINDOW_S.
- MED-29: ops/book_stats.closed_summary() uses COALESCE(initial_cost_sol, cost_sol) for partial exits; money_summary()
  zeros stale exposure when n_open == 0 and includes open partial realized P&L in paper realized (keeping closed_pnl exact).
"""
from __future__ import annotations

import inspect
import json
import math
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fly_trader import config, markets
from fly_trader.agent import (
    crash_exit,
    fly_live,
    fly_session,
    handover,
    live_first,
    live_mirror,
    minute_engine,
    rh_mr_session,
)
from fly_trader.brain import plastic
from fly_trader.chain.balances import Snapshot
from fly_trader.db.connection import transaction
from fly_trader.execution import broker_live, ledger, worker
from fly_trader.ops import book_stats
from fly_trader.rh import mr_1h

T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
LAM = config.LAMPORTS_PER_SOL


def _fresh(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# HIGH-04: fly_live.idle() background reconcile/sweep & mark_due() pre-tx RPC
# ---------------------------------------------------------------------------

def test_idle_reconcile_and_mark_do_not_block_exits_or_tx(db_conn, monkeypatch):
    monkeypatch.setattr(live_first, "mid_minute", lambda now=None: True)
    monkeypatch.setattr(live_first, "may_mark", lambda now=None: True)
    monkeypatch.setattr(broker_live, "unsettled_closes", lambda: False)

    in_rpc = threading.Event()
    release_rpc = threading.Event()

    class _SharedWorker:
        def __init__(self):
            self.busy = worker.SharedLock()
            self.inflight: dict[str, list[str]] = {}
            self.submitted = []
            self.emptied: set[str] = set()
            self.on_done = None

        def pending(self):
            return set(self.inflight)

        def selling(self):
            return set()

        def drain(self):
            return []

        def take_emptied(self):
            out = set(self.emptied)
            self.emptied.clear()
            return out

        def submit(self, req):
            self.submitted.append(req)
            return True

        def stop(self):
            pass

    w = _SharedWorker()
    reconcile_calls: list[Snapshot] = []

    def _slow_snap(rpc, pubkey):
        in_rpc.set()
        release_rpc.wait(timeout=3.0)
        return Snapshot(lamports=5 * LAM, tokens={}, ts=T0)

    monkeypatch.setattr(fly_live, "snapshot_balances", _slow_snap)
    mirror = fly_live.LiveMirror(
        7200.0,
        broker=SimpleNamespace(rpc=SimpleNamespace(get_balance=lambda pk: 5 * LAM), pubkey="PK"),
        worker=w,
    )
    mirror.last_sweep = time.monotonic()   # focus on reconcile first
    mirror.last_close = time.monotonic()
    mirror.last_reconcile = -math.inf
    monkeypatch.setattr(mirror, "reconcile", lambda conn, snap=None, now=None: reconcile_calls.append(snap) or {"ok": True})

    # 1. idle() must return immediately and NOT hold worker.busy across snapshot_balances
    t0 = time.monotonic()
    mirror.idle()
    idle_ms = (time.monotonic() - t0) * 1000.0
    assert idle_ms < 100.0
    assert in_rpc.wait(timeout=2.0)

    # Calling idle() again while reconciler is alive must NOT spawn a second thread
    first_thread = mirror._reconciler
    mirror.last_reconcile = -math.inf
    mirror.idle()
    assert mirror._reconciler is first_thread

    # Urgent exit acquires worker.busy.shared() with zero stall while snapshot_balances is blocked!
    t_ex = time.monotonic()
    with w.busy.shared():
        pass
    assert (time.monotonic() - t_ex) * 1000.0 < 100.0

    # Simulate a swap starting during snapshot_balances -> reconcile booking MUST be skipped!
    with broker_live._SWAPS_LOCK:
        broker_live._SWAPS["started"] += 1
    release_rpc.set()
    first_thread.join(timeout=3.0)
    assert reconcile_calls == []

    # Now without concurrent swap -> reconcile runs cleanly on background thread and books
    in_rpc.clear()
    release_rpc.set()
    mirror.last_reconcile = -math.inf
    mirror.idle()
    mirror._reconciler.join(timeout=3.0)
    assert len(reconcile_calls) == 1

    # 1b. Background sweep: does NOT hold worker.busy across snapshot_balances, deduplicates in-flight thread, skips on swap
    sweep_calls: list[Snapshot] = []
    monkeypatch.setattr(mirror, "sweep", lambda conn, snap, inflight, m1: sweep_calls.append(snap) or 0)
    in_rpc.clear()
    release_rpc.clear()
    mirror.last_sweep = -math.inf
    mirror.last_reconcile = time.monotonic()
    t_sw = time.monotonic()
    mirror.idle()
    assert (time.monotonic() - t_sw) * 1000.0 < 100.0
    assert in_rpc.wait(timeout=2.0)
    sw_thread = mirror._sweeper
    mirror.last_sweep = -math.inf
    mirror.idle()
    assert mirror._sweeper is sw_thread  # in-flight guard prevents thread pileup
    with w.busy.shared():               # urgent exit never blocked during sweep RPC!
        pass
    release_rpc.set()
    sw_thread.join(timeout=3.0)
    assert len(sweep_calls) == 1

    # 2. mark_due(conn=None): settle_closes and get_balance run BEFORE transaction() & ledger.mark_positions(),
    #    and NEVER hold worker.busy across get_balance!
    order_log: list[str] = []
    bal_entered = threading.Event()
    bal_release = threading.Event()

    def _slow_get_balance(pk):
        order_log.append("get_balance")
        bal_entered.set()
        bal_release.wait(timeout=3.0)
        return 5 * LAM

    def _spy_settle(rpc):
        order_log.append("settle_closes")
        return 0

    orig_mark_positions = ledger.mark_positions

    def _spy_mark_positions(conn, book, prices, last_swaps, ts, dt_s=0.0):
        order_log.append("mark_positions")
        return orig_mark_positions(conn, book, prices, last_swaps, ts, dt_s=dt_s)

    monkeypatch.setattr(broker_live, "unsettled_closes", lambda: True)
    monkeypatch.setattr(broker_live, "settle_closes", _spy_settle)
    monkeypatch.setattr(ledger, "mark_positions", _spy_mark_positions)
    mirror.broker.rpc = SimpleNamespace(get_balance=_slow_get_balance)

    with transaction() as conn:
        beat = conn.execute("INSERT INTO beats (beat_no) VALUES (1) RETURNING id").fetchone()["id"]
    ctx = SimpleNamespace(
        conn=None, m1=T0, m1_epoch=T0.timestamp(), prices={}, resqs={}, fees={},
        last_resq=lambda m: 1000.0, mcap=lambda m, p: None, fee=lambda m: None, lag_s=0.0,
    )
    mirror.due_mark = mirror.mark_ctx = (ctx, beat)

    result_box: list = []
    t_mark = threading.Thread(target=lambda: result_box.append(mirror.mark_due()))
    t_mark.start()
    assert bal_entered.wait(timeout=2.0)

    # While get_balance is blocked: mark_positions has NOT run yet AND worker.busy.shared() is unblocked!
    assert "mark_positions" not in order_log
    t_sh = time.monotonic()
    with w.busy.shared():
        pass
    assert (time.monotonic() - t_sh) * 1000.0 < 100.0

    bal_release.set()
    t_mark.join(timeout=3.0)
    try:
        assert result_box and result_box[0] is not None
        assert result_box[0]["wealth"] == pytest.approx(5.0)
        assert order_log == ["settle_closes", "get_balance", "mark_positions"]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM wealth_marks WHERE book = 'live' AND beat_id = %s", (beat,))
            conn.execute("DELETE FROM beats WHERE id = %s", (beat,))

    # 3. Bounded RPC timeout skips mark cleanly without hanging
    monkeypatch.setattr(fly_live, "MARK_RPC_TIMEOUT_S", 0.05)
    monkeypatch.setattr(broker_live, "unsettled_closes", lambda: False)
    hang_ev = threading.Event()
    mirror.broker.rpc = SimpleNamespace(get_balance=lambda pk: (hang_ev.wait(timeout=2.0), 5 * LAM)[1])
    mirror.due_mark = (ctx, beat)
    t_to = time.monotonic()
    out_to = mirror.mark_due()
    elapsed_to = time.monotonic() - t_to
    hang_ev.set()
    assert out_to is None and mirror.due_mark is None and elapsed_to < 0.8


# ---------------------------------------------------------------------------
# CRIT-03 & HIGH-21 (mirror side): confirmed-without-fill + regular entries dedup
# ---------------------------------------------------------------------------

def test_confirmed_order_without_verified_fill_blocks_regular_entries_and_adds(db_conn, monkeypatch):
    monkeypatch.setattr(config, "GAS_RESERVE_SOL", 0.1)
    m_unbooked = _fresh("C03_UNB")
    m_booked = _fresh("C03_OK")

    class _W:
        def __init__(self):
            self.submitted = []
            self.inflight = {}
            self.on_done = None

        def submit(self, req):
            self.submitted.append(req)
            self.inflight.setdefault(req.mint, []).append(req.side)
            return True

        def pending(self):
            return set(self.inflight)

        def selling(self):
            return set()

        def drain(self):
            return []

        def committed_lamports(self):
            return 0

    w = _W()
    mirror = fly_live.LiveMirror(
        7200.0,
        broker=SimpleNamespace(rpc=SimpleNamespace(get_balance=lambda pk: 5 * LAM), pubkey="PK"),
        worker=w,
    )
    table = [{"lo": 0.0, "n": 100, "mean": 0.05, "win": 0.6, "kelly": 0.4}]
    with transaction() as conn:
        # Confirmed buy order WITHOUT a verified fill (post-confirm crash before booking!)
        conn.execute(
            "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, status, ts) "
            "VALUES ('live', 'buy', %s, %s, 100000000, 'confirmed', %s)",
            (config.WSOL_MINT, m_unbooked, T0 - timedelta(minutes=2)),
        )
        # Confirmed buy order WITH a verified balance_delta fill + already-closed position (legit re-entry)
        oid_ok = conn.execute(
            "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, status, ts) "
            "VALUES ('live', 'buy', %s, %s, 100000000, 'confirmed', %s) RETURNING id",
            (config.WSOL_MINT, m_booked, T0 - timedelta(minutes=30)),
        ).fetchone()["id"]
        ledger.open_position(conn, book="live", mint=m_booked, pool="P", qty_raw=100, cost_sol=0.1,
                             entry_price=1e-3, decision_id=None, fees_sol=0.0, ts=T0 - timedelta(minutes=30))
        pid_ok = conn.execute("SELECT id FROM positions WHERE book='live' AND mint=%s", (m_booked,)).fetchone()["id"]
        ledger.close_position(conn, position_id=pid_ok, exit_price=1e-3, proceeds_sol=0.1, fees_sol=0.0,
                              decision_id=None, forced_kind=None, ts=T0 - timedelta(minutes=20))
        ledger.record_fill(conn, order_id=oid_ok, book="live", mint=m_booked, side="buy", token_delta=100,
                           sol_delta_lamports=-100_000_000, price_sol=1e-3, fee_lamports=5000,
                           verified_by="balance_delta", ts=T0 - timedelta(minutes=30))

        # Confirmed buy order WITH a verified manual_tx fill + already-closed position (legit re-entry)
        m_manual_ok = f"MMANOK_{uuid.uuid4().hex[:8]}"
        oid_man_ok = conn.execute(
            "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, status, ts) "
            "VALUES ('live', 'buy', %s, %s, 100000000, 'confirmed', %s) RETURNING id",
            (config.WSOL_MINT, m_manual_ok, T0 - timedelta(minutes=30)),
        ).fetchone()["id"]
        ledger.open_position(conn, book="live", mint=m_manual_ok, pool="P", qty_raw=100, cost_sol=0.1,
                             entry_price=1e-3, decision_id=None, fees_sol=0.0, ts=T0 - timedelta(minutes=30))
        pid_man = conn.execute("SELECT id FROM positions WHERE book='live' AND mint=%s", (m_manual_ok,)).fetchone()["id"]
        ledger.close_position(conn, position_id=pid_man, exit_price=1e-3, proceeds_sol=0.1, fees_sol=0.0,
                              decision_id=None, forced_kind=None, ts=T0 - timedelta(minutes=20))
        ledger.record_fill(conn, order_id=oid_man_ok, book="live", mint=m_manual_ok, side="buy", token_delta=100,
                           sol_delta_lamports=-100_000_000, price_sol=1e-3, fee_lamports=5000,
                           verified_by="manual_tx", ts=T0 - timedelta(minutes=30))

        # Orphan manual_tx buy fill lacking a matched position MUST still block re-entry
        m_manual_orphan = f"MMANORPH_{uuid.uuid4().hex[:8]}"
        ledger.record_fill(conn, order_id=None, book="live", mint=m_manual_orphan, side="buy", token_delta=100,
                           sol_delta_lamports=-100_000_000, price_sol=1e-3, fee_lamports=5000,
                           verified_by="manual_tx", ts=T0 - timedelta(minutes=5))

        # 1. _unsettled_buy_mints detects m_unbooked + m_manual_orphan, allows m_booked + m_manual_ok
        unsettled = mirror._unsettled_buy_mints(conn, [m_unbooked, m_booked, m_manual_ok, m_manual_orphan], T0)
        assert unsettled == {m_unbooked, m_manual_orphan}

        # 2. Regular _minute() entries MUST block m_unbooked (rail='held') and allow m_booked!
        d1 = conn.execute("INSERT INTO decisions (kind, mint, ts) VALUES ('fly_enter', %s, %s) RETURNING id", (m_unbooked, T0)).fetchone()["id"]
        d2 = conn.execute("INSERT INTO decisions (kind, mint, ts) VALUES ('fly_enter', %s, %s) RETURNING id", (m_booked, T0)).fetchone()["id"]
        beat = conn.execute("INSERT INTO beats (beat_no) VALUES (1) RETURNING id").fetchone()["id"]
        ctx = SimpleNamespace(
            conn=conn, m1=T0, m1_epoch=T0.timestamp(), prices={}, resqs={}, fees={},
            last_resq=lambda m: 1000.0, mcap=lambda m, p: None, fee=lambda m: None, lag_s=0.0,
        )
        entries = [
            {"mint": m_unbooked, "decision_id": d1, "score": 0.05, "info": {"resq": 1000.0, "pool": "P1", "decimals": 6}},
            {"mint": m_booked, "decision_id": d2, "score": 0.05, "info": {"resq": 1000.0, "pool": "P2", "decimals": 6}},
        ]
        out = mirror.minute(ctx, run_id=str(uuid.uuid4()), beat_id=beat, line=0.01, table=table, entries=entries)
        blk = conn.execute("SELECT rail FROM decisions WHERE kind = 'blocked' AND mint = %s", (m_unbooked,)).fetchone()
        assert out["entered"] == 1
        assert [r.mint for r in w.submitted] == [m_booked]
        assert blk is not None and blk["rail"] == "held"
        conn.rollback()


# ---------------------------------------------------------------------------
# HIGH-05: gap_pause slow cadence (days=None default) & SQL aborted filter before LIMIT
# ---------------------------------------------------------------------------

def test_gap_pause_slow_cadence_and_aborted_buys(db_conn, monkeypatch):
    monkeypatch.setattr(live_mirror, "GAP_TRADES", 50)
    monkeypatch.setattr(live_mirror, "GAP_MAX", 0.02)
    monkeypatch.setattr(fly_live, "GAP_TRADES", 50)
    monkeypatch.setattr(fly_live, "GAP_MAX", 0.02)
    monkeypatch.setattr(live_mirror, "record_event", lambda *a, **k: None)

    sig = inspect.signature(live_mirror.LiveMirrorBase.gap)
    assert sig.parameters["days"].default is None

    mirror = fly_live.LiveMirror(
        7200.0,
        broker=SimpleNamespace(rpc=None, pubkey="PK"),
        worker=SimpleNamespace(on_done=None),
    )

    with transaction() as conn:
        conn.execute("DELETE FROM ui_settings WHERE key = %s", (markets.SOL.handover_key,))
        conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = 1")
        conn.execute("DELETE FROM positions WHERE book IN ('live', 'paper_selector', 'paper_fly')")

        # 50 losing paired trades spread over 10 days (4.8h apart -> < 50/7 trades/day) + 2 newer aborted buys!
        for i in range(50):
            m = _fresh(f"H05_{i}")
            closed_t = T0 - timedelta(hours=i * 4.8 + 1.0)
            did = conn.execute("INSERT INTO decisions (kind, mint, ts) VALUES ('selector_enter', %s, %s) RETURNING id", (m, closed_t - timedelta(hours=1))).fetchone()["id"]
            for book, ret in (("live", -0.10), ("paper_selector", 0.0)):
                conn.execute(
                    "INSERT INTO positions (book, mint, entry_decision_id, qty, cost_sol, realized_sol, status, closed_at) "
                    "VALUES (%s, %s, %s, 0, 0.1, %s, 'closed', %s)",
                    (book, m, did, 0.1 * ret, closed_t),
                )
        # 2 newer aborted live buys with cost_sol=0 / realized_sol=NULL that previously ate LIMIT 50 slots!
        for k in range(2):
            m_ab = _fresh(f"H05_AB_{k}")
            closed_t = T0 - timedelta(minutes=k)
            did = conn.execute("INSERT INTO decisions (kind, mint, ts) VALUES ('selector_enter', %s, %s) RETURNING id", (m_ab, closed_t - timedelta(minutes=5))).fetchone()["id"]
            conn.execute(
                "INSERT INTO positions (book, mint, entry_decision_id, qty, cost_sol, realized_sol, status, forced_exit_kind, closed_at) "
                "VALUES ('live', %s, %s, 0, 0.0, NULL, 'closed', 'aborted', %s)",
                (m_ab, did, closed_t),
            )
            conn.execute(
                "INSERT INTO positions (book, mint, entry_decision_id, qty, cost_sol, realized_sol, status, closed_at) "
                "VALUES ('paper_selector', %s, %s, 0, 0.1, 0.0, 'closed', %s)",
                (m_ab, did, closed_t),
            )

        # Explicit days=7 still filters down to the trailing 7 days (< 50 trades -> not paused)
        g7 = mirror.gap(conn, days=7)
        assert g7["trades"] < 50 and not g7.get("paused")

        # Default days=None evaluates all 50 valid trades (aborted buys filtered in SQL before LIMIT 50) -> PAUSES!
        g_all = mirror.gap(conn)
        assert g_all["trades"] == 50
        assert g_all.get("paused") is True
        assert conn.execute("SELECT entries_paused FROM circuit_state WHERE id = 1").fetchone()["entries_paused"] is True
        conn.rollback()


# ---------------------------------------------------------------------------
# HIGH-26, MED-03, MED-26: FlyBook decay_to, pre-handover fallback, _fill_rate_x
# ---------------------------------------------------------------------------

def _make_real_bank(n_strat: int = 2, hl_days: float = 7.0) -> plastic.PlasticBank:
    J = 4
    K = 6
    net = SimpleNamespace(
        dev=torch.device("cpu"),
        mb0=0, mb1=J,
        w_km=lambda: torch.ones((K, J)),
        mask=torch.ones((K, J), dtype=torch.bool),
        c=torch.tensor([1.0, -1.0, 1.0, -1.0]),
        gain=torch.ones(J),
        mbon_stats=lambda: (torch.zeros(J), torch.ones(J)),
        scale=20.0,
    )
    learn = np.zeros((n_strat, J), dtype=bool)
    if n_strat == 2:
        learn[0, :2] = True
        learn[1, 2:] = True
    else:
        learn[0, :] = True
    return plastic.PlasticBank(net, [(1e-3, hl_days)], scale=20.0, learn=learn, read=learn)


def test_fly_learn_decays_idle_and_scoring_decays_before_inference(monkeypatch):
    # 1. _learn(conn, now) unconditionally calls decay_to(now) even with 0 due tags (PoC 8B)
    bank = _make_real_bank(n_strat=1, hl_days=7.0)
    t_start = 1_700_000_000.0
    bank.t_last = t_start
    bank.D.fill_(1.0)

    fb = object.__new__(fly_session.FlyBook)
    fb.pending = SimpleNamespace(pop_due=lambda now, device=None: None)
    fb.pending_fill = SimpleNamespace(pop_due=lambda now, device=None: None)
    fb.bank = bank
    out = fb._learn(None, t_start + 7 * 86400.0)
    assert out == {"n": 0}
    assert bank.D[0, 0, 0].item() == pytest.approx(0.5, rel=1e-5)

    # 2. _decide_autonomous, _decide, and _score decay D BEFORE scoring!
    seen_norms: list[float] = []

    class _SpyFly:
        def __init__(self):
            self.net = SimpleNamespace(dev=torch.device("cpu"), scale=20.0, readout=lambda y, u, k, D=None, s=0: y)
            self.lines = {"ev": 0.1}
            self.sizings = {"ev": []}
            self.chain_lines = {}
            self.chain_sizings = {}

        def parts_all(self, X, D=None):
            seen_norms.append(float(D[0, 0].item()) if D is not None else 0.0)
            B = len(X)
            return torch.zeros((B, 1)), torch.zeros((B, 4)), torch.ones((B, 6))

        def parts_all_h(self, X, D=None):
            y, u, k = self.parts_all(X, D=D)
            return y, u, k, torch.zeros((len(X), 4))

        def triggers(self, X, cols):
            return np.ones((len(X), 1), dtype=bool)

    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(fly_session.fly_selector, "fly_decide", lambda fly, X, cols, V, **kw: {
        "strategy": np.array(["ev"] * len(X), dtype=object),
        "score": V[:, 0], "threshold": np.full(len(X), 0.1), "hold_s": np.full(len(X), 7200.0),
        "tables": [[] for _ in range(len(X))],
    })

    # _decide_autonomous advances another 7 days (D: 0.5 -> 0.25 BEFORE parts_all!)
    b = object.__new__(fly_session.FlyBook)
    b.__dict__.update(
        names=["ev"], holds={"ev": 7200.0}, idx=np.arange(2), chain="sol", boot_id=1,
        lines={"plastic": {"ev": 0.1}, "frozen": {"ev": 0.1}},
        sizing={"plastic": {"ev": []}},
        teacher_live={"strategies": {}}, teacher_groups=set(), teacher_models=None,
        capture_ok=False, nu_set=True, fill_choice=False, fly=_SpyFly(), bank=bank,
        watch={}, bars={}, _scored_rows=[], _live_pass=None, _tag_holds={}, _tag_x={},
        pending=SimpleNamespace(push=lambda *a, **k: None), fly_lock=threading.Lock(),
    )
    X = np.ones((1, 2), dtype=np.float32)
    t2 = t_start + 14 * 86400.0
    ctx2 = SimpleNamespace(mints=["M1"], infos=[{}], X=X, t_start=t2 - 60.0, m1=datetime.fromtimestamp(t2, timezone.utc), m1_epoch=t2, bars={}, conn=None)
    b._decide_autonomous(ctx2)
    assert seen_norms[-1] == pytest.approx(0.25, rel=1e-5)

    # _score advances another 7 days (D: 0.25 -> 0.125 BEFORE parts_all_h!)
    t3 = t_start + 21 * 86400.0
    ctx3 = SimpleNamespace(mints=["M1"], infos=[{}], X=X, t_start=t3 - 60.0, m1=datetime.fromtimestamp(t3, timezone.utc), m1_epoch=t3, bars={}, conn=None)
    b._score(None, ctx3)
    assert seen_norms[-2] == pytest.approx(0.125, rel=1e-5)

    # _decide (teacher-gated) advances another 7 days (D: 0.125 -> 0.0625 BEFORE parts_all!)
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", True)
    per = {"ev": {"trig": np.array([True]), "score": np.array([0.2]), "allow": np.array([True]),
                  "why": np.array([""], dtype=object), "line": 0.1, "hold_min": 120, "sizing": []}}
    monkeypatch.setattr(fly_session.strategies, "decide_all", lambda *a, **kw: {k: {**v} for k, v in per.items()})
    t4 = t_start + 28 * 86400.0
    ctx4 = SimpleNamespace(mints=["M1"], infos=[{}], X=X, t_start=t4 - 60.0, m1=datetime.fromtimestamp(t4, timezone.utc), m1_epoch=t4, bars={}, conn=None)
    b._decide(ctx4)
    assert seen_norms[-2] == pytest.approx(0.0625, rel=1e-5)


def test_fly_fallback_chain_kind_and_kelly(monkeypatch):
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(config, "FLY_SIZING", "flat")  # even when FLY_SIZING='flat', selector fallback must use flat=False!
    monkeypatch.setattr(fly_session.handover, "state", lambda conn, ch: None)

    plan_calls: list[dict] = []

    def _spy_plan(ctx, **kw):
        plan_calls.append(kw)
        return {"beat_id": 7, "entries": [], "rebuy": {}}

    monkeypatch.setattr(fly_session.paper_trading, "plan_minute", _spy_plan)
    td = {
        "strategy": np.array(["ev"], dtype=object), "score": np.array([0.2]),
        "threshold": np.array([0.1]), "hold_s": np.array([7200.0]),
        "tables": [[]], "allow": np.array([True]), "reason": np.array(["trade"], dtype=object),
    }

    for chain, expected_kind in (("sol", "selector"), ("rh", "selector_rh"), ("ely", "selector_ely")):
        plan_calls.clear()
        mk = markets.for_chain(chain)
        b = object.__new__(fly_session.FlyBook)
        b.__dict__.update(
            chain=chain, market=mk, name=("fly" if chain == "sol" else f"fly_{chain}"),
            BOOK=mk.fly_book, KIND=("fly" if chain == "sol" else f"fly_{chain}"),
            names=["ev"], holds={"ev": 7200.0}, run_id="r1", beat_no=0, race_started_at=0.0,
            LIVE=True, live=True, has_seat=False, rising_live=False, broker=None,
            teacher_live={"strategies": {"ev": {}}}, fly_lock=threading.Lock(),
        )
        b._commands = lambda conn, t: None
        b._fast = lambda: True
        b._decide = lambda ctx: {"decision": td, "picks": 1}
        b._teacher_decision = lambda ctx: td
        b.trades_live = lambda conn: True
        b._go_live = lambda ctx, bid, entries, rebuy: {"stage": "ok"}

        ctx = SimpleNamespace(
            conn=None, m1=T0, m1_epoch=T0.timestamp(), t_start=T0.timestamp() - 60.0,
            lag_s=0.1, trade=True, fresh=True, mints=["M1"], infos=[{}], X=np.zeros((1, 2)), bars={},
        )
        b.on_minute(ctx)
        assert len(plan_calls) == 2
        fallback_kw = plan_calls[1]
        assert fallback_kw["kind"] == expected_kind
        assert fallback_kw["flat"] is False
        assert fallback_kw["live_only_plan"] is True


def test_fly_apply_plastic_init_sets_fill_rate_x(monkeypatch):
    monkeypatch.setattr(config, "FLY_FILL_PATHWAY", True)
    bank = _make_real_bank(n_strat=2, hl_days=7.0)
    fill_mask = np.array([[True, False, False, False], [False, False, True, False]], dtype=bool)
    b = object.__new__(fly_session.FlyBook)
    b.__dict__.update(
        names=["s0", "s1"],
        cfg={"s0": (1e-3, 7.0), "s1": (2e-3, 7.0)},
        bank=bank,
        nu_set=False,
        fill_choice=True,
        fly=SimpleNamespace(plastic_init={
            "nu": 0.42,
            "fill": fill_mask,
            "nu_fill": [0.11, 0.22],
            "outcome_rate_x": {"0": 1.5, "1": 2.0},
        }),
    )
    b._channel_rates()
    assert b._apply_plastic_init() is True
    assert b.bank._fill_rate_x[0].item() == pytest.approx(1.5)
    assert b.bank._fill_rate_x[1].item() == pytest.approx(2.0)
    assert b.bank.alpha[0, 1].item() == pytest.approx(1.5e-3)
    assert b.bank.alpha[0, 3].item() == pytest.approx(4.0e-3)

    # drop_fill divides by _fill_rate_x -> restores exact original per-strategy alphas!
    b.bank.drop_fill()
    assert b.bank.alpha[0, 0].item() == pytest.approx(1e-3)
    assert b.bank.alpha[0, 1].item() == pytest.approx(1e-3)
    assert b.bank.alpha[0, 2].item() == pytest.approx(2e-3)
    assert b.bank.alpha[0, 3].item() == pytest.approx(2e-3)


# ---------------------------------------------------------------------------
# MED-02, MED-33, LOW-04, CLEAN-04: RhMrBook live_phase split, runs, lag, NaN mark, expire_s, dead code
# ---------------------------------------------------------------------------

def test_rh_mr_live_phase_finite_mark_and_lag_parity(db_conn, monkeypatch):
    # CLEAN-04 checks
    assert not hasattr(rh_mr_session, "_atomic_write_json")
    assert not hasattr(config, "RH_MR_LIVE_ENABLED")

    art = {"kind": mr_1h.SNAPSHOT_KIND, "selected": {"strategy": "rsi2_no_trend", "stop_loss_frac": 0.05}}
    snap = {"id": 999, "path": "/tmp/fake.json", "sha256": "0" * 64, "note": {"deployable": True}}
    book = rh_mr_session.RhMrBook(snapshot=snap, artifact=art, live=True)
    try:
        assert not hasattr(book, "_last_check")
        assert book.LIVE is True

        # MED-33: RhMrBook.__init__ inserts kind='rh_mr' row in runs
        with transaction() as conn:
            rr = conn.execute("SELECT kind, status, brain_snapshot_id FROM runs WHERE run_id = %s", (book.run_id,)).fetchone()
        assert rr == {"kind": "rh_mr", "status": "running", "brain_snapshot_id": 999}

        # LOW-04: _record_eval uses expire_s = ev.sig_end + 3600 (not + 3660)
        sig_end = int(T0.timestamp())
        ev = SimpleNamespace(
            mint="0xexpire", sig_end=sig_end, quote_class="eth",
            exits={}, entries={"rsi2_no_trend": {"dist": 0.15, "rt_est": 0.02}},
        )
        book._record_eval(ev, set())
        assert book.pending_entries["0xexpire"]["expire_s"] == sig_end + 3600
        book.pending_entries.clear()

        # MED-02A: MinuteEngine live_phase runs RhMrBook.on_minute (live exits + entries) BEFORE paper_phase!
        book._attached = True
        trace: list[str] = []

        class _FakePaperBook:
            name = "fly_rh"
            chain = "rh"
            LIVE = False
            done = False

            def on_bars(self, t, bars):
                pass

            def on_minute(self, ctx):
                trace.append("fly_rh:paper")
                return {}

            def open_mints(self, conn):
                return set()

        hold_s = book.hold_s

        class _SpySpotMirror:
            book = "live_rh_spot"
            failed = {}
            sent = {}
            H = hold_s

            def stop_losses(self, conn, **kw):
                trace.append("rh_spot:sl")
                return 0

            def take_profits(self, conn, **kw):
                trace.append("rh_spot:tp")
                return 0

            def mr_target_exits(self, conn, **kw):
                trace.append("rh_spot:mr_target")
                return 0

            def exits(self, conn, **kw):
                trace.append("rh_spot:exits")
                return {"exited": 0, "liquidated": 0}

            def submit_entries(self, conn, ctx, **kw):
                trace.append("rh_spot:submit_entries")
                return {"entered": 0}

            def after(self, conn, ctx, **kw):
                trace.append("rh_spot:after")
                return {"dead_bags": 0}

        spy_m = _SpySpotMirror()
        monkeypatch.setattr(live_first, "signing_refused", lambda _ch: None)
        monkeypatch.setattr(live_first, "mirror_of", lambda ch: spy_m if ch == "rh_spot" else None)
        monkeypatch.setattr(live_first, "prefetch", lambda *a, **k: None)
        monkeypatch.setattr(mr_1h, "can_trade_live", lambda conn: (True, "ok", {}))
        monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)
        monkeypatch.setattr(config, "ENTRY_MAX_LAG_S", 90.0)

        mint_live = "0x" + uuid.uuid4().hex[:40]
        mint_paper_nan = "0x" + uuid.uuid4().hex[:40]
        with transaction() as conn:
            # Clean any pre-existing live_rh_spot/paper_rh_mr open rows to keep test deterministic
            conn.execute("DELETE FROM positions WHERE book IN ('live_rh_spot', 'paper_rh_mr')")
            conn.execute("DELETE FROM wealth_marks WHERE book = 'paper_rh_mr'")
            conn.execute(
                "INSERT INTO positions (book, mint, pool, opened_at, qty, cost_sol, entry_price, status, chain, hold_s) "
                "VALUES ('live_rh_spot', %s, '0xp', %s, 1000, 0.01, 1e-5, 'open', 'rh', %s)",
                (mint_live, T0 - timedelta(hours=1), book.hold_s),
            )
            # Open paper_rh_mr position with NaN last_mark_price -> MUST NOT crash record_wealth_mark!
            conn.execute(
                "INSERT INTO positions (book, mint, pool, opened_at, qty, cost_sol, entry_price, last_mark_price, status, chain, hold_s) "
                "VALUES ('paper_rh_mr', %s, '0xp', %s, 1000000000000000000, 0.01, 0.01, 'NaN'::double precision, 'open', 'rh', %s)",
                (mint_paper_nan, T0 - timedelta(minutes=10), book.hold_s),
            )

        try:
            eng = minute_engine.MinuteEngine(books=[_FakePaperBook(), book], live=True, market=markets.RH)
            monkeypatch.setattr(eng, "_aggregate", lambda conn, m0, m1: {})
            monkeypatch.setattr(eng, "stream_fresh", lambda m0_ep: True)
            monkeypatch.setattr(eng, "_take_profits", lambda *a, **k: None)
            monkeypatch.setattr(eng._wall_clock, "now", lambda: T0.timestamp() + 1.0)  # lag_s = 1s <= ENTRY_MAX_LAG_S

            eng.run_minute(T0.timestamp(), trade=True)
            # Live exits + submit_entries ran in live_phase strictly BEFORE fly_rh:paper and rh_spot:after!
            assert trace.index("rh_spot:sl") < trace.index("fly_rh:paper")
            assert trace.index("rh_spot:tp") < trace.index("fly_rh:paper")
            assert trace.index("rh_spot:exits") < trace.index("fly_rh:paper")
            assert trace.index("rh_spot:submit_entries") < trace.index("fly_rh:paper")
            assert trace.index("rh_spot:after") > trace.index("fly_rh:paper")

            # Verify finite wealth mark was written despite NaN last_mark_price!
            with transaction() as conn:
                wm = conn.execute("SELECT wealth, exposure FROM wealth_marks WHERE book = 'paper_rh_mr' ORDER BY ts DESC LIMIT 1").fetchone()
            assert wm is not None and math.isfinite(float(wm["wealth"])) and math.isfinite(float(wm["exposure"]))

            # MED-02B: Lagged minute (> ENTRY_MAX_LAG_S) skips live stop_losses & take_profits (matching paper_rh_mr)
            trace.clear()
            monkeypatch.setattr(eng._wall_clock, "now", lambda: T0.timestamp() + 150.0)  # lag_s = 150s > 90s
            eng.run_minute(T0.timestamp() + 60.0, trade=True)
            assert "rh_spot:sl" not in trace
            assert "rh_spot:tp" not in trace
            assert "rh_spot:exits" in trace  # hold exits still run!

            # sync_live_owners sets LIVE=True when live_enabled=False but live_rh_spot has an open position
            book_paper = rh_mr_session.RhMrBook(snapshot=snap, artifact=art, live=False)
            try:
                assert book_paper.LIVE is False
                with transaction() as conn:
                    minute_engine.sync_live_owners([book_paper], conn=conn)
                assert book_paper.LIVE is True
            finally:
                book_paper.finish()
                with transaction() as conn:
                    conn.execute("DELETE FROM runs WHERE run_id = %s", (book_paper.run_id,))
        finally:
            with transaction() as conn:
                conn.execute("DELETE FROM positions WHERE mint IN (%s, %s)", (mint_live, mint_paper_nan))
                conn.execute("DELETE FROM wealth_marks WHERE book = 'paper_rh_mr'")
                conn.execute("DELETE FROM beats WHERE run_id = %s", (book.run_id,))

        book.finish()
        with transaction() as conn:
            st = conn.execute("SELECT status, ended_at FROM runs WHERE run_id = %s", (book.run_id,)).fetchone()
        assert st["status"] == "finished" and st["ended_at"] is not None
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM runs WHERE run_id = %s", (book.run_id,))


# ---------------------------------------------------------------------------
# MED-04: crash_exit.Watch anchors high across ALL open books
# ---------------------------------------------------------------------------

def test_crash_exit_anchors_all_open_books(db_conn, monkeypatch):
    mint = _fresh("M04_CR")
    t_paper = T0 - timedelta(minutes=30)
    t_live = T0 - timedelta(minutes=1)

    with transaction() as conn:
        conn.execute(
            "INSERT INTO positions (book, mint, opened_at, qty, cost_sol, entry_price, status, chain) VALUES "
            "('paper_fly', %s, %s, 100, 0.1, 1.00, 'open', 'sol'), "
            "('live', %s, %s, 100, 0.1, 1.50, 'open', 'sol')",
            (mint, t_paper, mint, t_live),
        )
    try:
        sold: list[tuple] = []
        w = crash_exit.Watch(quote_fn=lambda m, c: 1.05)
        monkeypatch.setattr(crash_exit, "_SELL_POOL", SimpleNamespace(submit=lambda fn, *a: sold.append((fn.__name__, a))))
        w._refresh()

        # Backward-compatible held[mint] retains earliest (t0, px); held_entries has BOTH books
        assert mint in w.held and w.held[mint][1] == pytest.approx(1.00)
        assert len(w.held_entries[mint]) == 2

        # Delayed tick BEFORE live's entry must NOT anchor to live's future 1.50 entry
        w.observe(mint, t_live.timestamp() - 30.0, 1.05, now=w.refreshed, commitment="confirmed")
        assert sold == [] and mint not in w.crashes

        # Tick 60s after live's 1.50 entry at 1.05 (-30% from 1.50, inside WINDOW_S) MUST trigger crash exit!
        w.observe(mint, t_live.timestamp() + 60.0, 1.05, now=w.refreshed + 1.0, commitment="confirmed")
        assert len(sold) == 1
        assert sold[0][1][0] == mint and sold[0][1][1] == pytest.approx(1.05) and sold[0][1][2] == pytest.approx(1.50)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint = %s", (mint,))


# ---------------------------------------------------------------------------
# MED-29: ops/book_stats.py partial-exit initial_cost_sol, exposure=0 when flat, paper open realized
# ---------------------------------------------------------------------------

def test_partial_exit_preserves_initial_cost_in_book_stats_and_handover(db_conn):
    book = f"paper_p1b_m29_{uuid.uuid4().hex[:6]}"
    mint_closed = _fresh("M29C")
    mint_open = _fresh("M29O")

    # 1. Verify SQL string in closed_summary explicitly uses COALESCE(initial_cost_sol, cost_sol)
    seen_sql: list[str] = []

    class _MockConn:
        def execute(self, sql, args=()):
            seen_sql.append(sql)
            return SimpleNamespace(fetchone=lambda: {
                "n": 1, "pnl": 1.0, "cost": 1.0, "avg_ret": 1.0,
                "wins": 1, "gross_win": 1.0, "gross_loss": 0.0,
            })

    s_mock = book_stats.closed_summary(_MockConn(), book, require_positive_cost=True)
    assert "COALESCE(initial_cost_sol, cost_sol)" in seen_sql[0]
    assert s_mock["cost"] == pytest.approx(1.0)
    assert s_mock["ret"] == pytest.approx(1.0)
    assert s_mock["avg_ret"] == pytest.approx(1.0)

    # 2. End-to-end Postgres test (using Migration 19 initial_cost_sol when present)
    with transaction() as conn:
        has_ic = bool(conn.execute(
            "SELECT 1 FROM information_schema.columns WHERE table_name='positions' AND column_name='initial_cost_sol'"
        ).fetchone())
        assert has_ic, "positions.initial_cost_sol column must exist in test DB"

        # Closed position: opened with 1.0 SOL, partial-sold 0.9 SOL (remaining cost_sol=0.1), total realized=+1.0 (+100%)
        conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, initial_cost_sol, realized_sol, status, closed_at) "
            "VALUES (%s, %s, 0, 0.1, 1.0, 1.0, 'closed', %s)",
            (book, mint_closed, T0),
        )
        cs = book_stats.closed_summary(conn, book, require_positive_cost=True)
        assert cs["cost"] == pytest.approx(1.0)
        assert cs["ret"] == pytest.approx(1.0)       # +100%, NOT +1000%!
        assert cs["avg_ret"] == pytest.approx(1.0)   # +100%, NOT +1000%!

        tb = handover.tally_book(conn, book, T0 - timedelta(hours=1))
        assert tb["cost"] == pytest.approx(1.0) and tb["ret"] == pytest.approx(1.0)

        # money_summary: stale wealth_marks exposure=0.5 MUST become 0.0 when open_s["n"] == 0
        beat = conn.execute("INSERT INTO beats (beat_no) VALUES (1) RETURNING id").fetchone()["id"]
        conn.execute(
            "INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) "
            "VALUES (%s, %s, %s, 5.5, 0.5, 0.0, 6.0, 6.0, 0.0, 0.5, 1)",
            (beat, book, T0),
        )
        ms_flat = book_stats.money_summary(conn, markets.SOL, book, live=False, capital=5.0)
        assert ms_flat["n_open"] == 0
        assert ms_flat["exposure"] == 0.0
        assert ms_flat["closed_pnl"] == pytest.approx(1.0)
        assert ms_flat["realized"] == pytest.approx(1.0)

        # Add an open position with partial realized P&L (+0.25 SOL): paper realized includes it (1.25), closed_pnl stays 1.0!
        conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, initial_cost_sol, realized_sol, status, opened_at) "
            "VALUES (%s, %s, 100, 0.2, 0.5, 0.25, 'open', %s)",
            (book, mint_open, T0),
        )
        ms_open = book_stats.money_summary(conn, markets.SOL, book, live=False, capital=5.0)
        assert ms_open["n_open"] == 1
        assert ms_open["exposure"] == pytest.approx(0.5)
        assert ms_open["closed_pnl"] == pytest.approx(1.0)
        assert ms_open["realized"] == pytest.approx(1.25)

        # Book with 0 closed trades and 1 open partial-realized trade -> realized=0.25, closed_pnl=None
        conn.execute("DELETE FROM positions WHERE book = %s AND status = 'closed'", (book,))
        ms_only_open = book_stats.money_summary(conn, markets.SOL, book, live=False, capital=5.0)
        assert ms_only_open["closed"] == 0
        assert ms_only_open["closed_pnl"] is None
        assert ms_only_open["realized"] == pytest.approx(0.25)
        conn.rollback()
