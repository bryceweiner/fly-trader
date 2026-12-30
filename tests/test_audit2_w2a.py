"""Comprehensive regression tests for Wave 2 / Track 2A audit remediations.

Covers: CRIT-04, HIGH-05, HIGH-06, HIGH-07, HIGH-08, HIGH-10, HIGH-19, HIGH-32, HIGH-41,
MED-08, MED-09, MED-10, MED-12, MED-25a, MED-25b, MED-25d, LOW-02c, LOW-02d, LOW-02f, LOW-03f, CLEAN-02.
"""
from __future__ import annotations

import inspect
import json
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
    paper_trading,
    rails,
    regime,
    rh_mr_session,
    runner,
    selector_session,
)
from fly_trader.brain import plastic
from fly_trader.db.connection import transaction
from fly_trader.execution import ledger
from fly_trader.execution.broker_paper import PaperBroker
from fly_trader.rh import mr_1h
from fly_trader.train import strategies


T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def _fresh_mint(prefix: str = "W2A") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _dummy_mirror(chain: str = "sol", submit_ok: bool = True):
    """Minimal concrete LiveMirrorBase subclass backed by a deterministic in-memory order queue."""
    submitted: list = []

    class _Queue:
        def __init__(self):
            self.on_done = None
            self.allow_submit = submit_ok
            self._pending: set[str] = set()
            self._selling: set[str] = set()

        def pending(self) -> set[str]:
            return set(self._pending)

        def selling(self) -> set[str]:
            return set(self._selling)

        def drain(self) -> list:
            return []

        def submit(self, req) -> bool:
            if not self.allow_submit:
                return False
            submitted.append(req)
            return True

    mk = markets.for_chain(chain)

    class _Mirror(live_mirror.LiveMirrorBase):
        book = mk.live_book
        mirror_book = mk.fly_book
        market = mk
        SOURCE = "fly_live" if chain == "sol" else f"{chain}_live"
        WALLET = "wallet_sol" if chain == "sol" else "wallet_eth"
        LOG_NAME = f"test {chain}"
        ORDER = "order"
        WHAT = chain
        log = live_mirror._mod_log

        def __init__(self):
            self._q = _Queue()
            self._liquidate_flag = False
            super().__init__(horizon_s=3600.0)

        @property
        def orders(self):
            return self._q

        @staticmethod
        def _side(req) -> str:
            return req.side

        @staticmethod
        def _token(req) -> str:
            return req.mint

        @staticmethod
        def _spent(req) -> float:
            return float(req.size)

        def read_balance(self) -> int:
            return 10_000_000_000

        def _funds(self, conn, ctx, opens, m1):
            return 10.0, 10.0

        def _liquidate(self, conn) -> bool:
            return self._liquidate_flag

        def _buy(self, e, size, route, retry: int = 0) -> bool:
            req = SimpleNamespace(side="buy", mint=e["mint"], size=size, decision_id=e["decision_id"], retry=retry)
            return self._submit_order(req)

        def _sell(self, conn, p, did, slip, forced_kind=None) -> bool:
            req = SimpleNamespace(side="sell", mint=p["mint"], size=float(p["cost_sol"]), decision_id=did, forced_kind=forced_kind)
            return self._submit_order(req)

        def _targeted(self, conn, e) -> None:
            pass

        def _wealth(self, conn, ctx):
            return {"native": 10.0, "value": 0.0, "exit_cost": 0.0, "wealth": 10.0, "exposure": 0.0, "n_open": 0}

        def minute(self, ctx, *, run_id, beat_id, entries, rebuy=None, line=0.0, table=None):
            return self._minute(ctx, run_id=run_id, beat_id=beat_id, entries=entries, rebuy=rebuy, line=line, table=table)

    return _Mirror(), submitted


# ---------------------------------------------------------------------------
# CRIT-04: _is_unsellable never treats quote_degraded as unsellable
# ---------------------------------------------------------------------------

def test_crit04_is_unsellable_ignores_quote_degraded():
    assert "quote_degraded" in fly_live.INFRA_SELL_STATUSES
    m = object.__new__(fly_live.LiveMirror)
    m._infra_warn_at = {}
    mint_deg = _fresh_mint("CRIT04D")
    mint_bad = _fresh_mint("CRIT04B")
    with transaction() as conn:
        pid_deg = ledger.open_position(conn, book="live", mint=mint_deg, pool="P1", qty_raw=1000, cost_sol=0.1, entry_price=1e-4, decision_id=None, fees_sol=0.0, ts=T0)
        pid_bad = ledger.open_position(conn, book="live", mint=mint_bad, pool="P2", qty_raw=1000, cost_sol=0.1, entry_price=1e-4, decision_id=None, fees_sol=0.0, ts=T0)
        # 5 quote_degraded attempts: transient degraded quote must NEVER mark position unsellable
        for i in range(5):
            conn.execute(
                "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, slippage_bps, status, error, ts) "
                "VALUES ('live', 'sell', %s, %s, 1000, 500, 'quote_degraded', 'quote degraded: empty route', %s)",
                (mint_deg, config.WSOL_MINT, T0 + timedelta(minutes=i + 1)),
            )
        # Real non-infra sell failure (e.g., no route / token frozen)
        conn.execute(
            "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, slippage_bps, status, error, ts) "
            "VALUES ('live', 'sell', %s, %s, 1000, 500, 'order_error', 'token account frozen', %s)",
            (mint_bad, config.WSOL_MINT, T0 + timedelta(minutes=1)),
        )
        p_deg = conn.execute("SELECT * FROM positions WHERE id = %s", (pid_deg,)).fetchone()
        p_bad = conn.execute("SELECT * FROM positions WHERE id = %s", (pid_bad,)).fetchone()
        assert m._is_unsellable(conn, p_deg) is False
        assert m._is_unsellable(conn, p_bad) is True
        conn.rollback()


# ---------------------------------------------------------------------------
# HIGH-05: SelectorBook._go_live savepoint rollback + LiveMirror deferred state
# ---------------------------------------------------------------------------

def test_high05_selector_go_live_savepoint_rollback_discards_deferred_submits(monkeypatch):
    m, submitted = _dummy_mirror("sol")
    sb = object.__new__(selector_session.SelectorBook)
    sb.chain = "sol"
    sb.name = "selector"
    sb.run_id = str(uuid.uuid4())
    sb.horizon_s = 3600.0
    sb.model = SimpleNamespace(threshold=0.05, sizing=[])

    def _booming_minute(ctx, **kw):
        assert m._submit_order(SimpleNamespace(side="buy", mint="M_BOOM", size=0.1, decision_id=99))
        raise RuntimeError("simulated RPC boom inside savepoint")

    monkeypatch.setattr(m, "minute", _booming_minute)
    monkeypatch.setattr(selector_session.live_first, "signing_refused", lambda _ch: None)
    monkeypatch.setattr(selector_session.live_first, "mirror", lambda _ch, _h=None: m)
    monkeypatch.setattr(selector_session, "record_event", lambda *a, **k: None)

    with transaction() as conn:
        ctx = SimpleNamespace(conn=conn, m1=T0)
        with live_mirror.defer_submits_scope() as outer_batches:
            res = sb._go_live(ctx, beat_id=1, entries=[], rebuy={})
        assert "live minute failed" in res["stage"]
        flushed = live_mirror.flush_deferred_scope(outer_batches)
        assert flushed == []
        assert submitted == []
        conn.rollback()


def test_high05_live_mirror_deferred_state_not_mutated_before_flush(monkeypatch):
    monkeypatch.setattr(live_mirror.live_first, "begin_tick_reserve",
                        lambda _ch, _t, cash, _g: SimpleNamespace(remaining_cash=cash, can_approve=lambda sz: sz <= cash, approve=lambda sz: None))
    monkeypatch.setattr(live_mirror.regime, "rotator_for", lambda _ctx, _book: None)
    monkeypatch.setattr(live_mirror, "record_event", lambda *a, **k: None)

    mint_ex = _fresh_mint("H05EX")
    mint_rt = _fresh_mint("H05RT")
    mint_en = _fresh_mint("H05EN")

    # 1. exits(): exits_through must NOT advance before flush, nor on rollback, nor on submit refusal
    m, submitted = _dummy_mirror("sol", submit_ok=False)
    with transaction() as conn:
        run_id = str(uuid.uuid4())
        conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'paper', 'running')", (run_id,))
        beat_id = conn.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1) RETURNING id", (run_id, T0)).fetchone()["id"]
        ledger.open_position(conn, book="live", mint=mint_ex, pool="P", qty_raw=1000, cost_sol=0.1, entry_price=1e-4, decision_id=None, fees_sol=0.0, ts=T0 - timedelta(hours=2), hold_s=3600.0)
        # Rollback case
        with pytest.raises(RuntimeError):
            with live_mirror.defer_submits_scope() as batches:
                m.exits(conn, m1=T0, run_id=run_id, beat_id=beat_id)
                assert m.exits_through is None
                raise RuntimeError("abort txn")
        assert m.exits_through is None
        assert submitted == []

        # Refusal case (orders.submit returns False)
        with live_mirror.defer_submits_scope() as batches:
            m.exits(conn, m1=T0, run_id=run_id, beat_id=beat_id)
            assert m.exits_through is None
        res_refused = live_mirror.flush_deferred_scope(batches)
        assert res_refused == [False]
        assert m.exits_through is None

        # Success case
        m.orders.allow_submit = True
        with live_mirror.defer_submits_scope() as batches:
            m.exits(conn, m1=T0, run_id=run_id, beat_id=beat_id)
            assert m.exits_through is None
        res_ok = live_mirror.flush_deferred_scope(batches)
        assert res_ok == [True]
        assert m.exits_through == T0
        conn.rollback()

    # 2. _minute(): failed.pop(did) and sent[did] must NOT mutate before flush, on rollback, or on refusal
    m2, submitted2 = _dummy_mirror("sol", submit_ok=False)
    with transaction() as conn:
        run_id = str(uuid.uuid4())
        conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'paper', 'running')", (run_id,))
        beat_id = conn.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1) RETURNING id", (run_id, T0)).fetchone()["id"]
        did_rt = conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, detail) "
            "VALUES (%s,%s,%s,%s,'P','fly_enter',0.2,0.1,false,'test','{}') RETURNING id",
            (beat_id, run_id, T0 - timedelta(minutes=2), mint_rt),
        ).fetchone()["id"]
        ledger.open_position(conn, book="paper_fly", mint=mint_rt, pool="P", qty_raw=1000, cost_sol=0.1, entry_price=1e-4, decision_id=did_rt, fees_sol=0.0, ts=T0 - timedelta(minutes=2))
        did_en = conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, detail) "
            "VALUES (%s,%s,%s,%s,'P','fly_enter',0.2,0.1,false,'test','{}') RETURNING id",
            (beat_id, run_id, T0, mint_en),
        ).fetchone()["id"]

        entry_rt = {"decision_id": did_rt, "mint": mint_rt, "score": 0.2, "threshold": 0.05, "info": {"pool": "P", "resq": 100.0}, "ref_price": 1e-4}
        entry_en = {"decision_id": did_en, "mint": mint_en, "score": 0.2, "threshold": 0.05, "info": {"pool": "P", "resq": 100.0}, "ref_price": 1e-4}
        m2.failed[did_rt] = {"e": entry_rt, "ts": T0 - timedelta(minutes=2), "tries": 1, "mono_ts": time.monotonic()}
        ctx = SimpleNamespace(conn=conn, m1=T0, m1_epoch=T0.timestamp(), lag_s=1.0, resqs={mint_rt: 100.0, mint_en: 100.0})
        rebuy = {mint_rt: {"score": 0.2, "threshold": 0.05, "ref_price": 1e-4}}

        # Refusal at flush: failed[did_rt] preserved, sent stays empty
        with live_mirror.defer_submits_scope() as batches:
            m2._minute(ctx, run_id=run_id, beat_id=beat_id, entries=[entry_en], rebuy=rebuy, line=0.05, table=[])
            assert did_rt in m2.failed
            assert did_rt not in m2.sent and did_en not in m2.sent
        out = live_mirror.flush_deferred_scope(batches)
        assert out == [False, False]
        assert did_rt in m2.failed
        assert did_rt not in m2.sent and did_en not in m2.sent

        # Success at flush: failed[did_rt] popped, sent populated with both
        m2.orders.allow_submit = True
        with live_mirror.defer_submits_scope() as batches:
            m2._minute(ctx, run_id=run_id, beat_id=beat_id, entries=[entry_en], rebuy=rebuy, line=0.05, table=[])
            assert did_rt in m2.failed
            assert did_rt not in m2.sent and did_en not in m2.sent
        out2 = live_mirror.flush_deferred_scope(batches)
        assert out2 == [True, True]
        assert did_rt not in m2.failed
        assert did_rt in m2.sent and did_en in m2.sent
        assert len(submitted2) == 2
        conn.rollback()


# ---------------------------------------------------------------------------
# HIGH-06: LiveMirrorBase._unsettled_buy_mints exact signature & balance_delta_despite_failed
# ---------------------------------------------------------------------------

def test_high06_unsettled_buy_mints_and_balance_delta_despite_failed():
    sig = inspect.signature(live_mirror.LiveMirrorBase._unsettled_buy_mints)
    assert list(sig.parameters) == ["self", "conn", "mints", "m1"]

    m, _ = _dummy_mirror("sol")
    m_bddf = _fresh_mint("BDDF")
    m_unk = _fresh_mint("UNK")
    m_ord = _fresh_mint("ORD")
    m_ok = _fresh_mint("OK")

    with transaction() as conn:
        # 1. balance_delta_despite_failed orphan fill (no position opened)
        ledger.record_fill(conn, order_id=None, book="live", mint=m_bddf, side="buy", token_delta=100, sol_delta_lamports=-1000,
                           price_sol=1e-4, fee_lamports=10, verified_by="balance_delta_despite_failed", ts=T0 - timedelta(minutes=10))
        # 2. unknown fill
        ledger.record_fill(conn, order_id=None, book="live", mint=m_unk, side="buy", token_delta=100, sol_delta_lamports=-1000,
                           price_sol=1e-4, fee_lamports=10, verified_by="unknown", ts=T0 - timedelta(minutes=10))
        # 3. unsettled order
        conn.execute(
            "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, slippage_bps, status, ts) "
            "VALUES ('live', 'buy', %s, %s, 1000, 100, 'submitted', %s)",
            (config.WSOL_MINT, m_ord, T0 - timedelta(minutes=5)),
        )
        # 4. balance_delta_despite_failed WITH a matching opened position (NOT an orphan)
        ledger.open_position(conn, book="live", mint=m_ok, pool="P", qty_raw=100, cost_sol=0.1, entry_price=1e-4, decision_id=None, fees_sol=0.0, ts=T0 - timedelta(minutes=9))
        ledger.record_fill(conn, order_id=None, book="live", mint=m_ok, side="buy", token_delta=100, sol_delta_lamports=-1000,
                           price_sol=1e-4, fee_lamports=10, verified_by="balance_delta_despite_failed", ts=T0 - timedelta(minutes=10))

        blocked = m._unsettled_buy_mints(conn, [m_bddf, m_unk, m_ord, m_ok], T0)
        assert blocked == {m_bddf, m_unk, m_ord}
        assert m_ok not in blocked

        # Verify _eligible_catchups uses _unsettled_buy_mints
        run_id = str(uuid.uuid4())
        conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'paper', 'running')", (run_id,))
        beat_id = conn.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1) RETURNING id", (run_id, T0)).fetchone()["id"]
        d1 = conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, detail) "
            "VALUES (%s,%s,%s,%s,'P','fly_enter',0.2,0.1,false,'t','{}') RETURNING id",
            (beat_id, run_id, T0 - timedelta(minutes=5), m_bddf),
        ).fetchone()["id"]
        ledger.open_position(conn, book="paper_fly", mint=m_bddf, pool="P", qty_raw=100, cost_sol=0.1, entry_price=1e-4, decision_id=d1, fees_sol=0.0, ts=T0 - timedelta(minutes=5))
        eligible = m._eligible_catchups(conn, T0, [(m_bddf, {"paper_entry_id": d1})])
        assert eligible == []
        conn.rollback()


# ---------------------------------------------------------------------------
# HIGH-07: Lagging catch-up yields immediately across :00 to ready live chain
# ---------------------------------------------------------------------------

def test_high07_lagging_catchup_yields_to_ready_live_chain():
    events: list[tuple[str, str, int]] = []
    clock_now = [720.0]

    class _Clock:
        def now(self) -> float:
            return clock_now[0]

    class _Eng:
        def __init__(self, chain: str, last_min: int, ready_fn):
            self.spec = SimpleNamespace(chain=chain)
            self.last_minute = last_min
            self._ready_fn = ready_fn

        def my_books(self):
            return [SimpleNamespace(name=f"b_{self.spec.chain}")]

        def ready_through(self, m1: float) -> float:
            return self._ready_fn(m1)

        def tradeable(self, minute: float, m1: float) -> bool:
            return m1 - minute <= 60

        def live_phase(self, minute: float, trade: bool = True):
            events.append((self.spec.chain, "live", int(minute)))
            return (int(minute),)

        def paper_phase(self, minute: int):
            events.append((self.spec.chain, "paper", int(minute)))
            return {"minute": minute}

        def run_minute(self, minute: float, trade: bool = True):
            events.append((self.spec.chain, "catchup", int(minute)))
            # Simulate wall clock crossing :00 during RH's first catch-up minute!
            if self.spec.chain == "rh" and int(minute) == 600:
                clock_now[0] = 781.0

    rh = _Eng("rh", last_min=540, ready_fn=lambda m1: 720.0)
    sol = _Eng("sol", last_min=660, ready_fn=lambda m1: 780.0 if clock_now[0] >= 780.0 else 720.0)

    minute_engine.run_ready([rh, sol], 720.0, utc_clock=_Clock())

    # 1. sol 720 live goes FIRST before any rh catch-up
    assert events[0] == ("sol", "live", 720)
    # 2. rh catches up minute 600 -> clock crosses 780 -> sol 780 live runs IMMEDIATELY before rh catches up 660!
    idx_rh_600 = events.index(("rh", "catchup", 600))
    idx_sol_780 = events.index(("sol", "live", 780))
    assert idx_sol_780 == idx_rh_600 + 1
    assert ("rh", "catchup", 660) not in events[:idx_sol_780]


def test_high07_lagging_catchup_yields_when_clock_crosses_boundary_before_publish():
    """Even if Solana has not finished publishing minute +60 yet at :00.1s, lagging catch-up yields across :00."""
    events: list[tuple[str, str, int]] = []
    clock_now = [725.0]

    class _Clock:
        def now(self) -> float:
            return clock_now[0]

    class _Eng:
        def __init__(self, chain: str, last_min: int, upto: float):
            self.spec = SimpleNamespace(chain=chain)
            self.last_minute = last_min
            self._upto = upto

        def my_books(self):
            return [SimpleNamespace(name=f"b_{self.spec.chain}")]

        def ready_through(self, m1: float) -> float:
            return min(m1, self._upto)

        def tradeable(self, minute: float, m1: float) -> bool:
            return True

        def live_phase(self, minute: float, trade: bool = True):
            events.append((self.spec.chain, "live", int(minute)))
            return (int(minute),)

        def paper_phase(self, minute: int):
            events.append((self.spec.chain, "paper", int(minute)))
            return {}

        def run_minute(self, minute: float, trade: bool = True):
            events.append((self.spec.chain, "catchup", int(minute)))
            clock_now[0] = 780.1  # crossed :00 boundary, sol stream hasn't published 780 yet

    rh = _Eng("rh", last_min=540, upto=720.0)
    sol = _Eng("sol", last_min=720, upto=720.0)
    minute_engine.run_ready([rh, sol], 720.0, utc_clock=_Clock())
    assert events == [("rh", "catchup", 600)]
    assert rh.last_minute == 600  # yielded before starting 660!


# ---------------------------------------------------------------------------
# HIGH-08 & HIGH-32: Autonomous FlyBook split, outcome-only e2e y_pred, _decide parity, fly_lock
# ---------------------------------------------------------------------------

class _TinyFlyNet:
    def __init__(self, scale: float = 20.0):
        self.scale = scale
        self.dev = torch.device("cpu")

    def readout(self, y_dn, u0, k, D=None, s=0):
        # Simple deterministic readout: (y_dn + u0.sum(-1))
        return y_dn + u0.sum(dim=-1)


class _TinyFly:
    def __init__(self):
        self.net = _TinyFlyNet(scale=20.0)
        self.lines = {"ev": 0.1}
        self.sizings = {"ev": []}
        self.chain_lines = {}
        self.chain_sizings = {}
        self.calls: list[tuple[str, bool, float]] = []

    def parts_all(self, X, D=None):
        d_norm = float(torch.linalg.norm(D).item()) if D is not None else 0.0
        self.calls.append(("parts_all", D is not None, d_norm))
        B = len(X)
        xt = torch.as_tensor(X[:, 0], dtype=torch.float32)
        # Make Y and u depend nonlinearly on D so end-to-end propagation differs from D=0!
        y = (xt * 2.0 + d_norm * 3.0)[:, None]
        u = torch.stack([xt + d_norm, torch.zeros_like(xt)], dim=-1)
        k = torch.ones((B, 2), dtype=torch.float32)
        return y, u, k

    def parts_all_h(self, X, D=None):
        d_norm = float(torch.linalg.norm(D).item()) if D is not None else 0.0
        self.calls.append(("parts_all_h", D is not None, d_norm))
        y, u, k = self.parts_all(X, D=D)
        # remove duplicate parts_all entry from helper call
        self.calls.pop()
        return y, u, k, torch.zeros((len(X), 4), dtype=torch.float32)

    def triggers(self, X, cols):
        return np.ones((len(X), 1), dtype=bool)


def test_high08_autonomous_flybook_defers_heavy_work_to_after_minute(monkeypatch):
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(fly_session.paper_trading, "plan_minute", lambda ctx, **kw: {"beat_id": 1, "entries": [], "rebuy": {}})
    monkeypatch.setattr(fly_session.paper_trading, "book_minute", lambda ctx, plan: {"beat_id": 1})
    monkeypatch.setattr(fly_session.fly_selector, "fly_decide", lambda fly, X, cols, V, **kw: {
        "strategy": np.array(["ev"] * len(X), dtype=object),
        "score": V[:, 0], "threshold": np.full(len(X), 0.1), "hold_s": np.full(len(X), 7200.0),
        "tables": [[] for _ in range(len(X))],
    })
    monkeypatch.setattr(fly_session.handover, "state", lambda conn, ch: {"seat": "fly"})

    fly = _TinyFly()
    D = torch.zeros((1, 2, 2))
    D[0, 0, 0] = 0.5  # active plastic D
    bank = SimpleNamespace(
        dev="cpu", D=D, fill=torch.zeros((1, 2), dtype=torch.bool), learn=torch.ones((1, 2), dtype=torch.bool),
        predict=lambda y, u0, k, s=None: ((y / 20.0)[None], None),
        frozen=lambda y, u0, s=None: (y + u0.sum(-1)) / 20.0,
        drift=lambda j=None: torch.tensor([0.1]),
    )
    events = []
    lock_held_during_score = []

    class _TrackingLock:
        def __init__(self):
            self.held = False

        def __enter__(self):
            self.held = True
            return self

        def __exit__(self, *a):
            self.held = False

    class _PendingSpy:
        def push(self, keys, *a, **k):
            events.append(("push", len(keys)))

        def __len__(self):
            return 0

    tlock = _TrackingLock()
    b = object.__new__(fly_session.FlyBook)
    b.__dict__.update(
        names=["ev"], holds={"ev": 7200.0}, idx=np.arange(3), chain="sol", boot_id=1, gate_sid=None,
        market=markets.SOL, BOOK="paper_fly", KIND="fly", run_id="r1", beat_no=0, race_started_at=0.0,
        LIVE=True, live=False, has_seat=True, rising_live=False, broker=None, brain=None,
        lines={"plastic": {"ev": 0.1}, "frozen": {"ev": 0.1}},
        sizing={"plastic": {"ev": []}}, teacher_live=None, teacher_groups=set(), teacher_models=None,
        capture_ok=False, nu_set=True, fill_choice=False, fly=fly, bank=bank, watch={}, bars={},
        _scored_rows=[], _activity=None, _live_pass=None, _phase=None, _tag_holds={}, _tag_x={},
        pending=_PendingSpy(),
        fly_lock=tlock, last_day=None, last_hour=None, last_checks={}, cfg={}, status_key="fly_status",
        learning_frozen=False, frozen=[],
    )
    b._commands = lambda conn, t: None
    b._capture = lambda H, trig, t: events.append(("capture",))
    b._teacher_allow = lambda X, t: (events.append(("teacher_allow",)), {})[1]
    b._store_scored = lambda conn: events.append(("store_scored", len(b._scored_rows)))
    b._learn = lambda conn, now: {"n": 0}
    b._write_capture = lambda: None
    b._write_state = lambda: None

    orig_score = fly_session.FlyBook._score
    def _spy_score(conn, ctx, **kw):
        lock_held_during_score.append(tlock.held)
        return orig_score(b, conn, ctx, **kw)
    b._score = _spy_score

    X = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    conn = SimpleNamespace(execute=lambda *a, **k: SimpleNamespace(fetchone=lambda: None))
    ctx = SimpleNamespace(conn=conn, m1=T0, m1_epoch=T0.timestamp(), t_start=T0.timestamp() - 60.0,
                          lag_s=0.5, trade=True, fresh=True, mints=["M1", "M2"], infos=[{}, {}], X=X, bars={})

    assert b._fast() is True
    b.on_minute(ctx)
    # on_minute MUST run ONLY the single plastic parts_all(X, D=bank_D[0]) pass — no shadow pass, no capture, no teacher_allow, no tags!
    assert fly.calls == [("parts_all", True, pytest.approx(0.5))]
    assert events == []
    assert b._scored_rows == []

    # after_minute runs under fly_lock, performs the deferred D=0 shadow pass, teacher_allow, and tags!
    b.after_minute(ctx)
    assert lock_held_during_score == [True]
    assert fly.calls == [("parts_all", True, pytest.approx(0.5)), ("parts_all", False, 0.0)]
    assert ("teacher_allow",) in events
    assert ("push", 2) in events
    assert ("store_scored", 2) in events


def test_high32_learn_outcome_only_e2e_ypred_and_fallback(monkeypatch):
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_OUTCOME_FROM_BOOK", False)
    fly = _TinyFly()
    # D has column 0 = outcome (0.4), column 1 = fill (0.9) — outcome-only D_out must have norm 0.4, NOT sqrt(0.4^2 + 0.9^2)!
    D = torch.zeros((1, 2, 2))
    D[0, 0, 0] = 0.4
    D[0, 0, 1] = 0.9
    fill = torch.tensor([[False, True]], dtype=torch.bool)
    decayed_to: list[float] = []
    seen_ypred: list[torch.Tensor] = []

    class _Bank:
        dev = "cpu"
        learn = torch.ones((1, 2), dtype=torch.bool)

        def __init__(self):
            self.D = D.clone()
            self.fill = fill

        def decay_to(self, t: float):
            decayed_to.append(t)

        def _only(self, cols: torch.Tensor, D_in=None):
            return (self.D if D_in is None else D_in) * cols.float()[None, None, :]

        def pathway_scores(self, y_dn, u0, k, s=None):
            # Fallback outcome-only linear score = 0.123
            return torch.full((1, len(y_dn)), 0.123), torch.zeros((1, len(y_dn)))

        def update(self, tags, r, now, pathway="outcome", y_pred=None):
            seen_ypred.append(y_pred.detach().clone())
            return {"n": len(tags), "mean_delta": [0.0], "mean_abs_delta": [0.0], "step": [0.0], "capped": [False]}

    bank = _Bank()
    b = object.__new__(fly_session.FlyBook)
    b.__dict__.update(
        names=["ev"], holds={"ev": 60.0}, idx=np.arange(2), chain="sol", boot_id=1,
        market=markets.SOL, BOOK="paper_fly", KIND="fly", brain=None, fly=fly, bank=bank,
        fly_lock=threading.Lock(), learning_frozen=False, frozen=[],
        hour_stats=fly_session.FlyBook._empty_stats(),
        watch={"M_FEAT": 1, "M_LEGACY": 1},
        bars={
            "M_FEAT": [(T0.timestamp(), 1.0, 1.0, 0.0), (T0.timestamp() + 60.0, 1.0, 1.2, 0.0)],
            "M_LEGACY": [(T0.timestamp(), 1.0, 1.0, 0.0), (T0.timestamp() + 60.0, 1.0, 1.1, 0.0)],
        },
        _tag_holds={},
        _tag_x={(T0.timestamp(), "M_FEAT", "ev"): np.array([1.0, 0.0], dtype=np.float32)},
        pending=plastic.PendingTags(2, 1),
        pending_fill=plastic.PendingTags(2, 1),
        fill_base={},
    )
    b._outcomes = lambda conn, keys: ({}, {})
    # Push 2 tags: one with features (_tag_x), one legacy without features
    keys = [(T0.timestamp(), "M_FEAT", "ev"), (T0.timestamp(), "M_LEGACY", "ev")]
    b.pending.push(
        keys,
        np.array([T0.timestamp(), T0.timestamp()]),
        T0.timestamp() + 60.0,
        torch.zeros(2), torch.zeros((2, 2)), torch.ones((2, 2)), torch.ones((1, 2)), s=0,
    )
    now = T0.timestamp() + 120.0
    b._learn(None, now)

    assert decayed_to == [now]
    # Outcome-only D_out excluded the 0.9 fill column, so norm passed to fly.parts_all is strictly 0.4!
    assert fly.calls == [("parts_all", True, pytest.approx(0.4))]
    assert len(seen_ypred) == 1
    yp = seen_ypred[0]
    # Row 0 (with features): readout(y=1*2 + 0.4*3=3.2, u=[1+0.4, 0]) / 20.0 = (3.2 + 1.4) / 20.0 = 0.23
    assert yp[0].item() == pytest.approx(0.23, abs=1e-5)
    # Row 1 (legacy restored without features): clean fallback to bank.pathway_scores (outcome-only) = 0.123
    assert yp[1].item() == pytest.approx(0.123, abs=1e-5)


def test_high32_decide_teacher_gated_own_score_propagates_D_like_score(monkeypatch):
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", True)
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_LEARNED_VETO", 0.02)

    per = {"ev": {"trig": np.array([True]), "score": np.array([0.2]), "allow": np.array([True]),
                  "why": np.array([""], dtype=object), "line": 0.1, "hold_min": 120, "sizing": []}}
    monkeypatch.setattr(fly_session.strategies, "decide_all", lambda models, X, cols, t, spec=None, off=None, chain=None: {k: {**v} for k, v in per.items()})

    fly = _TinyFly()
    D = torch.zeros((1, 2, 2))
    D[0, 0, 0] = 0.5
    bank = SimpleNamespace(
        dev="cpu", D=D, fill=torch.zeros((1, 2), dtype=torch.bool),
        frozen=lambda y, u0, s=None: (y + u0.sum(-1)) / 20.0,
        predict=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call linear bank.predict when has_plastic_D")),
    )

    def _make():
        b = object.__new__(fly_session.FlyBook)
        b.__dict__.update(
            names=["ev"], holds={"ev": 7200.0}, idx=np.arange(2), chain="sol", boot_id=1,
            lines={"plastic": {"ev": 0.1}, "frozen": {"ev": 0.1}}, sizing={"plastic": {"ev": []}},
            teacher_live={"strategies": {}}, teacher_groups=set(), teacher_models=None,
            capture_ok=False, nu_set=True, fill_choice=False, fly=fly, bank=bank, watch={}, bars={},
            _scored_rows=[], _live_pass=None, _tag_holds={}, _tag_x={},
            pending=SimpleNamespace(push=lambda *a, **k: None), fly_lock=threading.Lock(),
        )
        return b

    X = np.array([[1.0, 0.0]], dtype=np.float32)
    ctx = SimpleNamespace(mints=["M1"], infos=[{}], X=X, t_start=0.0, m1=T0, bars={}, conn=None)
    b1 = _make()
    d_decide = b1._decide(ctx)["decision"]
    assert ("parts_all", True, pytest.approx(0.5)) in fly.calls
    b2 = _make()
    d_score = b2._score(None, ctx)["decision"]
    assert d_decide["score"][0] == pytest.approx(d_score["score"][0], abs=1e-6)
    assert d_decide["allow"].tolist() == d_score["allow"].tolist()


# ---------------------------------------------------------------------------
# HIGH-10 & HIGH-19: runner live flag, rh_mr_session all-in ref_price, paper-halt decoupling, defer scope, TP parity
# ---------------------------------------------------------------------------

def test_high10_runner_live_includes_rh_spot_live(monkeypatch):
    monkeypatch.setattr(config, "LIVE_ENABLED", False)
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", False)
    monkeypatch.setattr(config, "ELY_LIVE_ENABLED", False)
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "RESET_ON_START", False)
    monkeypatch.setattr(runner, "record_event", lambda *a, **k: None)

    seen_live: list[bool] = []
    monkeypatch.setattr(minute_engine, "main", lambda stop_event=None, live=False, check_lock=None: seen_live.append(bool(live)))
    stop = threading.Event()
    runner._main(stop_event=stop)
    assert seen_live == [True]


def test_high10_and_high19_rh_mr_session_ref_price_paper_halt_defer_and_tp(monkeypatch):
    # HIGH-19: _mr_take_profit_x uses TAKE_PROFIT_X gated strictly by high * (1 - TAKE_PROFIT_DIP), ignoring ctx.engine.exits
    monkeypatch.setattr(config, "TAKE_PROFIT_X", 2.0)
    monkeypatch.setattr(config, "TAKE_PROFIT_DIP", 0.30)
    ctx_tp = SimpleNamespace(
        high=lambda _m: 10.0,
        engine=SimpleNamespace(exits=SimpleNamespace(x=99.0)),  # memecoin override MUST be ignored!
    )
    assert rh_mr_session._mr_take_profit_x(ctx_tp, "0xabc", 7.0) == 2.0   # 7.0 <= 10.0 * 0.70
    assert rh_mr_session._mr_take_profit_x(ctx_tp, "0xabc", 7.1) is None  # above dip line

    # HIGH-10: all-in ref_price, decoupled from paper book_halted, deferred submits discarded on rollback
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "RH_MR_STOP_LOSS_FRAC", 0.0)
    monkeypatch.setattr(config, "RH_MR_MAX_POSITIONS", 5)
    monkeypatch.setattr(config, "RH_MR_SIZE_SOL_EQ", 0.5)
    monkeypatch.setattr(config, "RH_ETH_PER_SOL", 0.04)
    monkeypatch.setattr(config, "MAX_POOL_SHARE", 0.5)
    monkeypatch.setattr(config, "RH_MIN_POSITION_ETH", 0.001)
    monkeypatch.setattr(config, "ENTRY_MAX_LAG_S", 300.0)

    mint = "0x" + uuid.uuid4().hex[:40]
    snap = {"id": 999, "note": {"deployable": True}}
    art = {"selected": {"strategy": "connors_sma50", "stop_loss_frac": 0.15}}
    book = rh_mr_session.RhMrBook(snapshot=snap, artifact=art, live=True)
    book._attached = True
    t_sig = int(T0.timestamp()) - 120
    book.pending_entries[mint] = {"sig_end": t_sig, "expire_s": t_sig + 3660, "dist": 0.12, "rt_est": 0.01, "quote_class": "weth"}

    captured_entries: list[list[dict]] = []
    submitted_live: list = []

    m_live, _sub = _dummy_mirror("rh")
    m_live.book = "live_rh_spot"

    def _submit_entries(conn, ctx, *, run_id, beat_id, entries):
        captured_entries.append(list(entries))
        for e in entries:
            m_live._submit_order(SimpleNamespace(side="buy", mint=e["mint"], size=0.02, decision_id=e["decision_id"]))
        return {"entered": len(entries)}

    m_live.submit_entries = _submit_entries
    m_live.after = lambda conn, ctx, run_id, beat_id: {"dead_bags": 0}
    monkeypatch.setattr(rh_mr_session.live_first, "signing_refused", lambda _ch: None)
    monkeypatch.setattr(rh_mr_session.live_first, "mirror_of", lambda _ch: m_live)
    monkeypatch.setattr(rh_mr_session.mr_1h, "can_trade_live", lambda conn: (True, "ok", {}))
    monkeypatch.setattr(rh_mr_session.rails, "book_halted", lambda conn, bk: bk == rh_mr_session.BOOK)
    monkeypatch.setattr(rh_mr_session.rails, "load_circuit", lambda conn, cid: SimpleNamespace(kill_switch=False, entries_paused=False))
    monkeypatch.setattr(rh_mr_session.rails, "check_book_drawdown", lambda *a, **k: False)

    with transaction() as conn:
        run_row = conn.execute("SELECT kind, status FROM runs WHERE run_id = %s", (book.run_id,)).fetchone()
        assert run_row == {"kind": "rh_mr", "status": "running"}
        ctx = SimpleNamespace(
            conn=conn, m1=T0, m1_epoch=T0.timestamp(), t_start=T0.timestamp() - 60.0, lag_s=1.0, trade=True,
            agg={mint: {"open": 0.01, "high": 0.01, "low": 0.01, "close": 0.01, "buy": 0.1, "sell": 0.1, "resq": 10.0, "pool": "0xpool", "fee_rate": 0.003}},
            prices={mint: 0.01}, resqs={mint: 10.0},
            quote_class=lambda _m: "weth", cost_label=lambda _m, _l=None: "rh_v3", fee=lambda _m: 0.003,
            mcap=lambda _m, _p: 100.0, last_resq=lambda _m: 10.0, high=lambda _m: 0.02,
        )
        # Run inside an outer defer scope (like minute_engine.live_phase)
        with live_mirror.defer_submits_scope() as outer_batches:
            res = book.on_minute(ctx)
            # Not flushed yet until outer commit!
            assert _sub == []
        assert res["entered"] == 0  # paper_rh_mr is halted -> 0 paper fills
        assert len(captured_entries) == 1 and len(captured_entries[0]) == 1
        ent = captured_entries[0][0]
        assert ent["live_only"] is True
        assert ent["take_profit_x"] == 2.0  # 0.01 <= 0.02 * (1 - 0.30)
        # Verify all-in ref_price == sz_eth / (token_delta / 1e18) strictly > ex-fee q.price
        sz_eth = 0.5 * 0.04
        q = book.broker.quote_buy(size_sol=sz_eth, price=0.01, res_quote_sol=10.0, mcap_sol=100.0, decimals=18, program_label="rh_v3", pool_fee=0.003, quote_class="weth")
        expected_all_in = sz_eth / (q.token_delta / 1e18)
        assert ent["ref_price"] == pytest.approx(expected_all_in, rel=1e-9)
        assert ent["ref_price"] > q.price

        # Flushing outer scope dispatches the buffered live intent
        live_mirror.flush_deferred_scope(outer_batches)
        assert len(_sub) == 1
        res_after = book.after_minute(ctx)
        assert res_after["entered"] == 0
        conn.rollback()
    with transaction() as conn:
        conn.execute("DELETE FROM runs WHERE run_id = %s", (book.run_id,))


# ---------------------------------------------------------------------------
# HIGH-41: live_first exits / TP / SL / sell_now with LIVE_WITHOUT_HANDOVER=0 & cleared handover
# ---------------------------------------------------------------------------

def test_high41_live_first_exits_and_sell_now_without_handover_when_open_live_exists(monkeypatch):
    monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", False)
    monkeypatch.setattr(live_first, "signing_refused", lambda _ch: None)
    monkeypatch.setattr(live_first, "_MIRRORS", {})

    calls: list[str] = []
    mint = _fresh_mint("H41")

    class _StubMirror:
        def exits(self, conn, *, m1, run_id=None):
            calls.append("exits")
            return {"exited": 1, "liquidated": 0}

        def take_profits(self, conn, *, m1, prices, run_id=None):
            calls.append("tp")
            return 1

        def stop_losses(self, conn, *, m1, prices, run_id=None):
            calls.append("sl")
            return 1

        def sell_now(self, conn, position_id):
            calls.append(f"sell_now:{position_id}")
            return 42

        def sale_result(self, did, wait_s):
            return SimpleNamespace(error=None)

    stub = _StubMirror()
    monkeypatch.setattr(live_first, "mirror", lambda ch, h=None: live_first._MIRRORS.setdefault(ch, stub))

    # 1. With NO open live position and cleared handover -> gated off
    with transaction() as conn:
        conn.execute("DELETE FROM ui_settings WHERE key = %s", (markets.SOL.handover_key,))
        conn.execute("DELETE FROM positions WHERE book = 'live' AND status = 'open'")
    assert live_first.chain_exits("sol", T0.timestamp(), live=True) is None
    assert live_first.chain_take_profits("sol", T0.timestamp(), {mint: 1.0}, live=True) == 0
    assert live_first.chain_stop_losses("sol", T0.timestamp(), {mint: 0.1}, live=True) == 0
    with pytest.raises(ValueError, match="not running"):
        live_first.sell_now("sol", 123456)
    assert calls == []

    # 2. Insert an open live position (handover still None, LIVE_WITHOUT_HANDOVER=False, mirror_of=None)
    with transaction() as conn:
        pid = ledger.open_position(conn, book="live", mint=mint, pool="P", qty_raw=100, cost_sol=0.1, entry_price=1e-4, decision_id=None, fees_sol=0.0, ts=T0)
    try:
        assert live_first.mirror_of("sol") is None
        res_ex = live_first.chain_exits("sol", T0.timestamp(), live=True)
        assert res_ex == {"exited": 1, "liquidated": 0}
        live_first._MIRRORS.clear()
        assert live_first.chain_take_profits("sol", T0.timestamp(), {mint: 1.0}, live=True) == 1
        live_first._MIRRORS.clear()
        assert live_first.chain_stop_losses("sol", T0.timestamp(), {mint: 0.1}, live=True) == 1
        live_first._MIRRORS.clear()
        # sell_now lazily constructs mirror(chain) when signing is allowed and open live exists!
        res_sn = live_first.sell_now("sol", pid, wait_s=0.1)
        assert res_sn["booked"] is False
        assert calls == ["exits", "tp", "sl", f"sell_now:{pid}"]

        # Signing refused must still block sell_now even with open live position
        monkeypatch.setattr(live_first, "signing_refused", lambda _ch: "signer offline")
        with pytest.raises(ValueError, match="may not sign"):
            live_first.sell_now("sol", pid, wait_s=0.1)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE id = %s", (pid,))
        live_first._MIRRORS.clear()


# ---------------------------------------------------------------------------
# MED-08: StrategyRotator.refresh uses CLOSED_FILTER (excludes aborted rows)
# ---------------------------------------------------------------------------

def test_med08_strategy_rotator_uses_closed_filter():
    book = "paper_rh_selector"
    strat = "ev"
    now = T0.timestamp()
    rot = regime.StrategyRotator(markets.RH, book=book, half_life_days=14.0, min_n=5)
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE book = %s", (book,))
        # 5 clean winning trades (+20%)
        for i in range(5):
            pid = ledger.open_position(conn, book=book, mint=_fresh_mint("W"), pool="P", qty_raw=100, cost_sol=0.1, entry_price=1.0,
                                       decision_id=None, fees_sol=0.0, ts=T0 - timedelta(hours=10 + i), strategy=strat)
            ledger.close_position(conn, position_id=pid, exit_price=1.2, proceeds_sol=0.12, fees_sol=0.0, decision_id=None, forced_kind=None, ts=T0 - timedelta(hours=5 + i))
        # 20 aborted -100% rows that WOULD pause the strategy if CLOSED_FILTER were missing!
        for i in range(20):
            pid = ledger.open_position(conn, book=book, mint=_fresh_mint("AB"), pool="P", qty_raw=100, cost_sol=0.1, entry_price=1.0,
                                       decision_id=None, fees_sol=0.0, ts=T0 - timedelta(hours=10 + i), strategy=strat)
            ledger.close_position(conn, position_id=pid, exit_price=0.0, proceeds_sol=0.0, fees_sol=0.0, decision_id=None, forced_kind="aborted", ts=T0 - timedelta(hours=2))
        rot.refresh(conn, now)
        assert rot.multiplier(strat) > 0.0
        assert rot.stats[strat]["n"] == 5
        conn.rollback()


# ---------------------------------------------------------------------------
# MED-09: QuietBar.refresh stands aside when fly_scored Solana rows are stale/absent
# ---------------------------------------------------------------------------

def test_med09_quiet_bar_stands_aside_when_fly_scored_stale_or_absent():
    now = T0.timestamp()
    with transaction() as conn:
        conn.execute("DELETE FROM fly_scored WHERE chain = 'sol'")
        # Populate 16 days of historical young picks (3/day for days 3..16, 0/day in last 3d -> would trigger quiet=True if fresh!)
        old_mint = _fresh_mint("QOLD")
        conn.execute("INSERT INTO corpus_meta (mint, graduated_at) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                     (old_mint, T0 - timedelta(days=20)))
        for d in range(4, 20):
            for k in range(3):
                ym = _fresh_mint(f"QY{d}_{k}")
                ts_row = T0 - timedelta(days=d, hours=k)
                conn.execute("INSERT INTO corpus_meta (mint, graduated_at) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                             (ym, ts_row - timedelta(hours=2)))
                conn.execute(
                    "INSERT INTO fly_scored (ts, mint, strategy, hold_min, score, line, bootstrap_id, teacher_allow, chain) "
                    "VALUES (%s, %s, 'ev', 120, 0.2, 0.1, 1, true, 'sol')",
                    (ts_row, ym),
                )
        # 1. Latest row is 4 days old (> 6h stale) -> MUST stand aside (quiet=False)
        qb_stale = regime.QuietBar()
        qb_stale.refresh(conn, now)
        assert qb_stale.quiet is False

        # 2. Add one fresh Solana row (1 hour ago, an old coin so young pass rate stays 0) -> now fresh, quiet triggers!
        conn.execute(
            "INSERT INTO fly_scored (ts, mint, strategy, hold_min, score, line, bootstrap_id, teacher_allow, chain) "
            "VALUES (%s, %s, 'ev', 120, 0.2, 0.1, 1, true, 'sol')",
            (T0 - timedelta(hours=1), old_mint),
        )
        qb_fresh = regime.QuietBar()
        qb_fresh.refresh(conn, now)
        assert qb_fresh.quiet is True

        # 3. Absent rows -> stands aside
        conn.execute("DELETE FROM fly_scored WHERE chain = 'sol'")
        qb_empty = regime.QuietBar()
        qb_empty.refresh(conn, now)
        assert qb_empty.quiet is False
        conn.rollback()


# ---------------------------------------------------------------------------
# MED-10: crash_exit marks unconfirmed entries confirmed=False until quote confirms
# ---------------------------------------------------------------------------

def test_med10_crash_exit_unconfirmed_not_returned_by_crashed(monkeypatch):
    w = crash_exit.Watch()
    t0 = T0.timestamp()
    w.held = {"M_CRASH": (t0, 1.0)}
    w.refreshed = t0 + 10 ** 6
    dispatched: list[tuple] = []
    monkeypatch.setattr(crash_exit._SELL_POOL, "submit", lambda fn, *a: dispatched.append((fn, a)))
    monkeypatch.setattr(live_first, "crash_sale", lambda *a: 1)

    w.observe("M_CRASH", t0, 1.0, now=t0, trade_sol=1.0, signature="s0")
    w.observe("M_CRASH", t0 + 10.0, 0.70, now=t0 + 10.0, trade_sol=1.0, signature="s1")

    assert len(dispatched) == 1
    # Unconfirmed entry exists in w.crashes with confirmed=False, and crashed() MUST return None!
    assert w.crashes["M_CRASH"][4] is False
    assert w.crashed("M_CRASH", T0) is None

    # Rejected live quote pops unconfirmed candidate and keeps crashed() == None
    monkeypatch.setattr(w, "_confirm_live_quote", lambda mint, high, chain="sol": (False, None))
    fn, args = dispatched.pop()
    fn(*args)
    assert "M_CRASH" not in w.crashes
    assert w.crashed("M_CRASH", T0) is None

    # Confirmed live quote flips confirmed=True so crashed() returns (ts, price)
    w.observe("M_CRASH", t0 + 30.0, 0.65, now=t0 + 30.0, trade_sol=1.0, signature="s3")
    assert len(dispatched) == 1
    assert w.crashes["M_CRASH"][4] is False
    assert w.crashed("M_CRASH", T0) is None
    monkeypatch.setattr(w, "_confirm_live_quote", lambda mint, high, chain="sol": (True, 0.65))
    fn, args = dispatched.pop()
    fn(*args)
    assert w.crashes["M_CRASH"][4] is True
    assert w.crashed("M_CRASH", T0) == (t0 + 30.0, 0.65)


# ---------------------------------------------------------------------------
# MED-12: SelectorBook.prepare_reload + minute_engine defers reloads/admit to mid_minute
# ---------------------------------------------------------------------------

def test_med12_selector_prepare_reload_and_minute_engine_defers_to_mid_minute(monkeypatch, tmp_path):
    # 1. SelectorBook.prepare_reload does not mutate self until apply_reload
    dummy_file = tmp_path / "sel.pkl"
    dummy_file.write_bytes(b"x")
    new_model = SimpleNamespace(cols=["ret_1m"], horizon_min=60, threshold=0.12)
    sb = object.__new__(selector_session.SelectorBook)
    sb.chain = "sol"
    sb.market = markets.SOL
    sb.BOOK = "paper_selector"
    sb.run_id = str(uuid.uuid4())
    sb.snapshot_id = 1
    sb.model = SimpleNamespace(cols=["ret_1m"], horizon_min=120, threshold=0.05)
    sb.idx = np.array([0])
    sb.horizon_s = 7200
    sb._swap_lock = threading.Lock()

    monkeypatch.setattr(selector_session, "chain_pin", lambda conn, ch: None)
    monkeypatch.setattr(selector_session, "deployed", lambda conn, ch: {"id": 2, "path": str(dummy_file), "sha256": None})
    monkeypatch.setattr(selector_session, "_load_selector_verified", lambda r: new_model)
    monkeypatch.setattr(selector_session, "chain_deployable", lambda m, ch, pinned=False: (True, ""))
    monkeypatch.setattr(selector_session, "record_event", lambda *a, **k: None)

    prepared = sb.prepare_reload()
    assert prepared is not None and prepared["id"] == 2
    assert sb.snapshot_id == 1  # untouched before apply_reload!
    assert sb.horizon_s == 7200

    with transaction() as conn:
        conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'paper', 'running')", (sb.run_id,))
    try:
        assert sb.apply_reload(prepared) is True
        assert sb.snapshot_id == 2
        assert sb.horizon_s == 3600
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM runs WHERE run_id = %s", (sb.run_id,))

    # 2. minute_engine.main defers _apply_reloads and admit_books until not ran AND mid_minute
    stop = threading.Event()
    trace: list[str] = []
    iter_no = [0]
    mid_seq = [True, True, False, True]  # before iter1: submit; after iter1: ran -> skip; after iter2: not mid -> defer; after iter3: mid & not ran -> apply!

    class _Eng:
        def __init__(self):
            self.books = []
            self.last_minute = 0
        def warm_up(self, _m): pass
        def my_books(self): return []

    class _Clock:
        def start(self): return self
        def close(self): pass

    class _DoneFut:
        def done(self): return True
        def result(self): return [("book", {"id": 2}, True)]

    def _run_ready(_engines, _m1, utc_clock=None):
        iter_no[0] += 1
        trace.append(f"run_ready:{iter_no[0]}")
        if iter_no[0] == 1:
            return [(_Eng(), 60, None)]  # ran is truthy on iter 1 -> MUST NOT apply reload
        if iter_no[0] >= 3:
            stop.set()
        return []

    def _mid(_now):
        idx = min(iter_no[0], len(mid_seq) - 1)
        return mid_seq[idx]

    monkeypatch.setattr(minute_engine.markets, "enabled", lambda: [markets.SOL])
    monkeypatch.setattr(minute_engine, "MinuteEngine", lambda **kw: _Eng())
    monkeypatch.setattr(minute_engine, "MODEL_CHECK_S", 0.0)
    admit_calls = [0]
    def _admit(*a, **k):
        admit_calls[0] += 1
        if admit_calls[0] == 1:
            return [SimpleNamespace(name="b", finish=lambda: None)]
        trace.append("admit_books")
        return []
    monkeypatch.setattr(minute_engine, "admit_books", _admit)
    monkeypatch.setattr(minute_engine, "run_ready", _run_ready)
    monkeypatch.setattr(minute_engine, "_apply_reloads", lambda p: trace.append("apply_reloads"))
    monkeypatch.setattr(minute_engine, "sync_live_owners", lambda b: None)
    monkeypatch.setattr(minute_engine._RELOAD_POOL, "submit", lambda fn, snap: trace.append("submit_reload") or _DoneFut())
    monkeypatch.setattr(minute_engine.live_first, "LiveClock", lambda *a, **k: _Clock())
    monkeypatch.setattr(minute_engine.live_first, "idle_mirrors", lambda: None)
    monkeypatch.setattr(minute_engine.live_first, "wait_published", lambda _s, _seq=None: None)
    monkeypatch.setattr(minute_engine.live_first, "mid_minute", _mid)
    monkeypatch.setattr(minute_engine, "release_stamp", lambda: "v1")

    minute_engine.main(stop_event=stop, live=False)
    # apply_reloads & admit_books must ONLY run after iter 3 (not on iter 1 when ran, not on iter 2 when not mid_minute)
    assert trace.index("apply_reloads") > trace.index("run_ready:3")
    assert trace.index("admit_books") > trace.index("apply_reloads")
    assert trace.count("apply_reloads") == 1


# ---------------------------------------------------------------------------
# MED-25a, MED-25b, MED-25d: FlyBook chain forwarding & governance return_cap
# ---------------------------------------------------------------------------

def test_med25a_25b_25d_flybook_chain_and_return_cap(monkeypatch):
    # MED-25a: _rollback passes chain=self.chain to pipeline.request_run
    req_calls: list[dict] = []
    from fly_trader.train import pipeline
    monkeypatch.setattr(pipeline, "request_run", lambda **kw: req_calls.append(kw))
    monkeypatch.setattr(fly_session, "record_event", lambda *a, **k: None)

    b = object.__new__(fly_session.FlyBook)
    b.__dict__.update(
        chain="ely", boot_id=1, names=["ev"],
        bank=SimpleNamespace(learn=torch.ones((1, 2), dtype=torch.bool), D=torch.ones((1, 2, 2))),
        checks_paused_until={},
        rollbacks={"ev": [T0.timestamp() - 10.0, T0.timestamp() - 5.0]}, frozen=[],
    )
    rb_conn = SimpleNamespace(execute=lambda *a, **k: SimpleNamespace(fetchall=lambda: []))
    b._rollback(rb_conn, T0.timestamp(), {"triggers": ["drift"]}, None, count=True, name="ev")
    assert req_calls and req_calls[0]["chain"] == "ely" and req_calls[0]["fly"] is True

    # MED-25b: _teacher_allow, _restored_parts, _teacher_scores forward chain=self.chain ("ely")
    seen_chains: list[tuple[str, str | None]] = []
    monkeypatch.setattr(fly_session.strategies, "decide_all", lambda models, X, cols, t, spec=None, off=None, chain=None: (
        seen_chains.append(("decide_all", chain)), {"ev": {"allow": np.array([True])}}
    )[1])
    monkeypatch.setattr(fly_session.strategies, "decide", lambda models, X, cols, t, spec=None, per=None, off=None, chain=None: (
        seen_chains.append(("decide", chain)), {"strategy": np.array(["ev"], dtype=object), "allow": np.array([True])}
    )[1])
    monkeypatch.setattr(fly_session.fly_selector, "teacher_scores", lambda models, X, t, names, cols, chain=None: (
        seen_chains.append(("teacher_scores", chain)), np.array([[0.2]])
    )[1])
    monkeypatch.setattr(config, "FLY_SCORE", "teacher")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", True)

    b2 = object.__new__(fly_session.FlyBook)
    b2.__dict__.update(
        chain="ely", names=["ev"], idx=np.arange(2),
        teacher_models={"strategies": {}}, teacher_live={"strategies": {}},
        fly=SimpleNamespace(parts_all=lambda X: (torch.zeros((len(X), 1)), torch.zeros((len(X), 2)), torch.ones((len(X), 2)))),
        bank=SimpleNamespace(dev="cpu", head_for=lambda t, u, s=None: t),
    )
    X = np.zeros((1, 2), dtype=np.float32)
    b2._teacher_allow(X, 100.0)
    b2._teacher_scores(X, 100.0)
    b2._restored_parts(100.0, "ev", [{"x": [0.0, 0.0], "score": 0.2, "line": 0.1}])
    assert ("decide_all", "ely") in seen_chains
    assert ("teacher_scores", "ely") in seen_chains
    assert ("decide", "ely") in seen_chains

    # MED-25d: _checks passes return_cap=strategies.RANDOM_REMOVAL_CAP to gov.check
    seen_caps: list = []
    monkeypatch.setattr(fly_session.gov, "check", lambda *a, **kw: (seen_caps.append(kw.get("return_cap")), {"ok": True})[1])
    b3 = object.__new__(fly_session.FlyBook)
    b3.__dict__.update(
        chain="sol", boot_id=1, names=["ev"], holds={"ev": 7200.0},
        _drift=lambda j: 0.0,
    )
    fake_conn = SimpleNamespace(execute=lambda *a, **k: SimpleNamespace(fetchall=lambda: []))
    b3._checks(fake_conn, T0.timestamp())
    assert seen_caps == [strategies.RANDOM_REMOVAL_CAP]


# ---------------------------------------------------------------------------
# LOW-02c: _restore_tags restores hold_min into _tag_holds
# ---------------------------------------------------------------------------

def test_low02c_restore_tags_restores_hold_min(monkeypatch):
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    t_row = T0 - timedelta(minutes=30)
    b = object.__new__(fly_session.FlyBook)
    b.__dict__.update(
        chain="sol", boot_id=9991, names=["ev"], holds={"ev": 7200.0}, idx=np.arange(2),
        applied_through=t_row.timestamp() - 60.0,
        teacher_live=None, watch={}, _tag_holds={}, _tag_x={},
        pending=plastic.PendingTags(2, 1), pending_fill=plastic.PendingTags(2, 1), fill_base={},
        fly=SimpleNamespace(parts_all=lambda X: (torch.zeros((len(X), 1)), torch.zeros((len(X), 2)), torch.ones((len(X), 2)))),
        bank=SimpleNamespace(dev="cpu"),
    )
    mint = _fresh_mint("L02C")
    with transaction() as conn:
        conn.execute(
            "INSERT INTO fly_scored (ts, mint, strategy, hold_min, x, score, line, bootstrap_id, state, chain) "
            "VALUES (%s, %s, 'ev', 60, %s, 0.25, 0.10, 9991, 'pending', 'sol')",
            (t_row, mint, [1.0, 2.0]),
        )
        b._restore_tags(conn)
        key = (t_row.timestamp(), mint, "ev")
        assert b._tag_holds[key] == 3600.0
        assert key in b._tag_x and np.allclose(b._tag_x[key], [1.0, 2.0])
        assert len(b.pending) == 1
        # Verify due timestamp uses 3600s (hold_min=60), NOT 7200s (self.holds["ev"])
        assert b.pending.pop_due(t_row.timestamp() + 3600.0 + fly_session.LABEL_LAG_S + 1.0) is not None
        conn.rollback()


def test_restore_tags_gpu_device_alignment(monkeypatch):
    """_restored_parts must align ``w`` to ``y.device`` and _restore_tags must not crash on non-CPU accelerators (ROCm/CUDA/MPS)."""
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(config, "FLY_SCORE", "own")
    # 1. Always-on device check via PyTorch 'meta' device (catches CPU-vs-GPU index mismatch even on CPU-only CI).
    b_meta = object.__new__(fly_session.FlyBook)
    b_meta.__dict__.update(
        chain="sol", boot_id=9992, names=["ev"], holds={"ev": 7200.0}, idx=np.arange(2),
        teacher_live=None,
        fly=SimpleNamespace(parts_all=lambda X: (
            torch.zeros((len(X), 1), device="meta"),
            torch.zeros((len(X), 2), device="meta"),
            torch.zeros((len(X), 2), device="meta"),
        )),
    )
    parts = b_meta._restored_parts(100.0, "ev", [{"x": [1.0, 2.0], "score": 0.25, "line": 0.10}])
    assert parts is not None
    _rs, y_m, _u0_m, _k_m, w_m, _j = parts
    assert w_m.device == y_m.device == torch.device("meta")

    # 2. Full _restore_tags round-trip on a real non-CPU accelerator when present (MPS on macOS, CUDA/ROCm on Linux).
    accel = (
        torch.device("cuda") if torch.cuda.is_available()
        else (torch.device("mps") if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else None)
    )
    if accel is not None:
        t_row = T0 - timedelta(minutes=30)
        b = object.__new__(fly_session.FlyBook)
        b.__dict__.update(
            chain="sol", boot_id=9992, names=["ev"], holds={"ev": 7200.0}, idx=np.arange(2),
            applied_through=t_row.timestamp() - 60.0,
            teacher_live=None, watch={}, _tag_holds={}, _tag_x={},
            pending=plastic.PendingTags(2, 1), pending_fill=plastic.PendingTags(2, 1), fill_base={},
            fly=SimpleNamespace(parts_all=lambda X: (
                torch.zeros((len(X), 1), device=accel),
                torch.zeros((len(X), 2), device=accel),
                torch.ones((len(X), 2), device=accel),
            )),
            bank=SimpleNamespace(dev=accel),
        )
        mint = _fresh_mint("GPU_RT")
        with transaction() as conn:
            conn.execute(
                "INSERT INTO fly_scored (ts, mint, strategy, hold_min, x, score, line, bootstrap_id, state, chain) "
                "VALUES (%s, %s, 'ev', 60, %s, 0.25, 0.10, 9992, 'pending', 'sol')",
                (t_row, mint, [1.0, 2.0]),
            )
            b._restore_tags(conn)
            assert len(b.pending) == 1
            conn.rollback()


# ---------------------------------------------------------------------------
# LOW-02d: _enter_kind seat-aware, FlyBook._outcomes excludes live_only, live_only_plan populates paid/rebuy
# ---------------------------------------------------------------------------

def test_low02d_enter_kind_outcomes_and_live_only_plan_paid(monkeypatch):
    m_sol, _ = _dummy_mirror("sol")
    m_rh, _ = _dummy_mirror("rh")
    with transaction() as conn:
        conn.execute("DELETE FROM ui_settings WHERE key IN (%s, %s)", (markets.SOL.handover_key, markets.RH.handover_key))
        # Selector holds seat (no handover row) -> selector_enter / selector_rh_enter
        assert m_sol._enter_kind(conn) == "selector_enter"
        assert m_rh._enter_kind(conn) == "selector_rh_enter"
        # Fly holds seat -> fly_enter / fly_rh_enter
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s)", (markets.SOL.handover_key, json.dumps({"seat": "fly"})))
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s)", (markets.RH.handover_key, json.dumps({"seat": "fly"})))
        assert m_sol._enter_kind(conn) == "fly_enter"
        assert m_rh._enter_kind(conn) == "fly_rh_enter"
        conn.rollback()

    # FlyBook._outcomes ignores live_only decisions
    b = object.__new__(fly_session.FlyBook)
    b.__dict__.update(BOOK="paper_fly", KIND="fly", market=markets.SOL)
    mint = _fresh_mint("L02D_O")
    with transaction() as conn:
        run_id = str(uuid.uuid4())
        conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'paper', 'running')", (run_id,))
        beat_id = conn.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1) RETURNING id", (run_id, T0)).fetchone()["id"]
        d_lo = conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, detail) "
            "VALUES (%s,%s,%s,%s,'P','fly_enter',0.2,0.1,false,'catchup',%s) RETURNING id",
            (beat_id, run_id, T0, mint, json.dumps({"book": "live", "strategy": "ev", "live_only": True})),
        ).fetchone()["id"]
        pid = ledger.open_position(conn, book="live", mint=mint, pool="P", qty_raw=100, cost_sol=0.1, entry_price=1.0, decision_id=d_lo, fees_sol=0.0, ts=T0)
        ledger.close_position(conn, position_id=pid, exit_price=1.5, proceeds_sol=0.15, fees_sol=0.0, decision_id=None, forced_kind=None, ts=T0 + timedelta(minutes=10))
        key = (T0.timestamp() - 60.0, mint, "ev")
        bk_out, lv_out = b._outcomes(conn, [key])
        assert key not in bk_out and key not in lv_out
        conn.rollback()

    # paper_trading.plan_minute(..., live_only_plan=True) populates paid & rebuy from live_book / paper_selector open positions
    mint_held = _fresh_mint("L02D_P")
    with transaction() as conn:
        run_id = str(uuid.uuid4())
        conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'paper', 'running')", (run_id,))
        beat_id = conn.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1) RETURNING id", (run_id, T0)).fetchone()["id"]
        d_p = conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, detail) "
            "VALUES (%s,%s,%s,%s,'P','selector_enter',0.2,0.1,false,'t','{}') RETURNING id",
            (beat_id, run_id, T0 - timedelta(minutes=5), mint_held),
        ).fetchone()["id"]
        ledger.open_position(conn, book="paper_selector", mint=mint_held, pool="P", qty_raw=1000, cost_sol=0.1, entry_price=1e-4, decision_id=d_p, fees_sol=0.0, ts=T0 - timedelta(minutes=5))
        ctx = SimpleNamespace(
            conn=conn, m1=T0, m1_epoch=T0.timestamp(), lag_s=1.0, prices={mint_held: 1e-4}, resqs={mint_held: 100.0},
            cost_label=lambda _m, l=None: l or "pump_amm", fee=lambda _m: 0.0025,
            high=lambda _m: 1e-4, last_resq=lambda _m: 100.0,
        )
        info = {"pool": "P", "price": 1e-4, "resq": 100.0, "mcap": 500.0, "decimals": 6, "program_label": "pump_amm", "age_h": 2.0}
        plan = paper_trading.plan_minute(
            ctx, book="paper_selector", run_id=run_id, beat_no=1, broker=PaperBroker("paper_selector"), kind="selector",
            mints=[mint_held], infos=[info], scores=np.array([0.25]), threshold=0.10, table=[], horizon_s=7200.0,
            reuse_beat_id=beat_id, live_only_plan=True, decision_book="live",
        )
        assert mint_held in plan["rebuy"]
        assert "ref_price" in plan["rebuy"][mint_held]
        assert plan["rebuy"][mint_held]["paper_entry_id"] == d_p
        assert plan["buys"] == []
        conn.rollback()


# ---------------------------------------------------------------------------
# LOW-02f: rails.set_entries_paused upsert & handover.evaluate requires n_fly > 0
# ---------------------------------------------------------------------------

def test_low02f_rails_upsert_and_handover_n_fly_guard():
    cid = 98
    with transaction() as conn:
        conn.execute("DELETE FROM circuit_state WHERE id = %s", (cid,))
    try:
        rails.set_entries_paused(True, circuit_id=cid)
        with transaction() as conn:
            row = conn.execute("SELECT entries_paused FROM circuit_state WHERE id = %s", (cid,)).fetchone()
            assert row is not None and row["entries_paused"] is True
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM circuit_state WHERE id = %s", (cid,))

    # handover.evaluate must NEVER promote fly when n_fly == 0 even if min_trades=0 and beat_selector=False
    ev = handover.evaluate(
        now=T0.timestamp(), race_started_at=T0.timestamp() - 30 * 86400.0,
        fly_pnl=0.0, fly_cost=0.0, n_fly=0, sel_pnl=0.0, sel_cost=0.0, n_sel=0,
        fly_leads=False, days=7, min_race_days=1, min_trades=0, beat_selector=False,
    )
    assert ev["fly_ahead"] is False
    assert ev["lead"] == "selector"


# ---------------------------------------------------------------------------
# LOW-03f: FlyBook passes expected_sha256 to fly_selector.load & acquires _MPS_LOCK on MPS
# ---------------------------------------------------------------------------

def test_low03f_fly_load_sha256_and_mps_lock(monkeypatch):
    seen_loads: list[tuple[str, str | None]] = []
    lock_acquired: list[bool] = []

    class _SpyLock:
        def __enter__(self):
            lock_acquired.append(True)
            return self
        def __exit__(self, *a):
            pass

    monkeypatch.setattr(fly_session, "_MPS_LOCK", _SpyLock())
    monkeypatch.setattr(fly_session.brain_device, "resolve", lambda: SimpleNamespace(type="mps"))

    def _fake_load(path, expected_sha256=None):
        seen_loads.append((str(path), expected_sha256))
        return SimpleNamespace(net=SimpleNamespace(dev=torch.device("cpu")))

    monkeypatch.setattr(fly_session.fly_selector, "load", _fake_load)
    monkeypatch.setattr(fly_session.fly_selector, "latest_paper_admissible", lambda conn, chain="sol": {"id": 2, "path": "/tmp/f2.pt", "sha256": "deadbeef" * 8})
    monkeypatch.setattr(fly_session.FlyBook, "_prepare_deployed_gate", staticmethod(lambda self, cur_gate_sid=None: None))
    monkeypatch.setattr(fly_session.FlyBook, "_load_teacher_models_readonly", staticmethod(lambda bid, boot: (None, None, set(), None)))
    from fly_trader.train import fly_replay
    monkeypatch.setattr(fly_replay, "verdict", lambda ch: {})

    b = object.__new__(fly_session.FlyBook)
    b.__dict__.update(brain=None, chain="sol", boot_id=1)
    prepared = b.prepare_reload()
    assert prepared is not None
    assert lock_acquired == [True]
    assert seen_loads == [("/tmp/f2.pt", "deadbeef" * 8)]


# ---------------------------------------------------------------------------
# CLEAN-02 / HIGH-05: Canonical LiveMirrorBase.gap(self, conn, days: int | None = None) -> dict
# ---------------------------------------------------------------------------

def test_clean02_canonical_live_mirror_gap(monkeypatch):
    sig = inspect.signature(live_mirror.LiveMirrorBase.gap)
    assert list(sig.parameters) == ["self", "conn", "days"]
    assert sig.parameters["days"].default is None
    assert "gap" not in fly_live.LiveMirror.__dict__  # inherited from LiveMirrorBase

    monkeypatch.setattr(live_mirror, "GAP_TRADES", 2)
    monkeypatch.setattr(live_mirror, "GAP_MAX", 0.02)
    monkeypatch.setattr(live_mirror, "record_event", lambda *a, **k: None)

    m_sol, _ = _dummy_mirror("sol")
    with transaction() as conn:
        conn.execute("DELETE FROM ui_settings WHERE key = %s", (markets.SOL.handover_key,))
        conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = %s", (markets.SOL.circuit_id,))
        conn.execute("DELETE FROM positions WHERE book IN ('live', 'paper_selector', 'paper_fly')")
        run_id = str(uuid.uuid4())
        conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'paper', 'running')", (run_id,))
        beat_id = conn.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1) RETURNING id", (run_id, T0)).fetchone()["id"]

        # 2 paired selector trades where live trails paper_selector by -10pp each
        for i in range(2):
            mint = _fresh_mint(f"CL02_{i}")
            did = conn.execute(
                "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, detail) "
                "VALUES (%s,%s,%s,%s,'P','selector_enter',0.2,0.1,false,'t','{}') RETURNING id",
                (beat_id, run_id, T0 - timedelta(hours=3 - i), mint),
            ).fetchone()["id"]
            p_p = ledger.open_position(conn, book="paper_selector", mint=mint, pool="P", qty_raw=100, cost_sol=0.1, entry_price=1.0, decision_id=did, fees_sol=0.0, ts=T0 - timedelta(hours=3 - i))
            ledger.close_position(conn, position_id=p_p, exit_price=1.1, proceeds_sol=0.11, fees_sol=0.0, decision_id=None, forced_kind=None, ts=T0 - timedelta(hours=2 - i))
            p_l = ledger.open_position(conn, book="live", mint=mint, pool="P", qty_raw=100, cost_sol=0.1, entry_price=1.0, decision_id=did, fees_sol=0.0, ts=T0 - timedelta(hours=3 - i))
            ledger.close_position(conn, position_id=p_l, exit_price=1.0, proceeds_sol=0.10, fees_sol=0.0, decision_id=None, forced_kind=None, ts=T0 - timedelta(hours=2 - i))

        # 1 selector_add trade with huge +100% live gain — MUST be excluded by add_kind!
        mint_add = _fresh_mint("CL02_ADD")
        did_a = conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, detail) "
            "VALUES (%s,%s,%s,%s,'P','selector_enter',0.2,0.1,false,'t','{}') RETURNING id",
            (beat_id, run_id, T0 - timedelta(hours=1), mint_add),
        ).fetchone()["id"]
        conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, detail) "
            "VALUES (%s,%s,%s,%s,'P','selector_add',0.2,0.1,false,'add',%s)",
            (beat_id, run_id, T0 - timedelta(minutes=30), mint_add, json.dumps({"of_entry": did_a})),
        )
        p_pa = ledger.open_position(conn, book="paper_selector", mint=mint_add, pool="P", qty_raw=100, cost_sol=0.1, entry_price=1.0, decision_id=did_a, fees_sol=0.0, ts=T0 - timedelta(hours=1))
        ledger.close_position(conn, position_id=p_pa, exit_price=1.0, proceeds_sol=0.10, fees_sol=0.0, decision_id=None, forced_kind=None, ts=T0 - timedelta(minutes=10))
        p_la = ledger.open_position(conn, book="live", mint=mint_add, pool="P", qty_raw=100, cost_sol=0.1, entry_price=1.0, decision_id=did_a, fees_sol=0.0, ts=T0 - timedelta(hours=1))
        ledger.close_position(conn, position_id=p_la, exit_price=2.0, proceeds_sol=0.20, fees_sol=0.0, decision_id=None, forced_kind=None, ts=T0 - timedelta(minutes=10))

        res = m_sol.gap(conn, days=7)
        assert res["mirror"] == "paper_selector"
        assert res["trades"] == 2  # selector_add excluded!
        assert res["paused"] is True
        assert rails.load_circuit(conn, markets.SOL.circuit_id).entries_paused is True
        conn.rollback()
