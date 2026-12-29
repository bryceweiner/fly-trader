"""Adaptive strategy rotator (Robinhood Chain, agent/regime.StrategyRotator):
strictly causal exponentially-weighted per-book stake multiplier (HL=14d, min_n=10),
RH-only via markets.RULES['strategy_rotator'], paper-first with live_rh gated behind
config.RH_ROTATOR_LIVE, savepoint-safe DB reads, and end-to-end wiring through
MinuteEngine, paper_trading, sizing, and live_mirror."""
from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import psycopg
import pytest

from fly_trader import config, markets
from fly_trader.agent import minute_engine as me, paper_trading as pt, regime, sizing
from fly_trader.execution import ledger
from fly_trader.execution.broker_paper import PaperBroker

DAY = 86400.0
NOW = 1_800_000_000.0
PREFIX = "0xRSR"


def _clear(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM positions WHERE mint LIKE %s", (f"{PREFIX}%",))
        cur.execute("DELETE FROM decisions WHERE mint LIKE %s", (f"{PREFIX}%",))
        cur.execute("DELETE FROM beats WHERE notes::text LIKE %s", (f"%{PREFIX}%",))
        cur.execute("DELETE FROM wealth_marks WHERE book IN ('paper_rh_selector', 'paper_rh_fly', 'live_rh') AND ts >= %s",
                    (datetime.fromtimestamp(NOW - 30 * DAY, timezone.utc),))
        cur.execute("DELETE FROM events WHERE source = 'regime' AND message LIKE 'Robinhood Chain strategy rotator%'")
    conn.commit()


def _insert_closed(conn, book: str, mint: str, strategy: str | None, closed_s: float | None,
                   cost: float, realized: float | None, *, status: str = "closed", chain: str = "rh") -> None:
    opened_dt = datetime.fromtimestamp((closed_s if closed_s is not None else NOW) - 3600.0, timezone.utc)
    closed_dt = datetime.fromtimestamp(closed_s, timezone.utc) if closed_s is not None else None
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO positions (book, mint, opened_at, closed_at, qty, cost_sol, entry_price, realized_sol, status, chain, strategy)
               VALUES (%s, %s, %s, %s, 1, %s, 1.0, %s, %s, %s, %s)""",
            (book, mint, opened_dt, closed_dt, cost, realized, status, chain, strategy),
        )
    conn.commit()


def test_exact_causal_weighted_math_and_clipping():
    # 10 trades: 5 older huge winners (+50x -> clipped to +20x) and 5 recent mild losses (-0.10).
    # Verify exact agreement with independent reference math.
    rows = []
    for k in range(5):
        rows.append(("alpha", NOW - (28.0 + k) * DAY, 0.01, 0.50))          # raw +50.0 -> clipped +20.0
    for k in range(5):
        rows.append(("alpha", NOW - (0.5 + k * 0.2) * DAY, 0.01, -0.001))   # -0.10
    # Strictly ignored: closed_s == now, closed_s > now, zero cost, None strategy, non-finite
    rows += [
        ("alpha", NOW, 0.01, 10.0),
        ("alpha", NOW + 60.0, 0.01, 10.0),
        ("alpha", NOW - DAY, 0.0, 1.0),
        ("alpha", NOW - DAY, -0.01, 1.0),
        ("alpha", NOW - DAY, 0.01, float("nan")),
        ("alpha", NOW - DAY, float("inf"), 1.0),
        ("alpha", NOW - DAY, 1e-308, 1e308),   # overflow ratio -> dropped
        (None, NOW - DAY, 0.01, 1.0),
    ]
    res = regime.rotator_stats(rows, NOW)
    st = res["alpha"]
    assert st["n"] == 10

    ws = [math.exp(-math.log(2.0) * ((28.0 + k) * DAY) / (14.0 * DAY)) for k in range(5)] + \
         [math.exp(-math.log(2.0) * ((0.5 + k * 0.2) * DAY) / (14.0 * DAY)) for k in range(5)]
    rs = [20.0] * 5 + [-0.10] * 5
    sw = sum(ws); sw2 = sum(w * w for w in ws)
    n_eff = (sw * sw) / sw2
    mu = sum(w * r for w, r in zip(ws, rs)) / sw
    var = sum(w * (r - mu) ** 2 for w, r in zip(ws, rs)) / sw
    se = math.sqrt(max(var, 1e-6) / max(1.0, n_eff))
    t = mu / max(se, 1e-6)
    expected = max(0.0, min(1.5, 1.0 + 0.5 * (t / 1.5))) if mu >= 0 else max(0.0, min(1.0, 1.0 + t))
    assert math.isclose(st["n_eff"], n_eff, rel_tol=1e-12)
    assert math.isclose(st["mu"], mu, rel_tol=1e-12)
    assert math.isclose(st["var"], var, rel_tol=1e-12)
    assert math.isclose(st["se"], se, rel_tol=1e-12)
    assert math.isclose(st["t"], t, rel_tol=1e-12)
    assert math.isclose(st["mult"], expected, rel_tol=1e-12)
    assert st["paused"] == (expected <= 0.0)


def test_cold_start_positive_cap_and_negative_throttle_to_pause():
    # Cold start: 9 winning trades -> neutral 1.0
    cold = [("s", NOW - (k + 1) * 3600.0, 0.01, 0.05) for k in range(9)]
    assert regime.rotator_stats(cold, NOW)["s"]["mult"] == 1.0
    assert regime.rotator_stats(cold, NOW)["s"]["paused"] is False

    # Strong winner: capped at 1.5
    win = [("s", NOW - (k + 1) * 3600.0, 0.01, 0.005 + (k % 2) * 0.001) for k in range(12)]
    ws = regime.rotator_stats(win, NOW)["s"]
    assert ws["mu"] > 0 and ws["t"] > 1.5 and ws["mult"] == 1.5 and ws["paused"] is False

    # Mild winner: smoothly between 1.0 and 1.5
    mild_w = [("s", NOW - (k + 1) * 3600.0, 0.01, 0.002 if k % 2 == 0 else -0.0015) for k in range(12)]
    mws = regime.rotator_stats(mild_w, NOW)["s"]
    assert 1.0 < mws["mult"] < 1.5 and mws["paused"] is False

    # Mild loser: smoothly between 0.0 and 1.0
    mild_l = [("s", NOW - (k + 1) * 3600.0, 0.01, -0.002 if k % 2 == 0 else 0.0015) for k in range(12)]
    mls = regime.rotator_stats(mild_l, NOW)["s"]
    assert 0.0 < mls["mult"] < 1.0 and mls["paused"] is False

    # Strong loser: hard pause at 0.0
    lose = [("s", NOW - (k + 1) * 3600.0, 0.01, -0.003 - (k % 2) * 0.001) for k in range(12)]
    ls = regime.rotator_stats(lose, NOW)["s"]
    assert ls["mu"] < 0 and ls["t"] <= -1.0 and ls["mult"] == 0.0 and ls["paused"] is True

    # Underflow weights (ancient trades) fail neutral 1.0
    ancient = [("s", NOW - 10_000.0 * DAY - k * DAY, 0.01, -0.01) for k in range(12)]
    assert regime.rotator_stats(ancient, NOW)["s"]["mult"] == 1.0


def test_sizing_respects_rotator_mult_and_hard_caps():
    table = [{"lo": 0.0, "n": 100, "mean": 0.05, "win": 0.6, "kelly": 0.25}]
    base, _ = sizing.size_position(0.1, 0.05, table, 0.222791, 0.222791, 100.0, market=markets.RH)
    up, why_up = sizing.size_position(0.1, 0.05, table, 0.222791, 0.222791, 100.0, market=markets.RH, rotator_mult=1.5)
    dn, why_dn = sizing.size_position(0.1, 0.05, table, 0.222791, 0.222791, 100.0, market=markets.RH, rotator_mult=0.5)
    zero, why_zero = sizing.size_position(0.1, 0.05, table, 0.222791, 0.222791, 100.0, market=markets.RH, rotator_mult=0.0)
    nan_s, _ = sizing.size_position(0.1, 0.05, table, 0.222791, 0.222791, 100.0, market=markets.RH, rotator_mult=float("nan"))
    inf_s, _ = sizing.size_position(0.1, 0.05, table, 0.222791, 0.222791, 100.0, market=markets.RH, rotator_mult=float("inf"))
    assert math.isclose(up, base * 1.5, rel_tol=1e-9) and "rotator 1.50" in why_up
    assert math.isclose(dn, base * 0.5, rel_tol=1e-9) and "rotator 0.50" in why_dn
    assert zero == 0.0 and "paused" in why_zero
    assert math.isclose(nan_s, base, rel_tol=1e-9) and math.isclose(inf_s, base, rel_tol=1e-9)

    # Hard bankroll cap still clamps a 1.5x scaled high-Kelly pick
    big_table = [{"lo": 0.0, "n": 100, "mean": 0.1, "win": 0.7, "kelly": 0.35}]
    capped, why_cap = sizing.size_position(0.1, 0.05, big_table, 0.222791, 0.222791, 100.0, market=markets.RH, rotator_mult=1.5)
    deployable = 0.222791 - config.RH_GAS_RESERVE_ETH
    assert math.isclose(capped, config.MAX_POSITION_FRACTION * deployable, rel_tol=1e-9) and "bankroll cap" in why_cap


def test_rh_only_and_live_rh_flag_gating(monkeypatch):
    assert markets.RH.has("strategy_rotator") is True
    assert markets.SOL.has("strategy_rotator") is False
    assert markets.ELY.has("strategy_rotator") is False

    sol_eng = me.MinuteEngine(market=markets.SOL)
    ely_eng = me.MinuteEngine(market=markets.ELY)
    rh_eng = me.MinuteEngine(market=markets.RH)
    assert sol_eng.rotators == {} and sol_eng.rotator("paper_selector") is None
    assert ely_eng.rotators == {}
    assert set(rh_eng.rotators) == {"paper_rh_selector", "paper_rh_fly", "live_rh"}

    # live_rh disabled by default
    monkeypatch.setattr(config, "RH_ROTATOR_LIVE", False)
    assert rh_eng.rotators["paper_rh_selector"].enabled() is True
    assert rh_eng.rotators["paper_rh_fly"].enabled() is True
    assert rh_eng.rotators["live_rh"].enabled() is False
    rh_eng.rotators["live_rh"].stats = {"capitulation": {"n": 12, "n_eff": 12.0, "mu": -0.2, "t": -5.0, "mult": 0.0, "paused": True}}
    assert rh_eng.rotators["live_rh"].multiplier("capitulation") == 1.0
    assert regime.rotator_for(SimpleNamespace(engine=rh_eng), "live_rh") is None

    # live_rh activates only when RH_ROTATOR_LIVE is True
    monkeypatch.setattr(config, "RH_ROTATOR_LIVE", True)
    assert rh_eng.rotators["live_rh"].enabled() is True
    assert rh_eng.rotators["live_rh"].multiplier("capitulation") == 0.0
    assert regime.rotator_for(SimpleNamespace(engine=rh_eng), "live_rh") is rh_eng.rotators["live_rh"]


def test_db_causality_book_isolation_nan_filter_events_and_refresh_interval(db_conn, monkeypatch):
    _clear(db_conn)
    monkeypatch.setattr(config, "RH_ROTATOR_LIVE", False)
    events: list[tuple] = []
    monkeypatch.setattr(regime, "record_event", lambda level, src, msg, detail=None: events.append((level, src, msg, detail)))
    try:
        # 12 losing trades in paper_rh_selector (causally before NOW)
        for k in range(12):
            _insert_closed(db_conn, "paper_rh_selector", f"{PREFIX}SL{k}", "capitulation", NOW - (k + 1) * 3600.0, 0.01, -0.004)
        # Future closes (NOW+3600+: excluded at NOW and NOW+600), open position, zero-cost, NULL strategy, Postgres NaN (ignored)
        for k in range(12):
            _insert_closed(db_conn, "paper_rh_selector", f"{PREFIX}SF{k}", "breakout", NOW + 3600.0 + k * 60.0, 0.01, -0.009)
        _insert_closed(db_conn, "paper_rh_selector", f"{PREFIX}SO", "breakout", NOW - 3600.0, 0.01, -0.009, status="open")
        _insert_closed(db_conn, "paper_rh_selector", f"{PREFIX}SZ", "breakout", NOW - 3600.0, 0.0, -0.009)
        _insert_closed(db_conn, "paper_rh_selector", f"{PREFIX}SN", None, NOW - 3600.0, 0.01, -0.009)
        # Postgres positions_finite_vals_check rejects NaN in realized_sol or cost_sol ([STRUCT-09])
        nan_open = datetime.fromtimestamp(NOW - 7200.0, timezone.utc)
        nan_close = datetime.fromtimestamp(NOW - 3600.0, timezone.utc)
        for bad_mint, bad_cost, bad_real in (
            (f"{PREFIX}SNAN", 0.01, float("nan")),
            (f"{PREFIX}SCNAN", float("nan"), 0.01),
        ):
            with pytest.raises(psycopg.errors.CheckViolation):
                with db_conn.transaction():
                    db_conn.execute(
                        """INSERT INTO positions (book, mint, opened_at, closed_at, qty, cost_sol, entry_price, realized_sol, status, chain, strategy)
                           VALUES ('paper_rh_selector', %s, %s, %s, 1, %s, 1.0, %s, 'closed', 'rh', 'breakout')""",
                        (bad_mint, nan_open, nan_close, bad_cost, bad_real),
                    )
        # Rotator's in-memory NaN filtering also drops non-finite rows cleanly
        assert regime.rotator_stats(
            [("breakout", NOW - 3600.0, 0.01, float("nan")), ("breakout", NOW - 3600.0, float("nan"), 0.01)],
            NOW,
        ) == {}

        # 12 winning trades in paper_rh_fly (must NOT leak into paper_rh_selector or live_rh)
        for k in range(12):
            _insert_closed(db_conn, "paper_rh_fly", f"{PREFIX}FW{k}", "capitulation", NOW - (k + 1) * 3600.0, 0.01, 0.005)
        # 12 losing trades in live_rh (must stay neutral & emit NO event while RH_ROTATOR_LIVE=False)
        for k in range(12):
            _insert_closed(db_conn, "live_rh", f"{PREFIX}LL{k}", "capitulation", NOW - (k + 1) * 3600.0, 0.01, -0.004)

        sel = regime.StrategyRotator(markets.RH, "paper_rh_selector")
        fly = regime.StrategyRotator(markets.RH, "paper_rh_fly")
        liv = regime.StrategyRotator(markets.RH, "live_rh")
        sel.refresh(db_conn, NOW)
        fly.refresh(db_conn, NOW)
        liv.refresh(db_conn, NOW)

        assert sel.multiplier("capitulation") == 0.0 and sel.is_paused("capitulation") is True
        assert sel.multiplier("breakout") == 1.0  # future/open/zero-cost/NaN rows ignored
        assert fly.multiplier("capitulation") == 1.5 and fly.is_paused("capitulation") is False
        assert liv.multiplier("capitulation") == 1.0 and liv.enabled() is False

        st = sel.status()
        assert st["book"] == "paper_rh_selector" and st["chain"] == "rh" and st["enabled"] is True
        assert set(st["strategies"]["capitulation"]) >= {"n", "mu", "t", "mult", "paused"}
        assert st["strategies"]["capitulation"]["paused"] is True and st["strategies"]["capitulation"]["n"] == 12

        # Exactly one pause event emitted (paper_rh_selector only, NOT live_rh)
        assert len(events) == 1 and events[0][3]["book"] == "paper_rh_selector" and events[0][3]["paused"] is True

        # maybe_refresh respects REFRESH_S = 600
        sel.maybe_refresh(db_conn, NOW + regime.REFRESH_S - 1)
        assert sel.at == NOW
        # Steady state refresh emits no duplicate event
        sel.maybe_refresh(db_conn, NOW + regime.REFRESH_S)
        assert sel.at == NOW + regime.REFRESH_S and len(events) == 1

        # DB failure fails neutral (1.0) inside a savepoint without aborting the outer transaction
        monkeypatch.setattr(regime, "rotator_stats", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        sel.refresh(db_conn, NOW + 2 * regime.REFRESH_S)
        assert sel.multiplier("capitulation") == 1.0 and sel.status()["strategies"] == {}
        assert db_conn.execute("SELECT 1 AS ok").fetchone()["ok"] == 1
        assert len(events) == 2 and events[1][3]["paused"] is False

        # Restore rotator_stats and advance past NOW+3600+10m: future breakout rows are now causally closed!
        monkeypatch.undo()
        monkeypatch.setattr(config, "RH_ROTATOR_LIVE", False)
        monkeypatch.setattr(regime, "record_event", lambda level, src, msg, detail=None: events.append((level, src, msg, detail)))
        sel.refresh(db_conn, NOW + 3600.0 + 10 * 60.0)
        assert sel.is_paused("breakout") is True and sel.status()["strategies"]["breakout"]["n"] == 10
    finally:
        db_conn.rollback()
        _clear(db_conn)


def _ctx(conn, eng, m1: datetime, price: float = 1.0):
    return SimpleNamespace(
        conn=conn, m1=m1, m1_epoch=m1.timestamp(), agg={}, lag_s=0.0, engine=eng,
        prices={}, resqs={}, fees={}, high=lambda m: None,
        last_resq=lambda m: 100.0, mcap=lambda m, p: 1e6, fee=lambda m: 0.01,
        quote_class=lambda m: "eth", cost_label=lambda m, l: l,
    )


def _info(mint: str, pool: str = "0xpool", price: float = 1.0):
    return {"price": price, "open": price, "resq": 100.0, "logvol_15m": 5.0, "ec": 0.01, "age_h": 2.0,
            "mcap": 1e6, "fee_rate": 0.01, "eff_fee": 0.01, "decimals": 18, "pool": pool,
            "program_label": "Pons v4", "creator_heavy": False, "quote_class": "eth"}


def test_plan_minute_pauses_paper_and_bypasses_for_live_when_flag_off(db_conn, monkeypatch):
    _clear(db_conn)
    monkeypatch.setattr(config, "RH_ROTATOR_LIVE", False)
    m1 = datetime.fromtimestamp(NOW, timezone.utc)
    eng = me.MinuteEngine(market=markets.RH)
    sel_rot = eng.rotators["paper_rh_selector"]
    sel_rot.stats = {
        "loser": {"n": 12, "n_eff": 12.0, "mu": -0.15, "var": 0.01, "se": 0.029, "t": -5.1, "mult": 0.0, "paused": True},
        "tiny": {"n": 12, "n_eff": 12.0, "mu": -0.02, "var": 0.001, "se": 0.009, "t": -0.95, "mult": 0.05, "paused": False},
        "winner": {"n": 12, "n_eff": 12.0, "mu": 0.10, "var": 0.01, "se": 0.029, "t": 3.4, "mult": 1.5, "paused": False},
    }
    try:
        # paper_cash is derived from RH_CAPITAL_ETH + realized - open_cost; start clean (no rows in paper_rh_selector)
        table = [{"lo": 0.0, "n": 100, "mean": 0.05, "win": 0.6, "kelly": 0.20}]
        rows = pt.Rows(
            holds=np.array([3600.0, 3600.0, 3600.0]),
            strategies=np.array(["loser", "tiny", "winner"], dtype=object),
            tables=[table, table, table],
        )
        mints = [f"{PREFIX}ML", f"{PREFIX}MT", f"{PREFIX}MW"]
        infos = [_info(m) for m in mints]
        run_id = str(uuid.uuid4())
        plan = pt.plan_minute(
            _ctx(db_conn, eng, m1),
            book="paper_rh_selector", run_id=run_id, beat_no=1,
            broker=PaperBroker("paper_rh_selector"), kind="selector",
            mints=mints, infos=infos, scores=np.array([0.1, 0.1, 0.1]), threshold=0.05,
            table=table, horizon_s=3600.0, rows=rows, live_bypass_rotator=True,
        )
        # Paper only buys "winner" (1.5x, capped at bankroll cap if hit)
        assert [b[1] for b in plan["buys"]] == [f"{PREFIX}MW"]
        # Blocked rows record rotator_paused for "loser" and sizing for "tiny"
        blk = {r["mint"]: r["rail"] for r in db_conn.execute(
            "SELECT mint, rail FROM decisions WHERE kind = 'blocked' AND mint = ANY(%s)", (mints,)).fetchall()}
        assert blk == {f"{PREFIX}ML": "rotator_paused", f"{PREFIX}MT": "sizing"}
        # Because live_bypass_rotator=True, BOTH "loser" and "tiny" emit live_only entries at rotator_mult=1.0
        by_mint = {e["mint"]: e for e in plan["entries"]}
        assert set(by_mint) == set(mints)
        assert by_mint[f"{PREFIX}ML"].get("live_only") is True and by_mint[f"{PREFIX}ML"]["rotator_mult"] == 1.0
        assert by_mint[f"{PREFIX}MT"].get("live_only") is True and by_mint[f"{PREFIX}MT"]["rotator_mult"] == 1.0
        assert by_mint[f"{PREFIX}MW"].get("live_only") is None and by_mint[f"{PREFIX}MW"]["rotator_mult"] == 1.5
    finally:
        db_conn.rollback()
        _clear(db_conn)


def test_live_mirror_applies_live_rh_rotator_only_when_flag_on(db_conn, monkeypatch):
    from fly_trader.agent.live_mirror import LiveMirrorBase

    class DummyOrders:
        def __init__(self): self.submitted = []
        def drain(self): return []
        def pending(self): return set()
        def selling(self): return set()
        def submit(self, req): self.submitted.append(req); return True

    class DummyMirror(LiveMirrorBase):
        book, mirror_book, market = "live_rh", "paper_rh_selector", markets.RH
        SOURCE, WALLET, LOG_NAME, ORDER, WHAT = "rh_live", "wallet_eth", "live rh", "intent", "live RH"
        def __init__(self):
            self._orders = DummyOrders(); super().__init__(3600.0)
        @property
        def orders(self): return self._orders
        @staticmethod
        def _key(mint): return mint.lower()
        @staticmethod
        def _side(req): return req["kind"]
        @staticmethod
        def _token(req): return req["token"]
        @staticmethod
        def _spent(req): return req["size"]
        def _funds(self, conn, ctx, opens, m1): return 0.222791, 0.222791
        def _liquidate(self, conn): return False
        def _route(self, conn, e): return (None, "0x0")
        def _base_stale(self, conn, route): return False
        def _stale_why(self, route): return ""
        def _buy(self, e, size, route, retry=0):
            return self.orders.submit({"kind": "buy", "token": e["mint"].lower(), "size": size, "strategy": e.get("strategy")})
        def _sell(self, conn, p, did, slip, forced_kind=None): return True
        def _targeted(self, conn, e): pass

    _clear(db_conn)
    try:
        m1 = datetime.fromtimestamp(NOW, timezone.utc)
        eng = me.MinuteEngine(market=markets.RH)
        # paper_rh_selector paused "live_half", live_rh paused "live_loser" and scaled "live_half" to 0.5
        eng.rotators["paper_rh_selector"].stats = {
            "live_half": {"n": 12, "n_eff": 12.0, "mu": -0.1, "var": 0.01, "se": 0.02, "t": -5.0, "mult": 0.0, "paused": True},
        }
        eng.rotators["live_rh"].stats = {
            "live_loser": {"n": 12, "n_eff": 12.0, "mu": -0.1, "var": 0.01, "se": 0.02, "t": -5.0, "mult": 0.0, "paused": True},
            "live_half": {"n": 12, "n_eff": 12.0, "mu": -0.01, "var": 0.001, "se": 0.009, "t": -0.5, "mult": 0.5, "paused": False},
        }
        table = [{"lo": 0.0, "n": 100, "mean": 0.05, "win": 0.6, "kelly": 0.20}]
        base_sz, _ = sizing.size_position(0.1, 0.05, table, 0.222791, 0.222791, 100.0, market=markets.RH)
        run_id = str(uuid.uuid4())
        beat = db_conn.execute("INSERT INTO beats (run_id, ts, beat_no, n_slots_active, notes) VALUES (%s,%s,1,2,%s) RETURNING id",
                               (run_id, m1, json.dumps({"tag": PREFIX}))).fetchone()["id"]
        entries = [
            {"mint": f"{PREFIX}E1", "decision_id": 900001, "score": 0.1, "threshold": 0.05, "table": table, "info": _info(f"{PREFIX}E1"), "strategy": "live_loser"},
            {"mint": f"{PREFIX}E2", "decision_id": 900002, "score": 0.1, "threshold": 0.05, "table": table, "info": _info(f"{PREFIX}E2"), "strategy": "live_half"},
        ]
        # Flag OFF: live_rh buys BOTH at full base_sz (paper_rh_selector's 0.0 does NOT leak)
        monkeypatch.setattr(config, "RH_ROTATOR_LIVE", False)
        mir_off = DummyMirror()
        mir_off._minute(_ctx(db_conn, eng, m1), run_id=run_id, beat_id=beat, entries=entries, rebuy={}, line=0.05, table=table)
        assert len(mir_off.orders.submitted) == 2
        assert all(math.isclose(o["size"], base_sz, rel_tol=1e-9) for o in mir_off.orders.submitted)

        # Flag ON: live_rh pauses "live_loser" (rotator_paused) and scales "live_half" by 0.5x
        monkeypatch.setattr(config, "RH_ROTATOR_LIVE", True)
        mir_on = DummyMirror()
        mir_on._minute(_ctx(db_conn, eng, m1), run_id=run_id, beat_id=beat, entries=entries, rebuy={}, line=0.05, table=table)
        assert len(mir_on.orders.submitted) == 1
        assert mir_on.orders.submitted[0]["strategy"] == "live_half"
        assert math.isclose(mir_on.orders.submitted[0]["size"], base_sz * 0.5, rel_tol=1e-9)
        blk = db_conn.execute("SELECT rail, reason FROM decisions WHERE detail->>'book' = 'live_rh' ORDER BY id DESC LIMIT 1").fetchone()
        assert blk["rail"] == "rotator_paused" and "live_loser" in blk["reason"]

        # Flag ON: retries, re-pick adds, and catchups also obey live_rh's rotator
        paper_d = db_conn.execute(
            "INSERT INTO decisions (beat_id, run_id, ts, mint, kind, size_sol, reason) VALUES (%s,%s,%s,%s,'selector_enter',0.01,'t') RETURNING id",
            (beat, run_id, m1, f"{PREFIX}ER"),
        ).fetchone()["id"]
        _insert_closed(db_conn, "paper_rh_selector", f"{PREFIX}ER", "live_loser", None, 0.01, None, status="open")
        db_conn.execute("UPDATE positions SET entry_decision_id = %s WHERE book = 'paper_rh_selector' AND mint = %s", (paper_d, f"{PREFIX}ER"))
        _insert_closed(db_conn, "live_rh", f"{PREFIX}EA", "live_loser", None, 0.01, None, status="open")
        db_conn.execute("UPDATE positions SET entry_decision_id = %s, opened_at = %s, hold_s = 14400 WHERE book = 'live_rh' AND mint = %s",
                        (900010, m1 - timedelta(minutes=10), f"{PREFIX}EA"))
        mir_on2 = DummyMirror()
        mir_on2.failed[paper_d] = {
            "e": {"mint": f"{PREFIX}ER", "decision_id": paper_d, "score": 0.1, "threshold": 0.05, "table": table, "info": _info(f"{PREFIX}ER"), "strategy": "live_loser"},
            "ts": m1, "tries": 1, "error": "rpc timeout",
        }
        rebuy = {
            f"{PREFIX}ER": {"score": 0.1, "threshold": 0.05, "table": table, "ref_price": 1.0, "info": _info(f"{PREFIX}ER"), "strategy": "live_loser", "paper_entry_id": paper_d},
            f"{PREFIX}EC": {"score": 0.1, "threshold": 0.05, "table": table, "ref_price": 1.0, "info": _info(f"{PREFIX}EC"), "strategy": "live_loser", "paper_entry_id": paper_d},
        }
        add_entry = {"mint": f"{PREFIX}EA", "decision_id": 900011, "of_entry": 900010, "score": 0.1, "threshold": 0.05, "table": table, "info": _info(f"{PREFIX}EA"), "strategy": "live_loser"}
        mir_on2._minute(_ctx(db_conn, eng, m1), run_id=run_id, beat_id=beat, entries=[add_entry], rebuy=rebuy, line=0.05, table=table)
        assert mir_on2.orders.submitted == []
        rails_got = [r["rail"] for r in db_conn.execute(
            "SELECT rail FROM decisions WHERE kind = 'blocked' AND detail->>'book' = 'live_rh' AND mint = ANY(%s) ORDER BY id",
            ([f"{PREFIX}ER", f"{PREFIX}EA", f"{PREFIX}EC"],)).fetchall()]
        assert rails_got == ["rotator_paused", "rotator_paused"]
    finally:
        db_conn.rollback()
        _clear(db_conn)
