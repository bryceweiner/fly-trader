"""Wave 3 Track P3-A (Public UI Backend) audit remediation regression suite.

Covers 100% of Track P3-A findings:
- HIGH-30: hl_v2.act_flatten honors explicit SHADOW_BOOK (no paper->live escalation), passes allow_live_exit_only=True
           for stranded live exits-only flatten, accurate 503 messages, and _active_book prefers LIVE_BOOK when live_open > 0.
- HIGH-31: Shared live-sell guard (runs_elsewhere + _SELL_LOCK/_SELL_INFLIGHT dedup) across overview.sell_now and
           safety.network_trading(..., liquidate=True), plus server.stop_workers() draining live_first.stop_mirrors().
- HIGH-32: overview.hours excludes Spot extra_books / extra_live_books and enforces CLOSED_FILTER (status == 'closed').
- HIGH-33: trades.decisions dynamically matches RH/Elysium kinds and all *_add re-picks.
- MED-32: processes.stop_external & restart_console pass grace_s=120.0, allow_sigkill=False for trading workers and refuse
          misleading success/restart when a trading worker stays alive past grace.
- MED-37a: safety.live_books shows live_hl_v2 when live_open > 0, applies Circuit 5 rebase & full-history peak, and uses
           authoritative n_open from position tables across all circuits.
- MED-37c: spot._hl_paper_book_summary uses authoritative hl_spot_positions n_open instead of lagging hl_spot_equity.
- MED-37d: Shared ticker.evm_live_fills wired into notifications.recent, trades.fills, and inspector.token (RH/ELY/RH Spot).
- MED-37e: brain.memecoin and HTTP /api/brain/{activity,neuron}/memecoin isolate non-Solana chains cleanly.
- LOW-12: model.history marks active fly_status* bootstraps in_use; server CSP includes style-src 'self' 'unsafe-inline'.
- CLEAN-06 & MED-38: Retired Kalshi UI topics/actions/helpers pruned completely while kalshi_enabled() stays False.
"""
from __future__ import annotations

import asyncio
import contextlib
import csv
import json
import logging
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from psycopg.types.json import Jsonb

from fly_trader import config, markets
from fly_trader.agent import live_first, rails
from fly_trader.brain import activity
from fly_trader.db.connection import transaction
from fly_trader.hl import FLY_SHADOW_BOOK, INTRADAY_SHADOW_BOOK, LIVE_BOOK, SHADOW_BOOK
from fly_trader.ops import procs, supervisor
from fly_trader.ui import hub, server, state as ui_state
from fly_trader.ui.api import brain, hl_v2, inspector, model, notifications, overview, processes, safety, search, spot, ticker, trades

ROOT = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def _ui_setting(key: str, value):
    with transaction() as conn:
        old = conn.execute("SELECT value, updated_at FROM ui_settings WHERE key = %s", (key,)).fetchone()
        conn.execute("DELETE FROM ui_settings WHERE key = %s", (key,))
        if value is not None:
            conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s)", (key, Jsonb(value)))
    try:
        yield
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM ui_settings WHERE key = %s", (key,))
            if old:
                conn.execute(
                    "INSERT INTO ui_settings (key, value, updated_at) VALUES (%s, %s, %s)",
                    (key, Jsonb(old["value"]), old["updated_at"]),
                )


# ---------------------------------------------------------------- HIGH-30
def test_high30_act_flatten_honors_explicit_shadow_books_even_when_hl_live_enabled(console, monkeypatch):
    from fly_trader.hl import engine as hl_eng_mod, venue as hl_venue

    monkeypatch.setattr(config, "HL_ENABLED", True)
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "0x" + "11" * 20)
    monkeypatch.setattr(config, "HL_PRIVATE_KEY", "0x" + "22" * 32)
    monkeypatch.setattr(hl_v2, "runs_elsewhere", lambda name: None)

    created: list[dict] = []

    class _FakeEng:
        def __init__(self, *, book=None, track="swing", allow_live_exit_only=False):
            self.book = book
            self.track = track
            self.allow_live_exit_only = allow_live_exit_only
            self.live_mode = False
            self.state = None
            self.router = SimpleNamespace(vault_address=None)
            created.append({"book": book, "track": track, "allow_live_exit_only": allow_live_exit_only})

        def restore(self, conn):
            pass

        def flatten_all(self, mids, reason="operator_flatten"):
            return 2

        def close_all_exchange_positions(self, mids, reason="operator_flatten"):
            raise AssertionError("paper flatten must NEVER call close_all_exchange_positions")

    monkeypatch.setattr(hl_eng_mod, "HyperliquidV2Engine", _FakeEng)
    monkeypatch.setattr(hl_venue, "sync_venue_state", lambda fetch_l2=False, vault_address=None: SimpleNamespace(assets={}))

    for bk, expected_track in (
        (SHADOW_BOOK, "swing"),
        (INTRADAY_SHADOW_BOOK, "intraday"),
        (FLY_SHADOW_BOOK, "fly"),
    ):
        r = console.act("hl.flatten", {"book": bk})
        assert r.status_code == 200, (bk, r.text)
        assert bk in r.json()["message"]

    assert created == [
        {"book": SHADOW_BOOK, "track": "swing", "allow_live_exit_only": False},
        {"book": INTRADAY_SHADOW_BOOK, "track": "intraday", "allow_live_exit_only": False},
        {"book": FLY_SHADOW_BOOK, "track": "fly", "allow_live_exit_only": False},
    ]

    # Invalid book rejected with 400 (never silently defaults to LIVE_BOOK)
    r_bad = console.act("hl.flatten", {"book": "not_a_real_book"})
    assert r_bad.status_code == 400

    # When hl_engine is alive, explicit shadow_hl_v2 queues exchange_flatten=False even with HL_LIVE_ENABLED=True
    console.sup.alive_set.add("hl_engine")
    with _ui_setting("hl_flatten_request", None):
        r_q = console.act("hl.flatten", {"book": SHADOW_BOOK})
        assert r_q.status_code == 409
        body = r_q.json()
        assert body["queued"] is True and body["book"] == SHADOW_BOOK and body["exchange_flatten"] is False


def test_high30_act_flatten_stranded_live_exits_only_and_active_book_default(console, monkeypatch):
    from fly_trader.hl import engine as hl_eng_mod, venue as hl_venue

    monkeypatch.setattr(config, "HL_ENABLED", True)
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", False)
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "0x" + "33" * 20)
    monkeypatch.setattr(config, "HL_PRIVATE_KEY", "0x" + "44" * 32)
    monkeypatch.setattr(hl_v2, "runs_elsewhere", lambda name: None)

    with transaction() as conn:
        pid = conn.execute(
            "INSERT INTO hl_positions (book, asset, side, qty, notional_usd, entry_px, status) "
            "VALUES (%s, 'BTC', 1, 0.01, 500.0, 50000.0, 'open') RETURNING id",
            (LIVE_BOOK,),
        ).fetchone()["id"]
    try:
        # _active_book / hl.overview / hl.trades prefer LIVE_BOOK when live_open > 0 even with HL_LIVE_ENABLED=False
        assert hl_v2._active_book({}) == LIVE_BOOK
        ov = console.topic("hl.overview").json()
        assert ov["book"] == LIVE_BOOK and ov["live_open"] >= 1 and ov["live_enabled"] is False
        tr = console.topic("hl.trades").json()
        assert tr["book"] == LIVE_BOOK and tr["live_open"] >= 1

        # Verify real HyperliquidV2Engine(book=LIVE_BOOK, allow_live_exit_only=True) sets live_mode=True even when HL_LIVE_ENABLED=False
        real_eng = hl_eng_mod.HyperliquidV2Engine(book=LIVE_BOOK, track="swing", allow_live_exit_only=True)
        assert real_eng.live_mode is True and real_eng.book == LIVE_BOOK

        seen: list[dict] = []

        class _FakeLiveEng:
            def __init__(self, *, book=None, track="swing", allow_live_exit_only=False):
                self.book = book
                self.track = track
                self.live_mode = bool(allow_live_exit_only)
                self.state = None
                self.router = SimpleNamespace(vault_address=None)
                seen.append({"book": book, "track": track, "allow_live_exit_only": allow_live_exit_only})

            def restore(self, conn):
                pass

            def close_all_exchange_positions(self, mids, reason="operator_flatten"):
                return {"ok": True, "cancelled": 1, "closed": 1, "remaining_positions": [], "errors": []}

        monkeypatch.setattr(hl_eng_mod, "HyperliquidV2Engine", _FakeLiveEng)
        monkeypatch.setattr(hl_venue, "sync_venue_state", lambda fetch_l2=False, vault_address=None: SimpleNamespace(assets={}))

        # Omitted book defaults to LIVE_BOOK because live_open > 0, and passes allow_live_exit_only=True
        r = console.act("hl.flatten", {})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["live"] is True and d["book"] == LIVE_BOOK and d["closed"] == 1
        assert seen == [{"book": LIVE_BOOK, "track": "swing", "allow_live_exit_only": True}]

        # Missing credentials returns accurate 503 message (NOT hardcoded "while HL_LIVE_ENABLED=1")
        monkeypatch.setattr(config, "HL_PRIVATE_KEY", "")
        r_nocred = console.act("hl.flatten", {"book": LIVE_BOOK})
        assert r_nocred.status_code == 503
        err = r_nocred.json()["error"]
        assert "HL_LIVE_ENABLED=1" not in err and "credentials" in err.lower()
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_positions WHERE id = %s", (pid,))


# ---------------------------------------------------------------- HIGH-31
def test_high31_shared_sell_guard_blocks_external_runner_and_dedups_concurrent_calls(console, monkeypatch):
    with transaction() as conn:
        old_c1 = dict(conn.execute("SELECT * FROM circuit_state WHERE id = 1").fetchone())
        conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = 1")
        pid = conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, status, opened_at) "
            "VALUES ('live', 'MintHigh31Dedup111111111111111111', 1.0, 0.2, 'open', now()) RETURNING id"
        ).fetchone()["id"]
    try:
        # 1. External runner blocks BOTH overview.sell_now AND safety.network_trading(..., liquidate=True) with 409,
        #    while network_trading still pauses entries_paused=True first for capital protection.
        called = []
        monkeypatch.setattr(live_first, "sell_now", lambda chain, p: called.append((chain, p)) or {"booked": True, "realized": 0.01, "cost": 0.2, "error": None})
        monkeypatch.setattr(ui_state, "runs_elsewhere", lambda name: "cli pid 4242" if name == "runner" else None)

        r_sn = console.act("overview.sell_now", {"chain": "sol", "position_id": pid})
        assert r_sn.status_code == 409 and "outside this console" in r_sn.json()["error"] and called == []

        r_nt = console.act("safety.network_trading", {"circuit": 1, "active": False, "liquidate": True})
        assert r_nt.status_code == 409 and "outside this console" in r_nt.json()["error"] and called == []
        with transaction() as conn:
            assert conn.execute("SELECT entries_paused FROM circuit_state WHERE id = 1").fetchone()["entries_paused"] is True

        # 2. Concurrent overview.sell_now + safety.network_trading(..., liquidate=True) share _SELL_LOCK / _SELL_INFLIGHT:
        #    never double-broadcast the same sell!
        monkeypatch.setattr(ui_state, "runs_elsewhere", lambda name: None)
        with transaction() as conn:
            conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = 1")
        entered = threading.Event()
        release = threading.Event()
        broadcasts: list[tuple[str, int]] = []

        def _slow_sell(chain, p):
            broadcasts.append((chain, p))
            entered.set()
            release.wait(5)
            return {"booked": True, "realized": 0.02, "cost": 0.2, "error": None}

        monkeypatch.setattr(live_first, "sell_now", _slow_sell)
        t1_out: dict = {}
        t1 = threading.Thread(target=lambda: t1_out.update(resp=console.act("overview.sell_now", {"chain": "sol", "position_id": pid})))
        t1.start()
        assert entered.wait(5)

        r_liq = console.act("safety.network_trading", {"circuit": 1, "active": False, "liquidate": True})
        assert r_liq.status_code == 200, r_liq.text
        body = r_liq.json()
        assert body["liquidated"] == 0 and body["in_flight"] >= 1 and body["errors"] == []
        assert broadcasts == [("sol", pid)]  # never double-broadcast!

        release.set()
        t1.join(5)
        assert t1_out["resp"].status_code == 200 and t1_out["resp"].json()["booked"] is True
        assert ("sol", pid) not in overview._SELL_INFLIGHT
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE id = %s", (pid,))
            conn.execute("UPDATE circuit_state SET entries_paused = %s WHERE id = 1", (old_c1["entries_paused"],))


def test_high31_stop_workers_drains_live_mirrors_and_logs_failures(monkeypatch, caplog):
    events: list[str] = []
    monkeypatch.setattr(supervisor, "_SUP", SimpleNamespace(stop_all=lambda: events.append("stop_all")))
    monkeypatch.setattr(live_first, "stop_mirrors", lambda: events.append("stop_mirrors"))
    asyncio.run(server.stop_workers())
    assert events == ["stop_all", "stop_mirrors"]

    # Also drains lazily spawned mirrors even when _SUP is None
    events.clear()
    monkeypatch.setattr(supervisor, "_SUP", None)
    asyncio.run(server.stop_workers())
    assert events == ["stop_mirrors"]

    # Exceptions in stop_mirrors are logged and never crash shutdown
    def _boom():
        raise RuntimeError("mirror stop failed")

    monkeypatch.setattr(live_first, "stop_mirrors", _boom)
    with caplog.at_level(logging.ERROR, logger=server.log.name):
        asyncio.run(server.stop_workers())
    assert any("failed to stop live mirrors" in r.message for r in caplog.records)


# ---------------------------------------------------------------- HIGH-32
def test_high32_overview_hours_excludes_spot_and_enforces_closed_filter(console, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "PG_ARCHIVE_DIR", tmp_path)
    overview._archived.cache_clear()

    # Archive 1: modern CSV WITH status column (includes Spot rows + open partial-sell + closed memecoin + aborted)
    arch1 = tmp_path / "reset_1"
    arch1.mkdir()
    with open(arch1 / "positions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "book", "opened_at", "realized_sol", "status", "forced_exit_kind"])
        w.writeheader()
        w.writerow({"id": 990001, "book": "paper_rh_mr", "opened_at": "2026-10-01 05:10:00+00", "realized_sol": "1.0", "status": "closed", "forced_exit_kind": ""})
        w.writerow({"id": 990002, "book": "live_rh_spot", "opened_at": "2026-10-01 05:15:00+00", "realized_sol": "2.0", "status": "closed", "forced_exit_kind": ""})
        w.writerow({"id": 990003, "book": "live_rh", "opened_at": "2026-10-01 05:20:00+00", "realized_sol": "0.5", "status": "open", "forced_exit_kind": ""})
        w.writerow({"id": 990004, "book": "live_rh", "opened_at": "2026-10-01 05:25:00+00", "realized_sol": "0.3", "status": "closed", "forced_exit_kind": ""})
        w.writerow({"id": 990005, "book": "live_rh", "opened_at": "2026-10-01 05:30:00+00", "realized_sol": "-0.1", "status": "closed", "forced_exit_kind": "aborted"})

    # Archive 2: legacy CSV WITHOUT status column -> falls back to realized_sol is not None
    arch2 = tmp_path / "reset_2"
    arch2.mkdir()
    with open(arch2 / "positions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "book", "opened_at", "realized_sol", "forced_exit_kind"])
        w.writeheader()
        w.writerow({"id": 990006, "book": "paper_rh_fly", "opened_at": "2026-10-01 06:10:00+00", "realized_sol": "0.25", "forced_exit_kind": ""})

    # Seed DB rows at hour 05 UTC: Spot live, Spot paper, open partial-sell memecoin, closed memecoin
    t_hr5 = datetime(2099, 7, 1, 5, 0, tzinfo=timezone.utc)
    pids: list[int] = []
    with transaction() as conn:
        for bk, status, real in (
            ("paper_rh_mr", "closed", 5.0),
            ("live_rh_spot", "closed", 7.0),
            ("live_rh", "open", 0.4),      # partial-sell open row: MUST NOT count in closed/wins/pnl!
            ("live_rh", "closed", 0.2),    # real closed live memecoin trade
        ):
            pids.append(conn.execute(
                "INSERT INTO positions (book, mint, qty, cost_sol, realized_sol, status, opened_at) "
                "VALUES (%s, '0xhigh32', 1, 1.0, %s, %s, %s) RETURNING id",
                (bk, real, status, t_hr5),
            ).fetchone()["id"])
    try:
        before_all = console.topic("overview.hours").json()
        rh = next(c for c in before_all["chains"] if c["chain"] == "rh")
        # Hour 5: 2 open partial-sell (1 DB + 1 arch) + 2 closed (1 DB + 1 arch) = 4 live trades; only 2 closed, 2 wins, pnl = 0.3 + 0.2 = 0.5
        # Spot rows (paper_rh_mr, live_rh_spot) with +1.0, +2.0, +5.0, +7.0 MUST be completely absent!
        h5_live = rh["live"][5]
        h5_all = rh["all"][5]
        assert h5_live["trades"] == 4
        assert h5_live["closed"] == 2
        assert h5_live["wins"] == 2
        assert h5_live["pnl"] == pytest.approx(0.5)
        assert h5_all["pnl"] == pytest.approx(0.5)
        # Hour 6: legacy CSV fallback counted paper_rh_fly closed trade in "all", NOT in "live"
        assert rh["all"][6]["closed"] == 1 and rh["all"][6]["wins"] == 1 and rh["all"][6]["pnl"] == pytest.approx(0.25)
        assert rh["live"][6]["trades"] == 0

        # Also verify direct hour_buckets rejects Spot books & open partial-sell 4-tuples
        hb = overview.hour_buckets([
            ("paper_rh_mr", 10, 1.0, "closed"),
            ("live_rh_spot", 10, 2.0, "closed"),
            ("live_rh", 10, 0.9, "open"),
            ("live_rh", 10, 0.1, "closed"),
        ], {"live_rh"})
        assert hb["rh"]["live"][10] == {"hour": 10, "trades": 2, "closed": 1, "wins": 1, "pnl": pytest.approx(0.1)}
        assert hb["rh"]["all"][10] == {"hour": 10, "trades": 2, "closed": 1, "wins": 1, "pnl": pytest.approx(0.1)}
    finally:
        overview._archived.cache_clear()
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE id = ANY(%s)", (pids,))


# ---------------------------------------------------------------- HIGH-33
def test_high33_trades_decisions_includes_rh_ely_and_add_kinds(console, monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "ELY_ENABLED", True)
    t0 = datetime(2099, 8, 1, 12, 0, tzinfo=timezone.utc)
    dids: list[int] = []
    rows_to_seed = [
        ("paper_fly", "fly_add", "MintSolAdd111111111111111111111111", 0.15, 0.2),
        ("paper_rh_fly", "selector_rh_enter", "0x" + "aa" * 20, 0.12, 0.05),
        ("paper_rh_fly", "fly_rh_add", "0x" + "aa" * 20, 0.18, 0.03),
        ("paper_rh_fly", "fly_rh_exit", "0x" + "aa" * 20, None, 0.08),
        ("paper_rh_fly", "beat", None, None, None),
        ("paper_ely_fly", "selector_ely_enter", "0x" + "bb" * 20, 0.14, 1.0),
        ("paper_ely_fly", "fly_ely_add", "0x" + "bb" * 20, 0.20, 0.5),
        ("paper_ely_fly", "selector_ely_exit", "0x" + "bb" * 20, None, 1.5),
    ]
    with transaction() as conn:
        for i, (bk, kind, mint, mhat, sz) in enumerate(rows_to_seed):
            dids.append(conn.execute(
                "INSERT INTO decisions (ts, kind, mint, m_hat, size_sol, reason, detail) "
                "VALUES (%s, %s, %s, %s, %s, 'audit3 test', %s) RETURNING id",
                (t0 + timedelta(seconds=i), kind, mint, mhat, sz, json.dumps({"book": bk})),
            ).fetchone()["id"])
    try:
        # Solana _add row appears under Bought pill with action == "Added"
        sol_d = console.topic("trades.decisions", chain="sol", book="paper_fly", show=["Bought"]).json()
        sol_match = [r for r in sol_d["rows"] if r["mint"] == "MintSolAdd111111111111111111111111"]
        assert len(sol_match) == 1 and sol_match[0]["action"] == "Added" and sol_match[0]["kind"] == "fly_add"

        # RH: enter, add, exit ALL returned (never dropped!), beat excluded
        rh_all = console.topic("trades.decisions", chain="rh", book="paper_rh_fly").json()
        rh_rows = [r for r in rh_all["rows"] if r["mint"] == "0x" + "aa" * 20]
        assert [(r["kind"], r["action"]) for r in rh_rows] == [
            ("fly_rh_exit", "Sold"),
            ("fly_rh_add", "Added"),
            ("selector_rh_enter", "Bought"),
        ]
        assert all(r["kind"] != "beat" for r in rh_all["rows"])

        rh_bought = console.topic("trades.decisions", chain="rh", book="paper_rh_fly", show=["Bought"]).json()
        assert {r["kind"] for r in rh_bought["rows"] if r["mint"] == "0x" + "aa" * 20} == {"selector_rh_enter", "fly_rh_add"}

        rh_sold = console.topic("trades.decisions", chain="rh", book="paper_rh_fly", show=["Sold"]).json()
        assert {r["kind"] for r in rh_sold["rows"] if r["mint"] == "0x" + "aa" * 20} == {"fly_rh_exit"}

        # Elysium: enter, add, exit ALL returned
        ely_all = console.topic("trades.decisions", chain="ely", book="paper_ely_fly").json()
        ely_rows = [r for r in ely_all["rows"] if r["mint"] == "0x" + "bb" * 20]
        assert [(r["kind"], r["action"]) for r in ely_rows] == [
            ("selector_ely_exit", "Sold"),
            ("fly_ely_add", "Added"),
            ("selector_ely_enter", "Bought"),
        ]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM decisions WHERE id = ANY(%s)", (dids,))


# ---------------------------------------------------------------- MED-32
def test_med32_processes_stop_external_and_restart_console_no_sigkill_on_trading_workers(console, monkeypatch):
    safe = {"safe": True, "all_safe": True, "unsafe_live": [], "paper_within_window": [], "in_flight": [], "unknown_state": False}
    monkeypatch.setattr(processes, "positions_near_exit", lambda workers=None: safe)

    calls: list[tuple] = []
    monkeypatch.setattr(console.sup, "external", lambda: {"runner": {"pid": 888}, "discover": {"pid": 889}})

    # 1. Trading worker passes grace_s=120.0, allow_sigkill=False; if still alive after grace -> HTTP 409!
    monkeypatch.setattr(procs, "stop", lambda name, grace_s=None, **kw: calls.append((name, grace_s, kw)) or False)
    monkeypatch.setattr(procs, "alive", lambda name: {"pid": 888} if name == "runner" else None)
    r_still = console.act("processes.stop_external", {"name": "runner"})
    assert r_still.status_code == 409 and "SIGKILL was refused" in r_still.json()["error"]
    assert calls == [("runner", 120.0, {"allow_sigkill": False})]

    # 2. Non-trading worker uses default procs.stop(name) and reports "already exited" if dead
    calls.clear()
    r_gone = console.act("processes.stop_external", {"name": "discover"})
    assert r_gone.status_code == 200 and "already exited" in r_gone.json()["message"]
    assert calls == [("discover", None, {})]

    # 3. restart_console aborts (409) without spawning restart when an external trading worker stays alive past grace
    calls.clear()
    spawned: list[int] = []
    monkeypatch.setattr(processes, "_spawn_restart", lambda port, **kw: spawned.append(port))
    monkeypatch.setattr(processes, "_RESTARTING_AT", 0.0)
    monkeypatch.setattr(console.sup, "external", lambda: {"hl_engine": {"pid": 901}})
    monkeypatch.setattr(procs, "alive", lambda name: {"pid": 901} if name == "hl_engine" else None)
    r_rc = console.act("processes.restart_console", {})
    assert r_rc.status_code == 409 and "hl_engine" in r_rc.json()["error"] and "SIGKILL was refused" in r_rc.json()["error"]
    assert calls == [("hl_engine", 120.0, {"allow_sigkill": False})]
    assert spawned == []
    assert processes._RESTARTING_AT == 0.0


# ---------------------------------------------------------------- MED-37a
def test_med37a_safety_live_books_hl_exits_only_rebase_full_peak_and_authoritative_n_open(console, monkeypatch):
    monkeypatch.setattr(config, "HL_ENABLED", True)
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", False)
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "")
    monkeypatch.setattr(config, "HL_PRIVATE_KEY", "")

    t0 = datetime(2099, 9, 1, 0, 0, tzinfo=timezone.utc)
    # Seed 190 hl_equity rows on live_hl_v2: mark #0 is peak $2000 (outside last 180 marks!), marks #1..#189 are $1500
    # with lagging n_open = 77 in hl_equity vs 1 actual open row in hl_positions!
    eq_ts = [t0 + timedelta(minutes=i) for i in range(190)]
    ce_ids: list[int] = []
    with transaction() as conn:
        for i, ts in enumerate(eq_ts):
            eq = 2000.0 if i == 0 else 1500.0
            conn.execute(
                "INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, n_open) VALUES ('live_hl_v2', %s, %s, %s, 77) "
                "ON CONFLICT (book, ts) DO UPDATE SET equity_usd = EXCLUDED.equity_usd, n_open = EXCLUDED.n_open",
                (ts, eq, eq),
            )
        hl_pid = conn.execute(
            "INSERT INTO hl_positions (book, asset, side, qty, notional_usd, entry_px, status) "
            "VALUES ('live_hl_v2', 'ETH', 1, 0.5, 1500.0, 3000.0, 'open') RETURNING id"
        ).fetchone()["id"]
    try:
        # 1. With HL_LIVE_ENABLED=False and 1 stranded open live position:
        #    Circuit 5 shows live_hl_v2 (NOT shadow_hl_v2!), authoritative n_open == 1 (NOT 77!),
        #    and full-history peak $2000 from >180 marks ago -> drawdown == 0.25!
        books = {b["id"]: b for b in console.topic("safety.live_books").json()["books"]}
        b5 = books[rails.HYPERLIQUID_CIRCUIT]
        assert b5["book"] == "live_hl_v2"
        assert b5["n_open"] == 1
        assert b5["wealth"] == pytest.approx(1500.0)
        assert b5["peak"] == pytest.approx(2000.0)
        assert b5["drawdown"] == pytest.approx(0.25)
        assert "exits-only" in (b5["note"] or "").lower()

        # 2. Insert a Circuit 5 kill-switch reset (rebase) AFTER mark #189 -> immediate re-base shows peak=1500, dd=0.0
        t_reb = eq_ts[-1] + timedelta(seconds=30)
        with transaction() as conn:
            ce_ids.append(conn.execute(
                "INSERT INTO circuit_events (ts, kind, detail) VALUES (%s, 'reset', %s) RETURNING id",
                (t_reb, json.dumps({"kill": True, "circuit": rails.HYPERLIQUID_CIRCUIT})),
            ).fetchone()["id"])
        b5_imm = {b["id"]: b for b in console.topic("safety.live_books").json()["books"]}[rails.HYPERLIQUID_CIRCUIT]
        assert b5_imm["peak"] == pytest.approx(1500.0) and b5_imm["drawdown"] == pytest.approx(0.0)

        # 3. Post-rebase marks: $1000 -> $1100 -> $990 => peak=$1100, dd=0.10 (ignores pre-rebase $2000!)
        t_p1, t_p2, t_p3 = t_reb + timedelta(minutes=1), t_reb + timedelta(minutes=2), t_reb + timedelta(minutes=3)
        eq_ts.extend([t_p1, t_p2, t_p3])
        with transaction() as conn:
            for ts, eq in ((t_p1, 1000.0), (t_p2, 1100.0), (t_p3, 990.0)):
                conn.execute(
                    "INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, n_open) VALUES ('live_hl_v2', %s, %s, %s, 77)",
                    (ts, eq, eq),
                )
        b5_post = {b["id"]: b for b in console.topic("safety.live_books").json()["books"]}[rails.HYPERLIQUID_CIRCUIT]
        assert b5_post["wealth"] == pytest.approx(990.0)
        assert b5_post["peak"] == pytest.approx(1100.0)
        assert b5_post["drawdown"] == pytest.approx(0.10)
        assert b5_post["n_open"] == 1
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_positions WHERE id = %s", (hl_pid,))
            conn.execute("DELETE FROM hl_equity WHERE book = 'live_hl_v2' AND ts = ANY(%s)", (eq_ts,))
            if ce_ids:
                conn.execute("DELETE FROM circuit_events WHERE id = ANY(%s)", (ce_ids,))


# ---------------------------------------------------------------- MED-37c
def test_med37c_spot_hl_paper_book_summary_uses_authoritative_n_open():
    t_future = datetime(2099, 10, 1, 0, 0, tzinfo=timezone.utc)
    with transaction() as conn:
        eq_id = conn.execute(
            "INSERT INTO hl_spot_equity (book, ts, equity_usd, cash_usd, positions_usd, peak_usd, drawdown, realized_usd, n_open) "
            "VALUES ('paper_hl_spot', %s, 1000.0, 800.0, 200.0, 1000.0, 0.0, 0.0, 42) RETURNING id",
            (t_future,),
        ).fetchone()["id"]
        pos_id = conn.execute(
            "INSERT INTO hl_spot_positions (book, pair, hl_coin, strategy, opened_at, entry_px, qty, notional_usd, status) "
            "VALUES ('paper_hl_spot', 'HYPE/USDC', '@107', 'zscore_1h', %s, 20.0, 10.0, 200.0, 'open') RETURNING id",
            (t_future,),
        ).fetchone()["id"]
    try:
        s = spot._hl_paper_book_summary("paper_hl_spot")
        assert s["n_open"] == 1  # authoritative from hl_spot_positions, NOT lagging 42 from hl_spot_equity!
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_spot_positions WHERE id = %s", (pos_id,))
            conn.execute("DELETE FROM hl_spot_equity WHERE id = %s", (eq_id,))


# ---------------------------------------------------------------- MED-37d
def test_med37d_evm_live_fills_in_notifications_trades_and_inspector(console, monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "ELY_ENABLED", True)
    now = datetime.now(timezone.utc) + timedelta(days=3650)
    rh_tok = "0x" + uuid.uuid4().hex + "11111111"
    ely_tok = "0x" + uuid.uuid4().hex + "22222222"
    rh_hash = "0x" + uuid.uuid4().hex + uuid.uuid4().hex
    rh_rev_hash = "0x" + uuid.uuid4().hex + uuid.uuid4().hex
    rh_spot_hash = "0x" + uuid.uuid4().hex + uuid.uuid4().hex
    ely_hash = "0x" + uuid.uuid4().hex + uuid.uuid4().hex

    cleanup: list[tuple[str, int]] = []
    with transaction() as conn:
        # RH memecoin live swap (mined_ok + reverted)
        i_rh = conn.execute(
            "INSERT INTO rh_intents (book, kind, token, route, state) VALUES ('live_rh', 'buy', %s, 'atomic_kyber', 'done') RETURNING id",
            (rh_tok,),
        ).fetchone()["id"]
        cleanup.append(("rh_intents", i_rh))
        t_rh = conn.execute(
            "INSERT INTO rh_txs (intent_id, kind, from_addr, nonce, hash, raw, status, fee_wei, applied_at) "
            "VALUES (%s, 'swap', '0xme', 101, %s, 'raw', 'mined_ok', 200000000000000, %s) RETURNING id",
            (i_rh, rh_hash, now),
        ).fetchone()["id"]
        cleanup.append(("rh_txs", t_rh))
        l_rh = conn.execute(
            "INSERT INTO rh_legs (intent_id, tx_id, leg_no, asset_in, asset_out, amount_in_raw, amount_out_raw, eth_in, verified_by) "
            "VALUES (%s, %s, 1, '0x00', %s, 100, 200, 0.05, 'receipt_logs') RETURNING id",
            (i_rh, t_rh, rh_tok),
        ).fetchone()["id"]
        cleanup.append(("rh_legs", l_rh))
        t_rh_rev = conn.execute(
            "INSERT INTO rh_txs (intent_id, kind, from_addr, nonce, hash, raw, status, applied_at) "
            "VALUES (%s, 'swap', '0xme', 102, %s, 'raw', 'reverted', %s) RETURNING id",
            (i_rh, rh_rev_hash, now + timedelta(seconds=1)),
        ).fetchone()["id"]
        cleanup.append(("rh_txs", t_rh_rev))

        # RH Spot live swap (mined_ok)
        i_rs = conn.execute(
            "INSERT INTO rh_spot_intents (book, kind, token, route, state) VALUES ('live_rh_spot', 'sell', %s, 'atomic_kyber', 'done') RETURNING id",
            (rh_tok,),
        ).fetchone()["id"]
        cleanup.append(("rh_spot_intents", i_rs))
        t_rs = conn.execute(
            "INSERT INTO rh_spot_txs (intent_id, kind, from_addr, nonce, hash, raw, status, fee_wei, applied_at) "
            "VALUES (%s, 'swap', '0xspot', 103, %s, 'raw', 'mined_ok', 100000000000000, %s) RETURNING id",
            (i_rs, rh_spot_hash, now + timedelta(seconds=2)),
        ).fetchone()["id"]
        cleanup.append(("rh_spot_txs", t_rs))
        l_rs = conn.execute(
            "INSERT INTO rh_spot_legs (intent_id, tx_id, leg_no, asset_in, asset_out, amount_in_raw, amount_out_raw, eth_out, verified_by) "
            "VALUES (%s, %s, 1, %s, '0x00', 200, 100, 0.06, 'balance_delta') RETURNING id",
            (i_rs, t_rs, rh_tok),
        ).fetchone()["id"]
        cleanup.append(("rh_spot_legs", l_rs))

        # Elysium live swap (mined_ok)
        i_el = conn.execute(
            "INSERT INTO ely_intents (book, kind, token, route, state) VALUES ('live_ely', 'buy', %s, 'atomic_kyber', 'done') RETURNING id",
            (ely_tok,),
        ).fetchone()["id"]
        cleanup.append(("ely_intents", i_el))
        t_el = conn.execute(
            "INSERT INTO ely_txs (intent_id, kind, from_addr, nonce, hash, raw, status, fee_wei, applied_at) "
            "VALUES (%s, 'swap', '0xely', 104, %s, 'raw', 'mined_ok', 300000000000000, %s) RETURNING id",
            (i_el, ely_hash, now + timedelta(seconds=3)),
        ).fetchone()["id"]
        cleanup.append(("ely_txs", t_el))
        l_el = conn.execute(
            "INSERT INTO ely_legs (intent_id, tx_id, leg_no, asset_in, asset_out, amount_in_raw, amount_out_raw, hype_in, verified_by) "
            "VALUES (%s, %s, 1, '0x00', %s, 100, 200, 1.25, 'receipt_logs') RETURNING id",
            (i_el, t_el, ely_tok),
        ).fetchone()["id"]
        cleanup.append(("ely_legs", l_el))
    try:
        # 1. notifications.recent includes live_rh, live_rh_spot, live_ely (and excludes reverted tx!)
        notif = console.topic("notifications.recent").json()["items"]
        by_sig = {it.get("signature"): it for it in notif if it.get("signature")}
        assert rh_hash in by_sig and "Robinhood Chain" in by_sig[rh_hash]["text"] and "0.0500 ETH" in by_sig[rh_hash]["text"]
        assert rh_spot_hash in by_sig and "Robinhood Chain — Spot" in by_sig[rh_spot_hash]["text"] and "0.0600 ETH" in by_sig[rh_spot_hash]["text"]
        assert ely_hash in by_sig and "Elysium" in by_sig[ely_hash]["text"] and "1.2500 HYPE" in by_sig[ely_hash]["text"]
        assert rh_rev_hash not in by_sig

        # 2. trades.fills includes live EVM swaps on live_rh and live_ely
        rh_fills = console.topic("trades.fills", chain="rh", book="live_rh").json()["rows"]
        rf = next(r for r in rh_fills if r["signature"] == rh_hash)
        assert rf["side"] == "buy" and rf["amount"] == pytest.approx(-0.05) and rf["fee"] == pytest.approx(2e-4)
        assert rf["source"] == "receipt_logs" and rf["url"].endswith(f"/tx/{rh_hash}")
        assert all(r["signature"] != rh_rev_hash for r in rh_fills)

        ely_fills = console.topic("trades.fills", chain="ely", book="live_ely").json()["rows"]
        ef = next(r for r in ely_fills if r["signature"] == ely_hash)
        assert ef["side"] == "buy" and ef["amount"] == pytest.approx(-1.25) and ef["fee"] == pytest.approx(3e-4)
        assert ef["url"].endswith(f"/tx/{ely_hash}")

        # 3. inspector.token includes live EVM swaps (both live_rh and live_rh_spot on RH, live_ely on ELY)
        insp_rh = console.topic("inspector.token", chain="rh", mint=rh_tok).json()["fills"]
        rh_sigs = {f["signature"]: f for f in insp_rh}
        assert rh_hash in rh_sigs and rh_sigs[rh_hash]["amount"] == pytest.approx(-0.05) and rh_sigs[rh_hash]["tx_url"].endswith(f"/tx/{rh_hash}")
        assert rh_spot_hash in rh_sigs and rh_sigs[rh_spot_hash]["book"] == "live_rh_spot" and rh_sigs[rh_spot_hash]["amount"] == pytest.approx(0.06)
        assert rh_rev_hash not in rh_sigs

        insp_ely = console.topic("inspector.token", chain="ely", mint=ely_tok).json()["fills"]
        assert any(f["signature"] == ely_hash and f["amount"] == pytest.approx(-1.25) for f in insp_ely)

        # 4. Missing tables fail gracefully to []
        from fly_trader import evm
        monkeypatch.setattr(ticker, "_evm_table_exists", lambda name: False)
        assert ticker.evm_live_fills(evm.spec_for("rh")) == []
    finally:
        with transaction() as conn:
            for tbl, row_id in reversed(cleanup):
                conn.execute(f"DELETE FROM {tbl} WHERE id = %s", (row_id,))


# ---------------------------------------------------------------- MED-37e
def test_med37e_brain_memecoin_and_http_routes_isolate_non_solana_chains(console, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "ELY_ENABLED", True)

    sol_act = tmp_path / "activity"
    plastic = tmp_path / "plastic"
    sol_act.mkdir(); plastic.mkdir()
    meta = {"connectome_sha256": "abc123", "connectome_file": "c.npz", "n": 4,
            "pop_ranges": {"KC": [0, 2], "MBON_APP": [2, 3], "MBON_AV": [3, 4]}, "coverage": {}}
    monkeypatch.setattr(brain, "_dirs", lambda fly: (sol_act, plastic))
    monkeypatch.setattr(brain, "activity_dir", lambda: sol_act)
    monkeypatch.setattr(brain, "geometry", lambda: meta)
    for fn in (brain.minutes, brain.activity_at, brain.neuron_history):
        fn.cache_clear()
    brain._DAYS.clear()

    t0 = datetime(2026, 10, 16, 14, 0, tzinfo=timezone.utc).timestamp()
    activity.write(sol_act, t0, np.array([10, 20, -30, 40], dtype=np.int8), n_rows=25, n_cand=5, connectome="c.npz")
    stamp = activity.stamp(t0)

    # Solana sees its own activity frame on topic AND HTTP routes
    sol_p = console.topic("brain.memecoin", chain="sol").json()
    assert sol_p["chain"] == "sol" and sol_p["minutes"] == [stamp] and sol_p["activity_b64"] is not None
    assert console.get(f"/api/brain/activity/memecoin/{stamp}?chain=sol").status_code == 200
    r_sn = console.get("/api/brain/neuron/memecoin/1?chain=sol")
    assert r_sn.status_code == 200 and r_sn.json()["series"][0]["v"] == 20

    # RH & Elysium WITHOUT per-chain activity dirs MUST NOT leak Solana frames on topic OR HTTP routes
    with _ui_setting("fly_status_rh", {"stage": "trading", "bootstrap": None, "channels": {"ev": [0.001, 1.0]}}):
        rh_p = console.topic("brain.memecoin", chain="rh").json()
    assert rh_p["chain"] == "rh" and rh_p["minutes"] == [] and rh_p["activity_b64"] is None
    assert "Robinhood Chain" in (rh_p["caption"] or "") and "Robinhood Chain" in (rh_p["message"] or "")
    assert "Solana-only" not in (rh_p["message"] or "")
    assert console.get(f"/api/brain/activity/memecoin/{stamp}?chain=rh").status_code == 404
    assert console.get("/api/brain/neuron/memecoin/1?chain=rh").status_code == 404

    ely_p = console.topic("brain.memecoin", chain="ely").json()
    assert ely_p["chain"] == "ely" and ely_p["minutes"] == [] and ely_p["activity_b64"] is None
    assert "Elysium" in (ely_p["caption"] or "")
    assert console.get(f"/api/brain/activity/memecoin/{stamp}?chain=ely").status_code == 404
    assert console.get("/api/brain/neuron/memecoin/1?chain=ely").status_code == 404

    # Invalid chain rejected cleanly
    assert console.topic("brain.memecoin", chain="unknown").status_code == 400
    assert console.get(f"/api/brain/activity/memecoin/{stamp}?chain=unknown").status_code == 404
    assert console.get("/api/brain/neuron/memecoin/0?chain=unknown").status_code == 404

    # FlyBook._write_capture writes per-chain frames into activity/, activity_rh/, activity_ely/ (isolated per network)
    from fly_trader.agent import fly_session
    from fly_trader.ops import reset as ops_reset

    monkeypatch.setattr(fly_session, "activity_dir", lambda: sol_act)
    assert ops_reset.activity_dir("sol") == tmp_path / "activity"
    assert ops_reset.activity_dir("rh") == tmp_path / "activity_rh"
    assert ops_reset.activity_dir("ely") == tmp_path / "activity_ely"

    for ch, vec, n_rows, n_cand in (
        ("rh", np.array([-5, 77, 1, 2], dtype=np.int8), 12, 3),
        ("ely", np.array([33, -44, 55, -66], dtype=np.int8), 8, 1),
    ):
        fb = fly_session.FlyBook.__new__(fly_session.FlyBook)
        fb.chain = ch
        fb.capture_ok = True
        fb.connectome_name = "c.npz"
        fb._activity = (t0, vec, n_rows, n_cand)
        fb._write_capture()
        assert fb._activity is None
        assert fb._activity_dir() == tmp_path / f"activity_{ch}"

    brain.minutes.cache_clear()
    rh_p2 = console.topic("brain.memecoin", chain="rh").json()
    assert rh_p2["minutes"] == [stamp] and rh_p2["rows"] == 12 and rh_p2["message"] is None
    r_ra = console.get(f"/api/brain/activity/memecoin/{stamp}?chain=rh")
    assert r_ra.status_code == 200 and np.frombuffer(r_ra.content, dtype=np.int8).tolist() == [-5, 77, 1, 2]
    r_rn = console.get("/api/brain/neuron/memecoin/1?chain=rh")
    assert r_rn.status_code == 200 and r_rn.json()["series"][0]["v"] == 77

    ely_p2 = console.topic("brain.memecoin", chain="ely").json()
    assert ely_p2["minutes"] == [stamp] and ely_p2["rows"] == 8 and ely_p2["message"] is None
    r_ea = console.get(f"/api/brain/activity/memecoin/{stamp}?chain=ely")
    assert r_ea.status_code == 200 and np.frombuffer(r_ea.content, dtype=np.int8).tolist() == [33, -44, 55, -66]
    r_en = console.get("/api/brain/neuron/memecoin/1?chain=ely")
    assert r_en.status_code == 200 and r_en.json()["series"][0]["v"] == -44

    # Pruning RH activity removes old RH frames without touching Solana or Elysium
    old_t = t0 - activity.KEEP_S - 120.0
    activity.write(tmp_path / "activity_rh", old_t, np.array([1, 1, 1, 1], dtype=np.int8), n_rows=2, n_cand=0, connectome="c.npz")
    activity.write(sol_act, old_t, np.array([2, 2, 2, 2], dtype=np.int8), n_rows=2, n_cand=0, connectome="c.npz")
    assert activity.prune(tmp_path / "activity_rh", t0 - activity.KEEP_S) == 1
    assert activity.listing(tmp_path / "activity_rh") == [stamp]
    assert len(activity.listing(sol_act)) == 2
    assert activity.listing(tmp_path / "activity_ely") == [stamp]


def test_brain_resists_corrupt_activity_frame(console, monkeypatch, tmp_path):
    """Truncated/zero-byte .npz frames (e.g. from power loss) must not 500 neuron history or blank the 3D view."""
    import os
    import zipfile
    from fly_trader.brain import activity
    from fly_trader.ui.api import brain

    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    sol_act = tmp_path / "activity"
    plastic = tmp_path / "plastic"
    sol_act.mkdir(); plastic.mkdir()
    meta = {"connectome_sha256": "abc123", "connectome_file": "c.npz", "n": 4,
            "pop_ranges": {"KC": [0, 2], "MBON_APP": [2, 3], "MBON_AV": [3, 4]}, "coverage": {}}
    monkeypatch.setattr(brain, "_dirs", lambda fly: (sol_act, plastic))
    monkeypatch.setattr(brain, "activity_dir", lambda: sol_act)
    monkeypatch.setattr(brain, "geometry", lambda: meta)
    for fn in (brain.minutes, brain.activity_at, brain.neuron_history):
        fn.cache_clear()
    brain._DAYS.clear()

    # activity.write fsyncs before os.replace
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (events.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda s, d: (events.append("replace"), real_replace(s, d))[1])

    t0 = datetime(2026, 10, 16, 14, 0, tzinfo=timezone.utc).timestamp()
    activity.write(sol_act, t0, np.array([10, 22, -30, 40], dtype=np.int8), n_rows=25, n_cand=5, connectome="c.npz")
    assert events == ["fsync", "replace"]

    valid_stamp = activity.stamp(t0)
    zero_stamp = activity.stamp(t0 + 60)
    badzip_stamp = activity.stamp(t0 + 120)
    missing_key_stamp = activity.stamp(t0 + 180)
    activity.path_of(sol_act, zero_stamp).write_bytes(b"")
    activity.path_of(sol_act, badzip_stamp).write_bytes(b"PK\x03\x04corrupt")
    with zipfile.ZipFile(activity.path_of(sol_act, missing_key_stamp), "w") as zf:
        zf.writestr("other.npy", b"x")

    # Corrupt single-frame fetches return clean 404 (not 500)
    for bad in (zero_stamp, badzip_stamp, missing_key_stamp):
        assert console.get(f"/api/brain/activity/memecoin/{bad}?chain=sol").status_code == 404

    # Neuron history skips corrupt frames and returns HTTP 200 with the valid frame
    r_n = console.get("/api/brain/neuron/memecoin/1?chain=sol")
    assert r_n.status_code == 200
    assert len(r_n.json()["series"]) == 1 and r_n.json()["series"][0]["v"] == 22

    # brain.memecoin topic walks back past corrupt tail frames to the newest readable frame
    p = console.topic("brain.memecoin", chain="sol").json()
    assert p["stamp"] == valid_stamp and p["activity_b64"] is not None and p["rows"] == 25


# ---------------------------------------------------------------- LOW-12
def test_low12_model_history_marks_active_fly_bootstraps_and_csp_allows_inline_styles(console, monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    with transaction() as conn:
        sol_boot = conn.execute(
            "INSERT INTO brain_snapshots (path, kind, note) VALUES ('/tmp/f_sol.pt', 'fly_selector', %s) RETURNING id",
            (json.dumps({"chain": "sol"}),),
        ).fetchone()["id"]
        rh_boot = conn.execute(
            "INSERT INTO brain_snapshots (path, kind, note) VALUES ('/tmp/f_rh.pt', 'fly_selector', %s) RETURNING id",
            (json.dumps({"chain": "rh"}),),
        ).fetchone()["id"]
    try:
        with _ui_setting("fly_status", {"stage": "trading", "bootstrap": sol_boot}), \
                _ui_setting("fly_status_rh", {"stage": "trading", "bootstrap": rh_boot}):
            # Runner stopped -> neither bootstrap marked in_use
            console.sup.alive_set.discard("runner")
            monkeypatch.setattr(model, "runs_elsewhere", lambda name: None)
            rows_off = {r["id"]: r for r in console.topic("model.history").json()["rows"]}
            assert rows_off[sol_boot]["in_use"] is False and rows_off[rh_boot]["in_use"] is False

            # Runner alive -> BOTH active fly bootstraps marked in_use
            console.sup.alive_set.add("runner")
            rows_on = {r["id"]: r for r in console.topic("model.history").json()["rows"]}
            assert rows_on[sol_boot]["in_use"] is True and rows_on[rh_boot]["in_use"] is True

        # Non-trading fly status -> NOT marked in_use
        with _ui_setting("fly_status", {"stage": "not trading", "bootstrap": sol_boot}):
            rows_idle = {r["id"]: r for r in console.topic("model.history").json()["rows"]}
            assert rows_idle[sol_boot]["in_use"] is False
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM brain_snapshots WHERE id = ANY(%s)", ([sol_boot, rh_boot],))

    # CSP allows inline styles for DataTable.print() & NOT_BUILT while keeping script-src strictly 'self'
    csp = console.get("/api/meta").headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "style-src 'self' 'unsafe-inline'" in csp
    assert "img-src 'self' data:" in csp
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert "base-uri 'self'" in csp
    assert "unsafe-eval" not in csp
    assert "script-src" not in csp


# ---------------------------------------------------------------- CLEAN-06 & MED-38
def test_clean06_med38_retired_kalshi_ui_pruned_completely(console):
    assert ui_state.kalshi_enabled() is False
    assert console.get("/api/meta").json()["kalshi"] is False
    assert not hasattr(ui_state, "kalshi_state")
    assert not hasattr(ui_state, "kalshi_widgets")

    for dead_topic in ("brain.flies", "inspector.market", "safety.kalshi_account"):
        assert dead_topic not in hub.TOPICS
        assert console.topic(dead_topic).status_code == 400
    assert "safety.reset_kalshi_fly" not in hub.ACTIONS
    assert console.act("safety.reset_kalshi_fly").status_code == 404

    assert not hasattr(ticker, "kalshi_items") and not hasattr(ticker, "KALSHI_KINDS")
    assert not hasattr(search, "_kalshi") and not hasattr(search, "_open_markets")
    assert not hasattr(safety, "_kalshi_settings") and not hasattr(safety, "kalshi_account")
    assert "kalshi_orders" not in (ROOT / "fly_trader" / "ui" / "api" / "safety.py").read_text(encoding="utf-8")
