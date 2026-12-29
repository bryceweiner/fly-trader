"""Audit P2 remediation tests for ops, supervisor/procs, safety_check, doctor, CLI locks,
console security (STRUCT-02), reset protection (STRUCT-01), and API SSoT / visibility (STRUCT-13 & CRYPTO-06)."""
from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from fly_trader import __main__ as cli_main, config, markets
from fly_trader.agent import rails
from fly_trader.agent.runner import RUNNER_LOCK_KEY
from fly_trader.db.connection import connect, transaction
from fly_trader.hl.engine import HL_ENGINE_LOCK_KEY
from fly_trader.ops import book_stats, doctor, procs, reset, safety_check, supervisor, wallets
from fly_trader.ui import hub, runtime, security, server, state
from fly_trader.ui.api import notifications, overview, processes, safety, spot


def _scope(kind="http", method="GET", scheme="http", path="/api/meta", client=("127.0.0.1", 50000), **headers):
    return {
        "type": kind,
        "method": method,
        "scheme": scheme,
        "path": path,
        "client": client,
        "headers": [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()],
    }


# ---------------------------------------------------------------- [STRUCT-01] reset_training_state
def test_struct01_reset_preserves_live_rh_spot_paper_rh_mr_and_any_future_live_book(db_conn, tmp_path, monkeypatch):
    assert "live_rh_spot" in reset._MARKET_BOOKS
    assert "paper_rh_mr" in reset._MARKET_BOOKS
    assert "live_rh_spot" in reset.PRESERVED_BOOKS
    assert "paper_rh_mr" in reset.PRESERVED_BOOKS
    assert "'live_rh_spot'" in reset._LIVE_BOOKS

    monkeypatch.setattr(config, "PG_ARCHIVE_DIR", tmp_path / "arch")
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path / "brain")
    tag = uuid.uuid4().hex[:8]
    keep_books = ("live_rh_spot", "paper_rh_mr", f"live_future_{tag}")
    wipe_book = f"paper_scratch_{tag}"
    dec_ids: dict[str, int] = {}
    beat_ids: list[int] = []
    pos_ids: list[int] = []
    ord_ids: list[int] = []
    fill_ids: list[int] = []

    with transaction() as conn:
        for idx, b in enumerate((*keep_books, wipe_book)):
            did = conn.execute(
                "INSERT INTO decisions (kind, mint, detail) VALUES ('test_enter', %s, %s::jsonb) RETURNING id",
                (f"MINT_{tag}_{idx}", json.dumps({"book": b})),
            ).fetchone()["id"]
            dec_ids[b] = int(did)
            pid = conn.execute(
                "INSERT INTO positions (book, mint, qty, cost_sol, status, entry_decision_id) "
                "VALUES (%s, %s, 1, 0.01, 'open', %s) RETURNING id",
                (b, f"MINT_{tag}_{idx}", did),
            ).fetchone()["id"]
            pos_ids.append(int(pid))
            oid = conn.execute(
                "INSERT INTO orders (decision_id, book, side, status) VALUES (%s, %s, 'buy', 'filled') RETURNING id",
                (did, b),
            ).fetchone()["id"]
            ord_ids.append(int(oid))
            fid = conn.execute(
                "INSERT INTO fills (order_id, book, mint, side, verified_by) VALUES (%s, %s, %s, 'buy', 'model') RETURNING id",
                (oid, b, f"MINT_{tag}_{idx}"),
            ).fetchone()["id"]
            fill_ids.append(int(fid))
            bid = -970000 - idx
            beat_ids.append(bid)
            conn.execute(
                "INSERT INTO wealth_marks (beat_id, book, wealth) VALUES (%s, %s, 1.25)",
                (bid, b),
            )

    try:
        reset.reset_training_state(reason="audit_p2_test", archive=False)
        with transaction() as conn:
            for b in keep_books:
                assert conn.execute("SELECT count(*) AS n FROM positions WHERE book = %s AND id = ANY(%s)", (b, pos_ids)).fetchone()["n"] == 1, b
                assert conn.execute("SELECT count(*) AS n FROM orders WHERE book = %s AND id = ANY(%s)", (b, ord_ids)).fetchone()["n"] == 1, b
                assert conn.execute("SELECT count(*) AS n FROM fills WHERE book = %s AND id = ANY(%s)", (b, fill_ids)).fetchone()["n"] == 1, b
                assert conn.execute("SELECT count(*) AS n FROM wealth_marks WHERE book = %s AND beat_id = ANY(%s)", (b, beat_ids)).fetchone()["n"] == 1, b
                assert conn.execute("SELECT count(*) AS n FROM decisions WHERE id = %s", (dec_ids[b],)).fetchone()["n"] == 1, b
            assert conn.execute("SELECT count(*) AS n FROM positions WHERE book = %s", (wipe_book,)).fetchone()["n"] == 0
            assert conn.execute("SELECT count(*) AS n FROM orders WHERE book = %s", (wipe_book,)).fetchone()["n"] == 0
            assert conn.execute("SELECT count(*) AS n FROM fills WHERE book = %s", (wipe_book,)).fetchone()["n"] == 0
            assert conn.execute("SELECT count(*) AS n FROM wealth_marks WHERE book = %s", (wipe_book,)).fetchone()["n"] == 0
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fills WHERE id = ANY(%s)", (fill_ids,))
            conn.execute("DELETE FROM orders WHERE id = ANY(%s)", (ord_ids,))
            conn.execute("DELETE FROM positions WHERE id = ANY(%s)", (pos_ids,))
            conn.execute("DELETE FROM wealth_marks WHERE beat_id = ANY(%s)", (beat_ids,))
            conn.execute("DELETE FROM decisions WHERE id = ANY(%s)", (list(dec_ids.values()),))


# ---------------------------------------------------------------- [STRUCT-02] Console Security Fixes
def test_struct02_strict_rfc3986_hostname_rejects_ipv6_suffix_and_malformed_hosts():
    # Guardrail: REMOTE_ALLOWED_ACTIONS unchanged
    assert security.REMOTE_ALLOWED_ACTIONS == frozenset({"processes.start", "processes.stop", "safety.withdraw"})

    # Valid RFC 3986 host headers
    assert security._hostname("localhost:8501") == "localhost"
    assert security._hostname("127.0.0.1:8501") == "127.0.0.1"
    assert security._hostname("[::1]:8501") == "::1"
    assert security._hostname("[::1]") == "::1"
    assert security._hostname("[0:0:0:0:0:0:0:1]:8501") == "::1"
    assert security._hostname("fly-box.local:8501") == "fly-box.local"

    # Malformed / spoofed host headers MUST return "" and be refused
    bad_hosts = [
        "[::1]attacker.example:8501",
        "[::1]evil:8501",
        "[::1]:8501:8501",
        "[::1]:0",
        "[::1]:65536",
        "[::1]:abc",
        "[::1",
        "[]",
        "[not-an-ipv6]:8501",
        "[::1%eth0]:8501",
        "::1",
        "localhost:8501:9000",
        "localhost:0",
        "localhost:99999",
        "localhost:notaport",
        "localhost\r\nX-Injected: 1",
        "localhost evil",
        "127.0.0.1@evil.example",
        "127.0.0.1/path",
        "",
    ]
    for h in bad_hosts:
        assert security._hostname(h) == "", f"expected empty hostname for {h!r}"
        assert security.refusal(_scope(host=h)) is not None, f"expected refusal for {h!r}"


def test_struct02_peer_ip_enforcement_and_rightmost_xff_and_contextvar(monkeypatch):
    monkeypatch.setattr(config, "CONSOLE_TRUST_PROXY", False)

    # Loopback peers (IPv4, IPv6, IPv4-mapped IPv6)
    assert security._is_loopback_peer(_scope(client=("127.0.0.1", 50000))) is True
    assert security._is_loopback_peer(_scope(client=("::1", 50000))) is True
    assert security._is_loopback_peer(_scope(client=("::ffff:127.0.0.1", 50000))) is True
    assert security.is_remote_restricted(_scope(host="127.0.0.1:8501", client=("127.0.0.1", 50000))) is False
    assert security.is_remote_restricted(_scope(host="[::1]:8501", client=("::1", 50000))) is False
    assert security.is_remote_restricted(_scope(host="127.0.0.1:8501", client=("::ffff:127.0.0.1", 50000))) is False

    # Fail closed on missing/invalid/non-loopback peers (including Starlette's synthetic 'testclient')
    for peer in (None, (), ("", 50000), ("testclient", 50000), ("203.0.113.42", 12345), ("::ffff:203.0.113.42", 12345), ("10.0.0.5", 12345)):
        sc = _scope(method="POST", path="/api/action/safety.entries", host="127.0.0.1:8501", client=peer, x_fly_console="1")
        assert security._is_loopback_peer(sc) is False, peer
        assert security.is_remote_restricted(sc) is True, peer
        assert security.refusal(sc) is not None, peer

    # Remote peer CAN still invoke REMOTE_ALLOWED_ACTIONS when Host is allowed & CSRF header present
    sc_allow = _scope(method="POST", path="/api/action/processes.start", host="127.0.0.1:8501", client=("203.0.113.42", 12345), x_fly_console="1")
    assert security.refusal(sc_allow) is None

    # Rightmost X-Forwarded-Proto under CONSOLE_TRUST_PROXY=True
    monkeypatch.setattr(config, "CONSOLE_TRUST_PROXY", True)
    sc_spoof_xff = _scope(host="127.0.0.1:8501", client=("127.0.0.1", 50000), x_forwarded_proto="http, https")
    assert security.is_remote_restricted(sc_spoof_xff) is True
    assert security._effective_scheme(sc_spoof_xff, security._headers(sc_spoof_xff)) == "https"
    sc_trailing = _scope(host="127.0.0.1:8501", client=("127.0.0.1", 50000), x_forwarded_proto="http, https, ")
    assert security.is_remote_restricted(sc_trailing) is True
    sc_http_rightmost = _scope(host="127.0.0.1:8501", client=("127.0.0.1", 50000), x_forwarded_proto="https, http")
    assert security.is_remote_restricted(sc_http_rightmost) is False

    # ContextVar defaults to True (fail-closed) and resets cleanly even on exceptions
    assert security.current_remote_restricted() is True
    tok = security.set_current_remote_restricted(False)
    try:
        assert security.current_remote_restricted() is False
    finally:
        security.reset_current_remote_restricted(tok)
    assert security.current_remote_restricted() is True


def test_struct02_remote_peer_http_refuses_safety_entries_and_ignores_topic_meta_spoof(fake_sup, monkeypatch):
    hosted = runtime.HOSTS_WORKERS
    app = server.create_app(hosts_workers=True)
    try:
        with TestClient(app, base_url="http://127.0.0.1:8501", client=("203.0.113.42", 12345)) as remote_client:
            # Remote peer with Host: 127.0.0.1:8501 is refused safety.entries
            r_act = remote_client.post(
                "/api/action/safety.entries",
                json={"circuit": 1, "paused": True},
                headers={"Host": "127.0.0.1:8501", "X-Fly-Console": "1"},
            )
            assert r_act.status_code == 403

            # Spoofed query params / JSON params on /api/topic/meta are completely ignored
            for url in (
                "/api/topic/meta?remote_restricted=false",
                "/api/topic/meta?params=%7B%22remote_restricted%22%3Afalse%7D",
                "/api/topic/meta",
            ):
                r_m = remote_client.get(url)
                assert r_m.status_code == 200, url
                d = r_m.json()
                assert d["remote_restricted"] is True, url
                assert set(d["allowed_actions"]) == set(security.REMOTE_ALLOWED_ACTIONS), url

        # Malformed IPv6 Host spoof is refused even from loopback peer
        with TestClient(app, base_url="http://127.0.0.1:8501", client=("127.0.0.1", 50000)) as local_client:
            r_bad_host = local_client.get("/api/meta", headers={"Host": "[::1]attacker.example:8501"})
            assert r_bad_host.status_code == 403
    finally:
        runtime.HOSTS_WORKERS = hosted


# ---------------------------------------------------------------- [STRUCT-11] Ops, Procs, Supervisor, Safety Check, Doctor, CLI
def test_struct11_spawn_restart_forwards_force_unsafe_and_preflight_blocks_before_kill(console, monkeypatch):
    # Check restart_console.sh syntax BEFORE monkeypatching subprocess.Popen
    script = Path(__file__).resolve().parents[1] / "tools" / "restart_console.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    src = script.read_text(encoding="utf-8")
    assert src.index("positions_near_exit") < src.index("find_pids") < src.index("procs.stop")

    captured = []
    monkeypatch.setattr(processes.subprocess, "Popen", lambda cmd, **kw: captured.append((cmd, kw)) or SimpleNamespace(pid=999))
    processes._spawn_restart(8501, force_unsafe=False)
    processes._spawn_restart(8501, force_unsafe=True)
    assert "--force-unsafe-restart" not in captured[0][0][2]
    assert "--force-unsafe-restart" in captured[1][0][2]

    # When unsafe and force_unsafe is False, restart_console refuses BEFORE calling procs.stop on external workers
    stopped = []
    spawned = []
    monkeypatch.setattr(console.sup, "external", lambda: {"replay": {"pid": 555}})
    monkeypatch.setattr(procs, "stop", lambda name: stopped.append(name) or True)
    monkeypatch.setattr(processes, "_spawn_restart", lambda port, **kw: spawned.append((port, kw)))
    monkeypatch.setattr(processes, "_RESTARTING_AT", 0.0)
    monkeypatch.setattr(
        processes,
        "positions_near_exit",
        lambda workers=None: {
            "safe": False, "all_safe": False, "unknown_state": False, "window_min": 60,
            "unsafe_live": [{"id": 1, "minutes_to_exit": 10.0}], "in_flight": [], "paper_within_window": [],
        },
    )
    r_block = console.act("processes.restart_console", {})
    assert r_block.status_code == 409
    assert stopped == [] and spawned == []

    # With force_unsafe=True on loopback, external workers are stopped and --force-unsafe-restart is forwarded
    monkeypatch.setattr(processes, "_enable_autostart", lambda names: None)
    r_force = console.act("processes.restart_console", {"force_unsafe": True})
    assert r_force.status_code == 200
    assert stopped == ["replay"]
    assert spawned == [(8501, {"force_unsafe": True})]
    monkeypatch.setattr(processes, "_RESTARTING_AT", 0.0)


def test_struct11_procs_stop_uses_killpg_and_falls_back_when_pgid_missing(monkeypatch):
    killpg_calls = []
    kill_calls = []
    monkeypatch.setattr(procs.os, "killpg", lambda pgid, sig: killpg_calls.append((pgid, sig)))
    monkeypatch.setattr(procs.os, "kill", lambda pid, sig: kill_calls.append((pid, sig)))
    monkeypatch.setattr(procs, "_is_ours", lambda *a, **kw: False)

    with transaction() as conn:
        rid = conn.execute(
            "INSERT INTO processes (name, pid, pgid, cmd, started_by, create_time) "
            "VALUES ('discover', 99991, 99991, %s, 'test', 12345.0) RETURNING id",
            (["python", "-m", "fly_trader", "discover"],),
        ).fetchone()["id"]
    try:
        monkeypatch.setattr(procs, "alive", lambda name: {"id": rid, "pid": 99991, "pgid": 99991, "cmd": ["python"], "create_time": 12345.0})
        assert procs.stop("discover", grace_s=0.1) is True
        assert killpg_calls == [(99991, signal.SIGTERM)]
        assert kill_calls == []

        # Missing pgid -> falls back to os.kill(pid, SIGTERM)
        killpg_calls.clear()
        monkeypatch.setattr(procs, "alive", lambda name: {"id": rid, "pid": 99992, "pgid": None, "cmd": ["python"], "create_time": 12345.0})
        assert procs.stop("discover", grace_s=0.1) is True
        assert killpg_calls == []
        assert kill_calls == [(99992, signal.SIGTERM)]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM processes WHERE id = %s", (rid,))


def test_struct11_procs_start_records_pgid_and_create_time_under_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    lock_held_at_insert = []
    fake_pid = 88881

    class _FakePopen:
        def __init__(self, *a, **kw):
            assert kw.get("start_new_session") is True
            assert procs._START_LOCK.locked()
            self.pid = fake_pid

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(procs, "alive", lambda name: None)
    monkeypatch.setattr(procs.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(procs, "proc_create_time", lambda pid: 1700000123.5 if pid == fake_pid else None)
    monkeypatch.setattr(procs, "proc_pgid", lambda pid: fake_pid if pid == fake_pid else os.getpgid(os.getpid()))

    orig_tx = procs.transaction

    @contextlib.contextmanager
    def _spy_tx():
        with orig_tx() as c:
            lock_held_at_insert.append(procs._START_LOCK.locked())
            yield c

    monkeypatch.setattr(procs, "transaction", _spy_tx)
    with transaction() as conn:
        conn.execute("UPDATE processes SET stopped_at = now() WHERE name = 'discover' AND stopped_at IS NULL")
    try:
        pid = procs.start("discover", started_by="test")
        assert pid == fake_pid
        assert all(lock_held_at_insert)
        with transaction() as conn:
            row = conn.execute(
                "SELECT pid, pgid, create_time FROM processes WHERE name = 'discover' AND pid = %s AND stopped_at IS NULL",
                (fake_pid,),
            ).fetchone()
            assert row is not None
            assert row["pid"] == fake_pid and row["pgid"] == fake_pid and row["create_time"] == pytest.approx(1700000123.5)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM processes WHERE name = 'discover' AND pid = %s", (fake_pid,))


def test_struct11_pid_reuse_does_not_deadlock_supervisor_observer_or_runs_elsewhere(db_conn, monkeypatch):
    # Insert a stale thread row reusing our live parent PID but with a mismatched old create_time (1000.0)
    ppid = os.getppid()
    with transaction() as conn:
        conn.execute("UPDATE processes SET stopped_at = now() WHERE name = 'discover' AND stopped_at IS NULL")
        rid = conn.execute(
            "INSERT INTO processes (name, pid, pgid, cmd, started_by, create_time) "
            "VALUES ('discover', %s, %s, %s, 'test', 1000.0) RETURNING id",
            (ppid, ppid, ["thread", "discover"]),
        ).fetchone()["id"]
    try:
        # Observer & runs_elsewhere both see the reused PID as NOT alive
        obs = runtime.Observer()
        assert obs.alive("discover") is False
        assert state.runs_elsewhere("discover") is None

        # Supervisor.__init__ must NOT sleep (0 sleeps) and must retire the stale row without holding DB tx over sleep
        sleeps = []
        tx_active = {"open": False}
        orig_tx = supervisor.transaction

        @contextlib.contextmanager
        def _tracked_tx():
            tx_active["open"] = True
            try:
                with orig_tx() as c:
                    yield c
            finally:
                tx_active["open"] = False

        monkeypatch.setattr(supervisor, "transaction", _tracked_tx)
        monkeypatch.setattr(supervisor.time, "sleep", lambda s: sleeps.append((s, tx_active["open"])))
        monkeypatch.setattr(supervisor, "setup", lambda _n: None)
        _ = supervisor.Supervisor()
        assert sleeps == []
        with transaction() as conn:
            r = conn.execute("SELECT stopped_at, exit_code FROM processes WHERE id = %s", (rid,)).fetchone()
            assert r["stopped_at"] is not None and r["exit_code"] == -1
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM processes WHERE id = %s", (rid,))


def test_struct11_supervisor_never_holds_db_tx_during_replace_wait_and_retries_finally(monkeypatch, caplog):
    tx_open = {"v": False}
    slept_with_tx = []
    orig_tx = supervisor.transaction

    @contextlib.contextmanager
    def _tracked_tx():
        tx_open["v"] = True
        try:
            with orig_tx() as c:
                yield c
        finally:
            tx_open["v"] = False

    monkeypatch.setattr(supervisor, "transaction", _tracked_tx)
    monkeypatch.setattr(supervisor, "REPLACE_WAIT_S", 0.6)
    monkeypatch.setattr(supervisor, "setup", lambda _n: None)
    checks = {"n": 0}

    def fake_matches(pid, ct):
        checks["n"] += 1
        return checks["n"] <= 1  # alive on 1st check -> triggers one sleep, then exits

    monkeypatch.setattr(procs, "pid_matches", fake_matches)
    monkeypatch.setattr(supervisor.time, "sleep", lambda s: slept_with_tx.append(tx_open["v"]))

    with transaction() as conn:
        conn.execute("UPDATE processes SET stopped_at = now() WHERE name = 'discover' AND stopped_at IS NULL")
        rid = conn.execute(
            "INSERT INTO processes (name, pid, cmd, started_by, create_time) "
            "VALUES ('discover', 77777, %s, 'test', 5000.0) RETURNING id",
            (["thread", "discover"],),
        ).fetchone()["id"]
    try:
        sup = supervisor.Supervisor()
        assert slept_with_tx == [False]  # slept with NO open DB transaction!

        # Supervisor._run() finally retries DB cleanup and logs errors instead of swallowing silently
        attempts = {"n": 0}

        @contextlib.contextmanager
        def _flaky_tx():
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RuntimeError("transient db disconnect")
            with orig_tx() as c:
                yield c

        monkeypatch.setattr(supervisor, "transaction", _flaky_tx)
        monkeypatch.setattr(supervisor.time, "sleep", lambda s: None)
        with transaction() as conn:
            rid2 = conn.execute(
                "INSERT INTO processes (name, pid, cmd, started_by) VALUES ('discover', %s, %s, 'test') RETURNING id",
                (os.getpid(), ["thread", "discover"]),
            ).fetchone()["id"]
        try:
            sup.row_ids["discover"] = int(rid2)
            with caplog.at_level("WARNING", logger=supervisor.log.name):
                sup._run("discover", lambda stop_event: None, threading.Event())
            assert attempts["n"] == 3
            assert any("attempt 1/3" in rec.message for rec in caplog.records)
            with transaction() as conn:
                r2 = conn.execute("SELECT stopped_at, exit_code FROM processes WHERE id = %s", (rid2,)).fetchone()
                assert r2["stopped_at"] is not None and r2["exit_code"] == 0
        finally:
            with transaction() as conn:
                conn.execute("DELETE FROM processes WHERE id = %s", (rid2,))
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM processes WHERE id = %s", (rid,))


def test_struct11_safety_check_partial_hl_intents_and_hl_spot_stream_when_enabled(monkeypatch):
    class _FakeCur:
        def __init__(self, rows):
            self._rows = rows
            self.description = [(k,) for k in (rows[0].keys() if rows else ())]

        def fetchall(self):
            return self._rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

    now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    seen_sql: list[str] = []

    class _Conn:
        def __init__(self, tables, hl_spot_pos=None, counts=None):
            self.tables = tables
            self.hl_spot_pos = hl_spot_pos or []
            self.counts = counts or {}

        def execute(self, sql, params=None):
            seen_sql.append(sql)
            s = sql.lower()
            if "information_schema.tables" in s:
                return _FakeCur([{"ok": 1}] if params[0] in self.tables else [])
            if "from hl_spot_positions" in s:
                return _FakeCur(self.hl_spot_pos)
            for tbl in ("orders", "rh_intents", "rh_txs", "rh_spot_intents", "rh_spot_txs", "ely_intents", "ely_txs", "hl_order_intents"):
                if f"from {tbl}" in s:
                    return _FakeCur([{"n": self.counts.get(tbl, 0)}])
            return _FakeCur([])

    # hl_order_intents query explicitly includes 'partial'
    c_hl = _Conn({"hl_order_intents"}, counts={"hl_order_intents": 1})
    res_hl = safety_check.positions_near_exit(workers=["hl_engine"], now=now, conn=c_hl)
    assert res_hl["safe"] is False
    assert any(x["kind"] == "hl_open_intents" for x in res_hl["in_flight"])
    hl_sql = [s for s in seen_sql if "hl_order_intents" in s][0]
    assert "'partial'" in hl_sql
    assert "book like 'live%'" in hl_sql.lower()

    # hl_spot_stream is unconditionally checked even when static HL_SPOT_MR_ENABLED=False
    # (runtime ui_settings['hl_spot_mr_enabled'] may enable it; empty table check is cheap)
    monkeypatch.setattr(config, "HL_SPOT_MR_ENABLED", False)
    assert safety_check.is_trading_worker("hl_spot_stream") is True
    assert safety_check.scoped_chains(["hl_spot_stream"]) == {"hl_spot"}

    monkeypatch.setattr(config, "HL_SPOT_MR_ENABLED", True)
    assert safety_check.is_trading_worker("hl_spot_stream") is True
    assert safety_check.scoped_chains(["hl_spot_stream"]) == {"hl_spot"}

    c_spot = _Conn(
        {"hl_spot_positions"},
        hl_spot_pos=[
            {"id": 7, "book": "live_hl_spot", "pair": "HYPE/USDC", "opened_at": now - timedelta(hours=15, minutes=30), "hold_s": 16 * 3600.0, "detail": {}},
        ],
    )
    res_spot = safety_check.positions_near_exit(workers=["hl_spot_stream"], within_min=60, now=now, conn=c_spot)
    assert res_spot["safe"] is False
    assert len(res_spot["unsafe_live"]) == 1
    assert res_spot["unsafe_live"][0]["book"] == "live_hl_spot"
    assert res_spot["unsafe_live"][0]["reason"] == "exit_within_window"


def test_struct11_doctor_rejects_non_http_schemes_and_checks_live_rh_spot_and_execute_error(monkeypatch):
    def _boom_urlopen(*a, **kw):
        raise AssertionError("urlopen must NEVER be called for non-http(s) URLs")

    monkeypatch.setattr(urllib.request, "urlopen", _boom_urlopen)
    for bad_url in ("file:///etc/passwd", "ftp://example.com/data", "gopher://127.0.0.1/", "https://"):
        code, data, err = doctor._http_json(bad_url)
        assert code == 0 and data is None and err and "refused" in err

    # live_money_status includes live_rh_spot, rh_spot_intents, rh_spot_txs, orders execute_error, and hl partial
    assert "live_rh_spot" in doctor._live_books()
    inflight_map = {tbl: sql for tbl, sql, _lbl in doctor._INFLIGHT_QUERIES}
    assert "'execute_error'" in inflight_map["orders"]
    assert "interval '10 minutes'" not in inflight_map["orders"]
    assert "rh_spot_intents" in inflight_map
    assert "rh_spot_txs" in inflight_map and "'broadcast_unknown'" in inflight_map["rh_spot_txs"]
    assert "'partial'" in inflight_map["hl_order_intents"]

    class _Cur:
        def __init__(self, rows):
            self._rows = rows
            self.description = [SimpleNamespace(name=k) for k in (rows[0].keys() if rows else ())]

        def fetchall(self):
            return self._rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _SpotConn:
        def execute(self, sql, params=None):
            s = sql.lower()
            if "to_regclass" in s:
                tbl = params[0].split(".")[-1]
                return _Cur([{"r": tbl if tbl in {"positions", "rh_spot_intents", "rh_spot_txs"} else None}])
            if "from positions" in s:
                assert "live_rh_spot" in params[0]
                return _Cur([{"book": "live_rh_spot", "n": 1}])
            if "from rh_spot_intents" in s:
                return _Cur([{"n": 2}])
            if "from rh_spot_txs" in s:
                return _Cur([{"n": 1}])
            raise AssertionError(f"unexpected SQL: {sql}")

    st = doctor.live_money_status(conn=_SpotConn())
    assert st["flat"] is False
    assert st["open_by_book"] == {"live_rh_spot": 1}
    assert {x["kind"] for x in st["in_flight"]} == {"rh_spot_open_intents", "rh_spot_pending_txs"}


def test_struct11_cli_reset_training_and_hl_flatten_require_advisory_locks(db_conn, monkeypatch):
    # Holding RUNNER_LOCK_KEY on a separate session causes CLI reset-training to refuse with SystemExit
    lock_conn = connect(autocommit=True)
    try:
        assert lock_conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (RUNNER_LOCK_KEY,)).fetchone()["ok"] is True
        called = []
        monkeypatch.setattr(reset, "reset_training_state", lambda **kw: called.append(kw) or {})
        with pytest.raises(SystemExit, match="runner"):
            cli_main._cmd_reset_training(SimpleNamespace(no_archive=True))
        assert called == []
    finally:
        lock_conn.execute("SELECT pg_advisory_unlock(%s)", (RUNNER_LOCK_KEY,))
        lock_conn.close()

    # Holding HL_ENGINE_LOCK_KEY on a separate session causes CLI hl-flatten to refuse with SystemExit
    lock_conn2 = connect(autocommit=True)
    try:
        assert lock_conn2.execute("SELECT pg_try_advisory_lock(%s) AS ok", (HL_ENGINE_LOCK_KEY,)).fetchone()["ok"] is True
        with pytest.raises(SystemExit, match="hl_engine"):
            cli_main._cmd_hl_flatten(SimpleNamespace(yes=True))
    finally:
        lock_conn2.execute("SELECT pg_advisory_unlock(%s)", (HL_ENGINE_LOCK_KEY,))
        lock_conn2.close()


# ---------------------------------------------------------------- [STRUCT-13] & [CRYPTO-06] SSoT & Rail Visibility
def test_struct13_live_rh_spot_money_and_spot_book_summary_ssot_excludes_pending_failed_flows(db_conn, monkeypatch):
    with transaction() as conn:
        conn.execute("DELETE FROM wealth_marks WHERE book = 'live_rh_spot'")
        conn.execute("DELETE FROM positions WHERE book = 'live_rh_spot'")
        conn.execute("DELETE FROM rh_spot_wallet_flows")
        conn.execute("DELETE FROM rh_spot_base_lots")
        t0 = datetime(2100, 3, 1, 0, 0, tzinfo=timezone.utc)
        t1 = datetime(2100, 3, 1, 1, 0, tzinfo=timezone.utc)
        conn.execute(
            "INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, wealth, exposure, n_open, peak, drawdown) VALUES "
            "(-980001, 'live_rh_spot', %s, 1.0, 0.0, 1.0, 0.0, 0, 1.0, 0.0), "
            "(-980002, 'live_rh_spot', %s, 0.8, 0.0, 0.8, 0.0, 0, 1.0, 0.2)",
            (t0, t1),
        )
        # Confirmed withdrawal (0.3 ETH) counts; pending (0.5 ETH) and failed (0.7 ETH) MUST be excluded!
        conn.execute(
            "INSERT INTO rh_spot_wallet_flows (direction, kind, wei, status, note) VALUES "
            "('out', 'withdrawal', %s, 'confirmed', 'c1'), "
            "('out', 'withdrawal', %s, 'pending', 'p1'), "
            "('out', 'withdrawal', %s, 'failed', 'f1')",
            (int(0.3 * 1e18), int(0.5 * 1e18), int(0.7 * 1e18)),
        )
        # 1 real closed win + 1 aborted close (aborted MUST be excluded!) + 1 open position
        conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, realized_sol, status, opened_at, closed_at, forced_exit_kind) VALUES "
            "('live_rh_spot', '0xwin', 1, 0.1, 0.05, 'closed', now() - interval '2h', now(), 'mr_target'), "
            "('live_rh_spot', '0xabort', 1, 0.1, -0.09, 'closed', now() - interval '2h', now(), 'aborted'), "
            "('live_rh_spot', '0xopen', 1, 0.05, NULL, 'open', now(), NULL, NULL)"
        )
    try:
        m = wallets.money(markets.RH, book="live_rh_spot")
        assert m is not None
        # start=1.0, wealth_now=0.8, confirmed out=0.3 -> pnl_since_start = 0.8 + 0.3 - 1.0 = +0.1
        assert m["start"] == pytest.approx(1.0)
        assert m["pnl_since_start"] == pytest.approx(0.1)
        assert m["realized"] == pytest.approx(0.1)
        assert wallets.money("rh_spot") == m

        bs = spot._rh_book_summary("live_rh_spot")
        assert bs["capital"] == pytest.approx(1.0)
        assert bs["pnl_since_start"] == pytest.approx(0.1)
        assert bs["realized_pnl"] == pytest.approx(0.1)
        assert bs["n_open"] == 1  # authoritative from positions, not lagging wealth_marks.n_open=0!
        assert bs["closed"] == 1 and bs["wins"] == 1 and bs["closed_pnl"] == pytest.approx(0.05)

        cs = spot._rh_closed_stats("live_rh_spot")
        assert cs["summary"]["n"] == 1 and cs["summary"]["wins"] == 1 and cs["summary"]["pnl_eth"] == pytest.approx(0.05)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM wealth_marks WHERE book = 'live_rh_spot'")
            conn.execute("DELETE FROM positions WHERE book = 'live_rh_spot'")
            conn.execute("DELETE FROM rh_spot_wallet_flows")
            conn.execute("DELETE FROM rh_spot_base_lots")


def test_struct13_rh_memecoin_wallets_money_excludes_pending_and_failed_flows(db_conn):
    book = "test_rh_confirmed_flows"
    spec = SimpleNamespace(chain="rh", live_book=book)
    with transaction() as conn:
        saved_flows = conn.execute("DELETE FROM rh_wallet_flows RETURNING block, ts, direction, kind, wei, status, note").fetchall()
        conn.execute(
            "INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, wealth, exposure, n_open) VALUES "
            "(-980101, %s, '2100-03-02 00:00+00', 1.0, 0.0, 1.0, 0.0, 0), "
            "(-980102, %s, '2100-03-02 01:00+00', 0.9, 0.0, 0.9, 0.0, 0)",
            (book, book),
        )
        conn.execute(
            "INSERT INTO rh_wallet_flows (direction, kind, wei, status, note) VALUES "
            "('out', 'withdrawal', %s, 'confirmed', 'c'), "
            "('out', 'withdrawal', %s, 'pending', 'p'), "
            "('out', 'payout', %s, 'failed', 'f')",
            (int(0.2 * 1e18), int(0.4 * 1e18), int(0.6 * 1e18)),
        )
    try:
        m = wallets.money(spec)
        assert m["pnl_since_start"] == pytest.approx(0.1)  # 0.9 + 0.2 - 1.0
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM wealth_marks WHERE book = %s", (book,))
            conn.execute("DELETE FROM rh_wallet_flows")
            for f in saved_flows:
                conn.execute(
                    "INSERT INTO rh_wallet_flows (block, ts, direction, kind, wei, status, note) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    (f["block"], f["ts"], f["direction"], f["kind"], f["wei"], f["status"], f["note"]),
                )


def test_struct13_and_crypto06_rails_panel_kill_kind_api_errors_scrub_and_notifications_circuits_6_7(console, monkeypatch):
    # rails_panel includes kill_kind and respects kill_kind != 'drawdown'
    with transaction() as conn:
        old_c1 = dict(conn.execute("SELECT * FROM circuit_state WHERE id = 1").fetchone())
        conn.execute(
            "UPDATE circuit_state SET kill_switch = true, kill_kind = 'reconcile', "
            "kill_reason = 'wealth discrepancy detected' WHERE id = 1"
        )
    try:
        c1 = {c["id"]: c for c in console.topic("safety.rails").json()["circuits"]}[1]
        assert c1["kill_switch"] is True
        assert c1["kill_kind"] == "reconcile"
        assert c1["drawdown_kill"] is False  # kill_kind='reconcile' overrides legacy 'wealth ' prefix heuristic!
    finally:
        with transaction() as conn:
            conn.execute(
                "UPDATE circuit_state SET kill_switch = %s, kill_kind = %s, kill_reason = %s WHERE id = 1",
                (old_c1["kill_switch"], old_c1.get("kill_kind"), old_c1["kill_reason"]),
            )

    # safety.api_errors scrubs secrets in endpoint and error even for legacy DB rows
    secret_key = "helius_legacy_secret_987654321"
    bearer_tok = "tok_legacy_bearer_abcdef123456"
    with transaction() as conn:
        aid = conn.execute(
            "INSERT INTO api_calls (service, endpoint, method, status, ok, error) VALUES "
            "('helius', %s, 'POST', 500, false, %s) RETURNING id",
            (f"https://mainnet.helius-rpc.com/?api-key={secret_key}", f"Authorization: Bearer {bearer_tok}"),
        ).fetchone()["id"]
    try:
        rows = console.topic("safety.api_errors").json()["rows"]
        body_txt = json.dumps(rows)
        assert secret_key not in body_txt
        assert bearer_tok not in body_txt
        assert any("<redacted>" in (r.get("endpoint") or "") for r in rows)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM api_calls WHERE id = %s", (aid,))

    # notifications monitors circuits 1..7 including RH_SPOT_CIRCUIT=6 and HL_SPOT_CIRCUIT=7
    for cid in range(1, 8):
        assert cid in notifications.CIRCUIT, f"missing circuit {cid}"
    assert notifications.CIRCUIT[rails.RH_SPOT_CIRCUIT] == "Robinhood Chain — Spot"
    assert notifications.CIRCUIT[rails.HL_SPOT_CIRCUIT] == "Hyperliquid — Spot"

    monkeypatch.setattr(
        notifications,
        "q",
        lambda sql, params=(): (
            [
                {"id": 60, "ts": datetime.now(timezone.utc), "kind": "kill_switch", "detail": {"circuit": 6, "wealth": 0.7, "peak": 1.0}},
                {"id": 70, "ts": datetime.now(timezone.utc), "kind": "paused", "detail": {"circuit": 7}},
            ]
            if "FROM circuit_events " in sql
            else []
        ),
    )
    monkeypatch.setattr(notifications, "kalshi_enabled", lambda: False)
    items = notifications.recent({})["items"]
    texts = [it["text"] for it in items]
    assert any("Robinhood Chain — Spot" in t and "kill switch" in t for t in texts)
    assert any("Hyperliquid — Spot" in t and "paused" in t for t in texts)


def test_gap1_safety_check_and_doctor_catch_submitted_confirming_unknown_sol_orders():
    """Pre-broadcast WAL ('created', 'submitted', 'confirming', 'unknown') must block restarts and live_money_status."""
    class _Cur:
        def __init__(self, rows):
            self._rows = rows

        def fetchall(self):
            return list(self._rows)

        def fetchone(self):
            return self._rows[0] if self._rows else None

    for st_name in ("created", "submitted", "confirming", "unknown"):
        class _WalConn:
            def execute(self, sql, params=None):
                s = " ".join(str(sql).lower().split())
                if "to_regclass" in s:
                    return _Cur([{"r": "public.orders" if "orders" in str(params) else None}])
                if "information_schema.tables" in s:
                    return _Cur([{"one": 1}] if params and params[0] == "orders" else [])
                if "from orders" in s and "status in" in s:
                    assert f"'{st_name}'" in s, f"SQL missing status {st_name!r}: {s}"
                    return _Cur([{"n": 1}])
                return _Cur([])

        chk = safety_check.positions_near_exit(within_min=60, conn=_WalConn())
        assert chk["safe"] is False
        assert any(x["kind"] == "sol_live_orders" and x["count"] == 1 for x in chk["in_flight"])

        doc = doctor.live_money_status(conn=_WalConn())
        assert doc["flat"] is False
        assert any(x["kind"] == "sol_live_orders" and x["count"] == 1 for x in doc["in_flight"])
