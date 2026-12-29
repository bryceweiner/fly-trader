"""Audit remediation tests for WS-F: UI security/allowlist, hub limits, processes restart safety,
HL v2.1 API guards, safety/brain/notifications/meta/logs fixes, stream_relay hardening, and tools scripts."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import websockets
from fastapi.testclient import TestClient

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.db.connection import transaction
from fly_trader.ui import hub, runtime, security, server, state
from fly_trader.ui.api import brain, hl_v2, inspector, logs, meta, notifications, overview, processes, rh, safety

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scope(kind="http", method="GET", scheme="http", path="/api/meta", client=("127.0.0.1", 50000), **headers):
    return {
        "type": kind,
        "method": method,
        "scheme": scheme,
        "path": path,
        "client": client,
        "headers": [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()],
    }


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def audit_console(monkeypatch):
    """Console TestClient with a fake hosting supervisor."""
    class FakeSup:
        def __init__(self):
            self.pid = os.getpid()
            self.alive_set: set[str] = set()
            self.calls: list[tuple] = []
            self.workers = ("runner", "pumpstream", "replay", "discover", "train", "hl_engine")

        def alive(self, name):
            return name in self.alive_set

        def status(self):
            return {n: {"alive": n in self.alive_set, "stopping": False, "started_at": None, "stopped_at": None, "error": None}
                    for n in self.workers}

        def external(self):
            return {}

        def start(self, name, started_by="console"):
            self.calls.append(("start", name, started_by))
            self.alive_set.add(name)
            return True

        def request_stop(self, name, by="console"):
            self.calls.append(("request_stop", name))
            self.alive_set.discard(name)
            return True

        def log_tail(self, name, n=60):
            return ""

    sup = FakeSup()
    monkeypatch.setattr(runtime, "sup", lambda: sup)
    hosted = runtime.HOSTS_WORKERS
    app = server.create_app(hosts_workers=True)
    try:
        with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as c:
            c.sup = sup
            yield c
    finally:
        runtime.HOSTS_WORKERS = hosted


# ---------------------------------------------------------------- C-01 / H-13 / Security
def test_remote_restricted_action_allowlist_and_meta(audit_console, monkeypatch):
    monkeypatch.setenv("CONSOLE_ALLOWED_HOSTS", "fly-remote.local")
    monkeypatch.setattr(config, "CONSOLE_TRUST_PROXY", False)

    # Loopback HTTP: unrestricted
    assert not security.is_remote_restricted(_scope(host="127.0.0.1:8501", scheme="http"))
    assert not security.is_remote_restricted(_scope(host="localhost:8501", scheme="http", x_forwarded_proto="https"))
    m_local = audit_console.get("/api/meta").json()
    assert m_local["remote_restricted"] is False
    assert "safety.entries" in m_local["allowed_actions"]
    assert "processes.start" in m_local["allowed_actions"]

    # Non-loopback TCP peer is ALWAYS remote-restricted, even with Host: 127.0.0.1:8501
    assert security.is_remote_restricted(_scope(host="127.0.0.1:8501", scheme="http", client=("203.0.113.42", 12345)))
    assert security.refusal(_scope(method="POST", scheme="http", path="/api/action/safety.entries",
                                   host="127.0.0.1:8501", client=("203.0.113.42", 12345), x_fly_console="1")) is not None

    # Direct HTTPS: restricted
    assert security.is_remote_restricted(_scope(host="127.0.0.1:8501", scheme="https"))
    assert security.refusal(_scope(method="POST", scheme="https", path="/api/action/safety.entries",
                                   host="localhost:8501", x_fly_console="1")) is not None
    assert security.refusal(_scope(method="POST", scheme="https", path="/api/action/processes.start",
                                   host="localhost:8501", x_fly_console="1")) is None

    # Non-loopback host: restricted
    r_meta = audit_console.get("/api/meta", headers={"Host": "fly-remote.local:8501"})
    assert r_meta.status_code == 200
    assert r_meta.json()["remote_restricted"] is True
    assert set(r_meta.json()["allowed_actions"]) == {"processes.start", "processes.stop", "safety.withdraw"}

    # Disallowed action rejected with 403 over remote host
    r_bad = audit_console.post(
        "/api/action/safety.entries",
        json={"chain": "sol", "paused": True},
        headers={"Host": "fly-remote.local:8501", "X-Fly-Console": "1"},
    )
    assert r_bad.status_code == 403

    # Allowed action passes remote allowlist (observer/business logic runs)
    r_ok = audit_console.post(
        "/api/action/processes.start",
        json={"name": "replay"},
        headers={"Host": "fly-remote.local:8501", "X-Fly-Console": "1"},
    )
    assert r_ok.status_code == 200

    # Trusted proxy x-forwarded-proto: https marks restricted
    monkeypatch.setattr(config, "CONSOLE_TRUST_PROXY", True)
    assert security.is_remote_restricted(_scope(host="127.0.0.1:8501", scheme="http", x_forwarded_proto="https"))
    r_proxy = audit_console.get("/api/meta", headers={"X-Forwarded-Proto": "https"})
    assert r_proxy.json()["remote_restricted"] is True
    assert set(r_proxy.json()["allowed_actions"]) == {"processes.start", "processes.stop", "safety.withdraw"}


def test_scheme_aware_same_origin_and_ws_sec_fetch_site(monkeypatch):
    monkeypatch.setattr(config, "CONSOLE_TRUST_PROXY", False)
    assert security.same_origin("http://localhost:8501", "localhost:8501", scheme="http") is True
    assert security.same_origin("https://localhost:8501", "localhost:8501", scheme="http") is False
    assert security.same_origin("https://localhost:8501", "localhost:8501", scheme="https") is True
    assert security.same_origin("https://localhost:8501", "localhost:8501", scheme="wss") is True
    assert security.same_origin("http://localhost:8501", "localhost:8501", scheme="ws") is True
    assert security.same_origin("https://user:pass@localhost:8501", "localhost:8501", scheme="https") is False

    # WS rejects cross-site Sec-Fetch-Site and scheme mismatch
    assert security.refusal(_scope("websocket", scheme="ws", host="localhost:8501",
                                   origin="http://localhost:8501", sec_fetch_site="cross-site")) is not None
    assert security.refusal(_scope("websocket", scheme="ws", host="localhost:8501",
                                   origin="https://localhost:8501")) is not None
    assert security.refusal(_scope("websocket", scheme="ws", host="localhost:8501",
                                   origin="http://localhost:8501", sec_fetch_site="same-origin")) is None


def test_security_headers_and_body_params_limits(audit_console):
    for resp in (
        audit_console.get("/api/meta"),
        audit_console.get("/api/meta", headers={"Host": "evil.example"}),
        audit_console.get("/"),
    ):
        assert resp.headers["x-frame-options"] == "DENY"
        assert resp.headers["content-security-policy"] == "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["referrer-policy"] == "no-referrer"

    # Built console CSS must statically bundle ApexCharts + Highcharts rules so strict style-src 'self' never strips chart layout
    css_files = list((server.CONSOLE_DIR / "assets").glob("index-*.css"))
    assert css_files, "console CSS bundle missing"
    css_text = css_files[0].read_text(encoding="utf-8")
    for selector in (
        ".apexcharts-canvas",
        ".apexcharts-tooltip",
        ".apexcharts-tooltip-marker",
        ".apexcharts-legend",
        ".apexcharts-legend-series",
        "--highcharts-neutral-color-80",
    ):
        assert selector in css_text, f"missing static chart CSS rule {selector!r} under strict CSP"

    # Oversized POST body rejected with 413
    big = json.dumps({"pad": "x" * (server.MAX_BODY_BYTES + 100)}).encode()
    r_big = audit_console.post("/api/action/processes.start", content=big, headers={"X-Fly-Console": "1", "Content-Type": "application/json"})
    assert r_big.status_code == 413

    # Oversized /api/topic params rejected with 413
    r_p = audit_console.get("/api/topic/meta", params={"params": json.dumps({"pad": "a" * (hub.MAX_PARAMS_BYTES + 50)})})
    assert r_p.status_code == 413


def test_hub_has_control_executor_limits_and_non_dict_ws_guard(audit_console, monkeypatch):
    app_hub = audit_console.app.state.hub
    assert app_hub.control_executor._max_workers == 4
    assert hub.MAX_WS_CLIENTS == 32
    assert hub.MAX_SUBS_PER_CLIENT == 64
    assert hub.MAX_POLLERS == 256
    assert hub.MAX_PARAMS_BYTES == 4096

    # Non-dict JSON frames must not crash the WS handler
    with audit_console.websocket_connect("ws://localhost/ws", headers={"origin": "http://localhost"}) as ws:
        ws.send_text('"just a string"')
        ws.send_text("[1, 2, 3]")
        ws.send_text("123")
        ws.send_json({"op": "ping"})
        assert ws.receive_json() == {"op": "pong"}

        # Params > MAX_PARAMS_BYTES rejected
        ws.send_json({"op": "sub", "id": "big", "topic": "meta", "params": {"p": "x" * 5000}})
        err = ws.receive_json()
        assert err["op"] == "error" and "too large" in err["error"]

    # Control executor is distinct from read executor: saturated read executor cannot block POST /api/action
    release = threading.Event()
    started = threading.Event()
    hub.TOPICS["t.block"] = hub.Topic("t.block", lambda p: (started.set(), release.wait(5))[1], 60.0)
    hub.ACTIONS["t.fast_ctl"] = hub.Action("t.fast_ctl", lambda b: {"message": "ok"})
    try:
        futs = [app_hub.executor.submit(lambda: release.wait(5)) for _ in range(app_hub.executor._max_workers)]
        r = audit_console.post("/api/action/t.fast_ctl", json={}, headers={"X-Fly-Console": "1"})
        assert r.status_code == 200 and r.json()["message"] == "ok"
        release.set()
        for f in futs:
            f.result(timeout=5)
    finally:
        release.set()
        hub.TOPICS.pop("t.block", None)
        hub.ACTIONS.pop("t.fast_ctl", None)


def test_overview_sell_now_deduplicates_inflight(audit_console, monkeypatch):
    from fly_trader.agent import live_first
    entered = threading.Event()
    release = threading.Event()
    calls = []

    monkeypatch.setattr(overview, "q1", lambda sql, params=(): {"mint": "Mint111111111111111111111111", "status": "open"})
    monkeypatch.setattr(overview, "labels", lambda mints: {m: "TOK" for m in mints})

    def slow_sell(chain, pid):
        calls.append((chain, pid))
        entered.set()
        release.wait(5)
        return {"booked": True, "realized": 0.1, "cost": 1.0, "error": None}

    monkeypatch.setattr(live_first, "sell_now", slow_sell)
    res1 = {}
    t = threading.Thread(target=lambda: res1.update(out=overview.sell_now({"chain": "sol", "position_id": 42})))
    t.start()
    assert entered.wait(5)
    dup = overview.sell_now({"chain": "sol", "position_id": 42})
    assert dup["in_flight"] is True and dup["booked"] is False
    assert calls == [("sol", 42)]
    release.set()
    t.join(5)
    assert res1["out"]["booked"] is True


# ---------------------------------------------------------------- H-05 / H-12 / API fixes
def test_processes_restart_safety_and_force_unsafe_rules(audit_console, monkeypatch):
    assert "kalshi_runner" in processes.ENGINES
    audit_console.sup.alive_set.add("runner")
    unsafe = {
        "safe": False,
        "all_safe": False,
        "unknown_state": False,
        "window_min": 60,
        "workers": ["runner"],
        "unsafe_live": [{"id": 1, "chain": "sol", "minutes_to_exit": 12.0}],
        "in_flight": [],
        "paper_within_window": [],
        "error": None,
    }
    monkeypatch.setattr(processes, "positions_near_exit", lambda workers=None: unsafe)

    # Read-only topic exposes check
    t_res = audit_console.get("/api/topic/processes.restart_safety")
    assert t_res.status_code == 200 and t_res.json()["safe"] is False

    # stop refuses with 409 and unsafe list
    r = audit_console.post("/api/action/processes.stop", json={"name": "runner"}, headers={"X-Fly-Console": "1"})
    assert r.status_code == 409 and r.json()["unsafe_live"] == unsafe["unsafe_live"]

    # restart_console refuses with 409
    r_rc = audit_console.post("/api/action/processes.restart_console", json={}, headers={"X-Fly-Console": "1"})
    assert r_rc.status_code == 409 and r_rc.json()["unsafe_live"] == unsafe["unsafe_live"]

    # remote-restricted force_unsafe rejected with 403
    monkeypatch.setenv("CONSOLE_ALLOWED_HOSTS", "fly-remote.local")
    r_rem = audit_console.post(
        "/api/action/processes.stop",
        json={"name": "runner", "force_unsafe": True},
        headers={"Host": "fly-remote.local:8501", "X-Fly-Console": "1"},
    )
    assert r_rem.status_code == 403

    # loopback force_unsafe succeeds
    r_force = audit_console.post(
        "/api/action/processes.stop",
        json={"name": "runner", "force_unsafe": True},
        headers={"X-Fly-Console": "1"},
    )
    assert r_force.status_code == 200


def test_hl_v2_engine_lock_flatten_reconcile_and_train_guards(audit_console, monkeypatch):
    assert state.ENGINE_LOCKS["hl_engine"] == ("hl.engine", "HL_ENGINE_LOCK_KEY")
    monkeypatch.setattr(config, "HL_ENABLED", True)
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", False)
    monkeypatch.setattr(hl_v2, "hl_enabled", lambda: True)

    # hl.train rejects bool / non-positive holdout_days with 400
    for bad in (True, False, 0, -5, "30", 10.5):
        r = audit_console.post("/api/action/hl.train", json={"holdout_days": bad}, headers={"X-Fly-Console": "1"})
        assert r.status_code == 400, bad

    # hl.backfill rejects bool / invalid days and mode
    assert audit_console.post("/api/action/hl.backfill", json={"days": True}, headers={"X-Fly-Console": "1"}).status_code == 400
    assert audit_console.post("/api/action/hl.backfill", json={"mode": "bogus"}, headers={"X-Fly-Console": "1"}).status_code == 400

    # hl.flatten refuses to construct a second HyperliquidV2Engine while hl_engine is alive, and queues hl_flatten_request
    from fly_trader.hl import engine as hl_eng_mod
    monkeypatch.setattr(hl_eng_mod, "HyperliquidV2Engine", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not instantiate")))
    audit_console.sup.alive_set.add("hl_engine")
    with transaction() as conn:
        saved_req = conn.execute("SELECT value FROM ui_settings WHERE key = 'hl_flatten_request'").fetchone()
    try:
        r = audit_console.post("/api/action/hl.flatten", json={"book": "shadow_hl_v2"}, headers={"X-Fly-Console": "1"})
        assert r.status_code == 409 and r.json()["queued"] is True
        with transaction() as conn:
            row = conn.execute("SELECT value FROM ui_settings WHERE key = 'hl_flatten_request'").fetchone()
            assert row is not None
    finally:
        with transaction() as conn:
            if saved_req is None:
                conn.execute("DELETE FROM ui_settings WHERE key = 'hl_flatten_request'")
            else:
                conn.execute("INSERT INTO ui_settings (key, value) VALUES ('hl_flatten_request', %s::jsonb) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (json.dumps(saved_req["value"]),))

    # hl.reconcile is read-only when HL_LIVE_ENABLED=False
    from fly_trader.hl import reconciler as hl_rec, venue as hl_venue
    monkeypatch.setattr(hl_rec, "reconcile_live_account", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not mutate in shadow")))
    fake_acct = SimpleNamespace(wallet="0x1111", equity_usd=100.0, positions={}, open_orders=[])
    monkeypatch.setattr(hl_venue, "sync_venue_state", lambda fetch_l2=False: SimpleNamespace(account=fake_acct))
    monkeypatch.setattr(hl_v2, "q", lambda sql, params=(): [])
    monkeypatch.setattr(hl_v2, "q1", lambda sql, params=(): {"equity_usd": 100.0})
    r_rec = audit_console.post("/api/action/hl.reconcile", json={}, headers={"X-Fly-Console": "1"})
    assert r_rec.status_code == 200 and r_rec.json()["read_only"] is True


def test_safety_rails_no_insert_and_wd_used_persists_across_memory_clear(audit_console, monkeypatch):
    from fly_trader.ops import wallets
    monkeypatch.setattr(config, "ELY_ENABLED", True)
    with transaction() as conn:
        had_c4 = conn.execute("SELECT * FROM circuit_state WHERE id = %s", (rails.ELY_CIRCUIT,)).fetchone()
        conn.execute("DELETE FROM circuit_state WHERE id = %s", (rails.ELY_CIRCUIT,))
    try:
        r = audit_console.get("/api/topic/safety.rails")
        assert r.status_code == 200
        with transaction() as conn:
            assert conn.execute("SELECT 1 FROM circuit_state WHERE id = %s", (rails.ELY_CIRCUIT,)).fetchone() is None
    finally:
        if had_c4:
            with transaction() as conn:
                conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (rails.ELY_CIRCUIT,))

    # Persistent _WD_USED across restarts (simulated by clearing in-memory _WD_USED)
    dest = "So11111111111111111111111111111111111111112"
    opening = f"audit-wd-{int(time.time() * 1000)}"
    monkeypatch.setattr(wallets, "destinations", lambda c: [dest])
    monkeypatch.setattr(wallets, "withdraw_blockers", lambda c: [])
    monkeypatch.setattr(wallets, "limits", lambda c, to: {"max": 10**9, "fee": 5000, "keep": 0, "n_open": 0})
    monkeypatch.setattr(wallets, "plan", lambda c, lim, amt: (int((amt or 0.1) * 10**9), None))
    monkeypatch.setattr(wallets, "withdraw", lambda c, amt, to: {"status": "confirmed", "tx": "tx1", "amount": amt, "to": to})
    with transaction() as conn:
        saved_wd = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (safety._WD_USED_KEY,)).fetchone()
    try:
        r1 = safety.withdraw({"chain": "sol", "to": dest, "amount": 0.1, "opening": opening})
        assert r1["result"]["status"] == "confirmed"
        safety._WD_USED.clear()
        with pytest.raises(hub.ActionError, match="already sent"):
            safety.withdraw({"chain": "sol", "to": dest, "amount": 0.1, "opening": opening})
    finally:
        safety._WD_USED.clear()
        with transaction() as conn:
            if saved_wd is None:
                conn.execute("DELETE FROM ui_settings WHERE key = %s", (safety._WD_USED_KEY,))
            else:
                conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s::jsonb) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (safety._WD_USED_KEY, json.dumps(saved_wd["value"])))


def test_logs_maintenance_paths_notifications_brain_and_scrubbing(audit_console, tmp_path, monkeypatch):
    # Relative dir / archive_dir (no absolute host paths)
    assert "/" not in audit_console.get("/api/topic/logs.files").json()["dir"]
    assert "/" not in audit_console.get("/api/topic/safety.maintenance").json()["archive_dir"]

    # notifications: circuit 5 + None ts
    assert notifications.CIRCUIT[5] == "Hyperliquid"
    monkeypatch.setattr(notifications, "q", lambda sql, params=(): (
        [{"id": 1, "ts": None, "level": "warning", "source": "s", "message": "m"}] if "FROM events " in sql else
        [{"id": 2, "ts": datetime.now(timezone.utc), "kind": "paused", "detail": {"circuit": 5}}] if "FROM circuit_events " in sql else []
    ))
    monkeypatch.setattr(notifications, "kalshi_enabled", lambda: False)
    n_res = notifications.recent({})
    assert any("Hyperliquid" in it["text"] for it in n_res["items"])

    # brain: X-Connectome sanitized, index >= meta["n"] -> 404, _DAYS capped at 4, BRAIN_DIR traversal blocked
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    monkeypatch.setattr(brain, "geometry", lambda: {"n": 4, "connectome_file": "c.npz", "connectome_sha256": "abc"})
    monkeypatch.setattr(brain, "geometry_full", lambda: {"n": 8, "connectome_file": "c.npz", "connectome_sha256": "abc", "flies": {"kalshi": {"n": 4}}})
    d_act = tmp_path / "activity"
    d_act.mkdir()
    monkeypatch.setattr(brain, "_dirs", lambda fly: (d_act, tmp_path / "plastic"))
    from fly_trader.brain import activity
    brain.minutes.cache_clear()
    brain.activity_at.cache_clear()
    activity.write(d_act, 1_760_000_000, np.array([1, 2, 3, 4], dtype=np.int8), n_rows=10, n_cand=2, connectome="c.npz\r\nBad: hdr!")
    stamp = activity.stamp(1_760_000_000)
    r_act = audit_console.get(f"/api/brain/activity/memecoin/{stamp}")
    assert r_act.status_code == 200
    assert r_act.headers["x-connectome"] == "c.npzBadhdr"
    assert audit_console.get("/api/brain/neuron/memecoin/4").status_code == 404

    # LRU cap of 4
    brain._DAYS.clear()
    for i in range(6):
        sub = tmp_path / f"d{i}"
        sub.mkdir()
        brain.day(sub)
    assert len(brain._DAYS) == 4
    assert str((tmp_path / "d0").resolve()) not in brain._DAYS


# ---------------------------------------------------------------- M-20 stream_relay
def test_stream_relay_hardening(tmp_path, monkeypatch):
    relay = _load_module("audit_relay_mod", "stream_relay/relay.py")

    # Reject short token
    monkeypatch.setattr(relay, "TOKEN", "short-token")
    monkeypatch.setattr(relay, "ALLOW_PLAIN", True)
    monkeypatch.setattr(relay, "HOST", "127.0.0.1")
    with pytest.raises(SystemExit, match="32"):
        asyncio.run(relay.main(stop=asyncio.Event(), port=_free_port(), upstream=False))

    # Reject ALLOW_PLAIN on non-loopback host
    monkeypatch.setattr(relay, "TOKEN", "t" * 40)
    monkeypatch.setattr(relay, "HOST", "0.0.0.0")
    with pytest.raises(SystemExit, match="loopback"):
        asyncio.run(relay.main(stop=asyncio.Event(), port=_free_port(), upstream=False))

    # Refuse ws:// upstream when ALLOW_PLAIN is False
    monkeypatch.setattr(relay, "ALLOW_PLAIN", False)
    monkeypatch.setattr(relay, "UPSTREAM", "ws://127.0.0.1:9999")
    with pytest.raises(ValueError, match="wss://"):
        asyncio.run(relay.Relay().upstream(asyncio.Event()))

    # Reject bool/NaN/out-of-range timestamps
    assert relay._valid_ts_ms(True) is None
    assert relay._valid_ts_ms(float("nan")) is None
    assert relay._valid_ts_ms(123.0) is None
    assert relay._valid_ts_ms(1_800_000_000_000) == 1_800_000_000_000.0

    # Compressed tap size cap and calendar.timegm prune
    tap = relay.TransferTap(str(tmp_path), max_mb=0.0002, start=False, keep_days=14)
    tap.note("Gpump")
    now_ms = int(time.time() * 1000)
    for k in range(10):
        tap.write({"action": "transfer", "timestamp": now_ms, "transfers": [{"mint": "Gpump", "amount": k, "from": "a" * 20, "to": "b" * 20}]})
    tap.close()
    assert tap.stats["tap_written"] >= 1 and tap.stats["tap_dropped"] >= 1
    assert tap.stats["tap_bytes_today"] <= 200

    # Unauthenticated /health hides internals; authenticated returns full health
    port = _free_port()
    monkeypatch.setattr(relay, "HOST", "127.0.0.1")
    monkeypatch.setattr(relay, "ALLOW_PLAIN", True)
    monkeypatch.setattr(relay, "TOKEN", "a" * 40)

    async def scenario():
        stop = asyncio.Event()
        r = relay.Relay(size=16)
        r.connected = True
        now_m = time.monotonic()
        r.last_upstream = now_m
        r.last_trade_event_ts = now_m
        srv = asyncio.create_task(relay.main(stop=stop, relay=r, port=port, upstream=False))
        await asyncio.sleep(0.25)
        try:
            pub = await asyncio.to_thread(httpx.get, f"http://127.0.0.1:{port}/health", timeout=5)
            priv = await asyncio.to_thread(
                httpx.get, f"http://127.0.0.1:{port}/health",
                headers={"Authorization": f"Bearer {'a' * 40}"}, timeout=5,
            )
            return pub.json(), priv.json()
        finally:
            stop.set()
            await asyncio.wait_for(srv, 5)

    pub_h, priv_h = asyncio.run(scenario())
    assert pub_h == {"ok": True}
    assert "forwarded" in priv_h and "next_seq" in priv_h


# ---------------------------------------------------------------- M-21 tools & scripts
def test_tools_and_scripts_hardening(tmp_path):
    # ipv6_forward port validation
    fwd = _load_module("audit_ipv6_fwd", "tools/ipv6_forward.py")
    assert fwd.parse_ports(["8899", "8900"]) == [8899, 8900]
    for bad in ([], ["0"], ["65536"], ["abc"]):
        with pytest.raises(ValueError):
            fwd.parse_ports(bad)

    # make_seed SQL literal rejects NUL
    mk = _load_module("audit_make_seed", "tools/make_seed.py")
    with pytest.raises(ValueError, match="NUL"):
        mk._lit("hello\x00world")
    assert mk._lit("it's") == "'it''s'"

    # vendor_kalshi no longer hardcodes local home paths
    vk_src = (ROOT / "tools" / "vendor_kalshi.py").read_text()
    assert not re.search(r"/(?:Users|home)/", vk_src)

    # kalshi_*.sh stripped dead code
    for name in ("kalshi_fly_after_selector.sh", "kalshi_selector_run.sh", "kalshi_selector_when_room.sh"):
        lines = [l for l in (ROOT / "tools" / name).read_text().splitlines() if l.strip()]
        assert lines[-1] == "exit 1" and len(lines) <= 5

    # restart_console.sh / pull_transfers.sh syntax checks
    assert subprocess.run(["bash", "-n", str(ROOT / "tools" / "restart_console.sh")]).returncode == 0
    assert subprocess.run(["sh", "-n", str(ROOT / "stream_relay" / "pull_transfers.sh")]).returncode == 0

    # pull_transfers.sh rejects leading '-'
    rp = subprocess.run(["sh", str(ROOT / "stream_relay" / "pull_transfers.sh")], env={**os.environ, "RELAY_SSH": "-oProxyCommand=evil"}, capture_output=True, text=True)
    assert rp.returncode == 2

    # restart_console.sh rejects missing/invalid --port
    assert subprocess.run(["bash", str(ROOT / "tools" / "restart_console.sh"), "--port"], capture_output=True).returncode == 2
    assert subprocess.run(["bash", str(ROOT / "tools" / "restart_console.sh"), "--port", "99999"], capture_output=True).returncode == 2

    # systemd unit hardening
    relay_unit = (ROOT / "stream_relay" / "fly-stream-relay.service").read_text()
    assert "StateDirectoryMode=0700" in relay_unit and "UMask=0077" in relay_unit
    train_unit = (ROOT / "deploy" / "fly-trader-train.service").read_text()
    for directive in ("NoNewPrivileges=true", "PrivateTmp=true", "UMask=0077"):
        assert directive in train_unit
