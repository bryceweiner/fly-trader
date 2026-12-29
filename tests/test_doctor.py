"""Tests for fly_trader.ops.doctor (synthetic fixtures only)."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fly_trader.ops import autoupdate, doctor


class _FakeDesc:
    def __init__(self, name: str):
        self.name = name


class _FakeCursor:
    def __init__(self, rows: list[dict]):
        self._rows = rows
        self.description = [_FakeDesc(k) for k in (rows[0].keys() if rows else ())]

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    def __init__(self, tables: set[str], positions: list[dict] | None = None, hl_positions: list[dict] | None = None, counts: dict[str, int] | None = None):
        self.tables = tables
        self.positions = positions or []
        self.hl_positions = hl_positions or []
        self.counts = counts or {}

    def execute(self, sql: str, params=None):
        s = sql.strip().lower()
        if "to_regclass" in s:
            tbl = params[0].split(".")[-1]
            return _FakeCursor([{"r": tbl if tbl in self.tables else None}])
        if "from positions" in s:
            return _FakeCursor(self.positions)
        if "from hl_positions" in s:
            return _FakeCursor(self.hl_positions)
        if "information_schema.tables" in s:
            if params:
                return _FakeCursor([{"ok": 1}] if params[0] in self.tables else [])
            return _FakeCursor([{"n": len(self.tables)}])
        if "from processes" in s:
            return _FakeCursor([{"n": self.counts.get("workers", 3)}])
        if "from brain_snapshots" in s:
            return _FakeCursor([{"n": self.counts.get("snapshots", 2)}])
        for tbl in ("orders", "wallet_events", "ata_closes", "rh_intents", "rh_txs", "ely_intents", "ely_txs", "hl_order_intents"):
            if f"from {tbl}" in s:
                return _FakeCursor([{"n": self.counts.get(tbl, 0)}])
        raise AssertionError(f"unexpected SQL: {sql}")


def test_scrub_secrets_removes_keys_tokens_hex_and_url_passwords():
    fake_api = "supersecretapikey123456"
    fake_hex = "0x" + "ab" * 32
    fake_b58 = "5" * 88
    raw = (
        f"url=https://user:pass999@host.example/db "
        f"https://mainnet.helius-rpc.com/?api-key={fake_api} "
        f"Authorization: Bearer tok_xyz987654321 "
        f"x-api-key: {fake_api} "
        f"priv={fake_hex} b58={fake_b58}"
    )
    out = doctor.scrub_secrets(raw, {"HELIUS_API_KEY": fake_api, "JUPITER_API_KEY": "jup_secret_987654"})
    assert fake_api not in out
    assert fake_hex not in out
    assert fake_b58 not in out
    assert "pass999" not in out
    assert "tok_xyz987654321" not in out


def test_parse_env_file_flags_crlf_mode_inline_comment_and_empty_wallet(tmp_path):
    p = tmp_path / ".env"
    p.write_bytes(b"HELIUS_API_KEY=demo_helius_123456 # trailing comment\r\nBOT_PRIVATE_KEY=\r\nLIVE_ENABLED=1\r\n")
    if os.name == "posix":
        os.chmod(p, 0o644)
    vals, warns, meta = doctor.parse_env_file(p)
    assert meta["crlf"] is True
    assert "BOT_PRIVATE_KEY" in meta["empty_wallet_keys"]
    assert "HELIUS_API_KEY" in meta["inline_comment_keys"]
    assert vals["LIVE_ENABLED"] == "1"
    joined = " | ".join(warns)
    assert "CRLF" in joined
    assert "BOT_PRIVATE_KEY" in joined
    assert "inline" in joined
    if os.name == "posix":
        assert "0600" in joined


def test_effective_modes_live_when_funded_vs_paper_only():
    modes = doctor.effective_modes({
        "HELIUS_API_KEY": "h_key_123456",
        "JUPITER_API_KEY": "j_key_123456",
        "LIVE_ENABLED": "1",
        "LIVE_WITHOUT_HANDOVER": "1",
        "BOT_PRIVATE_KEY": "synthetic_present",
    })
    assert modes["sol"]["mode"] == "live_when_funded"
    assert modes["rh"]["mode"] == "disabled"
    assert modes["ely"]["mode"] == "disabled"

    no_key = doctor.effective_modes({"HELIUS_API_KEY": "h_key_123456", "JUPITER_API_KEY": "j_key_123456"})
    assert no_key["sol"]["mode"] == "paper_until_configured"
    assert "BOT_PRIVATE_KEY" in no_key["sol"]["missing"]

    paper = doctor.effective_modes({"LIVE_ENABLED": "0", "RH_ENABLED": "1", "RH_LIVE_ENABLED": "0"})
    assert paper["sol"]["mode"] == "paper_only"
    assert paper["rh"]["mode"] == "paper_only"


def test_restart_safety_detects_live_window_unknown_overdue_and_inflight():
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    tables = {"positions", "decisions", "hl_positions", "orders", "rh_intents", "ely_txs", "hl_order_intents"}
    positions = [
        {"id": 1, "book": "live", "mint": "SYNTH_MINT_1", "opened_at": now - timedelta(minutes=200), "hold_s": 14400.0, "decision_hold_s": None},      # 40m left -> UNSAFE
        {"id": 2, "book": "live_rh", "mint": "SYNTH_RH_1", "opened_at": now - timedelta(minutes=30), "hold_s": None, "decision_hold_s": "not-a-num"},    # unknown -> UNSAFE
        {"id": 3, "book": "live_ely", "mint": "SYNTH_ELY_1", "opened_at": now - timedelta(minutes=300), "hold_s": 14400.0, "decision_hold_s": None},     # overdue -> UNSAFE
        {"id": 4, "book": "live", "mint": "SYNTH_MINT_SAFE", "opened_at": now - timedelta(minutes=10), "hold_s": 14400.0, "decision_hold_s": None},      # 230m left -> SAFE
        {"id": 5, "book": "paper_fly", "mint": "SYNTH_PAPER_1", "opened_at": now - timedelta(minutes=220), "hold_s": 14400.0, "decision_hold_s": None},  # paper 20m left
    ]
    hl_positions = [
        {"id": 10, "book": "live_hl_v2", "asset": "BTC", "opened_at": now - timedelta(hours=1), "due_at": None},  # unknown due_at -> UNSAFE
    ]
    conn = _FakeConn(tables, positions=positions, hl_positions=hl_positions, counts={"orders": 1, "rh_intents": 2, "ely_txs": 1, "hl_order_intents": 1})
    res = doctor.check_restart_safety(window_min=60, conn=conn, now=now)
    assert res["safe"] is False
    assert res["all_safe"] is False
    assert res["safe_live_open"] == 1
    assert len(res["unsafe_live"]) == 4
    reasons = {r["id"]: r["reason"] for r in res["unsafe_live"]}
    assert reasons == {1: "exit_within_window", 2: "unknown_exit_time", 3: "overdue", 10: "unknown_exit_time"}
    assert len(res["paper_within_window"]) == 1
    assert {x["kind"] for x in res["in_flight"]} == {"sol_live_orders", "rh_open_intents", "ely_pending_txs", "hl_open_intents"}


def test_restart_safety_all_safe_and_db_error_fail_closed():
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    conn = _FakeConn(
        {"positions", "decisions"},
        positions=[{"id": 1, "book": "live", "mint": "M", "opened_at": now, "hold_s": 7200.0, "decision_hold_s": None}],
    )
    res = doctor.check_restart_safety(window_min=60, conn=conn, now=now)
    assert res["safe"] is True and res["all_safe"] is True and res["safe_live_open"] == 1

    class _BoomConn:
        def execute(self, *a, **k):
            raise RuntimeError("db down password=secretvalue123")

    fail = doctor.check_restart_safety(window_min=60, conn=_BoomConn(), now=now)
    assert fail["safe"] is False and fail["unknown_state"] is True
    assert "secretvalue123" not in (fail["error"] or "")


def test_probe_providers_and_run_doctor_offline(tmp_path, monkeypatch):
    # Fake repo layout
    env_p = tmp_path / ".env"
    env_p.write_text("HELIUS_API_KEY=demo_helius_secret_123\nJUPITER_API_KEY=demo_jup_secret_456\n", encoding="utf-8")
    os.chmod(env_p, 0o600)
    (tmp_path / "release").mkdir()
    (tmp_path / "release" / "allowed_signers").write_text('bryce namespaces="fly-trader-release" ssh-ed25519 AAAA\n')
    (tmp_path / "seed").mkdir()
    (tmp_path / "seed" / "release_seed.json").write_text("{}")
    ws_dir = tmp_path / "models" / "wallet_skill"
    ws_dir.mkdir(parents=True)
    blob = b"parquet-bytes"
    (ws_dir / "TABLE").write_text("t.parquet\n")
    (ws_dir / "TABLE.sha256").write_text(hashlib.sha256(blob).hexdigest() + "\n")
    data_ws = tmp_path / "data" / "corpus" / "wallet_skill"
    data_ws.mkdir(parents=True)
    (data_ws / "t.parquet").write_bytes(blob)
    monkeypatch.setattr(doctor.config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(autoupdate, "IMAGE_INFRA_FILE", tmp_path / "no-img-digest")

    conn = _FakeConn({"positions", "decisions", "processes", "brain_snapshots"})
    rep = doctor.run_doctor(env_file=env_p, offline=True, root=tmp_path, conn=conn)
    assert rep["ok"] is True
    assert "demo_helius_secret_123" not in json.dumps(rep)
    assert "demo_jup_secret_456" not in json.dumps(rep)
    txt = doctor.format_report(rep)
    assert "fly-trader doctor" in txt
    assert "demo_helius_secret_123" not in txt

    # Probe mocking (never echoes keys)
    def fake_http(url, method="GET", headers=None, body=None, timeout_s=10.0):
        if "helius" in url:
            return 200, {"result": "ok"}, None
        if "jup.ag" in url:
            return 401, None, "HTTP 401"
        if "hypersync" in url:
            return 200, {"height": 123}, None
        if "alchemy" in url:
            return 200, {"result": hex(4663)}, None
        if "montra" in url:
            return 200, {"result": hex(1)}, None  # wrong chain id!
        return 200, {"result": "ok"}, None

    monkeypatch.setattr(doctor, "_http_json", fake_http)
    probed = {i["name"]: i for i in doctor.probe_providers({
        "HELIUS_API_KEY": "helius_key_123456",
        "JUPITER_API_KEY": "jup_key_123456",
        "ENVIO_API_TOKEN": "envio_tok_123456",
        "ALCHEMY_API_KEY": "alch_key_123456",
        "RH_ENABLED": "1",
        "ELY_ENABLED": "1",
    })}
    assert probed["probe:helius"]["status"] == "ok"
    assert probed["probe:jupiter"]["status"] == "error"
    assert probed["probe:envio"]["status"] == "ok"
    assert probed["probe:alchemy_rh"]["status"] == "ok"
    assert probed["probe:ely_rpc"]["status"] == "error"
    assert "mismatch" in probed["probe:ely_rpc"]["message"]


def test_live_money_status_requires_zero_open_live_and_zero_inflight_and_fails_closed():
    class _GroupConn:
        def __init__(self, tables: set[str], pos_rows: list[dict] | None = None, hl_rows: list[dict] | None = None, counts: dict[str, int] | None = None):
            self.tables = tables
            self.pos_rows = pos_rows or []
            self.hl_rows = hl_rows or []
            self.counts = counts or {}

        def execute(self, sql: str, params=None):
            s = sql.strip().lower()
            if "to_regclass" in s:
                tbl = params[0].split(".")[-1]
                return _FakeCursor([{"r": tbl if tbl in self.tables else None}])
            if "from positions" in s:
                assert "group by book" in s
                live_set = set(params[0])
                grouped: dict[str, int] = {}
                for r in self.pos_rows:
                    if r["book"] in live_set:
                        grouped[r["book"]] = grouped.get(r["book"], 0) + 1
                return _FakeCursor([{"book": b, "n": n} for b, n in grouped.items()])
            if "from hl_positions" in s:
                assert "group by book" in s
                live_set = set(params[0])
                grouped = {}
                for r in self.hl_rows:
                    if r["book"] in live_set:
                        grouped[r["book"]] = grouped.get(r["book"], 0) + 1
                return _FakeCursor([{"book": b, "n": n} for b, n in grouped.items()])
            for tbl in ("orders", "wallet_events", "ata_closes", "rh_intents", "rh_txs", "ely_intents", "ely_txs", "hl_order_intents"):
                if f"from {tbl}" in s:
                    return _FakeCursor([{"n": self.counts.get(tbl, 0)}])
            raise AssertionError(f"unexpected SQL: {sql}")

    tables = {"positions", "hl_positions", "orders", "rh_intents", "ely_txs", "hl_order_intents"}

    # Paper-only open positions do NOT block auto-replay.
    flat = doctor.live_money_status(conn=_GroupConn(tables, pos_rows=[{"book": "paper_fly"}, {"book": "paper_selector"}], hl_rows=[{"book": "shadow_hl_v2"}]))
    assert flat["flat"] is True and flat["open_live"] == 0 and flat["unknown_state"] is False

    # Any open live position (even far from exit) blocks auto-replay.
    busy_pos = doctor.live_money_status(conn=_GroupConn(tables, pos_rows=[{"book": "live"}], hl_rows=[{"book": "live_hl_v2"}]))
    assert busy_pos["flat"] is False and busy_pos["open_live"] == 2
    assert busy_pos["open_by_book"] == {"live": 1, "live_hl_v2": 1}
    assert "live (1)" in busy_pos["reason"] and "live_hl_v2 (1)" in busy_pos["reason"]

    # In-flight orders/intents block auto-replay even when open positions are 0.
    busy_if = doctor.live_money_status(conn=_GroupConn(tables, counts={"orders": 2, "rh_intents": 1}))
    assert busy_if["flat"] is False and busy_if["open_live"] == 0
    assert {x["kind"] for x in busy_if["in_flight"]} == {"sol_live_orders", "rh_open_intents"}
    assert "sol_live_orders (2)" in busy_if["reason"]

    # DB errors fail closed and scrub secrets.
    class _BoomConn:
        def execute(self, *a, **k):
            raise RuntimeError("db down token=supersecret999")

    fail = doctor.live_money_status(conn=_BoomConn())
    assert fail["flat"] is False and fail["unknown_state"] is True
    assert "supersecret999" not in (fail["error"] or "")
    assert "supersecret999" not in fail["reason"]
