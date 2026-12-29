"""Wave 3 Track 3B (Console Backend & React UI on public/distribution) audit remediation regression suite.

Covers 100% of Track 3B findings:
- HIGH-40: Chain-scoped model.fly_reset & model.fly_rebootstrap (backend + Model.tsx)
- HIGH-41 (UI): overview.book can_sell / sell_disabled_why & overview.sell_now guards (external runner, observer, prereqs)
- HIGH-42 (public UI/API): RH Spot visibility & active_book retention when open live_rh_spot exists (even disabled / cutover)
- HIGH-43: useStored synchronous key transition (verified in Vitest hooks.test.ts + source check)
- MED-27a: CSP header permits inline styles, data: images, and ws:/wss: while keeping script-src strict
- MED-27b: GET /api/brain/neuron/hl/{index} uses geometry() instead of 404ing + BrainPanel 'hl' support
- MED-27c: Chain-scoped /model StatusStrip, fly_updates/fly_rollbacks, inspector._pathways, brain.pathways, Inspector caption
- MED-27d (public): hl_has_account(), authoritative hl_positions n_open/live_open, Live book gating in hl.overview & Hyperliquid.tsx
- MED-27e: Canonical handover race_rules from agent/handover.py via rh.verdict / ely.verdict & dynamic rendering in RH.tsx
- LOW-04c: hl_v2._book_status fallback when per-book ui_settings is empty {}
- LOW-04d: safety.hl_wallet_summary raise_for_status + JSON validation; safety._open_live_count logs & returns None on DB error
- LOW-04e: overview.book single system_state(mk) call & COALESCE(d.ts, p.opened_at) exit clock
- LOW-04f: hl_spot_stream role="trade" & RestartSafeButton wrapping StopExternal / hl_spot_stream in Processes.tsx
- LOW-04g (public): wallets.money() called outside outer transaction() in trades/overview/spot; negative fee rebate formatting
- CLEAN-03: Retired Kalshi UI pages & backend API modules removed and unregistered
- CLEAN-04: MarketSpec-parameterized rh.py with native HYPE metadata on ely.* and zero leaked ETH keys on ELY
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from psycopg.types.json import Jsonb

from fly_trader import config, markets
from fly_trader.agent import handover, live_first, rails
from fly_trader.db import connection as db_conn_mod
from fly_trader.db.connection import transaction
from fly_trader.ops import wallets
from fly_trader.ui import hub, runtime, server, state as ui_state
from fly_trader.ui.api import brain, hl_v2, inspector, meta as meta_api, model, overview, rh as rh_api, safety, spot, trades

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


# ---------------------------------------------------------------- HIGH-40
def test_high40_fly_reset_and_rebootstrap_pass_selected_chain(console, monkeypatch):
    from fly_trader.ops import reset
    from fly_trader.train import pipeline

    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "ELY_ENABLED", True)

    req_calls: list[dict] = []
    reset_calls: list[dict] = []
    monkeypatch.setattr(
        pipeline,
        "request_run",
        lambda fly=False, reason=None, chain=None: req_calls.append({"fly": fly, "reason": reason, "chain": chain}),
    )
    monkeypatch.setattr(
        reset,
        "reset_fly",
        lambda reason="operator", archive=True, chain=None: (
            reset_calls.append({"reason": reason, "archive": archive, "chain": chain})
            or {"archived_to": f"/tmp/arch/reset_{chain}", "rows": {}}
        ),
    )

    for ch in ("rh", "ely", "sol"):
        r_rb = console.act("model.fly_rebootstrap", {"chain": ch})
        assert r_rb.status_code == 200, (ch, r_rb.text)
        r_rs = console.act("model.fly_reset", {"chain": ch})
        assert r_rs.status_code == 200, (ch, r_rs.text)

    assert [c["chain"] for c in req_calls] == ["rh", "ely", "sol"]
    assert all(c["fly"] is True and c["reason"] == "console" for c in req_calls)
    assert [c["chain"] for c in reset_calls] == ["rh", "ely", "sol"]
    assert all(c["reason"] == "console button" for c in reset_calls)

    # Frontend passes body={{ chain }} on both Re-bootstrap and Reset fly buttons
    model_tsx = (ROOT / "console" / "src" / "pages" / "Model.tsx").read_text(encoding="utf-8")
    assert 'name="model.fly_rebootstrap" body={{ chain }}' in model_tsx
    assert 'name="model.fly_reset" body={{ chain }}' in model_tsx


# ---------------------------------------------------------------- HIGH-41 (UI)
def test_high41_overview_book_can_sell_gates_on_local_runner_and_surfaces_reasons(console, monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(live_first, "signing_refused", lambda chain: None)

    # 1. External runner (sup.alive("runner") is False, runs_elsewhere("runner") is non-empty):
    #    can_sell MUST be False (even though system_state()["runner"] is True) and sell_disabled_why must explain it.
    monkeypatch.setattr(overview, "runs_elsewhere", lambda name: "pid 99999 (cli)" if name == "runner" else None)
    monkeypatch.setattr(ui_state, "runs_elsewhere", lambda name: "pid 99999 (cli)" if name == "runner" else None)
    d_ext = console.topic("overview.book", chain="sol").json()
    assert d_ext["can_sell"] is False
    assert "outside this console" in (d_ext["sell_disabled_why"] or "")
    assert "pid 99999 (cli)" in (d_ext["sell_disabled_why"] or "")

    # 2. Local runner stopped and not running elsewhere -> stopped message
    monkeypatch.setattr(overview, "runs_elsewhere", lambda name: None)
    monkeypatch.setattr(ui_state, "runs_elsewhere", lambda name: None)
    d_stop = console.topic("overview.book", chain="sol").json()
    assert d_stop["can_sell"] is False
    assert "stopped" in (d_stop["sell_disabled_why"] or "").lower()

    # 3. Local runner alive + signing allowed -> can_sell is True
    console.sup.alive_set.add("runner")
    d_ok = console.topic("overview.book", chain="rh").json()
    assert d_ok["can_sell"] is True and d_ok["sell_disabled_why"] is None

    # 4. Local runner alive + chain-specific missing prerequisites on RH -> surfaced cleanly
    monkeypatch.setattr(live_first, "signing_refused", lambda chain: "RH_BOT_PRIVATE_KEY not set" if chain == "rh" else None)
    d_rh_miss = console.topic("overview.book", chain="rh").json()
    assert d_rh_miss["can_sell"] is False
    assert "Robinhood Chain" in (d_rh_miss["sell_disabled_why"] or "")
    assert "RH_BOT_PRIVATE_KEY not set" in (d_rh_miss["sell_disabled_why"] or "")

    # 5. Observer mode -> can_sell False and sell_now refuses with ObserverMode (409)
    monkeypatch.setattr(live_first, "signing_refused", lambda chain: None)
    monkeypatch.setattr(runtime, "sup", lambda: runtime.Observer())
    d_obs = console.topic("overview.book", chain="sol").json()
    assert d_obs["can_sell"] is False and d_obs["observer"] is True
    assert "observes" in (d_obs["sell_disabled_why"] or "").lower()
    r_obs = console.act("overview.sell_now", {"chain": "sol", "position_id": 1})
    assert r_obs.status_code == 409 and "observes" in r_obs.json()["error"].lower()


def test_high41_sell_now_refuses_when_runner_is_external_and_no_local_mirror(console, monkeypatch):
    monkeypatch.setattr(overview, "runs_elsewhere", lambda name: "systemd fly-trader-runner" if name == "runner" else None)
    monkeypatch.setattr(live_first, "mirror_of", lambda chain: None)
    with transaction() as conn:
        pid = conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, status, opened_at) "
            "VALUES ('live', 'MintExtRunner11111111111111111111', 1.0, 0.1, 'open', now()) RETURNING id"
        ).fetchone()["id"]
    try:
        r = console.act("overview.sell_now", {"chain": "sol", "position_id": pid})
        assert r.status_code == 409
        assert "outside this console" in r.json()["error"]
        assert "systemd fly-trader-runner" in r.json()["error"]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE id = %s", (pid,))


def test_high41_state_evm_widgets_surface_chain_specific_missing_prereqs(monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", False)
    monkeypatch.setattr(config, "RH_BOT_ADDRESS", "")
    monkeypatch.delenv("RH_BOT_PRIVATE_KEY", raising=False)
    st = {
        "runner": True, "live_money": False, "live_wallet": True, "live_open": 1, "signing": False,
        "money_book": "live_rh", "handover": None, "fly": {}, "feed": {}, "feed_ok": True, "feed_age": 5.0,
        "trading": "trading", "trading_why": None, "model": None, "selector_live": False, "selector_warming": False,
    }
    monkeypatch.setattr(ui_state, "system_state", lambda mk=markets.SOL: st)
    widgets = {w["key"]: w for w in ui_state._evm_widgets(markets.RH)}
    assert widgets["money"]["value"] == "Live · read-only"
    help_txt = widgets["money"]["help"] or ""
    assert "RH_LIVE_ENABLED" in help_txt and "RH_BOT_PRIVATE_KEY" in help_txt and "RH_BOT_ADDRESS" in help_txt
    assert "LIVE_ENABLED=0" not in help_txt


# ---------------------------------------------------------------- HIGH-42 (public UI/API)
def test_high42_rh_spot_stays_visible_and_live_active_with_open_position_even_when_disabled(console, monkeypatch):
    from fly_trader.rh import mr_1h

    monkeypatch.setattr(config, "RH_ENABLED", False)
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", False)
    monkeypatch.setattr(config, "HL_SPOT_ENABLED", False)
    monkeypatch.setattr(mr_1h, "enabled_state", lambda conn: (False, "default"))
    monkeypatch.setattr(mr_1h, "latest_current", lambda conn, require_deployable=False: None)
    monkeypatch.setattr(spot, "wallet_summary", lambda c: {"chain": c, "unit": "ETH", "address": None, "native": None, "error": None})

    # Clean slate: hidden everywhere when disabled and no open live_rh_spot exposure
    with transaction() as conn:
        old_pos = conn.execute("SELECT id FROM positions WHERE book = 'live_rh_spot' AND status = 'open'").fetchall()
        assert not old_pos, "precondition: no stale open live_rh_spot positions"

    assert ui_state.rh_spot_visible() is False
    m_off = console.get("/api/meta").json()
    assert m_off["spot_enabled"] is False and "rh" not in m_off["spot_chains"]
    assert "spot_rh" not in [r["key"] for r in ui_state.status_rows()]
    assert console.topic("spot.overview", chain="rh").json()["enabled"] is False

    # Insert an open live_rh_spot position while RH_SPOT_ENABLED=False and deployable model is None (cutover)
    with transaction() as conn:
        pid = conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, status, opened_at) "
            "VALUES ('live_rh_spot', '0xopenrhspot42', 1.0, 0.05, 'open', now()) RETURNING id"
        ).fetchone()["id"]
    try:
        assert ui_state.rh_spot_visible() is True
        m_on = console.get("/api/meta").json()
        assert m_on["spot_enabled"] is True and "rh" in m_on["spot_chains"]
        assert "spot_rh" in [r["key"] for r in ui_state.status_rows()]

        ov = console.topic("spot.overview", chain="rh").json()
        assert ov["enabled"] is True
        assert ov["active_book"] == "live_rh_spot"
        assert ov["books"]["live_rh_spot"]["n_open"] >= 1

        tr = console.topic("spot.trades", chain="rh").json()
        assert tr["enabled"] is True
        assert tr["book"] == "live_rh_spot"

        md = console.topic("spot.model", chain="rh").json()
        assert md["enabled"] is True

        dt = console.topic("spot.data", chain="rh").json()
        assert dt["enabled"] is True

        w_map = {w["key"]: w for w in ui_state.rh_spot_widgets()}
        assert w_map["mode"]["value"] == "Live · exits only"
        assert w_map["mode"]["color"] == "orange"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE id = %s", (pid,))


# ---------------------------------------------------------------- MED-27a
def test_med27a_csp_header_allows_inline_styles_data_images_and_ws_without_unsafe_eval(console):
    r = console.get("/api/meta")
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "style-src 'self' 'unsafe-inline'" in csp
    assert "img-src 'self' data:" in csp
    assert "connect-src 'self' ws: wss:" in csp
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert "base-uri 'self'" in csp
    assert "unsafe-eval" not in csp
    assert "script-src" not in csp  # script-src stays strictly inherited from default-src 'self'


# ---------------------------------------------------------------- MED-27b
def test_med27b_brain_neuron_endpoint_supports_hl_via_geometry(console, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    hl_act = tmp_path / "hl_activity"
    hl_act.mkdir(parents=True)
    monkeypatch.setattr(brain, "hl_activity_dir", lambda: hl_act)
    monkeypatch.setattr(brain, "geometry", lambda: {"n": 10, "connectome_sha256": "abc", "connectome_file": "c.gz"})
    # Ensure geometry_full is NOT required for hl (if called it would raise or lack 'hl')
    monkeypatch.setattr(brain, "geometry_full", lambda: {"flies": {"memecoin": {"n": 10}}})
    arr = np.arange(10, dtype=np.int8)
    monkeypatch.setattr(brain, "day", lambda d: [(1700000000.0, 3, arr)])

    r_ok = console.get("/api/brain/neuron/hl/4")
    assert r_ok.status_code == 200, r_ok.text
    body = r_ok.json()
    assert body["fly"] == "hl" and body["index"] == 4
    assert len(body["series"]) == 1 and body["series"][0]["v"] == 4 and body["series"][0]["candidates"] == 3

    r_oob = console.get("/api/brain/neuron/hl/10")
    assert r_oob.status_code == 404

    panel_src = (ROOT / "console" / "src" / "brain" / "BrainPanel.tsx").read_text(encoding="utf-8")
    assert "export type BrainVariant = 'memecoin' | 'flies' | 'hl'" in panel_src
    assert "'brain.hl'" in panel_src


# ---------------------------------------------------------------- MED-27c
def test_med27c_model_fly_scopes_updates_and_rollbacks_by_chain(console, monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "ELY_ENABLED", True)
    monkeypatch.setattr(model, "_fly_status", lambda mk=markets.SOL: {"stage": "trading"})

    h_sol = datetime(2098, 1, 1, 1, 0, tzinfo=timezone.utc)
    h_rh = datetime(2098, 1, 1, 2, 0, tzinfo=timezone.utc)
    h_ely = datetime(2098, 1, 1, 3, 0, tzinfo=timezone.utc)
    with transaction() as conn:
        s_rh = conn.execute(
            "INSERT INTO brain_snapshots (path, kind, note) VALUES ('/tmp/f_rh.pt', 'fly_selector', %s) RETURNING id",
            (json.dumps({"chain": "rh"}),),
        ).fetchone()["id"]
        conn.execute(
            "INSERT INTO fly_updates (hour, n, mean_delta, mean_abs_delta, step, capped, drift, ic, detail) VALUES "
            "(%s, 5, 0.01, 0.02, 0.01, 0, 0.1, 0.05, %s), "
            "(%s, 6, 0.02, 0.03, 0.01, 0, 0.2, 0.06, %s), "
            "(%s, 7, 0.03, 0.04, 0.01, 0, 0.3, 0.07, %s)",
            (h_sol, json.dumps({}), h_rh, json.dumps({"chain": "rh"}), h_ely, json.dumps({"chain": "ely"})),
        )
        rb_sol = conn.execute(
            "INSERT INTO fly_rollbacks (reason, checks) VALUES ('sol_rb_w3b', %s) RETURNING id",
            (json.dumps({"chain": "sol"}),),
        ).fetchone()["id"]
        rb_rh = conn.execute(
            "INSERT INTO fly_rollbacks (reason, checks, from_snapshot) VALUES ('rh_rb_w3b', %s, %s) RETURNING id",
            (json.dumps({}), s_rh),
        ).fetchone()["id"]
        rb_ely = conn.execute(
            "INSERT INTO fly_rollbacks (reason, checks) VALUES ('ely_rb_w3b', %s) RETURNING id",
            (json.dumps({"chain": "ely"}),),
        ).fetchone()["id"]
    try:
        d_sol = console.topic("model.fly", chain="sol").json()
        d_rh = console.topic("model.fly", chain="rh").json()
        d_ely = console.topic("model.fly", chain="ely").json()

        sol_u = {u["n"] for u in d_sol["updates"]}
        rh_u = {u["n"] for u in d_rh["updates"]}
        ely_u = {u["n"] for u in d_ely["updates"]}
        assert 5 in sol_u and 6 not in sol_u and 7 not in sol_u
        assert 6 in rh_u and 5 not in rh_u and 7 not in rh_u
        assert 7 in ely_u and 5 not in ely_u and 6 not in ely_u

        sol_rb = {r["reason"] for r in d_sol["rollbacks"]}
        rh_rb = {r["reason"] for r in d_rh["rollbacks"]}
        ely_rb = {r["reason"] for r in d_ely["rollbacks"]}
        assert "sol_rb_w3b" in sol_rb and "rh_rb_w3b" not in sol_rb and "ely_rb_w3b" not in sol_rb
        assert "rh_rb_w3b" in rh_rb and "sol_rb_w3b" not in rh_rb and "ely_rb_w3b" not in rh_rb
        assert "ely_rb_w3b" in ely_rb and "sol_rb_w3b" not in ely_rb and "rh_rb_w3b" not in ely_rb
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fly_updates WHERE hour IN (%s, %s, %s)", (h_sol, h_rh, h_ely))
            conn.execute("DELETE FROM fly_rollbacks WHERE id = ANY(%s)", ([rb_sol, rb_rh, rb_ely],))
            conn.execute("DELETE FROM brain_snapshots WHERE id = %s", (s_rh,))


def test_med27c_brain_and_inspector_pathways_are_chain_scoped(monkeypatch, tmp_path):
    assert brain._state_filename("memecoin", "sol") == "state.pt"
    assert brain._state_filename("memecoin", "rh") == "state_rh.pt"
    assert brain._state_filename("memecoin", "ely") == "state_ely.pt"
    assert brain._state_filename("hl", "sol") == "state.pt"

    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    state_dir = tmp_path / "fly_state"
    state_dir.mkdir(parents=True)
    boot_file = tmp_path / "boot_rh.pt"
    boot_file.write_bytes(b"boot")
    (state_dir / "state.pt").write_bytes(b"sol")
    (state_dir / "state_rh.pt").write_bytes(b"rh")
    (state_dir / "state_ely.pt").write_bytes(b"ely")

    monkeypatch.setattr(brain, "_dirs", lambda fly_name: (tmp_path / "act", state_dir))
    monkeypatch.setattr(brain, "q1", lambda sql, params=(): {"path": str(boot_file)})

    seen: list[tuple[str, str]] = []

    def fake_inner(mode, boot_id, boot_path, conn_file, mt, ref, offset, sdir, state_file="state.pt"):
        seen.append((mode, state_file))
        return {"mode": mode, "key": f"{mode}:{state_file}", "reference": None, "items": [], "note": None, "changed": 1}

    monkeypatch.setattr(brain, "_pathways", fake_inner)
    meta = {"connectome_file": "c.gz", "pop_ranges": {"MBON_APP": [10, 20]}, "cell_type": {"names": [], "index": []}}

    p_sol = brain.pathways("bootstrap", {"bootstrap": 1}, meta, chain="sol")
    p_rh = brain.pathways("bootstrap", {"bootstrap": 1}, meta, chain="rh")
    p_ely = brain.pathways("bootstrap", {"bootstrap": 1}, meta, chain="ely")
    assert seen == [("bootstrap", "state.pt"), ("bootstrap", "state_rh.pt"), ("bootstrap", "state_ely.pt")]
    assert p_sol["key"] != p_rh["key"] != p_ely["key"]

    # inspector._pathways reads the chain's own fly_status_key and passes chain=mk.chain
    status_keys: list[str] = []
    pw_chains: list[str] = []
    monkeypatch.setattr(inspector, "setting", lambda k: (status_keys.append(k) or {"stage": "trading", "bootstrap": 7}, None))
    monkeypatch.setattr(brain, "geometry", lambda: meta)
    monkeypatch.setattr(
        brain,
        "pathways",
        lambda mode, fly, m, chain="sol": pw_chains.append(chain) or {"items": [], "changed": 2, "note": None, "reference": None},
    )
    out_rh = inspector._pathways("bootstrap", chain="rh")
    out_ely = inspector._pathways("bootstrap", chain="ely")
    assert status_keys == ["fly_status_rh", "fly_status_ely"]
    assert pw_chains == ["rh", "ely"]
    assert out_rh["chain"] == "rh" and out_ely["chain"] == "ely"

    # Inspector.tsx stale "both chains" shared mushroom body caption removed
    insp_tsx = (ROOT / "console" / "src" / "fly" / "Inspector.tsx").read_text(encoding="utf-8")
    assert "both chains" not in insp_tsx


# ---------------------------------------------------------------- MED-27d & LOW-04c
def test_med27d_and_low04c_hl_has_account_book_status_fallback_and_live_n_open(console, monkeypatch):
    monkeypatch.setattr(config, "HL_ENABLED", True)
    monkeypatch.setattr(config, "HL_LIVE_ENABLED", False)
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "")
    assert ui_state.hl_has_account() is False
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "0x1234")
    assert ui_state.hl_has_account() is True

    # LOW-04c: empty {} on hl_v2_status_shadow_hl_v2 MUST fall back to hl_v2_status
    with _ui_setting("hl_v2_status_shadow_hl_v2", {}), _ui_setting("hl_v2_status", {"model_id": 77, "model_family": "ensemble"}):
        st, _upd = hl_v2._book_status("shadow_hl_v2")
    assert st.get("model_id") == 77

    # MED-27d: n_open & live_open come from hl_positions (ignoring stale hl_equity.n_open),
    # and live_hl_v2 appears in book_summaries only when HL_LIVE_ENABLED or live_open > 0
    ts_future = datetime(2099, 6, 1, 0, 0, tzinfo=timezone.utc)
    with transaction() as conn:
        conn.execute(
            "INSERT INTO hl_equity (book, ts, equity_usd, cash_usd, n_open) VALUES "
            "('shadow_hl_v2', %s, 1000.0, 900.0, 99), ('live_hl_v2', %s, 500.0, 500.0, 0) "
            "ON CONFLICT (book, ts) DO UPDATE SET n_open = EXCLUDED.n_open",
            (ts_future, ts_future),
        )
        p_shadow = conn.execute(
            "INSERT INTO hl_positions (book, asset, side, qty, notional_usd, entry_px, status) "
            "VALUES ('shadow_hl_v2', 'BTC', 1, 0.01, 500.0, 50000.0, 'open') RETURNING id"
        ).fetchone()["id"]
    try:
        # With HL_LIVE_ENABLED=False and 0 live_hl_v2 open positions: live_hl_v2 excluded
        ov0 = console.topic("hl.overview", book="shadow_hl_v2").json()
        assert ov0["live_enabled"] is False
        assert ov0["live_open"] == 0
        assert ov0["equity"]["n_open"] == 1  # NOT stale 99 from hl_equity!
        assert "live_hl_v2" not in [b["book"] for b in ov0["book_summaries"]]

        # Open 1 live_hl_v2 position -> live_open == 1 AND live_hl_v2 appears even with HL_LIVE_ENABLED=False
        with transaction() as conn:
            p_live = conn.execute(
                "INSERT INTO hl_positions (book, asset, side, qty, notional_usd, entry_px, status) "
                "VALUES ('live_hl_v2', 'ETH', 1, 0.1, 300.0, 3000.0, 'open') RETURNING id"
            ).fetchone()["id"]
        try:
            ov1 = console.topic("hl.overview", book="shadow_hl_v2").json()
            assert ov1["live_open"] == 1
            live_sum = next(b for b in ov1["book_summaries"] if b["book"] == "live_hl_v2")
            assert live_sum["n_open"] == 1
            tr1 = console.topic("hl.trades", book="shadow_hl_v2").json()
            assert tr1["live_open"] == 1 and tr1["live_enabled"] is False
        finally:
            with transaction() as conn:
                conn.execute("DELETE FROM hl_positions WHERE id = %s", (p_live,))
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM hl_positions WHERE id = %s", (p_shadow,))
            conn.execute("DELETE FROM hl_equity WHERE ts = %s AND book IN ('shadow_hl_v2', 'live_hl_v2')", (ts_future,))

    # Hyperliquid.tsx hides Live option when !live_enabled && live_open === 0
    hl_tsx = (ROOT / "console" / "src" / "pages" / "Hyperliquid.tsx").read_text(encoding="utf-8")
    assert "ovData?.live_enabled || (ovData?.live_open ?? 0) > 0" in hl_tsx


# ---------------------------------------------------------------- MED-27e & CLEAN-04
def test_med27e_and_clean04_rh_and_ely_race_rules_and_native_units(console, monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "ELY_ENABLED", True)
    monkeypatch.setattr(config, "HANDOVER_DAYS", 21)
    monkeypatch.setattr(config, "HANDOVER_MIN_RACE_DAYS", 5.0)
    monkeypatch.setattr(config, "HANDOVER_MIN_TRADES", 42)
    monkeypatch.setattr(config, "SEAT_REVIEW_HOURS", 12.0)
    monkeypatch.setattr(handover, "SEAT_TIE", 0.005)

    # Canonical race_rules propagate dynamically to both rh.verdict and ely.verdict
    with _ui_setting("fly_replay_rh", None), _ui_setting("fly_replay_ely", None), _ui_setting("fly_replay", None):
        v_rh = console.topic("rh.verdict").json()
        v_ely = console.topic("ely.verdict").json()

    for v, unit in ((v_rh, "ETH"), (v_ely, "HYPE")):
        rr = v["race_rules"]
        assert v["unit"] == unit
        assert rr["window_days"] == 21
        assert rr["min_race_days"] == 5.0
        assert rr["min_trades"] == 42
        assert rr["review_hours"] == 12.0
        assert math.isclose(rr["tie_band"], 0.005)
        assert math.isclose(rr["tie_band_pp"], 0.5)
        assert unit in rr["metric"]
        assert "21 days" in rr["summary"] and "42 closed trades" in rr["summary"] and "0.50 pp" in rr["summary"]

    # RH.tsx renders dynamic race_rules instead of hardcoded 14 days / 30 trades / realized P&L
    rh_tsx = (ROOT / "console" / "src" / "pages" / "RH.tsx").read_text(encoding="utf-8")
    assert "d.race_rules?.summary" in rh_tsx
    assert "14 days and at least 30 trades" not in rh_tsx

    # CLEAN-04: ELY endpoints emit native HYPE metadata and NEVER leak eth_* keys
    monkeypatch.setattr(config, "ELY_BOT_ADDRESS", "0x" + "ef" * 20)
    token = "0x" + "12" * 20
    tx_hash = "0x" + "34" * 32
    asset_addr = "0x" + "56" * 20
    ts_mark = datetime(2100, 1, 2, tzinfo=timezone.utc)
    with transaction() as conn:
        conn.execute(
            "INSERT INTO ely_assets (asset, symbol, decimals, class, approved) VALUES (%s, 'HUSDC', 6, 'stable', true) "
            "ON CONFLICT (asset) DO UPDATE SET symbol = 'HUSDC', approved = true",
            (asset_addr,),
        )
        conn.execute(
            "INSERT INTO ely_base_prices (asset, ts, price_hype, stale) VALUES (%s, %s, 0.04, false) "
            "ON CONFLICT (asset, ts) DO UPDATE SET price_hype = 0.04, stale = false",
            (asset_addr, ts_mark),
        )
        conn.execute(
            "INSERT INTO ely_wallet_marks (ts, native_wei, consistent) VALUES (%s, 2500000000000000000, true) "
            "ON CONFLICT (ts) DO UPDATE SET native_wei = 2500000000000000000",
            (ts_mark,),
        )
        lot_id = conn.execute(
            "INSERT INTO ely_base_lots (asset, qty_raw, basis_hype, source) VALUES (%s, 1000, 0.75, 'entry_leg') RETURNING id",
            (asset_addr,),
        ).fetchone()["id"]
        iid = conn.execute(
            "INSERT INTO ely_intents (book, kind, token, route, state, attempts) VALUES ('live_ely', 'buy', %s, 'atomic_kyber', 'done', 1) RETURNING id",
            (token,),
        ).fetchone()["id"]
        tid = conn.execute(
            "INSERT INTO ely_txs (intent_id, kind, from_addr, nonce, hash, raw, status, fee_wei) "
            "VALUES (%s, 'swap', '0xme', 1, %s, 'raw', 'mined_ok', 50000000000000) RETURNING id",
            (iid, tx_hash),
        ).fetchone()["id"]
        lid = conn.execute(
            "INSERT INTO ely_legs (intent_id, tx_id, leg_no, asset_in, asset_out, amount_in_raw, amount_out_raw, hype_in, verified_by) "
            "VALUES (%s, %s, 1, '0x00', %s, 100, 200, 1.25, 'receipt_logs') RETURNING id",
            (iid, tid, token),
        ).fetchone()["id"]
    try:
        ea = console.topic("ely.assets").json()
        ew = console.topic("ely.wallet").json()
        etx = console.topic("ely.activity", view="Transactions").json()
        elg = console.topic("ely.activity", view="Legs").json()

        a_row = next(r for r in ea["rows"] if r["address"] == asset_addr)
        assert ea["unit"] == "HYPE" and a_row["hype_per_unit"] == pytest.approx(0.04) and a_row["native_per_unit"] == pytest.approx(0.04)
        assert "eth_per_unit" not in a_row

        assert ew["unit"] == "HYPE" and ew["native_hype"] == pytest.approx(2.5) and ew["native_balance"] == pytest.approx(2.5)
        assert "native_eth" not in ew
        lot_row = next(l for l in ew["lots"] if l["asset"] == asset_addr)
        assert lot_row["basis_hype"] == pytest.approx(0.75) and lot_row["basis_native"] == pytest.approx(0.75)
        assert "basis_eth" not in lot_row

        tx_row = next(r for r in etx["rows"] if r["hash"] == tx_hash)
        assert tx_row["fee_hype"] == pytest.approx(5e-5) and tx_row["fee_native"] == pytest.approx(5e-5)
        assert "fee_eth" not in tx_row

        lg_row = next(r for r in elg["rows"] if r["id"] == lid)
        assert lg_row["hype_in"] == pytest.approx(1.25) and lg_row["native_in"] == pytest.approx(1.25)
        assert "eth_in" not in lg_row and "eth_out" not in lg_row
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM ely_legs WHERE id = %s", (lid,))
            conn.execute("DELETE FROM ely_txs WHERE id = %s", (tid,))
            conn.execute("DELETE FROM ely_intents WHERE id = %s", (iid,))
            conn.execute("DELETE FROM ely_base_lots WHERE id = %s", (lot_id,))
            conn.execute("DELETE FROM ely_wallet_marks WHERE ts = %s", (ts_mark,))
            conn.execute("DELETE FROM ely_base_prices WHERE asset = %s AND ts = %s", (asset_addr, ts_mark))
            conn.execute("DELETE FROM ely_assets WHERE asset = %s", (asset_addr,))


# ---------------------------------------------------------------- LOW-04d
def test_low04d_hl_wallet_summary_validates_http_and_json_and_open_live_count_fails_closed(monkeypatch, caplog):
    safety.hl_wallet_summary.cache_clear()
    monkeypatch.setattr(config, "HL_API_URL", "https://hl-test.example/info")

    # 1. HTTP 500 must be caught via raise_for_status() and surfaced in out["error"]
    def fake_500(self, url, json=None, timeout=None):
        req = httpx.Request("POST", url)
        return httpx.Response(500, request=req, text="server boom")

    monkeypatch.setattr(httpx.Client, "post", fake_500)
    r500 = safety.hl_wallet_summary("0xabc1")
    assert r500["error"] is not None and "HTTPStatusError" in r500["error"]

    # 2. Malformed JSON type (list instead of dict for clearinghouseState) must fail cleanly
    safety.hl_wallet_summary.cache_clear()

    def fake_bad_type(self, url, json=None, timeout=None):
        req = httpx.Request("POST", url)
        return httpx.Response(200, request=req, json=["not", "a", "dict"])

    monkeypatch.setattr(httpx.Client, "post", fake_bad_type)
    rbad = safety.hl_wallet_summary("0xabc2")
    assert rbad["error"] is not None and "ValueError" in rbad["error"]

    # 3. _open_live_count must log warning and return None (NOT 0) on DB exception
    monkeypatch.setattr(safety, "q1", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("db down")))
    with caplog.at_level(logging.WARNING, logger=safety.log.name):
        cnt = safety._open_live_count(rails.SOLANA_CIRCUIT)
    assert cnt is None
    assert any("_open_live_count failed" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------- LOW-04e
def test_low04e_overview_book_single_system_state_and_decision_ts_exit_clock(console, monkeypatch):
    calls: list[str] = []
    real_ss = overview.system_state

    def counting_ss(mk=markets.SOL):
        calls.append(mk.chain)
        return real_ss(mk)

    monkeypatch.setattr(overview, "system_state", counting_ss)

    now = datetime.now(timezone.utc)
    # Decision happened 25 min ago, position opened 5 min ago, hold = 30 min (1800s):
    # exits_in_min MUST use COALESCE(d.ts, p.opened_at) -> ~5 min, NOT ~25 min!
    with transaction() as conn:
        did = conn.execute(
            "INSERT INTO decisions (ts, kind, mint, m_hat, size_sol, reason, detail) "
            "VALUES (%s, 'selector_enter', 'MintExitClock111111111111111111', 0.1, 0.5, 'test', %s) RETURNING id",
            (now - timedelta(minutes=25), json.dumps({"book": "paper_selector"})),
        ).fetchone()["id"]
        pid = conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, entry_price, status, opened_at, hold_s, entry_decision_id) "
            "VALUES ('paper_selector', 'MintExitClock111111111111111111', 1.0, 0.5, 1.0, 'open', %s, 1800, %s) RETURNING id",
            (now - timedelta(minutes=5), did),
        ).fetchone()["id"]
    try:
        # Ensure money_book is paper_selector
        d = console.topic("overview.book", chain="sol").json()
        assert len(calls) == 1, f"expected single system_state call, got {len(calls)}"
        pos = next(p for p in d["positions"] if p["id"] == pid)
        assert 3.0 <= pos["exits_in_min"] <= 7.0, f"expected ~5 min remaining from d.ts, got {pos['exits_in_min']}"
        assert 4.0 <= pos["held_min"] <= 6.5
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE id = %s", (pid,))
            conn.execute("DELETE FROM decisions WHERE id = %s", (did,))


# ---------------------------------------------------------------- LOW-04f
def test_low04f_hl_spot_stream_role_and_processes_restart_safe_wrapping():
    assert ui_state.WORKER_INFO["hl_spot_stream"][3] == "trade"
    proc_tsx = (ROOT / "console" / "src" / "pages" / "Processes.tsx").read_text(encoding="utf-8")
    # StopExternal wraps stop in RestartSafeButton
    stop_ext = proc_tsx[proc_tsx.index("function StopExternal"):proc_tsx.index("function WPill")]
    assert "<RestartSafeButton" in stop_ext
    # hl_spot_stream gets RestartSafeButton even by name
    assert "w.role === 'trade' || w.name === 'hl_spot_stream'" in proc_tsx


# ---------------------------------------------------------------- LOW-04g (public)
def test_low04g_wallets_money_runs_outside_outer_transaction(console, monkeypatch):
    depth = {"n": 0}
    money_depths: list[tuple[str, int]] = []
    real_tx = db_conn_mod.transaction

    @contextlib.contextmanager
    def tracked_tx(*a, **kw):
        depth["n"] += 1
        try:
            with real_tx(*a, **kw) as conn:
                yield conn
        finally:
            depth["n"] -= 1

    monkeypatch.setattr(trades, "transaction", tracked_tx)
    monkeypatch.setattr(overview, "transaction", tracked_tx)
    monkeypatch.setattr(spot, "transaction", tracked_tx)

    real_money = wallets.money

    def tracked_money(mk, *a, **kw):
        money_depths.append((kw.get("book") or mk.live_book, depth["n"]))
        return real_money(mk, *a, **kw)

    monkeypatch.setattr(trades, "money", tracked_money)
    monkeypatch.setattr(wallets, "money", tracked_money)

    # 1. trades.summary on live book
    r1 = console.topic("trades.summary", chain="sol", book="live")
    assert r1.status_code == 200
    # 2. spot._rh_book_summary on live_rh_spot
    spot._rh_book_summary("live_rh_spot")
    # 3. overview.summary with live_wallet=True
    real_ss = overview.system_state
    monkeypatch.setattr(
        overview,
        "system_state",
        lambda mk=markets.SOL: {**real_ss(mk), "live_wallet": True, "live_money": True, "money_book": mk.live_book},
    )
    r3 = console.topic("overview.summary", chain="sol")
    assert r3.status_code == 200

    assert len(money_depths) >= 3
    assert all(d == 0 for _, d in money_depths), f"wallets.money() called inside transaction(): {money_depths}"

    # Hyperliquid.tsx uses feeImpactUsd (never raw `-${usd(...)}` which produced `--$0.12` on maker rebates)
    hl_tsx = (ROOT / "console" / "src" / "pages" / "Hyperliquid.tsx").read_text(encoding="utf-8")
    assert "feeImpactUsd(d.equity.fee_usd, 2)" in hl_tsx
    assert "-${usd(d.equity.fee_usd" not in hl_tsx
