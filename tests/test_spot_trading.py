"""Comprehensive tests for Spot Trading (RH Spot + HL Spot): circuits 6/7 isolation, dual wallets,
training-wheels enforcement across API + RhSpotLiveMirror + RhSpotExecutor, impact-safe sizing guards,
RH Spot withdrawals, shifted-ctxs HL Spot wallet valuation, Spot console APIs, home facet, and safety_check."""
from __future__ import annotations

import json
import math
import os
import secrets
import stat
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from fly_trader import config, markets
from fly_trader.agent import live_first, rails
from fly_trader.db.connection import transaction
from fly_trader.execution.broker_paper import PaperBroker
from fly_trader.ops import safety_check, wallets
try:
    from fly_trader.ops import env_config
except ImportError:
    env_config = None
from fly_trader.rh import mr_1h, spot_exec, spot_guard, spot_live, spot_withdraw
from fly_trader.rh.spot_exec import RhRequest, RhSpotExecutor
from fly_trader.rh.tx import address_of
from fly_trader.ui import runtime
from fly_trader.ui.api import safety, spot, trades
try:
    from fly_trader.ui.api import home
except ImportError:
    home = None
from fly_trader.ui.hub import ActionError, TopicError
from fly_trader.ui.security import REMOTE_ALLOWED_ACTIONS


def _new_eth_key_and_addr() -> tuple[str, str]:
    key = secrets.token_bytes(32)
    return "0x" + key.hex(), address_of(key)


def _wipe_rh_spot_db() -> None:
    with transaction() as conn:
        for tbl in ("positions", "wealth_marks", "fills"):
            conn.execute(f"DELETE FROM {tbl} WHERE book IN ('paper_rh_mr', 'live_rh_spot')")
        conn.execute("DELETE FROM decisions WHERE detail->>'book' IN ('paper_rh_mr', 'live_rh_spot')")
        conn.execute("DELETE FROM beats WHERE notes->>'book' IN ('paper_rh_mr', 'live_rh_spot')")
        conn.execute("DELETE FROM rh_spot_txs")
        conn.execute("DELETE FROM rh_spot_intents")
        conn.execute("DELETE FROM ui_settings WHERE key = %s", (mr_1h.ENABLED_KEY,))
        conn.execute("DELETE FROM circuit_events WHERE kind = 'rh_mr_toggle'")
        conn.execute("UPDATE circuit_state SET fail_count = 0, tripped = false, kill_switch = false, kill_reason = NULL, entries_paused = false WHERE id IN (3, 6, 7)")
        conn.execute("DELETE FROM book_state WHERE book IN ('paper_rh_mr', 'live_rh_spot', 'paper_hl_spot', 'live_hl_spot')")


# ---------------------------------------------------------------- Circuits, Markets & Broker Isolation
def test_spot_circuits_isolation_and_paper_broker_refuses_live_rh_spot():
    assert rails.RH_SPOT_CIRCUIT == 6
    assert rails.HL_SPOT_CIRCUIT == 7
    assert rails.circuit_for_book("paper_rh_mr") == 6
    assert rails.circuit_for_book("live_rh_spot") == 6
    assert rails.circuit_for_book("paper_hl_spot") == 7
    assert rails.circuit_for_book("live_hl_spot") == 7
    assert rails.circuit_for_book("paper_rh_fly") == 3
    assert rails.circuit_for_book("live_rh") == 3
    assert rails.circuit_for_book("paper_hl_v2") == 5
    assert rails.circuit_for_book("live_hl_v2") == 5

    assert markets.for_book("paper_rh_mr") is markets.RH
    assert markets.for_book("live_rh_spot") is markets.RH
    assert "live_rh_spot" in markets.RH.extra_live_books
    assert "paper_rh_mr" in markets.RH.extra_books

    assert PaperBroker("paper_rh_mr").book == "paper_rh_mr"
    with pytest.raises(AssertionError):
        PaperBroker("live_rh_spot")

    # RH Memecoins trades API excludes both spot books
    rh_books = set(trades.books({"chain": "rh"})["books"])
    assert "paper_rh_mr" not in rh_books
    assert "live_rh_spot" not in rh_books
    assert trades._book({"book": "live_rh_spot"}, markets.RH) not in ("live_rh_spot", "paper_rh_mr")
    assert trades._book({"book": "paper_rh_mr"}, markets.RH) not in ("live_rh_spot", "paper_rh_mr")


def test_env_security_invariants_and_remote_allowed_actions():
    assert REMOTE_ALLOWED_ACTIONS == frozenset({"processes.start", "processes.stop", "safety.withdraw"})
    assert "safety.rh_mr" not in REMOTE_ALLOWED_ACTIONS
    assert "safety.create_wallet" not in REMOTE_ALLOWED_ACTIONS
    assert "spot.train_rh_mr" not in REMOTE_ALLOWED_ACTIONS
    assert "spot.hl_backfill" not in REMOTE_ALLOWED_ACTIONS

    # Standing defaults in source (conftest sets LIVE_ENABLED=0 at runtime under pytest)
    cfg_src = Path(config.__file__).read_text(encoding="utf-8")
    for flag in ("LIVE_ENABLED", "RH_LIVE_ENABLED", "ELY_LIVE_ENABLED", "RH_SPOT_LIVE_ENABLED"):
        assert f'{flag} = env_bool("{flag}", True)' in cfg_src
    assert config.KALSHI_ENABLED is False
    assert config.KALSHI_LIVE_ENABLED is False
    assert config.RH_MR_ENABLED is False

    # Manual-only immutable withdrawal allow-list & secret names
    if env_config is not None:
        assert "RH_SPOT_FUNDING_ADDRESSES" in env_config.MANUAL_ONLY_KEYS
    for sec in ("RH_SPOT_BOT_PRIVATE_KEY", "HL_SPOT_PRIVATE_KEY"):
        assert sec in config.SECRET_ENV_NAMES


# ---------------------------------------------------------------- Wallets & Cross-Wallet Signing Guards
@pytest.mark.skipif(env_config is None, reason="private master-only env_config")
def test_create_wallet_rh_spot_and_hl_spot_distinct_0600_no_overwrite(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("# test env\n", encoding="utf-8")
    monkeypatch.setattr(config, "RH_BOT_ADDRESS", "")
    monkeypatch.setattr(config, "RH_SPOT_BOT_ADDRESS", "")
    monkeypatch.setattr(config, "ELY_BOT_ADDRESS", "")
    monkeypatch.setattr(config, "HYPERLIQUID_WALLET_ADDRESS", "")
    monkeypatch.setattr(config, "HL_SPOT_WALLET_ADDRESS", "")
    monkeypatch.setattr(config, "HL_SPOT_PRIVATE_KEY", "")
    monkeypatch.delenv("RH_SPOT_BOT_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("RH_SPOT_BOT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_SPOT_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HL_SPOT_WALLET_ADDRESS", raising=False)

    r1 = env_config.create_wallet("rh_spot", env_path=env_file)
    r2 = env_config.create_wallet("hl_spot", env_path=env_file)
    assert r1["address"].lower() != r2["address"].lower()
    mode = stat.S_IMODE(os.stat(env_file).st_mode)
    assert mode == 0o600

    # Refuses overwrite once set
    with pytest.raises(env_config.WalletExistsError, match="already"):
        env_config.create_wallet("rh_spot", env_path=env_file)
    with pytest.raises(env_config.WalletExistsError, match="already"):
        env_config.create_wallet("hl_spot", env_path=env_file)


def test_spot_guard_refuses_memecoin_address_and_blank_address_derived_key(monkeypatch):
    k_meme, a_meme = _new_eth_key_and_addr()
    k_spot, a_spot = _new_eth_key_and_addr()

    # Case 1: RH_BOT_ADDRESS set and matches RH_SPOT_BOT_ADDRESS
    monkeypatch.setenv("RH_SPOT_BOT_PRIVATE_KEY", k_meme)
    monkeypatch.setattr(config, "RH_SPOT_BOT_ADDRESS", a_meme)
    monkeypatch.setattr(config, "RH_BOT_ADDRESS", a_meme)
    monkeypatch.delenv("RH_BOT_PRIVATE_KEY", raising=False)
    with pytest.raises(spot_guard.SigningRefused, match="separate from the memecoin wallet"):
        spot_guard.pinned_key()

    # Case 2: RH_BOT_ADDRESS blank, RH_BOT_PRIVATE_KEY derives to same address as RH Spot
    monkeypatch.setattr(config, "RH_BOT_ADDRESS", "")
    monkeypatch.setenv("RH_BOT_PRIVATE_KEY", k_meme)
    with pytest.raises(spot_guard.SigningRefused, match="separate from the memecoin wallet"):
        spot_guard.pinned_key()

    # Case 3: Distinct keys succeed
    monkeypatch.setenv("RH_SPOT_BOT_PRIVATE_KEY", k_spot)
    monkeypatch.setattr(config, "RH_SPOT_BOT_ADDRESS", a_spot)
    key_out, addr_out = spot_guard.pinned_key()
    assert addr_out == a_spot.lower()
    assert len(key_out) == 32

    # check_withdrawal enforces immutable RH_SPOT_FUNDING_ADDRESSES
    _, dest = _new_eth_key_and_addr()
    _, bad_dest = _new_eth_key_and_addr()
    monkeypatch.setattr(config, "RH_SPOT_FUNDING_ADDRESSES", [dest])
    fake_rpc = SimpleNamespace(chain=lambda: config.RH_EXPECTED_CHAIN_ID)
    with pytest.raises(spot_guard.SigningRefused, match="RH_SPOT_FUNDING_ADDRESSES"):
        spot_guard.check_withdrawal(fake_rpc, bad_dest)
    wk, wa = spot_guard.check_withdrawal(fake_rpc, dest)
    assert wa == a_spot.lower() and len(wk) == 32


# ---------------------------------------------------------------- Training Wheels & Impact-Safe Sizing
def test_training_wheels_blocks_executor_buys_without_intent_or_circuit_failure(db_conn, monkeypatch):
    _wipe_rh_spot_db()
    try:
        # No deployable model -> can_trade_live is False
        monkeypatch.setattr(mr_1h, "latest_current", lambda conn, require_deployable=False: None)
        fake_wallet = SimpleNamespace(
            lock=threading.Lock(),
            rpc=SimpleNamespace(chain=lambda: config.RH_EXPECTED_CHAIN_ID),
            address="0x" + "1" * 40,
        )
        ex = RhSpotExecutor(fake_wallet, start=False, recover=False)
        req = RhRequest(
            kind="buy",
            token="0x" + "a" * 40,
            quote_asset="0x" + "0" * 40,
            amount_in=10**16,
            slippage_bps=100.0,
            decision_id=1,
        )
        res = ex._execute(req)
        ex._circuit(res)
        assert res.ok is False and "training wheels" in res.error.lower() and res.retryable is False
        with transaction() as conn:
            assert int(conn.execute("SELECT count(*) AS n FROM rh_spot_intents").fetchone()["n"]) == 0
            c6 = rails.load_circuit(conn, rails.RH_SPOT_CIRCUIT)
            assert c6.fail_count == 0 and c6.tripped is False
    finally:
        _wipe_rh_spot_db()


def test_spot_live_size_rejects_nan_inf_and_enforces_capital_and_position_caps(monkeypatch):
    monkeypatch.setattr(config, "RH_MR_SIZE_SOL_EQ", 0.2)
    monkeypatch.setattr(config, "RH_ETH_PER_SOL", 0.05)
    monkeypatch.setattr(config, "MAX_POOL_SHARE", 0.02)
    monkeypatch.setattr(config, "RH_MIN_POSITION_ETH", 0.001)
    monkeypatch.setattr(config, "RH_GAS_RESERVE_ETH", 0.005)
    monkeypatch.setattr(config, "RH_SPOT_CAPITAL_ETH", 0.02)
    monkeypatch.setattr(config, "RH_MR_MAX_POSITIONS", 2)

    mir = object.__new__(spot_live.RhSpotLiveMirror)
    # Normal valid call: target 0.2 * 0.05 = 0.01 ETH, pool cap 0.02 * 10 = 0.2 ETH
    sz, why = mir._size({}, 0.0, None, 1.0, cash=0.1, resq=10.0, n_open=0, open_exposure=0.0)
    assert math.isclose(sz, 0.01, rel_tol=1e-12) and "fixed" in why

    # NaN / inf / non-positive rejected safely
    for bad_rq in (float("nan"), float("inf"), -1.0, 0.0, None):
        s, w = mir._size({}, 0.0, None, 1.0, cash=0.1, resq=bad_rq, n_open=0, open_exposure=0.0)
        assert s == 0.0 and w
    for bad_cash in (float("nan"), float("-inf"), float("inf")):
        s, w = mir._size({}, 0.0, None, 1.0, cash=bad_cash, resq=10.0, n_open=0, open_exposure=0.0)
        assert s == 0.0 and w
    s_nan_exp, _ = mir._size({}, 0.0, None, 1.0, cash=0.1, resq=10.0, n_open=0, open_exposure=float("nan"))
    assert s_nan_exp == 0.0

    # Pool share cap
    s_pool, _ = mir._size({}, 0.0, None, 1.0, cash=0.1, resq=0.25, n_open=0, open_exposure=0.0)
    assert math.isclose(s_pool, 0.005, rel_tol=1e-12)

    # Capital cap (0.015 open + 0.01 > 0.02 cap)
    s_cap, w_cap = mir._size({}, 0.0, None, 1.0, cash=0.1, resq=10.0, n_open=1, open_exposure=0.015)
    assert s_cap == 0.0 and w_cap

    # Gas reserve cap
    s_gas, w_gas = mir._size({}, 0.0, None, 1.0, cash=0.008, resq=10.0, n_open=0, open_exposure=0.0)
    assert s_gas == 0.0 and w_gas

    # Max positions cap
    s_pos, w_pos = mir._size({}, 0.0, None, 1.0, cash=0.1, resq=10.0, n_open=2, open_exposure=0.0)
    assert s_pos == 0.0 and w_pos


# ---------------------------------------------------------------- Live RH Spot Visibility & Watchers
def test_has_open_rh_spot_keeps_safety_and_watchers_alive_when_disabled(db_conn, monkeypatch):
    _wipe_rh_spot_db()
    monkeypatch.setattr(config, "RH_ENABLED", False)
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", False)
    try:
        assert live_first.has_open_rh_spot() is False
        assert safety._show_rh_spot() is False
        assert rails.RH_SPOT_CIRCUIT not in safety._circuits()

        with transaction() as conn:
            conn.execute(
                "INSERT INTO positions (book, mint, qty, cost_sol, status, opened_at) "
                "VALUES ('live_rh_spot', '0xspotopen', 1.0, 0.01, 'open', now())"
            )
        assert live_first.has_open_rh_spot() is True
        assert safety._show_rh_spot() is True
        assert rails.RH_SPOT_CIRCUIT in safety._circuits()
        assert "rh_spot" in safety._chains()
    finally:
        _wipe_rh_spot_db()


def test_safety_withdraw_supports_rh_spot_chain(console, monkeypatch):
    _, dest = _new_eth_key_and_addr()
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_FUNDING_ADDRESSES", [dest])
    safety.wallet_summary.cache_clear()
    safety.withdraw_limits.cache_clear()
    with safety._WD:
        safety._WD_USED.clear()
    with transaction() as conn:
        conn.execute("DELETE FROM ui_settings WHERE key = %s", (safety._WD_USED_KEY,))

    sent = []
    lim = {"balance": 2 * 10**18, "fee": 21_000 * 10**9, "keep": 0, "n_open": 0, "max": 2 * 10**18 - 21_000 * 10**9, "to_balance": 0}
    monkeypatch.setattr(wallets, "withdraw_blockers", lambda c: [])
    monkeypatch.setattr(wallets, "summary", lambda c: {"chain": c, "unit": "ETH", "address": "0x" + "2" * 40, "native": 2.0, "error": None,
                                                       "n_open": 0, "positions": 0.0, "marked_at": None, "price_usd": 3000.0, "price_at": None,
                                                       "native_usd": 6000.0, "positions_usd": 0.0, "total_usd": 6000.0})
    monkeypatch.setattr(wallets, "limits", lambda c, to: dict(lim))
    monkeypatch.setattr(wallets, "withdraw", lambda c, amt, to: sent.append((c, amt, to)) or {"status": "confirmed", "tx": "0xabc", "amount": amt, "to": to})

    r = console.act("safety.withdraw", {"chain": "rh_spot", "to": dest, "amount": 0.25, "opening": "rh-spot-wd-0001"})
    assert r.status_code == 200 and sent == [("rh_spot", 0.25, dest)]
    assert r.json()["result"]["unit"] == "ETH"


# ---------------------------------------------------------------- HL Spot Wallet Shifted Index-71 Fix
def test_hl_spot_wallet_summary_joins_shifted_ctxs_by_coin(monkeypatch):
    safety.hl_spot_wallet_summary.cache_clear()
    _, addr = _new_eth_key_and_addr()
    monkeypatch.setattr(config, "HL_API_URL", "https://hl-test.example/info")
    universe = [{"name": f"@{i}", "tokens": [i, 0], "index": i} for i in range(1, 72)]
    universe.append({"name": "@107", "tokens": [150, 0], "index": 107})
    tokens = [{"name": "USDC", "index": 0, "szDecimals": 8, "weiDecimals": 8}]
    tokens.extend({"name": f"T{i}", "index": i, "szDecimals": 2, "weiDecimals": 8} for i in range(1, 72))
    tokens.append({"name": "HYPE", "index": 150, "szDecimals": 2, "weiDecimals": 8})
    # Deliberately shift ctxs so @106 sits before @107 at universe's positional index
    ctxs = [{"coin": f"@{i}", "markPx": "1.0", "midPx": "1.0", "dayNtlVlm": "1000"} for i in range(1, 72)]
    ctxs.append({"coin": "@106", "markPx": "1.23", "midPx": "1.23", "dayNtlVlm": "1000"})
    ctxs.append({"coin": "@107", "markPx": "42.50", "midPx": "42.50", "dayNtlVlm": "5000000"})

    seen_urls = []

    def fake_post(self, url, json=None, timeout=None):
        seen_urls.append(url)
        req = httpx.Request("POST", url)
        typ = (json or {}).get("type")
        if typ == "spotClearinghouseState":
            return httpx.Response(200, request=req, json={"balances": [{"coin": "USDC", "total": "100", "hold": "0"}, {"coin": "HYPE", "total": "2", "hold": "0.5"}]})
        if typ == "spotMetaAndAssetCtxs":
            return httpx.Response(200, request=req, json=[{"tokens": tokens, "universe": universe}, ctxs])
        if typ == "openOrders":
            return httpx.Response(200, request=req, json=[])
        return httpx.Response(404, request=req, text="unexpected")

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    out = safety.hl_spot_wallet_summary(addr)
    assert all(u == "https://hl-test.example/info" for u in seen_urls)
    assert out["error"] is None
    assert math.isclose(out["positions_usd"], 85.0, rel_tol=1e-9)
    assert math.isclose(out["total_usd"], 185.0, rel_tol=1e-9)


# ---------------------------------------------------------------- Spot Console APIs & Home Facet
def test_spot_apis_capital_entry_sl_aggregates_and_backfill_validation(db_conn, console, monkeypatch):
    _wipe_rh_spot_db()
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "HL_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_CAPITAL_ETH", 3.5)
    monkeypatch.setattr(config, "RH_MR_STOP_LOSS_FRAC", 0.05)
    monkeypatch.setattr(runtime, "sup", lambda: SimpleNamespace(alive=lambda _name: False))
    try:
        # _rh_book_summary uses RH_SPOT_CAPITAL_ETH for paper_rh_mr
        bs = spot._rh_book_summary("paper_rh_mr")
        assert math.isclose(bs["capital"], 3.5, rel_tol=1e-12)

        # Open position joins entry decision stop_loss_frac (including explicit 0.0 -> None)
        test_run_id = "00000000-0000-4000-8000-000000000099"
        with transaction() as conn:
            bid = conn.execute(
                "INSERT INTO beats (run_id, ts, beat_no, n_slots_active, notes) VALUES (%s, now(), 1, 0, '{\"book\":\"paper_rh_mr\"}') RETURNING id",
                (test_run_id,),
            ).fetchone()["id"]
            d_zero = conn.execute(
                "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced, reason, detail) "
                "VALUES (%s, %s, now(), '0xzero', '0xp1', 'rh_mr_entry', 0.01, false, 't', %s) RETURNING id",
                (bid, test_run_id, json.dumps({"book": "paper_rh_mr", "stop_loss_frac": 0.0})),
            ).fetchone()["id"]
            d_sl = conn.execute(
                "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced, reason, detail) "
                "VALUES (%s, %s, now(), '0xsl12', '0xp2', 'rh_mr_entry', 0.01, false, 't', %s) RETURNING id",
                (bid, test_run_id, json.dumps({"book": "paper_rh_mr", "stop_loss_frac": 0.12})),
            ).fetchone()["id"]
            conn.execute(
                "INSERT INTO positions (book, mint, qty, cost_sol, status, opened_at, entry_decision_id) VALUES "
                "('paper_rh_mr', '0xzero', 1, 0.01, 'open', now(), %s), ('paper_rh_mr', '0xsl12', 1, 0.01, 'open', now(), %s)",
                (d_zero, d_sl),
            )
            # Closed trades: 3 rows, verify limit=1 still aggregates all 3
            conn.execute(
                "INSERT INTO positions (book, mint, qty, cost_sol, realized_sol, status, opened_at, closed_at, forced_exit_kind) VALUES "
                "('paper_rh_mr', '0xc1', 1, 0.1, 0.02, 'closed', now() - interval '2 hour', now(), 'mr_target'), "
                "('paper_rh_mr', '0xc2', 1, 0.1, -0.01, 'closed', now() - interval '1 hour', now(), 'stop_loss'), "
                "('paper_rh_mr', '0xc3', 1, 0.1, 0.03, 'closed', now() - interval '3 hour', now(), 'mr_target')"
            )
        opens = {p["mint"]: p for p in spot._rh_open_positions({"stop_loss_frac": 0.05})}
        assert opens["0xzero"]["stop_loss_frac"] is None
        assert math.isclose(opens["0xsl12"]["stop_loss_frac"], 0.12, rel_tol=1e-12)

        cs = spot._rh_closed_stats("paper_rh_mr", limit=1)
        assert len(cs["rows"]) == 1
        assert cs["summary"]["n"] == 3 and cs["summary"]["wins"] == 2
        assert math.isclose(cs["summary"]["pnl_eth"], 0.04, rel_tol=1e-9)

        # --pairs validation rejects flag injection, shell chars, spaces, and >200 entries
        for bad_pairs in ("--evil", "HYPE/USDC;rm", "HYPE USDC", ",".join(f"P{i}/USDC" for i in range(201))):
            with pytest.raises(ActionError) as exc:
                spot.hl_backfill({"pairs": bad_pairs})
            assert exc.value.status == 400

        # _hl_universe_latest sanitizes NaN/inf floats via _fin()
        monkeypatch.setattr(spot, "q", lambda sql, *a, **kw: [
            {"pair": "HYPE/USDC", "mark_px": float("nan"), "mid_px": float("inf"), "day_ntl_vlm": float("-inf"), "eligible": True}
        ])
        uni_rows = spot._hl_universe_latest(limit=500)
        assert uni_rows[0]["mark_px"] is None
        assert uni_rows[0]["mid_px"] is None
        assert uni_rows[0]["day_ntl_vlm"] is None

        # spot.data passes limit=500 to _hl_universe_latest
        seen_limit = {}
        monkeypatch.setattr(spot, "_hl_universe_latest", lambda limit=500: seen_limit.setdefault("limit", limit) and [
            {"pair": "HYPE/USDC", "mark_px": 10.0, "day_ntl_vlm": 1000.0, "eligible": True}
        ])
        monkeypatch.setattr(spot, "_hl_inventory", lambda: {"history": {}, "ws": {}, "total_mb": 0.0, "pairs": []})
        monkeypatch.setattr(spot, "q", lambda sql, *a, **kw: [])
        monkeypatch.setattr(spot, "setting", lambda k: ({}, None))
        d_hl = spot.data({"chain": "hl"})
        assert seen_limit["limit"] == 500
        assert d_hl["enabled"] is True
    finally:
        _wipe_rh_spot_db()


@pytest.mark.skipif(home is None, reason="private master-only ui.api.home")
def test_home_spot_facet_distinguishes_paper_from_collecting(db_conn, monkeypatch):
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "HL_SPOT_ENABLED", False)
    monkeypatch.setattr(config, "rh_spot_live_prerequisites_missing", lambda: [])
    monkeypatch.setattr(home, "q1", lambda sql, *a, **kw: {"n": 0, "pnl": 0.0, "wins": 0})
    dep_row = {"id": 1, "note": {"strategy": "rsi2_no_trend", "stop_loss_frac": 0.0}}

    monkeypatch.setattr(mr_1h, "enabled_state", lambda conn: (False, "default"))
    monkeypatch.setattr(mr_1h, "latest_current", lambda conn, require_deployable=False: dep_row)
    f_paper = home._spot_facet()
    assert f_paper["trading_label"] == "Paper" and f_paper["trading_color"] == "violet"

    monkeypatch.setattr(mr_1h, "latest_current", lambda conn, require_deployable=False: None)
    f_tw = home._spot_facet()
    assert f_tw["trading_label"] == "Training wheels" and f_tw["trading_color"] == "orange"

    monkeypatch.setattr(mr_1h, "enabled_state", lambda conn: (True, "ui"))
    monkeypatch.setattr(mr_1h, "latest_current", lambda conn, require_deployable=False: dep_row)
    f_live = home._spot_facet()
    assert f_live["trading_label"] == "Live" and f_live["trading_color"] == "green"

    # HL Spot only -> Collecting
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", False)
    monkeypatch.setattr(config, "HL_SPOT_ENABLED", True)
    monkeypatch.setattr("fly_trader.ui.state.setting", lambda k: ({}, None))
    f_col = home._spot_facet()
    assert f_col["trading_label"] == "Collecting" and f_col["trading_color"] == "blue"


def test_safety_check_includes_live_rh_spot_and_hl_spot_stream():
    assert "hl_spot_stream" in safety_check.WORKER_CHAINS
    assert safety_check.is_trading_worker("hl_spot_stream") is True
    src = Path(safety_check.__file__).read_text(encoding="utf-8")
    assert "live_rh_spot" in src
    assert "rh_spot_intents" in src
    assert "rh_spot_txs" in src


def test_wallets_live_on_safety_not_spot_overview(console, monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "HL_ENABLED", True)
    monkeypatch.setattr(config, "HL_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "HL_WALLET_ADDRESS", "0x" + "a" * 40)
    monkeypatch.setattr(config, "HL_SPOT_WALLET_ADDRESS", "0x" + "b" * 40)
    safety.wallet_summary.cache_clear()
    safety.hl_wallet_summary.cache_clear()
    safety.hl_spot_wallet_summary.cache_clear()
    monkeypatch.setattr(wallets, "summary", lambda c: {
        "chain": c, "unit": "SOL" if c == "sol" else "ETH", "address": None, "native": None, "error": None,
        "n_open": 0, "positions": 0.0, "marked_at": None, "price_usd": None, "price_at": None,
        "native_usd": None, "positions_usd": None, "total_usd": None,
    })
    monkeypatch.setattr(wallets, "address", lambda _c: None)
    monkeypatch.setattr(safety, "hl_wallet_summary", lambda addr: {
        "chain": "hyperliquid", "unit": "USDC", "address": addr, "native": 10.0, "error": None,
        "n_open": 0, "positions": 0.0, "marked_at": None, "price_usd": 1.0, "price_at": None,
        "native_usd": 10.0, "positions_usd": 0.0, "total_usd": 10.0,
        "perp_equity_usd": 10.0, "perp_withdrawable_usd": 10.0, "spot_usdc_free": 0.0, "open_orders": 0,
    })
    monkeypatch.setattr(safety, "hl_spot_wallet_summary", lambda addr: {
        "chain": "hl_spot", "unit": "USDC", "address": addr, "native": 25.0, "error": None,
        "n_open": 0, "positions": 0.0, "marked_at": None, "price_usd": 1.0, "price_at": None,
        "native_usd": 25.0, "positions_usd": 0.0, "total_usd": 25.0,
        "spot_usdc_free": 25.0, "spot_tokens_usd": 0.0, "spot_token_count": 0, "spot_holdings": [], "open_orders": 0,
    })

    # Spot overview topics must not embed/poll wallet cards
    monkeypatch.setattr(spot, "_hl_inventory", lambda: {"history": {}, "ws": {"n_days": 0, "earliest_day": None, "latest_day": None, "n_files": 0, "mb": 0.0}, "total_mb": 0.0, "pairs": []})
    ov_rh = spot.overview({"chain": "rh"})
    ov_hl = spot.overview({"chain": "hl"})
    assert "wallet" not in ov_rh
    assert "wallet" not in ov_hl

    # Safety & wallet must return all enabled wallets concurrently including Hyperliquid Perps & Spot
    chains = [c["chain"] for c in console.topic("safety.wallets").json()["chains"]]
    assert "hyperliquid" in chains and "hl_spot" in chains and "rh_spot" in chains

    # SpotOverview.tsx must not render inline wallet cards
    spot_tsx = (Path(__file__).resolve().parents[1] / "console" / "src" / "pages" / "SpotOverview.tsx").read_text(encoding="utf-8")
    assert "HL Spot wallet" not in spot_tsx
    assert "RH Spot wallet" not in spot_tsx
