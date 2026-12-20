"""Tests for drift-prevention, dead-bag sweep finalization, ATA deposit extraction, RPC coherency check,
and read-only live wallet visibility when signing is temporarily disabled."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from fly_trader import config, markets
from fly_trader.agent import fly_live
from fly_trader.chain import balances, rpc_check
from fly_trader.db.connection import transaction
from fly_trader.execution import broker_live, ledger
from fly_trader.execution.broker_live import FillResult
from fly_trader.execution.worker import ExecRequest, ExecutionWorker
from fly_trader.ui import state as ui_state


def test_tx_mint_deposit_extracts_rent_from_confirmed_tx():
    owner = "Owner11111111111111111111111111111111111111"
    mint = "Mint111111111111111111111111111111111111111"
    other = "Other11111111111111111111111111111111111111"
    tx = {
        "meta": {
            "preBalances": [5_000_000_000, 0, 1_000_000],
            "postBalances": [4_879_583_885, 767_350, 1_767_350],
            "preTokenBalances": [{"accountIndex": 2, "owner": other, "mint": mint, "uiTokenAmount": {"amount": "10"}}],
            "postTokenBalances": [
                {"accountIndex": 1, "owner": owner, "mint": mint, "uiTokenAmount": {"amount": "500"}},
                {"accountIndex": 2, "owner": other, "mint": mint, "uiTokenAmount": {"amount": "10"}},
            ],
        }
    }
    assert balances.tx_mint_deposit(tx, owner, mint) == 767_350
    assert balances.tx_mint_deposit(tx, owner, "MissingMint") == 0
    assert balances.tx_mint_deposit({}, owner, mint) is None


def test_broker_live_uses_tx_deposit_and_records_snapshot_drift(db_conn, monkeypatch):
    """When RPC returns identical pre/post snapshots, ATA rent must still come from the tx and drift must log a warning."""
    mint = f"M{uuid.uuid4().hex[:10]}"
    owner = "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi"
    rent = 767_350
    tx = {
        "transaction": {"message": {"accountKeys": [owner, "Ata111"]}},
        "meta": {
            "err": None,
            "fee": 5693,
            "preBalances": [4_650_657_177, 0],
            "postBalances": [4_530_241_062, rent],
            "preTokenBalances": [],
            "postTokenBalances": [{"accountIndex": 1, "owner": owner, "mint": mint, "uiTokenAmount": {"amount": "73671843166", "decimals": 6}}],
        },
    }
    stale = balances.Snapshot(lamports=4_650_657_177, tokens={}, ts=datetime.now(timezone.utc), decimals={}, deposits={})

    class _Rpc:
        def get_transaction(self, _sig):
            return tx

    class _Jup:
        def order(self, *_a, **_kw):
            return {"requestId": "r1", "transaction": "AA==", "lastValidBlockHeight": 100, "otherAmountThreshold": "1"}

        def execute(self, *_a, **_kw):
            return {"status": "Success", "signature": "sig1", "code": 0, "slot": 42, "totalInputAmount": "119643072"}

    class _Signer:
        def call(self, op, **_kw):
            if op == "pubkeys":
                return {"trading": owner}
            return {"tx": "AA==", "signature": "sig1"}

    monkeypatch.setattr(broker_live, "assert_signing_allowed", lambda: None)
    monkeypatch.setattr(broker_live, "static_program_ids", lambda _tx: [])
    monkeypatch.setattr(broker_live, "n_lookup_programs", lambda _tx: 0)
    monkeypatch.setattr(broker_live, "snapshot_balances", lambda _rpc, _pk: stale)
    monkeypatch.setattr(broker_live, "await_confirmation", lambda *_a, **_kw: ("confirmed", {"slot": 42}))

    b = broker_live.LiveBroker(rpc=_Rpc(), jup=_Jup(), signer=_Signer())
    with transaction() as conn:
        fr = b.swap(conn, decision_id=None, book="live", side="buy", mint=mint, amount_in=119_643_072,
                    slippage_bps=100, max_slippage_bps=300, step_bps=50, decimals=6)
        assert fr.ok
        assert fr.deposit_lamports == rent
        assert fr.lamports_delta == -119_648_765  # -(120_416_115 - 767_350)
        assert fr.fee_lamports == 5693
        ev = conn.execute("SELECT level, message FROM events WHERE source = 'broker_live' AND detail->>'signature' = 'sig1'").fetchall()
        assert any("snapshot drift" in r["message"] for r in ev)
        conn.execute("DELETE FROM events WHERE detail->>'signature' = 'sig1'")
        conn.execute("DELETE FROM fills WHERE order_id = %s", (fr.order_id,))
        conn.execute("DELETE FROM orders WHERE id = %s", (fr.order_id,))


def test_worker_records_fees_and_finalizes_full_dead_bag_sweep(db_conn):
    mint = f"M{uuid.uuid4().hex[:10]}"
    buy_fee, sell_fee = 5693, 5835
    with transaction() as conn:
        conn.execute("UPDATE circuit_state SET kill_switch = false, tripped = false, entries_paused = false, fail_count = 0 WHERE id = 1")
        pid = ledger.open_position(conn, book="live", mint=mint, pool=None, qty_raw=1_000_000, cost_sol=0.2,
                                   entry_price=2e-7, decision_id=None, fees_sol=buy_fee / 1e9)
        ledger.close_position(conn, position_id=pid, exit_price=0.0, proceeds_sol=0.0, fees_sol=0.0,
                              decision_id=None, forced_kind="dead_bag", ts=datetime(2026, 12, 20, 7, 36, tzinfo=timezone.utc))

    class _FakeBroker:
        def swap(self, *_a, **_kw):
            return FillResult(True, None, None, "sig_sw", "confirmed", 0, None, -1_000_000, 411_522_445, 4.11522445e-4, 1, 0, {}, sell_fee)

    w = ExecutionWorker(_FakeBroker())
    try:
        r = w._execute(ExecRequest(decision_id=None, mint=mint, pool=None, side="sell", amount_in=1_000_000,
                                   slippage_bps=500, max_slippage_bps=500, decimals=6, forced_kind="dead_bag_sweep"))
        assert r.ok and r.position_id == pid and r.closed
        with transaction() as conn:
            p = conn.execute("SELECT status, forced_exit_kind, exit_price, closed_at, realized_sol, fees_sol FROM positions WHERE id = %s", (pid,)).fetchone()
        assert p["status"] == "closed"
        assert p["forced_exit_kind"] == "dead_bag_sweep"
        assert p["exit_price"] == pytest.approx(4.11522445e-4)
        assert p["closed_at"] > datetime(2026, 12, 20, 7, 36, tzinfo=timezone.utc)
        assert p["realized_sol"] == pytest.approx(0.411522445 - 0.2)  # fees already inside balance delta, never double-subtracted
        assert p["fees_sol"] == pytest.approx((buy_fee + sell_fee) / 1e9)
    finally:
        w.stop()
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint = %s", (mint,))


def test_fly_live_does_not_write_off_position_during_signer_outage(db_conn):
    mint = f"M{uuid.uuid4().hex[:10]}"
    m1 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)

    class _W:
        on_done = None
        emptied: set[str] = set()
        def pending(self): return set()
        def stop(self): pass

    mirror = fly_live.LiveMirror(7200.0, broker=SimpleNamespace(rpc=None, pubkey="PK"), worker=_W())
    with transaction() as conn:
        pid = ledger.open_position(conn, book="live", mint=mint, pool=None, qty_raw=1000, cost_sol=0.1,
                                   entry_price=1e-4, decision_id=None, fees_sol=0.0, ts=m1 - timedelta(hours=7))
        conn.execute("INSERT INTO orders (book, ts, side, input_mint, output_mint, status, error) VALUES ('live', %s, 'sell', %s, %s, 'sign_refused', 'policy: drift')",
                     (m1 - timedelta(hours=1), mint, config.WSOL_MINT))
        p = ledger.open_positions(conn, "live")[-1]
        assert mirror._is_unsellable(conn, p) is False
        # Once a genuine market/chain failure occurs, dead-bag write-off is allowed again
        conn.execute("INSERT INTO orders (book, ts, side, input_mint, output_mint, status, error) VALUES ('live', %s, 'sell', %s, %s, 'order_error', 'no route')",
                     (m1 - timedelta(minutes=30), mint, config.WSOL_MINT))
        assert mirror._is_unsellable(conn, p) is True
        conn.execute("DELETE FROM events WHERE source = 'fly_live' AND detail->>'mint' = %s", (mint,))
        conn.execute("DELETE FROM orders WHERE input_mint = %s", (mint,))
        conn.execute("DELETE FROM positions WHERE id = %s", (pid,))


def test_fly_live_reconcile_detects_drift_without_mutating_positions(db_conn):
    mint = f"M{uuid.uuid4().hex[:10]}"
    now = datetime(2026, 12, 20, 12, 50, tzinfo=timezone.utc)

    class _W:
        on_done = None
        emptied: set[str] = set()
        def pending(self): return set()
        def stop(self): pass

    mirror = fly_live.LiveMirror(7200.0, broker=SimpleNamespace(rpc=None, pubkey="PK"), worker=_W())
    with transaction() as conn:
        prev_rec = conn.execute("SELECT value FROM ui_settings WHERE key = 'sol_reconcile'").fetchone()
        beat = conn.execute("INSERT INTO beats (beat_no) VALUES (9999991) RETURNING id").fetchone()["id"]
        pid = ledger.open_position(conn, book="live", mint=mint, pool=None, qty_raw=1_000_000, cost_sol=0.1,
                                   entry_price=1e-7, decision_id=None, fees_sol=0.0, ts=now - timedelta(hours=1))
        conn.execute("INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) "
                     "VALUES (%s, 'live', %s, 4.5, 0.1, 0, 4.6, 5.0, 0.08, 0.1, 1)", (beat, now - timedelta(minutes=2)))
        snap = balances.Snapshot(lamports=4_900_000_000, tokens={}, ts=now, decimals={}, deposits={})
        rep = mirror.reconcile(conn, snap=snap, now=now)
        assert rep["ok"] is False
        assert rep["sol_gap"] == pytest.approx(0.4)
        assert [m["mint"] for m in rep["missing_mints"]] == [mint]
        # Must NOT auto-close the position from a single RPC snapshot
        assert conn.execute("SELECT status FROM positions WHERE id = %s", (pid,)).fetchone()["status"] == "open"
        conn.execute("DELETE FROM events WHERE source = 'fly_live' AND message LIKE 'wallet reconcile drift:%'")
        conn.execute("DELETE FROM wealth_marks WHERE beat_id = %s AND book = 'live'", (beat,))
        conn.execute("DELETE FROM beats WHERE id = %s", (beat,))
        conn.execute("DELETE FROM positions WHERE id = %s", (pid,))
        if prev_rec is None:
            conn.execute("DELETE FROM ui_settings WHERE key = 'sol_reconcile'")
        else:
            conn.execute("UPDATE ui_settings SET value = %s WHERE key = 'sol_reconcile'", (json.dumps(prev_rec["value"]),))


def test_fly_live_reconcile_ignores_sub_half_percent_closed_dust(db_conn):
    mint = f"M{uuid.uuid4().hex[:10]}"
    now = datetime(2026, 12, 20, 13, 20, tzinfo=timezone.utc)

    class _W:
        on_done = None
        emptied: set[str] = set()
        def pending(self): return set()
        def stop(self): pass

    mirror = fly_live.LiveMirror(7200.0, broker=SimpleNamespace(rpc=None, pubkey="PK"), worker=_W())
    with transaction() as conn:
        prev_rec = conn.execute("SELECT value FROM ui_settings WHERE key = 'sol_reconcile'").fetchone()
        beat = conn.execute("INSERT INTO beats (beat_no) VALUES (9999992) RETURNING id").fetchone()["id"]
        pid = ledger.open_position(conn, book="live", mint=mint, pool=None, qty_raw=278_689_863_960, cost_sol=0.05,
                                   entry_price=1.8e-7, decision_id=None, fees_sol=0.0, ts=now - timedelta(days=24))
        ledger.close_position(conn, position_id=pid, exit_price=1.9e-7, proceeds_sol=0.053, fees_sol=0.0,
                              decision_id=None, forced_kind="crash", ts=now - timedelta(days=24))
        conn.execute("INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) "
                     "VALUES (%s, 'live', %s, 4.917610914, 0, 0, 4.917610914, 6.16, 0.20, 0, 0)", (beat, now - timedelta(minutes=1)))
        # 1,716,794 / 278,689,863,960 = 0.0006% dust
        snap = balances.Snapshot(lamports=4_917_610_914, tokens={mint: 1_716_794}, ts=now, decimals={}, deposits={})
        rep = mirror.reconcile(conn, snap=snap, now=now)
        assert rep["ok"] is True
        assert rep["stray_mints"] == []
        assert rep["sol_gap"] == pytest.approx(0.0)
        # Significant leftover (> 0.5%) still flags as stray
        snap_big = balances.Snapshot(lamports=4_917_610_914, tokens={mint: 5_000_000_000}, ts=now, decimals={}, deposits={})
        rep_big = mirror.reconcile(conn, snap=snap_big, now=now)
        assert rep_big["ok"] is False
        assert [s["mint"] for s in rep_big["stray_mints"]] == [mint]
        conn.execute("DELETE FROM events WHERE source = 'fly_live' AND message LIKE 'wallet reconcile drift:%'")
        conn.execute("DELETE FROM wealth_marks WHERE beat_id = %s AND book = 'live'", (beat,))
        conn.execute("DELETE FROM beats WHERE id = %s", (beat,))
        conn.execute("DELETE FROM positions WHERE id = %s", (pid,))
        if prev_rec is None:
            conn.execute("DELETE FROM ui_settings WHERE key = 'sol_reconcile'")
        else:
            conn.execute("UPDATE ui_settings SET value = %s WHERE key = 'sol_reconcile'", (json.dumps(prev_rec["value"]),))


def test_rpc_coherency_check_catches_balance_drift_and_ghost_ata():
    wallet = "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi"
    ghost = "8qbHbw2BbbTHBW1sbeqakYXVKRQM8Ne7pLK7m6CVfeR"
    mint = "CktRuQ2mttgRGkXJtyksdKHjUdc2C4TgDzyB98oEzy8"

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        url = str(req.url)
        m = body["method"]
        if m == "getSlot":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": 1000 if "ref" in url else 998})
        if m == "getBalance":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": 4_916_081_214 if "ref" in url else 4_850_000_000}})
        if m == "getTokenAccountsByOwner":
            prog = body["params"][1]["programId"]
            if "tgt" in url and prog == rpc_check.TOKEN_2022_PROGRAM_ID:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": [{
                    "pubkey": ghost,
                    "account": {"lamports": 767_350, "data": {"parsed": {"info": {"mint": mint, "tokenAmount": {"amount": "0"}}}}},
                }]}})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": []}})
        if m == "getMultipleAccounts":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": [
                {"lamports": 4_850_000_000}, {"lamports": 767_350}
            ]}})
        if m == "simulateTransaction":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": {
                "err": None,
                "accounts": [{"lamports": 4_916_081_214}, None],
            }}})
        raise AssertionError(f"unexpected {url} {m}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    rep = rpc_check.check_coherency("http://tgt", wallet, ref_url="http://ref", client=client)
    assert rep["ok"] is False
    assert rep["balance_diff_lamports"] == 4_850_000_000 - 4_916_081_214
    assert rep["ghost_accounts"] == [ghost]
    assert len(rep["sim_mismatches"]) == 2


def test_funded_live_wallet_stays_visible_readonly_when_signing_disabled(monkeypatch):
    from fly_trader.chain import cluster_guard
    from fly_trader.ui import runtime

    class _Sup:
        def status(self):
            return {"runner": {"alive": True}, "pumpstream": {"alive": True}, "train": {"alive": False}}

    monkeypatch.setattr(runtime, "sup", lambda: _Sup())
    monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", True)
    monkeypatch.setattr(cluster_guard, "signing_allowed", lambda: False)
    monkeypatch.setattr(ui_state, "setting", lambda key: ({"ok": False, "sol_gap": 0.45, "missing_mints": [], "dead_bag_held": [{"mint": "X"}]}, None) if key == "sol_reconcile" else ({}, None))
    monkeypatch.setattr(ui_state, "q1", lambda sql, params=None: ({"n": 1} if "count(*)" in sql else {"1": 1} if "wealth_marks" in sql else {}))
    monkeypatch.setattr(ui_state, "external_workers", lambda: frozenset())
    monkeypatch.setattr(ui_state, "loaded_model", lambda _m: None)
    monkeypatch.setattr(ui_state, "latest_snapshot", lambda *_a, **_kw: None)

    st = ui_state.system_state(markets.SOL)
    assert st["live_money"] is False
    assert st["live_wallet"] is True
    assert st["signing"] is False
    assert st["money_book"] == "live"
    assert st["live_open"] == 1
    ws = {w["key"]: w for w in ui_state.memecoin_widgets()}
    assert ws["money"]["value"] == "Live · read-only"
    assert ws["reconcile"]["value"] == "Drift detected"

