"""Verification tests for WS-C audit fixes (runtime engines, timing, execution, DB, and ops)."""
from __future__ import annotations

import base64
import json
import math
import os
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import MessageV0, to_bytes_versioned
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import TransferParams, transfer
from solders.transaction import VersionedTransaction

from fly_trader import config, markets
from fly_trader.agent import crash_exit, fly_live, fly_session, handover, live_first, live_mirror, minute_engine, paper_trading, rails, selector_session, sizing
from fly_trader.chain.balances import Snapshot
from fly_trader.chain.signing import signer_index, transaction_id
from fly_trader.db import apilog, connection, schema
from fly_trader.db.connection import transaction
from fly_trader.execution import broker_live, broker_paper, ledger, worker
from fly_trader.ops import doctor, procs, reset, safety_check, supervisor

FAKE_DEX = "FakeDex111111111111111111111111111111111111"
MINT = "MintAudit111111111111111111111111111111111"


class _RawSigner:
    def __init__(self, kp: Keypair):
        self.kp = kp

    def call(self, method, **kw):
        if method == "pubkeys":
            return {"trading": str(self.kp.pubkey())}
        if method == "sign_swap":
            tx = VersionedTransaction.from_bytes(base64.b64decode(kw["tx"]))
            idx = signer_index(tx, self.kp.pubkey())
            sigs = list(tx.signatures)
            sigs[idx] = self.kp.sign_message(to_bytes_versioned(tx.message))
            b64 = base64.b64encode(bytes(VersionedTransaction.populate(tx.message, sigs))).decode()
            return {"tx": b64, "signature": transaction_id(b64)}
        if method == "close_atas":
            return [{"tx": "signed-close", "last_valid_block_height": 150}]
        raise AssertionError(method)


def _unsigned_tx_b64(kp: Keypair) -> str:
    ixs = [
        transfer(TransferParams(from_pubkey=kp.pubkey(), to_pubkey=Pubkey.new_unique(), lamports=1)),
        Instruction(Pubkey.from_string(FAKE_DEX), b"\x09", [AccountMeta(kp.pubkey(), True, True)]),
    ]
    msg = MessageV0.try_compile(kp.pubkey(), ixs, [], Hash.new_unique())
    return base64.b64encode(bytes(VersionedTransaction.populate(msg, [Signature.default()]))).decode()


class _FakeRpc:
    def __init__(self, height: int = 100):
        self.height = height
        self.lamports = 2_000_000_000
        self.tokens: dict[str, int] = {}
        self.statuses: list = []
        self.landed: set[str] = set()
        self.snap_calls = 0

    def get_block_height(self):
        return self.height

    def get_balance(self, pubkey):
        self.snap_calls += 1
        return self.lamports

    def get_token_accounts_by_owner(self, pubkey):
        return [{"address": f"ata-{m}", "mint": m, "amount": a, "decimals": 6, "lamports": 1_500_000} for m, a in self.tokens.items()]

    def get_signature_statuses(self, sigs):
        if self.statuses:
            return [self.statuses.pop(0)]
        return [{"err": None, "confirmationStatus": "confirmed", "slot": 10} if sigs[0] in self.landed else None]

    def get_transaction(self, sig):
        return None

    def get_mint_decimals(self, mint):
        return 6

    def send_transaction(self, tx):
        return f"closesig-{uuid.uuid4().hex[:10]}"


class _FakeJup:
    def __init__(self, kp: Keypair, order_override: dict | None = None, exec_resp: dict | None = None, rpc: _FakeRpc | None = None):
        self.kp = kp
        self.order_override = order_override or {}
        self.exec_resp = exec_resp
        self.rpc = rpc
        self.executes = 0

    def program_id_to_label(self):
        return {FAKE_DEX: "FakeDex"}

    def order(self, input_mint, output_mint, amount, taker=None, slippage_bps=None, exclude_routers="jupiterz"):
        base = {
            "transaction": _unsigned_tx_b64(self.kp),
            "requestId": str(uuid.uuid4()),
            "lastValidBlockHeight": "250",
            "signatureFeePayer": taker,
            "taker": taker,
            "router": "metis",
            "feeBps": 10,
            "inAmount": str(amount),
            "outAmount": "1000000",
            "otherAmountThreshold": str((1_000_000 * (10_000 - int(slippage_bps))) // 10_000),
            "slippageBps": slippage_bps,
        }
        base.update(self.order_override)
        return base

    def execute(self, signed_b64, request_id, lvbh=None):
        self.executes += 1
        sig = transaction_id(signed_b64)
        if self.rpc is not None:
            self.rpc.landed.add(sig)
        return self.exec_resp or {"status": "Success", "signature": sig, "slot": "10", "code": 0}


@pytest.fixture
def sol_live_env(db_conn, monkeypatch):
    monkeypatch.setattr(config, "SOLANA_CLUSTER", "mainnet-beta")
    monkeypatch.setattr(config, "LIVE_ENABLED", True)
    monkeypatch.setattr(config, "MAX_POSITION_SOL", 0.5)
    monkeypatch.setattr(config, "CAPITAL_SOL", 5.0)
    monkeypatch.setattr(config, "GAS_RESERVE_SOL", 0.3)
    monkeypatch.setattr(broker_live, "assert_signing_allowed", lambda: None)
    with transaction() as conn:
        before = dict(conn.execute("SELECT fail_count, tripped, kill_switch, kill_kind, kill_reason, peak_wealth, entries_paused, last_failure_ts FROM circuit_state WHERE id = 1").fetchone())
        conn.execute("UPDATE circuit_state SET fail_count = 0, tripped = false, kill_switch = false, kill_kind = NULL, kill_reason = NULL, entries_paused = false, last_failure_ts = NULL WHERE id = 1")
    yield
    with transaction() as conn:
        conn.execute(
            "UPDATE circuit_state SET fail_count=%(fail_count)s, tripped=%(tripped)s, kill_switch=%(kill_switch)s, "
            "kill_kind=%(kill_kind)s, kill_reason=%(kill_reason)s, peak_wealth=%(peak_wealth)s, "
            "entries_paused=%(entries_paused)s, last_failure_ts=%(last_failure_ts)s WHERE id = 1",
            before,
        )


# ---- C-02 & H-09: broker_live validation, separate order conns, unverified buy pause, bounded processed wait ----
@pytest.mark.parametrize("bad_override", [
    {"otherAmountThreshold": None},
    {"otherAmountThreshold": "not-a-num"},
    {"otherAmountThreshold": "0"},
    {"otherAmountThreshold": "-5"},
    {"otherAmountThreshold": "500000"},   # below outAmount * (1 - slippage_bps/10000)
    {"signatureFeePayer": ""},
    {"signatureFeePayer": None},
    {"gasless": True},
])
def test_broker_live_order_validation_fails_closed_without_snapshot(db_conn, sol_live_env, bad_override):
    kp = Keypair()
    rpc = _FakeRpc()
    jup = _FakeJup(kp, order_override=bad_override)
    broker = broker_live.LiveBroker(rpc=rpc, jup=jup, signer=_RawSigner(kp))
    did = random.randrange(1 << 40)
    try:
        res = broker.swap(None, decision_id=did, book="live", side="buy", mint=MINT,
                          amount_in=10_000_000, slippage_bps=150, max_slippage_bps=300, step_bps=100, decimals=6)
        assert not res.ok and res.status == "order_error"
        assert jup.executes == 0
        assert rpc.snap_calls == 0  # pre_f deferred until after /order validation
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM orders WHERE decision_id = %s", (did,))


def test_broker_live_ref_price_checks_decimals_and_worst_case_min_out(db_conn, sol_live_env, monkeypatch):
    monkeypatch.setattr(config, "MAX_ENTRY_CHASE", 0.03)
    kp = Keypair()
    broker = broker_live.LiveBroker(rpc=_FakeRpc(), jup=_FakeJup(kp), signer=_RawSigner(kp))
    did = random.randrange(1 << 40)
    try:
        r_no_dec = broker.swap(None, decision_id=did, book="live", side="buy", mint=MINT,
                               amount_in=10_000_000, slippage_bps=150, max_slippage_bps=300, step_bps=100,
                               ref_price=0.01, decimals=None)
        assert not r_no_dec.ok and r_no_dec.status == "order_error"
        # outAmount gives px=0.01 (+2.04% <= 3% of 0.0098), but 150bps min_out worst_px=0.010152 (+3.59% > 3%)
        r_min_out = broker.swap(None, decision_id=did, book="live", side="buy", mint=MINT,
                                amount_in=10_000_000, slippage_bps=150, max_slippage_bps=300, step_bps=100,
                                ref_price=0.0098, decimals=6)
        assert not r_min_out.ok and r_min_out.status == "price_ran" and "min_out" in (r_min_out.error or "")
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM orders WHERE decision_id = %s", (did,))


def test_broker_live_unverified_buy_pauses_entries_and_orders_do_not_commit_caller_tx(db_conn, sol_live_env):
    kp = Keypair()
    rpc = _FakeRpc()
    jup = _FakeJup(kp, rpc=rpc)  # execute returns Success & confirms, but rpc balances never move -> unverified
    broker = broker_live.LiveBroker(rpc=rpc, jup=jup, signer=_RawSigner(kp))
    did = random.randrange(1 << 40)
    probe_mint = f"PROBE_{uuid.uuid4().hex[:8]}"
    try:
        with transaction() as conn:
            # Insert an uncommitted row on caller's connection, call broker.swap, then roll back caller's tx.
            conn.execute("INSERT INTO positions (book, mint, qty, cost_sol, status) VALUES ('paper_free', %s, 1, 0.1, 'open')", (probe_mint,))
            res = broker.swap(conn, decision_id=did, book="live", side="buy", mint=MINT,
                              amount_in=10_000_000, slippage_bps=150, max_slippage_bps=300, step_bps=100, decimals=6)
            assert not res.ok and res.fill_id is not None
            raise RuntimeError("force caller rollback")
    except RuntimeError as e:
        assert "force caller rollback" in str(e)
    finally:
        pass
    try:
        with transaction() as conn:
            assert conn.execute("SELECT 1 FROM positions WHERE mint = %s", (probe_mint,)).fetchone() is None
            assert conn.execute("SELECT 1 FROM orders WHERE decision_id = %s", (did,)).fetchone() is not None
            assert conn.execute("SELECT entries_paused FROM circuit_state WHERE id = 1").fetchone()["entries_paused"] is True
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fills WHERE order_id IN (SELECT id FROM orders WHERE decision_id = %s)", (did,))
            conn.execute("DELETE FROM orders WHERE decision_id = %s", (did,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'unverified_buy_pause'")


def test_await_confirmation_bounds_processed_wait(monkeypatch):
    monkeypatch.setattr(broker_live.time, "sleep", lambda s: None)
    proc = {"err": None, "confirmationStatus": "processed"}
    rpc = _FakeRpc(height=100)
    rpc.statuses = [proc, proc]
    rpc.get_block_height = lambda: 165  # > lvbh (100) + 64
    assert broker_live.await_confirmation(rpc, "sig", 100)[0] == "unknown"

    clock = {"t": 0.0}
    monkeypatch.setattr(broker_live.time, "monotonic", lambda: clock["t"])
    rpc2 = _FakeRpc(height=100)
    rpc2.statuses = [proc, proc, proc]
    orig_get = rpc2.get_signature_statuses

    def _adv(sigs):
        clock["t"] += 100.0
        return orig_get(sigs)

    rpc2.get_signature_statuses = _adv
    assert broker_live.await_confirmation(rpc2, "sig", 100)[0] == "unknown"


# ---- C-02 / H-10 / M-11: worker atomic booking, pause on failure, committed_lamports, take_emptied, notional cap, startup reconcile ----
def test_worker_atomic_booking_pause_on_failure_notional_cap_and_reconcile_startup(db_conn, sol_live_env, monkeypatch):
    mint = f"W_AUD_{uuid.uuid4().hex[:6]}"
    pending_fill = {
        "order_id": None, "book": "live", "signature": f"sig-{uuid.uuid4().hex[:8]}", "slot": 1,
        "mint": mint, "side": "buy", "token_delta": 1_000_000, "sol_delta_lamports": -100_000_000,
        "price_sol": 0.1, "fee_lamports": 5000, "platform_fee": None, "verified_by": "balance_delta",
        "pre": Snapshot(1_000_000_000, {}, {}), "post": Snapshot(900_000_000, {mint: 1_000_000}, {mint: 6}),
    }

    class _AtomicBroker:
        rpc = None

        def swap(self, conn, **kw):
            assert conn is None  # DB connection MUST be released during external swap
            return broker_live.FillResult(True, None, None, pending_fill["signature"], "confirmed", 0, None,
                                          1_000_000, -100_000_000, 0.1, 1, 0, {}, 5000, pending_fill=pending_fill)

        def book_fill(self, conn, payload):
            raise RuntimeError("simulated fill insert failure")

    w = worker.ExecutionWorker(_AtomicBroker(), threads=1)
    try:
        req = worker.ExecRequest(None, mint, "P", "buy", 100_000_000, 150, 300, 6, size_sol=0.1)
        assert w.submit(req)
        deadline = time.time() + 5
        while not (res := w.drain()) and time.time() < deadline:
            time.sleep(0.02)
        assert res and not res[0].ok
        with transaction() as conn:
            assert conn.execute("SELECT 1 FROM positions WHERE mint = %s", (mint,)).fetchone() is None
            assert conn.execute("SELECT entries_paused FROM circuit_state WHERE id = 1").fetchone()["entries_paused"] is True
    finally:
        w.stop(timeout=5)
        with transaction() as conn:
            conn.execute("DELETE FROM circuit_events WHERE kind = 'booking_failed_pause'")

    # Test MAX_DAILY_NOTIONAL_SOL enforcement
    monkeypatch.setattr(config, "MAX_DAILY_NOTIONAL_SOL", 0.05)
    w2 = worker.ExecutionWorker(_AtomicBroker(), threads=1)
    try:
        req2 = worker.ExecRequest(None, f"CAP_{uuid.uuid4().hex[:6]}", "P", "buy", 60_000_000, 150, 300, 6, size_sol=0.06)
        assert w2.submit(req2)
        deadline = time.time() + 5
        while not (res2 := w2.drain()) and time.time() < deadline:
            time.sleep(0.02)
        assert res2 and not res2[0].ok and "daily notional cap" in (res2[0].error or "")
    finally:
        w2.stop(timeout=5)

    # Test take_emptied & committed_lamports
    w3 = worker.ExecutionWorker(_AtomicBroker(), threads=1)
    try:
        w3.emptied.update({"M1", "M2"})
        assert w3.take_emptied() == {"M1", "M2"}
        assert w3.take_emptied() == set()
        assert w3.committed_lamports() == 0
    finally:
        w3.stop(timeout=5)

    # Test reconcile_startup pauses on unresolved order (isolate pre-existing test DB orders cleanly)
    with transaction() as conn:
        prior_orders = conn.execute(
            "SELECT id, status, error FROM orders WHERE book = 'live' AND ("
            "status IN ('created', 'ordered', 'submitted', 'confirming', 'executed', 'execute_error', 'unknown') "
            "OR (status = 'confirmed' AND NOT EXISTS ("
            "SELECT 1 FROM fills f WHERE f.order_id = orders.id AND f.verified_by IN ('balance_delta', 'balance_delta_despite_failed'))))"
        ).fetchall()
        conn.execute(
            "UPDATE orders SET status = 'expired' WHERE book = 'live' AND ("
            "status IN ('created', 'ordered', 'submitted', 'confirming', 'executed', 'execute_error', 'unknown') "
            "OR (status = 'confirmed' AND NOT EXISTS ("
            "SELECT 1 FROM fills f WHERE f.order_id = orders.id AND f.verified_by IN ('balance_delta', 'balance_delta_despite_failed'))))"
        )
        oid = conn.execute(
            "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, status, signature, last_valid_block_height) "
            "VALUES ('live', 'buy', %s, %s, 1000000, 'execute_error', %s, 999999) RETURNING id",
            (config.WSOL_MINT, mint, f"unsig-{uuid.uuid4().hex[:8]}"),
        ).fetchone()["id"]
        conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = 1")
    rpc = _FakeRpc(height=100)
    rpc.statuses = [{"err": None, "confirmationStatus": "processed"}]
    w4 = worker.ExecutionWorker(SimpleNamespace(rpc=rpc), threads=1)
    try:
        out = w4.reconcile_startup()
        assert out["paused"] is True and out["unresolved"] == 1
        with transaction() as conn:
            assert conn.execute("SELECT entries_paused FROM circuit_state WHERE id = 1").fetchone()["entries_paused"] is True
    finally:
        w4.stop(timeout=5)
        with transaction() as conn:
            conn.execute("DELETE FROM orders WHERE id = %s", (oid,))
            for r in prior_orders:
                conn.execute("UPDATE orders SET status = %s, error = %s WHERE id = %s", (r["status"], r["error"], r["id"]))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'startup_reconcile_pause'")


# ---- H-07: persistent ata_closes with FOR UPDATE SKIP LOCKED (no double credit) ----
def test_ata_closes_persisted_and_never_double_credited(db_conn, sol_live_env):
    owner = str(Keypair().pubkey())
    mint = f"ATA_{uuid.uuid4().hex[:8]}"
    sig = f"atasig-{uuid.uuid4().hex[:10]}"
    try:
        with transaction() as conn:
            pid = ledger.open_position(conn, book="live", mint=mint, pool=None, qty_raw=1000, cost_sol=0.1,
                                       entry_price=1e-4, decision_id=None, fees_sol=0.0, deposit_sol=0.0015)
            ledger.close_position(conn, position_id=pid, exit_price=1e-4, proceeds_sol=0.1, fees_sol=0.0, decision_id=None, forced_kind=None)
        broker_live._persist_ata_close(sig, {
            "owner": owner, "last_valid_block_height": 200,
            "accounts": [{"address": f"acct-{mint}", "mint": mint, "lamports": 1_500_000}],
        }, settling=False)
        rpc = _FakeRpc(height=100)
        rpc.landed.add(sig)
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda _: broker_live.settle_closes(rpc), range(4)))
        with transaction() as conn:
            ev_count = conn.execute("SELECT count(*) AS n FROM wallet_events WHERE kind = 'ata_closed' AND detail->>'signature' = %s", (sig,)).fetchone()["n"]
            row = conn.execute("SELECT status, settling FROM ata_closes WHERE signature = %s", (sig,)).fetchone()
            pos = conn.execute("SELECT realized_sol, deposit_refunded FROM positions WHERE id = %s", (pid,)).fetchone()
        assert ev_count == 1
        assert row["status"] == "confirmed" and row["settling"] is False
        assert pos["deposit_refunded"] is True
        assert pos["realized_sol"] == pytest.approx(-5_000 / 1e9)
    finally:
        broker_live._UNSETTLED.pop(sig, None)
        with transaction() as conn:
            conn.execute("DELETE FROM ata_closes WHERE signature = %s", (sig,))
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (owner,))
            conn.execute("DELETE FROM positions WHERE mint = %s", (mint,))


# ---- C-02: live_mirror._eligible_catchups excludes unverified, orphan balance_delta, unsettled orders ----
def test_eligible_catchups_excludes_unverified_orphan_and_unsettled(db_conn):
    m1 = datetime.now(timezone.utc)
    mints = [f"CU_{i}_{uuid.uuid4().hex[:5]}" for i in range(4)]
    paper_dids = []
    try:
        with transaction() as conn:
            for i, m in enumerate(mints):
                did = conn.execute("INSERT INTO decisions (ts, mint, kind, size_sol, detail) VALUES (%s, %s, 'fly_enter', 0.1, '{}') RETURNING id", (m1, m)).fetchone()["id"]
                paper_dids.append(did)
                conn.execute("INSERT INTO positions (book, mint, entry_decision_id, qty, cost_sol, status, opened_at) VALUES ('paper_fly', %s, %s, 100, 0.1, 'open', %s)", (m, did, m1))
            # mint 0: unverified fill
            conn.execute("INSERT INTO fills (book, mint, side, verified_by, ts) VALUES ('live', %s, 'buy', 'unverified', %s)", (mints[0], m1))
            # mint 1: orphan balance_delta fill lacking linked position
            conn.execute("INSERT INTO fills (book, mint, side, verified_by, ts) VALUES ('live', %s, 'buy', 'balance_delta', %s)", (mints[1], m1))
            # mint 2: unsettled order
            conn.execute("INSERT INTO orders (book, side, input_mint, output_mint, amount_in, status) VALUES ('live', 'buy', %s, %s, 1000, 'execute_error')", (config.WSOL_MINT, mints[2]))
            # mint 3: clean eligible candidate
            mirror = fly_live.LiveMirror(14400.0, broker=SimpleNamespace(rpc=None, pubkey="PK"), worker=SimpleNamespace(on_done=None))
            cands = [(m, {"paper_entry_id": d}) for m, d in zip(mints, paper_dids)]
            eligible = [m for m, _ in mirror._eligible_catchups(conn, m1, cands)]
        assert eligible == [mints[3]]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fills WHERE mint = ANY(%s)", (mints,))
            conn.execute("DELETE FROM orders WHERE output_mint = ANY(%s)", (mints,))
            conn.execute("DELETE FROM positions WHERE mint = ANY(%s)", (mints,))
            conn.execute("DELETE FROM decisions WHERE id = ANY(%s)", (paper_dids,))


# ---- C-03 / M-14: crash_exit rejects non-finite, splits pools, passes actual chain ----
def test_crash_exit_non_finite_and_actual_chain(monkeypatch):
    calls = []

    class _Pool:
        def submit(self, fn, *a):
            calls.append((fn.__name__, a))

    monkeypatch.setattr(crash_exit, "_SELL_POOL", _Pool())
    monkeypatch.setattr(crash_exit, "_REFRESH_POOL", _Pool())
    w = crash_exit.Watch()
    w.held = {"COIN": (1000.0, 1.0)}
    w.chain_of = {"COIN": "rh"}
    w.refreshed = 2000.0
    w.observe("COIN", float("nan"), 1.0, now=1010.0)
    w.observe("COIN", 1010.0, float("inf"), now=1010.0)
    w.observe("COIN", 1010.0, 0.5, now=float("nan"))
    assert calls == []
    w.observe("COIN", 1010.0, 0.7, now=1010.0)
    assert calls == [("_sell", ("COIN", 0.7, 1.0, True, "rh"))]


# ---- H-05: doctor.check_restart_safety delegates to safety_check.positions_near_exit ----
def test_doctor_delegates_to_safety_check(monkeypatch):
    seen = {}

    def _fake(workers=None, within_min=60, now=None, conn=None):
        seen.update(workers=workers, within_min=within_min, now=now, conn=conn)
        return {"safe": True, "delegated": True}

    monkeypatch.setattr(safety_check, "positions_near_exit", _fake)
    now = datetime(2026, 12, 27, 0, 0, tzinfo=timezone.utc)
    out = doctor.check_restart_safety(window_min=45, conn="C", now=now)
    assert out == {"safe": True, "delegated": True}
    assert seen == {"workers": None, "within_min": 45, "now": now, "conn": "C"}


# ---- H-08 / M-13: run_ready prioritizes up-to-date chains, only advances on success, seq wakeup, LiveClock non-blocking ----
def test_run_ready_up_to_date_first_and_only_advances_on_live_success(monkeypatch):
    calls = []
    sol = minute_engine.MinuteEngine([SimpleNamespace(name="sol_b", chain="sol")], market=markets.SOL)
    rh = minute_engine.MinuteEngine([SimpleNamespace(name="rh_b", chain="rh")], market=markets.RH)
    sol.last_minute = 660.0  # up-to-date for 720
    rh.last_minute = 540.0   # lagging: 600, 660 catch-up before 720
    monkeypatch.setattr(sol, "ready_through", lambda m1: 720.0)
    monkeypatch.setattr(rh, "ready_through", lambda m1: 720.0)
    monkeypatch.setattr(sol, "live_phase", lambda m, trade=True: calls.append(("sol", "live", m)) or (None, {"m": m}))
    monkeypatch.setattr(sol, "paper_phase", lambda ctx, out: calls.append(("sol", "paper")) or out)
    monkeypatch.setattr(rh, "run_minute", lambda m, trade=True: calls.append(("rh", "whole", m)) or {})
    monkeypatch.setattr(rh, "live_phase", lambda m, trade=True: calls.append(("rh", "live", m)) or (_ for _ in ()).throw(RuntimeError("boom")))
    minute_engine.run_ready([rh, sol], 720.0)
    assert calls[0] == ("sol", "live", 720.0)
    assert calls[1:3] == [("rh", "whole", 600.0), ("rh", "whole", 660.0)]
    assert sol.last_minute == 720
    assert rh.last_minute == 660  # NOT advanced past failed 720!


def test_live_first_seq_wakeup_and_live_clock_inflight_guard(monkeypatch):
    seq0 = live_first.published_seq()
    live_first.minute_published()
    assert live_first.wait_published(5.0, seq0) == seq0 + 1

    started = threading.Event()
    release = threading.Event()
    ticks = []

    def _slow(chain, m1_epoch):
        ticks.append((chain, m1_epoch))
        if chain == "sol":
            started.set()
            release.wait(5)

    clk = live_first.LiveClock([], ["sol", "rh"], live=False)
    monkeypatch.setattr(clk, "_tick", _slow)
    clk.tick(60.0)
    assert started.wait(2)
    clk.tick(120.0)  # sol still in flight -> skipped; rh runs!
    release.set()
    time.sleep(0.1)
    assert ("sol", 60.0) in ticks and ("sol", 120.0) not in ticks and ("rh", 60.0) in ticks


# ---- H-11 / H-25 / H-26 / H-28 / M-14: sizing, rails, fly_session, y_pred ----
def test_sizing_caps_and_non_finite_fail_closed():
    assert sizing.size_position(float("nan"), 0.0, [], 5.0, 5.0, 100.0)[0] == 0.0
    assert sizing.size_position(0.5, 0.0, [], 5.0, float("inf"), 100.0)[0] == 0.0
    s_neg, _ = sizing.size_position(0.5, 0.0, [], 5.0, 5.0, 100.0, flat=True, held_cost=-100.0)
    s_zero, _ = sizing.size_position(0.5, 0.0, [], 5.0, 5.0, 100.0, flat=True, held_cost=0.0)
    assert s_neg == s_zero  # held_cost clamped >= 0
    # Extreme moonshot capped at RANDOM_REMOVAL_CAP (3.0)
    r_big = np.r_[np.full(50, 100.0), np.full(50, -0.9)]
    r_cap = np.r_[np.full(50, sizing.RANDOM_REMOVAL_CAP), np.full(50, -0.9)]
    assert sizing.kelly_fraction(r_big) == sizing.kelly_fraction(r_cap)


def test_rails_non_finite_kill_kind_and_stale_success(db_conn, sol_live_env):
    with transaction() as conn:
        assert rails.check_drawdown(conn, float("nan"), 5.0) is True
        assert rails.load_circuit(conn).entries_paused is True
        conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = 1")
        assert rails.check_drawdown(conn, 1.0, 5.0) is True
        st = rails.load_circuit(conn)
        assert st.kill_kind == "drawdown" and rails.is_drawdown_kill(st)
        # Stale success (started before last_failure_ts) must not clear fail_count
        rails.record_failure(conn, "newer failure")
        old_start = datetime.now(timezone.utc) - timedelta(minutes=5)
        rails.record_success(conn, started_at=old_start)
        assert rails.load_circuit(conn).fail_count == 1
        # Fresh success clears it
        rails.record_success(conn, started_at=datetime.now(timezone.utc) + timedelta(seconds=1))
        assert rails.load_circuit(conn).fail_count == 0
        # Circuit 5 exists in DB after migration 17
        assert conn.execute("SELECT 1 FROM circuit_state WHERE id = 5").fetchone() is not None


def test_fly_session_commands_atomic_and_invalid_at_rejected(db_conn):
    with transaction() as conn:
        conn.execute("INSERT INTO ui_settings (key, value) VALUES ('fly_command', %s::jsonb) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                     (json.dumps({"cmd": "pause", "at": "not-a-timestamp"}),))
        b = SimpleNamespace(learning_frozen=False, frozen=[], rollbacks={}, brain=None, command_key="fly_command")
        fly_session.FlyBook._commands(b, conn, time.time())
        assert b.learning_frozen is False
        assert conn.execute("SELECT 1 FROM ui_settings WHERE key = 'fly_command'").fetchone() is None


def test_fly_session_follow_deployed_clears_when_none(monkeypatch):
    b = SimpleNamespace(boot_id=1, chain="sol", market=markets.SOL, teacher_live={"x": 1}, teacher_groups={"g"}, gate_sid=42, fly_lock=threading.Lock())
    monkeypatch.setattr(selector_session, "deployed", lambda conn, chain: None)
    monkeypatch.setattr(fly_session, "record_event", lambda *a, **k: None)
    assert fly_session.FlyBook._follow_deployed(b) is True
    assert b.teacher_live is None and b.gate_sid is None and b.teacher_groups == set()


def test_fly_session_handover_requires_active_n_sel(db_conn):
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    try:
        with transaction() as conn:
            handover.clear(conn, "sol")
            conn.execute("DELETE FROM ui_settings WHERE key = 'handover_review'")
            for i in range(5):
                conn.execute("INSERT INTO positions (book, mint, qty, cost_sol, realized_sol, status, closed_at, chain) VALUES ('paper_fly', %s, 0, 0.1, 0.05, 'closed', %s, 'sol')",
                             (f"HOV_{i}", now - timedelta(hours=1)))
            stub = SimpleNamespace(race_started_at=(now - timedelta(days=30)).timestamp(), boot_id=1, chain="sol", market=markets.SOL, BOOK="paper_fly")
            fly_session.FlyBook._handover_check(stub, conn, now.timestamp())
            assert handover.state(conn, "sol") is None  # n_sel == 0 blocks handover
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint LIKE 'HOV_%%'")
            conn.execute("DELETE FROM ui_settings WHERE key IN ('handover', 'handover_review')")


# ---- H-14 / M-10 / M-12 / T2-24..31: apilog scrub, connection regex, broker_paper finite, procs, supervisor, reset ----
def test_apilog_record_event_scrubs_detail(db_conn):
    secret_hex = "0x" + "ab" * 32
    tag = f"scrub_evt_{uuid.uuid4().hex[:8]}"
    try:
        apilog.record_event("info", "test", tag, {"url": "https://rpc.example/?api-key=supersecret123", "private_key": secret_hex})
        with transaction() as conn:
            row = conn.execute("SELECT detail FROM events WHERE message = %s ORDER BY id DESC LIMIT 1", (tag,)).fetchone()
        raw = json.dumps(row["detail"])
        assert "supersecret123" not in raw and secret_hex not in raw
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM events WHERE message = %s", (tag,))


def test_fly_session_teach_passes_y_pred_and_ensure_database_uses_identifier(monkeypatch):
    from fly_trader.brain.plastic import Tags
    seen = {}

    class _Bank:
        def update(self, tags, r, now, pathway="outcome", y_pred=None):
            seen["y_pred"] = y_pred
            return {"n": len(tags), "mean_delta": [0.0], "mean_abs_delta": [0.0], "step": [0.0], "capped": [False]}

        def decay_to(self, now):
            pass

    me = SimpleNamespace(names=["ev", "cap"], frozen=["ev"], learning_frozen=False, bank=_Bank(), brain=None)
    tags = Tags([("a",), ("b",)], np.zeros(2), torch.zeros(2), torch.zeros(2, 2), torch.zeros(2, 4), torch.ones(1, 2), np.array([0, 1]))
    yp = torch.tensor([0.11, 0.22])
    fly_session.FlyBook._teach(me, tags, np.array([0.0, 0.5]), 1.0, "outcome", y_pred=yp)
    assert seen["y_pred"] is not None and seen["y_pred"].tolist() == pytest.approx([0.22])

    # Unsequenced wait_published still wakes immediately after minute_published()
    live_first.minute_published()
    t0 = time.monotonic()
    live_first.wait_published(5.0)
    assert time.monotonic() - t0 < 0.5

    # ensure_database quotes DB identifier via psycopg.sql.Identifier
    executed = []

    class _FakeAdminConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def execute(self, stmt, params=None):
            executed.append(stmt)
            return SimpleNamespace(fetchone=lambda: None)

    monkeypatch.setattr(schema.psycopg, "connect", lambda *a, **k: _FakeAdminConn())
    assert schema.ensure_database('postgresql:///weird"db') is True
    assert hasattr(executed[1], "as_string")  # psycopg sql.Composable, never raw f-string


def test_live_clock_wakes_promptly_on_outer_stop_event(monkeypatch):
    outer = threading.Event()
    clk = live_first.LiveClock([], ["sol"], live=False, stop_event=outer)
    monkeypatch.setattr(clk, "_tick", lambda c, m: None)
    clk.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    outer.set()
    clk.thread.join(timeout=2.0)
    assert not clk.thread.is_alive() and (time.monotonic() - t0) < 1.0


def test_connection_test_db_regex_and_broker_paper_finite():
    assert connection._TEST_DB_RE.search("fly_trader_test")
    assert connection._TEST_DB_RE.search("fly_trader_test_2")
    assert not connection._TEST_DB_RE.search("fly_trader")
    assert not connection._TEST_DB_RE.search("backtest")
    assert not connection._TEST_DB_RE.search("contest")
    assert not broker_paper.PaperBroker.quote_buy(size_sol=float("nan"), price=1.0, res_quote_sol=10.0, mcap_sol=100.0, decimals=6, program_label=None).ok
    assert not broker_paper.PaperBroker.quote_buy(size_sol=0.1, price=float("inf"), res_quote_sol=10.0, mcap_sol=100.0, decimals=6, program_label=None).ok


def test_procs_exact_argv_and_supervisor_shared_deadline(monkeypatch):
    assert "runner" in procs.WORKERS

    class _FakeProc:
        def __init__(self, argv, ct=100.0):
            self._argv, self._ct = argv, ct

        def cmdline(self):
            return self._argv

        def create_time(self):
            return self._ct

        def status(self):
            return "running"

    monkeypatch.setattr(procs.psutil, "Process", lambda pid: _FakeProc(["/usr/bin/python", "-c", "print('fly_trader run')"], 100.0))
    assert not procs._is_ours(123, "runner")  # substring spoof rejected!
    monkeypatch.setattr(procs.psutil, "Process", lambda pid: _FakeProc(["/usr/bin/python", "-m", "fly_trader", "run"], 100.0))
    assert procs._is_ours(123, "runner", expected_cmd=["/usr/bin/python", "-m", "fly_trader", "run"], expected_create_time=100.0)
    assert not procs._is_ours(123, "runner", expected_cmd=["/usr/bin/python", "-m", "fly_trader", "run"], expected_create_time=500.0)

    # Supervisor shared shutdown deadline across threads
    sup = object.__new__(supervisor.Supervisor)
    sleeps = []

    class _SlowThread:
        def is_alive(self):
            return True

        def join(self, timeout):
            sleeps.append(timeout)

    sup.threads = {n: _SlowThread() for n in supervisor.WORKERS}
    sup.stops = {n: threading.Event() for n in supervisor.WORKERS}
    sup.alive = lambda n: True
    sup.stop_all(grace_s=1.0)
    assert all(t <= 1.05 for t in sleeps) and len(sleeps) == len(supervisor.WORKERS)


def test_reset_json_safe_ely_status_and_per_chain_reset_fly(db_conn, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PG_ARCHIVE_DIR", tmp_path / "arch")
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path / "brain")
    with transaction() as conn:
        conn.execute("INSERT INTO ui_settings (key, value) VALUES ('selector_status_ely', '{}'::jsonb) ON CONFLICT (key) DO NOTHING")
        conn.execute("INSERT INTO positions (book, mint, qty, cost_sol, status, chain) VALUES ('paper_fly', 'RF_SOL', 1, 0.1, 'open', 'sol'), ('paper_rh_fly', 'RF_RH', 1, 0.1, 'open', 'rh')")
    try:
        reset.reset_training_state(reason='quote "test" \\ ok', archive=True)
        with transaction() as conn:
            assert conn.execute("SELECT 1 FROM ui_settings WHERE key = 'selector_status_ely'").fetchone() is None
            ev = conn.execute("SELECT detail FROM circuit_events WHERE kind = 'training_reset' ORDER BY id DESC LIMIT 1").fetchone()["detail"]
            assert ev["reason"] == 'quote "test" \\ ok'
        out1 = reset.reset_fly(reason="r1", archive=True, chain="rh")
        out2 = reset.reset_fly(reason="r2", archive=True, chain="rh")
        assert out1["archived_to"] != out2["archived_to"]  # unique microsecond+uuid dir
        with transaction() as conn:
            assert conn.execute("SELECT 1 FROM positions WHERE mint = 'RF_RH'").fetchone() is None
            assert conn.execute("SELECT 1 FROM positions WHERE mint = 'RF_SOL'").fetchone() is not None
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint IN ('RF_SOL', 'RF_RH')")
            conn.execute("DELETE FROM circuit_events WHERE kind = 'training_reset'")


def test_env_example_preserves_live_flags_and_documents_new_vars():
    txt = (Path(__file__).resolve().parent.parent / ".env.example").read_text(encoding="utf-8")
    assert "LIVE_ENABLED=1" in txt
    assert "RH_LIVE_ENABLED=1" in txt
    assert "ELY_LIVE_ENABLED=1" in txt
    assert "CONSOLE_AUTH_TOKEN" not in txt
    for key in ("HL_ENABLED=", "HL_CAPITAL_USD", "RH_ENABLED=", "CONSOLE_PUBLISH=", "CONSOLE_TRUST_PROXY=", "STREAM_RELAY_URL=", "MAX_DAILY_NOTIONAL_SOL=", "FLOW_LAG_S="):
        assert key in txt
