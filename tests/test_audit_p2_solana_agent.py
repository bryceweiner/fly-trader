"""Comprehensive remediation tests for P2 Solana execution & trading-agent security findings:
- [CONS-02] Pre-broadcast tx_sig persistence, searchTransactionHistory=True, finalized expiry verification,
            and unsigned-order address scan in reconcile_startup.
- [CONS-04] Runner advisory lock TCP keepalives, pg_locks ownership verification, check_lock strictly before
            run_ready(), and short pg_try_advisory_xact_lock on live order writes.
- [STRUCT-03] Cross-process SOL_WALLET_TX_LOCK (0x534F4C5F5458), in-flight order withdrawal rejection, and
              withdrawal_pending / withdrawal / withdrawal_failed wallet_events lifecycle & wealth accounting.
- [STRUCT-08] Non-mutating _RELOAD_POOL background prepare -> main-thread atomic apply, atomic NamedTemporaryFile
              state.pt writes, commit-before-broadcast live swap dispatch, and in-tick reserved_sol gas protection.
- [CONS-08] Monotonic elapsed intervals & MonotonicUtcClock / exits_through NTP backward-step protection.
- [CONS-09] Seat handover yields 0-trade or halted incumbent fly to selector unconditionally regardless of TIE_BAND;
            paper-only book_state.halted never blocks exits or handover re-evaluation.
- [GAP-02] Active-seat parameterization for LiveMirror.gap() and paper_trading.cooling().
- [STRUCT-09] NaN/Inf accounting guards (broker_paper, ledger, live_mirror, exit_cost), exit_cost RH fallback,
              missing/zero/non-finite outAmount rejection, and Solana sell-side quote sanity check.
"""
from __future__ import annotations

import base64
import logging
import math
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
from fly_trader.agent import (
    fly_live,
    fly_session,
    handover,
    live_first,
    live_mirror,
    minute_engine,
    paper_trading,
    rails,
    runner,
)
from fly_trader.chain import rpc as sol_rpc, withdraw as sol_withdraw
from fly_trader.chain.signing import signer_index, transaction_id
from fly_trader.db.connection import connect, transaction
from fly_trader.execution import broker_live, broker_paper, ledger, worker
from fly_trader.market import exit_cost

FAKE_DEX = str(Pubkey.new_unique())
MINT = str(Pubkey.new_unique())
LAM = config.LAMPORTS_PER_SOL


def _unsigned_tx_b64(kp: Keypair) -> str:
    ixs = [
        transfer(TransferParams(from_pubkey=kp.pubkey(), to_pubkey=Pubkey.new_unique(), lamports=1)),
        Instruction(Pubkey.from_string(FAKE_DEX), b"\x09", [AccountMeta(kp.pubkey(), True, True)]),
    ]
    msg = MessageV0.try_compile(kp.pubkey(), ixs, [], Hash.new_unique())
    return base64.b64encode(bytes(VersionedTransaction.populate(msg, [Signature.default()]))).decode()


def _sign_tx_b64(tx_b64: str, kp: Keypair) -> str:
    tx = VersionedTransaction.from_bytes(base64.b64decode(tx_b64))
    idx = signer_index(tx, kp.pubkey())
    sigs = list(tx.signatures)
    sigs[idx] = kp.sign_message(to_bytes_versioned(tx.message))
    return base64.b64encode(bytes(VersionedTransaction.populate(tx.message, sigs))).decode()


def _signed_tx_b64(kp: Keypair) -> tuple[str, str]:
    b64 = _sign_tx_b64(_unsigned_tx_b64(kp), kp)
    return b64, transaction_id(b64)


class _Signer:
    def __init__(self, kp: Keypair):
        self.kp = kp

    def call(self, method, **kw):
        if method == "pubkeys":
            return {"trading": str(self.kp.pubkey())}
        if method == "sign_swap":
            b64 = _sign_tx_b64(kw["tx"], self.kp)
            return {"tx": b64, "signature": transaction_id(b64)}
        if method == "close_atas":
            b64, sig = _signed_tx_b64(self.kp)
            return [{"tx": b64, "signature": sig, "last_valid_block_height": 250}]
        raise AssertionError(method)


@pytest.fixture
def clean_sol_circuit(db_conn, monkeypatch):
    monkeypatch.setattr(broker_live, "assert_signing_allowed", lambda: None)
    monkeypatch.setattr(broker_live.time, "sleep", lambda _s: None)
    with transaction() as conn:
        saved = dict(conn.execute("SELECT * FROM circuit_state WHERE id = 1").fetchone())
        conn.execute(
            "UPDATE circuit_state SET fail_count=0, tripped=false, kill_switch=false, kill_kind=NULL, "
            "kill_reason=NULL, entries_paused=false, last_failure_ts=NULL WHERE id = 1"
        )
    yield
    with transaction() as conn:
        conn.execute(
            "UPDATE circuit_state SET fail_count=%(fail_count)s, tripped=%(tripped)s, kill_switch=%(kill_switch)s, "
            "kill_kind=%(kill_kind)s, kill_reason=%(kill_reason)s, peak_wealth=%(peak_wealth)s, "
            "entries_paused=%(entries_paused)s, last_failure_ts=%(last_failure_ts)s WHERE id = 1",
            saved,
        )


# ==============================================================================
# 1. [CONS-02] Pre-broadcast tx_sig persistence, searchTransactionHistory & finalized expiry
# ==============================================================================
def test_cons02_swap_persists_tx_sig_submitted_before_jup_execute(db_conn, clean_sol_circuit):
    kp = Keypair()
    seen_before_broadcast = {}

    class _Rpc:
        def __init__(self):
            self.lamports = 2 * LAM
            self.tokens = {}
            self.landed = set()

        def get_balance(self, pk):
            return self.lamports

        def get_token_accounts_by_owner(self, pk):
            return [{"address": f"ata-{m[:6]}", "mint": m, "amount": a, "decimals": 6, "lamports": 0} for m, a in self.tokens.items()]

        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 10, "err": None, "confirmationStatus": "confirmed"} if s in self.landed else None for s in sigs]

        def get_block_height(self, commitment="confirmed"):
            return 100

        def get_transaction(self, sig, encoding="jsonParsed", commitment="confirmed"):
            return {"slot": 10, "meta": {"err": None, "fee": 5000}} if sig in self.landed else None

    rpc = _Rpc()

    class _Jup:
        def program_id_to_label(self):
            return {FAKE_DEX: "FakeDex"}

        def order(self, input_mint, output_mint, amount, taker=None, slippage_bps=None, exclude_routers="jupiterz"):
            return {
                "transaction": _unsigned_tx_b64(kp),
                "requestId": str(uuid.uuid4()),
                "lastValidBlockHeight": "350",
                "signatureFeePayer": taker,
                "taker": taker,
                "outAmount": "1000000",
                "otherAmountThreshold": "985000",
            }

        def execute(self, signed_b64, request_id, lvbh=None):
            expected_sig = transaction_id(signed_b64)
            # Inspect DB from an independent connection strictly BEFORE returning/broadcasting!
            with transaction() as c:
                row = c.execute(
                    "SELECT signature, last_valid_block_height, status FROM orders WHERE decision_id = %s ORDER BY id DESC LIMIT 1",
                    (did,),
                ).fetchone()
            seen_before_broadcast["row"] = dict(row) if row else None
            seen_before_broadcast["expected_sig"] = expected_sig
            rpc.lamports -= 10_005_000
            rpc.tokens[MINT] = 1_000_000
            rpc.landed.add(expected_sig)
            return {"status": "Success", "signature": expected_sig, "slot": "10", "code": 0}

    did = random.randrange(1 << 40)
    broker = broker_live.LiveBroker(rpc=rpc, jup=_Jup(), signer=_Signer(kp))
    try:
        res = broker.swap(None, decision_id=did, book="live", side="buy", mint=MINT, amount_in=10_000_000,
                          slippage_bps=150, max_slippage_bps=300, step_bps=100, decimals=6)
        assert res.ok
        assert seen_before_broadcast["row"] == {
            "signature": seen_before_broadcast["expected_sig"],
            "last_valid_block_height": 350,
            "status": "submitted",
        }
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fills WHERE order_id IN (SELECT id FROM orders WHERE decision_id = %s)", (did,))
            conn.execute("DELETE FROM orders WHERE decision_id = %s", (did,))


def test_cons02_close_empty_atas_persists_submitted_before_send_transaction(db_conn, clean_sol_circuit):
    kp = Keypair()
    owner = str(kp.pubkey())
    mint = f"ATA_PRE_{uuid.uuid4().hex[:8]}"
    seen_at_send = {}

    class _AtaRpc:
        def __init__(self):
            self.landed = set()

        def get_token_accounts_by_owner(self, pk):
            return [{"address": f"acct-{mint}", "mint": mint, "amount": 0, "lamports": 1_500_000}]

        def send_transaction(self, tx_b64):
            expected_sig = transaction_id(tx_b64)
            with transaction() as c:
                row = c.execute(
                    "SELECT signature, last_valid_block_height, status FROM ata_closes WHERE signature = %s",
                    (expected_sig,),
                ).fetchone()
            seen_at_send["row"] = dict(row) if row else None
            seen_at_send["expected_sig"] = expected_sig
            self.landed.add(expected_sig)
            return expected_sig

        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 12, "err": None, "confirmationStatus": "confirmed"} if s in self.landed else None for s in sigs]

        def get_block_height(self, commitment="confirmed"):
            return 100

        def get_transaction(self, sig, encoding="jsonParsed", commitment="confirmed"):
            return None

    try:
        out = broker_live.close_empty_atas(rpc=_AtaRpc(), signer=_Signer(kp))
        assert out["closed"] == 1
        assert seen_at_send["row"] == {
            "signature": seen_at_send["expected_sig"],
            "last_valid_block_height": 250,
            "status": "submitted",
        }
    finally:
        broker_live._UNSETTLED.clear()
        with transaction() as conn:
            conn.execute("DELETE FROM ata_closes WHERE owner = %s", (owner,))
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (owner,))


def test_cons02_await_confirmation_search_history_and_finalized_expiry_guard(monkeypatch):
    monkeypatch.setattr(broker_live.time, "sleep", lambda _s: None)
    clock = {"t": 0.0}
    monkeypatch.setattr(broker_live.time, "monotonic", lambda: clock["t"])

    # Case 1: tx only visible when searchTransactionHistory=True after 25s elapsed
    calls = []

    class _HistoryRpc:
        def get_signature_statuses(self, sigs, search_history=False):
            calls.append(bool(search_history))
            if search_history:
                return [{"slot": 50, "err": None, "confirmationStatus": "finalized"}]
            clock["t"] += 26.0
            return [None]

        def get_block_height(self, commitment="confirmed"):
            return 50

        def get_transaction(self, sig, commitment="confirmed"):
            return None

    status, st = broker_live.await_confirmation(_HistoryRpc(), "sig-hist", 200)
    assert status == "confirmed" and st["slot"] == 50
    assert calls == [False, True]

    # Case 2: confirmed height > lvbh, but finalized height <= lvbh + 5 -> MUST NOT declare expired!
    # Then once finalized height > lvbh + 5, finalized getTransaction finds the landed tx -> confirmed!
    clock["t"] = 0.0
    fin_calls = []

    class _FinalizedRecoverRpc:
        def __init__(self):
            self.step = 0

        def get_signature_statuses(self, sigs, search_history=False):
            return [None]

        def get_block_height(self, commitment="confirmed"):
            if commitment == "finalized":
                self.step += 1
                fin_calls.append(self.step)
                return 104 if self.step == 1 else 106  # lvbh=100 -> 104 <= 105 (not expired), 106 > 105 (check tx)
            return 103

        def get_transaction(self, sig, commitment="confirmed"):
            assert commitment == "finalized"
            return {"slot": 99, "meta": {"err": None, "fee": 5000}}

    st2, info2 = broker_live.await_confirmation(_FinalizedRecoverRpc(), "sig-rec", 100)
    assert st2 == "confirmed" and info2["slot"] == 99 and len(fin_calls) == 2

    # Case 3: genuinely expired only when finalized_height > lvbh + 5 AND search_history=True None AND finalized getTransaction None
    hist_seen = []
    tx_seen = []

    class _TrueExpiredRpc:
        def get_signature_statuses(self, sigs, search_history=False):
            hist_seen.append(bool(search_history))
            return [None]

        def get_block_height(self, commitment="confirmed"):
            return 106 if commitment == "finalized" else 102

        def get_transaction(self, sig, commitment="confirmed"):
            tx_seen.append(commitment)
            return None

    st3, _ = broker_live.await_confirmation(_TrueExpiredRpc(), "sig-exp", 100)
    assert st3 == "expired" and True in hist_seen and tx_seen == ["finalized"]


def test_cons02_rpc_passes_commitment_for_block_height_and_transaction(monkeypatch):
    rpc = sol_rpc.HttpSolanaRpc(url="http://127.0.0.1:1")
    seen = []
    monkeypatch.setattr(rpc, "call", lambda method, params=None: seen.append((method, params)) or (123 if method == "getBlockHeight" else {"slot": 9}))
    assert rpc.get_block_height(commitment="finalized") == 123
    assert rpc.get_transaction("sig123", commitment="finalized") == {"slot": 9}
    assert seen[0] == ("getBlockHeight", [{"commitment": "finalized"}])
    assert seen[1] == ("getTransaction", ["sig123", {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0, "commitment": "finalized"}])


def test_cons02_reconcile_startup_scans_unsigned_and_uses_search_history_and_finalized_expiry(db_conn, clean_sol_circuit):
    mint = f"REC_{uuid.uuid4().hex[:8]}"
    now_dt = datetime.now(timezone.utc)
    bot_pk = str(Keypair().pubkey())
    sig_sub = f"subsig-{uuid.uuid4().hex[:8]}"
    with transaction() as conn:
        prior = conn.execute("SELECT id, status, error FROM orders WHERE book = 'live' AND status IN ('created', 'ordered', 'submitted', 'confirming', 'executed', 'execute_error')").fetchall()
        conn.execute("UPDATE orders SET status = 'expired' WHERE book = 'live' AND status IN ('created', 'ordered', 'submitted', 'confirming', 'executed', 'execute_error')")
        oid_null = conn.execute(
            "INSERT INTO orders (book, ts, side, input_mint, output_mint, amount_in, status) "
            "VALUES ('live', %s, 'buy', %s, %s, 1000000, 'ordered') RETURNING id",
            (now_dt, config.WSOL_MINT, mint),
        ).fetchone()["id"]
        oid_sub = conn.execute(
            "INSERT INTO orders (book, ts, side, input_mint, output_mint, amount_in, signature, last_valid_block_height, status) "
            "VALUES ('live', %s, 'buy', %s, %s, 1000000, %s, 200, 'submitted') RETURNING id",
            (now_dt, config.WSOL_MINT, mint, sig_sub),
        ).fetchone()["id"]

    hist_flags = []
    fin_heights = []

    class _RecRpc:
        def __init__(self, unbooked_sig: str | None, finalized_h: int):
            self.unbooked_sig = unbooked_sig
            self.finalized_h = finalized_h

        def get_signatures_for_address(self, pk, limit=50):
            assert pk == bot_pk and limit == 50
            if self.unbooked_sig:
                return [{"signature": self.unbooked_sig, "blockTime": int(now_dt.timestamp()) - 2}]
            return []

        def get_signature_statuses(self, sigs, search_history=False):
            hist_flags.append(bool(search_history))
            return [None]

        def get_block_height(self, commitment="confirmed"):
            if commitment == "finalized":
                fin_heights.append(self.finalized_h)
                return self.finalized_h
            return 202

        def get_transaction(self, sig, commitment="confirmed"):
            return None

    try:
        # 1) Unbooked recent tx blocks blindly marking signature-NULL order 'unsent', AND finalized_h=203 <= 205 blocks false 'expired'!
        w1 = worker.ExecutionWorker(SimpleNamespace(rpc=_RecRpc("unbooked-sig-1", 203), pubkey=bot_pk), threads=1)
        try:
            out1 = w1.reconcile_startup()
        finally:
            w1.stop(timeout=5)
        assert out1["paused"] is True and out1["unresolved"] == 2 and out1["expired"] == 0
        assert all(hist_flags) and fin_heights == [203]
        with transaction() as conn:
            s_null = conn.execute("SELECT status FROM orders WHERE id = %s", (oid_null,)).fetchone()["status"]
            s_sub = conn.execute("SELECT status FROM orders WHERE id = %s", (oid_sub,)).fetchone()["status"]
        assert s_null == "ordered" and s_sub == "submitted"

        # 2) Clean address scan + finalized_h = 206 > 205 resolves both cleanly!
        w2 = worker.ExecutionWorker(SimpleNamespace(rpc=_RecRpc(None, 206), pubkey=bot_pk), threads=1)
        try:
            out2 = w2.reconcile_startup()
        finally:
            w2.stop(timeout=5)
        assert out2["paused"] is False and out2["expired"] == 1 and out2["failed"] == 1
        with transaction() as conn:
            s_null2 = conn.execute("SELECT status FROM orders WHERE id = %s", (oid_null,)).fetchone()["status"]
            s_sub2 = conn.execute("SELECT status FROM orders WHERE id = %s", (oid_sub,)).fetchone()["status"]
        assert s_null2 == "unsent" and s_sub2 == "expired"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM orders WHERE id IN (%s, %s)", (oid_null, oid_sub))
            for r in prior:
                conn.execute("UPDATE orders SET status = %s, error = %s WHERE id = %s", (r["status"], r["error"], r["id"]))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'startup_reconcile_pause'")


# ==============================================================================
# 2. [CONS-04] Runner advisory lock keepalives, pg_locks probe & check BEFORE run_ready
# ==============================================================================
def test_cons04_runner_lock_keepalives_pg_locks_verification_and_pre_run_ready_abort(monkeypatch):
    assert runner.RUNNER_LOCK_KEEPALIVES == {
        "keepalives": 1,
        "keepalives_idle": 10,
        "keepalives_interval": 5,
        "keepalives_count": 3,
    }
    conn = runner.acquire_runner_lock()
    try:
        assert runner.verify_runner_lock(conn) is True
        # Unlock advisory lock on the SAME live connection: SELECT 1 would still pass, but pg_locks MUST catch loss!
        conn.execute("SELECT pg_advisory_unlock(%s)", (runner.RUNNER_LOCK_KEY,))
        assert conn.execute("SELECT 1").fetchone() is not None
        assert runner.verify_runner_lock(conn) is False
    finally:
        conn.close()

    # Verify minute_engine.main() calls check_lock() strictly BEFORE run_ready() on every loop iteration
    # and exits cleanly WITHOUT calling run_ready() if RunnerLockLost is raised.
    order = []
    stop = threading.Event()
    dummy_book = SimpleNamespace(
        name="dummy", chain="sol", done=False,
        on_bars=lambda t, b: None, on_minute=lambda ctx: {}, open_mints=lambda c: set(),
        maybe_reload=lambda: False, finish=lambda: order.append("finish"),
    )
    monkeypatch.setattr(minute_engine, "admit_books", lambda lead, live: [dummy_book])
    monkeypatch.setattr(minute_engine.MinuteEngine, "warm_up", lambda self, m: 0)
    monkeypatch.setattr(minute_engine, "release_stamp", lambda: "v1")
    monkeypatch.setattr(minute_engine, "POLL_S", 0.01)
    monkeypatch.setattr(live_first, "LiveClock", lambda *a, **k: SimpleNamespace(start=lambda: SimpleNamespace(close=lambda: order.append("clock_close"))))
    monkeypatch.setattr(live_first, "stop_mirrors", lambda: order.append("stop_mirrors"))
    monkeypatch.setattr(live_first, "idle_mirrors", lambda: None)
    monkeypatch.setattr(minute_engine, "record_event", lambda *a, **k: None)

    checks = {"n": 0}

    def fake_check_lock():
        checks["n"] += 1
        order.append(f"check_lock_{checks['n']}")
        if checks["n"] == 2:
            raise runner.RunnerLockLost("runner lock lost in test")

    monkeypatch.setattr(minute_engine, "run_ready", lambda engines, m1, **kw: order.append(f"run_ready_{checks['n']}") or [])

    minute_engine.main(stop_event=stop, live=False, check_lock=fake_check_lock)
    # Iteration 1: check_lock_1 strictly BEFORE run_ready_1
    # Iteration 2: check_lock_2 raises RunnerLockLost -> aborts BEFORE run_ready_2!
    assert order[:3] == ["check_lock_1", "run_ready_1", "check_lock_2"]
    assert "run_ready_2" not in order
    assert "clock_close" in order and "finish" in order and "stop_mirrors" in order


# ==============================================================================
# 3. [STRUCT-03] Cross-process SOL_WALLET_TX_LOCK, inflight order block & withdrawal_pending accounting
# ==============================================================================
def test_struct03_withdrawal_cross_process_lock_inflight_order_and_pending_accounting(db_conn, monkeypatch):
    assert broker_live.SOL_WALLET_TX_LOCK == 0x534F4C5F5458
    kp, to = Keypair(), str(Keypair().pubkey())
    me = str(kp.pubkey())
    monkeypatch.setattr(config, "FUNDING_ADDRESSES", [to])
    monkeypatch.setattr(config, "SOLANA_CLUSTER", "mainnet-beta")
    monkeypatch.setattr(sol_withdraw, "assert_withdraw_allowed", lambda dest, rpc=None: None)
    monkeypatch.setattr(sol_withdraw, "LOCK_WAIT_S", 0.15)
    monkeypatch.setattr(broker_live, "CONFIRM_POLL_S", 0.0)
    monkeypatch.setattr(broker_live, "SOL_WALLET_LOCK_WAIT_S", 0.15)

    seen_pending_at_send = []

    class _WdRpc:
        def __init__(self, lands=True):
            self.lands = lands
            self.height = 100

        def get_balance(self, pk):
            return 2 * LAM

        def get_latest_blockhash(self):
            return {"blockhash": str(Hash.new_unique()), "last_valid_block_height": self.height + 150}

        def send_transaction(self, tx_b64):
            with transaction() as c:
                row = c.execute(
                    "SELECT kind, detail->>'status' AS s FROM wallet_events WHERE pubkey = %s AND kind = 'withdrawal_pending' ORDER BY id DESC LIMIT 1",
                    (me,),
                ).fetchone()
            seen_pending_at_send.append(dict(row) if row else None)
            tx = VersionedTransaction.from_bytes(base64.b64decode(tx_b64))
            return str(tx.signatures[0])

        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 77, "err": None, "confirmationStatus": "confirmed"} if self.lands else None for _ in sigs]

        def get_block_height(self, commitment="confirmed"):
            self.height += 100
            return self.height

        def get_transaction(self, sig, commitment="confirmed"):
            return None

    try:
        # 1) Cross-process lock: another connection holding shared SOL_WALLET_TX_LOCK (a live swap!) blocks withdraw()
        c_swap = connect(autocommit=True)
        try:
            assert c_swap.execute("SELECT pg_try_advisory_lock_shared(%s) AS ok", (broker_live.SOL_WALLET_TX_LOCK,)).fetchone()["ok"]
            with pytest.raises(sol_withdraw.WithdrawRefused, match="wallet lock"):
                sol_withdraw.withdraw(0.5, to, rpc=_WdRpc(), keypair=kp)
        finally:
            c_swap.execute("SELECT pg_advisory_unlock_shared(%s)", (broker_live.SOL_WALLET_TX_LOCK,))
            c_swap.close()

        # 2) DB check rejects withdrawals while any live order is in ('created', 'submitted', 'confirming')
        for bad_st in ("created", "submitted", "confirming"):
            with transaction() as c:
                oid = c.execute(
                    "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, status) "
                    "VALUES ('live', 'buy', %s, %s, 1000, %s) RETURNING id",
                    (config.WSOL_MINT, MINT, bad_st),
                ).fetchone()["id"]
            try:
                with pytest.raises(sol_withdraw.WithdrawRefused, match=bad_st):
                    sol_withdraw.withdraw(0.5, to, rpc=_WdRpc(), keypair=kp)
            finally:
                with transaction() as c:
                    c.execute("DELETE FROM orders WHERE id = %s", (oid,))

        # 3) Confirmed withdrawal: persists 'withdrawal_pending' BEFORE send_transaction, cleans it up on confirm
        res = sol_withdraw.withdraw(0.5, to, rpc=_WdRpc(lands=True), keypair=kp)
        assert res["status"] == "confirmed"
        assert seen_pending_at_send[-1] == {"kind": "withdrawal_pending", "s": "submitted"}
        with transaction() as c:
            assert c.execute("SELECT count(*) AS n FROM wallet_events WHERE pubkey = %s AND kind = 'withdrawal_pending'", (me,)).fetchone()["n"] == 0
            assert c.execute("SELECT count(*) AS n FROM wallet_events WHERE pubkey = %s AND kind = 'withdrawal' AND detail->>'status' = 'confirmed'", (me,)).fetchone()["n"] == 1

        # 4) Expired withdrawal: transitions 'withdrawal_pending' to 'withdrawal_failed'
        res_exp = sol_withdraw.withdraw(0.5, to, rpc=_WdRpc(lands=False), keypair=kp)
        assert res_exp["status"] == "expired"
        with transaction() as c:
            assert c.execute("SELECT count(*) AS n FROM wallet_events WHERE pubkey = %s AND kind = 'withdrawal_pending'", (me,)).fetchone()["n"] == 0
            assert c.execute("SELECT count(*) AS n FROM wallet_events WHERE pubkey = %s AND kind = 'withdrawal_failed'", (me,)).fetchone()["n"] == 1

        # 5) In-flight withdrawal_pending SOL is counted in LiveMirror._wealth() so drawdown never mistakes it for loss!
        with transaction() as c:
            c.execute(
                "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('withdrawal_pending', %s, %s::jsonb)",
                (me, '{"sol": 1.5, "signature": "in-flight-wd"}'),
            )
            w_stub = SimpleNamespace(busy=threading.Lock(), pending=lambda: set(), on_done=None)
            mirror = fly_live.LiveMirror(7200.0, broker=SimpleNamespace(rpc=SimpleNamespace(get_balance=lambda pk: 3 * LAM), pubkey=me), worker=w_stub)
            ctx = SimpleNamespace(conn=c, prices={}, resqs={}, last_resq=lambda m: 100.0, mcap=lambda m, p: None, fee=lambda m: None)
            monkeypatch.setattr(broker_live, "unsettled_closes", lambda: False)
            wealth = mirror._wealth(c, ctx)
        assert wealth["native"] == pytest.approx(3.0)
        assert wealth["pending_withdrawals"] == pytest.approx(1.5)
        assert wealth["wealth"] == pytest.approx(4.5)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (me,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'withdrawal'")


# ==============================================================================
# 4. [STRUCT-08] Non-mutating _RELOAD_POOL, atomic state temp file, commit-before-broadcast & reserved_sol
# ==============================================================================
def test_struct08_reload_pool_never_mutates_book_on_worker_thread():
    main_tid = threading.get_ident()
    events = []

    class _TwoPhaseBook:
        name = "fly_test"
        state_val = "v1"

        def prepare_reload(self):
            events.append(("prepare", threading.get_ident()))
            # MUST NOT mutate self.state_val here!
            return {"new_val": "v2"}

        def apply_reload(self, prepared):
            events.append(("apply", threading.get_ident()))
            self.state_val = prepared["new_val"]
            return True

    b = _TwoPhaseBook()
    fut = minute_engine._RELOAD_POOL.submit(minute_engine._prepare_reloads, [b])
    prepared_list = fut.result(timeout=5.0)
    # After background thread completes, live book MUST still be untouched!
    assert b.state_val == "v1"
    assert events[0][0] == "prepare" and events[0][1] != main_tid
    # Apply atomically on main thread
    minute_engine._apply_reloads(prepared_list)
    assert b.state_val == "v2"
    assert events[1] == ("apply", main_tid)


def test_struct08_write_state_uses_unique_named_temp_file_no_static_state_tmp(tmp_path):
    state_path = tmp_path / "state.pt"
    stub = SimpleNamespace(
        state_path=state_path,
        _state=lambda: {"bootstrap_id": 1, "saved_at": time.time(), "payload": list(range(100))},
    )
    # Run concurrent _write_state calls — static state.tmp would race & fail with FileNotFoundError/corruption
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda _: fly_session.FlyBook._write_state(stub), range(18)))
    assert state_path.exists()
    assert not state_path.with_suffix(".tmp").exists()
    assert not list(tmp_path.glob(".state.*.tmp"))
    loaded = torch.load(state_path, map_location="cpu", weights_only=False)
    assert loaded["bootstrap_id"] == 1


def test_struct08_live_phase_and_chain_exits_commit_decisions_before_submitting_swaps(db_conn, monkeypatch):
    mint = f"CMT_{uuid.uuid4().hex[:8]}"
    m1 = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)
    seen_committed_at_submit = []

    class _VerifyCommitWorker:
        def __init__(self):
            self.submitted = []
            self.inflight = {}
            self.on_done = None

        def submit(self, req):
            # Query from an INDEPENDENT connection: decision row MUST already be committed!
            with transaction() as c2:
                row = c2.execute("SELECT id, kind FROM decisions WHERE id = %s", (req.decision_id,)).fetchone()
            seen_committed_at_submit.append(row is not None)
            self.submitted.append(req)
            self.inflight.setdefault(req.mint, []).append(req.side)
            return True

        def pending(self):
            return set(self.inflight)

        def selling(self):
            return set()

        def drain(self):
            return []

        def committed_lamports(self):
            return 0

    w = _VerifyCommitWorker()
    mirror = fly_live.LiveMirror(60.0, broker=SimpleNamespace(rpc=None, pubkey="PK"), worker=w)
    monkeypatch.setitem(live_first._MIRRORS, "sol", mirror)
    monkeypatch.setattr(live_first, "signing_refused", lambda chain: None)
    monkeypatch.setattr(live_first, "trades_live", lambda conn, chain, live: True)

    try:
        with transaction() as conn:
            conn.execute(
                "INSERT INTO positions (book, mint, pool, opened_at, qty, cost_sol, entry_price, status, hold_s) "
                "VALUES ('live', %s, 'P', %s, 1000000, 0.2, 2e-7, 'open', 60.0)",
                (mint, m1 - timedelta(seconds=120)),
            )
        out = live_first.chain_exits("sol", m1.timestamp(), True, run_id=str(uuid.uuid4()))
        assert out["exited"] == 1
        assert len(w.submitted) == 1
        assert seen_committed_at_submit == [True]

        # Also verify defer_submits_scope() discards queued live submits if the DB transaction rolls back
        submitted_before = len(w.submitted)
        try:
            with live_mirror.defer_submits_scope() as deferred:
                with transaction() as conn:
                    did_rb = conn.execute("INSERT INTO decisions (kind, mint, ts) VALUES ('fly_exit', %s, %s) RETURNING id",
                                          (mint, m1)).fetchone()["id"]
                    mirror._submit_order(worker.ExecRequest(decision_id=did_rb, mint=mint, pool="P", side="sell", amount_in=100,
                                                            slippage_bps=150, max_slippage_bps=300, decimals=6))
                    assert len(w.submitted) == submitted_before
                    raise RuntimeError("simulated DB rollback")
                live_mirror.flush_deferred_scope(deferred)
        except RuntimeError:
            pass
        assert len(w.submitted) == submitted_before
    finally:
        live_first._MIRRORS.pop("sol", None)
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint = %s", (mint,))
            conn.execute("DELETE FROM decisions WHERE mint = %s", (mint,))


def test_struct08_live_first_reserved_sol_strictly_protects_gas_reserve(db_conn, clean_sol_circuit, monkeypatch):
    monkeypatch.setattr(config, "GAS_RESERVE_SOL", 0.30)
    monkeypatch.setattr(config, "MIN_POSITION_SOL", 0.05)
    monkeypatch.setattr(config, "MAX_POSITION_FRACTION", 0.50)
    monkeypatch.setattr(config, "SOL_MAX_POSITION_FRACTION", 0.50)
    monkeypatch.setattr(config, "LABEL_SIZE_SOL", 0.15)
    monkeypatch.setattr(config, "FLY_SIZING", "flat")
    live_first.clear_tick_reserve("sol")

    # Wallet has 0.50 SOL free, gas reserve is 0.30 SOL -> max total spendable incl. fees = 0.20 SOL.
    # Three buys in the same minute each want 0.10 SOL, and each also reserves EST_SWAP_FEE_SOL (0.0025 SOL).
    # Without running reserved_sol + fee deduction, multiple buys would breach the 0.30 SOL gas reserve.
    class _MemWorker:
        def __init__(self):
            self.submitted = []
            self.inflight = {}
            self.on_done = None

        def submit(self, req):
            self.submitted.append(req)
            self.inflight.setdefault(req.mint, []).append(req.side)
            return True

        def pending(self):
            return set(self.inflight)

        def selling(self):
            return set()

        def drain(self):
            return []

        def committed_lamports(self):
            return 0

    w = _MemWorker()
    free_lamports = int(round(0.50 * LAM))
    mirror = fly_live.LiveMirror(7200.0, broker=SimpleNamespace(rpc=SimpleNamespace(get_balance=lambda pk: free_lamports), pubkey="PK"), worker=w)
    m1 = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)
    mints = [f"GAS_{i}_{uuid.uuid4().hex[:6]}" for i in range(3)]
    table = [{"lo": 0.0, "n": 100, "mean": 0.05, "win": 0.6, "kelly": 0.8}]
    try:
        with transaction() as conn:
            dids = [
                conn.execute("INSERT INTO decisions (kind, mint, ts) VALUES ('fly_enter', %s, %s) RETURNING id", (m, m1)).fetchone()["id"]
                for m in mints
            ]
            beat = conn.execute("INSERT INTO beats (beat_no) VALUES (1) RETURNING id").fetchone()["id"]
            ctx = SimpleNamespace(
                conn=conn, m1=m1, m1_epoch=m1.timestamp(), prices={}, resqs={}, fees={},
                last_resq=lambda m: 1000.0, mcap=lambda m, p: None, fee=lambda m: None, lag_s=0.0,
            )
            entries = [
                {"mint": m, "decision_id": d, "score": 0.05, "info": {"resq": 1000.0, "pool": "P", "decimals": 6}}
                for m, d in zip(mints, dids)
            ]
            mirror.minute(ctx, run_id=str(uuid.uuid4()), beat_id=beat, line=0.01, table=table, entries=entries)
        total_reserved = sum(r.size_sol + live_first.EST_SWAP_FEE_SOL for r in w.submitted if r.side == "buy")
        # Buy 1 takes 0.10 (+0.0025 fee), Buy 2 is capped to 0.095 (+0.0025 fee), Buy 3 is blocked; reserve holds strictly!
        assert len(w.submitted) == 2
        assert w.submitted[0].size_sol == pytest.approx(0.10, abs=1e-9)
        assert w.submitted[1].size_sol == pytest.approx(0.095, abs=1e-9)
        assert 0.50 - total_reserved >= config.GAS_RESERVE_SOL - 1e-12
    finally:
        live_first.clear_tick_reserve("sol")
        with transaction() as conn:
            conn.execute("DELETE FROM decisions WHERE mint = ANY(%s)", (mints,))


# ==============================================================================
# 5. [CONS-08] NTP backward-step protection (MonotonicUtcClock & exits_through)
# ==============================================================================
def test_cons08_monotonic_utc_clock_and_exits_never_freeze_on_ntp_backward_step(db_conn, clean_sol_circuit, monkeypatch, caplog):
    wall = {"t": 1_800_000_060.0}
    mono = {"t": 100.0}
    monkeypatch.setattr(live_first.time, "time", lambda: wall["t"])
    monkeypatch.setattr(live_first.time, "monotonic", lambda: mono["t"])

    clk = live_first.MonotonicUtcClock()
    assert clk.now() == 1_800_000_060.0
    # Step wall clock backwards by 120s while monotonic clock advances by 60s
    wall["t"] = 1_799_999_940.0
    mono["t"] = 160.0
    with caplog.at_level(logging.CRITICAL):
        t2 = clk.now()
    assert t2 >= 1_800_000_120.0
    assert any("stepped backwards" in r.message and r.levelno >= logging.CRITICAL for r in caplog.records)

    # Verify LiveMirrorBase.exits() does NOT freeze when m1 jumps backwards while monotonic advances 60s
    mint = f"NTP_{uuid.uuid4().hex[:8]}"
    m0 = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
    m_mono = {"t": 500.0}
    monkeypatch.setattr(live_mirror.time, "monotonic", lambda: m_mono["t"])

    class _W:
        def __init__(self):
            self.submitted = []
            self.on_done = None

        def submit(self, req):
            self.submitted.append(req)
            return True

        def pending(self):
            return set()

    w = _W()
    mirror = fly_live.LiveMirror(60.0, broker=SimpleNamespace(rpc=None, pubkey="PK"), worker=w)
    caplog.clear()
    try:
        with transaction() as conn:
            conn.execute(
                "INSERT INTO positions (book, mint, pool, opened_at, qty, cost_sol, entry_price, status, hold_s) "
                "VALUES ('live', %s, 'P', %s, 1000000, 0.2, 2e-7, 'open', 60.0)",
                (mint, m0),
            )
            # At m0: position held 0s -> not exited yet; exits_through = m0
            r1 = mirror.exits(conn, m1=m0, run_id=str(uuid.uuid4()))
            assert r1["exited"] == 0
            # Now 60 monotonic seconds pass, but NTP stepped wall clock BACKWARDS 5 minutes to m0 - 5m!
            m_mono["t"] = 560.0
            with caplog.at_level(logging.CRITICAL):
                r2 = mirror.exits(conn, m1=m0 - timedelta(minutes=5), run_id=str(uuid.uuid4()))
            assert r2["exited"] == 1 and [x.mint for x in w.submitted] == [mint]
            assert any("stepped backwards" in rec.message and rec.levelno >= logging.CRITICAL for rec in caplog.records)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint = %s", (mint,))
            conn.execute("DELETE FROM decisions WHERE mint = %s", (mint,))


# ==============================================================================
# 6. [CONS-09] Handover yields 0-trade / halted incumbent fly & paper halt isolation
# ==============================================================================
def test_cons09_handover_yields_zero_trade_or_halted_incumbent_fly_regardless_of_tie_band(db_conn, monkeypatch):
    now = 1_800_000_000.0
    race = now - 10 * 86400.0

    # Suite 3 Test 4 (inverted): Incumbent fly with 0 trades over evaluation window MUST yield unconditionally
    # back to selector even when both returns are 0.0 (inside SEAT_TIE)!
    ev_zero = handover.evaluate(
        now, race,
        fly_pnl=0.0, fly_cost=0.0, n_fly=0,
        sel_pnl=0.0, sel_cost=0.0, n_sel=0,
        fly_leads=True, days=14, min_race_days=1.0, min_trades=3, beat_selector=True,
    )
    assert ev_zero["trades_ok"] is False
    assert ev_zero["lead"] == "selector" and ev_zero["changed"] is True

    # Even when selector has tiny return within TIE_BAND or slightly negative, 0-trade incumbent fly yields!
    ev_zero_neg = handover.evaluate(
        now, race,
        fly_pnl=0.0, fly_cost=0.0, n_fly=0,
        sel_pnl=-0.01, sel_cost=1.0, n_sel=5,
        fly_leads=True, days=14, min_race_days=1.0, min_trades=3, beat_selector=True,
    )
    assert ev_zero_neg["lead"] == "selector" and ev_zero_neg["changed"] is True

    # Halted incumbent fly (fly_halted=True, selector_halted=False) yields unconditionally even with trades!
    ev_halted = handover.evaluate(
        now, race,
        fly_pnl=0.06, fly_cost=0.3, n_fly=5,
        sel_pnl=0.06, sel_cost=0.3, n_sel=5,
        fly_leads=True, days=14, min_race_days=1.0, min_trades=3, beat_selector=True,
        fly_halted=True, selector_halted=False,
    )
    assert ev_halted["lead"] == "selector" and ev_halted["changed"] is True

    # End-to-end _handover_check: book_state.halted on paper_fly immediately yields seat even inside 24h cooldown
    monkeypatch.setattr(config, "HANDOVER_DAYS", 14)
    monkeypatch.setattr(config, "HANDOVER_MIN_RACE_DAYS", 1.0)
    monkeypatch.setattr(config, "HANDOVER_MIN_TRADES", 3)
    monkeypatch.setattr(config, "SEAT_REVIEW_HOURS", 24.0)
    with transaction() as conn:
        saved_bs = conn.execute("SELECT * FROM book_state WHERE book IN ('paper_fly', 'paper_selector')").fetchall()
        saved_ui = conn.execute("SELECT key, value FROM ui_settings WHERE key IN ('handover', 'handover_review')").fetchall()
    try:
        with transaction() as conn:
            handover.record(conn, {"bootstrap": 999, "at": "2026-11-01T00:00:00+00:00"}, "sol")
            handover.record_review(conn, {"at": now - 3600.0, "lead": "fly", "min_race_days": 1.0}, "sol")
            conn.execute(
                "INSERT INTO book_state (book, halted, reason) VALUES ('paper_fly', true, 'dd') "
                "ON CONFLICT (book) DO UPDATE SET halted = true, reason = 'dd'"
            )
            conn.execute(
                "INSERT INTO book_state (book, halted, reason) VALUES ('paper_selector', false, NULL) "
                "ON CONFLICT (book) DO UPDATE SET halted = false, reason = NULL"
            )
            stub = SimpleNamespace(race_started_at=race, boot_id=999, chain="sol", market=markets.SOL, BOOK="paper_fly")
            fly_session.FlyBook._handover_check(stub, conn, now)
            assert handover.state(conn, "sol") is None
            rev = handover.last_review(conn, "sol")
            assert rev["lead"] == "selector" and rev["changed"] is True and rev["fly_halted"] is True
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM ui_settings WHERE key IN ('handover', 'handover_review')")
            for r in saved_ui:
                import json
                conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s::jsonb)", (r["key"], json.dumps(r["value"])))
            conn.execute("DELETE FROM book_state WHERE book IN ('paper_fly', 'paper_selector')")
            for r in saved_bs:
                conn.execute("INSERT INTO book_state (book, halted, reason, peak, updated_at) VALUES (%s,%s,%s,%s,%s)",
                             (r["book"], r["halted"], r["reason"], r["peak"], r["updated_at"]))


# ==============================================================================
# 7. [GAP-02] LiveMirror.gap() & paper_trading.cooling() parameterized on active live-seat book
# ==============================================================================
def test_gap02_live_mirror_gap_and_cooling_follow_active_live_seat(db_conn, clean_sol_circuit, monkeypatch):
    monkeypatch.setattr(fly_live, "GAP_TRADES", 3)
    m1 = datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc)
    prefix = f"GAP02_{uuid.uuid4().hex[:6]}"
    with transaction() as conn:
        saved_ho = handover.state(conn, "sol")
    try:
        # Under selector seat (no handover record): active_paper_book == 'paper_selector'
        with transaction() as conn:
            handover.clear(conn, "sol")
            assert handover.active_paper_book(conn, "sol") == "paper_selector"
            # Insert 3 paired trades between live and paper_selector where live trails by 5%
            for i in range(3):
                m = f"{prefix}_S{i}"
                did = conn.execute("INSERT INTO decisions (kind, mint, ts) VALUES ('selector_enter', %s, %s) RETURNING id", (m, m1)).fetchone()["id"]
                for book, ret in (("live", -0.03), ("paper_selector", 0.02)):
                    conn.execute(
                        "INSERT INTO positions (book, mint, entry_decision_id, qty, cost_sol, realized_sol, status, closed_at) "
                        "VALUES (%s,%s,%s,0,0.1,%s,'closed',%s)",
                        (book, m, did, 0.1 * ret, m1 - timedelta(minutes=i)),
                    )
            w_stub = SimpleNamespace(on_done=None)
            mirror = fly_live.LiveMirror(7200.0, broker=SimpleNamespace(rpc=None, pubkey="PK"), worker=w_stub)
            g = mirror.gap(conn)
            assert g["mirror"] == "paper_selector" and g["trades"] == 3 and g.get("paused") is True
            assert rails.load_circuit(conn, markets.SOL.circuit_id).entries_paused is True

            # cooling() under selector seat: live crash cools paper_selector, NOT paper_fly!
            cr_mint = f"{prefix}_CR"
            conn.execute(
                "INSERT INTO positions (book, mint, opened_at, closed_at, qty, cost_sol, entry_price, exit_price, realized_sol, status, forced_exit_kind) "
                "VALUES ('live', %s, %s, %s, 0, 0.2, 1.0, 0.7, -0.06, 'closed', 'crash')",
                (cr_mint, m1 - timedelta(minutes=20), m1 - timedelta(minutes=5)),
            )
            _, sel_cr = paper_trading.cooling(conn, "paper_selector", markets.SOL, m1, 7200.0)
            _, fly_cr = paper_trading.cooling(conn, "paper_fly", markets.SOL, m1, 7200.0)
            assert cr_mint in sel_cr and cr_mint not in fly_cr

            # Switch seat to fly: now active_paper_book == 'paper_fly' and live crash cools paper_fly, NOT paper_selector!
            handover.record(conn, {"bootstrap": 1, "at": m1.isoformat()}, "sol")
            assert handover.active_paper_book(conn, "sol") == "paper_fly"
            _, sel_cr2 = paper_trading.cooling(conn, "paper_selector", markets.SOL, m1, 7200.0)
            _, fly_cr2 = paper_trading.cooling(conn, "paper_fly", markets.SOL, m1, 7200.0)
            assert cr_mint in fly_cr2 and cr_mint not in sel_cr2
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint LIKE %s", (f"{prefix}%",))
            conn.execute("DELETE FROM decisions WHERE mint LIKE %s", (f"{prefix}%",))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'gap_pause'")
            if saved_ho is None:
                handover.clear(conn, "sol")
            else:
                handover.record(conn, saved_ho, "sol")


# ==============================================================================
# 8. [STRUCT-09] NaN/Inf accounting guards, exit_cost RH fallback & Solana sell quote sanity
# ==============================================================================
def test_struct09_exit_cost_rh_fallback_and_non_finite_impact():
    # Suite 2 Test 9 (inverted): market=RH with program_label=None MUST use RH/Pons fee tables, not Solana!
    rh_with_none = exit_cost.fee_fraction(0.05, None, program_label=None, market=markets.RH)
    rh_with_label = exit_cost.fee_fraction(0.05, None, program_label=exit_cost.PONS_LABEL, market=markets.RH)
    sol_fee = exit_cost.fee_fraction(0.05, None, program_label=None, market=None)
    assert rh_with_none == pytest.approx(rh_with_label)
    assert rh_with_none != pytest.approx(sol_fee)

    # impact_fraction(nan) / inf / non-finite value MUST NOT return NaN!
    for v, r in (
        (1.0, float("nan")),
        (1.0, float("inf")),
        (1.0, float("-inf")),
        (float("nan"), 10.0),
        (float("inf"), 10.0),
    ):
        imp = exit_cost.impact_fraction(v, r)
        assert math.isfinite(imp) and 0.0 <= imp <= 1.0
    ec = exit_cost.exit_cost_fraction(1.0, float("nan"), None, program_label=None, market=markets.RH)
    assert math.isfinite(ec) and 0.0 <= ec <= 1.0


def test_struct09_broker_paper_and_ledger_and_gap_reject_nan_inf(db_conn):
    # Suite 2 Test 11 (inverted): PaperBroker.quote_sell(price=NaN) MUST NOT return NaN!
    pos = {"id": 1, "mint": "M_NAN", "qty": 1_000_000, "decimals": 6, "cost_sol": 0.1,
           "last_mark_price": 0.0002, "entry_price": 0.0001}
    q_nan = broker_paper.PaperBroker.quote_sell(position=pos, price=float("nan"), res_quote_sol=100.0, mcap_sol=500.0, program_label=None)
    q_inf = broker_paper.PaperBroker.quote_sell(position=pos, price=float("inf"), res_quote_sol=100.0, mcap_sol=500.0, program_label=None)
    q_none = broker_paper.PaperBroker.quote_sell(position=pos, price=None, res_quote_sol=100.0, mcap_sol=500.0, program_label=None)
    assert math.isfinite(q_nan) and q_nan == pytest.approx(q_none) and q_nan > 0.0
    assert math.isfinite(q_inf) and q_inf == pytest.approx(q_none)
    # Without valid fallback prices, quote_sell returns 0.0 (never NaN)
    pos_bad = {"id": 1, "mint": "M_NAN", "qty": 1_000_000, "decimals": 6, "cost_sol": 0.1,
               "last_mark_price": float("nan"), "entry_price": float("nan")}
    assert broker_paper.PaperBroker.quote_sell(position=pos_bad, price=float("nan"), res_quote_sol=100.0, mcap_sol=500.0, program_label=None) == 0.0

    # PaperBroker.sell(price=NaN / Inf) refuses cleanly without touching DB
    book = f"replay_nan_{uuid.uuid4().hex[:6]}"
    pb = broker_paper.PaperBroker(book)
    f_nan = pb.sell(db_conn, position=pos, decision_id=None, price=float("nan"), res_quote_sol=100.0, mcap_sol=500.0, program_label=None, forced_kind=None)
    f_inf = pb.sell(db_conn, position=pos, decision_id=None, price=float("inf"), res_quote_sol=100.0, mcap_sol=500.0, program_label=None, forced_kind=None)
    assert not f_nan.ok and "non-finite" in f_nan.reason
    assert not f_inf.ok and "non-finite" in f_inf.reason

    # ledger.py rejects NaN/Inf on open_position, close_position, realize_partial, record_wealth_mark
    with pytest.raises(ValueError):
        ledger.open_position(db_conn, book=book, mint="M", pool=None, qty_raw=100, cost_sol=float("nan"), entry_price=1.0, decision_id=None, fees_sol=0.0)
    with pytest.raises(ValueError):
        ledger.close_position(db_conn, position_id=1, exit_price=float("inf"), proceeds_sol=0.1, fees_sol=0.0, decision_id=None, forced_kind=None)
    with pytest.raises(ValueError):
        ledger.realize_partial(db_conn, position_id=1, qty_raw=10, cost_part=0.1, proceeds_sol=float("nan"), fees_sol=0.0, price=1.0)
    with pytest.raises(ValueError):
        ledger.record_wealth_mark(
            db_conn, beat_id=1, book=book, ts=datetime.now(timezone.utc),
            sol_free=1.0, positions_value=0.0, exit_cost=0.0, wealth=float("nan"),
            peak=1.0, drawdown=0.0, exposure=0.0, n_open=0,
        )

    # live_mirror.gap() filters NaN/Inf pairs cleanly instead of disabling the pause check
    class _NanGapConn:
        def execute(self, sql, params=None):
            if "FROM positions l" in sql:
                return SimpleNamespace(fetchall=lambda: [
                    {"rl": float("nan"), "rp": 0.02},
                    {"rl": -0.05, "rp": 0.02},
                    {"rl": -0.04, "rp": 0.02},
                ])
            if "FROM circuit_state" in sql:
                return SimpleNamespace(fetchone=lambda: {"fail_count": 0, "tripped": False, "kill_switch": False,
                                                        "kill_reason": None, "peak_wealth": None, "entries_paused": True,
                                                        "last_failure_ts": None, "kill_kind": None})
            return SimpleNamespace(fetchone=lambda: None, fetchall=lambda: [])

    out = live_mirror.gap(_NanGapConn(), book="live", mirror="paper_selector", add_kind="selector_add",
                          circuit=1, source="fly_live", alert="{gap:.1f} {n}", trades=2, gap_max=0.02)
    assert out["trades"] == 2 and math.isfinite(out["live_mean"]) and out.get("paused") is True


def test_struct09_broker_live_rejects_bad_out_amount_and_degraded_sell_quote(db_conn, clean_sol_circuit):
    kp = Keypair()

    class _MockRpc:
        def __init__(self):
            self.lamports = 2 * LAM
            self.tokens = {MINT: 1_000_000}
            self.landed = set()

        def get_balance(self, pk):
            return self.lamports

        def get_token_accounts_by_owner(self, pk):
            return [{"address": "ata-m", "mint": MINT, "amount": self.tokens[MINT], "decimals": 6, "lamports": 0}]

        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 9, "err": None, "confirmationStatus": "confirmed"} if s in self.landed else None for s in sigs]

        def get_block_height(self, commitment="confirmed"):
            return 100

        def get_transaction(self, sig, encoding="jsonParsed", commitment="confirmed"):
            return {"slot": 9, "meta": {"err": None, "fee": 5000}} if sig in self.landed else None

    class _MockJup:
        def __init__(self, out_amount, min_out="1"):
            self.out_amount = out_amount
            self.min_out = min_out
            self.executes = 0

        def program_id_to_label(self):
            return {FAKE_DEX: "FakeDex"}

        def order(self, input_mint, output_mint, amount, taker=None, slippage_bps=None, exclude_routers="jupiterz"):
            resp = {
                "transaction": _unsigned_tx_b64(kp),
                "requestId": str(uuid.uuid4()),
                "lastValidBlockHeight": "300",
                "signatureFeePayer": taker,
                "taker": taker,
                "otherAmountThreshold": self.min_out,
            }
            if self.out_amount is not None:
                resp["outAmount"] = self.out_amount
            return resp

        def execute(self, signed_b64, request_id, lvbh=None):
            self.executes += 1
            sig = transaction_id(signed_b64)
            rpc.tokens[MINT] = 0
            rpc.lamports += int(self.out_amount)
            rpc.landed.add(sig)
            return {"status": "Success", "signature": sig, "slot": "9", "code": 0}

    did = random.randrange(1 << 40)
    try:
        # 1) Missing, zero, and non-finite outAmount MUST be rejected before signing/executing
        for bad_out in (None, "0", "-10", "NaN", "Infinity", float("nan")):
            rpc = _MockRpc()
            jup = _MockJup(bad_out, min_out="100")
            broker = broker_live.LiveBroker(rpc=rpc, jup=jup, signer=_Signer(kp))
            r = broker.swap(None, decision_id=did, book="live", side="buy", mint=MINT, amount_in=10_000_000,
                            slippage_bps=150, max_slippage_bps=300, step_bps=100, decimals=6)
            assert not r.ok and r.status == "order_error" and "outAmount" in (r.error or "")
            assert jup.executes == 0

        # 2) Wildly degraded sell quote (0.001 SOL for 1 token when mark is 0.01 SOL -> 10% < 25%) refused!
        rpc = _MockRpc()
        jup_deg = _MockJup("1000000", min_out="985000")
        broker = broker_live.LiveBroker(rpc=rpc, jup=jup_deg, signer=_Signer(kp))
        r_refused = broker.swap(None, decision_id=did, book="live", side="sell", mint=MINT, amount_in=1_000_000,
                                slippage_bps=150, max_slippage_bps=300, step_bps=100,
                                ref_price=0.01, decimals=6, forced_kind=None)
        assert not r_refused.ok and r_refused.status == "quote_degraded" and jup_deg.executes == 0

        # 3) Same degraded sell quote with forced_kind == 'liquidation' MUST proceed!
        r_liq = broker.swap(None, decision_id=did, book="live", side="sell", mint=MINT, amount_in=1_000_000,
                            slippage_bps=150, max_slippage_bps=300, step_bps=100,
                            ref_price=0.01, decimals=6, forced_kind="liquidation")
        assert r_liq.ok and jup_deg.executes == 1
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fills WHERE order_id IN (SELECT id FROM orders WHERE decision_id = %s)", (did,))
            conn.execute("DELETE FROM orders WHERE decision_id = %s", (did,))


# ==============================================================================
# 9. [BONUS P2-3b & Deep-Audit Closure] broadcast_unknown, xact lock, savepoint rollback,
#    unknown order reconcile/withdrawal block, mark lock exclusion & NaN/Inf guards
# ==============================================================================
def test_bonus_p2_3b_has_open_rh_spot_includes_broadcast_unknown(db_conn):
    tx_hash = f"0x{uuid.uuid4().hex}{uuid.uuid4().hex[:32]}"
    with transaction() as conn:
        has_tbl = conn.execute("SELECT to_regclass('rh_spot_txs') AS t").fetchone()["t"]
        assert has_tbl is not None
        prior_pos = conn.execute("SELECT id FROM positions WHERE book = 'live_rh_spot' AND status = 'open'").fetchall()
        prior_txs = conn.execute("SELECT id, status, applied_at FROM rh_spot_txs WHERE applied_at IS NULL AND status IN ('signed', 'sent', 'broadcast_unknown')").fetchall()
        prior_intents = conn.execute("SELECT id, state FROM rh_spot_intents WHERE state NOT IN ('done', 'failed', 'aborted')").fetchall()
        if prior_pos or prior_txs or prior_intents:
            pytest.skip("test DB has pre-existing open rh_spot state")
        assert live_first.has_open_rh_spot(conn) is False
        tx_id = conn.execute(
            "INSERT INTO rh_spot_txs (kind, from_addr, nonce, hash, raw, status) "
            "VALUES ('swap', '0x1111111111111111111111111111111111111111', 999999, %s, '0x00', 'broadcast_unknown') RETURNING id",
            (tx_hash,),
        ).fetchone()["id"]
    try:
        assert live_first.has_open_rh_spot() is True
        with transaction() as conn:
            conn.execute("UPDATE rh_spot_txs SET applied_at = now() WHERE id = %s", (tx_id,))
        assert live_first.has_open_rh_spot() is False
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_spot_txs WHERE id = %s", (tx_id,))


def test_cons04_live_order_xact_lock_prevents_concurrent_commit(db_conn, monkeypatch):
    mint = f"XACT_{uuid.uuid4().hex[:8]}"
    did = random.randrange(1 << 40)
    xkey = broker_live.live_order_xact_key("live", mint)
    with transaction() as conn:
        oid = conn.execute(
            "INSERT INTO orders (decision_id, book, side, input_mint, output_mint, amount_in, status) "
            "VALUES (%s, 'live', 'buy', %s, %s, 1000, 'ordered') RETURNING id",
            (did, config.WSOL_MINT, mint),
        ).fetchone()["id"]
    broker = broker_live.LiveBroker(rpc=SimpleNamespace(), jup=SimpleNamespace(), signer=SimpleNamespace())
    monkeypatch.setattr(broker_live.time, "sleep", lambda _s: None)
    # Advance monotonic past 2.0s deadline on 3rd check so test finishes instantaneously
    ticks = iter([0.0, 0.5, 2.5, 3.0])
    monkeypatch.setattr(broker_live.time, "monotonic", lambda: next(ticks, 3.0))
    try:
        with transaction() as holder:
            assert holder.execute("SELECT pg_try_advisory_xact_lock(%s) AS ok", (xkey,)).fetchone()["ok"] is True
            with pytest.raises(RuntimeError, match="live order xact lock"):
                broker._persist_submitted_order(
                    oid, book="live", mint=mint, execute_request={"signedTransaction": "x"},
                    signature="sig-xact", last_valid_block_height=200,
                )
        # Once holder commits/releases the xact lock, persist succeeds cleanly
        monkeypatch.setattr(broker_live.time, "monotonic", time.monotonic)
        broker._persist_submitted_order(
            oid, book="live", mint=mint, execute_request={"signedTransaction": "x"},
            signature="sig-xact", last_valid_block_height=200,
        )
        with transaction() as conn:
            row = conn.execute("SELECT signature, status FROM orders WHERE id = %s", (oid,)).fetchone()
        assert row == {"signature": "sig-xact", "status": "submitted"}
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM orders WHERE id = %s", (oid,))


def test_cons02_reconcile_startup_handles_unknown_status_and_confirmed_address_scan(db_conn, clean_sol_circuit):
    mint = f"UNK_{uuid.uuid4().hex[:8]}"
    now_dt = datetime.now(timezone.utc)
    bot_pk = str(Keypair().pubkey())
    sig_unk = f"unksig-{uuid.uuid4().hex[:8]}"
    seen_commitments = []
    with transaction() as conn:
        prior = conn.execute(
            "SELECT id, status, error FROM orders WHERE book = 'live' "
            "AND status IN ('created', 'ordered', 'submitted', 'confirming', 'executed', 'execute_error', 'unknown')"
        ).fetchall()
        conn.execute(
            "UPDATE orders SET status = 'expired' WHERE book = 'live' "
            "AND status IN ('created', 'ordered', 'submitted', 'confirming', 'executed', 'execute_error', 'unknown')"
        )
        oid_null = conn.execute(
            "INSERT INTO orders (book, ts, side, input_mint, output_mint, amount_in, status) "
            "VALUES ('live', %s, 'buy', %s, %s, 1000000, 'ordered') RETURNING id",
            (now_dt, config.WSOL_MINT, mint),
        ).fetchone()["id"]
        oid_unk = conn.execute(
            "INSERT INTO orders (book, ts, side, input_mint, output_mint, amount_in, signature, last_valid_block_height, status) "
            "VALUES ('live', %s, 'buy', %s, %s, 1000000, %s, 200, 'unknown') RETURNING id",
            (now_dt, config.WSOL_MINT, mint, sig_unk),
        ).fetchone()["id"]

    class _ScanRpc:
        def get_signatures_for_address(self, pk, limit=50, commitment="finalized"):
            seen_commitments.append(commitment)
            return []

        def get_signature_statuses(self, sigs, search_history=False):
            return [None]

        def get_block_height(self, commitment="confirmed"):
            return 210

        def get_transaction(self, sig, commitment="confirmed"):
            return None

    try:
        w = worker.ExecutionWorker(SimpleNamespace(rpc=_ScanRpc(), pubkey=bot_pk), threads=1)
        try:
            out = w.reconcile_startup()
        finally:
            w.stop(timeout=5)
        assert seen_commitments == ["confirmed"]
        assert out["checked"] == 2 and out["expired"] == 1 and out["failed"] == 1 and out["paused"] is False
        with transaction() as conn:
            assert conn.execute("SELECT status FROM orders WHERE id = %s", (oid_unk,)).fetchone()["status"] == "expired"
            assert conn.execute("SELECT status FROM orders WHERE id = %s", (oid_null,)).fetchone()["status"] == "unsent"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM orders WHERE id IN (%s, %s)", (oid_null, oid_unk))
            for r in prior:
                conn.execute("UPDATE orders SET status = %s, error = %s WHERE id = %s", (r["status"], r["error"], r["id"]))


def test_struct03_withdraw_blocks_execute_error_unknown_and_mark_skips_under_wallet_lock(db_conn, monkeypatch):
    kp, to = Keypair(), str(Keypair().pubkey())
    me = str(kp.pubkey())
    monkeypatch.setattr(config, "FUNDING_ADDRESSES", [to])
    monkeypatch.setattr(config, "SOLANA_CLUSTER", "mainnet-beta")
    monkeypatch.setattr(sol_withdraw, "assert_withdraw_allowed", lambda dest, rpc=None: None)
    monkeypatch.setattr(sol_withdraw, "LOCK_WAIT_S", 0.15)
    monkeypatch.setattr(broker_live, "unsettled_closes", lambda: False)

    # 1) withdraw() refuses when an order is in 'execute_error' or 'unknown'
    for bad_st in ("execute_error", "unknown"):
        with transaction() as c:
            oid = c.execute(
                "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, status) "
                "VALUES ('live', 'buy', %s, %s, 1000, %s) RETURNING id",
                (config.WSOL_MINT, MINT, bad_st),
            ).fetchone()["id"]
        try:
            with pytest.raises(sol_withdraw.WithdrawRefused, match=bad_st):
                sol_withdraw.withdraw(0.5, to, rpc=SimpleNamespace(get_balance=lambda pk: 2 * LAM), keypair=kp)
        finally:
            with transaction() as c:
                c.execute("DELETE FROM orders WHERE id = %s", (oid,))

    # 2) LiveMirror._mark() returns None while exclusive SOL_WALLET_TX_LOCK is held (preventing phantom peak spike)
    w_stub = SimpleNamespace(busy=threading.Lock(), pending=lambda: set(), on_done=None)
    mirror = fly_live.LiveMirror(7200.0, broker=SimpleNamespace(rpc=SimpleNamespace(get_balance=lambda pk: 5 * LAM), pubkey=me), worker=w_stub)
    c_wd = connect(autocommit=True)
    try:
        assert c_wd.execute("SELECT pg_try_advisory_lock(%s) AS ok", (broker_live.SOL_WALLET_TX_LOCK,)).fetchone()["ok"]
        with transaction() as c:
            ctx = SimpleNamespace(conn=c, prices={}, resqs={}, last_resq=lambda m: 100.0, mcap=lambda m, p: None, fee=lambda m: None)
            assert mirror._wealth(c, ctx) is None
    finally:
        c_wd.execute("SELECT pg_advisory_unlock(%s)", (broker_live.SOL_WALLET_TX_LOCK,))
        c_wd.close()


def test_struct08_nested_defer_submits_scope_rolls_back_failed_savepoint():
    class _MemW:
        def __init__(self):
            self.submitted = []
            self.on_done = None

        def submit(self, req):
            self.submitted.append(req)
            return True

        def pending(self):
            return set()

        def selling(self):
            return set()

    w = _MemW()
    mirror = fly_live.LiveMirror(60.0, broker=SimpleNamespace(rpc=None, pubkey="PK"), worker=w)
    r1 = worker.ExecRequest(decision_id=1, mint="M1", pool="P", side="sell", amount_in=10, slippage_bps=100, max_slippage_bps=300, decimals=6)
    r2 = worker.ExecRequest(decision_id=2, mint="M2", pool="P", side="sell", amount_in=10, slippage_bps=100, max_slippage_bps=300, decimals=6)
    with live_mirror.defer_submits_scope() as deferred:
        assert mirror._submit_order(r1) is True
        try:
            with live_mirror.defer_submits_scope():
                assert mirror._submit_order(r2) is True
                raise RuntimeError("savepoint abort")
        except RuntimeError:
            pass
    live_mirror.flush_deferred_scope(deferred)
    assert [r.mint for r in w.submitted] == ["M1"]


def test_struct09_additional_nan_inf_guards_take_profit_mark_and_quote_buy(db_conn, monkeypatch):
    # at_take_profit rejects Inf/NaN
    p = {"entry_price": 0.001, "take_profit_x": 2.0}
    assert paper_trading.at_take_profit(p, 0.002) is True
    assert paper_trading.at_take_profit(p, float("inf")) is False
    assert paper_trading.at_take_profit(p, float("nan")) is False
    assert paper_trading.at_take_profit({"entry_price": 0.001, "take_profit_x": float("nan")}, 0.002) is False

    # quote_buy rejects bool / non-numeric / NaN cleanly without raising
    for bad in (True, "bad", float("nan"), float("inf"), -1.0):
        q = broker_paper.PaperBroker.quote_buy(size_sol=bad, price=0.001, res_quote_sol=100.0, mcap_sol=500.0, decimals=6, program_label=None)
        assert not q.ok
    assert exit_cost.label_size(float("nan")) == pytest.approx(config.LABEL_SIZE_SOL)
    assert exit_cost.label_size("bad") == pytest.approx(config.LABEL_SIZE_SOL)

    # fly_live._mark() falls back to entry_price when last_mark_price is NaN (never marks at 0.0!)
    monkeypatch.setattr(broker_live, "unsettled_closes", lambda: False)
    w_stub = SimpleNamespace(busy=threading.Lock(), pending=lambda: set(), on_done=None)
    mirror = fly_live.LiveMirror(7200.0, broker=SimpleNamespace(rpc=SimpleNamespace(get_balance=lambda pk: 1 * LAM), pubkey="PK"), worker=w_stub)
    monkeypatch.setattr(
        ledger, "open_positions",
        lambda conn, book: [{"mint": "M1", "qty": 1_000_000, "decimals": 6, "cost_sol": 0.5, "entry_price": 0.5, "last_mark_price": float("nan"), "program_label": None}],
    )
    with transaction() as c:
        ctx = SimpleNamespace(conn=c, prices={}, resqs={"M1": 1000.0}, last_resq=lambda m: 1000.0, mcap=lambda m, px: 500.0, fee=lambda m: None)
        w = mirror._wealth(c, ctx)
    assert w is not None and math.isfinite(w["wealth"]) and w["gross"] == pytest.approx(0.5)
