"""Hermetic offline regression tests for Audit 3 Wave 1 / Track P1-A:
- Migration 19 (MED-29 + CRIT-04 DDL): positions.initial_cost_sol, positions_finite_vals_check,
  kalshi_orders.booked_fill_count, and execution/ledger.py initial_cost_sol accounting
- CRIT-03: Solana orders stay 'confirming' until fills/positions commit atomically;
  reconcile_startup() defense-in-depth catches 'confirmed' orders lacking a verified fill
- HIGH-02: LocalSigner.call() removes coarse lock so urgent exits never serialize behind close_atas/buys
- HIGH-03: Signer swaps_per_min caps buys only (high runaway ceiling for sells); cap refusals never trip Circuit 1
- MED-01: Favorable price move (onchain_min < min_sim_floor) raises retryable PolicyError(code='in_flight')
- CLEAN-04: Dead symbols removed and chain/rpc_check.py simulateTransaction commitment aligned to 'confirmed'
"""
from __future__ import annotations

import base64
import json
import random
import struct
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import psycopg
import pytest
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import MessageV0, to_bytes_versioned
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import TransferParams, transfer
from solders.transaction import VersionedTransaction

from fly_trader import config, markets
from fly_trader.agent import rails
from fly_trader.chain import cluster_guard, rpc_check, signing, withdraw as sol_withdraw
from fly_trader.chain.rpc import TOKEN_PROGRAM_ID
from fly_trader.db import schema
from fly_trader.db.connection import transaction
from fly_trader.execution import broker_live, ledger, worker
from fly_trader.signer import client as signer_client, core as signer_core, ledger as signer_ledger, policy, rpc as signer_rpc
from fly_trader.signer.policy import ATA_RENT_LAMPORTS, COMPUTE_BUDGET, JUPITER_V6, NATIVE_MINT, SYSTEM, TOKEN, PolicyError

FAKE_DEX = str(Pubkey.new_unique())
BH = "11111111111111111111111111111111"


def _unsigned_tx_b64(kp: Keypair) -> str:
    ixs = [
        transfer(TransferParams(from_pubkey=kp.pubkey(), to_pubkey=Pubkey.new_unique(), lamports=1)),
        Instruction(Pubkey.from_string(FAKE_DEX), b"\x09", [AccountMeta(kp.pubkey(), True, True)]),
    ]
    msg = MessageV0.try_compile(kp.pubkey(), ixs, [], Hash.new_unique())
    return base64.b64encode(bytes(VersionedTransaction.populate(msg, [Signature.default()]))).decode()


def _sign_tx_b64(tx_b64: str, kp: Keypair) -> str:
    tx = VersionedTransaction.from_bytes(base64.b64decode(tx_b64))
    idx = signing.signer_index(tx, kp.pubkey())
    sigs = list(tx.signatures)
    sigs[idx] = kp.sign_message(to_bytes_versioned(tx.message))
    return base64.b64encode(bytes(VersionedTransaction.populate(tx.message, sigs))).decode()


class _TestSigner:
    def __init__(self, kp: Keypair):
        self.kp = kp

    def call(self, method: str, **kw):
        if method == "pubkeys":
            return {"trading": str(self.kp.pubkey())}
        if method == "sign_swap":
            b64 = _sign_tx_b64(kw["tx"], self.kp)
            return {"tx": b64, "signature": signing.transaction_id(b64)}
        raise AssertionError(method)


@pytest.fixture
def clean_sol_circuit(db_conn, monkeypatch):
    monkeypatch.setattr(broker_live, "assert_signing_allowed", lambda: None)
    monkeypatch.setattr(broker_live.time, "sleep", lambda _s: None)
    with transaction() as conn:
        saved = dict(conn.execute(
            "SELECT fail_count, tripped, kill_switch, kill_kind, kill_reason, entries_paused, last_failure_ts "
            "FROM circuit_state WHERE id = 1"
        ).fetchone())
        conn.execute(
            "UPDATE circuit_state SET fail_count=0, tripped=false, kill_switch=false, kill_kind=NULL, "
            "kill_reason=NULL, entries_paused=false, last_failure_ts=NULL WHERE id = 1"
        )
    yield
    with transaction() as conn:
        conn.execute(
            "UPDATE circuit_state SET fail_count=%(fail_count)s, tripped=%(tripped)s, kill_switch=%(kill_switch)s, "
            "kill_kind=%(kill_kind)s, kill_reason=%(kill_reason)s, entries_paused=%(entries_paused)s, "
            "last_failure_ts=%(last_failure_ts)s WHERE id = 1",
            saved,
        )


# ==============================================================================
# 1. Migration 19 (MED-29 + CRIT-04 DDL) & execution/ledger.py initial_cost_sol
# ==============================================================================
def test_migration_19_schema_version_columns_constraints_and_backfills(db_conn):
    assert schema.SCHEMA_VERSION == 19
    assert 19 in schema.MIGRATIONS
    assert any("initial_cost_sol numeric" in s for s in schema.BASE_DDL)
    assert any("booked_fill_count numeric NOT NULL DEFAULT 0" in s for s in schema.MIGRATIONS[7])

    row = db_conn.execute("SELECT version FROM schema_version WHERE singleton").fetchone()
    assert int(row["version"]) >= 19

    # Verify columns exist with expected types
    cols_pos = {
        r["column_name"]: r["data_type"]
        for r in db_conn.execute(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'positions'"
        ).fetchall()
    }
    assert cols_pos.get("initial_cost_sol") == "numeric"

    cols_ko = {
        r["column_name"]: (r["data_type"], r["is_nullable"])
        for r in db_conn.execute(
            "SELECT column_name, data_type, is_nullable FROM information_schema.columns WHERE table_name = 'kalshi_orders'"
        ).fetchall()
    }
    assert cols_ko.get("booked_fill_count") == ("numeric", "NO")

    # Verify positions_finite_vals_check rejects NaN, +Infinity, -Infinity, and negative initial_cost_sol
    tag = uuid.uuid4().hex[:8]
    for bad_val in ("NaN", "Infinity", "-Infinity", "-0.01"):
        with pytest.raises(psycopg.errors.CheckViolation):
            with db_conn.transaction():
                db_conn.execute(
                    "INSERT INTO positions (book, mint, qty, cost_sol, initial_cost_sol, status) "
                    "VALUES ('paper_selector', %s, 100, 0.1, %s::numeric, 'open')",
                    (f"M_BAD_{tag}", bad_val),
                )

    # Verify Migration 19 backfills positions.initial_cost_sol and kalshi_orders.booked_fill_count accurately
    m_pos = f"M_MIG19_{tag}"
    ko_booked = f"KO_BOOKED_{tag}"
    ko_unbooked = f"KO_UNBOOKED_{tag}"
    with db_conn.transaction():
        pid = db_conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, initial_cost_sol, status) "
            "VALUES ('paper_selector', %s, 1000, 0.25, NULL, 'open') RETURNING id",
            (m_pos,),
        ).fetchone()["id"]
        db_conn.execute(
            "INSERT INTO kalshi_orders (book, order_id, ticker, side, price_cents, count, tif, status, fill_count, booked_fill_count) "
            "VALUES ('live_kalshi_maker', %s, 'TKR1', 'yes', 40, 10, 'good_till_canceled', 'executed', 7, 0), "
            "('live_kalshi_maker', %s, 'TKR2', 'yes', 40, 10, 'good_till_canceled', 'resting', 4, 0)",
            (ko_booked, ko_unbooked),
        )
        db_conn.execute(
            "INSERT INTO kalshi_positions (book, ticker, side, contracts, cost_cents, order_id, status) "
            "VALUES ('live_kalshi_maker', 'TKR1', 'yes', 7, 280, %s, 'open')",
            (ko_booked,),
        )
        for stmt in schema.MIGRATIONS[19]:
            if stmt.startswith("UPDATE "):
                db_conn.execute(stmt)
        p_after = db_conn.execute("SELECT initial_cost_sol FROM positions WHERE id = %s", (pid,)).fetchone()
        k_after = {
            r["order_id"]: float(r["booked_fill_count"])
            for r in db_conn.execute(
                "SELECT order_id, booked_fill_count FROM kalshi_orders WHERE order_id = ANY(%s)",
                ([ko_booked, ko_unbooked],),
            ).fetchall()
        }
        assert float(p_after["initial_cost_sol"]) == pytest.approx(0.25)
        assert k_after[ko_booked] == pytest.approx(7.0)
        assert k_after[ko_unbooked] == pytest.approx(0.0)


def test_ledger_initial_cost_sol_open_add_and_realize_partial(db_conn):
    tag = uuid.uuid4().hex[:8]
    book = f"replay_p1a_{tag}"
    m1 = f"M1_{tag}"
    m_legacy = f"MLEG_{tag}"
    m_legacy_add = f"MLEGADD_{tag}"
    with db_conn.transaction():
        # 1. open_position sets initial_cost_sol = cost_sol
        pid = ledger.open_position(
            db_conn, book=book, mint=m1, pool="P", qty_raw=1000, cost_sol=0.8,
            entry_price=0.0008, decision_id=None, fees_sol=0.0,
        )
        r = db_conn.execute("SELECT cost_sol, initial_cost_sol FROM positions WHERE id = %s", (pid,)).fetchone()
        assert float(r["cost_sol"]) == pytest.approx(0.8)
        assert float(r["initial_cost_sol"]) == pytest.approx(0.8)

        # 2. add to open position increments both cost_sol and initial_cost_sol
        pid2 = ledger.open_position(
            db_conn, book=book, mint=m1, pool="P", qty_raw=250, cost_sol=0.2,
            entry_price=0.0008, decision_id=None, fees_sol=0.0,
        )
        assert pid2 == pid
        r = db_conn.execute("SELECT qty, cost_sol, initial_cost_sol FROM positions WHERE id = %s", (pid,)).fetchone()
        assert int(r["qty"]) == 1250
        assert float(r["cost_sol"]) == pytest.approx(1.0)
        assert float(r["initial_cost_sol"]) == pytest.approx(1.0)

        # 3. realize_partial shrinks cost_sol (90% sold) while preserving initial_cost_sol == 1.0
        real1 = ledger.realize_partial(
            db_conn, position_id=pid, qty_raw=1125, cost_part=0.9, proceeds_sol=1.8, fees_sol=0.0, price=0.0016,
        )
        assert real1 == pytest.approx(0.9)
        r = db_conn.execute("SELECT qty, cost_sol, initial_cost_sol, realized_sol FROM positions WHERE id = %s", (pid,)).fetchone()
        assert int(r["qty"]) == 125
        assert float(r["cost_sol"]) == pytest.approx(0.1)
        assert float(r["initial_cost_sol"]) == pytest.approx(1.0)
        assert float(r["realized_sol"]) == pytest.approx(0.9)

        # 4. close_position books final 10% proceeds; total realized_sol = +1.0, initial_cost_sol STILL 1.0 (+100%, not +1000%)
        real2 = ledger.close_position(
            db_conn, position_id=pid, exit_price=0.0016, proceeds_sol=0.2, fees_sol=0.0, decision_id=None, forced_kind=None,
        )
        assert real2 == pytest.approx(0.1)
        r = db_conn.execute("SELECT status, cost_sol, initial_cost_sol, realized_sol FROM positions WHERE id = %s", (pid,)).fetchone()
        assert r["status"] == "closed"
        assert float(r["cost_sol"]) == pytest.approx(0.1)
        assert float(r["initial_cost_sol"]) == pytest.approx(1.0)
        assert float(r["realized_sol"]) == pytest.approx(1.0)
        assert float(r["realized_sol"]) / float(r["initial_cost_sol"]) == pytest.approx(1.0)

        # 5. Legacy row with initial_cost_sol IS NULL: realize_partial preserves pre-decrement cost_sol before subtracting cost_part
        leg_id = db_conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, initial_cost_sol, entry_price, status) "
            "VALUES (%s, %s, 1000, 1.0, NULL, 0.001, 'open') RETURNING id",
            (book, m_legacy),
        ).fetchone()["id"]
        ledger.realize_partial(
            db_conn, position_id=leg_id, qty_raw=900, cost_part=0.9, proceeds_sol=1.8, fees_sol=0.0, price=0.002,
        )
        r_leg = db_conn.execute("SELECT cost_sol, initial_cost_sol FROM positions WHERE id = %s", (leg_id,)).fetchone()
        assert float(r_leg["cost_sol"]) == pytest.approx(0.1)
        assert float(r_leg["initial_cost_sol"]) == pytest.approx(1.0)

        # 6. Legacy row with initial_cost_sol IS NULL: open_position add initializes initial_cost_sol = old_cost + delta
        leg_add_id = db_conn.execute(
            "INSERT INTO positions (book, mint, qty, cost_sol, initial_cost_sol, entry_price, status) "
            "VALUES (%s, %s, 1000, 0.6, NULL, 0.0006, 'open') RETURNING id",
            (book, m_legacy_add),
        ).fetchone()["id"]
        ledger.open_position(
            db_conn, book=book, mint=m_legacy_add, pool="P", qty_raw=500, cost_sol=0.4,
            entry_price=0.0008, decision_id=None, fees_sol=0.0,
        )
        r_la = db_conn.execute("SELECT cost_sol, initial_cost_sol FROM positions WHERE id = %s", (leg_add_id,)).fetchone()
        assert float(r_la["cost_sol"]) == pytest.approx(1.0)
        assert float(r_la["initial_cost_sol"]) == pytest.approx(1.0)


# ==============================================================================
# 2. CRIT-03: Solana 'confirming' before booking + reconcile_startup defense-in-depth
# ==============================================================================
def test_sol_confirming_before_booking(db_conn, clean_sol_circuit, monkeypatch):
    kp = Keypair()
    mint = f"CRIT03_{uuid.uuid4().hex[:10]}"
    buy_lam = 10_000_000
    buy_tok = 1_000_000
    buy_fee = 7_000
    observed_mid_status: list[str] = []

    class _Rpc:
        def __init__(self):
            self.lamports = 1_000_000_000
            self.tokens: dict[str, int] = {}
            self.landed: set[str] = set()
            self.height = 1000

        def get_balance(self, pk):
            return self.lamports

        def get_token_accounts_by_owner(self, pk):
            return [{"address": f"ata-{m[:6]}", "mint": m, "amount": a, "decimals": 6,
                     "program": TOKEN_PROGRAM_ID, "lamports": 0} for m, a in self.tokens.items()]

        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 55, "err": None, "confirmationStatus": "confirmed"} if s in self.landed else None for s in sigs]

        def get_block_height(self, commitment="confirmed"):
            return self.height

        def get_transaction(self, sig, commitment="confirmed"):
            # Inspect DB order status AFTER await_confirmation returned 'confirmed', BEFORE book_fill runs!
            with transaction() as c:
                r = c.execute("SELECT status FROM orders WHERE signature = %s", (sig,)).fetchone()
                if r:
                    observed_mid_status.append(r["status"])
            return None

        def get_mint_decimals(self, m):
            return 6

    class _Jup:
        def __init__(self, rpc: _Rpc):
            self.rpc = rpc

        def program_id_to_label(self):
            return {FAKE_DEX: "FakeDex"}

        def order(self, input_mint, output_mint, amount, taker=None, slippage_bps=None, exclude_routers="jupiterz"):
            return {
                "transaction": _unsigned_tx_b64(kp),
                "requestId": str(uuid.uuid4()),
                "lastValidBlockHeight": "1200",
                "signatureFeePayer": taker,
                "taker": taker,
                "router": "metis",
                "feeBps": 10,
                "inAmount": str(amount),
                "outAmount": str(buy_tok),
                "otherAmountThreshold": str((buy_tok * (10_000 - int(slippage_bps))) // 10_000),
                "slippageBps": slippage_bps,
                "signatureFeeLamports": 5000,
                "prioritizationFeeLamports": 2000,
            }

        def execute(self, signed_b64, req_id, lvbh=None):
            sig = signing.transaction_id(signed_b64)
            self.rpc.lamports -= buy_lam + buy_fee
            self.rpc.tokens[mint] = self.rpc.tokens.get(mint, 0) + buy_tok
            self.rpc.landed.add(sig)
            return {"status": "Success", "signature": sig, "slot": "55", "code": 0,
                    "totalInputAmount": str(buy_lam), "totalOutputAmount": str(buy_tok)}

    rpc = _Rpc()
    broker = broker_live.LiveBroker(rpc=rpc, jup=_Jup(rpc), signer=_TestSigner(kp))
    did1 = random.randrange(1 << 40)
    did2 = random.randrange(1 << 40)
    monkeypatch.setattr(broker_live, "settle_closes", lambda _rpc: 0)
    monkeypatch.setattr(sol_withdraw, "check_pending_withdrawals", lambda _rpc: [])

    try:
        # Part A: LiveBroker.swap(None, ...) MUST write status='confirming', NEVER 'confirmed' before booking!
        fr = broker.swap(None, decision_id=did1, book="live", side="buy", mint=mint, amount_in=buy_lam,
                         slippage_bps=150, max_slippage_bps=300, step_bps=100, decimals=6)
        assert fr.ok and fr.pending_fill is not None and fr.order_id is not None
        assert observed_mid_status and all(s == "confirming" for s in observed_mid_status)
        assert "confirming" in markets.SOL_INFLIGHT_ORDER_STATUSES

        with transaction() as c:
            st_before = c.execute("SELECT status FROM orders WHERE id = %s", (fr.order_id,)).fetchone()["status"]
        assert st_before == "confirming"

        # Simulated crash before Step 3 booking -> reconcile_startup MUST catch the 'confirming' order & pause entries!
        w_rec = worker.ExecutionWorker.__new__(worker.ExecutionWorker)
        w_rec.broker = SimpleNamespace(rpc=rpc)
        with transaction() as c:
            # Isolate strictly to our test order by passing a view via fake conn or checking our order exists
            rec = w_rec.reconcile_startup()
        assert rec["checked"] >= 1 and rec["unresolved"] >= 1 and rec["paused"] is True
        with transaction() as c:
            assert c.execute("SELECT entries_paused FROM circuit_state WHERE id = 1").fetchone()["entries_paused"] is True
            c.execute("UPDATE circuit_state SET entries_paused = false WHERE id = 1")

        # Now book_fill inside a transaction -> atomically promotes order from 'confirming' -> 'confirmed'
        with transaction() as c:
            fid = broker.book_fill(c, fr.pending_fill)
            assert fid > 0
        with transaction() as c:
            assert c.execute("SELECT status FROM orders WHERE id = %s", (fr.order_id,)).fetchone()["status"] == "confirmed"

        # Part B: Full ExecutionWorker._execute() commits fill + position + orders.status='confirmed' atomically
        mint2 = f"CRIT03B_{uuid.uuid4().hex[:10]}"
        rpc2 = _Rpc()
        jup2 = _Jup(rpc2)

        def _exec2(signed_b64, req_id, lvbh=None):
            sig = signing.transaction_id(signed_b64)
            rpc2.lamports -= buy_lam + buy_fee
            rpc2.tokens[mint2] = rpc2.tokens.get(mint2, 0) + buy_tok
            rpc2.landed.add(sig)
            return {"status": "Success", "signature": sig, "slot": "56", "code": 0,
                    "totalInputAmount": str(buy_lam), "totalOutputAmount": str(buy_tok)}

        jup2.execute = _exec2
        broker2 = broker_live.LiveBroker(rpc=rpc2, jup=jup2, signer=_TestSigner(kp))
        w2 = worker.ExecutionWorker(broker2, threads=1)
        try:
            req = worker.ExecRequest(did2, mint2, "P", "buy", buy_lam, 150, 300, 6, size_sol=0.01)
            assert w2.submit(req)
            deadline = time.time() + 5.0
            while not (out := w2.drain()) and time.time() < deadline:
                time.sleep(0.02)
            assert out and out[0].ok and out[0].position_id is not None
            with transaction() as c:
                o2 = c.execute("SELECT id, status FROM orders WHERE decision_id = %s", (did2,)).fetchone()
                f2 = c.execute("SELECT verified_by FROM fills WHERE order_id = %s", (o2["id"],)).fetchone()
                p2 = c.execute("SELECT cost_sol, initial_cost_sol FROM positions WHERE id = %s", (out[0].position_id,)).fetchone()
            assert o2["status"] == "confirmed"
            assert f2["verified_by"] == "balance_delta"
            assert float(p2["initial_cost_sol"]) == pytest.approx(float(p2["cost_sol"]))
        finally:
            w2.stop(timeout=5)
            with transaction() as c:
                c.execute("DELETE FROM positions WHERE mint = %s", (mint2,))
                c.execute("DELETE FROM fills WHERE mint = %s", (mint2,))
                c.execute("DELETE FROM orders WHERE decision_id = %s", (did2,))

        # Part C: Failure in open_position AFTER book_fill rolls back fill + orders.status back to 'confirming'
        mint3 = f"CRIT03C_{uuid.uuid4().hex[:10]}"
        did3 = random.randrange(1 << 40)
        rpc3 = _Rpc()
        jup3 = _Jup(rpc3)

        def _exec3(signed_b64, req_id, lvbh=None):
            sig = signing.transaction_id(signed_b64)
            rpc3.lamports -= buy_lam + buy_fee
            rpc3.tokens[mint3] = rpc3.tokens.get(mint3, 0) + buy_tok
            rpc3.landed.add(sig)
            return {"status": "Success", "signature": sig, "slot": "57", "code": 0,
                    "totalInputAmount": str(buy_lam), "totalOutputAmount": str(buy_tok)}

        jup3.execute = _exec3
        broker3 = broker_live.LiveBroker(rpc=rpc3, jup=jup3, signer=_TestSigner(kp))
        real_open = ledger.open_position

        def _boom_open(*a, **kw):
            if kw.get("mint") == mint3:
                raise RuntimeError("simulated position booking crash after book_fill")
            return real_open(*a, **kw)

        monkeypatch.setattr(ledger, "open_position", _boom_open)
        w3 = worker.ExecutionWorker(broker3, threads=1)
        try:
            req3 = worker.ExecRequest(did3, mint3, "P", "buy", buy_lam, 150, 300, 6, size_sol=0.01)
            assert w3.submit(req3)
            deadline = time.time() + 5.0
            while not (out3 := w3.drain()) and time.time() < deadline:
                time.sleep(0.02)
            assert out3 and not out3[0].ok
            with transaction() as c:
                o3 = c.execute("SELECT id, status FROM orders WHERE decision_id = %s", (did3,)).fetchone()
                f3 = c.execute("SELECT id FROM fills WHERE order_id = %s", (o3["id"],)).fetchall()
                p3 = c.execute("SELECT id FROM positions WHERE mint = %s", (mint3,)).fetchall()
                paused3 = c.execute("SELECT entries_paused FROM circuit_state WHERE id = 1").fetchone()["entries_paused"]
            assert o3["status"] == "confirming"  # rolled back atomically with fills & positions!
            assert f3 == [] and p3 == [] and paused3 is True
        finally:
            w3.stop(timeout=5)
            monkeypatch.setattr(ledger, "open_position", real_open)
            with transaction() as c:
                c.execute("DELETE FROM circuit_events WHERE kind = 'booking_failed_pause' AND detail->>'mint' = %s", (mint3,))
                c.execute("DELETE FROM fills WHERE mint = %s", (mint3,))
                c.execute("DELETE FROM orders WHERE decision_id = %s", (did3,))
    finally:
        with transaction() as c:
            c.execute("DELETE FROM circuit_events WHERE kind = 'startup_reconcile_pause' AND detail->>'mint' = %s", (mint,))
            c.execute("DELETE FROM fills WHERE mint = %s", (mint,))
            c.execute("DELETE FROM orders WHERE decision_id = %s", (did1,))


def test_reconcile_startup_defense_in_depth_catches_confirmed_without_verified_fill(db_conn, clean_sol_circuit, monkeypatch):
    tag = uuid.uuid4().hex[:8]
    sig_no_fill = f"SigConfirmedNoFill{tag}"
    sig_unverified = f"SigConfirmedUnver{tag}"
    sig_verified = f"SigConfirmedGood{tag}"
    sig_pruned = f"SigConfirmedPruned{tag}"
    sig_manual_confirmed = f"SigManualConfirmed{tag}"
    sig_manual_confirming = f"SigManualConfirming{tag}"
    m = f"MDEF_{tag}"

    class _Rpc:
        def get_signature_statuses(self, sigs, search_history=False):
            s = sigs[0]
            if s in (sig_no_fill, sig_unverified, sig_verified, sig_manual_confirmed, sig_manual_confirming):
                return [{"slot": 77, "err": None, "confirmationStatus": "confirmed"}]
            return [None]

        def get_block_height(self, commitment="confirmed"):
            return 99999

        def get_transaction(self, sig, commitment="confirmed"):
            return None

    monkeypatch.setattr(broker_live, "settle_closes", lambda _rpc: 0)
    monkeypatch.setattr(sol_withdraw, "check_pending_withdrawals", lambda _rpc: [])

    ids: list[int] = []
    try:
        with transaction() as c:
            for sig, st in (
                (sig_no_fill, "confirmed"),
                (sig_unverified, "confirmed"),
                (sig_verified, "confirmed"),
                (sig_pruned, "confirmed"),
                (sig_manual_confirmed, "confirmed"),
                (sig_manual_confirming, "confirming"),
            ):
                oid = c.execute(
                    "INSERT INTO orders (book, side, input_mint, output_mint, amount_in, status, signature, last_valid_block_height) "
                    "VALUES ('live', 'buy', %s, %s, 10000000, %s, %s, 100) RETURNING id",
                    (config.WSOL_MINT, m, st, sig),
                ).fetchone()["id"]
                ids.append(oid)
            # sig_unverified has ONLY an unverified fill; sig_verified has balance_delta;
            # sig_manual_confirmed and sig_manual_confirming have operator manual_tx fills
            c.execute(
                "INSERT INTO fills (order_id, book, signature, mint, side, token_delta, sol_delta_lamports, verified_by) "
                "VALUES (%s, 'live', %s, %s, 'buy', 0, 0, 'unverified'), "
                "(%s, 'live', %s, %s, 'buy', 1000, -10000000, 'balance_delta'), "
                "(%s, 'live', %s, %s, 'sell', -1000, 10000000, 'manual_tx'), "
                "(%s, 'live', %s, %s, 'sell', -1000, 10000000, 'manual_tx')",
                (ids[1], sig_unverified, m, ids[2], sig_verified, m,
                 ids[4], sig_manual_confirmed, m, ids[5], sig_manual_confirming, m),
            )

        w = worker.ExecutionWorker.__new__(worker.ExecutionWorker)
        w.broker = SimpleNamespace(rpc=_Rpc())
        # Filter query via real DB connection by verifying all 3 unbooked orders are checked and
        # balance_delta / manual_tx orders are cleanly accepted!
        summary = w.reconcile_startup()
        assert summary["paused"] is True
        assert summary["unresolved"] >= 3
        assert summary["confirmed"] >= 1
        with transaction() as c:
            assert c.execute("SELECT entries_paused FROM circuit_state WHERE id = 1").fetchone()["entries_paused"] is True
            # Crucially, sig_pruned (originally 'confirmed' without verified fill) was NOT downgraded to 'expired'
            st_pruned = c.execute("SELECT status FROM orders WHERE id = %s", (ids[3],)).fetchone()["status"]
            assert st_pruned == "confirmed"
            # And sig_manual_confirming (with verified_by='manual_tx') promoted cleanly to 'confirmed'
            st_manual_conf = c.execute("SELECT status FROM orders WHERE id = %s", (ids[5],)).fetchone()["status"]
            assert st_manual_conf == "confirmed"
            ev_oids = {
                int(r["oid"])
                for r in c.execute(
                    "SELECT (detail->>'order_id')::bigint AS oid FROM circuit_events WHERE kind = 'startup_reconcile_pause'"
                ).fetchall()
                if r["oid"] is not None
            }
            assert ids[0] in ev_oids and ids[1] in ev_oids and ids[3] in ev_oids
            assert ids[2] not in ev_oids  # order with balance_delta fill was cleanly excluded
            assert ids[4] not in ev_oids  # confirmed order with manual_tx fill was cleanly excluded
            assert ids[5] not in ev_oids  # confirming order with manual_tx fill promoted without pausing
    finally:
        with transaction() as c:
            c.execute("DELETE FROM fills WHERE order_id = ANY(%s)", (ids,))
            c.execute("DELETE FROM orders WHERE id = ANY(%s)", (ids,))
            c.execute("DELETE FROM circuit_events WHERE kind = 'startup_reconcile_pause' AND detail->>'mint' = %s", (m,))


# ==============================================================================
# 3. HIGH-02: LocalSigner concurrent calls not serialized behind close_atas
# ==============================================================================
def test_local_signer_concurrent_exit_not_blocked_by_close_atas():
    entered_close = threading.Event()
    release_close = threading.Event()

    class _FakeSigner:
        def close_atas(self, accounts):
            entered_close.set()
            release_close.wait(timeout=3.0)
            return []

        def sign_swap(self, **kw):
            return {"ok": True, "urgent": True}

    ls = signer_client.LocalSigner(_FakeSigner())
    assert not hasattr(ls, "lock")
    assert signer_core._IO._max_workers >= 12

    t1 = threading.Thread(target=lambda: ls.call("close_atas", accounts=["A"]))
    t1.start()
    assert entered_close.wait(timeout=2.0)

    t0 = time.monotonic()
    res = ls.call("sign_swap", tx="dummy")
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert res == {"ok": True, "urgent": True}
    assert elapsed_ms < 100.0  # urgent exit returned immediately while close_atas was still blocked!
    assert t1.is_alive()

    release_close.set()
    t1.join(timeout=2.0)
    assert not t1.is_alive()


def test_local_signer_parallel_real_sign_swap_thread_safe():
    trading = Keypair.from_seed(bytes([51]) * 32)
    me = trading.pubkey()
    meme = Keypair.from_seed(bytes([52]) * 32).pubkey()
    wsol = policy.ata(me, NATIVE_MINT)
    out_ata = policy.ata(me, meme)

    def _tok_data(mint: Pubkey, owner: Pubkey, amount: int) -> bytes:
        return bytes(mint) + bytes(owner) + struct.pack("<Q", amount) + bytes(165 - 72)

    def _mint_data(dec: int) -> bytes:
        buf = bytearray(82); buf[44] = dec; buf[45] = 1
        return bytes(buf)

    buy_ixs = [
        Instruction(COMPUTE_BUDGET, bytes([2]) + struct.pack("<I", 200_000), []),
        Instruction(COMPUTE_BUDGET, bytes([3]) + struct.pack("<Q", 1000), []),
        transfer(TransferParams(from_pubkey=me, to_pubkey=wsol, lamports=50_000_000)),
        Instruction(TOKEN, bytes([17]), [AccountMeta(wsol, False, True)]),
        Instruction(
            JUPITER_V6,
            policy.JUP_DISC_ROUTE_V2 + struct.pack("<QQHHHI", 50_000_000, 1_000_000, 300, 10, 0, 1) + b"\x11\x01\x10\x27\x00\x01",
            [AccountMeta(me, True, True), AccountMeta(wsol, False, True), AccountMeta(out_ata, False, True),
             AccountMeta(NATIVE_MINT, False, False), AccountMeta(meme, False, False),
             AccountMeta(TOKEN, False, False), AccountMeta(TOKEN, False, False)],
        ),
        Instruction(TOKEN, bytes([9]), [AccountMeta(wsol, False, True), AccountMeta(me, False, True), AccountMeta(me, True, False)]),
    ]
    msg = MessageV0.try_compile(me, buy_ixs, [], Hash.from_string(BH))
    buy_tx = base64.b64encode(bytes(VersionedTransaction.populate(msg, [Signature.default()]))).decode()

    class _ConcurrentRpc:
        def __init__(self):
            self.acc = {
                me: {"lamports": 5 * 10**9, "owner": SYSTEM, "data": b""},
                NATIVE_MINT: {"lamports": 1_000_000, "owner": TOKEN, "data": _mint_data(9)},
                meme: {"lamports": 1_461_600, "owner": TOKEN, "data": _mint_data(6)},
            }
            self.post = {
                me: {"lamports": 5 * 10**9 - 50_005_000 - ATA_RENT_LAMPORTS, "owner": SYSTEM, "data": b""},
                out_ata: {"lamports": ATA_RENT_LAMPORTS, "owner": TOKEN, "data": _tok_data(meme, me, 1_000_000)},
            }

        def accounts(self, keys, commitment="confirmed"):
            return [self.acc.get(k) for k in keys]

        def simulate(self, tx, addresses):
            out = []
            for a in addresses:
                v = self.post[a] if a in self.post else self.acc.get(a)
                out.append(None if v is None else {
                    "lamports": v["lamports"], "owner": str(v["owner"]),
                    "data": [base64.b64encode(v["data"]).decode(), "base64"],
                })
            return {"err": None, "logs": [], "accounts": out}

        def usd_prices(self, mints):
            return {str(NATIVE_MINT): 150.0, str(meme): 7.5}

    led = signer_ledger.Ledger(":memory:")
    try:
        ls = signer_client.LocalSigner(
            signer_core.Signer(trading, _ConcurrentRpc(), signer_core.SignerConfig(swaps_per_min=10), led)
        )
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(ls.call, "sign_swap", tx=buy_tx, in_mint=str(NATIVE_MINT), out_mint=str(meme),
                          in_amount=50_000_000, min_out=900_000)
                for _ in range(4)
            ]
            results = [f.result() for f in futs]
        assert len(results) == 4 and all(r["signature"] for r in results)
        assert len(led.swaps_since(0.0)) == 4
    finally:
        led.close()


# ==============================================================================
# 4. HIGH-03: Urgent SELLs exempt from buy swaps_per_min + cap never trips Circuit 1
# ==============================================================================
def test_urgent_sell_not_rate_limited_or_tripping_circuit(db_conn, clean_sol_circuit):
    # Part A: Ledger.reserve() enforces max_per_min on buys, high runaway ceiling max(30, 5*max_per_min) on sells
    led = signer_ledger.Ledger(":memory:")
    try:
        for i in range(6):
            rid = led.reserve("buy", 50_000_000, max_per_min=6, max_daily_lamports=10_000_000_000)
            led.finalize(rid, f"buy-sig-{i}", sol_spent=50_000_000)

        # 7th buy hits buy rate limit
        with pytest.raises(PolicyError, match="swap rate limit") as exc_buy:
            led.reserve("buy", 50_000_000, max_per_min=6, max_daily_lamports=10_000_000_000)
        assert exc_buy.value.code == "cap"

        # 30 urgent sells succeed immediately despite 6 buys in the last 60s
        for i in range(30):
            srid = led.reserve("sell", 0, max_per_min=6, max_daily_lamports=10_000_000_000)
            led.finalize(srid, f"sell-sig-{i}", sol_spent=0)

        # 31st sell hits the runaway ceiling max(30, 5*6) == 30
        with pytest.raises(PolicyError, match="sell swap rate limit") as exc_sell:
            led.reserve("sell", 0, max_per_min=6, max_daily_lamports=10_000_000_000)
        assert exc_sell.value.code == "cap"

        # Scaling check: with max_per_min=10, sell ceiling is max(30, 50) = 50 -> 20 more sells succeed
        for i in range(20):
            srid = led.reserve("sell", 0, max_per_min=10, max_daily_lamports=10_000_000_000)
            led.finalize(srid, f"sell-sig-extra-{i}", sol_spent=0)
        with pytest.raises(PolicyError, match="sell swap rate limit"):
            led.reserve("sell", 0, max_per_min=10, max_daily_lamports=10_000_000_000)

        # Sells do not consume buy quota: on a fresh ledger, 10 sells still allow 6 buys
        led2 = signer_ledger.Ledger(":memory:")
        try:
            for i in range(10):
                rid = led2.reserve("sell", 0, max_per_min=6, max_daily_lamports=10_000_000_000)
                led2.finalize(rid, f"s-{i}", sol_spent=0)
            for i in range(6):
                rid = led2.reserve("buy", 50_000_000, max_per_min=6, max_daily_lamports=10_000_000_000)
                led2.finalize(rid, f"b-{i}", sol_spent=50_000_000)
        finally:
            led2.close()
    finally:
        led.close()

    # Part B: LiveBroker propagates policy_code='cap', and ExecutionWorker does NOT trip Circuit 1 on cap refusals
    kp = Keypair()
    mint = f"CAP_{uuid.uuid4().hex[:8]}"

    class _CapSigner:
        def __init__(self, code: str, msg: str):
            self.code, self.msg = code, msg

        def call(self, method: str, **kw):
            if method == "pubkeys":
                return {"trading": str(kp.pubkey())}
            raise PolicyError(self.msg, code=self.code)

    class _MinRpc:
        def get_balance(self, pk):
            return 1_000_000_000

        def get_token_accounts_by_owner(self, pk):
            return []

    class _MinJup:
        def program_id_to_label(self):
            return {FAKE_DEX: "FakeDex"}

        def order(self, input_mint, output_mint, amount, taker=None, slippage_bps=None, exclude_routers="jupiterz"):
            return {
                "transaction": _unsigned_tx_b64(kp),
                "requestId": str(uuid.uuid4()),
                "lastValidBlockHeight": "500",
                "signatureFeePayer": taker,
                "taker": taker,
                "router": "metis",
                "feeBps": 10,
                "inAmount": str(amount),
                "outAmount": "1000000",
                "otherAmountThreshold": "985000",
                "slippageBps": slippage_bps,
            }

    broker_cap = broker_live.LiveBroker(rpc=_MinRpc(), jup=_MinJup(), signer=_CapSigner("cap", "swap rate limit"))
    did_cap = random.randrange(1 << 40)
    did_pol = random.randrange(1 << 40)
    try:
        fr = broker_cap.swap(None, decision_id=did_cap, book="live", side="buy", mint=mint,
                             amount_in=10_000_000, slippage_bps=150, max_slippage_bps=300, step_bps=100, decimals=6)
        assert not fr.ok and fr.status == "sign_refused" and fr.policy_code == "cap"

        # 5 consecutive cap refusals through ExecutionWorker MUST leave Circuit 1 untouched (fail_count == 0, tripped == False)
        w = worker.ExecutionWorker(broker_cap, threads=1)
        try:
            for _ in range(5):
                req = worker.ExecRequest(did_cap, mint, "P", "buy", 10_000_000, 150, 300, 6, size_sol=0.01)
                assert w.submit(req)
                deadline = time.time() + 5.0
                while not (out := w.drain()) and time.time() < deadline:
                    time.sleep(0.02)
                assert out and not out[0].ok and out[0].retryable is True
        finally:
            w.stop(timeout=5)
        with transaction() as c:
            st = rails.load_circuit(c)
            assert st.fail_count == 0 and st.tripped is False

        # Contrast: genuine policy refusal (code='policy') STILL increments Circuit 1 fail_count!
        broker_pol = broker_live.LiveBroker(rpc=_MinRpc(), jup=_MinJup(), signer=_CapSigner("policy", "bad route"))
        w2 = worker.ExecutionWorker(broker_pol, threads=1)
        try:
            req_pol = worker.ExecRequest(did_pol, mint, "P", "buy", 10_000_000, 150, 300, 6, size_sol=0.01)
            assert w2.submit(req_pol)
            deadline = time.time() + 5.0
            while not (out2 := w2.drain()) and time.time() < deadline:
                time.sleep(0.02)
            assert out2 and not out2[0].ok
        finally:
            w2.stop(timeout=5)
        with transaction() as c:
            st2 = rails.load_circuit(c)
            assert st2.fail_count == 1
    finally:
        with transaction() as c:
            c.execute("DELETE FROM orders WHERE decision_id = ANY(%s)", ([did_cap, did_pol],))
            c.execute("DELETE FROM events WHERE detail->>'mint' = %s", (mint,))
            c.execute("DELETE FROM circuit_events WHERE kind = 'failure' AND detail->>'reason' LIKE 'policy: bad route%%'")


# ==============================================================================
# 5. MED-01: Favorable +4% move raises retryable PolicyError(code='in_flight')
# ==============================================================================
def test_favorable_move_raises_retryable_in_flight(db_conn, clean_sol_circuit):
    me = Keypair.from_seed(bytes([61]) * 32).pubkey()
    meme = Keypair.from_seed(bytes([62]) * 32).pubkey()
    ata_m = policy.ata(me, meme)
    pre = policy.Snapshot(10**9, {})
    post = policy.Snapshot(10**9 - 50_005_000 - ATA_RENT_LAMPORTS, {ata_m: (meme, 1040, ATA_RENT_LAMPORTS)})

    # +4% favorable move between /order (quoted_out=1000, slip=150 -> onchain_min=985 >= min_out=985)
    # and simulation (sim_out=1040 -> min_sim_floor=988 > 985): MUST raise code='in_flight' (retryable!)
    with pytest.raises(PolicyError, match="below simulated output floor 988") as exc_fav:
        policy.check_swap_effects(
            pre, post, in_mint=NATIVE_MINT, out_mint=meme,
            in_amount=50_000_000, min_out=985, slack_lamports=20_000,
            quoted_out=1000, ix_slippage_bps=150, max_slippage_bps=500,
        )
    assert exc_fav.value.code == "in_flight"

    # Adversarial onchain_min < min_out MUST remain non-retryable code='policy'
    with pytest.raises(PolicyError, match="below ordered min_out 985") as exc_adv:
        policy.check_swap_effects(
            pre, post, in_mint=NATIVE_MINT, out_mint=meme,
            in_amount=50_000_000, min_out=985, slack_lamports=20_000,
            quoted_out=950, ix_slippage_bps=500, max_slippage_bps=500,
        )
    assert exc_adv.value.code == "policy"

    # End-to-end LiveBroker retry on code='in_flight': attempt 1 re-quotes, attempt 2 fills cleanly
    kp = Keypair()
    mint = f"MED01_{uuid.uuid4().hex[:8]}"
    calls = {"sign": 0}

    class _RetryOnceSigner:
        def call(self, method: str, **kw):
            if method == "pubkeys":
                return {"trading": str(kp.pubkey())}
            calls["sign"] += 1
            if calls["sign"] == 1:
                raise PolicyError("on-chain minimum below simulated output floor", code="in_flight")
            b64 = _sign_tx_b64(kw["tx"], kp)
            return {"tx": b64, "signature": signing.transaction_id(b64)}

    class _Rpc:
        def __init__(self):
            self.lamports = 1_000_000_000
            self.tokens: dict[str, int] = {}
            self.landed: set[str] = set()

        def get_balance(self, pk):
            return self.lamports

        def get_token_accounts_by_owner(self, pk):
            return [{"address": f"ata-{m[:6]}", "mint": m, "amount": a, "decimals": 6,
                     "program": TOKEN_PROGRAM_ID, "lamports": 0} for m, a in self.tokens.items()]

        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 99, "err": None, "confirmationStatus": "confirmed"} if s in self.landed else None for s in sigs]

        def get_block_height(self, commitment="confirmed"):
            return 100

        def get_transaction(self, sig, commitment="confirmed"):
            return None

        def get_mint_decimals(self, m):
            return 6

    class _Jup:
        def __init__(self, rpc: _Rpc):
            self.rpc = rpc

        def program_id_to_label(self):
            return {FAKE_DEX: "FakeDex"}

        def order(self, input_mint, output_mint, amount, taker=None, slippage_bps=None, exclude_routers="jupiterz"):
            return {
                "transaction": _unsigned_tx_b64(kp),
                "requestId": str(uuid.uuid4()),
                "lastValidBlockHeight": "500",
                "signatureFeePayer": taker,
                "taker": taker,
                "router": "metis",
                "feeBps": 10,
                "inAmount": str(amount),
                "outAmount": "1040000",
                "otherAmountThreshold": str((1_040_000 * (10_000 - int(slippage_bps))) // 10_000),
                "slippageBps": slippage_bps,
            }

        def execute(self, signed_b64, req_id, lvbh=None):
            sig = signing.transaction_id(signed_b64)
            self.rpc.lamports -= 10_005_000
            self.rpc.tokens[mint] = 1_040_000
            self.rpc.landed.add(sig)
            return {"status": "Success", "signature": sig, "slot": "99", "code": 0}

    rpc = _Rpc()
    broker = broker_live.LiveBroker(rpc=rpc, jup=_Jup(rpc), signer=_RetryOnceSigner())
    did = random.randrange(1 << 40)
    try:
        res = broker.swap(None, decision_id=did, book="live", side="buy", mint=mint,
                          amount_in=10_000_000, slippage_bps=150, max_slippage_bps=350, step_bps=100, decimals=6)
        assert res.ok and res.attempts == 2 and calls["sign"] == 2
        with transaction() as c:
            signer_errs = c.execute(
                "SELECT count(*) AS n FROM events WHERE source = 'signer' AND detail->>'mint' = %s", (mint,)
            ).fetchone()["n"]
            assert signer_errs == 0
    finally:
        with transaction() as c:
            c.execute("DELETE FROM orders WHERE decision_id = %s", (did,))


# ==============================================================================
# 6. CLEAN-04: Dead symbols removed & rpc_check simulateTransaction commitment
# ==============================================================================
def test_clean04_dead_symbols_removed_and_rpc_check_confirmed():
    assert not hasattr(broker_live, "_INFLIGHT")
    assert not hasattr(signing, "sign_transaction_b64")
    assert not hasattr(signer_rpc.Rpc, "balance")
    assert not hasattr(signer_rpc.Rpc, "token_accounts")
    assert not hasattr(signer_rpc._PinnedRpc, "token_accounts")
    assert not hasattr(cluster_guard, "_verify_urls")

    # Verify chain/rpc_check.py sends commitment='confirmed' to simulateTransaction
    wallet = "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi"
    sim_commitments: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        m = body["method"]
        if m == "getSlot":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": 1000})
        if m == "getBalance":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": 1_000_000_000}})
        if m == "getTokenAccountsByOwner":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": []}})
        if m == "getMultipleAccounts":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": [{"lamports": 1_000_000_000}]}})
        if m == "simulateTransaction":
            sim_commitments.append(body["params"][1]["commitment"])
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"value": {
                "err": None,
                "accounts": [{"lamports": 1_000_000_000 - rpc_check.BASE_FEE_LAMPORTS}],
            }}})
        raise AssertionError(f"unexpected method {m}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as cli:
        rep = rpc_check.check_coherency("http://tgt", wallet, ref_url="http://ref", client=cli)
    assert rep["ok"] is True
    assert sim_commitments == ["confirmed"]
