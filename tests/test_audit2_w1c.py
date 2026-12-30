"""Regression tests for Audit 2 Wave 1 / Track 1C (execution ledger, brokers, worker, db queries).

Covers:
- CRIT-03: Elysium open_positions() decimals=18 / program_label='Montra v4' + PaperBroker EVM 18-dec defense-in-depth
- CRIT-04: SELL_QUOTE_MIN_RATIO exemptions (liquidation/operator/crash/stop_loss + overdue hold) & Circuit 1 isolation
- HIGH-02: ExecutionWorker.reconcile_startup() settles pending withdrawals safely
- HIGH-04: ATA close DB persistence without _UNSETTLED duplication, await_confirmation claim release, & _book_guarded idempotency
- LOW-02a: Hop ATA rent not credited onto already-refunded closed positions while legacy deposit_sol IS NULL still works
- MED-11: Negative dust sell proceeds with fr.price_sol=None clamps fallback exit_price to 0.0 without pausing entries
- LOW-02b: queries._reused() handles conn.broken and read_connection() resets _tls.conn on OperationalError
"""
from __future__ import annotations

import base64
import logging
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import psycopg
import pytest
from psycopg.types.json import Jsonb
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
from fly_trader.chain import withdraw as sol_withdraw
from fly_trader.chain.rpc import TOKEN_PROGRAM_ID, RpcTransportError
from fly_trader.chain.signing import signer_index, transaction_id
from fly_trader.db import queries
from fly_trader.db.connection import transaction
from fly_trader.execution import broker_live, broker_paper, ledger, worker
from fly_trader.execution.broker_live import FillResult, LiveBroker
from fly_trader.execution.broker_paper import PaperBroker
from fly_trader.execution.worker import ExecRequest, ExecutionWorker

FAKE_DEX = str(Pubkey.new_unique())
RENT = 1_513_840
HOP_RENT = 1_488_440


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


class _RawSigner:
    def __init__(self, kp: Keypair):
        self.kp = kp

    def call(self, method, **kw):
        if method == "pubkeys":
            return {"trading": str(self.kp.pubkey())}
        if method == "sign_swap":
            b64 = _sign_tx_b64(kw["tx"], self.kp)
            return {"tx": b64, "signature": transaction_id(b64)}
        if method == "close_atas":
            signed = _sign_tx_b64(_unsigned_tx_b64(self.kp), self.kp)
            return [{"tx": signed, "signature": transaction_id(signed), "last_valid_block_height": 250}]
        raise AssertionError(method)


@pytest.fixture
def clean_circuit1(db_conn, monkeypatch):
    monkeypatch.setattr(broker_live, "assert_signing_allowed", lambda: None)
    monkeypatch.setattr(broker_live.time, "sleep", lambda _s: None)
    with transaction() as conn:
        before = dict(conn.execute(
            "SELECT fail_count, tripped, kill_switch, kill_kind, kill_reason, entries_paused, last_failure_ts "
            "FROM circuit_state WHERE id = 1"
        ).fetchone())
        conn.execute(
            "UPDATE circuit_state SET fail_count = 0, tripped = false, kill_switch = false, "
            "kill_kind = NULL, kill_reason = NULL, entries_paused = false, last_failure_ts = NULL WHERE id = 1"
        )
    yield
    with transaction() as conn:
        conn.execute(
            "UPDATE circuit_state SET fail_count=%(fail_count)s, tripped=%(tripped)s, kill_switch=%(kill_switch)s, "
            "kill_kind=%(kill_kind)s, kill_reason=%(kill_reason)s, entries_paused=%(entries_paused)s, "
            "last_failure_ts=%(last_failure_ts)s WHERE id = 1",
            before,
        )


# ----------------------------------------------------------------------------
# CRIT-03: Elysium decimals=18 / program_label='Montra v4' & PaperBroker EVM
# ----------------------------------------------------------------------------
def test_crit03_elysium_open_positions_and_paper_broker_decimals(db_conn):
    tag = uuid.uuid4().hex[:12]
    ely_mint = f"0xely{tag}"
    ely_raw_mint = f"0xelyraw{tag}"
    rh_mint = f"0xrh{tag}"
    sol_mint = f"SOL{tag}"
    qty_18 = 100 * 10**18
    price = 0.01  # 100 tokens @ 0.01 HYPE = 1.0 HYPE gross

    try:
        with transaction() as conn:
            pid_ely = ledger.open_position(
                conn, book="paper_ely_fly", mint=ely_mint, pool=f"0xpool_ely_{tag}",
                qty_raw=qty_18, cost_sol=1.0, entry_price=price, decision_id=None, fees_sol=0.01,
            )
            # Also verify raw INSERT omitting chain column still resolves to Elysium defaults via book market
            pid_ely_raw = conn.execute(
                "INSERT INTO positions (book, mint, qty, cost_sol, entry_price, status) "
                "VALUES ('paper_ely_selector', %s, %s, 1.0, %s, 'open') RETURNING id",
                (ely_raw_mint, qty_18, price),
            ).fetchone()["id"]
            pid_rh = ledger.open_position(
                conn, book="paper_rh_fly", mint=rh_mint, pool=f"0xpool_rh_{tag}",
                qty_raw=qty_18, cost_sol=1.0, entry_price=price, decision_id=None, fees_sol=0.01,
            )
            pid_sol = ledger.open_position(
                conn, book="paper_fly", mint=sol_mint, pool=None,
                qty_raw=100 * 10**6, cost_sol=1.0, entry_price=price, decision_id=None, fees_sol=0.01,
            )

            ely_rows = [p for p in ledger.open_positions(conn, "paper_ely_fly") if p["id"] == pid_ely]
            assert len(ely_rows) == 1
            assert ely_rows[0]["chain"] == "ely"
            assert ely_rows[0]["decimals"] == 18
            assert ely_rows[0]["program_label"] == "Montra v4"

            ely_raw_rows = [p for p in ledger.open_positions(conn, "paper_ely_selector") if p["id"] == pid_ely_raw]
            assert len(ely_raw_rows) == 1
            assert ely_raw_rows[0]["decimals"] == 18
            assert ely_raw_rows[0]["program_label"] == "Montra v4"

            rh_rows = [p for p in ledger.open_positions(conn, "paper_rh_fly") if p["id"] == pid_rh]
            assert len(rh_rows) == 1
            assert rh_rows[0]["decimals"] == 18
            assert rh_rows[0]["program_label"] == "Pons v4"

            sol_rows = [p for p in ledger.open_positions(conn, "paper_fly") if p["id"] == pid_sol]
            assert len(sol_rows) == 1
            assert sol_rows[0]["decimals"] is None
            assert sol_rows[0]["program_label"] is None

            # Defense-in-depth in PaperBroker.quote_sell & sell when decimals is missing (None)
            ely_broker = PaperBroker("paper_ely_fly")
            pos_missing_dec = dict(ely_rows[0], decimals=None)
            q_inst = ely_broker.quote_sell(
                position=pos_missing_dec, price=price, res_quote_sol=100.0,
                mcap_sol=500.0, program_label="Montra v4", pool_fee=0.01,
            )
            assert 0.9 < q_inst < 1.0  # ~0.98 HYPE, NOT 1e12 HYPE!

            # Even without chain/book/program_label on position dict, instance broker inherits ELY market
            bare_pos = {"qty": qty_18, "entry_price": price, "decimals": None}
            q_bare_ely = ely_broker.quote_sell(
                position=bare_pos, price=price, res_quote_sol=100.0,
                mcap_sol=500.0, program_label=None, pool_fee=0.01,
            )
            assert 0.9 < q_bare_ely < 1.0

            # Static/class call derives 18 decimals from chain, program_label, or explicit market
            q_cls_chain = PaperBroker.quote_sell(
                position={"qty": qty_18, "entry_price": price, "chain": "ely", "decimals": None},
                price=price, res_quote_sol=100.0, mcap_sol=500.0, program_label=None, pool_fee=0.01,
            )
            q_cls_lbl = PaperBroker.quote_sell(
                position=bare_pos, price=price, res_quote_sol=100.0, mcap_sol=500.0,
                program_label="Montra v4 via base", pool_fee=0.01, quote_class="stable",
            )
            q_cls_mk = PaperBroker.quote_sell(
                position=bare_pos, price=price, res_quote_sol=100.0, mcap_sol=500.0,
                program_label=None, pool_fee=0.01, market=markets.RH,
            )
            assert 0.9 < q_cls_chain < 1.0
            assert 0.9 < q_cls_lbl < 1.0
            assert 0.9 < q_cls_mk < 1.0

            # Solana bare position still defaults to 6 decimals
            q_sol = PaperBroker("paper_fly").quote_sell(
                position={"qty": 100 * 10**6, "entry_price": price, "decimals": None},
                price=price, res_quote_sol=100.0, mcap_sol=500.0, program_label=None, pool_fee=0.01,
            )
            assert 0.9 < q_sol < 1.0

            # PaperBroker.sell() on Elysium position with decimals=None closes with ~1 HYPE proceeds
            sf = ely_broker.sell(
                conn, position=pos_missing_dec, decision_id=None, price=price,
                res_quote_sol=100.0, mcap_sol=500.0, program_label="Montra v4",
                forced_kind=None, pool_fee=0.01,
            )
            assert sf.ok and 0.9 < sf.sol_delta < 1.0
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fills WHERE mint = ANY(%s)", ([ely_mint, ely_raw_mint, rh_mint, sol_mint],))
            conn.execute("DELETE FROM positions WHERE mint = ANY(%s)", ([ely_mint, ely_raw_mint, rh_mint, sol_mint],))


# ----------------------------------------------------------------------------
# CRIT-04: Degraded sell quote exemptions & no Circuit 1 failure recording
# ----------------------------------------------------------------------------
def test_crit04_degraded_sell_quote_exemptions_and_circuit_isolation(db_conn, clean_circuit1, caplog):
    kp = Keypair()
    mint = str(Pubkey.new_unique())

    class _MockRpc:
        def __init__(self):
            self.lamports = 1_000_000_000
            self.tokens = {mint: 1_000_000}
            self.landed: set[str] = set()

        def get_balance(self, pk):
            return self.lamports

        def get_token_accounts_by_owner(self, pk):
            return [{"address": "ata-deg", "mint": mint, "amount": self.tokens[mint], "decimals": 6, "lamports": 0}]

        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 11, "err": None, "confirmationStatus": "confirmed"} if s in self.landed else None for s in sigs]

        def get_block_height(self, commitment="confirmed"):
            return 100

        def get_transaction(self, sig, encoding="jsonParsed", commitment="confirmed"):
            return {"slot": 11, "meta": {"err": None, "fee": 5000}} if sig in self.landed else None

    class _DegradedJup:
        """Quotes an 80% drop: 0.002 SOL for 1 token when recent mark is 0.01 SOL (20% < 25% SELL_QUOTE_MIN_RATIO)."""
        def __init__(self, rpc: _MockRpc):
            self.rpc = rpc
            self.executes = 0

        def program_id_to_label(self):
            return {FAKE_DEX: "FakeDex"}

        def order(self, input_mint, output_mint, amount, taker=None, slippage_bps=None, exclude_routers="jupiterz"):
            out_amt = 2_000_000  # 0.002 SOL (80% below 0.01 SOL mark)
            min_out = (out_amt * (10_000 - int(slippage_bps))) // 10_000
            return {
                "transaction": _unsigned_tx_b64(kp),
                "requestId": str(uuid.uuid4()),
                "lastValidBlockHeight": "300",
                "signatureFeePayer": taker,
                "taker": taker,
                "outAmount": str(out_amt),
                "otherAmountThreshold": str(min_out),
            }

        def execute(self, signed_b64, request_id, lvbh=None):
            self.executes += 1
            sig = transaction_id(signed_b64)
            self.rpc.tokens[mint] = 0
            self.rpc.lamports += 2_000_000
            self.rpc.landed.add(sig)
            return {"status": "Success", "signature": sig, "slot": "11", "code": 0}

    did = random.randrange(1 << 40)
    try:
        # 1) Normal hold exit & take_profit MUST still be refused with quote_degraded
        for fk in (None, "take_profit"):
            rpc = _MockRpc()
            jup = _DegradedJup(rpc)
            broker = LiveBroker(rpc=rpc, jup=jup, signer=_RawSigner(kp))
            res = broker.swap(
                None, decision_id=did, book="live", side="sell", mint=mint, amount_in=1_000_000,
                slippage_bps=config.SLIPPAGE_EXIT_BPS, max_slippage_bps=config.SLIPPAGE_FORCED_BPS,
                step_bps=100, ref_price=0.01, decimals=6, forced_kind=fk,
            )
            assert not res.ok and res.status == "quote_degraded" and jup.executes == 0

        # 2) Forced kinds (liquidation, operator, crash, stop_loss) MUST proceed on 80% drop with warning
        for fk in ("liquidation", "operator", "crash", "stop_loss"):
            rpc = _MockRpc()
            jup = _DegradedJup(rpc)
            broker = LiveBroker(rpc=rpc, jup=jup, signer=_RawSigner(kp))
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="fly_trader.execution.broker_live"):
                res = broker.swap(
                    None, decision_id=did, book="live", side="sell", mint=mint, amount_in=1_000_000,
                    slippage_bps=config.SLIPPAGE_EXIT_BPS, max_slippage_bps=config.SLIPPAGE_FORCED_BPS,
                    step_bps=100, ref_price=0.01, decimals=6, forced_kind=fk,
                )
            assert res.ok and jup.executes == 1, f"expected {fk} to proceed"
            assert any(fk in rec.getMessage() and "degraded quote" in rec.getMessage() for rec in caplog.records)

        # 3) Overdue hold exit (forced_kind=None, slippage_bps >= SLIPPAGE_FORCED_BPS) MUST proceed with warning
        rpc = _MockRpc()
        jup = _DegradedJup(rpc)
        broker = LiveBroker(rpc=rpc, jup=jup, signer=_RawSigner(kp))
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="fly_trader.execution.broker_live"):
            res = broker.swap(
                None, decision_id=did, book="live", side="sell", mint=mint, amount_in=1_000_000,
                slippage_bps=config.SLIPPAGE_FORCED_BPS, max_slippage_bps=config.SLIPPAGE_FORCED_BPS,
                step_bps=100, ref_price=0.01, decimals=6, forced_kind=None,
            )
        assert res.ok and jup.executes == 1
        assert any("overdue_hold" in rec.getMessage() and "degraded quote" in rec.getMessage() for rec in caplog.records)

        # 4) ExecutionWorker._execute() MUST NOT trip Circuit 1 on quote_degraded refusals
        class _QuoteDegradedBroker:
            def __init__(self, status: str):
                self._status = status

            def swap(self, conn, **kw):
                return FillResult(False, None, None, None, self._status, None, f"{self._status}: 20% < 25%", 0, 0, None, 1)

        w = ExecutionWorker(_QuoteDegradedBroker("quote_degraded"), threads=1)
        try:
            for _ in range(5):
                req = ExecRequest(None, mint, None, "sell", 1_000_000, config.SLIPPAGE_EXIT_BPS, config.SLIPPAGE_FORCED_BPS, 6)
                assert w.submit(req)
                res = w.results.get(timeout=5)
                assert not res.ok and "quote_degraded" in (res.error or "")
        finally:
            w.stop(timeout=5)

        with transaction() as conn:
            c1 = rails.load_circuit(conn, 1)
        assert c1.fail_count == 0 and c1.tripped is False

        # Sanity: an actual execution failure ('expired') STILL increments fail_count
        w_fail = ExecutionWorker(_QuoteDegradedBroker("expired"), threads=1)
        try:
            req = ExecRequest(None, mint, None, "sell", 1_000_000, config.SLIPPAGE_EXIT_BPS, config.SLIPPAGE_FORCED_BPS, 6)
            assert w_fail.submit(req)
            res = w_fail.results.get(timeout=5)
            assert not res.ok
        finally:
            w_fail.stop(timeout=5)
        with transaction() as conn:
            c1_after = rails.load_circuit(conn, 1)
        assert c1_after.fail_count == 1
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fills WHERE order_id IN (SELECT id FROM orders WHERE decision_id = %s)", (did,))
            conn.execute("DELETE FROM orders WHERE decision_id = %s", (did,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'breaker_tripped'")


# ----------------------------------------------------------------------------
# HIGH-02: reconcile_startup settles pending withdrawals & survives errors
# ----------------------------------------------------------------------------
def test_high02_reconcile_startup_settles_pending_withdrawals_and_handles_errors(db_conn, clean_circuit1, monkeypatch):
    owner = str(Keypair().pubkey())
    dest = str(Keypair().pubkey())
    sig = f"wdsig-{uuid.uuid4().hex[:12]}"
    detail = {"to": dest, "lamports": 100_000_000, "sol": 0.1, "signature": sig, "last_valid_block_height": 200}

    with transaction() as conn:
        prior_orders = conn.execute(
            "SELECT id, status, error FROM orders WHERE book = 'live' "
            "AND status IN ('created', 'ordered', 'submitted', 'confirming', 'executed', 'execute_error', 'unknown')"
        ).fetchall()
        conn.execute(
            "UPDATE orders SET status = 'expired' WHERE book = 'live' "
            "AND status IN ('created', 'ordered', 'submitted', 'confirming', 'executed', 'execute_error', 'unknown')"
        )
        conn.execute(
            "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('withdrawal_pending', %s, %s)",
            (owner, Jsonb({**detail, "status": "submitted"})),
        )
        conn.execute(
            "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('withdrawal', %s, %s)",
            (owner, Jsonb({**detail, "status": "signed"})),
        )

    class _WithdrawRpc:
        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 42, "err": None, "confirmationStatus": "confirmed"} if s == sig else None for s in sigs]

        def get_block_height(self, commitment="confirmed"):
            return 150

        def get_transaction(self, s, commitment="confirmed"):
            return None

    try:
        # 1) No-op cleanly when broker has no rpc attribute
        w_no_rpc = ExecutionWorker(SimpleNamespace(), threads=1)
        try:
            assert w_no_rpc.reconcile_startup()["checked"] == 0
        finally:
            w_no_rpc.stop(timeout=5)

        # 2) Startup reconcile calls check_pending_withdrawals(rpc) and settles stranded withdrawal_pending row
        w = ExecutionWorker(SimpleNamespace(rpc=_WithdrawRpc()), threads=1)
        try:
            summary = w.reconcile_startup()
            assert summary["paused"] is False
        finally:
            w.stop(timeout=5)

        with transaction() as conn:
            pend = conn.execute(
                "SELECT count(*) AS n FROM wallet_events WHERE kind = 'withdrawal_pending' AND detail->>'signature' = %s",
                (sig,),
            ).fetchone()["n"]
            wd = conn.execute(
                "SELECT detail FROM wallet_events WHERE kind = 'withdrawal' AND detail->>'signature' = %s",
                (sig,),
            ).fetchone()
        assert pend == 0
        assert wd is not None and wd["detail"]["status"] == "confirmed" and wd["detail"]["slot"] == 42

        # 3) Unexpected error inside check_pending_withdrawals is logged and does NOT crash reconcile_startup
        monkeypatch.setattr(sol_withdraw, "check_pending_withdrawals", lambda rpc: (_ for _ in ()).throw(RuntimeError("boom")))
        w_err = ExecutionWorker(SimpleNamespace(rpc=_WithdrawRpc()), threads=1)
        try:
            out = w_err.reconcile_startup()
            assert out["checked"] == 0 and out["paused"] is False
        finally:
            w_err.stop(timeout=5)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (owner,))
            conn.execute("DELETE FROM circuit_events WHERE kind IN ('withdrawal', 'withdrawal_rebase') AND detail->>'signature' = %s", (sig,))
            for r in prior_orders:
                conn.execute("UPDATE orders SET status = %s, error = %s WHERE id = %s", (r["status"], r["error"], r["id"]))


# ----------------------------------------------------------------------------
# HIGH-04: ATA close DB/memory separation, RPC error claim release, & no double-credit
# ----------------------------------------------------------------------------
def test_high04_ata_close_no_duplicate_unsettled_rpc_error_release_and_no_double_book(db_conn, clean_circuit1, monkeypatch):
    kp = Keypair()
    owner = str(kp.pubkey())
    mint = f"H04_{uuid.uuid4().hex[:10]}"
    addr = f"acct-{mint}"

    with transaction() as conn:
        pid = ledger.open_position(
            conn, book="live", mint=mint, pool=None, qty_raw=1_000, cost_sol=0.1,
            entry_price=1e-4, decision_id=None, fees_sol=0.0, deposit_sol=RENT / 1e9,
        )
        ledger.close_position(
            conn, position_id=pid, exit_price=1e-4, proceeds_sol=0.1,
            fees_sol=0.0, decision_id=None, forced_kind=None,
        )

    class _FlakyAtaRpc:
        def __init__(self):
            self.sent: list[str] = []
            self.landed: set[str] = set()

        def get_token_accounts_by_owner(self, pk):
            return [{"address": addr, "mint": mint, "amount": 0, "lamports": RENT}]

        def send_transaction(self, tx_b64):
            sig = transaction_id(tx_b64)
            self.sent.append(sig)
            return sig

        def get_signature_statuses(self, sigs, search_history=False):
            return [{"slot": 19, "err": None, "confirmationStatus": "confirmed"} if s in self.landed else None for s in sigs]

        def get_block_height(self, commitment="confirmed"):
            return 100

        def get_transaction(self, sig, encoding="jsonParsed", commitment="confirmed"):
            if sig not in self.landed:
                return None
            return {
                "slot": 19,
                "transaction": {"message": {"accountKeys": [{"pubkey": owner}, {"pubkey": addr}]}},
                "meta": {"err": None, "fee": 5_000, "preBalances": [10**9, RENT], "postBalances": [10**9 + RENT - 5_000, 0]},
            }

    rpc = _FlakyAtaRpc()
    signer = _RawSigner(kp)
    real_await = broker_live.await_confirmation

    try:
        # 1) await_confirmation raises transport error -> DB claim released immediately & NOT duplicated in _UNSETTLED
        monkeypatch.setattr(broker_live, "await_confirmation", lambda *a, **kw: (_ for _ in ()).throw(RpcTransportError("RPC 503")))
        out = broker_live.close_empty_atas(rpc=rpc, signer=signer)
        assert len(rpc.sent) == 1
        sig = rpc.sent[0]
        assert out["closed"] == 0 and out["pending"] == [sig]
        assert sig not in broker_live._UNSETTLED
        with transaction() as conn:
            row = conn.execute("SELECT status, settling, settling_at FROM ata_closes WHERE signature = %s", (sig,)).fetchone()
        assert row == {"status": "submitted", "settling": False, "settling_at": None}

        # 2) Tx lands -> settle_closes books it once; even after simulated lease expiry, NEVER double-books
        monkeypatch.setattr(broker_live, "await_confirmation", real_await)
        rpc.landed.add(sig)
        assert broker_live.settle_closes(rpc) == 0
        with transaction() as conn:
            conn.execute("UPDATE ata_closes SET settling_at = now() - interval '10 minutes' WHERE signature = %s", (sig,))
        assert broker_live.settle_closes(rpc) == 0

        # 3) Even if _book_close is invoked with from_db=False on an already-confirmed signature, _book_guarded skips it!
        close_dict = {"owner": owner, "last_valid_block_height": 250, "accounts": [{"address": addr, "mint": mint, "lamports": RENT}]}
        n_dup, cred_dup = broker_live._book_close(rpc, sig, close_dict, "confirmed", {"slot": 19}, from_db=False)
        assert (n_dup, cred_dup) == (0, 0.0)

        with transaction() as conn:
            ev_count = conn.execute(
                "SELECT count(*) AS n FROM wallet_events WHERE kind = 'ata_closed' AND detail->>'signature' = %s", (sig,)
            ).fetchone()["n"]
            pos = conn.execute("SELECT realized_sol, deposit_refunded FROM positions WHERE id = %s", (pid,)).fetchone()
            ac = conn.execute("SELECT status, settling FROM ata_closes WHERE signature = %s", (sig,)).fetchone()
        assert ev_count == 1
        assert ac == {"status": "confirmed", "settling": False}
        assert pos["deposit_refunded"] is True
        assert pos["realized_sol"] == pytest.approx(-5_000 / 1e9)

        # 4) _book_guarded(from_db=False) against a 'submitted' DB row updates ata_closes so a later from_db=True skips it
        sig2 = f"h04mem-{uuid.uuid4().hex[:10]}"
        broker_live._persist_ata_close(sig2, close_dict, settling=True, status="submitted")
        rpc.landed.add(sig2)
        n1, _ = broker_live._book_close(rpc, sig2, close_dict, "confirmed", {"slot": 20}, from_db=False)
        n2, c2 = broker_live._book_close(rpc, sig2, close_dict, "confirmed", {"slot": 20}, from_db=True)
        assert n1 == 1 and (n2, c2) == (0, 0.0)
        with transaction() as conn:
            assert conn.execute("SELECT status FROM ata_closes WHERE signature = %s", (sig2,)).fetchone()["status"] == "confirmed"
            assert conn.execute(
                "SELECT count(*) AS n FROM wallet_events WHERE kind = 'ata_closed' AND detail->>'signature' = %s", (sig2,)
            ).fetchone()["n"] == 1

        # 5) Only when _persist_ata_close itself fails does close_empty_atas fall back to _UNSETTLED
        mint3 = f"H04FB_{uuid.uuid4().hex[:8]}"
        rpc3 = _FlakyAtaRpc()
        rpc3.get_token_accounts_by_owner = lambda pk: [{"address": f"acct-{mint3}", "mint": mint3, "amount": 0, "lamports": RENT}]
        real_persist = broker_live._persist_ata_close
        monkeypatch.setattr(broker_live, "_persist_ata_close", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("db down")))
        monkeypatch.setattr(broker_live, "await_confirmation", lambda *a, **kw: ("pending", None))
        out3 = broker_live.close_empty_atas(rpc=rpc3, signer=signer)
        sig3 = rpc3.sent[0]
        assert out3["pending"] == [sig3] and sig3 in broker_live._UNSETTLED
        monkeypatch.setattr(broker_live, "_persist_ata_close", real_persist)
        monkeypatch.setattr(broker_live, "await_confirmation", real_await)
        rpc3.landed.add(sig3)
        assert broker_live.settle_closes(rpc3) == 0 and sig3 not in broker_live._UNSETTLED
    finally:
        broker_live._UNSETTLED.clear()
        with transaction() as conn:
            conn.execute("DELETE FROM ata_closes WHERE owner = %s", (owner,))
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (owner,))
            conn.execute("DELETE FROM positions WHERE mint = %s", (mint,))


# ----------------------------------------------------------------------------
# LOW-02a: Hop ATA rent not credited onto deposit_refunded=true closed position
# ----------------------------------------------------------------------------
def test_low02a_hop_ata_rent_not_credited_onto_refunded_closed_position(db_conn, clean_circuit1):
    owner = str(Keypair().pubkey())
    tag = uuid.uuid4().hex[:8]
    m_ref = f"MREF{tag}"
    m_legacy = f"MLEG{tag}"
    m_reused = f"MREU{tag}"

    try:
        with transaction() as conn:
            # 1) Tracked position with deposit_sol > 0, closed and already refunded via real ATA close
            p_ref = ledger.open_position(
                conn, book="live", mint=m_ref, pool=None, qty_raw=1_000, cost_sol=0.1,
                entry_price=1e-4, decision_id=None, fees_sol=0.0, deposit_sol=RENT / 1e9,
            )
            ledger.close_position(conn, position_id=p_ref, exit_price=1e-4, proceeds_sol=0.12, fees_sol=0.0, decision_id=None, forced_kind=None)
            sol1, pid1 = ledger.book_account_close(conn, "live", m_ref, RENT - 5_000)
            assert pid1 == p_ref and sol1 == pytest.approx(-5_000 / 1e9)
            before_ref = float(conn.execute("SELECT realized_sol FROM positions WHERE id = %s", (p_ref,)).fetchone()["realized_sol"])

            # Now close an intermediate hop ATA for the SAME mint (m_ref) via broker_live._book
            sig_hop = f"hopsig-{tag}"
            close_hop = {"owner": owner, "last_valid_block_height": 200,
                         "accounts": [{"address": f"hop-{m_ref}", "mint": m_ref, "lamports": HOP_RENT}]}
            n_closed, credited = broker_live._book(conn, sig_hop, close_hop, "confirmed", {"slot": 55}, {f"hop-{m_ref}": HOP_RENT - 5_000}, 5_000)
            after_ref = float(conn.execute("SELECT realized_sol FROM positions WHERE id = %s", (p_ref,)).fetchone()["realized_sol"])
            ev_hop = conn.execute("SELECT detail FROM wallet_events WHERE kind = 'ata_closed' AND detail->>'signature' = %s", (sig_hop,)).fetchone()["detail"]
            assert n_closed == 1 and credited == pytest.approx(0.0)
            assert after_ref == pytest.approx(before_ref)  # ZERO fabricated profit!
            assert ev_hop["booked"][f"hop-{m_ref}"] == {"lamports": HOP_RENT - 5_000, "position": None}

            # 2) Legacy pre-deposit-tracking position (deposit_sol IS NULL): credited ONCE, not on a subsequent hop ATA
            p_leg = ledger.open_position(
                conn, book="live", mint=m_legacy, pool=None, qty_raw=1_000, cost_sol=0.1 + RENT / 1e9,
                entry_price=1e-4, decision_id=None, fees_sol=0.0, deposit_sol=0.0,
            )
            ledger.close_position(conn, position_id=p_leg, exit_price=1e-4, proceeds_sol=0.1, fees_sol=0.0, decision_id=None, forced_kind=None)
            sol_leg1, pid_leg1 = ledger.book_account_close(conn, "live", m_legacy, RENT - 5_000)
            assert pid_leg1 == p_leg and sol_leg1 == pytest.approx((RENT - 5_000) / 1e9)
            realized_after_leg1 = float(conn.execute("SELECT realized_sol FROM positions WHERE id = %s", (p_leg,)).fetchone()["realized_sol"])
            sol_leg2, pid_leg2 = ledger.book_account_close(conn, "live", m_legacy, HOP_RENT - 5_000)
            assert (sol_leg2, pid_leg2) == (0.0, None)
            assert float(conn.execute("SELECT realized_sol FROM positions WHERE id = %s", (p_leg,)).fetchone()["realized_sol"]) == pytest.approx(realized_after_leg1)

            # 3) Mint traded twice before ATA close (P1 paid deposit_sol; P2 reused ATA so deposit_sol IS NULL):
            #    real close refunds P1 & credits -fee to P2; later hop ATA close must NOT credit P2!
            p1 = ledger.open_position(
                conn, book="live", mint=m_reused, pool=None, qty_raw=1_000, cost_sol=0.1,
                entry_price=1e-4, decision_id=None, fees_sol=0.0, deposit_sol=RENT / 1e9,
            )
            ledger.close_position(conn, position_id=p1, exit_price=1e-4, proceeds_sol=0.11, fees_sol=0.0, decision_id=None, forced_kind=None)
            p2 = ledger.open_position(
                conn, book="live", mint=m_reused, pool=None, qty_raw=1_000, cost_sol=0.1,
                entry_price=1e-4, decision_id=None, fees_sol=0.0, deposit_sol=0.0,
            )
            ledger.close_position(conn, position_id=p2, exit_price=1e-4, proceeds_sol=0.11, fees_sol=0.0, decision_id=None, forced_kind=None)
            sol_r1, pid_r1 = ledger.book_account_close(conn, "live", m_reused, RENT - 5_000)
            assert pid_r1 == p2 and sol_r1 == pytest.approx(-5_000 / 1e9)
            sol_r2, pid_r2 = ledger.book_account_close(conn, "live", m_reused, HOP_RENT - 5_000)
            assert (sol_r2, pid_r2) == (0.0, None)

            # 4) Failed close (closed=False, -fee) still books fee onto latest closed position
            sol_fee, pid_fee = ledger.book_account_close(conn, "live", m_ref, -5_000, closed=False)
            assert pid_fee == p_ref and sol_fee == pytest.approx(-5_000 / 1e9)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (owner,))
            conn.execute("DELETE FROM positions WHERE mint = ANY(%s)", ([m_ref, m_legacy, m_reused],))


# ----------------------------------------------------------------------------
# MED-11: Dust sell with negative proceeds and price_sol=None clamps exit_price=0.0
# ----------------------------------------------------------------------------
def test_med11_dust_sell_negative_proceeds_with_none_price_clamps_to_zero(db_conn, clean_circuit1):
    tag = uuid.uuid4().hex[:8]
    m_close = f"MDST_C_{tag}"
    m_part = f"MDST_P_{tag}"
    m_dead = f"MDST_D_{tag}"

    try:
        with transaction() as conn:
            pid_c = ledger.open_position(
                conn, book="live", mint=m_close, pool=None, qty_raw=1_000_000, cost_sol=0.05,
                entry_price=5e-5, decision_id=None, fees_sol=0.0,
            )
            pid_p = ledger.open_position(
                conn, book="live", mint=m_part, pool=None, qty_raw=1_000_000, cost_sol=0.05,
                entry_price=5e-5, decision_id=None, fees_sol=0.0,
            )
            pid_d = ledger.open_position(
                conn, book="live", mint=m_dead, pool=None, qty_raw=1_000_000, cost_sol=0.05,
                entry_price=5e-5, decision_id=None, fees_sol=0.0,
            )
            ledger.close_position(
                conn, position_id=pid_d, exit_price=0.0, proceeds_sol=0.0,
                fees_sol=0.0, decision_id=None, forced_kind="dead_bag",
            )

        fills = [
            # Full close dust sell: proceeds = -5000 lamports (< 0), price_sol = None
            FillResult(True, None, None, f"dust-c-{tag}", "confirmed", 0, None, -1_000_000, -5_000, None, 1, 0, {}, 5_000),
            # Partial dust sell: proceeds = -5000 lamports (< 0), price_sol = None
            FillResult(True, None, None, f"dust-p-{tag}", "confirmed", 0, None, -500_000, -5_000, None, 1, 0, {}, 5_000),
            # Dead bag sweep dust sell: proceeds = -5000 lamports (< 0), price_sol = None
            FillResult(True, None, None, f"dust-d-{tag}", "confirmed", 0, None, -1_000_000, -5_000, None, 1, 0, {}, 5_000),
        ]

        class _DustBroker:
            def swap(self, conn, **kw):
                return fills.pop(0)

        w = ExecutionWorker(_DustBroker(), threads=1)
        try:
            assert w.submit(ExecRequest(None, m_close, None, "sell", 1_000_000, 300, 500, 6, position_id=pid_c))
            r_c = w.results.get(timeout=5)
            assert w.submit(ExecRequest(None, m_part, None, "sell", 500_000, 300, 500, 6, position_id=pid_p))
            r_p = w.results.get(timeout=5)
            assert w.submit(ExecRequest(None, m_dead, None, "sell", 1_000_000, 500, 500, 6, forced_kind="dead_bag_sweep"))
            r_d = w.results.get(timeout=5)
        finally:
            w.stop(timeout=5)

        assert r_c.ok and r_c.closed and r_c.price_sol == 0.0
        assert r_p.ok and not r_p.closed and r_p.price_sol == 0.0
        assert r_d.ok and r_d.closed and r_d.price_sol == 0.0

        with transaction() as conn:
            c1 = rails.load_circuit(conn, 1)
            pc = conn.execute("SELECT status, exit_price, realized_sol FROM positions WHERE id = %s", (pid_c,)).fetchone()
            pp = conn.execute("SELECT status, qty, realized_sol FROM positions WHERE id = %s", (pid_p,)).fetchone()
            pd = conn.execute("SELECT forced_exit_kind, realized_sol FROM positions WHERE id = %s", (pid_d,)).fetchone()
        assert c1.entries_paused is False and c1.fail_count == 0
        assert pc["status"] == "closed" and pc["exit_price"] == 0.0 and pc["realized_sol"] == pytest.approx(-0.05 - 5_000 / 1e9)
        assert pp["status"] == "open" and int(pp["qty"]) == 500_000 and pp["realized_sol"] == pytest.approx(-0.025 - 5_000 / 1e9)
        assert pd["forced_exit_kind"] == "dead_bag_sweep" and pd["realized_sol"] == pytest.approx(-0.05 - 5_000 / 1e9)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE mint = ANY(%s)", ([m_close, m_part, m_dead],))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'booking_failed_pause'")


# ----------------------------------------------------------------------------
# LOW-02b: queries._reused() broken check & read_connection() OperationalError recovery
# ----------------------------------------------------------------------------
def test_low02b_reused_conn_broken_and_read_connection_operational_error_recovery():
    results: dict[str, object] = {}

    class _FakeBrokenConn:
        def __init__(self, *, broken: bool = False, fail_exec: bool = False):
            self.closed = False
            self.broken = broken
            self.fail_exec = fail_exec
            self.close_calls = 0

        def execute(self, sql, params=None):
            if self.fail_exec:
                self.broken = True
                raise psycopg.OperationalError("server closed the connection unexpectedly")
            raise AssertionError("unexpected execute")

        def close(self):
            self.close_calls += 1
            self.closed = True

    def _run():
        queries.reuse_connection_in_this_thread()
        # 1) _reused() replaces a connection with broken=True even when closed=False
        broken_conn = _FakeBrokenConn(broken=True)
        queries._tls.conn = broken_conn
        fresh = queries._reused()
        results["broken_closed"] = broken_conn.close_calls
        results["replaced_broken"] = fresh is not broken_conn and not fresh.closed
        results["q1_after_broken"] = fresh.execute("SELECT 11 AS v").fetchone()["v"]
        fresh.close()

        # 2) read_connection() catches OperationalError, closes & clears _tls.conn, and re-raises
        flaky_conn = _FakeBrokenConn(broken=False, fail_exec=True)
        queries._tls.conn = flaky_conn
        raised = False
        try:
            with queries.read_connection() as c:
                c.execute("SELECT 1")
        except psycopg.OperationalError:
            raised = True
        results["raised"] = raised
        results["flaky_closed"] = flaky_conn.close_calls
        results["tls_cleared"] = getattr(queries._tls, "conn", "unset") is None

        # 3) Next read_connection() opens a clean fresh connection and succeeds
        with queries.read_connection() as c2:
            results["recovered_val"] = c2.execute("SELECT 22 AS v").fetchone()["v"]
        if getattr(queries._tls, "conn", None) is not None:
            queries._tls.conn.close()
            queries._tls.conn = None

    th = threading.Thread(target=_run)
    th.start()
    th.join(timeout=10)
    assert not th.is_alive()
    assert results == {
        "broken_closed": 1,
        "replaced_broken": True,
        "q1_after_broken": 11,
        "raised": True,
        "flaky_closed": 1,
        "tls_cleared": True,
        "recovered_val": 22,
    }
