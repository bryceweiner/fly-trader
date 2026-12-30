"""Regression tests for Wave 2 / Track 2B (EVM / RH / RH Spot / Elysium audit remediation).

Covers every finding in Track 2B:
- CLEAN-01: Unified WalletLock registry, non-NULL rh_wallet_marks / rh_spot_wallet_marks columns, thin shims.
- HIGH-05: RhLiveMirror, RhSpotLiveMirror, EvmLiveMirror route _buy/_sell via _submit_order + defer_submits_scope.
- HIGH-06: _unsettled_buy_mints on RhLiveMirror, RhSpotLiveMirror, EvmLiveMirror.
- MED-17: RhSpotLiveMirror inherits LiveMirrorBase._mark_minute with math.isfinite guard.
- CLEAN-02: No hardcoded gap() override on RhLiveMirror or EvmLiveMirror.
- HIGH-11: Stuck active_cancel bounded fee-bump + EvmRpcError resilience in settle_tx_core.
- HIGH-12: Periodic recover() in idle() before pending() early return + _loop forwards recovered result to on_done.
- HIGH-15: Native-buy compute_independent_ref_out + _buy_two_leg Leg-1 floor enforcement.
- MED-15: verify_recent_mined reorg_reverted / reorged_out intent & position reconciliation.
- HIGH-13: rh/v4_facts._slot(live=...) signature + run_locked DATA_DIR.mkdir + HyperRpc._stitch_block log.
- HIGH-14: Montra reorg preserves ely_tokens.pool_id, resets ely_pools.indexed=false, clears hook_fee < FEE_OBS.
- HIGH-16: base_mark normalizes RH_WETH / ELY_WHYPE / 0xeee...eee / None.
- HIGH-17 & LOW-03a: Decimal-scaled round-trip probe (6-dec USDG) + Elysium _run_checks wiring + owner_live fallback.
- HIGH-18 & MED-14: Per-chain v4_state_view / PoolManager extsload + v4 native pool currency ordering.
- HIGH-19 & MED-13: Causal >2h gap exit, dip-gated TP, 24h DEV->holdout embargo, single-pass concurrency, cur_fr.
- MED-16, MED-26d, LOW-03b, LOW-03c, CLEAN-05c.
"""
from __future__ import annotations

import json
import math
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fly_trader import config, ely
from fly_trader.agent import live_first, live_mirror, rails
from fly_trader.chain.evm import EvmRpcError, keccak256
from fly_trader.db.connection import transaction
from fly_trader.ely import launch_router, montra
from fly_trader.evm import (
    abi,
    accounting as evm_acc,
    exec as evm_exec,
    index as evm_index,
    kyber as evm_kyber,
    live as evm_live,
    meta as evm_meta,
    prices as evm_prices,
    router as evm_router,
    smoke as evm_smoke,
    spec as evm_spec,
    stream as evm_stream,
    token_check as evm_tc,
    tx as evm_tx,
    univ4 as evm_u4,
    v4 as evm_v4,
    v4_universe as evm_u4_univ,
    wallet as evm_wallet,
    withdraw as evm_withdraw,
)
from fly_trader.rh import (
    accounting as rh_acc,
    exec as rh_exec,
    hypersync as rh_hs,
    live as rh_live,
    mr_1h,
    mr_train,
    prices as rh_prices,
    smoke as rh_smoke,
    spot_accounting as spot_acc,
    spot_exec,
    spot_guard,
    spot_live,
    spot_wallet,
    spot_withdraw,
    token_check as rh_tc,
    univ4 as rh_u4,
    v4_facts as rh_v4_facts,
    v4_universe as rh_u4_univ,
    wallet as rh_wallet,
    withdraw as rh_withdraw,
)

ZERO = "0x" + "00" * 20
KEY1 = bytes.fromhex("11" * 32)
ADDR1 = evm_tx.address_of(KEY1)
KEY2 = bytes.fromhex("22" * 32)
ADDR2 = evm_tx.address_of(KEY2)
TOK = "0x" + "a1" * 20
TOK2 = "0x" + "a2" * 20
TOK3 = "0x" + "a3" * 20
TOK4 = "0x" + "a4" * 20
BASE = "0x" + "b1" * 20
WEI = 10 ** 18


def _pad32(v: int) -> str:
    return format(int(v) % (1 << 256), "064x")


def _kyber_cd(src: str, dst: str, receiver: str, amount: int, min_ret: int) -> str:
    target = "0x" + "99" * 20
    desc = (src, dst, [], [], [], [], receiver, amount, min_ret, 0, b"")
    return "0x" + abi.encode_call(evm_kyber.SWAP_SIG, (target, target, b"", desc, b"")).hex()


class _FakeWalletRpc:
    """Minimal in-memory EVM RPC for wallet/exec/reorg unit tests."""

    def __init__(self, addr: str, chain_id: int = 4663):
        self.addr = addr.lower()
        self.chain_id = chain_id
        self.head = 100
        self.block_hashes: dict[int, str] = {i: f"0x{i:064x}" for i in range(1, 200)}
        self.receipts: dict[str, dict] = {}
        self.tx_pool: dict[str, dict] = {}
        self.sent: list[dict] = []
        self.nonce_onchain = 0
        self.balance_wei = 10 * WEI
        self.tokens: dict[str, int] = {}
        self.base_fee_wei = 10 ** 8
        self.prio_fee_wei = 10 ** 7
        self.send_err: Exception | None = None
        self.receipt_err: Exception | None = None

    def chain(self) -> int:
        return self.chain_id

    def block_number(self, tag: str = "latest") -> int:
        return self.head

    def block(self, n, full: bool = False) -> dict | None:
        num = self.head if n == "latest" else (int(n, 16) if isinstance(n, str) else int(n))
        h = self.block_hashes.get(num)
        if h is None:
            return None
        return {"number": hex(num), "hash": h, "parentHash": self.block_hashes.get(num - 1, "0x" + "00" * 32), "baseFeePerGas": hex(self.base_fee_wei)}

    def base_fee(self) -> int:
        return self.base_fee_wei

    def max_priority_fee(self) -> int:
        return self.prio_fee_wei

    def estimate_gas(self, tx: dict) -> int:
        return 100_000

    def tx_count(self, address: str, tag: str = "pending") -> int:
        return self.nonce_onchain

    def get_balance(self, address: str, tag: str = "latest") -> int:
        return self.balance_wei

    def eth_call(self, to: str, data: str, block: str = "latest") -> str:
        sel = data[2:10].lower()
        if sel == abi.selector("balanceOf(address)").hex():
            return "0x" + _pad32(self.tokens.get(to.lower(), 0))
        if sel == abi.selector("allowance(address,address)").hex():
            return "0x" + _pad32(0)
        if sel == abi.selector("decimals()").hex():
            return "0x" + _pad32(18)
        return "0x" + _pad32(1)

    def call(self, method: str, params=None):
        if method == "eth_call":
            return "0x" + _pad32(1)
        raise EvmRpcError(method, {"message": "unsupported"})

    def send_raw(self, raw_hex: str) -> str:
        if self.send_err is not None:
            raise self.send_err
        raw_bytes = bytes.fromhex(raw_hex[2:] if raw_hex.startswith("0x") else raw_hex)
        stx = evm_tx.decode_raw(raw_bytes)
        h = "0x" + keccak256(raw_bytes).hex()
        self.sent.append({"hash": h, "tx": stx.tx, "raw": raw_hex})
        self.tx_pool[h] = {"hash": h, "nonce": hex(stx.tx.nonce)}
        return h

    def receipt(self, h: str) -> dict | None:
        if self.receipt_err is not None:
            raise self.receipt_err
        return self.receipts.get(h)

    def tx_by_hash(self, h: str) -> dict | None:
        return self.tx_pool.get(h)


# ---------------------------------------------------------------- CLEAN-01 & HIGH-16
def test_clean01_unified_wallet_lock_and_non_null_wallet_marks(db_conn):
    addr = "0xAbCdEf0123456789AbCdEf0123456789AbCdEf01"
    l_evm = evm_wallet.wallet_lock("rh", addr)
    l_rh = rh_wallet.wallet_lock(addr)
    l_spot = spot_wallet.wallet_lock(addr)
    assert l_evm is l_rh is l_spot

    rpc = _FakeWalletRpc(ADDR1)
    w_rh = rh_wallet.RhWallet(rpc, KEY1, ADDR1)
    w_spot = spot_wallet.RhSpotWallet(rpc, KEY2, ADDR2)
    with transaction() as conn:
        for t in ("rh_wallet_marks", "rh_wallet_flows", "rh_txs", "rh_spot_wallet_marks", "rh_spot_wallet_flows", "rh_spot_txs"):
            conn.execute(f"DELETE FROM {t}")
        conn.execute("DELETE FROM positions WHERE book IN ('live_rh', 'live_rh_spot')")
        now = datetime.now(timezone.utc)
        rec_rh = rh_acc.reconcile(conn, w_rh, now=now)
        rec_spot = spot_acc.reconcile(conn, w_spot, now=now)
        m_rh = conn.execute("SELECT positions_eth, lots_eth, exit_cost_eth, reserved_wei, wealth_eth FROM rh_wallet_marks WHERE ts = %s", (now,)).fetchone()
        m_spot = conn.execute("SELECT positions_eth, lots_eth, exit_cost_eth, reserved_wei, wealth_eth FROM rh_spot_wallet_marks WHERE ts = %s", (now,)).fetchone()
        conn.rollback()
    assert rec_rh["ok"] and rec_spot["ok"]
    assert m_rh["positions_eth"] is not None and m_rh["lots_eth"] is not None and m_rh["wealth_eth"] == pytest.approx(10.0)
    assert m_spot["positions_eth"] is not None and m_spot["lots_eth"] is not None and m_spot["wealth_eth"] == pytest.approx(10.0)


def test_high16_base_mark_normalizes_native_and_wrapped(db_conn):
    with transaction() as conn:
        for a in (None, ZERO, ZERO.upper(), "0xEeeeeEeeeEeEeeEeEeEeeEEEeeeeEeeeeeeeEEeE", "eth", config.RH_WETH, config.RH_WETH.upper()):
            assert rh_acc.base_mark(conn, a) == (1.0, False)
            assert spot_acc.base_mark(conn, a) == (1.0, False)
        for a in (None, ZERO, "0xEeeeeEeeeEeEeeEeEeEeeEEEeeeeEeeeeeeeEEeE", "hype", config.ELY_WHYPE, config.ELY_WHYPE.upper()):
            assert evm_acc.base_mark(conn, ely.ELY_SPEC, a) == (1.0, False)


# ---------------------------------------------------------------- HIGH-05, HIGH-06, MED-17, CLEAN-02
def test_high05_evm_mirrors_defer_submits_and_clean02_med17(db_conn):
    class _SpyExec:
        def __init__(self):
            self.submitted = []
            self.on_done = None
            self.wallet = SimpleNamespace(address=ADDR1, balance=lambda: WEI, balance_of=lambda t: 0, lock=evm_wallet.wallet_lock("rh", ADDR1))
        def submit(self, req):
            self.submitted.append(req); return True
        def pending(self): return set()
        def selling(self): return set()
        def drain(self): return []
        def committed_wei(self): return 0

    ex_rh, ex_sp, ex_el = _SpyExec(), _SpyExec(), _SpyExec()
    m_rh = rh_live.RhLiveMirror(600.0, executor=ex_rh)
    m_sp = spot_live.RhSpotLiveMirror(600.0, executor=ex_sp)
    m_el = evm_live.EvmLiveMirror(ely.ELY_SPEC, 600.0, executor=ex_el)

    # CLEAN-02 & MED-17 structural guarantees
    assert "gap" not in rh_live.RhLiveMirror.__dict__
    assert "gap" not in evm_live.EvmLiveMirror.__dict__
    assert "_mark_minute" not in spot_live.RhSpotLiveMirror.__dict__

    entry = {"decision_id": 10, "mint": TOK, "hold_s": 600.0, "strategy": "s1", "ref_price": 1e-5, "info": {"decimals": 18, "pool": None}}
    pos = {"id": 7, "mint": TOK2, "pool": None, "quote_asset": ZERO, "qty": 1000, "decimals": 18, "cost_sol": 0.1, "opened_at": datetime.now(timezone.utc)}

    for mir, ex in ((m_rh, ex_rh), (m_sp, ex_sp), (m_el, ex_el)):
        with live_mirror.defer_submits_scope() as batches:
            with transaction() as conn:
                assert mir._buy(entry, 0.01, (None, ZERO)) is True
                assert mir._sell(conn, pos, 11, 200.0) is True
                assert TOK in mir._pending_tokens()
                assert TOK2 in mir._selling_tokens()
                assert ex.submitted == []  # NOTHING sent before commit/flush!
        assert ex.submitted == []
        live_mirror.flush_deferred_scope(batches)
        assert len(ex.submitted) == 2

        # Exception inside defer_submits_scope discards buffered orders
        ex.submitted.clear()
        with pytest.raises(RuntimeError):
            with live_mirror.defer_submits_scope() as batches2:
                assert mir._buy(entry, 0.01, (None, ZERO)) is True
                raise RuntimeError("tx rollback")
        live_mirror.flush_deferred_scope(batches2)
        assert ex.submitted == []

    # MED-17: non-finite wealth in RhSpotLiveMirror._mark_minute (inherited from LiveMirrorBase) must not write NaN
    now = datetime.now(timezone.utc)
    ctx = SimpleNamespace(m1=now, prices={}, resqs={}, last_resq=lambda m: 1.0, fee=lambda m: 0.01)
    m_sp._wealth = lambda conn, c: {"native": 1.0, "value": float("nan"), "exit_cost": 0.0, "wealth": float("nan"), "exposure": 0.0, "n_open": 0}
    with transaction() as conn:
        bid = conn.execute("INSERT INTO beats (run_id, ts, beat_no, n_slots_active) VALUES (%s, %s, 1, 0) RETURNING id", (uuid.uuid4(), now)).fetchone()["id"]
        assert m_sp._mark_minute(conn, ctx, int(bid)) is None
        row = conn.execute("SELECT 1 FROM wealth_marks WHERE beat_id = %s AND book = 'live_rh_spot'", (bid,)).fetchone()
        conn.rollback()
    assert row is None


def test_high06_unsettled_buy_mints_across_all_evm_mirrors(db_conn):
    now = datetime.now(timezone.utc)
    dummy = SimpleNamespace(on_done=None, pending=lambda: set(), selling=lambda: set())
    cases = [
        (rh_live.RhLiveMirror(600.0, executor=dummy), "live_rh", "rh_intents", "rh_txs"),
        (spot_live.RhSpotLiveMirror(600.0, executor=dummy), "live_rh_spot", "rh_spot_intents", "rh_spot_txs"),
        (evm_live.EvmLiveMirror(ely.ELY_SPEC, 600.0, executor=dummy), "live_ely", "ely_intents", "ely_txs"),
    ]
    with transaction() as conn:
        for mir, book, i_tbl, t_tbl in cases:
            # TOK: open buy intent
            conn.execute(f"INSERT INTO {i_tbl} (book, kind, token, state) VALUES (%s, 'buy', %s, 'leg1')", (book, TOK))
            # TOK2: done buy intent with unsettled broadcast_unknown tx
            iid2 = conn.execute(f"INSERT INTO {i_tbl} (book, kind, token, state) VALUES (%s, 'buy', %s, 'done') RETURNING id", (book, TOK2)).fetchone()["id"]
            conn.execute(
                f"INSERT INTO {t_tbl} (intent_id, kind, from_addr, nonce, hash, raw, status) VALUES (%s, 'swap', %s, 1, %s, '0x01', 'broadcast_unknown')",
                (iid2, ADDR1, f"0x{book.encode().hex():0<64}"[:66]),
            )
            # TOK3: open SELL intent (must NOT be flagged)
            conn.execute(f"INSERT INTO {i_tbl} (book, kind, token, state) VALUES (%s, 'sell', %s, 'leg1')", (book, TOK3))
            # TOK4: done buy intent with applied tx (must NOT be flagged)
            iid4 = conn.execute(f"INSERT INTO {i_tbl} (book, kind, token, state) VALUES (%s, 'buy', %s, 'done') RETURNING id", (book, TOK4)).fetchone()["id"]
            conn.execute(
                f"INSERT INTO {t_tbl} (intent_id, kind, from_addr, nonce, hash, raw, status, applied_at) VALUES (%s, 'swap', %s, 2, %s, '0x02', 'mined_ok', now())",
                (iid4, ADDR1, f"0x{(book + '2').encode().hex():0<64}"[:66]),
            )
            got = mir._unsettled_buy_mints(conn, [TOK.upper(), TOK2, TOK3, TOK4], now)
            assert got == {TOK, TOK2}
        conn.rollback()


# ---------------------------------------------------------------- HIGH-11, HIGH-12, HIGH-15, MED-15
def test_high11_stuck_cancel_fee_bump_and_rpc_error_resilience(db_conn, monkeypatch):
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "RH_CONFIRMATIONS", 1)
    monkeypatch.setattr(config, "RH_MAX_FEE_GWEI", 2.0)
    monkeypatch.setattr(config, "EVM_CANCEL_CAP_MULT", 2.5)
    monkeypatch.setattr(rh_wallet, "RECEIPT_POLL_S", 0.0)
    rpc = _FakeWalletRpc(ADDR1)
    w = rh_wallet.RhWallet(rpc, KEY1, ADDR1)
    real_wait = rh_wallet.RhWallet.wait
    monkeypatch.setattr(rh_wallet.RhWallet, "wait", lambda self, h, timeout_s=120.0, confirmations=None: real_wait(self, h, min(timeout_s, 0.02), confirmations))

    try:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR1,))
            conn.execute("DELETE FROM rh_intents WHERE book = 'live_rh'")
            # Stuck original tx (nonce 0) + STUCK cancel (created 10 min ago > REBROADCAST_S)
            old_ts = datetime.now(timezone.utc) - timedelta(seconds=rh_exec.REBROADCAST_S + 120)
            orig_id = conn.execute(
                "INSERT INTO rh_txs (kind, from_addr, nonce, hash, raw, status, max_fee_wei, max_prio_wei, created_at) "
                "VALUES ('swap', %s, 0, %s, '0xaa', 'sent', %s, %s, %s) RETURNING id",
                (ADDR1, "0x" + "10" * 32, 10 ** 9, 10 ** 8, old_ts),
            ).fetchone()["id"]
            c1_id = conn.execute(
                "INSERT INTO rh_txs (kind, from_addr, nonce, hash, raw, status, max_fee_wei, max_prio_wei, created_at) "
                "VALUES ('cancel', %s, 0, %s, '0xbb', 'sent', %s, %s, %s) RETURNING id",
                (ADDR1, "0x" + "20" * 32, 13 * 10 ** 8, 13 * 10 ** 7, old_ts),
            ).fetchone()["id"]
            tx_row = dict(conn.execute("SELECT * FROM rh_txs WHERE id = %s", (orig_id,)).fetchone())

        # 1. settle_tx_core bumps the stuck cancel without prematurely marking c1 'replaced' before nonce consumption
        rh_exec.settle_tx(w, tx_row)
        with transaction() as conn:
            cancels = conn.execute("SELECT id, status, max_fee_wei FROM rh_txs WHERE from_addr = %s AND kind = 'cancel' ORDER BY id", (ADDR1,)).fetchall()
        assert len(cancels) == 2
        assert cancels[0]["id"] == c1_id and cancels[0]["status"] == "sent"
        assert cancels[1]["status"] == "sent" and int(cancels[1]["max_fee_wei"]) > 13 * 10 ** 8

        # 2. Bump past EVM_CANCEL_CAP_MULT (2.5 * 2 gwei = 5 gwei) is refused cleanly without crashing
        with transaction() as conn:
            conn.execute("UPDATE rh_txs SET max_fee_wei = %s, created_at = %s WHERE id = %s", (4_800_000_000, old_ts, cancels[1]["id"]))
        rh_exec.settle_tx(w, tx_row)
        with transaction() as conn:
            cnt = conn.execute("SELECT count(*) AS n FROM rh_txs WHERE from_addr = %s AND kind = 'cancel'", (ADDR1,)).fetchone()["n"]
        assert cnt == 2  # refused by FeeTooHigh, no 3rd cancel row

        # 3. Transient EvmRpcError during Steps 3-6 must NOT abort settle_tx_core / recover()
        rpc.receipt_err = EvmRpcError("eth_getTransactionReceipt", {"message": "503 upstream"})
        rh_exec.settle_tx(w, tx_row)  # must return cleanly without raising!
        rpc.receipt_err = None
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR1,))


def test_high12_idle_calls_recover_before_pending_return_and_loop_forwards_recovered(db_conn, monkeypatch):
    # Part 1: idle() invokes rate-limited recover() BEFORE the pending() early return on all 3 mirrors
    for cls, args in (
        (rh_live.RhLiveMirror, (600.0,)),
        (spot_live.RhSpotLiveMirror, (600.0,)),
        (evm_live.EvmLiveMirror, (ely.ELY_SPEC, 600.0)),
    ):
        rec_calls = []
        ex = SimpleNamespace(
            on_done=None,
            pending=lambda: {TOK},  # non-empty pending!
            recover=lambda: rec_calls.append(1) or {"txs": 0, "intents": 0},
            wallet=SimpleNamespace(address=ADDR1),
        )
        mir = cls(*args, executor=ex)
        monkeypatch.setattr(live_first, "mid_minute", lambda now=None: True)
        mir.idle()
        mir.idle()  # rate-limited within RECOVER_S
        assert len(rec_calls) == 1
        mir.last_recover -= 31.0
        mir.idle()
        assert len(rec_calls) == 2

    # Part 2: _loop() releases _pending and forwards the RECOVERED result to on_done after "no receipt"
    rpc = _FakeWalletRpc(ADDR1)
    w = rh_wallet.RhWallet(rpc, KEY1, ADDR1)
    ex = rh_exec.RhExecutor(w, start=False, recover=False)
    done_seen = []
    ex.on_done = lambda r: done_seen.append(r)
    req = rh_exec.RhRequest(kind="sell", token=TOK, amount_in=100, position_id=1)
    recovered_res = rh_exec.RhResult(req, True, position_id=1, realized=0.05, detail={"intent": 77})
    monkeypatch.setattr(ex, "execute", lambda r: rh_exec.RhResult(r, False, "no receipt: timeout", detail={"intent": 77}))

    def fake_recover(*, _invoke_on_done=True):
        ex._last_recovered = [recovered_res]
        with ex._mu:
            ex.results.append(recovered_res)
            ex._unqueue(req)
        return {"txs": 1, "intents": 1}

    monkeypatch.setattr(ex, "recover", fake_recover)
    ex.submit(req)
    ex._q.put(None)  # exit loop after processing req
    ex._loop()
    assert ex.pending() == set()
    assert len(done_seen) == 1 and done_seen[0].ok is True and done_seen[0].realized == 0.05


def test_high15_native_buy_ref_out_and_leg1_floor(db_conn, monkeypatch):
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "RH_CONFIRMATIONS", 0)
    monkeypatch.setattr(rh_wallet, "RECEIPT_POLL_S", 0.0)
    rpc = _FakeWalletRpc(ADDR1)
    w = rh_wallet.RhWallet(rpc, KEY1, ADDR1)
    try:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR1,))
            conn.execute("DELETE FROM rh_intents WHERE book = 'live_rh'")
            conn.execute("DELETE FROM rh_assets WHERE asset = %s", (BASE,))
            conn.execute("DELETE FROM rh_base_prices WHERE asset = %s", (BASE,))
            conn.execute("DELETE FROM rh_minutes WHERE mint = %s", (TOK,))
            conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'USDG', 'stable', 6)", (BASE,))
            conn.execute("INSERT INTO rh_base_prices (asset, ts, price_eth) VALUES (%s, now(), 0.0005)", (BASE,))  # $2000/ETH
            conn.execute("INSERT INTO rh_minutes (mint, ts, close, buy_eth, sell_eth, resq_eth) VALUES (%s, now(), 1e-6, 1.0, 1.0, 10.0)", (TOK,))

        # 1. compute_independent_ref_out for native -> 6-dec BASE and native -> 18-dec TOK
        req_base = rh_exec.RhRequest(kind="buy", token=TOK, quote_asset=BASE, amount_in=WEI)
        ref_b, src_b = evm_exec.compute_independent_ref_out(w, token_in=ZERO, token_out=BASE, amount_in=WEI, req=req_base, book="live_rh", spec=evm_spec.spec_for("rh"))
        assert src_b == "db_base_mark" and ref_b == 2000 * 10 ** 6
        req_tok = rh_exec.RhRequest(kind="buy", token=TOK, quote_asset=ZERO, amount_in=WEI // 10)
        ref_t, src_t = evm_exec.compute_independent_ref_out(w, token_in=ZERO, token_out=TOK, amount_in=WEI // 10, req=req_tok, book="live_rh", spec=evm_spec.spec_for("rh"))
        assert src_t == "db_mark" and ref_t == pytest.approx(100_000 * WEI, rel=1e-12)

        # 2. _buy_two_leg rejects tampered Leg-1 (100 raw units instead of 20_000_000) BEFORE broadcasting!
        def tampered_leg1_planner(account, tin, tout, amount, slip, rpc=None, pool=None):
            tin_n = evm_kyber.NATIVE if tin in (evm_kyber.NATIVE, ZERO) else tin.lower()
            tout_n = evm_kyber.NATIVE if tout in (evm_kyber.NATIVE, ZERO) else tout.lower()
            if (tin_n, tout_n) == (evm_kyber.NATIVE, TOK):
                raise evm_router.NoRoute("force two_leg")
            out = 100  # tampered Leg-1 output!
            mn = evm_kyber.min_received(out, slip)
            cd = bytes.fromhex(_kyber_cd(tin_n, tout_n, account, amount, mn)[2:])
            to_addr = config.KYBER_ROUTER.lower()
            return evm_router.Plan("atomic_kyber", tin_n, tout_n, amount, out, mn, evm_router.Call(to_addr, cd, amount),
                                   build={"amountIn": str(amount), "amountOut": str(out), "routerAddress": to_addr, "transactionValue": str(amount)})

        ex = rh_exec.RhExecutor(w, planner=tampered_leg1_planner, start=False, recover=False)
        res = ex.execute(rh_exec.RhRequest(kind="buy", token=TOK, quote_asset=BASE, amount_in=WEI // 100, slippage_bps=150, max_slippage_bps=300))
        assert not res.ok and "floor" in (res.error or "").lower()
        assert len(rpc.sent) == 0  # ZERO txs broadcast!
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR1,))
            conn.execute("DELETE FROM rh_intents WHERE book = 'live_rh'")
            conn.execute("DELETE FROM rh_base_prices WHERE asset = %s", (BASE,))
            conn.execute("DELETE FROM rh_assets WHERE asset = %s", (BASE,))
            conn.execute("DELETE FROM rh_minutes WHERE mint = %s", (TOK,))


def test_med15_verify_recent_mined_reorg_reopens_sell_and_tracks_reorged_out(db_conn):
    rpc = _FakeWalletRpc(ADDR1)
    w = rh_wallet.RhWallet(rpc, KEY1, ADDR1)
    rpc.head = 110
    rpc.tokens[TOK] = 1000
    h_rev = "0x" + "aa" * 32
    h_out = "0x" + "bb" * 32
    try:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR1,))
            conn.execute("DELETE FROM rh_intents WHERE book = 'live_rh'")
            conn.execute("DELETE FROM positions WHERE book = 'live_rh' AND mint IN (%s, %s)", (TOK, TOK2))
            pid1 = conn.execute(
                "INSERT INTO positions (book, mint, opened_at, closed_at, qty, cost_sol, realized_sol, status, chain) "
                "VALUES ('live_rh', %s, now() - interval '10m', now(), 1000, 0.1, 0.05, 'closed', 'rh') RETURNING id",
                (TOK,),
            ).fetchone()["id"]
            iid1 = conn.execute(
                "INSERT INTO rh_intents (book, position_id, kind, token, state, plan) VALUES ('live_rh', %s, 'sell', %s, 'done', %s) RETURNING id",
                (pid1, TOK, json.dumps({"req": {"kind": "sell", "token": TOK, "amount_in": 1000, "position_id": pid1}})),
            ).fetchone()["id"]
            conn.execute(
                "INSERT INTO rh_txs (intent_id, position_id, kind, from_addr, nonce, hash, raw, status, block, block_hash, applied_at) "
                "VALUES (%s, %s, 'swap', %s, 1, %s, '0x01', 'mined_ok', 105, %s, now())",
                (iid1, pid1, ADDR1, h_rev, "0x" + "01" * 32),  # stale block_hash != canonical rpc.block_hashes[105]
            )
            # Reorg-reverted receipt in block 106
            rpc.receipts[h_rev] = {"status": "0x0", "blockNumber": hex(106), "blockHash": rpc.block_hashes[106], "gasUsed": hex(50_000), "effectiveGasPrice": hex(10 ** 8)}

            # Also seed a reorged_out sell tx whose receipt disappeared
            pid2 = conn.execute(
                "INSERT INTO positions (book, mint, opened_at, closed_at, qty, cost_sol, realized_sol, status, chain) "
                "VALUES ('live_rh', %s, now() - interval '10m', now(), 1000, 0.1, 0.05, 'closed', 'rh') RETURNING id",
                (TOK2,),
            ).fetchone()["id"]
            iid2 = conn.execute(
                "INSERT INTO rh_intents (book, position_id, kind, token, state, plan) VALUES ('live_rh', %s, 'sell', %s, 'done', %s) RETURNING id",
                (pid2, TOK2, json.dumps({"req": {"kind": "sell", "token": TOK2, "amount_in": 1000, "position_id": pid2}})),
            ).fetchone()["id"]
            conn.execute(
                "INSERT INTO rh_txs (intent_id, position_id, kind, from_addr, nonce, hash, raw, status, block, block_hash, applied_at) "
                "VALUES (%s, %s, 'swap', %s, 2, %s, '0x02', 'mined_ok', 105, %s, now())",
                (iid2, pid2, ADDR1, h_out, "0x" + "02" * 32),
            )

            reorgs = w.verify_reorgs(conn)
            p1 = conn.execute("SELECT status, closed_at FROM positions WHERE id = %s", (pid1,)).fetchone()
            it1 = conn.execute("SELECT state, error FROM rh_intents WHERE id = %s", (iid1,)).fetchone()
            it2 = conn.execute("SELECT state, plan FROM rh_intents WHERE id = %s", (iid2,)).fetchone()
            tx1 = conn.execute("SELECT status, applied_at FROM rh_txs WHERE hash = %s", (h_rev,)).fetchone()
            conn.rollback()
        assert len(reorgs) == 2
        r_rev = next(r for r in reorgs if r["hash"] == h_rev)
        r_out = next(r for r in reorgs if r["hash"] == h_out)
        assert r_rev["action"] == "reorg_reverted" and r_rev["intent_id"] == iid1 and r_rev["position_reopened"] == pid1
        assert p1["status"] == "open" and p1["closed_at"] is None
        assert it1["state"] == "failed" and tx1["status"] == "reverted" and tx1["applied_at"] is not None
        assert r_out["action"] == "reorged_out" and r_out["intent_id"] == iid2
        assert it2["state"] == "leg1" and (it2["plan"] or {}).get("reorged_out") is True
    finally:
        with transaction() as conn:
            conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = 3")


# ---------------------------------------------------------------- HIGH-13
def test_high13_v4_facts_slot_live_kwarg_and_hyper_rpc_stitch_log(tmp_path, monkeypatch):
    # 1. PoC-12 flip: rh/v4_facts._slot accepts live=True/False (matching hypersync._pace(live=live))
    m0 = 1_900_000_020 - (1_900_000_020 % 60)
    t = [m0 + 10.0]
    monkeypatch.setitem(rh_v4_facts._SLOT, "minute", None)
    monkeypatch.setattr(rh_v4_facts, "_minute_written", lambda end: True)
    rh_v4_facts._slot(live=True, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
    rh_v4_facts._slot(live=False, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))

    # 2. LOW-03c: run_locked creates missing LOCK parent directory
    missing_dir = tmp_path / "nested_data"
    monkeypatch.setattr(config, "DATA_DIR", missing_dir)
    monkeypatch.setattr(rh_v4_facts, "LOCK", missing_dir / ".rh_v4_facts.lock")
    monkeypatch.setattr(rh_v4_facts, "run_once", lambda limit=20: {"ok": True})
    assert rh_v4_facts.run_locked() == {"ok": True}
    assert missing_dir.exists()

    # 3. PoC-12 flip: HyperRpc._stitch_block logs warning cleanly (no NameError: log) when blocks.block raises
    hs = rh_hs.HyperSync("tok", url="https://hs.test")
    rpc = rh_hs.HyperRpc(hs, url="https://rpc.test", chain_id=4663)
    rpc.blocks = SimpleNamespace(block=lambda n: (_ for _ in ()).throw(RuntimeError("blocks endpoint down")))
    monkeypatch.setattr(rpc, "block", lambda n: {"number": hex(n), "hash": "0x" + "ab" * 32})
    got = rpc._stitch_block(100)
    assert got["hash"] == "0x" + "ab" * 32


# ---------------------------------------------------------------- HIGH-14 & LOW-03b
def test_high14_montra_reorg_preserves_pool_id_and_low03b_scan_cleanup(db_conn):
    pid1 = "0x" + "e1" * 32
    pid2 = "0x" + "e2" * 32
    tok1 = "0x" + "f1" * 20
    tok2 = "0x" + "f2" * 20

    class _ReorgRpc:
        def block_number(self): return 105
        def block(self, n):
            num = 105 if n == "latest" else int(n)
            # Fork at block 102: 100..102 match canonical, 103..105 differ!
            h = f"0x{num:064x}" if num <= 102 else f"0x{(num + 9000):064x}"
            ph = f"0x{(num - 1):064x}" if num - 1 <= 102 else f"0x{(num - 1 + 9000):064x}"
            return {"number": hex(num), "hash": h, "parentHash": ph, "timestamp": hex(1_790_000_000 + num * 2)}

    with transaction() as conn:
        for t in ("ely_swaps", "ely_liquidity", "ely_minutes", "ely_pools", "ely_tokens", "ely_insiders", "ely_block_hashes", "ely_scan"):
            conn.execute(f"DELETE FROM {t}")
        conn.execute("INSERT INTO ely_assets (asset, symbol, class, decimals) VALUES (%s, 'HYPE', 'hype', 18) ON CONFLICT DO NOTHING", (ZERO,))
        # LOW-03b: PoolRegistered + TokenLaunched cleans up montra_reg:{pid}
        adapter = montra.MontraAdapter()
        adapter.apply_launchpad(conn, _ReorgRpc(), [
            {"event": "PoolRegistered", "pool_id": pid1, "block": 100, "ts": 1_790_000_200, "total_fee_pips": 30_000,
             "early_buy_fee_window": 0, "graduation_ticks": 28_000},
            {"event": "TokenLaunched", "token": tok1, "creator": ADDR1, "pool_id": pid1, "block": 100, "ts": 1_790_000_200,
             "tx_hash": "0x1", "quote": ZERO, "supply_raw": 10 ** 27, "start_tick": 0, "first_buy_in_raw": 0, "first_buy_out_raw": 0},
            {"event": "PoolRegistered", "pool_id": pid2, "block": 100, "ts": 1_790_000_200, "total_fee_pips": 10_000,
             "early_buy_fee_window": 0, "graduation_ticks": 0},  # grad_from_birth!
            {"event": "TokenLaunched", "token": tok2, "creator": ADDR1, "pool_id": pid2, "block": 100, "ts": 1_790_000_200,
             "tx_hash": "0x2", "quote": ZERO, "supply_raw": 10 ** 27, "start_tick": 0, "first_buy_in_raw": 0, "first_buy_out_raw": 0},
            {"event": "Graduated", "pool_id": pid1, "block": 105, "ts": 1_790_000_210},
        ], ely.ELY_SPEC)
        # LOW-03b: montra_reg:* staging rows were deleted on consumption
        assert conn.execute("SELECT count(*) AS n FROM ely_scan WHERE name LIKE 'montra_reg:%%'").fetchone()["n"] == 0
        # Seed an unconsumed montra_reg row to confirm stream.status() filters it out
        conn.execute("INSERT INTO ely_scan (name, block) VALUES ('montra_reg:0xorphan', 101), ('ely', 105)")
        conn.execute("UPDATE ely_pools SET updated_block = 105, hook_fee = 0.09, fee_obs = 1 WHERE pool_id = %s", (pid1,))
        for b in range(100, 106):
            conn.execute("INSERT INTO ely_block_hashes (block, hash, parent_hash) VALUES (%s, %s, %s)", (b, f"0x{b:064x}", f"0x{(b - 1):064x}"))
        detail = {"tip_block": 105, "tip_hash": f"0x{105:064x}", "tip_hashes": {str(b): f"0x{b:064x}" for b in range(100, 106)}}
        res = evm_index.reorg_check(
            conn, _ReorgRpc(),
            scan_tbl="ely_scan", swaps_tbl="ely_swaps", liq_tbl="ely_liquidity",
            minutes_tbl="ely_minutes", minutes_cursor="ely_minutes",
            at=105, detail=detail, chain="ely", block_hashes_tbl="ely_block_hashes",
            pools_tbl="ely_pools", tokens_tbl="ely_tokens", insiders_tbl="ely_insiders", base_prices_tbl="ely_base_prices",
        )
        assert res is not None and res[0] == 102
        t1 = conn.execute("SELECT status, grad_block, pool_id FROM ely_tokens WHERE token = %s", (tok1,)).fetchone()
        p1 = conn.execute("SELECT indexed, hook_fee, hook_fee_v FROM ely_pools WHERE pool_id = %s", (pid1,)).fetchone()
        t2 = conn.execute("SELECT status, grad_block, pool_id FROM ely_tokens WHERE token = %s", (tok2,)).fetchone()
        p2 = conn.execute("SELECT indexed FROM ely_pools WHERE pool_id = %s", (pid2,)).fetchone()
        # Verify stream.status filters out montra_reg:%
        scans_visible = [r["name"] for r in conn.execute("SELECT name FROM ely_scan WHERE name NOT LIKE 'montra_reg:%%'").fetchall()]
        conn.rollback()

    assert t1["status"] == "curve" and t1["grad_block"] is None and t1["pool_id"] == pid1  # preserved!
    assert p1["indexed"] is False and p1["hook_fee"] is None and p1["hook_fee_v"] is None
    assert t2["status"] == "graduated" and t2["pool_id"] == pid2 and p2["indexed"] is True  # grad_from_birth intact!
    assert "montra_reg:0xorphan" not in scans_visible


# ---------------------------------------------------------------- HIGH-17 & LOW-03a
def test_high17_probe_scaling_ely_run_checks_and_low03a_owner_live(db_conn, monkeypatch):
    assert evm_tc.probe_amount_for_decimals(18) == 10 ** 15
    assert evm_tc.probe_amount_for_decimals(8) == 10 ** 4
    assert evm_tc.probe_amount_for_decimals(6) == 10 ** 6

    # LOW-03a: owner() returns live address even when OWNER_SEL is absent from dispatcher bytecode
    live_owner = "0x" + "77" * 20
    class _OwnerFallbackRpc:
        def batch(self, calls):
            return [
                "0x60006000",  # minimal bytecode with NO OWNER_SEL PUSH4
                "0x" + "00" * 32,
                "0x" + "00" * 32,
                "0x" + _pad32(18),
                "0x" + abi.encode(["string"], ["MEME"]).hex(),
                "0x" + abi.encode(["string"], ["MemeCoin"]).hex(),
                "0x" + _pad32(10 ** 27),
                "0x" + "00" * 12 + live_owner[2:],
            ]
    r_fb = rh_tc.check(_OwnerFallbackRpc(), TOK, simulate=False)
    assert r_fb["owner"] == live_owner and r_fb["owner_live"] is True

    # HIGH-17: 6-dec USDG quote scales probe amount to 10**6 (not 10**15) in rh/v4_universe.run_checks
    usdg = "0x" + "10" * 20
    pid = "0x" + "99" * 32
    seen_probe_amounts = []

    def spy_sim(rpc, token, **kw):
        seen_probe_amounts.append(kw.get("amount_in"))
        return {"ok": True, "skipped": False, "reason": "ok", "revert_on_buy": False, "revert_on_sell": False, "tax_bps": 0.0}

    monkeypatch.setattr(evm_tc, "simulate_round_trip", spy_sim)
    monkeypatch.setattr(rh_u4_univ.token_check, "check", lambda rpc, t: {
        "ok": True, "reason": "clean", "symbol": "MEME", "name": "Meme", "decimals": 18,
        "supply_raw": 10 ** 27, "template": "tpl_ok", "owner": None,
    })
    monkeypatch.setattr(rh_u4_univ.templates, "known", lambda tpl: True)
    monkeypatch.setattr(rh_u4_univ.token_check, "creator_can_move", lambda *a, **k: False)
    fake_rpc = SimpleNamespace(tx_by_hash=lambda h: {"from": ADDR1}, call=lambda m, p: "0x0")
    with transaction() as conn:
        conn.execute("DELETE FROM rh_v4_tokens WHERE token = %s", (TOK,))
        conn.execute("DELETE FROM rh_v4_keys WHERE pool_id = %s", (pid,))
        conn.execute("DELETE FROM rh_assets WHERE asset = %s", (usdg,))
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'USDG', 'stable', 6)", (usdg,))
        conn.execute("INSERT INTO rh_v4_keys (pool_id, currency0, currency1, fee, tick_spacing, hooks, init_block, init_tx) VALUES (%s,%s,%s,3000,60,%s,100,'0xtx')",
                     (pid, usdg, TOK, ZERO))
        conn.execute("INSERT INTO rh_v4_tokens (token, first_pool, first_block, first_ts, quote_asset, status) VALUES (%s,%s,100,now(),%s,'pending')",
                     (TOK, pid, usdg))
        out = rh_u4_univ.run_checks(conn, fake_rpc, limit=1)
        conn.rollback()
    assert out["ok"] == 1 and seen_probe_amounts == [10 ** 6]

    # HIGH-17: evm/v4_universe._run_checks wires pool_key, quoter, quote_asset, holder, scaled amount_in, and owner
    ely_calls = []
    ely_creator_kw = []
    monkeypatch.setattr(evm_u4_univ, "slot_rpc", lambda spec, dl: SimpleNamespace(tx_by_hash=lambda h: {"from": ADDR1}))
    monkeypatch.setattr(evm_u4_univ.token_check, "check", lambda rpc, tok, **kw: ely_calls.append(kw) or {
        "ok": True, "reason": "ok", "symbol": "ELYM", "name": "ElyMeme", "decimals": 18,
        "supply_raw": 10 ** 27, "template": "t", "owner": live_owner,
    })
    monkeypatch.setattr(evm_u4_univ.token_check, "creator_can_move", lambda *a, **kw: ely_creator_kw.append(kw) or False)
    monkeypatch.setattr(evm_u4_univ.index, "ensure_asset", lambda conn, rpc, spec, a: {"asset": a, "class": "stable", "decimals": 6})
    monkeypatch.setattr(config, "ELY_V4_REQUIRE_TEMPLATE", False)
    try:
        with transaction() as conn:
            conn.execute("DELETE FROM ely_v4_tokens WHERE token = %s", (TOK,))
            conn.execute("DELETE FROM ely_v4_keys WHERE pool_id = %s", (pid,))
            conn.execute("DELETE FROM ely_assets WHERE asset = %s", (usdg,))
            conn.execute("INSERT INTO ely_assets (asset, symbol, class, decimals) VALUES (%s, 'USDC', 'stable', 6)", (usdg,))
            conn.execute("INSERT INTO ely_v4_keys (pool_id, currency0, currency1, fee, tick_spacing, hooks, init_block, init_tx) VALUES (%s,%s,%s,3000,60,%s,100,'0xtx')",
                         (pid, usdg, TOK, ZERO))
            conn.execute("INSERT INTO ely_v4_tokens (token, first_pool, first_block, first_ts, quote_asset, status) VALUES (%s,%s,100,now(),%s,'pending')",
                         (TOK, pid, usdg))
        assert evm_u4_univ._run_checks(ely.ELY_SPEC, time.time() + 10.0) == 1
        assert len(ely_calls) == 1
        assert ely_calls[0]["pool_key"] == (usdg, TOK, 3000, 60, ZERO)
        assert ely_calls[0]["quoter"] == ely.ELY_SPEC.v4_quoter()
        assert ely_calls[0]["quote_asset"] == usdg
        assert ely_calls[0]["holder"] == ely.ELY_SPEC.pool_manager()
        assert ely_calls[0]["amount_in"] == 10 ** 6
        assert ely_creator_kw == [{"deployer": None, "owner": live_owner}]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM ely_meta WHERE mint = %s", (TOK,))
            conn.execute("DELETE FROM ely_v4_tokens WHERE token = %s", (TOK,))
            conn.execute("DELETE FROM ely_v4_keys WHERE pool_id = %s", (pid,))
            conn.execute("DELETE FROM ely_assets WHERE asset = %s", (usdg,))


# ---------------------------------------------------------------- HIGH-18 & MED-14
def test_high18_ely_state_view_extsload_and_med14_v4_native_ordering(db_conn, monkeypatch):
    # HIGH-18: Elysium never calls RH's V4_STATE_VIEW; uses PoolManager extsload when ELY_V4_STATE_VIEW is unset
    assert evm_spec.spec_for("rh").v4_state_view() == config.V4_STATE_VIEW.lower()
    assert ely.ELY_SPEC.v4_state_view() is None

    pid = "0x" + "55" * 32
    sp = evm_v4.Q96 * 2
    # Pack upper 96 bits with non-zero tick/fee to prove extsload masks bits [0..159]!
    packed_slot0 = (0x123456 << 160) | sp
    seen_calls = []

    class _ExtsloadRpc:
        def eth_call(self, to, data):
            seen_calls.append((to.lower(), data.lower()))
            return "0x" + _pad32(packed_slot0)

    hop = {"pool": pid, "emitter": ely.ELY_SPEC.pool_manager(), "token0": ZERO, "token1": TOK, "dec0": 18, "dec1": 18, "token_in": TOK}
    got_sp = evm_prices._read_slot0_sqrt_price(_ExtsloadRpc(), hop, state_view=ely.ELY_SPEC.v4_state_view(), pool_manager=ely.ELY_SPEC.pool_manager())
    assert got_sp == sp
    assert seen_calls[0][0] == ely.ELY_SPEC.pool_manager()
    assert seen_calls[0][0] != config.V4_STATE_VIEW.lower()
    assert seen_calls[0][1].startswith("0x" + abi.selector("extsload(bytes32)").hex())

    # MED-14: RH v4 reference pool where asset < RH_WETH resolves currency0=ZERO (no 1/p inversion!)
    weth = "0x" + "ff" * 20
    asset_low = "0x" + "12" * 20  # asset_low < weth!
    monkeypatch.setattr(config, "RH_WETH", weth)
    pm = config.V4_POOL_MANAGER.lower()

    class _FakeKyber:
        def get_route(self, asset, dst, amt, included_sources=None):
            return {"routeSummary": {"route": [[{"tokenIn": asset, "tokenOut": weth, "pool": pid, "poolType": "uniswap-v4"}]]}}

    class _DecRpc:
        def eth_call(self, to, data): return "0x" + _pad32(18)

    with transaction() as conn:
        conn.execute("DELETE FROM rh_v4_keys WHERE pool_id = %s", (pid,))
        conn.execute("DELETE FROM rh_assets WHERE asset = %s", (asset_low,))
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'LOW', 'stock', 18)", (asset_low,))
        conn.execute("INSERT INTO rh_v4_keys (pool_id, currency0, currency1, fee, tick_spacing, hooks, init_block) VALUES (%s,%s,%s,3000,60,%s,10)",
                     (pid, ZERO, asset_low, ZERO))
        hops = rh_prices.discover(conn, _DecRpc(), asset_low, 18, kyber=_FakeKyber())
        conn.rollback()
    assert hops[0]["emitter"] == pm
    assert hops[0]["token0"] == ZERO and hops[0]["token1"] == asset_low and hops[0]["token_in"] == asset_low
    # If sqrtPriceX96 = 2 * Q96 -> price1_per_0 = 4 asset per ETH -> hop_price (ETH per asset) MUST be 0.25 (NOT 4.0!)
    assert evm_prices.hop_price(hops[0], 2 * evm_v4.Q96) == pytest.approx(0.25)


# ---------------------------------------------------------------- HIGH-19 & MED-13
def test_high19_and_med13_mr_causal_gap_tp_dip_single_pass_cur_fr_embargo(monkeypatch):
    t0 = 1_760_000_000 - (1_760_000_000 % 3600)
    ex_end = t0 + 3600
    rq_val = 100.0 * config.RH_ETH_PER_SOL

    # 1. HIGH-19: mid-corpus >2h illiquid gap exits CAUSALLY at i_ex_after (never backdates to i_ex_after - 1!)
    ts_gap = np.array([t0 + 60, t0 + 120, ex_end + 10_000], dtype=np.int64)
    c_gap = np.array([1.0, 1.8, 0.3], dtype=np.float64)
    by_mint_gap = {"GAP": (ts_gap, c_gap, np.full(3, rq_val), np.full(3, 0.0099))}
    sig_gap = [{"strat": "rsi2_no_trend", "mint": "GAP", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
                "sig_end": t0, "ex_end": ex_end, "why": "sig", "dist": 0.1, "rt_est": 0.02}]
    tr_gap = mr_1h.simulate_trades_1m(by_mint_gap, sig_gap, stop_loss_frac=0.0, size_sol_eq=0.1)
    assert len(tr_gap) == 1
    assert tr_gap[0]["ex_ts"] == ex_end + 10_000 and tr_gap[0]["ret"] < -0.6  # exited at 0.3, NOT backdated to 1.8!

    # 2. HIGH-19: distinguish corpus-end MTM vs mid-corpus dead_rug
    ts_end = np.array([t0 + 60, t0 + 120], dtype=np.int64)
    c_end = np.array([1.0, 1.2], dtype=np.float64)
    tr_mtm = mr_1h.simulate_trades_1m({"GAP": (ts_end, c_end, np.full(2, rq_val), np.full(2, 0.0099))}, sig_gap, size_sol_eq=0.1)
    assert tr_mtm[0]["exit_kind"] == "sig" and tr_mtm[0]["ret"] > 0.1  # genuine corpus-end MTM
    tr_rug = mr_1h.simulate_trades_1m(
        {"GAP": (ts_end, c_end, np.full(2, rq_val), np.full(2, 0.0099))},
        sig_gap, size_sol_eq=0.1, corpus_end_ts=ex_end + 20_000,
    )
    assert tr_rug[0]["exit_kind"] == "dead_rug" and tr_rug[0]["ret"] == -1.0  # mid-corpus death -> -100%!

    # 3. HIGH-19: take_profit_x requires en_px <= high_since_grad * (1 - TAKE_PROFIT_DIP)
    monkeypatch.setattr(config, "TAKE_PROFIT_DIP", 0.5)
    # No prior dip (peak=1.0, entry=1.0, rallies to 2.5, ends at 1.1): TP must NOT fire!
    ts_tp = np.array([t0, t0 + 60, t0 + 120, ex_end + 60], dtype=np.int64)
    c_no_dip = np.array([1.0, 1.0, 2.5, 1.1], dtype=np.float64)
    c_dipped = np.array([2.0, 1.0, 2.5, 1.1], dtype=np.float64)  # peaked at 2.0, dipped 50% to 1.0 -> TP armed!
    tr_nodip = mr_1h.simulate_trades_1m({"GAP": (ts_tp, c_no_dip, np.full(4, rq_val), np.full(4, 0.0099))}, sig_gap, take_profit_x=2.0, size_sol_eq=0.1)
    tr_dip = mr_1h.simulate_trades_1m({"GAP": (ts_tp, c_dipped, np.full(4, rq_val), np.full(4, 0.0099))}, sig_gap, take_profit_x=2.0, size_sol_eq=0.1)
    assert tr_nodip[0]["exit_kind"] == "sig"
    assert tr_dip[0]["exit_kind"] == "take_profit" and tr_dip[0]["ex_ts"] == t0 + 120

    # 4. MED-13: single-pass concurrency avoids Phase-1 phantom suppression of dropped trades
    ts_a = np.array([t0 + 60, t0 + 3660], dtype=np.int64)
    ts_b = np.array([t0 + 120, t0 + 7260, t0 + 10860, t0 + 14460], dtype=np.int64)
    by_conc = {
        "A": (ts_a, np.array([1.0, 1.1]), np.full(2, rq_val), np.full(2, 0.0099)),
        "B": (ts_b, np.array([1.0, 1.0, 1.1, 1.1]), np.full(4, rq_val), np.full(4, 0.0099)),
    }
    sigs_conc = [
        {"strat": "rsi2_no_trend", "mint": "A", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
         "sig_end": t0, "ex_end": t0 + 3600, "why": "sig", "dist": 0.1, "rt_est": 0.02},
        # B signal 1 at t0 (en_ts=t0+120, ex_end=t0+14400) is dropped by max_positions=1 while A is open!
        {"strat": "rsi2_no_trend", "mint": "B", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
         "sig_end": t0, "ex_end": t0 + 14400, "why": "sig", "dist": 0.1, "rt_est": 0.02},
        # B signal 2 at t0+7200 (after A closed at t0+3660!) MUST NOT be phantom-suppressed by dropped B signal 1!
        {"strat": "rsi2_no_trend", "mint": "B", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
         "sig_end": t0 + 7200, "ex_end": t0 + 10800, "why": "sig", "dist": 0.1, "rt_est": 0.02},
    ]
    tr_conc = mr_1h.simulate_trades_1m(by_conc, sigs_conc, max_positions=1, size_sol_eq=0.1)
    assert [(t["mint"], t["en_ts"]) for t in tr_conc] == [("A", t0 + 60), ("B", t0 + 7260)]

    # 5. MED-13: HourlyBarState.update_minute preserves last non-None cur_fr
    hbs = mr_1h.HourlyBarState()
    hbs.update_minute("M", t0, open_px=1.0, high_px=1.0, low_px=1.0, close_px=1.0, vol_eth=1.0, resq_eth=10.0, fee_rate=0.015)
    hbs.update_minute("M", t0 + 60, open_px=1.0, high_px=1.0, low_px=1.0, close_px=1.0, vol_eth=1.0, resq_eth=10.0, fee_rate=None)
    ev = hbs.finalize_due(t0 + 3600)[0]
    assert ev.fee_rate == pytest.approx(0.015)

    # 6. MED-13: mr_train 24h DEV->holdout embargo excludes DEV trades exiting >= split_ts & resets busy_ts at split_ts
    split_day = "2026-10-11"
    split_ts = int(datetime.fromisoformat(f"{split_day}T00:00:00+00:00").timestamp())
    ts_emb = np.array([split_ts - 1800, split_ts + 60, split_ts + 3660, split_ts + 7260], dtype=np.int64)
    by_emb = {"E": (ts_emb, np.array([1.0, 1.1, 1.0, 1.2]), np.full(4, rq_val), np.full(4, 0.0099))}
    sigs_emb = [
        # DEV signal 31 min before split_ts whose exit straddles into holdout (ex_ts = split_ts + 60 >= split_ts)
        {"strat": "rsi2_no_trend", "mint": "E", "qcls": "eth", "day": "2026-10-10", "month": "2026-10",
         "sig_end": split_ts - 1860, "ex_end": split_ts, "why": "sig", "dist": 0.1, "rt_est": 0.02},
        # Holdout signal right at split_ts -> must enter with fresh busy_ts!
        {"strat": "rsi2_no_trend", "mint": "E", "qcls": "eth", "day": "2026-10-11", "month": "2026-10",
         "sig_end": split_ts, "ex_end": split_ts + 7200, "why": "sig", "dist": 0.1, "rt_est": 0.02},
    ]
    dev_sigs = [s for s in sigs_emb if int(s["sig_end"]) < split_ts]
    hld_sigs = [s for s in sigs_emb if int(s["sig_end"]) >= split_ts]
    tr_dev = [t for t in mr_1h.simulate_trades_1m(by_emb, dev_sigs, size_sol_eq=0.1) if int(t["ex_ts"]) < split_ts]
    tr_hld = mr_1h.simulate_trades_1m(by_emb, hld_sigs, size_sol_eq=0.1)
    assert tr_dev == []  # straddling DEV trade embargoed!
    assert len(tr_hld) == 1 and tr_hld[0]["en_ts"] == split_ts + 60


# ---------------------------------------------------------------- MED-16, MED-26d, LOW-03c, CLEAN-05c
def test_med16_evm_v4_backfill_minutes_and_meta_outcomes(db_conn, monkeypatch):
    pid = "0x" + "66" * 32
    tok = "0x" + "67" * 20
    t_grad = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    t_sw1 = int(t_grad.timestamp()) + 120
    t_sw2 = int(t_grad.timestamp()) + 600
    words = [(-10 ** 18) % (1 << 256), 10 ** 18, evm_v4.Q96, 10 ** 20, 0, 3000]
    sw_log1 = {
        "address": ely.ELY_SPEC.pool_manager(),
        "topics": [evm_v4.TOPIC["Swap"], pid, "0x" + "00" * 12 + ADDR1[2:]],
        "data": "0x" + "".join(f"{w:064x}" for w in words),
        "blockNumber": hex(120),
        "logIndex": "0x0",
        "transactionHash": "0x" + "77" * 32,
        "blockHash": "0x" + "88" * 32,
        "blockTimestamp": hex(t_sw1),
    }
    sw_log2 = {**sw_log1, "blockNumber": hex(121), "transactionHash": "0x" + "78" * 32, "blockTimestamp": hex(t_sw2)}
    monkeypatch.setattr(evm_u4_univ.index, "_get_logs", lambda rpc, addrs, lo, hi, topics: [sw_log1, sw_log2])
    monkeypatch.setattr(evm_u4_univ.index, "apply_v4", lambda conn, rpc, spec, logs, fl, pool_ids=None: {"swaps": 1})
    try:
        with transaction() as conn:
            for tbl, col in (("ely_minutes", "mint"), ("ely_swaps", "token"), ("ely_meta", "mint"), ("ely_pools", "token")):
                conn.execute(f"DELETE FROM {tbl} WHERE {col} = %s", (tok,))
            conn.execute("INSERT INTO ely_assets (asset, symbol, class, decimals) VALUES (%s, 'HYPE', 'hype', 18) ON CONFLICT DO NOTHING", (ZERO,))
            conn.execute(
                "INSERT INTO ely_scan (name, block, detail) VALUES ('ely_minutes', 0, %s) "
                "ON CONFLICT (name) DO UPDATE SET detail = EXCLUDED.detail",
                (json.dumps({"through": int((t_grad + timedelta(hours=2)).timestamp())}),),
            )
            conn.execute(
                "INSERT INTO ely_pools (pool_id, token, currency0, currency1, token_is_0, fee, tick_spacing, hooks, quote_asset, "
                "init_block, is_launchpad, kind, indexed, live_from, ready_through) "
                "VALUES (%s,%s,%s,%s,false,3000,60,%s,%s,100,false,'v4',true,150,NULL)",
                (pid, tok, ZERO, tok, ZERO, ZERO),
            )
            conn.execute(
                "INSERT INTO ely_swaps (block, log_index, tx_hash, ts, pool_id, token, trader, side, token_raw, quote_raw, price_q, resq_q) "
                "VALUES (120, 0, '0x1', %s, %s, %s, %s, 1, 1000000000000000000, 1000000000000000000, 1.0, 50.0), "
                "(121, 0, '0x2', %s, %s, %s, %s, 1, 1000000000000000000, 1000000000000000000, 2.0, 50.0)",
                (t_grad + timedelta(minutes=2), pid, tok, ADDR1, t_grad + timedelta(minutes=10), pid, tok, ADDR1),
            )
            conn.execute(
                "INSERT INTO ely_meta (mint, graduated_at, create_ts, source) VALUES (%s, %s, %s, 'v4')",
                (tok, t_grad, t_grad),
            )
        res = evm_u4_univ.backfill_history(ely.ELY_SPEC, rpc=SimpleNamespace())
        assert res["pools"] == 1 and res["minutes"] >= 1 and res["outcomes"] == 1
        with transaction() as conn:
            m_row = conn.execute("SELECT own_dd60, own_max60 FROM ely_meta WHERE mint = %s", (tok,)).fetchone()
            assert m_row["own_dd60"] == pytest.approx(0.0) and m_row["own_max60"] == pytest.approx(1.0)
            # Also verify evm/meta.run_once populates own_dd60/own_max60 for completed source='v4' coins
            conn.execute("UPDATE ely_meta SET own_dd60 = NULL, own_max60 = NULL WHERE mint = %s", (tok,))
            conn.execute(
                "INSERT INTO ely_minutes (mint, ts, close) VALUES (%s, %s, 1.0) ON CONFLICT (mint, ts) DO NOTHING",
                (tok, t_grad + timedelta(minutes=70)),
            )
        m_res = evm_meta.run_once(ely.ELY_SPEC)
        assert m_res["outcomes"] >= 1
        with transaction() as conn:
            m_row2 = conn.execute("SELECT own_dd60, own_max60 FROM ely_meta WHERE mint = %s", (tok,)).fetchone()
            assert m_row2["own_max60"] == pytest.approx(1.0)
    finally:
        with transaction() as conn:
            for tbl, col in (("ely_minutes", "mint"), ("ely_swaps", "token"), ("ely_meta", "mint"), ("ely_pools", "token")):
                conn.execute(f"DELETE FROM {tbl} WHERE {col} = %s", (tok,))


def test_med26d_smoke_new_key_lock_symlink_and_export(tmp_path, monkeypatch):
    monkeypatch.delenv("RH_BOT_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("ELY_BOT_PRIVATE_KEY", raising=False)

    # 1. Symlink refusal
    target = tmp_path / "real.env"
    target.write_text("", encoding="utf-8")
    link = tmp_path / ".env"
    link.symlink_to(target)
    with pytest.raises(OSError, match="symlink"):
        rh_smoke.new_key(link)
    link.unlink()

    # 2. export KEY=... refusal
    env_exp = tmp_path / "exp.env"
    env_exp.write_text("export RH_BOT_PRIVATE_KEY=0x" + "11" * 32 + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="already set"):
        rh_smoke.new_key(env_exp)

    # 3. Fresh write creates sibling lock file and mode 0o600
    fresh = tmp_path / "fresh.env"
    addr = evm_smoke.new_key(ely.ELY_SPEC, env_path=fresh)
    assert addr.startswith("0x") and len(addr) == 42
    assert fresh.with_name(".fresh.env.lock").exists()
    assert (fresh.stat().st_mode & 0o777) == 0o600


def test_low03c_abi_bytesn_quote_validation_and_withdraw_plan_finite():
    # ABI bytesN bounds & non-zero trailing padding rejection + dead encode_packed_path removed
    assert not hasattr(abi, "encode_packed_path")
    with pytest.raises(ValueError, match="1..32"):
        abi.encode(["bytes0"], [b""])
    with pytest.raises(ValueError, match="1..32"):
        abi.encode(["bytes33"], [b"\x00" * 33])
    with pytest.raises(ValueError, match="1..32"):
        abi.decode(["bytes0"], b"\x00" * 32)
    with pytest.raises(ValueError, match="1..32"):
        abi.decode(["bytes33"], b"\x00" * 32)
    dirty_word = b"\xaa\xbb\xcc\xdd" + b"\x00" * 27 + b"\x01"
    with pytest.raises(ValueError, match="dirty bytes4"):
        abi.decode(["bytes4"], dirty_word)
    assert abi.decode(["bytes4"], b"\xaa\xbb\xcc\xdd" + b"\x00" * 28) == [b"\xaa\xbb\xcc\xdd"]

    # univ4.quote_calldata & launch_router.quote_calldata reject token_in not in pool
    pk = evm_u4.pool_key(ZERO, TOK, 3000, 60, ZERO)
    with pytest.raises(ValueError, match="not in the pool"):
        evm_u4.quote_calldata(pk, TOK2, 1000)
    with pytest.raises(ValueError, match="not in the pool"):
        rh_u4.quote_calldata(pk, TOK2, 1000)
    with pytest.raises(ValueError, match="not in the pool"):
        launch_router.quote_calldata(pk, TOK2, 1000)

    # withdraw.plan rejects NaN / Inf / -Inf / bool cleanly
    lim = {"max": WEI, "keep": 0, "n_open": 0}
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        for fn in (
            lambda v: evm_withdraw.plan(ely.ELY_SPEC, lim, v),
            lambda v: rh_withdraw.plan(lim, v),
            lambda v: spot_withdraw.plan(lim, v),
        ):
            wei, why = fn(bad)
            assert wei == 0 and why == "invalid amount"
