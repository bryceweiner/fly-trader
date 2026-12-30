"""Wave 1 · Track P1-C regression tests (Audit 3):
HIGH-19, HIGH-20, HIGH-21, HIGH-22, HIGH-23,
MED-14, MED-15, MED-16, MED-17, MED-18, MED-19, MED-21,
LOW-04, LOW-05, CLEAN-01, CLEAN-04.
"""
from __future__ import annotations

import json
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from fly_trader import config, ely
from fly_trader.agent import live_first, rails
from fly_trader.chain.evm import EvmRpcError
from fly_trader.db.connection import transaction
from fly_trader.evm import (
    abi,
    accounting as EA,
    blocktime as EBT,
    corpus as EC,
    exec as EE,
    index as EI,
    kyber as EK,
    live as EL,
    meta as EM,
    prefetch as EPF,
    prices as EPX,
    router as ER,
    rpc as ERPC,
    spec as ES,
    token_check as ETC,
    tx as ET,
    univ4 as EU,
    v4 as EV4,
    v4_facts as EVF,
    v4_universe as EVU,
    wallet as EW,
    withdraw as EWD,
)
from fly_trader.execution import ledger
from fly_trader.markets import ELY_CIRCUIT, RH_CIRCUIT, RH_SPOT_CIRCUIT
from fly_trader.rh import (
    accounting as RA,
    blocktime as RBT,
    corpus as RC,
    exec as RE,
    kyber as RK,
    live as RL,
    mr_1h,
    mr_train,
    pons,
    prefetch as RPF,
    probe as RPROBE,
    spot_live as RSL,
    univ4 as RU,
    v4_facts as RVF,
    v4_universe as RVU,
    wallet as RW,
)

ZERO = "0x" + "00" * 20
KEY_A = bytes.fromhex("a31c" * 16)
ADDR_A = ET.address_of(KEY_A)
TOK_1 = "0xa31c000000000000000000000000000000000001"
TOK_2 = "0xa31c000000000000000000000000000000000002"
TOK_3 = "0xa31c000000000000000000000000000000000003"
QUOTE_U = "0xa31c0000000000000000000000000000000000f0"
DEST_W = "0xa31c0000000000000000000000000000000000dd"
EXEC_T = "0xa31c0000000000000000000000000000000000e1"
BUYER_1 = "0xa31c0000000000000000000000000000000000b1"
PID_1 = "0xa31c" + "11" * 30
PID_2 = "0xa31c" + "22" * 30
RUN_A3 = "00000000-0000-0000-0000-00000000a31c"
WEI = 10 ** 18


def _pad32(v: int) -> str:
    return format(int(v), "064x")


def _addr_word(a: str) -> str:
    return "0x" + "0" * 24 + a.lower()[2:]


def _kyber_cd(src: str, dst: str, receiver: str, amount: int, min_ret: int) -> bytes:
    desc = (src, dst, [EXEC_T], [amount], [], [], receiver, amount, min_ret, 0, b"")
    return abi.encode_call(EK.SWAP_SIG, (EXEC_T, EXEC_T, b"\x02", desc, b""))


class _StubRpc:
    """Minimal hermetic mock RPC supporting block headers, receipts, nonces, balances, approvals, and V4Quoter."""

    def __init__(self, addr: str, *, chain_id: int = 4663):
        self.chain_id = chain_id
        self.addr = addr.lower()
        self.head = 200
        self.base = 10 ** 8
        self.tip = 10 ** 7
        self.pending_nonce = 0
        self.nonce_by_block: dict[int, int] = {}
        self.blocks: dict[int, dict] = {
            n: {"number": hex(n), "hash": f"0x{n:064x}", "parentHash": f"0x{max(0, n - 1):064x}",
                "timestamp": hex(1_800_000_000 + n * 2), "baseFeePerGas": hex(self.base)}
            for n in range(0, 220)
        }
        self.balances: dict[str, int] = {self.addr: 10 * WEI}
        self.tokens: dict[str, int] = {}
        self.allow: dict[tuple[str, str], int] = {}
        self.receipts: dict[str, dict] = {}
        self.txs_by_hash: dict[str, dict] = {}
        self.sent: list = []
        self.send_exc: Exception | None = None
        self.quoter_out: int | None = None
        self.auto_mine: bool = True
        self.ops: dict[bytes, dict] = {}
        self.sim_approve_return: str = "0x" + _pad32(1)
        self.update_allow_on_approve: bool = True

    def chain(self): return self.chain_id
    def base_fee(self): return self.base
    def max_priority_fee(self): return self.tip
    def estimate_gas(self, tx): return 60_000
    def block_number(self, tag="latest"): return self.head
    def get_balance(self, a, tag="latest"): return self.balances.get(a.lower(), 0)

    def block(self, tag):
        if tag == "latest":
            return dict(self.blocks[self.head])
        n = int(tag, 16) if isinstance(tag, str) else int(tag)
        return self.blocks.get(n)

    def tx_count(self, a, tag="pending"):
        if tag == "pending":
            return self.pending_nonce
        if tag == "latest":
            return self.nonce_by_block.get(self.head, self.pending_nonce)
        n = int(tag, 16) if isinstance(tag, str) and tag.startswith("0x") else int(tag)
        best = 0
        for b, cnt in sorted(self.nonce_by_block.items()):
            if b <= n:
                best = cnt
        return best

    def receipt(self, h): return self.receipts.get(h)
    def tx_by_hash(self, h): return self.txs_by_hash.get(h)

    def eth_call(self, to, data, block="latest"):
        d = bytes.fromhex(data[2:])
        if d[:4] == abi.selector("balanceOf(address)"):
            return "0x" + _pad32(self.tokens.get(to.lower(), 0))
        if d[:4] == abi.selector("allowance(address,address)"):
            _, sp = abi.decode(["address", "address"], d[4:])
            return "0x" + _pad32(self.allow.get((to.lower(), sp.lower()), 0))
        if d[:4] == abi.selector(f"quoteExactInputSingle({EU.QUOTE_SINGLE})") and self.quoter_out is not None:
            return "0x" + abi.encode(["uint256", "uint256"], [self.quoter_out, 80_000]).hex()
        raise EvmRpcError("eth_call", {"message": "unsupported eth_call"})

    def call(self, method, params):
        if method == "eth_call":
            d = bytes.fromhex(params[0]["data"][2:])
            if d[:4] == abi.selector("approve(address,uint256)"):
                return self.sim_approve_return
            return "0x"
        raise EvmRpcError(method, {"message": "unsupported"})

    def send_raw(self, raw):
        if self.send_exc is not None:
            raise self.send_exc
        stx = ET.decode_raw(bytes.fromhex(raw[2:]))
        self.sent.append(stx)
        tx = stx.tx
        if self.auto_mine:
            if tx.data[:4] == abi.selector("approve(address,uint256)"):
                sp, amt = abi.decode(["address", "uint256"], tx.data[4:])
                if self.update_allow_on_approve:
                    self.allow[(tx.to.lower(), sp.lower())] = amt
            elif tx.data in self.ops:
                op = self.ops[tx.data]
                self.balances[self.addr] -= 40_000 * self.base
                if op["tin"] == EK.NATIVE:
                    self.balances[self.addr] -= op["amount"]
                else:
                    self.tokens[op["tin"]] = max(0, self.tokens.get(op["tin"], 0) - op["amount"])
                if op["tout"] == EK.NATIVE:
                    self.balances[self.addr] += op["out"]
                else:
                    self.tokens[op["tout"]] = self.tokens.get(op["tout"], 0) + op["out"]
            self.receipts[stx.hash] = {
                "blockNumber": hex(self.head - 5), "blockHash": self.blocks[self.head - 5]["hash"],
                "gasUsed": hex(40_000), "effectiveGasPrice": hex(self.base), "status": "0x1", "logs": [],
            }
            self.pending_nonce = max(self.pending_nonce, tx.nonce + 1)
        return stx.hash


@pytest.fixture
def clean_p1c(monkeypatch):
    def _clean():
        with transaction() as conn:
            for tbl, col in (
                ("rh_legs", "intent_id"),
                ("rh_base_lots", "asset"),
                ("rh_wallet_flows", "note"),
            ):
                if col == "asset":
                    conn.execute(f"DELETE FROM {tbl} WHERE asset = %s", (QUOTE_U,))
            conn.execute("DELETE FROM rh_legs WHERE intent_id IN (SELECT id FROM rh_intents WHERE lower(token) LIKE '0xa31c%%')")
            conn.execute("DELETE FROM rh_base_lots WHERE intent_id IN (SELECT id FROM rh_intents WHERE lower(token) LIKE '0xa31c%%')")
            conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR_A,))
            conn.execute("DELETE FROM rh_intents WHERE lower(token) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM rh_spot_txs WHERE from_addr = %s", (ADDR_A,))
            conn.execute("DELETE FROM rh_spot_intents WHERE lower(token) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM rh_wallet_flows WHERE tx_hash LIKE '0xa31c%%'")
            conn.execute("DELETE FROM circuit_events WHERE detail::text LIKE '%%a31c%%'")
            conn.execute("DELETE FROM decisions WHERE run_id = %s", (RUN_A3,))
            conn.execute("DELETE FROM positions WHERE lower(mint) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM rh_minutes WHERE lower(mint) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM rh_swaps WHERE lower(token) LIKE '0xa31c%%' OR pool_id IN (%s, %s)", (PID_1, PID_2))
            conn.execute("DELETE FROM rh_liquidity WHERE pool_id IN (%s, %s)", (PID_1, PID_2))
            conn.execute("DELETE FROM rh_pools WHERE lower(token) LIKE '0xa31c%%' OR pool_id IN (%s, %s)", (PID_1, PID_2))
            conn.execute("DELETE FROM rh_tokens WHERE lower(token) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM rh_meta WHERE lower(mint) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM rh_insiders WHERE lower(mint) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM rh_v4_keys WHERE pool_id IN (%s, %s)", (PID_1, PID_2))
            conn.execute("DELETE FROM rh_v4_tokens WHERE lower(token) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM rh_base_prices WHERE asset = %s", (QUOTE_U,))
            conn.execute("DELETE FROM rh_assets WHERE asset = %s", (QUOTE_U,))
            conn.execute("DELETE FROM ely_minutes WHERE lower(mint) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM ely_swaps WHERE lower(token) LIKE '0xa31c%%' OR pool_id IN (%s, %s)", (PID_1, PID_2))
            conn.execute("DELETE FROM ely_pools WHERE lower(token) LIKE '0xa31c%%' OR pool_id IN (%s, %s)", (PID_1, PID_2))
            conn.execute("DELETE FROM ely_meta WHERE lower(mint) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM ely_insiders WHERE lower(mint) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM ely_v4_keys WHERE pool_id IN (%s, %s)", (PID_1, PID_2))
            conn.execute("DELETE FROM ely_v4_tokens WHERE lower(token) LIKE '0xa31c%%'")
            conn.execute("DELETE FROM ely_assets WHERE asset = %s", (QUOTE_U,))
            conn.execute(
                "UPDATE circuit_state SET fail_count=0, tripped=false, kill_switch=false, entries_paused=false WHERE id IN (%s, %s, %s)",
                (RH_CIRCUIT, RH_SPOT_CIRCUIT, ELY_CIRCUIT),
            )
    _clean()
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "RH_SPOT_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "ELY_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "RH_CONFIRMATIONS", 3)
    monkeypatch.setattr(config, "RH_MAX_FEE_GWEI", 5.0)
    monkeypatch.setattr(RW, "RECEIPT_POLL_S", 0.0)
    monkeypatch.setattr(EW, "RECEIPT_POLL_S", 0.0)
    yield
    _clean()


# ==============================================================================
# 1. HIGH-19: _sell KyberError -> _sell_two_leg fallback, on-chain cross-quote floor, _buy require_floor=True
# ==============================================================================
def test_evm_sell_kyber_floor_fallback_and_buy_floor(clean_p1c, monkeypatch):
    rpc = _StubRpc(ADDR_A)
    w = RW.RhWallet(rpc, KEY_A, ADDR_A)
    # Non-native quote pool: TOK_1 / QUOTE_U (6 decimals), base_mark(QUOTE_U) = 0.0005 ETH/USDG
    pool = {"pool_id": PID_1, "currency0": TOK_1, "currency1": QUOTE_U, "fee": 3000, "tick_spacing": 60, "hooks": ZERO}
    with transaction() as conn:
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'USDG', 'stable', 6)", (QUOTE_U,))
        conn.execute("INSERT INTO rh_base_prices (asset, ts, price_eth, stale) VALUES (%s, now(), 0.0005, false)", (QUOTE_U,))
        # Seed a STALE DB bar at 10x lower price to prove on-chain V4Quoter * base_mark overrides it!
        conn.execute("INSERT INTO rh_minutes (mint, ts, close, resq_eth) VALUES (%s, now() - interval '3m', 1e-6, 10.0)", (TOK_1,))

    # 1a. compute_independent_ref_out quotes TOK_1 -> QUOTE_U on-chain (2000 USDG) * 0.0005 ETH/USDG = 1.0 ETH
    rpc.quoter_out = 2_000 * 10 ** 6
    req_sell = RE.RhRequest(kind="sell", token=TOK_1, quote_asset=QUOTE_U, amount_in=10 ** 21, pool=pool)
    ref_out, ref_src = EE.compute_independent_ref_out(
        w, token_in=TOK_1, token_out=EK.NATIVE, amount_in=10 ** 21, req=req_sell, book="live_rh", pool=pool, spec=ES.spec_for("rh"),
    )
    assert ref_out == WEI and ref_src == "v4_quoter_x_base_mark"

    # 1b. _sell: atomic Kyber fails independent floor (returns 100 wei) -> falls back to _sell_two_leg!
    rpc.tokens[TOK_1] = 10 ** 21
    calls = []

    def planner(account, tin, tout, amt, slip, rpc=None, pool=None):
        calls.append((tin.lower(), tout.lower()))
        if tin.lower() == TOK_1 and tout.lower() == EK.NATIVE:
            # Tampered / bad atomic Kyber quote (100 wei << 1 ETH floor)
            cd = _kyber_cd(TOK_1, EK.NATIVE, account, amt, 95)
            return ER.Plan(
                "atomic_kyber", TOK_1, EK.NATIVE, amt, 100, 95,
                ER.Call(config.KYBER_ROUTER.lower(), cd, 0),
                approvals=[(TOK_1, config.KYBER_ROUTER.lower(), amt)],
                build={"amountIn": str(amt), "amountOut": "100", "routerAddress": config.KYBER_ROUTER.lower(), "transactionValue": "0"},
            )
        if tin.lower() == TOK_1 and tout.lower() == QUOTE_U:
            out = 2_000 * 10 ** 6
            mn = EK.min_received(out, slip)
            cd = b"\x01\x02\x03\x04"
            rpc.ops[cd] = {"tin": TOK_1, "tout": QUOTE_U, "amount": amt, "out": out}
            return ER.Plan("atomic_ur", TOK_1, QUOTE_U, amt, out, mn, ER.Call(config.UNIVERSAL_ROUTER.lower(), cd, 0))
        if tin.lower() == QUOTE_U and tout.lower() == EK.NATIVE:
            out = WEI
            mn = EK.min_received(out, slip)
            cd = b"\x05\x06\x07\x08"
            rpc.ops[cd] = {"tin": QUOTE_U, "tout": EK.NATIVE, "amount": amt, "out": out}
            return ER.Plan("atomic_ur", QUOTE_U, EK.NATIVE, amt, out, mn, ER.Call(config.UNIVERSAL_ROUTER.lower(), cd, 0))
        raise ER.NoRoute("unexpected")

    ex = RE.RhExecutor(w, planner=planner, start=False, recover=False)
    res_sell = ex.execute(RE.RhRequest(kind="sell", token=TOK_1, quote_asset=QUOTE_U, amount_in=10 ** 21, pool=pool, slippage_bps=200, max_slippage_bps=500))
    assert res_sell.ok is True and res_sell.route == "two_leg"
    assert calls == [(TOK_1, EK.NATIVE), (TOK_1, QUOTE_U), (QUOTE_U, EK.NATIVE)]

    # 1c. _buy: require_floor=True refuses an unfloored Kyber buy (no pool, no DB mark, no ref_price)!
    rpc.sent.clear()

    def unfloored_buy_planner(account, tin, tout, amt, slip, rpc=None, pool=None):
        cd = _kyber_cd(EK.NATIVE, TOK_2, account, amt, 10 ** 18)
        return ER.Plan(
            "atomic_kyber", EK.NATIVE, TOK_2, amt, 10 ** 18, 10 ** 18,
            ER.Call(config.KYBER_ROUTER.lower(), cd, amt),
            build={"amountIn": str(amt), "amountOut": str(10 ** 18), "routerAddress": config.KYBER_ROUTER.lower(), "transactionValue": str(amt)},
        )

    ex_buy = RE.RhExecutor(w, planner=unfloored_buy_planner, start=False, recover=False)
    res_buy = ex_buy.execute(RE.RhRequest(kind="buy", token=TOK_2, quote_asset=ZERO, amount_in=WEI // 10, pool=None, ref_price=None))
    assert res_buy.ok is False and "unfloored" in (res_buy.error or "").lower()
    assert rpc.sent == []


# ==============================================================================
# 2. HIGH-20: Reorg pause committed before send gate + no nonce gap behind unsettled tx
# ==============================================================================
def test_evm_reorg_pauses_before_send_and_no_nonce_gap(clean_p1c):
    from fly_trader.rh import guard as RG
    rpc = _StubRpc(ADDR_A)
    w = RW.RhWallet(rpc, KEY_A, ADDR_A)

    # Mine tx0 at block 195
    s0 = w.send(to=DEST_W, kind="swap")
    with transaction() as conn:
        w.record_receipt(conn, s0["id"], rpc.receipts[s0["hash"]])
    # Reorg block 195 so s0 disappears!
    rpc.blocks[195] = {**rpc.blocks[195], "hash": "0x" + "ee" * 32}
    rpc.receipts.pop(s0["hash"])

    # Next send() MUST detect reorg FIRST, commit entries_paused=True, and refuse THIS VERY send()!
    sent_before = len(rpc.sent)
    with pytest.raises(RG.SigningRefused, match="entries_paused"):
        w.send(to=DEST_W, kind="swap")
    assert len(rpc.sent) == sent_before
    # entries_paused MUST remain committed in Postgres (not rolled back by SigningRefused!)
    with transaction() as conn:
        assert rails.load_circuit(conn, RH_CIRCUIT).entries_paused is True
        st0 = conn.execute("SELECT status, fee_at FROM rh_txs WHERE id = %s", (s0["id"],)).fetchone()
    assert st0["status"] == "broadcast_unknown" and st0["fee_at"] is None

    # Clear pause (but nonce 0 is still broadcast_unknown): non-cancel send MUST raise NonceBlocked!
    with transaction() as conn:
        conn.execute("UPDATE circuit_state SET entries_paused = false WHERE id = %s", (RH_CIRCUIT,))
    with pytest.raises(EW.NonceBlocked, match="nonce 0"):
        w.send(to=DEST_W, kind="swap")
    # Explicit cancel at nonce 0 IS allowed to clear the stuck nonce!
    rpc.auto_mine = False
    c0 = w.cancel(0, s0["max_fee"], s0["max_prio"])
    assert c0["nonce"] == 0


# ==============================================================================
# 3. HIGH-21: Restart double-buy guard in EvmExecutor._execute & RhSpotLiveMirror._minute
# ==============================================================================
def test_evm_no_restart_double_buy(clean_p1c, monkeypatch):
    rpc = _StubRpc(ADDR_A)
    w = RW.RhWallet(rpc, KEY_A, ADDR_A)
    with transaction() as conn:
        conn.execute(
            "INSERT INTO rh_intents (book, kind, token, quote_asset, state) VALUES ('live_rh', 'buy', %s, %s, 'leg1')",
            (TOK_1, ZERO),
        )
    ex = RE.RhExecutor(w, start=False, recover=False)
    res = ex.execute(RE.RhRequest(kind="buy", token=TOK_1, quote_asset=ZERO, amount_in=WEI // 100))
    assert res.ok is False and res.error == "held: unsettled buy intent exists"
    assert rpc.sent == []

    # RhSpotLiveMirror._minute also checks _unsettled_buy_mints on rh_spot_intents
    with transaction() as conn:
        conn.execute(
            "INSERT INTO rh_spot_intents (book, kind, token, quote_asset, state) VALUES ('live_rh_spot', 'buy', %s, %s, 'leg1')",
            (TOK_2, ZERO),
        )
    submitted = []
    fake_ex = SimpleNamespace(
        on_done=None,
        wallet=SimpleNamespace(balance=lambda: WEI, balance_of=lambda t: 0),
        pending=lambda: set(),
        selling=lambda: set(),
        drain=lambda: [],
        committed_wei=lambda: 0,
        submit=lambda req: submitted.append(req) or True,
    )
    mir = RSL.RhSpotLiveMirror(horizon_s=3600.0, executor=fake_ex)
    monkeypatch.setattr(mr_1h, "can_trade_live", lambda conn: (True, "live allowed", {"id": 1}))
    monkeypatch.setattr(live_first, "take_balance", lambda m, ep: WEI)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    entry = {"mint": TOK_2, "decision_id": 999111, "score": 1.0, "info": {"pool": None, "resq": 10.0, "decimals": 18}, "ref_price": 1e-4}
    with transaction() as conn:
        ctx = SimpleNamespace(conn=conn, m1=now, m1_epoch=now.timestamp(), lag_s=1.0, prices={}, resqs={TOK_2: 10.0}, fees={})
        out = mir._minute(ctx, run_id=RUN_A3, beat_id=1, entries=[entry], rebuy=None, line=0.0, table=None)
        conn.rollback()
    assert out["entered"] == 0 and submitted == []
    assert any(m == TOK_2 and why == "held" for m, why in out["skipped"])


# ==============================================================================
# 4. HIGH-22: Zero net_spent (stray lot clamp & concurrent deposit) books without crash loop
# ==============================================================================
def test_evm_zero_net_spent_books_without_loop(clean_p1c):
    rpc = _StubRpc(ADDR_A)
    w = RW.RhWallet(rpc, KEY_A, ADDR_A)
    ex = RE.RhExecutor(w, start=False, recover=False)
    events = []
    # Case A: spent > 0 and stray base lot marked higher than spent -> clamps lot basis so net_spent >= 1 wei
    with transaction() as conn:
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'USDG', 'stable', 6)", (QUOTE_U,))
        conn.execute("INSERT INTO rh_base_prices (asset, ts, price_eth, stale) VALUES (%s, now(), 0.01, false)", (QUOTE_U,))
        iid_a = conn.execute(
            "INSERT INTO rh_intents (book, kind, token, quote_asset, amount_in_raw, state, plan) "
            "VALUES ('live_rh', 'buy', %s, %s, %s, 'leg1', %s) RETURNING id",
            (TOK_1, QUOTE_U, WEI // 10, json.dumps({
                "req": {"kind": "buy", "token": TOK_1, "quote_asset": QUOTE_U, "amount_in": WEI // 10, "decimals": 18},
                "pre": {"native": str(10 * WEI), TOK_1: "0", QUOTE_U: "0"},
            })),
        ).fetchone()["id"]
    rpc.balances[ADDR_A] = 10 * WEI - (WEI // 10)  # spent = 0.1 ETH
    rpc.tokens[TOK_1] = 10 ** 20
    rpc.tokens[QUOTE_U] = 15 * 10 ** 6             # 15 USDG * 0.01 = 0.15 ETH > 0.10 ETH spent!
    req_a = RE.RhRequest(kind="buy", token=TOK_1, quote_asset=QUOTE_U, amount_in=WEI // 10)
    res_a = ex._finish(req_a, iid_a, "two_leg")
    assert res_a.ok is True and res_a.position_id is not None
    with transaction() as conn:
        pos_a = conn.execute("SELECT entry_price, cost_sol, status FROM positions WHERE id = %s", (res_a.position_id,)).fetchone()
        lot_a = conn.execute("SELECT basis_eth FROM rh_base_lots WHERE intent_id = %s", (iid_a,)).fetchone()
    assert pos_a["status"] == "open" and pos_a["entry_price"] > 0 and pos_a["cost_sol"] > 0
    assert float(lot_a["basis_eth"]) < 0.1  # clamped below spent!

    # Case B: concurrent ETH deposit makes spent == 0 while tok_delta > 0 -> falls back to req.amount_in, books cleanly!
    with transaction() as conn:
        iid_b = conn.execute(
            "INSERT INTO rh_intents (book, kind, token, quote_asset, amount_in_raw, state, plan) "
            "VALUES ('live_rh', 'buy', %s, %s, %s, 'leg1', %s) RETURNING id",
            (TOK_2, ZERO, WEI // 20, json.dumps({
                "req": {"kind": "buy", "token": TOK_2, "quote_asset": ZERO, "amount_in": WEI // 20, "decimals": 18},
                "pre": {"native": str(10 * WEI), TOK_2: "0"},
            })),
        ).fetchone()["id"]
    rpc.balances[ADDR_A] = 11 * WEI  # +1 ETH deposit arrived concurrently -> raw_spent < 0 -> spent = 0!
    rpc.tokens[TOK_2] = 5 * 10 ** 20
    req_b = RE.RhRequest(kind="buy", token=TOK_2, quote_asset=ZERO, amount_in=WEI // 20)
    res_b = ex._finish(req_b, iid_b, "atomic_ur")
    assert res_b.ok is True and res_b.position_id is not None
    with transaction() as conn:
        pos_b = conn.execute("SELECT entry_price, cost_sol, status FROM positions WHERE id = %s", (res_b.position_id,)).fetchone()
    assert pos_b["status"] == "open" and pos_b["entry_price"] == pytest.approx((0.05) / 500.0) and pos_b["cost_sol"] > 0


# ==============================================================================
# 5. HIGH-23: Honeypot exempting PoolManager + FoT tax rejected; fail-closed without non-exempt seller
# ==============================================================================
def test_honeypot_exempting_poolmanager_rejected():
    pm = config.V4_POOL_MANAGER.lower()
    # Verify _FOT_PROBE_CODE is pre-Shanghai (no PUSH0=0x5f) and compact (< 256 bytes)
    raw_code = bytes.fromhex(ETC._FOT_PROBE_CODE[2:])
    assert len(raw_code) < 256
    i = 0
    while i < len(raw_code):
        op = raw_code[i]
        assert op != 0x5F, "PUSH0 found in pre-Shanghai _FOT_PROBE_CODE"
        i += 1 + (op - 0x5F if 0x60 <= op <= 0x7F else 0)

    # 5a. Honeypot that allows transfer from PM, reverts for non-exempt PROBE_BUYER even when stateDiff funds it!
    class HoneypotStateOverrideRpc:
        def __init__(self, *, sell_reverts: bool = True, fot_keep_frac: float = 1.0):
            self.sell_reverts = sell_reverts
            self.fot_keep_frac = fot_keep_frac

        def call(self, method, params):
            assert method == "eth_call"
            tx = params[0]
            overrides = params[2] if len(params) >= 3 else None
            to = tx["to"].lower()
            data = tx["data"]
            if to == ETC.PROBE_BUYER and overrides and ETC.PROBE_BUYER in overrides:
                _tok, _dest, amt = abi.decode(["address", "address", "uint256"], bytes.fromhex(data[2:]))
                b0 = 100
                b1 = b0 + int(amt * self.fot_keep_frac)
                return "0x" + abi.encode(["uint256", "uint256"], [b0, b1]).hex()
            if data.startswith("0x" + ETC.APPROVE_SEL):
                return "0x" + _pad32(1)
            if data.startswith("0x" + ETC.BALANCE_OF_SEL):
                who = "0x" + data[-40:].lower()
                if who == pm:
                    return "0x" + _pad32(10 ** 22)
                if overrides and TOK_1 in overrides and "stateDiff" in overrides[TOK_1]:
                    # Return the exact override value from stateDiff
                    return next(iter(overrides[TOK_1]["stateDiff"].values()))
                return "0x" + _pad32(0)
            if data.startswith("0x" + ETC.TRANSFER_SEL):
                frm = (tx.get("from") or "").lower()
                if frm == pm:
                    return "0x" + _pad32(1)  # PM exempt!
                if self.sell_reverts:
                    raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted: sell blocked"})
                return "0x" + _pad32(1)
            raise AssertionError(f"unexpected {tx}")

    # Honeypot rejected!
    r_hp = ETC.simulate_round_trip(HoneypotStateOverrideRpc(sell_reverts=True), TOK_1, holder=pm)
    assert r_hp["ok"] is False and r_hp["revert_on_sell"] is True

    # Fee-on-transfer 20% tax caught by _FOT_PROBE_CODE recipient delta!
    r_fot = ETC.simulate_round_trip(HoneypotStateOverrideRpc(sell_reverts=False, fot_keep_frac=0.80), TOK_1, holder=pm)
    assert r_fot["ok"] is False and r_fot["tax_bps"] == pytest.approx(2000.0, abs=1.0) and "fee-on-transfer" in r_fot["reason"].lower()

    # Clean token (0% FoT, non-exempt transfer succeeds) passes!
    r_ok = ETC.simulate_round_trip(HoneypotStateOverrideRpc(sell_reverts=False, fot_keep_frac=1.0), TOK_1, holder=pm)
    assert r_ok["ok"] is True and r_ok["tax_bps"] == 0.0

    # 5b. RPC without state overrides AND no recent buyer -> FAILS CLOSED (never falls back to PoolManager!)
    class NoOverrideRpc:
        def call(self, method, params):
            if len(params) >= 3:
                raise EvmRpcError("eth_call", {"code": -32602, "message": "too many arguments, want at most 2"})
            tx = params[0]; data = tx["data"]
            if data.startswith("0x" + ETC.APPROVE_SEL):
                return "0x" + _pad32(1)
            if data.startswith("0x" + ETC.BALANCE_OF_SEL):
                who = "0x" + data[-40:].lower()
                return "0x" + _pad32(10 ** 22 if who == pm else 0)
            if data.startswith("0x" + ETC.TRANSFER_SEL):
                if (tx.get("from") or "").lower() == pm:
                    return "0x" + _pad32(1)
                raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted"})
            raise AssertionError(tx)

    r_closed = ETC.simulate_round_trip(NoOverrideRpc(), TOK_1, holder=pm)
    assert r_closed["ok"] is False and "cannot verify non-exempt sell" in r_closed["reason"].lower()

    # 5c. Observed recent buyer discovered via Transfer logs -> tests from BUYER_1 (passes clean, rejects honeypot!)
    class LogBuyerRpc(NoOverrideRpc):
        def __init__(self, buyer_reverts: bool):
            self.buyer_reverts = buyer_reverts
            self.sell_senders = []

        def block_number(self): return 1000

        def get_logs_multi(self, addrs, lo, hi, topics):
            return [{"topics": [ETC.TRANSFER_TOPIC, _addr_word(pm), _addr_word(BUYER_1)], "data": "0x" + _pad32(10 ** 18)}]

        def call(self, method, params):
            if len(params) >= 3:
                raise EvmRpcError("eth_call", {"code": -32602, "message": "unsupported state override"})
            tx = params[0]; data = tx["data"]
            if data.startswith("0x" + ETC.BALANCE_OF_SEL):
                who = "0x" + data[-40:].lower()
                return "0x" + _pad32(10 ** 20 if who in (pm, BUYER_1) else 0)
            if data.startswith("0x" + ETC.TRANSFER_SEL):
                frm = (tx.get("from") or "").lower()
                if frm == BUYER_1:
                    self.sell_senders.append(frm)
                    if self.buyer_reverts:
                        raise EvmRpcError("eth_call", {"code": 3, "message": "execution reverted: honeypot"})
                    return "0x" + _pad32(1)
            return super().call(method, params)

    rpc_ok_b = LogBuyerRpc(buyer_reverts=False)
    assert ETC.simulate_round_trip(rpc_ok_b, TOK_1, holder=pm)["ok"] is True
    assert rpc_ok_b.sell_senders == [BUYER_1]
    rpc_hp_b = LogBuyerRpc(buyer_reverts=True)
    assert ETC.simulate_round_trip(rpc_hp_b, TOK_1, holder=pm)["ok"] is False
    assert rpc_hp_b.sell_senders == [BUYER_1]


# ==============================================================================
# 6. MED-14: settle_tx_core single active cancel & no premature 'replaced' on timeout/RPC error
# ==============================================================================
def test_settle_tx_core_single_cancel_and_no_premature_replace(clean_p1c, monkeypatch):
    rpc = _StubRpc(ADDR_A)
    rpc.auto_mine = False
    w = RW.RhWallet(rpc, KEY_A, ADDR_A)
    monkeypatch.setattr(RW.RhWallet, "wait", lambda self, h, timeout_s=120.0, confirmations=None: None)
    old_ts = datetime.now(timezone.utc) - timedelta(seconds=RE.REBROADCAST_S + 120)

    with transaction() as conn:
        conn.execute(
            "INSERT INTO rh_txs (kind, from_addr, nonce, hash, raw, status, max_fee_wei, max_prio_wei, created_at) "
            "VALUES ('swap', %s, 0, %s, '0xaa', 'sent', %s, %s, %s)",
            (ADDR_A, "0xa31c" + "01" * 30, 10 ** 9, 10 ** 8, old_ts),
        )
        c1 = conn.execute(
            "INSERT INTO rh_txs (kind, from_addr, nonce, hash, raw, status, max_fee_wei, max_prio_wei, created_at) "
            "VALUES ('cancel', %s, 0, %s, '0xbb', 'sent', %s, %s, %s) RETURNING id",
            (ADDR_A, "0xa31c" + "02" * 30, 13 * 10 ** 8, 13 * 10 ** 7, old_ts),
        ).fetchone()["id"]

    # Running recover() with [orig, c1] must bump ONCE (inserting c2), skip c1 (no double cascade!),
    # and NOT mark c1 as 'replaced' because c2 timed out without confirmation!
    ex = RE.RhExecutor(w, start=False, recover=False)
    ex.recover()
    with transaction() as conn:
        cancels = conn.execute("SELECT id, hash, status FROM rh_txs WHERE from_addr = %s AND kind = 'cancel' ORDER BY id", (ADDR_A,)).fetchall()
    assert len(cancels) == 2
    assert cancels[0]["id"] == c1 and cancels[0]["status"] == "sent"  # NOT prematurely replaced!
    assert cancels[1]["status"] == "sent"

    # Transient EvmRpcError during wait after bump also must NOT mark c2 as 'replaced'!
    with transaction() as conn:
        conn.execute("UPDATE rh_txs SET created_at = %s WHERE id = %s", (old_ts, cancels[1]["id"]))
    monkeypatch.setattr(RW.RhWallet, "wait", lambda self, h, timeout_s=120.0, confirmations=None: (_ for _ in ()).throw(EvmRpcError("wait", {"message": "503"})))
    ex.recover()
    with transaction() as conn:
        cancels2 = conn.execute("SELECT id, status FROM rh_txs WHERE from_addr = %s AND kind = 'cancel' ORDER BY id", (ADDR_A,)).fetchall()
    assert len(cancels2) == 3  # bumped once from c2 -> c3, skipped c1 & c2!
    assert all(r["status"] == "sent" for r in cancels2)


# ==============================================================================
# 7. MED-15 (+ LOW-05): RhSpotLiveMirror._minute rollback safety, idle reconcile catch, _sell slip/strategy
# ==============================================================================
def test_rh_spot_rollback_does_not_leak_sent(clean_p1c, monkeypatch):
    submitted = []
    rec_err_called = []

    class _FakeLock:
        def __init__(self): self.held = False
        def acquire(self, blocking=True, timeout=-1): self.held = True; return True
        def release(self): self.held = False

    wlock = _FakeLock()
    fake_ex = SimpleNamespace(
        on_done=None,
        wallet=SimpleNamespace(balance=lambda: WEI, balance_of=lambda t: 0, lock=wlock, address=ADDR_A),
        pending=lambda: set(),
        selling=lambda: set(),
        drain=lambda: [],
        committed_wei=lambda: 0,
        submit=lambda req: submitted.append(req) or True,
    )
    mir = RSL.RhSpotLiveMirror(horizon_s=3600.0, executor=fake_ex)
    monkeypatch.setattr(mr_1h, "can_trade_live", lambda conn: (True, "live allowed", {"id": 1}))
    monkeypatch.setattr(live_first, "take_balance", lambda m, ep: WEI)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    e_new = {"mint": TOK_1, "decision_id": 888001, "score": 1.0, "info": {"pool": None, "resq": 10.0, "decimals": 18}, "ref_price": 1e-4, "strategy": "rsi2_no_trend"}
    mir.failed[888000] = {"e": {"mint": TOK_2, "decision_id": 888000, "score": 1.0, "info": {"pool": None, "resq": 10.0, "decimals": 18}}, "ts": now - timedelta(hours=5), "tries": 3, "error": "fail"}

    # Rollback inside defer_submits must NOT corrupt self.sent, self.failed, or self.due_mark!
    with pytest.raises(RuntimeError, match="boom"):
        with mir.defer_submits():
            with transaction() as conn:
                ctx = SimpleNamespace(conn=conn, m1=now, m1_epoch=now.timestamp(), lag_s=1.0, prices={}, resqs={TOK_1: 10.0}, fees={})
                mir._minute(ctx, run_id=RUN_A3, beat_id=1, entries=[e_new], rebuy=None, line=0.0, table=None)
                raise RuntimeError("boom")
    assert mir.sent == {}
    assert 888000 in mir.failed
    assert mir.due_mark is None
    assert submitted == []

    # Commit + flush_submits applies mono_ts, pops expired failed, updates due_mark
    with mir.defer_submits() as batch:
        with transaction() as conn:
            ctx = SimpleNamespace(conn=conn, m1=now, m1_epoch=now.timestamp(), lag_s=1.0, prices={}, resqs={TOK_1: 10.0}, fees={})
            mir._minute(ctx, run_id=RUN_A3, beat_id=2, entries=[e_new], rebuy=None, line=0.0, table=None)
            conn.rollback()
    mir.flush_submits(batch)
    assert 888001 in mir.sent and isinstance(mir.sent[888001].get("mono_ts"), float)
    assert 888000 not in mir.failed
    assert mir.due_mark is not None

    # _sell forwards strategy and max(slip, SLIPPAGE_FORCED_BPS) (LOW-05)
    submitted.clear()
    with transaction() as conn:
        mir._sell(conn, {"id": 42, "mint": TOK_1, "qty": 1000, "pool": None, "quote_asset": ZERO, "strategy": "rsi2_no_trend", "decimals": 18},
                  did=55, slip=config.SLIPPAGE_FORCED_BPS + 250.0, forced_kind="mr_target")
    assert len(submitted) == 1
    assert submitted[0].strategy == "rsi2_no_trend"
    assert submitted[0].max_slippage_bps == config.SLIPPAGE_FORCED_BPS + 250.0

    # idle() catches reconcile() exception and still releases wallet.lock!
    mir.due_mark = None
    monkeypatch.setattr(live_first, "mid_minute", lambda now=None: True)
    mir.last_sweep = time.time()
    mir.last_reconcile = 0.0
    monkeypatch.setattr(RSL.A, "reconcile", lambda conn, w: rec_err_called.append(1) or (_ for _ in ()).throw(RuntimeError("rpc down")))
    mir.idle()
    assert rec_err_called == [1] and wlock.held is False


# ==============================================================================
# 8. MED-16: rh.univ4.pool_key defaults to ZERO hooks; rh/probe.py passes PONS_HOOK explicitly
# ==============================================================================
def test_rh_pool_key_defaults_to_zero_hooks():
    k_def = RU.pool_key(ZERO, TOK_1)
    assert k_def[4] == ZERO and k_def == EU.pool_key(ZERO, TOK_1)
    k_pons = RU.pool_key(ZERO, TOK_1, hooks=config.PONS_HOOK)
    assert k_pons[4] == config.PONS_HOOK.lower()
    src = Path(RPROBE.__file__).read_text()
    assert "hooks=config.PONS_HOOK" in src


# ==============================================================================
# 9. MED-17: Post-reorg cleanup (fee_at, prior realized_sol, reverted gas, withdraw idempotency, meta/v4 tables)
# ==============================================================================
def test_evm_reorg_cleans_fee_at_gas_meta_and_v4_tables(clean_p1c):
    rpc = _StubRpc(ADDR_A)
    w = RW.RhWallet(rpc, KEY_A, ADDR_A)
    spec = ES.spec_for("rh")
    h_sell = "0xa31c" + "aa" * 30
    h_wd = "0xa31c" + "bb" * 30

    # 9a. Partial sell (+0.04 realized) followed by closing sell -> closing sell reorg_reverted:
    #     position reopens with exit_decision_id=NULL, realized_sol restored to 0.04 (not 0!), reverted gas charged!
    with transaction() as conn:
        pid = ledger.open_position(conn, book="live_rh", mint=TOK_1, pool=PID_1, qty_raw=1000, cost_sol=0.10,
                                   entry_price=1e-4, decision_id=None, fees_sol=0.001)
        conn.execute("UPDATE positions SET realized_sol = 0.04, chain = 'rh' WHERE id = %s", (pid,))
        iid = conn.execute(
            "INSERT INTO rh_intents (book, position_id, kind, token, state, plan) VALUES ('live_rh', %s, 'sell', %s, 'leg1', '{}'::jsonb) RETURNING id",
            (pid, TOK_1),
        ).fetchone()["id"]
        pos_row = dict(conn.execute("SELECT * FROM positions WHERE id = %s", (pid,)).fetchone())
        EA.book_sell(conn, spec, intent_id=iid, position=pos_row, native_in_wei=int(0.12 * WEI), tokens_sold_raw=1000,
                     decision_id=777, ts=datetime.now(timezone.utc), forced_kind="mr_target")
        conn.execute("UPDATE rh_intents SET state = 'done' WHERE id = %s", (iid,))
        conn.execute(
            "INSERT INTO rh_txs (intent_id, position_id, kind, from_addr, nonce, hash, raw, status, block, block_hash, fee_wei, fee_at, applied_at) "
            "VALUES (%s, %s, 'swap', %s, 1, %s, '0x01', 'mined_ok', 195, %s, 0, now(), now())",
            (iid, pid, ADDR_A, h_sell, "0x" + "fe" * 32),  # stale block_hash triggers reorg!
        )
        rpc.receipts[h_sell] = {
            "status": "0x0", "blockNumber": hex(196), "blockHash": rpc.blocks[196]["hash"],
            "gasUsed": hex(100_000), "effectiveGasPrice": hex(10 ** 9), "logs": [],  # 0.0001 ETH reverted gas
        }
        reorgs = w.verify_reorgs(conn)
        p_after = conn.execute("SELECT status, realized_sol, exit_decision_id, cost_sol, gas_q FROM positions WHERE id = %s", (pid,)).fetchone()
    assert len(reorgs) == 1 and reorgs[0]["action"] == "reorg_reverted"
    assert p_after["status"] == "open" and p_after["exit_decision_id"] is None
    assert float(p_after["realized_sol"]) == pytest.approx(0.04)  # prior partial realized preserved!
    assert float(p_after["cost_sol"]) == pytest.approx(0.10 + 1e-4)  # reverted gas charged!

    # 9b. withdraw.book() calls rails.record_withdrawal ONLY ONCE across reorg-out + re-mine or duplicate call!
    with transaction() as conn:
        tx_id = conn.execute(
            "INSERT INTO rh_txs (kind, from_addr, nonce, hash, raw, to_addr, value_wei, status, block, block_hash) "
            "VALUES ('transfer', %s, 2, %s, '0x02', %s, %s, 'mined_ok', 195, %s) RETURNING id",
            (ADDR_A, h_wd, DEST_W, WEI // 10, rpc.blocks[195]["hash"]),
        ).fetchone()["id"]
        EWD._persist_pending_flow(conn, spec, tx_id)
        EWD.book(conn, spec, tx_id, True)
        # Simulate reorg-out resetting applied_at & flow status='pending', then re-mining
        conn.execute("UPDATE rh_txs SET applied_at = NULL WHERE id = %s", (tx_id,))
        conn.execute("UPDATE rh_wallet_flows SET status = 'pending' WHERE tx_hash = %s", (h_wd,))
        EWD.book(conn, spec, tx_id, True)
        n_ev = conn.execute("SELECT count(*) AS n FROM circuit_events WHERE kind = 'withdrawal' AND detail->>'hash' = %s", (h_wd,)).fetchone()["n"]
    assert n_ev == 1

    # 9c. index.reorg_check deletes orphaned meta, v4_keys, v4_tokens & evicts v4_universe._KNOWN
    RVU._KNOWN.add(PID_2)
    RVU._ACT[PID_2] = [1] * 11
    with transaction() as conn:
        conn.execute("DELETE FROM rh_block_hashes WHERE block BETWEEN 188 AND 195")
        conn.execute("INSERT INTO rh_block_hashes (block, hash, parent_hash) VALUES (190, %s, %s), (191, %s, %s)",
                     (rpc.blocks[190]["hash"], rpc.blocks[189]["hash"], "0x" + "dd" * 32, rpc.blocks[190]["hash"]))
        conn.execute("INSERT INTO rh_tokens (token, launch_block, grad_block, status) VALUES (%s, 189, 191, 'graduated')", (TOK_2,))
        conn.execute("INSERT INTO rh_v4_keys (pool_id, currency0, currency1, init_block) VALUES (%s, %s, %s, 191)", (PID_2, ZERO, TOK_3))
        conn.execute("INSERT INTO rh_v4_tokens (token, first_pool, first_block, status) VALUES (%s, %s, 191, 'ok')", (TOK_3, PID_2))
        conn.execute("INSERT INTO rh_meta (mint, source) VALUES (%s, 'pons'), (%s, 'v4')", (TOK_2, TOK_3))
        det = {"tip_block": 191, "tip_hash": "0x" + "dd" * 32, "tip_hashes": {"190": rpc.blocks[190]["hash"], "191": "0x" + "dd" * 32}}
        reorg = EI.reorg_check(
            conn, rpc, scan_tbl="rh_scan", swaps_tbl="rh_swaps", liq_tbl="rh_liquidity",
            minutes_tbl="rh_minutes", minutes_cursor="rh_minutes", at=191, detail=det, chain="rh",
            block_hashes_tbl="rh_block_hashes", pools_tbl="rh_pools", tokens_tbl="rh_tokens",
            insiders_tbl="rh_insiders", base_prices_tbl="rh_base_prices",
        )
        m_left = conn.execute("SELECT count(*) AS n FROM rh_meta WHERE mint IN (%s, %s)", (TOK_2, TOK_3)).fetchone()["n"]
        k_left = conn.execute("SELECT count(*) AS n FROM rh_v4_keys WHERE pool_id = %s", (PID_2,)).fetchone()["n"]
        v_left = conn.execute("SELECT count(*) AS n FROM rh_v4_tokens WHERE token = %s", (TOK_3,)).fetchone()["n"]
        conn.rollback()
    assert reorg is not None and reorg[0] == 190
    assert m_left == 0 and k_left == 0 and v_left == 0
    assert PID_2 not in RVU._KNOWN and PID_2 not in RVU._ACT


# ==============================================================================
# 10. MED-18: v4 backfill derives timestamps from apply_v4/swaps (not 0x0 logs) & enforces 61m maturity
# ==============================================================================
def test_v4_rpc_backfill_writes_minutes_and_enforces_61m(clean_p1c, monkeypatch):
    t_sw = 1_800_000_000
    t_min = (t_sw // 60) * 60
    sw_log = {
        "address": config.V4_POOL_MANAGER.lower(),
        "blockNumber": hex(50),
        "logIndex": "0x0",
        "transactionHash": "0xa31c" + "55" * 30,
        "blockHash": "0x" + "55" * 32,
        "blockTimestamp": "0x0",  # raw RPC log with ZERO timestamp!
        "topics": [EV4.TOPIC["Swap"], PID_1, _addr_word(BUYER_1)],
        "data": "0x" + abi.encode(["int128", "int128", "uint160", "uint128", "int24", "uint24"],
                                  [-10 ** 17, 10 ** 20, EV4.Q96, 10 ** 20, 0, 3000]).hex(),
    }

    class RawRpc:
        served_last = True
        def get_logs_multi(self, addrs, lo, hi, topics=None):
            return [sw_log] if addrs == [config.V4_POOL_MANAGER.lower()] else []
        def batch(self, calls):
            return [{"timestamp": hex(t_sw)} for _ in calls]

    with transaction() as conn:
        old_min_cur = conn.execute("SELECT detail FROM rh_scan WHERE name = 'rh_minutes'").fetchone()
        conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals) VALUES (%s, 'ETH', 'eth', 18) ON CONFLICT DO NOTHING", (ZERO,))
        conn.execute("INSERT INTO rh_pools (pool_id, token, currency0, currency1, token_is_0, quote_asset, is_pons, kind, indexed, init_block, live_from) "
                     "VALUES (%s, %s, %s, %s, false, %s, false, 'v4', true, 10, 100)", (PID_1, TOK_1, ZERO, TOK_1, ZERO))
        conn.execute("INSERT INTO rh_scan (name, block, detail) VALUES ('rh_minutes', 0, %s) "
                     "ON CONFLICT (name) DO UPDATE SET detail = EXCLUDED.detail", (json.dumps({"through": t_min + 120}),))
        res = EVU.backfill_pool(conn, RawRpc(), ES.spec_for("rh"), {"pool_id": PID_1, "token": TOK_1, "lo": 10}, 99)
        n_min = conn.execute("SELECT count(*) AS n FROM rh_minutes WHERE mint = %s", (TOK_1,)).fetchone()["n"]
        # Test 61m maturity guard on RH backfill_history: young token (30m before through) must NOT get own_dd60!
        young_g = datetime.fromtimestamp(t_min + 120 - 1800, timezone.utc)
        conn.execute("INSERT INTO rh_meta (mint, graduated_at, source) VALUES (%s, %s, 'v4')", (TOK_1, young_g))
        conn.execute("UPDATE rh_minutes SET ts = %s WHERE mint = %s", (young_g, TOK_1))
    try:
        out_h = EVU.backfill_history(ES.spec_for("rh"), rpc=RawRpc())
        with transaction() as conn:
            dd_young = conn.execute("SELECT own_dd60 FROM rh_meta WHERE mint = %s", (TOK_1,)).fetchone()["own_dd60"]
        assert res["swaps"] == 1 and n_min == 1
        assert out_h["outcomes"] == 0 and dd_young is None
    finally:
        with transaction() as conn:
            if old_min_cur is None:
                conn.execute("DELETE FROM rh_scan WHERE name = 'rh_minutes'")
            else:
                conn.execute("UPDATE rh_scan SET detail = %s WHERE name = 'rh_minutes'", (json.dumps(old_min_cur["detail"]),))


# ==============================================================================
# 11. MED-19: evm/v4_facts backoff & fields + evm/v4_universe idle eviction & scalar subquery
# ==============================================================================
def test_ely_v4_facts_backoff_and_v4_universe_eviction(clean_p1c):
    spec = ely.ELY_SPEC
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    old = now - timedelta(hours=10)
    with transaction() as conn:
        conn.execute("INSERT INTO ely_assets (asset, symbol, class, decimals) VALUES (%s, 'HYPE', 'hype', 18) ON CONFLICT DO NOTHING", (ZERO,))
        conn.execute("INSERT INTO ely_v4_tokens (token, status, first_block, first_ts, first_pool) VALUES (%s, 'ok', 100, %s, %s)", (TOK_1, old, PID_1))
        conn.execute("INSERT INTO ely_meta (mint, graduated_at, create_ts, source, curve_known) VALUES (%s, %s, %s, 'v4', 0)", (TOK_1, old, old))
        conn.execute("INSERT INTO ely_pools (pool_id, token, currency0, currency1, token_is_0, quote_asset, is_launchpad, kind, indexed) "
                     "VALUES (%s, %s, %s, %s, false, %s, false, 'v4', true)", (PID_1, TOK_1, ZERO, TOK_1, ZERO))
        conn.execute("INSERT INTO ely_minutes (mint, ts, pool_id, buy_hype, sell_hype, resq_hype, close) VALUES (%s, %s, %s, 50.0, 0, 50.0, 1.0)",
                     (TOK_1, now - timedelta(minutes=2), PID_1))

        # Backoff: due() returns TOK_1, then note_failure hides it for RETRY_H hours!
        assert [c["token"] for c in EVF.due(conn, spec, now=now)] == [TOK_1]
        EVF.note_failure(conn, spec, TOK_1, "no launch found")
        assert EVF.due(conn, spec, now=now) == []

        # write() updates dev_sol, dev_tokens, dev_sold_frac, supply in ely_meta!
        f = {"graduated_at": old, "create_ts": old - timedelta(minutes=2), "creator": BUYER_1, "supply": 1e9,
             "ttg_min": 2.0, "dev_sol": 0.0, "dev_tokens": 5e7, "dev_share": 0.05, "bundle_share": 0.02,
             "dev_hold_share": 0.05, "dev_sold_frac": 0.0, "grad_hhi": 0.25, "curve_known": 1.0,
             "owned": {BUYER_1: 0.05}, "rq0": None}
        assert EVF.write(conn, spec, TOK_1, f) is True
        m = conn.execute("SELECT dev_sol, dev_tokens, dev_sold_frac, supply FROM ely_meta WHERE mint = %s", (TOK_1,)).fetchone()
        assert m["dev_sol"] == 0.0 and m["dev_tokens"] == 5e7 and m["dev_sold_frac"] == 0.0 and m["supply"] == 1e9

        # v4_universe scalar subquery: pending token with 2 pools appears ONCE (no duplicate-producing LEFT JOIN!)
        conn.execute("INSERT INTO ely_v4_tokens (token, status, first_block, first_ts, first_pool) VALUES (%s, 'pending', 100, %s, %s)", (TOK_2, old, PID_1))
        conn.execute("INSERT INTO ely_pools (pool_id, token, currency0, currency1, token_is_0, quote_asset, is_launchpad, kind, indexed, swaps_seen) "
                     "VALUES (%s, %s, %s, %s, false, %s, false, 'v4', false, 5), (%s, %s, %s, %s, false, %s, false, 'v4', false, 7)",
                     ("0xa31c" + "33" * 30, TOK_2, ZERO, TOK_2, ZERO, "0xa31c" + "44" * 30, TOK_2, ZERO, TOK_2, ZERO))
        pend = [r for r in EVU._select_pending_tokens(conn, spec, 50) if r["token"] == TOK_2]
        assert len(pend) == 1 and int(pend[0]["swaps"]) == 12
        conn.rollback()

    # tally(): stale out-of-order bucket ignored + idle pools evicted!
    st = EVU._st(spec)
    st["act"].clear()
    now_s = 1_800_000_000.0
    mk_sw = lambda pid, ts: {
        "address": spec.pool_manager(), "blockNumber": "0x1", "logIndex": "0x0", "transactionHash": "0x1",
        "blockTimestamp": hex(int(ts)), "topics": [EV4.TOPIC["Swap"], pid, _addr_word(BUYER_1)],
        "data": "0x" + abi.encode(["int128", "int128", "uint160", "uint128", "int24", "uint24"],
                                  [-100, 100, EV4.Q96, 10 ** 18, 0, 3000]).hex(),
    }
    EVU.tally(spec, [mk_sw(PID_1, now_s), mk_sw(PID_1, now_s - 3600), mk_sw(PID_2, now_s - 7200)], now_s)
    assert PID_1 in st["act"] and st["act"][PID_1][1] == 1  # stale bucket ignored!
    assert PID_2 not in st["act"]                           # idle pool evicted!


# ==============================================================================
# 12. MED-21: corpus.part_current passes explicit src_dir
# ==============================================================================
def test_corpus_part_current_passes_src_dir(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr("fly_trader.train.mature.part_current", lambda path, *, src_dir=None: seen.append((path, src_dir)) or False)
    fake_part = tmp_path / "2026-12-01" / "part.parquet"
    assert RC.part_current(fake_part) is False
    assert EC.part_current(ely.ELY_SPEC, fake_part) is False
    assert seen[0][1] == RC.MATURE_DIR
    assert seen[1][1] == EC.wallet_skill.dirs(ely.ELY_SPEC)[2]
    assert EC._agg_meta_key_ver(ES.spec_for("rh")) == ("fly_rh_agg", 3)
    assert EC._agg_meta_key_ver(ely.ELY_SPEC) == ("fly_evm_agg", EC.EVM_AGG_VERSION)


# ==============================================================================
# 13. LOW-04: rh/mr_1h entry boundary, no LIMIT 50, rh/mr_train DEV embargo
# ==============================================================================
def test_rh_mr_boundary_embargo_and_no_limit50(clean_p1c):
    # 13a. Entry bar at exact ex_end must NOT enter (en_hi = min(ex_end, sig_end + win_s))
    sig_end = 1_800_000_000
    ex_end = sig_end + 1800
    ts_a = np.array([ex_end, ex_end + 60], dtype=np.int64)
    c_a = np.array([1.0, 1.1], dtype=np.float64)
    rq_a = np.array([10.0, 10.0], dtype=np.float64)
    fr_a = np.array([0.01, 0.01], dtype=np.float64)
    sig = [{"strat": "rsi2_no_trend", "mint": TOK_1, "sig_end": sig_end, "ex_end": ex_end, "entry_px_1h": 1.0}]
    assert mr_1h.simulate_trades_1m({TOK_1: (ts_a, c_a, rq_a, fr_a)}, sig, entry_window_s=3600) == []

    # 13b. latest_current finds a deployable snapshot behind 55 newer non-deployable snapshots (no LIMIT 50)
    ver = mr_1h.data_version()
    with transaction() as conn:
        old_id = conn.execute(
            "INSERT INTO brain_snapshots (kind, path, sha256, note) VALUES (%s, '/tmp/a31c_old.json', %s, %s) RETURNING id",
            (mr_1h.SNAPSHOT_KIND, "a" * 64, json.dumps({"data_version": ver, "deployable": True, "tag": "a31c"})),
        ).fetchone()["id"]
        for i in range(55):
            conn.execute(
                "INSERT INTO brain_snapshots (kind, path, sha256, note) VALUES (%s, %s, %s, %s)",
                (mr_1h.SNAPSHOT_KIND, f"/tmp/a31c_new_{i}.json", f"{i:064x}", json.dumps({"data_version": ver, "deployable": False, "tag": "a31c"})),
            )
        got = mr_1h.latest_current(conn, require_deployable=True)
        conn.rollback()
    assert got is not None and got["id"] == old_id

    # 13c. mr_train embargoes DEV signals by max_hold_h * 3600 before simulation
    src = Path(mr_train.__file__).read_text()
    assert "split_ts - max_hold_h * 3600" in src


# ==============================================================================
# 14. LOW-05 & CLEAN-04: approve_exact bool/post-check, scan_asset(m), virtual_reserves(0), wealth NaN, rpc._batch dict, ELY _v4_state_view
# ==============================================================================
def test_evm_low_edge_cases(clean_p1c):
    # 14a. approve_exact checks _erc20_bool_ok(sim_res) -> resets to 0 on false; checks post-approve allowance >= amount
    rpc = _StubRpc(ADDR_A)
    rpc.allow[(TOK_1, DEST_W)] = 50
    rpc.sim_approve_return = "0x" + _pad32(0)  # non-reverting `false`!
    w = RW.RhWallet(rpc, KEY_A, ADDR_A)
    w.approve_exact(TOK_1, DEST_W, 500)
    # Must have sent approve(0) first, then approve(500)!
    amts = [abi.decode(["address", "uint256"], s.tx.data[4:])[1] for s in rpc.sent]
    assert amts == [0, 500]

    # Post-approve allowance check refuses silent no-op ERC-20 approve
    rpc.update_allow_on_approve = False
    rpc.allow[(TOK_2, DEST_W)] = 0
    with pytest.raises(EW.SendFailed, match="allowance is 0 < 500"):
        w.approve_exact(TOK_2, DEST_W, 500)

    # 14b. scan_asset passes `m` (not `end = m + 60`) to stable_px_fn
    seen_ts = []
    hop = {"pool": "0x" + "b1" * 20, "emitter": "0x" + "b1" * 20, "token0": ZERO, "token1": QUOTE_U, "dec0": 18, "dec1": 6, "token_in": QUOTE_U}
    swap_data = "0x" + ("0" * 64) * 2 + f"{EV4.Q96:064x}" + ("0" * 64) * 3
    m0 = 1_800_000_000 - (1_800_000_000 % 60)
    log_row = {"address": hop["emitter"], "topics": [EPX.SWAP_V3], "data": swap_data, "blockNumber": hex(10), "logIndex": "0x0"}
    with transaction() as conn:
        n_rows = EPX.scan_asset(
            conn, SimpleNamespace(), ES.spec_for("rh"), QUOTE_U, [hop], 1, 20, {},
            lambda blks: {10: float(m0 + 15)},
            logs_by_hop={EPX._hop_key(hop): [log_row]},
            stable_asset="0x" + "ff" * 20,
            stable_px_fn=lambda ts_arg: seen_ts.append(ts_arg) or 0.0005,
        )
        conn.rollback()
    assert n_rows == 1 and seen_ts == [m0]

    # 14c. virtual_reserves returns (0.0, 0.0) when liquidity <= 0 or sqrt_price_x96 <= 0
    assert EV4.virtual_reserves(0, 10 ** 18) == (0.0, 0.0)
    assert EV4.virtual_reserves(EV4.Q96, 0) == (0.0, 0.0)
    assert EV4.virtual_reserves(-1, 100) == (0.0, 0.0)

    # 14d. wealth() guards non-finite px (NaN / inf) without poisoning portfolio wealth
    with transaction() as conn:
        ledger.open_position(conn, book="live_rh", mint=TOK_1, pool=PID_1, qty_raw=10 ** 18, cost_sol=0.1, entry_price=0.05, decision_id=None, fees_sol=0.0)
        wm = EA.wealth(conn, ES.spec_for("rh"), WEI, 0, prices={TOK_1: float("nan")}, resqs={TOK_1: 10.0}, fees={TOK_1: 0.01})
        conn.rollback()
    assert math.isfinite(wm["wealth"]) and wm["wealth"] > 1.0

    # 14e. rpc._batch handles JSON-RPC error dict payload cleanly so rate-limit retry triggers
    attempts = []

    def handler(req):
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(200, json={"jsonrpc": "2.0", "error": {"code": -32005, "message": "rate limit exceeded"}})
        body = json.loads(req.content)
        return httpx.Response(200, json=[{"jsonrpc": "2.0", "id": body[0]["id"], "result": "0x1"}])

    rpc_http = ERPC.EvmChainRpc(ES.spec_for("rh"), url="https://rpc.test")
    rpc_http._client = httpx.Client(transport=httpx.MockTransport(handler))
    old_sleep = time.sleep
    time.sleep = lambda _s: None
    try:
        res_b = rpc_http.batch([("eth_blockNumber", [])])
    finally:
        time.sleep = old_sleep
    assert res_b == ["0x1"] and len(attempts) == 2

    # 14f. CLEAN-04: ELY_SPEC does not point at undefined ELY_V4_STATE_VIEW
    assert ely.ELY_SPEC._v4_state_view is None and ely.ELY_SPEC.v4_state_view() is None


# ==============================================================================
# 15. CLEAN-01: Unification invariants (lp_col, PonsAdapter, Prefetch invalidation, SPOT_MARKET, shims)
# ==============================================================================
def test_clean01_rh_shims_unified_and_prefetch_invalidation():
    rh_spec = ES.spec_for("rh")
    assert rh_spec.lp_col == "is_pons"
    assert ely.ELY_SPEC.lp_col == "is_launchpad"
    assert isinstance(rh_spec.adapter, pons.PonsAdapter)
    assert RSL.SPOT_MARKET is ES.RH_SPOT_MARKET
    assert RPF._STATE is EPF._st(rh_spec)
    assert RVU._ACT is EVU._st(rh_spec)["act"]
    assert RVU._KNOWN is EVU._st(rh_spec)["known"]
    assert RVF._SLOT is EVF._slot_state(rh_spec)
    assert RBT._CACHE is EBT._CACHE
    assert issubclass(RL.RhLiveMirror, EL.EvmLiveMirror)
    assert issubclass(RK.Kyber, EK.Kyber)

    # evm.prefetch.Prefetch.invalidate() clears sels & guards block()/get_logs_multi() with not self.invalidated
    blk_calls = []
    log_calls = []

    class _BaseRpc:
        def block(self, tag, full=False):
            blk_calls.append(tag); return {"number": hex(tag), "timestamp": "0x1", "hash": "0xaa"}
        def get_logs_multi(self, addrs, lo, hi, topics=None):
            log_calls.append((lo, hi)); return []

    pre = EPF.Prefetch(_BaseRpc(), 10, 20, [{"address": TOK_1, "blockNumber": "0x0a", "topics": []}],
                       {10: 999}, [{"address": [TOK_1], "topics": []}], "hypersync", blocks={10: {"hash": "0xbad"}})
    pre.invalidate()
    assert pre.invalidated is True and pre.sels == [] and pre.logs == [] and pre._blocks == {}
    assert pre.block(10)["hash"] == "0xaa" and blk_calls == [10]
    assert pre.get_logs_multi([TOK_1], 10, 10) == [] and log_calls == [(10, 10)]
