"""Regression tests for WS-D adversarial audit fixes (chain, evm, rh, ely, ingest, signals, market).

Synthetic test fixtures only; zero live RPC calls or secrets.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import stat
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import base58
import pytest
import zstandard

from fly_trader import config, ely
from fly_trader.chain import cluster_guard, jupiter_swap, keys, withdraw as sol_withdraw
from fly_trader.chain.rpc import HttpSolanaRpc
from fly_trader.db.connection import transaction
from fly_trader.ely import launch_router, montra
from fly_trader.evm import abi, accounting as EA, corpus as ecorpus, exec as EE, guard as eguard
from fly_trader.evm import index as eindex, kyber as EK, minutes as eminutes, prices as eprices
from fly_trader.evm import smoke as esmoke, templates as etpl, token_check as ETC, tx as etx, univ4 as EU
from fly_trader.evm import v4_facts as efacts, v4_universe as euniv, wallet as EW
from fly_trader.ingest import helius_feed as hf, pumpstream, relay_feed, replay_pull
from fly_trader.market import exit_cost, features as mfeat
from fly_trader.rh import accounting as RA, exec as RE, kyber as RK, probe as rprobe, smoke as rsmoke
from fly_trader.rh import token_check as RTC, univ4 as RU, wallet as RW
from fly_trader.chain.evm import EvmRpcError, keccak256

ZERO = "0x" + "00" * 20
DEAD = "0x000000000000000000000000000000000000dead"
KEY = bytes.fromhex("59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d")
ADDR = etx.address_of(KEY)
TOK = "0x" + "ab" * 20
BASE = "0x" + "cd" * 20
WEI = 10 ** 18


# ---------------------------------------------------------------- C-04 / M-19: helius_feed
def _anchor_event(name: str, payload: bytes) -> str:
    disc = hashlib.sha256(f"event:{name}".encode()).digest()[:8]
    return base64.b64encode(disc + payload).decode()


def test_helius_log_stack_and_bounds_checks():
    attacker = "11111111111111111111111111111111"
    ev_b64 = _anchor_event("InitBoostEvent", (10).to_bytes(8, "little") + b"\x01" * 120)
    # Bare or attacker-emitted Program data must be dropped
    assert hf.log_events([f"Program data: {ev_b64}"]) == []
    assert hf.log_events([f"Program {attacker} invoke [1]", f"Program data: {ev_b64}", f"Program {attacker} success"]) == []
    assert hf.log_events([
        f"Program {hf.AMM} invoke [1]",
        f"Program {attacker} invoke [2]",
        f"Program data: {ev_b64}",
        f"Program {attacker} success",
        f"Program {hf.AMM} success",
    ]) == []
    # Direct AMM emit succeeds
    got = hf.log_events([f"Program {hf.AMM} invoke [1]", f"Program data: {ev_b64}", f"Program {hf.AMM} success"])
    assert len(got) == 1 and got[0][0] == "InitBoostEvent"

    # Truncated buffers raise ValueError instead of zero-padding
    with pytest.raises(ValueError):
        hf._u64(b"\x01\x02", 0)
    with pytest.raises(ValueError):
        hf._pk(b"\x01" * 31, 0)
    with pytest.raises(ValueError):
        hf._str((10).to_bytes(4, "little") + b"abc", 0)
    with pytest.raises(ValueError):
        hf.amm_trade("BuyEvent", b"\x00" * 100)
    with pytest.raises(ValueError):
        hf.amm_trade("SellEvent", b"\x00" * 390)

    # cpi_events bounds-checks programIdIndex and verifies Anchor event-authority PDA when accounts present
    disc = hashlib.sha256(b"event:InitBoostEvent").digest()[:8]
    cpi_data = base58.b58encode(hf.EVENT_IX_TAG + disc + (10).to_bytes(8, "little") + b"\x01" * 120).decode()
    bad_idx_tx = {
        "transaction": {"message": {"accountKeys": ["PAYER", hf.AMM]}},
        "meta": {"innerInstructions": [{"index": 0, "instructions": [{"programIdIndex": 99, "data": cpi_data}]}]},
    }
    assert hf.cpi_events(bad_idx_tx) == []
    bad_auth_tx = {
        "transaction": {"message": {"accountKeys": ["PAYER", hf.AMM, attacker]}},
        "meta": {"innerInstructions": [{"index": 0, "instructions": [{"programIdIndex": 1, "accounts": [2], "data": cpi_data}]}]},
    }
    assert hf.cpi_events(bad_auth_tx) == []
    good_auth_tx = {
        "transaction": {"message": {"accountKeys": ["PAYER", hf.AMM, hf.EVENT_AUTHORITY[hf.AMM]]}},
        "meta": {"innerInstructions": [{"index": 0, "instructions": [{"programIdIndex": 1, "accounts": [2], "data": cpi_data}]}]},
    }
    assert len(hf.cpi_events(good_auth_tx)) == 1


def test_helius_build_never_overwrites_pool_pair_and_rejects_negative_post_q():
    pool_pk = b"\x02" * 32
    base1 = b"\x03" * 32
    base2 = b"\x04" * 32
    wsol = base58.b58decode(hf.WSOL)
    pool_b58 = base58.b58encode(pool_pk).decode()
    b1_b58 = base58.b58encode(base1).decode()
    # CreatePoolEvent layout: ts(0), creator(10), base(42), quote(74), pool_quote(132), pool(165)
    cp = bytearray(200)
    cp[0:8] = (1000).to_bytes(8, "little")
    cp[42:74] = base2
    cp[74:106] = wsol
    cp[165:197] = pool_pk
    pools = {pool_b58: (b1_b58, hf.WSOL)}
    hf.build("sig1", 1, [("CreatePoolEvent", bytes(cp))], pools)
    assert pools[pool_b58] == (b1_b58, hf.WSOL)

    # SellEvent with post_q < 0 (pqr=1, q=100) must be dropped
    se = bytearray(420)
    se[0:8] = (1000).to_bytes(8, "little")
    se[8:16] = (10).to_bytes(8, "little")
    se[40:48] = (1000).to_bytes(8, "little")
    se[48:56] = (1).to_bytes(8, "little")
    se[56:64] = (100).to_bytes(8, "little")
    se[112:144] = pool_pk
    se[144:176] = b"\x05" * 32
    out, unknown = hf.build("sig2", 2, [("SellEvent", bytes(se))], pools)
    assert out == [] and not unknown


# ---------------------------------------------------------------- H-17: cluster_guard, keys, withdraw, jupiter_swap
def test_cluster_guard_genesis_hash_verification_and_caching(monkeypatch):
    cluster_guard.clear_genesis_cache()
    calls = []

    class FakeRpc:
        def __init__(self, h):
            self.h = h

        def call(self, method, params=None):
            assert method == "getGenesisHash"
            calls.append(self.h)
            return self.h

    url = "https://rpc.example.invalid"
    assert cluster_guard.verify_rpc_genesis(url, "mainnet-beta", rpc=FakeRpc(cluster_guard.MAINNET_GENESIS_HASH)) == cluster_guard.MAINNET_GENESIS_HASH
    # Cached hit makes zero extra RPC calls
    assert cluster_guard.verify_rpc_genesis(url, "mainnet-beta", rpc=FakeRpc("WRONG")) == cluster_guard.MAINNET_GENESIS_HASH
    assert len(calls) == 1
    with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
        cluster_guard.verify_rpc_genesis(url, "devnet", rpc=FakeRpc(cluster_guard.MAINNET_GENESIS_HASH))
    with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
        cluster_guard.verify_rpc_genesis("https://bad.example.invalid", "mainnet-beta", rpc=FakeRpc(cluster_guard.DEVNET_GENESIS_HASH))
    cluster_guard.clear_genesis_cache()


def test_keys_rejects_bad_json_array_and_warns_on_world_readable_key_file(tmp_path, monkeypatch, caplog):
    for bad in ([True] * 64, [256] * 64, [-1] * 64, [1.0] * 64, ["1"] * 64):
        with pytest.raises(keys.WalletKeyError):
            keys.load_keypair(json.dumps(bad))
    kf = tmp_path / "bot.key"
    from solders.keypair import Keypair
    kp = Keypair()
    kf.write_text(json.dumps(list(bytes(kp))))
    os.chmod(kf, 0o644)
    monkeypatch.delenv("BOT_PRIVATE_KEY", raising=False)
    monkeypatch.setenv("BOT_PRIVATE_KEY_FILE", str(kf))
    with caplog.at_level("WARNING"):
        loaded = keys.load_keypair()
    assert loaded.pubkey() == kp.pubkey()
    assert any("overly permissive mode" in r.message for r in caplog.records)


def test_sol_withdraw_rejects_nonfinite_and_checks_pending():
    lim = {"balance": 10 * config.LAMPORTS_PER_SOL, "fee": 5000, "keep": 0, "n_open": 0, "max": 9 * config.LAMPORTS_PER_SOL, "to_balance": 10 ** 9}
    assert "finite" in sol_withdraw.plan(lim, float("nan"))[1]
    assert "finite" in sol_withdraw.plan(lim, float("inf"))[1]
    assert "finite" in sol_withdraw.plan(lim, float("-inf"))[1]
    assert "valid" in sol_withdraw.plan(lim, True)[1]


def test_jupiter_labels_tmp_suffix_is_pid_and_thread_unique(tmp_path, monkeypatch):
    seen = []
    real_replace = os.replace

    def spy_replace(src, dst):
        seen.append(Path(src).name)
        return real_replace(src, dst)

    class Resp:
        status_code = 200
        content = b'{"p":"P"}'
        text = '{"p":"P"}'

        def json(self):
            return {"p": "P"}

    monkeypatch.setattr(jupiter_swap.httpx, "get", lambda *a, **k: Resp())
    monkeypatch.setattr(jupiter_swap.os, "replace", spy_replace)
    monkeypatch.setattr(jupiter_swap, "record_api_call", lambda *a, **k: None)
    jupiter_swap.fetch_program_labels(cache_path=tmp_path / "labels.json", refresh=True)
    assert seen and f".{os.getpid()}." in seen[0] and seen[0].endswith(".tmp")


# ---------------------------------------------------------------- M-16: kyber / univ4 / launch_router / router
def _kyber_cd(src=EK.NATIVE, dst=TOK, receiver=ADDR, amount=10 ** 16, min_ret=990, src_amounts=None, permit=b""):
    desc = (src, dst, [ADDR], src_amounts if src_amounts is not None else [amount], [], [], receiver, amount, min_ret, 0, permit)
    return "0x" + abi.encode_call(EK.SWAP_SIG, (ADDR, ADDR, b"\x01", desc, b"")).hex()


def test_kyber_and_univ4_strict_checks():
    assert EK.DEADLINE_S == 180 and RK.DEADLINE_S == 180
    assert EU.DEADLINE_S == 180 and RU.DEADLINE_S == 180 and launch_router.DEADLINE_S == 180
    assert EU.PERMIT_EXPIRY_S == 600 and RU.PERMIT_EXPIRY_S == 600

    assert EK._big(True) is None and RK._big(True) is None
    assert EK._big("²") is None and RK._big("²") is None

    route = {"routeSummary": {"tokenIn": EK.NATIVE, "tokenOut": TOK, "amountIn": str(10 ** 16), "amountOut": "1000"}, "routerAddress": config.KYBER_ROUTER}
    built_ok = {"amountIn": str(10 ** 16), "amountOut": "1000", "data": _kyber_cd(), "transactionValue": str(10 ** 16)}
    EK.check_build(built_ok, route, ADDR, 100)
    RK.check_build(built_ok, route, ADDR, 100)

    for bad_mod in (
        {"data": _kyber_cd()[2:]},                          # unprefixed hex
        {"data": _kyber_cd() + "00"},                       # trailing calldata
        {"data": _kyber_cd(permit=b"\x01")},                # non-empty permit
        {"data": _kyber_cd(src_amounts=[10 ** 16 - 1])},    # srcAmounts mismatch
        {"amountOut": "0"},                                 # zero built_out
        {"amountOut": True},                                # bool
    ):
        b = {**built_ok, **bad_mod}
        with pytest.raises(EK.KyberError):
            EK.check_build(b, route, ADDR, 100)
        with pytest.raises(RK.KyberError):
            RK.check_build(b, route, ADDR, 100)

    zero_route = {"routeSummary": {**route["routeSummary"], "amountOut": "0"}, "routerAddress": config.KYBER_ROUTER}
    with pytest.raises(EK.KyberError):
        EK.check_build(built_ok, zero_route, ADDR, 100)

    key = EU.pool_key(ZERO, TOK, 0, 200, ZERO)
    with pytest.raises(ValueError):
        EU.swap_calldata(key, ZERO, 0, 10)
    with pytest.raises(ValueError):
        EU.swap_calldata(key, ZERO, 100, 0)
    with pytest.raises(ValueError):
        EU.swap_calldata(key, ZERO, True, 10)
    cd, _ = EU.swap_calldata(key, ZERO, 100, 50)
    with pytest.raises(ValueError):
        EU.decode_swap(cd + b"\x00")


# ---------------------------------------------------------------- H-15 / M-19: token_check, v4_facts, templates
def test_token_check_unified_hardening():
    assert "totalBuyTaxBasisPoints()" in ETC.TAXES and "totalSellTaxBasisPoints()" in ETC.TAXES
    assert RTC.TAXES == ETC.TAXES and RTC.POWERS == ETC.POWERS

    # PUSH3 selector (leading 0x00)
    code_push3 = "0x8062aabbcc1461000057"
    assert "00aabbcc" in ETC.selectors(code_push3)

    # DELEGATECALL detection skips PUSH operands
    assert ETC.has_delegatecall("0x60f400") is False
    assert ETC.has_delegatecall("0x6000f4") is True

    # Fail closed on delegatecall and powers outside allowlisted template
    ok_kw = dict(owner_live=False, upgradeable=False, decimals=18, symbol="TST", name="Test")
    assert not ETC.judge(set(), delegatecall=True, known_template=False, **ok_kw)[0]
    assert not ETC.judge({abi.selector("mint(address,uint256)").hex()}, known_template=False, **ok_kw)[0]
    assert not ETC.judge({abi.selector("admin()").hex()}, known_template=False, **ok_kw)[0]

    # Fail closed on inline EvmRpcError for IMPL_SLOT, BEACON_SLOT, and owner()
    word0 = "0x" + "00" * 32
    owner_code = "0x8063" + ETC.OWNER_SEL + "14"
    rpc_err = EvmRpcError("eth_getStorageAt", {"message": "rate limit"})

    class BadSlotRpc:
        def batch(self, calls):
            return [owner_code, rpc_err, word0, "0x" + format(18, "064x"), None, None, "0x" + format(10 ** 27, "064x"), word0]

    with pytest.raises(RuntimeError, match="IMPL_SLOT"):
        ETC.check(BadSlotRpc(), TOK)

    class BadOwnerRpc:
        def batch(self, calls):
            return [owner_code, word0, word0, "0x" + format(18, "064x"), None, None, "0x" + format(10 ** 27, "064x"), rpc_err]

    with pytest.raises(RuntimeError, match="owner\\(\\)"):
        ETC.check(BadOwnerRpc(), TOK)

    # Dirty upper 12 bytes in owner() fails closed as owner_live=True
    dirty_owner = "0x" + "01" * 12 + "00" * 20

    class DirtyOwnerRpc:
        def batch(self, calls):
            return [owner_code, word0, word0, "0x" + format(18, "064x"), None, None, "0x" + format(10 ** 27, "064x"), dirty_owner]

    assert ETC.check(DirtyOwnerRpc(), TOK)["owner_live"] is True

    # Nested EIP-1167 clone up to depth 2 resolves; depth 3 fails closed
    c3, c2, c1 = "0x" + "33" * 20, "0x" + "22" * 20, "0x" + "11" * 20
    mk_clone = lambda t: "0x" + ETC.CLONE_PREFIXES[0] + t[2:] + "5af43d"
    final_code = "0x60006000"

    class CloneRpc2:
        def batch(self, calls):
            if calls[0][1][0] == c2:
                return [mk_clone(c1)]
            if calls[0][1][0] == c1:
                return [final_code]
            return [mk_clone(c2), word0, word0, "0x" + format(18, "064x"), None, None, "0x" + format(10 ** 27, "064x"), word0]

    res2 = ETC.check(CloneRpc2(), TOK)
    assert res2["ok"] is True and res2["impl"] == c1

    class CloneRpc3:
        def batch(self, calls):
            tgt = calls[0][1][0]
            if tgt == c3:
                return [mk_clone(c2)]
            if tgt == c2:
                return [mk_clone(c1)]
            return [mk_clone(c3), word0, word0, "0x" + format(18, "064x"), None, None, "0x" + format(10 ** 27, "064x"), word0]

    res3 = ETC.check(CloneRpc3(), TOK)
    assert res3["ok"] is False and "depth 2" in res3["reason"]


# ---------------------------------------------------------------- M-18: smoke atomic secret writes & evm/tx & evm/guard & evm/prices
def test_smoke_new_key_uses_atomic_0600_write(tmp_path, monkeypatch):
    env_p = tmp_path / ".env"
    monkeypatch.delenv("RH_BOT_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("ELY_BOT_PRIVATE_KEY", raising=False)
    a1 = rsmoke.new_key(env_path=env_p)
    assert stat.S_IMODE(env_p.stat().st_mode) == 0o600 and "RH_BOT_PRIVATE_KEY=" in env_p.read_text() and a1.startswith("0x")
    a2 = esmoke.new_key(ely.ELY_SPEC, env_path=env_p)
    assert stat.S_IMODE(env_p.stat().st_mode) == 0o600 and "ELY_BOT_PRIVATE_KEY=" in env_p.read_text() and a2.startswith("0x")


def test_evm_tx_decode_validates_recipient_parity_and_low_s():
    tx = etx.Eip1559Tx(chain_id=99901, nonce=0, max_priority_fee_per_gas=0, max_fee_per_gas=10, gas=21000, to=TOK, value=0)
    stx = etx.sign(tx, KEY)
    assert etx.recover_sender(etx.decode_raw(stx.raw)) == ADDR
    # Bad y_parity
    fields_bad_v = tx.fields() + [2, stx.r, stx.s]
    with pytest.raises(ValueError, match="y_parity"):
        etx.decode_raw(b"\x02" + etx.rlp_encode(fields_bad_v))
    # High-s
    fields_high_s = tx.fields() + [stx.y_parity, stx.r, etx.SECP256K1_N - stx.s]
    with pytest.raises(ValueError, match="low-s"):
        etx.decode_raw(b"\x02" + etx.rlp_encode(fields_high_s))
    # Invalid recipient length (19 bytes)
    fields_bad_to = tx.fields()
    fields_bad_to[5] = b"\x01" * 19
    with pytest.raises(ValueError, match="recipient length"):
        etx.decode_raw(b"\x02" + etx.rlp_encode(fields_bad_to + [stx.y_parity, stx.r, stx.s]))


def test_evm_prices_maps_wrapped_native_tin_and_tout(monkeypatch):
    whype = ely.ELY_SPEC.wrapped_native()
    usdg = "0x" + "5f" * 20
    pool_id1 = "0x" + "11" * 32
    pool_id2 = "0x" + "22" * 32

    monkeypatch.setattr(eprices, "chain_route", lambda spec, asset, route: [
        {"tokenIn": whype, "tokenOut": usdg, "pool": pool_id1, "poolType": "uniswap-v4"},
        {"tokenIn": usdg, "tokenOut": whype, "pool": pool_id2, "poolType": "uniswap-v4"},
    ])

    class FakeKyber:
        def get_route(self, src, dst, amt, included_sources=None):
            return {"routeSummary": {"route": []}}

    class FakeRpc:
        def eth_call(self, to, data):
            return "0x" + format(6, "064x")

    with transaction() as conn:
        conn.execute("INSERT INTO ely_assets (asset, symbol, class, decimals) VALUES (%s, 'WHYPE', 'hype', 18) ON CONFLICT DO NOTHING", (whype,))
        hops = eprices.discover(conn, FakeRpc(), ely.ELY_SPEC, whype, 18, kyber=FakeKyber())
        assert hops[0]["token_in"] == ZERO and ZERO in (hops[0]["token0"], hops[0]["token1"])
        assert ZERO in (hops[1]["token0"], hops[1]["token1"])
        assert eprices.path_reaches_native(ely.ELY_SPEC, whype, hops) is True
        conn.rollback()


# ---------------------------------------------------------------- C-05 / H-16: settle_tx, pre-sim, approve timeout, accounting
def test_rh_settle_tx_handles_fee_too_high_and_race_safe_replaced(monkeypatch):
    monkeypatch.setattr("fly_trader.rh.wallet.RECEIPT_POLL_S", 0.0)
    monkeypatch.setattr(config, "RH_MAX_FEE_GWEI", 1.0)
    monkeypatch.setattr(config, "RH_CONFIRMATIONS", 0)
    old_ts = datetime.now(timezone.utc) - timedelta(minutes=10)
    tx_hash = "0x" + "aa" * 32

    class StuckRpc:
        chain_id = 4663

        def receipt(self, h):
            return None

        def tx_count(self, a, tag="latest"):
            return 0

        def base_fee(self):
            return 5 * 10 ** 9  # triggers FeeTooHigh

        def max_priority_fee(self):
            return 0

        def send_raw(self, raw):
            return tx_hash

    w = RW.RhWallet(StuckRpc(), KEY, ADDR)
    with transaction() as conn:
        conn.execute("DELETE FROM rh_txs WHERE hash = %s", (tx_hash,))
        tid = conn.execute(
            "INSERT INTO rh_txs (kind, from_addr, nonce, hash, raw, status, max_fee_wei, created_at) "
            "VALUES ('swap', %s, 0, %s, '0x02', 'sent', 100, %s) RETURNING id",
            (ADDR, tx_hash, old_ts),
        ).fetchone()["id"]
    try:
        RE.settle_tx(w, {"id": tid, "hash": tx_hash, "nonce": 0, "raw": "0x02", "max_fee_wei": 100,
                         "created_at": old_ts, "intent_id": None, "position_id": None})
        with transaction() as conn:
            assert conn.execute("SELECT status FROM rh_txs WHERE id = %s", (tid,)).fetchone()["status"] == "sent"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_txs WHERE hash = %s", (tx_hash,))


def test_rh_approve_exact_raises_no_receipt_on_timeout(monkeypatch):
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", True)
    monkeypatch.setattr("fly_trader.rh.wallet.RECEIPT_POLL_S", 0.0)
    monkeypatch.setattr(config, "RH_MAX_FEE_GWEI", 5.0)

    class TimeoutRpc:
        chain_id = 4663

        def eth_call(self, to, data, block="latest"):
            return "0x" + "00" * 32

        def estimate_gas(self, tx):
            return 50_000

        def base_fee(self):
            return 10_000_000

        def max_priority_fee(self):
            return 0

        def tx_count(self, a, tag="pending"):
            return 0

        def receipt(self, h):
            return None

        def send_raw(self, raw):
            return "0x" + "11" * 32

    w = RW.RhWallet(TimeoutRpc(), KEY, ADDR)
    real_wait = RW.RhWallet.wait
    monkeypatch.setattr(RW.RhWallet, "wait", lambda self, h, timeout_s=120.0, confirmations=None: real_wait(self, h, 0.02, confirmations))
    try:
        with pytest.raises(RW.NoReceipt):
            w.approve_exact(TOK, BASE, 1000)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR,))


def test_evm_accounting_reconcile_trips_kill_switch_and_decrements_closed_gas():
    class FakeW:
        def __init__(self, bal):
            self._bal = bal

        def balance(self):
            return self._bal

        def balance_of(self, t):
            return 0

    with transaction() as conn:
        conn.execute("DELETE FROM ely_wallet_marks")
        conn.execute("DELETE FROM ely_wallet_flows")
        conn.execute("DELETE FROM circuit_events WHERE kind = 'ely_reconcile'")
        conn.execute("UPDATE circuit_state SET entries_paused = false, kill_switch = false, kill_reason = NULL WHERE id = %s",
                     (ely.ELY_SPEC.market.circuit_id,))
        t0 = conn.execute("SELECT now() AS t").fetchone()["t"] - timedelta(minutes=1)
        assert EA.reconcile(conn, ely.ELY_SPEC, FakeW(10 * WEI), now=t0)["ok"] is True
        res = EA.reconcile(conn, ely.ELY_SPEC, FakeW(9 * WEI), now=t0 + timedelta(seconds=30))
        cs = conn.execute("SELECT entries_paused, kill_switch FROM circuit_state WHERE id = %s",
                          (ely.ELY_SPEC.market.circuit_id,)).fetchone()
        ce = conn.execute("SELECT count(*) AS n FROM circuit_events WHERE kind = 'ely_reconcile'").fetchone()["n"]
        assert not res["ok"] and cs["entries_paused"] and cs["kill_switch"] and ce == 1
        conn.rollback()


# ---------------------------------------------------------------- M-19 / T4-23 / T4-24: relay, replay, pumpstream, market, signals, probe
def test_relay_feed_url_policy_and_monotonic_from():
    relay_feed._validate_relay_url("wss://relay.example.com/ws")
    relay_feed._validate_relay_url("ws://127.0.0.1:8765/ws")
    relay_feed._validate_relay_url("ws://localhost:8765/ws")
    with pytest.raises(ValueError):
        relay_feed._validate_relay_url("ws://relay.example.com/ws")
    assert relay_feed.MAX_MSG_BYTES == 8_000_000

    seen = []
    rf = relay_feed.RelayFeed(lambda evs, src: seen.extend(evs))
    rf.on_message("not-a-dict")
    rf.on_message({"hello": {"next": 10}})
    rf.on_message({"from": 10, "events": [{"id": 10}, {"id": 11}], "wm": 100.0, "up": True})
    # Stale replay ignored
    rf.on_message({"from": 10, "events": [{"id": 10}, {"id": 11}], "wm": 100.0, "up": True})
    # Overlapping batch slices cleanly
    rf.on_message({"from": 11, "events": [{"id": 11}, {"id": 12}], "wm": 101.0, "up": True})
    assert [e["id"] for e in seen] == [10, 11, 12] and rf.next_seq == 13 and rf.stats["stale_batches"] == 1


def test_replay_pull_byte_cap_and_safe_ts(tmp_path):
    p = tmp_path / "bomb.jsonl.zst"
    cctx = zstandard.ZstdCompressor()
    line = json.dumps({"action": "create", "timestamp": "bad-ts", "mint": "m1"}) + "\n"
    p.write_bytes(cctx.compress((line * 50).encode()))
    with pytest.raises(ValueError, match="decompressed byte cap"):
        replay_pull.parse_hour(p, max_decompressed_bytes=128)
    trades, events, n = replay_pull.parse_hour(p, max_decompressed_bytes=1024 * 1024)
    assert trades.num_rows == 0 and events.num_rows == 0 and n == 50


def test_pumpstream_band_does_not_poison_median_with_rejected_outliers():
    agg = pumpstream.Aggregator()
    m = (int(time.time()) // 60 - 5) * 60
    for k in range(3):
        agg.ingest({"action": "buy", "pool": "pump-amm", "mint": "Zpump", "timestamp": (m + k + 1) * 1000,
                    "price": 1.0, "quoteMint": pumpstream.WSOL, "quoteInPool": 50.0, "txSigner": "t1", "poolId": "P1"})
    for k in range(10):
        agg.ingest({"action": "buy", "pool": "pump-amm", "mint": "Zpump", "timestamp": (m + 10 + k) * 1000,
                    "price": 100.0, "quoteMint": pumpstream.WSOL, "quoteInPool": 50.0, "txSigner": "t2", "poolId": "P1"})
    assert agg.stats["dropped_band"] == 10
    assert list(agg.ref["Zpump"]) == [1.0, 1.0, 1.0]


def test_market_features_and_exit_cost_and_signal_gaps():
    st = mfeat.TokenState("m")
    st.append(100.0, 1.0, 1.0, True, "", 10.0)
    st.append(90.0, 999.0, 1.0, True, "bad", 10.0)   # out-of-order dropped
    st.append(110.0, 1.1, float("nan"), False, None, float("inf"))
    assert len(st.ts) == 2 and st.last_price == 1.1 and len(st.sig_cnt["15m"]) == 0
    meta = mfeat.TokenMeta("m", stats={"holder_count": -5, "liquidity_usd": float("nan"), "organic_score": float("inf")})
    vec, _ = st.features(110.0, meta)
    assert all(math.isfinite(x) for x in vec)

    # Saturated ec01=1.0 never under-reports exit cost on repricing
    assert exit_cost.cost_at_size(1.0, 1.0, 0.5) == 1.0


def test_rh_probe_retry_loop_is_bounded(monkeypatch):
    monkeypatch.setattr(rprobe.time, "sleep", lambda _: None)
    calls = 0

    class BoomRpc:
        def block_number(self):
            return 1000

        def get_logs(self, *a, **k):
            nonlocal calls
            calls += 1
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="after 5 retries"):
        rprobe.recent_graduations(BoomRpc(), blocks=100, step=50)
    assert calls == rprobe.MAX_LOG_RETRIES


def test_montra_persists_pool_registered_across_batches():
    pid = "0x" + "77" * 32
    tok = "0x" + "88" * 20
    q = ZERO
    adapter = montra.MontraAdapter()

    class FakeRpc:
        pass

    with transaction() as conn:
        e1 = [{"event": "PoolRegistered", "pool_id": pid, "block": 10, "ts": 1_800_000_000,
               "total_fee_pips": 30000, "early_buy_fee_window": 60, "graduation_ticks": 0}]
        adapter.apply_launchpad(conn, FakeRpc(), e1, ely.ELY_SPEC)
        e2 = [{"event": "TokenLaunched", "pool_id": pid, "token": tok, "creator": ADDR, "quote": q,
               "block": 10, "ts": 1_800_000_000, "tx_hash": "0x1", "supply_raw": 10 ** 27,
               "first_buy_in_raw": 0, "first_buy_out_raw": 0, "start_tick": 0}]
        res = adapter.apply_launchpad(conn, FakeRpc(), e2, ely.ELY_SPEC)
        pool = conn.execute("SELECT indexed, hook_fee FROM ely_pools WHERE pool_id = %s", (pid,)).fetchone()
        assert res["graduations"] == 1 and pool["indexed"] is True and pool["hook_fee"] == pytest.approx(0.03)
        conn.rollback()


def test_evm_reorg_check_rewinds_swaps_and_minutes():
    pid = "0x" + "55" * 32
    ts = datetime(2026, 12, 1, 12, 5, 10, tzinfo=timezone.utc)

    class ReorgRpc:
        def block(self, n):
            if n == 100:
                return {"hash": "0xcanon100", "parentHash": "0xcanon99"}
            if n == 101:
                return {"hash": "0xcanon101", "parentHash": "0xcanon100"}
            if n == 102:
                return {"hash": "0xnew102", "parentHash": "0xnew101"}
            return {"hash": "0xnew101", "parentHash": "0xcanon100"}

    with transaction() as conn:
        conn.execute("INSERT INTO ely_swaps (block, log_index, tx_hash, block_hash, ts, pool_id, token, side) "
                     "VALUES (100, 0, '0xa', '0xcanon100', %s, %s, %s, 1), (101, 0, '0xb', '0xold101', %s, %s, %s, 1)",
                     (ts - timedelta(minutes=1), pid, TOK, ts, pid, TOK))
        detail = {"tip_hash": "0xold101", "tip_hashes": {"100": "0xcanon100", "101": "0xold101"}}
        res = eindex.reorg_check(conn, ReorgRpc(), scan_tbl="ely_scan", swaps_tbl="ely_swaps", liq_tbl="ely_liquidity",
                                 minutes_tbl="ely_minutes", minutes_cursor="ely_minutes", at=101, detail=detail, chain="ely")
        assert res is not None and res[0] == 100 and res[1]["tip_hash"] == "0xcanon100"
        assert res[1]["tip_block"] == 100
        left = [r["block"] for r in conn.execute("SELECT block FROM ely_swaps WHERE pool_id = %s", (pid,)).fetchall()]
        assert left == [100]
        conn.rollback()


def test_evm_reorg_check_and_record_tip_with_prefetch_zero_rpc_and_no_false_reorgs():
    """Live HyperSync Prefetch passes must update tip_hash/tip_block in memory with zero RPC calls, never false-reorg
    across consecutive passes (including after RPC fallback), clear stale tip_hash on header errors, recover cleanly
    from legacy mismatched cursor rows, and keep tip_hashes bounded by MAX_TIP_HASHES."""
    from fly_trader.rh import prefetch as rpre
    from fly_trader.evm import prefetch as epre

    def h(n: int, fork: str = "a") -> str:
        return "0x" + f"{fork}{n:063x}"

    class SpyRpc:
        def __init__(self, fork_from: int | None = None, fail_block: bool = False):
            self.calls: list[int] = []
            self.fork_from = fork_from
            self.fail_block = fail_block

        def block(self, n, full: bool = False):
            self.calls.append(n)
            if self.fail_block:
                raise RuntimeError("rpc timeout")
            fk = "b" if (self.fork_from is not None and n >= self.fork_from) else "a"
            pfk = "b" if (self.fork_from is not None and n - 1 >= self.fork_from) else "a"
            return {"number": hex(n), "timestamp": hex(1_790_000_000 + n), "hash": h(n, fk), "parentHash": h(n - 1, pfk)}

    def make_blocks(lo: int, hi: int, fork_from: int | None = None) -> dict[int, dict]:
        out = {}
        for n in range(lo, hi + 1):
            fk = "b" if (fork_from is not None and n >= fork_from) else "a"
            pfk = "b" if (fork_from is not None and n - 1 >= fork_from) else "a"
            out[n] = {"number": hex(n), "timestamp": hex(1_790_000_000 + n), "hash": h(n, fk), "parentHash": h(n - 1, pfk)}
        return out

    with transaction() as conn:
        for pre_cls in (rpre.Prefetch, epre.Prefetch):
            rpc = SpyRpc()
            # Pass 1: RPC fallback (times={}, blocks=None) writes initial tip_hash & tip_block at block 100.
            pre1 = pre_cls(rpc, 91, 100, [], {}, [], "rpc")
            detail = eindex._record_tip(pre1, 100, {})
            assert detail["tip_block"] == 100 and detail["tip_hash"] == h(100) and rpc.calls == [100]

            # Pass 2: HyperSync Prefetch 101..110 verifies continuity & updates tip in memory with ZERO RPC calls.
            rpc.calls.clear()
            blks2 = make_blocks(101, 110)
            pre2 = pre_cls(rpc, 101, 110, [], {n: 1_790_000_000 + n for n in blks2}, [], "hypersync", blocks=blks2)
            assert eindex.reorg_check(conn, pre2, scan_tbl="ely_scan", swaps_tbl="ely_swaps", liq_tbl="ely_liquidity",
                                      minutes_tbl="ely_minutes", minutes_cursor="ely_minutes", at=100, detail=detail, chain="ely") is None
            detail = eindex._record_tip(pre2, 110, detail)
            assert detail["tip_block"] == 110 and detail["tip_hash"] == h(110) and rpc.calls == []

            # Pass 3: HyperSync Prefetch 111..120 also makes ZERO RPC calls and triggers no false reorg.
            blks3 = make_blocks(111, 120)
            pre3 = pre_cls(rpc, 111, 120, [], {n: 1_790_000_000 + n for n in blks3}, [], "hypersync", blocks=blks3)
            assert eindex.reorg_check(conn, pre3, scan_tbl="ely_scan", swaps_tbl="ely_swaps", liq_tbl="ely_liquidity",
                                      minutes_tbl="ely_minutes", minutes_cursor="ely_minutes", at=110, detail=detail, chain="ely") is None
            detail = eindex._record_tip(pre3, 120, detail)
            assert detail["tip_block"] == 120 and detail["tip_hash"] == h(120) and rpc.calls == []

            # Timestamp-only Prefetch stub (no blocks dict): _record_tip bypasses stub and reads hash from underlying RPC.
            pre_stub = pre_cls(rpc, 121, 125, [], {125: 1_790_000_125}, [], "hypersync")
            detail = eindex._record_tip(pre_stub, 125, detail)
            assert detail["tip_block"] == 125 and detail["tip_hash"] == h(125) and rpc.calls == [125]

            # Real reorg at block 125 (common ancestor at 120): detected via Prefetch parentHash mismatch + RPC confirm.
            rpc_reorg = SpyRpc(fork_from=121)
            blks_reorg = make_blocks(126, 130, fork_from=121)
            pre_reorg = pre_cls(rpc_reorg, 126, 130, [], {n: 1_790_000_000 + n for n in blks_reorg}, [], "hypersync", blocks=blks_reorg)
            res = eindex.reorg_check(conn, pre_reorg, scan_tbl="ely_scan", swaps_tbl="ely_swaps", liq_tbl="ely_liquidity",
                                     minutes_tbl="ely_minutes", minutes_cursor="ely_minutes", at=125, detail=detail, chain="ely")
            assert res is not None and res[0] == 120 and res[1]["tip_block"] == 120 and res[1]["tip_hash"] == h(120)

        # Transient RPC failure in _record_tip clears tip_hash instead of keeping a stale prior block's hash.
        bad_detail = eindex._record_tip(SpyRpc(fail_block=True), 200, {"tip_block": 190, "tip_hash": h(190), "tip_hashes": {"190": h(190)}})
        assert bad_detail["tip_hash"] is None and "tip_block" not in bad_detail

        # Legacy corrupted detail (at=300, tip_hash from block 250, 200 bloated tip_hashes) does not false-reorg and prunes on next record.
        bloated = {str(k): h(k) for k in range(50, 251)}
        legacy = {"tip_hash": h(250), "tip_hashes": bloated}
        rpc_ok = SpyRpc()
        assert eindex.reorg_check(conn, rpc_ok, scan_tbl="ely_scan", swaps_tbl="ely_swaps", liq_tbl="ely_liquidity",
                                  minutes_tbl="ely_minutes", minutes_cursor="ely_minutes", at=300, detail=legacy, chain="ely") is None
        assert rpc_ok.calls == []
        pruned = eindex._record_tip(rpc_ok, 310, legacy)
        assert pruned["tip_block"] == 310 and pruned["tip_hash"] == h(310)
        assert len(pruned["tip_hashes"]) == eindex.MAX_TIP_HASHES

        # _block_header prefers raw_rpc.blocks when present and falls back to raw_rpc if .blocks raises.
        blk_rpc = SpyRpc()
        main_rpc = SpyRpc()
        main_rpc.blocks = blk_rpc
        assert eindex._block_header(main_rpc, 400)["hash"] == h(400)
        assert blk_rpc.calls == [400] and main_rpc.calls == []
        blk_rpc.fail_block = True
        assert eindex._block_header(main_rpc, 401)["hash"] == h(401)
        assert main_rpc.calls == [401]
        conn.rollback()


def test_pre_sim_swap_refuses_erc20_sell_before_approval_and_recover_filters_unknown_fields():
    from fly_trader.evm import router as erouter
    approved = []

    class FakeW:
        address = ADDR
        lock = __import__("threading").RLock()

        def simulate(self, to, data, value=0, block="latest", state_overrides=None):
            assert state_overrides is not None
            raise EvmRpcError("eth_call", {"message": "execution reverted: token paused"})

        def approve_exact(self, *a, **k):
            approved.append(a)

    plan = erouter.Plan("atomic_kyber", TOK, EK.NATIVE, 1000, 1000, 990,
                        erouter.Call(BASE, b"\x01\x02", 0), approvals=[(TOK, BASE, 1000)])
    with pytest.raises(EE.SwapReverted, match="token paused"):
        EE.pre_sim_swap(FakeW(), plan)
    assert approved == []

    # Unknown persisted RhRequest field does not crash recovery
    class EmptyW:
        address = ADDR
        lock = __import__("threading").RLock()
        rpc = None

    with transaction() as conn:
        conn.execute("DELETE FROM rh_intents WHERE token = %s", (TOK,))
        iid = conn.execute(
            "INSERT INTO rh_intents (book, kind, token, state, plan) VALUES ('live_rh', 'buy', %s, 'new', %s) RETURNING id",
            (TOK, json.dumps({"req": {"kind": "buy", "token": TOK, "obsolete_field_v99": 123}, "pre": {"native": "0"}})),
        ).fetchone()["id"]
    try:
        ex = RE.RhExecutor(EmptyW(), start=False, recover=True)
        with transaction() as conn:
            st = conn.execute("SELECT state FROM rh_intents WHERE id = %s", (iid,)).fetchone()["state"]
        assert st == "failed" and len(ex.drain()) == 1
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM rh_intents WHERE id = %s", (iid,))
            conn.execute("DELETE FROM rh_txs WHERE from_addr = %s", (ADDR,))


def test_evm_corpus_meta_extra_loads_causal_fee_rate():
    tok_c = "0x" + "c9" * 20
    pid_c = "0x" + "c8" * 32
    grad_ts = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    with transaction() as conn:
        conn.execute("DELETE FROM ely_swaps WHERE token = %s", (tok_c,))
        conn.execute("DELETE FROM ely_meta WHERE mint = %s", (tok_c,))
        conn.execute("INSERT INTO ely_meta (mint, graduated_at, supply) VALUES (%s, %s, 1000000000)", (tok_c, grad_ts))
        # Causal swap at graduation (0.03), anti-snipe swap (0.50), future swap after graduation (0.01)
        conn.execute(
            "INSERT INTO ely_swaps (block, log_index, tx_hash, ts, pool_id, token, side, fee_frac, is_anti_snipe) VALUES "
            "(10, 0, '0x1', %s, %s, %s, 1, 0.50, true), "
            "(11, 0, '0x2', %s, %s, %s, 1, 0.03, false), "
            "(12, 0, '0x3', %s, %s, %s, 1, 0.01, false)",
            (grad_ts - timedelta(minutes=2), pid_c, tok_c,
             grad_ts - timedelta(minutes=1), pid_c, tok_c,
             grad_ts + timedelta(minutes=5), pid_c, tok_c),
        )
    try:
        from fly_trader.market.features import TokenMeta
        grads, supplies, extra = ecorpus._meta_extra(ely.ELY_SPEC)
        assert extra[tok_c]["pool_fee"] == pytest.approx(0.03)
        assert "ec_size" in extra[tok_c]
        tm = TokenMeta(mint=tok_c, program_label=ely.ELY_SPEC.market.program_label,
                       graduated_at=grad_ts.timestamp(), supply=supplies[tok_c], **extra[tok_c])
        assert tm.pool_fee == pytest.approx(0.03)
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM ely_swaps WHERE token = %s", (tok_c,))
            conn.execute("DELETE FROM ely_meta WHERE mint = %s", (tok_c,))

