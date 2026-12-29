"""Wave 1 / Track 1B audit remediation regression tests.

Covers:
- HIGH-01: Jupiter v6 onchain_min binding against both min_out and sim_out (PoC-04 flip, no double-compounding)
- HIGH-02: Solana withdrawal pre-refusal settlement, transient RpcTransportError retries, FOR UPDATE dedup
- HIGH-03: Cluster guard per-role reachability vs hard fail-closed genesis mismatch, lazy genesis checks in
           HttpSolanaRpc._post and signer/rpc.py:Rpc._call_url, and zero leaked httpx.Client pools
- MED-01:  Elimination of unpinned getTokenAccountsByOwner in sign_swap; slot-pinned writable account classification
- MED-02:  System::Transfer strict buy-only u32/12-byte wrap cap and wSOL stranded-lamport cap
- MED-03:  ATA create >=6 accounts + max 4 cap + check_swap_effects token-account rent credit cap
- MED-05:  EvmRpc.call non-JSON, non-dict, and non-dict error normalization with api_calls error logging
- LOW-01a..e: policy/core bounds & null sim accounts, rpc_check scrubbing, keys BOT_PRIVATE_KEY_FILE refusal,
              prices finite guard, exit_cost pre-clip saturation + non-finite fail-closed + Montra multihop fee
- CLEAN-05a/e: config, signer dead-code cleanup, signing strict bounds, logging_setup caching/single-scrub, markets.for_book
"""
from __future__ import annotations

import base64
import json
import logging
import math
import struct
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import pytest
from solders.hash import Hash
from solders.instruction import AccountMeta, CompiledInstruction, Instruction
from solders.keypair import Keypair
from solders.message import MessageHeader, MessageV0
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import TransferParams, transfer
from solders.transaction import VersionedTransaction

from fly_trader import config, logging_setup, markets
from fly_trader.agent import rails
from fly_trader.chain import cluster_guard, evm, keys, prices, rpc as chain_rpc, rpc_check, signing, withdraw
from fly_trader.db.connection import transaction
from fly_trader.market import exit_cost
from fly_trader.signer import client as signer_client, core, ledger as signer_ledger, policy, rpc as signer_rpc
from fly_trader.signer.policy import (
    ATA,
    ATA_RENT_LAMPORTS,
    COMPUTE_BUDGET,
    JUPITER_V6,
    NATIVE_MINT,
    SYSTEM,
    TOKEN,
    TOKEN_2022,
    PolicyError,
    Snapshot,
)

FIX = json.loads((Path(__file__).parent / "fixtures" / "ultra_orders.json").read_text())
TRADING = Keypair.from_seed(bytes([41]) * 32)
ME = TRADING.pubkey()
MEME = Keypair.from_seed(bytes([42]) * 32).pubkey()
OTHER = Keypair.from_seed(bytes([43]) * 32).pubkey()
VICTIM_MINT = Keypair.from_seed(bytes([44]) * 32).pubkey()
BH = "11111111111111111111111111111111"
LAM = config.LAMPORTS_PER_SOL


def _token_data(mint: Pubkey, owner: Pubkey, amount: int, *, t22_ext: bool = False) -> bytes:
    base = bytes(mint) + bytes(owner) + struct.pack("<Q", amount) + bytes(165 - 72)
    if t22_ext:
        return base + bytes([policy.T22_ACCOUNT_TYPE_ACCOUNT]) + b"\x07\x00\x00\x00"
    return base


def _mint_data(decimals: int = 6) -> bytes:
    buf = bytearray(82)
    buf[44] = decimals
    buf[45] = 1
    return bytes(buf)


def _jup_route_v2(
    in_mint: Pubkey = NATIVE_MINT,
    out_mint: Pubkey = MEME,
    *,
    in_prog: Pubkey = TOKEN,
    out_prog: Pubkey = TOKEN,
    in_amount: int = 50_000_000,
    quoted_out: int = 1_000_000,
    slip_bps: int = 300,
    plat_bps: int = 10,
    extra_accounts: list[AccountMeta] | None = None,
) -> Instruction:
    src = policy.ata(ME, in_mint, in_prog)
    dst = policy.ata(ME, out_mint, out_prog)
    data = (
        policy.JUP_DISC_ROUTE_V2
        + struct.pack("<QQHHHI", in_amount, quoted_out, slip_bps, plat_bps, 0, 1)
        + b"\x11\x01\x10\x27\x00\x01"
    )
    accs = [
        AccountMeta(ME, True, True),
        AccountMeta(src, False, True),
        AccountMeta(dst, False, True),
        AccountMeta(in_mint, False, False),
        AccountMeta(out_mint, False, False),
        AccountMeta(in_prog, False, False),
        AccountMeta(out_prog, False, False),
        *(extra_accounts or []),
    ]
    return Instruction(JUPITER_V6, data, accs)


def _compile_tx(ixs: list[Instruction], payer: Pubkey = ME) -> str:
    msg = MessageV0.try_compile(payer, ixs, [], Hash.from_string(BH))
    tx = VersionedTransaction.populate(msg, [Signature.default()] * msg.header.num_required_signatures)
    return base64.b64encode(bytes(tx)).decode()


def _ata_ix(mint: Pubkey, *, payer: Pubkey = ME, owner: Pubkey = ME, token_prog: Pubkey = TOKEN,
            derived: Pubkey | None = None, n_accs: int = 6) -> Instruction:
    target = derived if derived is not None else policy.ata(owner, mint, token_prog)
    metas = [
        AccountMeta(payer, payer == ME, True),
        AccountMeta(target, False, True),
        AccountMeta(owner, False, False),
        AccountMeta(mint, False, False),
        AccountMeta(SYSTEM, False, False),
        AccountMeta(token_prog, False, False),
    ][:n_accs]
    return Instruction(ATA, bytes([1]), metas)


# ==============================================================================
# 1. HIGH-01: Jupiter onchain_min bound to BOTH min_out and sim_out
# ==============================================================================
def test_high01_poc04_flip_and_exact_onchain_min_binding():
    a = policy.ata(ME, MEME)
    pre_buy = Snapshot(10**9, {})
    post_buy = Snapshot(10**9 - 50_005_000 - ATA_RENT_LAMPORTS, {a: (MEME, 1000, ATA_RENT_LAMPORTS)})

    # PoC-04 flip: quoted_out=950, slip=500, min_out=985 -> onchain_min=902 (< 985 AND < 950) MUST FAIL
    with pytest.raises(PolicyError, match="on-chain minimum 902"):
        policy.check_swap_effects(
            pre_buy, post_buy, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=985,
            slack_lamports=20_000, quoted_out=950, ix_slippage_bps=500, max_slippage_bps=500,
        )

    # onchain_min >= sim_floor (950) but < min_out (985) MUST FAIL
    with pytest.raises(PolicyError, match="below ordered min_out 985"):
        policy.check_swap_effects(
            pre_buy, post_buy, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=985,
            slack_lamports=20_000, quoted_out=990, ix_slippage_bps=150, max_slippage_bps=500,
        )

    # onchain_min >= min_out (900) but < sim_floor (950) MUST FAIL (no double compounding)
    with pytest.raises(PolicyError, match="below simulated output floor 950"):
        policy.check_swap_effects(
            pre_buy, post_buy, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=900,
            slack_lamports=20_000, quoted_out=970, ix_slippage_bps=500, max_slippage_bps=500,
        )

    # ix_slippage_bps above cap_slip MUST FAIL
    with pytest.raises(PolicyError, match="exceeds cap"):
        policy.check_swap_effects(
            pre_buy, post_buy, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=900,
            slack_lamports=20_000, quoted_out=1000, ix_slippage_bps=600, max_slippage_bps=500,
        )

    # Honest buy passes: quoted_out=1000, slip=150 -> onchain_min=985 >= min_out=985 and >= sim_floor=950
    res = policy.check_swap_effects(
        pre_buy, post_buy, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=985,
        slack_lamports=20_000, quoted_out=1000, ix_slippage_bps=150, max_slippage_bps=500,
    )
    assert res == {"sol": -50_005_000, "token": 1000}


def test_high01_real_ultra_orders_buys_and_sell_pass_static_and_effects():
    tables = {k: [Pubkey.from_string(a) for a in v] for k, v in FIX["lookup_tables"].items()}
    for o in FIX["orders"]:
        tx = VersionedTransaction.from_bytes(base64.b64decode(o["transaction"]))
        taker = Pubkey.from_string(o["taker"])
        in_m = Pubkey.from_string(o["inputMint"])
        out_m = Pubkey.from_string(o["outputMint"])
        in_amt = int(o["inAmount"])
        out_amt = int(o["outAmount"])
        min_out = int(o["otherAmountThreshold"])
        chk = policy.check_swap_static(
            tx, taker, lambda k: tables[str(k)], 5_000_000,
            in_mint=in_m, out_mint=out_m, in_amount=in_amt,
        )
        slack = policy.BASE_FEE_LAMPORTS + chk.priority_lamports + 10_000
        if in_m == NATIVE_MINT:
            out_ata = policy.ata(taker, out_m)
            pre = Snapshot(10**9, {})
            post = Snapshot(10**9 - in_amt - policy.BASE_FEE_LAMPORTS - chk.priority_lamports - ATA_RENT_LAMPORTS,
                            {out_ata: (out_m, out_amt, ATA_RENT_LAMPORTS)})
        else:
            in_ata = policy.ata(taker, in_m)
            pre = Snapshot(10**9, {in_ata: (in_m, in_amt, ATA_RENT_LAMPORTS)})
            post = Snapshot(10**9 + out_amt - policy.BASE_FEE_LAMPORTS - chk.priority_lamports,
                            {in_ata: (in_m, 0, ATA_RENT_LAMPORTS)})
        eff = policy.check_swap_effects(
            pre, post, in_mint=in_m, out_mint=out_m, in_amount=in_amt, min_out=min_out,
            slack_lamports=slack, quoted_out=chk.quoted_out, ix_slippage_bps=chk.slippage_bps,
            max_slippage_bps=500,
        )
        assert (eff["token"] > 0) if in_m == NATIVE_MINT else (eff["sol"] > 0)


# ==============================================================================
# 2. HIGH-02: Withdrawal settlement before refuse, transport retry, FOR UPDATE
# ==============================================================================
def test_high02_withdraw_settles_pending_before_refusal_and_retries_transport(db_conn, monkeypatch):
    kp, to = Keypair(), str(Keypair().pubkey())
    me = str(kp.pubkey())
    monkeypatch.setattr(config, "FUNDING_ADDRESSES", [to])
    monkeypatch.setattr(config, "SOLANA_CLUSTER", "mainnet-beta")
    monkeypatch.setattr(withdraw, "assert_withdraw_allowed", lambda dest, rpc=None: None)
    monkeypatch.setattr(withdraw, "CONFIRM_RETRY_SLEEP_S", 0.0)
    monkeypatch.setattr("fly_trader.execution.broker_live.CONFIRM_POLL_S", 0.0)

    old_sig = f"old-wd-{uuid.uuid4().hex[:12]}"
    old_detail = {"to": to, "lamports": LAM // 4, "sol": 0.25, "signature": old_sig,
                  "last_valid_block_height": 150, "status": "signed"}

    class _Rpc:
        def __init__(self):
            self.sent = []
            self.status_calls = 0

        def get_balance(self, pk):
            return 2 * LAM

        def get_latest_blockhash(self):
            return {"blockhash": str(Hash.new_unique()), "last_valid_block_height": 250}

        def send_transaction(self, tx_b64):
            tx = VersionedTransaction.from_bytes(base64.b64decode(tx_b64))
            sig = str(tx.signatures[0])
            self.sent.append(sig)
            return sig

        def get_signature_statuses(self, sigs, search_history=False):
            self.status_calls += 1
            if sigs[0] == old_sig:
                # Settle old withdrawal as confirmed
                return [{"slot": 44, "err": None, "confirmationStatus": "confirmed"}]
            # New withdrawal hits 2 transient RpcTransportErrors before confirming on attempt 3
            if self.status_calls <= 3:
                raise chain_rpc.RpcTransportError("transient 503")
            return [{"slot": 55, "err": None, "confirmationStatus": "confirmed"}]

        def get_block_height(self, commitment="confirmed"):
            return 100

        def get_transaction(self, sig, commitment="confirmed"):
            return None

    try:
        with transaction() as conn:
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (me,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'withdrawal'")
            conn.execute(
                "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('withdrawal_pending', %s, %s::jsonb)",
                (me, json.dumps({**old_detail, "status": "submitted"})),
            )
            conn.execute(
                "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('withdrawal', %s, %s::jsonb)",
                (me, json.dumps(old_detail)),
            )

        rpc = _Rpc()
        res = withdraw.withdraw(0.5, to, rpc=rpc, keypair=kp)
        assert res["status"] == "confirmed" and res["slot"] == 55 and len(rpc.sent) == 1
        assert withdraw.pending_withdrawals(me) == []
        with transaction() as conn:
            old_row = conn.execute(
                "SELECT detail->>'status' AS s FROM wallet_events WHERE kind = 'withdrawal' AND detail->>'signature' = %s",
                (old_sig,),
            ).fetchone()
            assert old_row["s"] == "confirmed"
            n_ce = conn.execute("SELECT count(*) AS n FROM circuit_events WHERE kind = 'withdrawal'").fetchone()["n"]
            assert n_ce == 2  # once for old_sig, once for new withdrawal
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (me,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'withdrawal'")


def test_high02_concurrent_settle_records_withdrawal_strictly_once(db_conn, monkeypatch):
    me = str(Keypair().pubkey())
    to = str(Keypair().pubkey())
    sig = f"conc-wd-{uuid.uuid4().hex[:12]}"
    detail = {"to": to, "lamports": LAM // 2, "sol": 0.5, "signature": sig,
              "last_valid_block_height": 200, "status": "signed"}

    record_calls = []
    real_record = rails.record_withdrawal

    def _spy_record(conn, d):
        record_calls.append(d)
        return real_record(conn, d)

    monkeypatch.setattr(rails, "record_withdrawal", _spy_record)

    try:
        with transaction() as conn:
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (me,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'withdrawal'")
            pend_id = conn.execute(
                "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('withdrawal_pending', %s, %s::jsonb) RETURNING id",
                (me, json.dumps({**detail, "status": "submitted"})),
            ).fetchone()["id"]
            wd_id = conn.execute(
                "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('withdrawal', %s, %s::jsonb) RETURNING id",
                (me, json.dumps(detail)),
            ).fetchone()["id"]

        barrier = threading.Barrier(4)

        def _worker(_i):
            barrier.wait(timeout=5.0)
            with transaction() as c:
                return withdraw._settle_withdrawal_rows(c, sig, "confirmed", 88, detail, eid=wd_id, pend_eid=pend_id)

        with ThreadPoolExecutor(max_workers=4) as ex:
            settled_flags = list(ex.map(_worker, range(4)))

        assert settled_flags.count(True) == 1
        assert len(record_calls) == 1
        # A subsequent stale 'expired' call must NOT overwrite the already-confirmed row
        with transaction() as conn:
            assert withdraw._settle_withdrawal_rows(conn, sig, "expired", 99, detail, eid=wd_id, pend_eid=pend_id) is False
            st = conn.execute("SELECT detail->>'status' AS s FROM wallet_events WHERE id = %s", (wd_id,)).fetchone()["s"]
            assert st == "confirmed"
            n_ce = conn.execute("SELECT count(*) AS n FROM circuit_events WHERE kind = 'withdrawal'").fetchone()["n"]
            assert n_ce == 1
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM wallet_events WHERE pubkey = %s", (me,))
            conn.execute("DELETE FROM circuit_events WHERE kind = 'withdrawal'")


# ==============================================================================
# 3. HIGH-03: Cluster guard role groups, lazy genesis checks, zero pool leaks
# ==============================================================================
def _clear_cluster_cfg(monkeypatch):
    cluster_guard.clear_genesis_cache()
    monkeypatch.setattr(config, "SOLANA_CLUSTER", "mainnet-beta")
    monkeypatch.setattr(config, "LIVE_ENABLED", True)
    monkeypatch.setattr(config, "live_prerequisites_missing", lambda: [])
    monkeypatch.setattr(config, "SOLANA_RPC_URL", None, raising=False)
    monkeypatch.setattr(config, "SOLANA_TX_RPC_URL", None, raising=False)
    monkeypatch.setattr(config, "SIGNER_RPC_URL", None)
    monkeypatch.setattr(config, "HELIUS_API_KEY", None)
    monkeypatch.setattr(config, "SOLANA_RPC_FALLBACK_URLS", [])
    monkeypatch.setattr(config, "SIGNER_RPC_FALLBACK_URLS", [])


def test_high03_dead_fallback_does_not_block_exits_but_mismatch_always_fails_and_clients_close(monkeypatch):
    _clear_cluster_cfg(monkeypatch)
    monkeypatch.setattr(config, "SOLANA_RPC_URL", "https://read-ok.example.invalid", raising=False)
    monkeypatch.setattr(config, "SOLANA_RPC_FALLBACK_URLS", ["https://read-dead.example.invalid"])
    monkeypatch.setattr(config, "SIGNER_RPC_URL", "https://signer-dead.example.invalid")
    monkeypatch.setattr(config, "SIGNER_RPC_FALLBACK_URLS", ["https://signer-ok.example.invalid"])
    monkeypatch.setattr(config, "FUNDING_ADDRESSES", [str(OTHER)])

    created = []
    closed = []

    class _TrackedRpc:
        def __init__(self, url: str):
            self._url = url
            created.append(url)

        def call(self, method: str, params=None):
            assert method == "getGenesisHash"
            if "dead" in self._url:
                raise chain_rpc.RpcTransportError("connection refused")
            if "devnet" in self._url:
                return cluster_guard.DEVNET_GENESIS_HASH
            return cluster_guard.MAINNET_GENESIS_HASH

        def close(self):
            closed.append(self._url)

    monkeypatch.setattr("fly_trader.chain.rpc.HttpSolanaRpc", _TrackedRpc)

    # Dead fallback in read role + dead primary with healthy fallback in signer role -> PASSES!
    cluster_guard.assert_signing_allowed()
    cluster_guard.assert_withdraw_allowed(str(OTHER))
    assert len(created) == len(closed) and len(created) > 0  # zero leaked clients!

    # If ALL URLs in an active role are unreachable -> fails closed!
    cluster_guard.clear_genesis_cache()
    monkeypatch.setattr(config, "SIGNER_RPC_FALLBACK_URLS", ["https://signer-fb-dead.example.invalid"])
    with pytest.raises(cluster_guard.SigningRefused, match="getGenesisHash failed"):
        cluster_guard.assert_signing_allowed()
    assert len(created) == len(closed)

    # A genesis mismatch on ANY fallback URL STILL hard fails closed even when primary is healthy!
    cluster_guard.clear_genesis_cache()
    monkeypatch.setattr(config, "SIGNER_RPC_FALLBACK_URLS", ["https://signer-ok.example.invalid"])
    monkeypatch.setattr(config, "SOLANA_RPC_FALLBACK_URLS", ["https://read-devnet.example.invalid"])
    with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
        cluster_guard.assert_signing_allowed()
    assert len(created) == len(closed)
    cluster_guard.clear_genesis_cache()


def test_high03_lazy_genesis_check_in_http_and_signer_rpc_and_close():
    cluster_guard.clear_genesis_cache()
    primary = "https://lazy-primary.example.invalid"
    fb_devnet = "https://lazy-devnet-fb.example.invalid"
    fb_mainnet = "https://lazy-mainnet-fb.example.invalid"
    methods_on_devnet: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        body = json.loads(req.content)
        m = body["method"]
        if url == primary:
            return httpx.Response(503, text="Unavailable")
        if url == fb_devnet:
            methods_on_devnet.append(m)
            if m == "getGenesisHash":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": cluster_guard.DEVNET_GENESIS_HASH})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"value": 999}})
        if m == "getGenesisHash":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": cluster_guard.MAINNET_GENESIS_HASH})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"value": 777}})

    try:
        # 1. HttpSolanaRpc lazy check rejects devnet fallback BEFORE sending getBalance
        http_rpc = chain_rpc.HttpSolanaRpc(primary, fallback_urls=(fb_devnet,))
        http_rpc._client = httpx.Client(transport=httpx.MockTransport(handler))
        with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
            http_rpc.get_balance(str(ME))
        assert methods_on_devnet == ["getGenesisHash"]
        http_rpc.close()
        assert http_rpc._client.is_closed

        # 2. signer/rpc.py Rpc._call_url lazy check rejects devnet fallback BEFORE sending getSlot
        methods_on_devnet.clear()
        s_rpc = signer_rpc.Rpc(primary, fallback_urls=(fb_devnet,))
        s_rpc.http = httpx.Client(transport=httpx.MockTransport(handler))
        with pytest.raises(cluster_guard.SigningRefused, match="genesis hash"):
            s_rpc.call("getSlot", [])
        assert methods_on_devnet == ["getGenesisHash"]
        s_rpc.close()
        assert s_rpc.http.is_closed

        # 3. Healthy mainnet fallback is verified once and cached
        genesis_hits = [0]

        def ok_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            if body["method"] == "getGenesisHash":
                genesis_hits[0] += 1
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": cluster_guard.MAINNET_GENESIS_HASH})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"value": 555}})

        with chain_rpc.HttpSolanaRpc(fb_mainnet) as ok_rpc:
            ok_rpc._client = httpx.Client(transport=httpx.MockTransport(ok_handler))
            assert ok_rpc.get_balance(str(ME)) == 555
            assert ok_rpc.get_balance(str(ME)) == 555
            assert genesis_hits[0] == 1
        assert ok_rpc._client.is_closed
    finally:
        cluster_guard.clear_genesis_cache()


# ==============================================================================
# 4. MED-01: Slot-pinned writable discovery without getTokenAccountsByOwner
# ==============================================================================
def test_med01_no_token_accounts_rpc_catches_writable_drain_on_sell_and_handles_slot_regression():
    victim_ata = policy.ata(ME, VICTIM_MINT, TOKEN_2022)
    sell_ata = policy.ata(ME, MEME, TOKEN)
    wsol = policy.ata(ME, NATIVE_MINT, TOKEN)

    class _SlotRpc:
        def __init__(self, regress_times: int = 0, drain_victim: bool = False):
            self.regress_times = regress_times
            self.drain_victim = drain_victim
            self.sim_calls = 0
            self.acc: dict[Pubkey, dict] = {
                ME: {"lamports": 3 * LAM, "owner": SYSTEM, "data": b""},
                NATIVE_MINT: {"lamports": 1_000_000, "owner": TOKEN, "data": _mint_data(9)},
                MEME: {"lamports": 1_461_600, "owner": TOKEN, "data": _mint_data(6)},
                sell_ata: {"lamports": ATA_RENT_LAMPORTS, "owner": TOKEN, "data": _token_data(MEME, ME, 1_000_000)},
                victim_ata: {"lamports": ATA_RENT_LAMPORTS, "owner": TOKEN_2022, "data": _token_data(VICTIM_MINT, ME, 500, t22_ext=True)},
            }
            self.post: dict[Pubkey, dict | None] = {
                ME: {"lamports": 3 * LAM + 40_000_000, "owner": SYSTEM, "data": b""},
                sell_ata: {"lamports": ATA_RENT_LAMPORTS, "owner": TOKEN, "data": _token_data(MEME, ME, 0)},
                victim_ata: {
                    "lamports": ATA_RENT_LAMPORTS,
                    "owner": TOKEN_2022,
                    "data": _token_data(VICTIM_MINT, ME, 0 if drain_victim else 500, t22_ext=True),
                },
            }

        def token_accounts(self, owner, program):
            raise AssertionError("sign_swap must NOT call unpinned token_accounts()")

        def accounts(self, keys, commitment="confirmed"):
            return [self.acc.get(k) for k in keys]

        def accounts_with_slots(self, keys, commitment="confirmed"):
            return [self.acc.get(k) for k in keys], [100]

        def simulate_with_slot(self, tx, addresses):
            self.sim_calls += 1
            out = []
            for a in addresses:
                v = self.post[a] if a in self.post else self.acc.get(a)
                out.append(None if v is None else {
                    "lamports": v["lamports"],
                    "owner": str(v["owner"]),
                    "data": [base64.b64encode(v["data"]).decode(), "base64"],
                })
            slot = 99 if self.sim_calls <= self.regress_times else 101
            return {"err": None, "logs": [], "accounts": out}, slot

        def usd_prices(self, mints):
            return {str(NATIVE_MINT): 150.0, str(MEME): 6.0}

    sell_tx = _compile_tx([
        Instruction(COMPUTE_BUDGET, bytes([2]) + struct.pack("<I", 300_000), []),
        Instruction(COMPUTE_BUDGET, bytes([3]) + struct.pack("<Q", 1000), []),
        _jup_route_v2(
            in_mint=MEME, out_mint=NATIVE_MINT, in_amount=1_000_000, quoted_out=40_000_000, slip_bps=300,
            extra_accounts=[AccountMeta(victim_ata, False, True)],
        ),
        Instruction(TOKEN, bytes([9]), [AccountMeta(wsol, False, True), AccountMeta(ME, False, True), AccountMeta(ME, True, False)]),
    ])

    # 1. Malicious sell draining an unrelated Token-2022 account marked writable is caught without token_accounts()
    s_drain = core.Signer(TRADING, _SlotRpc(drain_victim=True), core.SignerConfig(), signer_ledger.Ledger())
    with pytest.raises(PolicyError, match="reduce another holding"):
        s_drain.sign_swap(sell_tx, str(MEME), str(NATIVE_MINT), 1_000_000, 38_000_000)

    # 2. Single slot regression (sim_slot=99 < pre_slot=100) retries once and succeeds on attempt 2 (sim_slot=101)
    rpc_retry = _SlotRpc(regress_times=1, drain_victim=False)
    out = core.Signer(TRADING, rpc_retry, core.SignerConfig(), signer_ledger.Ledger()).sign_swap(
        sell_tx, str(MEME), str(NATIVE_MINT), 1_000_000, 38_000_000
    )
    assert out["signature"] and rpc_retry.sim_calls == 2

    # 3. Persistent slot regression fails closed with code='in_flight'
    rpc_stale = _SlotRpc(regress_times=5, drain_victim=False)
    with pytest.raises(PolicyError, match="regressed behind") as exc:
        core.Signer(TRADING, rpc_stale, core.SignerConfig(), signer_ledger.Ledger()).sign_swap(
            sell_tx, str(MEME), str(NATIVE_MINT), 1_000_000, 38_000_000
        )
    assert exc.value.code == "in_flight"


# ==============================================================================
# 5. MED-02: System::Transfer strict wrap bounds + wSOL stranded lamport cap
# ==============================================================================
def test_med02_system_wrap_and_wsol_stranded_caps():
    wsol = policy.ata(ME, NATIVE_MINT)

    # 1. System::Transfer on a sell is refused (even 0 lamports)
    sell_with_wrap = _compile_tx([
        transfer(TransferParams(from_pubkey=ME, to_pubkey=wsol, lamports=0)),
        _jup_route_v2(in_mint=MEME, out_mint=NATIVE_MINT, in_amount=1_000_000, quoted_out=40_000_000),
    ])
    with pytest.raises(PolicyError, match="only permitted on buys"):
        policy.check_swap_static(
            VersionedTransaction.from_bytes(base64.b64decode(sell_with_wrap)), ME, lambda k: [], 5_000_000,
            in_mint=MEME, out_mint=NATIVE_MINT, in_amount=1_000_000,
        )

    # 2. Malformed System discriminator (low byte 2 but u32 != 2) or wrong data length is refused
    bad_sys_disc = Instruction(SYSTEM, struct.pack("<IQ", 0x00010002, 100), [AccountMeta(ME, True, True), AccountMeta(wsol, False, True)])
    tx_bad_sys = _compile_tx([bad_sys_disc, _jup_route_v2(in_amount=50_000_000)])
    with pytest.raises(PolicyError, match="System program"):
        policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_bad_sys)), ME, lambda k: [], 5_000_000)

    # 3. sum(wrap_lamports) > in_amount (split across two transfers) is refused
    tx_overwrap = _compile_tx([
        transfer(TransferParams(from_pubkey=ME, to_pubkey=wsol, lamports=30_000_000)),
        transfer(TransferParams(from_pubkey=ME, to_pubkey=wsol, lamports=20_000_001)),
        _jup_route_v2(in_amount=50_000_000),
    ])
    with pytest.raises(PolicyError, match="exceeds ordered in_amount"):
        policy.check_swap_static(
            VersionedTransaction.from_bytes(base64.b64decode(tx_overwrap)), ME, lambda k: [], 5_000_000,
            in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000,
        )

    # 4. check_swap_effects refuses net wSOL lamport increase > ATA_RENT_LAMPORTS (buy or sell)
    out_ata = policy.ata(ME, MEME)
    pre = Snapshot(10**9, {})
    post_stranded_buy = Snapshot(
        10**9 - 50_005_000 - ATA_RENT_LAMPORTS - (ATA_RENT_LAMPORTS + 1),
        {out_ata: (MEME, 1_000_000, ATA_RENT_LAMPORTS), wsol: (NATIVE_MINT, 1, ATA_RENT_LAMPORTS + 1)},
    )
    with pytest.raises(PolicyError, match="stranded in wrapped SOL"):
        policy.check_swap_effects(
            pre, post_stranded_buy, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=900_000, slack_lamports=20_000
        )

    # Exact ATA_RENT_LAMPORTS in wSOL is allowed
    post_rent_only = Snapshot(
        10**9 - 50_005_000 - 2 * ATA_RENT_LAMPORTS,
        {out_ata: (MEME, 1_000_000, ATA_RENT_LAMPORTS), wsol: (NATIVE_MINT, 0, ATA_RENT_LAMPORTS)},
    )
    eff = policy.check_swap_effects(
        pre, post_rent_only, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=900_000, slack_lamports=20_000
    )
    assert eff == {"sol": -50_005_000, "token": 1_000_000}


# ==============================================================================
# 6. MED-03: ATA >= 6 accounts, creates <= 4, and rent-credit caps
# ==============================================================================
def test_med03_ata_create_limits_and_rent_credit_caps():
    mints = [Keypair.from_seed(bytes([70 + i]) * 32).pubkey() for i in range(5)]

    # 1. ATA create with < 6 accounts is refused
    tx_short_ata = _compile_tx([_ata_ix(mints[0], n_accs=5), _jup_route_v2()])
    with pytest.raises(PolicyError, match="at least 6 accounts"):
        policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_short_ata)), ME, lambda k: [], 5_000_000)

    # 2. 4 valid ATA creates pass; 5 ATA creates are refused
    tx_4 = _compile_tx([*(_ata_ix(m) for m in mints[:4]), _jup_route_v2()])
    chk4 = policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_4)), ME, lambda k: [], 5_000_000)
    assert chk4.creates_atas == 4

    tx_5 = _compile_tx([*(_ata_ix(m) for m in mints[:5]), _jup_route_v2()])
    with pytest.raises(PolicyError, match="cap 4"):
        policy.check_swap_static(VersionedTransaction.from_bytes(base64.b64decode(tx_5)), ME, lambda k: [], 5_000_000)

    # 3. check_swap_effects rejects single token account lamport stuffing (> ATA_RENT_LAMPORTS + 1_000_000)
    out_ata = policy.ata(ME, MEME)
    pre = Snapshot(10**9, {})
    stuffed = ATA_RENT_LAMPORTS + 1_000_001
    post_stuffed = Snapshot(10**9 - 50_005_000 - stuffed, {out_ata: (MEME, 1_000_000, stuffed)})
    with pytest.raises(PolicyError, match="exceeds rent cap"):
        policy.check_swap_effects(
            pre, post_stuffed, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=900_000, slack_lamports=20_000
        )

    # 4. check_swap_effects rejects 5 newly-opened non-wSOL token accounts
    post_5_toks = {policy.ata(ME, m): (m, 1_000_000 if i == 0 else 0, ATA_RENT_LAMPORTS) for i, m in enumerate([MEME, *mints[:4]])}
    post_5 = Snapshot(10**9 - 50_005_000 - 5 * ATA_RENT_LAMPORTS, post_5_toks)
    with pytest.raises(PolicyError, match="rent credit"):
        policy.check_swap_effects(
            pre, post_5, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=900_000, slack_lamports=20_000
        )


# ==============================================================================
# 7. MED-05: EvmRpc.call non-JSON, non-dict, and non-dict error normalization
# ==============================================================================
def test_med05_evm_rpc_handles_malformed_responses_and_logs_err(monkeypatch):
    logged: list[tuple] = []
    monkeypatch.setattr(evm, "record_api_call", lambda *args, **kw: logged.append(args))

    cases = [
        (httpx.Response(200, text="<html>502 Gateway</html>"), "non-JSON response"),
        (httpx.Response(200, json=[1, 2, 3]), "unexpected response shape"),
        (httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "error": "rate limited"}), "rate limited"),
        (httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "error": {"code": -32005}}), "-32005"),
    ]
    for resp, expected in cases:
        logged.clear()
        cli = evm.EvmRpc("https://evm.example.invalid")
        cli._client = httpx.Client(transport=httpx.MockTransport(lambda _r, _resp=resp: _resp))
        try:
            with pytest.raises(evm.EvmRpcError, match=expected):
                cli.call("eth_blockNumber")
            assert len(logged) == 1
            # record_api_call(service, method, 'POST', status, ms, ok, err)
            assert logged[0][5] is False and logged[0][6] and expected in logged[0][6]
        finally:
            cli.close()


# ==============================================================================
# 8. LOW-01a..e
# ==============================================================================
def test_low01a_policy_bounds_and_core_null_sim_accounts():
    # Real wire-serialized VersionedTransactions with out-of-range indices / signature mismatch
    msg_bad_prog = MessageV0(
        MessageHeader(1, 0, 0), [ME], Hash.from_string(BH),
        [CompiledInstruction(program_id_index=5, data=b"", accounts=b"")], [],
    )
    tx_bad_prog = VersionedTransaction.from_bytes(bytes(VersionedTransaction.populate(msg_bad_prog, [Signature.default()])))
    with pytest.raises(PolicyError, match="program_id_index"):
        policy.check_swap_static(tx_bad_prog, ME, lambda k: [], 5_000_000)

    msg_bad_acc = MessageV0(
        MessageHeader(1, 0, 1), [ME, COMPUTE_BUDGET], Hash.from_string(BH),
        [CompiledInstruction(program_id_index=1, data=bytes([2]) + struct.pack("<I", 100_000), accounts=bytes([9]))], [],
    )
    tx_bad_acc = VersionedTransaction.from_bytes(bytes(VersionedTransaction.populate(msg_bad_acc, [Signature.default()])))
    with pytest.raises(PolicyError, match="account index is out of range"):
        policy.check_swap_static(tx_bad_acc, ME, lambda k: [], 5_000_000)

    tx_bad_sigs = VersionedTransaction.from_bytes(bytes(VersionedTransaction.populate(msg_bad_acc, [])))
    with pytest.raises(PolicyError, match="signature slot"):
        policy.check_swap_static(tx_bad_sigs, ME, lambda k: [], 5_000_000)

    # core.py handles sim={"err": None, "accounts": None} cleanly with PolicyError(code="in_flight")
    class _NullAccountsRpc:
        def accounts(self, keys, commitment="confirmed"):
            m = {
                ME: {"lamports": 3 * LAM, "owner": SYSTEM, "data": b""},
                NATIVE_MINT: {"lamports": 1_000_000, "owner": TOKEN, "data": _mint_data(9)},
                MEME: {"lamports": 1_461_600, "owner": TOKEN, "data": _mint_data(6)},
            }
            return [m.get(k) for k in keys]

        def simulate(self, tx, addresses):
            return {"err": None, "logs": [], "accounts": None}

        def usd_prices(self, mints):
            return {str(NATIVE_MINT): 150.0, str(MEME): 7.5}

    tx_b64 = _compile_tx([
        transfer(TransferParams(from_pubkey=ME, to_pubkey=policy.ata(ME, NATIVE_MINT), lamports=50_000_000)),
        _jup_route_v2(in_amount=50_000_000),
    ])
    with pytest.raises(PolicyError, match="unexpected account count") as exc:
        core.Signer(TRADING, _NullAccountsRpc(), core.SignerConfig(), signer_ledger.Ledger()).sign_swap(
            tx_b64, str(NATIVE_MINT), str(MEME), 50_000_000, 900_000
        )
    assert exc.value.code == "in_flight"


def test_low01b_rpc_check_scrubs_http_errors():
    secret_url = "https://rpc.example.invalid/?api-key=super-secret-rpc-check-token"
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(403, request=req, text="Forbidden"))) as cli:
        with pytest.raises(RuntimeError) as exc:
            rpc_check._rpc_call(cli, secret_url, "getSlot", [])
    assert exc.value.__cause__ is None
    assert "super-secret-rpc-check-token" not in str(exc.value)
    assert "getSlot" in str(exc.value)


def test_low01c_create_wallet_refuses_bot_private_key_file(tmp_path, monkeypatch):
    monkeypatch.delenv("BOT_PRIVATE_KEY", raising=False)
    monkeypatch.setenv("BOT_PRIVATE_KEY_FILE", "/tmp/some-mounted-key.json")
    env_p = tmp_path / ".env"
    with pytest.raises(keys.WalletExists, match="BOT_PRIVATE_KEY_FILE"):
        keys.create_wallet(env_path=env_p)
    assert not env_p.exists()

    monkeypatch.delenv("BOT_PRIVATE_KEY_FILE", raising=False)
    env_p.write_text("FOO=1\nBOT_PRIVATE_KEY_FILE=/secrets/bot.key\n", encoding="utf-8")
    assert keys.env_file_has_key(env_p) is True
    with pytest.raises(keys.WalletExists, match="BOT_PRIVATE_KEY_FILE"):
        keys.create_wallet(env_path=env_p)


def test_low01d_prices_cached_rejects_nonfinite_values():
    key = f"test_{uuid.uuid4().hex[:8]}"
    try:
        assert prices._cached(key, lambda: 150.0)[0] == 150.0
        # Force TTL expiry and feed non-finite / non-positive values -> must preserve 150.0
        with prices._lock:
            prices._cache[key] = (150.0, 0.0)
        for bad in (float("inf"), float("-inf"), float("nan"), 0.0, -10.0):
            val, _ = prices._cached(key, lambda _b=bad: _b)
            assert math.isfinite(val) and val == 150.0
    finally:
        with prices._lock:
            prices._cache.pop(key, None)


def test_low01e_exit_cost_preclip_saturation_nonfinite_and_montra_multihop():
    # Pre-clip saturation: -inf, +inf, nan, 1.0, 1.5 all fail closed to 1.0
    for bad_ec in (float("-inf"), float("inf"), float("nan"), 1.0, 1.5):
        assert exit_cost.cost_at_size(bad_ec, 100.0) == 1.0
    # Non-finite or non-positive size_sol fails closed to 1.0
    for bad_sz in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5):
        assert exit_cost.cost_at_size(0.01, 100.0, size_sol=bad_sz) == 1.0
    # Non-finite / negative hop_fee on EVM multihop fails closed to 1.0 (while non-multihop ignores it)
    for bad_hf in (float("nan"), float("inf"), float("-inf"), -0.01):
        assert exit_cost.cost_at_size(0.01, 100.0, market=markets.ELY, multihop=True, hop_fee=bad_hf) == 1.0
    arr_out = exit_cost.cost_at_size(
        np.array([0.01, 0.01, -np.inf]),
        np.array([100.0, 100.0, 100.0]),
        market=markets.ELY,
        multihop=np.array([True, False, False]),
        hop_fee=np.array([np.nan, np.nan, 0.0]),
    )
    assert arr_out[0] == 1.0 and 0.0 < arr_out[1] < 1.0 and arr_out[2] == 1.0

    # fee_fraction with MONTRA_MULTIHOP_LABEL applies ELY_HOP_FEE when quote_class in (None, "hype")
    v = 0.5
    expected = 0.01 + config.ELY_HOP_FEE + config.ELY_TX_FEE_MULTIHOP_HYPE / v
    assert exit_cost.fee_fraction(v, None, 0.01, exit_cost.MONTRA_MULTIHOP_LABEL) == pytest.approx(expected)
    assert exit_cost.fee_fraction(v, None, 0.01, exit_cost.MONTRA_MULTIHOP_LABEL, quote_class="hype") == pytest.approx(expected)
    assert exit_cost.fee_fraction(v, None, 0.01, exit_cost.MONTRA_MULTIHOP_LABEL, quote_class="stable") == pytest.approx(
        0.01 + config.ELY_HOP_FEE_STABLE + config.ELY_TX_FEE_MULTIHOP_HYPE / v
    )


# ==============================================================================
# 9. CLEAN-05a & CLEAN-05e
# ==============================================================================
def test_clean05a_dead_symbols_removed_and_signing_bounds():
    assert "SOLANA_CHECK_RPC_URL" not in config.SECRET_ENV_NAMES
    assert "DATABASE_URL" not in config.summary()
    assert not hasattr(core.Signer, "_buy_spent_since")
    assert not hasattr(signer_client, "MAX_REPLY")
    assert not hasattr(signer_ledger, "DDL")
    assert not hasattr(signer_ledger.Ledger, "record_swap")
    assert not hasattr(signer_ledger.Ledger, "record")
    assert not hasattr(signer_rpc.Rpc, "block_height")
    assert not hasattr(signer_rpc.Rpc, "signature_status")

    # chain/signing.py strict bounds on n_req and len(signatures) using real wire-serialized VersionedTransactions
    kp = Keypair()
    m0 = MessageV0(MessageHeader(0, 0, 0), [kp.pubkey()], Hash.new_unique(), [], [])
    t0 = VersionedTransaction.from_bytes(bytes(VersionedTransaction.populate(m0, [])))
    with pytest.raises(signing.NotASigner, match="invalid num_required_signatures"):
        signing.signer_index(t0, kp.pubkey())

    m2 = MessageV0(MessageHeader(2, 0, 0), [kp.pubkey()], Hash.new_unique(), [], [])
    t2 = VersionedTransaction.from_bytes(bytes(VersionedTransaction.populate(m2, [Signature.default(), Signature.default()])))
    with pytest.raises(signing.NotASigner, match="invalid num_required_signatures"):
        signing.signer_index(t2, kp.pubkey())

    # Excess signatures (> n_req) refused in sign_transaction_b64
    msg = MessageV0.try_compile(
        kp.pubkey(),
        [transfer(TransferParams(from_pubkey=kp.pubkey(), to_pubkey=Pubkey.new_unique(), lamports=1))],
        [],
        Hash.new_unique(),
    )
    tx_excess = VersionedTransaction.populate(msg, [Signature.default(), Signature.default()])
    with pytest.raises(signing.NotASigner, match="expected at most 1"):
        signing.sign_transaction_b64(base64.b64encode(bytes(tx_excess)).decode(), kp)


def test_clean05e_logging_setup_caches_literals_and_scrubs_record_once(monkeypatch):
    secret = "Audit2SuperSecretToken987654"
    monkeypatch.setenv("HELIUS_API_KEY", secret)
    first = logging_setup._secret_literals()
    second = logging_setup._secret_literals()
    assert first is second  # cached tuple identity when env unchanged
    assert secret in first

    secret2 = "Audit2RotatedSecretToken12345"
    monkeypatch.setenv("HELIUS_API_KEY", secret2)
    third = logging_setup._secret_literals()
    assert third is not first and secret2 in third and secret not in third

    # _ScrubFilter scrubs each LogRecord at most once across multiple handlers
    scrub_calls = []
    real_scrub = logging_setup.scrub

    def _spy_scrub(text: str) -> str:
        scrub_calls.append(text)
        return real_scrub(text)

    monkeypatch.setattr(logging_setup, "scrub", _spy_scrub)
    f1, f2, f3 = logging_setup._ScrubFilter(), logging_setup._ScrubFilter(), logging_setup._ScrubFilter()
    rec = logging.LogRecord("test", logging.INFO, __file__, 1, "token=%s", (secret2,), None)
    assert f1.filter(rec) and f2.filter(rec) and f3.filter(rec)
    assert len(scrub_calls) == 1
    assert secret2 not in rec.getMessage() and "<redacted>" in rec.getMessage()


def test_clean05e_markets_for_book_checks_all_books_including_test_books(monkeypatch):
    assert "paper_rising" in markets.SOL.all_books
    assert markets.for_book("paper_rising") is markets.SOL
    rh_with_test = replace(markets.RH, test_books=("paper_rh_trial",))
    monkeypatch.setitem(markets.MARKETS, "rh", rh_with_test)
    assert "paper_rh_trial" in rh_with_test.all_books
    assert markets.for_book("paper_rh_trial") is rh_with_test
