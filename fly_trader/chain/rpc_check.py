"""Read-only RPC read+simulate coherency smoke check against mainnet.

Compares a candidate Solana RPC (default configured Solana RPC) against a reference mainnet RPC
(default ``https://api.mainnet-beta.solana.com``) WITHOUT signing or broadcasting anything:
- finalized slot lag (``getSlot``)
- trading wallet SOL balance (``getBalance``, confirmed)
- Token and Token-2022 account sets (``getTokenAccountsByOwner``, confirmed) — catches ghost closed ATAs
- self-coherency of ``getMultipleAccounts`` (confirmed) vs an unsigned 0-lamport self-transfer
  ``simulateTransaction`` (processed, ``sigVerify=False``, ``replaceRecentBlockhash=True``) — catches
  cache/state drift between pre-read and simulation that trips signer policy checks.
"""
from __future__ import annotations

import base64
import struct
from typing import Any

import httpx
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.message import MessageV0
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.transaction import VersionedTransaction

from .. import config
from ..logging_setup import scrub
from .rpc import TOKEN_2022_PROGRAM_ID, TOKEN_PROGRAM_ID

SYSTEM_PROGRAM_ID = Pubkey.from_string("11111111111111111111111111111111")
DEFAULT_REF_URL = "https://api.mainnet-beta.solana.com"
BASE_FEE_LAMPORTS = 5_000
MAX_SLOT_LAG = 150
TIMEOUT_S = 15.0


def _build_noop_tx_b64(wallet: str, extra_addrs: list[str] = ()) -> str:
    """Unsigned 0-lamport self-transfer with optional read-only extra accounts (never broadcast; used only so
    ``simulateTransaction`` loads and returns those accounts for coherency checks)."""
    pk = Pubkey.from_string(wallet)
    metas = [
        AccountMeta(pk, is_signer=True, is_writable=True),
        AccountMeta(pk, is_signer=False, is_writable=True),
        *(AccountMeta(Pubkey.from_string(a), is_signer=False, is_writable=False) for a in extra_addrs if a != wallet),
    ]
    ix = Instruction(SYSTEM_PROGRAM_ID, struct.pack("<IQ", 2, 0), metas)
    msg = MessageV0.try_compile(pk, [ix], [], Hash.default())
    tx = VersionedTransaction.populate(msg, [Signature.default()])
    return base64.b64encode(bytes(tx)).decode("ascii")


def _rpc_call(client: httpx.Client, url: str, method: str, params: list[Any]) -> Any:
    try:
        r = client.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        r.raise_for_status()
        body = r.json()
    except httpx.HTTPError as e:
        raise RuntimeError(f"{method}: {type(e).__name__}: {scrub(str(e))}") from None
    except ValueError:
        raise RuntimeError(f"{method}: non-JSON response") from None
    if not isinstance(body, dict):
        raise RuntimeError(f"{method}: unexpected response shape {type(body).__name__}")
    if body.get("error"):
        raise RuntimeError(f"{method}: {scrub(str(body['error']))}")
    return body.get("result")


def _token_map(client: httpx.Client, url: str, wallet: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for prog in (TOKEN_PROGRAM_ID, TOKEN_2022_PROGRAM_ID):
        res = _rpc_call(client, url, "getTokenAccountsByOwner", [wallet, {"programId": prog}, {"encoding": "jsonParsed", "commitment": "confirmed"}])
        for it in (res or {}).get("value") or []:
            info = it["account"]["data"]["parsed"]["info"]
            out[str(it["pubkey"])] = {
                "mint": str(info["mint"]),
                "amount": int(info["tokenAmount"]["amount"]),
                "lamports": int(it["account"].get("lamports") or 0),
                "program": prog,
            }
    return out


def check_coherency(
    target_url: str,
    wallet: str,
    *,
    ref_url: str = DEFAULT_REF_URL,
    max_slot_lag: int = MAX_SLOT_LAG,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run the read+simulate coherency check and return a JSON-serializable report with ``ok``."""
    own_client = client is None
    c = client or httpx.Client(timeout=TIMEOUT_S)
    try:
        ref_slot = int(_rpc_call(c, ref_url, "getSlot", [{"commitment": "finalized"}]))
        tgt_slot = int(_rpc_call(c, target_url, "getSlot", [{"commitment": "finalized"}]))
        slot_lag = ref_slot - tgt_slot

        ref_bal = int((_rpc_call(c, ref_url, "getBalance", [wallet, {"commitment": "confirmed"}]))["value"])
        tgt_bal = int((_rpc_call(c, target_url, "getBalance", [wallet, {"commitment": "confirmed"}]))["value"])
        bal_diff = tgt_bal - ref_bal

        ref_accts = _token_map(c, ref_url, wallet)
        tgt_accts = _token_map(c, target_url, wallet)
        ghost_accts = sorted(set(tgt_accts) - set(ref_accts))
        missing_accts = sorted(set(ref_accts) - set(tgt_accts))
        changed_accts = {
            k: {"target": tgt_accts[k], "ref": ref_accts[k]}
            for k in sorted(set(tgt_accts) & set(ref_accts))
            if tgt_accts[k]["amount"] != ref_accts[k]["amount"] or tgt_accts[k]["lamports"] != ref_accts[k]["lamports"]
        }

        # Self-coherency: compare getMultipleAccounts (confirmed) vs simulateTransaction (processed) on target RPC
        extra_addrs = sorted(tgt_accts)[:16]
        probe_addrs = [wallet, *extra_addrs]
        gma_vals = (_rpc_call(c, target_url, "getMultipleAccounts", [probe_addrs, {"encoding": "base64", "commitment": "confirmed"}]))["value"]
        tx_b64 = _build_noop_tx_b64(wallet, extra_addrs)
        sim_res = (_rpc_call(
            c, target_url, "simulateTransaction",
            [tx_b64, {
                "encoding": "base64",
                "sigVerify": False,
                "replaceRecentBlockhash": True,
                "commitment": "processed",
                "accounts": {"encoding": "base64", "addresses": probe_addrs},
            }],
        ))["value"]
        sim_err = sim_res.get("err")
        sim_vals = sim_res.get("accounts") or []

        sim_mismatches: list[dict[str, Any]] = []
        for addr, pre, sim in zip(probe_addrs, gma_vals, sim_vals):
            pre_lam = int(pre["lamports"]) if pre is not None else None
            sim_lam = int(sim["lamports"]) if sim is not None else None
            expected = (pre_lam - BASE_FEE_LAMPORTS) if (addr == wallet and pre_lam is not None) else pre_lam
            if (pre is None) != (sim is None) or sim_lam != expected:
                sim_mismatches.append({"address": addr, "gma_lamports": pre_lam, "expected_sim_lamports": expected, "sim_lamports": sim_lam})

        issues: list[str] = []
        if slot_lag > max_slot_lag:
            issues.append(f"finalized slot lag {slot_lag} > {max_slot_lag}")
        if bal_diff != 0:
            issues.append(f"getBalance drift {bal_diff:+d} lamports vs reference")
        if ghost_accts:
            issues.append(f"ghost token account(s) absent on reference: {ghost_accts}")
        if missing_accts:
            issues.append(f"missing token account(s) present on reference: {missing_accts}")
        if changed_accts:
            issues.append(f"token account mismatch(es) vs reference: {sorted(changed_accts)}")
        if sim_err is not None:
            issues.append(f"simulateTransaction failed: {sim_err}")
        if len(sim_vals) != len(probe_addrs):
            issues.append(f"simulateTransaction returned {len(sim_vals)} accounts for {len(probe_addrs)} requested")
        if sim_mismatches:
            issues.append(f"getMultipleAccounts vs simulateTransaction mismatch: {sim_mismatches}")

        return {
            "ok": not issues,
            "wallet": wallet,
            "ref_slot": ref_slot,
            "target_slot": tgt_slot,
            "slot_lag": slot_lag,
            "ref_balance_lamports": ref_bal,
            "target_balance_lamports": tgt_bal,
            "balance_diff_lamports": bal_diff,
            "ref_token_accounts": len(ref_accts),
            "target_token_accounts": len(tgt_accts),
            "ghost_accounts": ghost_accts,
            "missing_accounts": missing_accts,
            "changed_accounts": changed_accts,
            "sim_err": sim_err,
            "sim_mismatches": sim_mismatches,
            "issues": issues,
        }
    finally:
        if own_client:
            c.close()


def default_wallet() -> str:
    from ..chain.keys import bot_pubkey
    return bot_pubkey()
