"""Inspect Solana VersionedTransactions: signer slot lookup, transaction id, and program-id summaries.

All production swap signing runs inside ``fly_trader/signer/core.py`` after two-layer policy and simulation
verification; this module provides read-only inspection helpers shared by ``execution/broker_live.py`` and tests.
"""
from __future__ import annotations

import base64

from solders.transaction import VersionedTransaction


class NotASigner(ValueError):
    """Our pubkey is absent from the static keys or sits outside the signer range."""


def _as_tx(tx) -> VersionedTransaction:
    if isinstance(tx, VersionedTransaction):
        return tx
    if isinstance(tx, str):
        tx = base64.b64decode(tx)
    return VersionedTransaction.from_bytes(bytes(tx))


def signer_index(tx, pubkey) -> int:
    """Index of ``pubkey`` among the static account keys, verified to be a required signer."""
    tx = _as_tx(tx)
    msg = tx.message
    keys = list(msg.account_keys)
    n_req = msg.header.num_required_signatures
    if not (1 <= n_req <= len(keys)):
        raise NotASigner(f"invalid num_required_signatures={n_req} for {len(keys)} static account key(s)")
    if pubkey not in keys:
        raise NotASigner(f"{pubkey} is not among the transaction's static account keys")
    idx = keys.index(pubkey)
    if idx >= n_req:
        raise NotASigner(f"{pubkey} is account {idx} but only the first {n_req} account(s) sign")
    return idx


def transaction_id(tx) -> str:
    """The transaction signature (first signature) of a signed transaction."""
    return str(_as_tx(tx).signatures[0])


def static_program_ids(tx) -> list[str]:
    """Program ids of the compiled instructions that resolve to STATIC account keys, unique, in order.
    Program ids that live in address lookup tables are not resolved in v1 (see ``n_lookup_programs``)."""
    msg = _as_tx(tx).message
    keys = [str(k) for k in msg.account_keys]
    out: list[str] = []
    for ci in msg.instructions:
        i = ci.program_id_index
        if i < len(keys) and keys[i] not in out:
            out.append(keys[i])
    return out


def n_lookup_programs(tx) -> int:
    """How many compiled instructions reference a program id from an address lookup table."""
    msg = _as_tx(tx).message
    n_static = len(msg.account_keys)
    return sum(1 for ci in msg.instructions if ci.program_id_index >= n_static)
