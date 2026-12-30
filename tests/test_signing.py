"""Transaction inspection helpers: signer slot bounds, transaction_id, and program-id extraction."""
import base64

import pytest
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import MessageV0, to_bytes_versioned
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import TransferParams, transfer
from solders.transaction import VersionedTransaction

from fly_trader.chain import signing
from fly_trader.chain.signing import (NotASigner, n_lookup_programs, signer_index,
                                      static_program_ids, transaction_id)

SYSTEM = "11111111111111111111111111111111"


def _message(payer: Keypair, extra_signer: Keypair | None = None) -> MessageV0:
    ixs = [transfer(TransferParams(from_pubkey=payer.pubkey(), to_pubkey=Pubkey.new_unique(), lamports=1000))]
    if extra_signer is not None:
        ixs.append(Instruction(Pubkey.from_string(SYSTEM), b"\x00",
                               [AccountMeta(extra_signer.pubkey(), True, True), AccountMeta(Pubkey.new_unique(), False, True)]))
    return MessageV0.try_compile(payer.pubkey(), ixs, [], Hash.new_unique())


def _unsigned_b64(msg: MessageV0, sigs: list[Signature] | None = None) -> str:
    n = msg.header.num_required_signatures
    tx = VersionedTransaction.populate(msg, sigs or [Signature.default()] * n)
    return base64.b64encode(bytes(tx)).decode()


def test_dead_sign_transaction_b64_removed():
    assert not hasattr(signing, "sign_transaction_b64")


def test_signer_index_and_transaction_id_for_fee_payer_and_extra_signer():
    payer, other = Keypair(), Keypair()
    msg = _message(payer, other)
    b64 = _unsigned_b64(msg)
    assert signer_index(b64, payer.pubkey()) == 0
    assert signer_index(b64, other.pubkey()) == 1
    payer_sig = payer.sign_message(to_bytes_versioned(msg))
    other_sig = other.sign_message(to_bytes_versioned(msg))
    signed_b64 = _unsigned_b64(msg, [payer_sig, other_sig])
    assert transaction_id(signed_b64) == str(payer_sig)
    tx = VersionedTransaction.from_bytes(base64.b64decode(signed_b64))
    assert tx.verify_with_results() == [True, True]


def test_keypair_that_is_not_a_signer_raises():
    payer, stranger = Keypair(), Keypair()
    with pytest.raises(NotASigner):
        signer_index(_unsigned_b64(_message(payer)), stranger.pubkey())


def test_present_but_non_signer_account_raises():
    payer, dest = Keypair(), Keypair()
    ix = transfer(TransferParams(from_pubkey=payer.pubkey(), to_pubkey=dest.pubkey(), lamports=1))
    msg = MessageV0.try_compile(payer.pubkey(), [ix], [], Hash.new_unique())
    assert dest.pubkey() in list(msg.account_keys)
    with pytest.raises(NotASigner, match="only the first 1"):
        signer_index(_unsigned_b64(msg), dest.pubkey())


def test_static_program_ids():
    payer = Keypair()
    b64 = _unsigned_b64(_message(payer))
    assert static_program_ids(b64) == [SYSTEM]
    assert n_lookup_programs(b64) == 0
