import pytest

from fly_trader import config
from fly_trader.chain.cluster_guard import (
    MAINNET_GENESIS_HASH,
    SigningRefused,
    assert_signing_allowed,
    clear_genesis_cache,
    signing_allowed,
)


@pytest.fixture(autouse=True)
def _clean_genesis_cache():
    clear_genesis_cache()
    yield
    clear_genesis_cache()


def _open_gate(monkeypatch):
    clear_genesis_cache()
    monkeypatch.setattr(config, "SOLANA_CLUSTER", "mainnet-beta")
    monkeypatch.setattr(config, "LIVE_ENABLED", True)
    monkeypatch.setattr(config, "live_prerequisites_missing", lambda: [])
    monkeypatch.setattr(config, "SOLANA_RPC_URL", "https://rpc.test.invalid", raising=False)
    monkeypatch.setattr(config, "SOLANA_TX_RPC_URL", None, raising=False)
    monkeypatch.setattr(config, "SIGNER_RPC_URL", None, raising=False)
    monkeypatch.setattr(config, "SOLANA_RPC_FALLBACK_URLS", (), raising=False)
    monkeypatch.setattr(config, "SIGNER_RPC_FALLBACK_URLS", (), raising=False)
    monkeypatch.setattr(
        "fly_trader.chain.rpc.HttpSolanaRpc.call",
        lambda self, method, params=None: MAINNET_GENESIS_HASH if method == "getGenesisHash" else None,
    )


def test_default_deny(monkeypatch):
    monkeypatch.setattr(config, "LIVE_ENABLED", False)
    with pytest.raises(SigningRefused, match="LIVE_ENABLED"):
        assert_signing_allowed()
    assert signing_allowed() is False


def test_wrong_cluster_refused_even_when_live(monkeypatch):
    _open_gate(monkeypatch)
    monkeypatch.setattr(config, "SOLANA_CLUSTER", "devnet")
    with pytest.raises(SigningRefused, match="devnet"):
        assert_signing_allowed()


def test_missing_prerequisite_refused(monkeypatch):
    _open_gate(monkeypatch)
    monkeypatch.setattr(config, "live_prerequisites_missing", lambda: ["BOT_PRIVATE_KEY"])
    with pytest.raises(SigningRefused, match="BOT_PRIVATE_KEY"):
        assert_signing_allowed()


def test_allowed_only_under_the_full_conjunction(monkeypatch):
    _open_gate(monkeypatch)
    assert assert_signing_allowed() is None
    assert signing_allowed() is True
