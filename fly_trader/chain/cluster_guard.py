"""Default-deny signing gate (plan §9; pattern from better_bot code/solana_client.py:28-52).

Every path that signs a transaction calls ``assert_signing_allowed()`` first. Reads (balances,
quotes, signature statuses) never do. Signing is allowed only when ALL of these hold:
``SOLANA_CLUSTER == 'mainnet-beta'`` (the only cluster where the graduated-memecoin universe
exists), ``LIVE_ENABLED=1``, and ``config.live_prerequisites_missing()`` is empty (capital, position
cap, gas reserve, bot key and API keys all set). ``config`` attributes are read at call time so a
test can monkeypatch them.

The one exception is a withdrawal to the operator's own wallet (``assert_withdraw_allowed``,
chain/withdraw.py): it takes money out of the fly's reach and never trades, so it needs no LIVE_ENABLED.
"""
from __future__ import annotations

import threading

from .. import config

MAINNET_GENESIS_HASH = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d"
DEVNET_GENESIS_HASH = "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG"
GENESIS_HASHES: dict[str, str] = {
    "mainnet-beta": MAINNET_GENESIS_HASH,
    "devnet": DEVNET_GENESIS_HASH,
}

_GENESIS_CACHE: dict[str, str] = {}
_GENESIS_LOCK = threading.Lock()


class SigningRefused(RuntimeError):
    """Raised instead of signing when the live gate is not fully open."""


def clear_genesis_cache() -> None:
    with _GENESIS_LOCK:
        _GENESIS_CACHE.clear()


def verify_rpc_genesis(url: str, expected_cluster: str, *, rpc=None) -> str:
    """Verify ``url`` reports the pinned ``getGenesisHash`` for ``expected_cluster`` (cached per URL)."""
    want = GENESIS_HASHES.get(expected_cluster)
    if not want:
        raise SigningRefused(f"refusing: no pinned genesis hash for cluster {expected_cluster!r}")
    with _GENESIS_LOCK:
        cached = _GENESIS_CACHE.get(url)
    if cached is not None:
        if cached != want:
            raise SigningRefused(f"refusing: RPC genesis hash {cached!r} does not match {expected_cluster} ({want})")
        return cached
    client = rpc
    if client is None:
        from .rpc import HttpSolanaRpc
        client = HttpSolanaRpc(url=url)
    try:
        got = client.call("getGenesisHash", [])
    except Exception as e:
        raise SigningRefused(f"refusing: getGenesisHash failed for {expected_cluster}: {type(e).__name__}") from None
    if not isinstance(got, str) or got != want:
        raise SigningRefused(f"refusing: RPC genesis hash {got!r} does not match {expected_cluster} ({want})")
    with _GENESIS_LOCK:
        _GENESIS_CACHE[url] = got
    return got


def _verify_urls(checks: list[tuple[str | None, str]], *, rpc=None) -> None:
    for url, cluster in checks:
        if url:
            verify_rpc_genesis(url, cluster, rpc=rpc)


def _solana_rpc_urls(cluster: str, *, rpc=None) -> list[tuple[str | None, str]]:
    rpc_url = getattr(config, "SOLANA_RPC_URL", None) or (config.helius_http_url() if rpc is not None and config.HELIUS_API_KEY else None)
    tx_url = getattr(config, "SOLANA_TX_RPC_URL", None)
    return [(rpc_url, cluster), (tx_url, cluster)]


def assert_signing_allowed(*, rpc=None) -> None:
    cluster = config.SOLANA_CLUSTER
    if cluster != "mainnet-beta":
        raise SigningRefused(f"refusing to sign on cluster {cluster!r}: only mainnet-beta is allowed")
    if not config.LIVE_ENABLED:
        raise SigningRefused("refusing to sign: LIVE_ENABLED=0 (disabled by operator)")
    missing = config.live_prerequisites_missing()
    if missing:
        raise SigningRefused("refusing to sign: live prerequisites missing: " + ", ".join(missing))
    _verify_urls(_solana_rpc_urls(cluster, rpc=rpc), rpc=rpc)


def signing_allowed() -> bool:
    try:
        assert_signing_allowed()
        return True
    except SigningRefused:
        return False


def assert_withdraw_allowed(dest: str, *, rpc=None) -> None:
    """A withdrawal of the bot's SOL (chain/withdraw.py): mainnet, and only to a wallet listed in FUNDING_ADDRESSES — the
    list lives in .env and is never typed into the console, so whoever reaches the console can at most send the bot's SOL
    to its owner."""
    if config.SOLANA_CLUSTER != "mainnet-beta":
        raise SigningRefused(f"refusing to withdraw on cluster {config.SOLANA_CLUSTER!r}: the bot wallet is on mainnet-beta")
    if dest not in config.FUNDING_ADDRESSES:
        raise SigningRefused(f"refusing: {dest} is not one of your FUNDING_ADDRESSES (.env)")
    _verify_urls(_solana_rpc_urls(config.SOLANA_CLUSTER, rpc=rpc), rpc=rpc)
