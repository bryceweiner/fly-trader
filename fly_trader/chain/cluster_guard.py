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
import time
from urllib.parse import urlsplit, urlunsplit

from .. import config

MAINNET_GENESIS_HASH = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d"
DEVNET_GENESIS_HASH = "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG"
GENESIS_HASHES: dict[str, str] = {
    "mainnet-beta": MAINNET_GENESIS_HASH,
    "devnet": DEVNET_GENESIS_HASH,
}
GENESIS_CACHE_TTL_S = 300.0

# normalized_url -> (normalized_url, genesis_hash, fetched_monotonic)
_GENESIS_CACHE: dict[str, tuple[str, str, float]] = {}
_GENESIS_LOCK = threading.Lock()


class SigningRefused(RuntimeError):
    """Raised instead of signing when the live gate is not fully open."""


def clear_genesis_cache() -> None:
    with _GENESIS_LOCK:
        _GENESIS_CACHE.clear()


def _normalize_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    p = urlsplit(raw)
    if not p.scheme or not p.netloc:
        return raw.rstrip("/")
    path = p.path.rstrip("/") or "/"
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), path, p.query, ""))


def _iter_url_items(val) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [x.strip() for x in val.split(",") if x.strip()]
    out: list[str] = []
    for item in val:
        s = str(item or "").strip()
        if s:
            out.append(s)
    return out


def _effective_rpc_urls() -> list[str]:
    """Resolve every configured Solana RPC URL (primary / Helius default, tx, signer, and fallbacks),
    deduplicated by normalized URL. Fails closed with ``SigningRefused`` (a ``RuntimeError``) if none exist."""
    candidates: list[str] = []
    sol_rpc = (getattr(config, "SOLANA_RPC_URL", None) or "").strip()
    if sol_rpc:
        candidates.append(sol_rpc)
    else:
        helius_key = (getattr(config, "HELIUS_API_KEY", None) or "").strip()
        if helius_key:
            candidates.append(f"https://mainnet.helius-rpc.com/?api-key={helius_key}")
    tx_rpc = (getattr(config, "SOLANA_TX_RPC_URL", None) or "").strip()
    if tx_rpc:
        candidates.append(tx_rpc)
    signer_rpc = (getattr(config, "SIGNER_RPC_URL", None) or "").strip()
    if signer_rpc:
        candidates.append(signer_rpc)
    candidates.extend(_iter_url_items(getattr(config, "SOLANA_RPC_FALLBACK_URLS", ())))
    candidates.extend(_iter_url_items(getattr(config, "SIGNER_RPC_FALLBACK_URLS", ())))

    seen: set[str] = set()
    urls: list[str] = []
    for u in candidates:
        norm = _normalize_url(u)
        if norm and norm not in seen:
            seen.add(norm)
            urls.append(u)
    if not urls:
        raise SigningRefused("refusing: no Solana RPC URLs configured for genesis hash verification")
    return urls


def verify_rpc_genesis(url: str, expected_cluster: str, *, rpc=None) -> str:
    """Verify ``url`` reports the pinned ``getGenesisHash`` for ``expected_cluster`` (TTL-cached per normalized URL).

    A passed-in ``rpc`` client is only used when it is not bound to a different URL, so one endpoint can never
    attest or poison the cache for another URL.
    """
    want = GENESIS_HASHES.get(expected_cluster)
    if not want:
        raise SigningRefused(f"refusing: no pinned genesis hash for cluster {expected_cluster!r}")
    norm_url = _normalize_url(url)
    if not norm_url:
        raise SigningRefused("refusing: empty RPC URL for genesis hash verification")
    now_mono = time.monotonic()
    with _GENESIS_LOCK:
        entry = _GENESIS_CACHE.get(norm_url)
    if entry is not None:
        cached_url, cached_hash, fetched_mono = entry
        if cached_url == norm_url and (now_mono - fetched_mono) < GENESIS_CACHE_TTL_S:
            if cached_hash != want:
                raise SigningRefused(f"refusing: RPC genesis hash {cached_hash!r} does not match {expected_cluster} ({want})")
            return cached_hash
    client = rpc
    if client is not None:
        bound = getattr(client, "_url", None) or getattr(client, "url", None)
        if bound and _normalize_url(str(bound)) != norm_url:
            client = None
    if client is None:
        from .rpc import HttpSolanaRpc
        client = HttpSolanaRpc(url=url)
    try:
        if hasattr(client, "_post") and getattr(client, "_fallback_urls", ()):
            payload = {"jsonrpc": "2.0", "id": client._next_id(), "method": "getGenesisHash", "params": []}
            got = client._post(payload, "getGenesisHash", None, url=url)
        else:
            got = client.call("getGenesisHash", [])
    except Exception as e:
        raise SigningRefused(f"refusing: getGenesisHash failed for {expected_cluster}: {type(e).__name__}") from None
    if not isinstance(got, str) or got != want:
        raise SigningRefused(f"refusing: RPC genesis hash {got!r} does not match {expected_cluster} ({want})")
    with _GENESIS_LOCK:
        _GENESIS_CACHE[norm_url] = (norm_url, got, time.monotonic())
    return got


def _verify_urls(urls: list[str], cluster: str, *, rpc=None) -> None:
    if not urls:
        raise SigningRefused("refusing: no Solana RPC URLs configured for genesis hash verification")
    rpc_bound = (getattr(rpc, "_url", None) or getattr(rpc, "url", None)) if rpc is not None else None
    rpc_norm = _normalize_url(str(rpc_bound)) if rpc_bound else None
    for url in urls:
        norm_u = _normalize_url(url)
        if rpc is not None and rpc_norm is not None and rpc_norm == norm_u:
            url_rpc = rpc
        elif rpc is not None and rpc_norm is None and len(urls) == 1:
            url_rpc = rpc
        else:
            url_rpc = None
        verify_rpc_genesis(url, cluster, rpc=url_rpc)


def assert_signing_allowed(*, rpc=None) -> None:
    cluster = config.SOLANA_CLUSTER
    if cluster != "mainnet-beta":
        raise SigningRefused(f"refusing to sign on cluster {cluster!r}: only mainnet-beta is allowed")
    if not config.LIVE_ENABLED:
        raise SigningRefused("refusing to sign: LIVE_ENABLED=0 (disabled by operator)")
    missing = config.live_prerequisites_missing()
    if missing:
        raise SigningRefused("refusing to sign: live prerequisites missing: " + ", ".join(missing))
    _verify_urls(_effective_rpc_urls(), cluster, rpc=rpc)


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
    _verify_urls(_effective_rpc_urls(), config.SOLANA_CLUSTER, rpc=rpc)
