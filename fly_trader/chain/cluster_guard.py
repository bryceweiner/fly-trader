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

import logging
import threading
import time
from urllib.parse import urlsplit, urlunsplit

from .. import config

log = logging.getLogger(__name__)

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


class RpcGenesisUnreachable(SigningRefused):
    """Raised when an RPC endpoint cannot be reached to probe ``getGenesisHash`` (distinct from a mismatch)."""

    def __init__(self, msg: str, *, cause: Exception | None = None):
        super().__init__(msg)
        self.cause = cause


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


def _dedupe_urls(candidates: list[str]) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for u in candidates:
        norm = _normalize_url(u)
        if norm and norm not in seen:
            seen.add(norm)
            urls.append(u)
    return urls


def _effective_rpc_role_groups() -> dict[str, list[str]]:
    """Group configured Solana RPC URLs by active role: ``read`` (primary + fallbacks), ``tx``, and ``signer`` (+ fallbacks).
    Fails closed with ``SigningRefused`` if no Solana RPC URL is configured."""
    sol_rpc = (getattr(config, "SOLANA_RPC_URL", None) or "").strip()
    primary = sol_rpc
    if not primary:
        helius_key = (getattr(config, "HELIUS_API_KEY", None) or "").strip()
        if helius_key:
            primary = f"https://mainnet.helius-rpc.com/?api-key={helius_key}"
    sol_fbs = _iter_url_items(getattr(config, "SOLANA_RPC_FALLBACK_URLS", ()))
    tx_rpc = (getattr(config, "SOLANA_TX_RPC_URL", None) or "").strip()
    signer_rpc = (getattr(config, "SIGNER_RPC_URL", None) or "").strip()
    signer_fbs = _iter_url_items(getattr(config, "SIGNER_RPC_FALLBACK_URLS", ()))

    groups: dict[str, list[str]] = {}
    read_urls = _dedupe_urls(([primary] if primary else []) + sol_fbs)
    if read_urls:
        groups["read"] = read_urls
    if tx_rpc:
        tx_urls = _dedupe_urls([tx_rpc])
        if tx_urls:
            groups["tx"] = tx_urls
    if signer_rpc or signer_fbs:
        signer_primary = signer_rpc or primary
        effective_signer_fbs = signer_fbs if signer_fbs else sol_fbs
        signer_urls = _dedupe_urls(([signer_primary] if signer_primary else []) + effective_signer_fbs)
        if signer_urls:
            groups["signer"] = signer_urls
    if not groups:
        raise SigningRefused("refusing: no Solana RPC URLs configured for genesis hash verification")
    return groups


def _effective_rpc_urls() -> list[str]:
    """Resolve every configured Solana RPC URL (primary / Helius default, tx, signer, and fallbacks),
    deduplicated by normalized URL. Fails closed with ``SigningRefused`` (a ``RuntimeError``) if none exist."""
    groups = _effective_rpc_role_groups()
    ordered: list[str] = []
    for role in ("read", "tx", "signer"):
        ordered.extend(groups.get(role, ()))
    return _dedupe_urls(ordered)


def verify_rpc_genesis(url: str, expected_cluster: str, *, rpc=None) -> str:
    """Verify ``url`` reports the pinned ``getGenesisHash`` for ``expected_cluster`` (TTL-cached per normalized URL).

    A passed-in ``rpc`` client is only used when it is not bound to a different URL, so one endpoint can never
    attest or poison the cache for another URL. Raises ``SigningRefused`` on a genesis hash mismatch and
    ``RpcGenesisUnreachable(SigningRefused)`` on transport/probe unavailability.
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
    owned_client = False
    if client is not None:
        bound = getattr(client, "_url", None) or getattr(client, "url", None)
        if bound and _normalize_url(str(bound)) != norm_url:
            client = None
    if client is None:
        from .rpc import HttpSolanaRpc
        client = HttpSolanaRpc(url=url)
        owned_client = True
    try:
        if hasattr(client, "_post") and getattr(client, "_fallback_urls", ()):
            payload = {"jsonrpc": "2.0", "id": client._next_id(), "method": "getGenesisHash", "params": []}
            got = client._post(payload, "getGenesisHash", None, url=url)
        else:
            got = client.call("getGenesisHash", [])
    except SigningRefused:
        raise
    except Exception as e:
        raise RpcGenesisUnreachable(
            f"refusing: getGenesisHash failed for {expected_cluster}: {type(e).__name__}",
            cause=e,
        ) from None
    finally:
        if owned_client:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    log.debug("failed closing temporary genesis-probe RPC client", exc_info=True)
    if not isinstance(got, str) or got != want:
        raise SigningRefused(f"refusing: RPC genesis hash {got!r} does not match {expected_cluster} ({want})")
    with _GENESIS_LOCK:
        _GENESIS_CACHE[norm_url] = (norm_url, got, time.monotonic())
    return got


def _verify_role_groups(groups: dict[str, list[str]], cluster: str, *, rpc=None) -> None:
    """Verify configured RPC URLs per active role.

    - Any URL reporting a genesis hash mismatch ALWAYS fails closed immediately with ``SigningRefused``.
    - Transport unavailability of an individual URL does not block signing/exits/withdrawals as long as every
      active role has at least one reachable genesis-verified URL (and unverified URLs are still checked lazily
      before use in ``HttpSolanaRpc._post`` / ``signer.rpc.Rpc._call_url``).
    """
    if not groups:
        raise SigningRefused("refusing: no Solana RPC URLs configured for genesis hash verification")
    all_norms = {_normalize_url(u) for urls in groups.values() for u in urls if _normalize_url(u)}
    if not all_norms:
        raise SigningRefused("refusing: no Solana RPC URLs configured for genesis hash verification")
    rpc_bound = (getattr(rpc, "_url", None) or getattr(rpc, "url", None)) if rpc is not None else None
    rpc_norm = _normalize_url(str(rpc_bound)) if rpc_bound else None
    probed: dict[str, tuple[bool, RpcGenesisUnreachable | None]] = {}

    for role, urls in groups.items():
        verified = 0
        last_unreach: RpcGenesisUnreachable | None = None
        for url in urls:
            norm_u = _normalize_url(url)
            if norm_u in probed:
                ok, err = probed[norm_u]
            else:
                if rpc is not None and rpc_norm is not None and rpc_norm == norm_u:
                    url_rpc = rpc
                elif rpc is not None and rpc_norm is None and len(all_norms) == 1:
                    url_rpc = rpc
                else:
                    url_rpc = None
                try:
                    verify_rpc_genesis(url, cluster, rpc=url_rpc)
                    ok, err = True, None
                except RpcGenesisUnreachable as e:
                    ok, err = False, e
                probed[norm_u] = (ok, err)
            if ok:
                verified += 1
            else:
                last_unreach = err
        if verified == 0:
            if last_unreach is not None:
                raise last_unreach
            raise SigningRefused(f"refusing: no reachable genesis-verified RPC URL for role {role!r}")


def _verify_urls(urls: list[str], cluster: str, *, rpc=None) -> None:
    if not urls:
        raise SigningRefused("refusing: no Solana RPC URLs configured for genesis hash verification")
    _verify_role_groups({"default": urls}, cluster, rpc=rpc)


def assert_signing_allowed(*, rpc=None) -> None:
    cluster = config.SOLANA_CLUSTER
    if cluster != "mainnet-beta":
        raise SigningRefused(f"refusing to sign on cluster {cluster!r}: only mainnet-beta is allowed")
    if not config.LIVE_ENABLED:
        raise SigningRefused("refusing to sign: LIVE_ENABLED=0 (disabled by operator)")
    missing = config.live_prerequisites_missing()
    if missing:
        raise SigningRefused("refusing to sign: live prerequisites missing: " + ", ".join(missing))
    _verify_role_groups(_effective_rpc_role_groups(), cluster, rpc=rpc)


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
    _verify_role_groups(_effective_rpc_role_groups(), config.SOLANA_CLUSTER, rpc=rpc)
