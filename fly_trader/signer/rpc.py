"""The signer's own Solana JSON-RPC client (its own provider: SIGNER_RPC_URL, not the brain's), and Jupiter's public
price endpoint for the value check. httpx only."""
from __future__ import annotations

import base64
import logging
import math
import re
import threading
import time

import httpx
from solders.pubkey import Pubkey

log = logging.getLogger("fly.signer.rpc")
PRICE_URL = "https://lite-api.jup.ag/price/v3"
DEFAULT_UNHEALTHY_TTL_S = 30.0
_URL_PASS = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^:/\s]+:)[^@\s]+(@)")
_API_KEY_QS = re.compile(r"([?&](?:api[-_]?key|token|auth|secret|password|key)=)[^&\s\"']+", re.IGNORECASE)
_URL_PATH_TOKEN = re.compile(r"(https?://[^/\s?#]+/(?:v\d+/)?)[A-Za-z0-9_\-]{20,}", re.IGNORECASE)
_B58_SECRET = re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{87,88}\b")


def _scrub(text: str) -> str:
    s = str(text)
    s = _URL_PASS.sub(r"\1<redacted>\2", s)
    s = _API_KEY_QS.sub(r"\1<redacted>", s)
    s = _URL_PATH_TOKEN.sub(r"\1<redacted>", s)
    s = _B58_SECRET.sub("<secret>", s)
    return s


def _is_failover_http(status_code: int) -> bool:
    return status_code in (401, 403, 429) or status_code >= 500


def _is_failover_rpc_error(err) -> bool:
    return isinstance(err, dict) and err.get("code") == -32005


def _is_rate_limit_text(text: str) -> bool:
    t = (text or "").lower()
    return "429" in t or "rate limit" in t or "too many requests" in t


class RpcError(RuntimeError):
    def __init__(self, msg: str, *, failover: bool = False, cooldown: bool = True):
        super().__init__(msg)
        self.failover = bool(failover)
        self.cooldown = bool(cooldown)


class _PinnedRpc:
    """View over a parent ``Rpc`` pinned strictly to one backend URL so every parallel read and simulation chunk
    inside a single ``sign_swap`` attempt observes the same RPC node."""

    def __init__(self, parent: "Rpc", url: str):
        self._parent = parent
        self.url = url

    def call(self, method: str, params: list):
        return self._parent._call_url(self.url, method, params)

    def accounts_with_slots(self, keys: list[Pubkey], commitment: str = "confirmed") -> tuple[list[dict | None], list[int]]:
        return self._parent._accounts_with_slots(self.call, keys, commitment)

    def accounts(self, keys: list[Pubkey], commitment: str = "confirmed") -> list[dict | None]:
        return self._parent._accounts(self.call, keys, commitment)

    def account(self, key: Pubkey, commitment: str = "confirmed") -> dict | None:
        return self.accounts([key], commitment)[0]

    def token_accounts(self, owner: Pubkey, program: Pubkey) -> list[Pubkey]:
        v = self.call("getTokenAccountsByOwner", [str(owner), {"programId": str(program)}, {"encoding": "base64", "commitment": "confirmed",
                                                                                           "dataSlice": {"offset": 0, "length": 0}}])["value"]
        return [Pubkey.from_string(a["pubkey"]) for a in v]

    def simulate_with_slot(self, tx_b64: str, addresses: list[Pubkey]) -> tuple[dict, int | None]:
        return self._parent._simulate_with_slot(self.call, tx_b64, addresses)

    def simulate(self, tx_b64: str, addresses: list[Pubkey]) -> dict:
        return self._parent._simulate(self.call, tx_b64, addresses)

    def blockhash(self) -> tuple[str, int]:
        v = self.call("getLatestBlockhash", [{"commitment": "confirmed"}])["value"]
        return v["blockhash"], int(v["lastValidBlockHeight"])


class Rpc:
    def __init__(self, url: str, timeout: float = 20.0, *,
                 fallback_urls: list[str] | tuple[str, ...] = (),
                 unhealthy_ttl_s: float = DEFAULT_UNHEALTHY_TTL_S):
        if not url:
            raise RpcError("the signer needs its own RPC URL (SIGNER_RPC_URL)")
        urls: list[str] = [url.strip()]
        for u in fallback_urls or ():
            us = str(u).strip()
            if us and us not in urls:
                urls.append(us)
        self.url = urls[0]
        self.urls: tuple[str, ...] = tuple(urls)
        self.http = httpx.Client(timeout=timeout)
        self._unhealthy_ttl_s = float(unhealthy_ttl_s)
        self._unhealthy_until: dict[str, float] = {}
        self._health_lock = threading.Lock()

    def close(self) -> None:
        self.http.close()

    def candidate_urls(self) -> list[str]:
        """Configured URLs ordered healthy-first; cooled-down URLs follow by earliest expiry so all are still tried if needed."""
        now = time.monotonic()
        with self._health_lock:
            healthy = [u for u in self.urls if self._unhealthy_until.get(u, 0.0) <= now]
            unhealthy = sorted((u for u in self.urls if self._unhealthy_until.get(u, 0.0) > now),
                               key=lambda u: self._unhealthy_until[u])
        return healthy + unhealthy

    def mark_unhealthy(self, url: str, cooldown_s: float | None = None) -> None:
        if len(self.urls) <= 1:
            return
        ttl = self._unhealthy_ttl_s if cooldown_s is None else float(cooldown_s)
        with self._health_lock:
            self._unhealthy_until[url] = time.monotonic() + ttl

    def mark_healthy(self, url: str) -> None:
        with self._health_lock:
            self._unhealthy_until.pop(url, None)

    def view(self, url: str) -> _PinnedRpc:
        return _PinnedRpc(self, url)

    def _verify_url_genesis(self, url: str) -> None:
        from .. import config
        from ..chain.cluster_guard import GENESIS_HASHES, RpcGenesisUnreachable, verify_rpc_genesis
        cluster = config.SOLANA_CLUSTER
        if cluster not in GENESIS_HASHES:
            return
        try:
            verify_rpc_genesis(url, cluster, rpc=self.view(url))
        except RpcGenesisUnreachable as e:
            if isinstance(e.cause, RpcError):
                raise e.cause from None
            raise

    def _call_url(self, url: str, method: str, params: list):
        if method != "getGenesisHash":
            self._verify_url_genesis(url)
        try:
            r = self.http.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        except httpx.HTTPError as e:
            raise RpcError(f"{method}: {type(e).__name__}", failover=True) from None
        if r.status_code >= 400:
            detail = ""
            try:
                eb = r.json().get("error")
                if isinstance(eb, dict):
                    code = eb.get("code")
                    msg = _scrub(str(eb.get("message") or ""))[:160]
                    detail = f" (code {code}: {msg})" if code is not None else (f" ({msg})" if msg else "")
            except (ValueError, AttributeError):
                pass
            raise RpcError(f"{method}: HTTP {r.status_code}: {r.reason_phrase}{detail}",
                           failover=_is_failover_http(r.status_code),
                           cooldown=(r.status_code != 429))
        try:
            d = r.json()
        except ValueError:
            raise RpcError(f"{method}: non-JSON response", failover=True) from None
        if not isinstance(d, dict):
            raise RpcError(f"{method}: unexpected response shape", failover=True)
        if d.get("error"):
            err = d["error"]
            msg = _scrub(str(err)) if not isinstance(err, dict) else _scrub(str({k: v for k, v in err.items()}))
            fo = _is_failover_rpc_error(err)
            raise RpcError(f"{method}: {msg}", failover=fo, cooldown=not (fo and _is_rate_limit_text(msg)))
        return d.get("result")

    def call(self, method: str, params: list):
        cands = self.candidate_urls()
        last_exc: Exception | None = None
        for idx, url in enumerate(cands):
            try:
                res = self._call_url(url, method, params)
                self.mark_healthy(url)
                return res
            except RpcError as e:
                last_exc = e
                if not (e.failover and idx + 1 < len(cands)):
                    raise
                if e.cooldown:
                    self.mark_unhealthy(url)
                log.warning("signer RPC #%d failed (%s); failing over to #%d", idx, e, idx + 1)
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _parse_account(a: dict | None) -> dict | None:
        if a is None:
            return None
        return {
            "lamports": a["lamports"],
            "owner": Pubkey.from_string(a["owner"]),
            "data": base64.b64decode(a["data"][0]),
        }

    @staticmethod
    def _accounts_with_slots(call_fn, keys: list[Pubkey], commitment: str = "confirmed") -> tuple[list[dict | None], list[int]]:
        out: list[dict | None] = []
        slots: list[int] = []
        for i in range(0, len(keys), 100):
            res = call_fn("getMultipleAccounts", [[str(k) for k in keys[i:i + 100]], {"encoding": "base64", "commitment": commitment}])
            ctx_slot = (res.get("context") or {}).get("slot") if isinstance(res, dict) else None
            if ctx_slot is not None:
                slots.append(int(ctx_slot))
            out += [Rpc._parse_account(a) for a in res["value"]]
        return out, slots

    @staticmethod
    def _accounts(call_fn, keys: list[Pubkey], commitment: str = "confirmed") -> list[dict | None]:
        out, _ = Rpc._accounts_with_slots(call_fn, keys, commitment)
        return out

    def accounts_with_slots(self, keys: list[Pubkey], commitment: str = "confirmed") -> tuple[list[dict | None], list[int]]:
        return self._accounts_with_slots(self.call, keys, commitment)

    def accounts(self, keys: list[Pubkey], commitment: str = "confirmed") -> list[dict | None]:
        return self._accounts(self.call, keys, commitment)

    def account(self, key: Pubkey, commitment: str = "confirmed") -> dict | None:
        return self.accounts([key], commitment)[0]

    def token_accounts(self, owner: Pubkey, program: Pubkey) -> list[Pubkey]:
        v = self.call("getTokenAccountsByOwner", [str(owner), {"programId": str(program)}, {"encoding": "base64", "commitment": "confirmed",
                                                                                           "dataSlice": {"offset": 0, "length": 0}}])["value"]
        return [Pubkey.from_string(a["pubkey"]) for a in v]

    def blockhash(self) -> tuple[str, int]:
        v = self.call("getLatestBlockhash", [{"commitment": "confirmed"}])["value"]
        return v["blockhash"], int(v["lastValidBlockHeight"])

    @staticmethod
    def _simulate_with_slot(call_fn, tx_b64: str, addresses: list[Pubkey]) -> tuple[dict, int | None]:
        res = call_fn("simulateTransaction", [tx_b64, {"sigVerify": False, "replaceRecentBlockhash": True, "encoding": "base64",
                                                       "commitment": "processed",
                                                       "accounts": {"encoding": "base64", "addresses": [str(a) for a in addresses]}}])
        ctx_slot = (res.get("context") or {}).get("slot") if isinstance(res, dict) else None
        return res["value"], (int(ctx_slot) if ctx_slot is not None else None)

    @staticmethod
    def _simulate(call_fn, tx_b64: str, addresses: list[Pubkey]) -> dict:
        val, _ = Rpc._simulate_with_slot(call_fn, tx_b64, addresses)
        return val

    def simulate_with_slot(self, tx_b64: str, addresses: list[Pubkey]) -> tuple[dict, int | None]:
        return self._simulate_with_slot(self.call, tx_b64, addresses)

    def simulate(self, tx_b64: str, addresses: list[Pubkey]) -> dict:
        return self._simulate(self.call, tx_b64, addresses)

    def usd_prices(self, mints: list[str]) -> dict[str, float]:
        try:
            r = self.http.get(PRICE_URL, params={"ids": ",".join(mints)}, timeout=5)
            r.raise_for_status()
            body = r.json()
        except httpx.HTTPError as e:
            raise RpcError(f"usd_prices: {type(e).__name__}") from None
        except ValueError:
            raise RpcError("usd_prices: non-JSON response") from None
        if not isinstance(body, dict):
            raise RpcError("usd_prices: unexpected response shape")
        out: dict[str, float] = {}
        for m, v in body.items():
            if not isinstance(v, dict) or v.get("usdPrice") is None:
                continue
            try:
                p = float(v["usdPrice"])
            except (TypeError, ValueError):
                continue
            if math.isfinite(p) and p > 0.0:
                out[m] = p
        return out
