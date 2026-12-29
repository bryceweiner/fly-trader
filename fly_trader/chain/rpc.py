"""Solana JSON-RPC over Helius using httpx + solders only (no solana-py). Pattern: VOC
dexlp/ingest/helius_swaps.py HttpSolanaRpc.

The RPC URL carries the Helius API key: it is never logged, never stored in ``api_calls`` and never
placed in an exception message (httpx error text is scrubbed and re-raised as our own types).
Every call is persisted to ``api_calls`` (service='helius', endpoint=<method>) through
``fly_trader.db.apilog.record_api_call``, which swallows DB errors so a database hiccup never
breaks an RPC call.

Response shapes verified against mainnet on 2026-09-12:
  getBalance            -> {"context": {"slot", "apiVersion"}, "value": <int lamports>}
  getTokenAccountsByOwner (jsonParsed) -> {"context", "value": [{"pubkey", "account": {"lamports",
                           "owner": <program>, "data": {"program": "spl-token"|"spl-token-2022",
                           "parsed": {"type": "account", "info": {"mint", "owner", "state", "isNative",
                           "tokenAmount": {"amount": "<str>", "decimals", "uiAmount", "uiAmountString"},
                           "extensions": [...] (token-2022 only)}}}}}]}
  getSignatureStatuses  -> {"context", "value": [{"slot", "confirmations", "err", "status",
                           "confirmationStatus": processed|confirmed|finalized} | null]}
  getLatestBlockhash    -> {"context", "value": {"blockhash", "lastValidBlockHeight": <int>}}
  getBlockHeight        -> <int>   (same units as lastValidBlockHeight)
  getTransaction        -> {"transaction", "meta": {"err", "status", "fee", "preBalances",
                           "postBalances", "preTokenBalances", "postTokenBalances", "innerInstructions",
                           "logMessages", "computeUnitsConsumed", ...}, "version", "slot", "blockTime"}
  sendTransaction       -> "<signature>"; malformed input returns error {"code": -32602, ...}
  JSON-RPC batches are supported (array in, array out, matched by id).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

from .. import config
from ..db.apilog import record_api_call
from ..logging_setup import scrub

log = logging.getLogger(__name__)

TOKEN_PROGRAM_ID = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022_PROGRAM_ID = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
TOKEN_PROGRAM_IDS = (TOKEN_PROGRAM_ID, TOKEN_2022_PROGRAM_ID)
RPC_TIMEOUT_S = 15.0
COMMITMENT = "confirmed"


class RpcError(RuntimeError):
    """A JSON-RPC level error ({"error": {code, message, data}})."""

    def __init__(self, method: str, error: dict | Any):
        err = error if isinstance(error, dict) else {"message": str(error)}
        self.method = method
        self.code = err.get("code")
        self.message = str(err.get("message", ""))
        self.data = err.get("data")
        super().__init__(f"rpc {method} error {self.code}: {scrub(self.message)}")


class RpcTransportError(RuntimeError):
    """HTTP/transport failure. Message never contains the URL."""


def _request_summary(method: str, params: list | None) -> dict:
    if method == "sendTransaction" and params:
        opts = params[1] if len(params) > 1 and isinstance(params[1], dict) else {}
        return {"tx_b64_len": len(params[0]) if isinstance(params[0], str) else None, **opts}
    if method == "getSignatureStatuses" and params:
        # full signatures are 88 base58 chars and the log scrubber would redact them as secrets
        return {"n": len(params[0]), "signature_prefixes": [str(s)[:12] for s in params[0]]}
    if method == "getTransaction" and params:
        return {"signature_prefix": str(params[0])[:12]}
    if method == "getSignaturesForAddress" and params:
        opts = dict(params[1]) if len(params) > 1 and isinstance(params[1], dict) else {}
        for k in ("before", "until"):
            if opts.get(k):
                opts[k] = str(opts[k])[:12]
        return {"address": str(params[0]), **opts}
    return {"params": params}


def _token_accounts(res, program: str) -> list[dict]:
    out = []
    for item in (res or {}).get("value") or []:
        try:
            info = item["account"]["data"]["parsed"]["info"]
            amt = info["tokenAmount"]
            out.append({"address": item["pubkey"], "mint": info["mint"], "amount": int(amt["amount"]),
                        "decimals": int(amt["decimals"]), "program": program,
                        "lamports": int(item["account"].get("lamports") or 0),
                        "is_native": bool(info.get("isNative")), "state": info.get("state")})
        except (KeyError, TypeError, ValueError):
            log.warning("unparsed token account %s", item.get("pubkey") if isinstance(item, dict) else "?")
    return out


class _SingleUrlRpc:
    """Single-URL view over ``HttpSolanaRpc`` used by lazy genesis verification so probing never fails over."""

    def __init__(self, parent: "HttpSolanaRpc", url: str):
        self._parent = parent
        self._url = url

    def call(self, method: str, params: list | None = None):
        payload = {"jsonrpc": "2.0", "id": self._parent._next_id(), "method": method, "params": params or []}
        return self._parent._post(payload, method, None, url=self._url)


class HttpSolanaRpc:
    def __init__(self, url: str | None = None, timeout_s: float = RPC_TIMEOUT_S, *,
                 fallback_urls: list[str] | tuple[str, ...] | None = None,
                 health_ttl_s: float = 30.0):
        explicit = url is not None
        self._url = url if explicit else config.helius_http_url()
        if fallback_urls is not None:
            fb_urls = tuple(u.strip() for u in fallback_urls if u and u.strip() and u.strip() != self._url)
        elif not explicit:
            fb_urls = config.solana_rpc_fallback_urls(self._url)
        else:
            fb_urls = ()
        self._fallback_urls: tuple[str, ...] = fb_urls
        self._client = httpx.Client(timeout=timeout_s)
        self._id = 0
        self._lock = threading.Lock()
        self._health_lock = threading.Lock()
        self._health_ttl_s = float(health_ttl_s)
        self._unhealthy_until: dict[str, float] = {}

    def _next_id(self) -> int:
        with self._lock:
            self._id += 1
            return self._id

    @staticmethod
    def _is_rate_limit(exc: Exception) -> bool:
        if isinstance(exc, RpcTransportError):
            return "HTTP 429" in str(exc) or "rate limit" in str(exc).lower()
        if isinstance(exc, RpcError):
            m = (exc.message or "").lower()
            return "429" in m or "rate limit" in m or "too many requests" in m
        return False

    @staticmethod
    def _fallback_decision(exc: Exception) -> tuple[bool, bool]:
        """(should_retry_on_fallback, mark_unhealthy)."""
        if isinstance(exc, RpcTransportError):
            # A transient 429 fails over for this call without putting a healthy primary node on a 30s timeout.
            return True, not HttpSolanaRpc._is_rate_limit(exc)
        if isinstance(exc, RpcError):
            if exc.code == -32005:                                       # NodeUnhealthy / behind (or upstream 429 proxy error)
                return True, not HttpSolanaRpc._is_rate_limit(exc)
            if exc.code == -32602 and exc.method == "getTokenAccountsByOwner":
                return True, False
        return False, False

    def _candidate_urls(self) -> list[str]:
        all_urls = (self._url, *self._fallback_urls)
        now = time.monotonic()
        with self._health_lock:
            healthy = [u for u in all_urls if self._unhealthy_until.get(u, 0.0) <= now]
            unhealthy = sorted((u for u in all_urls if self._unhealthy_until.get(u, 0.0) > now),
                               key=lambda u: self._unhealthy_until[u])
        return healthy + unhealthy

    def close(self) -> None:
        for attr in ("_client", "_tx_client"):
            c = getattr(self, attr, None)
            if c is not None and callable(getattr(c, "close", None)):
                c.close()

    def __enter__(self) -> "HttpSolanaRpc":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _verify_url_genesis(self, url: str) -> None:
        from .cluster_guard import GENESIS_HASHES, RpcGenesisUnreachable, verify_rpc_genesis
        cluster = config.SOLANA_CLUSTER
        if cluster not in GENESIS_HASHES:
            return
        try:
            verify_rpc_genesis(url, cluster, rpc=_SingleUrlRpc(self, url))
        except RpcGenesisUnreachable as e:
            if isinstance(e.cause, (RpcTransportError, RpcError)):
                raise e.cause from None
            raise

    def _post(self, payload: dict | list, endpoint: str, summary: dict | None, *, url: str | None = None):
        target_url = url or self._url
        if endpoint not in ("getGenesisHash", "batch:getGenesisHash"):
            self._verify_url_genesis(target_url)
        svc = "helius" if "helius-rpc.com" in target_url.lower() else "solana_rpc"
        t0 = time.monotonic()
        status: int | None = None
        err: str | None = None
        nbytes: int | None = None
        try:
            try:
                r = self._client.post(target_url, json=payload)
            except httpx.HTTPError as e:
                raise RpcTransportError(f"{endpoint}: {type(e).__name__}: {scrub(str(e))}") from None
            status = r.status_code
            nbytes = len(r.content)
            if status >= 400:
                raise RpcTransportError(f"{endpoint}: HTTP {status}: {scrub(r.text[:200])}")
            try:
                body = r.json()
            except ValueError:
                raise RpcTransportError(f"{endpoint}: non-JSON response ({nbytes} bytes)") from None
            if isinstance(payload, dict):
                if not isinstance(body, dict):
                    raise RpcTransportError(f"{endpoint}: unexpected response shape {type(body).__name__}")
                if body.get("error"):
                    raise RpcError(endpoint, body["error"])
                return body.get("result")
            if not isinstance(body, list):
                raise RpcTransportError(f"{endpoint}: batch response is not a list")
            by_id = {item.get("id"): item for item in body if isinstance(item, dict)}
            results = []
            for req in payload:
                item = by_id.get(req["id"])
                if item is None:
                    raise RpcTransportError(f"{endpoint}: missing batch response for id {req['id']}")
                if item.get("error"):
                    raise RpcError(req["method"], item["error"])
                results.append(item.get("result"))
            return results
        except Exception as e:
            err = str(e)
            raise
        finally:
            record_api_call(svc, endpoint, "POST", status, int((time.monotonic() - t0) * 1000),
                            err is None, err, request=summary, response_bytes=nbytes)

    def _post_read(self, payload: dict | list, endpoint: str, summary: dict | None):
        if not self._fallback_urls:
            return self._post(payload, endpoint, summary, url=self._url)
        cands = self._candidate_urls()
        last_exc: Exception | None = None
        for idx, u in enumerate(cands):
            try:
                res = self._post(payload, endpoint, summary, url=u)
                with self._health_lock:
                    self._unhealthy_until.pop(u, None)
                return res
            except Exception as exc:
                last_exc = exc
                should_fb, mark_down = self._fallback_decision(exc)
                if not (should_fb and idx + 1 < len(cands)):
                    raise
                if mark_down:
                    with self._health_lock:
                        self._unhealthy_until[u] = time.monotonic() + self._health_ttl_s
                log.warning("%s failed on RPC #%d (%s); retrying on fallback", endpoint, idx, type(exc).__name__)
        assert last_exc is not None
        raise last_exc

    def _verify_tx_genesis(self) -> None:
        from .cluster_guard import verify_rpc_genesis
        verify_rpc_genesis(self._url, config.SOLANA_CLUSTER, rpc=self)
    # ---- generic ----
    def call(self, method: str, params: list | None = None):
        if method == "sendTransaction":
            from ..netguard import refuse_broadcast
            refuse_broadcast(self._url, "a Solana transaction")       # never from a test run (fly_trader/netguard.py)
            self._verify_tx_genesis()
            payload = {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params or []}
            return self._post(payload, method, _request_summary(method, params), url=self._url)
        payload = {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params or []}
        return self._post_read(payload, method, _request_summary(method, params))

    def batch(self, calls: list[tuple[str, list | None]]) -> list:
        """Send several calls in one HTTP request; results in call order. Raises on the first error."""
        has_send = any(m == "sendTransaction" for m, _ in calls)
        if has_send:
            from ..netguard import refuse_broadcast
            refuse_broadcast(self._url, "a Solana transaction")       # never from a test run (fly_trader/netguard.py)
            self._verify_tx_genesis()
        if not calls:
            return []
        payload = [{"jsonrpc": "2.0", "id": self._next_id(), "method": m, "params": p or []} for m, p in calls]
        methods = [m for m, _ in calls]
        if has_send:
            return self._post(payload, "batch:" + ",".join(methods), {"methods": methods}, url=self._url)
        return self._post_read(payload, "batch:" + ",".join(methods), {"methods": methods})

    # ---- typed helpers ----
    def get_balance(self, pubkey) -> int:
        res = self.call("getBalance", [str(pubkey), {"commitment": COMMITMENT}])
        return int(res["value"])

    def get_balance_ctx(self, pubkey, commitment: str = COMMITMENT, min_context_slot: int | None = None) -> tuple[int, int]:
        """(lamports, context slot). ``min_context_slot`` makes a lagging node refuse instead of answering stale."""
        opts: dict = {"commitment": commitment}
        if min_context_slot:
            opts["minContextSlot"] = int(min_context_slot)
        res = self.call("getBalance", [str(pubkey), opts])
        return int(res["value"]), int(res["context"]["slot"])

    def get_signatures_for_address(self, pubkey, before: str | None = None, until: str | None = None,
                                   limit: int = 1000, commitment: str = "finalized") -> list[dict]:
        """Newest first: ``{signature, slot, err, blockTime, confirmationStatus, memo}``."""
        opts: dict = {"limit": int(limit), "commitment": commitment}
        if before:
            opts["before"] = before
        if until:
            opts["until"] = until
        return self.call("getSignaturesForAddress", [str(pubkey), opts]) or []

    def get_token_accounts_by_owner(self, pubkey, commitment: str = COMMITMENT) -> list[dict]:
        """All token accounts of ``pubkey`` under BOTH token programs, as
        ``{address, mint, amount:int, decimals, program, lamports, is_native, state}``."""
        out: list[dict] = []
        for program in TOKEN_PROGRAM_IDS:
            res = self.call("getTokenAccountsByOwner",
                            [str(pubkey), {"programId": program}, {"encoding": "jsonParsed", "commitment": commitment}])
            out += _token_accounts(res, program)
        return out

    def wallet_state(self, pubkey, commitment: str = COMMITMENT) -> tuple[int, list[dict]]:
        """(lamports, ``get_token_accounts_by_owner``) in one round trip (a JSON-RPC batch): a swap's balance snapshot."""
        res = self.batch([("getBalance", [str(pubkey), {"commitment": commitment}])] +
                         [("getTokenAccountsByOwner", [str(pubkey), {"programId": p}, {"encoding": "jsonParsed", "commitment": commitment}]) for p in TOKEN_PROGRAM_IDS])
        return int(res[0]["value"]), [a for r, p in zip(res[1:], TOKEN_PROGRAM_IDS) for a in _token_accounts(r, p)]

    def get_signature_statuses(self, sigs: list[str], search_history: bool = False) -> list[dict | None]:
        res = self.call("getSignatureStatuses", [list(sigs), {"searchTransactionHistory": bool(search_history)}])
        value = (res or {}).get("value")
        if not isinstance(value, list):
            return [None] * len(sigs)
        return value

    def get_transaction(self, sig: str, encoding: str = "jsonParsed", commitment: str = COMMITMENT) -> dict | None:
        return self.call("getTransaction", [sig, {"encoding": encoding, "maxSupportedTransactionVersion": 0,
                                                  "commitment": commitment}])

    def get_latest_blockhash(self) -> dict:
        """``{"blockhash": str, "last_valid_block_height": int}``."""
        v = self.call("getLatestBlockhash", [{"commitment": COMMITMENT}])["value"]
        return {"blockhash": v["blockhash"], "last_valid_block_height": int(v["lastValidBlockHeight"])}

    def get_block_height(self, commitment: str = COMMITMENT) -> int:
        return int(self.call("getBlockHeight", [{"commitment": commitment}]))

    def get_account_info(self, pubkey) -> dict | None:
        res = self.call("getAccountInfo", [str(pubkey), {"encoding": "jsonParsed", "commitment": COMMITMENT}])
        return (res or {}).get("value")

    def get_mint_decimals(self, mint: str) -> int | None:
        try:
            info = self.get_account_info(mint)
            return int(info["data"]["parsed"]["info"]["decimals"])
        except Exception:
            return None

    def send_transaction(self, tx_b64: str, skip_preflight: bool = False, max_retries: int = 3) -> str:
        sig = self.call("sendTransaction", [tx_b64, {"encoding": "base64", "skipPreflight": bool(skip_preflight),
                                                     "preflightCommitment": COMMITMENT, "maxRetries": int(max_retries)}])
        return str(sig)
