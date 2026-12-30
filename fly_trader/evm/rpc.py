"""Parameterized JSON-RPC + HyperSync log reader for any EVM chain spec."""
from __future__ import annotations

import logging
import time
from typing import Any

from .. import config
from ..db.apilog import record_api_call
from ..chain.evm import EvmRpc, EvmRpcError
from .hypersync import LIVE_SPAN, HyperSync, selection as hs_selection
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
RATE_LIMIT_TRIES = 6


class StitchHashMismatchError(RuntimeError):
    """Raised when block hashes disagree across a HyperSync -> canonical RPC stitch boundary."""


def _rate_limited(e: Exception) -> bool:
    s = str(e)
    return "429" in s or "Too Many" in s or "rate limit" in s.lower()


class EvmChainRpc(EvmRpc):
    """JSON-RPC for one EVM chain (reads, batches, sends, receipts, nonces, balances, logs)."""

    def __init__(self, spec: EvmChainSpec, url: str | None = None, chain_id: int | None = None, service: str | None = None, timeout: float = 20.0):
        self.spec = spec
        super().__init__(url or spec.rpc_url_tx() or spec.rpc_url(),
                         chain_id if chain_id is not None else spec.expected_chain_id(),
                         service or f"{spec.chain}_rpc", timeout)
        # Some public RPCs (e.g. rpc.elysium.kinetiq.xyz) reject bare httpx user-agent via Cloudflare.
        self._client.headers.setdefault("User-Agent", "Mozilla/5.0")

    def call(self, method: str, params: list | None = None) -> Any:
        for i in range(RATE_LIMIT_TRIES):
            try:
                return super().call(method, params)
            except EvmRpcError as e:
                if method == "eth_sendRawTransaction" or not _rate_limited(e) or i == RATE_LIMIT_TRIES - 1:
                    raise
                time.sleep(2 ** i)

    def batch(self, calls: list[tuple[str, list]]) -> list[Any]:
        for i in range(RATE_LIMIT_TRIES):
            try:
                return self._batch(calls)
            except EvmRpcError as e:
                if not _rate_limited(e) or i == RATE_LIMIT_TRIES - 1:
                    raise
                time.sleep(2 ** i)
        return []

    def _batch(self, calls: list[tuple[str, list]]) -> list[Any]:
        if not calls:
            return []
        if any(m == "eth_sendRawTransaction" for m, _ in calls):
            from ..netguard import refuse_broadcast
            refuse_broadcast(self.url, "a transaction")
        with self._lock:
            base = self._id + 1; self._id += len(calls)
        body = [{"jsonrpc": "2.0", "id": base + i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]
        t0 = time.monotonic(); status, ok, err = None, False, None
        try:
            r = self._client.post(self.url, json=body)
            status = r.status_code; r.raise_for_status()
            payload = r.json()
            if isinstance(payload, dict):
                if payload.get("error"):
                    err = "EvmRpcError"
                    raise EvmRpcError("batch", payload["error"])
                err = "UnexpectedPayload"
                raise EvmRpcError("batch", {"message": f"unexpected batch dict response: {str(payload)[:160]}"})
            if not isinstance(payload, list):
                err = "UnexpectedPayload"
                raise EvmRpcError("batch", {"message": f"unexpected batch response type: {type(payload).__name__}"})
            got = {x.get("id"): x for x in payload if isinstance(x, dict)}
            out = []
            for i, (m, _) in enumerate(calls):
                x = got.get(base + i)
                if x is None:
                    out.append(EvmRpcError(m, {"message": "missing from batch response"}))
                elif x.get("error"):
                    out.append(EvmRpcError(m, x["error"]))
                else:
                    out.append(x.get("result"))
            ok = True
            return out
        except EvmRpcError:
            if err is None:
                err = "EvmRpcError"
            raise
        except Exception as e:
            err = type(e).__name__
            raise EvmRpcError("batch", {"message": err + (f" {status}" if status else "")}) from None
        finally:
            record_api_call(self.service, f"batch[{len(calls)}]", "POST", status, int((time.monotonic() - t0) * 1000), ok, err)

    def send_raw(self, raw_hex: str) -> str:
        try:
            return self.call("eth_sendRawTransaction", [raw_hex])
        except EvmRpcError:
            raise
        except (ValueError, TypeError, OSError) as e:
            raise EvmRpcError("eth_sendRawTransaction", {"message": f"send error: {type(e).__name__}"}) from None
    def receipt(self, tx_hash: str) -> dict | None: return self.call("eth_getTransactionReceipt", [tx_hash])
    def tx_by_hash(self, tx_hash: str) -> dict | None: return self.call("eth_getTransactionByHash", [tx_hash])
    def tx_count(self, address: str, tag: str = "pending") -> int: return int(self.call("eth_getTransactionCount", [address, tag]), 16)
    def get_balance(self, address: str, tag: str = "latest") -> int: return int(self.call("eth_getBalance", [address, tag]), 16)
    def estimate_gas(self, tx: dict) -> int: return int(self.call("eth_estimateGas", [tx]), 16)

    def base_fee(self) -> int:
        b = self.block("latest")
        return int(b.get("baseFeePerGas") or "0x0", 16)

    def max_priority_fee(self) -> int:
        try:
            return int(self.call("eth_maxPriorityFeePerGas", []), 16)
        except EvmRpcError:
            return 0

    def get_logs_multi(self, addresses: list[str] | None, from_block: int, to_block: int, topics: list | None = None) -> list[dict]:
        flt: dict = {"fromBlock": hex(from_block), "toBlock": hex(to_block)}
        if addresses:
            flt["address"] = addresses if len(addresses) > 1 else addresses[0]
        if topics:
            flt["topics"] = topics
        return self.call("eth_getLogs", [flt]) or []


class HyperRpc(EvmChainRpc):
    """An EvmChainRpc whose log reads come from Envio HyperSync up to its archive height, and RPC beyond.

    Verifies block-hash and parentHash continuity across every HyperSync -> RPC stitch boundary so logs from
    diverging forks are never silently concatenated.
    """

    def __init__(self, spec: EvmChainSpec, hs: HyperSync, **kw):
        super().__init__(spec, **kw)
        self.hs = hs

    def _stitch_block(self, n: int) -> dict | None:
        blk_src = getattr(self, "blocks", None)
        if blk_src is not None and blk_src is not self:
            try:
                b = blk_src.block(n)
                if isinstance(b, dict) and b.get("hash"):
                    return b
            except Exception as e:
                log.warning("HyperRpc stitch block(%d) via blocks endpoint failed: %s", n, str(e)[:160])
        return self.block(n)

    def _hs_boundary_hash(self, out: list[dict], addresses, topics, block_num: int) -> str | None:
        last_blocks = getattr(self.hs, "last_blocks", None)
        if isinstance(last_blocks, dict):
            bh = last_blocks.get(block_num)
            if isinstance(bh, dict) and bh.get("hash"):
                return str(bh["hash"]).lower()
        for g in out:
            if int(g["blockNumber"], 16) == block_num and g.get("blockHash"):
                return str(g["blockHash"]).lower()
        if hasattr(self.hs, "get_logs_sel"):
            self.hs.get_logs_sel([hs_selection(addresses, topics)], block_num, block_num, upto=True, all_blocks=True)
            bh = (getattr(self.hs, "last_blocks", None) or {}).get(block_num)
            if isinstance(bh, dict) and bh.get("hash"):
                return str(bh["hash"]).lower()
        return None

    def get_logs_multi(self, addresses, from_block: int, to_block: int, topics=None) -> list[dict]:
        if self.spec.rpc_url_logs() and self.hs.height and from_block > self.hs.height - LIVE_SPAN:
            return super().get_logs_multi(addresses, from_block, to_block, topics)
        out, through = self.hs.get_logs(addresses, from_block, to_block, topics, upto=True)
        if through >= to_block:
            return out
        tail_lo = max(from_block, through + 1)
        tail = super().get_logs_multi(addresses, tail_lo, to_block, topics)
        if through < from_block:
            return tail
        hs_hash = self._hs_boundary_hash(out, addresses, topics, through)
        if not hs_hash:
            raise StitchHashMismatchError(f"HyperRpc stitch at block {through}: missing HyperSync block hash")
        rpc_prev = self._stitch_block(through)
        rpc_next = self._stitch_block(through + 1)
        if not isinstance(rpc_prev, dict) or not rpc_prev.get("hash"):
            raise StitchHashMismatchError(f"HyperRpc stitch at block {through}: canonical RPC missing block {through}")
        if not isinstance(rpc_next, dict) or not rpc_next.get("hash") or not rpc_next.get("parentHash"):
            raise StitchHashMismatchError(f"HyperRpc stitch at block {through}: canonical RPC missing block {through + 1}")
        rpc_prev_hash = str(rpc_prev["hash"]).lower()
        rpc_next_hash = str(rpc_next["hash"]).lower()
        rpc_next_parent = str(rpc_next["parentHash"]).lower()
        if hs_hash != rpc_prev_hash:
            raise StitchHashMismatchError(
                f"HyperRpc stitch fork mismatch at block {through}: hypersync={hs_hash} != rpc={rpc_prev_hash}"
            )
        if rpc_next_parent != rpc_prev_hash:
            raise StitchHashMismatchError(
                f"HyperRpc stitch parentHash mismatch at block {through + 1}: parent={rpc_next_parent} != {rpc_prev_hash}"
            )
        for g in out:
            if int(g["blockNumber"], 16) == through and g.get("blockHash") and str(g["blockHash"]).lower() != rpc_prev_hash:
                raise StitchHashMismatchError(f"HyperRpc stitch log blockHash mismatch at block {through}")
        for g in tail:
            if int(g["blockNumber"], 16) == through + 1 and g.get("blockHash") and str(g["blockHash"]).lower() != rpc_next_hash:
                raise StitchHashMismatchError(f"HyperRpc stitch tail log blockHash mismatch at block {through + 1}")
        return out + tail


def logs_rpc(spec: EvmChainSpec, **kw) -> EvmChainRpc:
    """The log-reading RPC for ``spec``: HyperSync when ENVIO_API_TOKEN is set, else RPC_URL_LOGS / RPC_URL."""
    url = spec.rpc_url_logs() or spec.rpc_url()
    tok = config.env_str("ENVIO_API_TOKEN")
    if tok and spec.hypersync_url():
        rpc: EvmChainRpc = HyperRpc(spec, HyperSync(tok, spec.hypersync_url(), service=f"{spec.chain}_hypersync"), url=url, **kw)
    else:
        rpc = EvmChainRpc(spec, url=url, **kw)
    blk_url = spec.rpc_url_blocks()
    if blk_url and blk_url != url:
        rpc.blocks = EvmChainRpc(spec, url=blk_url, service=f"{spec.chain}_blocks")
    return rpc
