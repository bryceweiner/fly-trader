"""Log reads from Envio HyperSync (``ENVIO_API_TOKEN``): the chain's full history in bulk, instead of the public RPC's
~1 eth_getLogs a second under a 10,000-log cap. ``HyperRpc`` is an ``RhRpc`` whose ``get_logs_multi`` asks HyperSync and
returns the same log dicts as eth_getLogs (plus ``blockTimestamp``, which the RPC leaves at 0x0). Blocks HyperSync has
not reached yet are read from the RPC.

Query API (measured 2026-09-30): POST {url}/query {from_block, to_block (exclusive), logs: [{address, topics}],
field_selection} → {data: [{logs, blocks}], next_block, archive_height}; a response may stop early at ``next_block``.
"""
from __future__ import annotations

import threading
import time

import httpx

from .. import config
from ..db.apilog import record_api_call
from .rpc import RhRpc

LOG_FIELDS = ["block_number", "log_index", "transaction_hash", "block_hash", "address", "data", "topic0", "topic1", "topic2", "topic3"]
TRIES = 8
LIVE_TIMEOUT_S = 15.0
LIVE_SPAN = 20_000                          # a read of at most this many blocks is a live read (the stream near the head)
_PACE_LOCK = threading.Lock()
_LAST = [0.0]


def _pace(live: bool = False) -> None:
    """Shared Envio HyperSync pacer across all EVM chains (fly_trader/evm/hypersync.py)."""
    from ..evm.hypersync import pace
    pace(live=live)


class HyperSyncError(RuntimeError):
    pass


def _topics(topics: list | None) -> list[list[str]]:
    out = []
    for t in topics or []:
        out.append([] if t is None else ([x.lower() for x in t] if isinstance(t, (list, tuple)) else [t.lower()]))
    return out


def to_rpc_log(g: dict, ts: dict[int, int]) -> dict:
    b = int(g["block_number"])
    return {"address": (g.get("address") or "").lower(), "topics": [g[k] for k in ("topic0", "topic1", "topic2", "topic3") if g.get(k)],
            "data": g.get("data") or "0x", "blockNumber": hex(b), "logIndex": hex(int(g["log_index"])), "transactionHash": g.get("transaction_hash"),
            "blockHash": g.get("block_hash"), "blockTimestamp": hex(ts[b]) if b in ts else "0x0"}


class HyperSync:
    def __init__(self, token: str, url: str | None = None, client: httpx.Client | None = None):
        self.url = (url or config.RH_HYPERSYNC_URL).rstrip("/")
        # connect=5: one of robinhood.hypersync.xyz's six addresses (193.32.220.135) never answers from here (2026-10-07), and a
        # fresh connection that drew it hung ~76 s; with a short connect timeout the next address is tried after 5 s.
        # keepalive 120 s: httpx closes idle connections after 5 s by default, so nearly every live pass connected anew.
        self.http = client or httpx.Client(timeout=httpx.Timeout(120.0, connect=5.0), limits=httpx.Limits(keepalive_expiry=120.0),
                                           headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        self.height = 0
        self.last_blocks: dict[int, dict] = {}

    def _post(self, body: dict, live: bool = False, tries: int = TRIES) -> dict:
        err = None
        for i in range(tries):
            _pace(live=live)
            t0 = time.monotonic(); status = None; err = None; retry_after = None
            try:
                # a live read answers in well under a second; one stuck on a dropped connection (seen 20-62 s, 2026-10-07)
                # is abandoned after LIVE_TIMEOUT_S and sent again on a fresh connection
                r = self.http.post(f"{self.url}/query", json=body, timeout=httpx.Timeout(LIVE_TIMEOUT_S, connect=5.0) if live else httpx.USE_CLIENT_DEFAULT)
                status = r.status_code
                if r.status_code == 200:
                    return r.json()
                err = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise HyperSyncError(err)
                ra = r.headers.get("retry-after")
                retry_after = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
            except httpx.HTTPError as e:
                err = type(e).__name__
            finally:
                record_api_call("rh_hypersync", "/query", "POST", status, int((time.monotonic() - t0) * 1000), err is None, err)
            if retry_after is None and err in ("ReadTimeout", "ConnectTimeout", "ConnectError", "RemoteProtocolError", "ReadError", "WriteError"):
                retry_after = 0.5 if i == 0 else min(10.0, 1.0 * 2 ** i)     # a dead connection: retry at once on a new one
            if i == tries - 1:
                break
            time.sleep(retry_after if retry_after is not None else min(60.0, 5.0 * 2 ** i))       # a rate-limit window resets within a minute
        raise HyperSyncError(f"HyperSync failed {tries} times: {err}")

    def archive_height(self) -> int:
        err = None
        for i in range(TRIES):
            t0 = time.monotonic(); status = None; err = None
            try:
                r = self.http.get(f"{self.url}/height"); status = r.status_code; r.raise_for_status()
                self.height = int(r.json()["height"])
                return self.height
            except httpx.HTTPError as e:
                err = type(e).__name__
            finally:
                record_api_call("rh_hypersync", "/height", "GET", status, int((time.monotonic() - t0) * 1000), err is None, err)
            time.sleep(min(10.0, 1.0 * 2 ** i))
        raise HyperSyncError(f"HyperSync height failed {TRIES} times: {err}")

    def get_logs(self, addresses: list[str] | None, lo: int, hi: int, topics: list | None = None, upto: bool = False):
        """Logs in blocks lo..hi (inclusive), eth_getLogs-shaped, in chain order. With ``upto`` the read stops at
        HyperSync's archive height (each response reports it) and (logs, last block covered) is returned; the caller
        reads the rest elsewhere, so the hot path never asks /height."""
        logs, through, _ = self.get_logs_sel([selection(addresses, topics)], lo, hi, upto=upto)
        return (logs, through) if upto else logs

    def get_logs_sel(self, sels: list[dict], lo: int, hi: int, upto: bool = False, tries: int = TRIES, all_blocks: bool = False):
        """(logs, last block covered, {block: timestamp}) for several selections (``selection``) in one query: the union
        of their logs, each once, in chain order. ``all_blocks``: every block's timestamp in the range, not only those
        with a selected log (a live pass learns its last block's time without asking the RPC)."""
        out, ts, blk_hdrs, frm = [], {}, {}, lo
        live = hi - lo + 1 <= LIVE_SPAN
        block_fields = ["number", "timestamp", "hash", "parent_hash"] if all_blocks else ["number", "timestamp"]
        while frm <= hi:
            body = {"from_block": frm, "to_block": hi + 1, "logs": sels, "field_selection": {"log": LOG_FIELDS, "block": block_fields}}
            if all_blocks:
                body["include_all_blocks"] = True
            d = self._post(body, live=live, tries=tries)
            for part in d.get("data") or []:
                for b in part.get("blocks") or []:
                    bn = int(b["number"])
                    bt = int(b["timestamp"], 16) if isinstance(b["timestamp"], str) else int(b["timestamp"])
                    ts[bn] = bt
                    if all_blocks:
                        hdr: dict[str, str] = {"number": hex(bn), "timestamp": hex(bt)}
                        if b.get("hash"):
                            hdr["hash"] = str(b["hash"]).lower()
                        if b.get("parent_hash"):
                            hdr["parentHash"] = str(b["parent_hash"]).lower()
                        blk_hdrs[bn] = hdr
                out += part.get("logs") or []
            nxt = int(d.get("next_block") or hi + 1)
            ah = d.get("archive_height")
            if ah is not None:
                self.height = max(self.height, int(ah))
            if nxt <= frm:
                if upto:
                    break                                   # at the archive tip: nothing more here yet
                raise HyperSyncError(f"HyperSync made no progress at block {frm}")
            frm = nxt
            if upto and ah is not None and frm > int(ah):
                break                                       # covered everything HyperSync has
        seen = set(); logs = []
        for g in out:                                       # a log two selections both match comes back twice
            k = (int(g["block_number"]), int(g["log_index"]))
            if k not in seen:
                seen.add(k); logs.append(to_rpc_log(g, ts))
        logs.sort(key=lambda x: (int(x["blockNumber"], 16), int(x["logIndex"], 16)))
        self.last_blocks = blk_hdrs
        return logs, (min(hi, frm - 1) if upto else hi), ts


def selection(addresses: list[str] | None, topics: list | None = None) -> dict:
    """One HyperSync log selection from eth_getLogs' (addresses, topics)."""
    sel: dict = {}
    if addresses:
        sel["address"] = [a.lower() for a in addresses]
    if topics:
        sel["topics"] = _topics(topics)
    return sel


class HyperRpc(RhRpc):
    """An RhRpc whose log reads come from HyperSync up to its archive height, and from the RPC beyond it.

    Verifies block-hash and parentHash continuity across every HyperSync -> RPC stitch boundary so logs from
    diverging forks are never silently concatenated.
    """

    def __init__(self, hs: HyperSync, **kw):
        super().__init__(**kw)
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
            self.hs.get_logs_sel([selection(addresses, topics)], block_num, block_num, upto=True, all_blocks=True)
            bh = (getattr(self.hs, "last_blocks", None) or {}).get(block_num)
            if isinstance(bh, dict) and bh.get("hash"):
                return str(bh["hash"]).lower()
        return None

    def get_logs_multi(self, addresses, from_block: int, to_block: int, topics=None) -> list[dict]:
        from ..evm.rpc import StitchHashMismatchError
        if config.RH_RPC_URL_LOGS and self.hs.height and from_block > self.hs.height - LIVE_SPAN:
            return super().get_logs_multi(addresses, from_block, to_block, topics)      # near the head: the dedicated RPC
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
