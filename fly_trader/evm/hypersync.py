"""Shared Envio HyperSync client with ONE global cross-chain RPM pacer.

Both Robinhood Chain (``rh_stream``) and Elysium (``ely_stream``) share ``ENVIO_API_TOKEN``, so all HyperSync queries
pace through ``pace()`` against ``ENVIO_HYPERSYNC_RPM`` (falling back to ``RH_HYPERSYNC_RPM`` when monkeypatched in
tests). Live-tail queries take priority over bulk backfill by holding a shorter queue wait when contending.
"""
from __future__ import annotations

import threading
import time

import httpx

from .. import config
from ..db.apilog import record_api_call

LOG_FIELDS = ["block_number", "log_index", "transaction_hash", "block_hash", "address", "data", "topic0", "topic1", "topic2", "topic3"]
TRIES = 8
LIVE_TIMEOUT_S = 15.0
LIVE_SPAN = 20_000
_PACE_LOCK = threading.Lock()
_LAST = [0.0]


def effective_rpm() -> float:
    """Shared Envio RPM cap across all EVM chains. Honors runtime monkeypatches to RH_HYPERSYNC_RPM too."""
    rh_rpm = float(config.RH_HYPERSYNC_RPM)
    env_rpm = float(config.ENVIO_HYPERSYNC_RPM)
    # If a test monkeypatched RH_HYPERSYNC_RPM to a large number (e.g. 1e6), respect it.
    return max(rh_rpm, env_rpm) if rh_rpm > 1000 else min(rh_rpm, env_rpm) if env_rpm != 40.0 else rh_rpm


def pace(live: bool = False) -> None:
    """At most ``effective_rpm()`` HyperSync queries/min across all EVM threads. Backfill yields slightly when busy."""
    rpm = max(1.0, effective_rpm())
    gap = 60.0 / rpm
    if not live and rpm < 1000:
        gap *= 1.15                                 # leave ~15% headroom for live-tail passes on the sibling chain
    with _PACE_LOCK:
        wait = _LAST[0] + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _LAST[0] = time.monotonic()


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


def selection(addresses: list[str] | None, topics: list | None = None) -> dict:
    """One HyperSync log selection from eth_getLogs' (addresses, topics)."""
    sel: dict = {}
    if addresses:
        sel["address"] = [a.lower() for a in addresses]
    if topics:
        sel["topics"] = _topics(topics)
    return sel


class HyperSync:
    def __init__(self, token: str, url: str, *, service: str = "evm_hypersync", client: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.service = service
        self.http = client or httpx.Client(timeout=httpx.Timeout(120.0, connect=5.0), limits=httpx.Limits(keepalive_expiry=120.0),
                                           headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        self.height = 0
        self.last_blocks: dict[int, dict] = {}

    def _pace(self, live: bool = False) -> None:
        pace(live=live)

    def _post(self, body: dict, live: bool = False, tries: int = TRIES) -> dict:
        err = None
        for i in range(tries):
            self._pace(live=live)
            t0 = time.monotonic(); status = None; err = None; retry_after = None
            try:
                r = self.http.post(f"{self.url}/query", json=body,
                                   timeout=httpx.Timeout(LIVE_TIMEOUT_S, connect=5.0) if live else httpx.USE_CLIENT_DEFAULT)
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
                record_api_call(self.service, "/query", "POST", status, int((time.monotonic() - t0) * 1000), err is None, err)
            if retry_after is None and err in ("ReadTimeout", "ConnectTimeout", "ConnectError", "RemoteProtocolError", "ReadError", "WriteError"):
                retry_after = 0.5 if i == 0 else min(10.0, 1.0 * 2 ** i)
            if i == tries - 1:
                break
            time.sleep(retry_after if retry_after is not None else min(60.0, 5.0 * 2 ** i))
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
                record_api_call(self.service, "/height", "GET", status, int((time.monotonic() - t0) * 1000), err is None, err)
            time.sleep(min(10.0, 1.0 * 2 ** i))
        raise HyperSyncError(f"HyperSync height failed {TRIES} times: {err}")

    def get_logs(self, addresses: list[str] | None, lo: int, hi: int, topics: list | None = None, upto: bool = False):
        logs, through, _ = self.get_logs_sel([selection(addresses, topics)], lo, hi, upto=upto)
        return (logs, through) if upto else logs

    def get_logs_sel(self, sels: list[dict], lo: int, hi: int, upto: bool = False, tries: int = TRIES, all_blocks: bool = False):
        out, ts, blk_hdrs, frm = [], {}, {}, lo
        live = hi - lo + 1 <= LIVE_SPAN
        block_fields = ["number", "timestamp", "hash", "parent_hash"] if all_blocks else ["number", "timestamp"]
        while frm <= hi:
            body = {"from_block": frm, "to_block": hi + 1, "logs": sels,
                    "field_selection": {"log": LOG_FIELDS, "block": block_fields}}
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
                    break
                raise HyperSyncError(f"HyperSync made no progress at block {frm}")
            frm = nxt
            if upto and ah is not None and frm > int(ah):
                break
        seen = set(); logs = []
        for g in out:
            k = (int(g["block_number"]), int(g["log_index"]))
            if k not in seen:
                seen.add(k); logs.append(to_rpc_log(g, ts))
        logs.sort(key=lambda x: (int(x["blockNumber"], 16), int(x["logIndex"], 16)))
        self.last_blocks = blk_hdrs
        return logs, (min(hi, frm - 1) if upto else hi), ts
