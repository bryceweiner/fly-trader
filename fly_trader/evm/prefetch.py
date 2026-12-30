"""Single-query live prefetch over HyperSync (with RPC fallback) for any EVM chain spec."""
from __future__ import annotations

import json
import logging
import time

from ..db.apilog import record_event
from ..db.connection import transaction
from . import hypersync as H, index, prices, v4
from .rpc import EvmChainRpc
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
LIVE_TRIES = 3
COOLDOWN_S = 60.0
RPC_SPAN = 400
RPC_SPAN_MIN = 25
_STATES: dict[str, dict] = {}


def _st(spec: EvmChainSpec) -> dict:
    return _STATES.setdefault(spec.chain, {"down_until": 0.0, "down_since": None, "last_error": None, "rpc_span": RPC_SPAN})


def hypersync_down(spec: EvmChainSpec) -> bool:
    return time.monotonic() < _st(spec)["down_until"]


def status(spec: EvmChainSpec) -> dict:
    s = _st(spec)
    return {"hypersync_down_since": s["down_since"], "last_error": s["last_error"], "rpc_span": s["rpc_span"]} if s["down_since"] else {}


def _failed(spec: EvmChainSpec, e: Exception, *, record_event_fn=None) -> None:
    s = _st(spec)
    s["down_until"] = time.monotonic() + COOLDOWN_S; s["last_error"] = str(e)[:200]
    if s["down_since"] is None:
        s["down_since"] = time.time()
        log.warning("HyperSync failed a live pass on %s (%s): RPC serves logs for now", spec.chain, str(e)[:200])
        (record_event_fn or record_event)("warning", spec.stream_worker, f"HyperSync is failing: RPC serves {spec.market.name} logs", {"error": str(e)[:300]})


def _recovered(spec: EvmChainSpec, *, record_event_fn=None) -> None:
    s = _st(spec)
    if s["down_since"] is not None:
        down = time.time() - s["down_since"]
        log.info("HyperSync is back on %s after %.0f s", spec.chain, down)
        (record_event_fn or record_event)("info", spec.stream_worker, f"HyperSync is back on {spec.market.name}", {"down_s": round(down)})
    s.update(down_until=0.0, down_since=None, last_error=None)


def _sets(topics) -> list:
    out = []
    for t in topics or []:
        if t is None or (isinstance(t, (list, tuple)) and not t):
            out.append(None)
        else:
            out.append({x.lower() for x in (t if isinstance(t, (list, tuple)) else [t])})
    return out


def covered(addresses, topics, sels: list[dict]) -> bool:
    if not addresses:
        return False
    want_a = {a.lower() for a in addresses}; want_t = _sets(topics)
    for s in sels:
        if not want_a <= {a.lower() for a in (s.get("address") or [])}:
            continue
        ok = True
        for i, have in enumerate(_sets(s.get("topics"))):
            if have is None:
                continue
            want = want_t[i] if i < len(want_t) else None
            if want is None or not want <= have:
                ok = False; break
        if ok:
            return True
    return False


def matches(g: dict, want_a: set, want_t: list) -> bool:
    if g["address"].lower() not in want_a:
        return False
    tp = g.get("topics") or []
    for i, want in enumerate(want_t):
        if want is not None and (i >= len(tp) or tp[i].lower() not in want):
            return False
    return True


def selections(conn, spec: EvmChainSpec) -> list[dict]:
    assert spec.adapter is not None
    sels = [H.selection(spec.adapter.launchpad_addresses(), spec.adapter.launchpad_topics()),
            H.selection([spec.pool_manager()], [index.V4_TOPICS0])]
    fee_em, fee_tp = spec.adapter.fee_emitter_and_topic()
    if fee_em and fee_tp:
        sels.append(H.selection([fee_em], [[fee_tp]]))
    hops: dict = {}
    for r in conn.execute(f"SELECT DISTINCT a.asset, a.ref_path::text AS ref_path FROM {spec.t('assets')} a JOIN {spec.t('pools')} p ON p.quote_asset = a.asset "
                          f"WHERE (p.{spec.lp_col} OR p.indexed) AND a.class <> %s AND a.ref_path IS NOT NULL", (spec.native_class,)).fetchall():
        for h in json.loads(r["ref_path"]):
            hops.setdefault(prices._hop_key(h), h)
    plain = sorted({h["emitter"].lower() for h in hops.values() if not prices._is_id(h["pool"])})
    if plain:
        sels.append(H.selection(plain, [[prices.SWAP_V3]]))
    managers: dict[str, set] = {}
    for h in hops.values():
        if prices._is_id(h["pool"]):
            managers.setdefault(h["emitter"].lower(), set()).add(h["pool"].lower())
    for em, ids in sorted(managers.items()):
        sels.append(H.selection([em], [[v4.TOPIC["Swap"]], sorted(ids)]))
    return sels


class Prefetch:
    def __init__(self, rpc, lo: int, hi: int, logs: list[dict], times: dict[int, int], sels: list[dict], source: str,
                 blocks: dict[int, dict] | None = None, *, rpc_cls=EvmChainRpc):
        self._rpc, self.lo, self.hi, self.logs, self.times, self.sels, self.source = rpc, lo, hi, logs, times, sels, source
        self._rpc_cls = rpc_cls
        self._blocks: dict[int, dict] = dict(blocks or {})
        self.served = 0; self.passed = 0; self.served_last = False
        self.invalidated = False

    def invalidate(self) -> None:
        """Drop all prefetched logs/blocks/times/selections after a detected reorg so stale fork data can never be served."""
        self.invalidated = True
        self.logs = []
        self.times = {}
        self._blocks = {}
        self.sels = []
        self.hi = self.lo - 1

    def cap_to(self, max_block: int) -> None:
        """Trim prefetched data strictly to ``<= max_block`` so ingestion never advances past canonical RPC tip."""
        cap = int(max_block)
        if cap < self.hi:
            self.hi = cap
            self.logs = [g for g in self.logs if int(g["blockNumber"], 16) <= cap]
            self.times = {b: t for b, t in self.times.items() if b <= cap}
            self._blocks = {b: d for b, d in self._blocks.items() if b <= cap}

    def __getattr__(self, name):
        return getattr(self._rpc, name)

    def block(self, tag, full: bool = False):
        if isinstance(tag, int) and not full and not self.invalidated:
            if tag in self._blocks:
                return dict(self._blocks[tag])
            if tag in self.times:
                return {"number": hex(tag), "timestamp": hex(self.times[tag])}
        blk_src = getattr(self._rpc, "blocks", None)
        if blk_src is not None and blk_src is not self._rpc:
            try:
                b = blk_src.block(tag, full)
                if b is not None:
                    return b
            except Exception as e:
                log.warning("prefetch block(%s) via blocks endpoint failed: %s", tag, str(e)[:120])
        return self._rpc.block(tag, full)

    def get_logs_multi(self, addresses, from_block: int, to_block: int, topics=None) -> list[dict]:
        if not self.invalidated and self.lo <= from_block and to_block <= self.hi and covered(addresses, topics, self.sels):
            want_a = {a.lower() for a in addresses}; want_t = _sets(topics)
            self.served += 1; self.served_last = True
            return [g for g in self.logs if from_block <= int(g["blockNumber"], 16) <= to_block and matches(g, want_a, want_t)]
        self.passed += 1; self.served_last = False
        if self.source == "rpc":
            return self._rpc_cls.get_logs_multi(self._rpc, addresses, from_block, to_block, topics)
        return self._rpc.get_logs_multi(addresses, from_block, to_block, topics)


def _too_big(e: Exception) -> bool:
    msg = str(e).lower()
    return "exceeds limit" in msg or "too many" in msg or "timed out" in msg or "timeout" in msg or "response size" in msg


def fetch(spec: EvmChainSpec, rpc, lo: int, hi: int, *, selections_fn=None, rpc_cls=EvmChainRpc, record_event_fn=None) -> Prefetch:
    with transaction() as conn:
        sels = selections_fn(conn) if selections_fn is not None else selections(conn, spec)
    hs = getattr(rpc, "hs", None)
    if hs is not None and not hypersync_down(spec):
        try:
            logs, through, times = hs.get_logs_sel(sels, lo, hi, upto=True, tries=LIVE_TRIES, all_blocks=True)
            _recovered(spec, record_event_fn=record_event_fn)
            return Prefetch(rpc, lo, through, logs, times, sels, "hypersync", blocks=getattr(hs, "last_blocks", None), rpc_cls=rpc_cls)
        except Exception as e:
            _failed(spec, e, record_event_fn=record_event_fn)
    s = _st(spec)
    addrs = sorted({a for sel in sels for a in (sel.get("address") or [])})
    while True:
        top = min(hi, lo + s["rpc_span"] - 1)
        try:
            logs = rpc_cls.get_logs_multi(rpc, addrs, lo, top, None)
        except Exception as e:
            if _too_big(e) and s["rpc_span"] > RPC_SPAN_MIN:
                s["rpc_span"] = max(RPC_SPAN_MIN, s["rpc_span"] // 2); continue
            raise
        s["rpc_span"] = min(RPC_SPAN, s["rpc_span"] * 2)
        logs.sort(key=lambda g: (int(g["blockNumber"], 16), int(g["logIndex"], 16)))
        return Prefetch(rpc, lo, top, logs, {}, [{"address": addrs, "topics": []}], "rpc", rpc_cls=rpc_cls)
