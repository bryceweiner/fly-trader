"""Block -> timestamp estimation via batched grid sampling and minute-boundary bisection."""
from __future__ import annotations

import bisect

from . import scan

SAMPLE = 256
BATCH = 50                      # Montra RPC caps batches at 50 calls (safe across all EVM RPCs)
HDR_MAX = 400_000
_CACHE: dict[str, dict] = {}


def _cache_for(rpc, *, cache: dict[str, dict] | None = None) -> dict | None:
    store = _CACHE if cache is None else cache
    src = getattr(rpc, "blocks", rpc)
    url = getattr(src, "url", None)
    if not url:
        return None
    c = store.setdefault(url, {"starts": {}, "hdr": {}})
    if len(c["hdr"]) > HDR_MAX:
        c["hdr"].clear()
    return c


def evict_from(block_num: int, rpc=None, *, cache: dict[str, dict] | None = None) -> int:
    """Purge all cached header timestamps and minute-start boundaries at or after ``block_num`` (called on reorg)."""
    store = _CACHE if cache is None else cache
    cut = int(block_num)
    targets: list[dict] = []
    if rpc is not None:
        seen_urls: set[str] = set()
        raw = getattr(rpc, "_rpc", None)
        for obj in (rpc, raw, getattr(rpc, "blocks", None), getattr(raw, "blocks", None) if raw is not None else None):
            url = getattr(obj, "url", None)
            if url and url in store and url not in seen_urls:
                seen_urls.add(url)
                targets.append(store[url])
    if not targets:
        targets = list(store.values())
    removed = 0
    for c in targets:
        hdr = c.get("hdr")
        if isinstance(hdr, dict):
            stale_h = [b for b in hdr if b >= cut]
            for b in stale_h:
                del hdr[b]
            removed += len(stale_h)
        starts = c.get("starts")
        if isinstance(starts, dict):
            stale_s = [m for m, b in starts.items() if b >= cut]
            for m in stale_s:
                del starts[m]
            removed += len(stale_s)
    return removed


def _fetch(rpc, blocks: list[int], cache: dict[int, int], *, batch_size: int | None = None, pause_fn=None) -> None:
    need = [b for b in sorted(set(blocks)) if b not in cache]
    src = getattr(rpc, "blocks", rpc)
    step = BATCH if batch_size is None else int(batch_size)
    for i in range(0, len(need), step):
        chunk = need[i:i + step]
        res = src.batch([("eth_getBlockByNumber", [hex(b), False]) for b in chunk])
        if src is rpc:
            if pause_fn is not None:
                pause_fn()
            else:
                scan.pause(getattr(rpc, "spec", None))
        for b, r in zip(chunk, res):
            if not isinstance(r, dict) or not r.get("timestamp"):
                raise RuntimeError(f"no block {b} from the RPC")
            cache[b] = int(r["timestamp"], 16)


def _from_starts(hdr: dict[int, int], lo: int, hi: int, starts: list[tuple[int, int]], wanted: list[int]) -> dict[int, float]:
    starts = sorted(starts)
    start_blocks = [b for b, _ in starts]
    anchors = sorted({(lo, hdr[lo]), (hi, hdr[hi]), *((b, m) for b, m in starts), *((b, t) for b, t in hdr.items() if lo <= b <= hi)})
    ab = [b for b, _ in anchors]
    out = {}
    for blk in wanted:
        if blk in hdr:
            out[blk] = float(hdr[blk]); continue
        i = bisect.bisect_right(start_blocks, blk) - 1
        minute = starts[i][1] if i >= 0 else (hdr[lo] // 60) * 60
        j = bisect.bisect_right(ab, blk)
        (b0, t0), (b1, t1) = anchors[max(0, j - 1)], anchors[min(len(anchors) - 1, j)]
        t = t0 + (t1 - t0) * ((blk - b0) / (b1 - b0)) if b1 != b0 else float(t0)
        out[blk] = min(max(t, float(minute)), minute + 59.999)
    return out


def times(rpc, lo: int, hi: int, wanted: list[int], sample: int = SAMPLE, *, batch_size: int | None = None, pause_fn=None, cache: dict[str, dict] | None = None) -> dict[int, float]:
    if not wanted:
        return {}
    shared = _cache_for(rpc, cache=cache)
    cache: dict[int, int] = shared["hdr"] if shared else {}
    if shared is not None:
        _fetch(rpc, [lo, hi], cache, batch_size=batch_size, pause_fn=pause_fn)
        mlo, mhi = cache[lo] // 60, cache[hi] // 60
        st = shared["starts"]
        if all(m * 60 in st for m in range(mlo + 1, mhi + 1)):
            return _from_starts(cache, lo, hi, [(st[m * 60], m * 60) for m in range(mlo + 1, mhi + 1)], wanted)
    grid = list(range(lo, hi + 1, sample))
    if grid[-1] != hi:
        grid.append(hi)
    _fetch(rpc, grid, cache, batch_size=batch_size, pause_fn=pause_fn)
    searches = []
    for a, b in zip(grid, grid[1:]):
        ma, mb = cache[a] // 60, cache[b] // 60
        for m in range(ma + 1, mb + 1):
            searches.append([a, b, m * 60])
    while any(s[1] - s[0] > 1 for s in searches):
        mids = [(s[0] + s[1]) // 2 for s in searches if s[1] - s[0] > 1]
        _fetch(rpc, mids, cache, batch_size=batch_size, pause_fn=pause_fn)
        for s in searches:
            if s[1] - s[0] > 1:
                mid = (s[0] + s[1]) // 2
                if cache[mid] >= s[2]:
                    s[1] = mid
                else:
                    s[0] = mid
    starts = sorted((s[1], s[2]) for s in searches)
    if shared is not None:
        for blk, m in starts:
            shared["starts"][m] = blk
    start_blocks = [b for b, _ in starts]
    known = sorted(cache.items()); kb = [b for b, _ in known]
    out = {}
    for blk in wanted:
        if blk in cache:
            out[blk] = float(cache[blk]); continue
        i = bisect.bisect_right(start_blocks, blk) - 1
        minute = starts[i][1] if i >= 0 else (cache[lo] // 60) * 60
        j = bisect.bisect_right(kb, blk)
        (b0, t0), (b1, t1) = known[max(0, j - 1)], known[min(len(known) - 1, j)]
        t = t0 + (t1 - t0) * ((blk - b0) / (b1 - b0)) if b1 != b0 else float(t0)
        out[blk] = min(max(t, float(minute)), minute + 59.999)
    return out
