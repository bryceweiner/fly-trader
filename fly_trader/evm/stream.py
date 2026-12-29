"""Shared EVM stream worker loop (``ely_stream``, and future EVM chain streams)."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

from ..db.connection import transaction
from ..logging_setup import setup
from . import corpus, index, meta, minutes, prefetch, prices, scan, v4_universe, wallet_skill
from .rpc import logs_rpc
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
BACKFILL_RANGES = 20
LIVE_LAG_BLOCKS = 5_000
RPC_CATCHUP_S = 3.0
SLOW_EVERY_S = 60.0
FACTS_EVERY_S = 600.0
_STATE: dict[str, dict] = {}


def _st(spec: EvmChainSpec) -> dict:
    return _STATE.setdefault(spec.chain, {"slow_at": 0.0, "v4_min": None, "facts_proc": None, "facts_at": 0.0, "corpus_proc": None})


def _status(spec: EvmChainSpec, **kv) -> None:
    key = spec.market.stream_status_key
    with transaction() as conn:
        r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (key,)).fetchone()
        cur = (r["value"] if r and isinstance(r["value"], dict) else json.loads(r["value"])) if r else {}
        cur.update(kv); cur["updated_at"] = datetime.now(timezone.utc).isoformat()
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                     (key, json.dumps(cur, default=str)))


def _head(rpc) -> int:
    err = None
    for src in (getattr(rpc, "blocks", None), rpc):
        if src is None:
            continue
        try:
            return src.block_number()
        except Exception as e:
            err = e
    hs = getattr(rpc, "hs", None)
    if hs is not None and hs.height:
        return int(hs.height)
    raise err


def _spawn_low_prio(cmd: list[str]):
    nice = ["/usr/bin/nice", "-n", "19"] if os.path.exists("/usr/bin/nice") else []
    return subprocess.Popen([*nice, *cmd], stdout=subprocess.DEVNULL)


def _orders_pending(spec: EvmChainSpec) -> bool:
    from ..agent import live_first
    for chain in ("sol", "rh", spec.chain):
        m = live_first.mirror_of(chain)
        q = getattr(m, "ex", None) or getattr(m, "worker", None)
        try:
            if q is not None and q.pending():
                return True
        except Exception:
            return True
    return False


def corpus_apart(spec: EvmChainSpec) -> dict:
    s = _st(spec)
    p = s["corpus_proc"]
    if p is not None and p.poll() is None:
        return {"running": True}
    if p is not None:
        s["corpus_proc"] = None
        if p.returncode:
            log.warning("%s corpus child %d exited %d", spec.chain, p.pid, p.returncode)
    if not corpus.due(spec):
        return {"due": False}
    s["corpus_proc"] = _spawn_low_prio([sys.executable, "-m", "fly_trader", f"{spec.chain}-build-corpus"])
    return {"started": True}


def facts_apart(spec: EvmChainSpec) -> None:
    if not spec.v4_enabled():
        return
    s = _st(spec)
    p = s["facts_proc"]
    if p is not None and p.poll() is None:
        return
    if p is not None:
        s["facts_proc"] = None
        if p.returncode:
            log.warning("%s v4 facts child %d exited %d", spec.chain, p.pid, p.returncode)
    if time.monotonic() - s["facts_at"] < FACTS_EVERY_S:
        return
    s["facts_at"] = time.monotonic()
    s["facts_proc"] = _spawn_low_prio([sys.executable, "-m", "fly_trader", f"{spec.chain}-v4-facts"])


def one_pass(spec: EvmChainSpec, rpc, skill=None) -> dict:
    s = _st(spec); tm: dict[str, float] = {}; t = time.monotonic()
    def lap(step: str) -> None:
        nonlocal t
        now = time.monotonic(); tm[step] = round(now - t, 2); t = now

    head = _head(rpc)
    with transaction() as conn:
        r = conn.execute(f"SELECT block, range_blocks FROM {spec.t('scan')} WHERE name = %s", (spec.cursor_name,)).fetchone()
    at = int(r["block"]) if r else -1
    behind = head - (at if r else 0)
    lap("head")
    src = rpc; pre = None
    if r is not None and at >= 0 and (behind <= LIVE_LAG_BLOCKS or prefetch.hypersync_down(spec)):
        rng = scan.next_range(at, int(r["range_blocks"] or scan.START_RANGE), head - spec.confirmations())
        if rng is not None:
            pre = src = prefetch.fetch(spec, rpc, *rng); lap("logs")
            if pre.hi >= rng[0]:
                ix = index.run_once(spec, src, max_ranges=1, head=pre.hi)
            else:
                ix = index.run_once(spec, rpc, max_ranges=0, head=head - spec.confirmations())
        else:
            ix = index.run_once(spec, rpc, max_ranges=0, head=head - spec.confirmations())
        lap("index")
        px = prices.run_once(spec, max_ranges=2, rpc=src); lap("prices")
    else:
        ix = index.run_once(spec, rpc, max_ranges=BACKFILL_RANGES if behind > LIVE_LAG_BLOCKS else 1); lap("index")
        px = prices.run_once(spec, max_ranges=BACKFILL_RANGES if behind > LIVE_LAG_BLOCKS else 2, rpc=rpc); lap("prices")
    wallet_skill.daily(spec); lap("skill_tables")
    try:
        mn = minutes.run_once(spec, src, wallet_skill.load_today(spec) if skill is None else skill); lap("minutes")
    finally:
        if pre is not None and spec.v4_enabled():
            v4_universe.note(spec, pre.logs)
    mt, cp = {}, {}
    if mn.get("minutes") or time.monotonic() - s["slow_at"] >= SLOW_EVERY_S:
        s["slow_at"] = time.monotonic()
        mt = meta.run_once(spec); lap("meta")
        cp = corpus_apart(spec) if behind <= LIVE_LAG_BLOCKS * 20 else {}; lap("corpus")
    out = {"head": head, "index_through": ix.get("through"), "behind_blocks": head - (ix.get("through") or 0), "index": ix.get("counts"),
           "prices": px, "minutes": mn, "meta": mt, "corpus": cp, "mode": "backfill" if behind > LIVE_LAG_BLOCKS else "live", "timings_s": tm,
           "logs_from": pre.source if pre is not None else ("hypersync" if hasattr(rpc, "hs") else "rpc"),
           "memory_reads": {"served": pre.served, "passed": pre.passed} if pre is not None else None,
           "hypersync": prefetch.status(spec) or None}
    _status(spec, **{k: v for k, v in out.items() if k != "minutes"}, minutes_through=mn.get("through"), error=None, last_error=None)
    return out


def _wait_s(spec: EvmChainSpec, out: dict) -> float:
    if out.get("mode") == "backfill":
        return RPC_CATCHUP_S if prefetch.hypersync_down(spec) else 0.1
    return max(0.5, min(spec.stream_poll_s(), 60.0 - (time.time() % 60.0) + 1.0))


def main(spec: EvmChainSpec, stop_event: threading.Event | None = None) -> None:
    setup(spec.stream_worker)
    if not spec.enabled():
        log.info("%s is off: %s idles", spec._enabled, spec.stream_worker); return
    from ..db import schema
    schema.apply_schema()
    rpc = logs_rpc(spec); stop = stop_event or threading.Event(); s = _st(spec)
    if not hasattr(rpc, "hs") and not spec.rpc_url_logs():
        log.warning(
            "%s running on public RPC (%s) without ENVIO_API_TOKEN or %s: indexing chunks at <=%d blocks and backfills slowly. "
            "Set %s=0 in .env if you do not need %s, or add ENVIO_API_TOKEN for fast HyperSync history.",
            spec.stream_worker, spec.rpc_url(), spec._rpc_url_logs, scan.MAX_RANGE, spec._enabled, spec.chain.upper(),
        )
    while not stop.is_set():
        try:
            from ..agent import live_first
            out = one_pass(spec, rpc)
            if out.get("mode") == "live" and spec.v4_enabled():
                t_now = time.time()
                cur_m = int(t_now // 60)
                through = int((out.get("minutes") or {}).get("through") or 0)
                if (cur_m != s["v4_min"] and live_first.mid_minute(t_now) and through >= cur_m * 60
                        and not prefetch.hypersync_down(spec) and not _orders_pending(spec)):
                    s["v4_min"] = cur_m
                    v4_universe.slot(spec, deadline=cur_m * 60 + live_first.MID_MINUTE[1])
                    facts_apart(spec)
            stop.wait(_wait_s(spec, out))
        except Exception as e:
            log.warning("%s pass failed: %s", spec.stream_worker, str(e)[:200])
            _status(spec, error=str(e)[:200], last_error=str(e)[:200])
            stop.wait(5.0)


def status(spec: EvmChainSpec) -> dict:
    with transaction() as conn:
        r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (spec.market.stream_status_key,)).fetchone()
        scans = [
            dict(x) for x in conn.execute(
                f"SELECT name, block, range_blocks, updated_at FROM {spec.t('scan')} "
                "WHERE name NOT LIKE 'montra_reg:%%' ORDER BY name"
            ).fetchall()
        ]
        tbls = tuple(spec.t(x) for x in ("tokens", "pools", "swaps", "minutes", "base_prices", "meta"))
        counts = {t: conn.execute(f"SELECT count(*) AS n FROM {t}").fetchone()["n"] for t in tbls}
    return {"status": (r["value"] if r else None), "cursors": scans, "rows": counts}
