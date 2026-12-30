"""Shared EVM stream worker loop (``rh_stream``, ``ely_stream``, and future EVM chain streams)."""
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
    return _STATE.setdefault(
        spec.chain,
        {
            "slow": {"at": 0.0},
            "v4": {"minute": None},
            "facts": {"proc": None, "at": 0.0},
            "corpus": {"proc": None},
        },
    )


def _status(spec: EvmChainSpec, **kv) -> None:
    key = spec.market.stream_status_key
    with transaction() as conn:
        r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (key,)).fetchone()
        cur = (r["value"] if r and isinstance(r["value"], dict) else json.loads(r["value"])) if r else {}
        cur.update(kv)
        cur["updated_at"] = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (key, json.dumps(cur, default=str)),
        )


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


def _spawn_low_prio(cmd: list[str], *, popen_fn=None):
    nice = ["/usr/bin/nice", "-n", "19"] if os.path.exists("/usr/bin/nice") else []
    return (popen_fn or subprocess.Popen)([*nice, *cmd], stdout=subprocess.DEVNULL)


def _orders_pending(spec: EvmChainSpec) -> bool:
    from ..agent import live_first
    chains = ("sol", "rh") if spec.chain == "rh" else ("sol", "rh", spec.chain)
    for chain in chains:
        m = live_first.mirror_of(chain)
        q = getattr(m, "ex", None) or getattr(m, "worker", None)
        try:
            if q is not None and q.pending():
                return True
        except Exception:
            return True
    return False


def corpus_apart(spec: EvmChainSpec, *, due_fn=None, popen_fn=None) -> dict:
    s = _st(spec)["corpus"]
    p = s["proc"]
    if p is not None and p.poll() is None:
        return {"building": p.pid}
    if p is not None:
        s["proc"] = None
        if p.returncode:
            log.warning("%s corpus child %d exited %d", spec.chain, p.pid, p.returncode)
    is_due = due_fn() if due_fn is not None else corpus.due(spec)
    if not is_due:
        return {}
    p = s["proc"] = _spawn_low_prio([sys.executable, "-m", "fly_trader", f"{spec.chain}-build-corpus"], popen_fn=popen_fn)
    log.info("%s corpus: a day is due, built by child process %d at the lowest CPU priority", spec.chain, p.pid)
    return {"started": p.pid}


def facts_apart(spec: EvmChainSpec, *, popen_fn=None, monotonic_fn=None) -> dict:
    s = _st(spec)["facts"]
    p = s["proc"]
    if p is not None and p.poll() is None:
        return {"running": p.pid}
    if p is not None:
        s["proc"] = None
        if p.returncode:
            log.warning("%s v4 facts child %d exited %d", spec.chain, p.pid, p.returncode)
    now_mono = (monotonic_fn or time.monotonic)()
    if now_mono - s["at"] < FACTS_EVERY_S:
        return {}
    s["at"] = now_mono
    p = s["proc"] = _spawn_low_prio([sys.executable, "-m", "fly_trader", f"{spec.chain}-v4-facts"], popen_fn=popen_fn)
    return {"started": p.pid}


def _stop_corpus(spec: EvmChainSpec) -> None:
    st = _st(spec)
    for p in (st["corpus"]["proc"], st["facts"]["proc"]):
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()


def v4_slot(
    spec: EvmChainSpec,
    out: dict,
    now: float | None = None,
    *,
    slot_fn=None,
    facts_fn=None,
    status_fn=None,
    orders_pending_fn=None,
    hypersync_down_fn=None,
) -> dict:
    """Mid-minute plain-v4 slot once per minute once the newest minute is written and no live order waits."""
    from ..agent import live_first
    v4_st = _st(spec)["v4"]
    t = time.time() if now is None else now
    m = int(t // 60)
    through = int((out.get("minutes") or {}).get("through") or 0)
    hs_down = hypersync_down_fn() if hypersync_down_fn is not None else prefetch.hypersync_down(spec)
    pending = orders_pending_fn() if orders_pending_fn is not None else _orders_pending(spec)
    if v4_st["minute"] == m or not live_first.mid_minute(t) or through < m * 60 or hs_down or pending:
        return {}
    v4_st["minute"] = m
    dl = m * 60 + live_first.MID_MINUTE[1]
    res = slot_fn(deadline=dl, now=t) if slot_fn is not None else v4_universe.slot(spec, deadline=dl, now=t)
    fx = facts_fn() if facts_fn is not None else facts_apart(spec)
    if status_fn is not None:
        status_fn(v4=res, v4_facts=fx or None)
    else:
        _status(spec, v4=res, v4_facts=fx or None)
    return res


def one_pass(
    spec: EvmChainSpec,
    rpc,
    skill=None,
    *,
    head_fn=None,
    prefetch_fetch_fn=None,
    hypersync_down_fn=None,
    prefetch_status_fn=None,
    index_run_fn=None,
    prices_run_fn=None,
    skill_daily_fn=None,
    skill_load_fn=None,
    minutes_run_fn=None,
    v4_note_fn=None,
    meta_run_fn=None,
    corpus_apart_fn=None,
    status_fn=None,
) -> dict:
    s_slow = _st(spec)["slow"]
    tm: dict[str, float] = {}
    t = time.monotonic()

    def lap(step_name: str) -> None:
        nonlocal t
        now_t = time.monotonic()
        tm[step_name] = round(now_t - t, 2)
        t = now_t

    head = (head_fn or _head)(rpc)
    with transaction() as conn:
        r = conn.execute(f"SELECT block, range_blocks FROM {spec.t('scan')} WHERE name = %s", (spec.cursor_name,)).fetchone()
    at = int(r["block"]) if r else -1
    behind = head - (at if r else 0)
    lap("head")
    hs_down = hypersync_down_fn() if hypersync_down_fn is not None else prefetch.hypersync_down(spec)
    ix_fn = index_run_fn or (lambda r_, **kw: index.run_once(spec, r_, **kw))
    px_fn = prices_run_fn or (lambda **kw: prices.run_once(spec, **kw))
    pf_fn = prefetch_fetch_fn or (lambda r_, lo, hi: prefetch.fetch(spec, r_, lo, hi))
    src = rpc
    pre = None
    if r is not None and at >= 0 and (behind <= LIVE_LAG_BLOCKS or hs_down):
        rng = scan.next_range(at, int(r["range_blocks"] or scan.START_RANGE), head - spec.confirmations())
        if rng is not None:
            pre = src = pf_fn(rpc, *rng)
            lap("logs")
            if pre.hi >= rng[0]:
                ix = ix_fn(src, max_ranges=1, head=pre.hi)
            else:
                ix = ix_fn(rpc, max_ranges=0, head=head - spec.confirmations())
        else:
            ix = ix_fn(rpc, max_ranges=0, head=head - spec.confirmations())
        lap("index")
        px = px_fn(max_ranges=2, rpc=src)
        lap("prices")
    else:
        ix = ix_fn(rpc, max_ranges=BACKFILL_RANGES if behind > LIVE_LAG_BLOCKS else 1)
        lap("index")
        px = px_fn(max_ranges=BACKFILL_RANGES if behind > LIVE_LAG_BLOCKS else 2, rpc=rpc)
        lap("prices")
    (skill_daily_fn or (lambda: wallet_skill.daily(spec)))()
    lap("skill_tables")
    try:
        eff_skill = (skill_load_fn() if skill_load_fn is not None else wallet_skill.load_today(spec)) if skill is None else skill
        mn = minutes_run_fn(src, eff_skill) if minutes_run_fn is not None else minutes.run_once(spec, src, eff_skill)
        lap("minutes")
    finally:
        if pre is not None and spec.v4_enabled():
            if v4_note_fn is not None:
                v4_note_fn(pre.logs)
            else:
                v4_universe.note(spec, pre.logs)
    mt, cp = {}, {}
    if mn.get("minutes") or time.monotonic() - s_slow["at"] >= SLOW_EVERY_S:
        s_slow["at"] = time.monotonic()
        mt = meta_run_fn() if meta_run_fn is not None else meta.run_once(spec)
        lap("meta")
        cp = (corpus_apart_fn() if corpus_apart_fn is not None else corpus_apart(spec)) if behind <= LIVE_LAG_BLOCKS * 20 else {}
        lap("corpus")
    pf_stat = prefetch_status_fn() if prefetch_status_fn is not None else prefetch.status(spec)
    out = {
        "head": head,
        "index_through": ix.get("through"),
        "behind_blocks": head - (ix.get("through") or 0),
        "index": ix.get("counts"),
        "prices": px,
        "minutes": mn,
        "meta": mt,
        "corpus": cp,
        "mode": "backfill" if behind > LIVE_LAG_BLOCKS else "live",
        "timings_s": tm,
        "logs_from": pre.source if pre is not None else ("hypersync" if hasattr(rpc, "hs") else "rpc"),
        "memory_reads": {"served": pre.served, "passed": pre.passed} if pre is not None else None,
        "hypersync": pf_stat or None,
    }
    st_kv = {**{k: v for k, v in out.items() if k != "minutes"}, "minutes_through": mn.get("through"), "error": None, "last_error": None}
    if status_fn is not None:
        status_fn(**st_kv)
    else:
        _status(spec, **st_kv)
    return out


def _wait_s(spec: EvmChainSpec, written_through: int | None, now: float | None = None) -> float:
    now = time.time() if now is None else now
    end = int(now // 60) * 60
    due = (end if (written_through or 0) < end else end + 60) + minutes.GRACE_S + 0.5
    return max(0.05, min(spec.stream_poll_s(), due - now))


def main(spec: EvmChainSpec, stop_event: threading.Event | None = None, *, on_start=None) -> None:
    setup(spec.stream_worker)
    if not spec.enabled():
        log.info("%s is off: %s idles", spec._enabled, spec.stream_worker)
        return
    from ..db import schema
    schema.apply_schema()
    rpc = logs_rpc(spec)
    stop = stop_event or threading.Event()
    if on_start is not None:
        on_start(stop)
    if not hasattr(rpc, "hs") and not spec.rpc_url_logs():
        log.warning(
            "%s running on public RPC (%s) without ENVIO_API_TOKEN or %s: indexing chunks at <=%d blocks and backfills slowly. "
            "Set %s=0 in .env if you do not need %s, or add ENVIO_API_TOKEN for fast HyperSync history.",
            spec.stream_worker, spec.rpc_url(), spec._rpc_url_logs, scan.MAX_RANGE, spec._enabled, spec.chain.upper(),
        )
    try:
        while not stop.is_set():
            try:
                out = one_pass(spec, rpc)
                if out["mode"] == "backfill":
                    log.info("%s backfill: through %s, %s blocks behind, %s",
                             spec.chain, out["index_through"], out["behind_blocks"], out["index"])
                    if out.get("logs_from") == "rpc" and prefetch.hypersync_down(spec):
                        stop.wait(RPC_CATCHUP_S)
                    else:
                        stop.wait(0.1)
                    continue
            except Exception as e:
                log.exception("%s pass failed: %s", spec.stream_worker, str(e)[:200])
                _status(spec, error=str(e)[:300], last_error=str(e)[:300])
                stop.wait(10.0)
                continue
            if spec.v4_enabled() and out.get("mode") == "live":
                v4_slot(spec, out)
            stop.wait(_wait_s(spec, (out.get("minutes") or {}).get("through")))
    finally:
        _stop_corpus(spec)


def status(spec: EvmChainSpec) -> dict:
    with transaction() as conn:
        r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (spec.market.stream_status_key,)).fetchone()
        scans = [
            dict(x) for x in conn.execute(
                f"SELECT name, block, range_blocks, updated_at FROM {spec.t('scan')} "
                "WHERE name NOT LIKE 'montra_reg:%%' ORDER BY name"
            ).fetchall()
        ]
        tbls = (
            ("rh_tokens", "rh_pools", "rh_swaps", "rh_curve_trades", "rh_minutes", "rh_base_prices")
            if spec.chain == "rh"
            else tuple(spec.t(x) for x in ("tokens", "pools", "swaps", "minutes", "base_prices", "meta"))
        )
        counts = {t: conn.execute(f"SELECT count(*) AS n FROM {t}").fetchone()["n"] for t in tbls}
    return {"status": (r["value"] if r else None), "cursors": scans, "rows": counts}
