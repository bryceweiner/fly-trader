"""The training pipeline — the ``train`` slow-loop scheduler. Every ``INTERVAL_DAYS`` (default 14 days), or at once when
the operator asks, each enabled chain is refreshed independently in an isolated low-priority background OS process
(``subprocess.Popen`` with ``nice``) so training never shares the trading engine's GIL, never stalls live orders, and
never halts trading:

1. **Per-chain selector refresh (slow loop, every 14 days — including after handover):**
   Runs ``python -m fly_trader train-selector --chain <c>`` in a background child process. Keeping the selector rolling
   forward even after handover ensures the 14-day seat review always races the plastic fly against a fresh selector, not
   a frozen stale one. A new selector replaces the incumbent only if it passes its walk-forward + blind-holdout gates
   and beats/matches the deployed model (``versus_deployed``).
2. **Event-driven FlyNet re-bootstrap (never on a routine schedule):**
   Runs ``python -m fly_trader train-fly-selector --chain <c>`` in a background child process ONLY when:
   - no current fly bootstrap exists for ``chain``, OR
   - ``fly_requested`` (operator or governance automatic re-bootstrap), OR
   - the newly deployed selector changed strategy family / hold horizon / feature groups / dump veto compared to the
     current fly's teacher, OR
   - the 14-day seat review returned the seat to the selector since the fly was bootstrapped.
   Routine refreshes never wipe a healthy fly's learned KC→MBON weights.
3. **Automatic Fly replay (when no live money positions are open):**
   When ``config.AUTO_FLY_REPLAY`` is enabled and a chain lacks a replay verdict on the current definitions (or its fly
   was just re-bootstrapped / replay was requested), runs ``python -m fly_trader fly-replay --chain <c>`` in the same
   isolated low-priority child process — strictly gated on zero open live money positions and zero in-flight live
   orders/intents/txs (``ops/doctor.live_money_status``, fail-closed) and corpus readiness. Defers cleanly while live
   positions are open without delaying selector refreshes, and checks again every ``REPLAY_WAIT_S`` seconds.

A run starts only when the feature build is complete (every day aggregated and built with the current definitions);
otherwise it waits and checks again every hour. State for the console: ``ui_settings['training_pipeline']``.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg

from .. import config
from ..db.apilog import record_event
from ..db.connection import connect, transaction
from ..logging_setup import setup

log = logging.getLogger(__name__)
INTERVAL_DAYS = config.TRAIN_INTERVAL_DAYS
RETRY_S = 3600
REPLAY_WAIT_S = 300          # poll cadence while auto fly-replay waits for flat live books or an external job
KEY = "training_pipeline"
TRAIN_LOCK_KEY = 0x666C795F7472616E  # "fly_tran": one training pipeline worker per database
MIN_TRAINING_CGROUP_BYTES = 60 * 1024 ** 3  # train-selector peaks ~52 GB (train/decisions.py); refuse inside tight live-service cgroups
SUBPROCESS = True            # isolate slow-loop training in a nice'd child OS process (no GIL/memory contention with live runner)


class NotReady(RuntimeError):
    pass


def state() -> dict:
    with transaction() as conn:
        r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (KEY,)).fetchone()
    v = r["value"] if r else {}
    return v if isinstance(v, dict) else json.loads(v or "{}")


def _save(**kv) -> dict:
    v = {**state(), **kv}
    with transaction() as conn:
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                     (KEY, json.dumps(v, default=str)))
    return v


def request_run(fly: bool = False, reason: str | None = None, chain: str | None = None) -> None:
    """Run as soon as the worker sees it (the console's Retrain now); ``fly`` also re-bootstraps ``chain`` (or all chains)."""
    kv: dict = {"run_requested": True, "retry_after": None}
    if fly:
        if chain is not None:
            cur = list(state().get("fly_requested_chains") or [])
            if chain not in cur:
                cur.append(chain)
            kv.update(fly_requested_chains=cur, fly_reason=reason or "requested")
        else:
            kv.update(fly_requested=True, fly_reason=reason or "requested")
    _save(**kv)


def request_replay(chain: str | None = None, reason: str | None = None) -> None:
    """Queue an automatic ``fly-replay`` run for ``chain`` (or all enabled chains) once live books are flat."""
    from .. import markets
    st = state()
    needed = dict(st.get("replay_needed_by_chain") or {})
    retries = dict(st.get("replay_retry_after") or {})
    targets = [chain] if chain else [m.chain for m in markets.enabled()]
    for c in targets:
        needed[c] = reason or "requested"
        retries.pop(c, None)
    _save(replay_needed_by_chain=needed, replay_retry_after=retries)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def due(st: dict, now: datetime | None = None, handed_over: bool = False) -> bool:
    """Every ``INTERVAL_DAYS`` (default 14 d) or on request — including when ``handed_over=True`` so the per-chain
    selector continues refreshing in the background and the 14-day seat review always races against a current selector."""
    now = now or _now()
    if st.get("retry_after") and now < datetime.fromisoformat(st["retry_after"]):
        return False
    last = st.get("last_run_at")
    return bool(st.get("run_requested")) or last is None or now >= datetime.fromisoformat(last) + timedelta(days=INTERVAL_DAYS)


def _handed_over() -> bool:
    from .. import markets
    from ..agent import handover
    with transaction() as conn:
        return all(handover.state(conn, m.chain) is not None for m in markets.enabled())


def _parse_note(note) -> dict:
    if isinstance(note, dict):
        return note
    if isinstance(note, str) and note.startswith("{"):
        try:
            return json.loads(note)
        except Exception:
            return {}
    return {}


def _latest_selector_snap(chain: str) -> dict | None:
    from . import selector
    with transaction() as conn:
        rows = conn.execute(
            "SELECT id, ts, path, note FROM brain_snapshots "
            "WHERE kind = 'selector' AND (note LIKE %s OR note LIKE %s) "
            "ORDER BY id DESC",
            (f'%"chain": "{chain}"%', f'%"chain":"{chain}"%'),
        ).fetchall()
    for r in rows:
        meta = _parse_note(r["note"])
        if selector.is_current(meta, chain=chain):
            return {"id": int(r["id"]), "ts": r["ts"], "path": r["path"], "meta": meta, "deployable": selector.is_deployable(meta, chain=chain)}
    return None


def _deployed_selector_snap(chain: str) -> dict | None:
    """The selector actually deployed for ``chain`` (respecting operator pins, ``chain_ok``, and ``versus_deployed``)."""
    from ..agent import selector_session
    with transaction() as conn:
        dep = selector_session.deployed(conn, chain)
        if not dep:
            return None
        r = conn.execute("SELECT id, ts, path, note FROM brain_snapshots WHERE id = %s", (int(dep["id"]),)).fetchone()
    if not r:
        return None
    meta = _parse_note(r["note"])
    return {"id": int(r["id"]), "ts": r["ts"], "path": r["path"], "meta": meta, "deployable": True}


def _current_fly(chain: str | None = None) -> dict | None:
    from . import fly_selector
    with transaction() as conn:
        return fly_selector.latest_current(conn, chain=chain)


def _snapshot_meta(snapshot_id: int | None) -> dict | None:
    if not snapshot_id:
        return None
    with transaction() as conn:
        r = conn.execute("SELECT note FROM brain_snapshots WHERE id = %s", (int(snapshot_id),)).fetchone()
    return _parse_note(r["note"]) if r else None


def _seat_review(chain: str) -> dict | None:
    from ..agent import handover
    with transaction() as conn:
        return handover.last_review(conn, chain)


def _strategy_signature(meta: dict | None) -> tuple | None:
    """Canonical signature of a selector's strategy family, holds, feature groups, and dump veto.
    None when the snapshot lacks strategy-stack metadata (legacy snapshots)."""
    if not isinstance(meta, dict):
        return None
    strats = meta.get("strategies")
    if not isinstance(strats, dict) or not strats:
        return None
    top_groups = tuple(sorted(str(g) for g in (meta.get("groups") or ())))
    s_sig = tuple(sorted((str(k), int((v or {}).get("hold_min") or 0),
                          tuple(sorted(str(g) for g in (v["groups"] if isinstance(v, dict) and "groups" in v else top_groups))))
                         for k, v in strats.items()))
    veto = bool(meta.get("dump_veto") or any(c.get("name") == "dump veto" and c.get("passed") for c in (meta.get("components") or ())))
    return (s_sig, top_groups, veto)


def _fly_rebootstrap_reason(chain: str, st: dict, sel_snap: dict | None, fly_snap: dict | None) -> str | None:
    """Event-driven FlyNet re-bootstrap policy for ``chain`` (None: keep existing plastic fly untouched)."""
    if st.get("fly_requested") or chain in (st.get("fly_requested_chains") or ()):
        return str(st.get("fly_reason") or "operator requested")
    if fly_snap is None:
        return "no current fly bootstrap"
    if sel_snap and sel_snap.get("deployable"):
        new_sig = _strategy_signature(sel_snap.get("meta"))
        fly_meta = fly_snap.get("meta") if isinstance(fly_snap, dict) else None
        teacher_id = (fly_meta or {}).get("teacher_snapshot") if isinstance(fly_meta, dict) else None
        old_sig = _strategy_signature(_snapshot_meta(teacher_id)) if teacher_id else None
        if new_sig is not None and old_sig is not None and new_sig != old_sig:
            return "selector strategy/features changed"
    rev = _seat_review(chain)
    if rev and rev.get("changed") and rev.get("lead") == "selector":
        fly_ts = fly_snap.get("ts") if isinstance(fly_snap, dict) else None
        rev_at = rev.get("at")
        try:
            fly_epoch = fly_ts.timestamp() if isinstance(fly_ts, datetime) else (datetime.fromisoformat(str(fly_ts)).timestamp() if fly_ts else 0.0)
            if rev_at is not None and float(rev_at) > fly_epoch:
                return "selector won seat review"
        except Exception:
            pass
    return None


def _cmd_targets_chain(cmd: list[str], chain: str) -> bool:
    """Whether CLI ``cmd`` targets ``chain`` (matches ``--chain``, ``--chains``, or bare all-chain invocations)."""
    for i, tok in enumerate(cmd):
        if tok == "--chain" and i + 1 < len(cmd):
            return cmd[i + 1] == chain
        if tok.startswith("--chain="):
            return tok.split("=", 1)[1] == chain
        if tok == "--chains" and i + 1 < len(cmd):
            return chain in {x.strip() for x in cmd[i + 1].split(",") if x.strip()}
        if tok.startswith("--chains="):
            return chain in {x.strip() for x in tok.split("=", 1)[1].split(",") if x.strip()}
    return True


def _external_command_pids(commands: tuple[str, ...] | set[str], *, chain: str | None = None) -> list[int]:
    """Return PIDs of external CLI processes executing any subcommand in ``commands`` (optionally scoped to ``chain``)."""
    import psutil
    me = os.getpid()
    cmd_set = set(commands)
    found: list[int] = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            pid = int(p.info["pid"])
            if pid == me:
                continue
            cmd = p.info.get("cmdline") or []
            if not any(t in cmd_set for t in cmd):
                continue
            if chain is not None and not _cmd_targets_chain(cmd, chain):
                continue
            found.append(pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, ValueError):
            continue
    return found


def _external_training_pids(chain: str) -> list[int]:
    """Return PIDs of any external CLI training/replay process already running for ``chain``."""
    return _external_command_pids(("train-selector", "train-fly-selector", "matched-pair", "fly-replay"), chain=chain)


def _cgroup_memory_max_bytes() -> int | None:
    """Finite memory.max (bytes) of this process's cgroup v2, or None if unlimited/unavailable."""
    try:
        cg_text = Path("/proc/self/cgroup").read_text()
    except OSError:
        return None
    rel = None
    for line in cg_text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0":
            rel = parts[2].strip().lstrip("/")
            break
    if rel is not None:
        p = Path("/sys/fs/cgroup") / rel / "memory.max"
        try:
            raw = p.read_text().strip()
            return None if raw == "max" else int(raw)
        except (OSError, ValueError):
            pass
    return None


def check_training_cgroup(step: str) -> None:
    """Refuse to run heavy selector/fly training inside a tight cgroup shared with live trading."""
    if config.env_bool("TRAIN_ALLOW_TIGHT_CGROUP", False):
        return
    limit = _cgroup_memory_max_bytes()
    if limit is not None and limit < MIN_TRAINING_CGROUP_BYTES:
        raise RuntimeError(
            f"refusing to run {step} inside cgroup with memory.max={limit / 1024 ** 3:.1f} GiB "
            f"(< {MIN_TRAINING_CGROUP_BYTES / 1024 ** 3:.0f} GiB); run it in fly-trader-train.service "
            f"(fly-trader train-worker) or disable autostart on the in-console train worker"
        )


def acquire_train_lock():
    """Session advisory lock on a dedicated autocommit connection so console + systemd never double-train."""
    conn = connect(autocommit=True)
    try:
        ok = conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (TRAIN_LOCK_KEY,)).fetchone()["ok"]
    except Exception:
        conn.close()
        raise
    if not ok:
        conn.close()
        raise RuntimeError("another training pipeline worker holds the train lock; refusing to start a second one")
    return conn


def _spawn_child(cmd: list[str], stop_event: threading.Event | None, *, chain: str, step: str) -> int:
    """Run one slow-loop training step in an isolated nice'd child process so live trading never contends on the GIL."""
    if any(t in ("train-selector", "train-fly-selector", "fly-replay") for t in cmd):
        check_training_cgroup(f"{chain} {step}")
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.LOG_DIR / f"train_slow_{chain}.log"
    nice_val = int(config.TRAIN_SUBPROCESS_NICE)
    child_env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    nice_prefix = ["/usr/bin/nice", "-n", str(nice_val)] if (nice_val != 0 and os.path.exists("/usr/bin/nice")) else []

    with open(log_path, "ab") as logf:
        proc = subprocess.Popen([*nice_prefix, *cmd], cwd=str(config.REPO_ROOT), stdout=logf, stderr=subprocess.STDOUT,
                                env=child_env)
        _save(child_pid=proc.pid, active_chain=chain, stage=f"training {chain} {step} (pid {proc.pid})")
        log.info("[%s] slow-loop %s started in background subprocess pid=%d (nice +%d, log=%s)", chain, step, proc.pid, nice_val, log_path.name)
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    return int(rc)
                if stop_event is not None and stop_event.is_set():
                    log.info("[%s] stopping slow-loop %s subprocess pid=%d", chain, step, proc.pid)
                    proc.terminate()
                    try:
                        proc.wait(timeout=15.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5.0)
                    return -15
                if stop_event is not None:
                    stop_event.wait(2.0)
                else:
                    threading.Event().wait(2.0)
        finally:
            _save(child_pid=None, active_chain=None)


def _exec_selector(chain: str, stop_event: threading.Event | None, *, isolated: bool = True) -> dict:
    if isolated:
        rc = _spawn_child([sys.executable, "-m", "fly_trader", "train-selector", "--chain", chain], stop_event, chain=chain, step="selector")
        if stop_event is not None and stop_event.is_set():
            return {"stopped": True}
        if rc != 0:
            raise RuntimeError(f"train-selector --chain {chain} exited with status {rc} (see logs/train_slow_{chain}.log)")
        snap = _latest_selector_snap(chain)
        dep = _deployed_selector_snap(chain)
        return {
            "snapshot_id": snap["id"] if snap else (dep["id"] if dep else None),
            "deployable": bool(snap and snap["deployable"]),
            "deployed_id": dep["id"] if dep else None,
            "deployed_meta": dep["meta"] if dep else None,
            "meta": dep["meta"] if dep else None,
        }
    from . import selector
    wf = selector.main(stop_event=stop_event, chain=chain)
    if wf.get("stopped"):
        return {"stopped": True}
    dep = _deployed_selector_snap(chain)
    return {
        "snapshot_id": wf.get("snapshot_id"),
        "deployable": bool(wf.get("deployable")),
        "deployed_id": dep["id"] if dep else None,
        "deployed_meta": dep["meta"] if dep else None,
        "meta": dep["meta"] if dep else wf.get("meta"),
    }


def _exec_fly(chain: str, stop_event: threading.Event | None, *, isolated: bool = True) -> dict:
    if isolated:
        rc = _spawn_child([sys.executable, "-m", "fly_trader", "train-fly-selector", "--chain", chain], stop_event, chain=chain, step="fly bootstrap")
        if stop_event is not None and stop_event.is_set():
            return {"stopped": True}
        if rc != 0:
            raise RuntimeError(f"train-fly-selector --chain {chain} exited with status {rc} (see logs/train_slow_{chain}.log)")
        snap = _current_fly(chain)
        return {"snapshot_id": snap["id"] if snap else None, "meta": snap.get("meta") if isinstance(snap, dict) else None}
    from . import fly_selector
    boot = fly_selector.main(stop_event=stop_event, chain=chain)
    return {"snapshot_id": boot.get("snapshot_id"), "meta": boot.get("meta")}


def _safe_current_fly(chain: str) -> dict | None:
    try:
        return _current_fly(chain)
    except TypeError:
        return _current_fly()


def _chain_corpus_ready(chain: str) -> tuple[bool, str]:
    """Verify per-chain corpus readiness before starting ``chain``'s slow-loop training."""
    from . import decisions, mature
    if chain == "sol":
        return mature.build_complete()
    roots = decisions._roots(None, chain=chain)
    for root, _, current in roots:
        parts = sorted(root.glob("*/part.parquet"))
        if not parts:
            return False, f"no {chain} feature parts found in {root}"
        stale = [p for p in parts if not current(str(p))]
        if stale:
            return False, f"{len(stale)} stale {chain} feature part(s) (e.g. {stale[0].name})"
    return True, f"{chain} corpus ready"


def _replay_verdict(chain: str) -> dict | None:
    from . import fly_replay
    return fly_replay.verdict(chain)


def _live_money_flat() -> tuple[bool, str]:
    from ..ops import doctor
    st = doctor.live_money_status()
    return bool(st.get("flat")), str(st.get("reason") or "live position state unknown")


def _replay_corpus_ready(chain: str) -> tuple[bool, str]:
    """Check whether ``chain`` has a current feature corpus long enough for ``fly-replay``."""
    from . import decisions, fly_replay, mature
    if chain == "sol":
        ok, why = mature.build_complete()
        if not ok:
            return False, why
    try:
        roots = decisions._roots(None, chain=chain)
    except ValueError as e:
        return False, str(e)
    files: list[str] = []
    stale: list[str] = []
    for root, _, current in roots:
        parts = sorted(glob.glob(str(root / "*" / "part.parquet")))
        files.extend(parts)
        stale.extend(f for f in parts if not current(f))
    if not files:
        return False, f"no mature feature parts for {chain}"
    if stale:
        return False, f"{len(stale)} feature part(s) for {chain} need rebuild"
    n_days = len(files)
    lead = fly_replay._default_start_day(n_days)
    if n_days <= lead + 2:
        return False, f"corpus has {n_days} day(s); {chain} replay needs more than {lead + 2}"
    return True, f"{n_days} days ready"


def _dict_copy(st: dict, key: str) -> dict:
    v = st.get(key)
    return dict(v) if isinstance(v, dict) else {}


def _replay_in_backoff(st: dict, chain: str, now: datetime) -> bool:
    raw = _dict_copy(st, "replay_retry_after").get(chain)
    if not raw:
        return False
    try:
        return now < datetime.fromisoformat(str(raw))
    except ValueError:
        return False


def _save_replay_map(chain: str, *, waiting: str | None = None, retry_s: float | None = None,
                     error: str | None = None, clear_error: bool = False, clear_needed: bool = False,
                     needed: str | None = None, summary: dict | None = None) -> tuple[dict, str | None]:
    """Update per-chain auto-replay metadata in ``training_pipeline``; returns ``(saved_state, prev_waiting)``."""
    st = state()
    wait_map = _dict_copy(st, "replay_waiting")
    prev_waiting = wait_map.get(chain)
    retry_map = _dict_copy(st, "replay_retry_after")
    err_map = _dict_copy(st, "replay_last_error")
    need_map = _dict_copy(st, "replay_needed_by_chain")
    by_map = _dict_copy(st, "replay_by_chain")
    if waiting is None:
        wait_map.pop(chain, None)
    else:
        wait_map[chain] = waiting
    if retry_s is None:
        retry_map.pop(chain, None)
    else:
        retry_map[chain] = (_now() + timedelta(seconds=retry_s)).isoformat()
    if clear_error:
        err_map.pop(chain, None)
    elif error is not None:
        err_map[chain] = error[:300]
    if clear_needed:
        need_map.pop(chain, None)
    elif needed is not None:
        need_map[chain] = needed
    if summary is not None:
        by_map[chain] = summary
    saved = _save(
        replay_waiting=wait_map,
        replay_retry_after=retry_map,
        replay_last_error=err_map,
        replay_needed_by_chain=need_map,
        replay_by_chain=by_map,
    )
    return saved, prev_waiting


def _exec_replay(chain: str, stop_event: threading.Event | None, *, isolated: bool = True) -> dict:
    if isolated:
        rc = _spawn_child([sys.executable, "-m", "fly_trader", "fly-replay", "--chain", chain], stop_event, chain=chain, step="fly replay")
        if stop_event is not None and stop_event.is_set():
            return {"stopped": True}
        if rc != 0:
            raise RuntimeError(f"fly-replay --chain {chain} exited with status {rc} (see logs/train_slow_{chain}.log)")
        return {"verdict": _replay_verdict(chain)}
    from . import fly_replay
    out = fly_replay.main(stop_event=stop_event, chain=chain)
    if out.get("stopped"):
        return {"stopped": True}
    return {"verdict": _replay_verdict(chain) or (out if isinstance(out, dict) and out.get("finished_at") else None)}


def _maybe_auto_replay(chain: str, stop_event: threading.Event | None, *, isolated: bool = True, reason: str | None = None) -> dict:
    """Run ``fly-replay --chain <chain>`` automatically when enabled, corpus is ready, and no live money positions are open."""
    if not config.AUTO_FLY_REPLAY:
        return {"skipped": True, "reason": "AUTO_FLY_REPLAY disabled"}
    prev_v = _replay_verdict(chain)
    if prev_v is not None and not reason:
        return {"skipped": True, "verdict": prev_v}
    prev_at = prev_v.get("finished_at") if isinstance(prev_v, dict) else None
    ok_c, why_c = _replay_corpus_ready(chain)
    if not ok_c:
        _, prev_w = _save_replay_map(chain, waiting=why_c, retry_s=RETRY_S, needed=reason)
        if prev_w != why_c:
            log.info("[%s] auto fly-replay waiting for data: %s", chain, why_c)
            record_event("info", "pipeline", f"[{chain}] auto fly-replay waiting for data: {why_c}", {"chain": chain})
        return {"deferred": True, "kind": "data", "reason": why_c}
    if isolated and (pids := _external_training_pids(chain)):
        why_p = f"external training/replay already running for {chain} (pid {pids[0]})"
        _, prev_w = _save_replay_map(chain, waiting=why_p, retry_s=REPLAY_WAIT_S, needed=reason)
        if prev_w != why_p:
            log.info("[%s] auto fly-replay deferred: %s", chain, why_p)
        return {"deferred": True, "kind": "busy", "reason": why_p}
    flat, why_f = _live_money_flat()
    if not flat:
        msg = f"waiting for no open live money positions before {chain} fly-replay ({why_f})"
        _, prev_w = _save_replay_map(chain, waiting=msg, retry_s=REPLAY_WAIT_S, needed=reason)
        if prev_w != msg:
            log.info("[%s] %s", chain, msg)
            record_event("info", "pipeline", f"[{chain}] {msg}", {"chain": chain})
        return {"deferred": True, "kind": "live_open", "reason": msg}
    _save_replay_map(chain, waiting=None, retry_s=None, clear_error=True, needed=reason)
    try:
        res = _exec_replay(chain, stop_event, isolated=isolated)
    except psycopg.OperationalError:
        raise
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:240]
        log.warning("[%s] auto fly-replay failed: %s", chain, err)
        record_event("warning", "pipeline", f"[{chain}] auto fly-replay failed: {err}", {"chain": chain})
        _save_replay_map(chain, waiting=None, retry_s=RETRY_S, error=err, needed=reason)
        return {"error": err}
    if (stop_event is not None and stop_event.is_set()) or res.get("stopped"):
        return {"stopped": True}
    new_v = res.get("verdict")
    stale_verdict = reason is not None and prev_at is not None and isinstance(new_v, dict) and new_v.get("finished_at") == prev_at
    if not isinstance(new_v, dict) or stale_verdict:
        err = f"fly-replay --chain {chain} exited without storing an updated current verdict"
        log.warning("[%s] %s", chain, err)
        record_event("warning", "pipeline", f"[{chain}] {err}", {"chain": chain})
        _save_replay_map(chain, waiting=None, retry_s=RETRY_S, error=err, needed=reason)
        return {"error": err}
    summary = {"passed": bool(new_v.get("passed")), "reason": new_v.get("reason"), "finished_at": new_v.get("finished_at")}
    _save_replay_map(chain, waiting=None, retry_s=None, clear_error=True, clear_needed=True, summary=summary)
    record_event("info" if summary["passed"] else "warning", "pipeline",
                 f"[{chain}] auto fly-replay {'passed' if summary['passed'] else 'failed'}: {summary['reason']}",
                 {"chain": chain, **summary})
    return {"verdict": new_v}


def replay_due_chains(st: dict, now: datetime | None = None) -> list[str]:
    """Enabled chains that should run automatic ``fly-replay`` now (missing verdict or queued re-bootstrap, outside backoff)."""
    if not config.AUTO_FLY_REPLAY:
        return []
    from .. import markets
    ref = now or _now()
    needed = _dict_copy(st, "replay_needed_by_chain")
    due_chains: list[str] = []
    for m in markets.enabled():
        c = m.chain
        if _replay_in_backoff(st, c, ref):
            continue
        if needed.get(c) or _replay_verdict(c) is None:
            due_chains.append(c)
    return due_chains


def run_pending_replays(chains: list[str], stop_event: threading.Event | None = None, *, isolated: bool | None = None) -> dict:
    """Run queued or missing ``fly-replay`` verdicts between scheduled selector refreshes, strictly when live books are flat."""
    use_sub = SUBPROCESS if isolated is None else bool(isolated)
    st = state()
    needed = _dict_copy(st, "replay_needed_by_chain")
    results: dict[str, dict] = {}
    deferred_kind: str | None = None
    deferred_msg: str | None = None
    for c in chains:
        if stop_event is not None and stop_event.is_set():
            _save(stage="stopped", child_pid=None, active_chain=None)
            return {"stopped": True, "chains": results}
        r = _maybe_auto_replay(c, stop_event, isolated=use_sub, reason=needed.get(c))
        results[c] = r
        if r.get("stopped"):
            _save(stage="stopped", child_pid=None, active_chain=None)
            return {"stopped": True, "chains": results}
        if r.get("deferred") and deferred_msg is None:
            deferred_kind = r.get("kind")
            deferred_msg = r.get("reason")
    if deferred_msg is not None:
        stage = {"live_open": "waiting for flat live books", "data": "waiting for data"}.get(deferred_kind or "", "waiting for external job")
        _save(stage=stage, waiting=deferred_msg, child_pid=None, active_chain=None)
    else:
        cur_stage = str(state().get("stage") or "")
        if cur_stage.startswith(("waiting for flat live books", "waiting for data", "waiting for external job", "training ")):
            _save(stage="done", waiting=None, child_pid=None, active_chain=None)
    return {"chains": results}


def run(stop_event: threading.Event | None = None, *, isolated: bool | None = None) -> dict:
    """Execute one per-chain slow-loop refresh across all enabled chains.

    Each chain runs in its own isolated low-priority background subprocess (when ``isolated`` is True, the default)
    so live trading, streams, and the console never pause or contend for the GIL.
    """
    from .. import markets
    from . import mature
    use_sub = SUBPROCESS if isolated is None else bool(isolated)
    chains = [m.chain for m in markets.enabled()]
    if "sol" in chains and len(chains) == 1:
        ok, why = mature.build_complete()
        if not ok:
            raise NotReady(why)
    st = state()
    if use_sub:
        busy = {c: pids for c in chains if (pids := _external_training_pids(c))}
        if busy:
            detail = ", ".join(f"{c} (pid {pids[0]})" for c, pids in busy.items())
            raise NotReady(f"external training already running: {detail}")
    _save(stage="training the selector", started_at=_now().isoformat(), run_requested=False, retry_after=None, last_error=None, waiting=None)

    sel_by_chain: dict[str, int | None] = dict(st.get("selector_by_chain") or {})
    fly_by_chain: dict[str, int | None] = dict(st.get("fly_by_chain") or {})
    fly_done_chains: set[str] = set()
    rebootstrap_reasons: dict[str, str] = {}
    errors: dict[str, str] = {}
    not_ready_errs: dict[str, str] = {}
    sol_sel_id = st.get("selector_snapshot")
    sol_sel_dep = st.get("selector_deployable")
    fly_snapshot = st.get("fly_snapshot")

    for c in chains:
        if stop_event is not None and stop_event.is_set():
            return _save(stage="stopped", child_pid=None, active_chain=None)
        ok_c, why_c = _chain_corpus_ready(c)
        if not ok_c:
            if len(chains) == 1:
                raise NotReady(why_c)
            not_ready_errs[c] = why_c[:240]
            errors[c] = f"NotReady: {why_c}"[:240]
            log.warning("[%s] skipping slow-loop refresh (corpus not ready): %s", c, why_c)
            record_event("warning", "pipeline", f"[{c}] slow-loop skipped: {why_c}", {"chain": c})
            continue
        try:
            _save(stage=f"training {c} selector", active_chain=c)
            wf = _exec_selector(c, stop_event, isolated=use_sub)
            if stop_event is not None and stop_event.is_set() or wf.get("stopped"):
                return _save(stage="stopped", child_pid=None, active_chain=None)
            sel_by_chain[c] = wf.get("snapshot_id")
            if c == "sol" or len(chains) == 1:
                sol_sel_id, sol_sel_dep = wf.get("snapshot_id"), wf.get("deployable")
            _save(selector_snapshot=sol_sel_id, selector_deployable=sol_sel_dep, selector_by_chain=sel_by_chain)

            if "deployed_id" in wf or "deployed_meta" in wf:
                dep_id = wf.get("deployed_id")
                dep_meta = wf.get("deployed_meta")
                sel_snap = {"id": dep_id, "deployable": True, "meta": dep_meta} if dep_id is not None else None
            else:
                sel_snap = {"id": wf.get("snapshot_id"), "deployable": wf.get("deployable"), "meta": wf.get("meta")} if wf.get("snapshot_id") else _deployed_selector_snap(c)
            cur_fly = _safe_current_fly(c)
            cur_st = state()
            why_fly = _fly_rebootstrap_reason(c, cur_st, sel_snap, cur_fly)
            if why_fly:
                rebootstrap_reasons[c] = why_fly
                _save(stage=f"bootstrapping {c} fly ({why_fly})", active_chain=c)
                try:
                    boot = _exec_fly(c, stop_event, isolated=use_sub)
                    if stop_event is not None and stop_event.is_set() or boot.get("stopped"):
                        return _save(stage="stopped", child_pid=None, active_chain=None)
                    fly_by_chain[c] = boot.get("snapshot_id")
                    fly_done_chains.add(c)
                    live_req_chains = set(state().get("fly_requested_chains") or ())
                    if c in live_req_chains:
                        live_req_chains.discard(c)
                        _save(fly_requested_chains=sorted(live_req_chains))
                    if c == "sol" or len(chains) == 1:
                        fly_snapshot = boot.get("snapshot_id")
                    if config.AUTO_FLY_REPLAY:
                        _save_replay_map(c, retry_s=None, needed=why_fly)
                except (RuntimeError, ValueError) as e:
                    if c == "sol" and len(chains) == 1:
                        raise
                    errors[c] = f"fly bootstrap: {type(e).__name__}: {e}"[:240]
                    log.warning("[%s] fly bootstrap skipped: %s", c, e)
                    record_event("warning", "pipeline", f"[{c}] fly bootstrap skipped: {e}", {"chain": c, "reason": str(e)})
            if config.AUTO_FLY_REPLAY:
                need_reason = _dict_copy(state(), "replay_needed_by_chain").get(c)
                if need_reason or _replay_verdict(c) is None:
                    rr = _maybe_auto_replay(c, stop_event, isolated=use_sub, reason=need_reason)
                    if stop_event is not None and stop_event.is_set() or rr.get("stopped"):
                        return _save(stage="stopped", child_pid=None, active_chain=None)
        except Exception as e:
            errors[c] = f"{type(e).__name__}: {e}"[:240]
            log.exception("[%s] slow-loop refresh failed", c)
            record_event("error", "pipeline", f"[{c}] slow-loop refresh failed: {type(e).__name__}: {e}", {"chain": c})
            if len(chains) == 1:
                raise

    if not_ready_errs and len(not_ready_errs) == len(chains):
        raise NotReady("; ".join(f"{c}: {msg}" for c, msg in not_ready_errs.items()))
    if errors and len(errors) == len(chains):
        raise RuntimeError("; ".join(f"{c}: {msg}" for c, msg in errors.items()))

    now = _now()
    live_st = state()
    live_req_chains = set(live_st.get("fly_requested_chains") or ()) - fly_done_chains
    live_fly_req = bool(live_st.get("fly_requested")) and not all(c in fly_done_chains for c in chains)
    out = _save(stage="done", last_run_at=now.isoformat(), next_run_at=(now + timedelta(days=INTERVAL_DAYS)).isoformat(),
                selector_snapshot=sol_sel_id, selector_deployable=sol_sel_dep, selector_by_chain=sel_by_chain,
                fly_snapshot=fly_snapshot, fly_by_chain=fly_by_chain, fly_rebootstrap_reasons=rebootstrap_reasons,
                fly_requested=live_fly_req, fly_requested_chains=sorted(live_req_chains),
                fly_reason=live_st.get("fly_reason") if (live_fly_req or live_req_chains) else None,
                child_pid=None, active_chain=None,
                last_error="; ".join(f"{c}: {m}" for c, m in errors.items()) if errors else None)
    record_event("info", "pipeline", "training pipeline finished",
                 {k: out.get(k) for k in ("selector_snapshot", "selector_deployable", "selector_by_chain", "fly_snapshot", "fly_by_chain", "fly_rebootstrap_reasons")})
    return out


def main(stop_event: threading.Event | None = None, lock_conn=None) -> None:
    setup("train")
    owns_lock = lock_conn is None
    if owns_lock:
        try:
            lock_conn = acquire_train_lock()
        except RuntimeError as e:
            log.error("%s", e)
            record_event("error", "pipeline", str(e))
            raise
    try:
        _main_loop(stop_event)
    finally:
        if owns_lock and lock_conn is not None:
            try:
                lock_conn.close()
            except Exception as e:
                log.debug("pipeline lock_conn close failed: %s", e)


def _main_loop(stop_event: threading.Event | None = None) -> None:
    record_event("info", "pipeline", "training pipeline worker started", {"interval_days": INTERVAL_DAYS, "subprocess": SUBPROCESS, "nice": config.TRAIN_SUBPROCESS_NICE})
    while not (stop_event is not None and stop_event.is_set()):
        try:
            st = state()
            is_due = due(st, handed_over=_handed_over())
        except psycopg.OperationalError as e:
            log.warning("training pipeline transient database error checking schedule (%s: %s); retrying in 30s", type(e).__name__, e)
            (stop_event or threading.Event()).wait(30.0)
            continue
        if stop_event is not None and stop_event.is_set():
            break
        if is_due:
            try:
                run(stop_event)
            except NotReady as e:
                log.info("training waits for data: %s", e)
                _save(stage="waiting for data", waiting=str(e), retry_after=(_now() + timedelta(seconds=RETRY_S)).isoformat())
            except psycopg.OperationalError as e:
                log.warning("training pipeline transient database error (%s: %s); retrying in 30s", type(e).__name__, e)
            except Exception as e:
                log.exception("training pipeline failed")
                record_event("error", "pipeline", f"training pipeline failed: {type(e).__name__}: {e}")
                _save(stage="failed", last_error=f"{type(e).__name__}: {e}"[:300], retry_after=(_now() + timedelta(seconds=RETRY_S)).isoformat())
        else:
            try:
                pending_replays = replay_due_chains(st)
                if pending_replays:
                    run_pending_replays(pending_replays, stop_event)
            except psycopg.OperationalError as e:
                log.warning("training pipeline transient database error running auto fly-replay (%s: %s); retrying in 30s", type(e).__name__, e)
            except Exception as e:
                log.exception("auto fly-replay scheduler failed")
                record_event("error", "pipeline", f"auto fly-replay scheduler failed: {type(e).__name__}: {e}")
        if stop_event is not None:
            stop_event.wait(30.0)
        else:
            threading.Event().wait(30.0)
