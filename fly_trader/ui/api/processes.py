"""Processes: every worker thread with what it does, its state, start/stop, autostart and recent activity; the event log.

The workers are threads inside the console process (ops/supervisor.py). Every control here goes through ``runtime.sup()``,
so an observer console (``fly-trader ui --observe``) refuses them all; the guards the page shows by disabling a button
(already running, running outside the console, already stopping) are enforced again in the actions."""
from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
from contextlib import nullcontext

from fastapi.responses import JSONResponse

from ... import config
from ...db.apilog import record_event
from ...db.connection import transaction
from ...db.queries import q, q1
from ...logging_setup import scrub
from ...ops.safety_check import positions_near_exit
from ...ops.supervisor import WORKERS
from .. import runtime, security
from ..hub import ActionError, TopicError, action, topic
from ..state import ROLE_LABEL, WORKER_INFO, WORKER_TYPE, jv, worker_order

GROUPS = ("memecoins", "spot", "perps", "system")      # the menu's section order
LEVELS = ("info", "warning", "error")
ENGINES = ("runner", "kalshi_runner", "hl_engine")                          # a Safety reset must never run under them (safety.no_reset)
STOP_NOTE = {   # what stopping costs, beyond "it finishes its current step first"
    "runner": "While it is stopped nothing is bought or sold: open positions stay open until it runs again.",
    "pumpstream": "Without it the Solana feed goes stale within 3 minutes and the trading engine holds: no Solana entries or exits until it runs again.",
    "rh_stream": "Without it the Robinhood Chain feed goes stale within 3 minutes and the engine's Robinhood books hold: no entries or exits there until it runs again.",
    "ely_stream": "Without it the Elysium feed goes stale within 3 minutes and the engine's Elysium books hold: no entries or exits there until it runs again.",
    "hl_spot_stream": "Stopping pauses Hyperliquid Spot WebSocket Parquet collection and universe snapshot refreshes.",
    "hl_engine": "Stopping cancels resting Hyperliquid v2 orders and pauses the WS feed, Parquet recorder, drift monitor, and reconciler; open exchange positions stay open.",
}
_AUTOSTART = threading.Lock()                              # the autostart map is read-modify-written: one writer at a time
_RESTART_LOCK = threading.Lock()
_RESTARTING_AT = 0.0


def _title(name: str) -> str:
    return WORKER_INFO.get(name, (name,))[0]


def _state(s: dict, external: bool = False) -> str:
    """running / stopping / crashed / stopped for a console thread; ``external`` when only a CLI process runs the worker."""
    if s.get("alive"):
        return "stopping" if s.get("stopping") else "running"
    return "external" if external else "crashed" if s.get("error") else "stopped"


def _start_note(name: str) -> str | None:
    """What starting this worker sets off that the operator should know first (resets, real money)."""
    notes = []
    if name == "runner":
        if config.RESET_ON_START:
            notes.append("RESET_ON_START is on: it first archives and clears the books other than the race books and the live books.")
        if config.LIVE_ENABLED:
            notes.append("LIVE_ENABLED=1: trades the bot wallet with real SOL on the seat holder (the selector by default until the fly wins handover)."
                         if config.LIVE_WITHOUT_HANDOVER else
                         "LIVE_ENABLED=1: once the fly holds the selector's seat it also trades the bot wallet with real SOL.")
        if config.RH_ENABLED and config.RH_LIVE_ENABLED:
            notes.append("RH_LIVE_ENABLED=1: trades the Robinhood Chain wallet with real ETH on the seat holder (the RH selector by default until the RH fly wins handover)."
                         if config.LIVE_WITHOUT_HANDOVER else
                         "RH_LIVE_ENABLED=1: once the RH fly holds the seat it also trades the Robinhood Chain wallet with real ETH.")
        if config.ELY_ENABLED and config.ELY_LIVE_ENABLED:
            notes.append("ELY_LIVE_ENABLED=1: trades the Elysium wallet with real HYPE on the seat holder (the Elysium selector by default until the Elysium fly wins handover)."
                         if config.LIVE_WITHOUT_HANDOVER else
                         "ELY_LIVE_ENABLED=1: once the Elysium fly holds the seat it also trades the Elysium wallet with real HYPE.")
    elif name == "hl_engine" and config.HL_ENABLED and config.HL_LIVE_ENABLED:
        notes.append("HL_LIVE_ENABLED=1: trades the Hyperliquid API/agent wallet with real USDC when a deployable v2 model is loaded.")
    return " ".join(notes) or None


def _host_pid(sup) -> int | None:
    """The pid of the console that hosts the workers (an observer's own pid is not it)."""
    if not isinstance(sup, runtime.Observer):
        return sup.pid
    r = q1("SELECT pid FROM processes WHERE cmd[1] = 'thread' AND stopped_at IS NULL ORDER BY started_at DESC LIMIT 1")
    return int(r["pid"]) if r else None


def _hosting(sup) -> None:
    """Worker controls belong to the console that hosts the workers (procs.stop and the autostart row do not go through the
    Supervisor, so they would slip past the observer's refusal)."""
    if isinstance(sup, runtime.Observer):
        raise runtime.ObserverMode("this console only observes (fly-trader ui --observe): start and stop workers from the console that hosts them")


def _worker(body: dict, shown: bool = True) -> str:
    """The worker an action names: one of the cards on the page (``shown``), or any worker the Supervisor knows."""
    name = body.get("name")
    if not isinstance(name, str) or name not in (worker_order() if shown else WORKERS):
        raise ActionError(f"no worker {name!r} on this page", 400)
    return name


# ---------------------------------------------------------------- reads
@topic("processes.workers", every=3)
def workers(params: dict) -> dict:
    """One card per worker (grouped as the menu is), the external CLI processes, and which console hosts the threads."""
    sup = runtime.sup(); status = sup.status(); ext = sup.external()
    auto = jv((q1("SELECT value FROM ui_settings WHERE key = 'autostart'") or {}).get("value"))
    cards = []
    for name in worker_order():
        title, icon, desc, role = WORKER_INFO[name]; s = status.get(name) or {}
        err = (s.get("error") or "").splitlines()
        tb_text = scrub("\n".join(err[1:])).strip()[:2000] if len(err) > 1 and not s.get("alive") else ""
        cards.append({"name": name, "title": title, "icon": icon, "desc": desc, "role": role, "role_label": ROLE_LABEL[role],
                      "group": WORKER_TYPE.get(name, "system"), "state": _state(s, name in ext), "alive": bool(s.get("alive")), "stopping": bool(s.get("stopping")),
                      "started_at": s.get("started_at"), "stopped_at": s.get("stopped_at"),
                      "error": scrub(err[0])[:300] if err and not s.get("alive") else None,
                      "traceback": tb_text or None,
                      "external": name in ext, "autostart": bool(auto.get(name)),
                      "ext_pid": (ext.get(name) or {}).get("pid"), "ext_started_at": (ext.get(name) or {}).get("started_at"),
                      "start_note": _start_note(name), "stop_note": STOP_NOTE.get(name)})
    groups = [{"key": g, "title": g.capitalize(), "workers": [c for c in cards if c["group"] == g]} for g in GROUPS]
    counts = {k: sum(c["state"] == k for c in cards) for k in ("running", "stopping", "crashed", "stopped", "external")}
    return {"pid": sup.pid, "observer": isinstance(sup, runtime.Observer), "host_pid": _host_pid(sup),
            "external": [{"name": n, "title": _title(n), "pid": a.get("pid"), "started_at": a.get("started_at")} for n, a in ext.items()],
            "groups": [g for g in groups if g["workers"]],
            "counts": {**counts, "total": len(cards), "autostart": sum(c["autostart"] for c in cards),
                       "trade_needed": sum(c["role"] == "trade" for c in cards), "trade_up": sum(c["role"] == "trade" and c["state"] in ("running", "external") for c in cards)}}


@topic("processes.activity", every=3)
def activity(params: dict) -> dict:
    """A worker's last 12 log lines, newest first (the in-memory ring of this console, or logs/<name>.log for an observer)."""
    name = params.get("worker")
    if name not in WORKERS:
        raise TopicError(f"no worker {name!r}")
    rows = []
    for ln in [ln for ln in runtime.sup().log_tail(name, 200).splitlines() if ln.strip()][-12:]:
        try:
            d = json.loads(ln)
        except ValueError:
            d = None
        if isinstance(d, dict):
            rows.append({"time": str(d.get("ts", ""))[11:19], "level": str(d.get("level", "")), "what": scrub(str(d.get("msg", "")))[:300]})
        else:
            rows.append({"time": "", "level": "", "what": scrub(ln)[:300]})
    return {"name": name, "rows": rows[::-1]}


@topic("processes.events", every=10)
def events(params: dict) -> dict:
    """The last 200 events at the chosen levels (none chosen: errors)."""
    lv = params.get("levels")
    levels = [x for x in LEVELS if isinstance(lv, list) and x in lv] or ["error"]
    rows = q("SELECT ts, level, source, message FROM events WHERE level = ANY(%s) ORDER BY id DESC LIMIT 200", (levels,))
    return {"levels": levels, "rows": rows}


@topic("processes.event_stats", every=30)
def event_stats(params: dict) -> dict:
    """The last 24 hours of events: how many per level, and warnings and errors per hour (24 buckets, oldest first)."""
    by_level = {r["level"]: int(r["n"]) for r in q("SELECT level, count(*) AS n FROM events WHERE ts > now() - interval '24 hours' GROUP BY level")}
    rows = q("""SELECT h.h, COALESCE(sum(CASE WHEN e.level = 'warning' THEN 1 END), 0) AS warning, COALESCE(sum(CASE WHEN e.level = 'error' THEN 1 END), 0) AS error
                FROM generate_series(date_trunc('hour', now()) - interval '23 hours', date_trunc('hour', now()), interval '1 hour') AS h(h)
                LEFT JOIN events e ON e.ts >= h.h AND e.ts < h.h + interval '1 hour' AND e.level IN ('warning', 'error')
                GROUP BY h.h ORDER BY h.h""")
    return {"levels": {lv: by_level.get(lv, 0) for lv in LEVELS} | {k: v for k, v in by_level.items() if k not in LEVELS},
            "hours": [r["h"] for r in rows], "warning": [int(r["warning"]) for r in rows], "error": [int(r["error"]) for r in rows]}


@topic("processes.restart_safety", every=10)
def restart_safety(params: dict) -> dict:
    """Read-only 60-minute open-position restart safety check (AGENTS.md)."""
    worker = params.get("worker")
    if worker is not None:
        if not isinstance(worker, str) or worker not in WORKERS:
            raise TopicError(f"no worker {worker!r}")
        return positions_near_exit(workers=[worker])
    return positions_near_exit(workers=None)


def _check_restart_safety(workers: list[str] | None, body: dict):
    """Return a 409 JSONResponse if stopping/restarting ``workers`` is unsafe, or None when allowed."""
    force = body.get("force_unsafe", False)
    if not isinstance(force, bool):
        raise ActionError("force_unsafe must be true or false", 400)
    if force and security.current_remote_restricted():
        raise ActionError("force_unsafe is disabled on remote or HTTPS connections", 403)
    chk = positions_near_exit(workers=workers)
    if chk.get("safe") and not chk.get("unknown_state"):
        return None
    if force:
        record_event("warning", "console", "forced unsafe stop/restart", {
            "workers": workers or ["*"],
            "unsafe_live": len(chk.get("unsafe_live") or []),
            "in_flight": len(chk.get("in_flight") or []),
            "unknown_state": bool(chk.get("unknown_state")),
        })
        return None
    reasons = []
    if chk.get("unknown_state"):
        reasons.append(f"position state unknown ({chk.get('error') or 'database check failed'})")
    if chk.get("unsafe_live"):
        reasons.append(f"{len(chk['unsafe_live'])} open live position(s) within {chk.get('window_min', 60)} min of exit")
    if chk.get("in_flight"):
        reasons.append(f"{len(chk['in_flight'])} in-flight order/intent group(s)")
    msg = "Unsafe to stop/restart: " + "; ".join(reasons or ["safety check did not pass"]) + ". Pass force_unsafe=true from loopback to override."
    return JSONResponse(
        {
            "ok": False,
            "error": msg,
            "safety": chk,
            "unsafe_live": chk.get("unsafe_live") or [],
            "in_flight": chk.get("in_flight") or [],
            "unknown_state": bool(chk.get("unknown_state")),
        },
        status_code=409,
    )


# ---------------------------------------------------------------- controls
@action("processes.start")
def start(body: dict) -> dict:
    name = _worker(body); sup = runtime.sup(); _hosting(sup); title = _title(name)
    if sup.alive(name):
        raise ActionError(f"{title} is already running.")
    ext = sup.external()
    if name in ext:
        raise ActionError(f"{title} is running outside the console (pid {ext[name].get('pid')}): stop the external process first.")
    from . import safety
    with safety.no_reset() if name in ENGINES else nullcontext():       # never start an engine while a reset clears its books
        try:
            started = sup.start(name, started_by="console")
        except RuntimeError as e:
            raise ActionError(scrub(str(e))[:300]) from None
    if not started:
        raise ActionError(f"{title} is already running.")
    return {"message": f"Started {title}"}


@action("processes.stop")
def stop(body: dict) -> dict:
    name = _worker(body, shown=False); sup = runtime.sup(); _hosting(sup); title = _title(name)
    s = sup.status().get(name) or {}
    if not s.get("alive"):
        raise ActionError(f"{title} is not running.")
    if s.get("stopping"):
        raise ActionError(f"{title} is already stopping: it finishes its current step first.")
    if blocked := _check_restart_safety([name], body):
        return blocked
    if not sup.request_stop(name, by="console"):
        raise ActionError(f"{title} is not running.")
    return {"message": f"Stop requested: {title} finishes its current step, then stops."}


def _stop_external_worker(name: str) -> bool:
    """Stop an external worker via ``ops/procs.stop``. Trading workers explicitly receive ``grace_s=120.0, allow_sigkill=False``
    so in-flight swaps/orders are never interrupted by SIGKILL; non-trading workers use the default 30 s grace."""
    from ...ops import procs
    if name in procs.TRADING_WORKERS:
        return bool(procs.stop(name, grace_s=120.0, allow_sigkill=False))
    return bool(procs.stop(name))


@action("processes.stop_external")
def stop_external(body: dict) -> dict:
    """A worker started from the command line (`fly-trader worker start`): trading workers get SIGTERM with 120 s grace and
    no SIGKILL; non-trading workers get SIGTERM, 30 s, then SIGKILL (ops/procs.stop)."""
    name = _worker(body, shown=False); sup = runtime.sup(); _hosting(sup)
    a = sup.external().get(name)
    if not a:
        raise ActionError(f"No external {name} process is running.")
    if a.get("started_by") == "systemd":
        raise ActionError(f"{_title(name)} runs in its own systemd service (fly-trader-{name}.service); stop it with systemctl.")
    if blocked := _check_restart_safety([name], body):
        return blocked
    from ...ops import procs
    if not _stop_external_worker(name):
        if procs.alive(name) is not None:
            raise ActionError(
                f"External {name} process (pid {a.get('pid')}) did not exit within the grace period; "
                "SIGKILL was refused to protect in-flight orders.",
                409,
            )
        return {"message": f"The external {name} process had already exited"}
    return {"message": f"Stopped the external {name} process (pid {a.get('pid')})"}


@action("processes.autostart")
def autostart(body: dict) -> dict:
    """Whether a worker starts with the console: the whole ``autostart`` map is read, changed and written back."""
    name = _worker(body); on = body.get("on")
    if not isinstance(on, bool):
        raise ActionError("on must be true or false", 400)
    _hosting(runtime.sup())
    with _AUTOSTART:
        r = q1("SELECT value FROM ui_settings WHERE key = 'autostart'"); val = jv(r["value"]) if r else {}
        val[name] = on
        with transaction() as conn:
            conn.execute("INSERT INTO ui_settings (key, value) VALUES ('autostart', %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                         (json.dumps(val),))
    record_event("info", "console", "autostart changed", val)
    return {"message": f"Autostart {'on' if on else 'off'} for {_title(name)}"}


def _enable_autostart(names: list[str]) -> None:
    """Mark every worker in ``names`` as autostart=True so the restarted console launches them inside as threads."""
    if not names:
        return
    with _AUTOSTART:
        r = q1("SELECT value FROM ui_settings WHERE key = 'autostart'")
        val = jv(r["value"]) if r else {}
        for n in names:
            val[n] = True
        with transaction() as conn:
            conn.execute(
                "INSERT INTO ui_settings (key, value) VALUES ('autostart', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                (json.dumps(val),),
            )


def _spawn_restart(port: int, *, force_unsafe: bool = False) -> None:
    """Launch ``tools/restart_console.sh --no-feeds --port <port>`` in a detached session after a 1s grace delay
    so this HTTP response returns cleanly to the browser before the console receives SIGTERM."""
    script = config.REPO_ROOT / "tools" / "restart_console.sh"
    if not script.is_file():
        raise ActionError(f"Restart script not found: {script}", 500)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.LOG_DIR / "console_restart.log"
    args = [str(script), "--no-feeds", "--port", str(int(port))]
    if force_unsafe:
        args.append("--force-unsafe-restart")
    cmd_str = "sleep 1; exec " + " ".join(shlex.quote(a) for a in args)
    with open(log_path, "ab") as out:
        subprocess.Popen(
            ["/bin/bash", "-c", cmd_str],
            cwd=str(config.REPO_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


@action("processes.restart_console")
def restart_console(body: dict) -> dict:
    """Gracefully restart the console process. Any external CLI worker processes are stopped first and marked
    autostart=True so they come back inside the restarted console as supervised threads."""
    global _RESTARTING_AT
    sup = runtime.sup()
    _hosting(sup)
    from . import safety
    if safety._RESET.locked():
        raise ActionError("A reset is archiving and clearing books right now: wait for it to finish before restarting.")
    if blocked := _check_restart_safety(None, body):
        return blocked
    force_unsafe = bool(body.get("force_unsafe", False))
    now_m = time.monotonic()
    with _RESTART_LOCK:
        if _RESTARTING_AT and (now_m - _RESTARTING_AT) < 20.0:
            raise ActionError("Console restart is already in progress.")
        _RESTARTING_AT = now_m

    try:
        ext = sup.external()
        absorb = {n: a for n, a in ext.items() if a.get("started_by") != "systemd"}
        stopped_ext: list[str] = []
        if absorb:
            from ...ops import procs
            still_running: list[str] = []
            for name in sorted(absorb):
                if _stop_external_worker(name):
                    stopped_ext.append(name)
                elif procs.alive(name) is not None:
                    still_running.append(name)
            if still_running:
                raise ActionError(
                    f"External worker(s) ({', '.join(still_running)}) did not exit within the grace period; "
                    "SIGKILL was refused to protect in-flight orders. Console restart aborted.",
                    409,
                )
            # Mark every previously external worker for autostart so the fresh console hosts them as threads
            _enable_autostart(sorted(absorb))
        port = int(getattr(runtime, "PORT", 8501))
        record_event(
            "info",
            "console",
            "console restart requested",
            {"port": port, "stopped_external": stopped_ext, "force_unsafe": force_unsafe},
        )
        if force_unsafe:
            _spawn_restart(port, force_unsafe=True)
        else:
            _spawn_restart(port)
    except Exception:
        with _RESTART_LOCK:
            _RESTARTING_AT = 0.0
        raise

    extra = (f" Stopped external worker(s) ({', '.join(stopped_ext)}) and enabled autostart so they restart inside the console."
             if stopped_ext else "")
    return {"message": f"Restarting console on port {port}…{extra}", "port": port, "stopped_external": stopped_ext}
