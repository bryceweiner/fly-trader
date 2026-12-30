"""Worker processes started from the CLI (`fly-trader worker start`), detached in their own session so a console restart never kills them.
PIDs and commands are recorded in `processes`; liveness is checked with psutil, not trusted from the row."""
from __future__ import annotations

import json
import logging
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover - fallback path tested explicitly
    psutil = None

from .. import config
from ..db.apilog import record_event
from ..db.connection import connect, transaction

log = logging.getLogger(__name__)

WORKERS: dict[str, list[str]] = {
    "discover": ["discover"],
    "runner": ["run"],
    "train": ["train-worker"],
    "replay": ["replay-pull"],
    "pumpstream": ["pumpstream"],
    "rh_stream": ["rh-backfill"],
    "ely_stream": ["ely-stream"],
    "hl_engine": ["hl-run"],
    "hl_spot_stream": ["hl-spot-stream"],
}
TRADING_WORKERS: frozenset[str] = frozenset({
    "runner",
    "hl_engine",
    "pumpstream",
    "rh_stream",
    "ely_stream",
    "hl_spot_stream",
    "kalshi_stream",
})
PYTHON = str(config.REPO_ROOT / ".venv" / "bin" / "python")
_START_LOCK = threading.Lock()
_START_PG_LOCK_KEY = 0x666C795F70726F63  # "fly_proc": serializes external worker spawning + DB registration


def _cmd(name: str, extra: list[str] | None = None) -> list[str]:
    return [PYTHON, "-m", "fly_trader", *WORKERS[name], *(extra or [])]


def proc_pgid(pid: int) -> int | None:
    """Return the process group id of ``pid``, or None if unavailable."""
    try:
        pg = int(os.getpgid(int(pid)))
        return pg if pg > 0 else None
    except (OSError, TypeError, ValueError):
        return None


def _proc_create_time_linux(pid: int) -> float | None:
    """Read process start time (epoch seconds) from ``/proc/<pid>/stat`` and ``/proc/stat``."""
    stat_path = Path(f"/proc/{int(pid)}/stat")
    if not stat_path.is_file():
        return None
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 2:].split()
        if len(fields) <= 19:
            return None
        if fields[0] == "Z":
            return None
        start_ticks = int(fields[19])
        clk_tck = float(os.sysconf("SC_CLK_TCK"))
        btime = None
        for line in Path("/proc/stat").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("btime "):
                btime = float(line.split()[1])
                break
        if btime is None or clk_tck <= 0:
            return None
        return btime + (start_ticks / clk_tck)
    except (OSError, ValueError, IndexError):
        return None


def _proc_create_time_ps(pid: int) -> float | None:
    """Fallback process start time (epoch seconds) via ``ps -o lstart=,stat= -p <pid>``."""
    try:
        env = dict(os.environ, LC_ALL="C")
        r = subprocess.run(
            ["ps", "-o", "lstart=,stat=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            timeout=3.0,
            env=env,
        )
        if r.returncode != 0:
            return None
        line = r.stdout.strip()
        if not line:
            return None
        parts = line.split()
        if len(parts) < 6:
            return None
        state = parts[-1]
        if "Z" in state:
            return None
        lstart = " ".join(parts[:5])
        tm = time.strptime(lstart, "%a %b %d %H:%M:%S %Y")
        return float(time.mktime(tm))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def proc_create_time(pid: int) -> float | None:
    """Return process creation epoch timestamp for live non-zombie ``pid``, or None if gone/zombie."""
    try:
        ipid = int(pid)
    except (TypeError, ValueError):
        return None
    if ipid <= 0:
        return None
    if psutil is not None:
        try:
            p = psutil.Process(ipid)
            if p.status() == psutil.STATUS_ZOMBIE:
                return None
            return float(p.create_time())
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            return None
    ct = _proc_create_time_linux(ipid)
    if ct is not None:
        return ct
    return _proc_create_time_ps(ipid)


def pid_matches(pid: int, expected_create_time: float | None = None, *, tolerance_s: float = 2.0) -> bool:
    """Verify OS process ``pid`` is alive (non-zombie) and matches ``expected_create_time`` when recorded."""
    if expected_create_time is None:
        if psutil is not None:
            try:
                for p in psutil.process_iter():
                    if int(p.pid) == int(pid):
                        if hasattr(p, "status"):
                            try:
                                return p.status() != psutil.STATUS_ZOMBIE
                            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                                return False
                            except psutil.AccessDenied:
                                return True
                        return True
            except Exception as e:
                log.debug("pid_matches process_iter failed for pid=%s: %s", pid, e)
        return proc_create_time(pid) is not None
    actual_ct = proc_create_time(pid)
    if actual_ct is None:
        return False
    try:
        return abs(actual_ct - float(expected_create_time)) <= float(tolerance_s)
    except (TypeError, ValueError):
        return False


def _cmdline_fallback(pid: int) -> list[str]:
    proc_cmd = Path(f"/proc/{int(pid)}/cmdline")
    if proc_cmd.is_file():
        try:
            raw = proc_cmd.read_bytes()
            return [a.decode("utf-8", "replace") for a in raw.split(b"\x00") if a]
        except OSError:
            return []
    try:
        r = subprocess.run(["ps", "-o", "command=", "-p", str(int(pid))], capture_output=True, text=True, timeout=3.0)
        if r.returncode != 0 or not r.stdout.strip():
            return []
        return shlex.split(r.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def _worker_subcmd(argv: list[str]) -> str | None:
    """Extract the canonical fly-trader worker subcommand from an OS argv list, or None if not a fly-trader invocation."""
    if not argv:
        return None
    if len(argv) >= 4 and argv[1] == "-m" and argv[2] == "fly_trader":
        return argv[3]
    if len(argv) >= 2 and Path(argv[0]).name in ("fly-trader", "fly_trader"):
        return argv[1]
    if len(argv) >= 3 and Path(argv[1]).name in ("fly-trader", "fly_trader"):
        return argv[2]
    if len(argv) >= 3 and Path(argv[1]).name == "__main__.py" and Path(argv[1]).parent.name == "fly_trader":
        return argv[2]
    return None


def _matches_worker_argv(argv: list[str], name: str, expected_cmd: list[str] | None) -> bool:
    if not argv:
        return False
    if name not in WORKERS:
        return bool(expected_cmd) and argv == list(expected_cmd)
    needles = {"train-worker", "train-selector"} if name == "train" else {WORKERS[name][0]}
    if expected_cmd:
        exp_subcmd = _worker_subcmd(list(expected_cmd))
        if exp_subcmd is None or exp_subcmd not in needles:
            return argv == list(expected_cmd)
    actual_subcmd = _worker_subcmd(argv)
    return actual_subcmd is not None and actual_subcmd in needles


def _is_ours(pid: int, name: str, expected_cmd: list[str] | None = None,
             expected_create_time: float | None = None) -> bool:
    if psutil is not None:
        try:
            p = psutil.Process(int(pid))
            if p.status() == psutil.STATUS_ZOMBIE:
                return False
            if expected_create_time is not None and abs(p.create_time() - float(expected_create_time)) > 2.0:
                return False
            argv = list(p.cmdline())
            return _matches_worker_argv(argv, name, expected_cmd)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, TypeError, ValueError):
            return False
    if not pid_matches(pid, expected_create_time):
        return False
    return _matches_worker_argv(_cmdline_fallback(int(pid)), name, expected_cmd)


def _signal_proc(pid: int, pgid: int | None, sig: int) -> bool:
    """Signal process group ``pgid`` via ``os.killpg`` when valid (and not our own pgid), falling back to ``os.kill``."""
    my_pgid = proc_pgid(os.getpid())
    use_pgid: int | None = None
    if pgid is not None:
        try:
            pg = int(pgid)
            if pg > 0 and pg != my_pgid:
                use_pgid = pg
        except (TypeError, ValueError):
            use_pgid = None
    if use_pgid is not None:
        try:
            os.killpg(use_pgid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            pass
    try:
        os.kill(int(pid), sig)
        return True
    except ProcessLookupError:
        return False


def reconcile(conn) -> None:
    """Mark dead EXTERNAL worker processes stopped. Thread rows (cmd[0] == 'thread') belong to the console's
    Supervisor and are left alone."""
    rows = conn.execute("SELECT id, name, pid, cmd, create_time FROM processes WHERE stopped_at IS NULL").fetchall()
    for r in rows:
        if r["cmd"] and r["cmd"][0] == "thread":
            continue
        if not _is_ours(r["pid"], r["name"], expected_cmd=r["cmd"], expected_create_time=r.get("create_time")):
            conn.execute("UPDATE processes SET stopped_at = now(), exit_code = COALESCE(exit_code, -1) WHERE id = %s", (r["id"],))


def alive(name: str) -> dict | None:
    with transaction() as conn:
        reconcile(conn)
        r = conn.execute("SELECT * FROM processes WHERE name = %s AND stopped_at IS NULL AND cmd[1] <> 'thread' "
                         "ORDER BY started_at DESC LIMIT 1", (name,)).fetchone()
        return dict(r) if r else None


def start(name: str, extra: list[str] | None = None, started_by: str = "console") -> int:
    if name not in WORKERS:
        raise ValueError(f"unknown worker {name}")
    with _START_LOCK:
        lock_conn = connect(autocommit=True)
        locked = False
        try:
            lock_conn.execute("SELECT pg_advisory_lock(%s)", (_START_PG_LOCK_KEY,))
            locked = True
            if (a := alive(name)) is not None:
                return int(a["pid"])
            with transaction() as conn:   # a console thread already running this worker: never launch a second copy
                t = conn.execute(
                    "SELECT id, pid, create_time FROM processes WHERE name = %s AND stopped_at IS NULL AND cmd[1] = 'thread'",
                    (name,),
                ).fetchone()
                if t:
                    if pid_matches(int(t["pid"]), t.get("create_time")):
                        raise RuntimeError(f"{name} is already running as a console thread (pid {t['pid']}); stop it there first")
                    conn.execute("UPDATE processes SET stopped_at = now(), exit_code = -1 WHERE id = %s", (t["id"],))
            config.LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = config.LOG_DIR / f"{name}.out.log"
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            cmd = _cmd(name, extra)
            with open(log_path, "ab") as out:
                proc = subprocess.Popen(cmd, cwd=str(config.REPO_ROOT), stdout=out, stderr=subprocess.STDOUT,
                                        start_new_session=True, env=env)
            create_time = proc_create_time(proc.pid)
            pgid = proc_pgid(proc.pid) or int(proc.pid)
            try:
                with transaction() as conn:
                    conn.execute(
                        "INSERT INTO processes (name, pid, pgid, cmd, log_path, started_by, create_time) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                        (name, proc.pid, pgid, cmd, str(log_path), started_by, create_time),
                    )
            except Exception as e:        # e.g. processes_live_uniq raced by another starter: do not leave an unregistered worker running
                _signal_proc(proc.pid, pgid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    _signal_proc(proc.pid, pgid, signal.SIGKILL)
                    proc.wait(timeout=5.0)
                raise RuntimeError(f"cannot register {name}: {type(e).__name__}: {e}") from e
            record_event("info", "procs", f"started {name}", {"pid": proc.pid, "pgid": pgid, "cmd": cmd})
            return proc.pid
        finally:
            if locked:
                try:
                    lock_conn.execute("SELECT pg_advisory_unlock(%s)", (_START_PG_LOCK_KEY,))
                except Exception as e:
                    log.warning("procs.start(%s): pg_advisory_unlock failed: %s", name, e)
            try:
                lock_conn.close()
            except Exception as e:
                log.warning("procs.start(%s): lock_conn.close failed: %s", name, e)


def stop(name: str, grace_s: float | None = None, *, allow_sigkill: bool | None = None) -> bool:
    """Gracefully stop external worker ``name`` via SIGTERM.

    Trading workers default to ``grace_s=120.0`` and ``allow_sigkill=False`` so in-flight swaps/orders are never
    interrupted by SIGKILL; if still alive after the grace window, logs a warning, leaves the ``processes`` row live,
    and returns ``False``. Non-trading workers default to ``grace_s=30.0`` and ``allow_sigkill=True``.
    """
    a = alive(name)
    if a is None:
        return False
    is_trading = name in TRADING_WORKERS
    eff_grace = (120.0 if is_trading else 30.0) if grace_s is None else float(grace_s)
    eff_sigkill = (not is_trading) if allow_sigkill is None else bool(allow_sigkill)
    pid = int(a["pid"])
    pgid = a.get("pgid")
    ecmd = a.get("cmd")
    ect = a.get("create_time")
    _signal_proc(pid, pgid, signal.SIGTERM)
    t0 = time.monotonic()
    while time.monotonic() - t0 < eff_grace and _is_ours(pid, name, expected_cmd=ecmd, expected_create_time=ect):
        time.sleep(0.5)
    still_alive = _is_ours(pid, name, expected_cmd=ecmd, expected_create_time=ect)
    killed = False
    if still_alive:
        if not eff_sigkill:
            log.warning(
                "procs.stop(%s): pid %s still alive after %.1fs grace; refusing SIGKILL to protect in-flight orders",
                name, pid, eff_grace,
            )
            record_event(
                "warning",
                "procs",
                f"refused SIGKILL for {name} after {eff_grace:.0f}s grace (still running)",
                {"pid": pid, "pgid": pgid, "grace_s": eff_grace},
            )
            return False
        killed = _signal_proc(pid, pgid, signal.SIGKILL)
    with transaction() as conn:
        conn.execute("UPDATE processes SET stopped_at = now(), exit_code = %s WHERE id = %s", (-9 if killed else 0, a["id"]))
    record_event("info", "procs", f"stopped {name}" + (" (SIGKILL)" if killed else ""), {"pid": pid, "pgid": pgid})
    return True


def tail_log(name: str, lines: int = 60) -> str:
    p = config.LOG_DIR / f"{name}.out.log"
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 64000))
        data = f.read().decode("utf-8", "replace")
    return "\n".join(data.splitlines()[-lines:])


def worker_cli(action: str, name: str | None, *, force_unsafe: bool = False) -> None:
    if action == "status":
        for n in WORKERS:
            a = alive(n)
            print(f"{n:10s} {'alive pid=' + str(a['pid']) if a else 'stopped'}")
        return
    if not name:
        raise SystemExit("worker name required")
    if action == "start":
        print(f"{name} pid={start(name, started_by='cli')}")
    elif action == "stop":
        if not force_unsafe:
            from . import safety_check
            chk = safety_check.positions_near_exit([name])
            if not chk.get("safe") or chk.get("unknown_state"):
                print(
                    f"Refusing to stop worker {name!r}: open positions within {chk.get('window_min', 60)}m of exit, "
                    "in-flight orders, or unknown DB state:",
                    file=sys.stderr,
                )
                print(json.dumps(chk, indent=2, default=str), file=sys.stderr)
                print("Pass --force-unsafe only with explicit operator approval.", file=sys.stderr)
                raise SystemExit(1)
        stopped = stop(name)
        if not stopped and alive(name) is not None:
            print(
                f"Worker {name!r} did not exit within grace period; SIGKILL refused to protect in-flight orders.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        print(f"{name} stopped={stopped}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Manage detached fly-trader worker processes")
    ap.add_argument("action", choices=["start", "stop", "status"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--force-unsafe", action="store_true", help="bypass 60-minute open-position safety check on stop")
    ns = ap.parse_args()
    worker_cli(ns.action, ns.name, force_unsafe=ns.force_unsafe)
