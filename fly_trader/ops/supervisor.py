"""In-process supervisor: every worker is a thread inside the console process. Nothing is spawned.

The Supervisor is a process-wide singleton (get_supervisor()) owned by `fly-trader ui`, which
starts the autostart workers and then serves the console (fly_trader/ui/server.py) in the main
thread; the console's API reads and controls the same instance. Each worker runs its ordinary entry point with a stop event;
stopping sets the event and joins. Start/stop are recorded in `processes` (pid = this process,
cmd = ['thread', name]) and `events`, so the audit trail is unchanged.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import traceback
from datetime import datetime, timezone

from ..db.apilog import record_event
from ..db.connection import transaction
from ..logging_setup import scrub, setup, tail

log = logging.getLogger(__name__)


def _entry(name: str):
    if name == "discover":
        from ..ingest import discovery
        return discovery.run_forever
    if name == "runner":
        from ..agent import runner
        return runner.main
    if name == "train":                        # the training pipeline: selector, then the fly imitating it, every 7 days (train/pipeline.py)
        from ..train import pipeline
        return pipeline.main
    if name == "replay":
        from ..ingest import replay_pull
        return replay_pull.main
    if name == "pumpstream":
        from ..ingest import pumpstream
        return pumpstream.main
    if name == "rh_stream":                    # Robinhood Chain: the Pons / Uniswap v4 index, marks and minutes (rh/stream.py)
        from ..rh import stream as rh_stream
        return rh_stream.main
    if name == "ely_stream":                   # Elysium L2: Montra / Uniswap v4 index, marks and minutes (ely/__init__.py)
        from .. import ely
        return ely.run_stream
    if name == "hl_engine":                    # Hyperliquid v2.0 execution contract engine (hl/engine.py)
        from ..hl import engine as hl_engine
        return hl_engine.main
    if name == "hl_spot_stream":               # Hyperliquid Spot: universe sync, catchup & WS recorder (hl_spot/stream.py)
        from ..hl_spot import stream as hl_spot_stream
        return hl_spot_stream.main
    raise KeyError(name)


WORKERS = ("discover", "runner", "train", "replay", "pumpstream", "rh_stream", "ely_stream", "hl_engine", "hl_spot_stream")
REPLACE_WAIT_S = 20.0        # how long a new console waits for the one it replaces to finish winding down (its workers flush on stop)


class Supervisor:
    def __init__(self):
        self.lock = threading.Lock()
        self.threads: dict[str, threading.Thread] = {}
        self.stops: dict[str, threading.Event] = {}
        self.started_at: dict[str, datetime] = {}
        self.stopped_at: dict[str, datetime] = {}
        self.errors: dict[str, str] = {}
        self.row_ids: dict[str, int] = {}
        self.housekeeping_stop = threading.Event()
        self.housekeeping_thread: threading.Thread | None = None
        self.autostarted = False
        self.pid = os.getpid()
        from . import procs
        self.pgid = procs.proc_pgid(self.pid)
        self.create_time = procs.proc_create_time(self.pid)
        setup("console")
        # Read active thread rows in a short transaction and close the connection BEFORE any sleep.
        with transaction() as conn:
            rows = conn.execute(
                "SELECT id, pid, create_time FROM processes WHERE stopped_at IS NULL AND cmd[1] = 'thread'"
            ).fetchall()
        other_rows = [r for r in rows if int(r["pid"]) != self.pid]
        if other_rows:
            deadline = time.monotonic() + float(REPLACE_WAIT_S)
            while time.monotonic() < deadline:
                if not any(procs.pid_matches(int(r["pid"]), r.get("create_time")) for r in other_rows):
                    break
                time.sleep(0.5)
        stale_ids = [
            int(r["id"])
            for r in rows
            if int(r["pid"]) == self.pid or not procs.pid_matches(int(r["pid"]), r.get("create_time"))
        ]
        if stale_ids:
            # A row with our own pid is a previous console's too: this one has registered nothing yet. In a container
            # the console is always pid 1, so without this every restart refused to register its workers.
            with transaction() as conn:
                conn.execute(
                    "UPDATE processes SET stopped_at = now(), exit_code = -1 WHERE id = ANY(%s) AND stopped_at IS NULL",
                    (stale_ids,),
                )

    # ---- queries ----
    def alive(self, name: str) -> bool:
        t = self.threads.get(name)
        return bool(t and t.is_alive())

    def status(self) -> dict[str, dict]:
        out = {}
        for n in WORKERS:
            out[n] = {"alive": self.alive(n), "started_at": self.started_at.get(n), "stopped_at": self.stopped_at.get(n),
                      "error": self.errors.get(n), "stopping": bool(self.stops.get(n) and self.stops[n].is_set() and self.alive(n))}
        return out

    def external(self) -> dict[str, dict]:
        """Worker processes running OUTSIDE this app (from the CLI); the console refuses to double-run them."""
        from . import procs
        out = {}
        for n in WORKERS:
            a = procs.alive(n)
            if a and int(a["pid"]) != self.pid:
                out[n] = a
        return out

    # ---- control ----
    def start(self, name: str, started_by: str = "console") -> bool:
        if name not in WORKERS:
            raise KeyError(name)
        with self.lock:
            if self.alive(name):
                return False
            if name in self.external():
                raise RuntimeError(f"{name} is already running as an external process; stop it first")
            try:
                fn = _entry(name)                        # imports first: a broken import must not leave a registered row
            except Exception as e:
                raise RuntimeError(f"cannot load {name}: {type(e).__name__}: {scrub(str(e))[:200]}") from e
            try:
                with transaction() as conn:
                    row = conn.execute(
                        "INSERT INTO processes (name, pid, pgid, cmd, log_path, started_by, create_time) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                        (name, self.pid, self.pgid, ["thread", name], f"logs/{name}.log", started_by, self.create_time),
                    ).fetchone()
            except Exception as e:                       # e.g. processes_live_uniq: another console (or a stale row) owns this worker
                raise RuntimeError(f"cannot register {name}: {type(e).__name__}: {scrub(str(e))[:200]}") from e
            ev = threading.Event()
            t = threading.Thread(target=self._run, args=(name, fn, ev), name=name, daemon=True)
            self.row_ids[name] = int(row["id"]); self.stops[name] = ev; self.threads[name] = t
            try:
                t.start()
            except Exception as e:
                with transaction() as conn:
                    conn.execute("UPDATE processes SET stopped_at = now(), exit_code = -1 WHERE id = %s", (int(row["id"]),))
                raise RuntimeError(f"cannot start {name}: {type(e).__name__}: {e}") from e
            self.errors.pop(name, None)
            self.started_at[name] = datetime.now(timezone.utc)
            self.stopped_at.pop(name, None)
        record_event("info", "console", f"started {name} thread", {"pid": self.pid, "by": started_by})
        return True

    def _run(self, name: str, fn, ev: threading.Event) -> None:
        code = 0
        try:
            fn(stop_event=ev)
        except Exception as e:
            code = 1
            self.errors[name] = scrub(f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
            log.exception("%s thread crashed", name)
            record_event("error", "console", f"{name} thread crashed: {type(e).__name__}: {e}")
        finally:
            self.stopped_at[name] = datetime.now(timezone.utc)
            row_id = self.row_ids.get(name)
            if row_id is not None:
                last_err: Exception | None = None
                for attempt in range(3):
                    try:
                        with transaction() as conn:
                            conn.execute(
                                "UPDATE processes SET stopped_at = now(), exit_code = %s WHERE id = %s AND stopped_at IS NULL",
                                (code, row_id),
                            )
                        last_err = None
                        break
                    except Exception as db_err:
                        last_err = db_err
                        log.warning(
                            "%s thread: failed to mark processes row %s stopped (attempt %d/3): %s: %s",
                            name, row_id, attempt + 1, type(db_err).__name__, scrub(str(db_err))[:200],
                        )
                        if attempt < 2:
                            time.sleep(0.5 * (attempt + 1))
                if last_err is not None:
                    log.error(
                        "%s thread: giving up marking processes row %s stopped after 3 attempts: %s: %s",
                        name, row_id, type(last_err).__name__, scrub(str(last_err))[:200],
                    )

    def request_stop(self, name: str, by: str = "console") -> bool:
        """Ask a worker to stop without waiting (the console's buttons); the audit row is written here."""
        ev = self.stops.get(name)
        if ev is None or not self.alive(name):
            return False
        ev.set()
        record_event("info", "console", f"stop requested for {name} thread", {"pid": self.pid, "by": by})
        return True

    def stop(self, name: str, grace_s: float = 90.0) -> bool:
        t = self.threads.get(name)
        ev = self.stops.get(name)
        if not t or not t.is_alive() or ev is None:
            return False
        ev.set()
        t.join(grace_s)
        still = t.is_alive()
        record_event("info", "console", f"stop requested for {name}" + (" (still finishing)" if still else " (stopped)"))
        return not still

    def stop_all(self, grace_s: float = 120.0) -> None:
        deadline = time.monotonic() + max(0.0, float(grace_s))
        hs = getattr(self, "housekeeping_stop", None)
        if hs is not None:
            hs.set()
        for n in WORKERS:
            if self.alive(n):
                self.stops[n].set()
        for n in WORKERS:
            t = self.threads.get(n)
            if t and t.is_alive():
                t.join(max(0.0, deadline - time.monotonic()))
        ht = getattr(self, "housekeeping_thread", None)
        if ht and ht.is_alive():
            ht.join(min(20.0, max(0.0, deadline - time.monotonic())))

    def _start_housekeeping(self, *, train_active: bool) -> None:
        from . import housekeeping
        if self.housekeeping_thread and self.housekeeping_thread.is_alive():
            return
        self.housekeeping_stop.clear()
        self.housekeeping_thread = housekeeping.start_background(self.housekeeping_stop, train_active=train_active)

    def autostart(self) -> list[str]:
        self.autostarted = True          # process-level: the console runs autostart once, not once per browser tab
        with transaction() as conn:
            r = conn.execute("SELECT value FROM ui_settings WHERE key = 'autostart'").fetchone()
        if not r:
            return []
        import json
        val = r["value"] if isinstance(r["value"], dict) else json.loads(r["value"] or "{}")
        started = []
        from .. import config
        if "rh_stream" not in val and config.RH_ENABLED:
            val["rh_stream"] = True          # an install whose autostart predates Robinhood Chain starts its feed with the others
        if "ely_stream" not in val and config.ELY_ENABLED:
            val["ely_stream"] = True         # an install whose autostart predates Elysium starts its feed with the others
        if "hl_engine" not in val and config.HL_ENABLED:
            val["hl_engine"] = True          # Hyperliquid v2.0 unified engine starts when HL_ENABLED=1
        if "hl_spot_stream" not in val and config.HL_SPOT_ENABLED:
            val["hl_spot_stream"] = True     # Hyperliquid Spot feed starts when HL_SPOT_ENABLED=1
        for n in WORKERS:
            if val.get(n) and not self.alive(n):
                try:
                    if self.start(n, started_by="autostart"):
                        started.append(n)
                except Exception as e:
                    log.warning("autostart %s: %s", n, scrub(str(e)))
        try:
            train_active = self.alive("train") or ("train" in self.external())
            self._start_housekeeping(train_active=train_active)
        except Exception as e:
            log.warning("startup housekeeping launch failed: %s", scrub(str(e)))
        return started

    def log_tail(self, name: str, n: int = 60) -> str:
        return tail(name, n)


_SUP: Supervisor | None = None
_SUP_LOCK = threading.Lock()


def get_supervisor() -> Supervisor:
    global _SUP
    with _SUP_LOCK:
        if _SUP is None:
            _SUP = Supervisor()
        return _SUP


def run_console(port: int = 8501, host: str | None = None, observe: bool = False) -> None:
    """`fly-trader ui`: start autostart workers in THIS process, then serve the console in the main thread
    (fly_trader/ui/server.py); every worker is stopped when it exits."""
    from ..ui.server import run
    run(port=port, host=host, observe=observe)
