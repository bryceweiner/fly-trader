"""Non-blocking startup housekeeping run once when the console boots (``ops/supervisor.Supervisor.autostart``).

On every restart, checks whether any enabled chain needs an automatic ``fly-replay`` (missing verdict on current
definitions or queued re-bootstrap) and runs it safely in the background via the canonical ``train/pipeline.py``
helpers — without delaying console boot or HTTP healthchecks:

- If the ``train`` worker is running (in-console or external), delegates to it (``pipeline._main_loop`` checks
  ``replay_due_chains`` on its first tick).
- Otherwise acquires the Postgres ``TRAIN_LOCK_KEY`` advisory lock (non-blocking) and calls
  ``pipeline.run_pending_replays``, which enforces corpus readiness, external-PID exclusion, cgroup RAM limits,
  and zero open live money positions / in-flight live orders (``ops/doctor.live_money_status``, fail-closed).

Records the outcome in ``ui_settings['startup_housekeeping']`` for observability.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone

from .. import config
from ..db.apilog import record_event
from ..db.connection import transaction

log = logging.getLogger(__name__)
KEY = "startup_housekeeping"


def _save_status(payload: dict) -> dict:
    with transaction() as conn:
        conn.execute(
            "INSERT INTO ui_settings (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (KEY, json.dumps(payload, default=str)),
        )
    return payload


def run_startup(stop_event: threading.Event | None = None, *, train_active: bool = False) -> dict:
    """Run startup housekeeping checks once; safe to execute in a daemon thread."""
    from ..train import pipeline
    from . import doctor

    out: dict = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok",
        "auto_fly_replay": bool(config.AUTO_FLY_REPLAY),
        "train_active": bool(train_active),
        "pending_replays": [],
        "live_flat": None,
        "live_reason": None,
        "result": None,
        "error": None,
    }
    lock_conn = None
    try:
        if stop_event is not None and stop_event.is_set():
            out["status"] = "stopped"
            return out
        live = doctor.live_money_status()
        out["live_flat"] = bool(live.get("flat"))
        out["live_reason"] = str(live.get("reason") or "")
        if not config.AUTO_FLY_REPLAY:
            out["status"] = "disabled"
            return _save_status(out)
        pending = pipeline.replay_due_chains(pipeline.state())
        out["pending_replays"] = pending
        if not pending:
            out["status"] = "up_to_date"
            return _save_status(out)
        if train_active:
            out["status"] = "delegated_to_trainer"
            log.info("startup housekeeping: pending fly-replay %s delegated to running train worker", pending)
            return _save_status(out)
        if not out["live_flat"]:
            out["status"] = "deferred_live_open"
            msg = f"startup fly-replay deferred for {', '.join(pending)}: {out['live_reason']}"
            log.info("%s", msg)
            record_event("info", "housekeeping", msg, {"pending": pending})
            _save_status(out)
            # Still mirror per-chain waiting reason into training_pipeline without spawning a subprocess.
            for c in pending:
                pipeline._save_replay_map(
                    c,
                    waiting=f"waiting for no open live money positions before {c} fly-replay ({out['live_reason']})",
                    retry_s=pipeline.REPLAY_WAIT_S,
                )
            return out
        try:
            lock_conn = pipeline.acquire_train_lock()
        except RuntimeError:
            out["status"] = "delegated_to_trainer"
            log.info("startup housekeeping: train lock held by another worker; skipping duplicate replay")
            return _save_status(out)
        out["status"] = "running_replays"
        _save_status(out)
        res = pipeline.run_pending_replays(pending, stop_event=stop_event)
        out["result"] = res
        chains_res = (res or {}).get("chains") or {}
        if res.get("stopped"):
            out["status"] = "stopped"
        elif any(v.get("error") for v in chains_res.values()):
            out["status"] = "error"
        elif any(v.get("deferred") for v in chains_res.values()):
            out["status"] = "deferred"
        else:
            out["status"] = "done"
        return _save_status(out)
    except Exception as e:
        out["status"] = "error"
        out["error"] = f"{type(e).__name__}: {e}"[:300]
        log.warning("startup housekeeping failed: %s", out["error"])
        try:
            record_event("warning", "housekeeping", f"startup housekeeping failed: {out['error']}")
            _save_status(out)
        except Exception:
            pass
        return out
    finally:
        if lock_conn is not None:
            try:
                lock_conn.close()
            except Exception:
                pass


def start_background(stop_event: threading.Event, *, train_active: bool = False) -> threading.Thread:
    """Launch ``run_startup`` on a daemon thread so the console binds and answers healthchecks immediately."""
    t = threading.Thread(
        target=run_startup,
        kwargs={"stop_event": stop_event, "train_active": train_active},
        name="housekeeping",
        daemon=True,
    )
    t.start()
    return t
