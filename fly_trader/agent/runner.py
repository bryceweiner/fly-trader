"""The `runner` worker: the selector session (``agent/selector_session.py``) trading the paper book every minute on
the market feed. One runner per database (a Postgres advisory lock). ``LIVE_ENABLED=1`` passes the signing guard first."""
from __future__ import annotations

import logging
import threading

import psycopg

from .. import config
from ..db.apilog import record_event
from ..db.connection import connect
from ..logging_setup import setup

log = logging.getLogger(__name__)


RUNNER_LOCK_KEY = 0x666C795F72756E  # "fly_run": one runner per database, held for the runner's lifetime
_LOCK_TLS = threading.local()


def acquire_runner_lock():
    """Session advisory lock on a dedicated autocommit connection; closing the connection releases it.
    Raises RuntimeError when another runner (process or console thread) already holds it."""
    conn = connect(autocommit=True)
    try:
        ok = conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (RUNNER_LOCK_KEY,)).fetchone()["ok"]
    except Exception:
        conn.close()
        raise
    if not ok:
        conn.close()
        raise RuntimeError("another runner holds the runner lock; refusing to start a second one")
    return conn


def main(stop_event=None) -> None:
    setup("runner")
    try:
        lock_conn = acquire_runner_lock()
    except RuntimeError as e:
        log.error("%s", e)
        record_event("error", "runner", str(e))
        raise
    holder = [lock_conn]

    def check_lock() -> None:
        conn = holder[0]
        try:
            if not conn.closed:
                conn.execute("SELECT 1")
                return
        except (psycopg.OperationalError, psycopg.InterfaceError):
            try:
                conn.close()
            except Exception:
                pass
        holder[0] = acquire_runner_lock()

    _LOCK_TLS.check_lock = check_lock
    try:
        _main(stop_event)
    finally:
        _LOCK_TLS.check_lock = None
        try:
            holder[0].close()
        except Exception:
            pass


def _main(stop_event=None) -> None:
    live = bool(config.LIVE_ENABLED or (config.RH_ENABLED and config.RH_LIVE_ENABLED) or (config.ELY_ENABLED and config.ELY_LIVE_ENABLED))
    if config.LIVE_ENABLED:
        from ..chain.cluster_guard import SigningRefused, assert_signing_allowed
        try:
            assert_signing_allowed()
        except SigningRefused as e:
            if config.SOLANA_CLUSTER != "mainnet-beta":
                raise                                                   # a wrong cluster is a configuration error, never a wait
            log.info("Solana live waiting on wallet/prerequisites (%s) -- trading paper until configured and funded", e)
            record_event("info", "runner", "Solana live waiting on wallet/prerequisites: holding in paper", {"why": str(e)})
    if config.RESET_ON_START:                      # a fresh runner never carries over a previous run's books or stats
        from ..ops.reset import reset_training_state
        reset_training_state(reason="runner start")
    from . import minute_engine
    record_event("info", "runner", "runner started", {"live": live})
    minute_engine.main(stop_event=stop_event, live=live, check_lock=getattr(_LOCK_TLS, "check_lock", None))
