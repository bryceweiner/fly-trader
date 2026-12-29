"""The `runner` worker: the selector session (``agent/selector_session.py``) trading the paper book every minute on
the market feed. One runner per database (a Postgres advisory lock). ``LIVE_ENABLED=1`` passes the signing guard first."""
from __future__ import annotations

import logging
import threading

import psycopg
from psycopg.rows import dict_row

from .. import config
from ..db import connection as db_connection
from ..db.apilog import record_event
from ..logging_setup import setup

log = logging.getLogger(__name__)


RUNNER_LOCK_KEY = 0x666C795F72756E  # "fly_run": one runner per database, held for the runner's lifetime
RUNNER_LOCK_KEEPALIVES = dict(keepalives=1, keepalives_idle=10, keepalives_interval=5, keepalives_count=3)
_LOCK_TLS = threading.local()


class RunnerLockLost(RuntimeError):
    """Raised when the runner no longer owns its Postgres advisory lock and must abort cleanly."""


def _connect_lock(url: str | None = None) -> psycopg.Connection:
    """Open a dedicated autocommit connection with TCP keepalives enabled for the runner advisory lock."""
    target = url or db_connection.database_url()
    db_connection._refuse_production_under_pytest(target)
    opts = f"-c timezone=UTC -c statement_timeout={int(db_connection.DEFAULT_STATEMENT_TIMEOUT_MS)}"
    return psycopg.connect(
        target,
        autocommit=True,
        row_factory=dict_row,
        options=opts,
        connect_timeout=3,
        **RUNNER_LOCK_KEEPALIVES,
    )


def verify_runner_lock(conn) -> bool:
    """Verify via ``pg_locks`` that ``conn``'s Postgres backend currently holds ``RUNNER_LOCK_KEY``."""
    if conn is None or conn.closed:
        return False
    hi = (RUNNER_LOCK_KEY >> 32) & 0xFFFFFFFF
    lo = RUNNER_LOCK_KEY & 0xFFFFFFFF
    row = conn.execute(
        "SELECT 1 AS held FROM pg_locks "
        "WHERE locktype = 'advisory' AND granted AND objsubid = 1 "
        "  AND pid = pg_backend_pid() "
        "  AND classid = %s::oid AND objid = %s::oid "
        "  AND database = (SELECT oid FROM pg_database WHERE datname = current_database())",
        (hi, lo),
    ).fetchone()
    return row is not None


def acquire_runner_lock(url: str | None = None):
    """Session advisory lock on a dedicated autocommit connection with TCP keepalives; closing the connection
    releases it. Raises ``RunnerLockLost`` (a ``RuntimeError`` subclass) when another runner already holds it."""
    conn = _connect_lock(url)
    try:
        ok = conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (RUNNER_LOCK_KEY,)).fetchone()["ok"]
    except Exception:
        conn.close()
        raise
    if not ok:
        conn.close()
        raise RunnerLockLost("another runner holds the runner lock; refusing to start a second one")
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
    lock_mu = threading.Lock()

    def check_lock() -> None:
        with lock_mu:
            conn = holder[0]
            try:
                if conn is not None and not conn.closed:
                    if verify_runner_lock(conn):
                        return
                    try:
                        conn.close()
                    except Exception:
                        log.debug("runner lock connection close failed after lock loss", exc_info=True)
                    holder[0] = None
                    raise RunnerLockLost("runner lock lost: session no longer holds Postgres advisory lock")
            except (psycopg.OperationalError, psycopg.InterfaceError):
                try:
                    if conn is not None:
                        conn.close()
                except Exception:
                    log.debug("runner lock connection close failed after DB error", exc_info=True)
                holder[0] = None
            holder[0] = acquire_runner_lock()

    _LOCK_TLS.check_lock = check_lock
    try:
        _main(stop_event)
    finally:
        _LOCK_TLS.check_lock = None
        try:
            if holder[0] is not None:
                holder[0].close()
        except Exception:
            log.debug("runner lock connection close failed at shutdown", exc_info=True)


def _main(stop_event=None) -> None:
    live = bool(
        config.LIVE_ENABLED
        or (config.RH_ENABLED and config.RH_LIVE_ENABLED)
        or (config.RH_ENABLED and config.RH_SPOT_ENABLED and config.RH_SPOT_LIVE_ENABLED)
        or (config.ELY_ENABLED and config.ELY_LIVE_ENABLED)
    )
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
