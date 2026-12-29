"""The signer's own records (SQLite): atomic reservations and signed-swap records for rate and daily caps."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from .policy import PolicyError

DDL = """
CREATE TABLE IF NOT EXISTS swaps (
    ts REAL NOT NULL,
    direction TEXT NOT NULL,
    in_mint TEXT,
    out_mint TEXT,
    in_amount INTEGER,
    sol_spent INTEGER,
    signature TEXT,
    status TEXT NOT NULL DEFAULT 'finalized',
    expires_at REAL
);
CREATE INDEX IF NOT EXISTS swaps_ts ON swaps(ts);
CREATE INDEX IF NOT EXISTS swaps_status ON swaps(status);
"""

BUSY_TIMEOUT_MS = 5000


class Ledger:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        self.db.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute(
                    "CREATE TABLE IF NOT EXISTS swaps ("
                    "ts REAL NOT NULL, direction TEXT NOT NULL, in_mint TEXT, out_mint TEXT, "
                    "in_amount INTEGER, sol_spent INTEGER, signature TEXT, "
                    "status TEXT NOT NULL DEFAULT 'finalized', expires_at REAL)"
                )
                cols = {row["name"] for row in self.db.execute("PRAGMA table_info(swaps)").fetchall()}
                if "status" not in cols:
                    self.db.execute("ALTER TABLE swaps ADD COLUMN status TEXT NOT NULL DEFAULT 'finalized'")
                if "expires_at" not in cols:
                    self.db.execute("ALTER TABLE swaps ADD COLUMN expires_at REAL")
                self.db.execute("CREATE INDEX IF NOT EXISTS swaps_ts ON swaps(ts)")
                self.db.execute("CREATE INDEX IF NOT EXISTS swaps_status ON swaps(status)")
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self.db.close()

    def _expire_stale(self, now: float, ttl_s: float) -> None:
        self.db.execute(
            "UPDATE swaps SET status = 'expired' "
            "WHERE status = 'reserved' "
            "AND ((expires_at IS NOT NULL AND expires_at <= ?) OR (expires_at IS NULL AND ts <= ?))",
            (now, now - ttl_s),
        )

    def reserve(
        self,
        kind: str,
        lamports: int,
        max_per_min: int,
        max_daily_lamports: int,
        ttl_s: float = 30.0,
        *,
        in_mint: str | None = None,
        out_mint: str | None = None,
        in_amount: int | None = None,
    ) -> int:
        """Atomically expire stale reservations, verify rate + daily caps including active reservations,
        and insert a ``'reserved'`` row under ``BEGIN IMMEDIATE``. Returns the reservation rowid."""
        if kind not in ("buy", "sell"):
            raise PolicyError(f"invalid swap kind {kind!r}")
        if not isinstance(lamports, int) or isinstance(lamports, bool) or lamports < 0:
            raise PolicyError("reservation lamports must be a non-negative integer")
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        now = time.time()
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self._expire_stale(now, ttl_s)
                n_min = int(self.db.execute(
                    "SELECT COUNT(*) FROM swaps WHERE ts >= ? AND status IN ('finalized', 'reserved')",
                    (now - 60.0,),
                ).fetchone()[0])
                if n_min >= max_per_min:
                    raise PolicyError("swap rate limit", code="cap")
                if kind == "buy":
                    spent_24h = int(self.db.execute(
                        "SELECT COALESCE(SUM(MAX(COALESCE(in_amount, 0), COALESCE(sol_spent, 0))), 0) "
                        "FROM swaps WHERE ts >= ? AND direction = 'buy' AND status IN ('finalized', 'reserved')",
                        (now - 86400.0,),
                    ).fetchone()[0])
                    if spent_24h + lamports > max_daily_lamports:
                        raise PolicyError("daily buy volume cap reached", code="cap")
                amt = lamports if in_amount is None else in_amount
                sol_res = lamports if kind == "buy" else 0
                cur = self.db.execute(
                    "INSERT INTO swaps (ts, direction, in_mint, out_mint, in_amount, sol_spent, signature, status, expires_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, NULL, 'reserved', ?)",
                    (now, kind, in_mint, out_mint, amt, sol_res, now + ttl_s),
                )
                res_id = int(cur.lastrowid)
                self.db.execute("COMMIT")
                return res_id
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def confirm_reservation(
        self,
        res_id: int,
        actual_buy_lamports: int | None,
        max_daily_lamports: int,
        extend_ttl_s: float = 15.0,
    ) -> None:
        """Verify ``res_id`` is still active (not expired) and re-check the 24h buy cap with simulated spend
        before signing, atomically extending its TTL briefly while signing completes."""
        now = time.time()
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self._expire_stale(now, 30.0)
                row = self.db.execute(
                    "SELECT direction, status FROM swaps WHERE rowid = ?",
                    (res_id,),
                ).fetchone()
                if row is None or row["status"] != "reserved":
                    raise PolicyError("swap reservation expired before signing", code="in_flight")
                if row["direction"] == "buy" and actual_buy_lamports is not None:
                    other_24h = int(self.db.execute(
                        "SELECT COALESCE(SUM(MAX(COALESCE(in_amount, 0), COALESCE(sol_spent, 0))), 0) "
                        "FROM swaps WHERE rowid != ? AND ts >= ? AND direction = 'buy' AND status IN ('finalized', 'reserved')",
                        (res_id, now - 86400.0),
                    ).fetchone()[0])
                    if other_24h + actual_buy_lamports > max_daily_lamports:
                        raise PolicyError("daily buy volume cap reached", code="cap")
                    self.db.execute(
                        "UPDATE swaps SET sol_spent = MAX(COALESCE(sol_spent, 0), ?), expires_at = ? WHERE rowid = ?",
                        (actual_buy_lamports, now + extend_ttl_s, res_id),
                    )
                else:
                    self.db.execute(
                        "UPDATE swaps SET expires_at = ? WHERE rowid = ?",
                        (now + extend_ttl_s, res_id),
                    )
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def finalize(self, res_id: int, sig: str, *, sol_spent: int | None = None) -> None:
        """Promote a ``'reserved'`` row to ``'finalized'`` with its signature after signing."""
        now = time.time()
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                if sol_spent is not None:
                    cur = self.db.execute(
                        "UPDATE swaps SET status = 'finalized', signature = ?, sol_spent = ?, expires_at = NULL, ts = ? "
                        "WHERE rowid = ? AND status = 'reserved'",
                        (sig, sol_spent, now, res_id),
                    )
                else:
                    cur = self.db.execute(
                        "UPDATE swaps SET status = 'finalized', signature = ?, expires_at = NULL, ts = ? "
                        "WHERE rowid = ? AND status = 'reserved'",
                        (sig, now, res_id),
                    )
                if cur.rowcount != 1:
                    raise RuntimeError(f"cannot finalize reservation {res_id}: row missing or not reserved")
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def abort(self, res_id: int) -> None:
        """Release an active ``'reserved'`` row on simulation/policy/signing failure."""
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute(
                    "UPDATE swaps SET status = 'aborted', expires_at = NULL WHERE rowid = ? AND status = 'reserved'",
                    (res_id,),
                )
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    # backward-compatible swaps helpers
    def swaps_since(self, since: float) -> list[sqlite3.Row]:
        with self._lock:
            return self.db.execute(
                "SELECT * FROM swaps WHERE ts >= ? AND status = 'finalized'",
                (since,),
            ).fetchall()

    def record_swap(self, direction: str, in_mint: str, out_mint: str, in_amount: int, sol_spent: int, signature: str) -> None:
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute(
                    "INSERT INTO swaps (ts, direction, in_mint, out_mint, in_amount, sol_spent, signature, status, expires_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'finalized', NULL)",
                    (time.time(), direction, in_mint, out_mint, in_amount, sol_spent, signature),
                )
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    record = record_swap
