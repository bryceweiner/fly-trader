"""Canonical 60-minute open-position restart-safety check (AGENTS.md).

Shared across `ops/doctor.py`, `ui/api/processes.py`, and `tools/restart_console.sh`.
Fails closed whenever:
- any scoped live open position is within ``window_min`` minutes of scheduled exit (incl. overdue),
- any scoped live open position has a missing or unparseable exit timestamp/hold duration,
- any scoped live order/intent/tx is in flight (including ``'execute_error'`` and stuck older rows), or
- the database state cannot be verified.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from datetime import datetime, timezone

from .. import config, markets

_NUMERIC_TEXT_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?\Z")

# Worker -> chain(s) / scopes whose open positions and in-flight orders depend on that worker.
WORKER_CHAINS: dict[str, set[str]] = {
    "runner": {"sol", "rh", "ely", "kalshi"},
    "pumpstream": {"sol"},
    "rh_stream": {"rh"},
    "ely_stream": {"ely"},
    "hl_engine": {"hl"},
    "hl_spot_stream": {"hl_spot"},
    "kalshi_runner": {"kalshi"},
    "kalshi_stream": {"kalshi"},
    "vault": {"sol", "rh"},
}

# Non-trading auxiliary workers whose restart does not interrupt any exit watcher.
NON_TRADING_WORKERS: frozenset[str] = frozenset({"train", "mature", "signal_stream", "perp_runner"})


def _table_exists(conn, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = %s",
        (table,),
    ).fetchone()
    return row is not None


def _row_to_dict(cur, row) -> dict:
    if isinstance(row, dict):
        return row
    cols = [d[0] for d in (cur.description or ())]
    return dict(zip(cols, row))


def _parse_ts(val) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, str):
        try:
            val = datetime.fromisoformat(val.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(val, datetime):
        return None
    if val.tzinfo is None:
        val = val.replace(tzinfo=timezone.utc)
    return val


def is_trading_worker(name: str) -> bool:
    """Whether ``name`` manages live/paper exits and must pass restart-safety checks."""
    if name in NON_TRADING_WORKERS:
        return False
    return True


def scoped_chains(workers: Sequence[str] | None) -> set[str] | None:
    """Return the set of chains impacted by restarting ``workers``, or ``None`` for all workers."""
    if workers is None:
        return None
    chains: set[str] = set()
    for w in workers:
        if w in NON_TRADING_WORKERS:
            continue
        if w in WORKER_CHAINS:
            chains.update(WORKER_CHAINS[w])
        else:
            # Unknown worker name: fail closed and check every chain.
            return None
    return chains


def positions_near_exit(workers: Sequence[str] | None = None, within_min: int = 60,
                        now: datetime | None = None, conn=None) -> dict:
    """Inspect open positions and in-flight orders for ``workers`` (``None`` = all workers)."""
    from .doctor import scrub_secrets

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    window_min = int(within_min)
    chains = scoped_chains(workers)
    live_books = {b for m in markets.MARKETS.values() for b in m.all_live_books} | {"live_hl_v2", "live_rh_spot", "live_hl_spot"}

    out = {
        "safe": False,
        "all_safe": False,
        "unknown_state": False,
        "window_min": window_min,
        "workers": list(workers) if workers is not None else ["*"],
        "checked_at": ref_now.isoformat(timespec="seconds"),
        "unsafe_live": [],
        "paper_within_window": [],
        "in_flight": [],
        "safe_live_open": 0,
        "safe_paper_open": 0,
        "error": None,
    }

    if chains is not None and not chains:
        out["safe"] = True
        out["all_safe"] = True
        return out

    def _want_chain(c: str) -> bool:
        return chains is None or c in chains

    def _run_on(c) -> None:
        if _table_exists(c, "positions"):
            has_decisions = _table_exists(c, "decisions")
            if has_decisions:
                sql = (
                    "SELECT p.id, p.book, p.mint, p.opened_at, COALESCE(d.ts, p.opened_at) AS exit_anchor, "
                    "p.hold_s, d.detail->>'hold_s' AS decision_hold_s "
                    "FROM positions p LEFT JOIN decisions d ON d.id = p.entry_decision_id "
                    "WHERE p.status = 'open'"
                )
            else:
                sql = (
                    "SELECT p.id, p.book, p.mint, p.opened_at, p.opened_at AS exit_anchor, "
                    "p.hold_s, NULL::text AS decision_hold_s FROM positions p WHERE p.status = 'open'"
                )
            cur = c.execute(sql)
            for raw in cur.fetchall():
                r = _row_to_dict(cur, raw)
                book = str(r.get("book") or "")
                ch = markets.for_book(book).chain
                if not _want_chain(ch):
                    continue
                is_live = book in live_books
                hold_raw = r.get("hold_s")
                if hold_raw is None:
                    d_hs = r.get("decision_hold_s")
                    if isinstance(d_hs, str) and _NUMERIC_TEXT_RE.fullmatch(d_hs.strip()):
                        hold_raw = float(d_hs.strip())
                anchor = _parse_ts(r.get("exit_anchor")) or _parse_ts(r.get("opened_at"))
                rec = {
                    "table": "positions",
                    "id": r.get("id"),
                    "book": book,
                    "chain": ch,
                    "asset": r.get("mint"),
                    "is_live": is_live,
                }
                hold_val = None
                if hold_raw is not None:
                    try:
                        hv = float(hold_raw)
                        if math.isfinite(hv) and hv > 0:
                            hold_val = hv
                    except (TypeError, ValueError):
                        pass
                if anchor is None or hold_val is None:
                    rec["reason"] = "unknown_exit_time"
                    rec["minutes_to_exit"] = None
                    (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                else:
                    min_left = (anchor.timestamp() + hold_val - ref_now.timestamp()) / 60.0
                    rec["minutes_to_exit"] = round(min_left, 1)
                    if min_left <= window_min:
                        rec["reason"] = "overdue" if min_left <= 0 else "exit_within_window"
                        (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                    elif is_live:
                        out["safe_live_open"] += 1
                    else:
                        out["safe_paper_open"] += 1

        if _want_chain("hl") and _table_exists(c, "hl_positions"):
            cur = c.execute("SELECT id, book, asset, opened_at, due_at FROM hl_positions WHERE status = 'open'")
            for raw in cur.fetchall():
                r = _row_to_dict(cur, raw)
                book = str(r.get("book") or "")
                is_live = book in live_books
                due_at = _parse_ts(r.get("due_at"))
                rec = {
                    "table": "hl_positions",
                    "id": r.get("id"),
                    "book": book,
                    "chain": "hl",
                    "asset": r.get("asset"),
                    "is_live": is_live,
                }
                if due_at is None:
                    rec["reason"] = "unknown_exit_time"
                    rec["minutes_to_exit"] = None
                    (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                else:
                    min_left = (due_at.timestamp() - ref_now.timestamp()) / 60.0
                    rec["minutes_to_exit"] = round(min_left, 1)
                    if min_left <= window_min:
                        rec["reason"] = "overdue" if min_left <= 0 else "exit_within_window"
                        (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                    elif is_live:
                        out["safe_live_open"] += 1
                    else:
                        out["safe_paper_open"] += 1

        if _want_chain("kalshi") and _table_exists(c, "kalshi_positions"):
            if _table_exists(c, "kalshi_markets"):
                sql = (
                    "SELECT kp.id, kp.book, kp.ticker, "
                    "COALESCE(km.expected_expiration_time, km.close_time) AS close_time "
                    "FROM kalshi_positions kp LEFT JOIN kalshi_markets km ON km.ticker = kp.ticker "
                    "WHERE kp.status = 'open'"
                )
            else:
                sql = "SELECT id, book, ticker, NULL::timestamptz AS close_time FROM kalshi_positions WHERE status = 'open'"
            cur = c.execute(sql)
            for raw in cur.fetchall():
                r = _row_to_dict(cur, raw)
                book = str(r.get("book") or "")
                is_live = book.startswith("live")
                ct = _parse_ts(r.get("close_time"))
                rec = {
                    "table": "kalshi_positions",
                    "id": r.get("id"),
                    "book": book,
                    "chain": "kalshi",
                    "asset": r.get("ticker"),
                    "is_live": is_live,
                }
                if ct is None:
                    rec["reason"] = "unknown_exit_time"
                    rec["minutes_to_exit"] = None
                    (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                else:
                    min_left = (ct.timestamp() - ref_now.timestamp()) / 60.0
                    rec["minutes_to_exit"] = round(min_left, 1)
                    if min_left <= window_min:
                        rec["reason"] = "overdue" if min_left <= 0 else "exit_within_window"
                        (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                    elif is_live:
                        out["safe_live_open"] += 1
                    else:
                        out["safe_paper_open"] += 1

        if _want_chain("hl_spot") and _table_exists(c, "hl_spot_positions"):
            cur = c.execute("SELECT id, book, pair, opened_at, hold_s, detail FROM hl_spot_positions WHERE status = 'open'")
            for raw in cur.fetchall():
                r = _row_to_dict(cur, raw)
                book = str(r.get("book") or "")
                is_live = book in live_books or book.startswith("live")
                hold_raw = r.get("hold_s")
                if hold_raw is None:
                    det = r.get("detail")
                    if isinstance(det, str) and det:
                        try:
                            det = json.loads(det)
                        except ValueError:
                            det = {}
                    if isinstance(det, dict):
                        hold_raw = det.get("hold_s")
                anchor = _parse_ts(r.get("opened_at"))
                rec = {
                    "table": "hl_spot_positions",
                    "id": r.get("id"),
                    "book": book,
                    "chain": "hl_spot",
                    "asset": r.get("pair"),
                    "is_live": is_live,
                }
                hold_val = None
                if hold_raw is not None:
                    try:
                        hv = float(hold_raw)
                        if math.isfinite(hv) and hv > 0:
                            hold_val = hv
                    except (TypeError, ValueError):
                        pass
                if anchor is None or hold_val is None:
                    rec["reason"] = "unknown_exit_time"
                    rec["minutes_to_exit"] = None
                    (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                else:
                    min_left = (anchor.timestamp() + hold_val - ref_now.timestamp()) / 60.0
                    rec["minutes_to_exit"] = round(min_left, 1)
                    if min_left <= window_min:
                        rec["reason"] = "overdue" if min_left <= 0 else "exit_within_window"
                        (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                    elif is_live:
                        out["safe_live_open"] += 1
                    else:
                        out["safe_paper_open"] += 1

        # In-flight queries: include all canonical pre-broadcast WAL / confirming / unknown / execute_error states
        # and do NOT drop orders older than 10 minutes.
        sol_inflight_sql = ", ".join(f"'{s}'" for s in markets.SOL_INFLIGHT_ORDER_STATUSES)
        inflight_queries = [
            ("sol", "orders",
             f"SELECT count(*) AS n FROM orders WHERE book = 'live' AND status IN ({sol_inflight_sql})",
             "sol_live_orders"),
            ("sol", "wallet_events",
             "SELECT count(*) AS n FROM wallet_events WHERE kind = 'withdrawal_pending'",
             "sol_pending_withdrawals"),
            ("sol", "ata_closes",
             "SELECT count(*) AS n FROM ata_closes WHERE status IN ('pending', 'submitted')",
             "sol_pending_ata_closes"),
            ("rh", "rh_intents",
             "SELECT count(*) AS n FROM rh_intents WHERE state NOT IN ('done', 'failed', 'aborted')",
             "rh_open_intents"),
            ("rh", "rh_txs",
             "SELECT count(*) AS n FROM rh_txs WHERE status IN ('signed', 'sent', 'broadcast_unknown') AND applied_at IS NULL",
             "rh_pending_txs"),
            ("rh", "rh_spot_intents",
             "SELECT count(*) AS n FROM rh_spot_intents WHERE state NOT IN ('done', 'failed', 'aborted')",
             "rh_spot_open_intents"),
            ("rh", "rh_spot_txs",
             "SELECT count(*) AS n FROM rh_spot_txs WHERE status IN ('signed', 'sent', 'broadcast_unknown') AND applied_at IS NULL",
             "rh_spot_pending_txs"),
            ("ely", "ely_intents",
             "SELECT count(*) AS n FROM ely_intents WHERE state NOT IN ('done', 'failed', 'aborted')",
             "ely_open_intents"),
            ("ely", "ely_txs",
             "SELECT count(*) AS n FROM ely_txs WHERE status IN ('signed', 'sent', 'broadcast_unknown') AND applied_at IS NULL",
             "ely_pending_txs"),
            ("hl", "hl_order_intents",
             "SELECT count(*) AS n FROM hl_order_intents WHERE book LIKE 'live%' AND state IN ('pending', 'sent', 'acked', 'partial', 'unknown')",
             "hl_open_intents"),
            ("kalshi", "kalshi_orders",
             "SELECT count(*) AS n FROM kalshi_orders WHERE book LIKE 'live%' AND status IN ('submitting', 'timeout', 'submitted', 'resting')",
             "kalshi_live_orders"),
        ]
        for ch, tbl, sql, label in inflight_queries:
            if not _want_chain(ch) or not _table_exists(c, tbl):
                continue
            cur = c.execute(sql)
            r = _row_to_dict(cur, cur.fetchone())
            n = int(r.get("n") or 0)
            if n > 0:
                out["in_flight"].append({"kind": label, "chain": ch, "table": tbl, "count": n})

    try:
        if conn is not None:
            _run_on(conn)
        else:
            from ..db.connection import transaction
            with transaction() as c:
                _run_on(c)
    except Exception as e:
        out["unknown_state"] = True
        out["error"] = f"{type(e).__name__}: {scrub_secrets(str(e))[:200]}"
        return out

    out["safe"] = not out["unsafe_live"] and not out["in_flight"]
    out["all_safe"] = out["safe"] and not out["paper_within_window"]
    return out
