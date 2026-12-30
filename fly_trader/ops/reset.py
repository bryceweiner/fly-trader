"""Reset the training state so a fresh runner never carries over a bad run — without touching the race or the fly.

``reset_training_state`` (every runner start, ``RESET_ON_START``) wipes, after archiving them as CSV under
data/pg_archive/reset_<ts>/, what belongs to no book that must persist: positions/orders/fills and wealth marks of any
book but the live book, the race books and a paper test's (``PRESERVED_BOOKS``), decisions and beats of runs that are not the race
sessions' (``RACE_RUN_KINDS``), those runs, and brain snapshots that are not models (``MODEL_KINDS``). NEVER touched:
the race books (paper_selector, paper_fly) and the live book with their runs, beats and decisions; the plastic fly's
tables (fly_*) and state file; the circuit (kill switch, trip, failure count, peak wealth — only rails.reset_circuit
re-arms it); wallet events, tokens, pools, market data, API logs, events, other ui_settings.

``reset_fly`` is the explicit console action: the plastic fly starts again from its bootstrap (its book, its learned
KC→MBON changes, scored minutes, calibrations, rollbacks, snapshots and its recorded network activity are archived and
cleared; the bootstrap is kept). ``reset_training_state`` never touches the activity files either.

``reset_paper_books`` zeroes the paper race books' stats when live money arrives (`fly-trader reset-paper`): their
trades, fills, decisions, wealth marks and halts are archived and cleared so they start again from the wallet's funds
(CAPITAL_SOL / RH_CAPITAL_ETH) — what the fly has learned, its race clock (in its state file), the live books and every
other book are kept.
``reset_training_stats`` is the training-side counterpart, run at the start of every training run: the previous runs'
walk-forward / iteration events and the console's training status are archived and cleared (models are kept).
"""
from __future__ import annotations

import json
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .. import config, markets
from ..db.apilog import record_event
from ..db.connection import transaction

log = logging.getLogger(__name__)

_MARKET_BOOKS = tuple(b for m in markets.MARKETS.values() for b in m.all_books)
PRESERVED_BOOKS = (*_MARKET_BOOKS, "paper_rising", "paper_kalshi_taker", "paper_kalshi_maker", "live_kalshi_taker", "live_kalshi_maker")
_MEME_RACE_KINDS = tuple(k for m in markets.MARKETS.values() for k in (("selector", "fly") if m.chain == "sol" else (f"selector_{m.chain}", f"fly_{m.chain}")))
RACE_RUN_KINDS = (*_MEME_RACE_KINDS, "rising", "kalshi_fly", "rh_mr")
MODEL_KINDS = ("selector", "fly_selector", "fly_plastic", "kalshi_selector", "kalshi_fly_selector", "kalshi_fly_plastic",
               "hl_fly_selector", "hl_fly_plastic", "hl_spot_mr_1h", "rh_mr_1h")
FLY_BOOK, FLY_RUN_KIND = "paper_fly", "fly"
FLY_BOOKS = tuple(m.fly_book for m in markets.MARKETS.values())
FLY_RUN_KINDS = tuple("fly" if m.chain == "sol" else f"fly_{m.chain}" for m in markets.MARKETS.values())
SELECTOR_STATUS_KEYS = tuple(m.selector_status_key for m in markets.MARKETS.values())
FLY_STATUS_KEYS = tuple(m.fly_status_key for m in markets.MARKETS.values())
FLY_TABLES = ["fly_scored", "fly_calibrations", "fly_updates", "fly_rollbacks"]
BOOK_TABLES = ["positions", "orders", "fills"]
TRAINING_EVENTS = {"selector": "(source = 'selector' AND (message LIKE 'walk-forward%' OR message LIKE 'selector saved%'))",   # per regimen: a fly
                   "fly_selector": "source = 'fly_selector'",                                                # run keeps the selector's
                   "kalshi_selector": "(source = 'kalshi_selector' AND (message LIKE 'walk-forward%' OR message LIKE 'selector saved%'))",
                   "kalshi_fly_selector": "source = 'kalshi_fly_selector'",
                   "hl_fly_selector": "source = 'hl_fly_selector'"}


def _archive_dir(prefix: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return config.PG_ARCHIVE_DIR / f"{prefix}_{ts}_{uuid.uuid4().hex[:8]}"


def _sql_list(xs) -> str:
    return "(" + ",".join(f"'{x}'" for x in xs) + ")"


_LIVE_BOOKS = _sql_list(b for m in markets.MARKETS.values() for b in m.all_live_books)
_BOOKS, _KINDS, _RACE = _sql_list(PRESERVED_BOOKS), _sql_list(MODEL_KINDS), _sql_list(RACE_RUN_KINDS)
_RACE_RUNS = f"SELECT run_id FROM runs WHERE kind IN {_RACE}"
_KEPT_BEATS = f"SELECT beat_id FROM wealth_marks WHERE (book IN {_BOOKS} OR book LIKE 'live%') AND beat_id IS NOT NULL"
_KEPT_DECISIONS = (f"SELECT decision_id FROM orders WHERE (book IN {_BOOKS} OR book LIKE 'live%') AND decision_id IS NOT NULL "
                   f"UNION SELECT entry_decision_id FROM positions WHERE (book IN {_BOOKS} OR book LIKE 'live%') AND entry_decision_id IS NOT NULL "
                   f"UNION SELECT exit_decision_id FROM positions WHERE (book IN {_BOOKS} OR book LIKE 'live%') AND exit_decision_id IS NOT NULL "
                   f"UNION SELECT id FROM decisions WHERE run_id IN ({_RACE_RUNS})")
_LIVE_DECISIONS = (f"SELECT decision_id FROM orders WHERE (book IN {_LIVE_BOOKS} OR book LIKE 'live%') AND decision_id IS NOT NULL "
                   f"UNION SELECT entry_decision_id FROM positions WHERE (book IN {_LIVE_BOOKS} OR book LIKE 'live%') AND entry_decision_id IS NOT NULL "
                   f"UNION SELECT exit_decision_id FROM positions WHERE (book IN {_LIVE_BOOKS} OR book LIKE 'live%') AND exit_decision_id IS NOT NULL")


def _archive(conn, table: str, where: str, out_dir: Path) -> int:
    n = conn.execute(f"SELECT count(*) AS n FROM {table} {where}").fetchone()["n"]
    if n:
        with open(out_dir / f"{table}.csv", "w") as f:
            with conn.cursor() as cur:
                with cur.copy(f"COPY (SELECT * FROM {table} {where}) TO STDOUT WITH CSV HEADER") as copy:
                    for chunk in copy:
                        f.write(bytes(chunk).decode("utf-8"))
    return int(n)


def _wipe(conn, plan: list[tuple[str, str]], out_dir: Path | None) -> dict[str, int]:
    """Archive (when ``out_dir``) then delete each (table, WHERE clause); in order, so later clauses may read earlier tables."""
    counts: dict[str, int] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for t, where in plan:
            counts[t] = counts.get(t, 0) + _archive(conn, t, where, out_dir)
    for t, where in plan:
        conn.execute(f"DELETE FROM {t} {where}")
    return counts


PAPER_RACE_BOOKS = {m.chain: m.paper_books for m in markets.MARKETS.values()}


def reset_paper_books(chains=("sol", "rh", "ely"), reason: str = "live funds arrived", archive: bool = True) -> dict:
    """Archive and clear the paper race books of ``chains``: positions (open ones too), orders, fills, wealth marks, their
    decisions (never one a live book references) and their halts. Run with the engine stopped; a paper book's cash is
    derived from its capital and these rows (execution/ledger.py), so it restarts from the configured capital."""
    books = [b for c in chains for b in PAPER_RACE_BOOKS[c]]
    bl = _sql_list(books)
    out_dir = _archive_dir("reset_paper")
    linked = (f"SELECT decision_id FROM orders WHERE book IN {bl} AND decision_id IS NOT NULL "
              f"UNION SELECT entry_decision_id FROM positions WHERE book IN {bl} AND entry_decision_id IS NOT NULL "
              f"UNION SELECT exit_decision_id FROM positions WHERE book IN {bl} AND exit_decision_id IS NOT NULL")
    plan = [("decisions", f"WHERE (id IN ({linked}) OR detail->>'book' IN {bl} OR book_targets && ARRAY{books}::text[]) AND id NOT IN ({_LIVE_DECISIONS})"),
            *[(t, f"WHERE book IN {bl}") for t in BOOK_TABLES],
            ("wealth_marks", f"WHERE book IN {bl}"),
            ("book_state", f"WHERE book IN {bl}")]
    with transaction() as conn:
        counts = _wipe(conn, plan, out_dir if archive else None)
        conn.execute("INSERT INTO circuit_events (kind, detail) VALUES ('paper_reset', %s)", (json.dumps({"reason": reason, "books": books}),))
    record_event("info", "reset", f"paper books reset ({reason}): {', '.join(books)}", {"archived_to": str(out_dir) if archive else None, "rows": counts})
    log.info("paper books reset (%s): %s", reason, counts)
    return {"archived_to": str(out_dir) if archive else None, "rows": counts, "books": books}


def reset_training_state(reason: str = "runner start", archive: bool = True) -> dict:
    out_dir = _archive_dir("reset")
    plan = [("decisions", f"WHERE id NOT IN ({_KEPT_DECISIONS})"),
            ("beats", f"WHERE (run_id IS NULL OR run_id NOT IN ({_RACE_RUNS})) AND id NOT IN ({_KEPT_BEATS})"),
            ("wealth_marks", f"WHERE book NOT IN {_BOOKS} AND book NOT LIKE 'live%'"),
            ("brain_snapshots", f"WHERE kind NOT IN {_KINDS}"),
            *[(t, f"WHERE book NOT IN {_BOOKS} AND book NOT LIKE 'live%'") for t in BOOK_TABLES],
            ("runs", f"WHERE kind NOT IN ('connectome_build','calibration') AND kind NOT IN {_RACE}")]
    with transaction() as conn:
        counts = _wipe(conn, plan, out_dir if archive else None)
        conn.execute(f"UPDATE brain_state SET live_snapshot_id = CASE WHEN (SELECT kind FROM brain_snapshots WHERE id = live_snapshot_id) IN {_KINDS} THEN live_snapshot_id END, "
                     f"pending_snapshot_id = CASE WHEN (SELECT kind FROM brain_snapshots WHERE id = pending_snapshot_id) IN {_KINDS} THEN pending_snapshot_id END, updated_at = now() WHERE singleton")
        conn.execute("DELETE FROM ui_settings WHERE key = ANY(%s)", (list(SELECTOR_STATUS_KEYS),))
        conn.execute("INSERT INTO circuit_events (kind, detail) VALUES ('training_reset', %s)", (json.dumps({"reason": reason}),))
    record_event("info", "reset", f"training state reset ({reason})", {"archived_to": str(out_dir) if archive else None, "rows": counts})
    log.info("training state reset (%s): %s", reason, counts)
    return {"archived_to": str(out_dir) if archive else None, "rows": counts}


def fly_state_dir() -> Path:
    return config.BRAIN_DIR / "plastic"


def kalshi_fly_state_dir() -> Path:
    return config.BRAIN_DIR / "plastic_kalshi"


def kalshi_activity_dir() -> Path:
    return config.BRAIN_DIR / "activity_kalshi"


KALSHI_BOOKS = ("paper_kalshi_taker", "paper_kalshi_maker")
KALSHI_FLY_TABLES = ["kalshi_fly_scored", "kalshi_fly_calibrations", "kalshi_fly_updates", "kalshi_fly_rollbacks"]
KALSHI_BOOK_TABLES = ["kalshi_positions", "kalshi_orders", "kalshi_fills"]


def reset_kalshi_fly(reason: str = "operator", archive: bool = True) -> dict:
    """The visual (Kalshi) fly starts again from its bootstrap: its paper books, sessions, learned state, activity and
    statistics are archived and cleared. The live Kalshi books and the bootstrap snapshots are kept."""
    out_dir = _archive_dir("reset_kalshi_fly")
    runs = "SELECT run_id FROM runs WHERE kind = 'kalshi_fly'"
    books = _sql_list(KALSHI_BOOKS)
    plan = [("decisions", f"WHERE run_id IN ({runs}) AND (detail->>'book') IN {books}"),
            ("beats", f"WHERE run_id IN ({runs})"),
            ("wealth_marks", f"WHERE book IN {books}"),
            *[(t, f"WHERE book IN {books}") for t in KALSHI_BOOK_TABLES],
            ("brain_snapshots", "WHERE kind = 'kalshi_fly_plastic'"),
            ("runs", "WHERE kind = 'kalshi_fly'"),
            *[(t, "") for t in KALSHI_FLY_TABLES]]
    with transaction() as conn:
        counts = _wipe(conn, plan, out_dir if archive else None)
        conn.execute("DELETE FROM book_state WHERE book = ANY(%s)", (list(KALSHI_BOOKS),))
        conn.execute("DELETE FROM ui_settings WHERE key = 'kalshi_fly_status'")
    for d, name in ((kalshi_fly_state_dir(), "plastic_kalshi"), (kalshi_activity_dir(), "activity_kalshi")):
        if d.exists():
            if archive:
                out_dir.mkdir(parents=True, exist_ok=True); shutil.move(str(d), str(out_dir / name))
            else:
                shutil.rmtree(d)
    record_event("warning", "reset", f"kalshi fly reset to its bootstrap ({reason})", {"archived_to": str(out_dir) if archive else None, "rows": counts})
    log.info("kalshi fly reset (%s): %s", reason, counts)
    return {"archived_to": str(out_dir) if archive else None, "rows": counts}


def activity_dir(chain: str = "sol") -> Path:
    """The fly's per-minute network activity for the console's brain view (``brain/activity.py``).
    Solana uses ``data/brain/activity``; other chains use ``data/brain/activity_<chain>``."""
    c = markets.for_chain(chain).chain if chain else "sol"
    return config.BRAIN_DIR / ("activity" if c == "sol" else f"activity_{c}")


def hl_fly_state_dir() -> Path:
    """The segregated Hyperliquid fly's learned mushroom-body state (``data/brain/plastic_hl/state.pt``)."""
    return config.BRAIN_DIR / "plastic_hl"


def hl_activity_dir() -> Path:
    """The segregated Hyperliquid fly's recorded network activity for the 3D brain view."""
    return config.BRAIN_DIR / "activity_hl"


def reset_fly(reason: str = "operator", archive: bool = True, chain: str | None = None) -> dict:
    """The plastic fly starts again from its bootstrap: its paper book, sessions, learned state and statistics are
    archived and cleared. The live book, the selector's book and the bootstrap snapshots are kept.
    When ``chain`` is given, only that chain's fly book, run kind, status key, snapshots, state file, and scored rows
    are cleared (leaving other chains' plastic flies untouched)."""
    if chain is not None:
        mk = markets.for_chain(chain)
        c = mk.chain
        target_books = (mk.fly_book,)
        target_kinds = ("fly" if c == "sol" else f"fly_{c}",)
        status_keys = [mk.fly_status_key]
        out_dir = _archive_dir(f"reset_fly_{c}")
        snap_chain_expr = "CASE WHEN note IS NOT NULL AND left(btrim(note), 1) = '{' THEN NULLIF(note::jsonb->>'chain', '') END"
        snap_where = (f"WHERE kind = 'fly_plastic' AND COALESCE({snap_chain_expr}, 'sol') = 'sol'"
                      if c == "sol" else f"WHERE kind = 'fly_plastic' AND ({snap_chain_expr}) = '{c}'")
        others = [o for o in markets.MARKETS if o != "sol"]
        if c == "sol":
            p_not = " ".join(f"AND arm NOT LIKE 'plastic:{o}:%'" for o in others)
            f_not = " ".join(f"AND arm NOT LIKE 'frozen:{o}:%'" for o in others)
            cal_where = f"WHERE (arm IN ('plastic', 'frozen') OR (arm LIKE 'plastic:%' {p_not}) OR (arm LIKE 'frozen:%' {f_not}))"
        else:
            cal_where = f"WHERE (arm LIKE 'plastic:{c}:%' OR arm LIKE 'frozen:{c}:%')"
        rb_chain_expr = (
            "COALESCE("
            "NULLIF(checks->>'chain', ''), "
            f"(SELECT {snap_chain_expr} FROM brain_snapshots WHERE id = fly_rollbacks.from_snapshot), "
            f"(SELECT {snap_chain_expr} FROM brain_snapshots WHERE id = fly_rollbacks.to_snapshot), "
            "'sol')"
        )
        fly_table_plan = [
            ("fly_scored", f"WHERE COALESCE(chain, 'sol') = '{c}'"),
            ("fly_calibrations", cal_where),
            ("fly_updates", f"WHERE COALESCE(detail->>'chain', 'sol') = '{c}'"),
            ("fly_rollbacks", f"WHERE {rb_chain_expr} = '{c}'"),
        ]
    else:
        c = None
        target_books = FLY_BOOKS
        target_kinds = FLY_RUN_KINDS
        status_keys = list(FLY_STATUS_KEYS)
        out_dir = _archive_dir("reset_fly")
        snap_where = "WHERE kind = 'fly_plastic'"
        fly_table_plan = [(t, "") for t in FLY_TABLES]
    kinds, books = _sql_list(target_kinds), _sql_list(target_books)
    fly_runs = f"SELECT run_id FROM runs WHERE kind IN {kinds}"
    # NOTE: fly_table_plan runs BEFORE brain_snapshots so fly_rollbacks' snapshot-note chain lookup sees intact snapshots.
    plan = [("decisions", f"WHERE run_id IN ({fly_runs}) AND id NOT IN ({_LIVE_DECISIONS})"),
            ("beats", f"WHERE run_id IN ({fly_runs})"),
            ("wealth_marks", f"WHERE book IN {books}"),
            *[(t, f"WHERE book IN {books}") for t in BOOK_TABLES],
            *fly_table_plan,
            ("brain_snapshots", snap_where),
            ("runs", f"WHERE kind IN {kinds}")]
    with transaction() as conn:
        counts = _wipe(conn, plan, out_dir if archive else None)
        conn.execute("DELETE FROM book_state WHERE book = ANY(%s)", (list(target_books),))
        conn.execute("DELETE FROM ui_settings WHERE key = ANY(%s)", (status_keys,))
    if c is None:
        dirs = [(fly_state_dir(), "plastic")] + [
            (activity_dir(ch), "activity" if ch == "sol" else f"activity_{ch}")
            for ch in markets.MARKETS
        ]
        for d, name in dirs:     # its learned state and its recorded activity across every chain
            if d.exists():
                if archive:
                    out_dir.mkdir(parents=True, exist_ok=True); shutil.move(str(d), str(out_dir / name))
                else:
                    shutil.rmtree(d)
    else:
        st_dir = fly_state_dir()
        st_file = st_dir / ("state.pt" if c == "sol" else f"state_{c}.pt")
        snap_files = ([p for p in st_dir.glob("snap_*.pt") if not any(p.name.startswith(f"snap_{o}_") for o in markets.MARKETS if o != "sol")]
                      if c == "sol" else list(st_dir.glob(f"snap_{c}_*.pt"))) if st_dir.exists() else []
        for f in [st_file, *snap_files]:
            if f.exists():
                if archive:
                    (out_dir / "plastic").mkdir(parents=True, exist_ok=True); shutil.move(str(f), str(out_dir / "plastic" / f.name))
                else:
                    f.unlink(missing_ok=True)
        act_d = activity_dir(c)
        if act_d.exists():
            act_name = "activity" if c == "sol" else f"activity_{c}"
            if archive:
                out_dir.mkdir(parents=True, exist_ok=True); shutil.move(str(act_d), str(out_dir / act_name))
            else:
                shutil.rmtree(act_d)
    label = f"plastic fly ({c}) reset to its bootstrap ({reason})" if c else f"plastic fly reset to its bootstrap ({reason})"
    record_event("warning", "reset", label, {"archived_to": str(out_dir) if archive else None, "rows": counts, "chain": c})
    log.info("plastic fly reset (%s, chain=%s): %s", reason, c, counts)
    return {"archived_to": str(out_dir) if archive else None, "rows": counts, "chain": c}


def reset_training_stats(regimen: str, reason: str = "training start", archive: bool = True, chain: str | None = None) -> dict:
    """Clear the previous runs' statistics of this training ``regimen`` (selector walk-forward, fly comparisons; the console's training status) so a new run's numbers are never shown next to an old run's.
    When ``chain`` is given, only that chain's events are cleared so per-chain training runs never wipe another chain's stats.
    Other regimens' results and all trained models (brain_snapshots) are kept."""
    where = TRAINING_EVENTS[regimen]
    if chain is not None:
        c = markets.for_chain(chain).chain
        where = f"({where}) AND " + ("COALESCE(detail->>'chain', 'sol') = 'sol'" if c == "sol" else f"detail->>'chain' = '{c}'")
    suffix = f"{regimen}_{chain}" if chain else regimen
    out_dir = _archive_dir(f"training_{suffix}")
    with transaction() as conn:
        n = 0
        if archive:
            out_dir.mkdir(parents=True, exist_ok=True)
            n = _archive(conn, "events", "WHERE " + where, out_dir)
        conn.execute("DELETE FROM events WHERE " + where)
        conn.execute("DELETE FROM ui_settings WHERE key = 'training_status'")
    log.info("training stats reset (%s): %d events", reason, n)
    return {"archived_to": str(out_dir) if archive else None, "events": n}
