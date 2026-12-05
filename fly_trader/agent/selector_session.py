"""The selector's book: the GBM selector trading ``paper_selector`` on the minute engine (agent/minute_engine.py).

Each minute the engine's eligible rows (full feature vectors) are scored by the deployed selector (``brain_snapshots``
kind 'selector') with its columns picked by name; the book trades them with the shared paper rules
(agent/paper_trading.py): scores at or above the model's line open positions sized from its measured certainty, held
``horizon_min`` minutes, then sold at the last traded price (the training label's exit). A newer deployable model is
picked up without a restart (``maybe_reload``). The book trades whoever leads (agent/handover.py): it is the selector's
side of the race the seat review reads every day, so it never stops for the fly.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..db.apilog import record_event
from ..db.connection import transaction
from ..execution import ledger
from ..execution.broker_paper import PaperBroker
from ..train.decisions import X_COLS
from . import paper_trading

log = logging.getLogger(__name__)
BOOK, KIND = "paper_selector", "selector"


class NoModel(RuntimeError):
    """No selector has qualified to trade (current data and a profitable backtest after costs)."""


def _columns(model) -> np.ndarray:
    missing = [c for c in model.cols if c not in X_COLS]
    if missing:
        raise RuntimeError(f"selector expects features the live engine does not produce: {missing}")
    return np.asarray([X_COLS.index(c) for c in model.cols], dtype=int)


PIN_KEY = "pinned_selector_snapshot"


def pin_key(chain: str | None = None) -> str:
    """The ui_settings key of a selector pin: the one both chains share (a release sets it), or one chain's own."""
    return PIN_KEY if chain is None else f"{PIN_KEY}_{chain}"


def _pin_id(v) -> int | None:
    v = v if isinstance(v, dict) else json.loads(v or "{}")
    return int(v["id"]) if v.get("id") is not None else None


def chain_pin(conn, chain: str | None = None) -> int | None:
    """``pinned_snapshot`` on the caller's connection."""
    keys = [PIN_KEY] + ([pin_key(chain)] if chain else [])
    rows = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM ui_settings WHERE key = ANY(%s)", (keys,)).fetchall()}
    if chain and pin_key(chain) in rows:
        return _pin_id(rows[pin_key(chain)])
    return _pin_id(rows[PIN_KEY]) if PIN_KEY in rows else None


def pinned_snapshot(chain: str | None = None) -> int | None:
    """The selector snapshot the operator has pinned, or None. A pin freezes the book on one model: a forward test that
    silently swapped models mid-run could not say which one earned the result. ``chain``: that chain's own pin
    (``pin_key(chain)``) when it has one -- a snapshot, or none: that chain follows its newest deployable selector whatever
    the shared pin says -- else the pin both chains share (``fly-trader pin-selector``)."""
    with transaction() as conn:
        return chain_pin(conn, chain)


def deployed(conn, chain: str) -> dict | None:
    """The selector ``chain`` trades -- {id, path} of its pin (``chain_pin``), else of the newest snapshot that may go to
    work on it (train/selector.latest_current(conn, chain)) -- or None. Each chain its own selector (Bryce, 2026-11-28):
    the selector book and the fly's gate on a chain both trade this one."""
    from ..train import selector as sel
    pin = chain_pin(conn, chain)
    if pin is not None:
        r = conn.execute("SELECT id, path FROM brain_snapshots WHERE id = %s AND kind = 'selector'", (pin,)).fetchone()
        return dict(r) if r else None
    r = sel.latest_current(conn, chain)
    return {"id": r["id"], "path": r["path"]} if r else None


def chain_deployable(model, chain: str, *, pinned: bool = False) -> tuple[bool, str]:
    """Whether the selector may trade ``chain`` at all: its holdout's verdict on that chain (train/selector.chain_verdict).
    A pin overrides the comparison with that chain's previous selector and accepts >= CHAIN_PIN_MIN_TRADES positive
    holdout trades beating random, while still refusing losing or untested chains."""
    from ..train.selector import chain_verdict
    return chain_verdict(getattr(model, "metrics", None), chain, pinned=pinned)


def fail_closed(groups: set, infos: list, d: dict) -> dict:
    """The selector's live fail-closed rules on a ``strategies.decide`` result (in place): rows whose inputs training had
    but live lacks are blocked. Shared by the fly's teacher gate (agent/fly_session.py), so both books obey the same rules."""
    for k, i in enumerate(infos):
        if not d["allow"][k]:
            continue
        if "skill" in groups and i.get("skill_missing"):
            d["allow"][k] = False; d["reason"][k] = "fail closed: no wallet-skill table for today"
        elif "rug" in groups and i.get("age_h") is not None and not i.get("curve_known"):
            d["allow"][k] = False; d["reason"][k] = "fail closed: curve facts not known yet"
    return d


class SelectorBook:
    def __init__(self, chain: str = "sol", names: tuple[str, str, str] | None = None):
        """``names``: (name, book, status key) of a book that trades the selector on its own ledger (agent/rising_clean.py)."""
        from .. import markets
        self.chain = chain; self.market = markets.for_chain(chain)
        self.name, self.BOOK, self.status_key = names or ("selector" if chain == "sol" else f"selector_{chain}", self.market.selector_book, self.market.selector_status_key)
        self.KIND = self.name
        from ..train import model_io
        with transaction() as conn:
            pin = chain_pin(conn, chain)
            r = deployed(conn, chain)                    # this chain's own selector: its pin, else its newest deployable one
        self.model = model_io.load_selector(r["path"]) if r and Path(r["path"]).exists() else None
        if self.model is None:
            raise NoModel("no model has qualified to trade yet (trained on the current data, with a backtest that made money after costs and beat random picks)")
        ok, why = chain_deployable(self.model, chain, pinned=(pin is not None))
        if not ok:
            raise NoModel(f"the selector may not trade {self.market.name}: {why}")
        self.idx = _columns(self.model)
        self.horizon_s = self.model.horizon_min * 60
        self.broker = PaperBroker(self.BOOK); self.done = False
        self.run_id = str(uuid.uuid4()); self.beat_no = 0
        self.snapshot_id = r["id"]                       # the snapshot actually loaded
        with transaction() as conn:
            conn.execute("INSERT INTO runs (run_id, kind, config, brain_snapshot_id, status) VALUES (%s,%s,%s,%s,'running')",
                         (self.run_id, self.KIND, json.dumps({"threshold": self.model.threshold, "horizon_min": self.model.horizon_min, "book": self.BOOK, "chain": chain},
                                                             default=str), self.snapshot_id))
        record_event("info", "selector", "selector session started", {"run_id": self.run_id, "snapshot": self.snapshot_id, "threshold": self.model.threshold, "horizon_min": self.model.horizon_min})
        log.info("selector session: snapshot %d threshold %.4f horizon %d min", self.snapshot_id, self.model.threshold, self.model.horizon_min)

    def maybe_reload(self) -> bool:
        """Switch to a newer model for this chain without a restart (the paper book and open positions carry on): its pin,
        else the newest that may go to work on it (``deployed``). While a snapshot is pinned (``pin_key``: this chain's,
        else the shared one) the book stays on it, so a forward test measures one model instead of a blend of every
        retrain that lands during it; a NEW pin (a release, ``fly-trader pin-selector``) switches to it."""
        from ..train import model_io
        with transaction() as conn:
            pin = chain_pin(conn, self.chain)
            r = deployed(conn, self.chain)
        if not r or r["id"] == self.snapshot_id:
            return False
        m = model_io.load_selector(r["path"])
        try:
            idx = _columns(m)
        except RuntimeError as e:
            log.error("model #%d: %s; keeping #%s", r["id"], e, self.snapshot_id)
            return False
        ok, why = chain_deployable(m, self.chain, pinned=(pin is not None))
        if not ok:
            log.error("model #%d may not trade %s (%s); keeping #%s", r["id"], self.market.name, why, self.snapshot_id)
            return False
        old = self.snapshot_id; self.model, self.idx, self.snapshot_id, self.horizon_s = m, idx, r["id"], m.horizon_min * 60
        with transaction() as conn:
            conn.execute("UPDATE runs SET brain_snapshot_id = %s, config = %s WHERE run_id = %s",
                         (r["id"], json.dumps({"threshold": m.threshold, "horizon_min": m.horizon_min, "book": self.BOOK, "chain": self.chain}, default=str), self.run_id))
        record_event("info", "selector", f"switched to model #{r['id']}", {"from": old, "to": r["id"], "threshold": m.threshold, "chain": self.chain})
        log.info("switched from model #%s to #%d (threshold %.4f)", old, r["id"], m.threshold)
        return True

    def on_bars(self, t_start: float, bars: dict) -> None:
        pass

    def open_mints(self, conn) -> set[str]:
        return {p["mint"] for p in ledger.open_positions(conn, self.BOOK)}

    def _decide(self, ctx) -> dict | None:
        """The strategy stack's per-row decision (train/strategies.decide), with the live fail-closed rules: rows whose
        inputs training had but live lacks are blocked — the skill table of the day missing while skill inputs are used, a
        token graduated inside the archive whose curve facts are not known yet while rug inputs are used."""
        if not (getattr(self.model, "stack", None) or {}).get("strategies") or not len(ctx.mints):
            return None
        d = self.model.decide(ctx.X, X_COLS, ctx.t_start)
        return fail_closed(set((getattr(self.model, "metrics", None) or {}).get("groups") or []), ctx.infos, d)

    def _marks(self, ctx) -> list | None:
        """Per row, what the book adds to its picks (agent/paper_trading.Rows.marks)."""
        return None

    def on_minute(self, ctx) -> dict:
        conn = ctx.conn
        d = self._decide(ctx)
        if d is not None:
            scores = np.where(np.isfinite(d["score"]), d["score"], -1.0); thr = d["threshold"]
        else:
            scores = self.model.score(ctx.X[:, self.idx]) if len(ctx.mints) else np.array([]); thr = self.model.threshold
        summary = {"minute": ctx.m1.isoformat(), "mints_traded": len(ctx.agg), "eligible": len(ctx.mints),
                   "picks": int((scores >= thr).sum()) if len(scores) else 0,
                   "score_p99": float(np.percentile(scores, 99)) if len(scores) else None, "score_max": float(scores.max()) if len(scores) else None,
                   "threshold": self.model.threshold, "snapshot": self.snapshot_id,
                   "strategies": sorted(((getattr(self.model, "stack", None) or {}).get("strategies") or {"ev": None}).keys())}
        if not ctx.trade:
            return summary
        if not ctx.fresh:
            status = {**summary, "stage": "stream stale: holding (no entries or exits)", "updated_at": datetime.now(timezone.utc).isoformat()}
            self._write_status(conn, status)
            return status
        self.beat_no += 1
        st = paper_trading.trade_minute(ctx, book=self.BOOK, run_id=self.run_id, beat_no=self.beat_no, broker=self.broker, kind=self.KIND, mints=ctx.mints, infos=ctx.infos,
                                        scores=scores, threshold=thr, table=getattr(self.model, "sizing", None), horizon_s=self.horizon_s,
                                        rows=paper_trading.Rows.of(d, marks=self._marks(ctx)))
        status = {**summary, **st, "stage": "trading",
                  "latency_s": (datetime.now(timezone.utc) - ctx.m1).total_seconds(), "updated_at": datetime.now(timezone.utc).isoformat()}
        self._write_status(conn, status)
        return status

    def _write_status(self, conn, status: dict) -> None:
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                     (self.status_key, json.dumps({**status, "chain": self.chain}, default=str)))

    def finish(self) -> None:
        with transaction() as conn:
            conn.execute("UPDATE runs SET ended_at = now(), status = 'finished' WHERE run_id = %s", (self.run_id,))
        record_event("info", "selector", "selector session stopped", {"run_id": self.run_id, "minutes": self.beat_no})
