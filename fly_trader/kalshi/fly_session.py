"""The plastic Kalshi fly: trading the two paper arms (``paper_kalshi_taker``, ``paper_kalshi_maker``) on the Kalshi minute
engine and learning from every settlement (agent/fly_session.py for prediction markets).

It starts once its design passed the replay (kalshi/fly_replay.verdict) and a deployable bootstrap exists
(kalshi/fly.latest_deployable); the replay's chosen (α, half-life) per strategy is its mushroom body's learning rate
and forgetting (brain/plastic.py). Each minute (kalshi/engine.py), live money first (CLAUDE.md): ``on_minute`` is the
minute's live part, ``after_minute`` the rest, once the live orders are out.

1. scoring (``on_minute``): eligible (market, minute, side) rows are scored by the plastic fly and its frozen shadow —
   p̂ per strategy, the edge p̂ − the arm's fee-inclusive price — and tagged; only rows at or above the line teach it;
2. trading (``on_minute``): the paper books' settlements and the maker's fills and expiries of the minute (what is still
   held and still resting: the plan's inputs), then on fresh trade minutes the taker arm (kalshi/paper.plan_taker_entries)
   and the maker arm (kalshi/maker.decide_plan) decided from the same decision, and the live mirror's orders on them
   (kalshi/live.py) when ``KALSHI_LIVE_ENABLED`` and the prerequisites hold;
3. after the live orders (``after_minute``): the scored rows stored (``kalshi_fly_scored``), the paper trades booked, the
   books marked, the live mirror's bookkeeping, then labels: tags whose market has now settled (the stream writes
   ``kalshi_markets.result``) teach the mushroom body the outcome y ∈ {0, 1} of their side (δ = y − p̂); a tag due before
   its market resolved is re-armed hourly, and dropped as unknown a week after close;
4. calibration: at the first minute of each UTC day, every strategy's edge line and sizing, plastic and frozen, from the
   rows resolved in the last seven days (``kalshi_fly_scored``; the taker label is the return at the effective ask, the
   maker label the return of a bid one tick inside the ask when a later minute's ask reached it).

Hourly: learning statistics (``kalshi_fly_updates``), a snapshot of the plastic state (kind 'kalshi_fly_plastic'), the
rollback checks (train/fly_governance.py: they judge what learning did, against the frozen shadow; a third rollback of a
strategy in 7 days freezes that strategy's learning and asks kalshi/pipeline.py for a re-bootstrap). State: ``data/brain/plastic_kalshi/state.pt``; commands ``ui_settings['kalshi_fly_command']``; status
``ui_settings['kalshi_fly_status']``; activity for the 3D view in ``data/brain/activity_kalshi/``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .. import config
from ..brain import activity, device as brain_device, plastic
from ..brain.connectome import current_connectome_path
from ..db.apilog import record_event
from ..db.connection import transaction
from ..ops.reset import kalshi_activity_dir, kalshi_fly_state_dir
from ..train import fly_calibrate, fly_governance as gov, model_io
from ..train.decisions import taken_idx
from . import fly as KF, maker, paper as P, selector as kselector
from .decisions import maker_filled, maker_rest
from .features import K_COLS, KIDX
from .strategies import effective

log = logging.getLogger(__name__)
NAME, KIND = "kalshi_fly", "kalshi_fly"
STATUS_KEY, COMMAND_KEY = "kalshi_fly_status", "kalshi_fly_command"
COMMAND_MAX_AGE_S = 600.0          # an operator command older than this (queued while the engine was down) is dropped
SNAP_KIND = "kalshi_fly_plastic"
LABEL_LAG_S = 60.0
REARM_S, UNKNOWN_AFTER_S = 3600.0, 7 * 86400.0
ROLLBACK_PAUSE_S, ROLLBACK_LIMIT, ROLLBACK_WINDOW_S, ROLLBACK_MIN_AGE_S = 86400.0, 3, 7 * 86400.0, 86400.0
SNAP_HOURLY_DAYS, SCORED_KEEP_DAYS = 7, 35


def send_command(cmd: str) -> None:
    assert cmd in ("pause", "resume", "rollback"), cmd
    with transaction() as conn:
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                     (COMMAND_KEY, json.dumps({"cmd": cmd, "at": datetime.now(timezone.utc).isoformat()})))


def try_start() -> tuple["KalshiFlyBook | None", str]:
    from . import fly_replay
    v = fly_replay.verdict()
    if not v:
        return None, "the Kalshi fly's replay has not run on the current definitions (fly-trader kalshi-fly-replay)"
    if not v.get("passed"):
        return None, f"the Kalshi fly's replay did not pass: {v.get('reason')}"
    with transaction() as conn:
        boot = KF.latest_deployable(conn)
    if boot is None:
        return None, "no deployable Kalshi fly bootstrap (the Kalshi training pipeline bootstraps one)"
    try:
        return KalshiFlyBook(boot, v), "ok"
    except Exception as e:
        log.exception("kalshi fly book failed to start")
        return None, f"kalshi fly book failed to start: {type(e).__name__}: {e}"


def arm_label(x: np.ndarray, side_won: float, arm: str, ticker: str, filled: bool | None) -> float | None:
    """The realised net return per dollar of the arm on a row (the training labels): taker at the effective ask; maker
    at its bid (kalshi/decisions.maker_rest) plus the maker fee, when the resting bid filled (None when it did not, or is
    not known)."""
    eff = float(effective(x[None], K_COLS, arm)[0])
    if arm == "maker" and not filled:
        return None
    if eff <= 0:
        return None
    return float((100.0 * side_won - eff) / eff)


class KalshiFlyBook:
    name = NAME

    def __init__(self, boot: dict, verdict: dict):
        self.done = False; self.mirror = None; self.verdict = verdict
        self._phase: dict | None = None; self._pending_live: tuple | None = None; self._scored_rows: list = []; self._activity: tuple | None = None   # the live part's, written after it
        self._state_dirty: bool = False
        self.state_path = kalshi_fly_state_dir() / "state.pt"
        self._load_bootstrap(boot)
        self.run_id = str(uuid.uuid4()); self.beat_no = 0
        with transaction() as conn:
            conn.execute("INSERT INTO runs (run_id, kind, config, brain_snapshot_id, status) VALUES (%s,%s,%s,%s,'running')",
                         (self.run_id, KIND, json.dumps({"channels": self.cfg, "books": list(P.BOOKS.values())}, default=str), self.boot_id))
            self._restore_tags(conn)
        record_event("info", NAME, "kalshi fly session started", {"run_id": self.run_id, "bootstrap": self.boot_id, "channels": self.cfg, "lines": self.lines["plastic"],
                                                                   "pending": len(self.pending), "learning_frozen": self.learning_frozen})
        log.info("kalshi fly session: bootstrap %d on %s, channels %s, lines %s, %d pending tags", self.boot_id, brain_device.describe(self.fly.net.dev), self.cfg,
                 self.lines["plastic"], len(self.pending))

    # ---- model and state ----
    def _state_path_for(self, segment: str | None) -> Path:
        default_seg = (getattr(config, "KALSHI_SEGMENT", "all") or "all").strip().lower()
        seg = (segment or default_seg).strip().lower()
        fname = "state.pt" if seg == default_seg else f"state_{seg}.pt"
        return kalshi_fly_state_dir() / fname

    def _load_bootstrap(self, boot: dict) -> None:
        self.boot_id = int(boot["id"])
        self.fly = KF.load(boot["path"], expected_sha256=boot.get("sha256"))
        meta = boot.get("meta") or {}
        self.segment: str | None = getattr(self.fly, "segment", None) or meta.get("segment")
        self.state_path = self._state_path_for(self.segment)
        self.teacher = None
        self.teacher_picks: dict[str, list[tuple[float, str, float]]] = {}
        try:
            tsid = meta.get("teacher_snapshot")
            if tsid is not None:
                self.teacher = kselector.load_snapshot(int(tsid))
            elif self.segment:
                self.teacher = kselector.load_latest(segment=self.segment)
        except Exception:
            log.debug("could not load teacher selector for match calibration", exc_info=True)
        try:
            self.connectome_name = current_connectome_path().name
        except Exception:
            self.connectome_name = ""
        self.capture_ok = True
        self.idx = np.asarray([K_COLS.index(c) for c in self.fly.cols], dtype=int)
        self.names = list(self.fly.strategies); self.arms = {k: self.fly.arm(j) for j, k in enumerate(self.names)}
        per = self.verdict.get("per_strategy") or {self.names[0]: {"alpha": self.verdict.get("alpha", 0.0), "half_life_days": self.verdict.get("half_life_days")}}
        self.cfg = {k: (float((per.get(k) or {}).get("alpha") or 0.0), (per.get(k) or {}).get("half_life_days")) for k in self.names}
        a0, h0 = self.cfg[self.names[0]]
        net = self.fly.net
        self.bank = plastic.PlasticBank(net, [(a0, float(h0) if h0 is not None else math.inf)], KF.SCALE, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
        for j, k in enumerate(self.names):
            a, h = self.cfg[k]; cols = self.bank.learn[j]
            self.bank.alpha[0, cols] = a; self.bank.half_life_s[0, cols] = float(h) * 86400.0 if h is not None else float("inf")
        self.pending = plastic.PendingTags(net.n_kc, net.k_active)
        self.watch: dict[str, int] = {}                                  # ticker → pending tags on it
        self.lines = {"plastic": dict(self.fly.lines), "frozen": dict(self.fly.lines)}
        self.sizing = {"plastic": {k: list(v) for k, v in self.fly.sizings.items()}, "frozen": {k: list(v) for k, v in self.fly.sizings.items()}}
        self.applied_through = -math.inf; self.learning_frozen = False; self.checks_paused_until = {k: 0.0 for k in self.names}
        self.frozen: list[str] = []          # strategies whose learning the rollback limit froze (learning_frozen: the operator's pause, all)
        self.last_day: int | None = None; self.last_hour: int | None = None
        self.rollbacks: dict = {k: [] for k in self.names}; self.nu_set = False; self.hour_stats = self._empty_stats(); self.last_checks: dict = {}
        self._warmup_u0: list = []; self._warmup_k: list = []
        pinit = getattr(self.fly, "plastic_init", None) or {}
        if pinit.get("nu") is not None:
            self.bank.nu = torch.tensor(pinit["nu"], dtype=torch.float32, device=self.bank.dev); self.nu_set = True
        s = self._read_state()
        if s and s.get("bootstrap_id") == self.boot_id and s.get("cfg") == self.cfg:
            self.bank.load_state(s["bank"]); self.nu_set = True
            self.lines, self.sizing = s["lines"], s["sizing"]
            self.applied_through, self.learning_frozen, self.checks_paused_until = s["applied_through"], s["learning_frozen"], s["checks_paused_until"]
            self.frozen = [k for k in s.get("frozen") or [] if k in self.names]
            self.last_day, self.last_hour, self.rollbacks = s["last_day"], s["last_hour"], s["rollbacks"]
        elif s:
            with transaction() as conn:
                conn.execute("UPDATE kalshi_fly_scored SET state = 'dropped', x = NULL WHERE state = 'pending' AND bootstrap_id IS DISTINCT FROM %s", (self.boot_id,))

    def _read_state(self) -> dict | None:
        if not self.state_path.exists():
            return None
        try:
            return model_io.torch_load(self.state_path, map_location="cpu", allow_root=config.BRAIN_DIR)
        except Exception:
            log.exception("kalshi fly state unreadable; starting from the bootstrap")
            return None

    def _state(self) -> dict:
        lines_py = {arm: {k: float(v) for k, v in d.items()} for arm, d in self.lines.items()}
        return {"bootstrap_id": self.boot_id, "cfg": self.cfg, "bank": self.bank.state(), "lines": lines_py, "sizing": self.sizing, "applied_through": self.applied_through,
                "learning_frozen": self.learning_frozen, "frozen": self.frozen, "checks_paused_until": self.checks_paused_until, "last_day": self.last_day,
                "last_hour": self.last_hour,
                "rollbacks": self.rollbacks, "saved_at": time.time()}

    def _write_state(self) -> None:
        model_io.torch_save(self._state(), self.state_path)

    def commit_state(self) -> None:
        """Persist ``state.pt`` after the surrounding database transaction has committed."""
        if self._state_dirty:
            self._write_state()
            self._state_dirty = False

    def _restore_tags(self, conn) -> None:
        rows = conn.execute("SELECT ts, ticker, side, strategy, x, score, line, due_ts FROM kalshi_fly_scored WHERE state = 'pending' AND bootstrap_id = %s AND x IS NOT NULL ORDER BY ts",
                            (self.boot_id,)).fetchall()
        groups: dict[tuple, list] = {}
        for r in rows:
            if r["strategy"] in self.arms:
                groups.setdefault((r["ts"].timestamp(), r["strategy"]), []).append(r)
        for (t, name), rs in sorted(groups.items()):
            rs = [r for r in rs if r["score"] is not None and r["line"] is not None]
            if not rs:
                continue
            j = self.names.index(name)
            Xr = np.asarray([r["x"] for r in rs], dtype=np.float32)
            Y, u0, k = self.fly.parts_all(Xr[:, self.idx])
            w = plastic.row_weights(
                torch.tensor([[float(r["score"]) for r in rs]], dtype=Y.dtype, device=Y.device),
                torch.tensor([[float(r["line"]) for r in rs]], dtype=Y.dtype, device=Y.device),
            )
            dues = [r["due_ts"].timestamp() if r["due_ts"] else t for r in rs]
            for d_ in sorted(set(dues)):
                qq = [q for q, dv in enumerate(dues) if dv == d_]
                qi = torch.as_tensor(qq, device=Y.device)
                self.pending.push([(t, rs[q]["ticker"], rs[q]["side"], name) for q in qq], np.full(len(qq), t), float(d_), Y[qi, j], u0[qi], k[qi], w[:, qi], s=j)
                for q in qq:
                    self.watch[rs[q]["ticker"]] = self.watch.get(rs[q]["ticker"], 0) + 1

    def maybe_reload(self) -> bool:
        from . import fly_replay
        with transaction() as conn:
            boot = KF.latest_deployable(conn)
        v = fly_replay.verdict()
        if boot is None or v is None or not v.get("passed") or int(boot["id"]) == self.boot_id:
            return False
        old = self.boot_id; self.verdict = v
        self._write_state(); self._load_bootstrap(boot)
        with transaction() as conn:
            conn.execute("UPDATE runs SET brain_snapshot_id = %s WHERE run_id = %s", (self.boot_id, self.run_id))
        self._write_state()
        record_event("info", NAME, f"switched to kalshi fly bootstrap #{self.boot_id}", {"from": old, "to": self.boot_id, "lines": self.lines["plastic"]})
        return True

    # ---- engine interface ----
    def tickers_watched(self) -> set[str]:
        return set(self.watch)

    LIVE = True                  # the engine runs this book's minute in two parts, its live orders first (kalshi/engine.py)

    def on_minute(self, ctx) -> dict:
        """The minute's live part: commands, the fly's scores, the paper books' settlements and the maker's fills (what is
        still held and resting: the plan's inputs), the taker and maker plans decided, and the live mirror's orders on them
        (``_live``). ``after_minute`` books the paper trades, learns and writes the rest."""
        conn = ctx.conn; self._phase = None; self._pending_live = None
        self._commands(conn, ctx.m1_epoch)
        scored = self._score(conn, ctx)
        self.beat_no += 1
        beat = conn.execute("INSERT INTO beats (run_id, ts, beat_no, n_slots_active, notes) VALUES (%s,%s,%s,%s,%s) RETURNING id",
                            (self.run_id, ctx.m1, self.beat_no, len(ctx.keys), json.dumps({"minute": ctx.m1.isoformat(), "markets_active": ctx.n_rows // 2}))).fetchone()["id"]
        books = {}
        for arm, book in P.BOOKS.items():
            results = ctx.settled([p["ticker"] for p in P.open_positions(conn, book)])
            settled = P.settle(conn, book=book, results=results, ts=ctx.m1, run_id=self.run_id, beat_id=beat)
            books[arm] = {"settled": len(settled), "settled_pnl": sum(s["realized_cents"] for s in settled) / 100.0}
        adj = maker.adjudicate(conn, book=P.BOOKS["maker"], run_id=self.run_id, beat_id=beat, ts=ctx.m1, now=ctx.m1_epoch, extremes=ctx.extremes, metas=ctx.metas)
        books["maker"].update(filled=len(adj["filled"]), expired=adj["expired"])
        tk = mk = live = None
        if ctx.trade and ctx.fresh:
            tk = P.plan_taker_entries(conn, book=P.BOOKS["taker"], run_id=self.run_id, beat_id=beat, ts=ctx.m1, picks=scored["taker"], quotes=ctx.quotes)
            mk = maker.decide_plan(conn, book=P.BOOKS["maker"], run_id=self.run_id, beat_id=beat, ts=ctx.m1, now=ctx.m1_epoch, picks=scored["maker"], quotes=ctx.quotes,
                                   metas=ctx.metas)
        if config.KALSHI_LIVE_ENABLED:
            live_plan = {"taker_entries": tk["entries"] if tk else [], "maker": mk or {"posted": [], "cancels": [], "canceled": 0, "replaced": 0}}
            if getattr(ctx, "engine", None) is not None:
                # Engine commits beats/decisions FIRST, then calls dispatch_live() outside any outer tx/savepoint.
                self._pending_live = (beat, live_plan)
            else:
                live = self._live(ctx, beat, live_plan)
        self._phase = {"m1": ctx.m1, "beat": beat, "scored": scored, "books": books, "tk": tk, "mk": mk, "live": live}
        return {"minute": ctx.m1.isoformat(), "picks": scored["picks"], "live": live}

    def dispatch_live(self, ctx) -> dict | None:
        """Dispatch live exchange orders AFTER ``on_minute``'s planning transaction has committed (``ctx.conn is None``),
        so each order's pre-broadcast WAL row and post-response fill commit independently outside any savepoint."""
        pending = self._pending_live
        self._pending_live = None
        if pending is None:
            return None
        beat, live_plan = pending
        live = self._live(ctx, beat, live_plan)
        if self._phase is not None and self._phase.get("m1") == ctx.m1:
            self._phase["live"] = live
        return live

    def after_minute(self, ctx) -> dict:
        """The rest of the minute, once the live orders are out: the scored rows stored, the paper trades booked, the books
        marked, the live mirror's bookkeeping, labels learned, the daily calibration, the hourly checks, state and status."""
        conn = ctx.conn
        ph = self._phase if self._phase is not None and self._phase["m1"] == ctx.m1 else None
        self._phase = None
        self._store_scored(conn)
        self._record_teacher_picks(ctx)
        out = {"minute": ctx.m1.isoformat(), "eligible": len(ctx.keys), "markets_active": ctx.n_rows // 2, "picks": ph["scored"]["picks"] if ph else 0}
        if ph is not None:
            books, beat = ph["books"], ph["beat"]
            if ph["tk"] is not None:
                tk = P.book_taker_entries(conn, ph["tk"]); mk = maker.book_plan(conn, ph["mk"])
                books["taker"].update(entered=tk["entered"], blocked=tk["blocked"])
                books["maker"].update(posted=len(mk["posted"]), canceled=mk["canceled"], replaced=mk["replaced"], resting=mk["resting"])
                out["stage"] = "trading"
            else:
                out["stage"] = "learning (not trading this minute)" if ctx.trade else "catching up"
            for arm, book in P.BOOKS.items():
                books[arm].update(P.mark(conn, book=book, quotes=ctx.quotes, ts=ctx.m1, beat_id=beat))
            out["books"] = books
            if ph["live"] is not None:
                out["live"] = {**ph["live"], **self._live_after(ctx, beat)}
        else:
            out["stage"] = "minute failed before its orders"
        learned = self._learn(conn, ctx)
        day = int(ctx.t_start // 86400)
        if self.last_day is None:
            self.last_day = day
        elif day > self.last_day:
            self.last_day = day; self._calibrate(conn, ctx.m1_epoch)
        drift = {k: float(self.bank.drift(j)[0]) if self.bank.learn.shape[0] > 1 else float(self.bank.drift()[0]) for j, k in enumerate(self.names)}
        out.update({"lines": self.lines["plastic"], "frozen_lines": self.lines["frozen"], "arms": self.arms, "drift": max(drift.values()) if drift else 0.0,
                    "drift_by_strategy": drift, "pending": len(self.pending), "learned": learned, "learning_frozen": self.learning_frozen, "frozen_strategies": self.frozen, "channels": self.cfg,
                    "bootstrap": self.boot_id, "device": str(self.fly.net.dev)})
        hour = int(ctx.m1_epoch // 3600)
        if self.last_hour is None:
            self.last_hour = hour
        elif hour > self.last_hour:
            self.last_hour = hour; self._hourly(conn, ctx.m1_epoch)
        self._write_capture()
        self._state_dirty = True
        if learned.get("keys"):
            with conn.cursor() as cur:
                cur.executemany("UPDATE kalshi_fly_scored SET label = %s, state = %s, resolved_at = now(), x = NULL WHERE ts = %s AND ticker = %s AND side = %s AND strategy = %s", learned.pop("keys"))
        if learned.get("rearmed"):
            with conn.cursor() as cur:
                cur.executemany("UPDATE kalshi_fly_scored SET due_ts = %s WHERE ts = %s AND ticker = %s AND side = %s AND strategy = %s", learned.pop("rearmed"))
        learned.pop("keys", None); learned.pop("rearmed", None)
        out["checks"] = self.last_checks; out["updated_at"] = datetime.now(timezone.utc).isoformat()
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()", (STATUS_KEY, json.dumps(out, default=str)))
        return out

    def _live(self, ctx, beat_id: int, plan: dict) -> dict:
        """The live mirror's orders of the minute (never wrapped in a multi-order savepoint so per-order WAL writes
        and already-executed live fills survive any later exception)."""
        missing = config.kalshi_live_prerequisites_missing()
        if missing:
            return {"stage": "live gated: " + ", ".join(missing)}
        if self.mirror is None:
            from .live import KalshiLiveMirror
            self.mirror = KalshiLiveMirror()
            record_event("info", "kalshi_live", "the Kalshi fly trades the subaccount", {"run_id": self.run_id, "subaccount": config.KALSHI_SUBACCOUNT})
        try:
            return self.mirror.orders(ctx, run_id=self.run_id, beat_id=beat_id, taker_entries=plan["taker_entries"], maker_plan=plan["maker"])
        except Exception as e:
            log.exception("kalshi live orders failed this minute")
            return {"stage": "live error", "error": f"{type(e).__name__}: {e}"[:300]}

    def _live_after(self, ctx, beat_id: int) -> dict:
        """The live mirror's bookkeeping of the minute, in its own savepoint."""
        if self.mirror is None:
            return {}
        try:
            with ctx.conn.transaction():
                return self.mirror.after(ctx, run_id=self.run_id, beat_id=beat_id)
        except Exception as e:
            log.exception("kalshi live bookkeeping failed this minute")
            return {"bookkeeping": f"failed: {type(e).__name__}: {e}"[:300]}

    def finish(self) -> None:
        try:
            self._write_state()
            self._state_dirty = False
        except Exception:
            log.exception("kalshi fly state write failed at finish")
        with transaction() as conn:
            conn.execute("UPDATE runs SET ended_at = now(), status = 'finished' WHERE run_id = %s", (self.run_id,))
        record_event("info", NAME, "kalshi fly session stopped", {"run_id": self.run_id, "minutes": self.beat_no})

    # ---- learning ----
    @staticmethod
    def _empty_stats() -> dict:
        return {"n": 0, "sum_delta": 0.0, "sum_abs": 0.0, "step": 0.0, "capped": 0, "unknown": 0}

    def _load_close_ts_map(self, conn, tickers: set[str]) -> dict[str, float]:
        """Load decision-time close anchors (falling back to ``close_time``) from ``kalshi_markets`` for tickers
        absent from ``ctx.metas`` so the 30-minute maker quiet window is never skipped."""
        if not tickers:
            return {}
        from .mature import time_anchor
        rows = conn.execute(
            "SELECT ticker, close_time, expected_expiration_time, early_close_condition, can_close_early "
            "FROM kalshi_markets WHERE ticker = ANY(%s)",
            (sorted(tickers),),
        ).fetchall()
        out: dict[str, float] = {}
        for r in rows:
            anchor = time_anchor(
                r.get("close_time"),
                r.get("expected_expiration_time"),
                r.get("early_close_condition"),
                can_close_early=bool(r.get("can_close_early")),
            )
            if anchor is None and r.get("close_time") is not None:
                anchor = r["close_time"].timestamp()
            if anchor is not None:
                out[str(r["ticker"])] = float(anchor)
        return out

    def _maker_filled(self, conn, ticker: str, side: str, t: float, x: np.ndarray, close_ts: float | None) -> bool:
        """Did the maker arm's bid for the row scored in minute ``t`` (inputs ``x``) fill over the order's life — the
        minutes after the decision, until ``KALSHI_MAKER_TTL_H`` later or ``KALSHI_MAKER_QUIET_MIN`` before close: the label's
        rule (kalshi/decisions.maker_filled) on the stream's minute extremes (strictly within ``(0, 100)``)."""
        if close_ts is None:
            close_ts = self._load_close_ts_map(conn, {ticker}).get(ticker)
        bid = float(x[KIDX["side_bid"]]); rest = float(maker_rest(bid, x[KIDX["side_ask"]]))
        end = t + 60.0 + config.KALSHI_MAKER_TTL_H * 3600.0
        if close_ts is not None:
            end = min(end, close_ts - config.KALSHI_MAKER_QUIET_MIN * 60.0)
        if end <= t + 60.0:
            return False
        if side == "yes":
            cols = (
                "min(yes_ask_low) FILTER (WHERE yes_ask_low > 0 AND yes_ask_low < 100) AS a, "
                "min(yes_sold_low) FILTER (WHERE yes_sold_low > 0 AND yes_sold_low < 100) AS s"
            )
        else:
            cols = (
                "100 - max(yes_bid_high) FILTER (WHERE yes_bid_high > 0 AND yes_bid_high < 100) AS a, "
                "100 - max(yes_bought_high) FILTER (WHERE yes_bought_high > 0 AND yes_bought_high < 100) AS s"
            )
        r = conn.execute(f"SELECT {cols} FROM kalshi_minutes WHERE ticker = %s AND ts > %s AND ts + interval '1 minute' <= %s",
                         (ticker, datetime.fromtimestamp(t, timezone.utc), datetime.fromtimestamp(end, timezone.utc))).fetchone()
        def _valid_px(v) -> float:
            if v is None:
                return math.nan
            fv = float(v)
            return fv if (math.isfinite(fv) and 0.0 < fv < 100.0) else math.nan
        return r is not None and bool(maker_filled(rest, bid, _valid_px(r["a"]), _valid_px(r["s"])))

    def _learn(self, conn, ctx) -> dict:
        now = ctx.m1_epoch
        tags = self.pending.pop_due(now, device=self.bank.dev)
        if tags is None:
            return {"n": 0}
        results = ctx.settled({tk for _, tk, _, _ in tags.keys})
        labels = np.full(len(tags.keys), np.nan); keep = np.zeros(len(tags.keys), bool); rearm = []
        rows = {}
        need = [(datetime.fromtimestamp(t, timezone.utc), tk, side, name) for t, tk, side, name in tags.keys]
        if need:
            for r in conn.execute("SELECT ts, ticker, side, strategy, x FROM kalshi_fly_scored WHERE (ts, ticker, side, strategy) IN (SELECT * FROM unnest(%s::timestamptz[], %s::text[], %s::text[], %s::text[]))",
                                  ([n[0] for n in need], [n[1] for n in need], [n[2] for n in need], [n[3] for n in need])).fetchall():
                rows[(r["ts"].timestamp(), r["ticker"], r["side"], r["strategy"])] = r["x"]
        missing_close_tks = {
            tk for _, tk, _, name in tags.keys
            if results.get(tk) in ("yes", "no")
            and self.arms[name] == "maker"
            and (ctx.metas.get(tk) is None or ctx.metas[tk].close_ts is None)
        }
        db_close_ts = self._load_close_ts_map(conn, missing_close_tks) if missing_close_tks else {}
        out_keys = []
        for i, (t, tk, side, name) in enumerate(tags.keys):
            res = results.get(tk)
            if res in ("yes", "no"):
                y = 1.0 if res == side else 0.0; labels[i] = y
                x = rows.get((t, tk, side, name)); arm = self.arms[name]; lab = None; filled = None
                if x is not None:
                    xa = np.asarray(x, dtype=np.float32)
                    meta = ctx.metas.get(tk)
                    c_ts = meta.close_ts if (meta is not None and meta.close_ts is not None) else db_close_ts.get(tk)
                    filled = self._maker_filled(conn, tk, side, t, xa, c_ts) if arm == "maker" else None
                    lab = arm_label(xa, y, arm, tk, filled)
                # Maker plasticity trains only on filled resting orders so it stays aligned with P(Y=1 | filled, X).
                keep[i] = (arm != "maker") or bool(filled)
                out_keys.append((lab, "resolved" if lab is not None else "unfilled", datetime.fromtimestamp(t, timezone.utc), tk, side, name))
            elif now - t > UNKNOWN_AFTER_S:
                out_keys.append((None, "unknown", datetime.fromtimestamp(t, timezone.utc), tk, side, name))
            else:
                rearm.append(i)
        for i, (t, tk, side, name) in enumerate(tags.keys):
            if i not in rearm:
                c = self.watch.get(tk, 0) - 1
                if c > 0:
                    self.watch[tk] = c
                else:
                    self.watch.pop(tk, None)
        rearmed = []
        if rearm:
            sub = tags.subset(np.isin(np.arange(len(tags.keys)), rearm))
            for j in sorted({int(s) for s in sub.s}):
                m = sub.s == j; ss = sub.subset(m)
                self.pending.push(ss.keys, ss.ts, now + REARM_S, ss.y_dn, ss.u0, ss.k, ss.w, s=j)
            rearmed = [(datetime.fromtimestamp(now + REARM_S, timezone.utc), datetime.fromtimestamp(t, timezone.utc), tk, side, name) for t, tk, side, name in sub.keys]
        held = [self.names.index(k) for k in self.frozen if k in self.names]
        w_pos = (tags.w[0] > 0).detach().cpu().numpy()
        learn = keep & w_pos
        if held:
            learn = learn & ~np.isin(np.asarray(tags.s), held)    # a strategy the rollback limit froze learns nothing
        n_learn = int(learn.sum()) if not self.learning_frozen else 0
        stats = {
            "n": n_learn,
            "resolved": int(sum(1 for k in out_keys if k[1] in ("resolved", "unfilled"))),
            "unknown": int(sum(1 for k in out_keys if k[1] == "unknown")),
            "rearmed": rearmed,
            "keys": out_keys,
            "waiting": len(rearm),
        }
        if keep.any():
            if self.learning_frozen or not learn.any():
                self.bank.decay_to(now)
            else:
                learn_sub = tags.subset(learn)
                self.bank.decay_to(now)
                y_pred = None
                bank_D = getattr(self.bank, "D", None)
                if bank_D is not None and bool((bank_D[0] != 0).any()):
                    learn_idx = np.flatnonzero(learn)
                    xs_learn = [rows.get(tags.keys[i]) for i in learn_idx]
                    if all(xv is not None for xv in xs_learn):
                        with torch.no_grad():
                            Xp = np.asarray(xs_learn, dtype=np.float32)[:, self.idx]
                            Y_p, u_p, k_p = self.fly.parts_all(Xp, D=bank_D[0])
                            yp_vals = []
                            for qi, j in enumerate(learn_sub.s):
                                jj = int(j)
                                yp_vals.append(self.fly.net.readout(Y_p[qi:qi + 1, jj], u_p[qi:qi + 1], k_p[qi:qi + 1], D=None, s=jj).reshape(-1)[0] / self.fly.net.scale)
                            y_pred = torch.stack(yp_vals).to(self.bank.dev).float()
                    else:
                        log.warning("kalshi fly _learn missing feature vector(s) for propagated y_pred; falling back to non-propagated pathway score")
                st = self.bank.update(learn_sub, torch.tensor(labels[learn], dtype=torch.float32), now, y_pred=y_pred)
                if st.get("n", 0) > 0 and "mean_delta" in st:
                    n_eff = int(st["n"])
                    stats["n"] = n_eff
                    stats.update(mean_delta=st["mean_delta"][0], mean_abs_delta=st["mean_abs_delta"][0], step=st["step"][0], capped=bool(st["capped"][0]))
                    h = self.hour_stats; h["n"] += n_eff; h["sum_delta"] += st["mean_delta"][0] * n_eff; h["sum_abs"] += st["mean_abs_delta"][0] * n_eff
                    h["step"] += st["step"][0]; h["capped"] += int(st["capped"][0])
                else:
                    stats["n"] = 0
                    if st.get("skipped_nonfinite"):
                        stats["skipped_nonfinite"] = int(st["skipped_nonfinite"])
        self.hour_stats["unknown"] += stats["unknown"]
        self.applied_through = now
        return stats

    def _record_teacher_picks(self, ctx) -> None:
        """Record teacher selector picks in ``after_minute`` (never ahead of live orders) with both per-row lockup
        duration and actual settlement due timestamp aligned to ``kalshi_fly_scored.due_ts``."""
        n = len(ctx.keys)
        if self.teacher is None or not n:
            return
        try:
            per_t = self.teacher.decide_all(ctx.X, K_COLS, np.full(n, ctx.t_start, dtype=np.float64))
            ttl_s = float(config.KALSHI_MAKER_TTL_H) * 3600.0
            for name in self.names:
                if name in per_t:
                    al = np.flatnonzero(per_t[name]["allow"])
                    if len(al):
                        lst = self.teacher_picks.setdefault(name, [])
                        arm_k = self.arms[name]
                        for i in al:
                            tk = str(ctx.keys[i][0])
                            lockup_hs = min(float(ctx.hold_s[i]), ttl_s) if arm_k == "maker" else float(ctx.hold_s[i])
                            meta = ctx.metas.get(tk)
                            due_ts = (meta.close_ts + LABEL_LAG_S) if (meta is not None and meta.close_ts is not None) else (float(ctx.t_start) + float(ctx.hold_s[i]) + LABEL_LAG_S)
                            lst.append((float(ctx.t_start), tk, max(lockup_hs, 60.0), float(due_ts)))
        except Exception:
            log.debug("kalshi teacher match tracking failed this minute", exc_info=True)

    def _score(self, conn, ctx) -> dict:
        n = len(ctx.keys); empty = {"taker": [], "maker": [], "picks": 0}
        if not n:
            return empty
        X = ctx.X[:, self.idx]
        bank_D = getattr(self.bank, "D", None)
        has_plastic_D = bool(bank_D is not None and bool((bank_D[0] != 0).any()))
        if has_plastic_D:
            # Propagate plastic KC→MBON weights end-to-end through MBON→…→DESCENDING
            Y_p, u_p, _k_p, H = self.fly.parts_all_h(X, D=bank_D[0])
            Y, u0, k = self.fly.parts_all(X)
        else:
            Y, u0, k, H = self.fly.parts_all_h(X)
            Y_p, u_p = Y, u0
        trig = self.fly.triggers(ctx.X, K_COLS)
        self._capture(H, trig, ctx.t_start); del H
        if not self.nu_set:
            wu = getattr(self, "_warmup_u0", None); wk = getattr(self, "_warmup_k", None)
            if wu is not None and wk is not None:
                wu.append(u0.detach().cpu()); wk.append(k.detach().cpu())
                if sum(len(x) for x in wu) >= 256:
                    self.bank.estimate_nu(Y[:, 0], torch.cat(wu).to(u0.device), torch.cat(wk).to(k.device))
                    wu.clear(); wk.clear(); self.nu_set = True
            else:
                self.bank.estimate_nu(Y[:, 0], u0, k); self.nu_set = True
        t = ctx.t_start; ts = datetime.fromtimestamp(t, timezone.utc); rows = []
        E = np.full((n, len(self.names)), -np.inf); Pm = np.full((n, len(self.names)), np.nan)
        for j, name in enumerate(self.names):
            loc = np.flatnonzero(trig[:, j])
            if not len(loc):
                continue
            li = torch.as_tensor(loc, device=Y.device); arm = self.arms[name]
            eff = torch.as_tensor(effective(ctx.X[loc], K_COLS, arm) / 100.0, device=Y.device, dtype=Y.dtype)
            with torch.no_grad():
                if has_plastic_D:
                    p = (self.fly.net.readout(Y_p[li, j], u_p[li], k[li], D=None, s=j) / self.fly.net.scale).clamp(0.0, 1.0)
                else:
                    p, _ = self.bank.predict(Y[li, j], u0[li], k[li], s=np.full(len(loc), j)); p = p[0].clamp(0.0, 1.0)
                fp = self.bank.frozen(Y[li, j], u0[li], s=np.full(len(loc), j)).clamp(0.0, 1.0)
                sc, fr = p - eff, fp - eff
            v, f = sc.float().cpu().numpy(), fr.float().cpu().numpy(); E[loc, j] = v; Pm[loc, j] = p.float().cpu().numpy()
            line, fline = self.lines["plastic"][name], self.lines["frozen"][name]
            due = [ctx.metas[ctx.keys[i][0]].close_ts + LABEL_LAG_S if ctx.metas.get(ctx.keys[i][0]) and ctx.metas[ctx.keys[i][0]].close_ts else t + ctx.hold_s[i] + LABEL_LAG_S for i in loc]
            rows += [(ts, ctx.keys[i][0], ctx.keys[i][1], name, ctx.X[i].tolist(), float(v[q]), float(f[q]), line, fline, datetime.fromtimestamp(due[q], timezone.utc), self.boot_id)
                     for q, i in enumerate(loc)]
            w = plastic.row_weights(sc[None], torch.tensor([line], dtype=sc.dtype, device=sc.device))
            # Push ALL triggered rows (including below-line rows with w=0) so every kalshi_fly_scored row
            # resolves out of 'pending' on settlement (avoiding left-censored calibration, blinded shadow governance,
            # unbounded DB growth, and restart OOM). PlasticBank.update only learns from w > 0 rows.
            for d_ in sorted(set(due)):
                qq = [q for q in range(len(loc)) if due[q] == d_]; ki = torch.as_tensor(loc[qq], device=Y.device)
                self.pending.push([(t, ctx.keys[loc[q]][0], ctx.keys[loc[q]][1], name) for q in qq], np.full(len(qq), t), float(d_), Y[ki, j], u0[ki], k[ki],
                                  w[:, torch.as_tensor(qq, device=w.device)], s=j)
                for q in qq:
                    tk = ctx.keys[loc[q]][0]; self.watch[tk] = self.watch.get(tk, 0) + 1
        self._scored_rows = rows                                 # stored by after_minute (_store_scored): no row write before the live orders
        self.fly.lines = dict(self.lines["plastic"]); self.fly.sizings = {k_: list(v) for k_, v in self.sizing["plastic"].items()}
        picks = {"taker": [], "maker": []}
        for arm in ("taker", "maker"):
            d = KF.kalshi_decide(self.fly, ctx.X, K_COLS, E, ctx.hold_s, only=arm, trig=trig)
            for i, sname in enumerate(d["strategy"]):
                if sname is None:
                    continue
                j = self.names.index(sname)
                picks[arm].append({"ticker": ctx.keys[i][0], "side": ctx.keys[i][1], "p": float(Pm[i, j]), "edge": float(d["score"][i]), "line": float(d["threshold"][i]),
                                   "table": d["tables"][i], "strategy": sname, "hold_s": float(ctx.hold_s[i])})
        return {**picks, "picks": len(picks["taker"]) + len(picks["maker"])}

    def _capture(self, H: torch.Tensor, trig: np.ndarray, t: float) -> None:
        """This minute's mean activity for the 3D view, kept for ``_write_capture`` after the live orders."""
        self._activity = None
        if not self.capture_ok:
            return
        try:
            sel = np.flatnonzero(trig.any(1)); n_c = int(len(sel))
            m = (H.index_select(0, torch.as_tensor(sel, device=H.device)) if n_c else H).mean(0)
            self._activity = (t, activity.quantise(m), int(len(trig)), n_c)
        except Exception:
            self.capture_ok = False
            log.exception("kalshi brain activity capture disabled for this session")

    def _write_capture(self) -> None:
        a, self._activity = self._activity, None
        if a is None or not self.capture_ok:
            return
        try:
            activity.write(kalshi_activity_dir(), a[0], a[1], n_rows=a[2], n_cand=a[3], connectome=self.connectome_name)
        except Exception:
            self.capture_ok = False
            log.exception("kalshi brain activity capture disabled for this session")

    def _store_scored(self, conn) -> None:
        rows, self._scored_rows = self._scored_rows, []
        if rows:
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO kalshi_fly_scored (ts, ticker, side, strategy, x, score, frozen_score, line, frozen_line, due_ts, bootstrap_id) "
                                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (ts, ticker, side, strategy) DO NOTHING", rows)

    # ---- daily and hourly ----
    def _resolved(self, conn, since: float, cols: str, name: str, include_unfilled: bool = False) -> list[dict]:
        if include_unfilled:
            return conn.execute(f"SELECT {cols} FROM kalshi_fly_scored WHERE state IN ('resolved', 'unfilled') AND bootstrap_id = %s AND strategy = %s AND COALESCE(due_ts, ts) >= %s ORDER BY ts",
                                (self.boot_id, name, datetime.fromtimestamp(since, timezone.utc))).fetchall()
        return conn.execute(f"SELECT {cols} FROM kalshi_fly_scored WHERE state = 'resolved' AND label IS NOT NULL AND bootstrap_id = %s AND strategy = %s AND COALESCE(due_ts, ts) >= %s ORDER BY ts",
                            (self.boot_id, name, datetime.fromtimestamp(since, timezone.utc))).fetchall()

    def _calibrate(self, conn, now: float) -> None:
        """Calibrate ONCE on the frozen shadow using ``config.KALSHI_FLY_CALIB_RULE`` (defaults to 'significance')
        and share the line/sizing across both plastic and frozen arms."""
        day = datetime.fromtimestamp(now, timezone.utc).date()
        rule = getattr(config, "KALSHI_FLY_CALIB_RULE", "significance")
        win_s = fly_calibrate.WINDOW_DAYS * 86400.0
        for name in self.names:
            allow_unfilled = (self.arms[name] == "maker")
            rows = self._resolved(conn, now - win_s, "ts, ticker, side, score, frozen_score, label, due_ts", name, include_unfilled=allow_unfilled)
            if not rows:
                continue
            ts = np.array([r["ts"].timestamp() for r in rows]); mint = np.array([r["ticker"] for r in rows])
            lab = np.array([float(r["label"]) if r["label"] is not None else math.nan for r in rows], dtype=np.float64)
            ttl_s = float(config.KALSHI_MAKER_TTL_H) * 3600.0
            raw_hold = np.array([max((r["due_ts"].timestamp() - r["ts"].timestamp()) if r["due_ts"] else 60.0, 60.0) for r in rows])
            hold = np.where(np.isfinite(lab), raw_hold, np.clip(np.minimum(raw_hold, ttl_s), 60.0, None)) if allow_unfilled else raw_hold
            if rule == "match" and self.teacher is not None:
                raw_tp = self.teacher_picks.get(name, [])
                def _due_of(p) -> float:
                    return float(p[3]) if len(p) >= 4 else (float(p[0]) + float(p[2]) + LABEL_LAG_S)
                # Keep picks settled within or after the calibration window; prune older entries.
                self.teacher_picks[name] = [p for p in raw_tp if _due_of(p) >= (now - win_s)]
                resolved_tickers = {str(r["ticker"]) for r in rows}
                tp = [
                    p for p in self.teacher_picks[name]
                    if (now - win_s) <= _due_of(p) <= now and str(p[1]) in resolved_tickers
                ]
                if tp:
                    t_ts = np.array([p[0] for p in tp], dtype=np.float64)
                    t_tk = np.array([p[1] for p in tp], dtype=object)
                    t_hs = np.array([max(p[2], 60.0) for p in tp], dtype=np.float64)
                    target = len(taken_idx(t_ts, t_tk, t_hs, np.arange(len(tp))))
                else:
                    target = 0
                cal = fly_calibrate.calibrate(ts, mint, hold, np.array([r["frozen_score"] for r in rows], dtype=np.float64), lab,
                                              prev_line=self.lines["frozen"][name], prev_sizing=self.sizing["frozen"][name],
                                              rule="match", target_trades=target, allow_unfilled=allow_unfilled, return_cap=None)
            else:
                if rule == "match" and self.teacher is None:
                    log.warning("kalshi fly _calibrate(%s): rule='match' requested but teacher selector is unavailable; falling back to 'significance'", name)
                eff_rule = rule if (rule in fly_calibrate.RULES and rule != "match") else "significance"
                cal = fly_calibrate.calibrate(ts, mint, hold, np.array([r["frozen_score"] for r in rows], dtype=np.float64), lab,
                                              prev_line=self.lines["frozen"][name], prev_sizing=self.sizing["frozen"][name],
                                              rule=eff_rule, allow_unfilled=allow_unfilled, return_cap=None)
            if cal.changed:
                record_event("info", NAME, f"{name} shared edge line {self.lines['frozen'][name]:.3f} → {cal.line:.3f}", {"trades": cal.trades, "mean": cal.mean, "total": cal.total})
            for arm in ("plastic", "frozen"):
                self.lines[arm][name], self.sizing[arm][name] = cal.line, cal.sizing
                conn.execute("INSERT INTO kalshi_fly_calibrations (day, arm, line, sizing, trades, total, mean, window_days) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                             "ON CONFLICT (day, arm) DO UPDATE SET line = EXCLUDED.line, sizing = EXCLUDED.sizing, trades = EXCLUDED.trades, total = EXCLUDED.total, mean = EXCLUDED.mean",
                             (day, f"{arm}:{name}", cal.line, json.dumps(cal.sizing), cal.trades, cal.total, cal.mean, fly_calibrate.WINDOW_DAYS))

    def _drift(self, j: int) -> float:
        return float(self.bank.drift(j)[0]) if self.bank.learn.shape[0] > 1 else float(self.bank.drift()[0])

    def _checks(self, conn, now: float) -> dict:
        out = {}
        ttl_s = float(config.KALSHI_MAKER_TTL_H) * 3600.0
        for j, name in enumerate(self.names):
            allow_unfilled = (self.arms[name] == "maker")
            rows = self._resolved(conn, now - gov.SHADOW_DAYS * 86400.0, "ts, ticker, side, score, line, frozen_score, frozen_line, label, due_ts, resolved_at",
                                  name, include_unfilled=allow_unfilled)
            if rows:
                ts = np.array([r["ts"].timestamp() for r in rows]); mint = np.array([r["ticker"] for r in rows])
                lab = np.array([float(r["label"]) if r["label"] is not None else math.nan for r in rows], dtype=np.float64)
                raw_hold = np.array([max((r["due_ts"].timestamp() - r["ts"].timestamp()) if r["due_ts"] else 60.0, 60.0) for r in rows])
                hold = np.where(np.isfinite(lab), raw_hold, np.clip(np.minimum(raw_hold, ttl_s), 60.0, None)) if allow_unfilled else raw_hold
                g = lambda c: np.array([r[c] for r in rows], dtype=np.float64)
                rp = gov.picks_returns(ts, mint, hold, g("score"), g("line"), lab); rf = gov.picks_returns(ts, mint, hold, g("frozen_score"), g("frozen_line"), lab)
                recent = np.array([(r["resolved_at"].timestamp() if r["resolved_at"] is not None else (r["due_ts"].timestamp() if r["due_ts"] is not None else r["ts"].timestamp())) for r in rows]) > now - gov.IC_HOURS * 3600.0
                out[name] = gov.check((rp, rf), (g("score")[recent], lab[recent]), self._drift(j), ic_frozen_rows=(g("frozen_score")[recent], lab[recent]))
            else:
                out[name] = gov.check(None, None, self._drift(j))
        return out

    def _hourly(self, conn, now: float) -> None:
        hour = datetime.fromtimestamp(math.floor(now / 3600) * 3600 - 3600, timezone.utc)
        checks = self._checks(conn, now); self.last_checks = checks
        h = self.hour_stats; first = checks.get(self.names[0]) or {}
        conn.execute("INSERT INTO kalshi_fly_updates (hour, n, mean_delta, mean_abs_delta, step, capped, drift, ic, detail) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (hour) DO NOTHING",
                     (hour, h["n"], h["sum_delta"] / h["n"] if h["n"] else None, h["sum_abs"] / h["n"] if h["n"] else None, h["step"], h["capped"],
                      max((c["drift"] for c in checks.values()), default=0.0), first.get("ic"), json.dumps({"unknown": h["unknown"], "checks": checks}, default=str)))
        self.hour_stats = self._empty_stats()
        good = not any(c["triggers"] for c in checks.values())
        sid = self._snapshot(conn, now, good, checks)
        for name, c in checks.items():
            if c["triggers"] and now >= self.checks_paused_until.get(name, 0.0) and not self.learning_frozen and name not in self.frozen:
                self._rollback(conn, now, c, sid, name=name)
        self._prune(conn, now)
        activity.prune(kalshi_activity_dir(), now - activity.KEEP_S)

    def _snapshot(self, conn, now: float, good: bool, checks: dict) -> int:
        d = kalshi_fly_state_dir(); d.mkdir(parents=True, exist_ok=True)
        path = d / f"snap_{datetime.fromtimestamp(now, timezone.utc).strftime('%Y%m%dT%H%M')}.pt"
        lines_py = {arm: {k: float(v) for k, v in ld.items()} for arm, ld in self.lines.items()}
        model_io.torch_save({"bank": self.bank.state(), "bootstrap_id": self.boot_id, "lines": lines_py, "sizing": self.sizing}, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        note = {"bootstrap_id": self.boot_id, "data": KF.KALSHI_FLY_VERSION, "good": good, "checks": checks, "drift": max((c["drift"] for c in checks.values()), default=0.0),
                "ic24": {k: c.get("ic") for k, c in checks.items()}}
        return int(conn.execute(
            "INSERT INTO brain_snapshots (run_id, path, sha256, kind, note) VALUES (%s,%s,%s,%s,%s) RETURNING id",
            (self.run_id, str(path), sha, SNAP_KIND, json.dumps(note, default=str)),
        ).fetchone()["id"])

    def _commands(self, conn, now: float) -> None:
        r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (COMMAND_KEY,)).fetchone()
        if not r or not r["value"]:
            return
        v = r["value"] if isinstance(r["value"], dict) else json.loads(r["value"])
        conn.execute("DELETE FROM ui_settings WHERE key = %s", (COMMAND_KEY,))
        cmd = v.get("cmd")
        try:
            age = datetime.now(timezone.utc).timestamp() - datetime.fromisoformat(v["at"]).timestamp()
        except (KeyError, TypeError, ValueError):
            age = 0.0
        if age > COMMAND_MAX_AGE_S:          # queued while the engine was down: an operator's click must not land days later
            record_event("warning", NAME, f"ignored a stale operator command {cmd!r} ({age / 60:.0f} min old)")
            return
        if cmd == "pause":
            self.learning_frozen = True; record_event("info", NAME, "learning paused by the operator")
        elif cmd == "resume":
            self.learning_frozen = False; self.frozen = []; self.rollbacks = {}; record_event("info", NAME, "learning resumed by the operator")
        elif cmd == "rollback":
            for j, name in enumerate(self.names):
                self._rollback(conn, now, {"triggers": ["operator"], "drift": self._drift(j)}, None, count=False, name=name)

    def _rollback(self, conn, now: float, checks: dict, from_sid: int | None, count: bool = True, name: str | None = None) -> None:
        name = name or self.names[0]; j = self.names.index(name); cols = self.bank.learn[j]
        target = None
        target_bank = None
        for r in conn.execute("SELECT id, path, sha256, note, ts FROM brain_snapshots WHERE kind = %s AND ts <= %s ORDER BY id DESC",
                              (SNAP_KIND, datetime.fromtimestamp(now - ROLLBACK_MIN_AGE_S, timezone.utc))).fetchall():
            try:
                n = json.loads(r["note"] or "{}")
            except ValueError:
                continue
            ok = n.get("good") or not ((n.get("checks") or {}).get(name) or {}).get("triggers")
            if not (ok and n.get("bootstrap_id") == self.boot_id and Path(r["path"]).exists()):
                continue
            try:
                loaded = model_io.torch_load(
                    r["path"],
                    map_location="cpu",
                    expected_sha256=r.get("sha256"),
                    allow_root=config.BRAIN_DIR,
                )
                st = loaded["bank"]
                if not isinstance(st, dict) or "D" not in st:
                    raise ValueError("snapshot missing bank['D']")
                target = r
                target_bank = st
                break
            except Exception as e:
                log.warning("kalshi fly rollback skipping invalid/untrusted snapshot #%s (%s): %s", r["id"], r["path"], e)
                record_event(
                    "warning", NAME,
                    f"skipped unreadable/untrusted rollback snapshot #{r['id']}: {type(e).__name__}",
                    {"snapshot_id": int(r["id"]), "error": str(e)[:200]},
                )
                continue
        if target is not None and target_bank is not None:
            snap = plastic.PlasticBank(self.fly.net, [(0.0, math.inf)], KF.SCALE, learn=self.bank.learn.cpu().numpy(), read=self.bank.read.cpu().numpy())
            snap.D = torch.zeros_like(snap.D); snap.D[:, snap.mask.bool()] = target_bank["D"].to(snap.dev).float()
            self.bank.D[0][:, cols] = snap.D[0][:, cols]
        else:
            self.bank.D[0][:, cols] = 0.0
        self.checks_paused_until[name] = now + ROLLBACK_PAUSE_S
        self.rollbacks[name] = [t for t in self.rollbacks.get(name, []) if t > now - ROLLBACK_WINDOW_S] + ([now] if count else [])
        conn.execute("INSERT INTO kalshi_fly_rollbacks (reason, checks, from_snapshot, to_snapshot) VALUES (%s,%s,%s,%s)",
                     (f"{name}: " + ", ".join(checks["triggers"]), json.dumps(checks, default=str), from_sid, target["id"] if target is not None else None))
        record_event("warning", NAME, f"{name} channel rolled back ({', '.join(checks['triggers'])})", {"to_snapshot": target["id"] if target is not None else "bootstrap (D = 0)", "checks": checks})
        if count and len(self.rollbacks[name]) >= ROLLBACK_LIMIT:
            self.frozen = sorted(set(self.frozen) | {name})       # this strategy's learning only: the others keep learning
            from . import pipeline
            pipeline.request_run(fly=True, reason=f"{name}: {len(self.rollbacks[name])} rollbacks in 7 days", segment=self.segment)
            record_event("error", NAME, f"{name} learning frozen after {len(self.rollbacks[name])} rollbacks in 7 days; re-bootstrap requested",
                         {"rollbacks": self.rollbacks, "frozen": self.frozen})

    def _prune(self, conn, now: float) -> None:
        rows = conn.execute("SELECT id, path, ts FROM brain_snapshots WHERE kind = %s AND ts < %s ORDER BY ts DESC",
                            (SNAP_KIND, datetime.fromtimestamp(now - SNAP_HOURLY_DAYS * 86400.0, timezone.utc))).fetchall()
        kept: set = set(); drop = []
        for r in rows:
            d = r["ts"].date()
            if d in kept:
                drop.append(r)
            else:
                kept.add(d)
        for r in drop:
            conn.execute("DELETE FROM brain_snapshots WHERE id = %s", (r["id"],))
            try:
                Path(r["path"]).unlink(missing_ok=True)
            except OSError:
                pass
        conn.execute("DELETE FROM kalshi_fly_scored WHERE state <> 'pending' AND ts < %s", (datetime.fromtimestamp(now - SCORED_KEEP_DAYS * 86400.0, timezone.utc),))
