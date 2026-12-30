"""The plastic fly: trading its own book (``paper_fly``) on the minute engine and learning from the market every minute.

It starts racing in paper as soon as a current, network-healthy bootstrap exists (``train/fly_selector.latest_paper_admissible``):
the deployed selector holds the live seat by default, and the fly earns the live seat only by beating the selector over
``HANDOVER_DAYS`` and ``HANDOVER_MIN_TRADES`` (``_handover_check``). When a replay verdict exists for a strategy
(``train/fly_replay.verdict``), its chosen configuration (α, half-life) sets that strategy's mushroom-body learning rate
and forgetting; otherwise conservative online defaults (``DEFAULT_PLASTIC_ALPHA``, ``DEFAULT_PLASTIC_HALF_LIFE_DAYS``)
apply. Each minute (agent/minute_engine.py), live money first (CLAUDE.md): the seat holder's ``on_minute`` runs before
any paper book, and ``after_minute`` runs once every chain's live orders are out.

1. bars: minute start, open, close and exit cost of every traded mint with a pending tag feed the label resolver;
2. scoring: with the teacher gate on, ``on_minute`` takes the teacher's decision from one pass of its stack and the fly
   scores only the rows the teacher would trade, its learned veto's input (``_decide``); every eligible row's plastic and
   shadow score and its tag wait for ``after_minute`` (``_score`` on the same pass). Ungated, or at a session's first
   scored minute (the readout's ν, the fill pathways need every row), ``on_minute`` scores and tags every row (``_score``).
   Only minutes at or above the line teach it (brain/plastic.py);
3. trading (``on_minute``; fresh stream, trade minutes): the race rules (``agent/paper_trading.py``) at the plastic line
   and sizing plan the paper book's minute, and the wallet's orders go out on the seat holder's decision (agent/fly_live.py,
   rh/live.py; the wallet's scheduled sales left at the minute boundary, agent/live_first.py): the fly's once it holds the
   seat; before that (LIVE_WITHOUT_HANDOVER) the selector's -- the fly's learned veto binds only its paper book, which is
   what its race measures;
4. after the live orders (``after_minute``): the scored rows stored (``fly_scored``: pending rows keep the feature
   vector, so tags survive restarts; a row the selector would trade keeps it after it resolves too, with its outcome,
   for ``PICKS_KEEP_DAYS``: the examples a bad-coin veto learns and is judged on), the paper trades booked, then outcomes:
   tags whose exit minute has now been seen
   teach the mushroom body's outcome pathway what the row made -- the book's realized return when it traded the row,
   else its label (``resolve_label``, exactly as ``train/decisions.build`` labels a row); a row the wallet bought too
   then teaches the fill pathway what the real fills added (live realized − outcome) once its live position has closed
   (``fly_scored`` state 'awaiting_fill' until then); a row with neither outcome nor label is dropped;
5. calibration: at the first minute of each UTC day, the line and sizing of the plastic fly and of its frozen shadow
   (the bootstrap, D = 0) from their scores of the minutes resolved in the last seven days (``train/fly_calibrate.py``).

Hourly: learning statistics (``fly_updates``), a snapshot of the plastic state (kind 'fly_plastic'; hourly for 7 days,
then one per day), the rollback checks (``train/fly_governance.py``: they judge what learning did, against the frozen
shadow; a rollback restores the newest good snapshot at least a day old, or D = 0, pauses the checks a day, and the
third within 7 days freezes that strategy's learning -- not the other strategies' -- and requests a re-bootstrap), and,
every ``SEAT_REVIEW_HOURS``, the seat review: the paper book that made more over the window leads, the other keeps
racing (``_handover_check``). The state file ``data/brain/plastic/state.pt`` is written atomically every minute, before
tags are marked resolved: on restart, pending tags at or before its watermark count as applied.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import tempfile
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .. import config, markets
from ..brain import activity, device as brain_device, plastic
from ..brain.connectome import current_connectome_path
from ..db.apilog import record_event
from ..db.connection import transaction
from ..execution import ledger
from ..execution.broker_paper import PaperBroker
from ..ops.reset import activity_dir, fly_state_dir
from ..train import fly_calibrate, fly_governance as gov, fly_selector, model_io, selector, strategies
from ..train.decisions import X_COLS
from . import handover, live_first, live_mirror, paper_trading, rails, rising_clean

log = logging.getLogger(__name__)
BOOK, KIND = "paper_fly", "fly"            # the Solana book's names (another chain's book takes its own from fly_trader/markets)
BAR_KEEP = 270               # minutes of bars kept per watched mint (the longest strategy hold, 240, + next-open window + margin)
NEXT_OPEN_S = 120.0          # entry at the next traded minute's open when it comes within two minutes (decisions.build)
JUMP = 50.0
LABEL_LAG_S = 120.0          # a row teaches a minute after its exit minute, when the book has sold it
OUTCOME_WAIT_S = 600.0       # a traded row whose book position is still open waits up to this long past its hold, else its label
SEAT_TIE = handover.SEAT_TIE   # the seat review: books within 0.25 points of return per SOL staked are tied (the holder keeps the lead)
FILL_RETRY_S = 60.0          # a row whose live position is still open is looked at again a minute later
FILL_WAIT_S = 4 * 3600.0     # ... until this long after its hold (a live position unsold 3 h past its hold is a dead-bag)
FILL_IC_DAYS, FILL_IC_MIN = 7, 30   # the fill pathway's check: its predictions against the fills it learned
ROLLBACK_PAUSE_S, ROLLBACK_LIMIT, ROLLBACK_WINDOW_S, ROLLBACK_MIN_AGE_S = 86400.0, 3, 7 * 86400.0, 86400.0
SNAP_HOURLY_DAYS, SCORED_KEEP_DAYS = 7, 35
PICKS_KEEP_DAYS = 365      # a row the selector would trade (teacher_allow) keeps its features and outcome this long: a bad-coin veto trains on them
# resolving a scored row: its features go, unless the selector would trade it (or it still waits for its live fill)
RESOLVE_SQL = "UPDATE fly_scored SET state = 'resolved', resolved_at = now(), x = CASE WHEN teacher_allow THEN x END WHERE ts = %s AND mint = %s AND strategy = %s"
LABEL_SQL = ("UPDATE fly_scored SET label = %s, state = %s, outcome = %s, resolved_at = now(), x = CASE WHEN %s = 'awaiting_fill' OR teacher_allow THEN x END "
             "WHERE ts = %s AND mint = %s AND strategy = %s")
FILL_SQL = "UPDATE fly_scored SET fill = %s, state = 'resolved', resolved_at = now(), x = CASE WHEN teacher_allow THEN x END WHERE ts = %s AND mint = %s AND strategy = %s"


def prune_scored(conn, now: float) -> None:
    """Resolved scored rows older than ``SCORED_KEEP_DAYS`` go; the selector's would-be trades (teacher_allow) stay for
    ``PICKS_KEEP_DAYS`` with their features and outcomes."""
    keep = datetime.fromtimestamp(now - SCORED_KEEP_DAYS * 86400.0, timezone.utc); picks = datetime.fromtimestamp(now - PICKS_KEEP_DAYS * 86400.0, timezone.utc)
    conn.execute("DELETE FROM fly_scored WHERE state <> 'pending' AND ts < %s AND (NOT COALESCE(teacher_allow, false) OR ts < %s)", (keep, picks))
COMMAND_KEY = "fly_command"
COMMAND_MAX_AGE_S = 600.0          # an operator command older than this (queued while the engine was down) is dropped
_MPS_LOCK = threading.Lock()       # Apple Silicon MPS is not thread-safe across concurrent chain live phases


def _chain_kw(fn, chain: str | None) -> dict:
    """Pass ``chain=chain`` when ``chain`` is known and ``fn`` accepts a ``chain`` keyword (or ``**kwargs``). When ``fn`` delegates to
    ``strategies.decide_all`` (``strategies.decide`` or ``fly_selector.teacher_scores``), also verifies
    ``strategies.decide_all`` accepts ``chain`` so test stubs that monkeypatch ``decide_all`` without ``chain``
    stay compatible while production always forwards ``chain``."""
    if chain is None:
        return {}
    def _accepts_chain(target) -> bool:
        params = inspect.signature(target).parameters
        return "chain" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not _accepts_chain(fn):
        return {}
    if fn in (strategies.decide, fly_selector.teacher_scores) and not _accepts_chain(strategies.decide_all):
        return {}
    return {"chain": chain}


def _load_fly_verified(boot: dict):
    """Load a fly bootstrap passing ``expected_sha256`` when supported by ``fly_selector.load``."""
    fn = fly_selector.load
    params = inspect.signature(fn).parameters
    if "expected_sha256" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(boot["path"], expected_sha256=boot.get("sha256"))
    return fn(boot["path"])


def _torch_load_verified(path: str | Path, *, expected_sha256: str | None = None, allow_root: Path | None = None):
    """Load checkpoint via ``model_io.torch_load`` enforcing ``expected_sha256`` and ``allow_root`` containment."""
    p = Path(path).resolve()
    fn = model_io.torch_load
    params = inspect.signature(fn).parameters
    if "expected_sha256" in params and "allow_root" in params:
        kw = {"expected_sha256": expected_sha256, "allow_root": allow_root}
        if "map_location" in params:
            kw["map_location"] = "cpu"
        return fn(p, **kw)
    if allow_root is not None:
        root = Path(allow_root).resolve()
        if not p.is_relative_to(root):
            raise model_io.UnsafeModel(f"refusing to load checkpoint outside {root}: {p}")
    if expected_sha256:
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual.lower() != str(expected_sha256).lower():
            raise model_io.UnsafeModel(f"checkpoint sha256 mismatch for {p.name}: expected {expected_sha256[:12]}, got {actual[:12]}")
    return fn(p)


def send_command(cmd: str, chain: str = "sol") -> None:
    """Queue an operator command for ``chain``'s running fly (applied at its next minute): 'pause', 'resume' or 'rollback'."""
    assert cmd in ("pause", "resume", "rollback"), cmd
    key = markets.for_chain(chain).fly_command_key
    with transaction() as conn:
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                     (key, json.dumps({"cmd": cmd, "at": datetime.now(timezone.utc).isoformat(), "chain": chain})))


def resolve_label(bars: list, t: float, horizon_s: float) -> float | None:
    """Net return of a row scored at minute start ``t`` from the mint's bars [(minute start, open, close, exit cost)]
    in time order — ``decisions.build``'s ``fwd_pess``: entry at the next traded minute's open when it comes within
    ``NEXT_OPEN_S`` (else the close), exit at the last close at or before ``t + horizon_s``, the one-side exit cost at
    both ends. None when the row's own bar is missing, a price is not positive, or the exit minute jumped 50× from the
    one before (the archive drops such exits)."""
    rows = [b for b in bars if b[0] >= t]
    if not rows or rows[0][0] != t:
        return None
    j = 0
    for i, b in enumerate(rows):
        if b[0] <= t + horizon_s:
            j = i
        else:
            break
    entry = rows[1][1] if len(rows) > 1 and rows[1][0] - t <= NEXT_OPEN_S and rows[1][1] else rows[0][2]
    exit_px = rows[j][2]
    if not entry or entry <= 0 or not exit_px or exit_px <= 0:
        return None
    if j > 0 and rows[j - 1][2] and not (1 / JUMP <= exit_px / rows[j - 1][2] <= JUMP):
        return None
    return float(exit_px / entry * (1 - rows[0][3]) * (1 - rows[j][3]) - 1)


chain_passed = handover.chain_passed


DEFAULT_PLASTIC_ALPHA = 1e-4              # conservative fallback learning rate when replay has not tuned a strategy yet
DEFAULT_PLASTIC_HALF_LIFE_DAYS = 7.0      # conservative fallback forgetting half-life (days)


def try_start(live: bool = False, chain: str = "sol", brain: "FlyBook | None" = None) -> tuple["FlyBook | None", str]:
    """A FlyBook for ``chain`` when a current, network-healthy bootstrap exists so it can race the selector in paper,
    else (None, why). The selector holds the live seat by default and the fly can only earn live money by beating it in
    the live handover race, so a missing or non-passing historical replay does not block paper racing; when a replay
    verdict exists its tuned (alpha, half-life) per strategy are still used, else conservative online defaults apply.
    Permanent multi-chain rule (2026-12-08): each chain loads its own replay verdict and its own FlyNet bootstrap."""
    from ..train import fly_replay
    with transaction() as conn:
        boot = fly_selector.latest_paper_admissible(conn, chain=chain)
    if boot is None:
        return None, f"no current healthy {markets.for_chain(chain).name} fly bootstrap yet — once history is ready, the Trainer creates one automatically"
    v = fly_replay.verdict(chain) or {}
    try:
        return FlyBook(boot, v, live=live, chain=chain, brain=brain), "ok"
    except Exception as e:
        log.exception("fly book failed to start (%s)", chain)
        return None, f"fly book failed to start: {type(e).__name__}: {e}"


def no_teacher(n: int) -> dict:
    """The decision when the teacher gate is on (FLY_TEACHER_GATE) but the fly's teacher could not be loaded: no row is
    allowed, each recorded with why. A fresh install once lost the teacher's snapshot id (ops/release.remap_teacher)."""
    return {"strategy": np.full(n, None, dtype=object), "score": np.full(n, -1.0), "hold_s": np.zeros(n), "threshold": np.full(n, np.inf),
            "tables": [[] for _ in range(n)], "allow": np.zeros(n, bool),
            "reason": np.full(n, "fail closed: the fly's teacher (the selector that taught it) is not loaded", dtype=object)}


class FlyBook:
    def __init__(self, boot: dict, verdict: dict, live: bool = False, chain: str = "sol", brain: "FlyBook | None" = None):
        self.live = live; self.done = False
        self._phase: dict | None = None; self._scored_rows: list = []; self._activity: tuple | None = None   # the live phase's, written after it
        self._live_pass: tuple | None = None     # (minute, teacher decision, teacher scores) the live phase decided on (_decide)
        self.verdict = verdict
        self.chain = chain; self.market = markets.for_chain(chain); self.brain = brain
        self.name = "fly" if chain == "sol" else f"fly_{chain}"
        self.BOOK = self.market.fly_book; self.KIND = self.name; self.status_key = self.market.fly_status_key
        self.command_key = self.market.fly_command_key
        self.state_path = fly_state_dir() / ("state.pt" if chain == "sol" else f"state_{chain}.pt")
        self._load_bootstrap(boot)
        self.run_id = str(uuid.uuid4()); self.beat_no = 0; self.broker = PaperBroker(self.BOOK)
        with transaction() as conn:
            conn.execute("INSERT INTO runs (run_id, kind, config, brain_snapshot_id, status) VALUES (%s,%s,%s,%s,'running')",
                         (self.run_id, self.KIND, json.dumps({"channels": self.cfg, "book": self.BOOK, "chain": chain}, default=str), self.boot_id))
            self._restore_tags(conn)
            self.has_seat = handover.state(conn, chain) is not None     # whose decision the wallet trades (on_minute); refreshed after each minute's live orders
            self.rising_live = self.market.has("rising_clean") and rising_clean.wallet_doubles(conn)   # the wallet doubles rising + clean picks; refreshed the same way
        record_event("info", "fly", "fly session started", {"run_id": self.run_id, "bootstrap": self.boot_id, "channels": self.cfg, "lines": self.lines["plastic"],
                                                            "pending": len(self.pending), "learning_frozen": self.learning_frozen})
        log.info("fly session: bootstrap %d on %s, channels %s, lines %s, %d pending tags", self.boot_id, brain_device.describe(self.fly.net.dev), self.cfg,
                 self.lines["plastic"], len(self.pending))

    # ---- model and state ----
    def _apply_plastic_init(self) -> bool:
        """Initialise nu and fill pathways deterministically from the bootstrap's large-sample calibration if present."""
        pi = getattr(self.fly, "plastic_init", None)
        if not (pi and pi.get("nu")):
            return False
        self.bank.nu = float(pi["nu"])
        self.nu_set = True
        if config.FLY_FILL_PATHWAY and pi.get("fill") is not None:
            fm = torch.as_tensor(pi["fill"], dtype=torch.bool, device=self.bank.dev)
            if tuple(fm.shape) == tuple(self.bank.fill.shape):
                self.bank.fill = fm & self.bank.learn
                if pi.get("nu_fill") is not None and len(pi["nu_fill"]) == self.bank.nu_fill.shape[0]:
                    self.bank.nu_fill = torch.as_tensor(pi["nu_fill"], dtype=torch.float32, device=self.bank.dev)
                for s_k, rho in (pi.get("outcome_rate_x") or {}).items():
                    s_i = int(s_k)
                    if 0 <= s_i < self.bank.learn.shape[0]:
                        self.bank.alpha[:, self.bank.learn[s_i] & ~self.bank.fill[s_i]] *= float(rho)
                        if hasattr(self.bank, "_fill_rate_x") and s_i < len(self.bank._fill_rate_x):
                            self.bank._fill_rate_x[s_i] = float(rho)
                self._channel_rates(outcome=False)
                self.fill_choice = False
        return True

    @staticmethod
    def _chain_cfg(verdict: dict | None, chain: str, names: list[str]) -> dict[str, tuple[float, float | None]]:
        """Resolve per-strategy (alpha, half_life_days) for ``chain`` from its own chain verdict first (so a chain
        that fell back to frozen runs alpha=0 while another chain may run plastic), else legacy top-level verdict,
        falling back to conservative online plasticity ``(DEFAULT_PLASTIC_ALPHA, DEFAULT_PLASTIC_HALF_LIFE_DAYS)``
        whenever no replay verdict exists or a strategy was not covered by the replay."""
        v = verdict or {}
        ch_v = (v.get("chains") or {}).get(chain) or {}
        per = ch_v.get("per_strategy") or v.get("per_strategy")
        if isinstance(per, dict) and per:
            out: dict[str, tuple[float, float | None]] = {}
            for k in names:
                entry = per.get(k)
                if isinstance(entry, dict) and "alpha" in entry:
                    a = float(entry["alpha"] or 0.0)
                    if "half_life_days" in entry:
                        hl = entry["half_life_days"]
                    elif a > 0.0 and isinstance(entry.get("chosen"), dict):
                        hl = entry["chosen"].get("half_life_days")
                    else:
                        hl = None
                    out[k] = (a, hl)
                else:
                    out[k] = (DEFAULT_PLASTIC_ALPHA, DEFAULT_PLASTIC_HALF_LIFE_DAYS)
            return out
        if "alpha" in ch_v:
            a, h = float(ch_v["alpha"] or 0.0), ch_v.get("half_life_days")
        elif "alpha" in v:
            a, h = float(v["alpha"] or 0.0), v.get("half_life_days")
        else:
            a, h = DEFAULT_PLASTIC_ALPHA, DEFAULT_PLASTIC_HALF_LIFE_DAYS
        return {k: (a, h) for k in names}

    def _load_bootstrap(self, boot: dict | None, *, preloaded: dict | None = None) -> None:
        b = self.brain
        if b is not None:        # another chain's book: shares the read-only FlyNet weights/lock, owns its own plastic memory & governance
            self.boot_id = b.boot_id; self.fly = b.fly; self.connectome_name = b.connectome_name; self.capture_ok = True
            self.fly_lock = b.fly_lock                       # the chains' live phases run at once: one model, one at a time
            self.teacher_models = b.teacher_models; self.idx = b.idx; self.names = b.names; self.holds = b.holds; self.H = b.H
            self._follow_deployed(initial=True)              # the gate: this chain's own selector (each chain its own, 2026-11-28)
            self.cfg = self._chain_cfg(self.verdict, self.chain, self.names)
            self.alpha = self.cfg[self.names[0]][0]; self.half_life = float(self.cfg[self.names[0]][1]) if self.cfg[self.names[0]][1] is not None else math.inf
            net = self.fly.net
            self.bank = plastic.PlasticBank(net, [(self.alpha, self.half_life)], fly_selector.SCALE, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
            self._channel_rates()
        else:
            self.boot_id = int(boot["id"])
            if preloaded is not None:
                self.fly = preloaded["fly"]
                self.connectome_name = preloaded["connectome_name"]
                self.teacher_models = preloaded["teacher_models"]
                if preloaded.get("teacher_live") is not None:
                    self.teacher_live = preloaded["teacher_live"]
                    self.teacher_groups = set(preloaded.get("teacher_groups") or ())
                    self.gate_sid = preloaded.get("gate_sid")
            else:
                self.fly = _load_fly_verified(boot)
                try:
                    self.connectome_name = current_connectome_path().name       # stamped on the activity files the console draws
                except Exception:
                    self.connectome_name = ""
                self.teacher_models = self._teacher_models(boot)
            self.fly_lock = _MPS_LOCK if self.fly.net.dev.type == "mps" else getattr(self, "fly_lock", None) or threading.Lock()
            self.capture_ok = True
            self.idx = np.asarray([X_COLS.index(c) for c in self.fly.cols], dtype=int)
            self.names = list(self.fly.strategies); self.holds = {k: float(self.fly.rules[k]["hold_min"]) * 60.0 for k in self.names}
            self.H = max(self.holds.values())
            if preloaded is not None and "deployed_gate" in preloaded:
                FlyBook._apply_deployed_gate(self, preloaded["deployed_gate"], initial=True)
            else:
                self._follow_deployed(initial=True)                  # the gate: the selector the selector book trades
            self.cfg = self._chain_cfg(self.verdict, self.chain, self.names)
            self.alpha = self.cfg[self.names[0]][0]; self.half_life = float(self.cfg[self.names[0]][1]) if self.cfg[self.names[0]][1] is not None else math.inf
            net = self.fly.net
            self.bank = plastic.PlasticBank(net, [(self.alpha, self.half_life)], fly_selector.SCALE, learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy())
            self._channel_rates()
        self.pending = plastic.PendingTags(net.n_kc, net.k_active)
        self.pending_fill = plastic.PendingTags(net.n_kc, net.k_active); self.fill_base: dict[tuple, float] = {}    # rows waiting for their live fill: their outcome
        self._tag_holds: dict[tuple, float] = {}                 # per-tag active hold horizon (tracks live selector hold overrides when gated)
        self._tag_x: dict[tuple, np.ndarray] = {}                # compact feature slice per pending tag for capture-time outcome-only e2e y_pred
        self._warmup_u0: list = []; self._warmup_k: list = []    # fallback row buffer if a legacy checkpoint lacks bootstrap plastic_init
        self.fill_choice = False
        self.bars: dict[str, deque] = {}; self.watch: dict[str, int] = {}
        own = {k: self.fly.line_for(k, self.chain) for k in self.names}; own_s = {k: list(self.fly.sizing_for(k, self.chain)) for k in self.names}
        if config.FLY_SCORE == "teacher" and self.teacher_live:   # it scores on its teacher's scale: it starts on its teacher's lines and bands
            ts_ = self.teacher_live.get("strategies") or {}
            own = {k: float(ts_[k]["line"]) if k in ts_ else v for k, v in own.items()}
            own_s = {k: list(ts_[k].get("sizing") or v) if k in ts_ else v for k, v in own_s.items()}
        self.lines = {"plastic": dict(own), "frozen": dict(own)}
        self.sizing = {"plastic": {k: list(v) for k, v in own_s.items()}, "frozen": {k: list(v) for k, v in own_s.items()}}
        self.applied_through = -math.inf; self.learning_frozen = False; self.checks_paused_until = {k: 0.0 for k in self.names}
        self.frozen: list[str] = []          # strategies whose learning the rollback limit froze (learning_frozen: the operator's pause, all)
        self.race_started_at: float | None = None; self.last_day: int | None = None; self.last_hour: int | None = None
        self.rollbacks: dict = {k: [] for k in self.names}; self.nu_set = False; self.hour_stats = self._empty_stats(); self.last_checks: dict = {}
        s = self._read_state()
        if s and s.get("bootstrap_id") == self.boot_id and s.get("cfg") == self.cfg and s.get("score", "own") != config.FLY_SCORE:
            self._archive_state(s)                               # learned under another scoring: it starts from its bootstrap
            s = None
        if s and s.get("bootstrap_id") == self.boot_id and s.get("cfg") == self.cfg:
            if s.get("bank") is not None:
                self.bank.load_state(s["bank"])
                self.nu_set = True
            self.lines, self.sizing = s["lines"], s["sizing"]
            self.applied_through, self.learning_frozen, self.checks_paused_until = s["applied_through"], s["learning_frozen"], s["checks_paused_until"]
            self.frozen = [k for k in s.get("frozen") or [] if k in self.names]
            self.race_started_at, self.last_day, self.last_hour, self.rollbacks = s["race_started_at"], s["last_day"], s["last_hour"], s["rollbacks"]
        elif s:
            if s.get("bootstrap_id") == self.boot_id:
                self.race_started_at = s.get("race_started_at")    # the same bootstrap under the replay's new configuration keeps its race
            with transaction() as conn:
                conn.execute("UPDATE fly_scored SET state = 'dropped', x = NULL WHERE state = 'pending' AND chain = %s AND bootstrap_id IS DISTINCT FROM %s",
                             (self.chain, self.boot_id))
            if s.get("bootstrap_id") != self.boot_id:
                self._new_race(s.get("bootstrap_id"))              # another bootstrap's state: this fly is untested
        self._own_seat()
        if not self.nu_set:
            self._apply_plastic_init()
        if bool(self.bank.fill.any()) and not config.FLY_FILL_PATHWAY:
            self.bank.drop_fill(); self._channel_rates()
            record_event("info", "fly", f"{self.chain}: fill pathways switched off (FLY_FILL_PATHWAY=0): their compartments learn outcomes again from the bootstrap")
        elif bool(self.bank.fill.any()):
            self._channel_rates(outcome=False)
        self.fill_choice = config.FLY_FILL_PATHWAY and not bool(self.bank.fill.any())

    def _channel_rates(self, outcome: bool = True) -> None:
        """Each strategy's learning rates: its outcome pathway's the replay chose (``outcome``: set them; else they keep
        the saved ones, raised by the energy their fill pathway took), its fill pathway's this run's configuration (no
        replay has fills to choose them by). A strategy frozen by replay (alpha == 0) keeps its fill pathway frozen too."""
        for j, k in enumerate(self.names):
            fc = self.bank.fill[j]
            a, h = self.cfg[k]
            if outcome:
                cols = self.bank.learn[j] & ~fc
                self.bank.alpha[0, cols] = a; self.bank.half_life_s[0, cols] = float(h) * 86400.0 if h is not None else float("inf")
            self.bank.alpha[0, fc] = config.FLY_FILL_ALPHA if a > 0.0 else 0.0
            self.bank.half_life_s[0, fc] = config.FLY_FILL_HALF_LIFE_DAYS * 86400.0 if a > 0.0 else float("inf")

    def _choose_fill(self, u0: torch.Tensor, k: torch.Tensor) -> None:
        """Choose the fill pathways on this minute's rows (brain/plastic.PlasticBank.choose_fill), once; the state keeps them."""
        comp, names = plastic.net_compartments(self.fly.net)
        info = self.bank.choose_fill(u0, k, comp, config.FLY_FILL_RANGE)
        self._channel_rates(outcome=False); self.fill_choice = False
        detail = {self.names[j]: {**v, "compartment": names[v["compartment"]] if comp is not None and 0 <= v["compartment"] < len(names) else v["compartment"]}
                  for j, v in info.items()}
        record_event("info", "fly", "fill pathways chosen: " + ", ".join(f"{n} {d['compartment']} (lowers by up to {d['lowers_by'] * 100:.1f} %, "
                                                                           f"{d['energy_share'] * 100:.0f} % of its channel)" for n, d in detail.items()), detail)

    teacher_live: dict | None = None
    teacher_groups: set = set()
    gate_sid: int | None = None              # the selector snapshot the gate (teacher_live) is

    def _prepare_deployed_gate(self, *, cur_gate_sid: int | None = None) -> dict | None:
        """Read-only background preparation for ``_follow_deployed``: loads any newly deployed selector snapshot
        without mutating ``self``."""
        from .selector_session import deployed
        gate_sid = self.gate_sid if cur_gate_sid is None else cur_gate_sid
        with transaction() as conn:
            r = deployed(conn, self.chain)
        if not r:
            if self.teacher_live is not None or gate_sid is not None:
                return {"action": "clear"}
            return None
        target_sid = int(r["id"])
        if gate_sid == target_sid:
            return None
        b = getattr(self, "brain", None)
        if b is not None and b.gate_sid == target_sid and b.teacher_live is not None:      # the same selector as the Solana book's: its loaded copy
            m = SimpleNamespace(stack=b.teacher_live, metrics={"groups": sorted(b.teacher_groups)})
        else:
            try:
                m = selector.load_snapshot(target_sid)
            except Exception:
                log.exception("fly #%s: deployed selector #%s could not be loaded; the gate stays on #%s", self.boot_id, r["id"], gate_sid)
                return None
        live = getattr(m, "stack", None)
        if not live or not live.get("strategies") or any(c not in X_COLS for v in live["strategies"].values() for c in v["cols"]):
            log.warning("fly #%s: selector #%s has no usable strategy stack; the gate stays on #%s", self.boot_id, r["id"], gate_sid)
            return None
        groups = set((getattr(m, "metrics", None) or {}).get("groups") or [])
        return {"action": "set", "sid": target_sid, "live": live, "groups": groups}

    def _apply_deployed_gate(self, plan: dict | None, *, initial: bool = False) -> bool:
        """Atomically apply a prepared gate plan on the main loop thread (protected by ``fly_lock``)."""
        if plan is None:
            return False
        if plan["action"] == "clear":
            old = self.gate_sid
            with (getattr(self, "fly_lock", None) or contextlib.nullcontext()):
                self.teacher_live = None
                self.teacher_groups = set()
                self.gate_sid = None
            record_event("warning", "fly", f"cleared fly gate on {self.market.name}: no deployed selector", {"from": old, "chain": self.chain})
            log.warning("fly #%s: no deployed selector for %s; cleared gate (was #%s)", self.boot_id, self.chain, old)
            return True
        live, groups, target_sid = plan["live"], plan["groups"], plan["sid"]
        with (getattr(self, "fly_lock", None) or contextlib.nullcontext()):
            old = self.gate_sid
            self.teacher_live = live; self.teacher_groups = set(groups); self.gate_sid = target_sid
        unknown = sorted(set(live["strategies"]) - set(self.names))
        if unknown:
            log.warning("fly #%s: selector #%s trades %s, which this fly has no network for: those picks are not traded", self.boot_id, self.gate_sid, unknown)
        moved = {k: (self.holds[k] / 60.0, float(v["hold_min"])) for k, v in live["strategies"].items()
                 if k in self.holds and v.get("hold_min") is not None and float(v["hold_min"]) * 60.0 != self.holds[k]}
        if moved:                                        # the wallet holds the selector's time (_gated); the fly's labels keep its own
            log.warning("fly #%s: selector #%s holds other times than this fly learned (fly min, selector min): %s", self.boot_id, self.gate_sid, moved)
        if not initial:
            record_event("info", "fly", f"the fly's gate follows selector #{self.gate_sid}", {"from": old, "to": self.gate_sid, "chain": self.chain,
                                                                                             "unknown_strategies": unknown, "holds_moved": moved})
        log.info("fly #%s: the gate is selector #%s (was #%s)", self.boot_id, self.gate_sid, old)
        return True

    def _follow_deployed(self, initial: bool = False) -> bool:
        """The gate (``teacher_live``: the selector decision every buy of this book needs, the wallet's included) is the
        selector this chain's selector book trades (agent/selector_session.deployed: this chain's pin, else the newest
        snapshot that may go to work on this chain)."""
        plan = FlyBook._prepare_deployed_gate(self)
        return FlyBook._apply_deployed_gate(self, plan, initial=initial)

    @staticmethod
    def _load_teacher_models_readonly(boot_id: int, boot: dict) -> tuple[dict | None, dict | None, set, int | None]:
        """Read-only load of a bootstrap's teacher stack for background ``prepare_reload`` (mutates nothing on ``self``)."""
        meta = boot.get("meta") or {}
        sid = meta.get("teacher_snapshot")
        if sid is None:
            if fly_calibrate.RULE == "match":
                log.warning("fly #%s names no teacher snapshot: the match rule keeps its bootstrap line", boot_id)
            return None, None, set(), None
        try:
            m = selector.load_snapshot(int(sid))
        except Exception:
            log.exception("fly #%s: teacher snapshot #%s could not be loaded", boot_id, sid)
            return None, None, set(), None
        blind = getattr(m, "blind", None) or {}
        models = blind["models"] if "blind to the calibration week" in str(meta.get("teacher") or "") and blind.get("models") else getattr(m, "stack", None)
        live = getattr(m, "stack", None)
        t_live = live if (live and live.get("strategies") and all(c in X_COLS for v in live["strategies"].values() for c in v["cols"])) else None
        t_groups = set((getattr(m, "metrics", None) or {}).get("groups") or []) if t_live is not None else set()
        t_sid = int(sid) if t_live is not None else None
        if not models or not models.get("strategies") or any(c not in X_COLS for v in models["strategies"].values() for c in v["cols"]):
            log.warning("fly #%s: teacher #%s has no usable strategy stack", boot_id, sid)
            return None, t_live, t_groups, t_sid
        return models, t_live, t_groups, t_sid

    def _teacher_models(self, boot: dict) -> dict | None:
        """The stack that taught this fly (its snapshot's ``teacher_snapshot``: the holdout-blind copy when that is what
        taught it), whose final decision on each scored row is stored as ``teacher_allow`` -- the match calibration
        rule's budget. None (with a warning) when the fly was taught by a refit stack or the snapshot is gone."""
        models, t_live, t_groups, t_sid = FlyBook._load_teacher_models_readonly(self.boot_id, boot)
        if t_live is not None:
            self.teacher_live = t_live
            self.teacher_groups = t_groups
            self.gate_sid = t_sid
        return models

    def _teacher_allow(self, X: np.ndarray, t: float) -> dict[str, np.ndarray]:
        """Per strategy: would the teacher trade each row (trigger, line and every filter)? Empty when unknown. The model's
        own decision, whatever config.STRATEGIES_OFF switches off: stored as ``teacher_allow``, it is the match rule's
        budget and the quiet-bar trigger's pass rate (agent/regime.py), which measure the selector, not the switch."""
        if self.teacher_models is None:
            return {}
        try:
            ch = getattr(self, "chain", None)
            per = strategies.decide_all(self.teacher_models, X, X_COLS, t, off="", **_chain_kw(strategies.decide_all, ch))
            return {k: np.asarray(v["allow"], bool) for k, v in per.items()}
        except Exception:
            log.exception("teacher decisions failed for this minute (the fly still trades)")
            return {}

    def _new_race(self, old, seat: dict | None = None) -> None:
        """An untested fly: its own race starts at the next live minute (``race_started_at`` None) and it holds no seat.
        This chain's handover record is cleared, so the wallet trades the selector's decisions until this fly wins its own
        race (Bryce, 2026-10-23: an untested fly races ``config.HANDOVER_MIN_RACE_DAYS`` before it trades live). Until then a new
        bootstrap kept racing the same book and kept the old fly's seat: an install whose fly had won its race handed a
        new fly live money at once (release 10's fly #561 on an install where #157 held the seat)."""
        self.race_started_at = None; self.has_seat = False
        with transaction() as conn:
            seat = handover.state(conn, self.chain) if seat is None else seat
            if seat is not None:
                handover.clear(conn, self.chain)
        record_event("warning" if seat else "info", "fly", f"fly bootstrap #{self.boot_id} starts its own race on {self.market.name}"
                     + (f"; the seat fly #{seat.get('bootstrap', old)} won is cleared and the selector trades live until this fly wins" if seat else ""),
                     {"from": old, "to": self.boot_id, "chain": self.chain, "cleared_seat": seat})

    def _own_seat(self) -> None:
        """A seat recorded for another bootstrap is not this fly's: it is cleared and this fly races from the start (an
        install that ran release 10, whose new fly kept the old one's seat and race, or a lost state file). A seat that
        names no bootstrap (set by hand) stays."""
        with transaction() as conn:
            seat = handover.state(conn, self.chain)
        won = (seat or {}).get("bootstrap")
        if seat is not None and won is not None and int(won) != int(self.boot_id):
            self._new_race(won, seat)

    def _read_state(self) -> dict | None:
        if not self.state_path.exists():
            return None
        try:
            return _torch_load_verified(self.state_path, allow_root=config.BRAIN_DIR)
        except Exception:
            log.exception("fly state unreadable; starting from the bootstrap")
            return None

    def _archive_state(self, s: dict) -> None:
        """Keep a state learned under another scoring mode beside the new one (never loaded again)."""
        try:
            dst = self.state_path.with_name(f"{self.state_path.stem}_{s.get('score', 'own')}_{time.strftime('%Y%m%dT%H%M%S')}.pt")
            os.replace(self.state_path, dst)
            record_event("info", "fly", f"fly state learned with FLY_SCORE={s.get('score', 'own')} set aside: the fly starts from its bootstrap",
                         {"path": str(dst), "drift": None})
        except OSError:
            log.exception("could not set the old fly state aside")

    def _state(self) -> dict:
        return {"bootstrap_id": self.boot_id, "cfg": self.cfg, "score": config.FLY_SCORE, "bank": self.bank.state(), "lines": self.lines, "sizing": self.sizing,
                "applied_through": self.applied_through, "learning_frozen": self.learning_frozen, "frozen": self.frozen, "checks_paused_until": self.checks_paused_until,
                "race_started_at": self.race_started_at, "last_day": self.last_day, "last_hour": self.last_hour, "rollbacks": self.rollbacks,
                "saved_at": time.time()}

    def _write_state(self) -> None:
        state_dir = self.state_path.parent
        state_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=state_dir, prefix=".state.", suffix=".tmp", delete=False) as tf:
                tmp_path = tf.name
                torch.save(self._state(), tf)
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(tmp_path, self.state_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    log.debug("failed removing temp state file %s", tmp_path, exc_info=True)

    def _restore_tags(self, conn) -> None:
        """Tags from ``fly_scored``: pending rows wait for their outcome again, 'awaiting_fill' rows (outcome learned) for
        their live position to close; rows past their time are resolved without."""
        rows = conn.execute("SELECT ts, mint, strategy, hold_min, x, score, line, state, outcome FROM fly_scored WHERE state IN ('pending', 'awaiting_fill') "
                            "AND bootstrap_id = %s AND chain = %s ORDER BY ts", (self.boot_id, self.chain)).fetchall()
        rows = [r for r in rows if r["strategy"] in self.holds]; now = time.time()

        def _row_hold_s(r) -> float:
            hm = r.get("hold_min")
            if hm is not None:
                try:
                    hv = float(hm) * 60.0
                    if math.isfinite(hv) and hv > 0.0:
                        return hv
                except (TypeError, ValueError):
                    pass
            return self.holds[r["strategy"]]

        waiting = [r for r in rows if r["state"] == "awaiting_fill"]; rows = [r for r in rows if r["state"] == "pending"]
        applied = [(r["ts"], r["mint"], r["strategy"]) for r in rows if r["ts"].timestamp() + _row_hold_s(r) + LABEL_LAG_S <= self.applied_through]
        expired = [(r["ts"], r["mint"], r["strategy"]) for r in waiting
                   if r["x"] is None or r["outcome"] is None or r["ts"].timestamp() + _row_hold_s(r) + FILL_WAIT_S <= now]
        if applied or expired:
            with conn.cursor() as cur:
                cur.executemany(RESOLVE_SQL, applied + expired)
        gone = set(expired)
        todo = [r for r in rows if r["ts"].timestamp() + _row_hold_s(r) + LABEL_LAG_S > self.applied_through and r["x"] is not None]
        fills = [r for r in waiting if (r["ts"], r["mint"], r["strategy"]) not in gone]
        th_map = getattr(self, "_tag_holds", None)
        tx_map = getattr(self, "_tag_x", None)
        for queue, rs_all in ((self.pending, todo), (self.pending_fill, fills)):
            groups: dict[tuple, list] = {}
            for r in rs_all:
                groups.setdefault((r["ts"].timestamp(), r["strategy"]), []).append(r)
            for (t, name), rs in sorted(groups.items()):
                parts = self._restored_parts(t, name, rs)
                if parts is None:
                    continue
                rs, y, u0, k, w, j = parts
                keys = [(t, r["mint"], name) for r in rs]
                if queue is self.pending:
                    row_holds = np.array([_row_hold_s(r) for r in rs], dtype=np.float64)
                    for h_val in np.unique(row_holds):
                        sub = np.flatnonzero(row_holds == h_val)
                        sli = torch.as_tensor(sub, device=y.device)
                        sli_w = sli if w.device == y.device else torch.as_tensor(sub, device=w.device)
                        keys_sub = [keys[idx_s] for idx_s in sub]
                        if th_map is not None and float(h_val) != self.holds[name]:
                            for ky in keys_sub:
                                th_map[ky] = float(h_val)
                        if tx_map is not None:
                            for idx_s, ky in zip(sub, keys_sub):
                                xr_i = rs[idx_s].get("x")
                                if xr_i is not None:
                                    tx_map[ky] = np.asarray(xr_i, dtype=np.float32)[self.idx]
                        self.pending.push(keys_sub, np.full(len(sub), t), t + float(h_val) + LABEL_LAG_S, y[sli], u0[sli], k[sli], w[:, sli_w], s=j)
                    for r in rs:
                        self.watch[r["mint"]] = self.watch.get(r["mint"], 0) + 1
                else:                                            # a traded row: it learns its fill whatever the teacher said
                    self.pending_fill.push(keys, np.full(len(rs), t), now, y, u0, k, torch.ones_like(w), s=j)
                    self.fill_base.update({key: float(r["outcome"]) for key, r in zip(keys, rs)})

    def _restored_parts(self, t: float, name: str, rs: list):
        """(rows kept, head output, MBON pre-activation, KC code, weight, strategy index) of stored rows of one minute and
        strategy, recomputed from their feature vectors; None when the teacher scores none of them."""
        j = self.names.index(name)
        Xr = np.asarray([r["x"] for r in rs], dtype=np.float32)
        Y, u0, k = self.fly.parts_all(Xr[:, self.idx])
        tv = self._teacher_scores(Xr, t); loc = np.arange(len(rs))
        if tv is not None:
            loc = loc[np.isfinite(tv[:, j])]
            if not len(loc):
                return None
            rs = [rs[i] for i in loc]; Xr = Xr[loc]; li = torch.as_tensor(loc, device=Y.device); Y, u0, k = Y[li], u0[li], k[li]
        y = self._head(Y[:, j], tv, loc, j, u0)
        if config.FLY_TEACHER_GATE and self.teacher_live is not None:      # gated: it learns from its teacher's trades, as live
            ch = getattr(self, "chain", "sol")
            d = strategies.decide(self.teacher_live, Xr, X_COLS, t, **_chain_kw(strategies.decide, ch))
            w = torch.tensor([[float(d["strategy"][i] == name and bool(d["allow"][i])) for i in range(len(rs))]])
        elif config.FLY_TEACHER_GATE:
            w = torch.zeros((1, len(rs)))
        else:
            w = plastic.row_weights(torch.tensor([[float(r["score"]) for r in rs]]), torch.tensor([float(rs[0]["line"])]))
        return rs, y, u0, k, w.to(device=y.device), j

    def prepare_reload(self) -> dict | None:
        """Background-thread phase of model/gate reloading: reads DB and loads any newer selector gate or bootstrap
        from disk into a new payload dict WITHOUT mutating any live attributes on ``self``."""
        if self.brain is not None:
            gate = FlyBook._prepare_deployed_gate(self)
            follow_brain = self.brain.boot_id != self.boot_id
            if gate is None and not follow_brain:
                return None
            return {"gate": gate, "follow_brain": follow_brain}
        gate = FlyBook._prepare_deployed_gate(self)
        from ..train import fly_replay
        with transaction() as conn:
            boot = fly_selector.latest_paper_admissible(conn, chain=self.chain)
        v = fly_replay.verdict(self.chain) or {}
        if boot is None or int(boot["id"]) == self.boot_id:
            return {"gate": gate} if gate is not None else None
        new_boot_id = int(boot["id"])
        load_dev = brain_device.resolve()
        with (_MPS_LOCK if load_dev.type == "mps" else contextlib.nullcontext()):
            fly = _load_fly_verified(boot)
        try:
            connectome_name = current_connectome_path().name
        except Exception:
            connectome_name = ""
        t_models, t_live, t_groups, t_sid = FlyBook._load_teacher_models_readonly(new_boot_id, boot)
        deployed_gate = FlyBook._prepare_deployed_gate(self, cur_gate_sid=t_sid)
        preloaded = {
            "fly": fly,
            "connectome_name": connectome_name,
            "teacher_models": t_models,
            "teacher_live": t_live,
            "teacher_groups": t_groups,
            "gate_sid": t_sid,
            "deployed_gate": deployed_gate,
        }
        return {"gate": gate, "boot": boot, "verdict": v, "preloaded": preloaded}

    def apply_reload(self, prepared: dict | None) -> bool:
        """Main-loop tick-boundary phase of reloading: atomically swaps references prepared on ``_RELOAD_POOL``
        into ``self`` under ``fly_lock``."""
        if not prepared:
            return False
        if self.brain is not None:
            gate_changed = FlyBook._apply_deployed_gate(self, prepared.get("gate"))
            if self.brain.boot_id == self.boot_id:
                return gate_changed
            with (getattr(self, "fly_lock", None) or contextlib.nullcontext()):
                self._write_state()
                self._load_bootstrap(None)
            return True
        if "boot" not in prepared:
            return FlyBook._apply_deployed_gate(self, prepared.get("gate"))
        boot = prepared["boot"]
        if int(boot["id"]) == self.boot_id:
            return FlyBook._apply_deployed_gate(self, prepared.get("gate"))
        old = self.boot_id
        with (getattr(self, "fly_lock", None) or contextlib.nullcontext()):
            self.verdict = prepared["verdict"]
            self._write_state()
            self._load_bootstrap(boot, preloaded=prepared.get("preloaded"))
            self._write_state()
        with transaction() as conn:
            conn.execute("UPDATE runs SET brain_snapshot_id = %s WHERE run_id = %s", (self.boot_id, self.run_id))
        record_event("info", "fly", f"switched to fly bootstrap #{self.boot_id}", {"from": old, "to": self.boot_id, "lines": self.lines["plastic"]})
        return True

    def maybe_reload(self) -> bool:
        """A newer deployable bootstrap (a re-bootstrap) replaces this one at once: D = 0, pending tags dropped, the book carries on.
        Another chain's book follows its brain's bootstrap (the Solana book reloads first) and its own chain's selector."""
        if not isinstance(self, FlyBook):
            # Support minimal SimpleNamespace stubs in unit tests (e.g., tests/test_fly_teacher_gate.py)
            gate = self._follow_deployed()
            if getattr(self, "brain", None) is not None:
                if self.brain.boot_id == self.boot_id:
                    return gate
                self._write_state(); self._load_bootstrap(None)
                return True
            return gate
        return self.apply_reload(self.prepare_reload())

    # ---- engine interface ----
    def on_bars(self, t_start: float, bars: dict) -> None:
        for m in self.watch:
            b = bars.get(m)
            if b is not None:
                q = self.bars.setdefault(m, deque(maxlen=BAR_KEEP))
                if not q or q[-1][0] < b[0]:
                    q.append(b)

    def open_mints(self, conn) -> set[str]:
        return {p["mint"] for p in ledger.open_positions(conn, self.BOOK)}

    LIVE = True                  # the engine runs this book's minute before any other book's (agent/minute_engine.py)

    def on_minute(self, ctx) -> dict:
        """The minute's live part (live money first, CLAUDE.md): operator commands, the fly's scores, its paper book's plan
        (agent/paper_trading.plan_minute) and the wallet's orders on it (``_go_live``). Nothing else of the minute runs
        before them: ``after_minute`` books the paper trades, learns and writes the rest once every chain's live orders
        are out."""
        conn = ctx.conn; self._phase = None
        self._commands(conn, ctx.m1_epoch)
        if self._fast():
            scored = self._decide(ctx)
        else:
            with self.fly_lock:                              # every row on the model another chain's live phase may be using
                scored = self._score(conn, ctx)
        timing = {"seen_s": ctx.lag_s, "scored_s": time.time() - ctx.m1_epoch}    # after the minute's end: the engine had its rows, the fly decided
        plan = live = None
        is_live_owner = bool(getattr(self, "LIVE", True))
        if ctx.trade and ctx.fresh:
            if conn is not None and hasattr(self, "chain"):
                self.has_seat = handover.state(conn, self.chain) is not None
            if self.race_started_at is None:
                self.race_started_at = ctx.m1_epoch
            self.beat_no += 1
            d = scored["decision"]; vetoed = d.get("vetoed")
            # Whoever holds the seat decides what the wallet buys.
            # - When SelectorBook holds the live seat (is_live_owner == False), FlyBook runs in paper_phase only:
            #   paper_fly trades the fly's own decision to race the selector and earn handover without touching the wallet.
            # - When FlyBook is the live owner (after handover, or fallback without SelectorBook):
            #   teacher-gated pre-handover lifts the learned veto for live; autonomous post-handover drives live directly.
            live_allow = d["allow"] | vetoed if is_live_owner and vetoed is not None and vetoed.any() and not self.has_seat else None
            trades_live = bool(is_live_owner and self.trades_live(conn))
            mk = getattr(self, "market", None)
            plan = paper_trading.plan_minute(ctx, book=self.BOOK, run_id=self.run_id, beat_no=self.beat_no, broker=self.broker, kind=self.KIND, mints=ctx.mints,
                                             infos=ctx.infos, scores=d["score"], threshold=d["threshold"], table=None, horizon_s=self.holds[self.names[0]],
                                             flat=config.FLY_SIZING == "flat", rows=paper_trading.Rows.of(d, live_allow=live_allow),
                                             live_bypass_rotator=bool(trades_live and mk is not None and mk.has("strategy_rotator")))
            if trades_live:
                live_entries, live_rebuy = plan["entries"], plan["rebuy"]
                if not self.has_seat and not config.FLY_TEACHER_GATE and hasattr(self, "teacher_live"):
                    td_seat = self._teacher_decision(ctx) if self.teacher_live is not None and len(ctx.mints) else None
                    if td_seat is None:
                        live_entries, live_rebuy = [], {}
                    else:
                        live_plan = paper_trading.plan_minute(ctx, book=self.market.selector_book, run_id=self.run_id, beat_no=self.beat_no,
                                                              broker=PaperBroker(self.market.selector_book),
                                                              kind=("selector" if self.chain == "sol" else f"selector_{self.chain}"),
                                                              mints=ctx.mints, infos=ctx.infos,
                                                              scores=td_seat["score"], threshold=td_seat["threshold"], table=None,
                                                              horizon_s=self.holds[self.names[0]], flat=False,
                                                              rows=paper_trading.Rows.of(td_seat),
                                                              live_bypass_rotator=bool(self.market.has("strategy_rotator")),
                                                              reuse_beat_id=plan["beat_id"], live_only_plan=True,
                                                              decision_book=self.market.live_book)
                        live_entries, live_rebuy = live_plan["entries"], live_plan["rebuy"]
                failed = self._double(ctx, live_entries) if self.rising_live and plan and live_entries else None
                live = self._go_live(ctx, plan["beat_id"], live_entries, live_rebuy)
                timing["orders_s"] = time.time() - ctx.m1_epoch                          # the wallet's orders queued
                if failed:
                    record_event("error", "fly_live", f"rising + clean stakes failed: {failed}", {"chain": self.chain, "minute": ctx.m1.isoformat()})
        self._phase = {"m1": ctx.m1, "picks": scored["picks"], "plan": plan, "live": live, "timing": timing}
        if not is_live_owner:
            return self.after_minute(ctx)
        return {"minute": ctx.m1.isoformat(), "picks": scored["picks"], "live": live}

    def after_minute(self, ctx) -> dict:
        """The rest of the minute, once every chain's live orders are out (agent/minute_engine.py): the scored rows stored,
        the paper trades booked (agent/paper_trading.book_minute), outcomes learned, the daily calibration, the live book's
        bookkeeping, the hourly checks, the state and the status."""
        conn = ctx.conn
        ph = self._phase if self._phase is not None and self._phase["m1"] == ctx.m1 else {"picks": 0, "plan": None, "live": None}
        self._phase = None
        lp, self._live_pass = self._live_pass, None
        if lp is not None and lp[0] == ctx.m1:           # the live phase ran the fast path: full shadow score, capture, teacher_allow, and tags now
            with (getattr(self, "fly_lock", None) or contextlib.nullcontext()):
                if len(lp) == 3 and lp[1] == "autonomous":
                    self._score(conn, ctx, auto_parts=lp[2])
                else:
                    self._score(conn, ctx, live_pass=lp[1:])
        self._store_scored(conn)
        st = paper_trading.book_minute(ctx, ph["plan"]) if ph["plan"] is not None else None
        learned = self._learn(conn, ctx.m1_epoch)
        day = int(ctx.t_start // 86400)
        if self.last_day is None:
            self.last_day = day
        elif day > self.last_day:
            self.last_day = day; self._calibrate(conn, ctx.m1_epoch)
        drift = {k: float(self.bank.drift(j)[0]) if self.bank.learn.shape[0] > 1 else float(self.bank.drift()[0]) for j, k in enumerate(self.names)}
        out = {"minute": ctx.m1.isoformat(), "eligible": len(ctx.mints), "picks": ph["picks"], "lines": self.lines["plastic"], "frozen_lines": self.lines["frozen"],
               "line": self.lines["plastic"][self.names[0]], "frozen_line": self.lines["frozen"][self.names[0]],
               "drift": max(drift.values()) if drift else 0.0, "drift_by_strategy": drift, "pending": len(self.pending), "learned": learned,
               "learning_frozen": (self.brain or self).learning_frozen, "frozen_strategies": (self.brain or self).frozen, "channels": self.cfg,
               "holds_min": {k: v / 60.0 for k, v in self.holds.items()},
               "bootstrap": self.boot_id, "gate": self.gate_sid,             # the selector every buy of this book needs (``_follow_deployed``)
               "device": str(self.fly.net.dev), "timing": ph.get("timing")}
        if st is not None:
            out.update({k: v for k, v in st.items() if k != "entries"}); out["stage"] = "trading"
            if ph["live"] is not None:
                out["live"] = {**ph["live"], **self._live_after(ctx, st["beat_id"])}
        else:
            out["stage"] = "learning (not trading this minute)" if ctx.trade else "catching up"
        hour = int(ctx.m1_epoch // 3600)
        if self.last_hour is None:
            self.last_hour = hour
        elif hour > self.last_hour:
            self.last_hour = hour; self._hourly(conn, ctx.m1_epoch)
        self.has_seat = handover.state(conn, self.chain) is not None     # for the next live phase: a handover, or the seat cleared by hand
        self.rising_live = self.market.has("rising_clean") and rising_clean.wallet_doubles(conn)     # the go-live passed or moved: from the next live phase
        self._write_capture()
        self._write_state()
        if learned.get("keys"):          # a row still waiting for its live fill keeps its features (tags survive restarts)
            with conn.cursor() as cur:
                cur.executemany(LABEL_SQL, [(lb, st_, oc, st_, ts_, m, s_) for lb, st_, oc, ts_, m, s_ in learned.pop("keys")])
        if learned.get("fill_keys"):
            with conn.cursor() as cur:
                cur.executemany(FILL_SQL, learned.pop("fill_keys"))
        learned.pop("keys", None); learned.pop("fill_keys", None)
        out["checks"] = self.last_checks; out["updated_at"] = datetime.now(timezone.utc).isoformat()
        out["race_started_at"] = self.race_started_at          # the console's "racing for N days" (the race outlives a paper reset)
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                     (self.status_key, json.dumps({**out, "chain": self.chain}, default=str)))
        return out

    def trades_live(self, conn) -> bool:
        """Mirror this minute on the wallet: the runner may sign, and the fly holds the seat or LIVE_WITHOUT_HANDOVER says
        live money trades whoever holds it (the signing gates in ``_live`` still apply)."""
        return live_first.trades_live(conn, self.chain, self.live)

    def _signing(self) -> str | None:
        """Why the wallet may not sign now (None: it may)."""
        return live_first.signing_refused(self.chain)

    @property
    def mirror(self):
        """The chain's live mirror, one per process and owned by the runner (agent/live_first.py); None until made."""
        return live_first.mirror_of(self.chain)

    def _double(self, ctx, entries: list) -> str | None:
        """The wallet's rising + clean stakes (agent/rising_clean.py), in their own savepoint, read again here: the operator
        may have cleared the go-live since ``rising_live`` was. Should they fail, this minute's orders still go out, at
        plain stakes, and the error comes back to be recorded after them."""
        try:
            with ctx.conn.transaction():
                if rising_clean.wallet_doubles(ctx.conn):
                    rising_clean.for_wallet(ctx, entries, self.broker)
        except Exception as e:
            log.exception("%s: rising + clean stakes of minute %s failed; plain stakes", self.name, ctx.m1.isoformat())
            return f"{type(e).__name__}: {str(e)[:160]}"
        return None

    def _go_live(self, ctx, beat_id: int, entries: list, rebuy: dict) -> dict:
        """The wallet's orders of this minute, in their own savepoint: a wallet RPC timeout must not roll back the paper plan.
        Wrapped in a nested ``defer_submits_scope()`` so any rolled-back savepoint also discards buffered live submits."""
        outer = live_mirror.has_deferred_scope()
        try:
            with live_mirror.defer_submits_scope() as sub_deferred:
                with ctx.conn.transaction():
                    res = self._live(ctx, beat_id, entries, rebuy)
            if not outer:
                live_mirror.flush_deferred_scope(sub_deferred)
            return res
        except Exception as e:
            log.exception("%s: live minute %s failed; the paper minute stands", self.name, ctx.m1.isoformat())
            record_event("error", "fly_live", f"live minute failed: {type(e).__name__}: {str(e)[:160]}", {"chain": self.chain, "minute": ctx.m1.isoformat()})
            return {"stage": f"live minute failed: {type(e).__name__}"}

    def _live(self, ctx, beat_id: int, entries: list, rebuy: dict) -> dict:
        """Mirror this minute's entries on the bot wallet (agent/fly_live.py; Robinhood Chain: the ETH wallet, rh/live.py)
        while signing is allowed; a failed entry goes again only where this minute would buy its token again (``rebuy``)."""
        why = self._signing()
        if why:
            return {"stage": f"live gated: {why}"}
        mirror = live_first.mirror(self.chain, self.H)          # the clock may have made it while this book was loading
        if self.chain != "sol":
            return mirror.minute(ctx, run_id=self.run_id, beat_id=beat_id, entries=entries, rebuy=rebuy)
        return mirror.minute(ctx, run_id=self.run_id, beat_id=beat_id, entries=entries, rebuy=rebuy, line=self.lines["plastic"][self.names[0]],
                             table=self.sizing["plastic"][self.names[0]])

    def _live_after(self, ctx, beat_id: int) -> dict:
        """The live book's bookkeeping of the minute (dead-bags, the gap monitor), in its own savepoint."""
        mirror = self.mirror
        if mirror is None:
            return {}
        try:
            with ctx.conn.transaction():
                return mirror.after(ctx.conn, ctx, run_id=self.run_id, beat_id=beat_id)
        except Exception as e:
            log.exception("%s: live bookkeeping of minute %s failed", self.name, ctx.m1.isoformat())
            record_event("error", "fly_live", f"live bookkeeping failed: {type(e).__name__}: {str(e)[:160]}", {"chain": self.chain, "minute": ctx.m1.isoformat()})
            return {"bookkeeping": f"failed: {type(e).__name__}"}

    def finish(self) -> None:
        """The book's state and run row; its chain's live mirror outlives it (the runner stops it, agent/live_first.py)."""
        try:
            self._write_state()
        except Exception:
            log.exception("fly state write failed at finish")
        with transaction() as conn:
            conn.execute("UPDATE runs SET ended_at = now(), status = 'finished' WHERE run_id = %s", (self.run_id,))
        record_event("info", "fly", "fly session stopped", {"run_id": self.run_id, "minutes": self.beat_no})

    # ---- learning ----
    @staticmethod
    def _empty_stats() -> dict:
        return {"n": 0, "sum_delta": 0.0, "sum_abs": 0.0, "step": 0.0, "capped": 0, "unknown": 0, "fill_n": 0, "fill_sum_delta": 0.0}

    @staticmethod
    def _ctx_now(ctx) -> float | None:
        m1_ep = getattr(ctx, "m1_epoch", None)
        if isinstance(m1_ep, (int, float)) and not isinstance(m1_ep, bool):
            return float(m1_ep)
        m1 = getattr(ctx, "m1", None)
        if m1 is not None:
            if hasattr(m1, "timestamp"):
                return float(m1.timestamp())
            if isinstance(m1, (int, float)) and not isinstance(m1, bool):
                return float(m1)
        ts = getattr(ctx, "t_start", None)
        return float(ts) if isinstance(ts, (int, float)) and not isinstance(ts, bool) else None

    def _decay_bank(self, now: float | None) -> None:
        if now is None:
            return
        fn = getattr(self.bank, "decay_to", None)
        if fn is not None:
            fn(float(now))

    def _eval_outcome_e2e(self, tags: plastic.Tags, x_rows: list[np.ndarray | None], now: float, *, decayed: bool = False) -> torch.Tensor | None:
        """Recompute fresh, outcome-only end-to-end predictions at capture time ``now`` using
        ``D_out = self.bank._only(~self.bank.fill.any(0))[0]`` (excluding fill columns and matching
        ``train/fly_replay.py:_eval_tags_e2e``). Falls back cleanly to ``bank.pathway_scores(...)``
        for any tag whose features are unavailable."""
        bank_D = getattr(self.bank, "D", None)
        if bank_D is None or not hasattr(self.bank, "_only"):
            return None
        if not decayed:
            self._decay_bank(now)
        fill_any = self.bank.fill.any(0)
        D_out = self.bank._only(~fill_any)[0]
        if not bool((D_out != 0).any()):
            return None
        with torch.no_grad():
            y_out_fb, _ = self.bank.pathway_scores(tags.y_dn, tags.u0, tags.k, s=tags.s)
        yp = y_out_fb[0].float().clone()
        have = [i for i, x in enumerate(x_rows) if x is not None]
        if not have:
            return yp
        X_have = np.stack([x_rows[i] for i in have]).astype(np.float32)
        s_have = np.asarray(tags.s[have], dtype=np.int64)
        hi = torch.as_tensor(have, dtype=torch.long, device=self.bank.dev)
        with (getattr(self, "fly_lock", None) or contextlib.nullcontext()):
            with torch.no_grad():
                Y_p, u_p, k_p = self.fly.parts_all(X_have, D=D_out)
                if config.FLY_SCORE == "teacher":
                    Y_0, _, _ = self.fly.parts_all(X_have)
                    ar = torch.arange(len(have), device=Y_p.device)
                    s_t = torch.as_tensor(s_have, dtype=torch.long, device=Y_p.device)
                    y_dn_have = tags.y_dn[hi].to(Y_p.device).float()
                    y_eff = y_dn_have + (Y_p[ar, s_t] - Y_0[ar, s_t])
                    yp[hi] = self.bank.frozen(y_eff, u_p, s=s_have).to(yp.device).float()
                else:
                    for j in np.unique(s_have):
                        loc_j = np.flatnonzero(s_have == j)
                        lj = torch.as_tensor(loc_j, dtype=torch.long, device=Y_p.device)
                        sc_j = self.fly.net.readout(Y_p[lj, int(j)], u_p[lj], k_p[lj], D=None, s=int(j)) / self.fly.net.scale
                        yp[hi[lj.to(hi.device)]] = sc_j.to(yp.device).float()
        return yp

    def _learn(self, conn, now: float) -> dict:
        """Due tags teach the outcome pathway what their rows made: the book's realized return of a row it traded (a
        position still open waits for its sale, up to ``OUTCOME_WAIT_S``), else the label. A row the wallet bought too
        then teaches the fill pathway what the real fills added (live − outcome): at once when the live position has
        closed, else from ``pending_fill`` once it does (never, past ``FILL_WAIT_S``)."""
        self._decay_bank(now)
        tags = self.pending.pop_due(now, device=self.bank.dev)
        waiting = self.pending_fill.pop_due(now, device=self.bank.dev)
        stats: dict = {"n": 0, "unknown": 0}; keys: list = []; fill_keys: list = []
        fill_on = bool(self.bank.fill.any())
        if tags is not None:
            book, live = self._outcomes(conn, tags.keys)
            later = np.array([book.get(key, (None,))[0] == "open" and key[0] + self.holds[key[2]] + OUTCOME_WAIT_S > now for key in tags.keys], dtype=bool)
            if config.FLY_OUTCOME_FROM_BOOK and later.any():     # its book has not sold it yet: its outcome next minute
                h_ = tags.subset(later); self.pending.push(h_.keys, h_.ts, now + FILL_RETRY_S, h_.y_dn, h_.u0, h_.k, h_.w, s=h_.s)
                tags = tags.subset(~later)
        if tags is not None and len(tags):
            th = getattr(self, "_tag_holds", {})
            tx_map = getattr(self, "_tag_x", {})
            labels = np.array([np.nan if (lb := resolve_label(list(self.bars.get(m, ())), t, th.pop((t, m, name), self.holds[name]))) is None else lb
                               for t, m, name in tags.keys], dtype=np.float64)
            x_all = [tx_map.pop(key, None) for key in tags.keys]
            r = np.array([b[1] if config.FLY_OUTCOME_FROM_BOOK and (b := book.get(key, (None, None)))[0] == "closed" and b[1] is not None else lb
                          for key, lb in zip(tags.keys, labels)], dtype=np.float64)
            ok = np.isfinite(r)
            for t, m, _ in tags.keys:
                c = self.watch.get(m, 0) - 1
                if c > 0:
                    self.watch[m] = c
                else:
                    self.watch.pop(m, None); self.bars.pop(m, None)
            stats.update(n=int(ok.sum()), unknown=int((~ok).sum()))
            if ok.any():
                sub_tags = tags.subset(ok)
                x_sub = [x_all[i] for i in np.flatnonzero(ok)]
                yp_ok = self._eval_outcome_e2e(sub_tags, x_sub, now, decayed=True)
                st = self._teach(sub_tags, r[ok], now, "outcome", y_pred=yp_ok)
                if st is not None:
                    stats.update(mean_delta=st["mean_delta"][0], mean_abs_delta=st["mean_abs_delta"][0], step=st["step"][0], capped=bool(st["capped"][0]))
                    h = self.hour_stats; h["n"] += stats["n"]; h["sum_delta"] += st["mean_delta"][0] * stats["n"]; h["sum_abs"] += st["mean_abs_delta"][0] * stats["n"]
                    h["step"] += st["step"][0]; h["capped"] += int(st["capped"][0])
            self.hour_stats["unknown"] += stats["unknown"]
            lv = [live.get(key, (None, None)) for key in tags.keys]
            now_fill = np.array([fill_on and ok[i] and lv[i][0] == "closed" and lv[i][1] is not None for i in range(len(tags))], dtype=bool)
            wait = np.array([fill_on and ok[i] and lv[i][0] == "open" for i in range(len(tags))], dtype=bool)
            if wait.any():                                       # the wallet has not sold it yet: its fill when it has
                w_ = tags.subset(wait); self.pending_fill.push(w_.keys, w_.ts, now + FILL_RETRY_S, w_.y_dn, w_.u0, w_.k, w_.w, s=w_.s)
                self.fill_base.update({key: float(r[i]) for i, key in enumerate(tags.keys) if wait[i]})
            if now_fill.any():
                res = np.array([lv[i][1] - r[i] for i in range(len(tags)) if now_fill[i]])
                self._teach_fill(tags.subset(now_fill), res, now, stats)
                fill_keys += [(float(v), datetime.fromtimestamp(key[0], timezone.utc), key[1], key[2]) for key, v in zip([k_ for k_, f in zip(tags.keys, now_fill) if f], res)]
            keys = [(float(lb) if np.isfinite(lb) else None, ("awaiting_fill" if wait[i] else "resolved") if ok[i] else "unknown", float(r[i]) if ok[i] else None,
                     datetime.fromtimestamp(t, timezone.utc), m, name) for i, ((t, m, name), lb) in enumerate(zip(tags.keys, labels))]
        if waiting is not None:
            _, live = self._outcomes(conn, waiting.keys)
            lv = [live.get(key, (None, None)) for key in waiting.keys]; base = [self.fill_base.get(key) for key in waiting.keys]
            done = np.array([b is not None and v[0] == "closed" and v[1] is not None for v, b in zip(lv, base)], dtype=bool)
            again = np.array([b is not None and v[0] == "open" and key[0] + self.holds[key[2]] + FILL_WAIT_S > now for key, v, b in zip(waiting.keys, lv, base)], dtype=bool)
            if again.any():
                a_ = waiting.subset(again); self.pending_fill.push(a_.keys, a_.ts, now + FILL_RETRY_S, a_.y_dn, a_.u0, a_.k, a_.w, s=a_.s)
            res = np.array([v[1] - b for v, b, d in zip(lv, base, done) if d])
            if done.any():
                self._teach_fill(waiting.subset(done), res, now, stats)
            fills = iter(res)
            for i, key in enumerate(waiting.keys):
                if not again[i]:
                    fill_keys.append((float(next(fills)) if done[i] else None, datetime.fromtimestamp(key[0], timezone.utc), key[1], key[2]))
                    self.fill_base.pop(key, None)
        if tags is None and waiting is None:
            return {"n": 0}
        self.applied_through = now
        stats["keys"] = keys; stats["fill_keys"] = fill_keys
        return stats

    def _teach(self, tags, r: np.ndarray, now: float, pathway: str, y_pred: torch.Tensor | None = None) -> dict | None:
        """One update of ``pathway`` by the tags of strategies that may learn (None when none may: the memory only decays).
        A strategy frozen by this chain's rollback limit or by the operator's pause on the lead book keeps decaying but
        learns nothing."""
        owner = self.brain if self.brain is not None else self
        held_names = set(getattr(self, "frozen", []) or []) | set(getattr(owner, "frozen", []) or [])
        held = [self.names.index(k) for k in held_names if k in self.names]
        keep = ~np.isin(np.asarray(tags.s), held) if held else np.ones(len(tags), bool)
        if getattr(self, "learning_frozen", False) or getattr(owner, "learning_frozen", False) or not keep.any():
            self.bank.decay_to(now)
            return None
        if not keep.all():
            tags, r = tags.subset(keep), np.asarray(r)[keep]
            if y_pred is not None:
                y_pred = y_pred[torch.as_tensor(np.flatnonzero(keep), device=y_pred.device)]
        if y_pred is not None:
            return self.bank.update(tags, torch.tensor(r, dtype=torch.float32), now, pathway=pathway, y_pred=y_pred)
        return self.bank.update(tags, torch.tensor(r, dtype=torch.float32), now, pathway=pathway)

    def _teach_fill(self, tags, res: np.ndarray, now: float, stats: dict) -> None:
        """The fill pathway learns the live fill residuals ``res`` of ``tags`` (rows the wallet traded: weight 1)."""
        tags.w = torch.ones_like(tags.w)
        st = self._teach(tags, res, now, "fill")
        stats["fill_n"] = stats.get("fill_n", 0) + len(tags)
        if st is not None:
            stats["fill_mean_delta"] = st["mean_delta"][0]
            self.hour_stats["fill_n"] += len(tags); self.hour_stats["fill_sum_delta"] += st["mean_delta"][0] * len(tags)

    def _outcomes(self, conn, keys: list) -> tuple[dict, dict]:
        """For scored rows (t, mint, strategy) this book bought: {key: (status, realized return once closed)} of its own
        position and of the wallet's (the live mirror buys under the same decision, stamped at the row's minute end). The
        return is realized / cost, as the live-vs-mirror gap counts it."""
        if not keys:
            return {}, {}
        ts = sorted({datetime.fromtimestamp(t + 60.0, timezone.utc) for t, _, _ in keys}); mints = sorted({m for _, m, _ in keys})
        rows = conn.execute("SELECT d.ts, d.mint, d.detail->>'strategy' AS strategy, p.book, p.status, p.forced_exit_kind, "
                            "p.realized_sol / NULLIF(p.cost_sol, 0) AS ret "
                            "FROM decisions d JOIN positions p ON p.entry_decision_id = d.id AND p.book = ANY(%s) "     # an aborted RH buy (no tokens, gas only) was no trade,
                            "AND COALESCE(p.forced_exit_kind, '') NOT IN ('aborted', 'operator') "                    # an operator's Sell Now no fill of the fly's
                            "WHERE d.kind = %s AND d.ts = ANY(%s) AND d.mint = ANY(%s) "
                            "AND NOT COALESCE((d.detail->>'live_only')::boolean, false)",
                            ([self.BOOK, self.market.live_book], f"{self.KIND}_enter", ts, mints)).fetchall()
        book: dict = {}; live: dict = {}; b_exit: dict = {}; l_exit: dict = {}
        for r in rows:
            key = (r["ts"].timestamp() - 60.0, r["mint"], r["strategy"])
            val = (r["status"], float(r["ret"]) if r["status"] == "closed" and r["ret"] is not None else None)
            fk = r.get("forced_exit_kind") or ""
            if r["book"] == self.BOOK:
                book[key] = val; b_exit[key] = fk
            else:
                live[key] = val; l_exit[key] = fk
        # Fill residuals must isolate execution quality (slippage/fees), not exit-rule divergence (e.g. live crash/TP exit
        # vs paper hold exit): drop live fills whose exit mechanism differed from the paper book's.
        for key in list(live):
            if live[key][0] == "closed" and l_exit.get(key, "") != b_exit.get(key, ""):
                live.pop(key, None)
        return book, live

    def _fast(self) -> bool:
        """Whether the live phase splits scoring (fast decision in ``on_minute``, shadow pass / capture / teacher_allow /
        tags deferred to ``after_minute``):
        - teacher-gated mode: teacher loaded and one-time session choices (ν, fill pathways) already done;
        - autonomous mode (``FLY_TEACHER_GATE=False``, ``FLY_SCORE='own'``): when this book is the live owner."""
        if config.FLY_TEACHER_GATE:
            return self.teacher_live is not None and self.nu_set and not self.fill_choice
        return bool(getattr(self, "LIVE", True)) and config.FLY_SCORE == "own"

    def _decide_autonomous(self, ctx) -> dict:
        """Live-phase fast path for default autonomous mode (``FLY_TEACHER_GATE=False``, ``FLY_SCORE='own'``):
        runs ONLY the single plastic forward pass + ``fly_decide()`` before ``_go_live()``; defers the second
        ``D=0`` shadow pass, ``_capture(H, ...)``, LightGBM ``_teacher_allow()``, ``PendingTags``, and
        ``_scored_rows`` to ``after_minute()``."""
        now_s = self._ctx_now(ctx)
        n = len(ctx.mints)
        if not n:
            with (getattr(self, "fly_lock", None) or contextlib.nullcontext()):
                self._decay_bank(now_s)
            empty = {"strategy": np.full(0, None, dtype=object), "score": np.full(0, -1.0), "hold_s": np.zeros(0),
                     "threshold": np.full(0, np.inf), "tables": []}
            return {"decision": empty, "picks": 0}
        X = ctx.X[:, self.idx]
        with self.fly_lock:
            self._decay_bank(now_s)
            bank_D = getattr(self.bank, "D", None)
            has_plastic_D = bool(bank_D is not None and bool((bank_D[0] != 0).any()))
            if has_plastic_D:
                Y_p, u_p, k_p = self.fly.parts_all(X, D=bank_D[0])
            else:
                Y_p, u_p, k_p = self.fly.parts_all(X)
            trig = self.fly.triggers(ctx.X, X_COLS)
            V = np.full((n, len(self.names)), -np.inf)
            for j, name in enumerate(self.names):
                loc = np.flatnonzero(trig[:, j])
                if not len(loc):
                    continue
                li = torch.as_tensor(loc, device=Y_p.device)
                with torch.no_grad():
                    if has_plastic_D:
                        sc = self.fly.net.readout(Y_p[li, j], u_p[li], k_p[li], D=None, s=j) / self.fly.net.scale
                    else:
                        sc, _ = self.bank.predict(Y_p[li, j], u_p[li], k_p[li], s=np.full(len(loc), j)); sc = sc[0]
                V[loc, j] = sc.float().cpu().numpy()
            if self.chain == "sol":
                self.fly.lines = dict(self.lines["plastic"]); self.fly.sizings = {k: list(v) for k, v in self.sizing["plastic"].items()}
            else:
                self.fly.chain_lines[self.chain] = dict(self.lines["plastic"]); self.fly.chain_sizings[self.chain] = {k: list(v) for k, v in self.sizing["plastic"].items()}
        ch = getattr(self, "chain", "sol")
        d = fly_selector.fly_decide(self.fly, ctx.X, X_COLS, np.where(np.isfinite(V), V, -np.inf),
                                    **_chain_kw(fly_selector.fly_decide, ch))
        self._live_pass = (ctx.m1, "autonomous", (Y_p, u_p, k_p, has_plastic_D))
        return {"decision": d, "picks": int(sum(1 for x in d["strategy"] if x is not None))}

    def _decide(self, ctx) -> dict:
        """The live phase's scoring (live money first, CLAUDE.md):
        - in autonomous mode (``FLY_TEACHER_GATE=False``): single plastic forward pass + ``fly_decide()``;
        - in teacher-gated mode: one pass of the teacher's stack gives its decision and scores, then the fly scores
          only the rows its teacher would trade (propagating ``D=bank_D[0]`` end-to-end when ``FLY_SCORE='own'``
          identically to ``_score()``). Everything else waits for ``after_minute()``."""
        if not config.FLY_TEACHER_GATE:
            return self._decide_autonomous(ctx)
        now_s = self._ctx_now(ctx)
        n = len(ctx.mints)
        if not n:
            return self._score(ctx.conn, ctx)
        ch = getattr(self, "chain", "sol")
        per = strategies.decide_all(self.teacher_live, ctx.X, X_COLS, ctx.t_start, **_chain_kw(strategies.decide_all, ch))
        td = self._teacher_decision(ctx, per)
        tv = fly_selector.teacher_scores_of(per, self.names, n) if config.FLY_SCORE == "teacher" else None
        V = np.full((n, len(self.names)), -np.inf); F = np.full((n, len(self.names)), np.nan)
        need = np.asarray([i for i in range(n) if td["allow"][i] and td["strategy"][i] in self.names], dtype=int)
        if len(need):
            Xn = ctx.X[need]
            X_sub = Xn[:, self.idx]
            with self.fly_lock:                               # another chain's live phase may be scoring on the same model
                self._decay_bank(now_s)
                bank_D = getattr(self.bank, "D", None)
                has_plastic_D = bool(config.FLY_SCORE == "own" and bank_D is not None and bool((bank_D[0] != 0).any()))
                if has_plastic_D:
                    Y_p, u_p, _k_p = self.fly.parts_all(X_sub, D=bank_D[0])
                    Y, u0, k = self.fly.parts_all(X_sub)
                else:
                    Y, u0, k = self.fly.parts_all(X_sub)
                    Y_p, u_p = Y, u0
                for j, name in enumerate(self.names):         # score every teacher-allowed row even if a newer selector moved triggers
                    q = np.asarray([p for p, i in enumerate(need) if td["strategy"][i] == name and (tv is None or np.isfinite(tv[i, j]))], dtype=int)
                    if not len(q):
                        continue
                    li = torch.as_tensor(q, device=Y.device); s = np.full(len(q), j)
                    y = self._head(Y[li, j], tv, need[q], j, u0[li])
                    with torch.no_grad():
                        if has_plastic_D:
                            sc = self.fly.net.readout(Y_p[li, j], u_p[li], k[li], D=None, s=j) / self.fly.net.scale
                        else:
                            sc, _ = self.bank.predict(y, u0[li], k[li], s=s); sc = sc[0]
                        fr = self.bank.frozen(y, u0[li], s=s)
                    V[need[q], j] = sc.float().cpu().numpy(); F[need[q], j] = fr.float().cpu().numpy()
        else:
            with (getattr(self, "fly_lock", None) or contextlib.nullcontext()):
                self._decay_bank(now_s)
        self._live_pass = (ctx.m1, td, tv)
        d = self._gated(ctx, V, F, td)
        return {"decision": d, "picks": int(d["allow"].sum())}

    def _score(self, conn, ctx, live_pass: tuple | None = None, auto_parts: tuple | None = None) -> dict:
        """Every eligible row scored by the plastic fly and its shadow and tagged, and the minute's decision. ``live_pass``:
        (teacher decision, teacher scores) the live phase already decided on (``_decide``), reused. ``auto_parts``:
        (Y_p, u_p, k_p, has_plastic_D) from ``_decide_autonomous``, reused when full-brain capture is not needed."""
        self._decay_bank(self._ctx_now(ctx))
        n = len(ctx.mints); empty = {"strategy": np.full(n, None, dtype=object), "score": np.full(n, -1.0), "hold_s": np.zeros(n), "threshold": np.full(n, np.inf),
                                     "tables": [[] for _ in range(n)]}
        if not n:
            return {"decision": empty, "picks": 0}
        X = ctx.X[:, self.idx]
        own_mode = config.FLY_SCORE == "own"
        bank_D = getattr(self.bank, "D", None)
        has_plastic_D = bool(own_mode and bank_D is not None and bool((bank_D[0] != 0).any()))
        H = None
        if auto_parts is not None and not self.capture_ok and auto_parts[3] == has_plastic_D:
            if has_plastic_D:
                Y_p, u_p, _k_p, _ = auto_parts
                Y, u0, k = self.fly.parts_all(X)
            else:
                Y, u0, k, _ = auto_parts
                Y_p, u_p = Y, u0
        elif has_plastic_D:
            # End-to-end autonomous mode: propagate plastic KC→MBON weights D through the full connectome into DESCENDING
            Y_p, u_p, _k_p, H = self.fly.parts_all_h(X, D=bank_D[0])
            Y, u0, k = self.fly.parts_all(X)
        else:
            Y, u0, k, H = self.fly.parts_all_h(X)
            Y_p, u_p = Y, u0
        trig = self.fly.triggers(ctx.X, X_COLS)
        if H is not None:
            self._capture(H, trig, ctx.t_start); del H
        if not self.nu_set or self.fill_choice:
            # Avoid estimating nu or choosing fill compartments on one tiny minute: buffer at least 256 rows if legacy
            # checkpoints lacked bootstrap plastic_init.
            wu = getattr(self, "_warmup_u0", None); wk = getattr(self, "_warmup_k", None)
            if wu is not None and wk is not None:
                wu.append(u0.detach().cpu()); wk.append(k.detach().cpu())
                tot_w = sum(len(x) for x in wu)
                if tot_w >= 256:
                    u_buf = torch.cat(wu).to(u0.device); k_buf = torch.cat(wk).to(k.device)
                    wu.clear(); wk.clear()
                    if not self.nu_set:
                        self.bank.estimate_nu(Y[:, 0], u_buf, k_buf); self.nu_set = True
                    if self.fill_choice:
                        self._choose_fill(u_buf, k_buf)
            else:
                if not self.nu_set:
                    self.bank.estimate_nu(Y[:, 0], u0, k); self.nu_set = True
                if self.fill_choice:
                    self._choose_fill(u0, k)
        t = ctx.t_start; ts = datetime.fromtimestamp(t, timezone.utc); rows = []; ta = self._teacher_allow(ctx.X, t)
        fill_on = bool(self.bank.fill.any())
        V = np.full((n, len(self.names)), -np.inf); F = np.full((n, len(self.names)), np.nan)
        gated = config.FLY_TEACHER_GATE
        if config.FLY_SCORE == "teacher" and self.teacher_live is None:      # it starts from its teacher's score: none, no score
            return {"decision": no_teacher(n), "picks": 0}
        if live_pass is not None:
            td, tv = live_pass
        else:
            td = self._teacher_decision(ctx) if gated and self.teacher_live is not None else None
            tv = self._teacher_scores(ctx.X, t)
        th_map = getattr(self, "_tag_holds", None)
        tx_map = getattr(self, "_tag_x", None)
        for j, name in enumerate(self.names):
            cand = trig[:, j]
            if td is not None:
                cand = cand | ((td["strategy"] == name) & td["allow"])
            loc = np.flatnonzero(cand)
            if tv is not None:
                loc = loc[np.isfinite(tv[loc, j])]                   # a candidate its teacher scores
            if not len(loc):
                continue
            li = torch.as_tensor(loc, device=Y.device)
            y = self._head(Y[li, j], tv, loc, j, u0[li])
            with torch.no_grad():
                if has_plastic_D:
                    sc = self.fly.net.readout(Y_p[li, j], u_p[li], k[li], D=None, s=j) / self.fly.net.scale
                else:
                    sc, _ = self.bank.predict(y, u0[li], k[li], s=np.full(len(loc), j)); sc = sc[0]
                fr = self.bank.frozen(y, u0[li], s=np.full(len(loc), j))
                fd = self.bank.pathway_scores(y, u0[li], k[li], s=np.full(len(loc), j))[1][0].float().cpu().numpy() if fill_on else None
            v, f = sc.float().cpu().numpy(), fr.float().cpu().numpy(); V[loc, j] = v; F[loc, j] = f
            line, fline = self.lines["plastic"][name], self.lines["frozen"][name]
            al = ta.get(name)
            if al is None and td is not None:
                al = (td["strategy"] == name) & td["allow"]
            # Use active selector hold when gated and a newer deployed selector moved the strategy's hold
            row_holds = np.array([float(td["hold_s"][i]) if (td is not None and td.get("hold_s") is not None and td["strategy"][i] == name and td["hold_s"][i] > 0)
                                  else self.holds[name] for i in loc], dtype=np.float64)
            rows += [(ts, ctx.mints[i], name, int(row_holds[q] // 60), ctx.X[i].tolist(), float(v[q]), float(f[q]), line, fline, self.boot_id,
                      None if al is None else bool(al[i]), None if fd is None else float(fd[q])) for q, i in enumerate(loc)]
            if td is not None:   # gated: learn from the trades actually taken (teacher allowed minus learned veto)
                mine = np.array([td["strategy"][i] == name and bool(td["allow"][i]) and not (np.isfinite(v[q]) and np.isfinite(f[q]) and v[q] < f[q] - config.FLY_LEARNED_VETO)
                                 for q, i in enumerate(loc)], dtype=np.float32)
                w = torch.as_tensor(mine[None], dtype=sc.dtype, device=sc.device)
            elif gated:          # the gate is on but its teacher is not loaded: nothing to learn from until it is
                w = torch.zeros((1, len(loc)), dtype=sc.dtype, device=sc.device)
            else:
                w = plastic.row_weights(sc[None], torch.tensor([line], dtype=sc.dtype, device=sc.device))
            for h_val in np.unique(row_holds):
                sub = np.flatnonzero(row_holds == h_val)
                sli = torch.as_tensor(sub, device=y.device); lsub = loc[sub]
                keys_sub = [(t, ctx.mints[i], name) for i in lsub]
                if th_map is not None and h_val != self.holds[name]:
                    for ky in keys_sub:
                        th_map[ky] = float(h_val)
                if tx_map is not None:
                    for row_i, ky in zip(lsub, keys_sub):
                        tx_map[ky] = np.asarray(X[row_i], dtype=np.float32)
                self.pending.push(keys_sub, np.full(len(sub), t), t + float(h_val) + LABEL_LAG_S, y[sli], u0[li[sli]], k[li[sli]], w[:, sli], s=j)
            for i in loc:
                m = ctx.mints[i]; self.watch[m] = self.watch.get(m, 0) + 1
                q_ = self.bars.setdefault(m, deque(maxlen=BAR_KEEP)); b = ctx.bars.get(m)
                if b is not None and (not q_ or q_[-1][0] < b[0]):
                    q_.append(b)
        self._scored_rows = [r + (self.chain,) for r in rows]   # stored by after_minute (_store_scored): no row write before the live orders
        if self.chain == "sol":
            self.fly.lines = dict(self.lines["plastic"]); self.fly.sizings = {k: list(v) for k, v in self.sizing["plastic"].items()}
        else:                                                    # the shared model decides this chain's rows on this chain's lines
            self.fly.chain_lines[self.chain] = dict(self.lines["plastic"]); self.fly.chain_sizings[self.chain] = {k: list(v) for k, v in self.sizing["plastic"].items()}
        if td is not None:
            d = self._gated(ctx, V, F, td)
            return {"decision": d, "picks": int(d["allow"].sum())}
        if gated:                # never the ungated fly: it bought what the selector rejected and lost (2026-10-08)
            return {"decision": no_teacher(n), "picks": 0}
        ch = getattr(self, "chain", "sol")
        d = fly_selector.fly_decide(self.fly, ctx.X, X_COLS, np.where(np.isfinite(V), V, -np.inf), **_chain_kw(fly_selector.fly_decide, ch))
        return {"decision": d, "picks": int(sum(1 for x in d["strategy"] if x is not None))}

    def _teacher_scores(self, X: np.ndarray, t) -> np.ndarray | None:
        """[B, S] the teacher's own score of each row per strategy (NaN off its trigger) when the fly scores as its teacher
        plus its learned correction (config.FLY_SCORE = teacher), else None."""
        if config.FLY_SCORE != "teacher" or self.teacher_live is None:
            return None
        ch = getattr(self, "chain", None)
        return fly_selector.teacher_scores(self.teacher_live, X, t, self.names, X_COLS, **_chain_kw(fly_selector.teacher_scores, ch))

    def _head(self, y_own: torch.Tensor, tv: np.ndarray | None, loc: np.ndarray, j: int, u0: torch.Tensor) -> torch.Tensor:
        """The head output the bank scores with: the fly's own decoder output, or (FLY_SCORE = teacher) the one under which
        its frozen score is the teacher's score exactly (PlasticBank.head_for), so only its learning moves it."""
        if tv is None:
            return y_own
        return self.bank.head_for(torch.as_tensor(tv[loc, j], dtype=torch.float32, device=self.bank.dev), u0, s=np.full(len(loc), j))

    def _teacher_decision(self, ctx, per: dict | None = None) -> dict:
        """The deployed selector's decision on this minute's rows, with its live fail-closed rules. ``per``: its stack's
        ``decide_all`` on them, when the caller has it."""
        from .selector_session import fail_closed
        kw = {} if per is None else {"per": per}
        ch = getattr(self, "chain", None)
        kw = {**kw, **_chain_kw(strategies.decide, ch)}
        return fail_closed(self.teacher_groups, ctx.infos, strategies.decide(self.teacher_live, ctx.X, X_COLS, ctx.t_start, **kw))

    def _gated(self, ctx, V: np.ndarray, F: np.ndarray, td: dict | None = None) -> dict:
        """The fly's decision under its teacher: each row's strategy, trigger, line, win filter, gates, dump veto and
        fail-closed rules are the deployed selector's (agent/selector_session.fail_closed), so a fresh bootstrap trades the
        selector's set; the fly drops a teacher trade only where its learning has moved its score more than
        ``FLY_LEARNED_VETO`` below its bootstrap score (``vetoed``: those rows, which go live as the selector decided them
        while it holds the seat, ``on_minute``). A row the teacher blocks is recorded with the teacher's reason."""
        n = len(ctx.mints)
        td = td if td is not None else self._teacher_decision(ctx)
        strat = np.full(n, None, dtype=object); score = np.full(n, -1.0); hold = np.zeros(n); thr = np.full(n, np.inf)
        tables = [[] for _ in range(n)]; allow = np.zeros(n, bool); vetoed = np.zeros(n, bool); reason = np.full(n, "", dtype=object)
        t_m = td.get("size_margin"); t_c = td.get("pclean"); size_margin = np.full(n, np.nan); pclean = np.full(n, np.nan)
        for i in range(n):
            s_ = td["strategy"][i]
            if s_ is None or s_ not in self.names:
                continue
            j = self.names.index(s_); v, f = V[i, j], F[i, j]
            # the selector's own score, line and sizing table for the row: a gated fly buy is sized exactly as the selector
            # sizes it (agent/sizing.size_position; FLY_SIZING=kelly: the same Kelly band, fraction and caps; flat: flat),
            # its correctness bands at the selector's own P(clean) margin included
            strat[i] = s_; score[i] = float(td["score"][i]); thr[i] = float(td["threshold"][i]); tables[i] = td["tables"][i]
            hold[i] = float(td["hold_s"][i]) if td.get("hold_s") is not None and td["hold_s"][i] > 0 else self.holds[s_]    # the selector's own hold
            size_margin[i] = float(t_m[i]) if t_m is not None else np.nan; pclean[i] = float(t_c[i]) if t_c is not None else np.nan
            if not td["allow"][i]:
                reason[i] = f"selector: {td['reason'][i]}"
            elif np.isfinite(v) and np.isfinite(f) and v < f - config.FLY_LEARNED_VETO:
                reason[i] = f"learned veto: score {v:.3f} < bootstrap {f:.3f} - {config.FLY_LEARNED_VETO:g}"; vetoed[i] = True
            else:
                allow[i] = True; reason[i] = "trade"
        return {"strategy": strat, "score": score, "hold_s": hold, "threshold": thr, "tables": tables, "allow": allow, "vetoed": vetoed, "reason": reason,
                "size_margin": size_margin, "pclean": pclean}

    def _capture(self, H: torch.Tensor, trig: np.ndarray, t: float) -> None:
        """The console's brain view: this minute's mean activity over the rows some strategy's trigger fired on (every
        row when none did), kept for ``_write_capture`` (one file per minute, brain/activity.py) after the live orders.
        Never allowed to interrupt scoring."""
        self._activity = None
        if not self.capture_ok:
            return
        try:
            sel = np.flatnonzero(trig.any(1)); n_c = int(len(sel))
            m = (H.index_select(0, torch.as_tensor(sel, device=H.device)) if n_c else H).mean(0)
            self._activity = (t, activity.quantise(m), int(len(trig)), n_c)
        except Exception:
            self.capture_ok = False
            log.exception("brain activity capture disabled for this session")

    def _activity_dir(self) -> Path:
        base = activity_dir()
        return base if self.chain == "sol" else base.parent / f"activity_{self.chain}"

    def _write_capture(self) -> None:
        a, self._activity = self._activity, None
        if a is None or not self.capture_ok:
            return
        try:
            activity.write(self._activity_dir(), a[0], a[1], n_rows=a[2], n_cand=a[3], connectome=self.connectome_name)
        except Exception:
            self.capture_ok = False
            log.exception("brain activity capture disabled for this session")

    def _store_scored(self, conn) -> None:
        """The live phase's scored rows (``fly_scored``: pending rows keep the feature vector, so tags survive restarts)."""
        rows, self._scored_rows = self._scored_rows, []
        if rows:
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO fly_scored (ts, mint, strategy, hold_min, x, score, frozen_score, line, frozen_line, bootstrap_id, teacher_allow, fill_score, chain) "
                                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (ts, mint, strategy) DO NOTHING", rows)

    # ---- daily and hourly ----
    def _resolved(self, conn, since_resolved: float, cols: str, name: str) -> list[dict]:
        """A strategy's resolved rows whose labels became known after ``since_resolved`` (epoch s); a row still waiting for
        its live fill has its label."""
        return conn.execute(f"SELECT {cols} FROM fly_scored WHERE state IN ('resolved', 'awaiting_fill') AND label IS NOT NULL AND bootstrap_id = %s AND strategy = %s AND chain = %s "
                            "AND ts >= %s ORDER BY ts", (self.boot_id, name, self.chain,
                                                         datetime.fromtimestamp(since_resolved - self.holds[name] - LABEL_LAG_S, timezone.utc))).fetchall()

    def _calibrate(self, conn, now: float) -> None:
        day = datetime.fromtimestamp(now, timezone.utc).date()
        rule = fly_calibrate.RULE
        for name in self.names:
            rows = self._resolved(conn, now - fly_calibrate.WINDOW_DAYS * 86400.0, "ts, mint, score, frozen_score, label, teacher_allow", name)
            target = None
            if rule == "match":
                # the teacher's trades over the same rows are the budget; rows scored before it was recorded cannot count
                rows = [r for r in rows if r["teacher_allow"] is not None]
                if not rows:
                    log.info("fly %s: no scored rows with the teacher's decision yet; the line stays %.4f", name, self.lines["plastic"][name])
                    continue
            if not rows:
                continue
            ts = np.array([r["ts"].timestamp() for r in rows]); mint = np.array([r["mint"] for r in rows]); lab = np.array([r["label"] for r in rows], dtype=np.float64)
            if rule == "match":
                al = np.array([bool(r["teacher_allow"]) for r in rows]) & np.isfinite(lab)
                target = len(fly_calibrate.taken_idx(ts, mint, self.holds[name], np.flatnonzero(al)))
            # Calibrate ONCE on the frozen shadow's scores and share the line/sizing across plastic and frozen arms
            # (matching train/fly_replay._recalibrate so shadow governance compares plastic weights, not separate lines).
            cal = fly_calibrate.calibrate(ts, mint, self.holds[name], np.array([r["frozen_score"] for r in rows], dtype=np.float64), lab,
                                          prev_line=self.lines["frozen"][name], prev_sizing=self.sizing["frozen"][name], rule=rule, target_trades=target)
            if cal.changed:
                record_event("info", "fly", f"{self.chain} {name} line {self.lines['frozen'][name] * 100:+.2f}% → {cal.line * 100:+.2f}%",
                             {"chain": self.chain, "trades": cal.trades, "mean": cal.mean, "total": cal.total, "rule": rule, "teacher_trades": target})
            for arm in ("plastic", "frozen"):
                self.lines[arm][name], self.sizing[arm][name] = cal.line, cal.sizing
                conn.execute("INSERT INTO fly_calibrations (day, arm, line, sizing, trades, total, mean, window_days) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                             "ON CONFLICT (day, arm) DO UPDATE SET line = EXCLUDED.line, sizing = EXCLUDED.sizing, trades = EXCLUDED.trades, total = EXCLUDED.total, mean = EXCLUDED.mean",
                             (day, f"{arm}:{name}" if self.chain == "sol" else f"{arm}:{self.chain}:{name}", cal.line, json.dumps(cal.sizing), cal.trades,
                              cal.total, cal.mean, fly_calibrate.WINDOW_DAYS))

    def _drift(self, j: int) -> float:
        return float(self.bank.drift(j)[0]) if self.bank.learn.shape[0] > 1 else float(self.bank.drift()[0])

    def _checks(self, conn, now: float) -> dict:
        """The rollback checks per strategy (its own trades, its own channel's drift). They judge the outcome pathway
        against the market's labels, so its score here leaves out what the fill pathway adds (a fill veto drops trades
        whose labels are fine: counted, it would read as the plastic fly trailing its shadow); ``_fill_checks`` judges that."""
        out = {}
        for j, name in enumerate(self.names):
            rows = self._resolved(conn, now - gov.SHADOW_DAYS * 86400.0, "ts, mint, score, fill_score, line, frozen_score, frozen_line, label, teacher_allow", name)
            if rows:
                ts = np.array([r["ts"].timestamp() for r in rows]); mint = np.array([r["mint"] for r in rows]); lab = np.array([r["label"] for r in rows], dtype=np.float64)
                g = lambda c: np.array([np.nan if r[c] is None else r[c] for r in rows], dtype=np.float64)
                H = self.holds[name]; sc = g("score") - np.nan_to_num(g("fill_score")); fsc = g("frozen_score")
                if config.FLY_TEACHER_GATE and any(r.get("teacher_allow") is not None for r in rows):
                    ta = np.array([bool(r.get("teacher_allow")) for r in rows], dtype=bool)
                    veto = np.isfinite(sc) & np.isfinite(fsc) & (sc < fsc - config.FLY_LEARNED_VETO)
                    rp = lab[fly_calibrate.taken_idx(ts, mint, H, np.flatnonzero(ta & ~veto & np.isfinite(lab)))]
                    rf = lab[fly_calibrate.taken_idx(ts, mint, H, np.flatnonzero(ta & np.isfinite(lab)))]
                else:
                    rp = gov.picks_returns(ts, mint, H, sc, g("line"), lab); rf = gov.picks_returns(ts, mint, H, fsc, g("frozen_line"), lab)
                recent = ts + H + LABEL_LAG_S > now - gov.IC_HOURS * 3600.0
                out[name] = gov.check((rp, rf), (sc[recent], lab[recent]), self._drift(j),
                                      ic_frozen_rows=(fsc[recent], lab[recent]),
                                      return_cap=strategies.RANDOM_REMOVAL_CAP)
            else:
                out[name] = gov.check(None, None, self._drift(j), return_cap=strategies.RANDOM_REMOVAL_CAP)
        return out

    def _fill_checks(self, conn, now: float) -> dict:
        """The fill pathways against this chain's live fills: over ``FILL_IC_DAYS``, a strategy's fill pathway whose
        score changes correlate negatively with the live fill residuals that followed (at least ``FILL_IC_MIN`` of them)
        goes back to its bootstrap."""
        out: dict = {}
        if not bool(self.bank.fill.any()):
            return out
        for j, name in enumerate(self.names):
            rows = conn.execute("SELECT fill_score, fill FROM fly_scored WHERE fill IS NOT NULL AND fill_score IS NOT NULL AND bootstrap_id = %s AND strategy = %s "
                                "AND chain = %s AND ts >= %s", (self.boot_id, name, self.chain, datetime.fromtimestamp(now - FILL_IC_DAYS * 86400.0, timezone.utc))).fetchall()
            a = np.array([r["fill_score"] for r in rows], dtype=np.float64); b = np.array([r["fill"] for r in rows], dtype=np.float64)
            ic = float(np.corrcoef(a, b)[0, 1]) if len(rows) >= 3 and a.std() > 0 and b.std() > 0 else None
            out[name] = {"n": len(rows), "ic": ic, "drift": float(self.bank.drift(j, pathway="fill")[0])}
            if len(rows) >= FILL_IC_MIN and ic is not None and ic < 0 and not self.learning_frozen and name not in self.frozen:
                self.bank.reset_columns(self.bank.fill[j]); out[name]["reset"] = True
                record_event("warning", "fly", f"{self.chain} {name} fill pathway back to its bootstrap: its fill predictions ran against the fills (IC {ic:+.2f} over {len(rows)})", out[name])
        return out

    def _hourly(self, conn, now: float) -> None:
        hour = datetime.fromtimestamp(math.floor(now / 3600) * 3600 - 3600, timezone.utc)
        checks = self._checks(conn, now); self.last_checks = checks; fills = self._fill_checks(conn, now)
        h = self.hour_stats; first = checks.get(self.names[0]) or {}
        if self.brain is None and self.chain == "sol":
            conn.execute("INSERT INTO fly_updates (hour, n, mean_delta, mean_abs_delta, step, capped, drift, ic, detail) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (hour) DO NOTHING",
                         (hour, h["n"], h["sum_delta"] / h["n"] if h["n"] else None, h["sum_abs"] / h["n"] if h["n"] else None, h["step"], h["capped"],
                          max((c["drift"] for c in checks.values()), default=0.0), first.get("ic"),
                          json.dumps({"unknown": h["unknown"], "checks": checks, "chain": self.chain,
                                      "fill": {"n": h["fill_n"], "mean_delta": h["fill_sum_delta"] / h["fill_n"] if h["fill_n"] else None, "checks": fills}}, default=str)))
        self.hour_stats = self._empty_stats()
        good = not any(c["triggers"] for c in checks.values())
        sid = self._snapshot(conn, now, good, checks)
        for name, c in checks.items():
            if c["triggers"] and now >= self.checks_paused_until.get(name, 0.0) and not self.learning_frozen and name not in self.frozen:
                self._rollback(conn, now, c, sid, name=name)
        if self.brain is None:
            self._prune(conn, now)
        act_d = self._activity_dir()
        if self.capture_ok or act_d.exists():
            activity.prune(act_d, now - activity.KEEP_S)
        self._handover_check(conn, now)

    def _snapshot(self, conn, now: float, good: bool, checks: dict) -> int:
        d = fly_state_dir(); d.mkdir(parents=True, exist_ok=True)
        prefix = "snap" if self.chain == "sol" else f"snap_{self.chain}"
        path = d / f"{prefix}_{datetime.fromtimestamp(now, timezone.utc).strftime('%Y%m%dT%H%M')}.pt"
        payload = {"bank": self.bank.state(), "bootstrap_id": self.boot_id, "lines": self.lines, "sizing": self.sizing, "chain": self.chain}
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=d, prefix=f".{prefix}.", suffix=".tmp", delete=False) as tf:
                tmp_path = tf.name
                torch.save(payload, tf)
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    log.debug("failed removing temp state file %s", tmp_path, exc_info=True)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        note = {"bootstrap_id": self.boot_id, "chain": self.chain, "data": fly_selector.fly_version(self.chain), "score": config.FLY_SCORE, "good": good, "checks": checks,
                "drift": max((c["drift"] for c in checks.values()), default=0.0), "ic24": {k: c.get("ic") for k, c in checks.items()}}
        return int(conn.execute("INSERT INTO brain_snapshots (run_id, path, sha256, kind, note) VALUES (%s,%s,%s,'fly_plastic',%s) RETURNING id",
                                (self.run_id, str(path), sha, json.dumps(note, default=str))).fetchone()["id"])

    def _commands(self, conn, now: float) -> None:
        """Operator commands from the console (``send_command``): pause / resume learning, roll back now. Each independent
        chain fly reads its own ``command_key`` ('fly_command' for Solana, 'fly_command_<c>' for others)."""
        if self.brain is not None:
            return
        cmd_key = getattr(self, "command_key", COMMAND_KEY)
        r = conn.execute("DELETE FROM ui_settings WHERE key = %s RETURNING value", (cmd_key,)).fetchone()
        if not r or not r["value"]:
            return
        v = r["value"] if isinstance(r["value"], dict) else json.loads(r["value"])
        cmd = v.get("cmd")
        try:
            at_dt = datetime.fromisoformat(str(v["at"]).replace("Z", "+00:00"))
            if at_dt.tzinfo is None:
                at_dt = at_dt.replace(tzinfo=timezone.utc)
            age = datetime.now(timezone.utc).timestamp() - at_dt.timestamp()
        except (KeyError, TypeError, ValueError):
            record_event("warning", "fly", f"ignored operator command {cmd!r} with missing or invalid timestamp")
            return
        if not math.isfinite(age) or age > COMMAND_MAX_AGE_S or age < -COMMAND_MAX_AGE_S:
            record_event("warning", "fly", f"ignored a stale operator command {cmd!r} ({age / 60:.0f} min old)")
            return
        if cmd == "pause":
            self.learning_frozen = True; record_event("info", "fly", "learning paused by the operator")
        elif cmd == "resume":
            self.learning_frozen = False; self.frozen = []; self.rollbacks = {}; record_event("info", "fly", "learning resumed by the operator")
        elif cmd == "rollback":
            for j, name in enumerate(self.names):
                self._rollback(conn, now, {"triggers": ["operator"], "drift": self._drift(j)}, None, count=False, name=name)

    def _rollback(self, conn, now: float, checks: dict, from_sid: int | None, count: bool = True, name: str | None = None) -> None:
        """Restore one strategy's channel (its KC→MBON columns) from the newest good snapshot at least a day old, or the bootstrap."""
        name = name or self.names[0]; j = self.names.index(name); cols = self.bank.learn[j]
        target = None
        for r in conn.execute("SELECT id, path, sha256, note, ts FROM brain_snapshots WHERE kind = 'fly_plastic' AND ts <= %s ORDER BY id DESC",
                              (datetime.fromtimestamp(now - ROLLBACK_MIN_AGE_S, timezone.utc),)).fetchall():
            n = json.loads(r["note"] or "{}")
            ok = n.get("good") or not ((n.get("checks") or {}).get(name) or {}).get("triggers")
            if ok and n.get("bootstrap_id") == self.boot_id and n.get("chain", "sol") == self.chain and n.get("score", "own") == config.FLY_SCORE and Path(r["path"]).exists():
                target = r; break
        if target is not None:
            snap = plastic.PlasticBank(self.fly.net, [(0.0, math.inf)], fly_selector.SCALE, learn=self.bank.learn.cpu().numpy(), read=self.bank.read.cpu().numpy())
            st = _torch_load_verified(target["path"], expected_sha256=target.get("sha256"), allow_root=config.BRAIN_DIR)["bank"]
            snap.D = torch.zeros_like(snap.D); snap.D[:, snap.mask.bool()] = st["D"].to(snap.dev).float()
            self.bank.D[0][:, cols] = snap.D[0][:, cols]
        else:
            self.bank.D[0][:, cols] = 0.0
        self.checks_paused_until[name] = now + ROLLBACK_PAUSE_S
        self.rollbacks[name] = [t for t in self.rollbacks.get(name, []) if t > now - ROLLBACK_WINDOW_S] + ([now] if count else [])
        conn.execute("INSERT INTO fly_rollbacks (reason, checks, from_snapshot, to_snapshot) VALUES (%s,%s,%s,%s)",
                     (f"{name}: " + ", ".join(checks["triggers"]), json.dumps(checks, default=str), from_sid, target["id"] if target is not None else None))
        record_event("warning", "fly", f"{name} channel rolled back ({', '.join(checks['triggers'])})", {"to_snapshot": target["id"] if target is not None else "bootstrap (D = 0)", "checks": checks})
        if count and len(self.rollbacks[name]) >= ROLLBACK_LIMIT:
            self.frozen = sorted(set(self.frozen) | {name})       # this strategy's learning only: the others keep learning
            from ..train import pipeline
            pipeline.request_run(fly=True, reason=f"{name}: {len(self.rollbacks[name])} rollbacks in 7 days", chain=self.chain)
            record_event("error", "fly", f"{name} learning frozen after {len(self.rollbacks[name])} rollbacks in 7 days; re-bootstrap requested",
                         {"rollbacks": self.rollbacks, "frozen": self.frozen})

    def _prune(self, conn, now: float) -> None:
        rows = conn.execute("SELECT id, path, ts, note FROM brain_snapshots WHERE kind = 'fly_plastic' AND ts < %s ORDER BY ts DESC",
                            (datetime.fromtimestamp(now - SNAP_HOURLY_DAYS * 86400.0, timezone.utc),)).fetchall()
        kept_days: set = set(); drop = []
        for r in rows:
            try:
                rc = json.loads(r["note"] or "{}").get("chain", "sol")
            except ValueError:
                rc = "sol"
            if rc != self.chain:
                continue
            d = r["ts"].date()
            if d in kept_days:
                drop.append(r)
            else:
                kept_days.add(d)
        for r in drop:
            conn.execute("DELETE FROM brain_snapshots WHERE id = %s", (r["id"],))
            try:
                Path(r["path"]).unlink(missing_ok=True)
            except OSError:
                pass
        if self.chain == "sol":
            prune_scored(conn, now)

    def _handover_check(self, conn, now: float) -> None:
        """The seat review (Bryce, 2026-11-07: "If the fly underperforms the selector, the selector should take the lead. If
        the fly outperforms the selector, the fly should lead. This should be re-evaluated every 24 hours.").

        Every ``config.SEAT_REVIEW_HOURS`` it compares the return per unit staked (realized P&L over cost) of the positions this
        chain's fly book and selector book closed in the window -- not the P&L itself: the books size from their own paper
        wealth, so on the same picks the richer book made more in a rising market and lost more in a falling one, and the
        seat would follow the market (3 changes in 13 days on 2026-11-11..24, each on ~0.002 SOL) --: the last ``config.HANDOVER_DAYS`` (0: the whole race), never before this race began. The fly
        takes the lead once it has raced ``HANDOVER_MIN_RACE_DAYS``, closed ``HANDOVER_MIN_TRADES`` trades in the window and made more
        (as much, with ``HANDOVER_BEAT_SELECTOR`` off); the selector takes it back whenever it made more; a tie keeps the
        holder (``SEAT_TIE``). Both books trade throughout (agent/selector_session), so the two cover the same minutes. A seat the
        one-way handover gave (held, never reviewed: the selector book was retired since) keeps the fly in the lead and
        starts the window at the first review, when the selector book trades again."""
        if self.race_started_at is None:
            return
        last = handover.last_review(conn, self.chain)
        min_race_days = max(0.0, float(config.HANDOVER_MIN_RACE_DAYS))
        prev_min_race = (last or {}).get("min_race_days")
        if prev_min_race is None and last is not None and last.get("days") is not None:
            prev_min_race = float(last["days"])
        seat = handover.state(conn, self.chain); fly_leads = seat is not None
        fb, sb = self.BOOK, self.market.selector_book                 # this chain's race: its fly book against its selector book
        fly_halted = rails.book_halted(conn, fb)
        selector_halted = rails.book_halted(conn, sb)
        # Re-evaluate immediately when the minimum race holdout is shortened (or first decoupled from HANDOVER_DAYS)
        # OR when an incumbent fly is drawdown-halted while the selector book is healthy (paper-only book_state.halted
        # on paper_fly must never deadlock the seat review or strand live trading).
        holdout_shortened = (last is not None and not fly_leads and prev_min_race is not None
                             and min_race_days < float(prev_min_race))
        halted_yield = bool(fly_leads and fly_halted and not selector_halted)
        if last is not None and not holdout_shortened and not halted_yield and now - float(last.get("at") or 0.0) < config.SEAT_REVIEW_HOURS * 3600.0:
            return
        unit = self.market.unit
        at = datetime.fromtimestamp(now, timezone.utc).isoformat()
        if last is None and fly_leads and not halted_yield:
            handover.record_review(conn, {"at": now, "at_iso": at, "window_from": now, "lead": "fly", "changed": False, "chain": self.chain, "unit": unit, "min_race_days": min_race_days}, self.chain)
            record_event("info", "handover", f"seat reviews start on {self.market.name}: the fly keeps the lead, the selector book trades again "
                         "and the race window starts now", {"chain": self.chain, "seat": seat})
            return
        days = config.HANDOVER_DAYS
        since_s = handover.window_since(now, self.race_started_at, (last or {}).get("window_from"), days)
        since = datetime.fromtimestamp(since_s, timezone.utc)
        pnl = handover.tally_books(conn, fb, sb, since)
        fly_pnl, fly_cost, n_fly = pnl[fb]["pnl"], pnl[fb]["cost"], pnl[fb]["n"]
        sel_pnl, sel_cost, n_sel = pnl[sb]["pnl"], pnl[sb]["cost"], pnl[sb]["n"]
        ev = handover.evaluate(now, self.race_started_at, fly_pnl, fly_cost, n_fly, sel_pnl, sel_cost, n_sel, fly_leads,
                               days=days, min_race_days=min_race_days, min_trades=config.HANDOVER_MIN_TRADES,
                               beat_selector=config.HANDOVER_BEAT_SELECTOR, tie=SEAT_TIE,
                               fly_halted=fly_halted, selector_halted=selector_halted)
        fly_ret, sel_ret, lead = ev["fly_ret"], ev["sel_ret"], ev["lead"]
        detail = {"at": now, "at_iso": at, "since": since.isoformat(), "fly_pnl": fly_pnl, "selector_pnl": sel_pnl, "fly_return": fly_ret, "selector_return": sel_ret,
                  "fly_trades": n_fly, "selector_trades": n_sel, "fly_halted": fly_halted, "selector_halted": selector_halted,
                  "lead": lead, "changed": ev["changed"], "days": days, "min_race_days": min_race_days, "bootstrap": self.boot_id, "chain": self.chain, "unit": unit,
                  "window_from": (last or {}).get("window_from")}
        tally = (f"{100 * fly_ret:+.2f} % per {unit} staked ({fly_pnl:+.4f} {unit}) on {n_fly} trades vs the selector's {100 * sel_ret:+.2f} % "
                 f"({sel_pnl:+.4f} {unit}) on {n_sel} since {since:%Y-%m-%d %H:%M} UTC")
        if lead == "fly" and not fly_leads:
            handover.record(conn, {"at": at, "fly_pnl_sol": fly_pnl, "selector_pnl_sol": sel_pnl, "fly_trades": n_fly, "selector_trades": n_sel, "days": days,
                                   "min_race_days": min_race_days, "beat_selector": config.HANDOVER_BEAT_SELECTOR, "bootstrap": self.boot_id, "chain": self.chain, "unit": unit}, self.chain)
            record_event("info", "handover", f"the fly takes the lead on {self.market.name}: {tally}", detail)
        elif lead == "selector" and fly_leads:
            handover.clear(conn, self.chain)
            record_event("info", "handover", f"the selector takes the lead back on {self.market.name}: {tally}", detail)
        handover.record_review(conn, detail, self.chain)
