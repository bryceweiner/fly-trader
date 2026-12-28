"""The Kalshi selector: the strategy stack (kalshi/strategies.py) fitted walk-forward by the shared machinery, judged on
its evaluation half against random picks at the same fee-inclusive prices, and saved as ``brain_snapshots`` kind
'kalshi_selector' (``data/brain/kalshi_selectors/kalshi_<ts>.joblib``). Its deployed models are the visual fly's
teacher (kalshi/fly.py); the selector never trades a book of its own (decision of 2026-09-22: no race, no handover).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np

from .. import config
from ..db.apilog import record_event
from ..db.connection import transaction
from ..train import progress as prog
from ..train import strategies as S
from ..train.decisions import DecisionSet, random_trades, summarize
from ..train.selector import MIN_EV, MIN_LINE_TRADES, deploy_decision
from . import decisions as KD
from .features import K_COLS, KALSHI_FEATURE_VERSION
from .mature import MAKER_WINDOW, STRIDE_MIN
from .strategies import KALSHI, effective, probability

log = logging.getLogger(__name__)
SELECTOR_DIR = config.BRAIN_DIR / "kalshi_selectors"
KIND = "kalshi_selector"
DATA_VERSION = {"features": KALSHI_FEATURE_VERSION, "stride": STRIDE_MIN, "selector": "kalshi-5", "arms": "taker+maker", "maker": MAKER_WINDOW, "gate": "significance",
                "cols": hashlib.sha1(",".join(K_COLS).encode()).hexdigest()[:8]}


def holdout_passes(h: dict) -> tuple[bool, str]:
    """The Kalshi stack trades only if its untouched holdout clears market-native binary bars and beats random picks.

    Prefers day-clustered EV CI (``ev_ci_lo > 0`` with ``n_days >= 14``) or ``brier_skill > 0`` / ``edge_p <= 0.05``
    when provided; falls back cleanly to ``base_ok`` / weekly sign test for legacy summary dicts lacking daily stats.
    """
    if not h or not h.get("n"):
        return False, "no holdout trades"
    n = int(h["n"])
    m, rm = h.get("mean"), h.get("random_mean")
    if n < MIN_LINE_TRADES or m is None or m <= 0:
        return False, f"its holdout fails the bars: {n} trades, mean {(m or 0) * 100:+.2f}%"
    if rm is not None and m <= rm:
        return False, f"its holdout did not beat random picks ({m * 100:+.2f}% vs {rm * 100:+.2f}%)"
    # Market-native day-clustered bootstrap / Brier-skill / EV CI gate (avoids low-power 6-week sign test)
    if "ev_ci_lo" in h or "brier_skill" in h or "edge_p" in h:
        ev_ci_lo = h.get("ev_ci_lo")
        bs = h.get("brier_skill")
        ep = h.get("edge_p")
        n_days = int(h.get("days") or h.get("n_days") or 0)
        if n_days and n_days < 14:
            return False, f"its holdout has too few distinct days ({n_days} < 14)"
        ev_ok = (ev_ci_lo is not None and float(ev_ci_lo) > 0.0) or (ep is not None and float(ep) <= 0.05)
        brier_ok = (bs is not None and float(bs) > 0.0)
        if not (ev_ok or brier_ok):
            return False, (
                f"its holdout lacks statistical edge: {n} trades, mean {m * 100:+.2f}%, "
                f"ev_ci_lo={ev_ci_lo}, edge_p={ep}, brier_skill={bs}"
            )
        return True, (
            f"its holdout made {m * 100:+.2f}% per trade over {n} trades "
            f"(ev_ci_lo={ev_ci_lo}, edge_p={ep}, brier_skill={bs})"
        )
    weeks = int(h.get("weeks") or 0)
    bars_ok = bool(h.get("base_ok")) if (weeks >= 5 or weeks == 0) else bool(n >= MIN_LINE_TRADES and m > 0)
    if not bars_ok:
        return False, (f"its holdout fails the bars: {n} trades, mean {(m or 0) * 100:+.2f}%, {h.get('weeks_pos')}/{weeks} weeks positive"
                       f"{' (sign test passed)' if h.get('sign_ok') else ''}")
    return True, f"its holdout made {m * 100:+.2f}% per trade over {n} trades, {h.get('weeks_pos')}/{weeks} weeks positive"


def is_current(meta: dict | None) -> bool:
    d = (meta or {}).get("data")
    return bool(meta) and isinstance(d, dict) and all(d.get(k) == v for k, v in DATA_VERSION.items())


def is_deployable(meta: dict | None) -> bool:
    return is_current(meta) and bool(meta.get("deployable"))


@dataclass
class KalshiSelectorModel:
    """The deployed stack (``train/strategies.final_models`` under the Kalshi spec): per strategy its classifier, line
    (a minimum edge), arm and sizing; ``decide`` is the shared decision with the Kalshi spec."""
    stack: dict
    cols: list[str]
    trained_through: str
    metrics: dict = field(default_factory=dict)
    # Holdout-blind refit {"models", "fit_through", "holdout_days"} so the Kalshi fly bootstrap distils a teacher that
    # never saw its calibration week (kalshi/fly.deployed_teacher).
    blind: dict = field(default_factory=dict)

    @property
    def strategies(self) -> list[str]:
        return list((self.stack.get("strategies") or {}).keys())

    def decide(self, X: np.ndarray, cols: list[str], t_start) -> dict:
        return S.decide(self.stack, X, cols, t_start, spec=KALSHI)

    def decide_all(self, X: np.ndarray, cols: list[str], t_start) -> dict:
        return S.decide_all(self.stack, X, cols, t_start, spec=KALSHI)

    def probabilities(self, X: np.ndarray, cols: list[str]) -> dict[str, np.ndarray]:
        """Each strategy's p̂(side pays) on every row (the fly's distillation targets)."""
        out = {}
        for name, m in (self.stack.get("strategies") or {}).items():
            ci = [cols.index(c) for c in m["cols"]]
            out[name] = probability(m, np.atleast_2d(X)[:, ci])
        return out


def save(m: KalshiSelectorModel, run_id: str | None = None) -> tuple[Path, int]:
    SELECTOR_DIR.mkdir(parents=True, exist_ok=True)
    path = SELECTOR_DIR / f"kalshi_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.joblib"
    joblib.dump(m, path); sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with transaction() as conn:
        row = conn.execute("INSERT INTO brain_snapshots (run_id, path, sha256, kind, note) VALUES (%s,%s,%s,%s,%s) RETURNING id",
                           (run_id, str(path), sha, KIND, json.dumps({"trained_through": m.trained_through, **m.metrics}, default=str))).fetchone()
    return path, int(row["id"])


def _load_verified_joblib(path_str: str | None, want_sha: str | None, *, label: str = "kalshi_selector"):
    """Verify ``BRAIN_DIR`` containment and DB ``sha256`` BEFORE invoking ``joblib.load``."""
    raw = str(path_str or "")
    sha = str(want_sha or "").strip().lower()
    if not raw or not sha:
        log.warning("%s: missing artifact path or sha256; refusing unsafe load", label)
        return None
    p = Path(raw)
    if not p.is_file():
        return None
    try:
        base = config.BRAIN_DIR.resolve()
        resolved = p.resolve()
        if not resolved.is_relative_to(base):
            log.error("%s: artifact path %s escapes BRAIN_DIR %s; refusing load", label, resolved, base)
            return None
        actual = hashlib.sha256(resolved.read_bytes()).hexdigest().lower()
        if not hmac.compare_digest(actual, sha):
            log.error("%s: sha256 mismatch (expected %s, got %s); refusing load", label, sha, actual)
            return None
        return joblib.load(resolved)
    except Exception as e:
        log.warning("%s: verified joblib load failed: %s", label, e)
        return None


def latest_current(conn, segment: str | None = None) -> dict | None:
    for r in conn.execute("SELECT id, path, sha256, note FROM brain_snapshots WHERE kind = %s ORDER BY id DESC", (KIND,)).fetchall():
        try:
            meta = json.loads(r["note"] or "{}")
        except ValueError:
            continue
        if is_deployable(meta) and Path(r["path"]).exists():
            return {**dict(r), "meta": meta}
    return None


def load_snapshot(snapshot_id: int) -> KalshiSelectorModel | None:
    with transaction() as conn:
        row = conn.execute("SELECT path, sha256 FROM brain_snapshots WHERE id = %s AND kind = %s", (snapshot_id, KIND)).fetchone()
    if not row:
        return None
    obj = _load_verified_joblib(row["path"], row.get("sha256"), label=f"{KIND}#{snapshot_id}")
    return obj if isinstance(obj, KalshiSelectorModel) else None


def load_latest(segment: str | None = None) -> KalshiSelectorModel | None:
    with transaction() as conn:
        r = latest_current(conn, segment=segment)
    if not r:
        return None
    obj = _load_verified_joblib(r["path"], r.get("sha256"), label=f"{KIND}#{r['id']}")
    return obj if isinstance(obj, KalshiSelectorModel) else None


def main(days: int | None = None, stop_event: threading.Event | None = None, holdout_days: int | None = None) -> dict:
    """Fit on ``days`` (all when None), withholding the last ``holdout_days`` (default train/strategies.HOLDOUT_DAYS) from
    every fit; the holdout is scored once afterwards, never used to choose anything — but the stack trades only if it
    passes there too (``holdout_passes``)."""
    from ..ops.reset import reset_training_stats
    reset_training_stats("kalshi_selector", reason="kalshi selector training")
    prog.set_stop_event(stop_event); prog.clear()
    prog.update("kalshi selector: building decision points", 0, 1, force=True)
    t0 = time.time(); ds = KD.build(days=days)
    log.info("kalshi decision points: %d rows, %d days, taker universe mean %+.2f%%, maker filled %.0f%% (%.0fs)", len(ds.y), len(ds.days),
             ds.fwd_pess.mean() * 100, np.isfinite(ds.fwd_h["maker"]).mean() * 100, time.time() - t0)
    stack = S.fit_stack(ds, stop_event, holdout_days_n=holdout_days, spec=KALSHI)
    for c in stack.components:
        log.info("component %-28s %s — %s", c["name"], "PASSED" if c["passed"] else "dropped", c["reason"])
        record_event("info", KIND, f"component {c['name']}: {'passed' if c['passed'] else 'dropped'}", c)
    if stop_event is not None and stop_event.is_set():
        return {"stopped": True}
    prog.update("kalshi selector: fitting the deployable models on every day", 0, 1, force=True)
    models = S.final_models(ds, stack, spec=KALSHI) if stack.fits else {"strategies": {}, "spec": "kalshi"}
    blind = S.final_models(ds, stack, exclude_days=stack.holdout_days, spec=KALSHI) if stack.holdout_days and stack.fits else None
    holdout = S.score_holdout(ds, blind, stack.holdout_days, spec=KALSHI) if blind is not None else {}
    deployable, reason = stack.deployable, stack.reason
    if deployable:
        h_ok, h_why = holdout_passes(holdout)
        deployable = h_ok; reason = f"{reason}; {h_why}"
    final = KalshiSelectorModel(stack=models, cols=list(ds.cols), trained_through=str(ds.days[-1]))
    if blind is not None and blind.get("strategies"):
        hd = sorted(stack.holdout_days)
        final.blind = {"models": blind, "fit_through": str(hd[0] - timedelta(days=1)), "holdout_days": [str(hd[0]), str(hd[-1])]}
    final.metrics = {"walk_forward": {**stack.evaluation, "days": None}, "selection": stack.selection, "random_baseline": {"mean": stack.evaluation.get("random_mean")},
                     "components": stack.components,
                     "strategies": {k: {x: v[x] for x in ("line", "hold_min", "thr", "high", "sizing", "selection", "evaluation")} for k, v in models["strategies"].items()},
                     "combine": stack.combine, "veto": {k: v for k, v in (stack.veto or {}).items() if k not in ("p",)} or None, "fallback": stack.fallback,
                     "holdout": holdout, "costs": "Kalshi taker fee (factor x series multiplier x P(1-P)) at the ask; maker one tick above the bid (below the ask) "
                                                  "+ maker fee where charged, filled on the ask reaching it or a taker sale into it within the order's life",
                     "data": DATA_VERSION, "deployable": deployable, "deploy_reason": reason,
                     "model": {"kind": "kalshi-stack", "max_days_to_close": config.KALSHI_MAX_DAYS_TO_CLOSE, "max_spread": config.KALSHI_MAX_SPREAD_CENTS},
                     "rows": int(len(ds.y)), "days": len(ds.days), "first_day": str(ds.days[0]), "last_day": str(ds.days[-1])}
    path, sid = save(final)
    record_event("info", KIND, f"selector saved (snapshot {sid})", {"path": str(path), "deployable": deployable, "reason": reason, **stack.evaluation})
    prog.update("kalshi selector: saved", 1, 1, force=True, snapshot_id=sid, deployable=deployable, deploy_reason=reason)
    log.info("kalshi selector saved: %s (snapshot %d) — %s: %s", path, sid, "put to work" if deployable else "NOT put to work", reason)
    return {"snapshot_id": sid, "deployable": deployable, "deploy_reason": reason, "components": stack.components}
