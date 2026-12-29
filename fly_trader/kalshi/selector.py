"""The Kalshi selector: the strategy stack (kalshi/strategies.py) fitted walk-forward by the shared machinery, judged on
its evaluation half and blind holdout against arm-matched random picks and market-implied probability calibration, and
saved atomically in safe non-pickle ``.skops`` format as ``brain_snapshots`` kind 'kalshi_selector'
(``data/brain/kalshi_selectors/kalshi_<ts>.skops``). Its deployed models are the visual fly's teacher (kalshi/fly.py);
the selector never trades a book of its own (decision of 2026-09-22: no race, no handover).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np

from .. import config
from ..db.apilog import record_event
from ..db.connection import transaction
from ..train import fly_replay as R
from ..train import model_io
from ..train import progress as prog
from ..train import strategies as S
from ..train.decisions import DecisionSet, day_ords, random_trades, summarize, taken_idx
from ..train.selector import MIN_EV, MIN_LINE_TRADES, deploy_decision
from . import decisions as KD
from .features import K_COLS, KALSHI_FEATURE_VERSION
from .mature import MAKER_WINDOW, STRIDE_MIN
from .strategies import KALSHI, effective, hold_s as arm_hold_s, in_universe, label, probability

log = logging.getLogger(__name__)
SELECTOR_DIR = config.BRAIN_DIR / "kalshi_selectors"
KIND = "kalshi_selector"
HOLDOUT_MIN_DAYS = 14
HOLDOUT_ALPHA = 0.05
HOLDOUT_GATE_VERSION = "kalshi-holdout-and-brier-mkt-v1"
GATE_FINGERPRINT = hashlib.sha256(
    json.dumps(
        {
            "gate_version": HOLDOUT_GATE_VERSION,
            "min_trades": int(MIN_LINE_TRADES),
            "min_days": HOLDOUT_MIN_DAYS,
            "alpha": HOLDOUT_ALPHA,
            "brier_baseline": "market_implied",
            "combinator": "AND",
            "return_cap": None,
        },
        sort_keys=True,
    ).encode("utf-8")
).hexdigest()[:16]
DATA_VERSION = {
    "features": KALSHI_FEATURE_VERSION,
    "stride": STRIDE_MIN,
    "selector": "kalshi-6",
    "arms": "taker+maker",
    "maker": MAKER_WINDOW,
    "gate": HOLDOUT_GATE_VERSION,
    "gate_fingerprint": GATE_FINGERPRINT,
    "cols": hashlib.sha1(",".join(K_COLS).encode()).hexdigest()[:8],
}


def day_clustered_ev_ci(
    returns: np.ndarray,
    days: np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = HOLDOUT_ALPHA,
    seed: int = 42,
) -> tuple[float | None, float | None, int]:
    """Day-clustered bootstrap CI for mean binary contract return (never treats same-day bets as i.i.d.)."""
    arr = np.asarray(returns, dtype=np.float64)
    d_arr = np.asarray(days)
    fin = np.isfinite(arr)
    r = arr[fin]
    d = d_arr[fin]
    if len(r) == 0:
        return None, None, 0
    uniq = np.unique(d)
    n_days = int(len(uniq))
    if n_days < 3:
        m = float(np.mean(r))
        return m, m, n_days
    sums = np.array([float(np.sum(r[d == u])) for u in uniq], dtype=np.float64)
    cnts = np.array([float(np.sum(d == u)) for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    boot = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    return float(np.quantile(boot, alpha / 2.0)), float(np.quantile(boot, 1.0 - alpha / 2.0)), n_days


def market_implied_prob(X: np.ndarray, cols: list[str], fallback_eff: np.ndarray | None = None) -> np.ndarray:
    """Market-implied probability baseline ``p_market in [0, 1]`` per row (from ``side_mid`` or ``(side_bid+side_ask)/2``)."""
    X = np.atleast_2d(X)
    n = len(X)
    if "side_mid" in cols:
        mid = X[:, cols.index("side_mid")].astype(np.float64) / 100.0
    elif "side_bid" in cols and "side_ask" in cols:
        mid = 0.5 * (X[:, cols.index("side_bid")].astype(np.float64) + X[:, cols.index("side_ask")].astype(np.float64)) / 100.0
    else:
        mid = np.full(n, np.nan, dtype=np.float64)
    if fallback_eff is not None:
        fb = np.asarray(fallback_eff, dtype=np.float64)
        bad = ~np.isfinite(mid) | (mid <= 0.0) | (mid >= 1.0)
        mid = np.where(bad, fb, mid)
    return np.clip(mid, 0.0, 1.0)


def market_brier_skill(
    p_hat: np.ndarray,
    p_market: np.ndarray,
    y_out: np.ndarray,
    *,
    min_n: int = 10,
) -> float | None:
    """Brier skill score strictly against the **market-implied probability baseline**: ``1 - BS_model / BS_market``.
    Never uses constant climatology ``mean(y_out)`` (which inflates skill on favorite-heavy markets)."""
    ph = np.clip(np.asarray(p_hat, dtype=np.float64), 0.0, 1.0)
    pm = np.clip(np.asarray(p_market, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_out, dtype=np.float64)
    ok = np.isfinite(ph) & np.isfinite(pm) & np.isfinite(y)
    if int(ok.sum()) < min_n:
        return None
    bs_model = float(np.mean((ph[ok] - y[ok]) ** 2))
    bs_market = float(np.mean((pm[ok] - y[ok]) ** 2))
    if bs_market <= 1e-12:
        return None
    return round(1.0 - bs_model / bs_market, 6)


def _extract_n_days(h: dict) -> int:
    for k in ("n_days", "days_traded"):
        v = h.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return int(v)
    v = h.get("days")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return int(v)
    return 0


def score_kalshi_holdout(ds: DecisionSet, models: dict, days: list) -> dict:
    """Market-native blind holdout scorer for Kalshi ``$0/$1`` binaries: unclipped binary returns (``return_cap=None``),
    day-clustered EV bootstrap CI + ``edge_p``, market-relative ``brier_skill`` (vs ``p_market``), arm-matched random
    baseline, and explicit ``gate_version`` / ``gate_fingerprint`` provenance."""
    if not days or not (models.get("strategies") or {}):
        return {}
    eligible = np.isin(day_ords(ds), [d.toordinal() for d in days]) & in_universe(ds.X, ds.cols)
    rows = np.flatnonzero(eligible)
    out: dict = {
        "days": [str(days[0]), str(days[-1])],
        "rows": int(len(rows)),
        "gate_version": HOLDOUT_GATE_VERSION,
        "gate_fingerprint": GATE_FINGERPRINT,
        "data_version": dict(DATA_VERSION),
        "brier_baseline": "market_implied",
    }
    if not len(rows):
        return out
    d = S.decide(models, ds.X[rows], ds.cols, ds.ts[rows], spec=KALSHI, off="")
    take = d["allow"]
    if not take.any():
        return {**out, "n": 0, "n_days": 0, "days_traded": 0, "ev_ci_lo": None, "ev_ci_hi": None, "edge_p": None, "brier_skill": None}
    idx = rows[take]
    hold_full = np.zeros(len(ds.y), dtype=np.float64)
    ret_full = np.full(len(ds.y), np.nan, dtype=np.float32)
    arm_full = np.full(len(ds.y), "", dtype=object)
    p_hat_full = np.full(len(ds.y), np.nan, dtype=np.float64)
    for name, m in models["strategies"].items():
        r = idx[d["strategy"][take] == name]
        if len(r):
            arm = str(m["hold_min"])
            hs = arm_hold_s(ds, arm)
            hold_full[r] = hs[r] if np.ndim(hs) else hs
            ret_full[r] = label(ds, arm)[r]
            arm_full[r] = arm
            ci = [ds.cols.index(c) for c in m["cols"]]
            p_hat_full[r] = np.clip(probability(m, ds.X[np.ix_(r, ci)]), 0.0, 1.0)
    tr = taken_idx(ds.ts, ds.mint, hold_full, idx)
    r_raw = np.asarray(ret_full[tr], dtype=np.float64)
    fin = np.isfinite(r_raw)
    tr = tr[fin]
    r_fin = np.maximum(r_raw[fin], -1.0)
    sc = S.score_trades(ds, tr, ret_full, days[0], return_cap=None)
    ev_ci_lo, ev_ci_hi, n_days = day_clustered_ev_ci(r_fin, ds.day[tr])
    ep = R.edge_p(r_fin, ds.day[tr])
    brier_skill = None
    if len(tr) >= 10 and getattr(ds, "outcome", None) is not None:
        eff_tr = np.array(
            [float(effective(ds.X[i:i + 1], ds.cols, str(arm_full[i]) or "taker")[0]) / 100.0 for i in tr],
            dtype=np.float64,
        )
        p_mkt = market_implied_prob(ds.X[tr], ds.cols, fallback_eff=eff_tr)
        brier_skill = market_brier_skill(p_hat_full[tr], p_mkt, ds.outcome[tr])
    # Arm-matched random baseline (unclipped $0/$1 binary returns)
    rnd_parts = []
    for arm in ("taker", "maker"):
        n_a = int((arm_full[tr] == arm).sum()) if len(tr) else 0
        if n_a > 0:
            rr = random_trades(ds, eligible, n_a, hold_s=arm_hold_s(ds, arm), returns=label(ds, arm))
            rr = rr[np.isfinite(rr)]
            if len(rr):
                rnd_parts.append(np.maximum(rr, -1.0))
    if rnd_parts:
        rnd = summarize(np.concatenate(rnd_parts))
    else:
        rr = random_trades(ds, eligible, max(1, len(tr)), hold_s=ds.hold_s, returns=ds.fwd_pess)
        rr = rr[np.isfinite(rr)]
        rnd = summarize(np.maximum(rr, -1.0))
    return {
        **out,
        **sc.dict(),
        "n_days": n_days,
        "days_traded": n_days,
        "ev_ci_lo": ev_ci_lo,
        "ev_ci_hi": ev_ci_hi,
        "edge_p": ep,
        "brier_skill": brier_skill,
        "random_mean": rnd.get("mean"),
    }


def holdout_passes(h: dict, *, require_native: bool = False) -> tuple[bool, str]:
    """The Kalshi stack trades only if its untouched holdout clears market-native binary bars and beats random picks.

    Market-native gate requires **AND** (never OR):
    - ``n >= MIN_LINE_TRADES``, ``mean > 0``, ``mean > random_mean``;
    - ``n_days >= 14`` distinct active trading days;
    - positive market-relative Brier skill (``brier_skill > 0`` vs market-implied probability);
    - AND daily-clustered statistical significance (``ev_ci_lo > 0`` and ``edge_p <= 0.05``).
    """
    if not h or not h.get("n"):
        return False, "no holdout trades"
    n = int(h["n"])
    m, rm = h.get("mean"), h.get("random_mean")
    if n < MIN_LINE_TRADES or m is None or not math.isfinite(float(m)) or float(m) <= 0.0:
        return False, f"its holdout fails the bars: {n} trades, mean {(m or 0) * 100:+.2f}%"
    if rm is not None and math.isfinite(float(rm)) and float(m) <= float(rm):
        return False, f"its holdout did not beat random picks ({float(m) * 100:+.2f}% vs {float(rm) * 100:+.2f}%)"

    has_native = any(k in h for k in ("ev_ci_lo", "brier_skill", "edge_p", "n_days", "days_traded"))
    if has_native or require_native:
        ev_ci_lo = h.get("ev_ci_lo")
        bs = h.get("brier_skill")
        ep = h.get("edge_p")
        n_days = _extract_n_days(h)
        if n_days < HOLDOUT_MIN_DAYS:
            return False, f"its holdout has too few distinct days ({n_days} < {HOLDOUT_MIN_DAYS})"
        brier_ok = bs is not None and math.isfinite(float(bs)) and float(bs) > 0.0
        has_ci = ev_ci_lo is not None and math.isfinite(float(ev_ci_lo))
        has_ep = ep is not None and math.isfinite(float(ep))
        if has_ci and has_ep:
            ev_ok = (float(ev_ci_lo) > 0.0) and (float(ep) <= HOLDOUT_ALPHA)
        elif has_ci:
            ev_ok = float(ev_ci_lo) > 0.0
        elif has_ep:
            ev_ok = float(ep) <= HOLDOUT_ALPHA
        else:
            ev_ok = False
        if not (ev_ok and brier_ok):
            return False, (
                f"its holdout failed market-native AND gate (requires BOTH statistical EV significance AND "
                f"positive market-relative Brier skill): n={n}, mean={float(m) * 100:+.2f}%, "
                f"ev_ci_lo={ev_ci_lo}, edge_p={ep}, brier_skill={bs}, n_days={n_days}"
            )
        return True, (
            f"its holdout made {float(m) * 100:+.2f}% per trade over {n} trades across {n_days} days "
            f"(ev_ci_lo={ev_ci_lo}, edge_p={ep}, brier_skill={bs})"
        )

    weeks = int(h.get("weeks") or 0)
    bars_ok = bool(h.get("base_ok")) if (weeks >= 5 or weeks == 0) else bool(n >= MIN_LINE_TRADES and float(m) > 0.0)
    if not bars_ok:
        return False, (f"its holdout fails the bars: {n} trades, mean {(m or 0) * 100:+.2f}%, {h.get('weeks_pos')}/{weeks} weeks positive"
                       f"{' (sign test passed)' if h.get('sign_ok') else ''}")
    return True, f"its holdout made {float(m) * 100:+.2f}% per trade over {n} trades, {h.get('weeks_pos')}/{weeks} weeks positive"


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


def save_artifact(m: KalshiSelectorModel, path: str | Path) -> tuple[Path, str]:
    """Atomically write ``m`` as a non-pickle ``.skops`` artifact (temp file + fsync + os.replace) and return ``(path, sha256)``."""
    p = Path(path)
    if p.suffix != ".skops":
        raise model_io.UnsafeModel(f"{p.name}: Kalshi selector artifacts must use safe non-pickle .skops format")
    model_io.save_selector(m, p)
    _, sha = model_io.load_verified_bytes(p, allow_root=p.parent)
    return p, sha


def load_verified_selector(
    path_str: str | None,
    want_sha: str | None,
    *,
    label: str = "kalshi_selector",
    allow_root: str | Path | None = None,
) -> KalshiSelectorModel | None:
    """Load a Kalshi selector strictly via ``model_io.load_verified_bytes`` (``O_NOFOLLOW`` ``dir_fd`` containment +
    SHA-256 verification on the single open fd, zero TOCTOU) and non-pickle ``skops.io.load(io.BytesIO(raw))``.
    Refuses ``.joblib``/pickle artifacts and untrusted types."""
    import skops.io as sio

    raw_path = str(path_str or "").strip()
    sha = str(want_sha or "").strip().lower()
    if not raw_path or not sha:
        log.warning("%s: missing artifact path or sha256; refusing unsafe load", label)
        return None
    p = Path(raw_path)
    if p.suffix != ".skops":
        log.error("%s: refusing non-.skops artifact %s (pickle/joblib formats are forbidden)", label, p.name)
        return None
    root = config.BRAIN_DIR if allow_root is None else Path(allow_root)
    try:
        raw, _actual = model_io.load_verified_bytes(p, allow_root=root, expected_sha256=sha)
        untrusted = set(sio.get_untrusted_types(data=raw)) - set(model_io.TRUSTED_SELECTOR_TYPES)
        if untrusted:
            log.error("%s: selector holds untrusted types %s; refusing load", label, sorted(untrusted))
            return None
        obj = sio.load(io.BytesIO(raw), trusted=model_io.TRUSTED_SELECTOR_TYPES)
        if not isinstance(obj, KalshiSelectorModel):
            log.error("%s: unexpected artifact type %s; refusing load", label, type(obj).__name__)
            return None
        return obj
    except FileNotFoundError:
        return None
    except Exception as e:
        log.error("%s: verified non-pickle load failed: %s", label, e)
        return None


def save(m: KalshiSelectorModel, run_id: str | None = None) -> tuple[Path, int]:
    SELECTOR_DIR.mkdir(parents=True, exist_ok=True)
    path = SELECTOR_DIR / f"kalshi_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.skops"
    path, sha = save_artifact(m, path)
    with transaction() as conn:
        row = conn.execute("INSERT INTO brain_snapshots (run_id, path, sha256, kind, note) VALUES (%s,%s,%s,%s,%s) RETURNING id",
                           (run_id, str(path), sha, KIND, json.dumps({"trained_through": m.trained_through, **m.metrics}, default=str))).fetchone()
    return path, int(row["id"])


def latest_current(conn, segment: str | None = None) -> dict | None:
    want_seg = (segment or "").strip().lower()
    for r in conn.execute("SELECT id, path, sha256, note FROM brain_snapshots WHERE kind = %s ORDER BY id DESC", (KIND,)).fetchall():
        try:
            meta = json.loads(r["note"] or "{}")
        except ValueError:
            continue
        p = Path(r["path"])
        if want_seg and want_seg != "all":
            meta_seg = str(meta.get("segment") or "all").strip().lower()
            if meta_seg != want_seg:
                continue
        if is_deployable(meta) and p.suffix == ".skops" and p.exists():
            return {**dict(r), "meta": meta}
    return None


def load_snapshot(snapshot_id: int) -> KalshiSelectorModel | None:
    with transaction() as conn:
        row = conn.execute("SELECT path, sha256 FROM brain_snapshots WHERE id = %s AND kind = %s", (snapshot_id, KIND)).fetchone()
    if not row:
        return None
    return load_verified_selector(row["path"], row.get("sha256"), label=f"{KIND}#{snapshot_id}")


def load_latest(segment: str | None = None) -> KalshiSelectorModel | None:
    with transaction() as conn:
        r = latest_current(conn, segment=segment)
    if not r:
        return None
    return load_verified_selector(r["path"], r.get("sha256"), label=f"{KIND}#{r['id']}")


def _filter_segment(ds: DecisionSet, segment: str | None) -> tuple[DecisionSet, str]:
    seg = (segment or "all").strip().lower() or "all"
    if seg != "all" and hasattr(ds, "category"):
        mask = np.asarray(ds.category == seg, dtype=bool)
        if not mask.any():
            raise ValueError(f"no Kalshi decision rows for segment {seg!r}")
        sub = ds.subset(mask)
        for attr in ("hold_s", "outcome", "side", "ticker", "category", "label_ts"):
            if hasattr(ds, attr):
                setattr(sub, attr, getattr(ds, attr)[mask])
        for attr in ("train_max_rows", "data_version", "gate", "return_cap"):
            if hasattr(ds, attr):
                setattr(sub, attr, getattr(ds, attr))
        ds = sub
    ds.segment = seg
    return ds, seg


def main(days: int | None = None, stop_event: threading.Event | None = None, holdout_days: int | None = None, segment: str | None = None) -> dict:
    """Fit on ``days`` (all when None), withholding the last ``holdout_days`` (default train/strategies.HOLDOUT_DAYS) from
    every fit; the holdout is scored once afterwards via market-native ``score_kalshi_holdout``, never used to choose
    anything — and the stack trades only if it passes the market-native AND holdout gate (``holdout_passes``)."""
    from ..ops.reset import reset_training_stats
    reset_training_stats("kalshi_selector", reason="kalshi selector training")
    prog.set_stop_event(stop_event); prog.clear()
    prog.update("kalshi selector: building decision points", 0, 1, force=True)
    t0 = time.time(); ds = KD.build(days=days)
    ds, seg = _filter_segment(ds, segment)
    ds.return_cap = None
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
    holdout = score_kalshi_holdout(ds, blind, stack.holdout_days) if blind is not None else {}
    deployable, reason = stack.deployable, stack.reason
    if deployable:
        h_ok, h_why = holdout_passes(holdout, require_native=True)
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
                     "data": DATA_VERSION, "segment": seg, "deployable": deployable, "deploy_reason": reason,
                     "model": {"kind": "kalshi-stack", "max_days_to_close": config.KALSHI_MAX_DAYS_TO_CLOSE, "max_spread": config.KALSHI_MAX_SPREAD_CENTS},
                     "rows": int(len(ds.y)), "days": len(ds.days), "first_day": str(ds.days[0]), "last_day": str(ds.days[-1])}
    path, sid = save(final)
    record_event("info", KIND, f"selector saved (snapshot {sid})", {"path": str(path), "segment": seg, "deployable": deployable, "reason": reason, **stack.evaluation})
    prog.update("kalshi selector: saved", 1, 1, force=True, snapshot_id=sid, deployable=deployable, deploy_reason=reason)
    log.info("kalshi selector saved: %s (snapshot %d) — %s: %s", path, sid, "put to work" if deployable else "NOT put to work", reason)
    return {"snapshot_id": sid, "segment": seg, "deployable": deployable, "deploy_reason": reason, "components": stack.components}
