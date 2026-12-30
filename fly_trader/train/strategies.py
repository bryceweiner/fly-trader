"""The selector's strategy stack (2026-09-15): three sub-strategies, a per-strategy win filter (meta-label), a dump
veto and hour/market gates, every parameter chosen by the walk-forward and one objective.

Objective (``Score``): on the walk-forward's selection half, among settings with ≥ ``WIN_MIN`` winning trades, profit
factor ≥ ``PF_MIN`` and ≥ ``selector.MIN_LINE_TRADES`` trades, the one with the
most total net profit (fixed size, one position per token, each position's own hold). When no setting reaches the win
rate, the most profitable one that meets the other conditions is kept and flagged (``fallback``). Only the chosen
setting of a component is ever scored on the evaluation half, where it must meet the same bars; a filter (meta-label,
veto, gates) must also beat removing the same number of trades at random (``RANDOM_SEEDS`` draws). Search ranges come
from the data: thresholds over deciles and tail percentiles (``QUANTILES``) of the variable among the selection half's
candidates, holds over ``HOLDS_MIN``.

Strategies (each: a definitional candidate set, fitted trigger thresholds, its own GBM of the net return over its own
hold, its own line; each defined once, in ``REGISTRY``, and switched off without a retrain by ``config.STRATEGIES_OFF``):
- ``ev``: every tradable minute (today's selector), hold ``EV_HOLD``;
- ``capitulation``: a falling minute without insider selling (ret_1m < 0, insider_sell_share_1m = 0); thresholds on the
  drop size, the top seller's share and returning buyers (small-coin short-term reversal: Fičura & Colak 2023);
- ``breakout``: organic buying pressure at a new high (org_imb_5m > 0, buyers_slope > 0, at the 1 h or 3 h high);
  thresholds on organic imbalance, buyer growth and organic volume (order-flow and attention evidence, wash removed).
A per-strategy classifier of P(net return > 0), trained only on that strategy's out-of-sample candidates (nested
walk-forward; the primary score is one of its inputs), filters trades (Joubert 2022 meta-labeling): at the strategy's
own line it chooses only its cut-off, which must beat no cut-off at all. A multiclass
GBM of the loss tail gives P(return ≤ d) for dump levels d at tail quantiles of the selection half's pick returns
and vetoes buys (MemeTrans/MELT: rug risk). Hours and market-volume deciles whose selection-half profit factor is below 1
are blocked. The book keeps the passed strategies, and the rule between them, that together score best on the selection
half: a strategy the book does better without is dropped there. Where several of its strategies fire on a token-minute,
the one with the larger measured Kelly fraction (its sizing band) or the higher score wins.
"""
from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.stats import binom, t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import config, markets
from ..agent import sizing
from . import progress as prog
from .decisions import GROUPS, LEGACY_COLS, DecisionSet, day_ords, taken_idx
from .scaling import RobustScaler

log = logging.getLogger(__name__)
HOLDS_MIN = (10, 20, 30, 45, 60, 90, 120, 180, 240)
TB_HOLDS = (120, 240)            # Phase 3: path-aware Triple-Barrier (+50%/-30%) holds for ev_tb
BAG_SEEDS = 3                    # Phase 1: 3-seed GBDT bagging (cuts single-seed tail variance; plain list for skops safety)
STRAT_VERSION = 2                # walk-forward cache version (2: bagged wf_regress matching final_models; does not retire selectors)


@dataclass
class StackSpec:
    """What a trading type supplies to the stack machinery: its candidate sets, inputs, universe, labels and holds. The
    memecoin selector is ``MEMECOIN`` (the default of every function here); the Kalshi selector supplies its own
    (fly_trader/kalshi/strategies.py), where a "hold" is the arm (taker | maker) and every position is held to settlement."""
    name: str
    strategies: dict                 # name -> {"holds", "vars", "highs"}
    base_mask: object                # (name, X, cols, high) -> mask
    trigger_value: object            # (name, var, X, cols) -> values
    groups: dict                     # input groups the ev step tries, on top of legacy_cols
    legacy_cols: list
    ev_hold: object                  # the hold the input-group step fits at
    in_universe: object              # (X, cols) -> mask
    label: object                    # (ds, H) -> net return per row for hold H, or None when the set has no label for it
    hold_s: object                   # (ds, H) -> seconds: a scalar, or one per row
    oos: object                      # (ds, rows, y, col_idx, H, stop, label) -> out-of-sample score per row (NaN elsewhere)
    random_hold: object = None       # (ds) -> hold_s for the random baseline (None: ds.horizon_s)
    train_label: object = None       # optional (ds, name, H) -> training target (None: same as label; used by Phase 3 ev_tb)
EV_HOLD = 120
WIN_MIN, PF_MIN, SIGN_ALPHA = 0.65, 1.3, 0.05
# Memecoin day-clustered significance gate (prevents a single lucky UTC day or simultaneous correlated pumps from
# carrying a thin/noisy strategy past PF >= 1.30 on full horizons). Scales cleanly to split length on small fixtures.
MEMECOIN_T_ALPHA = 0.05
MEMECOIN_MIN_DAYS = 14
MEMECOIN_EVAL_MIN_DAYS = 7
# Perp-specific gate ("perps"): continuous unbounded symmetric returns with cross-asset correlation (BTC/ETH/SOL).
# Keeps PF >= PF_MIN (1.30) net of fees/slippage/funding (NO memecoin 65% win-rate bar, NO Kalshi binary weekly sign test),
# and requires a daily-clustered one-sided Student t-test p_day <= PERP_T_ALPHA (0.025, strictly tighter than 0.05) across
# >= PERP_MIN_DAYS distinct UTC trading days (so simultaneous correlated entries across majors are never pseudo-replicated).
PERP_T_ALPHA = 0.025
PERP_MIN_DAYS = 15
PERP_EVAL_MIN_DAYS = 8
# The bars a setting must clear, as a key: results fitted under another objective (train/wallet_skill.py's saved candidates)
# are discarded rather than compared with these. The weekly sign test is recorded but no longer required — with 9 weeks in
# each walk-forward half it demanded 8 winning weeks (89 %), a stricter bar than the 65 % winners it was meant to protect,
# and nothing in the corpus passed it (operator decision, 2026-09-16).
OBJECTIVE = f"win{WIN_MIN}-pf{PF_MIN}-trades-noweekly"
# A decision set may carry ``gate = "significance"`` (the Kalshi set does: kalshi/decisions.build): a setting then needs a
# positive mean and the weekly sign test (p ≤ SIGN_ALPHA) instead of PF ≥ PF_MIN and WIN_MIN winners. A contract held to
# settlement has its win rate fixed by its price and PF by price and edge together (bought at 95c, PF 1.3 takes a 1.3 %
# edge), and the Kalshi halves are long enough (~39 weeks each) for the sign test to be passable (operator decision,
# 2026-10-09).
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999)
LOSS_QUANTILES = (0.05, 0.10, 0.20, 0.30)
RANDOM_SEEDS = 20
PASSES = 2
PREDICT_CHUNK = 2_000_000       # rows scored at once out of sample: the block's own copy stays small
# The last three weeks are never fitted on: no strategy, filter, gate or input group may see them. The finished book is
# scored on them exactly once, for the record — never to decide anything, or they would stop being a holdout. At the
# book's observed rate (~48 trades a day) that is ~1,000 trades, an order of magnitude above MIN_LINE_TRADES.
HOLDOUT_DAYS = 21
# Rolling walk-forward (e.g. Solana SOL_TRAIN_DAYS=120): load enough history before SEL so every walk-forward block
# (SEL, EV, HO) and the final deployed refit train on the exact same trailing W-day window instead of starving SEL on a
# 21-day warmup. Chains with train_days=None (RH, ELY) keep the expanding walk-forward with WARMUP_DAYS=21 unchanged.
ROLLING_WF_EVAL_DAYS = 98     # 14 weeks (7w SEL + 7w EV) scored on top of the full rolling warmup
ROLLING_MIN_TEST_DAYS = 56    # minimum SEL+EV span before gracefully capping warmup on shorter corpora
RECENT_BOOK_DAYS = 28        # memecoins: the book (which passed strategies, which rule) is chosen on the walk-forward's last four weeks
CACHE_DIR = config.CORPUS_DIR / "stack_cache"
# Correctness (2026-10-24, the ideal-asset study): inside the EV line's picks the EV margin carries no information (rank
# correlation with the outcome +0.00 / +0.08 / +0.01 on selection / evaluation / holdout), while a classifier of a "clean"
# trade -- net ≥ CLEAN_RET over the strategy's hold and no checkpoint (HOLDS_MIN up to the hold) below CLEAN_DD -- trained on
# all of the strategy's candidates ranks them (+0.14 to +0.24 on Solana). The EV line stays the first screen; the Kelly
# bands are built on P(clean) instead of the margin, and the lowest band is Kelly 0: the gate. Only on the chains with
# markets.RULES 'clean_gate' (Solana; Robinhood Chain was neutral, and keeps its EV bands).
CLEAN_RET, CLEAN_DD = 0.05, -0.15
# The random-removal test clips each memecoin trade to [-100 %, +300 %]: unclipped, one Robinhood Chain moonshot
# (+226,678 %) decided it for #560's capitulation win filter (filtered 377 against random 2,524).
# Bounded $0/$1 binary markets (Kalshi) and perps set ``return_cap = None`` so a 10c binary (+9.0 payout) is NEVER clipped.
RANDOM_REMOVAL_CAP = 3.0
_UNSET = object()


def ds_return_cap(ds: DecisionSet | None, spec: "StackSpec | None" = None) -> float | None:
    """Resolve the market-parameterized upper return cap for ``ds``/``spec``:
    - Honours an explicit ``ds.return_cap`` attribute (including ``None`` for no upper clip).
    - Defaults to ``None`` for Kalshi ``$0/$1`` binaries (``gate == 'significance'`` or ``spec.name != 'memecoin'``)
      and perpetual futures (``gate == 'perps'``).
    - Defaults to ``RANDOM_REMOVAL_CAP`` (3.0) for unbounded Solana/EVM memecoins."""
    if ds is not None and hasattr(ds, "return_cap"):
        return getattr(ds, "return_cap")
    gate = getattr(ds, "gate", None) if ds is not None else None
    if gate in ("significance", "perps") or (spec is not None and getattr(spec, "name", None) != "memecoin"):
        return None
    return RANDOM_REMOVAL_CAP


def clip_returns(r, return_cap: float | None = RANDOM_REMOVAL_CAP) -> np.ndarray:
    """Clip net returns to ``[-1.0, return_cap]`` when ``return_cap`` is not None, or enforce only the ``-1.0``
    limited-liability floor when ``return_cap is None`` (e.g. Kalshi ``$0/$1`` binaries)."""
    arr = np.asarray(r, dtype=np.float64)
    if return_cap is None:
        return np.maximum(arr, -1.0)
    return np.clip(arr, -1.0, float(return_cap))


def _rss_gb() -> float:
    """The process's resident size now (ru_maxrss is a high-water mark and hides a climb)."""
    import psutil
    return psutil.Process().memory_info().rss / 2**30


def _gbm_params():
    from .selector import GBM_PARAMS
    return GBM_PARAMS


def _min_trades() -> int:
    from .selector import MIN_LINE_TRADES
    return MIN_LINE_TRADES


VALID_GATES = ("memecoin", "significance", "perps")


# ---------------------------------------------------------------- objective
@dataclass
class Score:
    n: int = 0
    win: float | None = None
    pf: float | None = None
    total: float = 0.0
    mean: float | None = None
    weeks: int = 0
    weeks_pos: int = 0
    sign_ok: bool = False
    gate: str = "memecoin"           # "memecoin" | "significance" (Kalshi) | "perps" (PF + daily-clustered t-test)
    min_n: int | None = None         # the trade minimum (None: selector.MIN_LINE_TRADES); an evaluation half's is EVAL_MIN_TRADES (_on_eval)
    pf_min: float | None = None      # optional per-chain PF bar override (None: global PF_MIN)
    days: int = 0                    # distinct active UTC trading days (daily-clustered test for gate == "perps")
    t_stat: float | None = None      # daily-clustered Student t-statistic of summed daily net returns
    p_val: float | None = None       # one-sided p-value for H0: E[daily_net_return] <= 0
    min_days: int | None = None      # optional distinct-day minimum override (PERP_EVAL_MIN_DAYS on eval half)

    def __post_init__(self) -> None:
        if self.gate not in VALID_GATES:
            raise ValueError(f"unknown Score gate {self.gate!r}; expected one of {VALID_GATES}")

    @property
    def base_ok(self) -> bool:
        need = _min_trades() if self.min_n is None else self.min_n
        if self.gate == "significance":
            return self.n >= need and self.mean is not None and self.mean > 0 and self.sign_ok
        pf_bar = PF_MIN if self.pf_min is None else self.pf_min
        if self.gate == "perps":
            min_d = PERP_MIN_DAYS if self.min_days is None else self.min_days
            return (
                self.n >= need and self.mean is not None and self.mean > 0
                and self.pf is not None and self.pf >= pf_bar
                and self.days >= min_d and self.p_val is not None and self.p_val <= PERP_T_ALPHA
            )
        if not (self.n >= need and self.pf is not None and self.pf >= pf_bar):
            return False
        if self.min_days is not None and self.days > 0 and self.days < self.min_days:
            return False
        if self.p_val is not None and (self.min_days is not None or self.days >= MEMECOIN_MIN_DAYS) and self.p_val > MEMECOIN_T_ALPHA:
            return False
        return True

    @property
    def admissible(self) -> bool:
        if self.gate in ("significance", "perps"):
            return self.base_ok
        return self.base_ok and self.win is not None and self.win >= WIN_MIN

    def dict(self) -> dict:
        d = {"n": self.n, "win": self.win, "pf": self.pf, "total": self.total, "mean": self.mean, "weeks": self.weeks, "weeks_pos": self.weeks_pos,
             "sign_ok": self.sign_ok, "admissible": self.admissible, "base_ok": self.base_ok, "gate": self.gate}
        if self.gate == "perps":
            d["days"] = self.days
            d["t_stat"] = self.t_stat
            d["p_val"] = self.p_val
        elif self.gate == "memecoin" and self.days > 0:
            # Use "active_days" (not "days") so score_holdout's date-span list out["days"] = [lo, hi] is never clobbered.
            d["active_days"] = self.days
            d["t_stat"] = self.t_stat
            d["p_val"] = self.p_val
        if self.pf_min is not None:
            d["pf_min"] = self.pf_min
        return d


# The evaluation half confirms what the selection half found, on about half its days: it needs the race's own minimum of
# trades (config.HANDOVER_MIN_TRADES), with the same profit-factor bar. Held to the selection half's MIN_LINE_TRADES it
# dropped the wallet-skill inputs at 87 evaluation trades and PF 1.98 after 472 at PF 1.51 (2026-10-24, Bryce: "excluding
# it is shooting ourselves in the foot"). Kalshi's significance gate keeps its own minimum.
EVAL_MIN_TRADES = 30


def _on_eval(s: "Score", *, eval_days: int | None = None) -> "Score":
    """``s`` judged as an evaluation half: memecoins/perps use ``EVAL_MIN_TRADES`` (and distinct-day minimums when
    evaluating a multi-day split via ``eval_days``)."""
    if s.gate == "significance":
        return s
    if s.gate == "perps":
        return replace(s, min_n=EVAL_MIN_TRADES, min_days=PERP_EVAL_MIN_DAYS)
    min_d = None if eval_days is None else min(MEMECOIN_EVAL_MIN_DAYS, max(1, int(eval_days)))
    return replace(s, min_n=EVAL_MIN_TRADES, min_days=min_d)


def _pf_min(ds: DecisionSet | None = None) -> float | None:
    v = getattr(ds, "pf_min", None) if ds is not None else None
    return float(v) if v is not None and float(v) > 0 else None


def bars(gate: str, pf_min: float | None = None) -> str:
    """The bars a setting must clear, in words."""
    pf_bar = PF_MIN if pf_min is None else pf_min
    if gate == "significance":
        return f"a positive mean with a weekly sign test p ≤ {SIGN_ALPHA:g}"
    if gate == "perps":
        return f"PF ≥{pf_bar:g} and daily-clustered t-test p ≤ {PERP_T_ALPHA:g}"
    return f"≥{WIN_MIN:.0%} winners and PF ≥{pf_bar:g}"


def score_trades(ds: DecisionSet, tr: np.ndarray, returns: np.ndarray, day0, *, return_cap=_UNSET) -> Score:
    r = np.asarray(returns[tr], dtype=np.float64); gate = getattr(ds, "gate", "memecoin"); pf_bar = _pf_min(ds)
    ok = np.isfinite(r); r = r[ok]; tr = np.asarray(tr)[ok]
    if len(r) == 0:
        return Score(gate=gate, pf_min=pf_bar)
    # Market-parameterized return cap: memecoins clip extreme moonshots at RANDOM_REMOVAL_CAP (3.0), while Kalshi
    # $0/$1 binaries (return_cap=None) keep exact natural payoffs (e.g. +9.0 on a 10c contract).
    cap = ds_return_cap(ds) if return_cap is _UNSET else return_cap
    r = clip_returns(r, return_cap=cap)
    g, l = r[r > 0].sum(), -r[r <= 0].sum()
    d_ords = np.array([(d - day0).days for d in ds.day[tr]], dtype=np.int64)
    wk = d_ords // 7
    tot = np.bincount(wk - wk.min(), weights=r) if len(wk) else np.array([])
    has = np.bincount(wk - wk.min()) > 0
    weeks = int(has.sum()); pos = int(((tot > 0) & has).sum())
    p = float(binom.sf(pos - 1, weeks, 0.5)) if weeks else 1.0          # P(X ≥ pos) under no edge
    # Daily-clustered one-sided Student t-test (sums same-day returns so correlated majors aren't pseudo-replicated)
    d_shift = d_ords - d_ords.min()
    d_has = np.bincount(d_shift) > 0
    d_r = np.bincount(d_shift, weights=r)[d_has]
    n_days = int(len(d_r))
    t_stat: float | None = None
    p_val: float | None = None
    if n_days >= 2:
        dm = float(d_r.mean())
        sd = float(d_r.std(ddof=1))
        if sd > 1e-12:
            t_stat = dm / (sd / math.sqrt(n_days))
            p_val = float(student_t.sf(t_stat, df=n_days - 1))
        elif dm > 0:
            t_stat, p_val = float("inf"), 0.0
        else:
            t_stat, p_val = float("-inf"), 1.0
    return Score(n=len(r), win=float((r > 0).mean()), pf=float(g / l) if l > 0 else float("inf"), total=float(r.sum()), mean=float(r.mean()),
                 weeks=weeks, weeks_pos=pos, sign_ok=p <= SIGN_ALPHA, gate=gate, pf_min=pf_bar,
                 days=n_days, t_stat=t_stat, p_val=p_val)


def score_pick(ds: DecisionSet, pick: np.ndarray, hold_s, returns: np.ndarray, day0, *, return_cap=_UNSET) -> Score:
    return score_trades(ds, taken_idx(ds.ts, ds.mint, hold_s, np.flatnonzero(pick)), returns, day0, return_cap=return_cap)


def better(a: Score, b: Score | None) -> bool:
    """a beats b under the objective: admissible first, then the fallback conditions, then total profit."""
    if b is None:
        return a.base_ok
    ka = (a.admissible, a.base_ok, a.total); kb = (b.admissible, b.base_ok, b.total)
    return ka > kb


def passes(s: Score, fallback: bool) -> bool:
    return s.admissible or (fallback and s.base_ok)


def beats_random_removal(ds: DecisionSet, pick_before: np.ndarray, pick_after: np.ndarray, hold_s, returns, day0,
                         hold_before=None, returns_before=None, *, return_cap=_UNSET) -> tuple[bool, dict]:
    """A filter must beat dropping the same number of trades at random from the unfiltered trades. Each book is scored
    with its own holds and returns: the filtered book's arrays hold nothing for a row the filter removed — a zero there
    would let a token re-enter within its own hold, and its return would count as zero profit rather than what it made.
    Uses ``ds``'s market-parameterized return cap (``RANDOM_REMOVAL_CAP`` for memecoins, ``None`` for Kalshi binaries)."""
    hb = hold_s if hold_before is None else hold_before
    rb = returns if returns_before is None else returns_before
    t0 = taken_idx(ds.ts, ds.mint, hb, np.flatnonzero(pick_before)); t1 = taken_idx(ds.ts, ds.mint, hold_s, np.flatnonzero(pick_after))
    raw0 = np.asarray(rb[t0], dtype=np.float64); raw1 = np.asarray(returns[t1], dtype=np.float64)
    cap = ds_return_cap(ds) if return_cap is _UNSET else return_cap
    r0 = clip_returns(raw0[np.isfinite(raw0)], return_cap=cap)
    r1 = clip_returns(raw1[np.isfinite(raw1)], return_cap=cap)
    after = float(r1.sum())
    k = max(0, len(r0) - len(r1))
    if k == 0 or len(r0) == 0:
        return after >= float(r0.sum()), {"filtered_total": after, "random_total": float(r0.sum()), "removed": 0}
    rnd = [float(np.delete(r0, np.random.default_rng(s).choice(len(r0), k, replace=False)).sum()) for s in range(RANDOM_SEEDS)]
    return after > float(np.mean(rnd)), {"filtered_total": after, "random_total": float(np.mean(rnd)), "removed": k}


# ---------------------------------------------------------------- walk-forward primitives
def _cache_path(ds: DecisionSet, cols: list[str], tag: str) -> "Path":
    from .decisions import TB_DN, TB_UP
    from .mature import AGG_VERSION
    from .selector import data_version, universe_version
    ch = tuple(sorted(set(ds.chains().tolist()))) if len(ds.y) else ()
    single = ch[0] if len(ch) == 1 else None
    dv = data_version(single or "sol")
    extra: tuple = (
        ("strat_v", int(STRAT_VERSION)),
        ("units", dv.get("units")),
        ("meta", dv.get("meta")),
        ("bag_seeds", int(BAG_SEEDS)),
        ("gbm", tuple(sorted(_gbm_params().items()))),
        ("tb", (float(TB_UP), float(TB_DN))),
    )
    if getattr(ds, "gate", "memecoin") == "memecoin":
        extra += (("universe", universe_version(single or "sol")),)
        if ch and ch != ("sol",):
            extra += (("chains", ch),)
            if "rh" in ch:
                from ..rh.corpus import RH_AGG_VERSION
                rd = data_version("rh")
                extra += (("rh_agg", RH_AGG_VERSION), ("rh_costs", rd.get("rh_costs")), ("rh_skill", rd.get("rh_skill")), ("rh_sel", rd.get("selector")))
            if "ely" in ch:
                from ..evm.corpus import EVM_AGG_VERSION
                ed = data_version("ely")
                extra += (("ely_agg", EVM_AGG_VERSION), ("ely_costs", ed.get("ely_costs")), ("ely_skill", ed.get("ely_skill")), ("ely_sel", ed.get("selector")))
    if getattr(ds, "label_ts", None) is not None:
        extra += (("label-known-purge",),)
    if getattr(ds, "data_version", None) is not None:
        extra += (("data", getattr(ds, "data_version")),)
    if getattr(ds, "train_max_rows", None):
        extra += (("train_max_rows", int(getattr(ds, "train_max_rows"))),)
    tw = _train_window(ds)
    if tw is not None:
        extra += (("train_window", tw), ("wf_warmup", _wf_warmup(ds)))
    # Non-Solana single-chain caches must NOT depend on Solana's AGG_VERSION/skill/selector so rebuilding Solana never wipes RH/ELY caches.
    agg_key = AGG_VERSION if (single in (None, "sol")) else None
    if single in (None, "sol"):
        extra += (("sol_skill", dv.get("skill")), ("sol_sel", dv.get("selector")))
        if dv.get("farm_guard"):
            extra += (("farm_guard", dv.get("farm_guard")),)
    k = repr((str(ds.days[0]), str(ds.days[-1]), int(len(ds.y)), float(ds.horizon_s), list(cols), tag,
              agg_key, dv.get("features"), dv.get("costs"), OBJECTIVE) + extra)
    return CACHE_DIR / f"{hashlib.sha256(k.encode()).hexdigest()[:20]}.npy"


def _cached(ds: DecisionSet, cols: list[str], tag: str, stop, compute):
    """One strategy-hold walk-forward is ~1.5 h of the fit; keep its out-of-sample scores on disk, keyed by the corpus,
    the inputs and the hold, so a fit that is interrupted resumes in minutes instead of starting again. A run that was
    stopped part-way is never written."""
    f = _cache_path(ds, cols, tag)
    if f.exists():
        try:
            v = np.load(f, allow_pickle=False)
            if len(v) == len(ds.y):
                log.info("walk-forward %s: reusing cached scores", tag)
                return v
            log.warning("cached walk-forward %s has %d rows, not %d; recomputing", tag, len(v), len(ds.y))
        except (OSError, ValueError):
            log.warning("cached walk-forward %s unreadable; recomputing", tag)
    v = compute()
    if stop is not None and stop.is_set():
        return v                                                  # partial: not worth keeping
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npy"); np.save(tmp, v); tmp.replace(f)
    return v



def _day_start(d) -> float:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()


def known_before(ds: DecisionSet, t: float) -> np.ndarray:
    """Rows whose label was known before epoch ``t``. A set with per-row label times (``ds.label_ts``: Kalshi, where a
    position is held to its settlement up to 10 days later) may train a model for a period only on rows that had resolved
    when the period began; the day-before purge alone let markets that settle inside the test block — the very markets
    being tested — into training. Sets without ``label_ts`` (memecoins, 2 h holds) are unaffected."""
    lt = getattr(ds, "label_ts", None)
    return np.ones(len(ds.y), bool) if lt is None else (np.asarray(lt, dtype=np.float64) < float(t))


def cap_rows(ds: DecisionSet, idx: np.ndarray, seed: int) -> np.ndarray:
    """At most ``ds.train_max_rows`` of the training rows ``idx``, a uniform random subset fixed by ``seed`` (blind to labels).
    The Kalshi corpus repeats each market every 5 minutes, so a block's 35 M training rows carry little more than 8 M do,
    while fitting on all of them took the selector past 70 GB. Sets without the attribute (memecoins) are unchanged."""
    cap = getattr(ds, "train_max_rows", None)
    if not cap or len(idx) <= cap:
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, int(cap), replace=False))


def _train_window(ds: DecisionSet) -> int | None:
    """Rolling training window in days when set on ``ds`` (None: expanding window from ds.days[0])."""
    w = getattr(ds, "train_window_days", None)
    return int(w) if w and int(w) > 0 else None


def _wf_warmup(ds: DecisionSet, fit_days: list | None = None) -> int:
    """Warmup days before the first walk-forward test block: standard WARMUP_DAYS for expanding fits, or up to
    ``ds.train_window_days`` for rolling fits so SEL evaluates the same trailing window as EV, HO, and deployment."""
    from .selector import WARMUP_DAYS
    if fit_days is None and getattr(ds, "_wf_warmup_days", None) is not None:
        return int(ds._wf_warmup_days)
    w = _train_window(ds)
    if w is None:
        return WARMUP_DAYS
    fd = fit_days if fit_days is not None else (ds.days[:-HOLDOUT_DAYS] if len(ds.days) > HOLDOUT_DAYS + 4 else ds.days)
    return min(w, max(WARMUP_DAYS, len(fd) - ROLLING_MIN_TEST_DAYS))


def wf_blocks(days: list, warmup_days: int | None = None) -> list[list]:
    from .selector import BLOCK_DAYS, WARMUP_DAYS
    w = WARMUP_DAYS if warmup_days is None else int(warmup_days)
    return [days[k:k + BLOCK_DAYS] for k in range(w, len(days), BLOCK_DAYS)]


def predict_gbm(gbm, X: np.ndarray) -> np.ndarray:
    """Predict with a single regressor or a bagged list of regressors (backward-compatible with single-model .skops)."""
    if isinstance(gbm, list):
        return np.mean([m.predict(X) for m in gbm], axis=0)
    return gbm.predict(X)


def _fit_bag(Xs: np.ndarray, y: np.ndarray, seed: int, n_bags: int | None = None):
    """Fit ``n_bags`` diverse HGB regressors sequentially on the already-scaled ``Xs`` (avoids OpenMP oversubscription)."""
    k = BAG_SEEDS if n_bags is None else int(n_bags)
    params = _gbm_params()
    if k <= 1:
        m = HistGradientBoostingRegressor(**params, random_state=seed); m.fit(Xs, y)
        return m
    out = []
    for i in range(k):
        m = HistGradientBoostingRegressor(**params, random_state=seed * k + i); m.fit(Xs, y)
        out.append(m)
    return out


def fit_regressor(X: np.ndarray, y: np.ndarray, seed: int):
    scaler = RobustScaler.fit(X, seed=seed)
    Xs = scaler.transform(X)
    return _fit_bag(Xs, np.clip(y, -1.0, 1.0), seed), scaler


def fit_classifier(X: np.ndarray, y: np.ndarray, seed: int):
    scaler = RobustScaler.fit(X, seed=seed)
    m = HistGradientBoostingClassifier(**_gbm_params(), random_state=seed); m.fit(scaler.transform(X), y)
    return m, scaler


def wf_regress(ds: DecisionSet, rows: np.ndarray, y: np.ndarray, cols: np.ndarray, stop: threading.Event | None = None, label: str = "") -> np.ndarray:
    """Out-of-sample predictions of y on ``rows`` (NaN elsewhere): each 7-day block by a model fit on rows at least a day earlier
    (trailing ``ds.train_window_days`` when rolling, or all earlier rows when expanding)."""
    out = np.full(len(ds.y), np.nan, np.float32); fin = rows & np.isfinite(y)
    tw = _train_window(ds); blocks = wf_blocks(ds.days, _wf_warmup(ds))
    for k, blk in enumerate(blocks):
        if stop is not None and stop.is_set():
            break
        od = day_ords(ds); b0 = min(blk).toordinal()
        win_ok = (od < b0 - 1) if tw is None else ((od >= b0 - tw - 1) & (od < b0 - 1))
        tr = cap_rows(ds, np.flatnonzero(fin & win_ok & known_before(ds, _day_start(min(blk)))), 1000 + k); te = np.flatnonzero(rows & np.isin(od, [d.toordinal() for d in blk]))
        if len(tr) < 10 * _gbm_params()["min_samples_leaf"] or len(te) == 0:
            continue
        Xtr = ds.X[np.ix_(tr, cols)]                                  # this block's own copy: scaled in place, freed before the next
        sc = RobustScaler.fit(Xtr, seed=k)
        m = _fit_bag(sc.transform_into(Xtr), np.clip(y[tr], -1.0, 1.0), seed=k)
        del Xtr
        for i in range(0, len(te), PREDICT_CHUNK):
            ci = te[i:i + PREDICT_CHUNK]
            out[ci] = predict_gbm(m, sc.transform_into(ds.X[np.ix_(ci, cols)]))
        prog.update(f"selector: {label} walk-forward", k + 1, len(blocks), force=True)
    return out


def wf_classify(ds: DecisionSet, rows: np.ndarray, feats, y: np.ndarray, n_classes: int = 2, stop: threading.Event | None = None,
                train_mask: np.ndarray | None = None) -> np.ndarray:
    """Out-of-sample class probabilities [N, n_classes] on ``rows`` (NaN elsewhere); ``feats(idx)`` builds the inputs.
    ``train_mask``: optional stricter mask for training rows (e.g. filled maker orders) while still scoring all ``rows``."""
    out = np.full((len(ds.y), n_classes), np.nan, np.float32)
    tw = _train_window(ds); blocks = wf_blocks(ds.days, _wf_warmup(ds))
    fit_rows = rows if train_mask is None else (rows & train_mask)
    for k, blk in enumerate(blocks):
        if stop is not None and stop.is_set():
            break
        od = day_ords(ds); b0 = min(blk).toordinal()
        win_ok = (od < b0 - 1) if tw is None else ((od >= b0 - tw - 1) & (od < b0 - 1))
        tr = cap_rows(ds, np.flatnonzero(fit_rows & win_ok & known_before(ds, _day_start(min(blk)))), 1000 + k); te = np.flatnonzero(rows & np.isin(od, [d.toordinal() for d in blk]))
        if len(tr) < 10 * _gbm_params()["min_samples_leaf"] or len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        Xtr = np.asarray(feats(tr), dtype=np.float32)                 # as above: one block-sized array at a time
        log.info("classifier block %d: train %d rows (%.2f GB), score %d rows", k, len(tr), Xtr.nbytes / 2**30, len(te))
        sc = RobustScaler.fit(Xtr, seed=k)
        m = HistGradientBoostingClassifier(**_gbm_params(), random_state=k); m.fit(sc.transform_into(Xtr), y[tr])
        del Xtr
        for i in range(0, len(te), PREDICT_CHUNK):
            ci = te[i:i + PREDICT_CHUNK]
            pr = m.predict_proba(sc.transform_into(np.asarray(feats(ci), dtype=np.float32)))
            full = np.zeros((len(ci), n_classes), np.float32); full[:, m.classes_.astype(int)] = pr
            out[ci] = full
    return out


def quantile_grid(v: np.ndarray, qs=QUANTILES) -> list[float]:
    v = np.asarray(v, dtype=np.float64); v = v[np.isfinite(v)]
    return sorted({float(x) for x in np.quantile(v, qs)}) if len(v) else []


# ---------------------------------------------------------------- strategies
def _col(ds_cols: list[str], X: np.ndarray, name: str) -> np.ndarray:
    return X[:, ds_cols.index(name)]


@dataclass(frozen=True)
class Trigger:
    """One trigger variable of a strategy: the walk-forward fits a threshold on it, and a row fires at value ≥ threshold."""
    var: str
    value: Callable | None = None      # (X, cols) -> values, for a variable that is not a column of X (None: the column itself)
    # Carried in the row's own currency (log1p of an amount): on Robinhood Chain rows (ETH) it is put in SOL terms before a
    # threshold applies, log1p(expm1(v) / K), so one fitted threshold means the same on both chains.
    unit_log: bool = False


@dataclass(frozen=True)
class Strategy:
    """One memecoin entry strategy, defined here and nowhere else: ``candidates`` is its definitional candidate set ((X,
    cols, high) -> mask, no fitted parameter), ``triggers`` the variables the walk-forward fits a threshold on, ``highs`` the
    high windows, ``holds`` the holds (minutes) it is fitted over, and ``target`` its training target ('raw' or 'tb')."""
    name: str
    candidates: Callable
    triggers: tuple = ()
    highs: tuple = (None,)
    holds: tuple = HOLDS_MIN
    target: str = "raw"

    @property
    def vars(self) -> tuple:
        return tuple(t.var for t in self.triggers)

    def value(self, var: str, X: np.ndarray, cols: list[str]) -> np.ndarray:
        """A trigger variable's value on each row (unit-bearing columns are already normalised to SOL-equivalent units
        at feature construction by ``decisions.normalize_chain_units``, so triggers apply identically on both chains)."""
        t = next((t for t in self.triggers if t.var == var), None)
        return t.value(X, cols) if t is not None and t.value is not None else _col(cols, X, var)


def _shock_reversal_mask(X: np.ndarray, cols: list[str], high) -> np.ndarray:
    if "flow_resq_1h" not in cols or "insider_sell_share_1m" not in cols:
        return np.zeros(len(X), bool)
    return (_col(cols, X, "flow_resq_1h") < 0) & (_col(cols, X, "insider_sell_share_1m") == 0)


def _whale_capitulation_mask(X: np.ndarray, cols: list[str], high) -> np.ndarray:
    if "ret_1m" not in cols or "top_sell_share_1m" not in cols or "insider_sell_share_1m" not in cols:
        return np.zeros(len(X), bool)
    return ((_col(cols, X, "ret_1m") <= -0.005)
            & (_col(cols, X, "top_sell_share_1m") >= 0.75)
            & (_col(cols, X, "insider_sell_share_1m") == 0))


def _safe_col(cols: list[str], X: np.ndarray, name: str, sign: float = 1.0) -> np.ndarray:
    return sign * _col(cols, X, name) if name in cols else np.zeros(len(X), dtype=np.float32)


REGISTRY = {s.name: s for s in (
    # every tradable minute (the hold is fitted; EV_HOLD is only the default label horizon)
    Strategy("ev", lambda X, cols, high: np.ones(len(X), bool)),
    # a falling minute without insider selling; thresholds on the drop size, the top seller's share and returning buyers
    Strategy("capitulation", lambda X, cols, high: (_col(cols, X, "ret_1m") < 0) & (_col(cols, X, "insider_sell_share_1m") == 0),
             (Trigger("neg_ret_1m", lambda X, cols: -_col(cols, X, "ret_1m")), Trigger("top_sell_share_1m"), Trigger("buyers_ret"))),
    # concentrated single-whale flush without insider selling; fits the regressor strictly on whale-flush rows (no post-hoc trigger grid)
    Strategy("whale_capitulation", _whale_capitulation_mask, holds=(180, 240)),
    # organic buying pressure at a new high (the 1 h or 3 h one); thresholds on organic imbalance, buyer growth and organic volume
    Strategy("breakout", lambda X, cols, high: (_col(cols, X, "org_imb_5m") > 0) & (_col(cols, X, "buyers_slope") > 0) & (_col(cols, X, high or "dd_1h") >= 0),
             (Trigger("org_imb_5m"), Trigger("buyers_slope"), Trigger("log_org_vol_15m", unit_log=True)), highs=("dd_1h", "dd_3h")),
    # Phase 2: oversold AMM flow shock without insider selling, screened by concentrated selling (sell_hhi_15m) & informed-minus-uninformed flow
    Strategy("shock_reversal", _shock_reversal_mask,
             (Trigger("neg_flow_resq_1h", lambda X, cols: _safe_col(cols, X, "flow_resq_1h", -1.0)),
              Trigger("sell_hhi_15m", lambda X, cols: _safe_col(cols, X, "sell_hhi_15m")),
              Trigger("smart_minus_dumb_15m", lambda X, cols: _safe_col(cols, X, "smart_minus_dumb_15m"))),
             holds=(120, 180, 240)),
    # Phase 3: path-aware Triple-Barrier (+50%/-30%) trained EV predictor evaluated apples-to-apples on realized net returns
    Strategy("ev_tb", lambda X, cols, high: np.ones(len(X), bool), holds=TB_HOLDS, target="tb"),
)}
# The registry as the stack machinery reads a spec (StackSpec.strategies, base_mask, trigger_value): derived, never edited.
STRATEGIES = {s.name: {"holds": s.holds, "vars": s.vars, "highs": s.highs} for s in REGISTRY.values()}


def base_mask(name: str, X: np.ndarray, cols: list[str], high: str | None = None) -> np.ndarray:
    """The definitional candidates of a strategy (no fitted parameter)."""
    return REGISTRY[name].candidates(X, cols, high)


def trigger_value(name: str, var: str, X: np.ndarray, cols: list[str]) -> np.ndarray:
    return REGISTRY[name].value(var, X, cols)


_unknown_warned: set = set()


def fires(name: str, rule: dict, X: np.ndarray, cols: list[str], spec: "StackSpec | None" = None) -> np.ndarray:
    """Where a deployed strategy's fitted trigger fires: its candidates at its high window and every fitted threshold
    (``rule``: its "high" and "thr"). A strategy ``spec`` does not define -- one removed from the registry since the model
    was fitted -- never fires, with one warning per name: until 2026-11-25 the selector's decision raised on one and the
    fly's triggers let it fire on every row."""
    sp = spec or memecoin_spec()
    if name not in sp.strategies:
        if (sp.name, name) not in _unknown_warned:
            _unknown_warned.add((sp.name, name))
            log.warning("the %s model has a strategy %r that is not defined here: it never trades", sp.name, name)
        return np.zeros(len(np.atleast_2d(X)), bool)
    return sp.base_mask(name, X, cols, rule.get("high")) & trigger_mask(name, rule.get("thr") or {}, X, cols, sp)


# The memecoin chains a bare name in config.STRATEGIES_OFF switches a strategy off on.
OFF_CHAINS = ("sol", "rh", "ely")


@functools.lru_cache(maxsize=8)
def strategies_off(setting: str) -> frozenset:
    """``config.STRATEGIES_OFF`` read: the (chain, strategy) pairs switched off. A bare name is off on every memecoin chain,
    "rh:ev" on that chain only. An entry naming no strategy of the registry or no chain is ignored with a warning (once
    per setting): a typo must not pass for a switch that worked."""
    out = set()
    for tok in (t.strip().lower() for t in (setting or "").split(",")):
        if not tok:
            continue
        chain, _, name = tok.rpartition(":")
        if name not in REGISTRY or (chain and chain not in OFF_CHAINS):
            log.warning("STRATEGIES_OFF entry %r ignored: strategies are %s, chains %s", tok, sorted(REGISTRY), list(OFF_CHAINS))
            continue
        out |= {(c, name) for c in ((chain,) if chain else OFF_CHAINS)}
    return frozenset(out)


def off_rows(name: str, X: np.ndarray, cols: list[str], off: str | None = None, spec: "StackSpec | None" = None,
             chain: str | None = None) -> np.ndarray:
    """Which rows ``name`` is switched off on by ``off`` (a ``config.STRATEGIES_OFF`` value; None: the setting itself).
    Memecoin strategies only: another trading type's stack (Kalshi) is never switched off by it."""
    setting = config.STRATEGIES_OFF if off is None else off
    chains = [c for c, s in strategies_off(setting) if s == name] if setting and (spec is None or spec.name == "memecoin") else []
    return rows_on_chains(X, cols, chains, chain=chain) if chains else np.zeros(len(np.atleast_2d(X)), bool)


def trigger_mask(name: str, thr: dict, X: np.ndarray, cols: list[str], spec: "StackSpec | None" = None) -> np.ndarray:
    tv = (spec or memecoin_spec()).trigger_value
    m = np.ones(len(X), bool)
    for var, t in thr.items():
        if t is not None and np.isfinite(t):
            m &= tv(name, var, X, cols) >= t
    return m


@dataclass
class StrategyFit:
    name: str
    hold_min: int
    line: float
    thr: dict
    high: str | None
    cols: list[str]
    oos: np.ndarray = field(repr=False, default=None)            # OOS primary score (chosen hold), NaN off candidates
    selection: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)
    trials: int = 0
    best_seen: dict = field(default_factory=dict)      # the most profitable setting tried, whether or not it cleared the bars
    meta_cut: float | None = None
    meta_p: np.ndarray = field(repr=False, default=None)
    hours: list = field(default_factory=list)
    regimes: list = field(default_factory=list)                   # blocked mkt_vol_1h decile bins [(lo, hi)]
    passed: bool = False
    reason: str = ""
    spec: object = None                                            # the StackSpec it was fitted under (None: MEMECOIN)
    clean_p: np.ndarray = field(repr=False, default=None)         # OOS P(clean) on all its candidates (fit_correctness)
    clean_on: np.ndarray = field(repr=False, default=None)        # the rows correctness sizes and gates (markets.RULES 'clean_gate')
    clean: dict | None = None                                      # kept correctness: {"p0", "cut", "table", "chains", "ret", "dd"}
    groups: list = field(default_factory=list)                     # input feature groups selected for this strategy alone

    @property
    def hold(self):
        """Seconds each position is held, for ``ds``-independent scalars; per-row holds come from ``spec.hold_s(ds, H)``."""
        return self.hold_min

    def pick(self, ds: DecisionSet, rows: np.ndarray, uni: np.ndarray) -> np.ndarray:
        sp = self.spec or memecoin_spec(); X, c = ds.X, ds.cols
        p = rows & uni & sp.base_mask(self.name, X, c, self.high) & trigger_mask(self.name, self.thr, X, c, sp) & (self.oos >= self.line)
        if self.meta_cut is not None and self.meta_p is not None:
            p &= self.meta_p >= self.meta_cut
        if self.clean is not None and self.clean_p is not None:        # correctness: its lowest band is Kelly 0, the gate
            p &= ~(self.clean_on & np.isfinite(self.clean_p) & (self.clean_p < self.clean["cut"]))
        if self.hours:
            hr = ((ds.ts // 3600) % 24).astype(int); p &= ~np.isin(hr, self.hours)
        for lo, hi in self.regimes:
            mv = _col(c, X, "mkt_vol_1h"); p &= ~((mv >= lo) & (mv < hi))
        return p


def fit_strategy(ds: DecisionSet, name: str, cols: list[str], uni: np.ndarray, sel: np.ndarray, day0, stop=None, holds=None,
                 cache_tag: str = "", spec: "StackSpec | None" = None) -> StrategyFit | None:
    """Coordinate ascent over (hold, line, trigger thresholds, high window) on the selection half; each hold's OOS scores
    come from its own walk-forward (models fit on the strategy's candidates, label = net return over that hold).
    ``holds``: fit these holds instead of the strategy's whole grid — one walk-forward per hold is the expensive part, so
    the input-group comparison runs at a single hold and only the strategies themselves scan the grid. ``cache_tag``
    distinguishes fits whose inputs share their column names but hold different values (the wallet-skill candidates), which
    would otherwise collide in the walk-forward cache."""
    sp = spec or memecoin_spec(); st = sp.strategies[name]; X, c = ds.X, ds.cols; ci = np.asarray([c.index(x) for x in cols])
    oos = {}
    loose = uni & np.zeros(len(ds.y), bool)
    for high in st["highs"]:
        loose |= uni & sp.base_mask(name, X, c, high)
    for H in (holds or st["holds"]):
        y_ev = sp.label(ds, H)
        y_tr = sp.train_label(ds, name, H) if getattr(sp, "train_label", None) else y_ev
        if y_ev is None or y_tr is None:
            continue
        oos[H] = _cached(ds, cols, f"{sp.name}|{name}|hold{H}{cache_tag}", stop, lambda H=H, y_tr=y_tr: sp.oos(ds, loose, y_tr, ci, H, stop, f"{name} {H}"))
    if not oos:
        return None
    ret = lambda H: sp.label(ds, H)
    best = None; best_p = None; trials = 0; seen = None
    thr = {v: None for v in st["vars"]}; high = st["highs"][0]; H = next(iter(oos))
    g0 = quantile_grid(oos[H][sel & loose]); line = g0[0] if g0 else float("inf")      # the loosest line until a trial passes
    grids = {v: quantile_grid(sp.trigger_value(name, v, X[sel & loose], c)) for v in st["vars"]}

    def trial(H_, line_, thr_, high_):
        nonlocal best, best_p, trials, seen
        trials += 1
        pk = sel & uni & sp.base_mask(name, X, c, high_) & trigger_mask(name, thr_, X, c, sp) & (oos[H_] >= line_)
        s = score_pick(ds, pk, sp.hold_s(ds, H_), ret(H_), day0)
        if s.n > 0 and (seen is None or s.total > seen.total):
            seen = s                    # the most profitable setting that actually traded (an empty pick scores 0 and must not win this)
        if better(s, best):
            best = s; best_p = (H_, line_, dict(thr_), high_)
    for _ in range(PASSES):
        for H_ in oos:
            for line_ in quantile_grid(oos[H_][sel & loose]):
                trial(H_, line_, thr, high)
        if best_p:
            H, line, thr, high = best_p
        # If no hold passed with unrestricted triggers (best_p is None), explore triggers across EVERY hold instead of
        # getting stuck on the shortest hold (H = next(iter(oos))).
        holds_for_trig = [H] if best_p is not None else list(oos)
        for v in st["vars"]:
            for H_ in holds_for_trig:
                g_h = quantile_grid(oos[H_][sel & loose])
                l_h = line if H_ == H else (g_h[0] if g_h else line)
                for t in [None] + grids[v]:
                    trial(H_, l_h, {**thr, v: t}, high)
            if best_p:
                H, line, thr, high = best_p
                holds_for_trig = [H]
        for high_ in st["highs"]:
            trial(H, line, thr, high_)
        if best_p:
            H, line, thr, high = best_p
    if best_p is None:
        return StrategyFit(name, H, float("inf"), thr, high, cols, oos=oos[H], trials=trials, best_seen=seen.dict() if seen else {},
                           reason=("no setting met the sign test, a positive mean and the trade count on the selection half" if getattr(ds, "gate", "") == "significance"
                                   else "no setting met PF and the trade count on the selection half"), spec=sp)
    H, line, thr, high = best_p
    return StrategyFit(name, H, float(line), thr, high, cols, oos=oos[H], selection=best.dict(), trials=trials, best_seen=seen.dict() if seen else {}, spec=sp)


# ---------------------------------------------------------------- correctness: P(clean) per strategy
def clean_label(ds: DecisionSet, H: int, spec: "StackSpec | None" = None) -> np.ndarray:
    """1 where a trade held ``H`` minutes is clean -- net ≥ ``CLEAN_RET`` and no checkpoint of ``HOLDS_MIN`` up to ``H``
    below ``CLEAN_DD`` (a missing checkpoint is skipped) -- 0 where not, NaN where the hold's own label is missing."""
    sp = spec or memecoin_spec()
    out = np.full(len(ds.y), np.nan, np.float32); r = sp.label(ds, H)
    if r is None:
        return out
    worst = np.full(len(ds.y), np.inf)
    for h in HOLDS_MIN:
        rh = sp.label(ds, h) if h <= H else None
        if rh is not None:
            worst = np.fmin(worst, np.where(np.isfinite(rh), rh, np.inf))
    ok = np.isfinite(r)
    out[ok] = ((r[ok] >= CLEAN_RET) & (worst[ok] > CLEAN_DD)).astype(np.float32)
    return out


def rows_on_chains(X: np.ndarray, cols: list[str], chains, chain: str | np.ndarray | None = None) -> np.ndarray:
    """Which rows of ``X`` belong to ``chains`` ("sol", "rh", "ely"). When ``chain`` is given explicitly (scalar or
    per-row array), uses it directly; otherwise inspects ``chain_ely`` and ``chain_rh`` columns."""
    X = np.atleast_2d(X)
    if chain is not None:
        if isinstance(chain, str):
            return np.full(len(X), chain in chains, dtype=bool)
        return np.isin(np.asarray(chain), list(chains))
    want = set(chains)
    out = np.full(len(X), "sol" in want, dtype=bool)
    if "chain_rh" in cols:
        rh = X[:, cols.index("chain_rh")] > 0.5
        out = np.where(rh, "rh" in want, out)
    if "chain_ely" in cols:
        ely = X[:, cols.index("chain_ely")] > 0.5
        out = np.where(ely, "ely" in want, out)
    return out


def fit_correctness(ds: DecisionSet, f: StrategyFit, uni: np.ndarray, stop=None) -> np.ndarray:
    """Out-of-sample P(clean) (``clean_label`` over the strategy's hold) on the clean-gate chains' candidates (Solana) —
    its base mask and fitted trigger in the universe, whatever their EV score — from the strategy's own inputs,
    walk-forward; NaN off them. Cached like the strategies' walk-forwards."""
    sp = f.spec or memecoin_spec(); X, c = ds.X, ds.cols; ci = np.asarray([c.index(x) for x in f.cols])
    y = clean_label(ds, f.hold_min, sp)
    clean_chains = markets.chains_with("clean_gate")
    on_chain = np.isin(ds.chains(), clean_chains) if sp.name == "memecoin" and clean_chains else np.ones(len(ds.y), bool)
    rows = uni & on_chain & sp.base_mask(f.name, X, c, f.high) & trigger_mask(f.name, f.thr, X, c, sp) & np.isfinite(y)
    thr = sorted((k, None if v is None or not np.isfinite(v) else round(float(v), 10)) for k, v in f.thr.items())
    tag = f"{sp.name}|{f.name}|clean{CLEAN_RET:g}/{CLEAN_DD:g}|chains{'+'.join(clean_chains)}|hold{f.hold_min}|high{f.high}|thr{thr}"
    log.info("correctness %s: %d candidate rows (%s), %.1f %% clean, %d inputs, hold %d min", f.name, int(rows.sum()),
             "+".join(clean_chains) or "all", 100.0 * float(np.nanmean(y[rows])) if rows.any() else 0.0, len(ci), f.hold_min)
    yi = np.nan_to_num(y).astype(np.int8)
    return _cached(ds, f.cols, tag, stop, lambda: wf_classify(ds, rows, lambda idx: X[np.ix_(idx, ci)], yi, 2, stop)[:, 1])


def _kelly_growth(fracs: np.ndarray, r: np.ndarray, *, return_cap: float | None = RANDOM_REMOVAL_CAP) -> float | None:
    """Mean log growth per trade at ``config.KELLY_FRACTION`` of each trade's band fraction."""
    r = clip_returns(r, return_cap=return_cap); ok = np.isfinite(r)
    if not ok.any():
        return None
    return float(np.log1p(np.clip(config.KELLY_FRACTION * np.asarray(fracs, dtype=np.float64)[ok] * r[ok], -0.999999, None)).mean())


def _band_kelly(table: list, margins: np.ndarray) -> np.ndarray:
    return np.array([((sizing.band_for(table, m) or {}).get("kelly") or 0.0) if np.isfinite(m) else 0.0 for m in np.asarray(margins, dtype=np.float64)])


# ---------------------------------------------------------------- meta-label, veto, gates
def fit_meta(ds: DecisionSet, s: StrategyFit, uni: np.ndarray, sel: np.ndarray, day0, stop=None) -> tuple[np.ndarray, float | None, dict]:
    """Nested: a classifier of P(net return > 0 over the strategy's hold) on its OOS candidates (primary score ≥ 0 and
    the fitted trigger), walk-forward, the primary score among its inputs; then its cut-off at the strategy's own line
    (deciles among the selection half's trades), against no cut-off at all. Until 2026-10-19 the line was chosen jointly
    with the cut-off: on selector #154 that moved ev's line from 0.038 to 0.115, and the filter priced the strategy out of
    the book instead of filtering it. ``cut`` None: no cut-off cleared the bars, or trading without one did better
    (``info["unfiltered"]``)."""
    sp = s.spec or memecoin_spec()
    X, c = ds.X, ds.cols; ci = np.asarray([c.index(x) for x in s.cols]); y_r = sp.label(ds, s.hold_min)
    rows = uni & sp.base_mask(s.name, X, c, s.high) & trigger_mask(s.name, s.thr, X, c, sp) & np.isfinite(s.oos) & (s.oos >= 0) & np.isfinite(y_r)
    log.info("meta-label %s: %d candidate rows of %d, %d inputs, hold %d min", s.name, int(rows.sum()), len(ds.y), len(ci) + 1, s.hold_min)
    feats = lambda idx: np.c_[X[np.ix_(idx, ci)], s.oos[idx]]
    p = wf_classify(ds, rows, feats, (y_r > 0).astype(np.int8), 2, stop)[:, 1]
    log.info("meta-label %s: classifiers done, %.1f GB resident; choosing the cut-off", s.name, _rss_gb())
    trade = sel & rows & (s.oos >= s.line) & np.isfinite(p)     # its trades where a classifier existed: every trial on the same rows
    best = None; best_cut = None; trials = 0; seen = None
    cuts = [None] + quantile_grid(p[trade])                     # no cut-off first: a cut-off must beat it outright
    log.info("meta-label %s: %d cut-offs to try at its line %.4f", s.name, len(cuts), s.line)
    for cut in cuts:
        trials += 1
        sc = score_pick(ds, trade if cut is None else trade & (p >= cut), sp.hold_s(ds, s.hold_min), y_r, day0)
        if sc.n > 0 and (seen is None or sc.total > seen.total):
            seen = sc                                           # the most profitable cut-off that actually traded
        if better(sc, best):
            best = sc; best_cut = cut
    return p, best_cut, {"selection": best.dict() if best else None, "trials": trials, "best_seen": seen.dict() if seen else None,
                         "unfiltered": best is not None and best_cut is None}


def system_pick(ds: DecisionSet, fits: list[StrategyFit], rows: np.ndarray, uni: np.ndarray, combine: str, tables: dict | None = None):
    """(pick, hold_s, returns, strategy index) of the combined book: where several strategies fire, ``combine`` decides."""
    N = len(ds.y); pick = np.zeros(N, bool); hold = np.full(N, np.nan); ret = np.full(N, np.nan, np.float32); who = np.full(N, -1)
    key = np.full(N, -np.inf)
    for k, f in enumerate(fits):
        sp = f.spec or memecoin_spec()
        pk = f.pick(ds, rows, uni)
        if combine == "kelly" and tables and tables.get(f.name):
            v = np.array([((sizing.band_for(tables[f.name], m) or {}).get("kelly") or 0.0) for m in (f.oos[pk] - f.line)])
            if f.clean is not None and f.clean_p is not None:         # where correctness sizes the strategy, its bands decide
                on = f.clean_on[pk] & np.isfinite(f.clean_p[pk])
                v[on] = _band_kelly(f.clean["table"], f.clean_p[pk][on] - f.clean["p0"])
            kv = np.full(N, -np.inf); kv[pk] = v + 1e-9 * f.oos[pk]
        else:
            kv = np.where(pk, f.oos, -np.inf)
        take = pk & (kv > key)
        key = np.where(take, kv, key); who = np.where(take, k, who); pick |= pk
        hold = np.where(take, sp.hold_s(ds, f.hold_min), hold); ret = np.where(take, sp.label(ds, f.hold_min), ret)
    return pick, np.where(np.isnan(hold), 0.0, hold), ret, who


def _book_growth(ds: DecisionSet, fits: list[StrategyFit], pk: np.ndarray, hd: np.ndarray, rt: np.ndarray, who: np.ndarray,
                 tables: dict | None, *, kelly_frac: float, max_pos_frac: float, dd_floor: float = 0.05) -> tuple[float, float, float]:
    """Simulate a capital-constrained, Kelly-sized bankroll over the book's non-overlapping trades on ``pk``.

    Returns ``(calmar, log_growth, max_dd)`` where ``log_growth = log(end_wealth)`` under concurrent cash lockup for
    each trade's ``hold_s``, ``max_dd`` is the peak-to-trough wealth drawdown, and ``calmar = log_growth / max(max_dd, dd_floor)``.
    Ranks books by real risk-adjusted compounding rather than flat-stake trade-count sum (``n * mean``).
    """
    import heapq
    tr = taken_idx(ds.ts, ds.mint, hd, np.flatnonzero(pk))
    if len(tr) == 0:
        return 0.0, 0.0, 0.0
    ts = ds.ts
    order = np.argsort(ts[tr], kind="mergesort")
    cash = 1.0
    open_cost = 0.0
    peak = 1.0
    max_dd = 0.0
    heap: list[tuple[float, float, float]] = []          # (exit_ts, cost, proceeds)
    for pos in order:
        i = int(tr[pos])
        rv = float(rt[i])
        if not np.isfinite(rv):
            continue
        t_now = float(ts[i])
        while heap and heap[0][0] <= t_now:
            _, c_done, p_done = heapq.heappop(heap)
            cash += p_done
            open_cost = max(0.0, open_cost - c_done)
            w = cash + open_cost
            if w > peak:
                peak = w
            elif peak > 0:
                dd = 1.0 - w / peak
                if dd > max_dd:
                    max_dd = dd
        bankroll = cash + open_cost
        if bankroll <= 0 or cash <= 0:
            continue
        ff = fits[int(who[i])]
        tbl = (tables or {}).get(ff.name)
        if tbl:
            if ff.clean is not None and ff.clean_p is not None and ff.clean_on is not None and ff.clean_on[i] and np.isfinite(ff.clean_p[i]):
                kv = float(((sizing.band_for(ff.clean["table"], float(ff.clean_p[i] - ff.clean["p0"])) or {}).get("kelly")) or 0.0)
            else:
                kv = float(((sizing.band_for(tbl, float(ff.oos[i] - ff.line)) or {}).get("kelly")) or 0.0)
            frac = min(kelly_frac * max(0.0, kv), max_pos_frac)
        else:
            frac = max_pos_frac
        stake = min(frac * bankroll, cash)
        if stake <= 1e-9 * bankroll:
            continue
        cap = ds_return_cap(ds)
        r_clip = float(clip_returns(rv, return_cap=cap))
        cash -= stake
        open_cost += stake
        heapq.heappush(heap, (t_now + float(hd[i]), stake, stake * (1.0 + r_clip)))
    while heap:
        _, c_done, p_done = heapq.heappop(heap)
        cash += p_done
        open_cost = max(0.0, open_cost - c_done)
        w = cash + open_cost
        if w > peak:
            peak = w
        elif peak > 0:
            dd = 1.0 - w / peak
            if dd > max_dd:
                max_dd = dd
    end_w = max(cash, 1e-9)
    log_g = float(np.log(end_w))
    return float(log_g / max(max_dd, dd_floor)), log_g, float(max_dd)


def fit_veto(ds: DecisionSet, pick: np.ndarray, hold: np.ndarray, ret: np.ndarray, sel: np.ndarray, day0, cols: list[str], stop=None):
    """Multiclass GBM of the loss tail on the book's candidate trades (nested walk-forward): P(return ≤ d) for dump levels d
    at the selection half's loss-tail quantiles; the level and the cut-off are chosen jointly by the objective."""
    base_r = ret[sel & pick & np.isfinite(ret)]
    if len(base_r) < 10 * _gbm_params()["min_samples_leaf"]:
        return None
    levels = sorted({float(x) for x in np.quantile(base_r, LOSS_QUANTILES)})
    y = np.searchsorted(levels, np.nan_to_num(ret, nan=0.0), side="left").astype(np.int8)      # class k: levels[k-1] < r ≤ levels[k]
    ci = np.asarray([ds.cols.index(x) for x in cols])
    rows = pick & np.isfinite(ret)
    probs = wf_classify(ds, rows, lambda idx: ds.X[np.ix_(idx, ci)], y, len(levels) + 1, stop)
    cum = np.cumsum(probs, axis=1)                                   # P(r ≤ levels[k])
    best = None; best_p = None; trials = 0; seen = None
    for k, d in enumerate(levels):
        pd_ = cum[:, k]
        for v in quantile_grid(pd_[sel & rows]):
            trials += 1
            pk = sel & rows & ~(pd_ >= v)
            sc = score_pick(ds, pk, hold, ret, day0)
            if sc.n > 0 and (seen is None or sc.total > seen.total):
                seen = sc                                     # the most profitable level and cut-off that actually traded
            if better(sc, best):
                best = sc; best_p = (k, d, v)
    if best_p is None:
        return {"cut": None, "levels": levels, "best_seen": seen.dict() if seen else None, "trials": trials}
    return {"level_index": best_p[0], "dump": best_p[1], "cut": best_p[2], "levels": levels, "p": cum[:, best_p[0]], "selection": best.dict(), "trials": trials,
            "best_seen": seen.dict() if seen else None}


# ---------------------------------------------------------------- the whole stack
@dataclass
class Stack:
    groups: list
    cols: list
    fits: list
    combine: str
    veto: dict | None
    components: list
    selection: dict
    evaluation: dict
    deployable: bool
    fallback: bool
    reason: str
    tables: dict = field(default_factory=dict)
    holdout_days: list = field(default_factory=list)    # withheld from every fit; scored once afterwards by score_holdout


def _comp(name, passed, reason, sel=None, ev=None, params=None, trials=0, best=None) -> dict:
    """One component's verdict. Logged as it is decided: the stack spends hours per component, and a run that dies must
    leave behind what it had already settled."""
    c = {"name": name, "passed": bool(passed), "reason": reason, "selection": sel, "evaluation": ev, "params": params or {}, "trials": int(trials),
         "best_seen": best}
    log.info("component %s: %s (%s) | selection %s | evaluation %s | best reached %s | %d settings tried",
             name, "kept" if c["passed"] else "dropped", reason, sel, ev, best, c["trials"])
    return c


def _dropped(best: Score, with_it: Score, where: str = "the selection half") -> str:
    """Why the book left a strategy out: the chosen book, which lacks it, beat every book that had it on ``where``."""
    if best.admissible and not with_it.admissible:
        return f"dropped from the book: without it the book meets {bars(best.gate, best.pf_min)} on {where}, with it never"
    if best.base_ok and not with_it.base_ok:
        return f"dropped from the book: every book with it missed the bars on {where}"
    return f"dropped from the book: the book made {best.total:.1f} on {where} without it, {with_it.total:.1f} at best with it"


def fit_stack(ds: DecisionSet, stop: threading.Event | None = None, holdout_days_n: int | None = None, spec: "StackSpec | None" = None) -> Stack:
    """Every component in order, each on top of the accepted ones; see the module docstring. ``holdout_days_n``: how many
    of the last days to withhold from every fit (default ``HOLDOUT_DAYS``). A caller whose ``ds`` is already restricted to
    days before some later date -- the fly's bootstrap teacher (train/fly_selector.py) -- passes 0: its out-of-sample
    proof is the replay that follows, and withholding again would only cost it its most recent three weeks."""
    from .selector import deploy_decision
    if spec is None:
        ch_set = set(ds.chains().tolist()) if len(ds.y) else set()
        single = next(iter(ch_set)) if len(ch_set) == 1 else None
        min_h = markets.for_chain(single).min_hold_min() if single in markets.MARKETS else 0
        avail = set(ds.fwd_h) | ({int(round(ds.horizon_s / 60))} if ds.horizon_s else set())
        sp = memecoin_spec(min_hold_min=min_h if (min_h > 0 and any(h >= min_h for h in avail)) else 0)
    else:
        sp = spec
    uni = _ds_in_universe(sp, ds)
    n_hold = HOLDOUT_DAYS if holdout_days_n is None else int(holdout_days_n)
    holdout_days = list(ds.days[-n_hold:]) if n_hold and len(ds.days) > n_hold + 4 else []
    fit_days = [d for d in ds.days if d not in set(holdout_days)]
    tw = _train_window(ds)
    warmup = _wf_warmup(ds, fit_days)
    prev_warmup = getattr(ds, "_wf_warmup_days", None)
    if tw is not None:
        ds._wf_warmup_days = warmup
    try:
        return _fit_stack_inner(ds, sp, uni, holdout_days, fit_days, tw, warmup, stop)
    finally:
        if prev_warmup is None:
            if hasattr(ds, "_wf_warmup_days"):
                delattr(ds, "_wf_warmup_days")
        else:
            ds._wf_warmup_days = prev_warmup


def _select_inputs(ds: DecisionSet, sp: StackSpec, name: str, uni: np.ndarray, sel: np.ndarray, ev: np.ndarray,
                   tested: np.ndarray, day0, stop: threading.Event | None, comps: list) -> tuple[list[str], list[str]]:
    """Per-strategy greedy feature-group selection: tries all groups at once, then each group individually accumulating
    on ``name``'s own candidates at a single hold, keeping a group only when it improves ``name`` on both selection and
    evaluation halves. Returns ``(groups, cols)`` for ``name`` alone."""
    cols = list(sp.legacy_cols)
    if not sp.groups:
        return [], cols
    st = sp.strategies[name]
    holds = st["holds"]
    gh = sp.ev_hold if sp.ev_hold in holds else max(holds)
    prefix = "inputs" if name == "ev" else f"inputs ({name})"

    def _score_of(f):
        return Score(**{k: v for k, v in f.selection.items() if k in Score.__dataclass_fields__}) if f is not None and f.selection else None

    best = fit_strategy(ds, name, cols, uni, sel, day0, stop, holds=(gh,), spec=sp)
    groups: list[str] = []
    trial_sets = [list(sp.groups)] + [[g] for g in sp.groups]
    sample = np.flatnonzero(tested)[:200_000]
    for gs in trial_sets:
        if stop is not None and stop.is_set():
            break
        if gs != list(sp.groups) and set(groups) == set(sp.groups):
            break
        add = [g for g in gs if g not in groups]
        if not add:
            continue
        gi = [ds.cols.index(x) for x in (x for g in add for x in sp.groups[g]) if x in ds.cols]
        if gi and len(sample) and not (np.ptp(ds.X[np.ix_(sample, gi)], axis=0) > 0).any():
            comps.append(_comp(f"{prefix}: {'+'.join(add)}", False, "these inputs are empty in this corpus (every value identical), so there is nothing to learn from",
                               params={"strategy": name, "groups": add}))
            continue
        cand_cols = cols + [x for g in add for x in sp.groups[g]]
        f = fit_strategy(ds, name, cand_cols, uni, sel, day0, stop, holds=(gh,), spec=sp)
        if f is None:
            continue
        sel_s = _score_of(f) or Score()
        if better(sel_s, _score_of(best)):
            evs = _on_eval(score_pick(ds, f.pick(ds, ev, uni), sp.hold_s(ds, f.hold_min), sp.label(ds, f.hold_min), day0),
                           eval_days=int(len(np.unique(day_ords(ds)[ev]))))
            ok = passes(evs, fallback=not sel_s.admissible)
            comps.append(_comp(f"{prefix}: {'+'.join(add)}", ok, f"improves the {name} strategy on the selection half" + ("" if ok else ", fails on the evaluation half"),
                               f.selection, evs.dict(), {"strategy": name, "groups": add}, f.trials, best=f.best_seen))
            if ok:
                groups, cols, best = groups + add, cand_cols, f
        else:
            comps.append(_comp(f"{prefix}: {'+'.join(add)}", False, f"does not improve the {name} strategy on the selection half",
                               f.selection, None, {"strategy": name, "groups": add}, f.trials, best=f.best_seen))
    return groups, cols


def _fit_stack_inner(ds: DecisionSet, sp: StackSpec, uni: np.ndarray, holdout_days: list, fit_days: list,
                     tw: int | None, warmup: int, stop: threading.Event | None) -> Stack:
    from .selector import deploy_decision
    tdays = sorted({d for blk in wf_blocks(fit_days, warmup) for d in blk})
    if len(tdays) < 4:
        raise RuntimeError("too few walk-forward days for the strategy stack")
    half = tdays[len(tdays) // 2]; day0 = tdays[0]
    od = day_ords(ds); tested = np.isin(od, [d.toordinal() for d in tdays]); sel = tested & (od < half.toordinal()); ev = tested & (od >= half.toordinal())
    pf_note = f", PF≥{_pf_min(ds):g}" if _pf_min(ds) is not None else ""
    win_note = (f", rolling {tw}d window / {warmup}d warmup" if tw is not None else "") + pf_note
    log.info("fitting on %d days (%s..%s%s); holdout of %d days (%s..%s) is never fitted on", len(tdays), tdays[0], tdays[-1], win_note,
             len(holdout_days), holdout_days[0] if holdout_days else "-", holdout_days[-1] if holdout_days else "-")
    comps = []
    # 1 & 2. Per-strategy feature-group selection followed by each strategy's full hold grid.
    # Each strategy chooses its own input groups on its own candidates (so e.g. capitulation can adopt 'flow' while
    # whale_capitulation keeps 'rug' alone without being dragged down by ev's feature choice).
    fits = []
    seen_groups: set[str] = set()
    for name in sp.strategies:
        if stop is not None and stop.is_set():
            break
        s_groups, s_cols = _select_inputs(ds, sp, name, uni, sel, ev, tested, day0, stop, comps)
        seen_groups.update(s_groups)
        log.info("fitting strategy %s over holds %s (groups=%s, %d cols)", name, sp.strategies[name]["holds"], s_groups or ["base"], len(s_cols))
        f = fit_strategy(ds, name, s_cols, uni, sel, day0, stop, spec=sp)       # the full hold grid: the group step above fitted one hold only
        if f is None or not f.selection:
            comps.append(_comp(f"strategy: {name}", False, (f.reason if f else "no candidates") or "no admissible setting",
                               params={"groups": s_groups}, trials=f.trials if f else 0, best=f.best_seen if f else None))
            continue
        f.groups = list(s_groups)
        y_r = sp.label(ds, f.hold_min)
        evs = _on_eval(score_pick(ds, f.pick(ds, ev, uni), sp.hold_s(ds, f.hold_min), y_r, day0),
                       eval_days=len([d for d in tdays if d >= half]))
        sel_adm = f.selection.get("admissible")
        f.evaluation = evs.dict(); f.passed = passes(evs, fallback=not sel_adm)
        pf_bar = PF_MIN if evs.pf_min is None else evs.pf_min
        f.reason = (f"meets {bars(evs.gate, evs.pf_min)} on both halves" if sel_adm and evs.admissible else
                    f"profit fallback: below {WIN_MIN:.0%} winners, PF ≥{pf_bar:g} on both halves" if f.passed else "fails on the evaluation half")
        comps.append(_comp(f"strategy: {name}", f.passed, f.reason, f.selection, f.evaluation,
                           {"hold_min": f.hold_min, "line": f.line, "thr": f.thr, "high": f.high, "groups": list(f.groups)}, f.trials, best=f.best_seen))
        if f.passed:
            fits.append(f)
    if not fits:
        fallback_groups = [g for g in sp.groups if g in seen_groups]
        fallback_cols = list(sp.legacy_cols) + [x for g in fallback_groups for x in sp.groups[g]]
        return Stack(fallback_groups, fallback_cols, [], "score", None, comps, {}, {}, False, False, "no strategy passed its walk-forward test")
    # sizing tables from each strategy's out-of-sample trades (selection half: used to choose the combination rule)
    tables = {}
    cap_sp = ds_return_cap(ds, sp)
    for f in fits:
        y_r = sp.label(ds, f.hold_min); t = taken_idx(ds.ts, ds.mint, sp.hold_s(ds, f.hold_min), np.flatnonzero(f.pick(ds, sel, uni)))
        tables[f.name] = sizing.build_table(f.oos[t] - f.line, clip_returns(y_r[t], return_cap=cap_sp), return_cap=cap_sp)
    # 3. the book: which passed strategies it keeps and the rule between them -- every subset under each rule, scored as one
    # book. A strategy the book does better without is dropped here, in the open: until 2026-10-19 only the rule was chosen,
    # logged as having "made more" even when no rule cleared the bars (selector #154), and the win filter then priced ev out
    # of the book with its line instead. Memecoins choose the book on the walk-forward's last ``RECENT_BOOK_DAYS`` (Bryce,
    # 2026-10-25): every strategy in it has passed both halves on its own, and which of them earn a place beside each other
    # moves with the market. On the selection half (2026-05..07) the 10-22 stack kept capitulation alone, though from
    # mid-September ev + capitulation made as much or more, and on the 21 held-out days 54.9 against 32.2.
    if sp.name == "memecoin":
        # Choose the book on the recent tail of the SELECTION half only — never inside the evaluation half (ev), which
        # must remain completely untouched to judge stack.deployable honestly. Every candidate book must also clear
        # ``base_ok`` on the FULL selection half (matching the deploy gate in step 5) so combination can never pick a
        # subset that passes the 28-day tail while failing full-selection PF.
        sel_days = [d for d in tdays if d < half]
        b0 = sel_days[-1] - timedelta(days=RECENT_BOOK_DAYS - 1) if sel_days else tdays[0]
        book_rows, book_where = sel & (od >= b0.toordinal()), f"the selection half's last {RECENT_BOOK_DAYS} days ({b0}..{sel_days[-1]})"
        ch_set = set(ds.chains().tolist()) if len(ds.y) else set()
        single_ch = next(iter(ch_set)) if len(ch_set) == 1 else None
        mk = markets.for_chain(single_ch) if single_ch in markets.MARKETS else None
        k_frac = mk.kelly_fraction() if mk is not None else config.KELLY_FRACTION
        pos_cap = mk.max_position_fraction() if mk is not None else config.MAX_POSITION_FRACTION
    else:
        book_rows, book_where = sel, "the selection half"
        k_frac, pos_cap = config.KELLY_FRACTION, config.MAX_POSITION_FRACTION
    best_c = None; best_key = None; best_growth = (0.0, 0.0, 0.0); best_full = None
    combine = "score"; keep = list(fits); with_it = {}; with_it_key = {}; seen = None; n_books = 0
    same_window = (book_rows is sel)
    for k in range(len(fits), 0, -1):                              # larger books first: on a tie the book keeps more strategies
        for sub in itertools.combinations(fits, k):
            for rule in (("kelly", "score") if k > 1 else ("kelly",)):    # alone, a strategy trades the same rows under either rule
                n_books += 1
                pk_r, hd_r, rt_r, who_r = system_pick(ds, list(sub), book_rows, uni, rule, tables)
                s = score_pick(ds, pk_r, hd_r, rt_r, day0)
                if same_window:
                    s_full = s
                else:
                    pk_f, hd_f, rt_f, _ = system_pick(ds, list(sub), sel, uni, rule, tables)
                    s_full = score_pick(ds, pk_f, hd_f, rt_f, day0)
                if s.n > 0 and (seen is None or s.total > seen.total):
                    seen = s
                if sp.name == "memecoin":
                    calmar, log_g, max_dd = _book_growth(ds, list(sub), pk_r, hd_r, rt_r, who_r, tables, kelly_frac=k_frac, max_pos_frac=pos_cap)
                    # Require full selection half deployability (s_full.base_ok), prefer books clearing both full & recent bars,
                    # and rank by capital-constrained Kelly Calmar (log_growth / max(max_dd, 5%)) so high-edge books aren't
                    # bulldozed by thin-margin churners.
                    elig = bool(s_full.base_ok)
                    cand_key = (bool(s.admissible and s_full.admissible), bool(elig and s.base_ok), elig, calmar, log_g)
                else:
                    calmar, log_g, max_dd = s.total, s.total, 0.0
                    elig = bool(s.base_ok)
                    cand_key = (bool(s.admissible), elig, elig, s.total, s.total)
                for f in sub:                                      # the best book each strategy was part of, for the record
                    if f.name not in with_it_key or cand_key > with_it_key[f.name]:
                        with_it[f.name] = s; with_it_key[f.name] = cand_key
                if elig and (best_key is None or cand_key > best_key):
                    best_c = s; best_key = cand_key; best_growth = (calmar, log_g, max_dd); best_full = s_full
                    combine = rule; keep = list(sub)
    if best_c is None:
        comps.append(_comp("combination", False, f"no book of the passed strategies cleared the bars on {book_where}; all kept under '{combine}'",
                           params={"rule": combine, "strategies": [f.name for f in fits]}, trials=n_books, best=seen.dict() if seen else None))
    else:
        kept = [f.name for f in keep]
        comb_params = {"rule": combine, "strategies": kept}
        if sp.name == "memecoin":
            comb_params.update({"calmar": round(best_growth[0], 3), "log_growth": round(best_growth[1], 4), "max_dd": round(best_growth[2], 4),
                                "full_sel_pf": round(best_full.pf, 4) if best_full and best_full.pf is not None else None})
        comps.append(_comp("combination", True,
                           (f"{' + '.join(kept)} under '{combine}' achieved the best risk-adjusted Kelly growth on {book_where}"
                            if sp.name == "memecoin" else f"{' + '.join(kept)} under '{combine}' made the most on {book_where}"),
                           best_c.dict(), None, comb_params, n_books, best=seen.dict() if seen else None))
        for f in fits:
            if f.name not in kept:
                comps.append(_comp(f"combination: {f.name}", False, _dropped(best_c, with_it[f.name], book_where), with_it[f.name].dict(),
                                   params={"hold_min": f.hold_min, "line": f.line}, best=with_it[f.name].dict()))
        fits = keep; tables = {n: t for n, t in tables.items() if n in kept}
    # 4. meta-label per strategy: a filter at the strategy's own line (fit_meta never moves it)
    for f in fits:
        p, cut, info = fit_meta(ds, f, uni, sel, day0, stop)
        if cut is None:
            comps.append(_comp(f"meta-label: {f.name}", False, "trading without a cut-off did better on the selection half" if info["unfiltered"]
                               else "no cut-off cleared the bars on the selection half", trials=info["trials"], best=info.get("best_seen"))); continue
        log.info("meta-label %s: scoring the book before the filter (%.1f GB)", f.name, _rss_gb())
        before_s = score_pick(ds, *system_pick(ds, fits, sel, uni, combine, tables)[:3], day0)
        old = (f.meta_p, f.meta_cut); f.meta_p, f.meta_cut = p, cut
        log.info("meta-label %s: scoring the book after the filter (%.1f GB)", f.name, _rss_gb())
        after_sel = score_pick(ds, *system_pick(ds, fits, sel, uni, combine, tables)[:3], day0)
        log.info("meta-label %s: evaluation half, unfiltered book (%.1f GB)", f.name, _rss_gb())
        pk0, hd0, rt0, _ = system_pick(ds, [*(g for g in fits if g is not f), _without_meta(f, old)], ev, uni, combine, tables)
        log.info("meta-label %s: evaluation half, filtered book (%.1f GB)", f.name, _rss_gb())
        pk1, hd1, rt1, _ = system_pick(ds, fits, ev, uni, combine, tables)
        log.info("meta-label %s: scoring the evaluation half (%.1f GB)", f.name, _rss_gb())
        ev_s = _on_eval(score_pick(ds, pk1, hd1, rt1, day0), eval_days=len([d for d in tdays if d >= half]))
        log.info("meta-label %s: random-removal test (%.1f GB)", f.name, _rss_gb())
        rnd_ok, rnd = beats_random_removal(ds, pk0, pk1, hd1, rt1, day0, hold_before=hd0, returns_before=rt0)
        ok = better(after_sel, before_s) and passes(ev_s, fallback=not after_sel.admissible) and rnd_ok
        comps.append(_comp(f"meta-label: {f.name}", ok, "improves the book on the selection half, passes on the evaluation half and beats random removal" if ok
                           else "rejected (selection, evaluation or random-removal test)", after_sel.dict(), {**ev_s.dict(), "random_removal": rnd}, {"cut": cut, "line": f.line},
                           info["trials"], best=info.get("best_seen")))
        if not ok:
            f.meta_p, f.meta_cut = old
    # 4b. correctness per strategy (memecoins): P(clean) on all its candidates. On the chains with markets.RULES 'clean_gate'
    # its Kelly bands replace the EV margin's: built on the selection half's trades at the strategy's own line, each band with
    # its measured Kelly (a band with no edge gets 0), a pick below the first band with an edge blocked. Kept when, on the
    # strategy's evaluation-half trades on those chains, its bands grow the bankroll faster than the EV margin's on the same
    # trades (Kelly growth per trade, the measure sizing is for) and the book still passes there (Bryce, 2026-10-24: option a).
    # Forcing the lowest band to Kelly 0, the first design, cut 787 selection-half trades that had made +6.06 % each.
    if sp.name == "memecoin":
        clean_chains = markets.chains_with("clean_gate"); on = np.isin(ds.chains(), clean_chains)
        for f in (fits if on.any() else ()):
            if stop is not None and stop.is_set():
                break
            p = fit_correctness(ds, f, uni, stop)
            hold = sp.hold_s(ds, f.hold_min); y_r = sp.label(ds, f.hold_min)
            t = taken_idx(ds.ts, ds.mint, hold, np.flatnonzero(f.pick(ds, sel, uni) & on & np.isfinite(p)))
            if len(t) < 2 * sizing.MIN_BAND_TRADES:
                comps.append(_comp(f"correctness: {f.name}", False, f"{len(t)} selection-half trades on {'+'.join(clean_chains)}: too few for two bands")); continue
            p0 = float(np.min(p[t])); table = sizing.build_table(p[t] - p0, clip_returns(y_r[t], return_cap=cap_sp), return_cap=cap_sp)
            first = next((b for b in table if b["kelly"] > 0), None)
            if len(table) < 2 or first is None:
                comps.append(_comp(f"correctness: {f.name}", False, "its trades make a single band, or no band has an edge: nothing to size by")); continue
            clean = {"p0": p0, "cut": p0 + float(first["lo"]), "table": table, "chains": list(clean_chains), "ret": CLEAN_RET, "dd": CLEAN_DD}
            # Evaluate EV bands on pre-cut trades te0, and correctness bands on post-cut trades te1 (recomputing
            # taken_idx so blocked minutes properly allow re-entries rather than sitting as 0-return placeholders),
            # plus require the correctness cut itself to beat random removal when it blocks any trades.
            # NaN clean_p passes neutrally (EV-sized), matching StrategyFit.pick() and decide_all()/decide().
            pk_ev_base = f.pick(ds, ev, uni) & on
            pk_ev_cut = pk_ev_base & ~(np.isfinite(p) & (p < clean["cut"]))
            te0 = taken_idx(ds.ts, ds.mint, hold, np.flatnonzero(pk_ev_base))
            te1 = taken_idx(ds.ts, ds.mint, hold, np.flatnonzero(pk_ev_cut))
            k_ev = _band_kelly(tables.get(f.name) or [], f.oos[te0] - f.line)
            k_c = _band_kelly(table, p[te1] - p0)
            g_ev, g_c = _kelly_growth(k_ev, y_r[te0]), _kelly_growth(k_c, y_r[te1])
            pc0 = p[te0]
            rnd_ok, rnd_info = (beats_random_removal(ds, pk_ev_base, pk_ev_cut, hold, y_r, day0)
                                if clean["cut"] > p0 else (True, {"removed": 0}))
            growth = {"ev_bands": g_ev, "correctness_bands": g_c, "n_ev": int(len(te0)), "n_correctness": int(len(te1)),
                      "below_cut": int((np.isfinite(pc0) & (pc0 < clean["cut"])).sum()), "no_pclean": int((~np.isfinite(pc0)).sum()),
                      "random_removal": rnd_info}
            f.clean_p, f.clean_on, f.clean = p, on, clean
            sel_s = score_pick(ds, *system_pick(ds, fits, sel, uni, combine, tables)[:3], day0)
            pk1, hd1, rt1, _ = system_pick(ds, fits, ev, uni, combine, tables)
            ev_s = _on_eval(score_pick(ds, pk1, hd1, rt1, day0), eval_days=len([d for d in tdays if d >= half]))                    # the book with its cut, on the evaluation half
            ok = (g_ev is not None and g_c is not None and g_c > g_ev and len(te0) >= EVAL_MIN_TRADES and len(te1) >= EVAL_MIN_TRADES
                  and rnd_ok and passes(ev_s, fallback=not sel_s.admissible))
            bp = lambda g: "-" if g is None else f"{1e4 * g:+.1f}"                   # noqa: E731
            comps.append(_comp(f"correctness: {f.name}", ok,
                               (f"its bands grow the evaluation half's bankroll faster than the EV margin's ({bp(g_c)} vs {bp(g_ev)} bp a trade over "
                                f"{len(te1)}/{len(te0)} trades) and beat random removal; they size the strategy" if ok else
                                f"its bands do not beat the EV margin's on the evaluation half ({bp(g_c)} vs {bp(g_ev)} bp a trade), failed random removal, or the book fails there: "
                                "EV bands kept"),
                               sel_s.dict(), {**ev_s.dict(), "growth_per_trade": growth},
                               {"p0": p0, "cut": clean["cut"], "table": table, "chains": list(clean_chains)}))
            if not ok:
                f.clean_p, f.clean_on, f.clean = None, None, None
        # If correctness replaced any Solana sizing table in a multi-strategy book, re-verify combine rule on selection-only book_rows
        if len(fits) > 1 and any(f.clean is not None for f in fits):
            best_r = None
            for rule in ("kelly", "score"):
                pk_r, hd_r, rt_r, who_r = system_pick(ds, fits, book_rows, uni, rule, tables)
                sr = score_pick(ds, pk_r, hd_r, rt_r, day0)
                sf = score_pick(ds, *system_pick(ds, fits, sel, uni, rule, tables)[:3], day0)
                calmar, log_g, _ = _book_growth(ds, fits, pk_r, hd_r, rt_r, who_r, tables, kelly_frac=k_frac, max_pos_frac=pos_cap)
                rk = (bool(sr.admissible and sf.admissible), bool(sf.base_ok and sr.base_ok), bool(sf.base_ok), calmar, log_g)
                if sf.base_ok and (best_r is None or rk > best_r):
                    best_r, combine = rk, rule
    # Union of feature groups & columns across the surviving strategies (used by dump veto and live fail_closed)
    groups = [g for g in sp.groups if any(g in f.groups for f in fits)]
    cols_set = {c for f in fits for c in f.cols}
    cols = [c for c in ds.cols if c in cols_set] or list(sp.legacy_cols)
    # 5. veto
    veto = None
    pk, hd, rt, who = system_pick(ds, fits, tested, uni, combine, tables)
    v = fit_veto(ds, pk, hd, rt, sel, day0, cols, stop)
    if v is not None and v.get("cut") is not None:
        before_sel = score_pick(ds, pk & sel, hd, rt, day0); after_sel = score_pick(ds, pk & sel & ~(v["p"] >= v["cut"]), hd, rt, day0)
        ev_before = pk & ev; ev_after = ev_before & ~(v["p"] >= v["cut"])
        ev_s = _on_eval(score_pick(ds, ev_after, hd, rt, day0), eval_days=len([d for d in tdays if d >= half])); rnd_ok, rnd = beats_random_removal(ds, ev_before, ev_after, hd, rt, day0)
        ok = better(after_sel, before_sel) and passes(ev_s, fallback=not after_sel.admissible) and rnd_ok
        comps.append(_comp("dump veto", ok, "improves the book on the selection half, passes on the evaluation half and beats random removal" if ok else "rejected",
                           after_sel.dict(), {**ev_s.dict(), "random_removal": rnd}, {"dump": v["dump"], "cut": v["cut"]}, v["trials"], best=v.get("best_seen")))
        if ok:
            veto = v
    elif v is None:
        comps.append(_comp("dump veto", False, "too few candidate trades to fit it"))
    else:
        comps.append(_comp("dump veto", False, "no dump level and cut-off cleared the bars on the selection half", trials=v["trials"], best=v.get("best_seen")))
    # (hour and market-volume gates were removed on 2026-09-20: fitted on the selection half they blocked 8 of 24 hours
    # and 2 volume deciles, cutting the book from ~27 trades a day to under 1 on days nothing was fitted on. Strategies
    # still carry empty ``hours``/``regimes`` so models saved with gates keep working.)
    keep = ~(veto["p"] >= veto["cut"]) if veto else np.ones(len(ds.y), bool)
    # the whole book
    pk, hd, rt, who = system_pick(ds, fits, tested, uni, combine, tables); pk &= keep
    s_sel = score_pick(ds, pk & sel, hd, rt, day0); s_ev = _on_eval(score_pick(ds, pk & ev, hd, rt, day0), eval_days=len([d for d in tdays if d >= half]))
    tr_ev = taken_idx(ds.ts, ds.mint, hd, np.flatnonzero(pk & ev))
    ev_arms = np.array([fits[int(who[i])].hold_min for i in tr_ev], dtype=object) if len(tr_ev) else np.array([], dtype=object)
    rnd = _arm_matched_random(ds, sp, ev & uni, tr_ev, rt[tr_ev], ev_arms)
    ev_min_days = min(MEMECOIN_EVAL_MIN_DAYS, len([d for d in tdays if d >= half])) if s_ev.gate == "memecoin" else None
    dep, why = deploy_decision({"n": s_ev.n, "mean": s_ev.mean, "days": s_ev.days, "p_val": s_ev.p_val}, rnd,
                               min_days=ev_min_days, p_val=s_ev.p_val if s_ev.gate == "memecoin" else None)
    strict = s_sel.admissible and s_ev.admissible
    fb = (not strict) and s_sel.base_ok and s_ev.base_ok
    deployable = dep and (strict or fb)
    reason = (why + (f"; meets {bars(s_ev.gate, s_ev.pf_min)} on both halves" if strict else f"; profit fallback (below {WIN_MIN:.0%} winners)" if fb else f"; fails the stack's bars ({bars(s_ev.gate, s_ev.pf_min)})"))
    return Stack(groups, cols, fits, combine, veto, comps, s_sel.dict(), {**s_ev.dict(), "random_mean": rnd.get("mean")}, deployable, fb and deployable, reason, tables,
                 holdout_days=holdout_days)


def _arm_matched_random(ds: DecisionSet, sp: StackSpec, eligible: np.ndarray, tr: np.ndarray, rets: np.ndarray, arms: np.ndarray) -> dict:
    """Random baseline matched to the book's actual execution arms (maker vs random maker, taker vs random taker) when
    the spec supplies per-arm holds (Kalshi); market-parameterized return cap otherwise."""
    from .decisions import random_trades, summarize
    cap = ds_return_cap(ds, sp)
    if not sp.random_hold:
        rr = random_trades(ds, eligible, max(1, len(tr)))
        return summarize(clip_returns(rr, return_cap=cap))
    fin = np.isfinite(rets) if len(rets) else np.zeros(0, dtype=bool)
    arms_f = arms[fin] if len(arms) else np.array([], dtype=object)
    parts = []
    for arm in sorted({a for a in arms_f.tolist() if a is not None}, key=str):
        n_a = int(np.sum(arms_f == arm))
        if n_a <= 0:
            continue
        rr = random_trades(ds, eligible, n_a, hold_s=sp.hold_s(ds, arm), returns=sp.label(ds, arm))
        rr = rr[np.isfinite(rr)]
        if len(rr):
            parts.append(clip_returns(rr, return_cap=cap))
    if not parts:
        rr = random_trades(ds, eligible, max(1, len(tr)), hold_s=sp.random_hold(ds), returns=sp.label(ds, sp.ev_hold))
        rr = rr[np.isfinite(rr)]
        return summarize(clip_returns(rr, return_cap=cap))
    return summarize(np.concatenate(parts))
def _without_meta(f: StrategyFit, old) -> StrategyFit:
    import copy
    g = copy.copy(f); g.meta_p, g.meta_cut = old
    return g


def score_holdout_by_chain(ds: DecisionSet, models: dict, days: list, spec: "StackSpec | None" = None) -> dict:
    """``score_holdout`` on each chain's rows alone (Solana, Robinhood Chain), with each chain's own random baseline, and
    whether that chain's book may trade the stack: at least 30 holdout trades, a positive mean that beats random picks
    (the combined stack may carry an edge on one chain and none on the other)."""
    ch = ds.chains(); out = {}
    for c in sorted(set(ch.tolist())):
        h = score_holdout(ds.subset(ch == c), models, [d for d in days if d in set(ds.day[ch == c].tolist())], spec)
        n = int(h.get("n") or 0); m = h.get("mean"); rm = h.get("random_mean")
        out[c] = {**h, "deployable": bool(n >= 30 and m is not None and m > 0 and (rm is None or m > rm))}
    return out


def score_holdout(ds: DecisionSet, models: dict, days: list, spec: "StackSpec | None" = None) -> dict:
    """The deployed decision (``decide``: strategies, win filters, dump veto and gates as they would trade) scored on the
    days ``fit_stack`` withheld from every fit. It decides nothing — recorded and reported only. Feeding it back into any
    choice would make it a second evaluation half rather than a holdout."""
    from .decisions import random_trades, summarize
    sp = spec or memecoin_spec()
    if not days or not (models.get("strategies") or {}):
        return {}
    eligible = np.isin(day_ords(ds), [d.toordinal() for d in days]) & _ds_in_universe(sp, ds)
    rows = np.flatnonzero(eligible)
    out = {"days": [str(days[0]), str(days[-1])], "rows": int(len(rows))}
    if not len(rows):
        return out
    d = decide(models, ds.X[rows], ds.cols, ds.ts[rows], spec=sp, off="", chain=ds.chains()[rows])          # the model as fitted, whatever STRATEGIES_OFF says
    take = d["allow"]
    if not take.any():
        return {**out, "n": 0}
    idx = rows[take]
    hold_full = np.zeros(len(ds.y)); ret_full = np.full(len(ds.y), np.nan, np.float32)
    for name, m in models["strategies"].items():
        r = idx[d["strategy"][take] == name]
        if len(r):
            hs = sp.hold_s(ds, m["hold_min"]); hold_full[r] = hs[r] if np.ndim(hs) else hs
            ret_full[r] = sp.label(ds, m["hold_min"])[r]
    tr = taken_idx(ds.ts, ds.mint, hold_full, idx)
    cap = ds_return_cap(ds, sp)
    s = score_trades(ds, tr, ret_full, days[0], return_cap=cap)
    rnd_raw = random_trades(ds, eligible, max(1, len(tr)), hold_s=sp.random_hold(ds) if sp.random_hold else None,
                            returns=sp.label(ds, sp.ev_hold) if sp.random_hold else None)
    rnd = summarize(clip_returns(rnd_raw[np.isfinite(rnd_raw)], return_cap=cap))
    return {**out, **s.dict(), "random_mean": rnd.get("mean")}


# ---------------------------------------------------------------- deployment: final models and live decisions
def fit_keep(ds: DecisionSet, exclude_days: list | None = None) -> np.ndarray:
    """The rows ``final_models`` may fit on: every row (or the trailing ``ds.train_window_days`` when rolling), and with
    ``exclude_days`` none of those days' rows and only rows whose label was known before the first of them
    (``known_before``, plus a max-hold purge when ``ds.label_ts`` is not set so memecoin forward holds up to 4 h never
    spill into the first holdout day)."""
    if not exclude_days:
        keep = np.ones(len(ds.y), bool)
        end_ord = ds.days[-1].toordinal() if len(ds.y) else 0
    else:
        cut = _day_start(min(exclude_days))
        keep = ~np.isin(day_ords(ds), [d.toordinal() for d in exclude_days]) & known_before(ds, cut)
        if getattr(ds, "label_ts", None) is None:
            max_h = float(max(ds.fwd_h) * 60.0) if ds.fwd_h else float(ds.horizon_s)
            keep &= (ds.ts + max_h + 60.0) <= cut
        end_ord = min(exclude_days).toordinal() - 1
    tw = _train_window(ds)
    if tw is not None and len(ds.y):
        keep &= day_ords(ds) >= (end_ord - tw + 1)
    return keep


def final_models(ds: DecisionSet, stack: Stack, exclude_days: list | None = None, spec: "StackSpec | None" = None) -> dict:
    """Every accepted component refit on all days (the walk-forward only chose their settings): per strategy its GBM over
    its candidates and hold, its win classifier on all its out-of-sample candidates; the veto on all candidate trades.
    ``exclude_days``: leave those days out of every fit, so the result can be scored on days it has never seen. Deployment
    refits on everything; only the holdout measurement excludes, or it would be scoring itself in sample."""
    sp = spec or memecoin_spec()
    uni = _ds_in_universe(sp, ds); out = {"strategies": {}, "veto": None, "combine": stack.combine, "spec": sp.name}
    keep = fit_keep(ds, exclude_days)
    for f in stack.fits:
        ci = np.asarray([ds.cols.index(x) for x in f.cols]); y = sp.label(ds, f.hold_min)
        y_tr = sp.train_label(ds, f.name, f.hold_min) if getattr(sp, "train_label", None) else y
        loose = np.zeros(len(ds.y), bool)
        for high in sp.strategies[f.name]["highs"]:
            loose |= uni & sp.base_mask(f.name, ds.X, ds.cols, high)
        rows = np.flatnonzero(loose & np.isfinite(y_tr) & keep)
        gbm, scaler = sp.fit_final(ds, rows, ci, f.hold_min) if getattr(sp, "fit_final", None) else fit_regressor(ds.X[np.ix_(rows, ci)], y_tr[rows], seed=99)
        meta = None
        if f.meta_cut is not None:
            mr = np.flatnonzero(uni & sp.base_mask(f.name, ds.X, ds.cols, f.high) & trigger_mask(f.name, f.thr, ds.X, ds.cols, sp) & np.isfinite(f.oos) & (f.oos >= 0) & np.isfinite(y) & keep)
            y_meta = (y[mr] > 0).astype(np.int8)
            if len(mr) >= 20 and np.unique(y_meta).size >= 2:
                mc, ms = fit_classifier(np.c_[ds.X[np.ix_(mr, ci)], f.oos[mr]], y_meta, seed=99)
                meta = {"model": mc, "scaler": ms, "cut": f.meta_cut}
            else:
                log.warning("final_models(%s): skipping meta-label classifier (n=%d, classes=%d)", f.name, len(mr), int(np.unique(y_meta).size))
        clean = None
        if f.clean is not None:                                       # correctness: P(clean) refit on the clean-gate chains' candidates only
            yc = clean_label(ds, f.hold_min, sp)
            on_c = np.isin(ds.chains(), f.clean["chains"]) if f.clean.get("chains") else np.ones(len(ds.y), bool)
            cr = np.flatnonzero(uni & on_c & sp.base_mask(f.name, ds.X, ds.cols, f.high) & trigger_mask(f.name, f.thr, ds.X, ds.cols, sp) & np.isfinite(yc) & keep)
            y_clean = yc[cr].astype(np.int8)
            if len(cr) >= 20 and np.unique(y_clean).size >= 2:
                cc, cs = fit_classifier(ds.X[np.ix_(cr, ci)], y_clean, seed=99)
                clean = {"model": cc, "scaler": cs, **{k: f.clean[k] for k in ("p0", "cut", "table", "chains", "ret", "dd")}}
            else:
                log.warning("final_models(%s): skipping correctness classifier (n=%d, classes=%d)", f.name, len(cr), int(np.unique(y_clean).size))
        out["strategies"][f.name] = {"gbm": gbm, "scaler": scaler, "cols": list(f.cols), "groups": list(f.groups), "line": f.line, "hold_min": f.hold_min, "thr": dict(f.thr), "high": f.high,
                                     "meta": meta, "hours": list(f.hours), "regimes": list(f.regimes), "sizing": stack.tables.get(f.name) or [],
                                     "clean": clean, "selection": f.selection, "evaluation": f.evaluation}
    if stack.veto is not None:
        pk, hd, rt, _ = system_pick(ds, stack.fits, np.ones(len(ds.y), bool), uni, stack.combine, stack.tables)
        rows = np.flatnonzero(pk & np.isfinite(rt) & keep); ci = np.asarray([ds.cols.index(x) for x in stack.cols])
        y = np.searchsorted(stack.veto["levels"], rt[rows], side="left").astype(np.int8)
        if len(rows) >= 20 and np.unique(y).size >= 2:
            vm, vs = fit_classifier(ds.X[np.ix_(rows, ci)], y, seed=99)
            out["veto"] = {"model": vm, "scaler": vs, "cols": list(stack.cols), "k": stack.veto["level_index"], "cut": stack.veto["cut"], "dump": stack.veto["dump"]}
        else:
            log.warning("final_models: skipping dump veto classifier (n=%d, classes=%d)", len(rows), int(np.unique(y).size))
    return out


def decide_all(models: dict, X: np.ndarray, cols: list[str], t_start, spec: "StackSpec | None" = None, off: str | None = None,
               chain: str | None = None) -> dict:
    """Every accepted strategy's own view of each row: ``trig`` (its fitted trigger fires), ``score`` (its predicted net
    return over its hold, −inf off the trigger), ``allow`` (at/above its line and not blocked by its win filter, its
    gates or the dump veto), ``why`` (the blocking filter), ``off`` (switched off there), plus its line, hold and sizing
    table. ``t_start``: the minute start (a scalar, or one per row) — the hour gates use it. ``off``: the
    ``config.STRATEGIES_OFF`` value to apply (None: the setting): a switched-off strategy is still scored, so the fly's
    teacher scores and its scored rows do not change, but no filter runs on its rows and none is allowed ("<name> off by
    setting"). Training and holdout scoring pass "": they measure the model as fitted, whatever the setting. A strategy
    the spec does not define never fires (``fires``)."""
    sp = spec or memecoin_spec()
    X = np.atleast_2d(X); n = len(X)
    hour = ((np.broadcast_to(np.asarray(t_start, dtype=np.float64), (n,)) // 3600) % 24).astype(int)
    out = {}
    for name, m in (models.get("strategies") or {}).items():
        trig = fires(name, m, X, cols, sp)
        sc = np.full(n, -np.inf); why = np.full(n, "", dtype=object); ci = None
        if trig.any():                                   # (its inputs are read only where it fires: an unknown strategy's may be gone)
            ti = np.flatnonzero(trig); ci = np.asarray([cols.index(x) for x in m["cols"]])
            sc[ti] = sp.score_final(m, X[np.ix_(ti, ci)], X[ti], cols, m["hold_min"]) if getattr(sp, "score_final", None) else predict_gbm(m["gbm"], m["scaler"].transform(X[np.ix_(ti, ci)]))
        off_ = off_rows(name, X, cols, off, sp, chain=chain) & trig
        why[off_ & (sc >= m["line"])] = f"{name} off by setting"
        ok = trig & (sc >= m["line"]) & ~off_
        if m.get("meta") is not None and ok.any():
            idx = np.flatnonzero(ok); cls = list(m["meta"]["model"].classes_)
            pr = m["meta"]["model"].predict_proba(m["meta"]["scaler"].transform(np.c_[X[np.ix_(idx, ci)], sc[idx]]))
            p = pr[:, cls.index(1)] if 1 in cls else np.zeros(len(idx))
            low = np.zeros(n, bool); low[idx] = p < m["meta"]["cut"]; why[low] = "win filter (meta-label)"
        cl = m.get("clean"); pc = np.full(n, np.nan); on = np.zeros(n, bool)
        if cl is not None and ok.any():                                # correctness, behind the EV line (the first screen)
            idx = np.flatnonzero(ok); cls = list(cl["model"].classes_)
            pr = cl["model"].predict_proba(cl["scaler"].transform(X[np.ix_(idx, ci)]))
            pc[idx] = pr[:, cls.index(1)] if 1 in cls else 0.0
            on = rows_on_chains(X, cols, cl["chains"], chain=chain)
            low = ok & on & np.isfinite(pc) & (pc < cl["cut"]) & (why == "")
            why[low] = [f"correctness {v * 100:.0f} % below {cl['cut'] * 100:.0f} % (no band with an edge below it)" for v in pc[low]]
        gated = ok & np.isin(hour, m.get("hours", [])) & (why == "")
        why[gated] = [f"hour {h} UTC gated" for h in hour[gated]]
        if m.get("regimes") and "mkt_vol_1h" in cols:
            mv = X[:, cols.index("mkt_vol_1h")]
            for lo, hi in m["regimes"]:
                why[ok & (mv >= lo) & (mv < hi) & (why == "")] = "market-volume regime gated"
        out[name] = {"trig": trig, "score": sc, "allow": ok & (why == ""), "why": why, "line": m["line"], "hold_min": m["hold_min"], "sizing": m["sizing"],
                     "pclean": pc, "clean_on": on, "clean": None if cl is None else {k: cl[k] for k in ("p0", "cut", "table", "chains")}, "off": off_}
    v = models.get("veto")
    if v is not None and out:
        any_ok = np.zeros(n, bool)
        for d in out.values():
            any_ok |= d["allow"]
        if any_ok.any():
            idx = np.flatnonzero(any_ok); ci = np.asarray([cols.index(x) for x in v["cols"]])
            pr = v["model"].predict_proba(v["scaler"].transform(X[np.ix_(idx, ci)]))
            n_cls = max(int(max(v["model"].classes_)) + 1, int(v["k"]) + 1)
            full = np.zeros((len(idx), n_cls)); full[:, v["model"].classes_.astype(int)] = pr
            bad = idx[np.cumsum(full, axis=1)[:, v["k"]] >= v["cut"]]
            for d in out.values():
                hit = bad[d["allow"][bad]]
                d["allow"][hit] = False; d["why"][hit] = f"dump veto (P(≤{v['dump'] * 100:.0f} %) ≥ {v['cut']:.2f})"
    return out


def decide(models: dict, X: np.ndarray, cols: list[str], t_start, spec: "StackSpec | None" = None, per: dict | None = None, off: str | None = None,
           chain: str | None = None) -> dict:
    """The selector's decision for each row of one minute (``t_start`` = the minute's start): which strategy trades it,
    its predicted net return, hold, line and sizing table, and whether a filter blocks it (with the reason). ``per``: this
    minute's ``decide_all`` when the caller has it already (one pass over the stack); ``off``: as ``decide_all``.
    Correctness: ``pclean`` is the chosen strategy's P(clean) (NaN without one); where it sizes the row (its chains),
    ``tables`` holds its correctness bands and ``size_margin`` the margin they are read at (P(clean) − its p0), else NaN
    and the row is sized by its EV margin (score − line), as before.
    A strategy switched off (``config.STRATEGIES_OFF``) leaves the book as if it were not in it: any strategy still on
    that would trade a row takes it, whatever their keys; only a row no strategy still on would trade goes to it, blocked
    with its reason ("<name> off by setting"), so the record says why the row was not bought. Likewise, an allowed
    strategy always takes precedence over a sibling blocked by its own per-strategy gate (matching ``system_pick()``),
    while blocked ON strategies still beat OFF strategies so rejection reasons remain informative when all block a row."""
    sp = spec or memecoin_spec()
    X = np.atleast_2d(X); n = len(X)
    if per is None:
        per = decide_all(models, X, cols, t_start, sp, off=off, **({"chain": chain} if chain is not None else {}))
    best_key = np.full(n, -np.inf); strat = np.full(n, None, dtype=object); score = np.full(n, -1.0); hold = np.zeros(n)
    thr = np.full(n, np.inf); tables = [[] for _ in range(n)]; allow = np.zeros(n, bool); reason = np.full(n, "no strategy fires", dtype=object)
    pclean = np.full(n, np.nan); size_margin = np.full(n, np.nan); best_rank = np.full(n, -1, dtype=np.int8)
    for name, d in per.items():
        sc = d["score"]; margin = sc - d["line"]; cl = d.get("clean"); pc = d.get("pclean")
        by_c = (d["clean_on"] & np.isfinite(pc)) if cl is not None else np.zeros(n, bool)
        cm = (pc - cl["p0"]) if cl is not None else np.full(n, np.nan)
        if models.get("combine") == "kelly" and (d["sizing"] or cl is not None):
            key = np.array([(((sizing.band_for(cl["table"] if by_c[i] else d["sizing"], cm[i] if by_c[i] else margin[i]) or {}).get("kelly") or 0.0)
                             if np.isfinite(margin[i]) else -np.inf) for i in range(n)]) + 1e-9 * sc
        else:
            key = sc
        on = ~d["off"] if d.get("off") is not None else np.ones(n, bool)
        # 3-tier priority: allowed (2) > blocked ON (1) > switched OFF (0), matching system_pick() while keeping informative block reasons
        rank = np.where(d["allow"], 2, np.where(on, 1, 0)).astype(np.int8)
        cand = d["trig"] & (sc >= d["line"]) & (key > -np.inf)
        take = cand & ((rank > best_rank) | ((rank == best_rank) & (key > best_key)))
        best_rank = np.where(take, rank, best_rank); best_key = np.where(take, key, best_key)
        for i in np.flatnonzero(take):
            strat[i] = name; score[i] = sc[i]; hold[i] = sp.hold_seconds(d["hold_min"]) if getattr(sp, "hold_seconds", None) else d["hold_min"] * 60.0; thr[i] = d["line"]
            tables[i] = cl["table"] if by_c[i] else d["sizing"]; size_margin[i] = cm[i] if by_c[i] else np.nan
            pclean[i] = pc[i] if pc is not None else np.nan
            allow[i] = bool(d["allow"][i]); reason[i] = d["why"][i] or "trade"
    return {"strategy": strat, "score": score, "hold_s": hold, "threshold": thr, "tables": tables, "allow": allow, "reason": reason,
            "pclean": pclean, "size_margin": size_margin}


# ---------------------------------------------------------------- the memecoin stack's spec (every default above)
def _memecoin_label(ds: DecisionSet, H):
    if H in ds.fwd_h:
        return ds.fwd_h[H]
    return ds.fwd_pess if H * 60 == ds.horizon_s else None


def _memecoin_in_universe(X, cols):
    from .selector import in_universe
    return in_universe(X, cols)


def _ds_in_universe(sp: StackSpec, ds: DecisionSet) -> np.ndarray:
    """Universe mask for ``ds``, passing chain + causal pool fee to ``selector.in_universe`` for memecoins."""
    if sp.name == "memecoin" and sp.in_universe is _memecoin_in_universe:
        from .selector import in_universe
        return in_universe(ds.X, ds.cols, chain=getattr(ds, "chain", None), fee_rate=getattr(ds, "fee_rate", None),
                           farm_flag=getattr(ds, "farm_flag", None))
    return sp.in_universe(ds.X, ds.cols)


def _memecoin_train_label(ds: DecisionSet, name: str, H):
    st = REGISTRY.get(name)
    if st is not None and st.target == "tb":
        return ds.tb_h.get(H)
    return _memecoin_label(ds, H)


def memecoin_spec(chain: str | None = None, *, min_hold_min: int | None = None) -> StackSpec:
    """The memecoin spec, read from this module's globals at call time (tests monkeypatch STRATEGIES, GROUPS, LEGACY_COLS).
    When ``min_hold_min`` (or ``markets.for_chain(chain).min_hold_min()``) is > 0, each strategy's hold grid is pruned
    to holds >= that floor (e.g. Solana 120d rolling window searches >= 180m holds to avoid short-hold selection overfitting)."""
    mh = int(min_hold_min) if min_hold_min is not None else (markets.for_chain(chain).min_hold_min() if chain in markets.MARKETS else 0)
    if mh > 0:
        strats = {k: {**v, "holds": tuple(h for h in v["holds"] if h >= mh) or (max(v["holds"]),)} for k, v in STRATEGIES.items()}
        ev_holds = strats.get("ev", {}).get("holds") or (EV_HOLD,)
        ev_h = EV_HOLD if EV_HOLD >= mh else min(ev_holds)
    else:
        strats, ev_h = STRATEGIES, EV_HOLD
    return StackSpec(name="memecoin", strategies=strats, base_mask=base_mask, trigger_value=trigger_value, groups=GROUPS, legacy_cols=list(LEGACY_COLS),
                     ev_hold=ev_h, in_universe=_memecoin_in_universe, label=_memecoin_label, hold_s=lambda ds, H: H * 60.0,
                     oos=lambda ds, rows, y, ci, H, stop, label: wf_regress(ds, rows, y, ci, stop, label=label + " min"),
                     train_label=_memecoin_train_label)


MEMECOIN = memecoin_spec()
