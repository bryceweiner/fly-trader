"""The selector: a gradient-boosted model of each minute's net return over the hold (``train/decisions.HOLD_MIN``).

Strategy: the model predicts the net return of buying a token now and selling ``HOLD_MIN`` minutes later, after the
real fees and price impact; it trains on every eligible minute. It trades only tokens at least ``MIN_AGE_H`` hours
past graduation (or graduated before the archive began) — random entries into younger tokens lose 4–28 % per trade at
real costs; never a serial rugger's coin, and a coin whose creator bought most of the supply at launch only while the
position is sold before the coin is 12 h old. ``in_universe`` is the one definition of that universe for training,
backtest and the live engine.

Trading configuration, shared verbatim with the fly (``train/fly_selector.py``): features robust-scaled
(``train/scaling.py``); buy when the predicted net return clears the buy line; the line is the one (of
``LINE_CANDIDATES``) with the most total net profit on the first half of the walk-forward's out-of-sample days, and it
is judged on the second half only; same universe, gates, one position per token, hold, pessimistic fills, paper costs
and sizing procedure (``agent/sizing.py`` bands from the out-of-sample trades).

Walk-forward protocol (the strategy gate): every day after a 21-day warm-up is a test day, scored by a model fit on
every eligible minute of the days at least two days earlier (refit every 7 days). A model goes to work only if the
evaluation half made money after costs, beat random picks from the same universe and has at least 100 trades. The
deployed model is then fit on every day and saved with its line, scaler and sizing table
(``data/brain/selectors/selector_<ts>.skops`` + ``brain_snapshots`` kind 'selector'). Runs inside the training
pipeline (``train/pipeline.py``) and as ``fly-trader train-selector``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .. import config
from ..agent import sizing
from ..db.apilog import record_event
from ..db.connection import transaction
from ..market.features import FEATURE_VERSION
from . import model_io, progress as prog
from .decisions import HOLD_MIN, MIN_RESQ_SOL, MIN_VOL_15M_SOL, X_COLS, DecisionSet, build, evaluate, random_trades, rank_corr, summarize, taken_rows
from .scaling import RobustScaler

log = logging.getLogger(__name__)
SELECTOR_DIR = config.BRAIN_DIR / "selectors"
# the data and model definitions a selector was trained on (the input columns by hash, so dropping or adding one retires
# old models); a model from other definitions is never loaded or shown. The fly has its own (train/fly_selector.FLY_VERSION),
# so a change to the fly never retires a selector. The corpus build versions (mature.AGG_VERSION, rh/corpus.RH_AGG_VERSION)
# are not definitions: they say when the corpus files are rebuilt (which tokens and legs a day holds), not what a model's
# inputs, labels or costs mean, so a rebuild never retires a model (until 2026-10-23 they were keys here, and widening the
# universe to data already in the corpus would have stopped all trading until a retrain).
def _skill_version() -> str:
    from .wallet_skill import skill_version
    return skill_version()


def _rh_costs() -> str:
    from .. import config
    return f"pons-kyber-2:{config.RH_ETH_PER_SOL:g}:{config.RH_LABEL_SIZE_ETH:g}:{config.RH_TX_FEE_ETH:g}:{config.RH_HOOK_FEE:g}:{config.RH_HOP_FEE:g}:{config.RH_TX_FEE_MULTIHOP_ETH:g}"


def _rh_version() -> dict:
    """The Robinhood Chain definitions: its skill space and cost constants."""
    from ..rh.wallet_skill import skill_version as rh_skill
    return {"rh_skill": rh_skill(), "rh_costs": _rh_costs()}


def _ely_costs() -> str:
    from .. import config
    return (f"montra-kyber-1:{config.ELY_HYPE_PER_SOL:g}:{config.ELY_LABEL_SIZE_HYPE:g}:{config.ELY_TX_FEE_HYPE:g}:"
            f"{config.ELY_HOOK_FEE:g}:{config.ELY_HOP_FEE:g}:{config.ELY_HOP_FEE_STABLE:g}:{config.ELY_HOP_FEE_MONTRA:g}:"
            f"{config.ELY_TX_FEE_MULTIHOP_HYPE:g}:{config.ELY_MAX_FEE_RATE:g}")


def _ely_version() -> dict:
    """The Elysium L2 definitions: its skill space, cost constants, and max fee gate."""
    from .. import ely
    return {"ely_skill": ely.skill_version(), "ely_costs": _ely_costs()}


# Per-chain selector definition registries (permanent multi-chain rule: bumping one chain's selector, costs, features,
# meta, or universe version retires ONLY that chain's snapshots and walk-forward caches, never another chain's).
SELECTOR_VERSIONS: dict[str, dict] = {
    "sol": {"features": FEATURE_VERSION, "costs": "real-fees-sized-2", "selector": "per-chain-2", "units": "sol-equiv-1", "meta": "rug-1"},
    "rh":  {"features": FEATURE_VERSION, "costs": "real-fees-sized-2", "selector": "per-chain-2", "units": "sol-equiv-1", "meta": "rug-1"},
    "ely": {"features": FEATURE_VERSION, "costs": "real-fees-sized-2", "selector": "per-chain-2", "units": "sol-equiv-1", "meta": "rug-1"},
}
UNIVERSE_VERSION = "creator-3"      # default universe version; override per chain in UNIVERSE_VERSIONS below
UNIVERSE_VERSIONS: dict[str, str] = {
    "sol": UNIVERSE_VERSION,
    "rh":  UNIVERSE_VERSION,
    "ely": UNIVERSE_VERSION,
}


def universe_version(chain: str | None = None) -> str:
    """The walk-forward cache universe version for ``chain`` (independent per chain)."""
    c = chain or "sol"
    return UNIVERSE_VERSIONS.get(c, UNIVERSE_VERSION)


def data_version(chain: str | None = None) -> dict:
    """The data and model definitions a selector for ``chain`` was trained on.

    Permanent multi-chain rule (2026-12-08): every enabled chain trains its own independent selector strictly on its own
    rows and curve, and owns its own entry in ``SELECTOR_VERSIONS``. Each chain carries its own ``chain`` tag and only
    its own cost/skill/version definitions, so bumping or tuning one chain never contaminates or invalidates another's.
    """
    c = chain or "sol"
    defs = SELECTOR_VERSIONS.get(c) or SELECTOR_VERSIONS["sol"]
    base = {
        **defs,
        "cols": hashlib.sha1(",".join(X_COLS).encode()).hexdigest()[:8],
        "chain": c,
    }
    if c == "sol":
        base["skill"] = _skill_version()
        if config.SOL_FARM_GUARD:
            from .flow import FARM_VERSION
            base["farm_guard"] = FARM_VERSION
    elif c == "rh":
        base.update(_rh_version())
    elif c == "ely":
        base.update(_ely_version())
    return base


def all_data_versions() -> dict[str, dict]:
    """Current selector definition versions for every registered chain."""
    from .. import markets
    return {c: data_version(c) for c in markets.MARKETS}


DATA_VERSION = data_version("sol")
WARMUP_DAYS, BLOCK_DAYS = 21, 7      # walk-forward: the first 21 days only train; every later day is tested, refit every 7 days
MIN_AGE_H = 6.0                      # trade only tokens at least this long past graduation (unknown age = graduated before the archive); fitted, see decisions.HOLD_MIN
# Creator rules (2026-10-28, after the USDP rug: its creator bought 79 % of the supply in the launch transaction, which
# graduated it the same second; it was drained 13.7 h later, 97 minutes after the live book bought it). Of the coins
# whose creator bought ≥ half the supply at launch and that still stood 6 h after graduation, 82 % later fell 90 % within
# an hour, median 24 h after graduation (other graduates: 24 %); data/scratch/rug_20261028.
# A coin whose creator owned more than CREATOR_HEAVY_SHARE of the supply -- its launch buy, or what it held when the coin
# graduated together with the wallets that bought in its launch block -- is never traded, and neither is a coin whose
# launch or curve is unknown (no creator facts: it can't be shown to be clean). Until 2026-10-29 such a coin was traded up
# to 8 h after graduation at 0.1 SOL; that night two "XTO" coins, each launched by a fresh wallet that bought the whole
# curve (79 %), were drained 7.9 and 7.6 h after graduating, 111 and 6 minutes after the live book bought them.
# A serial rugger -- at least one earlier graduation with a known outcome, and at least SERIAL_RUG_SHARE of them fell
# 90 % within an hour of graduating -- is never traded: of 16 rug signals fixed before the test, the only one whose
# exclusion raised selector #640's out-of-sample growth in the selection half, the evaluation half and the holdout.
CREATOR_HEAVY_SHARE = 0.7
SERIAL_RUG_SHARE = 0.5
MIN_EV = 0.01                       # the buy line of a model before its walk-forward chose one
LINE_CANDIDATES = (0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03)
MIN_LINE_TRADES = 100
GBM_PARAMS = dict(max_iter=200, learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=300, l2_regularization=1.0)
IC_SAMPLE = 200_000


def creator_heavy(dev_share) -> bool:
    """The creator's own launch buy was more than ``CREATOR_HEAVY_SHARE`` of the supply (unknown: no)."""
    return dev_share is not None and np.isfinite(float(dev_share)) and float(dev_share) > CREATOR_HEAVY_SHARE


def in_universe(X: np.ndarray, cols: list[str], *, chain: str | None = None, fee_rate: np.ndarray | None = None,
                farm_flag: np.ndarray | None = None) -> np.ndarray:
    """Rows the models may trade: at least ``MIN_AGE_H`` hours past graduation, never a serial rugger's coin,
    never creator-heavy, never missing launch/curve metadata. On Elysium, also enforces ``ELY_MAX_FEE_RATE`` as a buy
    gate (keeping all fee tiers in training while gating entries symmetrically with live ``MinuteEngine.eligible``).
    On Solana, enforces ``SOL_FARM_GUARD`` (``train/flow.is_pump_farm``) symmetrically when enabled."""
    X = np.atleast_2d(X); c = {n: i for i, n in enumerate(cols)}
    known = X[:, c["age_known"]] != 0; age = np.expm1(X[:, c["log_age_h"]])
    ok = ~known | (age >= MIN_AGE_H)
    if "prior_known" in c and "prior_rug_share" in c:
        ok &= ~((X[:, c["prior_known"]] >= 1) & (X[:, c["prior_rug_share"]] >= SERIAL_RUG_SHARE))
    for flag in ("meta_known", "curve_known"):                    # NaN (unknown in a training row) fails too
        if flag in c:
            ok &= X[:, c[flag]] > 0.5
    share = lambda n: np.nan_to_num(X[:, c[n]]) if n in c else np.zeros(len(X), np.float32)
    ok &= ~(np.maximum(share("dev_share"), share("dev_hold_share") + share("bundle_share")) > CREATOR_HEAVY_SHARE)
    if chain is not None and config.ELY_MAX_FEE_RATE > 0:
        is_ely = np.full(len(X), chain == "ely", dtype=bool) if isinstance(chain, str) else (np.asarray(chain) == "ely")
        if is_ely.any():
            cap = float(config.ELY_MAX_FEE_RATE) + 1e-6
            if fee_rate is not None:
                fr = np.asarray(fee_rate, dtype=float)
                ok &= (~is_ely) | (~np.isfinite(fr)) | (fr <= cap)
            elif "exit_cost_0p1" in c and "log_liquidity_sol" in c:
                # Recover causal pool fee from normalized SOL-equiv liquidity (2*resq_sol) and exit_cost_0p1
                resq_nat = 0.5 * np.expm1(np.clip(X[:, c["log_liquidity_sol"]].astype(np.float64), 0.0, 80.0)) * config.ELY_HYPE_PER_SOL
                ref = 0.1 * config.ELY_HYPE_PER_SOL
                imp01 = np.where(resq_nat > 0, ref / (ref + resq_nat), 1.0)
                est_fee = np.clip(X[:, c["exit_cost_0p1"]].astype(np.float64) - imp01 - config.ELY_TX_FEE_HYPE / ref, 0.0, 1.0)
                ok &= (~is_ely) | (est_fee <= cap)
    if config.SOL_FARM_GUARD and farm_flag is not None:
        is_sol = np.ones(len(X), dtype=bool) if chain is None else (
            np.full(len(X), chain == "sol", dtype=bool) if isinstance(chain, str) else (np.asarray(chain) == "sol")
        )
        ok &= (~is_sol) | (~np.asarray(farm_flag, dtype=bool))
    return ok


RETIRED_KEYS = ("agg", "rh_agg")     # the corpus build versions, dropped from the definitions 2026-10-23


def defs_match(stored, current: dict) -> bool:
    """A stored definitions record (a fly's or a replay verdict's ``data``) equals ``current`` once the keys retired from the
    definitions (``RETIRED_KEYS``, when ``current`` no longer has them) are set aside. Retiring a key never retires a fly;
    every other difference still does, an extra key included (a distilled fly's ``distil`` keeps it out)."""
    if not isinstance(stored, dict):
        return False
    return {k: v for k, v in stored.items() if k in current or k not in RETIRED_KEYS} == current


def is_current(meta: dict | None, chain: str | None = None) -> bool:
    """Trained on every definition in ``data_version(chain)`` (requiring ``cols`` and exact defs match once retired
    corpus build keys are ignored). When ``chain`` is given, the snapshot must match that chain's own definitions."""
    d = (meta or {}).get("data")
    if not (meta and isinstance(d, dict)):
        return False
    target = chain or meta.get("chain") or d.get("chain")
    if target is None:
        return False
    cur = data_version(target)
    return "cols" in d and defs_match(d, cur)


def is_deployable(meta: dict | None, chain: str | None = None) -> bool:
    """Trained on the current definitions AND its evaluation half made money after costs and beat random picks."""
    return is_current(meta, chain=chain) and bool(meta.get("deployable"))


CHAIN_PIN_MIN_TRADES = 15    # explicit operator pin still requires positive chain holdout beating random over >= 15 trades


def chain_verdict(meta: dict | None, chain: str, *, pinned: bool = False) -> tuple[bool, str]:
    """Whether a selector's holdout lets it trade ``chain``: every chain with markets.RULES 'chain_verdict' (both Solana
    and Robinhood Chain) must show a positive holdout edge beating random on its own rows (score_holdout_by_chain), and
    a per-chain selector trained for another chain is always refused (permanent multi-chain rule).
    An explicit operator pin (``pinned=True``) lowers only the trade-count floor from 30 to ``CHAIN_PIN_MIN_TRADES``;
    a losing, untested, or wrong-chain selector is still refused."""
    from .. import markets
    model_chain = (meta or {}).get("chain") or ((meta or {}).get("data") or {}).get("chain")
    if model_chain is None:
        return False, f"selector is missing chain provenance (cannot verify it was trained for {chain})"
    if model_chain != chain:
        return False, f"selector was trained for {model_chain}, not {chain}"
    if not markets.for_chain(chain).has("chain_verdict"):
        return True, "ok"
    chains = (meta or {}).get("chains") or {}
    c = chains.get(chain)
    if not c:
        return False, f"the selector was not judged on {chain} rows"
    dep = c.get("deployable")
    if dep is None and chain == "sol":
        dep = bool((meta or {}).get("deployable"))
    if not dep and pinned:
        n = int(c.get("n") or 0); m = c.get("mean"); rm = c.get("random_mean")
        dep = bool(n >= CHAIN_PIN_MIN_TRADES and m is not None and m > 0 and (rm is None or m > rm))
    return bool(dep), f"{chain} holdout: {c.get('n', 0)} trades, mean {(c.get('mean') or 0) * 100:+.2f}% (random {(c.get('random_mean') or 0) * 100:+.2f}%)"


def chain_ok(meta: dict | None, chain: str) -> tuple[bool, str]:
    """Whether a selector goes to work on ``chain`` without a pin: its ``chain_verdict``, and, where training compared it
    with the selector that chain traded then (``versus_deployed``), only if it made more on that chain's holdout rows.
    Each chain its own selector (Bryce, 2026-11-28): over 11-09..11-26 one model made −5.9 % a trade on Solana and
    +12.9 % on Robinhood Chain, and weekly refits halved the Solana loss but cut Robinhood Chain to +7.9 %
    (data/scratch/gap_20261127). A model saved before the comparison existed has no record and passes on it."""
    ok, why = chain_verdict(meta, chain)
    if not ok:
        return ok, why
    vs = (((meta or {}).get("chains") or {}).get(chain) or {}).get("vs") or {}
    if vs.get("wins") is False:
        return False, vs.get("why") or f"it made less on {chain}'s holdout than the selector that traded {chain}"
    return True, why


def versus_deployed(ds: DecisionSet, by_chain: dict, days: list, blind_models: dict | None = None) -> None:
    """Give each chain's holdout record (``by_chain[c]``, train/strategies.score_holdout_by_chain) a ``vs``: the selector
    that chain trades now (agent/selector_session.deployed), scored on the same days and that chain's rows the same way,
    and whether the new model made more there (``wins``: its flat-stake total above the incumbent's; a tie keeps the
    incumbent). ``chain_ok`` then puts a refit to work only on the chains where it wins; the others keep their selector.
    An incumbent fit on some of those days (a holdout is new to the refit, not always to an older model) is favoured by
    them, never the refit. No incumbent, or one that cannot be scored on these inputs (it could not trade them either):
    the refit wins by default."""
    from ..agent.selector_session import deployed
    from .decisions import day_ords
    from .strategies import score_holdout
    from datetime import date as _date
    ch = ds.chains()
    days = sorted(days)
    for c, h in by_chain.items():
        with transaction() as conn:
            r = deployed(conn, c)
        if r is None:
            h["vs"] = {"id": None, "wins": True, "why": f"no selector traded {c} when this one was trained"}
            continue
        sid = int(r["id"])
        inc_in_sample = False
        try:
            m = load_snapshot(sid)
            blind_m = (getattr(m, "blind", None) or {})
            through_s = str(getattr(m, "trained_through", "") or "")
            use_days = list(days)
            # Fair blind-vs-blind comparison: prefer the incumbent's holdout-blind refit when it ends strictly before
            # the comparison window; otherwise if full-fit overlaps the holdout, compare on post-training days when
            # available so an in-sample incumbent does not unfairly defeat an out-of-sample challenger.
            if blind_m.get("models", {}).get("strategies") and blind_m.get("fit_through") and _date.fromisoformat(str(blind_m["fit_through"])) < use_days[0]:
                st = blind_m["models"]
            else:
                st = getattr(m, "stack", None) or {}
                if through_s:
                    tr_d = _date.fromisoformat(through_s)
                    if tr_d >= use_days[0]:
                        # 1-day purge after incumbent's last training day so overlapping forward holds never leak.
                        oos_days = [d for d in use_days if d > tr_d + timedelta(days=1)]
                        if len(oos_days) >= 3:
                            use_days = oos_days
                        else:
                            inc_in_sample = True
            if not st.get("strategies") or any(col not in ds.cols for v in st["strategies"].values() for col in v["cols"]):
                raise ValueError("it has no strategy stack on these inputs")
            want = [d.toordinal() for d in use_days]              # the comparison days' rows of this chain only
            mask = (ch == c) & np.isin(day_ords(ds), want); have = set(int(o) for o in np.unique(day_ords(ds)[mask]))
            cmp_days = [d for d in use_days if d.toordinal() in have]
            inc = score_holdout(ds.subset(mask), st, cmp_days)
            if use_days != days and blind_models is not None:
                a = float(score_holdout(ds.subset(mask), blind_models, cmp_days).get("total") or 0.0)
            else:
                a = float(h.get("total") or 0.0)
        except Exception as e:
            h["vs"] = {"id": sid, "wins": True, "why": f"#{sid} could not be scored on these days ({e})"}
            continue
        b = float(inc.get("total") or 0.0)
        wins = True if inc_in_sample else (a > b)
        span = "..".join(inc.get("days") or h.get("days") or ["?", "?"])
        h["vs"] = {"id": sid, "trained_through": str(getattr(m, "trained_through", "") or ""), "n": int(inc.get("n") or 0), "mean": inc.get("mean"), "total": b,
                   "wins": wins, "incumbent_in_sample": inc_in_sample,
                   "why": f"{c} holdout {span}: {a:+.2f} against #{sid}'s {b:+.2f} (clipped flat stakes)"
                          + (" [incumbent in-sample; cannot veto OOS challenger]" if inc_in_sample else "")}
        log.info("versus the selector %s trades: %s — %s", c, h["vs"]["why"], "it wins there" if wins else f"#{sid} keeps {c}")


def deploy_decision(p: dict, rb: dict, *, min_days: int | None = None, p_val: float | None = None, alpha: float = 0.05) -> tuple[bool, str]:
    if (p.get("n") or 0) < 100:
        return False, f"too few backtest trades ({p.get('n') or 0})"
    if p.get("mean") is None or p["mean"] <= 0:
        return False, f"its backtest lost money ({(p.get('mean') or 0) * 100:+.2f}% per trade after costs)"
    if rb.get("mean") is not None and p["mean"] <= rb["mean"]:
        return False, "it did not beat random picks"
    if min_days is not None and int(p.get("active_days", p.get("days")) or 0) < min_days:
        return False, f"too few distinct trading days ({int(p.get('active_days', p.get('days')) or 0)} < {min_days})"
    pv = p.get("p_val") if p_val is None else p_val
    if pv is not None and pv > alpha:
        return False, f"its daily-clustered edge is not significant (p={pv:.3f} > {alpha:g})"
    return True, f"its backtest made {p['mean'] * 100:+.2f}% per trade after costs (random {(rb.get('mean') or 0) * 100:+.2f}%)"


@dataclass
class SelectorModel:
    gbm: HistGradientBoostingRegressor
    scaler: RobustScaler
    cols: list[str]
    threshold: float                            # the buy line: predicted net return
    horizon_min: int
    trained_through: str
    metrics: dict = field(default_factory=dict)
    sizing: list = field(default_factory=list)  # agent/sizing.py table from the backtest's out-of-sample trades
    stack: dict = field(default_factory=dict)   # train/strategies.final_models: strategies, veto, combination rule (empty: single ev model)
    # The same stack refit without its holdout days (the models the holdout is scored with): {"models", "fit_through",
    # "holdout_days"}. The fly's bootstrap distils these, so the week it calibrates its line and sizing on is one its
    # teacher never saw (train/fly_selector.deployed_teacher). Empty: no holdout, or saved before 2026-09-25.
    blind: dict = field(default_factory=dict)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Predicted net return over the hold."""
        from .strategies import predict_gbm
        return predict_gbm(self.gbm, self.scaler.transform(X))

    def decide(self, X: np.ndarray, cols: list[str], t_start: float, chain: str | None = None) -> dict:
        """Per row: the strategy that trades it, score, hold, line, sizing table, allowed or the filter's reason
        (train/strategies.decide); a model without a stack decides with its single ev model."""
        from . import strategies
        st = getattr(self, "stack", None) or {}
        if st.get("strategies"):
            return strategies.decide(st, X, cols, t_start, chain=chain)
        idx = [cols.index(c) for c in self.cols]; sc = self.score(np.atleast_2d(X)[:, idx]); n = len(sc)
        return {"strategy": np.full(n, "ev", dtype=object), "score": sc, "hold_s": np.full(n, self.horizon_min * 60.0), "threshold": np.full(n, self.threshold),
                "tables": [self.sizing] * n, "allow": np.ones(n, bool), "reason": np.full(n, "trade", dtype=object),
                "pclean": np.full(n, np.nan), "size_margin": np.full(n, np.nan)}

    def universe(self, X: np.ndarray, *, chain=None, fee_rate=None, farm_flag=None) -> np.ndarray:
        return in_universe(X, self.cols, chain=chain, fee_rate=fee_rate, farm_flag=farm_flag)


def fit(ds: DecisionSet, train: np.ndarray, seed: int = 0) -> SelectorModel:
    """Regression of the net return (pessimistic fill, paper costs, clipped to ±100 %) on in-universe training minutes."""
    uni = (in_universe(ds.X, ds.cols, chain=getattr(ds, "chain", None), fee_rate=getattr(ds, "fee_rate", None),
                       farm_flag=getattr(ds, "farm_flag", None))
           if "age_known" in ds.cols and "log_age_h" in ds.cols else np.ones(len(ds.y), bool))
    mask = np.asarray(train, bool) & uni
    if not mask.any():
        mask = np.asarray(train, bool)
    idx = np.flatnonzero(mask)
    scaler = RobustScaler.fit(ds.X[idx], seed=seed)
    gbm = HistGradientBoostingRegressor(**GBM_PARAMS, random_state=seed)
    gbm.fit(scaler.transform(ds.X[idx]), np.clip(ds.fwd_pess[idx], -1.0, 1.0))
    return SelectorModel(gbm=gbm, scaler=scaler, cols=list(ds.cols), threshold=MIN_EV, horizon_min=int(ds.horizon_s // 60), trained_through=str(max(ds.day[mask])))


def ic(ds: DecisionSet, scores: np.ndarray, rows: np.ndarray, seed: int = 0) -> float | None:
    """Information coefficient: rank correlation of the scores with the realised net returns on (a sample of) ``rows``."""
    idx = np.flatnonzero(rows)
    if len(idx) > IC_SAMPLE:
        idx = np.random.default_rng(seed).choice(idx, IC_SAMPLE, replace=False)
    return rank_corr(scores[idx], ds.fwd_pess[idx]) if len(idx) > 1 else None


@dataclass
class Fold:
    day: object
    model: SelectorModel
    test: np.ndarray       # [N] bool, the tradable rows of the test days
    scores: np.ndarray     # [N] float, predicted net return on the test rows (NaN elsewhere)
    ic: float | None


def fold(ds: DecisionSet, D, seed: int = 0, min_train: int = 50_000, min_test: int = 500) -> Fold | None:
    """One walk-forward step: fit on every day before the first test day minus one (one-day purge), score the test
    day(s) ``D`` (a date or a list of dates). None when either side is too small."""
    test_days = list(D) if isinstance(D, (list, tuple)) else [D]
    train = ds.day < (min(test_days) - timedelta(days=1)); tix = np.flatnonzero(np.isin(ds.day, test_days))
    if train.sum() < min_train or len(tix) < min_test:
        return None
    m = fit(ds, train, seed=seed)
    tix = tix[m.universe(
        ds.X[tix],
        chain=None if ds.chain is None else ds.chain[tix],
        fee_rate=None if ds.fee_rate is None else ds.fee_rate[tix],
        farm_flag=None if ds.farm_flag is None else ds.farm_flag[tix],
    )]
    test = np.zeros(len(ds.y), bool); test[tix] = True
    scores = np.full(len(ds.y), np.nan); scores[tix] = m.score(ds.X[tix]) if len(tix) else scores[tix]
    return Fold(day=test_days[0], model=m, test=test, scores=scores, ic=ic(ds, scores, test, seed))


def choose_line(ds: DecisionSet, scores: np.ndarray, rows: np.ndarray) -> tuple[float, list[dict]]:
    """The buy line with the most total net profit (fixed size, one position per token) on ``rows``."""
    from .strategies import clip_returns
    table = []
    for c in LINE_CANDIDATES:
        tr = taken_rows(ds, rows & (scores >= c)); r = clip_returns(ds.fwd_pess[tr]); r = r[np.isfinite(r)]
        table.append({"line": c, "trades": int(len(r)), "mean": float(r.mean()) if len(r) else None, "total": float(r.sum())})
    ok = [t for t in table if t["trades"] >= MIN_LINE_TRADES]
    return (max(ok, key=lambda t: t["total"])["line"] if ok else MIN_EV), table


def _pct(v, fmt: str = "+.2f") -> str:
    return f"{v*100:{fmt}}%" if v is not None else "-"


def walk_forward(ds: DecisionSet, warmup_days: int = WARMUP_DAYS, block_days: int = BLOCK_DAYS, stop: threading.Event | None = None) -> dict:
    """Out-of-sample scores for every day after ``warmup_days`` (refit every ``block_days``); the buy line chosen on the
    first half of those days, everything judged on the second half."""
    days = ds.days; scores = np.full(len(ds.y), np.nan); tested = np.zeros(len(ds.y), bool); ics: dict[str, float | None] = {}
    blocks = [days[k:k + block_days] for k in range(warmup_days, len(days), block_days)]
    for k, blk in enumerate(blocks):
        if stop is not None and stop.is_set():
            break
        prog.update("selector walk-forward", k, len(blocks), day=f"{blk[0]}..{blk[-1]}", force=True)
        fo = fold(ds, blk, seed=k)
        if fo is None:
            continue
        scores[fo.test] = fo.scores[fo.test]; tested |= fo.test
        for D in blk:
            ics[str(D)] = ic(ds, scores, fo.test & (ds.day == D), k)
    tdays = sorted(set(ds.day[tested].tolist()))
    if len(tdays) < 2:
        empty = summarize(np.array([])); empty.update(days_positive=0, days=0)
        return {"per_day": {}, "ic": ics, "line": MIN_EV, "lines": [], "pooled": empty, "random": summarize(np.array([])), "sizing": [], "bankroll": {}}
    sel_days, ev_days = tdays[: len(tdays) // 2], tdays[len(tdays) // 2:]
    sel_mask = tested & np.isin(ds.day, sel_days); ev_mask = tested & np.isin(ds.day, ev_days)
    line, lines = choose_line(ds, scores, sel_mask)
    log.info("buy line %s chosen on %s..%s (total net profit per candidate: %s)", _pct(line), sel_days[0], sel_days[-1],
             ", ".join(f"{t['line'] * 100:.2f}%: {t['total']:+.1f} ({t['trades']})" for t in lines))
    out = {"per_day": {}, "ic": ics, "line": line, "lines": lines, "selection_days": [str(sel_days[0]), str(sel_days[-1])],
           "evaluation_days": [str(ev_days[0]), str(ev_days[-1])]}
    from .strategies import clip_returns, score_trades
    clipped_rets = clip_returns(ds.fwd_pess).astype(np.float32)
    sel_set = set(sel_days)
    for D in tdays:
        td = tested & (ds.day == D); r = evaluate(ds, scores, td, line, returns=clipped_rets)["pooled"]
        rs = summarize(clip_returns(random_trades(ds, td, int((td & (scores >= line)).sum())))); half = "selection" if D in sel_set else "evaluation"
        out["per_day"][str(D)] = {**r, "ic": ics.get(str(D)), "line": line, "random_mean": rs["mean"], "half": half}
        log.info("selector %s [%s]: IC %s | predicted >= %s: n=%s mean %s median %s win %s PF %s | random %s", D, half,
                 f"{ics.get(str(D)):.3f}" if ics.get(str(D)) is not None else "-", _pct(line), r["n"], _pct(r["mean"]), _pct(r["median"]), _pct(r["win"], ".0f"),
                 f"{r['pf']:.2f}" if r["pf"] is not None else "-", _pct(rs["mean"]))
        record_event("info", "selector", f"walk-forward {D}", {"day": str(D), "ic": ics.get(str(D)), **r, "random_mean": rs["mean"], "half": half, "line": line})
    ev_rows = taken_rows(ds, ev_mask & (scores >= line))
    ev_clipped = clip_returns(ds.fwd_pess[ev_rows]); ev_clipped = ev_clipped[np.isfinite(ev_clipped)]
    ev_sc = score_trades(ds, ev_rows, clipped_rets, ev_days[0])
    pooled = summarize(ev_clipped); pooled["days_positive"] = sum(1 for D in ev_days if (out["per_day"][str(D)]["mean"] or 0) > 0); pooled["days"] = len(ev_days)
    pooled["active_days"] = ev_sc.days; pooled["t_stat"] = ev_sc.t_stat; pooled["p_val"] = ev_sc.p_val
    out["pooled"] = pooled
    out["random"] = summarize(clip_returns(random_trades(ds, ev_mask, int((ev_mask & (scores >= line)).sum()))))
    # position sizing from the out-of-sample trades at the chosen line: bands of margin over the line -> growth-optimal fraction
    rows = taken_rows(ds, tested & (scores >= line)); margins = scores[rows] - line; rets = clip_returns(ds.fwd_pess[rows])
    resq = np.expm1(ds.X[rows, ds.cols.index("log_liquidity_sol")].astype(np.float64)) / 2.0
    out["sizing"] = sizing.build_table(margins, rets)
    out["bankroll"] = {"sized": sizing.simulate_bankroll(ds.ts[rows], ds.horizon_s, margins, rets, out["sizing"], res_quote=resq),
                       "fixed": sizing.simulate_bankroll(ds.ts[rows], ds.horizon_s, margins, rets, None, res_quote=resq)}
    return out


def save(m: SelectorModel, run_id: str | None = None, chain: str | None = None) -> tuple[Path, int]:
    SELECTOR_DIR.mkdir(parents=True, exist_ok=True)
    c = chain or (m.metrics or {}).get("chain") or ((m.metrics or {}).get("data") or {}).get("chain")
    prefix = f"selector_{c}" if c and c != "sol" else "selector"
    path = SELECTOR_DIR / f"{prefix}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.skops"
    model_io.save_selector(m, path); sha = hashlib.sha256(path.read_bytes()).hexdigest()
    note = {"threshold": m.threshold, "horizon_min": m.horizon_min, "trained_through": m.trained_through, **m.metrics}
    if c is not None:
        note.setdefault("chain", c)
    with transaction() as conn:
        row = conn.execute("INSERT INTO brain_snapshots (run_id, path, sha256, kind, note) VALUES (%s,%s,%s,'selector',%s) RETURNING id",
                           (run_id, str(path), sha, json.dumps(note, default=str))).fetchone()
    return path, int(row["id"])


def latest_current(conn, chain: str | None = None) -> dict | None:
    """The newest deployable selector snapshot (current definitions, profitable backtest), or None. ``chain``: the newest
    trained for that chain that may go to work on it (``is_deployable(..., chain=chain)`` and ``chain_ok``), so each
    chain keeps its own independent selector until a refit on its own curve wins there."""
    for r in conn.execute("SELECT id, path, sha256, note FROM brain_snapshots WHERE kind = 'selector' ORDER BY id DESC").fetchall():
        try:
            meta = json.loads(r["note"] or "{}")
        except ValueError:
            continue
        if chain is None:
            ok = is_deployable(meta)
        else:
            ok = is_deployable(meta, chain=chain) and chain_ok(meta, chain)[0]
        if ok and Path(r["path"]).exists():
            return dict(r)
    return None


def load_snapshot(snapshot_id: int) -> SelectorModel | None:
    """One named selector snapshot, whatever has been deployed since (agent/selector_session.py's pin)."""
    with transaction() as conn:
        row = conn.execute("SELECT path, sha256 FROM brain_snapshots WHERE id = %s AND kind = 'selector'", (snapshot_id,)).fetchone()
    if not row or not Path(row["path"]).exists():
        return None
    if not row["sha256"]:
        raise model_io.UnsafeModel(f"selector snapshot #{snapshot_id} is missing sha256 in brain_snapshots")
    return model_io.load_selector(row["path"], expected_sha256=row["sha256"], allow_root=config.BRAIN_DIR)


def load_latest(chain: str | None = None) -> SelectorModel | None:
    with transaction() as conn:
        r = latest_current(conn, chain)
    if not r:
        return None
    if not r.get("sha256"):
        raise model_io.UnsafeModel(f"selector snapshot #{r['id']} is missing sha256 in brain_snapshots")
    return model_io.load_selector(r["path"], expected_sha256=r["sha256"], allow_root=config.BRAIN_DIR)


def _train_chain(chain: str, days: int | None = None, horizon_min: int = HOLD_MIN, stop_event: threading.Event | None = None) -> dict:
    """Train, judge, and save an independent strategy stack strictly on ``chain``'s own corpus and curve."""
    from . import strategies
    from .. import markets
    from ..ops.reset import reset_training_stats
    mk = markets.for_chain(chain)
    train_win = days if days is not None else mk.train_days()
    # When a chain uses a rolling training window (e.g. Solana SOL_TRAIN_DAYS=120), load enough prior history so SEL
    # starts with a full rolling window behind it instead of starving on a 21-day warmup; every walk-forward block and
    # the final deployed refit then train on the exact same trailing ``train_win`` days. Chains with train_win=None
    # (RH, ELY) load their full corpus and use the expanding walk-forward unchanged.
    load_days = (int(train_win) + strategies.ROLLING_WF_EVAL_DAYS + strategies.HOLDOUT_DAYS) if (train_win and int(train_win) > 0) else None
    reset_training_stats("selector", reason=f"selector training ({mk.chain})", chain=mk.chain)
    prog.set_stop_event(stop_event); prog.clear()
    prog.update(f"selector ({mk.chain}): building decision points", 0, 1, force=True)
    t0 = time.time(); ds = build(days=load_days, horizon_min=horizon_min, holds=strategies.HOLDS_MIN, tb_holds=strategies.TB_HOLDS, chain=mk.chain)
    if train_win and int(train_win) > 0:
        ds.train_window_days = int(train_win)
    pf_bar = mk.pf_min()
    if pf_bar is not None:
        ds.pf_min = pf_bar
    log.info("[%s] decision points: %d rows, %d days%s, universe mean %+.2f%% (%.0fs)", mk.chain, len(ds.y), len(ds.days),
             f" (rolling {int(train_win)}d window)" if (train_win and int(train_win) > 0) else "", ds.fwd_pess.mean() * 100, time.time() - t0)
    stack = strategies.fit_stack(ds, stop_event)
    for c in stack.components:
        log.info("[%s] component %-28s %s — %s", mk.chain, c["name"], "PASSED" if c["passed"] else "dropped", c["reason"])
        record_event("info", "selector", f"[{mk.chain}] component {c['name']}: {'passed' if c['passed'] else 'dropped'}", {**c, "chain": mk.chain})
    if stop_event is not None and stop_event.is_set():
        return {"chain": mk.chain, "stopped": True}
    prog.update(f"selector ({mk.chain}): fitting the deployable models on every day", 0, 1, force=True)
    models = strategies.final_models(ds, stack) if stack.fits else {"strategies": {}}
    # scored with models refit without the holdout: the deployed ones above have seen those days and would score themselves
    blind = strategies.final_models(ds, stack, exclude_days=stack.holdout_days) if stack.holdout_days else None
    holdout = strategies.score_holdout(ds, blind, stack.holdout_days) if blind is not None else {}
    by_chain = strategies.score_holdout_by_chain(ds, blind, stack.holdout_days) if blind is not None else {}
    if by_chain:                                         # each chain keeps its selector unless this one makes more there (chain_ok)
        versus_deployed(ds, by_chain, sorted(stack.holdout_days), blind_models=blind)
    if holdout.get("n"):
        log.info("[%s] holdout %s..%s (no fit ever saw these days): %d trades, %s winners, PF %s, %s per trade vs random %s",
                 mk.chain, holdout["days"][0], holdout["days"][1], holdout["n"],
                 f"{holdout['win'] * 100:.1f}%" if holdout.get("win") is not None else "-",
                 f"{holdout['pf']:.2f}" if holdout.get("pf") is not None else "-",
                 f"{holdout['mean'] * 100:+.2f}%" if holdout.get("mean") is not None else "-",
                 f"{(holdout.get('random_mean') or 0) * 100:+.2f}%")
    elif stack.holdout_days:
        log.info("[%s] holdout %s: the book took no trades there", mk.chain, holdout.get("days"))
    ev = (models["strategies"] or {}).get("ev") or next(iter((models["strategies"] or {}).values()), None)
    if ev is None:
        final = fit(ds, strategies.fit_keep(ds), seed=99)
    else:
        final = SelectorModel(gbm=ev["gbm"], scaler=ev["scaler"], cols=ev["cols"], threshold=ev["line"], horizon_min=ev["hold_min"], trained_through=str(ds.days[-1]),
                              sizing=ev["sizing"])
    final.stack = models
    if blind is not None and blind["strategies"]:          # kept, not thrown away: the fly's honest teacher for its calibration week
        hd = sorted(stack.holdout_days)
        final.blind = {"models": blind, "fit_through": str(hd[0] - timedelta(days=1)), "holdout_days": [str(hd[0]), str(hd[-1])]}
    costs_desc = "real fees (pool fee by market cap, Jupiter 10 bps, network fee) + impact" if mk.chain == "sol" else f"{mk.program_label} pool fee + routing/gas impact ({mk.unit})"
    final.metrics = {"chain": mk.chain, "walk_forward": {**stack.evaluation, "days": None}, "selection": stack.selection, "random_baseline": {"mean": stack.evaluation.get("random_mean")},
                     "components": stack.components, "strategies": {k: {x: v.get(x) for x in ("line", "hold_min", "thr", "high", "hours", "regimes", "sizing", "selection", "evaluation", "groups")}
                                                                    for k, v in models["strategies"].items()},
                     "groups": stack.groups, "combine": stack.combine, "veto": {k: v for k, v in (stack.veto or {}).items() if k not in ("p",)} or None,
                     "fallback": stack.fallback, "holdout": holdout, "chains": by_chain, "line": final.threshold, "costs": costs_desc,
                     "data": data_version(mk.chain), "deployable": stack.deployable, "deploy_reason": stack.reason, "sizing": final.sizing,
                     "model": {"kind": "stack", "min_age_h": MIN_AGE_H, "min_resq_sol": MIN_RESQ_SOL, "min_vol_15m_sol": MIN_VOL_15M_SOL},
                     "rows": int(len(ds.y)), "days": len(ds.days), "first_day": str(ds.days[0]), "last_day": str(ds.days[-1]),
                     "train_window_days": getattr(ds, "train_window_days", None), "pf_min": getattr(ds, "pf_min", None)}
    path, sid = save(final, chain=mk.chain)
    record_event("info", "selector", f"[{mk.chain}] selector saved (snapshot {sid})", {"chain": mk.chain, "path": str(path), "deployable": stack.deployable, "reason": stack.reason,
                                                                                      "fallback": stack.fallback, **stack.evaluation})
    prog.update(f"selector ({mk.chain}): saved", 1, 1, force=True, chain=mk.chain, snapshot_id=sid, deployable=stack.deployable, deploy_reason=stack.reason)
    log.info("[%s] selector saved: %s (snapshot %d) — %s: %s", mk.chain, path, sid, "put to work" if stack.deployable else "NOT put to work", stack.reason)
    return {"chain": mk.chain, "snapshot_id": sid, "deployable": stack.deployable, "deploy_reason": stack.reason, "line": final.threshold, "components": stack.components,
            "holdout": holdout, "chains": by_chain}


def main(days: int | None = None, horizon_min: int = HOLD_MIN, stop_event: threading.Event | None = None, chain: str | None = None) -> dict:
    """The strategy stack (train/strategies.py) fitted, judged and saved per chain; ``days``: None = the whole corpus.
    When ``chain`` is given, trains only that chain on its own curve. When ``chain`` is None, trains every enabled chain
    independently on its own curve (permanent multi-chain rule: chains are never pooled)."""
    if chain is not None:
        return _train_chain(chain, days=days, horizon_min=horizon_min, stop_event=stop_event)
    from .. import markets
    chains = [m.chain for m in markets.enabled()]
    if len(chains) == 1:
        return _train_chain(chains[0], days=days, horizon_min=horizon_min, stop_event=stop_event)
    out: dict[str, dict] = {}
    for c in chains:
        if stop_event is not None and stop_event.is_set():
            return {"stopped": True, "chains": out}
        try:
            res = _train_chain(c, days=days, horizon_min=horizon_min, stop_event=stop_event)
        except (RuntimeError, ValueError) as e:
            if c == "sol":
                raise
            log.warning("[%s] selector skipped (young/incomplete corpus): %s", c, e)
            record_event("warning", "selector", f"[{c}] selector skipped: {e}", {"chain": c, "reason": str(e)})
            out[c] = {"chain": c, "deployable": False, "skipped": True, "reason": str(e)}
            continue
        out[c] = res
        if res.get("stopped"):
            return {"stopped": True, "chains": out}
    lead = out.get("sol") or next(iter(out.values()))
    return {**lead, "chains": out}


def main_single(days: int | None = None, horizon_min: int = HOLD_MIN, stop_event: threading.Event | None = None, chain: str = "sol") -> dict:
    """The single-strategy selector (before 2026-09-15); kept for comparison runs. ``days``: None = the whole corpus."""
    from ..ops.reset import reset_training_stats
    reset_training_stats("selector", reason=f"selector training ({chain})", chain=chain)
    prog.set_stop_event(stop_event); prog.clear()
    prog.update(f"selector ({chain}): building decision points", 0, 1, force=True)
    t0 = time.time(); ds = build(days=days, horizon_min=horizon_min, chain=chain)
    prog.update("selector: decision points ready", 1, 1, force=True, rows=int(len(ds.y)), tokens=int(len(set(ds.mint.tolist()))), days=len(ds.days),
                universe_mean=float(ds.fwd_pess.mean()))
    log.info("[%s] decision points: %d rows, %d days, universe mean %+.2f%% (%.0fs)", chain, len(ds.y), len(ds.days), ds.fwd_pess.mean() * 100, time.time() - t0)
    wf = walk_forward(ds, stop=stop_event)
    p = wf["pooled"]; rb = wf["random"]
    log.info("[%s] selector walk-forward, evaluation half at line %s: n=%s mean %s median %s win %s PF %s days positive %s/%s | random %s", chain, _pct(wf["line"]), p["n"],
             _pct(p["mean"]), _pct(p["median"]), _pct(p["win"], ".0f"), f"{p['pf']:.2f}" if p["pf"] else "-", p["days_positive"], p["days"], _pct(rb["mean"]))
    prog.update("selector: walk-forward done", 1, 1, force=True, walk_forward=p, random_baseline=rb, line=wf["line"])
    if stop_event is not None and stop_event.is_set():
        return wf
    prog.update("selector: fitting the deployable model on every day", 0, 1, force=True)
    deployable, why = deploy_decision({"n": p["n"], "mean": p["mean"], "days": p.get("active_days", p.get("days")), "p_val": p.get("p_val")}, rb)
    final = fit(ds, np.ones(len(ds.y), bool), seed=99); final.threshold = wf["line"]; final.sizing = wf["sizing"]
    bk = wf["bankroll"]
    if bk:
        log.info("bankroll replay of the backtest trades: sized %.2fx (worst drawdown %.0f%%) vs fixed %g SOL %.2fx (worst drawdown %.0f%%)",
                 bk["sized"]["multiple"] or 0, bk["sized"]["max_drawdown"] * 100, config.MAX_POSITION_SOL, bk["fixed"]["multiple"] or 0, bk["fixed"]["max_drawdown"] * 100)
    final.metrics = {"chain": chain, "walk_forward": p, "random_baseline": rb, "line": wf["line"], "lines": wf["lines"], "selection_days": wf.get("selection_days"),
                     "evaluation_days": wf.get("evaluation_days"), "costs": "real fees (pool fee by market cap, Jupiter 10 bps, network fee) + impact", "data": data_version(chain), "deployable": deployable, "deploy_reason": why,
                     "sizing": wf["sizing"], "bankroll": bk, "model": {"kind": "ev", "line": wf["line"], "min_age_h": MIN_AGE_H,
                                                                               "min_resq_sol": MIN_RESQ_SOL, "min_vol_15m_sol": MIN_VOL_15M_SOL},
                     "ic_by_day": wf["ic"], "rows": int(len(ds.y)), "days": len(ds.days), "first_day": str(ds.days[0]), "last_day": str(ds.days[-1])}
    path, sid = save(final, chain=chain)
    record_event("info", "selector", f"[{chain}] selector saved (snapshot {sid})", {"chain": chain, "path": str(path), "line": final.threshold, "deployable": deployable, "reason": why, **p})
    prog.update("selector: saved", 1, 1, force=True, chain=chain, snapshot_id=sid, path=str(path), line=final.threshold, deployable=deployable, deploy_reason=why)
    log.info("[%s] selector saved: %s (snapshot %d, line %s) — %s: %s", chain, path, sid, _pct(final.threshold), "put to work" if deployable else "NOT put to work", why)
    return {**wf, "chain": chain, "snapshot_id": sid, "deployable": deployable, "deploy_reason": why}
