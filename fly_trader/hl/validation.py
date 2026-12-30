"""Perp-native econometric validation, multiple-testing controls, and double-friction Hyperliquid replay harness.

Zero memecoin or Kalshi binary gates: built specifically for continuous symmetric perpetual futures with hourly
funding settlements, dynamic ``userFees``, square-root impact ``η σ (Q/V)^β``, and 1–2 block latency lag.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from . import DATA_VERSION, GATE_FINGERPRINT


# ---------------------------------------------------------------- Effective Trial Count (N_eff)
def effective_trial_count(returns_matrix: np.ndarray) -> float:
    """Eigenvalue-entropy effective rank ``N_eff ∈ [1, N]`` across ``(T, N)`` correlated strategy trials."""
    R = np.asarray(returns_matrix, dtype=np.float64)
    if R.ndim == 1:
        return 1.0
    if R.shape[1] <= 1 or R.shape[0] < 3:
        return float(max(1, R.shape[1]))
    R = np.nan_to_num(R, nan=0.0)
    stds = R.std(axis=0)
    keep = stds > 1e-12
    if keep.sum() <= 1:
        return 1.0
    Z = (R[:, keep] - R[:, keep].mean(axis=0)) / stds[keep]
    corr = (Z.T @ Z) / float(len(Z))
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    eig = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    s = float(eig.sum())
    if s <= 1e-12:
        return 1.0
    p = eig / s
    p = p[p > 1e-15]
    return float(max(1.0, math.exp(-float(np.sum(p * np.log(p))))))


# ---------------------------------------------------------------- Purged & Embargoed CPCV
def purged_cpcv_splits(
    ts_s: np.ndarray,
    label_end_s: np.ndarray,
    *,
    n_groups: int = 6,
    n_test_groups: int = 2,
    embargo_s: float = 0.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate Combinatorial Purged Cross-Validation ``(train_idx, test_idx)`` splits with label purging + embargo."""
    n = len(ts_s)
    if n < n_groups * 2:
        return []
    t0 = np.asarray(ts_s, dtype=np.float64)
    te = np.asarray(label_end_s, dtype=np.float64)
    groups = np.array_split(np.arange(n), n_groups)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for combo in itertools.combinations(range(n_groups), n_test_groups):
        test_mask = np.zeros(n, dtype=bool)
        for g in combo:
            test_mask[groups[g]] = True
        train_mask = ~test_mask
        # Purge every train observation whose [t0, te] interval overlaps any test group's [min_t, max_t + embargo]
        for g in combo:
            idx_g = groups[g]
            if len(idx_g) == 0:
                continue
            g_lo = float(np.min(t0[idx_g]))
            g_hi = float(np.max(te[idx_g])) + float(embargo_s)
            overlap = (t0 <= g_hi) & (te >= g_lo)
            train_mask &= ~overlap
        tr = np.flatnonzero(train_mask)
        va = np.flatnonzero(test_mask)
        if len(tr) > 0 and len(va) > 0:
            splits.append((tr, va))
    return splits


# ---------------------------------------------------------------- PSR, DSR, PBO (Bailey & López de Prado)
def _skew_kurt(x: np.ndarray) -> tuple[float, float]:
    n = len(x)
    if n < 4:
        return 0.0, 3.0
    mu = float(np.mean(x))
    d = x - mu
    s2 = float(np.mean(d * d))
    if s2 <= 1e-18:
        return 0.0, 3.0
    skew = float(np.mean(d ** 3) / (s2 ** 1.5))
    kurt = float(np.mean(d ** 4) / (s2 ** 2))
    return skew, max(1.0, kurt)


def psr_dsr(returns: np.ndarray, *, sr_benchmark: float = 0.0, n_eff: float = 1.0, periods_per_year: float = 365.0) -> dict:
    """Skew/kurtosis-adjusted Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR)."""
    x = np.asarray(returns, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"sharpe_ann": 0.0, "sharpe_per": 0.0, "psr": 0.0, "dsr": 0.0, "skew": 0.0, "kurt": 3.0}
    sd = float(np.std(x, ddof=1))
    if sd <= 1e-12:
        return {"sharpe_ann": 0.0, "sharpe_per": 0.0, "psr": 0.0, "dsr": 0.0, "skew": 0.0, "kurt": 3.0}
    sr = float(np.mean(x)) / sd
    skew, kurt = _skew_kurt(x)
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr)
    denom = math.sqrt(max(denom_sq, 1e-6))
    psr = float(norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))

    # Expected maximum SR across N_eff independent standard-normal trials (Euler-Mascheroni approximation)
    # Clamped >= 0 so sr_star >= sr_benchmark and DSR <= PSR for ALL n_eff >= 1.0 (incl. small n_eff in (1, 1.6)).
    ne = max(1.0, float(n_eff))
    if ne <= 1.0001:
        sr_star = sr_benchmark
    else:
        emc = 0.5772156649015329
        em_term = max(
            0.0,
            (1.0 - emc) * float(norm.ppf(1.0 - 1.0 / ne)) + emc * float(norm.ppf(1.0 - 1.0 / (ne * math.e))),
        )
        sr_star = sr_benchmark + (1.0 / math.sqrt(max(n - 1, 1))) * em_term
    dsr = float(norm.cdf((sr - sr_star) * math.sqrt(n - 1) / denom))
    return {
        "sharpe_ann": float(sr * math.sqrt(periods_per_year)),
        "sharpe_per": float(sr),
        "psr": psr,
        "dsr": dsr,
        "sr_star_per": float(sr_star),
        "skew": float(skew),
        "kurt": float(kurt),
    }


def compute_pbo(is_scores: np.ndarray, oos_scores: np.ndarray) -> dict:
    """CSCV Probability of Backtest Overfitting from ``(n_splits, n_trials)`` IS & OOS performance matrices."""
    IS = np.asarray(is_scores, dtype=np.float64)
    OOS = np.asarray(oos_scores, dtype=np.float64)
    if IS.ndim != 2 or OOS.shape != IS.shape or IS.shape[0] < 2 or IS.shape[1] < 2:
        return {"pbo": 0.5, "logits": [], "median_rank": 0.5}
    logits = []
    ranks = []
    m = IS.shape[1]
    for s in range(IS.shape[0]):
        best_j = int(np.argmax(IS[s]))
        oos_row = OOS[s]
        rank = (float(np.sum(oos_row < oos_row[best_j])) + 0.5 * float(np.sum(oos_row == oos_row[best_j]))) / m
        rank_c = float(np.clip(rank, 1.0 / (m + 1.0), m / (m + 1.0)))
        ranks.append(rank_c)
        logits.append(math.log(rank_c / (1.0 - rank_c)))
    pbo = float(np.mean(np.asarray(logits) <= 0.0))
    return {"pbo": pbo, "logits": logits, "median_rank": float(np.median(ranks))}


def cpcv_pbo_from_returns(
    returns_matrix: np.ndarray,
    *,
    n_groups: int = 6,
    n_test_groups: int = 2,
    embargo_days: float = 2.0,
    label_horizon_days: float = 2.0,
    periods_per_year: float = 365.0,
    min_days: int = 30,
    default_pbo: float = 0.5,
) -> dict:
    """Compute CSCV/CPCV Probability of Backtest Overfitting directly from a ``(T_days, M_trials)`` daily returns matrix."""
    R = np.asarray(returns_matrix, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] < int(min_days) or R.shape[1] < 2:
        return {"pbo": float(default_pbo), "logits": [], "median_rank": 0.5, "n_splits": 0}
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    n_days, n_cols = R.shape
    t_idx = np.arange(n_days, dtype=np.float64)
    splits = purged_cpcv_splits(
        t_idx,
        t_idx + float(label_horizon_days),
        n_groups=int(n_groups),
        n_test_groups=int(n_test_groups),
        embargo_s=float(embargo_days),
    )
    if not splits:
        return {"pbo": float(default_pbo), "logits": [], "median_rank": 0.5, "n_splits": 0}
    ann = math.sqrt(float(periods_per_year))
    is_m = np.zeros((len(splits), n_cols), dtype=np.float64)
    oos_m = np.zeros((len(splits), n_cols), dtype=np.float64)
    for si, (tr, va) in enumerate(splits):
        xt = R[tr]
        xv = R[va]
        is_m[si] = (xt.mean(axis=0) / np.maximum(xt.std(axis=0), 1e-9)) * ann
        oos_m[si] = (xv.mean(axis=0) / np.maximum(xv.std(axis=0), 1e-9)) * ann
    res = compute_pbo(is_m, oos_m)
    return {**res, "n_splits": len(splits)}


def cagr_calmar(
    equity_curve: list[float] | np.ndarray,
    n_days: int,
    max_dd_pct: float,
    *,
    capital_usd: float | None = None,
    dd_floor_pct: float = 2.0,
) -> float:
    """Canonical annualized CAGR-based Calmar ratio: ``CAGR(%) / max(max_dd_pct, dd_floor_pct)``."""
    if n_days <= 0 or len(equity_curve) == 0:
        return 0.0
    start_eq = float(capital_usd if capital_usd is not None else equity_curve[0])
    end_eq = float(equity_curve[-1])
    if not (math.isfinite(start_eq) and start_eq > 0.0 and math.isfinite(end_eq)):
        return 0.0
    dd_val = float(max_dd_pct) if math.isfinite(float(max_dd_pct)) else 0.0
    dd_denom = max(dd_val, float(dd_floor_pct))
    if dd_denom <= 0.0:
        return 0.0
    if end_eq <= 0.0:
        cagr_pct = -100.0
    else:
        cagr_pct = ((end_eq / start_eq) ** (365.0 / float(max(int(n_days), 1))) - 1.0) * 100.0
    if not math.isfinite(cagr_pct):
        return 0.0
    return float(cagr_pct / dd_denom)


def solve_cvar99_weight(
    w_existing: np.ndarray,
    asset_idx: int,
    side: int,
    w_cand: float,
    cov_bar: np.ndarray,
    *,
    bars_per_day: float = 1.0,
    cvar_99_limit: float = 0.05,
    z_99: float = 2.665,
) -> float:
    """Solve exact quadratic ``CVaR99(w_existing + alpha * side * e_j) <= cvar_99_limit`` for ``alpha in [0, w_cand]``.

    Returns the largest feasible unsigned incremental weight ``alpha in [0, w_cand]`` that keeps post-trade
    portfolio daily CVaR99 ``<= cvar_99_limit``. Rejects (returns ``0.0``) whenever existing portfolio CVaR99 is
    already at or above ``cvar_99_limit`` and adding in direction ``side`` does not reduce CVaR99 below the limit.
    """
    if not (
        math.isfinite(w_cand) and w_cand > 0.0
        and math.isfinite(bars_per_day) and bars_per_day > 0.0
        and math.isfinite(cvar_99_limit) and cvar_99_limit > 0.0
        and math.isfinite(z_99) and z_99 > 0.0
    ):
        return 0.0
    s = 1.0 if int(side) > 0 else (-1.0 if int(side) < 0 else 0.0)
    if s == 0.0:
        return 0.0
    w0 = np.nan_to_num(np.asarray(w_existing, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(w0)
    j = int(asset_idx)
    if j < 0 or j >= n:
        return 0.0
    S_raw = np.nan_to_num(np.asarray(cov_bar, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if S_raw.shape != (n, n):
        return float(w_cand)
    S_d = 0.5 * (S_raw + S_raw.T) * max(float(bars_per_day), 1e-6)
    limit_var = (float(cvar_99_limit) / float(z_99)) ** 2

    Sw0 = S_d @ w0
    c = max(0.0, float(w0 @ Sw0))
    b = float(s * Sw0[j])
    a = max(0.0, float(S_d[j, j]))

    var_full = a * (w_cand ** 2) + 2.0 * b * w_cand + c
    if var_full <= limit_var * (1.0 + 1e-12):
        return float(w_cand)

    if c >= limit_var:
        # Portfolio already at/above CVaR limit: reject unless hedge reduces CVaR into feasible region [alpha_1, alpha_2]
        if b >= 0.0 or a <= 1e-18:
            return 0.0
        disc = b * b - a * (c - limit_var)
        if disc < 0.0:
            return 0.0
        sq = math.sqrt(disc)
        alpha_lo = (-b - sq) / a
        alpha_hi = (-b + sq) / a
        if w_cand < alpha_lo - 1e-12 or alpha_hi <= 0.0:
            return 0.0
        alpha = max(0.0, min(float(w_cand), alpha_hi))
    else:
        rem = limit_var - c
        if a > 1e-18:
            disc = max(0.0, b * b + a * rem)
            sq = math.sqrt(disc)
            alpha_max = (rem / (b + sq)) if b >= 0.0 else ((-b + sq) / a)
            alpha = max(0.0, min(float(w_cand), alpha_max))
        elif b > 1e-18:
            alpha = max(0.0, min(float(w_cand), rem / (2.0 * b)))
        else:
            alpha = float(w_cand)

    var_after = a * (alpha ** 2) + 2.0 * b * alpha + c
    if var_after > limit_var * (1.0 + 1e-9):
        return 0.0
    return float(alpha)


# ---------------------------------------------------------------- Newey-West HAC, Bootstrap, SPA, RW, MCS, DM
def newey_west_tstat(x: np.ndarray, max_lag: int | None = None) -> tuple[float, float]:
    """Newey-West (1987) HAC t-statistic and two-sided normal p-value for H0: E[x] = 0."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return 0.0, 1.0
    mu = float(np.mean(arr))
    u = arr - mu
    L = int(max_lag) if max_lag is not None else max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    L = min(L, n - 1)
    s = float(np.dot(u, u)) / n
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gam = float(np.dot(u[lag:], u[:-lag])) / n
        s += 2.0 * w * gam
    se = math.sqrt(max(s / n, 1e-18))
    t = mu / se
    p = float(2.0 * (1.0 - norm.cdf(abs(t))))
    return float(t), p


def stationary_bootstrap_ci(
    x: np.ndarray,
    *,
    block_len: float | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Politis-Romano (1994) stationary bootstrap CI for the mean: returns ``(mean, ci_lo, ci_hi)``."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        m = float(np.mean(arr)) if n else 0.0
        return m, m, m
    b_len = float(block_len) if block_len is not None else max(2.0, min(20.0, n ** (1.0 / 3.0)))
    p_geom = 1.0 / max(b_len, 1.0)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        idx[0] = rng.integers(0, n)
        jumps = rng.random(n - 1) < p_geom
        rand_idx = rng.integers(0, n, size=n - 1)
        for i in range(1, n):
            idx[i] = rand_idx[i - 1] if jumps[i - 1] else (idx[i - 1] + 1) % n
        means[b] = float(np.mean(arr[idx]))
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return float(np.mean(arr)), lo, hi


def _stationary_indices(n: int, n_boot: int, block_len: float, rng: np.random.Generator) -> np.ndarray:
    p_geom = 1.0 / max(block_len, 1.0)
    out = np.empty((n_boot, n), dtype=np.int64)
    out[:, 0] = rng.integers(0, n, size=n_boot)
    for i in range(1, n):
        jump = rng.random(n_boot) < p_geom
        out[:, i] = np.where(jump, rng.integers(0, n, size=n_boot), (out[:, i - 1] + 1) % n)
    return out


def _newey_west_se_matrix(R: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Columnwise Newey-West (1987) HAC standard error of the sample mean (shape ``(k,)``)."""
    n, k = R.shape
    if n < 5:
        return np.maximum(R.std(axis=0, ddof=1) / math.sqrt(max(n, 1)), 1e-12)
    mu = R.mean(axis=0, keepdims=True)
    u = R - mu
    L = int(max_lag) if max_lag is not None else max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    L = min(L, n - 1)
    omega = (u * u).sum(axis=0) / n
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gam = (u[lag:] * u[:-lag]).sum(axis=0) / n
        omega += 2.0 * w * gam
    return np.sqrt(np.maximum(omega / n, 1e-18))


def hansen_spa_pvalue(returns_matrix: np.ndarray, *, n_boot: int = 500, seed: int = 42, max_lag: int | None = None) -> float:
    """Hansen (2005) Superior Predictive Ability consistent p-value with Newey-West HAC SEs."""
    R = np.asarray(returns_matrix, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    n, k = R.shape
    if n < 5 or k == 0:
        return 1.0
    mu = R.mean(axis=0)
    se = np.maximum(_newey_west_se_matrix(R, max_lag=max_lag), 1e-12)
    t_obs = float(np.max(mu / se))
    if t_obs <= 0:
        return 1.0
    # Hansen's consistent recentering threshold using HAC SE
    thresh = -se * math.sqrt(2.0 * math.log(max(math.log(max(n, 3)), 1.01)))
    center = np.where(mu >= thresh, mu, 0.0)
    b_len = max(2.0, min(20.0, n ** (1.0 / 3.0)))
    idx = _stationary_indices(n, n_boot, b_len, np.random.default_rng(seed))
    boot_means = R[idx].mean(axis=1) - center[None, :]
    t_boot = np.max(boot_means / se[None, :], axis=1)
    return float(np.mean(t_boot >= t_obs))


def romano_wolf_stepdown(returns_matrix: np.ndarray, *, alpha: float = 0.05, n_boot: int = 500, seed: int = 42, max_lag: int | None = None) -> list[int]:
    """Romano-Wolf (2005) stepdown multiple-testing survivors with Newey-West HAC SEs."""
    R = np.asarray(returns_matrix, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    n, k = R.shape
    if n < 5 or k == 0:
        return []
    mu = R.mean(axis=0)
    se = np.maximum(_newey_west_se_matrix(R, max_lag=max_lag), 1e-12)
    t_stats = mu / se
    b_len = max(2.0, min(20.0, n ** (1.0 / 3.0)))
    idx = _stationary_indices(n, n_boot, b_len, np.random.default_rng(seed))
    centered = R - mu[None, :]
    t_boot = centered[idx].mean(axis=1) / se[None, :]
    remaining = list(range(k))
    rejected: list[int] = []
    while remaining:
        max_b = np.max(t_boot[:, remaining], axis=1)
        crit = float(np.quantile(max_b, 1.0 - alpha))
        newly = [j for j in remaining if t_stats[j] > crit]
        if not newly:
            break
        rejected.extend(newly)
        remaining = [j for j in remaining if j not in newly]
    return sorted(rejected)


def model_confidence_set(returns_matrix: np.ndarray, *, alpha: float = 0.10, n_boot: int = 400, seed: int = 42, max_lag: int | None = None) -> list[int]:
    """Hansen-Lunde-Nason (2011) Model Confidence Set with Newey-West HAC SEs."""
    R = np.asarray(returns_matrix, dtype=np.float64)
    if R.ndim == 1:
        return [0]
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    n, k = R.shape
    if n < 5 or k <= 1:
        return list(range(k))
    b_len = max(2.0, min(20.0, n ** (1.0 / 3.0)))
    idx = _stationary_indices(n, n_boot, b_len, np.random.default_rng(seed))
    surv = list(range(k))
    while len(surv) > 1:
        sub = R[:, surv]
        avg_all = sub.mean(axis=1, keepdims=True)
        d = sub - avg_all  # positive = beats peer mean
        mu = d.mean(axis=0)
        se = np.maximum(_newey_west_se_matrix(d, max_lag=max_lag), 1e-12)
        t_i = mu / se
        worst_pos = int(np.argmin(t_i))
        t_max = float(np.max(np.abs(t_i)))
        d_c = d - mu[None, :]
        t_boot = np.max(np.abs(d_c[idx].mean(axis=1) / se[None, :]), axis=1)
        p_val = float(np.mean(t_boot >= t_max))
        if p_val < alpha:
            surv.pop(worst_pos)
        else:
            break
    return surv


# ---------------------------------------------------------------- Exact Hyperliquid Double-Friction Replay
@dataclass
class ReplayResult:
    equity_curve: list[float]
    daily_returns: list[float]
    n_trades: int
    n_days: int
    mean_bps: float
    net_pnl_usd: float
    fee_usd: float
    funding_usd: float
    impact_usd: float
    is_bps: float
    sharpe: float
    sortino: float
    calmar: float
    max_dd_pct: float
    cvar_99_pct: float
    capacity_curve: list[dict] = field(default_factory=list)


def replay_portfolio(
    close_df,
    vol_df,
    funding_df,
    weights_df,
    *,
    capital_usd: float = 1000.0,
    maker_fee: float = 0.00015,
    taker_fee: float = 0.00045,
    half_spread_bps: float = 1.0,
    adv_sel_bps: float = 1.5,
    eta: float = 0.35,
    beta: float = 0.50,
    latency_bars: int = 1,
    friction_mult: float = 1.0,
    funding_interval_s: int = 3600,
    use_maker: bool = False,
    maint_margin_rate: float = 0.05,
) -> ReplayResult:
    """Replay target portfolio weights with drifting notionals, bar-level DD, margin liquidation & exact funding.

    ``weights_df`` indexed by UTC timestamp holds target signed notional fraction per asset (e.g. ``+0.15`` = +15% NAV).
    Execution occurs ``latency_bars`` bars AFTER the signal timestamp (never filling on the signal close!).
    When ``use_maker=True``, ``adv_sel_bps`` models passive winner's-curse adverse selection (never zero-cost fills).
    """
    assets = list(close_df.columns)
    idx = close_df.index
    n_t = len(idx)
    if n_t < 3 or not assets:
        return ReplayResult([capital_usd], [], 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    px = close_df.to_numpy(dtype=np.float64)
    vol = np.nan_to_num(vol_df.reindex(index=idx, columns=assets).to_numpy(dtype=np.float64), nan=1e6, posinf=1e9, neginf=0.0)
    fr = np.nan_to_num(funding_df.reindex(index=idx, columns=assets).to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    wt = np.nan_to_num(weights_df.reindex(index=idx, columns=assets).to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    lag = max(1, int(latency_bars))
    wt_exec = np.zeros_like(wt)
    if lag < n_t:
        wt_exec[lag:] = wt[:-lag]

    rets = np.zeros_like(px)
    rets[1:] = np.where((px[:-1] > 0) & np.isfinite(px[:-1]) & np.isfinite(px[1:]), (px[1:] - px[:-1]) / np.maximum(px[:-1], 1e-12), 0.0)
    import pandas as _pd
    sig_raw = _pd.DataFrame(rets).rolling(48, min_periods=12).std(ddof=0).shift(1).to_numpy(dtype=np.float64)
    sigma = np.where(np.isfinite(sig_raw) & (sig_raw > 1e-6), sig_raw, 0.002)
    sigma[:12, :] = 0.002

    fee_rate = (maker_fee if use_maker else taker_fee) * friction_mult
    spread_rate = ((adv_sel_bps if use_maker else half_spread_bps) * 1e-4) * friction_mult
    ts_s = np.array([t.timestamp() for t in idx], dtype=np.float64)
    days = [t.date() for t in idx]

    # Track signed dollar notionals so holdings naturally drift with asset returns between rebalances
    cur_ntl = np.zeros(len(assets), dtype=np.float64)
    has_pos = False
    liquidated = False
    eq = float(capital_usd)
    bar_eq = [eq]
    fee_tot = fund_tot = imp_tot = turnover_usd = 0.0
    n_trades = 0
    is_bps_samples: list[float] = []
    daily_pnl: dict[object, float] = {}
    hrs_arr = np.maximum(0, np.minimum(24, (ts_s[1:] // funding_interval_s).astype(np.int64) - (ts_s[:-1] // funding_interval_s).astype(np.int64)))

    for i in range(1, n_t):
        d = days[i]
        dp = 0.0
        if has_pos and not liquidated:
            # 1. Existing position mark-to-market & natural notional drift over bar i-1 -> i
            asset_pnl = cur_ntl * rets[i]
            dp += float(np.sum(asset_pnl))
            cur_ntl = cur_ntl + asset_pnl
            # 2. Exact UTC funding hours crossed on left-labeled bar [ts[i-1], ts[i])
            hc = int(hrs_arr[i - 1])
            if hc > 0:
                fc = -float(np.dot(cur_ntl, fr[i - 1])) * hc
                dp += fc
                fund_tot += fc
            # 3. Maintenance margin liquidation check on post-MtM bar equity
            eq_post = eq + dp
            gross_ntl = float(np.sum(np.abs(cur_ntl)))
            if eq_post <= 0.0 or (maint_margin_rate > 0 and gross_ntl * maint_margin_rate >= eq_post):
                liq_cost = gross_ntl * (fee_rate + spread_rate)
                dp -= liq_cost
                fee_tot += gross_ntl * fee_rate
                imp_tot += gross_ntl * spread_rate
                turnover_usd += gross_ntl
                cur_ntl[:] = 0.0
                has_pos = False
                liquidated = True
                n_trades += 1
        # 4. Rebalance drifted notionals toward delayed target weights
        if not liquidated:
            eq_mid = max(0.0, eq + dp)
            tgt_ntl = wt_exec[i] * eq_mid
            d_ntl = tgt_ntl - cur_ntl
            if np.any(np.abs(d_ntl) > 1e-6):
                for j in np.flatnonzero(np.abs(d_ntl) > 1e-6):
                    q_usd = abs(d_ntl[j])
                    if q_usd < 10.0 and abs(tgt_ntl[j]) >= 1e-6:
                        continue
                    if q_usd < 1e-6:
                        continue
                    v_bar = max(vol[i, j], q_usd * 0.1, 1.0)
                    imp_rate = eta * sigma[i, j] * ((q_usd / v_bar) ** beta) * friction_mult
                    f_usd = q_usd * fee_rate
                    s_usd = q_usd * spread_rate
                    i_usd = q_usd * imp_rate
                    tot_c = f_usd + s_usd + i_usd
                    dp -= tot_c
                    fee_tot += f_usd
                    imp_tot += s_usd + i_usd
                    turnover_usd += q_usd
                    is_bps_samples.append((tot_c / q_usd) * 1e4)
                    n_trades += 1
                    cur_ntl[j] = tgt_ntl[j]
                has_pos = bool(np.any(np.abs(cur_ntl) > 1e-6))
        eq = max(0.0, eq + dp)
        bar_eq.append(eq)
        daily_pnl[d] = daily_pnl.get(d, 0.0) + dp

    d_keys = sorted(daily_pnl)
    eq_curve = [float(capital_usd)]
    d_rets: list[float] = []
    for d in d_keys:
        prev_eq = eq_curve[-1]
        d_rets.append(daily_pnl[d] / max(prev_eq, 1.0))
        eq_curve.append(max(0.0, prev_eq + daily_pnl[d]))
    r_arr = np.asarray(d_rets, dtype=np.float64)
    mu = float(r_arr.mean()) if len(r_arr) else 0.0
    sd = float(r_arr.std(ddof=1)) if len(r_arr) > 1 else 0.0
    dn = r_arr[r_arr < 0]
    dn_sd = float(np.sqrt(np.mean(dn * dn))) if len(dn) else 0.0
    sharpe = (mu / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    sortino = (mu / dn_sd) * math.sqrt(365.0) if dn_sd > 1e-12 else (sharpe if mu > 0 else 0.0)
    # Bar-level peak-to-trough drawdown (captures intra-day spikes and liquidations)
    ec_bar = np.asarray(bar_eq, dtype=np.float64)
    pk_bar = np.maximum.accumulate(ec_bar)
    max_dd = float(np.max((pk_bar - ec_bar) / np.maximum(pk_bar, capital_usd))) * 100.0
    calmar = cagr_calmar(eq_curve, len(d_rets), max_dd, capital_usd=capital_usd, dd_floor_pct=2.0)
    q99 = float(np.quantile(r_arr, 0.01)) if len(r_arr) >= 5 else float(np.min(r_arr)) if len(r_arr) else 0.0
    tail = r_arr[r_arr <= q99]
    cvar99 = float(-np.mean(tail) * 100.0) if len(tail) else 0.0
    mean_bps = float(((eq_curve[-1] - capital_usd) / max(turnover_usd, 1.0)) * 1e4) if (n_trades and turnover_usd > 0) else 0.0
    is_bps = float(np.mean(is_bps_samples)) if is_bps_samples else 0.0
    return ReplayResult(
        equity_curve=eq_curve, daily_returns=d_rets, n_trades=n_trades, n_days=len(d_rets),
        mean_bps=mean_bps, net_pnl_usd=float(eq_curve[-1] - capital_usd),
        fee_usd=fee_tot, funding_usd=fund_tot, impact_usd=imp_tot, is_bps=is_bps,
        sharpe=sharpe, sortino=sortino, calmar=calmar, max_dd_pct=max_dd, cvar_99_pct=cvar99,
    )


def capacity_curve(close_df, vol_df, funding_df, weights_df, **kwargs) -> list[dict]:
    """Evaluate net Sharpe across scaling capital buckets (``$1k .. $250k``)."""
    out = []
    for cap in (1_000.0, 5_000.0, 25_000.0, 100_000.0, 250_000.0):
        kw = {**kwargs, "capital_usd": cap}
        res = replay_portfolio(close_df, vol_df, funding_df, weights_df, **kw)
        out.append({"capital_usd": cap, "sharpe": round(res.sharpe, 2), "net_pnl_usd": round(res.net_pnl_usd, 2), "is_bps": round(res.is_bps, 2)})
    return out


def record_trial(
    conn,
    *,
    family: str,
    params: dict,
    res: ReplayResult,
    psr: float,
    dsr: float,
    pbo: float,
    spa_p: float,
    boot_ci_lo: float,
    double_fric_bps: float,
    neff: float,
    promoted: bool,
    reason: str,
    data_version: str = DATA_VERSION,
    gate_fingerprint: str = GATE_FINGERPRINT,
) -> int:
    row = conn.execute(
        """INSERT INTO hl_trials (
            family, params, data_version, gate_fingerprint, n_trades, n_days, mean_bps,
            sharpe, sortino, calmar, max_dd_pct, psr, dsr, pbo, spa_p, boot_ci_lo,
            double_fric_bps, neff_at_eval, promoted, reason, daily_returns
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        (
            family, json.dumps(params, default=str), data_version, gate_fingerprint,
            int(res.n_trades), int(res.n_days), float(res.mean_bps),
            float(res.sharpe), float(res.sortino), float(res.calmar), float(res.max_dd_pct),
            float(psr), float(dsr), float(pbo), float(spa_p), float(boot_ci_lo),
            float(double_fric_bps), float(neff), bool(promoted), str(reason),
            json.dumps([round(x, 8) for x in res.daily_returns]),
        ),
    ).fetchone()
    return int(row["id"])
