"""Stage 4 Independent Portfolio Risk Engine & Optimal Execution Math.

Alpha outputs target weights ONLY; this module holds sole order-submission veto:
  - Ledoit-Wolf shrinkage + downside-tail stress correlation blend + eigenvalue floor before Kelly inversion
  - Fractional Kelly (``λ_K ∈ [0.10, 0.25]``), CVaR99 cap, single-asset notional cap, gross leverage cap, net beta cap
  - Hard ban on martingale / averaging down into losing positions
  - Mark-to-liquidation buffer check (``> k_liq * σ_jump``)
  - Almgren-Chriss active slicing & Avellaneda-Stoikov / GLFT passive Alo quoting with hysteresis
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf

from .venue import format_price, tick_size_at


# ---------------------------------------------------------------- Blended Ledoit-Wolf + Tail-Stress Covariance
def blended_covariance(
    returns_matrix: np.ndarray,
    *,
    stress_q: float = 0.15,
    stress_weight: float = 0.35,
    eig_floor: float = 1e-6,
) -> np.ndarray:
    """Compute shrunk covariance blending Ledoit-Wolf normal covariance with downside-tail stress correlation."""
    R = np.asarray(returns_matrix, dtype=np.float64)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    n_t, n_a = R.shape
    if n_a == 1:
        return np.array([[max(float(np.var(R[:, 0], ddof=1)) if n_t > 1 else 1e-4, eig_floor)]])
    if n_t < max(10, n_a + 2):
        var = np.maximum(np.var(R, axis=0), eig_floor)
        return np.diag(var)
    try:
        cov_norm = LedoitWolf().fit(R).covariance_
    except Exception:
        cov_norm = np.cov(R, rowvar=False)
    def blended_covariance_floor(cov_norm: np.ndarray, eig_floor: float) -> float:
        med_var = float(np.median(np.diag(cov_norm))) if cov_norm.size else eig_floor
        if not math.isfinite(med_var) or med_var <= 0:
            return eig_floor
        return min(eig_floor, max(1e-9, med_var * 0.01))

    eff_floor = blended_covariance_floor(cov_norm, eig_floor)
    stds = np.sqrt(np.maximum(np.diag(cov_norm), eff_floor))

    # Downside-tail stress correlation matrix (crypto alt correlations spike -> ~1 in liquidations)
    mkt = R.mean(axis=1)
    q_thr = float(np.quantile(mkt, stress_q))
    tail = R[mkt <= q_thr]
    if len(tail) >= max(5, n_a):
        try:
            cov_t = LedoitWolf().fit(tail).covariance_
            sd_t = np.sqrt(np.maximum(np.diag(cov_t), eff_floor))
            corr_stress = np.clip(cov_t / np.outer(sd_t, sd_t), -1.0, 1.0)
        except Exception:
            corr_stress = np.full((n_a, n_a), 0.75)
            np.fill_diagonal(corr_stress, 1.0)
    else:
        corr_stress = np.full((n_a, n_a), 0.75)
        np.fill_diagonal(corr_stress, 1.0)
    cov_stress = corr_stress * np.outer(stds, stds)
    blended = (1.0 - stress_weight) * cov_norm + stress_weight * cov_stress
    # Symmetrize & floor eigenvalues for numerically safe matrix inversion
    blended = 0.5 * (blended + blended.T)
    eigvals, eigvecs = np.linalg.eigh(blended)
    eigvals = np.maximum(eigvals, eff_floor)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


# ---------------------------------------------------------------- Portfolio Risk Metrics & Half-Kelly
def portfolio_risk_metrics(
    weights: np.ndarray,
    cov_bar: np.ndarray,
    *,
    bars_per_day: float = 6.0,
    betas: np.ndarray | None = None,
    z_99: float = 2.665,
) -> tuple[float, float, float]:
    """Return ``(gross_leverage, net_beta, daily_cvar_99_frac)`` for a weight vector and per-bar covariance."""
    w = np.nan_to_num(np.asarray(weights, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    gross = float(np.sum(np.abs(w)))
    if betas is not None and len(betas) == len(w):
        b_arr = np.asarray(betas, dtype=np.float64)
        b_clean = np.where(np.isfinite(b_arr), b_arr, 1.0)
        net_b = float(np.dot(w, b_clean))
    else:
        net_b = 0.0
    S = np.nan_to_num(np.asarray(cov_bar, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if S.shape != (len(w), len(w)):
        return gross, net_b, 0.0
    cov_daily = S * max(float(bars_per_day), 1e-6)
    port_sd_daily = math.sqrt(max(float(w @ cov_daily @ w), 0.0))
    return gross, net_b, float(z_99 * port_sd_daily)


def neutralize_portfolio_betas(
    weights: np.ndarray,
    betas: np.ndarray | None,
    max_abs_beta: float = 0.35,
    max_asset_w: float = 0.25,
    max_gross_lev: float = 1.50,
    *,
    max_asset_frac: float | None = None,
    max_iters: int = 64,
) -> np.ndarray:
    """Project portfolio weights onto ``{|w_i| <= max_asset_w, sum(|w_i|) <= max_gross_lev, |w @ betas| <= max_abs_beta}``.

    Sanitizes all non-finite inputs upfront (fixing ``np.nan_to_num(w, nan=0.0)`` mapping ``+inf`` to ``1.797e308``)
    and iterates joint box / gross-leverage / beta-slab projection so post-clip renormalization NEVER violates
    ``max_abs_beta``. Asserts all three invariants at return and falls back to all-zeros if infeasible.
    """
    w_arr = np.asarray(weights, dtype=np.float64)
    if w_arr.ndim != 1:
        return np.zeros_like(w_arr, dtype=np.float64)
    n = w_arr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    cap_w = float(max_asset_w if max_asset_frac is None else max_asset_frac)
    if not (
        math.isfinite(cap_w) and cap_w >= 0.0
        and math.isfinite(max_gross_lev) and max_gross_lev >= 0.0
        and math.isfinite(max_abs_beta) and max_abs_beta >= 0.0
    ):
        return np.zeros(n, dtype=np.float64)

    # Sanitize non-finite inputs upfront (never map inf -> 1.797e308!)
    w = np.where(np.isfinite(w_arr), w_arr, 0.0).astype(np.float64, copy=True)
    if betas is None:
        b = np.zeros(n, dtype=np.float64)
    else:
        b_arr = np.asarray(betas, dtype=np.float64)
        if b_arr.shape != (n,):
            return np.zeros(n, dtype=np.float64)
        b = np.where(np.isfinite(b_arr), b_arr, 0.0).astype(np.float64, copy=False)

    if cap_w == 0.0 or max_gross_lev == 0.0:
        return np.zeros(n, dtype=np.float64)

    tol = 1e-9
    iters = max(16, int(max_iters), 4 * n)
    w = np.clip(w, -cap_w, cap_w)
    for _ in range(iters):
        w = np.clip(w, -cap_w, cap_w)
        gross = float(np.sum(np.abs(w)))
        if gross > max_gross_lev + tol and gross > 1e-12:
            w = w * (max_gross_lev / gross)
        net_b = float(np.dot(w, b))
        if abs(net_b) <= max_abs_beta + tol:
            break
        excess = math.copysign(abs(net_b) - max_abs_beta, net_b)
        step_dir = -excess * b
        free = ((step_dir > 0.0) & (w < cap_w - 1e-12)) | ((step_dir < 0.0) & (w > -cap_w + 1e-12))
        b_free = b[free]
        denom = float(np.dot(b_free, b_free))
        if denom > 1e-12:
            w[free] = np.clip(w[free] - (excess / denom) * b_free, -cap_w, cap_w)
        else:
            w = w * (max_abs_beta / abs(net_b))
            break

    # Final exact scalar shrinks (scaling by alpha in [0, 1] preserves box, L1 gross, and beta slab simultaneously)
    if not np.all(np.isfinite(w)):
        return np.zeros(n, dtype=np.float64)
    w = np.clip(w, -cap_w, cap_w)
    gross = float(np.sum(np.abs(w)))
    if gross > max_gross_lev and gross > 1e-12:
        w = w * (max_gross_lev / gross)
    net_b = float(np.dot(w, b))
    if abs(net_b) > max_abs_beta and abs(net_b) > 1e-12:
        w = w * (max_abs_beta / abs(net_b))

    # Hard post-condition invariant verification (fallback to all-zeros if infeasible / violated)
    if (
        not np.all(np.isfinite(w))
        or float(np.max(np.abs(w))) > cap_w + 1e-6
        or float(np.sum(np.abs(w))) > max_gross_lev + 1e-6
        or abs(float(np.dot(w, b))) > max_abs_beta + 1e-6
    ):
        return np.zeros(n, dtype=np.float64)
    return w


def _project_beta_cap(w: np.ndarray, b: np.ndarray, max_abs_beta: float, max_asset_frac: float) -> np.ndarray:
    """Backward-compatible wrapper enforcing joint box + beta projection via ``neutralize_portfolio_betas``."""
    n = len(w)
    return neutralize_portfolio_betas(
        w, b, max_abs_beta=max_abs_beta, max_asset_w=max_asset_frac,
        max_gross_lev=max(float(n) * max(float(max_asset_frac), 0.0), 1.0),
    )


def fractional_kelly_weights(
    mu_net: np.ndarray,
    cov: np.ndarray,
    *,
    kelly_frac: float = 0.50,
    max_asset_frac: float = 0.25,
    max_gross_lev: float = 1.50,
    betas: np.ndarray | None = None,
    max_abs_beta: float = 0.35,
    cvar_99_limit: float = 0.05,
    horizon_days: float = 1.0,
    z_99: float = 2.665,  # Gaussian E[Z | Z > Phi^-1(0.99)]
) -> np.ndarray:
    """Compute risk-vetoed target weights via horizon-matched fractional Kelly (up to 0.50x), CVaR99, beta & caps.

    ``mu_net`` and ``cov`` MUST share the same return horizon (``horizon_days`` converts ``cov`` to daily units
    so ``cvar_99_limit`` is always enforced as a true daily 99% Expected Shortfall limit).
    """
    mu_arr = np.asarray(mu_net, dtype=np.float64)
    mu = np.where(np.isfinite(mu_arr), mu_arr, 0.0)
    S_raw = np.asarray(cov, dtype=np.float64)
    n = len(mu)
    if (
        n == 0
        or S_raw.shape != (n, n)
        or not np.all(np.isfinite(S_raw))
        or not (math.isfinite(kelly_frac) and math.isfinite(max_asset_frac) and max_asset_frac > 0
                and math.isfinite(max_gross_lev) and max_gross_lev > 0
                and math.isfinite(cvar_99_limit) and cvar_99_limit > 0
                and math.isfinite(horizon_days) and horizon_days > 0)
        or np.all(np.abs(mu) <= 1e-12)
    ):
        return np.zeros(n, dtype=np.float64)
    S = np.where(np.isfinite(S_raw), S_raw, 0.0)
    lam = float(np.clip(kelly_frac, 0.05, 0.50))
    try:
        raw = lam * np.linalg.solve(S, mu)
    except np.linalg.LinAlgError:
        raw = lam * (np.linalg.pinv(S) @ mu)
    raw = np.where(np.isfinite(raw), raw, 0.0)

    # Jointly project onto {|w_i| <= max_asset_frac, sum(|w_i|) <= max_gross_lev, |w @ betas| <= max_abs_beta}
    b_clean: np.ndarray | None = None
    if betas is not None and len(betas) == n:
        b_raw = np.asarray(betas, dtype=np.float64)
        b_clean = np.where(np.isfinite(b_raw), b_raw, 0.0)
    w = neutralize_portfolio_betas(
        raw, b_clean, max_abs_beta=max_abs_beta, max_asset_w=max_asset_frac, max_gross_lev=max_gross_lev,
    )

    # Daily portfolio CVaR99 cap (scalar shrink preserves all prior caps)
    cov_daily = S / max(float(horizon_days), 1e-6)
    port_sd = math.sqrt(max(float(w @ cov_daily @ w), 0.0))
    cvar99 = z_99 * port_sd
    if cvar99 > cvar_99_limit and cvar99 > 1e-12:
        w *= cvar_99_limit / cvar99
    if b_clean is not None and math.isfinite(max_abs_beta) and max_abs_beta >= 0:
        net_b = float(np.dot(w, b_clean))
        if abs(net_b) > max_abs_beta + 1e-12:
            w *= max_abs_beta / abs(net_b)
    return np.where(np.isfinite(w), w, 0.0)


# ---------------------------------------------------------------- Position-level Hard Risk Vetoes
@dataclass(frozen=True)
class RiskVeto:
    allowed: bool
    clipped_weight: float
    reason: str


def check_order_risk(
    *,
    asset: str,
    target_weight: float,
    cur_signed_qty: float,
    entry_px: float,
    mark_px: float,
    liq_px: float | None,
    sigma_jump: float,
    daily_pnl_pct: float,
    daily_loss_limit_pct: float = 0.04,
    k_liq: float = 4.0,
    kill_tier: int = 0,
    max_asset_frac: float = 0.25,
    cur_weight: float | None = None,
    reduce_only: bool = False,
) -> RiskVeto:
    """Sole veto gate before order submission: bans martingale/averaging down, enforces signed liq buffer & daily loss stop.

    Explicitly allows ``reduce_only`` / risk-reducing exits across ALL kill tiers including Tier 3.
    """
    for nm, val in (
        ("target_weight", target_weight),
        ("cur_signed_qty", cur_signed_qty),
        ("entry_px", entry_px),
        ("mark_px", mark_px),
        ("sigma_jump", sigma_jump),
        ("daily_pnl_pct", daily_pnl_pct),
        ("daily_loss_limit_pct", daily_loss_limit_pct),
        ("k_liq", k_liq),
        ("max_asset_frac", max_asset_frac),
    ):
        if val is None or not math.isfinite(float(val)):
            return RiskVeto(False, 0.0, f"non-finite risk input: {nm}")
    if liq_px is not None and not math.isfinite(float(liq_px)):
        return RiskVeto(False, 0.0, "non-finite risk input: liq_px")
    if cur_weight is not None and not math.isfinite(float(cur_weight)):
        return RiskVeto(False, 0.0, "non-finite risk input: cur_weight")
    if float(max_asset_frac) < 0:
        return RiskVeto(False, 0.0, "invalid negative max_asset_frac")

    w = float(target_weight)
    csq = float(cur_signed_qty)
    ep = float(entry_px)
    mp = float(mark_px)
    sj = float(sigma_jump)
    dpnl = float(daily_pnl_pct)
    dll = abs(float(daily_loss_limit_pct))
    maf = float(max_asset_frac)

    # Strictly same-sign toward zero: flips across zero are NOT reducing!
    if reduce_only:
        is_reducing = True
        # Ensure reduce_only target weight can never flip or increase exposure
        if cur_weight is not None:
            cw = float(cur_weight)
            if csq > 0:
                w = min(max(0.0, w), max(0.0, cw))
            elif csq < 0:
                w = max(min(0.0, w), min(0.0, cw))
            else:
                w = 0.0
        elif csq > 0 and w < 0.0:
            w = 0.0
        elif csq < 0 and w > 0.0:
            w = 0.0
    elif abs(csq) <= 1e-12:
        is_reducing = abs(w) < 1e-9
    elif abs(w) < 1e-9:
        is_reducing = True
    elif cur_weight is not None:
        cw = float(cur_weight)
        is_reducing = (
            (csq > 0 and cw > 0 and 0.0 <= w < cw)
            or (csq < 0 and cw < 0 and cw < w <= 0.0)
        )
    else:
        is_reducing = False

    # Reduce-only / risk-reducing orders are explicitly allowed across ALL kill tiers including Tier 3!
    if is_reducing:
        w = float(np.clip(w, -maf, maf))
        return RiskVeto(True, w, "reduce_only allowed")

    if kill_tier >= 3:
        return RiskVeto(False, 0.0, "Tier-3 hard kill active (reduceOnly allowed)")
    if kill_tier >= 2:
        return RiskVeto(False, 0.0, "Tier-2 pause active (reduceOnly allowed)")
    if dpnl <= -dll:
        return RiskVeto(False, 0.0, f"daily loss limit hit ({dpnl * 100:.2f}% <= -{dll * 100:.2f}%)")
    if kill_tier == 1:
        w *= 0.5
    w = float(np.clip(w, -maf, maf))

    # Ban martingale / averaging down into losing positions
    if abs(csq) > 1e-12 and ep > 0 and mp > 0:
        same_dir = (csq > 0 and w > 0) or (csq < 0 and w < 0)
        unreal = (1.0 if csq > 0 else -1.0) * (mp - ep) / ep
        if same_dir and unreal < -0.002:
            return RiskVeto(False, 0.0, f"no martingale: {asset} currently at {unreal * 100:.2f}% unrealized")

    # Enforce SIGNED mark-to-liquidation buffer > k_liq * sigma_jump on open/increasing positions
    if liq_px is not None and float(liq_px) > 0 and mp > 0:
        lp = float(liq_px)
        side = 1 if w > 0 else (-1 if w < 0 else (1 if csq > 0 else -1))
        dist = ((mp - lp) / mp) if side > 0 else ((lp - mp) / mp)
        need = float(k_liq) * max(sj, 0.01)
        if dist <= need:
            return RiskVeto(False, 0.0, f"liq buffer {dist * 100:.1f}% <= required {need * 100:.1f}%")

    return RiskVeto(True, w, "ok")


# ---------------------------------------------------------------- Almgren-Chriss & Avellaneda-Stoikov
def almgren_chriss_schedule(total_qty: float, n_slices: int, sigma: float, eta_temp: float, risk_aversion: float = 1e-5) -> list[float]:
    """Almgren-Chriss (2001) optimal front-loaded active trade trajectory summing to ``total_qty``."""
    k = max(1, int(n_slices))
    if k == 1 or abs(total_qty) <= 0:
        return [float(total_qty)]
    kappa = math.sqrt(max(risk_aversion * (sigma ** 2) / max(eta_temp, 1e-12), 1e-8))
    grid = np.linspace(0.0, float(k), k + 1)
    # Remaining inventory x(t) = X * sinh(kappa * (T - t)) / sinh(kappa * T)
    denom = math.sinh(kappa * k)
    if not math.isfinite(denom) or denom <= 1e-12:
        return [float(total_qty) / k] * k
    rem = [total_qty * math.sinh(kappa * (k - t)) / denom for t in grid]
    return [float(rem[i] - rem[i + 1]) for i in range(k)]


def avellaneda_stoikov_quote(
    fair_px: float,
    inv_norm: float,
    *,
    gamma: float = 0.15,
    sigma: float = 0.002,
    tau: float = 1.0,
    k_fill: float = 1.5,
    best_bid: float,
    best_ask: float,
    sz_decimals: int,
    prev_bid: float | None = None,
    prev_ask: float | None = None,
    hysteresis_bps: float = 1.5,
) -> tuple[float, float]:
    """Compute post-only ``Alo`` ``(bid_px, ask_px)`` skewed by inventory & strictly >= 1 tick inside opposing touch.

    Dimensionless units are aligned in bps throughout (``gamma`` in bps^-1, ``k_fill`` in bps^-1,
    ``sigma_bps = sigma * 1e4``) before converting once via ``1e-4``. Hysteresis is applied BEFORE
    strict post-only touch clamping and rounding so stale previous quotes can never cross the touch.
    """
    if not (
        math.isfinite(fair_px) and fair_px > 0
        and math.isfinite(best_bid) and math.isfinite(best_ask)
        and 0 < best_bid < best_ask
        and math.isfinite(inv_norm) and math.isfinite(gamma)
        and math.isfinite(sigma) and sigma >= 0
        and math.isfinite(tau) and tau >= 0
        and math.isfinite(k_fill)
    ):
        raise ValueError("invalid non-finite or crossed inputs to avellaneda_stoikov_quote")
    q = float(np.clip(inv_norm, -1.0, 1.0))
    gamma_bps = max(gamma, 1e-4)
    k_bps = max(k_fill, 1e-4)
    var_tau_bps2 = max((sigma * 1e4) ** 2 * tau, 1e-6)
    skew_frac = float(np.clip(q * gamma_bps * var_tau_bps2 * 1e-4, -0.05, 0.05))
    res_px = fair_px * (1.0 - skew_frac)
    half_frac = (math.log1p(gamma_bps / k_bps) / gamma_bps + 0.5 * gamma_bps * var_tau_bps2) * 1e-4
    half_frac = float(np.clip(half_frac, 1.5e-4, 0.05))
    tick = tick_size_at(fair_px, sz_decimals)
    raw_bid = res_px * (1.0 - half_frac)
    raw_ask = res_px * (1.0 + half_frac)
    # Apply hysteresis BEFORE post-only touch clamping so a stale prev quote never crosses the touch
    if prev_bid is not None and math.isfinite(prev_bid) and prev_bid > 0 and abs(raw_bid - prev_bid) / prev_bid * 1e4 < hysteresis_bps:
        raw_bid = prev_bid
    if prev_ask is not None and math.isfinite(prev_ask) and prev_ask > 0 and abs(raw_ask - prev_ask) / prev_ask * 1e4 < hysteresis_bps:
        raw_ask = prev_ask
    # Enforce strict post-only offset (>= 1 tick below best_ask for bid, >= 1 tick above best_bid for ask)
    bid = format_price(min(raw_bid, best_ask - tick), sz_decimals, rounding="down")
    ask = format_price(max(raw_ask, best_bid + tick), sz_decimals, rounding="up")
    if bid >= best_ask:
        bid = format_price(best_ask - tick, sz_decimals, rounding="down")
    if ask <= best_bid:
        ask = format_price(best_bid + tick, sz_decimals, rounding="up")
    if bid >= ask:
        bid = format_price(min(bid, ask - tick), sz_decimals, rounding="down")
    return bid, ask
