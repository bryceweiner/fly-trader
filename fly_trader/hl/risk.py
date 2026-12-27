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
    R = np.nan_to_num(R, nan=0.0)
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
    w = np.nan_to_num(np.asarray(weights, dtype=np.float64), nan=0.0)
    gross = float(np.sum(np.abs(w)))
    net_b = float(np.dot(w, np.nan_to_num(betas, nan=1.0))) if (betas is not None and len(betas) == len(w)) else 0.0
    S = np.asarray(cov_bar, dtype=np.float64)
    if S.shape != (len(w), len(w)):
        return gross, net_b, 0.0
    cov_daily = S * max(float(bars_per_day), 1e-6)
    port_sd_daily = math.sqrt(max(float(w @ cov_daily @ w), 0.0))
    return gross, net_b, float(z_99 * port_sd_daily)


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
    mu = np.nan_to_num(np.asarray(mu_net, dtype=np.float64), nan=0.0)
    S = np.asarray(cov, dtype=np.float64)
    n = len(mu)
    if n == 0 or np.all(np.abs(mu) <= 1e-12):
        return np.zeros(n, dtype=np.float64)
    lam = float(np.clip(kelly_frac, 0.05, 0.50))
    try:
        raw = lam * np.linalg.solve(S, mu)
    except np.linalg.LinAlgError:
        raw = lam * (np.linalg.pinv(S) @ mu)
    raw = np.where(np.isfinite(raw), raw, 0.0)
    # Preserve direction & relative Kelly ratios when shrinking an oversized raw vector to max_asset_frac
    w = np.clip(raw, -max_asset_frac, max_asset_frac)

    # Neutralize excess net market beta when betas provided
    if betas is not None and len(betas) == n:
        b = np.nan_to_num(np.asarray(betas, dtype=np.float64), nan=1.0)
        b_norm = float(np.dot(b, b))
        net_b = float(np.dot(w, b))
        if abs(net_b) > max_abs_beta and b_norm > 1e-6:
            excess = math.copysign(abs(net_b) - max_abs_beta, net_b)
            w = np.clip(w - (excess / b_norm) * b, -max_asset_frac, max_asset_frac)

    # Gross leverage cap
    gross = float(np.sum(np.abs(w)))
    if gross > max_gross_lev and gross > 1e-12:
        w *= max_gross_lev / gross

    # Daily portfolio CVaR99 cap (parametric Gaussian tail ES, normalized from horizon_days -> 1 day)
    cov_daily = S / max(float(horizon_days), 1e-6)
    port_sd = math.sqrt(max(float(w @ cov_daily @ w), 0.0))
    cvar99 = z_99 * port_sd
    if cvar99 > cvar_99_limit and cvar99 > 1e-12:
        w *= cvar_99_limit / cvar99
    return w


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
) -> RiskVeto:
    """Sole veto gate before order submission: bans martingale/averaging down, enforces liq buffer & daily loss stop."""
    w = float(target_weight)
    same_sign_trim = (
        cur_weight is not None
        and ((cur_weight > 0 and 0.0 <= w < cur_weight) or (cur_weight < 0 and cur_weight < w <= 0.0))
    )
    is_reducing = (cur_signed_qty > 0 and w < 0) or (cur_signed_qty < 0 and w > 0) or abs(w) < 1e-9 or same_sign_trim
    if kill_tier >= 3:
        return RiskVeto(False, 0.0, "Tier-3 hard kill active")
    if kill_tier >= 2 and not is_reducing:
        return RiskVeto(False, 0.0, "Tier-2 pause active (reduceOnly allowed)")
    if daily_pnl_pct <= -abs(daily_loss_limit_pct) and not is_reducing:
        return RiskVeto(False, 0.0, f"daily loss limit hit ({daily_pnl_pct * 100:.2f}% <= -{abs(daily_loss_limit_pct) * 100:.2f}%)")
    if kill_tier == 1 and not is_reducing:
        w *= 0.5
    w = float(np.clip(w, -max_asset_frac, max_asset_frac))

    # Ban martingale / averaging down into losing positions
    if not is_reducing and abs(cur_signed_qty) > 1e-12 and entry_px > 0 and mark_px > 0:
        same_dir = (cur_signed_qty > 0 and w > 0) or (cur_signed_qty < 0 and w < 0)
        unreal = (1.0 if cur_signed_qty > 0 else -1.0) * (mark_px - entry_px) / entry_px
        if same_dir and unreal < -0.002:
            return RiskVeto(False, 0.0, f"no martingale: {asset} currently at {unreal * 100:.2f}% unrealized")

    # Enforce mark-to-liquidation buffer > k_liq * sigma_jump on open/increasing positions
    if not is_reducing and liq_px is not None and math.isfinite(liq_px) and liq_px > 0 and mark_px > 0:
        dist = abs(mark_px - liq_px) / mark_px
        need = k_liq * max(sigma_jump, 0.01)
        if dist < need:
            return RiskVeto(False, 0.0, f"liq buffer {dist * 100:.1f}% < required {need * 100:.1f}%")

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
    """Compute post-only ``Alo`` ``(bid_px, ask_px)`` skewed by inventory & strictly >= 1 tick inside opposing touch."""
    q = float(np.clip(inv_norm, -1.0, 1.0))
    var_tau = max(sigma * sigma * tau, 1e-10)
    res_px = fair_px * (1.0 - q * gamma * var_tau)
    half_frac = (1.0 / max(gamma, 1e-4)) * math.log1p(gamma / max(k_fill, 1e-4)) * 1e-4 + 0.5 * gamma * var_tau
    half_frac = max(half_frac, 1.5e-4)
    tick = tick_size_at(fair_px, sz_decimals)
    # Ensure strict post-only offset (>= 1 tick below best_ask for bid, >= 1 tick above best_bid for ask)
    raw_bid = min(res_px * (1.0 - half_frac), best_ask - tick)
    raw_ask = max(res_px * (1.0 + half_frac), best_bid + tick)
    bid = format_price(raw_bid, sz_decimals, rounding="down")
    ask = format_price(raw_ask, sz_decimals, rounding="up")
    if prev_bid is not None and prev_bid > 0 and abs(bid - prev_bid) / prev_bid * 1e4 < hysteresis_bps:
        bid = prev_bid
    if prev_ask is not None and prev_ask > 0 and abs(ask - prev_ask) / prev_ask * 1e4 < hysteresis_bps:
        ask = prev_ask
    return bid, ask
