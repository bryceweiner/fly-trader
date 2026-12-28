"""Stage 3 Hyperliquid Net-Edge, Impact, Funding, Quota & Stress Gate.

Fixes the sign-symmetry, opportunity-cost, and funding double-counting bugs in the original v2 draft:
  - ``mu_price_bps`` is strictly PRICE-only signed expected return along ``s_t = sign(mu_price_bps)``.
  - ``funding_carry_bps`` is expected cumulative **long** funding paid over hold ``H_t`` (so ``s_t * funding_carry_bps``
    charges longs positive funding and credits shorts!).
  - Compares true expected net values:
      E[V_make] = p_fill * (|mu_price| - fee_maker - adv_sel - s_t * funding_carry)
      E[V_take] = |mu_price| - fee_taker - half_spread - impact(Q) - s_t * funding_carry
    (Missed-alpha opportunity cost falls out naturally via ``p_fill`` — zero arbitrary ``c_opp`` constant.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .features import is_macro_window
from .venue import QuotaTracker


@dataclass(frozen=True)
class EdgeDecision:
    mode: str             # "Alo" | "Ioc" | "skip"
    side: int             # +1 | -1 | 0
    e_make_bps: float
    e_take_bps: float
    impact_bps: float
    funding_cost_bps: float
    min_hysteresis_bps: float
    suppress_cancels: bool
    reason: str


def square_root_impact_bps(q_usd: float, bar_vol_usd: float, sigma_bps: float, *, eta: float = 0.35, beta: float = 0.50) -> float:
    """Nonlinear meta-order square-root impact ``eta * sigma * (Q / V)^beta`` in bps."""
    if not (math.isfinite(q_usd) and q_usd > 0 and math.isfinite(sigma_bps) and sigma_bps >= 0):
        return 0.0
    v = max(bar_vol_usd if math.isfinite(bar_vol_usd) else 0.0, q_usd * 0.05, 1.0)
    return float(eta * sigma_bps * ((q_usd / v) ** beta))


def evaluate_edge(
    *,
    mu_price_bps: float,
    funding_carry_bps: float,
    sigma_bps: float,
    q_usd: float,
    bar_vol_usd: float,
    half_spread_bps: float,
    fee_maker: float,
    fee_taker: float,
    p_fill: float = 0.55,
    adv_sel_bps: float = 0.8,
    theta_margin_bps: float = 2.0,
    eta: float = 0.35,
    beta: float = 0.50,
    alpha_half_life_s: float = 300.0,
    expected_fill_wait_s: float = 30.0,
    sar_bps: float = 0.0,
    max_sar_bps: float = 35.0,
    spread_bps: float = 2.0,
    max_spread_bps: float = 12.0,
    cex_oracle_div_bps: float = 0.0,
    max_oracle_div_bps: float = 80.0,
    vpin_q: float = 0.5,
    quota: QuotaTracker | None = None,
    base_hysteresis_bps: float = 1.5,
    ts_s: float | None = None,
    macro_windows: tuple[str, ...] = (),
    reduce_only: bool = False,
) -> EdgeDecision:
    """Decide ``Alo`` vs ``Ioc`` vs ``skip`` symmetrically for long and short signals."""
    if not (math.isfinite(mu_price_bps) and abs(mu_price_bps) > 1e-6):
        return EdgeDecision("skip", 0, 0.0, 0.0, 0.0, 0.0, base_hysteresis_bps, False, "zero expected price edge")
    side = 1 if mu_price_bps > 0 else -1
    abs_mu = abs(mu_price_bps)
    fund_cost = side * (funding_carry_bps if math.isfinite(funding_carry_bps) else 0.0)
    impact = square_root_impact_bps(q_usd, bar_vol_usd, sigma_bps, eta=eta, beta=beta)
    # Soft VPIN quantile smoothly widens adverse-selection expectation (never a hard binary kill-gate)
    v_q = float(min(1.0, max(0.0, vpin_q if math.isfinite(vpin_q) else 0.5)))
    eff_adv = adv_sel_bps * (0.7 + 1.1 * v_q)
    f_m_bps = fee_maker * 1e4
    f_t_bps = fee_taker * 1e4
    h_spr = max(0.0, half_spread_bps if math.isfinite(half_spread_bps) else 0.0)
    p_f = float(min(1.0, max(0.0, p_fill)))

    e_make = p_f * (abs_mu - f_m_bps - eff_adv - fund_cost)
    e_take = abs_mu - f_t_bps - h_spr - impact - fund_cost

    # Quota throttling: widen hysteresis & halt non-urgent cancels when nearing HL IP/address limits
    throttled = bool(quota and quota.should_throttle())
    hyst = base_hysteresis_bps * (2.5 if throttled else 1.0) * (1.0 + 0.5 * max(0.0, v_q - 0.7))

    # Hard stress gates block ONLY risk-increasing entries (reduceOnly exits stay permitted)
    if not reduce_only:
        if ts_s is not None and macro_windows and is_macro_window(ts_s, macro_windows):
            return EdgeDecision("skip", 0, e_make, e_take, impact, fund_cost, hyst, throttled, "Tier-1 macro blackout window")
        if not math.isfinite(sar_bps) or sar_bps > max_sar_bps:
            return EdgeDecision("skip", 0, e_make, e_take, impact, fund_cost, hyst, throttled, f"SaR {sar_bps:.1f}bps > {max_sar_bps:.1f}bps")
        if not math.isfinite(spread_bps) or spread_bps > max_spread_bps:
            return EdgeDecision("skip", 0, e_make, e_take, impact, fund_cost, hyst, throttled, f"spread {spread_bps:.1f}bps > {max_spread_bps:.1f}bps")
        if not math.isfinite(cex_oracle_div_bps) or abs(cex_oracle_div_bps) > max_oracle_div_bps:
            return EdgeDecision("skip", 0, e_make, e_take, impact, fund_cost, hyst, throttled, f"CEX-oracle divergence {cex_oracle_div_bps:.1f}bps invalid or > {max_oracle_div_bps:.1f}bps")

    # Symmetric action rule:
    if e_make > max(theta_margin_bps, e_take) and alpha_half_life_s >= expected_fill_wait_s:
        return EdgeDecision("Alo", side, e_make, e_take, impact, fund_cost, hyst, throttled,
                            f"Alo net {e_make:.2f}bps > take {e_take:.2f}bps & margin {theta_margin_bps:.1f}bps")
    if e_take > theta_margin_bps:
        return EdgeDecision("Ioc", side, e_make, e_take, impact, fund_cost, hyst, throttled,
                            f"Ioc net {e_take:.2f}bps > margin {theta_margin_bps:.1f}bps")
    return EdgeDecision("skip", 0, e_make, e_take, impact, fund_cost, hyst, throttled,
                        f"insufficient edge (make {e_make:.2f}bps, take {e_take:.2f}bps <= {theta_margin_bps:.1f}bps)")
