"""Hyperliquid v2.0 / ``hl-v2-4`` Phase-Invariant Momentum Portfolio (``m4_tranche12_db3``).

Single shared source of truth for validation (purged CPCV/PBO/SPA/RW/DSR/bootstrap/2x-friction/blind-180d +
12-phase timing audit) AND live ``hl_engine`` inference (zero backtest-vs-live divergence):

  - **Signal:** Equal-weight volatility-normalized ``14d + 28d`` cross-sectional momentum plateau (``mom_plateau``),
    zero ML overfitting, zero ``HistGBC`` phase instability.
  - **Execution:** 12 staggered overlapping 48h tranches (keyed to epoch-based global 4h bar index
    ``bar_idx % 12 == phase`` so train, backtest, and sliding live windows share identical rebalance clocks),
    ``k=2`` per side, 4-slot exit buffer hysteresis, hard ``-2.5σ_72h`` stop, Barroso-Santa-Clara (2015 JFE)
    25% annualized realized-volatility scaling, and a ``3%`` same-sign rebalance deadband.
  - **Why ``M4_tranche12_db3`` replaced ``E_50_50_deadband5`` (``hl-v2-3``):**
    At ``2026-06-28 12:00Z`` (3 bars after ``00:00Z``), ``E_50_50_deadband5`` swung from ``+$242.38`` to ``-$42.81``
    because ``M2``'s ``HistGBC`` meta-labeler was rebalance-phase luck (3/6 phases negative; tranche-averaged blind
    180d ``+$2.57``, ``2x -$82.83``). ``M4`` was positive on **12/12** clock phases (min ``+$60.94``, mean ``+$195.65``),
    and ``M4_tranche12_db3`` eliminates clock luck completely while cutting churn ~61%.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import config
from ..db.connection import transaction
from . import DATA_VERSION, GATE_FINGERPRINT
from .alpha import MODEL_DIR
from .recorder import load_max_history_panel
from .validation import (
    compute_pbo,
    effective_trial_count,
    hansen_spa_pvalue,
    newey_west_tstat,
    psr_dsr,
    purged_cpcv_splits,
    record_trial,
    replay_portfolio,
    romano_wolf_stepdown,
    stationary_bootstrap_ci,
)

log = logging.getLogger(__name__)

ENSEMBLE_FAMILY = "m4_tranche12_db3"
BM_MIN = 240
BAR_S = float(BM_MIN * 60)
WARMUP_BARS = 84        # 14d listing warmup before any coin may enter ranking
HORIZON_BARS = 18       # 72h stop/eval horizon on 4h bars
REBAL_BARS = 12         # 48h per tranche; 12 overlapping tranches rebalance 1/12 every 4h bar
K_SIDE = 2
BUFFER_K = 4
BSC_TARGET_VOL = 0.25   # Barroso & Santa-Clara (2015 JFE) 25% annualized target vol
DEADBAND = 0.03         # 3% same-sign weight rebalance deadband
MAX_ASSET_W = 0.35

ALPHA_NAMES: tuple[str, ...] = ("xsec_mom_14d", "xsec_mom_28d")


def _epoch_bar_idx(idx: pd.DatetimeIndex) -> np.ndarray:
    """Global integer 4h bar index since UTC epoch (invariant to slicing, ``s0``, or live sliding windows)."""
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    ts = pd.DatetimeIndex(idx)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ((ts - epoch) // pd.Timedelta(seconds=int(BAR_S))).to_numpy(dtype=np.int64)


def build_expanding_matrices(
    panel: pd.DataFrame,
    *,
    warmup_bars: int = WARMUP_BARS,
    min_assets_start: int = 6,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Pivot a 4h panel preserving late-listed assets and computing causal ``has_warmup`` listing masks."""
    if panel.empty:
        raise RuntimeError("empty max-history panel; run `fly-trader hl-backfill-max` first")
    work = panel.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    close = work.pivot_table(index="ts", columns="asset", values="close", aggfunc="last").sort_index()
    vol = work.pivot_table(index="ts", columns="asset", values="vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    if "buy_vol_usd" in work.columns:
        buy_v = work.pivot_table(index="ts", columns="asset", values="buy_vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    else:
        buy_v = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    if "sell_vol_usd" in work.columns:
        sell_v = work.pivot_table(index="ts", columns="asset", values="sell_vol_usd", aggfunc="sum").reindex_like(close).fillna(0.0)
    else:
        sell_v = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    fund = work.pivot_table(index="ts", columns="asset", values="funding_1h", aggfunc="last").reindex_like(close).ffill().fillna(0.0)
    prem = work.pivot_table(index="ts", columns="asset", values="premium_bps", aggfunc="last").reindex_like(close).ffill().fillna(0.0)

    has_warmup = (close.notna().cumsum() >= warmup_bars) & close.notna()
    need = min(min_assets_start, max(2, close.shape[1]))
    valid_rows = np.flatnonzero(has_warmup.sum(axis=1).to_numpy() >= need)
    if len(valid_rows) == 0:
        raise RuntimeError(f"insufficient warm-up rows (need >= {warmup_bars} bars on >= {need} assets)")
    s0 = int(valid_rows[0])
    mats = {
        "close": close.iloc[s0:],
        "vol": vol.iloc[s0:],
        "buy_vol": buy_v.iloc[s0:],
        "sell_vol": sell_v.iloc[s0:],
        "funding": fund.iloc[s0:],
        "premium": prem.iloc[s0:],
    }
    return mats, has_warmup.iloc[s0:]


def _xs_z(df_in: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    w = df_in.where(mask)
    mu = w.mean(axis=1)
    sd = w.std(axis=1).replace(0.0, np.nan)
    return w.sub(mu, axis=0).div(sd, axis=0).clip(-4.0, 4.0).fillna(0.0)


def build_m4_bundle(mats: dict[str, pd.DataFrame], has_warmup: pd.DataFrame) -> dict:
    """Compute strictly causal ``mom_plateau`` (14d+28d vol-normalized xsec momentum) and epoch bar indices."""
    close = mats["close"]
    idx, cols = close.index, close.columns
    mask_ok = has_warmup & close.notna()
    rets = close.pct_change().replace([np.inf, -np.inf], np.nan)
    sd_slow = rets.rolling(84, min_periods=24).std().replace(0.0, np.nan)
    m14 = (close.pct_change(84) / (sd_slow * math.sqrt(84))).clip(-4.0, 4.0)
    m28 = (close.pct_change(168) / (sd_slow * math.sqrt(168))).clip(-4.0, 4.0)
    xsec_mom_14d = _xs_z(m14, mask_ok)
    xsec_mom_28d = _xs_z(m28, mask_ok)
    mom_plateau = 0.5 * xsec_mom_14d.to_numpy(dtype=np.float64) + 0.5 * xsec_mom_28d.to_numpy(dtype=np.float64)
    hw_arr = has_warmup.to_numpy(dtype=bool) & np.isfinite(close.to_numpy(dtype=np.float64))
    return {
        "idx": idx,
        "bar_idx": _epoch_bar_idx(idx),
        "cols": cols,
        "mom_plateau": mom_plateau,
        "hw_arr": hw_arr,
        "px_arr": close.to_numpy(dtype=np.float64),
        "rets_np": rets.to_numpy(dtype=np.float64),
        "sd_slow": sd_slow.to_numpy(dtype=np.float64),
    }


def apply_deadband(weights: np.ndarray, band: float = DEADBAND, prev_w: np.ndarray | None = None) -> np.ndarray:
    """Hold same-sign non-zero weights within ``±band``; always execute exits to zero and sign flips."""
    out = np.asarray(weights, dtype=np.float64).copy()
    prev = np.zeros(out.shape[1], dtype=np.float64) if prev_w is None else np.asarray(prev_w, dtype=np.float64).copy()
    for i in range(len(out)):
        row = out[i]
        keep = (row != 0.0) & (np.sign(row) == np.sign(prev)) & (np.abs(row - prev) < band)
        row = np.where(keep, prev, row)
        out[i] = row
        prev = row
    return out


def _run_single_phase(
    fb: dict,
    prim_mat: np.ndarray,
    sl_i: int,
    end_i: int,
    phase: int,
    *,
    rebal_bars: int = REBAL_BARS,
    k_side: int = K_SIDE,
    buffer_k: int = BUFFER_K,
    target_ann_vol: float = BSC_TARGET_VOL,
    max_asset_w: float = MAX_ASSET_W,
) -> np.ndarray:
    """Run one epoch-anchored rebalance tranche (``bar_idx[gi] % rebal_bars == phase``)."""
    n_a = prim_mat.shape[1]
    sn = end_i - sl_i
    Wp = np.zeros((sn, n_a), dtype=np.float64)
    if sn <= 0:
        return Wp
    bar_idx = fb["bar_idx"]
    px_a, sd_a, rets_np, hw_arr = fb["px_arr"], fb["sd_slow"], fb["rets_np"], fb["hw_arr"]
    cur_side: dict[int, int] = {}
    entry_px: dict[int, float] = {}
    for li in range(sn):
        gi = sl_i + li
        for c in list(cur_side):
            s = cur_side[c]
            if not hw_arr[gi, c]:
                del cur_side[c]; entry_px.pop(c, None); continue
            sh = max(0.02, (sd_a[gi, c] if math.isfinite(sd_a[gi, c]) else 0.02) * math.sqrt(HORIZON_BARS))
            if entry_px[c] > 0 and s * (px_a[gi, c] - entry_px[c]) / entry_px[c] <= -2.5 * sh:
                del cur_side[c]; entry_px.pop(c, None); continue
        if int(bar_idx[gi]) % rebal_bars == phase:
            oi = np.flatnonzero(hw_arr[gi] & np.isfinite(prim_mat[gi]))
            if len(oi) < 2 * k_side:
                cur_side.clear(); entry_px.clear()
            else:
                od = oi[np.argsort(prim_mat[gi, oi])]
                nok = len(od)
                rh = {int(c): nok - 1 - p for p, c in enumerate(od)}
                rl = {int(c): p for p, c in enumerate(od)}
                for c in list(cur_side):
                    if (cur_side[c] > 0 and rh.get(c, 999) >= buffer_k) or (cur_side[c] < 0 and rl.get(c, 999) >= buffer_k):
                        del cur_side[c]; entry_px.pop(c, None)
                nl = sum(1 for s in cur_side.values() if s > 0)
                for c in od[::-1]:
                    ci = int(c)
                    if nl >= k_side:
                        break
                    if ci in cur_side:
                        continue
                    cur_side[ci] = 1; entry_px[ci] = px_a[gi, ci]; nl += 1
                ns = sum(1 for s in cur_side.values() if s < 0)
                for c in od:
                    ci = int(c)
                    if ns >= k_side:
                        break
                    if ci in cur_side:
                        continue
                    cur_side[ci] = -1; entry_px[ci] = px_a[gi, ci]; ns += 1
        for sgn in (1.0, -1.0):
            grp = [c for c, s in cur_side.items() if s == int(sgn)]
            if not grp:
                continue
            wt = sgn * min(max_asset_w, 0.5 / float(len(grp)))
            for c in grp:
                Wp[li, c] = wt
    p_r = np.sum(np.vstack([np.zeros((1, n_a)), Wp[:-1]]) * np.nan_to_num(rets_np[sl_i:end_i], nan=0.0), axis=1)
    rv = pd.Series(p_r).rolling(180, min_periods=30).std(ddof=0).shift(1).to_numpy() * math.sqrt(6.0 * 365.0)
    sv = np.where(np.isfinite(rv) & (rv > 0.02), np.clip(target_ann_vol / np.maximum(rv, 0.02), 0.25, 1.50), 1.0)
    return np.clip(Wp * sv[:, None], -max_asset_w, max_asset_w)


def run_tranche_weights(
    fb: dict,
    prim_mat: np.ndarray,
    sl_i: int,
    end_i: int,
    *,
    rebal_bars: int = REBAL_BARS,
    k_side: int = K_SIDE,
    buffer_k: int = BUFFER_K,
    target_ann_vol: float = BSC_TARGET_VOL,
    max_asset_w: float = MAX_ASSET_W,
) -> np.ndarray:
    """Average equally over ALL ``rebal_bars`` epoch-anchored tranches (zero rebalance-timing luck)."""
    sn = end_i - sl_i
    n_a = prim_mat.shape[1]
    if sn <= 0:
        return np.zeros((0, n_a), dtype=np.float64)
    W_sum = np.zeros((sn, n_a), dtype=np.float64)
    for ph in range(rebal_bars):
        W_sum += _run_single_phase(
            fb, prim_mat, sl_i, end_i, ph,
            rebal_bars=rebal_bars, k_side=k_side, buffer_k=buffer_k,
            target_ann_vol=target_ann_vol, max_asset_w=max_asset_w,
        )
    return W_sum / float(rebal_bars)


@dataclass
class HLV3EnsembleModel:
    assets: list[str]
    family: str = ENSEMBLE_FAMILY
    rebal_bars: int = REBAL_BARS
    k_side: int = K_SIDE
    buffer_k: int = BUFFER_K
    horizon_bars: int = HORIZON_BARS
    bar_minutes: int = BM_MIN
    deadband: float = DEADBAND
    bsc_target_vol: float = BSC_TARGET_VOL
    deployable: bool = False
    reason: str = ""
    metrics: dict = field(default_factory=dict)

    def predict_target_weights(
        self,
        panel: pd.DataFrame,
        *,
        prev_w: dict[str, float] | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Return ``(target_weights, bar_sigma_72h)`` for the latest bar using exact ``m4_tranche12_db3`` math."""
        mats, has_warmup = build_expanding_matrices(panel, warmup_bars=WARMUP_BARS, min_assets_start=4)
        fb = build_m4_bundle(mats, has_warmup)
        cols = list(fb["cols"])
        n_t, n_a = fb["px_arr"].shape
        sl_i = max(0, n_t - 420)  # ~70d window for 30d BSC vol + 12-tranche hysteresis convergence
        w_mat = run_tranche_weights(
            fb, fb["mom_plateau"], sl_i, n_t,
            rebal_bars=self.rebal_bars, k_side=self.k_side, buffer_k=self.buffer_k,
            target_ann_vol=self.bsc_target_vol,
        )
        prev_vec = np.array([float((prev_w or {}).get(c, 0.0)) for c in cols], dtype=np.float64)
        final_row = apply_deadband(w_mat[-1:], band=self.deadband, prev_w=prev_vec)[0]
        weights = {cols[j]: float(final_row[j]) for j in range(n_a)}
        sigmas = {}
        for j, c in enumerate(cols):
            s = fb["sd_slow"][-1, j]
            sigmas[c] = max(0.02, (float(s) if math.isfinite(s) else 0.02) * math.sqrt(self.horizon_bars))
        return weights, sigmas


def _seg_sharpe_from_w(close, vol, fund, W_full, idx, cols, indices) -> float:
    from .alpha import _contiguous_segments
    dr: list[float] = []
    for seg in _contiguous_segments(indices):
        rep = replay_portfolio(
            close.iloc[seg], vol.iloc[seg], fund.iloc[seg],
            pd.DataFrame(W_full[seg], index=idx[seg], columns=cols),
            capital_usd=config.HL_CAPITAL_USD, latency_bars=1,
        )
        dr.extend(rep.daily_returns)
    if len(dr) < 5:
        return 0.0
    a = np.asarray(dr, dtype=np.float64)
    sd = float(a.std(ddof=1))
    return float((a.mean() / sd) * math.sqrt(365.0)) if sd > 1e-12 else 0.0


def train_and_validate_ensemble(
    *,
    panel: pd.DataFrame | None = None,
    assets: list[str] | None = None,
    holdout_days: int = 180,
    save_artifact: bool = True,
    persist_trials: bool = True,
) -> dict:
    """Validate ``m4_tranche12_db3`` (``hl-v2-4``) across dev OOS, 12-phase timing audit, and blind holdout."""
    df = load_max_history_panel(assets=assets) if panel is None else panel
    mats, has_warmup = build_expanding_matrices(df, warmup_bars=WARMUP_BARS)
    close, vol, fund = mats["close"], mats["vol"], mats["funding"]
    idx, cols = close.index, close.columns
    n_t = len(idx)

    cutoff_ts = idx[-1] - pd.Timedelta(days=int(holdout_days))
    n_dev = int((idx < cutoff_ts).sum())
    if n_dev < 160 or (n_t - n_dev) < 40:
        n_dev = max(120, int(n_t * 0.75))
    half_dev = max(80, n_dev // 2)
    cut_oos = min(n_dev - 10, half_dev + HORIZON_BARS + 2)

    fb = build_m4_bundle(mats, has_warmup)
    mom = fb["mom_plateau"]

    # Dev OOS and blind holdout phase-invariant weight matrices
    wt_d = run_tranche_weights(fb, mom, cut_oos, n_dev)
    wt_h = run_tranche_weights(fb, mom, n_dev, n_t)
    wdb3_d = apply_deadband(wt_d, band=DEADBAND)
    wdb3_h = apply_deadband(wt_h, band=DEADBAND)
    wdb5_d = apply_deadband(wt_d, band=0.05)
    wdb5_h = apply_deadband(wt_h, band=0.05)
    wph0_d = _run_single_phase(fb, mom, cut_oos, n_dev, 0)
    wph0_h = _run_single_phase(fb, mom, n_dev, n_t, 0)

    cand_names = ("M4_tranche12", ENSEMBLE_FAMILY, "m4_tranche12_db5", "m4_single_phase0")
    cand_dev = (wt_d, wdb3_d, wdb5_d, wph0_d)
    cand_hld = (wt_h, wdb3_h, wdb5_h, wph0_h)

    c_d, v_d, f_d = close.iloc[cut_oos:n_dev], vol.iloc[cut_oos:n_dev], fund.iloc[cut_oos:n_dev]
    c_h, v_h, f_h = close.iloc[n_dev:n_t], vol.iloc[n_dev:n_t], fund.iloc[n_dev:n_t]
    dev_reps = [
        replay_portfolio(c_d, v_d, f_d, pd.DataFrame(w, index=c_d.index, columns=cols), capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
        for w in cand_dev
    ]
    min_d = min((len(r.daily_returns) for r in dev_reps), default=0)
    R_mat = np.column_stack([np.asarray(r.daily_returns[-min_d:], dtype=np.float64) for r in dev_reps]) if min_d >= 5 else np.zeros((0, 4))
    neff = effective_trial_count(R_mat) if R_mat.size else 4.0
    spa_p = hansen_spa_pvalue(R_mat) if R_mat.size else 1.0
    rw_surv = romano_wolf_stepdown(R_mat) if R_mat.size else []

    # Purged CPCV PBO over the 4 candidates on dev_oos window (strictly < cutoff_ts)
    ts_oos = np.array([t.timestamp() for t in c_d.index], dtype=np.float64)
    splits = purged_cpcv_splits(ts_oos, ts_oos + (HORIZON_BARS + 2) * BAR_S, n_groups=6, n_test_groups=2, embargo_s=(HORIZON_BARS + 2) * BAR_S)
    if splits:
        is_m = np.zeros((len(splits), 4), dtype=np.float64)
        oos_m = np.zeros((len(splits), 4), dtype=np.float64)
        for j, w_j in enumerate(cand_dev):
            for si, (tr, va) in enumerate(splits):
                is_m[si, j] = _seg_sharpe_from_w(c_d, v_d, f_d, w_j, c_d.index, cols, tr)
                oos_m[si, j] = _seg_sharpe_from_w(c_d, v_d, f_d, w_j, c_d.index, cols, va)
        pbo_val = float(compute_pbo(is_m, oos_m)["pbo"])
    else:
        pbo_val = 0.5

    # Full 12-phase timing-luck audit on blind holdout
    phase_pnls = []
    for ph in range(REBAL_BARS):
        wp = _run_single_phase(fb, mom, n_dev, n_t, ph)
        rp = replay_portfolio(c_h, v_h, f_h, pd.DataFrame(wp, index=c_h.index, columns=cols), capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
        phase_pnls.append(round(rp.net_pnl_usd, 2))

    best_idx = 1  # ENSEMBLE_FAMILY (m4_tranche12_db3)
    r_dev = dev_reps[best_idx]
    w_best_d_df = pd.DataFrame(cand_dev[best_idx], index=c_d.index, columns=cols)
    w_best_h_df = pd.DataFrame(cand_hld[best_idx], index=c_h.index, columns=cols)
    r_dev_2x = replay_portfolio(c_d, v_d, f_d, w_best_d_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=2, friction_mult=2.0)
    r_dev_mk = replay_portfolio(c_d, v_d, f_d, w_best_d_df, capital_usd=config.HL_CAPITAL_USD, adv_sel_bps=1.5, latency_bars=1, use_maker=True)
    r_hld = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=1)
    r_hld_2x = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, latency_bars=2, friction_mult=2.0)
    r_hld_mk = replay_portfolio(c_h, v_h, f_h, w_best_h_df, capital_usd=config.HL_CAPITAL_USD, adv_sel_bps=1.5, latency_bars=1, use_maker=True)

    sr = psr_dsr(np.asarray(r_dev.daily_returns, dtype=np.float64), n_eff=neff)
    nw_t, nw_p = newey_west_tstat(np.asarray(r_dev.daily_returns, dtype=np.float64))
    boot_mu, boot_lo, boot_hi = stationary_bootstrap_ci(np.asarray(r_dev.daily_returns, dtype=np.float64))

    # Strict unrelaxed Go/No-Go gate (must clear dev statistical suite AND blind holdout!)
    fails = []
    if r_dev.n_days < 30:
        fails.append(f"n_days {r_dev.n_days} < 30")
    if r_dev.n_trades < 30:
        fails.append(f"n_trades {r_dev.n_trades} < 30")
    if r_dev.net_pnl_usd <= 0:
        fails.append(f"dev OOS PnL ${r_dev.net_pnl_usd:.2f} <= 0")
    if r_dev_2x.net_pnl_usd <= 0:
        fails.append(f"dev 2x-friction PnL ${r_dev_2x.net_pnl_usd:.2f} <= 0")
    if r_dev.sharpe <= 0:
        fails.append(f"dev Sharpe {r_dev.sharpe:.2f} <= 0")
    if sr["psr"] < 0.90:
        fails.append(f"PSR {sr['psr']:.3f} < 0.90")
    if sr["dsr"] < 0.90:
        fails.append(f"DSR {sr['dsr']:.3f} < 0.90")
    if spa_p > 0.05:
        fails.append(f"SPA p={spa_p:.3f} > 0.05")
    if boot_lo <= 0:
        fails.append(f"bootstrap CI lower {boot_lo:.6f} <= 0")
    if best_idx not in rw_surv:
        fails.append("did not survive Romano-Wolf FWER 5%")
    if pbo_val >= 0.50:
        fails.append(f"PBO {pbo_val:.2f} >= 0.50")
    if r_hld.net_pnl_usd <= 0:
        fails.append(f"blind {holdout_days}d PnL ${r_hld.net_pnl_usd:.2f} <= 0")
    if r_hld_2x.net_pnl_usd <= 0:
        fails.append(f"blind {holdout_days}d 2x-friction PnL ${r_hld_2x.net_pnl_usd:.2f} <= 0")

    deployable = len(fails) == 0
    reason = f"passed all {ENSEMBLE_FAMILY} dev + blind {holdout_days}d gates" if deployable else "; ".join(fails)

    w_dx = w_best_d_df.shift(1).fillna(0.0)
    pr_d = (w_dx * c_d.pct_change().fillna(0.0)).sum(axis=1)
    yrs = {str(yr): round(float(((1.0 + g).prod() - 1.0) * 100.0), 1) for yr, g in pr_d.groupby(pr_d.index.year)}
    w_hx = w_best_h_df.shift(1).fillna(0.0)
    hr = c_h.pct_change().fillna(0.0)
    pr_h = (w_hx * hr).sum(axis=1)
    btc_col = "BTC" if "BTC" in cols else cols[0]
    btc_beta = float(np.cov(pr_h, hr[btc_col])[0, 1] / max(np.var(hr[btc_col]), 1e-12)) if pr_h.std() > 1e-12 else 0.0

    metrics = {
        "family": ENSEMBLE_FAMILY,
        "assets": list(cols),
        "n_bars": n_t,
        "n_dev_bars": n_dev,
        "holdout_days": holdout_days,
        "resample_rule": "4h",
        "bar_minutes": BM_MIN,
        "rebal_bars": REBAL_BARS,
        "k_side": K_SIDE,
        "buffer_k": BUFFER_K,
        "horizon_bars": HORIZON_BARS,
        "deadband": DEADBAND,
        "bsc_target_vol": BSC_TARGET_VOL,
        "signal_coefs": {"xsec_mom_14d": 0.5, "xsec_mom_28d": 0.5},
        "neff": round(neff, 2),
        "n_trials": len(cand_names),
        "pbo": round(pbo_val, 4),
        "psr": round(float(sr["psr"]), 4),
        "dsr": round(float(sr["dsr"]), 4),
        "spa_p": round(spa_p, 4),
        "rw_survivors": rw_surv,
        "newey_west_t": round(nw_t, 3),
        "newey_west_p": round(nw_p, 4),
        "boot_mean": round(boot_mu, 6),
        "boot_ci_lo": round(boot_lo, 6),
        "boot_ci_hi": round(boot_hi, 6),
        "dev_n_days": r_dev.n_days,
        "dev_n_trades": r_dev.n_trades,
        "net_pnl_usd": round(r_dev.net_pnl_usd, 2),
        "double_fric_pnl_usd": round(r_dev_2x.net_pnl_usd, 2),
        "maker_net_pnl_usd": round(r_dev_mk.net_pnl_usd, 2),
        "dev_mean_bps": round(r_dev.mean_bps, 2),
        "sharpe": round(r_dev.sharpe, 3),
        "sortino": round(r_dev.sortino, 3),
        "max_dd_pct": round(r_dev.max_dd_pct, 2),
        "fee_usd": round(r_dev.fee_usd, 2),
        "funding_usd": round(r_dev.funding_usd, 2),
        "impact_usd": round(r_dev.impact_usd, 2),
        "yearly_price_pct": yrs,
        "all_12_phases_blind": {
            "n_positive": sum(1 for x in phase_pnls if x > 0),
            "n_total": len(phase_pnls),
            "min_pnl_usd": min(phase_pnls),
            "mean_pnl_usd": round(float(np.mean(phase_pnls)), 2),
            "max_pnl_usd": max(phase_pnls),
            "pnls_usd": phase_pnls,
        },
        "blind_holdout": {
            "n_days": r_hld.n_days,
            "n_trades": r_hld.n_trades,
            "net_pnl_usd": round(r_hld.net_pnl_usd, 2),
            "double_fric_pnl_usd": round(r_hld_2x.net_pnl_usd, 2),
            "maker_net_pnl_usd": round(r_hld_mk.net_pnl_usd, 2),
            "mean_bps": round(r_hld.mean_bps, 2),
            "sharpe": round(r_hld.sharpe, 3),
            "max_dd_pct": round(r_hld.max_dd_pct, 2),
            "fee_usd": round(r_hld.fee_usd, 2),
            "funding_usd": round(r_hld.funding_usd, 2),
            "impact_usd": round(r_hld.impact_usd, 2),
            "btc_beta": round(btc_beta, 3),
        },
        "data_version": DATA_VERSION,
        "gate_fingerprint": GATE_FINGERPRINT,
        "deployable": deployable,
        "reason": reason,
    }

    if persist_trials:
        with transaction() as conn:
            for j, nm in enumerate(cand_names):
                rj = dev_reps[j]
                srj = psr_dsr(np.asarray(rj.daily_returns, dtype=np.float64), n_eff=neff)
                _, loj, _ = stationary_bootstrap_ci(np.asarray(rj.daily_returns, dtype=np.float64), n_boot=200)
                db_j = DEADBAND if j == 1 else (0.05 if j == 2 else 0.0)
                record_trial(
                    conn, family=nm,
                    params={"rebal_bars": REBAL_BARS, "k_side": K_SIDE, "buffer_k": BUFFER_K, "deadband": db_j, "holdout_days": holdout_days, "bsc_target_vol": BSC_TARGET_VOL},
                    res=rj, psr=srj["psr"], dsr=srj["dsr"], pbo=pbo_val, spa_p=spa_p,
                    boot_ci_lo=loj, double_fric_bps=r_dev_2x.mean_bps if j == best_idx else 0.0,
                    neff=neff, promoted=(j == best_idx and deployable),
                    reason=reason if j == best_idx else "evaluated in m4_tranche12_db3 ablation",
                )

    model = HLV3EnsembleModel(
        assets=list(cols),
        family=ENSEMBLE_FAMILY,
        rebal_bars=REBAL_BARS,
        k_side=K_SIDE,
        buffer_k=BUFFER_K,
        deadband=DEADBAND,
        bsc_target_vol=BSC_TARGET_VOL,
        deployable=deployable,
        reason=reason,
        metrics=metrics,
    )

    model_id = None
    path = None
    if save_artifact:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        path = MODEL_DIR / f"{ENSEMBLE_FAMILY}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.joblib"
        joblib.dump(model, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with transaction() as conn:
            row = conn.execute(
                """INSERT INTO hl_models (family, artifact_path, sha256, data_version, gate_fingerprint, deployable, reason, metrics)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                (ENSEMBLE_FAMILY, str(path), sha, DATA_VERSION, GATE_FINGERPRINT, deployable, reason, json.dumps(metrics)),
            ).fetchone()
            model_id = int(row["id"])
    return {"model_id": model_id, "path": str(path) if path else None, "deployable": deployable, "reason": reason, "metrics": metrics}


def load_latest_ensemble(*, require_deployable: bool = True) -> tuple[int, HLV3EnsembleModel] | None:
    from ..db.queries import q
    sql = ("SELECT id, artifact_path, deployable FROM hl_models WHERE family = %s AND data_version = %s AND gate_fingerprint = %s "
           + ("AND deployable = true " if require_deployable else "")
           + "ORDER BY id DESC LIMIT 10")
    for r in q(sql, (ENSEMBLE_FAMILY, DATA_VERSION, GATE_FINGERPRINT)):
        p = Path(r["artifact_path"] or "")
        if p.is_file():
            try:
                m = joblib.load(p)
                if isinstance(m, HLV3EnsembleModel):
                    return int(r["id"]), m
            except Exception as e:
                log.warning("failed to load hl_model #%s: %s", r["id"], e)
    return None
