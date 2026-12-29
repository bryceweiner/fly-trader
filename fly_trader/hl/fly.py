"""Segregated Hyperliquid Perpetuals Fly (``hl_fly_selector``): real FlyWire FAFB v783 sweet/bitter/dopamine circuit.

Biologically faithful labeled-line routing over the non-visual central brain (``SubConnectome(exclude=('VISUAL',))``,
41,756 neurons, 21,438 masked ``KC -> MBON`` synapses, 24 real ``PAM*``/``PPL1*`` mushroom-body compartments):
  - ``GRN_SWEET`` (129 neurons, **GO drive**): strictly non-negative excitation (``softplus(theta_sweet)``) from
    direction-aligned TradingView + Britpip7 TMS bullish/bearish confluence features.
  - ``GRN_BITTER`` (65 neurons, **NO-GO / veto drive**): strictly non-negative excitation (``softplus(theta_bitter)``)
    from chop, dead volatility, blow-off candles, late APB exhaustion, POC resistance, counter-flow, funding drag,
    and active exit/invalidation signals.
  - Context sensory populations (``ORN_FOOD``, ``ORN_DANGER``, ``MECH_JO``, ``THERMO_WARM``, ``THERMO_COOL``):
    neutral market-regime context (volatility, Hurst, ADX, volume expansion, strength, BTC lead-lag, funding, LUBE).
  - Real K-step leaky tanh graph propagation with APL-like KC winner-take-all sparsity (``KC_ACTIVE = 0.10``).
    Sparse connectome edge weights (``theta``, ``gain``, ``bias``) stay frozen at calibrated ``scale.json`` values to
    prevent overfitting on daily/4h histories; ONLY sensory projections, masked ``KC -> MBON`` synapses (``theta_km``),
    and a compact regularized readout are trained at bootstrap.
  - Dopamine plasticity reuses ``brain/plastic.py`` verbatim across two isolated strategy channels:
      * Channel 0: ``squeeze_reclaim_trend`` (Playbook B — empirically strongest on ``1D``)
      * Channel 1: ``tms_apb_tdi`` (Playbook A — empirically #2 on ``1D``)
    Positive prediction error ``delta > 0`` represents ``DAN_PAM`` reward (potentiates ``KC -> MBON_APP``, depresses
    ``KC -> MBON_AV``); negative ``delta < 0`` represents ``DAN_PPL1`` punishment (the reverse).
  - Every candidate ``(asset, bar, side)`` outputs ``sweet_score``, ``bitter_score``, ``net_score`` (in ``R / SCALE``
    units), hard Layer-1 veto reasons, and a clear execution gate:
      ``GO`` iff (no hard veto) AND (no direction conflict) AND (``sweet_score > bitter_score``) AND
      (``bitter_score <= bitter_max``) AND (``net_score >= theta_exec``).
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .. import config
from ..brain import device as brain_device
from ..brain.connectome import Connectome, EFFERENT_POP, SubConnectome
from ..brain.plastic import assign_channels
from ..db.connection import transaction
from ..train import model_io
from .rules_engine import BE_FEE_BUFFER, TF_META, _pivot_ohlcv, compute_rules_bundle, evaluate_bar_decisions, resample_panel_ohlcv

log = logging.getLogger(__name__)

HL_FLY_FAMILY = "hl_fly_sweet_bitter"
HL_FLY_KIND = "hl_fly_selector"
HL_FLY_PLASTIC_KIND = "hl_fly_plastic"
HL_FLY_SUBDIR = "hl_policies"
HL_FLY_PREFIX = "hl_fly"
HL_FLY_VERSION = {
    "fly": "hl-sweet-bitter-2",
    "plastic": "mb-pam-ppl1-2",
    "features": "tv-tms-v1",
    "labels": "exact-atr7-exits-1",
}

CHANNELS: tuple[str, ...] = ("squeeze_reclaim_trend", "tms_apb_tdi")
R_LABEL_SCALE = 2.0      # r_norm = clip((r_net / sl_frac) / R_LABEL_SCALE, -1, 1); ±1.0 = ±2.0R (matches PlasticBank RET_CLIP=1)
SCALE = 2.0              # FlyNet head scale (net_score in R_LABEL_SCALE units; +0.25 = +0.50R expected net return)
K_STEPS = 6
LEAK = 0.5
HIDDEN = 64
KC_ACTIVE = 0.10
KM_INIT_SCALE = 0.006
C_INIT = 0.15
DROPOUT = 0.25
CTX_POPS: tuple[str, ...] = ("ORN_FOOD", "ORN_DANGER", "MECH_JO", "THERMO_WARM", "THERMO_COOL")

SWEET_COLS: tuple[str, ...] = (
    "sw_sqz_fired", "sw_sqz_momo", "sw_sqz_accel", "sw_st_align", "sw_pmax_align",
    "sw_hma_align", "sw_ssl_align", "sw_ichi_clear", "sw_cmf_align", "sw_cvd_align",
    "sw_elder_align", "sw_vwap_align", "sw_rel_vol", "sw_apb_fresh", "sw_tdi_align",
    "sw_htf_align", "sw_smc_align", "sw_lube_break",
)
BITTER_COLS: tuple[str, ...] = (
    "bt_flat_ema5", "bt_low_adx", "bt_antipersist", "bt_dead_vol", "bt_wide_blowoff",
    "bt_apb_late", "bt_poc_blocked", "bt_counter_trend", "bt_counter_flow", "bt_tdi_extreme",
    "bt_vwap_extended", "bt_invalidation", "bt_funding_drag", "bt_lube_chop", "bt_conflict_pb",
    "bt_low_vol_bar",
)
CTX_COLS: tuple[str, ...] = (
    "cx_atr_pct", "cx_hurst", "cx_adx", "cx_rel_vol",
    "cx_strength_z", "cx_btc_lead", "cx_funding_drag", "cx_lube",
)

# Default conservative execution gate before replay calibration (research-grounded floor).
DEFAULT_THETA_EXEC = 0.06     # +0.12R net expected return (above ~6-11 bps RT cost floor, centered under A+B teacher prior)
DEFAULT_BITTER_MAX = 0.62     # Hard ceiling on normalized MBON_AV bitter/NO-GO activation
DEFAULT_SWEET_MIN = 0.42      # Minimum normalized MBON_APP sweet/GO activation
TEACHER_PRIOR_SCALE = 0.15    # Maps rules_AB score [0.55..1.0] -> [0.0825..0.150] in R_LABEL_SCALE=2.0 units (+0.165R..+0.30R)

_GRAPH = None


def hl_policy_dir() -> Path:
    d = config.BRAIN_DIR / HL_FLY_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _inv_softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(x.clamp(min=1e-6)))


def graph():
    """Cached non-visual FlyWire sub-connectome (41,756 neurons, real GRN_SWEET / GRN_BITTER / DAN_PAM / DAN_PPL1)."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = SubConnectome(Connectome.load(), exclude=("VISUAL",))
    return _GRAPH


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


def _fin(x: float, default: float = 0.0) -> float:
    return float(x) if math.isfinite(x) else default


def extract_directional_features(b: dict, t: int, j: int, side: int, *, rule_dec: dict | None = None) -> dict:
    """Extract strictly causal, side-aligned ``(sweet, bitter, ctx, veto, ch_triggers, levels)`` at bar ``t``, asset ``j``."""
    s = 1.0 if side > 0 else -1.0
    c = float(b["c_np"][t, j])
    o = float(b["o_np"][t, j])
    h = float(b["h_np"][t, j])
    l = float(b["l_np"][t, j])
    a7 = _fin(b["atr7"][t, j], c * 0.01)
    a14 = _fin(b["atr14"][t, j], a7)
    ar = _fin(b["atr1_atr7"][t, j], 1.0)
    rng_atr14 = (h - l) / max(a14, 1e-12)
    adx_v = _fin(b["adx"][t, j], 0.0)
    ema5 = _fin(b["ema5_s2"][t, j], c)
    ema5_sl = _fin(b["ema5_slope"][t, j], 0.0)
    ema5_flat = abs(ema5_sl) < (0.04 * a7)
    ha_col = int(b["ha_col"][t, j])
    ha_run = int(b["ha_run"][t, j])
    tdi_g = _fin(b["tdi_g"][t, j], 50.0)
    tdi_r = _fin(b["tdi_r"][t, j], 50.0)
    tdi_r_sl = _fin(b["tdi_r_slope"][t, j], 0.0)
    st8_k = _fin(b["st8_k"][t, j], 50.0)
    st8_d = _fin(b["st8_d"][t, j], 50.0)
    hurst_v = _fin(b["hurst"][t, j], 0.5)
    lube_v = _fin(b["lube"][t, j], 0.5)
    poc_v = _fin(b["poc"][t, j], c)
    vwap_z = _fin(b["vwap_z"][t, j], 0.0)
    rv_v = _fin(b["rel_vol"][t, j], 1.0)
    cmf_v = _fin(b["cmf"][t, j], 0.0)
    cvd_v = _fin(b["cvd"][t, j], 0.0)
    strength_v = _fin(b["strength"][t, j], 50.0)
    htf_rsi_b = _fin(b["htf_rsi_bias"][t, j], 0.0)
    htf_ema_b = _fin(b["htf_ema_bias"][t, j], 0.0)
    btc_lead_v = _fin(b["btc_lead"][t, j], 0.0)
    st_dir = int(b["st_dir"][t, j])
    pmax_dir = int(b["pmax_dir"][t, j])
    ssl_dir = int(b["ssl_dir"][t, j])
    hma_v = _fin(b["hma_line"][t, j], c)
    ichi_ok = bool(b["ichi_above"][t, j]) if side > 0 else bool(b["ichi_below"][t, j])
    sqz_momo = _fin(b["sqz_momo"][t, j], 0.0)
    sqz_momo_norm = sqz_momo / max(a14, 1e-12)
    sqz_fired = bool(b["sqz_fired"][t, j])
    sqz_up = bool(b["sqz_momo_up"][t, j])
    e_pow = _fin(b["elder_bull"][t, j], 0.0) if side > 0 else -_fin(b["elder_bear"][t, j], 0.0)
    smc_tr = int(b["smc_trend"][t, j])
    sw_l = _fin(b["sweep_low"][t, j], 0.0) > 0
    sw_h = _fin(b["sweep_high"][t, j], 0.0) > 0
    fund_1h = _fin(b["f_np"][t, j], 0.0)
    tp1_bps = (a7 / max(c, 1e-12)) * 1e4

    # Layer-1 hard biological/risk vetoes (matching rules_engine.py verbatim)
    vetos: list[str] = []
    if rng_atr14 > 2.0:
        vetos.append("wide_blowoff_candle(>2xATR14)")
    if (adx_v < 18.0) and ema5_flat and (not sqz_fired) and (not sw_l) and (not sw_h):
        vetos.append("chop_flat(ADX<18&5EMA_flat)")
    if tp1_bps < 28.0:
        vetos.append(f"atr7_too_tight({tp1_bps:.0f}bps<28)")

    # Channel eligibility cues (aligned with proven 1D winners B_squeeze_reclaim and A_tms_apb_tdi)
    poc_blocked = (poc_v > c and (poc_v - c) < 0.5 * a14) if side > 0 else (poc_v < c and (c - poc_v) < 0.5 * a14)
    in_zone = (bool(b["in_bull_ob"][t, j]) or bool(b["in_bull_fvg"][t, j]) or bool(b["reload_long"][t, j])) if side > 0 else (bool(b["in_bear_ob"][t, j]) or bool(b["in_bear_fvg"][t, j]) or bool(b["reload_short"][t, j]))
    bos_choch = (bool(b["bos_up"][t, j]) or bool(b["choch_up"][t, j])) if side > 0 else (bool(b["bos_dn"][t, j]) or bool(b["choch_dn"][t, j]))
    opp_smc = (bool(b["choch_dn"][t, j]) or bool(b["bos_dn"][t, j])) if side > 0 else (bool(b["choch_up"][t, j]) or bool(b["bos_up"][t, j]))
    tdi_cross_same = bool(b["tdi_cross_up"][t, j] or b["tdi_mbl_up"][t, j]) if side > 0 else bool(b["tdi_cross_dn"][t, j] or b["tdi_mbl_dn"][t, j])
    tdi_cross_opp = bool(b["tdi_cross_dn"][t, j] or b["tdi_hook_dn"][t, j]) if side > 0 else bool(b["tdi_cross_up"][t, j] or b["tdi_hook_up"][t, j])
    st_flip_opp = bool(b["st_flip_dn"][t, j]) if side > 0 else bool(b["st_flip_up"][t, j])
    rev_pat = bool(b["prev_bull_pat"][t, j]) if side > 0 else bool(b["prev_bear_pat"][t, j])

    # Canonical A+B teacher decision (single code path shared with rules_engine.py — zero duplicated trigger math!)
    asset_name = b["cols"][j]
    rd = rule_dec if rule_dec is not None else evaluate_bar_decisions(b, t, playbooks=CHANNELS).get(asset_name, {})
    r_side = int(rd.get("side") or 0)
    r_pb = str(rd.get("playbook") or "")
    r_score = float(rd.get("score") or 0.0)
    trig_b = (r_side == side) and ("squeeze_reclaim_trend" in r_pb)
    trig_a = (r_side == side) and ("tms_apb_tdi" in r_pb)
    teacher_prior = (TEACHER_PRIOR_SCALE * r_score) if (trig_a or trig_b) else 0.0

    opp_conflict = int(
        (s * st_dir < 0 and s * pmax_dir < 0 and (s * cmf_v < -0.05))
        or ((s * (tdi_g - tdi_r) < -3.0) and (ha_col * side < 0))
    )

    # 18 Sweet (GO) labeled-line features ∈ [0, 1]
    x_sweet = np.array([
        1.0 if (sqz_fired and s * sqz_momo > 0) else 0.0,
        min(max(s * sqz_momo_norm, 0.0), 3.0) / 3.0,
        1.0 if ((s * sqz_momo > 0) and (sqz_up if side > 0 else not sqz_up)) else 0.0,
        1.0 if s * st_dir > 0 else 0.0,
        1.0 if s * pmax_dir > 0 else 0.0,
        min(max(s * (c - hma_v) / max(a14, 1e-12), 0.0), 3.0) / 3.0,
        1.0 if s * ssl_dir > 0 else 0.0,
        1.0 if ichi_ok else 0.0,
        min(max(s * cmf_v * 2.5, 0.0), 1.0),
        min(max(s * cvd_v * 2.5, 0.0), 1.0),
        min(max(e_pow / max(a14, 1e-12), 0.0), 1.0),
        min(max(s * vwap_z / 2.5, 0.0), 1.0),
        min(max((rv_v - 1.0) / 1.5, 0.0), 1.0),
        1.0 if (ha_col * side > 0 and ha_run in (1, 2, 3)) else 0.0,
        min(max(s * (tdi_g - tdi_r) / 15.0, 0.0), 1.0) * (1.0 if s * tdi_r_sl >= -0.05 else 0.5),
        0.5 * (1.0 if s * htf_rsi_b > 0 else 0.0) + 0.5 * (1.0 if s * htf_ema_b > 0 else 0.0),
        min(1.0, (0.5 if s * smc_tr > 0 else 0.0) + (0.25 if in_zone else 0.0) + (0.25 if bos_choch else 0.0)),
        min(max((0.35 - lube_v) / 0.35, 0.0), 1.0) if s * st_dir > 0 else 0.0,
    ], dtype=np.float32)

    # 16 Bitter (NO-GO / veto) labeled-line features ∈ [0, 1]
    x_bitter = np.array([
        1.0 if ema5_flat else max(0.0, min(1.0, (0.08 - abs(ema5_sl) / max(a7, 1e-12)) / 0.08)),
        min(max((20.0 - adx_v) / 12.0, 0.0), 1.0),
        min(max((0.50 - hurst_v) / 0.15, 0.0), 1.0),
        min(max((0.0040 - a7 / max(c, 1e-12)) / 0.0020, 0.0), 1.0),
        min(max((rng_atr14 - 1.5) / 1.0, 0.0), 1.0),
        min(max((ha_run - 3.0) / 3.0, 0.0), 1.0) if ha_col * side > 0 else 0.0,
        1.0 if poc_blocked else 0.0,
        0.5 * (1.0 if s * st_dir < 0 else 0.0) + 0.5 * (1.0 if s * pmax_dir < 0 else 0.0),
        max(min(max(-s * cmf_v * 2.5, 0.0), 1.0), min(max(-s * cvd_v * 2.5, 0.0), 1.0)),
        min(max((s * (tdi_g - 50.0) - 18.0) / 15.0, 0.0), 1.0),
        min(max((s * vwap_z - 1.8) / 1.5, 0.0), 1.0),
        min(1.0, (0.45 if tdi_cross_opp else 0.0) + (0.35 if ha_col * side < 0 else 0.0) + (0.35 if opp_smc else 0.0) + (0.35 if st_flip_opp else 0.0)),
        min(max((s * fund_1h * 24.0 * 1e4) / 15.0, 0.0), 1.0),
        min(max((lube_v - 0.55) / 0.35, 0.0), 1.0),
        float(opp_conflict),
        min(max((0.85 - rv_v) / 0.50, 0.0), 1.0),
    ], dtype=np.float32)

    # 8 neutral regime context features clipped [-3, 3]
    x_ctx = np.clip(np.array([
        ((a7 / max(c, 1e-12)) - 0.03) / 0.025,
        (hurst_v - 0.50) / 0.10,
        (adx_v - 22.0) / 12.0,
        math.log(max(rv_v, 0.1)),
        s * (strength_v - 50.0) / 25.0,
        s * btc_lead_v,
        s * (fund_1h * 24.0 * 1e4) / 10.0,
        (lube_v - 0.50) / 0.25,
    ], dtype=np.float32), -3.0, 3.0)

    # Exact ATR-7 trade levels (Britpip7 #6434367)
    sw_lo_v = _fin(b["smc_sl"][t, j], c - 1.5 * a7)
    sw_hi_v = _fin(b["smc_sh"][t, j], c + 1.5 * a7)
    if side > 0:
        sl_dist = min(2.0 * a7, max(1.5 * a7, c - sw_lo_v if sw_lo_v < c else 1.5 * a7))
        stop_px, tp1_px, tp2_px = c - sl_dist, c + 1.0 * a7, c + 2.0 * a7
    else:
        sl_dist = min(2.0 * a7, max(1.5 * a7, sw_hi_v - c if sw_hi_v > c else 1.5 * a7))
        stop_px, tp1_px, tp2_px = c + sl_dist, c - 1.0 * a7, c - 2.0 * a7

    prev_h = _fin(b["h_np"][max(0, t - 1), j], h)
    prev_l = _fin(b["l_np"][max(0, t - 1), j], l)
    aoc_ok = bool((ha_col > 0) and (c > prev_h) and (c > ema5) and (tdi_g > tdi_r) and rng_atr14 <= 2.0) if side > 0 else bool((ha_col < 0) and (c < prev_l) and (c < ema5) and (tdi_g < tdi_r) and rng_atr14 <= 2.0)
    t_long_cands = [x for x in (b["ch_long"][t, j], b["ut_trail"][t, j] if b["ut_dir"][t, j] > 0 else float("nan"), b["grv_trail"][t, j]) if math.isfinite(x) and x < c]
    t_short_cands = [x for x in (b["ch_short"][t, j], b["ut_trail"][t, j] if b["ut_dir"][t, j] < 0 else float("nan"), b["grv_trail"][t, j]) if math.isfinite(x) and x > c]
    trail_px = (max(t_long_cands) if t_long_cands else stop_px) if side > 0 else (min(t_short_cands) if t_short_cands else stop_px)

    # Channel assignment: B (squeeze_reclaim) primary when aligned, else A (tms_apb_tdi)
    ch_idx = 0 if (trig_b or (not trig_a and s * st_dir >= 0)) else 1
    exit_reasons: list[str] = []
    if tdi_cross_opp:
        exit_reasons.append("tdi_crossback_dn" if side > 0 else "tdi_crossback_up")
    if ha_col * side < 0:
        exit_reasons.append("apb_flip_red" if side > 0 else "apb_flip_green")
    if opp_smc:
        exit_reasons.append("opposing_smc_dn" if side > 0 else "opposing_smc_up")
    if st_flip_opp:
        exit_reasons.append("supertrend_flip_dn" if side > 0 else "supertrend_flip_up")

    return {
        "x_sweet": _clip01(x_sweet),
        "x_bitter": _clip01(x_bitter),
        "x_ctx": np.nan_to_num(x_ctx, nan=0.0, posinf=3.0, neginf=-3.0).astype(np.float32),
        "vetos": vetos,
        "trig_b": trig_b,
        "trig_a": trig_a,
        "teacher_prior": float(teacher_prior),
        "channel_idx": ch_idx,
        "channel": CHANNELS[ch_idx],
        "stop_px": float(stop_px),
        "tp1_px": float(tp1_px),
        "tp2_px": float(tp2_px),
        "sl_frac": float(sl_dist / max(c, 1e-12)),
        "atr7": float(a7),
        "trail_px": float(trail_px),
        "exit_reasons": exit_reasons,
        "aoc_ok": aoc_ok,
        "c": c,
        "o": o,
    }


def extract_bundle_dataset(b: dict, *, start_i: int = 40, end_i: int | None = None) -> dict:
    """Vectorized extraction of ``(t_idx, asset_idx, side, x_sweet, x_bitter, x_ctx, veto_mask, trig_b, trig_a, ch_idx, sl_frac)``."""
    n_t = len(b["idx"]) if end_i is None else min(len(b["idx"]), int(end_i))
    n_a = len(b["cols"])
    t_list, j_list, s_list = [], [], []
    xs_list, xb_list, xc_list = [], [], []
    veto_list, tb_list, ta_list, tp_list, ch_list, slf_list = [], [], [], [], [], []
    for t in range(max(40, int(start_i)), n_t):
        bar_decs = evaluate_bar_decisions(b, t, playbooks=CHANNELS)
        for j in range(n_a):
            if not b["valid_np"][t, j]:
                continue
            c = float(b["c_np"][t, j])
            a7 = float(b["atr7"][t, j])
            if not (math.isfinite(c) and c > 0 and math.isfinite(a7) and a7 > 0):
                continue
            rd_j = bar_decs.get(b["cols"][j], {})
            for side in (1, -1):
                fd = extract_directional_features(b, t, j, side, rule_dec=rd_j)
                t_list.append(t)
                j_list.append(j)
                s_list.append(side)
                xs_list.append(fd["x_sweet"])
                xb_list.append(fd["x_bitter"])
                xc_list.append(fd["x_ctx"])
                veto_list.append(bool(fd["vetos"]))
                tb_list.append(bool(fd["trig_b"]))
                ta_list.append(bool(fd["trig_a"]))
                tp_list.append(float(fd["teacher_prior"]))
                ch_list.append(int(fd["channel_idx"]))
                slf_list.append(float(fd["sl_frac"]))
    return {
        "t_idx": np.asarray(t_list, dtype=np.int32),
        "j_idx": np.asarray(j_list, dtype=np.int16),
        "side": np.asarray(s_list, dtype=np.int8),
        "x_sweet": np.stack(xs_list) if xs_list else np.zeros((0, len(SWEET_COLS)), np.float32),
        "x_bitter": np.stack(xb_list) if xb_list else np.zeros((0, len(BITTER_COLS)), np.float32),
        "x_ctx": np.stack(xc_list) if xc_list else np.zeros((0, len(CTX_COLS)), np.float32),
        "veto": np.asarray(veto_list, dtype=bool),
        "trig_b": np.asarray(tb_list, dtype=bool),
        "trig_a": np.asarray(ta_list, dtype=bool),
        "teacher_prior": np.asarray(tp_list, dtype=np.float32),
        "ch_idx": np.asarray(ch_list, dtype=np.int8),
        "sl_frac": np.asarray(slf_list, dtype=np.float32),
    }


def compute_directional_labels(
    b: dict,
    ds: dict,
    *,
    use_maker: bool = True,
    maker_fee: float = 0.00015,
    taker_fee: float = 0.00045,
    adv_sel_bps: float = 1.5,
    half_spread_bps: float = 1.0,
    max_hold_bars: int | None = None,
) -> dict:
    """Compute zero-leakage discrete-event trade outcome labels matching ``rules_engine.py`` exit rules verbatim.

    Returns dict of arrays aligned with ``ds``:
      - ``r_net``   realized net return on notional (NaN if unfilled/incomplete)
      - ``r_norm``  clipped risk-normalized target in ``[-1, +1]`` (``(r_net / sl_frac) / R_LABEL_SCALE``)
      - ``exit_gi`` exact bar index at which the simulated position closed (for purge & dopamine tag capture)
      - ``filled``  whether the entry filled (maker passive touch or taker next-open)
    """
    n_rows = len(ds["t_idx"])
    n_t = len(b["idx"])
    mh = int(b["meta"]["max_hold_bars"] if max_hold_bars is None else max_hold_bars)
    bar_hrs = float(b["meta"]["bar_s"]) / 3600.0
    o_np, h_np, l_np, c_np, f_np = b["o_np"], b["h_np"], b["l_np"], b["c_np"], b["f_np"]
    a7_np = b["atr7"]
    sl_np, sh_np = b["smc_sl"], b["smc_sh"]
    ch_l, ch_s = b["ch_long"], b["ch_short"]
    ut_t, ut_d, grv_t = b["ut_trail"], b["ut_dir"], b["grv_trail"]
    tdi_up, tdi_dn = b["tdi_cross_up"], b["tdi_cross_dn"]
    tdi_hu, tdi_hd = b["tdi_hook_up"], b["tdi_hook_dn"]
    ha_col = b["ha_col"]
    ch_up, ch_dn = b["choch_up"], b["choch_dn"]
    bo_up, bo_dn = b["bos_up"], b["bos_dn"]
    st_up, st_dn = b["st_flip_up"], b["st_flip_dn"]

    in_cost = (maker_fee + adv_sel_bps * 1e-4) if use_maker else (taker_fee + half_spread_bps * 1e-4)
    out_taker = taker_fee + half_spread_bps * 1e-4
    out_maker = maker_fee + adv_sel_bps * 1e-4

    r_net = np.full(n_rows, np.nan, dtype=np.float32)
    r_norm = np.full(n_rows, np.nan, dtype=np.float32)
    exit_gi = np.full(n_rows, -1, dtype=np.int32)
    filled = np.zeros(n_rows, dtype=bool)

    for i in range(n_rows):
        t = int(ds["t_idx"][i])
        j = int(ds["j_idx"][i])
        s = int(ds["side"][i])
        ent_gi = t + 1
        if ent_gi >= n_t or not b["valid_np"][ent_gi, j]:
            continue
        c_prev = float(c_np[t, j])
        o_ent = float(o_np[ent_gi, j])
        if not (math.isfinite(c_prev) and c_prev > 0 and math.isfinite(o_ent) and o_ent > 0):
            continue
        if use_maker:
            touched = (float(l_np[ent_gi, j]) <= c_prev) if s > 0 else (float(h_np[ent_gi, j]) >= c_prev)
            if not touched:
                continue
            entry_px = c_prev
        else:
            entry_px = o_ent
        filled[i] = True

        a7 = _fin(a7_np[t, j], c_prev * 0.01)
        if s > 0:
            sw = _fin(sl_np[t, j], c_prev - 1.5 * a7)
            sl_dist = min(2.0 * a7, max(1.5 * a7, c_prev - sw if sw < c_prev else 1.5 * a7))
            stop_px = entry_px - sl_dist
            tp1_px = entry_px + 1.0 * a7
            tp2_px = entry_px + 2.0 * a7
        else:
            sw = _fin(sh_np[t, j], c_prev + 1.5 * a7)
            sl_dist = min(2.0 * a7, max(1.5 * a7, sw - c_prev if sw > c_prev else 1.5 * a7))
            stop_px = entry_px + sl_dist
            tp1_px = entry_px - 1.0 * a7
            tp2_px = entry_px - 2.0 * a7
        sl_frac = max(sl_dist / entry_px, 0.004)

        rem = 1.0
        tp1_hit = False
        tp2_hit = False
        pnl_frac = -in_cost
        end_gi = min(n_t - 1, ent_gi + mh)
        closed_gi = -1
        censored = False

        for gi in range(ent_gi, end_gi + 1):
            if not b["valid_np"][gi, j]:
                continue
            hi, lo, cl = float(h_np[gi, j]), float(l_np[gi, j]), float(c_np[gi, j])
            # Funding accrued on remaining notional each bar held
            pnl_frac += -s * rem * _fin(f_np[gi, j], 0.0) * bar_hrs
            # Conservative SL-first tie-break
            if (lo <= stop_px) if s > 0 else (hi >= stop_px):
                pnl_frac += rem * (s * (stop_px - entry_px) / entry_px - out_taker)
                rem = 0.0
                closed_gi = gi
                break
            # Stepped TP1 (50% -> SL to BE+fee)
            if (not tp1_hit) and ((hi >= tp1_px) if s > 0 else (lo <= tp1_px)):
                pnl_frac += 0.5 * rem * (s * (tp1_px - entry_px) / entry_px - (out_maker if use_maker else out_taker))
                rem *= 0.5
                tp1_hit = True
                be = entry_px * (1.0 + BE_FEE_BUFFER if s > 0 else 1.0 - BE_FEE_BUFFER)
                stop_px = max(stop_px, be) if s > 0 else min(stop_px, be)
            # Stepped TP2 (50% of remaining -> SL to TP1)
            if tp1_hit and (not tp2_hit) and ((hi >= tp2_px) if s > 0 else (lo <= tp2_px)):
                pnl_frac += 0.5 * rem * (s * (tp2_px - entry_px) / entry_px - (out_maker if use_maker else out_taker))
                rem *= 0.5
                tp2_hit = True
                stop_px = max(stop_px, tp1_px) if s > 0 else min(stop_px, tp1_px)
            # Close-of-bar runner trail tightening & signal invalidation
            if s > 0:
                tc = [x for x in (ch_l[gi, j], ut_t[gi, j] if ut_d[gi, j] > 0 else float("nan"), grv_t[gi, j]) if math.isfinite(x) and x < cl]
                if tc:
                    stop_px = max(stop_px, max(tc))
                inv = bool(tdi_dn[gi, j] or tdi_hd[gi, j] or ha_col[gi, j] < 0 or ch_dn[gi, j] or bo_dn[gi, j] or st_dn[gi, j])
            else:
                tc = [x for x in (ch_s[gi, j], ut_t[gi, j] if ut_d[gi, j] < 0 else float("nan"), grv_t[gi, j]) if math.isfinite(x) and x > cl]
                if tc:
                    stop_px = min(stop_px, min(tc))
                inv = bool(tdi_up[gi, j] or tdi_hu[gi, j] or ha_col[gi, j] > 0 or ch_up[gi, j] or bo_up[gi, j] or st_up[gi, j])
            if inv or gi == end_gi:
                censored = (not inv) and (gi == n_t - 1) and ((gi - ent_gi) < mh)
                pnl_frac += rem * (s * (cl - entry_px) / entry_px - out_taker)
                rem = 0.0
                closed_gi = gi
                break

        if closed_gi >= 0:
            # Skip right-censored labels truncated by end of archive before full horizon or real exit
            if censored:
                continue
            r_net[i] = float(pnl_frac)
            r_norm[i] = float(np.clip((pnl_frac / sl_frac) / R_LABEL_SCALE, -1.0, 1.0))
            exit_gi[i] = int(closed_gi)

    return {"r_net": r_net, "r_norm": r_norm, "exit_gi": exit_gi, "filled": filled}


class HLFlyNet(nn.Module):
    """Real FlyWire non-visual brain with segregated labeled-line ``GRN_SWEET`` (GO) & ``GRN_BITTER`` (NO-GO) inputs.

    Compatible verbatim with ``brain/plastic.py`` ``PlasticBank`` (exposes ``w_km``, ``mask``, ``c``, ``gain``,
    ``mb0``, ``mb1``, ``n_kc``, ``k_active``, ``mbon_stats``, ``learn``, ``read``, ``dev``).
    """

    def __init__(
        self,
        g,
        n_sweet: int = len(SWEET_COLS),
        n_bitter: int = len(BITTER_COLS),
        n_ctx: int = len(CTX_COLS),
        k_steps: int = K_STEPS,
        leak: float = LEAK,
        hidden: int = HIDDEN,
        kc_active: float = KC_ACTIVE,
        n_strategies: int = len(CHANNELS),
        scale: float = SCALE,
        dropout: float = DROPOUT,
        device=None,
    ):
        super().__init__()
        dev = torch.device(device) if device else g.device
        self.N = int(g.N)
        self.k_steps = int(k_steps)
        self.leak = float(leak)
        self.n_sweet, self.n_bitter, self.n_ctx = int(n_sweet), int(n_bitter), int(n_ctx)
        self.obs_dim = self.n_sweet + self.n_bitter + self.n_ctx
        self.hidden = int(hidden)
        self.kc_active = float(kc_active)
        self.scale = float(scale)

        # Frozen real FlyWire connectome graph (prevents overfitting 2.6M edges on daily histories!)
        self.register_buffer("pre", g.indices[1].to(dev))
        self.register_buffer("post", g.indices[0].to(dev))
        vals = g.values_raw.float()
        self.register_buffer("sign", torch.sign(vals).to(dev))
        s = float(getattr(g, "s", 0.0) or 0.0) or 0.99 / float(getattr(g, "spectral_radius_raw", None) or 2788.0)
        self.register_buffer("w_graph", (vals.abs() * s).to(dev))
        self.register_buffer("gain", torch.ones(self.N, device=dev))
        self.register_buffer("bias", torch.zeros(self.N, device=dev))

        # Segregated sensory receptor populations (labeled lines!)
        self.register_buffer("sweet_rows", torch.arange(*g.pop_ranges["GRN_SWEET"], device=dev, dtype=torch.long))
        self.register_buffer("bitter_rows", torch.arange(*g.pop_ranges["GRN_BITTER"], device=dev, dtype=torch.long))
        ctx_parts = [torch.arange(*g.pop_ranges[p], device=dev, dtype=torch.long) for p in CTX_POPS if p in g.pop_ranges]
        self.register_buffer("ctx_rows", torch.cat(ctx_parts))
        self.register_buffer("eff_rows", torch.arange(*g.pop_ranges[EFFERENT_POP], device=dev, dtype=torch.long))

        # Mushroom body block (KC -> MBON_APP / MBON_AV / MBON_OTHER)
        (self.kc0, self.kc1) = g.pop_ranges["KC"]
        self.mb0 = g.pop_ranges["MBON_APP"][0]
        self.mb1 = g.pop_ranges["MBON_OTHER"][1]
        self.n_kc = self.kc1 - self.kc0
        self.n_mbon = self.mb1 - self.mb0
        self.n_app = g.pop_ranges["MBON_APP"][1] - g.pop_ranges["MBON_APP"][0]
        self.n_av = g.pop_ranges["MBON_AV"][1] - g.pop_ranges["MBON_AV"][0]
        self.k_active = max(1, int(round(kc_active * self.n_kc)))

        M = g.M_KM.bool()
        ki, mj = torch.nonzero(M, as_tuple=True)
        self.register_buffer("mask", M.to(dev))
        self.register_buffer("km_kc", ki.to(dev))
        self.register_buffer("km_mbon", mj.to(dev))
        w_km0 = g.W_KM0.float()
        s_km = getattr(g, "s_km", None)
        if s_km is not None and float(s_km) > 0:
            deg = M.float().sum(0).clamp(min=1.0)
            w_init = w_km0[ki, mj] * (float(s_km) / torch.sqrt(deg[mj]))
        else:
            w_init = w_km0[ki, mj] * KM_INIT_SCALE
        self.theta_km = nn.Parameter(_inv_softplus(w_init).to(dev))

        # Signed valence readout: MBON_APP (+, sweet/GO), MBON_AV (-, bitter/NO-GO), MBON_OTHER locked at 0
        # so net_score = teacher_prior + (sweet_raw - bitter_raw) identically in BOTH decompose_scores & PlasticBank!
        c_sign = torch.zeros(self.n_mbon)
        c_sign[:self.n_app] = 1.0
        c_sign[self.n_app:self.n_app + self.n_av] = -1.0
        self.register_buffer("c_sign", c_sign.to(dev))
        self.rho = nn.Parameter(torch.full((self.n_mbon,), float(_inv_softplus(torch.tensor(C_INIT))), device=dev))
        self.register_buffer("c_free", torch.zeros(self.n_mbon, device=dev))

        # Non-negative labeled-line sensory input weights for sweet & bitter (monotonic excitation!)
        sw_init = torch.full((len(self.sweet_rows), self.n_sweet), 0.35 / math.sqrt(self.n_sweet), device=dev)
        bt_init = torch.full((len(self.bitter_rows), self.n_bitter), 0.40 / math.sqrt(self.n_bitter), device=dev)
        self.theta_sweet = nn.Parameter(_inv_softplus(sw_init + 0.05 * torch.rand_like(sw_init)))
        self.theta_bitter = nn.Parameter(_inv_softplus(bt_init + 0.05 * torch.rand_like(bt_init)))
        self.w_ctx = nn.Parameter(torch.randn(len(self.ctx_rows), self.n_ctx, device=dev) / math.sqrt(max(self.n_ctx, 1)) * 0.5)

        n_eff = len(self.eff_rows)
        self.eff_norm = nn.BatchNorm1d(n_eff).to(dev)
        self.mb_norm = nn.BatchNorm1d(self.n_mbon, affine=False).to(dev)
        self.dec = nn.Sequential(
            nn.Linear(n_eff, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        ).to(dev)
        self.n_strategies = int(n_strategies)
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(self.n_strategies)]).to(dev)

        # Real FlyWire DAN_PAM / DAN_PPL1 compartment assignment across strategies
        comp = getattr(g, "mbon_compartment", None)
        learn, read = assign_channels(comp if comp is not None else None, g.W_KM0.float().sum(0).numpy(), c_sign.numpy(), self.n_strategies)
        self.register_buffer("learn", torch.as_tensor(learn).to(dev))
        self.register_buffer("read", torch.as_tensor(read).to(dev))
        self.dev = dev

    @property
    def c(self) -> torch.Tensor:
        return torch.where(self.c_sign != 0, self.c_sign * Fn.softplus(self.rho), self.c_free)

    def batch_rows(self, ceiling: int = 1024, training: bool = False) -> int:
        return brain_device.rows_for(int(self.pre.numel()), self.N, self.dev, ceiling=ceiling, training=training)

    def w_km(self) -> torch.Tensor:
        W = torch.zeros(self.n_kc, self.n_mbon, device=self.dev)
        W[self.km_kc, self.km_mbon] = Fn.softplus(self.theta_km)
        return W

    def mbon_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mb_norm.running_mean, torch.sqrt(self.mb_norm.running_var + self.mb_norm.eps)

    def _kwta(self, h: torch.Tensor) -> torch.Tensor:
        kc = torch.relu(h[self.kc0:self.kc1])
        thr = kc.topk(self.k_active, dim=0).values[-1:]
        kc = torch.where(kc >= thr, kc, torch.zeros_like(kc))
        return torch.cat([h[:self.kc0], kc, h[self.kc1:]], 0)

    def _propagate(
        self,
        xs: torch.Tensor,
        xb: torch.Tensor,
        xc: torch.Tensor,
        D: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = xs.shape[0]
        I_in = torch.zeros(self.N, B, device=self.dev)
        I_in.index_copy_(0, self.sweet_rows, Fn.softplus(self.theta_sweet) @ xs.T)
        I_in.index_copy_(0, self.bitter_rows, Fn.softplus(self.theta_bitter) @ xb.T)
        I_in.index_copy_(0, self.ctx_rows, self.w_ctx @ xc.T)

        w = self.sign * self.w_graph
        wkm = Fn.softplus(self.theta_km)
        if D is not None:
            wkm = (wkm + (D.to(self.dev) * self.mask)[self.km_kc, self.km_mbon]).clamp(min=0.0)
        mb_rows = self.mb0 + self.km_mbon
        kc_rows = self.kc0 + self.km_kc

        h = torch.zeros(self.N, B, device=self.dev)
        k = u = None
        for step in range(self.k_steps):
            msg = torch.zeros_like(h).index_add(0, self.post, h.index_select(0, self.pre) * w[:, None])
            msg = msg.index_add(0, mb_rows, h.index_select(0, kc_rows) * wkm[:, None])
            pre_act = self.leak * h + self.gain[:, None] * msg + self.bias[:, None] + I_in
            if step == self.k_steps - 1:
                k = h[self.kc0:self.kc1]
                u = pre_act[self.mb0:self.mb1]
            h = self._kwta(torch.tanh(pre_act))
        return h, k, u

    def forward_parts_all_h(
        self,
        xs: torch.Tensor,
        xb: torch.Tensor,
        xc: torch.Tensor,
        D: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, k, u = self._propagate(xs, xb, xc, D=D)
        z = self.dec(self.eff_norm(h.index_select(0, self.eff_rows).T))
        return torch.cat([hd(z) for hd in self.heads], dim=1), u.T, k.T, h.T

    def decompose_scores(
        self,
        y_dn: torch.Tensor,
        u0: torch.Tensor,
        k: torch.Tensor,
        ch_idx: torch.Tensor,
        D: torch.Tensor | None = None,
        use_running_stats: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Return ``net_score``, ``sweet_score`` ∈ (0,1), ``bitter_score`` ∈ (0,1), ``sweet_raw``, ``bitter_raw``."""
        u = u0 if D is None else u0 + self.gain[self.mb0:self.mb1] * (k @ (D.to(self.dev) * self.mask))
        tu = torch.tanh(u)
        if use_running_stats:
            z = Fn.batch_norm(tu, self.mb_norm.running_mean.detach(), self.mb_norm.running_var.detach(), None, None, False, 0.0, self.mb_norm.eps)
        else:
            z = self.mb_norm(tu)
        rm = self.read[ch_idx].float()
        c = self.c
        na, nv = self.n_app, self.n_av
        sweet_raw = ((z[:, :na] * rm[:, :na]) @ c[:na]) / self.scale
        bitter_raw = ((z[:, na:na + nv] * rm[:, na:na + nv]) @ (-c[na:na + nv])) / self.scale
        net = (y_dn / self.scale) + sweet_raw - bitter_raw
        return {
            "net_score": net,
            "sweet_raw": sweet_raw,
            "bitter_raw": bitter_raw,
            "sweet_score": torch.sigmoid(3.0 * sweet_raw),
            "bitter_score": torch.sigmoid(3.0 * bitter_raw),
        }

    def param_groups(self, lr_km: float = 2e-4, lr_head: float = 1e-3, lr_grn: float = 3e-3) -> list[dict]:
        km = [self.theta_km]
        grn = [self.theta_sweet, self.theta_bitter]
        ids = {id(p) for p in km + grn}
        return [
            {"params": km, "lr": lr_km, "weight_decay": 1e-3},
            {"params": grn, "lr": lr_grn, "weight_decay": 1e-2},
            {"params": [p for p in self.parameters() if id(p) not in ids], "lr": lr_head, "weight_decay": 5e-2},
        ]


@dataclass
class HLFlyModel:
    """Packaged segregated Hyperliquid Fly with research-calibrated Sweet/Bitter execution thresholds."""
    net: HLFlyNet
    assets: list[str]
    timeframe: str = "1D"
    channels: tuple[str, ...] = CHANNELS
    theta_exec: dict[str, float] = field(default_factory=lambda: {c: DEFAULT_THETA_EXEC for c in CHANNELS})
    bitter_max: dict[str, float] = field(default_factory=lambda: {c: DEFAULT_BITTER_MAX for c in CHANNELS})
    sweet_min: float = DEFAULT_SWEET_MIN
    use_aoc: bool = True
    use_maker: bool = True
    kelly_frac: float = 0.50
    max_asset_w: float = 0.25
    max_gross_lev: float = 1.50
    max_abs_beta: float = 0.35
    cvar_99_limit: float = 0.05
    max_hold_bars: int = 20
    plastic_init: dict = field(default_factory=dict)
    deployable: bool = False
    reason: str = ""
    metrics: dict = field(default_factory=dict)
    family: str = HL_FLY_FAMILY

    @torch.no_grad()
    def parts_and_h(
        self,
        xs: np.ndarray,
        xb: np.ndarray,
        xc: np.ndarray,
        D: torch.Tensor | None = None,
        batch: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.net.eval()
        dev = self.net.dev
        bs = batch or self.net.batch_rows(ceiling=512)
        n = len(xs)
        ys, us, ks, hs = [], [], [], []
        for i in range(0, n, bs):
            ts = torch.as_tensor(xs[i:i + bs], dtype=torch.float32, device=dev)
            tb = torch.as_tensor(xb[i:i + bs], dtype=torch.float32, device=dev)
            tc = torch.as_tensor(xc[i:i + bs], dtype=torch.float32, device=dev)
            y, u, k, h = self.net.forward_parts_all_h(ts, tb, tc, D=D)
            ys.append(y)
            us.append(u)
            ks.append(k)
            hs.append(h)
        return torch.cat(ys), torch.cat(us), torch.cat(ks), torch.cat(hs)

    @torch.no_grad()
    def score_batch(
        self,
        xs: np.ndarray,
        xb: np.ndarray,
        xc: np.ndarray,
        ch_idx: np.ndarray,
        D: torch.Tensor | None = None,
        batch: int | None = None,
    ) -> dict[str, np.ndarray]:
        self.net.eval()
        if len(xs) == 0:
            z = np.zeros(0, dtype=np.float32)
            return {"net_score": z, "sweet_score": z, "bitter_score": z, "sweet_raw": z, "bitter_raw": z}
        y, u, k, _ = self.parts_and_h(xs, xb, xc, D=None, batch=batch)
        ci = torch.as_tensor(ch_idx, dtype=torch.long, device=y.device)
        y_sel = y[torch.arange(len(ci), device=y.device), ci]
        d = self.net.decompose_scores(y_sel, u, k, ci, D=D, use_running_stats=True)
        return {kk: vv.float().cpu().numpy() for kk, vv in d.items()}

    def predict_live_decisions(
        self,
        panel,
        *,
        as_of=None,
        D: torch.Tensor | None = None,
        cost_floor_bps: float = 6.0,
    ) -> tuple[dict[str, dict], dict]:
        """Run the canonical Sweet/Bitter Go/No-Go gate on the latest completed bar of ``panel``."""
        import pandas as pd

        if self.timeframe == "4h":
            work = panel
            if as_of is not None and not panel.empty:
                cutoff = pd.Timestamp(as_of)
                cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
                work = panel.copy()
                work["ts"] = pd.to_datetime(work["ts"], utc=True)
                work = work[(work["ts"] + pd.Timedelta("4h")) <= cutoff]
            mats = _pivot_ohlcv(work)
        else:
            mats = resample_panel_ohlcv(panel, self.timeframe, as_of=as_of, drop_incomplete=(as_of is not None))
        b = compute_rules_bundle(mats, timeframe=self.timeframe)
        t_last = len(b["idx"]) - 1
        if t_last < 40:
            raise RuntimeError(f"insufficient {self.timeframe} bars ({t_last + 1}) for HL Fly")

        rows_meta = []
        xs_l, xb_l, xc_l, ch_l, tp_l = [], [], [], [], []
        bar_decs = evaluate_bar_decisions(b, t_last, playbooks=CHANNELS)
        for j, asset in enumerate(b["cols"]):
            if not b["valid_np"][t_last, j]:
                continue
            c = float(b["c_np"][t_last, j])
            a7 = float(b["atr7"][t_last, j])
            if not (math.isfinite(c) and c > 0 and math.isfinite(a7) and a7 > 0):
                continue
            rd_j = bar_decs.get(asset, {})
            for side in (1, -1):
                fd = extract_directional_features(b, t_last, j, side, rule_dec=rd_j)
                rows_meta.append((asset, side, fd))
                xs_l.append(fd["x_sweet"])
                xb_l.append(fd["x_bitter"])
                xc_l.append(fd["x_ctx"])
                ch_l.append(fd["channel_idx"])
                tp_l.append(fd["teacher_prior"])

        out: dict[str, dict] = {}
        h_mean = None
        if xs_l:
            xs_a, xb_a, xc_a, ch_a = np.stack(xs_l), np.stack(xb_l), np.stack(xc_l), np.asarray(ch_l, dtype=np.int64)
            tp_a = np.asarray(tp_l, dtype=np.float32)
            _y_unused, u, k, h = self.parts_and_h(xs_a, xb_a, xc_a, D=None)
            with torch.no_grad():
                ci = torch.as_tensor(ch_a, dtype=torch.long, device=u.device)
                # Teacher-gated residual score: y_dn = teacher_prior * SCALE (matches PlasticBank & fly_replay verbatim!)
                y_sel = torch.as_tensor(tp_a * self.net.scale, dtype=torch.float32, device=u.device)
                sc = self.net.decompose_scores(y_sel, u, k, ci, D=D, use_running_stats=True)
                net_np = sc["net_score"].float().cpu().numpy()
                sw_np = sc["sweet_score"].float().cpu().numpy()
                bt_np = sc["bitter_score"].float().cpu().numpy()
                y_cpu = y_sel.float().cpu().numpy()
                u_cpu = u.float().cpu().numpy()
                k_cpu = k.float().cpu().numpy()
                h_mean = h.mean(0).float().cpu().numpy()

            by_asset: dict[str, list[dict]] = {}
            for i, (asset, side, fd) in enumerate(rows_meta):
                ch_name = fd["channel"]
                thr = float(self.theta_exec.get(ch_name, DEFAULT_THETA_EXEC))
                b_max = float(self.bitter_max.get(ch_name, DEFAULT_BITTER_MAX))
                net_v, sw_v, bt_v = float(net_np[i]), float(sw_np[i]), float(bt_np[i])
                exp_bps = net_v * R_LABEL_SCALE * fd["sl_frac"] * 1e4
                blocked = list(fd["vetos"])
                if not (fd["trig_a"] or fd["trig_b"]):
                    blocked.append("no_AB_teacher_trigger")
                if bt_v > b_max:
                    blocked.append(f"bitter_veto({bt_v:.2f}>{b_max:.2f})")
                if sw_v < self.sweet_min:
                    blocked.append(f"sweet_low({sw_v:.2f}<{self.sweet_min:.2f})")
                if sw_v <= bt_v:
                    blocked.append(f"bitter_dominates({bt_v:.2f}>={sw_v:.2f})")
                if net_v < thr:
                    blocked.append(f"below_exec_thr({net_v:+.3f}<{thr:+.3f})")
                if exp_bps < cost_floor_bps:
                    blocked.append(f"below_cost_floor({exp_bps:.1f}bps<{cost_floor_bps:.1f})")
                go = len(blocked) == 0
                by_asset.setdefault(asset, []).append({
                    "side": side, "go": go, "net_score": net_v, "sweet_score": sw_v, "bitter_score": bt_v,
                    "exp_bps": exp_bps, "threshold": thr, "bitter_max": b_max, "blocked": blocked,
                    "fd": fd, "y_dn": float(y_cpu[i]), "u0": u_cpu[i], "k": k_cpu[i],
                })

            for asset, cands in by_asset.items():
                gos = [x for x in cands if x["go"]]
                l_c = next((x for x in cands if x["side"] == 1), None)
                s_c = next((x for x in cands if x["side"] == -1), None)
                aoc_l = bool(l_c["fd"]["aoc_ok"]) if l_c else False
                aoc_s = bool(s_c["fd"]["aoc_ok"]) if s_c else False
                if len(gos) == 2:
                    best = max(cands, key=lambda x: x["net_score"])
                    fd = best["fd"]
                    out[asset] = {
                        "decision": "NO_GO", "side": 0, "channel": fd["channel"], "channel_idx": fd["channel_idx"],
                        "sweet_score": round(best["sweet_score"], 4), "bitter_score": round(best["bitter_score"], 4),
                        "net_score": round(best["net_score"], 4), "exp_bps": round(best["exp_bps"], 1),
                        "threshold": round(best["threshold"], 4), "bitter_max": round(best["bitter_max"], 4),
                        "blocked_by": ["conflicting_directions(GO_LONG&GO_SHORT)"], "entry_reasons": [],
                        "stop_px": fd["stop_px"], "tp1_px": fd["tp1_px"], "tp2_px": fd["tp2_px"],
                        "atr7": fd["atr7"], "sl_frac": fd["sl_frac"], "aoc_ok": False,
                        "aoc_long": aoc_l, "aoc_short": aoc_s,
                        "long_exit_reasons": l_c["fd"]["exit_reasons"] if l_c else [],
                        "short_exit_reasons": s_c["fd"]["exit_reasons"] if s_c else [],
                        "trail_long": l_c["fd"]["trail_px"] if l_c else fd["stop_px"],
                        "trail_short": s_c["fd"]["trail_px"] if s_c else fd["stop_px"],
                    }
                    continue
                chosen = gos[0] if gos else max(cands, key=lambda x: x["net_score"])
                fd = chosen["fd"]
                dec = ("GO_LONG" if chosen["side"] > 0 else "GO_SHORT") if chosen["go"] else "NO_GO"
                out[asset] = {
                    "decision": dec, "side": int(chosen["side"]) if chosen["go"] else 0,
                    "cand_side": int(chosen["side"]),
                    "channel": fd["channel"], "channel_idx": int(fd["channel_idx"]),
                    "sweet_score": round(chosen["sweet_score"], 4), "bitter_score": round(chosen["bitter_score"], 4),
                    "net_score": round(chosen["net_score"], 4), "exp_bps": round(chosen["exp_bps"], 1),
                    "threshold": round(chosen["threshold"], 4), "bitter_max": round(chosen["bitter_max"], 4),
                    "blocked_by": [] if chosen["go"] else chosen["blocked"],
                    "entry_reasons": [f"sweet={chosen['sweet_score']:.2f}>bitter={chosen['bitter_score']:.2f}", f"net={chosen['net_score']:+.3f}>={chosen['threshold']:+.3f}", fd["channel"]] if chosen["go"] else [],
                    "stop_px": fd["stop_px"], "tp1_px": fd["tp1_px"], "tp2_px": fd["tp2_px"],
                    "atr7": fd["atr7"], "sl_frac": fd["sl_frac"], "aoc_ok": bool(fd["aoc_ok"]),
                    "aoc_long": aoc_l, "aoc_short": aoc_s,
                    "long_exit_reasons": l_c["fd"]["exit_reasons"] if l_c else [],
                    "short_exit_reasons": s_c["fd"]["exit_reasons"] if s_c else [],
                    "trail_long": l_c["fd"]["trail_px"] if l_c else fd["stop_px"],
                    "trail_short": s_c["fd"]["trail_px"] if s_c else fd["stop_px"],
                    "x_sweet": fd["x_sweet"], "x_bitter": fd["x_bitter"], "x_ctx": fd["x_ctx"],
                    "teacher_prior": float(fd["teacher_prior"]),
                    "y_dn": chosen["y_dn"], "u0": chosen["u0"], "k": chosen["k"],
                }

        epoch = pd.Timestamp("1970-01-01T00:00:00Z")
        bar_key = int((b["idx"][t_last] - epoch) // pd.Timedelta(seconds=int(b["meta"]["bar_s"])))
        meta = {
            "bar_ts": b["idx"][t_last].isoformat(),
            "bar_key": bar_key,
            "timeframe": self.timeframe,
            "n_go": sum(1 for d in out.values() if d["side"] != 0),
            "n_assets": len(out),
            "h_mean": h_mean,
            "connectome_file": getattr(graph(), "path", None) and graph().path.name,
        }
        return out, meta


def _to_safe_primitives(obj):
    """Recursively convert numpy/Path scalars into weights_only-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_safe_primitives(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_safe_primitives(v) for v in obj]
    return str(obj)


def save_bootstrap(fly: HLFlyModel, info: dict, *, run_id: str | None = None) -> tuple[Path, int]:
    """Persist segregated HL fly bootstrap checkpoint + ``brain_snapshots`` row (kind='hl_fly_selector')."""
    import hashlib
    import json

    d = hl_policy_dir()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = d / f"{HL_FLY_PREFIX}_{fly.timeframe}_{stamp}.pt"
    payload = {
        "kind": HL_FLY_KIND,
        "version": HL_FLY_VERSION,
        "state_dict": {k: v.detach().cpu() for k, v in fly.net.state_dict().items()},
        "assets": list(fly.assets),
        "timeframe": fly.timeframe,
        "channels": list(fly.channels),
        "rules": {c: {"hold_min": TF_META[fly.timeframe]["bar_minutes"] * fly.max_hold_bars} for c in fly.channels},
        "theta_exec": {str(k): float(v) for k, v in fly.theta_exec.items()},
        "bitter_max": {str(k): float(v) for k, v in fly.bitter_max.items()},
        "sweet_min": float(fly.sweet_min),
        "use_aoc": bool(fly.use_aoc),
        "use_maker": bool(fly.use_maker),
        "kelly_frac": float(fly.kelly_frac),
        "max_asset_w": float(fly.max_asset_w),
        "max_gross_lev": float(fly.max_gross_lev),
        "max_abs_beta": float(fly.max_abs_beta),
        "cvar_99_limit": float(fly.cvar_99_limit),
        "max_hold_bars": int(fly.max_hold_bars),
        "plastic_init": _to_safe_primitives(fly.plastic_init),
        "deployable": bool(fly.deployable),
        "reason": str(fly.reason),
        "metrics": _to_safe_primitives(info),
    }
    model_io.torch_save(payload, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with transaction() as conn:
        row = conn.execute(
            """INSERT INTO brain_snapshots (run_id, kind, path, sha256, note)
               VALUES (%s, %s, %s, %s, %s) RETURNING id""",
            (run_id, HL_FLY_KIND, str(path), sha, json.dumps({"version": HL_FLY_VERSION, "timeframe": fly.timeframe, "deployable": bool(fly.deployable), "theta_exec": fly.theta_exec, "bitter_max": fly.bitter_max, "metrics": info}, default=str)),
        ).fetchone()
    return path, int(row["id"])


def load_bootstrap(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    allow_root: Path | None = None,
    g=None,
    device=None,
) -> HLFlyModel:
    """Load an HL fly bootstrap checkpoint strictly contained within ``config.BRAIN_DIR`` with mandatory SHA-256 verification."""
    if not expected_sha256 or not isinstance(expected_sha256, str) or not expected_sha256.strip():
        raise model_io.UnsafeModel(f"{Path(path).name}: load_bootstrap requires non-empty expected_sha256")
    brain_root = Path(config.BRAIN_DIR).resolve(strict=False)
    if allow_root is None:
        root = config.BRAIN_DIR
    else:
        cand_root = Path(allow_root).resolve(strict=False)
        if not cand_root.is_relative_to(brain_root):
            raise model_io.UnsafeModel(f"{allow_root}: allow_root escapes config.BRAIN_DIR ({brain_root})")
        root = cand_root
    d = model_io.torch_load(path, expected_sha256=expected_sha256, allow_root=root)
    gg = g if g is not None else graph()
    dev = torch.device(device) if device is not None else brain_device.resolve()
    net = HLFlyNet(gg, n_strategies=len(d.get("channels") or CHANNELS), device=dev)
    net.load_state_dict(d["state_dict"], strict=True)
    net.eval()
    return HLFlyModel(
        net=net,
        assets=list(d.get("assets") or []),
        timeframe=str(d.get("timeframe") or "1D"),
        channels=tuple(d.get("channels") or CHANNELS),
        theta_exec=dict(d.get("theta_exec") or {c: DEFAULT_THETA_EXEC for c in CHANNELS}),
        bitter_max=dict(d.get("bitter_max") or {c: DEFAULT_BITTER_MAX for c in CHANNELS}),
        sweet_min=float(d.get("sweet_min") if d.get("sweet_min") is not None else DEFAULT_SWEET_MIN),
        use_aoc=bool(d.get("use_aoc", True)),
        use_maker=bool(d.get("use_maker", True)),
        kelly_frac=float(d.get("kelly_frac", 0.50)),
        max_asset_w=float(d.get("max_asset_w", 0.25)),
        max_gross_lev=float(d.get("max_gross_lev", 1.50)),
        max_abs_beta=float(d.get("max_abs_beta", 0.35)),
        cvar_99_limit=float(d.get("cvar_99_limit", 0.05)),
        max_hold_bars=int(d.get("max_hold_bars", 20)),
        plastic_init=dict(d.get("plastic_init") or {}),
        deployable=bool(d.get("deployable", False)),
        reason=str(d.get("reason") or ""),
        metrics=dict(d.get("metrics") or {}),
    )


def latest_bootstrap(*, require_deployable: bool = False) -> tuple[int, Path, dict] | None:
    import json
    from ..db.queries import q

    rows = q("SELECT id, path, sha256, note FROM brain_snapshots WHERE kind = %s ORDER BY id DESC LIMIT 15", (HL_FLY_KIND,))
    for r in rows:
        p = Path(r["path"] or "")
        if not p.is_file():
            continue
        note = r.get("note")
        try:
            meta = note if isinstance(note, dict) else json.loads(note or "{}")
        except (ValueError, TypeError):
            meta = {}
        if meta.get("version") != HL_FLY_VERSION:
            continue
        if require_deployable and not meta.get("deployable"):
            continue
        if r.get("sha256"):
            meta = dict(meta)
            meta["sha256"] = str(r["sha256"])
        return int(r["id"]), p, meta
    return None
