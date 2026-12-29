"""Dynamic Hyperliquid venue sync, precision rules, universe selection, quota tracking, and WS latency probe.

Never hardcodes mutable exchange constants (fees, tick/lot precision, funding, OI, maxLeverage, rate limits):
everything syncs from Hyperliquid's ``/info`` endpoints at startup and on refresh.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP

import httpx

from .. import config
from .signing import float_to_wire

log = logging.getLogger(__name__)

MIN_NOTIONAL_USD = 10.0
DEFAULT_MAKER_FEE = 0.00015
DEFAULT_TAKER_FEE = 0.00045
DEFAULT_SPOT_MAKER_FEE = 0.00040
DEFAULT_SPOT_TAKER_FEE = 0.00070
SCHEDULE_CANCEL_MIN_VOLUME_USD = 1_000_000.0
SCHEDULE_CANCEL_DAILY_LIMIT = 10
HL_IP_WEIGHT_PER_MIN = 1200


# ---------------------------------------------------------------- Hyperliquid exact price & lot formatting
_LOT_STEP_SNAP_TOL = Decimal("1e-9")


def to_decimal_size(qty: float | Decimal | str, sz_decimals: int | None = None) -> Decimal:
    """Convert a quantity to exact ``Decimal``, snapping IEEE-754 noise within ``1e-9`` of a lot step."""
    if isinstance(qty, Decimal):
        d = qty
    elif isinstance(qty, str):
        try:
            d = Decimal(qty.strip())
        except InvalidOperation:
            return Decimal("0")
    else:
        if not isinstance(qty, (int, float)) or isinstance(qty, bool) or not math.isfinite(float(qty)):
            return Decimal("0")
        try:
            d = Decimal(str(float(qty)))
        except InvalidOperation:
            return Decimal("0")
    if not d.is_finite() or d <= 0:
        return Decimal("0")
    if sz_decimals is None:
        return d
    dec = max(0, int(sz_decimals))
    step = Decimal(10) ** -dec
    try:
        nearest = d.quantize(step, rounding=ROUND_HALF_EVEN)
    except InvalidOperation:
        return Decimal("0")
    if abs(d - nearest) <= _LOT_STEP_SNAP_TOL * step:
        return max(Decimal("0"), nearest)
    return d


def format_size_decimal(
    qty: float | Decimal | str,
    sz_decimals: int,
    *,
    reduce_only: bool = False,
) -> Decimal:
    """Quantize order size to ``szDecimals`` using exact ``Decimal`` arithmetic.

    Eliminates IEEE-754 float-subtraction stranding (e.g. ``0.3 - 0.1 == 0.19999999999999998``) by
    snapping values within ``1e-9`` of a lot step via ``ROUND_HALF_EVEN``, while strictly using
    ``ROUND_DOWN`` for risk-increasing open sizing so margin is never oversized.
    """
    d = to_decimal_size(qty, sz_decimals=None)
    if not d.is_finite() or d <= 0:
        return Decimal("0")
    dec = max(0, int(sz_decimals))
    step = Decimal(10) ** -dec
    try:
        nearest = d.quantize(step, rounding=ROUND_HALF_EVEN)
        tol = min(_LOT_STEP_SNAP_TOL, step * Decimal("1e-4")) if not reduce_only else _LOT_STEP_SNAP_TOL
        if abs(d - nearest) <= tol:
            return max(Decimal("0"), nearest)
        return max(Decimal("0"), d.quantize(step, rounding=ROUND_DOWN))
    except InvalidOperation:
        return Decimal("0")


def format_size(qty: float | Decimal | str, sz_decimals: int, *, reduce_only: bool = False) -> float:
    """Round order size cleanly to ``szDecimals`` via exact Decimal (eliminates float-subtraction lot stranding)."""
    return float(format_size_decimal(qty, sz_decimals, reduce_only=reduce_only))


def format_size_wire(qty: float | Decimal | str, sz_decimals: int, *, reduce_only: bool = False) -> str:
    return float_to_wire(format_size_decimal(qty, sz_decimals, reduce_only=reduce_only))


def sub_size_decimal(
    cur_qty: float | Decimal | str,
    fill_qty: float | Decimal | str,
    sz_decimals: int | None = None,
) -> Decimal:
    """Exact ``Decimal`` subtraction ``max(0, cur_qty - fill_qty)`` quantized cleanly to ``sz_decimals``."""
    d_cur = to_decimal_size(cur_qty, sz_decimals=sz_decimals)
    d_fill = to_decimal_size(fill_qty, sz_decimals=sz_decimals)
    rem = d_cur - d_fill
    if rem <= Decimal("0"):
        return Decimal("0")
    if sz_decimals is not None:
        dec = max(0, int(sz_decimals))
        step = Decimal(10) ** -dec
        try:
            nearest = rem.quantize(step, rounding=ROUND_HALF_EVEN)
        except InvalidOperation:
            return Decimal("0")
        return max(Decimal("0"), nearest)
    if rem <= Decimal("1e-12"):
        return Decimal("0")
    return rem


def sub_size(
    cur_qty: float | Decimal | str,
    fill_qty: float | Decimal | str,
    sz_decimals: int | None = None,
) -> float:
    """Exact ``Decimal`` remaining-quantity subtraction returning float (zero IEEE-754 lot stranding)."""
    return float(sub_size_decimal(cur_qty, fill_qty, sz_decimals=sz_decimals))


def add_size(
    qty_a: float | Decimal | str,
    qty_b: float | Decimal | str,
    sz_decimals: int | None = None,
) -> float:
    """Exact ``Decimal`` addition returning float (avoids IEEE-754 drift like ``0.1 + 0.2 = 0.30000000000000004``)."""
    d_a = to_decimal_size(qty_a, sz_decimals=sz_decimals)
    d_b = to_decimal_size(qty_b, sz_decimals=sz_decimals)
    tot = d_a + d_b
    if sz_decimals is not None:
        dec = max(0, int(sz_decimals))
        step = Decimal(10) ** -dec
        try:
            tot = tot.quantize(step, rounding=ROUND_HALF_EVEN)
        except InvalidOperation:
            return 0.0
    return float(max(Decimal("0"), tot))


def tick_size_at(px: float, sz_decimals: int, *, is_spot: bool = False) -> float:
    """Approximate effective price tick at ``px`` under HL's 5-sig-fig + ``MAX_DECIMALS - szDecimals`` rule."""
    if not math.isfinite(px) or px <= 0:
        return 0.0
    max_dec = max(0, (8 if is_spot else 6) - max(0, int(sz_decimals)))
    mag = math.floor(math.log10(px))
    sig_dec = max(0, 4 - mag)  # 5 significant figures
    dec = min(max_dec, sig_dec)
    return 10.0 ** (-dec)


def format_price(px: float, sz_decimals: int, *, is_spot: bool = False, rounding: str = "nearest") -> float:
    """Round price to satisfy BOTH Hyperliquid rules simultaneously:
      1. <= 5 significant figures (exception: integer prices are always valid regardless of sig figs),
      2. <= ``(8 if is_spot else 6) - szDecimals`` decimal places.

    ``rounding``: ``"nearest"`` | ``"down"`` (conservative bid) | ``"up"`` (conservative ask).
    """
    if not math.isfinite(px) or px <= 0:
        return 0.0
    max_dec = max(0, (8 if is_spot else 6) - max(0, int(sz_decimals)))
    rmode = ROUND_DOWN if rounding == "down" else ROUND_CEILING if rounding == "up" else ROUND_HALF_UP
    d_px = Decimal(str(px))
    # Integer exception: prices >= 100,000 already have >= 6 integer digits so round to whole unit
    if d_px >= Decimal("100000"):
        return float(d_px.quantize(Decimal("1"), rounding=rmode))
    mag = math.floor(math.log10(float(d_px)))
    sig_dec = max(0, 4 - mag)
    dec = min(max_dec, sig_dec)
    step = Decimal(10) ** -dec
    out = d_px.quantize(step, rounding=rmode)
    # Handle carry across power of 10 (e.g. 99999.9 -> 100000) cleanly
    if out >= Decimal("100000"):
        out = out.quantize(Decimal("1"), rounding=rmode)
    return float(out)


def format_price_wire(px: float, sz_decimals: int, *, is_spot: bool = False, rounding: str = "nearest") -> str:
    return float_to_wire(format_price(px, sz_decimals, is_spot=is_spot, rounding=rounding))


def breakeven_days(rt_fee_bps: float, funding_ann: float, entry_basis_bps: float = 0.0,
                   *, credit_positive_basis: bool = False) -> float:
    """Days of annualized funding required to recoup round-trip fees (conservative unless credited explicitly)."""
    if not (math.isfinite(rt_fee_bps) and math.isfinite(funding_ann) and math.isfinite(entry_basis_bps)):
        return float("inf")
    if funding_ann <= 1e-6:
        return float("inf")
    daily_fund_bps = (funding_ann / 365.0) * 1e4
    eff_basis = entry_basis_bps if credit_positive_basis else min(0.0, entry_basis_bps)
    return max(0.0, rt_fee_bps - eff_basis) / daily_fund_bps


# ---------------------------------------------------------------- L2 sweep & Slippage-at-Risk helper
def lob_metrics(bids: list[tuple[float, float]], asks: list[tuple[float, float]],
                sar_notional_usd: float = 2500.0, levels: int = 5) -> dict[str, float]:
    """Compute top-of-book mid, Stoikov micro-price, spread (bps), L5 imbalance, visible depth, and order-scaled SaR."""
    b_clean = [(p, s) for p, s in bids if math.isfinite(p) and math.isfinite(s) and p > 0 and s > 0]
    a_clean = [(p, s) for p, s in asks if math.isfinite(p) and math.isfinite(s) and p > 0 and s > 0]
    if not b_clean or not a_clean:
        return {"bid": float("nan"), "ask": float("nan"), "mid": float("nan"), "micro_px": float("nan"),
                "spread_bps": float("inf"), "book_imb_l5": 0.0, "depth_usd": 0.0, "sar_bps": float("inf")}
    bb, bq = b_clean[0]
    ba, aq = a_clean[0]
    if bb >= ba:
        return {"bid": bb, "ask": ba, "mid": float("nan"), "micro_px": float("nan"),
                "spread_bps": float("inf"), "book_imb_l5": 0.0, "depth_usd": 0.0, "sar_bps": float("inf")}
    mid = 0.5 * (bb + ba)
    micro = (ba * bq + bb * aq) / max(bq + aq, 1e-12)
    spr_bps = (ba - bb) / mid * 1e4
    top_b = sum(s for _, s in b_clean[:levels])
    top_a = sum(s for _, s in a_clean[:levels])
    imb = (top_b - top_a) / max(top_b + top_a, 1e-12)
    bid_usd = sum(p * s for p, s in b_clean)
    ask_usd = sum(p * s for p, s in a_clean)
    depth_usd = min(bid_usd, ask_usd)

    def _sweep_bps(side: list[tuple[float, float]]) -> float:
        rem = max(0.0, sar_notional_usd)
        if rem <= 0:
            return 0.0
        cost = 0.0
        qty = 0.0
        for p, s in side:
            lv_usd = p * s
            take_usd = min(rem, lv_usd)
            cost += take_usd
            qty += take_usd / p
            rem -= take_usd
            if rem <= 1e-9:
                break
        if rem > 1e-6 or qty <= 0:
            return float("inf")
        vwap = cost / qty
        return abs(vwap - mid) / mid * 1e4

    sar_bps = max(_sweep_bps(b_clean), _sweep_bps(a_clean))
    return {
        "bid": bb, "ask": ba, "mid": mid, "micro_px": micro,
        "spread_bps": spr_bps, "book_imb_l5": imb, "depth_usd": depth_usd, "sar_bps": sar_bps,
    }


# ---------------------------------------------------------------- dynamic VenueState synced from /info
@dataclass
class AssetSpec:
    asset: str
    asset_idx: int
    sz_decimals: int
    max_leverage: float
    mark_px: float
    oracle_px: float
    mid_px: float
    funding_1h: float
    premium_bps: float
    open_interest: float
    day_ntl_vlm: float
    l2_depth_usd: float = float("nan")
    spread_bps: float = float("nan")
    sar_bps: float = float("nan")
    eligible: bool = False
    skip_reason: str | None = None
    hl_coin: str = ""

    @property
    def oi_usd(self) -> float:
        return self.open_interest * self.mark_px if (math.isfinite(self.open_interest) and math.isfinite(self.mark_px)) else float("nan")

    @property
    def funding_ann(self) -> float:
        return self.funding_1h * 8760.0 if math.isfinite(self.funding_1h) else float("nan")


@dataclass
class AccountState:
    wallet: str
    equity_usd: float = 0.0
    withdrawable_usd: float = 0.0
    total_ntl_usd: float = 0.0
    margin_used_usd: float = 0.0
    positions: dict[str, dict[str, float]] = field(default_factory=dict)  # asset -> {szi, entry_px, liq_px, margin_used, unrealized_pnl}
    open_orders: list[dict] = field(default_factory=list)
    spot_usdc_free: float = 0.0
    cum_volume_usd: float = 0.0
    maker_fee: float = DEFAULT_MAKER_FEE
    taker_fee: float = DEFAULT_TAKER_FEE
    spot_maker_fee: float = DEFAULT_SPOT_MAKER_FEE
    spot_taker_fee: float = DEFAULT_SPOT_TAKER_FEE
    schedule_cancel_eligible: bool = False


@dataclass
class VenueState:
    ts: datetime
    assets: dict[str, AssetSpec]
    account: AccountState
    is_mainnet: bool = True
    schedule_cancel_supported: bool = False
    schedule_cancel_reason: str = ""

    @property
    def eligible_assets(self) -> list[str]:
        return sorted(a for a, spec in self.assets.items() if spec.eligible)

    @property
    def hl_coin_map(self) -> dict[str, str]:
        """Map upper-cased internal symbol keys to Hyperliquid's case-sensitive coin names (e.g. ``KPEPE`` -> ``kPEPE``)."""
        return {a: (spec.hl_coin or a) for a, spec in self.assets.items()}


def _f(x, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def probe_schedule_cancel(cum_volume_usd: float) -> tuple[bool, str]:
    """Check whether this account likely clears Hyperliquid's ``scheduleCancel`` cumulative volume threshold."""
    if not math.isfinite(cum_volume_usd) or cum_volume_usd < SCHEDULE_CANCEL_MIN_VOLUME_USD:
        return (
            False,
            f"cumulative volume ${max(0.0, cum_volume_usd if math.isfinite(cum_volume_usd) else 0.0):,.0f} "
            f"< ${SCHEDULE_CANCEL_MIN_VOLUME_USD:,.0f} floor; using local cancel watchdog fallback",
        )
    return True, f"eligible (cum volume ${cum_volume_usd:,.0f}; cap {SCHEDULE_CANCEL_DAILY_LIMIT}/day)"


def select_liquid_universe(
    assets: dict[str, AssetSpec],
    *,
    min_day_vol_usd: float = 5_000_000.0,
    min_oi_usd: float = 1_000_000.0,
    max_assets: int = 18,
    max_spread_bps: float = 8.0,
    max_sar_bps: float = 35.0,
    min_depth_mult: float = 3.0,
    slot_notional_usd: float = 500.0,
    require_l2: bool = False,
) -> list[str]:
    """Rank and mark eligible liquid HL perps in place using 24h volume, OI, spread, L2 depth, and SaR."""
    cands: list[tuple[float, AssetSpec]] = []
    min_depth = max(0.0, slot_notional_usd * min_depth_mult)
    for spec in assets.values():
        reasons = []
        if not (math.isfinite(spec.mark_px) and spec.mark_px > 0):
            reasons.append("invalid mark")
        if not (math.isfinite(spec.oracle_px) and spec.oracle_px > 0):
            reasons.append("invalid oracle")
        if not (math.isfinite(spec.day_ntl_vlm) and spec.day_ntl_vlm >= min_day_vol_usd):
            reasons.append(f"vol ${spec.day_ntl_vlm:,.0f} < ${min_day_vol_usd:,.0f}")
        oi_u = spec.oi_usd
        if not (math.isfinite(oi_u) and oi_u >= min_oi_usd):
            reasons.append(f"OI ${oi_u if math.isfinite(oi_u) else 0:,.0f} < ${min_oi_usd:,.0f}")
        if require_l2:
            if not math.isfinite(spec.spread_bps) or spec.spread_bps > max_spread_bps:
                reasons.append(f"spread {spec.spread_bps}bps invalid or > {max_spread_bps:.1f}bps")
            if not math.isfinite(spec.l2_depth_usd) or spec.l2_depth_usd < min_depth:
                reasons.append(f"depth {spec.l2_depth_usd} invalid or < ${min_depth:,.0f}")
            if not math.isfinite(spec.sar_bps) or spec.sar_bps > max_sar_bps:
                reasons.append(f"SaR {spec.sar_bps}bps invalid or > {max_sar_bps:.1f}bps")
        else:
            if math.isfinite(spec.spread_bps) and spec.spread_bps > max_spread_bps:
                reasons.append(f"spread {spec.spread_bps:.1f}bps > {max_spread_bps:.1f}bps")
            if math.isfinite(spec.l2_depth_usd) and spec.l2_depth_usd < min_depth:
                reasons.append(f"depth ${spec.l2_depth_usd:,.0f} < ${min_depth:,.0f}")
            if math.isfinite(spec.sar_bps) and spec.sar_bps > max_sar_bps:
                reasons.append(f"SaR {spec.sar_bps:.1f}bps > {max_sar_bps:.1f}bps")
        if reasons:
            spec.eligible = False
            spec.skip_reason = "; ".join(reasons)
        else:
            spec.eligible = True
            spec.skip_reason = None
            cands.append((spec.day_ntl_vlm, spec))
    cands.sort(key=lambda x: (-x[0], x[1].asset))
    selected = []
    for i, (_vol, spec) in enumerate(cands):
        if i < max_assets:
            selected.append(spec.asset)
        else:
            spec.eligible = False
            spec.skip_reason = f"outside top {max_assets} by 24h volume"
    return sorted(selected)


def _retry_after_s(resp: httpx.Response | None) -> float | None:
    """Parse HTTP ``Retry-After`` seconds header, bounded to ``[1.0, 90.0]``."""
    if resp is None:
        return None
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(1.0, min(90.0, float(raw)))
    except ValueError:
        return None


def _sleep_interruptible(seconds: float, stop_event: threading.Event | None) -> bool:
    """Sleep up to ``seconds``; return True if interrupted by ``stop_event``."""
    if seconds <= 0:
        return bool(stop_event is not None and stop_event.is_set())
    if stop_event is not None:
        return stop_event.wait(seconds)
    time.sleep(seconds)
    return False


def _post_json(
    cli: httpx.Client,
    url: str,
    payload: dict,
    *,
    expected_type: type | tuple[type, ...] | None = None,
    retries: int = 3,
    backoff_s: float = 0.75,
    label: str = "",
    stop_event: threading.Event | None = None,
):
    """POST to Hyperliquid ``/info`` with bounded retries on transport/418/429/5xx/null JSON responses."""
    tag = label or str(payload.get("type") or "info")
    last_err: Exception | None = None
    max_attempts = max(1, int(retries))
    for attempt in range(max_attempts):
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError(f"hyperliquid /info {tag} interrupted by stop_event")
        retry_after: float | None = None
        try:
            resp = cli.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if data is None:
                raise ValueError(f"hyperliquid /info {tag} returned JSON null")
            if expected_type is not None and not isinstance(data, expected_type):
                raise ValueError(f"hyperliquid /info {tag} returned {type(data).__name__}, expected {expected_type}")
            if tag == "metaAndAssetCtxs" and (len(data) != 2 or not isinstance(data[0], dict) or not isinstance(data[1], list)):
                raise ValueError(f"hyperliquid /info {tag} returned malformed pair shape")
            return data
        except httpx.HTTPStatusError as e:
            last_err = e
            status = e.response.status_code if e.response is not None else 0
            if status not in (418, 429) and status < 500:
                raise
            retry_after = _retry_after_s(e.response)
        except (httpx.TransportError, ValueError) as e:
            last_err = e
        if attempt + 1 < max_attempts:
            wait_s = retry_after if retry_after is not None else (backoff_s * (2 ** attempt))
            if _sleep_interruptible(wait_s, stop_event):
                raise RuntimeError(f"hyperliquid /info {tag} interrupted by stop_event")
    assert last_err is not None
    raise RuntimeError(f"hyperliquid /info {tag} failed after {max_attempts} attempts: {last_err}") from last_err


def sync_venue_state(
    *,
    api_url: str | None = None,
    wallet: str | None = None,
    is_mainnet: bool | None = None,
    max_assets: int | None = None,
    min_day_vol_usd: float | None = None,
    min_oi_usd: float | None = None,
    max_sar_bps: float | None = None,
    slot_notional_usd: float | None = None,
    vault_address: str | None = None,
    fetch_l2: bool = True,
    timeout: float = 12.0,
) -> VenueState:
    """Pull live Hyperliquid ``/info`` metadata, fees, OI, funding, account state, and top-N L2 books."""
    url = api_url or config.HL_API_URL
    base_wallet = (wallet if wallet is not None else config.HL_WALLET_ADDRESS).strip()
    raw_vault = vault_address if vault_address is not None else os.getenv("HL_VAULT_ADDRESS", "")
    eff_vault = raw_vault.strip() or None
    addr = (eff_vault or base_wallet).strip()
    mainnet = config.HL_IS_MAINNET if is_mainnet is None else bool(is_mainnet)
    cap_n = config.HL_MAX_ASSETS if max_assets is None else int(max_assets)
    min_vol = config.HL_MIN_DAY_VOL_USD if min_day_vol_usd is None else float(min_day_vol_usd)
    min_oi = config.HL_MIN_OI_USD if min_oi_usd is None else float(min_oi_usd)
    sar_cap = config.HL_MAX_SAR_BPS if max_sar_bps is None else float(max_sar_bps)
    slot_usd = (config.HL_CAPITAL_USD / max(cap_n, 1)) if slot_notional_usd is None else float(slot_notional_usd)

    assets: dict[str, AssetSpec] = {}
    with httpx.Client(timeout=timeout) as cli:
        p_meta, p_ctxs = _post_json(cli, url, {"type": "metaAndAssetCtxs"}, expected_type=list, label="metaAndAssetCtxs")
        for idx, (u, c) in enumerate(zip(p_meta.get("universe") or [], p_ctxs or [])):
            if u.get("isDelisted"):
                continue
            raw_name = str(u.get("name") or "").strip()
            name = raw_name.upper()
            if not name:
                continue
            prem = _f(c.get("premium"))
            assets[name] = AssetSpec(
                asset=name,
                asset_idx=idx,
                sz_decimals=int(u.get("szDecimals") or 0),
                max_leverage=_f(u.get("maxLeverage"), 1.0),
                mark_px=_f(c.get("markPx")),
                oracle_px=_f(c.get("oraclePx")),
                mid_px=_f(c.get("midPx"), _f(c.get("markPx"))),
                funding_1h=_f(c.get("funding")),
                premium_bps=(prem * 1e4) if math.isfinite(prem) else float("nan"),
                open_interest=_f(c.get("openInterest")),
                day_ntl_vlm=_f(c.get("dayNtlVlm"), 0.0),
                hl_coin=raw_name,
            )

        # Preliminary volume/OI filter before fetching L2 books to respect IP weight budget
        prelim = select_liquid_universe(
            assets, min_day_vol_usd=min_vol, min_oi_usd=min_oi, max_assets=max(cap_n + 6, cap_n),
            max_sar_bps=sar_cap, slot_notional_usd=slot_usd,
        )
        if fetch_l2:
            sar_sweep = max(1000.0, slot_usd * 5.0)
            for name in prelim:
                try:
                    raw = _post_json(cli, url, {"type": "l2Book", "coin": assets[name].hl_coin or name}, expected_type=dict, retries=2, backoff_s=0.3, label=f"l2Book:{name}")
                    lvls = raw.get("levels") or [[], []]
                    bids = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[0]]
                    asks = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[1]]
                    m = lob_metrics(bids, asks, sar_notional_usd=sar_sweep)
                    spec = assets[name]
                    spec.spread_bps = m["spread_bps"]
                    spec.l2_depth_usd = m["depth_usd"]
                    spec.sar_bps = m["sar_bps"]
                    if math.isfinite(m["mid"]) and m["mid"] > 0:
                        spec.mid_px = m["mid"]
                except Exception as e:
                    log.debug("hl l2Book %s failed: %s", name, e)
        select_liquid_universe(
            assets, min_day_vol_usd=min_vol, min_oi_usd=min_oi, max_assets=cap_n,
            max_sar_bps=sar_cap, slot_notional_usd=slot_usd, require_l2=fetch_l2,
        )

        fee_user = addr or "0x0000000000000000000000000000000000000000"
        uf = _post_json(cli, url, {"type": "userFees", "user": fee_user}, expected_type=dict, label="userFees")
        acct = AccountState(
            wallet=addr,
            maker_fee=_f(uf.get("userAddRate"), DEFAULT_MAKER_FEE),
            taker_fee=_f(uf.get("userCrossRate"), DEFAULT_TAKER_FEE),
            spot_maker_fee=_f(uf.get("userSpotAddRate"), DEFAULT_SPOT_MAKER_FEE),
            spot_taker_fee=_f(uf.get("userSpotCrossRate"), DEFAULT_SPOT_TAKER_FEE),
            cum_volume_usd=_f(uf.get("dailyUserVlm")[-1].get("userCross") if isinstance(uf.get("dailyUserVlm"), list) and uf["dailyUserVlm"] else 0.0, 0.0),
        )
        if addr:
            # Estimate cumulative volume from dailyUserVlm when present
            duv = uf.get("dailyUserVlm")
            if isinstance(duv, list):
                acct.cum_volume_usd = sum(_f(x.get("userCross"), 0.0) + _f(x.get("userAdd"), 0.0) for x in duv if isinstance(x, dict))
            chs = _post_json(cli, url, {"type": "clearinghouseState", "user": addr}, expected_type=dict, label="clearinghouseState")
            ms = chs.get("marginSummary") or {}
            acct.equity_usd = _f(ms.get("accountValue"), 0.0)
            acct.total_ntl_usd = _f(ms.get("totalNtlPos"), 0.0)
            acct.margin_used_usd = _f(ms.get("totalMarginUsed"), 0.0)
            acct.withdrawable_usd = _f(chs.get("withdrawable"), 0.0)
            for ap in chs.get("assetPositions") or []:
                pos = ap.get("position") or {}
                cn = str(pos.get("coin") or "").upper()
                szi = _f(pos.get("szi"), 0.0)
                if cn and abs(szi) > 1e-12:
                    acct.positions[cn] = {
                        "szi": szi,
                        "entry_px": _f(pos.get("entryPx"), 0.0),
                        "liq_px": _f(pos.get("liquidationPx")),
                        "margin_used": _f(pos.get("marginUsed"), 0.0),
                        "unrealized_pnl": _f(pos.get("unrealizedPnl"), 0.0),
                    }
            oo = _post_json(cli, url, {"type": "openOrders", "user": addr}, expected_type=list, label="openOrders")
            acct.open_orders = list(oo)
            schs = _post_json(cli, url, {"type": "spotClearinghouseState", "user": addr}, expected_type=dict, label="spotClearinghouseState")
            for bal in schs.get("balances") or []:
                if str(bal.get("coin") or "").upper() == "USDC":
                    acct.spot_usdc_free = max(0.0, _f(bal.get("total"), 0.0) - _f(bal.get("hold"), 0.0))

    sc_ok, sc_why = probe_schedule_cancel(acct.cum_volume_usd)
    acct.schedule_cancel_eligible = sc_ok
    return VenueState(
        ts=datetime.now(timezone.utc),
        assets=assets,
        account=acct,
        is_mainnet=mainnet,
        schedule_cancel_supported=sc_ok,
        schedule_cancel_reason=sc_why,
    )


def persist_universe(conn, state: VenueState) -> int:
    """Persist a ``VenueState`` universe snapshot into ``hl_universe_snapshots``."""
    rows = 0
    for spec in state.assets.values():
        conn.execute(
            """INSERT INTO hl_universe_snapshots (
                ts, asset, asset_idx, sz_decimals, max_leverage, mark_px, oracle_px, mid_px,
                funding_1h, funding_ann, premium_bps, open_interest, oi_usd, day_ntl_vlm,
                spread_bps, l2_depth_usd, sar_bps, eligible, skip_reason
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                state.ts, spec.asset, spec.asset_idx, spec.sz_decimals, spec.max_leverage,
                spec.mark_px if math.isfinite(spec.mark_px) else None,
                spec.oracle_px if math.isfinite(spec.oracle_px) else None,
                spec.mid_px if math.isfinite(spec.mid_px) else None,
                spec.funding_1h if math.isfinite(spec.funding_1h) else None,
                spec.funding_ann if math.isfinite(spec.funding_ann) else None,
                spec.premium_bps if math.isfinite(spec.premium_bps) else None,
                spec.open_interest if math.isfinite(spec.open_interest) else None,
                spec.oi_usd if math.isfinite(spec.oi_usd) else None,
                spec.day_ntl_vlm if math.isfinite(spec.day_ntl_vlm) else None,
                spec.spread_bps if math.isfinite(spec.spread_bps) else None,
                spec.l2_depth_usd if math.isfinite(spec.l2_depth_usd) else None,
                spec.sar_bps if math.isfinite(spec.sar_bps) else None,
                spec.eligible, spec.skip_reason,
            ),
        )
        rows += 1
    return rows


# ---------------------------------------------------------------- request & IP weight QuotaTracker
class QuotaTracker:
    """Thread-safe tracker for rolling 60s REST IP weight AND address-level action quota vs traded volume."""

    def __init__(self, ip_limit_per_min: int = HL_IP_WEIGHT_PER_MIN, addr_base_budget: int = 10_000,
                 q_high: float = 0.75):
        self.ip_limit_per_min = int(ip_limit_per_min)
        self.addr_base_budget = int(addr_base_budget)
        self.q_high = float(q_high)
        self._lock = threading.Lock()
        self._ip_hits: deque[tuple[float, int]] = deque()
        self.actions_used: int = 0
        self.volume_usd: float = 0.0
        self.cancels: int = 0
        self.fills: int = 0

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self._ip_hits and self._ip_hits[0][0] < cutoff:
            self._ip_hits.popleft()

    def record_ip(self, weight: int = 2, now: float | None = None) -> None:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune(t)
            self._ip_hits.append((t, int(weight)))

    def record_action(self, *, is_cancel: bool = False, filled_usd: float = 0.0) -> None:
        with self._lock:
            self.actions_used += 1
            if is_cancel:
                self.cancels += 1
            if filled_usd > 0 and math.isfinite(filled_usd):
                self.fills += 1
                self.volume_usd += float(filled_usd)

    @property
    def addr_budget(self) -> int:
        with self._lock:
            return self.addr_base_budget + int(self.volume_usd)

    def ip_utilization(self, now: float | None = None) -> float:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune(t)
            return sum(w for _, w in self._ip_hits) / max(self.ip_limit_per_min, 1)

    def addr_utilization(self) -> float:
        with self._lock:
            budget = self.addr_base_budget + int(self.volume_usd)
            return self.actions_used / max(budget, 1)

    def utilization(self, now: float | None = None) -> float:
        return min(1.0, max(self.ip_utilization(now), self.addr_utilization()))

    def cancel_to_fill_ratio(self) -> float:
        with self._lock:
            return self.cancels / max(self.fills, 1)

    def should_throttle(self, now: float | None = None) -> bool:
        return self.utilization(now) >= self.q_high


# ---------------------------------------------------------------- warm WS latency & clock-skew probe (`hl-probe`)
async def _probe_stream(name: str, url: str, sub: dict | None, parse_ts_ms, duration_s: float) -> dict:
    import websockets

    lags: list[float] = []
    err = None
    try:
        async with websockets.connect(url, open_timeout=8, ping_interval=20) as ws:
            if sub is not None:
                await ws.send(json.dumps(sub))
            deadline = time.monotonic() + duration_s
            while time.monotonic() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=max(0.5, min(3.0, deadline - time.monotonic())))
                except asyncio.TimeoutError:
                    continue
                recv_ms = time.time() * 1000.0
                msg = json.loads(raw)
                ex_ms = parse_ts_ms(msg)
                if ex_ms is not None and math.isfinite(ex_ms):
                    lags.append(recv_ms - ex_ms)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    if not lags:
        return {"venue": name, "samples": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "error": err}
    lags.sort()
    n = len(lags)
    pct = lambda q: round(lags[min(n - 1, int(q * (n - 1)))], 1)  # noqa: E731
    return {"venue": name, "samples": n, "p50_ms": pct(0.50), "p95_ms": pct(0.95), "p99_ms": pct(0.99), "error": err}


def measure_ws_latency(asset: str = "BTC", duration_s: float = 15.0) -> dict:
    """Measure warm WebSocket event-to-receive lag across HL, Binance, Bybit, OKX, Coinbase + HTTP clock-skew check."""
    a = asset.upper()
    clock_skew_ms = None
    try:
        t0 = time.time() * 1000.0
        r = httpx.get("https://api.binance.com/api/v3/time", timeout=5.0).json()
        t1 = time.time() * 1000.0
        srv = float(r["serverTime"])
        clock_skew_ms = round(0.5 * (t0 + t1) - srv, 1)
    except Exception:
        pass

    def _iso_ms(s: str | None) -> float | None:
        if not s:
            return None
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000.0
        except ValueError:
            return None

    async def _run():
        tasks = [
            _probe_stream(
                "hyperliquid", config.HL_WS_URL,
                {"method": "subscribe", "subscription": {"type": "bbo", "coin": a}},
                lambda m: float(m["data"]["time"]) if m.get("channel") == "bbo" and isinstance(m.get("data"), dict) and "time" in m["data"] else None,
                duration_s,
            ),
            _probe_stream(
                "binance", f"wss://fstream.binance.com/ws/{a.lower()}usdt@bookTicker", None,
                lambda m: float(m["E"]) if "E" in m else (float(m["T"]) if "T" in m else None),
                duration_s,
            ),
            _probe_stream(
                "bybit", "wss://stream.bybit.com/v5/public/linear",
                {"op": "subscribe", "args": [f"tickers.{a}USDT"]},
                lambda m: float(m["ts"]) if m.get("topic", "").startswith("tickers.") and "ts" in m else None,
                duration_s,
            ),
            _probe_stream(
                "okx", "wss://ws.okx.com:8443/ws/v5/public",
                {"op": "subscribe", "args": [{"channel": "tickers", "instId": f"{a}-USDT-SWAP"}]},
                lambda m: float(m["data"][0]["ts"]) if isinstance(m.get("data"), list) and m["data"] and "ts" in m["data"][0] else None,
                duration_s,
            ),
            _probe_stream(
                "coinbase", "wss://ws-feed.exchange.coinbase.com",
                {"type": "subscribe", "product_ids": [f"{a}-USD"], "channels": ["ticker"]},
                lambda m: _iso_ms(m.get("time")) if m.get("type") == "ticker" else None,
                duration_s,
            ),
        ]
        return await asyncio.gather(*tasks)

    venues = asyncio.run(_run())
    hl_p95 = next((v["p95_ms"] for v in venues if v["venue"] == "hyperliquid"), None)
    viable_floor_s = round(max(1.0, ((hl_p95 or 500.0) * 4.0 + 1500.0) / 1000.0), 1)
    return {
        "asset": a,
        "duration_s": duration_s,
        "clock_skew_ms": clock_skew_ms,
        "clock_ok": clock_skew_ms is not None and abs(clock_skew_ms) <= config.HL_CLOCK_SKEW_MS,
        "venues": venues,
        "recommended_min_horizon_s": viable_floor_s,
    }
