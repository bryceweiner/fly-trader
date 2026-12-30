"""Live-stream paper forward runner for Hyperliquid Spot strategies (``paper_hl_spot``).

Consumes normalized WebSocket rows (``("l2", row)`` and ``("candles_1m", row)``) directly from
``hl_spot/stream.py``, maintains causal hourly bars via ``mr_1h.HourlyBarState``, and executes paper
entries and exits against Circuit 7 (``rails.HL_SPOT_CIRCUIT``) while keeping exact cash/equity conservation.

Exact accounting invariant (conserves to floating-point precision across fills, marks, and restarts):
- Entry: ``entry_px`` is the effective fill price including spread/impact slippage relative to the reference
  mid/close; ``qty = notional_usd / entry_px``; ``entry_fee_usd = notional_usd * mr_1h.TAKER_FEE``;
  ``entry_cost_total = notional_usd + entry_fee_usd``.
- Exit: ``exit_px`` is the effective fill price including spread/impact slippage (and SL gap penalty when
  ``exit_kind == "stop_loss"``); ``exit_fee_usd = qty * exit_px * mr_1h.TAKER_FEE``;
  ``realized_usd = qty * exit_px - exit_fee_usd - notional_usd - entry_fee_usd``;
  ``net_ret = realized_usd / (notional_usd + entry_fee_usd)``.
- Conservation: ``cash_usd = capital_usd + sum(closed realized_usd) - sum(open entry_cost_total)`` and
  ``equity_usd = cash_usd + sum(qty * mark_px)``, so
  ``equity_usd - capital_usd == sum(closed realized_usd) + sum(open unrealized_usd)``.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .. import config
from ..agent import rails
from ..db.connection import transaction
from . import mr_1h
from .backfill import safe_pair_name
from .venue import SpotPairSpec, round_spot_size

log = logging.getLogger(__name__)

BOOK = "paper_hl_spot"
CIRCUIT_ID = rails.HL_SPOT_CIRCUIT

_RELOAD_INTERVAL_S = 300.0
_STATUS_INTERVAL_S = 30.0
_MARK_INTERVAL_S = 3600.0
_RAIL_CHECK_INTERVAL_S = 5.0
_GRACE_S = 3.0
_L2_MAX_AGE_MS = 120_000
_L2_MAX_FUTURE_MS = 5_000
_PENDING_ENTRY_TTL_MS = 120_000
_HYDRATE_MAX_BARS = 200
_MIN_NOTIONAL_USD = 5.0
_MAX_GROSS_FRAC = 0.85
_L2_DEPTH_CAP_FRAC = 0.15
_NO_L2_VOL1H_CAP_FRAC = 0.05
_MIN_ATR_PCT = 0.005
_DEFAULT_ATR_PCT = 0.02


def _finite_float(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _pos_float(val) -> float | None:
    f = _finite_float(val)
    return f if (f is not None and f > 0.0) else None


def _nonneg_float(val, default: float = 0.0) -> float:
    f = _finite_float(val)
    return f if (f is not None and f >= 0.0) else default


def _impact_frac(
    med_vol1h_usd: float,
    atr14_pct: float,
    order_usd: float,
    *,
    vol24_usd: float = 0.0,
    bars_per_day: float = 24.0,
) -> float:
    """Canonical sqrt market-impact component matching ``mr_1h.side_cost_frac`` verbatim."""
    bpd = _pos_float(bars_per_day) or 24.0
    atr_f = _finite_float(atr14_pct)
    atr_1h_eq = (atr_f * math.sqrt(bpd / 24.0)) if (atr_f is not None and atr_f >= 0.0) else 0.015
    ord_u = _nonneg_float(order_usd, default=0.0)
    v24 = _nonneg_float(vol24_usd, default=0.0)
    v1h_in = _nonneg_float(med_vol1h_usd, default=0.0)
    eff_vol1h = max(v1h_in, v24 / 24.0, 500.0)
    eta = max(0.0, float(config.HL_SPOT_MR_IMPACT_ETA))
    sigma_1h = max(atr_1h_eq / 1.5, 0.001)
    return float(min(0.01, eta * sigma_1h * math.sqrt(ord_u / eff_vol1h)))


def _resolve_stop_loss_frac(sel: dict) -> float | None:
    cfg_sl = float(config.HL_SPOT_MR_STOP_LOSS_FRAC)
    raw = cfg_sl if cfg_sl > 0.0 else _nonneg_float(sel.get("stop_loss_frac"), default=0.0)
    return raw if (0.0 < raw < 1.0) else None


def _sl_trigger_price(pos: dict) -> float | None:
    """Fee-inclusive stop-loss trigger price matching ``mr_1h.simulate_trades`` (``en_fill_px * (1 - sl)``)."""
    sl = _pos_float(pos.get("stop_loss_frac"))
    if sl is None or not (0.0 < sl < 1.0):
        return None
    entry_px = _pos_float(pos.get("entry_px"))
    if entry_px is None:
        return None
    notional = _pos_float(pos.get("notional_usd"))
    entry_fee = _nonneg_float(pos.get("entry_fee_usd"), default=-1.0)
    fee_rate = (entry_fee / notional) if (notional is not None and entry_fee > 0.0) else mr_1h.TAKER_FEE
    en_fill_px = entry_px * (1.0 + fee_rate)
    return float(en_fill_px * (1.0 - sl))


def _max_hold_bars_for(spec: mr_1h.MrStrategySpec, tf_spec: mr_1h.TimeframeSpec) -> int:
    if spec.name == "xs_momentum_top":
        return int(tf_spec.rebal_bars * 4)
    return int(spec.max_hold_bars)


def _hold_s_for(spec: mr_1h.MrStrategySpec, tf_spec: mr_1h.TimeframeSpec, max_hold_bars: int | None = None) -> float:
    bars = int(max_hold_bars) if (max_hold_bars is not None and max_hold_bars > 0) else _max_hold_bars_for(spec, tf_spec)
    return float(bars) * float(tf_spec.iv_ms) / 1000.0


def _dt_from_ms(ts_ms: int) -> datetime:
    return datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc)


def _json_dict(raw) -> dict:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception as e:
        log.warning("hl_spot_mr_session malformed JSON detail: %s", e)
        return {}


def _json_dumps(obj: dict) -> str:
    return json.dumps(obj, allow_nan=False)


def _active_runtime_overrides() -> dict | set | frozenset | None:
    """Return active runtime config overrides when optional ``ops.runtime_overrides`` exists, else ``None``."""
    try:
        from ..ops import runtime_overrides as _ro
    except ImportError:
        return None
    try:
        ov = _ro.active_overrides()
    except Exception as e:
        log.warning("hl_spot_mr_session failed reading active_overrides: %s", e)
        return {}
    if isinstance(ov, (dict, set, frozenset)):
        return ov
    return {}


def _override_int(ov: dict | set | frozenset | None, key: str, fallback: int, *, min_val: int = 1) -> int:
    if isinstance(ov, dict) and key in ov:
        val = ov[key]
        if isinstance(val, dict) and "value" in val:
            val = val["value"]
        if val is not None and not isinstance(val, bool):
            try:
                return max(min_val, int(val))
            except (TypeError, ValueError):
                pass
    return max(min_val, int(fallback))


def _override_float(ov: dict | set | frozenset | None, key: str, fallback: float, *, min_val: float = 0.0) -> float:
    if isinstance(ov, dict) and key in ov:
        val = ov[key]
        if isinstance(val, dict) and "value" in val:
            val = val["value"]
        if val is not None and not isinstance(val, bool):
            try:
                f = float(val)
                if math.isfinite(f):
                    return max(min_val, f)
            except (TypeError, ValueError):
                pass
    fb = float(fallback)
    return max(min_val, fb) if math.isfinite(fb) else min_val


class HlSpotMrSession:
    """Causal live-stream paper runner for HL Spot strategies (``paper_hl_spot``)."""

    def __init__(
        self,
        *,
        history_dir: Path | None = None,
        capital_usd: float | None = None,
        max_positions: int | None = None,
        risk_budget: float | None = None,
        quantize_qty: bool = False,
        sz_decimals: dict[str, int] | None = None,
    ):
        self._lock = threading.Lock()
        self.history_dir = Path(history_dir) if history_dir is not None else (config.DATA_DIR / "hl_spot_history" / "v1")
        self.capital_usd = float(config.HL_SPOT_CAPITAL_USD if capital_usd is None else capital_usd)
        self._max_positions_override: int | None = int(max_positions) if max_positions is not None else None
        self._risk_budget_override: float | None = float(risk_budget) if risk_budget is not None else None
        self.max_positions = max(1, int(config.HL_SPOT_MR_MAX_POSITIONS if max_positions is None else max_positions))
        self.risk_budget = max(0.0, float(config.HL_SPOT_MR_RISK_BUDGET if risk_budget is None else risk_budget))
        self.quantize_qty: bool = bool(quantize_qty)
        self._sz_decimals: dict[str, int] = {
            str(k): max(0, int(v)) for k, v in (sz_decimals or {}).items()
        }
        if not (math.isfinite(self.capital_usd) and self.capital_usd > 0.0):
            raise ValueError(f"invalid capital_usd: {self.capital_usd!r}")

        self.timeframe: str = "1h"
        self.tf_spec: mr_1h.TimeframeSpec = mr_1h.TIMEFRAME_SPECS["1h"]
        self.top_n: int = max(1, int(config.HL_SPOT_MR_TOP_N))
        self.min_vol24_usd: float = max(0.0, float(config.HL_SPOT_MR_MIN_VOL24_USD))
        self.fee_hurdle_mult: float = float(config.HL_SPOT_MR_FEE_HURDLE_MULT)
        self.sl_cooldown_bars: int = int(config.HL_SPOT_MR_SL_COOLDOWN_BARS)

        self._snap_max_positions: int | None = None
        self._snap_risk_budget: float | None = None
        self._snap_top_n: int | None = None
        self._snap_min_vol24_usd: float | None = None
        self._cfg_at_snap_max_positions: int | None = None
        self._cfg_at_snap_risk_budget: float | None = None
        self._cfg_at_snap_top_n: int | None = None
        self._cfg_at_snap_min_vol24_usd: float | None = None

        self.snapshot: dict | None = None
        self.artifact: dict | None = None
        self.snapshot_id: int | None = None
        self.strategy: str | None = None
        self.spec: mr_1h.MrStrategySpec | None = None
        self.hold_s: float = 0.0
        self.stop_loss_frac: float | None = None
        self.deployable: bool = False
        self.waiting_for_model: bool = True
        self._needs_rehydrate: bool = False

        self.hourly = mr_1h.HourlyBarState(
            timeframe=self.timeframe,
            order_usd=(_MAX_GROSS_FRAC * self.capital_usd) / self.max_positions,
            fee_hurdle_mult=self.fee_hurdle_mult,
            min_vol24_usd=self.min_vol24_usd,
            top_n=self.top_n,
        )
        self._ws_session_id: int = 0
        self._forming_bars: dict[tuple[str, int], dict] = {}
        self._l2: dict[str, dict] = {}
        self._last_close: dict[str, float] = {}
        self._last_liq: dict[str, dict] = {}
        self._open: dict[str, dict] = {}
        self.pending_entries: dict[str, dict] = {}
        self.pending_exits: dict[str, int] = {}
        self.pending_sl_exit: dict[str, float] = {}
        self._sl_cooldown_until_ms: dict[tuple[str, str], int] = {}
        self._warm_pairs: set[str] = set()

        self.realized_usd: float = 0.0
        self.closed_fees_usd: float = 0.0
        self.cash_usd: float = self.capital_usd
        self.peak_usd: float = self.capital_usd
        self._last_rebase_ts = None

        now_mono = time.monotonic()
        self._last_reload_mono: float = now_mono
        self._last_status_mono: float = 0.0
        self._last_mark_mono: float = 0.0
        self._last_rail_check_mono: float = 0.0
        self._rails_blocked_until_mono: float = 0.0
        self._rails_blocked: bool = False

        with self._lock:
            self._init_locked()

    # ------------------------------------------------------------ thread-safe helpers
    def open_coin_map(self) -> dict[str, str]:
        """Thread-safe mapping of ``{hl_coin: pair}`` for all currently open positions."""
        with self._lock:
            return {
                str(pos["hl_coin"]): str(pair)
                for pair, pos in self._open.items()
                if pos.get("hl_coin")
            }

    def update_pair_specs(self, specs: dict[str, SpotPairSpec]) -> None:
        """Cache latest ``SpotPairSpec.sz_decimals`` per pair for quantized size preparation."""
        with self._lock:
            for pair, spec in (specs or {}).items():
                try:
                    self._sz_decimals[str(pair)] = max(0, int(spec.sz_decimals))
                except (AttributeError, TypeError, ValueError):
                    continue

    def prepare_entry_qty(
        self,
        pair: str,
        target_notional: float,
        entry_px: float,
        *,
        quantize: bool | None = None,
    ) -> tuple[float, float, int | None]:
        """Compute ``(qty, effective_notional_usd, sz_decimals)`` for an entry.

        When ``quantize`` is enabled and ``sz_decimals`` is known for ``pair``, floors ``qty`` via
        ``round_spot_size`` and recomputes ``effective_notional_usd = qty * entry_px`` to preserve
        exact cash/equity conservation.
        """
        raw_qty = target_notional / entry_px
        sz_dec = self._sz_decimals.get(pair)
        do_q = self.quantize_qty if quantize is None else bool(quantize)
        if do_q and sz_dec is not None:
            q_qty = round_spot_size(raw_qty, sz_dec, reduce_only=False)
            if not (math.isfinite(q_qty) and q_qty > 0.0):
                return 0.0, 0.0, sz_dec
            return float(q_qty), float(q_qty * entry_px), sz_dec
        return float(raw_qty), float(target_notional), sz_dec

    def rehydrate_after_gap(self) -> None:
        """Re-hydrate closed active-TF and forming-bar 1m Parquet bars after a prolonged WS disconnect."""
        with self._lock:
            self._hydrate_history_locked()

    def on_ws_connect(self, ws_session_id: int) -> None:
        """Start a new continuous WebSocket session and clear any unconfirmed forming bars from prior sessions."""
        with self._lock:
            self._forming_bars.clear()
            self._ws_session_id = int(ws_session_id)

    def on_ws_disconnect(self) -> None:
        """Clear all unconfirmed forming WS bars on disconnect so stale snapshots are never promoted."""
        with self._lock:
            self._forming_bars.clear()
            self._ws_session_id += 1

    # ------------------------------------------------------------ init & reload
    def _init_locked(self) -> None:
        with transaction() as conn:
            self._load_snapshot_locked(conn, is_reload=False)
            self._restore_positions_locked(conn)
        self._hydrate_history_locked()
        with transaction() as conn:
            self._recompute_cash_locked()
            self._write_status_locked(conn, force=True)

    def _clear_snapshot_locked(self) -> None:
        self.snapshot = None
        self.artifact = None
        self.snapshot_id = None
        self.strategy = None
        self.spec = None
        self.hold_s = 0.0
        self.stop_loss_frac = None
        self.deployable = False
        self.waiting_for_model = True
        self.pending_entries.clear()
        self._snap_max_positions = None
        self._snap_risk_budget = None
        self._snap_top_n = None
        self._snap_min_vol24_usd = None
        self._cfg_at_snap_max_positions = None
        self._cfg_at_snap_risk_budget = None
        self._cfg_at_snap_top_n = None
        self._cfg_at_snap_min_vol24_usd = None
        self._sync_runtime_config_locked()

    def _sync_runtime_config_locked(self) -> None:
        """Sync runtime config & optional ``ops.runtime_overrides`` cleanly without sticky overrides.

        Honors explicit constructor overrides (``_max_positions_override``, ``_risk_budget_override``),
        applies live overrides for ``HL_SPOT_MR_MAX_POSITIONS``, ``HL_SPOT_MR_RISK_BUDGET``,
        ``HL_SPOT_MR_TOP_N``, and ``HL_SPOT_MR_MIN_VOL24_USD``, cleanly reverts to baseline when cleared,
        and keeps ``self.hourly.{order_usd, top_n, min_vol24_usd}`` synchronized.
        """
        ov = _active_runtime_overrides()

        if self._max_positions_override is None:
            cfg_mp = max(1, int(config.HL_SPOT_MR_MAX_POSITIONS))
            if ov is not None and "HL_SPOT_MR_MAX_POSITIONS" in ov:
                if self._cfg_at_snap_max_positions is not None and cfg_mp != self._cfg_at_snap_max_positions:
                    new_mp = cfg_mp
                else:
                    new_mp = _override_int(ov, "HL_SPOT_MR_MAX_POSITIONS", cfg_mp, min_val=1)
            else:
                if self._cfg_at_snap_max_positions is None and self._snap_max_positions is not None:
                    self._cfg_at_snap_max_positions = cfg_mp
                if self._snap_max_positions is not None and cfg_mp == self._cfg_at_snap_max_positions:
                    new_mp = self._snap_max_positions
                else:
                    new_mp = cfg_mp
            self.max_positions = max(1, int(new_mp))

        if self._risk_budget_override is None:
            cfg_rb_raw = float(config.HL_SPOT_MR_RISK_BUDGET)
            cfg_rb = max(0.0, cfg_rb_raw) if math.isfinite(cfg_rb_raw) else 0.0
            if ov is not None and "HL_SPOT_MR_RISK_BUDGET" in ov:
                if self._cfg_at_snap_risk_budget is not None and not math.isclose(
                    cfg_rb, self._cfg_at_snap_risk_budget, rel_tol=0.0, abs_tol=1e-12
                ):
                    new_rb = cfg_rb
                else:
                    new_rb = _override_float(ov, "HL_SPOT_MR_RISK_BUDGET", cfg_rb, min_val=0.0)
            else:
                if self._cfg_at_snap_risk_budget is None and self._snap_risk_budget is not None:
                    self._cfg_at_snap_risk_budget = cfg_rb
                if self._snap_risk_budget is not None and math.isclose(
                    cfg_rb, self._cfg_at_snap_risk_budget, rel_tol=0.0, abs_tol=1e-12
                ):
                    new_rb = self._snap_risk_budget
                else:
                    new_rb = cfg_rb
            self.risk_budget = max(0.0, float(new_rb))

        cfg_top_n = max(1, int(config.HL_SPOT_MR_TOP_N))
        if ov is not None and "HL_SPOT_MR_TOP_N" in ov:
            if self._cfg_at_snap_top_n is not None and cfg_top_n != self._cfg_at_snap_top_n:
                new_top_n = cfg_top_n
            else:
                new_top_n = _override_int(ov, "HL_SPOT_MR_TOP_N", cfg_top_n, min_val=1)
        else:
            if self._cfg_at_snap_top_n is None and self._snap_top_n is not None:
                self._cfg_at_snap_top_n = cfg_top_n
            if self._snap_top_n is not None and cfg_top_n == self._cfg_at_snap_top_n:
                new_top_n = self._snap_top_n
            else:
                new_top_n = cfg_top_n
        self.top_n = max(1, int(new_top_n))

        cfg_v24_raw = float(config.HL_SPOT_MR_MIN_VOL24_USD)
        cfg_v24 = max(0.0, cfg_v24_raw) if math.isfinite(cfg_v24_raw) else 0.0
        if ov is not None and "HL_SPOT_MR_MIN_VOL24_USD" in ov:
            if self._cfg_at_snap_min_vol24_usd is not None and not math.isclose(
                cfg_v24, self._cfg_at_snap_min_vol24_usd, rel_tol=0.0, abs_tol=1e-9
            ):
                new_v24 = cfg_v24
            else:
                new_v24 = _override_float(ov, "HL_SPOT_MR_MIN_VOL24_USD", cfg_v24, min_val=0.0)
        else:
            if self._cfg_at_snap_min_vol24_usd is None and self._snap_min_vol24_usd is not None:
                self._cfg_at_snap_min_vol24_usd = cfg_v24
            if self._snap_min_vol24_usd is not None and math.isclose(
                cfg_v24, self._cfg_at_snap_min_vol24_usd, rel_tol=0.0, abs_tol=1e-9
            ):
                new_v24 = self._snap_min_vol24_usd
            else:
                new_v24 = cfg_v24
        self.min_vol24_usd = max(0.0, float(new_v24))

        self.hourly.order_usd = (_MAX_GROSS_FRAC * self.capital_usd) / self.max_positions
        self.hourly.top_n = self.top_n
        self.hourly.min_vol24_usd = self.min_vol24_usd

    def _apply_snapshot_config_locked(self, art: dict, sel: dict) -> bool:
        cfg = art.get("config") if isinstance(art.get("config"), dict) else {}
        ov = _active_runtime_overrides()

        raw_tf = str(sel.get("timeframe") or cfg.get("timeframe") or "1h").strip()
        tf_spec = mr_1h.TIMEFRAME_SPECS.get(raw_tf)
        if tf_spec is None or tf_spec.diagnostic_only:
            raise ValueError(f"unsupported or diagnostic-only timeframe: {raw_tf!r}")
        tf_changed = raw_tf != self.timeframe
        self.timeframe = raw_tf
        self.tf_spec = tf_spec

        self._snap_max_positions = None
        if self._max_positions_override is None:
            cfg_mp = cfg.get("max_positions")
            if cfg_mp is not None and not isinstance(cfg_mp, bool):
                try:
                    self._snap_max_positions = max(1, int(cfg_mp))
                except (TypeError, ValueError):
                    self._snap_max_positions = None
            self._cfg_at_snap_max_positions = (
                None if (ov is not None and "HL_SPOT_MR_MAX_POSITIONS" in ov)
                else max(1, int(config.HL_SPOT_MR_MAX_POSITIONS))
            )

        self._snap_risk_budget = None
        if self._risk_budget_override is None:
            rb = _nonneg_float(cfg.get("risk_budget"), default=-1.0)
            if rb > 0.0:
                self._snap_risk_budget = float(rb)
            cfg_rb_raw = float(config.HL_SPOT_MR_RISK_BUDGET)
            self._cfg_at_snap_risk_budget = (
                None if (ov is not None and "HL_SPOT_MR_RISK_BUDGET" in ov)
                else (max(0.0, cfg_rb_raw) if math.isfinite(cfg_rb_raw) else 0.0)
            )

        self._snap_top_n = None
        cfg_top_n = cfg.get("top_n")
        if cfg_top_n is not None and not isinstance(cfg_top_n, bool):
            try:
                self._snap_top_n = max(1, int(cfg_top_n))
            except (TypeError, ValueError):
                self._snap_top_n = None
        self._cfg_at_snap_top_n = (
            None if (ov is not None and "HL_SPOT_MR_TOP_N" in ov)
            else max(1, int(config.HL_SPOT_MR_TOP_N))
        )

        self._snap_min_vol24_usd = None
        cfg_v24 = _nonneg_float(cfg.get("min_vol24_usd"), default=-1.0)
        if cfg_v24 >= 0.0:
            self._snap_min_vol24_usd = float(cfg_v24)
        cfg_v24_raw = float(config.HL_SPOT_MR_MIN_VOL24_USD)
        self._cfg_at_snap_min_vol24_usd = (
            None if (ov is not None and "HL_SPOT_MR_MIN_VOL24_USD" in ov)
            else (max(0.0, cfg_v24_raw) if math.isfinite(cfg_v24_raw) else 0.0)
        )

        cfg_hm = _pos_float(cfg.get("fee_hurdle_mult"))
        self.fee_hurdle_mult = cfg_hm if cfg_hm is not None else float(config.HL_SPOT_MR_FEE_HURDLE_MULT)

        cfg_cd = cfg.get("sl_cooldown_bars")
        if cfg_cd is not None and not isinstance(cfg_cd, bool):
            try:
                self.sl_cooldown_bars = max(0, int(cfg_cd))
            except (TypeError, ValueError):
                self.sl_cooldown_bars = max(0, int(config.HL_SPOT_MR_SL_COOLDOWN_BARS))
        else:
            self.sl_cooldown_bars = max(0, int(config.HL_SPOT_MR_SL_COOLDOWN_BARS))

        if tf_changed:
            self.hourly = mr_1h.HourlyBarState(
                timeframe=self.timeframe,
                order_usd=(_MAX_GROSS_FRAC * self.capital_usd) / self.max_positions,
                fee_hurdle_mult=self.fee_hurdle_mult,
                min_vol24_usd=self.min_vol24_usd,
                top_n=self.top_n,
            )
            self._forming_bars.clear()
            self._warm_pairs.clear()
            self._last_liq.clear()
        else:
            self.hourly.fee_hurdle_mult = self.fee_hurdle_mult
        self._sync_runtime_config_locked()
        return tf_changed

    def _load_snapshot_locked(self, conn, *, is_reload: bool) -> bool:
        """Load or refresh the latest ``hl_spot_mr_1h`` snapshot for paper trading.

        Returns ``True`` if snapshot state changed.
        """
        try:
            snap, is_deployable = mr_1h.latest_for_paper(conn)
        except Exception as e:
            log.warning("hl_spot_mr_session failed to query latest snapshot: %s", e)
            return False

        if snap is None:
            if not is_reload:
                log.info("hl_spot_mr_session waiting for hl_spot_mr_1h model snapshot (book=%s)", BOOK)
            changed = (not self.waiting_for_model) or (self.snapshot is not None) or bool(self.pending_entries)
            # Always clear snapshot metadata & pending entries while preserving open positions and their exits.
            self._clear_snapshot_locked()
            return changed

        snap_id = int(snap["id"])
        if self.snapshot_id == snap_id:
            if bool(is_deployable) != self.deployable:
                self.deployable = bool(is_deployable)
                log.info("hl_spot_mr_session snapshot #%d deployable changed to %s", snap_id, self.deployable)
                return True
            return False

        try:
            art = mr_1h.load_verified_artifact(
                snap["path"], expected_sha256=snap["sha256"], allow_root=config.BRAIN_DIR,
            )
        except Exception as e:
            log.warning("hl_spot_mr_session failed to load verified snapshot #%d (%s): %s", snap_id, snap.get("path"), e)
            return False

        sel = art.get("selected") or {}
        strat = str(sel.get("strategy") or "")
        if strat not in mr_1h.STRAT_SPECS:
            log.warning("hl_spot_mr_session snapshot #%d has unknown strategy %r; skipping", snap_id, strat)
            return False

        cfg = art.get("config") if isinstance(art.get("config"), dict) else {}
        raw_tf = str(sel.get("timeframe") or cfg.get("timeframe") or "1h").strip()
        tf_spec = mr_1h.TIMEFRAME_SPECS.get(raw_tf)
        if tf_spec is None or tf_spec.diagnostic_only:
            log.warning(
                "hl_spot_mr_session snapshot #%d has unsupported or diagnostic-only timeframe %r; failing closed",
                snap_id, raw_tf,
            )
            changed = (not self.waiting_for_model) or (self.snapshot is not None) or bool(self.pending_entries)
            self._clear_snapshot_locked()
            return changed

        spec = mr_1h.STRAT_SPECS[strat]
        tf_changed = self._apply_snapshot_config_locked(art, sel)
        if is_reload and tf_changed:
            self._needs_rehydrate = True
        self.snapshot = snap
        self.artifact = art
        self.snapshot_id = snap_id
        self.strategy = strat
        self.spec = spec
        max_hold_bars = _max_hold_bars_for(spec, self.tf_spec)
        self.hold_s = _hold_s_for(spec, self.tf_spec, max_hold_bars)
        self.stop_loss_frac = _resolve_stop_loss_frac(sel)
        self.deployable = bool(is_deployable)
        self.waiting_for_model = False

        # On reload, drop stale pending entries from the old model while keeping all open positions & their exits.
        self.pending_entries.clear()
        self.pending_exits = {p: ts for p, ts in self.pending_exits.items() if p in self._open}
        self.pending_sl_exit = {p: px for p, px in self.pending_sl_exit.items() if p in self._open}
        if tf_changed:
            log.info(
                "hl_spot_mr_session switched native timeframe to %s (recreated bar state; will re-hydrate)",
                self.timeframe,
            )
        log.info(
            "hl_spot_mr_session %s snapshot #%d: strategy=%s tf=%s sl=%s hold_bars=%d hold_h=%.1f "
            "top_n=%d min_vol24=%.0f rb=%.4f mp=%d deployable=%s open=%d",
            "reloaded" if is_reload else "loaded",
            snap_id, strat, self.timeframe, self.stop_loss_frac, max_hold_bars, self.hold_s / 3600.0,
            self.top_n, self.min_vol24_usd, self.risk_budget, self.max_positions,
            self.deployable, len(self._open),
        )
        return True

    def _load_sz_decimals_locked(self, conn) -> None:
        """Populate missing per-pair ``sz_decimals`` from latest ``hl_spot_universe_snapshots``."""
        try:
            rows = conn.execute(
                "SELECT DISTINCT ON (pair) pair, sz_decimals "
                "FROM hl_spot_universe_snapshots "
                "ORDER BY pair, ts DESC, id DESC"
            ).fetchall()
            for r in rows:
                pair = str(r["pair"])
                if pair not in self._sz_decimals and r.get("sz_decimals") is not None:
                    self._sz_decimals[pair] = max(0, int(r["sz_decimals"]))
        except Exception as e:
            log.debug("hl_spot_mr_session could not load sz_decimals from universe snapshots: %s", e)

    def _restore_positions_locked(self, conn) -> None:
        self._load_sz_decimals_locked(conn)
        self._open.clear()
        open_rows = conn.execute(
            "SELECT * FROM hl_spot_positions WHERE book = %s AND status = 'open' ORDER BY id",
            (BOOK,),
        ).fetchall()
        for r in open_rows:
            pair = str(r["pair"])
            detail = _json_dict(r.get("detail"))
            opened_at = r["opened_at"]
            opened_at_ms = int(opened_at.timestamp() * 1000.0)
            strat = str(r["strategy"])
            pos_hold_s = _pos_float(detail.get("hold_s"))
            if pos_hold_s is None:
                pos_tf_name = str(detail.get("timeframe") or self.timeframe)
                pos_tf = mr_1h.TIMEFRAME_SPECS.get(pos_tf_name, self.tf_spec)
                if strat in mr_1h.STRAT_SPECS:
                    pos_hold_s = _hold_s_for(mr_1h.STRAT_SPECS[strat], pos_tf)
                elif self.hold_s > 0.0:
                    pos_hold_s = self.hold_s
                else:
                    pos_hold_s = 16.0 * 3600.0
            entry_px = float(r["entry_px"])
            mark_px = _pos_float(r.get("mark_px")) or entry_px
            pos = {
                "id": int(r["id"]),
                "pair": pair,
                "hl_coin": str(r["hl_coin"]),
                "strategy": strat,
                "snapshot_id": int(r["snapshot_id"]) if r.get("snapshot_id") is not None else None,
                "opened_at": opened_at,
                "opened_at_ms": opened_at_ms,
                "entry_px": entry_px,
                "mark_px": mark_px,
                "qty": float(r["qty"]),
                "notional_usd": float(r["notional_usd"]),
                "entry_fee_usd": float(r.get("entry_fee_usd") or 0.0),
                "stop_loss_frac": _pos_float(r.get("stop_loss_frac")),
                "hold_s": float(pos_hold_s),
                "detail": detail,
            }
            self._open[pair] = pos
            self._last_close.setdefault(pair, mark_px)

        closed = conn.execute(
            "SELECT COALESCE(SUM(realized_usd), 0.0) AS realized, "
            "COALESCE(SUM(entry_fee_usd + exit_fee_usd), 0.0) AS fees "
            "FROM hl_spot_positions WHERE book = %s AND status = 'closed'",
            (BOOK,),
        ).fetchone()
        self.realized_usd = float(closed["realized"] or 0.0) if closed else 0.0
        self.closed_fees_usd = float(closed["fees"] or 0.0) if closed else 0.0
        self._recompute_cash_locked()

        rebase = rails.book_rebase_at(conn, BOOK)
        self._last_rebase_ts = rebase
        peak_row = conn.execute(
            "SELECT COALESCE(MAX(equity_usd), 0.0) AS pk FROM hl_spot_equity "
            "WHERE book = %s AND (%s::timestamptz IS NULL OR ts > %s)",
            (BOOK, rebase, rebase),
        ).fetchone()
        pk_db = float(peak_row["pk"] or 0.0) if peak_row else 0.0
        eq_now = self._equity_usd_locked()
        self.peak_usd = max(pk_db, eq_now) if rebase is not None else max(self.capital_usd, pk_db, eq_now)

        # Repopulate unexpired post-stop-loss cooldowns across restarts to prevent falling-knife re-entry.
        self._sl_cooldown_until_ms.clear()
        if self.sl_cooldown_bars > 0:
            now_ms = int(time.time() * 1000)
            sl_rows = conn.execute(
                "SELECT p.pair, p.strategy, m.last_closed_at, p.detail "
                "FROM ("
                "    SELECT pair, strategy, MAX(closed_at) AS last_closed_at "
                "    FROM hl_spot_positions "
                "    WHERE book = %s AND status = 'closed' AND exit_kind = 'stop_loss' AND closed_at IS NOT NULL "
                "    GROUP BY pair, strategy"
                ") m "
                "JOIN hl_spot_positions p "
                "  ON p.book = %s AND p.status = 'closed' AND p.exit_kind = 'stop_loss' "
                " AND p.pair = m.pair AND p.strategy = m.strategy AND p.closed_at = m.last_closed_at "
                "ORDER BY p.id DESC",
                (BOOK, BOOK),
            ).fetchall()
            for r in sl_rows:
                closed_at = r.get("last_closed_at")
                if closed_at is None:
                    continue
                detail = _json_dict(r.get("detail"))
                pos_tf_name = str(detail.get("timeframe") or self.timeframe)
                pos_tf = mr_1h.TIMEFRAME_SPECS.get(pos_tf_name, self.tf_spec)
                closed_at_ms = int(closed_at.timestamp() * 1000.0)
                until_ms = closed_at_ms + self.sl_cooldown_bars * int(pos_tf.iv_ms)
                if until_ms > now_ms:
                    key = (str(r["pair"]), str(r["strategy"]))
                    prev_until = self._sl_cooldown_until_ms.get(key, 0)
                    if until_ms > prev_until:
                        self._sl_cooldown_until_ms[key] = until_ms
            if self._sl_cooldown_until_ms:
                log.info(
                    "hl_spot_mr_session restored %d active stop-loss cooldown(s) across restart",
                    len(self._sl_cooldown_until_ms),
                )

        if self._open:
            log.info(
                "hl_spot_mr_session restored %d open position(s), realized=%.2f, cash=%.2f, eq=%.2f, peak=%.2f (rebase=%s)",
                len(self._open), self.realized_usd, self.cash_usd, eq_now, self.peak_usd, rebase,
            )

    def _hydrate_1m_current_hour_locked(self, pairs_order: list[str]) -> int:
        """Replay forming-bar ``1m/*.parquet`` candles strictly after the last closed TF bar (UBTC first)."""
        dir_1m = self.history_dir / "1m"
        if not dir_1m.exists():
            return 0

        replayed = 0
        bar_iv_ms = int(self.tf_spec.iv_ms)
        for pair in pairs_order:
            st = self.hourly._pairs.get(pair)
            if st is None or st.last_bar_ts_ms is None:
                continue
            cutoff_ms = int(st.last_bar_ts_ms) + bar_iv_ms
            try:
                fp = dir_1m / f"{safe_pair_name(pair)}.parquet"
            except ValueError as e:
                log.warning("hl_spot_mr_session skipping invalid 1m pair name %r: %s", pair, e)
                continue
            if not fp.exists():
                continue

            try:
                tbl = pq.read_table(fp, filters=[("ts_ms", ">=", cutoff_ms)])
                df = tbl.to_pandas()
            except Exception:
                try:
                    df = pd.read_parquet(fp)
                except Exception as e:
                    log.warning("hl_spot_mr_session skipping unreadable 1m parquet %s: %s", fp, e)
                    continue

            if df is None or df.empty:
                continue
            missing = [col for col in mr_1h.REQUIRED_BAR_COLS if col not in df.columns]
            if missing:
                log.warning("hl_spot_mr_session skipping 1m parquet %s missing columns %s", fp, missing)
                continue

            work = df[list(mr_1h.REQUIRED_BAR_COLS)].copy()
            work["ts_ms"] = pd.to_numeric(work["ts_ms"], errors="coerce")
            for col in ("open", "high", "low", "close", "volume"):
                work[col] = pd.to_numeric(work[col], errors="coerce")
            work["n_trades"] = pd.to_numeric(work["n_trades"], errors="coerce").fillna(0).astype(np.int64)
            work = work.dropna(subset=["ts_ms", "open", "high", "low", "close", "volume"])
            if work.empty:
                continue
            work["ts_ms"] = work["ts_ms"].astype(np.int64)
            work = work.loc[work["ts_ms"] >= cutoff_ms]
            if work.empty:
                continue
            work = work.sort_values("ts_ms", kind="mergesort").drop_duplicates(subset=["ts_ms"], keep="last")

            ts_a = work["ts_ms"].to_numpy(dtype=np.int64)
            o_a = work["open"].to_numpy(dtype=np.float64)
            h_a = work["high"].to_numpy(dtype=np.float64)
            l_a = work["low"].to_numpy(dtype=np.float64)
            c_a = work["close"].to_numpy(dtype=np.float64)
            v_a = work["volume"].to_numpy(dtype=np.float64)
            nt_a = work["n_trades"].to_numpy(dtype=np.int64)
            hl_coin = str(work["hl_coin"].iloc[-1] or st.hl_coin or pair)

            sl_triggered = pair in self.pending_sl_exit
            for i in range(len(ts_a)):
                if not all(math.isfinite(x) for x in (o_a[i], h_a[i], l_a[i], c_a[i], v_a[i])):
                    continue
                if o_a[i] <= 0.0 or h_a[i] <= 0.0 or l_a[i] <= 0.0 or c_a[i] <= 0.0 or h_a[i] < l_a[i] or v_a[i] < 0.0:
                    continue
                vol_usd = float(v_a[i]) * float(c_a[i])
                self.hourly.update_minute(
                    pair,
                    hl_coin,
                    int(ts_a[i]),
                    open_px=float(o_a[i]),
                    high_px=float(h_a[i]),
                    low_px=float(l_a[i]),
                    close_px=float(c_a[i]),
                    vol_usd=vol_usd,
                    n_trades=max(0, int(nt_a[i])),
                )
                self._last_close[pair] = float(c_a[i])
                pos = self._open.get(pair)
                if pos is not None and int(ts_a[i]) + 60_000 - 1 >= int(pos["opened_at_ms"]):
                    pos["mark_px"] = float(c_a[i])
                if not sl_triggered and pos is not None and int(ts_a[i]) >= int(pos["opened_at_ms"]):
                    sl_lvl = _sl_trigger_price(pos)
                    if sl_lvl is not None and l_a[i] <= sl_lvl:
                        breach_ref = min(float(c_a[i]), sl_lvl)
                        self.pending_sl_exit[pair] = breach_ref
                        sl_triggered = True
                        log.warning(
                            "hl_spot_mr_session detected forming-bar 1m downtime SL breach for %s "
                            "(minute ts=%d low=%.6g <= sl=%.6g)",
                            pair, int(ts_a[i]), float(l_a[i]), sl_lvl,
                        )
                replayed += 1

        return replayed

    def _recover_entry_hour_sl_from_1m_locked(self) -> int:
        """Scan ``1m/*.parquet`` from ``opened_at`` onward for EVERY open position to recover entry-hour SL breaches.

        Closed 1h bar recovery skips bars whose open ``ts_ms < opened_at_ms`` (skipping the entire entry hour when
        ``opened_at_ms`` is mid-hour), and ``_hydrate_1m_current_hour_locked`` only scans after the last closed 1h bar.
        Scanning 1m history directly from ``opened_at_ms`` closes that restart blind spot without pre-entry lookahead.
        """
        dir_1m = self.history_dir / "1m"
        if not self._open or not dir_1m.exists():
            return 0

        breaches = 0
        for pair, pos in sorted(self._open.items()):
            opened_at_ms = int(pos["opened_at_ms"])
            sl_lvl_opt = _sl_trigger_price(pos)
            has_sl = sl_lvl_opt is not None
            sl_lvl = float(sl_lvl_opt) if has_sl else float("nan")
            entry_min_start = (opened_at_ms // 60_000) * 60_000
            try:
                fp = dir_1m / f"{safe_pair_name(pair)}.parquet"
            except ValueError as e:
                log.warning("hl_spot_mr_session skipping invalid 1m pair name %r during SL recovery: %s", pair, e)
                continue
            if not fp.exists():
                continue

            try:
                tbl = pq.read_table(fp, filters=[("ts_ms", ">=", entry_min_start)])
                df = tbl.to_pandas()
            except Exception:
                try:
                    df = pd.read_parquet(fp)
                except Exception as e:
                    log.warning("hl_spot_mr_session unreadable 1m parquet %s during SL recovery: %s", fp, e)
                    continue
            if df is None or df.empty:
                continue
            if not all(col in df.columns for col in ("ts_ms", "low", "close")):
                continue

            work = df[["ts_ms", "low", "close"]].copy()
            work["ts_ms"] = pd.to_numeric(work["ts_ms"], errors="coerce")
            work["low"] = pd.to_numeric(work["low"], errors="coerce")
            work["close"] = pd.to_numeric(work["close"], errors="coerce")
            work = work.dropna(subset=["ts_ms", "low", "close"])
            if work.empty:
                continue
            work["ts_ms"] = work["ts_ms"].astype(np.int64)
            work = work.loc[(work["ts_ms"] + 60_000) > opened_at_ms]
            if work.empty:
                continue
            work = work.sort_values("ts_ms", kind="mergesort").drop_duplicates(subset=["ts_ms"], keep="last")

            ts_a = work["ts_ms"].to_numpy(dtype=np.int64)
            lo_a = work["low"].to_numpy(dtype=np.float64)
            c_a = work["close"].to_numpy(dtype=np.float64)

            if len(c_a) > 0 and math.isfinite(c_a[-1]) and c_a[-1] > 0.0:
                self._last_close.setdefault(pair, float(c_a[-1]))
                if int(ts_a[-1]) + 60_000 - 1 >= opened_at_ms:
                    pos["mark_px"] = float(c_a[-1])

            if not has_sl:
                continue
            for i in range(len(ts_a)):
                t_i = int(ts_a[i])
                lo_i = float(lo_a[i])
                c_i = float(c_a[i])
                if not (math.isfinite(lo_i) and math.isfinite(c_i) and lo_i > 0.0 and c_i > 0.0):
                    continue
                # Strictly after entry: intrabar low is guaranteed post-entry.
                # Entry minute itself (t_i < opened_at_ms < t_i + 60_000): only minute close is guaranteed post-entry.
                hit = (lo_i <= sl_lvl) if (t_i >= opened_at_ms) else (c_i <= sl_lvl)
                if hit:
                    breach_ref = min(c_i, sl_lvl)
                    prev = self.pending_sl_exit.get(pair)
                    self.pending_sl_exit[pair] = min(prev, breach_ref) if prev is not None else breach_ref
                    breaches += 1
                    log.warning(
                        "hl_spot_mr_session recovered entry-hour/downtime 1m SL breach for %s "
                        "(opened_at=%d, 1m ts=%d, low=%.6g, close=%.6g <= sl=%.6g)",
                        pair, opened_at_ms, t_i, lo_i, c_i, sl_lvl,
                    )
                    break
        return breaches

    def _hydrate_history_locked(self) -> None:
        self._forming_bars.clear()
        if self.timeframe == "1h":
            bars_by_pair = mr_1h.load_hourly_parquet(history_dir=self.history_dir)
            already_native = False
        elif self.timeframe == "4h":
            bars_by_pair = mr_1h.load_4h_parquet(history_dir=self.history_dir)
            already_native = True
        elif self.timeframe == "1d":
            bars_by_pair = mr_1h.load_daily_parquet(history_dir=self.history_dir)
            if not bars_by_pair:
                bars_1h = mr_1h.load_hourly_parquet(history_dir=self.history_dir)
                bars_by_pair = mr_1h.resample_from_1h(bars_1h, "1d") if bars_1h else {}
            already_native = True
        else:
            bars_by_pair = mr_1h.load_hourly_parquet(history_dir=self.history_dir)
            already_native = False

        if not bars_by_pair:
            n_sl = self._recover_entry_hour_sl_from_1m_locked()
            self._needs_rehydrate = False
            log.info(
                "hl_spot_mr_session no historical %s parquet bars found in %s (1m_sl_breaches=%d)",
                self.timeframe, self.history_dir, n_sl,
            )
            return

        if already_native:
            keep_rows = _HYDRATE_MAX_BARS
        else:
            hours_per_bar = max(1, int(self.tf_spec.iv_ms // mr_1h.HOUR_MS))
            keep_rows = _HYDRATE_MAX_BARS * hours_per_bar + (2 * hours_per_bar if hours_per_bar > 1 else 0)

        # Synchronized multi-pair hydration (UBTC/USDC and cross-sectional Top-K aligned at each bar ts).
        ordered = sorted(bars_by_pair.keys(), key=lambda p: (0 if p == mr_1h.UBTC_PAIR else 1, p))
        bars_map: dict[str, pd.DataFrame] = {}
        for pair in ordered:
            df = bars_by_pair[pair]
            if df is None or df.empty:
                continue
            bars_map[pair] = df.iloc[-keep_rows:].reset_index(drop=True)

        if not bars_map:
            self._recover_entry_hour_sl_from_1m_locked()
            self._needs_rehydrate = False
            return
        if already_native:
            evals_by_pair = self.hourly.hydrate_all_hourly_bars(
                bars_map, max_bars=_HYDRATE_MAX_BARS, already_native=True,
            )
        else:
            evals_by_pair = self.hourly.hydrate_all_hourly_bars(
                bars_map, max_bars=_HYDRATE_MAX_BARS,
            )
        for pair in ordered:
            tail = bars_map.get(pair)
            if tail is None or tail.empty:
                continue
            evals = evals_by_pair.get(pair) or []
            if evals:
                last_ev = evals[-1]
                atr_raw = _finite_float(last_ev.atr14_pct)
                self._last_liq[pair] = {
                    "vol24_usd": float(last_ev.vol24_usd),
                    "med_vol1h_usd": float(last_ev.med_vol1h_usd),
                    "trades24": int(last_ev.trades24),
                    "atr14_pct": atr_raw if (atr_raw is not None and atr_raw >= 0.0) else float("nan"),
                    "bars_per_day": float(self.tf_spec.bars_per_day),
                }
                pos = self._open.get(pair)
                if pos is None:
                    self._last_close.setdefault(pair, float(last_ev.close))
                elif int(last_ev.sig_end_ms) >= int(pos["opened_at_ms"]):
                    self._last_close[pair] = float(last_ev.close)
                    pos["mark_px"] = float(last_ev.close)
                else:
                    self._last_close.setdefault(pair, float(pos["mark_px"]))
                st = self.hourly._pairs.get(pair)
                if st is not None and st.n_bars >= self.tf_spec.min_hist_bars:
                    self._warm_pairs.add(pair)

            # Recover exit signals & downtime SL breaches for open positions even if snapshot is temporarily absent.
            pos = self._open.get(pair)
            if pos is not None:
                pos_tf_name = str((pos.get("detail") or {}).get("timeframe") or self.timeframe)
                if pos_tf_name == self.timeframe:
                    for ev in reversed(evals):
                        if ev.sig_end_ms <= pos["opened_at_ms"]:
                            break
                        if ev.exits.get(pos["strategy"]):
                            self.pending_exits[pair] = int(ev.sig_end_ms)
                            break

                sl_lvl = _sl_trigger_price(pos)
                if sl_lvl is not None:
                    ts_a = tail["ts_ms"].to_numpy(dtype=np.int64)
                    lo_a = tail["low"].to_numpy(dtype=np.float64)
                    c_a = tail["close"].to_numpy(dtype=np.float64)
                    for i in range(len(ts_a)):
                        if int(ts_a[i]) < int(pos["opened_at_ms"]):
                            continue
                        if math.isfinite(lo_a[i]) and lo_a[i] <= sl_lvl:
                            breach_ref = min(float(c_a[i]), sl_lvl) if math.isfinite(c_a[i]) else float(sl_lvl)
                            self.pending_sl_exit[pair] = breach_ref
                            log.warning(
                                "hl_spot_mr_session detected downtime SL breach for %s (bar ts=%d low=%.6g <= sl=%.6g)",
                                pair, int(ts_a[i]), float(lo_a[i]), sl_lvl,
                            )
                            break

        n_1m = self._hydrate_1m_current_hour_locked(ordered)
        n_sl_1m = self._recover_entry_hour_sl_from_1m_locked()
        self._needs_rehydrate = False
        log.info(
            "hl_spot_mr_session hydrated %d pairs on tf=%s (%d warm >= %d bars, %d forming 1m bars, %d 1m SL recoveries) from %s",
            len(bars_map), self.timeframe, len(self._warm_pairs), self.tf_spec.min_hist_bars, n_1m, n_sl_1m, self.history_dir,
        )

    def maybe_reload(self, *, force: bool = False) -> bool:
        """Check for a newer ``hl_spot_mr_1h`` snapshot (throttled to ``_RELOAD_INTERVAL_S``)."""
        with self._lock:
            now_mono = time.monotonic()
            if not force and (now_mono - self._last_reload_mono) < _RELOAD_INTERVAL_S:
                return False
            self._last_reload_mono = now_mono
            try:
                with transaction() as conn:
                    changed = self._load_snapshot_locked(conn, is_reload=True)
                if self._needs_rehydrate:
                    self._hydrate_history_locked()
                if changed:
                    with transaction() as conn:
                        self._write_status_locked(conn, force=True)
                return changed
            except Exception as e:
                log.warning("hl_spot_mr_session maybe_reload failed: %s", e)
                return False

    # ------------------------------------------------------------ accounting helpers
    def _recompute_cash_locked(self) -> float:
        open_cost_total = sum(p["notional_usd"] + p["entry_fee_usd"] for p in self._open.values())
        self.cash_usd = float(self.capital_usd + self.realized_usd - open_cost_total)
        return self.cash_usd

    def _positions_usd_locked(self) -> float:
        return float(sum(p["qty"] * p["mark_px"] for p in self._open.values()))

    def _equity_usd_locked(self) -> float:
        return float(self.cash_usd + self._positions_usd_locked())

    def _total_fees_usd_locked(self) -> float:
        return float(self.closed_fees_usd + sum(p["entry_fee_usd"] for p in self._open.values()))

    def _fresh_l2_locked(self, pair: str, now_ms: int) -> dict | None:
        l2 = self._l2.get(pair)
        if l2 is None:
            return None
        age_ms = now_ms - int(l2["recv_ms"])
        if age_ms < -_L2_MAX_FUTURE_MS or age_ms > _L2_MAX_AGE_MS:
            return None
        return l2

    def _liq_for_locked(self, pair: str) -> tuple[float, float, float, float]:
        liq = self._last_liq.get(pair)
        if not liq:
            return 0.0, 100.0, float("nan"), float(self.tf_spec.bars_per_day)
        v24 = _nonneg_float(liq.get("vol24_usd"), 0.0)
        v1h = max(100.0, _nonneg_float(liq.get("med_vol1h_usd"), 100.0))
        atr = _finite_float(liq.get("atr14_pct"))
        atr_out = atr if (atr is not None and atr >= 0.0) else float("nan")
        bpd = _pos_float(liq.get("bars_per_day")) or float(self.tf_spec.bars_per_day)
        return v24, v1h, atr_out, bpd

    def _compute_buy_fill_locked(
        self,
        pair: str,
        ref_close: float,
        vol24_usd: float,
        med_vol1h_usd: float,
        atr_for_cost: float,
        order_usd: float,
        now_ms: int,
        *,
        bars_per_day: float | None = None,
    ) -> tuple[float, float, str] | None:
        """Return ``(effective_entry_px, entry_slip_bps, fill_src)`` or ``None`` if no valid price."""
        bpd = _pos_float(bars_per_day) or self.tf_spec.bars_per_day
        l2 = self._fresh_l2_locked(pair, now_ms)
        if l2 is not None and _pos_float(l2.get("ask")) is not None:
            ask = float(l2["ask"])
            imp = _impact_frac(med_vol1h_usd, atr_for_cost, order_usd, vol24_usd=vol24_usd, bars_per_day=bpd)
            fill_px = ask * (1.0 + imp)
            mid_ref = _pos_float(l2.get("mid")) or ask
            slip_bps = ((fill_px / mid_ref) - 1.0) * 1e4
            if math.isfinite(fill_px) and fill_px > 0.0:
                return fill_px, float(slip_bps), "l2_ask"

        px = _pos_float(ref_close)
        if px is None:
            return None
        sc = mr_1h.side_cost_frac(
            vol24_usd, med_vol1h_usd, atr_for_cost, order_usd, maker=False, bars_per_day=bpd,
        )
        slip_frac = max(0.0, sc - mr_1h.TAKER_FEE)
        fill_px = px * (1.0 + slip_frac)
        if not (math.isfinite(fill_px) and fill_px > 0.0):
            return None
        return float(fill_px), float(slip_frac * 1e4), "close_model"

    def _compute_sell_fill_locked(
        self,
        pair: str,
        ref_px: float,
        vol24_usd: float,
        med_vol1h_usd: float,
        atr_for_cost: float,
        order_usd: float,
        now_ms: int,
        *,
        is_stop_loss: bool = False,
        bars_per_day: float | None = None,
    ) -> tuple[float, float, str] | None:
        """Return ``(effective_exit_px, exit_slip_bps, fill_src)`` or ``None`` if no valid price."""
        bpd = _pos_float(bars_per_day) or self.tf_spec.bars_per_day
        px_ref = _pos_float(ref_px)
        l2 = self._fresh_l2_locked(pair, now_ms)
        if l2 is not None and _pos_float(l2.get("bid")) is not None:
            bid = float(l2["bid"])
            base_px = min(px_ref, bid) if (is_stop_loss and px_ref is not None) else bid
            imp = _impact_frac(med_vol1h_usd, atr_for_cost, order_usd, vol24_usd=vol24_usd, bars_per_day=bpd)
            fill_px = base_px * (1.0 - imp)
            mid_ref = _pos_float(l2.get("mid")) or base_px
            slip_bps = (1.0 - (fill_px / mid_ref)) * 1e4
            if math.isfinite(fill_px) and fill_px > 0.0:
                return float(fill_px), float(slip_bps), "l2_bid"

        if px_ref is None:
            return None
        sc = mr_1h.side_cost_frac(
            vol24_usd, med_vol1h_usd, atr_for_cost, order_usd, maker=False, bars_per_day=bpd,
        )
        slip_frac = max(0.0, sc - mr_1h.TAKER_FEE)
        fill_px = px_ref * (1.0 - slip_frac)
        if not (math.isfinite(fill_px) and fill_px > 0.0):
            return None
        return float(fill_px), float(slip_frac * 1e4), "close_model"

    # ------------------------------------------------------------ persistence helpers
    def _tf_boundary_ok(self, sig_end_ms: int) -> bool:
        if self.timeframe == "1h" or self.tf_spec.iv_ms <= mr_1h.HOUR_MS:
            return True
        return (int(sig_end_ms) % int(self.tf_spec.iv_ms)) == 0

    def _record_eval_locked(self, ev: mr_1h.BarEvaluation) -> None:
        atr_raw = _finite_float(ev.atr14_pct)
        atr_clean = atr_raw if (atr_raw is not None and atr_raw >= 0.0) else float("nan")
        self._last_liq[ev.pair] = {
            "vol24_usd": float(ev.vol24_usd),
            "med_vol1h_usd": float(ev.med_vol1h_usd),
            "trades24": int(ev.trades24),
            "atr14_pct": atr_clean,
            "bars_per_day": float(self.tf_spec.bars_per_day),
        }
        st = self.hourly._pairs.get(ev.pair)
        if st is not None and st.n_bars >= self.tf_spec.min_hist_bars:
            self._warm_pairs.add(ev.pair)

        pos = self._open.get(ev.pair)
        if pos is not None and ev.exits.get(pos["strategy"]):
            pos_tf_name = str((pos.get("detail") or {}).get("timeframe") or self.timeframe)
            if pos_tf_name == self.timeframe:
                pos_tf = mr_1h.TIMEFRAME_SPECS.get(pos_tf_name, self.tf_spec)
                if pos_tf.iv_ms <= mr_1h.HOUR_MS or (int(ev.sig_end_ms) % int(pos_tf.iv_ms)) == 0:
                    self.pending_exits[ev.pair] = int(ev.sig_end_ms)

        if self.strategy is None or self.spec is None:
            return
        if not self._tf_boundary_ok(ev.sig_end_ms):
            return
        sig = ev.entries.get(self.strategy)
        if sig is not None and ev.pair not in self._open:
            cur_pe = self.pending_entries.get(ev.pair)
            if cur_pe is None or int(ev.sig_end_ms) > int(cur_pe["sig_end_ms"]):
                tgt_val = _pos_float(sig.get("target"))
                dist_val = _nonneg_float(sig.get("dist"), default=0.0)
                rt_val = _nonneg_float(sig.get("rt_est"), default=0.0)
                edge_raw = _finite_float(sig.get("edge_ratio"))
                edge_ratio = edge_raw if edge_raw is not None else (dist_val / max(rt_val, 1e-6))
                max_hold_bars = _max_hold_bars_for(self.spec, self.tf_spec)
                self.pending_entries[ev.pair] = {
                    "pair": ev.pair,
                    "hl_coin": ev.hl_coin,
                    "sig_end_ms": int(ev.sig_end_ms),
                    "close": float(ev.close),
                    "atr14_pct": atr_clean,
                    "vol24_usd": float(ev.vol24_usd),
                    "med_vol1h_usd": float(ev.med_vol1h_usd),
                    "trades24": int(ev.trades24),
                    "dist": dist_val,
                    "rt_est": rt_val,
                    "target": float(tgt_val) if tgt_val is not None else None,
                    "edge_ratio": float(edge_ratio),
                    "max_hold_bars": max_hold_bars,
                    "timeframe": self.timeframe,
                }

    def _persist_open_marks_locked(self, conn) -> None:
        if not self._open:
            return
        rows = [
            (float(pos["mark_px"]), int(pos["id"]))
            for pos in self._open.values()
            if math.isfinite(float(pos["mark_px"])) and float(pos["mark_px"]) > 0.0
        ]
        if not rows:
            return
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE hl_spot_positions SET mark_px = %s WHERE id = %s AND status = 'open'",
                rows,
            )

    def _write_equity_locked(self, conn, *, ts_ms: int | None = None, reason: str = "mark") -> None:
        self._recompute_cash_locked()
        pos_usd = self._positions_usd_locked()
        eq = self.cash_usd + pos_usd

        # Honor runtime drawdown rebases before updating peak_usd / checking drawdown halt.
        rebase = rails.book_rebase_at(conn, BOOK)
        if rebase != self._last_rebase_ts:
            peak_row = conn.execute(
                "SELECT COALESCE(MAX(equity_usd), 0.0) AS pk FROM hl_spot_equity "
                "WHERE book = %s AND (%s::timestamptz IS NULL OR ts > %s)",
                (BOOK, rebase, rebase),
            ).fetchone()
            pk_post_rebase = float(peak_row["pk"] or 0.0) if peak_row else 0.0
            self.peak_usd = max(pk_post_rebase, eq)
            self._last_rebase_ts = rebase
            log.info(
                "hl_spot_mr_session drawdown peak rebased at %s -> peak_usd=%.2f (eq=%.2f)",
                rebase, self.peak_usd, eq,
            )
        else:
            self.peak_usd = max(self.peak_usd, eq)

        self._persist_open_marks_locked(conn)
        dd = (1.0 - eq / self.peak_usd) if self.peak_usd > 0.0 else 0.0
        ts = _dt_from_ms(ts_ms) if ts_ms is not None else datetime.now(timezone.utc)
        conn.execute(
            "INSERT INTO hl_spot_equity "
            "(book, ts, equity_usd, cash_usd, positions_usd, peak_usd, drawdown, realized_usd, fee_usd, n_open, detail) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                BOOK, ts, float(eq), float(self.cash_usd), float(pos_usd),
                float(self.peak_usd), float(dd), float(self.realized_usd),
                float(self._total_fees_usd_locked()), int(len(self._open)),
                _json_dumps({
                    "reason": reason,
                    "snapshot_id": self.snapshot_id,
                    "strategy": self.strategy,
                    "timeframe": self.timeframe,
                    "deployable": self.deployable,
                }),
            ),
        )
        self._last_mark_mono = time.monotonic()

    def _write_status_locked(self, conn, *, force: bool = False, persist_marks: bool = True) -> None:
        now_mono = time.monotonic()
        if not force and (now_mono - self._last_status_mono) < _STATUS_INTERVAL_S:
            return
        if persist_marks:
            self._persist_open_marks_locked(conn)
        eq = self._equity_usd_locked()
        payload = {
            "book": BOOK,
            "circuit_id": CIRCUIT_ID,
            "snapshot_id": self.snapshot_id,
            "strategy": self.strategy,
            "timeframe": self.timeframe,
            "stop_loss_frac": self.stop_loss_frac,
            "deployable": bool(self.deployable),
            "training_wheels": bool(not self.deployable),
            "waiting_for_model": bool(self.waiting_for_model),
            "n_open": int(len(self._open)),
            "equity_usd": round(eq, 6),
            "cash_usd": round(self.cash_usd, 6),
            "realized_usd": round(self.realized_usd, 6),
            "pending_entries": int(len(self.pending_entries)),
            "warm_pairs": int(len(self._warm_pairs)),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        conn.execute(
            "INSERT INTO ui_settings (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (mr_1h.STATUS_KEY, _json_dumps(payload)),
        )
        self._last_status_mono = now_mono

    def flush_mark(self) -> None:
        """Persist an explicit equity mark and status snapshot (e.g., on clean shutdown)."""
        with self._lock:
            try:
                with transaction() as conn:
                    self._write_equity_locked(conn, reason="shutdown")
                    self._write_status_locked(conn, force=True, persist_marks=False)
            except Exception as e:
                log.warning("hl_spot_mr_session flush_mark failed: %s", e)

    # ------------------------------------------------------------ core processing
    def on_ws_rows(
        self,
        rows: list[tuple[str, dict]],
        *,
        now_ms: int | None = None,
        exits_only: bool = False,
        ws_session_id: int | None = None,
    ) -> dict:
        """Process a batch of ``(stream, row)`` tuples from ``hl_spot.stream`` (supports empty heartbeat calls).

        When ``exits_only=True`` (e.g. while gap recovery/rehydration is pending after a prolonged WS disconnect),
        live marks, intrabar stop-losses, pending target exits, and hold-timeout exits STILL execute normally
        while bar accumulation/finalization and new entries are strictly suppressed.
        """
        with self._lock:
            if ws_session_id is not None:
                sid = int(ws_session_id)
                if sid != self._ws_session_id:
                    self._forming_bars.clear()
                    self._ws_session_id = sid
            if exits_only and self._forming_bars:
                self._forming_bars.clear()

            now_mono = time.monotonic()
            reloaded = False
            if not exits_only and (now_mono - self._last_reload_mono) >= _RELOAD_INTERVAL_S:
                self._last_reload_mono = now_mono
                try:
                    with transaction() as conn:
                        reloaded = self._load_snapshot_locked(conn, is_reload=True)
                        self._load_sz_decimals_locked(conn)
                    if self._needs_rehydrate:
                        self._hydrate_history_locked()
                except Exception as e:
                    log.warning("hl_spot_mr_session periodic snapshot reload failed: %s", e)

            self._sync_runtime_config_locked()

            eff_now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
            batch_candles: dict[str, list[dict]] = {}
            evals: list[mr_1h.BarEvaluation] = []

            for stream_name, row in rows:
                if not isinstance(row, dict):
                    continue
                pair = str(row.get("pair") or "").strip()
                if not pair:
                    continue

                if stream_name == "l2":
                    bid = _pos_float(row.get("bid"))
                    ask = _pos_float(row.get("ask"))
                    mid = _pos_float(row.get("mid"))
                    if bid is None or ask is None or mid is None:
                        continue
                    recv_ms_val = row.get("recv_ms")
                    recv_ms = (
                        int(recv_ms_val)
                        if (recv_ms_val is not None and not isinstance(recv_ms_val, bool))
                        else eff_now_ms
                    )
                    if recv_ms <= 0:
                        recv_ms = eff_now_ms
                    spread_raw = _finite_float(row.get("spread_bps"))
                    if spread_raw is None or spread_raw <= 0.0:
                        spread_raw = ((ask - bid) / mid) * 1e4 if ask >= bid else 0.0
                    depth_raw = _nonneg_float(row.get("depth_usd"), 0.0)
                    self._l2[pair] = {
                        "bid": float(bid),
                        "ask": float(ask),
                        "mid": float(mid),
                        "spread_bps": float(spread_raw),
                        "l2_depth_usd": float(depth_raw),
                        "recv_ms": recv_ms,
                    }
                    if pair in self._open and -_L2_MAX_FUTURE_MS <= (eff_now_ms - recv_ms) <= _L2_MAX_AGE_MS:
                        self._open[pair]["mark_px"] = float(mid)

                elif stream_name == "candles_1m":
                    try:
                        ts_ms = int(row["ts_ms"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if ts_ms <= 0:
                        continue
                    o_px = _pos_float(row.get("open"))
                    h_px = _pos_float(row.get("high"))
                    l_px = _pos_float(row.get("low"))
                    c_px = _pos_float(row.get("close"))
                    if o_px is None or h_px is None or l_px is None or c_px is None or h_px < l_px:
                        continue
                    vol_usd = _finite_float(row.get("vol_usd"))
                    if vol_usd is None or vol_usd < 0.0:
                        vol_base = _nonneg_float(row.get("volume"), 0.0)
                        vol_usd = vol_base * c_px
                    try:
                        n_trades = max(0, int(row.get("n_trades") or 0))
                    except (TypeError, ValueError):
                        n_trades = 0
                    hl_coin = str(row.get("hl_coin") or pair).strip()
                    close_ts_raw = row.get("close_ts_ms")
                    close_ts_ms = (
                        int(close_ts_raw)
                        if (close_ts_raw is not None and not isinstance(close_ts_raw, bool))
                        else (ts_ms + 60_000 - 1)
                    )

                    if not exits_only:
                        ev = self.hourly.update_minute(
                            pair,
                            hl_coin,
                            ts_ms,
                            open_px=o_px,
                            high_px=h_px,
                            low_px=l_px,
                            close_px=c_px,
                            vol_usd=vol_usd,
                            n_trades=n_trades,
                            exchange_confirmed=bool(row.get("exchange_confirmed")),
                        )
                        if ev is not None:
                            evals.append(ev)

                    self._last_close[pair] = float(c_px)
                    if pair in self._open and close_ts_ms >= self._open[pair]["opened_at_ms"]:
                        self._open[pair]["mark_px"] = float(c_px)

                    batch_candles.setdefault(pair, []).append({
                        "low": float(l_px),
                        "close": float(c_px),
                        "ts_ms": ts_ms,
                        "close_ts_ms": close_ts_ms,
                    })

                elif stream_name in ("candles_closed", f"candles_{self.timeframe}"):
                    row_iv = str(row.get("interval") or "").strip()
                    if row_iv and row_iv != self.timeframe:
                        continue
                    try:
                        ts_ms = int(row["ts_ms"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if ts_ms <= 0 or (ts_ms % int(self.tf_spec.iv_ms)) != 0:
                        continue
                    o_px = _pos_float(row.get("open"))
                    h_px = _pos_float(row.get("high"))
                    l_px = _pos_float(row.get("low"))
                    c_px = _pos_float(row.get("close"))
                    if o_px is None or h_px is None or l_px is None or c_px is None or h_px < l_px:
                        continue
                    if h_px + 1e-12 < max(o_px, c_px) or l_px - 1e-12 > min(o_px, c_px):
                        continue
                    vol_usd = _finite_float(row.get("vol_usd"))
                    if vol_usd is None or vol_usd < 0.0:
                        vol_base = _nonneg_float(row.get("volume"), 0.0)
                        vol_usd = vol_base * c_px
                    try:
                        n_trades = max(0, int(row.get("n_trades") or 0))
                    except (TypeError, ValueError):
                        n_trades = 0
                    hl_coin = str(row.get("hl_coin") or pair).strip()
                    close_ts_raw = row.get("close_ts_ms")
                    close_ts_ms = (
                        int(close_ts_raw)
                        if (close_ts_raw is not None and not isinstance(close_ts_raw, bool))
                        else (ts_ms + int(self.tf_spec.iv_ms) - 1)
                    )

                    if stream_name == "candles_closed":
                        # Explicitly exchange-confirmed closed candle (e.g. REST candleSnapshot).
                        if not exits_only:
                            for k in [k for k in self._forming_bars if k[0] == pair and k[1] <= ts_ms]:
                                self._forming_bars.pop(k, None)
                            self.hourly.push_official_closed_bar(
                                pair,
                                hl_coin,
                                ts_ms,
                                open_px=o_px,
                                high_px=h_px,
                                low_px=l_px,
                                close_px=c_px,
                                vol_usd=vol_usd,
                                n_trades=n_trades,
                            )
                        self._last_close[pair] = float(c_px)
                        if pair in self._open and close_ts_ms >= self._open[pair]["opened_at_ms"]:
                            self._open[pair]["mark_px"] = float(c_px)
                    else:
                        # Hyperliquid WS candle updates are unclosed forming ticks (no isClosed flag).
                        # Buffer per (pair, ts_ms) and ONLY promote bucket T as exchange_confirmed once
                        # a strictly newer bucket T_next > T arrives on the same continuous WS session.
                        st_pair = self.hourly._pairs.get(pair)
                        already_finalized = (
                            st_pair is not None
                            and st_pair.last_bar_ts_ms is not None
                            and ts_ms <= st_pair.last_bar_ts_ms
                        )
                        has_newer_forming = any(
                            p == pair and b_ts > ts_ms for (p, b_ts) in self._forming_bars
                        )
                        if not exits_only and not already_finalized and not has_newer_forming:
                            older_keys = sorted(
                                k for k in self._forming_bars if k[0] == pair and k[1] < ts_ms
                            )
                            for k in older_keys:
                                prev_bar = self._forming_bars.pop(k)
                                if (
                                    prev_bar["ws_session_id"] == self._ws_session_id
                                    and prev_bar["timeframe"] == self.timeframe
                                ):
                                    self.hourly.push_official_closed_bar(
                                        pair,
                                        prev_bar["hl_coin"],
                                        int(prev_bar["ts_ms"]),
                                        open_px=prev_bar["open"],
                                        high_px=prev_bar["high"],
                                        low_px=prev_bar["low"],
                                        close_px=prev_bar["close"],
                                        vol_usd=prev_bar["vol_usd"],
                                        n_trades=prev_bar["n_trades"],
                                    )
                            self._forming_bars[(pair, ts_ms)] = {
                                "pair": pair,
                                "hl_coin": hl_coin,
                                "ts_ms": ts_ms,
                                "timeframe": self.timeframe,
                                "ws_session_id": self._ws_session_id,
                                "open": float(o_px),
                                "high": float(h_px),
                                "low": float(l_px),
                                "close": float(c_px),
                                "vol_usd": float(vol_usd),
                                "n_trades": int(n_trades),
                            }
                        if not already_finalized and not has_newer_forming:
                            self._last_close[pair] = float(c_px)
                            if pair in self._open and close_ts_ms >= self._open[pair]["opened_at_ms"]:
                                self._open[pair]["mark_px"] = float(c_px)

            # Finalize any UTC bars completed by eff_now_ms (suppressed while exits_only=True).
            if not exits_only:
                evals.extend(self.hourly.finalize_due(float(eff_now_ms) / 1000.0, grace_s=_GRACE_S))
                for ev in evals:
                    self._record_eval_locked(ev)
                if self._forming_bars:
                    for k in [
                        k for k in self._forming_bars
                        if (st_p := self.hourly._pairs.get(k[0])) is not None
                        and st_p.last_bar_ts_ms is not None
                        and k[1] <= st_p.last_bar_ts_ms
                    ]:
                        self._forming_bars.pop(k, None)

            # Drop stale or already-open pending entries (2-minute TTL).
            for p_drop in [
                p for p, pe in self.pending_entries.items()
                if p in self._open or eff_now_ms > int(pe["sig_end_ms"]) + _PENDING_ENTRY_TTL_MS
            ]:
                self.pending_entries.pop(p_drop, None)

            # Clean any orphaned pending exits / downtime SL flags and expired cooldowns.
            for p_drop in [p for p in list(self.pending_exits) if p not in self._open]:
                self.pending_exits.pop(p_drop, None)
            for p_drop in [p for p in list(self.pending_sl_exit) if p not in self._open]:
                self.pending_sl_exit.pop(p_drop, None)
            for k_drop in [k for k, until_ms in self._sl_cooldown_until_ms.items() if eff_now_ms >= until_ms]:
                self._sl_cooldown_until_ms.pop(k_drop, None)

            n_exited = 0
            n_entered = 0
            filled = False
            needs_mark = (now_mono - self._last_mark_mono) >= _MARK_INTERVAL_S
            needs_status = reloaded or (now_mono - self._last_status_mono) >= _STATUS_INTERVAL_S

            # Decide which exits to run (always, even when Circuit 7 paused, training wheels on, or exits_only=True).
            exits_to_run: list[tuple[str, str, float, float]] = []
            gap_frac = max(0.0, float(config.HL_SPOT_MR_SL_GAP_PENALTY_BPS)) / 1e4
            for pair in sorted(list(self._open)):
                pos = self._open[pair]
                candles = batch_candles.get(pair) or []
                entry_or_post = [c for c in candles if c["close_ts_ms"] >= pos["opened_at_ms"]]
                post_entry = [c for c in candles if c["ts_ms"] >= pos["opened_at_ms"]]
                l2 = self._fresh_l2_locked(pair, eff_now_ms)
                if entry_or_post:
                    latest_c = max(enumerate(entry_or_post), key=lambda ic: (ic[1]["ts_ms"], ic[0]))[1]
                    cur_px = float(latest_c["close"])
                elif l2 is not None and _pos_float(l2.get("mid")) is not None:
                    cur_px = float(l2["mid"])
                else:
                    cur_px = float(pos["mark_px"])

                live_bid = _pos_float(l2.get("bid")) if l2 is not None else None
                held_s = max(0.0, (eff_now_ms - pos["opened_at_ms"]) / 1000.0)
                sl_lvl = _sl_trigger_price(pos)
                exit_kind: str | None = None
                exit_ref_px = cur_px

                # 1. Downtime SL breach recovered during hydration.
                if pair in self.pending_sl_exit:
                    breach_px = float(self.pending_sl_exit[pair])
                    ref_sl = sl_lvl if sl_lvl is not None else breach_px
                    exit_kind = "stop_loss"
                    exit_ref_px = min(cur_px, breach_px, ref_sl) * (1.0 - gap_frac)

                # 2. Intrabar stop-loss check (candle low ONLY when candle ts_ms >= opened_at_ms!).
                if exit_kind is None and sl_lvl is not None:
                    post_low = min(c["low"] for c in post_entry) if post_entry else None
                    if post_low is not None and post_low <= sl_lvl:
                        exit_kind = "stop_loss"
                        exit_ref_px = min(cur_px, sl_lvl) * (1.0 - gap_frac)
                    elif cur_px <= sl_lvl or (live_bid is not None and live_bid <= sl_lvl):
                        check_px = min(cur_px, live_bid) if live_bid is not None else cur_px
                        exit_kind = "stop_loss"
                        exit_ref_px = min(check_px, sl_lvl) * (1.0 - gap_frac)

                # 3. Target exit from hourly BarEvaluation (strict opened_at_ms < sig_end_ms).
                if exit_kind is None and pair in self.pending_exits:
                    sig_end_ms = self.pending_exits[pair]
                    if eff_now_ms >= sig_end_ms and pos["opened_at_ms"] < sig_end_ms:
                        exit_kind = "mr_target"
                        exit_ref_px = cur_px

                # 4. Hold timeout exit.
                if exit_kind is None and held_s >= pos["hold_s"]:
                    exit_kind = "timeout"
                    exit_ref_px = cur_px

                if exit_kind is not None:
                    exits_to_run.append((pair, exit_kind, float(exit_ref_px), float(held_s)))

            # Suppress all new entries while exits_only=True (gap rehydration pending).
            if exits_only:
                ready_pairs: list[str] = []
                should_check_entries = False
            else:
                # Prune ready pending entries that cannot be acted on without touching DB (max_positions, cooldown, rail throttle).
                ready_pairs = [
                    p for p, pe in self.pending_entries.items()
                    if eff_now_ms >= int(pe["sig_end_ms"]) and p not in self._open
                ]
                if self.strategy is not None and ready_pairs:
                    for p in list(ready_pairs):
                        cd_until = self._sl_cooldown_until_ms.get((p, self.strategy), 0)
                        if eff_now_ms < cd_until:
                            self.pending_entries.pop(p, None)
                            ready_pairs.remove(p)

                if ready_pairs and not exits_to_run and len(self._open) >= self.max_positions:
                    for p in ready_pairs:
                        self.pending_entries.pop(p, None)
                    ready_pairs.clear()

                # Throttle DB rail/halt checks to at most once every _RAIL_CHECK_INTERVAL_S when blocked.
                should_check_entries = False
                if self.snapshot is not None and self.strategy is not None and ready_pairs:
                    if self._rails_blocked and now_mono < self._rails_blocked_until_mono:
                        for p in ready_pairs:
                            self.pending_entries.pop(p, None)
                        ready_pairs.clear()
                    else:
                        should_check_entries = True

            if exits_to_run or should_check_entries or needs_mark or needs_status:
                snap_open = {k: dict(v) for k, v in self._open.items()}
                snap_pending_entries = dict(self.pending_entries)
                snap_pending_exits = dict(self.pending_exits)
                snap_pending_sl_exit = dict(self.pending_sl_exit)
                snap_cooldowns = dict(self._sl_cooldown_until_ms)
                snap_realized = self.realized_usd
                snap_closed_fees = self.closed_fees_usd
                snap_cash = self.cash_usd
                snap_peak = self.peak_usd
                snap_last_rebase_ts = self._last_rebase_ts
                snap_last_mark_mono = self._last_mark_mono
                snap_last_status_mono = self._last_status_mono
                snap_last_rail_check_mono = self._last_rail_check_mono
                snap_rails_blocked_until_mono = self._rails_blocked_until_mono
                snap_rails_blocked = self._rails_blocked
                try:
                    with transaction() as conn:
                        # Process exits first so freed cash/slots are immediately available.
                        for pair, exit_kind, exit_ref_px, held_s in exits_to_run:
                            if self._execute_exit_locked(conn, pair, exit_kind, exit_ref_px, held_s, eff_now_ms):
                                n_exited += 1
                                filled = True

                        # Process entries if rails allow.
                        if should_check_entries and self.snapshot is not None and self.strategy is not None:
                            self._last_rail_check_mono = now_mono
                            circuit = rails.load_circuit(conn, CIRCUIT_ID)
                            halted = rails.book_halted(conn, BOOK)
                            if (not circuit.entries_paused) and (not circuit.kill_switch) and (not circuit.tripped) and (not halted):
                                self._rails_blocked = False
                                self._rails_blocked_until_mono = 0.0
                                # Rank simultaneous candidates causally matching simulate_portfolio.
                                ordered_pairs = sorted(
                                    (p for p in ready_pairs if p in self.pending_entries and p not in self._open),
                                    key=lambda p: (
                                        -float(self.pending_entries[p].get("edge_ratio", 0.0)),
                                        -float(self.pending_entries[p].get("vol24_usd", 0.0)),
                                        p,
                                    ),
                                )
                                for pair in ordered_pairs:
                                    if len(self._open) >= self.max_positions:
                                        self.pending_entries.pop(pair, None)
                                        continue
                                    pe = self.pending_entries.get(pair)
                                    if pe is None or eff_now_ms < int(pe["sig_end_ms"]) or pair in self._open:
                                        continue
                                    if self._execute_entry_locked(conn, pe, eff_now_ms):
                                        n_entered += 1
                                        filled = True
                            else:
                                self._rails_blocked = True
                                self._rails_blocked_until_mono = now_mono + _RAIL_CHECK_INTERVAL_S
                                for pair in ready_pairs:
                                    self.pending_entries.pop(pair, None)

                        if filled or needs_mark:
                            reason = "fill" if filled else "hourly_mark"
                            self._write_equity_locked(conn, ts_ms=eff_now_ms, reason=reason)
                            # Keep Circuit 7 paper book drawdown tracking aligned with equity marks.
                            rails.check_book_drawdown(
                                conn, BOOK, self._equity_usd_locked(), self.peak_usd,
                                drawdown=float(config.HL_SPOT_KILL_SWITCH_DRAWDOWN), unit="USD",
                            )

                        if filled or needs_status:
                            self._write_status_locked(conn, force=filled or reloaded, persist_marks=not (filled or needs_mark))
                except Exception as e:
                    # Transaction rolled back; restore in-memory ledger & throttle state to match Postgres.
                    self._open = snap_open
                    self.pending_entries = snap_pending_entries
                    self.pending_exits = snap_pending_exits
                    self.pending_sl_exit = snap_pending_sl_exit
                    self._sl_cooldown_until_ms = snap_cooldowns
                    self.realized_usd = snap_realized
                    self.closed_fees_usd = snap_closed_fees
                    self.cash_usd = snap_cash
                    self.peak_usd = snap_peak
                    self._last_rebase_ts = snap_last_rebase_ts
                    self._last_mark_mono = snap_last_mark_mono
                    self._last_status_mono = snap_last_status_mono
                    self._last_rail_check_mono = snap_last_rail_check_mono
                    self._rails_blocked_until_mono = snap_rails_blocked_until_mono
                    self._rails_blocked = snap_rails_blocked
                    n_exited = 0
                    n_entered = 0
                    log.exception("hl_spot_mr_session DB step failed (rolled back): %s", e)

            return {
                "entered": n_entered,
                "exited": n_exited,
                "open": len(self._open),
                "equity_usd": self._equity_usd_locked(),
                "cash_usd": self.cash_usd,
                "evals": len(evals),
                "exits_only": bool(exits_only),
            }

    def _execute_exit_locked(
        self,
        conn,
        pair: str,
        exit_kind: str,
        exit_ref_px: float,
        held_s: float,
        now_ms: int,
    ) -> bool:
        pos = self._open.get(pair)
        if pos is None:
            return False
        vol24_usd, med_vol1h_usd, atr_for_cost, atr_bpd = self._liq_for_locked(pair)
        est_order_usd = pos["qty"] * max(exit_ref_px, 0.0)
        fill = self._compute_sell_fill_locked(
            pair, exit_ref_px, vol24_usd, med_vol1h_usd, atr_for_cost, est_order_usd, now_ms,
            is_stop_loss=(exit_kind == "stop_loss"),
            bars_per_day=atr_bpd,
        )
        if fill is None:
            log.warning("hl_spot_mr_session cannot exit %s (%s): no valid exit price", pair, exit_kind)
            return False
        ex_px, exit_slip_bps, fill_src = fill
        qty = float(pos["qty"])
        notional_usd = float(pos["notional_usd"])
        entry_fee_usd = float(pos["entry_fee_usd"])
        gross_exit = qty * ex_px
        exit_fee_usd = gross_exit * mr_1h.TAKER_FEE
        realized_usd = gross_exit - exit_fee_usd - notional_usd - entry_fee_usd
        cost_basis = notional_usd + entry_fee_usd
        net_ret = (realized_usd / cost_basis) if cost_basis > 0.0 else 0.0
        closed_at = _dt_from_ms(now_ms)

        updated_detail = dict(pos.get("detail") or {})
        updated_detail["exit_fill_src"] = fill_src
        updated_detail["exit_ref_px"] = float(exit_ref_px)

        conn.execute(
            "UPDATE hl_spot_positions SET "
            "status = 'closed', closed_at = %s, mark_px = %s, exit_px = %s, "
            "exit_fee_usd = %s, exit_slip_bps = %s, realized_usd = %s, net_ret = %s, "
            "hold_s = %s, exit_kind = %s, detail = %s "
            "WHERE id = %s",
            (
                closed_at, float(ex_px), float(ex_px),
                float(exit_fee_usd), float(exit_slip_bps), float(realized_usd), float(net_ret),
                float(held_s), exit_kind, _json_dumps(updated_detail),
                int(pos["id"]),
            ),
        )
        reason = f"{exit_kind}: ret={net_ret * 100.0:+.2f}% pnl=${realized_usd:+.2f} hold={held_s / 3600.0:.2f}h ({fill_src})"
        conn.execute(
            "INSERT INTO hl_spot_decisions (ts, book, pair, hl_coin, strategy, kind, reason, detail) "
            "VALUES (%s,%s,%s,%s,%s,'hl_spot_mr_exit',%s,%s)",
            (
                closed_at, BOOK, pair, pos["hl_coin"], pos["strategy"], reason,
                _json_dumps({
                    "position_id": int(pos["id"]),
                    "exit_kind": exit_kind,
                    "exit_px": float(ex_px),
                    "exit_ref_px": float(exit_ref_px),
                    "exit_fee_usd": float(exit_fee_usd),
                    "exit_slip_bps": float(exit_slip_bps),
                    "fill_src": fill_src,
                    "realized_usd": float(realized_usd),
                    "net_ret": float(net_ret),
                    "hold_s": float(held_s),
                }),
            ),
        )
        self._open.pop(pair, None)
        self.pending_exits.pop(pair, None)
        self.pending_sl_exit.pop(pair, None)
        if exit_kind == "stop_loss" and self.sl_cooldown_bars > 0:
            pos_tf_name = str((pos.get("detail") or {}).get("timeframe") or self.timeframe)
            pos_tf = mr_1h.TIMEFRAME_SPECS.get(pos_tf_name, self.tf_spec)
            self._sl_cooldown_until_ms[(pair, pos["strategy"])] = int(now_ms) + self.sl_cooldown_bars * int(pos_tf.iv_ms)
        self.realized_usd += realized_usd
        self.closed_fees_usd += entry_fee_usd + exit_fee_usd
        self._recompute_cash_locked()
        log.info("hl_spot_mr_session EXIT %s %s %s", pair, exit_kind, reason)
        return True

    def _execute_entry_locked(self, conn, pe: dict, now_ms: int) -> bool:
        pair = str(pe["pair"])
        hl_coin = str(pe["hl_coin"])
        # Pop immediately so skipped signals never linger to chase an already-rebounded price.
        self.pending_entries.pop(pair, None)

        if self.strategy is None or self.spec is None or self.snapshot_id is None:
            return False
        if pair in self._open or len(self._open) >= self.max_positions:
            return False
        if now_ms < self._sl_cooldown_until_ms.get((pair, self.strategy), 0):
            return False

        self._recompute_cash_locked()
        equity = self._equity_usd_locked()
        open_notional = self._positions_usd_locked()
        if not (math.isfinite(equity) and equity > 0.0 and math.isfinite(self.cash_usd) and self.cash_usd > 0.0):
            return False

        atr_val = _finite_float(pe.get("atr14_pct"))
        atr_for_cost = atr_val if (atr_val is not None and atr_val >= 0.0) else float("nan")
        atr_for_size = max(atr_val, _MIN_ATR_PCT) if (atr_val is not None and atr_val >= 0.0) else _DEFAULT_ATR_PCT
        vol24_usd = _nonneg_float(pe.get("vol24_usd"), 0.0)
        eff_vol1h_usd = max(100.0, _nonneg_float(pe.get("med_vol1h_usd"), 100.0))

        slot_cap = _MAX_GROSS_FRAC * equity / self.max_positions
        l2 = self._fresh_l2_locked(pair, now_ms)
        l2_spread_bps: float | None = None
        if l2 is not None:
            l2_depth = _nonneg_float(l2.get("l2_depth_usd"), 0.0)
            if l2_depth <= 0.0:
                log.info("hl_spot_mr_session skipping %s: fresh L2 depth <= 0 (fail-closed)", pair)
                return False
            sp_bps = _finite_float(l2.get("spread_bps"))
            max_sp_bps = float(config.HL_SPOT_MR_MAX_LIVE_SPREAD_BPS)
            if sp_bps is None or sp_bps > max_sp_bps:
                log.info("hl_spot_mr_session skipping %s: live spread %.1f bps > cap %.1f bps", pair, sp_bps or -1.0, max_sp_bps)
                return False
            l2_spread_bps = float(sp_bps)
            l2_cap = _L2_DEPTH_CAP_FRAC * l2_depth
        else:
            l2_cap = min(slot_cap, _NO_L2_VOL1H_CAP_FRAC * eff_vol1h_usd)

        en_cost_rate = mr_1h.TAKER_FEE
        target_notional = min(
            equity * self.risk_budget / atr_for_size,
            slot_cap,
            l2_cap,
            max(0.0, _MAX_GROSS_FRAC * equity - open_notional),
            self.cash_usd / (1.0 + en_cost_rate),
        )
        if not (math.isfinite(target_notional) and target_notional >= _MIN_NOTIONAL_USD):
            return False

        ref_close = _pos_float(self._last_close.get(pair)) or _pos_float(pe.get("close"))
        if ref_close is None:
            return False
        pe_tf_name = str(pe.get("timeframe") or self.timeframe)
        pe_tf = mr_1h.TIMEFRAME_SPECS.get(pe_tf_name, self.tf_spec)
        fill = self._compute_buy_fill_locked(
            pair, ref_close, vol24_usd, eff_vol1h_usd, atr_for_cost, target_notional, now_ms,
            bars_per_day=pe_tf.bars_per_day,
        )
        if fill is None:
            return False
        entry_px, entry_slip_bps, fill_src = fill

        # Re-check live target hurdle for MR strategies against actual entry fill price and live cost.
        tgt_val = _pos_float(pe.get("target"))
        if tgt_val is not None:
            rt_live = mr_1h.rt_est_frac(
                vol24_usd,
                eff_vol1h_usd,
                atr_for_cost,
                target_notional,
                maker=False,
                spread_bps=l2_spread_bps,
                bars_per_day=pe_tf.bars_per_day,
            )
            if not (entry_px < tgt_val):
                log.info("hl_spot_mr_session skipping %s: entry_px=%.6g >= target=%.6g", pair, entry_px, tgt_val)
                return False
            room_frac = (tgt_val - entry_px) / entry_px
            min_room = self.fee_hurdle_mult * (rt_live / 2.0 + mr_1h.TAKER_FEE)
            if not (math.isfinite(room_frac) and math.isfinite(min_room) and room_frac > 0.0 and room_frac >= min_room):
                log.info(
                    "hl_spot_mr_session skipping %s: live room=%.2fbp < hurdle=%.2fbp (rt_live=%.2fbp, entry_fee=%.2fbp)",
                    pair, room_frac * 1e4, min_room * 1e4, rt_live * 1e4, mr_1h.TAKER_FEE * 1e4,
                )
                return False

        qty, eff_notional, sz_dec = self.prepare_entry_qty(pair, target_notional, entry_px)
        if not (math.isfinite(qty) and qty > 0.0 and math.isfinite(eff_notional) and eff_notional >= _MIN_NOTIONAL_USD):
            return False
        target_notional = eff_notional
        entry_fee_usd = target_notional * mr_1h.TAKER_FEE
        if not (math.isfinite(entry_fee_usd) and entry_fee_usd >= 0.0):
            return False

        mark_px = (
            float(l2["mid"]) if (l2 is not None and _pos_float(l2.get("mid")) is not None)
            else ref_close
        )
        opened_at = _dt_from_ms(now_ms)
        max_hold_bars = int(pe.get("max_hold_bars") or _max_hold_bars_for(self.spec, pe_tf))
        pos_hold_s = _hold_s_for(self.spec, pe_tf, max_hold_bars)
        detail = {
            "sig_end_ms": int(pe["sig_end_ms"]),
            "dist": float(pe["dist"]),
            "rt_est": float(pe["rt_est"]),
            "edge_ratio": float(pe.get("edge_ratio", 0.0)),
            "target": float(tgt_val) if tgt_val is not None else None,
            "atr14_pct": float(atr_for_cost) if math.isfinite(atr_for_cost) else None,
            "atr_for_size": float(atr_for_size),
            "vol24_usd": float(vol24_usd),
            "med_vol1h_usd": float(eff_vol1h_usd),
            "fill_src": fill_src,
            "timeframe": pe_tf_name,
            "max_hold_bars": max_hold_bars,
            "hold_s": pos_hold_s,
            "sz_decimals": sz_dec,
            "quantized_qty": round_spot_size(qty, sz_dec, reduce_only=False) if sz_dec is not None else None,
            "deployable": bool(self.deployable),
        }

        row = conn.execute(
            "INSERT INTO hl_spot_positions "
            "(book, pair, hl_coin, strategy, snapshot_id, status, opened_at, "
            "entry_px, mark_px, qty, notional_usd, entry_fee_usd, entry_slip_bps, stop_loss_frac, detail) "
            "VALUES (%s,%s,%s,%s,%s,'open',%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (
                BOOK, pair, hl_coin, self.strategy, self.snapshot_id, opened_at,
                float(entry_px), float(mark_px), float(qty), float(target_notional),
                float(entry_fee_usd), float(entry_slip_bps),
                float(self.stop_loss_frac) if self.stop_loss_frac is not None else None,
                _json_dumps(detail),
            ),
        ).fetchone()
        pos_id = int(row["id"])
        reason = (
            f"{self.strategy}: ntl=${target_notional:.2f} px={entry_px:.6g} "
            f"slip={entry_slip_bps:.1f}bp dist={pe['dist'] * 100.0:.2f}% ({fill_src})"
        )
        conn.execute(
            "INSERT INTO hl_spot_decisions (ts, book, pair, hl_coin, strategy, kind, reason, detail) "
            "VALUES (%s,%s,%s,%s,%s,'hl_spot_mr_entry',%s,%s)",
            (
                opened_at, BOOK, pair, hl_coin, self.strategy, reason,
                _json_dumps({
                    "position_id": pos_id,
                    "snapshot_id": self.snapshot_id,
                    "timeframe": pe_tf_name,
                    "notional_usd": float(target_notional),
                    "qty": float(qty),
                    "entry_px": float(entry_px),
                    "entry_fee_usd": float(entry_fee_usd),
                    "entry_slip_bps": float(entry_slip_bps),
                    "fill_src": fill_src,
                    "atr_for_cost": float(atr_for_cost) if math.isfinite(atr_for_cost) else None,
                    "atr_for_size": float(atr_for_size),
                    "l2_cap_usd": float(l2_cap) if math.isfinite(l2_cap) else None,
                    "deployable": bool(self.deployable),
                }),
            ),
        )

        self._open[pair] = {
            "id": pos_id,
            "pair": pair,
            "hl_coin": hl_coin,
            "strategy": self.strategy,
            "snapshot_id": self.snapshot_id,
            "opened_at": opened_at,
            "opened_at_ms": int(now_ms),
            "entry_px": float(entry_px),
            "mark_px": float(mark_px),
            "qty": float(qty),
            "notional_usd": float(target_notional),
            "entry_fee_usd": float(entry_fee_usd),
            "stop_loss_frac": self.stop_loss_frac,
            "hold_s": pos_hold_s,
            "detail": detail,
        }
        self._recompute_cash_locked()
        log.info("hl_spot_mr_session ENTRY %s %s", pair, reason)
        return True
