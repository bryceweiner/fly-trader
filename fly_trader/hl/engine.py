"""Isolated Hyperliquid v2.1 execution worker (``hl_engine``) hosting BOTH swing (4h) and intraday (15m MTF OHLC) books.

Runs inside its own supervisor thread (zero latency impact on live memecoin trading) sharing ONE WS multiplexer:
  - Primary book: ``live_hl_v2`` (default-deny behind ``HL_LIVE_ENABLED`` + ``deployable=True``) or ``shadow_hl_v2``
    (4h ``adapt_full3s_kelly`` swing/RV ensemble with horizon-matched half-Kelly sizing).
  - Secondary paper book: ``shadow_hl_intraday`` (15m ``ohlc_mtf_15m_kelly`` multi-timescale OHLC + microstructure
    day-trader with horizon-matched half-Kelly sizing), running side-by-side when not overridden to a single book.
  - Hard safety invariants:
    * WS always subscribes to ``eligible_assets | open_pos | model.assets`` (dynamically calling ``ws.add_assets()``).
    * Open-position mark, stop/TP/due_at, exit, and hourly funding fall back to ``VenueState`` REST ``mid_px`` /
      ``funding_1h`` whenever a WS feed drops — no position can ever freeze unclosable.
    * Incomplete trailing bars are dropped before inference; ``alloc_state`` and ``last_bar_key`` persist in Postgres.
    * Stage 3 receives real per-asset ``mu_price_bps`` (never a hardcoded constant).
    * Partial trims allocate remaining unsettled fee/funding pro-rata while retaining cumulative lifetime
      ``fee_usd`` / ``funding_usd`` and exact net ``realized_usd`` + ``detail.trims`` on ``hl_positions``.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd

from .. import config
from ..agent import rails
from ..db.apilog import record_event
from ..db.connection import connect, transaction
from ..logging_setup import setup
from . import FLY_SHADOW_BOOK, HL_VERSION, INTRADAY_SHADOW_BOOK, LIVE_BOOK, SHADOW_BOOK
from .alpha import HLV2AlphaModel, bar_minutes_from_rule, compute_signal_panels, load_latest_model, prepare_matrices
from .edge import evaluate_edge
from .ensemble import HLV3EnsembleModel, compute_rolling_betas, load_latest_ensemble
from .fly import HLFlyModel, R_LABEL_SCALE
from .fly_session import HLFlySession
from .intraday import HLV2IntradayModel
from .rules_engine import BE_FEE_BUFFER, HLV2RulesModel, load_latest_rules
from .monitor import TieredKillSwitch, maybe_auto_resume_ws_pause, persist_drift_event, record_markout_fill, update_due_markouts
from .reconciler import reconcile_live_account
from .recorder import DailyParquetRecorder, load_live_4h_panel, load_live_intraday_panel, resample_asset_frame
from .risk import blended_covariance, check_order_risk, fractional_kelly_weights, portfolio_risk_metrics
from .router import LocalCancelWatchdog, OrderIntent, OrderRouter
from .venue import MIN_NOTIONAL_USD, QuotaTracker, VenueState, format_price, format_size, persist_universe, sync_venue_state
from .ws_feed import HLWebSocketFeed

log = logging.getLogger(__name__)
HL_ENGINE_LOCK_KEY = 0x686C5F76325F7275  # "hl_v2_ru"
STATUS_KEY = "hl_v2_status"
ENGINE_STATE_KEY = "hl_engine_state"
FLATTEN_REQUEST_KEY = "hl_flatten_request"
STEP_S = 5.0
BAR_FLUSH_S = 60.0
UNIVERSE_REFRESH_S = 300.0
RECONCILE_INTERVAL_S = 60.0
MODEL_RELOAD_S = 300.0
WS_STARTUP_GRACE_S = 60.0
WS_DEGRADE_ESCALATE_S = 120.0
WS_RECOVER_STABLE_S = 30.0
SCHEDULE_CANCEL_INTERVAL_S = 10_800.0  # 3h -> <= 8/day (respects Hyperliquid 10/day limit)
SHADOW_ALO_TTL_S = 300.0


def _state_key(prefix: str, book: str) -> str:
    return f"hl_v2_{prefix}_{book}"


def _load_ui_json(conn, key: str) -> dict | None:
    row = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (key,)).fetchone()
    if not row or not row.get("value"):
        return None
    v = row["value"]
    if isinstance(v, dict):
        return v
    try:
        parsed = json.loads(v)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _save_ui_json(conn, key: str, payload: dict) -> None:
    conn.execute(
        "INSERT INTO ui_settings (key, value) VALUES (%s,%s) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
        (key, json.dumps(payload)),
    )


def _parse_pos_detail(pos: dict) -> dict:
    raw_detail = pos.get("detail")
    if isinstance(raw_detail, dict):
        return dict(raw_detail)
    if isinstance(raw_detail, str) and raw_detail:
        try:
            parsed = json.loads(raw_detail)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _position_alloc_state(pos: dict) -> tuple[dict, float, float, float, float, float, float, float]:
    """Return ``(detail, lifetime_fee, lifetime_fund, fee_alloc_s, fund_alloc_s, trim_fees_s, unsettled_fee, unsettled_fund)``.

    Post-fix rows store cumulative lifetime ``fee_usd``/``funding_usd`` on ``hl_positions`` alongside
    ``fee_alloc_settled_usd``, ``fund_alloc_settled_usd``, and ``trim_fees_settled_usd`` in ``detail``.
    Pre-fix rows (missing ``fee_alloc_settled_usd``) stored only unsettled remaining fee/funding on the row,
    so settled totals are reconstructed from ``detail['trims']`` without double-counting.
    """
    detail = _parse_pos_detail(pos)
    raw_fee = float(pos.get("fee_usd") or 0.0)
    raw_fund = float(pos.get("funding_usd") or 0.0)
    if "fee_alloc_settled_usd" in detail:
        fee_alloc_s = float(detail.get("fee_alloc_settled_usd") or 0.0)
        fund_alloc_s = float(detail.get("fund_alloc_settled_usd") or 0.0)
        trim_fees_s = float(detail.get("trim_fees_settled_usd") or 0.0)
        unsettled_fee = max(0.0, raw_fee - fee_alloc_s - trim_fees_s)
        unsettled_fund = raw_fund - fund_alloc_s
        return detail, raw_fee, raw_fund, fee_alloc_s, fund_alloc_s, trim_fees_s, unsettled_fee, unsettled_fund
    trims = detail.get("trims") or []
    fee_alloc_s = sum(float(t.get("fee_alloc_usd") or 0.0) for t in trims if isinstance(t, dict))
    fund_alloc_s = sum(float(t.get("fund_alloc_usd") or 0.0) for t in trims if isinstance(t, dict))
    trim_fees_s = sum(float(t.get("trim_fee_usd") or 0.0) for t in trims if isinstance(t, dict))
    unsettled_fee = max(0.0, raw_fee)
    unsettled_fund = raw_fund
    lifetime_fee = raw_fee + fee_alloc_s + trim_fees_s
    lifetime_fund = raw_fund + fund_alloc_s
    return detail, lifetime_fee, lifetime_fund, fee_alloc_s, fund_alloc_s, trim_fees_s, unsettled_fee, unsettled_fund


def _apply_partial_trim_accounting(pos: dict, f_qty: float, ex_px: float, ex_fee: float, now: datetime) -> tuple[float, float, dict]:
    """Allocate remaining unsettled fee/funding pro-rata on partial trim while preserving cumulative lifetime totals."""
    detail, lifetime_fee, lifetime_fund, fee_alloc_s, fund_alloc_s, trim_fees_s, unsettled_fee, unsettled_fund = _position_alloc_state(pos)
    old_q = max(float(pos["qty"]), 1e-12)
    trim_frac = min(1.0, max(0.0, float(f_qty) / old_q))
    prev_real = float(pos.get("realized_usd") or 0.0)
    fee_alloc = unsettled_fee * trim_frac
    fund_alloc = unsettled_fund * trim_frac
    gross = int(pos["side"]) * float(f_qty) * (float(ex_px) - float(pos["entry_px"]))
    trim_net = gross + fund_alloc - fee_alloc - float(ex_fee)
    rem_qty = max(0.0, old_q - float(f_qty))
    new_lifetime_fee = lifetime_fee + float(ex_fee)
    pos["qty"] = rem_qty
    pos["notional_usd"] = rem_qty * float(ex_px)
    pos["fee_usd"] = new_lifetime_fee
    pos["funding_usd"] = lifetime_fund
    pos["realized_usd"] = prev_real + trim_net
    trims = list(detail.get("trims") or [])
    trims.append({
        "ts": now.isoformat(),
        "qty": float(f_qty),
        "px": float(ex_px),
        "gross_usd": round(gross, 6),
        "fee_alloc_usd": round(fee_alloc, 6),
        "trim_fee_usd": round(float(ex_fee), 6),
        "fund_alloc_usd": round(fund_alloc, 6),
        "net_usd": round(trim_net, 6),
    })
    detail["trims"] = trims[-50:]
    detail["fee_alloc_settled_usd"] = fee_alloc_s + fee_alloc
    detail["fund_alloc_settled_usd"] = fund_alloc_s + fund_alloc
    detail["trim_fees_settled_usd"] = trim_fees_s + float(ex_fee)
    detail["fees_total_usd"] = round(new_lifetime_fee, 6)
    pos["detail"] = detail
    return gross, rem_qty, detail


class HyperliquidV2Engine:
    """Unified Hyperliquid v2.1 portfolio engine (supports swing 4h, intraday 15m OHLC, and default-deny live)."""

    def __init__(self, *, book: str | None = None, capital_usd: float | None = None, track: str = "swing"):
        self.track = str(track or "swing")
        is_fly = self.track == "fly" or book == FLY_SHADOW_BOOK
        is_intraday = self.track == "intraday" or book == INTRADAY_SHADOW_BOOK
        if is_fly:
            self.track = "fly"
            self.live_mode = False
            self.book = book or FLY_SHADOW_BOOK
        elif is_intraday:
            self.live_mode = False
            self.book = book or INTRADAY_SHADOW_BOOK
        else:
            self.live_mode = bool(config.HL_LIVE_ENABLED and config.HL_WALLET_ADDRESS and config.HL_PRIVATE_KEY) and book != SHADOW_BOOK
            self.book = book or (LIVE_BOOK if self.live_mode else SHADOW_BOOK)
        self.fly_session: HLFlySession | None = HLFlySession(require_deployable=bool(self.live_mode)) if is_fly else None
        self.cap = float(capital_usd if capital_usd is not None else config.HL_CAPITAL_USD)
        self.run_id = f"hlv2-{int(time.time())}"
        self.quota = QuotaTracker()
        self.router = OrderRouter(book=self.book, quota=self.quota)
        self.watchdog = LocalCancelWatchdog(self.router, max_stall_s=20.0, live_broadcast=self.live_mode)
        self.kill = TieredKillSwitch()
        self.recorder = DailyParquetRecorder()
        self.model_id: int | None = None
        self.model: HLV2AlphaModel | HLV3EnsembleModel | HLV2IntradayModel | None = None
        self.state: VenueState | None = None
        self.ws: HLWebSocketFeed | None = None
        self.cash = self.cap
        self.realized = 0.0
        self.fees = 0.0
        self.funding = 0.0
        self.day_start_eq = self.cap
        self.last_day = datetime.now(timezone.utc).date()
        self.open_pos: dict[str, dict] = {}
        self._seq = 0
        self._last_hour_settled: int | None = None
        self._last_bar_flush = 0.0
        self._last_uni = 0.0
        self._last_recon = 0.0
        self._last_model = 0.0
        self._last_sc_hb = 0.0
        self._ws_started_at = 0.0
        self._ws_ever_connected = False
        self._ws_degraded_since: float | None = None
        self._ws_recover_since: float | None = None
        self._ws_hold_logged = False
        self._last_rail_reset_ts: datetime | None = None
        self._bar_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._bar_vol: dict[str, float] = {}
        self._bar_buy_vol: dict[str, float] = {}
        self._bar_sell_vol: dict[str, float] = {}
        self._bar_liq_buy: dict[str, float] = {}
        self._bar_liq_sell: dict[str, float] = {}
        self._bar_trades: dict[str, int] = {}
        self._last_4h_key: int | None = None
        self._last_15m_key: int | None = None
        self._last_rules_key: int | None = None
        self._last_fly_key: int | None = None
        self._pending_rules_meta: dict[str, dict] = {}
        self._live_alloc_state: dict | None = None
        self._last_net_beta: float = 0.0
        self._last_cvar_99_usd: float = 0.0
        self._last_betas: dict[str, float] = {}
        self._seen_fill_ids: set[str] = set()
        self._sync_handled_cloids: dict[str, None] = {}
        self._seen_funding_keys: set[str] = set()
        self._last_funding_sync_ms: int = int((time.time() - 86_400.0) * 1000)
        self._leverage_set: set[str] = set()
        self._pending_markout_resids: list[float] = []
        self._last_recon_ok: bool = True
        self._owns_bars: bool = True

    def restore(self, conn) -> None:
        reset_ts = rails.kill_rebase_at(conn, rails.HYPERLIQUID_CIRCUIT)
        self._last_rail_reset_ts = reset_ts
        eq = conn.execute(
            "SELECT ts, equity_usd, cash_usd, realized_usd, fee_usd, funding_usd, kill_tier, net_beta, cvar_99_usd "
            "FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 1",
            (self.book,),
        ).fetchone()
        if eq:
            self.cash = float(eq["cash_usd"])
            self.realized = float(eq["realized_usd"] or 0.0)
            self.fees = float(eq["fee_usd"] or 0.0)
            self.funding = float(eq["funding_usd"] or 0.0)
            self._last_net_beta = float(eq.get("net_beta") or 0.0)
            self._last_cvar_99_usd = float(eq.get("cvar_99_usd") or 0.0)
            eq_ts = eq.get("ts")
            if reset_ts is not None and eq_ts is not None and eq_ts <= reset_ts:
                self.kill.reset()
                log.info("hl_engine[%s] skipped stale pre-reset kill_tier=%s (reset at %s)", self.book, eq["kill_tier"], reset_ts)
            else:
                restored_tier = int(eq["kill_tier"] or 0)
                if restored_tier == 2:
                    t_floor = reset_ts
                    if t_floor is not None:
                        has_ws = conn.execute(
                            "SELECT 1 FROM hl_drift_events WHERE book=%s AND tier>=2 AND detector='ws_gap' AND ts>%s LIMIT 1",
                            (self.book, t_floor),
                        ).fetchone()
                        has_other = conn.execute(
                            "SELECT 1 FROM hl_drift_events WHERE book=%s AND tier>=2 AND detector<>'ws_gap' AND ts>%s LIMIT 1",
                            (self.book, t_floor),
                        ).fetchone()
                        has_rec = conn.execute(
                            "SELECT 1 FROM hl_reconcile_events WHERE book=%s AND ok=false AND ts>%s LIMIT 1",
                            (self.book, t_floor),
                        ).fetchone()
                    else:
                        has_ws = conn.execute(
                            "SELECT 1 FROM hl_drift_events WHERE book=%s AND tier>=2 AND detector='ws_gap' LIMIT 1",
                            (self.book,),
                        ).fetchone()
                        has_other = conn.execute(
                            "SELECT 1 FROM hl_drift_events WHERE book=%s AND tier>=2 AND detector<>'ws_gap' LIMIT 1",
                            (self.book,),
                        ).fetchone()
                        has_rec = conn.execute(
                            "SELECT 1 FROM hl_reconcile_events WHERE book=%s AND ok=false LIMIT 1",
                            (self.book,),
                        ).fetchone()
                    if has_ws is not None and has_other is None and has_rec is None:
                        restored_tier = 0
                        log.info("hl_engine[%s] cleared stale transient ws_gap-only kill_tier=2 on restart", self.book)
                self.kill.tier = restored_tier
        today_utc = datetime.now(timezone.utc).date()
        day_start_utc = datetime(today_utc.year, today_utc.month, today_utc.day, tzinfo=timezone.utc)
        day_eq = conn.execute(
            "SELECT equity_usd FROM hl_equity WHERE book = %s AND ts >= %s ORDER BY ts ASC LIMIT 1",
            (self.book, day_start_utc),
        ).fetchone()
        if day_eq and day_eq.get("equity_usd") is not None and math.isfinite(float(day_eq["equity_usd"])) and float(day_eq["equity_usd"]) > 0:
            self.day_start_eq = float(day_eq["equity_usd"])
        elif eq and eq.get("equity_usd") is not None and math.isfinite(float(eq["equity_usd"])) and float(eq["equity_usd"]) > 0:
            self.day_start_eq = float(eq["equity_usd"])
        else:
            self.day_start_eq = self.cap
        self.last_day = today_utc
        rows = conn.execute(
            "SELECT * FROM hl_positions WHERE book = %s AND status = 'open' ORDER BY opened_at DESC, id DESC",
            (self.book,),
        ).fetchall()
        self.open_pos = {}
        for r in rows:
            a = r["asset"].upper()
            if a in self.open_pos:
                continue
            d = dict(r)
            if isinstance(d.get("detail"), str):
                try:
                    d["detail"] = json.loads(d["detail"])
                except Exception:
                    d["detail"] = {}
            self.open_pos[a] = d
        saved_meta = _load_ui_json(conn, _state_key("cursor", self.book))
        if saved_meta:
            if saved_meta.get("last_4h_key") is not None:
                self._last_4h_key = int(saved_meta["last_4h_key"])
            if saved_meta.get("last_15m_key") is not None:
                self._last_15m_key = int(saved_meta["last_15m_key"])
            if saved_meta.get("last_rules_key") is not None:
                self._last_rules_key = int(saved_meta["last_rules_key"])
            if saved_meta.get("last_fly_key") is not None:
                self._last_fly_key = int(saved_meta["last_fly_key"])
            if saved_meta.get("model_id") == self.model_id and isinstance(saved_meta.get("live_alloc_state"), dict):
                self._live_alloc_state = saved_meta["live_alloc_state"]
            if saved_meta.get("model_id") == self.model_id and isinstance(saved_meta.get("last_alloc_snapshot"), dict) and self.model is not None:
                if hasattr(self.model, "last_alloc_snapshot"):
                    self.model.last_alloc_snapshot = dict(saved_meta["last_alloc_snapshot"])
                elif hasattr(self.model, "last_snapshot"):
                    self.model.last_snapshot = dict(saved_meta["last_alloc_snapshot"])
        eng_all = _load_ui_json(conn, ENGINE_STATE_KEY) or {}
        eng_bk = eng_all.get(self.book) if isinstance(eng_all.get(self.book), dict) else None
        if eng_bk:
            if eng_bk.get("day_start_eq") is not None and math.isfinite(float(eng_bk["day_start_eq"])) and float(eng_bk["day_start_eq"]) > 0:
                self.day_start_eq = float(eng_bk["day_start_eq"])
            if eng_bk.get("last_day"):
                try:
                    self.last_day = datetime.fromisoformat(str(eng_bk["last_day"])).date()
                except ValueError:
                    pass
            if eng_bk.get("last_hour_settled") is not None:
                self._last_hour_settled = int(eng_bk["last_hour_settled"])
            if eng_bk.get("last_4h_key") is not None:
                self._last_4h_key = int(eng_bk["last_4h_key"])
            if eng_bk.get("last_15m_key") is not None:
                self._last_15m_key = int(eng_bk["last_15m_key"])
            if eng_bk.get("last_funding_sync_ms") is not None:
                self._last_funding_sync_ms = int(eng_bk["last_funding_sync_ms"])
        if self.live_mode:
            self.router.reconcile_pending_intents()

    def _persist_cursor(self, conn) -> None:
        snap = None
        if isinstance(self.model, HLV3EnsembleModel) and getattr(self.model, "last_alloc_snapshot", None):
            snap = dict(self.model.last_alloc_snapshot)
        elif isinstance(self.model, (HLV2IntradayModel, HLV2RulesModel)) and getattr(self.model, "last_snapshot", None):
            snap = dict(self.model.last_snapshot)
        elif isinstance(self.model, HLFlyModel) and self.fly_session and self.fly_session.last_snapshot:
            snap = dict(self.fly_session.last_snapshot)
        now_iso = datetime.now(timezone.utc).isoformat()
        _save_ui_json(conn, _state_key("cursor", self.book), {
            "model_id": self.model_id,
            "last_4h_key": self._last_4h_key,
            "last_15m_key": self._last_15m_key,
            "last_rules_key": self._last_rules_key,
            "last_fly_key": self._last_fly_key,
            "live_alloc_state": self._live_alloc_state,
            "last_alloc_snapshot": snap,
            "updated_at": now_iso,
        })
        eng_all = _load_ui_json(conn, ENGINE_STATE_KEY) or {}
        eng_all[self.book] = {
            "day_start_eq": float(self.day_start_eq),
            "last_day": self.last_day.isoformat(),
            "last_hour_settled": self._last_hour_settled,
            "last_4h_key": self._last_4h_key,
            "last_15m_key": self._last_15m_key,
            "last_funding_sync_ms": self._last_funding_sync_ms,
            "updated_at": now_iso,
        }
        _save_ui_json(conn, ENGINE_STATE_KEY, eng_all)

    def reload_model(self) -> None:
        # Paper shadow books load latest trained model so shadow parity can run over unverified gates;
        # live real-money execution ALWAYS requires deployable=True (unrelaxed promotion gates).
        req_dep = bool(self.live_mode)
        if self.track == "fly":
            if self.fly_session is None:
                self.fly_session = HLFlySession(require_deployable=req_dep)
            changed = self.fly_session.reload()
            if self.fly_session.loaded:
                self.model_id = self.fly_session.boot_id
                self.model = self.fly_session.fly
                if changed:
                    log.info("hl_engine[%s] loaded HL Fly bootstrap #%s (%s, %d assets, deployable=%s)",
                             self.book, self.model_id, self.model.timeframe, len(self.model.assets), self.model.deployable)
            else:
                self.model_id, self.model = None, None
            return
        if self.track == "intraday":
            found = load_latest_rules(require_deployable=req_dep)
        else:
            found = load_latest_ensemble(require_deployable=req_dep)
            if found is None:
                found = load_latest_model(require_deployable=req_dep)
        if found is None:
            self.model_id, self.model = None, None
        elif found[0] != self.model_id:
            self.model_id, self.model = found
            self._live_alloc_state = None
            log.info(
                "hl_engine[%s] loaded %s model #%d (%s, %d assets, deployable=%s)",
                self.book,
                "deployable" if req_dep else "shadow",
                self.model_id, type(self.model).__name__, len(self.model.assets),
                bool(getattr(self.model, "deployable", False)),
            )
            if self.ws is not None:
                self.ws.add_assets(self.required_ws_assets())

    def required_ws_assets(self, extra_assets: list[str] | None = None) -> list[str]:
        """Union of eligible universe, all open positions, loaded model symbols, and peer-book symbols."""
        out: set[str] = set()
        if self.state is not None:
            out.update(a.upper() for a in (self.state.eligible_assets or []))
        out.update(a.upper() for a in self.open_pos)
        if self.model is not None and getattr(self.model, "assets", None):
            out.update(a.upper() for a in self.model.assets)
        if extra_assets:
            out.update(a.upper() for a in extra_assets)
        return sorted(out) or ["BTC", "ETH", "SOL"]

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _queue_markout_residual(self, is_bps: float | None, modeled_cost_bps: float | None) -> None:
        if is_bps is None or modeled_cost_bps is None:
            return
        if math.isfinite(is_bps) and math.isfinite(modeled_cost_bps):
            # Positive residual = beat modeled cost; negative residual = worse slippage than modeled
            with self._state_lock:
                self._pending_markout_resids.append(float(modeled_cost_bps - is_bps))

    def _ensure_asset_leverage(self, asset: str) -> None:
        if not self.live_mode or self.state is None:
            return
        a = asset.upper()
        if a in self._leverage_set or a not in self.state.assets:
            return
        spec = self.state.assets[a]
        target_lev = int(max(1, min(spec.max_leverage, math.ceil(max(1.0, config.HL_MAX_GROSS_LEV) * 2.0))))
        res = self.router.update_leverage(spec.asset_idx, target_lev, is_cross=True, live_broadcast=True)
        if res.get("ok"):
            self._leverage_set.add(a)

    def _estimated_or_live_liq_px(self, asset: str, side: int, ref_px: float) -> float | None:
        if self.state is not None:
            lp = (self.state.account.positions.get(asset.upper()) or {}).get("liq_px")
            if lp is not None and math.isfinite(float(lp)) and float(lp) > 0:
                return float(lp)
        # Conservative isolated-margin estimate in shadow mode when live liq_px is absent
        if not (math.isfinite(ref_px) and ref_px > 0):
            return None
        eff_lev = max(1.0, float(config.HL_MAX_GROSS_LEV))
        dist = min(0.95, 0.90 / eff_lev)
        return ref_px * (1.0 - dist if side > 0 else 1.0 + dist)

    def _book_bid_ask(self, asset: str, fallback_mid: float) -> tuple[float, float]:
        if self.ws is not None and asset in self.ws.states:
            m = self.ws.states[asset].metrics()
            b, a = m.get("bid", float("nan")), m.get("ask", float("nan"))
            if math.isfinite(b) and math.isfinite(a) and 0 < b < a:
                return float(b), float(a)
        return float(fallback_mid), float(fallback_mid)

    def _portfolio_exposures(self, mark_mids: dict[str, float]) -> tuple[float, float, float]:
        eq = max(self._equity(mark_mids), 1.0)
        gross = 0.0
        net_b = 0.0
        for a, pos in self.open_pos.items():
            px = mark_mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            w = int(pos["side"]) * float(pos["qty"]) * px / eq
            gross += abs(w)
            net_b += w * float(self._last_betas.get(a, 1.0))
        return gross, net_b, eq

    def _apply_fill_event(
        self,
        *,
        fill_id: str,
        cloid: str,
        asset: str,
        side: int,
        filled_qty: float,
        fill_px: float,
        fee_usd: float,
        reduce_only: bool,
        strategy: str,
        now: datetime,
        decision_mid: float | None = None,
        modeled_cost_bps: float | None = None,
        is_final: bool = True,
    ) -> None:
        """Promote live WS or shadow trade-through fills into ``hl_positions`` idempotently."""
        if not (math.isfinite(filled_qty) and filled_qty > 0 and math.isfinite(fill_px) and fill_px > 0):
            return
        with self._state_lock:
            if fill_id in self._seen_fill_ids:
                return
            self._seen_fill_ids.add(fill_id)
            if len(self._seen_fill_ids) > 10_000:
                self._seen_fill_ids = set(list(self._seen_fill_ids)[-5_000:])
            a = asset.upper()
            pos = self.open_pos.get(a)
            self.fees += float(fee_usd)
            self.cash -= float(fee_usd)
            if pos is not None and (reduce_only or int(pos["side"]) == -int(side)):
                close_q = min(float(pos["qty"]), float(filled_qty))
                gross, rem_qty, detail = _apply_partial_trim_accounting(pos, close_q, fill_px, fee_usd, now)
                self.realized += gross
                self.cash += gross
                if rem_qty <= 1e-12 or rem_qty * fill_px < 10.0:
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE hl_positions SET status='closed', qty=0, exit_px=%s, mark_px=%s, fee_usd=%s, "
                            "funding_usd=%s, realized_usd=%s, exit_reason=%s, exit_cloid=%s, closed_at=%s, detail=%s WHERE id=%s",
                            (fill_px, fill_px, pos["fee_usd"], pos["funding_usd"], pos["realized_usd"],
                             strategy or "fill_close", cloid, now, json.dumps(detail), pos["id"]),
                        )
                        record_markout_fill(
                            conn, cloid=cloid, book=self.book, asset=a, side=side,
                            qty=close_q, fill_px=fill_px, decision_mid=decision_mid, fee_usd=fee_usd,
                            modeled_cost_bps=modeled_cost_bps, strategy=strategy or "fill_close", fill_ts=now,
                        )
                    del self.open_pos[a]
                else:
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE hl_positions SET qty=%s, notional_usd=%s, mark_px=%s, fee_usd=%s, "
                            "funding_usd=%s, realized_usd=%s, detail=%s WHERE id=%s",
                            (rem_qty, rem_qty * fill_px, fill_px, pos["fee_usd"], pos["funding_usd"],
                             pos["realized_usd"], json.dumps(detail), pos["id"]),
                        )
                        record_markout_fill(
                            conn, cloid=cloid, book=self.book, asset=a, side=side,
                            qty=close_q, fill_px=fill_px, decision_mid=decision_mid, fee_usd=fee_usd,
                            modeled_cost_bps=modeled_cost_bps, strategy=strategy or "fill_trim", fill_ts=now,
                        )
            elif not reduce_only:
                if pos is None:
                    stop_dist = 0.03
                    stop_px = fill_px * (1.0 - stop_dist if side > 0 else 1.0 + stop_dist)
                    due_at = now + timedelta(days=3.0 if self.track == "swing" else 0.5)
                    init_detail = {"fees_total_usd": fee_usd, "trims": []}
                    with transaction() as conn:
                        pid = conn.execute(
                            """INSERT INTO hl_positions (
                                book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                                fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NULL,%s,0,0,'open',%s,%s,%s,%s,%s) RETURNING id""",
                            (self.book, a, side, filled_qty, filled_qty * fill_px, fill_px, fill_px, stop_px,
                             fee_usd, strategy or "alo_fill", cloid, now, due_at, json.dumps(init_detail)),
                        ).fetchone()["id"]
                        record_markout_fill(
                            conn, cloid=cloid, book=self.book, asset=a, side=side,
                            qty=filled_qty, fill_px=fill_px, decision_mid=decision_mid, fee_usd=fee_usd,
                            modeled_cost_bps=modeled_cost_bps, strategy=strategy or "alo_fill", fill_ts=now,
                        )
                    self.open_pos[a] = {
                        "id": int(pid), "asset": a, "side": side, "qty": filled_qty, "notional_usd": filled_qty * fill_px,
                        "entry_px": fill_px, "mark_px": fill_px, "stop_px": stop_px, "tp_px": None,
                        "fee_usd": fee_usd, "funding_usd": 0.0, "realized_usd": 0.0, "detail": init_detail,
                        "entry_cloid": cloid, "due_at": due_at,
                    }
                else:
                    old_q = float(pos["qty"])
                    new_q = old_q + filled_qty
                    avg_ep = (old_q * float(pos["entry_px"]) + filled_qty * fill_px) / max(new_q, 1e-12)
                    pos["qty"] = new_q
                    pos["entry_px"] = avg_ep
                    pos["notional_usd"] = new_q * fill_px
                    pos["mark_px"] = fill_px
                    pos["fee_usd"] = float(pos.get("fee_usd") or 0.0) + fee_usd
                    detail = dict(pos.get("detail") or {}) if isinstance(pos.get("detail"), dict) else {}
                    detail["fees_total_usd"] = round(float(detail.get("fees_total_usd") or 0.0) + fee_usd, 6)
                    pos["detail"] = detail
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE hl_positions SET qty=%s, entry_px=%s, notional_usd=%s, mark_px=%s, fee_usd=%s, detail=%s WHERE id=%s",
                            (new_q, avg_ep, new_q * fill_px, fill_px, pos["fee_usd"], json.dumps(detail), pos["id"]),
                        )
            if is_final:
                self.router.mark_resting_removed(cloid)
            if decision_mid is not None and math.isfinite(decision_mid) and decision_mid > 0:
                is_b = side * (fill_px - decision_mid) / decision_mid * 1e4 + (fee_usd / max(filled_qty * fill_px, 1e-9)) * 1e4
                self._queue_markout_residual(is_b, modeled_cost_bps)

    def _apply_funding_entry(self, key: str, asset: str, usdc_delta: float, ts_ms: int) -> None:
        if not math.isfinite(usdc_delta):
            return
        with self._state_lock:
            if key in self._seen_funding_keys:
                return
            self._seen_funding_keys.add(key)
            if len(self._seen_funding_keys) > 10_000:
                self._seen_funding_keys = set(list(self._seen_funding_keys)[-5_000:])
            self.funding += usdc_delta
            self.cash += usdc_delta
            if ts_ms > self._last_funding_sync_ms:
                self._last_funding_sync_ms = int(ts_ms)
            a = asset.upper()
            pos = self.open_pos.get(a)
            if pos is not None:
                pos["funding_usd"] = float(pos.get("funding_usd") or 0.0) + usdc_delta
                with transaction() as conn:
                    conn.execute("UPDATE hl_positions SET funding_usd = %s WHERE id = %s", (pos["funding_usd"], pos["id"]))

    def _sync_live_funding(self) -> int:
        if not self.live_mode or not self.router.wallet:
            return 0
        applied = 0
        try:
            with httpx.Client(timeout=8.0) as cli:
                self.quota.record_ip(20)
                r = cli.post(
                    self.router.api_url,
                    json={"type": "userFunding", "user": self.router.wallet, "startTime": max(0, self._last_funding_sync_ms - 60_000)},
                )
                r.raise_for_status()
                items = r.json() or []
            if not isinstance(items, list):
                return 0
            for item in items:
                delta = item.get("delta") or {}
                if delta.get("type") not in (None, "funding"):
                    continue
                t_ms = int(item.get("time") or 0)
                coin = str(delta.get("coin") or "").upper()
                usdc = float(delta.get("usdc") or 0.0)
                key = str(item.get("hash") or f"{t_ms}|{coin}|{usdc:.8f}")
                if coin and key not in self._seen_funding_keys:
                    self._apply_funding_entry(key, coin, usdc, t_ms)
                    applied += 1
        except Exception as e:
            log.warning("hl_engine[%s] userFunding sync failed: %s", self.book, e)
        return applied

    def _mark_sync_handled_cloid(self, cloid: str) -> None:
        key = cloid.lower()
        with self._state_lock:
            self._sync_handled_cloids[key] = None
            if len(self._sync_handled_cloids) > 10_000:
                for _ in range(len(self._sync_handled_cloids) - 5_000):
                    self._sync_handled_cloids.pop(next(iter(self._sync_handled_cloids)))

    def _on_user_event(self, channel: str, data: dict) -> None:
        now = datetime.now(timezone.utc)
        if channel == "orderUpdates":
            items = data.get("items") if isinstance(data.get("items"), list) else ([data] if data else [])
            for upd in items:
                if not isinstance(upd, dict):
                    continue
                o = upd.get("order") or {}
                cloid = str(o.get("cloid") or "").lower()
                st = str(upd.get("status") or "").lower()
                if not cloid:
                    continue
                if "filled" in st:
                    self.router.mark_resting_removed(cloid)
                    self.router._wal_update(cloid, state="filled", oid=o.get("oid"))
                elif "cancel" in st or "reject" in st:
                    self.router.mark_resting_removed(cloid)
                    self.router._wal_update(cloid, state="cancelled" if "cancel" in st else "rejected", oid=o.get("oid"))
                elif "open" in st:
                    self.router._wal_update(cloid, state="acked", oid=o.get("oid"))
        elif channel == "userFills":
            fills = data.get("fills") if isinstance(data.get("fills"), list) else (data.get("items") if isinstance(data.get("items"), list) else [])
            for fl in fills:
                if not isinstance(fl, dict):
                    continue
                cloid = str(fl.get("cloid") or "").lower()
                coin = str(fl.get("coin") or "").upper()
                if not cloid or not coin:
                    continue
                with self._state_lock:
                    if cloid in self._sync_handled_cloids:
                        continue
                sz = abs(float(fl.get("sz") or 0.0))
                px = float(fl.get("px") or 0.0)
                fee = abs(float(fl.get("fee") or 0.0))
                side = 1 if str(fl.get("side") or "").upper() == "B" else -1
                tid = str(fl.get("tid") or f"{cloid}|{fl.get('time')}|{px}|{sz}")
                rest_info = self.router.get_resting_snapshot().get(cloid)
                if rest_info is None:
                    with transaction() as conn:
                        row = conn.execute("SELECT reduce_only, strategy FROM hl_order_intents WHERE cloid = %s", (cloid,)).fetchone()
                    rest_info = dict(row) if row else {}
                red_only = bool(rest_info.get("reduce_only", str(fl.get("dir") or "").lower().startswith("close")))
                strat = str(rest_info.get("strategy") or fl.get("dir") or "live_fill")
                t_ms = int(fl.get("time") or now.timestamp() * 1000)
                f_dt = datetime.fromtimestamp(t_ms / 1000.0, timezone.utc)
                self._apply_fill_event(
                    fill_id=tid, cloid=cloid, asset=coin, side=side, filled_qty=sz, fill_px=px,
                    fee_usd=fee, reduce_only=red_only, strategy=strat, now=f_dt, is_final=False,
                )
        elif channel == "userFundings":
            items = data.get("fundings") if isinstance(data.get("fundings"), list) else (data.get("items") if isinstance(data.get("items"), list) else [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                t_ms = int(item.get("time") or now.timestamp() * 1000)
                coin = str(item.get("coin") or "").upper()
                usdc = float(item.get("usdc") or 0.0)
                key = str(item.get("hash") or f"{t_ms}|{coin}|{usdc:.8f}")
                if coin:
                    self._apply_funding_entry(key, coin, usdc, t_ms)

    def _on_ws_reconnect(self) -> None:
        if not self.live_mode:
            return
        log.info("hl_engine[%s] WS reconnected — running REST catch-up for intents, funding, and account state", self.book)
        try:
            self.router.reconcile_pending_intents()
            self._sync_live_funding()
            rec = reconcile_live_account(self.state, book=self.book, fetch_fresh=True)
            self._last_recon_ok = bool(rec.get("ok"))
        except Exception as e:
            log.warning("hl_engine[%s] reconnect catch-up failed: %s", self.book, e)
            self._last_recon_ok = False

    def _on_trade(self, t) -> None:
        if t.venue == "hyperliquid":
            if self._owns_bars:
                usd = float(t.usd)
                with self._bar_lock:
                    self._bar_vol[t.asset] = self._bar_vol.get(t.asset, 0.0) + usd
                    if t.is_buy:
                        self._bar_buy_vol[t.asset] = self._bar_buy_vol.get(t.asset, 0.0) + usd
                    else:
                        self._bar_sell_vol[t.asset] = self._bar_sell_vol.get(t.asset, 0.0) + usd
                    self._bar_trades[t.asset] = self._bar_trades.get(t.asset, 0) + 1
            if not self.live_mode:
                mf = self.state.account.maker_fee if self.state else 0.00015
                fills = self.router.simulate_trade_through(t.asset, t.px, t.sz, maker_fee=mf)
                for fl in fills:
                    f_dt = datetime.fromtimestamp(t.recv_ts_ms / 1000.0, timezone.utc)
                    self._apply_fill_event(
                        fill_id=f"shadow|{fl['cloid']}|{t.tid}|{t.recv_ts_ms}",
                        cloid=fl["cloid"], asset=fl["asset"], side=fl["side"],
                        filled_qty=fl["filled_qty"], fill_px=fl["fill_px"],
                        fee_usd=fl["fee_usd"], reduce_only=fl["reduce_only"],
                        strategy=fl["strategy"], now=f_dt, decision_mid=t.px,
                        is_final=(fl["state"] == "filled"),
                    )
        elif t.is_liq and self._owns_bars:
            usd = float(t.usd)
            with self._bar_lock:
                if t.is_buy:
                    self._bar_liq_buy[t.asset] = self._bar_liq_buy.get(t.asset, 0.0) + usd
                else:
                    self._bar_liq_sell[t.asset] = self._bar_liq_sell.get(t.asset, 0.0) + usd
        if self._owns_bars:
            self.recorder.record("trades", {
                "asset": t.asset, "venue": t.venue, "px": t.px, "sz": t.sz, "usd": t.usd,
                "is_buy": t.is_buy, "is_liq": t.is_liq, "ex_ts_ms": t.ex_ts_ms, "recv_ts_ms": t.recv_ts_ms,
            }, t.recv_ts_ms / 1000.0)

    def _sync_and_start_ws(self, extra_assets: list[str] | None = None, on_trade_cb=None) -> None:
        self.state = sync_venue_state(fetch_l2=True)
        assets = self.required_ws_assets(extra_assets)
        with transaction() as conn:
            persist_universe(conn, self.state)
        if self.live_mode:
            for a in set(self.open_pos) | set(self.state.eligible_assets or []):
                self._ensure_asset_leverage(a)
            self._sync_live_funding()
        if self.ws is None:
            self.ws = HLWebSocketFeed(
                assets,
                hl_coin_map=self.state.hl_coin_map,
                on_trade=on_trade_cb or self._on_trade,
                on_user_event=self._on_user_event if self.live_mode else None,
                on_reconnect=self._on_ws_reconnect if self.live_mode else None,
                on_gap=lambda a, why: log.warning("hl_ws gap %s: %s", a, why),
            )
            self.ws.start()
            self._ws_started_at = time.monotonic()
            self._ws_ever_connected = False
            self._ws_degraded_since = None
            self._ws_recover_since = None
        else:
            self.ws.sync_assets(assets, hl_coin_map=self.state.hl_coin_map)
        self._last_uni = time.monotonic()

    def _ws_degraded_sustained(self, ws_ok: bool, ws_why: str, mono_now: float) -> bool:
        """Return True only when WS stays unhealthy past startup grace and ``WS_DEGRADE_ESCALATE_S``."""
        if ws_ok:
            if self._ws_hold_logged:
                log.info("hl_engine WS recovered; clearing transient entry hold")
                self._ws_hold_logged = False
            self._ws_ever_connected = True
            self._ws_degraded_since = None
            return False
        if not self._ws_ever_connected and (mono_now - self._ws_started_at) < WS_STARTUP_GRACE_S:
            return False
        if self._ws_degraded_since is None:
            self._ws_degraded_since = mono_now
            if not self._ws_hold_logged:
                log.warning("hl_engine WS unhealthy (%s); holding new entries dynamically", ws_why)
                self._ws_hold_logged = True
            return False
        return (mono_now - self._ws_degraded_since) >= WS_DEGRADE_ESCALATE_S

    def _ws_recovered_stable(self, ws_ok: bool, mono_now: float) -> bool:
        """Return True only after WS remains continuously healthy for ``WS_RECOVER_STABLE_S``."""
        if not ws_ok:
            self._ws_recover_since = None
            return False
        if self._ws_recover_since is None:
            self._ws_recover_since = mono_now
            return False
        return (mono_now - self._ws_recover_since) >= WS_RECOVER_STABLE_S

    def _resolve_mark_mids(self, ws_mids: dict[str, float]) -> dict[str, float]:
        """Merge live WS mids with REST ``VenueState`` fallback strictly for marks/stops/exits (never entries)."""
        marks = dict(ws_mids)
        if self.state is not None:
            for a in self.open_pos:
                if a in marks and math.isfinite(marks[a]) and marks[a] > 0:
                    continue
                spec = self.state.assets.get(a)
                if spec is None:
                    continue
                px = spec.mid_px if (math.isfinite(spec.mid_px) and spec.mid_px > 0) else spec.mark_px
                if math.isfinite(px) and px > 0:
                    marks[a] = float(px)
        return marks

    def _flush_bars(self, now: datetime) -> dict[str, float]:
        """Write 1m summary rows to ``hl_bars`` and Parquet; return fresh WS mid prices map."""
        mids: dict[str, float] = {}
        if self.ws is None or self.state is None:
            return mids
        now_ms = now.timestamp() * 1000.0
        m_dt = now.replace(second=0, microsecond=0)
        with transaction() as conn:
            for a, st in list(self.ws.states.items()):
                m = st.metrics(sar_notional_usd=max(1000.0, self.cap * 0.25))
                mid = m["mid"]
                if not math.isfinite(mid) or mid <= 0:
                    continue
                mids[a] = mid
                cex_mid, cex_lag, _n = st.cex_median_mid(now_ms, stale_ms=config.HL_STALE_MS)
                with self._bar_lock:
                    bar_vol = float(self._bar_vol.pop(a, 0.0))
                    bar_buy = float(self._bar_buy_vol.pop(a, 0.0))
                    bar_sell = float(self._bar_sell_vol.pop(a, 0.0))
                    bar_liq_b = float(self._bar_liq_buy.pop(a, 0.0))
                    bar_liq_s = float(self._bar_liq_sell.pop(a, 0.0))
                    bar_nt = int(self._bar_trades.pop(a, 0))
                bar_row = {
                    "asset": a, "ts": m_dt.isoformat(), "mid": mid, "bid": m["bid"], "ask": m["ask"],
                    "micro_px": m["micro_px"], "vol_usd": bar_vol, "buy_vol_usd": bar_buy, "sell_vol_usd": bar_sell,
                    "liq_buy_usd": bar_liq_b, "liq_sell_usd": bar_liq_s, "n_trades": bar_nt,
                    "funding_1h": st.funding_1h, "premium_bps": st.premium_bps,
                    "open_interest": st.open_interest, "cex_mid": cex_mid, "cex_lag_ms": cex_lag,
                    "hl_lag_ms": st.hl_lag_ms, "ofi_l5": m["book_imb_l5"], "spread_bps": m["spread_bps"], "sar_bps": m["sar_bps"],
                }
                self.recorder.record("bars", bar_row, m_dt.timestamp())
                conn.execute(
                    """INSERT INTO hl_bars (
                        asset, ts, open, high, low, close, vol_usd, buy_vol_usd, sell_vol_usd, liq_buy_usd, liq_sell_usd, n_trades,
                        bid, ask, micro_px, funding_1h, premium_bps, open_interest, cex_mid, cex_lag_ms,
                        hl_lag_ms, ofi_l5, sar_bps, spread_bps, source
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'hl_ws+cex')
                    ON CONFLICT (asset, ts) DO UPDATE SET
                        close = EXCLUDED.close, high = GREATEST(hl_bars.high, EXCLUDED.high),
                        low = LEAST(hl_bars.low, EXCLUDED.low),
                        vol_usd = hl_bars.vol_usd + EXCLUDED.vol_usd,
                        buy_vol_usd = hl_bars.buy_vol_usd + EXCLUDED.buy_vol_usd,
                        sell_vol_usd = hl_bars.sell_vol_usd + EXCLUDED.sell_vol_usd,
                        liq_buy_usd = hl_bars.liq_buy_usd + EXCLUDED.liq_buy_usd,
                        liq_sell_usd = hl_bars.liq_sell_usd + EXCLUDED.liq_sell_usd,
                        n_trades = hl_bars.n_trades + EXCLUDED.n_trades,
                        bid = EXCLUDED.bid, ask = EXCLUDED.ask,
                        micro_px = EXCLUDED.micro_px, funding_1h = EXCLUDED.funding_1h,
                        premium_bps = EXCLUDED.premium_bps, open_interest = EXCLUDED.open_interest,
                        cex_mid = EXCLUDED.cex_mid, cex_lag_ms = EXCLUDED.cex_lag_ms,
                        hl_lag_ms = EXCLUDED.hl_lag_ms, ofi_l5 = EXCLUDED.ofi_l5,
                        sar_bps = EXCLUDED.sar_bps, spread_bps = EXCLUDED.spread_bps""",
                    (
                        a, m_dt, mid, mid, mid, mid, bar_vol, bar_buy, bar_sell, bar_liq_b, bar_liq_s, bar_nt,
                        m["bid"], m["ask"], m["micro_px"],
                        st.funding_1h if math.isfinite(st.funding_1h) else None,
                        st.premium_bps if math.isfinite(st.premium_bps) else None,
                        st.open_interest if math.isfinite(st.open_interest) else None,
                        cex_mid if math.isfinite(cex_mid) else None,
                        cex_lag if math.isfinite(cex_lag) else None,
                        st.hl_lag_ms if math.isfinite(st.hl_lag_ms) else None,
                        m["book_imb_l5"],
                        m["sar_bps"] if math.isfinite(m["sar_bps"]) else None,
                        m["spread_bps"] if math.isfinite(m["spread_bps"]) else None,
                    ),
                )
            conn.execute("DELETE FROM hl_bars WHERE ts < now() - make_interval(days => %s)", (int(config.HL_BARS_KEEP_DAYS),))
        self.recorder.flush()
        return mids

    def _settle_hourly_funding(self, conn, now: datetime, mark_mids: dict[str, float]) -> None:
        if self.live_mode:
            return  # live mode applies real exchange userFundings idempotently (no synthetic double-count!)
        hr_key = int(now.timestamp()) // 3600
        if self._last_hour_settled == hr_key:
            return
        self._last_hour_settled = hr_key
        for a, pos in list(self.open_pos.items()):
            st = self.ws.states.get(a) if self.ws else None
            spec = self.state.assets.get(a) if self.state else None
            mid = mark_mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            if st is not None and math.isfinite(st.funding_1h):
                fr = st.funding_1h
            elif spec is not None and math.isfinite(spec.funding_1h):
                fr = spec.funding_1h
            else:
                fr = 0.0
            fc = -int(pos["side"]) * float(pos["qty"]) * mid * fr
            self.funding += fc
            self.cash += fc
            new_f = float(pos.get("funding_usd") or 0.0) + fc
            pos["funding_usd"] = new_f
            pos["mark_px"] = mid
            conn.execute("UPDATE hl_positions SET funding_usd = %s, mark_px = %s WHERE id = %s", (new_f, mid, pos["id"]))

    def _portfolio_step(self, now: datetime, ws_mids: dict[str, float]) -> None:
        assert self.state is not None and self.ws is not None
        now_ms = now.timestamp() * 1000.0
        mark_mids = self._resolve_mark_mids(ws_mids)
        ws_ok, ws_why = self.ws.healthy(now_ms)
        mono_now = time.monotonic()
        ws_latched = self._ws_degraded_sustained(ws_ok, ws_why, mono_now)
        ws_stable = self._ws_recovered_stable(ws_ok, mono_now)
        ws_hold_active = ws_latched or (self.kill.ws_hold and not ws_stable)
        with transaction() as conn:
            cur_reset = rails.kill_rebase_at(conn, rails.HYPERLIQUID_CIRCUIT)
        if cur_reset is not None and (self._last_rail_reset_ts is None or cur_reset > self._last_rail_reset_ts):
            self._last_rail_reset_ts = cur_reset
            if self.kill.tier > 0:
                log.info("hl_engine[%s] observed circuit 5 reset (%s); resetting in-memory kill switch", self.book, cur_reset)
                self.kill.reset()
        if not self.live_mode:
            self.router.expire_resting(SHADOW_ALO_TTL_S, live_broadcast=False)
        with self._state_lock:
            resids = list(self._pending_markout_resids)
            self._pending_markout_resids.clear()
        events: list[tuple[str, int, float, float, str]] = []
        for rv_bps in resids:
            events.extend(self.kill.evaluate(markout_resid_bps=rv_bps, reconcile_ok=self._last_recon_ok, ws_degraded=ws_hold_active))
        if now.date() != self.last_day:
            cur_eq = self._equity(mark_mids)
            day_ret = (cur_eq - self.day_start_eq) / max(self.day_start_eq, 1.0)
            events.extend(self.kill.evaluate(daily_ret=day_ret, daily_loss_pct=day_ret, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT, reconcile_ok=self._last_recon_ok, ws_degraded=ws_hold_active))
            self.day_start_eq = cur_eq
            self.last_day = now.date()
            with transaction() as conn:
                self._persist_cursor(conn)

        cur_eq = self._equity(mark_mids)
        daily_loss_pct = (cur_eq - self.day_start_eq) / max(self.day_start_eq, 1.0)
        events.extend(self.kill.evaluate(daily_loss_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT, reconcile_ok=self._last_recon_ok, ws_degraded=ws_hold_active))
        auto_resumed = False
        with transaction() as conn:
            for det, tier, met, thr, msg in events:
                persist_drift_event(conn, self.book, det, tier, met, thr, msg)
            if ws_stable and not ws_hold_active:
                auto_resumed = maybe_auto_resume_ws_pause(conn)
            self._settle_hourly_funding(conn, now, mark_mids)
            update_due_markouts(conn, self.book, mark_mids, now)
            self._persist_cursor(conn)
            # Keep open positions' mark_px fresh even between hourly funding settlements
            for a, pos in self.open_pos.items():
                mk = mark_mids.get(a)
                if mk and math.isfinite(mk) and mk > 0:
                    pos["mark_px"] = mk
                    conn.execute("UPDATE hl_positions SET mark_px = %s WHERE id = %s", (mk, pos["id"]))
            hl_rail = rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT)
            paused = bool(hl_rail.entries_paused or hl_rail.kill_switch)
        if auto_resumed:
            log.info("hl_engine[%s] auto-resumed circuit 5 after HL WS stayed healthy for %.0fs", self.book, WS_RECOVER_STABLE_S)
            record_event("info", "rails", "entries auto-resumed after HL WS recovered stably", {"circuit": rails.HYPERLIQUID_CIRCUIT, "book": self.book})

        if self.kill.tier >= 3:
            self.flatten_all(mark_mids, reason=self.kill.reason)
            self._snapshot_equity(now, mark_mids)
            return

        # Process strict trade-through shadow Alo fills first (zero phantom zero-cost fills)
        if not self.live_mode:
            self._process_shadow_alo_fills(mark_mids)

        # Close positions past due_at or stop/TP1->BE/TP2->TP1 using WS mids with REST fallback
        for a, pos in list(self.open_pos.items()):
            mid = mark_mids.get(a)
            if not mid:
                continue
            side = int(pos["side"])
            stop_px = pos.get("stop_px")
            tp_px = pos.get("tp_px")
            due_at = pos.get("due_at")
            detail = dict(pos.get("detail") or {}) if isinstance(pos.get("detail"), dict) else {}
            hit_stop = stop_px is not None and ((side > 0 and mid <= float(stop_px)) or (side < 0 and mid >= float(stop_px)))
            if hit_stop:
                tag = "be_stop" if (detail.get("tp1_hit") and not detail.get("tp2_hit")) else ("tp1_trail_stop" if detail.get("tp2_hit") else "stop")
                self._close_position(a, mid, now, reason=tag)
                continue
            # Stepped partial take-profits for deterministic rules positions
            if detail.get("rules_managed"):
                tp1_px = detail.get("tp1_px")
                tp2_px = detail.get("tp2_px")
                if not detail.get("tp1_hit") and tp1_px is not None and ((side > 0 and mid >= float(tp1_px)) or (side < 0 and mid <= float(tp1_px))):
                    self._partial_exit_rules(a, mid, now, frac=0.5, reason="tp1", move_sl_be=True)
                    continue
                if detail.get("tp1_hit") and not detail.get("tp2_hit") and tp2_px is not None and ((side > 0 and mid >= float(tp2_px)) or (side < 0 and mid <= float(tp2_px))):
                    self._partial_exit_rules(a, mid, now, frac=0.5, reason="tp2", move_sl_to=float(tp1_px) if tp1_px else None)
                    continue
            else:
                hit_tp = tp_px is not None and ((side > 0 and mid >= float(tp_px)) or (side < 0 and mid <= float(tp_px)))
                if hit_tp:
                    self._close_position(a, mid, now, reason="tp")
                    continue
            if due_at is not None and now >= due_at:
                self._close_position(a, mid, now, reason="max_hold")

        # Always allow model-driven exits with mark_mids; gate risk-increasing entries strictly on fresh WS + rails
        if self.model is not None and ws_ok and not paused and self.kill.tier < 2:
            self._evaluate_alpha_step(now, ws_mids, mark_mids, daily_loss_pct)

        self._snapshot_equity(now, mark_mids)

    def _evaluate_alpha_step(self, now: datetime, ws_mids: dict[str, float], mark_mids: dict[str, float], daily_loss_pct: float) -> None:
        assert self.model is not None and self.state is not None and self.ws is not None
        if isinstance(self.model, HLV3EnsembleModel):
            self._evaluate_ensemble_step(now, ws_mids, mark_mids, daily_loss_pct)
            return
        if isinstance(self.model, HLV2RulesModel):
            self._evaluate_rules_step(now, ws_mids, mark_mids, daily_loss_pct)
            return
        if isinstance(self.model, HLFlyModel):
            self._evaluate_fly_step(now, ws_mids, mark_mids, daily_loss_pct)
            return
        if isinstance(self.model, HLV2IntradayModel):
            self._evaluate_intraday_step(now, ws_mids, mark_mids, daily_loss_pct)
            return
        resample_rule = str(self.model.params.get("resample_rule", "15min"))
        bar_minutes = bar_minutes_from_rule(resample_rule)
        pca_window = int(self.model.params.get("pca_window", 96))
        rev_window = int(self.model.params.get("rev_window", 8))
        horizon_hours = float(self.model.horizon_bars * bar_minutes) / 60.0
        horizon_days = max(horizon_hours / 24.0, 1e-4)
        lookback_days = max(3, int(math.ceil((pca_window * 2 + rev_window * 4 + 48) * bar_minutes / 1440.0)))
        with transaction() as conn:
            rows = conn.execute(
                "SELECT asset, ts, open, high, low, close, vol_usd, funding_1h, premium_bps "
                "FROM hl_bars WHERE ts >= now() - make_interval(days => %s) ORDER BY ts ASC",
                (lookback_days,),
            ).fetchall()
        if len(rows) < 60:
            return
        raw_df = pd.DataFrame([dict(r) for r in rows])
        raw_df["ts"] = pd.to_datetime(raw_df["ts"], utc=True)
        panel = pd.concat(
            [resample_asset_frame(grp, str(a), resample_rule=resample_rule, as_of=now, drop_incomplete=True) for a, grp in raw_df.groupby("asset")],
            ignore_index=True,
        )
        try:
            mats = prepare_matrices(panel)
            if len(mats["close"]) < max(pca_window + 8, 60):
                return
            sig_p = compute_signal_panels(mats, pca_window=pca_window, rev_window=rev_window, bar_minutes=bar_minutes)
        except Exception as e:
            log.debug("hl alpha feature step skipped: %s", e)
            return
        assets = [a for a in self.model.assets if a in mats["close"].columns and a in ws_mids and a in self.state.assets]
        if len(assets) < 3:
            return
        sig_row = np.column_stack([sig_p[nm][assets].iloc[-1].to_numpy(dtype=np.float64) for nm in self.model.signal_names])
        mu_bps, side_arr, _p_meta = self.model.predict_asset_scores(sig_row)
        mu_bps = mu_bps - float(np.mean(mu_bps))
        rets_df = mats["close"][assets].pct_change().dropna().tail(max(48, pca_window))
        rets_mat = rets_df.to_numpy(dtype=np.float64)
        cov_bar = blended_covariance(rets_mat)
        ref_idx = assets.index("BTC") if "BTC" in assets else 0
        betas = compute_rolling_betas(rets_mat, ref_idx)
        # Horizon-matched Kelly: mu_bps is a horizon_bars forecast, so scale cov_bar -> cov_H!
        cov_h = cov_bar * float(max(self.model.horizon_bars, 1))
        w_kelly = fractional_kelly_weights(
            (mu_bps * 1e-4) * np.abs(side_arr), cov_h,
            kelly_frac=config.HL_KELLY_FRAC, max_asset_frac=config.HL_MAX_ASSET_FRAC,
            max_gross_lev=config.HL_MAX_GROSS_LEV, betas=betas, max_abs_beta=config.HL_MAX_ABS_BETA,
            cvar_99_limit=config.HL_CVAR_99_LIMIT, horizon_days=horizon_days,
        )
        _, net_b, cvar_frac = portfolio_risk_metrics(w_kelly, cov_bar, bars_per_day=1440.0 / bar_minutes, betas=betas)
        self._last_net_beta = net_b
        self._last_cvar_99_usd = cvar_frac * max(self._equity(mark_mids), 1.0)
        self._last_betas = {a: float(betas[i]) for i, a in enumerate(assets)}
        cum_gross, cum_beta, eq = self._portfolio_exposures(mark_mids)
        now_ms = now.timestamp() * 1000.0
        bars_per_day = max(1.0, 1440.0 / float(bar_minutes))
        alpha_hl_s = max(60.0, horizon_hours * 3600.0 * 0.5)
        exp_wait_s = max(15.0, float(bar_minutes) * 60.0 * 0.05)
        for i, a in enumerate(assets):
            if a in self.open_pos:
                continue
            if any(info["asset"] == a and not info.get("reduce_only") for info in self.router.get_resting_snapshot().values()):
                continue
            wt = float(w_kelly[i])
            if abs(wt) < 0.02:
                continue
            spec = self.state.assets[a]
            st = self.ws.states[a]
            m = st.metrics(sar_notional_usd=max(1000.0, abs(wt) * eq))
            mid = ws_mids[a]
            cex_mid, _lag, n_cex = st.cex_median_mid(now_ms, stale_ms=config.HL_STALE_MS)
            div_bps = ((mid - cex_mid) / cex_mid * 1e4) if (n_cex > 0 and math.isfinite(cex_mid) and cex_mid > 0) else 0.0
            fund_carry = (st.funding_1h if math.isfinite(st.funding_1h) else 0.0) * horizon_hours * 1e4
            sigma_bps = float(math.sqrt(max(cov_h[i, i], 1e-6)) * 1e4)
            q_usd = abs(wt) * eq
            ed = evaluate_edge(
                mu_price_bps=float(mu_bps[i]), funding_carry_bps=fund_carry, sigma_bps=sigma_bps,
                q_usd=q_usd, bar_vol_usd=max(spec.day_ntl_vlm / bars_per_day, 10_000.0),
                half_spread_bps=0.5 * m["spread_bps"],
                fee_maker=self.state.account.maker_fee, fee_taker=self.state.account.taker_fee,
                alpha_half_life_s=alpha_hl_s, expected_fill_wait_s=exp_wait_s,
                sar_bps=m["sar_bps"], max_sar_bps=config.HL_MAX_SAR_BPS, spread_bps=m["spread_bps"],
                cex_oracle_div_bps=div_bps, quota=self.quota, ts_s=now.timestamp(),
                macro_windows=config.HL_MACRO_BLACKOUT_UTC,
            )
            if ed.mode == "skip" or ed.side == 0:
                continue
            liq_px = self._estimated_or_live_liq_px(a, ed.side, mid)
            rv = check_order_risk(
                asset=a, target_weight=wt, cur_signed_qty=0.0, entry_px=mid, mark_px=mid,
                liq_px=liq_px, sigma_jump=max(sigma_bps * 1e-4, 0.01),
                daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                kill_tier=self.kill.tier, max_asset_frac=config.HL_MAX_ASSET_FRAC,
            )
            if not rv.allowed or abs(rv.clipped_weight) < 0.02:
                continue
            # Strictly align order direction with sign(rv.clipped_weight) (incl. funding carry direction)
            order_side = 1 if rv.clipped_weight > 0 else -1
            if order_side != ed.side:
                continue
            eff_w = rv.clipped_weight
            # Enforce cumulative portfolio gross leverage and net beta caps across the order loop
            if cum_gross + abs(eff_w) > float(config.HL_MAX_GROSS_LEV) + 1e-9:
                room = max(0.0, float(config.HL_MAX_GROSS_LEV) - cum_gross)
                if room < 0.02:
                    continue
                eff_w = math.copysign(room, eff_w)
            b_i = float(betas[i]) if math.isfinite(float(betas[i])) else 1.0
            if abs(cum_beta + eff_w * b_i) > float(config.HL_MAX_ABS_BETA) + 1e-9 and abs(cum_beta + eff_w * b_i) > abs(cum_beta):
                continue
            self._ensure_asset_leverage(a)
            qty = format_size(abs(eff_w) * eq / mid, spec.sz_decimals)
            lim_px = format_price(m["bid"] if order_side > 0 else m["ask"], spec.sz_decimals, rounding="down" if order_side > 0 else "up")
            if ed.mode == "Ioc":
                lim_px = format_price(mid * (1.0015 if order_side > 0 else 0.9985), spec.sz_decimals, rounding="up" if order_side > 0 else "down")
            intent = OrderIntent(
                book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                sz_decimals=spec.sz_decimals, side=order_side, qty=qty, limit_px=lim_px,
                tif=ed.mode, reduce_only=False, strategy="hl_v2_combo",
                signal_ts_ms=int(now_ms), expected_cost_bps=abs(mu_bps[i]) - (ed.e_make_bps if ed.mode == "Alo" else ed.e_take_bps),
                expected_edge_bps=ed.e_make_bps if ed.mode == "Alo" else ed.e_take_bps,
                seq=self._next_seq(),
            )
            res = self.router.submit(
                intent, best_bid=m["bid"], best_ask=m["ask"],
                maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                live_broadcast=self.live_mode,
            )
            if res.get("state") == "filled":
                self._mark_sync_handled_cloid(res["cloid"])
                f_px = float(res.get("avg_fill_px") or lim_px)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                stop_dist = max(0.015, 2.5 * sigma_bps * 1e-4)
                stop_px = f_px * (1.0 - stop_dist if order_side > 0 else 1.0 + stop_dist)
                tp_px = f_px * (1.0 + stop_dist * 1.6 if order_side > 0 else 1.0 - stop_dist * 1.6)
                due_at = now + timedelta(minutes=self.model.horizon_bars * bar_minutes)
                self.fees += f_fee
                self.cash -= f_fee
                init_detail = {
                    "fees_total_usd": round(f_fee, 6), "trims": [],
                    "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                }
                cum_gross += abs(f_qty * f_px) / max(eq, 1.0)
                cum_beta += (order_side * f_qty * f_px / max(eq, 1.0)) * b_i
                with transaction() as conn:
                    pid = conn.execute(
                        """INSERT INTO hl_positions (
                            book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                            fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,0,'open','hl_v2_combo',%s,%s,%s,%s) RETURNING id""",
                        (self.book, a, order_side, f_qty, f_qty * f_px, f_px, f_px, stop_px, tp_px, f_fee, res["cloid"], now, due_at, json.dumps(init_detail)),
                    ).fetchone()["id"]
                    record_markout_fill(
                        conn, cloid=res["cloid"], book=self.book, asset=a, side=order_side,
                        qty=f_qty, fill_px=f_px, decision_mid=mid, fee_usd=f_fee,
                        modeled_cost_bps=intent.expected_cost_bps, strategy="hl_v2_combo", fill_ts=now,
                    )
                is_b = order_side * (f_px - mid) / mid * 1e4 + (f_fee / max(f_qty * f_px, 1e-9)) * 1e4
                self._queue_markout_residual(is_b, intent.expected_cost_bps)
                self.open_pos[a] = {
                    "id": int(pid), "asset": a, "side": order_side, "qty": f_qty, "notional_usd": f_qty * f_px,
                    "entry_px": f_px, "mark_px": f_px, "stop_px": stop_px, "tp_px": tp_px,
                    "fee_usd": f_fee, "funding_usd": 0.0, "realized_usd": 0.0, "detail": init_detail,
                    "entry_cloid": res["cloid"], "due_at": due_at,
                }

    def _rebalance_target_weights(
        self,
        *,
        now: datetime,
        ws_mids: dict[str, float],
        mark_mids: dict[str, float],
        daily_loss_pct: float,
        target_w: dict[str, float],
        sig_h: dict[str, float],
        mu_price_bps: dict[str, float],
        deadband: float,
        strategy: str,
        horizon_hours: float,
        max_hold_days: float,
        bars_per_day: float,
        stop_floor: float,
    ) -> None:
        """Shared rebalance executor for both Swing 4h and Intraday 15m OHLC books."""
        assert self.state is not None and self.ws is not None
        eq = max(self._equity(mark_mids), 1.0)
        prev_w = {
            a: int(pos["side"]) * float(pos["qty"]) * (mark_mids.get(a) or float(pos["entry_px"])) / eq
            for a, pos in self.open_pos.items()
        }
        now_ms = now.timestamp() * 1000.0
        # 1. Close flipped or zero targets first (reduceOnly; uses mark_mids fallback so low-vol coins stay closable!)
        for a, pos in list(self.open_pos.items()):
            mid = mark_mids.get(a)
            if not mid:
                continue
            tw = float(target_w.get(a, 0.0))
            cur_side = int(pos["side"])
            if abs(tw) < 1e-4 or (tw > 0 and cur_side < 0) or (tw < 0 and cur_side > 0):
                self._close_position(a, mid, now, reason=f"{strategy}_exit")
        # Cancel any resting Alo orders whose signal has flipped or disappeared
        for cloid, info in list(self.router.get_resting_snapshot().items()):
            tw_r = float(target_w.get(info["asset"], 0.0))
            if not info.get("reduce_only") and (abs(tw_r) < 1e-4 or (tw_r > 0 and info["side"] < 0) or (tw_r < 0 and info["side"] > 0)):
                self.router.cancel_by_cloid(int(info["asset_idx"]), cloid, urgent=True, live_broadcast=self.live_mode)
        # 2. Trim or enter/resize active targets with real per-asset Stage-3 mu_price_bps & exact pro-rata trim accounting
        cum_gross, cum_beta, eq = self._portfolio_exposures(mark_mids)
        alpha_hl_s = max(60.0, horizon_hours * 3600.0 * 0.5)
        exp_wait_s = max(15.0, (1440.0 / max(bars_per_day, 1.0)) * 60.0 * 0.05)
        for a, tw in target_w.items():
            if abs(tw) < 1e-4 or a not in self.state.assets:
                continue
            pos = self.open_pos.get(a)
            cur_w = prev_w.get(a, 0.0) if pos else 0.0
            dw = float(tw) - cur_w
            if abs(dw) < deadband:
                continue
            side = 1 if dw > 0 else -1
            is_trim = bool(pos and side == -int(pos["side"]))
            if is_trim and pos is not None:
                mid = mark_mids.get(a)
                if not mid:
                    continue
                spec = self.state.assets[a]
                cur_qty = float(pos["qty"])
                trim_qty = format_size(min(cur_qty, abs(dw) * eq / mid), spec.sz_decimals)
                rem_est = max(0.0, cur_qty - trim_qty)
                if cur_qty > 0 and (rem_est <= 1e-12 or rem_est * mid < MIN_NOTIONAL_USD):
                    self._close_position(a, mid, now, reason=f"{strategy}_trim_close")
                    continue
                if trim_qty <= 0 or trim_qty * mid < MIN_NOTIONAL_USD:
                    continue
                bid_q, ask_q = self._book_bid_ask(a, mid)
                lim_px = format_price(mid * (1.002 if side > 0 else 0.998), spec.sz_decimals, rounding="up" if side > 0 else "down")
                intent = OrderIntent(
                    book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                    sz_decimals=spec.sz_decimals, side=side, qty=trim_qty, limit_px=lim_px,
                    tif="Ioc", reduce_only=True, strategy=f"{strategy}_trim",
                    signal_ts_ms=int(now_ms), seq=self._next_seq(),
                )
                res = self.router.submit(
                    intent, best_bid=bid_q, best_ask=ask_q,
                    maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                    live_broadcast=self.live_mode,
                )
                if res.get("state") in ("filled", "partial"):
                    self._mark_sync_handled_cloid(res["cloid"])
                    ex_px = float(res.get("avg_fill_px") or mid)
                    f_qty = float(res.get("filled_qty") or trim_qty)
                    ex_fee = float(res.get("fee_usd") or 0.0)
                    if f_qty > 0:
                        gross, rem_qty, detail = _apply_partial_trim_accounting(pos, f_qty, ex_px, ex_fee, now)
                        self.realized += gross
                        self.fees += ex_fee
                        self.cash += gross - ex_fee
                        b_a = float(self._last_betas.get(a, 1.0))
                        dw_real = (f_qty * ex_px) / max(eq, 1.0)
                        cum_gross = max(0.0, cum_gross - dw_real)
                        cum_beta -= int(pos["side"]) * dw_real * b_a
                        if rem_qty <= 1e-12:
                            with transaction() as conn:
                                conn.execute(
                                    "UPDATE hl_positions SET status='closed', qty=0, exit_px=%s, mark_px=%s, fee_usd=%s, "
                                    "funding_usd=%s, realized_usd=%s, exit_reason=%s, exit_cloid=%s, closed_at=%s, detail=%s WHERE id=%s",
                                    (ex_px, ex_px, pos["fee_usd"], pos["funding_usd"], pos["realized_usd"],
                                     f"{strategy}_trim_close", res["cloid"], now, json.dumps(detail), pos["id"]),
                                )
                                record_markout_fill(
                                    conn, cloid=res["cloid"], book=self.book, asset=a, side=side,
                                    qty=f_qty, fill_px=ex_px, decision_mid=mid, fee_usd=ex_fee,
                                    modeled_cost_bps=self.state.account.taker_fee * 1e4, strategy=f"{strategy}_trim_close", fill_ts=now,
                                )
                            del self.open_pos[a]
                        else:
                            with transaction() as conn:
                                conn.execute(
                                    "UPDATE hl_positions SET qty=%s, notional_usd=%s, mark_px=%s, fee_usd=%s, "
                                    "funding_usd=%s, realized_usd=%s, detail=%s WHERE id=%s",
                                    (rem_qty, rem_qty * ex_px, ex_px, pos["fee_usd"], pos["funding_usd"],
                                     pos["realized_usd"], json.dumps(detail), pos["id"]),
                                )
                                record_markout_fill(
                                    conn, cloid=res["cloid"], book=self.book, asset=a, side=side,
                                    qty=f_qty, fill_px=ex_px, decision_mid=mid, fee_usd=ex_fee,
                                    modeled_cost_bps=self.state.account.taker_fee * 1e4, strategy=f"{strategy}_trim", fill_ts=now,
                                )
                            if rem_qty * ex_px < MIN_NOTIONAL_USD:
                                log.warning("hl_engine[%s] trim left < $%.0f dust on %s (%.8g @ %.6g); closing via reduceOnly",
                                            self.book, MIN_NOTIONAL_USD, a, rem_qty, ex_px)
                                self._close_position(a, ex_px, now, reason=f"{strategy}_trim_dust")
                continue

            # Risk-increasing entries STRICTLY require a fresh WS mid & live WS book state
            if a not in ws_mids:
                continue
            st = self.ws.states.get(a)
            if st is None:
                continue
            mid = ws_mids[a]
            spec = self.state.assets[a]
            m = st.metrics(sar_notional_usd=max(1000.0, abs(dw) * eq))
            cex_mid, _lag, n_cex = st.cex_median_mid(now_ms, stale_ms=config.HL_STALE_MS)
            div_bps = ((mid - cex_mid) / cex_mid * 1e4) if (n_cex > 0 and math.isfinite(cex_mid) and cex_mid > 0) else 0.0
            fund_carry = (st.funding_1h if math.isfinite(st.funding_1h) else 0.0) * horizon_hours * 1e4
            sigma_h = float(sig_h.get(a, 0.05))
            # Real per-asset expected pure-price return (zero hardcoded constant!)
            mu_a = float(mu_price_bps.get(a, 0.0))
            if abs(mu_a) <= 1e-6 or (mu_a * side <= 0.0):
                continue
            q_usd = abs(dw) * eq
            ed = evaluate_edge(
                mu_price_bps=mu_a, funding_carry_bps=fund_carry, sigma_bps=sigma_h * 1e4,
                q_usd=q_usd, bar_vol_usd=max(spec.day_ntl_vlm / max(bars_per_day, 1.0), 10_000.0),
                half_spread_bps=0.5 * m["spread_bps"],
                fee_maker=self.state.account.maker_fee, fee_taker=self.state.account.taker_fee,
                alpha_half_life_s=alpha_hl_s, expected_fill_wait_s=exp_wait_s,
                sar_bps=m["sar_bps"], max_sar_bps=config.HL_MAX_SAR_BPS, spread_bps=m["spread_bps"],
                cex_oracle_div_bps=div_bps, quota=self.quota, ts_s=now.timestamp(),
                macro_windows=config.HL_MACRO_BLACKOUT_UTC,
            )
            if ed.mode == "skip" or ed.side == 0:
                continue
            cur_sq = (int(pos["side"]) * float(pos["qty"])) if pos else 0.0
            liq_px = self._estimated_or_live_liq_px(a, ed.side, mid)
            rv = check_order_risk(
                asset=a, target_weight=tw, cur_signed_qty=cur_sq,
                entry_px=float(pos["entry_px"]) if pos else mid, mark_px=mid,
                liq_px=liq_px, sigma_jump=max(sigma_h, 0.02),
                daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                kill_tier=self.kill.tier, max_asset_frac=config.HL_MAX_ASSET_FRAC,
                cur_weight=cur_w if pos else None,
            )
            if not rv.allowed:
                continue
            eff_w = rv.clipped_weight
            order_side = 1 if (eff_w - cur_w) > 0 else -1
            if (eff_w - cur_w) * side <= 1e-6 or order_side != ed.side:
                continue
            delta_w = abs(eff_w - cur_w)
            if cum_gross + delta_w > float(config.HL_MAX_GROSS_LEV) + 1e-9:
                room = max(0.0, float(config.HL_MAX_GROSS_LEV) - cum_gross)
                if room < deadband:
                    continue
                delta_w = room
            b_a = float(self._last_betas.get(a, 1.0))
            proj_beta = cum_beta + order_side * delta_w * b_a
            if abs(proj_beta) > float(config.HL_MAX_ABS_BETA) + 1e-9 and abs(proj_beta) > abs(cum_beta):
                continue
            self._ensure_asset_leverage(a)
            q_usd = delta_w * eq
            qty = format_size(q_usd / mid, spec.sz_decimals)
            if qty <= 0 or qty * mid < 10.0:
                continue
            lim_px = format_price(m["bid"] if order_side > 0 else m["ask"], spec.sz_decimals, rounding="down" if order_side > 0 else "up")
            if ed.mode == "Ioc":
                lim_px = format_price(mid * (1.0015 if order_side > 0 else 0.9985), spec.sz_decimals, rounding="up" if order_side > 0 else "down")
            intent = OrderIntent(
                book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                sz_decimals=spec.sz_decimals, side=order_side, qty=qty, limit_px=lim_px,
                tif=ed.mode, reduce_only=False, strategy=strategy,
                signal_ts_ms=int(now_ms),
                expected_cost_bps=abs(mu_a) - (ed.e_make_bps if ed.mode == "Alo" else ed.e_take_bps),
                expected_edge_bps=ed.e_make_bps if ed.mode == "Alo" else ed.e_take_bps,
                seq=self._next_seq(),
            )
            res = self.router.submit(
                intent, best_bid=m["bid"], best_ask=m["ask"],
                maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                live_broadcast=self.live_mode,
            )
            if res.get("state") in ("filled", "partial"):
                self._mark_sync_handled_cloid(res["cloid"])
                f_px = float(res.get("avg_fill_px") or lim_px)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                if f_qty <= 0:
                    continue
                stop_dist = max(stop_floor, 2.5 * sigma_h)
                stop_px = f_px * (1.0 - stop_dist if order_side > 0 else 1.0 + stop_dist)
                self.fees += f_fee
                self.cash -= f_fee
                cum_gross += (f_qty * f_px) / max(eq, 1.0)
                cum_beta += (order_side * f_qty * f_px / max(eq, 1.0)) * b_a
                is_b = order_side * (f_px - mid) / mid * 1e4 + (f_fee / max(f_qty * f_px, 1e-9)) * 1e4
                self._queue_markout_residual(is_b, intent.expected_cost_bps)
                if pos is None:
                    due_at = now + timedelta(days=max_hold_days)
                    init_detail = {
                        "fees_total_usd": round(f_fee, 6), "trims": [],
                        "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                    }
                    with transaction() as conn:
                        pid = conn.execute(
                            """INSERT INTO hl_positions (
                                book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                                fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NULL,%s,0,0,'open',%s,%s,%s,%s,%s) RETURNING id""",
                            (self.book, a, order_side, f_qty, f_qty * f_px, f_px, f_px, stop_px, f_fee,
                             strategy, res["cloid"], now, due_at, json.dumps(init_detail)),
                        ).fetchone()["id"]
                        record_markout_fill(
                            conn, cloid=res["cloid"], book=self.book, asset=a, side=order_side,
                            qty=f_qty, fill_px=f_px, decision_mid=mid, fee_usd=f_fee,
                            modeled_cost_bps=intent.expected_cost_bps, strategy=strategy, fill_ts=now,
                        )
                    self.open_pos[a] = {
                        "id": int(pid), "asset": a, "side": order_side, "qty": f_qty, "notional_usd": f_qty * f_px,
                        "entry_px": f_px, "mark_px": f_px, "stop_px": stop_px, "tp_px": None,
                        "fee_usd": f_fee, "funding_usd": 0.0, "realized_usd": 0.0, "detail": init_detail,
                        "entry_cloid": res["cloid"], "due_at": due_at,
                    }
                else:
                    old_q = float(pos["qty"])
                    new_q = old_q + f_qty
                    avg_ep = (old_q * float(pos["entry_px"]) + f_qty * f_px) / max(new_q, 1e-12)
                    pos["qty"] = new_q
                    pos["entry_px"] = avg_ep
                    pos["notional_usd"] = new_q * f_px
                    detail = _parse_pos_detail(pos)
                    prev_total = float(detail.get("fees_total_usd") if detail.get("fees_total_usd") is not None else float(pos.get("fee_usd") or 0.0))
                    pos["fee_usd"] = float(pos.get("fee_usd") or 0.0) + f_fee
                    pos["stop_px"] = stop_px
                    detail["fees_total_usd"] = round(prev_total + f_fee, 6)
                    pos["detail"] = detail
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE hl_positions SET qty=%s, entry_px=%s, notional_usd=%s, mark_px=%s, stop_px=%s, fee_usd=%s, detail=%s WHERE id=%s",
                            (new_q, avg_ep, new_q * f_px, f_px, stop_px, pos["fee_usd"], json.dumps(detail), pos["id"]),
                        )
                        record_markout_fill(
                            conn, cloid=res["cloid"], book=self.book, asset=a, side=order_side,
                            qty=f_qty, fill_px=f_px, decision_mid=mid, fee_usd=f_fee,
                            modeled_cost_bps=intent.expected_cost_bps, strategy=strategy, fill_ts=now,
                        )

    def _evaluate_ensemble_step(self, now: datetime, ws_mids: dict[str, float], mark_mids: dict[str, float], daily_loss_pct: float) -> None:
        """Rebalance ``adapt_full3s_kelly`` strictly on completed 4h bars with persisted cursor & half-Kelly."""
        assert isinstance(self.model, HLV3EnsembleModel) and self.state is not None and self.ws is not None
        key_4h = int(now.timestamp()) // 14_400
        if self._last_4h_key == key_4h:
            return
        with transaction() as conn:
            panel = load_live_4h_panel(conn, self.model.assets, lookback_days=210, as_of=now)
        if panel.empty:
            return
        eq = max(self._equity(mark_mids), 1.0)
        prev_w = {
            a: int(pos["side"]) * float(pos["qty"]) * (mark_mids.get(a) or float(pos["entry_px"])) / eq
            for a, pos in self.open_pos.items()
        }
        try:
            target_w, sig_72h, mu_bps, new_live_state, risk_info = self.model.predict_target_weights(
                panel,
                prev_w=prev_w,
                live_state=self._live_alloc_state,
                kelly_frac=config.HL_KELLY_FRAC,
                max_asset_frac=config.HL_MAX_ASSET_FRAC,
                max_gross_lev=config.HL_MAX_GROSS_LEV,
                max_abs_beta=config.HL_MAX_ABS_BETA,
                cvar_99_limit=config.HL_CVAR_99_LIMIT,
            )
        except Exception as e:
            log.warning("hl_engine[%s] ensemble step skipped: %s", self.book, e)
            return
        self._live_alloc_state = new_live_state
        self._last_net_beta = float(risk_info["net_beta"])
        self._last_cvar_99_usd = float(risk_info["cvar_99_frac"]) * eq
        self._rebalance_target_weights(
            now=now, ws_mids=ws_mids, mark_mids=mark_mids, daily_loss_pct=daily_loss_pct,
            target_w=target_w, sig_h=sig_72h, mu_price_bps=mu_bps,
            deadband=self.model.deadband, strategy=self.model.family,
            horizon_hours=72.0, max_hold_days=7.0, bars_per_day=6.0, stop_floor=0.05,
        )
        # Advance 4h cursor ONLY after rebalance succeeds
        self._last_4h_key = key_4h
        with transaction() as conn:
            self._persist_cursor(conn)

    def _evaluate_intraday_step(self, now: datetime, ws_mids: dict[str, float], mark_mids: dict[str, float], daily_loss_pct: float) -> None:
        """Rebalance ``ohlc_mtf_15m_kelly`` strictly on completed 15m bars with persisted cursor & half-Kelly."""
        assert isinstance(self.model, HLV2IntradayModel) and self.state is not None and self.ws is not None
        key_15m = int(now.timestamp()) // 900
        if self._last_15m_key == key_15m:
            return
        with transaction() as conn:
            panel_1m = load_live_intraday_panel(conn, self.model.assets, lookback_days=28, as_of=now)
        if panel_1m.empty:
            return
        eq = max(self._equity(mark_mids), 1.0)
        prev_w = {
            a: int(pos["side"]) * float(pos["qty"]) * (mark_mids.get(a) or float(pos["entry_px"])) / eq
            for a, pos in self.open_pos.items()
        }
        try:
            target_w, sig_h, mu_bps, risk_info = self.model.predict_target_weights(
                panel_1m,
                prev_w=prev_w,
                kelly_frac=config.HL_KELLY_FRAC,
                max_asset_frac=config.HL_MAX_ASSET_FRAC,
                max_gross_lev=config.HL_MAX_GROSS_LEV,
                max_abs_beta=config.HL_MAX_ABS_BETA,
                cvar_99_limit=config.HL_CVAR_99_LIMIT,
            )
        except Exception as e:
            log.warning("hl_engine[%s] intraday step skipped: %s", self.book, e)
            return
        self._last_net_beta = float(risk_info["net_beta"])
        self._last_cvar_99_usd = float(risk_info["cvar_99_frac"]) * eq
        h_hrs = float(self.model.horizon_bars * self.model.bar_minutes) / 60.0
        self._rebalance_target_weights(
            now=now, ws_mids=ws_mids, mark_mids=mark_mids, daily_loss_pct=daily_loss_pct,
            target_w=target_w, sig_h=sig_h, mu_price_bps=mu_bps,
            deadband=self.model.deadband, strategy=self.model.family,
            horizon_hours=h_hrs, max_hold_days=max(0.5, (h_hrs * 2.0) / 24.0), bars_per_day=96.0, stop_floor=0.02,
        )
        # Advance 15m cursor ONLY after rebalance succeeds
        self._last_15m_key = key_15m
        with transaction() as conn:
            self._persist_cursor(conn)

    def _process_shadow_alo_fills(self, mark_mids: dict[str, float]) -> None:
        fills = self.router.fill_shadow_resting(mark_mids, max_age_s=900.0)
        for stale_k in list(self._pending_rules_meta):
            if stale_k not in self.router._resting and all(fl["cloid"] != stale_k for fl in fills):
                self._pending_rules_meta.pop(stale_k, None)
        for fl in fills:
            a = fl["asset"]
            meta = self._pending_rules_meta.pop(fl["cloid"], None)
            if fl["reduce_only"] or a in self.open_pos:
                continue
            if not meta:
                continue
            f_px = float(fl["fill_px"])
            f_qty = float(fl["qty"])
            f_fee = float(fl["fee_usd"])
            now = fl["fill_ts"]
            self.fees += f_fee
            self.cash -= f_fee
            detail = {
                "rules_managed": True, "fees_total_usd": round(f_fee, 6), "trims": [],
                "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                "playbook": meta["playbook"], "entry_reasons": meta["entry_reasons"],
                "tp1_px": meta["tp1_px"], "tp2_px": meta["tp2_px"], "tp1_hit": False, "tp2_hit": False,
                "aoc_added": False, "orig_qty": f_qty, "orig_entry_px": f_px, "atr7": meta["atr7"], "checklist": meta.get("checklist") or {},
            }
            for ek in ("fly_managed", "scored_ts", "channel", "sl_frac", "teacher_prior", "x_sweet", "x_bitter", "x_ctx", "sweet_score", "bitter_score", "net_score", "threshold"):
                if ek in meta:
                    detail[ek] = meta[ek]
            with transaction() as conn:
                row = conn.execute(
                    """INSERT INTO hl_positions (
                        book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                        fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,0,'open',%s,%s,%s,%s,%s) RETURNING id""",
                    (self.book, a, int(fl["side"]), f_qty, f_qty * f_px, f_px, f_px,
                     meta["stop_px"], meta["tp2_px"], f_fee, meta["strategy"], fl["cloid"], now, meta["due_at"], json.dumps(detail)),
                ).fetchone()
                record_markout_fill(
                    conn, cloid=fl["cloid"], book=self.book, asset=a, side=int(fl["side"]),
                    qty=f_qty, fill_px=f_px, decision_mid=f_px, fee_usd=f_fee,
                    modeled_cost_bps=(self.state.account.maker_fee * 1e4 if self.state else 1.5),
                    strategy=meta["strategy"], fill_ts=now,
                )
            self.open_pos[a] = {
                "id": int(row["id"]), "asset": a, "side": int(fl["side"]), "qty": f_qty,
                "entry_px": f_px, "mark_px": f_px, "stop_px": meta["stop_px"], "tp_px": meta["tp2_px"],
                "fee_usd": f_fee, "funding_usd": 0.0, "realized_usd": 0.0, "due_at": meta["due_at"],
                "strategy": meta["strategy"], "detail": detail,
            }

    def _partial_exit_rules(self, asset: str, mid: float, now: datetime, *, frac: float, reason: str,
                            move_sl_be: bool = False, move_sl_to: float | None = None) -> None:
        pos = self.open_pos.get(asset)
        if not pos or self.state is None or asset not in self.state.assets:
            return
        spec = self.state.assets[asset]
        side = -int(pos["side"])
        cur_qty = float(pos["qty"])
        q_part = format_size(cur_qty * frac, spec.sz_decimals)
        rem_est = max(0.0, cur_qty - q_part)
        if cur_qty > 0 and (rem_est <= 1e-12 or rem_est * mid < MIN_NOTIONAL_USD):
            self._close_position(asset, mid, now, reason=reason)
            return
        if q_part <= 0 or q_part * mid < MIN_NOTIONAL_USD:
            return
        lim_px = format_price(mid * (1.002 if side > 0 else 0.998), spec.sz_decimals, rounding="up" if side > 0 else "down")
        intent = OrderIntent(
            book=self.book, run_id=self.run_id, asset=asset, asset_idx=spec.asset_idx,
            sz_decimals=spec.sz_decimals, side=side, qty=q_part, limit_px=lim_px,
            tif="Ioc", reduce_only=True, strategy=f"rules_{reason}",
            signal_ts_ms=int(now.timestamp() * 1000), seq=self._next_seq(),
        )
        res = self.router.submit(
            intent, best_bid=mid, best_ask=mid,
            maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
            live_broadcast=self.live_mode,
        )
        if res.get("state") != "filled":
            return
        ex_px = float(res.get("avg_fill_px") or mid)
        f_qty = float(res.get("filled_qty") or q_part)
        ex_fee = float(res.get("fee_usd") or 0.0)
        gross, rem_qty, detail = _apply_partial_trim_accounting(pos, f_qty, ex_px, ex_fee, now)
        if reason == "tp1":
            detail["tp1_hit"] = True
        elif reason == "tp2":
            detail["tp2_hit"] = True
        if move_sl_be:
            be_px = float(pos["entry_px"]) * (1.0 + BE_FEE_BUFFER if int(pos["side"]) > 0 else 1.0 - BE_FEE_BUFFER)
            pos["stop_px"] = max(float(pos["stop_px"]), be_px) if int(pos["side"]) > 0 else min(float(pos["stop_px"]), be_px)
        if move_sl_to is not None:
            pos["stop_px"] = max(float(pos["stop_px"]), move_sl_to) if int(pos["side"]) > 0 else min(float(pos["stop_px"]), move_sl_to)
        self.realized += gross
        self.fees += ex_fee
        self.cash += gross - ex_fee
        pos["detail"] = detail
        with transaction() as conn:
            if rem_qty <= 1e-12:
                conn.execute(
                    "UPDATE hl_positions SET status='closed', qty=0, exit_px=%s, mark_px=%s, fee_usd=%s, funding_usd=%s, "
                    "realized_usd=%s, exit_reason=%s, exit_cloid=%s, closed_at=%s, detail=%s WHERE id=%s",
                    (ex_px, ex_px, pos["fee_usd"], pos["funding_usd"], pos["realized_usd"], reason, res["cloid"], now, json.dumps(detail), pos["id"]),
                )
            else:
                conn.execute(
                    "UPDATE hl_positions SET qty=%s, notional_usd=%s, mark_px=%s, stop_px=%s, fee_usd=%s, "
                    "funding_usd=%s, realized_usd=%s, detail=%s WHERE id=%s",
                    (rem_qty, rem_qty * ex_px, ex_px, pos["stop_px"], pos["fee_usd"], pos["funding_usd"], pos["realized_usd"], json.dumps(detail), pos["id"]),
                )
            record_markout_fill(
                conn, cloid=res["cloid"], book=self.book, asset=asset, side=side,
                qty=f_qty, fill_px=ex_px, decision_mid=mid, fee_usd=ex_fee,
                modeled_cost_bps=self.state.account.taker_fee * 1e4, strategy=f"rules_{reason}", fill_ts=now,
            )
        if rem_qty <= 1e-12:
            self._on_fly_position_closed(asset, pos, float(pos["realized_usd"]), now, reason)
            del self.open_pos[asset]
        elif rem_qty * ex_px < MIN_NOTIONAL_USD:
            log.warning("hl_engine[%s] rules_%s left < $%.0f dust on %s (%.8g @ %.6g); closing via reduceOnly",
                        self.book, reason, MIN_NOTIONAL_USD, asset, rem_qty, ex_px)
            self._close_position(asset, ex_px, now, reason=f"{reason}_dust")

    def _evaluate_rules_step(self, now: datetime, ws_mids: dict[str, float], mark_mids: dict[str, float], daily_loss_pct: float) -> None:
        """Run deterministic Go/No-Go checklists, exits, runner trails, winner-only AOC, and maker-first Alo entries."""
        assert isinstance(self.model, HLV2RulesModel) and self.state is not None and self.ws is not None
        tf = self.model.timeframe
        bar_s = 900 if tf == "15min" else (14400 if tf == "4h" else 86400)
        key = int(now.timestamp()) // bar_s
        if self._last_rules_key == key:
            return
        with transaction() as conn:
            panel = load_live_4h_panel(conn, self.model.assets, lookback_days=300 if tf == "1D" else 120, as_of=now) if tf in ("4h", "1D") else load_live_intraday_panel(conn, self.model.assets, lookback_days=28, as_of=now)
        if panel.empty:
            return
        try:
            decs, meta = self.model.predict_live_decisions(panel, as_of=now)
        except Exception as e:
            log.warning("hl_engine[%s] rules step skipped: %s", self.book, e)
            return
        self._last_rules_key = key
        with transaction() as conn:
            self._persist_cursor(conn)
            _save_ui_json(conn, _state_key("checklists", self.book), {"updated_at": now.isoformat(), "timeframe": tf, "bar_ts": meta["bar_ts"], "items": decs})

        eq = max(self._equity(mark_mids), 1.0)
        gross_now = sum(float(p["qty"]) * (mark_mids.get(a) or float(p["entry_px"])) for a, p in self.open_pos.items()) / eq
        now_ms = now.timestamp() * 1000.0
        # 1. Manage existing positions: tighten runner trail, check deterministic invalidations, winner-only AOC
        for a, pos in list(self.open_pos.items()):
            d = decs.get(a)
            mid = mark_mids.get(a)
            if not d or not mid:
                continue
            s = int(pos["side"])
            detail = dict(pos.get("detail") or {}) if isinstance(pos.get("detail"), dict) else {}
            if s > 0:
                tr_c = float(d.get("trail_long") or pos["stop_px"])
                if math.isfinite(tr_c) and tr_c < mid and tr_c > float(pos["stop_px"]):
                    pos["stop_px"] = tr_c
                    with transaction() as conn:
                        conn.execute("UPDATE hl_positions SET stop_px=%s WHERE id=%s", (tr_c, pos["id"]))
                ex_r = d.get("long_exit_reasons") or []
            else:
                tr_c = float(d.get("trail_short") or pos["stop_px"])
                if math.isfinite(tr_c) and tr_c > mid and tr_c < float(pos["stop_px"]):
                    pos["stop_px"] = tr_c
                    with transaction() as conn:
                        conn.execute("UPDATE hl_positions SET stop_px=%s WHERE id=%s", (tr_c, pos["id"]))
                ex_r = d.get("short_exit_reasons") or []
            if ex_r:
                self._close_position(a, mid, now, reason=str(ex_r[0]))
                continue
            # Winner-only Add-On Candle (AOC): strictly AFTER TP1 hit & unrealized > 0 (never martingale!)
            if self.model.use_aoc and detail.get("tp1_hit") and (not detail.get("aoc_added")) and (s * (mid - float(pos["entry_px"])) > 0):
                aoc_ok = bool(d.get("aoc_long")) if s > 0 else bool(d.get("aoc_short"))
                if aoc_ok and a in ws_mids and a in self.state.assets:
                    spec = self.state.assets[a]
                    add_q = format_size(min(float(pos["qty"]) * 0.5, float(detail.get("orig_qty") or pos["qty"]) * 0.5), spec.sz_decimals)
                    if add_q > 0 and add_q * mid >= 10.0 and (gross_now + add_q * mid / eq) <= config.HL_MAX_GROSS_LEV:
                        lim_px = format_price(mid * (1.0015 if s > 0 else 0.9985), spec.sz_decimals, rounding="up" if s > 0 else "down")
                        intent = OrderIntent(
                            book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                            sz_decimals=spec.sz_decimals, side=s, qty=add_q, limit_px=lim_px,
                            tif="Ioc", reduce_only=False, strategy=f"{self.model.family}_aoc",
                            signal_ts_ms=int(now_ms), seq=self._next_seq(),
                        )
                        res = self.router.submit(intent, best_bid=mid, best_ask=mid, maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee, live_broadcast=self.live_mode)
                        if res.get("state") == "filled":
                            f_px = float(res.get("avg_fill_px") or mid)
                            f_q = float(res.get("filled_qty") or add_q)
                            f_fee = float(res.get("fee_usd") or 0.0)
                            old_q = float(pos["qty"])
                            prev_total = float(detail.get("fees_total_usd") if detail.get("fees_total_usd") is not None else float(pos.get("fee_usd") or 0.0))
                            pos["entry_px"] = (float(pos["entry_px"]) * old_q + f_px * f_q) / (old_q + f_q)
                            pos["qty"] = old_q + f_q
                            pos["fee_usd"] = float(pos.get("fee_usd") or 0.0) + f_fee
                            detail["aoc_added"] = True
                            detail["fees_total_usd"] = round(prev_total + f_fee, 6)
                            pos["detail"] = detail
                            self.fees += f_fee
                            self.cash -= f_fee
                            gross_now += (f_q * f_px) / eq
                            with transaction() as conn:
                                conn.execute("UPDATE hl_positions SET qty=%s, notional_usd=%s, entry_px=%s, fee_usd=%s, detail=%s WHERE id=%s",
                                             (pos["qty"], pos["qty"] * f_px, pos["entry_px"], pos["fee_usd"], json.dumps(detail), pos["id"]))

        # 2. New GO entries (maker-first Alo passive limits, zero martingale, 0.50x half-Kelly risk budget)
        for a, d in decs.items():
            if d["side"] == 0 or a in self.open_pos or a not in ws_mids or a not in self.state.assets:
                continue
            spec = self.state.assets[a]
            st = self.ws.states.get(a)
            if st is None:
                continue
            mid = ws_mids[a]
            side = int(d["side"])
            atr_frac = max(0.004, float(d["atr7"]) / mid)
            room = max(0.0, config.HL_MAX_GROSS_LEV - gross_now)
            if room < 0.03:
                continue
            risk_w = min(config.HL_MAX_ASSET_FRAC, (config.HL_KELLY_FRAC * 0.04 / atr_frac) * float(d["score"]), room)
            rv = check_order_risk(
                asset=a, target_weight=side * risk_w, cur_signed_qty=0.0, entry_px=mid, mark_px=mid,
                liq_px=None, sigma_jump=max(atr_frac, 0.01),
                daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                kill_tier=self.kill.tier, max_asset_frac=config.HL_MAX_ASSET_FRAC,
            )
            if not rv.allowed:
                continue
            qty = format_size(abs(rv.clipped_weight) * eq / mid, spec.sz_decimals)
            if qty <= 0 or qty * mid < 10.0:
                continue
            m = st.metrics(sar_notional_usd=max(1000.0, qty * mid))
            use_alo = bool(self.model.use_maker)
            lim_px = format_price(m["bid"] if side > 0 else m["ask"], spec.sz_decimals, rounding="down" if side > 0 else "up") if use_alo else format_price(mid * (1.0015 if side > 0 else 0.9985), spec.sz_decimals, rounding="up" if side > 0 else "down")
            tif = "Alo" if use_alo else "Ioc"
            intent = OrderIntent(
                book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                sz_decimals=spec.sz_decimals, side=side, qty=qty, limit_px=lim_px,
                tif=tif, reduce_only=False, strategy=f"{self.model.family}:{d['playbook']}",
                signal_ts_ms=int(now_ms), seq=self._next_seq(),
            )
            res = self.router.submit(
                intent, best_bid=m["bid"], best_ask=m["ask"],
                maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                live_broadcast=self.live_mode,
            )
            due_at = now + timedelta(seconds=bar_s * int(self.model.max_hold_bars))
            rules_meta = {
                "playbook": d["playbook"], "entry_reasons": d["entry_reasons"], "strategy": f"{self.model.family}:{d['playbook']}",
                "stop_px": float(d["stop_px"]), "tp1_px": float(d["tp1_px"]), "tp2_px": float(d["tp2_px"]),
                "atr7": float(d["atr7"]), "due_at": due_at, "checklist": d["checklist"],
            }
            if res.get("state") == "acked":
                self._pending_rules_meta[res["cloid"]] = rules_meta
            elif res.get("state") == "filled":
                f_px = float(res.get("avg_fill_px") or mid)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                self.fees += f_fee
                self.cash -= f_fee
                gross_now += (f_qty * f_px) / eq
                detail = {
                    "rules_managed": True, "fees_total_usd": round(f_fee, 6), "trims": [],
                    "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                    "playbook": d["playbook"], "entry_reasons": d["entry_reasons"],
                    "tp1_px": float(d["tp1_px"]), "tp2_px": float(d["tp2_px"]), "tp1_hit": False, "tp2_hit": False,
                    "aoc_added": False, "orig_qty": f_qty, "atr7": float(d["atr7"]), "checklist": d["checklist"],
                }
                with transaction() as conn:
                    row = conn.execute(
                        """INSERT INTO hl_positions (
                            book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                            fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,0,'open',%s,%s,%s,%s,%s) RETURNING id""",
                        (self.book, a, side, f_qty, f_qty * f_px, f_px, f_px, float(d["stop_px"]), float(d["tp2_px"]),
                         f_fee, rules_meta["strategy"], res["cloid"], now, due_at, json.dumps(detail)),
                    ).fetchone()
                    record_markout_fill(
                        conn, cloid=res["cloid"], book=self.book, asset=a, side=side, qty=f_qty, fill_px=f_px,
                        decision_mid=mid, fee_usd=f_fee, modeled_cost_bps=self.state.account.taker_fee * 1e4,
                        strategy=rules_meta["strategy"], fill_ts=now,
                    )
                self.open_pos[a] = {
                    "id": int(row["id"]), "asset": a, "side": side, "qty": f_qty, "entry_px": f_px,
                    "mark_px": f_px, "stop_px": float(d["stop_px"]), "tp_px": float(d["tp2_px"]),
                    "fee_usd": f_fee, "funding_usd": 0.0, "realized_usd": 0.0, "due_at": due_at,
                    "strategy": rules_meta["strategy"], "detail": detail,
                }

    def _on_fly_position_closed(self, asset: str, pos: dict, net_lifetime_usd: float, now: datetime, reason: str) -> None:
        if self.fly_session is None or not self.fly_session.loaded:
            return
        detail = pos.get("detail") if isinstance(pos.get("detail"), dict) else {}
        if not detail.get("fly_managed"):
            return
        orig_not = max(float(detail.get("orig_qty") or pos.get("qty") or 0.0) * float(detail.get("orig_entry_px") or pos.get("entry_px") or 0.0), 1e-9)
        r_net = float(net_lifetime_usd) / orig_not
        try:
            self.fly_session.record_trade_outcome(
                asset=asset, side=int(pos["side"]), channel=str(detail.get("channel") or "squeeze_reclaim_trend"),
                scored_ts=detail.get("scored_ts"), x_sweet=detail.get("x_sweet"), x_bitter=detail.get("x_bitter"),
                x_ctx=detail.get("x_ctx"), r_net=r_net, sl_frac=float(detail.get("sl_frac") or 0.02),
                now=now, teacher_prior=float(detail.get("teacher_prior") or 0.0), exit_reason=reason,
            )
        except Exception as e:
            log.warning("hl_engine[%s] fly dopamine update failed for %s: %s", self.book, asset, e)

    def _evaluate_fly_step(self, now: datetime, ws_mids: dict[str, float], mark_mids: dict[str, float], daily_loss_pct: float) -> None:
        """Run segregated HL Fly (GRN_SWEET=GO / GRN_BITTER=NO-GO + PAM/PPL1 plasticity) on completed bars."""
        assert isinstance(self.model, HLFlyModel) and self.fly_session is not None and self.state is not None and self.ws is not None
        tf = self.model.timeframe
        bar_s = 14400 if tf == "4h" else 86400
        key = int(now.timestamp()) // bar_s
        if self._last_fly_key == key:
            return
        with transaction() as conn:
            panel = load_live_4h_panel(conn, self.model.assets, lookback_days=300 if tf == "1D" else 120, as_of=now)
        if panel.empty:
            return
        cost_floor_bps = 2.0 * (self.state.account.maker_fee + 0.00015) * 1e4 if self.model.use_maker else 2.0 * (self.state.account.taker_fee + 0.0001) * 1e4
        try:
            decs, meta = self.fly_session.evaluate_bar(panel, now, cost_floor_bps=cost_floor_bps)
        except Exception as e:
            log.warning("hl_engine[%s] fly step skipped: %s", self.book, e)
            return
        self._last_fly_key = key
        with transaction() as conn:
            self._persist_cursor(conn)
            _save_ui_json(conn, _state_key("checklists", self.book), {
                "updated_at": now.isoformat(), "timeframe": tf, "bar_ts": meta["bar_ts"],
                "theta_exec": dict(self.model.theta_exec), "bitter_max": dict(self.model.bitter_max),
                "sweet_min": float(self.model.sweet_min), "cost_floor_bps": round(cost_floor_bps, 2),
                "pam_total": round(self.fly_session.pam_total, 4), "ppl1_total": round(self.fly_session.ppl1_total, 4),
                "drift": round(float(self.fly_session.bank.drift()[0]), 5) if self.fly_session.bank else 0.0,
                "alpha": float(self.fly_session.cfg[0]), "learning_frozen": self.fly_session.learning_frozen,
                "items": meta["ui_items"],
            })

        eq = max(self._equity(mark_mids), 1.0)
        gross_now = sum(float(p["qty"]) * (mark_mids.get(a) or float(p["entry_px"])) for a, p in self.open_pos.items()) / eq
        now_ms = now.timestamp() * 1000.0
        # 1. Manage open positions (tighten runner trail, deterministic invalidation exit, winner-only AOC)
        for a, pos in list(self.open_pos.items()):
            d = decs.get(a)
            mid = mark_mids.get(a)
            if not d or not mid:
                continue
            s = int(pos["side"])
            detail = dict(pos.get("detail") or {}) if isinstance(pos.get("detail"), dict) else {}
            if s > 0:
                tr_c = float(d.get("trail_long") or pos["stop_px"])
                if math.isfinite(tr_c) and tr_c < mid and tr_c > float(pos["stop_px"]):
                    pos["stop_px"] = tr_c
                    with transaction() as conn:
                        conn.execute("UPDATE hl_positions SET stop_px=%s WHERE id=%s", (tr_c, pos["id"]))
                ex_r = d.get("long_exit_reasons") or []
            else:
                tr_c = float(d.get("trail_short") or pos["stop_px"])
                if math.isfinite(tr_c) and tr_c > mid and tr_c < float(pos["stop_px"]):
                    pos["stop_px"] = tr_c
                    with transaction() as conn:
                        conn.execute("UPDATE hl_positions SET stop_px=%s WHERE id=%s", (tr_c, pos["id"]))
                ex_r = d.get("short_exit_reasons") or []
            if ex_r:
                self._close_position(a, mid, now, reason=str(ex_r[0]))
                continue
            if self.model.use_aoc and detail.get("tp1_hit") and (not detail.get("aoc_added")) and (s * (mid - float(pos["entry_px"])) > 0) and d.get("aoc_ok"):
                if a in ws_mids and a in self.state.assets:
                    spec = self.state.assets[a]
                    add_q = format_size(min(float(pos["qty"]) * 0.5, float(detail.get("orig_qty") or pos["qty"]) * 0.5), spec.sz_decimals)
                    if add_q > 0 and add_q * mid >= 10.0 and (gross_now + add_q * mid / eq) <= config.HL_MAX_GROSS_LEV:
                        lim_px = format_price(mid * (1.0015 if s > 0 else 0.9985), spec.sz_decimals, rounding="up" if s > 0 else "down")
                        intent = OrderIntent(
                            book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                            sz_decimals=spec.sz_decimals, side=s, qty=add_q, limit_px=lim_px,
                            tif="Ioc", reduce_only=False, strategy=f"{self.model.family}_aoc",
                            signal_ts_ms=int(now_ms), seq=self._next_seq(),
                        )
                        res = self.router.submit(intent, best_bid=mid, best_ask=mid, maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee, live_broadcast=self.live_mode)
                        if res.get("state") == "filled":
                            f_px = float(res.get("avg_fill_px") or mid)
                            f_q = float(res.get("filled_qty") or add_q)
                            f_fee = float(res.get("fee_usd") or 0.0)
                            old_q = float(pos["qty"])
                            prev_total = float(detail.get("fees_total_usd") if detail.get("fees_total_usd") is not None else float(pos.get("fee_usd") or 0.0))
                            pos["entry_px"] = (float(pos["entry_px"]) * old_q + f_px * f_q) / (old_q + f_q)
                            pos["qty"] = old_q + f_q
                            pos["fee_usd"] = float(pos.get("fee_usd") or 0.0) + f_fee
                            detail["aoc_added"] = True
                            detail["fees_total_usd"] = round(prev_total + f_fee, 6)
                            pos["detail"] = detail
                            self.fees += f_fee
                            self.cash -= f_fee
                            gross_now += (f_q * f_px) / eq
                            with transaction() as conn:
                                conn.execute("UPDATE hl_positions SET qty=%s, notional_usd=%s, entry_px=%s, fee_usd=%s, detail=%s WHERE id=%s",
                                             (pos["qty"], pos["qty"] * f_px, pos["entry_px"], pos["fee_usd"], json.dumps(detail), pos["id"]))

        # 2. New Sweet-GO entries (maker-first Alo passive limits, 0.50x half-Kelly scaled over theta_exec)
        for a, d in decs.items():
            if d["side"] == 0 or a in self.open_pos or a not in ws_mids or a not in self.state.assets:
                continue
            spec = self.state.assets[a]
            st = self.ws.states.get(a)
            if st is None:
                continue
            mid = ws_mids[a]
            side = int(d["side"])
            atr_frac = max(0.004, float(d["atr7"]) / mid)
            room = max(0.0, config.HL_MAX_GROSS_LEV - gross_now)
            if room < 0.03:
                continue
            excess = max(0.0, float(d["net_score"]) - float(d["threshold"]))
            conv = min(1.0, max(0.35, 0.35 + excess / 0.20))
            risk_w = min(config.HL_MAX_ASSET_FRAC, (config.HL_KELLY_FRAC * 0.04 / atr_frac) * conv, room)
            rv = check_order_risk(
                asset=a, target_weight=side * risk_w, cur_signed_qty=0.0, entry_px=mid, mark_px=mid,
                liq_px=None, sigma_jump=max(atr_frac, 0.01),
                daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                kill_tier=self.kill.tier, max_asset_frac=config.HL_MAX_ASSET_FRAC,
            )
            if not rv.allowed:
                continue
            qty = format_size(abs(rv.clipped_weight) * eq / mid, spec.sz_decimals)
            if qty <= 0 or qty * mid < 10.0:
                continue
            m = st.metrics(sar_notional_usd=max(1000.0, qty * mid))
            use_alo = bool(self.model.use_maker)
            lim_px = format_price(m["bid"] if side > 0 else m["ask"], spec.sz_decimals, rounding="down" if side > 0 else "up") if use_alo else format_price(mid * (1.0015 if side > 0 else 0.9985), spec.sz_decimals, rounding="up" if side > 0 else "down")
            intent = OrderIntent(
                book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                sz_decimals=spec.sz_decimals, side=side, qty=qty, limit_px=lim_px,
                tif="Alo" if use_alo else "Ioc", reduce_only=False, strategy=f"{self.model.family}:{d['channel']}",
                signal_ts_ms=int(now_ms), seq=self._next_seq(),
            )
            res = self.router.submit(
                intent, best_bid=m["bid"], best_ask=m["ask"],
                maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                live_broadcast=self.live_mode,
            )
            due_at = now + timedelta(seconds=bar_s * int(self.model.max_hold_bars))
            fly_meta = {
                "fly_managed": True, "scored_ts": meta["bar_ts"], "channel": d["channel"],
                "playbook": d["channel"], "entry_reasons": d["entry_reasons"],
                "strategy": f"{self.model.family}:{d['channel']}",
                "stop_px": float(d["stop_px"]), "tp1_px": float(d["tp1_px"]), "tp2_px": float(d["tp2_px"]),
                "atr7": float(d["atr7"]), "sl_frac": float(d["sl_frac"]), "teacher_prior": float(d.get("teacher_prior") or 0.0), "due_at": due_at,
                "sweet_score": float(d["sweet_score"]), "bitter_score": float(d["bitter_score"]),
                "net_score": float(d["net_score"]), "threshold": float(d["threshold"]),
                "x_sweet": np.asarray(d["x_sweet"], dtype=float).tolist(),
                "x_bitter": np.asarray(d["x_bitter"], dtype=float).tolist(),
                "x_ctx": np.asarray(d["x_ctx"], dtype=float).tolist(),
                "checklist": {k: d[k] for k in ("sweet_score", "bitter_score", "net_score", "threshold", "bitter_max", "exp_bps")},
            }
            if res.get("state") == "acked":
                self._pending_rules_meta[res["cloid"]] = fly_meta
            elif res.get("state") == "filled":
                f_px = float(res.get("avg_fill_px") or mid)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                self.fees += f_fee
                self.cash -= f_fee
                gross_now += (f_qty * f_px) / eq
                detail = {
                    "rules_managed": True, "fly_managed": True, "fees_total_usd": round(f_fee, 6), "trims": [],
                    "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                    "playbook": d["channel"], "channel": d["channel"], "scored_ts": meta["bar_ts"],
                    "entry_reasons": d["entry_reasons"], "tp1_px": float(d["tp1_px"]), "tp2_px": float(d["tp2_px"]),
                    "tp1_hit": False, "tp2_hit": False, "aoc_added": False, "orig_qty": f_qty, "orig_entry_px": f_px,
                    "atr7": float(d["atr7"]), "sl_frac": float(d["sl_frac"]), "teacher_prior": float(fly_meta["teacher_prior"]),
                    "sweet_score": fly_meta["sweet_score"], "bitter_score": fly_meta["bitter_score"],
                    "net_score": fly_meta["net_score"], "threshold": fly_meta["threshold"],
                    "x_sweet": fly_meta["x_sweet"], "x_bitter": fly_meta["x_bitter"], "x_ctx": fly_meta["x_ctx"],
                    "checklist": fly_meta["checklist"],
                }
                with transaction() as conn:
                    row = conn.execute(
                        """INSERT INTO hl_positions (
                            book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                            fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,0,'open',%s,%s,%s,%s,%s) RETURNING id""",
                        (self.book, a, side, f_qty, f_qty * f_px, f_px, f_px, float(d["stop_px"]), float(d["tp2_px"]),
                         f_fee, fly_meta["strategy"], res["cloid"], now, due_at, json.dumps(detail)),
                    ).fetchone()
                    record_markout_fill(
                        conn, cloid=res["cloid"], book=self.book, asset=a, side=side, qty=f_qty, fill_px=f_px,
                        decision_mid=mid, fee_usd=f_fee, modeled_cost_bps=self.state.account.taker_fee * 1e4,
                        strategy=fly_meta["strategy"], fill_ts=now,
                    )
                self.open_pos[a] = {
                    "id": int(row["id"]), "asset": a, "side": side, "qty": f_qty, "entry_px": f_px,
                    "mark_px": f_px, "stop_px": float(d["stop_px"]), "tp_px": float(d["tp2_px"]),
                    "fee_usd": f_fee, "funding_usd": 0.0, "realized_usd": 0.0, "due_at": due_at,
                    "strategy": fly_meta["strategy"], "detail": detail,
                }

    def _close_position(self, asset: str, mid: float, now: datetime, *, reason: str) -> None:
        pos = self.open_pos.get(asset)
        if not pos or self.state is None or asset not in self.state.assets:
            return
        spec = self.state.assets[asset]
        side = -int(pos["side"])
        urgent = reason in ("stop", "max_hold", "tier3_flatten", "operator_flatten")
        collars = (0.005, 0.015) if urgent else (0.002, 0.005)
        bid_q, ask_q = self._book_bid_ask(asset, mid)
        for attempt, slip in enumerate(collars):
            pos = self.open_pos.get(asset)
            if not pos:
                return
            rem_q = float(pos["qty"])
            if rem_q <= 1e-12:
                del self.open_pos[asset]
                return
            lim_px = format_price(mid * ((1.0 + slip) if side > 0 else (1.0 - slip)), spec.sz_decimals, rounding="up" if side > 0 else "down")
            intent = OrderIntent(
                book=self.book, run_id=self.run_id, asset=asset, asset_idx=spec.asset_idx,
                sz_decimals=spec.sz_decimals, side=side, qty=rem_q, limit_px=lim_px,
                tif="Ioc", reduce_only=True, strategy=f"close_{reason}",
                signal_ts_ms=int(now.timestamp() * 1000) + attempt, seq=self._next_seq(),
            )
            res = self.router.submit(
                intent, best_bid=bid_q, best_ask=ask_q,
                maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                live_broadcast=self.live_mode,
            )
            if res.get("state") not in ("filled", "partial"):
                continue
            self._mark_sync_handled_cloid(res["cloid"])
            f_qty = float(res.get("filled_qty") or 0.0)
            if f_qty <= 1e-12:
                continue
            ex_px = float(res.get("avg_fill_px") or mid)
            ex_fee = float(res.get("fee_usd") or 0.0)
            if f_qty + 1e-12 < rem_q:
                # Partial IOC fill: decrement position & keep residual open (never close full qty!)
                gross, left_qty, detail = _apply_partial_trim_accounting(pos, f_qty, ex_px, ex_fee, now)
                self.realized += gross
                self.fees += ex_fee
                self.cash += gross - ex_fee
                with transaction() as conn:
                    conn.execute(
                        "UPDATE hl_positions SET qty=%s, notional_usd=%s, mark_px=%s, fee_usd=%s, "
                        "funding_usd=%s, realized_usd=%s, detail=%s WHERE id=%s",
                        (left_qty, left_qty * ex_px, ex_px, pos["fee_usd"], pos["funding_usd"],
                         pos["realized_usd"], json.dumps(detail), pos["id"]),
                    )
                    record_markout_fill(
                        conn, cloid=res["cloid"], book=self.book, asset=asset, side=side,
                        qty=f_qty, fill_px=ex_px, decision_mid=mid, fee_usd=ex_fee,
                        modeled_cost_bps=self.state.account.taker_fee * 1e4, strategy=f"close_{reason}_partial", fill_ts=now,
                    )
                continue
            # Full close of remaining quantity (exact settled fee/funding allocation)
            detail, lifetime_fee, lifetime_fund, fee_alloc_s, fund_alloc_s, trim_fees_s, unsettled_fee, unsettled_fund = _position_alloc_state(pos)
            gross = int(pos["side"]) * rem_q * (ex_px - float(pos["entry_px"]))
            total_fee = lifetime_fee + ex_fee
            prev_real = float(pos.get("realized_usd") or 0.0)
            net_lifetime = prev_real + gross + unsettled_fund - unsettled_fee - ex_fee
            detail["fee_alloc_settled_usd"] = fee_alloc_s + unsettled_fee
            detail["fund_alloc_settled_usd"] = fund_alloc_s + unsettled_fund
            detail["trim_fees_settled_usd"] = trim_fees_s + ex_fee
            detail["fees_total_usd"] = round(total_fee, 6)
            pos["fee_usd"] = total_fee
            pos["funding_usd"] = lifetime_fund
            pos["realized_usd"] = net_lifetime
            pos["detail"] = detail
            self.realized += gross
            self.fees += ex_fee
            self.cash += gross - ex_fee
            with transaction() as conn:
                conn.execute(
                    """UPDATE hl_positions SET status='closed', qty=0, exit_px=%s, mark_px=%s, fee_usd=%s, funding_usd=%s, realized_usd=%s,
                       exit_reason=%s, exit_cloid=%s, closed_at=%s, detail=%s WHERE id=%s""",
                    (ex_px, ex_px, total_fee, lifetime_fund, net_lifetime, reason, res["cloid"], now, json.dumps(detail), pos["id"]),
                )
                record_markout_fill(
                    conn, cloid=res["cloid"], book=self.book, asset=asset, side=side,
                    qty=rem_q, fill_px=ex_px, decision_mid=mid, fee_usd=ex_fee,
                    modeled_cost_bps=self.state.account.taker_fee * 1e4, strategy=f"close_{reason}", fill_ts=now,
                )
            self._on_fly_position_closed(asset, pos, float(net_lifetime), now, reason)
            del self.open_pos[asset]
            return
        if asset in self.open_pos:
            msg = f"hl_engine[{self.book}] close_position FAILED after collar escalation for {asset} (reason={reason}, rem_qty={self.open_pos[asset]['qty']})"
            log.critical(msg)
            record_event("error", "hl_engine", msg, {"book": self.book, "asset": asset, "reason": reason})

    def flatten_all(self, mids: dict[str, float], *, reason: str = "tier3_flatten") -> int:
        self.router.cancel_all_resting(live_broadcast=self.live_mode)
        n = 0
        now = datetime.now(timezone.utc)
        for a in list(self.open_pos):
            mid = mids.get(a) or float(self.open_pos[a].get("mark_px") or self.open_pos[a]["entry_px"])
            self._close_position(a, mid, now, reason=reason)
            if a not in self.open_pos:
                n += 1
        return n

    def _equity(self, mids: dict[str, float]) -> float:
        unrl = 0.0
        for a, pos in self.open_pos.items():
            mark = mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            unrl += int(pos["side"]) * float(pos["qty"]) * (mark - float(pos["entry_px"]))
        return self.cash + unrl

    def _snapshot_equity(self, now: datetime, mids: dict[str, float]) -> None:
        unrl = 0.0
        gross = 0.0
        for a, pos in self.open_pos.items():
            mark = mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            unrl += int(pos["side"]) * float(pos["qty"]) * (mark - float(pos["entry_px"]))
            gross += abs(float(pos["qty"]) * mark)
        eq = self.cash + unrl
        g_lev = gross / max(eq, 1.0)
        with transaction() as conn:
            conn.execute(
                """INSERT INTO hl_equity (
                    book, ts, equity_usd, cash_usd, unrealized_usd, realized_usd, fee_usd, funding_usd,
                    gross_leverage, net_beta, cvar_99_usd, n_open, kill_tier, quota_util
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (book, ts) DO UPDATE SET
                    equity_usd=EXCLUDED.equity_usd, cash_usd=EXCLUDED.cash_usd, unrealized_usd=EXCLUDED.unrealized_usd,
                    realized_usd=EXCLUDED.realized_usd, fee_usd=EXCLUDED.fee_usd, funding_usd=EXCLUDED.funding_usd,
                    gross_leverage=EXCLUDED.gross_leverage, net_beta=EXCLUDED.net_beta, cvar_99_usd=EXCLUDED.cvar_99_usd,
                    n_open=EXCLUDED.n_open, kill_tier=EXCLUDED.kill_tier, quota_util=EXCLUDED.quota_util""",
                (self.book, now.replace(second=0, microsecond=0), eq, self.cash, unrl, self.realized, self.fees, self.funding,
                 g_lev, float(self._last_net_beta), float(self._last_cvar_99_usd), len(self.open_pos), self.kill.tier, self.quota.utilization()),
            )

    def _status_payload(self, now: datetime, mids: dict[str, float]) -> dict:
        mark_mids = self._resolve_mark_mids(mids)
        ws_ok, ws_why = self.ws.healthy(now.timestamp() * 1000.0) if self.ws else (False, "initializing")
        fam = None
        if isinstance(self.model, HLV3EnsembleModel):
            fam = self.model.family
        elif isinstance(self.model, HLV2RulesModel):
            fam = self.model.family
        elif isinstance(self.model, HLFlyModel):
            fam = self.model.family
        elif isinstance(self.model, HLV2IntradayModel):
            fam = self.model.family
        elif self.model is not None:
            fam = "hl_v2_combo"
        return {
            "version": HL_VERSION,
            "book": self.book,
            "track": self.track,
            "live_mode": self.live_mode,
            "model_id": self.model_id,
            "model_family": fam,
            "model_state": (
                ("deployable" if getattr(self.model, "deployable", False) else "shadow (unverified gates)")
                if self.model is not None else "no deployable model (fail-closed)"
            ),
            "kelly_frac": round(float(config.HL_KELLY_FRAC), 3),
            "ws_ok": ws_ok,
            "ws_status": ws_why,
            "cex_connected": dict(self.ws.connected_cex) if self.ws else {},
            "n_assets": len(self.ws.states) if self.ws else 0,
            "n_open": len(self.open_pos),
            "equity_usd": round(self._equity(mark_mids), 2),
            "kill_tier": self.kill.tier,
            "kill_reason": self.kill.reason,
            "quota_util": round(self.quota.utilization(), 3),
            "schedule_cancel": bool(self.state.schedule_cancel_supported) if self.state else False,
            "schedule_cancel_reason": self.state.schedule_cancel_reason if self.state else "",
            "adaptive_alloc": (
                dict(self.model.last_alloc_snapshot)
                if isinstance(self.model, HLV3EnsembleModel) and getattr(self.model, "last_alloc_snapshot", None)
                else (dict(self.model.last_snapshot) if isinstance(self.model, (HLV2IntradayModel, HLV2RulesModel)) and getattr(self.model, "last_snapshot", None) else (dict(self.fly_session.last_snapshot) if isinstance(self.model, HLFlyModel) and self.fly_session and self.fly_session.last_snapshot else None))
            ),
            "updated_at": now.isoformat(),
        }

    def _publish_status(self, now: datetime, mids: dict[str, float], *, key: str = STATUS_KEY) -> dict:
        payload = self._status_payload(now, mids)
        with transaction() as conn:
            _save_ui_json(conn, key, payload)
        return payload


def _poll_flatten_request(swing: HyperliquidV2Engine, intraday: HyperliquidV2Engine, mids: dict[str, float]) -> int:
    """Honor operator flatten requests written to ``ui_settings[FLATTEN_REQUEST_KEY]`` without racing ``hl_engine``."""
    with transaction() as conn:
        req = _load_ui_json(conn, FLATTEN_REQUEST_KEY)
    if not req or req.get("status") not in (None, "pending"):
        return 0
    target_book = str(req.get("book") or "all")
    reason = str(req.get("reason") or "operator_flatten")
    closed = 0
    mark_sw = swing._resolve_mark_mids(mids)
    mark_in = intraday._resolve_mark_mids(mids)
    if target_book in ("all", swing.book):
        closed += swing.flatten_all(mark_sw, reason=reason)
    if target_book in ("all", intraday.book):
        closed += intraday.flatten_all(mark_in, reason=reason)
    with transaction() as conn:
        _save_ui_json(conn, FLATTEN_REQUEST_KEY, {
            **req, "status": "done", "n_closed": closed,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        })
    log.info("hl_engine processed flatten request book=%s closed=%d reason=%s", target_book, closed, reason)
    return closed


def main(stop_event: threading.Event | None = None) -> None:
    setup("hl_engine")
    lock_conn = connect(autocommit=True)
    if not lock_conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (HL_ENGINE_LOCK_KEY,)).fetchone()["ok"]:
        lock_conn.close()
        raise RuntimeError("another hl_engine holds the advisory lock")

    # Primary book: live_hl_v2 (default-deny) or shadow_hl_v2 (4h swing ensemble)
    swing = HyperliquidV2Engine(track="swing")
    swing.reload_model()
    # Secondary shadow book: shadow_hl_intraday (TradingView + TMS deterministic Go/No-Go)
    intraday = HyperliquidV2Engine(book=INTRADAY_SHADOW_BOOK, track="intraday")
    intraday.reload_model()
    # Segregated Fly shadow book: shadow_hl_fly (real FlyWire GRN_SWEET/GRN_BITTER + DAN_PAM/DAN_PPL1)
    fly_eng = HyperliquidV2Engine(book=FLY_SHADOW_BOOK, track="fly")
    fly_eng.reload_model()

    with transaction() as conn:
        conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (rails.HYPERLIQUID_CIRCUIT,))
        swing.restore(conn)
        intraday.restore(conn)
        fly_eng.restore(conn)

    # Share ONE WS multiplexer, VenueState, Parquet recorder, and hl_bars writer across all three books!
    intraday._owns_bars = False
    fly_eng._owns_bars = False

    def _dispatch_trade(t) -> None:
        swing._on_trade(t)
        intraday._on_trade(t)
        fly_eng._on_trade(t)

    wait_ev = stop_event or threading.Event()
    extra_init = sorted(set(intraday.required_ws_assets() + fly_eng.required_ws_assets()))
    for attempt in range(5):
        try:
            swing._sync_and_start_ws(extra_assets=extra_init, on_trade_cb=_dispatch_trade)
            break
        except (httpx.HTTPError, ValueError, RuntimeError) as e:
            if attempt >= 4 or wait_ev.is_set():
                raise
            delay = min(30.0, 3.0 * (2 ** attempt))
            log.warning("hl_engine startup venue sync failed (attempt %d/5): %s; retrying in %.0fs", attempt + 1, e, delay)
            if wait_ev.wait(delay):
                lock_conn.close()
                return
    intraday.state = swing.state
    intraday.ws = swing.ws
    intraday._ws_started_at = swing._ws_started_at
    fly_eng.state = swing.state
    fly_eng.ws = swing.ws
    fly_eng._ws_started_at = swing._ws_started_at
    swing._last_bar_flush = time.monotonic() - (BAR_FLUSH_S - 15.0)
    if not (swing.state and swing.state.schedule_cancel_supported):
        swing.watchdog.start()
    record_event("info", "hl_engine", f"hl_engine started ({swing.book} + {intraday.book} + {fly_eng.book})", {
        "version": HL_VERSION, "live_mode": swing.live_mode,
        "swing_model_id": swing.model_id, "intraday_model_id": intraday.model_id, "fly_boot_id": fly_eng.model_id,
        "kelly_frac": config.HL_KELLY_FRAC,
        "schedule_cancel": swing.state.schedule_cancel_supported if swing.state else False,
    })
    mids: dict[str, float] = {}
    try:
        while not (stop_event is not None and stop_event.is_set()):
            try:
                now = datetime.now(timezone.utc)
                swing.watchdog.heartbeat()
                _poll_flatten_request(swing, intraday, mids)
                t_m = time.monotonic()
                if t_m - swing._last_model >= MODEL_RELOAD_S:
                    swing.reload_model()
                    intraday.reload_model()
                    fly_eng.reload_model()
                    if swing.ws is not None:
                        swing.ws.sync_assets(
                            swing.required_ws_assets(sorted(set(intraday.required_ws_assets() + fly_eng.required_ws_assets()))),
                            hl_coin_map=swing.state.hl_coin_map if swing.state else None,
                        )
                    swing._last_model = t_m
                if t_m - swing._last_uni >= UNIVERSE_REFRESH_S:
                    new_state = None
                    try:
                        new_state = sync_venue_state(fetch_l2=True)
                    except (httpx.HTTPError, ValueError, RuntimeError) as e:
                        log.warning("hl_engine universe sync transient error (keeping cached state): %s", e)
                    if new_state is not None:
                        swing.state = new_state
                        intraday.state = new_state
                        fly_eng.state = new_state
                        with transaction() as conn:
                            persist_universe(conn, new_state)
                        if swing.ws is not None:
                            swing.ws.sync_assets(
                                swing.required_ws_assets(sorted(set(intraday.required_ws_assets() + fly_eng.required_ws_assets()))),
                                hl_coin_map=new_state.hl_coin_map,
                            )
                    swing._last_uni = t_m
                if swing.live_mode and swing.state and swing.state.schedule_cancel_supported and (t_m - swing._last_sc_hb) >= SCHEDULE_CANCEL_INTERVAL_S:
                    swing.router.schedule_cancel(lead_s=SCHEDULE_CANCEL_INTERVAL_S + 300.0)
                    swing._last_sc_hb = t_m
                if t_m - swing._last_bar_flush >= BAR_FLUSH_S:
                    mids = swing._flush_bars(now)
                    swing._portfolio_step(now, mids)
                    intraday._portfolio_step(now, mids)
                    fly_eng._portfolio_step(now, mids)
                    sw_st = swing._publish_status(now, mids, key=STATUS_KEY)
                    intraday._publish_status(now, mids, key=_state_key("status", intraday.book))
                    fly_eng._publish_status(now, mids, key=_state_key("status", fly_eng.book))
                    with transaction() as conn:
                        _save_ui_json(conn, _state_key("status", swing.book), sw_st)
                    swing._last_bar_flush = t_m
                if swing.live_mode and swing.state and (t_m - swing._last_recon) >= RECONCILE_INTERVAL_S:
                    swing._sync_live_funding()
                    rec = reconcile_live_account(swing.state, book=swing.book, fetch_fresh=True)
                    swing._last_recon_ok = bool(rec.get("ok"))
                    ev = swing.kill.evaluate(reconcile_ok=swing._last_recon_ok)
                    if ev:
                        with transaction() as conn:
                            for det, tier, met, thr, msg in ev:
                                persist_drift_event(conn, swing.book, det, tier, met, thr, msg)
                    swing._last_recon = t_m
            except Exception as e:
                log.exception("hl_engine loop error: %s", e)
            (stop_event or threading.Event()).wait(STEP_S)
    finally:
        try:
            swing.watchdog.stop()
            swing.router.cancel_all_resting(live_broadcast=swing.live_mode)
            intraday.router.cancel_all_resting(live_broadcast=False)
            fly_eng.router.cancel_all_resting(live_broadcast=False)
            if fly_eng.fly_session is not None:
                fly_eng.fly_session.write_state()
            if swing.ws:
                swing.ws.stop()
            swing.recorder.flush()
        finally:
            lock_conn.close()
