"""Isolated Hyperliquid v2.1 execution worker (``hl_engine``) hosting swing, deterministic rules, and HL Fly books.

Runs inside its own supervisor thread (zero latency impact on live memecoin trading) sharing ONE WS multiplexer:
  - Primary book: ``live_hl_v2`` (default-deny behind ``HL_LIVE_ENABLED`` + ``deployable=True``) or ``shadow_hl_v2``
    (4h ``adapt_full3s_kelly`` swing/RV ensemble with horizon-matched half-Kelly sizing).
  - Secondary shadow book: ``shadow_hl_intraday`` (TradingView + TMS deterministic Go/No-Go ``tv_tms_rules_kelly``).
  - Segregated Fly shadow book: ``shadow_hl_fly`` (FlyWire GRN_SWEET/GRN_BITTER + DAN_PAM/DAN_PPL1).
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

import hashlib
import json
import logging
import math
import os
import secrets
import threading
import time
from collections import deque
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
from .rules_engine import BE_FEE_BUFFER, HLV2RulesModel, load_latest_rules, resample_panel_ohlcv
from .monitor import TieredKillSwitch, maybe_auto_resume_ws_pause, persist_drift_event, record_markout_fill, update_due_markouts
from .reconciler import reconcile_live_account
from .recorder import DailyParquetRecorder, load_live_4h_panel, load_live_intraday_panel, resample_asset_frame
from .risk import blended_covariance, check_order_risk, clip_weight_with_beta, fractional_kelly_weights, portfolio_risk_metrics
from .router import LocalCancelWatchdog, OrderIntent, OrderRouter
from .validation import solve_cvar99_weight
from .venue import (
    MIN_NOTIONAL_USD,
    QuotaTracker,
    VenueState,
    add_size,
    format_price,
    format_size,
    format_size_decimal,
    persist_universe,
    sub_size,
    sub_size_decimal,
    sync_venue_state,
)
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
SCHEDULE_CANCEL_REFRESH_S = 60.0
SCHEDULE_CANCEL_INTERVAL_S = SCHEDULE_CANCEL_REFRESH_S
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


def _apply_partial_trim_accounting(
    pos: dict,
    f_qty: float,
    ex_px: float,
    ex_fee: float,
    now: datetime,
    *,
    sz_decimals: int | None = None,
) -> tuple[float, float, dict]:
    """Allocate remaining unsettled fee/funding pro-rata on partial trim while preserving cumulative lifetime totals.

    Uses exact ``Decimal`` subtraction via ``sub_size()`` so IEEE-754 float drift (e.g. ``0.3 - 0.1 = 0.19999999999999998``)
    never strands a residual lot.
    """
    detail, lifetime_fee, lifetime_fund, fee_alloc_s, fund_alloc_s, trim_fees_s, unsettled_fee, unsettled_fund = _position_alloc_state(pos)
    old_q = max(float(pos["qty"]), 1e-12)
    trim_frac = min(1.0, max(0.0, float(f_qty) / old_q))
    prev_real = float(pos.get("realized_usd") or 0.0)
    fee_alloc = unsettled_fee * trim_frac
    fund_alloc = unsettled_fund * trim_frac
    gross = int(pos["side"]) * float(f_qty) * (float(ex_px) - float(pos["entry_px"]))
    trim_net = gross + fund_alloc - fee_alloc - float(ex_fee)
    rem_qty = sub_size(old_q, float(f_qty), sz_decimals=sz_decimals)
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


def _parse_fill_side(raw_side) -> int:
    if isinstance(raw_side, (int, float)) and not isinstance(raw_side, bool):
        return 1 if float(raw_side) > 0 else -1
    s = str(raw_side or "").strip().upper()
    if s in ("B", "BUY", "LONG", "+1", "1"):
        return 1
    if s in ("A", "S", "SELL", "SHORT", "-1"):
        return -1
    raise ValueError(f"unrecognized fill side: {raw_side!r}")


def _parse_fill_ts(raw_ts) -> datetime:
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo is not None else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, (int, float)) and math.isfinite(float(raw_ts)):
        v = float(raw_ts)
        # Heuristic: >= 1e11 is epoch milliseconds; otherwise epoch seconds
        sec = v / 1000.0 if v >= 1e11 else v
        return datetime.fromtimestamp(sec, tz=timezone.utc)
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _advisory_lock_key_64(tag: str) -> int:
    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="big", signed=True)
    return val


def _canonical_funding_key(book: str, t_ms: int, coin: str, usdc: float, raw_hash: str | None = None) -> str:
    """Canonical deterministic funding dedup key shared identically by WS ``userFundings`` and REST ``userFunding``.

    Ignores empty or all-zero hashes (Hyperliquid REST returns ``0x000...000`` on every record while WS omits
    ``hash``), preventing both WS/REST double-counting and all-zero PK collisions across coins/hours.
    """
    _ = raw_hash
    return f"{book}|{int(t_ms)}|{str(coin).upper()}|{float(usdc):.8f}"


def _cex_or_oracle_div_bps(mid: float, st, now_ms: float) -> float:
    """Return HL mid vs CEX median divergence (bps), falling back to HL oracle when all CEX feeds are absent."""
    cex_mid, _lag, n_cex = st.cex_median_mid(now_ms, stale_ms=config.HL_STALE_MS)
    if n_cex > 0 and math.isfinite(cex_mid) and cex_mid > 0:
        return (mid - cex_mid) / cex_mid * 1e4
    oracle_px = getattr(st, "oracle_px", float("nan"))
    if math.isfinite(oracle_px) and oracle_px > 0:
        return (mid - oracle_px) / oracle_px * 1e4
    return 0.0


def _reanchor_sl_tp(
    side: int,
    fill_px: float,
    atr7: float,
    raw_stop_px: float,
    *,
    raw_ref_px: float | None = None,
    sl_frac: float | None = None,
) -> tuple[float, float, float]:
    """Re-anchor ATR-7 stop-loss and stepped TP1/TP2 levels strictly to actual ``fill_px``."""
    a7 = float(atr7) if (math.isfinite(atr7) and atr7 > 0) else (fill_px * 0.01)
    if sl_frac is not None and math.isfinite(sl_frac) and sl_frac > 0:
        sl_dist = min(2.0 * a7, max(1.5 * a7, float(sl_frac) * fill_px))
    elif raw_ref_px is not None and math.isfinite(raw_ref_px) and raw_ref_px > 0 and math.isfinite(raw_stop_px):
        sl_dist = min(2.0 * a7, max(1.5 * a7, abs(float(raw_ref_px) - float(raw_stop_px))))
    else:
        sl_dist = 1.5 * a7
    if int(side) > 0:
        return fill_px - sl_dist, fill_px + 1.0 * a7, fill_px + 2.0 * a7
    return fill_px + sl_dist, fill_px - 1.0 * a7, fill_px - 2.0 * a7


def _panel_cov_and_betas(
    panel: pd.DataFrame,
    assets: list[str],
    timeframe: str,
) -> tuple[list[str], np.ndarray, np.ndarray, float]:
    """Compute causal blended covariance and BTC rolling betas from ``panel`` matching ``timeframe``."""
    bars_per_day = 96.0 if timeframe == "15min" else (6.0 if timeframe == "4h" else 1.0)
    try:
        if timeframe == "4h":
            work = panel.copy()
            work["ts"] = pd.to_datetime(work["ts"], utc=True)
            work["asset"] = work["asset"].astype(str).str.upper()
            close = work.pivot_table(index="ts", columns="asset", values="close", aggfunc="last").sort_index()
        else:
            close = resample_panel_ohlcv(panel, timeframe)["close"]
        cols = [a.upper() for a in assets if a.upper() in close.columns]
        if not cols:
            cols = list(close.columns)
        rets = close[cols].pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all").tail(180)
        if len(rets) >= 12 and len(cols) >= 1:
            r_mat = np.nan_to_num(rets.to_numpy(dtype=np.float64), nan=0.0)
            ref_idx = cols.index("BTC") if "BTC" in cols else 0
            return cols, blended_covariance(r_mat), compute_rolling_betas(r_mat, ref_idx), bars_per_day
    except Exception as e:
        log.debug("hl_engine _panel_cov_and_betas fallback (%s): %s", timeframe, e)
    cols = [a.upper() for a in assets] or ["BTC"]
    return cols, np.eye(len(cols), dtype=np.float64) * 1e-4, np.ones(len(cols), dtype=np.float64), bars_per_day


def _trip_hl_kill_switch(conn, *, reason: str, wealth: float, peak: float, book: str) -> bool:
    """Persistently trip ``circuit_state.kill_switch`` on Circuit 5 (Hyperliquid) on Tier-3 drawdown."""
    cid = rails.HYPERLIQUID_CIRCUIT
    conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (cid,))
    row = conn.execute(
        "SELECT kill_switch FROM circuit_state WHERE id = %s FOR UPDATE",
        (cid,),
    ).fetchone()
    if row and row["kill_switch"]:
        return False
    kill_reason = f"wealth {float(wealth):.4f} USD ({reason})"
    conn.execute(
        "UPDATE circuit_state SET kill_switch = true, kill_kind = 'drawdown', kill_reason = %s, "
        "peak_wealth = %s, entries_paused = true, updated_at = now() WHERE id = %s",
        (kill_reason, float(peak), cid),
    )
    conn.execute(
        "INSERT INTO circuit_events (kind, detail) VALUES ('kill_switch', %s)",
        (json.dumps({"circuit": cid, "book": book, "wealth": float(wealth), "peak": float(peak), "reason": reason, "kill_kind": "drawdown"}, default=str),),
    )
    record_event("error", "rails", f"Hyperliquid Tier-3 kill switch tripped: {reason}", {
        "circuit": cid, "book": book, "wealth": float(wealth), "peak": float(peak),
    })
    return True


def apply_fill_tx(
    conn,
    fill: dict,
    *,
    book: str | None = None,
    sz_decimals: int | None = None,
    stop_px: float | None = None,
    tp_px: float | None = None,
    due_at: datetime | None = None,
    strategy: str | None = None,
    detail_extra: dict | None = None,
    decision_mid: float | None = None,
    modeled_cost_bps: float | None = None,
    close_reason: str | None = None,
    move_sl_be: bool = False,
    move_sl_to: float | None = None,
    mark_tp1: bool = False,
    mark_tp2: bool = False,
    mark_aoc: bool = False,
    track: str = "swing",
) -> dict:
    """Single canonical ``tid``-idempotent fill ingestion helper executed strictly inside caller's DB transaction.

    Uses ``INSERT INTO hl_fills(tid, ...) ON CONFLICT (tid) DO NOTHING RETURNING tid`` plus transaction-scoped
    advisory locking & cross-source ``cloid`` reconciliation so WS ``userFills``, HTTP ``submit()`` fill responses,
    shadow fills, and REST ``_drain_live_fills()`` recovery can NEVER double-account a fill or drop a recovered fill.
    """
    eff_book = str(book or fill.get("book") or "").strip()
    if not eff_book:
        raise ValueError("apply_fill_tx requires non-empty book")

    asset = str(fill.get("asset") or fill.get("coin") or "").strip().upper()
    if not asset:
        raise ValueError("apply_fill_tx requires non-empty asset/coin")

    side = _parse_fill_side(fill.get("side"))
    raw_qty = fill.get("qty")
    if raw_qty is None:
        raw_qty = fill.get("filled_qty")
    if raw_qty is None:
        raw_qty = fill.get("sz")
    qty = abs(float(raw_qty or 0.0))

    raw_px = fill.get("px")
    if raw_px is None:
        raw_px = fill.get("fill_px")
    if raw_px is None:
        raw_px = fill.get("avg_fill_px")
    px = float(raw_px or 0.0)

    if not (math.isfinite(qty) and qty > 0.0 and math.isfinite(px) and px > 0.0):
        return {"applied": False, "duplicate": False, "reason": "invalid_qty_or_px"}

    raw_fee = fill.get("fee_usd")
    if raw_fee is None:
        raw_fee = fill.get("fee")
    fee_usd = abs(float(raw_fee or 0.0))
    if not math.isfinite(fee_usd):
        fee_usd = 0.0

    raw_cpnl = fill.get("closed_pnl")
    if raw_cpnl is None:
        raw_cpnl = fill.get("closedPnl")
    closed_pnl: float | None = None
    if raw_cpnl is not None:
        try:
            fv = float(raw_cpnl)
            if math.isfinite(fv):
                closed_pnl = fv
        except (TypeError, ValueError):
            closed_pnl = None

    cloid_raw = fill.get("cloid")
    cloid = str(cloid_raw).strip().lower() if cloid_raw else None
    if cloid == "":
        cloid = None

    oid_raw = fill.get("oid")
    oid: int | None = None
    if oid_raw is not None and str(oid_raw).strip() != "":
        try:
            oid = int(oid_raw)
        except (TypeError, ValueError):
            oid = None

    fill_ts = _parse_fill_ts(fill.get("fill_ts") if fill.get("fill_ts") is not None else fill.get("time"))
    source = str(fill.get("source") or "unknown").strip() or "unknown"

    tid_raw = fill.get("tid")
    if tid_raw is None:
        tid_raw = fill.get("fill_id")
    tid = str(tid_raw).strip() if tid_raw is not None else ""
    raw_exchange_tid: str | None = None
    if source == "http_submit" and cloid:
        # Always key order-level http_submit fills under synthetic http:{cloid} so exchange WS/REST partial fills
        # with real exchange tids reconcile cleanly via ws_fill_reconciled without losing subsequent partials.
        if tid and tid != f"http:{cloid}":
            raw_exchange_tid = tid
        tid = f"http:{cloid}"
    elif not tid:
        if cloid:
            tid = f"{source}:{cloid}:{oid or 0}:{int(fill_ts.timestamp() * 1000)}:{qty:.10g}:{px:.10g}"
        else:
            raise ValueError("apply_fill_tx requires tid (or cloid) for idempotency")

    # Serialize concurrent WS / HTTP / REST-recovery transactions for the same (book, cloid) and (book, asset)
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (_advisory_lock_key_64(f"hl_fill_asset|{eff_book}|{asset}"),))
    if cloid:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_advisory_lock_key_64(f"hl_fill_cloid|{eff_book}|{cloid}"),))

    def _row_exchange_qty(row_rec: dict) -> float:
        r_raw = row_rec.get("raw")
        if isinstance(r_raw, str):
            try:
                r_raw = json.loads(r_raw)
            except Exception:
                r_raw = {}
        if isinstance(r_raw, dict) and r_raw.get("exchange_qty") is not None:
            try:
                return abs(float(r_raw["exchange_qty"]))
            except (TypeError, ValueError):
                pass
        return abs(float(row_rec.get("qty") or 0.0))

    # Cross-source cloid reconciliation: prevents WS-vs-HTTP double-accounting even when HTTP lacks exchange tid
    apply_qty = qty
    apply_fee = fee_usd
    if cloid:
        existing = conn.execute(
            "SELECT tid, qty, source, raw FROM hl_fills WHERE book = %s AND cloid = %s",
            (eff_book, cloid),
        ).fetchall()
        if existing:
            if any(str(r["tid"]) == tid for r in existing):
                return {"applied": False, "duplicate": True, "tid": tid, "reason": "duplicate_tid"}
            if source == "http_submit":
                prior_non_http = sum(_row_exchange_qty(r) for r in existing if str(r["source"]) != "http_submit")
                rem_for_http = sub_size(qty, prior_non_http, sz_decimals=sz_decimals)
                if rem_for_http <= 1e-12:
                    return {
                        "applied": False, "duplicate": True, "tid": tid,
                        "reason": "already_applied_by_ws_or_recovery",
                    }
                if prior_non_http > 0.0:
                    ratio = rem_for_http / max(qty, 1e-12)
                    apply_qty = rem_for_http
                    apply_fee = fee_usd * ratio
            else:
                http_rows = [r for r in existing if str(r["source"]) == "http_submit"]
                if http_rows:
                    http_total = 0.0
                    for hr in http_rows:
                        r_raw = hr.get("raw")
                        if isinstance(r_raw, str):
                            try:
                                r_raw = json.loads(r_raw)
                            except Exception:
                                r_raw = {}
                        ht = (r_raw or {}).get("http_total_qty") if isinstance(r_raw, dict) else None
                        http_total = max(http_total, float(ht) if ht is not None else float(hr["qty"] or 0.0))
                    prior_exchange_qty = sum(
                        _row_exchange_qty(r) for r in existing if str(r["source"]) != "http_submit"
                    )
                    if prior_exchange_qty + qty <= http_total + 1e-9:
                        # Record exchange tid in hl_fills as reconciled so REST recovery never replays it,
                        # without double-mutating hl_positions or cash/fees/realized.
                        raw_rec = dict(fill)
                        raw_rec["reconciled_against_http"] = True
                        raw_rec["exchange_qty"] = float(qty)
                        conn.execute(
                            """INSERT INTO hl_fills (
                                tid, book, cloid, oid, asset, side, qty, px, fee_usd, closed_pnl, fill_ts, source, raw
                            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                            ON CONFLICT (tid) DO NOTHING""",
                            (
                                tid, eff_book, cloid, oid, asset, int(side), float(qty), float(px),
                                float(fee_usd), closed_pnl, fill_ts, f"{source}_reconciled",
                                json.dumps(raw_rec, default=str),
                            ),
                        )
                        return {
                            "applied": False, "duplicate": True, "tid": tid,
                            "reason": "covered_by_http_submit",
                        }
                    # Exchange fills exceeded HTTP's partial snapshot -> apply strictly the unapplied delta
                    already_applied = max(http_total, prior_exchange_qty)
                    excess = sub_size(prior_exchange_qty + qty, already_applied, sz_decimals=sz_decimals)
                    if excess <= 1e-12:
                        return {"applied": False, "duplicate": True, "tid": tid, "reason": "covered_by_http_submit"}
                    ratio = excess / max(qty, 1e-12)
                    apply_qty = excess
                    apply_fee = fee_usd * ratio

    raw_payload = dict(fill)
    if source == "http_submit":
        raw_payload["http_total_qty"] = float(qty)
        if raw_exchange_tid is not None:
            raw_payload["exchange_tid"] = raw_exchange_tid
    else:
        raw_payload["exchange_qty"] = float(qty)

    ins = conn.execute(
        """INSERT INTO hl_fills (
            tid, book, cloid, oid, asset, side, qty, px, fee_usd, closed_pnl, fill_ts, source, raw
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (tid) DO NOTHING RETURNING tid""",
        (
            tid, eff_book, cloid, oid, asset, int(side), float(apply_qty), float(px),
            float(apply_fee), closed_pnl, fill_ts, source, json.dumps(raw_payload, default=str),
        ),
    ).fetchone()
    if ins is None:
        return {"applied": False, "duplicate": True, "tid": tid, "reason": "duplicate_tid"}

    # Atomically synchronize hl_order_intents from actual fill ingestion (never premature state='filled' with filled_qty=0)
    if cloid:
        intent_upd = conn.execute(
            "SELECT qty, state FROM hl_order_intents WHERE cloid = %s FOR UPDATE",
            (cloid,),
        ).fetchone()
        if intent_upd is not None:
            agg = conn.execute(
                """SELECT COALESCE(sum(qty), 0) AS q,
                          COALESCE(sum(qty * px), 0) AS ntl,
                          COALESCE(sum(fee_usd), 0) AS f
                   FROM hl_fills
                   WHERE book = %s AND cloid = %s AND source NOT LIKE '%%_reconciled'""",
                (eff_book, cloid),
            ).fetchone()
            tot_q = float(agg["q"] or 0.0)
            tot_ntl = float(agg["ntl"] or 0.0)
            tot_f = float(agg["f"] or 0.0)
            if tot_q > 1e-12:
                vwap_px = tot_ntl / tot_q
                req_q = float(intent_upd["qty"] or 0.0)
                cur_st = str(intent_upd["state"] or "")
                new_st = cur_st if cur_st in ("cancelled", "rejected", "expired") else (
                    "filled" if (req_q > 0 and tot_q + 1e-12 >= req_q) else "partial"
                )
                conn.execute(
                    """UPDATE hl_order_intents
                       SET state = %s, filled_qty = %s, avg_fill_px = %s, fee_usd = %s,
                           oid = COALESCE(%s, oid), acked_at = COALESCE(acked_at, %s), updated_at = now()
                       WHERE cloid = %s""",
                    (new_st, tot_q, vwap_px, tot_f, oid, fill_ts, cloid),
                )

    # Infer reduce_only & strategy from hl_order_intents when not explicitly supplied
    intent_row = None
    if cloid and ("reduce_only" not in fill or not strategy):
        intent_row = conn.execute(
            "SELECT reduce_only, strategy FROM hl_order_intents WHERE cloid = %s",
            (cloid,),
        ).fetchone()
    if "reduce_only" in fill and fill["reduce_only"] is not None:
        reduce_only = bool(fill["reduce_only"])
    elif intent_row is not None:
        reduce_only = bool(intent_row["reduce_only"])
    else:
        reduce_only = str(fill.get("dir") or "").lower().startswith("close")
    eff_strategy = str(
        strategy or fill.get("strategy") or (intent_row["strategy"] if intent_row else None) or fill.get("dir") or "fill"
    )
    eff_close_reason = str(close_reason or eff_strategy or "fill_close")

    pos_row = conn.execute(
        "SELECT * FROM hl_positions WHERE book = %s AND asset = %s AND status = 'open' "
        "ORDER BY opened_at DESC, id DESC LIMIT 1 FOR UPDATE",
        (eff_book, asset),
    ).fetchone()
    pos: dict | None = None
    if pos_row is not None:
        pos = dict(pos_row)
        pos["detail"] = _parse_pos_detail(pos)

    fee_delta = float(apply_fee)
    realized_delta = 0.0
    cash_delta = -float(apply_fee)
    closed = False
    closed_pos: dict | None = None
    net_lifetime_usd: float | None = None
    updated_pos: dict | None = pos
    rem_qty = 0.0

    if pos is not None and (reduce_only or int(pos["side"]) == -int(side)):
        old_q = float(pos["qty"])
        close_q = min(old_q, float(apply_qty))
        left_q = sub_size(old_q, close_q, sz_decimals=sz_decimals)
        overflow_q = sub_size(float(apply_qty), close_q, sz_decimals=sz_decimals) if (not reduce_only) else 0.0
        close_fee = float(apply_fee) * (close_q / max(float(apply_qty), 1e-12)) if overflow_q > 1e-12 else float(apply_fee)
        open_fee = max(0.0, float(apply_fee) - close_fee) if overflow_q > 1e-12 else 0.0

        if left_q <= 1e-12:
            detail, lifetime_fee, lifetime_fund, fee_alloc_s, fund_alloc_s, trim_fees_s, unsettled_fee, unsettled_fund = _position_alloc_state(pos)
            gross = int(pos["side"]) * close_q * (px - float(pos["entry_px"]))
            total_fee = lifetime_fee + close_fee
            prev_real = float(pos.get("realized_usd") or 0.0)
            net_lifetime = prev_real + gross + unsettled_fund - unsettled_fee - close_fee
            if mark_tp1:
                detail["tp1_hit"] = True
            if mark_tp2:
                detail["tp2_hit"] = True
            detail["fee_alloc_settled_usd"] = fee_alloc_s + unsettled_fee
            detail["fund_alloc_settled_usd"] = fund_alloc_s + unsettled_fund
            detail["trim_fees_settled_usd"] = trim_fees_s + close_fee
            detail["fees_total_usd"] = round(total_fee, 6)
            pos["qty"] = 0.0
            pos["fee_usd"] = total_fee
            pos["funding_usd"] = lifetime_fund
            pos["realized_usd"] = net_lifetime
            pos["mark_px"] = px
            pos["exit_px"] = px
            pos["status"] = "closed"
            pos["detail"] = detail
            conn.execute(
                """UPDATE hl_positions SET status='closed', qty=0, exit_px=%s, mark_px=%s, fee_usd=%s,
                   funding_usd=%s, realized_usd=%s, exit_reason=%s, exit_cloid=%s, closed_at=%s, detail=%s
                   WHERE id=%s""",
                (px, px, total_fee, lifetime_fund, net_lifetime, eff_close_reason, cloid, fill_ts, json.dumps(detail), pos["id"]),
            )
            realized_delta += gross
            cash_delta += gross
            closed = True
            closed_pos = dict(pos)
            net_lifetime_usd = float(net_lifetime)
            updated_pos = None
            rem_qty = 0.0

            if overflow_q > 1e-12:
                eff_stop = stop_px if stop_px is not None else px * (1.0 - 0.03 if side > 0 else 1.0 + 0.03)
                eff_due = due_at if due_at is not None else (fill_ts + timedelta(days=3.0 if track == "swing" else 0.5))
                init_det = {
                    "fees_total_usd": round(open_fee, 6), "trims": [],
                    "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                    **(detail_extra or {}),
                }
                new_id = conn.execute(
                    """INSERT INTO hl_positions (
                        book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                        fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,0,'open',%s,%s,%s,%s,%s) RETURNING id""",
                    (eff_book, asset, int(side), overflow_q, overflow_q * px, px, px, eff_stop, tp_px,
                     open_fee, eff_strategy, cloid, fill_ts, eff_due, json.dumps(init_det)),
                ).fetchone()["id"]
                updated_pos = {
                    "id": int(new_id), "asset": asset, "side": int(side), "qty": overflow_q,
                    "notional_usd": overflow_q * px, "entry_px": px, "mark_px": px,
                    "stop_px": eff_stop, "tp_px": tp_px, "fee_usd": open_fee, "funding_usd": 0.0,
                    "realized_usd": 0.0, "detail": init_det, "entry_cloid": cloid,
                    "due_at": eff_due, "strategy": eff_strategy, "status": "open",
                }
                rem_qty = overflow_q
        else:
            gross, left_qty, detail = _apply_partial_trim_accounting(
                pos, close_q, px, close_fee, fill_ts, sz_decimals=sz_decimals,
            )
            if mark_tp1:
                detail["tp1_hit"] = True
            if mark_tp2:
                detail["tp2_hit"] = True
            if move_sl_be and pos.get("stop_px") is not None:
                be_px = float(pos["entry_px"]) * (1.0 + BE_FEE_BUFFER if int(pos["side"]) > 0 else 1.0 - BE_FEE_BUFFER)
                pos["stop_px"] = max(float(pos["stop_px"]), be_px) if int(pos["side"]) > 0 else min(float(pos["stop_px"]), be_px)
            if move_sl_to is not None and pos.get("stop_px") is not None:
                pos["stop_px"] = max(float(pos["stop_px"]), move_sl_to) if int(pos["side"]) > 0 else min(float(pos["stop_px"]), move_sl_to)
            pos["mark_px"] = px
            pos["detail"] = detail
            conn.execute(
                "UPDATE hl_positions SET qty=%s, notional_usd=%s, mark_px=%s, stop_px=%s, fee_usd=%s, "
                "funding_usd=%s, realized_usd=%s, detail=%s WHERE id=%s",
                (left_qty, left_qty * px, px, pos.get("stop_px"), pos["fee_usd"], pos["funding_usd"],
                 pos["realized_usd"], json.dumps(detail), pos["id"]),
            )
            realized_delta += gross
            cash_delta += gross
            updated_pos = dict(pos)
            rem_qty = left_qty
    elif reduce_only:
        # Reduce-only fill with no local open position (e.g., direct exchange flatten of untracked/orphan leg)
        if closed_pnl is not None:
            realized_delta += closed_pnl
            cash_delta += closed_pnl
        updated_pos = None
        rem_qty = 0.0
    else:
        if pos is None:
            eff_stop = stop_px if stop_px is not None else px * (1.0 - 0.03 if side > 0 else 1.0 + 0.03)
            eff_due = due_at if due_at is not None else (fill_ts + timedelta(days=3.0 if track == "swing" else 0.5))
            init_det = {
                "fees_total_usd": round(float(apply_fee), 6), "trims": [],
                "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
            }
            if detail_extra:
                init_det.update(detail_extra)
                init_det["fees_total_usd"] = round(float(apply_fee), 6)
            pid = conn.execute(
                """INSERT INTO hl_positions (
                    book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                    fee_usd, funding_usd, realized_usd, status, strategy, entry_cloid, opened_at, due_at, detail
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,0,'open',%s,%s,%s,%s,%s) RETURNING id""",
                (eff_book, asset, int(side), float(apply_qty), float(apply_qty) * px, px, px, eff_stop, tp_px,
                 float(apply_fee), eff_strategy, cloid, fill_ts, eff_due, json.dumps(init_det)),
            ).fetchone()["id"]
            updated_pos = {
                "id": int(pid), "asset": asset, "side": int(side), "qty": float(apply_qty),
                "notional_usd": float(apply_qty) * px, "entry_px": px, "mark_px": px,
                "stop_px": eff_stop, "tp_px": tp_px, "fee_usd": float(apply_fee),
                "funding_usd": 0.0, "realized_usd": 0.0, "detail": init_det,
                "entry_cloid": cloid, "due_at": eff_due, "strategy": eff_strategy, "status": "open",
            }
            rem_qty = float(apply_qty)
        else:
            old_q = float(pos["qty"])
            new_q = add_size(old_q, float(apply_qty), sz_decimals=sz_decimals)
            avg_ep = (old_q * float(pos["entry_px"]) + float(apply_qty) * px) / max(new_q, 1e-12)
            detail = _parse_pos_detail(pos)
            prev_total = float(detail.get("fees_total_usd") if detail.get("fees_total_usd") is not None else float(pos.get("fee_usd") or 0.0))
            new_fee = float(pos.get("fee_usd") or 0.0) + float(apply_fee)
            pos["qty"] = new_q
            pos["entry_px"] = avg_ep
            pos["notional_usd"] = new_q * px
            pos["mark_px"] = px
            pos["fee_usd"] = new_fee
            if stop_px is not None:
                pos["stop_px"] = stop_px
            if mark_aoc:
                detail["aoc_added"] = True
            detail["fees_total_usd"] = round(prev_total + float(apply_fee), 6)
            pos["detail"] = detail
            conn.execute(
                "UPDATE hl_positions SET qty=%s, entry_px=%s, notional_usd=%s, mark_px=%s, stop_px=%s, fee_usd=%s, detail=%s WHERE id=%s",
                (new_q, avg_ep, new_q * px, px, pos.get("stop_px"), new_fee, json.dumps(detail), pos["id"]),
            )
            updated_pos = dict(pos)
            rem_qty = new_q

    if cloid:
        record_markout_fill(
            conn, cloid=cloid, book=eff_book, asset=asset, side=int(side),
            qty=float(apply_qty), fill_px=px, decision_mid=decision_mid, fee_usd=float(apply_fee),
            modeled_cost_bps=modeled_cost_bps, strategy=eff_strategy, fill_ts=fill_ts,
        )

    return {
        "applied": True,
        "duplicate": False,
        "tid": tid,
        "cloid": cloid,
        "asset": asset,
        "side": int(side),
        "qty": float(apply_qty),
        "px": px,
        "fee_usd": float(apply_fee),
        "fee_delta": fee_delta,
        "realized_delta": realized_delta,
        "cash_delta": cash_delta,
        "closed": closed,
        "position": updated_pos,
        "closed_position": closed_pos,
        "net_lifetime_usd": net_lifetime_usd,
        "rem_qty": rem_qty,
    }


class HyperliquidV2Engine:
    """Unified Hyperliquid v2.1 portfolio engine (supports swing 4h, intraday 15m OHLC, and default-deny live)."""

    def __init__(
        self,
        *,
        book: str | None = None,
        capital_usd: float | None = None,
        track: str = "swing",
        allow_live_exit_only: bool = False,
    ):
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
            has_acct = bool(str(config.HL_WALLET_ADDRESS or "").strip() or os.getenv("HL_VAULT_ADDRESS", "").strip())
            has_creds = bool(has_acct and str(config.HL_PRIVATE_KEY or "").strip())
            if book == LIVE_BOOK and allow_live_exit_only:
                self.live_mode = has_creds
                self.book = LIVE_BOOK
            else:
                self.live_mode = bool(config.HL_LIVE_ENABLED and has_creds) and book != SHADOW_BOOK
                self.book = book or (LIVE_BOOK if self.live_mode else SHADOW_BOOK)
        self.fly_session: HLFlySession | None = HLFlySession(require_deployable=bool(self.live_mode)) if is_fly else None
        self.cap = float(capital_usd if capital_usd is not None else config.HL_CAPITAL_USD)
        self.run_id = f"hlv2-{self.book}-{int(time.time())}-{secrets.token_hex(3)}"
        self.quota = QuotaTracker()
        self.router = OrderRouter(book=self.book, quota=self.quota)
        self.watchdog = LocalCancelWatchdog(self.router, max_stall_s=20.0, live_broadcast=self.live_mode)
        self.kill = TieredKillSwitch()
        self.recorder = DailyParquetRecorder()
        self.model_id: int | None = None
        self.model: HLV2AlphaModel | HLV3EnsembleModel | HLV2RulesModel | HLFlyModel | None = None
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
        self.last_schedule_cancel_ts = 0.0
        self._ws_started_at = 0.0
        self._ws_ever_connected = False
        self._ws_degraded_since: float | None = None
        self._ws_recover_since: float | None = None
        self._ws_hold_logged = False
        self._orders_cancelled_for_pause = False
        self._last_rail_reset_ts: datetime | None = None
        self._bar_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._bar_vol: dict[str, float] = {}
        self._bar_buy_vol: dict[str, float] = {}
        self._bar_sell_vol: dict[str, float] = {}
        self._bar_liq_buy: dict[str, float] = {}
        self._bar_liq_sell: dict[str, float] = {}
        self._bar_trades: dict[str, int] = {}
        self._last_flushed_tick_seq: dict[str, int] = {}
        self._last_4h_key: int | None = None
        self._last_15m_key: int | None = None
        self._last_rules_key: int | None = None
        self._last_rules_bar_ts: str | None = None
        self._last_fly_key: int | None = None
        self._last_fly_bar_ts: str | None = None
        self._pending_rules_meta: dict[str, dict] = {}
        self._live_alloc_state: dict | None = None
        self._last_net_beta: float = 0.0
        self._last_cvar_99_usd: float = 0.0
        self._last_betas: dict[str, float] = {}
        self._seen_fill_ids: set[str] = set()
        self._seen_funding_keys: set[str] = set()
        self._last_funding_sync_ms: int = int((time.time() - 86_400.0) * 1000)
        self._last_fill_sync_ms: int = int((time.time() - 86_400.0) * 1000)
        self._leverage_set: set[str] = set()
        self._pending_markout_resids: list[float] = []
        self._last_recon_ok: bool = True
        self._owns_bars: bool = True
        self._ws_event_lock = threading.Lock()
        self._ws_fill_queue: deque[dict] = deque()
        self._ws_order_update_queue: deque[dict] = deque()
        self._ws_funding_queue: deque[dict] = deque()
        self._shadow_trade_queue: deque[tuple[str, float, float, str, int]] = deque(maxlen=10_000)
        self._reconnect_pending = threading.Event()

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
        reset_utc = None
        if reset_ts is not None:
            reset_utc = reset_ts if reset_ts.tzinfo is not None else reset_ts.replace(tzinfo=timezone.utc)
        day_anchor = max(day_start_utc, reset_utc) if reset_utc is not None else day_start_utc
        day_eq = conn.execute(
            "SELECT equity_usd FROM hl_equity WHERE book = %s AND ts >= %s ORDER BY ts ASC LIMIT 1",
            (self.book, day_anchor),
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
        restored_pos: dict[str, dict] = {}
        for r in rows:
            a = r["asset"].upper()
            if a in restored_pos:
                continue
            d = dict(r)
            if isinstance(d.get("detail"), str):
                try:
                    d["detail"] = json.loads(d["detail"])
                except Exception:
                    d["detail"] = {}
            restored_pos[a] = d
        with self._state_lock:
            self.open_pos = restored_pos
        saved_meta = _load_ui_json(conn, _state_key("cursor", self.book))
        if saved_meta:
            if saved_meta.get("last_4h_key") is not None:
                self._last_4h_key = int(saved_meta["last_4h_key"])
            if saved_meta.get("last_15m_key") is not None:
                self._last_15m_key = int(saved_meta["last_15m_key"])
            if saved_meta.get("last_rules_key") is not None:
                self._last_rules_key = int(saved_meta["last_rules_key"])
            if saved_meta.get("last_rules_bar_ts"):
                self._last_rules_bar_ts = str(saved_meta["last_rules_bar_ts"])
            if saved_meta.get("last_fly_key") is not None:
                self._last_fly_key = int(saved_meta["last_fly_key"])
            if saved_meta.get("last_fly_bar_ts"):
                self._last_fly_bar_ts = str(saved_meta["last_fly_bar_ts"])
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
            eng_bk_stale = False
            if reset_utc is not None:
                upd_raw = eng_bk.get("updated_at")
                if upd_raw:
                    try:
                        upd_dt = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))
                        if upd_dt.tzinfo is None:
                            upd_dt = upd_dt.replace(tzinfo=timezone.utc)
                        eng_bk_stale = upd_dt <= reset_utc
                    except ValueError:
                        eng_bk_stale = True
                else:
                    eng_bk_stale = True
            if (not eng_bk_stale) and eng_bk.get("day_start_eq") is not None and math.isfinite(float(eng_bk["day_start_eq"])) and float(eng_bk["day_start_eq"]) > 0:
                self.day_start_eq = float(eng_bk["day_start_eq"])
            if (not eng_bk_stale) and eng_bk.get("last_day"):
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
            if eng_bk.get("last_rules_bar_ts"):
                self._last_rules_bar_ts = str(eng_bk["last_rules_bar_ts"])
            if eng_bk.get("last_fly_bar_ts"):
                self._last_fly_bar_ts = str(eng_bk["last_fly_bar_ts"])
            if eng_bk.get("last_funding_sync_ms") is not None:
                self._last_funding_sync_ms = int(eng_bk["last_funding_sync_ms"])
            if eng_bk.get("last_fill_sync_ms") is not None:
                self._last_fill_sync_ms = int(eng_bk["last_fill_sync_ms"])

    def _persist_cursor(self, conn) -> None:
        snap = None
        if isinstance(self.model, HLV3EnsembleModel) and getattr(self.model, "last_alloc_snapshot", None):
            snap = dict(self.model.last_alloc_snapshot)
        elif isinstance(self.model, HLV2RulesModel) and getattr(self.model, "last_snapshot", None):
            snap = dict(self.model.last_snapshot)
        elif isinstance(self.model, HLFlyModel) and self.fly_session and self.fly_session.last_snapshot:
            snap = dict(self.fly_session.last_snapshot)
        now_iso = datetime.now(timezone.utc).isoformat()
        _save_ui_json(conn, _state_key("cursor", self.book), {
            "model_id": self.model_id,
            "last_4h_key": self._last_4h_key,
            "last_15m_key": self._last_15m_key,
            "last_rules_key": self._last_rules_key,
            "last_rules_bar_ts": getattr(self, "_last_rules_bar_ts", None),
            "last_fly_key": self._last_fly_key,
            "last_fly_bar_ts": getattr(self, "_last_fly_bar_ts", None),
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
            "last_rules_bar_ts": getattr(self, "_last_rules_bar_ts", None),
            "last_fly_bar_ts": getattr(self, "_last_fly_bar_ts", None),
            "last_funding_sync_ms": getattr(self, "_last_funding_sync_ms", None),
            "last_fill_sync_ms": getattr(self, "_last_fill_sync_ms", None),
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

    def _open_pos_snapshot(self) -> list[tuple[str, dict]]:
        """Thread-safe snapshot of open positions under ``self._state_lock``."""
        with self._state_lock:
            return list(self.open_pos.items())

    def _alo_ttl_s(self) -> float:
        """Return bar-aligned resting Alo TTL for the active model/track (never truncating 4h/1D bars to 5 min)."""
        if isinstance(self.model, (HLV2RulesModel, HLFlyModel)):
            tf = str(getattr(self.model, "timeframe", "4h"))
            bar_s = 900.0 if tf == "15min" else (14400.0 if tf == "4h" else 86400.0)
            return max(SHADOW_ALO_TTL_S, bar_s - 60.0)
        if isinstance(self.model, HLV3EnsembleModel):
            return max(SHADOW_ALO_TTL_S, 14400.0 - 60.0)
        if isinstance(self.model, HLV2AlphaModel):
            rule = str((getattr(self.model, "params", None) or {}).get("resample_rule", "15min"))
            bar_s = float(bar_minutes_from_rule(rule)) * 60.0
            return max(SHADOW_ALO_TTL_S, bar_s - 60.0)
        return SHADOW_ALO_TTL_S

    def required_ws_assets(self, extra_assets: list[str] | None = None) -> list[str]:
        """Union of eligible universe, all open positions, loaded model symbols, and peer-book symbols."""
        out: set[str] = set()
        if self.state is not None:
            out.update(a.upper() for a in (self.state.eligible_assets or []))
        out.update(a.upper() for a, _ in self._open_pos_snapshot())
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
        a = asset.upper()
        if self.state is not None:
            acct_pos = self.state.account.positions.get(a) or {}
            try:
                szi = float(acct_pos.get("szi") or 0.0)
            except (TypeError, ValueError):
                szi = 0.0
            lp = acct_pos.get("liq_px")
            with self._state_lock:
                open_p = self.open_pos.get(a)
            open_same_sign = open_p is not None and (int(open_p.get("side") or 0) * int(side) > 0)
            if (
                open_same_sign
                and math.isfinite(szi)
                and (szi * int(side) > 0)
                and lp is not None
                and math.isfinite(float(lp))
                and float(lp) > 0
            ):
                return float(lp)
        # Conservative isolated-margin estimate when live liq_px is absent or belongs to opposite/closed side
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
        for a, pos in self._open_pos_snapshot():
            px = mark_mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            w = int(pos["side"]) * float(pos["qty"]) * px / eq
            gross += abs(w)
            net_b += w * float(self._last_betas.get(a, 1.0))
        return gross, net_b, eq

    def _asset_sz_decimals(self, asset: str) -> int | None:
        if self.state is None:
            return None
        spec = self.state.assets.get(asset.upper())
        return int(spec.sz_decimals) if spec is not None else None

    def _apply_committed_fill_to_memory(self, res: dict, *, close_reason: str | None = None, now: datetime | None = None) -> None:
        """Mirror an already-committed ``apply_fill_tx`` mutation into in-memory engine state (lock held by caller)."""
        if not res.get("applied"):
            return
        a = str(res["asset"]).upper()
        self.fees += float(res.get("fee_delta") or 0.0)
        self.realized += float(res.get("realized_delta") or 0.0)
        self.cash += float(res.get("cash_delta") or 0.0)
        if res.get("position") is not None:
            self.open_pos[a] = dict(res["position"])
        elif res.get("closed"):
            self.open_pos.pop(a, None)
        if res.get("closed") and res.get("closed_position") is not None and res.get("net_lifetime_usd") is not None:
            self._on_fly_position_closed(
                a, res["closed_position"], float(res["net_lifetime_usd"]),
                now or datetime.now(timezone.utc), str(close_reason or "fill_close"),
            )

    def _ingest_fill(
        self,
        fill: dict,
        *,
        stop_px: float | None = None,
        tp_px: float | None = None,
        due_at: datetime | None = None,
        strategy: str | None = None,
        detail_extra: dict | None = None,
        decision_mid: float | None = None,
        modeled_cost_bps: float | None = None,
        close_reason: str | None = None,
        move_sl_be: bool = False,
        move_sl_to: float | None = None,
        mark_tp1: bool = False,
        mark_tp2: bool = False,
        mark_aoc: bool = False,
        is_final: bool = True,
    ) -> dict:
        """Execute ``apply_fill_tx`` atomically and mirror into memory ONLY after Postgres commits."""
        asset = str(fill.get("asset") or fill.get("coin") or "").strip().upper()
        sz_dec = self._asset_sz_decimals(asset) if asset else None
        with self._state_lock:
            with transaction() as conn:
                res = apply_fill_tx(
                    conn,
                    fill,
                    book=self.book,
                    sz_decimals=sz_dec,
                    stop_px=stop_px,
                    tp_px=tp_px,
                    due_at=due_at,
                    strategy=strategy,
                    detail_extra=detail_extra,
                    decision_mid=decision_mid,
                    modeled_cost_bps=modeled_cost_bps,
                    close_reason=close_reason,
                    move_sl_be=move_sl_be,
                    move_sl_to=move_sl_to,
                    mark_tp1=mark_tp1,
                    mark_tp2=mark_tp2,
                    mark_aoc=mark_aoc,
                    track=self.track,
                )
                # If WS beat HTTP (synthetic cloid OR matching tid), patch authoritative SL/TP/detail metadata!
                if (
                    (not res.get("applied"))
                    and res.get("reason") in ("already_applied_by_ws_or_recovery", "duplicate_tid")
                    and (fill.get("source") == "http_submit" or res.get("reason") == "already_applied_by_ws_or_recovery")
                    and asset
                ):
                    pos_row = conn.execute(
                        "SELECT * FROM hl_positions WHERE book = %s AND asset = %s AND status = 'open' "
                        "ORDER BY opened_at DESC, id DESC LIMIT 1 FOR UPDATE",
                        (self.book, asset),
                    ).fetchone()
                    if pos_row is not None:
                        pos_p = dict(pos_row)
                        det_p = _parse_pos_detail(pos_p)
                        changed = False
                        if detail_extra:
                            for dk, dv in detail_extra.items():
                                if dk not in ("trims", "fee_alloc_settled_usd", "fund_alloc_settled_usd", "trim_fees_settled_usd", "fees_total_usd"):
                                    det_p[dk] = dv
                                    changed = True
                        if mark_tp1:
                            det_p["tp1_hit"] = True
                            changed = True
                        if mark_tp2:
                            det_p["tp2_hit"] = True
                            changed = True
                        if mark_aoc:
                            det_p["aoc_added"] = True
                            changed = True
                        new_stop = pos_p.get("stop_px")
                        if stop_px is not None:
                            new_stop = float(stop_px)
                            changed = True
                        if move_sl_be and new_stop is not None:
                            be_px = float(pos_p["entry_px"]) * (1.0 + BE_FEE_BUFFER if int(pos_p["side"]) > 0 else 1.0 - BE_FEE_BUFFER)
                            new_stop = max(float(new_stop), be_px) if int(pos_p["side"]) > 0 else min(float(new_stop), be_px)
                            changed = True
                        if move_sl_to is not None and new_stop is not None:
                            new_stop = max(float(new_stop), float(move_sl_to)) if int(pos_p["side"]) > 0 else min(float(new_stop), float(move_sl_to))
                            changed = True
                        new_tp = float(tp_px) if tp_px is not None else pos_p.get("tp_px")
                        new_due = due_at if due_at is not None else pos_p.get("due_at")
                        if tp_px is not None or due_at is not None:
                            changed = True
                        if changed:
                            conn.execute(
                                "UPDATE hl_positions SET stop_px=%s, tp_px=%s, due_at=%s, detail=%s WHERE id=%s",
                                (new_stop, new_tp, new_due, json.dumps(det_p), pos_p["id"]),
                            )
                            pos_p["stop_px"] = new_stop
                            pos_p["tp_px"] = new_tp
                            pos_p["due_at"] = new_due
                            pos_p["detail"] = det_p
                            res["patched_position"] = pos_p
            if res.get("patched_position") is not None:
                self.open_pos[asset] = dict(res["patched_position"])
            if res.get("applied"):
                fill_ts = _parse_fill_ts(fill.get("fill_ts") if fill.get("fill_ts") is not None else fill.get("time"))
                self._apply_committed_fill_to_memory(res, close_reason=close_reason or strategy, now=fill_ts)
                tid = res.get("tid")
                if tid:
                    self._seen_fill_ids.add(str(tid))
                    if len(self._seen_fill_ids) > 10_000:
                        self._seen_fill_ids = set(list(self._seen_fill_ids)[-5_000:])
                if is_final and res.get("cloid"):
                    self.router.mark_resting_removed(str(res["cloid"]))
                if decision_mid is not None and math.isfinite(decision_mid) and decision_mid > 0:
                    f_px = float(res["px"])
                    f_qty = float(res["qty"])
                    f_fee = float(res["fee_usd"])
                    is_b = int(res["side"]) * (f_px - decision_mid) / decision_mid * 1e4 + (f_fee / max(f_qty * f_px, 1e-9)) * 1e4
                    self._queue_markout_residual(is_b, modeled_cost_bps)
            elif is_final and fill.get("cloid"):
                self.router.mark_resting_removed(str(fill["cloid"]))
            return res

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
        source: str = "ws_fill",
        oid: int | None = None,
        closed_pnl: float | None = None,
    ) -> dict:
        """Promote live WS or shadow fills into ``hl_fills`` & ``hl_positions`` via ``apply_fill_tx``."""
        if not (math.isfinite(filled_qty) and filled_qty > 0 and math.isfinite(fill_px) and fill_px > 0):
            return {"applied": False, "duplicate": False, "reason": "invalid_qty_or_px"}
        return self._ingest_fill(
            {
                "tid": fill_id,
                "cloid": cloid,
                "oid": oid,
                "asset": asset.upper(),
                "side": int(side),
                "qty": float(filled_qty),
                "px": float(fill_px),
                "fee_usd": float(fee_usd),
                "closed_pnl": closed_pnl,
                "reduce_only": bool(reduce_only),
                "strategy": strategy,
                "fill_ts": now,
                "source": source,
            },
            strategy=strategy,
            close_reason=strategy or "fill_close",
            decision_mid=decision_mid,
            modeled_cost_bps=modeled_cost_bps,
            is_final=is_final,
        )

    def _drain_live_fills(self, fills: list[dict] | None = None, *, start_ms: int | None = None) -> int:
        """Recover missed live fills via REST ``userFillsByTime`` and apply atomically in the same DB tx.

        Runs identically across ALL tracks (including the default ``swing`` track) so recovered fills are NEVER
        claimed and dropped without updating ``hl_positions``, ``cash``, ``fees``, and ``realized``.
        """
        if fills is None:
            if not self.live_mode:
                return 0
            since = max(0, int(self._last_fill_sync_ms) - 60_000) if start_ms is None else max(0, int(start_ms))
            try:
                fills = self.router.query_user_fills(start_ms=since)
            except Exception as e:
                log.warning("hl_engine[%s] _drain_live_fills query failed: %s", self.book, e)
                return 0
        if not fills:
            return 0
        ordered = sorted(
            (fl for fl in fills if isinstance(fl, dict)),
            key=lambda x: (int(x.get("time") or 0), str(x.get("tid") or "")),
        )
        if not ordered:
            return 0

        applied_results: list[tuple[dict, datetime, str]] = []
        max_ts_ms = int(self._last_fill_sync_ms)
        with self._state_lock:
            with transaction() as conn:
                for fl in ordered:
                    coin = str(fl.get("coin") or fl.get("asset") or "").strip().upper()
                    if not coin:
                        continue
                    sz = abs(float(fl.get("sz") if fl.get("sz") is not None else (fl.get("qty") or 0.0)))
                    px = float(fl.get("px") or 0.0)
                    if not (math.isfinite(sz) and sz > 0 and math.isfinite(px) and px > 0):
                        continue
                    t_ms = int(fl.get("time") or int(time.time() * 1000))
                    if t_ms > max_ts_ms:
                        max_ts_ms = t_ms
                    f_dt = _parse_fill_ts(fl.get("fill_ts") if fl.get("fill_ts") is not None else t_ms)
                    cloid = str(fl.get("cloid") or "").strip().lower() or None
                    tid_raw = fl.get("tid")
                    tid = str(tid_raw).strip() if tid_raw is not None and str(tid_raw).strip() else f"rest:{coin}:{t_ms}:{px}:{sz}"
                    strat = str(fl.get("strategy") or fl.get("dir") or "rest_recovery")
                    payload = {
                        "tid": tid,
                        "cloid": cloid,
                        "oid": fl.get("oid"),
                        "asset": coin,
                        "side": fl.get("side"),
                        "qty": sz,
                        "px": px,
                        "fee_usd": abs(float(fl.get("fee") if fl.get("fee") is not None else (fl.get("fee_usd") or 0.0))),
                        "closed_pnl": fl.get("closedPnl") if fl.get("closedPnl") is not None else fl.get("closed_pnl"),
                        "dir": fl.get("dir"),
                        "fill_ts": f_dt,
                        "source": str(fl.get("source") or "rest_recovery"),
                    }
                    if "reduce_only" in fl:
                        payload["reduce_only"] = bool(fl["reduce_only"])
                    res = apply_fill_tx(
                        conn,
                        payload,
                        book=self.book,
                        sz_decimals=self._asset_sz_decimals(coin),
                        strategy=strat,
                        close_reason=strat,
                        track=self.track,
                    )
                    if res.get("applied"):
                        applied_results.append((res, f_dt, strat))
                self._last_fill_sync_ms = max_ts_ms
                self._persist_cursor(conn)
            for res, f_dt, strat in applied_results:
                self._apply_committed_fill_to_memory(res, close_reason=strat, now=f_dt)
                if res.get("cloid"):
                    self.router.mark_resting_removed(str(res["cloid"]))
        if applied_results:
            log.info("hl_engine[%s] drained & applied %d recovered live fill(s) (track=%s)", self.book, len(applied_results), self.track)
        return len(applied_results)

    def seed_live_equity_if_empty(self, now: datetime | None = None) -> bool:
        """Seed initial live ledger cash/equity & anchor fill/funding watermarks on a brand-new live book.

        Prevents startup catch-up from pulling 24h of pre-launch fills/funding into synthetic ``HL_CAPITAL_USD``.
        """
        if not self.live_mode or self.state is None:
            return False
        acct = self.state.account
        if not (math.isfinite(acct.equity_usd) and acct.equity_usd >= 0.0):
            log.warning("hl_engine[%s] cannot seed live equity: non-finite account equity %r", self.book, acct.equity_usd)
            return False
        now_dt = now or datetime.now(timezone.utc)
        now_ms = int(now_dt.timestamp() * 1000)
        exch_unrl = sum(
            float(p.get("unrealized_pnl") or 0.0)
            for p in acct.positions.values()
            if math.isfinite(float(p.get("unrealized_pnl") or 0.0))
        )
        seed_cash = float(acct.equity_usd) - exch_unrl
        with self._state_lock:
            with transaction() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM hl_equity WHERE book = %s LIMIT 1",
                    (self.book,),
                ).fetchone()
                if exists is not None:
                    return False
                self.cash = seed_cash
                self.day_start_eq = float(acct.equity_usd)
                self.realized = 0.0
                self.fees = 0.0
                self.funding = 0.0
                self._last_fill_sync_ms = now_ms
                self._last_funding_sync_ms = now_ms
                conn.execute(
                    """INSERT INTO hl_equity (
                        book, ts, equity_usd, cash_usd, unrealized_usd, realized_usd, fee_usd, funding_usd,
                        gross_leverage, net_beta, cvar_99_usd, n_open, kill_tier, quota_util
                    ) VALUES (%s,%s,%s,%s,%s,0,0,0,0,0,0,%s,%s,%s)
                    ON CONFLICT (book, ts) DO NOTHING""",
                    (
                        self.book, now_dt.replace(second=0, microsecond=0),
                        float(acct.equity_usd), seed_cash, exch_unrl,
                        len(self.open_pos), self.kill.tier, self.quota.utilization(),
                    ),
                )
                self._persist_cursor(conn)
        log.info(
            "hl_engine[%s] seeded initial live equity=$%.2f (cash=$%.2f, unrl=$%.2f) and anchored fill/funding sync to %d",
            self.book, acct.equity_usd, seed_cash, exch_unrl, now_ms,
        )
        return True

    def _maybe_refresh_schedule_cancel(self, now_mono: float | None = None) -> bool:
        """Refresh Hyperliquid ``scheduleCancel`` dead-man's switch (TTL <= 300s, cadence <= 60s).

        Advances ``last_schedule_cancel_ts`` ONLY when the exchange returns confirmed ``ok``.
        Automatically starts ``LocalCancelWatchdog`` as defense-in-depth fallback whenever refresh fails.
        """
        if not (self.live_mode and self.state and self.state.schedule_cancel_supported):
            return False
        t_m = time.monotonic() if now_mono is None else float(now_mono)
        if self.last_schedule_cancel_ts > 0.0 and (t_m - self.last_schedule_cancel_ts) < SCHEDULE_CANCEL_REFRESH_S:
            return False
        ttl_s = min(float(config.HL_SCHEDULE_CANCEL_TTL_S), 300.0)
        res = self.router.schedule_cancel(lead_s=ttl_s)
        if isinstance(res, dict) and bool(res.get("ok")):
            self.last_schedule_cancel_ts = t_m
            self._last_sc_hb = t_m
            return True
        log.warning("hl_engine[%s] scheduleCancel refresh failed (NOT advancing timestamp; starting local watchdog fallback): %s", self.book, res)
        self.watchdog.heartbeat()
        self.watchdog.start()
        return False

    def cancel_all_orders(self, *, reason: str = "") -> int:
        """Cancel all local resting orders AND (in live mode) every open order on Hyperliquid."""
        if self.live_mode:
            idx_map = (
                {a.upper(): int(spec.asset_idx) for a, spec in self.state.assets.items()}
                if self.state is not None else None
            )
            res = self.router.cancel_all_exchange_orders(asset_idx_map=idx_map, live_broadcast=True)
            n = int(res.get("cancelled") or 0)
            if res.get("errors"):
                log.warning("hl_engine[%s] cancel_all_orders(%s) cancelled=%d errors=%s", self.book, reason, n, res["errors"])
            elif n > 0:
                log.info("hl_engine[%s] cancel_all_orders(%s) cancelled=%d", self.book, reason, n)
            return n
        n = int(self.router.cancel_all_resting(live_broadcast=False))
        if n > 0:
            log.info("hl_engine[%s] cancel_all_orders(%s) cancelled=%d shadow resting", self.book, reason, n)
        return n

    def close_all_exchange_positions(
        self,
        mids: dict[str, float] | None = None,
        *,
        reason: str = "operator_flatten",
    ) -> dict:
        """Execute exchange-level ``cancel_all_orders()`` + ``reduce_only=True`` closes from live ``clearinghouseState``."""
        if self.live_mode and self.state is None:
            self.state = sync_venue_state(fetch_l2=False, vault_address=self.router.vault_address)
        cancelled = self.cancel_all_orders(reason=reason)
        now = datetime.now(timezone.utc)
        errors: list[str] = []
        closed = 0
        remaining: dict[str, float] = {}

        if not self.live_mode:
            for a, pos in self._open_pos_snapshot():
                mid = (mids or {}).get(a) or float(pos.get("mark_px") or pos["entry_px"])
                self._close_position(a, mid, now, reason=reason)
                with self._state_lock:
                    still = self.open_pos.get(a)
                if still is None:
                    closed += 1
                else:
                    remaining[a] = float(still["qty"])
                    errors.append(f"{a}: failed to close shadow position")
            return {"ok": len(remaining) == 0 and not errors, "cancelled": cancelled, "closed": closed, "remaining_positions": remaining, "errors": errors}

        ch = self.router.query_clearinghouse_state()
        if not isinstance(ch, dict) or "assetPositions" not in ch:
            err = f"live clearinghouseState unavailable for {self.router.effective_account}"
            log.critical("hl_engine[%s] close_all_exchange_positions failed: %s", self.book, err)
            return {"ok": False, "cancelled": cancelled, "closed": 0, "remaining_positions": {}, "errors": [err]}

        exch_positions: list[tuple[str, float, float]] = []
        for ap in ch.get("assetPositions") or []:
            p = ap.get("position") or {}
            coin = str(p.get("coin") or "").upper()
            try:
                szi = float(p.get("szi") or 0.0)
            except (TypeError, ValueError):
                continue
            if not coin or abs(szi) <= 1e-12:
                continue
            pos_val = abs(float(p.get("positionValue") or 0.0))
            mark = (pos_val / abs(szi)) if (pos_val > 0 and abs(szi) > 0) else float(p.get("entryPx") or 0.0)
            exch_positions.append((coin, szi, mark))

        collars = (0.005, 0.015, 0.03)
        for coin, szi, exch_mark in exch_positions:
            spec = self.state.assets.get(coin) if self.state else None
            if spec is None:
                errors.append(f"{coin}: missing AssetSpec in VenueState")
                remaining[coin] = szi
                continue
            side = -1 if szi > 0 else 1
            ref_px = (mids or {}).get(coin) or (exch_mark if exch_mark > 0 else spec.mid_px)
            if not (math.isfinite(ref_px) and ref_px > 0):
                errors.append(f"{coin}: invalid mark price ({ref_px})")
                remaining[coin] = szi
                continue
            bid_q, ask_q = self._book_bid_ask(coin, ref_px)
            rem_qty = format_size(abs(szi), spec.sz_decimals, reduce_only=True)
            for attempt, slip in enumerate(collars):
                if rem_qty <= 1e-12:
                    break
                lim_px = format_price(
                    ref_px * ((1.0 + slip) if side > 0 else (1.0 - slip)),
                    spec.sz_decimals,
                    rounding="up" if side > 0 else "down",
                )
                intent = OrderIntent(
                    book=self.book, run_id=self.run_id, asset=coin, asset_idx=spec.asset_idx,
                    sz_decimals=spec.sz_decimals, side=side, qty=rem_qty, limit_px=lim_px,
                    tif="Ioc", reduce_only=True, strategy=f"flatten_{reason}",
                    signal_ts_ms=int(now.timestamp() * 1000) + attempt, seq=self._next_seq(),
                )
                res = self.router.submit(
                    intent, best_bid=bid_q, best_ask=ask_q,
                    maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                    live_broadcast=True,
                )
                if res.get("state") not in ("filled", "partial"):
                    continue
                res_cloid = str(res.get("cloid") or intent.resolve_cloid())
                f_qty = float(res.get("filled_qty") or 0.0)
                if f_qty <= 1e-12:
                    continue
                ex_px = float(res.get("avg_fill_px") or ref_px)
                ex_fee = float(res.get("fee_usd") or 0.0)
                self._ingest_fill(
                    {
                        "tid": f"http:{res_cloid}",
                        "cloid": res_cloid,
                        "oid": res.get("oid"),
                        "asset": coin,
                        "side": side,
                        "qty": f_qty,
                        "px": ex_px,
                        "fee_usd": ex_fee,
                        "reduce_only": True,
                        "fill_ts": now,
                        "source": "http_submit",
                    },
                    strategy=f"flatten_{reason}",
                    close_reason=reason,
                    decision_mid=ref_px,
                    modeled_cost_bps=self.state.account.taker_fee * 1e4,
                    is_final=True,
                )
                rem_qty = sub_size(rem_qty, f_qty, sz_decimals=spec.sz_decimals)
            if rem_qty <= 1e-12:
                closed += 1
            else:
                remaining[coin] = rem_qty if szi > 0 else -rem_qty
                errors.append(f"{coin}: residual {rem_qty} after collar escalation")

        # Verify exchange clearinghouseState actually reports flat after flatten
        try:
            ch_post = self.router.query_clearinghouse_state()
            if isinstance(ch_post, dict):
                for ap in ch_post.get("assetPositions") or []:
                    p = ap.get("position") or {}
                    c_post = str(p.get("coin") or "").upper()
                    szi_post = float(p.get("szi") or 0.0)
                    if c_post and abs(szi_post) > 1e-12:
                        remaining[c_post] = szi_post
        except Exception as e:
            errors.append(f"post-flatten clearinghouseState verify failed: {e}")

        if errors or remaining:
            msg = f"hl_engine[{self.book}] close_all_exchange_positions incomplete: remaining={remaining} errors={errors}"
            log.critical(msg)
            record_event("error", "hl_engine", msg, {"book": self.book, "remaining": remaining, "errors": errors, "reason": reason})
            return {"ok": False, "cancelled": cancelled, "closed": closed, "remaining_positions": remaining, "errors": errors}
        return {"ok": True, "cancelled": cancelled, "closed": closed, "remaining_positions": {}, "errors": []}

    def _apply_funding_entry(self, key: str, asset: str, usdc_delta: float, ts_ms: int) -> bool:
        """Apply one Hyperliquid funding settlement with durable Postgres deduplication (``hl_fundings``)."""
        if not (key and asset and math.isfinite(usdc_delta)):
            return False
        a = asset.upper()
        f_ts = _parse_fill_ts(ts_ms)
        with self._state_lock:
            if key in self._seen_funding_keys:
                return False
            pos = self.open_pos.get(a)
            new_pos_funding: float | None = None
            with transaction() as conn:
                ins = conn.execute(
                    """INSERT INTO hl_fundings (funding_key, book, asset, usdc_delta, funding_ts)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (funding_key) DO NOTHING
                       RETURNING funding_key""",
                    (str(key), self.book, a, float(usdc_delta), f_ts),
                ).fetchone()
                if ins is None:
                    self._seen_funding_keys.add(key)
                    return False
                if pos is not None:
                    row = conn.execute(
                        "UPDATE hl_positions SET funding_usd = funding_usd + %s WHERE id = %s RETURNING funding_usd",
                        (float(usdc_delta), pos["id"]),
                    ).fetchone()
                    if row is not None:
                        new_pos_funding = float(row["funding_usd"])
            # Mutate in-memory state strictly AFTER Postgres transaction commits!
            self._seen_funding_keys.add(key)
            if len(self._seen_funding_keys) > 10_000:
                self._seen_funding_keys = set(list(self._seen_funding_keys)[-5_000:])
            self.funding += float(usdc_delta)
            self.cash += float(usdc_delta)
            if int(ts_ms) > self._last_funding_sync_ms:
                self._last_funding_sync_ms = int(ts_ms)
            if pos is not None and new_pos_funding is not None:
                pos["funding_usd"] = new_pos_funding
            return True

    def _sync_live_funding(self, *, start_ms: int | None = None) -> int:
        acct = self.router.effective_account
        if not self.live_mode or not acct:
            return 0
        applied = 0
        since = max(0, self._last_funding_sync_ms - 60_000) if start_ms is None else max(0, int(start_ms))
        try:
            with httpx.Client(timeout=8.0) as cli:
                self.quota.record_ip(20)
                r = cli.post(
                    self.router.api_url,
                    json={"type": "userFunding", "user": acct, "startTime": since},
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
                key = _canonical_funding_key(self.book, t_ms, coin, usdc, item.get("hash"))
                if coin and self._apply_funding_entry(key, coin, usdc, t_ms):
                    applied += 1
        except Exception as e:
            log.warning("hl_engine[%s] userFunding sync failed: %s", self.book, e)
        return applied

    def _on_user_event(self, channel: str, data: dict) -> None:
        """Non-blocking WS user-event receiver: queues DB/position mutations for the main engine loop."""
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
                # Check cancel/reject strictly BEFORE "filled" (e.g. "siblingFilledCanceled" is cancelled, never filled!)
                if "cancel" in st or "reject" in st:
                    self.router.mark_resting_removed(cloid)
                    with self._ws_event_lock:
                        self._ws_order_update_queue.append({
                            "cloid": cloid,
                            "state": "cancelled" if "cancel" in st else "rejected",
                            "oid": o.get("oid"),
                        })
                elif "filled" in st:
                    # Do NOT prematurely write state='filled' with filled_qty=0 before fill ingestion!
                    self.router.mark_resting_removed(cloid)
                    if o.get("oid") is not None:
                        with self._ws_event_lock:
                            self._ws_order_update_queue.append({"cloid": cloid, "oid": o.get("oid")})
                elif "open" in st:
                    with self._ws_event_lock:
                        self._ws_order_update_queue.append({"cloid": cloid, "state": "acked", "oid": o.get("oid")})
        elif channel == "userFills":
            if isinstance(data, dict) and data.get("isSnapshot"):
                return
            fills = data.get("fills") if isinstance(data.get("fills"), list) else (data.get("items") if isinstance(data.get("items"), list) else [])
            queued: list[dict] = []
            for fl in fills:
                if not isinstance(fl, dict):
                    continue
                coin = str(fl.get("coin") or "").upper()
                if not coin:
                    continue
                cloid = str(fl.get("cloid") or "").lower()
                sz = abs(float(fl.get("sz") or 0.0))
                px = float(fl.get("px") or 0.0)
                fee = abs(float(fl.get("fee") or 0.0))
                side = 1 if str(fl.get("side") or "").upper() == "B" else -1
                tid = str(fl.get("tid") or f"{cloid or coin}|{fl.get('time')}|{px}|{sz}")
                t_ms = int(fl.get("time") or now.timestamp() * 1000)
                cpnl = fl.get("closedPnl")
                queued.append({
                    "tid": tid,
                    "cloid": cloid,
                    "oid": fl.get("oid"),
                    "asset": coin,
                    "side": side,
                    "qty": sz,
                    "px": px,
                    "fee_usd": fee,
                    "dir": fl.get("dir"),
                    "fill_ts": datetime.fromtimestamp(t_ms / 1000.0, timezone.utc),
                    "closed_pnl": float(cpnl) if cpnl is not None else None,
                })
            if queued:
                with self._ws_event_lock:
                    self._ws_fill_queue.extend(queued)
        elif channel == "userFundings":
            if isinstance(data, dict) and data.get("isSnapshot"):
                return
            items = data.get("fundings") if isinstance(data.get("fundings"), list) else (data.get("items") if isinstance(data.get("items"), list) else [])
            queued_f: list[dict] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                t_ms = int(item.get("time") or now.timestamp() * 1000)
                coin = str(item.get("coin") or "").upper()
                usdc = float(item.get("usdc") or 0.0)
                key = _canonical_funding_key(self.book, t_ms, coin, usdc, item.get("hash"))
                if coin:
                    queued_f.append({"key": key, "asset": coin, "usdc": usdc, "ts_ms": t_ms})
            if queued_f:
                with self._ws_event_lock:
                    self._ws_funding_queue.extend(queued_f)

    def _apply_shadow_fill_with_meta(
        self,
        fl: dict,
        *,
        fill_id: str,
        fill_ts: datetime,
        decision_mid: float,
        is_final: bool,
        source: str,
    ) -> dict:
        """Apply a shadow Alo/trade-through fill on the main loop thread, attaching any pending rules/fly metadata."""
        cloid = str(fl.get("cloid") or "")
        a = str(fl.get("asset") or "").upper()
        side = int(fl["side"])
        f_px = float(fl["fill_px"])
        f_qty = float(fl["qty"] if "qty" in fl else fl.get("filled_qty", 0.0))
        f_fee = float(fl.get("fee_usd") or 0.0)
        red_only = bool(fl.get("reduce_only", False))
        strat = str(fl.get("strategy") or "alo")
        if not (math.isfinite(f_qty) and f_qty > 0 and math.isfinite(f_px) and f_px > 0):
            return {"applied": False, "duplicate": False, "reason": "invalid_qty_or_px"}

        meta = None
        if cloid and not red_only:
            meta = self._pending_rules_meta.pop(cloid, None) if is_final else self._pending_rules_meta.get(cloid)
        stop_px = None
        tp_px = None
        due_at = None
        detail_extra = None
        if meta is not None:
            stop_px, tp1_px, tp2_px = _reanchor_sl_tp(
                side, f_px, float(meta["atr7"]), float(meta["stop_px"]),
                raw_ref_px=meta.get("ref_px"), sl_frac=meta.get("sl_frac"),
            )
            tp_px = tp2_px
            due_at = meta["due_at"]
            strat = str(meta.get("strategy") or strat)
            detail_extra = {
                "rules_managed": True, "fees_total_usd": round(f_fee, 6), "trims": [],
                "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                "playbook": meta["playbook"], "entry_reasons": meta["entry_reasons"],
                "tp1_px": tp1_px, "tp2_px": tp2_px, "tp1_hit": False, "tp2_hit": False,
                "aoc_added": False, "orig_qty": f_qty, "orig_entry_px": f_px,
                "atr7": float(meta["atr7"]), "checklist": meta.get("checklist") or {},
            }
            for ek in ("fly_managed", "scored_ts", "channel", "sl_frac", "teacher_prior", "x_sweet", "x_bitter", "x_ctx", "sweet_score", "bitter_score", "net_score", "threshold"):
                if ek in meta:
                    detail_extra[ek] = meta[ek]

        return self._ingest_fill(
            {
                "tid": fill_id,
                "cloid": cloid or None,
                "asset": a,
                "side": side,
                "qty": f_qty,
                "px": f_px,
                "fee_usd": f_fee,
                "reduce_only": red_only,
                "fill_ts": fill_ts,
                "source": source,
            },
            stop_px=stop_px,
            tp_px=tp_px,
            due_at=due_at,
            strategy=strat,
            detail_extra=detail_extra,
            decision_mid=decision_mid,
            modeled_cost_bps=(self.state.account.maker_fee * 1e4 if self.state else 1.5),
            close_reason=strat or "shadow_close",
            is_final=is_final,
        )

    def _drain_shadow_trade_queue(self) -> int:
        """Process queued shadow trade-through ticks strictly on the main loop thread (zero WS-loop I/O)."""
        if self.live_mode:
            return 0
        with self._ws_event_lock:
            if not self._shadow_trade_queue:
                return 0
            trades = list(self._shadow_trade_queue)
            self._shadow_trade_queue.clear()
        mf = self.state.account.maker_fee if self.state else 0.00015
        n_applied = 0
        for asset, px, sz, tid, recv_ts_ms in trades:
            fills = self.router.simulate_trade_through(asset, px, sz, maker_fee=mf)
            for fl in fills:
                f_dt = datetime.fromtimestamp(recv_ts_ms / 1000.0, timezone.utc)
                res = self._apply_shadow_fill_with_meta(
                    fl,
                    fill_id=f"shadow|{fl['cloid']}|{tid}|{recv_ts_ms}",
                    fill_ts=f_dt,
                    decision_mid=px,
                    is_final=(fl["state"] == "filled"),
                    source="shadow_trade_through",
                )
                if res.get("applied"):
                    n_applied += 1
        return n_applied

    def _drain_ws_queues(self) -> dict[str, int]:
        """Drain queued WS ``orderUpdates``, ``userFills``, ``userFundings``, and shadow trade-throughs on main loop."""
        with self._ws_event_lock:
            order_upds = list(self._ws_order_update_queue)
            self._ws_order_update_queue.clear()
            ws_fills = list(self._ws_fill_queue)
            self._ws_fill_queue.clear()
            ws_fundings = list(self._ws_funding_queue)
            self._ws_funding_queue.clear()

        n_upds = 0
        for upd in order_upds:
            fields = {k: v for k, v in upd.items() if k != "cloid" and v is not None}
            if fields:
                self.router._wal_update(upd["cloid"], **fields)
                n_upds += 1

        n_fills = 0
        for fl in ws_fills:
            cloid = str(fl.get("cloid") or "")
            coin = str(fl["asset"]).upper()
            side = int(fl["side"])
            f_px = float(fl["px"])
            f_qty = float(fl["qty"])
            f_fee = float(fl["fee_usd"])
            f_dt = fl["fill_ts"]
            rest_info = self.router.get_resting_snapshot().get(cloid) if cloid else None
            if rest_info is None and cloid:
                with transaction() as conn:
                    row = conn.execute("SELECT reduce_only, strategy FROM hl_order_intents WHERE cloid = %s", (cloid,)).fetchone()
                rest_info = dict(row) if row else {}
            rest_info = rest_info or {}
            red_only = bool(rest_info.get("reduce_only", str(fl.get("dir") or "").lower().startswith("close")))
            strat = str(rest_info.get("strategy") or fl.get("dir") or "live_fill")
            meta = self._pending_rules_meta.get(cloid) if (cloid and not red_only) else None
            stop_px = None
            tp_px = None
            due_at = None
            detail_extra = None
            if meta is not None:
                stop_px, tp1_px, tp2_px = _reanchor_sl_tp(
                    side, f_px, float(meta["atr7"]), float(meta["stop_px"]),
                    raw_ref_px=meta.get("ref_px"), sl_frac=meta.get("sl_frac"),
                )
                tp_px = tp2_px
                due_at = meta["due_at"]
                strat = str(meta.get("strategy") or strat)
                detail_extra = {
                    "rules_managed": True, "playbook": meta["playbook"], "entry_reasons": meta["entry_reasons"],
                    "tp1_px": tp1_px, "tp2_px": tp2_px, "tp1_hit": False, "tp2_hit": False,
                    "aoc_added": False, "orig_qty": f_qty, "orig_entry_px": f_px,
                    "atr7": float(meta["atr7"]), "checklist": meta.get("checklist") or {},
                }
                for ek in ("fly_managed", "scored_ts", "channel", "sl_frac", "teacher_prior", "x_sweet", "x_bitter", "x_ctx", "sweet_score", "bitter_score", "net_score", "threshold"):
                    if ek in meta:
                        detail_extra[ek] = meta[ek]
            res = self._ingest_fill(
                {
                    "tid": fl["tid"],
                    "cloid": cloid or None,
                    "oid": fl.get("oid"),
                    "asset": coin,
                    "side": side,
                    "qty": f_qty,
                    "px": f_px,
                    "fee_usd": f_fee,
                    "closed_pnl": fl.get("closed_pnl"),
                    "reduce_only": red_only,
                    "strategy": strat,
                    "fill_ts": f_dt,
                    "source": "ws_fill",
                },
                stop_px=stop_px,
                tp_px=tp_px,
                due_at=due_at,
                strategy=strat,
                detail_extra=detail_extra,
                close_reason=strat or "ws_fill_close",
                is_final=False,
            )
            if res.get("applied"):
                n_fills += 1

        n_fund = 0
        for fd in ws_fundings:
            if self._apply_funding_entry(fd["key"], fd["asset"], fd["usdc"], fd["ts_ms"]):
                n_fund += 1

        n_shadow = self._drain_shadow_trade_queue()
        return {"order_updates": n_upds, "fills": n_fills, "fundings": n_fund, "shadow_fills": n_shadow}

    def _reconcile_live_now(self, now: datetime | None = None) -> dict:
        """Drain live fills/funding, snapshot 0s-stale mark-to-market ledger equity, and reconcile against Hyperliquid."""
        self._drain_ws_queues()
        self._drain_live_fills()
        self._sync_live_funding()
        fresh_vs = None
        try:
            fresh_vs = sync_venue_state(fetch_l2=False, vault_address=self.router.vault_address)
        except Exception as e:
            log.warning("hl_engine[%s] reconcile venue sync failed: %s", self.book, e)
        if fresh_vs is not None:
            mark_pxs = {
                a: float(spec.mark_px)
                for a, spec in fresh_vs.assets.items()
                if math.isfinite(spec.mark_px) and spec.mark_px > 0
            }
            self._snapshot_equity(now or datetime.now(timezone.utc), mark_pxs)
            if self.state is not None:
                self.state.account = fresh_vs.account
            rec = reconcile_live_account(fresh_vs, book=self.book, fetch_fresh=False)
        else:
            rec = reconcile_live_account(self.state, book=self.book, fetch_fresh=True)
        self._last_recon_ok = bool(rec.get("ok"))
        return rec

    def _on_ws_reconnect(self) -> None:
        if not self.live_mode:
            return
        log.info("hl_engine[%s] WS reconnected — flagging REST catch-up for main loop", self.book)
        self._reconnect_pending.set()

    def _drain_reconnect_if_pending(self, now: datetime | None = None) -> bool:
        """Execute WS-reconnect REST catch-up strictly on the main engine loop thread."""
        if not self.live_mode or not self._reconnect_pending.is_set():
            return False
        self._reconnect_pending.clear()
        log.info("hl_engine[%s] running scheduled WS-reconnect REST catch-up on main loop", self.book)
        try:
            self.router.reconcile_pending_intents()
            self._reconcile_live_now(now=now)
            return True
        except Exception as e:
            log.warning("hl_engine[%s] reconnect catch-up failed: %s", self.book, e)
            self._last_recon_ok = False
            return False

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
            if not self.live_mode and self.router.has_resting_for(t.asset):
                with self._ws_event_lock:
                    self._shadow_trade_queue.append((
                        str(t.asset).upper(),
                        float(t.px),
                        float(t.sz),
                        str(getattr(t, "tid", "") or ""),
                        int(getattr(t, "recv_ts_ms", 0) or int(time.time() * 1000)),
                    ))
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
        self.state = sync_venue_state(fetch_l2=True, vault_address=self.router.vault_address)
        assets = self.required_ws_assets(extra_assets)
        with transaction() as conn:
            persist_universe(conn, self.state)
        if self.live_mode:
            seeded = self.seed_live_equity_if_empty()
            for a in set(self.open_pos) | set(self.state.eligible_assets or []):
                self._ensure_asset_leverage(a)
            self._drain_live_fills(start_ms=self._last_fill_sync_ms if seeded else None)
            self._sync_live_funding(start_ms=self._last_funding_sync_ms if seeded else None)
        if self.ws is None:
            self.ws = HLWebSocketFeed(
                assets,
                hl_coin_map=self.state.hl_coin_map,
                wallet=self.router.effective_account,
                vault_address=self.router.vault_address,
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
            for a, _ in self._open_pos_snapshot():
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
        """Write 1m summary rows to ``hl_bars`` and Parquet; return fresh WS mid prices map.

        Strictly omits degraded, stale, or zero-tick assets so stale prices are NEVER carried forward as
        synthetic flat bars into ``ws_mids`` or ``hl_bars``.
        """
        mids: dict[str, float] = {}
        if self.ws is None or self.state is None:
            return mids
        now_ms = now.timestamp() * 1000.0
        now_mono_ms = time.monotonic() * 1000.0
        m_dt = now.replace(second=0, microsecond=0)
        with transaction() as conn:
            for a, st in list(self.ws.states.items()):
                with self._bar_lock:
                    bar_vol = float(self._bar_vol.pop(a, 0.0))
                    bar_buy = float(self._bar_buy_vol.pop(a, 0.0))
                    bar_sell = float(self._bar_sell_vol.pop(a, 0.0))
                    bar_liq_b = float(self._bar_liq_buy.pop(a, 0.0))
                    bar_liq_s = float(self._bar_liq_sell.pop(a, 0.0))
                    bar_nt = int(self._bar_trades.pop(a, 0))
                if st.degraded or st.is_stale(now_ms, stale_ms=config.HL_STALE_MS, now_mono_ms=now_mono_ms):
                    continue
                cur_seq = int(getattr(st, "tick_seq", 0))
                prev_seq = self._last_flushed_tick_seq.get(a)
                if (cur_seq == 0 and bar_nt == 0) or (prev_seq is not None and cur_seq == prev_seq and bar_nt == 0):
                    # Zero real ticks observed during this bar -> mark stale/omit instead of faking a flat bar
                    continue
                m = st.metrics(sar_notional_usd=max(1000.0, self.cap * 0.25))
                mid = m["mid"]
                if not math.isfinite(mid) or mid <= 0:
                    continue
                self._last_flushed_tick_seq[a] = cur_seq
                mids[a] = mid
                cex_mid, cex_lag, _n = st.cex_median_mid(now_ms, stale_ms=config.HL_STALE_MS, now_mono_ms=now_mono_ms)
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
        for a, pos in self._open_pos_snapshot():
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
        self._drain_reconnect_if_pending(now)
        self._drain_ws_queues()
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
            self.day_start_eq = max(self._equity(mark_mids), 1.0)
            self.last_day = now.date()
            if self.kill.tier > 0:
                log.info(
                    "hl_engine[%s] observed circuit 5 reset (%s); resetting in-memory kill switch and rebasing day_start_eq=$%.2f",
                    self.book, cur_reset, self.day_start_eq,
                )
                self.kill.reset()
            else:
                log.info(
                    "hl_engine[%s] observed circuit 5 reset (%s); rebasing day_start_eq=$%.2f",
                    self.book, cur_reset, self.day_start_eq,
                )
            with transaction() as conn:
                self._persist_cursor(conn)
        self.router.expire_resting(self._alo_ttl_s(), live_broadcast=self.live_mode)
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
        is_live_book = bool(self.live_mode or self.book == LIVE_BOOK)
        with transaction() as conn:
            for det, tier, met, thr, msg in events:
                persist_drift_event(conn, self.book, det, tier, met, thr, msg, pause_circuit=is_live_book)
            if ws_stable and not ws_hold_active and is_live_book:
                auto_resumed = maybe_auto_resume_ws_pause(conn, book=self.book)
            self._settle_hourly_funding(conn, now, mark_mids)
            update_due_markouts(conn, self.book, mark_mids, now)
            self._persist_cursor(conn)
            # Keep open positions' mark_px fresh even between hourly funding settlements
            for a, pos in self._open_pos_snapshot():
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
            if self.live_mode or self.book == LIVE_BOOK:
                with transaction() as conn:
                    _trip_hl_kill_switch(
                        conn,
                        reason=self.kill.reason,
                        wealth=cur_eq,
                        peak=max(self.day_start_eq, self.cap),
                        book=self.book,
                    )
            else:
                log.warning(
                    "hl_engine[%s] shadow book hit Tier-3 drawdown (%s); flattening shadow book without tripping live Circuit 5",
                    self.book, self.kill.reason,
                )
            self.flatten_all(mark_mids, reason=self.kill.reason)
            self._snapshot_equity(now, mark_mids)
            return

        # Cancel ALL resting orders on Tier-2 drawdown, drift pause, WS-drop, or operator pause
        has_drift_pause = any(tier >= 2 for _, tier, _, _, _ in events)
        should_cancel_resting = (self.kill.tier >= 2) or has_drift_pause or (not ws_ok) or ws_hold_active or paused
        if should_cancel_resting:
            if not self._orders_cancelled_for_pause or bool(self.router.get_resting_snapshot()):
                cancel_reason = (
                    "tier2_drawdown_or_drift" if (self.kill.tier >= 2 or has_drift_pause)
                    else ("ws_drop" if (not ws_ok or ws_hold_active) else "operator_pause")
                )
                self.cancel_all_orders(reason=cancel_reason)
                self._orders_cancelled_for_pause = True
        else:
            self._orders_cancelled_for_pause = False

        # Process strict trade-through shadow Alo fills first (zero phantom zero-cost fills)
        if not self.live_mode:
            self._process_shadow_alo_fills(mark_mids)

        # Close positions past due_at or stop/TP1->BE/TP2->TP1 using WS mids with REST fallback
        for a, pos in self._open_pos_snapshot():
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
            div_bps = _cex_or_oracle_div_bps(mid, st, now_ms)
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
            if res.get("state") in ("filled", "partial"):
                f_px = float(res.get("avg_fill_px") or lim_px)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                if f_qty <= 1e-12:
                    continue
                stop_dist = max(0.015, 2.5 * sigma_bps * 1e-4)
                stop_px = f_px * (1.0 - stop_dist if order_side > 0 else 1.0 + stop_dist)
                tp_px = f_px * (1.0 + stop_dist * 1.6 if order_side > 0 else 1.0 - stop_dist * 1.6)
                due_at = now + timedelta(minutes=self.model.horizon_bars * bar_minutes)
                ing = self._ingest_fill(
                    {
                        "tid": f"http:{res['cloid']}",
                        "cloid": res["cloid"],
                        "oid": res.get("oid"),
                        "asset": a,
                        "side": order_side,
                        "qty": f_qty,
                        "px": f_px,
                        "fee_usd": f_fee,
                        "reduce_only": False,
                        "fill_ts": now,
                        "source": "http_submit",
                    },
                    stop_px=stop_px,
                    tp_px=tp_px,
                    due_at=due_at,
                    strategy="hl_v2_combo",
                    decision_mid=mid,
                    modeled_cost_bps=intent.expected_cost_bps,
                )
                if ing.get("applied") or ing.get("reason") in ("already_applied_by_ws_or_recovery", "duplicate_tid"):
                    cum_gross, cum_beta, eq = self._portfolio_exposures(mark_mids)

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
            for a, pos in self._open_pos_snapshot()
        }
        now_ms = now.timestamp() * 1000.0
        # 1. Close flipped or zero targets first (reduceOnly; uses mark_mids fallback so low-vol coins stay closable!)
        for a, pos in self._open_pos_snapshot():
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
                trim_qty = format_size(min(cur_qty, abs(dw) * eq / mid), spec.sz_decimals, reduce_only=True)
                rem_est = sub_size(cur_qty, trim_qty, sz_decimals=spec.sz_decimals)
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
                    ex_px = float(res.get("avg_fill_px") or mid)
                    f_qty = float(res.get("filled_qty") or trim_qty)
                    ex_fee = float(res.get("fee_usd") or 0.0)
                    if f_qty > 0:
                        ing = self._ingest_fill(
                            {
                                "tid": f"http:{res['cloid']}",
                                "cloid": res["cloid"],
                                "oid": res.get("oid"),
                                "asset": a,
                                "side": side,
                                "qty": f_qty,
                                "px": ex_px,
                                "fee_usd": ex_fee,
                                "reduce_only": True,
                                "fill_ts": now,
                                "source": "http_submit",
                            },
                            strategy=f"{strategy}_trim",
                            close_reason=f"{strategy}_trim_close",
                            decision_mid=mid,
                            modeled_cost_bps=self.state.account.taker_fee * 1e4,
                        )
                        if ing.get("applied") or ing.get("reason") in ("already_applied_by_ws_or_recovery", "duplicate_tid"):
                            cum_gross, cum_beta, eq = self._portfolio_exposures(mark_mids)
                            rem_qty = float(ing.get("rem_qty") or 0.0)
                            if ing.get("applied") and (not ing.get("closed")) and rem_qty > 0 and rem_qty * ex_px < MIN_NOTIONAL_USD:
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
            div_bps = _cex_or_oracle_div_bps(mid, st, now_ms)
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
            # Cancel/replace stale same-side resting entry orders on this asset so consecutive bars never stack Alo orders
            still_resting_entry = False
            for r_cloid, r_info in list(self.router.get_resting_snapshot().items()):
                if r_info.get("asset") == a and not r_info.get("reduce_only"):
                    cxl_res = self.router.cancel_by_cloid(
                        int(r_info["asset_idx"]), r_cloid, urgent=True, live_broadcast=self.live_mode,
                    )
                    if not cxl_res.get("ok"):
                        still_resting_entry = True
            if still_resting_entry:
                log.warning("hl_engine[%s] skipping %s rebalance submit: failed to cancel stale resting order", self.book, a)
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
                f_px = float(res.get("avg_fill_px") or lim_px)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                if f_qty <= 0:
                    continue
                stop_dist = max(stop_floor, 2.5 * sigma_h)
                stop_px = f_px * (1.0 - stop_dist if order_side > 0 else 1.0 + stop_dist)
                due_at = now + timedelta(days=max_hold_days)
                ing = self._ingest_fill(
                    {
                        "tid": f"http:{res['cloid']}",
                        "cloid": res["cloid"],
                        "oid": res.get("oid"),
                        "asset": a,
                        "side": order_side,
                        "qty": f_qty,
                        "px": f_px,
                        "fee_usd": f_fee,
                        "reduce_only": False,
                        "fill_ts": now,
                        "source": "http_submit",
                    },
                    stop_px=stop_px,
                    due_at=due_at,
                    strategy=strategy,
                    decision_mid=mid,
                    modeled_cost_bps=intent.expected_cost_bps,
                )
                if ing.get("applied") or ing.get("reason") in ("already_applied_by_ws_or_recovery", "duplicate_tid"):
                    cum_gross, cum_beta, eq = self._portfolio_exposures(mark_mids)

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
            for a, pos in self._open_pos_snapshot()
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

    def _process_shadow_alo_fills(self, mark_mids: dict[str, float]) -> None:
        fills = self.router.fill_shadow_resting(mark_mids, max_age_s=self._alo_ttl_s())
        resting_snap = self.router.get_resting_snapshot()
        for stale_k in list(self._pending_rules_meta):
            if stale_k not in resting_snap and all(fl["cloid"] != stale_k for fl in fills):
                self._pending_rules_meta.pop(stale_k, None)
        for fl in fills:
            a = fl["asset"]
            if fl["reduce_only"] or a in self.open_pos:
                self._pending_rules_meta.pop(fl["cloid"], None)
                continue
            if fl["cloid"] not in self._pending_rules_meta:
                continue
            self._apply_shadow_fill_with_meta(
                fl,
                fill_id=f"shadow_alo:{fl['cloid']}",
                fill_ts=fl["fill_ts"],
                decision_mid=float(fl["fill_px"]),
                is_final=True,
                source="shadow_alo",
            )

    def _partial_exit_rules(self, asset: str, mid: float, now: datetime, *, frac: float, reason: str,
                            move_sl_be: bool = False, move_sl_to: float | None = None) -> None:
        with self._state_lock:
            pos = self.open_pos.get(asset)
        if not pos or self.state is None or asset not in self.state.assets:
            return
        spec = self.state.assets[asset]
        side = -int(pos["side"])
        cur_qty = float(pos["qty"])
        q_part = format_size(cur_qty * frac, spec.sz_decimals, reduce_only=True)
        rem_est = sub_size(cur_qty, q_part, sz_decimals=spec.sz_decimals)
        if cur_qty > 0 and (rem_est <= 1e-12 or rem_est * mid < MIN_NOTIONAL_USD):
            self._close_position(asset, mid, now, reason=reason)
            return
        if q_part <= 0 or q_part * mid < MIN_NOTIONAL_USD:
            return
        bid_q, ask_q = self._book_bid_ask(asset, mid)
        lim_px = format_price(mid * (1.002 if side > 0 else 0.998), spec.sz_decimals, rounding="up" if side > 0 else "down")
        intent = OrderIntent(
            book=self.book, run_id=self.run_id, asset=asset, asset_idx=spec.asset_idx,
            sz_decimals=spec.sz_decimals, side=side, qty=q_part, limit_px=lim_px,
            tif="Ioc", reduce_only=True, strategy=f"rules_{reason}",
            signal_ts_ms=int(now.timestamp() * 1000), seq=self._next_seq(),
        )
        res = self.router.submit(
            intent, best_bid=bid_q, best_ask=ask_q,
            maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
            live_broadcast=self.live_mode,
        )
        if res.get("state") not in ("filled", "partial"):
            return
        ex_px = float(res.get("avg_fill_px") or mid)
        f_qty = float(res.get("filled_qty") or q_part)
        if f_qty <= 1e-12:
            return
        ex_fee = float(res.get("fee_usd") or 0.0)
        ing = self._ingest_fill(
            {
                "tid": f"http:{res['cloid']}",
                "cloid": res["cloid"],
                "oid": res.get("oid"),
                "asset": asset,
                "side": side,
                "qty": f_qty,
                "px": ex_px,
                "fee_usd": ex_fee,
                "reduce_only": True,
                "fill_ts": now,
                "source": "http_submit",
            },
            strategy=f"rules_{reason}",
            close_reason=reason,
            decision_mid=mid,
            modeled_cost_bps=self.state.account.taker_fee * 1e4,
            move_sl_be=move_sl_be,
            move_sl_to=move_sl_to,
            mark_tp1=(reason == "tp1"),
            mark_tp2=(reason == "tp2"),
        )
        if ing.get("applied") and (not ing.get("closed")):
            rem_qty = float(ing.get("rem_qty") or 0.0)
            if rem_qty > 0 and rem_qty * ex_px < MIN_NOTIONAL_USD:
                log.warning("hl_engine[%s] rules_%s left < $%.0f dust on %s (%.8g @ %.6g); closing via reduceOnly",
                            self.book, reason, MIN_NOTIONAL_USD, asset, rem_qty, ex_px)
                self._close_position(asset, ex_px, now, reason=f"{reason}_dust")

    def _evaluate_rules_step(self, now: datetime, ws_mids: dict[str, float], mark_mids: dict[str, float], daily_loss_pct: float) -> None:
        """Run deterministic Go/No-Go checklists, exits, runner trails, winner-only AOC, and maker-first Alo entries."""
        assert isinstance(self.model, HLV2RulesModel) and self.state is not None and self.ws is not None
        tf = self.model.timeframe
        bar_s = 900 if tf == "15min" else (14400 if tf == "4h" else 86400)
        key = int(now.timestamp()) // bar_s
        expected_bar_ts = datetime.fromtimestamp((key - 1) * bar_s, timezone.utc).isoformat()
        if self._last_rules_key == key and self._last_rules_bar_ts is not None and self._last_rules_bar_ts >= expected_bar_ts:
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
        bar_ts = str(meta.get("bar_ts") or "")
        if bar_ts and self._last_rules_bar_ts == bar_ts:
            # Late hl_bars flush: latest completed bar has not advanced yet — retry on next minute without skipping bar!
            return
        if bar_ts:
            self._last_rules_bar_ts = bar_ts
        if not bar_ts or bar_ts >= expected_bar_ts:
            self._last_rules_key = key
        with transaction() as conn:
            self._persist_cursor(conn)
            _save_ui_json(conn, _state_key("checklists", self.book), {"updated_at": now.isoformat(), "timeframe": tf, "bar_ts": meta["bar_ts"], "items": decs})

        m_kelly = float(getattr(self.model, "kelly_frac", config.HL_KELLY_FRAC))
        m_max_asset = float(getattr(self.model, "max_asset_w", config.HL_MAX_ASSET_FRAC))
        m_max_gross = float(getattr(self.model, "max_gross_lev", config.HL_MAX_GROSS_LEV))
        m_max_beta = float(getattr(self.model, "max_abs_beta", config.HL_MAX_ABS_BETA))
        m_cvar_lim = float(getattr(self.model, "cvar_99_limit", config.HL_CVAR_99_LIMIT))

        cov_cols, cur_cov, cur_betas, bars_per_day = _panel_cov_and_betas(panel, self.model.assets, tf)
        col_idx = {c: idx_c for idx_c, c in enumerate(cov_cols)}
        self._last_betas = {c: float(cur_betas[idx_c]) for idx_c, c in enumerate(cov_cols)}
        gross_now, cur_beta, eq = self._portfolio_exposures(mark_mids)
        now_ms = now.timestamp() * 1000.0

        def _apply_cvar_cap(asset_name: str, side_s: int, cand_w: float, add_on: bool = False) -> float:
            if asset_name not in col_idx or cand_w <= 0.0:
                return cand_w
            w_exist = np.zeros(len(cov_cols), dtype=np.float64)
            for aa, pp in self._open_pos_snapshot():
                if aa in col_idx:
                    px_a = mark_mids.get(aa) or float(pp.get("mark_px") or pp["entry_px"])
                    w_exist[col_idx[aa]] = int(pp["side"]) * float(pp["qty"]) * px_a / max(eq, 1.0)
            j_c = col_idx[asset_name]
            if not add_on:
                w_exist[j_c] = 0.0
            eff_w = solve_cvar99_weight(
                w_exist, j_c, side_s, cand_w, cur_cov,
                bars_per_day=bars_per_day, cvar_99_limit=m_cvar_lim,
            )
            w_after = w_exist.copy()
            w_after[j_c] += side_s * eff_w
            _gl, nb, cv_f = portfolio_risk_metrics(w_after, cur_cov, bars_per_day=bars_per_day, betas=cur_betas)
            self._last_net_beta = nb
            self._last_cvar_99_usd = cv_f * eq
            return eff_w

        # 1. Manage existing positions: tighten runner trail, check deterministic invalidations, winner-only AOC
        for a, pos in self._open_pos_snapshot():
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
                gross_now, cur_beta, eq = self._portfolio_exposures(mark_mids)
                continue
            # Winner-only Add-On Candle (AOC): strictly AFTER TP1 hit & unrealized > 0 (never martingale!)
            if self.model.use_aoc and detail.get("tp1_hit") and (not detail.get("aoc_added")) and (s * (mid - float(pos["entry_px"])) > 0):
                aoc_ok = bool(d.get("aoc_long")) if s > 0 else bool(d.get("aoc_short"))
                if aoc_ok and a in ws_mids and a in self.state.assets:
                    spec = self.state.assets[a]
                    cur_w_a = (float(pos["qty"]) * mid) / max(eq, 1.0)
                    raw_add_q = min(float(pos["qty"]) * 0.5, float(detail.get("orig_qty") or pos["qty"]) * 0.5)
                    add_w = min(
                        (raw_add_q * mid) / max(eq, 1.0),
                        max(0.0, m_max_asset - cur_w_a),
                        m_max_asset * 0.5,
                        max(0.0, m_max_gross - gross_now),
                    )
                    add_w = clip_weight_with_beta(add_w, s, cur_beta, float(self._last_betas.get(a, 1.0)), m_max_beta)
                    add_w = _apply_cvar_cap(a, s, add_w, add_on=True)
                    liq_px = self._estimated_or_live_liq_px(a, s, mid)
                    rv_aoc = check_order_risk(
                        asset=a, target_weight=s * (cur_w_a + add_w), cur_signed_qty=s * float(pos["qty"]),
                        entry_px=float(pos["entry_px"]), mark_px=mid, liq_px=liq_px,
                        sigma_jump=max(float(d.get("atr7") or mid * 0.01) / mid, 0.01),
                        daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                        kill_tier=self.kill.tier, max_asset_frac=m_max_asset, cur_weight=s * cur_w_a,
                    )
                    if not rv_aoc.allowed:
                        continue
                    eff_add_w = max(0.0, abs(rv_aoc.clipped_weight) - cur_w_a)
                    add_q = format_size((eff_add_w * eq) / mid, spec.sz_decimals)
                    if add_q > 0 and add_q * mid >= MIN_NOTIONAL_USD:
                        lim_px = format_price(mid * (1.0015 if s > 0 else 0.9985), spec.sz_decimals, rounding="up" if s > 0 else "down")
                        intent = OrderIntent(
                            book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                            sz_decimals=spec.sz_decimals, side=s, qty=add_q, limit_px=lim_px,
                            tif="Ioc", reduce_only=False, strategy=f"{self.model.family}_aoc",
                            signal_ts_ms=int(now_ms), seq=self._next_seq(),
                        )
                        res = self.router.submit(intent, best_bid=mid, best_ask=mid, maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee, live_broadcast=self.live_mode)
                        if res.get("state") in ("filled", "partial"):
                            f_px = float(res.get("avg_fill_px") or mid)
                            f_q = float(res.get("filled_qty") or add_q)
                            f_fee = float(res.get("fee_usd") or 0.0)
                            if f_q <= 1e-12:
                                continue
                            ing = self._ingest_fill(
                                {
                                    "tid": f"http:{res['cloid']}",
                                    "cloid": res["cloid"],
                                    "oid": res.get("oid"),
                                    "asset": a,
                                    "side": s,
                                    "qty": f_q,
                                    "px": f_px,
                                    "fee_usd": f_fee,
                                    "reduce_only": False,
                                    "fill_ts": now,
                                    "source": "http_submit",
                                },
                                strategy=f"{self.model.family}_aoc",
                                mark_aoc=True,
                            )
                            if ing.get("applied") or ing.get("reason") in ("already_applied_by_ws_or_recovery", "duplicate_tid"):
                                gross_now, cur_beta, eq = self._portfolio_exposures(mark_mids)

        # 2. New GO entries (maker-first Alo passive limits, zero martingale, model half-Kelly + beta + CVaR99 + liq caps)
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
            room = max(0.0, m_max_gross - gross_now)
            if room < 0.03:
                continue
            risk_w = min(m_max_asset, (m_kelly * 0.04 / atr_frac) * float(d["score"]), room)
            risk_w = clip_weight_with_beta(risk_w, side, cur_beta, float(self._last_betas.get(a, 1.0)), m_max_beta)
            if risk_w < 0.03:
                continue
            risk_w = _apply_cvar_cap(a, side, risk_w, add_on=False)
            if risk_w < 0.03:
                continue
            liq_px = self._estimated_or_live_liq_px(a, side, mid)
            rv = check_order_risk(
                asset=a, target_weight=side * risk_w, cur_signed_qty=0.0, entry_px=mid, mark_px=mid,
                liq_px=liq_px, sigma_jump=max(atr_frac, 0.01),
                daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                kill_tier=self.kill.tier, max_asset_frac=m_max_asset,
            )
            if not rv.allowed:
                continue
            qty = format_size(abs(rv.clipped_weight) * eq / mid, spec.sz_decimals)
            if qty <= 0 or qty * mid < MIN_NOTIONAL_USD:
                continue
            m = st.metrics(sar_notional_usd=max(1000.0, qty * mid))
            use_alo = bool(self.model.use_maker)
            lim_px = format_price(m["bid"] if side > 0 else m["ask"], spec.sz_decimals, rounding="down" if side > 0 else "up") if use_alo else format_price(mid * (1.0015 if side > 0 else 0.9985), spec.sz_decimals, rounding="up" if side > 0 else "down")
            tif = "Alo" if use_alo else "Ioc"
            # Cancel/replace stale resting entry order on this asset before submitting fresh bar entry
            still_resting_entry = False
            for r_cloid, r_info in list(self.router.get_resting_snapshot().items()):
                if r_info.get("asset") == a and not r_info.get("reduce_only"):
                    cxl_res = self.router.cancel_by_cloid(
                        int(r_info["asset_idx"]), r_cloid, urgent=True, live_broadcast=self.live_mode,
                    )
                    if not cxl_res.get("ok"):
                        still_resting_entry = True
            if still_resting_entry:
                continue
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
                "ref_px": float(mid), "atr7": float(d["atr7"]), "due_at": due_at, "checklist": d.get("checklist") or {},
            }
            if res.get("state") == "acked":
                self._pending_rules_meta[res["cloid"]] = rules_meta
            elif res.get("state") in ("filled", "partial"):
                if res.get("state") == "partial":
                    self._pending_rules_meta[res["cloid"]] = rules_meta
                f_px = float(res.get("avg_fill_px") or mid)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                if f_qty <= 1e-12:
                    continue
                stop_px_a, tp1_px_a, tp2_px_a = _reanchor_sl_tp(
                    side, f_px, float(d["atr7"]), float(d["stop_px"]), raw_ref_px=mid,
                )
                detail = {
                    "rules_managed": True, "fees_total_usd": round(f_fee, 6), "trims": [],
                    "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                    "playbook": d["playbook"], "entry_reasons": d["entry_reasons"],
                    "tp1_px": tp1_px_a, "tp2_px": tp2_px_a, "tp1_hit": False, "tp2_hit": False,
                    "aoc_added": False, "orig_qty": f_qty, "orig_entry_px": f_px, "atr7": float(d["atr7"]), "checklist": d.get("checklist") or {},
                }
                ing = self._ingest_fill(
                    {
                        "tid": f"http:{res['cloid']}",
                        "cloid": res["cloid"],
                        "oid": res.get("oid"),
                        "asset": a,
                        "side": side,
                        "qty": f_qty,
                        "px": f_px,
                        "fee_usd": f_fee,
                        "reduce_only": False,
                        "fill_ts": now,
                        "source": "http_submit",
                    },
                    stop_px=stop_px_a,
                    tp_px=tp2_px_a,
                    due_at=due_at,
                    strategy=rules_meta["strategy"],
                    detail_extra=detail,
                    decision_mid=mid,
                    modeled_cost_bps=self.state.account.taker_fee * 1e4,
                )
                if ing.get("applied") or ing.get("reason") in ("already_applied_by_ws_or_recovery", "duplicate_tid"):
                    gross_now, cur_beta, eq = self._portfolio_exposures(mark_mids)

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
        expected_bar_ts = datetime.fromtimestamp((key - 1) * bar_s, timezone.utc).isoformat()
        if self._last_fly_key == key and self._last_fly_bar_ts is not None and self._last_fly_bar_ts >= expected_bar_ts:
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
        bar_ts = str(meta.get("bar_ts") or "")
        if bar_ts and self._last_fly_bar_ts == bar_ts:
            # Late hl_bars flush: latest completed bar has not advanced yet — retry on next minute without skipping bar!
            return
        if bar_ts:
            self._last_fly_bar_ts = bar_ts
        if not bar_ts or bar_ts >= expected_bar_ts:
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

        m_kelly = float(getattr(self.model, "kelly_frac", config.HL_KELLY_FRAC))
        m_max_asset = float(getattr(self.model, "max_asset_w", config.HL_MAX_ASSET_FRAC))
        m_max_gross = float(getattr(self.model, "max_gross_lev", config.HL_MAX_GROSS_LEV))
        m_max_beta = float(getattr(self.model, "max_abs_beta", config.HL_MAX_ABS_BETA))
        m_cvar_lim = float(getattr(self.model, "cvar_99_limit", config.HL_CVAR_99_LIMIT))

        cov_cols, cur_cov, cur_betas, bars_per_day = _panel_cov_and_betas(panel, self.model.assets, tf)
        col_idx = {c: idx_c for idx_c, c in enumerate(cov_cols)}
        self._last_betas = {c: float(cur_betas[idx_c]) for idx_c, c in enumerate(cov_cols)}
        gross_now, cur_beta, eq = self._portfolio_exposures(mark_mids)
        now_ms = now.timestamp() * 1000.0

        def _apply_cvar_cap(asset_name: str, side_s: int, cand_w: float, add_on: bool = False) -> float:
            if asset_name not in col_idx or cand_w <= 0.0:
                return cand_w
            w_exist = np.zeros(len(cov_cols), dtype=np.float64)
            for aa, pp in self._open_pos_snapshot():
                if aa in col_idx:
                    px_a = mark_mids.get(aa) or float(pp.get("mark_px") or pp["entry_px"])
                    w_exist[col_idx[aa]] = int(pp["side"]) * float(pp["qty"]) * px_a / max(eq, 1.0)
            j_c = col_idx[asset_name]
            if not add_on:
                w_exist[j_c] = 0.0
            eff_w = solve_cvar99_weight(
                w_exist, j_c, side_s, cand_w, cur_cov,
                bars_per_day=bars_per_day, cvar_99_limit=m_cvar_lim,
            )
            w_after = w_exist.copy()
            w_after[j_c] += side_s * eff_w
            _gl, nb, cv_f = portfolio_risk_metrics(w_after, cur_cov, bars_per_day=bars_per_day, betas=cur_betas)
            self._last_net_beta = nb
            self._last_cvar_99_usd = cv_f * eq
            return eff_w

        # 1. Manage open positions (tighten runner trail, deterministic invalidation exit, directional winner-only AOC)
        for a, pos in self._open_pos_snapshot():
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
                gross_now, cur_beta, eq = self._portfolio_exposures(mark_mids)
                continue
            aoc_flag = bool(d.get("aoc_long" if s > 0 else "aoc_short", d.get("aoc_ok", False)))
            if self.model.use_aoc and detail.get("tp1_hit") and (not detail.get("aoc_added")) and (s * (mid - float(pos["entry_px"])) > 0) and aoc_flag:
                if a in ws_mids and a in self.state.assets:
                    spec = self.state.assets[a]
                    cur_w_a = (float(pos["qty"]) * mid) / max(eq, 1.0)
                    raw_add_q = min(float(pos["qty"]) * 0.5, float(detail.get("orig_qty") or pos["qty"]) * 0.5)
                    add_w = min(
                        (raw_add_q * mid) / max(eq, 1.0),
                        max(0.0, m_max_asset - cur_w_a),
                        m_max_asset * 0.5,
                        max(0.0, m_max_gross - gross_now),
                    )
                    add_w = clip_weight_with_beta(add_w, s, cur_beta, float(self._last_betas.get(a, 1.0)), m_max_beta)
                    add_w = _apply_cvar_cap(a, s, add_w, add_on=True)
                    liq_px = self._estimated_or_live_liq_px(a, s, mid)
                    rv_aoc = check_order_risk(
                        asset=a, target_weight=s * (cur_w_a + add_w), cur_signed_qty=s * float(pos["qty"]),
                        entry_px=float(pos["entry_px"]), mark_px=mid, liq_px=liq_px,
                        sigma_jump=max(float(d.get("atr7") or mid * 0.01) / mid, 0.01),
                        daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                        kill_tier=self.kill.tier, max_asset_frac=m_max_asset, cur_weight=s * cur_w_a,
                    )
                    if not rv_aoc.allowed:
                        continue
                    eff_add_w = max(0.0, abs(rv_aoc.clipped_weight) - cur_w_a)
                    add_q = format_size((eff_add_w * eq) / mid, spec.sz_decimals)
                    if add_q > 0 and add_q * mid >= MIN_NOTIONAL_USD:
                        lim_px = format_price(mid * (1.0015 if s > 0 else 0.9985), spec.sz_decimals, rounding="up" if s > 0 else "down")
                        intent = OrderIntent(
                            book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                            sz_decimals=spec.sz_decimals, side=s, qty=add_q, limit_px=lim_px,
                            tif="Ioc", reduce_only=False, strategy=f"{self.model.family}_aoc",
                            signal_ts_ms=int(now_ms), seq=self._next_seq(),
                        )
                        res = self.router.submit(intent, best_bid=mid, best_ask=mid, maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee, live_broadcast=self.live_mode)
                        if res.get("state") in ("filled", "partial"):
                            f_px = float(res.get("avg_fill_px") or mid)
                            f_q = float(res.get("filled_qty") or add_q)
                            f_fee = float(res.get("fee_usd") or 0.0)
                            if f_q <= 1e-12:
                                continue
                            ing = self._ingest_fill(
                                {
                                    "tid": f"http:{res['cloid']}",
                                    "cloid": res["cloid"],
                                    "oid": res.get("oid"),
                                    "asset": a,
                                    "side": s,
                                    "qty": f_q,
                                    "px": f_px,
                                    "fee_usd": f_fee,
                                    "reduce_only": False,
                                    "fill_ts": now,
                                    "source": "http_submit",
                                },
                                strategy=f"{self.model.family}_aoc",
                                mark_aoc=True,
                            )
                            if ing.get("applied") or ing.get("reason") in ("already_applied_by_ws_or_recovery", "duplicate_tid"):
                                gross_now, cur_beta, eq = self._portfolio_exposures(mark_mids)

        # 2. New Sweet-GO entries (maker-first Alo passive limits, model half-Kelly + beta + CVaR99 + liq caps)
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
            room = max(0.0, m_max_gross - gross_now)
            if room < 0.03:
                continue
            excess = max(0.0, float(d["net_score"]) - float(d["threshold"]))
            conv = min(1.0, max(0.35, 0.35 + excess / 0.20))
            risk_w = min(m_max_asset, (m_kelly * 0.04 / atr_frac) * conv, room)
            risk_w = clip_weight_with_beta(risk_w, side, cur_beta, float(self._last_betas.get(a, 1.0)), m_max_beta)
            if risk_w < 0.03:
                continue
            risk_w = _apply_cvar_cap(a, side, risk_w, add_on=False)
            if risk_w < 0.03:
                continue
            liq_px = self._estimated_or_live_liq_px(a, side, mid)
            rv = check_order_risk(
                asset=a, target_weight=side * risk_w, cur_signed_qty=0.0, entry_px=mid, mark_px=mid,
                liq_px=liq_px, sigma_jump=max(atr_frac, 0.01),
                daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                kill_tier=self.kill.tier, max_asset_frac=m_max_asset,
            )
            if not rv.allowed:
                continue
            qty = format_size(abs(rv.clipped_weight) * eq / mid, spec.sz_decimals)
            if qty <= 0 or qty * mid < MIN_NOTIONAL_USD:
                continue
            m = st.metrics(sar_notional_usd=max(1000.0, qty * mid))
            use_alo = bool(self.model.use_maker)
            lim_px = format_price(m["bid"] if side > 0 else m["ask"], spec.sz_decimals, rounding="down" if side > 0 else "up") if use_alo else format_price(mid * (1.0015 if side > 0 else 0.9985), spec.sz_decimals, rounding="up" if side > 0 else "down")
            # Cancel/replace stale resting entry order on this asset before submitting fresh bar entry
            still_resting_entry = False
            for r_cloid, r_info in list(self.router.get_resting_snapshot().items()):
                if r_info.get("asset") == a and not r_info.get("reduce_only"):
                    cxl_res = self.router.cancel_by_cloid(
                        int(r_info["asset_idx"]), r_cloid, urgent=True, live_broadcast=self.live_mode,
                    )
                    if not cxl_res.get("ok"):
                        still_resting_entry = True
            if still_resting_entry:
                continue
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
                "ref_px": float(mid), "atr7": float(d["atr7"]), "sl_frac": float(d["sl_frac"]), "teacher_prior": float(d.get("teacher_prior") or 0.0), "due_at": due_at,
                "sweet_score": float(d["sweet_score"]), "bitter_score": float(d["bitter_score"]),
                "net_score": float(d["net_score"]), "threshold": float(d["threshold"]),
                "x_sweet": np.asarray(d["x_sweet"], dtype=float).tolist(),
                "x_bitter": np.asarray(d["x_bitter"], dtype=float).tolist(),
                "x_ctx": np.asarray(d["x_ctx"], dtype=float).tolist(),
                "checklist": {k: d[k] for k in ("sweet_score", "bitter_score", "net_score", "threshold", "bitter_max", "exp_bps")},
            }
            if res.get("state") == "acked":
                self._pending_rules_meta[res["cloid"]] = fly_meta
            elif res.get("state") in ("filled", "partial"):
                if res.get("state") == "partial":
                    self._pending_rules_meta[res["cloid"]] = fly_meta
                f_px = float(res.get("avg_fill_px") or mid)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                if f_qty <= 1e-12:
                    continue
                stop_px_a, tp1_px_a, tp2_px_a = _reanchor_sl_tp(
                    side, f_px, float(d["atr7"]), float(d["stop_px"]),
                    raw_ref_px=mid, sl_frac=float(d["sl_frac"]),
                )
                detail = {
                    "rules_managed": True, "fly_managed": True, "fees_total_usd": round(f_fee, 6), "trims": [],
                    "fee_alloc_settled_usd": 0.0, "fund_alloc_settled_usd": 0.0, "trim_fees_settled_usd": 0.0,
                    "playbook": d["channel"], "channel": d["channel"], "scored_ts": meta["bar_ts"],
                    "entry_reasons": d["entry_reasons"], "tp1_px": tp1_px_a, "tp2_px": tp2_px_a,
                    "tp1_hit": False, "tp2_hit": False, "aoc_added": False, "orig_qty": f_qty, "orig_entry_px": f_px,
                    "atr7": float(d["atr7"]), "sl_frac": float(d["sl_frac"]), "teacher_prior": float(fly_meta["teacher_prior"]),
                    "sweet_score": fly_meta["sweet_score"], "bitter_score": fly_meta["bitter_score"],
                    "net_score": fly_meta["net_score"], "threshold": fly_meta["threshold"],
                    "x_sweet": fly_meta["x_sweet"], "x_bitter": fly_meta["x_bitter"], "x_ctx": fly_meta["x_ctx"],
                    "checklist": fly_meta["checklist"],
                }
                ing = self._ingest_fill(
                    {
                        "tid": f"http:{res['cloid']}",
                        "cloid": res["cloid"],
                        "oid": res.get("oid"),
                        "asset": a,
                        "side": side,
                        "qty": f_qty,
                        "px": f_px,
                        "fee_usd": f_fee,
                        "reduce_only": False,
                        "fill_ts": now,
                        "source": "http_submit",
                    },
                    stop_px=stop_px_a,
                    tp_px=tp2_px_a,
                    due_at=due_at,
                    strategy=fly_meta["strategy"],
                    detail_extra=detail,
                    decision_mid=mid,
                    modeled_cost_bps=self.state.account.taker_fee * 1e4,
                )
                if ing.get("applied") or ing.get("reason") in ("already_applied_by_ws_or_recovery", "duplicate_tid"):
                    gross_now, cur_beta, eq = self._portfolio_exposures(mark_mids)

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
            rem_q = format_size(float(pos["qty"]), spec.sz_decimals, reduce_only=True)
            if rem_q <= 1e-12:
                self.open_pos.pop(asset, None)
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
            f_qty = float(res.get("filled_qty") or 0.0)
            if f_qty <= 1e-12:
                continue
            ex_px = float(res.get("avg_fill_px") or mid)
            ex_fee = float(res.get("fee_usd") or 0.0)
            is_partial = sub_size(rem_q, f_qty, sz_decimals=spec.sz_decimals) > 1e-12
            ing = self._ingest_fill(
                {
                    "tid": f"http:{res['cloid']}",
                    "cloid": res["cloid"],
                    "oid": res.get("oid"),
                    "asset": asset,
                    "side": side,
                    "qty": f_qty,
                    "px": ex_px,
                    "fee_usd": ex_fee,
                    "reduce_only": True,
                    "fill_ts": now,
                    "source": "http_submit",
                },
                strategy=f"close_{reason}_partial" if is_partial else f"close_{reason}",
                close_reason=reason,
                decision_mid=mid,
                modeled_cost_bps=self.state.account.taker_fee * 1e4,
                is_final=True,
            )
            if asset not in self.open_pos or ing.get("closed"):
                return
        if asset in self.open_pos:
            msg = f"hl_engine[{self.book}] close_position FAILED after collar escalation for {asset} (reason={reason}, rem_qty={self.open_pos[asset]['qty']})"
            log.critical(msg)
            record_event("error", "hl_engine", msg, {"book": self.book, "asset": asset, "reason": reason})

    def flatten_all(self, mids: dict[str, float], *, reason: str = "tier3_flatten") -> int:
        if self.live_mode:
            res = self.close_all_exchange_positions(mids, reason=reason)
            return int(res.get("closed") or 0)
        self.cancel_all_orders(reason=reason)
        n = 0
        now = datetime.now(timezone.utc)
        for a, pos in self._open_pos_snapshot():
            mid = mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            self._close_position(a, mid, now, reason=reason)
            with self._state_lock:
                still = a in self.open_pos
            if not still:
                n += 1
        return n

    def _equity(self, mids: dict[str, float]) -> float:
        with self._state_lock:
            unrl = 0.0
            for a, pos in self.open_pos.items():
                mark = mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
                unrl += int(pos["side"]) * float(pos["qty"]) * (mark - float(pos["entry_px"]))
            return self.cash + unrl

    def _snapshot_equity(self, now: datetime, mids: dict[str, float]) -> None:
        with self._state_lock:
            unrl = 0.0
            gross = 0.0
            for a, pos in self.open_pos.items():
                mark = mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
                unrl += int(pos["side"]) * float(pos["qty"]) * (mark - float(pos["entry_px"]))
                gross += abs(float(pos["qty"]) * mark)
            eq = self.cash + unrl
            g_lev = gross / max(eq, 1.0)
            cash_snap = self.cash
            real_snap = self.realized
            fees_snap = self.fees
            fund_snap = self.funding
            n_open = len(self.open_pos)
            beta_snap = float(self._last_net_beta)
            cvar_snap = float(self._last_cvar_99_usd)
            kt_snap = self.kill.tier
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
                (self.book, now.replace(second=0, microsecond=0), eq, cash_snap, unrl, real_snap, fees_snap, fund_snap,
                 g_lev, beta_snap, cvar_snap, n_open, kt_snap, self.quota.utilization()),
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
            "n_open": len(self._open_pos_snapshot()),
            "equity_usd": round(self._equity(mark_mids), 2),
            "kill_tier": self.kill.tier,
            "kill_reason": self.kill.reason,
            "quota_util": round(self.quota.utilization(), 3),
            "schedule_cancel": bool(self.state.schedule_cancel_supported) if self.state else False,
            "schedule_cancel_reason": self.state.schedule_cancel_reason if self.state else "",
            "adaptive_alloc": (
                dict(self.model.last_alloc_snapshot)
                if isinstance(self.model, HLV3EnsembleModel) and getattr(self.model, "last_alloc_snapshot", None)
                else (dict(self.model.last_snapshot) if isinstance(self.model, HLV2RulesModel) and getattr(self.model, "last_snapshot", None) else (dict(self.fly_session.last_snapshot) if isinstance(self.model, HLFlyModel) and self.fly_session and self.fly_session.last_snapshot else None))
            ),
            "updated_at": now.isoformat(),
        }

    def _publish_status(self, now: datetime, mids: dict[str, float], *, key: str = STATUS_KEY) -> dict:
        payload = self._status_payload(now, mids)
        with transaction() as conn:
            _save_ui_json(conn, key, payload)
        return payload


def _poll_flatten_request(
    swing: HyperliquidV2Engine,
    intraday: HyperliquidV2Engine,
    mids: dict[str, float],
    fly_eng: HyperliquidV2Engine | None = None,
) -> int:
    """Honor operator flatten requests written to ``ui_settings[FLATTEN_REQUEST_KEY]`` without racing ``hl_engine``.

    In live mode (or when ``exchange_flatten=True``), executes exchange-level ``cancel_all_orders()`` +
    ``close_all_exchange_positions(reduce_only=True)`` directly from live ``clearinghouseState`` regardless of track.
    """
    with transaction() as conn:
        req = _load_ui_json(conn, FLATTEN_REQUEST_KEY)
    if not req or req.get("status") not in (None, "pending"):
        return 0
    target_book = str(req.get("book") or "all")
    reason = str(req.get("reason") or "operator_flatten")
    closed = 0
    errors: list[str] = []
    remaining_positions: dict[str, float] = {}
    mark_sw = swing._resolve_mark_mids(mids)
    mark_in = intraday._resolve_mark_mids(mids)

    live_requested = bool(req.get("exchange_flatten")) or bool(getattr(swing, "live_mode", False))
    if live_requested and target_book in ("all", swing.book, LIVE_BOOK):
        if hasattr(swing, "close_all_exchange_positions"):
            res = swing.close_all_exchange_positions(mark_sw, reason=reason)
            closed += int(res.get("closed") or 0)
            if not res.get("ok"):
                errors.extend(res.get("errors") or ["live exchange flatten failed"])
                remaining_positions.update(res.get("remaining_positions") or {})
        else:
            closed += swing.flatten_all(mark_sw, reason=reason)
    elif target_book in ("all", swing.book):
        closed += swing.flatten_all(mark_sw, reason=reason)

    if target_book in ("all", intraday.book):
        closed += intraday.flatten_all(mark_in, reason=reason)
    if fly_eng is not None and target_book in ("all", fly_eng.book):
        mark_fl = fly_eng._resolve_mark_mids(mids)
        closed += fly_eng.flatten_all(mark_fl, reason=reason)

    status = "error" if (errors or remaining_positions) else "done"
    with transaction() as conn:
        _save_ui_json(conn, FLATTEN_REQUEST_KEY, {
            **req,
            "status": status,
            "n_closed": closed,
            "errors": errors,
            "remaining_positions": remaining_positions,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        })
    log.info("hl_engine processed flatten request book=%s status=%s closed=%d reason=%s", target_book, status, closed, reason)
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

    # Reconcile pending order intents via HTTP strictly OUTSIDE restore()'s DB transaction!
    if swing.live_mode:
        swing.router.reconcile_pending_intents()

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
                swing._drain_reconnect_if_pending(now)
                swing._drain_ws_queues()
                intraday._drain_ws_queues()
                fly_eng._drain_ws_queues()
                _poll_flatten_request(swing, intraday, mids, fly_eng=fly_eng)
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
                        new_state = sync_venue_state(fetch_l2=True, vault_address=swing.router.vault_address)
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
                swing._maybe_refresh_schedule_cancel(t_m)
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
                    rec = swing._reconcile_live_now(now)
                    ev = swing.kill.evaluate(reconcile_ok=swing._last_recon_ok)
                    if ev:
                        is_live_sw = bool(swing.live_mode or swing.book == LIVE_BOOK)
                        with transaction() as conn:
                            for det, tier, met, thr, msg in ev:
                                persist_drift_event(conn, swing.book, det, tier, met, thr, msg, pause_circuit=is_live_sw)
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
