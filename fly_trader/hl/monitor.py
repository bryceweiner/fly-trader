"""Stage 6 Telemetry, Live Markouts, Concept-Drift Detectors & Tiered Kill-Switch.

Implements:
  - Immutable markout recording (+1s, +10s, +1m, +5m, +1h) and Implementation Shortfall vs modeled ``C_est``
  - ``CUSUMDetector`` & ``PageHinkleyDetector`` on markout residuals and realized slippage bias
  - ``EValueMonitor`` (anytime-valid supermartingale sequential test) on daily net returns
  - ``TieredKillSwitch`` (0=normal, 1=0.5x warning, 2=pause+flatten, 3=hard kill + lock circuit 5)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone

from ..agent import rails
from . import LIVE_BOOK

MARKOUT_HORIZONS: tuple[tuple[str, float], ...] = (
    ("m_1s", 1.0),
    ("m_10s", 10.0),
    ("m_1m", 60.0),
    ("m_5m", 300.0),
    ("m_1h", 3600.0),
)


class CUSUMDetector:
    """One-sided negative-drift CUSUM on residual bps (fires when cumulative underperformance exceeds ``h``)."""

    def __init__(self, k: float = 0.5, h: float = 15.0):
        self.k = float(k)
        self.h = float(h)
        self.s_neg = 0.0

    def update(self, residual_bps: float) -> tuple[bool, float]:
        if not math.isfinite(residual_bps):
            return False, self.s_neg
        self.s_neg = max(0.0, self.s_neg + (-residual_bps - self.k))
        return self.s_neg >= self.h, self.s_neg

    def reset(self) -> None:
        self.s_neg = 0.0


class PageHinkleyDetector:
    """Page-Hinkley change-point detector tracking downward mean shift in realized markouts or slippage."""

    def __init__(self, delta: float = 0.5, lam: float = 20.0):
        self.delta = float(delta)
        self.lam = float(lam)
        self.n = 0
        self.mean = 0.0
        self.cum = 0.0
        self.max_cum = 0.0

    def update(self, x: float) -> tuple[bool, float]:
        if not math.isfinite(x):
            return False, 0.0
        self.n += 1
        self.mean += (x - self.mean) / self.n
        # Downward mean shift makes (x - mean + delta) < 0, driving cum below max_cum
        self.cum += (x - self.mean + self.delta)
        self.max_cum = max(self.max_cum, self.cum)
        stat = self.max_cum - self.cum
        return stat >= self.lam, stat

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum = 0.0
        self.max_cum = 0.0


class EValueMonitor:
    """Anytime-valid sequential e-value supermartingale testing H0: E[r] >= 0 against persistent losses."""

    def __init__(self, bet_frac: float = 0.5, alert_e: float = 20.0):
        self.bet_frac = float(max(0.05, min(0.95, bet_frac)))
        self.alert_e = float(alert_e)
        self.e_val = 1.0

    def update(self, daily_ret: float) -> tuple[bool, float]:
        if not math.isfinite(daily_ret):
            return False, self.e_val
        # Bet against positive drift: gains when daily_ret < 0; clamped so e-value stays strictly positive
        factor = max(0.05, 1.0 - self.bet_frac * max(-1.0, min(1.0, daily_ret * 20.0)))
        self.e_val = min(1e6, self.e_val * factor)
        return self.e_val >= self.alert_e, self.e_val

    def reset(self) -> None:
        self.e_val = 1.0


WS_GAP_MESSAGE = "WebSocket feed degraded or sequence gap"
WS_GAP_PAUSE_REASON = f"hl_v2 tier 2: {WS_GAP_MESSAGE}"


@dataclass
class KillDecision:
    tier: int
    reason: str


class TieredKillSwitch:
    """Aggregates drift detectors, reconciliation status & daily drawdown into Tiers 0..3.

    Transient ``ws_gap`` holds elevate the effective ``tier`` to at least 2 while active and clear
    automatically once the WS feed recovers; financial, model-drift, and reconciliation breaches stay
    permanently latched until operator reset.
    """

    def __init__(self):
        self.cusum = CUSUMDetector(k=0.5, h=18.0)
        self.ph = PageHinkleyDetector(delta=0.5, lam=25.0)
        self.e_mon = EValueMonitor(bet_frac=0.5, alert_e=20.0)
        self._latched_tier = 0
        self._latched_reason = "nominal"
        self.ws_hold = False
        self.ws_hold_reason = ""
        self._emitted: set[str] = set()

    @property
    def tier(self) -> int:
        return max(self._latched_tier, 2 if self.ws_hold else 0)

    @tier.setter
    def tier(self, value: int) -> None:
        self._latched_tier = int(value)

    @property
    def reason(self) -> str:
        if self.ws_hold and self._latched_tier <= 2:
            return self.ws_hold_reason or WS_GAP_MESSAGE
        return self._latched_reason

    @reason.setter
    def reason(self, value: str) -> None:
        self._latched_reason = str(value)

    def evaluate(
        self,
        *,
        markout_resid_bps: float | None = None,
        daily_ret: float | None = None,
        daily_loss_pct: float = 0.0,
        daily_loss_limit_pct: float = 0.04,
        reconcile_ok: bool = True,
        orphan_leg: bool = False,
        ws_degraded: bool = False,
    ) -> list[tuple[str, int, float, float, str]]:
        """Update detectors and escalate conservatively; returns newly triggered drift events."""
        events: list[tuple[str, int, float, float, str]] = []
        if not ws_degraded:
            self._emitted.discard("ws_gap")
            self.ws_hold = False
            self.ws_hold_reason = ""
        if reconcile_ok and not orphan_leg:
            self._emitted.discard("reconcile")
        if markout_resid_bps is not None:
            hit_c, val_c = self.cusum.update(markout_resid_bps)
            if hit_c:
                msg_c = f"CUSUM negative markout drift ({val_c:.1f} >= {self.cusum.h:.1f})"
                self._escalate(1, msg_c)
                if "cusum" not in self._emitted:
                    self._emitted.add("cusum")
                    events.append(("cusum", 1, val_c, self.cusum.h, msg_c))
            hit_p, val_p = self.ph.update(markout_resid_bps)
            if hit_p:
                msg_p = f"Page-Hinkley markout shift ({val_p:.1f} >= {self.ph.lam:.1f})"
                self._escalate(1, msg_p)
                if "page_hinkley" not in self._emitted:
                    self._emitted.add("page_hinkley")
                    events.append(("page_hinkley", 1, val_p, self.ph.lam, msg_p))
        if daily_ret is not None:
            hit_e, val_e = self.e_mon.update(daily_ret)
            if hit_e:
                msg_e = f"anytime-valid e-value breach ({val_e:.1f} >= {self.e_mon.alert_e:.1f})"
                self._escalate(2, msg_e)
                if "e_value" not in self._emitted:
                    self._emitted.add("e_value")
                    events.append(("e_value", 2, val_e, self.e_mon.alert_e, msg_e))
        if ws_degraded:
            self.ws_hold = True
            self.ws_hold_reason = WS_GAP_MESSAGE
            if "ws_gap" not in self._emitted:
                self._emitted.add("ws_gap")
                events.append(("ws_gap", 2, 1.0, 0.0, WS_GAP_MESSAGE))
        if orphan_leg or not reconcile_ok:
            msg_r = "orphan leg detected" if orphan_leg else "reconciliation drift detected"
            self._escalate(2, msg_r)
            if "reconcile" not in self._emitted:
                self._emitted.add("reconcile")
                events.append(("reconcile", 2, 1.0, 0.0, msg_r))
        if daily_loss_pct <= -abs(daily_loss_limit_pct):
            msg_d = f"daily loss hard kill ({daily_loss_pct * 100:.2f}% <= -{abs(daily_loss_limit_pct) * 100:.2f}%)"
            self._escalate(3, msg_d)
            if "daily_loss" not in self._emitted:
                self._emitted.add("daily_loss")
                events.append(("daily_loss", 3, daily_loss_pct * 100.0, -abs(daily_loss_limit_pct) * 100.0, msg_d))
        return events

    def _escalate(self, tier: int, reason: str) -> None:
        if tier >= self._latched_tier:
            self._latched_tier = tier
            self._latched_reason = reason

    def reset(self) -> None:
        self._latched_tier = 0
        self._latched_reason = "operator reset"
        self.ws_hold = False
        self.ws_hold_reason = ""
        self._emitted.clear()
        self.cusum.reset()
        self.ph.reset()
        self.e_mon.reset()


def record_markout_fill(
    conn,
    *,
    cloid: str,
    book: str,
    asset: str,
    side: int,
    qty: float,
    fill_px: float,
    decision_mid: float | None,
    fee_usd: float,
    modeled_cost_bps: float | None,
    strategy: str | None,
    fill_ts: datetime | None = None,
) -> None:
    """Persist immutable fill entry into ``hl_markouts`` with Implementation Shortfall (bps)."""
    ts = fill_ts or datetime.now(timezone.utc)
    is_bps = None
    if decision_mid is not None and math.isfinite(decision_mid) and decision_mid > 0 and fill_px > 0:
        is_bps = side * (fill_px - decision_mid) / decision_mid * 1e4 + (fee_usd / max(qty * fill_px, 1e-9)) * 1e4
    conn.execute(
        """INSERT INTO hl_markouts (cloid, book, asset, side, qty, fill_px, decision_mid, fill_ts, fee_usd, modeled_cost_bps, is_bps, strategy)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (cloid) DO NOTHING""",
        (cloid, book, asset, int(side), float(qty), float(fill_px), decision_mid, ts, float(fee_usd), modeled_cost_bps, is_bps, strategy),
    )


def update_due_markouts(conn, book: str, mid_prices: dict[str, float], now: datetime | None = None) -> int:
    """Backfill due ``+1s/+10s/+1m/+5m/+1h`` signed markouts (bps) from live mid prices."""
    cur = now or datetime.now(timezone.utc)
    updated = 0
    rows = conn.execute(
        """SELECT cloid, asset, side, fill_px, fill_ts, m_1s, m_10s, m_1m, m_5m, m_1h
           FROM hl_markouts WHERE book = %s AND m_1h IS NULL ORDER BY fill_ts DESC LIMIT 200""",
        (book,),
    ).fetchall()
    for r in rows:
        mid = mid_prices.get(r["asset"])
        if mid is None or not math.isfinite(mid) or mid <= 0:
            continue
        elapsed = (cur - r["fill_ts"]).total_seconds()
        sets = []
        vals = []
        for col, sec in MARKOUT_HORIZONS:
            if r[col] is None and elapsed >= sec:
                mk_bps = int(r["side"]) * (mid - float(r["fill_px"])) / float(r["fill_px"]) * 1e4
                sets.append(f"{col} = %s, {col}_ts = %s")
                vals.extend([mk_bps, cur])
        if sets:
            vals.append(r["cloid"])
            conn.execute(f"UPDATE hl_markouts SET {', '.join(sets)} WHERE cloid = %s", vals)
            updated += 1
    return updated


def persist_drift_event(
    conn,
    book: str,
    detector: str,
    tier: int,
    metric: float,
    threshold: float,
    message: str,
    detail: dict | None = None,
    *,
    pause_circuit: bool | None = None,
) -> None:
    conn.execute(
        """INSERT INTO hl_drift_events (book, detector, tier, metric, threshold, message, detail)
           VALUES (%s,%s,%s,%s,%s,%s,%s)""",
        (book, detector, int(tier), float(metric), float(threshold), message, json.dumps(detail or {})),
    )
    should_pause = (book == LIVE_BOOK) if pause_circuit is None else bool(pause_circuit)
    if tier >= 2 and should_pause:
        rails.pause_entries(conn, f"hl_v2 tier {tier}: {message}", circuit_id=rails.HYPERLIQUID_CIRCUIT)


def maybe_auto_resume_ws_pause(conn, *, book: str = LIVE_BOOK) -> bool:
    """Clear circuit 5 ``entries_paused`` ONLY when paused strictly by transient ``ws_gap`` with zero later live breaches."""
    row = conn.execute(
        "SELECT entries_paused, kill_switch, tripped FROM circuit_state WHERE id = %s FOR UPDATE",
        (rails.HYPERLIQUID_CIRCUIT,),
    ).fetchone()
    if not row or not row["entries_paused"] or row["kill_switch"] or row["tripped"]:
        return False
    ev = conn.execute(
        "SELECT id, ts, kind, detail FROM circuit_events "
        "WHERE COALESCE((detail->>'circuit')::int, 1) = %s AND kind IN ('paused', 'resumed', 'reset') "
        "ORDER BY ts DESC, id DESC LIMIT 1",
        (rails.HYPERLIQUID_CIRCUIT,),
    ).fetchone()
    if not ev or ev["kind"] != "paused":
        return False
    det = ev["detail"] if isinstance(ev["detail"], dict) else {}
    if det.get("reason") != WS_GAP_PAUSE_REASON:
        return False
    pause_ts = ev["ts"]
    other_drift = conn.execute(
        "SELECT 1 FROM hl_drift_events WHERE book = %s AND tier >= 2 AND detector <> 'ws_gap' AND ts >= %s LIMIT 1",
        (book, pause_ts),
    ).fetchone()
    if other_drift is not None:
        return False
    rec_fail = conn.execute(
        "SELECT 1 FROM hl_reconcile_events WHERE book = %s AND ok = false AND ts >= %s LIMIT 1",
        (book, pause_ts),
    ).fetchone()
    if rec_fail is not None:
        return False
    conn.execute(
        "UPDATE circuit_state SET entries_paused = false, updated_at = now() WHERE id = %s",
        (rails.HYPERLIQUID_CIRCUIT,),
    )
    conn.execute(
        "INSERT INTO circuit_events (kind, detail) VALUES ('resumed', %s)",
        (json.dumps({"circuit": rails.HYPERLIQUID_CIRCUIT, "auto": True, "reason": "HL WebSocket recovered stably"}),),
    )
    return True
