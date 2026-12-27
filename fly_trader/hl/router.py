"""Stage 5 Idempotent Hyperliquid Execution Router with Postgres Write-Ahead Log (WAL) & Local Cancel Watchdog.

Key invariants:
  1. Every order intent + deterministic 128-bit ``cloid`` is COMMITTED to ``hl_order_intents`` BEFORE any HTTP send.
  2. On HTTP timeout / 5xx, queries ``orderStatus`` by ``cloid`` BEFORE retrying (zero duplicate exposure).
  3. Live broadcasts are default-deny behind ``config.HL_LIVE_ENABLED=True`` AND ``netguard.refuse_broadcast``.
  4. Internal STP, cancel-to-fill cap, and minimum resting lifetime prevent self-trade / spoofing-like churn.
  5. Multi-leg pair entries enforce an orphan-leg unwind SLA if Leg B fails after Leg A fills.
  6. When the account is below HL's ``scheduleCancel`` volume threshold, ``LocalCancelWatchdog`` cancels resting orders
     if the engine heartbeat stalls or shuts down.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from .. import config
from ..db.connection import transaction
from .signing import (
    address_from_key,
    build_cancel_by_cloid_action,
    build_order_action,
    build_schedule_cancel_action,
    make_cloid,
    sign_l1_action,
)
from .venue import MIN_NOTIONAL_USD, QuotaTracker, format_price_wire, format_size, format_size_wire

log = logging.getLogger(__name__)


@dataclass
class OrderIntent:
    book: str
    run_id: str
    asset: str
    asset_idx: int
    sz_decimals: int
    side: int                # +1 buy, -1 sell
    qty: float
    limit_px: float
    tif: str                 # "Alo" | "Ioc" | "Gtc"
    reduce_only: bool
    strategy: str
    signal_ts_ms: int
    expected_cost_bps: float = 0.0
    expected_edge_bps: float = 0.0
    leg_idx: int = 0
    seq: int = 0
    cloid: str | None = None

    def resolve_cloid(self) -> str:
        if not self.cloid:
            self.cloid = make_cloid(self.run_id, self.strategy, self.asset_idx, self.signal_ts_ms, self.leg_idx, self.seq)
        return self.cloid


class OrderRouter:
    """Unified idempotent execution router supporting ``shadow_hl_v2`` and default-deny ``live_hl_v2``."""

    def __init__(
        self,
        *,
        book: str,
        api_url: str | None = None,
        wallet: str | None = None,
        private_key: str | None = None,
        is_mainnet: bool | None = None,
        quota: QuotaTracker | None = None,
        min_rest_s: float = 2.0,
        max_cancel_to_fill: float = 25.0,
    ):
        self.book = book
        self.api_url = (api_url or config.HL_API_URL).rstrip("/")
        # Exchange endpoint shares the same host as /info
        self.exchange_url = self.api_url.removesuffix("/info") + "/exchange"
        self.wallet = (wallet if wallet is not None else config.HL_WALLET_ADDRESS).strip()
        self.private_key = (private_key if private_key is not None else config.HL_PRIVATE_KEY).strip()
        self.is_mainnet = config.HL_IS_MAINNET if is_mainnet is None else bool(is_mainnet)
        self.quota = quota or QuotaTracker()
        self.min_rest_s = float(min_rest_s)
        self.max_cancel_to_fill = float(max_cancel_to_fill)
        self._resting: dict[str, dict] = {}  # cloid -> {asset, asset_idx, side, px, ts}
        self._agent_addr: str | None = None
        if self.private_key:
            try:
                self._agent_addr = address_from_key(self.private_key)
                if self.wallet and self._agent_addr.lower() == self.wallet.lower():
                    log.warning("hl router: HL_PRIVATE_KEY matches main wallet address — use a delegated API/agent wallet without withdrawal permissions!")
            except Exception as e:
                log.warning("hl router: invalid HL_PRIVATE_KEY format: %s", e)

    # ---------------------------------------------------------------- WAL persistence (BEFORE network send!)
    def _wal_insert(self, intent: OrderIntent) -> dict:
        cloid = intent.resolve_cloid()
        sz_q = format_size(intent.qty, intent.sz_decimals)
        sig_dt = datetime.fromtimestamp(intent.signal_ts_ms / 1000.0, timezone.utc)
        with transaction() as conn:
            existing = conn.execute("SELECT * FROM hl_order_intents WHERE cloid = %s", (cloid,)).fetchone()
            if existing:
                return dict(existing)
            row = conn.execute(
                """INSERT INTO hl_order_intents (
                    cloid, book, run_id, asset, asset_idx, side, qty, limit_px, reduce_only,
                    order_type, tif, state, expected_cost_bps, expected_edge_bps, strategy, signal_ts
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'limit',%s,'pending',%s,%s,%s,%s) RETURNING *""",
                (
                    cloid, intent.book, intent.run_id, intent.asset, int(intent.asset_idx),
                    int(intent.side), float(sz_q), float(intent.limit_px), bool(intent.reduce_only),
                    intent.tif, float(intent.expected_cost_bps), float(intent.expected_edge_bps),
                    intent.strategy, sig_dt,
                ),
            ).fetchone()
            return dict(row)

    def _wal_update(self, cloid: str, **fields) -> None:
        if not fields:
            return
        cols = []
        vals = []
        for k, v in fields.items():
            cols.append(f"{k} = %s")
            vals.append(json.dumps(v) if k == "detail" and isinstance(v, dict) else v)
        cols.append("updated_at = now()")
        vals.append(cloid)
        with transaction() as conn:
            conn.execute(f"UPDATE hl_order_intents SET {', '.join(cols)} WHERE cloid = %s", vals)

    # ---------------------------------------------------------------- Internal STP & anti-spoofing guards
    def check_stp(self, asset: str, side: int, limit_px: float) -> bool:
        """Return True if submitting ``(asset, side, limit_px)`` would cross one of our own resting quotes."""
        for r in self._resting.values():
            if r["asset"] != asset or r["side"] == side:
                continue
            if side > 0 and limit_px >= r["px"]:
                return True
            if side < 0 and limit_px <= r["px"]:
                return True
        return False

    def can_cancel(self, cloid: str, *, urgent: bool = False) -> tuple[bool, str]:
        if urgent:
            return True, "urgent"
        r = self._resting.get(cloid)
        if r and (time.monotonic() - r["ts"]) < self.min_rest_s:
            return False, f"min resting time {self.min_rest_s:.1f}s not elapsed"
        if self.quota.should_throttle():
            return False, "quota utilization above q_high"
        if self.quota.fills >= 5 and self.quota.cancel_to_fill_ratio() > self.max_cancel_to_fill:
            return False, f"cancel-to-fill ratio {self.quota.cancel_to_fill_ratio():.1f} > {self.max_cancel_to_fill:.1f}"
        return True, "ok"

    # ---------------------------------------------------------------- Exchange status lookup by cloid
    def query_order_status(self, cloid: str, *, timeout: float = 8.0) -> dict | None:
        if not self.wallet:
            return None
        try:
            with httpx.Client(timeout=timeout) as cli:
                self.quota.record_ip(2)
                r = cli.post(self.api_url, json={"type": "orderStatus", "user": self.wallet, "oid": cloid})
                r.raise_for_status()
                return r.json()
        except Exception as e:
            log.warning("hl orderStatus(%s) failed: %s", cloid, e)
            return None

    def reconcile_pending_intents(self) -> list[dict]:
        """Reconcile any non-terminal ``pending``/``unknown`` intents in Postgres via ``orderStatus(cloid)``."""
        with transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM hl_order_intents WHERE book = %s AND state IN ('pending','unknown','acked','partial')",
                (self.book,),
            ).fetchall()
        out = []
        for r in rows:
            cloid = r["cloid"]
            if self.book != "live_hl_v2":
                continue
            st = self.query_order_status(cloid)
            if not st:
                continue
            status_obj = st.get("order") or {}
            s = str(status_obj.get("status") or st.get("status") or "").lower()
            o_info = status_obj.get("order") or {}
            if "filled" in s:
                self._wal_update(cloid, state="filled", oid=o_info.get("oid"), filled_qty=float(o_info.get("origSz") or r["qty"]), acked_at=datetime.now(timezone.utc))
                self._resting.pop(cloid, None)
            elif "canceled" in s or "cancelled" in s or "rejected" in s:
                self._wal_update(cloid, state="cancelled" if "cancel" in s else "rejected", oid=o_info.get("oid"))
                self._resting.pop(cloid, None)
            elif "open" in s:
                self._wal_update(cloid, state="acked", oid=o_info.get("oid"))
            out.append({"cloid": cloid, "remote_status": s})
        return out

    # ---------------------------------------------------------------- Submit order (WAL -> STP -> send/shadow)
    def submit(
        self,
        intent: OrderIntent,
        *,
        best_bid: float | None = None,
        best_ask: float | None = None,
        maker_fee: float = 0.00015,
        taker_fee: float = 0.00045,
        live_broadcast: bool = False,
        timeout: float = 8.0,
    ) -> dict:
        """Persist WAL intent, enforce STP/min-notional, and submit to either shadow simulator or live Hyperliquid."""
        sz_q = format_size(intent.qty, intent.sz_decimals)
        ntl = sz_q * intent.limit_px
        if sz_q <= 0 or not math.isfinite(intent.limit_px) or intent.limit_px <= 0 or (not intent.reduce_only and ntl < MIN_NOTIONAL_USD):
            return {"ok": False, "state": "rejected", "reason": f"below min notional (${ntl:.2f} < ${MIN_NOTIONAL_USD:.0f})"}
        if not intent.reduce_only and self.check_stp(intent.asset, intent.side, intent.limit_px):
            return {"ok": False, "state": "rejected", "reason": f"internal STP blocked self-cross on {intent.asset}"}

        cloid = intent.resolve_cloid()
        row = self._wal_insert(intent)
        if row["state"] not in ("pending",):
            # Idempotent hit: this deterministic cloid already reached a later state!
            return {"ok": row["state"] in ("acked", "filled", "partial"), "state": row["state"], "cloid": cloid, "idempotent_replay": True, "row": row}

        # Shadow-live mode (never hits /exchange)
        if not live_broadcast or self.book != "live_hl_v2" or not config.HL_LIVE_ENABLED:
            return self._simulate_shadow(intent, sz_q, best_bid=best_bid, best_ask=best_ask, maker_fee=maker_fee, taker_fee=taker_fee)

        # Live broadcast path: strict default-deny guards
        from ..netguard import refuse_broadcast
        refuse_broadcast(self.exchange_url, f"Hyperliquid order {intent.asset}")
        if not self.private_key or not self.wallet:
            self._wal_update(cloid, state="rejected", error="missing HL_PRIVATE_KEY or HL_WALLET_ADDRESS")
            return {"ok": False, "state": "rejected", "cloid": cloid, "reason": "missing Hyperliquid credentials"}

        px_wire = format_price_wire(intent.limit_px, intent.sz_decimals, rounding="down" if intent.side > 0 else "up")
        sz_wire = format_size_wire(sz_q, intent.sz_decimals)
        action = build_order_action(intent.asset_idx, intent.side > 0, px_wire, sz_wire, intent.reduce_only, intent.tif, cloid)
        nonce = int(time.time() * 1000)
        sig = sign_l1_action(self.private_key, action, nonce, is_mainnet=self.is_mainnet)
        payload = {"action": action, "nonce": nonce, "signature": sig}
        self._wal_update(cloid, sent_at=datetime.now(timezone.utc))
        try:
            with httpx.Client(timeout=timeout) as cli:
                self.quota.record_action(is_cancel=False)
                r = cli.post(self.exchange_url, json=payload)
                if r.status_code >= 500:
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                body = r.json() or {}
        except Exception as e:
            # Ambiguous outcome: MUST check orderStatus by cloid BEFORE ever retrying!
            self._wal_update(cloid, state="unknown", error=f"{type(e).__name__}: {e}")
            st = self.query_order_status(cloid)
            if st and (st.get("order") or {}).get("status") in ("open", "filled"):
                remote_s = str(st["order"]["status"]).lower()
                new_st = "filled" if "filled" in remote_s else "acked"
                self._wal_update(cloid, state=new_st, acked_at=datetime.now(timezone.utc))
                return {"ok": True, "state": new_st, "cloid": cloid, "recovered_via_cloid": True}
            return {"ok": False, "state": "unknown", "cloid": cloid, "reason": f"timeout/5xx reconciled via cloid: {type(e).__name__}"}

        st_top = str(body.get("status") or "").lower()
        statuses = ((body.get("response") or {}).get("data") or {}).get("statuses") or []
        first = statuses[0] if statuses else {}
        if st_top == "ok" and isinstance(first, dict) and "filled" in first:
            fl = first["filled"]
            f_sz = float(fl.get("totalSz") or sz_q)
            f_px = float(fl.get("avgPx") or intent.limit_px)
            fee_u = f_sz * f_px * (maker_fee if intent.tif == "Alo" else taker_fee)
            self.quota.record_action(filled_usd=f_sz * f_px)
            self._wal_update(cloid, state="filled", oid=fl.get("oid"), filled_qty=f_sz, avg_fill_px=f_px, fee_usd=fee_u, acked_at=datetime.now(timezone.utc))
            self._resting.pop(cloid, None)
            return {"ok": True, "state": "filled", "cloid": cloid, "oid": fl.get("oid"), "filled_qty": f_sz, "avg_fill_px": f_px, "fee_usd": fee_u}
        if st_top == "ok" and isinstance(first, dict) and "resting" in first:
            oid = first["resting"].get("oid")
            self._wal_update(cloid, state="acked", oid=oid, acked_at=datetime.now(timezone.utc))
            self._resting[cloid] = {"asset": intent.asset, "asset_idx": intent.asset_idx, "side": intent.side, "px": float(px_wire), "ts": time.monotonic()}
            return {"ok": True, "state": "acked", "cloid": cloid, "oid": oid}
        err_msg = first.get("error") if isinstance(first, dict) else str(body)
        self._wal_update(cloid, state="rejected", error=str(err_msg)[:300])
        return {"ok": False, "state": "rejected", "cloid": cloid, "reason": str(err_msg)[:300]}

    def _simulate_shadow(self, intent: OrderIntent, sz_q: float, *, best_bid: float | None, best_ask: float | None,
                         maker_fee: float, taker_fee: float) -> dict:
        cloid = intent.resolve_cloid()
        now = datetime.now(timezone.utc)
        if intent.tif == "Ioc":
            fill_px = (best_ask if intent.side > 0 else best_bid) if (best_bid and best_ask) else intent.limit_px
            if intent.side > 0 and fill_px > intent.limit_px * 1.0001:
                self._wal_update(cloid, state="cancelled", error="Ioc collar missed", sent_at=now)
                return {"ok": False, "state": "cancelled", "cloid": cloid, "reason": "Ioc collar missed"}
            if intent.side < 0 and fill_px < intent.limit_px * 0.9999:
                self._wal_update(cloid, state="cancelled", error="Ioc collar missed", sent_at=now)
                return {"ok": False, "state": "cancelled", "cloid": cloid, "reason": "Ioc collar missed"}
            fee_u = sz_q * fill_px * taker_fee
            self._wal_update(cloid, state="filled", filled_qty=sz_q, avg_fill_px=fill_px, fee_usd=fee_u, sent_at=now, acked_at=now)
            return {"ok": True, "state": "filled", "cloid": cloid, "filled_qty": sz_q, "avg_fill_px": fill_px, "fee_usd": fee_u, "shadow": True}
        # Post-only Alo: check would-cross reject, otherwise rest cleanly for strict trade-through fill detection
        if best_bid and best_ask:
            if (intent.side > 0 and intent.limit_px >= best_ask) or (intent.side < 0 and intent.limit_px <= best_bid):
                self._wal_update(cloid, state="rejected", error="Alo would cross touch", sent_at=now)
                return {"ok": False, "state": "rejected", "cloid": cloid, "reason": "Alo would cross touch"}
        self._wal_update(cloid, state="acked", sent_at=now, acked_at=now)
        self._resting[cloid] = {
            "asset": intent.asset, "asset_idx": intent.asset_idx, "side": intent.side,
            "px": intent.limit_px, "qty": sz_q, "reduce_only": bool(intent.reduce_only),
            "strategy": intent.strategy, "maker_fee": maker_fee, "ts": time.monotonic(),
        }
        return {"ok": True, "state": "acked", "cloid": cloid, "shadow": True}

    def fill_shadow_resting(self, mids: dict[str, float], *, max_age_s: float = 900.0) -> list[dict]:
        """Fill resting shadow post-only ``Alo`` orders STRICTLY on trade-through; cancel stale orders."""
        fills: list[dict] = []
        now_m = time.monotonic()
        now = datetime.now(timezone.utc)
        for cloid, r in list(self._resting.items()):
            a = r["asset"]
            side = int(r["side"])
            px = float(r["px"])
            age = now_m - float(r.get("ts") or now_m)
            mid = mids.get(a)
            crossed = mid is not None and math.isfinite(mid) and ((side > 0 and mid <= px) or (side < 0 and mid >= px))
            if crossed:
                qty = float(r.get("qty") or 0.0)
                mf = float(r.get("maker_fee") or 0.00015)
                fee_u = qty * px * mf
                self._wal_update(cloid, state="filled", filled_qty=qty, avg_fill_px=px, fee_usd=fee_u, acked_at=now)
                self._resting.pop(cloid, None)
                fills.append({
                    "cloid": cloid, "asset": a, "side": side, "qty": qty, "fill_px": px,
                    "fee_usd": fee_u, "reduce_only": bool(r.get("reduce_only")),
                    "strategy": str(r.get("strategy") or "alo"), "fill_ts": now,
                })
            elif age >= max_age_s:
                self._resting.pop(cloid, None)
                self._wal_update(cloid, state="cancelled", error=f"Alo expired after {int(age)}s")
        return fills

    def cancel_by_cloid(self, asset_idx: int, cloid: str, *, urgent: bool = False, live_broadcast: bool = False) -> dict:
        ok, why = self.can_cancel(cloid, urgent=urgent)
        if not ok:
            return {"ok": False, "reason": why}
        if not live_broadcast or self.book != "live_hl_v2" or not config.HL_LIVE_ENABLED:
            self._resting.pop(cloid, None)
            self._wal_update(cloid, state="cancelled")
            self.quota.record_action(is_cancel=True)
            return {"ok": True, "state": "cancelled", "cloid": cloid, "shadow": True}
        from ..netguard import refuse_broadcast
        refuse_broadcast(self.exchange_url, f"Hyperliquid cancel {cloid}")
        action = build_cancel_by_cloid_action(asset_idx, cloid)
        nonce = int(time.time() * 1000)
        sig = sign_l1_action(self.private_key, action, nonce, is_mainnet=self.is_mainnet)
        with httpx.Client(timeout=8.0) as cli:
            self.quota.record_action(is_cancel=True)
            r = cli.post(self.exchange_url, json={"action": action, "nonce": nonce, "signature": sig})
            r.raise_for_status()
        self._resting.pop(cloid, None)
        self._wal_update(cloid, state="cancelled")
        return {"ok": True, "state": "cancelled", "cloid": cloid}

    def cancel_all_resting(self, *, live_broadcast: bool = False) -> int:
        n = 0
        for cloid, info in list(self._resting.items()):
            res = self.cancel_by_cloid(info["asset_idx"], cloid, urgent=True, live_broadcast=live_broadcast)
            if res.get("ok"):
                n += 1
        return n

    def schedule_cancel(self, lead_s: float = 15.0) -> dict:
        """Send server-side dead-man's switch (``time_ms >= now + 5000``); fails gracefully below volume cap."""
        if not config.HL_LIVE_ENABLED or not self.private_key:
            return {"ok": False, "reason": "live trading disabled or key unset"}
        from ..netguard import refuse_broadcast
        refuse_broadcast(self.exchange_url, "Hyperliquid scheduleCancel")
        time_ms = int((time.time() + max(6.0, lead_s)) * 1000)
        action = build_schedule_cancel_action(time_ms)
        nonce = int(time.time() * 1000)
        sig = sign_l1_action(self.private_key, action, nonce, is_mainnet=self.is_mainnet)
        try:
            with httpx.Client(timeout=8.0) as cli:
                r = cli.post(self.exchange_url, json={"action": action, "nonce": nonce, "signature": sig})
                body = r.json() or {}
            ok = r.status_code == 200 and str(body.get("status") or "").lower() == "ok"
            return {"ok": ok, "body": body}
        except Exception as e:
            return {"ok": False, "reason": f"{type(e).__name__}: {e}"}

    def execute_pair_atomic(self, leg_a: OrderIntent, leg_b: OrderIntent, **submit_kw) -> dict:
        """Atomic multi-leg execution with immediate orphan-leg unwind SLA if Leg B fails after Leg A fills."""
        res_a = self.submit(leg_a, **submit_kw)
        if res_a.get("state") != "filled":
            return {"ok": False, "leg_a": res_a, "leg_b": None, "orphan_unwound": False}
        res_b = self.submit(leg_b, **submit_kw)
        if res_b.get("state") == "filled":
            return {"ok": True, "leg_a": res_a, "leg_b": res_b, "orphan_unwound": False}
        # Leg B failed/rejected/cancelled -> IMMEDIATELY unwind Leg A reduceOnly (orphan-leg SLA!)
        unwind = OrderIntent(
            book=leg_a.book, run_id=leg_a.run_id, asset=leg_a.asset, asset_idx=leg_a.asset_idx,
            sz_decimals=leg_a.sz_decimals, side=-leg_a.side, qty=float(res_a.get("filled_qty") or leg_a.qty),
            limit_px=leg_a.limit_px * (0.99 if leg_a.side > 0 else 1.01),
            tif="Ioc", reduce_only=True, strategy=f"{leg_a.strategy}_orphan_unwind",
            signal_ts_ms=int(time.time() * 1000), leg_idx=99, seq=leg_a.seq + 1,
        )
        uw_res = self.submit(unwind, live_broadcast=submit_kw.get("live_broadcast", False))
        log.error("hl orphan-leg SLA triggered: %s filled, %s failed (%s); unwind=%s",
                  leg_a.asset, leg_b.asset, res_b.get("reason"), uw_res.get("state"))
        return {"ok": False, "leg_a": res_a, "leg_b": res_b, "orphan_unwound": True, "unwind": uw_res}


class LocalCancelWatchdog:
    """Fallback dead-man's switch for accounts below Hyperliquid's ``scheduleCancel`` volume threshold."""

    def __init__(self, router: OrderRouter, *, max_stall_s: float = 15.0, live_broadcast: bool = False):
        self.router = router
        self.max_stall_s = float(max_stall_s)
        self.live_broadcast = bool(live_broadcast)
        self._last_beat = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.triggered = 0

    def heartbeat(self) -> None:
        self._last_beat = time.monotonic()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._last_beat = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="hl_cancel_watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            if (time.monotonic() - self._last_beat) > self.max_stall_s:
                n = self.router.cancel_all_resting(live_broadcast=self.live_broadcast)
                if n > 0:
                    self.triggered += n
                    log.warning("hl LocalCancelWatchdog cancelled %d resting orders after %.1fs stall", n, self.max_stall_s)
                self._last_beat = time.monotonic()
