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
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from .. import config
from ..db.connection import transaction
from . import LIVE_BOOK
from .signing import (
    address_from_key,
    build_cancel_action,
    build_cancel_by_cloid_action,
    build_order_action,
    build_schedule_cancel_action,
    build_update_leverage_action,
    make_cloid,
    sign_l1_action,
)
from .venue import (
    MIN_NOTIONAL_USD,
    QuotaTracker,
    add_size,
    format_price_wire,
    format_size,
    format_size_wire,
    sub_size,
)

log = logging.getLogger(__name__)


class CrossBookCloidError(ValueError):
    """Raised when a deterministic cloid collides with a WAL intent owned by a different book."""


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


def _action_is_risk_increasing_entry(action: dict) -> bool:
    """Return True ONLY for non-reduceOnly order entry actions (never cancels, scheduleCancel, or flattens)."""
    if not isinstance(action, dict) or action.get("type") != "order":
        return False
    orders = action.get("orders") or []
    if not orders:
        return False
    return all(isinstance(o, dict) and not bool(o.get("r", False)) for o in orders)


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
        vault_address: str | None = None,
        expires_after_ms: int | None = None,
        quota: QuotaTracker | None = None,
        min_rest_s: float = 2.0,
        max_cancel_to_fill: float = 25.0,
        persist_nonce: bool = True,
    ):
        self.book = book
        self.api_url = (api_url or config.HL_API_URL).rstrip("/")
        # Exchange endpoint shares the same host as /info
        self.exchange_url = self.api_url.removesuffix("/info") + "/exchange"
        self.wallet = (wallet if wallet is not None else config.HL_WALLET_ADDRESS).strip()
        self.private_key = (private_key if private_key is not None else config.HL_PRIVATE_KEY).strip()
        self.is_mainnet = config.HL_IS_MAINNET if is_mainnet is None else bool(is_mainnet)
        raw_vault = vault_address if vault_address is not None else os.getenv("HL_VAULT_ADDRESS", "")
        self.vault_address: str | None = raw_vault.strip() or None
        if expires_after_ms is not None:
            self.expires_after_ms: int | None = max(1000, int(expires_after_ms))
        else:
            raw_exp = os.getenv("HL_EXPIRES_AFTER_MS", "").strip()
            self.expires_after_ms = max(1000, int(raw_exp)) if raw_exp.isdigit() else None
        self.quota = quota or QuotaTracker()
        self.min_rest_s = float(min_rest_s)
        self.max_cancel_to_fill = float(max_cancel_to_fill)
        self.persist_nonce = bool(persist_nonce)
        self._lock = threading.Lock()
        self._nonce_lock = threading.Lock()
        self._last_nonce = 0
        self._nonce_loaded = False
        self._resting: dict[str, dict] = {}  # cloid -> {asset, asset_idx, side, px, qty, filled_qty, reduce_only, strategy, ts, sz_decimals}
        self.clock_skew_ms: float | None = None
        self.clock_skew_ok: bool = True
        self._agent_addr: str | None = None
        if self.private_key:
            try:
                self._agent_addr = address_from_key(self.private_key)
                if self.wallet and self._agent_addr.lower() == self.wallet.lower():
                    log.warning("hl router: HL_PRIVATE_KEY matches main wallet address — use a delegated API/agent wallet without withdrawal permissions!")
            except Exception as e:
                log.warning("hl router: invalid HL_PRIVATE_KEY format: %s", e)
        self._nonce_wallet: str = (self._agent_addr or self.wallet or self.book).lower()

    @property
    def effective_account(self) -> str:
        """Account queried on ``/info`` endpoints (``vault_address`` when configured, else ``wallet``)."""
        return (self.vault_address or self.wallet).strip()

    @property
    def nonce_wallet(self) -> str:
        """Key in ``hl_router_nonce`` (signer/agent address when private_key is set, else wallet/book)."""
        return self._nonce_wallet

    def _is_live_mode(self) -> bool:
        return bool(config.HL_LIVE_ENABLED and self.book == LIVE_BOOK)

    def _is_clock_skew_ok(self) -> bool:
        if not self.clock_skew_ok:
            return False
        if self.clock_skew_ms is not None and math.isfinite(float(self.clock_skew_ms)):
            return abs(float(self.clock_skew_ms)) <= float(config.HL_CLOCK_SKEW_MS)
        return True

    def _next_nonce(self, *, live_mode: bool | None = None) -> int:
        strict_live = self._is_live_mode() if live_mode is None else bool(live_mode)
        with self._nonce_lock:
            now_ms = int(time.time() * 1000)
            if not self._nonce_loaded:
                if self.persist_nonce:
                    try:
                        with transaction() as conn:
                            row = conn.execute(
                                "SELECT last_nonce FROM hl_router_nonce WHERE wallet = %s",
                                (self._nonce_wallet,),
                            ).fetchone()
                        if row and row.get("last_nonce") is not None:
                            persisted = int(row["last_nonce"])
                            floor = max(persisted + 1000, now_ms)
                            self._last_nonce = max(self._last_nonce, floor - 1)
                    except Exception as e:
                        if strict_live:
                            log.error("hl router failed to load persisted nonce for %s: %s", self._nonce_wallet, e)
                            raise RuntimeError(f"failed to load persisted HL nonce for {self._nonce_wallet}: {e}") from e
                        log.warning("hl router nonce DB unavailable in non-live mode (%s); continuing in-memory", e)
                self._nonce_loaded = True

            cand = max(now_ms, self._last_nonce + 1)
            if self.persist_nonce:
                try:
                    with transaction() as conn:
                        row = conn.execute(
                            """INSERT INTO hl_router_nonce (wallet, last_nonce, updated_at)
                               VALUES (%s, %s, now())
                               ON CONFLICT (wallet) DO UPDATE
                               SET last_nonce = GREATEST(hl_router_nonce.last_nonce + 1, EXCLUDED.last_nonce),
                                   updated_at = now()
                               RETURNING last_nonce""",
                            (self._nonce_wallet, int(cand)),
                        ).fetchone()
                    nonce = int(row["last_nonce"]) if (row and row.get("last_nonce") is not None) else cand
                except Exception as e:
                    if strict_live:
                        log.error("hl router failed to persist monotonic nonce for %s: %s", self._nonce_wallet, e)
                        raise RuntimeError(f"failed to persist HL nonce for {self._nonce_wallet}: {e}") from e
                    log.warning("hl router nonce persist unavailable in non-live mode (%s); using in-memory nonce", e)
                    nonce = cand
            else:
                nonce = cand
            self._last_nonce = nonce
            return nonce

    def _check_clock_skew(self, resp: httpx.Response, sent_wall_ms: float) -> None:
        raw_date = resp.headers.get("Date") or resp.headers.get("date")
        if not raw_date:
            return
        try:
            srv_ms = parsedate_to_datetime(raw_date).timestamp() * 1000.0
            recv_ms = time.time() * 1000.0
            skew = 0.5 * (sent_wall_ms + recv_ms) - srv_ms
            self.clock_skew_ms = round(skew, 1)
            self.clock_skew_ok = abs(skew) <= float(config.HL_CLOCK_SKEW_MS)
            if not self.clock_skew_ok:
                log.warning("hl router clock skew %.0fms exceeds threshold %.0fms", skew, float(config.HL_CLOCK_SKEW_MS))
        except Exception as e:
            log.debug("hl router failed to parse Date header %r: %s", raw_date, e)

    def _sign_and_envelope(self, action: dict, nonce: int, *, allow_expires: bool | None = None) -> dict:
        # NEVER attach expiresAfter to cancel, scheduleCancel, updateLeverage, or reduce_only flatten orders!
        attach_exp = (
            self.expires_after_ms is not None
            and _action_is_risk_increasing_entry(action)
            and (allow_expires is not False)
        )
        expires_after = (nonce + self.expires_after_ms) if attach_exp else None
        sig = sign_l1_action(
            self.private_key, action, nonce,
            vault_address=self.vault_address,
            expires_after=expires_after,
            is_mainnet=self.is_mainnet,
        )
        payload: dict = {"action": action, "nonce": nonce, "signature": sig}
        if self.vault_address:
            payload["vaultAddress"] = self.vault_address
        if expires_after is not None:
            payload["expiresAfter"] = expires_after
        return payload

    # ---------------------------------------------------------------- WAL persistence (BEFORE network send!)
    def _wal_insert(self, intent: OrderIntent) -> dict:
        cloid = intent.resolve_cloid()
        sz_q = format_size(intent.qty, intent.sz_decimals, reduce_only=intent.reduce_only)
        sig_dt = datetime.fromtimestamp(intent.signal_ts_ms / 1000.0, timezone.utc)
        with transaction() as conn:
            existing = conn.execute("SELECT * FROM hl_order_intents WHERE cloid = %s", (cloid,)).fetchone()
            if existing:
                if str(existing.get("book") or "") != self.book:
                    raise CrossBookCloidError(
                        f"cross-book cloid collision on {cloid}: owned by {existing.get('book')!r}, not {self.book!r}"
                    )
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
        with self._lock:
            snapshot = list(self._resting.values())
        for r in snapshot:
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
        with self._lock:
            r = self._resting.get(cloid)
        if r and (time.monotonic() - r["ts"]) < self.min_rest_s:
            return False, f"min resting time {self.min_rest_s:.1f}s not elapsed"
        if self.quota.should_throttle():
            return False, "quota utilization above q_high"
        if self.quota.fills >= 5 and self.quota.cancel_to_fill_ratio() > self.max_cancel_to_fill:
            return False, f"cancel-to-fill ratio {self.quota.cancel_to_fill_ratio():.1f} > {self.max_cancel_to_fill:.1f}"
        return True, "ok"

    def mark_resting_removed(self, cloid: str) -> dict | None:
        with self._lock:
            return self._resting.pop(cloid, None)

    def get_resting_snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._resting.items()}

    def has_resting_for(self, asset: str) -> bool:
        a = asset.upper()
        with self._lock:
            return any(v.get("asset") == a for v in self._resting.values())

    def _parse_order_status(self, st: dict, fallback_qty: float, fallback_px: float,
                            *, maker_fee: float = 0.00015, taker_fee: float = 0.00045, tif: str = "Ioc") -> dict:
        status_obj = st.get("order") or {}
        s = str(status_obj.get("status") or st.get("status") or "").lower()
        o_info = status_obj.get("order") or {}
        oid = o_info.get("oid")
        orig_sz = float(o_info.get("origSz") or fallback_qty or 0.0)
        rem_sz_raw = o_info.get("sz")
        # Check cancel/reject strictly BEFORE "filled" so statuses like "siblingFilledCanceled" or "marginCanceled"
        # NEVER masquerade as "filled" or fabricate orig_sz when rem_sz_raw is absent!
        is_cancel = "cancel" in s
        is_reject = "reject" in s
        is_filled_only = ("filled" in s) and (not is_cancel) and (not is_reject)
        if rem_sz_raw is not None:
            try:
                filled_qty = sub_size(orig_sz, float(rem_sz_raw))
            except (TypeError, ValueError):
                filled_qty = 0.0
        elif is_filled_only:
            filled_qty = orig_sz
        else:
            filled_qty = 0.0
        avg_px_raw = o_info.get("avgPx") or o_info.get("limitPx") or fallback_px
        try:
            avg_px = float(avg_px_raw) if avg_px_raw is not None else float(fallback_px)
        except (TypeError, ValueError):
            avg_px = float(fallback_px)
        fee_raw = o_info.get("fee") or st.get("fee")
        if fee_raw is not None:
            try:
                fee_usd = abs(float(fee_raw))
            except (TypeError, ValueError):
                fee_usd = filled_qty * avg_px * (maker_fee if tif == "Alo" else taker_fee)
        else:
            fee_usd = filled_qty * avg_px * (maker_fee if tif == "Alo" else taker_fee)
        if is_cancel:
            mapped = "cancelled"
        elif is_reject:
            mapped = "rejected"
        elif is_filled_only:
            mapped = "filled"
        elif "open" in s:
            mapped = "partial" if filled_qty > 1e-12 else "acked"
        else:
            mapped = "unknown"
        return {
            "remote_status": s,
            "state": mapped,
            "oid": oid,
            "orig_sz": orig_sz,
            "filled_qty": filled_qty,
            "avg_fill_px": avg_px if math.isfinite(avg_px) and avg_px > 0 else float(fallback_px),
            "fee_usd": fee_usd if math.isfinite(fee_usd) else 0.0,
            "o_info": o_info,
        }

    # ---------------------------------------------------------------- Exchange status lookup by cloid / account info
    def query_order_status(self, cloid: str, *, timeout: float = 8.0) -> dict | None:
        acct = self.effective_account
        if not acct:
            return None
        try:
            t0 = time.time() * 1000.0
            with httpx.Client(timeout=timeout) as cli:
                self.quota.record_ip(2)
                r = cli.post(self.api_url, json={"type": "orderStatus", "user": acct, "oid": cloid})
                self._check_clock_skew(r, t0)
                r.raise_for_status()
                return r.json()
        except Exception as e:
            log.warning("hl orderStatus(%s) failed: %s", cloid, e)
            return None

    def query_clearinghouse_state(self, *, timeout: float = 8.0) -> dict | None:
        """Query live ``clearinghouseState`` for ``effective_account`` (``vault_address or wallet``)."""
        acct = self.effective_account
        if not acct:
            return None
        try:
            t0 = time.time() * 1000.0
            with httpx.Client(timeout=timeout) as cli:
                self.quota.record_ip(2)
                r = cli.post(self.api_url, json={"type": "clearinghouseState", "user": acct})
                self._check_clock_skew(r, t0)
                r.raise_for_status()
                body = r.json()
                return body if isinstance(body, dict) else None
        except Exception as e:
            log.warning("hl clearinghouseState(%s) failed: %s", acct, e)
            return None

    def query_open_orders(self, *, timeout: float = 8.0) -> list[dict] | None:
        """Query live ``openOrders`` for ``effective_account`` (``vault_address or wallet``)."""
        acct = self.effective_account
        if not acct:
            return None
        try:
            t0 = time.time() * 1000.0
            with httpx.Client(timeout=timeout) as cli:
                self.quota.record_ip(2)
                r = cli.post(self.api_url, json={"type": "openOrders", "user": acct})
                self._check_clock_skew(r, t0)
                r.raise_for_status()
                body = r.json()
                return list(body) if isinstance(body, list) else []
        except Exception as e:
            log.warning("hl openOrders(%s) failed: %s", acct, e)
            return None

    def query_user_fills(
        self,
        *,
        start_ms: int | None = None,
        start_time_ms: int | None = None,
        timeout: float = 8.0,
    ) -> list[dict] | None:
        """Query ``userFillsByTime`` for ``effective_account`` (``vault_address or wallet``)."""
        acct = self.effective_account
        if not acct:
            return None
        eff_start = start_ms if start_ms is not None else start_time_ms
        try:
            t0 = time.time() * 1000.0
            payload: dict = {
                "type": "userFillsByTime",
                "user": acct,
                "startTime": int(eff_start if eff_start is not None else (time.time() - 86400.0) * 1000.0),
            }
            with httpx.Client(timeout=timeout) as cli:
                self.quota.record_ip(20)
                r = cli.post(self.api_url, json=payload)
                self._check_clock_skew(r, t0)
                r.raise_for_status()
                fills = r.json()
            return list(fills) if isinstance(fills, list) else []
        except Exception as e:
            log.warning("hl userFillsByTime(%s) failed: %s", acct, e)
            return None

    def query_user_fills_by_cloid(self, cloid: str, *, start_ms: int | None = None, timeout: float = 8.0) -> tuple[float, float, float] | None:
        """Fetch actual ``(filled_qty, vwap_px, total_fee_usd)`` from ``userFillsByTime`` for a ``cloid``."""
        fills = self.query_user_fills(start_ms=start_ms, timeout=timeout)
        if fills is None:
            return None
        cid = cloid.lower()
        tot_sz = 0.0
        tot_ntl = 0.0
        tot_fee = 0.0
        for fl in fills:
            if str(fl.get("cloid") or "").lower() != cid:
                continue
            sz = abs(float(fl.get("sz") or 0.0))
            px = float(fl.get("px") or 0.0)
            fee = abs(float(fl.get("fee") or 0.0))
            if sz > 0 and px > 0:
                tot_sz += sz
                tot_ntl += sz * px
                tot_fee += fee
        if tot_sz <= 0:
            return None
        return tot_sz, (tot_ntl / tot_sz), tot_fee

    def reconcile_pending_intents(self) -> list[dict]:
        """Reconcile any non-terminal ``pending``/``unknown``/``acked``/``partial`` intents via ``orderStatus`` + fills."""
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
            parsed = self._parse_order_status(st, float(r["qty"] or 0.0), float(r["limit_px"] or 0.0), tif=str(r.get("tif") or "Ioc"))
            f_qty = parsed["filled_qty"]
            f_px = parsed["avg_fill_px"]
            f_fee = parsed["fee_usd"]
            if f_qty > 0 or parsed["state"] in ("filled", "partial"):
                fill_info = self.query_user_fills_by_cloid(
                    cloid, start_ms=int(r["created_at"].timestamp() * 1000) - 60_000 if r.get("created_at") else None
                )
                if fill_info is not None:
                    f_qty, f_px, f_fee = fill_info
            state_new = parsed["state"]
            if "unknownoid" in parsed["remote_status"]:
                created = r.get("created_at")
                age_s = 0.0
                if isinstance(created, datetime):
                    c_dt = created if created.tzinfo is not None else created.replace(tzinfo=timezone.utc)
                    age_s = (datetime.now(timezone.utc) - c_dt).total_seconds()
                if age_s >= 300.0:
                    state_new = "expired"
                    self._wal_update(
                        cloid, state="expired", error=f"unknownOid expired after {int(age_s)}s",
                    )
                    self.mark_resting_removed(cloid)
            elif state_new in ("cancelled", "rejected"):
                self._wal_update(
                    cloid, state=state_new, oid=parsed["oid"],
                    filled_qty=f_qty, avg_fill_px=f_px if f_qty > 0 else None, fee_usd=f_fee,
                )
                self.mark_resting_removed(cloid)
            elif state_new == "filled" or (f_qty > 0 and f_qty + 1e-12 >= float(r["qty"] or 0.0)):
                state_new = "filled"
                self._wal_update(
                    cloid, state="filled", oid=parsed["oid"],
                    filled_qty=f_qty, avg_fill_px=f_px, fee_usd=f_fee,
                    acked_at=datetime.now(timezone.utc),
                )
                self.mark_resting_removed(cloid)
            elif state_new in ("acked", "partial"):
                self._wal_update(
                    cloid, state=state_new, oid=parsed["oid"],
                    filled_qty=f_qty, avg_fill_px=f_px if f_qty > 0 else None, fee_usd=f_fee,
                    acked_at=datetime.now(timezone.utc),
                )
                with self._lock:
                    self._resting[cloid] = {
                        "asset": str(r["asset"]).upper(),
                        "asset_idx": int(r["asset_idx"]),
                        "side": int(r["side"]),
                        "px": float(r["limit_px"]),
                        "qty": float(r["qty"]),
                        "filled_qty": f_qty,
                        "reduce_only": bool(r["reduce_only"]),
                        "strategy": str(r.get("strategy") or ""),
                        "ts": time.monotonic(),
                    }
            out.append({
                "cloid": cloid,
                "remote_status": parsed["remote_status"],
                "state": state_new,
                "oid": parsed["oid"],
                "filled_qty": f_qty,
                "avg_fill_px": f_px if f_qty > 0 else None,
                "fee_usd": f_fee,
            })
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
        """Persist WAL intent, enforce clock-skew/STP/min-notional, and submit to either shadow simulator or live Hyperliquid."""
        sz_q = format_size(intent.qty, intent.sz_decimals, reduce_only=intent.reduce_only)
        ntl = sz_q * intent.limit_px
        if sz_q <= 0 or not math.isfinite(intent.limit_px) or intent.limit_px <= 0 or (not intent.reduce_only and ntl < MIN_NOTIONAL_USD):
            return {"ok": False, "state": "rejected", "reason": f"below min notional (${ntl:.2f} < ${MIN_NOTIONAL_USD:.0f})"}
        if not intent.reduce_only and not self._is_clock_skew_ok():
            reason = f"clock skew gate blocked risk-increasing order (skew={self.clock_skew_ms}ms > limit={config.HL_CLOCK_SKEW_MS}ms)"
            log.error("hl router: %s", reason)
            return {"ok": False, "state": "rejected", "cloid": intent.resolve_cloid(), "reason": reason}
        if not intent.reduce_only and self.check_stp(intent.asset, intent.side, intent.limit_px):
            return {"ok": False, "state": "rejected", "reason": f"internal STP blocked self-cross on {intent.asset}"}

        cloid = intent.resolve_cloid()
        if str(intent.book or "") != self.book:
            return {"ok": False, "state": "rejected", "cloid": cloid, "reason": f"intent book {intent.book!r} != router book {self.book!r}"}

        # Exits-only safety gate on live_hl_v2 / live_broadcast=True: NEVER fall back to shadow simulation!
        is_live_target = bool(live_broadcast or self.book == LIVE_BOOK)
        if is_live_target:
            if not config.HL_LIVE_ENABLED and not intent.reduce_only:
                return {"ok": False, "state": "rejected", "cloid": cloid, "reason": "HL_LIVE_ENABLED=False"}
            if self.book != LIVE_BOOK:
                return {"ok": False, "state": "rejected", "cloid": cloid, "reason": f"live_broadcast requires {LIVE_BOOK}, got {self.book}"}
            if not live_broadcast:
                return {"ok": False, "state": "rejected", "cloid": cloid, "reason": "live_broadcast disabled for live_hl_v2"}

        try:
            row = self._wal_insert(intent)
        except CrossBookCloidError as e:
            log.error("hl router[%s]: %s", self.book, e)
            return {"ok": False, "state": "rejected", "cloid": cloid, "reason": str(e)}
        if "book" in row and str(row.get("book") or "") != self.book:
            err = f"cross-book cloid collision on {cloid}: owned by {row.get('book')!r}, not {self.book!r}"
            log.error("hl router[%s]: %s", self.book, err)
            return {"ok": False, "state": "rejected", "cloid": cloid, "reason": err}
        # Treat already-sent pending WAL rows as ambiguous ('unknown') and check orderStatus BEFORE re-submitting!
        if row["state"] == "pending" and row.get("sent_at") is not None:
            self._wal_update(cloid, state="unknown", error="found pending row with sent_at set; querying orderStatus before retry")
            row = {**row, "state": "unknown"}
        if row["state"] == "unknown" and is_live_target and self.book == LIVE_BOOK and (config.HL_LIVE_ENABLED or intent.reduce_only):
            st = self.query_order_status(cloid)
            if st:
                parsed = self._parse_order_status(st, sz_q, intent.limit_px, maker_fee=maker_fee, taker_fee=taker_fee, tif=intent.tif)
                if parsed["state"] in ("filled", "acked", "partial"):
                    self._wal_update(
                        cloid, state=parsed["state"], oid=parsed["oid"],
                        filled_qty=parsed["filled_qty"], avg_fill_px=parsed["avg_fill_px"],
                        fee_usd=parsed["fee_usd"], acked_at=datetime.now(timezone.utc),
                    )
                    if parsed["state"] in ("acked", "partial"):
                        with self._lock:
                            self._resting[cloid] = {
                                "asset": intent.asset, "asset_idx": intent.asset_idx, "side": intent.side,
                                "px": float(intent.limit_px), "qty": sz_q, "filled_qty": parsed["filled_qty"],
                                "reduce_only": intent.reduce_only, "strategy": intent.strategy,
                                "sz_decimals": intent.sz_decimals, "ts": time.monotonic(),
                            }
                    return {
                        "ok": True, "state": parsed["state"], "cloid": cloid, "oid": parsed["oid"],
                        "filled_qty": parsed["filled_qty"], "avg_fill_px": parsed["avg_fill_px"],
                        "fee_usd": parsed["fee_usd"], "recovered_via_cloid": True,
                    }
            return {"ok": False, "state": "unknown", "cloid": cloid, "reason": "ambiguous prior send; refusing duplicate submit"}
        if row["state"] not in ("pending",):
            # Idempotent hit: this deterministic cloid already reached a later state!
            return {"ok": row["state"] in ("acked", "filled", "partial"), "state": row["state"], "cloid": cloid, "idempotent_replay": True, "row": row}

        # Shadow-live mode strictly for non-live books (never hits /exchange; live_hl_v2 NEVER enters here)
        if not is_live_target:
            return self._simulate_shadow(intent, sz_q, best_bid=best_bid, best_ask=best_ask, maker_fee=maker_fee, taker_fee=taker_fee)

        # Live broadcast path: strict default-deny guards (exits-only permits reduce_only=True when HL_LIVE_ENABLED=False)
        from ..netguard import refuse_broadcast
        refuse_broadcast(self.exchange_url, f"Hyperliquid order {intent.asset}")
        if not self.private_key or not self.effective_account:
            self._wal_update(cloid, state="rejected", error="missing HL_PRIVATE_KEY or HL_WALLET_ADDRESS")
            return {"ok": False, "state": "rejected", "cloid": cloid, "reason": "missing Hyperliquid credentials"}

        px_wire = format_price_wire(intent.limit_px, intent.sz_decimals, rounding="down" if intent.side > 0 else "up")
        sz_wire = format_size_wire(sz_q, intent.sz_decimals, reduce_only=intent.reduce_only)
        action = build_order_action(intent.asset_idx, intent.side > 0, px_wire, sz_wire, intent.reduce_only, intent.tif, cloid)
        nonce = self._next_nonce(live_mode=True)
        payload = self._sign_and_envelope(action, nonce, allow_expires=not intent.reduce_only)
        self._wal_update(cloid, sent_at=datetime.now(timezone.utc))
        try:
            t0 = time.time() * 1000.0
            with httpx.Client(timeout=timeout) as cli:
                self.quota.record_action(is_cancel=False)
                r = cli.post(self.exchange_url, json=payload)
                self._check_clock_skew(r, t0)
                if r.status_code >= 500:
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                body = r.json() or {}
        except Exception as e:
            # Ambiguous outcome: MUST check orderStatus by cloid BEFORE ever retrying!
            self._wal_update(cloid, state="unknown", error=f"{type(e).__name__}: {e}")
            st = self.query_order_status(cloid)
            if st:
                parsed = self._parse_order_status(st, sz_q, float(px_wire), maker_fee=maker_fee, taker_fee=taker_fee, tif=intent.tif)
                if parsed["state"] in ("acked", "filled", "partial"):
                    self._wal_update(
                        cloid, state=parsed["state"], oid=parsed["oid"],
                        filled_qty=parsed["filled_qty"], avg_fill_px=parsed["avg_fill_px"],
                        fee_usd=parsed["fee_usd"], acked_at=datetime.now(timezone.utc),
                    )
                    if parsed["state"] in ("acked", "partial"):
                        with self._lock:
                            self._resting[cloid] = {
                                "asset": intent.asset, "asset_idx": intent.asset_idx, "side": intent.side,
                                "px": float(px_wire), "qty": sz_q, "filled_qty": parsed["filled_qty"],
                                "reduce_only": intent.reduce_only, "strategy": intent.strategy,
                                "sz_decimals": intent.sz_decimals, "ts": time.monotonic(),
                            }
                    return {
                        "ok": True, "state": parsed["state"], "cloid": cloid, "oid": parsed["oid"],
                        "filled_qty": parsed["filled_qty"], "avg_fill_px": parsed["avg_fill_px"],
                        "fee_usd": parsed["fee_usd"], "recovered_via_cloid": True,
                    }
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
            st_name = "filled" if f_sz + 1e-12 >= sz_q else "partial"
            self._wal_update(cloid, state=st_name, oid=fl.get("oid"), filled_qty=f_sz, avg_fill_px=f_px, fee_usd=fee_u, acked_at=datetime.now(timezone.utc))
            self.mark_resting_removed(cloid)
            out_fill = {"ok": True, "state": st_name, "cloid": cloid, "oid": fl.get("oid"), "filled_qty": f_sz, "avg_fill_px": f_px, "fee_usd": fee_u}
            if fl.get("tid") is not None:
                # Preserve exchange tid for auditability without colliding with order-level http:{cloid} primary keys
                out_fill["exchange_tid"] = str(fl["tid"])
            return out_fill
        if st_top == "ok" and isinstance(first, dict) and "resting" in first:
            oid = first["resting"].get("oid")
            self._wal_update(cloid, state="acked", oid=oid, acked_at=datetime.now(timezone.utc))
            with self._lock:
                self._resting[cloid] = {
                    "asset": intent.asset, "asset_idx": intent.asset_idx, "side": intent.side,
                    "px": float(px_wire), "qty": sz_q, "filled_qty": 0.0,
                    "reduce_only": intent.reduce_only, "strategy": intent.strategy,
                    "sz_decimals": intent.sz_decimals, "ts": time.monotonic(),
                }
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
            # Strict limit collar check (no 1 bp fudge)
            if intent.side > 0 and fill_px > intent.limit_px:
                self._wal_update(cloid, state="cancelled", error="Ioc collar missed", sent_at=now)
                return {"ok": False, "state": "cancelled", "cloid": cloid, "reason": "Ioc collar missed"}
            if intent.side < 0 and fill_px < intent.limit_px:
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
        with self._lock:
            self._resting[cloid] = {
                "asset": intent.asset, "asset_idx": intent.asset_idx, "side": intent.side,
                "px": float(intent.limit_px), "qty": sz_q, "filled_qty": 0.0,
                "reduce_only": bool(intent.reduce_only), "strategy": intent.strategy,
                "sz_decimals": intent.sz_decimals, "maker_fee": maker_fee, "ts": time.monotonic(),
            }
        return {"ok": True, "state": "acked", "cloid": cloid, "shadow": True}

    def fill_shadow_resting(self, mids: dict[str, float], *, max_age_s: float = 900.0) -> list[dict]:
        """Fill resting shadow post-only ``Alo`` orders STRICTLY on trade-through; cancel stale orders.

        Atomically claims/pops resting orders INSIDE ``self._lock`` so concurrent ``simulate_trade_through``
        cannot race and double-fill the same ``cloid``.
        """
        fills: list[dict] = []
        claimed_fills: list[tuple[str, str, int, float, float, float, float, float, bool, str]] = []
        claimed_expired: list[tuple[str, float]] = []
        now_m = time.monotonic()
        now = datetime.now(timezone.utc)
        with self._lock:
            for cloid in list(self._resting):
                r = self._resting[cloid]
                a = r["asset"]
                side = int(r["side"])
                px = float(r["px"])
                age = now_m - float(r.get("ts") or now_m)
                mid = mids.get(a)
                crossed = mid is not None and math.isfinite(mid) and ((side > 0 and mid < px) or (side < 0 and mid > px))
                if crossed:
                    sz_dec = r.get("sz_decimals")
                    prev_filled = float(r.get("filled_qty") or 0.0)
                    qty = sub_size(float(r.get("qty") or 0.0), prev_filled, sz_decimals=int(sz_dec) if sz_dec is not None else None)
                    self._resting.pop(cloid, None)
                    if qty <= 1e-12:
                        continue
                    mf = float(r.get("maker_fee") or 0.00015)
                    cum_qty = add_size(prev_filled, qty, sz_decimals=int(sz_dec) if sz_dec is not None else None)
                    fee_u = qty * px * mf
                    claimed_fills.append((
                        cloid, a, side, qty, cum_qty, px, mf, fee_u,
                        bool(r.get("reduce_only")), str(r.get("strategy") or "alo"),
                    ))
                elif age >= max_age_s:
                    self._resting.pop(cloid, None)
                    claimed_expired.append((cloid, age))
        for cloid, a, side, qty, cum_qty, px, mf, fee_u, reduce_only, strategy in claimed_fills:
            self._wal_update(cloid, state="filled", filled_qty=cum_qty, avg_fill_px=px, fee_usd=cum_qty * px * mf, acked_at=now)
            fills.append({
                "cloid": cloid, "asset": a, "side": side, "qty": qty, "fill_px": px,
                "fee_usd": fee_u, "reduce_only": reduce_only,
                "strategy": strategy, "fill_ts": now,
            })
        for cloid, age in claimed_expired:
            self._wal_update(cloid, state="cancelled", error=f"Alo expired after {int(age)}s")
        return fills

    def simulate_trade_through(
        self,
        asset: str,
        trade_px: float,
        trade_sz: float,
        *,
        maker_fee: float = 0.00015,
    ) -> list[dict]:
        """Fill resting shadow ``Alo`` orders strictly on subsequent trade-throughs (never passive touch).

        Atomically advances ``filled_qty`` (or pops on completion) INSIDE ``self._lock`` so concurrent
        ``fill_shadow_resting`` cannot double-fill the same ``cloid``.
        """
        if not (math.isfinite(trade_px) and trade_px > 0 and math.isfinite(trade_sz) and trade_sz > 0):
            return []
        fills: list[dict] = []
        claimed: list[tuple[str, int, int, float, float, float, float, float, bool, str, str]] = []
        a = asset.upper()
        with self._lock:
            for cloid in list(self._resting):
                r = self._resting[cloid]
                if r.get("asset") != a:
                    continue
                side = int(r["side"])
                lim_px = float(r["px"])
                # Strict trade-through: buy fills only if trade prints strictly below bid; sell strictly above ask
                crossed = (side > 0 and trade_px < lim_px) or (side < 0 and trade_px > lim_px)
                if not crossed:
                    continue
                sz_dec = r.get("sz_decimals")
                prev_filled = float(r.get("filled_qty", 0.0))
                rem = sub_size(float(r.get("qty", 0.0)), prev_filled, sz_decimals=int(sz_dec) if sz_dec is not None else None)
                if rem <= 1e-12:
                    self._resting.pop(cloid, None)
                    continue
                f_sz = min(rem, float(trade_sz))
                f_sz = format_size(f_sz, int(sz_dec)) if sz_dec is not None else f_sz
                if f_sz <= 0:
                    continue
                new_filled = add_size(prev_filled, f_sz, sz_decimals=int(sz_dec) if sz_dec is not None else None)
                mf = float(r.get("maker_fee", maker_fee))
                fee_u = f_sz * lim_px * mf
                done = sub_size(float(r.get("qty", 0.0)), new_filled, sz_decimals=int(sz_dec) if sz_dec is not None else None) <= 1e-12
                st_new = "filled" if done else "partial"
                if done:
                    self._resting.pop(cloid, None)
                else:
                    r["filled_qty"] = new_filled
                claimed.append((
                    cloid, int(r["asset_idx"]), side, f_sz, new_filled, lim_px, mf, fee_u,
                    bool(r.get("reduce_only", False)), str(r.get("strategy") or ""), st_new,
                ))
        for cloid, asset_idx, side, f_sz, new_filled, lim_px, mf, fee_u, reduce_only, strategy, st_new in claimed:
            self._wal_update(
                cloid, state=st_new, filled_qty=new_filled, avg_fill_px=lim_px,
                fee_usd=new_filled * lim_px * mf,
            )
            self.quota.record_action(filled_usd=f_sz * lim_px)
            fills.append({
                "cloid": cloid, "asset": a, "asset_idx": asset_idx, "side": side,
                "filled_qty": f_sz, "cum_filled_qty": new_filled, "fill_px": lim_px,
                "fee_usd": fee_u, "reduce_only": reduce_only,
                "strategy": strategy, "state": st_new,
            })
        return fills

    def expire_resting(self, max_ttl_s: float, *, live_broadcast: bool = False) -> list[str]:
        now_m = time.monotonic()
        expired: list[str] = []
        with self._lock:
            items = [(c, dict(v)) for c, v in self._resting.items()]
        for cloid, info in items:
            if (now_m - float(info.get("ts", now_m))) >= max_ttl_s:
                res = self.cancel_by_cloid(int(info["asset_idx"]), cloid, urgent=True, live_broadcast=live_broadcast)
                if res.get("ok"):
                    expired.append(cloid)
        return expired
    def cancel_by_cloid(self, asset_idx: int, cloid: str, *, urgent: bool = False, live_broadcast: bool = False) -> dict:
        ok, why = self.can_cancel(cloid, urgent=urgent)
        if not ok:
            return {"ok": False, "reason": why}
        is_live_target = bool(live_broadcast or self.book == LIVE_BOOK)
        if not is_live_target:
            self.mark_resting_removed(cloid)
            self._wal_update(cloid, state="cancelled")
            self.quota.record_action(is_cancel=True)
            return {"ok": True, "state": "cancelled", "cloid": cloid, "shadow": True}
        if self.book != LIVE_BOOK:
            return {"ok": False, "state": "rejected", "cloid": cloid, "reason": f"live_broadcast requires {LIVE_BOOK}, got {self.book}"}
        if not live_broadcast:
            return {"ok": False, "state": "rejected", "cloid": cloid, "reason": "live_broadcast disabled for live_hl_v2"}
        if not self.private_key or not self.effective_account:
            return {"ok": False, "state": "rejected", "cloid": cloid, "reason": "missing Hyperliquid credentials"}
        # Exits-only mode: real exchange cancels remain active on live_hl_v2 even when HL_LIVE_ENABLED=False!
        from ..netguard import refuse_broadcast
        refuse_broadcast(self.exchange_url, f"Hyperliquid cancel {cloid}")
        action = build_cancel_by_cloid_action(asset_idx, cloid)
        nonce = self._next_nonce(live_mode=True)
        payload = self._sign_and_envelope(action, nonce, allow_expires=False)
        try:
            t0 = time.time() * 1000.0
            with httpx.Client(timeout=8.0) as cli:
                self.quota.record_action(is_cancel=True)
                r = cli.post(self.exchange_url, json=payload)
                self._check_clock_skew(r, t0)
                r.raise_for_status()
                body = r.json() or {}
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            log.error("hl cancel_by_cloid(%s) HTTP error (leaving in _resting): %s", cloid, err)
            return {"ok": False, "state": "unknown", "cloid": cloid, "reason": err}
        st_top = str(body.get("status") or "").lower()
        statuses = ((body.get("response") or {}).get("data") or {}).get("statuses") or []
        first = statuses[0] if statuses else None
        if st_top == "ok" and first == "success":
            self.mark_resting_removed(cloid)
            self._wal_update(cloid, state="cancelled")
            return {"ok": True, "state": "cancelled", "cloid": cloid}
        err_msg = str(first if first is not None else body)[:300]
        log.error("hl cancel_by_cloid(%s) exchange error (leaving in _resting): %s", cloid, err_msg)
        return {"ok": False, "state": "rejected", "cloid": cloid, "reason": err_msg}

    def cancel_by_oid(self, asset_idx: int, oid: int, *, live_broadcast: bool = False) -> dict:
        """Cancel an exchange order by numeric ``oid`` (used for orphan open orders without a ``cloid``)."""
        is_live_target = bool(live_broadcast or self.book == LIVE_BOOK)
        if not is_live_target:
            self.quota.record_action(is_cancel=True)
            return {"ok": True, "state": "cancelled", "oid": int(oid), "shadow": True}
        if self.book != LIVE_BOOK:
            return {"ok": False, "state": "rejected", "oid": int(oid), "reason": f"live_broadcast requires {LIVE_BOOK}, got {self.book}"}
        if not live_broadcast:
            return {"ok": False, "state": "rejected", "oid": int(oid), "reason": "live_broadcast disabled for live_hl_v2"}
        if not self.private_key or not self.effective_account:
            return {"ok": False, "state": "rejected", "oid": int(oid), "reason": "missing Hyperliquid credentials"}
        # Exits-only mode: real exchange cancels remain active on live_hl_v2 even when HL_LIVE_ENABLED=False!
        from ..netguard import refuse_broadcast
        refuse_broadcast(self.exchange_url, f"Hyperliquid cancel oid={oid}")
        action = build_cancel_action(int(asset_idx), int(oid))
        nonce = self._next_nonce(live_mode=True)
        payload = self._sign_and_envelope(action, nonce, allow_expires=False)
        try:
            t0 = time.time() * 1000.0
            with httpx.Client(timeout=8.0) as cli:
                self.quota.record_action(is_cancel=True)
                r = cli.post(self.exchange_url, json=payload)
                self._check_clock_skew(r, t0)
                r.raise_for_status()
                body = r.json() or {}
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            log.error("hl cancel_by_oid(%s) HTTP error: %s", oid, err)
            return {"ok": False, "state": "unknown", "oid": int(oid), "reason": err}
        st_top = str(body.get("status") or "").lower()
        statuses = ((body.get("response") or {}).get("data") or {}).get("statuses") or []
        first = statuses[0] if statuses else None
        if st_top == "ok" and first == "success":
            return {"ok": True, "state": "cancelled", "oid": int(oid)}
        err_msg = str(first if first is not None else body)[:300]
        log.error("hl cancel_by_oid(%s) exchange error: %s", oid, err_msg)
        return {"ok": False, "state": "rejected", "oid": int(oid), "reason": err_msg}

    def cancel_all_resting(self, *, live_broadcast: bool = False) -> int:
        n = 0
        with self._lock:
            items = list(self._resting.items())
        for cloid, info in items:
            res = self.cancel_by_cloid(info["asset_idx"], cloid, urgent=True, live_broadcast=live_broadcast)
            if res.get("ok"):
                n += 1
        return n

    def cancel_all_exchange_orders(
        self,
        asset_idx_map: dict[str, int] | None = None,
        *,
        live_broadcast: bool = False,
    ) -> dict:
        """Cancel all local resting orders AND every live exchange ``openOrders`` entry for ``effective_account``."""
        is_live_target = bool(live_broadcast or self.book == LIVE_BOOK)
        if not is_live_target:
            cancelled = self.cancel_all_resting(live_broadcast=False)
            return {"ok": True, "cancelled": cancelled, "errors": []}
        if self.book != LIVE_BOOK:
            return {"ok": False, "cancelled": 0, "errors": [f"live_broadcast requires {LIVE_BOOK}, got {self.book}"]}
        if not live_broadcast:
            return {"ok": False, "cancelled": 0, "errors": ["live_broadcast disabled for live_hl_v2"]}
        if not self.private_key or not self.effective_account:
            return {"ok": False, "cancelled": 0, "errors": ["missing Hyperliquid credentials"]}
        # Exits-only mode: real exchange cancels remain active on live_hl_v2 even when HL_LIVE_ENABLED=False!
        cancelled = self.cancel_all_resting(live_broadcast=True)
        errors: list[str] = []
        open_orders = self.query_open_orders()
        if open_orders is None:
            err = "failed to query exchange openOrders for cancel_all_exchange_orders"
            log.error("hl router: %s", err)
            return {"ok": False, "cancelled": cancelled, "errors": [err]}
        idx_map = {str(k).upper(): int(v) for k, v in (asset_idx_map or {}).items()}
        for oo in open_orders:
            if not isinstance(oo, dict):
                continue
            coin = str(oo.get("coin") or "").upper()
            a_idx = idx_map.get(coin)
            if a_idx is None:
                errors.append(f"unknown asset_idx for open order coin={coin} oid={oo.get('oid')}")
                continue
            cloid = str(oo.get("cloid") or "").strip()
            oid = oo.get("oid")
            if cloid:
                res = self.cancel_by_cloid(a_idx, cloid, urgent=True, live_broadcast=True)
            elif oid is not None:
                res = self.cancel_by_oid(a_idx, int(oid), live_broadcast=True)
            else:
                errors.append(f"open order missing both cloid and oid: {oo}")
                continue
            if res.get("ok"):
                cancelled += 1
            else:
                errors.append(f"cancel failed for {coin} ({cloid or oid}): {res.get('reason')}")
        return {"ok": len(errors) == 0, "cancelled": cancelled, "errors": errors}

    def update_leverage(self, asset_idx: int, leverage: int, *, is_cross: bool = True, live_broadcast: bool = False) -> dict:
        """Configure Hyperliquid leverage via signed ``updateLeverage`` L1 action."""
        lev = max(1, int(leverage))
        if not live_broadcast or not config.HL_LIVE_ENABLED or not self.private_key:
            return {"ok": False, "reason": "live trading disabled or key unset"}
        from ..netguard import refuse_broadcast
        refuse_broadcast(self.exchange_url, f"Hyperliquid updateLeverage asset={asset_idx}")
        action = build_update_leverage_action(asset_idx, is_cross, lev)
        nonce = self._next_nonce()
        payload = self._sign_and_envelope(action, nonce, allow_expires=False)
        try:
            t0 = time.time() * 1000.0
            with httpx.Client(timeout=8.0) as cli:
                self.quota.record_action(is_cancel=False)
                r = cli.post(self.exchange_url, json=payload)
                self._check_clock_skew(r, t0)
                r.raise_for_status()
                body = r.json() or {}
            ok = str(body.get("status") or "").lower() == "ok"
            if not ok:
                log.error("hl updateLeverage(asset=%d, lev=%d) failed: %s", asset_idx, lev, body)
            return {"ok": ok, "body": body}
        except Exception as e:
            log.error("hl updateLeverage(asset=%d, lev=%d) error: %s", asset_idx, lev, e)
            return {"ok": False, "reason": f"{type(e).__name__}: {e}"}

    def schedule_cancel(self, lead_s: float | None = None) -> dict:
        """Send server-side dead-man's switch (``6s <= lead_s <= config.HL_SCHEDULE_CANCEL_TTL_S``), never with ``expiresAfter``.

        Hyperliquid caps triggered dead-man's switch executions (10/day), NOT deadline refreshes; refreshes are
        never locally rate-gated, and any exchange-level error response is returned cleanly to callers.
        """
        if not config.HL_LIVE_ENABLED or not self.private_key:
            return {"ok": False, "reason": "live trading disabled or key unset"}
        from ..netguard import refuse_broadcast
        refuse_broadcast(self.exchange_url, "Hyperliquid scheduleCancel")
        max_ttl = float(config.HL_SCHEDULE_CANCEL_TTL_S)
        eff_lead = max_ttl if lead_s is None else min(float(lead_s), max_ttl)
        time_ms = int((time.time() + max(6.0, eff_lead)) * 1000)
        action = build_schedule_cancel_action(time_ms)
        nonce = self._next_nonce()
        payload = self._sign_and_envelope(action, nonce, allow_expires=False)
        try:
            t0 = time.time() * 1000.0
            with httpx.Client(timeout=8.0) as cli:
                r = cli.post(self.exchange_url, json=payload)
                self._check_clock_skew(r, t0)
                if r.status_code != 200:
                    err_detail = f"HTTP {r.status_code}: {str(getattr(r, 'text', '') or '')[:200]}"
                    log.warning("hl scheduleCancel failed: %s", err_detail)
                    return {"ok": False, "status_code": r.status_code, "reason": err_detail[:300]}
                try:
                    body = r.json()
                except ValueError:
                    body = {"raw": str(getattr(r, "text", "") or "")[:300]}
            if not isinstance(body, dict):
                body = {"response": body}
            ok = str(body.get("status") or "").lower() == "ok"
            if not ok:
                err_detail = body.get("response") or body.get("error") or body.get("raw") or "unknown error"
                log.warning("hl scheduleCancel failed (status=%s): %s", r.status_code, err_detail)
                return {"ok": False, "status_code": r.status_code, "reason": str(err_detail)[:300], "body": body}
            return {"ok": True, "body": body}
        except Exception as e:
            return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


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
