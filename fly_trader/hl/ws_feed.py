"""Async Hyperliquid + multi-CEX WebSocket multiplexer with monotonic sequence checks and stale-quote gating.

Provides:
  - ``AssetBookState``: pure, synchronous, unit-testable per-asset L2/BBO/trade/ctx/CEX state machine storing
    exchange event timestamps separately from local receive timestamps.
  - ``cex_median_mid``: outlier-resistant median across live non-stale CEX venues (Binance, Bybit, OKX, Coinbase).
  - ``HLWebSocketFeed``: async background feed subscribing to HL (``l2Book``, ``bbo``, ``trades``, ``activeAssetCtx``,
    plus ``orderUpdates``/``userFills``/``userFundings`` when wallet is set) and CEX reference streams. On ANY sequence/
    timestamp regression or stale quote beyond ``stale_ms``, flags ``degraded=True``, halts risk-increasing entries, and
    triggers a REST L2 snapshot rebuild + order/fill reconciliation callback.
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
from typing import Callable

import httpx

from .. import config
from .venue import lob_metrics

log = logging.getLogger(__name__)
WS_OPEN_TIMEOUT_S = 20.0
WS_PING_INTERVAL_S = 30.0
WS_PING_TIMEOUT_S = 45.0
WS_SEND_TIMEOUT_S = 5.0
HL_APP_PING_INTERVAL_S = 15.0
HL_IDLE_RECONNECT_S = 20.0
HL_DATA_RECONNECT_S = 30.0
WS_MAX_BACKOFF_S = 10.0
L2_MAX_DRIFT_S = 5.0


@dataclass
class CexQuote:
    venue: str
    bid: float
    ask: float
    mid: float
    ex_ts_ms: float
    recv_ts_ms: float
    recv_mono_ms: float | None = None

    @property
    def lag_ms(self) -> float:
        return self.recv_ts_ms - self.ex_ts_ms


@dataclass
class TradeTick:
    asset: str
    venue: str
    px: float
    sz: float
    usd: float
    is_buy: bool
    is_liq: bool
    ex_ts_ms: float
    recv_ts_ms: float
    tid: int = 0


@dataclass
class AssetBookState:
    """Thread-safe-by-GIL snapshot state for one perpetual asset across HL and CEX venues."""
    asset: str
    bids: list[tuple[float, float]] = field(default_factory=list)
    asks: list[tuple[float, float]] = field(default_factory=list)
    prev_bids: list[tuple[float, float]] = field(default_factory=list)
    prev_asks: list[tuple[float, float]] = field(default_factory=list)
    hl_ex_ts_ms: float = 0.0
    hl_recv_ts_ms: float = 0.0
    hl_recv_mono_ms: float | None = None
    hl_l2_ex_ts_ms: float = 0.0
    hl_l2_recv_ts_ms: float = 0.0
    hl_l2_recv_mono_ms: float | None = None
    l2_depth_invalidated: bool = False
    tick_seq: int = 0
    hl_last_seq_ms: float = 0.0
    hl_bbo_last_seq_ms: float = 0.0
    _rebuild_epoch: int = 0
    mark_px: float = float("nan")
    oracle_px: float = float("nan")
    funding_1h: float = float("nan")
    open_interest: float = float("nan")
    premium_bps: float = float("nan")
    day_ntl_vlm: float = float("nan")
    cex: dict[str, CexQuote] = field(default_factory=dict)
    recent_trades: deque[TradeTick] = field(default_factory=lambda: deque(maxlen=2000))
    degraded: bool = False
    degraded_reason: str | None = None
    seq_gaps: int = 0
    _ofi_accum: float = 0.0
    _depth_ema: list[float] = field(default_factory=list)

    def reset_for_reconnect(self) -> None:
        """Clear stale book depth 1..N on reconnect so old levels never mingle with fresh snapshots."""
        self.bids = []
        self.asks = []
        self.prev_bids = []
        self.prev_asks = []
        self.hl_last_seq_ms = 0.0
        self.hl_bbo_last_seq_ms = 0.0
        self.hl_recv_mono_ms = None
        self.hl_l2_ex_ts_ms = 0.0
        self.hl_l2_recv_ts_ms = 0.0
        self.hl_l2_recv_mono_ms = None
        self.l2_depth_invalidated = False
        self.degraded = True
        self.degraded_reason = "reconnecting; awaiting fresh l2Book"
        self._rebuild_epoch += 1

    def update_l2(
        self,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
        ex_ts_ms: float,
        recv_ts_ms: float,
        *,
        is_rest_rebuild: bool = False,
        recv_mono_ms: float | None = None,
        expected_epoch: int | None = None,
    ) -> bool:
        """Apply an L2 snapshot. Returns ``False`` (and marks ``degraded``) on monotonic timestamp regression or crossed book."""
        b = [(float(p), float(s)) for p, s in bids if math.isfinite(float(p)) and math.isfinite(float(s)) and float(p) > 0 and float(s) > 0]
        a = [(float(p), float(s)) for p, s in asks if math.isfinite(float(p)) and math.isfinite(float(s)) and float(p) > 0 and float(s) > 0]
        if not b or not a or b[0][0] >= a[0][0]:
            self.degraded = True
            self.degraded_reason = "crossed or empty HL l2Book"
            return False
        if is_rest_rebuild:
            # Ignore stale REST rebuild if a newer valid snapshot already landed since rebuild started
            stale_vs_live = self.hl_last_seq_ms > ex_ts_ms and (
                expected_epoch is None or self._rebuild_epoch > expected_epoch
            )
            if stale_vs_live:
                if self.bids and self.asks and self.bids[0][0] < self.asks[0][0]:
                    self.degraded = False
                    self.degraded_reason = None
                    self.hl_bbo_last_seq_ms = 0.0
                    return True
                return False
        elif self.hl_last_seq_ms > 0 and ex_ts_ms < self.hl_last_seq_ms:
            self.seq_gaps += 1
            self.degraded = True
            self.degraded_reason = f"HL l2Book ts regression ({ex_ts_ms:.0f} < {self.hl_last_seq_ms:.0f})"
            return False
        # Hyperliquid l2Book delivers full snapshots: any valid uncrossed snapshot with newer exchange ts recovers degraded state
        clear_degraded = (
            is_rest_rebuild
            or (self.degraded and (self.hl_last_seq_ms == 0.0 or ex_ts_ms > self.hl_last_seq_ms))
        )
        self.prev_bids = [] if clear_degraded else self.bids
        self.prev_asks = [] if clear_degraded else self.asks
        self.bids, self.asks = b, a
        self.hl_ex_ts_ms = float(ex_ts_ms)
        self.hl_recv_ts_ms = float(recv_ts_ms)
        self.hl_recv_mono_ms = float(recv_mono_ms) if recv_mono_ms is not None else self.hl_recv_mono_ms
        self.hl_l2_ex_ts_ms = float(ex_ts_ms)
        self.hl_l2_recv_ts_ms = float(recv_ts_ms)
        self.hl_l2_recv_mono_ms = float(recv_mono_ms) if recv_mono_ms is not None else self.hl_l2_recv_mono_ms
        self.l2_depth_invalidated = False
        self.hl_last_seq_ms = float(ex_ts_ms)
        self.tick_seq += 1
        self._rebuild_epoch += 1
        if clear_degraded:
            self.degraded = False
            self.degraded_reason = None
            self.hl_bbo_last_seq_ms = 0.0
        return True

    def update_bbo(
        self,
        bid: float,
        bid_sz: float,
        ask: float,
        ask_sz: float,
        ex_ts_ms: float,
        recv_ts_ms: float,
        *,
        recv_mono_ms: float | None = None,
    ) -> bool:
        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > 0 and bid < ask):
            self.degraded = True
            self.degraded_reason = "invalid or crossed HL bbo"
            return False
        if self.hl_bbo_last_seq_ms > 0 and ex_ts_ms < self.hl_bbo_last_seq_ms:
            self.seq_gaps += 1
            self.degraded = True
            self.degraded_reason = f"HL bbo ts regression ({ex_ts_ms:.0f} < {self.hl_bbo_last_seq_ms:.0f})"
            return False
        self.hl_bbo_last_seq_ms = float(ex_ts_ms)
        if self.hl_last_seq_ms > 0 and ex_ts_ms < self.hl_last_seq_ms:
            return True  # ignore older cross-channel bbo without overwriting newer l2Book touch or latching degraded

        max_drift_ms = L2_MAX_DRIFT_S * 1000.0
        ex_drift_ms = (float(ex_ts_ms) - self.hl_l2_ex_ts_ms) if self.hl_l2_ex_ts_ms > 0 else 0.0
        mono_drift_ms = (
            (float(recv_mono_ms) - self.hl_l2_recv_mono_ms)
            if (recv_mono_ms is not None and self.hl_l2_recv_mono_ms is not None)
            else 0.0
        )
        wall_drift_ms = (
            (float(recv_ts_ms) - self.hl_l2_recv_ts_ms)
            if (self.hl_l2_recv_mono_ms is None and self.hl_l2_recv_ts_ms > 0)
            else 0.0
        )
        drift_exceeded = (ex_drift_ms > max_drift_ms) or (mono_drift_ms > max_drift_ms) or (wall_drift_ms > max_drift_ms)
        bid_crossed = len(self.bids) > 1 and (self.bids[1][0] >= bid or self.bids[1][0] >= ask)
        ask_crossed = len(self.asks) > 1 and (self.asks[1][0] <= ask or self.asks[1][0] <= bid)
        has_deeper = len(self.bids) > 1 or len(self.asks) > 1

        if bid_crossed or ask_crossed or (has_deeper and drift_exceeded):
            # Invalidate stale/crossed deeper L2 levels so SaR never computes against stale depth
            self.prev_bids = list(self.bids)
            self.prev_asks = list(self.asks)
            self.bids = [(bid, bid_sz)]
            self.asks = [(ask, ask_sz)]
            self.l2_depth_invalidated = True
        else:
            if drift_exceeded:
                self.l2_depth_invalidated = True
            if self.bids:
                self.prev_bids = list(self.bids)
                self.bids[0] = (bid, bid_sz)
            else:
                self.bids = [(bid, bid_sz)]
            if self.asks:
                self.prev_asks = list(self.asks)
                self.asks[0] = (ask, ask_sz)
            else:
                self.asks = [(ask, ask_sz)]
        self.hl_ex_ts_ms = max(self.hl_ex_ts_ms, float(ex_ts_ms))
        self.hl_recv_ts_ms = float(recv_ts_ms)
        self.hl_recv_mono_ms = float(recv_mono_ms) if recv_mono_ms is not None else self.hl_recv_mono_ms
        self.tick_seq += 1
        self._rebuild_epoch += 1
        return True

    def update_cex(
        self,
        venue: str,
        bid: float,
        ask: float,
        ex_ts_ms: float,
        recv_ts_ms: float,
        *,
        recv_mono_ms: float | None = None,
    ) -> None:
        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > 0 and bid < ask):
            return
        prev = self.cex.get(venue)
        if prev is not None and ex_ts_ms < prev.ex_ts_ms:
            return  # ignore out-of-order CEX frames
        self.cex[venue] = CexQuote(
            venue=venue, bid=bid, ask=ask, mid=0.5 * (bid + ask),
            ex_ts_ms=ex_ts_ms, recv_ts_ms=recv_ts_ms, recv_mono_ms=recv_mono_ms,
        )

    def cex_median_mid(
        self,
        now_ms: float,
        stale_ms: float = 5000.0,
        *,
        now_mono_ms: float | None = None,
    ) -> tuple[float, float, int]:
        """Return ``(median_mid, median_lag_ms, n_venues)`` across fresh CEX feeds, dropping >150bps outliers vs median."""
        mono = (time.monotonic() * 1000.0) if now_mono_ms is None else float(now_mono_ms)
        fresh = [
            q for q in self.cex.values()
            if math.isfinite(q.mid) and q.mid > 0
            and ((mono - q.recv_mono_ms) <= stale_ms if q.recv_mono_ms is not None else (now_ms - q.recv_ts_ms) <= stale_ms)
        ]
        if not fresh:
            return float("nan"), float("nan"), 0
        mids = sorted(q.mid for q in fresh)
        raw_med = mids[len(mids) // 2]
        if len(fresh) >= 3:
            kept = [q for q in fresh if abs(q.mid - raw_med) / raw_med * 1e4 <= 150.0]
            if kept:
                fresh = kept
        mids = sorted(q.mid for q in fresh)
        lags = sorted(q.lag_ms for q in fresh)
        return mids[len(mids) // 2], lags[len(lags) // 2], len(fresh)

    def is_stale(
        self,
        now_ms: float,
        stale_ms: float = 5000.0,
        *,
        now_mono_ms: float | None = None,
    ) -> bool:
        if self.hl_recv_mono_ms is not None:
            mono = (time.monotonic() * 1000.0) if now_mono_ms is None else float(now_mono_ms)
            return (mono - self.hl_recv_mono_ms) > stale_ms
        return self.hl_recv_ts_ms <= 0 or (now_ms - self.hl_recv_ts_ms) > stale_ms

    def metrics(self, sar_notional_usd: float = 2500.0) -> dict[str, float]:
        return lob_metrics(self.bids, self.asks, sar_notional_usd=sar_notional_usd)

    @property
    def hl_lag_ms(self) -> float:
        return (self.hl_recv_ts_ms - self.hl_ex_ts_ms) if (self.hl_recv_ts_ms > 0 and self.hl_ex_ts_ms > 0) else float("nan")


def _f(x, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _iso_ms(s: str | None) -> float:
    if not s:
        return time.time() * 1000.0
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000.0
    except ValueError:
        return time.time() * 1000.0


class HLWebSocketFeed:
    """Managed async WebSocket multiplexer running on a dedicated thread with safe snapshot polling."""

    def __init__(
        self,
        assets: list[str],
        *,
        hl_coin_map: dict[str, str] | None = None,
        hl_ws_url: str | None = None,
        hl_api_url: str | None = None,
        wallet: str | None = None,
        vault_address: str | None = None,
        stale_ms: float | None = None,
        idle_reconnect_s: float = HL_IDLE_RECONNECT_S,
        data_reconnect_s: float = HL_DATA_RECONNECT_S,
        on_trade: Callable[[TradeTick], None] | None = None,
        on_l2: Callable[[str, AssetBookState], None] | None = None,
        on_user_event: Callable[[str, dict], None] | None = None,
        on_gap: Callable[[str, str], None] | None = None,
        on_reconnect: Callable[[], None] | None = None,
        rebuild_min_interval_s: float = 2.0,
    ):
        self.assets = [a.upper() for a in assets]
        self.hl_ws_url = hl_ws_url or config.HL_WS_URL
        self.hl_api_url = hl_api_url or config.HL_API_URL
        self.vault_address = (
            vault_address if vault_address is not None else os.getenv("HL_VAULT_ADDRESS", "")
        ).strip()
        if wallet is not None:
            self.wallet = (self.vault_address or wallet).strip() if vault_address else wallet.strip()
        else:
            self.wallet = (self.vault_address or config.HL_WALLET_ADDRESS).strip()
        self.stale_ms = float(config.HL_STALE_MS if stale_ms is None else stale_ms)
        self.idle_reconnect_s = max(0.05, float(idle_reconnect_s))
        self.data_reconnect_s = max(self.idle_reconnect_s, float(data_reconnect_s))
        self.on_trade = on_trade
        self.on_l2 = on_l2
        self.on_user_event = on_user_event
        self.on_gap = on_gap
        self.on_reconnect = on_reconnect
        self.rebuild_min_interval_s = max(0.2, float(rebuild_min_interval_s))
        self.states: dict[str, AssetBookState] = {a: AssetBookState(asset=a) for a in self.assets}
        self._hl_coins: dict[str, str] = {str(k).upper(): str(v).strip() for k, v in (hl_coin_map or {}).items() if str(v).strip()}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected_hl = False
        self.connected_cex: dict[str, bool] = {}
        self.reconnects = 0
        self.idle_reconnects = 0
        self.last_stale_assets: list[str] = []
        self.last_stale_count: int = 0
        self._lock = threading.Lock()
        self._asset_locks: dict[str, threading.Lock] = {a: threading.Lock() for a in self.assets}
        self._rebuild_inflight: set[str] = set()
        self._last_rebuild_mono: dict[str, float] = {}
        self._hl_pending_subs: list[str] = []
        self._hl_pending_unsubs: list[str] = []
        self._cex_gen = 0

    def _hl_coin(self, asset: str) -> str:
        """Return Hyperliquid's case-sensitive wire coin name (e.g. ``kPEPE`` for internal key ``KPEPE``)."""
        key = str(asset or "").upper()
        return self._hl_coins.get(key) or asset

    def _get_asset_lock(self, asset: str) -> threading.Lock:
        with self._lock:
            lk = self._asset_locks.get(asset)
            if lk is None:
                lk = threading.Lock()
                self._asset_locks[asset] = lk
            return lk

    def add_assets(self, new_assets: list[str], *, hl_coin_map: dict[str, str] | None = None) -> list[str]:
        """Dynamically add assets (e.g. open positions or newly loaded model symbols) to live WS feeds."""
        added: list[str] = []
        with self._lock:
            if hl_coin_map:
                for k, v in hl_coin_map.items():
                    sv = str(v or "").strip()
                    if sv:
                        self._hl_coins[str(k).upper()] = sv
            for raw in new_assets:
                a = str(raw or "").upper().strip()
                if not a or a in self.states:
                    continue
                self.assets.append(a)
                self.states[a] = AssetBookState(asset=a)
                self._asset_locks[a] = threading.Lock()
                self._hl_pending_subs.append(a)
                added.append(a)
            if added:
                self._cex_gen += 1
        if added:
            log.info("hl_ws dynamically added %d asset(s): %s", len(added), ",".join(added))
        return added

    def sync_assets(self, target_assets: list[str], *, hl_coin_map: dict[str, str] | None = None) -> tuple[list[str], list[str]]:
        """Add new top-N assets and unsubscribe removed assets (caller retains open positions & model symbols)."""
        want = {str(raw or "").upper().strip() for raw in target_assets if str(raw or "").strip()}
        added: list[str] = []
        removed: list[str] = []
        with self._lock:
            if hl_coin_map:
                for k, v in hl_coin_map.items():
                    sv = str(v or "").strip()
                    if sv:
                        self._hl_coins[str(k).upper()] = sv
            for a in sorted(want):
                if a not in self.states:
                    self.assets.append(a)
                    self.states[a] = AssetBookState(asset=a)
                    self._asset_locks[a] = threading.Lock()
                    self._hl_pending_subs.append(a)
                    added.append(a)
            for a in list(self.assets):
                if a not in want:
                    self.assets.remove(a)
                    self.states.pop(a, None)
                    self._asset_locks.pop(a, None)
                    self._hl_pending_unsubs.append(a)
                    removed.append(a)
            if added or removed:
                self._cex_gen += 1
        if added or removed:
            log.info("hl_ws rotated subscriptions: +%d -%d", len(added), len(removed))
        return added, removed

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="hl_ws_feed", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def stale_assets(self, now_ms: float | None = None, *, now_mono_ms: float | None = None) -> list[str]:
        """Return sorted list of subscribed assets whose HL book is stale past ``self.stale_ms``."""
        now = time.time() * 1000.0 if now_ms is None else now_ms
        mono = time.monotonic() * 1000.0 if now_mono_ms is None else now_mono_ms
        return sorted(a for a, s in list(self.states.items()) if s.is_stale(now, self.stale_ms, now_mono_ms=mono))

    def health_snapshot(self, now_ms: float | None = None, *, now_mono_ms: float | None = None) -> dict:
        """Return structured per-asset health snapshot including stale and degraded asset lists."""
        now = time.time() * 1000.0 if now_ms is None else now_ms
        mono = time.monotonic() * 1000.0 if now_mono_ms is None else now_mono_ms
        degraded = sorted(a for a, s in list(self.states.items()) if s.degraded)
        stale = self.stale_assets(now, now_mono_ms=mono)
        ok, reason = self.healthy(now, now_mono_ms=mono)
        return {
            "ok": ok,
            "reason": reason,
            "connected_hl": bool(self.connected_hl),
            "n_assets": len(self.states),
            "stale_count": len(stale),
            "stale_assets": stale,
            "degraded_assets": degraded,
        }

    def healthy(self, now_ms: float | None = None, *, now_mono_ms: float | None = None) -> tuple[bool, str]:
        now = time.time() * 1000.0 if now_ms is None else now_ms
        mono = time.monotonic() * 1000.0 if now_mono_ms is None else now_mono_ms
        if not self.connected_hl:
            self.last_stale_assets = sorted(self.states.keys())
            self.last_stale_count = len(self.last_stale_assets)
            return False, "HL WebSocket disconnected"
        degraded = [f"{a}: {s.degraded_reason}" for a, s in list(self.states.items()) if s.degraded]
        stale = sorted(a for a, s in list(self.states.items()) if s.is_stale(now, self.stale_ms, now_mono_ms=mono))
        self.last_stale_assets = stale
        self.last_stale_count = len(stale)
        if degraded:
            return False, "; ".join(degraded[:3])
        if stale:
            sample = ", ".join(stale[:5]) + ("..." if len(stale) > 5 else "")
            return False, f"{len(stale)}/{len(self.states)} HL books stale > {self.stale_ms:.0f}ms ({sample})"
        return True, "ok"

    def _schedule_rebuild_l2(self, asset: str) -> bool:
        """Deduped, rate-limited REST L2 rebuild trigger (safe across concurrent l2Book/bbo gaps)."""
        now_m = time.monotonic()
        with self._lock:
            if asset in self._rebuild_inflight:
                return False
            last = self._last_rebuild_mono.get(asset, -1e9)
            if (now_m - last) < self.rebuild_min_interval_s:
                return False
            self._rebuild_inflight.add(asset)
            self._last_rebuild_mono[asset] = now_m
        threading.Thread(target=self._rebuild_l2_rest, args=(asset,), daemon=True).start()
        return True

    def _rebuild_l2_rest(self, asset: str) -> None:
        """Rebuild full L2 snapshot via REST after any sequence/timestamp regression, crossed book, or reconnect."""
        try:
            st = self.states.get(asset)
            if st is None:
                return
            lk = self._get_asset_lock(asset)
            with lk:
                req_epoch = st._rebuild_epoch
            with httpx.Client(timeout=6.0) as cli:
                j = cli.post(self.hl_api_url, json={"type": "l2Book", "coin": self._hl_coin(asset)}).json() or {}
            lvls = j.get("levels") or [[], []]
            bids = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[0]]
            asks = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[1]]
            ex_ms = _f(j.get("time"), time.time() * 1000.0)
            recv_wall = time.time() * 1000.0
            recv_mono = time.monotonic() * 1000.0
            with lk:
                cur = self.states.get(asset)
                if cur is not None:
                    applied = cur.update_l2(
                        bids, asks, ex_ms, recv_wall,
                        is_rest_rebuild=True, recv_mono_ms=recv_mono, expected_epoch=req_epoch,
                    )
                    if applied:
                        log.info("hl_ws rebuilt L2 snapshot for %s via REST", asset)
        except Exception as e:
            log.warning("hl_ws REST rebuild failed for %s: %s", asset, e)
        finally:
            with self._lock:
                self._rebuild_inflight.discard(asset)

    def _run_loop(self) -> None:
        asyncio.run(self._main_async())

    async def _main_async(self) -> None:
        tasks = [
            asyncio.create_task(self._hl_loop()),
            asyncio.create_task(self._binance_loop()),
            asyncio.create_task(self._bybit_loop()),
            asyncio.create_task(self._okx_loop()),
            asyncio.create_task(self._coinbase_loop()),
        ]
        while not self._stop.is_set():
            await asyncio.sleep(0.25)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _hl_loop(self) -> None:
        import websockets

        backoff = 1.0
        while not self._stop.is_set():
            try:
                async with websockets.connect(
                    self.hl_ws_url,
                    open_timeout=WS_OPEN_TIMEOUT_S,
                    ping_interval=WS_PING_INTERVAL_S,
                    ping_timeout=WS_PING_TIMEOUT_S,
                    max_size=4 * 1024 * 1024,
                ) as ws:
                    self.connected_hl = True
                    got_data = False
                    last_app_ping = time.monotonic()
                    last_msg_mono = last_app_ping
                    last_data_mono = last_app_ping
                    with self._lock:
                        cur_assets = list(self.assets)
                        self._hl_pending_subs.clear()
                        self._hl_pending_unsubs.clear()
                        is_reconn = self.reconnects > 0
                    reconn_at: float | None = None
                    if is_reconn:
                        for a in cur_assets:
                            st = self.states.get(a)
                            if st is not None:
                                with self._get_asset_lock(a):
                                    st.reset_for_reconnect()
                        if self.on_reconnect:
                            cb = self.on_reconnect

                            def _run_on_reconnect() -> None:
                                try:
                                    cb()
                                except Exception as e:
                                    log.warning("hl_ws on_reconnect callback error: %s", e)

                            threading.Thread(target=_run_on_reconnect, name="hl_ws_on_reconnect", daemon=True).start()
                    for a in cur_assets:
                        wire_coin = self._hl_coin(a)
                        for typ in ("l2Book", "bbo", "trades", "activeAssetCtx"):
                            await asyncio.wait_for(
                                ws.send(json.dumps({"method": "subscribe", "subscription": {"type": typ, "coin": wire_coin}})),
                                timeout=WS_SEND_TIMEOUT_S,
                            )
                    if is_reconn:
                        reconn_at = time.monotonic()
                    if self.wallet:
                        for typ in ("orderUpdates", "userFills", "userFundings"):
                            await asyncio.wait_for(
                                ws.send(json.dumps({"method": "subscribe", "subscription": {"type": typ, "user": self.wallet}})),
                                timeout=WS_SEND_TIMEOUT_S,
                            )
                    recv_timeout = min(2.0, max(0.05, self.idle_reconnect_s * 0.25))
                    ping_interval = min(HL_APP_PING_INTERVAL_S, max(0.05, self.idle_reconnect_s * 0.5))
                    while not self._stop.is_set():
                        with self._lock:
                            pending = list(self._hl_pending_subs)
                            unsubs = list(self._hl_pending_unsubs)
                            self._hl_pending_subs.clear()
                            self._hl_pending_unsubs.clear()
                        for a in unsubs:
                            wire_coin = self._hl_coin(a)
                            for typ in ("l2Book", "bbo", "trades", "activeAssetCtx"):
                                await asyncio.wait_for(
                                    ws.send(json.dumps({"method": "unsubscribe", "subscription": {"type": typ, "coin": wire_coin}})),
                                    timeout=WS_SEND_TIMEOUT_S,
                                )
                            if a in cur_assets:
                                cur_assets.remove(a)
                        if pending:
                            had_assets = bool(cur_assets)
                            for a in pending:
                                wire_coin = self._hl_coin(a)
                                for typ in ("l2Book", "bbo", "trades", "activeAssetCtx"):
                                    await asyncio.wait_for(
                                        ws.send(json.dumps({"method": "subscribe", "subscription": {"type": typ, "coin": wire_coin}})),
                                        timeout=WS_SEND_TIMEOUT_S,
                                    )
                                if a not in cur_assets:
                                    cur_assets.append(a)
                            if not had_assets:
                                last_data_mono = time.monotonic()
                        now_m = time.monotonic()
                        if (now_m - last_msg_mono) >= self.idle_reconnect_s:
                            self.idle_reconnects += 1
                            raise TimeoutError(f"Hyperliquid WS idle for {now_m - last_msg_mono:.1f}s (no frames); forcing reconnect")
                        if cur_assets and (now_m - last_data_mono) >= self.data_reconnect_s:
                            self.idle_reconnects += 1
                            raise TimeoutError(f"Hyperliquid WS market data silent for {now_m - last_data_mono:.1f}s; forcing reconnect")
                        if (now_m - last_app_ping) >= ping_interval:
                            await asyncio.wait_for(ws.send(json.dumps({"method": "ping"})), timeout=WS_SEND_TIMEOUT_S)
                            last_app_ping = now_m
                        # Retry REST L2 rebuild for any still-degraded book (deferring fresh reconnects to WS l2Book push first)
                        reconn_grace_s = max(self.stale_ms / 1000.0, 5.0)
                        for a_deg in list(cur_assets):
                            st_deg = self.states.get(a_deg)
                            if st_deg is None or not st_deg.degraded:
                                continue
                            if st_deg.degraded_reason == "reconnecting; awaiting fresh l2Book":
                                if reconn_at is not None and (now_m - reconn_at) >= reconn_grace_s:
                                    self._schedule_rebuild_l2(a_deg)
                            else:
                                self._schedule_rebuild_l2(a_deg)
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
                        except asyncio.TimeoutError:
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError as e:
                            log.warning("hl_ws ignoring non-JSON HL frame: %s", e)
                            continue
                        recv_mono = time.monotonic()
                        last_msg_mono = recv_mono
                        recv_ms = time.time() * 1000.0
                        is_data = self._handle_hl_msg(msg, recv_ms, recv_mono_ms=recv_mono * 1000.0)
                        if is_data:
                            last_data_mono = recv_mono
                            if not got_data:
                                got_data = True
                                backoff = 1.0
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.reconnects += 1
                log.warning("hl_ws Hyperliquid error (retry in %.1fs): %s", backoff, e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, WS_MAX_BACKOFF_S)
            finally:
                self.connected_hl = False
        self.connected_hl = False

    def _handle_hl_msg(self, msg: dict, recv_ms: float, *, recv_mono_ms: float | None = None) -> bool:
        """Process one HL WS frame; returns ``True`` only for matched market-data updates."""
        ch = msg.get("channel")
        if ch in ("pong", "subscriptionResponse"):
            return False
        data = msg.get("data")
        mono = (time.monotonic() * 1000.0) if recv_mono_ms is None else float(recv_mono_ms)
        if ch == "l2Book" and isinstance(data, dict):
            a = str(data.get("coin") or "").upper()
            st = self.states.get(a)
            if not st:
                return False
            lvls = data.get("levels") or [[], []]
            bids = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[0]]
            asks = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[1]]
            with self._get_asset_lock(a):
                ok = st.update_l2(bids, asks, _f(data.get("time"), recv_ms), recv_ms, recv_mono_ms=mono)
            if not ok:
                if self.on_gap:
                    self.on_gap(a, st.degraded_reason or "l2Book gap")
                self._schedule_rebuild_l2(a)
            elif self.on_l2:
                self.on_l2(a, st)
            return True
        elif ch == "bbo" and isinstance(data, dict):
            a = str(data.get("coin") or "").upper()
            st = self.states.get(a)
            bbo = data.get("bbo") or []
            if st and len(bbo) == 2 and bbo[0] and bbo[1]:
                with self._get_asset_lock(a):
                    ok = st.update_bbo(
                        _f(bbo[0]["px"], 0.0), _f(bbo[0]["sz"], 0.0),
                        _f(bbo[1]["px"], 0.0), _f(bbo[1]["sz"], 0.0),
                        _f(data.get("time"), recv_ms), recv_ms, recv_mono_ms=mono,
                    )
                if not ok:
                    if self.on_gap:
                        self.on_gap(a, st.degraded_reason or "bbo gap")
                    self._schedule_rebuild_l2(a)
                return True
            return False
        elif ch == "trades" and isinstance(data, list):
            saw_data = False
            for t in data:
                a = str(t.get("coin") or "").upper()
                st = self.states.get(a)
                if not st:
                    continue
                px, sz = _f(t.get("px"), 0.0), _f(t.get("sz"), 0.0)
                if px <= 0 or sz <= 0:
                    continue
                tick = TradeTick(
                    asset=a, venue="hyperliquid", px=px, sz=sz, usd=px * sz,
                    is_buy=str(t.get("side") or "").upper() == "B", is_liq=False,
                    ex_ts_ms=_f(t.get("time"), recv_ms), recv_ts_ms=recv_ms, tid=int(t.get("tid") or 0),
                )
                st.recent_trades.append(tick)
                st.tick_seq += 1
                saw_data = True
                if self.on_trade:
                    self.on_trade(tick)
            return saw_data
        elif ch == "activeAssetCtx" and isinstance(data, dict):
            a = str(data.get("coin") or "").upper()
            st = self.states.get(a)
            ctx = data.get("ctx") or {}
            if st and isinstance(ctx, dict):
                st.mark_px = _f(ctx.get("markPx"), st.mark_px)
                st.oracle_px = _f(ctx.get("oraclePx"), st.oracle_px)
                st.funding_1h = _f(ctx.get("funding"), st.funding_1h)
                st.open_interest = _f(ctx.get("openInterest"), st.open_interest)
                prem = _f(ctx.get("premium"))
                if math.isfinite(prem):
                    st.premium_bps = prem * 1e4
                st.day_ntl_vlm = _f(ctx.get("dayNtlVlm"), st.day_ntl_vlm)
                return True
            return False
        elif ch in ("orderUpdates", "userFills", "userFundings") and self.on_user_event:
            self.on_user_event(ch, data if isinstance(data, dict) else {"items": data})
            return False
        return False

    async def _binance_loop(self) -> None:
        import websockets

        backoff = 1.0
        while not self._stop.is_set():
            with self._lock:
                cur_assets = list(self.assets)
                my_gen = self._cex_gen
            streams = "/".join(
                s for a in cur_assets for s in (f"{a.lower()}usdt@bookTicker", f"{a.lower()}usdt@forceOrder")
            )
            url = f"wss://fstream.binance.com/stream?streams={streams}"
            try:
                async with websockets.connect(url, open_timeout=WS_OPEN_TIMEOUT_S, ping_interval=WS_PING_INTERVAL_S, ping_timeout=WS_PING_TIMEOUT_S) as ws:
                    self.connected_cex["binance"] = True
                    backoff = 1.0
                    while not self._stop.is_set():
                        if self._cex_gen != my_gen:
                            break
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue
                        recv_ms = time.time() * 1000.0
                        pkt = json.loads(raw)
                        d = pkt.get("data") or {}
                        if d.get("e") == "forceOrder":
                            o = d.get("o") or {}
                            sym = str(o.get("s") or "").upper()
                            a = sym[:-4] if sym.endswith("USDT") else sym
                            st = self.states.get(a)
                            px, sz = _f(o.get("ap") or o.get("p"), 0.0), _f(o.get("l") or o.get("q"), 0.0)
                            if st and px > 0 and sz > 0:
                                tick = TradeTick(
                                    asset=a, venue="binance_liq", px=px, sz=sz, usd=px * sz,
                                    is_buy=str(o.get("S") or "").upper() == "BUY", is_liq=True,
                                    ex_ts_ms=_f(d.get("E"), recv_ms), recv_ts_ms=recv_ms,
                                )
                                st.recent_trades.append(tick)
                                if self.on_trade:
                                    self.on_trade(tick)
                        else:
                            sym = str(d.get("s") or "").upper()
                            a = sym[:-4] if sym.endswith("USDT") else sym
                            st = self.states.get(a)
                            if st:
                                st.update_cex("binance", _f(d.get("b"), 0.0), _f(d.get("a"), 0.0), _f(d.get("E") or d.get("T"), recv_ms), recv_ms, recv_mono_ms=time.monotonic() * 1000.0)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.connected_cex["binance"] = False
                log.debug("hl_ws binance error: %s", e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, WS_MAX_BACKOFF_S)
        self.connected_cex["binance"] = False

    async def _bybit_loop(self) -> None:
        import websockets

        backoff = 1.0
        while not self._stop.is_set():
            with self._lock:
                cur_assets = list(self.assets)
                my_gen = self._cex_gen
            args = [x for a in cur_assets for x in (f"tickers.{a}USDT", f"allLiquidation.{a}USDT")]
            try:
                async with websockets.connect("wss://stream.bybit.com/v5/public/linear", open_timeout=WS_OPEN_TIMEOUT_S, ping_interval=WS_PING_INTERVAL_S, ping_timeout=WS_PING_TIMEOUT_S) as ws:
                    self.connected_cex["bybit"] = True
                    backoff = 1.0
                    for i in range(0, len(args), 10):
                        await ws.send(json.dumps({"op": "subscribe", "args": args[i:i + 10]}))
                    while not self._stop.is_set():
                        if self._cex_gen != my_gen:
                            break
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue
                        recv_ms = time.time() * 1000.0
                        msg = json.loads(raw)
                        topic = str(msg.get("topic") or "")
                        if topic.startswith("tickers."):
                            a = topic.split(".", 1)[1].replace("USDT", "")
                            st = self.states.get(a)
                            d = msg.get("data") or {}
                            if st and "bid1Price" in d and "ask1Price" in d:
                                st.update_cex("bybit", _f(d["bid1Price"], 0.0), _f(d["ask1Price"], 0.0), _f(msg.get("ts"), recv_ms), recv_ms, recv_mono_ms=time.monotonic() * 1000.0)
                        elif topic.startswith("allLiquidation."):
                            items = msg.get("data") if isinstance(msg.get("data"), list) else []
                            for o in items:
                                sym = str(o.get("s") or "").upper()
                                a = sym[:-4] if sym.endswith("USDT") else sym
                                st = self.states.get(a)
                                px, sz = _f(o.get("p"), 0.0), _f(o.get("v"), 0.0)
                                if st and px > 0 and sz > 0:
                                    tick = TradeTick(
                                        asset=a, venue="bybit_liq", px=px, sz=sz, usd=px * sz,
                                        is_buy=str(o.get("S") or "").upper() == "BUY", is_liq=True,
                                        ex_ts_ms=_f(o.get("T") or msg.get("ts"), recv_ms), recv_ts_ms=recv_ms,
                                    )
                                    st.recent_trades.append(tick)
                                    if self.on_trade:
                                        self.on_trade(tick)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.connected_cex["bybit"] = False
                log.debug("hl_ws bybit error: %s", e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, WS_MAX_BACKOFF_S)
        self.connected_cex["bybit"] = False

    async def _okx_loop(self) -> None:
        import websockets

        backoff = 1.0
        while not self._stop.is_set():
            with self._lock:
                cur_assets = list(self.assets)
                my_gen = self._cex_gen
            args = [{"channel": "tickers", "instId": f"{a}-USDT-SWAP"} for a in cur_assets]
            try:
                async with websockets.connect("wss://ws.okx.com:8443/ws/v5/public", open_timeout=WS_OPEN_TIMEOUT_S, ping_interval=WS_PING_INTERVAL_S, ping_timeout=WS_PING_TIMEOUT_S) as ws:
                    self.connected_cex["okx"] = True
                    backoff = 1.0
                    await ws.send(json.dumps({"op": "subscribe", "args": args}))
                    while not self._stop.is_set():
                        if self._cex_gen != my_gen:
                            break
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue
                        recv_ms = time.time() * 1000.0
                        msg = json.loads(raw)
                        for d in (msg.get("data") or []):
                            inst = str(d.get("instId") or "")
                            a = inst.split("-", 1)[0].upper()
                            st = self.states.get(a)
                            if st and "bidPx" in d and "askPx" in d:
                                st.update_cex("okx", _f(d["bidPx"], 0.0), _f(d["askPx"], 0.0), _f(d.get("ts"), recv_ms), recv_ms, recv_mono_ms=time.monotonic() * 1000.0)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.connected_cex["okx"] = False
                log.debug("hl_ws okx error: %s", e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, WS_MAX_BACKOFF_S)
        self.connected_cex["okx"] = False

    async def _coinbase_loop(self) -> None:
        import websockets

        backoff = 1.0
        while not self._stop.is_set():
            with self._lock:
                cur_assets = list(self.assets)
                my_gen = self._cex_gen
            products = [f"{a}-USD" for a in cur_assets]
            try:
                async with websockets.connect("wss://ws-feed.exchange.coinbase.com", open_timeout=WS_OPEN_TIMEOUT_S, ping_interval=WS_PING_INTERVAL_S, ping_timeout=WS_PING_TIMEOUT_S) as ws:
                    self.connected_cex["coinbase"] = True
                    backoff = 1.0
                    await ws.send(json.dumps({"type": "subscribe", "product_ids": products, "channels": ["ticker"]}))
                    while not self._stop.is_set():
                        if self._cex_gen != my_gen:
                            break
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue
                        recv_ms = time.time() * 1000.0
                        msg = json.loads(raw)
                        if msg.get("type") != "ticker":
                            continue
                        pid = str(msg.get("product_id") or "")
                        a = pid.split("-", 1)[0].upper()
                        st = self.states.get(a)
                        if st and "best_bid" in msg and "best_ask" in msg:
                            st.update_cex("coinbase", _f(msg["best_bid"], 0.0), _f(msg["best_ask"], 0.0), _iso_ms(msg.get("time")), recv_ms, recv_mono_ms=time.monotonic() * 1000.0)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.connected_cex["coinbase"] = False
                log.debug("hl_ws coinbase error: %s", e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, WS_MAX_BACKOFF_S)
        self.connected_cex["coinbase"] = False
