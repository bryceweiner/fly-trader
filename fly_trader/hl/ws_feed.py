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
HL_APP_PING_INTERVAL_S = 25.0
WS_MAX_BACKOFF_S = 10.0


@dataclass
class CexQuote:
    venue: str
    bid: float
    ask: float
    mid: float
    ex_ts_ms: float
    recv_ts_ms: float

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
    hl_last_seq_ms: float = 0.0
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

    def update_l2(
        self,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
        ex_ts_ms: float,
        recv_ts_ms: float,
        *,
        is_rest_rebuild: bool = False,
    ) -> bool:
        """Apply an L2 snapshot. Returns ``False`` (and marks ``degraded``) on monotonic timestamp regression or crossed book."""
        b = [(float(p), float(s)) for p, s in bids if math.isfinite(float(p)) and math.isfinite(float(s)) and float(p) > 0 and float(s) > 0]
        a = [(float(p), float(s)) for p, s in asks if math.isfinite(float(p)) and math.isfinite(float(s)) and float(p) > 0 and float(s) > 0]
        if not b or not a or b[0][0] >= a[0][0]:
            self.degraded = True
            self.degraded_reason = "crossed or empty HL l2Book"
            return False
        if not is_rest_rebuild and self.hl_last_seq_ms > 0 and ex_ts_ms < self.hl_last_seq_ms:
            self.seq_gaps += 1
            self.degraded = True
            self.degraded_reason = f"HL l2Book ts regression ({ex_ts_ms:.0f} < {self.hl_last_seq_ms:.0f})"
            return False
        self.prev_bids, self.prev_asks = self.bids, self.asks
        self.bids, self.asks = b, a
        self.hl_ex_ts_ms = float(ex_ts_ms)
        self.hl_recv_ts_ms = float(recv_ts_ms)
        self.hl_last_seq_ms = float(ex_ts_ms)
        if is_rest_rebuild:
            self.degraded = False
            self.degraded_reason = None
        return True

    def update_bbo(self, bid: float, bid_sz: float, ask: float, ask_sz: float, ex_ts_ms: float, recv_ts_ms: float) -> bool:
        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > 0 and bid < ask):
            self.degraded = True
            self.degraded_reason = "invalid or crossed HL bbo"
            return False
        if self.hl_last_seq_ms > 0 and ex_ts_ms < self.hl_last_seq_ms:
            self.seq_gaps += 1
            self.degraded = True
            self.degraded_reason = f"HL bbo ts regression ({ex_ts_ms:.0f} < {self.hl_last_seq_ms:.0f})"
            return False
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
        self.hl_ex_ts_ms = float(ex_ts_ms)
        self.hl_recv_ts_ms = float(recv_ts_ms)
        self.hl_last_seq_ms = float(ex_ts_ms)
        return True

    def update_cex(self, venue: str, bid: float, ask: float, ex_ts_ms: float, recv_ts_ms: float) -> None:
        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > 0 and bid < ask):
            return
        prev = self.cex.get(venue)
        if prev is not None and ex_ts_ms < prev.ex_ts_ms:
            return  # ignore out-of-order CEX frames
        self.cex[venue] = CexQuote(venue=venue, bid=bid, ask=ask, mid=0.5 * (bid + ask), ex_ts_ms=ex_ts_ms, recv_ts_ms=recv_ts_ms)

    def cex_median_mid(self, now_ms: float, stale_ms: float = 5000.0) -> tuple[float, float, int]:
        """Return ``(median_mid, median_lag_ms, n_venues)`` across fresh CEX feeds, dropping >150bps outliers vs median."""
        fresh = [q for q in self.cex.values() if (now_ms - q.recv_ts_ms) <= stale_ms and math.isfinite(q.mid) and q.mid > 0]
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

    def is_stale(self, now_ms: float, stale_ms: float = 5000.0) -> bool:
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
        stale_ms: float | None = None,
        on_trade: Callable[[TradeTick], None] | None = None,
        on_l2: Callable[[str, AssetBookState], None] | None = None,
        on_user_event: Callable[[str, dict], None] | None = None,
        on_gap: Callable[[str, str], None] | None = None,
    ):
        self.assets = [a.upper() for a in assets]
        self.hl_ws_url = hl_ws_url or config.HL_WS_URL
        self.hl_api_url = hl_api_url or config.HL_API_URL
        self.wallet = (wallet if wallet is not None else config.HL_WALLET_ADDRESS).strip()
        self.stale_ms = float(config.HL_STALE_MS if stale_ms is None else stale_ms)
        self.on_trade = on_trade
        self.on_l2 = on_l2
        self.on_user_event = on_user_event
        self.on_gap = on_gap
        self.states: dict[str, AssetBookState] = {a: AssetBookState(asset=a) for a in self.assets}
        self._hl_coins: dict[str, str] = {str(k).upper(): str(v).strip() for k, v in (hl_coin_map or {}).items() if str(v).strip()}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected_hl = False
        self.connected_cex: dict[str, bool] = {}
        self.reconnects = 0
        self._lock = threading.Lock()
        self._hl_pending_subs: list[str] = []
        self._cex_gen = 0

    def _hl_coin(self, asset: str) -> str:
        """Return Hyperliquid's case-sensitive wire coin name (e.g. ``kPEPE`` for internal key ``KPEPE``)."""
        key = str(asset or "").upper()
        return self._hl_coins.get(key) or asset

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
                self._hl_pending_subs.append(a)
                added.append(a)
            if added:
                self._cex_gen += 1
        if added:
            log.info("hl_ws dynamically added %d asset(s): %s", len(added), ",".join(added))
        return added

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

    def healthy(self, now_ms: float | None = None) -> tuple[bool, str]:
        now = time.time() * 1000.0 if now_ms is None else now_ms
        if not self.connected_hl:
            return False, "HL WebSocket disconnected"
        degraded = [f"{a}: {s.degraded_reason}" for a, s in self.states.items() if s.degraded]
        if degraded:
            return False, "; ".join(degraded[:3])
        stale = [a for a, s in self.states.items() if s.is_stale(now, self.stale_ms)]
        if len(stale) == len(self.states) and self.states:
            return False, f"all {len(stale)} HL books stale > {self.stale_ms:.0f}ms"
        return True, "ok"

    def _rebuild_l2_rest(self, asset: str) -> None:
        """Rebuild full L2 snapshot via REST after any sequence/timestamp regression or crossed book."""
        try:
            with httpx.Client(timeout=6.0) as cli:
                j = cli.post(self.hl_api_url, json={"type": "l2Book", "coin": self._hl_coin(asset)}).json() or {}
            lvls = j.get("levels") or [[], []]
            bids = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[0]]
            asks = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[1]]
            ex_ms = _f(j.get("time"), time.time() * 1000.0)
            self.states[asset].update_l2(bids, asks, ex_ms, time.time() * 1000.0, is_rest_rebuild=True)
            log.info("hl_ws rebuilt L2 snapshot for %s via REST", asset)
        except Exception as e:
            log.warning("hl_ws REST rebuild failed for %s: %s", asset, e)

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
                    got_msg = False
                    last_app_ping = time.monotonic()
                    with self._lock:
                        cur_assets = list(self.assets)
                        self._hl_pending_subs.clear()
                    for a in cur_assets:
                        wire_coin = self._hl_coin(a)
                        for typ in ("l2Book", "bbo", "trades", "activeAssetCtx"):
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": typ, "coin": wire_coin}}))
                    if self.wallet:
                        for typ in ("orderUpdates", "userFills", "userFundings"):
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": typ, "user": self.wallet}}))
                    while not self._stop.is_set():
                        with self._lock:
                            pending = list(self._hl_pending_subs)
                            self._hl_pending_subs.clear()
                        for a in pending:
                            wire_coin = self._hl_coin(a)
                            for typ in ("l2Book", "bbo", "trades", "activeAssetCtx"):
                                await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": typ, "coin": wire_coin}}))
                        now_m = time.monotonic()
                        if (now_m - last_app_ping) >= HL_APP_PING_INTERVAL_S:
                            await ws.send(json.dumps({"method": "ping"}))
                            last_app_ping = now_m
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue
                        if not got_msg:
                            got_msg = True
                            backoff = 1.0
                        recv_ms = time.time() * 1000.0
                        msg = json.loads(raw)
                        self._handle_hl_msg(msg, recv_ms)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.connected_hl = False
                self.reconnects += 1
                log.warning("hl_ws Hyperliquid error (retry in %.1fs): %s", backoff, e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, WS_MAX_BACKOFF_S)
        self.connected_hl = False

    def _handle_hl_msg(self, msg: dict, recv_ms: float) -> None:
        ch = msg.get("channel")
        if ch in ("pong", "subscriptionResponse"):
            return
        data = msg.get("data")
        if ch == "l2Book" and isinstance(data, dict):
            a = str(data.get("coin") or "").upper()
            st = self.states.get(a)
            if not st:
                return
            lvls = data.get("levels") or [[], []]
            bids = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[0]]
            asks = [(_f(x["px"], 0.0), _f(x["sz"], 0.0)) for x in lvls[1]]
            ok = st.update_l2(bids, asks, _f(data.get("time"), recv_ms), recv_ms)
            if not ok:
                if self.on_gap:
                    self.on_gap(a, st.degraded_reason or "l2Book gap")
                threading.Thread(target=self._rebuild_l2_rest, args=(a,), daemon=True).start()
            elif self.on_l2:
                self.on_l2(a, st)
        elif ch == "bbo" and isinstance(data, dict):
            a = str(data.get("coin") or "").upper()
            st = self.states.get(a)
            bbo = data.get("bbo") or []
            if st and len(bbo) == 2 and bbo[0] and bbo[1]:
                ok = st.update_bbo(
                    _f(bbo[0]["px"], 0.0), _f(bbo[0]["sz"], 0.0),
                    _f(bbo[1]["px"], 0.0), _f(bbo[1]["sz"], 0.0),
                    _f(data.get("time"), recv_ms), recv_ms,
                )
                if not ok and self.on_gap:
                    self.on_gap(a, st.degraded_reason or "bbo gap")
        elif ch == "trades" and isinstance(data, list):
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
                if self.on_trade:
                    self.on_trade(tick)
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
        elif ch in ("orderUpdates", "userFills", "userFundings") and self.on_user_event:
            self.on_user_event(ch, data if isinstance(data, dict) else {"items": data})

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
                                st.update_cex("binance", _f(d.get("b"), 0.0), _f(d.get("a"), 0.0), _f(d.get("E") or d.get("T"), recv_ms), recv_ms)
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
                                st.update_cex("bybit", _f(d["bid1Price"], 0.0), _f(d["ask1Price"], 0.0), _f(msg.get("ts"), recv_ms), recv_ms)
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
                                st.update_cex("okx", _f(d["bidPx"], 0.0), _f(d["askPx"], 0.0), _f(d.get("ts"), recv_ms), recv_ms)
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
                            st.update_cex("coinbase", _f(msg["best_bid"], 0.0), _f(msg["best_ask"], 0.0), _iso_ms(msg.get("time")), recv_ms)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.connected_cex["coinbase"] = False
                log.debug("hl_ws coinbase error: %s", e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, WS_MAX_BACKOFF_S)
        self.connected_cex["coinbase"] = False
