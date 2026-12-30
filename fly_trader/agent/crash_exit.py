"""Crash exit, Solana (Bryce, 2026-11-07: "If we see it drop 25% in 5 minutes or less we should exit immediately. If it
passes the bar later and we rebuy, then fine").

On 2026-11-07 the wallet bought 519AMD at 04:08; from 04:31 to 04:38 its holders sold ~75 SOL and the price fell 90 %;
the position was held to its 240 minutes and sold at -82 % (-0.195 SOL). Replayed over every Solana trade since 10-17
(data/scratch/crash_exit_20261107): selling the moment a held coin is 25 % under its high of the last 5 minutes made
live +0.30 SOL since 10-28 instead of -0.24, and 519AMD -25 % instead of -82 %; the same rule read once a minute, on
the minute's close, made nothing (-0.22). So it watches every swap, not the minutes. On Robinhood Chain it lost in every
variant: not used there (markets.RULES 'crash_exit', 'crash_rebuy_cooldown').

- ``observe`` (ingest/pumpstream.Aggregator.ingest, each PumpSwap leg it keeps): a coin a Solana book holds keeps its
  prices of the last ``WINDOW_S``; a price ``DROP`` or more under their high (the entry price counted while inside the
  window, nothing before the entry) is a crash: noted (``crashed``), and the wallet's position, if any, is sold at once
  from a thread of its own (agent/fly_live.LiveMirror.crash_exit, the forced slippage), tried again on later prices
  while it is still open. Cheap on the stream's thread: dictionary reads; the database and the order go to ``_POOL``.
- Paper books (agent/paper_trading.plan_minute) sell a position whose coin crashed after its entry, in the minute's
  bookkeeping, as forced 'crash' exits, at the first price the stream saw ``FILL_DELAY_S`` or more after the crash
  (about when the wallet's sale lands; the crash's own price until one comes): a paper fill at the crash's very price
  would beat the wallet's on every crash and read as an execution gap (agent/fly_live.LiveMirror.gap).
- A crashed coin is not bought again by a book that sold it in a crash for ``config.CRASH_REBUY_COOLDOWN_MIN`` (60 min;
  agent/paper_trading.cooling, rail 'crashed'), then whenever it passes the bar again: from 11-07 to 11-18 the
  wallet's rebuys within an hour of a crash sale lost 25 of 29 times, -0.586 SOL (data/scratch/bear_20261118).
- The held coins are re-read every ``REFRESH_S`` (a new position is watched within seconds of its entry).
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from .. import markets
from ..db.apilog import record_event
from ..db.connection import transaction

log = logging.getLogger(__name__)
DROP = 0.25                 # a fall this deep under the window's high is a crash
WINDOW_S = 300.0            # the window's length: 5 minutes
REFRESH_S = 5.0             # the held coins re-read this often
RETRY_S = 15.0              # a crashed coin's live sale is sent again this long after the last try while it stays open
KEEP_S = 86_400.0           # a crash is remembered this long (a paper position of the coin opened before it still sells)
FILL_DELAY_S = 5.0          # paper's crash sale: the first price this long after the crash (the wallet's sale: order, signer, landing)
CONFIRMED_COMMITMENTS = frozenset({"confirmed", "finalized"})
MIN_CRASH_TRADE_SOL = 0.5   # minimum trade size (SOL) for unconfirmed/processed swaps to corroborate a crash
MIN_CORROBORATING_SWAPS = 2 # distinct tx signatures / swaps required to corroborate small unconfirmed crash ticks
CORROBORATE_WINDOW_S = 30.0 # window over which unconfirmed crash ticks accumulate corroboration
_REFRESH_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="crash-refresh")
_SELL_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="crash-exit")


class Watch:
    def __init__(self, quote_fn=None):
        self.lock = threading.Lock()
        self.held: dict[str, tuple[float, float]] = {}          # mint -> (first open position's entry, epoch s; its entry price)
        self.held_entries: dict[str, list[tuple[float, float]]] = {}  # mint -> all open positions' (opened_at epoch s, entry_price)
        self.chain_of: dict[str, str] = {}                      # mint -> actual chain of the open position(s)
        self.pool_of: dict[str, set[str] | str | None] = {}     # mint -> expected pool address(es) of open position(s)
        self.ticks: dict[str, deque] = {}                       # mint -> (epoch s, price) of the last WINDOW_S
        self.crashes: dict[str, list] = {}                      # mint -> [epoch s, price, the window's high, paper's fill or None, confirmed]
        self._crash_mono: dict[str, float] = {}                 # mint -> monotonic time when crash was recorded
        self._pending_crash: dict[str, deque] = {}              # mint -> (epoch s, price, sig_key, trade_sol) unconfirmed crash candidates
        self.sent: dict[str, float] = {}                        # mint -> monotonic time when live sale was last sent
        self.refreshed = 0.0; self.refreshing = False
        self.quote_fn = quote_fn                                # optional (mint, chain) -> live sell price (SOL/token)
        self.stats = {"ignored_pool": 0, "ignored_unconfirmed": 0, "quote_rejected": 0, "quote_confirmed": 0}

    def _allowed_pools(self, mint: str, h: tuple) -> set[str]:
        allowed: set[str] = set()
        entry = self.pool_of.get(mint)
        if isinstance(entry, str):
            if entry:
                allowed.add(entry)
        elif entry:
            allowed.update(p for p in entry if isinstance(p, str) and p)
        if len(h) >= 3 and isinstance(h[2], str) and h[2]:
            allowed.add(h[2])
        return allowed

    # -------------------------------------------------------------- the stream's thread
    def observe(
        self,
        mint: str,
        ts: float,
        price: float,
        now: float | None = None,
        *,
        pool: str | None = None,
        commitment: str | None = None,
        trade_sol: float | None = None,
        signature: str | None = None,
    ) -> None:
        now = time.monotonic() if now is None else now
        if not (math.isfinite(ts) and math.isfinite(price) and math.isfinite(now)):
            return
        sol_val: float | None = None
        if trade_sol is not None:
            if isinstance(trade_sol, bool):
                return
            try:
                sol_val = float(trade_sol)
            except (TypeError, ValueError):
                return
            if not math.isfinite(sol_val) or sol_val < 0:
                return
        need_refresh = False
        sell_args = None
        first = False
        with self.lock:
            if (self.refreshed == 0.0 or now - self.refreshed >= REFRESH_S) and not self.refreshing:
                self.refreshing = True
                need_refresh = True
            h = self.held.get(mint)
            if h is not None and price > 0 and math.isfinite(h[0]) and math.isfinite(h[1]) and ts >= h[0]:
                allowed = self._allowed_pools(mint, h)
                if allowed and (not pool or pool not in allowed):
                    self.stats["ignored_pool"] += 1
                else:
                    is_confirmed = commitment in CONFIRMED_COMMITMENTS
                    is_legacy = commitment is None and sol_val is None and signature is None
                    has_size = sol_val is not None and sol_val >= MIN_CRASH_TRADE_SOL
                    trusted_tick = is_confirmed or is_legacy or has_size

                    dq = self.ticks.get(mint)
                    if trusted_tick:
                        if dq is None:
                            dq = self.ticks[mint] = deque()
                        dq.append((ts, price))
                    if dq:
                        while dq and dq[0][0] < ts - WINDOW_S:
                            dq.popleft()

                    finite_prices = [p for _, p in (dq or ()) if math.isfinite(p) and p > 0]
                    high = max(finite_prices) if finite_prices else 0.0
                    if h[0] >= ts - WINDOW_S and h[1] > 0:
                        high = max(high, h[1])
                    for t_i, px_i in self.held_entries.get(mint, ()):
                        if math.isfinite(t_i) and math.isfinite(px_i) and ts - WINDOW_S <= t_i <= ts and px_i > 0:
                            high = max(high, px_i)
                    if math.isfinite(high) and high > 0:
                        c = self.crashes.get(mint)
                        known = c is not None and c[0] >= h[0]     # this holding's crash, its live sale maybe not done yet
                        if known and c[3] is None and ts >= c[0] + FILL_DELAY_S and math.isfinite(price) and trusted_tick:
                            c[3] = price
                        is_drop = price <= (1.0 - DROP) * high
                        confirmed_crash = known
                        if not known:
                            if is_drop:
                                if trusted_tick:
                                    confirmed_crash = True
                                    self._pending_crash.pop(mint, None)
                                else:
                                    pq_c = self._pending_crash.get(mint)
                                    if pq_c is None:
                                        pq_c = self._pending_crash[mint] = deque()
                                    while pq_c and pq_c[0][0] < ts - CORROBORATE_WINDOW_S:
                                        pq_c.popleft()
                                    sig_key = ("sig", signature) if signature else ("anon", len(pq_c), ts)
                                    if not (signature and any(item[2] == sig_key for item in pq_c)):
                                        pq_c.append((ts, price, sig_key, sol_val))
                                    sol_vals = [item[3] for item in pq_c if item[3] is not None]
                                    if len(pq_c) >= MIN_CORROBORATING_SWAPS and (not sol_vals or sum(sol_vals) >= MIN_CRASH_TRADE_SOL):
                                        confirmed_crash = True
                                        self._pending_crash.pop(mint, None)
                                    else:
                                        self.stats["ignored_unconfirmed"] += 1
                            elif trusted_tick:
                                self._pending_crash.pop(mint, None)
                        if confirmed_crash:
                            first = not known
                            if first:
                                c = self.crashes[mint] = [ts, price, high, None, False]
                                self._crash_mono[mint] = now
                                self.sent.pop(mint, None)
                            last_sent = self.sent.get(mint)
                            if last_sent is None or now - last_sent >= RETRY_S:
                                self.sent[mint] = now
                                sell_args = (mint, c[1], c[2], first, self.chain_of.get(mint, "sol"))
        if need_refresh:
            _REFRESH_POOL.submit(self._refresh)
        if sell_args is not None:
            if first:
                log.warning("crash: %s at %.6g, %.0f%% under its 5-minute high %.6g",
                            sell_args[0], sell_args[1], (1 - sell_args[1] / sell_args[2]) * 100, sell_args[2])
            _SELL_POOL.submit(self._sell, *sell_args)

    # -------------------------------------------------------------- its own threads
    def _refresh(self) -> None:
        try:
            with transaction() as conn:                     # the open positions of the chains with a crash exit (markets.RULES)
                rows = conn.execute("""SELECT mint, COALESCE(chain, 'sol') AS chain,
                                              min(extract(epoch FROM opened_at)) AS t0,
                                              (array_agg(entry_price ORDER BY opened_at))[1] AS px,
                                              array_agg(extract(epoch FROM opened_at) ORDER BY opened_at) AS ts_list,
                                              array_agg(entry_price ORDER BY opened_at) AS px_list,
                                              array_agg(DISTINCT pool) FILTER (WHERE pool IS NOT NULL AND pool <> '') AS pools
                                       FROM positions WHERE status = 'open' AND COALESCE(chain, 'sol') = ANY(%s)
                                       GROUP BY mint, COALESCE(chain, 'sol')""",
                                    (list(markets.chains_with("crash_exit")),)).fetchall()
            held: dict[str, tuple[float, float]] = {}
            held_entries: dict[str, list[tuple[float, float]]] = {}
            chain_of: dict[str, str] = {}
            pool_of: dict[str, set[str]] = {}
            for r in rows:
                t0 = float(r["t0"])
                px = float(r["px"] or 0.0)
                if math.isfinite(t0) and math.isfinite(px):
                    entries: list[tuple[float, float]] = []
                    for t_raw, p_raw in zip(r.get("ts_list") or (), r.get("px_list") or ()):
                        if t_raw is None or p_raw is None:
                            continue
                        try:
                            ti, pi = float(t_raw), float(p_raw)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(ti) and math.isfinite(pi):
                            entries.append((ti, pi))
                    if not entries:
                        entries.append((t0, px))
                    held[r["mint"]] = (t0, px)
                    held_entries[r["mint"]] = entries
                    chain_of[r["mint"]] = str(r["chain"] or "sol")
                    raw_pools = r.get("pools")
                    if raw_pools:
                        ps = {str(p) for p in raw_pools if p}
                        if ps:
                            pool_of[r["mint"]] = ps
            now_m = time.monotonic()
            wall_cut = time.time() - KEEP_S
            with self.lock:
                self.held = held
                self.held_entries = held_entries
                self.chain_of = chain_of
                self.pool_of = pool_of
                for m in [m for m in self.ticks if m not in held]:
                    self.ticks.pop(m, None)
                for m in [m for m in self._pending_crash if m not in held]:
                    self._pending_crash.pop(m, None)
                for m in list(self.crashes):
                    cm = self._crash_mono.get(m)
                    expired = (now_m - cm >= KEEP_S) if cm is not None else (self.crashes[m][0] < wall_cut)
                    if expired:
                        self.crashes.pop(m, None)
                        self._crash_mono.pop(m, None)
                        self.sent.pop(m, None)
        except Exception:
            log.exception("crash exit: reading the held coins failed")
        finally:
            with self.lock:
                self.refreshed = time.monotonic(); self.refreshing = False

    def _eval_quote(self, mint: str, chain: str, q_price, high: float, threshold: float) -> tuple[bool, float | None]:
        try:
            qp = float(q_price) if q_price is not None and not isinstance(q_price, bool) else float("nan")
        except (TypeError, ValueError):
            qp = float("nan")
        if not math.isfinite(qp) or qp <= 0:
            log.warning("crash exit: invalid live sell quote %r for %s (%s); refusing forced sell", q_price, mint, chain)
            with self.lock:
                self.stats["quote_rejected"] += 1
            return False, None
        if qp > threshold:
            log.warning("crash exit: live sell quote %.6g for %s (%s) above crash threshold %.6g (high=%.6g); refusing forced sell",
                        qp, mint, chain, threshold, high)
            with self.lock:
                self.stats["quote_rejected"] += 1
            return False, qp
        with self.lock:
            self.stats["quote_confirmed"] += 1
        return True, qp

    def _confirm_live_quote(self, mint: str, high: float, chain: str) -> tuple[bool, float | None]:
        """Confirm the crash price via a live sell quote when a quote callback or broker quote client is available."""
        threshold = (1.0 - DROP) * high
        if self.quote_fn is not None:
            try:
                q_price = self.quote_fn(mint, chain)
            except Exception as ex:
                log.warning("crash exit: live sell quote callback failed for %s (%s): %s", mint, chain, ex)
                with self.lock:
                    self.stats["quote_rejected"] += 1
                return False, None
            return self._eval_quote(mint, chain, q_price, high, threshold)

        try:
            from . import live_first
            mirror = live_first.mirror_of(chain)
        except Exception:
            mirror = None
        broker = getattr(mirror, "broker", None) if mirror is not None else None
        if broker is None:
            return True, None

        if callable(getattr(broker, "quote_sell", None)):
            try:
                q_price = broker.quote_sell(mint)
            except Exception as ex:
                log.warning("crash exit: broker quote_sell failed for %s (%s): %s", mint, chain, ex)
                with self.lock:
                    self.stats["quote_rejected"] += 1
                return False, None
            return self._eval_quote(mint, chain, q_price, high, threshold)

        try:
            jup = getattr(broker, "jup", None)
        except Exception as ex:
            log.warning("crash exit: broker.jup unavailable for %s: %s", mint, ex)
            jup = None
        if chain == "sol" and jup is not None and callable(getattr(jup, "order", None)):
            try:
                from .. import config as _cfg
                with transaction() as conn:
                    row = conn.execute(
                        "SELECT p.qty, COALESCE(t.decimals, 6) AS decimals "
                        "FROM positions p LEFT JOIN tokens t ON t.mint = p.mint "
                        "WHERE p.book = 'live' AND p.status = 'open' AND p.mint = %s "
                        "ORDER BY p.opened_at LIMIT 1",
                        (mint,),
                    ).fetchone()
                if not row or not row["qty"] or int(row["qty"]) <= 0:
                    return True, None
                qty = int(row["qty"]); dec = int(row["decimals"])
                q = jup.order(mint, _cfg.WSOL_MINT, qty)
                if not isinstance(q, dict) or q.get("errorCode") is not None or not q.get("outAmount"):
                    log.warning("crash exit: live Jupiter sell quote error for %s: %s", mint, (q or {}).get("errorMessage") if isinstance(q, dict) else q)
                    with self.lock:
                        self.stats["quote_rejected"] += 1
                    return False, None
                q_price = (int(q["outAmount"]) / _cfg.LAMPORTS_PER_SOL) / (qty / (10 ** dec))
            except Exception as ex:
                log.warning("crash exit: live Jupiter sell quote failed for %s: %s", mint, ex)
                with self.lock:
                    self.stats["quote_rejected"] += 1
                return False, None
            return self._eval_quote(mint, chain, q_price, high, threshold)

        return True, None

    def _sell(self, mint: str, price: float, high: float, first: bool, chain: str = "sol") -> None:
        confirmed, q_price = self._confirm_live_quote(mint, high, chain)
        if not confirmed:
            with self.lock:
                c = self.crashes.get(mint)
                if c is not None and (len(c) >= 5 and not c[4] or first) and c[1] == price and c[2] == high:
                    self.crashes.pop(mint, None)
                    self._crash_mono.pop(mint, None)
            return
        with self.lock:
            c = self.crashes.get(mint)
            if c is not None and c[1] == price and c[2] == high:
                if len(c) >= 5:
                    c[4] = True
                else:
                    c.append(True)
        eff_price = q_price if q_price is not None else price
        why = f"crash: {(1 - eff_price / high) * 100:.0f}% under its 5-minute high"
        try:
            from . import live_first
            n = live_first.crash_sale(chain, mint, why)
            if first:
                record_event("warning", "crash_exit", f"{mint} ({chain}) fell {(1 - eff_price / high) * 100:.0f}% within 5 minutes: "
                             + (f"the wallet's position sold ({n})" if n else "no live position to sell; paper sells it this minute"),
                             {"chain": chain, "mint": mint, "price": eff_price, "stream_price": price, "high": high, "live_sales": n})
        except Exception:
            log.exception("crash exit: selling %s (%s) failed", mint, chain)

    # -------------------------------------------------------------- the engine's thread
    def crashed(self, mint: str, since) -> tuple[float, float] | None:
        """(epoch s, paper's price) of ``mint``'s confirmed crash at or after ``since`` (a datetime: a position's entry), else None."""
        since_ts = since.timestamp()
        with self.lock:
            c = self.crashes.get(mint)
            if c is None or c[0] < since_ts:
                return None
            if len(c) >= 5 and not c[4]:
                return None
            return c[0], c[3] if c[3] is not None else c[1]


WATCH = Watch()
