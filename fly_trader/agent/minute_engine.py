"""The trading engine on the live stream: every UTC minute, features once per mint, then every book trades on them.

Every UTC minute, once the stream has written it (``pumpstream_status.flushed_through``), the minute's rich candle per
mint (``pump_minutes``: open/high/low/close, SOL volume by side, buy/sell counts, distinct traders, quote reserve; the
same fields and filters ``train/mature.py`` builds from the archive) is fed to the live feature engine as two
synthetic trades, exactly as in training. Graduation time and creation/creator facts come from ``corpus_meta``, the
same source training uses. The full feature vector (``decisions.X_COLS``) of the rows in the models' universe
(``selector.in_universe``) that pass the eligibility gate (pool ≥ ``MIN_RESQ_SOL``, 15-minute volume ≥
``MIN_VOL_15M_SOL``, no scale break — a close 50× from the previous one or a reserve above 100,000 SOL — since the
mint's state began; on Solana a creator that held under ``CREATOR_HELD_MAX`` at graduation: the chain-scoped rules are
``markets.RULES``) goes to every book; each picks its model's columns by name.

Books — ``SelectorBook`` (agent/selector_session.py), ``RisingBook`` (agent/rising_clean.py: a paper test on the selector's
picks) and ``FlyBook`` (agent/fly_session.py) — implement ``name``,
``on_bars(t_start, bars)`` (every processed minute, warm-up included: open, close and exit cost of every traded mint),
``on_minute(ctx)``, ``open_mints(conn)``, ``maybe_reload()``, ``done`` and ``finish()``. Each book trades inside its own
savepoint, so one book's failure never undoes the other's minute.

Live money first and fast over paper, always (CLAUDE.md, agent/live_first.py). A book that trades live money (``LIVE``:
the fly) runs its minute in two parts: ``on_minute`` in the minute's live phase (``live_phase``: the features, then the
fly scores, plans and sends the wallet's orders; committed at once), ``after_minute`` in its paper phase
(``paper_phase``: its paper trades, learning and bookkeeping, then every other book's minute). The loop runs the
chains' newest minutes' live phases at once, before any chain's paper phase (and a minute written during the paper
phases has its live phase before the next one), and the live mirrors' idle bookkeeping between minutes. The wallet's scheduled sales go out at each minute boundary from the live clock's own thread
(``live_first.chain_exits``), started with the runner: a restart never holds them behind the books loading or the warm-up.
Its take-profit sales depend on the minute's closes alone: they go out the moment the live phase reads them, before the
minute's features (``live_first.chain_take_profits``).

Books join when they qualify (checked every ``MODEL_CHECK_S``, mid-minute): the selector while it has a deployable
model and has not handed its seat to a fly that is trading;
the fly once its design passed the replay and a deployable bootstrap exists. No entries or exits while the stream is
stale; missed minutes are replayed through the features without trading; a minute traded more than ``ENTRY_MAX_LAG_S``
after its end (``Minute.lag_s``) takes no entries (agent/paper_trading.py), only exits. A minute runs as soon as its
stream has written it (the stream's publish wakes the loop, live_first.minute_published; else polled every ``POLL_S``).
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

import numpy as np
import psycopg

from .. import config, evm, markets
from ..db.apilog import record_event
from ..db.connection import transaction
from ..market.exit_cost import PUMP_SUPPLY
from ..market.exit_cost import cost_at_size, cost_label
from ..market.features import FEATURES, FIDX, TokenMeta, TokenState
from ..train.corpus_meta import FEATURE_COLS as META_COLS, sol_select
from ..train.decisions import MIN_RESQ_SOL, MIN_VOL_15M_SOL, X_COLS, normalize_chain_units
from ..train.flow import BreadthWindow, FlowWindow, MarketWindow, is_pump_farm
from ..train.mature import MASKED
from ..train.selector import creator_heavy, in_universe
from . import live_first, live_mirror, regime, runner

log = logging.getLogger(__name__)
WARMUP_MIN = 1440            # training warms each day on the previous day's candles
V4_WARM_H = 3.0              # a plain v4 memecoin trades only once the engine has fed it this long (the longest feature window):
                             # it goes live mid-session without the history before (rh/v4_universe.go_live)
IDLE_EVICT_S = 86400         # training has no history for a mint idle since before the previous day
# A Solana coin whose creator still held this share of the supply at graduation is never bought (Bryce, 2026-11-01). Live rows
# only, as the DLMM filter (ingest/pumpstream.FEED_POOLS): training keeps these coins, so no model or definition changes. On
# the out-of-sample book they made -9.0 / -5.0 % a trade against +1.3 / +6.6 % for the rest, on real paper trades -5.8 % with
# 24 % rugs against +8.8 % with 9 %; on Robinhood Chain they made money with no more rugs, so the rule stops at Solana
# (markets.RULES 'creator_held_filter').
CREATOR_HELD_MAX = 0.10
STREAM_STALE_S = 180         # no entries or exits when the stream's newest complete minute is older than this
META_TTL_S = 600
MODEL_CHECK_S = 600          # how often books reload newer models and new books are admitted
POLL_S = 0.25                # how often the loop looks for a minute its stream has written (a stream's publish wakes it at once)
_LIVE_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="runner-live")   # every chain's live phase at once
_RELOAD_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="runner-reload")  # background model reload checks (read-only prepare; never mutates live books)
_BOOKS_SWAP_LOCK = threading.Lock()  # guards atomic book-list / model reference swaps at tick boundary


class MintState:
    __slots__ = ("st", "meta", "hist", "decimals", "pool", "program_label", "graduated_at", "meta_row", "prev_close", "broken", "flow", "fee", "first_seen",
                 "first_resq", "hi", "hi_before")

    def __init__(self, mint: str, decimals: int, pool: str | None, program_label: str | None, graduated_at: float | None, meta_row: dict | None,
                 unit_scale: float = 1.0):
        self.st = TokenState(mint); self.meta = TokenMeta(mint=mint, program_label=program_label or "Pump.fun Amm", graduated_at=graduated_at)
        self.hist: deque = deque(maxlen=200)       # (t_end, n_trades, n_traders) for the trailing hour
        self.decimals, self.pool, self.program_label, self.graduated_at, self.meta_row = decimals, pool, program_label, graduated_at, meta_row
        self.prev_close: float | None = None; self.broken = False
        self.flow = FlowWindow(unit_scale=unit_scale)   # wallet flow, AMM & smart-money inputs (train/flow.py, as mature.build_day)
        self.fee: float | None = None               # the last pool fee a minute of this mint reported (Minute.fee)
        self.first_seen: float | None = None        # end of the first minute this engine fed (warm-up included)
        self.first_resq: float | None = None        # earliest positive pool reserve seen (seeded from DB on restart for Solana farm guard)
        self.hi: float | None = None                # the highest close this engine fed (``MinuteEngine._high``)
        self.hi_before: float | None = None         # the stream's highest close before ``first_seen`` (None: not read yet)


@dataclass
class Minute:
    """What every book sees of one minute."""
    conn: object
    m0: datetime
    m1: datetime
    m1_epoch: float
    agg: dict
    X: np.ndarray            # [n, len(X_COLS)] eligible rows in the universe
    infos: list
    mints: list
    bars: dict               # mint -> (minute start, open, close, exit cost) for every traded mint
    prices: dict
    resqs: dict
    fees: dict
    fresh: bool
    trade: bool
    engine: "MinuteEngine"
    market: object = None     # fly_trader/markets.MarketSpec of these rows (None: Solana)
    lag_s: float = 0.0        # how long after its end the minute is traded (a lagging stream): past ENTRY_MAX_LAG_S, no entries
    _created_mono: float = field(default_factory=time.monotonic)

    @property
    def t_start(self) -> float:
        return self.m1_epoch - 60.0

    def current_lag_s(self) -> float:
        return self.lag_s + max(0.0, time.monotonic() - self._created_mono)

    def last_resq(self, mint: str) -> float | None:
        return self.engine._last_resq(self.conn, mint)

    def mcap(self, mint: str, price: float | None) -> float | None:
        return self.engine._mcap(mint, price)

    def fee(self, mint: str) -> float | None:
        """The pool fee a swap of ``mint`` pays now: this minute's, else the last one known for the mint. A held position's
        quiet minute reports none, and the cost model's generic fallback under-charged Pons coins (RH_HOOK_FEE ~1 % where
        their hooks charge 2.8–5 %) on 63 % of the paper RH exits."""
        f = self.fees.get(mint)
        return f if f is not None else self.engine._last_fee(self.conn, mint)

    def quote_class(self, mint: str) -> str | None:
        return (self.engine._meta(self.conn, mint) or {}).get("quote_class") if self.engine.rh else None

    def cost_label(self, mint: str, label: str | None) -> str | None:
        """The label a swap of ``mint`` is priced under (market/exit_cost.cost_label): a non-native quote swaps through its base."""
        return cost_label(label, self.quote_class(mint)) if self.engine.rh else label

    def high(self, mint: str) -> float | None:
        """The mint's highest close since its graduation, this minute's included (``MinuteEngine._high``)."""
        return self.engine._high(self.conn, mint)


class MinuteEngine:
    """One market's minutes (``market``: Solana — pump_minutes, corpus_meta — or Robinhood Chain — rh_minutes, rh_meta,
    amounts in ETH). The engines of both markets share one list of books; each minute goes only to its market's books."""

    def __init__(self, books: list | None = None, live: bool = False, market=None):
        self.spec = market or markets.SOL
        self.rh = self.spec.chain != "sol"
        self.evm = evm.spec_for(self.spec.chain) if self.rh else None
        # how old a minute may be and still be traded: Solana's feed flushes within seconds; EVM streams land
        # ~2-3 min late (confirmations, the index pass, the price marks)
        self.trade_lag_s = float(self.evm.trade_lag_s()) if self.evm else 0.0
        self.books = list(books or []); self.live = live
        self.states: dict[str, MintState] = {}
        self.meta_cache: dict[str, dict] = {}; self.last_sweep = time.monotonic(); self.last_minute: float | None = None
        self._wall_clock = live_first.MonotonicUtcClock()
        self._prefetched_tokens: dict[str, int] = {}
        self._prefetched_first_resq: dict[str, float] = {}
        self.market = MarketWindow()                 # mkt_vol_1h over every traded mint (as mature._market_windows)
        self.breadth = BreadthWindow()               # the share of coins rising (agent/rising_clean.py), warm-up included
        self.quiet = regime.QuietBar() if self.spec.has("quiet_bar") else None          # few young coins pass the bar: old coins are not bought (agent/regime.py)
        self.exits = regime.ExitChoice(self.spec) if self.spec.has("take_profit_choice") else None   # the take-profit each chain's recent trades favour (agent/regime.py)
        self.rotators: dict[str, regime.StrategyRotator] = (
            {b: regime.StrategyRotator(self.spec, b) for b in self.spec.books}
            if self.spec.has("strategy_rotator") else {}
        )                                                                               # per-book adaptive strategy stake rotator (RH only; live_rh gated by RH_ROTATOR_LIVE)
        self.refused: set[str] = set(); self.refused_at = -math.inf   # RH: plain v4 coins refused after they went live (rh/token_check)

    def rotator(self, book: str) -> regime.StrategyRotator | None:
        return self.rotators.get(book)

    def has_book(self, name: str) -> bool:
        return any(b.name == name for b in self.books)

    def tradeable(self, minute: float, m1: float) -> bool:
        """Whether minute ``minute`` (its end, epoch s) is recent enough to trade at wall-clock minute ``m1``."""
        return int(m1) - self.trade_lag_s <= int(minute) <= int(m1)

    def my_books(self) -> list:
        return [b for b in self.books if getattr(b, "chain", "sol") == self.spec.chain]

    # ---- lookups ----
    def _prefetch_meta(self, conn, mints: list[str]) -> None:
        """Batch-fetch expired/missing metadata, token decimals, and Solana first_resq once per minute."""
        if not mints:
            return
        now = time.monotonic()
        need_meta = [m for m in mints if (h := self.meta_cache.get(m)) is None or now - h["at"] > META_TTL_S]
        if need_meta:
            if self.evm is not None:
                rows = conn.execute(
                    f"SELECT mint, graduated_at, supply, quote_class, source, {', '.join(META_COLS)} FROM {self.evm.t('meta')} WHERE mint = ANY(%s)",
                    (need_meta,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT mint, graduated_at, supply, " + sol_select(META_COLS) + " FROM corpus_meta WHERE mint = ANY(%s)",
                    (need_meta,),
                ).fetchall()
            found = {r["mint"]: dict(r) for r in rows}
            for m in need_meta:
                self.meta_cache[m] = {"row": found.get(m), "at": now}
        if not self.rh:
            need_new = [m for m in mints if m not in self.states]
            if need_new:
                trows = conn.execute("SELECT mint, decimals FROM tokens WHERE mint = ANY(%s)", (need_new,)).fetchall()
                tfound = {r["mint"]: r.get("decimals") for r in trows}
                for m in need_new:
                    d = tfound.get(m)
                    self._prefetched_tokens[m] = 6 if d is None else int(d)
                need_fr = [m for m in need_new if m not in self._prefetched_first_resq]
                if need_fr:
                    frows = conn.execute(
                        "SELECT DISTINCT ON (mint) mint, resq_sol FROM pump_minutes "
                        "WHERE mint = ANY(%s) AND resq_sol > 0 ORDER BY mint, ts ASC",
                        (need_fr,),
                    ).fetchall()
                    ffound = {r["mint"]: (float(r["resq_sol"]) if r["resq_sol"] is not None else None) for r in frows}
                    for m in need_fr:
                        self._prefetched_first_resq[m] = ffound.get(m)

    def _meta(self, conn, mint: str) -> dict | None:
        """``corpus_meta`` row (graduation time + creation/creator features), cached for 10 minutes: rows appear at
        graduation and the archive rebuild later replaces stream values, so the cache is refreshed."""
        hit = self.meta_cache.get(mint)
        now_mono = time.monotonic()
        if hit is None or now_mono - hit["at"] > META_TTL_S:
            if self.evm is not None:
                r = conn.execute(f"SELECT graduated_at, supply, quote_class, source, {', '.join(META_COLS)} FROM {self.evm.t('meta')} WHERE mint = %s", (mint,)).fetchone()
            else:
                r = conn.execute("SELECT graduated_at, supply, " + sol_select(META_COLS) + " FROM corpus_meta WHERE mint = %s", (mint,)).fetchone()
            hit = self.meta_cache[mint] = {"row": dict(r) if r else None, "at": now_mono}
        return hit["row"]

    def _state(self, conn, mint: str, pool: str | None, program_label: str | None) -> MintState:
        s = self.states.get(mint)
        if s is None:
            if self.rh:                                  # every Pons launch has 18 decimals
                s = MintState(mint, 18, pool, program_label, None, None, unit_scale=1.0 / self.spec.k()); s.meta.ec_size = 0.1 * self.spec.k()
            else:
                if mint in self._prefetched_tokens:
                    dec = self._prefetched_tokens.pop(mint)
                else:
                    t = conn.execute("SELECT decimals FROM tokens WHERE mint = %s", (mint,)).fetchone()
                    d = (t or {}).get("decimals")
                    dec = 6 if d is None else int(d)
                s = MintState(mint, dec, pool, program_label, None, None)
            self.states[mint] = s
        row = self._meta(conn, mint)
        s.meta_row = row
        g = row["graduated_at"].timestamp() if row and row.get("graduated_at") else None
        if g != s.graduated_at:                     # same source as training: corpus_meta.graduated_at
            s.graduated_at = g; s.meta.graduated_at = g
        s.meta.supply = float(row["supply"]) if row and row.get("supply") else PUMP_SUPPLY   # as training (train/mature.build_day)
        if not self.rh and s.first_resq is None:
            if mint in self._prefetched_first_resq:
                fr = self._prefetched_first_resq.pop(mint)
                if fr is not None:
                    s.first_resq = fr
                elif row and row.get("rq0") is not None and math.isfinite(float(row["rq0"])) and float(row["rq0"]) > 0:
                    s.first_resq = float(row["rq0"])
            else:
                r0 = conn.execute("SELECT resq_sol FROM pump_minutes WHERE mint = %s AND resq_sol > 0 ORDER BY ts ASC LIMIT 1", (mint,)).fetchone()
                if r0 and r0["resq_sol"] is not None:
                    s.first_resq = float(r0["resq_sol"])
                elif row and row.get("rq0") is not None and math.isfinite(float(row["rq0"])) and float(row["rq0"]) > 0:
                    s.first_resq = float(row["rq0"])
        return s

    def _last_resq(self, conn, mint: str) -> float | None:
        s = self.states.get(mint)
        if s is not None and s.st.last_res_quote_sol:
            return s.st.last_res_quote_sol
        if self.evm is not None:
            u = self.evm.u
            r = conn.execute(f"SELECT resq_{u} AS q FROM {self.evm.t('minutes')} WHERE mint = %s AND resq_{u} IS NOT NULL ORDER BY ts DESC LIMIT 1", (mint,)).fetchone()
        else:
            r = conn.execute("SELECT resq_sol AS q FROM pump_minutes WHERE mint = %s AND resq_sol IS NOT NULL ORDER BY ts DESC LIMIT 1", (mint,)).fetchone()
        return float(r["q"]) if r else None

    def _last_fee(self, conn, mint: str) -> float | None:
        """The last pool fee reported for ``mint``: this engine's own minutes, else the newest stream row with one (EVM: else
        the pool's measured hook fee). None: none known (the cost model's fallback applies)."""
        s = self.states.get(mint)
        if s is not None and s.fee is not None:
            return s.fee
        if self.evm is not None:
            r = conn.execute(f"SELECT COALESCE((SELECT fee_rate FROM {self.evm.t('minutes')} WHERE mint = %s AND fee_rate IS NOT NULL ORDER BY ts DESC LIMIT 1), "
                             f"(SELECT hook_fee FROM {self.evm.t('pools')} WHERE token = %s AND hook_fee IS NOT NULL LIMIT 1)) AS f", (mint, mint)).fetchone()
        else:
            r = conn.execute("SELECT fee_rate AS f FROM pump_minutes WHERE mint = %s AND fee_rate IS NOT NULL ORDER BY ts DESC LIMIT 1", (mint,)).fetchone()
        f = float(r["f"]) if r and r["f"] is not None else None
        if s is not None and f is not None:
            s.fee = f
        return f

    def _mcap(self, mint: str, price: float | None) -> float | None:
        """Market cap in SOL (price × supply), which sets the pool fee tier; None without a price."""
        s = self.states.get(mint)
        return float(price) * (s.meta.supply if s is not None else PUMP_SUPPLY) if price else None

    def _high(self, conn, mint: str) -> float | None:
        """The mint's highest minute close since its graduation (its pool minutes): the closes this engine fed, warm-up
        included, and the stream's older rows, read once per mint (only a buy asks: agent/paper_trading.take_profit_x).
        The stream keeps ``PUMP_MINUTES_KEEP_DAYS`` / ``RH_MINUTES_KEEP_DAYS``: an older coin's is its high since then."""
        s = self.states.get(mint)
        if s is None or s.first_seen is None:
            return None
        if s.hi_before is None:
            tbl = self.evm.t("minutes") if self.evm is not None else "pump_minutes"
            r = conn.execute(f"SELECT max(close) AS hi FROM {tbl} WHERE mint = %s AND ts < %s",
                             (mint, datetime.fromtimestamp(s.first_seen - 60.0, timezone.utc))).fetchone()
            s.hi_before = float(r["hi"]) if r and r["hi"] is not None else 0.0
        return max(s.hi or 0.0, s.hi_before) or None

    # ---- one minute ----
    def _aggregate(self, conn, m0: datetime, m1: datetime) -> dict[str, dict]:
        """PumpAPI minutes: every pump.fun token's SOL-quoted PumpSwap pool with the most legs that minute (no DLMM), the
        same fields as the archive. EVM chains: ``{prefix}_minutes`` of graduated pools in the chain's native unit."""
        if self.evm is not None:
            u = self.evm.u
            rows = conn.execute(f"SELECT mint, pool_id, open, high, low, close, buy_{u}, sell_{u}, n_buys, n_sells, n_traders, resq_{u}, fee_rate, "
                                f"n_buyers, wash_{u}, wash_buy_{u}, top_sell_{u}, insider_sell_{u}, skill_buy, "
                                f"buy_sq_{u}, sell_sq_{u}, whale_buy_{u}, whale_sell_{u}, skill_sell FROM {self.evm.t('minutes')} WHERE ts = %s", (m0,)).fetchall()
            return {r["mint"]: {"open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"], "buy": r[f"buy_{u}"] or 0.0, "sell": r[f"sell_{u}"] or 0.0,
                                "nb": r["n_buys"] or 0, "ns": r["n_sells"] or 0, "n_traders": int(r["n_traders"] or 0), "resq": r[f"resq_{u}"],
                                "pool": r["pool_id"], "program_label": self.spec.program_label, "fee_rate": r["fee_rate"],
                                "n_buyers": r["n_buyers"], "wash_sol": r[f"wash_{u}"], "wash_buy_sol": r[f"wash_buy_{u}"], "top_sell_sol": r[f"top_sell_{u}"],
                                "insider_sell_sol": r[f"insider_sell_{u}"], "skill_buy": r["skill_buy"],
                                "buy_sq_sol": r[f"buy_sq_{u}"], "sell_sq_sol": r[f"sell_sq_{u}"], "whale_buy_sol": r[f"whale_buy_{u}"],
                                "whale_sell_sol": r[f"whale_sell_{u}"], "skill_sell": r["skill_sell"]} for r in rows if r["close"]}
        rows = conn.execute("SELECT mint, pool_id, open, high, low, close, buy_sol, sell_sol, n_buys, n_sells, n_traders, resq_sol, fee_rate, "
                            "n_buyers, wash_sol, wash_buy_sol, top_sell_sol, insider_sell_sol, skill_buy, "
                            "buy_sq_sol, sell_sq_sol, whale_buy_sol, whale_sell_sol, skill_sell FROM pump_minutes WHERE ts = %s", (m0,)).fetchall()
        return {r["mint"]: {"open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"], "buy": r["buy_sol"] or 0.0, "sell": r["sell_sol"] or 0.0,
                            "nb": r["n_buys"] or 0, "ns": r["n_sells"] or 0, "n_traders": int(r["n_traders"] or 0), "resq": r["resq_sol"],
                            "pool": r["pool_id"], "program_label": "Pump.fun Amm", "fee_rate": r["fee_rate"],
                            "n_buyers": r["n_buyers"], "wash_sol": r["wash_sol"], "wash_buy_sol": r["wash_buy_sol"], "top_sell_sol": r["top_sell_sol"],
                            "insider_sell_sol": r["insider_sell_sol"], "skill_buy": r["skill_buy"],
                            "buy_sq_sol": r["buy_sq_sol"], "sell_sq_sol": r["sell_sq_sol"], "whale_buy_sol": r["whale_buy_sol"],
                            "whale_sell_sol": r["whale_sell_sol"], "skill_sell": r["skill_sell"]} for r in rows if r["close"]}

    def _features(self, conn, mint: str, a: dict, t_end: float) -> tuple[np.ndarray, dict]:
        """The full feature vector (``X_COLS``) of a mint for the minute ending ``t_end``, and what trading needs."""
        s = self._state(conn, mint, a["pool"], a["program_label"])
        st, price, resq = s.st, float(a["close"]), a["resq"]
        if s.first_seen is None:
            s.first_seen = t_end
        if a.get("fee_rate") is not None:
            s.fee = float(a["fee_rate"])
        if self.rh:
            # Causal carry-forward matching mature.build_day: use this minute's fee when known, else last observed fee
            s.meta.pool_fee = float(a["fee_rate"]) if a.get("fee_rate") is not None else s.fee
        if (s.prev_close and not (1 / 50 <= price / s.prev_close <= 50)) or (resq is not None and resq > 1e5 * self.spec.k()):
            s.broken = True                          # train/decisions.py: a scale break makes the mint ineligible from that minute on
        s.prev_close = price; s.hi = price if s.hi is None else max(s.hi, price)
        if a["buy"] > 0:
            st.append(t_end - 2e-3, price, a["buy"], True, None, resq)
        if a["sell"] > 0 or a["buy"] <= 0:
            st.append(t_end - 1e-3, price, a["sell"], False, None, resq)
        s.hist.append((t_end, float(a["nb"] + a["ns"]), float(a["n_traders"])))
        s.flow.append(t_end, a["buy"], a["sell"], a.get("n_buyers"), a.get("wash_sol"), a.get("wash_buy_sol"), a.get("top_sell_sol"), a.get("insider_sell_sol"), a.get("skill_buy"),
                      price=price, resq=resq or 0.0, n_buys=a["nb"], n_sells=a["ns"],
                      buy_sq_sol=a.get("buy_sq_sol"), sell_sq_sol=a.get("sell_sq_sol"),
                      whale_buy_sol=a.get("whale_buy_sol"), whale_sell_sol=a.get("whale_sell_sol"), skill_sell=a.get("skill_sell"))
        f, _mask = st.features(t_end, s.meta)
        if not self.rh:
            self.breadth.add(t_end - 60.0, resq, f[FIDX["ret_1h"]])
        ht = np.array([h[0] for h in s.hist]); hn = np.array([h[1] for h in s.hist]); htr = np.array([h[2] for h in s.hist])
        for k, w in (("1m", 60), ("5m", 300), ("15m", 900), ("1h", 3600)):
            f[FIDX[f"logn_{k}"]] = math.log1p(float(hn[ht > t_end - w].sum()))
        for name in MASKED:
            f[FIDX[name]] = 0.0
        if s.graduated_at is None:
            f[FIDX["log_age_h"]] = 0.0
        hod = ((t_end - 60.0) % 86400) / 3600.0                     # minute start, as in train/decisions.py
        meta = s.meta_row or {}
        extra = {"traders_15m": float(htr[ht > t_end - 900].sum()), "traders_1h": float(htr[ht > t_end - 3600].sum()), "n_trades_1m": float(a["nb"] + a["ns"]),
                 "hod_s": math.sin(2 * math.pi * hod / 24), "hod_c": math.cos(2 * math.pi * hod / 24), "age_known": 1.0 if s.graduated_at is not None else 0.0,
                 "meta_known": 1.0 if meta.get("ttg_min") is not None else 0.0, **s.flow.features(t_end), "mkt_vol_1h": self.market.value(t_end)}
        by_name = {**{n: float(f[i]) for i, n in enumerate(FEATURES)}, **extra,
                   **{c: float(meta.get(c)) if meta.get(c) is not None else 0.0 for c in META_COLS}}
        if self.evm is not None:                          # the chain inputs (train/decisions.CHAIN_COLS; X_COLS stays fixed)
            qc = meta.get("quote_class")
            by_name.update(chain_rh=1.0 if self.spec.chain == "rh" else 0.0,
                           qc_stable=float(qc == "stable"), qc_btc=float(qc == "btc"), qc_stock=float(qc == "stock"))
        x = np.nan_to_num(np.asarray([by_name.get(c, 0.0) for c in X_COLS], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.evm is not None:
            x = normalize_chain_units(x, X_COLS, chain=self.spec.chain, k=self.spec.k())
        qc = meta.get("quote_class")
        mh = bool(self.evm is not None and qc not in (None, self.evm.native_class))
        hf = self.evm.hop_fee(qc) if self.evm is not None else None
        age_h = (t_end - s.graduated_at) / 3600 if s.graduated_at else None
        if resq is not None and resq > 0 and s.first_resq is None:
            s.first_resq = float(resq)
        farm_flag, farm_why, farm_metrics = False, None, None
        if not self.rh:
            farm_metrics = s.flow.farm_features(t_end)
            farm_flag, farm_why = is_pump_farm(
                resq=resq, age_h=age_h, rq_first=s.first_resq,
                wash_share_15m=by_name.get("wash_share_15m"),
                buy_cnt_sh_1h=farm_metrics["buy_cnt_sh_1h"],
                avg_buy_sol_15m=farm_metrics["avg_buy_sol_15m"],
                pos_bar_sh_1h=farm_metrics["pos_bar_sh_1h"],
                n_trades_1h=farm_metrics["n_trades_1h"],
                n_bars_1h=farm_metrics["n_bars_1h"],
            )
        info = {"price": price, "open": float(a["open"]) if a.get("open") else price, "resq": resq, "logvol_15m": f[FIDX["logvol_15m"]],
                # "ec" is the training label's own cost model (market/exit_cost.cost_at_size), at the size the book trades
                "ec": float(cost_at_size(f[FIDX["exit_cost_0p1"]], resq, market=self.spec if self.evm else None, multihop=mh, hop_fee=hf)),
                "age_h": age_h,
                "mcap": price * s.meta.supply, "fee_rate": a.get("fee_rate"), "eff_fee": s.meta.pool_fee,
                "decimals": s.decimals, "pool": s.pool, "program_label": s.program_label, "broken": s.broken,
                "skill_missing": a.get("skill_buy") is None, "curve_known": bool(meta.get("curve_known")), "chain": self.spec.chain,
                "quote_class": qc, "source": meta.get("source"), "seen_h": (t_end - s.first_seen) / 3600.0,
                "creator_heavy": creator_heavy(meta.get("dev_share")),          # its buys are capped (agent/sizing.size_position)
                "grad_hhi": meta.get("grad_hhi"),                               # a clean launch (agent/rising_clean.py): None, not known
                "creator_held": meta.get("dev_hold_share"),                     # the creator's share at graduation (``eligible``)
                "farm_flag": farm_flag, "farm_reason": farm_why, "farm_metrics": farm_metrics}
        return x, info

    def _refresh_refused(self, conn, now: float) -> None:
        """EVM: the plain v4 coins the contract check refused ({prefix}_v4_tokens), at most every ``regime.REFRESH_S``: a coin refused
        after it went live (a re-check found a power the first one missed) is never bought again; its minutes still price it."""
        if not self.spec.has("plain_v4") or self.evm is None or now - self.refused_at < regime.REFRESH_S:
            return
        self.refused_at = now
        try:
            with conn.transaction():
                self.refused = {r["token"].lower() for r in conn.execute(f"SELECT token FROM {self.evm.t('v4_tokens')} WHERE status = 'refused'").fetchall()}
        except Exception:
            log.exception("%s: refused v4 coins: read failed; the last list stands", self.spec.chain)

    def eligible(self, info: dict) -> bool:
        held = info.get("creator_held")                  # the chain's rule read only for a coin it would refuse (markets.RULES)
        if held is not None and held >= CREATOR_HELD_MAX and self.spec.has("creator_held_filter"):
            return False
        if self.rh:                                      # the same gates in the chain's unit (x K), as training (train/decisions)
            if info.get("source") == "v4" and (info.get("seen_h") or 0.0) < V4_WARM_H:
                return False                             # its feature windows are not full yet (V4_WARM_H)
            ev = getattr(self, "evm", None)
            max_fee = ev.max_fee_rate() if ev is not None else 0.0
            fee = info.get("fee_rate") if info.get("fee_rate") is not None else info.get("eff_fee")
            if max_fee > 0 and fee is not None and float(fee) > max_fee + 1e-6:
                return False
            return not info["broken"] and info["resq"] is not None and info["resq"] >= self.spec.min_resq() and info["logvol_15m"] >= math.log1p(self.spec.min_vol_15m())
        if (self.spec.has("farm_guard") or self.spec.has("farm_veto_live")) and info.get("farm_flag"):
            return False
        if self.quiet is not None and self.quiet.blocks(info):
            return False
        return not info["broken"] and info["resq"] is not None and info["resq"] >= MIN_RESQ_SOL and info["logvol_15m"] >= math.log1p(MIN_VOL_15M_SOL)

    def _stream_through(self) -> float | None:
        with transaction() as conn:
            r = conn.execute("SELECT value->>'flushed_through' AS ft FROM ui_settings WHERE key = %s", (self.spec.stream_status_key,)).fetchone()
        return datetime.fromisoformat(r["ft"]).timestamp() if r and r["ft"] else None

    def ready_through(self, m1_epoch: float) -> float:
        """End of the newest minute (at most ``m1``) the stream has written; A minute is
        never read before it is written, so a lagging stream delays minutes instead of feeding them empty or partial."""
        ft = self._stream_through()
        return min(m1_epoch, ft + 60.0) if ft is not None else float("-inf")

    def stream_fresh(self, m0_epoch: float) -> bool:
        ft = self._stream_through()
        return ft is not None and m0_epoch - ft <= STREAM_STALE_S

    def _minute_rows(self, conn, agg: dict, m1_epoch: float) -> tuple[np.ndarray, list, list, dict]:
        xs, infos, mints, bars = [], [], [], {}
        self.market.add(m1_epoch, sum(float(a["buy"]) + float(a["sell"]) for a in agg.values()))
        self._prefetch_meta(conn, list(agg.keys()))
        for mint, a in agg.items():
            x, info = self._features(conn, mint, a, m1_epoch)
            bars[mint] = (m1_epoch - 60.0, info["open"], info["price"], info["ec"])
            if self.spec.chain == "ely":
                fee_v = info.get("fee_rate") if info.get("fee_rate") is not None else info.get("eff_fee")
                fee_arr = np.array([np.nan if fee_v is None else float(fee_v)], dtype=np.float32)
                in_uni = in_universe(x[None], X_COLS, chain="ely", fee_rate=fee_arr)[0]
            else:
                ff_arr = np.array([bool(info.get("farm_flag"))], dtype=bool)
                in_uni = in_universe(x[None], X_COLS, chain=self.spec.chain, farm_flag=ff_arr)[0]
            if in_uni and self.eligible(info) and mint not in self.refused:   # the models' universe (train/selector.in_universe)
                xs.append(x); infos.append(info); mints.append(mint)
            elif in_uni and mint not in self.refused and info.get("farm_flag") and (self.spec.has("farm_guard") or self.spec.has("farm_veto_live")):
                log.info("%s farm veto skipped %s (%s, resq=%s, age_h=%s)", self.spec.chain, mint[:10],
                         info.get("farm_reason"), info.get("resq"), info.get("age_h"))
        return (np.stack(xs) if xs else np.zeros((0, len(X_COLS)), np.float32)), infos, mints, bars

    def warm_up(self, m1_epoch: float, minutes: int = WARMUP_MIN) -> int:
        """Feed the last ``minutes`` closed minutes through the feature states (and the books' bars) without trading."""
        n = 0
        with transaction() as conn:
            for k in range(minutes, 0, -1):
                t1 = m1_epoch - 60 * k
                agg = self._aggregate(conn, datetime.fromtimestamp(t1 - 60, timezone.utc), datetime.fromtimestamp(t1, timezone.utc))
                bars = {}
                self.market.add(t1, sum(float(a["buy"]) + float(a["sell"]) for a in agg.values()))
                for mint, a in agg.items():
                    _x, info = self._features(conn, mint, a, t1); n += 1
                    bars[mint] = (t1 - 60.0, info["open"], info["price"], info["ec"])
                for b in self.my_books():
                    b.on_bars(t1 - 60.0, bars)
            if self.quiet is not None:
                self.quiet.refresh(conn, m1_epoch)
            if self.exits is not None:
                self.exits.refresh(conn, m1_epoch)
            for rot in self.rotators.values():
                rot.refresh(conn, m1_epoch)
            self._refresh_refused(conn, m1_epoch)
        log.info("warm-up: %d token-minutes over the last %d minutes (%d tokens)", n, minutes, len(self.states))
        return n

    def _sweep(self, now_s: float, held: set[str]) -> None:
        mono = time.monotonic()
        if mono - self.last_sweep < 3600:
            return
        self.last_sweep = mono
        idle = [m for m, s in self.states.items() if m not in held and (s.st.last_ts is None or s.st.last_ts < now_s - IDLE_EVICT_S)]
        for m in idle:
            self.states.pop(m, None); self.meta_cache.pop(m, None)
        if idle:
            log.info("evicted %d mint states idle for more than %d h", len(idle), IDLE_EVICT_S // 3600)

    def _take_profits(self, agg: dict, m1_epoch: float, live_books: list, conn=None) -> None:
        """The wallet's take-profit sales on this minute's closes (agent/live_first.chain_take_profits), the moment the
        minute is read: before its features, the fly's scores and any paper work. Not on a minute traded longer than
        ``ENTRY_MAX_LAG_S`` after its end: its close is old (its paper books take no profit on it either)."""
        if self._wall_clock.now() - m1_epoch > config.ENTRY_MAX_LAG_S:
            return
        try:
            closes = {m: float(a["close"]) for m, a in agg.items()}
            rid = next((getattr(b, "run_id", None) for b in live_books if getattr(b, "name", "") != "rh_mr"), None)
            n_sl = live_first.chain_stop_losses(self.spec.chain, m1_epoch, closes, self.live, rid)
            if n_sl:
                log.info("%s: %d live stop-loss sale(s) sent", self.spec.chain, n_sl)
            n = live_first.chain_take_profits(self.spec.chain, m1_epoch, closes, self.live, rid)
            if n:
                log.info("%s: %d live take-profit sale(s) sent", self.spec.chain, n)
            if self.spec.chain == "rh" and live_first.mirror_of("rh_spot") is not None and (config.RH_SPOT_ENABLED or live_first.has_open_rh_spot(conn)):
                spot_rid = next((getattr(b, "run_id", None) for b in self.my_books() if getattr(b, "name", "") == "rh_mr"), rid)
                n_spot_sl = live_first.chain_stop_losses("rh_spot", m1_epoch, closes, self.live, spot_rid)
                if n_spot_sl:
                    log.info("rh_spot: %d live stop-loss sale(s) sent", n_spot_sl)
                n_spot_tp = live_first.chain_take_profits("rh_spot", m1_epoch, closes, self.live, spot_rid)
                if n_spot_tp:
                    log.info("rh_spot: %d live take-profit sale(s) sent", n_spot_tp)
        except Exception as e:
            log.exception("%s: live protective exits failed", self.spec.chain)
            record_event("error", "fly_live" if self.spec.chain == "sol" else f"{self.spec.chain}_live", f"live protective exits failed: {type(e).__name__}: {str(e)[:160]}",
                         {"chain": self.spec.chain})

    def live_phase(self, m1_epoch: float, trade: bool = True) -> tuple[Minute, dict]:
        """The minute's features, then the minute of every book that trades live money (``LIVE``: the fly scores, its
        paper book plans, pre-trade decisions commit to Postgres FIRST, and only AFTER commit are live wallet orders
        dispatched — zero uncommitted Postgres transaction held during live swaps). The wallet's take-profit sales go
        out before the features, the moment the minute's closes are read (``_take_profits``)."""
        m1 = datetime.fromtimestamp(m1_epoch, timezone.utc); m0 = datetime.fromtimestamp(m1_epoch - 60, timezone.utc)
        out: dict = {"minute": m1.isoformat()}
        live_books = [b for b in self.my_books() if getattr(b, "LIVE", False)]
        if trade and live_books:
            if any(getattr(b, "name", "") != "rh_mr" for b in live_books):
                live_first.prefetch(self.spec.chain, self.live, m1_epoch)      # the wallet's balance, read beside the features and scores
            if self.spec.chain == "rh" and any(getattr(b, "name", "") == "rh_mr" for b in live_books):
                live_first.prefetch("rh_spot", self.live, m1_epoch)
        # Step 1: read candle aggregates & check spot / open live exposure in a short read transaction, closed BEFORE protective exits
        with transaction() as conn:
            agg = self._aggregate(conn, m0, m1)
            open_live_chain = (
                self.live and not live_books and live_first.mirror_of(self.spec.chain) is None
                and live_first.has_open_live(conn, self.spec.chain)
            )
            spot_mirror = self.spec.chain == "rh" and live_first.mirror_of("rh_spot") is not None and (config.RH_SPOT_ENABLED or live_first.has_open_rh_spot(conn))
        if trade and (live_books or live_first.mirror_of(self.spec.chain) is not None or open_live_chain or spot_mirror):
            self._take_profits(agg, m1_epoch, live_books)            # the wallet's sales on these closes first: commits & dispatches cleanly
        # Step 2: compute feature matrix in a short read transaction (closed BEFORE live book commit/dispatch)
        with transaction() as conn:
            X, infos, mints, bars = self._minute_rows(conn, agg, m1_epoch)
        fresh = trade and self.stream_fresh(m1_epoch - 60)
        wall_now = self._wall_clock.now()
        ctx = Minute(conn=None, m0=m0, m1=m1, m1_epoch=m1_epoch, agg=agg, X=X, infos=infos, mints=mints, bars=bars,
                     prices={m: float(a["close"]) for m, a in agg.items()}, resqs={m: a["resq"] for m, a in agg.items()},
                     fees={m: a.get("fee_rate") for m, a in agg.items()}, fresh=fresh, trade=trade, engine=self,
                     market=self.spec, lag_s=wall_now - m1_epoch)
        out.update(mints_traded=len(agg), eligible=len(mints))
        # Step 3: each live book plans & commits its pre-trade decision rows in its own transaction; live swap
        # submissions are buffered and dispatched ONLY AFTER Postgres commits!
        for b in live_books:
            try:
                with live_mirror.defer_submits_scope() as deferred:
                    with transaction() as bconn:
                        bctx = replace(ctx, conn=bconn)
                        b.on_bars(m1_epoch - 60.0, bars)
                        out[b.name] = b.on_minute(bctx)
                live_mirror.flush_deferred_scope(deferred)
            except Exception:
                log.exception("%s: live minute %s failed", b.name, m1.isoformat())
                record_event("error", b.name, f"live minute failed: {m1.isoformat()}")
        return ctx, out

    def paper_phase(self, ctx: Minute, out: dict) -> dict:
        """The rest of the minute, once every chain's live orders are out: the live books' paper trades, learning and
        bookkeeping (``after_minute``), then every other book's minute, each in its own savepoint.
        Wrapped in ``defer_submits_scope()`` so any book that schedules live orders in ``paper_phase``
        never broadcasts swaps before Postgres commits or from a rolled-back savepoint."""
        held: set[str] = set()
        with live_mirror.defer_submits_scope() as deferred:
            with transaction() as conn:
                ctx = replace(ctx, conn=conn)
                for b in list(self.my_books()):
                    try:
                        with live_mirror.defer_submits_scope():
                            with conn.transaction():                            # a savepoint per book
                                if getattr(b, "LIVE", False):
                                    out[b.name] = b.after_minute(ctx)
                                else:
                                    b.on_bars(ctx.m1_epoch - 60.0, ctx.bars)
                                    out[b.name] = b.on_minute(ctx)
                                held |= set(b.open_mints(conn))
                    except Exception:
                        out.pop(b.name, None)
                        log.exception("%s: minute %s failed", b.name, ctx.m1.isoformat())
                        record_event("error", b.name, f"minute failed: {ctx.m1.isoformat()}")
                self._sweep(ctx.m1_epoch, held)
                if self.quiet is not None:                   # the next minutes' trigger, read after every order of this one
                    self.quiet.maybe_refresh(conn, ctx.m1_epoch); out["quiet_bar"] = self.quiet.status()
                if self.exits is not None:                   # the next buys' take-profit, chosen after every order of this one
                    self.exits.maybe_refresh(conn, ctx.m1_epoch); out["take_profit"] = self.exits.status()
                if self.rotators:                            # per-book adaptive strategy stake multipliers (RH paper; live_rh when RH_ROTATOR_LIVE)
                    for rot in self.rotators.values():
                        rot.maybe_refresh(conn, ctx.m1_epoch)
                    out["strategy_rotator"] = {b: rot.status() for b, rot in self.rotators.items()}
                self._refresh_refused(conn, ctx.m1_epoch)
                # Re-sync live ownership after paper_phase so any seat change (_handover_check or operator handover edit)
                # takes effect atomically before the next minute's live_phase.
                sync_live_owners(self.books, conn=conn)
        live_mirror.flush_deferred_scope(deferred)
        removed = [b for b in self.my_books() if b.done]
        if removed:
            with _BOOKS_SWAP_LOCK:
                for b in removed:
                    b.finish()
                    if b in self.books:
                        self.books.remove(b)
                sync_live_owners(self.books)
        return out

    def run_minute(self, m1_epoch: float, trade: bool = True) -> dict:
        """One minute whole: its live phase, then its paper phase (minutes the engine catches up on, and tests)."""
        return self.paper_phase(*self.live_phase(m1_epoch, trade))



def release_stamp():
    """``ui_settings['release_applied_at']``: changes whenever ops/release.apply_release installs new models."""
    try:
        with transaction() as conn:
            r = conn.execute("SELECT value FROM ui_settings WHERE key = 'release_applied_at'").fetchone()
        return None if r is None else str(r["value"])
    except Exception:
        return None

def _status(key: str, value: dict) -> None:
    try:
        with transaction() as conn:
            conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                         (key, json.dumps({**value, "updated_at": datetime.now(timezone.utc).isoformat()}, default=str)))
    except Exception:
        log.debug("status write failed", exc_info=True)


def _is_fly_book(b) -> bool:
    ch = getattr(b, "chain", "sol")
    return getattr(b, "name", "") in ("fly", f"fly_{ch}")


def sync_live_owners(books: list, *, conn=None, seat_by_chain: dict[str, bool] | None = None) -> None:
    """Enforce strict per-chain single live-book ownership across ``books``, following the seat (``agent/handover.py``).

    On each chain:
    - The selector holds the live seat by default (when ``LIVE_WITHOUT_HANDOVER`` is on and no handover holds the seat):
      the chain's primary ``SelectorBook`` (``_can_live=True``) owns ``LIVE = True`` so live orders go out fast in
      ``live_phase`` while any admitted ``FlyBook`` runs in ``paper_phase`` racing to earn its seat.
    - Once a chain's ``FlyBook`` earns the seat via handover (``handover.state(conn, chain) is not None``), ``FlyBook``
      owns ``LIVE = True`` and ``SelectorBook`` drops to ``LIVE = False`` (still trading paper for the 24h seat review).
    - If a ``FlyBook`` is running without a primary ``SelectorBook`` on its chain and ``LIVE_WITHOUT_HANDOVER`` is on,
      ``FlyBook`` retains ``LIVE = True`` as fallback.
    - When ``LIVE_WITHOUT_HANDOVER`` is False and no handover holds the seat, neither book trades live (both race in paper).
    """
    from . import handover
    chains = sorted({getattr(b, "chain", "sol") for b in books})
    if seat_by_chain is not None:
        seats = {c: bool(seat_by_chain.get(c)) for c in chains}
    elif conn is not None:
        seats = {c: handover.state(conn, c) is not None for c in chains}
    elif chains:
        try:
            with transaction() as c_:
                seats = {c: handover.state(c_, c) is not None for c in chains}
        except Exception:
            log.debug("sync_live_owners: handover lookup failed; falling back to book has_seat", exc_info=True)
            seats = {c: any(bool(getattr(b, "has_seat", False)) for b in books if _is_fly_book(b) and getattr(b, "chain", "sol") == c) for c in chains}
    else:
        seats = {}
    fly_chains = {getattr(b, "chain", "sol") for b in books if _is_fly_book(b)}
    sel_chains = {getattr(b, "chain", "sol") for b in books if getattr(b, "_can_live", False)}
    for b in books:
        ch = getattr(b, "chain", "sol")
        has_seat = bool(seats.get(ch))
        if hasattr(b, "_can_live"):
            b.LIVE = bool(b._can_live and config.LIVE_WITHOUT_HANDOVER and not (has_seat and ch in fly_chains))
        elif _is_fly_book(b):
            b.LIVE = bool(has_seat or (config.LIVE_WITHOUT_HANDOVER and ch not in sel_chains))
        elif getattr(b, "name", "") == "rh_mr":
            live_on = bool(getattr(b, "live_enabled", False))
            if not live_on:
                try:
                    live_on = live_first.has_open_rh_spot(conn) if conn is not None else live_first.has_open_rh_spot()
                except Exception:
                    live_on = False
            b.LIVE = live_on


def admit_books(engine: MinuteEngine, live: bool) -> list:
    """Books that qualify now and are not running yet. Permanent multi-chain rule (2026-12-08): every enabled chain
    admits its own independent FlyBook and SelectorBook trained strictly on that chain's own curve."""
    from . import fly_session, handover, rising_clean
    from .selector_session import NoModel, SelectorBook
    new = []
    for m in markets.enabled():
        fly_name = "fly" if m.chain == "sol" else f"fly_{m.chain}"; sel_name = "selector" if m.chain == "sol" else f"selector_{m.chain}"
        if not engine.has_book(fly_name) and not any(b.name == fly_name for b in new):
            fb, why = fly_session.try_start(live, chain=m.chain)
            if fb is not None:
                new.append(fb)
            else:
                _status(m.fly_status_key, {"stage": "not trading", "detail": why, "chain": m.chain})
                # If no fly qualifies to trade on this chain (replaced definitions, failed replay, no deployable
                # bootstrap), clear any stale handover so the selector holds the live seat (agent/handover.py).
                if not str(why or "").startswith("fly book failed to start"):
                    try:
                        with transaction() as conn:
                            stale = handover.state(conn, m.chain)
                            if stale is not None:
                                handover.clear(conn, m.chain)
                                record_event("warning", "handover",
                                             f"cleared stale handover on {m.name}: no fly qualified to trade ({why}); selector holds the seat",
                                             {"chain": m.chain, "cleared_seat": stale, "reason": why})
                    except Exception:
                        log.debug("stale handover check failed on %s", m.chain, exc_info=True)
        if not engine.has_book(sel_name):               # whoever leads: the seat review races both books (agent/handover.py)
            try:
                new.append(SelectorBook(m.chain, live=True) if live else SelectorBook(m.chain))
            except NoModel as e:
                _status(m.selector_status_key, {"stage": "waiting for a model", "detail": str(e), "chain": m.chain})
        if m.chain == "rh" and (config.RH_SPOT_ENABLED or live_first.has_open_rh_spot()) and not engine.has_book("rh_mr") and not any(b.name == "rh_mr" for b in new):
            from ..rh import mr_1h
            from . import rh_mr_session
            with transaction() as conn:
                snap, _dep = mr_1h.latest_for_paper(conn)
            if snap is not None:
                try:
                    new.append(rh_mr_session.RhMrBook(live=live))
                except rh_mr_session.NoMrModel as e:
                    _status("rh_mr_status", {"stage": "waiting for a model", "detail": str(e), "chain": "rh"})
    if not engine.has_book(rising_clean.KIND):
        try:                                            # a paper test never stops the runner
            with transaction() as conn:
                test = rising_clean.state(conn)
            if test is not None:
                new.append(rising_clean.RisingBook())
        except Exception:
            log.exception("the rising + clean book did not start")
    sync_live_owners(list(engine.books) + new)
    for b in new:
        if hasattr(b, "write_startup_status"):
            b.write_startup_status()
    return new


def _live(engine, minute: int, trade: bool):
    try:
        return engine.live_phase(float(minute), trade=trade)
    except Exception:
        log.exception("%s live minute %s failed", engine.spec.chain, minute); record_event("error", "engine", f"{engine.spec.chain} live minute failed: {minute}")
        return None


def _prepare_reloads(snapshot: list) -> list[tuple[object, object, bool]]:
    """Run on ``_RELOAD_POOL``: NEVER mutate live book objects directly from the worker thread.
    Books implementing ``prepare_reload`` / ``apply_reload`` build immutable reload payloads in the background;
    other books are deferred to atomic main-thread ``maybe_reload()`` at the tick boundary."""
    out: list[tuple[object, object, bool]] = []
    for b in snapshot:
        if hasattr(b, "prepare_reload") and hasattr(b, "apply_reload"):
            try:
                out.append((b, b.prepare_reload(), True))
            except Exception:
                log.exception("%s: background model reload prepare failed", getattr(b, "name", b))
        else:
            out.append((b, None, False))
    return out


def _apply_reloads(prepared_list: list[tuple[object, object, bool]]) -> None:
    """Apply prepared reloads atomically on the main loop thread at tick boundary."""
    with _BOOKS_SWAP_LOCK:
        for b, prepared, has_two_phase in prepared_list:
            try:
                if has_two_phase:
                    if prepared is not None:
                        b.apply_reload(prepared)
                else:
                    b.maybe_reload()
            except Exception:
                log.exception("%s: model reload apply failed", getattr(b, "name", b))


def run_ready(engines: list, m1: float, *, utc_clock: live_first.MonotonicUtcClock | None = None) -> list:
    """Every chain's minutes its stream has written up to wall-clock minute ``m1``:
    1. Stage and run newest live-eligible minutes for ALL up-to-date chains via ``_LIVE_POOL`` FIRST so a lagging
       chain's catch-up never delays live entries on an up-to-date chain.
    2. Catch up lagging chains' older minutes (whole ``run_minute``), then stage and run their newest live minute.
    3. Advance ``engine.last_minute`` ONLY when ``_live()`` succeeds (returns non-None)."""
    papers, ran = [], []
    failed_this_call: set[int] = set()

    def _run_staged(staged: list[tuple]) -> None:
        if not staged:
            return
        lives = list(_LIVE_POOL.map(lambda s: _live(*s), staged)) if len(staged) > 1 else [_live(*s) for s in staged]
        for (engine, minute, _), lv in zip(staged, lives):
            if lv is not None:
                engine.last_minute = int(minute)
                papers.append((engine, minute, lv))
            else:
                failed_this_call.add(id(engine))

    def _ready_uptodate(cur_m1: float, exclude_ids: set[int]) -> list[tuple]:
        ready = []
        for other in engines:
            if id(other) in failed_this_call or id(other) in exclude_ids or not other.my_books() or cur_m1 <= other.last_minute:
                continue
            other_upto = other.ready_through(cur_m1)
            if other_upto > other.last_minute and int(other.last_minute) + 60 >= int(other_upto):
                ready.append((other, int(other_upto), other.tradeable(other_upto, cur_m1)))
        return ready

    def stage(m1_now: float) -> None:
        stage_start_now = utc_clock.now() if utc_clock is not None else time.time()
        stage_start_m1 = math.floor(stage_start_now / 60) * 60
        uptodate, lagging = [], []
        for engine in engines:
            if id(engine) in failed_this_call or not engine.my_books() or m1_now <= engine.last_minute:
                continue
            if (upto := engine.ready_through(m1_now)) <= engine.last_minute:    # only minutes this chain's stream has written
                continue
            if int(engine.last_minute) + 60 >= int(upto):
                uptodate.append((engine, int(upto), engine.tradeable(upto, m1_now)))
            else:
                lagging.append((engine, int(upto)))
        # Up-to-date chains' newest live minutes go out FIRST via _LIVE_POOL before any lagging catch-up runs.
        _run_staged(uptodate)
        lagging_ids = {id(e) for e, _ in lagging}
        has_other_engines = any(id(o) not in lagging_ids and o.my_books() for o in engines)
        staged_lag = []
        yielded = False
        for engine, upto in lagging:
            ok = True
            for minute in range(int(engine.last_minute) + 60, upto, 60):
                # Re-check clock before every lagging catch-up minute and yield immediately whenever any
                # up-to-date chain has a newly ready live minute OR the wall clock just crossed a :00 boundary
                # (never block Solana across :00!).
                now_s = utc_clock.now() if utc_clock is not None else time.time()
                wall_m1 = math.floor(now_s / 60) * 60
                cur_m1 = max(m1_now, wall_m1)
                newly_ready = _ready_uptodate(cur_m1, lagging_ids)
                clock_crossed = has_other_engines and wall_m1 > stage_start_m1 and abs(wall_m1 - m1_now) <= 3600
                if newly_ready or clock_crossed:
                    if newly_ready:
                        _run_staged(newly_ready)
                    ok = False
                    yielded = True
                    break
                try:
                    engine.run_minute(float(minute), trade=engine.tradeable(minute, m1_now))
                    engine.last_minute = int(minute)
                except Exception:
                    ok = False
                    failed_this_call.add(id(engine))
                    log.exception("%s minute %s failed", engine.spec.chain, minute)
                    record_event("error", "engine", f"{engine.spec.chain} minute failed: {minute}")
                    break
            if ok:
                staged_lag.append((engine, upto, engine.tradeable(upto, m1_now)))
            if yielded:
                break
        _run_staged(staged_lag)

    stage(m1)
    while papers:
        engine, minute, lv = papers.pop(0)
        st = None
        if lv is not None:
            try:
                st = engine.paper_phase(*lv)
            except Exception:
                log.exception("%s minute %s failed", engine.spec.chain, minute); record_event("error", "engine", f"{engine.spec.chain} minute failed: {minute}")
        ran.append((engine, minute, st))
        now_s = utc_clock.now() if utc_clock is not None else time.time()
        stage(math.floor(now_s / 60) * 60)        # a minute written meanwhile: its live phase before the next paper phase
    return ran


def main(stop_event: threading.Event | None = None, live: bool = False, check_lock=None) -> None:
    """One engine per enabled chain (markets.enabled()), all sharing one list of books: each engine feeds its minutes, as
    its own stream writes them, to its chain's books only — a lagging chain never holds another chain's minutes back."""
    engines = [MinuteEngine(live=live, market=m) for m in markets.enabled()]
    lead = engines[0]; books: list = []
    for e in engines:
        e.books = books                                  # the same list object: admission and removal are seen by every engine
    # the wallet's scheduled sales at every boundary from the runner's first second, from their own thread: never behind
    # the books loading or the engine warming up (agent/live_first.py)
    clock_chains = [m.chain for m in markets.enabled()]
    if (config.RH_ENABLED and config.RH_SPOT_ENABLED) or live_first.has_open_rh_spot():
        if "rh_spot" not in clock_chains:
            clock_chains.append("rh_spot")
    clock = live_first.LiveClock(books, clock_chains, live, stop_event, check_lock=check_lock).start()
    utc_clock = live_first.MonotonicUtcClock()
    try:
        while not (stop_event is not None and stop_event.is_set()):
            books += admit_books(lead, live)
            if books:
                break
            log.info("trading engine waiting: no book qualifies yet")
            (stop_event or threading.Event()).wait(MODEL_CHECK_S)
        else:
            return
        m_start = math.floor(utc_clock.now() / 60) * 60
        for e in engines:
            e.warm_up(m_start); e.last_minute = m_start - 60
        last_check = time.monotonic(); n_min = 0
        last_release, last_stamp_check = release_stamp(), -math.inf
        reload_fut = None
        db_backoff_s = 2.0

        while not (stop_event is not None and stop_event.is_set()):
            wall_now = utc_clock.now(); m1 = math.floor(wall_now / 60) * 60
            mono_now = time.monotonic()
            if mono_now - last_stamp_check >= 15.0 and live_first.mid_minute(wall_now):
                last_stamp_check, stamp = mono_now, release_stamp()
                if stamp != last_release:              # a release was applied (ops/release.py): reload at once
                    last_release, last_check = stamp, -math.inf
            try:
                # Verify Postgres advisory lock ownership strictly BEFORE running any live or paper tick!
                if check_lock is not None:
                    check_lock()
                if reload_fut is None and mono_now - last_check >= MODEL_CHECK_S and live_first.mid_minute(wall_now):   # read-only prepare on background thread; atomic swap on main thread
                    last_check = mono_now
                    reload_fut = _RELOAD_POOL.submit(_prepare_reloads, list(books))
                pub_seq = live_first.published_seq()
                if "utc_clock" in getattr(getattr(run_ready, "__code__", None), "co_varnames", ()):
                    ran = run_ready(engines, m1, utc_clock=utc_clock)
                else:
                    ran = run_ready(engines, m1)
                if not ran and reload_fut is not None and reload_fut.done() and live_first.mid_minute(utc_clock.now()):
                    try:
                        prepared_list = reload_fut.result()
                    except Exception:
                        log.exception("background model reload prepare failed")
                        prepared_list = []
                    reload_fut = None
                    _apply_reloads(prepared_list)
                    with _BOOKS_SWAP_LOCK:
                        sync_live_owners(books)
                        try:
                            books += admit_books(lead, live)
                        except Exception:
                            log.exception("book admission failed")
                if db_backoff_s > 2.0:
                    log.info("database connection recovered; trading engine loop resumed")
                    db_backoff_s = 2.0
            except runner.RunnerLockLost as e:
                log.critical("runner advisory lock lost; exiting trading engine immediately: %s", e)
                record_event("error", "runner", f"runner advisory lock lost; aborting cleanly: {e}")
                return
            except psycopg.OperationalError as e:
                log.warning("transient database error in trading engine (%s: %s); retrying in %.1fs",
                            type(e).__name__, e, db_backoff_s)
                (stop_event or threading.Event()).wait(db_backoff_s)
                db_backoff_s = min(db_backoff_s * 2.0, 15.0)
                continue
            for engine, minute, st in ran:
                n_min += 1
                if st is not None and engine.tradeable(minute, m1) and n_min % 10 == 0:
                    log.info("%s minute %s: traded %d eligible %d | %s", engine.spec.chain, st["minute"], st.get("mints_traded", 0), st.get("eligible", 0),
                             " | ".join(f"{b.name}: picks {(st.get(b.name) or {}).get('picks')} open {(st.get(b.name) or {}).get('open')} wealth {(st.get(b.name) or {}).get('wealth')}"
                                        for b in engine.my_books()))
            if not ran:                                  # between minutes: bookkeeping that waits for an idle wallet
                live_first.idle_mirrors()
            live_first.wait_published(POLL_S, pub_seq)   # returns immediately if a stream published during this iteration
    finally:
        clock.close()
        for b in books:
            try:
                b.finish()
            except Exception:
                log.exception("%s: finish failed", b.name)
        live_first.stop_mirrors()                       # each waits for its order in flight