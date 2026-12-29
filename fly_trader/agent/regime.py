"""Rules for the market we are in, switched on by a trigger read from closed data (Bryce, 2026-11-03: "there are rules that need
to be applied now that don't need to be applied earlier in the year. Discover those rules and what the proper triggers for them
should be"; the study is data/scratch/regime_20261103).

Quiet bar, old coin (Solana): while few young coins pass the selector's bar, a coin at least ``OLD_H`` hours past its graduation
is not bought. The trigger is the selector's own pass rate: the buys it allowed (``fly_scored.teacher_allow``, one per coin per
240 minutes, as the book trades them) of coins younger than ``OLD_H``, per day over the last ``SHORT_D`` days against the last
``LONG_D``; quiet when log((short + 0.5) / (long + 0.5)) <= ``QUIET_LOG``. Counting young coins only keeps the rule out of its
own trigger. With under ``MIN_LONG_D`` days of history, or a failed read, the market is not quiet and the rule stands aside.
- Measured on #640's out-of-sample Solana book under today's rules, 05-10..11-02, at deployed stakes: the old coins it skips
  averaged -3.5 % a trade against +10.5 % for the rest bought in quiet spells; it helped in 8 of the 9 half-months it acted in.
  Skipping the same coins at every pass rate loses money: the rule belongs to quiet spells. On Robinhood Chain it does not help.
- On the live wallet since 10-17 the same rule (with the study's first cut) would have skipped 6 buys that lost 0.281 SOL,
  both 7rTNgVdQ buys among them.
Live money first (CLAUDE.md): the rate is read in the paper phase, at most every ``REFRESH_S`` (one indexed query, ~0.35 s),
after the wallet's orders; ``MinuteEngine.eligible`` reads the cached flag.

The take-profit its recent trades favour (Robinhood Chain & Solana): ``ExitChoice``, below.
The adaptive per-strategy stake rotator (Robinhood Chain): ``StrategyRotator``, below (paper books on by default;
``live_rh`` gated off behind ``config.RH_ROTATOR_LIVE``). Which chain has which rule: markets.RULES
('quiet_bar', 'take_profit_choice', 'strategy_rotator'; agent/minute_engine builds them).
"""
from __future__ import annotations

import datetime as dt
import logging
import math

from .. import config
from ..db.apilog import record_event

log = logging.getLogger(__name__)
OLD_H = 20.4                     # hours past graduation: the rule's old coin, and the young coins its trigger counts are younger
SHORT_D, LONG_D, MIN_LONG_D = 3, 30, 14
QUIET_LOG = -0.230               # the lowest fifth of the study's history before 10-02 (the book's own young picks)
QUIET_FRESH_S = 6 * 3600.0       # require recent Solana rows in fly_scored before trusting the quiet-bar trigger
ENTRY_S = 240 * 60.0             # one buy per coin per hold, as the book trades the selector's picks
REFRESH_S = 600


def pass_rates(rows, now: float) -> tuple[float, float, float] | None:
    """(young buys a day over ``SHORT_D`` days, over ``LONG_D`` days or the history there is, the log ratio) from ``rows``
    of (mint, decision time, graduation time) the selector allowed; None with under ``MIN_LONG_D`` days of history."""
    by: dict[str, list[float]] = {}
    for mint, t, g in rows:
        if g is not None and t <= now and (t - g) / 3600.0 < OLD_H:
            by.setdefault(mint, []).append(t)
    if not by:
        return None
    entries = []
    for ts in by.values():
        last = -math.inf
        for t in sorted(ts):
            if t >= last + ENTRY_S:
                entries.append(t); last = t
    days = min(float(LONG_D), (now - min(entries)) / 86400.0)
    if days < MIN_LONG_D:
        return None
    short = sum(1 for t in entries if t >= now - SHORT_D * 86400.0) / SHORT_D
    long_ = sum(1 for t in entries if t >= now - days * 86400.0) / days
    return short, long_, math.log((short + 0.5) / (long_ + 0.5))


class QuietBar:
    """The trigger's last reading; ``blocks`` is the rule."""
    __slots__ = ("short", "long", "ratio", "quiet", "at")

    def __init__(self):
        self.short = self.long = self.ratio = None; self.quiet = False; self.at = -math.inf

    def refresh(self, conn, now: float) -> None:
        self.at = now
        try:
            with conn.transaction():                     # a savepoint: a failed read never aborts the minute's transaction
                latest = conn.execute(
                    "SELECT extract(epoch from max(ts))::float8 AS max_t FROM fly_scored WHERE chain = 'sol' AND ts <= to_timestamp(%s)",
                    (now,),
                ).fetchone()
                max_t = float(latest["max_t"]) if latest and latest["max_t"] is not None else None
                if max_t is None or not math.isfinite(max_t) or (now - max_t) > QUIET_FRESH_S:
                    r = None
                else:
                    rows = conn.execute("""SELECT f.mint, extract(epoch from f.ts)::float8 AS t, extract(epoch from cm.graduated_at)::float8 AS g
                                           FROM fly_scored f JOIN corpus_meta cm ON cm.mint = f.mint
                                           WHERE f.chain = 'sol' AND f.teacher_allow AND f.ts > to_timestamp(%s) AND f.ts <= to_timestamp(%s)""",
                                        (now - (LONG_D + 1) * 86400.0, now)).fetchall()
                    r = pass_rates([(x["mint"], x["t"], x["g"]) for x in rows], now)
        except Exception:
            log.exception("quiet-bar trigger: read failed; the rule stands aside")
            r = None
        was = self.quiet
        self.short, self.long, self.ratio = r if r is not None else (None, None, None)
        self.quiet = r is not None and r[2] <= QUIET_LOG
        if self.quiet != was:                            # the console's bell shows each switch
            msg = (f"quiet bar {'on: Solana coins at least ' + format(OLD_H, 'g') + ' h old are not bought' if self.quiet else 'off'}; young buys a day "
                   f"{self.short or 0.0:.2f} over {SHORT_D} d against {self.long or 0.0:.2f} (log ratio {self.ratio if self.ratio is not None else float('nan'):+.3f}, trigger {QUIET_LOG:+.3f})")
            log.info(msg); record_event("info", "regime", msg, self.status())

    def maybe_refresh(self, conn, now: float) -> None:
        if now - self.at >= REFRESH_S:
            self.refresh(conn, now)

    def blocks(self, info: dict) -> bool:
        age = info.get("age_h")
        return self.quiet and age is not None and age >= OLD_H

    def status(self) -> dict:
        return {"quiet": self.quiet, "young_buys_3d": self.short, "young_buys_30d": self.long, "log_ratio": self.ratio, "trigger": QUIET_LOG, "old_h": OLD_H}


# ---------------------------------------------------------------- Adaptive take-profit choice (Robinhood Chain & Solana)
# Each new buy takes the take-profit line that would have done best on the chain's selector book over the last
# ``window_days`` days: the base rule (agent/paper_trading.take_profit_base: x2 on a coin bought far below its high,
# else none) or a sale at one of ``levels`` on any coin. Each line's return is replayed on the trade's own minute
# closes and keeps its real exit's costs as a share, so the line in use never decides its own comparison.
# - Robinhood Chain (14 days, min 8 trades, +20/+30/+50 %, ungated, non-crash): measured on #640's OOS RH book
#   (08-09..11-02, data/scratch/regime_20261103): +0.136 of the bankroll against base's +1.598, ahead in every period.
# - Solana (21 days, min 10 trades, +30/+50/+100 %, bear-gated base < 0 %, including crash exits truncated at
#   closed_at): ungated ExitChoice loses on Solana during bull runs by capping 3x–5x runners, while gating on
#   base_mean < 0 % stayed 100 % off across Jun–Oct (0 false triggers) and saved +0.120/+0.142 bankroll units
#   (+0.60/+0.71 SOL) in the Nov–Dec drawdown across live and paper_selector (net +0.115/+0.136 over May–Dec).
#   Because pump_minutes retains ~7 days in Postgres and archives older days to data/corpus/stream/YYYY-MM-DD.parquet,
#   Solana transparently fills archived days from those parquets for trades not covered by pump_minutes.
EXIT_WINDOW_D, EXIT_MIN_TRADES, EXIT_LEVELS, EXIT_BOOK = 14, 8, (1.2, 1.3, 1.5), "paper_rh_selector"
SOL_EXIT_WINDOW_D, SOL_EXIT_MIN_TRADES, SOL_EXIT_LEVELS, SOL_EXIT_BOOK = 21, 10, (1.3, 1.5, 2.0), "paper_selector"
SOL_EXIT_BASE_MAX = 0.0


def exit_price(path, entry: float, x: float | None, t_end: float) -> float | None:
    """The close a position bought at ``entry`` would have been sold on: the first minute close at or above ``x`` × ``entry``
    (a take-profit, sold on that close as the books do) before ``t_end``, else the last close up to ``t_end`` (its hold);
    None without a close. ``path``: (minute start, close) in time order."""
    last = None
    for t, c in path:
        if t > t_end:
            break
        if c is None or c <= 0:
            continue
        if x and c >= x * entry:
            return c
        last = c
    return last


def exit_means(rows, levels: tuple[float, ...] = EXIT_LEVELS) -> tuple[dict, int]:
    """Each line's mean return over ``rows`` of (realized return, entry price, line used, base line, path, hold end): every
    line replayed on the path, scaled by the real exit (its costs kept as a share)."""
    acc = {"base": [], **{x: [] for x in levels}}
    for r, entry, used, base, path, t_end in rows:
        p_used = exit_price(path, entry, used, t_end)
        if not p_used:
            continue
        for k in acc:
            p = exit_price(path, entry, base if k == "base" else k, t_end)
            if p:
                acc[k].append((1.0 + r) * p / p_used - 1.0)
    n = min(len(v) for v in acc.values())
    return {k: sum(v) / len(v) for k, v in acc.items() if v}, n


def _load_stream_parquets(need_days: set[dt.date], need_mints: list[str]) -> dict[str, list[tuple[float, float | None]]]:
    """Load archived Solana minute closes from ``CORPUS_DIR/stream/YYYY-MM-DD.parquet`` for positions older than
    ``pump_minutes`` retention; returns an empty map cleanly when archive files do not exist."""
    out: dict[str, list[tuple[float, float | None]]] = {}
    if not need_days or not need_mints:
        return out
    stream_dir = config.CORPUS_DIR / "stream"
    if not stream_dir.is_dir():
        return out
    import pyarrow as pa
    import pyarrow.parquet as pq
    for day in sorted(need_days):
        fp = stream_dir / f"{day:%Y-%m-%d}.parquet"
        if not fp.exists():
            continue
        try:
            tbl = pq.read_table(fp, columns=["mint", "ts", "close"], filters=[("mint", "in", need_mints)])
        except Exception:
            log.debug("Solana take-profit choice: could not read %s", fp, exc_info=True)
            continue
        if tbl.num_rows:
            ms = tbl["mint"].to_pylist()
            ts_us = tbl["ts"].cast(pa.timestamp("us", tz="UTC")).cast(pa.int64()).to_pylist()
            cs = tbl["close"].to_pylist()
            for m, tu, c in zip(ms, ts_us, cs):
                out.setdefault(m, []).append((tu / 1e6, float(c) if c is not None else None))
    return out


class ExitChoice:
    """The take-profit line new buys take (``line``), re-chosen at most every ``REFRESH_S`` in the paper phase.
    Defaults to Robinhood Chain when ``market`` is omitted; pass ``markets.SOL`` for Solana's bear-gated choice."""
    __slots__ = ("chain", "label", "book", "minutes_table", "window_days", "min_trades", "levels", "base_max", "include_crash", "x", "means", "n", "at")

    def __init__(self, market=None):
        sol = market is not None and market.chain == "sol"
        self.chain = "sol" if sol else (market.chain if market is not None else "rh")
        self.label = "Solana" if sol else (market.name if market is not None else "RH")
        self.book = SOL_EXIT_BOOK if sol else (market.selector_book if market is not None else EXIT_BOOK)
        if sol:
            self.minutes_table = "pump_minutes"
        else:
            from .. import evm
            self.minutes_table = evm.spec_for(self.chain).t("minutes")
        self.window_days = SOL_EXIT_WINDOW_D if sol else EXIT_WINDOW_D
        self.min_trades = SOL_EXIT_MIN_TRADES if sol else EXIT_MIN_TRADES
        self.levels = SOL_EXIT_LEVELS if sol else EXIT_LEVELS
        self.base_max: float | None = SOL_EXIT_BASE_MAX if sol else None
        self.include_crash = sol
        self.x = None; self.means: dict = {}; self.n = 0; self.at = -math.inf

    def _paths_for(self, conn, pos: list[dict], now: float) -> dict[str, list[tuple[float, float | None]]]:
        mints = sorted({p["mint"] for p in pos})
        if not mints:
            return {}
        min_t0 = min(p["t0"] for p in pos)
        db_rows = conn.execute(f"SELECT mint, extract(epoch from ts)::float8 AS t, close FROM {self.minutes_table} "
                               "WHERE mint = ANY(%s) AND ts >= to_timestamp(%s) AND ts <= to_timestamp(%s) ORDER BY mint, ts",
                               (mints, min_t0, now + 60.0)).fetchall()
        by_mint: dict[str, list[tuple[float, float | None]]] = {}
        for r in db_rows:
            by_mint.setdefault(r["mint"], []).append((r["t"], float(r["close"]) if r["close"] is not None else None))
        if self.chain == "sol":
            need_days: set[dt.date] = set(); need_mints: set[str] = set()
            for p in pos:
                t_end = p["t_close"] if p["forced_exit_kind"] == "crash" else p["t0"] + float(p["hold_s"]) - 60.0
                pts = [t for t, _ in by_mint.get(p["mint"], ()) if p["t0"] <= t <= t_end + 60.0]
                if not pts or pts[0] > p["t0"] + 600.0:
                    need_mints.add(p["mint"])
                    d0 = dt.datetime.fromtimestamp(p["t0"], dt.timezone.utc).date()
                    d1 = dt.datetime.fromtimestamp(t_end + 3600.0, dt.timezone.utc).date()
                    cur = d0
                    while cur <= d1:
                        need_days.add(cur); cur += dt.timedelta(days=1)
            if need_days:
                for m, extra in _load_stream_parquets(need_days, sorted(need_mints)).items():
                    by_mint.setdefault(m, []).extend(extra)
                for m in need_mints:
                    if m in by_mint:
                        by_mint[m].sort(key=lambda x: x[0])
        return by_mint

    def refresh(self, conn, now: float) -> None:
        self.at = now; rows = []
        forced_sql = ("(p.forced_exit_kind IS NULL OR p.forced_exit_kind IN ('take_profit', 'crash'))"
                      if self.include_crash else "(p.forced_exit_kind IS NULL OR p.forced_exit_kind = 'take_profit')")
        try:
            with conn.transaction():                     # a savepoint: a failed read never aborts the minute's transaction
                pos = conn.execute(f"""SELECT p.mint, extract(epoch from COALESCE(d.ts, p.opened_at))::float8 AS t0,
                                              extract(epoch from p.closed_at)::float8 AS t_close, p.forced_exit_kind,
                                              p.entry_price, p.cost_sol, p.realized_sol,
                                              COALESCE(p.hold_s, (d.detail->>'hold_s')::float, 14400) AS hold_s, (d.detail->>'take_profit_x')::float AS used,
                                              CASE WHEN d.detail ? 'tp_base_x' THEN (d.detail->>'tp_base_x')::float
                                                   ELSE (d.detail->>'take_profit_x')::float END AS base       -- older buys: no choice existed
                                       FROM positions p LEFT JOIN decisions d ON d.id = p.entry_decision_id
                                       WHERE p.book = %s AND p.status = 'closed' AND {forced_sql}
                                         AND p.closed_at > to_timestamp(%s) AND p.closed_at <= to_timestamp(%s) AND p.cost_sol > 0 AND p.entry_price > 0
                                         AND p.realized_sol IS NOT NULL""", (self.book, now - self.window_days * 86400.0, now)).fetchall()
                by_mint = self._paths_for(conn, pos, now)
            for p in pos:
                t_end = p["t_close"] if (self.include_crash and p["forced_exit_kind"] == "crash") else p["t0"] + float(p["hold_s"]) - 60.0
                path = [(t, c) for t, c in by_mint.get(p["mint"], ()) if p["t0"] <= t <= t_end + 60.0]
                rows.append((float(p["realized_sol"]) / float(p["cost_sol"]), float(p["entry_price"]), p["used"], p["base"], path, t_end))
            means, n = exit_means(rows, levels=self.levels)
        except Exception:
            log.exception("%s take-profit choice: read failed; new buys take the base rule", self.label)
            means, n = {}, 0
        was = self.x; self.means, self.n = means, n
        base_mean = means.get("base", math.inf)
        gated = self.base_max is None or base_mean < self.base_max
        best = max(self.levels, key=lambda k: (round(means.get(k, -math.inf), 9), k)) if means else None   # a tie sells later
        self.x = best if best is not None and gated and n >= self.min_trades and means.get(best, -math.inf) > base_mean else None
        if self.x != was:                                # the console's bell shows each change
            msg = (f"{self.label} take-profit: new buys sell at {'+' + format(100 * (self.x - 1), '.0f') + ' % on any coin' if self.x else 'the base rule (x2 on a coin bought far below its high)'}; "
                   f"over the last {self.window_days} days' {n} trades: " + ", ".join(f"{'base' if k == 'base' else '+' + format(100 * (k - 1), '.0f') + ' %'} {100 * v:+.1f} %" for k, v in means.items()))
            log.info(msg); record_event("info", "regime", msg, self.status())

    def maybe_refresh(self, conn, now: float) -> None:
        if now - self.at >= REFRESH_S:
            self.refresh(conn, now)

    def line(self, base: float | None) -> float | None:
        return self.x if self.x is not None else base

    def status(self) -> dict:
        out = {"take_profit_x": self.x, "trades": self.n, "means": {("base" if k == "base" else f"x{k:g}"): v for k, v in self.means.items()}, "window_days": self.window_days}
        if self.base_max is not None:
            out["base_max"] = self.base_max
        return out


# ---------------------------------------------------------------- Adaptive strategy rotator (Robinhood Chain)
# Scales each strategy's stake smoothly from its own book's strictly causal closed trades (closed_at < now), weighted
# with a 14-day exponential half-life. Winning strategies scale smoothly up to 1.5x (hard risk caps still apply in
# agent/sizing.size_position); losing strategies throttle down smoothly to 0.0 (hard pause). Cold-start (fewer than
# ``ROTATOR_MIN_N`` closed trades), DB errors, and non-finite inputs all fail neutral at 1.0.
ROTATOR_HALF_LIFE_D = 14.0
ROTATOR_MIN_N = 10
ROTATOR_RET_MIN, ROTATOR_RET_MAX = -1.0, 20.0
ROTATOR_VAR_FLOOR = 1e-6
ROTATOR_SE_FLOOR = 1e-6
ROTATOR_POS_T_SCALE = 1.5
ROTATOR_MAX_MULT = 1.5


def rotator_stats(rows, now: float, *, half_life_days: float = ROTATOR_HALF_LIFE_D, min_n: int = ROTATOR_MIN_N) -> dict[str, dict]:
    """Per-strategy exponentially-weighted causal sizing stats from ``rows`` of
    ``(strategy, closed_s, cost_sol, realized_sol)`` strictly before ``now`` (``closed_s < now``).

    Returns ``{strategy: {n, n_eff, mu, var, se, t, mult, paused}}``. Cold-start (``n < min_n``) or non-finite values
    fail neutral (``mult = 1.0``, ``paused = False``).
    """
    if not (math.isfinite(now) and math.isfinite(half_life_days) and half_life_days > 0.0):
        return {}
    by: dict[str, list[tuple[float, float]]] = {}
    decay = math.log(2.0) / (half_life_days * 86400.0)
    for strat, closed_s, cost, realized in rows:
        if not strat or closed_s is None or cost is None or realized is None:
            continue
        try:
            cs = float(closed_s); c = float(cost); rz = float(realized)
        except (TypeError, ValueError):
            continue
        # Reject Postgres NaN/Inf (note: 'NaN'::float8 > 0 is TRUE in PostgreSQL) and future/same-instant closes.
        if not (math.isfinite(cs) and math.isfinite(c) and math.isfinite(rz)):
            continue
        if cs >= now or c <= 0.0:
            continue
        raw_r = rz / c
        if not math.isfinite(raw_r):
            continue
        r = max(ROTATOR_RET_MIN, min(ROTATOR_RET_MAX, raw_r))
        w = math.exp(-decay * max(0.0, now - cs))
        if not math.isfinite(w):
            continue
        by.setdefault(str(strat), []).append((w, r))
    out: dict[str, dict] = {}
    for strat, pts in sorted(by.items()):
        n = len(pts)
        neutral = {"n": n, "n_eff": None, "mu": None, "var": None, "se": None, "t": None, "mult": 1.0, "paused": False}
        if n < min_n:
            out[strat] = neutral
            continue
        sw = sum(w for w, _ in pts)
        sw2 = sum(w * w for w, _ in pts)
        if not (math.isfinite(sw) and math.isfinite(sw2) and sw > 0.0 and sw2 > 0.0):
            out[strat] = neutral
            continue
        n_eff = (sw * sw) / sw2
        mu = sum(w * r for w, r in pts) / sw
        var = sum(w * (r - mu) ** 2 for w, r in pts) / sw
        if not (math.isfinite(n_eff) and math.isfinite(mu) and math.isfinite(var)):
            out[strat] = neutral
            continue
        se = math.sqrt(max(var, ROTATOR_VAR_FLOOR) / max(1.0, n_eff))
        t = mu / max(se, ROTATOR_SE_FLOOR)
        if not (math.isfinite(se) and math.isfinite(t)):
            out[strat] = neutral
            continue
        if mu >= 0.0:
            mult = max(0.0, min(ROTATOR_MAX_MULT, 1.0 + 0.5 * (t / ROTATOR_POS_T_SCALE)))
        else:
            mult = max(0.0, min(1.0, 1.0 + t))
        if not math.isfinite(mult):
            out[strat] = neutral
            continue
        out[strat] = {"n": n, "n_eff": n_eff, "mu": mu, "var": var, "se": se, "t": t, "mult": mult, "paused": mult <= 0.0}
    return out


class StrategyRotator:
    """Per-book causal strategy stake multiplier, refreshed at most every ``REFRESH_S`` in warm-up / paper phase.

    Enabled on paper books of chains with ``markets.RULES['strategy_rotator']`` (Robinhood Chain), and on the chain's
    live book only when ``config.RH_ROTATOR_LIVE`` is True. Each book reads strictly its own closed positions.
    """
    __slots__ = ("market", "chain", "book", "is_live_book", "half_life_days", "min_n", "stats", "_paused", "at")

    def __init__(self, market, book: str, *, half_life_days: float = ROTATOR_HALF_LIFE_D, min_n: int = ROTATOR_MIN_N):
        self.market = market
        self.chain = market.chain
        self.book = book
        self.is_live_book = (book == market.live_book)
        self.half_life_days = float(half_life_days)
        self.min_n = int(min_n)
        self.stats: dict[str, dict] = {}
        self._paused: dict[str, bool] = {}
        self.at = -math.inf

    def enabled(self) -> bool:
        if not self.market.has("strategy_rotator"):
            return False
        if self.is_live_book:
            return self.chain == "rh" and bool(config.RH_ROTATOR_LIVE)
        return True

    def refresh(self, conn, now: float) -> None:
        self.at = now
        if not self.market.has("strategy_rotator"):
            self.stats = {}
            self._paused = {}
            return
        try:
            from ..ops.book_stats import CLOSED_FILTER
            with conn.transaction():                     # a savepoint: a failed read never aborts the minute's transaction
                rows = conn.execute(
                    f"""SELECT strategy, extract(epoch from closed_at)::float8 AS closed_s, cost_sol, realized_sol
                        FROM positions
                        WHERE book = %s AND {CLOSED_FILTER} AND closed_at IS NOT NULL AND closed_at < to_timestamp(%s)
                          AND cost_sol > 0 AND realized_sol IS NOT NULL AND strategy IS NOT NULL""",
                    (self.book, now),
                ).fetchall()
            stats = rotator_stats(
                [(r["strategy"], r["closed_s"], r["cost_sol"], r["realized_sol"]) for r in rows],
                now,
                half_life_days=self.half_life_days,
                min_n=self.min_n,
            )
        except Exception:
            log.exception("%s rotator (%s): read failed; multipliers fail neutral (1.0)", self.chain, self.book)
            stats = {}
        self.stats = stats
        if not self.enabled():
            return
        for strat in sorted(set(self._paused) | set(stats)):
            was = self._paused.get(strat, False)
            st = stats.get(strat)
            now_paused = bool(st and st["paused"])
            if now_paused != was:
                mu = st["mu"] if st and st.get("mu") is not None else float("nan")
                t = st["t"] if st and st.get("t") is not None else float("nan")
                n = st["n"] if st else 0
                mult = st["mult"] if st else 1.0
                msg = (f"{self.market.name} strategy rotator ({self.book}): {strat} "
                       f"{'paused (mult 0.00)' if now_paused else f'active (mult {mult:.2f})'}; "
                       f"n={n}, weighted mean {mu:+.3f}, t={t:+.2f}")
                log.info(msg)
                record_event("info", "regime", msg, {
                    "chain": self.chain, "book": self.book, "strategy": strat,
                    "n": n, "mu": None if not math.isfinite(mu) else mu,
                    "t": None if not math.isfinite(t) else t, "mult": mult, "paused": now_paused,
                })
            self._paused[strat] = now_paused

    def maybe_refresh(self, conn, now: float) -> None:
        if now - self.at >= REFRESH_S:
            self.refresh(conn, now)

    def multiplier(self, strategy: str | None) -> float:
        if not strategy or not self.enabled():
            return 1.0
        st = self.stats.get(strategy)
        if not st:
            return 1.0
        m = st.get("mult", 1.0)
        return float(m) if (m is not None and math.isfinite(float(m))) else 1.0

    def is_paused(self, strategy: str | None) -> bool:
        return self.multiplier(strategy) <= 0.0

    def pause_reason(self, strategy: str | None) -> str:
        st = self.stats.get(strategy or "") if strategy else None
        if not st:
            return f"strategy {strategy or '?'} paused by rotator"
        mu = st.get("mu"); t = st.get("t")
        mu_s = f"{mu:+.3f}" if mu is not None and math.isfinite(mu) else "n/a"
        t_s = f"{t:+.2f}" if t is not None and math.isfinite(t) else "n/a"
        return f"strategy {strategy} paused by rotator (n={st.get('n', 0)}, mu={mu_s}, t={t_s}, mult=0.00)"

    def status(self) -> dict:
        return {
            "chain": self.chain,
            "book": self.book,
            "enabled": self.enabled(),
            "half_life_days": self.half_life_days,
            "min_n": self.min_n,
            "strategies": {
                s: {k: st[k] for k in ("n", "n_eff", "mu", "t", "mult", "paused")}
                for s, st in sorted(self.stats.items())
            },
        }


def rotator_for(ctx, book: str) -> StrategyRotator | None:
    """The enabled StrategyRotator for ``book`` on ``ctx.engine``, else None."""
    eng = getattr(ctx, "engine", None)
    if eng is None:
        return None
    rots = getattr(eng, "rotators", None)
    rot = rots.get(book) if isinstance(rots, dict) else None
    return rot if rot is not None and rot.enabled() else None
