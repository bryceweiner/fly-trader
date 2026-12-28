"""Standalone Robinhood Chain 1-hour mean-reversion paper book (``paper_rh_mr``).

Runs beside ``selector_rh`` and ``fly_rh`` inside ``MinuteEngine`` for ``chain == 'rh'`` with ``LIVE = False`` so two
books never contend for the single ETH wallet. Uses the exact shared ``fly_trader/rh/mr_1h.HourlyBarState`` and
``paper_trading.EXIT_RULES`` (including configurable ``stop_loss_frac``, ``take_profit_x``, and ``max_hold_h``) plus
hourly target exits (``close > SMA5`` or ``close >= SMA20``).
"""
from __future__ import annotations

import json
import logging
import math
import uuid
from datetime import datetime, timezone

from .. import config, markets
from ..db.apilog import record_event
from ..db.connection import transaction
from ..execution import ledger
from ..execution.broker_paper import PaperBroker
from ..rh import mr_1h
from . import paper_trading, rails

log = logging.getLogger(__name__)
BOOK = "paper_rh_mr"
WARMUP_HOURS = 72


class NoMrModel(RuntimeError):
    """No current deployable ``rh_mr_1h`` snapshot exists."""


class RhMrBook:
    name = "rh_mr"
    chain = "rh"
    LIVE = False

    def __init__(self, *, snapshot: dict | None = None, artifact: dict | None = None):
        if snapshot is None or artifact is None:
            with transaction() as conn:
                snap = mr_1h.latest_current(conn, require_deployable=True)
            if snap is None:
                raise NoMrModel("no deployable rh_mr_1h snapshot for current definitions")
            snapshot = snap
            artifact = mr_1h.load_verified_artifact(
                snap["path"], expected_sha256=snap["sha256"], allow_root=config.BRAIN_DIR,
            )
        sel = artifact.get("selected") or {}
        strat = str(sel.get("strategy") or "")
        if strat not in mr_1h.STRAT_SPECS:
            raise NoMrModel(f"unknown RH MR strategy in snapshot: {strat!r}")
        self.snapshot = snapshot
        self.artifact = artifact
        self.snapshot_id = int(snapshot["id"])
        self.strategy = strat
        self.spec = mr_1h.STRAT_SPECS[strat]
        self.hold_s = float(self.spec.max_hold_h * 3600)
        cfg_sl = float(config.RH_MR_STOP_LOSS_FRAC)
        raw_sl = cfg_sl if cfg_sl > 0.0 else float(sel.get("stop_loss_frac") or 0.0)
        self.stop_loss_frac = raw_sl if (0.0 < raw_sl < 1.0) else None
        self.max_positions = int(config.RH_MR_MAX_POSITIONS)
        self.size_sol_eq = float(config.RH_MR_SIZE_SOL_EQ)
        self.market = markets.RH
        self.broker = PaperBroker(BOOK)
        self.run_id = str(uuid.uuid4())
        self.beat_no = 0
        self.done = False
        self.hourly = mr_1h.HourlyBarState(
            fee_hurdle_mult=float(config.RH_MR_FEE_HURDLE_MULT),
            size_sol_eq=self.size_sol_eq,
            min_resq_sol_eq=float(config.RH_MR_MIN_RESQ_SOL_EQ),
            min_vol15_sol_eq=float(config.RH_MR_MIN_VOL15_SOL_EQ),
        )
        self.pending_entries: dict[str, dict] = {}   # mint -> {"sig_end", "expire_s", "dist", "rt_est", "quote_class"}
        self.pending_exits: dict[str, int] = {}      # mint -> ex_end epoch s (target exit emitted at hour close)
        self._attached = False
        self._last_check = 0.0

    def write_startup_status(self) -> None:
        try:
            with transaction() as conn:
                conn.execute(
                    "INSERT INTO ui_settings (key, value) VALUES ('rh_mr_status', %s) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                    (json.dumps({
                        "stage": "trading",
                        "book": BOOK,
                        "strategy": self.strategy,
                        "stop_loss_frac": self.stop_loss_frac,
                        "max_hold_h": self.spec.max_hold_h,
                        "max_positions": self.max_positions,
                        "snapshot_id": self.snapshot_id,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }),),
                )
        except Exception:
            log.debug("rh_mr_status write failed", exc_info=True)

    def _warmup_from_db(self, conn, m1_epoch: float, open_mints: set[str]) -> int:
        """Load the last ``WARMUP_HOURS`` of ``rh_minutes`` so ``SMA(50)`` is warm from minute 1 (idempotent)."""
        since = datetime.fromtimestamp(float(m1_epoch) - WARMUP_HOURS * 3600.0, timezone.utc)
        until = datetime.fromtimestamp(float(m1_epoch) - 60.0, timezone.utc)
        rows = conn.execute(
            "SELECT mint, ts, open, high, low, close, buy_eth, sell_eth, resq_eth, fee_rate, quote_class "
            "FROM rh_minutes WHERE ts >= %s AND ts < %s AND close > 0 AND resq_eth > 0 ORDER BY ts, mint",
            (since, until),
        ).fetchall()
        last_exits: dict[str, int] = {}
        for r in rows:
            ts_s = int(r["ts"].timestamp())
            vol = float(r["buy_eth"] or 0.0) + float(r["sell_eth"] or 0.0)
            ev = self.hourly.update_minute(
                r["mint"], ts_s,
                open_px=float(r["open"] or r["close"]),
                high_px=float(r["high"] or r["close"]),
                low_px=float(r["low"] or r["close"]),
                close_px=float(r["close"]),
                vol_eth=vol,
                resq_eth=float(r["resq_eth"]),
                fee_rate=float(r["fee_rate"]) if r["fee_rate"] is not None else None,
                quote_class=r["quote_class"],
            )
            if ev is not None and ev.exits.get(self.strategy) and ev.mint in open_mints and ev.sig_end >= m1_epoch - 3600.0:
                last_exits[ev.mint] = ev.sig_end
        for ev in self.hourly.finalize_due(m1_epoch - 60.0):
            if ev.exits.get(self.strategy) and ev.mint in open_mints and ev.sig_end >= m1_epoch - 3600.0:
                last_exits[ev.mint] = ev.sig_end
        self.pending_exits.update(last_exits)
        self._attached = True
        return len(rows)

    def on_bars(self, t_start: float, bars: dict) -> None:
        # HourlyBarState ingests full OHLC+vol+quote_class directly in on_minute/_warmup_from_db.
        pass

    def open_mints(self, conn) -> set[str]:
        return {p["mint"] for p in ledger.open_positions(conn, BOOK)}

    def maybe_reload(self) -> None:
        with transaction() as conn:
            mr_on = mr_1h.is_enabled(conn)
            opens_n = len(self.open_mints(conn))
            snap = mr_1h.latest_current(conn, require_deployable=True) if mr_on else None
        if not mr_on:
            if opens_n == 0:
                self.done = True
            return
        if snap is None:
            if opens_n == 0:
                self.done = True
            return
        if int(snap["id"]) == self.snapshot_id:
            return
        art = mr_1h.load_verified_artifact(snap["path"], expected_sha256=snap["sha256"], allow_root=config.BRAIN_DIR)
        sel = art.get("selected") or {}
        strat = str(sel.get("strategy") or "")
        if strat not in mr_1h.STRAT_SPECS:
            return
        self.snapshot = snap
        self.artifact = art
        self.snapshot_id = int(snap["id"])
        self.strategy = strat
        self.spec = mr_1h.STRAT_SPECS[strat]
        self.hold_s = float(self.spec.max_hold_h * 3600)
        cfg_sl = float(config.RH_MR_STOP_LOSS_FRAC)
        raw_sl = cfg_sl if cfg_sl > 0.0 else float(sel.get("stop_loss_frac") or 0.0)
        self.stop_loss_frac = raw_sl if (0.0 < raw_sl < 1.0) else None
        self.pending_entries.clear()
        self.pending_exits.clear()
        self.write_startup_status()
        record_event("info", "rh_mr", f"reloaded rh_mr_1h snapshot #{self.snapshot_id} ({strat}, sl={self.stop_loss_frac})")

    def finish(self) -> None:
        pass

    def _record_eval(self, ev: mr_1h.BarEvaluation, open_mints: set[str]) -> None:
        if ev.exits.get(self.strategy) and ev.mint in open_mints:
            self.pending_exits[ev.mint] = ev.sig_end
        sig = ev.entries.get(self.strategy)
        if sig is not None and ev.mint not in open_mints:
            self.pending_entries[ev.mint] = {
                "sig_end": ev.sig_end,
                "expire_s": ev.sig_end + 3660,
                "dist": sig["dist"],
                "rt_est": sig["rt_est"],
                "quote_class": ev.quote_class,
            }

    def on_minute(self, ctx) -> dict:
        conn, m1, m1_epoch = ctx.conn, ctx.m1, float(ctx.m1_epoch)
        opens = ledger.open_positions(conn, BOOK)
        open_by_mint = {p["mint"]: p for p in opens}
        open_mints = set(open_by_mint)
        if not self._attached:
            n_w = self._warmup_from_db(conn, m1_epoch, open_mints)
            log.info("rh_mr: warmed %d minute rows (%dh) for %s (sl=%s)", n_w, WARMUP_HOURS, self.strategy, self.stop_loss_frac)

        self.beat_no += 1
        beat_id = int(conn.execute(
            "INSERT INTO beats (run_id, ts, beat_no, n_slots_active, notes) VALUES (%s,%s,%s,%s,%s) RETURNING id",
            (self.run_id, m1, self.beat_no, 0, json.dumps({"book": BOOK, "strategy": self.strategy})),
        ).fetchone()["id"])

        # 1. Feed this minute's OHLC candles & emit any closed UTC hour signals (strictly causal)
        ts_s = int(ctx.t_start)
        evals: list[mr_1h.BarEvaluation] = []
        for mint, a in ctx.agg.items():
            qc = ctx.quote_class(mint) if hasattr(ctx, "quote_class") else None
            ev = self.hourly.update_minute(
                mint, ts_s,
                open_px=float(a.get("open") or a["close"]),
                high_px=float(a.get("high") or a["close"]),
                low_px=float(a.get("low") or a["close"]),
                close_px=float(a["close"]),
                vol_eth=float(a.get("buy") or 0.0) + float(a.get("sell") or 0.0),
                resq_eth=float(a.get("resq") or 0.0),
                fee_rate=float(a["fee_rate"]) if a.get("fee_rate") is not None else None,
                quote_class=qc,
            )
            if ev is not None:
                evals.append(ev)
        evals.extend(self.hourly.finalize_due(m1_epoch))
        for ev in evals:
            self._record_eval(ev, open_mints)

        # Clean expired pending entries and exits for closed positions
        for m in [m for m, pe in self.pending_entries.items() if ts_s >= pe["expire_s"] or m in open_mints]:
            self.pending_entries.pop(m, None)
        for m in [m for m in list(self.pending_exits) if m not in open_mints]:
            self.pending_exits.pop(m, None)

        if not ctx.trade:
            return {"entered": 0, "exited": 0, "warm": True}

        # 2. Exits: shared EXIT_RULES (hold, stop_loss, take_profit) + hourly MR target exit
        n_exit = 0
        for p in list(opens):
            m = p["mint"]
            held = (m1 - p["opened_at"]).total_seconds()
            hit = next((h for h in (r.check(ctx, p, held, self.hold_s) for r in paper_trading.EXIT_RULES) if h is not None), None)
            why: str | None = None
            sell_px: float | None = None
            if hit is not None:
                why, sell_px = hit
            elif m in self.pending_exits and ts_s >= self.pending_exits[m] + 60 and m in ctx.prices:
                if (p.get("decision_ts") or p["opened_at"]).timestamp() <= self.pending_exits[m]:
                    why, sell_px = "mr_target", ctx.prices[m]
            if hit is None and why is None:
                continue
            px = sell_px or float(p.get("last_mark_price") or p["entry_price"])
            qc = ctx.quote_class(m) if hasattr(ctx, "quote_class") else None
            lbl = ctx.cost_label(m, p.get("program_label"))
            reason = (
                f"stop loss: {px / float(p['entry_price']) - 1:+.0%} (its -{float(p['stop_loss_frac']):.0%} stop)" if why == "stop_loss"
                else f"took profit: {px / float(p['entry_price']) - 1:+.0%} (its ×{float(p['take_profit_x']):g} line)" if why == "take_profit"
                else f"MR target exit ({self.strategy})" if why == "mr_target"
                else f"held {held / 60:.0f} min"
            )
            did = int(conn.execute(
                "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced, reason, detail) "
                "VALUES (%s,%s,%s,%s,%s,'rh_mr_exit',%s,false,%s,%s) RETURNING id",
                (beat_id, self.run_id, m1, m, p["pool"], float(p["cost_sol"]), reason, json.dumps({"book": BOOK, "strategy": self.strategy})),
            ).fetchone()["id"])
            self.broker.sell(
                conn, position=p, decision_id=did, price=sell_px,
                res_quote_sol=ctx.resqs.get(m) or ctx.last_resq(m), mcap_sol=ctx.mcap(m, px),
                program_label=lbl, pool_fee=ctx.fee(m), quote_class=qc, forced_kind=why, ts=m1,
            )
            self.pending_exits.pop(m, None)
            open_mints.discard(m)
            n_exit += 1

        # 3. Entries: first traded 1m bar >= sig_end + 60, respecting toggle, rails, stale guard, and max_positions
        n_enter = 0
        mr_on = mr_1h.is_enabled(conn)
        circuit = rails.load_circuit(conn, self.market.circuit_id)
        halted = rails.book_halted(conn, BOOK)
        stale = ctx.lag_s > config.ENTRY_MAX_LAG_S
        sz_eth = self.size_sol_eq * float(config.RH_ETH_PER_SOL)
        cash = ledger.paper_cash(conn, BOOK)
        if not mr_on:
            self.pending_entries.clear()
        if mr_on and not stale and not circuit.kill_switch and not circuit.entries_paused and not halted:
            for m in sorted(list(self.pending_entries)):
                if self.max_positions > 0 and len(open_mints) >= self.max_positions:
                    break
                pe = self.pending_entries[m]
                if ts_s < pe["sig_end"] + 60 or m not in ctx.agg or m in open_mints:
                    continue
                if cash < sz_eth or sz_eth <= 0.0:
                    continue
                a = ctx.agg[m]
                px = float(a["close"])
                rq = a.get("resq")
                if not (px > 0.0 and rq and float(rq) > 0.0):
                    continue
                qc = pe["quote_class"] if pe["quote_class"] is not None else (ctx.quote_class(m) if hasattr(ctx, "quote_class") else None)
                lbl = ctx.cost_label(m, a.get("program_label") or self.market.program_label)
                fee = ctx.fee(m)
                mcap = ctx.mcap(m, px)
                tp_k = paper_trading.take_profit_x(ctx, self.market, m, px)
                did = int(conn.execute(
                    "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, book_targets, detail) "
                    "VALUES (%s,%s,%s,%s,%s,'rh_mr_enter',%s,%s,false,%s,%s,%s) RETURNING id",
                    (beat_id, self.run_id, m1, m, a.get("pool"), float(pe["dist"]), sz_eth,
                     f"{self.strategy}: dist {pe['dist']*100:.2f}% >= {config.RH_MR_FEE_HURDLE_MULT:g}x RT ({pe['rt_est']*100:.2f}%)",
                     [BOOK],
                     json.dumps({
                         "book": BOOK, "strategy": self.strategy, "hold_s": self.hold_s,
                         "stop_loss_frac": self.stop_loss_frac, "take_profit_x": tp_k,
                         "quote_class": qc, "dist": pe["dist"], "rt_est": pe["rt_est"],
                         "sig_end": pe["sig_end"], "mr_snapshot_id": self.snapshot_id,
                     })),
                ).fetchone()["id"])
                fill = self.broker.buy(
                    conn, decision_id=did, mint=m, pool=a.get("pool"), size_sol=sz_eth, price=px,
                    res_quote_sol=float(rq), mcap_sol=mcap, decimals=18, program_label=lbl,
                    pool_fee=fee, quote_class=qc, ts=m1, hold_s=self.hold_s, strategy=self.strategy,
                )
                self.pending_entries.pop(m, None)
                if not fill.ok:
                    conn.execute("UPDATE decisions SET rail = 'paper_fill', reason = %s WHERE id = %s", (fill.reason, did))
                    continue
                cash -= sz_eth
                open_mints.add(m)
                n_enter += 1

        # 4. Mark positions & wealth
        ledger.mark_positions(conn, BOOK, ctx.prices, {}, m1)
        opens_now = ledger.open_positions(conn, BOOK)
        gross_v = exit_cost = exposure = 0.0
        for p in opens_now:
            px = float(p.get("last_mark_price") or p["entry_price"])
            d = p.get("decimals")
            gross = int(p["qty"]) / 10 ** (18 if d is None else int(d)) * px
            rq = ctx.resqs.get(p["mint"]) or ctx.last_resq(p["mint"])
            qc = ctx.quote_class(p["mint"]) if hasattr(ctx, "quote_class") else None
            gross_v += gross
            exposure += float(p["cost_sol"])
            exit_cost += gross * mr_1h.side_cost_eth(gross, rq or 0.0, px, ctx.fee(p["mint"]), qc) if (rq and rq > 0) else gross
        cash_now = ledger.paper_cash(conn, BOOK)
        wealth = cash_now + gross_v - exit_cost
        rebase = rails.book_rebase_at(conn, BOOK)
        peak_row = conn.execute(
            "SELECT max(wealth) AS pk FROM wealth_marks WHERE book = %s AND (%s::timestamptz IS NULL OR ts > %s)",
            (BOOK, rebase, rebase),
        ).fetchone()
        peak = max(float(peak_row["pk"] or 0.0), wealth)
        conn.execute(
            "INSERT INTO wealth_marks (beat_id, book, ts, sol_free, positions_value, exit_cost, wealth, peak, drawdown, exposure, n_open) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (beat_id, BOOK, m1, cash_now, gross_v - exit_cost, exit_cost, wealth, peak,
             (1.0 - wealth / peak) if peak > 0 else 0.0, exposure, len(opens_now)),
        )
        rails.check_book_drawdown(conn, BOOK, wealth, peak, drawdown=self.market.kill_drawdown(), unit=self.market.unit)
        self.hourly.evict_idle(ts_s - 4 * 86400, open_mints)
        return {"entered": n_enter, "exited": n_exit, "open": len(opens_now), "wealth": wealth}
