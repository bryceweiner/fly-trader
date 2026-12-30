"""Standalone Robinhood Chain 1-hour mean-reversion book (``paper_rh_mr`` + optional ``live_rh_spot`` mirror).

Runs beside ``selector_rh`` and ``fly_rh`` inside ``MinuteEngine`` for ``chain == 'rh'`` using Circuit 6
(``rails.RH_SPOT_CIRCUIT``) and the dedicated RH Spot wallet (``rh/spot_live.py``) so it never contends with
``live_rh`` or Circuit 3.

Paper trading (``paper_rh_mr``) runs whenever ``config.RH_SPOT_ENABLED`` is True and a current ``rh_mr_1h`` snapshot
exists — even while ``deployable=False`` (training wheels on). Live entries on ``live_rh_spot`` are strictly gated by
``mr_1h.can_trade_live(conn)`` inside ``RhSpotLiveMirror``, while exits (``stop_losses``, ``take_profits``,
``mr_target_exits``, and hold-timeout/kill-switch ``exits``) continue to manage any already-open live positions.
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
from . import live_first, live_mirror, paper_trading, rails

log = logging.getLogger(__name__)
BOOK = "paper_rh_mr"
LIVE_BOOK = "live_rh_spot"
WARMUP_HOURS = 72


def _mr_take_profit_x(ctx, mint: str, price: float | None) -> float | None:
    """Deterministic RH MR take-profit line matching ``rh/mr_1h.simulate_trades_1m``:
    ``config.TAKE_PROFIT_X`` gated strictly by ``price <= high_since_grad * (1 - config.TAKE_PROFIT_DIP)``
    (never overridden by memecoin ``ctx.engine.exits``)."""
    if config.TAKE_PROFIT_X <= 0 or not markets.RH.has("take_profit") or price is None or isinstance(price, bool):
        return None
    try:
        px = float(price)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(px) and px > 0.0):
        return None
    high = getattr(ctx, "high", None)
    hi = high(mint) if high is not None else None
    if hi is None or isinstance(hi, bool):
        return None
    try:
        hi_f = float(hi)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(hi_f) and hi_f > 0.0):
        return None
    return float(config.TAKE_PROFIT_X) if px <= hi_f * (1.0 - config.TAKE_PROFIT_DIP) else None


class NoMrModel(RuntimeError):
    """No current ``rh_mr_1h`` snapshot exists."""


def _finite_pos_price(*candidates) -> float:
    """Return the first finite positive float from ``candidates``, else ``0.0``."""
    for raw in candidates:
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and val > 0.0:
            return val
    return 0.0


class RhMrBook:
    name = "rh_mr"
    chain = "rh"
    LIVE = False

    def __init__(self, *, snapshot: dict | None = None, artifact: dict | None = None, live: bool = False):
        if snapshot is None or artifact is None:
            with transaction() as conn:
                snap, is_deployable = mr_1h.latest_for_paper(conn)
            if snap is None:
                raise NoMrModel("no current rh_mr_1h snapshot for current definitions")
            snapshot = snap
            artifact = mr_1h.load_verified_artifact(
                snap["path"], expected_sha256=snap["sha256"], allow_root=config.BRAIN_DIR,
            )
        else:
            note = snapshot.get("note") or {}
            if isinstance(note, str):
                try:
                    note = json.loads(note)
                except Exception:
                    note = {}
            is_deployable = bool(note.get("deployable"))
        sel = artifact.get("selected") or {}
        strat = str(sel.get("strategy") or "")
        if strat not in mr_1h.STRAT_SPECS:
            raise NoMrModel(f"unknown RH MR strategy in snapshot: {strat!r}")
        self.snapshot = snapshot
        self.artifact = artifact
        self.snapshot_id = int(snapshot["id"])
        self.deployable = bool(is_deployable)
        self.live_enabled = bool(live)
        self.LIVE = bool(live)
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
        self._phase: dict | None = None
        with transaction() as conn:
            conn.execute(
                "INSERT INTO runs (run_id, kind, config, brain_snapshot_id, status) VALUES (%s,%s,%s,%s,'running')",
                (self.run_id, "rh_mr",
                 json.dumps({"book": BOOK, "live_book": LIVE_BOOK, "strategy": self.strategy, "chain": self.chain}, default=str),
                 self.snapshot_id),
            )

    def write_startup_status(self) -> None:
        try:
            with transaction() as conn:
                conn.execute(
                    "INSERT INTO ui_settings (key, value) VALUES ('rh_mr_status', %s) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                    (json.dumps({
                        "stage": "trading" if self.deployable else "paper_only",
                        "book": BOOK,
                        "live_book": LIVE_BOOK,
                        "circuit_id": rails.RH_SPOT_CIRCUIT,
                        "deployable": self.deployable,
                        "paper_only": not self.deployable,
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
            open_mints_all = self.open_mints(conn) | {p["mint"] for p in ledger.open_positions(conn, LIVE_BOOK)}
            opens_n = len(open_mints_all)
            snap, is_deployable = mr_1h.latest_for_paper(conn) if config.RH_SPOT_ENABLED else (None, False)
        if snap is None:
            if opens_n == 0:
                self.done = True
            return
        if int(snap["id"]) == self.snapshot_id:
            if bool(is_deployable) != self.deployable:
                self.deployable = bool(is_deployable)
                self.write_startup_status()
                record_event("info", "rh_mr", f"rh_mr_1h snapshot #{self.snapshot_id} deployable={self.deployable}")
            return
        art = mr_1h.load_verified_artifact(snap["path"], expected_sha256=snap["sha256"], allow_root=config.BRAIN_DIR)
        sel = art.get("selected") or {}
        strat = str(sel.get("strategy") or "")
        if strat not in mr_1h.STRAT_SPECS:
            return
        self.snapshot = snap
        self.artifact = art
        self.snapshot_id = int(snap["id"])
        self.deployable = bool(is_deployable)
        self.strategy = strat
        self.spec = mr_1h.STRAT_SPECS[strat]
        self.hold_s = float(self.spec.max_hold_h * 3600)
        cfg_sl = float(config.RH_MR_STOP_LOSS_FRAC)
        raw_sl = cfg_sl if cfg_sl > 0.0 else float(sel.get("stop_loss_frac") or 0.0)
        self.stop_loss_frac = raw_sl if (0.0 < raw_sl < 1.0) else None
        self.pending_entries.clear()
        self.pending_exits = {m: ts for m, ts in self.pending_exits.items() if m in open_mints_all}
        with transaction() as conn:
            conn.execute("UPDATE runs SET brain_snapshot_id = %s WHERE run_id = %s", (self.snapshot_id, self.run_id))
        self.write_startup_status()
        record_event("info", "rh_mr", f"reloaded rh_mr_1h snapshot #{self.snapshot_id} ({strat}, sl={self.stop_loss_frac}, deployable={self.deployable})")

    def finish(self) -> None:
        with transaction() as conn:
            conn.execute("UPDATE runs SET ended_at = now(), status = 'finished' WHERE run_id = %s", (self.run_id,))

    def _record_eval(self, ev: mr_1h.BarEvaluation, open_mints: set[str]) -> None:
        if ev.exits.get(self.strategy) and ev.mint in open_mints:
            self.pending_exits[ev.mint] = ev.sig_end
        sig = ev.entries.get(self.strategy)
        if sig is not None and ev.mint not in open_mints:
            self.pending_entries[ev.mint] = {
                "sig_end": ev.sig_end,
                "expire_s": ev.sig_end + 3600,
                "dist": sig["dist"],
                "rt_est": sig["rt_est"],
                "quote_class": ev.quote_class,
            }

    def on_minute(self, ctx) -> dict:
        """Live-first minute step (CLAUDE.md): when ``self.LIVE`` is True, runs inside ``MinuteEngine.live_phase``
        (updating hourly state, executing live exits & ``submit_entries`` ahead of ``fly_rh.after_minute`` and
        ``paper_phase``) while deferring paper fills/exits/bookkeeping/marks to ``after_minute``. When ``self.LIVE``
        is False (paper-only), immediately delegates to ``after_minute`` in the same call."""
        conn, m1, m1_epoch = ctx.conn, ctx.m1, float(ctx.m1_epoch)
        self._phase = None
        opens = ledger.open_positions(conn, BOOK)
        open_by_mint = {p["mint"]: p for p in opens}
        open_mints = set(open_by_mint)
        live_opens = ledger.open_positions(conn, LIVE_BOOK)
        live_open_mints = {p["mint"] for p in live_opens}
        tracked_open_mints = open_mints | live_open_mints
        if not self._attached:
            n_w = self._warmup_from_db(conn, m1_epoch, tracked_open_mints)
            log.info("rh_mr: warmed %d minute rows (%dh) for %s (sl=%s, deployable=%s)", n_w, WARMUP_HOURS, self.strategy, self.stop_loss_frac, self.deployable)

        self.beat_no += 1
        beat_id = int(conn.execute(
            "INSERT INTO beats (run_id, ts, beat_no, n_slots_active, notes) VALUES (%s,%s,%s,%s,%s) RETURNING id",
            (self.run_id, m1, self.beat_no, 0, json.dumps({"book": BOOK, "strategy": self.strategy, "deployable": self.deployable})),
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
            self._record_eval(ev, tracked_open_mints)

        # Clean expired pending entries and exits for closed positions
        for m in [m for m, pe in self.pending_entries.items() if ts_s >= pe["expire_s"] or m in open_mints]:
            self.pending_entries.pop(m, None)
        for m in [m for m in list(self.pending_exits) if m not in tracked_open_mints]:
            self.pending_exits.pop(m, None)

        if not ctx.trade:
            self._phase = {"m1": m1, "warm": True}
            return {"entered": 0, "exited": 0, "warm": True}

        # 2. Live exits FIRST under nested defer_submits_scope() + savepoint so live swaps are never broadcast
        # from an uncommitted/rolled-back transaction.
        lag_now = ctx.current_lag_s() if hasattr(ctx, "current_lag_s") else ctx.lag_s
        live_target_mints: set[str] = set()
        for lp in live_opens:
            lm = lp["mint"]
            if lm in self.pending_exits and ts_s >= self.pending_exits[lm] + 60 and lm in ctx.prices:
                if (lp.get("decision_ts") or lp["opened_at"]).timestamp() <= self.pending_exits[lm]:
                    live_target_mints.add(lm)

        live_ok_prereq = self.live_enabled and not live_first.signing_refused("rh_spot")
        can_live_now, _why_live, _dep = mr_1h.can_trade_live(conn) if live_ok_prereq else (False, "", None)
        m_live = live_first.mirror_of("rh_spot")
        if live_ok_prereq and (can_live_now or live_opens) and m_live is None:
            m_live = live_first.mirror("rh_spot", self.hold_s)
        elif m_live is not None and self.hold_s:
            m_live.H = float(self.hold_s)

        outer_defer = live_mirror.has_deferred_scope()
        if live_ok_prereq and m_live is not None and live_opens:
            try:
                with live_mirror.defer_submits_scope() as sub_def:
                    with conn.transaction():
                        if lag_now <= config.ENTRY_MAX_LAG_S:
                            m_live.stop_losses(conn, m1=m1, prices=ctx.prices, run_id=self.run_id, beat_id=beat_id)
                            m_live.take_profits(conn, m1=m1, prices=ctx.prices, run_id=self.run_id, beat_id=beat_id)
                        if live_target_mints:
                            m_live.mr_target_exits(conn, m1=m1, targets=live_target_mints, run_id=self.run_id, beat_id=beat_id)
                        m_live.exits(conn, m1=m1, run_id=self.run_id, beat_id=beat_id)
                if not outer_defer:
                    live_mirror.flush_deferred_scope(sub_def)
            except Exception:
                log.exception("rh_spot: live exits failed on %s", m1.isoformat())

        # 3. Plan paper exits (no booking yet) so open_mints & paper cash reflect exits before quoting entries.
        planned_paper_exits: list[tuple[dict, float, str, float | None, float | None, str | None, str | None, float]] = []
        leaving_paper_mints: set[str] = set()
        expected_exit_proceeds = 0.0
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
            px = _finite_pos_price(sell_px, p.get("last_mark_price"), p.get("entry_price"))
            rq_exit = ctx.resqs.get(m) or ctx.last_resq(m)
            qc = ctx.quote_class(m) if hasattr(ctx, "quote_class") else None
            lbl = ctx.cost_label(m, p.get("program_label"))
            d_p = p.get("decimals")
            gross_est = int(p["qty"]) / 10 ** (18 if d_p is None else int(d_p)) * px
            mr_exit_cost = (
                gross_est * mr_1h.side_cost_eth(gross_est, rq_exit, px, ctx.fee(m), qc)
                if (rq_exit and rq_exit > 0 and px > 0)
                else 0.0
            )
            expected_exit_proceeds += self.broker.quote_sell(
                position=p, price=sell_px, res_quote_sol=rq_exit, mcap_sol=ctx.mcap(m, px),
                program_label=lbl, pool_fee=ctx.fee(m), quote_class=qc,
            )
            planned_paper_exits.append((p, held, why, sell_px, rq_exit, qc, lbl, mr_exit_cost))
            leaving_paper_mints.add(m)

        paper_open_after = open_mints - leaving_paper_mints

        # 4. Plan & quote entries AHEAD of paper fills.
        # Live RH Spot entries are decoupled from paper-only book_halted(paper_rh_mr) (live has Circuit 6 rails).
        live_entries: list[dict] = []
        planned_paper_buys: list[tuple[int, str, dict, float, float, float, str | None, str | None, float | None, float | None]] = []
        paper_on = bool(config.RH_SPOT_ENABLED)
        circuit = rails.load_circuit(conn, rails.RH_SPOT_CIRCUIT)
        paper_halted = rails.book_halted(conn, BOOK)
        lag_now = ctx.current_lag_s() if hasattr(ctx, "current_lag_s") else ctx.lag_s
        stale = lag_now > config.ENTRY_MAX_LAG_S
        base_sz_eth = self.size_sol_eq * float(config.RH_ETH_PER_SOL)
        cash = ledger.paper_cash(conn, BOOK) + expected_exit_proceeds
        if not paper_on:
            self.pending_entries.clear()
        paper_can_enter = paper_on and not stale and not circuit.kill_switch and not circuit.entries_paused and not paper_halted
        live_can_enter = bool(live_ok_prereq and m_live is not None and paper_on and not stale and not circuit.kill_switch and not circuit.entries_paused)
        planned_live_open = len(live_open_mints)
        if paper_can_enter or (live_can_enter and can_live_now):
            for m in sorted(list(self.pending_entries)):
                pe = self.pending_entries[m]
                if ts_s < pe["sig_end"] + 60 or m not in ctx.agg:
                    continue
                a = ctx.agg[m]
                px = float(a["close"])
                rq = a.get("resq")
                if not (px > 0.0 and rq and float(rq) > 0.0):
                    continue
                sz_eth = min(base_sz_eth, float(config.MAX_POOL_SHARE) * float(rq))
                if sz_eth < float(config.RH_MIN_POSITION_ETH) or sz_eth <= 0.0:
                    continue
                take_paper = (
                    paper_can_enter
                    and m not in paper_open_after
                    and (self.max_positions <= 0 or len(paper_open_after) < self.max_positions)
                    and cash >= sz_eth
                )
                take_live = (
                    live_can_enter
                    and (take_paper or (can_live_now and m not in live_open_mints and (self.max_positions <= 0 or planned_live_open < self.max_positions)))
                )
                if not (take_paper or take_live):
                    continue
                qc = pe["quote_class"] if pe["quote_class"] is not None else (ctx.quote_class(m) if hasattr(ctx, "quote_class") else None)
                lbl = ctx.cost_label(m, a.get("program_label") or self.market.program_label)
                fee = ctx.fee(m)
                mcap = ctx.mcap(m, px)
                tp_k = _mr_take_profit_x(ctx, m, px)
                q = self.broker.quote_buy(
                    size_sol=sz_eth, price=px, res_quote_sol=float(rq), mcap_sol=mcap,
                    decimals=18, program_label=lbl, pool_fee=fee, quote_class=qc,
                )
                self.pending_entries.pop(m, None)
                if not q.ok:
                    if take_paper:
                        conn.execute(
                            "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, rail, reason, detail) "
                            "VALUES (%s,%s,%s,%s,%s,'rh_mr_enter',%s,%s,false,'paper_fill',%s,%s)",
                            (beat_id, self.run_id, m1, m, a.get("pool"), float(pe["dist"]), sz_eth, q.reason,
                             json.dumps({"book": BOOK, "strategy": self.strategy, "quote_class": qc})),
                        )
                    continue
                ref_price = (sz_eth / (q.token_delta / 1e18)) if (q.token_delta and q.token_delta > 0) else float(q.price)
                live_only = not take_paper
                did = int(conn.execute(
                    "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, book_targets, detail) "
                    "VALUES (%s,%s,%s,%s,%s,'rh_mr_enter',%s,%s,false,%s,%s,%s) RETURNING id",
                    (beat_id, self.run_id, m1, m, a.get("pool"), float(pe["dist"]), sz_eth,
                     f"{self.strategy}: dist {pe['dist']*100:.2f}% >= {config.RH_MR_FEE_HURDLE_MULT:g}x RT ({pe['rt_est']*100:.2f}%)",
                     None if live_only else [BOOK],
                     json.dumps({
                         "book": LIVE_BOOK if live_only else BOOK,
                         **({"live_only": True} if live_only else {}),
                         "strategy": self.strategy, "hold_s": self.hold_s,
                         "stop_loss_frac": self.stop_loss_frac, "take_profit_x": tp_k,
                         "quote_class": qc, "dist": pe["dist"], "rt_est": pe["rt_est"],
                         "sig_end": pe["sig_end"], "mr_snapshot_id": self.snapshot_id,
                         "deployable": self.deployable, "entry_fee_eth": q.fee_sol,
                     })),
                ).fetchone()["id"])
                if take_paper:
                    cash -= sz_eth
                    paper_open_after.add(m)
                    planned_paper_buys.append((did, m, a, sz_eth, px, float(rq), lbl, qc, mcap, fee))
                if take_live:
                    if m not in live_open_mints:
                        planned_live_open += 1
                    live_entries.append({
                        "decision_id": did,
                        "mint": m,
                        "score": float(pe["dist"]),
                        "threshold": float(config.RH_MR_FEE_HURDLE_MULT) * float(pe["rt_est"]),
                        "hold_s": self.hold_s,
                        "strategy": self.strategy,
                        "ref_price": ref_price,
                        "take_profit_x": tp_k,
                        "stop_loss_frac": self.stop_loss_frac,
                        "quote_class": qc,
                        **({"live_only": True} if live_only else {}),
                        "info": {
                            "pool": a.get("pool"),
                            "decimals": 18,
                            "resq": float(rq),
                            "source": (ctx.engine._meta(conn, m) or {}).get("source") if hasattr(ctx, "engine") else None,
                        },
                    })

        # 5. Forward new entries (and keep draining/retrying/marking on active minutes) to live_rh_spot AHEAD of paper fills,
        # wrapped in nested defer_submits_scope() + savepoint so failed/rolled-back transactions never leak live orders.
        live_res: dict | None = None
        if live_ok_prereq and m_live is not None and (live_entries or m_live.failed or m_live.sent or live_opens):
            try:
                with live_mirror.defer_submits_scope() as sub_def:
                    with conn.transaction():
                        live_res = m_live.submit_entries(conn, ctx, run_id=self.run_id, beat_id=beat_id, entries=live_entries)
                if not outer_defer:
                    live_mirror.flush_deferred_scope(sub_def)
            except Exception:
                log.exception("rh_spot: live entry submission failed on %s", m1.isoformat())

        self._phase = {
            "m1": m1,
            "beat_id": beat_id,
            "ts_s": ts_s,
            "planned_paper_exits": planned_paper_exits,
            "planned_paper_buys": planned_paper_buys,
            "open_mints": open_mints,
            "live_open_mints": live_open_mints,
            "m_live": m_live,
            "live_res": live_res,
        }
        if not self.LIVE:
            return self.after_minute(ctx)
        return {"minute": m1.isoformat(), "entered": 0, "exited": 0, "live": live_res, "deployable": self.deployable}

    def after_minute(self, ctx) -> dict:
        """Paper exits/fills, live bookkeeping (dead-bags + Circuit 6 gap), and wealth marks after every chain's live
        phase has committed and flushed (``MinuteEngine.paper_phase``)."""
        conn, m1 = ctx.conn, ctx.m1
        ph = self._phase if (self._phase is not None and self._phase["m1"] == m1) else None
        self._phase = None
        if ph is None:
            return {"entered": 0, "exited": 0, "deployable": self.deployable}
        if ph.get("warm"):
            return {"entered": 0, "exited": 0, "warm": True}

        beat_id = ph["beat_id"]
        ts_s = ph["ts_s"]
        open_mints = ph["open_mints"]
        live_open_mints = ph["live_open_mints"]
        m_live = ph["m_live"]

        # 6. Book paper exits and paper fills AFTER live decisions/submits.
        n_exit = 0
        for p, held, why, sell_px, rq_exit, qc, lbl, mr_exit_cost in ph["planned_paper_exits"]:
            m = p["mint"]
            px = _finite_pos_price(sell_px, p.get("last_mark_price"), p.get("entry_price"))
            entry_px = _finite_pos_price(p.get("entry_price"))
            ret_pct = (px / entry_px - 1.0) if (entry_px > 0.0 and px > 0.0) else 0.0
            reason = (
                f"stop loss: {ret_pct:+.0%} (its -{float(p['stop_loss_frac']):.0%} stop)" if why == "stop_loss"
                else f"took profit: {ret_pct:+.0%} (its ×{float(p['take_profit_x']):g} line)" if why == "take_profit"
                else f"MR target exit ({self.strategy})" if why == "mr_target"
                else f"held {held / 60:.0f} min"
            )
            did = int(conn.execute(
                "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced, reason, detail) "
                "VALUES (%s,%s,%s,%s,%s,'rh_mr_exit',%s,false,%s,%s) RETURNING id",
                (beat_id, self.run_id, m1, m, p["pool"], float(p["cost_sol"]), reason,
                 json.dumps({
                     "book": BOOK, "strategy": self.strategy, "exit_kind": why,
                     "quote_class": qc, "mr_exit_cost": mr_exit_cost,
                 })),
            ).fetchone()["id"])
            self.broker.sell(
                conn, position=p, decision_id=did, price=sell_px,
                res_quote_sol=rq_exit, mcap_sol=ctx.mcap(m, px),
                program_label=lbl, pool_fee=ctx.fee(m), quote_class=qc, forced_kind=why, ts=m1,
            )
            if m not in live_open_mints:
                self.pending_exits.pop(m, None)
            open_mints.discard(m)
            n_exit += 1

        n_enter = 0
        for did, m, a, sz_eth, px, rq_val, lbl, qc, mcap, fee in ph["planned_paper_buys"]:
            fill = self.broker.buy(
                conn, decision_id=did, mint=m, pool=a.get("pool"), size_sol=sz_eth, price=px,
                res_quote_sol=rq_val, mcap_sol=mcap, decimals=18, program_label=lbl,
                pool_fee=fee, quote_class=qc, ts=m1, hold_s=self.hold_s, strategy=self.strategy,
            )
            if not fill.ok:
                conn.execute("UPDATE decisions SET rail = 'paper_fill', reason = %s WHERE id = %s", (fill.reason, did))
                continue
            conn.execute(
                "UPDATE decisions SET detail = COALESCE(detail, '{}'::jsonb) || %s::jsonb WHERE id = %s",
                (json.dumps({"entry_fee_eth": fill.fee_sol, "quote_class": qc}), did),
            )
            open_mints.add(m)
            n_enter += 1

        # Wire live_rh_spot bar-close bookkeeping (dead-bag write-offs + Circuit 6 gap pause) in its own savepoint.
        live_after: dict | None = None
        if m_live is not None:
            try:
                with conn.transaction():
                    live_after = m_live.after(conn, ctx, run_id=self.run_id, beat_id=beat_id)
            except Exception as e:
                log.exception("rh_spot: live bookkeeping failed on %s", m1.isoformat())
                record_event(
                    "error", "rh_spot_live",
                    f"RH Spot live bookkeeping failed: {type(e).__name__}: {str(e)[:160]}",
                    {"minute": m1.isoformat()},
                )
                live_after = {"bookkeeping": f"failed: {type(e).__name__}"}

        # 7. Mark positions & wealth with finite price sanitization + canonical ledger.record_wealth_mark
        ledger.mark_positions(conn, BOOK, ctx.prices, {}, m1)
        opens_now = ledger.open_positions(conn, BOOK)
        gross_v = exit_cost = exposure = 0.0
        for p in opens_now:
            px = _finite_pos_price(p.get("last_mark_price"), p.get("entry_price"))
            d = p.get("decimals")
            gross = int(p["qty"]) / 10 ** (18 if d is None else int(d)) * px
            if not math.isfinite(gross) or gross < 0.0:
                gross = 0.0
            rq = ctx.resqs.get(p["mint"]) or ctx.last_resq(p["mint"])
            qc = ctx.quote_class(p["mint"]) if hasattr(ctx, "quote_class") else None
            gross_v += gross
            cost_v = float(p.get("cost_sol") or 0.0)
            if math.isfinite(cost_v) and cost_v > 0.0:
                exposure += cost_v
            if gross > 0.0:
                rq_f = _finite_pos_price(rq)
                if rq_f > 0.0 and px > 0.0:
                    sc = mr_1h.side_cost_eth(gross, rq_f, px, ctx.fee(p["mint"]), qc)
                    ec = gross * sc if (math.isfinite(sc) and sc >= 0.0) else gross
                else:
                    ec = gross
                exit_cost += min(gross, ec) if math.isfinite(ec) else gross
        cash_now = ledger.paper_cash(conn, BOOK)
        wealth = cash_now + gross_v - exit_cost
        rebase = rails.book_rebase_at(conn, BOOK)
        peak_row = conn.execute(
            "SELECT max(wealth) AS pk FROM wealth_marks WHERE book = %s AND (%s::timestamptz IS NULL OR ts > %s)",
            (BOOK, rebase, rebase),
        ).fetchone()
        pk_raw = float(peak_row["pk"] or 0.0) if peak_row else 0.0
        pk_val = pk_raw if math.isfinite(pk_raw) else 0.0
        peak = max(pk_val, wealth) if math.isfinite(wealth) else pk_val
        drawdown = (1.0 - wealth / peak) if (math.isfinite(wealth) and peak > 0.0) else 0.0
        ledger.record_wealth_mark(
            conn,
            beat_id=beat_id,
            book=BOOK,
            ts=m1,
            sol_free=cash_now,
            positions_value=gross_v - exit_cost,
            exit_cost=exit_cost,
            wealth=wealth,
            peak=peak,
            drawdown=drawdown,
            exposure=exposure,
            n_open=len(opens_now),
        )
        rails.check_book_drawdown(conn, BOOK, wealth, peak, drawdown=float(config.RH_SPOT_KILL_SWITCH_DRAWDOWN), unit=self.market.unit)
        keep_mints = open_mints | {p["mint"] for p in ledger.open_positions(conn, LIVE_BOOK)}
        self.hourly.evict_idle(ts_s - 4 * 86400, keep_mints)
        res = {"entered": n_enter, "exited": n_exit, "open": len(opens_now), "wealth": wealth, "deployable": self.deployable}
        if ph.get("live_res") is not None:
            res["live"] = ph["live_res"]
        if live_after is not None:
            res["live_after"] = live_after
        return res
