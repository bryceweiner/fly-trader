"""Isolated Hyperliquid v2.0 execution worker (``hl_engine``) tying Stages 0–6 together.

Runs inside its own supervisor thread (zero latency impact on live memecoin trading):
  - Stage 0: Dynamic ``/info`` metadata/fee/OI/depth sync + ``scheduleCancel`` probe + async HL/CEX WS multiplexer
  - Stage 1: Daily Parquet recorder + rolling 1m ``hl_bars`` summary + causal cross-sectional features
  - Stage 2: Loaded deployable ``HLV2AlphaModel`` (strictly fail-closed when none passes CPCV/PBO/DSR/SPA/2x!)
  - Stage 3: Corrected ``E[V_make]`` vs ``E[V_take]`` edge gate + QuotaTracker + stress/macro gates
  - Stage 4: Independent risk veto (Ledoit-Wolf + stress-tail fractional Kelly, CVaR99, beta/liq caps, no martingale)
  - Stage 5: WAL ``cloid`` router (``shadow_hl_v2`` default; ``live_hl_v2`` default-deny behind ``HL_LIVE_ENABLED``)
  - Stage 6: Markouts (+1s..+1h), IS, CUSUM/Page-Hinkley/e-value drift, tiered kill-switch & account reconciler
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .. import config
from ..agent import rails
from ..db.apilog import record_event
from ..db.connection import connect, transaction
from ..logging_setup import setup
from . import HL_VERSION, LIVE_BOOK, SHADOW_BOOK
from .alpha import HLV2AlphaModel, bar_minutes_from_rule, compute_signal_panels, load_latest_model, prepare_matrices
from .edge import evaluate_edge
from .ensemble import HLV3EnsembleModel, load_latest_ensemble
from .monitor import TieredKillSwitch, persist_drift_event, record_markout_fill, update_due_markouts
from .reconciler import reconcile_live_account
from .recorder import DailyParquetRecorder, load_live_4h_panel, resample_asset_frame
from .risk import blended_covariance, check_order_risk, fractional_kelly_weights
from .router import LocalCancelWatchdog, OrderIntent, OrderRouter
from .venue import QuotaTracker, VenueState, format_price, format_size, persist_universe, sync_venue_state
from .ws_feed import HLWebSocketFeed

log = logging.getLogger(__name__)
HL_ENGINE_LOCK_KEY = 0x686C5F76325F7275  # "hl_v2_ru"
STATUS_KEY = "hl_v2_status"
STEP_S = 5.0
BAR_FLUSH_S = 60.0
UNIVERSE_REFRESH_S = 300.0
RECONCILE_INTERVAL_S = 60.0
MODEL_RELOAD_S = 300.0
WS_STARTUP_GRACE_S = 60.0
WS_DEGRADE_ESCALATE_S = 120.0


class HyperliquidV2Engine:
    """Single unified Hyperliquid v2.0 portfolio engine (shadow-live by default; live default-deny)."""

    def __init__(self, *, book: str | None = None, capital_usd: float | None = None):
        self.live_mode = bool(config.HL_LIVE_ENABLED and config.HL_WALLET_ADDRESS and config.HL_PRIVATE_KEY)
        self.book = book or (LIVE_BOOK if self.live_mode else SHADOW_BOOK)
        self.cap = float(capital_usd if capital_usd is not None else config.HL_CAPITAL_USD)
        self.run_id = f"hlv2-{int(time.time())}"
        self.quota = QuotaTracker()
        self.router = OrderRouter(book=self.book, quota=self.quota)
        self.watchdog = LocalCancelWatchdog(self.router, max_stall_s=20.0, live_broadcast=self.live_mode)
        self.kill = TieredKillSwitch()
        self.recorder = DailyParquetRecorder()
        self.model_id: int | None = None
        self.model: HLV2AlphaModel | HLV3EnsembleModel | None = None
        self.state: VenueState | None = None
        self.ws: HLWebSocketFeed | None = None
        self.cash = self.cap
        self.realized = 0.0
        self.fees = 0.0
        self.funding = 0.0
        self.day_start_eq = self.cap
        self.last_day = datetime.now(timezone.utc).date()
        self.open_pos: dict[str, dict] = {}
        self._seq = 0
        self._last_hour_settled: int | None = None
        self._last_bar_flush = 0.0
        self._last_uni = 0.0
        self._last_recon = 0.0
        self._last_model = 0.0
        self._last_sc_hb = 0.0
        self._ws_started_at = 0.0
        self._ws_ever_connected = False
        self._ws_degraded_since: float | None = None
        self._ws_hold_logged = False
        self._last_rail_reset_ts: datetime | None = None
        self._bar_vol: dict[str, float] = {}
        self._bar_buy_vol: dict[str, float] = {}
        self._bar_sell_vol: dict[str, float] = {}
        self._bar_trades: dict[str, int] = {}
        self._last_4h_key: int | None = None

    def restore(self, conn) -> None:
        reset_ts = rails.kill_rebase_at(conn, rails.HYPERLIQUID_CIRCUIT)
        self._last_rail_reset_ts = reset_ts
        eq = conn.execute(
            "SELECT ts, cash_usd, realized_usd, fee_usd, funding_usd, kill_tier FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 1",
            (self.book,),
        ).fetchone()
        if eq:
            self.cash = float(eq["cash_usd"])
            self.realized = float(eq["realized_usd"] or 0.0)
            self.fees = float(eq["fee_usd"] or 0.0)
            self.funding = float(eq["funding_usd"] or 0.0)
            eq_ts = eq.get("ts")
            if reset_ts is not None and eq_ts is not None and eq_ts <= reset_ts:
                self.kill.reset()
                log.info("hl_engine skipped stale pre-reset kill_tier=%s (reset at %s)", eq["kill_tier"], reset_ts)
            else:
                self.kill.tier = int(eq["kill_tier"] or 0)
        rows = conn.execute(
            "SELECT * FROM hl_positions WHERE book = %s AND status = 'open' ORDER BY opened_at DESC, id DESC",
            (self.book,),
        ).fetchall()
        self.open_pos = {}
        for r in rows:
            a = r["asset"].upper()
            if a in self.open_pos:
                continue
            self.open_pos[a] = dict(r)
        # Reconcile pending WAL intents on startup before ever sending new orders
        if self.live_mode:
            self.router.reconcile_pending_intents()

    def reload_model(self) -> None:
        # Paper shadow book loads latest trained model so shadow parity can run over unverified gates;
        # live real-money execution ALWAYS requires deployable=True (unrelaxed promotion gates).
        req_dep = bool(self.live_mode)
        found = load_latest_ensemble(require_deployable=req_dep)
        if found is None:
            found = load_latest_model(require_deployable=req_dep)
        if found is None:
            self.model_id, self.model = None, None
        elif found[0] != self.model_id:
            self.model_id, self.model = found
            log.info(
                "hl_engine loaded %s model #%d (%s, %d assets, deployable=%s)",
                "deployable" if req_dep else "shadow",
                self.model_id, type(self.model).__name__, len(self.model.assets),
                bool(getattr(self.model, "deployable", False)),
            )

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _on_trade(self, t) -> None:
        if t.venue == "hyperliquid":
            usd = float(t.usd)
            self._bar_vol[t.asset] = self._bar_vol.get(t.asset, 0.0) + usd
            if t.is_buy:
                self._bar_buy_vol[t.asset] = self._bar_buy_vol.get(t.asset, 0.0) + usd
            else:
                self._bar_sell_vol[t.asset] = self._bar_sell_vol.get(t.asset, 0.0) + usd
            self._bar_trades[t.asset] = self._bar_trades.get(t.asset, 0) + 1
        self.recorder.record("trades", {
            "asset": t.asset, "venue": t.venue, "px": t.px, "sz": t.sz, "usd": t.usd,
            "is_buy": t.is_buy, "is_liq": t.is_liq, "ex_ts_ms": t.ex_ts_ms, "recv_ts_ms": t.recv_ts_ms,
        }, t.recv_ts_ms / 1000.0)

    def _sync_and_start_ws(self) -> None:
        self.state = sync_venue_state(fetch_l2=True)
        assets = self.state.eligible_assets or ["BTC", "ETH", "SOL"]
        with transaction() as conn:
            persist_universe(conn, self.state)
        if self.ws is None:
            self.ws = HLWebSocketFeed(
                assets,
                on_trade=self._on_trade,
                on_gap=lambda a, why: log.warning("hl_ws gap %s: %s", a, why),
            )
            self.ws.start()
            self._ws_started_at = time.monotonic()
            self._ws_ever_connected = False
            self._ws_degraded_since = None
        self._last_uni = time.monotonic()

    def _ws_degraded_sustained(self, ws_ok: bool, ws_why: str, mono_now: float) -> bool:
        """Return True only when WS stays unhealthy past startup grace and ``WS_DEGRADE_ESCALATE_S``.

        Momentary disconnects and initial handshake latency hold new entries dynamically via ``ws_ok`` without
        permanently latching ``kill_tier = 2``.
        """
        if ws_ok:
            if self._ws_hold_logged:
                log.info("hl_engine WS recovered; clearing transient entry hold")
                self._ws_hold_logged = False
            self._ws_ever_connected = True
            self._ws_degraded_since = None
            return False
        if not self._ws_ever_connected and (mono_now - self._ws_started_at) < WS_STARTUP_GRACE_S:
            return False
        if self._ws_degraded_since is None:
            self._ws_degraded_since = mono_now
            if not self._ws_hold_logged:
                log.warning("hl_engine WS unhealthy (%s); holding new entries dynamically", ws_why)
                self._ws_hold_logged = True
            return False
        return (mono_now - self._ws_degraded_since) >= WS_DEGRADE_ESCALATE_S

    def _flush_bars(self, now: datetime) -> dict[str, float]:
        """Write 1m summary rows to ``hl_bars`` and Parquet; return current mid prices map."""
        mids: dict[str, float] = {}
        if self.ws is None or self.state is None:
            return mids
        now_ms = now.timestamp() * 1000.0
        m_dt = now.replace(second=0, microsecond=0)
        with transaction() as conn:
            for a, st in self.ws.states.items():
                m = st.metrics(sar_notional_usd=max(1000.0, self.cap * 0.25))
                mid = m["mid"]
                if not math.isfinite(mid) or mid <= 0:
                    continue
                mids[a] = mid
                cex_mid, cex_lag, _n = st.cex_median_mid(now_ms, stale_ms=config.HL_STALE_MS)
                bar_vol = float(self._bar_vol.pop(a, 0.0))
                bar_buy = float(self._bar_buy_vol.pop(a, 0.0))
                bar_sell = float(self._bar_sell_vol.pop(a, 0.0))
                bar_nt = int(self._bar_trades.pop(a, 0))
                bar_row = {
                    "asset": a, "ts": m_dt.isoformat(), "mid": mid, "bid": m["bid"], "ask": m["ask"],
                    "micro_px": m["micro_px"], "vol_usd": bar_vol, "buy_vol_usd": bar_buy, "sell_vol_usd": bar_sell,
                    "n_trades": bar_nt,
                    "funding_1h": st.funding_1h, "premium_bps": st.premium_bps,
                    "open_interest": st.open_interest, "cex_mid": cex_mid, "cex_lag_ms": cex_lag,
                    "hl_lag_ms": st.hl_lag_ms, "spread_bps": m["spread_bps"], "sar_bps": m["sar_bps"],
                }
                self.recorder.record("bars", bar_row, m_dt.timestamp())
                conn.execute(
                    """INSERT INTO hl_bars (
                        asset, ts, open, high, low, close, vol_usd, buy_vol_usd, sell_vol_usd, n_trades,
                        bid, ask, micro_px, funding_1h, premium_bps, open_interest, cex_mid, cex_lag_ms,
                        hl_lag_ms, ofi_l5, sar_bps, spread_bps, source
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'hl_ws+cex')
                    ON CONFLICT (asset, ts) DO UPDATE SET
                        close = EXCLUDED.close, high = GREATEST(hl_bars.high, EXCLUDED.high),
                        low = LEAST(hl_bars.low, EXCLUDED.low),
                        vol_usd = hl_bars.vol_usd + EXCLUDED.vol_usd,
                        buy_vol_usd = hl_bars.buy_vol_usd + EXCLUDED.buy_vol_usd,
                        sell_vol_usd = hl_bars.sell_vol_usd + EXCLUDED.sell_vol_usd,
                        n_trades = hl_bars.n_trades + EXCLUDED.n_trades,
                        bid = EXCLUDED.bid, ask = EXCLUDED.ask,
                        micro_px = EXCLUDED.micro_px, funding_1h = EXCLUDED.funding_1h,
                        premium_bps = EXCLUDED.premium_bps, open_interest = EXCLUDED.open_interest,
                        cex_mid = EXCLUDED.cex_mid, cex_lag_ms = EXCLUDED.cex_lag_ms,
                        hl_lag_ms = EXCLUDED.hl_lag_ms, sar_bps = EXCLUDED.sar_bps, spread_bps = EXCLUDED.spread_bps""",
                    (
                        a, m_dt, mid, mid, mid, mid, bar_vol, bar_buy, bar_sell, bar_nt,
                        m["bid"], m["ask"], m["micro_px"],
                        st.funding_1h if math.isfinite(st.funding_1h) else None,
                        st.premium_bps if math.isfinite(st.premium_bps) else None,
                        st.open_interest if math.isfinite(st.open_interest) else None,
                        cex_mid if math.isfinite(cex_mid) else None,
                        cex_lag if math.isfinite(cex_lag) else None,
                        st.hl_lag_ms if math.isfinite(st.hl_lag_ms) else None,
                        m["book_imb_l5"],
                        m["sar_bps"] if math.isfinite(m["sar_bps"]) else None,
                        m["spread_bps"] if math.isfinite(m["spread_bps"]) else None,
                    ),
                )
            # Prune old hl_bars rows beyond retention window
            conn.execute("DELETE FROM hl_bars WHERE ts < now() - make_interval(days => %s)", (int(config.HL_BARS_KEEP_DAYS),))
        self.recorder.flush()
        return mids

    def _settle_hourly_funding(self, conn, now: datetime, mids: dict[str, float]) -> None:
        hr_key = int(now.timestamp()) // 3600
        if self._last_hour_settled == hr_key:
            return
        self._last_hour_settled = hr_key
        if self.ws is None:
            return
        for a, pos in list(self.open_pos.items()):
            st = self.ws.states.get(a)
            mid = mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            fr = st.funding_1h if (st and math.isfinite(st.funding_1h)) else 0.0
            fc = -int(pos["side"]) * float(pos["qty"]) * mid * fr
            self.funding += fc
            self.cash += fc
            new_f = float(pos.get("funding_usd") or 0.0) + fc
            pos["funding_usd"] = new_f
            conn.execute("UPDATE hl_positions SET funding_usd = %s, mark_px = %s WHERE id = %s", (new_f, mid, pos["id"]))

    def _portfolio_step(self, now: datetime, mids: dict[str, float]) -> None:
        assert self.state is not None and self.ws is not None
        now_ms = now.timestamp() * 1000.0
        ws_ok, ws_why = self.ws.healthy(now_ms)
        ws_latched = self._ws_degraded_sustained(ws_ok, ws_why, time.monotonic())
        with transaction() as conn:
            cur_reset = rails.kill_rebase_at(conn, rails.HYPERLIQUID_CIRCUIT)
        if cur_reset is not None and (self._last_rail_reset_ts is None or cur_reset > self._last_rail_reset_ts):
            self._last_rail_reset_ts = cur_reset
            if self.kill.tier > 0:
                log.info("hl_engine observed circuit 5 reset (%s); resetting in-memory kill switch", cur_reset)
                self.kill.reset()
        if now.date() != self.last_day:
            cur_eq = self._equity(mids)
            day_ret = (cur_eq - self.day_start_eq) / max(self.day_start_eq, 1.0)
            events = self.kill.evaluate(daily_ret=day_ret, daily_loss_pct=day_ret, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT, ws_degraded=ws_latched)
            with transaction() as conn:
                for det, tier, met, thr, msg in events:
                    persist_drift_event(conn, self.book, det, tier, met, thr, msg)
            self.day_start_eq = cur_eq
            self.last_day = now.date()

        cur_eq = self._equity(mids)
        daily_loss_pct = (cur_eq - self.day_start_eq) / max(self.day_start_eq, 1.0)
        events = self.kill.evaluate(daily_loss_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT, ws_degraded=ws_latched)
        with transaction() as conn:
            for det, tier, met, thr, msg in events:
                persist_drift_event(conn, self.book, det, tier, met, thr, msg)
            self._settle_hourly_funding(conn, now, mids)
            update_due_markouts(conn, self.book, mids, now)
            hl_rail = rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT)
            paused = bool(hl_rail.entries_paused or hl_rail.kill_switch)

        # Tier 3 hard kill -> cancel all + reduceOnly flatten
        if self.kill.tier >= 3:
            self.flatten_all(mids, reason=self.kill.reason)
            self._snapshot_equity(now, mids)
            return

        # Close positions past due_at or stop/TP
        for a, pos in list(self.open_pos.items()):
            mid = mids.get(a)
            if not mid:
                continue
            side = int(pos["side"])
            stop_px = pos.get("stop_px")
            tp_px = pos.get("tp_px")
            due_at = pos.get("due_at")
            hit_stop = stop_px is not None and ((side > 0 and mid <= float(stop_px)) or (side < 0 and mid >= float(stop_px)))
            hit_tp = tp_px is not None and ((side > 0 and mid >= float(tp_px)) or (side < 0 and mid <= float(tp_px)))
            hit_due = due_at is not None and now >= due_at
            if hit_stop or hit_tp or hit_due:
                why = "stop" if hit_stop else "tp" if hit_tp else "max_hold"
                self._close_position(a, mid, now, reason=why)

        # Evaluate new entries strictly when deployable model exists, WS healthy, not paused, kill tier < 2
        if self.model is not None and ws_ok and not paused and self.kill.tier < 2:
            self._evaluate_alpha_step(now, mids, daily_loss_pct)

        self._snapshot_equity(now, mids)

    def _evaluate_alpha_step(self, now: datetime, mids: dict[str, float], daily_loss_pct: float) -> None:
        assert self.model is not None and self.state is not None and self.ws is not None
        if isinstance(self.model, HLV3EnsembleModel):
            self._evaluate_ensemble_step(now, mids, daily_loss_pct)
            return
        resample_rule = str(self.model.params.get("resample_rule", "15min"))
        bar_minutes = bar_minutes_from_rule(resample_rule)
        pca_window = int(self.model.params.get("pca_window", 96))
        rev_window = int(self.model.params.get("rev_window", 8))
        horizon_hours = float(self.model.horizon_bars * bar_minutes) / 60.0
        lookback_days = max(3, int(math.ceil((pca_window * 2 + rev_window * 4 + 48) * bar_minutes / 1440.0)))
        with transaction() as conn:
            rows = conn.execute(
                "SELECT asset, ts, open, high, low, close, vol_usd, funding_1h, premium_bps "
                "FROM hl_bars WHERE ts >= now() - make_interval(days => %s) ORDER BY ts ASC",
                (lookback_days,),
            ).fetchall()
        if len(rows) < 60:
            return
        raw_df = pd.DataFrame([dict(r) for r in rows])
        raw_df["ts"] = pd.to_datetime(raw_df["ts"], utc=True)
        panel = pd.concat(
            [resample_asset_frame(grp, str(a), resample_rule=resample_rule) for a, grp in raw_df.groupby("asset")],
            ignore_index=True,
        )
        try:
            mats = prepare_matrices(panel)
            if len(mats["close"]) < max(pca_window + 8, 60):
                return
            sig_p = compute_signal_panels(
                mats,
                pca_window=pca_window,
                rev_window=rev_window,
                bar_minutes=bar_minutes,
            )
        except Exception as e:
            log.debug("hl alpha feature step skipped: %s", e)
            return
        assets = [a for a in self.model.assets if a in mats["close"].columns and a in mids and a in self.state.assets]
        if len(assets) < 3:
            return
        sig_row = np.column_stack([sig_p[nm][assets].iloc[-1].to_numpy(dtype=np.float64) for nm in self.model.signal_names])
        mu_bps, side_arr, _p_meta = self.model.predict_asset_scores(sig_row)
        # Match _build_target_weights cross-sectional demeaning so partial asset availability never injects drift
        mu_bps = mu_bps - float(np.mean(mu_bps))
        rets_mat = mats["close"][assets].pct_change().dropna().tail(max(48, pca_window)).to_numpy(dtype=np.float64)
        cov = blended_covariance(rets_mat)
        # Convert mu_bps -> per-bar decimal return for fractional Kelly sizing
        w_kelly = fractional_kelly_weights(
            (mu_bps * 1e-4) * np.abs(side_arr), cov,
            kelly_frac=config.HL_KELLY_FRAC, max_asset_frac=config.HL_MAX_ASSET_FRAC,
            max_gross_lev=config.HL_MAX_GROSS_LEV, max_abs_beta=config.HL_MAX_ABS_BETA,
            cvar_99_limit=config.HL_CVAR_99_LIMIT,
        )
        now_ms = now.timestamp() * 1000.0
        bars_per_day = max(1.0, 1440.0 / float(bar_minutes))
        for i, a in enumerate(assets):
            if a in self.open_pos:
                continue
            wt = float(w_kelly[i])
            if abs(wt) < 0.02:
                continue
            spec = self.state.assets[a]
            st = self.ws.states[a]
            m = st.metrics(sar_notional_usd=max(1000.0, abs(wt) * self.cap))
            mid = mids[a]
            cex_mid, _lag, n_cex = st.cex_median_mid(now_ms, stale_ms=config.HL_STALE_MS)
            div_bps = ((mid - cex_mid) / cex_mid * 1e4) if (n_cex > 0 and math.isfinite(cex_mid) and cex_mid > 0) else 0.0
            fund_carry = (st.funding_1h if math.isfinite(st.funding_1h) else 0.0) * horizon_hours * 1e4
            sigma_bps = float(math.sqrt(max(cov[i, i], 1e-6)) * 1e4)
            q_usd = abs(wt) * self.cap
            ed = evaluate_edge(
                mu_price_bps=float(mu_bps[i]), funding_carry_bps=fund_carry, sigma_bps=sigma_bps,
                q_usd=q_usd, bar_vol_usd=max(spec.day_ntl_vlm / bars_per_day, 10_000.0),
                half_spread_bps=0.5 * m["spread_bps"],
                fee_maker=self.state.account.maker_fee, fee_taker=self.state.account.taker_fee,
                sar_bps=m["sar_bps"], max_sar_bps=config.HL_MAX_SAR_BPS, spread_bps=m["spread_bps"],
                cex_oracle_div_bps=div_bps, quota=self.quota, ts_s=now.timestamp(),
                macro_windows=config.HL_MACRO_BLACKOUT_UTC,
            )
            if ed.mode == "skip" or ed.side == 0:
                continue
            rv = check_order_risk(
                asset=a, target_weight=wt, cur_signed_qty=0.0, entry_px=mid, mark_px=mid,
                liq_px=None, sigma_jump=max(sigma_bps * 1e-4, 0.01),
                daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                kill_tier=self.kill.tier, max_asset_frac=config.HL_MAX_ASSET_FRAC,
            )
            if not rv.allowed or abs(rv.clipped_weight) < 0.02:
                continue
            qty = format_size(abs(rv.clipped_weight) * self.cap / mid, spec.sz_decimals)
            lim_px = format_price(m["bid"] if ed.side > 0 else m["ask"], spec.sz_decimals, rounding="down" if ed.side > 0 else "up")
            if ed.mode == "Ioc":
                lim_px = format_price(mid * (1.0015 if ed.side > 0 else 0.9985), spec.sz_decimals, rounding="up" if ed.side > 0 else "down")
            intent = OrderIntent(
                book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                sz_decimals=spec.sz_decimals, side=ed.side, qty=qty, limit_px=lim_px,
                tif=ed.mode, reduce_only=False, strategy="hl_v2_combo",
                signal_ts_ms=int(now_ms), expected_cost_bps=abs(mu_bps[i]) - (ed.e_make_bps if ed.mode == "Alo" else ed.e_take_bps),
                expected_edge_bps=ed.e_make_bps if ed.mode == "Alo" else ed.e_take_bps,
                seq=self._next_seq(),
            )
            res = self.router.submit(
                intent, best_bid=m["bid"], best_ask=m["ask"],
                maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                live_broadcast=self.live_mode,
            )
            if res.get("state") == "filled":
                f_px = float(res.get("avg_fill_px") or lim_px)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                stop_dist = max(0.015, 2.5 * sigma_bps * 1e-4)
                stop_px = f_px * (1.0 - stop_dist if ed.side > 0 else 1.0 + stop_dist)
                tp_px = f_px * (1.0 + stop_dist * 1.6 if ed.side > 0 else 1.0 - stop_dist * 1.6)
                due_at = now + timedelta(minutes=self.model.horizon_bars * bar_minutes)
                self.fees += f_fee
                self.cash -= f_fee
                with transaction() as conn:
                    pid = conn.execute(
                        """INSERT INTO hl_positions (
                            book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                            fee_usd, funding_usd, status, strategy, entry_cloid, opened_at, due_at
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,'open','hl_v2_combo',%s,%s,%s) RETURNING id""",
                        (self.book, a, ed.side, f_qty, f_qty * f_px, f_px, f_px, stop_px, tp_px, f_fee, res["cloid"], now, due_at),
                    ).fetchone()["id"]
                    record_markout_fill(
                        conn, cloid=res["cloid"], book=self.book, asset=a, side=ed.side,
                        qty=f_qty, fill_px=f_px, decision_mid=mid, fee_usd=f_fee,
                        modeled_cost_bps=intent.expected_cost_bps, strategy="hl_v2_combo", fill_ts=now,
                    )
                self.open_pos[a] = {
                    "id": int(pid), "asset": a, "side": ed.side, "qty": f_qty, "notional_usd": f_qty * f_px,
                    "entry_px": f_px, "mark_px": f_px, "stop_px": stop_px, "tp_px": tp_px,
                    "fee_usd": f_fee, "funding_usd": 0.0, "entry_cloid": res["cloid"], "due_at": due_at,
                }

    def _evaluate_ensemble_step(self, now: datetime, mids: dict[str, float], daily_loss_pct: float) -> None:
        """Rebalance ``adapt_full3s_2x`` on completed 4h bar boundaries with 6% deadband & Stages 3-5 gates."""
        assert isinstance(self.model, HLV3EnsembleModel) and self.state is not None and self.ws is not None
        key_4h = int(now.timestamp()) // 14_400
        if self._last_4h_key == key_4h:
            return
        self._last_4h_key = key_4h
        with transaction() as conn:
            panel = load_live_4h_panel(conn, self.model.assets, lookback_days=210)
        if panel.empty:
            return
        eq = max(self._equity(mids), 1.0)
        prev_w = {
            a: int(pos["side"]) * float(pos["qty"]) * (mids.get(a) or float(pos["entry_px"])) / eq
            for a, pos in self.open_pos.items()
        }
        try:
            target_w, sig_72h = self.model.predict_target_weights(panel, prev_w=prev_w)
        except Exception as e:
            log.warning("hl_engine ensemble step skipped: %s", e)
            return
        now_ms = now.timestamp() * 1000.0
        exp_bps = max(35.0, float(self.model.metrics.get("dev_mean_bps") or 40.0))
        # 1. Always close flipped/zero targets first (reduceOnly, never gated by stress blackout!)
        for a, pos in list(self.open_pos.items()):
            mid = mids.get(a)
            if not mid:
                continue
            tw = float(target_w.get(a, 0.0))
            cur_side = int(pos["side"])
            if abs(tw) < 1e-4 or (tw > 0 and cur_side < 0) or (tw < 0 and cur_side > 0):
                self._close_position(a, mid, now, reason="ensemble_exit")
        # 2. Enter / resize active targets respecting deadband, Stage 3 edge, Stage 4 risk, Stage 5 WAL router
        for a, tw in target_w.items():
            if abs(tw) < 1e-4 or a not in mids or a not in self.state.assets:
                continue
            mid = mids[a]
            spec = self.state.assets[a]
            st = self.ws.states.get(a)
            if st is None:
                continue
            pos = self.open_pos.get(a)
            cur_w = prev_w.get(a, 0.0) if pos else 0.0
            dw = float(tw) - cur_w
            if abs(dw) < self.model.deadband:
                continue
            side = 1 if dw > 0 else -1
            is_trim = bool(pos and side == -int(pos["side"]))
            if is_trim and pos is not None:
                trim_qty = format_size(min(float(pos["qty"]), abs(dw) * eq / mid), spec.sz_decimals)
                if trim_qty <= 0 or trim_qty * mid < 10.0:
                    continue
                lim_px = format_price(mid * (1.002 if side > 0 else 0.998), spec.sz_decimals, rounding="up" if side > 0 else "down")
                intent = OrderIntent(
                    book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                    sz_decimals=spec.sz_decimals, side=side, qty=trim_qty, limit_px=lim_px,
                    tif="Ioc", reduce_only=True, strategy="ensemble_trim",
                    signal_ts_ms=int(now_ms), seq=self._next_seq(),
                )
                res = self.router.submit(
                    intent, best_bid=mid, best_ask=mid,
                    maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                    live_broadcast=self.live_mode,
                )
                if res.get("state") == "filled":
                    ex_px = float(res.get("avg_fill_px") or mid)
                    f_qty = float(res.get("filled_qty") or trim_qty)
                    ex_fee = float(res.get("fee_usd") or 0.0)
                    gross = int(pos["side"]) * f_qty * (ex_px - float(pos["entry_px"]))
                    rem_qty = max(0.0, float(pos["qty"]) - f_qty)
                    self.realized += gross
                    self.fees += ex_fee
                    self.cash += gross - ex_fee
                    pos["qty"] = rem_qty
                    pos["notional_usd"] = rem_qty * ex_px
                    pos["fee_usd"] = float(pos.get("fee_usd") or 0.0) + ex_fee
                    if rem_qty <= 1e-12 or rem_qty * ex_px < 10.0:
                        with transaction() as conn:
                            conn.execute(
                                "UPDATE hl_positions SET status='closed', qty=0, exit_px=%s, mark_px=%s, fee_usd=%s, "
                                "realized_usd=%s, exit_reason='ensemble_trim_close', exit_cloid=%s, closed_at=%s WHERE id=%s",
                                (ex_px, ex_px, pos["fee_usd"], gross + float(pos.get("funding_usd") or 0.0) - pos["fee_usd"], res["cloid"], now, pos["id"]),
                            )
                            record_markout_fill(
                                conn, cloid=res["cloid"], book=self.book, asset=a, side=side,
                                qty=f_qty, fill_px=ex_px, decision_mid=mid, fee_usd=ex_fee,
                                modeled_cost_bps=self.state.account.taker_fee * 1e4, strategy="ensemble_trim_close", fill_ts=now,
                            )
                        del self.open_pos[a]
                    else:
                        with transaction() as conn:
                            conn.execute(
                                "UPDATE hl_positions SET qty=%s, notional_usd=%s, mark_px=%s, fee_usd=%s WHERE id=%s",
                                (rem_qty, rem_qty * ex_px, ex_px, pos["fee_usd"], pos["id"]),
                            )
                            record_markout_fill(
                                conn, cloid=res["cloid"], book=self.book, asset=a, side=side,
                                qty=f_qty, fill_px=ex_px, decision_mid=mid, fee_usd=ex_fee,
                                modeled_cost_bps=self.state.account.taker_fee * 1e4, strategy="ensemble_trim", fill_ts=now,
                            )
                continue
            m = st.metrics(sar_notional_usd=max(1000.0, abs(dw) * eq))
            cex_mid, _lag, n_cex = st.cex_median_mid(now_ms, stale_ms=config.HL_STALE_MS)
            div_bps = ((mid - cex_mid) / cex_mid * 1e4) if (n_cex > 0 and math.isfinite(cex_mid) and cex_mid > 0) else 0.0
            fund_carry = (st.funding_1h if math.isfinite(st.funding_1h) else 0.0) * 72.0 * 1e4
            sigma_72 = float(sig_72h.get(a, 0.05))
            q_usd = abs(dw) * eq
            ed = evaluate_edge(
                mu_price_bps=side * exp_bps, funding_carry_bps=fund_carry, sigma_bps=sigma_72 * 1e4,
                q_usd=q_usd, bar_vol_usd=max(spec.day_ntl_vlm / 6.0, 10_000.0),
                half_spread_bps=0.5 * m["spread_bps"],
                fee_maker=self.state.account.maker_fee, fee_taker=self.state.account.taker_fee,
                sar_bps=m["sar_bps"], max_sar_bps=config.HL_MAX_SAR_BPS, spread_bps=m["spread_bps"],
                cex_oracle_div_bps=div_bps, quota=self.quota, ts_s=now.timestamp(),
                macro_windows=config.HL_MACRO_BLACKOUT_UTC,
            )
            if ed.mode == "skip" or ed.side == 0:
                continue
            cur_sq = (int(pos["side"]) * float(pos["qty"])) if pos else 0.0
            rv = check_order_risk(
                asset=a, target_weight=tw, cur_signed_qty=cur_sq,
                entry_px=float(pos["entry_px"]) if pos else mid, mark_px=mid,
                liq_px=None, sigma_jump=max(sigma_72, 0.02),
                daily_pnl_pct=daily_loss_pct, daily_loss_limit_pct=config.HL_DAILY_LOSS_PCT,
                kill_tier=self.kill.tier, max_asset_frac=self.model.max_asset_w,
            )
            if not rv.allowed:
                continue
            eff_w = rv.clipped_weight
            if (eff_w - cur_w) * side <= 1e-6:
                continue
            q_usd = abs(eff_w - cur_w) * eq
            qty = format_size(q_usd / mid, spec.sz_decimals)
            if qty <= 0 or qty * mid < 10.0:
                continue
            # Match replay_portfolio's exact conservative taker model (collar-protected Ioc, zero orphaned shadow Alo rests)
            lim_px = format_price(mid * (1.0015 if ed.side > 0 else 0.9985), spec.sz_decimals, rounding="up" if ed.side > 0 else "down")
            intent = OrderIntent(
                book=self.book, run_id=self.run_id, asset=a, asset_idx=spec.asset_idx,
                sz_decimals=spec.sz_decimals, side=ed.side, qty=qty, limit_px=lim_px,
                tif="Ioc", reduce_only=False, strategy=self.model.family,
                signal_ts_ms=int(now_ms), expected_cost_bps=exp_bps - ed.e_take_bps,
                expected_edge_bps=ed.e_take_bps,
                seq=self._next_seq(),
            )
            res = self.router.submit(
                intent, best_bid=m["bid"], best_ask=m["ask"],
                maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
                live_broadcast=self.live_mode,
            )
            if res.get("state") == "filled":
                f_px = float(res.get("avg_fill_px") or lim_px)
                f_qty = float(res.get("filled_qty") or qty)
                f_fee = float(res.get("fee_usd") or 0.0)
                stop_dist = max(0.05, 2.5 * sigma_72)
                stop_px = f_px * (1.0 - stop_dist if ed.side > 0 else 1.0 + stop_dist)
                due_at = now + timedelta(days=7)
                self.fees += f_fee
                self.cash -= f_fee
                if pos is None:
                    with transaction() as conn:
                        pid = conn.execute(
                            """INSERT INTO hl_positions (
                                book, asset, side, qty, notional_usd, entry_px, mark_px, stop_px, tp_px,
                                fee_usd, funding_usd, status, strategy, entry_cloid, opened_at, due_at
                            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NULL,%s,0,'open',%s,%s,%s,%s) RETURNING id""",
                            (self.book, a, ed.side, f_qty, f_qty * f_px, f_px, f_px, stop_px, f_fee, self.model.family, res["cloid"], now, due_at),
                        ).fetchone()["id"]
                        record_markout_fill(
                            conn, cloid=res["cloid"], book=self.book, asset=a, side=ed.side,
                            qty=f_qty, fill_px=f_px, decision_mid=mid, fee_usd=f_fee,
                            modeled_cost_bps=intent.expected_cost_bps, strategy=self.model.family, fill_ts=now,
                        )
                    self.open_pos[a] = {
                        "id": int(pid), "asset": a, "side": ed.side, "qty": f_qty, "notional_usd": f_qty * f_px,
                        "entry_px": f_px, "mark_px": f_px, "stop_px": stop_px, "tp_px": None,
                        "fee_usd": f_fee, "funding_usd": 0.0, "entry_cloid": res["cloid"], "due_at": due_at,
                    }
                else:
                    old_q = float(pos["qty"])
                    new_q = old_q + f_qty
                    avg_ep = (old_q * float(pos["entry_px"]) + f_qty * f_px) / max(new_q, 1e-12)
                    pos["qty"] = new_q
                    pos["entry_px"] = avg_ep
                    pos["notional_usd"] = new_q * f_px
                    pos["fee_usd"] = float(pos.get("fee_usd") or 0.0) + f_fee
                    pos["stop_px"] = stop_px
                    pos["due_at"] = due_at
                    with transaction() as conn:
                        conn.execute(
                            "UPDATE hl_positions SET qty=%s, entry_px=%s, notional_usd=%s, mark_px=%s, stop_px=%s, fee_usd=%s, due_at=%s WHERE id=%s",
                            (new_q, avg_ep, new_q * f_px, f_px, stop_px, pos["fee_usd"], due_at, pos["id"]),
                        )
                        record_markout_fill(
                            conn, cloid=res["cloid"], book=self.book, asset=a, side=ed.side,
                            qty=f_qty, fill_px=f_px, decision_mid=mid, fee_usd=f_fee,
                            modeled_cost_bps=intent.expected_cost_bps, strategy=self.model.family, fill_ts=now,
                        )

    def _close_position(self, asset: str, mid: float, now: datetime, *, reason: str) -> None:
        pos = self.open_pos.get(asset)
        if not pos or self.state is None or asset not in self.state.assets:
            return
        spec = self.state.assets[asset]
        side = -int(pos["side"])
        qty = float(pos["qty"])
        lim_px = format_price(mid * (1.002 if side > 0 else 0.998), spec.sz_decimals, rounding="up" if side > 0 else "down")
        intent = OrderIntent(
            book=self.book, run_id=self.run_id, asset=asset, asset_idx=spec.asset_idx,
            sz_decimals=spec.sz_decimals, side=side, qty=qty, limit_px=lim_px,
            tif="Ioc", reduce_only=True, strategy=f"close_{reason}",
            signal_ts_ms=int(now.timestamp() * 1000), seq=self._next_seq(),
        )
        res = self.router.submit(
            intent, best_bid=mid, best_ask=mid,
            maker_fee=self.state.account.maker_fee, taker_fee=self.state.account.taker_fee,
            live_broadcast=self.live_mode,
        )
        if res.get("state") != "filled":
            return
        ex_px = float(res.get("avg_fill_px") or mid)
        ex_fee = float(res.get("fee_usd") or 0.0)
        gross = int(pos["side"]) * qty * (ex_px - float(pos["entry_px"]))
        tot_fee = float(pos.get("fee_usd") or 0.0) + ex_fee
        net = gross + float(pos.get("funding_usd") or 0.0) - tot_fee
        self.realized += gross
        self.fees += ex_fee
        self.cash += gross - ex_fee
        with transaction() as conn:
            conn.execute(
                """UPDATE hl_positions SET status='closed', exit_px=%s, mark_px=%s, fee_usd=%s, realized_usd=%s,
                   exit_reason=%s, exit_cloid=%s, closed_at=%s WHERE id=%s""",
                (ex_px, ex_px, tot_fee, net, reason, res["cloid"], now, pos["id"]),
            )
            record_markout_fill(
                conn, cloid=res["cloid"], book=self.book, asset=asset, side=side,
                qty=qty, fill_px=ex_px, decision_mid=mid, fee_usd=ex_fee,
                modeled_cost_bps=self.state.account.taker_fee * 1e4, strategy=f"close_{reason}", fill_ts=now,
            )
        del self.open_pos[asset]

    def flatten_all(self, mids: dict[str, float], *, reason: str = "tier3_flatten") -> int:
        self.router.cancel_all_resting(live_broadcast=self.live_mode)
        n = 0
        now = datetime.now(timezone.utc)
        for a in list(self.open_pos):
            mid = mids.get(a) or float(self.open_pos[a].get("mark_px") or self.open_pos[a]["entry_px"])
            self._close_position(a, mid, now, reason=reason)
            if a not in self.open_pos:
                n += 1
        return n

    def _equity(self, mids: dict[str, float]) -> float:
        unrl = 0.0
        for a, pos in self.open_pos.items():
            mark = mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            unrl += int(pos["side"]) * float(pos["qty"]) * (mark - float(pos["entry_px"]))
        return self.cash + unrl

    def _snapshot_equity(self, now: datetime, mids: dict[str, float]) -> None:
        unrl = 0.0
        gross = 0.0
        for a, pos in self.open_pos.items():
            mark = mids.get(a) or float(pos.get("mark_px") or pos["entry_px"])
            unrl += int(pos["side"]) * float(pos["qty"]) * (mark - float(pos["entry_px"]))
            gross += abs(float(pos["qty"]) * mark)
        eq = self.cash + unrl
        g_lev = gross / max(eq, 1.0)
        with transaction() as conn:
            conn.execute(
                """INSERT INTO hl_equity (
                    book, ts, equity_usd, cash_usd, unrealized_usd, realized_usd, fee_usd, funding_usd,
                    gross_leverage, net_beta, cvar_99_usd, n_open, kill_tier, quota_util
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,0,0,%s,%s,%s)
                ON CONFLICT (book, ts) DO UPDATE SET
                    equity_usd=EXCLUDED.equity_usd, cash_usd=EXCLUDED.cash_usd, unrealized_usd=EXCLUDED.unrealized_usd,
                    realized_usd=EXCLUDED.realized_usd, fee_usd=EXCLUDED.fee_usd, funding_usd=EXCLUDED.funding_usd,
                    gross_leverage=EXCLUDED.gross_leverage, n_open=EXCLUDED.n_open, kill_tier=EXCLUDED.kill_tier,
                    quota_util=EXCLUDED.quota_util""",
                (self.book, now.replace(second=0, microsecond=0), eq, self.cash, unrl, self.realized, self.fees, self.funding,
                 g_lev, len(self.open_pos), self.kill.tier, self.quota.utilization()),
            )

    def _publish_status(self, now: datetime, mids: dict[str, float]) -> None:
        ws_ok, ws_why = self.ws.healthy(now.timestamp() * 1000.0) if self.ws else (False, "initializing")
        payload = {
            "version": HL_VERSION,
            "book": self.book,
            "live_mode": self.live_mode,
            "model_id": self.model_id,
            "model_family": (self.model.metrics.get("family") if isinstance(self.model, HLV3EnsembleModel) else "hl_v2_combo") if self.model is not None else None,
            "model_state": (
                ("deployable" if getattr(self.model, "deployable", False) else "shadow (unverified gates)")
                if self.model is not None else "no deployable model (fail-closed)"
            ),
            "ws_ok": ws_ok,
            "ws_status": ws_why,
            "cex_connected": dict(self.ws.connected_cex) if self.ws else {},
            "n_assets": len(self.ws.states) if self.ws else 0,
            "n_open": len(self.open_pos),
            "equity_usd": round(self._equity(mids), 2),
            "kill_tier": self.kill.tier,
            "kill_reason": self.kill.reason,
            "quota_util": round(self.quota.utilization(), 3),
            "schedule_cancel": bool(self.state.schedule_cancel_supported) if self.state else False,
            "schedule_cancel_reason": self.state.schedule_cancel_reason if self.state else "",
            "adaptive_alloc": (
                dict(self.model.last_alloc_snapshot)
                if isinstance(self.model, HLV3EnsembleModel) and getattr(self.model, "last_alloc_snapshot", None)
                else None
            ),
            "updated_at": now.isoformat(),
        }
        with transaction() as conn:
            conn.execute(
                "INSERT INTO ui_settings (key, value) VALUES (%s,%s) ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value, updated_at=now()",
                (STATUS_KEY, json.dumps(payload)),
            )


def main(stop_event: threading.Event | None = None) -> None:
    setup("hl_engine")
    lock_conn = connect(autocommit=True)
    if not lock_conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (HL_ENGINE_LOCK_KEY,)).fetchone()["ok"]:
        lock_conn.close()
        raise RuntimeError("another hl_engine holds the advisory lock")
    eng = HyperliquidV2Engine()
    eng.reload_model()
    with transaction() as conn:
        conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (rails.HYPERLIQUID_CIRCUIT,))
        eng.restore(conn)
    eng._sync_and_start_ws()
    # Give WS connections time to complete handshake before the first bar flush & status snapshot.
    eng._last_bar_flush = time.monotonic() - (BAR_FLUSH_S - 15.0)
    if not (eng.state and eng.state.schedule_cancel_supported):
        eng.watchdog.start()
    record_event("info", "hl_engine", f"hl_engine started ({eng.book})", {
        "version": HL_VERSION, "live_mode": eng.live_mode, "model_id": eng.model_id,
        "schedule_cancel": eng.state.schedule_cancel_supported if eng.state else False,
    })
    mids: dict[str, float] = {}
    try:
        while not (stop_event is not None and stop_event.is_set()):
            try:
                now = datetime.now(timezone.utc)
                eng.watchdog.heartbeat()
                t_m = time.monotonic()
                if t_m - eng._last_model >= MODEL_RELOAD_S:
                    eng.reload_model(); eng._last_model = t_m
                if t_m - eng._last_uni >= UNIVERSE_REFRESH_S:
                    eng.state = sync_venue_state(fetch_l2=True)
                    with transaction() as conn:
                        persist_universe(conn, eng.state)
                    eng._last_uni = t_m
                if eng.live_mode and eng.state and eng.state.schedule_cancel_supported and (t_m - eng._last_sc_hb) >= 120.0:
                    eng.router.schedule_cancel(lead_s=300.0); eng._last_sc_hb = t_m
                if t_m - eng._last_bar_flush >= BAR_FLUSH_S:
                    mids = eng._flush_bars(now)
                    eng._portfolio_step(now, mids)
                    eng._publish_status(now, mids)
                    eng._last_bar_flush = t_m
                if eng.live_mode and eng.state and (t_m - eng._last_recon) >= RECONCILE_INTERVAL_S:
                    reconcile_live_account(eng.state, book=eng.book)
                    eng._last_recon = t_m
            except Exception as e:
                log.exception("hl_engine loop error: %s", e)
            (stop_event or threading.Event()).wait(STEP_S)
    finally:
        try:
            eng.watchdog.stop()
            eng.router.cancel_all_resting(live_broadcast=eng.live_mode)
            if eng.ws:
                eng.ws.stop()
            eng.recorder.flush()
        finally:
            lock_conn.close()
