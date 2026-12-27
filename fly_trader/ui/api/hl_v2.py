"""Unified Hyperliquid Perpetuals v2.1 console API (Swing 4h + Intraday 15m MTF OHLC + Live default-deny).

Topics: ``hl.overview``, ``hl.validation``, ``hl.trades``
Actions: ``hl.refresh``, ``hl.pause``, ``hl.resume``, ``hl.reset_kill``, ``hl.reconcile``, ``hl.flatten``, ``hl.backfill``, ``hl.train``
"""
from __future__ import annotations

import functools
import json
import math
import threading

from ... import config
from ...agent import rails
from ...db.connection import transaction
from ...db.queries import q, q1
from ...hl import FLY_SHADOW_BOOK, HL_BOOKS, HL_VERSION, INTRADAY_SHADOW_BOOK, LIVE_BOOK, SHADOW_BOOK
from ..hub import ActionError, action, topic
from ..state import hl_enabled, setting

DORMANT = {"dormant": True}
NOT_ENABLED = "Hyperliquid v2.1 is disabled on this install: set HL_ENABLED=1 in .env and restart the console."


def _hl_topic(name: str, every: float):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(params: dict):
            return dict(DORMANT) if not hl_enabled() else fn(params)
        topic(name, every)(wrapper)
        return fn
    return deco


def _require_hl() -> None:
    if not hl_enabled():
        raise ActionError(NOT_ENABLED)


def _fin(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _active_book(params: dict | None = None) -> str:
    b = (params or {}).get("book")
    if isinstance(b, str) and b in HL_BOOKS:
        return b
    return LIVE_BOOK if (config.HL_LIVE_ENABLED and config.HL_WALLET_ADDRESS and config.HL_PRIVATE_KEY) else SHADOW_BOOK


def _book_status(book: str) -> tuple[dict, str | None]:
    st, upd = setting(f"hl_v2_status_{book}")
    if st is None and book in (SHADOW_BOOK, LIVE_BOOK):
        st, upd = setting("hl_v2_status")
    return (st if isinstance(st, dict) else {}), (upd.isoformat() if upd else None)


def _book_equity_summary(book: str) -> dict:
    eq_row = q1("SELECT * FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 1", (book,)) or {}
    first_eq = q1("SELECT equity_usd FROM hl_equity WHERE book = %s ORDER BY ts ASC LIMIT 1", (book,)) or {}
    start_eq = _fin(first_eq.get("equity_usd"))
    if start_eq is None:
        start_eq = float(config.HL_CAPITAL_USD)
    eq_usd = _fin(eq_row.get("equity_usd"))
    realized = _fin(eq_row.get("realized_usd")) or 0.0
    fee = _fin(eq_row.get("fee_usd")) or 0.0
    funding = _fin(eq_row.get("funding_usd")) or 0.0
    realized_net = realized + funding - fee
    pnl_total = (eq_usd - start_eq) if eq_usd is not None else None
    spark = [
        _fin(r["equity_usd"])
        for r in q("SELECT equity_usd FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 180", (book,))
        if _fin(r["equity_usd"]) is not None
    ][::-1]
    return {
        "equity_usd": eq_usd,
        "start_equity_usd": start_eq,
        "pnl_total_usd": pnl_total,
        "cash_usd": _fin(eq_row.get("cash_usd")),
        "unrealized_usd": _fin(eq_row.get("unrealized_usd")) or 0.0,
        "realized_usd": realized,
        "realized_net_usd": realized_net,
        "fee_usd": fee,
        "funding_usd": funding,
        "gross_leverage": _fin(eq_row.get("gross_leverage")) or 0.0,
        "net_beta": _fin(eq_row.get("net_beta")) or 0.0,
        "cvar_99_usd": _fin(eq_row.get("cvar_99_usd")) or 0.0,
        "n_open": int(eq_row.get("n_open") or 0),
        "kill_tier": int(eq_row.get("kill_tier") or 0),
        "quota_util": _fin(eq_row.get("quota_util")) or 0.0,
        "spark": spark,
    }


@_hl_topic("hl.overview", every=5)
def overview(params: dict) -> dict:
    book = _active_book(params)
    st, updated = _book_status(book)
    eq_sum = _book_equity_summary(book)
    book_summaries = []
    for bk, label in HL_BOOKS.items():
        if bk == LIVE_BOOK and not config.HL_LIVE_ENABLED:
            continue
        b_st, b_upd = _book_status(bk)
        b_eq = _book_equity_summary(bk)
        book_summaries.append({
            "book": bk,
            "label": label,
            "model_id": b_st.get("model_id"),
            "model_family": b_st.get("model_family"),
            "model_state": b_st.get("model_state"),
            "updated_at": b_upd,
            "adaptive_alloc": b_st.get("adaptive_alloc"),
            **{k: v for k, v in b_eq.items() if k != "spark"},
        })
    uni = q(
        """SELECT DISTINCT ON (asset) asset, asset_idx, sz_decimals, max_leverage, mark_px, oracle_px,
                  funding_1h, funding_ann, premium_bps, oi_usd, day_ntl_vlm, spread_bps, l2_depth_usd, sar_bps,
                  eligible, skip_reason, ts
           FROM hl_universe_snapshots ORDER BY asset, ts DESC"""
    )
    uni.sort(key=lambda r: (not bool(r["eligible"]), -(r["day_ntl_vlm"] or 0.0)))
    drifts = q("SELECT id, ts, detector, tier, metric, threshold, message FROM hl_drift_events WHERE book = %s ORDER BY id DESC LIMIT 20", (book,))
    recon = q1("SELECT * FROM hl_reconcile_events WHERE book = %s ORDER BY id DESC LIMIT 1", (book,))
    with transaction() as conn:
        c = rails.load_circuit(conn, rails.HYPERLIQUID_CIRCUIT)
    return {
        "version": HL_VERSION,
        "book": book,
        "books": HL_BOOKS,
        "book_summaries": book_summaries,
        "live_enabled": bool(config.HL_LIVE_ENABLED),
        "wallet_set": bool(config.HL_WALLET_ADDRESS),
        "agent_key_set": bool(config.HL_PRIVATE_KEY),
        "capital_usd": float(config.HL_CAPITAL_USD),
        "kelly_frac": float(config.HL_KELLY_FRAC),
        "max_gross_lev": float(config.HL_MAX_GROSS_LEV),
        "max_asset_frac": float(config.HL_MAX_ASSET_FRAC),
        "status": st,
        "status_updated_at": updated,
        "equity": eq_sum,
        "circuit": {
            "paused": bool(c.entries_paused),
            "kill_switch": bool(c.kill_switch),
            "kill_reason": c.kill_reason,
            "fail_count": int(c.fail_count),
            "tripped": bool(c.tripped),
        },
        "reconcile": {
            "ok": bool(recon["ok"]) if recon else None,
            "ts": recon["ts"].isoformat() if recon and recon.get("ts") else None,
            "equity_gap_usd": _fin(recon["equity_gap_usd"]) if recon else None,
            "orphan_orders": int(recon["orphan_orders"]) if recon else 0,
        },
        "universe": uni,
        "drift_events": drifts,
        "rules_checklists": (setting(f"hl_v2_checklists_{INTRADAY_SHADOW_BOOK}")[0] or {}) if book == INTRADAY_SHADOW_BOOK else None,
        "fly_checklists": (setting(f"hl_v2_checklists_{FLY_SHADOW_BOOK}")[0] or {}) if book == FLY_SHADOW_BOOK else None,
        "fly_status": (setting("hl_fly_status")[0] or {}),
        "tax_drag_hurdle": float(config.HL_TAX_DRAG),
    }


@_hl_topic("hl.validation", every=15)
def validation(params: dict) -> dict:
    from ...hl.ensemble import ENSEMBLE_FAMILY
    from ...hl.fly import HL_FLY_FAMILY
    from ...hl.intraday import INTRADAY_FAMILY
    from ...hl.rules_engine import RULES_FAMILY

    models = q("SELECT id, ts, family, sha256, data_version, gate_fingerprint, deployable, reason, metrics FROM hl_models ORDER BY id DESC LIMIT 30")
    for m in models:
        if isinstance(m["metrics"], str):
            try:
                m["metrics"] = json.loads(m["metrics"])
            except Exception:
                m["metrics"] = {}
    trials = q(
        """SELECT id, ts, family, params, n_trades, n_days, mean_bps, sharpe, sortino, calmar, max_dd_pct,
                  psr, dsr, pbo, spa_p, boot_ci_lo, double_fric_bps, neff_at_eval, promoted, reason
           FROM hl_trials ORDER BY id DESC LIMIT 120"""
    )
    latest = models[0] if models else None
    latest_swing = next((m for m in models if m.get("family") == ENSEMBLE_FAMILY), None)
    latest_rules = next((m for m in models if m.get("family") == RULES_FAMILY), None)
    latest_hl_fly = next((m for m in models if m.get("family") == HL_FLY_FAMILY), None)
    latest_intraday = latest_rules or next((m for m in models if m.get("family") == INTRADAY_FAMILY), None)
    return {
        "models": models,
        "latest": latest,
        "latest_swing": latest_swing,
        "latest_rules": latest_rules,
        "latest_hl_fly": latest_hl_fly,
        "latest_intraday": latest_intraday,
        "trials": trials,
        "n_trials_total": int((q1("SELECT count(*) AS n FROM hl_trials") or {}).get("n") or 0),
        "n_promoted": int((q1("SELECT count(*) AS n FROM hl_trials WHERE promoted = true") or {}).get("n") or 0),
    }


@_hl_topic("hl.trades", every=10)
def trades(params: dict) -> dict:
    book = _active_book(params)
    open_pos = q("SELECT * FROM hl_positions WHERE book = %s AND status = 'open' ORDER BY opened_at DESC LIMIT 100", (book,))
    closed_pos = q("SELECT * FROM hl_positions WHERE book = %s AND status <> 'open' ORDER BY closed_at DESC NULLS LAST, id DESC LIMIT 200", (book,))
    intents = q("SELECT cloid, asset, side, qty, limit_px, reduce_only, tif, state, filled_qty, avg_fill_px, fee_usd, expected_cost_bps, expected_edge_bps, strategy, created_at, error FROM hl_order_intents WHERE book = %s ORDER BY created_at DESC LIMIT 200", (book,))
    markouts = q("SELECT cloid, asset, side, qty, fill_px, fill_ts, fee_usd, modeled_cost_bps, is_bps, m_1s, m_10s, m_1m, m_5m, m_1h, strategy FROM hl_markouts WHERE book = %s ORDER BY fill_ts DESC LIMIT 200", (book,))
    eq_hist = q("SELECT ts, equity_usd, realized_usd, funding_usd, fee_usd FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 360", (book,))[::-1]
    return {
        "book": book,
        "books": HL_BOOKS,
        "open_positions": open_pos,
        "closed_positions": closed_pos,
        "intents": intents,
        "markouts": markouts,
        "equity_curve": [[r["ts"], _fin(r["equity_usd"])] for r in eq_hist if _fin(r["equity_usd"]) is not None],
    }


@action("hl.refresh")
def act_refresh(params: dict) -> dict:
    _require_hl()
    from ...hl.venue import persist_universe, sync_venue_state
    st = sync_venue_state(fetch_l2=True)
    with transaction() as conn:
        n = persist_universe(conn, st)
    return {"message": f"Synced {n} Hyperliquid perps ({len(st.eligible_assets)} eligible); scheduleCancel={'yes' if st.schedule_cancel_supported else 'no (watchdog)'}"}


@action("hl.pause")
def act_pause(params: dict) -> dict:
    _require_hl()
    with transaction() as conn:
        rails.pause_entries(conn, "operator console pause", circuit_id=rails.HYPERLIQUID_CIRCUIT)
    return {"message": "Hyperliquid v2 entries paused across all books (reduceOnly exits remain active)."}


@action("hl.resume")
def act_resume(params: dict) -> dict:
    _require_hl()
    rails.set_entries_paused(False, rails.HYPERLIQUID_CIRCUIT)
    return {"message": "Hyperliquid v2 entries resumed."}


@action("hl.reset_kill")
def act_reset_kill(params: dict) -> dict:
    _require_hl()
    rails.reset_circuit(kill=True, circuit_id=rails.HYPERLIQUID_CIRCUIT)
    return {"message": "Hyperliquid circuit 5 reset."}


@action("hl.reconcile")
def act_reconcile(params: dict) -> dict:
    _require_hl()
    from ...hl.reconciler import reconcile_live_account
    from ...hl.venue import sync_venue_state
    st = sync_venue_state(fetch_l2=False)
    res = reconcile_live_account(st, book=LIVE_BOOK)
    return {"message": f"Reconcile {'OK' if res['ok'] else 'DRIFT'}: gap=${res.get('equity_gap_usd', 0):+.2f}, orphans={res.get('orphan_orders', 0)}", **res}


@action("hl.flatten")
def act_flatten(params: dict) -> dict:
    _require_hl()
    book = _active_book(params)
    with transaction() as conn:
        rails.pause_entries(conn, "operator Tier-3 flatten", circuit_id=rails.HYPERLIQUID_CIRCUIT)
    from ...hl.engine import HyperliquidV2Engine
    from ...hl.venue import sync_venue_state
    track = "fly" if book == FLY_SHADOW_BOOK else ("intraday" if book == INTRADAY_SHADOW_BOOK else "swing")
    eng = HyperliquidV2Engine(book=book, track=track)
    eng.state = sync_venue_state(fetch_l2=False)
    with transaction() as conn:
        eng.restore(conn)
    mids = {a: s.mid_px for a, s in eng.state.assets.items() if math.isfinite(s.mid_px) and s.mid_px > 0}
    n = eng.flatten_all(mids, reason="operator_flatten")
    return {"message": f"Cancelled resting orders and flattened {n} open position(s) on {eng.book}."}


@action("hl.backfill")
def act_backfill(params: dict) -> dict:
    _require_hl()
    mode = str(params.get("mode") or "both").lower()
    days = max(7, min(365, int(params.get("days") or 180)))

    def _run():
        from ...hl.recorder import backfill_max_4h, backfill_universe
        if mode in ("max4h", "both"):
            backfill_max_4h()
        if mode in ("1m", "both"):
            backfill_universe(days=days, incremental=True)

    threading.Thread(target=_run, daemon=True, name="hl_backfill").start()
    return {"message": f"Started Hyperliquid backfill ({mode}) in background."}


@action("hl.train")
def act_train(params: dict) -> dict:
    _require_hl()
    mode = str(params.get("mode") or "both").lower()
    holdout_days = max(30, min(365, int(params.get("holdout_days") or 180)))
    intraday_holdout = max(7, min(90, int(params.get("intraday_holdout_days") or 30)))

    def _run():
        from ...hl.ensemble import train_and_validate_ensemble
        from ...hl.fly_replay import run_hl_fly_replay
        from ...hl.rules_engine import train_and_validate_rules
        if mode in ("swing", "both"):
            train_and_validate_ensemble(holdout_days=holdout_days)
        if mode in ("intraday", "rules", "both"):
            train_and_validate_rules(days_15m=180, holdout_days_15m=intraday_holdout, holdout_days_htf=holdout_days)
        if mode in ("fly", "all"):
            run_hl_fly_replay(timeframe="1D", holdout_days=holdout_days)

    threading.Thread(target=_run, daemon=True, name="hl_train").start()
    return {"message": f"Started Hyperliquid validation ({mode}) in background."}
