"""Unified Hyperliquid Perpetuals v2.1 console API (Swing 4h + Intraday 15m MTF OHLC + Live default-deny).

Topics: ``hl.overview``, ``hl.validation``, ``hl.trades``
Actions: ``hl.refresh``, ``hl.pause``, ``hl.resume``, ``hl.reset_kill``, ``hl.reconcile``, ``hl.flatten``, ``hl.backfill``, ``hl.train``
"""
from __future__ import annotations

import functools
import json
import logging
import math
import os
import threading
from datetime import datetime, timezone

from fastapi.responses import JSONResponse

from ... import config
from ...agent import rails
from ...db.connection import connect, transaction
from ...db.queries import q, q1
from ...hl import FLY_SHADOW_BOOK, HL_BOOKS, HL_VERSION, INTRADAY_SHADOW_BOOK, LIVE_BOOK, SHADOW_BOOK
from ...logging_setup import scrub
from .. import runtime
from ..hub import ActionError, action, topic
from ..state import hl_enabled, hl_has_account, runs_elsewhere, setting

log = logging.getLogger(__name__)
_HL_BACKFILL_LOCK = threading.Lock()
_HL_TRAIN_LOCK = threading.Lock()


def _pos_int(params: dict, key: str, default: int, lo: int, hi: int) -> int:
    raw = params.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ActionError(f"{key} must be a positive integer", 400)
    if raw < lo or raw > hi:
        raise ActionError(f"{key} must be between {lo} and {hi}", 400)
    return raw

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


def _active_book(params: dict | None = None, *, live_open: int | None = None) -> str:
    b = (params or {}).get("book")
    if isinstance(b, str) and b in HL_BOOKS:
        return b
    if config.HL_LIVE_ENABLED and hl_has_account() and config.HL_PRIVATE_KEY:
        return LIVE_BOOK
    n_live = _open_pos_count(LIVE_BOOK) if live_open is None else int(live_open)
    if n_live > 0:
        return LIVE_BOOK
    return SHADOW_BOOK


def _book_status(book: str) -> tuple[dict, str | None]:
    st, upd = setting(f"hl_v2_status_{book}")
    if not st and book in (SHADOW_BOOK, LIVE_BOOK):
        st, upd = setting("hl_v2_status")
    return (st if isinstance(st, dict) else {}), (upd.isoformat() if upd else None)


def _open_pos_count(book: str) -> int:
    """Authoritative live/paper open position count straight from ``hl_positions`` (never lagged ``hl_equity``)."""
    row = q1("SELECT count(*) AS n FROM hl_positions WHERE book = %s AND status = 'open'", (book,)) or {}
    return int(row.get("n") or 0)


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
        "n_open": _open_pos_count(book),
        "kill_tier": int(eq_row.get("kill_tier") or 0),
        "quota_util": _fin(eq_row.get("quota_util")) or 0.0,
        "spark": spark,
    }


@_hl_topic("hl.overview", every=5)
def overview(params: dict) -> dict:
    live_open = _open_pos_count(LIVE_BOOK)
    book = _active_book(params, live_open=live_open)
    st, updated = _book_status(book)
    eq_sum = _book_equity_summary(book)
    book_summaries = []
    for bk, label in HL_BOOKS.items():
        if bk == LIVE_BOOK and not config.HL_LIVE_ENABLED and live_open == 0:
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
        "live_open": live_open,
        "wallet_set": hl_has_account(),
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
    from ...hl.rules_engine import RULES_FAMILY
    INTRADAY_FAMILY = "ohlc_mtf_15m_kelly"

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
    live_open = _open_pos_count(LIVE_BOOK)
    book = _active_book(params, live_open=live_open)
    open_pos = q("SELECT * FROM hl_positions WHERE book = %s AND status = 'open' ORDER BY opened_at DESC LIMIT 100", (book,))
    closed_pos = q("SELECT * FROM hl_positions WHERE book = %s AND status <> 'open' ORDER BY closed_at DESC NULLS LAST, id DESC LIMIT 200", (book,))
    intents = q("SELECT cloid, asset, side, qty, limit_px, reduce_only, tif, state, filled_qty, avg_fill_px, fee_usd, expected_cost_bps, expected_edge_bps, strategy, created_at, error FROM hl_order_intents WHERE book = %s ORDER BY created_at DESC LIMIT 200", (book,))
    markouts = q("SELECT cloid, asset, side, qty, fill_px, fill_ts, fee_usd, modeled_cost_bps, is_bps, m_1s, m_10s, m_1m, m_5m, m_1h, strategy FROM hl_markouts WHERE book = %s ORDER BY fill_ts DESC LIMIT 200", (book,))
    eq_hist = q("SELECT ts, equity_usd, realized_usd, funding_usd, fee_usd FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 360", (book,))[::-1]
    return {
        "book": book,
        "books": HL_BOOKS,
        "live_enabled": bool(config.HL_LIVE_ENABLED),
        "live_open": live_open,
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
    from ...hl.venue import sync_venue_state
    st = sync_venue_state(fetch_l2=False)
    if not config.HL_LIVE_ENABLED:
        acct = st.account
        if not acct.wallet:
            return {
                "ok": True,
                "read_only": True,
                "skipped": True,
                "equity_gap_usd": 0.0,
                "orphan_orders": 0,
                "message": "Hyperliquid shadow mode (HL_LIVE_ENABLED=0): read-only check skipped (HL_WALLET_ADDRESS unset).",
            }
        open_pos = q("SELECT asset, side, qty FROM hl_positions WHERE book = %s AND status = 'open'", (LIVE_BOOK,))
        ledger_qty: dict[str, float] = {}
        for r in open_pos:
            a = r["asset"].upper()
            ledger_qty[a] = ledger_qty.get(a, 0.0) + int(r["side"]) * float(r["qty"])
        eq_row = q1("SELECT equity_usd FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 1", (LIVE_BOOK,))
        ledger_eq = float(eq_row["equity_usd"]) if eq_row else acct.equity_usd
        exch_qty = {a.upper(): float(p["szi"]) for a, p in acct.positions.items() if abs(float(p["szi"])) > 1e-12}
        pos_drift = {
            a: {"ledger": ledger_qty.get(a, 0.0), "exchange": exch_qty.get(a, 0.0)}
            for a in sorted(set(ledger_qty) | set(exch_qty))
            if abs(ledger_qty.get(a, 0.0) - exch_qty.get(a, 0.0)) > 1e-9
        }
        eq_gap = round(float(acct.equity_usd - ledger_eq), 4)
        ok = (not pos_drift) and (len(acct.open_orders) == 0) and (abs(eq_gap) <= 2.0)
        return {
            "ok": ok,
            "read_only": True,
            "skipped": False,
            "equity_gap_usd": eq_gap,
            "exchange_equity_usd": round(acct.equity_usd, 4),
            "ledger_equity_usd": round(ledger_eq, 4),
            "pos_drift": pos_drift,
            "orphan_orders": len(acct.open_orders),
            "message": f"Shadow read-only reconcile {'OK' if ok else 'DRIFT'}: gap=${eq_gap:+.2f}, open_orders={len(acct.open_orders)} (no writes in shadow mode)",
        }
    from ...hl.reconciler import reconcile_live_account
    res = reconcile_live_account(st, book=LIVE_BOOK)
    return {"message": f"Reconcile {'OK' if res['ok'] else 'DRIFT'}: gap=${res.get('equity_gap_usd', 0):+.2f}, orphans={res.get('orphan_orders', 0)}", **res}


@action("hl.flatten")
def act_flatten(params: dict) -> dict:
    _require_hl()
    raw_book = (params or {}).get("book")
    if raw_book is None or raw_book == "":
        explicit_book = None
    elif isinstance(raw_book, str) and raw_book in HL_BOOKS:
        explicit_book = raw_book
    else:
        raise ActionError(f"unknown Hyperliquid book {raw_book!r}", 400)
    live_enabled = bool(config.HL_LIVE_ENABLED)
    # Honor explicit paper books strictly (NEVER silently escalate SHADOW_BOOK to LIVE_BOOK).
    # Default to LIVE_BOOK only when book is omitted AND (HL_LIVE_ENABLED or open live positions exist).
    if explicit_book in (SHADOW_BOOK, INTRADAY_SHADOW_BOOK, FLY_SHADOW_BOOK):
        book = explicit_book
        require_live_exchange = False
    elif explicit_book == LIVE_BOOK:
        book = LIVE_BOOK
        require_live_exchange = True
    else:
        live_open = _open_pos_count(LIVE_BOOK)
        if live_enabled or live_open > 0:
            book = LIVE_BOOK
            require_live_exchange = True
        else:
            book = SHADOW_BOOK
            require_live_exchange = False

    with transaction() as conn:
        rails.pause_entries(conn, "operator Tier-3 flatten", circuit_id=rails.HYPERLIQUID_CIRCUIT)
    from ...hl.engine import HL_ENGINE_LOCK_KEY, HyperliquidV2Engine
    from ...hl.venue import sync_venue_state

    def _queue_flatten(reason: str):
        payload = {
            "book": book,
            "reason": reason,
            "exchange_flatten": bool(require_live_exchange),
            "requested_at": datetime.now(timezone.utc).isoformat(),
            "paused": True,
            "status": "pending",
        }
        with transaction() as conn:
            conn.execute(
                "INSERT INTO ui_settings (key, value) VALUES ('hl_flatten_request', %s::jsonb) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                (json.dumps(payload),),
            )
        return JSONResponse(
            {
                "ok": False,
                "queued": True,
                "book": book,
                "exchange_flatten": bool(require_live_exchange),
                "error": f"Hyperliquid engine is active; entries are paused and hl_flatten_request was queued for {book}. Stop hl_engine before running direct flatten.",
            },
            status_code=409,
        )

    if runtime.sup().alive("hl_engine") or runs_elsewhere("hl_engine"):
        return _queue_flatten("operator_flatten")

    lock_conn = connect(autocommit=True)
    acquired = False
    try:
        acquired = bool(lock_conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (HL_ENGINE_LOCK_KEY,)).fetchone()["ok"])
        if not acquired:
            return _queue_flatten("operator_flatten")

        if require_live_exchange:
            has_acct = hl_has_account() or bool(os.getenv("HL_VAULT_ADDRESS", "").strip())
            if not (has_acct and str(config.HL_PRIVATE_KEY or "").strip()):
                raise ActionError(
                    "Flattening live_hl_v2 requires Hyperliquid live exchange credentials "
                    "(HL_WALLET_ADDRESS and HL_PRIVATE_KEY) to cancel and flatten live exchange positions; "
                    "refusing paper-only DB flatten.",
                    503,
                )
            eng = HyperliquidV2Engine(book=LIVE_BOOK, track="swing", allow_live_exit_only=True)
            if not eng.live_mode:
                raise ActionError(
                    "Refusing paper-only flatten on live_hl_v2: Hyperliquid live execution mode / signer is inactive.",
                    503,
                )
            try:
                eng.state = sync_venue_state(fetch_l2=False, vault_address=eng.router.vault_address)
            except Exception as e:
                log.error("hl.flatten failed to reach Hyperliquid exchange: %s", scrub(str(e)))
                raise ActionError(f"Cannot reach Hyperliquid exchange for live flatten: {scrub(str(e))}", 502) from e
            with transaction() as conn:
                eng.restore(conn)
            mids = {a: s.mid_px for a, s in eng.state.assets.items() if math.isfinite(s.mid_px) and s.mid_px > 0}
            res = eng.close_all_exchange_positions(mids, reason="operator_flatten")
            if not res.get("ok") or res.get("remaining_positions"):
                raise ActionError(
                    f"Live Hyperliquid flatten incomplete: remaining={res.get('remaining_positions')} errors={res.get('errors')}",
                    502,
                )
            with transaction() as conn:
                conn.execute("DELETE FROM ui_settings WHERE key = 'hl_flatten_request'")
            return {
                "ok": True,
                "live": True,
                "book": eng.book,
                "cancelled": int(res.get("cancelled") or 0),
                "closed": int(res.get("closed") or 0),
                "message": f"Cancelled {int(res.get('cancelled') or 0)} live order(s) and flattened {int(res.get('closed') or 0)} exchange position(s) on {eng.book}.",
            }

        track = "fly" if book == FLY_SHADOW_BOOK else ("intraday" if book == INTRADAY_SHADOW_BOOK else "swing")
        eng = HyperliquidV2Engine(book=book, track=track)
        eng.state = sync_venue_state(fetch_l2=False)
        with transaction() as conn:
            eng.restore(conn)
        mids = {a: s.mid_px for a, s in eng.state.assets.items() if math.isfinite(s.mid_px) and s.mid_px > 0}
        n = eng.flatten_all(mids, reason="operator_flatten")
        with transaction() as conn:
            conn.execute("DELETE FROM ui_settings WHERE key = 'hl_flatten_request'")
        return {"message": f"Cancelled resting orders and flattened {n} open position(s) on {eng.book}."}
    finally:
        if acquired:
            try:
                lock_conn.execute("SELECT pg_advisory_unlock(%s)", (HL_ENGINE_LOCK_KEY,))
            except Exception:
                pass
        lock_conn.close()


@action("hl.backfill")
def act_backfill(params: dict) -> dict:
    _require_hl()
    mode = str(params.get("mode") or "both").lower()
    if mode not in ("max4h", "1m", "both"):
        raise ActionError("mode must be one of max4h, 1m, both", 400)
    days = _pos_int(params, "days", 180, 7, 365)
    if not _HL_BACKFILL_LOCK.acquire(blocking=False):
        raise ActionError("Hyperliquid backfill is already running.")

    def _run():
        try:
            from ...hl.recorder import backfill_max_4h, backfill_universe
            if mode in ("max4h", "both"):
                backfill_max_4h()
            if mode in ("1m", "both"):
                backfill_universe(days=days, incremental=True)
        except Exception as e:
            log.exception("hl_backfill failed: %s", scrub(str(e)))
        finally:
            _HL_BACKFILL_LOCK.release()

    try:
        threading.Thread(target=_run, daemon=True, name="hl_backfill").start()
    except Exception:
        _HL_BACKFILL_LOCK.release()
        raise
    return {"message": f"Started Hyperliquid backfill ({mode}) in background."}


@action("hl.train")
def act_train(params: dict) -> dict:
    _require_hl()
    mode = str(params.get("mode") or "both").lower()
    if mode not in ("swing", "intraday", "rules", "fly", "all", "both"):
        raise ActionError("mode must be one of swing, intraday, rules, fly, all, both", 400)
    holdout_days = _pos_int(params, "holdout_days", 180, 1, 365)
    intraday_holdout = _pos_int(params, "intraday_holdout_days", 30, 1, 90)
    if not _HL_TRAIN_LOCK.acquire(blocking=False):
        raise ActionError("Hyperliquid validation is already running.")

    def _run():
        try:
            from ...hl.ensemble import train_and_validate_ensemble
            from ...hl.fly_replay import run_hl_fly_replay
            from ...hl.rules_engine import train_and_validate_rules
            if mode in ("swing", "all", "both"):
                train_and_validate_ensemble(holdout_days=holdout_days)
            if mode in ("intraday", "rules", "all", "both"):
                train_and_validate_rules(days_15m=180, holdout_days_15m=intraday_holdout, holdout_days_htf=holdout_days)
            if mode in ("fly", "all"):
                run_hl_fly_replay(timeframe="1D", holdout_days=holdout_days)
        except Exception as e:
            log.exception("hl_train failed: %s", scrub(str(e)))
        finally:
            _HL_TRAIN_LOCK.release()

    try:
        threading.Thread(target=_run, daemon=True, name="hl_train").start()
    except Exception:
        _HL_TRAIN_LOCK.release()
        raise
    return {"message": f"Started Hyperliquid validation ({mode}) in background."}
