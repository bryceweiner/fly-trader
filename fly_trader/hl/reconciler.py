"""Independent Hyperliquid position, equity & orphan-order reconciler (mirrors Solana/RH drift guards)."""
from __future__ import annotations

import json
import logging
import math
import os

import httpx

from .. import config
from ..agent import rails
from ..db.connection import transaction
from . import LIVE_BOOK
from .venue import AccountState, VenueState, _f

log = logging.getLogger(__name__)


def _fetch_fresh_account_snapshot(wallet: str, api_url: str, *, timeout: float = 8.0) -> tuple[AccountState, str | None]:
    """Pull fresh ``clearinghouseState`` and ``openOrders`` directly from Hyperliquid ``/info``."""
    acct = AccountState(wallet=wallet)
    try:
        with httpx.Client(timeout=timeout) as cli:
            r_chs = cli.post(api_url, json={"type": "clearinghouseState", "user": wallet})
            r_chs.raise_for_status()
            chs = r_chs.json() or {}
            ms = chs.get("marginSummary") or {}
            acct.equity_usd = _f(ms.get("accountValue"), float("nan"))
            acct.total_ntl_usd = _f(ms.get("totalNtlPos"), 0.0)
            acct.margin_used_usd = _f(ms.get("totalMarginUsed"), 0.0)
            acct.withdrawable_usd = _f(chs.get("withdrawable"), 0.0)
            for ap in chs.get("assetPositions") or []:
                pos = ap.get("position") or {}
                cn = str(pos.get("coin") or "").upper()
                szi = _f(pos.get("szi"), 0.0)
                if cn and abs(szi) > 1e-12:
                    acct.positions[cn] = {
                        "szi": szi,
                        "entry_px": _f(pos.get("entryPx"), 0.0),
                        "position_value": abs(_f(pos.get("positionValue"), 0.0)),
                        "liq_px": _f(pos.get("liquidationPx")),
                        "margin_used": _f(pos.get("marginUsed"), 0.0),
                        "unrealized_pnl": _f(pos.get("unrealizedPnl"), 0.0),
                    }
            r_oo = cli.post(api_url, json={"type": "openOrders", "user": wallet})
            r_oo.raise_for_status()
            oo = r_oo.json() or []
            acct.open_orders = list(oo) if isinstance(oo, list) else []
        if not math.isfinite(acct.equity_usd):
            return acct, "non-finite exchange equity_usd in clearinghouseState"
        return acct, None
    except Exception as e:
        return acct, f"{type(e).__name__}: {e}"


def reconcile_live_account(
    state: VenueState | None = None,
    *,
    book: str = LIVE_BOOK,
    equity_tol_usd: float = 2.0,
    qty_tol_pct: float = 1.0,
    pause_on_drift: bool = True,
    fetch_fresh: bool = False,
    api_url: str | None = None,
    wallet: str | None = None,
) -> dict:
    """Compare live Hyperliquid ``clearinghouseState`` & ``openOrders`` against ``hl_positions`` / ``hl_order_intents``."""
    state_wallet = (state.account.wallet or "").strip() if state is not None else ""
    default_acct = (os.getenv("HL_VAULT_ADDRESS", "").strip() or str(config.HL_WALLET_ADDRESS or "").strip())
    addr = (wallet if wallet is not None else (state_wallet or default_acct)).strip()
    if not addr:
        return {"ok": True, "skipped": True, "reason": "HL_WALLET_ADDRESS unset"}

    if state is None or fetch_fresh:
        acct, fetch_err = _fetch_fresh_account_snapshot(addr, api_url or config.HL_API_URL)
        if fetch_err:
            msg = f"HL reconcile fetch failed: {fetch_err}"
            log.error(msg)
            with transaction() as conn:
                conn.execute(
                    """INSERT INTO hl_reconcile_events (
                        book, ok, equity_gap_usd, exchange_equity_usd, ledger_equity_usd, orphan_orders, pos_drift, detail
                    ) VALUES (%s,false,NULL,NULL,NULL,0,'{}'::jsonb,%s)""",
                    (book, json.dumps({"error": fetch_err})),
                )
                if pause_on_drift:
                    rails.pause_entries(conn, msg, circuit_id=rails.HYPERLIQUID_CIRCUIT)
            return {"ok": False, "skipped": False, "error": fetch_err, "equity_gap_usd": None, "pos_drift": {}, "orphan_orders": 0}
    else:
        acct = state.account

    with transaction() as conn:
        open_pos = conn.execute(
            "SELECT id, asset, side, qty, notional_usd, mark_px, entry_px FROM hl_positions WHERE book = %s AND status = 'open'",
            (book,),
        ).fetchall()
        ledger_qty: dict[str, float] = {}
        row_counts: dict[str, int] = {}
        ledger_gross_usd = 0.0
        state_assets = state.assets if (state is not None and isinstance(state.assets, dict)) else {}
        for r in open_pos:
            a = r["asset"].upper()
            q = abs(float(r["qty"]))
            ledger_qty[a] = ledger_qty.get(a, 0.0) + int(r["side"]) * float(r["qty"])
            row_counts[a] = row_counts.get(a, 0) + 1
            spec = state_assets.get(a)
            if spec is not None and math.isfinite(spec.mark_px) and spec.mark_px > 0:
                ledger_gross_usd += q * float(spec.mark_px)
            else:
                raw_ntl = r.get("notional_usd")
                if raw_ntl is not None and math.isfinite(float(raw_ntl)) and float(raw_ntl) > 0:
                    ledger_gross_usd += abs(float(raw_ntl))
                else:
                    px_ref = _f(r.get("mark_px"), _f(r.get("entry_px"), 0.0))
                    if math.isfinite(px_ref) and px_ref > 0:
                        ledger_gross_usd += q * px_ref
        duplicate_assets = sorted(a for a, cnt in row_counts.items() if cnt > 1)

        eq_row = conn.execute(
            "SELECT equity_usd FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 1",
            (book,),
        ).fetchone()
        ledger_eq = float(eq_row["equity_usd"]) if eq_row else acct.equity_usd

        known_cloids = {
            r["cloid"].lower()
            for r in conn.execute(
                "SELECT cloid FROM hl_order_intents WHERE book = %s AND state IN ('pending','acked','partial','unknown')",
                (book,),
            ).fetchall()
        }

        exch_qty = {a.upper(): float(p["szi"]) for a, p in acct.positions.items() if abs(float(p["szi"])) > 1e-12}
        exch_pos_gross_usd = 0.0
        for a, p in acct.positions.items():
            szi = abs(float(p.get("szi") or 0.0))
            if szi <= 1e-12:
                continue
            pv = _f(p.get("position_value"), 0.0)
            if math.isfinite(pv) and pv > 0:
                exch_pos_gross_usd += abs(pv)
            else:
                spec = state_assets.get(a.upper())
                px_ref = (
                    float(spec.mark_px)
                    if (spec is not None and math.isfinite(spec.mark_px) and spec.mark_px > 0)
                    else _f(p.get("entry_px"), 0.0)
                )
                if math.isfinite(px_ref) and px_ref > 0:
                    exch_pos_gross_usd += szi * px_ref
        exch_tot_ntl = abs(_f(getattr(acct, "total_ntl_usd", 0.0), 0.0))
        gross_notional_usd = max(ledger_gross_usd, exch_pos_gross_usd, exch_tot_ntl)
        eff_tol = max(float(equity_tol_usd), 0.002 * gross_notional_usd)

        pos_drift: dict[str, dict] = {}
        for a in sorted(set(ledger_qty) | set(exch_qty)):
            lq = ledger_qty.get(a, 0.0)
            eq_q = exch_qty.get(a, 0.0)
            denom = max(abs(lq), abs(eq_q), 1e-12)
            diff_pct = abs(lq - eq_q) / denom * 100.0
            if abs(lq - eq_q) > 1e-9 and diff_pct > qty_tol_pct:
                pos_drift[a] = {"ledger": lq, "exchange": eq_q, "diff_pct": round(diff_pct, 2)}

        orphan_orders = 0
        for oo in acct.open_orders:
            cid = str(oo.get("cloid") or "").lower()
            if not cid or cid not in known_cloids:
                orphan_orders += 1

        eq_gap = float(acct.equity_usd - ledger_eq)
        ok = (
            math.isfinite(eq_gap)
            and (not pos_drift)
            and (not duplicate_assets)
            and (orphan_orders == 0)
            and (abs(eq_gap) <= eff_tol)
        )

        conn.execute(
            """INSERT INTO hl_reconcile_events (
                book, ok, equity_gap_usd, exchange_equity_usd, ledger_equity_usd, orphan_orders, pos_drift, detail
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                book, ok, eq_gap if math.isfinite(eq_gap) else None,
                acct.equity_usd if math.isfinite(acct.equity_usd) else None,
                ledger_eq if math.isfinite(ledger_eq) else None, orphan_orders,
                json.dumps(pos_drift),
                json.dumps({
                    "open_orders": len(acct.open_orders),
                    "duplicate_assets": duplicate_assets,
                    "fetched_fresh": bool(state is None or fetch_fresh),
                    "gross_notional_usd": round(gross_notional_usd, 2),
                    "eff_equity_tol_usd": round(eff_tol, 4),
                }),
            ),
        )
        if not ok and pause_on_drift:
            msg = (
                f"HL reconcile drift: gap=${eq_gap:+.2f} (tol=${eff_tol:.2f}), "
                f"pos_drift={list(pos_drift)}, dup={duplicate_assets}, orphans={orphan_orders}"
            )
            log.error(msg)
            rails.pause_entries(conn, msg, circuit_id=rails.HYPERLIQUID_CIRCUIT)
    return {
        "ok": ok,
        "skipped": False,
        "equity_gap_usd": round(eq_gap, 4) if math.isfinite(eq_gap) else None,
        "eff_equity_tol_usd": round(eff_tol, 4),
        "gross_notional_usd": round(gross_notional_usd, 2),
        "exchange_equity_usd": round(acct.equity_usd, 4) if math.isfinite(acct.equity_usd) else None,
        "ledger_equity_usd": round(ledger_eq, 4) if math.isfinite(ledger_eq) else None,
        "pos_drift": pos_drift,
        "duplicate_assets": duplicate_assets,
        "orphan_orders": orphan_orders,
    }
