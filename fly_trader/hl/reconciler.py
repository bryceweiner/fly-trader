"""Independent Hyperliquid position, equity & orphan-order reconciler (mirrors Solana/RH drift guards)."""
from __future__ import annotations

import json
import logging
import math

from ..agent import rails
from ..db.connection import transaction
from . import LIVE_BOOK
from .venue import VenueState

log = logging.getLogger(__name__)


def reconcile_live_account(
    state: VenueState,
    *,
    book: str = LIVE_BOOK,
    equity_tol_usd: float = 2.0,
    qty_tol_pct: float = 1.0,
    pause_on_drift: bool = True,
) -> dict:
    """Compare live Hyperliquid ``clearinghouseState`` & ``openOrders`` against ``hl_positions`` / ``hl_order_intents``."""
    acct = state.account
    if not acct.wallet:
        return {"ok": True, "skipped": True, "reason": "HL_WALLET_ADDRESS unset"}

    with transaction() as conn:
        open_pos = conn.execute(
            "SELECT asset, side, qty FROM hl_positions WHERE book = %s AND status = 'open'",
            (book,),
        ).fetchall()
        ledger_qty: dict[str, float] = {}
        for r in open_pos:
            a = r["asset"].upper()
            ledger_qty[a] = ledger_qty.get(a, 0.0) + int(r["side"]) * float(r["qty"])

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
        ok = (not pos_drift) and (orphan_orders == 0) and (abs(eq_gap) <= equity_tol_usd)

        conn.execute(
            """INSERT INTO hl_reconcile_events (
                book, ok, equity_gap_usd, exchange_equity_usd, ledger_equity_usd, orphan_orders, pos_drift, detail
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                book, ok, eq_gap, acct.equity_usd, ledger_eq, orphan_orders,
                json.dumps(pos_drift), json.dumps({"open_orders": len(acct.open_orders)}),
            ),
        )
        if not ok and pause_on_drift:
            msg = f"HL reconcile drift: gap=${eq_gap:+.2f}, pos_drift={list(pos_drift)}, orphans={orphan_orders}"
            log.error(msg)
            rails.pause_entries(conn, msg, circuit_id=rails.HYPERLIQUID_CIRCUIT)
    return {
        "ok": ok,
        "skipped": False,
        "equity_gap_usd": round(eq_gap, 4),
        "exchange_equity_usd": round(acct.equity_usd, 4),
        "ledger_equity_usd": round(ledger_eq, 4),
        "pos_drift": pos_drift,
        "orphan_orders": orphan_orders,
    }
