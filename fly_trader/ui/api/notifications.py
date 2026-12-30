"""The notifications bell: what an operator should not miss — warnings and errors from the event log, the rails' circuit
events (kill switch and breaker trips, halts, pauses, resets) and every live-money fill — as one newest-first list."""
from __future__ import annotations

from ... import markets
from ...agent import rails
from ...db.queries import q
from ...logging_setup import scrub
from ..hub import topic
from ..state import kalshi_enabled, labels  # noqa: F401  (kalshi_enabled kept imported for backwards-compat test patches)
from .ticker import evm_live_fills

N_EVENTS, N_CIRCUIT, N_FILLS = 50, 30, 30
CIRCUIT = {
    rails.SOLANA_CIRCUIT: "Solana",
    rails.KALSHI_CIRCUIT: "Kalshi",
    rails.RH_CIRCUIT: "Robinhood Chain",
    rails.ELY_CIRCUIT: "Elysium",
    rails.HYPERLIQUID_CIRCUIT: "Hyperliquid",
    rails.RH_SPOT_CIRCUIT: "Robinhood Chain — Spot",
    rails.HL_SPOT_CIRCUIT: "Hyperliquid — Spot",
}


def _circuit_text(kind: str, d: dict) -> tuple[str, str]:
    """A circuit_events row as (level, sentence)."""
    c = CIRCUIT.get(d.get("circuit"), "Solana" if d.get("circuit") is None else f"circuit {d.get('circuit')}")
    book = d.get("book")
    if kind == "tripped":
        return "error", f"{c} circuit breaker tripped after {d.get('fail_count', '?')} failures: {d.get('reason') or 'no reason recorded'}"
    if kind == "retripped":
        return "error", f"{c} circuit breaker re-tripped after {d.get('fail_count', '?')} failures: {d.get('reason') or 'no reason recorded'}"
    if kind == "rearmed":
        return "info", f"{c} circuit breaker re-armed"
    if kind == "kill_switch":
        return "error", f"{c} kill switch tripped: wealth {float(d['wealth']):.4f} vs peak {float(d['peak']):.4f}; no new entries" if d.get("wealth") is not None \
            else f"{c} kill switch tripped: no new entries"
    if kind == "book_halt":
        return "error", f"{book}: drawdown halt, entries blocked" + (f" (wealth {float(d['wealth']):.4f} vs peak {float(d['peak']):.4f})" if d.get("wealth") is not None else "")
    if kind == "book_resumed":
        return "info", f"{book}: drawdown halt cleared (peak re-based)"
    if kind == "drawdown_policy":
        if d.get("ignore"):
            return "warning", f"{c}: drawdown halt ignored by operator"
        lim = d.get("limit")
        return "info", f"{c}: drawdown halt set to {float(lim) * 100:.1f}%".replace(".0%", "%") if lim is not None else f"{c}: drawdown halt updated"
    if kind == "drawdown_rebase":
        return "info", f"{c}: drawdown peaks re-based"
    if kind == "reset":
        return "info", f"{c} circuit reset" + (", kill switch cleared (peak re-based)" if d.get("kill") else "")
    if kind == "paused":
        return "warning", f"{c}: new entries paused by the operator"
    if kind == "resumed":
        return "info", f"{c}: new entries resumed"
    if kind == "withdrawal":
        return "info", f"{c}: withdrawal recorded; the kill switch's peak is re-based"
    if kind == "training_reset":
        return "info", f"Paper history reset ({d.get('reason') or 'no reason recorded'})"
    if kind == "gap_pause":
        return "warning", f"{c} live mirror paused: the live book drifted from its paper twin" + (f" ({d['arm']} arm)" if d.get("arm") else "")
    if kind == "unknown_fill_pause":
        return "error", f"Unknown live fill ({d.get('side') or '?'} {d.get('mint') or '?'}): live trading paused until checked"
    if kind == "rh_reconcile":
        return "warning", "Robinhood Chain books reconciled against the chain"
    if kind == "rh_spot_reconcile":
        return "warning", "Robinhood Chain — Spot books reconciled against the chain"
    if kind == "ely_reconcile":
        return "warning", "Elysium books reconciled against the chain"
    return "info", f"{c}: {kind.replace('_', ' ')}"


@topic("notifications.recent", every=2)
def recent(params: dict) -> dict:
    items = []
    # warnings and errors; the rails' own (source 'rails') arrive as circuit events below, so they are not listed twice
    for r in q("""SELECT id, ts, level, source, message FROM events WHERE level IN ('warning', 'error') AND COALESCE(source, '') <> 'rails'
                  ORDER BY id DESC LIMIT %s""", (N_EVENTS,)):
        items.append({"id": f"e:{r['id']}", "ts": r["ts"], "level": r["level"], "source": r["source"] or "system", "text": scrub(r["message"])})
    for r in q("SELECT id, ts, kind, detail FROM circuit_events ORDER BY id DESC LIMIT %s", (N_CIRCUIT,)):
        level, text = _circuit_text(r["kind"], r["detail"] if isinstance(r["detail"], dict) else {})
        items.append({"id": f"c:{r['id']}", "ts": r["ts"], "level": level, "source": "rails", "text": scrub(text)})
    fills = q("SELECT id, ts, book, side, mint, sol_delta_lamports, signature FROM fills WHERE book LIKE 'live%%' ORDER BY id DESC LIMIT %s", (N_FILLS,))
    from ... import evm
    from ...evm.spec import rh_spot_spec
    evm_specs = (
        (evm.spec_for("rh"), "Robinhood Chain"),
        (evm.spec_for("ely"), "Elysium"),
        (rh_spot_spec(), "Robinhood Chain — Spot"),
    )
    evm_rows: list[tuple[dict, str]] = []
    for sp, venue in evm_specs:
        for er in evm_live_fills(sp, limit=N_FILLS, statuses=("mined_ok",)):
            evm_rows.append((er, venue))
    names = labels([r["mint"] for r in fills if r.get("mint")] + [er["mint"] for er, _ in evm_rows if er.get("mint")])
    seen_sigs: set[str] = set()
    for r in fills:
        if r.get("signature"):
            seen_sigs.add(str(r["signature"]).lower())
        m = markets.for_book(r["book"]); amt = abs((r["sol_delta_lamports"] or 0) / 1e9)
        venue = "Robinhood Chain — Spot" if r["book"] == "live_rh_spot" else m.name
        items.append({"id": f"f:{r['id']}", "ts": r["ts"], "level": "live", "source": r["book"], "chain": m.chain, "mint": r["mint"],
                      "text": f"Live {'buy' if r['side'] == 'buy' else 'sell'} on {venue}: {names.get(r['mint'], r['mint'])} for {amt:,.4f} {m.unit}"})
    for er, venue in evm_rows:
        sig = er.get("signature")
        if sig and str(sig).lower() in seen_sigs:
            continue
        if sig:
            seen_sigs.add(str(sig).lower())
        tok = er["mint"] or ""
        tok_label = names.get(tok, tok[:6] + "…" if tok else "—")
        amt = abs(float(er["amount"] or 0.0))
        amt_txt = f" for {amt:,.4f} {er['unit']}" if amt > 0 else ""
        items.append({"id": f"evm:{er['scope']}:{er['id']}", "ts": er["ts"], "level": "live", "source": er["book"], "chain": er["chain"], "mint": er["mint"],
                      "signature": sig,
                      "text": f"Live {er['side']} on {venue}: {tok_label}{amt_txt}"})
    items.sort(key=lambda r: (r["ts"].timestamp() if r["ts"] is not None else 0.0, r["id"]), reverse=True)
    return {"items": items}
