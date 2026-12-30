"""The live fly ticker: the newest things the flies did, across chains — buys, sells, already-held skips and picks not
taken on the fly books, and the bot wallets' live trades and fills. The Overview card lists them; every page toasts the
new live-money ones (console/src/fly/Ticker.tsx)."""
from __future__ import annotations

from datetime import datetime

from ... import markets
from ...db.queries import q, q1
from ...logging_setup import scrub
from ..hub import topic
from ..state import labels

N = 60
FLY_KINDS = ["fly_enter", "fly_add", "fly_exit", "fly_rh_enter", "fly_rh_add", "fly_rh_exit", "fly_ely_enter", "fly_ely_add", "fly_ely_exit", "blocked"]


RAIL_TEXT = {"held": "already holding it", "filtered": "a filter said no", "paper_fill": "the simulated fill failed",
             "crashed": "sold in a crash within the hour"}


def is_held(kind: str, rail: str | None) -> bool:
    """Whether a blocked decision is simply a duplicate-buy skip because the book already holds the position."""
    return kind == "blocked" and (rail or "") == "held"


def held_why(reason: str | None) -> str:
    """Clear explanation for a ``rail == 'held'`` skip, replacing misleading 'pick not taken' phrasing."""
    clean = scrub(reason).strip() if reason else ""
    if not clean or "pick not taken" in clean.lower():
        return "already holding this position (duplicate buy skipped)"
    return clean if "hold" in clean.lower() else f"already holding ({clean})"


def action_of(kind: str, rail: str | None = None) -> str:
    """A decision kind as a verb: bought / added / sold / already held / not taken."""
    if is_held(kind, rail):
        return "already held"
    return ("bought" if kind.endswith("_enter") or kind == "enter"
            else "added" if kind.endswith("_add") or kind == "add"
            else "sold" if kind.endswith("_exit") or kind == "exit"
            else "not taken" if kind == "blocked" else kind)


def actor_of(kind: str, book: str | None) -> str:
    """Who decided: the live mirror (a live book), the fly, or the selector."""
    b = book or ""
    if b.startswith("live"):
        return "live"
    if kind.startswith("selector") or b.endswith("selector"):
        return "selector"
    return "fly"


def _ms(ts: datetime) -> float:
    return ts.timestamp()


def _num(v, nd: int) -> str:
    return "—" if v is None else f"{float(v):,.{nd}f}"


def memecoin_items(fly_books: list[str], live_books: list[str]) -> list[dict]:
    books = fly_books + live_books; out = []
    dec = q("""SELECT id, ts, kind, mint, m_hat, size_sol, rail, reason, COALESCE(detail->>'book', book_targets[1]) AS book, detail->>'strategy' AS strategy
               FROM decisions WHERE kind = ANY(%s) AND (detail->>'book' = ANY(%s) OR book_targets && %s::text[]) ORDER BY id DESC LIMIT %s""",
            (FLY_KINDS, books, books, N))
    fills = q("SELECT id, ts, book, side, mint, sol_delta_lamports, price_sol, fee_lamports, verified_by, signature FROM fills WHERE book = ANY(%s) ORDER BY id DESC LIMIT %s",
              (books, N))
    names = labels([r["mint"] for r in dec] + [r["mint"] for r in fills])
    for r in dec:
        m = markets.for_book(r["book"] or ""); live = (r["book"] or "").startswith("live"); act = action_of(r["kind"], r["rail"])
        size = float(r["size_sol"]) if r["size_sol"] is not None else None
        if act in ("bought", "added"):
            detail = f"{_num(size, 4)} {m.unit}" + (f" — {r['reason']}" if r["reason"] else "")
        elif act == "sold":
            detail = f"cost {_num(size, 4)} {m.unit}" + (f" — {r['reason']}" if r["reason"] else "")
        elif act == "already held":
            detail = held_why(r["reason"]) + (f" (score {float(r['m_hat']):.3f})" if r["m_hat"] is not None else "")
        else:
            why = RAIL_TEXT.get(r["rail"] or "", r["rail"] or "")
            reason = scrub(r["reason"]) if r["reason"] else ""
            detail = why + (f": {reason}" if reason and "pick not taken" not in reason else "")
            if r["m_hat"] is not None:
                detail += f" (score {float(r['m_hat']):.3f})"
        who = "Live" if live else "Fly"
        text = (f"{who} skipped duplicate buy of {names.get(r['mint'], r['mint'])} on {m.name}: {detail.strip()}"
                if act == "already held"
                else f"{who} {act} {names.get(r['mint'], r['mint'])} on {m.name}: {detail.strip()}")
        out.append({"id": f"d:{r['id']}", "ts": r["ts"], "chain": m.chain, "book": r["book"], "kind": r["kind"], "action": act,
                    "side": "buy" if act in ("bought", "added") else "sell" if act == "sold" else None, "mint": r["mint"], "ticker": None,
                    "token": names.get(r["mint"], (r["mint"] or "")[:6]), "size": size, "unit": m.unit, "price": None, "live": live,
                    "strategy": r["strategy"], "detail": detail.strip(), "text": text})
    for r in fills:
        m = markets.for_book(r["book"]); live = r["book"].startswith("live"); amt = abs((r["sol_delta_lamports"] or 0) / 1e9)
        src = "simulated" if r["verified_by"] == "model" else r["verified_by"] or ""
        detail = f"{'bought' if r['side'] == 'buy' else 'sold'} for {_num(amt, 4)} {m.unit}" + (f" at {float(r['price_sol']):.3e}" if r["price_sol"] else "") + (f" · {src}" if src else "")
        out.append({"id": f"f:{r['id']}", "ts": r["ts"], "chain": m.chain, "book": r["book"], "kind": "fill", "action": "fill", "side": r["side"], "mint": r["mint"],
                    "ticker": None, "token": names.get(r["mint"], (r["mint"] or "")[:6]), "size": amt, "unit": m.unit, "price": r["price_sol"], "live": live,
                    "strategy": None, "detail": detail, "signature": r["signature"],
                    "text": f"{'LIVE fill' if live else 'Paper fill'} on {m.name}: {names.get(r['mint'], r['mint'])} {detail}"})
    return out


def _evm_table_exists(name: str) -> bool:
    r = q1("SELECT to_regclass(%s) AS t", (name,))
    return bool(r and r.get("t"))


def evm_live_fills(
    spec,
    *,
    book: str | None = None,
    token: str | None = None,
    limit: int = N,
    statuses: tuple[str, ...] | None = None,
) -> list[dict]:
    """Query live EVM swap fills from ``{prefix}_txs JOIN {prefix}_intents`` (with optional ``{prefix}_legs`` native
    amounts and ``fee_wei`` gas). Shared single source of truth across ticker, notifications, trades.fills, and
    inspector.token. Returns ``[]`` gracefully when the EVM ledger tables do not exist."""
    txs_tbl = spec.t("txs")
    intents_tbl = spec.t("intents")
    legs_tbl = spec.t("legs")
    if not (_evm_table_exists(txs_tbl) and _evm_table_exists(intents_tbl)):
        return []
    has_legs = _evm_table_exists(legs_tbl)
    u_col = spec.u
    target_book = book or spec.market.live_book
    clauses = ["t.kind = 'swap'", "i.book = %s"]
    args: list = [target_book]
    if token is not None:
        clauses.append("lower(i.token) = lower(%s)")
        args.append(token)
    if statuses:
        clauses.append("t.status = ANY(%s)")
        args.append(list(statuses))
    args.append(int(limit))
    if has_legs:
        leg_join = (
            f"LEFT JOIN LATERAL ("
            f"SELECT sum({u_col}_in) AS native_in, sum({u_col}_out) AS native_out, "
            f"(array_agg(verified_by ORDER BY leg_no DESC))[1] AS verified_by "
            f"FROM {legs_tbl} l WHERE l.tx_id = t.id) lg ON true"
        )
        leg_cols = "lg.native_in, lg.native_out, lg.verified_by"
    else:
        leg_join = ""
        leg_cols = "NULL::double precision AS native_in, NULL::double precision AS native_out, NULL::text AS verified_by"
    rows = q(
        f"""SELECT t.id, COALESCE(t.applied_at, t.created_at) AS ts, t.status, t.hash, t.fee_wei, t.value_wei, t.router,
                   i.kind, i.token, i.book, {leg_cols}
            FROM {txs_tbl} t
            JOIN {intents_tbl} i ON i.id = t.intent_id
            {leg_join}
            WHERE {' AND '.join(clauses)}
            ORDER BY t.id DESC LIMIT %s""",
        tuple(args),
    )
    out = []
    for r in rows:
        side = "buy" if r["kind"] == "buy" else "sell"
        nat_in = float(r["native_in"]) if r.get("native_in") is not None else None
        nat_out = float(r["native_out"]) if r.get("native_out") is not None else None
        if side == "buy":
            if nat_in is not None:
                amt = -abs(nat_in)
            elif r.get("value_wei") is not None and int(r["value_wei"]) > 0:
                amt = -(int(r["value_wei"]) / 1e18)
            else:
                amt = 0.0
        else:
            amt = abs(nat_out) if nat_out is not None else 0.0
        fee = (int(r["fee_wei"]) / 1e18) if r.get("fee_wei") is not None else 0.0
        src = r.get("verified_by") or r.get("router") or (r.get("status") or "").replace("_", " ")
        out.append({
            "id": int(r["id"]),
            "ts": r["ts"],
            "book": r["book"],
            "chain": spec.chain,
            "scope": spec.scope,
            "unit": spec.market.unit,
            "side": side,
            "kind": r["kind"],
            "status": r["status"],
            "mint": r["token"],
            "amount": amt,
            "fee": fee,
            "source": src,
            "signature": r["hash"],
            "url": spec.explorer_url("tx", r["hash"]) if r.get("hash") else None,
        })
    return out


def evm_live_items(market: markets.MarketSpec) -> list[dict]:
    """One EVM chain's live swaps ({prefix}_txs through {prefix}_intents): their trades leave no ``fills`` rows."""
    from ... import evm
    rows = evm_live_fills(evm.spec_for(market.chain), book=market.live_book, limit=N)
    names = labels([r["mint"] for r in rows if r.get("mint")]); out = []
    id_pfx = "r" if market.chain == "rh" else market.chain[0]
    for r in rows:
        tok = r["mint"] or ""
        detail = f"{r['kind']} swap {(r['status'] or '').replace('_', ' ')}"
        size = abs(r["amount"]) if r["amount"] else None
        out.append({"id": f"{id_pfx}:{r['id']}", "ts": r["ts"], "chain": market.chain, "book": r["book"], "kind": f"{market.chain}_swap", "action": "fill", "side": r["side"], "mint": r["mint"],
                    "ticker": None, "token": names.get(tok, tok[:6]), "size": size, "unit": market.unit, "price": None, "live": True,
                    "strategy": None, "detail": detail, "signature": r["signature"], "text": f"LIVE on {market.name}: {names.get(tok, tok)} {detail}"})
    return out


def rh_live_items(live_book: str) -> list[dict]:
    """The Robinhood Chain live book's swaps (rh_txs through their intents): its trades leave no ``fills`` rows."""
    return evm_live_items(markets.RH)


@topic("ticker.recent", every=2)
def recent(params: dict) -> dict:
    """The newest ``N`` fly events, newest first; ids are stable ("d:<decision>", "f:<fill>", "r:<rh tx>", "e:<ely tx>")."""
    ms = markets.enabled()
    items = memecoin_items([m.fly_book for m in ms], [m.live_book for m in ms])
    for m in ms:
        if m.chain != "sol":
            items += evm_live_items(m)
    items.sort(key=lambda r: (_ms(r["ts"]), r["id"]), reverse=True)
    return {"items": items[:N], "kalshi": False, "chains": [m.chain for m in ms]}
