"""The live RH Spot book's accounting (book ``live_rh_spot``, circuit ``RH_SPOT_CIRCUIT`` = 6, amounts in ETH).

Exact mirror of ``rh/accounting.py`` scoped strictly to ``rh_spot_intents``, ``rh_spot_txs``, ``rh_spot_legs``,
``rh_spot_base_lots``, ``rh_spot_wallet_flows``, and ``rh_spot_wallet_marks``. Reconciler pauses Circuit 6 (and trips
Circuit 6's kill switch on unexplained outbound) and never touches Circuit 3.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta

from ..db.apilog import record_event
from ..execution import ledger
from ..market.exit_cost import PONS_LABEL, PONS_MULTIHOP_LABEL, exit_cost_fraction
from ..markets import RH_SPOT_CIRCUIT
from .accounting import (
    DUST_ETH,
    NATIVE,
    NATIVE_ZERO,
    TRANSFER,
    WEI,
    _db_now,
    _decimals,
    base_mark,
    transfer_delta,
)

log = logging.getLogger(__name__)
BOOK = "live_rh_spot"
CIRCUIT = RH_SPOT_CIRCUIT

__all__ = [
    "BOOK",
    "CIRCUIT",
    "DUST_ETH",
    "NATIVE",
    "NATIVE_ZERO",
    "PONS_LABEL",
    "PONS_MULTIHOP_LABEL",
    "TRANSFER",
    "WEI",
    "_db_now",
    "_decimals",
    "aborted_beside",
    "add_leg",
    "base_mark",
    "book_buy",
    "book_sell",
    "book_sweep",
    "booked_native_since",
    "charge_gas",
    "consume_lot",
    "exit_cost_fraction",
    "intent_gas_wei",
    "ledger",
    "liquidate_lot",
    "open_lot",
    "open_lots",
    "reconcile",
    "transfer_delta",
    "wealth",
]


def intent_gas_wei(conn, intent_id: int) -> int:
    r = conn.execute(
        "SELECT COALESCE(sum(fee_wei), 0) AS g FROM rh_spot_txs WHERE intent_id = %s AND fee_wei IS NOT NULL",
        (intent_id,),
    ).fetchone()
    return int(r["g"])


def add_leg(conn, *, intent_id: int, tx_id: int | None, position_id: int | None, leg_no: int, asset_in: str, asset_out: str,
            amount_in: int, amount_out: int, eth_in: float | None, eth_out: float | None, verified_by: str = "balance_delta") -> None:
    conn.execute(
        "INSERT INTO rh_spot_legs (intent_id, tx_id, position_id, leg_no, asset_in, asset_out, amount_in_raw, amount_out_raw, eth_in, eth_out, verified_by) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (intent_id, tx_id, position_id, leg_no, asset_in, asset_out, int(amount_in), int(amount_out), eth_in, eth_out, verified_by),
    )


# ---- positions
def aborted_beside(conn, *, intent_id: int, token: str, pool: str | None, quote_asset: str | None, cost: float, gas: float, ts: datetime,
                   decision_id: int | None, strategy: str | None) -> int:
    r = conn.execute(
        """INSERT INTO positions (book, mint, pool, opened_at, closed_at, entry_decision_id, qty, cost_sol, entry_price, exit_price, realized_sol,
             fees_sol, status, forced_exit_kind, strategy, chain, quote_asset, gas_q)
           VALUES (%s,%s,%s,%s,%s,%s,0,%s,0,0,%s,%s,'closed','aborted',%s,'rh',%s,%s) RETURNING id""",
        (BOOK, token, pool, ts, ts, decision_id, cost, -cost, gas, strategy, quote_asset, gas),
    ).fetchone()
    conn.execute("UPDATE rh_spot_intents SET position_id = %s WHERE id = %s", (int(r["id"]), intent_id))
    conn.execute("UPDATE rh_spot_legs SET position_id = %s WHERE intent_id = %s", (int(r["id"]), intent_id))
    return int(r["id"])


def book_buy(conn, *, intent_id: int, token: str, pool: str | None, quote_asset: str, eth_spent_wei: int, tokens_raw: int, decision_id: int | None,
             ts: datetime, hold_s: float | None, strategy: str | None, lot_basis_eth: float = 0.0, decimals: int = 18,
             add: bool = False) -> tuple[int, float]:
    gas = intent_gas_wei(conn, intent_id)
    spent = eth_spent_wei / WEI + lot_basis_eth
    cost = spent + gas / WEI
    if tokens_raw <= 0 and add:
        return aborted_beside(
            conn, intent_id=intent_id, token=token, pool=pool, quote_asset=quote_asset,
            cost=cost, gas=gas / WEI, ts=ts, decision_id=decision_id, strategy=strategy,
        ), -cost
    if tokens_raw <= 0:
        pid = ledger.open_position(
            conn, book=BOOK, mint=token, pool=pool, qty_raw=0, cost_sol=cost, entry_price=0.0,
            decision_id=decision_id, fees_sol=gas / WEI, ts=ts, hold_s=hold_s, strategy=strategy,
        )
        conn.execute("UPDATE positions SET quote_asset = %s, gas_q = %s WHERE id = %s", (quote_asset, gas / WEI, pid))
        realized = ledger.close_position(
            conn, position_id=pid, exit_price=0.0, proceeds_sol=0.0, fees_sol=0.0,
            decision_id=None, forced_kind="aborted", ts=ts,
        )
        return pid, float(realized or -cost)
    price = spent / (tokens_raw / 10 ** decimals)
    pid = ledger.open_position(
        conn, book=BOOK, mint=token, pool=pool, qty_raw=tokens_raw, cost_sol=cost, entry_price=price,
        decision_id=decision_id, fees_sol=gas / WEI, ts=ts, hold_s=None if add else hold_s,
        strategy=strategy, add_hold_s=hold_s if add else None,
    )
    if add:
        conn.execute("UPDATE positions SET gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s", (gas / WEI, pid))
    else:
        conn.execute("UPDATE positions SET quote_asset = %s, gas_q = %s WHERE id = %s", (quote_asset, gas / WEI, pid))
    conn.execute("UPDATE rh_spot_intents SET position_id = %s WHERE id = %s", (pid, intent_id))
    conn.execute("UPDATE rh_spot_legs SET position_id = %s WHERE intent_id = %s", (pid, intent_id))
    return pid, 0.0


def book_sell(conn, *, intent_id: int, position: dict, eth_in_wei: int, tokens_sold_raw: int, decision_id: int | None, ts: datetime,
              forced_kind: str | None = None, lot_value_eth: float = 0.0) -> float | None:
    gas = intent_gas_wei(conn, intent_id)
    proceeds = eth_in_wei / WEI + lot_value_eth - gas / WEI
    qty = int(position["qty"])
    dec = int(position.get("decimals") or 18)
    conn.execute("UPDATE positions SET gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s", (gas / WEI, int(position["id"])))
    conn.execute("UPDATE rh_spot_intents SET position_id = %s WHERE id = %s", (int(position["id"]), intent_id))
    if tokens_sold_raw <= 0:
        conn.execute(
            "UPDATE positions SET cost_sol = cost_sol + %s, fees_sol = fees_sol + %s WHERE id = %s AND status = 'open'",
            (gas / WEI, gas / WEI, int(position["id"])),
        )
        return -gas / WEI
    px = (eth_in_wei / WEI + lot_value_eth) / (tokens_sold_raw / 10 ** dec)
    if tokens_sold_raw < qty:
        frac = tokens_sold_raw / qty
        return ledger.realize_partial(
            conn, position_id=int(position["id"]), qty_raw=tokens_sold_raw,
            cost_part=float(position["cost_sol"]) * frac, proceeds_sol=proceeds,
            fees_sol=gas / WEI, price=px, ts=ts,
        )
    return ledger.close_position(
        conn, position_id=int(position["id"]), exit_price=px, proceeds_sol=proceeds,
        fees_sol=gas / WEI, decision_id=decision_id, forced_kind=forced_kind, ts=ts,
    )


def book_sweep(conn, *, intent_id: int, position_id: int, eth_in_wei: int, lot_value_eth: float = 0.0) -> float:
    gas = intent_gas_wei(conn, intent_id)
    proceeds = eth_in_wei / WEI + lot_value_eth - gas / WEI
    ledger.credit(conn, position_id, proceeds)
    conn.execute("UPDATE positions SET gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s", (gas / WEI, position_id))
    conn.execute("UPDATE rh_spot_intents SET position_id = %s WHERE id = %s", (position_id, intent_id))
    conn.execute("UPDATE rh_spot_legs SET position_id = %s WHERE intent_id = %s", (position_id, intent_id))
    return proceeds


def charge_gas(conn, intent_id: int, position_id: int | None) -> float:
    gas = intent_gas_wei(conn, intent_id) / WEI
    if gas <= 0:
        return 0.0
    if position_id is not None:
        conn.execute(
            "UPDATE positions SET cost_sol = cost_sol + %s, fees_sol = fees_sol + %s, gas_q = COALESCE(gas_q, 0) + %s, "
            "realized_sol = CASE WHEN status = 'closed' THEN COALESCE(realized_sol, 0) - %s ELSE realized_sol END WHERE id = %s",
            (gas, gas, gas, gas, position_id),
        )
        return gas
    it = conn.execute("SELECT token, decision_id, kind FROM rh_spot_intents WHERE id = %s", (intent_id,)).fetchone()
    dead = ledger.last_dead_bag(conn, BOOK, it["token"]) if it and it["kind"] == "sweep" and it["token"] else None
    if dead is not None:
        ledger.credit(conn, dead, -gas)
        conn.execute("UPDATE positions SET fees_sol = fees_sol + %s, gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s", (gas, gas, dead))
        conn.execute("UPDATE rh_spot_intents SET position_id = %s WHERE id = %s", (dead, intent_id))
        return gas
    now = _db_now(conn)
    if it and it["token"] and conn.execute(
        "SELECT 1 FROM positions WHERE book = %s AND mint = %s AND status = 'open'", (BOOK, it["token"])
    ).fetchone():
        aborted_beside(
            conn, intent_id=intent_id, token=it["token"], pool=None, quote_asset=None,
            cost=gas, gas=gas, ts=now, decision_id=it["decision_id"], strategy=None,
        )
        return gas
    pid = ledger.open_position(
        conn, book=BOOK, mint=(it["token"] if it and it["token"] else "gas"), pool=None, qty_raw=0,
        cost_sol=gas, entry_price=0.0, decision_id=None, fees_sol=gas, ts=now,
    )
    conn.execute("UPDATE positions SET gas_q = %s WHERE id = %s", (gas, pid))
    ledger.close_position(
        conn, position_id=pid, exit_price=0.0, proceeds_sol=0.0, fees_sol=0.0,
        decision_id=None, forced_kind="aborted", ts=now,
    )
    return gas


# ---- base lots
def open_lot(conn, *, asset: str, qty_raw: int, basis_eth: float, source: str, position_id: int | None = None, intent_id: int | None = None) -> int:
    return int(conn.execute(
        "INSERT INTO rh_spot_base_lots (asset, qty_raw, basis_eth, position_id, intent_id, source) VALUES (%s,%s,%s,%s,%s,%s) RETURNING id",
        (asset.lower(), int(qty_raw), float(basis_eth), position_id, intent_id, source),
    ).fetchone()["id"])


def consume_lot(conn, lot_id: int, position_id: int | None) -> float:
    r = conn.execute(
        "UPDATE rh_spot_base_lots SET status = 'consumed', position_id = COALESCE(%s, position_id), closed_at = now() "
        "WHERE id = %s AND status = 'open' RETURNING basis_eth",
        (position_id, lot_id),
    ).fetchone()
    return float(r["basis_eth"]) if r else 0.0


def liquidate_lot(conn, lot_id: int, proceeds_eth: float, fee_eth: float) -> float:
    r = conn.execute(
        "UPDATE rh_spot_base_lots SET status = 'liquidated', proceeds_eth = %s, fee_eth = %s, closed_at = now() "
        "WHERE id = %s AND status = 'open' RETURNING basis_eth, position_id",
        (proceeds_eth, fee_eth, lot_id),
    ).fetchone()
    if r is None:
        return 0.0
    diff = proceeds_eth - fee_eth - float(r["basis_eth"])
    if r["position_id"] is not None:
        conn.execute(
            "UPDATE positions SET realized_sol = COALESCE(realized_sol, 0) + %s, gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s",
            (diff, fee_eth, r["position_id"]),
        )
    return diff


def open_lots(conn) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM rh_spot_base_lots WHERE status = 'open' ORDER BY id").fetchall()]


# ---- wealth
def wealth(conn, native_wei: int, reserved_wei: int, prices: dict, resqs, fees) -> dict:
    rq = resqs.get if isinstance(resqs, dict) else resqs
    fee = fees.get if isinstance(fees, dict) else fees
    gross_v = exit_cost = exposure = 0.0
    n = 0
    for p in ledger.open_positions(conn, BOOK):
        px = prices.get(p["mint"]) or float(p.get("last_mark_price") or p["entry_price"] or 0.0)
        g = int(p["qty"]) / 10 ** int(p.get("decimals") or 18) * px
        gross_v += g
        exposure += float(p["cost_sol"])
        n += 1
        label = PONS_LABEL if (p.get("quote_asset") or NATIVE_ZERO) in (NATIVE_ZERO, NATIVE) else PONS_MULTIHOP_LABEL
        exit_cost += g * exit_cost_fraction(g, rq(p["mint"]), None, label, fee(p["mint"]))
    lots_v = 0.0
    stale_lots: list[str] = []
    for lot in open_lots(conn):
        dec = _decimals(conn, lot["asset"])
        mark, is_stale = base_mark(conn, lot["asset"])
        if is_stale or mark is None:
            stale_lots.append(lot["asset"])
            log.warning("rh_spot wealth: stale/missing base mark for open lot %s (%s); marking conservatively at 0", lot["id"], lot["asset"])
            continue
        lots_v += int(lot["qty_raw"]) / 10 ** dec * mark
    native = native_wei / WEI
    reserved = reserved_wei / WEI
    return {
        "native": native,
        "reserved": reserved,
        "positions": gross_v - exit_cost,
        "exit_cost": exit_cost,
        "lots": lots_v,
        "exposure": exposure,
        "n_open": n,
        "wealth": native - reserved + gross_v - exit_cost + lots_v,
        "stale": bool(stale_lots),
        "stale_lots": stale_lots,
    }


# ---- reconciliation
def booked_native_since(conn, since: datetime) -> int:
    legs = conn.execute(
        "SELECT COALESCE(sum(CASE WHEN asset_out = %s THEN amount_out_raw ELSE 0 END), 0) - "
        "COALESCE(sum(CASE WHEN asset_in = %s THEN amount_in_raw ELSE 0 END), 0) AS d FROM rh_spot_legs WHERE ts > %s",
        (NATIVE, NATIVE, since),
    ).fetchone()["d"]
    gas = conn.execute(
        "SELECT COALESCE(sum(fee_wei), 0) AS g FROM rh_spot_txs WHERE fee_wei IS NOT NULL AND fee_at > %s",
        (since,),
    ).fetchone()["g"]
    flows = conn.execute(
        "SELECT COALESCE(sum(CASE WHEN direction = 'in' THEN wei ELSE -wei END), 0) AS f FROM rh_spot_wallet_flows "
        "WHERE ts > %s AND kind <> 'unknown_outbound' AND kind <> 'unexplained_in' AND status <> 'failed'",
        (since,),
    ).fetchone()["f"]
    return int(legs) - int(gas) + int(flows)


def reconcile(conn, wallet, now: datetime | None = None) -> dict:
    """Chain vs ``rh_spot_*`` books. Pauses Circuit 6 (and trips Circuit 6 kill switch on unexplained outbound).
    Never touches Circuit 3."""
    now = now or _db_now(conn)
    before = now - timedelta(microseconds=1)
    pending_flows = int(conn.execute(
        "SELECT count(*) AS n FROM rh_spot_wallet_flows WHERE status = 'pending'"
    ).fetchone()["n"])
    w_addr = (getattr(wallet, "address", None) or "").strip().lower()
    if w_addr:
        pending_txs = int(conn.execute(
            "SELECT count(*) AS n FROM rh_spot_txs "
            "WHERE lower(from_addr) = %s AND status IN ('signed', 'sent', 'broadcast_unknown') AND applied_at IS NULL",
            (w_addr,),
        ).fetchone()["n"])
    else:
        pending_txs = int(conn.execute(
            "SELECT count(*) AS n FROM rh_spot_txs "
            "WHERE status IN ('signed', 'sent', 'broadcast_unknown') AND applied_at IS NULL"
        ).fetchone()["n"])
    if pending_flows > 0 or pending_txs > 0:
        log.info("rh_spot reconcile deferred: %d pending flow(s), %d unsettled tx(s)", pending_flows, pending_txs)
        native = wallet.balance()
        return {
            "ok": True, "skipped": "pending_tx",
            "pending_flows": pending_flows, "pending_txs": pending_txs,
            "native_gap_eth": 0.0, "token_gaps": [], "native_eth": native / WEI,
        }
    native = wallet.balance()
    gaps = []
    held: dict[str, int] = {}
    for p in ledger.open_positions(conn, BOOK):
        held[p["mint"].lower()] = held.get(p["mint"].lower(), 0) + int(p["qty"])
    for lot in open_lots(conn):
        if lot["asset"] != NATIVE:
            held[lot["asset"]] = held.get(lot["asset"], 0) + int(lot["qty_raw"])
    for token, want in held.items():
        have = wallet.balance_of(token)
        if have < want:
            gaps.append({"token": token, "books": want, "chain": have})
    last = conn.execute("SELECT ts, native_wei FROM rh_spot_wallet_marks ORDER BY ts DESC LIMIT 1").fetchone()
    gap_eth = 0.0
    if last is None:
        conn.execute(
            "INSERT INTO rh_spot_wallet_flows (ts, direction, kind, wei, note) VALUES (%s, 'in', 'deposit', %s, 'reconciler: opening balance')",
            (before, native),
        )
    elif last["native_wei"] is not None:
        expected = int(last["native_wei"]) + booked_native_since(conn, last["ts"])
        gap_eth = (native - expected) / WEI
        if gap_eth > DUST_ETH:
            conn.execute(
                "INSERT INTO rh_spot_wallet_flows (ts, direction, kind, wei, note) VALUES (%s, 'in', 'deposit', %s, 'reconciler: unexplained increase')",
                (before, native - expected),
            )
        elif gap_eth < -DUST_ETH:
            conn.execute(
                "INSERT INTO rh_spot_wallet_flows (ts, direction, kind, wei, note) VALUES (%s, 'out', 'unknown_outbound', %s, 'reconciler')",
                (before, expected - native),
            )
    ok = not gaps and gap_eth >= -DUST_ETH
    conn.execute(
        "INSERT INTO rh_spot_wallet_marks (ts, native_wei, consistent) VALUES (%s, %s, %s) ON CONFLICT (ts) DO NOTHING",
        (now, native, ok),
    )
    if not ok:
        detail = {"token_gaps": gaps, "native_gap_eth": gap_eth}
        conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (CIRCUIT,))
        conn.execute("UPDATE circuit_state SET entries_paused = true, updated_at = now() WHERE id = %s", (CIRCUIT,))
        if gap_eth < -DUST_ETH:
            conn.execute(
                "UPDATE circuit_state SET kill_switch = true, kill_kind = 'reconcile', kill_reason = %s, updated_at = now() WHERE id = %s",
                (f"{-gap_eth:.6f} ETH left the RH Spot wallet unexplained", CIRCUIT),
            )
        conn.execute(
            "INSERT INTO circuit_events (kind, detail) VALUES ('rh_spot_reconcile', %s)",
            (json.dumps({**detail, "circuit": CIRCUIT}, default=str),),
        )
        record_event("error", "rh_spot_live", "RH Spot wallet does not match the books: entries paused", detail)
    return {"ok": ok, "native_gap_eth": gap_eth, "token_gaps": gaps, "native_eth": native / WEI}
