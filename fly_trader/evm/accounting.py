"""Live EVM book accounting, wealth mark, and chain reconciler parameterized by ``EvmChainSpec``."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from ..db.apilog import record_event
from ..execution import ledger
from ..market.exit_cost import cost_label, exit_cost_fraction
from . import abi
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
WEI = 10 ** 18
NATIVE_ZERO = "0x" + "00" * 20
TRANSFER = abi.event_topic("Transfer(address,address,uint256)").lower()
DUST_NATIVE = 1e-5


def _addr_topic(a: str) -> str:
    return "0x" + "0" * 24 + a.lower()[2:]


def transfer_delta(receipt: dict | None, token: str, owner: str) -> int:
    if not receipt:
        return 0
    t, me = token.lower(), _addr_topic(owner); n = 0
    for lg in receipt.get("logs") or []:
        tp = [x.lower() for x in lg.get("topics") or []]
        if lg.get("address", "").lower() != t or len(tp) < 3 or tp[0] != TRANSFER:
            continue
        v = int(lg.get("data") or "0x0", 16)
        n += v if tp[2] == me else 0
        n -= v if tp[1] == me else 0
    return n


def intent_gas_wei(conn, spec: EvmChainSpec, intent_id: int) -> int:
    r = conn.execute(f"SELECT COALESCE(sum(fee_wei), 0) AS g FROM {spec.t('txs')} WHERE intent_id = %s AND fee_wei IS NOT NULL", (intent_id,)).fetchone()
    return int(r["g"])


def add_leg(conn, spec: EvmChainSpec, *, intent_id: int, tx_id: int | None, position_id: int | None, leg_no: int, asset_in: str, asset_out: str,
            amount_in: int, amount_out: int, native_in: float | None, native_out: float | None, verified_by: str = "balance_delta") -> None:
    u = spec.u
    conn.execute(f"INSERT INTO {spec.t('legs')} (intent_id, tx_id, position_id, leg_no, asset_in, asset_out, amount_in_raw, amount_out_raw, {u}_in, {u}_out, verified_by) "
                 "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                 (intent_id, tx_id, position_id, leg_no, asset_in, asset_out, int(amount_in), int(amount_out), native_in, native_out, verified_by))


def aborted_beside(conn, spec: EvmChainSpec, *, intent_id: int, token: str, pool: str | None, quote_asset: str | None,
                   cost: float, gas: float, ts: datetime, decision_id: int | None, strategy: str | None) -> int:
    r = conn.execute("""INSERT INTO positions (book, mint, pool, opened_at, closed_at, entry_decision_id, qty, cost_sol, entry_price, exit_price, realized_sol,
                          fees_sol, status, forced_exit_kind, strategy, chain, quote_asset, gas_q)
                        VALUES (%s,%s,%s,%s,%s,%s,0,%s,0,0,%s,%s,'closed','aborted',%s,%s,%s,%s) RETURNING id""",
                     (spec.market.live_book, token, pool, ts, ts, decision_id, cost, -cost, gas, strategy, spec.chain, quote_asset, gas)).fetchone()
    conn.execute(f"UPDATE {spec.t('intents')} SET position_id = %s WHERE id = %s", (int(r["id"]), intent_id))
    conn.execute(f"UPDATE {spec.t('legs')} SET position_id = %s WHERE intent_id = %s", (int(r["id"]), intent_id))
    return int(r["id"])


def book_buy(conn, spec: EvmChainSpec, *, intent_id: int, token: str, pool: str | None, quote_asset: str, native_spent_wei: int, tokens_raw: int,
             decision_id: int | None, ts: datetime, hold_s: float | None, strategy: str | None, lot_basis: float = 0.0, decimals: int = 18,
             add: bool = False) -> tuple[int, float]:
    book = spec.market.live_book
    gas = intent_gas_wei(conn, spec, intent_id)
    spent = native_spent_wei / WEI + lot_basis
    cost = spent + gas / WEI
    if tokens_raw <= 0 and add:
        return aborted_beside(conn, spec, intent_id=intent_id, token=token, pool=pool, quote_asset=quote_asset, cost=cost, gas=gas / WEI, ts=ts,
                              decision_id=decision_id, strategy=strategy), -cost
    if tokens_raw <= 0:
        pid = ledger.open_position(conn, book=book, mint=token, pool=pool, qty_raw=0, cost_sol=cost, entry_price=0.0, decision_id=decision_id,
                                   fees_sol=gas / WEI, ts=ts, hold_s=hold_s, strategy=strategy)
        conn.execute("UPDATE positions SET chain = %s, quote_asset = %s, gas_q = %s WHERE id = %s", (spec.chain, quote_asset, gas / WEI, pid))
        realized = ledger.close_position(conn, position_id=pid, exit_price=0.0, proceeds_sol=0.0, fees_sol=0.0, decision_id=None, forced_kind="aborted", ts=ts)
        return pid, float(realized or -cost)
    price = spent / (tokens_raw / 10 ** decimals)
    pid = ledger.open_position(conn, book=book, mint=token, pool=pool, qty_raw=tokens_raw, cost_sol=cost, entry_price=price, decision_id=decision_id,
                               fees_sol=gas / WEI, ts=ts, hold_s=None if add else hold_s, strategy=strategy, add_hold_s=hold_s if add else None)
    if add:
        conn.execute("UPDATE positions SET gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s", (gas / WEI, pid))
    else:
        conn.execute("UPDATE positions SET chain = %s, quote_asset = %s, gas_q = %s WHERE id = %s", (spec.chain, quote_asset, gas / WEI, pid))
    conn.execute(f"UPDATE {spec.t('intents')} SET position_id = %s WHERE id = %s", (pid, intent_id))
    conn.execute(f"UPDATE {spec.t('legs')} SET position_id = %s WHERE intent_id = %s", (pid, intent_id))
    return pid, 0.0


def book_sell(conn, spec: EvmChainSpec, *, intent_id: int, position: dict, native_in_wei: int, tokens_sold_raw: int, decision_id: int | None,
              ts: datetime, forced_kind: str | None = None, lot_value: float = 0.0) -> float | None:
    gas = intent_gas_wei(conn, spec, intent_id)
    proceeds = native_in_wei / WEI + lot_value - gas / WEI
    qty = int(position["qty"]); dec = int(position.get("decimals") or 18)
    conn.execute("UPDATE positions SET gas_q = gas_q + %s WHERE id = %s", (gas / WEI, int(position["id"])))
    conn.execute(f"UPDATE {spec.t('intents')} SET position_id = %s WHERE id = %s", (int(position["id"]), intent_id))
    if tokens_sold_raw <= 0:
        conn.execute("UPDATE positions SET cost_sol = cost_sol + %s, fees_sol = fees_sol + %s WHERE id = %s AND status = 'open'",
                     (gas / WEI, gas / WEI, int(position["id"])))
        return -gas / WEI
    px = (native_in_wei / WEI + lot_value) / (tokens_sold_raw / 10 ** dec)
    if tokens_sold_raw < qty:
        frac = tokens_sold_raw / qty
        return ledger.realize_partial(conn, position_id=int(position["id"]), qty_raw=tokens_sold_raw, cost_part=float(position["cost_sol"]) * frac,
                                      proceeds_sol=proceeds, fees_sol=gas / WEI, price=px, ts=ts)
    return ledger.close_position(conn, position_id=int(position["id"]), exit_price=px, proceeds_sol=proceeds, fees_sol=gas / WEI,
                                 decision_id=decision_id, forced_kind=forced_kind, ts=ts)


def book_sweep(conn, spec: EvmChainSpec, *, intent_id: int, position_id: int, native_in_wei: int, lot_value: float = 0.0) -> float:
    gas = intent_gas_wei(conn, spec, intent_id)
    proceeds = native_in_wei / WEI + lot_value - gas / WEI
    ledger.credit(conn, position_id, proceeds)
    conn.execute("UPDATE positions SET gas_q = gas_q + %s WHERE id = %s", (gas / WEI, position_id))
    conn.execute(f"UPDATE {spec.t('intents')} SET position_id = %s WHERE id = %s", (position_id, intent_id))
    conn.execute(f"UPDATE {spec.t('legs')} SET position_id = %s WHERE intent_id = %s", (position_id, intent_id))
    return proceeds


def charge_gas(conn, spec: EvmChainSpec, intent_id: int, position_id: int | None) -> float:
    gas = intent_gas_wei(conn, spec, intent_id) / WEI
    if gas <= 0:
        return 0.0
    if position_id is not None:
        conn.execute("UPDATE positions SET cost_sol = cost_sol + %s, fees_sol = fees_sol + %s, gas_q = gas_q + %s, "
                     "realized_sol = CASE WHEN status = 'closed' THEN COALESCE(realized_sol, 0) - %s ELSE realized_sol END WHERE id = %s",
                     (gas, gas, gas, gas, position_id))
        return gas
    it = conn.execute(f"SELECT token, quote_asset, decision_id FROM {spec.t('intents')} WHERE id = %s", (intent_id,)).fetchone()
    if it and it["token"]:
        aborted_beside(conn, spec, intent_id=intent_id, token=it["token"], pool=None, quote_asset=it["quote_asset"],
                       cost=gas, gas=gas, ts=datetime.now(timezone.utc), decision_id=it["decision_id"], strategy=None)
    return gas


def wealth(conn, spec: EvmChainSpec, native_wei: int, reserved_wei: int = 0) -> dict:
    book = spec.market.live_book; u = spec.u; mn_tbl = spec.t("minutes"); m_tbl = spec.t("meta")
    opens = conn.execute("SELECT id, mint, qty, cost_sol, entry_price, quote_asset FROM positions WHERE book = %s AND status = 'open'", (book,)).fetchall()
    pos_val = 0.0; ec_tot = 0.0
    for p in opens:
        r = conn.execute(f"SELECT close, resq_{u} AS rq, fee_rate, quote_class FROM {mn_tbl} WHERE mint = %s ORDER BY ts DESC LIMIT 1", (p["mint"],)).fetchone()
        px = float(r["close"]) if (r and r["close"]) else float(p["entry_price"] or 0.0)
        gross = (int(p["qty"]) / WEI) * px
        qc = (r["quote_class"] if r else None) or (conn.execute(f"SELECT quote_class FROM {m_tbl} WHERE mint = %s", (p["mint"],)).fetchone() or {}).get("quote_class")
        lbl = cost_label(spec.market.program_label, qc)
        ec = exit_cost_fraction(gross, float(r["rq"]) if (r and r["rq"]) else None, None, lbl,
                                pool_fee=float(r["fee_rate"]) if (r and r["fee_rate"] is not None) else None, market=spec.market, quote_class=qc)
        pos_val += gross * max(0.0, 1.0 - ec); ec_tot += gross * ec
    lots_val = float(conn.execute(f"SELECT COALESCE(sum(basis_{u}), 0) AS s FROM {spec.t('base_lots')} WHERE status = 'open'").fetchone()["s"])
    native = max(0, native_wei - reserved_wei) / WEI
    tot = native + pos_val + lots_val
    return {"native": native, "positions": pos_val, "lots": lots_val, "exit_cost": ec_tot, "wealth": tot}


def reconcile(conn, spec: EvmChainSpec, w) -> dict:
    """Check wallet on-chain native & token balances against open positions."""
    native = w.balance(); book = spec.market.live_book; u = spec.u
    opens = conn.execute("SELECT id, mint, qty FROM positions WHERE book = %s AND status = 'open'", (book,)).fetchall()
    missing = []
    for p in opens:
        bal = w.balance_of(p["mint"])
        if bal + 10 < int(p["qty"]):
            missing.append({"id": int(p["id"]), "mint": p["mint"], "book": int(p["qty"]), "chain": bal})
    wm = wealth(conn, spec, native)
    conn.execute(f"INSERT INTO {spec.t('wallet_marks')} (ts, native_wei, positions_{u}, lots_{u}, exit_cost_{u}, reserved_wei, wealth_{u}, consistent) "
                 "VALUES (now(), %s, %s, %s, %s, 0, %s, %s)",
                 (native, wm["positions"], wm["lots"], wm["exit_cost"], wm["wealth"], not missing))
    if missing:
        record_event("warning", f"{spec.chain}_live", f"{spec.market.name} reconcile found missing token balances", {"missing": missing})
    return {"ok": not missing, "native_wei": native, "wealth": wm["wealth"], "missing": missing}
