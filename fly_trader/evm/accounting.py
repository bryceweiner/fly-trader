"""Live EVM book accounting, wealth mark, and chain reconciler parameterized by ``EvmChainSpec``."""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta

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


def _db_now(conn) -> datetime:
    return conn.execute("SELECT now() AS t").fetchone()["t"]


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
             add: bool = False, gas_fn=None, fallback_entry_price: float | None = None) -> tuple[int, float]:
    book = spec.market.live_book
    gas = (gas_fn(conn, spec, intent_id) if gas_fn is not None else intent_gas_wei(conn, spec, intent_id))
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
    tok_whole = tokens_raw / 10 ** decimals
    price = spent / tok_whole
    if not (math.isfinite(price) and price > 0.0):
        if fallback_entry_price is not None and math.isfinite(float(fallback_entry_price)) and float(fallback_entry_price) > 0.0:
            price = float(fallback_entry_price)
        else:
            price = 1e-18
    if not (math.isfinite(cost) and cost > 0.0):
        cost = max(price * tok_whole + gas / WEI, 1e-18)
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
              ts: datetime, forced_kind: str | None = None, lot_value: float = 0.0, gas_fn=None) -> float | None:
    gas = (gas_fn(conn, spec, intent_id) if gas_fn is not None else intent_gas_wei(conn, spec, intent_id))
    proceeds = native_in_wei / WEI + lot_value - gas / WEI
    qty = int(position["qty"]); dec = int(position.get("decimals") or 18)
    conn.execute("UPDATE positions SET gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s", (gas / WEI, int(position["id"])))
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
    prior_realized = float(position.get("realized_sol") or 0.0)
    if not math.isfinite(prior_realized):
        prior_realized = 0.0
    conn.execute(
        f"UPDATE {spec.t('intents')} SET plan = COALESCE(plan, '{{}}'::jsonb) || %s::jsonb WHERE id = %s",
        (json.dumps({"prior_realized_sol": prior_realized}), intent_id),
    )
    return ledger.close_position(conn, position_id=int(position["id"]), exit_price=px, proceeds_sol=proceeds, fees_sol=gas / WEI,
                                 decision_id=decision_id, forced_kind=forced_kind, ts=ts)


def reopen_reorged_sell_position(
    conn,
    spec: EvmChainSpec | None,
    *,
    intent_table: str,
    intent_id: int,
    position_id: int,
) -> int | None:
    """Reopen a closed position whose closing sell tx was reorg-reverted or reorged-out.

    Clears ``exit_decision_id`` and restores ``realized_sol`` to its pre-close value (preserving prior partial
    sells and liquidated lots) instead of zeroing ``realized_sol``.
    """
    it = conn.execute(f"SELECT plan FROM {intent_table} WHERE id = %s", (intent_id,)).fetchone()
    plan_obj = (it["plan"] if it else None) or {}
    if isinstance(plan_obj, str):
        plan_obj = json.loads(plan_obj)
    prior = plan_obj.get("prior_realized_sol")
    if prior is not None and math.isfinite(float(prior)):
        restored = float(prior)
    else:
        restored = 0.0
        if spec is not None:
            u = spec.u
            r_lot = conn.execute(
                f"SELECT COALESCE(sum(proceeds_{u} - fee_{u} - basis_{u}), 0) AS d "
                f"FROM {spec.t('base_lots')} WHERE position_id = %s AND status = 'liquidated'",
                (position_id,),
            ).fetchone()
            if r_lot and r_lot["d"] is not None and math.isfinite(float(r_lot["d"])):
                restored = float(r_lot["d"])
    reopened = conn.execute(
        "UPDATE positions SET status = 'open', closed_at = NULL, exit_price = NULL, "
        "exit_decision_id = NULL, realized_sol = %s, forced_exit_kind = NULL "
        "WHERE id = %s AND status = 'closed' RETURNING id",
        (restored, position_id),
    ).fetchone()
    return int(reopened["id"]) if reopened is not None else None


def book_sweep(conn, spec: EvmChainSpec, *, intent_id: int, position_id: int, native_in_wei: int, lot_value: float = 0.0, gas_fn=None) -> float:
    gas = (gas_fn(conn, spec, intent_id) if gas_fn is not None else intent_gas_wei(conn, spec, intent_id))
    proceeds = native_in_wei / WEI + lot_value - gas / WEI
    ledger.credit(conn, position_id, proceeds)
    conn.execute("UPDATE positions SET gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s", (gas / WEI, position_id))
    conn.execute(f"UPDATE {spec.t('intents')} SET position_id = %s WHERE id = %s", (position_id, intent_id))
    conn.execute(f"UPDATE {spec.t('legs')} SET position_id = %s WHERE intent_id = %s", (position_id, intent_id))
    return proceeds


def charge_gas(conn, spec: EvmChainSpec, intent_id: int, position_id: int | None, *, gas_fn=None) -> float:
    gas = (gas_fn(conn, spec, intent_id) if gas_fn is not None else intent_gas_wei(conn, spec, intent_id)) / WEI
    if gas <= 0:
        return 0.0
    if position_id is not None:
        conn.execute("UPDATE positions SET cost_sol = cost_sol + %s, fees_sol = fees_sol + %s, gas_q = COALESCE(gas_q, 0) + %s, "
                     "realized_sol = CASE WHEN status = 'closed' THEN COALESCE(realized_sol, 0) - %s ELSE realized_sol END WHERE id = %s",
                     (gas, gas, gas, gas, position_id))
        return gas
    it = conn.execute(f"SELECT token, quote_asset, decision_id, kind FROM {spec.t('intents')} WHERE id = %s", (intent_id,)).fetchone()
    if not it:
        return gas
    dead = ledger.last_dead_bag(conn, spec.market.live_book, it["token"]) if it["kind"] == "sweep" and it["token"] else None
    if dead is not None:
        ledger.credit(conn, dead, -gas)
        conn.execute("UPDATE positions SET fees_sol = fees_sol + %s, gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s", (gas, gas, dead))
        conn.execute(f"UPDATE {spec.t('intents')} SET position_id = %s WHERE id = %s", (dead, intent_id))
        return gas
    now = _db_now(conn)
    if it["token"] and conn.execute("SELECT 1 FROM positions WHERE book = %s AND mint = %s AND status = 'open'",
                                    (spec.market.live_book, it["token"])).fetchone():
        aborted_beside(conn, spec, intent_id=intent_id, token=it["token"], pool=None, quote_asset=it["quote_asset"],
                       cost=gas, gas=gas, ts=now, decision_id=it["decision_id"], strategy=None)
        return gas
    pid = ledger.open_position(conn, book=spec.market.live_book, mint=it["token"] or "gas", pool=None, qty_raw=0, cost_sol=gas,
                               entry_price=0.0, decision_id=None, fees_sol=gas, ts=now)
    conn.execute("UPDATE positions SET chain = %s, quote_asset = %s, gas_q = %s WHERE id = %s", (spec.chain, it["quote_asset"], gas, pid))
    ledger.close_position(conn, position_id=pid, exit_price=0.0, proceeds_sol=0.0, fees_sol=0.0, decision_id=None, forced_kind="aborted", ts=now)
    return gas


def open_lot(conn, spec: EvmChainSpec, *, asset: str, qty_raw: int, basis: float, source: str,
             position_id: int | None = None, intent_id: int | None = None) -> int:
    u = spec.u
    return int(conn.execute(
        f"INSERT INTO {spec.t('base_lots')} (asset, qty_raw, basis_{u}, position_id, intent_id, source) VALUES (%s,%s,%s,%s,%s,%s) RETURNING id",
        (asset.lower(), int(qty_raw), float(basis), position_id, intent_id, source),
    ).fetchone()["id"])


def consume_lot(conn, spec: EvmChainSpec, lot_id: int, position_id: int | None) -> float:
    u = spec.u
    r = conn.execute(
        f"UPDATE {spec.t('base_lots')} SET status = 'consumed', position_id = COALESCE(%s, position_id), closed_at = now() "
        f"WHERE id = %s AND status = 'open' RETURNING basis_{u} AS basis",
        (position_id, lot_id),
    ).fetchone()
    return float(r["basis"]) if r else 0.0


def open_lots(conn, spec: EvmChainSpec) -> list[dict]:
    return [dict(r) for r in conn.execute(f"SELECT * FROM {spec.t('base_lots')} WHERE status = 'open' ORDER BY id").fetchall()]


def liquidate_lot(conn, spec: EvmChainSpec, lot_id: int, proceeds: float, fee: float) -> float:
    u = spec.u
    r = conn.execute(
        f"UPDATE {spec.t('base_lots')} SET status = 'liquidated', proceeds_{u} = %s, fee_{u} = %s, closed_at = now() "
        f"WHERE id = %s AND status = 'open' RETURNING basis_{u} AS basis, position_id",
        (proceeds, fee, lot_id),
    ).fetchone()
    if r is None:
        return 0.0
    diff = proceeds - fee - float(r["basis"])
    if r["position_id"] is not None:
        conn.execute(
            "UPDATE positions SET realized_sol = COALESCE(realized_sol, 0) + %s, gas_q = COALESCE(gas_q, 0) + %s WHERE id = %s",
            (diff, fee, r["position_id"]),
        )
    return diff


def _decimals(conn, spec: EvmChainSpec, asset: str) -> int:
    r = conn.execute(f"SELECT decimals FROM {spec.t('assets')} WHERE asset = %s", (asset.lower(),)).fetchone()
    return int(r["decimals"]) if r else 18


def base_mark(conn, spec: EvmChainSpec, asset: str | None, stale_after_s: float = 600.0) -> tuple[float | None, bool]:
    """(native units per whole unit of ``asset``, stale). Native asset is 1 and never stale."""
    a = (asset or NATIVE_ZERO).lower()
    if a in (NATIVE_ZERO, "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", spec.u, spec.wrapped_native()):
        return 1.0, False
    u = spec.u
    r = conn.execute(
        f"SELECT price_{u} AS px, stale, EXTRACT(EPOCH FROM (now() - ts)) AS age_s "
        f"FROM {spec.t('base_prices')} WHERE asset = %s AND price_{u} IS NOT NULL ORDER BY ts DESC LIMIT 1",
        (a,),
    ).fetchone()
    if r is None:
        return None, True
    return float(r["px"]), bool(r["stale"]) or float(r["age_s"]) > stale_after_s


def wealth(conn, spec: EvmChainSpec, native_wei: int, reserved_wei: int = 0,
           prices: dict | None = None, resqs=None, fees=None, *,
           open_lots_fn=None, base_mark_fn=None, decimals_fn=None) -> dict:
    book = spec.market.live_book; u = spec.u; mn_tbl = spec.t("minutes"); m_tbl = spec.t("meta")
    rq_fn = resqs.get if isinstance(resqs, dict) else resqs
    fee_fn = fees.get if isinstance(fees, dict) else fees
    lots_lookup = open_lots_fn or (lambda c: open_lots(c, spec))
    bm_lookup = base_mark_fn or (lambda c, a: base_mark(c, spec, a))
    dec_lookup = decimals_fn or (lambda c, a: _decimals(c, spec, a))
    opens = ledger.open_positions(conn, book)
    pos_val = 0.0; ec_tot = 0.0; exposure = 0.0
    for p in opens:
        exposure += float(p["cost_sol"] or 0.0)
        dec = int(p.get("decimals") or 18)
        px = prices.get(p["mint"]) if prices is not None else None
        rq = rq_fn(p["mint"]) if rq_fn is not None else None
        fee_r = fee_fn(p["mint"]) if fee_fn is not None else None
        qc = None
        if px is None or rq is None or fee_r is None:
            r = conn.execute(f"SELECT close, resq_{u} AS rq, fee_rate, quote_class FROM {mn_tbl} WHERE mint = %s ORDER BY ts DESC LIMIT 1", (p["mint"],)).fetchone()
            if r:
                if px is None and r["close"]:
                    px = float(r["close"])
                if rq is None and r["rq"] is not None:
                    rq = float(r["rq"])
                if fee_r is None and r["fee_rate"] is not None:
                    fee_r = float(r["fee_rate"])
                qc = r["quote_class"]
        if px is None or not math.isfinite(float(px)) or float(px) < 0.0:
            px = float(p.get("last_mark_price") or p["entry_price"] or 0.0)
        if not math.isfinite(float(px)) or float(px) < 0.0:
            px = 0.0
        gross = (int(p["qty"]) / 10 ** dec) * float(px)
        if not math.isfinite(gross) or gross < 0.0:
            gross = 0.0
        if qc is None:
            qc = (conn.execute(f"SELECT quote_class FROM {m_tbl} WHERE mint = %s", (p["mint"],)).fetchone() or {}).get("quote_class")
        if qc is None:
            qa = (p.get("quote_asset") or NATIVE_ZERO).lower()
            qc = spec.native_class if qa in (NATIVE_ZERO, u, spec.wrapped_native()) else "other"
        lbl = cost_label(spec.market.program_label, qc)
        rq_f = float(rq) if (rq is not None and math.isfinite(float(rq))) else None
        fee_f = float(fee_r) if (fee_r is not None and math.isfinite(float(fee_r))) else None
        ec = exit_cost_fraction(gross, rq_f, None, lbl,
                                pool_fee=fee_f, market=spec.market, quote_class=qc)
        if not math.isfinite(ec):
            ec = 0.0
        pos_val += gross * max(0.0, 1.0 - ec); ec_tot += gross * ec
    lots_val = 0.0
    stale_lots: list[str] = []
    for lot in lots_lookup(conn):
        dec = dec_lookup(conn, lot["asset"])
        mark, is_stale = bm_lookup(conn, lot["asset"])
        if is_stale or mark is None or not math.isfinite(float(mark)) or float(mark) < 0.0:
            stale_lots.append(lot["asset"])
            log.warning("%s wealth: stale/missing base mark for open lot %s (%s); marking conservatively at 0", spec.scope, lot["id"], lot["asset"])
            continue
        lots_val += (int(lot["qty_raw"]) / 10 ** dec) * float(mark)
    native = native_wei / WEI; reserved = reserved_wei / WEI
    tot = max(0.0, native - reserved) + pos_val + lots_val
    return {"native": native, "reserved": reserved, "positions": pos_val, "lots": lots_val,
            "exit_cost": ec_tot, "exposure": exposure, "n_open": len(opens), "wealth": tot,
            "stale": bool(stale_lots), "stale_lots": stale_lots}


def booked_native_since(conn, spec: EvmChainSpec, since: datetime) -> int:
    u = spec.u
    legs = conn.execute(
        f"SELECT COALESCE(sum(CASE WHEN asset_out = %s THEN amount_out_raw ELSE 0 END), 0) - "
        f"COALESCE(sum(CASE WHEN asset_in = %s THEN amount_in_raw ELSE 0 END), 0) AS d FROM {spec.t('legs')} WHERE ts > %s",
        (u, u, since),
    ).fetchone()["d"]
    gas = conn.execute(
        f"SELECT COALESCE(sum(fee_wei), 0) AS g FROM {spec.t('txs')} WHERE fee_wei IS NOT NULL AND fee_at > %s",
        (since,),
    ).fetchone()["g"]
    flows = conn.execute(
        f"SELECT COALESCE(sum(CASE WHEN direction = 'in' THEN wei ELSE -wei END), 0) AS f FROM {spec.t('wallet_flows')} "
        "WHERE ts > %s AND kind <> 'unknown_outbound' AND kind <> 'unexplained_in' AND status <> 'failed'",
        (since,),
    ).fetchone()["f"]
    return int(legs) - int(gas) + int(flows)


def reconcile(conn, spec: EvmChainSpec, w, now: datetime | None = None, *,
              open_lots_fn=None, base_mark_fn=None, decimals_fn=None, booked_native_since_fn=None) -> dict:
    """Chain vs books: open positions + open base lots + native flow reconciliation."""
    now = now or _db_now(conn)
    before = now - timedelta(microseconds=1)
    book = spec.market.live_book; u = spec.u; cid = spec.market.circuit_id; scope = spec.scope
    dust = float(spec.dust_native)
    lots_lookup = open_lots_fn or (lambda c: open_lots(c, spec))
    booked_fn = booked_native_since_fn or (lambda c, s: booked_native_since(c, spec, s))
    pending_flows = int(conn.execute(
        f"SELECT count(*) AS n FROM {spec.t('wallet_flows')} WHERE status = 'pending'"
    ).fetchone()["n"])
    w_addr = (getattr(w, "address", None) or "").strip().lower()
    if w_addr:
        pending_txs = int(conn.execute(
            f"SELECT count(*) AS n FROM {spec.t('txs')} "
            "WHERE lower(from_addr) = %s AND status IN ('signed', 'sent', 'broadcast_unknown') AND applied_at IS NULL",
            (w_addr,),
        ).fetchone()["n"])
    else:
        pending_txs = int(conn.execute(
            f"SELECT count(*) AS n FROM {spec.t('txs')} "
            "WHERE status IN ('signed', 'sent', 'broadcast_unknown') AND applied_at IS NULL"
        ).fetchone()["n"])
    if pending_flows > 0 or pending_txs > 0:
        log.info(
            "%s reconcile deferred: %d pending flow(s), %d unsettled tx(s)",
            scope, pending_flows, pending_txs,
        )
        native = w.balance()
        res_skip = {
            "ok": True, "skipped": "pending_tx",
            "pending_flows": pending_flows, "pending_txs": pending_txs,
            "native_wei": native, f"native_gap_{u}": 0.0, "native_gap": 0.0,
            "token_gaps": [], "missing": [],
        }
        if u == "eth":
            res_skip["native_eth"] = native / WEI
        return res_skip
    native = w.balance()
    held: dict[str, int] = {}
    for p in ledger.open_positions(conn, book):
        held[p["mint"].lower()] = held.get(p["mint"].lower(), 0) + int(p["qty"])
    for lot in lots_lookup(conn):
        if lot["asset"] not in (u, NATIVE_ZERO):
            held[lot["asset"].lower()] = held.get(lot["asset"].lower(), 0) + int(lot["qty_raw"])
    gaps = []
    for token, want in held.items():
        have = w.balance_of(token)
        if have < want:
            gaps.append({"token": token, "books": want, "chain": have})
    last = conn.execute(f"SELECT ts, native_wei FROM {spec.t('wallet_marks')} ORDER BY ts DESC LIMIT 1").fetchone()
    gap_native = 0.0
    if last is None:
        conn.execute(f"INSERT INTO {spec.t('wallet_flows')} (ts, direction, kind, wei, note) VALUES (%s, 'in', 'deposit', %s, 'reconciler: opening balance')",
                     (before, native))
    elif last["native_wei"] is not None:
        expected = int(last["native_wei"]) + booked_fn(conn, last["ts"])
        gap_native = (native - expected) / WEI
        if gap_native > dust:
            conn.execute(f"INSERT INTO {spec.t('wallet_flows')} (ts, direction, kind, wei, note) VALUES (%s, 'in', 'deposit', %s, 'reconciler: unexplained increase')",
                         (before, native - expected))
        elif gap_native < -dust:
            conn.execute(f"INSERT INTO {spec.t('wallet_flows')} (ts, direction, kind, wei, note) VALUES (%s, 'out', 'unknown_outbound', %s, 'reconciler')",
                         (before, expected - native))
    ok = not gaps and gap_native >= -dust
    wm = wealth(conn, spec, native, open_lots_fn=open_lots_fn, base_mark_fn=base_mark_fn, decimals_fn=decimals_fn)
    conn.execute(f"INSERT INTO {spec.t('wallet_marks')} (ts, native_wei, positions_{u}, lots_{u}, exit_cost_{u}, reserved_wei, wealth_{u}, consistent) "
                 "VALUES (%s, %s, %s, %s, %s, 0, %s, %s) ON CONFLICT (ts) DO NOTHING",
                 (now, native, wm["positions"], wm["lots"], wm["exit_cost"], wm["wealth"], ok))
    if not ok:
        detail = {"token_gaps": gaps, f"native_gap_{u}": gap_native}
        conn.execute("INSERT INTO circuit_state (id) VALUES (%s) ON CONFLICT DO NOTHING", (cid,))
        conn.execute("UPDATE circuit_state SET entries_paused = true, updated_at = now() WHERE id = %s", (cid,))
        if gap_native < -dust:
            conn.execute("UPDATE circuit_state SET kill_switch = true, kill_kind = 'reconcile', kill_reason = %s, updated_at = now() WHERE id = %s",
                         (f"{-gap_native:.6f} {spec.market.unit} left the {scope.upper()} wallet unexplained", cid))
        conn.execute("INSERT INTO circuit_events (kind, detail) VALUES (%s, %s)",
                     (f"{scope}_reconcile", json.dumps({**detail, "circuit": cid}, default=str)))
        record_event("error", f"{scope}_live", f"{spec.market.name} wallet does not match the books: entries paused", detail)
    out = {"ok": ok, "native_wei": native, "wealth": wm["wealth"], f"native_gap_{u}": gap_native,
           "native_gap": gap_native, "token_gaps": gaps, "missing": gaps}
    if u == "eth":
        out["native_eth"] = native / WEI
    return out
