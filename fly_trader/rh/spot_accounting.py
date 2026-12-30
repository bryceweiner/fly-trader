"""Live RH Spot book accounting (``live_rh_spot``, Circuit 6, amounts in ETH): thin wrapper over ``evm/accounting.py``."""
from __future__ import annotations

from datetime import datetime

from ..evm import accounting as _core
from ..evm.spec import rh_spot_spec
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

BOOK = "live_rh_spot"
CIRCUIT = RH_SPOT_CIRCUIT

__all__ = [
    "BOOK", "CIRCUIT", "DUST_ETH", "NATIVE", "NATIVE_ZERO", "PONS_LABEL", "PONS_MULTIHOP_LABEL",
    "TRANSFER", "WEI", "_db_now", "_decimals", "aborted_beside", "add_leg", "base_mark",
    "book_buy", "book_sell", "book_sweep", "booked_native_since", "charge_gas", "consume_lot",
    "exit_cost_fraction", "intent_gas_wei", "ledger", "liquidate_lot", "open_lot", "open_lots",
    "reconcile", "transfer_delta", "wealth",
]


def _gas_lookup(conn, _spec, intent_id: int) -> int:
    return intent_gas_wei(conn, intent_id)


def intent_gas_wei(conn, intent_id: int) -> int:
    return _core.intent_gas_wei(conn, rh_spot_spec(), intent_id)


def add_leg(conn, *, intent_id: int, tx_id: int | None, position_id: int | None, leg_no: int, asset_in: str, asset_out: str,
            amount_in: int, amount_out: int, eth_in: float | None, eth_out: float | None, verified_by: str = "balance_delta") -> None:
    _core.add_leg(
        conn, rh_spot_spec(), intent_id=intent_id, tx_id=tx_id, position_id=position_id, leg_no=leg_no,
        asset_in=asset_in, asset_out=asset_out, amount_in=amount_in, amount_out=amount_out,
        native_in=eth_in, native_out=eth_out, verified_by=verified_by,
    )


def aborted_beside(conn, *, intent_id: int, token: str, pool: str | None, quote_asset: str | None, cost: float, gas: float, ts: datetime,
                   decision_id: int | None, strategy: str | None) -> int:
    return _core.aborted_beside(
        conn, rh_spot_spec(), intent_id=intent_id, token=token, pool=pool, quote_asset=quote_asset,
        cost=cost, gas=gas, ts=ts, decision_id=decision_id, strategy=strategy,
    )


def book_buy(conn, *, intent_id: int, token: str, pool: str | None, quote_asset: str, eth_spent_wei: int, tokens_raw: int, decision_id: int | None,
             ts: datetime, hold_s: float | None, strategy: str | None, lot_basis_eth: float = 0.0, decimals: int = 18,
             add: bool = False, fallback_entry_price: float | None = None) -> tuple[int, float]:
    return _core.book_buy(
        conn, rh_spot_spec(), intent_id=intent_id, token=token, pool=pool, quote_asset=quote_asset,
        native_spent_wei=eth_spent_wei, tokens_raw=tokens_raw, decision_id=decision_id, ts=ts,
        hold_s=hold_s, strategy=strategy, lot_basis=lot_basis_eth, decimals=decimals, add=add,
        gas_fn=_gas_lookup, fallback_entry_price=fallback_entry_price,
    )


def book_sell(conn, *, intent_id: int, position: dict, eth_in_wei: int, tokens_sold_raw: int, decision_id: int | None, ts: datetime,
              forced_kind: str | None = None, lot_value_eth: float = 0.0) -> float | None:
    return _core.book_sell(
        conn, rh_spot_spec(), intent_id=intent_id, position=position, native_in_wei=eth_in_wei,
        tokens_sold_raw=tokens_sold_raw, decision_id=decision_id, ts=ts, forced_kind=forced_kind,
        lot_value=lot_value_eth, gas_fn=_gas_lookup,
    )


def book_sweep(conn, *, intent_id: int, position_id: int, eth_in_wei: int, lot_value_eth: float = 0.0) -> float:
    return _core.book_sweep(
        conn, rh_spot_spec(), intent_id=intent_id, position_id=position_id,
        native_in_wei=eth_in_wei, lot_value=lot_value_eth, gas_fn=_gas_lookup,
    )


def charge_gas(conn, intent_id: int, position_id: int | None) -> float:
    return _core.charge_gas(conn, rh_spot_spec(), intent_id, position_id, gas_fn=_gas_lookup)


def open_lot(conn, *, asset: str, qty_raw: int, basis_eth: float, source: str, position_id: int | None = None, intent_id: int | None = None) -> int:
    return _core.open_lot(conn, rh_spot_spec(), asset=asset, qty_raw=qty_raw, basis=basis_eth, source=source, position_id=position_id, intent_id=intent_id)


def consume_lot(conn, lot_id: int, position_id: int | None) -> float:
    return _core.consume_lot(conn, rh_spot_spec(), lot_id, position_id)


def liquidate_lot(conn, lot_id: int, proceeds_eth: float, fee_eth: float) -> float:
    return _core.liquidate_lot(conn, rh_spot_spec(), lot_id, proceeds_eth, fee_eth)


def open_lots(conn) -> list[dict]:
    return _core.open_lots(conn, rh_spot_spec())


def wealth(conn, native_wei: int, reserved_wei: int, prices: dict, resqs, fees) -> dict:
    return _core.wealth(
        conn, rh_spot_spec(), native_wei, reserved_wei, prices, resqs, fees,
        open_lots_fn=open_lots, base_mark_fn=base_mark, decimals_fn=_decimals,
    )


def booked_native_since(conn, since: datetime) -> int:
    return _core.booked_native_since(conn, rh_spot_spec(), since)


def reconcile(conn, wallet, now: datetime | None = None) -> dict:
    return _core.reconcile(
        conn, rh_spot_spec(), wallet, now=now,
        open_lots_fn=open_lots, base_mark_fn=base_mark, decimals_fn=_decimals,
        booked_native_since_fn=booked_native_since,
    )
