"""Live RH book accounting (``live_rh``, amounts in ETH): thin wrapper over ``fly_trader/evm/accounting.py``."""
from __future__ import annotations

from datetime import datetime

from ..evm import accounting as _core
from ..evm.accounting import NATIVE_ZERO, TRANSFER, WEI, _addr_topic, _db_now, transfer_delta  # noqa: F401
from ..evm.spec import spec_for
from ..execution import ledger  # noqa: F401
from ..market.exit_cost import PONS_LABEL, PONS_MULTIHOP_LABEL, exit_cost_fraction  # noqa: F401
from ..markets import RH, RH_CIRCUIT  # noqa: F401

BOOK = RH.live_book
NATIVE = "eth"
DUST_ETH = 1e-6


def _gas_lookup(conn, _spec, intent_id: int) -> int:
    return intent_gas_wei(conn, intent_id)


def intent_gas_wei(conn, intent_id: int) -> int:
    return _core.intent_gas_wei(conn, spec_for("rh"), intent_id)


def add_leg(conn, *, intent_id: int, tx_id: int | None, position_id: int | None, leg_no: int, asset_in: str, asset_out: str,
            amount_in: int, amount_out: int, eth_in: float | None, eth_out: float | None, verified_by: str = "balance_delta") -> None:
    _core.add_leg(
        conn, spec_for("rh"), intent_id=intent_id, tx_id=tx_id, position_id=position_id, leg_no=leg_no,
        asset_in=asset_in, asset_out=asset_out, amount_in=amount_in, amount_out=amount_out,
        native_in=eth_in, native_out=eth_out, verified_by=verified_by,
    )


def aborted_beside(conn, *, intent_id: int, token: str, pool: str | None, quote_asset: str | None, cost: float, gas: float, ts: datetime,
                   decision_id: int | None, strategy: str | None) -> int:
    return _core.aborted_beside(
        conn, spec_for("rh"), intent_id=intent_id, token=token, pool=pool, quote_asset=quote_asset,
        cost=cost, gas=gas, ts=ts, decision_id=decision_id, strategy=strategy,
    )


def book_buy(conn, *, intent_id: int, token: str, pool: str | None, quote_asset: str, eth_spent_wei: int, tokens_raw: int, decision_id: int | None,
             ts: datetime, hold_s: float | None, strategy: str | None, lot_basis_eth: float = 0.0, decimals: int = 18,
             add: bool = False, fallback_entry_price: float | None = None) -> tuple[int, float]:
    return _core.book_buy(
        conn, spec_for("rh"), intent_id=intent_id, token=token, pool=pool, quote_asset=quote_asset,
        native_spent_wei=eth_spent_wei, tokens_raw=tokens_raw, decision_id=decision_id, ts=ts,
        hold_s=hold_s, strategy=strategy, lot_basis=lot_basis_eth, decimals=decimals, add=add,
        gas_fn=_gas_lookup, fallback_entry_price=fallback_entry_price,
    )


def book_sell(conn, *, intent_id: int, position: dict, eth_in_wei: int, tokens_sold_raw: int, decision_id: int | None, ts: datetime,
              forced_kind: str | None = None, lot_value_eth: float = 0.0) -> float | None:
    return _core.book_sell(
        conn, spec_for("rh"), intent_id=intent_id, position=position, native_in_wei=eth_in_wei,
        tokens_sold_raw=tokens_sold_raw, decision_id=decision_id, ts=ts, forced_kind=forced_kind,
        lot_value=lot_value_eth, gas_fn=_gas_lookup,
    )


def book_sweep(conn, *, intent_id: int, position_id: int, eth_in_wei: int, lot_value_eth: float = 0.0) -> float:
    return _core.book_sweep(
        conn, spec_for("rh"), intent_id=intent_id, position_id=position_id,
        native_in_wei=eth_in_wei, lot_value=lot_value_eth, gas_fn=_gas_lookup,
    )


def charge_gas(conn, intent_id: int, position_id: int | None) -> float:
    return _core.charge_gas(conn, spec_for("rh"), intent_id, position_id, gas_fn=_gas_lookup)


def open_lot(conn, *, asset: str, qty_raw: int, basis_eth: float, source: str, position_id: int | None = None, intent_id: int | None = None) -> int:
    return _core.open_lot(conn, spec_for("rh"), asset=asset, qty_raw=qty_raw, basis=basis_eth, source=source, position_id=position_id, intent_id=intent_id)


def consume_lot(conn, lot_id: int, position_id: int | None) -> float:
    return _core.consume_lot(conn, spec_for("rh"), lot_id, position_id)


def liquidate_lot(conn, lot_id: int, proceeds_eth: float, fee_eth: float) -> float:
    return _core.liquidate_lot(conn, spec_for("rh"), lot_id, proceeds_eth, fee_eth)


def open_lots(conn) -> list[dict]:
    return _core.open_lots(conn, spec_for("rh"))


def base_mark(conn, asset: str | None, stale_after_s: float = 600.0) -> tuple[float | None, bool]:
    return _core.base_mark(conn, spec_for("rh"), asset, stale_after_s=stale_after_s)


def _decimals(conn, asset: str) -> int:
    return _core._decimals(conn, spec_for("rh"), asset)


def wealth(conn, native_wei: int, reserved_wei: int, prices: dict, resqs, fees) -> dict:
    return _core.wealth(
        conn, spec_for("rh"), native_wei, reserved_wei, prices, resqs, fees,
        open_lots_fn=open_lots, base_mark_fn=base_mark, decimals_fn=_decimals,
    )


def booked_native_since(conn, since: datetime) -> int:
    return _core.booked_native_since(conn, spec_for("rh"), since)


def reconcile(conn, wallet, now: datetime | None = None) -> dict:
    return _core.reconcile(
        conn, spec_for("rh"), wallet, now=now,
        open_lots_fn=open_lots, base_mark_fn=base_mark, decimals_fn=_decimals,
        booked_native_since_fn=booked_native_since,
    )
