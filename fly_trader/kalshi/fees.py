"""Pure Kalshi fee arithmetic and depth-aware orderbook sizing.

All pricing, fee-rate, and orderbook-walk helpers live here as pure functions with no
network calls or private-key I/O. Populate ``_series_fee_cache`` explicitly from
``kalshi_series`` via :func:`warm_fees` before pricing a slate.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Tuple

from .. import config

logger = logging.getLogger(__name__)

#: Kalshi prices are whole cents in 1..99.
MIN_PRICE_CENTS = 1
MAX_PRICE_CENTS = 99

#: Per-series fee configuration memoized for the process:
#: ``series_ticker -> {"fee_type": str | None, "fee_multiplier": float}``.
_series_fee_cache: dict[str, dict[str, object]] = {}

#: Conservative exchange default fee multiplier (1.0 never under-states fees).
DEFAULT_FEE_MULTIPLIER = 1.0


def series_ticker_of(ticker: str | None) -> str | None:
    """The series segment of a Kalshi ticker (first dash-delimited token), or ``None``."""
    if not ticker:
        return None
    return str(ticker).split("-")[0] or None


def series_fee_multiplier(ticker: str | None = None) -> float:
    """The fee multiplier for a market's series, defaulting conservatively to 1.0."""
    entry = _series_fee_cache.get(series_ticker_of(ticker) or "")
    if not entry:
        return DEFAULT_FEE_MULTIPLIER
    return float(entry["fee_multiplier"])


def series_fee_type(ticker: str | None = None) -> str | None:
    """``'quadratic'`` or ``'quadratic_with_maker_fees'`` for a market's series, or ``None``."""
    entry = _series_fee_cache.get(series_ticker_of(ticker) or "")
    return entry["fee_type"] if entry else None


def warm_fees(conn) -> int:
    """Populate ``_series_fee_cache`` from ``kalshi_series`` (no network)."""
    n = 0
    for r in conn.execute("SELECT ticker, fee_type, fee_multiplier FROM kalshi_series").fetchall():
        mult = r["fee_multiplier"]
        _series_fee_cache[r["ticker"]] = {
            "fee_type": r["fee_type"],
            "fee_multiplier": float(mult if mult is not None else DEFAULT_FEE_MULTIPLIER),
        }
        n += 1
    return n


def kalshi_fee_rate_cents(price_cents: float, ticker: str | None = None) -> float:
    """Marginal Kalshi taker entry fee per contract in cents, NOT rounded.

    ``KALSHI_FEE_FACTOR * multiplier * p * (1 - p) * 100``.
    Use for sizing (Kelly, edge, break-even); use :func:`kalshi_trading_fee_cents`
    for order-level fee accounting where the exchange ceils to whole cents.
    """
    p = float(price_cents) / 100.0
    return float(config.KALSHI_FEE_FACTOR) * series_fee_multiplier(ticker) * p * (1.0 - p) * 100.0


def effective_price_cents(price_cents: float, ticker: str | None = None) -> float:
    """Fee-inclusive taker cost basis per contract in cents (price + marginal fee)."""
    return float(price_cents) + kalshi_fee_rate_cents(price_cents, ticker)


def kalshi_trading_fee_cents(price_cents: float, quantity: float, ticker: str | None = None) -> int:
    """Modeled exchange taker trading fee in whole cents: ``ceil(rate * quantity)``."""
    if quantity <= 0:
        return 0
    return int(math.ceil(round(kalshi_fee_rate_cents(price_cents, ticker) * float(quantity), 6)))


def net_odds_at(effective_price: float) -> float:
    """``b`` in Kelly at an all-in basis (cost per 100c of payout): profit per unit staked on a win."""
    basis = float(effective_price)
    if not math.isfinite(basis) or basis <= 0.0:
        return 0.0
    return (100.0 - basis) / basis


@dataclass(frozen=True)
class BookLevel:
    """One resting price level."""

    price_cents: int
    quantity: int

    def __post_init__(self):
        if not MIN_PRICE_CENTS <= self.price_cents <= MAX_PRICE_CENTS:
            raise ValueError(f"price {self.price_cents} outside Kalshi's 1-99c range")
        if self.quantity < 0:
            raise ValueError(f"negative quantity {self.quantity}")


@dataclass(frozen=True)
class OrderBook:
    """Both sides of a Kalshi book as resting bids.

    Kalshi publishes two bid ladders: a No bid at ``q`` is a Yes offer at ``100 - q``.
    """

    yes_bids: Tuple[BookLevel, ...] = ()
    no_bids: Tuple[BookLevel, ...] = ()
    ticker: str = ""

    def ask_ladder(self, side: str) -> Tuple[BookLevel, ...]:
        """Levels at which ``side`` can be BOUGHT, cheapest first."""
        if side not in ("yes", "no"):
            raise ValueError(f"side must be 'yes' or 'no', got {side!r}")
        opposing = self.no_bids if side == "yes" else self.yes_bids
        levels = [
            BookLevel(100 - lvl.price_cents, lvl.quantity)
            for lvl in opposing
            if lvl.quantity > 0
        ]
        return tuple(sorted(levels, key=lambda l: l.price_cents))

    def best_ask(self, side: str) -> int | None:
        ladder = self.ask_ladder(side)
        return ladder[0].price_cents if ladder else None

    def depth(self, side: str) -> int:
        return sum(lvl.quantity for lvl in self.ask_ladder(side))

    @property
    def is_empty(self) -> bool:
        return not self.yes_bids and not self.no_bids


def validate_against_quote(book: OrderBook, side: str, quoted_ask_cents: int | None, tolerance: int = 1) -> bool | None:
    """True when the book's best ask agrees with ``quoted_ask_cents``, ``None`` when either is missing."""
    derived = book.best_ask(side)
    if derived is None or quoted_ask_cents is None:
        return None
    return abs(derived - quoted_ask_cents) <= tolerance


@dataclass(frozen=True)
class BookFill:
    """Result of walking an orderbook ladder."""

    quantity: int
    vwap_cents: float
    cost_cents: int
    fee_cents: int
    stopped_reason: str
    levels_taken: int = 0
    best_ask_cents: int | None = None
    limit_price_cents: int | None = None
    ticker: str = ""

    @property
    def is_fillable(self) -> bool:
        return self.quantity > 0

    @property
    def slippage_cents(self) -> float:
        if self.best_ask_cents is None or not self.is_fillable:
            return 0.0
        return self.vwap_cents - effective_price_cents(self.best_ask_cents, self.ticker)

    @property
    def expected_profit_cents(self) -> int:
        if not self.is_fillable:
            return 0
        return int(self.quantity * (100.0 - self.vwap_cents))


NO_FILL = BookFill(quantity=0, vwap_cents=0.0, cost_cents=0, fee_cents=0, stopped_reason="no_liquidity")


def kelly_fraction_at(p: float, vwap_cents: float) -> float:
    """Raw Kelly fraction at an already fee-inclusive fill price; zero without edge."""
    if vwap_cents <= 0 or vwap_cents >= 100:
        return 0.0
    b = net_odds_at(vwap_cents)
    return max((p * b - (1.0 - p)) / b, 0.0)


def kelly_contracts(p: float, vwap_cents: float, bankroll_cents: float, kelly_fraction: float) -> float:
    """Fractional-Kelly position size in contracts at a fee-inclusive fill price."""
    raw = kelly_fraction_at(p, vwap_cents)
    if raw <= 0:
        return 0.0
    return raw * kelly_fraction * bankroll_cents / vwap_cents


def _contracts_at_level(
    taken: int,
    cost: float,
    level_price_eff: float,
    level_qty: int,
    p: float,
    bankroll_cents: float,
    kelly_fraction: float,
) -> int:
    """How many more contracts to take at one level before Kelly is satisfied."""

    def surplus(k: int) -> float:
        vwap = (cost + k * level_price_eff) / (taken + k) if (taken + k) else level_price_eff
        return (taken + k) - kelly_contracts(p, vwap, bankroll_cents, kelly_fraction)

    if surplus(level_qty) <= 0:
        return level_qty
    if surplus(0) >= 0:
        return 0

    lo, hi = 0, level_qty
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if surplus(mid) <= 0:
            lo = mid
        else:
            hi = mid
    return lo


def fill_budget(
    book: OrderBook,
    side: str,
    p: float,
    budget_cents: float,
    *,
    min_payout_cents: float,
    max_contracts: int | None = None,
) -> BookFill:
    """Spend a pre-decided allocation against real depth while each level stays +EV net of fee."""
    ladder = book.ask_ladder(side)
    if not ladder:
        return NO_FILL
    if budget_cents <= 0:
        return replace(NO_FILL, stopped_reason="no_allocation", ticker=book.ticker)

    best_ask = ladder[0].price_cents
    taken, cost, fee, levels_taken = 0, 0.0, 0.0, 0
    limit_price = None
    reason = "depth_exhausted"

    for level in ladder:
        price_eff = effective_price_cents(level.price_cents, book.ticker)
        if price_eff >= 100.0 * p:
            reason = "price_exceeds_edge"
            break

        affordable = int((budget_cents - cost) // price_eff)
        if affordable <= 0:
            reason = "budget_spent"
            break

        available = min(level.quantity, affordable)
        if max_contracts is not None:
            available = min(available, max_contracts - taken)
            if available <= 0:
                reason = "max_contracts"
                break

        taken += available
        cost += available * price_eff
        fee += available * kalshi_fee_rate_cents(level.price_cents, book.ticker)
        limit_price = level.price_cents
        levels_taken += 1

        if available < level.quantity:
            reason = "budget_spent" if max_contracts is None else "max_contracts"
            break

    if taken <= 0:
        return replace(NO_FILL, stopped_reason=reason, best_ask_cents=best_ask, ticker=book.ticker)

    vwap = cost / taken
    fee_ceiled = int(math.ceil(round(fee, 6))) if fee > 0 else 0
    principal_cents = int(round(cost - fee))
    fill = BookFill(
        quantity=int(taken),
        vwap_cents=vwap,
        cost_cents=principal_cents + fee_ceiled,
        fee_cents=fee_ceiled,
        stopped_reason=reason,
        levels_taken=levels_taken,
        best_ask_cents=best_ask,
        limit_price_cents=limit_price,
        ticker=book.ticker,
    )

    if fill.expected_profit_cents < min_payout_cents:
        logger.info(
            "Skipping %s: fillable size %d at %.2fc yields $%.2f profit, below the $%.2f minimum",
            book.ticker or side,
            fill.quantity,
            vwap,
            fill.expected_profit_cents / 100.0,
            min_payout_cents / 100.0,
        )
        return BookFill(
            quantity=0,
            vwap_cents=vwap,
            cost_cents=0,
            fee_cents=0,
            stopped_reason="below_min_payout",
            best_ask_cents=best_ask,
            ticker=book.ticker,
        )
    return fill


def kelly_allocation_cents(p: float, price_cents: float, bankroll_cents: float, kelly_fraction: float) -> int:
    """Fractional Kelly allocation at a fee-inclusive best ask capped by concentration ceiling."""
    raw = kelly_fraction_at(p, price_cents)
    if raw <= 0:
        return 0
    ceiling = float(config.KALSHI_MAX_SLATE_FRACTION) * float(config.MAX_POSITION_FRACTION)
    return int(min(ceiling, raw * kelly_fraction) * bankroll_cents)


def walk_book(
    book: OrderBook,
    side: str,
    p: float,
    bankroll_cents: float,
    *,
    kelly_fraction: float,
    min_payout_cents: float,
    max_contracts: int | None = None,
) -> BookFill:
    """Size a position against real depth solving Kelly size and fill price together."""
    ladder = book.ask_ladder(side)
    if not ladder:
        return NO_FILL

    best_ask = ladder[0].price_cents
    taken = 0
    cost = 0.0
    fee = 0.0
    levels_taken = 0
    reason = "depth_exhausted"

    for level in ladder:
        price_eff = effective_price_cents(level.price_cents, book.ticker)
        if price_eff >= 100.0 * p:
            reason = "price_exceeds_edge"
            break

        available = level.quantity
        if max_contracts is not None:
            available = min(available, max_contracts - taken)
            if available <= 0:
                reason = "max_contracts"
                break

        take = _contracts_at_level(taken, cost, price_eff, available, p, bankroll_cents, kelly_fraction)
        if take <= 0:
            reason = "kelly_satisfied"
            break

        taken += take
        cost += take * price_eff
        fee += take * kalshi_fee_rate_cents(level.price_cents, book.ticker)
        levels_taken += 1

        if take < available:
            reason = "kelly_satisfied"
            break

    if taken <= 0:
        return replace(NO_FILL, stopped_reason=reason, best_ask_cents=best_ask, ticker=book.ticker)

    vwap = cost / taken
    fee_ceiled = int(math.ceil(round(fee, 6))) if fee > 0 else 0
    principal_cents = int(round(cost - fee))
    fill = BookFill(
        quantity=int(taken),
        vwap_cents=vwap,
        cost_cents=principal_cents + fee_ceiled,
        fee_cents=fee_ceiled,
        stopped_reason=reason,
        levels_taken=levels_taken,
        best_ask_cents=best_ask,
        ticker=book.ticker,
    )

    if fill.expected_profit_cents < min_payout_cents:
        logger.info(
            "Skipping %s: fillable size %d at %.2fc yields $%.2f profit, below the $%.2f minimum",
            book.ticker or side,
            fill.quantity,
            vwap,
            fill.expected_profit_cents / 100.0,
            min_payout_cents / 100.0,
        )
        return BookFill(
            quantity=0,
            vwap_cents=vwap,
            cost_cents=0,
            fee_cents=0,
            stopped_reason="below_min_payout",
            best_ask_cents=best_ask,
            ticker=book.ticker,
        )
    return fill


def parse_kalshi_orderbook(payload: dict | None, ticker: str = "") -> OrderBook:
    """Build an :class:`OrderBook` from Kalshi's ``orderbook_fp`` or ``orderbook`` payload."""
    book = (payload or {}).get("orderbook_fp") or (payload or {}).get("orderbook") or {}

    def levels(key_dollars: str, key_cents: str) -> Tuple[BookLevel, ...]:
        raw, in_dollars = book.get(key_dollars), True
        if raw is None:
            raw, in_dollars = book.get(key_cents) or [], False

        out = []
        for entry in raw:
            try:
                price, count = entry[0], entry[1]
                cents = int(round(float(price) * 100)) if in_dollars else int(price)
                quantity = int(float(count))
            except (TypeError, ValueError, IndexError):
                logger.warning("unparseable orderbook level %r for %s", entry, ticker)
                continue
            if quantity <= 0 or not MIN_PRICE_CENTS <= cents <= MAX_PRICE_CENTS:
                continue
            out.append(BookLevel(cents, quantity))
        return tuple(out)

    return OrderBook(yes_bids=levels("yes_dollars", "yes"), no_bids=levels("no_dollars", "no"), ticker=ticker)
