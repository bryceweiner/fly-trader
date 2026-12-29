"""PaperBroker: the same decisions executed at model prices.

Fill price = last tape price; cost = the real fees (pool fee by market cap, Jupiter 10 bps, network fee) + constant-product impact
of the position size against the pool's quote reserve (market/exit_cost.py). Deviation from the plan's
"first tape price ≥ 2 s after the decision" rule: fills are immediate at the last price; the
live-vs-mirror gap measures the difference.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone

from .. import config
from ..market.exit_cost import exit_cost_fraction, fee_fraction, impact_fraction
from . import ledger

log = logging.getLogger(__name__)


@dataclass
class PaperFill:
    ok: bool
    position_id: int | None
    fill_id: int | None
    price: float
    sol_delta: float
    token_delta: int
    fee_sol: float
    reason: str = ""


def finite_pos(val) -> float | None:
    """Return ``float(val)`` iff finite and strictly positive, else None (never lets ``bool(NaN) == True`` pass)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0.0 else None


_valid_price = finite_pos


def _default_decimals(position: dict, program_label: str | None = None, *, book: str | None = None, market=None) -> int:
    """Fallback token decimals when ``position['decimals']`` is missing: 18 for EVM markets (rh, ely, ...), 6 for Solana."""
    from ..markets import MARKETS, for_book

    if market is not None:
        ch = getattr(market, "chain", market)
        if ch and str(ch).lower() != "sol":
            return 18
    pos_chain = position.get("chain")
    if pos_chain and str(pos_chain).lower() != "sol":
        return 18
    b = position.get("book") or book
    if b and for_book(str(b)).chain != "sol":
        return 18
    lbl = program_label or position.get("program_label")
    if lbl:
        lbl_s = str(lbl)
        for m in MARKETS.values():
            if m.chain != "sol" and m.program_label and lbl_s.startswith(m.program_label):
                return 18
    return 6


def _resolve_decimals(position: dict, program_label: str | None = None, *, book: str | None = None, market=None) -> int | None:
    d = position.get("decimals")
    if d is None:
        return _default_decimals(position, program_label, book=book, market=market)
    if isinstance(d, bool):
        return None
    try:
        df = float(d)
        dec = int(d)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(df) or dec < 0:
        return None
    return dec


class _QuoteSell:
    """Supports both ``PaperBroker.quote_sell(...)`` (class call) and ``broker.quote_sell(...)`` (instance call inheriting ``self.market``)."""

    def __get__(self, inst, owner=None):
        def _call(*, position: dict, price: float | None, res_quote_sol: float | None, mcap_sol: float | None,
                  program_label: str | None, pool_fee: float | None = None, quote_class: str | None = None,
                  market=None) -> float:
            return PaperBroker._quote_sell_impl(
                position=position, price=price, res_quote_sol=res_quote_sol, mcap_sol=mcap_sol,
                program_label=program_label, pool_fee=pool_fee, quote_class=quote_class,
                book=inst.book if inst is not None else None,
                market=market if market is not None else (inst.market if inst is not None else None),
            )
        return _call


class PaperBroker:
    def __init__(self, book: str):
        from ..markets import MARKETS, for_book
        paper = {b for m in MARKETS.values() for b in (*m.paper_books, *m.extra_books)}
        assert book in paper or book.startswith("replay_"), book   # the race books of every market; replay_* for tests
        self.book = book
        self.market = for_book(book)

    @staticmethod
    def quote_buy(*, size_sol: float, price: float | None, res_quote_sol: float | None, mcap_sol: float | None, decimals: int,
                  program_label: str | None, pool_fee: float | None = None, quote_class: str | None = None) -> PaperFill:
        """What ``buy`` would fill, written nowhere (``position_id`` None): the book plans its entries with it before live
        money goes out, then books them (live money first, CLAUDE.md)."""
        sz = finite_pos(size_sol)
        if sz is None:
            return PaperFill(False, None, None, 0.0, 0.0, 0, 0.0, "invalid size")
        px = finite_pos(price)
        if px is None:
            return PaperFill(False, None, None, 0.0, 0.0, 0, 0.0, "no price")
        rq = finite_pos(res_quote_sol)
        if rq is None:
            return PaperFill(False, None, None, px, 0.0, 0, 0.0, "no liquidity estimate")
        if mcap_sol is not None:
            if isinstance(mcap_sol, bool):
                return PaperFill(False, None, None, px, 0.0, 0, 0.0, "invalid mcap")
            try:
                mc = float(mcap_sol)
            except (TypeError, ValueError):
                return PaperFill(False, None, None, px, 0.0, 0, 0.0, "invalid mcap")
            if not math.isfinite(mc):
                return PaperFill(False, None, None, px, 0.0, 0, 0.0, "invalid mcap")
            mcap_sol = mc
        if decimals is None or isinstance(decimals, bool):
            return PaperFill(False, None, None, px, 0.0, 0, 0.0, "invalid decimals")
        try:
            dec_f = float(decimals)
            dec = int(decimals)
        except (TypeError, ValueError):
            return PaperFill(False, None, None, px, 0.0, 0, 0.0, "invalid decimals")
        if not math.isfinite(dec_f) or dec < 0:
            return PaperFill(False, None, None, px, 0.0, 0, 0.0, "invalid decimals")
        size_sol, price, res_quote_sol = sz, px, rq
        fee_frac = fee_fraction(size_sol, mcap_sol, pool_fee, program_label, quote_class=quote_class)
        impact = impact_fraction(size_sol, res_quote_sol, program_label)
        if not (math.isfinite(fee_frac) and math.isfinite(impact)):
            return PaperFill(False, None, None, price, 0.0, 0, 0.0, "non-finite cost")
        if impact > config.EXECUTABILITY_MAX_IMPACT:
            # a router would not fill this either; refuse like the live executability check
            return PaperFill(False, None, None, price, 0.0, 0, 0.0, f"impact {impact:.2f} > {config.EXECUTABILITY_MAX_IMPACT}")
        eff_price = price * (1.0 + impact)  # buying pushes the price up against us
        tokens = size_sol * (1.0 - fee_frac) / eff_price
        if not (math.isfinite(eff_price) and math.isfinite(tokens)) or tokens <= 0:
            return PaperFill(False, None, None, price, 0.0, 0, 0.0, "non-finite fill")
        qty_raw = int(tokens * (10 ** dec))
        if qty_raw <= 0:
            return PaperFill(False, None, None, price, 0.0, 0, 0.0, "zero quantity")
        return PaperFill(True, None, None, eff_price, -size_sol, qty_raw, size_sol * fee_frac)

    def buy(self, conn, *, decision_id: int | None, mint: str, pool: str | None, size_sol: float, price: float | None,
            res_quote_sol: float | None, mcap_sol: float | None, decimals: int, program_label: str | None, pool_fee: float | None = None,
            quote_class: str | None = None, ts: datetime | None = None, hold_s: float | None = None, strategy: str | None = None,
            add_hold_s: float | None = None) -> PaperFill:
        """Fill at ``price`` pushed up by the constant-product impact, paying the real fees (market/exit_cost.py): the pool
        fee the stream reports (``pool_fee``) or the schedule's rate for ``mcap_sol``, Jupiter's platform fee, the network fee.
        ``add_hold_s``: a re-pick's add into the open position of ``mint``, its new hold (execution/ledger.open_position)."""
        ts = ts or datetime.now(timezone.utc)
        q = self.quote_buy(size_sol=size_sol, price=price, res_quote_sol=res_quote_sol, mcap_sol=mcap_sol, decimals=decimals,
                           program_label=program_label, pool_fee=pool_fee, quote_class=quote_class)
        if not q.ok:
            return q
        eff_price, qty_raw, fee_sol = q.price, q.token_delta, q.fee_sol
        pid = ledger.open_position(conn, book=self.book, mint=mint, pool=pool, qty_raw=qty_raw, cost_sol=size_sol,
                                   entry_price=eff_price, decision_id=decision_id, fees_sol=fee_sol, ts=ts, hold_s=hold_s, strategy=strategy,
                                   add_hold_s=add_hold_s)
        fid = ledger.record_fill(conn, order_id=None, book=self.book, mint=mint, side="buy", token_delta=qty_raw,
                                 sol_delta_lamports=-int(size_sol * config.LAMPORTS_PER_SOL), price_sol=eff_price,
                                 fee_lamports=int(fee_sol * config.LAMPORTS_PER_SOL), verified_by="model", ts=ts)
        return PaperFill(True, pid, fid, eff_price, -size_sol, qty_raw, fee_sol)

    quote_sell = _QuoteSell()

    @staticmethod
    def _quote_sell_impl(*, position: dict, price: float | None, res_quote_sol: float | None, mcap_sol: float | None,
                         program_label: str | None, pool_fee: float | None = None, quote_class: str | None = None,
                         book: str | None = None, market=None) -> float:
        """What a full ``sell`` of ``position`` would bring, written nowhere: the book plans with it before live money goes out.
        Rejects NaN/Inf/non-positive prices cleanly so ``bool(NaN) == True`` never bypasses the fallback."""
        px = _valid_price(price)
        if px is None:
            px = _valid_price(position.get("last_mark_price"))
        if px is None:
            px = _valid_price(position.get("entry_price"))
        if px is None:
            return 0.0
        try:
            qty = int(position["qty"])
        except (KeyError, TypeError, ValueError):
            return 0.0
        if qty <= 0:
            return 0.0
        dec = _resolve_decimals(position, program_label, book=book, market=market)
        if dec is None:
            return 0.0
        gross = qty / (10 ** dec) * px
        if not math.isfinite(gross) or gross <= 0.0:
            return 0.0
        c = exit_cost_fraction(gross, res_quote_sol, mcap_sol, program_label, pool_fee, quote_class=quote_class)
        if not math.isfinite(c):
            return 0.0
        proceeds = gross * (1.0 - min(1.0, max(0.0, c)))
        return proceeds if math.isfinite(proceeds) and proceeds >= 0.0 else 0.0

    def sell(self, conn, *, position: dict, decision_id: int | None, price: float | None, res_quote_sol: float | None,
             mcap_sol: float | None, program_label: str | None, forced_kind: str | None, pool_fee: float | None = None,
             quote_class: str | None = None, ts: datetime | None = None, fraction: float = 1.0, market=None) -> PaperFill:
        ts = ts or datetime.now(timezone.utc)
        pid = int(position["id"])
        if price is not None:
            if isinstance(price, bool):
                return PaperFill(False, pid, None, 0.0, 0.0, 0, 0.0, "invalid price")
            try:
                pf = float(price)
            except (TypeError, ValueError):
                return PaperFill(False, pid, None, 0.0, 0.0, 0, 0.0, "invalid price")
            if not math.isfinite(pf):
                return PaperFill(False, pid, None, 0.0, 0.0, 0, 0.0, "non-finite price")
            px = pf if pf > 0.0 else None
        else:
            px = None
        if px is None:
            px = _valid_price(position.get("last_mark_price"))
        if px is None:
            px = _valid_price(position.get("entry_price"))
        if px is None:
            return PaperFill(False, pid, None, 0.0, 0.0, 0, 0.0, "invalid price")
        try:
            frac = float(fraction)
        except (TypeError, ValueError):
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "invalid fraction")
        if not math.isfinite(frac) or frac <= 0.0:
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "invalid fraction")
        frac = min(1.0, frac)
        qty_total = int(position["qty"])
        if qty_total <= 0:
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "zero quantity")
        qty_raw = int(qty_total * frac) if frac < 0.999 else qty_total
        if qty_raw <= 0:
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "zero quantity")
        decimals = _resolve_decimals(position, program_label, book=self.book, market=market if market is not None else self.market)
        if decimals is None:
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "invalid decimals")
        gross = qty_raw / (10 ** decimals) * px
        if not math.isfinite(gross) or gross <= 0.0:
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "non-finite gross")
        c = exit_cost_fraction(gross, res_quote_sol, mcap_sol, program_label, pool_fee, quote_class=quote_class)
        ff = fee_fraction(gross, mcap_sol, pool_fee, program_label, quote_class=quote_class)
        if not (math.isfinite(c) and math.isfinite(ff)):
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "non-finite cost")
        c = min(1.0, max(0.0, c))
        proceeds = gross * (1.0 - c)
        fee_sol = max(0.0, gross * ff)
        eff_exit_price = px * (1.0 - c)
        if not (math.isfinite(proceeds) and math.isfinite(fee_sol) and math.isfinite(eff_exit_price)):
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "non-finite proceeds")
        if frac < 0.999:   # partial: shrink the position, realise the sold part
            cost_part = float(position["cost_sol"]) * frac
            if not math.isfinite(cost_part) or cost_part < 0.0:
                return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "non-finite cost_part")
            realized = ledger.realize_partial(conn, position_id=pid, qty_raw=qty_raw,
                                              cost_part=cost_part, proceeds_sol=proceeds,
                                              fees_sol=fee_sol, price=px, ts=ts)
            if realized is None:
                return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "position not open")
            fid = ledger.record_fill(conn, order_id=None, book=self.book, mint=position["mint"], side="sell", token_delta=-qty_raw,
                                     sol_delta_lamports=int(proceeds * config.LAMPORTS_PER_SOL), price_sol=eff_exit_price,
                                     fee_lamports=int(fee_sol * config.LAMPORTS_PER_SOL), verified_by="model", ts=ts)
            return PaperFill(True, pid, fid, eff_exit_price, proceeds, -qty_raw, fee_sol, reason=f"partial {frac:.2f} realized {realized:+.5f} SOL")
        realized = ledger.close_position(conn, position_id=pid, exit_price=eff_exit_price,
                                         proceeds_sol=proceeds, fees_sol=fee_sol, decision_id=decision_id,
                                         forced_kind=forced_kind, ts=ts)
        if realized is None:
            return PaperFill(False, pid, None, px, 0.0, 0, 0.0, "position not open")
        fid = ledger.record_fill(conn, order_id=None, book=self.book, mint=position["mint"], side="sell", token_delta=-qty_raw,
                                 sol_delta_lamports=int(proceeds * config.LAMPORTS_PER_SOL), price_sol=eff_exit_price,
                                 fee_lamports=int(fee_sol * config.LAMPORTS_PER_SOL), verified_by="model", ts=ts)
        return PaperFill(True, pid, fid, eff_exit_price, proceeds, -qty_raw, fee_sol,
                         reason=f"realized {realized:+.5f} SOL")
