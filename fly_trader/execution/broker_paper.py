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


class PaperBroker:
    def __init__(self, book: str):
        from ..markets import MARKETS
        paper = {b for m in MARKETS.values() for b in (*m.paper_books, *m.extra_books)}
        assert book in paper or book.startswith("replay_"), book   # the race books of every market; replay_* for tests
        self.book = book

    @staticmethod
    def quote_buy(*, size_sol: float, price: float | None, res_quote_sol: float | None, mcap_sol: float | None, decimals: int,
                  program_label: str | None, pool_fee: float | None = None, quote_class: str | None = None) -> PaperFill:
        """What ``buy`` would fill, written nowhere (``position_id`` None): the book plans its entries with it before live
        money goes out, then books them (live money first, CLAUDE.md)."""
        if size_sol is None or not math.isfinite(float(size_sol)) or float(size_sol) <= 0:
            return PaperFill(False, None, None, 0.0, 0.0, 0, 0.0, "invalid size")
        if price is None or not math.isfinite(float(price)) or float(price) <= 0:
            return PaperFill(False, None, None, 0.0, 0.0, 0, 0.0, "no price")
        if res_quote_sol is None or not math.isfinite(float(res_quote_sol)) or float(res_quote_sol) <= 0:
            return PaperFill(False, None, None, float(price), 0.0, 0, 0.0, "no liquidity estimate")
        if mcap_sol is not None and not math.isfinite(float(mcap_sol)):
            return PaperFill(False, None, None, float(price), 0.0, 0, 0.0, "invalid mcap")
        if decimals is None or int(decimals) < 0:
            return PaperFill(False, None, None, float(price), 0.0, 0, 0.0, "invalid decimals")
        size_sol = float(size_sol); price = float(price); res_quote_sol = float(res_quote_sol); dec = int(decimals)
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

    @staticmethod
    def quote_sell(*, position: dict, price: float | None, res_quote_sol: float | None, mcap_sol: float | None, program_label: str | None,
                   pool_fee: float | None = None, quote_class: str | None = None) -> float:
        """What a full ``sell`` of ``position`` would bring, written nowhere: the book plans with it before live money goes out."""
        price = price or float(position.get("last_mark_price") or position.get("entry_price") or 0.0)
        d = position.get("decimals")
        dec = 6 if d is None else int(d)
        gross = int(position["qty"]) / (10 ** dec) * price
        return gross * (1.0 - exit_cost_fraction(gross, res_quote_sol, mcap_sol, program_label, pool_fee, quote_class=quote_class))

    def sell(self, conn, *, position: dict, decision_id: int | None, price: float | None, res_quote_sol: float | None,
             mcap_sol: float | None, program_label: str | None, forced_kind: str | None, pool_fee: float | None = None,
             quote_class: str | None = None, ts: datetime | None = None, fraction: float = 1.0) -> PaperFill:
        ts = ts or datetime.now(timezone.utc)
        price = price or float(position.get("last_mark_price") or position.get("entry_price") or 0.0)
        fraction = float(min(1.0, max(0.0, fraction)))
        qty_raw = int(int(position["qty"]) * fraction) if fraction < 0.999 else int(position["qty"])
        d = position.get("decimals")
        decimals = 6 if d is None else int(d)
        gross = qty_raw / (10 ** decimals) * price
        c = exit_cost_fraction(gross, res_quote_sol, mcap_sol, program_label, pool_fee, quote_class=quote_class)
        proceeds = gross * (1.0 - c)
        fee_sol = gross * fee_fraction(gross, mcap_sol, pool_fee, program_label, quote_class=quote_class)
        if fraction < 0.999:   # partial: shrink the position, realise the sold part
            realized = ledger.realize_partial(conn, position_id=int(position["id"]), qty_raw=qty_raw,
                                              cost_part=float(position["cost_sol"]) * fraction, proceeds_sol=proceeds,
                                              fees_sol=fee_sol, price=price, ts=ts)
            if realized is None:
                return PaperFill(False, int(position["id"]), None, price, 0.0, 0, 0.0, "position not open")
            fid = ledger.record_fill(conn, order_id=None, book=self.book, mint=position["mint"], side="sell", token_delta=-qty_raw,
                                     sol_delta_lamports=int(proceeds * config.LAMPORTS_PER_SOL), price_sol=price * (1.0 - c),
                                     fee_lamports=int(fee_sol * config.LAMPORTS_PER_SOL), verified_by="model", ts=ts)
            return PaperFill(True, int(position["id"]), fid, price * (1.0 - c), proceeds, -qty_raw, fee_sol, reason=f"partial {fraction:.2f} realized {realized:+.5f} SOL")
        realized = ledger.close_position(conn, position_id=int(position["id"]), exit_price=price * (1.0 - c),
                                         proceeds_sol=proceeds, fees_sol=fee_sol, decision_id=decision_id,
                                         forced_kind=forced_kind, ts=ts)
        if realized is None:
            return PaperFill(False, int(position["id"]), None, price, 0.0, 0, 0.0, "position not open")
        fid = ledger.record_fill(conn, order_id=None, book=self.book, mint=position["mint"], side="sell", token_delta=-qty_raw,
                                 sol_delta_lamports=int(proceeds * config.LAMPORTS_PER_SOL), price_sol=price * (1.0 - c),
                                 fee_lamports=int(fee_sol * config.LAMPORTS_PER_SOL), verified_by="model", ts=ts)
        return PaperFill(True, int(position["id"]), fid, price * (1.0 - c), proceeds, -qty_raw, fee_sol,
                         reason=f"realized {realized:+.5f} SOL")
