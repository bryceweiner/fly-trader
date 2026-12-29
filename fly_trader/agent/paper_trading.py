"""One trading minute of a paper book — the rules both race books share (the selector's and the fly's):

exits: positions held their own hold (the strategy's, stored on the position) or ``horizon_s`` are sold at this minute's
price (or the last traded price: the training label's exit), and earlier a position whose minute closed at its
take-profit line (``take_profit_x``: a buy of a coin trading far below its high since graduation is sold once it doubles,
config.TAKE_PROFIT_X / TAKE_PROFIT_DIP; its token is not bought again before its hold would have ended), and a Solana
position whose coin fell 25 % under its 5-minute high after its entry at that crash's price (agent/crash_exit.py; its
token is not bought again for ``CRASH_REBUY_COOLDOWN_MIN``, rail 'crashed');
entries: scores at or above the book's line open a position sized from the book's certainty bands
(``agent/sizing.py``), one position per token, unless blocked (global kill switch, paused entries, the book's own
drawdown halt, a minute traded more than ``ENTRY_MAX_LAG_S`` after its end, or the caller's ``block``); a pick of a token
the book holds is an add (``REPICK_ADD_*``, kind '<kind>_add') once per position when it comes ``REPICK_ADD_MIN_S`` or
more after the entry at or below ``1 - REPICK_ADD_DIP`` of the entry price: bought into the same position, sized as the
pick with the position's cost counted against the caps, and the position then held its hold from the add; marks and wealth
per minute (positions net of exit cost, exposure at cost, drawdown ≥ 0); the book's drawdown halt is checked on its own
peak (``rails.check_book_drawdown``). Every score, entry, exit and blocked pick is a ``decisions`` row.

The rules are named lists in precedence order, each naming the markets.RULES row that scopes it where it is
chain-scoped: ``EXIT_RULES`` (hold, crash, take_profit: the first that fires sells a position) and ``ENTRY_BLOCKS``
(the minute's: the caller's block, stale minute, kill switch, paused, book halted; the pick's: held, took profit,
crashed, denied, sizing: the first that fires is a blocked pick's rail). ``plan_minute`` walks them.

Live money first (CLAUDE.md): ``plan_minute`` decides the minute without booking a trade -- the exits due and what they
would bring, the entries on the cash and tokens that leaves, each paper fill quoted (``PaperBroker.quote_*``, the numbers
the booking writes) -- so a live mirror can send the wallet's orders from its ``entries`` before ``book_minute`` books
the paper trades (agent/fly_session.FlyBook books them only after every chain's live orders are out).
``trade_minute`` is both in one call, the plan's entries handed to ``on_entries`` in between.

Costs (market/exit_cost.py): a sale or a mark pays the mint's last known pool fee when its minute reported none
(``Minute.fee``), and an RH coin quoted in another asset than ETH pays its route through the base (``Minute.cost_label``).
Each entry hands the live mirrors its fill's all-in price (``ref_price``: the decision's price × (1 + its modelled cost)),
the most a live buy of it may pay (``MAX_ENTRY_CHASE`` above it).
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import crash_exit, handover, rails, regime, sizing
from .. import config
from ..execution import ledger
from ..market.exit_cost import exit_cost_fraction


def take_profit_base(ctx, market, mint: str, price: float | None) -> float | None:
    """The base take-profit line of a buy of ``mint`` at ``price``, a multiple of its entry price: ``config.TAKE_PROFIT_X``
    when its chain takes profits (``market.has('take_profit')``: ``TAKE_PROFIT_CHAINS``) and the coin trades at least
    ``TAKE_PROFIT_DIP`` below its high since graduation (``ctx.high``: this minute's close included), else None (held its hold)."""
    high = getattr(ctx, "high", None)
    if config.TAKE_PROFIT_X <= 0 or not market.has("take_profit") or high is None or not price:
        return None
    hi = high(mint)
    return float(config.TAKE_PROFIT_X) if hi and price <= hi * (1.0 - config.TAKE_PROFIT_DIP) else None


def take_profit_x(ctx, market, mint: str, price: float | None) -> float | None:
    """The take-profit line a buy takes: the base rule's (``take_profit_base``), or where the chain has the choice (Robinhood
    Chain: markets.RULES 'take_profit_choice') the line its recent trades favour (agent/regime.ExitChoice, ``ctx.engine.exits``)
    when one beat the base rule. Stored on the entry decision (``detail.take_profit_x``, the base rule's beside it as
    ``tp_base_x``), so a live position of the same decision carries it too (execution/ledger.open_positions)."""
    base = take_profit_base(ctx, market, mint, price)
    choice = getattr(getattr(ctx, "engine", None), "exits", None)
    if choice is None or config.TAKE_PROFIT_X <= 0 or not market.has("take_profit") or not price:
        return base
    return choice.line(base)


def at_take_profit(p: dict, price: float | None) -> bool:
    """Whether ``price`` (a minute's close) reached open position ``p``'s take-profit line."""
    x = p.get("take_profit_x")
    if x is None or price is None or isinstance(x, bool) or isinstance(price, bool):
        return False
    try:
        x_f = float(x)
        entry = float(p.get("entry_price") or 0.0)
        px = float(price)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(x_f) and math.isfinite(entry) and math.isfinite(px)):
        return False
    return x_f > 0.0 and entry > 0.0 and px > 0.0 and px >= x_f * entry


def at_stop_loss(p: dict, price: float | None) -> bool:
    """Whether ``price`` (a minute's close) breached open position ``p``'s stop-loss fraction ``stop_loss_frac`` in (0, 1)."""
    sl = p.get("stop_loss_frac")
    if sl is None or price is None:
        return False
    try:
        sl_f = float(sl)
        entry = float(p.get("entry_price") or 0.0)
        px = float(price)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(sl_f) and np.isfinite(entry) and np.isfinite(px)):
        return False
    return 0.0 < sl_f < 1.0 and entry > 0.0 and px > 0.0 and px <= entry * (1.0 - sl_f)


def cooling(conn, book: str, market, m1, horizon_s: float, *, active_book: str | None = None) -> tuple[set, set]:
    """(tokens ``book`` sold at their take-profit line whose position's hold has not ended by ``m1``, tokens it sold in a crash
    exit within ``CRASH_REBUY_COOLDOWN_MIN`` of ``m1``): neither is bought again yet. A take-profit's token waits until it
    would have been sold (the walk-forward that set the rule had one position per coin per hold); the wallet's rebuys within
    an hour of a crash sale lost 25 of 29 times (2026-11-07..18). The active live-seat paper book
    (``handover.active_paper_book(conn, market.chain)`` — ``paper_selector`` or ``paper_fly``), which the wallet mirrors,
    also counts the wallet's own crash sales; non-leading race books count only their own; take-profits are always the book's
    own. The crash cooldown only on a chain with it (``market.has('crash_rebuy_cooldown')``)."""
    cool = float(config.CRASH_REBUY_COOLDOWN_MIN) * 60.0 if market.has("crash_rebuy_cooldown") else 0.0
    if active_book is None and cool > 0:
        active_book = handover.active_paper_book(conn, market.chain)
    books = [book] + ([market.live_book] if cool > 0 and book == active_book else [])
    rows = conn.execute("""SELECT p.mint, p.forced_exit_kind AS k FROM positions p LEFT JOIN decisions d ON d.id = p.entry_decision_id
                           WHERE p.book = ANY(%(books)s) AND p.status = 'closed' AND p.forced_exit_kind IN ('take_profit', 'crash') AND p.closed_at > %(m1)s - interval '1 day'
                             AND ((p.forced_exit_kind = 'take_profit' AND p.book = %(book)s
                                   AND p.opened_at + make_interval(secs => COALESCE(p.hold_s, (d.detail->>'hold_s')::float, %(h)s)) > %(m1)s)
                               OR (p.forced_exit_kind = 'crash' AND %(cool)s > 0 AND p.closed_at > %(m1)s - make_interval(secs => %(cool)s)))""",
                        {"books": books, "book": book, "m1": m1, "h": horizon_s, "cool": cool}).fetchall()
    return {r["mint"] for r in rows if r["k"] == "take_profit"}, {r["mint"] for r in rows if r["k"] == "crash"}


def added_to(conn, kind: str, position_ids: list) -> set:
    """Open positions (of ``position_ids``) that already had their one re-pick add: an add decision of ``kind``
    ('<kind>_add') whose paper fill went through (no rail)."""
    if not position_ids:
        return set()
    rows = conn.execute("""SELECT DISTINCT (detail->>'add_to')::bigint AS pid FROM decisions WHERE kind = %s AND rail IS NULL
                           AND (detail->>'add_to')::bigint = ANY(%s)""", (kind, list(position_ids))).fetchall()
    return {int(r["pid"]) for r in rows}


def add_due(market, p: dict | None, m1, price: float | None) -> bool:
    """Whether a pick of open position ``p``'s token at ``price`` is a re-pick add (before the one-per-position check): adds
    on on the chain (``market.has('repick_add')``: ``REPICK_ADD_CHAINS``), ``REPICK_ADD_MIN_S`` past its entry, at or below
    ``1 - REPICK_ADD_DIP`` of its entry price."""
    if p is None or config.REPICK_ADD_DIP <= 0 or not market.has("repick_add") or not price:
        return False
    entry = float(p.get("entry_price") or 0.0)
    return entry > 0 and (m1 - p["opened_at"]).total_seconds() >= config.REPICK_ADD_MIN_S and price <= entry * (1.0 - config.REPICK_ADD_DIP)


@dataclass(frozen=True, eq=False)
class Rows:
    """The minute's per-row arguments beside its scores, each None or one value per row, built once by the caller from its
    strategy stack's decision (train/strategies.decide: ``Rows.of``). All None, the book trades exactly as the
    single-strategy engine (``table`` and ``horizon_s`` for every row).

    ``holds`` (s), ``strategies``, ``tables`` (sizing); ``allow`` / ``reasons``: a row the book is denied is recorded
    blocked with its reason ('filtered' without one). ``live_allow``: what the wallet may buy where that differs from this
    book: a row the book is denied but ``live_allow`` allows is planned for the live mirror alone (``live_only``: its own
    entry decision, quoted and sized as the book would; never booked here, the book's cash and holdings untouched) -- the
    fly's learned veto binds its paper book while the selector holds the seat. ``size_margins`` / ``correctness``
    (decide's ``size_margin`` / ``pclean``): where the strategy's correctness sizes a row, its band is read at that margin
    instead of score − line; every decision, entry and rebuy carries both (``size_margin``, ``correctness``: the console's
    correctness %), so a live mirror sizes it the same. ``marks`` (a dict per row): carried the same way; its ``stake_x``
    multiplies the row's stake (agent/rising_clean.py)."""
    holds: object = None
    strategies: object = None
    tables: list | None = None
    allow: object = None
    reasons: object = None
    live_allow: object = None
    size_margins: object = None
    correctness: object = None
    marks: list | None = None
    stop_losses: object = None

    @classmethod
    def of(cls, d: dict | None, *, live_allow=None, marks=None) -> Rows:
        """The rows of strategy-stack decision ``d`` (None: a model without a stack, its one line and table for every row)."""
        if d is None:
            return cls(live_allow=live_allow, marks=marks)
        return cls(holds=d["hold_s"], strategies=d["strategy"], tables=d["tables"], allow=d.get("allow"), reasons=d.get("reason"), live_allow=live_allow,
                   size_margins=d.get("size_margin"), correctness=d.get("pclean"), marks=marks, stop_losses=d.get("stop_loss_frac"))


@dataclass(frozen=True)
class Rule:
    """One named rule of a paper minute (``EXIT_RULES``, ``ENTRY_BLOCKS``). ``scope``: the markets.RULES row that says on
    which chains it applies, where it is chain-scoped; that cell is read where it always was (the crash watch's held coins,
    the take-profit line ``take_profit_x`` sets at the entry, ``cooling``), not again here."""
    name: str
    check: Callable
    scope: str | None = None


# ---------------------------------------------------------------- exit rules
# Each open position, in this order: the first rule that fires sells it. ``check(ctx, position, held_s, horizon_s)`` ->
# (its forced kind: None for a sale by time, its sale's price: None sells at the last mark's or the entry's), or None.

def _exit_hold(ctx, p, held, horizon_s):
    """Held its own hold (the strategy's, stored on the position) or ``horizon_s``: sold at this minute's price (or the
    last traded price: the training label's exit)."""
    return (None, ctx.prices.get(p["mint"])) if held >= float(p.get("hold_s") or horizon_s) else None


def _exit_crash(ctx, p, held, horizon_s):
    """Its coin fell 25 % under its 5-minute high after its entry (agent/crash_exit.WATCH): sold at that crash's price."""
    c = crash_exit.WATCH.crashed(p["mint"], p["opened_at"])
    return ("crash", c[1]) if c else None


def _exit_stop_loss(ctx, p, held, horizon_s):
    """Its minute closed at or below its stop-loss line (``at_stop_loss``): on a minute's own close, never on a stale one."""
    px = ctx.prices.get(p["mint"])
    return ("stop_loss", px) if getattr(ctx, "lag_s", 0.0) <= config.ENTRY_MAX_LAG_S and at_stop_loss(p, px) else None


def _exit_take_profit(ctx, p, held, horizon_s):
    """Its minute closed at its take-profit line (``at_take_profit``): on a minute's own close, never on a minutes-old one."""
    px = ctx.prices.get(p["mint"])
    return ("take_profit", px) if getattr(ctx, "lag_s", 0.0) <= config.ENTRY_MAX_LAG_S and at_take_profit(p, px) else None


EXIT_RULES = (Rule("hold", _exit_hold), Rule("crash", _exit_crash, "crash_exit"),
              Rule("stop_loss", _exit_stop_loss), Rule("take_profit", _exit_take_profit, "take_profit"))


def plan_exits(ctx, broker, opens: list, horizon_s: float) -> list:
    """The minute's exits: each position of ``opens`` the first of ``EXIT_RULES`` sells, quoted (``PaperBroker.quote_sell``)
    but not booked, as (position, held s, its sale's arguments, what it would bring, forced kind: None by time)."""
    exits = []
    for p in opens:
        held = (ctx.m1 - p["opened_at"]).total_seconds()
        hit = next((h for h in (r.check(ctx, p, held, horizon_s) for r in EXIT_RULES) if h is not None), None)
        if hit is None:
            continue
        why, sell_px = hit
        px = sell_px or float(p.get("last_mark_price") or p["entry_price"])
        kw = dict(price=sell_px, res_quote_sol=ctx.resqs.get(p["mint"]) or ctx.last_resq(p["mint"]), mcap_sol=ctx.mcap(p["mint"], px),
                  program_label=ctx.cost_label(p["mint"], p.get("program_label")), pool_fee=ctx.fee(p["mint"]),
                  quote_class=ctx.quote_class(p["mint"]) if hasattr(ctx, "quote_class") else None)
        exits.append((p, held, kw, broker.quote_sell(position=p, **kw), why))
    return exits


# ---------------------------------------------------------------- entry blocks
# A pick (a row at or above its line) is blocked by the first of these that fires, its rail on a 'blocked' decision: the
# minute's own (``MINUTE_BLOCKS``, read once a minute: ``check(minute)``), then the pick's (``PICK_BLOCKS``:
# ``check(minute, pick)``). Each returns its rail, or None to let the pick through. A re-pick add (``_Minute.add``) is
# decided before the pick's blocks: only the minute's and the caller's ``allow`` stop it.

def _caller_block(mn):
    """The caller's ``block``."""
    return mn.block or None


def _stale_minute(mn):
    """A minute traded long after its end (a lagging stream): its price is old, a buy now would pay a newer one (paper and
    live alike)."""
    return "stale minute" if mn.ctx.lag_s > config.ENTRY_MAX_LAG_S else None


def _kill_switch(mn):
    """The book's market's kill switch (its circuit, agent/rails.py): no entries on the chain."""
    return "kill switch" if mn.circuit and mn.circuit["kill_switch"] else None


def _entries_paused(mn):
    """Entries paused on the book's market (its circuit's ``entries_paused``, the console's pause)."""
    return "paused" if mn.circuit and mn.circuit["entries_paused"] else None


def _book_halted(mn):
    """The book's own drawdown halt (``rails.check_book_drawdown``): paper-only halt never blocks ``live_only_plan``."""
    return None if mn.live_only_plan else ("book halted" if rails.book_halted(mn.conn, mn.book) else None)


def _held(mn, pk):
    """One position per token: one the book holds, or bought earlier this minute."""
    return "held" if pk.mint in mn.open_mints else None


def _took_profit(mn, pk):
    """A token it took profit on, until its position's hold would have ended (``cooling``)."""
    return "took profit" if pk.mint in mn.tp_held and pk.mint not in mn.open_mints else None


def _crashed(mn, pk):
    """A token it sold in a crash exit, for ``CRASH_REBUY_COOLDOWN_MIN`` (``cooling``)."""
    return "crashed" if pk.mint in mn.crash_held and pk.mint not in mn.open_mints else None


def _denied(mn, pk):
    """The caller's ``allow`` denies the row: its reason (``reasons``), else 'filtered'."""
    if not pk.denied:
        return None
    return str(mn.rows.reasons[pk.k]) if mn.rows.reasons is not None else "filtered"


def _rotator_paused(mn, pk):
    """Strategy paused by the adaptive rotator (agent/regime.StrategyRotator: multiplier hit 0.0)."""
    return "rotator_paused" if pk.rot_mult <= 0.0 else None


def _sizing(mn, pk):
    """Sized to nothing (agent/sizing.size_position): the decision's reason is the sizing's."""
    return "sizing" if pk.size <= 0 else None


MINUTE_BLOCKS = (Rule("block", _caller_block), Rule("stale_minute", _stale_minute), Rule("kill_switch", _kill_switch), Rule("paused", _entries_paused),
                 Rule("book_halted", _book_halted))
PICK_BLOCKS = (Rule("held", _held), Rule("took_profit", _took_profit, "take_profit"), Rule("crashed", _crashed, "crash_rebuy_cooldown"),
               Rule("denied", _denied), Rule("rotator_paused", _rotator_paused, "strategy_rotator"), Rule("sizing", _sizing))
ENTRY_BLOCKS = MINUTE_BLOCKS + PICK_BLOCKS


@dataclass
class _Pick:
    """A row at or above its line, sized (``_Minute.pick``)."""
    k: int
    mint: str
    info: dict
    score: float
    line: float
    strategy: str | None
    table: list | None
    margin: float | None     # where correctness sizes it, the margin its bands are read at
    cx: dict                 # what its decisions, entry and rebuy carry: correctness, size margin, the caller's marks
    denied: bool             # by the caller's ``allow``
    rot_mult: float = 1.0    # adaptive strategy rotator stake multiplier (agent/regime.StrategyRotator)
    size: float = 0.0
    why: str = ""            # the sizing's reason (an add the caps left no room for: the add's)


class _Minute:
    """One book's minute while ``plan_minute`` decides it: its beat, its exits, the book's cash and holdings after them,
    the minute's block, and what the plan collects. Two reads wait until a pick needs them, so the minute's queries stay
    one each: the cooldowns at its first pick (``cool``), the positions already added to at its first add."""

    def __init__(self, ctx, *, book, run_id, beat_no, broker, kind, n_rows, table, horizon_s, block, flat, rows,
                 live_bypass_rotator=False, reuse_beat_id=None, live_only_plan=False, decision_book=None):
        from ..markets import for_book
        conn = self.conn = ctx.conn; m1 = self.m1 = ctx.m1; self.ctx = ctx
        self.book, self.run_id, self.broker, self.kind, self.table, self.horizon_s, self.block, self.flat, self.rows = \
            book, run_id, broker, kind, table, horizon_s, block, flat, rows
        self.live_bypass_rotator = bool(live_bypass_rotator)
        self.live_only_plan = bool(live_only_plan)
        self.decision_book = decision_book or book
        self.rotator = regime.rotator_for(ctx, book)
        if reuse_beat_id is not None:
            self.beat = reuse_beat_id
        else:
            self.beat = conn.execute("INSERT INTO beats (run_id, ts, beat_no, n_slots_active, notes) VALUES (%s,%s,%s,%s,%s) RETURNING id",
                                     (run_id, m1, beat_no, n_rows, json.dumps({"minute": m1.isoformat(), "mints_traded": len(ctx.agg), "book": book}))).fetchone()["id"]
        self.market = for_book(book)                                                         # the book's market: its circuit, money settings and sizes
        if self.live_only_plan:
            self.exits = []
            self.opens = []
            live_opens = ledger.open_positions(conn, self.market.live_book)
            paper_opens = ledger.open_positions(conn, book) if book != self.market.live_book else []
            self.open_mints = {p["mint"] for p in live_opens} | {p["mint"] for p in paper_opens}
            self.open_by_mint = {p["mint"]: p for p in live_opens}
            self.open_by_mint.update({p["mint"]: p for p in paper_opens})
            self.paid = {p["mint"]: float(p["cost_sol"]) for p in paper_opens}
            self.paid.update({p["mint"]: float(p["cost_sol"]) for p in live_opens})
            self.rebuy = {}
            self.cash = self.market.capital()
            self.bankroll = self.cash
        else:
            opens = ledger.open_positions(conn, book)
            self.exits = plan_exits(ctx, broker, opens, horizon_s)
            leaving = {int(p["id"]) for p, *_ in self.exits}
            self.opens = [p for p in opens if int(p["id"]) not in leaving]; self.open_mints = {p["mint"] for p in self.opens}
            self.open_by_mint = {p["mint"]: p for p in self.opens}
            self.paid = {p["mint"]: float(p["cost_sol"]) for p in self.opens}; self.rebuy = {}      # a token it keeps: what it paid, this minute's verdict on buying it again
            self.cash = ledger.paper_cash(conn, book) + sum(q for _, _, _, q, _ in self.exits)
            self.bankroll = self.cash + sum(float(p["cost_sol"]) for p in self.opens)         # wealth at cost: the sizing base (agent/sizing.py)
        self.circuit = conn.execute("SELECT kill_switch, entries_paused FROM circuit_state WHERE id = %s", (self.market.circuit_id,)).fetchone()
        self.blocked = next((r for r in (b.check(self) for b in MINUTE_BLOCKS) if r is not None), None)
        self.tp_held = self.crash_held = None        # tokens it took profit on / sold in a crash, not bought again yet (``cool``)
        self.added = None                            # positions that had their re-pick add (read at the minute's first add)
        self.n_enter = self.n_add = 0; self.picks, self.entries, self.buys = [], [], []

    def pick(self, k: int, m: str, i: dict, sc, thr: float) -> _Pick | None:
        """Row ``k`` as a pick, sized; None under its line (a token the book keeps has that as this minute's verdict)."""
        rows = self.rows; strat = None if rows.strategies is None else rows.strategies[k]
        if not np.isfinite(sc) or sc < thr:
            if m in self.paid:
                self.rebuy[m] = {"score": float(sc), "threshold": thr,
                                 "why": f"{strat + ': ' if strat else ''}score {sc:.3f} < {thr:.3f}" if np.isfinite(thr) else "no strategy picks it"}
            return None
        self.picks.append((m, float(sc)))
        tab = rows.tables[k] if rows.tables is not None else self.table
        mg = None if rows.size_margins is None else float(rows.size_margins[k]); mg = mg if mg is not None and np.isfinite(mg) else None
        pc = None if rows.correctness is None else float(rows.correctness[k]); pc = pc if pc is not None and np.isfinite(pc) else None
        cx = {key: v for key, v in (("correctness", pc), ("size_margin", mg)) if v is not None}      # only where correctness sizes or scores the row
        if rows.marks is not None:
            cx.update(rows.marks[k])
        rot_mult = self.rotator.multiplier(strat) if self.rotator is not None else 1.0
        if self.rotator is not None:
            cx["rotator_mult"] = rot_mult
        pk = _Pick(k, m, i, float(sc), thr, strat, tab, mg, cx, rows.allow is not None and not bool(rows.allow[k]), rot_mult=rot_mult)
        pk.size, pk.why = self._size(pk)
        if rot_mult <= 0.0 and self.rotator is not None:
            pk.why = self.rotator.pause_reason(strat)
        return pk

    def _size(self, pk: _Pick, held_cost: float = 0.0, rotator_mult: float | None = None) -> tuple[float, str]:
        rm = pk.rot_mult if rotator_mult is None else rotator_mult
        return sizing.size_position(pk.score, pk.line, pk.table or [], self.bankroll, self.cash, pk.info["resq"], flat=self.flat, market=self.market,
                                    margin=pk.margin, creator_heavy=bool(pk.info.get("creator_heavy")), stake_x=pk.cx.get("stake_x", 1.0),
                                    held_cost=held_cost, rotator_mult=rm)

    def _args(self, pk: _Pick, size: float) -> dict:
        """A paper buy of ``size`` of the pick's token at this minute's price: ``PaperBroker.quote_buy`` / ``buy``'s arguments."""
        i = pk.info
        return dict(size_sol=size, price=i["price"], res_quote_sol=i["resq"], mcap_sol=i["mcap"], decimals=i["decimals"],
                    program_label=self.ctx.cost_label(pk.mint, i["program_label"]), pool_fee=self.ctx.fee(pk.mint),
                    quote_class=self.ctx.quote_class(pk.mint) if hasattr(self.ctx, "quote_class") else i.get("quote_class"))

    def cool(self) -> None:
        """The cooldowns (``cooling``), read once, at the minute's first pick, with this minute's own take-profits and crash
        sales, which are not booked yet."""
        if self.tp_held is not None:
            return
        self.tp_held, self.crash_held = cooling(self.conn, self.book, self.market, self.m1, self.horizon_s)
        self.tp_held |= {p["mint"] for p, _, _, _, why in self.exits if why == "take_profit"}
        if config.CRASH_REBUY_COOLDOWN_MIN > 0 and self.market.has("crash_rebuy_cooldown"):
            self.crash_held |= {p["mint"] for p, _, _, _, why in self.exits if why == "crash"}

    def add(self, pk: _Pick) -> bool:
        """A pick of a token the book holds, under its entry (``add_due``), is a re-pick add, once per position, unless the
        minute is blocked or the caller denies the row: an entry of kind '<kind>_add' into the position, sized as the pick
        with the position's cost against the caps, carrying ``add_to``, ``of_entry`` and ``hold_s`` (the position's new hold,
        from its entry decision's minute). True when it is one; one the caps leave no room for goes on to the blocks."""
        if self.live_only_plan:
            return False
        p = self.open_by_mint.get(pk.mint)
        if self.blocked or pk.denied or pk.rot_mult <= 0.0 or not add_due(self.market, p, self.m1, pk.info["price"]):
            return False
        if self.added is None:
            self.added = added_to(self.conn, f"{self.kind}_add", [int(q["id"]) for q in self.opens])
        if int(p["id"]) in self.added:
            return False
        size, pk.why = self._size(pk, held_cost=float(p["cost_sol"]))
        if size <= 0:
            return False
        m, i, sc, thr, strat, holds, horizon_s = pk.mint, pk.info, pk.score, pk.line, pk.strategy, self.rows.holds, self.horizon_s
        hk = float(holds[pk.k]) if holds is not None and holds[pk.k] is not None else float("nan")
        add_hold = hk if np.isfinite(hk) and hk > 0 else float(horizon_s)
        start = p.get("decision_ts") or p["opened_at"]          # the position's hold counts from its entry decision (paper and live)
        new_hold = max(float(p.get("hold_s") or horizon_s), (self.m1 - start).total_seconds() + add_hold)
        dip = float(i["price"]) / float(p["entry_price"]) - 1.0
        did = self.conn.execute("INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, book_targets, detail) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,false,%s,%s,%s) RETURNING id",
                                (self.beat, self.run_id, self.m1, m, i["pool"], f"{self.kind}_add", sc, size,
                                 f"add on a re-pick {dip:+.0%} from its entry: {strat + ': ' if strat else ''}score {sc:.3f} ≥ {thr:.3f}; {pk.why}", [self.book],
                                 json.dumps({"book": self.book, "add_to": int(p["id"]), "of_entry": p.get("entry_decision_id"), "dip": dip, "score": sc,
                                             "threshold": thr, "size_sol": size, "sizing": pk.why, "resq": i["resq"], "age_h": i["age_h"], "price": i["price"],
                                             "strategy": strat, "hold_s": new_hold, "add_hold_s": add_hold, **pk.cx}))).fetchone()["id"]
        args = self._args(pk, size)
        q = self.broker.quote_buy(**args)
        if q.ok:
            self.n_add += 1; self.cash -= size; self.added.add(int(p["id"])); self.buys.append((did, m, i, args, new_hold, strat, True))
            self.entries.append({"mint": m, "decision_id": did, "score": sc, "size_sol": size, "info": i, "threshold": thr, "table": pk.table,
                                 "hold_s": new_hold, "strategy": strat, "add_to": int(p["id"]), "of_entry": p.get("entry_decision_id"), **pk.cx,
                                 "ref_price": size / (q.token_delta / 10 ** int(i["decimals"]))})
        else:
            self.conn.execute("UPDATE decisions SET rail = %s, reason = %s WHERE id = %s", ("paper_fill", q.reason, did))
        self.verdict(pk, quote=True)                 # a live retry of its first buy still reads this minute's verdict
        return True

    def block_of(self, pk: _Pick) -> tuple[Rule | None, str | None]:
        """(the rule, its rail) of the first entry block that fires on ``pk`` -- the minute's own (rule None) first -- or
        (None, None): it is bought."""
        if self.blocked is not None:
            return None, self.blocked
        for r in PICK_BLOCKS:
            rail = r.check(self, pk)
            if rail is not None:
                return r, rail
        return None, None

    def blocked_pick(self, pk: _Pick, rule: Rule | None, rail: str) -> None:
        """A pick not taken: its 'blocked' decision; a token the book keeps gets this minute's verdict on buying it again; a
        pick only the caller's ``allow`` stops, sized, that ``live_allow`` lets the wallet buy goes to the live mirror alone.
        When ``live_bypass_rotator`` is set (so live uses its own rotator gate), a pick paused or sized below minimum solely
        by this paper book's rotator still emits a ``live_only`` entry at ``rotator_mult=1.0``."""
        if self.live_only_plan:
            if pk.mint in self.paid:
                self.verdict(pk, quote=not (self.blocked or pk.denied))
            return
        m, i = pk.mint, pk.info
        self.conn.execute("INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, rail, reason, detail) VALUES (%s,%s,%s,%s,%s,'blocked',%s,%s,false,%s,%s,%s)",
                          (self.beat, self.run_id, self.m1, m, i["pool"], pk.score, pk.size, rail, pk.why if rail in ("sizing", "rotator_paused") else f"{self.kind} pick not taken",
                           json.dumps({"book": self.decision_book, "score": pk.score, "threshold": pk.line, "sizing": pk.why, **pk.cx, "strategy": pk.strategy})))
        if m in self.paid:                   # it keeps the token: would this minute buy it again, and paper's fill now for what it paid
            self.verdict(pk, quote=not (self.blocked or pk.denied))
        la = self.rows.live_allow
        rot_blocked = self.live_bypass_rotator and rule is not None and (rule.name == "rotator_paused" or (rule.name == "sizing" and pk.rot_mult < 1.0))
        if rule is not None and rule.name == "denied" and la is not None and bool(la[pk.k]):
            if self.live_bypass_rotator and pk.rot_mult < 1.0:
                live_size, live_why = self._size(pk, rotator_mult=1.0)
                if live_size > 0:
                    self.enter(pk, live_rail=rail, size=live_size, why=live_why, rotator_mult=1.0)
            elif pk.size > 0:
                self.enter(pk, live_rail=rail)   # the wallet's buy alone: this book stays as it is
        elif rot_blocked:
            live_size, live_why = self._size(pk, rotator_mult=1.0)
            if live_size > 0:
                self.enter(pk, live_rail=rail, size=live_size, why=live_why, rotator_mult=1.0)

    def verdict(self, pk: _Pick, quote: bool) -> None:
        """``rebuy`` of a token the book keeps: its score and line, and where this minute would buy it again (``quote``:
        allowed, not blocked; the book's own cash aside) its sizing table and paper's fill price at this minute's price for
        what the book paid (``ref_price``), plus the pick's entry metadata for a live mirror's missed-entry catch-up, else
        why not."""
        m, i = pk.mint, pk.info
        q = self.broker.quote_buy(**self._args(pk, self.paid[m])) if quote else None
        if q is not None and q.ok:
            p = self.open_by_mint.get(m) or {}
            hk = float(self.rows.holds[pk.k]) if self.rows.holds is not None and self.rows.holds[pk.k] is not None else float("nan")
            hold_k = hk if np.isfinite(hk) and hk > 0 else float(self.horizon_s)
            tp_k = take_profit_x(self.ctx, self.market, m, i["price"])
            sl_raw = self.rows.stop_losses[pk.k] if self.rows.stop_losses is not None else None
            sl_k = float(sl_raw) if sl_raw is not None and np.isfinite(float(sl_raw)) and 0.0 < float(sl_raw) < 1.0 else None
            self.rebuy[m] = {"score": pk.score, "threshold": pk.line, **pk.cx,
                             "table": pk.table, "ref_price": self.paid[m] / (q.token_delta / 10 ** int(i["decimals"])),
                             "info": i, "strategy": pk.strategy, "hold_s": hold_k,
                             "take_profit_x": tp_k, "tp_base_x": take_profit_base(self.ctx, self.market, m, i["price"]),
                             "stop_loss_frac": sl_k,
                             "paper_entry_id": p.get("entry_decision_id"), "paper_book": self.book}
        else:
            self.rebuy[m] = {"score": pk.score, "threshold": pk.line, **pk.cx,
                             "why": self.blocked or (q.reason if q is not None else _denied(self, pk))}

    def enter(self, pk: _Pick, live_rail: str | None = None, *, size: float | None = None, why: str | None = None,
              rotator_mult: float | None = None) -> None:
        """The pick's entry decision, quoted at its size: this book's buy, or with ``live_rail`` (the caller's denial or
        rotator pause that binds this book, ``Rows.live_allow`` / ``live_bypass_rotator``) the wallet's alone (``live_only``),
        never booked here."""
        m, i, ctx, live = pk.mint, pk.info, self.ctx, (live_rail is not None or self.live_only_plan)
        use_size = pk.size if size is None else size
        use_why = pk.why if why is None else why
        cx = dict(pk.cx)
        if rotator_mult is not None:
            if self.rotator is not None:
                cx["rotator_mult"] = rotator_mult
            else:
                cx.pop("rotator_mult", None)
        pre = (f"live only ({live_rail} binds {self.book}): " if live_rail is not None
               else "live seat fallback: " if self.live_only_plan else "")
        hold_k = float(self.rows.holds[pk.k]) if self.rows.holds is not None else None
        tp_k = take_profit_x(ctx, self.market, m, i["price"])
        sl_raw = self.rows.stop_losses[pk.k] if self.rows.stop_losses is not None else None
        sl_k = float(sl_raw) if sl_raw is not None and np.isfinite(float(sl_raw)) and 0.0 < float(sl_raw) < 1.0 else None
        did = self.conn.execute("INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, m_hat, size_sol, forced, reason, book_targets, detail) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,false,%s,%s,%s) RETURNING id",
                                (self.beat, self.run_id, self.m1, m, i["pool"], f"{self.kind}_enter", pk.score, use_size,
                                 f"{pre}{pk.strategy + ': ' if pk.strategy else ''}score {pk.score:.3f} ≥ {pk.line:.3f}; {use_why}",
                                 None if live else [self.book],
                                 json.dumps({"book": self.decision_book, **({"live_only": True} if live else {}), "score": pk.score, "threshold": pk.line, "size_sol": use_size,
                                             "sizing": use_why, "resq": i["resq"], "age_h": i["age_h"], "price": i["price"], "strategy": pk.strategy, "hold_s": hold_k,
                                             "take_profit_x": tp_k, "tp_base_x": take_profit_base(ctx, self.market, m, i["price"]),
                                             "stop_loss_frac": sl_k, **cx}))).fetchone()["id"]
        args = self._args(pk, use_size)
        q = self.broker.quote_buy(**args)
        if not q.ok:
            self.conn.execute("UPDATE decisions SET rail = %s, reason = %s WHERE id = %s", ("paper_fill", q.reason, did))
            return
        ref = use_size / (q.token_delta / 10 ** int(i["decimals"]))
        if live:
            self.entries.append({"mint": m, "decision_id": did, "score": pk.score, "size_sol": use_size, "info": i, "threshold": pk.line, "table": pk.table, "hold_s": hold_k,
                                 "take_profit_x": tp_k, "stop_loss_frac": sl_k, "strategy": pk.strategy, "live_only": True, **cx, "ref_price": ref})
            return
        self.n_enter += 1; self.open_mints.add(m); self.cash -= use_size; self.buys.append((did, m, i, args, hold_k, pk.strategy, False))
        self.entries.append({"mint": m, "decision_id": did, "score": pk.score, "size_sol": use_size, "info": i, "threshold": pk.line, "table": pk.table, "hold_s": hold_k,
                             "strategy": pk.strategy, "take_profit_x": tp_k, "stop_loss_frac": sl_k, **cx, "ref_price": ref})

    def plan(self) -> dict:
        return {"book": self.book, "run_id": self.run_id, "kind": self.kind, "broker": self.broker, "beat_id": self.beat, "exits": self.exits, "buys": self.buys,
                "entries": self.entries, "entered": self.n_enter, "added": self.n_add, "picks": self.picks, "blocked": self.blocked, "market": self.market,
                "rebuy": self.rebuy}


def plan_minute(ctx, *, book: str, run_id: str, beat_no: int, broker, kind: str, mints: list, infos: list, scores, threshold,
                table: list | None, horizon_s: float, block: str | None = None, flat: bool = False, rows: Rows | None = None,
                live_bypass_rotator: bool = False, reuse_beat_id: int | None = None, live_only_plan: bool = False,
                decision_book: str | None = None) -> dict:
    """The minute's beat, exits and entries, decided and quoted but not booked: every entry and blocked pick is already a
    ``decisions`` row (the live mirror buys under the entry's id); ``book_minute`` books the rest.

    Each open position the first of ``EXIT_RULES`` sells; each row at or above its line (``threshold``, scalar or per row)
    is a pick: a re-pick add (``_Minute.add``) where one is due, else blocked by the first of ``ENTRY_BLOCKS`` that fires,
    else bought. ``rows``: the per-row arguments (``Rows``; left out, the single-strategy engine). ``flat``: every buy the
    same share of the bankroll (agent/sizing.size_position), the fly's rule (``config.FLY_SIZING``).

    ``rebuy``: each token the book keeps through the minute and has a row of, this minute's verdict on buying it again
    (``_Minute.verdict``). A live mirror tries a failed entry again only on such a buy, at that price (agent/fly_live.py,
    rh/live.py)."""
    mn = _Minute(ctx, book=book, run_id=run_id, beat_no=beat_no, broker=broker, kind=kind, n_rows=len(mints), table=table, horizon_s=horizon_s,
                 block=block, flat=flat, rows=rows or Rows(), live_bypass_rotator=live_bypass_rotator,
                 reuse_beat_id=reuse_beat_id, live_only_plan=live_only_plan, decision_book=decision_book)
    thr_v = np.broadcast_to(np.asarray(threshold, dtype=np.float64), (len(mints),)) if len(mints) else np.array([])
    for k, (m, i, sc) in enumerate(zip(mints, infos, scores)):
        pk = mn.pick(k, m, i, sc, float(thr_v[k]))
        if pk is None:
            continue
        mn.cool()                            # the minute's first pick reads the cooldowns: one query, never one a minute
        if mn.add(pk):                       # a re-pick add, before the blocks
            continue
        rule, rail = mn.block_of(pk)
        if rail is not None:
            mn.blocked_pick(pk, rule, rail)
        else:
            mn.enter(pk)
    return mn.plan()


def book_minute(ctx, plan: dict) -> dict:
    """Books ``plan`` (``plan_minute``): its exits, then its entries, at the prices it quoted; then the book's marks, its
    wealth and its drawdown halt."""
    conn, m1 = ctx.conn, ctx.m1
    book, beat, broker, market = plan["book"], plan["beat_id"], plan["broker"], plan["market"]
    n_exit = 0
    for p, held, kw, _, why in plan["exits"]:
        reason = (f"took profit: {kw['price'] / float(p['entry_price']) - 1:+.0%} over its entry (its ×{float(p['take_profit_x']):g} line)" if why == "take_profit"
                  else f"stop loss: {kw['price'] / float(p['entry_price']) - 1:+.0%} from its entry (its -{float(p['stop_loss_frac']):.0%} stop)" if why == "stop_loss"
                  else f"crash: sold at {kw['price'] / float(p['entry_price']) - 1:+.0%} from its entry, 25% under its 5-minute high" if why == "crash"
                  else f"held {held/60:.0f} min")
        did = conn.execute("INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced, reason, detail) VALUES (%s,%s,%s,%s,%s,%s,%s,false,%s,%s) RETURNING id",
                           (beat, plan["run_id"], m1, p["mint"], p["pool"], f"{plan['kind']}_exit", float(p["cost_sol"]), reason, json.dumps({"book": book}))).fetchone()["id"]
        broker.sell(conn, position=p, decision_id=did, forced_kind=why, ts=m1, **kw)
        n_exit += 1
    for did, m, i, args, hold_k, strat_k, add in plan["buys"]:          # an add: into the open position, held ``hold_k`` from its entry decision
        fill = broker.buy(conn, decision_id=did, mint=m, pool=i["pool"], ts=m1, hold_s=None if add else hold_k, strategy=strat_k,
                          add_hold_s=hold_k if add else None, **args)
        if not fill.ok:                                          # its own quote planned it: only a changed broker could refuse it now
            conn.execute("UPDATE decisions SET rail = %s, reason = %s WHERE id = %s", ("paper_fill", fill.reason, did))
    ledger.mark_positions(conn, book, ctx.prices, {}, m1)
    opens = ledger.open_positions(conn, book); gross_v = 0.0; exit_cost = 0.0; exposure = 0.0
    for p in opens:
        raw_px = p.get("last_mark_price")
        px = float(raw_px) if raw_px is not None and math.isfinite(float(raw_px)) and float(raw_px) > 0 else float(p["entry_price"] or 0.0)
        if not math.isfinite(px) or px < 0.0:
            px = 0.0
        d = p.get("decimals")
        gross = int(p["qty"]) / 10 ** (6 if d is None else int(d)) * px
        rq = ctx.resqs.get(p["mint"]) or ctx.last_resq(p["mint"])
        gross_v += gross; exposure += float(p["cost_sol"])
        qc = ctx.quote_class(p["mint"]) if hasattr(ctx, "quote_class") else None
        exit_cost += gross * exit_cost_fraction(gross, rq, ctx.mcap(p["mint"], px), ctx.cost_label(p["mint"], p.get("program_label")), ctx.fee(p["mint"]), quote_class=qc)
    cash = ledger.paper_cash(conn, book); positions_net = gross_v - exit_cost; wealth = cash + positions_net
    rebase = rails.book_rebase_at(conn, book)
    peak_row = conn.execute("SELECT max(wealth) AS pk FROM wealth_marks WHERE book = %s AND (%s::timestamptz IS NULL OR ts > %s)", (book, rebase, rebase)).fetchone()
    peak = max(float(peak_row["pk"] or 0.0), wealth)
    ledger.record_wealth_mark(
        conn, beat_id=beat, book=book, ts=m1,
        sol_free=cash, positions_value=positions_net, exit_cost=exit_cost,
        wealth=wealth, peak=peak, drawdown=(1.0 - wealth / peak) if peak > 0 else 0.0,
        exposure=exposure, n_open=len(opens),
    )
    rails.check_book_drawdown(conn, book, wealth, peak, drawdown=market.kill_drawdown(), unit=market.unit)   # the book's own kill switch
    picks = plan["picks"]
    return {"beat_id": beat, "entries": plan["entries"], "entered": plan["entered"], "added": plan.get("added", 0), "exited": n_exit, "open": len(opens), "cash": cash, "wealth": wealth,
            "picks": len(picks), "blocked": plan["blocked"], "top_scores": sorted(picks, key=lambda x: -x[1])[:5], "open_mints": sorted({p["mint"] for p in opens})}


def trade_minute(ctx, *, on_entries=None, **kw) -> dict:
    """``plan_minute`` (its arguments), the plan's entries handed to ``on_entries(beat_id, entries)`` before a paper trade is
    booked (a live mirror's orders go out there; what it returns is ``live``), then ``book_minute``."""
    plan = plan_minute(ctx, **kw)
    live = on_entries(plan["beat_id"], plan["entries"]) if on_entries is not None else None
    return {**book_minute(ctx, plan), "live": live}
