"""The two memecoin markets the one selector and fly trade: Solana (pump.fun graduates, SOL) and Robinhood Chain (Pons
graduates, native ETH).

A ``MarketSpec`` is everything that differs between them in the trading and accounting path: the unit its books keep
their money in, the book names, the rails circuit, the ui_settings keys, and the money settings (capital, the label size
every edge was measured at, the minimum position, the gas reserve, the kill-switch drawdown, the Kelly fraction). Money
settings are read from ``config`` at call time, so a test that monkeypatches config sees its value and Solana's are
exactly today's settings.

``k`` converts the few fixed-unit thresholds (eligibility, unit-bearing strategy triggers): SOL 1, RH = ETH per SOL at
build time (``config.RH_ETH_PER_SOL``). Shared functions take ``market=SOL`` as their default, so no Solana call site
changes.

``RULES`` says which chain-scoped rule applies on which chain, the one place that does (``MarketSpec.has``): every
"Solana only" / "Robinhood Chain only" / per-chain-list check reads it, so a rule moved onto or off a chain is one cell.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import config

SOLANA_CIRCUIT, KALSHI_CIRCUIT, RH_CIRCUIT = 1, 2, 3

# Which chain-scoped rule applies on which chain. A cell is True / False, fixed since the rule's study, or the name of the
# config setting that decides it, read at call time (an .env change and a test's monkeypatch both reach it): a list of
# chains (on where the chain is in it) or a switch. A rule's own off switch (TAKE_PROFIT_X 0, REPICK_ADD_DIP 0,
# CRASH_REBUY_COOLDOWN_MIN 0, RH_V4_ENABLED 0) stays in its logic: a cell says only where the rule may apply. Some rules'
# logic is still one chain's (the crash watch hears only Solana's swaps and only the Solana mirror sells a crash; the
# quiet bar's trigger reads Solana's picks and RH's eligibility returns before it; the rising book trades Solana; the
# take-profit choice replays RH's selector book): turning one on elsewhere needs that logic made the chain's too.
RULES: dict[str, dict[str, bool | str]] = {
    # rule                    Solana                         Robinhood Chain                read at
    "take_profit":          {"sol": "TAKE_PROFIT_CHAINS",  "rh": "TAKE_PROFIT_CHAINS"},   # agent/paper_trading.take_profit_base / take_profit_x
    "take_profit_choice":   {"sol": True,                  "rh": True},                   # agent/regime.ExitChoice, built by agent/minute_engine
    "repick_add":           {"sol": "REPICK_ADD_CHAINS",   "rh": "REPICK_ADD_CHAINS"},    # agent/paper_trading.add_due
    "crash_exit":           {"sol": True,                  "rh": False},                  # agent/crash_exit.Watch: the open positions it watches
    "crash_rebuy_cooldown": {"sol": True,                  "rh": False},                  # agent/paper_trading.cooling (PICK_BLOCKS 'crashed')
    "creator_held_filter":  {"sol": True,                  "rh": False},                  # agent/minute_engine.eligible: CREATOR_HELD_MAX
    "quiet_bar":            {"sol": True,                  "rh": False},                  # agent/regime.QuietBar, built by agent/minute_engine
    "clean_gate":           {"sol": True,                  "rh": False},                  # train/strategies: correctness's P(clean) bands and gate
    "rising_clean":         {"sol": True,                  "rh": False},                  # agent/fly_session (the wallet's doubling), ui/api/overview.rising
    "chain_verdict":        {"sol": True,                  "rh": True},                   # each chain trades only on its own per-chain holdout verdict:
                                                                                          # agent/selector_session.chain_deployable, fly_session.chain_passed
    "plain_v4":             {"sol": False,                 "rh": True},                   # plain v4 coins (rh/v4_universe: contract check, known-good
                                                                                          # templates, creator probe; minute_engine's refused list)
    "v4_wallet":            {"sol": False,                 "rh": "RH_V4_WALLET"},         # rh/live: the wallet buys plain v4 coins
}


@dataclass(frozen=True)
class MarketSpec:
    chain: str                       # 'sol' | 'rh'
    name: str                        # human name
    unit: str                        # 'SOL' | 'ETH'
    circuit_id: int
    selector_book: str
    fly_book: str
    live_book: str
    handover_key: str                # ui_settings key of the fly's live seat on this chain
    fly_status_key: str
    selector_status_key: str
    stream_status_key: str           # ui_settings key whose flushed_through gates this chain's minutes
    program_label: str               # TokenMeta.program_label of this market's pools (the cost model dispatches on it)
    _capital: str
    _label_size: str
    _min_position: str
    _gas_reserve: str
    _kill_drawdown: str
    _kelly_fraction: str             # config name of the chain's share of each band's Kelly fraction (agent/sizing.py)
    _max_position_fraction: str      # config name of the chain's optional max-position cap override (0 -> MAX_POSITION_FRACTION)
    _k: str | None                   # config name of ETH-per-SOL, None for SOL (k = 1)
    test_books: tuple[str, ...] = () # paper books on trial beside the race (agent/rising_clean.py)

    @property
    def books(self) -> tuple[str, str, str]:
        return self.selector_book, self.fly_book, self.live_book

    @property
    def paper_books(self) -> tuple[str, ...]:
        return self.selector_book, self.fly_book, *self.test_books

    def k(self) -> float:
        return 1.0 if self._k is None else float(getattr(config, self._k))

    def capital(self) -> float:
        return float(getattr(config, self._capital))

    def label_size(self) -> float:
        return float(getattr(config, self._label_size))

    def min_position(self) -> float:
        return float(getattr(config, self._min_position))

    def gas_reserve(self) -> float:
        return float(getattr(config, self._gas_reserve))

    def kill_drawdown(self) -> float:
        return float(getattr(config, self._kill_drawdown))

    def kelly_fraction(self) -> float:
        return float(getattr(config, self._kelly_fraction))

    def max_position_fraction(self) -> float:
        v = float(getattr(config, self._max_position_fraction))
        return v if v > 0 else float(config.MAX_POSITION_FRACTION)

    def has(self, rule: str) -> bool:
        """Whether chain-scoped rule ``rule`` applies on this chain (``RULES``; a setting's cell is read now). An unknown
        rule is a KeyError, not False: a misspelt rule must not switch itself off."""
        v = RULES[rule][self.chain]
        if isinstance(v, str):
            v = getattr(config, v)
            return self.chain in v if isinstance(v, (list, tuple, set, frozenset)) else bool(v)
        return v

    def min_resq(self) -> float:
        from .train.decisions import MIN_RESQ_SOL
        return MIN_RESQ_SOL * self.k()

    def min_vol_15m(self) -> float:
        from .train.decisions import MIN_VOL_15M_SOL
        return MIN_VOL_15M_SOL * self.k()


SOL = MarketSpec(chain="sol", name="Solana", unit="SOL", circuit_id=SOLANA_CIRCUIT, selector_book="paper_selector", fly_book="paper_fly",
                 live_book="live", handover_key="handover", fly_status_key="fly_status", selector_status_key="selector_status",
                 stream_status_key="pumpstream_status", program_label="Pump.fun Amm", _capital="CAPITAL_SOL", _label_size="LABEL_SIZE_SOL",
                 _min_position="MIN_POSITION_SOL", _gas_reserve="GAS_RESERVE_SOL", _kill_drawdown="KILL_SWITCH_DRAWDOWN",
                 _kelly_fraction="KELLY_FRACTION", _max_position_fraction="SOL_MAX_POSITION_FRACTION", _k=None, test_books=("paper_rising",))
RH = MarketSpec(chain="rh", name="Robinhood Chain", unit="ETH", circuit_id=RH_CIRCUIT, selector_book="paper_rh_selector", fly_book="paper_rh_fly",
                live_book="live_rh", handover_key="handover_rh", fly_status_key="fly_status_rh", selector_status_key="selector_status_rh",
                stream_status_key="rh_stream_status", program_label="Pons v4", _capital="RH_CAPITAL_ETH", _label_size="RH_LABEL_SIZE_ETH",
                _min_position="RH_MIN_POSITION_ETH", _gas_reserve="RH_GAS_RESERVE_ETH", _kill_drawdown="RH_KILL_SWITCH_DRAWDOWN",
                _kelly_fraction="RH_KELLY_FRACTION", _max_position_fraction="RH_MAX_POSITION_FRACTION", _k="RH_ETH_PER_SOL")
MARKETS = {"sol": SOL, "rh": RH}


def chains_with(rule: str) -> tuple[str, ...]:
    """The chains ``rule`` applies on now (``RULES``), whether or not their market is enabled."""
    return tuple(c for c, m in MARKETS.items() if m.has(rule))


def for_chain(chain: str | None) -> MarketSpec:
    """The market of a chain id ('sol' | 'rh'); None is Solana (rows and positions from before the second chain)."""
    return MARKETS[chain or "sol"]


def for_book(book: str) -> MarketSpec:
    """The market a book belongs to: an RH book by name, every other (Solana books, replay_* test books) Solana."""
    for m in MARKETS.values():
        if book in m.books:
            return m
    return SOL


def enabled() -> list[MarketSpec]:
    """The markets this install trades: Solana always, RH when ``RH_ENABLED``."""
    return [SOL] + ([RH] if config.RH_ENABLED else [])
