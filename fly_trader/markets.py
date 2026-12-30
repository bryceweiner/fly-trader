"""The memecoin markets: Solana (pump.fun graduates, SOL) and Robinhood Chain (Pons graduates, native ETH), plus any
future chains registered in ``MARKETS``.

Permanent multi-chain rule (2026-12-08): every enabled chain trains its own independent selector, FlyNet bootstrap,
and replay strictly on its own rows and curve (``RULES['own_selector']``). Chains are never pooled into one shared
selector or FlyNet.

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

SOLANA_CIRCUIT, KALSHI_CIRCUIT, RH_CIRCUIT, ELY_CIRCUIT = 1, 2, 3, 4
RH_SPOT_CIRCUIT, HL_SPOT_CIRCUIT = 6, 7

# Canonical single source of truth for non-terminal / in-flight Solana live order statuses
# (pre-broadcast WAL through on-chain confirmation / pre-booking 'confirming' and 'unknown') shared by
# withdraw, safety_check, doctor, live_mirror, and ExecutionWorker.reconcile_startup.
SOL_INFLIGHT_ORDER_STATUSES: tuple[str, ...] = (
    "created", "submitted", "confirming", "ordered", "executed", "execute_error", "unknown",
)

# Canonical single source of truth for verified Solana live fill methods accepted by
# ExecutionWorker.reconcile_startup and LiveMirrorBase._unsettled_buy_mints (includes
# operator-verified manual recovery fills recorded as 'manual_tx').
SOL_VERIFIED_FILL_METHODS: tuple[str, ...] = (
    "balance_delta", "balance_delta_despite_failed", "manual_tx",
)

# Which chain-scoped rule applies on which chain. A cell is True / False, fixed since the rule's study, or the name of the
# config setting that decides it, read at call time (an .env change and a test's monkeypatch both reach it): a list of
# chains (on where the chain is in it) or a switch. A rule's own off switch (TAKE_PROFIT_X 0, REPICK_ADD_DIP 0,
# CRASH_REBUY_COOLDOWN_MIN 0, RH_V4_ENABLED 0) stays in its logic: a cell says only where the rule may apply. Some rules'
# logic is still one chain's (the crash watch hears only Solana's swaps and only the Solana mirror sells a crash; the
# quiet bar's trigger reads Solana's picks and RH's eligibility returns before it; the rising book trades Solana; the
# take-profit choice replays RH's selector book): turning one on elsewhere needs that logic made the chain's too.
RULES: dict[str, dict[str, bool | str]] = {
    # rule                    Solana                         Robinhood Chain                Elysium L2                     read at
    "take_profit":          {"sol": "TAKE_PROFIT_CHAINS",  "rh": "TAKE_PROFIT_CHAINS",  "ely": "TAKE_PROFIT_CHAINS"},  # agent/paper_trading.take_profit_base / take_profit_x
    "take_profit_choice":   {"sol": True,                  "rh": True,                  "ely": True},                  # agent/regime.ExitChoice, built by agent/minute_engine
    "repick_add":           {"sol": "REPICK_ADD_CHAINS",   "rh": "REPICK_ADD_CHAINS",   "ely": "REPICK_ADD_CHAINS"},   # agent/paper_trading.add_due
    "crash_exit":           {"sol": True,                  "rh": False,                 "ely": False},                 # agent/crash_exit.Watch: the open positions it watches
    "crash_rebuy_cooldown": {"sol": True,                  "rh": False,                 "ely": False},                 # agent/paper_trading.cooling (PICK_BLOCKS 'crashed')
    "creator_held_filter":  {"sol": True,                  "rh": False,                 "ely": False},                 # agent/minute_engine.eligible: CREATOR_HELD_MAX
    "quiet_bar":            {"sol": True,                  "rh": False,                 "ely": False},                 # agent/regime.QuietBar, built by agent/minute_engine
    "clean_gate":           {"sol": True,                  "rh": False,                 "ely": False},                 # train/strategies: correctness's P(clean) bands and gate
    "rising_clean":         {"sol": True,                  "rh": False,                 "ely": False},                 # agent/fly_session (the wallet's doubling), ui/api/overview.rising
    "chain_verdict":        {"sol": True,                  "rh": True,                  "ely": True},                  # each chain trades only on its own per-chain holdout verdict:
                                                                                                                       # agent/selector_session.chain_deployable, fly_session.chain_passed
    "own_selector":         {"sol": True,                  "rh": True,                  "ely": True},                  # permanent rule (2026-12-08): every chain trains its own
                                                                                                                       # selector, FlyNet bootstrap, and replay on its own curve only
    "plain_v4":             {"sol": False,                 "rh": True,                  "ely": True},                  # plain v4 coins (evm/v4_universe: contract check, templates,
                                                                                                                       # creator probe; minute_engine's refused list)
    "v4_wallet":            {"sol": False,                 "rh": "RH_V4_WALLET",        "ely": "ELY_V4_WALLET"},       # live: the wallet buys plain v4 coins
    "strategy_rotator":     {"sol": False,                 "rh": True,                  "ely": False},                 # agent/regime.StrategyRotator, built by agent/minute_engine (live_rh also requires config.RH_ROTATOR_LIVE)
    "farm_guard":           {"sol": "SOL_FARM_GUARD",      "rh": False,                 "ely": False},                 # train/flow.is_pump_farm (opt-in causal Solana farm filter; live & train symmetric)
    "farm_veto_live":       {"sol": "SOL_FARM_VETO_LIVE",  "rh": False,                 "ely": False},                 # live-only entry veto in MinuteEngine.eligible (never alters data_version/training)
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
    replay_key: str = "fly_replay"   # ui_settings key of this chain's fly_replay verdict
    fly_command_key: str = "fly_command"  # ui_settings key of operator pause/resume/rollback commands for this chain's fly
    _train_days: str | None = None   # config name of rolling training lookback in days (0 / None = full corpus)
    _min_hold_min: str | None = None # config name of minimum walk-forward hold in minutes (0 / None = full hold grid)
    _pf_min: str | None = None       # config name of minimum walk-forward profit factor (0 / None = strategies.PF_MIN)
    extra_books: tuple[str, ...] = () # standalone paper books scoped to this market (e.g. paper_rh_mr)
    extra_live_books: tuple[str, ...] = () # standalone live books scoped to this market (e.g. live_rh_spot)
    return_cap: float | None = 3.0   # market-native per-trade return cap (None = bounded payoff markets such as binaries)

    @property
    def books(self) -> tuple[str, str, str]:
        return self.selector_book, self.fly_book, self.live_book

    @property
    def all_books(self) -> tuple[str, ...]:
        return (*self.books, *self.test_books, *self.extra_books, *self.extra_live_books)

    @property
    def all_live_books(self) -> tuple[str, ...]:
        return (self.live_book, *self.extra_live_books)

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

    def train_days(self) -> int | None:
        """Default rolling training lookback in days for this chain (None = full corpus)."""
        if not self._train_days:
            return None
        v = int(getattr(config, self._train_days, 0) or 0)
        return v if v > 0 else None

    def min_hold_min(self) -> int:
        """Minimum strategy hold (minutes) searched during walk-forward selection (0 = full hold grid)."""
        if not self._min_hold_min:
            return 0
        v = int(getattr(config, self._min_hold_min, 0) or 0)
        return v if v > 0 else 0

    def pf_min(self) -> float | None:
        """Minimum profit-factor bar for walk-forward selection & evaluation (None = default strategies.PF_MIN)."""
        if not self._pf_min:
            return None
        v = float(getattr(config, self._pf_min, 0.0) or 0.0)
        return v if v > 0 else None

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
                 _kelly_fraction="KELLY_FRACTION", _max_position_fraction="SOL_MAX_POSITION_FRACTION", _k=None, test_books=("paper_rising",),
                 _train_days="SOL_TRAIN_DAYS", _min_hold_min="SOL_MIN_HOLD_MIN", _pf_min="SOL_PF_MIN")
RH = MarketSpec(chain="rh", name="Robinhood Chain", unit="ETH", circuit_id=RH_CIRCUIT, selector_book="paper_rh_selector", fly_book="paper_rh_fly",
                live_book="live_rh", handover_key="handover_rh", fly_status_key="fly_status_rh", selector_status_key="selector_status_rh",
                stream_status_key="rh_stream_status", program_label="Pons v4", _capital="RH_CAPITAL_ETH", _label_size="RH_LABEL_SIZE_ETH",
                _min_position="RH_MIN_POSITION_ETH", _gas_reserve="RH_GAS_RESERVE_ETH", _kill_drawdown="RH_KILL_SWITCH_DRAWDOWN",
                _kelly_fraction="RH_KELLY_FRACTION", _max_position_fraction="RH_MAX_POSITION_FRACTION", _k="RH_ETH_PER_SOL",
                replay_key="fly_replay_rh", fly_command_key="fly_command_rh", _train_days="RH_TRAIN_DAYS", _min_hold_min="RH_MIN_HOLD_MIN",
                _pf_min="RH_PF_MIN", extra_books=("paper_rh_mr",), extra_live_books=("live_rh_spot",))
ELY = MarketSpec(chain="ely", name="Elysium", unit="HYPE", circuit_id=ELY_CIRCUIT, selector_book="paper_ely_selector", fly_book="paper_ely_fly",
                 live_book="live_ely", handover_key="handover_ely", fly_status_key="fly_status_ely", selector_status_key="selector_status_ely",
                 stream_status_key="ely_stream_status", program_label="Montra v4", _capital="ELY_CAPITAL_HYPE", _label_size="ELY_LABEL_SIZE_HYPE",
                 _min_position="ELY_MIN_POSITION_HYPE", _gas_reserve="ELY_GAS_RESERVE_HYPE", _kill_drawdown="ELY_KILL_SWITCH_DRAWDOWN",
                 _kelly_fraction="ELY_KELLY_FRACTION", _max_position_fraction="ELY_MAX_POSITION_FRACTION", _k="ELY_HYPE_PER_SOL",
                 replay_key="fly_replay_ely", fly_command_key="fly_command_ely", _train_days="ELY_TRAIN_DAYS", _min_hold_min="ELY_MIN_HOLD_MIN",
                 _pf_min="ELY_PF_MIN")
MARKETS = {"sol": SOL, "rh": RH, "ely": ELY}


def chains_with(rule: str) -> tuple[str, ...]:
    """The chains ``rule`` applies on now (``RULES``), whether or not their market is enabled."""
    return tuple(c for c, m in MARKETS.items() if m.has(rule))


def for_chain(chain: str | None) -> MarketSpec:
    """The market of a chain id ('sol' | 'rh'); None is Solana (rows and positions from before the second chain)."""
    return MARKETS[chain or "sol"]


def for_book(book: str) -> MarketSpec:
    """The market a book belongs to: an RH or ELY book by name, every other (Solana books, replay_* test books) Solana."""
    for m in MARKETS.values():
        if book in m.all_books:
            return m
    return SOL


def enabled() -> list[MarketSpec]:
    """The markets this install trades: Solana always, RH when ``RH_ENABLED``, Elysium when ``ELY_ENABLED``."""
    return [SOL] + ([RH] if config.RH_ENABLED else []) + ([ELY] if config.ELY_ENABLED else [])
