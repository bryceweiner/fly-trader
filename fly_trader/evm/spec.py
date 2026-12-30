"""Shared EVM Uniswap v4 chain specification and launchpad adapter protocol.

One frozen ``EvmChainSpec`` per EVM memecoin chain (Robinhood Chain, Elysium L2, and any future L2):
- Dynamic config settings (RPC URLs, enable flags, capital/sizing, fee/gas constants, wallet addresses) are read
  through ``config`` at call time so runtime env changes and test monkeypatches take effect immediately.
- Isolated Postgres tables per chain via ``spec.t(suffix)`` (e.g. ``rh_swaps`` vs ``ely_swaps``) and native-unit
  column suffix ``spec.u`` (``eth`` on RH, ``hype`` on Elysium), keeping existing ``rh_*`` tables 100% untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from .. import config, markets

_WALLET_TABLES = frozenset({"txs", "intents", "legs", "base_lots", "wallet_flows", "wallet_marks"})


class LaunchpadAdapter(Protocol):
    """Chain-specific launchpad hook/factory decoder and fee calculator (Pons on RH, Montra on Elysium)."""

    kind: str

    def launchpad_addresses(self) -> list[str]: ...
    def launchpad_topics(self) -> list[list[str]]: ...
    def fee_emitter_and_topic(self) -> tuple[str, str]: ...
    def decode_launchpad(self, log: dict) -> dict | None: ...
    def decode_fee(self, log: dict) -> dict | None: ...
    def apply_launchpad(self, conn, rpc, events: list[dict], spec: "EvmChainSpec") -> dict: ...
    def swap_fee(self, pool: dict, ev: dict, fee_ev: dict | None, tok_amt: int, q_amt: int) -> tuple[float | None, int | None, int | None, int | None, bool]: ...
    def fallback_swap_plan(self, rpc, pool: dict, account: str, tin: str, tout: str, amount_in: int, slippage_bps: float, spec: "EvmChainSpec") -> Any: ...


@dataclass(frozen=True)
class EvmChainSpec:
    chain: str                          # 'rh' | 'ely'
    prefix: str                         # 'rh_' | 'ely_'
    u: str                              # native column suffix in *_minutes / *_base_prices / *_swaps ('eth' | 'hype')
    native_class: str                   # quote asset class for native currency ('eth' | 'hype')
    asset_classes: tuple[str, ...]      # allowed *_assets.class CHECK values
    launchpad_kind: str                 # 'pons' | 'montra'
    corpus_dir_name: str                # 'rh' | 'ely'
    stream_worker: str                  # 'rh_stream' | 'ely_stream'
    explorer_base: str                  # 'https://explorer.chain.robinhood.com' | 'https://elysium.kinetiq.xyz'
    # Config attribute names (read dynamically via getattr(config, ...))
    _enabled: str
    _live_enabled: str
    _expected_chain_id: str
    _rpc_url: str
    _rpc_url_logs: str
    _rpc_url_tx: str
    _rpc_url_blocks: str
    _hypersync_url: str
    _confirmations: str
    _start_block: str
    _start_day: str
    _k: str
    _max_fee_gwei: str
    _tx_fee: str
    _tx_fee_multihop: str
    _hook_fee: str
    _hop_fee: str
    _min_sweep: str
    _stream_poll_s: str
    _trade_lag_s: str
    _minutes_keep_days: str
    _pool_manager: str
    _universal_router: str
    _v4_quoter: str
    _permit2: str
    _wrapped_native: str
    _v4_enabled: str
    _v4_quotes: str
    _v4_hooks: str
    _v4_checks_per_slot: str
    _v4_wallet: str
    _v4_backfill_rpm: str
    _kyber_api: str
    _kyber_router: str
    _bot_key_env: str
    _bot_address: str
    _funding_addresses: str
    _max_fee_rate: str | None = None            # optional buy gate config name (ELY_MAX_FEE_RATE)
    _v4_require_template: str | None = None     # optional config bool (default True if None)
    _v4_state_view: str | None = None           # optional Uniswap v4 StateView address config attr
    ur_has_hop_price: bool = False              # True on Elysium Universal Router (minHopPriceX36 field)
    hop_fee_by_class: dict[str, str] = field(default_factory=dict)   # quote_class -> config attr name
    extra_majors: tuple[str, ...] = ()          # chain-specific non-memecoin symbols for plain v4 check
    known_quote_classes: dict[str, str] = field(default_factory=dict)  # lowercase symbol -> asset class
    adapter: LaunchpadAdapter | None = None
    wallet_prefix: str | None = None            # optional override prefix for wallet ledger tables (e.g. 'rh_spot_')
    wallet_scope: str | None = None             # optional scope for chain_lock / events / logs (e.g. 'rh_spot')
    _market_override: markets.MarketSpec | None = None
    dust_native: float = 1e-5                   # native reconciliation tolerance

    @property
    def market(self) -> markets.MarketSpec:
        return self._market_override if self._market_override is not None else markets.MARKETS[self.chain]

    @property
    def scope(self) -> str:
        """Execution/wallet scope name (``'rh'``, ``'rh_spot'``, ``'ely'``)."""
        return self.wallet_scope or self.chain

    def t(self, suffix: str) -> str:
        """Table name for this chain (e.g. ``spec.t('swaps')`` -> ``'ely_swaps'``)."""
        if self.wallet_prefix and suffix in _WALLET_TABLES:
            return f"{self.wallet_prefix}{suffix}"
        return f"{self.prefix}{suffix}"

    @property
    def lp_col(self) -> str:
        """Launchpad boolean column in ``{prefix}pools`` (``'is_pons'`` on RH, ``'is_launchpad'`` on other EVM chains)."""
        return "is_pons" if self.chain == "rh" else "is_launchpad"

    @property
    def cursor_name(self) -> str:
        return self.chain

    @property
    def corpus_root(self) -> Path:
        return config.CORPUS_DIR / self.corpus_dir_name

    # ---- dynamic config readers ----
    def enabled(self) -> bool: return bool(getattr(config, self._enabled))
    def live_enabled(self) -> bool: return bool(getattr(config, self._live_enabled))
    def expected_chain_id(self) -> int: return int(getattr(config, self._expected_chain_id))
    def rpc_url(self) -> str: return str(getattr(config, self._rpc_url))
    def rpc_url_logs(self) -> str | None: return getattr(config, self._rpc_url_logs)
    def rpc_url_tx(self) -> str | None: return getattr(config, self._rpc_url_tx)
    def rpc_url_blocks(self) -> str | None: return getattr(config, self._rpc_url_blocks)
    def hypersync_url(self) -> str: return str(getattr(config, self._hypersync_url))
    def confirmations(self) -> int: return int(getattr(config, self._confirmations))
    def start_block(self) -> int: return int(getattr(config, self._start_block))
    def start_day(self) -> str: return str(getattr(config, self._start_day))
    def k(self) -> float: return float(getattr(config, self._k))
    def max_fee_gwei(self) -> float: return float(getattr(config, self._max_fee_gwei))
    def tx_fee(self) -> float: return float(getattr(config, self._tx_fee))
    def tx_fee_multihop(self) -> float: return float(getattr(config, self._tx_fee_multihop))
    def hook_fee(self) -> float: return float(getattr(config, self._hook_fee))
    def min_sweep(self) -> float: return float(getattr(config, self._min_sweep))
    def stream_poll_s(self) -> float: return float(getattr(config, self._stream_poll_s))
    def trade_lag_s(self) -> float: return float(getattr(config, self._trade_lag_s))
    def minutes_keep_days(self) -> int: return int(getattr(config, self._minutes_keep_days))
    def pool_manager(self) -> str: return str(getattr(config, self._pool_manager)).lower()
    def universal_router(self) -> str: return str(getattr(config, self._universal_router)).lower()
    def v4_quoter(self) -> str: return str(getattr(config, self._v4_quoter)).lower()
    def v4_state_view(self) -> str | None:
        if not self._v4_state_view:
            return None
        val = getattr(config, self._v4_state_view, None)
        return str(val).strip().lower() if val and str(val).strip() else None
    def permit2(self) -> str: return str(getattr(config, self._permit2)).lower()
    def wrapped_native(self) -> str: return str(getattr(config, self._wrapped_native)).lower()
    def v4_enabled(self) -> bool: return bool(getattr(config, self._v4_enabled))
    def v4_quotes(self) -> tuple[str, ...]: return tuple(getattr(config, self._v4_quotes))
    def v4_hooks(self) -> tuple[str, ...]: return tuple(getattr(config, self._v4_hooks))
    def v4_checks_per_slot(self) -> int: return int(getattr(config, self._v4_checks_per_slot))
    def v4_wallet(self) -> bool: return bool(getattr(config, self._v4_wallet))
    def v4_backfill_rpm(self) -> float: return float(getattr(config, self._v4_backfill_rpm))
    def v4_require_template(self) -> bool:
        return True if self._v4_require_template is None else bool(getattr(config, self._v4_require_template))
    def kyber_api(self) -> str: return str(getattr(config, self._kyber_api))
    def kyber_router(self) -> str: return str(getattr(config, self._kyber_router)).lower()
    def bot_address(self) -> str | None: return getattr(config, self._bot_address)
    def funding_addresses(self) -> list[str]: return list(getattr(config, self._funding_addresses))
    def max_fee_rate(self) -> float:
        return 0.0 if self._max_fee_rate is None else float(getattr(config, self._max_fee_rate))

    def hop_fee(self, quote_class: str | None = None) -> float:
        """One-way hop fee for swapping native <-> ``quote_class`` (0.0 for native quote)."""
        if not quote_class or quote_class == self.native_class:
            return 0.0
        attr = self.hop_fee_by_class.get(quote_class)
        return float(getattr(config, attr)) if attr else float(getattr(config, self._hop_fee))

    def explorer_url(self, kind: str, value: str) -> str:
        return f"{self.explorer_base.rstrip('/')}/{kind}/{value}"

    def live_prerequisites_missing(self) -> list[str]:
        if self.chain == "rh":
            return config.rh_live_prerequisites_missing()
        if self.chain == "ely":
            return config.ely_live_prerequisites_missing()
        return []


SPECS: dict[str, EvmChainSpec] = {}


def register_spec(spec: EvmChainSpec) -> EvmChainSpec:
    SPECS[spec.chain] = spec
    return spec


def _ensure_loaded() -> None:
    if "rh" not in SPECS:
        _register_rh_spec()
    if "ely" not in SPECS:
        from .. import ely  # noqa: F401  (registers ELY_SPEC)


def _register_rh_spec() -> EvmChainSpec:
    from ..rh.pons import PonsAdapter
    return register_spec(EvmChainSpec(
        chain="rh", prefix="rh_", u="eth", native_class="eth",
        asset_classes=("eth", "stable", "btc", "stock"),
        launchpad_kind="pons", corpus_dir_name=config.RH_DIR_NAME, stream_worker="rh_stream",
        explorer_base="https://explorer.chain.robinhood.com",
        _enabled="RH_ENABLED", _live_enabled="RH_LIVE_ENABLED", _expected_chain_id="RH_EXPECTED_CHAIN_ID",
        _rpc_url="RH_RPC_URL", _rpc_url_logs="RH_RPC_URL_LOGS", _rpc_url_tx="RH_RPC_URL_TX", _rpc_url_blocks="RH_RPC_URL_BLOCKS",
        _hypersync_url="RH_HYPERSYNC_URL", _confirmations="RH_CONFIRMATIONS", _start_block="RH_START_BLOCK", _start_day="RH_START_DAY",
        _k="RH_ETH_PER_SOL", _max_fee_gwei="RH_MAX_FEE_GWEI", _tx_fee="RH_TX_FEE_ETH", _tx_fee_multihop="RH_TX_FEE_MULTIHOP_ETH",
        _hook_fee="RH_HOOK_FEE", _hop_fee="RH_HOP_FEE", _min_sweep="RH_MIN_SWEEP_ETH", _stream_poll_s="RH_STREAM_POLL_S",
        _trade_lag_s="RH_TRADE_LAG_S", _minutes_keep_days="RH_MINUTES_KEEP_DAYS", _pool_manager="V4_POOL_MANAGER",
        _universal_router="UNIVERSAL_ROUTER", _v4_quoter="V4_QUOTER", _permit2="PERMIT2", _wrapped_native="RH_WETH",
        _v4_enabled="RH_V4_ENABLED", _v4_quotes="RH_V4_QUOTES", _v4_hooks="RH_V4_HOOKS", _v4_checks_per_slot="RH_V4_CHECKS_PER_SLOT",
        _v4_wallet="RH_V4_WALLET", _v4_backfill_rpm="RH_V4_BACKFILL_RPM", _kyber_api="KYBER_API", _kyber_router="KYBER_ROUTER",
        _bot_key_env="RH_BOT_PRIVATE_KEY", _bot_address="RH_BOT_ADDRESS", _funding_addresses="RH_FUNDING_ADDRESSES",
        _v4_state_view="V4_STATE_VIEW",
        ur_has_hop_price=False,
        adapter=PonsAdapter(),
        dust_native=1e-6,
    ))


RH_SPOT_MARKET = replace(
    markets.RH,
    circuit_id=markets.RH_SPOT_CIRCUIT,
    selector_book="paper_rh_mr",
    fly_book="paper_rh_mr",
    live_book="live_rh_spot",
    handover_key="rh_spot_handover",
    fly_status_key="rh_mr_status",
    selector_status_key="rh_mr_status",
    _capital="RH_SPOT_CAPITAL_ETH",
    _kill_drawdown="RH_SPOT_KILL_SWITCH_DRAWDOWN",
)
_RH_SPOT_MARKET = RH_SPOT_MARKET
_RH_SPOT_SPEC: EvmChainSpec | None = None


def rh_spot_spec() -> EvmChainSpec:
    """Isolated wallet-ledger ``EvmChainSpec`` for the dedicated RH Spot wallet (never registered in ``SPECS``)."""
    global _RH_SPOT_SPEC
    if _RH_SPOT_SPEC is None:
        _RH_SPOT_SPEC = replace(
            spec_for("rh"),
            _live_enabled="RH_SPOT_LIVE_ENABLED",
            _bot_key_env="RH_SPOT_BOT_PRIVATE_KEY",
            _bot_address="RH_SPOT_BOT_ADDRESS",
            _funding_addresses="RH_SPOT_FUNDING_ADDRESSES",
            wallet_prefix="rh_spot_",
            wallet_scope="rh_spot",
            _market_override=_RH_SPOT_MARKET,
            dust_native=1e-6,
        )
    return _RH_SPOT_SPEC


def spec_for(chain: str) -> EvmChainSpec:
    _ensure_loaded()
    return SPECS[chain]


def is_evm_chain(chain: str | None) -> bool:
    if not chain or chain == "sol":
        return False
    _ensure_loaded()
    return chain in SPECS


def all_specs(enabled_only: bool = False) -> list[EvmChainSpec]:
    _ensure_loaded()
    out = [SPECS[c] for c in ("rh", "ely") if c in SPECS] + [s for c, s in SPECS.items() if c not in ("rh", "ely")]
    return [s for s in out if s.enabled()] if enabled_only else out
