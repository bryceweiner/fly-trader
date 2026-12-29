"""Elysium L2 (Chain ID 99901) + Montra launchpad & plain Uniswap v4 registration."""
from __future__ import annotations

from .. import config
from ..evm import corpus, meta, smoke, stream, v4_facts, v4_universe, wallet_skill, withdraw
from ..evm.live import EvmLiveMirror
from ..evm.schema import ddl_for
from ..evm.spec import EvmChainSpec, register_spec
from .montra import MontraAdapter

ELY_SPEC = register_spec(EvmChainSpec(
    chain="ely", prefix="ely_", u="hype", native_class="hype",
    asset_classes=("hype", "stable", "btc", "stock", "kntq", "montra", "leveraged"),
    launchpad_kind="montra", corpus_dir_name=config.ELY_DIR_NAME, stream_worker="ely_stream",
    explorer_base="https://elysium.kinetiq.xyz",
    _enabled="ELY_ENABLED", _live_enabled="ELY_LIVE_ENABLED", _expected_chain_id="ELY_EXPECTED_CHAIN_ID",
    _rpc_url="ELY_RPC_URL", _rpc_url_logs="ELY_RPC_URL_LOGS", _rpc_url_tx="ELY_RPC_URL_TX", _rpc_url_blocks="ELY_RPC_URL_BLOCKS",
    _hypersync_url="ELY_HYPERSYNC_URL", _confirmations="ELY_CONFIRMATIONS", _start_block="ELY_START_BLOCK", _start_day="ELY_START_DAY",
    _k="ELY_HYPE_PER_SOL", _max_fee_gwei="ELY_MAX_FEE_GWEI", _tx_fee="ELY_TX_FEE_HYPE", _tx_fee_multihop="ELY_TX_FEE_MULTIHOP_HYPE",
    _hook_fee="ELY_HOOK_FEE", _hop_fee="ELY_HOP_FEE", _min_sweep="ELY_MIN_SWEEP_HYPE", _stream_poll_s="ELY_STREAM_POLL_S",
    _trade_lag_s="ELY_TRADE_LAG_S", _minutes_keep_days="ELY_MINUTES_KEEP_DAYS", _pool_manager="ELY_V4_POOL_MANAGER",
    _universal_router="ELY_UNIVERSAL_ROUTER", _v4_quoter="ELY_V4_QUOTER", _permit2="ELY_PERMIT2", _wrapped_native="ELY_WHYPE",
    _v4_enabled="ELY_V4_ENABLED", _v4_quotes="ELY_V4_QUOTES", _v4_hooks="ELY_V4_HOOKS", _v4_checks_per_slot="ELY_V4_CHECKS_PER_SLOT",
    _v4_wallet="ELY_V4_WALLET", _v4_backfill_rpm="ELY_V4_BACKFILL_RPM", _kyber_api="ELY_KYBER_API", _kyber_router="ELY_KYBER_ROUTER",
    _bot_key_env="ELY_BOT_PRIVATE_KEY", _bot_address="ELY_BOT_ADDRESS", _funding_addresses="ELY_FUNDING_ADDRESSES",
    _max_fee_rate="ELY_MAX_FEE_RATE", _v4_require_template="ELY_V4_REQUIRE_TEMPLATE",
    _v4_state_view="ELY_V4_STATE_VIEW",
    ur_has_hop_price=True,
    hop_fee_by_class={"stable": "ELY_HOP_FEE_STABLE", "kntq": "ELY_HOP_FEE", "montra": "ELY_HOP_FEE_MONTRA", "stock": "ELY_HOP_FEE", "leveraged": "ELY_HOP_FEE"},
    extra_majors=("WHYPE", "KHYPE", "KNTQ", "UBTC"),
    known_quote_classes={"hype": "hype", "whype": "hype", "kntq": "kntq", "montra": "montra", "usdc": "stable", "usdt": "stable"},
    adapter=MontraAdapter(),
))

ELY_DDL = ddl_for(ELY_SPEC)


def run_stream(stop_event=None) -> None:
    stream.main(ELY_SPEC, stop_event=stop_event)


def stream_status() -> dict:
    return stream.status(ELY_SPEC)


def build_corpus(max_days: int = 3) -> dict:
    return corpus.run_locked(ELY_SPEC, max_days=max_days)


build_corpus_locked = build_corpus


def part_current(path) -> bool:
    return corpus.part_current(ELY_SPEC, path)


def feat_dir():
    return wallet_skill.dirs(ELY_SPEC)[3]


def skill_version() -> str:
    return wallet_skill.skill_version(ELY_SPEC)


def load_meta_features():
    return meta.load_features(ELY_SPEC)


def live_mirror(horizon_s: float | None = None, executor=None) -> EvmLiveMirror:
    return EvmLiveMirror(ELY_SPEC, horizon_s=horizon_s, executor=executor)


def v4_backfill(keys: bool = True, history: bool = True) -> dict:
    return v4_universe.backfill_main(ELY_SPEC, keys=keys, history=history)


def run_v4_facts(limit: int = 20) -> dict:
    return v4_facts.run_locked(ELY_SPEC, limit=limit)


v4_facts_locked = run_v4_facts


def wallet_new(env_path=None) -> str:
    return smoke.new_key(ELY_SPEC, env_path=env_path)


def swap_smoke(size: float = 0.05, cap: float = 0.25) -> dict:
    return smoke.run(ELY_SPEC, size=size, cap=cap)


def withdraw_hype(amount: float | None, to: str, rpc=None, w=None) -> dict:
    return withdraw.withdraw(ELY_SPEC, amount, to, rpc=rpc, w=w)
