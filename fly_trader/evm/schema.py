"""Idempotent DDL generator for isolated per-chain EVM tables (e.g. ``ely_*``).

Existing ``rh_*`` tables remain untouched in ``fly_trader/rh/schema.py``. New EVM chains use ``ddl_for(spec)`` so every
table mirrors the RH schema cleanly with native-unit column names (``spec.u``: ``hype`` on Elysium) and chain-specific
asset classes and circuit state row.
"""
from __future__ import annotations

from .spec import EvmChainSpec


def ddl_for(spec: EvmChainSpec) -> list[str]:
    p = spec.prefix
    u = spec.u
    cls_sql = ", ".join(f"'{c}'" for c in spec.asset_classes)
    lp = spec.launchpad_kind
    cid = spec.market.circuit_id
    return [
        f"""CREATE TABLE IF NOT EXISTS {p}scan (
            name text PRIMARY KEY, block bigint NOT NULL DEFAULT 0, range_blocks bigint NOT NULL DEFAULT 50000,
            detail jsonb, updated_at timestamptz NOT NULL DEFAULT now())""",
        f"""CREATE TABLE IF NOT EXISTS {p}assets (
            asset text PRIMARY KEY, symbol text, class text NOT NULL CHECK (class IN ({cls_sql})),
            decimals int NOT NULL, approved boolean NOT NULL DEFAULT true, graduation_threshold_raw numeric(78,0),
            ref_pool text, ref_kind text, ref_quote text, ref_fee_bps int, ref_path jsonb, trading_hours jsonb, note text,
            updated_at timestamptz NOT NULL DEFAULT now())""",
        f"""CREATE TABLE IF NOT EXISTS {p}tokens (
            token text PRIMARY KEY, launch_block bigint, launch_ts timestamptz, launch_tx text, creator text, curve text,
            quote_asset text, quote_class text, decimals int NOT NULL DEFAULT 18, name text, symbol text, uri text,
            supply_raw numeric(78,0), dev_quote_in_raw numeric(78,0), dev_tokens_raw numeric(78,0), creator_tax_bps int, curve_fee_bps int,
            graduated_at timestamptz, grad_block bigint, pool_id text, grad_position_id numeric(78,0), grad_quote_raw numeric(78,0),
            grad_token_raw numeric(78,0), status text NOT NULL DEFAULT 'curve' CHECK (status IN ('curve', 'graduated')),
            curve_indexed boolean NOT NULL DEFAULT false, curve_until bigint, curve_through bigint,
            anti_snipe_end timestamptz, start_tick int, total_fee_pips int,
            updated_at timestamptz NOT NULL DEFAULT now())""",
        f"CREATE INDEX IF NOT EXISTS {p}tokens_creator_idx ON {p}tokens (creator, launch_ts)",
        f"CREATE INDEX IF NOT EXISTS {p}tokens_pool_idx ON {p}tokens (pool_id)",
        f"""CREATE TABLE IF NOT EXISTS {p}pools (
            pool_id text PRIMARY KEY, token text, currency0 text NOT NULL, currency1 text NOT NULL, token_is_0 boolean,
            fee int, tick_spacing int, hooks text, quote_asset text, init_block bigint, init_ts timestamptz, init_tx text,
            is_launchpad boolean NOT NULL DEFAULT false, kind text NOT NULL DEFAULT '{lp}',
            indexed boolean NOT NULL DEFAULT false, live_from bigint, ready_through bigint,
            sqrt_price_x96 numeric(78,0), liquidity numeric(78,0), tick int, updated_block bigint,
            hook_fee double precision, hook_fee_v smallint DEFAULT 2, fee_obs int NOT NULL DEFAULT 0,
            lp_fee double precision, anti_snipe_end timestamptz, swaps_seen int NOT NULL DEFAULT 0, last_swap_at timestamptz)""",
        f"CREATE INDEX IF NOT EXISTS {p}pools_token_idx ON {p}pools (token)",
        f"CREATE INDEX IF NOT EXISTS {p}pools_indexed_idx ON {p}pools (indexed) WHERE indexed",
        f"""CREATE TABLE IF NOT EXISTS {p}swaps (
            block bigint NOT NULL, log_index int NOT NULL, tx_hash text NOT NULL, block_hash text, ts timestamptz NOT NULL,
            pool_id text NOT NULL, token text NOT NULL, trader text, side smallint NOT NULL, token_raw numeric(78,0), quote_raw numeric(78,0),
            hook_fee_raw numeric(78,0), hook_tax_raw numeric(78,0), sqrt_price_x96 numeric(78,0), liquidity numeric(78,0), tick int,
            price_q double precision, base_{u} double precision, price_{u} double precision, quote_{u} double precision,
            resq_q double precision, resq_{u} double precision, fee_frac double precision, fee_v smallint DEFAULT 2,
            is_anti_snipe boolean NOT NULL DEFAULT false, PRIMARY KEY (block, log_index))""",
        f"CREATE INDEX IF NOT EXISTS {p}swaps_token_ts_idx ON {p}swaps (token, ts)",
        f"CREATE INDEX IF NOT EXISTS {p}swaps_ts_idx ON {p}swaps (ts)",
        f"CREATE INDEX IF NOT EXISTS {p}swaps_pool_ts_idx ON {p}swaps (pool_id, ts)",
        f"""CREATE TABLE IF NOT EXISTS {p}liquidity (
            block bigint NOT NULL, log_index int NOT NULL, tx_hash text, ts timestamptz, pool_id text NOT NULL, sender text,
            tick_lower int, tick_upper int, liquidity_delta numeric(78,0), salt text, PRIMARY KEY (block, log_index))""",
        f"""CREATE TABLE IF NOT EXISTS {p}base_prices (
            asset text NOT NULL, ts timestamptz NOT NULL, price_{u} double precision, price_usd double precision,
            n_obs int NOT NULL DEFAULT 0, stale boolean NOT NULL DEFAULT false, PRIMARY KEY (asset, ts))""",
        f"""CREATE TABLE IF NOT EXISTS {p}minutes (
            mint text NOT NULL, ts timestamptz NOT NULL, pool_id text, quote_asset text, quote_class text,
            open double precision, high double precision, low double precision, close double precision, close_q double precision, base_{u} double precision,
            buy_{u} double precision, sell_{u} double precision, n_buys int, n_sells int, n_traders int, resq_{u} double precision, resq_q double precision,
            fee_rate double precision, fee_v smallint DEFAULT 2, n_buyers int, wash_{u} double precision, wash_buy_{u} double precision,
            top_sell_{u} double precision, insider_sell_{u} double precision, skill_buy real[],
            buy_sq_{u} double precision, sell_sq_{u} double precision, whale_buy_{u} double precision, whale_sell_{u} double precision, skill_sell real[],
            revised boolean NOT NULL DEFAULT false, PRIMARY KEY (mint, ts))""",
        f"CREATE INDEX IF NOT EXISTS {p}minutes_ts_idx ON {p}minutes (ts)",
        f"""CREATE TABLE IF NOT EXISTS {p}meta (
            mint text PRIMARY KEY, graduated_at timestamptz, create_ts timestamptz, creator text, quote_asset text, quote_class text,
            supply double precision, ttg_min double precision, dev_sol double precision, dev_tokens double precision, dev_share double precision,
            mayhem boolean NOT NULL DEFAULT false, rq0 double precision, pool_id text,
            prior_launches int, prior_grads int, prior_known int, prior_rug_share real, prior_moon_share real,
            own_dd60 real, own_max60 real, own_alive6h boolean,
            bundle_share real, dev_hold_share real, dev_sold_frac real, grad_hhi real, curve_known real,
            source text NOT NULL DEFAULT '{lp}', updated_at timestamptz NOT NULL DEFAULT now())""",
        f"CREATE INDEX IF NOT EXISTS {p}meta_creator_idx ON {p}meta (creator, graduated_at)",
        f"""CREATE TABLE IF NOT EXISTS {p}insiders (
            mint text NOT NULL, wallet text NOT NULL, kind text NOT NULL, PRIMARY KEY (mint, wallet))""",
        f"""CREATE TABLE IF NOT EXISTS {p}intents (
            id bigserial PRIMARY KEY, book text NOT NULL, decision_id bigint, position_id bigint,
            kind text NOT NULL CHECK (kind IN ('buy', 'sell', 'base_out', 'sweep', 'liquidate', 'payout')),
            token text, quote_asset text, route text CHECK (route IN ('atomic_kyber', 'atomic_ur', 'atomic_lr', 'two_leg', 'transfer')),
            amount_in_raw numeric(78,0), min_out_raw numeric(78,0),
            state text NOT NULL DEFAULT 'new' CHECK (state IN ('new', 'leg1', 'leg2', 'done', 'failed', 'aborted')),
            attempts int NOT NULL DEFAULT 0, committed_wei numeric(78,0) NOT NULL DEFAULT 0, plan jsonb, error text,
            created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now())""",
        f"CREATE UNIQUE INDEX IF NOT EXISTS {p}intents_decision_uniq ON {p}intents (decision_id, kind) WHERE decision_id IS NOT NULL",
        f"CREATE INDEX IF NOT EXISTS {p}intents_open_idx ON {p}intents (state) WHERE state NOT IN ('done', 'failed', 'aborted')",
        f"""CREATE TABLE IF NOT EXISTS {p}txs (
            id bigserial PRIMARY KEY, intent_id bigint, position_id bigint,
            kind text NOT NULL CHECK (kind IN ('approve', 'swap', 'cancel', 'transfer', 'payout', 'wrap')),
            from_addr text NOT NULL, nonce bigint NOT NULL, hash text NOT NULL UNIQUE, raw text NOT NULL, to_addr text,
            value_wei numeric(78,0) NOT NULL DEFAULT 0, data_sha256 text, gas_limit bigint, max_fee_wei numeric(78,0), max_prio_wei numeric(78,0),
            status text NOT NULL DEFAULT 'signed' CHECK (status IN ('signed', 'sent', 'mined_ok', 'reverted', 'dropped', 'replaced')),
            block bigint, block_hash text, gas_used bigint, eff_gas_price_wei numeric(78,0), fee_wei numeric(78,0), fee_at timestamptz,
            router text, quote jsonb, build jsonb, applied_at timestamptz, error text,
            created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now())""",
        f"CREATE INDEX IF NOT EXISTS {p}txs_nonce_idx ON {p}txs (from_addr, nonce)",
        f"CREATE INDEX IF NOT EXISTS {p}txs_open_idx ON {p}txs (status) WHERE applied_at IS NULL",
        f"""CREATE TABLE IF NOT EXISTS {p}legs (
            id bigserial PRIMARY KEY, intent_id bigint NOT NULL, tx_id bigint, position_id bigint, leg_no int NOT NULL,
            asset_in text NOT NULL, asset_out text NOT NULL, amount_in_raw numeric(78,0) NOT NULL, amount_out_raw numeric(78,0) NOT NULL,
            {u}_in double precision, {u}_out double precision,
            verified_by text NOT NULL CHECK (verified_by IN ('balance_delta', 'receipt_logs', 'model')), ts timestamptz NOT NULL DEFAULT now())""",
        f"CREATE INDEX IF NOT EXISTS {p}legs_position_idx ON {p}legs (position_id)",
        f"""CREATE TABLE IF NOT EXISTS {p}base_lots (
            id bigserial PRIMARY KEY, asset text NOT NULL, qty_raw numeric(78,0) NOT NULL, basis_{u} double precision NOT NULL,
            position_id bigint, intent_id bigint, source text NOT NULL CHECK (source IN ('entry_leg', 'exit_leg', 'stray')),
            status text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'consumed', 'liquidated', 'dust')),
            proceeds_{u} double precision, fee_{u} double precision, opened_at timestamptz NOT NULL DEFAULT now(), closed_at timestamptz)""",
        f"CREATE INDEX IF NOT EXISTS {p}base_lots_open_idx ON {p}base_lots (status) WHERE status = 'open'",
        f"""CREATE TABLE IF NOT EXISTS {p}wallet_flows (
            id bigserial PRIMARY KEY, block bigint, ts timestamptz NOT NULL DEFAULT now(), direction text NOT NULL CHECK (direction IN ('in', 'out')),
            kind text NOT NULL CHECK (kind IN ('deposit', 'withdrawal', 'payout', 'unexplained_in', 'unknown_outbound')),
            wei numeric(78,0) NOT NULL, note text)""",
        f"""CREATE TABLE IF NOT EXISTS {p}wallet_marks (
            ts timestamptz PRIMARY KEY, native_wei numeric(78,0), positions_{u} double precision, lots_{u} double precision,
            exit_cost_{u} double precision, reserved_wei numeric(78,0), wealth_{u} double precision, consistent boolean NOT NULL DEFAULT true)""",
        f"""CREATE TABLE IF NOT EXISTS {p}v4_keys (
            pool_id text PRIMARY KEY, currency0 text NOT NULL, currency1 text NOT NULL, fee int, tick_spacing int, hooks text,
            init_block bigint NOT NULL, init_ts timestamptz, init_tx text, sqrt_price_x96 numeric(78,0), tick int)""",
        f"CREATE INDEX IF NOT EXISTS {p}v4_keys_c0_idx ON {p}v4_keys (currency0)",
        f"CREATE INDEX IF NOT EXISTS {p}v4_keys_c1_idx ON {p}v4_keys (currency1)",
        f"""CREATE TABLE IF NOT EXISTS {p}v4_tokens (
            token text PRIMARY KEY, symbol text, name text, decimals int, supply_raw numeric(78,0), creator text,
            first_pool text, first_block bigint, first_ts timestamptz, quote_asset text,
            status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'ok', 'refused', 'error')), reason text, detail jsonb,
            attempts int NOT NULL DEFAULT 0, checked_at timestamptz, created_at timestamptz NOT NULL DEFAULT now())""",
        f"CREATE INDEX IF NOT EXISTS {p}v4_tokens_status_idx ON {p}v4_tokens (status)",
        "ALTER TABLE circuit_state DROP CONSTRAINT IF EXISTS circuit_state_id_check",
        f"INSERT INTO circuit_state (id) VALUES ({int(cid)}) ON CONFLICT DO NOTHING",
        f"ALTER TABLE {p}txs DROP CONSTRAINT IF EXISTS {p}txs_status_check",
        f"ALTER TABLE {p}txs ADD CONSTRAINT {p}txs_status_check CHECK (status IN ('signed', 'sent', 'broadcast_unknown', 'mined_ok', 'reverted', 'dropped', 'replaced'))",
        f"""CREATE TABLE IF NOT EXISTS {p}block_hashes (
            block bigint PRIMARY KEY, hash text NOT NULL, parent_hash text NOT NULL, ts timestamptz NOT NULL DEFAULT now())""",
        f"ALTER TABLE {p}wallet_flows ADD COLUMN IF NOT EXISTS tx_hash text",
        f"ALTER TABLE {p}wallet_flows ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'confirmed'",
        f"ALTER TABLE {p}wallet_flows DROP CONSTRAINT IF EXISTS {p}wallet_flows_status_check",
        f"ALTER TABLE {p}wallet_flows ADD CONSTRAINT {p}wallet_flows_status_check CHECK (status IN ('pending', 'confirmed', 'failed'))",
        f"CREATE UNIQUE INDEX IF NOT EXISTS {p}wallet_flows_tx_hash_uniq ON {p}wallet_flows (tx_hash) WHERE tx_hash IS NOT NULL",
    ]
