"""Robinhood Chain Spot wallet ledger tables: self-contained ``rh_spot_*`` parity with ``rh_*`` on-chain ledger tables.

Idempotent DDL outside the version ladder in ``db/schema.py`` (applied after ``RH_DDL``). Also seeds ``circuit_state``
rows for ``RH_SPOT_CIRCUIT`` (6) and ``HL_SPOT_CIRCUIT`` (7).
"""
from __future__ import annotations

RH_SPOT_DDL: list[str] = [
    """CREATE TABLE IF NOT EXISTS rh_spot_intents (
        id bigserial PRIMARY KEY, book text NOT NULL, decision_id bigint, position_id bigint,
        kind text NOT NULL CHECK (kind IN ('buy', 'sell', 'base_out', 'sweep', 'liquidate', 'payout')),
        token text, quote_asset text, route text CHECK (route IN ('atomic_kyber', 'atomic_ur', 'two_leg', 'transfer')),
        amount_in_raw numeric(78,0), min_out_raw numeric(78,0),
        state text NOT NULL DEFAULT 'new' CHECK (state IN ('new', 'leg1', 'leg2', 'done', 'failed', 'aborted')),
        attempts int NOT NULL DEFAULT 0, committed_wei numeric(78,0) NOT NULL DEFAULT 0, plan jsonb, error text,
        created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now())""",
    "CREATE UNIQUE INDEX IF NOT EXISTS rh_spot_intents_decision_uniq ON rh_spot_intents (decision_id, kind) WHERE decision_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS rh_spot_intents_open_idx ON rh_spot_intents (state) WHERE state NOT IN ('done', 'failed', 'aborted')",
    """CREATE TABLE IF NOT EXISTS rh_spot_txs (
        id bigserial PRIMARY KEY, intent_id bigint REFERENCES rh_spot_intents(id), position_id bigint,
        kind text NOT NULL CHECK (kind IN ('approve', 'swap', 'cancel', 'transfer', 'payout', 'wrap')),
        from_addr text NOT NULL, nonce bigint NOT NULL, hash text NOT NULL UNIQUE, raw text NOT NULL, to_addr text,
        value_wei numeric(78,0) NOT NULL DEFAULT 0, data_sha256 text, gas_limit bigint, max_fee_wei numeric(78,0), max_prio_wei numeric(78,0),
        status text NOT NULL DEFAULT 'signed' CHECK (status IN ('signed', 'sent', 'mined_ok', 'reverted', 'dropped', 'replaced')),
        block bigint, block_hash text, gas_used bigint, eff_gas_price_wei numeric(78,0), fee_wei numeric(78,0),
        router text, quote jsonb, build jsonb, applied_at timestamptz, fee_at timestamptz, error text,
        created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now())""",
    "CREATE INDEX IF NOT EXISTS rh_spot_txs_nonce_idx ON rh_spot_txs (from_addr, nonce)",
    "CREATE INDEX IF NOT EXISTS rh_spot_txs_open_idx ON rh_spot_txs (status) WHERE applied_at IS NULL",
    """CREATE TABLE IF NOT EXISTS rh_spot_legs (
        id bigserial PRIMARY KEY, intent_id bigint NOT NULL REFERENCES rh_spot_intents(id), tx_id bigint REFERENCES rh_spot_txs(id),
        position_id bigint, leg_no int NOT NULL,
        asset_in text NOT NULL, asset_out text NOT NULL, amount_in_raw numeric(78,0) NOT NULL, amount_out_raw numeric(78,0) NOT NULL,
        eth_in double precision, eth_out double precision,
        verified_by text NOT NULL CHECK (verified_by IN ('balance_delta', 'receipt_logs', 'model')), ts timestamptz NOT NULL DEFAULT now())""",
    "CREATE INDEX IF NOT EXISTS rh_spot_legs_position_idx ON rh_spot_legs (position_id)",
    """CREATE TABLE IF NOT EXISTS rh_spot_base_lots (
        id bigserial PRIMARY KEY, asset text NOT NULL, qty_raw numeric(78,0) NOT NULL, basis_eth double precision NOT NULL,
        position_id bigint, intent_id bigint REFERENCES rh_spot_intents(id), source text NOT NULL CHECK (source IN ('entry_leg', 'exit_leg', 'stray')),
        status text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'consumed', 'liquidated', 'dust')),
        proceeds_eth double precision, fee_eth double precision, opened_at timestamptz NOT NULL DEFAULT now(), closed_at timestamptz)""",
    "CREATE INDEX IF NOT EXISTS rh_spot_base_lots_open_idx ON rh_spot_base_lots (status) WHERE status = 'open'",
    """CREATE TABLE IF NOT EXISTS rh_spot_wallet_flows (
        id bigserial PRIMARY KEY, block bigint, ts timestamptz NOT NULL DEFAULT now(), direction text NOT NULL CHECK (direction IN ('in', 'out')),
        kind text NOT NULL CHECK (kind IN ('deposit', 'withdrawal', 'payout', 'unexplained_in', 'unknown_outbound')),
        wei numeric(78,0) NOT NULL, note text)""",
    """CREATE TABLE IF NOT EXISTS rh_spot_wallet_marks (
        ts timestamptz PRIMARY KEY, native_wei numeric(78,0), positions_eth double precision, lots_eth double precision,
        exit_cost_eth double precision, reserved_wei numeric(78,0), wealth_eth double precision, consistent boolean NOT NULL DEFAULT true)""",
    # Seed dedicated spot circuits (RH_SPOT_CIRCUIT=6, HL_SPOT_CIRCUIT=7).
    "INSERT INTO circuit_state (id) VALUES (6) ON CONFLICT DO NOTHING",
    "INSERT INTO circuit_state (id) VALUES (7) ON CONFLICT DO NOTHING",
    # ---- transport-ambiguous tx status & pending withdrawal tracking
    "ALTER TABLE rh_spot_txs DROP CONSTRAINT IF EXISTS rh_spot_txs_status_check",
    "ALTER TABLE rh_spot_txs ADD CONSTRAINT rh_spot_txs_status_check CHECK (status IN ('signed', 'sent', 'broadcast_unknown', 'mined_ok', 'reverted', 'dropped', 'replaced'))",
    "ALTER TABLE rh_spot_wallet_flows ADD COLUMN IF NOT EXISTS tx_hash text",
    "ALTER TABLE rh_spot_wallet_flows ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'confirmed'",
    "ALTER TABLE rh_spot_wallet_flows DROP CONSTRAINT IF EXISTS rh_spot_wallet_flows_status_check",
    "ALTER TABLE rh_spot_wallet_flows ADD CONSTRAINT rh_spot_wallet_flows_status_check CHECK (status IN ('pending', 'confirmed', 'failed'))",
    "CREATE UNIQUE INDEX IF NOT EXISTS rh_spot_wallet_flows_tx_hash_uniq ON rh_spot_wallet_flows (tx_hash) WHERE tx_hash IS NOT NULL",
]
