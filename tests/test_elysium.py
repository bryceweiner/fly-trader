"""Elysium L2 (Chain ID 99901) & Montra launchpad integration tests.

Verifies:
1. Montra ABI event decoding (TokenLaunched, PoolRegistered, Graduated, TotalFeeUpdated, LpFeeActivated, FeeAccrued)
2. Causal Montra swap fee math (fee_v=2, LP compounding, anti-snipe buy spike exclusion from minute fee_rate)
3. Per-quote hop fee parity (HYPE=0, USDC=5 bps, KNTQ/stock=30 bps, MONTRA=130 bps) across exit_cost & paper_broker
4. ELY_MAX_FEE_RATE buy gate parity between selector.in_universe and MinuteEngine.eligible (training keeps all tiers)
5. Elysium UniversalRouter minHopPriceX36 encoding + Montra LaunchRouter calldata encoding
6. X_COLS invariance (no chain_ely added) & per-chain isolation (sol / rh / ely)
7. Shared Envio HyperSync RPM pacer across RH and Elysium
8. Isolated ely_* schema DDL and circuit 4 registration
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from fly_trader import config, ely, evm, markets
from fly_trader.agent import minute_engine as me, rails, selector_session
from fly_trader.ely import launch_router, montra
from fly_trader.evm import abi, hypersync as evm_hs, schema as evm_schema, univ4
from fly_trader.execution.broker_paper import PaperBroker
from fly_trader.market import exit_cost
from fly_trader.train import decisions, selector


def _pad_addr(addr: str) -> str:
    return "0x" + "0" * 24 + addr.lower().removeprefix("0x")


def _log(emitter: str, topics: list[str], data: bytes, block: int = 700_000, log_index: int = 1, ts: int = 1794000000) -> dict:
    return {
        "address": emitter.lower(),
        "topics": topics,
        "data": "0x" + data.hex(),
        "blockNumber": hex(block),
        "logIndex": hex(log_index),
        "transactionHash": "0x" + "12" * 32,
        "blockTimestamp": hex(ts),
    }


def test_elysium_spec_and_market_registration():
    spec = evm.spec_for("ely")
    assert spec.chain == "ely"
    assert spec.prefix == "ely_"
    assert spec.u == "hype"
    assert spec.native_class == "hype"
    assert spec.expected_chain_id() == 99901
    assert spec.wrapped_native() == "0xba876237b0f021a6c6d852d6c26e107997cc5e81"
    assert spec.ur_has_hop_price is True
    assert markets.ELY.chain == "ely"
    assert markets.ELY.unit == "HYPE"
    assert markets.ELY.circuit_id == rails.ELY_CIRCUIT == 4
    assert rails.circuit_for_book("paper_ely_fly") == 4
    assert rails.circuit_for_book("live_ely") == 4
    assert rails.circuit_for_book("paper_rh_fly") == 3
    assert rails.circuit_for_book("paper_fly") == 1


def test_elysium_ddl_isolated_from_rh():
    ddl = "\n".join(evm_schema.ddl_for(ely.ELY_SPEC))
    for tbl in ("ely_assets", "ely_tokens", "ely_pools", "ely_swaps", "ely_minutes", "ely_meta",
                "ely_v4_tokens", "ely_intents", "ely_txs", "ely_legs", "ely_base_lots", "ely_wallet_marks", "ely_wallet_flows"):
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in ddl
    assert "INSERT INTO circuit_state (id) VALUES (4)" in ddl
    assert "rh_" not in ddl


def test_montra_event_decoders():
    token = "0x1111111111111111111111111111111111111111"
    creator = "0x2222222222222222222222222222222222222222"
    quote = config.ELY_USDC.lower()
    pool_id = "0x" + "ab" * 32

    # TokenLaunched
    data_tl = abi.encode(
        ["uint256", "address", "bool", "uint256", "int24", "address", "bool", "uint256", "uint256"],
        [1, quote, False, 10**27, -230000, creator, True, 10**18, 5 * 10**25],
    )
    tl = montra.decode(_log(config.MONTRA_FACTORY, [montra.TOPIC["TokenLaunched"], _pad_addr(token), _pad_addr(creator), pool_id], data_tl))
    assert tl["event"] == "TokenLaunched"
    assert tl["token"] == token and tl["creator"] == creator and tl["quote"] == quote and tl["pool_id"] == pool_id
    assert tl["supply_raw"] == 10**27 and tl["first_buy_in_raw"] == 10**18

    # PoolRegistered (13-field tuple)
    reg = (token, quote, 20000, 10000, 2000, 10000, False, 50000, 900, creator, True, 0, 50000)
    data_pr = abi.encode([montra.REG_TUPLE], [reg])
    pr = montra.decode(_log(config.MONTRA_HOOK, [montra.TOPIC["PoolRegistered"], pool_id, _pad_addr(creator)], data_pr))
    assert pr["event"] == "PoolRegistered" and pr["pool_id"] == pool_id and pr["quote"] == quote
    assert pr["total_fee_pips"] == 20000 and pr["lp_fee_pips"] == 10000 and pr["early_buy_fee_window"] == 900 and pr["graduation_ticks"] == 0

    # Graduated
    gr = montra.decode(_log(config.MONTRA_HOOK, [montra.TOPIC["Graduated"], pool_id], b""))
    assert gr["event"] == "Graduated" and gr["pool_id"] == pool_id

    # TotalFeeUpdated & LpFeeActivated
    tfu = montra.decode(_log(config.MONTRA_HOOK, [montra.TOPIC["TotalFeeUpdated"], pool_id], abi.encode(["uint24", "uint24"], [20000, 10000])))
    assert tfu["event"] == "TotalFeeUpdated" and tfu["old_fee_pips"] == 20000 and tfu["new_fee_pips"] == 10000
    lfa = montra.decode(_log(config.MONTRA_HOOK, [montra.TOPIC["LpFeeActivated"], pool_id], abi.encode(["uint24"], [10000])))
    assert lfa["event"] == "LpFeeActivated" and lfa["lp_fee_pips"] == 10000

    # FeeAccrued
    data_fa = abi.encode(["bool", "int256", "uint256", "uint256"], [True, -10**18, 10**16, 2 * 10**15])
    fa = montra.decode(_log(config.MONTRA_HOOK, [montra.TOPIC["FeeAccrued"], pool_id], data_fa))
    assert fa["event"] == "FeeAccrued" and fa["pool_id"] == pool_id and fa["fee_raw"] == 10**16 and fa["protocol_raw"] == 2 * 10**15


def test_montra_fee_compounding_and_anti_snipe_isolation():
    pool = {"hook_fee": 0.01, "hook_fee_v": 2, "anti_snipe_end": 1000}
    # Normal post-graduation buy (tok_amt > 0): gross_q = 99 + 1 = 100, hook_frac = 0.01, lp_frac = 0.01 -> 1 - 0.99*0.99 = 0.0199
    eff_buy, fv, fee_raw, creator_raw, snipe = montra.compute_swap_fee(
        pool, {"fee": 10000, "ts": 1500}, {"fee_raw": 10**16, "protocol_raw": 2 * 10**15}, tok_amt=500, q_amt=-99 * 10**16
    )
    assert snipe is False and fv == 2 and fee_raw == 10**16 and creator_raw == 8 * 10**15
    assert math.isclose(eff_buy, 1.0 - 0.99 * 0.99, rel_tol=1e-9)

    # Normal sell (tok_amt < 0): gross_q = abs(q_amt) = 100, hook_frac = 1/100 = 0.01, lp_frac = 0.01 -> 0.0199
    eff_sell, _, _, _, snipe_s = montra.compute_swap_fee(
        pool, {"fee": 10000, "ts": 1500}, {"fee_raw": 10**16, "protocol_raw": 2 * 10**15}, tok_amt=-500, q_amt=100 * 10**16
    )
    assert snipe_s is False and math.isclose(eff_sell, 1.0 - 0.99 * 0.99, rel_tol=1e-9)

    # Buy inside anti-snipe window (ts <= 1000) is flagged is_anti_snipe=True so minute fee_rate ignores it
    eff_as, _, _, _, is_as = montra.compute_swap_fee(
        pool, {"fee": 0, "ts": 900}, {"fee_raw": 50 * 10**16, "protocol_raw": 0}, tok_amt=500, q_amt=-50 * 10**16
    )
    assert is_as is True and math.isclose(eff_as, 0.50, rel_tol=1e-9)

    # Sell inside anti-snipe window is NOT flagged anti-snipe
    _, _, _, _, is_as_sell = montra.compute_swap_fee(
        pool, {"fee": 0, "ts": 900}, {"fee_raw": 10**16, "protocol_raw": 0}, tok_amt=-500, q_amt=100 * 10**16
    )
    assert is_as_sell is False


def test_elysium_per_quote_hop_fees_and_paper_broker():
    f_hype = exit_cost.fee_fraction(1.0, 100.0, pool_fee=0.01, program_label=exit_cost.MONTRA_LABEL, quote_class="hype")
    f_usdc = exit_cost.fee_fraction(1.0, 100.0, pool_fee=0.01, program_label=exit_cost.MONTRA_MULTIHOP_LABEL, quote_class="stable")
    f_kntq = exit_cost.fee_fraction(1.0, 100.0, pool_fee=0.01, program_label=exit_cost.MONTRA_MULTIHOP_LABEL, quote_class="stock")
    f_montra = exit_cost.fee_fraction(1.0, 100.0, pool_fee=0.01, program_label=exit_cost.MONTRA_MULTIHOP_LABEL, quote_class="montra")

    assert f_hype < f_usdc < f_kntq < f_montra
    assert math.isclose(f_usdc - f_hype, config.ELY_HOP_FEE_STABLE + (config.ELY_TX_FEE_MULTIHOP_HYPE - config.ELY_TX_FEE_HYPE), rel_tol=1e-6)
    assert math.isclose(f_kntq - f_usdc, config.ELY_HOP_FEE - config.ELY_HOP_FEE_STABLE, rel_tol=1e-6)
    assert math.isclose(f_montra - f_kntq, config.ELY_HOP_FEE_MONTRA - config.ELY_HOP_FEE, rel_tol=1e-6)

    q_usdc = PaperBroker.quote_buy(size_sol=1.0, price=0.01, res_quote_sol=50.0, mcap_sol=100.0, decimals=18,
                                   program_label=exit_cost.MONTRA_MULTIHOP_LABEL, pool_fee=0.01, quote_class="stable")
    q_montra = PaperBroker.quote_buy(size_sol=1.0, price=0.01, res_quote_sol=50.0, mcap_sol=100.0, decimals=18,
                                     program_label=exit_cost.MONTRA_MULTIHOP_LABEL, pool_fee=0.01, quote_class="montra")
    assert q_usdc.ok and q_montra.ok
    assert q_montra.fee_sol > q_usdc.fee_sol


def test_max_fee_rate_parity_between_selector_and_minute_engine(monkeypatch):
    monkeypatch.setattr(config, "ELY_MAX_FEE_RATE", 0.025)
    X = np.zeros((4, len(decisions.X_COLS)), dtype=np.float32)
    X[:, decisions.X_COLS.index("age_known")] = 1.0
    X[:, decisions.X_COLS.index("log_age_h")] = math.log1p(12.0)  # >= MIN_AGE_H
    X[:, decisions.X_COLS.index("meta_known")] = 1.0
    X[:, decisions.X_COLS.index("curve_known")] = 1.0
    fees = np.array([0.01, 0.025, 0.03, np.nan], dtype=np.float32)

    mask = selector.in_universe(X, decisions.X_COLS, chain="ely", fee_rate=fees)
    assert mask.tolist() == [True, True, False, True]
    # Also verify array chain parameter works identically (mixed sol/ely)
    arr_ch = np.array(["ely", "ely", "ely", "sol"], dtype=object)
    assert selector.in_universe(X, decisions.X_COLS, chain=arr_ch, fee_rate=fees).tolist() == [True, True, False, True]

    # Live MinuteEngine.eligible enforces the exact same ELY_MAX_FEE_RATE gate
    eng = me.MinuteEngine(market=markets.ELY)
    base_info = {"broken": False, "resq": 100.0, "logvol_15m": 10.0, "source": "montra", "seen_h": 10.0}
    assert eng.eligible({**base_info, "fee_rate": 0.01}) is True
    assert eng.eligible({**base_info, "fee_rate": 0.025}) is True
    assert eng.eligible({**base_info, "fee_rate": 0.03}) is False
    assert eng.eligible({**base_info, "fee_rate": None, "eff_fee": 0.05}) is False
    assert eng.eligible({**base_info, "fee_rate": None, "eff_fee": 0.02}) is True

    # Disabling ELY_MAX_FEE_RATE (0) admits all tiers in both places
    monkeypatch.setattr(config, "ELY_MAX_FEE_RATE", 0.0)
    assert selector.in_universe(X, decisions.X_COLS, chain="ely", fee_rate=fees).tolist() == [True, True, True, True]
    assert eng.eligible({**base_info, "fee_rate": 0.10}) is True


def test_elysium_universal_router_and_launch_router_calldata():
    pk = univ4.pool_key(univ4.ZERO, "0x3333333333333333333333333333333333333333", 0x800000, 60, config.MONTRA_HOOK)
    # Elysium UniversalRouter includes uint256 minHopPriceX36 before hookData (32 bytes longer than standard v4)
    cd_rh, val_rh = univ4.swap_calldata(pk, univ4.ZERO, 10**18, 12345, deadline=9999999, has_hop_price=False)
    cd_ely, val_ely = univ4.swap_calldata(pk, univ4.ZERO, 10**18, 12345, deadline=9999999, has_hop_price=True)
    assert val_rh == val_ely == 10**18
    assert cd_rh[:4] == cd_ely[:4] == abi.selector(univ4.EXECUTE_SIG)
    assert len(cd_ely) == len(cd_rh) + 32
    dec = univ4.decode_swap(cd_ely, has_hop_price=True)
    assert dec["min_hop_price_x36"] == 0 and dec["amount_in"] == 10**18 and dec["min_out"] == 12345

    # Montra LaunchRouter swapExactIn calldata round-trip
    rcpt = "0x4444444444444444444444444444444444444444"
    cd_lr, val_lr = launch_router.swap_calldata(pk, univ4.ZERO, 10**18, 12345, recipient=rcpt, deadline=9999999)
    assert val_lr == 10**18 and cd_lr[:4] == abi.selector(launch_router.SWAP_SIG)
    dec_lr = launch_router.decode_swap(cd_lr)
    assert dec_lr["zero_for_one"] is True and dec_lr["amount_in"] == 10**18 and dec_lr["recipient"] == rcpt


def test_x_cols_invariant_and_cross_chain_isolation():
    assert "chain_ely" not in decisions.X_COLS
    assert "chain_rh" in decisions.X_COLS
    dv_sol = selector.data_version("sol")
    dv_rh = selector.data_version("rh")
    dv_ely = selector.data_version("ely")
    assert dv_sol["chain"] == "sol" and dv_rh["chain"] == "rh" and dv_ely["chain"] == "ely"
    assert dv_sol["cols"] == dv_rh["cols"] == dv_ely["cols"]
    assert "ely_costs" in dv_ely and "rh_costs" not in dv_ely and "ely_costs" not in dv_rh

    m_sol = SimpleNamespace(metrics={"chain": "sol", "chains": {"sol": {"deployable": True, "n": 50, "mean": 0.05}}})
    m_ely = SimpleNamespace(metrics={"chain": "ely", "chains": {"ely": {"deployable": True, "n": 50, "mean": 0.05}}})
    assert selector_session.chain_deployable(m_ely, "ely")[0] is True
    assert selector_session.chain_deployable(m_sol, "ely")[0] is False
    assert selector_session.chain_deployable(m_ely, "sol")[0] is False
    assert selector_session.chain_deployable(m_ely, "rh")[0] is False


def test_shared_hypersync_pacer(monkeypatch):
    sleeps = []
    clock = [100.0]
    monkeypatch.setattr(config, "ENVIO_HYPERSYNC_RPM", 60.0)
    monkeypatch.setattr(config, "RH_HYPERSYNC_RPM", 60.0)
    monkeypatch.setattr(evm_hs, "_LAST", [0.0])
    monkeypatch.setattr(evm_hs.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(evm_hs.time, "sleep", lambda dt: (sleeps.append(dt), clock.__setitem__(0, clock[0] + dt)))
    # First call (e.g., from RH) passes immediately; immediate second call (e.g., from Elysium) paces by 1.0 s
    evm_hs.pace(live=True)
    evm_hs.pace(live=True)
    assert len(sleeps) == 1 and math.isclose(sleeps[0], 1.0, rel_tol=1e-6)


def test_evm_get_logs_splits_on_32005_max_block_range_and_chunks_proactively(monkeypatch):
    from fly_trader.evm import index as evm_index, scan as evm_scan

    assert evm_scan.MAX_RANGE == 10_000
    monkeypatch.setattr(evm_scan, "PAUSE_S", 0.0)

    # Exact RPC error message from issue #1: chunks directly to 10,000-block spans in ascending order
    seen_32005: list[tuple[int, int]] = []

    class Rpc32005:
        def get_logs_multi(self, addrs, lo, hi, topics):
            seen_32005.append((lo, hi))
            if hi - lo + 1 > 10_000:
                raise RuntimeError(
                    "evm rpc eth_getLogs error -32005: query exceeds max block range 10000: "
                    "ask for 10000 blocks at a time, or name a contract and an indexed topic to ask for up to 100000"
                )
            return [{"blockNumber": hex(lo)}, {"blockNumber": hex(hi)}]

    out = evm_index._get_logs(Rpc32005(), ["0x1"], 1, 25_000, None)
    assert seen_32005 == [(1, 25_000), (1, 10_000), (10_001, 20_000), (20_001, 25_000)]
    assert [int(x["blockNumber"], 16) for x in out] == [1, 10_000, 10_001, 20_000, 20_001, 25_000]

    # Off-by-one fallback: when cap == span, halves cleanly instead of looping
    seen_halve: list[tuple[int, int]] = []

    class RpcOffByOne:
        def get_logs_multi(self, addrs, lo, hi, topics):
            seen_halve.append((lo, hi))
            if hi - lo + 1 >= 10_000:
                raise RuntimeError("error -32005: query exceeds max block range 10000")
            return [{"blockNumber": hex(lo)}]

    out2 = evm_index._get_logs(RpcOffByOne(), ["0x1"], 0, 9_999, None)
    assert seen_halve == [(0, 9_999), (0, 4_999), (5_000, 9_999)]
    assert [int(x["blockNumber"], 16) for x in out2] == [0, 5_000]

    # Proactive max_span avoids even the initial -32005 round-trip
    seen_proactive: list[tuple[int, int]] = []

    class RpcStrict:
        def get_logs_multi(self, addrs, lo, hi, topics):
            seen_proactive.append((lo, hi))
            assert hi - lo + 1 <= 10_000
            return [{"blockNumber": hex(lo)}]

    out3 = evm_index._get_logs(RpcStrict(), ["0x1"], 1, 25_000, None, max_span=evm_scan.MAX_RANGE)
    assert seen_proactive == [(1, 10_000), (10_001, 20_000), (20_001, 25_000)]
    assert len(out3) == 3

    # Non-range errors still propagate immediately (no infinite split)
    class RpcFatal:
        def get_logs_multi(self, addrs, lo, hi, topics):
            raise RuntimeError("HTTP 401 Unauthorized")

    try:
        evm_index._get_logs(RpcFatal(), ["0x1"], 1, 100, None)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert "401" in str(e)


def test_evm_stream_warns_once_without_hypersync_or_logs_rpc(monkeypatch, caplog):
    import logging
    import threading
    from fly_trader.db import schema as db_schema
    from fly_trader.evm import stream as evm_stream

    monkeypatch.setattr(evm_stream, "setup", lambda *a, **k: None)
    monkeypatch.setattr(db_schema, "apply_schema", lambda: None)
    monkeypatch.setattr(config, "ELY_ENABLED", True)
    monkeypatch.setattr(config, "ELY_RPC_URL_LOGS", "")

    stop = threading.Event()
    stop.set()

    # Plain RPC (no hs attr, no ELY_RPC_URL_LOGS) emits a clear single warning
    monkeypatch.setattr(evm_stream, "logs_rpc", lambda spec: SimpleNamespace())
    with caplog.at_level(logging.WARNING, logger="fly_trader.evm.stream"):
        evm_stream.main(ely.ELY_SPEC, stop_event=stop)
    msgs = [r.getMessage() for r in caplog.records if "ENVIO_API_TOKEN" in r.getMessage()]
    assert len(msgs) == 1 and "ELY_ENABLED=0" in msgs[0] and "10000" in msgs[0]

    # HyperRpc (has hs attr) emits no warning
    caplog.clear()
    monkeypatch.setattr(evm_stream, "logs_rpc", lambda spec: SimpleNamespace(hs=object()))
    with caplog.at_level(logging.WARNING, logger="fly_trader.evm.stream"):
        evm_stream.main(ely.ELY_SPEC, stop_event=stop)
    assert not [r for r in caplog.records if "ENVIO_API_TOKEN" in r.getMessage()]
