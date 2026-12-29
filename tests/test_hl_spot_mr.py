"""Comprehensive deterministic unit + Postgres integration tests for Hyperliquid Spot multi-timeframe MR/Momentum.

Covers:
1. Universe hygiene: `STABLE_BASES`, `NON_CRYPTO_EQUITY_BASES`, dynamic low-vol peg guard,
   `canonical_underlying` deduplication, and causal point-in-time Top-K ranking.
2. Exact streaming-vs-batch parity (`HourlyBarState`): progressive intra-minute WS overwrites [1B-C1],
   duplicate-minute idempotency, altcoin-before-UBTC rollover with `grace_s=3.0` [1B-C2, 1A-C5],
   2h gap handling, 1e-12 indicator parity, and exact matching signal sets across ALL 6 canonical strategies.
3. Scale-invariant `atr14_pct` (an -80% price crash never explodes ATR above 1.0) [1A-C2].
4. Live-L2-calibrated CLOB cost model (0.5/2.0/6.0/10.0 bp/side tier floors, bounded stress-vol widening,
   `eff_vol1h >= 500`, stochastic-only `friction_mult`, `maker=True` fee-only bound, exact multiplicative RT
   `avg_cost_bp`, non-finite safety).
5. Conservative intrabar SL & execution simulator (`rsi2_mr`, exact `max_hold_bars`, post-slippage `en_fill_px`
   SL reference, gap penalty, +1b latency, exit contiguity `<= iv_ms + 60_000`, `btc_crash_guard_6h`,
   `sl_cooldown_bars`, non-overlap per `(strat, pair)`).
6. Portfolio simulator & econometrics (symmetric slot cap `max_gross_frac * eq / max_positions`, `atr_floor=0.005`,
   causal tie-breaking `(-edge_ratio, -vol24_usd, pair)`, dynamic `q_usd` cost recomputation, Sortino full-N,
   `compute_dsr` `ddof=1`, Liang-Zeger trade-weighted `t`-stat sign invariant, strict DEV/HOLDOUT separation [1A-C4]).
7. Timeframe-aware promotion gate (`15m` -> `diagnostic_only`, DEV `nw_t`/`dsr`/`dev_2x`/`dev_lat1`/`cv_folds`,
   45d blind power, `1d` p-value, NaN/None rejection) and 15m intrabar SL cross-check.
8. End-to-end multi-timeframe `mr_train.train(...)` (`1h`, `4h`, `1d`), `diagnostics` omitting blind holdout metrics,
   strict JSON (`NaN`-free) artifact serialization, SHA-256 tamper & `allow_root` escape rejection.
9. `ops/reset.py` `MODEL_KINDS` retention for `hl_spot_mr_1h` and `rh_mr_1h` [1B-C3].
10. `HlSpotMrSession` DB lifecycle & Round 1 regressions [1B-C4, C5, H1, H2, H3, H4, H7]:
    waiting-for-model, UBTC-first warmup, L2 ask + depth cap, fail-closed `l2_depth == 0`, live spread cap,
    `PENDING_ENTRY_TTL_MS = 120_000`, `mark_px` persisted in Postgres, restart restore, paused Circuit 7 zero DB storm,
    intrabar SL while paused, `sl_cooldown_bars`, snapshot reload preserving open position & original strategy,
    `mr_target` exit, runtime + restart drawdown rebase, `open_coin_map()`, `rehydrate_after_gap()` downtime SL,
    and `hl_spot_positions_open_uniq` rejecting duplicate open rows.
11. Console APIs & Safety Circuit 7 [1B-H5]: `REMOTE_ALLOWED_ACTIONS`, `safety.hl_spot_mr` 409 refusal both when
    training wheels are on AND when `deployable=True` while live executor is not wired, `enabled=False` behavior,
    `rails_panel` persistence, `spot.{overview,trades,model}` empty & populated, and `spot.train_hl_spot_mr`
    validation of `timeframes`, `top_n`, and `holdout_days`.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psycopg
import pytest

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.db.connection import transaction
from fly_trader.hl_spot import mr_1h, mr_session, mr_train
from fly_trader.ops import reset
from fly_trader.ui import runtime
from fly_trader.ui.api import safety, spot
from fly_trader.ui.security import REMOTE_ALLOWED_ACTIONS

HOUR_MS = mr_1h.HOUR_MS
DAY_MS = mr_1h.DAY_MS
MIN_MS = 60_000
BASE_TS_MS = int(datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


# ---------------------------------------------------------------- helpers
def _make_bars_df(
    pair: str,
    hl_coin: str,
    ts_list: list[int],
    opens: np.ndarray | list[float],
    highs: np.ndarray | list[float],
    lows: np.ndarray | list[float],
    closes: np.ndarray | list[float],
    vol_usd: float | np.ndarray | list[float] = 10_000.0,
    n_trades: int | np.ndarray | list[int] = 100,
) -> pd.DataFrame:
    c_arr = np.asarray(closes, dtype=np.float64)
    v_arr = (
        np.full(len(ts_list), float(vol_usd), dtype=np.float64)
        if np.isscalar(vol_usd)
        else np.asarray(vol_usd, dtype=np.float64)
    )
    nt_arr = (
        np.full(len(ts_list), int(n_trades), dtype=np.int64)
        if np.isscalar(n_trades)
        else np.asarray(n_trades, dtype=np.int64)
    )
    volume_base = np.where(c_arr > 0.0, v_arr / c_arr, 0.0)
    return pd.DataFrame({
        "ts_ms": np.asarray(ts_list, dtype=np.int64),
        "pair": pair,
        "hl_coin": hl_coin,
        "open": np.asarray(opens, dtype=np.float64),
        "high": np.asarray(highs, dtype=np.float64),
        "low": np.asarray(lows, dtype=np.float64),
        "close": c_arr,
        "volume": volume_base,
        "n_trades": nt_arr,
        "vol_usd": v_arr,
    })


def _ohlc_from_closes(closes: np.ndarray, spread: float = 0.004) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opens = np.empty_like(closes)
    opens[0] = closes[0]
    opens[1:] = closes[:-1]
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    return opens, highs, lows, closes


def _write_parquet_pair(root: Path, interval: str, pair: str, df: pd.DataFrame) -> Path:
    d = root / interval
    d.mkdir(parents=True, exist_ok=True)
    fname = pair.replace("/", "_") + ".parquet"
    fp = d / fname
    df[list(mr_1h.REQUIRED_BAR_COLS)].to_parquet(fp, index=False)
    return fp


def _wipe_hl_spot_db(*, snapshot_ids: list[int] | None = None, wipe_all_mr_snaps: bool = False) -> None:
    with transaction() as conn:
        conn.execute("DELETE FROM hl_spot_positions WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM hl_spot_equity WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM hl_spot_decisions WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        conn.execute("DELETE FROM ui_settings WHERE key IN (%s, %s)", (mr_1h.ENABLED_KEY, mr_1h.STATUS_KEY))
        conn.execute(
            "DELETE FROM circuit_events WHERE kind = 'hl_spot_mr_toggle' "
            "OR (kind IN ('book_resumed', 'drawdown_rebase', 'reset') AND COALESCE((detail->>'circuit')::int, 1) = %s)",
            (rails.HL_SPOT_CIRCUIT,),
        )
        conn.execute(
            "UPDATE circuit_state SET fail_count = 0, tripped = false, kill_switch = false, "
            "kill_kind = NULL, kill_reason = NULL, peak_wealth = NULL, entries_paused = false WHERE id = %s",
            (rails.HL_SPOT_CIRCUIT,),
        )
        conn.execute("DELETE FROM book_state WHERE book IN ('paper_hl_spot', 'live_hl_spot')")
        if wipe_all_mr_snaps:
            conn.execute("DELETE FROM brain_snapshots WHERE kind = %s", (mr_1h.SNAPSHOT_KIND,))
        elif snapshot_ids:
            conn.execute("DELETE FROM brain_snapshots WHERE id = ANY(%s)", (snapshot_ids,))


def _insert_mr_snapshot(
    tmp_brain: Path,
    *,
    strategy: str = "rsi2_mr",
    timeframe: str = "1h",
    stop_loss_frac: float = 0.08,
    deployable: bool = False,
    reason: str = "test snapshot",
    stamp: str | None = None,
    per_strategy: dict | None = None,
) -> tuple[int, Path, str]:
    mr_dir = tmp_brain / "hl_spot_mr"
    dv = mr_1h.data_version()
    tf = mr_1h.get_timeframe_spec(timeframe)
    max_hold = tf.rebal_bars * 4 if strategy == "xs_momentum_top" else mr_1h.STRAT_SPECS[strategy].max_hold_bars
    ps = per_strategy or {
        strategy: {
            "timeframe": timeframe,
            "sl": stop_loss_frac,
            "deployable": deployable,
            "dev_bp": 42.0,
            "dev_pf": 1.65,
            "dev_p": 0.0005,
            "hld_bp": 28.0,
            "hld_pf": 1.35,
            "hld_p": 0.004,
            "nw_t": 3.1,
            "dsr": 0.96,
            "min_trl_days": 22.0,
            "hld_2x_pct": 1.5,
            "hld_lat1_pct": 1.1,
            "dev_dd_pct": 8.0,
            "hld_dd_pct": 5.0,
            "reason": reason,
        }
    }
    payload = {
        "kind": mr_1h.SNAPSHOT_KIND,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_version": dv,
        "config": {
            "capital_usd": float(config.HL_SPOT_CAPITAL_USD),
            "max_positions": int(config.HL_SPOT_MR_MAX_POSITIONS),
            "risk_budget": float(config.HL_SPOT_MR_RISK_BUDGET),
            "top_n": int(config.HL_SPOT_MR_TOP_N),
            "min_vol24_usd": float(config.HL_SPOT_MR_MIN_VOL24_USD),
            "fee_hurdle_mult": float(config.HL_SPOT_MR_FEE_HURDLE_MULT),
            "sl_cooldown_bars": int(config.HL_SPOT_MR_SL_COOLDOWN_BARS),
        },
        "selected": {
            "timeframe": timeframe,
            "strategy": strategy,
            "stop_loss_frac": stop_loss_frac,
            "max_hold_bars": max_hold,
            "max_hold_h": max_hold,
            "deployable": deployable,
            "reason": reason,
        },
        "per_strategy": ps,
        "candidates": [{"key": f"{timeframe}|{strategy}|sl={stop_loss_frac:.4f}", "timeframe": timeframe, "strategy": strategy, "stop_loss_frac": stop_loss_frac}],
        "diagnostics": [],
    }
    art_path, art_sha = mr_1h.save_artifact(payload, out_dir=mr_dir, stamp=stamp)
    note = {
        "venue": "hl_spot",
        "data_version": dv,
        "deployable": bool(deployable),
        "timeframe": timeframe,
        "strategy": strategy,
        "stop_loss_frac": stop_loss_frac,
        "reason": reason,
        "per_strategy": ps,
    }
    with transaction() as conn:
        row = conn.execute(
            "INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s,%s,%s,%s) RETURNING id",
            (str(art_path), art_sha, mr_1h.SNAPSHOT_KIND, json.dumps(note)),
        ).fetchone()
    return int(row["id"]), art_path, art_sha


def _patch_mr_defaults(monkeypatch) -> None:
    monkeypatch.setattr(config, "HL_SPOT_ENABLED", True)
    monkeypatch.setattr(config, "HL_SPOT_MR_ENABLED", False)
    monkeypatch.setattr(config, "HL_SPOT_MR_STOP_LOSS_FRAC", 0.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_TOP_N", 12)
    monkeypatch.setattr(config, "HL_SPOT_MR_MIN_VOL24_USD", 25_000.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_MIN_ACTIVE_H24", 18)
    monkeypatch.setattr(config, "HL_SPOT_MR_MIN_TRADES24", 50)
    monkeypatch.setattr(config, "HL_SPOT_MR_FEE_HURDLE_MULT", 1.5)
    monkeypatch.setattr(config, "HL_SPOT_MR_MAX_LIVE_SPREAD_BPS", 100.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_SL_COOLDOWN_BARS", 6)
    monkeypatch.setattr(config, "HL_SPOT_MR_SL_GAP_PENALTY_BPS", 10.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_IMPACT_ETA", 0.10)
    monkeypatch.setattr(config, "HL_SPOT_CAPITAL_USD", 1000.0)
    monkeypatch.setattr(config, "HL_SPOT_MR_MAX_POSITIONS", 6)
    monkeypatch.setattr(config, "HL_SPOT_MR_RISK_BUDGET", 0.02)
    monkeypatch.setattr(config, "HL_SPOT_KILL_SWITCH_DRAWDOWN", 0.25)


# ---------------------------------------------------------------- 1. Universe hygiene & causal Top-K
def test_universe_hygiene_stables_equities_canonical_dedup_and_topk(monkeypatch):
    _patch_mr_defaults(monkeypatch)
    rng = np.random.default_rng(7)
    wild_closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=100)))

    # Static STABLE_BASES exclusions apply regardless of price action or missing closes
    for pair in ("USDT0/USDC", "USDH/USDC", "USDE/USDC", "DAI/USDC", "EURC/USDC", "PAXG/USDC", "SUSDE/USDC"):
        excl, reason = mr_1h.is_excluded_pair(pair, wild_closes)
        assert excl is True and reason == "stable"
        assert mr_1h.is_stablecoin_pair(pair, None) is True

    # Static NON_CRYPTO_EQUITY_BASES exclusions
    for pair in ("NVDAX/USDC", "QQQX/USDC", "SPYX/USDC", "TSLAX/USDC", "AAPLX/USDC", "EQNVDA/USDC", "COIN/USDC"):
        excl, reason = mr_1h.is_excluded_pair(pair, wild_closes)
        assert excl is True and reason == "equity"
        assert mr_1h.is_stablecoin_pair(pair, None) is True

    # Dynamic low-vol peg guard catches unlisted pegged asset in [0.97, 1.03] with std < 0.0015
    peg_closes = 1.0 + rng.normal(0.0, 0.0004, size=120)
    assert mr_1h.is_excluded_pair("NEWPEG/USDC", peg_closes) == (True, "peg")
    noisy_peg = np.concatenate([peg_closes, np.array([np.nan, 0.0, np.inf])])
    assert mr_1h.is_stablecoin_pair("NEWPEG/USDC", noisy_peg) is True

    # Guard boundaries
    assert mr_1h.is_stablecoin_pair("NEWPEG/USDC", peg_closes[:47]) is False  # < 48 bars
    assert mr_1h.is_stablecoin_pair("OFFPEG/USDC", 0.95 + rng.normal(0.0, 0.0002, size=120)) is False
    assert mr_1h.is_stablecoin_pair("OFFPEG/USDC", 1.05 + rng.normal(0.0, 0.0002, size=120)) is False
    vol_one_usd = 1.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=120)))
    vol_one_usd = vol_one_usd / np.median(vol_one_usd)
    assert mr_1h.is_stablecoin_pair("VOLONE/USDC", vol_one_usd) is False

    # Normal crypto pairs stay eligible
    hype_closes = 25.0 * np.exp(np.cumsum(rng.normal(0.0, 0.018, size=120)))
    ubtc_closes = 95_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=120)))
    assert mr_1h.is_excluded_pair("HYPE/USDC", hype_closes) == (False, "")
    assert mr_1h.is_excluded_pair("UBTC/USDC", ubtc_closes) == (False, "")

    # canonical_underlying deduplication mapping [1A-H5]
    assert mr_1h.canonical_underlying("UBTC/USDC") == "BTC"
    assert mr_1h.canonical_underlying("UETH/USDC") == "ETH"
    assert mr_1h.canonical_underlying("KHYPE/USDC") == "HYPE"
    assert mr_1h.canonical_underlying("HYPE/USDC") == "HYPE"
    assert mr_1h.canonical_underlying("ZEC1/USDC") == "ZEC"
    assert mr_1h.canonical_underlying("UZEC/USDC") == "ZEC"
    assert mr_1h.canonical_underlying("HSEI/USDC") == "SEI"

    # Causal point-in-time Top-K deduplicates wrapped/duplicate underlyings and excludes stables/equities
    n = 60
    ts = [BASE_TS_MS + i * HOUR_MS for i in range(n)]
    c = np.linspace(10.0, 12.0, n)
    o, h, lo, c = _ohlc_from_closes(c, 0.004)
    bars = {
        "HYPE/USDC": _make_bars_df("HYPE/USDC", "@107", ts, o, h, lo, c, vol_usd=100_000.0, n_trades=200),
        "KHYPE/USDC": _make_bars_df("KHYPE/USDC", "@207", ts, o, h, lo, c, vol_usd=40_000.0, n_trades=200),  # dup of HYPE, lower vol
        "UBTC/USDC": _make_bars_df("UBTC/USDC", "@142", ts, o * 5000, h * 5000, lo * 5000, c * 5000, vol_usd=200_000.0, n_trades=200),
        "USOL/USDC": _make_bars_df("USOL/USDC", "@156", ts, o * 10, h * 10, lo * 10, c * 10, vol_usd=80_000.0, n_trades=200),
        "SMALL/USDC": _make_bars_df("SMALL/USDC", "@300", ts, o, h, lo, c, vol_usd=10_000.0, n_trades=200),  # outside top_n=3
        "USDT0/USDC": _make_bars_df("USDT0/USDC", "@166", ts, np.ones(n), np.ones(n), np.ones(n), np.ones(n), vol_usd=500_000.0, n_trades=500),
        "NVDAX/USDC": _make_bars_df("NVDAX/USDC", "@301", ts, o * 12, h * 12, lo * 12, c * 12, vol_usd=500_000.0, n_trades=500),
    }
    _sigs, stats = mr_1h.generate_signals(bars, timeframe="1h", min_vol24_usd=25_000.0, top_n=3)
    assert "USDT0/USDC" in stats["skipped_stables"]
    assert "NVDAX/USDC" in stats["skipped_stables"]
    last_eligible_ts = max(stats["eligible_topk_by_ts"].keys())
    topk = stats["eligible_topk_by_ts"][last_eligible_ts]
    assert topk == {"UBTC/USDC", "HYPE/USDC", "USOL/USDC"}
    assert "KHYPE/USDC" not in topk  # lower-vol duplicate of HYPE dropped
    assert "SMALL/USDC" not in topk  # ranked below Top-3


# ---------------------------------------------------------------- 2. Exact streaming-vs-batch parity (all 6 strategies)
def _build_parity_corpus() -> dict[str, pd.DataFrame]:
    """Build deterministic UBTC + HYPE + PURR hourly bars with a 2h gap that fire ALL 6 canonical strategies."""
    n_total = 260
    # Inject a 2-hour missing gap by dropping indices 210 and 211 (ts jumps 209h -> 212h)
    idx_keep = [i for i in range(n_total) if i not in (210, 211)]
    ts_list = [BASE_TS_MS + i * HOUR_MS for i in idx_keep]

    rng = np.random.default_rng(123)
    # UBTC trends gently upward above SMA50 (enabling xs_momentum_top and keeping ret_4h > -0.03)
    u_ret = 0.0012 + rng.normal(0.0, 0.002, size=len(ts_list))
    u_c = 90_000.0 * np.cumprod(1.0 + u_ret)
    u_o, u_h, u_l, u_c = _ohlc_from_closes(u_c, spread=0.003)

    # HYPE: strong steady uptrend (so EMA20 > EMA50, ret_mom(168) > 0, rs_rank = 1.0 >= 0.50),
    # with a breakout volume spike (fires ts_momentum), a pullback keeping EMA20 > EMA50 (fires
    # mom_informed_mr + rsi2_mr + bollinger_mr + xs_rel_mr), and UTC midnight rebalances (fires xs_momentum_top).
    h_c = np.zeros(len(ts_list), dtype=np.float64)
    h_v = np.full(len(ts_list), 40_000.0, dtype=np.float64)
    p = 20.0
    for i in range(len(ts_list)):
        if i == 180:
            # Breakout bar above prior 20 highs with volume surge -> ts_momentum
            p *= 1.045
            h_v[i] = 120_000.0
        elif i in (185, 186, 187):
            # Sharp dip after sustained rally: EMA20 stays > EMA50, ret_mom > 0, rs_rank >= 0.50
            # -> fires mom_informed_mr, rsi2_mr, bollinger_mr, xs_rel_mr
            p *= 0.945 if i == 185 else 0.970
        elif i == 188:
            p *= 1.14
        elif i in (225, 226, 227):
            # Second pullback after the gap
            p *= 0.93
        elif i == 228:
            p *= 1.15
        else:
            p *= 1.005 + float(rng.normal(0.0, 0.0015))
        h_c[i] = p
    h_o, h_h, h_l, h_c = _ohlc_from_closes(h_c, spread=0.005)

    # PURR drifts slowly downward/flat so HYPE holds top RS rank (rs_rank=1.0)
    pu_ret = -0.0005 + rng.normal(0.0, 0.002, size=len(ts_list))
    pu_c = 1.0 * np.cumprod(1.0 + pu_ret)
    pu_o, pu_h, pu_l, pu_c = _ohlc_from_closes(pu_c, spread=0.004)

    df_ubtc = _make_bars_df("UBTC/USDC", "@142", ts_list, u_o, u_h, u_l, u_c, vol_usd=50_000.0, n_trades=200)
    df_hype = _make_bars_df("HYPE/USDC", "@107", ts_list, h_o, h_h, h_l, h_c, vol_usd=h_v, n_trades=200)
    df_purr = _make_bars_df("PURR/USDC", "@0", ts_list, pu_o, pu_h, pu_l, pu_c, vol_usd=35_000.0, n_trades=200)
    return {"UBTC/USDC": df_ubtc, "HYPE/USDC": df_hype, "PURR/USDC": df_purr}


def _assert_close_or_both_nan(a: float, b: float, *, tol: float = 1e-12, label: str = "") -> None:
    if math.isnan(a) and math.isnan(b):
        return
    assert math.isfinite(a) and math.isfinite(b), f"{label}: mismatch {a!r} vs {b!r}"
    assert abs(a - b) <= tol * max(1.0, abs(b)), f"{label}: {a!r} != {b!r} (tol={tol})"


def test_streaming_vs_batch_parity_all_strategies_with_gap_and_idempotency(monkeypatch):
    _patch_mr_defaults(monkeypatch)
    expected_strats = {
        "rsi2_mr", "bollinger_mr", "mom_informed_mr",
        "xs_rel_mr", "ts_momentum", "xs_momentum_top",
    }
    assert set(mr_1h.STRAT_SPECS.keys()) == expected_strats

    bars = _build_parity_corpus()
    batch_sigs, _ = mr_1h.generate_signals(bars, timeframe="1h", order_usd=165.0)
    batch_by_strat = {s: set() for s in mr_1h.STRAT_SPECS}
    for sig in batch_sigs:
        batch_by_strat[sig["strat"]].add((sig["strat"], sig["pair"], int(sig["sig_end_ms"])))
    for sname, sset in batch_by_strat.items():
        assert len(sset) > 0, f"expected at least 1 signal for {sname} in parity corpus"

    # Batch indicators per pair
    batch_ind: dict[str, dict[int, dict[str, float]]] = {}
    for pair, df in bars.items():
        cs = pd.Series(df["close"].to_numpy(dtype=np.float64))
        hs = pd.Series(df["high"].to_numpy(dtype=np.float64))
        vs = pd.Series(df["vol_usd"].to_numpy(dtype=np.float64))
        rsi2 = mr_1h.rsi_wilder_series(cs, 2).to_numpy(dtype=np.float64)
        atr = mr_1h.atr14_pct_series(df["high"], df["low"], df["close"], 14).to_numpy(dtype=np.float64)
        sma5 = cs.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
        sma10 = cs.rolling(10, min_periods=10).mean().to_numpy(dtype=np.float64)
        sma20 = cs.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
        std20 = cs.rolling(20, min_periods=20).std(ddof=0).to_numpy(dtype=np.float64)
        sma50 = cs.rolling(50, min_periods=50).mean().to_numpy(dtype=np.float64)
        ema12 = cs.ewm(span=12, min_periods=12, adjust=False).mean().to_numpy(dtype=np.float64)
        ema20 = cs.ewm(span=20, min_periods=20, adjust=False).mean().to_numpy(dtype=np.float64)
        ema36 = cs.ewm(span=36, min_periods=36, adjust=False).mean().to_numpy(dtype=np.float64)
        ema50 = cs.ewm(span=50, min_periods=50, adjust=False).mean().to_numpy(dtype=np.float64)
        donch20 = hs.shift(1).rolling(20, min_periods=20).max().to_numpy(dtype=np.float64)
        vsma20 = vs.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
        ts_a = df["ts_ms"].to_numpy(dtype=np.int64)
        batch_ind[pair] = {
            int(ts_a[i]) + HOUR_MS: {
                "rsi2": float(rsi2[i]), "sma5": float(sma5[i]), "sma10": float(sma10[i]),
                "sma20": float(sma20[i]), "std20": float(std20[i]), "sma50": float(sma50[i]),
                "ema12": float(ema12[i]), "ema20": float(ema20[i]), "ema36": float(ema36[i]),
                "ema50": float(ema50[i]), "donchian_hi20": float(donch20[i]),
                "vol_sma20": float(vsma20[i]), "atr14_pct": float(atr[i]),
            }
            for i in range(len(ts_a))
        }

    contiguous_end_ms: set[tuple[str, int]] = set()
    for pair, df in bars.items():
        ts_a = df["ts_ms"].to_numpy(dtype=np.int64)
        for i in range(len(ts_a) - 1):
            if int(ts_a[i + 1]) - int(ts_a[i]) <= HOUR_MS + MIN_MS:
                contiguous_end_ms.add((pair, int(ts_a[i]) + HOUR_MS))

    hb = mr_1h.HourlyBarState(order_usd=165.0, min_minute_coverage=1)
    ts_all = bars["UBTC/USDC"]["ts_ms"].to_numpy(dtype=np.int64)
    rows_by_pair = {p: df.reset_index(drop=True) for p, df in bars.items()}
    stream_evals: list[mr_1h.BarEvaluation] = []

    for i in range(len(ts_all)):
        # Intentionally feed altcoins BEFORE UBTC/USDC to test finalize_due ordering [1B-C2, 1A-C5]
        for pair in ("PURR/USDC", "HYPE/USDC", "UBTC/USDC"):
            r = rows_by_pair[pair].iloc[i]
            t0 = int(r["ts_ms"])
            o, h, lo, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
            vu, nt = float(r["vol_usd"]), int(r["n_trades"])
            mid_c = (o + c) / 2.0

            # Progressive intra-minute WS candle updates [1B-C1]:
            # same ts_ms with growing range/vol/trades MUST overwrite cleanly without double-counting!
            v1 = vu * 0.4
            nt1 = nt // 2
            assert hb.update_minute(
                pair, str(r["hl_coin"]), t0,
                open_px=o, high_px=max(o, mid_c), low_px=min(o, mid_c), close_px=mid_c,
                vol_usd=v1 * 0.25, n_trades=max(0, nt1 // 3),
            ) is None
            assert hb.update_minute(
                pair, str(r["hl_coin"]), t0,
                open_px=o, high_px=h, low_px=min(o, mid_c), close_px=mid_c,
                vol_usd=v1 * 0.70, n_trades=max(0, nt1 // 2),
            ) is None
            # Final authoritative snapshot for minute t0 (exact same volume/trades)
            assert hb.update_minute(
                pair, str(r["hl_coin"]), t0,
                open_px=o, high_px=h, low_px=min(o, mid_c), close_px=mid_c,
                vol_usd=v1, n_trades=nt1,
            ) is None
            # Identical duplicate replay MUST be idempotent
            assert hb.update_minute(
                pair, str(r["hl_coin"]), t0,
                open_px=o, high_px=h, low_px=min(o, mid_c), close_px=mid_c,
                vol_usd=v1, n_trades=nt1,
            ) is None

            # Second forming minute t0+30m folds t0 and carries the remainder of vol_usd & n_trades
            v2 = vu * 0.6
            nt2 = nt - nt1
            assert hb.update_minute(
                pair, str(r["hl_coin"]), t0 + 30 * MIN_MS,
                open_px=mid_c, high_px=max(mid_c, c), low_px=lo, close_px=c,
                vol_usd=v2, n_trades=nt2,
            ) is None
            # Stale minute (t0 < min_ts_ms) MUST be ignored
            assert hb.update_minute(
                pair, str(r["hl_coin"]), t0,
                open_px=o * 9.0, high_px=h * 9.0, low_px=lo * 0.1, close_px=c * 9.0,
                vol_usd=999_999.0, n_trades=99_999,
            ) is None

        # With grace_s=3.0: before +3.0s, bar is NOT flushed yet
        premature = hb.finalize_due((int(ts_all[i]) + HOUR_MS) / 1000.0 + 1.0, grace_s=3.0)
        assert premature == []
        # After +3.0s grace, finalize_due flushes UBTC/USDC FIRST, then HYPE/USDC, PURR/USDC
        flushed = hb.finalize_due((int(ts_all[i]) + HOUR_MS) / 1000.0 + 3.0, grace_s=3.0)
        assert [ev.pair for ev in flushed] == ["UBTC/USDC", "HYPE/USDC", "PURR/USDC"]
        # Verify no double-counting on progressive WS updates
        for ev in flushed:
            ref_row = rows_by_pair[ev.pair].iloc[i]
            assert math.isclose(ev.vol24_usd, sum(rows_by_pair[ev.pair]["vol_usd"].iloc[max(0, i - 23):i + 1]), rel_tol=1e-12) or (
                i >= 23 and (int(ts_all[i]) - int(ts_all[i - 23])) > 23 * HOUR_MS
            )
            assert math.isclose(ev.close, float(ref_row["close"]), rel_tol=1e-12)
        stream_evals.extend(flushed)

    stream_sigs: set[tuple[str, str, int]] = set()
    close_idx_by_end: dict[str, dict[int, tuple[int, np.ndarray]]] = {}
    for pair, df in bars.items():
        ts_p = df["ts_ms"].to_numpy(dtype=np.int64)
        c_p = df["close"].to_numpy(dtype=np.float64)
        close_idx_by_end[pair] = {int(ts_p[i]) + HOUR_MS: (i, c_p) for i in range(len(ts_p))}

    for ev in stream_evals:
        ref = batch_ind[ev.pair][ev.sig_end_ms]
        for field in (
            "rsi2", "sma5", "sma10", "sma20", "sma50",
            "ema12", "ema20", "ema36", "ema50",
            "donchian_hi20", "vol_sma20", "atr14_pct",
        ):
            _assert_close_or_both_nan(getattr(ev, field), ref[field], tol=1e-12, label=f"{ev.pair}@{ev.sig_end_ms}.{field}")
        idx_c, c_p = close_idx_by_end[ev.pair][ev.sig_end_ms]
        ref_std20_exact = float(np.std(c_p[idx_c - 19:idx_c + 1], ddof=0)) if idx_c >= 19 else float("nan")
        _assert_close_or_both_nan(ev.std20, ref_std20_exact, tol=1e-12, label=f"{ev.pair}@{ev.sig_end_ms}.std20_exact")
        if not math.isnan(ev.std20):
            assert abs(ev.std20 - ref["std20"]) <= 1e-12 * max(1.0, abs(ev.close))
        if (ev.pair, ev.sig_end_ms) in contiguous_end_ms:
            for sname in ev.entries:
                stream_sigs.add((sname, ev.pair, ev.sig_end_ms))

    # Bar immediately after the 2h gap must have NaN ubtc_ret_4h (never poisoned / forward-filled)
    post_gap_ts = BASE_TS_MS + 212 * HOUR_MS + HOUR_MS
    post_gap_ev = next(ev for ev in stream_evals if ev.pair == "HYPE/USDC" and ev.sig_end_ms == post_gap_ts)
    assert math.isnan(post_gap_ev.ubtc_ret_4h)

    batch_sig_set = {(s["strat"], s["pair"], int(s["sig_end_ms"])) for s in batch_sigs}
    assert stream_sigs == batch_sig_set


def test_progressive_ws_update_exact_bar_volume_and_trades():
    """Dedicated [1B-C1] regression test: 4 progressive ticks on one minute produce exact final OHLCV+trades."""
    hb = mr_1h.HourlyBarState(order_usd=165.0, min_minute_coverage=1)
    t0 = BASE_TS_MS
    for vol, ntr, hi, lo, cl in (
        (1_000.0, 10, 101.0, 99.5, 100.5),
        (2_500.0, 25, 103.0, 99.0, 102.0),
        (4_000.0, 40, 104.0, 98.5, 101.5),
        (5_000.0, 50, 104.5, 98.0, 103.0),
    ):
        assert hb.update_minute(
            "HYPE/USDC", "@107", t0,
            open_px=100.0, high_px=hi, low_px=lo, close_px=cl,
            vol_usd=vol, n_trades=ntr,
        ) is None
    ev = hb.finalize_due((t0 + HOUR_MS) / 1000.0 + 3.0, grace_s=3.0)
    assert len(ev) == 1
    assert math.isclose(ev[0].vol24_usd, 5_000.0, rel_tol=1e-12)
    assert ev[0].trades24 == 50
    assert math.isclose(ev[0].close, 103.0, rel_tol=1e-12)


# ---------------------------------------------------------------- 3. Scale-invariant atr14_pct [1A-C2]
def test_scale_invariant_atr14_pct_on_80pct_crash():
    """Regression [1A-C2]: an -80% price crash must NOT explode atr14_pct above 1.0."""
    n = 30
    closes = np.full(n, 100.0)
    closes[18:] = 20.0  # sudden -80% crash
    opens, highs, lows, closes = _ohlc_from_closes(closes, spread=0.01)

    s_atr = mr_1h.atr14_pct_series(pd.Series(highs), pd.Series(lows), pd.Series(closes), period=14)
    w_atr = mr_1h.WilderATR(14)
    stream_vals = [w_atr.update(float(highs[i]), float(lows[i]), float(closes[i])) for i in range(n)]

    for i in range(n):
        _assert_close_or_both_nan(stream_vals[i], float(s_atr.iloc[i]), tol=1e-12, label=f"atr[{i}]")
        if math.isfinite(stream_vals[i]):
            assert 0.0 <= stream_vals[i] < 1.0, f"atr14_pct exploded at i={i}: {stream_vals[i]}"
    # Crash bar true range is ~81/100 = 0.81 (NOT 81/20 = 4.05!)
    assert float(s_atr.iloc[18]) < 0.25


# ---------------------------------------------------------------- 4. CLOB cost model
def test_clob_cost_model_tiers_impact_override_mult_and_nan_safety(monkeypatch):
    _patch_mr_defaults(monkeypatch)
    assert mr_1h.TAKER_FEE == 0.00070
    assert mr_1h.MAKER_FEE == 0.00040

    # Live-L2-calibrated tier floors: 0.5 / 2.0 / 6.0 / 10.0 bp/side
    assert math.isclose(mr_1h.side_cost_frac(5_000_000.0, 200_000.0, 0.0, 0.0), 0.00070 + 0.00005, abs_tol=1e-12)
    assert math.isclose(mr_1h.side_cost_frac(1_000_000.0, 40_000.0, 0.0, 0.0), 0.00070 + 0.00020, abs_tol=1e-12)
    assert math.isclose(mr_1h.side_cost_frac(250_000.0, 10_000.0, 0.0, 0.0), 0.00070 + 0.00060, abs_tol=1e-12)
    assert math.isclose(mr_1h.side_cost_frac(50_000.0, 2_000.0, 0.0, 0.0), 0.00070 + 0.00100, abs_tol=1e-12)

    # Bounded stress-vol widening: caps at min(2.5 * tier, 0.005)
    c_hi_vol_mid = mr_1h.side_cost_frac(1_000_000.0, 40_000.0, 0.50, 0.0)  # tier=2bp -> capped at 5bp
    assert math.isclose(c_hi_vol_mid, 0.00070 + 0.00050, abs_tol=1e-12)
    c_hi_vol_sm = mr_1h.side_cost_frac(50_000.0, 2_000.0, 0.50, 0.0)  # tier=10bp -> capped at 25bp
    assert math.isclose(c_hi_vol_sm, 0.00070 + 0.00250, abs_tol=1e-12)

    # eff_vol1h >= 500 floor (no median collapse)
    c_zero_v = mr_1h.side_cost_frac(0.0, 0.0, 0.02, 200.0)
    c_500_v = mr_1h.side_cost_frac(0.0, 500.0, 0.02, 200.0)
    c_tiny_v = mr_1h.side_cost_frac(0.0, 5.0, 0.02, 200.0)
    assert math.isclose(c_zero_v, c_500_v, abs_tol=1e-12)
    assert math.isclose(c_tiny_v, c_500_v, abs_tol=1e-12)
    # Also max(v1h_in, v24 / 24.0, 500.0) prevents median collapse when vol24 is healthy
    assert math.isclose(
        mr_1h.side_cost_frac(240_000.0, 10.0, 0.02, 200.0),
        mr_1h.side_cost_frac(240_000.0, 10_000.0, 0.02, 200.0),
        abs_tol=1e-12,
    )

    # maker=True is fee-only optimistic upper bound (ignores spread, impact, friction_mult)
    for ord_u, fm in ((0.0, 1.0), (10_000.0, 3.0)):
        assert math.isclose(
            mr_1h.side_cost_frac(50_000.0, 500.0, 0.10, ord_u, maker=True, friction_mult=fm),
            mr_1h.MAKER_FEE,
            abs_tol=1e-12,
        )

    # Square-root market impact monotonicity & 4x order -> 2x impact
    c0 = mr_1h.side_cost_frac(1_000_000.0, 10_000.0, 0.03, 0.0)
    c1 = mr_1h.side_cost_frac(1_000_000.0, 10_000.0, 0.03, 100.0)
    c4 = mr_1h.side_cost_frac(1_000_000.0, 10_000.0, 0.03, 400.0)
    c_big = mr_1h.side_cost_frac(1_000_000.0, 10_000.0, 0.03, 10_000.0)
    assert c0 < c1 < c4 < c_big
    assert math.isclose((c4 - c0) / (c1 - c0), 2.0, rel_tol=1e-9)

    # Live spread_bps override (half spread = spread_bps / 2e4, floored at 0.5 bp)
    c_sp = mr_1h.side_cost_frac(50_000.0, 2_000.0, 0.05, 0.0, spread_bps=12.0)
    assert math.isclose(c_sp, 0.00070 + 0.00060, abs_tol=1e-12)
    c_sp_floor = mr_1h.side_cost_frac(50_000.0, 2_000.0, 0.05, 0.0, spread_bps=0.2)
    assert math.isclose(c_sp_floor, 0.00070 + 0.00005, abs_tol=1e-12)

    # friction_mult scales stochastic friction ONLY (never contractual TAKER_FEE)
    c_1x = mr_1h.side_cost_frac(200_000.0, 10_000.0, 0.025, 250.0, friction_mult=1.0)
    c_2x = mr_1h.side_cost_frac(200_000.0, 10_000.0, 0.025, 250.0, friction_mult=2.0)
    stoch_1x = c_1x - mr_1h.TAKER_FEE
    assert math.isclose(c_2x, mr_1h.TAKER_FEE + 2.0 * stoch_1x, abs_tol=1e-12)
    assert c_2x < 2.0 * c_1x
    assert math.isclose(mr_1h.rt_est_frac(200_000.0, 10_000.0, 0.025, 250.0), 2.0 * c_1x, abs_tol=1e-12)

    # Exact multiplicative RT avg_cost_bp in summarise_trades
    en_c, ex_c = 0.0012, 0.0015
    summ = mr_1h.summarise_trades([{
        "pair": "HYPE/USDC", "day": "2026-09-01", "month": "2026-09",
        "ret": (1.0 - ex_c) / (1.0 + en_c) - 1.0,
        "en_cost": en_c, "ex_cost": ex_c, "exit_kind": "sig", "hold_h": 2.0,
    }])
    expected_rt_bp = (1.0 - (1.0 - ex_c) / (1.0 + en_c)) * 1e4
    assert math.isclose(summ["avg_cost_bp"], round(expected_rt_bp, 2), abs_tol=1e-9)

    # Non-finite input safety: never returns NaN or inf
    for bad in (float("nan"), float("inf"), float("-inf"), -5.0, None):
        val = mr_1h.side_cost_frac(bad, bad, bad, bad, spread_bps=bad, friction_mult=bad)
        assert math.isfinite(val) and val > 0.0


# ---------------------------------------------------------------- 5. Conservative intrabar SL & latency
def test_intrabar_sl_ordering_gap_latency_crash_guard_and_non_overlap(monkeypatch):
    _patch_mr_defaults(monkeypatch)
    n = 30
    ts = [BASE_TS_MS + i * HOUR_MS for i in range(n)]
    o = np.full(n, 100.0)
    h = np.full(n, 101.0)
    lo = np.full(n, 99.0)
    c = np.full(n, 100.0)

    # Signal at idx=4 -> base entry at idx=5 open=100.0.
    # Bar 5 dips BELOW post-slippage 8% SL while closing ABOVE SMA5 (120.0).
    o[5] = 100.0
    lo[5] = 90.0
    h[5] = 122.0
    c[5] = 120.0
    df = _make_bars_df("TEST/USDC", "@200", ts, o, h, lo, c, vol_usd=500_000.0, n_trades=200)
    sig = {
        "strat": "rsi2_mr", "pair": "TEST/USDC", "hl_coin": "@200",
        "sig_idx": 4, "sig_ts_ms": ts[4], "sig_end_ms": ts[4] + HOUR_MS,
        "max_hold_bars": 4, "atr14_pct": 0.02, "ubtc_ret_6h": -0.01,
    }

    # SL wins BEFORE target exit AND uses post-slippage en_fill_px * (1 - sl) reference
    tr = mr_1h.simulate_trades({"TEST/USDC": df}, [sig], stop_loss_frac=0.08, sl_gap_penalty_bps=10.0)
    assert len(tr) == 1
    assert tr[0]["exit_kind"] == "stop_loss"
    expected_sl_lvl = 100.0 * (1.0 + tr[0]["en_cost"]) * (1.0 - 0.08)
    assert math.isclose(tr[0]["exit_px"], expected_sl_lvl * (1.0 - 0.0010), rel_tol=1e-12)
    assert tr[0]["exit_px"] > 92.0 * (1.0 - 0.0010)  # strictly higher than pre-slippage ref

    # Gap-down open below SL uses min(open, sl_px_level) * (1 - gap)
    o_gap, lo_gap, c_gap = o.copy(), lo.copy(), c.copy()
    o_gap[5], lo_gap[5], c_gap[5] = 100.0, 99.0, 99.5
    o_gap[6], lo_gap[6], c_gap[6] = 85.0, 84.0, 95.0
    df_gap = _make_bars_df("TEST/USDC", "@200", ts, o_gap, h, lo_gap, c_gap, vol_usd=500_000.0, n_trades=200)
    tr_gap = mr_1h.simulate_trades({"TEST/USDC": df_gap}, [sig], stop_loss_frac=0.08, sl_gap_penalty_bps=10.0)
    assert len(tr_gap) == 1 and tr_gap[0]["exit_kind"] == "stop_loss"
    assert math.isclose(tr_gap[0]["exit_px"], 85.0 * (1.0 - 0.0010), rel_tol=1e-12)

    # Exact max_hold_bars: t_max = en_idx + max_hold_bars - 1 (NOT +1!)
    o_to = np.full(n, 100.0)
    h_to = np.full(n, 100.5)
    lo_to = np.full(n, 99.5)
    c_to = np.full(n, 100.0)
    df_to = _make_bars_df("TEST/USDC", "@200", ts, o_to, h_to, lo_to, c_to, vol_usd=500_000.0, n_trades=200)
    sig_to = {**sig, "max_hold_bars": 4}  # en_idx=5 -> t_max=5+4-1=8 -> exits at bar 9 open (hold_bars=4)
    tr_to = mr_1h.simulate_trades({"TEST/USDC": df_to}, [sig_to], stop_loss_frac=0.0)
    assert len(tr_to) == 1
    assert tr_to[0]["exit_kind"] == "timeout"
    assert tr_to[0]["hold_bars"] == 4
    assert tr_to[0]["ex_bar_ts_ms"] == ts[8]
    assert tr_to[0]["ex_ts_ms"] == ts[9]

    # Exit contiguity <= iv_ms + 60_000: if bar k+1 is missing, exits at close[k] instead of jumping gap
    df_ex_gap = df_to.drop(index=9).reset_index(drop=True)
    tr_ex_gap = mr_1h.simulate_trades({"TEST/USDC": df_ex_gap}, [sig_to], stop_loss_frac=0.0)
    assert len(tr_ex_gap) == 1
    assert tr_ex_gap[0]["ex_ts_ms"] == ts[8] + HOUR_MS
    assert math.isclose(tr_ex_gap[0]["exit_px"], c_to[8], rel_tol=1e-12)

    # +1b latency shifts entry to open[t+2] (idx=6)
    o_lat = np.full(n, 100.0)
    o_lat[6] = 103.5
    c_lat = np.full(n, 100.0)
    c_lat[7] = 110.0
    df_lat = _make_bars_df("TEST/USDC", "@200", ts, o_lat, np.full(n, 112.0), np.full(n, 99.0), c_lat, vol_usd=500_000.0, n_trades=200)
    tr_lat = mr_1h.simulate_trades({"TEST/USDC": df_lat}, [sig], stop_loss_frac=0.0, latency_bars=1)
    assert len(tr_lat) == 1
    assert tr_lat[0]["en_ts_ms"] == ts[6]
    assert math.isclose(tr_lat[0]["entry_px"], 103.5, rel_tol=1e-12)

    # +1b latency skips trade when bar t+2 is missing
    df_miss = df_lat.drop(index=6).reset_index(drop=True)
    assert mr_1h.simulate_trades({"TEST/USDC": df_miss}, [sig], stop_loss_frac=0.0, latency_bars=1) == []

    # BTC crash guard skips crash bars (ubtc_ret_6h <= -0.04)
    assert mr_1h.simulate_trades({"TEST/USDC": df_lat}, [{**sig, "ubtc_ret_6h": -0.04}], stop_loss_frac=0.0, btc_crash_guard_6h=-0.04) == []
    assert len(mr_1h.simulate_trades({"TEST/USDC": df_lat}, [{**sig, "ubtc_ret_6h": -0.039}], stop_loss_frac=0.0, btc_crash_guard_6h=-0.04)) == 1

    # Non-overlap per (strat, pair)
    sig2 = {**sig, "sig_idx": 5, "sig_ts_ms": ts[5], "sig_end_ms": ts[5] + HOUR_MS}
    sig_other = {**sig2, "strat": "bollinger_mr"}
    tr_no = mr_1h.simulate_trades({"TEST/USDC": df_to}, [sig, sig2, sig_other], stop_loss_frac=0.0)
    assert [(t["strat"], t["en_ts_ms"]) for t in tr_no] == [
        ("bollinger_mr", ts[6]),
        ("rsi2_mr", ts[5]),
    ]

    # sl_cooldown_bars blocks re-entry after stop_loss for cooldown_bars * iv_ms
    sig_after_sl_blocked = {**sig, "sig_idx": 7, "sig_ts_ms": ts[7], "sig_end_ms": ts[7] + HOUR_MS}  # en=8 < ex(6)+6=12
    sig_after_sl_ok = {**sig, "sig_idx": 12, "sig_ts_ms": ts[12], "sig_end_ms": ts[12] + HOUR_MS}   # en=13 >= ex(6)+6=12
    tr_cd = mr_1h.simulate_trades(
        {"TEST/USDC": df}, [sig, sig_after_sl_blocked, sig_after_sl_ok],
        stop_loss_frac=0.08, sl_cooldown_bars=6,
    )
    assert [t["en_ts_ms"] for t in tr_cd] == [ts[5], ts[13]]


# ---------------------------------------------------------------- 6. Portfolio, DSR, Sortino, Liang-Zeger, DEV/HLD split
def test_portfolio_risk_parity_caps_and_conservation():
    ts = [BASE_TS_MS + i * HOUR_MS for i in range(48)]
    bars = {}
    for p in ("A/USDC", "B/USDC", "C/USDC", "D/USDC"):
        arr = np.full(len(ts), 100.0)
        bars[p] = _make_bars_df(p, p, ts, arr, arr, arr, arr, vol_usd=500_000.0, n_trades=200)

    def _mk_trade(
        pair: str, atr: float, ret: float, *,
        en_h: int = 1, ex_h: int = 10, edge_ratio: float = 2.0, en_vol24: float = 500_000.0,
        dynamic_cost: bool = False, eff_vol1h: float = 20_000.0,
    ) -> dict:
        tr = {
            "strat": "rsi2_mr", "pair": pair, "hl_coin": pair,
            "en_ts_ms": ts[en_h], "ex_ts_ms": ts[ex_h],
            "entry_px": 100.0, "exit_px": 100.0 * (1.0 + ret),
            "en_cost": 0.001, "ex_cost": 0.001,
            "atr14_pct": atr, "ret": ret, "exit_kind": "sig", "hold_h": ex_h - en_h,
            "edge_ratio": edge_ratio, "en_vol24": en_vol24,
        }
        if dynamic_cost:
            tr.update({
                "en_atr_pct": atr, "ex_atr_pct": atr,
                "en_eff_vol1h": eff_vol1h, "ex_eff_vol1h": eff_vol1h,
                "ex_vol24": en_vol24, "maker": False, "friction_mult": 1.0, "bars_per_day": 24.0,
            })
        return tr

    # Symmetric slot cap: max_gross_frac * eq / max_positions (0.85 * 1000 / 2 = $425)
    t_sym = [_mk_trade("A/USDC", atr=0.005, ret=0.10)]
    port_sym = mr_1h.simulate_portfolio(
        t_sym, bars, capital_usd=1000.0, max_positions=2, risk_budget=0.10, max_gross_frac=0.85,
    )
    # Gross deployed = $425, net pnl ≈ 425 * ((1+0.10)*(1-0.001)/(1+0.001) - 1)
    expected_sym = 425.0 * (((1.10 * 0.999) / 1.001) - 1.0)
    assert math.isclose(port_sym["net_pnl_usd"], expected_sym, abs_tol=0.05)
    assert port_sym["conservation_err"] < 1e-8

    # atr_floor = 0.005: ultra-low ATR (0.0001) sizes identically to ATR=0.005
    p_tiny_atr = mr_1h.simulate_portfolio([_mk_trade("A/USDC", atr=0.0001, ret=0.10)], bars, capital_usd=1000.0, max_positions=2, risk_budget=0.001)
    p_floor_atr = mr_1h.simulate_portfolio([_mk_trade("A/USDC", atr=0.005, ret=0.10)], bars, capital_usd=1000.0, max_positions=2, risk_budget=0.001)
    assert math.isclose(p_tiny_atr["net_pnl_usd"], p_floor_atr["net_pnl_usd"], abs_tol=1e-6)

    # Causal non-alphabetical tie-breaking: (-edge_ratio, -vol24_usd, pair)
    # D/USDC has highest edge_ratio (5.0), C/USDC ties B/USDC on edge_ratio (3.0) but higher vol24 -> picks D then C!
    t_tie = [
        _mk_trade("A/USDC", 0.02, 0.01, edge_ratio=1.0, en_vol24=999_000.0),
        _mk_trade("B/USDC", 0.02, 0.02, edge_ratio=3.0, en_vol24=200_000.0),
        _mk_trade("C/USDC", 0.02, 0.10, edge_ratio=3.0, en_vol24=800_000.0),
        _mk_trade("D/USDC", 0.02, 0.20, edge_ratio=5.0, en_vol24=100_000.0),
    ]
    port_tie = mr_1h.simulate_portfolio(t_tie, bars, capital_usd=1000.0, max_positions=2, risk_budget=0.005, max_gross_frac=0.85)
    assert port_tie["n_trades"] == 2 and port_tie["n_skipped_cap"] == 2
    # Each slot sized at 1000*0.005/0.02 = $250 -> D (+20%) + C (+10%) ≈ $74.25 net
    exp_d = 250.0 * (((1.20 * 0.999) / 1.001) - 1.0)
    exp_c = 250.0 * (((1.10 * 0.999) / 1.001) - 1.0)
    assert math.isclose(port_tie["net_pnl_usd"], exp_d + exp_c, abs_tol=0.05)

    # Dynamic q_usd cost recomputation: smaller eff_vol1h -> strictly higher impact cost -> lower net PnL
    p_liq = mr_1h.simulate_portfolio([_mk_trade("A/USDC", 0.02, 0.05, dynamic_cost=True, eff_vol1h=500_000.0)], bars, capital_usd=1000.0, max_positions=2, risk_budget=0.01)
    p_thin = mr_1h.simulate_portfolio([_mk_trade("A/USDC", 0.02, 0.05, dynamic_cost=True, eff_vol1h=500.0)], bars, capital_usd=1000.0, max_positions=2, risk_budget=0.01)
    assert p_thin["net_pnl_usd"] < p_liq["net_pnl_usd"]

    # Sortino uses full-N denominator sqrt(mean(min(r, 0)^2))
    t_sort = [
        _mk_trade("A/USDC", 0.02, 0.10, en_h=0, ex_h=5),
        _mk_trade("B/USDC", 0.02, -0.02, en_h=24, ex_h=30),
    ]
    p_sort = mr_1h.simulate_portfolio(
        t_sort, bars, capital_usd=1000.0, max_positions=2, risk_budget=0.01,
        start_day="2026-09-01", end_day="2026-09-04",
    )
    dr = np.asarray(p_sort["daily_returns"], dtype=np.float64)
    dn_sd = float(np.sqrt(np.mean(np.minimum(dr, 0.0) ** 2)))
    expected_sortino = float(np.mean(dr)) / dn_sd * math.sqrt(365.0)
    assert math.isclose(p_sort["sortino"], round(expected_sortino, 3), abs_tol=1e-3)


def test_dsr_ddof1_mintrl_and_liang_zeger_sign_invariant():
    rng = np.random.default_rng(42)
    base = rng.normal(0.002, 0.01, size=200)
    collinear = {f"c{i}": base + rng.normal(0.0, 0.0005, size=200) for i in range(4)}
    orthogonal = {f"o{i}": rng.normal(0.002, 0.01, size=200) for i in range(4)}

    dsr_col, neff_col = mr_1h.compute_dsr(collinear, "c0")
    dsr_ort, neff_ort = mr_1h.compute_dsr(orthogonal, "o0")
    assert 0.0 <= dsr_col <= 1.0 and 0.0 <= dsr_ort <= 1.0
    assert neff_col < neff_ort
    assert neff_col < 1.5 and neff_ort > 3.0

    # Verify compute_dsr matches ddof=1 explicitly on a single-candidate array
    arr = np.array([0.01, -0.005, 0.02, 0.003, -0.002, 0.015, 0.004])
    dsr_s, neff_s = mr_1h.compute_dsr({"only": arr}, "only")
    assert neff_s == 1.0
    sr_ddof1 = float(np.mean(arr)) / float(np.std(arr, ddof=1))
    sk, ku = mr_1h._skew_kurt(arr)
    denom = math.sqrt(max(1.0 - sk * sr_ddof1 + ((ku - 1.0) / 4.0) * (sr_ddof1 ** 2), 1e-6))
    from scipy import stats as sp_stats
    exp_dsr = float(sp_stats.norm.cdf(sr_ddof1 * math.sqrt(len(arr) - 1) / denom))
    assert math.isclose(dsr_s, exp_dsr, rel_tol=1e-12)

    # Zero-variance series safely returns (0.0, 1.0)
    assert mr_1h.compute_dsr({"z": np.zeros(50)}, "z") == (0.0, 1.0)

    # MinTRL: finite & positive for SR > 0, None for SR <= 0
    _psr_p, trl_pos = mr_1h._psr_and_mintrl(rng.normal(0.005, 0.01, size=120))
    assert trl_pos is not None and math.isfinite(trl_pos) and trl_pos > 0.0
    assert mr_1h._psr_and_mintrl(np.zeros(120))[1] is None
    assert mr_1h._psr_and_mintrl(rng.normal(-0.005, 0.01, size=120))[1] is None

    # Liang-Zeger trade-weighted t-stat sign invariant:
    # 10 tiny positive trades on day 1 vs 20 large negative trades on days 2 & 3 -> negative trade-weighted mean
    # MUST produce negative t-stat (an equal-day-weighted average could erroneously flip positive!).
    trades_neg_mean = (
        [{"pair": "A/USDC", "day": "2026-09-01", "month": "2026-09", "ret": 0.05, "en_cost": 0.001, "ex_cost": 0.001, "exit_kind": "sig", "hold_h": 1.0}]
        + [{"pair": "A/USDC", "day": "2026-09-02", "month": "2026-09", "ret": 0.05, "en_cost": 0.001, "ex_cost": 0.001, "exit_kind": "sig", "hold_h": 1.0}]
        + [{"pair": "A/USDC", "day": "2026-09-03", "month": "2026-09", "ret": -0.02, "en_cost": 0.001, "ex_cost": 0.001, "exit_kind": "sig", "hold_h": 1.0} for _ in range(10)]
    )
    # Equal-day mean would be (+0.05 + 0.05 - 0.02) / 3 = +0.0267 > 0, while trade-weighted mean is -0.0083 < 0!
    summ = mr_1h.summarise_trades(trades_neg_mean)
    assert summ["clip_bp"] < 0.0
    assert summ["t"] is not None and summ["t"] < 0.0
    assert summ["p"] is not None and summ["p"] > 0.5


def test_strict_dev_vs_holdout_separation_and_end_equity_mark():
    """Regression [1A-C4]: DEV trades exiting past dev_end_ms are purged and final_eq == daily_eq[-1]."""
    n = 120
    ts = [BASE_TS_MS + i * HOUR_MS for i in range(n)]
    arr = np.full(n, 100.0)
    df = _make_bars_df("HYPE/USDC", "@107", ts, arr, arr + 0.5, arr - 0.5, arr, vol_usd=500_000.0, n_trades=200)
    dev_end_ms = mr_1h._day_end_ms("2026-09-02")  # covers hours 0..47

    # Signal at hour 45 -> enters hour 46, max_hold=8 -> exits hour 54 (> dev_end_ms!) -> MUST be purged!
    sig_cross = {
        "strat": "rsi2_mr", "pair": "HYPE/USDC", "hl_coin": "@107",
        "sig_idx": 45, "sig_ts_ms": ts[45], "sig_end_ms": ts[45] + HOUR_MS,
        "max_hold_bars": 8, "atr14_pct": 0.02, "ubtc_ret_6h": 0.0,
    }
    tr_dev = mr_1h.simulate_trades({"HYPE/USDC": df}, [sig_cross], stop_loss_frac=0.0, max_exit_ts_ms=dev_end_ms)
    assert tr_dev == []

    # Trade still open at end_day gets force-closed cleanly and daily_eq[-1] == final_eq exactly (< 1e-8)
    tr_open_end = [{
        "strat": "rsi2_mr", "pair": "HYPE/USDC", "hl_coin": "@107",
        "en_ts_ms": ts[40], "ex_ts_ms": ts[60],
        "entry_px": 100.0, "exit_px": 105.0,
        "en_cost": 0.001, "ex_cost": 0.001,
        "atr14_pct": 0.02, "ret": 0.048, "exit_kind": "sig", "hold_h": 20.0,
    }]
    port = mr_1h.simulate_portfolio(
        tr_open_end, {"HYPE/USDC": df},
        capital_usd=1000.0, max_positions=2, risk_budget=0.01,
        start_day="2026-09-01", end_day="2026-09-02",
    )
    assert port["conservation_err"] < 1e-8
    reconstructed_eq = 1000.0 * float(np.prod(1.0 + np.asarray(port["daily_returns"], dtype=np.float64)))
    assert abs(port["end_equity"] - reconstructed_eq) < 0.01  # end_equity is rounded to cents


# ---------------------------------------------------------------- 7. 15m cross-check & timeframe-aware gate
def test_simulate_trades_15m_crosscheck_detects_intrabar_sl(monkeypatch):
    _patch_mr_defaults(monkeypatch)
    ts15 = [BASE_TS_MS + i * 900_000 for i in range(12)]
    o15 = np.full(12, 100.0)
    l15 = np.full(12, 99.0)
    c15 = np.full(12, 100.5)
    l15[2] = 90.0  # hits 8% SL intrabar
    h15 = np.maximum(o15, c15) + 0.5
    df15 = _make_bars_df("HYPE/USDC", "@107", ts15, o15, h15, l15, c15, vol_usd=20_000.0, n_trades=50)

    trade_no_sl = {
        "pair": "HYPE/USDC", "en_ts_ms": ts15[0], "ex_ts_ms": ts15[8],
        "en_cost": 0.001, "ex_cost": 0.001,
        "ret": (100.5 * 0.999) / (100.0 * 1.001) - 1.0, "exit_kind": "sig",
    }
    res_miss = mr_1h.simulate_trades_15m_crosscheck({"HYPE/USDC": df15}, [trade_no_sl], stop_loss_frac=0.08)
    assert res_miss["n_checked"] == 1
    assert res_miss["sl_1h_count"] == 0 and res_miss["sl_15m_count"] == 1
    assert res_miss["sl_agreement_pct"] == 0.0 and res_miss["mean_diff_bp"] < 0.0

    res_hit = mr_1h.simulate_trades_15m_crosscheck({"HYPE/USDC": df15}, [{**trade_no_sl, "exit_kind": "stop_loss"}], stop_loss_frac=0.08)
    assert res_hit["sl_1h_count"] == 1 and res_hit["sl_15m_count"] == 1 and res_hit["sl_agreement_pct"] == 100.0


def test_check_hl_spot_mr_gate_pass_and_all_failure_branches():
    def _base():
        return (
            {"n": 120, "days": 60, "clip_bp": 40.0, "pf": 1.6, "p": 0.0005},
            {"n": 25, "days": 20, "clip_bp": 20.0, "pf": 1.25, "p": 0.08},  # realistic 45d blind power
            {"nw_t": 2.5, "max_dd_pct": 12.0},
            {"net_return_pct": 3.2, "max_dd_pct": 8.0},
            0.90,
            {"net_return_pct": 1.1},
            {"clip_bp": 15.0},
            {"net_return_pct": 0.9},
            {"net_return_pct": 1.5},  # dev_2x_port
            [{"net_return_pct": 1.0}, {"net_return_pct": 2.0}, {"net_return_pct": 0.5}, {"net_return_pct": -0.2}],
        )

    dt, ht, dp, hp, dsr, h2x, dl1, hl1, d2x, cv = _base()
    ok, msg = mr_1h.check_hl_spot_mr_gate(
        dt, ht, dp, hp, dsr=dsr, hld_2x_port=h2x, dev_lat1_trade=dl1, hld_lat1_port=hl1,
        dev_2x_port=d2x, cv_folds=cv, timeframe="1h",
    )
    assert ok is True and "passed [1h]" in msg

    # 15m is strictly diagnostic_only even with stellar metrics
    ok_15, r_15 = mr_1h.check_hl_spot_mr_gate(
        dt, ht, dp, hp, dsr=dsr, hld_2x_port=h2x, dev_lat1_trade=dl1, hld_lat1_port=hl1,
        dev_2x_port=d2x, cv_folds=cv, timeframe="15m",
    )
    assert not ok_15 and "diagnostic_only" in r_15

    # 1d enforces p <= 0.10 and smaller sample minimums
    ok_1d, _ = mr_1h.check_hl_spot_mr_gate(
        {**dt, "n": 35, "days": 150}, {**ht, "n": 12, "days": 50, "p": 0.08},
        dp, hp, dsr=dsr, hld_2x_port=h2x, dev_lat1_trade=dl1, hld_lat1_port=hl1,
        dev_2x_port=d2x, cv_folds=cv, timeframe="1d",
    )
    assert ok_1d is True
    ok_1d_bad, r_1d_bad = mr_1h.check_hl_spot_mr_gate(
        {**dt, "n": 35, "days": 150}, {**ht, "n": 12, "days": 50, "p": 0.12},
        dp, hp, dsr=dsr, hld_2x_port=h2x, dev_lat1_trade=dl1, hld_lat1_port=hl1,
        dev_2x_port=d2x, cv_folds=cv, timeframe="1d",
    )
    assert not ok_1d_bad and "holdout 1d p=" in r_1d_bad

    def _run_case(mutate):
        dt, ht, dp, hp, dsr, h2x, dl1, hl1, d2x, cv = _base()
        ret = mutate(dt, ht, dp, hp, h2x, dl1, hl1, d2x, cv)
        dsr_val = dsr if ret is None else ret
        return mr_1h.check_hl_spot_mr_gate(
            dt, ht, dp, hp, dsr=dsr_val, hld_2x_port=h2x, dev_lat1_trade=dl1, hld_lat1_port=hl1,
            dev_2x_port=d2x, cv_folds=cv, timeframe="1h",
        )

    assert not _run_case(lambda dt, *_: dt.update(n=79))[0]
    assert not _run_case(lambda dt, *_: dt.update(pf=1.10))[0]
    assert not _run_case(lambda dt, ht, dp, *_: dp.update(nw_t=1.99))[0]
    assert not _run_case(lambda *_: 0.84)[0]
    assert not _run_case(lambda dt, ht, dp, *_: dp.update(max_dd_pct=30.5))[0]
    assert not _run_case(lambda dt, ht, dp, hp, h2x, dl1, *_: dl1.update(clip_bp=0.0))[0]
    assert not _run_case(lambda dt, ht, dp, hp, h2x, dl1, hl1, d2x, *_: d2x.update(net_return_pct=0.0))[0]
    assert not _run_case(lambda dt, ht, dp, hp, h2x, dl1, hl1, d2x, cv: cv[0].update(net_return_pct=-0.5))[0]
    assert not _run_case(lambda dt, ht, *_: ht.update(n=19))[0]
    assert not _run_case(lambda dt, ht, *_: ht.update(pf=1.04))[0]
    assert not _run_case(lambda dt, ht, dp, hp, *_: hp.update(net_return_pct=0.0))[0]
    assert not _run_case(lambda dt, ht, dp, hp, *_: hp.update(max_dd_pct=20.5))[0]
    assert not _run_case(lambda dt, ht, dp, hp, h2x, *_: h2x.update(net_return_pct=-0.1))[0]
    assert not _run_case(lambda dt, ht, dp, hp, h2x, dl1, hl1, *_: hl1.update(net_return_pct=-0.2))[0]

    # NaN / None inputs rejected safely
    ok, r = _run_case(lambda *_: float("nan"))
    assert not ok and "dsr=" in r
    ok, r = _run_case(lambda dt, ht, dp, *_: dp.update(nw_t=float("nan")))
    assert not ok and "nw_t=" in r
    ok, r = _run_case(lambda dt, ht, dp, hp, h2x, *_: h2x.update(net_return_pct=None))
    assert not ok and "2x_fric" in r
    ok, r = _run_case(lambda dt, *_: dt.update(clip_bp=None))
    assert not ok and "dev clip_bp=" in r


# ---------------------------------------------------------------- 8. ops/reset.py MODEL_KINDS [1B-C3]
def test_reset_model_kinds_includes_hl_spot_and_rh_mr():
    assert "hl_spot_mr_1h" in reset.MODEL_KINDS
    assert "rh_mr_1h" in reset.MODEL_KINDS


# ---------------------------------------------------------------- 9. End-to-end multi-TF mr_train.train
def _build_train_corpus(hist_dir: Path, n_days_1h: int = 100, n_days_1d: int = 160) -> None:
    """Create synthetic 1h (+ 15m cross-check) + 1d Parquet corpus with UBTC, USDT0, HYPE, and PURR."""
    rng = np.random.default_rng(2026)

    n_h = n_days_1h * 24
    ts_h = [BASE_TS_MS + i * HOUR_MS for i in range(n_h)]
    u_c = 90_000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.004, size=n_h)))
    _write_parquet_pair(hist_dir, "1h", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts_h, *_ohlc_from_closes(u_c), vol_usd=80_000.0, n_trades=200))
    s_c = 1.0 + rng.normal(0.0, 0.0002, size=n_h)
    _write_parquet_pair(hist_dir, "1h", "USDT0/USDC", _make_bars_df("USDT0/USDC", "@166", ts_h, *_ohlc_from_closes(s_c, 0.0002), vol_usd=500_000.0, n_trades=500))

    for pair, coin, base_px in (("HYPE/USDC", "@107", 25.0), ("PURR/USDC", "@0", 0.50)):
        c = np.empty(n_h, dtype=np.float64)
        p = base_px
        for i in range(n_h):
            m = i % 24
            if m in (10, 11):
                p *= 0.945
            elif m == 12:
                p *= 1.11
            else:
                p *= 1.001 + float(rng.normal(0.0, 0.002))
            c[i] = p
        df_1h = _make_bars_df(pair, coin, ts_h, *_ohlc_from_closes(c, 0.004), vol_usd=60_000.0, n_trades=180)
        _write_parquet_pair(hist_dir, "1h", pair, df_1h)
        ts_15 = [BASE_TS_MS + k * 900_000 for k in range(n_h * 4)]
        c_15 = np.repeat(c, 4)
        _write_parquet_pair(hist_dir, "15m", pair, _make_bars_df(pair, coin, ts_15, *_ohlc_from_closes(c_15, 0.003), vol_usd=15_000.0, n_trades=50))

    # Native 1d corpus so `1d` trains cleanly alongside `1h` and resampled `4h`
    ts_d = [BASE_TS_MS + i * DAY_MS for i in range(n_days_1d)]
    ud_c = 90_000.0 * np.exp(np.cumsum(rng.normal(0.002, 0.015, size=n_days_1d)))
    _write_parquet_pair(hist_dir, "1d", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts_d, *_ohlc_from_closes(ud_c, 0.01), vol_usd=1_500_000.0, n_trades=4000))
    for pair, coin, base_px in (("HYPE/USDC", "@107", 25.0), ("PURR/USDC", "@0", 0.50)):
        c = np.empty(n_days_1d, dtype=np.float64)
        p = base_px
        for i in range(n_days_1d):
            m = i % 7
            if m in (3, 4):
                p *= 0.92
            elif m == 5:
                p *= 1.18
            else:
                p *= 1.005 + float(rng.normal(0.0, 0.01))
            c[i] = p
        _write_parquet_pair(hist_dir, "1d", pair, _make_bars_df(pair, coin, ts_d, *_ohlc_from_closes(c, 0.012), vol_usd=800_000.0, n_trades=2500))


def test_mr_train_multitf_diagnostics_strict_json_and_tamper_rejection(db_conn, tmp_path, monkeypatch):
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    hist_dir = tmp_path / "hl_spot_history"
    _build_train_corpus(hist_dir, n_days_1h=100, n_days_1d=160)

    created_ids: list[int] = []
    try:
        res = mr_train.train(
            history_dir=hist_dir,
            timeframes=("1h", "4h", "1d"),
            holdout_days=45,
            capital_usd=1000.0,
            save=True,
        )
        snap_id = res["snapshot_id"]
        created_ids.append(snap_id)
        art_path = Path(res["artifact_path"])
        art_sha = res["artifact_sha256"]

        assert art_path.exists()
        assert brain_dir.resolve() in art_path.resolve().parents
        assert set(res["by_timeframe"].keys()) == {"1h", "4h", "1d"}
        for tf_name in ("1h", "4h", "1d"):
            assert res["by_timeframe"][tf_name]["available"] is True
        assert "USDT0/USDC" in res["by_timeframe"]["1h"]["corpus"]["signal_stats"]["skipped_stables"]

        # Diagnostic-only SLs (SL=5%) MUST omit blind holdout metrics
        assert len(res["diagnostics"]) > 0
        for diag in res["diagnostics"]:
            assert diag["selectable"] is False
            assert "hld_trade" not in diag
            assert "hld_port" not in diag

        # Saved artifact JSON must contain ZERO NaN/Infinity tokens
        def _reject_nan_const(tok: str):
            raise ValueError(f"forbidden non-standard JSON constant: {tok}")

        raw_txt = art_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_txt, parse_constant=_reject_nan_const)
        assert parsed["kind"] == mr_1h.SNAPSHOT_KIND

        # Direct save_artifact sanitizes NaN/Inf cleanly (strict JSON with no NaN tokens)
        nan_path, nan_sha = mr_1h.save_artifact(
            {"kind": mr_1h.SNAPSHOT_KIND, "bad_nan": float("nan"), "bad_inf": float("inf")},
            out_dir=brain_dir / "hl_spot_mr",
            stamp="nancheck",
        )
        nan_loaded = json.loads(nan_path.read_text(encoding="utf-8"), parse_constant=_reject_nan_const)
        assert nan_loaded["bad_nan"] is None and nan_loaded["bad_inf"] is None
        assert len(nan_sha) == 64

        # Clean load succeeds
        loaded = mr_1h.load_verified_artifact(art_path, expected_sha256=art_sha, allow_root=brain_dir)
        assert loaded["kind"] == mr_1h.SNAPSHOT_KIND

        # Tampered JSON rejected via SHA-256 mismatch
        tampered = brain_dir / "hl_spot_mr" / "tampered.json"
        tampered.write_text(raw_txt + " ", encoding="utf-8")
        with pytest.raises(ValueError, match="sha256 mismatch"):
            mr_1h.load_verified_artifact(tampered, expected_sha256=art_sha, allow_root=brain_dir)

        # Path escaping allow_root rejected
        outside = tmp_path / "outside.json"
        outside.write_text(raw_txt, encoding="utf-8")
        with pytest.raises(ValueError, match="escapes allow_root"):
            mr_1h.load_verified_artifact(outside, expected_sha256=art_sha, allow_root=brain_dir)
    finally:
        _wipe_hl_spot_db(snapshot_ids=created_ids)


# ---------------------------------------------------------------- 10. HlSpotMrSession DB lifecycle & regressions
def _write_session_warmup_parquet(hist_dir: Path, end_ts_ms: int, n_bars: int = 60) -> None:
    ts = [end_ts_ms - (n_bars - i) * HOUR_MS for i in range(n_bars)]
    u_c = np.linspace(90_000.0, 91_000.0, n_bars)
    _write_parquet_pair(hist_dir, "1h", "UBTC/USDC", _make_bars_df("UBTC/USDC", "@142", ts, *_ohlc_from_closes(u_c, 0.002), vol_usd=80_000.0, n_trades=200))
    h_c = np.linspace(20.0, 22.0, n_bars)
    _write_parquet_pair(hist_dir, "1h", "HYPE/USDC", _make_bars_df("HYPE/USDC", "@107", ts, *_ohlc_from_closes(h_c, 0.003), vol_usd=60_000.0, n_trades=200))
    p_c = np.linspace(1.0, 1.1, n_bars)
    _write_parquet_pair(hist_dir, "1h", "PURR/USDC", _make_bars_df("PURR/USDC", "@0", ts, *_ohlc_from_closes(p_c, 0.003), vol_usd=60_000.0, n_trades=200))


def _assert_session_conservation(sess: mr_session.HlSpotMrSession) -> None:
    with transaction() as conn:
        closed = conn.execute(
            "SELECT COALESCE(SUM(realized_usd), 0.0) AS r FROM hl_spot_positions WHERE book = %s AND status = 'closed'",
            (mr_session.BOOK,),
        ).fetchone()
        opens = conn.execute(
            "SELECT qty, mark_px, notional_usd, entry_fee_usd FROM hl_spot_positions WHERE book = %s AND status = 'open'",
            (mr_session.BOOK,),
        ).fetchall()
    realized = float(closed["r"])
    unrl = sum(float(p["qty"]) * float(p["mark_px"]) - (float(p["notional_usd"]) + float(p["entry_fee_usd"])) for p in opens)
    pos_val = sum(float(p["qty"]) * float(p["mark_px"]) for p in opens)
    eq = sess.cash_usd + pos_val
    err = abs((eq - sess.capital_usd) - (realized + unrl))
    assert err < 1e-8, f"conservation violated: err={err}"


def test_hl_spot_mr_session_full_db_lifecycle(db_conn, tmp_path, monkeypatch):
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hl_spot_history"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_hl_spot_db(wipe_all_mr_snaps=True)

    assert mr_session._PENDING_ENTRY_TTL_MS == 120_000

    hydrate_order: list[str] = []
    orig_hydrate = mr_1h.HourlyBarState.hydrate_hourly_bars

    def _spy_hydrate(self, pair, df_1h, *, hl_coin=None):
        hydrate_order.append(pair)
        return orig_hydrate(self, pair, df_1h, hl_coin=hl_coin)

    real_hydrate = mr_1h.HourlyBarState.hydrate_all_hourly_bars
    hydrate_calls: list[list[str]] = []

    def _spy_hydrate(self, bars_by_pair, *, max_bars=200):
        hydrate_calls.append(list(bars_by_pair.keys()))
        return real_hydrate(self, bars_by_pair, max_bars=max_bars)

    monkeypatch.setattr(mr_1h.HourlyBarState, "hydrate_all_hourly_bars", _spy_hydrate)

    t0_ms = BASE_TS_MS + 100 * HOUR_MS
    _write_session_warmup_parquet(hist_dir, end_ts_ms=t0_ms, n_bars=60)

    snap_ids: list[int] = []
    try:
        # 1. Waiting-for-model init (no snapshot in DB yet)
        sess_wait = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess_wait.waiting_for_model is True and sess_wait.snapshot_id is None
        assert math.isclose(sess_wait.cash_usd, 1000.0, abs_tol=1e-9)
        assert len(hydrate_calls) == 1 and hydrate_calls[0][0] == mr_1h.UBTC_PAIR
        assert mr_1h.UBTC_PAIR in sess_wait._warm_pairs

        # 2. Insert snapshot #1 (rsi2_mr, SL=8%, deployable=False) & start session
        s1_id, _, _ = _insert_mr_snapshot(brain_dir, strategy="rsi2_mr", stop_loss_frac=0.08, deployable=False, stamp="s1")
        snap_ids.append(s1_id)
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess.waiting_for_model is False and sess.snapshot_id == s1_id
        assert sess.strategy == "rsi2_mr" and sess.stop_loss_frac == 0.08

        # 3. Live L2 ask entry with depth cap (depth=$200 -> 15% cap = $30)
        now_entry_ms = t0_ms + HOUR_MS + 3_500  # after grace_s=3.0
        res_en = sess.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 18.85, "ask": 18.95, "mid": 18.90, "spread_bps": 52.9, "depth_usd": 200.0, "recv_ms": now_entry_ms}),
            ("candles_1m", {"pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": t0_ms, "open": 21.8, "high": 21.8, "low": 18.8, "close": 18.9, "vol_usd": 15_000.0, "n_trades": 50, "exchange_confirmed": True}),
        ], now_ms=now_entry_ms)
        assert res_en["entered"] == 1 and res_en["open"] == 1
        h_pos = sess._open["HYPE/USDC"]
        assert h_pos["detail"]["fill_src"] == "l2_ask"
        assert h_pos["entry_px"] > 18.95
        assert math.isclose(h_pos["notional_usd"], 30.0, rel_tol=1e-9)
        assert sess.open_coin_map() == {"@107": "HYPE/USDC"}
        _assert_session_conservation(sess)

        # Unique partial index rejects duplicate open row for (book, pair) [1B-C4/H7]
        with pytest.raises(psycopg.errors.UniqueViolation):
            with transaction() as conn:
                conn.execute(
                    "INSERT INTO hl_spot_positions "
                    "(book, pair, hl_coin, strategy, snapshot_id, status, opened_at, "
                    "entry_px, mark_px, qty, notional_usd, entry_fee_usd) "
                    "VALUES (%s, 'HYPE/USDC', '@107', 'rsi2_mr', %s, 'open', now(), 19.0, 19.0, 1.0, 19.0, 0.01)",
                    (mr_session.BOOK, s1_id),
                )

        # mark_px is persisted in Postgres on mark/status write
        sess.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 19.45, "ask": 19.55, "mid": 19.50, "spread_bps": 51.0, "depth_usd": 2000.0, "recv_ms": now_entry_ms + 1_000}),
        ], now_ms=now_entry_ms + 1_000)
        sess.flush_mark()
        with transaction() as conn:
            mk_row = conn.execute("SELECT mark_px FROM hl_spot_positions WHERE id = %s", (h_pos["id"],)).fetchone()
        assert math.isclose(float(mk_row["mark_px"]), 19.50, rel_tol=1e-9)

        # 4. Restart restore preserves open position, mark_px, and exact cash
        saved_cash = sess.cash_usd
        saved_pos_id = h_pos["id"]
        saved_qty = h_pos["qty"]
        sess_r = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert "HYPE/USDC" in sess_r._open
        rp = sess_r._open["HYPE/USDC"]
        assert rp["id"] == saved_pos_id
        assert math.isclose(rp["qty"], saved_qty, rel_tol=1e-12)
        assert math.isclose(sess_r.cash_usd, saved_cash, abs_tol=1e-10)
        _assert_session_conservation(sess_r)

        # 5. Circuit 7 pause blocks entries, throttles DB rail checks (zero DB storm), while SL still exits
        rails.set_entries_paused(True, circuit_id=rails.HL_SPOT_CIRCUIT)
        rail_calls = 0
        orig_load_circuit = rails.load_circuit

        def _spy_load_circuit(conn, cid):
            nonlocal rail_calls
            rail_calls += 1
            return orig_load_circuit(conn, cid)

        monkeypatch.setattr(rails, "load_circuit", _spy_load_circuit)
        now_pause_ms = now_entry_ms + HOUR_MS
        res_blocked = sess_r.on_ws_rows([
            ("l2", {"pair": "PURR/USDC", "bid": 0.89, "ask": 0.90, "mid": 0.895, "spread_bps": 40.0, "depth_usd": 10_000.0, "recv_ms": now_pause_ms}),
            ("candles_1m", {"pair": "PURR/USDC", "hl_coin": "@0", "ts_ms": t0_ms + HOUR_MS, "open": 1.09, "high": 1.09, "low": 0.88, "close": 0.89, "vol_usd": 15_000.0, "n_trades": 50, "exchange_confirmed": True}),
        ], now_ms=now_pause_ms)
        assert res_blocked["entered"] == 0 and "PURR/USDC" not in sess_r._open
        assert rail_calls == 1
        # Feed 5 more ticks with fresh ready entries within <5s throttle window -> ZERO extra DB load_circuit calls!
        for k in range(5):
            sess_r.pending_entries["PURR/USDC"] = {
                "pair": "PURR/USDC", "hl_coin": "@0", "sig_end_ms": now_pause_ms,
                "close": 0.89, "atr14_pct": 0.02, "vol24_usd": 60_000.0, "med_vol1h_usd": 2_500.0,
                "trades24": 200, "dist": 0.10, "rt_est": 0.004, "target": 1.05, "edge_ratio": 25.0,
                "max_hold_bars": 16, "timeframe": "1h",
            }
            sess_r.on_ws_rows([], now_ms=now_pause_ms + k * 200)
        assert rail_calls == 1
        monkeypatch.setattr(rails, "load_circuit", orig_load_circuit)

        # Intrabar stop_loss exit on HYPE/USDC while Circuit 7 is paused
        sl_lvl = rp["entry_px"] * (1.0 - 0.08)
        now_sl_ms = now_pause_ms + MIN_MS
        res_sl = sess_r.on_ws_rows([
            ("candles_1m", {"pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": now_pause_ms, "open": 18.8, "high": 18.9, "low": sl_lvl * 0.98, "close": 19.0, "vol_usd": 2000.0, "n_trades": 10}),
        ], now_ms=now_sl_ms)
        assert res_sl["exited"] == 1 and res_sl["open"] == 0
        with transaction() as conn:
            ex_row = conn.execute("SELECT status, exit_kind FROM hl_spot_positions WHERE id = %s", (saved_pos_id,)).fetchone()
        assert ex_row["status"] == "closed" and ex_row["exit_kind"] == "stop_loss"
        _assert_session_conservation(sess_r)

        # 6. Unpause: PURR enters, HYPE is blocked by sl_cooldown_bars=6!
        rails.set_entries_paused(False, circuit_id=rails.HL_SPOT_CIRCUIT)
        sess_r._rails_blocked = False
        sess_r._rails_blocked_until_mono = 0.0
        now_en2_ms = now_pause_ms + HOUR_MS
        res_en2 = sess_r.on_ws_rows([
            ("l2", {"pair": "PURR/USDC", "bid": 0.84, "ask": 0.85, "mid": 0.845, "spread_bps": 40.0, "depth_usd": 5_000.0, "recv_ms": now_en2_ms}),
            ("candles_1m", {"pair": "PURR/USDC", "hl_coin": "@0", "ts_ms": t0_ms + 2 * HOUR_MS, "open": 0.89, "high": 0.89, "low": 0.83, "close": 0.84, "vol_usd": 15_000.0, "n_trades": 50, "exchange_confirmed": True}),
        ], now_ms=now_en2_ms)
        assert res_en2["entered"] == 1
        assert set(sess_r._open.keys()) == {"PURR/USDC"}
        purr_id = sess_r._open["PURR/USDC"]["id"]
        purr_hold_s = sess_r._open["PURR/USDC"]["hold_s"]

        # Reload snapshot #2 (bollinger_mr) -> preserves open PURR position & original rsi2_mr strategy
        s2_id, _, _ = _insert_mr_snapshot(brain_dir, strategy="bollinger_mr", stop_loss_frac=0.15, deployable=False, stamp="s2")
        snap_ids.append(s2_id)
        assert sess_r.maybe_reload(force=True) is True
        assert sess_r.snapshot_id == s2_id and sess_r.strategy == "bollinger_mr"
        assert sess_r._open["PURR/USDC"]["strategy"] == "rsi2_mr"
        assert sess_r._open["PURR/USDC"]["stop_loss_frac"] == 0.08
        assert sess_r._open["PURR/USDC"]["id"] == purr_id
        assert sess_r._open["PURR/USDC"]["hold_s"] == purr_hold_s

        # 7. Runtime + restart drawdown rebase honors rails.unhalt_drawdown on Circuit 7
        with transaction() as conn:
            conn.execute(
                "INSERT INTO hl_spot_equity (book, ts, equity_usd, cash_usd, positions_usd, peak_usd, drawdown, realized_usd, fee_usd, n_open) "
                "VALUES (%s, now() - interval '10 seconds', 5000.0, 5000.0, 0.0, 5000.0, 0.0, 0.0, 0.0, 0)",
                (mr_session.BOOK,),
            )
            conn.execute(
                "INSERT INTO book_state (book, halted, reason, peak, updated_at) "
                "VALUES (%s, true, 'test dd', 5000.0, now()) "
                "ON CONFLICT (book) DO UPDATE SET halted = true, reason = 'test dd', peak = 5000.0, updated_at = now()",
                (mr_session.BOOK,),
            )
        sess_r.peak_usd = 5000.0
        rails.unhalt_drawdown(rails.HL_SPOT_CIRCUIT)
        sess_r.flush_mark()
        assert sess_r.peak_usd < 1500.0
        sess_rebased = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)
        assert sess_rebased.peak_usd < 1500.0

        # 8. mr_target exit on PURR/USDC (close above SMA5 triggers rsi2_mr exit)
        now_tgt_ms = now_en2_ms + HOUR_MS
        res_tgt = sess_rebased.on_ws_rows([
            ("l2", {"pair": "PURR/USDC", "bid": 1.19, "ask": 1.21, "mid": 1.20, "spread_bps": 40.0, "depth_usd": 5_000.0, "recv_ms": now_tgt_ms}),
            ("candles_1m", {"pair": "PURR/USDC", "hl_coin": "@0", "ts_ms": t0_ms + 3 * HOUR_MS, "open": 0.85, "high": 1.22, "low": 0.85, "close": 1.20, "vol_usd": 15_000.0, "n_trades": 50, "exchange_confirmed": True}),
        ], now_ms=now_tgt_ms)
        assert res_tgt["exited"] == 1 and res_tgt["open"] == 0
        with transaction() as conn:
            tgt_row = conn.execute("SELECT exit_kind FROM hl_spot_positions WHERE id = %s", (purr_id,)).fetchone()
        assert tgt_row["exit_kind"] == "mr_target"
        _assert_session_conservation(sess_rebased)
    finally:
        _wipe_hl_spot_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_hl_spot_mr_session_fail_closed_l2_ttl_and_rehydrate_downtime_sl(db_conn, tmp_path, monkeypatch):
    """Dedicated regressions for fail-closed l2_depth==0, live spread cap, TTL=120s, and rehydrate_after_gap() SL."""
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    hist_dir = tmp_path / "hl_spot_history"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    _wipe_hl_spot_db(wipe_all_mr_snaps=True)

    t0_ms = BASE_TS_MS + 100 * HOUR_MS
    _write_session_warmup_parquet(hist_dir, end_ts_ms=t0_ms, n_bars=60)
    snap_ids: list[int] = []
    try:
        s1_id, _, _ = _insert_mr_snapshot(brain_dir, strategy="rsi2_mr", stop_loss_frac=0.08, deployable=False, stamp="fc1")
        snap_ids.append(s1_id)
        sess = mr_session.HlSpotMrSession(history_dir=hist_dir, capital_usd=1000.0)

        # Fail-closed when fresh L2 depth == 0
        t_zero = t0_ms + HOUR_MS + 3_500
        res_zd = sess.on_ws_rows([
            ("l2", {"pair": "HYPE/USDC", "bid": 18.85, "ask": 18.95, "mid": 18.90, "spread_bps": 20.0, "depth_usd": 0.0, "recv_ms": t_zero}),
            ("candles_1m", {"pair": "HYPE/USDC", "hl_coin": "@107", "ts_ms": t0_ms, "open": 21.8, "high": 21.8, "low": 18.8, "close": 18.9, "vol_usd": 15_000.0, "n_trades": 50, "exchange_confirmed": True}),
        ], now_ms=t_zero)
        assert res_zd["entered"] == 0 and "HYPE/USDC" not in sess._open

        # Fail-closed when fresh L2 spread_bps > HL_SPOT_MR_MAX_LIVE_SPREAD_BPS (100 bps)
        t_sp = t_zero + HOUR_MS
        res_sp = sess.on_ws_rows([
            ("l2", {"pair": "PURR/USDC", "bid": 0.85, "ask": 0.90, "mid": 0.875, "spread_bps": 150.0, "depth_usd": 10_000.0, "recv_ms": t_sp}),
            ("candles_1m", {"pair": "PURR/USDC", "hl_coin": "@0", "ts_ms": t0_ms + HOUR_MS, "open": 1.09, "high": 1.09, "low": 0.86, "close": 0.87, "vol_usd": 15_000.0, "n_trades": 50, "exchange_confirmed": True}),
        ], now_ms=t_sp)
        assert res_sp["entered"] == 0 and "PURR/USDC" not in sess._open

        # Pending entry older than PENDING_ENTRY_TTL_MS (120_000ms) is expired and never chased
        t_ttl = t_sp + HOUR_MS
        sess.pending_entries["PURR/USDC"] = {
            "pair": "PURR/USDC", "hl_coin": "@0", "sig_end_ms": t_ttl - 121_000,
            "close": 0.87, "atr14_pct": 0.02, "vol24_usd": 60_000.0, "med_vol1h_usd": 2_500.0,
            "trades24": 200, "dist": 0.15, "rt_est": 0.004, "target": 1.05, "edge_ratio": 30.0,
            "max_hold_bars": 16, "timeframe": "1h",
        }
        res_ttl = sess.on_ws_rows([
            ("l2", {"pair": "PURR/USDC", "bid": 0.86, "ask": 0.87, "mid": 0.865, "spread_bps": 30.0, "depth_usd": 10_000.0, "recv_ms": t_ttl}),
        ], now_ms=t_ttl)
        assert res_ttl["entered"] == 0 and "PURR/USDC" not in sess.pending_entries

        # Open a valid position, then simulate a gap where a new 1h parquet bar breaches SL
        t_ok = t_ttl + 5_000
        sess.pending_entries["PURR/USDC"] = {
            "pair": "PURR/USDC", "hl_coin": "@0", "sig_end_ms": t_ok - 1_000,
            "close": 0.87, "atr14_pct": 0.02, "vol24_usd": 60_000.0, "med_vol1h_usd": 2_500.0,
            "trades24": 200, "dist": 0.15, "rt_est": 0.004, "target": 1.05, "edge_ratio": 30.0,
            "max_hold_bars": 16, "timeframe": "1h",
        }
        res_ok = sess.on_ws_rows([
            ("l2", {"pair": "PURR/USDC", "bid": 0.86, "ask": 0.87, "mid": 0.865, "spread_bps": 30.0, "depth_usd": 5_000.0, "recv_ms": t_ok}),
        ], now_ms=t_ok)
        assert res_ok["entered"] == 1 and "PURR/USDC" in sess._open
        pid = sess._open["PURR/USDC"]["id"]
        # Append a UTC-hour-aligned post-entry gap bar to PURR/USDC 1h parquet with low <= 8% SL
        fp = hist_dir / "1h" / "PURR_USDC.parquet"
        old_df = pd.read_parquet(fp)
        gap_bar_ts = ((t_ok // HOUR_MS) + 1) * HOUR_MS
        gap_row = _make_bars_df("PURR/USDC", "@0", [gap_bar_ts], [0.86], [0.87], [0.70], [0.75], vol_usd=20_000.0, n_trades=80)
        pd.concat([old_df, gap_row[list(mr_1h.REQUIRED_BAR_COLS)]], ignore_index=True).to_parquet(fp, index=False)

        sess.rehydrate_after_gap()
        assert "PURR/USDC" in sess.pending_sl_exit
        res_dt = sess.on_ws_rows([], now_ms=gap_bar_ts + HOUR_MS)
        assert res_dt["exited"] == 1 and "PURR/USDC" not in sess._open
        with transaction() as conn:
            row = conn.execute("SELECT status, exit_kind FROM hl_spot_positions WHERE id = %s", (pid,)).fetchone()
        assert row["status"] == "closed" and row["exit_kind"] == "stop_loss"
    finally:
        _wipe_hl_spot_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


# ---------------------------------------------------------------- 11. Console APIs & Safety Circuit 7 [1B-H5]
def test_console_apis_and_safety_circuit_7(db_conn, console, tmp_path, monkeypatch):
    _patch_mr_defaults(monkeypatch)
    brain_dir = tmp_path / "brain"
    monkeypatch.setattr(config, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(mr_1h, "MR_DIR", brain_dir / "hl_spot_mr")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "HL_SPOT_WALLET_ADDRESS", "")
    monkeypatch.setattr(runtime, "sup", lambda: SimpleNamespace(alive=lambda _name: False))
    _wipe_hl_spot_db(wipe_all_mr_snaps=True)

    snap_ids: list[int] = []
    try:
        # Remote action allow-list strictly excludes HL Spot MR toggle & training
        assert "safety.hl_spot_mr" not in REMOTE_ALLOWED_ACTIONS
        assert "spot.train_hl_spot_mr" not in REMOTE_ALLOWED_ACTIONS

        # Validation: safety.hl_spot_mr requires boolean enabled
        assert console.act("safety.hl_spot_mr", {"enabled": "yes"}).status_code == 400

        # HTTP 409 while training wheels on (deployable=False)
        r_tw = console.act("safety.hl_spot_mr", {"enabled": True})
        assert r_tw.status_code == 409
        assert "training wheels" in r_tw.json()["error"].lower()

        # spot.{overview,trades,model} empty state (chain='hl')
        ov_empty = spot.overview({"chain": "hl"})
        assert ov_empty["enabled"] is True and ov_empty["mode"] == "collecting"
        assert ov_empty["open_positions"] == [] and ov_empty["stats"]["n"] == 0
        assert ov_empty["mr_status"]["waiting_for_model"] is True

        tr_empty = spot.trades({"chain": "hl"})
        assert tr_empty["enabled"] is True and tr_empty["rows"] == [] and tr_empty["summary"]["n"] == 0

        md_empty = spot.model({"chain": "hl"})
        assert md_empty["enabled"] is True and md_empty["mode"] == "collecting"
        assert md_empty["snapshot"] is None and md_empty["artifact_error"] is None

        # Insert deployable snapshot -> STILL refuses enabled=True with HTTP 409 while live executor is not wired! [1B-H5]
        dep_id, _, _ = _insert_mr_snapshot(brain_dir, strategy="rsi2_mr", stop_loss_frac=0.08, deployable=True, stamp="dep")
        snap_ids.append(dep_id)

        r_unwired = console.act("safety.hl_spot_mr", {"enabled": True})
        assert r_unwired.status_code == 409
        assert "not wired" in r_unwired.json()["error"].lower()

        # Persists metadata on Circuit 7 in rails_panel
        rp = safety.rails_panel({})
        c7 = next(c for c in rp["circuits"] if c["id"] == rails.HL_SPOT_CIRCUIT)
        assert c7["hl_spot_mr"]["enabled"] is False
        assert c7["hl_spot_mr"]["deployable"] is True
        assert c7["hl_spot_mr"]["training_wheels"] is False
        assert c7["hl_spot_mr"]["live_executor_wired"] is False
        assert c7["hl_spot_mr"]["snapshot_id"] == dep_id

        # If previously enabled in DB, toggle off (enabled=False) succeeds, and repeating returns 409
        with transaction() as conn:
            mr_1h.set_enabled(conn, True, source="legacy_test")
        r_off = console.act("safety.hl_spot_mr", {"enabled": False})
        assert r_off.status_code == 200 and r_off.json()["enabled"] is False
        assert console.act("safety.hl_spot_mr", {"enabled": False}).status_code == 409

        # Populate DB rows for spot.{overview,trades,model}
        now_dt = datetime.now(timezone.utc)
        with transaction() as conn:
            conn.execute(
                "INSERT INTO hl_spot_positions "
                "(book, pair, hl_coin, strategy, snapshot_id, status, opened_at, closed_at, "
                "entry_px, mark_px, exit_px, qty, notional_usd, entry_fee_usd, exit_fee_usd, "
                "realized_usd, net_ret, hold_s, exit_kind) VALUES "
                "('paper_hl_spot', 'HYPE/USDC', '@107', 'rsi2_mr', %s, 'open', %s, NULL, "
                "20.0, 21.0, NULL, 5.0, 100.0, 0.07, 0.0, NULL, NULL, NULL, NULL), "
                "('paper_hl_spot', 'PURR/USDC', '@0', 'rsi2_mr', %s, 'closed', %s, %s, "
                "1.0, 1.05, 1.05, 100.0, 100.0, 0.07, 0.0735, 4.8565, 0.048531, 7200.0, 'mr_target')",
                (dep_id, now_dt - timedelta(hours=1), dep_id, now_dt - timedelta(hours=4), now_dt - timedelta(hours=2)),
            )
            conn.execute(
                "INSERT INTO hl_spot_equity "
                "(book, ts, equity_usd, cash_usd, positions_usd, peak_usd, drawdown, realized_usd, fee_usd, n_open) "
                "VALUES ('paper_hl_spot', %s, 1009.7865, 904.7865, 105.0, 1009.7865, 0.0, 4.8565, 0.2135, 1)",
                (now_dt,),
            )

        ov_pop = spot.overview({"chain": "hl"})
        assert ov_pop["mode"] == "paper"
        assert len(ov_pop["open_positions"]) == 1 and ov_pop["open_positions"][0]["pair"] == "HYPE/USDC"
        assert ov_pop["stats"]["n"] == 1 and ov_pop["stats"]["wins"] == 1
        assert math.isclose(ov_pop["paper_book"]["wealth"], 1009.7865, abs_tol=1e-4)

        tr_pop = spot.trades({"chain": "hl", "book": "paper_hl_spot"})
        assert len(tr_pop["rows"]) == 1 and tr_pop["rows"][0]["pair"] == "PURR/USDC"
        assert tr_pop["rows"][0]["exit_kind"] == "mr_target" and tr_pop["summary"]["n"] == 1

        md_pop = spot.model({"chain": "hl"})
        assert md_pop["mode"] == "paper" and md_pop["snapshot"]["id"] == dep_id
        assert md_pop["snapshot"]["deployable"] is True and md_pop["artifact_error"] is None
        assert len(md_pop["candidates"]) == 1 and "rsi2_mr" in md_pop["per_strategy"]

        # spot.train_hl_spot_mr rejects invalid timeframes, top_n, and holdout_days with HTTP 400
        for bad_tf in ("", [], "5m", "1h,99m", 123, ["1h", 2]):
            assert console.act("spot.train_hl_spot_mr", {"timeframes": bad_tf}).status_code == 400, f"tf={bad_tf!r}"
        for bad_tn in (True, False, 4, 31, "12", 12.5):
            assert console.act("spot.train_hl_spot_mr", {"top_n": bad_tn}).status_code == 400, f"top_n={bad_tn!r}"
        for bad_hd in (True, False, 0, -5, 181, "45", 45.5):
            assert console.act("spot.train_hl_spot_mr", {"holdout_days": bad_hd}).status_code == 400, f"hd={bad_hd!r}"
    finally:
        _wipe_hl_spot_db(snapshot_ids=snap_ids, wipe_all_mr_snaps=True)


def test_r3_r4_regression_guards(tmp_path, monkeypatch):
    """Covers R3/R4 guards: DSR sr_star floor, 15m hydrate ValueError, _liq_for_locked bpd, cross-TF exits, and stream outage state machine."""
    import asyncio
    import threading
    import websockets
    from fly_trader.hl_spot import stream as hl_stream

    # 1. _dsr_for_n_eff clamps sr_star >= 0.0 for n_eff near 1.1 (no negative hurdle)
    rng = np.random.default_rng(7)
    zero_rets = rng.normal(0.0, 0.01, size=120)
    zero_rets = zero_rets - float(np.mean(zero_rets))
    dsr_zero = mr_1h._dsr_for_n_eff(zero_rets, 1.1)
    assert math.isclose(dsr_zero, 0.5, abs_tol=1e-12)
    assert mr_1h._dsr_for_n_eff(zero_rets - 0.001, 1.1) < 0.5

    # 2. HourlyBarState(timeframe="15m") refuses 1h-based hydrate methods even on empty input
    hb15 = mr_1h.HourlyBarState(timeframe="15m")
    dummy_df = pd.DataFrame({
        "ts_ms": np.array([1_700_000_000_000], dtype=np.int64),
        "open": [1.0], "high": [1.1], "low": [0.9], "close": [1.05],
        "vol_usd": [10_000.0], "n_trades": [10],
    })
    with pytest.raises(ValueError, match="15m"):
        hb15.hydrate_hourly_bars("HYPE/USDC", dummy_df, hl_coin="@107")
    with pytest.raises(ValueError, match="15m"):
        hb15.hydrate_all_hourly_bars({"HYPE/USDC": dummy_df})
    with pytest.raises(ValueError, match="15m"):
        hb15.hydrate_hourly_bars("HYPE/USDC", dummy_df.iloc[:0], hl_coin="@107")
    with pytest.raises(ValueError, match="15m"):
        hb15.hydrate_all_hourly_bars({})

    # 2b. MrStrategySpec.max_hold_hours scales properly by timeframe (including rebal strategies)
    assert mr_1h.STRAT_SPECS["rsi2_mr"].max_hold_hours("1h") == 16.0
    assert mr_1h.STRAT_SPECS["rsi2_mr"].max_hold_hours("4h") == 64.0
    assert mr_1h.STRAT_SPECS["rsi2_mr"].max_hold_hours("1d") == 384.0
    assert mr_1h.STRAT_SPECS["xs_momentum_top"].max_hold_hours("15m") == 24.0
    assert mr_1h.STRAT_SPECS["xs_momentum_top"].max_hold_hours("1h") == 96.0
    assert mr_1h.STRAT_SPECS["xs_momentum_top"].max_hold_hours("4h") == 96.0
    assert mr_1h.STRAT_SPECS["xs_momentum_top"].max_hold_hours("1d") == 288.0

    # 2c. simulate_portfolio entry normalizes en_atr_pct=None to NaN (1h-eq 0.015 fallback) without TypeError
    t_en = 1_700_006_400_000  # 2023-11-15T00:00:00Z
    t_ex = t_en + 86_400_000  # 2023-11-16T00:00:00Z
    bars_1d = pd.DataFrame({
        "ts_ms": np.array([t_en, t_ex], dtype=np.int64),
        "close": np.array([20.0, 21.0], dtype=np.float64),
    })
    p_res = mr_1h.simulate_portfolio(
        [{
            "pair": "HYPE/USDC", "en_ts_ms": t_en, "ex_ts_ms": t_ex,
            "entry_px": 20.0, "exit_px": 21.0, "en_atr_pct": None,
            "en_vol24": 5_000_000.0, "en_eff_vol1h": 200_000.0,
            "ex_vol24": 5_000_000.0, "ex_eff_vol1h": 200_000.0,
            "en_cost": 0.001, "ex_cost": 0.001, "bars_per_day": 1.0,
        }],
        {"HYPE/USDC": bars_1d},
        start_day="2023-11-15", end_day="2023-11-16", timeframe="1d",
    )
    assert p_res["n_trades"] == 1 and p_res["conservation_err"] < 1e-8

    # 2d. _backfill_gap_ok rejects partial backfills missing 1h or UBTC/USDC (when required)
    assert hl_stream._backfill_gap_ok({"status": "ok"}) is True
    assert hl_stream._backfill_gap_ok({"status": "error"}) is False
    assert hl_stream._backfill_gap_ok({
        "status": "partial",
        "detail": {"by_interval": {"1h": {"pairs_ok": 0}, "1m": {"pairs_ok": 3}}, "errors": []},
    }) is False
    assert hl_stream._backfill_gap_ok({
        "status": "partial",
        "detail": {
            "by_interval": {"1h": {"pairs_ok": 2}},
            "errors": [{"interval": "1h", "pair": hl_stream.UBTC_PAIR, "error": "429"}],
        },
    }, require_ubtc=True) is False
    assert hl_stream._backfill_gap_ok({
        "status": "partial",
        "detail": {
            "by_interval": {"1h": {"pairs_ok": 2}},
            "errors": [{"interval": "1h", "pair": hl_stream.UBTC_PAIR, "error": "429"}],
        },
    }, require_ubtc=False) is True

    # 3. _liq_for_locked preserves producer bars_per_day (distinct from session tf)
    sess = mr_session.HlSpotMrSession.__new__(mr_session.HlSpotMrSession)
    sess.tf_spec = mr_1h.TIMEFRAME_SPECS["1h"]
    sess._last_liq = {
        "HYPE/USDC": {"vol24_usd": 500_000.0, "med_vol1h_usd": 20_000.0, "atr14_pct": 0.04, "bars_per_day": 6.0},
    }
    v24, v1h, atr_out, bpd = sess._liq_for_locked("HYPE/USDC")
    assert v24 == 500_000.0 and v1h == 20_000.0 and atr_out == 0.04 and bpd == 6.0
    _, _, atr_miss, bpd_miss = sess._liq_for_locked("UNKNOWN/USDC")
    assert math.isnan(atr_miss) and bpd_miss == 24.0

    # 4. Cross-timeframe ev.exits ignored for positions opened on a different timeframe
    sess_x = mr_session.HlSpotMrSession.__new__(mr_session.HlSpotMrSession)
    sess_x.timeframe = "1h"
    sess_x.tf_spec = mr_1h.TIMEFRAME_SPECS["1h"]
    sess_x.hourly = mr_1h.HourlyBarState(timeframe="1h")
    sess_x._open = {
        "HYPE/USDC": {
            "id": 1, "pair": "HYPE/USDC", "hl_coin": "@107", "strategy": "rsi2_mr",
            "opened_at_ms": 1_700_000_000_000, "entry_px": 20.0, "mark_px": 20.0,
            "qty": 5.0, "notional_usd": 100.0, "entry_fee_usd": 0.07,
            "stop_loss_frac": 0.08, "detail": {"timeframe": "4h"},
        },
        "PURR/USDC": {
            "id": 2, "pair": "PURR/USDC", "hl_coin": "@0", "strategy": "rsi2_mr",
            "opened_at_ms": 1_700_000_000_000, "entry_px": 1.0, "mark_px": 1.0,
            "qty": 100.0, "notional_usd": 100.0, "entry_fee_usd": 0.07,
            "stop_loss_frac": 0.08, "detail": {"timeframe": "1h"},
        },
    }
    sess_x.pending_exits = {}
    sess_x.pending_entries = {}
    sess_x._last_liq = {}
    sess_x._warm_pairs = set()
    sess_x.strategy = "rsi2_mr"
    sess_x.spec = None
    for pair_name, coin_name, px in (("HYPE/USDC", "@107", 21.0), ("PURR/USDC", "@0", 1.05)):
        ev_exit = mr_1h.BarEvaluation(
            pair=pair_name, hl_coin=coin_name, sig_end_ms=1_700_000_400_000,
            close=px, atr14_pct=0.02, vol24_usd=500_000.0, med_vol1h_usd=20_000.0,
            trades24=500, rsi2=80.0, sma5=px * 0.99, sma10=px * 0.98,
            sma20=px * 0.97, std20=0.05, sma50=px * 0.95,
            ubtc_ret_4h=0.0, ubtc_ret_6h=0.0,
            entries={}, exits={"rsi2_mr": True},
        )
        sess_x._record_eval_locked(ev_exit)
    assert "HYPE/USDC" not in sess_x.pending_exits  # 4h position ignores 1h exit
    assert "PURR/USDC" in sess_x.pending_exits      # 1h position honors 1h exit

    # 5. stream._run_loop preserves last_disconnect_mono across failed connects and failed backfills
    # Use a local proxy module for hl_stream.time so asyncio's internal loop clock (stdlib time.monotonic) is untouched.
    import types
    fake_clock = [1000.0]
    fake_time = types.SimpleNamespace(
        monotonic=lambda: fake_clock[0],
        time=lambda: 1_700_000_000.0,
    )
    backfill_calls: list[float] = []
    rehydrate_calls: list[float] = []
    bf_statuses = ["error", "ok"]
    connect_attempt = [0]
    stop_ev = threading.Event()

    class _FakeWs:
        async def __aenter__(self):
            connect_attempt[0] += 1
            if connect_attempt[0] == 1:
                fake_clock[0] += 10.0  # first failure sets last_disconnect_mono = 1010.0
                raise OSError("boom 1")
            if connect_attempt[0] == 2:
                fake_clock[0] += 65.0  # cumulative outage = 65s+ (> 60s threshold)
                raise OSError("boom 2")
            if connect_attempt[0] == 3:
                fake_clock[0] += 5.0   # connect fails right after failed backfill
                raise OSError("boom 3 after failed backfill")
            return self

        async def __aexit__(self, *_a):
            return False

        async def send(self, _msg):
            return None

        async def recv(self):
            stop_ev.set()
            raise asyncio.TimeoutError

    def _fake_backfill(**kwargs):
        backfill_calls.append(fake_clock[0])
        if kwargs.get("persist_run"):
            return {"status": "ok"}  # startup catchup
        st = bf_statuses.pop(0) if bf_statuses else "ok"
        if st == "error":
            return {"status": "error", "error": "still offline"}
        return {"status": st}

    class _FakeMrSession:
        def open_coin_map(self):
            return {}

        def rehydrate_after_gap(self):
            rehydrate_calls.append(fake_clock[0])

        def on_ws_rows(self, _rows, *, exits_only: bool = False):
            return None

        def flush_mark(self):
            return None

    class _FakeRecorder:
        rows_recorded = 0
        rows_flushed = 0
        dropped_rows = 0
        flush_failures = 0
        files_written = 0

        def __init__(self, *a, **kw):
            pass

        def maybe_flush(self):
            return 0

        def flush(self):
            return 0

    def _fast_wait(timeout=None):
        if timeout:
            fake_clock[0] += min(float(timeout), 5.0)
        return stop_ev.is_set()

    stop_ev.wait = _fast_wait  # type: ignore[method-assign]
    monkeypatch.setattr(hl_stream, "time", fake_time)
    monkeypatch.setattr(hl_stream, "_sync_universe_blocking", lambda *_a, **_kw: {"@107": "HYPE/USDC"})
    monkeypatch.setattr(hl_stream, "_write_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(hl_stream, "_try_init_mr_session", lambda: _FakeMrSession())
    monkeypatch.setattr(hl_stream, "backfill_spot", _fake_backfill)
    monkeypatch.setattr(hl_stream, "SpotWsRecorder", _FakeRecorder)
    monkeypatch.setattr(websockets, "connect", lambda *_a, **_kw: _FakeWs())

    asyncio.run(hl_stream._run_loop(stop_ev))
    # 1 startup catchup + 2 reconnect backfills (first returned error, second returned ok)
    assert len(backfill_calls) == 3, f"expected 3 backfill calls, got {backfill_calls}"
    # Cumulative outage exceeded 60s before reconnect backfill fired
    assert backfill_calls[1] - backfill_calls[0] > hl_stream.DEFAULT_DISCONNECT_REHYDRATE_S
    # rehydrate_after_gap only runs once backfill returns ok
    assert len(rehydrate_calls) == 1, f"expected 1 rehydrate call, got {rehydrate_calls}"
    assert rehydrate_calls[0] == backfill_calls[2]
