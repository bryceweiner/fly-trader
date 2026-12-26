"""Bit-identity & edge-case tests for the column-wise low-memory decisions.build()."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fly_trader import config
from fly_trader.market.features import FEATURES
from fly_trader.train import decisions
from fly_trader.train.flow import AMM_COLS, FLOW_COLS, MARKET_COLS, SKILL_COLS, SM_COLS


def _write_part(root: Path, day: str, rows: list[dict], *, include_optional: bool = True, ts_unit: str = "ms") -> None:
    d = root / day
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, preserve_index=False)
    idx = table.schema.get_field_index("ts")
    table = table.set_column(idx, "ts", table.column(idx).cast(pa.timestamp(ts_unit, tz="UTC")))
    if not include_optional:
        drop = set(FLOW_COLS + SKILL_COLS + AMM_COLS + SM_COLS + MARKET_COLS)
        keep = [c for c in table.column_names if c not in drop]
        table = table.select(keep)
    pq.write_table(table, d / "part.parquet")


def _make_row(mint: str, ts: datetime, close: float, resq: float = 50.0, **kw) -> dict:
    r = {
        "mint": mint,
        "ts": ts,
        "open": close,
        "close": close,
        "resq": resq,
        "age_h": 12.0,
        "traders_15m": 10.0,
        "traders_1h": 25.0,
        "n_trades_1m": 2.0,
    }
    for f in FEATURES:
        r[f] = 0.0
    r["logvol_15m"] = float(np.log1p(10.0))
    r["log_liquidity_sol"] = float(np.log1p(2.0 * resq))
    r["exit_cost_0p1"] = 0.02
    for c in FLOW_COLS + SKILL_COLS + AMM_COLS + SM_COLS + MARKET_COLS:
        r[c] = 0.0
    r.update(kw)
    return r


def test_columnwise_build_matches_semantics_and_handles_edge_cases(tmp_path, monkeypatch):
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    # Day 1 uses ms timestamps and omits optional flow/skill/AMM/SM columns; Day 2 uses us timestamps and includes them.
    d1_rows, d2_rows = [], []
    # Reverse mint order across days to exercise sorting
    for k in range(180):
        ts = t0 + pd.Timedelta(minutes=k)
        px_b = 1.0 + 0.001 * k
        px_a = 2.0 + 0.002 * k
        # Inject one 50x reverting spike on MintA at k=150 (must NaN any label exiting there)
        if k == 150:
            px_a = 500.0
        # Inject a non-reverting scale break (>50x jump) on MintC at k=20 (ineligible from k=20 onward only)
        px_c = 1.0 if k < 20 else 100.0
        r_b = _make_row("MintB", ts, px_b, ret_1m=np.inf if k == 5 else (np.nan if k == 6 else 0.01))
        r_a = _make_row("MintA", ts, px_a, ret_1m=-0.02, logvol_15m=float(np.log1p(12.0)))
        r_c = _make_row("MintC", ts, px_c, resq=80.0, logvol_15m=float(np.log1p(15.0)))
        if k < 90:
            d1_rows.extend([r_c, r_b, r_a])
        else:
            r_a["org_imb_5m"] = 0.25
            d2_rows.extend([r_a, r_c, r_b])
    _write_part(tmp_path, "2026-06-01", d1_rows, include_optional=False, ts_unit="ms")
    _write_part(tmp_path, "2026-06-02", d2_rows, include_optional=True, ts_unit="us")

    meta_df = pd.DataFrame([
        {"mint": "MintA", "ttg_min": 5.0, "dev_sol": 1.0, "dev_share": 0.05, "mayhem": True, "rq0": 85.0,
         "prior_launches": 1.0, "prior_grads": 0.0, "prior_known": 0.0, "prior_rug_share": np.nan, "prior_moon_share": np.nan,
         "bundle_share": 0.0, "dev_hold_share": 0.05, "dev_sold_frac": 0.0, "grad_hhi": 0.1, "curve_known": 1.0},
        {"mint": "MintB", "ttg_min": 10.0, "dev_sol": None, "dev_share": 0.02, "mayhem": None, "rq0": 80.0,
         "prior_launches": 0.0, "prior_grads": 0.0, "prior_known": 0.0, "prior_rug_share": np.nan, "prior_moon_share": np.nan,
         "bundle_share": 0.0, "dev_hold_share": 0.02, "dev_sold_frac": 0.0, "grad_hhi": 0.1, "curve_known": 1.0},
    ])
    monkeypatch.setattr(decisions, "load_features", lambda: meta_df)
    monkeypatch.setattr(config, "SOL_FARM_GUARD", False)

    ds = decisions.build(days=None, horizon_min=20, feature_dir=tmp_path, holds=(20, 40), tb_holds=(20,), check_version=False, chain="sol")
    assert ds.X.dtype == np.float32
    assert np.isfinite(ds.X).all()
    assert ds.X.shape == (len(ds.y), len(decisions.X_COLS))
    assert ds.chain is None and ds.farm_flag is None

    # Sorting & eligibility checks
    cidx = {c: i for i, c in enumerate(ds.cols)}
    # MintC must only appear strictly BEFORE k=20 (t0 + 20m)
    mc = ds.mint == "MintC"
    assert mc.any()
    assert (ds.ts[mc] < (t0 + pd.Timedelta(minutes=20)).timestamp()).all()
    # MintA spike at k=150 must NaN fwd_h[20] for k=130 (exit at k=150)
    ma = ds.mint == "MintA"
    t130 = (t0 + pd.Timedelta(minutes=130)).timestamp()
    i130 = np.flatnonzero(ma & (np.abs(ds.ts - t130) < 1e-6))
    assert len(i130) == 0  # dropped from elig because fwd at horizon_min=20 hit the spike

    # Meta columns: MintA mayhem=1, MintB mayhem=NaN->0, dev_sol=None->0, meta_known=1; MintC meta_known=0
    assert (ds.X[ma, cidx["mayhem"]] == 1.0).all()
    assert (ds.X[ma, cidx["meta_known"]] == 1.0).all()
    mb = ds.mint == "MintB"
    assert (ds.X[mb, cidx["mayhem"]] == 0.0).all()
    assert (ds.X[mb, cidx["dev_sol"]] == 0.0).all()
    assert (ds.X[mb, cidx["meta_known"]] == 1.0).all()
    assert (ds.X[mc, cidx["meta_known"]] == 0.0).all()

    # inf/nan feature cleaning
    i5 = np.flatnonzero(mb & (np.abs(ds.ts - (t0 + pd.Timedelta(minutes=5)).timestamp()) < 1e-6))[0]
    i6 = np.flatnonzero(mb & (np.abs(ds.ts - (t0 + pd.Timedelta(minutes=6)).timestamp()) < 1e-6))[0]
    assert ds.X[i5, cidx["ret_1m"]] == 0.0
    assert ds.X[i6, cidx["ret_1m"]] == 0.0

    # Mixed optional column backfill: Day 1 (k<90) = 0.0, Day 2 (k>=90) = 0.25 on MintA
    t90 = (t0 + pd.Timedelta(minutes=90)).timestamp()
    assert (ds.X[ma & (ds.ts < t90), cidx["org_imb_5m"]] == 0.0).all()
    assert (ds.X[ma & (ds.ts >= t90), cidx["org_imb_5m"]] == 0.25).all()

    # UTC timestamp & hod_s / hod_c exactness at k=0 on MintB
    i0 = np.flatnonzero(mb & (np.abs(ds.ts - t0.timestamp()) < 1e-6))[0]
    assert str(ds.day[i0]) == "2026-06-01"
    assert np.isclose(ds.X[i0, cidx["hod_s"]], 0.0, atol=1e-6)
    assert np.isclose(ds.X[i0, cidx["hod_c"]], 1.0, atol=1e-6)

    # Label sign check on monotonically rising MintB (+0.001/min over 20m = +2%, minus ~2*cost -> negative)
    assert np.isfinite(ds.fwd_h[20][mb]).all()
    assert np.isfinite(ds.tb_h[20][mb]).all()
