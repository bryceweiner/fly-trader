"""Decision points shared by the selector models: one row per eligible minute of the mature universe.

Rows come from ``train/mature.py`` feature parts (pump.fun-origin PumpSwap tokens of any age, 1-minute candles
fed through the live feature engine) joined with ``corpus_meta`` creation-time and creator columns. Eligible =
pool ≥ ``MIN_RESQ_SOL``, 15-minute volume ≥ ``MIN_VOL_15M_SOL``, contamination-free series, and a full label horizon ahead.
Label: net forward return over ``horizon_min`` (fill at the signal minute's close; ``fwd_pess`` fills at the
next traded minute's open) after trading costs; ``y`` = return above ``label_thr``. Costs default to the paper
broker's model on both sides (``exit_cost_0p1``: the real fees — pool fee tier by market cap, Jupiter 10 bps, network
fee — + constant-product impact of a 0.1 SOL position; entry at the signal minute, exit at the exit minute) — the same costs the paper book pays. A flat
``fee`` round trip can be given instead (tests, sensitivity runs). ``random_trades`` is the no-skill baseline.
"""
from __future__ import annotations

import glob
import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .. import config
from ..market.features import FEATURE_VERSION, FEATURES
from .corpus_features import _epoch_s
from .corpus_meta import CURVE_COLS, FEATURE_COLS as META_COLS, load_features
from .flow import AMM_COLS, FLOW_COLS, MARKET_COLS, SKILL_COLS, SM_COLS
from .mature import part_current

TB_UP, TB_DN = 0.50, -0.30   # Phase 3 path-aware Triple-Barrier (+50% / -30%) thresholds (Lopez de Prado 2018)

EXTRA_COLS = ["traders_15m", "traders_1h", "n_trades_1m", "hod_s", "hod_c", "age_known", "meta_known"]
# Inputs that carry no information (feature ablation 2026-09-15: the 120-min walk-forward over 149 days at real costs,
# repeated with each group removed; removing these lowered neither the rank correlation with net returns nor the
# out-of-sample profit): five stream features the archive cannot reproduce and the eleven Jupiter stats (always 0 — no
# history before 2026-09-12), realized volatility (IC 0.1221 → 0.1240, +0.29 → +0.38 SOL/day without it) and the
# creator's launch history (0.1221 → 0.1218, +0.29 → +0.29). All removed together (37 of 62 inputs): IC 0.1191,
# +0.50 SOL/day, +3.0 % per trade (all inputs: +1.5 %).
DROPPED_COLS = frozenset(["logsigners_15m", "logsigners_1h", "hawkes", "log_since_last", "vpin_15m",
                          "organic_score", "log_holders", "log_liq_usd", "top_holders_pct", "dev_balance_pct", "is_sus", "is_verified",
                          "net_buyers_1h", "holder_change_1h", "price_change_24h", "token2022",
                          "rvol_5m", "rvol_15m", "rvol_1h", "rvol_3h",
                          "prior_launches", "prior_grads", "prior_moon_share"])
# Input groups of the strategy stack (2026-09-15), each kept only if the walk-forward objective says so (train/selector.py):
# rug — graduation-time curve facts, the creator's rug history and insider selling; flow — wallet flow and market volume;
# skill — buying by skilled wallets. LEGACY_COLS are the 37 inputs of the single-strategy selector.
GROUPS = {"rug": [*CURVE_COLS, "curve_known", "prior_rug_share", "prior_known", "insider_sell_share_1m", "log_insider_sell_15m"],
          "flow": ["top_sell_share_1m", "buyers_ret", "buyers_slope", "org_imb_5m", "org_imb_15m", "wash_share_15m", "log_org_vol_15m", *MARKET_COLS],
          "skill": list(SKILL_COLS),
          "amm": list(AMM_COLS),
          "smart_money": list(SM_COLS)}
_GROUPED = {c for g in GROUPS.values() for c in g}
LEGACY_COLS = [c for c in FEATURES + EXTRA_COLS + META_COLS if c not in DROPPED_COLS and c not in _GROUPED]
# One model family for both memecoin chains (branch rh-memecoins, 2026-09-28): these inputs tell the rows apart — the
# chain, and on Robinhood Chain the class of the pool's quote asset (ETH is all zeros). Appended after the 64 Solana
# inputs, so every Solana value is unchanged (tests/test_solana_identity.py). Unit-bearing RH inputs are converted into
# SOL-equivalent units once (``normalize_chain_units``) so shared scalers, GBM splits, triggers and FlyNet see one scale.
CHAIN_COLS = ["chain_rh", "qc_stable", "qc_btc", "qc_stock"]
X_COLS = LEGACY_COLS + [c for g in GROUPS.values() for c in g] + CHAIN_COLS
UNIT_LOG_COLS = ("logvol_1m", "logvol_5m", "logvol_15m", "logvol_1h", "log_liquidity_sol",
                 "log_insider_sell_15m", "log_org_vol_15m", "mkt_vol_1h")
UNIT_LIN_COLS = ("dev_sol", "rq0")


def normalize_chain_units(X: np.ndarray, cols: list[str], eth_per_sol: float | None = None, *,
                          chain: str | None = None, k: float | None = None) -> np.ndarray:
    """Convert unit-bearing inputs on non-Solana chains from native units to SOL-equivalent units (dividing by ``k``).
    Solana rows are untouched (bit-identical). When ``chain``/``k`` is given (e.g. ``chain='ely'``), normalizes all rows
    by ``k`` without needing a new column in ``X_COLS``; otherwise falls back to the legacy ``chain_rh > 0.5`` mask."""
    arr = np.asarray(X, dtype=np.float32)
    one_d = arr.ndim == 1
    out = np.array(arr[None] if one_d else arr, dtype=np.float32, copy=True)
    if chain is not None and chain != "sol":
        from .. import markets
        mask = np.ones(len(out), dtype=bool)
        kv = float(k if k is not None else (eth_per_sol if eth_per_sol is not None else markets.for_chain(chain).k()))
    else:
        if "chain_rh" not in cols:
            return arr
        mask = out[:, cols.index("chain_rh")] > 0.5
        kv = float(config.RH_ETH_PER_SOL if eth_per_sol is None else eth_per_sol)
    if not mask.any() or kv <= 0:
        return out[0] if one_d else out
    cidx = {c: i for i, c in enumerate(cols)}
    f32_max = 1e18
    for name in UNIT_LOG_COLS:
        if name in cidx:
            j = cidx[name]
            v = np.clip(np.nan_to_num(out[mask, j].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 80.0)
            out[mask, j] = np.log1p(np.expm1(v) / kv).astype(np.float32)
    for name in UNIT_LIN_COLS:
        if name in cidx:
            j = cidx[name]
            v = np.nan_to_num(out[mask, j].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) / kv
            out[mask, j] = np.clip(v, -f32_max, f32_max).astype(np.float32)
    if "vol_divergence" in cidx and "logvol_5m" in cidx and "logvol_1h" in cidx:
        v5 = np.expm1(np.clip(out[mask, cidx["logvol_5m"]].astype(np.float64), 0.0, 80.0))
        v1h = np.expm1(np.clip(out[mask, cidx["logvol_1h"]].astype(np.float64), 0.0, 80.0))
        out[mask, cidx["vol_divergence"]] = (np.log1p(v5 / 5.0) - np.log1p(v1h / 60.0)).astype(np.float32)
    return out[0] if one_d else out
# Hold and gates fitted to the market at real costs (2026-09-15 sweep over 149 days: holds 10–240 min × age × pool ×
# 15-min volume × buy line, walk-forward): a 120-minute hold with pools ≥ 10 SOL and ≥ 5 SOL traded in 15 minutes (and
# tokens ≥ 6 h past graduation, train/selector.MIN_AGE_H) made money in every month and on 46–49 of 64 days in each
# half; the old 30 min / 20 SOL / 24 h lost money May–July.
HOLD_MIN = 120
MIN_RESQ_SOL, MIN_VOL_15M_SOL = 10.0, 5.0


def day_ords(ds) -> np.ndarray:
    """The rows' days as proleptic ordinals (int32), computed once per set: comparing tens of millions of date objects
    (``np.isin`` sorts them) cost minutes per walk-forward block on the Kalshi corpus."""
    o = getattr(ds, "_day_ord", None)
    if o is None or len(o) != len(ds.day):
        uniq = {}
        o = np.fromiter((uniq.setdefault(d, d.toordinal()) for d in ds.day), dtype=np.int32, count=len(ds.day))
        ds._day_ord = o
    return o


@dataclass
class DecisionSet:
    X: np.ndarray          # [N, F] float32, raw (not standardized)
    y: np.ndarray          # [N] int8
    fwd: np.ndarray        # [N] float32 net forward return, close fill
    fwd_pess: np.ndarray   # [N] float32 net forward return, next-open fill
    day: np.ndarray        # [N] datetime.date
    ts: np.ndarray         # [N] float64 epoch seconds
    mint: np.ndarray       # [N] str
    cols: list[str]
    horizon_s: float
    fwd_h: dict = field(default_factory=dict)    # hold (min) → [N] float32 net return (next-open fill) over that hold; NaN past the data
    tb_h: dict = field(default_factory=dict)     # hold (min) → [N] float32 Triple-Barrier (+50%/-30%) net return over that hold (training target)
    chain: np.ndarray | None = None               # [N] 'sol' | 'rh' | 'ely' (None: every row Solana)
    fee_rate: np.ndarray | None = None            # [N] float32 causal one-way pool/hook fee (for ELY_MAX_FEE_RATE buy gate)
    farm_flag: np.ndarray | None = None           # [N] bool causal Solana farm flag (populated when SOL_FARM_GUARD=1)

    def chains(self) -> np.ndarray:
        return self.chain if self.chain is not None else np.full(len(self.y), "sol", dtype=object)

    @property
    def days(self) -> list[date]:
        return [date.fromordinal(int(o)) for o in np.unique(day_ords(self))]

    def subset(self, mask: np.ndarray) -> "DecisionSet":
        """The rows of ``mask`` (e.g. the days before a bootstrap), labels for every hold included."""
        m = np.asarray(mask, dtype=bool)
        sub = DecisionSet(X=self.X[m], y=self.y[m], fwd=self.fwd[m], fwd_pess=self.fwd_pess[m], day=self.day[m], ts=self.ts[m], mint=self.mint[m],
                          cols=list(self.cols), horizon_s=self.horizon_s, fwd_h={h: v[m] for h, v in self.fwd_h.items()},
                          tb_h={h: v[m] for h, v in self.tb_h.items()},
                          chain=None if self.chain is None else self.chain[m],
                          fee_rate=None if self.fee_rate is None else self.fee_rate[m],
                          farm_flag=None if self.farm_flag is None else self.farm_flag[m])
        # Preserve dataset-level metadata (e.g. Kalshi's significance gate, row cap, feature version, rolling window, PF bar) across subsets.
        for attr in ("gate", "train_max_rows", "data_version", "train_window_days", "pf_min"):
            if hasattr(self, attr):
                setattr(sub, attr, getattr(self, attr))
        return sub

    def mask_days(self, lo: date | None = None, hi: date | None = None) -> np.ndarray:
        m = np.ones(len(self.y), bool)
        if lo is not None:
            m &= self.day >= lo
        if hi is not None:
            m &= self.day <= hi
        return m


def _label_exit_cost(df) -> np.ndarray:
    """One side's real cost per row, at the size the book trades (market/exit_cost.cost_at_size)."""
    from ..market.exit_cost import _ely_hop_fee, cost_at_size
    ec = cost_at_size(df["exit_cost_0p1"].to_numpy(dtype=float), df["resq"].to_numpy(dtype=float))
    if "_chain" not in df:
        return ec
    if (df["_chain"] == "rh").any():
        from ..markets import RH
        rh = (df["_chain"] == "rh").to_numpy()
        ec = np.asarray(ec, dtype=float).copy()
        if "quote_class" in df:
            qc = df["quote_class"].to_numpy()[rh]
            mh = np.array([q is not None and not (isinstance(q, float) and np.isnan(q)) and q != "eth" for q in qc], dtype=bool)
        else:
            mh = False
        ec[rh] = cost_at_size(df["exit_cost_0p1"].to_numpy(dtype=float)[rh], df["resq"].to_numpy(dtype=float)[rh], market=RH, multihop=mh)
    if (df["_chain"] == "ely").any():
        from ..markets import ELY
        ely = (df["_chain"] == "ely").to_numpy()
        ec = np.asarray(ec, dtype=float).copy()
        if "quote_class" in df:
            qc = df["quote_class"].to_numpy()[ely]
            mh = np.array([q is not None and not (isinstance(q, float) and np.isnan(q)) and q != "hype" for q in qc], dtype=bool)
            hf = np.array([_ely_hop_fee(None if (q is None or (isinstance(q, float) and np.isnan(q))) else str(q)) for q in qc], dtype=float)
        else:
            mh = False; hf = None
        ec[ely] = cost_at_size(df["exit_cost_0p1"].to_numpy(dtype=float)[ely], df["resq"].to_numpy(dtype=float)[ely], market=ELY, multihop=mh, hop_fee=hf)
    return ec


def _roots(feature_dir, chain: str | None = None) -> list[tuple]:
    """(feature part root, chain, part_current) per market."""
    if chain is not None:
        if chain == "sol":
            root = feature_dir if feature_dir is not None else (config.CORPUS_DIR / "features_mature")
            return [(root, "sol", part_current)]
        if chain == "rh":
            from ..rh import corpus as rh_corpus
            root = feature_dir if feature_dir is not None else rh_corpus.FEAT_DIR
            return [(root, "rh", rh_corpus.part_current)]
        if chain == "ely":
            from .. import ely
            root = feature_dir if feature_dir is not None else ely.feat_dir()
            return [(root, "ely", ely.part_current)]
        raise ValueError(f"unknown chain {chain!r}; register its corpus root in train/decisions._roots")
    if feature_dir is not None:
        return [(feature_dir, "sol", part_current)]
    out = [(config.CORPUS_DIR / "features_mature", "sol", part_current)]
    if config.RH_ENABLED:
        from ..rh import corpus as rh_corpus
        if any(rh_corpus.FEAT_DIR.glob("*/part.parquet")):
            out.append((rh_corpus.FEAT_DIR, "rh", rh_corpus.part_current))
    if config.ELY_ENABLED:
        from .. import ely
        if any(ely.feat_dir().glob("*/part.parquet")):
            out.append((ely.feat_dir(), "ely", ely.part_current))
    return out


def build(days: int | None = 45, horizon_min: int = HOLD_MIN, fee: float | None = None, label_thr: float = 0.03, feature_dir=None, holds=None,
          last_day=None, check_version: bool = True, tb_holds=None, chain: str | None = None) -> DecisionSet:
    """``holds``: extra holds (minutes) whose labels are computed in the same pass (``DecisionSet.fwd_h``). ``tb_holds``:
    holds (minutes) whose path-aware Triple-Barrier (+50%/-30%) training labels are computed (``DecisionSet.tb_h``).
    ``last_day`` (a date or 'YYYY-MM-DD'): the corpus ends there, as if no later day had been built. ``check_version``:
    False lets offline backtests read older-version corpus parts without mutating them. ``chain``: restrict build to a
    single chain ('sol', 'rh', ...); all production training must pass ``chain`` explicitly."""
    need = ["mint", "ts", "open", "close", "resq", "age_h", "traders_15m", "traders_1h", "n_trades_1m"] + FEATURES + FLOW_COLS + SKILL_COLS + AMM_COLS + SM_COLS + MARKET_COLS
    optional = set(FLOW_COLS + SKILL_COLS + AMM_COLS + SM_COLS + MARKET_COLS)      # parts that predate newer flow/AMM/SM columns read as 0
    roots = _roots(feature_dir) if chain is None else _roots(feature_dir, chain=chain); per_root = []
    for root, c_name, current in roots:
        files = sorted(glob.glob(str(root / "*" / "part.parquet")))
        per_root.append((files, c_name, current))
    if last_day is not None:
        cut = str(last_day)
        per_root = [([f for f in files if f.split("/")[-2] <= cut], c, cur) for files, c, cur in per_root]
    if days:                                                  # the last ``days`` calendar days (+1 of warm-up) of the newest corpus
        last = max((f.split("/")[-2] for files, _, _ in per_root for f in files), default=None)
        if last is not None:
            lo = (date.fromisoformat(last) - pd.Timedelta(days=days)).isoformat()
            per_root = [([f for f in files if f.split("/")[-2] >= lo], c, cur) for files, c, cur in per_root]
    if not any(files for files, _, _ in per_root):
        raise RuntimeError(f"no mature feature parts for chain={chain!r}; run build-mature")
    chunks: dict[str, list] = {}
    all_cols: list[str] = []
    for files, c_name, current in per_root:
        if check_version:
            stale = [f for f in files if not current(f)]
            if stale:
                raise RuntimeError(f"{len(stale)} feature part(s) were built with another feature or aggregation version (e.g. {stale[0]}); run build-mature")
        for f in files:
            names = set(pq.read_schema(f).names)
            present = [c for c in need if c not in optional or c in names]
            tbl = pq.read_table(f, columns=present)
            nf = tbl.num_rows
            for c in present:
                if c not in chunks:
                    chunks[c] = []
                    all_cols.append(c)
                if c == "ts":
                    col_arr = tbl.column(c).cast(pa.timestamp("ns", tz="UTC")).to_numpy(zero_copy_only=False)
                else:
                    col_arr = tbl.column(c).to_numpy(zero_copy_only=False)
                    if c != "mint" and col_arr.dtype == np.float64 and c not in ("open", "close", "resq", "exit_cost_0p1"):
                        col_arr = col_arr.astype(np.float32, copy=False)
                chunks[c].append(col_arr)
            if "_chain" not in chunks:
                chunks["_chain"] = []
                all_cols.append("_chain")
            chunks["_chain"].append(np.full(nf, c_name, dtype=object))
            for c in optional:
                if c not in names:
                    if c not in chunks:
                        chunks[c] = []
                        all_cols.append(c)
                    chunks[c].append(np.zeros(nf, dtype=np.float32))
            del tbl
    # Concatenate column-by-column (one temp array at a time, never a full DataFrame copy)
    cols_data: dict[str, np.ndarray] = {}
    for c in all_cols:
        parts = chunks.pop(c)
        if c == "ts":
            cols_data[c] = pd.DatetimeIndex(np.concatenate(parts), tz="UTC") if len(parts) > 1 else pd.DatetimeIndex(parts[0], tz="UTC")
        else:
            # Handle rare mixed arrow string/object or bool/float chunks cleanly
            first_dt = parts[0].dtype
            if c == "mint" or c == "_chain":
                cols_data[c] = np.concatenate([np.asarray(p, dtype=object) for p in parts])
            elif all(p.dtype == first_dt for p in parts):
                cols_data[c] = np.concatenate(parts)
            else:
                cols_data[c] = np.concatenate([np.asarray(p, dtype=np.float32) for p in parts])
        del parts
    del chunks
    n_all = len(cols_data["mint"])
    # Backfill any optional column absent from every file
    for c in optional:
        if c not in cols_data:
            cols_data[c] = np.zeros(n_all, dtype=np.float32)
    # Sort column-by-column via int32 mint codes + epoch ts (eliminates the ~28 GB sort_values DataFrame duplicate)
    ts_s_raw = _epoch_s(pd.Series(cols_data["ts"]))
    mint_codes, _ = pd.factorize(cols_data["mint"], sort=True)
    if (mint_codes < 0).any():
        mint_codes = np.where(mint_codes < 0, n_all, mint_codes)
    if n_all > 1:
        order = np.lexsort((np.arange(n_all, dtype=np.int32), ts_s_raw, mint_codes))
        del ts_s_raw, mint_codes
        for c in list(cols_data.keys()):
            arr = cols_data.pop(c)
            cols_data[c] = arr[order]
            del arr
        del order
    else:
        del ts_s_raw, mint_codes
    c_arr_all = cols_data["_chain"]
    kk = np.where(c_arr_all == "rh", config.RH_ETH_PER_SOL, np.where(c_arr_all == "ely", config.ELY_HYPE_PER_SOL, 1.0))
    mints = cols_data["mint"]
    starts = np.r_[0, np.flatnonzero(mints[1:] != mints[:-1]) + 1, n_all] if n_all else np.array([0], dtype=np.int64)
    # a mint whose series breaks scale (secondary pool in another quote, impossible reserve) is ineligible FROM THAT MINUTE ON —
    # never before it, so no decision row is judged with the token's future (rows before a dump keep their labels)
    cl = np.asarray(cols_data["close"], dtype=np.float64)
    op = np.asarray(cols_data["open"], dtype=np.float64)
    resq_all = np.asarray(cols_data["resq"], dtype=np.float64)
    prev_cl = np.empty_like(cl)
    if n_all:
        prev_cl[1:] = cl[:-1]
        prev_cl[starts[:-1]] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = cl / prev_cl
    off = (jump > 50) | (jump < 1 / 50) | (resq_all > 1e5 * kk)
    del prev_cl, jump
    broken = np.zeros(n_all, dtype=bool)
    for s, e in zip(starts[:-1], starts[1:]):
        broken[s:e] = np.maximum.accumulate(off[s:e])
    del off
    # Look up meta ONLY on unique mints (~200k rows) and np.repeat across sorted runs (eliminates ~28 GB merge copy)
    meta = load_features()
    if (c_arr_all == "rh").any():
        from ..rh.meta import load_features as rh_features
        rmeta = rh_features()
        with_q = rmeta.merge(_rh_quote_classes(), on="mint", how="left") if len(rmeta) else rmeta
        meta = pd.concat([meta, with_q], ignore_index=True)
    if (c_arr_all == "ely").any():
        from .. import ely
        emeta = ely.load_meta_features()
        with_q = emeta.merge(_ely_quote_classes(), on="mint", how="left") if len(emeta) else emeta
        meta = pd.concat([meta, with_q], ignore_index=True)
    if len(meta):
        meta = meta.drop_duplicates("mint", keep="last")
    counts = np.diff(starts)
    uniq_mints = mints[starts[:-1]] if n_all else np.array([], dtype=object)
    meta_aligned = pd.DataFrame({"mint": uniq_mints}).merge(meta, on="mint", how="left")
    for mc in meta_aligned.columns:
        if mc == "mint":
            continue
        cols_data[mc] = np.repeat(meta_aligned[mc].to_numpy(), counts)
    cols_data["meta_known"] = pd.notna(cols_data["ttg_min"]).astype(np.float32) if "ttg_min" in cols_data else np.zeros(n_all, dtype=np.float32)
    del meta, meta_aligned, uniq_mints, counts
    H = horizon_min * 60.0
    ts_idx = cols_data["ts"]
    ts_series = pd.Series(ts_idx)
    ts = _epoch_s(ts_series)
    fwd = np.full(n_all, np.nan); fwdp = np.full(n_all, np.nan)
    hold_list = sorted({int(h) for h in (holds or [])} | {int(h) for h in (tb_holds or [])})
    tb_list = sorted({int(h) for h in (tb_holds or [])})
    fh = {h: np.full(n_all, np.nan) for h in hold_list}
    tb_end = {h: np.zeros(n_all, dtype=np.int64) for h in tb_list}
    entry_all = np.empty(n_all, dtype=np.float64) if tb_list else None
    spike_all = np.zeros(n_all, dtype=bool) if tb_list else None
    if fee is None:
        ec_df = {"exit_cost_0p1": pd.Series(cols_data["exit_cost_0p1"]), "resq": pd.Series(resq_all), "_chain": pd.Series(c_arr_all)}
        if "quote_class" in cols_data:
            ec_df["quote_class"] = pd.Series(cols_data["quote_class"])
        ec = _label_exit_cost(ec_df)
        del ec_df
    else:
        ec = None                 # one-side cost fraction per minute, at the size the book trades
    for s, e in zip(starts[:-1], starts[1:]):
        t = ts[s:e]; j = np.searchsorted(t, t + H, side="right") - 1 + s
        exit_px = cl[j]
        keep = (1 - ec[s:e]) * (1 - ec[j]) if fee is None else 1 - fee
        fwd[s:e] = exit_px / cl[s:e] * keep - 1
        c = cl[s:e]                                  # an exit on a one-minute print 50x off that reverts the next minute is a data artifact
        if e - s > 2:
            r_prev = np.r_[1.0, c[1:] / c[:-1]]; r_next = np.r_[c[1:] / c[:-1], 1.0]
            spike = ((r_prev > 50) & (r_next < 1 / 50)) | ((r_prev < 1 / 50) & (r_next > 50))
            fwd[s:e][spike[j - s]] = np.nan
            if spike_all is not None:
                spike_all[s:e] = spike
        entry = cl[s:e].copy()                      # pessimistic entry: the next traded minute's open when it is within 2 minutes
        if e - s > 1:
            nxt_ok = np.r_[np.diff(t) <= 120.0, False]
            idx = np.flatnonzero(nxt_ok); entry[idx] = op[s + idx + 1]
        if entry_all is not None:
            entry_all[s:e] = entry
        fwdp[s:e] = exit_px / entry * keep - 1
        for hm in hold_list:                         # the same label for another hold: exit at the last close at or before t + hold
            jh = np.searchsorted(t, t + hm * 60.0, side="right") - 1 + s
            if hm in tb_end:
                tb_end[hm][s:e] = jh
            kh = (1 - ec[s:e]) * (1 - ec[jh]) if fee is None else 1 - fee
            v = cl[jh] / entry * kh - 1
            if e - s > 2:
                v[spike[jh - s]] = np.nan
            fh[hm][s:e] = v
    tbh: dict[int, np.ndarray] = {}
    if tb_list:
        # Vectorized causal Triple-Barrier (+50%/-30% on net exit proceeds): at most max(hm) numpy slices across the whole corpus
        val = cl * (1.0 - ec) if fee is None else cl * (1.0 - fee)
        eff_e = (entry_all / np.maximum(1.0 - ec, 1e-6)) if fee is None else entry_all
        up_mult, dn_mult = 1.0 + TB_UP, 1.0 + TB_DN
        for hm in tb_list:
            tb = fh[hm].copy(); jend = tb_end[hm]
            active = np.flatnonzero((jend > np.arange(n_all)) & np.isfinite(tb) & (eff_e > 0))
            max_k = int((jend[active] - active).max()) if len(active) else 0
            for k in range(1, max_k + 1):
                if not len(active):
                    break
                j = active + k
                in_win = j <= jend[active]
                active = active[in_win]; j = j[in_win]
                if not len(active):
                    break
                ok_j = ~spike_all[j]
                if not ok_j.any():
                    continue
                ratio = np.where(ok_j, val[j] / eff_e[active], 1.0)
                hit = ok_j & ((ratio >= up_mult) | (ratio <= dn_mult))
                if hit.any():
                    tb[active[hit]] = ratio[hit] - 1.0
                    active = active[~hit]
            tbh[hm] = tb
        del val, eff_e, entry_all, spike_all, tb_end
    hod = ts_idx.hour.to_numpy(dtype=np.float64) + ts_idx.minute.to_numpy(dtype=np.float64) / 60.0
    cols_data["hod_s"] = np.sin(2 * np.pi * hod / 24)
    cols_data["hod_c"] = np.cos(2 * np.pi * hod / 24)
    del hod
    cols_data["age_known"] = pd.notna(cols_data["age_h"]).astype(np.float32)
    cols_data["mayhem"] = pd.to_numeric(pd.Series(cols_data["mayhem"]), errors="coerce").to_numpy(dtype=np.float64) if "mayhem" in cols_data else np.zeros(n_all, dtype=np.float64)
    last_ts = ts_idx.max()
    cols_data["chain_rh"] = (c_arr_all == "rh").astype(np.float32)
    qc = cols_data.get("quote_class")
    for c, cls in (("qc_stable", "stable"), ("qc_btc", "btc"), ("qc_stock", "stock")):
        cols_data[c] = (qc == cls).astype(np.float32) if qc is not None else np.zeros(n_all, dtype=np.float32)
    vol_line = np.where(kk == 1.0, math.log1p(MIN_VOL_15M_SOL), np.log1p(MIN_VOL_15M_SOL * kk))      # Solana: exactly today's threshold
    elig = (np.isfinite(resq_all) & (resq_all >= MIN_RESQ_SOL * kk) & (np.asarray(cols_data["logvol_15m"], dtype=np.float64) >= vol_line)
            & np.isfinite(fwd) & np.asarray(ts_idx < last_ts - pd.Timedelta(minutes=horizon_min + 5), dtype=bool)) & ~broken
    del broken, vol_line, kk
    for hm in hold_list:                             # no label where that hold runs past the data
        past = np.asarray(ts_idx >= last_ts - pd.Timedelta(minutes=hm + 5), dtype=bool)
        fh[hm][past] = np.nan
        if hm in tbh:
            tbh[hm][past] = np.nan
    chain_arr = c_arr_all[elig]; fwd = fwd[elig]; fwdp = fwdp[elig]; ts = ts[elig]
    ts_elig = ts_idx[elig]
    mints_elig = mints[elig]
    resq_elig = resq_all[elig]
    age_elig = np.asarray(cols_data["age_h"], dtype=np.float64)[elig] if "age_h" in cols_data else np.full(int(elig.sum()), np.nan)
    ec01_elig = np.asarray(cols_data["exit_cost_0p1"], dtype=np.float64)[elig] if (chain_arr == "ely").any() else None
    # Build X column-by-column directly into float32 (eliminates the ~36–108 GB float64 DataFrame copy on 50M rows)
    fmax = 1e18        # safely finite even when RobustScaler divides by scale = 1e-12 in float32
    n_elig = int(elig.sum())
    X = np.empty((n_elig, len(X_COLS)), dtype=np.float32)
    for j, col_name in enumerate(X_COLS):
        raw_c = cols_data.get(col_name)
        if raw_c is None:
            X[:, j] = 0.0
            continue
        raw_sel = raw_c[elig]
        v = (pd.to_numeric(pd.Series(raw_sel), errors="coerce").to_numpy(dtype=np.float64)
             if raw_sel.dtype == object else np.asarray(raw_sel, dtype=np.float64))
        v = np.where(np.isfinite(v), v, 0.0)
        X[:, j] = np.clip(v, -fmax, fmax).astype(np.float32)
    del cols_data, cl, op, resq_all, ec, ts_idx, ts_series, mints, c_arr_all
    if (chain_arr == "rh").any():
        X = normalize_chain_units(X, X_COLS)
    fee_rate_arr = None
    if (chain_arr == "ely").any():
        ely_m = chain_arr == "ely"
        X[ely_m] = normalize_chain_units(X[ely_m], X_COLS, chain="ely")
        # Recover exact causal one-way pool/hook fee from exit_cost_0p1 minus 0.1*k impact & gas (for ELY_MAX_FEE_RATE gate)
        ref_e = 0.1 * config.ELY_HYPE_PER_SOL
        ec01_e = np.clip(ec01_elig, 0.0, 1.0)
        imp01_e = np.where(np.isfinite(resq_elig) & (resq_elig > 0), ref_e / (ref_e + resq_elig), 1.0)
        fee_rate_arr = np.clip(ec01_e - imp01_e - config.ELY_TX_FEE_HYPE / ref_e, 0.0, 1.0).astype(np.float32)
    farm_flag_arr = None
    if config.SOL_FARM_GUARD and (chain_arr == "sol").any():
        from .flow import mature_farm_flags_for_rows
        df_farm = pd.DataFrame({"mint": mints_elig, "ts": pd.Series(ts_elig), "resq": resq_elig, "age_h": age_elig})
        farm_flag_arr = mature_farm_flags_for_rows(df_farm, chain_arr, config.CORPUS_DIR / "mature")
        del df_farm
    return DecisionSet(X=X, y=(fwd > label_thr).astype(np.int8), fwd=fwd.astype(np.float32), fwd_pess=fwdp.astype(np.float32),
                       day=ts_elig.date, ts=ts, mint=mints_elig, cols=list(X_COLS), horizon_s=H,
                       fwd_h={hm: fh[hm][elig].astype(np.float32) for hm in hold_list},
                       tb_h={hm: tbh[hm][elig].astype(np.float32) for hm in tb_list},
                       chain=None if (chain_arr == "sol").all() else chain_arr.astype(object),
                       fee_rate=fee_rate_arr, farm_flag=farm_flag_arr)


def _rh_quote_classes() -> pd.DataFrame:
    from ..db.connection import transaction
    with transaction() as conn:
        rows = conn.execute("SELECT mint, quote_class FROM rh_meta").fetchall()
    return pd.DataFrame(rows, columns=["mint", "quote_class"]) if rows else pd.DataFrame(columns=["mint", "quote_class"])


def _ely_quote_classes() -> pd.DataFrame:
    from ..db.connection import transaction
    with transaction() as conn:
        rows = conn.execute("SELECT mint, quote_class FROM ely_meta").fetchall()
    return pd.DataFrame(rows, columns=["mint", "quote_class"]) if rows else pd.DataFrame(columns=["mint", "quote_class"])


def taken_idx(ts: np.ndarray, mint: np.ndarray, horizon_s: float, idx: np.ndarray) -> np.ndarray:
    """Of the candidate row indices ``idx``, the ones a picker takes: one position per token, re-entry only once the hold
    has passed (the rule of ``trades_from_picks``), in (mint, ts) order. Vectorised: each taken pick jumps to the token's
    first candidate at least ``horizon_s`` later, so the loop runs once per trade of the busiest token, not once per row."""
    idx = np.asarray(idx, dtype=int)
    if len(idx) == 0:
        return idx
    idx = idx[np.lexsort((ts[idx], mint[idx]))]
    t = np.asarray(ts[idx], dtype=np.float64); m = mint[idx]
    hv = np.asarray(horizon_s, dtype=np.float64)       # a scalar, or one hold per row of ``ts`` (each position exits after its own)
    hs = np.full(len(idx), float(hv)) if hv.ndim == 0 else hv[idx]
    if not (hs > 0).all():         # a zero hold lets a token re-enter at the same minute: the frontier below would never advance
        raise ValueError(f"{int((hs <= 0).sum())} of {len(hs)} picked rows have a hold of zero or less; a position must be held for a positive time")
    first = np.r_[True, m[1:] != m[:-1]]; gid = np.cumsum(first) - 1; starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], len(idx)]
    span = float(t.max() - t.min()) + float(hs.max()) + 1.0
    key = gid * span + (t - t.min())                  # sorted: (token, time) in one exact float64 key
    nxt = np.searchsorted(key, key + hs, side="left")
    has_next = nxt < ends[gid]
    out = []; frontier = starts
    while len(frontier):
        out.append(frontier)
        frontier = nxt[frontier[has_next[frontier]]]
    return idx[np.sort(np.concatenate(out))]


def taken_rows(ds: DecisionSet, pick: np.ndarray, hold_s=None) -> np.ndarray:
    """Row indices of the trades a picker takes (the same rule as ``trades_from_picks``); ``hold_s``: per-row holds."""
    return taken_idx(ds.ts, ds.mint, ds.horizon_s if hold_s is None else hold_s, np.flatnonzero(pick))


def trades_from_picks(ds: DecisionSet, pick: np.ndarray, returns: np.ndarray | None = None, with_days: bool = False, hold_s=None):
    """Net returns of the trades a picker would take: one position per token, re-entry only after the hold (``hold_s``:
    per-row holds, each position exits after its own). With ``with_days`` also returns the entry day of each trade (so
    per-day tables respect holds across midnight)."""
    r_all = ds.fwd_pess if returns is None else returns
    tr = taken_idx(ds.ts, ds.mint, ds.horizon_s if hold_s is None else hold_s, np.flatnonzero(pick))
    r = np.asarray(r_all[tr], dtype=np.float32)
    return (r, np.asarray(ds.day[tr], dtype=object)) if with_days else r


def random_trades(ds: DecisionSet, rows: np.ndarray, n_picks: int, seeds: int = 20, hold_s=None, returns: np.ndarray | None = None) -> np.ndarray:
    """The no-skill baseline: ``n_picks`` random minutes among ``rows`` (the model's pick count on the same eligible
    minutes), traded with the same hold rule, fills and costs; ``seeds`` draws pooled."""
    idx = np.flatnonzero(rows)
    if n_picks <= 0 or len(idx) == 0:
        return np.array([], dtype=np.float32)
    out = []
    for s in range(seeds):
        pick = np.zeros(len(ds.y), bool); pick[np.random.default_rng(s).choice(idx, min(n_picks, len(idx)), replace=False)] = True
        out.append(trades_from_picks(ds, pick, returns=returns, hold_s=hold_s))
    return np.concatenate(out)


def _ranks(a: np.ndarray) -> np.ndarray:
    """1-based ranks with ties sharing their average rank (what Spearman needs)."""
    _, inv, cnt = np.unique(np.asarray(a), return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0
    return avg[inv.ravel()]


def rank_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman correlation (Pearson on average ranks); None when either side is constant or empty."""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or len(a) != len(b):
        return None
    ra = _ranks(a); rb = _ranks(b); ra -= ra.mean(); rb -= rb.mean()
    den = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 0 else None


def summarize(r: np.ndarray) -> dict:
    if len(r) == 0:
        return {"n": 0, "mean": None, "median": None, "win": None, "pf": None}
    g = float(r[r > 0].sum()); l = float(-r[r <= 0].sum())
    return {"n": int(len(r)), "mean": float(r.mean()), "median": float(np.median(r)), "win": float((r > 0).mean()), "pf": (g / l) if l > 0 else None}   # None: no losing trade (JSON has no inf)


def evaluate(ds: DecisionSet, scores: np.ndarray, test: np.ndarray, threshold, label: str = "", hold_s=None, returns: np.ndarray | None = None) -> dict:
    """Trades on rows of ``test`` whose score ≥ threshold (a scalar or per-row lines); metrics per day and pooled."""
    pick = test & (scores >= threshold); r, rdays = trades_from_picks(ds, pick, returns=returns, with_days=True, hold_s=hold_s)
    per_day = {}
    for d in sorted(set(ds.day[test].tolist())):
        per_day[str(d)] = summarize(r[rdays == d])
    pooled = summarize(r); pooled["days_positive"] = sum(1 for v in per_day.values() if v["mean"] is not None and v["mean"] > 0); pooled["days"] = len(per_day)
    return {"label": label, "pooled": pooled, "per_day": per_day}
