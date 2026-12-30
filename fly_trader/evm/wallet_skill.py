"""Per-chain EVM wallet skill tables (``data/corpus/<chain>/wallet_day`` and ``wallet_skill``)."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..db.connection import transaction
from ..train import wallet_skill as ws
from . import prices
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
_TODAY: dict[str, dict] = {}


def dirs(spec: EvmChainSpec) -> tuple[Path, Path, Path, Path]:
    root = spec.corpus_root
    return root / "wallet_day", root / "wallet_skill", root / "mature", root / "features_mature"


def skill_version(spec: EvmChainSpec) -> str:
    return f"{spec.chain}-" + ws.skill_version()


def legs(conn, spec: EvmChainSpec, d: date) -> pd.DataFrame:
    t0 = datetime(d.year, d.month, d.day, tzinfo=timezone.utc); t1 = t0 + timedelta(days=1)
    s_tbl, p_tbl, a_tbl = spec.t("swaps"), spec.t("pools"), spec.t("assets")
    pool_filter = "" if spec.chain == "rh" else " AND p.indexed"
    rows = conn.execute(
        f"SELECT s.token AS mint, s.trader, s.ts, s.side, s.quote_raw, a.decimals AS qdec, s.price_q, s.pool_id, p.quote_asset "
        f"FROM {s_tbl} s JOIN {p_tbl} p ON p.pool_id = s.pool_id JOIN {a_tbl} a ON a.asset = p.quote_asset "
        f"WHERE s.ts >= %s AND s.ts < %s AND s.trader IS NOT NULL AND s.price_q > 0{pool_filter}", (t0, t1)).fetchall()
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    base: dict[tuple, float | None] = {}
    def b(asset, ts):
        k = (asset, int(ts.timestamp() // 60))
        if k not in base:
            base[k] = prices.base_native(conn, spec, asset, ts.replace(second=59, microsecond=0))[0]
        return base[k]
    df["base"] = [b(a, t) for a, t in zip(df["quote_asset"], df["ts"])]
    df = df[df["base"].notna()].copy()
    df["sol"] = df["quote_raw"].astype(float) / (10.0 ** df["qdec"].astype(float)) * df["base"]
    df["price"] = df["price_q"].astype(float) * df["base"]
    return df[["mint", "trader", "ts", "side", "sol", "price"]]


def build_wallet_day(spec: EvmChainSpec, d: date, *, day_dir: Path | None = None, mat_dir: Path | None = None, feat_dir: Path | None = None) -> int:
    d_day, _, d_mat, d_feat = dirs(spec)
    day_dir = day_dir or d_day; mat_dir = mat_dir or d_mat; feat_dir = feat_dir or d_feat
    nxt = d + timedelta(days=1)
    aggs = [mat_dir / f"{x.isoformat()}.parquet" for x in (d, nxt)]
    parts = [feat_dir / x.isoformat() / "part.parquet" for x in (d, nxt)]
    if not all(p.exists() for p in aggs + parts):
        return 0
    with transaction() as conn:
        lg = legs(conn, spec, d)
    if lg.empty:
        return 0
    con = duckdb.connect(); con.register("legs_df", lg)
    con.execute("CREATE TEMP TABLE legs AS SELECT * FROM legs_df")
    con.execute("CREATE TEMP TABLE closes AS SELECT mint, ts AS mts, close FROM read_parquet(?) ORDER BY mint, mts", [[str(p) for p in aggs]])
    con.execute("CREATE TEMP TABLE ec AS SELECT mint, ts AS mts, exit_cost_0p1 AS ec FROM read_parquet(?)", [[str(p) for p in parts]])
    out = []
    for h in ws.HOLDS_MIN:
        out.append(con.execute(f"""
            SELECT l.trader AS wallet, {h} AS h, count(*) AS n, sum(l.sol) AS sol,
                   sum(l.sol * greatest(-1.0, least(1.0, CASE WHEN l.side = 1
                        THEN c.close / l.price * (1 - coalesce(e0.ec, 0)) * (1 - coalesce(e1.ec, 0)) - 1
                        ELSE -(c.close / l.price - 1) END))) AS sol_m
            FROM legs l ASOF JOIN closes c ON c.mint = l.mint AND c.mts <= l.ts + INTERVAL {h} MINUTE
            LEFT JOIN ec e0 ON e0.mint = l.mint AND e0.mts = time_bucket(INTERVAL 1 MINUTE, l.ts)
            LEFT JOIN ec e1 ON e1.mint = c.mint AND e1.mts = c.mts
            GROUP BY l.trader""").fetch_arrow_table())
    con.close()
    tab = pa.concat_tables(out); day_dir.mkdir(parents=True, exist_ok=True)
    tmp = day_dir / f"{d.isoformat()}.parquet.tmp"; pq.write_table(tab, tmp, compression="zstd"); tmp.replace(day_dir / f"{d.isoformat()}.parquet")
    return tab.num_rows


def write_table(spec: EvmChainSpec, d: date, *, day_dir: Path | None = None, skill_dir: Path | None = None) -> bool:
    d_day, d_skill, _, _ = dirs(spec)
    day_dir = day_dir or d_day; skill_dir = skill_dir or d_skill
    c = ws.skill_config()
    if not c:
        return False
    return ws.write_table(d, int(c["h"]), int(c["L"]), out_dir=skill_dir, day_dir=day_dir)


def table_for(spec: EvmChainSpec, d: date, *, skill_dir: Path | None = None) -> dict | None:
    skill_dir = skill_dir or dirs(spec)[1]
    f = skill_dir / f"{d.isoformat()}.parquet"
    if not f.exists():
        return None
    t = pq.read_table(f, columns=["wallet", "bucket"])
    return dict(zip(t.column("wallet").to_pylist(), t.column("bucket").to_pylist()))


def load_today(spec: EvmChainSpec, *, skill_dir: Path | None = None) -> dict | None:
    skill_dir = skill_dir or dirs(spec)[1]
    today = datetime.now(timezone.utc).date()
    f = skill_dir / f"{today.isoformat()}.parquet"
    if not f.exists():
        have = sorted(skill_dir.glob("????-??-??.parquet")) if skill_dir.exists() else []
        if not have:
            return None
        f = have[-1]
        log.warning("no %s wallet skill table for %s: using newest on disk, %s", spec.chain, today, f.stem)
    key = (str(f), f.stat().st_mtime)
    st = _TODAY.setdefault(spec.chain, {"key": None, "table": None})
    if st["key"] != key:
        t = pq.read_table(f, columns=["wallet", "bucket"])
        st["table"] = dict(zip(t.column("wallet").to_pylist(), t.column("bucket").to_pylist())); st["key"] = key
        log.info("%s wallet skill table %s loaded: %d wallets", spec.chain, f.stem, len(st["table"]))
    return st["table"]


def window_ready(spec: EvmChainSpec, d: date, L: int, *, day_dir: Path | None = None) -> bool:
    day_dir = day_dir or dirs(spec)[0]
    have = sorted(day_dir.glob("????-??-??.parquet")) if day_dir.exists() else []
    if not have:
        return False
    first = date.fromisoformat(have[0].stem)
    need = [x for x in ws.window_days(d, L) if x >= first]
    return bool(need) and all((day_dir / f"{x.isoformat()}.parquet").exists() for x in need)


def daily(spec: EvmChainSpec, through: date | None = None, *, day_dir: Path | None = None, skill_dir: Path | None = None) -> int:
    d_day, d_skill, _, _ = dirs(spec)
    day_dir = day_dir or d_day; skill_dir = skill_dir or d_skill
    c = ws.skill_config()
    have = sorted(day_dir.glob("????-??-??.parquet")) if day_dir.exists() else []
    if not c or not have:
        return 0
    v = f"h{int(c['h'])}-L{int(c['L'])}"; n = 0
    d = date.fromisoformat(have[0].stem) + timedelta(days=1)
    last = through or (datetime.now(timezone.utc).date() + timedelta(days=1))
    while d <= last:
        f = skill_dir / f"{d.isoformat()}.parquet"
        if (not f.exists() or ws.table_version(f) != v) and window_ready(spec, d, int(c["L"]), day_dir=day_dir) and write_table(spec, d, day_dir=day_dir, skill_dir=skill_dir):
            n += 1
        d += timedelta(days=1)
    return n
