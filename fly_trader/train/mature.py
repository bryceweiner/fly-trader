"""The mature-token universe: every PumpSwap token that traded on a day, at any age, as 1-minute rich candles and
as feature rows — the population the live bot actually meets on Jupiter's lists, as opposed to the first 12 hours
after graduation covered by ``replay_assemble``.

Stage 1 (``aggregate_day``): all PumpSwap (``pump-amm``) and Meteora DLMM trade legs (``UNIVERSE_POOLS``: since
2026-10-23 a coin's DLMM pool competes for its minute like any other pool, and is the only SOL market of a coin graduated
into a USDC, stock-token or other-coin pool) of pump.fun-origin mints (suffix ``pump``, or a pump.fun graduate without it:
``corpus_meta.pumpfun_graduates``; SOL-quoted) of a UTC day,
except legs in pools created directly rather than by a pump.fun migration (``pump_pools``: their owner can pull the unburned
liquidity, and the withdrawal is not in the trade data, so the price just stops after a pump),
with causal filters only (the live stream applies the same ones): quote reserve 0.001–100,000 SOL, a leg more than 50× away
from the median of the mint's previous 200 legs that day is dropped, and each (mint, minute) keeps the pool with the most
legs → per (mint, minute): open/high/low/close,
SOL volume split by side, buy/sell counts, distinct traders in the minute, and the pool's quote reserve at the
minute's last trade → ``data/corpus/mature/<day>.parquet`` (registry ``mature_days``).

Stage 2 (``build_day``): feature rows for day D using D−1 as lookback. Each minute feeds ``TokenState`` as two
synthetic trades (the minute's buy volume and sell volume at the close), so imbalance and volume features are
exact and price features match the live engine; trade counts come from the candle counts (``logn_*``),
signer counts are replaced by per-minute-distinct trader sums (``logsigners_*``, an upper bound, flagged in the
mask as absent), Jupiter stats stay masked. Age and price-vs-graduation come from ``corpus_meta`` when the
graduation is inside the archive (``corpus_meta.graduated_at``, the source live uses too); older tokens carry NaN age.
Output: ``data/corpus/features_mature/<day>/part.parquet``. Both outputs carry a version in their Parquet metadata
(``AGG_VERSION``, ``market.features.FEATURE_VERSION``); ``loop_once`` rebuilds any file from another version and moves
the old one to ``data/corpus/_mature_stale/``. ``AGG_VERSION`` only says when the files are rebuilt: it is not a model
definition (``train/selector.DATA_VERSION``), so a rebuild never retires a model. The console builds in a child process
at the lowest CPU priority (``loop_once_apart``), never beside its live minute pipeline; ``fly-trader build-mature`` is
that child. Feature parts also record how many of their mints had a known graduation
(``fly_known``); a part is rebuilt once ``corpus_meta`` dates more of them (older days are backfilled after newer ones).
"""
from __future__ import annotations

import fcntl
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .. import config, logging_setup
from ..db.connection import transaction
from ..market.exit_cost import PUMP_SUPPLY
from ..market.features import FEATURE_VERSION, FIDX, TokenMeta, TokenState
from .corpus_features import SCHEMA as FEAT_SCHEMA, PRE_COLS, _epoch_s, _row
from .corpus_meta import UNIVERSE_POOLS, blocked_pool_ids, pumpfun_graduates
from .flow import AMM_COLS, FLOW_COLS, MARKET_COLS, N_SKILL, SKILL_COLS, SM_COLS, UNKNOWN, WHALE_SOL, FlowWindow, MarketWindow

log = logging.getLogger(__name__)
MATURE_DIR = config.CORPUS_DIR / "mature"
MATURE_FEAT_DIR = config.CORPUS_DIR / "features_mature"
STALE_DIR = config.CORPUS_DIR / "_mature_stale"
AGG_VERSION = 7          # 2: causal price band and per-minute dominant pool; 3: directly created (custom) PumpSwap pools excluded; 4: wallet flow columns (train/flow.py);
                         # 5: pump.fun graduates whose mint lacks the "pump" suffix included (corpus_meta.pumpfun_graduates);
                         # 6: PumpSwap-only UNIVERSE_POOLS (parity with live FEED_POOLS) and causal per-minute pool_fee carry-forward;
                         # 7: bidirectional smart-money selling (skill_sell), per-minute buy/sell HHI numerators, whale flow and AMM microstructure
KNOWN_REBUILD_FRAC, KNOWN_REBUILD_MIN = 0.01, 25     # a part is rebuilt once corpus_meta dates this many more of its mints
MASKED = ["logsigners_15m", "logsigners_1h", "hawkes", "log_since_last", "vpin_15m"]
EXTRA = ["traders_15m", "traders_1h", "n_trades_1m"] + FLOW_COLS + SKILL_COLS + AMM_COLS + SM_COLS + MARKET_COLS
SCHEMA = FEAT_SCHEMA
for _c in EXTRA:
    SCHEMA = SCHEMA.append(pa.field(_c, pa.float32()))


def part_version(path) -> int:
    md = pq.read_schema(path).metadata or {}
    try:
        return int(md.get(b"fly_version", b"0"))
    except ValueError:
        return 0


def agg_skill(path) -> str:
    """The wallet-skill version an aggregate's skill buckets came from ('none': no table for its day)."""
    return (pq.read_schema(path).metadata or {}).get(b"fly_skill", b"none").decode()


def _skill_version() -> str:
    from .wallet_skill import skill_version
    return skill_version()


def _inputs_newer(p: Path) -> bool:
    """A day's hour files written after its aggregate: an hour fetched late, or the archive downloaded again
    (``replay_pull.refetch_main``) to keep more venues' legs."""
    try:
        t = p.stat().st_mtime
        return any(os.path.getmtime(f) > t for f in _hour_files(date.fromisoformat(p.stem)))
    except (OSError, ValueError):
        return False


def agg_stale(path) -> bool:
    """An aggregate to rebuild: another aggregation version, hour files newer than it, or skill buckets from another skill
    version while its day now has a table of the version in force (days without a table keep 'none')."""
    p = Path(path)
    if part_version(p) != AGG_VERSION or _inputs_newer(p):
        return True
    want = _skill_version()
    return want != "none" and (SKILL_DIR / f"{p.stem}.parquet").exists() and agg_skill(p) != want


def part_agg(path) -> int:
    """The aggregation version a feature part was built from (parts from before the key: 0 = unknown, rebuilt)."""
    md = pq.read_schema(path).metadata or {}
    try:
        return int(md.get(b"fly_agg", b"0"))
    except ValueError:
        return 0


def _agg_sig_token(f: Path) -> str:
    st = f.stat()
    return f"{f.stem}:{agg_skill(f)}:{st.st_mtime_ns}:{st.st_size}"


def _src_agg_meta(d: date, src_dir: Path, lookback_days: int = 1) -> tuple[str, str, str]:
    """Return ``(fly_skill_d, fly_skill_prev, fly_agg_sig)`` for ``d`` and its lookback aggregate(s) in ``src_dir``."""
    tokens: list[str] = []
    skills: dict[int, str] = {}
    for k in range(lookback_days, -1, -1):
        day_k = d - timedelta(days=k)
        f = src_dir / f"{day_k.isoformat()}.parquet"
        if f.exists():
            skills[k] = agg_skill(f)
            tokens.append(_agg_sig_token(f))
    return skills.get(0, "none"), skills.get(1, "none"), ";".join(tokens)


def part_skill(path) -> str:
    """The wallet-skill version a feature part was built from ('none': unknown or no skill table)."""
    return (pq.read_schema(path).metadata or {}).get(b"fly_skill", b"none").decode()


def _resolve_agg_dir(p: Path, src_dir: Path | None = None) -> Path | None:
    if src_dir is not None:
        return Path(src_dir)
    from ..evm import spec as evm_spec, wallet_skill as evm_ws
    from ..rh import corpus as rh_corpus
    candidates: list[tuple[Path, Path]] = [
        (MATURE_FEAT_DIR, MATURE_DIR),
        (Path(rh_corpus.FEAT_DIR), Path(rh_corpus.MATURE_DIR)),
    ]
    for sp in evm_spec.all_specs():
        _, _, mat_d, feat_d = evm_ws.dirs(sp)
        candidates.append((Path(feat_d), Path(mat_d)))
    parent_root = p.parent.parent
    try:
        parent_res = parent_root.resolve()
    except OSError:
        parent_res = None
    for feat_d, agg_d in candidates:
        try:
            if parent_res is not None and parent_res == feat_d.resolve():
                return agg_d
        except OSError:
            pass
        if parent_root == feat_d:
            return agg_d
    return None


def part_current(path, *, src_dir: Path | None = None) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    md = pq.read_schema(p).metadata or {}
    try:
        ver = int(md.get(b"fly_version", b"0"))
        agg = int(md.get(b"fly_agg", b"0"))
    except ValueError:
        return False
    if ver != FEATURE_VERSION or agg != AGG_VERSION:
        return False
    agg_dir = _resolve_agg_dir(p, src_dir=src_dir)
    if agg_dir is None:
        return True
    try:
        d = date.fromisoformat(p.parent.name)
    except ValueError:
        return True
    agg_d = agg_dir / f"{d.isoformat()}.parquet"
    agg_prev = agg_dir / f"{(d - timedelta(days=1)).isoformat()}.parquet"
    if not agg_d.exists() and not agg_prev.exists():
        return True
    want_skill_d, want_skill_prev, want_sig = _src_agg_meta(d, agg_dir, lookback_days=1)
    if agg_d.exists() and md.get(b"fly_skill", b"none").decode() != want_skill_d:
        return False
    if agg_prev.exists() and md.get(b"fly_skill_prev", b"none").decode() != want_skill_prev:
        return False
    if b"fly_agg_sig" in md:
        if md[b"fly_agg_sig"].decode() != want_sig:
            return False
    else:
        try:
            p_mt = p.stat().st_mtime_ns
            for af in (agg_prev, agg_d):
                if af.exists() and af.stat().st_mtime_ns > p_mt:
                    return False
        except OSError:
            return False
    return True


def build_complete() -> tuple[bool, str]:
    """Is the training data complete: every aggregate from the current version, no ingested day left unaggregated, and
    a current feature part for every non-empty aggregate day that has a previous day? (reason when not)"""
    aggs = sorted(MATURE_DIR.glob("*.parquet"))
    if not aggs:
        return False, "no aggregated days yet"
    old = [f for f in aggs if agg_stale(f)]
    if old:
        return False, f"{len(old)} day(s) still to re-aggregate"
    pending = days_ready()
    if pending:
        return False, f"{len(pending)} ingested day(s) not aggregated yet"
    no_pid = days_missing_pool_id()
    if no_pid:
        return False, f"{len(no_pid)} day(s) await re-downloaded pool ids (fly-trader refetch-pool-ids; e.g. {no_pid[0]})"
    missing = [f.stem for f in aggs[1:] if pq.read_metadata(f).num_rows and not part_current(MATURE_FEAT_DIR / f.stem / "part.parquet")]
    if missing:
        return False, f"{len(missing)} day(s) of features still to build (e.g. {missing[0]})"
    return True, f"{len(aggs)} days ready"


def part_known(path) -> int:
    """Mints of a feature part whose graduation time was known when it was built (parts from before the key: from age_h)."""
    md = pq.read_schema(path).metadata or {}
    if b"fly_known" in md:
        return int(md[b"fly_known"])
    t = pq.read_table(path, columns=["mint", "age_h"]).to_pandas()
    return int(t.loc[t["age_h"].notna(), "mint"].nunique())


def write_part(table: pa.Table, path, version: int, extra: dict[str, str] | None = None) -> None:
    """Atomic write with the version (and any ``extra`` keys) in the Parquet metadata."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    md = {**(table.schema.metadata or {}), b"fly_version": str(version).encode(), **{k.encode(): str(v).encode() for k, v in (extra or {}).items()}}
    table = table.replace_schema_metadata(md)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    pq.write_table(table, tmp, compression="zstd"); tmp.replace(path)


def _archive(path, tag: str) -> None:
    """Keep a copy of an output about to be replaced (data is never deleted); the original stays in place,
    so a concurrent reader (training) never sees the day missing."""
    path = Path(path)
    if path.exists():
        STALE_DIR.mkdir(parents=True, exist_ok=True)
        dst = STALE_DIR / f"{tag}_v{part_version(path)}_{int(time.time())}.parquet"
        try:
            os.link(path, dst)                   # the atomic replace gives the part a new inode; the link keeps the old one
        except OSError:
            shutil.copy2(path, dst)


def _hour_files(d: date) -> list[str]:
    day = config.REPLAY_DIR / d.isoformat()
    return [str(day / f"{h:02d}_trades.parquet") for h in range(24) if (day / f"{h:02d}_trades.parquet").exists()]


def _lacks_pool_id(files: list[str]) -> list[str]:
    return [f for f in files if "pool_id" not in pq.read_schema(f).names]


def days_missing_pool_id() -> list[str]:
    """Days with an hour file written before the parser kept ``pool_id``: aggregating them would skip the blocked-pool
    filter and the dominant-pool choice the live stream applies, so they wait for the re-download."""
    out = []
    for day in sorted(p for p in config.REPLAY_DIR.glob("*") if p.is_dir()):
        try:
            d = date.fromisoformat(day.name)
        except ValueError:
            continue
        if _lacks_pool_id(_hour_files(d)):
            out.append(day.name)
    return out


def days_ready() -> list[date]:
    """Days with all 24 replay hours ingested and no mature aggregate yet, newest first."""
    with transaction() as conn:
        done = {r["hour"].astimezone(timezone.utc) for r in conn.execute("SELECT hour FROM replay_hours WHERE status IN ('done','missing')").fetchall()}
        built = {r["day"] for r in conn.execute("SELECT day FROM mature_days").fetchall()}
    out = []
    for d in sorted({h.date() for h in done}, reverse=True):
        if d in built:
            continue
        if all(datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc) in done for h in range(24)):
            out.append(d)
    return out


def aggregate_table(files: list[str], skill, blocked: list[str] | None = None, insiders: dict | None = None, grads: list[str] | None = None) -> pa.Table:
    """A day's minute aggregates from its hour files, with ``skill`` (wallet → decile table, or None) as the day's skill
    table — ``aggregate_day``'s SQL, also used to rebuild the skill inputs under a candidate table (train/wallet_skill.fit).
    ``blocked`` (pool ids), ``insiders`` (mint -> wallets) and ``grads`` (pump.fun graduates without the ``pump`` suffix)
    are read from Postgres when not given; a caller that aggregates many days hands them in once, rather than opening
    connections per day."""
    con = duckdb.connect()
    cols = [c[0] for c in con.execute("SELECT * FROM read_parquet(?, union_by_name = true) LIMIT 0", [files]).description]
    quote_filter = "AND (quote_mint IS NULL OR quote_mint = 'So11111111111111111111111111111111111111112')" if "quote_mint" in cols else ""
    pool_sel = "rp.pool_id" if "pool_id" in cols else "NULL AS pool_id"
    if blocked is None or grads is None:
        with transaction() as conn:
            blocked = blocked_pool_ids(conn) if blocked is None else blocked
            grads = pumpfun_graduates(conn) if grads is None else grads
    con.register("blocked", pa.table({"pool_id": pa.array(blocked, pa.string())}))
    con.register("grads", pa.table({"mint": pa.array(grads, pa.string())}))
    pool_filter = "AND (rp.pool_id IS NULL OR NOT EXISTS (SELECT 1 FROM blocked bk WHERE bk.pool_id = rp.pool_id))" if "pool_id" in cols else ""
    quote_filter_rp = "AND (rp.quote_mint IS NULL OR rp.quote_mint = 'So11111111111111111111111111111111111111112')" if "quote_mint" in cols else ""
    # causal filters only (nothing later in the day decides which earlier trades exist); the live stream applies the same:
    # pump.fun's coins only, no directly created pool, reserve band, a leg within 50x of the median of the mint's previous 200 legs,
    # and per (mint, minute) the pool with the most legs
    con.execute(f"""CREATE TEMP TABLE raw AS SELECT rp.mint, rp.ts, rp.slot, rp.trader, rp.side, rp.sol, rp.price, rp.quote_in_pool, {pool_sel}
                    FROM read_parquet(?, union_by_name = true) rp
                    WHERE rp.pool IN ({", ".join(f"'{x}'" for x in UNIVERSE_POOLS)}) AND rp.price > 0 AND (rp.mint LIKE '%pump' OR EXISTS (SELECT 1 FROM grads g WHERE g.mint = rp.mint))
                      AND rp.quote_in_pool BETWEEN 0.001 AND 100000 {quote_filter_rp} {pool_filter}""", [files])
    con.execute("""CREATE TEMP TABLE banded AS SELECT * EXCLUDE (pref) FROM (
                      SELECT *, median(price) OVER (PARTITION BY mint ORDER BY ts, slot ROWS BETWEEN 200 PRECEDING AND 1 PRECEDING) AS pref FROM raw)
                    WHERE pref IS NULL OR price BETWEEN pref / 50 AND pref * 50""")
    con.execute("""CREATE TEMP TABLE dom AS SELECT mint, mb, arg_max(pool_id, n) AS pid FROM (
                      SELECT mint, time_bucket(INTERVAL 1 MINUTE, ts) AS mb, pool_id, count(*) AS n FROM banded GROUP BY ALL) GROUP BY mint, mb""")
    con.execute("""CREATE TEMP TABLE clean AS SELECT b.* FROM banded b JOIN dom d ON d.mint = b.mint AND d.mb = time_bucket(INTERVAL 1 MINUTE, b.ts)
                    WHERE b.pool_id IS NULL OR d.pid IS NULL OR b.pool_id = d.pid""")
    con.execute("""CREATE TEMP TABLE cand AS
        SELECT mint, time_bucket(INTERVAL 1 MINUTE, ts) AS ts,
               first(price ORDER BY ts, slot) AS open, max(price) AS high, min(price) AS low, last(price ORDER BY ts, slot) AS close,
               sum(CASE WHEN side = 1 THEN sol ELSE 0 END) AS buy_sol, sum(CASE WHEN side = -1 THEN sol ELSE 0 END) AS sell_sol,
               count(*) FILTER (WHERE side = 1) AS n_buys, count(*) FILTER (WHERE side = -1) AS n_sells,
               count(DISTINCT trader) AS n_traders, last(quote_in_pool ORDER BY ts, slot) AS resq_sol
        FROM clean GROUP BY mint, time_bucket(INTERVAL 1 MINUTE, ts)""")
    # wallet flow (train/flow.py, the live stream's minute_wallet_cols): per (mint, minute, trader) bought and sold SOL
    con.execute("""CREATE TEMP TABLE w AS SELECT mint, time_bucket(INTERVAL 1 MINUTE, ts) AS mb, trader,
                      sum(CASE WHEN side = 1 THEN sol ELSE 0 END) AS b, sum(CASE WHEN side = -1 THEN sol ELSE 0 END) AS s
                    FROM clean WHERE trader IS NOT NULL GROUP BY ALL""")
    mints = [r[0] for r in con.execute("SELECT DISTINCT mint FROM w").fetchall()]
    if insiders is None:
        with transaction() as conn:
            rows = conn.execute("SELECT mint, wallet FROM token_insiders WHERE mint = ANY(%s)", (mints,)).fetchall() if mints else []
        ins = [(r["mint"], r["wallet"]) for r in rows]
    else:
        ins = [(m, w) for m in mints for w in insiders.get(m, ())]
    con.register("ins", pa.table({"mint": pa.array([m for m, _ in ins], pa.string()), "wallet": pa.array([w for _, w in ins], pa.string())}))
    con.register("skill", skill if skill is not None else pa.table({"wallet": pa.array([], pa.string()), "bucket": pa.array([], pa.int8())}))
    sk_expr = ("[" + ", ".join(f"sum(CASE WHEN coalesce(k.bucket, {UNKNOWN}) = {q} THEN w.b ELSE 0 END)" for q in range(N_SKILL)) + "]") if skill is not None else "NULL::DOUBLE[]"
    sks_expr = ("[" + ", ".join(f"sum(CASE WHEN coalesce(k.bucket, {UNKNOWN}) = {q} THEN w.s ELSE 0 END)" for q in range(N_SKILL)) + "]") if skill is not None else "NULL::DOUBLE[]"
    con.execute(f"""CREATE TEMP TABLE wc AS SELECT w.mint, w.mb AS ts, count(*) FILTER (WHERE w.b > 0) AS n_buyers,
                      sum(CASE WHEN w.b > 0 AND w.s > 0 THEN w.b + w.s ELSE 0 END) AS wash_sol,
                      sum(CASE WHEN w.b > 0 AND w.s > 0 THEN w.b ELSE 0 END) AS wash_buy_sol, max(w.s) AS top_sell_sol,
                      sum(CASE WHEN i.wallet IS NOT NULL THEN w.s ELSE 0 END) AS insider_sell_sol,
                      sum(w.b * w.b) AS buy_sq_sol, sum(w.s * w.s) AS sell_sq_sol,
                      sum(CASE WHEN w.b >= {WHALE_SOL} THEN w.b ELSE 0 END) AS whale_buy_sol,
                      sum(CASE WHEN w.s >= {WHALE_SOL} THEN w.s ELSE 0 END) AS whale_sell_sol,
                      {sk_expr} AS skill_buy, {sks_expr} AS skill_sell
                    FROM w LEFT JOIN ins i ON i.mint = w.mint AND i.wallet = w.trader LEFT JOIN skill k ON k.wallet = w.trader
                    GROUP BY w.mint, w.mb""")
    tab = con.execute("""SELECT c.*, coalesce(wc.n_buyers, 0) AS n_buyers, coalesce(wc.wash_sol, 0) AS wash_sol, coalesce(wc.wash_buy_sol, 0) AS wash_buy_sol,
                             coalesce(wc.top_sell_sol, 0) AS top_sell_sol, coalesce(wc.insider_sell_sol, 0) AS insider_sell_sol,
                             coalesce(wc.buy_sq_sol, 0) AS buy_sq_sol, coalesce(wc.sell_sq_sol, 0) AS sell_sq_sol,
                             coalesce(wc.whale_buy_sol, 0) AS whale_buy_sol, coalesce(wc.whale_sell_sol, 0) AS whale_sell_sol,
                             wc.skill_buy, wc.skill_sell
                          FROM cand c LEFT JOIN wc USING (mint, ts) ORDER BY c.mint, c.ts""").fetch_arrow_table()
    con.close()
    return tab


def aggregate_day(d: date, blocked: list[str] | None = None, grads: list[str] | None = None) -> int:
    """Aggregate day ``d`` (``aggregate_table``); ``blocked`` and ``grads`` as there, read here when not given."""
    t0 = time.time(); files = _hour_files(d)
    if not files:
        return 0
    if _lacks_pool_id(files):                   # exact parity with the live stream needs every leg's pool (refetch-pool-ids)
        log.warning("mature %s: %d hour file(s) lack pool_id; not aggregated until they are downloaded again", d, len(_lacks_pool_id(files)))
        return 0
    MATURE_DIR.mkdir(parents=True, exist_ok=True)
    skill = skill_table_for(d)
    tab = aggregate_table(files, skill, blocked=blocked, grads=grads)
    write_part(tab, MATURE_DIR / f"{d.isoformat()}.parquet", AGG_VERSION, {"fly_skill": _skill_version() if skill is not None else "none"})
    n_mints = len(pa.compute.unique(tab["mint"]))
    with transaction() as conn:
        conn.execute("INSERT INTO mature_days (day, mints, rows, took_s) VALUES (%s,%s,%s,%s) ON CONFLICT (day) DO UPDATE SET mints = EXCLUDED.mints, rows = EXCLUDED.rows, took_s = EXCLUDED.took_s, built_at = now()",
                     (d, n_mints, tab.num_rows, time.time() - t0))
    log.info("mature %s: %d mints, %d minute rows in %.0fs", d, n_mints, tab.num_rows, time.time() - t0)
    return tab.num_rows


SKILL_DIR = config.CORPUS_DIR / "wallet_skill"


def skill_table_for(d: date):
    """The wallet-skill table in force on day D (``train/wallet_skill.py``: wallet → decile, from earlier days only),
    as a pyarrow table, or None when the day has none (skill buckets are then NULL, as live without a table)."""
    f = SKILL_DIR / f"{d.isoformat()}.parquet"
    return pq.read_table(f, columns=["wallet", "bucket"]) if f.exists() else None


def _graduations() -> dict:
    with transaction() as conn:
        return {r["mint"]: r["graduated_at"] for r in conn.execute("SELECT mint, graduated_at FROM corpus_meta WHERE graduated_at IS NOT NULL").fetchall()}


def _supplies() -> dict:
    """mint → token supply from the create event (mayhem tokens: 2 billion); tokens not in corpus_meta use PUMP_SUPPLY."""
    with transaction() as conn:
        return {r["mint"]: float(r["supply"]) for r in conn.execute("SELECT mint, supply FROM corpus_meta WHERE supply > 0").fetchall()}


def build_day(d: date, lookback_days: int = 1, grads: dict | None = None, supplies: dict | None = None, *, src_dir: Path | None = None,
              out_dir: Path | None = None, program_label: str = "Pump.fun Amm", meta_extra: dict | None = None, extra_md: dict | None = None,
              unit_scale: float = 1.0) -> int:
    """Feature rows for every minute of day D, warmed up on the previous day's candles. ``grads``: mint → graduated_at
    (default: read from ``corpus_meta``); the part records how many of its mints had one (metadata ``fly_known``).
    The keyword arguments build another market's parts from its own aggregates (rh/corpus.py: Robinhood Chain, whose
    ``*_sol`` columns hold ETH): ``meta_extra`` = mint → extra TokenMeta fields (a Pons pool's fee, the exit-cost size)."""
    src_dir = src_dir or MATURE_DIR; out_dir = out_dir or MATURE_FEAT_DIR
    t0 = time.time()
    frames = []
    src_tokens: list[str] = []
    src_skills: dict[int, str] = {}
    for k in range(lookback_days, -1, -1):
        day_k = d - timedelta(days=k)
        f = src_dir / f"{day_k.isoformat()}.parquet"
        if f.exists():
            src_skills[k] = agg_skill(f)
            src_tokens.append(_agg_sig_token(f))
            frames.append(pq.read_table(f).to_pandas())
    if not frames:
        return 0
    cd = pd.concat(frames, ignore_index=True).sort_values(["mint", "ts"])
    day_start = datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp(); day_end = day_start + 86400
    grads = _graduations() if grads is None else grads
    supplies = _supplies() if supplies is None else supplies
    mkt = _market_windows(cd)
    out: list[dict] = []; n_mints = 0; n_known = 0
    for mint, x in cd.groupby("mint", sort=False):
        ts_s = _epoch_s(x["ts"])
        if not (ts_s >= day_start).any():
            continue
        n_mints += 1
        g = grads[mint].timestamp() if grads.get(mint) else None
        n_known += g is not None
        st = TokenState(mint); tm = TokenMeta(mint=mint, program_label=program_label, graduated_at=g, supply=supplies.get(mint) or PUMP_SUPPLY,
                                              **((meta_extra or {}).get(mint) or {}))
        pre = {k: float("nan") for k in PRE_COLS}
        o, h, l, c = x["open"].to_numpy(), x["high"].to_numpy(), x["low"].to_numpy(), x["close"].to_numpy()
        bs, ss, nb, ns, nt, rq = x["buy_sol"].to_numpy(), x["sell_sol"].to_numpy(), x["n_buys"].to_numpy(), x["n_sells"].to_numpy(), x["n_traders"].to_numpy(), x["resq_sol"].to_numpy()
        q_wins = {k: (w, deque()) for k, w in (("1m", 60), ("5m", 300), ("15m", 900), ("1h", 3600))}
        q_tr_15m: deque = deque()
        q_tr_1h: deque = deque()
        fw = FlowWindow(unit_scale=unit_scale)
        wcols = [x[c].to_numpy() if c in x else np.zeros(len(x)) for c in ("n_buyers", "wash_sol", "wash_buy_sol", "top_sell_sol", "insider_sell_sol",
                                                                           "buy_sq_sol", "sell_sq_sol", "whale_buy_sol", "whale_sell_sol")]
        skb = x["skill_buy"].to_numpy() if "skill_buy" in x else np.full(len(x), None, dtype=object)
        sks = x["skill_sell"].to_numpy() if "skill_sell" in x else np.full(len(x), None, dtype=object)
        fees = x["fee_rate"].to_numpy(dtype=float) if "fee_rate" in x else None
        for i in range(len(ts_s)):
            t_end = float(ts_s[i]) + 60.0; price = float(c[i]); resq = float(rq[i]) if np.isfinite(rq[i]) and rq[i] > 0 else None
            if fees is not None and np.isfinite(fees[i]) and fees[i] >= 0:
                tm.pool_fee = float(fees[i])            # causal per-minute hook/pool fee carry-forward (matches live minute_engine)
            if bs[i] > 0:
                st.append(t_end - 2e-3, price, float(bs[i]), True, None, resq)
            if ss[i] > 0 or bs[i] <= 0:
                st.append(t_end - 1e-3, price, float(ss[i]), False, None, resq)
            n_tot_i = float(nb[i] + ns[i]); n_tr_i = float(nt[i])
            for _, (w_s, dq) in q_wins.items():
                dq.append((t_end, n_tot_i))
                while dq and dq[0][0] <= t_end - w_s:
                    dq.popleft()
            q_tr_15m.append((t_end, n_tr_i))
            while q_tr_15m and q_tr_15m[0][0] <= t_end - 900:
                q_tr_15m.popleft()
            q_tr_1h.append((t_end, n_tr_i))
            while q_tr_1h and q_tr_1h[0][0] <= t_end - 3600:
                q_tr_1h.popleft()
            fw.append(t_end, bs[i], ss[i], wcols[0][i], wcols[1][i], wcols[2][i], wcols[3][i], wcols[4][i],
                      None if skb[i] is None else list(skb[i]),
                      price=price, resq=resq or 0.0, n_buys=nb[i], n_sells=ns[i],
                      buy_sq_sol=wcols[5][i], sell_sq_sol=wcols[6][i], whale_buy_sol=wcols[7][i], whale_sell_sol=wcols[8][i],
                      skill_sell=None if sks[i] is None else list(sks[i]))
            if t_end <= day_start:
                continue
            f, mask = st.features(t_end, tm)
            for k, (_, dq) in q_wins.items():
                f[FIDX[f"logn_{k}"]] = math.log1p(sum(v for _, v in dq))
            for name in MASKED:
                f[FIDX[name]] = 0.0; mask &= ~(1 << FIDX[name])
            if g is None:
                f[FIDX["log_age_h"]] = 0.0; mask &= ~(1 << FIDX["log_age_h"])
            row = _row(mint, float(ts_s[i]), g if g is not None else float(ts_s[i]) - 1e9, float(o[i]), float(h[i]), float(l[i]), price, float(bs[i] + ss[i]), resq, False, f, mask, pre)
            row["traders_15m"] = sum(v for _, v in q_tr_15m); row["traders_1h"] = sum(v for _, v in q_tr_1h); row["n_trades_1m"] = n_tot_i
            row.update(fw.features(t_end)); row["mkt_vol_1h"] = mkt.get(t_end, 0.0)
            if g is None:
                row["age_h"] = float("nan"); row["t_rel_min"] = -1; row["phase"] = "amm"
            out.append(row)
    if not out:
        return 0
    write_part(pa.Table.from_pylist(out, schema=SCHEMA), out_dir / d.isoformat() / "part.parquet", FEATURE_VERSION,
               {"fly_known": n_known, "fly_agg": AGG_VERSION, "fly_skill": src_skills.get(0, "none"),
                "fly_skill_prev": src_skills.get(1, "none"), "fly_agg_sig": ";".join(src_tokens), **(extra_md or {})})
    log.info("mature features %s: %d mints (%d with graduation), %d rows in %.0fs", d, n_mints, n_known, len(out), time.time() - t0)
    return len(out)


def _market_windows(cd: pd.DataFrame) -> dict:
    """minute end → ``mkt_vol_1h`` over every mint of the frame (the live engine's MarketWindow over its minute rows)."""
    tot = (cd["buy_sol"].fillna(0.0) + cd["sell_sol"].fillna(0.0)).groupby(_epoch_s(cd["ts"])).sum().sort_index()
    mw = MarketWindow(); out = {}
    for t, v in tot.items():
        t_end = float(t) + 60.0; mw.add(t_end, float(v)); out[t_end] = mw.value(t_end)
    return out


def _knows_more(part: Path, grads: dict) -> bool:
    """corpus_meta now dates enough more of the part's mints than when it was built (≥ KNOWN_REBUILD_FRAC of them, at least
    KNOWN_REBUILD_MIN): old tokens keep trading for months, so any lower bar rebuilds every part on each backfilled day."""
    mints = pa.compute.unique(pq.read_table(part, columns=["mint"])["mint"]).to_pylist()
    grew = sum(1 for m in mints if m in grads) - part_known(part)
    return grew >= max(KNOWN_REBUILD_MIN, KNOWN_REBUILD_FRAC * len(mints))


META_FAILED = 3              # build-mature --meta: corpus_meta's rebuild failed, so no day was built (the round is tried again)


def loop_once_apart(stop_event: threading.Event | None = None, meta: bool = False) -> int | None:
    """One build round in a child process (``fly-trader build-mature``) at the lowest CPU priority, waited for: every round
    the console runs. A version change re-aggregates and re-features every day (~100 s a day, ~5 h for the whole archive),
    and a routine day still costs ~80 s and ~16 GB: none of it may share the console's interpreter with the live minute
    pipeline (CLAUDE.md, live money first). Until 2026-10-23 only more than three stale aggregates went to the child, so a
    restart that killed a child after its aggregates but before its features left the console re-featuring 20 days
    itself. On stop the child is ended; every file is written atomically, so an ended round loses only its unfinished
    day. ``meta``: the child first rebuilds ``corpus_meta`` (36-82 s on 2026-10-23, every 30 minutes; the console's replay
    worker ran it in its own interpreter until then), and builds only once that succeeded (else ``META_FAILED``). Its
    exit code, or None when stopped."""
    nice = ["/usr/bin/nice", "-n", "19"] if os.path.exists("/usr/bin/nice") else []      # not preexec_fn: unsafe in a threaded process
    proc = subprocess.Popen([*nice, sys.executable, "-m", "fly_trader", "build-mature", *(["--meta"] if meta else [])], stdout=subprocess.DEVNULL)
    log.info("mature build round in child process %d at the lowest CPU priority", proc.pid)
    while proc.poll() is None:
        if stop_event is not None and stop_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.info("mature build child %d ended on stop", proc.pid)
            return None
        time.sleep(2.0)
    if proc.returncode:
        log.warning("mature build child %d exited %d (its log: replay.log)", proc.pid, proc.returncode)
    return proc.returncode


def try_loop_once() -> int | None:
    """``loop_once`` unless another process holds the build lock (then None at once): the archive refetch rebuilds the
    days it rewrote without waiting hours behind a rebuild that will see them anyway."""
    MATURE_DIR.mkdir(parents=True, exist_ok=True)
    with open(MATURE_DIR / ".build.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        return _loop_once()


def loop_once() -> int:
    """One build round. A file lock serialises rounds across processes (the console's replay worker and the CLI)."""
    MATURE_DIR.mkdir(parents=True, exist_ok=True)
    with open(MATURE_DIR / ".build.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _loop_once()


def _loop_once() -> int:
    n = 0
    from . import wallet_skill
    n += wallet_skill.daily()       # wallet days and the tables in force first: a new table re-aggregates its day below
    # aggregates from another version are archived and rebuilt atomically in place so concurrent readers never see a gap
    stale_days: list[date] = []
    archived_feat: set[date] = set()
    for f in sorted(MATURE_DIR.glob("*.parquet"), reverse=True):
        if agg_stale(f) and _hour_files(date.fromisoformat(f.stem)):
            d = date.fromisoformat(f.stem)
            _archive(f, f"agg_{d}")
            for dd in (d, d + timedelta(days=1)):
                _archive(MATURE_FEAT_DIR / dd.isoformat() / "part.parquet", f"feat_{dd}")
                archived_feat.add(dd)
            stale_days.append(d)
    days_set = set(stale_days) | set(days_ready())
    days = sorted(days_set, reverse=True)
    if days:
        with transaction() as conn:                 # the custom pools and suffix-less graduates once a round, not once a day
            blocked, pf = blocked_pool_ids(conn), pumpfun_graduates(conn)
        for d in days:
            aggregate_day(d, blocked=blocked, grads=pf); n += 1
    force_feat_days = {dd for d in days for dd in (d, d + timedelta(days=1))}
    grads = _graduations()          # corpus_meta.rebuild reads the day's events before every round, so its graduations are known
    for f in sorted(MATURE_DIR.glob("*.parquet"), reverse=True):
        d = date.fromisoformat(f.stem)
        part = MATURE_FEAT_DIR / d.isoformat() / "part.parquet"
        # a current part is rebuilt when graduations assembled since (the backfill runs newest-first) date more of its mints,
        # or when its aggregate (or lookback aggregate d-1) was rebuilt in this round
        if d not in force_feat_days and part_current(part) and not _knows_more(part, grads):
            continue
        if not (MATURE_DIR / f"{(d - timedelta(days=1)).isoformat()}.parquet").exists():
            continue                    # the previous day is the lookback
        if d not in archived_feat:
            _archive(part, f"feat_{d}")         # the old part stays readable until the new one replaces it atomically
        if not build_day(d, grads=grads) and part.exists():
            part.unlink()                        # nothing to write: the (archived) old part must not linger
        n += 1
    return n


def main(meta: bool = False) -> int:
    """``fly-trader build-mature``: one build round (``loop_once``); ``meta``: ``corpus_meta.rebuild`` first, which the
    round's day builds read (graduations, custom pools), and no build when it fails (``META_FAILED``)."""
    logging_setup.setup("replay")
    if meta:
        from . import corpus_meta
        try:
            corpus_meta.rebuild()
        except Exception:
            log.exception("corpus_meta rebuild failed; the mature build waits for the next round")
            return META_FAILED
    print(f"processed {loop_once()} day steps")
    return 0
