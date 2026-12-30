"""Per-chain daily EVM training corpus builder (``data/corpus/<chain>/mature`` & ``features_mature``)."""
from __future__ import annotations

import fcntl
import logging
import math
import time
from datetime import date, datetime, timedelta, timezone

import pyarrow as pa
import pyarrow.parquet as pq

from ..db.connection import transaction
from ..train import mature
from . import minutes, wallet_skill
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
EVM_AGG_VERSION = 4
RH_AGG_VERSION = 3
AGG_COLS = ["mint", "ts", "open", "high", "low", "close", "buy_sol", "sell_sol", "n_buys", "n_sells", "n_traders", "resq_sol", "fee_rate",
            "n_buyers", "wash_sol", "wash_buy_sol", "top_sell_sol", "insider_sell_sol",
            "buy_sq_sol", "sell_sq_sol", "whale_buy_sol", "whale_sell_sol", "skill_buy", "skill_sell"]


def _agg_meta_key_ver(spec: EvmChainSpec) -> tuple[str, int]:
    return ("fly_rh_agg", RH_AGG_VERSION) if spec.chain == "rh" else ("fly_evm_agg", EVM_AGG_VERSION)


def aggregate(spec: EvmChainSpec, d: date, *, mat_dir=None) -> int:
    _, _, d_mat, _ = wallet_skill.dirs(spec)
    mat_dir = mat_dir or d_mat
    t0 = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
    skill = wallet_skill.table_for(spec, d)
    with transaction() as conn:
        rows = minutes.aggregate(conn, spec, t0, t0 + 86400, skill)
    recs = [{"mint": r[0], "ts": r[1], "open": r[5], "high": r[6], "low": r[7], "close": r[8], "buy_sol": r[11], "sell_sol": r[12], "n_buys": r[13],
             "n_sells": r[14], "n_traders": r[15], "resq_sol": r[16], "fee_rate": r[18], "n_buyers": r[19], "wash_sol": r[20], "wash_buy_sol": r[21],
             "top_sell_sol": r[22], "insider_sell_sol": r[23], "skill_buy": r[24],
             "buy_sq_sol": r[25], "sell_sq_sol": r[26], "whale_buy_sol": r[27], "whale_sell_sol": r[28], "skill_sell": r[29]} for r in rows]
    mat_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("mint", pa.string()), ("ts", pa.timestamp("us", tz="UTC"))]
                       + [(c, pa.float64()) for c in AGG_COLS[2:-2]]
                       + [("skill_buy", pa.list_(pa.float64())), ("skill_sell", pa.list_(pa.float64()))])
    agg_key, agg_ver = _agg_meta_key_ver(spec)
    t = pa.Table.from_pylist(recs, schema=schema).replace_schema_metadata({
        b"fly_version": str(mature.AGG_VERSION).encode(), b"fly_chain": spec.chain.encode(),
        agg_key.encode(): str(agg_ver).encode(), b"fly_skill": wallet_skill.skill_version(spec).encode(),
    })
    tmp = mat_dir / f"{d.isoformat()}.parquet.tmp"; pq.write_table(t, tmp, compression="zstd"); tmp.replace(mat_dir / f"{d.isoformat()}.parquet")
    return len(recs)


def _meta_extra(spec: EvmChainSpec) -> tuple[dict, dict, dict]:
    k = spec.k()
    m_tbl, mn_tbl, s_tbl = spec.t("meta"), spec.t("minutes"), spec.t("swaps")
    if spec.chain == "rh":
        with transaction() as conn:
            g = conn.execute(f"SELECT mint, graduated_at, supply FROM {m_tbl}").fetchall()
        grads = {r["mint"]: r["graduated_at"] for r in g}
        extra = {m: {"ec_size": 0.1 * k, "pool_fee": spec.hook_fee()} for m in grads}
        return grads, {r["mint"]: float(r["supply"]) if r["supply"] else 1e9 for r in g}, extra
    with transaction() as conn:
        g = conn.execute(
            f"SELECT m.mint, m.graduated_at, m.supply, COALESCE(sw.fee_frac, mf.fee_rate) AS launch_fee_rate "
            f"FROM {m_tbl} m "
            f"LEFT JOIN LATERAL ("
            f"  SELECT s.fee_frac FROM {s_tbl} s "
            f"  WHERE s.token = m.mint AND NOT s.is_anti_snipe AND s.fee_frac IS NOT NULL "
            f"    AND m.graduated_at IS NOT NULL AND s.ts <= m.graduated_at "
            f"  ORDER BY s.ts DESC, s.block DESC, s.log_index DESC LIMIT 1"
            f") sw ON true "
            f"LEFT JOIN LATERAL ("
            f"  SELECT mn.fee_rate FROM {mn_tbl} mn "
            f"  WHERE mn.mint = m.mint AND mn.fee_rate IS NOT NULL "
            f"    AND m.graduated_at IS NOT NULL AND mn.ts <= m.graduated_at "
            f"  ORDER BY mn.ts DESC LIMIT 1"
            f") mf ON true"
        ).fetchall()
    grads = {r["mint"]: r["graduated_at"] for r in g}
    extra = {}
    for r in g:
        raw_fr = r["launch_fee_rate"]
        fr = float(raw_fr) if (raw_fr is not None and math.isfinite(float(raw_fr)) and float(raw_fr) > 0) else None
        extra[r["mint"]] = {"ec_size": 0.1 * k, "pool_fee": fr if fr is not None else spec.hook_fee()}
    return grads, {r["mint"]: float(r["supply"]) if r["supply"] else 1e9 for r in g}, extra


def _quiet() -> None:
    from ..agent import live_first
    while not live_first.mid_minute():
        time.sleep(1.0)


def build_day(spec: EvmChainSpec, d: date, meta: tuple | None = None, *, mat_dir=None, feat_dir=None) -> int:
    _, _, d_mat, d_feat = wallet_skill.dirs(spec)
    mat_dir = mat_dir or d_mat; feat_dir = feat_dir or d_feat
    grads, supplies, extra = meta if meta is not None else _meta_extra(spec)
    agg_key, agg_ver = _agg_meta_key_ver(spec)
    return mature.build_day(d, grads=grads, supplies=supplies, src_dir=mat_dir, out_dir=feat_dir,
                            program_label=spec.market.program_label, meta_extra=extra,
                            extra_md={"fly_chain": spec.chain, agg_key: agg_ver},
                            unit_scale=1.0 / spec.k())


def part_current(spec: EvmChainSpec, path, *, src_dir=None) -> bool:
    eff_src = src_dir if src_dir is not None else wallet_skill.dirs(spec)[2]
    if not mature.part_current(path, src_dir=eff_src):
        return False
    md = pq.read_schema(path).metadata or {}
    agg_key, agg_ver = _agg_meta_key_ver(spec)
    return md.get(b"fly_chain") == spec.chain.encode() and int(md.get(agg_key.encode(), b"0")) == agg_ver


def complete_through(spec: EvmChainSpec) -> date | None:
    with transaction() as conn:
        r = conn.execute(f"SELECT detail FROM {spec.t('scan')} WHERE name = %s", (f"{spec.chain}_minutes",)).fetchone()
    t = ((r["detail"] or {}) if r else {}).get("through")
    if not t:
        return None
    return datetime.fromtimestamp(int(t), timezone.utc).date() - timedelta(days=1)


def run_once(spec: EvmChainSpec, max_days: int = 3) -> dict:
    _, _, mat_dir, feat_dir = wallet_skill.dirs(spec)
    last = complete_through(spec)
    if last is None:
        return {"days": 0}
    d = date.fromisoformat(spec.start_day()); done = 0; out = {}; meta = None
    while d <= last and done < max_days:
        part = feat_dir / d.isoformat() / "part.parquet"; agg = mat_dir / f"{d.isoformat()}.parquet"
        if not agg.exists() or not part_current(spec, part):
            wallet_skill.write_table(spec, d)
            n_agg = aggregate(spec, d)
            if n_agg and meta is None:
                _quiet(); meta = _meta_extra(spec)
            n_part = build_day(spec, d, meta) if n_agg else 0
            wallet_skill.build_wallet_day(spec, d - timedelta(days=1))
            out[d.isoformat()] = {"minutes": n_agg, "rows": n_part}; done += 1
        d += timedelta(days=1)
    return {"days": done, "built": out}


def due(spec: EvmChainSpec, days: int = 3) -> bool:
    _, _, mat_dir, feat_dir = wallet_skill.dirs(spec)
    last = complete_through(spec)
    if last is None:
        return False
    first = date.fromisoformat(spec.start_day())
    for i in range(days):
        d = last - timedelta(days=i)
        if d < first:
            break
        if not (mat_dir / f"{d.isoformat()}.parquet").exists() or not part_current(spec, feat_dir / d.isoformat() / "part.parquet"):
            return True
    return False


def run_locked(spec: EvmChainSpec, max_days: int = 3) -> dict:
    _, _, mat_dir, _ = wallet_skill.dirs(spec)
    mat_dir.mkdir(parents=True, exist_ok=True)
    with open(mat_dir / f".{spec.chain}_build.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"days": 0, "busy": True}
        return run_once(spec, max_days)
