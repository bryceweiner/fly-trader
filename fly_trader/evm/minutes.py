"""Per-minute OHLCV, liquidity, wallet-flow, and causal fee aggregator for any EVM chain spec (``<prefix>minutes``)."""
from __future__ import annotations

import json
import statistics
from collections import deque
from datetime import datetime, timezone

from ..db.connection import transaction
from ..train.flow import minute_wallet_cols
from . import prices
from .spec import EvmChainSpec

RESQ_BAND_SOL = (0.001, 100000.0)
PRICE_BAND = 50.0
REF_LEGS = 200
GRACE_S = 2


class _Row:
    __slots__ = ("pool", "asset", "cls", "open", "high", "low", "close", "close_q", "base", "buy", "sell", "nb", "ns", "traders", "wallets",
                 "resq_nat", "resq_q", "fee_w", "fee_v")

    def __init__(self, pool, asset, cls, base):
        self.pool, self.asset, self.cls, self.base = pool, asset, cls, base
        self.open = None; self.high = -1e308; self.low = 1e308; self.close = None; self.close_q = None
        self.buy = self.sell = 0.0; self.nb = self.ns = 0; self.traders = set(); self.wallets: dict[str, list[float]] = {}
        self.resq_nat = self.resq_q = None; self.fee_w = 0.0; self.fee_v = 0.0


def aggregate(conn, spec: EvmChainSpec, t0: int, t1: int, skill: dict | None = None,
              quote_asset: str | None = None, tokens: list[str] | None = None) -> list[tuple]:
    k = spec.k(); lo_band, hi_band = RESQ_BAND_SOL[0] * k, RESQ_BAND_SOL[1] * k
    day0 = (t0 // 86400) * 86400
    s_tbl, p_tbl, a_tbl, i_tbl = spec.t("swaps"), spec.t("pools"), spec.t("assets"), spec.t("insiders")
    is_rh = (spec.chain == "rh")
    fee_sel = (
        "CASE WHEN s.fee_v = 2 OR s.fee_frac IS NULL OR s.fee_frac >= 1 THEN s.fee_frac ELSE s.fee_frac / (1 - s.fee_frac) END AS fee_frac, false AS is_anti_snipe"
        if is_rh
        else "s.fee_frac, s.is_anti_snipe"
    )
    pool_sel = f"p.{spec.lp_col} OR p.indexed" if is_rh else "p.indexed"
    swaps = conn.execute(
        f"SELECT s.ts, s.token, s.pool_id, s.trader, s.side, s.quote_raw, s.price_q, s.resq_q, {fee_sel}, "
        f"p.quote_asset, a.decimals AS qdec, a.class AS cls "
        f"FROM {s_tbl} s JOIN {p_tbl} p ON p.pool_id = s.pool_id JOIN {a_tbl} a ON a.asset = p.quote_asset "
        f"WHERE s.ts >= to_timestamp(%(t0)s) AND s.ts < to_timestamp(%(t1)s) AND (%(qa)s::text IS NULL OR p.quote_asset = %(qa)s) "
        f"AND (CASE WHEN %(toks)s::text[] IS NULL THEN ({pool_sel}) ELSE s.token = ANY(%(toks)s::text[]) END) "
        f"ORDER BY s.ts, s.block, s.log_index",
        {"t0": t0, "t1": t1, "qa": quote_asset, "toks": tokens}).fetchall()
    insiders: dict[str, frozenset] = {}
    base_cache: dict[tuple, tuple] = {}
    ref: dict[str, deque] = {}
    first_day = sorted({(s["token"], s["pool_id"]) for s in swaps if s["ts"].timestamp() < day0 + 86400})
    if first_day and t0 > day0:
        for h in conn.execute(
                f"SELECT u.pool_id, h.price_q FROM unnest(%s::text[], %s::text[]) AS u(token, pool_id) CROSS JOIN LATERAL ("
                f"SELECT s.price_q, s.ts, s.block, s.log_index FROM {s_tbl} s WHERE s.token = u.token AND s.pool_id = u.pool_id "
                f"AND s.ts >= to_timestamp(%s) AND s.ts < to_timestamp(%s) AND s.price_q > 0 "
                f"ORDER BY s.ts DESC, s.block DESC, s.log_index DESC LIMIT %s) h ORDER BY u.pool_id, h.ts, h.block, h.log_index",
                ([t for t, _ in first_day], [p for _, p in first_day], day0, t0, REF_LEGS)).fetchall():
            ref.setdefault(h["pool_id"], deque(maxlen=REF_LEGS)).append(float(h["price_q"]))
    rows: dict[tuple, _Row] = {}
    for s in swaps:
        ts = s["ts"].timestamp()
        p = float(s["price_q"] or 0.0)
        if p <= 0:
            continue
        dq = ref.setdefault(s["pool_id"], deque(maxlen=REF_LEGS))
        ok = not dq or (statistics.median(dq) / PRICE_BAND <= p <= statistics.median(dq) * PRICE_BAND)
        if not ok:
            continue
        dq.append(p)
        m = int(ts // 60) * 60
        key_b = (s["quote_asset"], m)
        if key_b not in base_cache:
            base_cache[key_b] = prices.base_native(conn, spec, s["quote_asset"], datetime.fromtimestamp(m + 59, timezone.utc))
        base, _stale = base_cache[key_b]
        if base is None:
            continue
        resq_nat = float(s["resq_q"] or 0.0) * base
        if not (lo_band <= resq_nat <= hi_band):
            continue
        r = rows.get((s["token"], m, s["pool_id"]))
        if r is None:
            r = rows[(s["token"], m, s["pool_id"])] = _Row(s["pool_id"], s["quote_asset"], s["cls"], base)
        pe = p * base
        r.open = pe if r.open is None else r.open; r.high = max(r.high, pe); r.low = min(r.low, pe); r.close = pe; r.close_q = p
        vol = float(s["quote_raw"] or 0) / 10 ** int(s["qdec"]) * base
        if s["side"] > 0:
            r.buy += vol; r.nb += 1
        else:
            r.sell += vol; r.ns += 1
        if s["trader"]:
            r.traders.add(s["trader"]); r.wallets.setdefault(s["trader"], [0.0, 0.0])[0 if s["side"] > 0 else 1] += vol
        r.resq_nat, r.resq_q = resq_nat, float(s["resq_q"] or 0.0)
        # Never let an anti-snipe buy premium distort the steady-state minute fee_rate
        if s["fee_frac"] is not None and not s.get("is_anti_snipe"):
            r.fee_w += float(s["fee_frac"]) * vol; r.fee_v += vol
    best: dict[tuple, _Row] = {}
    for (mint, m, _pool), r in rows.items():
        b = best.get((mint, m))
        if b is None or (r.nb + r.ns, r.buy + r.sell) > (b.nb + b.ns, b.buy + b.sell):
            best[(mint, m)] = r
    out = []
    for (mint, m), r in sorted(best.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if mint not in insiders:
            insiders[mint] = frozenset(x["wallet"] for x in conn.execute(f"SELECT wallet FROM {i_tbl} WHERE mint = %s", (mint,)).fetchall())
        wc = minute_wallet_cols(r.wallets, insiders[mint], skill, whale_sol=2.0 * k)
        out.append((mint, datetime.fromtimestamp(m, timezone.utc), r.pool, r.asset, r.cls, r.open, r.high, r.low, r.close, r.close_q, r.base, r.buy, r.sell,
                    r.nb, r.ns, len(r.traders), r.resq_nat, r.resq_q, (r.fee_w / r.fee_v) if r.fee_v > 0 else None,
                    wc["n_buyers"], wc["wash_sol"], wc["wash_buy_sol"], wc["top_sell_sol"], wc["insider_sell_sol"], wc["skill_buy"],
                    wc["buy_sq_sol"], wc["sell_sq_sol"], wc["whale_buy_sol"], wc["whale_sell_sol"], wc["skill_sell"]))
    return out


def write(conn, spec: EvmChainSpec, rows: list[tuple]) -> int:
    if rows:
        tbl = spec.t("minutes"); u = spec.u
        conn.cursor().executemany(
            f"INSERT INTO {tbl} (mint, ts, pool_id, quote_asset, quote_class, open, high, low, close, close_q, base_{u}, buy_{u}, sell_{u}, n_buys, n_sells, "
            f"n_traders, resq_{u}, resq_q, fee_rate, n_buyers, wash_{u}, wash_buy_{u}, top_sell_{u}, insider_sell_{u}, skill_buy, "
            f"buy_sq_{u}, sell_sq_{u}, whale_buy_{u}, whale_sell_{u}, skill_sell, fee_v) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,2) ON CONFLICT (mint, ts) DO UPDATE SET fee_v = 2, "
            f"pool_id = EXCLUDED.pool_id, open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low, close = EXCLUDED.close, close_q = EXCLUDED.close_q, "
            f"base_{u} = EXCLUDED.base_{u}, buy_{u} = EXCLUDED.buy_{u}, sell_{u} = EXCLUDED.sell_{u}, n_buys = EXCLUDED.n_buys, n_sells = EXCLUDED.n_sells, "
            f"n_traders = EXCLUDED.n_traders, resq_{u} = EXCLUDED.resq_{u}, resq_q = EXCLUDED.resq_q, fee_rate = EXCLUDED.fee_rate, n_buyers = EXCLUDED.n_buyers, "
            f"wash_{u} = EXCLUDED.wash_{u}, wash_buy_{u} = EXCLUDED.wash_buy_{u}, top_sell_{u} = EXCLUDED.top_sell_{u}, insider_sell_{u} = EXCLUDED.insider_sell_{u}, "
            f"skill_buy = EXCLUDED.skill_buy, buy_sq_{u} = EXCLUDED.buy_sq_{u}, sell_sq_{u} = EXCLUDED.sell_sq_{u}, "
            f"whale_buy_{u} = EXCLUDED.whale_buy_{u}, whale_sell_{u} = EXCLUDED.whale_sell_{u}, skill_sell = EXCLUDED.skill_sell, "
            f"revised = {tbl}.revised OR ({tbl}.close IS DISTINCT FROM EXCLUDED.close)", rows)
    return len(rows)


def indexed_through_s(conn, rpc, spec: EvmChainSpec) -> float | None:
    r = conn.execute(f"SELECT block FROM {spec.t('scan')} WHERE name = %s", (spec.cursor_name,)).fetchone()
    if not r or int(r["block"]) <= 0:
        return None
    b = rpc.block(int(r["block"]))
    return float(int(b["timestamp"], 16)) if b else None


def run_once(spec: EvmChainSpec, rpc, skill: dict | None = None, max_minutes: int = 240) -> dict:
    s_tbl = spec.t("scan"); sw_tbl = spec.t("swaps"); cur_name = f"{spec.chain}_minutes"
    with transaction() as conn:
        top = indexed_through_s(conn, rpc, spec)
        st = conn.execute(f"SELECT detail FROM {s_tbl} WHERE name = %s", (cur_name,)).fetchone()
        if top is None:
            return {"minutes": 0}
        bound = int((top - GRACE_S) // 60) * 60
        done = int(((st["detail"] or {}) if st else {}).get("through") or 0)
        if not done:
            first = conn.execute(f"SELECT min(ts) AS t FROM {sw_tbl}").fetchone()["t"]
            if first is None:
                return {"minutes": 0}
            done = int(first.timestamp() // 60) * 60
        t1 = min(bound, done + max_minutes * 60)
        if t1 <= done:
            return {"minutes": 0, "through": done}
        n = write(conn, spec, aggregate(conn, spec, done, t1, skill))
        conn.execute(f"INSERT INTO {s_tbl} (name, block, detail) VALUES (%s, 0, %s) ON CONFLICT (name) DO UPDATE SET detail = EXCLUDED.detail, updated_at = now()",
                     (cur_name, json.dumps({"through": t1})))
        conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                     (spec.market.stream_status_key, json.dumps({"flushed_through": datetime.fromtimestamp(t1 - 60, timezone.utc).isoformat(), "rows": n})))
    from ..agent import live_first
    live_first.minute_published()
    return {"minutes": (t1 - done) // 60, "rows": n, "through": t1}
