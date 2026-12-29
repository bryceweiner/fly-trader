"""Plain Uniswap v4 pool discovery, contract safety checking, and historical backfill for any EVM chain spec."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

from ..db.connection import transaction
from ..chain.evm import EvmRpc, EvmRpcError
from . import index, meta, minutes, prices, scan, templates, token_check, univ4, v4, wallet_skill
from .rpc import EvmChainRpc, _rate_limited, logs_rpc
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
ZERO = "0x" + "00" * 20
DYNAMIC_FEE = 0x800000
BUCKET_S = 900
MIN_SWAPS = 5
RECHECK_S = 900.0
FORGET_S = 86400.0
KEEP_SWAPS = 200_000
SLOT_TIMEOUT_S = 5.0
MAX_ATTEMPTS = 5
HISTORY_CHUNK = 100_000
KEYS_STEP = 2_000_000

_STATES: dict[str, dict] = {}


def _st(spec: EvmChainSpec) -> dict:
    return _STATES.setdefault(spec.chain, {"inits": [], "swaps": [], "act": {}, "known": set(), "seen": {}, "rpc": None})


class SlotOver(RuntimeError):
    pass


class SlotRpc(EvmChainRpc):
    def __init__(self, spec: EvmChainSpec, url: str):
        super().__init__(spec, url=url, service=f"{spec.chain}_v4", timeout=SLOT_TIMEOUT_S)
        self.deadline = 0.0

    def _guard(self, what: str, fn):
        if time.time() > self.deadline:
            raise SlotOver(f"slot ended before {what}")
        try:
            return fn()
        except EvmRpcError as e:
            if _rate_limited(e) or "Timeout" in str(e):
                raise SlotOver(f"{what}: {str(e)[:120]}") from None
            raise

    def call(self, method: str, params: list | None = None):
        return self._guard(method, lambda: EvmRpc.call(self, method, params))

    def batch(self, calls: list[tuple[str, list]]) -> list:
        return self._guard("a batch", lambda: self._batch(calls))


def slot_rpc(spec: EvmChainSpec, deadline: float) -> SlotRpc:
    s = _st(spec)
    if s["rpc"] is None:
        s["rpc"] = SlotRpc(spec, spec.rpc_url_logs() or spec.rpc_url())
    s["rpc"].deadline = deadline
    return s["rpc"]


def quote_ok_v4(spec: EvmChainSpec, asset: str) -> bool:
    a = asset.lower()
    return a in (ZERO, spec.wrapped_native()) or a in spec.v4_quotes()


def hook_ok(spec: EvmChainSpec, hooks: str | None) -> bool:
    h = (hooks or ZERO).lower()
    return h == ZERO or h in spec.v4_hooks()


def classify(spec: EvmChainSpec, key: dict, assets: dict[str, dict], lp_tokens: dict[str, str]) -> dict | None:
    c0, c1 = key["currency0"].lower(), key["currency1"].lower(); hooks = (key.get("hooks") or ZERO).lower()
    if spec.adapter is not None:
        lp_hooks = {a.lower() for a in spec.adapter.launchpad_addresses()}
        if hooks in lp_hooks:
            return None
    if not hook_ok(spec, hooks):
        return None
    for tok, q in ((c0, c1), (c1, c0)):
        if lp_tokens.get(tok) == "graduated" and q not in lp_tokens and (q in (ZERO, spec.wrapped_native()) or (assets.get(q) or {}).get("priced")):
            return {"token": tok, "quote": q, "kind": f"{spec.launchpad_kind}_other"}
    if c0 in lp_tokens or c1 in lp_tokens:
        return None
    q0, q1 = quote_ok_v4(spec, c0), quote_ok_v4(spec, c1)
    if q0 == q1:
        return None
    q, tok = (c0, c1) if q0 else (c1, c0)
    if tok in assets or tok == spec.wrapped_native():
        return None
    return {"token": tok, "quote": q, "kind": "v4"}


def floors(spec: EvmChainSpec) -> tuple[float, float]:
    from ..train.decisions import MIN_RESQ_SOL, MIN_VOL_15M_SOL
    k = spec.k()
    return MIN_RESQ_SOL * k, MIN_VOL_15M_SOL * k


def note(spec: EvmChainSpec, logs: list[dict]) -> None:
    """Keep PoolManager Initialize and Swap logs from a live pass for mid-minute processing."""
    s = _st(spec); pm = spec.pool_manager(); init_t, swap_t = v4.TOPIC["Initialize"], v4.TOPIC["Swap"]
    for g in logs:
        if g["address"].lower() != pm or not g.get("topics"):
            continue
        t0 = g["topics"][0].lower()
        if t0 == init_t:
            s["inits"].append(g)
        elif t0 == swap_t:
            s["swaps"].append(g)
    if len(s["swaps"]) > KEEP_SWAPS:
        s["swaps"] = s["swaps"][-KEEP_SWAPS:]


def _ingest_inits(conn, spec: EvmChainSpec, logs: list[dict], rpc=None) -> int:
    if not logs:
        return 0
    evs = [ev for ev in (v4.decode(g) for g in logs) if ev and ev["event"] == "Initialize"]
    if not evs:
        return 0
    if rpc is not None and any(not e.get("ts") for e in evs):
        index.fill_timestamps(rpc, evs, min(e["block"] for e in evs), max(e["block"] for e in evs))
    rows = []
    for ev in evs:
        ts = datetime.fromtimestamp(ev["ts"], timezone.utc) if ev.get("ts") else None
        rows.append((ev["pool_id"], ev["currency0"], ev["currency1"], ev["fee"], ev["tick_spacing"],
                     ev["hooks"] if ev["hooks"] != ZERO else None, ev["block"], ts, ev["tx_hash"], ev["sqrt_price_x96"], ev["tick"]))
    if rows:
        conn.cursor().executemany(
            f"INSERT INTO {spec.t('v4_keys')} (pool_id, currency0, currency1, fee, tick_spacing, hooks, init_block, init_ts, init_tx, sqrt_price_x96, tick) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (pool_id) DO NOTHING", rows)
    return len(rows)


def _record_swaps(spec: EvmChainSpec, logs: list[dict]) -> None:
    s = _st(spec); act = s["act"]; known = s["known"]
    for g in logs:
        ev = v4.decode(g)
        if not ev or ev["event"] != "Swap" or ev["pool_id"] in known:
            continue
        ts = float(ev.get("ts") or time.time()); bkt = int(ts // BUCKET_S)
        a0, a1 = abs(ev["amount0"]), abs(ev["amount1"])
        row = act.get(ev["pool_id"])
        if row is None:
            act[ev["pool_id"]] = [bkt, 1, a0, a1, 0, 0, 0, ev["sqrt_price_x96"], ev["liquidity"], ts]
        elif row[0] == bkt:
            row[1] += 1; row[2] += a0; row[3] += a1; row[7] = ev["sqrt_price_x96"]; row[8] = ev["liquidity"]; row[9] = ts
        elif row[0] == bkt - 1:
            act[ev["pool_id"]] = [bkt, 1, a0, a1, row[1], row[2], row[3], ev["sqrt_price_x96"], ev["liquidity"], ts]
        else:
            act[ev["pool_id"]] = [bkt, 1, a0, a1, 0, 0, 0, ev["sqrt_price_x96"], ev["liquidity"], ts]


def _activity(row: list, bkt: int) -> tuple[int, int, int]:
    cur = row[0] >= bkt - 1; prev = row[0] - 1 >= bkt - 1
    n = (row[1] if cur else 0) + (row[4] if prev else 0)
    a0 = max(row[2] if cur else 0, row[5] if prev else 0)
    a1 = max(row[3] if cur else 0, row[6] if prev else 0)
    return n, a0, a1


def _register_candidates(conn, spec: EvmChainSpec) -> int:
    s = _st(spec); now = time.time(); bkt = int(now // BUCKET_S)
    resq_floor, vol_floor = floors(spec)
    p_tbl, k_tbl, a_tbl, t_tbl, v4_tbl = spec.t("pools"), spec.t("v4_keys"), spec.t("assets"), spec.t("tokens"), spec.t("v4_tokens")
    if not s["known"]:
        s["known"].update(r["pool_id"] for r in conn.execute(f"SELECT pool_id FROM {p_tbl}").fetchall())
    cands = [pid for pid, row in list(s["act"].items())
             if pid not in s["known"] and now >= s["seen"].get(pid, 0.0) and _activity(row, bkt)[0] >= MIN_SWAPS]
    if not cands:
        return 0
    keys = {r["pool_id"]: dict(r) for r in conn.execute(f"SELECT * FROM {k_tbl} WHERE pool_id = ANY(%s)", (cands,)).fetchall()}
    assets = {r["asset"]: {"decimals": int(r["decimals"]), "priced": r["class"] == spec.native_class or r["ref_path"] is not None}
              for r in conn.execute(f"SELECT asset, decimals, class, ref_path FROM {a_tbl}").fetchall()}
    lp_tokens = {r["token"]: r["status"] for r in conn.execute(f"SELECT token, status FROM {t_tbl}").fetchall()}
    n_reg = 0
    for pid in cands:
        k = keys.get(pid)
        if k is None:
            s["seen"][pid] = now + RECHECK_S; continue
        cls = classify(spec, k, assets, lp_tokens)
        if cls is None:
            s["seen"][pid] = now + FORGET_S; continue
        q = cls["quote"]; tok = cls["token"]; ti0 = tok == k["currency0"].lower()
        qdec = 18 if q in (ZERO, spec.wrapped_native()) else (assets.get(q) or {}).get("decimals", 18)
        base, _ = prices.base_native(conn, spec, q, datetime.now(timezone.utc))
        if base is None:
            s["seen"][pid] = now + RECHECK_S; continue
        row = s["act"][pid]; n_sw, a0, a1 = _activity(row, bkt)
        q_vol = (a1 if ti0 else a0) / (10 ** qdec) * base
        resq_nat = v4.quote_reserve(int(row[7]), int(row[8]), ti0, qdec) * base
        if resq_nat < resq_floor or q_vol < vol_floor:
            s["seen"][pid] = now + RECHECK_S; continue
        lp_fee = None if (k["fee"] or 0) == DYNAMIC_FEE else float(k["fee"] or 0) / 1e6
        conn.execute(
            f"INSERT INTO {p_tbl} (pool_id, token, currency0, currency1, token_is_0, fee, tick_spacing, hooks, quote_asset, init_block, init_ts, init_tx, "
            "is_launchpad, kind, indexed, lp_fee, swaps_seen, last_swap_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,false,%s,false,%s,%s,now()) ON CONFLICT (pool_id) DO NOTHING",
            (pid, tok, k["currency0"], k["currency1"], ti0, k["fee"], k["tick_spacing"], k["hooks"] or ZERO, q, k["init_block"], k["init_ts"],
             k["init_tx"], cls["kind"], lp_fee, n_sw))
        if cls["kind"] == "v4":
            conn.execute(f"INSERT INTO {v4_tbl} (token, first_pool, first_block, first_ts, quote_asset) VALUES (%s,%s,%s,%s,%s) ON CONFLICT (token) DO NOTHING",
                         (tok, pid, k["init_block"], k["init_ts"], q))
        else:
            # Launchpad coin's secondary pool: go live immediately
            cur = conn.execute(f"SELECT block FROM {spec.t('scan')} WHERE name = %s", (spec.cursor_name,)).fetchone()
            live_from = int(cur["block"]) + 1 if cur else 0
            conn.execute(f"UPDATE {p_tbl} SET indexed = true, live_from = %s WHERE pool_id = %s", (live_from, pid))
        s["known"].add(pid); n_reg += 1
    return n_reg


def _run_checks(spec: EvmChainSpec, deadline: float) -> int:
    v4_tbl, p_tbl, k_tbl, a_tbl = spec.t("v4_tokens"), spec.t("pools"), spec.t("v4_keys"), spec.t("assets")
    with transaction() as conn:
        todo = conn.execute(
            f"SELECT v.token, v.first_pool, v.first_block, v.quote_asset, v.creator AS known_creator, "
            f"k.init_tx, k.currency0, k.currency1, k.fee, k.tick_spacing, k.hooks, a.decimals AS qdec "
            f"FROM {v4_tbl} v "
            f"LEFT JOIN {k_tbl} k ON k.pool_id = v.first_pool "
            f"LEFT JOIN {a_tbl} a ON a.asset = v.quote_asset "
            f"LEFT JOIN {p_tbl} p ON p.token = v.token "
            f"WHERE v.status = 'pending' AND v.attempts < %s "
            f"ORDER BY COALESCE(p.swaps_seen, 0) DESC LIMIT %s",
            (MAX_ATTEMPTS, spec.v4_checks_per_slot()),
        ).fetchall()
    if not todo:
        return 0
    rpc = slot_rpc(spec, deadline); checked = 0; pm = spec.pool_manager(); quoter = spec.v4_quoter()
    for r in todo:
        tok = r["token"]
        try:
            pk = None
            if (r.get("currency0") and r.get("currency1") and r.get("fee") is not None
                    and r.get("tick_spacing") is not None and r.get("quote_asset")):
                try:
                    pk = univ4.pool_key(r["currency0"], r["currency1"], int(r["fee"]), int(r["tick_spacing"]), r.get("hooks") or ZERO)
                except ValueError:
                    pk = None
            qa = (r.get("quote_asset") or ZERO).lower()
            qdec = 18 if qa in (ZERO, spec.wrapped_native()) else r.get("qdec")
            probe_in = token_check.probe_amount_for_decimals(qdec)
            res = token_check.check(
                rpc, tok, extra_majors=spec.extra_majors,
                pool_key=pk, quoter=quoter, quote_asset=r.get("quote_asset"),
                holder=pm, amount_in=probe_in,
            )
            if not r.get("init_tx"):
                ok = False; reason = "missing pool init_tx: cannot verify creator safety"; creator = None
            else:
                tx = rpc.tx_by_hash(r["init_tx"])
                if tx is None:
                    raise RuntimeError(f"init_tx {r['init_tx']} not found for {tok}")
                creator = ((tx or {}).get("from") or "").lower() or None
                ok = bool(res["ok"]); reason = res["reason"]
                if ok and spec.v4_require_template() and not templates.known(res.get("template")):
                    ok = False; reason = templates.DEVIATES
                if ok and (not creator or token_check.creator_can_move(
                    rpc, tok, creator, pm, deployer=r.get("known_creator"), owner=res.get("owner"),
                )):
                    ok = False; reason = "its creator can move holders' tokens without approval"
            with transaction() as conn:
                if ok:
                    index.ensure_asset(conn, rpc, spec, r["quote_asset"])
                    conn.execute(f"UPDATE {v4_tbl} SET status = 'ok', reason = %s, symbol = %s, name = %s, decimals = %s, supply_raw = %s, "
                                 "creator = %s, detail = %s, attempts = attempts + 1, checked_at = now() WHERE token = %s",
                                 (reason, res["symbol"], res["name"], res["decimals"], res["supply_raw"], creator, json.dumps(res, default=str), tok))
                    cur = conn.execute(f"SELECT block FROM {spec.t('scan')} WHERE name = %s", (spec.cursor_name,)).fetchone()
                    live_from = int(cur["block"]) + 1 if cur else 0
                    meta.write_v4(conn, spec, tok)
                    conn.execute(f"UPDATE {p_tbl} SET indexed = true, live_from = COALESCE(live_from, %s) WHERE token = %s AND NOT is_launchpad",
                                 (live_from, tok))
                else:
                    conn.execute(f"UPDATE {v4_tbl} SET status = 'refused', reason = %s, symbol = %s, name = %s, decimals = %s, creator = %s, detail = %s, "
                                 "attempts = attempts + 1, checked_at = now() WHERE token = %s",
                                 (reason, res["symbol"], res["name"], res["decimals"], creator, json.dumps(res, default=str), tok))
                    conn.execute(f"UPDATE {p_tbl} SET indexed = false WHERE token = %s AND NOT is_launchpad", (tok,))
            checked += 1
        except SlotOver:
            break
        except Exception as e:
            with transaction() as conn:
                conn.execute(f"UPDATE {v4_tbl} SET attempts = attempts + 1, reason = %s, "
                             f"status = CASE WHEN attempts + 1 >= %s THEN 'error' ELSE status END, checked_at = now() WHERE token = %s",
                             (str(e)[:200], MAX_ATTEMPTS, tok))
    return checked


def slot(spec: EvmChainSpec, deadline: float) -> dict:
    """Mid-minute plain-v4 slot: store Initialize keys, register busy pools, check pending contracts."""
    if not spec.v4_enabled():
        return {}
    s = _st(spec)
    inits, swaps = s["inits"], s["swaps"]; s["inits"], s["swaps"] = [], []
    _record_swaps(spec, swaps)
    rpc = slot_rpc(spec, deadline) if inits else None
    with transaction() as conn:
        n_inits = _ingest_inits(conn, spec, inits, rpc=rpc)
        n_reg = _register_candidates(conn, spec)
    n_chk = _run_checks(spec, deadline)
    return {"inits": n_inits, "registered": n_reg, "checked": n_chk}


def backfill_keys(spec: EvmChainSpec, rpc=None) -> int:
    """Import every PoolManager Initialize log since start_block into ``<prefix>v4_keys``."""
    rpc = rpc or logs_rpc(spec); head = rpc.block_number()
    cur_name = f"{spec.chain}_v4_keys"
    with transaction() as conn:
        at, _ = scan.cursor(conn, spec, cur_name, spec.start_block() - 1)
    total = 0; lo = max(at + 1, spec.start_block())
    while lo <= head:
        hi = min(head, lo + KEYS_STEP - 1)
        logs = index._get_logs(rpc, [spec.pool_manager()], lo, hi, [[v4.TOPIC["Initialize"]]])
        with transaction() as conn:
            total += _ingest_inits(conn, spec, logs, rpc=rpc)
            scan.set_cursor(conn, spec, cur_name, hi, KEYS_STEP)
        lo = hi + 1
    return total


def backfill_history(spec: EvmChainSpec, rpc=None) -> dict:
    """Backfill pre-``live_from`` swaps, recompute per-minute bars (never past the stream's minutes cursor), and
    populate ``own_dd60``/``own_max60`` outcomes for plain-v4 coins whose pool histories are complete."""
    rpc = rpc or logs_rpc(spec)
    p_tbl, s_tbl, m_tbl = spec.t("pools"), spec.t("scan"), spec.t("meta")
    min_cur_name = f"{spec.chain}_minutes"
    with transaction() as conn:
        pools = [dict(r) for r in conn.execute(
            f"SELECT pool_id, token, init_block, live_from, ready_through FROM {p_tbl} "
            "WHERE indexed AND NOT is_launchpad AND live_from IS NOT NULL "
            "AND (ready_through IS NULL OR ready_through < live_from - 1)"
        ).fetchall()]
    done = 0
    n_mins = 0
    for p in pools:
        lo = int(p["ready_through"]) + 1 if p["ready_through"] is not None else int(p["init_block"] or spec.start_block())
        end = int(p["live_from"]) - 1
        while lo <= end:
            hi = min(end, lo + HISTORY_CHUNK - 1)
            logs = index._get_logs(rpc, [spec.pool_manager()], lo, hi, [index.V4_TOPICS0, [p["pool_id"]]])
            with transaction() as conn:
                index.apply_v4(conn, rpc, spec, logs, [], pool_ids=[p["pool_id"]])
                evs = [e for e in (v4.decode(g) for g in logs) if e and e.get("ts")]
                if evs:
                    mr = conn.execute(f"SELECT detail FROM {s_tbl} WHERE name = %s", (min_cur_name,)).fetchone()
                    through = int(((mr["detail"] or {}) if mr else {}).get("through") or 0)
                    t0 = int(min(e["ts"] for e in evs) // 60) * 60
                    t1 = min(through, int(max(e["ts"] for e in evs) // 60) * 60 + 60)
                    d = t0 - t0 % 86400
                    while d < t1:
                        a, z = max(t0, d), min(t1, d + 86400)
                        if z > a:
                            sk = wallet_skill.table_for(spec, datetime.fromtimestamp(d, timezone.utc).date())
                            n_mins += minutes.write(conn, spec, minutes.aggregate(conn, spec, a, z, sk, tokens=[p["token"]]))
                        d += 86400
                conn.execute(f"UPDATE {p_tbl} SET ready_through = %s WHERE pool_id = %s", (hi, p["pool_id"]))
            lo = hi + 1
        done += 1
    n_outcomes = 0
    with transaction() as conn:
        mr = conn.execute(f"SELECT detail FROM {s_tbl} WHERE name = %s", (min_cur_name,)).fetchone()
        through = int(((mr["detail"] or {}) if mr else {}).get("through") or 0)
        due = conn.execute(
            f"SELECT m.mint, m.graduated_at FROM {m_tbl} m WHERE m.source = 'v4' AND m.own_dd60 IS NULL "
            f"AND m.graduated_at IS NOT NULL "
            f"AND m.graduated_at + interval '61 minutes' <= COALESCE(NULLIF(to_timestamp(%s), to_timestamp(0)), (SELECT max(ts) FROM {spec.t('minutes')})) "
            f"AND NOT EXISTS (SELECT 1 FROM {p_tbl} p WHERE p.token = m.mint AND p.indexed AND NOT p.is_launchpad "
            f"AND p.live_from IS NOT NULL AND coalesce(p.ready_through, p.init_block - 1) < p.live_from - 1)",
            (through,),
        ).fetchall()
        for r in due:
            o = meta.outcomes(conn, spec, r["mint"], r["graduated_at"])
            if o is not None:
                conn.execute(
                    f"UPDATE {m_tbl} SET own_dd60 = %s, own_max60 = %s, updated_at = now() WHERE mint = %s",
                    (o[0], o[1], r["mint"]),
                )
                n_outcomes += 1
    return {"pools": done, "minutes": n_mins, "outcomes": n_outcomes}


def backfill_main(spec: EvmChainSpec, *, keys: bool = True, history: bool = True) -> dict:
    rpc = logs_rpc(spec)
    out = {}
    if keys:
        out["keys"] = backfill_keys(spec, rpc)
    if history:
        out.update(backfill_history(spec, rpc))
    return out
