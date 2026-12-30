"""Plain Uniswap v4 pool discovery, contract safety checking, and historical backfill for any EVM chain spec.

Unified canonical implementation shared by Robinhood Chain (``fly_trader/rh/v4_universe.py``) and Elysium / future
EVM L2s (zero cross-chain drift).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone

from .. import config
from ..chain.evm import EvmRpc, EvmRpcError
from ..db.connection import transaction
from . import index, meta, minutes, prices, scan, templates, token_check, univ4, v4, wallet_skill
from .rpc import EvmChainRpc, _rate_limited, logs_rpc
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
ZERO = "0x" + "00" * 20
DYNAMIC_FEE = 0x800000          # a v4 pool's fee field with this flag: the LP fee is set per swap
BUCKET_S = 900                  # a pool's activity in 15-minute buckets, the volume floor's window
MIN_SWAPS = 5                   # swaps over the current and the previous bucket before a pool is looked at
RECHECK_S = 900.0               # a pool below the floors, or without a known key, is looked at again after this long
FORGET_S = 86400.0              # a pool that is no coin's pool (a hook, two quote assets): after this long
KEEP_SWAPS = 200_000            # swap logs kept between slots; older ones are dropped
SLOT_TIMEOUT_S = 5.0            # one RPC read of a slot
MAX_ATTEMPTS = 5                # contract checks of a coin before it is given up ('error')
RETEMPLATE_PER_SLOT = 25        # accepted coins whose template is read again per slot
HISTORY_CHUNK = 100_000         # backfill_main: blocks per history step
KEYS_STEP = 2_000_000           # backfill_main: blocks per key-import step
CREATOR_MOVES = "its creator can move holders' tokens without approval"

_STATES: dict[str, dict] = {}


def _st(spec: EvmChainSpec) -> dict:
    return _STATES.setdefault(
        spec.chain,
        {
            "stash": {"inits": [], "swaps": []},
            "act": {},
            "known": set(),
            "seen": {},
            "rpc": {"rpc": None},
            "retemplated": {"done": False},
        },
    )


def evict_pools(chain: str, pool_ids: list[str] | set[str]) -> None:
    """Remove reorged-out pool IDs from per-chain in-memory discovery caches."""
    st = _STATES.get(chain)
    if not st or not pool_ids:
        return
    for pid in pool_ids:
        p = str(pid).lower()
        st["known"].discard(p)
        st["known"].discard(pid)
        st["act"].pop(p, None)
        st["act"].pop(pid, None)
        st["seen"].pop(p, None)
        st["seen"].pop(pid, None)


class SlotOver(RuntimeError):
    """The slot's time is up, or the RPC refused a read: the rest waits for the next minute."""


class SlotRpc(EvmChainRpc):
    """The RPC for a slot's contract checks: each read once (no rate-limit waits), short timeout, none past deadline."""

    def __init__(self, spec: EvmChainSpec, url: str):
        super().__init__(spec, url=url, service=f"{spec.chain}_v4", timeout=SLOT_TIMEOUT_S)
        self.deadline = 0.0

    def _guard(self, what: str, fn):
        if time.time() > self.deadline:
            raise SlotOver(f"the slot ended before {what}")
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
    s = _st(spec)["rpc"]
    r = s["rpc"]
    if r is None:
        r = s["rpc"] = SlotRpc(spec, spec.rpc_url_logs() or spec.rpc_url())
    r.deadline = deadline
    return r


# ---------------------------------------------------------------- what qualifies
def quote_ok_v4(spec: EvmChainSpec, asset: str) -> bool:
    a = asset.lower()
    return a in (ZERO, spec.wrapped_native()) or a in spec.v4_quotes()


def hook_ok(spec: EvmChainSpec, hooks: str | None) -> bool:
    h = (hooks or ZERO).lower()
    return h == ZERO or h in spec.v4_hooks()


def _lp_hook_addrs(spec: EvmChainSpec) -> set[str]:
    if spec.adapter is None:
        return set()
    emitter, _ = spec.adapter.fee_emitter_and_topic()
    out = {a.lower() for a in spec.adapter.launchpad_addresses()}
    if emitter:
        out.add(emitter.lower())
    return out


def classify(spec: EvmChainSpec, key: dict, assets: dict[str, dict], lp_tokens: dict[str, str]) -> dict | None:
    c0, c1 = key["currency0"].lower(), key["currency1"].lower()
    hooks = (key.get("hooks") or ZERO).lower()
    if hooks in _lp_hook_addrs(spec) or not hook_ok(spec, hooks):
        return None
    wn = spec.wrapped_native()
    for tok, q in ((c0, c1), (c1, c0)):
        if lp_tokens.get(tok) == "graduated" and q not in lp_tokens and (q in (ZERO, wn) or (assets.get(q) or {}).get("priced")):
            return {"token": tok, "quote": q, "kind": f"{spec.launchpad_kind}_other"}
    if c0 in lp_tokens or c1 in lp_tokens:
        return None
    q0, q1 = quote_ok_v4(spec, c0), quote_ok_v4(spec, c1)
    if q0 == q1:
        return None
    q, tok = (c0, c1) if q0 else (c1, c0)
    if tok in assets or tok == wn:
        return None
    return {"token": tok, "quote": q, "kind": "v4"}


def floors(spec: EvmChainSpec) -> tuple[float, float]:
    from ..train.decisions import MIN_RESQ_SOL, MIN_VOL_15M_SOL
    k = spec.k()
    return MIN_RESQ_SOL * k, MIN_VOL_15M_SOL * k


def activity(a: list, bucket: int) -> tuple[int, int, int]:
    """(swaps, max |amount0|, max |amount1|) of a pool's buckets within the last half hour."""
    cur = a[0] >= bucket - 1
    prev = a[0] - 1 >= bucket - 1
    n = (a[1] if cur else 0) + (a[4] if prev else 0)
    return n, max(a[2] if cur else 0, a[5] if prev else 0), max(a[3] if cur else 0, a[6] if prev else 0)


def clears(spec: EvmChainSpec, a: list, bucket: int, token_is_0: bool, qdec: int, base: float) -> tuple[bool, float, float]:
    """(clears the floors, reserve native, best 15-minute volume native) from a pool's activity row."""
    _n, v0, v1 = activity(a, bucket)
    if not a[7] or not a[8]:
        return False, 0.0, 0.0
    resq = v4.quote_reserve(int(a[7]), int(a[8]), token_is_0, qdec) * base
    vol = (v1 if token_is_0 else v0) / (10 ** qdec) * base
    min_resq, min_vol = floors(spec)
    return resq >= min_resq and vol >= min_vol, resq, vol


# ---------------------------------------------------------------- stream pass and mid-minute slot
def note(spec: EvmChainSpec, logs: list[dict]) -> None:
    """Keep PoolManager Initialize and Swap logs from a live pass for mid-minute processing."""
    stash = _st(spec)["stash"]
    pm = spec.pool_manager()
    init_t, swap_t = v4.TOPIC["Initialize"], v4.TOPIC["Swap"]
    for g in logs:
        t = g.get("topics") or ()
        if not t or (g.get("address") or "").lower() != pm:
            continue
        t0 = t[0].lower()
        if t0 == swap_t:
            stash["swaps"].append(g)
        elif t0 == init_t:
            stash["inits"].append(g)
    if len(stash["swaps"]) > KEEP_SWAPS:
        del stash["swaps"][:len(stash["swaps"]) - KEEP_SWAPS]


def tally(spec: EvmChainSpec, swaps: list[dict], now: float) -> int:
    """Kept swap logs into each pool's 15-minute activity buckets; ignores out-of-order stale buckets & evicts idle pools."""
    act = _st(spec)["act"]
    n = 0
    for g in swaps:
        e = v4.decode(g)
        if not e or e["event"] != "Swap":
            continue
        ts = float(e.get("ts") or now)
        b = int(ts // BUCKET_S)
        a = act.get(e["pool_id"])
        if a is None:
            a = act[e["pool_id"]] = [b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
        if b > a[0]:
            a[4:7] = a[1:4] if b == a[0] + 1 else [0, 0, 0]
            a[0], a[1], a[2], a[3] = b, 0, 0, 0
        elif b < a[0]:
            continue
        a[1] += 1
        a[2] += abs(int(e["amount0"]))
        a[3] += abs(int(e["amount1"]))
        a[7], a[8], a[9], a[10] = e["sqrt_price_x96"], e["liquidity"], e["tick"], ts
        n += 1
    cut = int(now // BUCKET_S) - 1
    for pid in [p for p, a in act.items() if a[0] < cut]:
        del act[pid]
    return n


def save_keys(conn, rpc, spec: EvmChainSpec, inits: list[dict]) -> int:
    """Decoded Initialize events -> ``{p}v4_keys`` (excluding the chain's launchpad hook pools)."""
    lp_hooks = _lp_hook_addrs(spec)
    evs = [e for e in inits if (e.get("hooks") or ZERO).lower() not in lp_hooks]
    if not evs:
        return 0
    if rpc is not None and any(not e.get("ts") for e in evs):
        index.fill_timestamps(rpc, evs, min(e["block"] for e in evs), max(e["block"] for e in evs))
    conn.cursor().executemany(
        f"INSERT INTO {spec.t('v4_keys')} (pool_id, currency0, currency1, fee, tick_spacing, hooks, init_block, init_ts, init_tx, sqrt_price_x96, tick) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, to_timestamp(%s), %s, %s, %s) ON CONFLICT (pool_id) DO NOTHING",
        [
            (
                e["pool_id"], e["currency0"].lower(), e["currency1"].lower(), e.get("fee"), e.get("tick_spacing"),
                None if (e.get("hooks") or ZERO).lower() == ZERO else e["hooks"].lower(),
                e["block"], e.get("ts"), e.get("tx_hash"), e.get("sqrt_price_x96"), e.get("tick"),
            )
            for e in evs
        ],
    )
    return len(evs)


def _assets(conn, spec: EvmChainSpec) -> dict[str, dict]:
    return {
        r["asset"]: {"class": r["class"], "decimals": r["decimals"], "priced": r["class"] == spec.native_class or bool(r["has_path"])}
        for r in conn.execute(f"SELECT asset, class, decimals, ref_path IS NOT NULL AS has_path FROM {spec.t('assets')}").fetchall()
    }


def register(conn, spec: EvmChainSpec, key: dict, c: dict, swaps: int) -> None:
    """Insert a qualifying pool into ``{p}pools`` and a plain coin into ``{p}v4_tokens``."""
    tok = c["token"]
    fee = int(key.get("fee") or 0)
    a = _st(spec)["act"].get(key["pool_id"]) or [None] * 11
    k_tbl, v4_tbl, p_tbl = spec.t("v4_keys"), spec.t("v4_tokens"), spec.t("pools")
    lp_col = spec.lp_col
    if c["kind"] == "v4":
        first = conn.execute(
            f"SELECT pool_id, init_block, init_ts FROM {k_tbl} WHERE currency0 = %(t)s OR currency1 = %(t)s ORDER BY init_block LIMIT 1",
            {"t": tok},
        ).fetchone() or key
        conn.execute(
            f"INSERT INTO {v4_tbl} (token, first_pool, first_block, first_ts, quote_asset) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (token) DO NOTHING",
            (tok, first["pool_id"], first["init_block"], first["init_ts"], c["quote"]),
        )
    conn.execute(
        f"INSERT INTO {p_tbl} (pool_id, token, currency0, currency1, token_is_0, fee, tick_spacing, hooks, quote_asset, init_block, init_ts, {lp_col}, "
        "kind, indexed, lp_fee, init_tx, sqrt_price_x96, tick, swaps_seen, last_swap_at) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,false,%s,false,%s,%s,%s,%s,%s,to_timestamp(%s)) ON CONFLICT (pool_id) DO NOTHING",
        (
            key["pool_id"], tok, key["currency0"].lower(), key["currency1"].lower(), key["currency0"].lower() == tok,
            fee, key.get("tick_spacing"), (key.get("hooks") or ZERO).lower(), c["quote"], key["init_block"], key["init_ts"],
            c["kind"], None if fee & DYNAMIC_FEE else fee / 1e6, key.get("init_tx"),
            a[7] or key.get("sqrt_price_x96"), a[9] if a[9] is not None else key.get("tick"), swaps, a[10],
        ),
    )


def discover(conn, spec: EvmChainSpec, now: float) -> dict:
    """Register active pools that cleared the floors over the last half hour; evict expired ``seen`` entries."""
    st = _st(spec)
    act, known_set, seen = st["act"], st["known"], st["seen"]
    b = int(now // BUCKET_S)
    out = {"looked": 0, "registered": 0, "no_key": 0, "below_floors": 0, "not_coin_pools": 0}
    for pid in [p for p, when in seen.items() if when <= now]:
        del seen[pid]
    todo = [pid for pid, a in act.items() if pid not in known_set and pid not in seen and activity(a, b)[0] >= MIN_SWAPS]
    if not todo:
        return out
    p_tbl, k_tbl, t_tbl, a_tbl = spec.t("pools"), spec.t("v4_keys"), spec.t("tokens"), spec.t("assets")
    known = {r["pool_id"] for r in conn.execute(f"SELECT pool_id FROM {p_tbl} WHERE pool_id = ANY(%s)", (todo,)).fetchall()}
    known_set.update(known)
    todo = [p for p in todo if p not in known]
    if not todo:
        return out
    keys = {r["pool_id"]: dict(r) for r in conn.execute(f"SELECT * FROM {k_tbl} WHERE pool_id = ANY(%s)", (todo,)).fetchall()}
    side = sorted({k["currency0"] for k in keys.values()} | {k["currency1"] for k in keys.values()})
    lp_tokens = {r["token"]: r["status"] for r in conn.execute(f"SELECT token, status FROM {t_tbl} WHERE token = ANY(%s)", (side,)).fetchall()} if side else {}
    assets = _assets(conn, spec)
    at = datetime.fromtimestamp(now, timezone.utc)
    wn = spec.wrapped_native()
    for pid in todo:
        out["looked"] += 1
        k = keys.get(pid)
        if k is None:
            seen[pid] = now + RECHECK_S; out["no_key"] += 1; continue
        c = classify(spec, k, assets, lp_tokens)
        if c is None:
            seen[pid] = now + FORGET_S; out["not_coin_pools"] += 1; continue
        if c["quote"] == wn and c["quote"] not in assets:
            conn.execute(
                f"INSERT INTO {a_tbl} (asset, symbol, class, decimals) VALUES (%s, %s, %s, 18) ON CONFLICT (asset) DO NOTHING",
                (c["quote"], "W" + spec.market.unit, spec.native_class),
            )
            assets = _assets(conn, spec)
        qa = assets.get(c["quote"]) or ({"decimals": 18} if c["quote"] == ZERO else None)
        base = prices.base_native(conn, spec, c["quote"], at)[0] if qa else None
        if qa is None or base is None:
            seen[pid] = now + RECHECK_S; out["below_floors"] += 1; continue
        ti0 = k["currency0"].lower() == c["token"]
        ok, resq, vol = clears(spec, act[pid], b, ti0, int(qa["decimals"]), float(base))
        if not ok:
            seen[pid] = now + RECHECK_S; out["below_floors"] += 1; continue
        register(conn, spec, k, c, activity(act[pid], b)[0])
        known_set.add(pid)
        out["registered"] += 1
        log.info("%s v4: %s pool %s of %s registered (reserve %.2f %s, 15-min volume %.2f %s)",
                 spec.chain, c["kind"], pid[:10], c["token"][:10], resq, spec.market.unit, vol, spec.market.unit)
    return out


def refresh_activity(conn, spec: EvmChainSpec, now: float) -> None:
    st = _st(spec)
    b = int(now // BUCKET_S)
    vals = [(pid, activity(a, b)[0], a[10]) for pid, a in st["act"].items() if pid in st["known"]]
    if vals:
        conn.cursor().executemany(
            f"UPDATE {spec.t('pools')} SET swaps_seen = %s, last_swap_at = to_timestamp(%s) "
            f"WHERE pool_id = %s AND NOT {spec.lp_col} AND NOT indexed",
            [(n, ts, pid) for pid, n, ts in vals],
        )


def _select_pending_tokens(conn, spec: EvmChainSpec, limit: int) -> list[dict]:
    v4_tbl, p_tbl, k_tbl, a_tbl = spec.t("v4_tokens"), spec.t("pools"), spec.t("v4_keys"), spec.t("assets")
    return conn.execute(
        f"""SELECT v.token, v.first_pool, v.first_block, v.quote_asset, v.creator AS known_creator,
                   k.init_tx, k.currency0, k.currency1, k.fee, k.tick_spacing, k.hooks,
                   a.decimals AS qdec,
                   (SELECT coalesce(sum(p.swaps_seen), 0) FROM {p_tbl} p WHERE p.token = v.token) AS swaps
            FROM {v4_tbl} v
            LEFT JOIN {k_tbl} k ON k.pool_id = v.first_pool
            LEFT JOIN {a_tbl} a ON a.asset = v.quote_asset
            WHERE v.status = 'pending' AND v.attempts < %s
            ORDER BY swaps DESC, v.first_ts DESC LIMIT %s""",
        (MAX_ATTEMPTS, limit),
    ).fetchall()


def _pool_key_for_row(r: dict) -> tuple | None:
    if (r.get("currency0") and r.get("currency1") and r.get("fee") is not None
            and r.get("tick_spacing") is not None and r.get("quote_asset")):
        try:
            return univ4.pool_key(r["currency0"], r["currency1"], int(r["fee"]), int(r["tick_spacing"]), r.get("hooks") or ZERO)
        except ValueError:
            return None
    return None


def _buyer_exclude_set(spec: EvmChainSpec, creator: str | None, owner: str | None) -> set[str]:
    excl = {spec.pool_manager(), spec.universal_router(), spec.kyber_router(), spec.permit2()}
    excl.update(_lp_hook_addrs(spec))
    if creator:
        excl.add(creator.lower())
    if owner:
        excl.add(owner.lower())
    return excl


def run_checks(
    conn,
    rpc,
    spec: EvmChainSpec,
    limit: int | None = None,
    *,
    token_check_mod=None,
    templates_mod=None,
) -> dict:
    """Contract check, template check, creator_can_move (fail closed), and non-exempt round-trip simulation."""
    tc = token_check if token_check_mod is None else token_check_mod
    tpl = templates if templates_mod is None else templates_mod
    v4_tbl = spec.t("v4_tokens")
    lim = spec.v4_checks_per_slot() if limit is None else int(limit)
    todo = _select_pending_tokens(conn, spec, lim)
    out = {"ok": 0, "refused": 0, "error": 0}
    pm = spec.pool_manager()
    quoter = spec.v4_quoter()
    wn = spec.wrapped_native()
    for t in todo:
        tok = t["token"]
        try:
            r = tc.check(rpc, tok, extra_majors=spec.extra_majors) if spec.extra_majors else tc.check(rpc, tok)
            creator = None
            creator_err = None
            if t.get("init_tx"):
                try:
                    tx = rpc.tx_by_hash(t["init_tx"])
                    creator = ((tx or {}).get("from") or "").lower() or None
                    if creator is None:
                        creator_err = "init_tx unreadable or missing sender"
                except SlotOver:
                    raise
                except Exception as e:
                    creator_err = f"init_tx RPC error: {str(e)[:120]}"
            else:
                creator_err = "missing init_tx"
            if r["ok"] and spec.v4_require_template() and not tpl.known(r.get("template")):
                r = {**r, "ok": False, "reason": tpl.DEVIATES}
            if r["ok"]:
                if creator_err is not None:
                    log.warning("%s v4 coin %s failing closed: %s", spec.chain, tok, creator_err)
                    r = {**r, "ok": False, "reason": f"{CREATOR_MOVES} ({creator_err})"}
                elif tc.creator_can_move(
                    rpc, tok, creator, pm,
                    deployer=t.get("known_creator"), owner=r.get("owner"),
                ):
                    r = {**r, "ok": False, "reason": CREATOR_MOVES}
            if r["ok"] and hasattr(rpc, "call"):
                pk = _pool_key_for_row(t)
                if pk is not None:
                    qa = (t.get("quote_asset") or ZERO).lower()
                    qdec = 18 if qa in (ZERO, wn) else t.get("qdec")
                    recent_buyer = token_check.find_recent_buyer(rpc, tok, exclude=_buyer_exclude_set(spec, creator, r.get("owner")))
                    sim = token_check.simulate_round_trip(
                        rpc, tok, pool_key=pk, quoter=quoter, quote_asset=t["quote_asset"],
                        holder=pm, seller=recent_buyer,
                        amount_in=token_check.probe_amount_for_decimals(qdec),
                    )
                    r = {**r, "simulation": sim}
                    if not sim["ok"]:
                        r = {**r, "ok": False, "reason": sim["reason"]}
        except SlotOver:
            raise
        except Exception as e:
            conn.execute(
                f"UPDATE {v4_tbl} SET attempts = attempts + 1, reason = %s, "
                f"status = CASE WHEN attempts + 1 >= %s THEN 'error' ELSE status END, checked_at = now() WHERE token = %s",
                (str(e)[:300], MAX_ATTEMPTS, tok),
            )
            out["error"] += 1
            continue
        st = "ok" if r["ok"] else "refused"
        conn.execute(
            f"UPDATE {v4_tbl} SET status = %s, reason = %s, detail = %s, symbol = %s, name = %s, decimals = %s, supply_raw = %s, creator = %s, "
            "attempts = attempts + 1, checked_at = now() WHERE token = %s",
            (st, r["reason"], json.dumps(r, default=str), r["symbol"], r["name"], r["decimals"], r["supply_raw"], creator, tok),
        )
        out[st] += 1
        log.info("%s v4 coin %s (%s): %s, %s", spec.chain, tok, r["symbol"], st, r["reason"])
    return out


def _run_checks(spec: EvmChainSpec, deadline: float) -> int:
    """Per-token transaction check loop (used by Elysium / generic EVM slots and tests verifying inline token_check.check)."""
    v4_tbl, p_tbl = spec.t("v4_tokens"), spec.t("pools")
    lp_col = spec.lp_col
    with transaction() as conn:
        todo = _select_pending_tokens(conn, spec, spec.v4_checks_per_slot())
    if not todo:
        return 0
    rpc = slot_rpc(spec, deadline)
    checked = 0
    pm = spec.pool_manager()
    quoter = spec.v4_quoter()
    wn = spec.wrapped_native()
    for r in todo:
        tok = r["token"]
        try:
            pk = _pool_key_for_row(r)
            qa = (r.get("quote_asset") or ZERO).lower()
            qdec = 18 if qa in (ZERO, wn) else r.get("qdec")
            probe_in = token_check.probe_amount_for_decimals(qdec)
            recent_buyer = token_check.find_recent_buyer(rpc, tok, exclude=_buyer_exclude_set(spec, r.get("known_creator"), None))
            check_kw: dict = dict(
                extra_majors=spec.extra_majors,
                pool_key=pk, quoter=quoter, quote_asset=r.get("quote_asset"),
                holder=pm, amount_in=probe_in,
            )
            if recent_buyer is not None:
                check_kw["seller"] = recent_buyer
            res = token_check.check(rpc, tok, **check_kw)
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
                    ok = False; reason = CREATOR_MOVES
            with transaction() as conn:
                if ok:
                    index.ensure_asset(conn, rpc, spec, r["quote_asset"])
                    conn.execute(
                        f"UPDATE {v4_tbl} SET status = 'ok', reason = %s, symbol = %s, name = %s, decimals = %s, supply_raw = %s, "
                        "creator = %s, detail = %s, attempts = attempts + 1, checked_at = now() WHERE token = %s",
                        (reason, res["symbol"], res["name"], res["decimals"], res["supply_raw"], creator, json.dumps(res, default=str), tok),
                    )
                    cur = conn.execute(f"SELECT block FROM {spec.t('scan')} WHERE name = %s", (spec.cursor_name,)).fetchone()
                    live_from = int(cur["block"]) + 1 if cur else 0
                    meta.write_v4(conn, spec, tok)
                    conn.execute(f"UPDATE {p_tbl} SET indexed = true, live_from = COALESCE(live_from, %s) WHERE token = %s AND NOT {lp_col}",
                                 (live_from, tok))
                else:
                    conn.execute(
                        f"UPDATE {v4_tbl} SET status = 'refused', reason = %s, symbol = %s, name = %s, decimals = %s, creator = %s, detail = %s, "
                        "attempts = attempts + 1, checked_at = now() WHERE token = %s",
                        (reason, res["symbol"], res["name"], res["decimals"], creator, json.dumps(res, default=str), tok),
                    )
                    conn.execute(f"UPDATE {p_tbl} SET indexed = false WHERE token = %s AND NOT {lp_col}", (tok,))
            checked += 1
        except SlotOver:
            break
        except Exception as e:
            with transaction() as conn:
                conn.execute(
                    f"UPDATE {v4_tbl} SET attempts = attempts + 1, reason = %s, "
                    f"status = CASE WHEN attempts + 1 >= %s THEN 'error' ELSE status END, checked_at = now() WHERE token = %s",
                    (str(e)[:200], MAX_ATTEMPTS, tok),
                )
    return checked


def retemplate(
    conn,
    rpc,
    spec: EvmChainSpec,
    limit: int = RETEMPLATE_PER_SLOT,
    *,
    token_check_mod=None,
    templates_mod=None,
) -> dict:
    """Re-verify template hashes for coins accepted before the template check."""
    st_ret = _st(spec)["retemplated"]
    if st_ret["done"]:
        return {}
    tc = token_check if token_check_mod is None else token_check_mod
    tpl_mod = templates if templates_mod is None else templates_mod
    mn_tbl, v4_tbl = spec.t("minutes"), spec.t("v4_tokens")
    todo = conn.execute(
        f"""WITH act AS (SELECT lower(mint) AS token, max(ts) AS last FROM {mn_tbl} WHERE ts > now() - interval '2 hours' GROUP BY 1)
            SELECT v.token, v.detail FROM {v4_tbl} v LEFT JOIN act a ON a.token = v.token
            WHERE v.status = 'ok' AND NOT (coalesce(v.detail, '{{}}'::jsonb) ? 'template')
            ORDER BY a.last DESC NULLS LAST, v.first_ts DESC NULLS LAST LIMIT %s""",
        (limit,),
    ).fetchall()
    out = {"kept": 0, "refused": 0, "unread": 0}
    if not todo:
        st_ret["done"] = True
        return out
    codes = rpc.batch([("eth_getCode", [t["token"], "latest"]) for t in todo])
    impls = {i: tc.clone_target(c) for i, c in enumerate(codes) if isinstance(c, str) and tc.clone_target(c)}
    if impls:
        for i, c in zip(impls, rpc.batch([("eth_getCode", [a, "latest"]) for a in impls.values()])):
            codes[i] = c if isinstance(c, str) else None
    for t, code in zip(todo, codes):
        if not isinstance(code, str):
            out["unread"] += 1
            continue
        tpl = tpl_mod.template_id(code)
        detail = json.dumps({**(t["detail"] or {}), "template": tpl}, default=str)
        if tpl_mod.known(tpl):
            conn.execute(f"UPDATE {v4_tbl} SET detail = %s WHERE token = %s AND status = 'ok'", (detail, t["token"]))
            out["kept"] += 1
        else:
            conn.execute(
                f"UPDATE {v4_tbl} SET status = 'refused', reason = %s, detail = %s, checked_at = now() WHERE token = %s AND status = 'ok'",
                (tpl_mod.DEVIATES, detail, t["token"]),
            )
            out["refused"] += 1
            log.info("%s v4 coin %s: refused, %s", spec.chain, t["token"], tpl_mod.DEVIATES)
    return out


def go_live(conn, spec: EvmChainSpec, cursor: int) -> int:
    """Promote qualifying registered pools to ``indexed = true`` with ``live_from = cursor + 1``."""
    p_tbl, v4_tbl, m_tbl = spec.t("pools"), spec.t("v4_tokens"), spec.t("meta")
    lp_col = spec.lp_col
    other_kind = f"{spec.launchpad_kind}_other"
    rows = conn.execute(
        f"""SELECT p.pool_id, p.token, p.kind FROM {p_tbl} p LEFT JOIN {v4_tbl} v ON v.token = p.token
            WHERE NOT p.{lp_col} AND NOT p.indexed AND p.kind IN (%s, 'v4')
              AND ((p.kind = %s AND EXISTS (SELECT 1 FROM {m_tbl} m WHERE m.mint = p.token)) OR (p.kind = 'v4' AND v.status = 'ok'))
            ORDER BY p.swaps_seen DESC""",
        (other_kind, other_kind),
    ).fetchall()
    n = 0
    for r in rows:
        if r["kind"] == "v4" and not meta.write_v4(conn, spec, r["token"]):
            continue
        conn.execute(f"UPDATE {p_tbl} SET indexed = true, live_from = %s WHERE pool_id = %s", (cursor + 1, r["pool_id"]))
        n += 1
        log.info("%s v4: %s pool %s of %s live from block %d", spec.chain, r["kind"], r["pool_id"][:10], r["token"][:10], cursor + 1)
    return n


def status(conn, spec: EvmChainSpec) -> dict:
    p_tbl, v4_tbl = spec.t("pools"), spec.t("v4_tokens")
    other_kind = f"{spec.launchpad_kind}_other"
    r = conn.execute(
        f"""SELECT count(*) FILTER (WHERE kind = %s) AS {other_kind},
                   count(*) FILTER (WHERE kind = 'v4') AS v4,
                   count(*) FILTER (WHERE indexed) AS live
            FROM {p_tbl} WHERE NOT {spec.lp_col}""",
        (other_kind,),
    ).fetchone()
    t = {x["status"]: x["n"] for x in conn.execute(f"SELECT status, count(*) AS n FROM {v4_tbl} GROUP BY 1").fetchall()}
    return {**dict(r), "coins": t}


def slot(
    spec: EvmChainSpec,
    deadline: float,
    now: float | None = None,
    *,
    token_check_mod=None,
    templates_mod=None,
) -> dict:
    """Mid-minute plain-v4 slot: store Initialize keys, register busy pools, check contracts, promote live pools."""
    if not spec.v4_enabled():
        return {}
    t = time.time() if now is None else now
    t0 = time.monotonic()
    out: dict = {"at": datetime.fromtimestamp(t, timezone.utc).isoformat()}
    stash = _st(spec)["stash"]
    inits, swaps = stash["inits"], stash["swaps"]
    stash["inits"], stash["swaps"] = [], []
    out["swaps"] = tally(spec, swaps, t)
    rpc = slot_rpc(spec, deadline)
    try:
        with transaction() as conn:
            out["keys"] = save_keys(conn, rpc, spec, [e for e in (v4.decode(g) for g in inits) if e])
            out.update(discover(conn, spec, t))
            refresh_activity(conn, spec, t)
    except SlotOver as e:
        stash["inits"][:0] = inits; out["stopped"] = str(e)[:200]
    except Exception as e:
        stash["inits"][:0] = inits; out["error"] = str(e)[:200]; log.exception("%s v4 slot: discovery failed", spec.chain)
    try:
        with transaction() as conn:
            out["checks"] = run_checks(conn, rpc, spec, token_check_mod=token_check_mod, templates_mod=templates_mod)
    except SlotOver as e:
        out["stopped"] = str(e)[:200]
    except Exception as e:
        out["error"] = str(e)[:200]; log.exception("%s v4 slot: contract checks failed", spec.chain)
    if "stopped" not in out and spec.v4_require_template():
        try:
            with transaction() as conn:
                out["retemplate"] = retemplate(conn, rpc, spec, token_check_mod=token_check_mod, templates_mod=templates_mod)
        except SlotOver as e:
            out["stopped"] = str(e)[:200]
        except Exception as e:
            out["error"] = str(e)[:200]; log.exception("%s v4 slot: template re-check failed", spec.chain)
    try:
        with transaction() as conn:
            cur = conn.execute(f"SELECT block FROM {spec.t('scan')} WHERE name = %s", (spec.cursor_name,)).fetchone()
            out["live"] = go_live(conn, spec, int(cur["block"])) if cur else 0
            out["v4"] = status(conn, spec)
    except Exception as e:
        out["error"] = str(e)[:200]; log.exception("%s v4 slot: going live failed", spec.chain)
    out["active_pools"] = len(_st(spec)["act"])
    out["took_s"] = round(time.monotonic() - t0, 2)
    return out


# ---------------------------------------------------------------- backfill
def import_keys(spec: EvmChainSpec, rpc, stop: threading.Event | None = None) -> int:
    """Import every PoolManager Initialize log into ``{p}v4_keys``."""
    stop = stop or threading.Event()
    s_tbl = spec.t("scan")
    cur_name = "rh_v4_inits" if spec.chain == "rh" else f"{spec.chain}_v4_keys"
    with transaction() as conn:
        r = conn.execute(f"SELECT block FROM {s_tbl} WHERE name = %s", (cur_name,)).fetchone()
        top = conn.execute(f"SELECT block FROM {s_tbl} WHERE name = %s", (spec.cursor_name,)).fetchone()
    if spec.chain == "rh":
        frm = int(r["block"]) + 1 if r else 0
        to = int(top["block"]) if top else rpc.block_number()
    else:
        frm = max(int(r["block"]) + 1 if r else spec.start_block(), spec.start_block())
        to = rpc.block_number()
    total = 0
    while frm <= to and not stop.is_set():
        hi = min(to, frm + KEYS_STEP - 1)
        logs = index._get_logs(rpc, [spec.pool_manager()], frm, hi, [[v4.TOPIC["Initialize"]]])
        with transaction() as conn:
            k = save_keys(conn, rpc, spec, [e for e in (v4.decode(g) for g in logs) if e])
            conn.execute(
                f"INSERT INTO {s_tbl} (name, block, range_blocks) VALUES (%s, %s, %s) "
                "ON CONFLICT (name) DO UPDATE SET block = EXCLUDED.block, updated_at = now()",
                (cur_name, hi, KEYS_STEP),
            )
        total += k
        log.info("%s v4 keys: blocks %d..%d, %d pools", spec.chain, frm, hi, k)
        frm = hi + 1
    return total


def backfill_keys(spec: EvmChainSpec, rpc=None) -> int:
    return import_keys(spec, rpc or logs_rpc(spec))


def backfill_pool(conn, rpc, spec: EvmChainSpec, p: dict, hi: int) -> dict:
    """One history chunk of a live pool: index swaps, derive timestamp span from apply_v4 / ``{p}swaps`` (never raw
    RPC logs with ``blockTimestamp == '0x0'``), recompute daily minutes, and advance ``ready_through = hi``."""
    lo = int(p["lo"])
    p_tbl, s_tbl, sw_tbl = spec.t("pools"), spec.t("scan"), spec.t("swaps")
    min_cur_name = f"{spec.chain}_minutes"
    logs = index._get_logs(rpc, [spec.pool_manager()], lo, hi, [index.V4_TOPICS0, [p["pool_id"]]])
    n = index.apply_v4(conn, rpc, spec, logs, [], pool_ids=[p["pool_id"]])
    min_ts = n.get("min_ts")
    max_ts = n.get("max_ts")
    if min_ts is None or max_ts is None:
        r_ts = conn.execute(
            f"SELECT EXTRACT(EPOCH FROM min(ts)) AS t0, EXTRACT(EPOCH FROM max(ts)) AS t1 "
            f"FROM {sw_tbl} WHERE pool_id = %s AND block BETWEEN %s AND %s",
            (p["pool_id"], lo, hi),
        ).fetchone()
        if r_ts and r_ts["t0"] is not None and r_ts["t1"] is not None:
            min_ts = float(r_ts["t0"])
            max_ts = float(r_ts["t1"])
    n_mins = 0
    if min_ts is not None and max_ts is not None:
        mr = conn.execute(f"SELECT detail FROM {s_tbl} WHERE name = %s", (min_cur_name,)).fetchone()
        through = int(((mr["detail"] or {}) if mr else {}).get("through") or 0)
        t0 = int(min_ts // 60) * 60
        t1 = min(through, int(max_ts // 60) * 60 + 60)
        d = t0 - t0 % 86400
        while d < t1:
            a, z = max(t0, d), min(t1, d + 86400)
            if z > a:
                sk = wallet_skill.table_for(spec, datetime.fromtimestamp(d, timezone.utc).date())
                n_mins += minutes.write(conn, spec, minutes.aggregate(conn, spec, a, z, sk, tokens=[p["token"]]))
            d += 86400
    conn.execute(f"UPDATE {p_tbl} SET ready_through = %s WHERE pool_id = %s", (hi, p["pool_id"]))
    return {"logs": len(logs), "minutes": n_mins, **n}


def backfill_history(spec: EvmChainSpec, rpc=None, stop: threading.Event | None = None) -> dict:
    """Backfill pre-``live_from`` swaps, recompute per-minute bars, and populate mature ``own_dd60``/``own_max60``."""
    rpc = rpc or logs_rpc(spec)
    stop = stop or threading.Event()
    p_tbl, s_tbl, m_tbl, min_tbl = spec.t("pools"), spec.t("scan"), spec.t("meta"), spec.t("minutes")
    lp_col = spec.lp_col
    min_cur_name = f"{spec.chain}_minutes"
    out = {"pools": 0, "steps": 0, "minutes": 0, "outcomes": 0}
    with transaction() as conn:
        pools = [
            dict(r)
            for r in conn.execute(
                f"""SELECT pool_id, token, kind, live_from,
                           coalesce(ready_through, coalesce(init_block, %s) - 1) + 1 AS lo
                    FROM {p_tbl}
                    WHERE NOT {lp_col} AND indexed AND live_from IS NOT NULL
                      AND coalesce(ready_through, coalesce(init_block, %s) - 1) < live_from - 1
                    ORDER BY swaps_seen DESC""",
                (spec.start_block(), spec.start_block()),
            ).fetchall()
        ]
    for p in pools:
        while not stop.is_set() and int(p["lo"]) <= int(p["live_from"]) - 1:
            hi = min(int(p["live_from"]) - 1, int(p["lo"]) + HISTORY_CHUNK - 1)
            with transaction() as conn:
                r = backfill_pool(conn, rpc, spec, p, hi)
            out["steps"] += 1
            out["minutes"] += int(r.get("minutes") or 0)
            p["lo"] = hi + 1
            log.info("%s v4 history %s (%s): through block %d, %s", spec.chain, p["pool_id"][:10], p["kind"], hi, r)
        out["pools"] += 1
        if stop.is_set():
            break
    with transaction() as conn:
        mr = conn.execute(f"SELECT detail FROM {s_tbl} WHERE name = %s", (min_cur_name,)).fetchone()
        through = int(((mr["detail"] or {}) if mr else {}).get("through") or 0)
        due = conn.execute(
            f"""SELECT m.mint, m.graduated_at FROM {m_tbl} m
                WHERE m.source = 'v4' AND m.own_dd60 IS NULL AND m.graduated_at IS NOT NULL
                  AND m.graduated_at + interval '61 minutes' <= COALESCE(
                      NULLIF(to_timestamp(%s), to_timestamp(0)),
                      (SELECT max(ts) FROM {min_tbl})
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM {p_tbl} p
                      WHERE p.token = m.mint AND p.indexed AND NOT p.{lp_col}
                        AND p.live_from IS NOT NULL
                        AND coalesce(p.ready_through, p.init_block - 1) < p.live_from - 1
                  )""",
            (through,),
        ).fetchall()
        for r in due:
            o = meta.outcomes(conn, spec, r["mint"], r["graduated_at"])
            if o is not None:
                conn.execute(
                    f"UPDATE {m_tbl} SET own_dd60 = %s, own_max60 = %s, updated_at = now() WHERE mint = %s",
                    (o[0], o[1], r["mint"]),
                )
                out["outcomes"] += 1
    return out


def backfill_main(spec: EvmChainSpec, *, stop_event: threading.Event | None = None, keys: bool = True, history: bool = True) -> dict:
    stop = stop_event or threading.Event()
    if spec.chain == "rh":
        config.RH_HYPERSYNC_RPM = spec.v4_backfill_rpm()
    rpc = logs_rpc(spec)
    out: dict = {}
    if keys:
        out["keys"] = import_keys(spec, rpc, stop)
    if history and not stop.is_set():
        out.update(backfill_history(spec, rpc, stop))
    log.info("%s v4 backfill done: %s", spec.chain, out)
    return out
