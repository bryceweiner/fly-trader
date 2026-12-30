"""Plain v4 launch-facts worker (parameterized by ``EvmChainSpec``): fills creator/dev/bundle/HHI on ``<prefix>meta``.

Unified canonical implementation shared by Robinhood Chain (``fly_trader/rh/v4_facts.py``) and Elysium / future EVM L2s.
"""
from __future__ import annotations

import fcntl
import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .. import config
from ..db.connection import transaction
from . import hypersync, index, meta, prices, token_check, v4, v4_universe
from .rpc import logs_rpc
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
ZERO = "0x" + "00" * 20
DEAD = {ZERO, "0x000000000000000000000000000000000000dead"}
WALLET_CODE = 100
MARKET_PAYEES = 3
MIN_SHARE = 0.002
BIG = 0.05
AFTER_INIT = 600
AFTER_L = 300
WINDOWS = (36_000, 360_000, 3_600_000)
EARLY_H = 1.0
MAX_COINS = 20
RUN_S = 480.0
RETRY_H = 24.0
CODE_BATCH = 8
SLOT_S = (8.0, 20.0)
SLOT_CALLS = 2
SLOT_WAIT_S = 300.0
LAG_BLOCKS = 120

FIELDS = (
    "graduated_at", "create_ts", "creator", "supply", "ttg_min", "dev_sol", "dev_tokens", "dev_share",
    "bundle_share", "dev_hold_share", "dev_sold_frac", "grad_hhi", "curve_known", "rq0",
    "prior_launches", "prior_grads", "prior_known", "prior_rug_share", "prior_moon_share", "own_dd60", "own_max60",
)

_SLOTS: dict[str, dict] = {}


def _slot_state(spec: EvmChainSpec) -> dict:
    return _SLOTS.setdefault(spec.chain, {"minute": None, "n": 0})


class Codes:
    """Code sizes, each address read once. An unreadable address raises so the coin is retried next run."""

    def __init__(self, rpc, pm: str):
        self.rpc = rpc
        self.pm = pm.lower()
        self.size: dict[str, int] = {ZERO: 0}

    def need(self, addrs) -> None:
        todo = sorted({a for a in addrs if a not in self.size and a != self.pm})
        for i in range(0, len(todo), CODE_BATCH):
            ch = todo[i:i + CODE_BATCH]
            for a, v in zip(ch, self.rpc.batch([("eth_getCode", [a, "latest"]) for a in ch])):
                if not isinstance(v, str):
                    raise RuntimeError(f"no code size for {a}: {v!r}"[:200])
                self.size[a] = (len(v) - 2) // 2

    def wallet(self, a: str) -> bool:
        return a != self.pm and self.size.get(a, 0) <= WALLET_CODE


def launch(token: str, rows: list[tuple], codes: Codes, pm: str) -> dict | None:
    """Launch block L and holdings at L's end from ordered Transfers ``(block, tx, src, dst, value)``."""
    pm = pm.lower()
    token = token.lower()
    minted = sum(float(r[4]) for r in rows if r[2] == ZERO)
    if minted <= 0:
        return None
    first = next(r for r in rows if r[2] == ZERO)
    out: dict = {"minted": minted, "mint_block": first[0], "mint_tx": first[1], "L": None}
    payees: dict[str, set] = defaultdict(set)
    for _b, _t, s, d, _v in rows:
        if s != ZERO:
            payees[s].add(d)
    run: dict[str, float] = defaultdict(float)
    big = {pm}
    for b, _t, s, d, v in rows:
        v = float(v)
        run[s] -= v
        run[d] += v
        if s == ZERO or v <= 0 or d in DEAD or d == token:
            continue
        if run[d] / minted >= BIG and d not in big:
            codes.need([d])
            big.add(d)
        if s in big and not codes.wallet(s) and d not in big:
            out["L"] = b
            break
    if out["L"] is None:
        return out
    bal: dict[str, float] = defaultdict(float)
    for b, _t, s, d, v in rows:
        if b > out["L"]:
            break
        bal[s] -= float(v)
        bal[d] += float(v)
    hold = {a: v for a, v in bal.items() if a != pm and a not in DEAD and a != token and v / minted >= MIN_SHARE}
    codes.need(hold)
    market = {a for a in hold if not codes.wallet(a) and len(payees[a]) >= MARKET_PAYEES}
    owned = {a: v / minted for a, v in hold.items() if a not in market}
    rest = [v for a, v in bal.items() if v > 0 and a != pm and a not in DEAD and a != token and a not in market]
    total = sum(rest)
    out.update(owned=owned, hhi=sum((v / total) ** 2 for v in rest) if rest else None)
    return out


def _transfers(rpc, token: str, lo: int, hi: int) -> list[tuple]:
    logs = index._order(index._get_logs(rpc, [token], lo, hi, [[index.TRANSFER]]))
    return [
        (
            int(x["blockNumber"], 16),
            x["transactionHash"],
            "0x" + x["topics"][1][-40:].lower(),
            "0x" + x["topics"][2][-40:].lower(),
            int(x["data"], 16) if x["data"] not in ("0x", "") else 0,
        )
        for x in logs
        if len(x.get("topics") or ()) == 3
    ]


def find_launch(rpc, codes: Codes, token: str, init: int, head: int, pm: str) -> dict | None:
    """Scan full token transfer history from block 0 with progressive window expansion."""
    hi = min(head, init + AFTER_INIT)
    rows = _transfers(rpc, token, 0, hi)
    f = launch(token, rows, codes, pm)
    for w in WINDOWS:
        if f is None or f["L"] is not None or hi >= head:
            break
        to = min(head, init + w)
        if to > hi:
            rows += _transfers(rpc, token, hi + 1, to)
            hi = to
            f = launch(token, rows, codes, pm)
    if f is not None and f["L"] is not None and f["L"] + AFTER_L > hi and hi < head:
        to = min(head, f["L"] + AFTER_L)
        rows += _transfers(rpc, token, hi + 1, to)
        f = launch(token, rows, codes, pm)
    return f


_find_launch = find_launch


def first_swap(rpc, pools: list[str], lo: int, head: int, pm: str) -> dict | None:
    """The first Swap of ``pools`` within ``WINDOWS`` of block ``lo``, or None."""
    frm = lo
    pm_arg = pm.lower()
    for w in WINDOWS:
        to = min(head, lo + w)
        if to >= frm:
            logs = index._get_logs(rpc, [pm_arg], frm, to, [[v4.TOPIC["Swap"]], pools])
            if logs:
                return v4.decode(index._order(logs)[0])
        frm = to + 1
    return None


def block_time(rpc, block: int) -> datetime:
    src = getattr(rpc, "blocks", rpc)
    return datetime.fromtimestamp(int(src.call("eth_getBlockByNumber", [hex(block), False])["timestamp"], 16), timezone.utc)


def facts(rpc, codes: Codes, c: dict, head: int, spec: EvmChainSpec) -> dict:
    """Derive a plain v4 coin's ``<prefix>meta`` facts from chain Transfers & first Swap, or ``{"why": ...}``."""
    pm = spec.pool_manager()
    token = c["token"].lower()
    f = find_launch(rpc, codes, token, int(c["first_block"]), head, pm)
    if f is None:
        return {"why": "nothing minted in its Transfers"}
    if f["L"] is None:
        return {"why": "no launch found"}
    src = getattr(rpc, "blocks", rpc)
    tx = src.tx_by_hash(f["mint_tx"])
    creator = ((tx or {}).get("from") or "").lower() or None
    if creator is None:
        raise RuntimeError(f"mint transaction {f['mint_tx']} of {token} not found")
    g, created = block_time(rpc, f["L"]), block_time(rpc, f["mint_block"])
    own = f["owned"]
    dev = float(own.get(creator, 0.0))
    total = sum(own.values())
    supply = f["minted"] / float(10 ** int(c.get("decimals") or 18))
    out: dict = {
        "graduated_at": g, "create_ts": created, "creator": creator, "supply": supply,
        "ttg_min": max(0.0, (g - created).total_seconds() / 60.0), "dev_sol": 0.0,
        "dev_tokens": dev * supply, "dev_share": dev, "bundle_share": max(0.0, total - dev),
        "dev_hold_share": dev, "dev_sold_frac": 0.0, "grad_hhi": f["hhi"],
        "curve_known": 1.0, "owned": own, "rq0": None,
    }
    start = min((int(p["init_block"]) for p in c["pools"] if p.get("init_block") is not None), default=int(c["first_block"]))
    s = first_swap(rpc, [p["pool_id"] for p in c["pools"]], start, head, pm) if c["pools"] else None
    if s is not None:
        p = next(x for x in c["pools"] if x["pool_id"] == s["pool_id"])
        out["first_swap"] = {
            "at": block_time(rpc, s["block"]),
            "quote_asset": p["quote_asset"],
            "reserve": v4.quote_reserve(int(s["sqrt_price_x96"]), int(s["liquidity"]), bool(p["token_is_0"]), int(p["qdec"])),
        }
    return out


def check_creator_safe(conn, rpc, spec: EvmChainSpec, token: str, creator: str | None) -> bool:
    """Verify the coin's deployer/minter (and owner/admin/EIP-1967 admin) cannot move holder tokens. Fails closed."""
    tok = token.lower()
    src = getattr(rpc, "blocks", rpc)
    if token_check.creator_can_move(src, tok, creator, spec.pool_manager(), deployer=creator):
        conn.execute(
            f"UPDATE {spec.t('v4_tokens')} SET status = 'refused', reason = %s, creator = COALESCE(%s, creator), checked_at = now() WHERE token = %s",
            (v4_universe.CREATOR_MOVES, creator, tok),
        )
        conn.execute(f"UPDATE {spec.t('pools')} SET indexed = false WHERE token = %s AND NOT {spec.lp_col}", (tok,))
        log.warning("%s v4 facts: refused %s (%s; deployer=%s)", spec.chain, tok[:12], v4_universe.CREATOR_MOVES, creator)
        return False
    return True


def write(conn, spec: EvmChainSpec, token: str, f: dict) -> bool:
    """Write ``facts`` into ``{p}meta`` (all 21 fields including ``dev_sol``, ``dev_tokens``, ``dev_sold_frac``,
    ``supply``) and ``{p}insiders``. Rows that already have ``ttg_min`` stay untouched."""
    m_tbl, v4_tbl, i_tbl = spec.t("meta"), spec.t("v4_tokens"), spec.t("insiders")
    row = {k: f.get(k) for k in FIELDS}
    s = f.get("first_swap")
    if s is not None:
        base = prices.base_native(conn, spec, s["quote_asset"], s["at"])[0]
        row["rq0"] = s["reserve"] * base if base is not None else None
    row.update(meta._history(conn, spec, f["creator"], f["create_ts"], f["graduated_at"], token))
    o = meta.outcomes(conn, spec, token, f["graduated_at"])
    if o is not None:
        row["own_dd60"], row["own_max60"] = o
    n = conn.execute(
        f"UPDATE {m_tbl} SET {', '.join(k + ' = %s' for k in FIELDS)}, updated_at = now() "
        "WHERE mint = %s AND source = 'v4' AND ttg_min IS NULL",
        [row.get(k) for k in FIELDS] + [token],
    ).rowcount
    if n:
        conn.execute(f"UPDATE {v4_tbl} SET creator = COALESCE(%s, creator) WHERE token = %s", (f["creator"], token))
        for w in f["owned"]:
            conn.execute(
                f"INSERT INTO {i_tbl} (mint, wallet, kind) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (token, w, "dev" if w == f["creator"] else "bundle"),
            )
    return bool(n)


def note_failure(conn, spec: EvmChainSpec, token: str, why: str) -> None:
    """Record a no-launch failure timestamp in ``{p}v4_tokens.detail->'facts'`` so ``due()`` backs off for ``RETRY_H``."""
    conn.execute(
        f"UPDATE {spec.t('v4_tokens')} SET detail = coalesce(detail, '{{}}'::jsonb) || "
        "jsonb_build_object('facts', jsonb_build_object('at', now(), 'why', %s::text)) WHERE token = %s",
        (why, token),
    )


def due(conn, spec: EvmChainSpec, limit: int = MAX_COINS, now: datetime | None = None) -> list[dict]:
    """Mature, busy plain v4 coins without facts (respecting ``RETRY_H`` backoff), busiest first."""
    now = now or datetime.now(timezone.utc)
    res, vol = v4_universe.floors(spec)
    u = spec.u
    mn_tbl, m_tbl, v4_tbl, p_tbl, a_tbl = spec.t("minutes"), spec.t("meta"), spec.t("v4_tokens"), spec.t("pools"), spec.t("assets")
    rows = conn.execute(
        f"""WITH a AS (SELECT mint, max(resq_{u}) AS resq, sum(buy_{u} + sell_{u}) AS vol FROM {mn_tbl} WHERE ts >= %(since)s GROUP BY 1)
            SELECT m.mint AS token, v.first_block FROM a JOIN {m_tbl} m ON m.mint = a.mint JOIN {v4_tbl} v ON v.token = m.mint
            WHERE m.source = 'v4' AND m.ttg_min IS NULL AND a.resq >= %(res)s AND a.vol >= %(vol)s AND v.first_block IS NOT NULL
              AND m.graduated_at <= %(aged)s
              AND (v.detail -> 'facts' IS NULL OR (v.detail -> 'facts' ->> 'at')::timestamptz <= %(retry)s)
            ORDER BY a.vol DESC LIMIT %(n)s""",
        {
            "since": now - timedelta(minutes=30),
            "res": res,
            "vol": vol,
            "aged": now - timedelta(hours=6.0 - EARLY_H),
            "retry": now - timedelta(hours=RETRY_H),
            "n": limit,
        },
    ).fetchall()
    out = []
    for r in rows:
        ps = conn.execute(
            f"SELECT p.pool_id, p.init_block, p.quote_asset, p.token_is_0, coalesce(a.decimals, 18) AS qdec "
            f"FROM {p_tbl} p LEFT JOIN {a_tbl} a ON a.asset = p.quote_asset WHERE p.token = %s AND p.kind = 'v4'",
            (r["token"],),
        ).fetchall()
        if ps:
            out.append({"token": r["token"], "first_block": int(r["first_block"]), "pools": [dict(p) for p in ps]})
    return out


def live_trouble(conn, spec: EvmChainSpec) -> str | None:
    """Return a pause reason if HyperSync has non-429 outages or the chain stream is silent/lagging, else None."""
    n = int(conn.execute(
        "SELECT count(*) AS n FROM api_calls WHERE service = %s AND ts > now() - interval '5 minutes' "
        "AND ok IS FALSE AND status IS DISTINCT FROM 429",
        (f"{spec.chain}_hypersync",),
    ).fetchone()["n"])
    if n:
        return f"{n} HyperSync failures in 5 minutes"
    r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (f"{spec.chain}_stream_status",)).fetchone()
    s = (r["value"] if isinstance(r["value"], dict) else json.loads(r["value"])) if r else {}
    age = time.time() - datetime.fromisoformat(s["updated_at"]).timestamp() if s.get("updated_at") else None
    if age is None or age > 180.0:
        return "the stream is silent"
    if s.get("mode") != "live" or (s.get("behind_blocks") or 0) > LAG_BLOCKS:
        return f"the live index is {s.get('behind_blocks')} blocks behind"
    return None


def _minute_written(spec: EvmChainSpec, end: int) -> bool:
    with transaction() as conn:
        r = conn.execute("SELECT value->>'flushed_through' AS ft FROM ui_settings WHERE key = %s", (f"{spec.chain}_stream_status",)).fetchone()
    return bool(r and r["ft"]) and datetime.fromisoformat(r["ft"]).timestamp() + 60.0 >= end


def _slot(
    spec: EvmChainSpec,
    live: bool = False,
    clock=time.time,
    sleep=time.sleep,
    *,
    minute_written_fn=None,
) -> None:
    """Rate-pace HyperSync calls inside the mid-minute slot behind live stream traffic."""
    if callable(live):
        if clock is not time.time:
            sleep = clock
        clock = live
        live = False
    _ = live
    st = _slot_state(spec)
    mw = minute_written_fn or (lambda end: _minute_written(spec, end))
    t0 = clock()
    while True:
        t = clock()
        m = int(t // 60)
        s = t - m * 60
        if t - t0 > SLOT_WAIT_S:
            raise TimeoutError(f"no HyperSync slot in {SLOT_WAIT_S:.0f} s")
        if st["minute"] != m:
            st.update(minute=m, n=0)
        if s < SLOT_S[0]:
            sleep(SLOT_S[0] - s)
        elif s > SLOT_S[1] or st["n"] >= SLOT_CALLS:
            sleep(60.0 - s + SLOT_S[0])
        elif not mw(m * 60):
            sleep(1.0)
        else:
            st["n"] += 1
            return


def run_once(
    spec: EvmChainSpec,
    limit: int = MAX_COINS,
    rpc=None,
    *,
    slot_fn=None,
    check_live_trouble: bool = True,
) -> dict:
    if slot_fn is not None:
        hypersync._pace = slot_fn
    elif rpc is None:
        hypersync._pace = lambda live=False: _slot(spec, live=live)
    out = {"due": 0, "written": 0, "no_launch": 0, "refused": 0, "failed": 0, "done": 0}
    with transaction() as conn:
        if check_live_trouble and rpc is None:
            why = live_trouble(conn, spec)
            if why:
                log.info("%s v4 facts: no run, %s", spec.chain, why)
                return {**out, "paused": why}
        coins = due(conn, spec, limit)
        cur = conn.execute(f"SELECT block FROM {spec.t('scan')} WHERE name = %s", (spec.cursor_name,)).fetchone()
    out["due"] = len(coins)
    if not coins or (not cur and rpc is None):
        return out
    rpc = rpc or logs_rpc(spec)
    codes = Codes(getattr(rpc, "blocks", rpc), spec.pool_manager())
    head = int(cur["block"]) if cur else int(rpc.block_number())
    start = time.monotonic()
    for c in coins:
        t0 = time.monotonic()
        if t0 - start > RUN_S:
            break
        try:
            f = facts(rpc, codes, c, head, spec)
            with transaction() as conn:
                if "why" in f:
                    note_failure(conn, spec, c["token"], f["why"])
                    out["no_launch"] += 1
                elif not check_creator_safe(conn, rpc, spec, c["token"], f["creator"]):
                    out["refused"] += 1
                elif write(conn, spec, c["token"], f):
                    out["written"] += 1
                    out["done"] += 1
            log.info(
                "%s v4 facts %s: %s (%.1f s)",
                spec.chain, c["token"][:10],
                f.get("why") or {k: f.get(k) for k in ("dev_share", "bundle_share", "ttg_min")},
                time.monotonic() - t0,
            )
        except Exception as e:
            out["failed"] += 1
            log.warning("%s v4 facts %s failed: %s: %s", spec.chain, c["token"][:10], type(e).__name__, str(e)[:200])
    return out


def run_locked(spec: EvmChainSpec, limit: int = MAX_COINS, *, lock_path: Path | None = None, run_once_fn=None) -> dict:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    lp = lock_path or (config.DATA_DIR / f".{spec.chain}_v4_facts.lock")
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"done": 0, "busy": True}
        return run_once_fn(limit) if run_once_fn is not None else run_once(spec, limit=limit)
