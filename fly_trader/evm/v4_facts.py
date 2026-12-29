"""Plain v4 launch-facts worker (parameterized by ``EvmChainSpec``): fills creator/dev/bundle/HHI on ``<prefix>meta``."""
from __future__ import annotations

import fcntl
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone

from .. import config
from ..db.connection import transaction
from . import index, meta, prices, token_check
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
MAX_COINS = 20
CODE_BATCH = 8


class Codes:
    def __init__(self, rpc, pm: str):
        self.rpc = rpc; self.pm = pm.lower(); self.size: dict[str, int] = {ZERO: 0}

    def need(self, addrs) -> None:
        todo = sorted({a for a in addrs if a not in self.size and a != self.pm})
        for i in range(0, len(todo), CODE_BATCH):
            ch = todo[i:i + CODE_BATCH]
            for a, v in zip(ch, self.rpc.batch([("eth_getCode", [a, "latest"]) for a in ch])):
                if not isinstance(v, str):
                    raise RuntimeError(f"no code size for {a}")
                self.size[a] = (len(v) - 2) // 2

    def wallet(self, a: str) -> bool:
        return a != self.pm and self.size.get(a, 0) <= WALLET_CODE


def launch(token: str, rows: list[tuple], codes: Codes, pm: str) -> dict | None:
    pm = pm.lower(); token = token.lower()
    minted = sum(float(r[4]) for r in rows if r[2] == ZERO)
    if minted <= 0:
        return None
    first = next(r for r in rows if r[2] == ZERO)
    out = {"minted": minted, "mint_block": first[0], "mint_tx": first[1], "L": None}
    payees: dict[str, set] = defaultdict(set)
    for _b, _t, s, d, _v in rows:
        if s != ZERO:
            payees[s].add(d)
    run: dict[str, float] = defaultdict(float); big = {pm}
    for b, _t, s, d, v in rows:
        v = float(v); run[s] -= v; run[d] += v
        if s == ZERO or v <= 0 or d in DEAD or d == token:
            continue
        if run[d] / minted >= BIG and d not in big:
            codes.need([d]); big.add(d)
        if s in big and not codes.wallet(s) and d not in big:
            out["L"] = b; break
    if out["L"] is None:
        return out
    bal: dict[str, float] = defaultdict(float)
    for b, _t, s, d, v in rows:
        if b > out["L"]:
            break
        bal[s] -= float(v); bal[d] += float(v)
    hold = {a: v for a, v in bal.items() if a != pm and a not in DEAD and a != token and v / minted >= MIN_SHARE}
    codes.need(hold)
    market = {a for a in hold if not codes.wallet(a) and len(payees[a]) >= MARKET_PAYEES}
    owned = {a: v / minted for a, v in hold.items() if a not in market}
    rest = [v for a, v in bal.items() if v > 0 and a != pm and a not in DEAD and a != token and a not in market]
    total = sum(rest)
    out.update(owned=owned, hhi=sum((v / total) ** 2 for v in rest) if rest else None)
    return out


def _transfers(rpc, token: str, lo: int, hi: int) -> list[tuple]:
    logs = index._get_logs(rpc, [token], lo, hi, [index.TRANSFER])
    logs.sort(key=lambda x: (int(x["blockNumber"], 16), int(x["logIndex"], 16)))
    return [(int(x["blockNumber"], 16), x["transactionHash"], "0x" + x["topics"][1][-40:].lower(),
             "0x" + x["topics"][2][-40:].lower(), int(x["data"], 16) if x["data"] not in ("0x", "") else 0)
            for x in logs if len(x.get("topics") or []) >= 3]


def _find_launch(rpc, token: str, init_block: int, head: int, codes: Codes, pm: str) -> dict | None:
    """Scan full token transfer history from block 0 (matching rh/v4_facts.py) with progressive window expansion."""
    hi = min(head, init_block + AFTER_INIT)
    rows = _transfers(rpc, token, 0, hi)
    info = launch(token, rows, codes, pm)
    for w in WINDOWS:
        if info is None or info["L"] is not None or hi >= head:
            break
        to = min(head, init_block + w)
        if to > hi:
            rows += _transfers(rpc, token, hi + 1, to)
            hi = to
            info = launch(token, rows, codes, pm)
    if info is not None and info["L"] is not None and info["L"] + AFTER_L > hi and hi < head:
        to = min(head, info["L"] + AFTER_L)
        rows += _transfers(rpc, token, hi + 1, to)
        info = launch(token, rows, codes, pm)
    return info


def run_once(spec: EvmChainSpec, limit: int = MAX_COINS, rpc=None) -> dict:
    rpc = rpc or logs_rpc(spec); pm = spec.pool_manager()
    m_tbl, v4_tbl, p_tbl, i_tbl, s_tbl = spec.t("meta"), spec.t("v4_tokens"), spec.t("pools"), spec.t("insiders"), spec.t("swaps")
    with transaction() as conn:
        todo = conn.execute(
            f"SELECT m.mint, v.first_block, v.quote_asset FROM {m_tbl} m JOIN {v4_tbl} v ON v.token = m.mint "
            f"WHERE m.source = 'v4' AND COALESCE(m.curve_known, 0) < 0.5 AND v.status = 'ok' AND v.first_block IS NOT NULL "
            f"ORDER BY m.graduated_at DESC LIMIT %s", (limit,)).fetchall()
    codes = Codes(rpc, pm); done = refused = 0
    head = rpc.block_number() if todo else 0
    for r in todo:
        tok = r["mint"]; fb = int(r["first_block"])
        try:
            info = _find_launch(rpc, tok, fb, head, codes, pm)
            if not info or info["L"] is None:
                continue
            tx = rpc.tx_by_hash(info["mint_tx"])
            creator = (tx.get("from") or "").lower() if tx else None
            if not creator or token_check.creator_can_move(rpc, tok, creator, pm, deployer=creator):
                with transaction() as conn:
                    conn.execute(f"UPDATE {v4_tbl} SET status = 'refused', reason = 'creator can move holder tokens' WHERE token = %s", (tok,))
                    conn.execute(f"UPDATE {p_tbl} SET indexed = false WHERE token = %s AND NOT is_launchpad", (tok,))
                refused += 1; continue
            blk_L = rpc.block(info["L"]); blk_m = rpc.block(info["mint_block"])
            ts_L = datetime.fromtimestamp(int(blk_L["timestamp"], 16), timezone.utc)
            ts_m = datetime.fromtimestamp(int(blk_m["timestamp"], 16), timezone.utc)
            owned = info["owned"] or {}
            dev_share = float(owned.get(creator, 0.0)) if creator else 0.0
            bundle_share = sum(v for a, v in owned.items() if a != creator)
            with transaction() as conn:
                sw0 = conn.execute(f"SELECT resq_q FROM {s_tbl} WHERE token = %s AND resq_q IS NOT NULL ORDER BY block, log_index LIMIT 1", (tok,)).fetchone()
                base, _ = prices.base_native(conn, spec, r["quote_asset"], ts_L)
                rq0 = float(sw0["resq_q"]) * base if (sw0 and base is not None) else None
                hist = meta._history(conn, spec, creator, ts_m, ts_L, tok)
                conn.execute(
                    f"UPDATE {m_tbl} SET creator = COALESCE(%s, creator), create_ts = %s, graduated_at = %s, ttg_min = %s, "
                    "dev_share = %s, dev_hold_share = %s, bundle_share = %s, grad_hhi = %s, rq0 = COALESCE(%s, rq0), "
                    "prior_launches = %s, prior_grads = %s, prior_known = %s, prior_rug_share = %s, prior_moon_share = %s, "
                    "curve_known = 1.0, updated_at = now() WHERE mint = %s",
                    (creator, ts_m, ts_L, (ts_L - ts_m).total_seconds() / 60.0, dev_share, dev_share, bundle_share, info["hhi"], rq0,
                     hist["prior_launches"], hist["prior_grads"], hist["prior_known"], hist["prior_rug_share"], hist["prior_moon_share"], tok))
                conn.execute(f"UPDATE {v4_tbl} SET creator = COALESCE(%s, creator) WHERE token = %s", (creator, tok))
                for w in owned:
                    conn.execute(f"INSERT INTO {i_tbl} (mint, wallet, kind) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                                 (tok, w, "dev" if w == creator else "bundle"))
            done += 1
        except Exception as e:
            log.warning("%s v4_facts %s: %s", spec.chain, tok[:12], str(e)[:160])
    return {"done": done, "refused": refused}


def run_locked(spec: EvmChainSpec, limit: int = MAX_COINS) -> dict:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.DATA_DIR / f".{spec.chain}_v4_facts.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"done": 0, "busy": True}
        return run_once(spec, limit=limit)
