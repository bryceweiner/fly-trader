"""Montra launchpad adapter on Elysium L2 (Chain ID 99901).

Event signatures verified live from https://montramarkets.xyz/docs/abis/events.json (2026-12-08):
- ``TokenLaunched`` (LaunchFactory): atomic token + Uniswap v4 pool creation + optional creator first buy.
- ``PoolRegistered`` (LaunchHook): records fee tier (1/2/3/5/10%), anti-snipe window (up to 30m), and graduation ticks.
- ``Graduated`` (LaunchHook): permanent price-milestone confirmation (16.8x opening price; nothing migrates).
- ``TotalFeeUpdated`` / ``LpFeeActivated`` (LaunchHook): causal fee updates (creator can lower fee to floor; LP fee turns on at 142.6x).
- ``FeeAccrued`` (LaunchHook): 1:1 with every PoolManager Swap, exact hook fee in quote asset.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json

from .. import config
from ..evm import abi, index
from ..evm.spec import EvmChainSpec
from . import launch_router

ZERO = "0x" + "00" * 20
DYNAMIC_FEE = 0x800000
REG_TUPLE = "(address,address,uint24,uint24,uint24,uint24,bool,uint24,uint32,address,bool,uint24,uint24)"

SIGS = {
    "TokenLaunched": "TokenLaunched(address,address,bytes32,uint256,address,bool,uint256,int24,address,bool,uint256,uint256)",
    "PoolRegistered": f"PoolRegistered(bytes32,address,{REG_TUPLE})",
    "Graduated": "Graduated(bytes32)",
    "TotalFeeUpdated": "TotalFeeUpdated(bytes32,uint24,uint24)",
    "LpFeeActivated": "LpFeeActivated(bytes32,uint24)",
    "FeeAccrued": "FeeAccrued(bytes32,bool,int256,uint256,uint256)",
}
TOPIC = {k: abi.event_topic(v) for k, v in SIGS.items()}
NAME = {v: k for k, v in TOPIC.items()}
LAUNCHPAD_EVENTS = ("TokenLaunched", "PoolRegistered", "Graduated", "TotalFeeUpdated", "LpFeeActivated")


def _addr_topic(t: str) -> str:
    return "0x" + t[-40:].lower()


def _words(data: str, types: list[str]) -> list:
    return abi.decode(types, bytes.fromhex(data[2:] if data.startswith("0x") else data))


def decode(log: dict) -> dict | None:
    if not log.get("topics"):
        return None
    name = NAME.get(log["topics"][0].lower())
    if name is None:
        return None
    t, d = log["topics"], log["data"]
    base = {"event": name, "emitter": log["address"].lower(), "block": int(log["blockNumber"], 16), "log_index": int(log["logIndex"], 16),
            "tx_hash": log["transactionHash"], "ts": int(log.get("blockTimestamp") or "0x0", 16) or None}
    if name == "TokenLaunched":
        cfg_id, quote, q_is_0, supply, start_tick, recip, fee_locked, fb_in, fb_out = _words(
            d, ["uint256", "address", "bool", "uint256", "int24", "address", "bool", "uint256", "uint256"])
        return {**base, "token": _addr_topic(t[1]), "creator": _addr_topic(t[2]), "pool_id": t[3].lower(),
                "config_id": int(cfg_id), "quote": quote.lower(), "quote_is_0": bool(q_is_0), "supply_raw": int(supply),
                "start_tick": int(start_tick), "fee_recipient": recip.lower(), "fee_locked": bool(fee_locked),
                "first_buy_in_raw": int(fb_in), "first_buy_out_raw": int(fb_out)}
    if name == "PoolRegistered":
        reg, = _words(d, [REG_TUPLE])
        return {**base, "pool_id": t[1].lower(), "recipient": _addr_topic(t[2]),
                "quote": reg[1].lower(), "total_fee_pips": int(reg[2]), "total_fee_min_pips": int(reg[3]),
                "protocol_fee_pips": int(reg[4]), "lp_fee_pips": int(reg[5]), "fee_locked": bool(reg[6]),
                "early_buy_fee_start_pips": int(reg[7]), "early_buy_fee_window": int(reg[8]),
                "liquidity_sealed": bool(reg[10]), "graduation_ticks": int(reg[11]), "lp_line_ticks": int(reg[12])}
    if name == "Graduated":
        return {**base, "pool_id": t[1].lower()}
    if name == "TotalFeeUpdated":
        old_f, new_f = _words(d, ["uint24", "uint24"])
        return {**base, "pool_id": t[1].lower(), "old_fee_pips": int(old_f), "new_fee_pips": int(new_f)}
    if name == "LpFeeActivated":
        lp_f, = _words(d, ["uint24"])
        return {**base, "pool_id": t[1].lower(), "lp_fee_pips": int(lp_f)}
    if name == "FeeAccrued":
        zfo, amt_spec, fee, proto = _words(d, ["bool", "int256", "uint256", "uint256"])
        return {**base, "pool_id": t[1].lower(), "zero_for_one": bool(zfo), "amount_specified": int(amt_spec),
                "fee_raw": int(fee), "protocol_raw": int(proto)}
    return None


def compute_swap_fee(pool: dict, swap_ev: dict, fee_ev: dict | None, tok_amt: int, q_amt: int) -> tuple[float | None, int | None, int | None, int | None, bool]:
    """Exact causal Montra swap fee fraction (``fee_v = 2``, taken / gross) and anti-snipe detection.

    Per Montra docs (``events.md``):
    - On a buy (``tok_amt > 0``): pool receives net input ``abs(q_amt)`` after hook took ``fee_raw``, so
      ``gross_quote = abs(q_amt) + fee_raw`` and ``hook_frac = fee_raw / gross_quote``.
    - On a sell (``tok_amt < 0``): pool pays out gross ``abs(q_amt)`` and hook takes ``fee_raw`` from it, so
      ``gross_quote = abs(q_amt)`` and ``hook_frac = fee_raw / gross_quote``.
    - Past the LP line, Uniswap v4 charges ``swap_ev['fee']`` pips on top, compounding as
      ``1 - (1 - hook_frac) * (1 - lp_frac)``.
    - Buys inside ``pool['anti_snipe_end']`` (max 30 min post-launch) are flagged ``is_anti_snipe=True`` so their
      transient 99%->tier decay never contaminates steady-state pool fee or minute ``fee_rate``.
    """
    side = 1 if tok_amt > 0 else -1
    lp_frac = float(swap_ev.get("fee") or 0) / 1e6
    anti_end = pool.get("anti_snipe_end")
    sw_ts = swap_ev.get("ts")
    is_snipe = False
    if side > 0 and anti_end is not None and sw_ts is not None:
        end_s = anti_end.timestamp() if hasattr(anti_end, "timestamp") else float(anti_end)
        is_snipe = float(sw_ts) <= end_s

    if fee_ev is not None:
        fee_raw = int(fee_ev["fee_raw"])
        proto_raw = int(fee_ev.get("protocol_raw") or 0)
        creator_raw = max(0, fee_raw - proto_raw)
        gross_q = (abs(q_amt) + fee_raw) if side > 0 else abs(q_amt)
        hook_frac = (fee_raw / gross_q) if gross_q > 0 else None
        if hook_frac is not None:
            eff = 1.0 - (1.0 - min(1.0, hook_frac)) * (1.0 - min(1.0, lp_frac))
        else:
            eff = None
        return eff, 2, fee_raw, creator_raw, is_snipe
    if pool.get("hook_fee") is not None:
        return float(pool["hook_fee"]), int(pool.get("hook_fee_v") or 2), None, None, is_snipe
    return None, None, None, None, is_snipe


class MontraAdapter:
    kind = "montra"

    def launchpad_addresses(self) -> list[str]:
        return [config.MONTRA_FACTORY.lower(), config.MONTRA_HOOK.lower()]

    def launchpad_topics(self) -> list[list[str]]:
        return [[TOPIC[k] for k in LAUNCHPAD_EVENTS]]

    def fee_emitter_and_topic(self) -> tuple[str, str]:
        return config.MONTRA_HOOK.lower(), TOPIC["FeeAccrued"]

    def decode_launchpad(self, log: dict) -> dict | None:
        ev = decode(log)
        return ev if (ev is not None and ev["event"] in LAUNCHPAD_EVENTS) else None

    def decode_fee(self, log: dict) -> dict | None:
        ev = decode(log)
        return ev if (ev is not None and ev["event"] == "FeeAccrued") else None

    def apply_launchpad(self, conn, rpc, events: list[dict], spec: EvmChainSpec) -> dict:
        t_tbl, p_tbl, i_tbl, s_tbl = spec.t("tokens"), spec.t("pools"), spec.t("insiders"), spec.t("scan")
        n = {"launches": 0, "graduations": 0, "pools": 0, "fee_updates": 0}
        # Persist PoolRegistered in scan table so TokenLaunched in a later batch still sees fee tier & graduation_ticks
        reg_by_pid: dict[str, dict] = {}
        for e in events:
            ev = e["event"]
            if ev == "PoolRegistered":
                reg_by_pid[e["pool_id"]] = e
                conn.execute(
                    f"INSERT INTO {s_tbl} (name, block, detail) VALUES (%s, %s, %s) "
                    "ON CONFLICT (name) DO UPDATE SET block = EXCLUDED.block, detail = EXCLUDED.detail, updated_at = now()",
                    (f"montra_reg:{e['pool_id']}", int(e["block"]), json.dumps(e, default=str)),
                )
                anti_end = datetime.fromtimestamp(e["ts"] + e["early_buy_fee_window"], timezone.utc) if (e.get("ts") and e["early_buy_fee_window"] > 0) else None
                hook_fee = e["total_fee_pips"] / 1e6
                conn.execute(f"UPDATE {p_tbl} SET hook_fee = %s, hook_fee_v = 2, anti_snipe_end = %s WHERE pool_id = %s",
                             (hook_fee, anti_end, e["pool_id"]))
                conn.execute(f"UPDATE {t_tbl} SET total_fee_pips = %s, anti_snipe_end = %s WHERE pool_id = %s",
                             (e["total_fee_pips"], anti_end, e["pool_id"]))
            elif ev == "TokenLaunched":
                a = index.ensure_asset(conn, rpc, spec, e["quote"])
                tok = e["token"]; q = a["asset"]; pid = e["pool_id"]
                c0, c1 = sorted([q, tok], key=lambda x: int(x, 16))
                reg = reg_by_pid.get(pid)
                if reg is None:
                    rr = conn.execute(f"SELECT detail FROM {s_tbl} WHERE name = %s", (f"montra_reg:{pid}",)).fetchone()
                    if rr and rr["detail"]:
                        reg = rr["detail"] if isinstance(rr["detail"], dict) else json.loads(rr["detail"])
                        reg_by_pid[pid] = reg
                anti_end = datetime.fromtimestamp(e["ts"] + reg["early_buy_fee_window"], timezone.utc) if (reg and e.get("ts") and reg["early_buy_fee_window"] > 0) else None
                hook_fee = (reg["total_fee_pips"] / 1e6) if reg else None
                total_pips = reg["total_fee_pips"] if reg else None
                grad_from_birth = bool(reg and reg["graduation_ticks"] == 0)
                status = "graduated" if grad_from_birth else "curve"
                conn.execute(
                    f"INSERT INTO {t_tbl} (token, launch_block, launch_ts, launch_tx, creator, quote_asset, quote_class, decimals, supply_raw, "
                    "dev_quote_in_raw, dev_tokens_raw, pool_id, status, graduated_at, grad_block, curve_indexed, anti_snipe_end, start_tick, total_fee_pips) "
                    "VALUES (%s,%s,to_timestamp(%s),%s,%s,%s,%s,18,%s,%s,%s,%s,%s,%s,%s,true,%s,%s,%s) ON CONFLICT (token) DO NOTHING",
                    (tok, e["block"], e["ts"], e["tx_hash"], e["creator"], q, a["class"], e["supply_raw"],
                     e["first_buy_in_raw"], e["first_buy_out_raw"], pid, status,
                     datetime.fromtimestamp(e["ts"], timezone.utc) if (grad_from_birth and e.get("ts")) else None,
                     e["block"] if grad_from_birth else None, anti_end, e["start_tick"], total_pips))
                conn.execute(
                    f"INSERT INTO {p_tbl} (pool_id, token, currency0, currency1, token_is_0, fee, tick_spacing, hooks, quote_asset, init_block, init_ts, "
                    "init_tx, is_launchpad, kind, indexed, hook_fee, hook_fee_v, anti_snipe_end) "
                    "VALUES (%s,%s,%s,%s,%s,%s,200,%s,%s,%s,to_timestamp(%s),%s,true,'montra',%s,%s,2,%s) "
                    "ON CONFLICT (pool_id) DO UPDATE SET token = EXCLUDED.token, is_launchpad = true, "
                    "indexed = (" + p_tbl + ".indexed OR EXCLUDED.indexed), "
                    "hook_fee = COALESCE(EXCLUDED.hook_fee, " + p_tbl + ".hook_fee), "
                    "anti_snipe_end = COALESCE(EXCLUDED.anti_snipe_end, " + p_tbl + ".anti_snipe_end)",
                    (pid, tok, c0, c1, c0 == tok, DYNAMIC_FEE, config.MONTRA_HOOK.lower(), q, e["block"], e["ts"], e["tx_hash"],
                     grad_from_birth, hook_fee, anti_end))
                conn.execute(f"INSERT INTO {i_tbl} (mint, wallet, kind) VALUES (%s, %s, 'dev') ON CONFLICT DO NOTHING", (tok, e["creator"]))
                conn.execute(f"DELETE FROM {s_tbl} WHERE name = %s", (f"montra_reg:{pid}",))
                n["launches"] += 1; n["pools"] += 1
                if grad_from_birth:
                    n["graduations"] += 1
            elif ev == "Graduated":
                pid = e["pool_id"]
                conn.execute(f"UPDATE {t_tbl} SET status = 'graduated', graduated_at = COALESCE(graduated_at, to_timestamp(%s)), "
                             "grad_block = COALESCE(grad_block, %s), curve_indexed = true, updated_at = now() WHERE pool_id = %s",
                             (e["ts"], e["block"], pid))
                conn.execute(f"UPDATE {p_tbl} SET indexed = true WHERE pool_id = %s", (pid,))
                n["graduations"] += 1
            elif ev == "TotalFeeUpdated":
                pid = e["pool_id"]; nf = e["new_fee_pips"] / 1e6
                conn.execute(f"UPDATE {p_tbl} SET hook_fee = %s, hook_fee_v = 2 WHERE pool_id = %s", (nf, pid))
                conn.execute(f"UPDATE {t_tbl} SET total_fee_pips = %s, updated_at = now() WHERE pool_id = %s", (e["new_fee_pips"], pid))
                n["fee_updates"] += 1
            elif ev == "LpFeeActivated":
                conn.execute(f"UPDATE {p_tbl} SET lp_fee = %s WHERE pool_id = %s", (e["lp_fee_pips"] / 1e6, e["pool_id"]))
                n["fee_updates"] += 1
        return n

    def swap_fee(self, pool: dict, ev: dict, fee_ev: dict | None, tok_amt: int, q_amt: int):
        return compute_swap_fee(pool, ev, fee_ev, tok_amt, q_amt)

    def fallback_swap_plan(self, rpc, pool: dict, account: str, tin: str, tout: str, amount_in: int, slippage_bps: float, spec: EvmChainSpec):
        if (pool.get("hooks") or "").lower() == config.MONTRA_HOOK.lower():
            return launch_router.build_plan(rpc, pool, account, tin, tout, amount_in, slippage_bps)
        return None
