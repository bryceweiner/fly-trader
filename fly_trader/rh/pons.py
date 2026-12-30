"""Pons V2 events (Robinhood Chain), pinned from chain data on 2026-09-28: topic0 = keccak of each signature below matched
the logs the factory, launch router, curves, meme hook and launch locker emit (the explorer's verified sources sit behind a
bot wall). Argument roles were read from real transactions (a launch: mint Transfer 0 → curve; the router's buy for the
deployer; the curve's buy/sell with a 1 % fee word).

Emitters: TokenLaunched / LaunchSwept / PoolGraduated / GraduationTokensPermanentlyLocked — the V2 factory; Launched — the
launch router (the deployer's own first buy); CurveBuy / CurveSell — each launch's own curve contract; PoolRegistered /
HookFeeCollected — the meme hook; TokenSupplyLocked / PositionLocked — the launch locker.
"""
from __future__ import annotations

from .. import config
from . import abi

ZERO = "0x" + "00" * 20
PONS_DECIMALS = 18
SIGS = {
    "TokenLaunched": "TokenLaunched(address,address,address,address,uint256,uint256)",      # token, curve, deployer (indexed); pairToken, ?, graduationThreshold
    "Launched": "Launched(address,address,address,address,uint256,uint256)",                # token, curve, deployer (indexed); recipient, quoteIn, tokensOut
    "CurveBuy": "CurveBuy(address,address,uint256,uint256,uint256,uint256)",                # buyer, recipient (indexed); quoteIn, tokensOut, fee, tax
    "CurveSell": "CurveSell(address,address,uint256,uint256,uint256,uint256)",              # seller, recipient (indexed); tokensIn, quoteOut, fee, tax
    "LaunchSwept": "LaunchSwept(address,uint256,uint256)",                                  # token (indexed); quoteOut, tokenOut
    "PoolGraduated": "PoolGraduated(address,uint256,uint256,uint256)",                      # token (indexed); positionId, tokenAmount, pairTokenAmount
    "GraduationTokensPermanentlyLocked": "GraduationTokensPermanentlyLocked(address,uint256)",
    "PoolRegistered": "PoolRegistered(bytes32,address,address,address)",                    # poolId (indexed); memecoin, quoteToken, creator
    "HookFeeCollected": "HookFeeCollected(bytes32,address,uint256,uint256)",                # poolId (indexed); currency, feeAmount, taxAmount
    "TokenSupplyLocked": "TokenSupplyLocked(address,uint256)",
    "PositionLocked": "PositionLocked(address,uint256)",
}
TOPIC = {k: abi.event_topic(v) for k, v in SIGS.items()}
NAME = {v: k for k, v in TOPIC.items()}
FACTORY_EVENTS = ("TokenLaunched", "LaunchSwept", "PoolGraduated", "GraduationTokensPermanentlyLocked")
CURVE_EVENTS = ("CurveBuy", "CurveSell")
HOOK_EVENTS = ("PoolRegistered", "HookFeeCollected")


def _addr_topic(t: str) -> str:
    return "0x" + t[-40:].lower()


def _words(data: str, types: list[str]) -> list:
    return abi.decode(types, bytes.fromhex(data[2:] if data.startswith("0x") else data))


def decode(log: dict) -> dict | None:
    """One Pons log → a dict with ``event`` and its fields (addresses lowercase), or None for an event we do not use."""
    if not log.get("topics"):
        return None
    name = NAME.get(log["topics"][0].lower())
    if name is None:
        return None
    t, d = log["topics"], log["data"]
    base = {"event": name, "emitter": log["address"].lower(), "block": int(log["blockNumber"], 16), "log_index": int(log["logIndex"], 16),
            "tx_hash": log["transactionHash"], "ts": int(log.get("blockTimestamp") or "0x0", 16) or None}
    if name == "TokenLaunched":
        pair, x, thr = _words(d, ["address", "uint256", "uint256"])
        return {**base, "token": _addr_topic(t[1]), "curve": _addr_topic(t[2]), "deployer": _addr_topic(t[3]), "pair_token": pair, "word1": x, "threshold_raw": thr}
    if name == "Launched":
        rcpt, qin, tout = _words(d, ["address", "uint256", "uint256"])
        return {**base, "token": _addr_topic(t[1]), "curve": _addr_topic(t[2]), "deployer": _addr_topic(t[3]), "recipient": rcpt, "quote_in_raw": qin, "tokens_out_raw": tout}
    if name in CURVE_EVENTS:
        a, b, fee, tax = _words(d, ["uint256"] * 4)
        side = 1 if name == "CurveBuy" else -1
        return {**base, "side": side, "trader": _addr_topic(t[1]), "recipient": _addr_topic(t[2]),
                "quote_raw": a if side > 0 else b, "tokens_raw": b if side > 0 else a, "fee_raw": fee, "tax_raw": tax}
    if name == "LaunchSwept":
        q, tok = _words(d, ["uint256", "uint256"])
        return {**base, "token": _addr_topic(t[1]), "quote_out_raw": q, "token_out_raw": tok}
    if name == "PoolGraduated":
        pos, tok, q = _words(d, ["uint256", "uint256", "uint256"])
        return {**base, "token": _addr_topic(t[1]), "position_id": pos, "token_amount_raw": tok, "pair_amount_raw": q}
    if name in ("GraduationTokensPermanentlyLocked", "TokenSupplyLocked"):
        return {**base, "token": _addr_topic(t[1]), "amount_raw": _words(d, ["uint256"])[0]}
    if name == "PoolRegistered":
        meme, quote, creator = _words(d, ["address", "address", "address"])
        return {**base, "pool_id": t[1].lower(), "token": meme, "quote_asset": quote, "creator": creator}
    if name == "HookFeeCollected":
        cur, fee, tax = _words(d, ["address", "uint256", "uint256"])
        return {**base, "pool_id": t[1].lower(), "currency": cur, "fee_raw": fee, "tax_raw": tax}
    if name == "PositionLocked":
        return {**base, "owner": _addr_topic(t[1]), "token_id": int(t[2], 16)}
    return None


LAUNCHPAD_EVENTS = tuple(k for k in (*FACTORY_EVENTS, "Launched", *HOOK_EVENTS) if k != "HookFeeCollected")


class PonsAdapter:
    """Pons V2 launchpad adapter for Robinhood Chain."""

    kind = "pons"

    def launchpad_addresses(self) -> list[str]:
        return [config.PONS_FACTORY.lower(), config.PONS_ROUTER.lower(), config.PONS_HOOK.lower()]

    def launchpad_topics(self) -> list[list[str]]:
        return [[TOPIC[k] for k in LAUNCHPAD_EVENTS]]

    def fee_emitter_and_topic(self) -> tuple[str, str]:
        return config.PONS_HOOK.lower(), TOPIC["HookFeeCollected"]

    def decode_launchpad(self, log: dict) -> dict | None:
        ev = decode(log)
        return ev if (ev is not None and ev["event"] != "HookFeeCollected") else None

    def decode_fee(self, log: dict) -> dict | None:
        ev = decode(log)
        return ev if (ev is not None and ev["event"] == "HookFeeCollected") else None

    def apply_launchpad(self, conn, rpc, events: list[dict], spec) -> dict:
        from ..evm import index as evm_index
        t_tbl, a_tbl, p_tbl, i_tbl = spec.t("tokens"), spec.t("assets"), spec.t("pools"), spec.t("insiders")
        lp_col = spec.lp_col
        n = {"launches": 0, "curve_trades": 0, "graduations": 0, "pools": 0}
        for e in events:
            ev = e["event"]
            if ev == "TokenLaunched":
                a = evm_index.ensure_asset(conn, rpc, spec, e["pair_token"])
                conn.execute(
                    f"INSERT INTO {t_tbl} (token, launch_block, launch_ts, launch_tx, creator, curve, quote_asset, quote_class, decimals, supply_raw) "
                    "VALUES (%s, %s, to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (token) DO NOTHING",
                    (e["token"], e["block"], e["ts"], e["tx_hash"], e["deployer"], e["curve"], a["asset"], a["class"], PONS_DECIMALS, 10 ** 27),
                )
                conn.execute(
                    f"INSERT INTO {a_tbl} (asset, class, decimals, graduation_threshold_raw) VALUES (%s, %s, %s, %s) "
                    "ON CONFLICT (asset) DO UPDATE SET graduation_threshold_raw = EXCLUDED.graduation_threshold_raw",
                    (a["asset"], a["class"], a["decimals"], e["threshold_raw"]),
                )
                conn.execute(f"INSERT INTO {i_tbl} (mint, wallet, kind) VALUES (%s, %s, 'dev') ON CONFLICT DO NOTHING", (e["token"], e["deployer"]))
                n["launches"] += 1
            elif ev == "Launched":
                conn.execute(
                    f"UPDATE {t_tbl} SET dev_quote_in_raw = COALESCE(dev_quote_in_raw, 0) + %s, dev_tokens_raw = COALESCE(dev_tokens_raw, 0) + %s WHERE token = %s",
                    (e["quote_in_raw"], e["tokens_out_raw"], e["token"]),
                )
                conn.execute(f"INSERT INTO {i_tbl} (mint, wallet, kind) VALUES (%s, %s, 'dev') ON CONFLICT DO NOTHING", (e["token"], e["recipient"]))
            elif ev == "PoolGraduated":
                conn.execute(
                    f"UPDATE {t_tbl} SET graduated_at = to_timestamp(%s), grad_block = %s, grad_position_id = %s, grad_token_raw = %s, grad_quote_raw = %s, "
                    "status = 'graduated', updated_at = now() WHERE token = %s",
                    (e["ts"], e["block"], e["position_id"], e["token_amount_raw"], e["pair_amount_raw"], e["token"]),
                )
                n["graduations"] += 1
            elif ev == "PoolRegistered":
                q = e["quote_asset"]; tok = e["token"]
                c0, c1 = sorted([q, tok], key=lambda x: int(x, 16))
                conn.execute(
                    f"INSERT INTO {p_tbl} (pool_id, token, currency0, currency1, token_is_0, fee, tick_spacing, hooks, quote_asset, init_block, init_ts, {lp_col}) "
                    "VALUES (%s, %s, %s, %s, %s, 0, 200, %s, %s, %s, to_timestamp(%s), true) "
                    f"ON CONFLICT (pool_id) DO UPDATE SET {lp_col} = true, token = EXCLUDED.token",
                    (e["pool_id"], tok, c0, c1, c0 == tok, config.PONS_HOOK.lower(), q, e["block"], e["ts"]),
                )
                conn.execute(
                    f"UPDATE {t_tbl} SET pool_id = %s, status = 'graduated', graduated_at = COALESCE(graduated_at, to_timestamp(%s)) WHERE token = %s",
                    (e["pool_id"], e["ts"], tok),
                )
                n["pools"] += 1
                conn.execute(f"UPDATE {t_tbl} SET curve_until = COALESCE(curve_until, %s) WHERE token = %s", (e["block"], tok))
        return n

    def swap_fee(self, pool: dict, ev: dict, fee_ev: dict | None, tok_amt: int, q_amt: int) -> tuple[float | None, int | None, int | None, int | None, bool]:
        if fee_ev is not None:
            gross = abs(tok_amt) if fee_ev["currency"] == pool["token"] else abs(q_amt)
            taken = int(fee_ev["fee_raw"]) + int(fee_ev["tax_raw"])
            fee_frac = (taken / gross) if gross > 0 else None
            return fee_frac, 2, int(fee_ev["fee_raw"]), int(fee_ev["tax_raw"]), False
        if pool.get("hook_fee") is not None:
            return float(pool["hook_fee"]), pool.get("hook_fee_v"), None, None, False
        return None, None, None, None, False

    def fallback_swap_plan(self, rpc, pool: dict, account: str, tin: str, tout: str, amount_in: int, slippage_bps: float, spec):
        return None
