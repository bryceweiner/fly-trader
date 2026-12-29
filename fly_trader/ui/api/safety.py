"""Safety & wallet: both chains' bot wallets (balance in USD, withdrawals to your own wallets), the trading rails and their
controls, the configured mode and limits, maintenance.

Real money leaves only through ``safety.withdraw``, and in THIS process: the Solana withdrawal takes the live broker's
in-process lock (execution/broker_live._INFLIGHT) so a swap's balance delta never contains a withdrawal — which is why the
console hosts the trading engine's thread. Nothing the browser sends is trusted: the blockers, the destination and the plan
are checked again before anything is signed, one withdrawal per chain is in flight at a time, and a dialog opening sends at
most once. Every other guard the page shows by disabling a button (a tripped switch, a stopped engine) is enforced here too."""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from ... import config, markets
from ...agent import live_first, rails
from ...db.apilog import record_event
from ...db.connection import transaction
from ...db.queries import q, q1
from ...logging_setup import scrub
from ...ops import wallets
from .. import runtime
from ..cache import ttl_cache
from ..hub import ActionError, TopicError, action, topic
from ..state import amount, hl_enabled, hl_has_account, kalshi_enabled, runs_elsewhere, usd

log = logging.getLogger(__name__)

BASE_UNITS = {"sol": config.LAMPORTS_PER_SOL, "rh": 10 ** 18, "rh_spot": 10 ** 18, "ely": 10 ** 18}
PRICE_SOURCE = {
    "sol": "Jupiter",
    "rh": "KyberSwap ETH→USDG",
    "rh_spot": "KyberSwap ETH→USDG",
    "ely": "KyberSwap HYPE→USDC",
    "hyperliquid": "Hyperliquid L1",
    "hl_spot": "Hyperliquid Spot",
}
NO_WALLET = {
    "sol": "No wallet yet: run `fly-trader wallet new`, then fund it with SOL.",
    "rh": "No wallet yet: run `fly-trader rh-wallet new`, then fund it with ETH on Robinhood Chain.",
    "rh_spot": "No Robinhood Chain — Spot bot wallet yet. Set RH_SPOT_BOT_ADDRESS / RH_SPOT_BOT_PRIVATE_KEY in .env (distinct from RH Memecoins), then fund it with ETH.",
    "ely": "No wallet yet: run `fly-trader ely-wallet new`, then fund it with HYPE on Elysium.",
    "hyperliquid": "No dedicated Hyperliquid Perps wallet yet. Set HL_WALLET_ADDRESS / HL_PRIVATE_KEY in .env (distinct from Elysium/RH/Spot), then deposit USDC on Hyperliquid.",
    "hl_spot": "No dedicated Hyperliquid Spot wallet yet. Set HL_SPOT_WALLET_ADDRESS / HL_SPOT_PRIVATE_KEY in .env (distinct from Perps/Elysium/RH/RH Spot), then deposit USDC on Hyperliquid.",
}
CIRCUITS = {   # id → (section, card title, what it guards)
    rails.SOLANA_CIRCUIT: ("Memecoins", "Trading rails", "Solana memecoin"),
    rails.RH_CIRCUIT: ("Robinhood Chain — Memecoins", "Robinhood Chain Memecoins trading rails", "Robinhood Chain memecoin"),
    rails.ELY_CIRCUIT: ("Elysium memecoins", "Elysium trading rails", "Elysium memecoin"),
    rails.KALSHI_CIRCUIT: ("Prediction markets", "Kalshi trading rails", "Kalshi"),
    rails.HYPERLIQUID_CIRCUIT: ("Hyperliquid — Perps", "Hyperliquid Perps trading rails", "Hyperliquid perp"),
    rails.RH_SPOT_CIRCUIT: ("Robinhood Chain — Spot", "Robinhood Chain Spot trading rails", "Robinhood Chain spot"),
    rails.HL_SPOT_CIRCUIT: ("Hyperliquid — Spot", "Hyperliquid Spot trading rails", "Hyperliquid spot"),
}
CIRCUIT_CHAIN = {
    rails.SOLANA_CIRCUIT: "sol",
    rails.RH_CIRCUIT: "rh",
    rails.ELY_CIRCUIT: "ely",
    rails.KALSHI_CIRCUIT: "kalshi",
    rails.HYPERLIQUID_CIRCUIT: "hyperliquid",
    rails.RH_SPOT_CIRCUIT: "rh_spot",
    rails.HL_SPOT_CIRCUIT: "hl_spot",
}
CIRCUIT_NAME = {
    rails.SOLANA_CIRCUIT: "Solana",
    rails.RH_CIRCUIT: "Robinhood Chain — Memecoins",
    rails.ELY_CIRCUIT: "Elysium",
    rails.KALSHI_CIRCUIT: "Kalshi",
    rails.HYPERLIQUID_CIRCUIT: "Hyperliquid — Perps",
    rails.RH_SPOT_CIRCUIT: "Robinhood Chain — Spot",
    rails.HL_SPOT_CIRCUIT: "Hyperliquid — Spot",
}
_WD = threading.Lock()                     # guards the two sets below
_WD_INFLIGHT: set[str] = set()             # chains with a withdrawal being sent right now
_WD_USED: OrderedDict[str, None] = OrderedDict()     # dialog openings that already sent (one withdrawal per opening)
_WD_USED_KEY = "wd_used_openings"
_WD_USED_MAX = 512
_WD_USED_LOCK_KEY = 0x666C795F77647573     # "fly_wdus": serializes cross-process opening id claims
_RAILS = threading.Lock()                  # a rails check and its write happen together
_RESET = threading.Lock()                  # one reset at a time, and never while an engine starts (processes.start)
_RESET_LOCK_KEY = 0x666C795F72657365       # "fly_rese": cross-process reset / engine-start exclusion


def _claim_opening(opening: str) -> None:
    """Atomically check and persist a withdrawal dialog opening id across process restarts."""
    now = time.time()
    with transaction() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_WD_USED_LOCK_KEY,))
        row = conn.execute("SELECT value FROM ui_settings WHERE key = %s FOR UPDATE", (_WD_USED_KEY,)).fetchone()
        raw = row["value"] if row else {}
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raw = {}
        used = dict(raw) if isinstance(raw, dict) else {}
        if opening in _WD_USED or opening in used:
            raise ActionError("This withdraw window already sent one withdrawal: close it and open a new one to send another.")
        used[opening] = now
        if len(used) > _WD_USED_MAX:
            keep = sorted(used.items(), key=lambda kv: float(kv[1]) if isinstance(kv[1], (int, float)) else 0.0)[-_WD_USED_MAX:]
            used = dict(keep)
        conn.execute(
            "INSERT INTO ui_settings (key, value) VALUES (%s, %s::jsonb) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (_WD_USED_KEY, json.dumps(used)),
        )


@ttl_cache(15)
def wallet_summary(chain: str) -> dict:
    return wallets.summary(chain)


@ttl_cache(10)
def withdraw_limits(chain: str, to: str) -> dict:
    return wallets.limits(chain, to)


def short(a: str | None) -> str:
    return f"{a[:6]}…{a[-4:]}" if a else "—"


def _has_open_rh_spot() -> bool:
    """True if any live RH Spot position or unsettled intent/tx is active (keeps Circuit 6 & wallet visible even if disabled)."""
    return live_first.has_open_rh_spot()


def _show_rh_spot() -> bool:
    return bool((config.RH_ENABLED and config.RH_SPOT_ENABLED) or _has_open_rh_spot())


def _chains() -> list[str]:
    return [m.chain for m in markets.enabled()] + (["rh_spot"] if _show_rh_spot() else [])


def _chain_meta(c: str) -> tuple[str, str]:
    """Return ``(display_name, unit)`` for any withdrawable wallet chain (including ``rh_spot``)."""
    if c == "rh_spot":
        return "Robinhood Chain — Spot", "ETH"
    spec = markets.MARKETS[c]
    return spec.name, spec.unit


def _chain(params: dict, in_action: bool = False) -> str:
    c = params.get("chain")
    if c not in _chains():
        raise ActionError(f"no wallet {c!r} on this install", 400) if in_action else TopicError(f"no wallet {c!r} on this install")
    return c


def _amount(v) -> float | None:
    """The amount typed in the form, in the chain's coin, at the 6 decimals the form shows (what the button names is what
    goes out); None when empty. Raises ValueError for anything but a finite number ≥ 0."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError(v)
    return round(float(v), 6)


def _blockers(chain: str) -> list[str]:
    """Why this console cannot withdraw from ``chain`` (wallets.withdraw_blockers, plus: an observer never signs, and a Solana
    withdrawal must share the trading engine's process, whose swaps hold the lock it takes)."""
    try:
        out = list(wallets.withdraw_blockers(chain))
    except Exception as e:                                             # noqa: BLE001 — never let a key error's text out
        out = [f"cannot check the wallet's key ({type(e).__name__})"]
    sup = runtime.sup()
    if isinstance(sup, runtime.Observer):
        out.append("this console only observes (fly-trader ui --observe): withdraw from the console that hosts the trading engine")
    elif chain == "sol" and (why := runs_elsewhere("runner")):
        out.append(f"the trading engine runs outside this console ({why}), so its swaps would not share the withdrawal's lock")
    return out


@ttl_cache(20)
def hl_wallet_summary(addr: str) -> dict:
    """Read-only live Hyperliquid clearinghouse & spot USDC balance snapshot for ``addr`` (zero keys needed)."""
    out = {"chain": "hyperliquid", "unit": "USDC", "address": addr or None, "native": None, "error": None,
           "n_open": 0, "positions": 0.0, "marked_at": None, "price_usd": 1.0, "price_at": None,
           "native_usd": None, "positions_usd": 0.0, "total_usd": None,
           "perp_equity_usd": None, "perp_withdrawable_usd": None, "spot_usdc_free": None, "open_orders": 0}
    if not addr:
        return out
    try:
        import httpx
        url = config.HL_API_URL
        with httpx.Client(timeout=5.0) as cli:
            r_chs = cli.post(url, json={"type": "clearinghouseState", "user": addr})
            r_chs.raise_for_status()
            chs = r_chs.json()
            if not isinstance(chs, dict):
                raise ValueError(f"unexpected clearinghouseState payload: {type(chs).__name__}")
            ms = chs.get("marginSummary") or {}
            if not isinstance(ms, dict):
                raise ValueError(f"unexpected marginSummary payload: {type(ms).__name__}")
            perp_eq = float(ms.get("accountValue") or 0.0)
            perp_wd = float(chs.get("withdrawable") or 0.0)
            raw_aps = chs.get("assetPositions") or []
            if not isinstance(raw_aps, list):
                raise ValueError(f"unexpected assetPositions payload: {type(raw_aps).__name__}")
            aps = [
                p for p in raw_aps
                if isinstance(p, dict) and abs(float(((p.get("position") or {}).get("szi")) or 0.0)) > 1e-12
            ]
            pos_ntl = sum(abs(float(((p.get("position") or {}).get("positionValue")) or 0.0)) for p in aps)
            r_schs = cli.post(url, json={"type": "spotClearinghouseState", "user": addr})
            r_schs.raise_for_status()
            schs = r_schs.json()
            if not isinstance(schs, dict):
                raise ValueError(f"unexpected spotClearinghouseState payload: {type(schs).__name__}")
            spot_usdc = 0.0
            for b in schs.get("balances") or []:
                if isinstance(b, dict) and str(b.get("coin") or "").upper() == "USDC":
                    spot_usdc = max(0.0, float(b.get("total") or 0.0) - float(b.get("hold") or 0.0))
            r_oo = cli.post(url, json={"type": "openOrders", "user": addr})
            r_oo.raise_for_status()
            oo = r_oo.json()
            if not isinstance(oo, list):
                raise ValueError(f"unexpected openOrders payload: {type(oo).__name__}")
        free_usdc = perp_wd + spot_usdc
        tot_usd = perp_eq + spot_usdc
        out.update(
            native=free_usdc, native_usd=free_usdc, positions=pos_ntl, positions_usd=pos_ntl, total_usd=tot_usd,
            n_open=len(aps), perp_equity_usd=perp_eq, perp_withdrawable_usd=perp_wd,
            spot_usdc_free=spot_usdc, open_orders=len(oo) if isinstance(oo, list) else 0,
        )
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {scrub(str(e))[:200]}"
    return out


@ttl_cache(20)
def hl_spot_wallet_summary(addr: str) -> dict:
    """Read-only live Hyperliquid Spot balance & holdings snapshot for ``addr`` (zero keys needed)."""
    out = {
        "chain": "hl_spot", "unit": "USDC", "address": addr or None, "native": None, "error": None,
        "n_open": 0, "positions": 0.0, "marked_at": None, "price_usd": 1.0, "price_at": None,
        "native_usd": None, "positions_usd": 0.0, "total_usd": None,
        "spot_usdc_free": None, "spot_tokens_usd": 0.0, "spot_token_count": 0,
        "spot_holdings": [], "open_orders": 0,
    }
    if not addr:
        return out
    try:
        import httpx
        from ...hl_spot.venue import parse_spot_meta_and_ctxs
        url = config.HL_API_URL
        with httpx.Client(timeout=5.0) as cli:
            r_schs = cli.post(url, json={"type": "spotClearinghouseState", "user": addr})
            r_schs.raise_for_status()
            schs = r_schs.json()
            if not isinstance(schs, dict):
                raise ValueError(f"unexpected spotClearinghouseState payload: {type(schs).__name__}")
            r_smac = cli.post(url, json={"type": "spotMetaAndAssetCtxs"})
            r_smac.raise_for_status()
            smac = r_smac.json()
            if not isinstance(smac, list):
                raise ValueError(f"unexpected spotMetaAndAssetCtxs payload: {type(smac).__name__}")
            r_oo = cli.post(url, json={"type": "openOrders", "user": addr})
            r_oo.raise_for_status()
            oo = r_oo.json()
            if not isinstance(oo, list):
                raise ValueError(f"unexpected openOrders payload: {type(oo).__name__}")
        token_px: dict[str, float] = {"USDC": 1.0}
        parsed = parse_spot_meta_and_ctxs(smac)
        for spec in parsed.values():
            px = spec.mid_px if (math.isfinite(spec.mid_px) and spec.mid_px > 0) else spec.mark_px
            if math.isfinite(px) and px > 0:
                token_px[spec.base_token.upper()] = px
        usdc_free = 0.0
        usdc_total = 0.0
        tokens_usd = 0.0
        holdings = []
        for b in schs.get("balances") or []:
            if not isinstance(b, dict):
                continue
            coin = str(b.get("coin") or "").upper()
            try:
                tot = float(b.get("total") or 0.0)
                hold = float(b.get("hold") or 0.0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(tot) or tot <= 1e-12:
                continue
            hold = max(0.0, hold) if math.isfinite(hold) else 0.0
            px = token_px.get(coin)
            val_usd = (tot * px) if (px is not None) else 0.0
            if coin == "USDC":
                usdc_total = tot
                usdc_free = max(0.0, tot - hold)
            else:
                tokens_usd += val_usd
            holdings.append({"coin": coin, "total": tot, "hold": hold, "usd": val_usd if px is not None else None})
        holdings.sort(key=lambda h: (-(h["usd"] if h["usd"] is not None else -1.0), -h["total"]))
        non_usdc = [h for h in holdings if h["coin"] != "USDC"]
        tot_usd = usdc_total + tokens_usd
        n_orders = len(oo)
        out.update(
            native=usdc_free, native_usd=usdc_free,
            positions=tokens_usd, positions_usd=tokens_usd,
            total_usd=tot_usd, n_open=len(non_usdc),
            spot_usdc_free=usdc_free, spot_tokens_usd=tokens_usd,
            spot_token_count=len(non_usdc), spot_holdings=holdings[:10],
            open_orders=n_orders,
        )
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {scrub(str(e))[:200]}"
    return out


# ---------------------------------------------------------------- wallets
def _fetch_summaries(tasks: dict[str, object]) -> dict[str, dict]:
    """Run independent per-chain wallet summary lookups concurrently so one slow RPC/HTTP endpoint never stalls all wallet cards."""
    if len(tasks) <= 1:
        return {k: fn() for k, fn in tasks.items()}
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(tasks)), thread_name_prefix="wallet-sum") as pool:
        futs = {k: pool.submit(fn) for k, fn in tasks.items()}
        for k, fut in futs.items():
            try:
                results[k] = fut.result()
            except Exception as e:
                log.warning("wallet summary %s failed: %s", k, scrub(str(e)))
                results[k] = {"chain": k, "unit": "", "address": None, "native": None,
                              "error": f"{type(e).__name__}: {scrub(str(e))[:200]}",
                              "n_open": 0, "positions": 0.0, "marked_at": None,
                              "price_usd": None, "price_at": None, "native_usd": None,
                              "positions_usd": None, "total_usd": None}
    return results


@topic("safety.wallets", every=30)
def wallets_panel(params: dict) -> dict:
    """One column per enabled chain (plus RH Spot, Hyperliquid Perps, and HL Spot when enabled): balances in USD, withdrawals & history."""
    enabled_mkts = list(markets.enabled())
    show_rh_spot = _show_rh_spot()
    show_hl = hl_enabled()
    show_hl_spot = bool(config.HL_SPOT_ENABLED)
    hl_addr = (config.HL_WALLET_ADDRESS or "").strip() or None if show_hl else None
    hls_addr = (config.HL_SPOT_WALLET_ADDRESS or "").strip() or None if show_hl_spot else None

    summary_tasks: dict[str, object] = {m.chain: (lambda c=m.chain: wallet_summary(c)) for m in enabled_mkts}
    if show_rh_spot:
        summary_tasks["rh_spot"] = lambda: wallet_summary("rh_spot")
    if show_hl:
        summary_tasks["hyperliquid"] = lambda a=hl_addr: hl_wallet_summary(a or "")
    if show_hl_spot:
        summary_tasks["hl_spot"] = lambda a=hls_addr: hl_spot_wallet_summary(a or "")
    summaries = _fetch_summaries(summary_tasks)

    out = []
    for m in enabled_mkts:
        c = m.chain; w = summaries[c]; addr = wallets.address(c)
        name = "Robinhood Chain — Memecoins" if c == "rh" else m.name
        row = {"chain": c, "name": name, "unit": m.unit, "price_source": PRICE_SOURCE[c], "no_wallet": NO_WALLET[c], "setting": wallets.SETTINGS[c],
               "summary": w, "explorer": wallets.explorer(c, "address", w["address"]) if w.get("address") else None, "address": addr,
               "can_create": False, "can_withdraw": True, "shares_elysium": False, "shares_wallet": None,
               "blockers": [], "history": [], "events": []}
        if addr:
            row["blockers"] = _blockers(c)
            row["history"] = [{**h, "tx_url": wallets.explorer(c, "tx", h["tx"]) if h.get("tx") else None} for h in wallets.history(c, addr)]
            if c == "sol":
                row["events"] = q("SELECT ts, kind, pubkey FROM wallet_events ORDER BY id DESC LIMIT 20")
        out.append(row)
    if show_rh_spot:
        c = "rh_spot"; w = summaries[c]; addr = wallets.address(c)
        rh_addr = (config.RH_BOT_ADDRESS or "").strip().lower()
        shares_rh = bool(addr and rh_addr and addr.lower() == rh_addr)
        row = {
            "chain": c, "name": "Robinhood Chain — Spot", "unit": "ETH", "price_source": PRICE_SOURCE[c],
            "no_wallet": NO_WALLET[c], "setting": wallets.SETTINGS[c],
            "summary": w, "explorer": wallets.explorer(c, "address", w["address"]) if w.get("address") else None,
            "address": addr, "can_create": False, "can_withdraw": True,
            "shares_elysium": False,
            "shares_wallet": "Matches RH_BOT_ADDRESS (Memecoins wallet): RH Spot must use a separate wallet." if shares_rh else None,
            "blockers": [], "history": [], "events": [],
        }
        if addr:
            row["blockers"] = _blockers(c)
            row["history"] = [{**h, "tx_url": wallets.explorer(c, "tx", h["tx"]) if h.get("tx") else None} for h in wallets.history(c, addr)]
        out.append(row)
    if show_hl:
        ely_addr = (config.ELY_BOT_ADDRESS or "").strip().lower()
        shares_ely = bool(hl_addr and ely_addr and hl_addr.lower() == ely_addr)
        w = summaries["hyperliquid"]
        hl_blockers = []
        if not config.HL_PRIVATE_KEY:
            hl_blockers.append("HL_PRIVATE_KEY not set")
        hl_blockers.append("withdrawals from Hyperliquid L1 use the Hyperliquid bridge UI (manual for security)")
        out.append({
            "chain": "hyperliquid", "name": "Hyperliquid — Perps", "unit": "USDC", "price_source": PRICE_SOURCE["hyperliquid"],
            "no_wallet": NO_WALLET["hyperliquid"], "setting": "HL_WALLET_ADDRESS",
            "summary": w, "explorer": f"https://app.hyperliquid.xyz/explorer/address/{hl_addr}" if hl_addr else None,
            "address": hl_addr, "can_create": False, "can_withdraw": False, "shares_elysium": shares_ely,
            "shares_wallet": "Matches ELY_BOT_ADDRESS: Hyperliquid Perps must use a separate wallet." if shares_ely else None,
            "blockers": hl_blockers if hl_addr else [], "history": [], "events": [],
        })
    if show_hl_spot:
        other_addrs = {
            "Hyperliquid Perps": (config.HL_WALLET_ADDRESS or "").strip().lower(),
            "Elysium": (config.ELY_BOT_ADDRESS or "").strip().lower(),
            "RH Memecoins": (config.RH_BOT_ADDRESS or "").strip().lower(),
            "RH Spot": (config.RH_SPOT_BOT_ADDRESS or "").strip().lower(),
        }
        collides = [lbl for lbl, a in other_addrs.items() if hls_addr and a and hls_addr.lower() == a]
        w = summaries["hl_spot"]
        hls_blockers = []
        if not config.HL_SPOT_PRIVATE_KEY:
            hls_blockers.append("HL_SPOT_PRIVATE_KEY not set")
        hls_blockers.append("withdrawals from Hyperliquid L1 use the Hyperliquid bridge UI (manual for security)")
        out.append({
            "chain": "hl_spot", "name": "Hyperliquid — Spot", "unit": "USDC", "price_source": PRICE_SOURCE["hl_spot"],
            "no_wallet": NO_WALLET["hl_spot"], "setting": "HL_SPOT_WALLET_ADDRESS",
            "summary": w, "explorer": f"https://app.hyperliquid.xyz/explorer/address/{hls_addr}" if hls_addr else None,
            "address": hls_addr, "can_create": False, "can_withdraw": False, "shares_elysium": "Elysium" in collides,
            "shares_wallet": (f"Address collides with {', '.join(collides)}: HL Spot must use a dedicated wallet." if collides else None),
            "blockers": hls_blockers if hls_addr else [], "history": [], "events": [],
        })
    return {"chains": out, "observer": _observer()}


@topic("safety.withdraw_plan", every=10)
def withdraw_plan(params: dict) -> dict:
    """The withdraw dialog's form, read-only (it signs nothing): the destinations, fresh limits (cached 10 s), and what a click
    would send — or why not. ``to`` defaults to the first destination; ``all`` is everything withdrawable, else ``amount``."""
    c = _chain(params); _name, unit = _chain_meta(c); base = BASE_UNITS[c]
    dests = wallets.destinations(c)
    out = {"chain": c, "unit": unit, "setting": wallets.SETTINGS[c], "destinations": dests, "blockers": _blockers(c),
           "step": 0.01 if c == "sol" else 0.001, "to": None, "error": None}
    to = params.get("to") or (dests[0] if dests else None)
    if to is None:
        return out
    if to not in dests:
        raise TopicError(f"{to!r} is not one of your own wallets ({wallets.SETTINGS[c]})")
    everything = params.get("all") is True
    try:
        amt = None if everything else _amount(params.get("amount"))
    except ValueError:
        raise TopicError("amount must be a number ≥ 0") from None
    out.update(to=to, all=everything, amount=amt)
    try:
        lim = withdraw_limits(c, to)
    except Exception as e:                                             # noqa: BLE001 — shown in the dialog
        return {**out, "error": f"Cannot read the wallet: {type(e).__name__}: {scrub(str(e))[:300]}"}
    value, why = wallets.plan(c, lim, amt) if everything or amt else (0, "enter an amount")
    px = wallet_summary(c).get("price_usd")
    fee = f"fee ≈ {lim['fee'] / base:.6f} {unit}" if c == "sol" else f"gas at most {lim['fee'] / base:.6f} {unit}"
    keep = f" {lim['keep'] / base:g} {unit} stays for the exits of {lim['n_open']} open live position(s)." if lim["keep"] else ""
    send = amount(value / base, unit, 6)
    return {**out, "max": lim["max"] / base, "everything_label": f"Everything withdrawable: {amount(lim['max'] / base, unit, 6)}",
            "placeholder": f"at most {lim['max'] / base:.6f}", "value": value / base, "value_usd": value / base * px if px else None,
            "why": why, "show_why": bool(why and (everything or amt)),
            "summary": None if why else f"Sends **{send}**" + (f" ({usd(value / base * px)})" if px else "") + f" to `{short(to)}`; {fee}.{keep}",
            "button": f"Withdraw {send}" if not why else "Withdraw", "send": send}


def _send(chain: str, amt: float | None, to: str) -> dict:
    """wallets.withdraw, its refusals (nothing was sent) and any other failure (the outcome is unknown) as a result."""
    try:
        return wallets.withdraw(chain, amt, to)
    except wallets.refusal_types(chain) as e:
        return {"status": "refused", "error": scrub(str(e))[:500]}
    except Exception as e:                                             # noqa: BLE001 — shown; whether it went out is unknown
        return {"status": "error", "error": scrub(f"{type(e).__name__}: {e}")[:500]}


RESULT_MESSAGE = {"confirmed": "Withdrawal confirmed", "pending": "Withdrawal sent, no receipt yet", "expired": "The withdrawal expired: nothing moved",
                  "failed": "The withdrawal failed on chain: only the fee moved", "refused": "Nothing was sent"}


@action("safety.withdraw")
def withdraw(body: dict) -> dict:
    """Send real money from a bot wallet to one of the operator's own wallets: ``{chain, to, amount}`` or ``{chain, to, all: true}``,
    with ``opening`` (the dialog's id: one withdrawal per opening). Refusals before anything is signed are 409s; once
    wallets.withdraw is called, every outcome is a result (confirmed / pending / expired / failed / refused / error)."""
    c = _chain(body, in_action=True); c_name, c_unit = _chain_meta(c)
    opening = body.get("opening")
    if not isinstance(opening, str) or not 8 <= len(opening) <= 80:
        raise ActionError("a withdrawal needs its dialog's opening id", 400)
    everything = body.get("all") is True
    try:
        amt = _amount(body.get("amount"))
    except ValueError:
        raise ActionError("amount must be a number ≥ 0", 400) from None
    if everything and amt is not None:
        raise ActionError("send an amount or everything withdrawable, not both", 400)
    if not everything and not amt:
        raise ActionError("enter an amount", 400)                     # an absent amount never means "everything"
    if blockers := _blockers(c):
        raise ActionError("Withdraw: " + "; ".join(blockers) + ".")
    to = body.get("to")
    if not isinstance(to, str) or to not in wallets.destinations(c):
        raise ActionError(f"{to!r} is not one of your own wallets ({wallets.SETTINGS[c]} in .env).", 400)
    with _WD:
        if opening in _WD_USED:
            raise ActionError("This withdraw window already sent one withdrawal: close it and open a new one to send another.")
        if c in _WD_INFLIGHT:
            raise ActionError(f"A withdrawal from the {c_name} wallet is already in flight: wait for its outcome before sending another.")
        _claim_opening(opening)
        _WD_INFLIGHT.add(c); _WD_USED[opening] = None
        while len(_WD_USED) > _WD_USED_MAX:
            _WD_USED.popitem(last=False)
    try:
        try:
            lim = wallets.limits(c, to)                                # fresh: the dialog's plan may be 10 s old
        except Exception as e:                                         # noqa: BLE001
            raise ActionError(f"Cannot read the wallet: {type(e).__name__}: {scrub(str(e))[:300]}") from None
        _, why = wallets.plan(c, lim, None if everything else amt)
        if why:
            raise ActionError(why)
        r = _send(c, None if everything else amt, to)                  # the Solana path takes the broker's in-process lock
    finally:
        with _WD:
            _WD_INFLIGHT.discard(c)
        wallet_summary.cache_clear(); withdraw_limits.cache_clear()
    status = r.get("status") if r.get("status") in ("confirmed", "pending", "expired", "failed", "refused", "error") else "error"
    err_txt = scrub(str(r["error"]))[:500] if r.get("error") else None
    res = {"status": status, "error": err_txt or (None if status != "error" else f"unexpected outcome {r.get('status')!r}"),
           "tx": r.get("tx"), "tx_url": wallets.explorer(c, "tx", r["tx"]) if r.get("tx") else None, "amount": r.get("amount"),
           "to": r.get("to") or to, "to_short": short(r.get("to") or to), "unit": c_unit}
    return {"message": RESULT_MESSAGE.get(status, "Whether the withdrawal went out is unknown"), "result": res}


# ---------------------------------------------------------------- rails
def _circuits() -> list[int]:
    """The circuits this install trades: Solana always, RH/Elysium/RH Spot/HL Spot/Hyperliquid Perps when enabled (or open live_rh_spot)."""
    return ([rails.SOLANA_CIRCUIT]
            + ([rails.RH_CIRCUIT] if config.RH_ENABLED else [])
            + ([rails.ELY_CIRCUIT] if config.ELY_ENABLED else [])
            + ([rails.KALSHI_CIRCUIT] if kalshi_enabled() else [])
            + ([rails.HYPERLIQUID_CIRCUIT] if hl_enabled() else [])
            + ([rails.RH_SPOT_CIRCUIT] if _show_rh_spot() else [])
            + ([rails.HL_SPOT_CIRCUIT] if config.HL_SPOT_ENABLED else []))


def _in_circuit(book: str, cid: int) -> bool:
    """A halted paper book's circuit: RH spot on 6, HL spot on 7, Kalshi on 2, RH on 3, Elysium on 4, Hyperliquid/perps on 5, every other book on 1."""
    return rails.circuit_for_book(book) == cid


def _drawdown_policies(cids: list[int]) -> dict[int, dict]:
    with transaction() as conn:
        return {cid: rails.drawdown_policy(conn, cid) for cid in cids}


def _open_live_count(cid: int) -> int | None:
    try:
        if cid == rails.KALSHI_CIRCUIT:
            r = q1("SELECT count(*) AS n FROM kalshi_positions WHERE book LIKE 'live_kalshi%%' AND status = 'open'")
        elif cid == rails.HYPERLIQUID_CIRCUIT:
            r = q1("SELECT count(*) AS n FROM hl_positions WHERE book = 'live_hl_v2' AND status = 'open'")
        elif cid == rails.HL_SPOT_CIRCUIT:
            exists = q1("SELECT to_regclass('hl_spot_positions') AS t")
            if not exists or not exists.get("t"):
                return 0
            r = q1("SELECT count(*) AS n FROM hl_spot_positions WHERE book = 'live_hl_spot' AND status = 'open'")
        else:
            r = q1("SELECT count(*) AS n FROM positions WHERE book = %s AND status = 'open'", (LIVE_BOOK[cid][0],))
        return int((r or {}).get("n") or 0)
    except Exception:
        log.warning("_open_live_count failed for circuit %s; returning None (unknown)", cid, exc_info=True)
        return None


def _rh_mr_status() -> dict:
    from ...rh import mr_1h
    with transaction() as conn:
        enabled, source = mr_1h.enabled_state(conn)
        dep = mr_1h.latest_current(conn, require_deployable=True)
        latest = dep or mr_1h.latest_current(conn, require_deployable=False)
        paper_open = int((conn.execute("SELECT count(*) AS n FROM positions WHERE book = 'paper_rh_mr' AND status = 'open'").fetchone() or {}).get("n") or 0)
        live_open = int((conn.execute("SELECT count(*) AS n FROM positions WHERE book = 'live_rh_spot' AND status = 'open'").fetchone() or {}).get("n") or 0)
    note = (latest or {}).get("note") or {}
    return {
        "enabled": bool(enabled),
        "source": source,
        "deployable": dep is not None,
        "training_wheels": dep is None,
        "paper_open_positions": paper_open,
        "live_open_positions": live_open,
        "open_positions": paper_open + live_open,
        "strategy": note.get("strategy"),
        "stop_loss_frac": note.get("stop_loss_frac"),
        "snapshot_id": (latest or {}).get("id"),
        "reason": note.get("reason"),
        "per_strategy": note.get("per_strategy"),
    }


def _hl_spot_mr_status() -> dict:
    from ...hl_spot import mr_1h
    with transaction() as conn:
        enabled, source = mr_1h.enabled_state(conn)
        dep = mr_1h.latest_current(conn, require_deployable=True)
        latest = dep or mr_1h.latest_current(conn, require_deployable=False)
        has_pos = conn.execute("SELECT to_regclass('hl_spot_positions') AS t").fetchone()
        if has_pos and has_pos.get("t"):
            paper_open = int((conn.execute("SELECT count(*) AS n FROM hl_spot_positions WHERE book = 'paper_hl_spot' AND status = 'open'").fetchone() or {}).get("n") or 0)
            live_open = int((conn.execute("SELECT count(*) AS n FROM hl_spot_positions WHERE book = 'live_hl_spot' AND status = 'open'").fetchone() or {}).get("n") or 0)
        else:
            paper_open = 0
            live_open = 0
        st_row = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (mr_1h.STATUS_KEY,)).fetchone()
    note = (latest or {}).get("note") or {}
    st_val = mr_1h._note_dict(st_row["value"]) if (st_row and st_row.get("value") is not None) else {}
    waiting_for_model = (
        st_val["waiting_for_model"]
        if isinstance(st_val.get("waiting_for_model"), bool)
        else (latest is None)
    )
    return {
        "enabled": bool(enabled),
        "source": source,
        "deployable": dep is not None,
        "training_wheels": dep is None,
        "live_executor_wired": False,
        "paper_open_positions": paper_open,
        "live_open_positions": live_open,
        "open_positions": paper_open + live_open,
        "strategy": note.get("strategy"),
        "stop_loss_frac": note.get("stop_loss_frac"),
        "snapshot_id": (latest or {}).get("id"),
        "reason": note.get("reason"),
        "per_strategy": note.get("per_strategy"),
        "waiting_for_model": waiting_for_model,
        "warm_pairs": st_val.get("warm_pairs"),
    }


@topic("safety.rails", every=2)
def rails_panel(params: dict) -> dict:
    cids = _circuits()
    rows = {r["id"]: r for r in q("SELECT id, kill_switch, kill_kind, kill_reason, tripped, fail_count, entries_paused FROM circuit_state WHERE id = ANY(%s)", (cids,))}
    halted = q("SELECT book, reason FROM book_state WHERE halted ORDER BY book")
    pols = _drawdown_policies(cids)
    out = []
    for cid in cids:
        c = rows.get(cid) or {}; section, title, scope = CIRCUITS[cid]; pol = pols[cid]
        ks = bool(c.get("kill_switch")); kk = c.get("kill_kind"); kr = c.get("kill_reason")
        st = rails.CircuitState(kill_switch=ks, kill_kind=kk, kill_reason=kr)
        item = {"id": cid, "chain": CIRCUIT_CHAIN[cid], "network": CIRCUIT_NAME[cid], "section": section, "title": title, "scope": scope,
                "kill_switch": ks, "kill_kind": kk, "kill_reason": kr, "drawdown_kill": rails.is_drawdown_kill(st),
                "tripped": bool(c.get("tripped")), "fail_count": int(c.get("fail_count") or 0), "entries_paused": bool(c.get("entries_paused")),
                "open_live": _open_live_count(cid),
                "can_liquidate": cid not in (rails.KALSHI_CIRCUIT, rails.HYPERLIQUID_CIRCUIT, rails.RH_SPOT_CIRCUIT, rails.HL_SPOT_CIRCUIT),
                "halted": [b for b in halted if _in_circuit(b["book"], cid)],
                "drawdown_limit": float(pol["limit"]), "drawdown_default": float(pol["default"]),
                "drawdown_custom": pol["custom_limit"], "drawdown_ignored": bool(pol["ignore"])}
        if cid == rails.RH_SPOT_CIRCUIT:
            item["rh_mr"] = _rh_mr_status()
        elif cid == rails.HL_SPOT_CIRCUIT:
            item["hl_spot_mr"] = _hl_spot_mr_status()
        out.append(item)
    return {"circuits": out, "observer": _observer()}


LIVE_BOOK = {
    rails.SOLANA_CIRCUIT: ("live", "SOL"),
    rails.RH_CIRCUIT: ("live_rh", "ETH"),
    rails.ELY_CIRCUIT: ("live_ely", "HYPE"),
    rails.KALSHI_CIRCUIT: ("live_kalshi", "USD"),
    rails.HYPERLIQUID_CIRCUIT: ("shadow_hl_v2", "USD"),
    rails.RH_SPOT_CIRCUIT: ("live_rh_spot", "ETH"),
    rails.HL_SPOT_CIRCUIT: ("live_hl_spot", "USD"),
}


@topic("safety.live_books", every=30)
def live_books(params: dict) -> dict:
    """Each circuit's live book against its kill switch: the last mark's drawdown from the peak the engine measures (marks
    since the last clear or withdrawal), the limit that trips it, and the last 180 wealth marks."""
    cids = _circuits(); pols = _drawdown_policies(cids); out = []
    for cid in cids:
        book, unit = LIVE_BOOK[cid]; pol = pols[cid]
        if cid == rails.HYPERLIQUID_CIRCUIT:
            hl_book = "live_hl_v2" if (config.HL_LIVE_ENABLED and hl_has_account() and config.HL_PRIVATE_KEY) else "shadow_hl_v2"
            pm = q("SELECT ts, equity_usd AS wealth, n_open FROM hl_equity WHERE book = %s ORDER BY ts DESC LIMIT 180", (hl_book,))[::-1]
            peak = 0.0
            marks = []
            for m in pm:
                eq = float(m["wealth"]) if m["wealth"] is not None else None
                if eq is not None:
                    peak = max(peak, eq)
                dd = (peak - eq) / peak if (eq is not None and peak > 0) else None
                marks.append({"ts": m["ts"], "wealth": eq, "peak": peak or None, "drawdown": dd, "n_open": m["n_open"]})
            last = marks[-1] if marks else {}
            note = f"Unified paper equity ({hl_book}) while HL_LIVE_ENABLED=0." if not config.HL_LIVE_ENABLED else None
            book = hl_book
        elif cid == rails.HL_SPOT_CIRCUIT:
            from ...hl_spot import mr_1h
            with transaction() as conn:
                mr_en, _mr_src = mr_1h.enabled_state(conn)
                mr_dep = mr_1h.latest_current(conn, require_deployable=True)
                has_eq_row = conn.execute("SELECT to_regclass('hl_spot_equity') AS t").fetchone()
                has_eq = bool(has_eq_row and has_eq_row.get("t"))
                live_has_rows = False
                if has_eq:
                    lr = conn.execute("SELECT 1 FROM hl_spot_equity WHERE book = 'live_hl_spot' LIMIT 1").fetchone()
                    live_has_rows = bool(lr)
                is_live_hl = bool(
                    config.HL_SPOT_WALLET_ADDRESS
                    and config.HL_SPOT_PRIVATE_KEY
                    and mr_en
                    and mr_dep is not None
                    and live_has_rows
                )
                hl_spot_book = "live_hl_spot" if is_live_hl else "paper_hl_spot"
                rebase_at = rails.book_rebase_at(conn, hl_spot_book) if has_eq else None
                pm = (
                    conn.execute(
                        "SELECT id, ts, equity_usd, peak_usd, drawdown, n_open "
                        "FROM hl_spot_equity WHERE book = %s ORDER BY ts DESC, id DESC LIMIT 180",
                        (hl_spot_book,),
                    ).fetchall()[::-1]
                    if has_eq
                    else []
                )
                prior_rebase_peak = 0.0
                if has_eq and rebase_at is not None and pm and pm[0].get("ts") is not None:
                    pr = conn.execute(
                        "SELECT COALESCE(MAX(equity_usd), 0.0) AS pk FROM hl_spot_equity "
                        "WHERE book = %s AND ts > %s AND (ts < %s OR (ts = %s AND id < %s))",
                        (hl_spot_book, rebase_at, pm[0]["ts"], pm[0]["ts"], pm[0]["id"]),
                    ).fetchone()
                    prior_rebase_peak = float(pr["pk"] or 0.0) if (pr and math.isfinite(float(pr["pk"] or 0.0))) else 0.0
            marks = []
            run_peak = prior_rebase_peak if rebase_at is not None else 0.0
            for m in pm:
                eq = float(m["equity_usd"]) if (m["equity_usd"] is not None and math.isfinite(float(m["equity_usd"]))) else None
                pk_raw = float(m["peak_usd"]) if (m["peak_usd"] is not None and math.isfinite(float(m["peak_usd"]))) else None
                m_ts = m.get("ts")
                if rebase_at is not None:
                    if m_ts is not None and m_ts > rebase_at:
                        if eq is not None:
                            run_peak = max(run_peak, eq)
                        pk = run_peak if run_peak > 0 else eq
                        dd = ((pk - eq) / pk) if (eq is not None and pk is not None and pk > 0) else None
                    else:
                        if m is pm[-1] and eq is not None:
                            pk = eq
                            dd = 0.0
                        else:
                            pk = pk_raw if (pk_raw is not None and pk_raw > 0) else eq
                            dd = float(m["drawdown"]) if (m["drawdown"] is not None and math.isfinite(float(m["drawdown"]))) else None
                else:
                    if eq is not None:
                        run_peak = max(run_peak, eq)
                    pk = pk_raw if (pk_raw is not None and pk_raw > 0) else (run_peak or None)
                    dd_raw = float(m["drawdown"]) if (m["drawdown"] is not None and math.isfinite(float(m["drawdown"]))) else None
                    dd = dd_raw if dd_raw is not None else (((pk - eq) / pk) if (eq is not None and pk is not None and pk > 0) else None)
                marks.append({"ts": m_ts, "wealth": eq, "peak": pk, "drawdown": dd, "n_open": m["n_open"]})
            last = marks[-1] if marks else {}
            if is_live_hl:
                note = None
            elif mr_dep is None:
                note = f"Paper equity ({hl_spot_book}) — training wheels on (no deployable hl_spot_mr_1h model yet)."
            else:
                note = f"Paper equity ({hl_spot_book}) — live HL Spot order executor is not wired yet (paper-only forward tracking)."
            book = hl_spot_book
        else:
            marks = q("SELECT ts, wealth, peak, drawdown, n_open FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 180", (book,))[::-1]
            last = marks[-1] if marks else {}
            note = None
        out.append({"id": cid, "book": book, "unit": unit, "limit": float(pol["limit"]), "ignored": bool(pol["ignore"]),
                    "wealth": last.get("wealth"), "peak": last.get("peak"),
                    "drawdown": last.get("drawdown"), "ts": last.get("ts"), "n_open": last.get("n_open"), "note": note,
                    "series": [[m["ts"], m["wealth"]] for m in marks if m["wealth"] is not None]})
    return {"books": out}


def _observer() -> bool:
    return isinstance(runtime.sup(), runtime.Observer)


def _hosting(what: str) -> None:
    """Every control on this page belongs to the console that hosts the workers: an observer (a preview) changes nothing."""
    if _observer():
        raise runtime.ObserverMode(f"this console only observes (fly-trader ui --observe): {what} from the console that hosts the workers")


def _circuit(body: dict) -> tuple[int, dict]:
    _hosting("change the rails")
    cid = body.get("circuit")
    if isinstance(cid, bool) or not isinstance(cid, int) or cid not in _circuits():
        raise ActionError(f"no circuit {cid!r} on this page", 400)
    c = q1("SELECT * FROM circuit_state WHERE id = %s", (cid,))
    if c is None:
        raise ActionError(f"circuit {cid} has no state yet: the engine creates it")
    return cid, c


@action("safety.kill_clear")
def kill_clear(body: dict) -> dict:
    with _RAILS:
        cid, c = _circuit(body)
        if not c["kill_switch"]:
            raise ActionError("The kill switch is not tripped: there is nothing to clear.")
        rails.reset_circuit(kill=True, circuit_id=cid)
    return {"message": "Kill switch cleared"}


@action("safety.circuit_reset")
def circuit_reset(body: dict) -> dict:
    with _RAILS:
        cid, c = _circuit(body)
        if not c["tripped"] and not c["fail_count"]:
            raise ActionError("The circuit is ok with no failures: there is nothing to reset.")
        rails.reset_circuit(kill=False, circuit_id=cid)
    return {"message": "Circuit reset"}


@action("safety.entries")
def entries(body: dict) -> dict:
    paused = body.get("paused")
    if not isinstance(paused, bool):
        raise ActionError("paused must be true or false", 400)
    with _RAILS:
        cid, c = _circuit(body)
        if bool(c["entries_paused"]) == paused:
            raise ActionError("New entries are already paused." if paused else "New entries are already allowed.")
        rails.set_entries_paused(paused, circuit_id=cid)
    return {"message": "New entries paused" if paused else "New entries resumed"}


@action("safety.rh_mr")
def rh_mr_toggle(body: dict) -> dict:
    """Enable or disable Robinhood Chain 1-hour mean-reversion live trading (Circuit 6). Training wheels refuse enabling
    when no deployable ``rh_mr_1h`` model exists."""
    _hosting("toggle Robinhood Chain 1h mean reversion")
    enabled = body.get("enabled")
    if not isinstance(enabled, bool):
        raise ActionError("enabled must be true or false", 400)
    from ...rh import mr_1h
    with _RAILS, transaction() as conn:
        dep = mr_1h.latest_current(conn, require_deployable=True)
        if enabled and dep is None:
            raise ActionError(
                "Training wheels are on: no deployable rh_mr_1h model yet. RH 1h MR runs paper-only until a model passes validation.",
                409,
            )
        cur, _src = mr_1h.enabled_state(conn)
        if cur == enabled:
            raise ActionError("RH 1h mean reversion is already enabled." if enabled else "RH 1h mean reversion is already disabled.")
        mr_1h.set_enabled(conn, enabled, source="safety")
    record_event("info", "rh_mr", f"RH 1h mean reversion {'enabled' if enabled else 'disabled'} from Safety page",
                 {"enabled": enabled, "deployable": dep is not None})
    return {"message": "RH 1h mean reversion enabled." if enabled else "RH 1h mean reversion disabled (open positions still exit on schedule).",
            "enabled": enabled, "deployable": dep is not None}


@action("safety.hl_spot_mr")
def hl_spot_mr_toggle(body: dict) -> dict:
    """Enable or disable Hyperliquid Spot MR live trading (Circuit 7). Refuses enabling while training wheels are on
    AND while live HL Spot order execution is not wired yet."""
    _hosting("toggle HL Spot 1h MR")
    enabled = body.get("enabled")
    if not isinstance(enabled, bool):
        raise ActionError("enabled must be true or false", 400)
    from ...hl_spot import mr_1h
    with _RAILS, transaction() as conn:
        dep = mr_1h.latest_current(conn, require_deployable=True)
        if enabled and dep is None:
            raise ActionError(
                "Training wheels are on: no deployable hl_spot_mr_1h model yet. HL Spot 1h MR runs paper-only until a model passes validation.",
                409,
            )
        if enabled:
            raise ActionError(
                "Live HL Spot order execution is not wired yet (paper-only forward tracking runs automatically on paper_hl_spot).",
                409,
            )
        cur, _src = mr_1h.enabled_state(conn)
        if cur == enabled:
            raise ActionError(
                "HL Spot 1h MR is already disabled.",
                409,
            )
        mr_1h.set_enabled(conn, enabled, source="safety")
    record_event("info", "hl_spot_mr", "HL Spot 1h MR disabled from Safety page",
                 {"enabled": enabled, "deployable": dep is not None})
    return {"message": "HL Spot 1h MR disabled (open positions still exit on schedule).",
            "enabled": enabled, "deployable": dep is not None}


@action("safety.network_trading")
def network_trading(body: dict) -> dict:
    """Per-network emergency Stop / Start switch for immediate operator capital protection.

    ``active=False`` pauses all new entries on that network immediately (and when ``liquidate=True`` on memecoin chains,
    also sends immediate market exits for open live positions on that network via ``live_first.sell_now``).
    ``active=True`` re-enables entries (without silently clearing automated kill-switch or circuit-breaker trips).
    """
    active = body.get("active")
    liquidate = body.get("liquidate", False)
    if not isinstance(active, bool):
        raise ActionError("active must be true or false", 400)
    if not isinstance(liquidate, bool):
        raise ActionError("liquidate must be true or false", 400)
    with _RAILS:
        cid, c = _circuit(body)
        name = CIRCUIT_NAME[cid]; chain = CIRCUIT_CHAIN[cid]
        if active:
            if not c["entries_paused"]:
                raise ActionError(f"{name} trading is already enabled.")
            rails.set_entries_paused(False, circuit_id=cid)
            still = [w for w, flag in (("kill switch", c["kill_switch"]), ("circuit breaker", c["tripped"])) if flag]
        else:
            if c["entries_paused"] and not liquidate:
                raise ActionError(f"{name} trading is already stopped.")
            if not c["entries_paused"]:
                rails.set_entries_paused(True, circuit_id=cid)
            still = []
    if active:
        record_event("info", "safety", f"trading started on {name}", {"circuit": cid, "chain": chain})
        note = f" (note: {', '.join(still)} still tripped — clear below to allow live orders)" if still else ""
        return {"message": f"{name} trading enabled{note}", "active": True, "circuit": cid, "still_blocked": still}

    record_event("warning", "safety", f"emergency stop on {name}", {"circuit": cid, "chain": chain, "liquidate": liquidate})
    sold = 0; errors: list[str] = []
    if liquidate and cid not in (rails.KALSHI_CIRCUIT, rails.HYPERLIQUID_CIRCUIT, rails.RH_SPOT_CIRCUIT, rails.HL_SPOT_CIRCUIT):
        book = LIVE_BOOK[cid][0]
        pids = [int(r["id"]) for r in q("SELECT id FROM positions WHERE book = %s AND status = 'open' ORDER BY id", (book,))]
        for pid in pids:
            try:
                res = live_first.sell_now(chain, pid)
                if res.get("booked"):
                    sold += 1
                else:
                    errors.append(f"#{pid}: {scrub(str(res.get('error') or 'not filled yet'))[:200]}")
            except Exception as e:
                errors.append(f"#{pid}: {scrub(str(e))[:200]}")
        extra = f"; liquidated {sold}/{len(pids)} open live position(s)" if pids else "; no open live positions"
        if errors:
            extra += f" ({len(errors)} failed: {'; '.join(errors[:3])})"
        return {"message": f"Emergency stop on {name}: new entries paused{extra}.", "active": False, "circuit": cid, "liquidated": sold, "errors": errors}
    settle = "open positions still run to settlement" if cid == rails.KALSHI_CIRCUIT else "open positions still exit on schedule"
    return {"message": f"Emergency stop on {name}: new entries paused ({settle}).", "active": False, "circuit": cid, "liquidated": 0, "errors": []}


@action("safety.clear_halt")
def clear_halt(body: dict) -> dict:
    book = body.get("book")
    with _RAILS:
        cid, _ = _circuit(body)
        if not isinstance(book, str) or not _in_circuit(book, cid):
            raise ActionError(f"{book!r} is not a book of the {CIRCUITS[cid][2]} circuit", 400)
        r = q1("SELECT halted FROM book_state WHERE book = %s", (book,))
        if not r or not r["halted"]:
            raise ActionError(f"{book} is not halted.")
        rails.clear_book_halt(book)
    return {"message": f"{book}: halt cleared"}


@action("safety.unhalt_drawdown")
def unhalt_drawdown(body: dict) -> dict:
    """Un-halt every book (and a drawdown-tripped kill switch) halted due to drawdown on a circuit, re-basing peaks."""
    with _RAILS:
        cid, c = _circuit(body)
        res = rails.unhalt_drawdown(cid)
        if not res["books"] and not res["kill_switch"]:
            if c["kill_switch"]:
                raise ActionError("No drawdown halt is active on this network: the kill switch was not tripped by drawdown (use Clear kill switch instead).")
            raise ActionError("Nothing on this network is halted due to drawdown.")
    parts = (["kill switch"] if res["kill_switch"] else []) + res["books"]
    return {"message": f"{CIRCUITS[cid][2]} un-halted ({', '.join(parts)}; peaks re-based)", **res}


@action("safety.drawdown_policy")
def drawdown_policy_action(body: dict) -> dict:
    """Set a per-network drawdown halt threshold (``limit`` in [0.01, 0.99], or null to restore .env default) and/or toggle
    ``ignore`` (completely ignore drawdown halts on this network)."""
    has_limit = "limit" in body
    has_ignore = "ignore" in body
    if not has_limit and not has_ignore:
        raise ActionError("provide limit and/or ignore", 400)
    limit_arg = rails._UNSET
    if has_limit:
        raw = body["limit"]
        if raw is None:
            limit_arg = None
        elif isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ActionError("limit must be a number between 0.01 and 0.99 (or null for default)", 400)
        else:
            lf = float(raw)
            if not (rails.DRAWDOWN_MIN <= lf <= rails.DRAWDOWN_MAX):
                raise ActionError(f"limit must be between {rails.DRAWDOWN_MIN:.0%} and {rails.DRAWDOWN_MAX:.0%}", 400)
            limit_arg = lf
    ignore_arg = None
    if has_ignore:
        if not isinstance(body["ignore"], bool):
            raise ActionError("ignore must be true or false", 400)
        ignore_arg = body["ignore"]
    with _RAILS:
        cid, _ = _circuit(body)
        res = rails.set_drawdown_policy(cid, limit=limit_arg, ignore=ignore_arg)
    scope = CIRCUITS[cid][2]
    pct_s = f"{res['limit'] * 100:.1f}%".replace(".0%", "%")
    if has_ignore and not has_limit:
        msg = (f"{scope}: drawdown halt ignored" + (f" (cleared {', '.join((['kill switch'] if res['kill_cleared'] else []) + res['cleared_books'])})"
                                                     if (res["kill_cleared"] or res["cleared_books"]) else "")
               if res["ignore"] else f"{scope}: drawdown halt re-enabled at {pct_s} (peaks re-based)")
    elif has_limit and limit_arg is None:
        msg = f"{scope}: drawdown halt reset to default ({pct_s})"
    else:
        msg = f"{scope}: drawdown halt set to {pct_s}" + (" (currently ignored)" if res["ignore"] else "")
    return {"message": msg, "policy": {k: res[k] for k in ("limit", "default", "custom_limit", "ignore")}}


# ---------------------------------------------------------------- mode and limits (config, read at start)
def _rows(rows) -> list[dict]:
    return [{"setting": s, "value": v, "meaning": m} for s, v, m in rows]


def _money(live_on: bool, unit: str) -> tuple[str, str]:
    """What the Money row says: selector in the live seat by default (LIVE_WITHOUT_HANDOVER), or paper until the handover."""
    if live_on and config.LIVE_WITHOUT_HANDOVER:
        return ("live: the wallet trades whoever holds the seat",
                f"The selector holds the live seat by default and trades the {unit} wallet now; once a plastic fly passes "
                f"replay and wins its {config.HANDOVER_MIN_RACE_DAYS:g}-day race against the selector (over the last {config.HANDOVER_DAYS} days), it earns the seat.")
    return ("paper, then live once the fly holds the seat" if not live_on else "live once the fly holds the seat",
            f"The race runs on paper books; after the handover the fly also trades the {unit} wallet, its paper book as the mirror.")


def _dd_value(pol: dict) -> str:
    pct_s = f"{pol['limit'] * 100:.1f}%".replace(".0%", "%")
    if pol["ignore"]:
        return f"ignored (limit {pct_s})"
    if pol["custom_limit"] is not None:
        def_s = f"{pol['default'] * 100:.1f}%".replace(".0%", "%")
        return f"{pct_s} drawdown (default {def_s})"
    return f"{pct_s} drawdown"


def _sol_settings(pol: dict) -> list[dict]:
    mv, mm = _money(config.LIVE_ENABLED, "SOL")
    return _rows([("Money", mv, mm),
                  ("LIVE_ENABLED", "1" if config.LIVE_ENABLED else "0", "On by default: trades the Solana wallet live whenever configured and funded (set 0 or Stop above to turn off)."),
                  ("LIVE_WITHOUT_HANDOVER", "1" if config.LIVE_WITHOUT_HANDOVER else "0", "On by default (1): the selector holds the live seat until the fly earns it; 0 waits for handover."),
                  ("Cluster", config.SOLANA_CLUSTER, "Solana network for live orders."),
                  ("Starting capital", f"{config.CAPITAL_SOL:g} SOL", "Paper books start here (`fly-trader reset-paper` restarts them from it when live funds arrive)."),
                  ("Position sizing", f"{config.KELLY_FRACTION:g} × Kelly" + (f" (Robinhood Chain {config.RH_KELLY_FRACTION:g} ×)" if config.RH_KELLY_FRACTION != config.KELLY_FRACTION else ""),
                   "Each buy is sized from how certain the model is: this share of the growth-optimal bet for its score band."),
                  ("Largest position", f"{markets.SOL.max_position_fraction():.0%} of the bankroll"
                   + (f" (Robinhood Chain {markets.RH.max_position_fraction():.0%})" if markets.RH.max_position_fraction() != markets.SOL.max_position_fraction() else ""),
                   "Bankroll = wealth at cost minus the gas reserve."),
                  ("Pool share cap", f"{config.MAX_POOL_SHARE:.0%} of the pool", "Bounds the price impact of larger buys."),
                  ("Smallest position", f"{config.MIN_POSITION_SOL:g} SOL", "Smaller sized buys are skipped."),
                  ("Fixed size (older models)", f"{config.MAX_POSITION_SOL:g} SOL", "Models trained before sizing trade this size."),
                  ("Gas reserve", f"{config.GAS_RESERVE_SOL:g} SOL", "Never spent on positions."),
                  ("Drawdown halt", _dd_value(pol), "On live Solana wealth (circuit 1) and Solana paper books; editable above without restarting."),
                  ("Reset on start", "yes" if config.RESET_ON_START else "no", "Starting the trading engine archives and clears books other than the race books and the live book.")])


def _rh_settings(pol: dict) -> list[dict]:
    missing = config.rh_live_prerequisites_missing()
    mv, mm = _money(not missing, "ETH")
    mr = _rh_mr_status()
    return _rows([("Money", mv if not missing else "paper; live gated: " + ", ".join(missing), mm),
                  ("RH_LIVE_ENABLED", "1" if config.RH_LIVE_ENABLED else "0", "On by default: trades the Robinhood Chain wallet live whenever configured and funded (set 0 or Stop above to turn off)."),
                  ("1h mean reversion", ("enabled" if mr["enabled"] else "off") + (" (training wheels: paper only)" if mr["training_wheels"] else ""),
                   "Managed on the Robinhood Chain — Spot card (Circuit 6)."),
                  ("Chain", f"{config.RH_EXPECTED_CHAIN_ID}" + (" (testnet)" if config.RH_TESTNET else ""), "The guard refuses any other chain id."),
                  ("Bot address", config.RH_BOT_ADDRESS or "not set", "RH_BOT_PRIVATE_KEY must derive to it."),
                  ("Starting capital", f"{config.RH_CAPITAL_ETH:g} ETH", "The RH paper books start here."),
                  ("Largest buy", f"{config.RH_LABEL_SIZE_ETH:g} ETH", "The label size (0.5 SOL in USD at build time): no RH buy is bigger."),
                  ("Smallest position", f"{config.RH_MIN_POSITION_ETH:g} ETH", "Smaller sized buys are skipped."),
                  ("Gas reserve", f"{config.RH_GAS_RESERVE_ETH:g} ETH", "Never spent on positions."),
                  ("Fee cap", f"{config.RH_MAX_FEE_GWEI:g} gwei", "A transaction never offers more per gas; a spike refuses instead."),
                  ("Drawdown halt", _dd_value(pol), "On live RH wealth (circuit 3) and RH paper books; editable above without restarting."),
                  ("Routes", "KyberSwap atomic, Uniswap v4 fallback, two legs through the base last", "Every round trip returns to ETH; no base inventory is kept.")])


def _ely_settings(pol: dict) -> list[dict]:
    missing = config.ely_live_prerequisites_missing()
    mv, mm = _money(not missing, "HYPE")
    fee_cap = f"{config.ELY_MAX_FEE_RATE * 100:g}%" if config.ELY_MAX_FEE_RATE > 0 else "disabled"
    return _rows([("Money", mv if not missing else "paper; live gated: " + ", ".join(missing), mm),
                  ("ELY_LIVE_ENABLED", "1" if config.ELY_LIVE_ENABLED else "0", "On by default: trades the Elysium wallet live whenever configured and funded (set 0 or Stop above to turn off)."),
                  ("Chain", f"{config.ELY_EXPECTED_CHAIN_ID}", "The guard refuses any other chain id."),
                  ("Bot address", config.ELY_BOT_ADDRESS or "not set", "ELY_BOT_PRIVATE_KEY must derive to it."),
                  ("Starting capital", f"{config.ELY_CAPITAL_HYPE:g} HYPE", "The Elysium paper books start here."),
                  ("Largest buy", f"{config.ELY_LABEL_SIZE_HYPE:g} HYPE", "The label size (0.5 SOL equiv): no Elysium buy is bigger."),
                  ("Smallest position", f"{config.ELY_MIN_POSITION_HYPE:g} HYPE", "Smaller sized buys are skipped."),
                  ("Gas reserve", f"{config.ELY_GAS_RESERVE_HYPE:g} HYPE", "Never spent on positions."),
                  ("Max pool fee gate", fee_cap, "Live and backtest buy gate (ELY_MAX_FEE_RATE); training keeps all tiers."),
                  ("Fee cap", f"{config.ELY_MAX_FEE_GWEI:g} gwei", "A transaction never offers more per gas; a spike refuses instead."),
                  ("Drawdown halt", _dd_value(pol), "On live Elysium wealth (circuit 4) and Elysium paper books; editable above without restarting."),
                  ("Routes", "KyberSwap atomic, LaunchRouter / Uniswap v4 fallback, two legs through the base last", "Every round trip returns to HYPE; no base inventory is kept.")])


def _kalshi_settings(pol: dict) -> list[dict]:
    missing = config.kalshi_live_prerequisites_missing()
    return _rows([("Money", "paper; live mirror " + ("on" if not missing else "gated: " + ", ".join(missing)), "Both arms always trade paper books; with KALSHI_LIVE_ENABLED=1 and the prerequisites they mirror onto the subaccount."),
                  ("KALSHI_LIVE_ENABLED", "1" if config.KALSHI_LIVE_ENABLED else "0", "Allows real orders on the subaccount."),
                  ("Taker / maker live", f"{'on' if config.KALSHI_TAKER_LIVE else 'off'} / {'on' if config.KALSHI_MAKER_LIVE else 'off'}", "Per-arm live switches."),
                  ("Subaccount", str(config.KALSHI_SUBACCOUNT) if config.KALSHI_SUBACCOUNT else "none (fly-trader kalshi-subaccount create)", "The dedicated subaccount; the primary never trades."),
                  ("Capital cap", f"${config.KALSHI_CAPITAL_USD:g}", "Paper books start here; live never sizes above it. Position ≤ 10 %, slate ≤ 50 % of it."),
                  ("Cash floor", f"${config.KALSHI_CASH_FLOOR_USD:g}", "Never spent."),
                  ("Drawdown halt", _dd_value(pol), "On combined live wealth (circuit 2) and Kalshi paper books; editable above without restarting."),
                  ("Entry window", f"{config.KALSHI_MIN_MINUTES_TO_CLOSE:g} min … {config.KALSHI_MAX_DAYS_TO_CLOSE:g} days to close", "Rows outside it are never scored."),
                  ("Gates", f"spread ≤ {config.KALSHI_MAX_SPREAD_CENTS}c, OI ≥ {config.KALSHI_MIN_OPEN_INTEREST}, 24 h volume ≥ {config.KALSHI_MIN_VOLUME_24H}", "Eligibility of a (market, side, minute)."),
                  ("Maker", f"quiet {config.KALSHI_MAKER_QUIET_MIN:g} min before close · TTL {config.KALSHI_MAKER_TTL_H:g} h · ≤ {config.KALSHI_MAKER_MAX_RESTING} resting", "Resting bids one tick inside the ask, post-only."),
                  ("Fees", f"taker {config.KALSHI_FEE_FACTOR:g} · maker {config.KALSHI_MAKER_FEE_FACTOR:g} (× series multiplier × p(1−p))", "The vendored fee model.")])


def _hyperliquid_settings(pol: dict) -> list[dict]:
    hl_addr = (config.HL_WALLET_ADDRESS or "").strip()
    has_key = bool((config.HL_PRIVATE_KEY or "").strip())
    return _rows([
        ("Money", "live enabled" if (config.HL_LIVE_ENABLED and hl_has_account() and has_key) else "paper only (default-deny)",
         "Unified Hyperliquid v2.0 execution contract (shadow_hl_v2 / live_hl_v2); live requires HL_LIVE_ENABLED=1, delegated agent key, and deployable CPCV model."),
        ("HL_ENABLED / HL_LIVE_ENABLED", f"{'1' if config.HL_ENABLED else '0'} / {'1' if config.HL_LIVE_ENABLED else '0'}",
         "Controls Hyperliquid v2 page, status strip, and hl_engine worker."),
        ("Dedicated wallet", hl_addr or "not created yet", "Distinct secp256k1 wallet for Hyperliquid (use a delegated API/agent wallet for signing)."),
        ("API agent key", "configured" if has_key else "not set", "HL_PRIVATE_KEY stays strictly inside .env (chmod 0600)."),
        ("Capital cap", f"${config.HL_CAPITAL_USD:g}", "Portfolio capital cap for fractional Kelly sizing."),
        ("Max gross leverage", f"{config.HL_MAX_GROSS_LEV:g}×", "Gross notional leverage cap across the unified HL v2 portfolio."),
        ("SaR gate", f"{config.HL_MAX_SAR_BPS:g} bps", "Forward LOB Slippage-at-Risk cap halting risk-increasing entries."),
        ("Daily loss kill", _dd_value(pol), "Tier-3 hard kill & circuit 5 drawdown limit."),
    ])


def _rh_spot_settings(pol: dict) -> list[dict]:
    missing = config.rh_spot_live_prerequisites_missing()
    mr = _rh_mr_status()
    return _rows([
        ("Money", "live eligible" if (mr["deployable"] and mr["enabled"] and not missing) else ("paper only (training wheels)" if mr["training_wheels"] else "paper; live gated: " + (", ".join(missing) or "toggle off")),
         "Dedicated RH Spot wallet (live_rh_spot) trades 1h mean reversion only after a deployable rh_mr_1h model passes validation."),
        ("RH_SPOT_LIVE_ENABLED", "1" if config.RH_SPOT_LIVE_ENABLED else "0", "Allows live ETH trades on the dedicated RH Spot wallet (Circuit 6)."),
        ("RH Spot bot address", config.RH_SPOT_BOT_ADDRESS or "not created yet", "Must differ strictly from RH_BOT_ADDRESS."),
        ("Capital cap", f"{config.RH_SPOT_CAPITAL_ETH:g} ETH", "Starting bankroll cap for RH Spot."),
        ("Trade size", f"{config.RH_MR_SIZE_SOL_EQ:g} SOL-eq", "Fixed notional size per 1h MR trade (× RH_ETH_PER_SOL)."),
        ("Max positions", f"{config.RH_MR_MAX_POSITIONS}" if config.RH_MR_MAX_POSITIONS else "uncapped", "Concurrent open RH 1h MR positions."),
        ("Fee hurdle", f"{config.RH_MR_FEE_HURDLE_MULT:g} × RT", "Causal distance-to-target hurdle over modeled round-trip costs."),
        ("Drawdown halt", _dd_value(pol), "Circuit 6 drawdown halt on live_rh_spot and paper_rh_mr."),
    ])


def _hl_spot_settings(pol: dict) -> list[dict]:
    hls_addr = (config.HL_SPOT_WALLET_ADDRESS or "").strip()
    has_key = bool((config.HL_SPOT_PRIVATE_KEY or "").strip())
    return _rows([
        ("Money", "paper forward tracking (live executor not yet wired)", "Hyperliquid Spot runs paper forward tracking on paper_hl_spot; live USDC order execution is not wired yet."),
        ("HL_SPOT_ENABLED", "1" if config.HL_SPOT_ENABLED else "0", "Controls Spot page (HL tab), status strip, Circuit 7, and hl_spot_stream worker."),
        ("HL_SPOT_CAPITAL_USD", f"${config.HL_SPOT_CAPITAL_USD:,.2f}", "Starting bankroll cap for paper_hl_spot."),
        ("HL_SPOT_MR_TOP_N", f"{config.HL_SPOT_MR_TOP_N}", "Causal Top-K majors cap ranked by trailing 24h USD volume."),
        ("HL_SPOT_MR_MIN_VOL24_USD", f"${config.HL_SPOT_MR_MIN_VOL24_USD:,.0f}", "Minimum trailing 24h notional USD volume for strategy eligibility."),
        ("HL_SPOT_MR_MAX_POSITIONS", f"{config.HL_SPOT_MR_MAX_POSITIONS}", "Maximum concurrent open HL Spot paper positions."),
        ("HL_SPOT_MR_RISK_BUDGET", f"{config.HL_SPOT_MR_RISK_BUDGET * 100:.2f}%", "Per-trade inverse-ATR risk budget as fraction of equity."),
        ("HL_SPOT_MR_FEE_HURDLE_MULT", f"{config.HL_SPOT_MR_FEE_HURDLE_MULT:g} × RT", "Minimum expected move hurdle over modeled round-trip costs."),
        ("Dedicated wallet", hls_addr or "not created yet", "Distinct secp256k1 wallet for Hyperliquid Spot (separate from Perps/Elysium/RH/RH Spot)."),
        ("API agent key", "configured" if has_key else "not set", "HL_SPOT_PRIVATE_KEY stays strictly inside .env (chmod 0600)."),
        ("Min 24h stream volume", f"${config.HL_SPOT_MIN_DAY_VOL_USD:,.0f}", "Minimum 24h notional volume for USDC spot pair WS subscription."),
        ("Max stream pairs", f"{config.HL_SPOT_MAX_STREAM_PAIRS}", "Cap on eligible spot pairs subscribed by hl_spot_stream."),
        ("Drawdown halt", _dd_value(pol), "Circuit 7 drawdown limit."),
    ])


@topic("safety.settings", every=60)
def settings(params: dict) -> dict:
    """The mode and limits from config, per trading type."""
    pols = _drawdown_policies(_circuits())
    tables = {"sol": {"title": "Mode and limits", "rows": _sol_settings(pols[rails.SOLANA_CIRCUIT])}}
    if config.RH_ENABLED:
        tables["rh"] = {"title": "Robinhood Chain — Memecoins mode and limits", "rows": _rh_settings(pols[rails.RH_CIRCUIT])}
    if _show_rh_spot():
        tables["rh_spot"] = {"title": "Robinhood Chain — Spot mode and limits", "rows": _rh_spot_settings(pols[rails.RH_SPOT_CIRCUIT])}
    if config.ELY_ENABLED:
        tables["ely"] = {"title": "Elysium mode and limits", "rows": _ely_settings(pols[rails.ELY_CIRCUIT])}
    if kalshi_enabled():
        tables["kalshi"] = {"title": "Kalshi mode and limits", "rows": _kalshi_settings(pols[rails.KALSHI_CIRCUIT])}
    if hl_enabled():
        tables["hyperliquid"] = {"title": "Hyperliquid — Perps v2 mode and limits", "rows": _hyperliquid_settings(pols[rails.HYPERLIQUID_CIRCUIT])}
    if config.HL_SPOT_ENABLED:
        tables["hl_spot"] = {"title": "Hyperliquid — Spot mode and limits", "rows": _hl_spot_settings(pols[rails.HL_SPOT_CIRCUIT])}
    return {"tables": tables, "caption": "Set in the project .env (restart required), except Drawdown halt which applies immediately from Safety."}


@topic("safety.kalshi_account", every=30)
def kalshi_account(params: dict) -> dict:
    """The Kalshi subaccount's live side. KALSHI_API_KEY_ID is a secret (config.SECRET_ENV_NAMES): never any part of it."""
    if not kalshi_enabled():
        return {"enabled": False}
    resting = q1("SELECT count(*) AS n, COALESCE(sum(price_cents * count), 0) AS c FROM kalshi_orders WHERE book LIKE %s AND status IN ('resting','submitted')", ("live%",)) or {}
    opens = q1("SELECT count(*) AS n, COALESCE(sum(cost_cents + fee_cents), 0) AS c FROM kalshi_positions WHERE book LIKE %s AND status = 'open'", ("live%",)) or {}
    w = q1("SELECT wealth, sol_free AS cash, ts FROM wealth_marks WHERE book = 'live_kalshi' ORDER BY ts DESC LIMIT 1") or {}
    return {"enabled": True, "key": "configured", "subaccount": config.KALSHI_SUBACCOUNT or None,
            "wealth": float(w["wealth"]) if w.get("wealth") is not None else None, "cash": float(w["cash"]) if w.get("cash") is not None else None,
            "ts": w.get("ts"), "open_n": int(opens.get("n") or 0), "open_usd": float(opens.get("c") or 0) / 100,
            "resting_n": int(resting.get("n") or 0), "resting_usd": float(resting.get("c") or 0) / 100}


# ---------------------------------------------------------------- maintenance
@contextmanager
def no_reset():
    """Held while an engine starts (processes.start) and while a reset runs: a reset never clears books under a starting engine."""
    if not _RESET.acquire(blocking=False):
        raise ActionError("A reset is archiving and clearing books right now: wait for it to finish.")
    lock_conn = None
    pg_locked = False
    try:
        from ...db.connection import connect
        lock_conn = connect(autocommit=True)
        pg_locked = bool(lock_conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (_RESET_LOCK_KEY,)).fetchone()["ok"])
        if not pg_locked:
            raise ActionError("A reset is archiving and clearing books right now in another process: wait for it to finish.")
        yield
    finally:
        if lock_conn is not None:
            if pg_locked:
                try:
                    lock_conn.execute("SELECT pg_advisory_unlock(%s)", (_RESET_LOCK_KEY,))
                except Exception:
                    pass
            try:
                lock_conn.close()
            except Exception:
                pass
        _RESET.release()


def engine_stopped(name: str, what: str) -> None:
    """Refuse unless ``name`` runs nowhere: not in this console, not as a CLI process, not in another console (resets use it)."""
    _hosting("reset")
    sup = runtime.sup()
    if sup.alive(name):
        raise ActionError(f"Stop the {what} first.")
    if why := runs_elsewhere(name):
        raise ActionError(f"The {what} is running ({why}): stop it first.")


@topic("safety.maintenance", every=3)
def maintenance(params: dict) -> dict:
    sup = runtime.sup(); k = kalshi_enabled()
    return {"runner_alive": sup.alive("runner"), "kalshi": k, "kalshi_runner_alive": bool(k and sup.alive("kalshi_runner")),
            "archive_dir": config.PG_ARCHIVE_DIR.name, "resetting": _RESET.locked(), "observer": isinstance(sup, runtime.Observer)}


@topic("safety.api_errors", every=15)
def api_errors(params: dict) -> dict:
    rows = q("SELECT ts, service, endpoint, status, error FROM api_calls WHERE NOT ok ORDER BY id DESC LIMIT 30")
    return {
        "rows": [
            {
                **r,
                "endpoint": scrub(r["endpoint"]) if r.get("endpoint") is not None else None,
                "error": scrub(r["error"]) if r.get("error") is not None else None,
            }
            for r in rows
        ]
    }


@action("safety.reset_training")
def reset_training(body: dict) -> dict:
    """Archive, then clear the old paper books (ops/reset.reset_training_state). Refused while the trading engine runs."""
    engine_stopped("runner", "trading engine")
    with no_reset():
        engine_stopped("runner", "trading engine")
        from ...ops.reset import reset_training_state
        out = reset_training_state(reason="console button")
    return {"message": f"Archived to {out['archived_to']}", "archived_to": out["archived_to"], "rows": out.get("rows")}


@action("safety.reset_kalshi_fly")
def reset_kalshi(body: dict) -> dict:
    """Archive, then clear the visual fly's paper books and learning (ops/reset.reset_kalshi_fly). Refused while the Kalshi engine runs."""
    if not kalshi_enabled():
        raise ActionError("Kalshi prediction markets have been deprecated and retired (2026-12-21).")
    engine_stopped("kalshi_runner", "Kalshi engine")
    with no_reset():
        engine_stopped("kalshi_runner", "Kalshi engine")
        from ...ops.reset import reset_kalshi_fly
        out = reset_kalshi_fly(reason="console button")
    return {"message": f"Archived to {out['archived_to']}", "archived_to": out["archived_to"], "rows": out.get("rows")}
