"""The bot's two memecoin wallets as the console shows them (System → Safety & wallet): each chain's address, native
balance and open live positions, in the chain's coin and in USD (SOL from Jupiter, ETH from a KyberSwap quote into USDG:
chain/prices.py), their withdrawals, and the withdrawal itself (chain/withdraw.py, rh/withdraw.py)."""
from __future__ import annotations

from datetime import datetime, timezone
import time

from .. import config, evm
from ..chain import withdraw as sol_withdraw
from ..chain.cluster_guard import SigningRefused
from ..chain.keys import WalletKeyError
from ..db.connection import transaction
from ..evm import guard as evm_guard, wallet as evm_wallet, withdraw as evm_withdraw
from ..execution import ledger
from ..logging_setup import scrub
from ..markets import MARKETS
from ..rh import guard as rh_guard, withdraw as rh_withdraw
from ..rh.wallet import FeeTooHigh, SendFailed
from ..chain import prices

# a withdrawal that raises one of these sent nothing
REFUSALS = (sol_withdraw.WithdrawRefused, SigningRefused, WalletKeyError, rh_withdraw.WithdrawRefused, rh_guard.SigningRefused, FeeTooHigh, SendFailed,
            evm_withdraw.WithdrawRefused, evm_guard.SigningRefused, evm_wallet.FeeTooHigh, evm_wallet.SendFailed)
SETTINGS = {
    "sol": "FUNDING_ADDRESSES",
    "rh": "RH_FUNDING_ADDRESSES",
    "rh_spot": "RH_SPOT_FUNDING_ADDRESSES",
    "ely": "ELY_FUNDING_ADDRESSES",
}


def refusal_types(chain: str | None = None) -> tuple[type[BaseException], ...]:
    """All withdrawal/signing refusal exception classes, lazily including RH Spot."""
    if chain == "rh_spot":
        from ..rh import spot_guard, spot_withdraw
        return REFUSALS + (spot_withdraw.WithdrawRefused, spot_guard.SigningRefused)
    try:
        from ..rh import spot_guard, spot_withdraw
        return REFUSALS + (spot_withdraw.WithdrawRefused, spot_guard.SigningRefused)
    except ImportError:
        return REFUSALS
_HYPE_USD: tuple[float | None, float] = (None, 0.0)


def _hype_usd() -> tuple[float | None, float]:
    """HYPE/USD spot price via KyberSwap 1 HYPE -> USDC quote on Elysium (60 s TTL cache)."""
    global _HYPE_USD
    px, at = _HYPE_USD
    now = time.time()
    if px is not None and now - at < 60.0:
        return px, at
    try:
        from ..evm import kyber
        rt = kyber.Kyber(evm.spec_for("ely")).get_route(kyber.NATIVE, config.ELY_USDC, 10**18)
        out = int((rt.get("routeSummary") or {}).get("amountOut") or 0)
        if out > 0:
            px = out / 1e6
            _HYPE_USD = (px, now)
            return px, now
    except Exception:
        pass
    return px, at


_DEXSCREENER_CHAIN = {"sol": "solana", "rh": "robinhood", "ely": "elysium"}


def dexscreener_base(chain: str) -> str | None:
    """Dexscreener chain base URL for supported live chains, or None on testnets / unsupported chains."""
    if chain == "rh" and config.RH_TESTNET:
        return None
    slug = _DEXSCREENER_CHAIN.get(chain)
    return f"https://dexscreener.com/{slug}" if slug else None


def dexscreener(chain: str, address: str | None) -> str | None:
    """Dexscreener token page URL for supported live chains, or None when unavailable."""
    if not address or not isinstance(address, str):
        return None
    addr = address.strip()
    if not addr:
        return None
    base = dexscreener_base(chain)
    return f"{base}/{addr}" if base else None


def explorer(chain: str, kind: str, value: str) -> str:
    """The block explorer's page of an address (``kind`` 'address') or a transaction ('tx')."""
    if chain == "sol":
        return f"https://solscan.io/{'account' if kind == 'address' else 'tx'}/{value}"
    if chain == "ely":
        return evm.spec_for("ely").explorer_url(kind, value)
    base = "https://explorer.testnet.chain.robinhood.com" if config.RH_TESTNET else "https://robinhoodchain.blockscout.com"
    return f"{base}/{kind}/{value}"


def address(chain: str) -> str | None:
    """The bot wallet's address: Solana's from its key (else the last one created), EVM's pinned BOT_ADDRESS."""
    if chain == "rh_spot":
        return (config.RH_SPOT_BOT_ADDRESS or "").lower() or None
    if chain != "sol":
        return (evm.spec_for(chain).bot_address() or "").lower() or None
    from ..chain.keys import bot_pubkey
    try:
        return bot_pubkey()
    except WalletKeyError:
        with transaction() as conn:
            r = conn.execute("SELECT pubkey FROM wallet_events WHERE kind = 'created' ORDER BY id DESC LIMIT 1").fetchone()
        return r["pubkey"] if r else None


def money(spec, *, book: str | None = None) -> dict | None:
    """The live book's money from its wallet, not its trades (None before the first wealth mark): ``start`` is the first
    mark, ``realized`` is what it holds with open positions at cost plus confirmed withdrawals/payouts less ``start`` (keeping
    what the trade ledger never sees: holder fee-shares on Solana, ETH burned or topped up outside a trade on Robinhood Chain),
    and ``pnl_since_start`` is current wealth plus confirmed withdrawals/payouts less ``start``. Single source of truth used by
    Overview, Trades, and Spot so no page recomputes a conflicting figure.

    Accepts a ``MarketSpec`` (optionally with ``book='live_rh_spot'``) or ``'rh_spot'`` / ``'live_rh_spot'``.
    """
    is_rh_spot = (
        spec in ("rh_spot", "live_rh_spot")
        or book == "live_rh_spot"
        or getattr(spec, "chain", None) == "rh_spot"
    )
    target_book = "live_rh_spot" if is_rh_spot else (book or spec.live_book)
    with transaction() as conn:
        m = conn.execute("SELECT wealth, positions_value, exposure FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 1", (target_book,)).fetchone()
        if m is None:
            return None
        start = float(conn.execute("SELECT wealth FROM wealth_marks WHERE book = %s ORDER BY ts LIMIT 1", (target_book,)).fetchone()["wealth"])
        if is_rh_spot:
            out = float(conn.execute(
                "SELECT COALESCE(sum(wei), 0) AS w FROM rh_spot_wallet_flows "
                "WHERE kind IN ('withdrawal', 'payout') AND status = 'confirmed'"
            ).fetchone()["w"]) / rh_withdraw.WEI
            held = float(conn.execute(
                "SELECT COALESCE(sum(basis_eth), 0) AS s FROM rh_spot_base_lots WHERE status = 'open'"
            ).fetchone()["s"])
        elif spec.chain == "sol":
            out = float(conn.execute(
                "SELECT COALESCE(sum((detail->>'sol')::float8), 0) AS s FROM wallet_events "
                "WHERE kind = 'withdrawal' AND detail->>'status' = 'confirmed'"
            ).fetchone()["s"])
            held = ledger.deposits_held(conn, target_book)
        else:
            es = evm.spec_for(spec.chain)
            out = float(conn.execute(
                f"SELECT COALESCE(sum(wei), 0) AS w FROM {es.t('wallet_flows')} "
                "WHERE kind IN ('withdrawal', 'payout') AND status = 'confirmed'"
            ).fetchone()["w"]) / rh_withdraw.WEI
            held = float(conn.execute(
                f"SELECT COALESCE(sum(basis_{es.u}), 0) AS s FROM {es.t('base_lots')} WHERE status = 'open'"
            ).fetchone()["s"])
    wealth_now = float(m["wealth"])
    return {
        "start": start,
        "realized": wealth_now - float(m["positions_value"] or 0) + float(m["exposure"] or 0) + held + out - start,
        "pnl_since_start": wealth_now + out - start,
    }

def _positions(book: str) -> dict:
    """The live book's open positions, valued at its last wealth mark (net of exit cost), or at cost before any mark."""
    from .book_stats import latest_mark, open_summary
    with transaction() as conn:
        r = open_summary(conn, book)
        m = latest_mark(conn, book) if r["n"] else None
    if m is None or m["positions_value"] is None:
        return {"n_open": r["n"], "positions": r["cost"], "marked_at": None}
    return {"n_open": r["n"], "positions": float(m["positions_value"]), "marked_at": m["ts"]}


def summary(chain: str) -> dict:
    """One chain's bot wallet: {chain, unit, address, native, n_open, positions, marked_at, price_usd, price_at, native_usd,
    positions_usd, total_usd, error}. Amounts in the chain's coin; a USD figure is None without a price. Never raises: a
    failed read is ``error``."""
    unit = "ETH" if chain == "rh_spot" else MARKETS[chain].unit
    live_book = "live_rh_spot" if chain == "rh_spot" else MARKETS[chain].live_book
    out = {"chain": chain, "unit": unit, "address": None, "native": None, "error": None, **_positions(live_book)}
    try:
        out["address"] = address(chain)
        if out["address"] and chain == "sol":
            from ..chain.rpc import HttpSolanaRpc
            out["native"] = HttpSolanaRpc().get_balance(out["address"]) / config.LAMPORTS_PER_SOL
        elif out["address"] and chain in ("rh", "rh_spot"):
            from ..rh.rpc import RhRpc
            out["native"] = RhRpc().get_balance(out["address"]) / rh_withdraw.WEI
        elif out["address"]:
            from ..evm.rpc import EvmChainRpc
            out["native"] = EvmChainRpc(evm.spec_for(chain)).get_balance(out["address"]) / evm_withdraw.WEI
    except Exception as e:                                              # noqa: BLE001 — the page shows it, the rest still renders
        out["error"] = f"{type(e).__name__}: {scrub(str(e))[:200]}"
    px, at = prices.sol_usd() if chain == "sol" else (_hype_usd() if chain == "ely" else prices.eth_usd())
    usd = (lambda v: v * px if px and v is not None else None)
    out.update(price_usd=px or None, price_at=datetime.fromtimestamp(at, timezone.utc) if at else None, native_usd=usd(out["native"]),
               positions_usd=usd(out["positions"]), total_usd=usd(None if out["native"] is None else out["native"] + out["positions"]))
    return out


def destinations(chain: str) -> list[str]:
    if chain == "sol":
        return sol_withdraw.destinations()
    if chain == "rh":
        return rh_withdraw.destinations()
    if chain == "rh_spot":
        from ..rh import spot_withdraw
        return spot_withdraw.destinations()
    return evm_withdraw.destinations(evm.spec_for(chain))


def withdraw_blockers(chain: str) -> list[str]:
    """Why the console cannot withdraw from ``chain``'s bot wallet (empty: it can). Reads no chain."""
    out = []
    if chain == "sol":
        if config.SOLANA_CLUSTER != "mainnet-beta":
            out.append(f"SOLANA_CLUSTER is {config.SOLANA_CLUSTER}, the bot wallet is on mainnet-beta")
        from ..chain.keys import key_available
        if not key_available():
            out.append("no bot key in this process (BOT_PRIVATE_KEY)")
    elif chain == "rh":
        try:
            rh_guard.pinned_key()
        except rh_guard.SigningRefused as e:
            out.append(f"no usable RH key: {e}")
    elif chain == "rh_spot":
        from ..rh import spot_guard
        spot_addr = (config.RH_SPOT_BOT_ADDRESS or "").lower()
        meme_addr = (config.RH_BOT_ADDRESS or "").lower()
        if spot_addr and meme_addr and spot_addr == meme_addr:
            out.append("RH_SPOT_BOT_ADDRESS matches RH_BOT_ADDRESS: spot wallet must be separate from the memecoin wallet")
        try:
            spot_guard.pinned_key()
        except spot_guard.SigningRefused as e:
            out.append(f"no usable RH Spot key: {e}")
    else:
        try:
            evm_guard.pinned_key(evm.spec_for(chain))
        except evm_guard.SigningRefused as e:
            out.append(f"no usable {chain.upper()} key: {e}")
    if not destinations(chain):
        out.append(f"list your own wallet in {SETTINGS[chain]} (.env), then restart the console")
    return out


def limits(chain: str, to: str) -> dict:
    """Fresh chain reads for a withdrawal to ``to``: the balance, the fee, what must stay and the most that can go out."""
    if chain == "sol":
        from ..chain.keys import bot_pubkey
        from ..chain.rpc import HttpSolanaRpc
        return sol_withdraw.limits(HttpSolanaRpc(), bot_pubkey(), to)
    if chain == "rh":
        return rh_withdraw.limits(rh_withdraw.wallet(to), to.lower())
    if chain == "rh_spot":
        from ..rh import spot_withdraw
        return spot_withdraw.limits(spot_withdraw.wallet(to), to.lower())
    es = evm.spec_for(chain)
    return evm_withdraw.limits(es, evm_withdraw.wallet(es, to), to.lower())


def plan(chain: str, lim: dict, amount: float | None) -> tuple[int, str | None]:
    """(base units to send, why not or None) for ``amount`` of the coin, or everything withdrawable when None."""
    if chain == "sol":
        return sol_withdraw.plan(lim, amount)
    if chain == "rh":
        return rh_withdraw.plan(lim, amount)
    if chain == "rh_spot":
        from ..rh import spot_withdraw
        return spot_withdraw.plan(lim, amount)
    return evm_withdraw.plan(evm.spec_for(chain), lim, amount)


def withdraw(chain: str, amount: float | None, to: str) -> dict:
    """Send ``amount`` of the chain's coin (None: everything withdrawable) to ``to``, one of your own wallets. Returns
    {status, tx, amount, to}: status 'confirmed', 'failed' (only the fee moved), 'expired' (nothing moved) or 'pending'
    (sent, no receipt yet). Raises one of ``refusal_types(chain)`` when nothing was sent."""
    if chain == "sol":
        r = sol_withdraw.withdraw(amount, to)
        return {"status": {"failed_on_chain": "failed"}.get(r["status"], r["status"]), "tx": r["signature"],
                "amount": r["lamports"] / config.LAMPORTS_PER_SOL, "to": to}
    if chain == "rh_spot":
        from ..rh import spot_withdraw
        r = spot_withdraw.withdraw(amount, to)
    else:
        r = rh_withdraw.withdraw(amount, to) if chain == "rh" else evm_withdraw.withdraw(evm.spec_for(chain), amount, to)
    return {"status": {"mined_ok": "confirmed", "reverted": "failed"}.get(r["status"], r["status"]), "tx": r["hash"],
            "amount": r["wei"] / rh_withdraw.WEI, "to": r["to"]}


def history(chain: str, addr: str | None, limit: int = 20) -> list[dict]:
    """The wallet's latest withdrawals: {when, amount, to, status, tx}."""
    if not addr:
        return []
    with transaction() as conn:
        if chain == "sol":
            rows = conn.execute("SELECT ts AS \"when\", (detail->>'sol')::float AS amount, detail->>'to' AS \"to\", detail->>'status' AS status, "
                                "detail->>'signature' AS tx FROM wallet_events WHERE kind = 'withdrawal' AND pubkey = %s ORDER BY id DESC LIMIT %s",
                                (addr, limit)).fetchall()
        elif chain == "rh_spot":
            rows = conn.execute("SELECT created_at AS \"when\", value_wei / 1e18 AS amount, to_addr AS \"to\", status, hash AS tx FROM rh_spot_txs "
                                "WHERE kind = 'transfer' AND from_addr = %s ORDER BY id DESC LIMIT %s", (addr.lower(), limit)).fetchall()
        else:
            txs_tbl = evm.spec_for(chain).t("txs")
            rows = conn.execute(f"SELECT created_at AS \"when\", value_wei / 1e18 AS amount, to_addr AS \"to\", status, hash AS tx FROM {txs_tbl} "
                                "WHERE kind = 'transfer' AND from_addr = %s ORDER BY id DESC LIMIT %s", (addr.lower(), limit)).fetchall()
    return [dict(r) for r in rows]
