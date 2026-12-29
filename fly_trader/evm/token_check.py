"""Plain Uniswap v4 ERC-20 contract safety checks (shared core across EVM chains and Robinhood Chain)."""
from __future__ import annotations

import logging
import re

from .. import config
from ..chain.evm import EvmRpcError
from . import abi, templates

log = logging.getLogger(__name__)

POWERS: dict[str, tuple[str, ...]] = {
    "mint": ("mint(address,uint256)", "mint(uint256)", "mintTo(address,uint256)", "grantMintRole(address)", "grantMintAndBurnRoles(address)",
             "setMinter(address,bool)", "addMinter(address)", "setPeer(uint32,bytes32)"),
    "upgrade": ("upgradeTo(address)", "upgradeToAndCall(address,bytes)", "upgradeToSellGate()", "upgradeToBlacklist()"),
    "blacklist": ("setBlacklist(address,bool)", "setBlacklistBatch(address[],bool)", "addBlacklistAddress(address)", "blacklist(address)",
                  "addToBlacklist(address)", "blacklistAddress(address,bool)", "setSellTarget(address,bool)", "setSellTargets(address[],bool)",
                  "blockVenue(address)", "setTransferAllowed(address,bool)", "setBot(address,bool)", "setBots(address[],bool)", "addBots(address[])",
                  "freeze(address)"),
    "pause": ("pause()",),
    "tax setter": ("setFee(uint256)", "setFees(uint256,uint256)", "setTaxes(uint256,uint256)", "setTaxBps(uint16,uint16)", "setProjectTaxRates(uint16,uint16)",
                   "setRateControl(uint16,uint16)", "setBuyFee(uint256)", "setSellFee(uint256)", "updateFees(uint256,uint256)"),
    "transfer hook": ("setHook(address)", "setGateHook(address,bool)", "setPoolManagerGate(bool,bool)", "setMsgInspector(address)"),
    "trading switch": ("enableTrading()", "openTrading()", "setMaxTxAmount(uint256)", "setMaxWalletSize(uint256)", "setLaunchLimits(uint16,uint16)",
                       "lockPool(address)", "unlockPool()", "setLimitExempt(address,bool)", "setWalletExempt(address,bool)", "disableBalanceLimit()",
                       "enableTransfers()"),
}
TAXES = ("buyTax()", "sellTax()", "buyFee()", "sellFee()", "taxWallet()", "buyTaxBps()", "sellTaxBps()", "totalBuyFeeBasisPoints()", "totalSellFeeBasisPoints()",
         "projectBuyTaxBasisPoints()", "projectSellTaxBasisPoints()", "totalBuyTaxBasisPoints()", "totalSellTaxBasisPoints()", "buyFeePercent()",
         "sellFeePercent()", "buyFeeBasisPoints()", "sellFeeBasisPoints()", "taxFee()", "getTaxConfig()")
ROLES = ("hasRole(bytes32,address)", "grantRole(bytes32,address)")
ADMINS = ("admin()", "getAdmin()", "governance()", "pendingOwner()", "controller()", "authority()", "manager()", "operator()", "DEFAULT_ADMIN_ROLE()")
SEL: dict[str, tuple[str, str]] = {abi.selector(s).hex(): (cat, s) for cat, sigs in POWERS.items() for s in sigs}
TAX_SEL = {abi.selector(s).hex() for s in TAXES}
ROLE_SEL = {abi.selector(s).hex() for s in ROLES}
ADMIN_SEL = {abi.selector(s).hex() for s in ADMINS}
OWNER_SEL = abi.selector("owner()").hex()
ADMIN_GETTER_SEL = abi.selector("admin()").hex()
IMPL_SLOT = "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc"
BEACON_SLOT = "0xa3f0ad74e5423aebfd80d3ef4346578335a9a72aeaee59ff6cb3582b35133d50"
ADMIN_SLOT = "0xb53127684a568b3173ae13b9f8a6016e243e63b6e8ee1178d6a717850b5d6103"  # EIP-1967 admin slot
CLONE_PREFIXES = ("363d3d373d3d3d363d73", "365f5f375f5f365f73", "3d3d3d3d363d3d37363d73")
DEAD = {0, 0xdead, int("000000000000000000000000000000000000dEaD", 16)}
MAJORS = {"ETH", "WETH", "USDG", "USDC", "USDT", "U", "USD", "DAI", "PYUSD", "USDE", "CBBTC", "WBTC", "HBTC", "BTC", "TBTC", "WSTETH", "STETH", "WEETH",
          "EZETH", "RETH", "CBETH", "LINK", "HYPE", "WHYPE", "KHYPE", "KNTQ", "UBTC", "TAO", "SOL", "WSOL", "ARB", "OP", "UNI", "AAVE", "VIRTUAL",
          "LIT", "RAM", "UP", "PONS"}
STOCK_NAME = re.compile(r"robinhood token|tokeni[sz]ed|xstock|ondo|wrapped|bridged|\bstock\b", re.I)
TRANSFER_FROM = abi.selector("transferFrom(address,address,uint256)").hex()
TRANSFER_SEL = abi.selector("transfer(address,uint256)").hex()
APPROVE_SEL = abi.selector("approve(address,uint256)").hex()
BALANCE_OF_SEL = abi.selector("balanceOf(address)").hex()
DEAD_ADDR = "000000000000000000000000000000000000dead"
PROBE_BUYER = "0x11111111111111111111111111111111111111fe"
MAX_CLONE_DEPTH = 2
MAX_TOKEN_TAX_BPS = config.env_int("MAX_TOKEN_TAX_BPS", 500, min_val=0, max_val=10_000)


def _code_bytes(code_hex: str) -> bytes:
    h = code_hex[2:] if code_hex.startswith("0x") else code_hex
    return bytes.fromhex(h)


def selectors(code_hex: str) -> set[str]:
    """The dispatcher's function selectors: PUSH4 (and PUSH3 zero-prefixed selectors) followed by EQ/DUP2/GT/LT."""
    b = _code_bytes(code_hex); i = 0; out = set()
    while i < len(b):
        op = b[i]
        if op == 0x63 and i + 5 < len(b) and b[i + 5] in (0x14, 0x81, 0x11, 0x10):
            out.add(b[i + 1:i + 5].hex())
        elif op == 0x62 and i + 4 < len(b) and b[i + 4] in (0x14, 0x81, 0x11, 0x10):
            out.add("00" + b[i + 1:i + 4].hex())
        i += 1 + (op - 0x5f if 0x60 <= op <= 0x7f else 0)
    return out


def has_delegatecall(code_hex: str) -> bool:
    """True when runtime bytecode executes DELEGATECALL (0xF4), skipping PUSH operands."""
    b = _code_bytes(code_hex); i = 0
    while i < len(b):
        op = b[i]
        if op == 0xF4:
            return True
        i += 1 + (op - 0x5f if 0x60 <= op <= 0x7f else 0)
    return False


def clone_target(code_hex: str) -> str | None:
    c = (code_hex[2:] if code_hex.startswith("0x") else code_hex).lower()
    for p in CLONE_PREFIXES:
        if c.startswith(p) and len(c) >= len(p) + 40:
            return "0x" + c[len(p):len(p) + 40]
    return None


def judge(sels: set[str], *, owner_live: bool, upgradeable: bool, decimals: int | None, symbol: str | None, name: str | None,
          extra_majors: tuple[str, ...] = (), known_template: bool = False, delegatecall: bool = False) -> tuple[bool, str, list[str]]:
    powers = sorted({SEL[s][0] for s in sels if s in SEL})
    if upgradeable:
        return False, "upgradeable proxy: its owner can replace the code", powers
    if delegatecall and not known_template:
        return False, "DELEGATECALL outside allowlisted template", powers
    if decimals != 18:
        return False, f"{decimals} decimals (only 18 are traded)", powers
    sym = (symbol or "").strip().upper(); nm = name or ""
    if sym in MAJORS or sym in {m.upper() for m in extra_majors} or STOCK_NAME.search(nm):
        return False, f"a major, stablecoin or tokenized asset ({symbol}, {name})", powers
    if sels & TAX_SEL:
        return False, "a built-in buy or sell tax", powers
    if powers and not known_template:
        return False, "admin power selector outside allowlisted template: " + ", ".join(powers), powers
    has_other_admin = bool(sels & ADMIN_SEL)
    if powers and (owner_live or has_other_admin or (sels & ROLE_SEL)):
        who = "its owner" if owner_live else ("an admin role" if (sels & ROLE_SEL) else "a non-owner admin")
        return False, f"{who} can " + ", ".join(powers), powers
    if has_other_admin and not known_template:
        return False, "non-owner admin selector outside allowlisted template", powers
    return True, "no owner or admin powers" if not powers else "powers with a renounced owner (" + ", ".join(powers) + ")", powers


def _is_hex_word(v) -> bool:
    return isinstance(v, str) and v.startswith("0x") and len(v) == 66 and all(c in "0123456789abcdefABCDEF" for c in v[2:])


def _word_address(v) -> int:
    if not isinstance(v, str) or not v.startswith("0x"):
        return 0
    try:
        return int(v, 16)
    except ValueError:
        return 0


def _is_revert(err) -> bool:
    if not isinstance(err, EvmRpcError):
        return False
    msg = (err.message or str(err)).lower()
    return err.code == 3 or "revert" in msg


def _str(v) -> str | None:
    if not isinstance(v, str) or len(v) < 2 + 128:
        return None
    try:
        return abi.decode(["string"], bytes.fromhex(v[2:]))[0]
    except Exception:
        return None


def _is_slot_over(err: Exception) -> bool:
    return type(err).__name__ == "SlotOver"


def _is_valid_live_addr(v) -> bool:
    if not isinstance(v, str) or not v.startswith("0x") or len(v) != 42:
        return False
    try:
        return int(v, 16) not in DEAD
    except ValueError:
        return False


def _extract_word_addr(v) -> tuple[str | None, bool]:
    """Extract a 20-byte address from a 32-byte ABI/storage word. Returns ``(addr_or_none, malformed)``."""
    if v in ("0x", ""):
        return None, False
    if not _is_hex_word(v):
        return None, True
    if int(v[2:26], 16) != 0:
        return None, True
    addr = "0x" + v[-40:].lower()
    return (addr if int(addr, 16) not in DEAD else None), False


def _erc20_bool_ok(out) -> bool:
    if not isinstance(out, str):
        return False
    if out in ("0x", ""):
        return True
    try:
        return int(out, 16) != 0
    except ValueError:
        return False


def _read_contract_actors(rpc, token: str) -> tuple[list[str], bool]:
    """Inspect ``owner()``, ``admin()``, EIP-1967 ``ADMIN_SLOT``, and EIP-1967 ``IMPL_SLOT`` (plus its admin/owner).
    Returns ``(actors, rpc_error)`` where ``rpc_error=True`` signals callers to fail closed."""
    actors: list[str] = []
    seen: set[str] = set()

    def _add(addr: str | None) -> None:
        if addr and addr not in seen:
            seen.add(addr)
            actors.append(addr)

    def _probe_target(target: str, *, follow_impl: bool) -> bool:
        for sel_hex, label in ((OWNER_SEL, "owner()"), (ADMIN_GETTER_SEL, "admin()")):
            try:
                raw = rpc.call("eth_call", [{"to": target, "data": "0x" + sel_hex}, "latest"])
            except Exception as e:
                if _is_slot_over(e):
                    raise
                if _is_revert(e):
                    continue
                log.warning("token_check %s read failed for %s: %s (failing closed)", label, target, str(e)[:160])
                return True
            addr, bad = _extract_word_addr(raw)
            if bad:
                log.warning("token_check %s returned malformed word for %s (failing closed)", label, target)
                return True
            _add(addr)

        try:
            raw_admin = rpc.call("eth_getStorageAt", [target, ADMIN_SLOT, "latest"])
        except Exception as e:
            if _is_slot_over(e):
                raise
            log.warning("token_check EIP-1967 ADMIN_SLOT read failed for %s: %s (failing closed)", target, str(e)[:160])
            return True
        adm_addr, adm_bad = _extract_word_addr(raw_admin)
        if adm_bad:
            log.warning("token_check EIP-1967 ADMIN_SLOT malformed for %s (failing closed)", target)
            return True
        _add(adm_addr)

        if follow_impl:
            try:
                raw_impl = rpc.call("eth_getStorageAt", [target, IMPL_SLOT, "latest"])
            except Exception as e:
                if _is_slot_over(e):
                    raise
                log.warning("token_check EIP-1967 IMPL_SLOT read failed for %s: %s (failing closed)", target, str(e)[:160])
                return True
            impl_addr, impl_bad = _extract_word_addr(raw_impl)
            if impl_bad:
                log.warning("token_check EIP-1967 IMPL_SLOT malformed for %s (failing closed)", target)
                return True
            if impl_addr and impl_addr != target:
                if _probe_target(impl_addr, follow_impl=False):
                    return True
        return False

    err = _probe_target(token.lower(), follow_impl=True)
    return actors, err


def creator_can_move(rpc, token: str, creator: str | None, holder: str, *, deployer: str | None = None,
                     owner: str | None = None, deploy_tx: str | None = None,
                     extra_actors: tuple[str, ...] | list[str] = ()) -> bool:
    """Return True (UNSAFE) if the creator, actual contract deployer, ``owner()``, ``admin()``, or EIP-1967
    proxy/implementation admin can call ``transferFrom(holder, DEAD, 1)`` without approval — OR on any RPC error
    (fail CLOSED; ``SlotOver`` still propagates so mid-minute slots yield without marking unsafe/ok)."""
    if rpc is None or not hasattr(rpc, "call"):
        log.warning("creator_can_move: missing RPC for %s; failing closed", token)
        return True
    t = token.lower()
    h = holder.lower()
    if creator is None and deployer is None and deploy_tx is None:
        log.warning("creator_can_move: unknown creator/deployer for %s; failing closed", t)
        return True

    actors: list[str] = []
    seen: set[str] = set()

    def _add(a: str | None) -> None:
        if _is_valid_live_addr(a):
            al = a.lower()
            if al not in seen:
                seen.add(al)
                actors.append(al)

    _add(creator)
    _add(deployer)
    _add(owner)
    for a in extra_actors or ():
        _add(a)

    if deploy_tx:
        try:
            dtx = rpc.tx_by_hash(deploy_tx) if hasattr(rpc, "tx_by_hash") else rpc.call("eth_getTransactionByHash", [deploy_tx])
        except Exception as e:
            if _is_slot_over(e):
                raise
            log.warning("creator_can_move: deploy_tx %s lookup failed for %s: %s (failing closed)", deploy_tx, t, str(e)[:160])
            return True
        dep_from = (dtx or {}).get("from") if isinstance(dtx, dict) else None
        if not _is_valid_live_addr(dep_from):
            log.warning("creator_can_move: deploy_tx %s missing valid sender for %s (failing closed)", deploy_tx, t)
            return True
        _add(dep_from)

    discovered, rpc_err = _read_contract_actors(rpc, t)
    if rpc_err:
        return True
    for a in discovered:
        _add(a)

    if not actors:
        log.warning("creator_can_move: zero verifiable privileged actors for %s; failing closed", t)
        return True

    data = "0x" + TRANSFER_FROM + "0" * 24 + h[2:] + "0" * 24 + DEAD_ADDR + format(1, "064x")
    for actor in actors:
        try:
            out = rpc.call("eth_call", [{"from": actor, "to": t, "data": data}, "latest"])
        except Exception as e:
            if _is_slot_over(e):
                raise
            if _is_revert(e):
                continue
            log.warning("creator_can_move: RPC error probing actor=%s token=%s: %s (failing closed)", actor, t, str(e)[:160])
            return True
        if not isinstance(out, str):
            log.warning("creator_can_move: unexpected response type %s for actor=%s token=%s (failing closed)", type(out).__name__, actor, t)
            return True
        if out in ("0x", ""):
            return True
        try:
            if int(out, 16) != 0:
                return True
        except ValueError:
            log.warning("creator_can_move: non-hex response for actor=%s token=%s (failing closed)", actor, t)
            return True
    return False


def probe_amount_for_decimals(quote_decimals: int | None) -> int:
    """Small non-impactful quote probe amount in raw units scaled to ``quote_decimals``:
    - 18-dec native/stocks (ETH/HYPE/TSLA): ``10**15`` (0.001 units)
    - 8-dec BTC (cbBTC/WBTC/UBTC): ``10**4`` (0.0001 BTC)
    - 6-dec stables (USDG/USDC/USDT): ``10**6`` ($1.00)
    """
    d = 18 if quote_decimals is None else max(0, int(quote_decimals))
    if d >= 12:
        return 10 ** (d - 3)
    if d >= 8:
        return 10 ** (d - 4)
    return 10 ** d


def simulate_round_trip(rpc, token: str, *, pool_key: tuple | None = None, quoter: str | None = None,
                        quote_asset: str | None = None, holder: str | None = None, seller: str | None = None,
                        sell_target: str | None = None, amount_in: int | None = None,
                        quote_decimals: int | None = None,
                        max_tax_bps: int | None = None) -> dict:
    """Dynamic ``eth_call`` honeypot & transfer-tax check:
    1. When ``pool_key``, ``quoter``, and ``quote_asset`` are provided: simulates buy -> sell via V4Quoter and flags
       revert-on-buy, revert-on-sell, zero output, or round-trip tax above ``MAX_TOKEN_TAX_BPS``.
    2. Simulates ERC-20 ``approve()`` from a non-exempt buyer and (when ``holder`` has balance > 0) ``transfer()``
       buy & sell feasibility, flagging revert-on-sell or failed transfers.
    Returns ``skipped=True`` when ``rpc`` is absent or does not expose ``call()`` (keeps pure static tests working).
    """
    if rpc is None or not hasattr(rpc, "call"):
        return {"ok": True, "skipped": True, "reason": "no rpc for simulation", "revert_on_buy": False, "revert_on_sell": False, "tax_bps": None}

    probe_in = int(amount_in) if amount_in is not None else probe_amount_for_decimals(quote_decimals)
    if probe_in <= 0:
        probe_in = 1
    limit_bps = MAX_TOKEN_TAX_BPS if max_tax_bps is None else int(max_tax_bps)
    t = token.lower()
    target = (sell_target or holder or ("0x" + DEAD_ADDR)).lower()
    tax_bps: float | None = None
    buy_out: int | None = None
    sell_out: int | None = None

    # 1. V4 Quoter buy -> sell round-trip simulation
    if pool_key is not None and quoter and quote_asset is not None:
        from . import univ4
        q_addr = quoter.lower()
        buy_cd = "0x" + univ4.quote_calldata(pool_key, quote_asset, probe_in).hex()
        try:
            raw_buy = rpc.call("eth_call", [{"to": q_addr, "data": buy_cd}, "latest"])
        except Exception as e:
            if _is_slot_over(e):
                raise
            is_rev = _is_revert(e)
            return {"ok": False, "skipped": False, "reason": f"honeypot: buy quote {'reverted' if is_rev else 'failed'} ({str(e)[:120]})",
                    "revert_on_buy": is_rev, "revert_on_sell": False, "tax_bps": None}
        try:
            buy_out, _ = abi.decode(["uint256", "uint256"], bytes.fromhex(raw_buy[2:]))
        except Exception as e:
            return {"ok": False, "skipped": False, "reason": f"honeypot: malformed buy quote ({str(e)[:100]})",
                    "revert_on_buy": False, "revert_on_sell": False, "tax_bps": None}
        if buy_out <= 0:
            return {"ok": False, "skipped": False, "reason": "honeypot: zero buy quote output",
                    "revert_on_buy": True, "revert_on_sell": False, "tax_bps": None}

        sell_cd = "0x" + univ4.quote_calldata(pool_key, t, buy_out).hex()
        try:
            raw_sell = rpc.call("eth_call", [{"to": q_addr, "data": sell_cd}, "latest"])
        except Exception as e:
            if _is_slot_over(e):
                raise
            is_rev = _is_revert(e)
            return {"ok": False, "skipped": False, "reason": f"honeypot: sell quote {'reverted' if is_rev else 'failed'} ({str(e)[:120]})",
                    "revert_on_buy": False, "revert_on_sell": True, "tax_bps": None}
        try:
            sell_out, _ = abi.decode(["uint256", "uint256"], bytes.fromhex(raw_sell[2:]))
        except Exception as e:
            return {"ok": False, "skipped": False, "reason": f"honeypot: malformed sell quote ({str(e)[:100]})",
                    "revert_on_buy": False, "revert_on_sell": True, "tax_bps": None}
        if sell_out <= 0:
            return {"ok": False, "skipped": False, "reason": "honeypot: zero sell quote output",
                    "revert_on_buy": False, "revert_on_sell": True, "tax_bps": None}

        rt_loss_bps = max(0.0, (1.0 - (sell_out / float(probe_in))) * 10_000.0)
        lp_fee_raw = int(pool_key[2])
        lp_rt_bps = (2.0 * (lp_fee_raw / 100.0)) if lp_fee_raw < 0x800000 else 0.0
        tax_bps = round(max(0.0, rt_loss_bps - lp_rt_bps), 2)
        if tax_bps > limit_bps:
            return {"ok": False, "skipped": False,
                    "reason": f"excessive transfer tax ({tax_bps:.0f} bps > {limit_bps} bps)",
                    "revert_on_buy": False, "revert_on_sell": False, "tax_bps": tax_bps,
                    "buy_out": buy_out, "sell_out": sell_out}

    # 2. ERC-20 approve() feasibility check from a non-exempt probe buyer
    approve_cd = "0x" + APPROVE_SEL + "0" * 24 + target[2:] + format(probe_in, "064x")
    try:
        app_out = rpc.call("eth_call", [{"from": PROBE_BUYER, "to": t, "data": approve_cd}, "latest"])
    except Exception as e:
        if _is_slot_over(e):
            raise
        return {"ok": False, "skipped": False, "reason": f"honeypot: approve {'reverted' if _is_revert(e) else 'failed'} ({str(e)[:120]})",
                "revert_on_buy": False, "revert_on_sell": True, "tax_bps": tax_bps}
    if not _erc20_bool_ok(app_out):
        return {"ok": False, "skipped": False, "reason": "honeypot: approve returned false",
                "revert_on_buy": False, "revert_on_sell": True, "tax_bps": tax_bps}

    # 3. Direct ERC-20 transfer() buy & sell simulation when holder or seller is supplied
    if holder:
        h_addr = holder.lower()
        bal_cd = "0x" + BALANCE_OF_SEL + "0" * 24 + h_addr[2:]
        try:
            bal_raw = rpc.call("eth_call", [{"to": t, "data": bal_cd}, "latest"])
            bal = int(bal_raw, 16) if isinstance(bal_raw, str) and bal_raw.startswith("0x") and len(bal_raw) > 2 else 0
        except Exception as e:
            if _is_slot_over(e):
                raise
            return {"ok": False, "skipped": False, "reason": f"honeypot: balanceOf read failed ({str(e)[:120]})",
                    "revert_on_buy": False, "revert_on_sell": False, "tax_bps": tax_bps}
        if bal > 0:
            xfer_amt = min(probe_in, max(1, bal // 100))
            buy_x_cd = "0x" + TRANSFER_SEL + "0" * 24 + PROBE_BUYER[2:] + format(xfer_amt, "064x")
            try:
                bx_out = rpc.call("eth_call", [{"from": h_addr, "to": t, "data": buy_x_cd}, "latest"])
            except Exception as e:
                if _is_slot_over(e):
                    raise
                return {"ok": False, "skipped": False, "reason": f"honeypot: buy transfer {'reverted' if _is_revert(e) else 'failed'} ({str(e)[:120]})",
                        "revert_on_buy": True, "revert_on_sell": False, "tax_bps": tax_bps}
            if not _erc20_bool_ok(bx_out):
                return {"ok": False, "skipped": False, "reason": "honeypot: buy transfer returned false",
                        "revert_on_buy": True, "revert_on_sell": False, "tax_bps": tax_bps}

            sell_from = seller.lower() if seller else h_addr
            sell_dest = h_addr if seller else (sell_target.lower() if sell_target and sell_target.lower() != h_addr else ("0x" + DEAD_ADDR))
            sell_x_cd = "0x" + TRANSFER_SEL + "0" * 24 + sell_dest[2:] + format(xfer_amt, "064x")
            try:
                sx_out = rpc.call("eth_call", [{"from": sell_from, "to": t, "data": sell_x_cd}, "latest"])
            except Exception as e:
                if _is_slot_over(e):
                    raise
                return {"ok": False, "skipped": False, "reason": f"honeypot: sell transfer {'reverted' if _is_revert(e) else 'failed'} ({str(e)[:120]})",
                        "revert_on_buy": False, "revert_on_sell": True, "tax_bps": tax_bps}
            if not _erc20_bool_ok(sx_out):
                return {"ok": False, "skipped": False, "reason": "honeypot: sell transfer returned false",
                        "revert_on_buy": False, "revert_on_sell": True, "tax_bps": tax_bps}

    return {"ok": True, "skipped": False, "reason": "round-trip simulation passed",
            "revert_on_buy": False, "revert_on_sell": False, "tax_bps": tax_bps,
            "buy_out": buy_out, "sell_out": sell_out}


def check(rpc, token: str, *, extra_majors: tuple[str, ...] = (), templates_mod=None,
          pool_key: tuple | None = None, quoter: str | None = None, quote_asset: str | None = None,
          holder: str | None = None, seller: str | None = None, sell_target: str | None = None,
          amount_in: int | None = None, quote_decimals: int | None = None,
          max_tax_bps: int | None = None, simulate: bool = True) -> dict:
    tpl_mod = templates if templates_mod is None else templates_mod
    t = token.lower()
    call = lambda sig: ("eth_call", [{"to": t, "data": "0x" + abi.selector(sig).hex()}, "latest"])
    r = rpc.batch([("eth_getCode", [t, "latest"]), ("eth_getStorageAt", [t, IMPL_SLOT, "latest"]), ("eth_getStorageAt", [t, BEACON_SLOT, "latest"]),
                   call("decimals()"), call("symbol()"), call("name()"), call("totalSupply()"), call("owner()")])
    if not isinstance(r[0], str) or r[0] in ("", "0x"):
        raise RuntimeError(f"no code at {t}")
    if not isinstance(r[1], str):
        raise RuntimeError(f"IMPL_SLOT read failed for {t}: {r[1]}")
    if not isinstance(r[2], str):
        raise RuntimeError(f"BEACON_SLOT read failed for {t}: {r[2]}")
    if isinstance(r[3], EvmRpcError) and not _is_revert(r[3]):
        raise RuntimeError(f"decimals() read failed for {t}: {r[3]}")
    if isinstance(r[6], EvmRpcError) and not _is_revert(r[6]):
        raise RuntimeError(f"totalSupply() read failed for {t}: {r[6]}")

    code = r[0]
    upgradeable = (_word_address(r[1]) != 0) or (_word_address(r[2]) != 0)
    impl = None; body = code
    for _ in range(MAX_CLONE_DEPTH):
        nxt = clone_target(body)
        if not nxt:
            break
        impl = nxt
        res_code = rpc.batch([("eth_getCode", [nxt, "latest"])])[0]
        if not isinstance(res_code, str) or res_code in ("", "0x"):
            raise RuntimeError(f"no code at clone target {nxt} for {t}")
        body = res_code
    nested_too_deep = clone_target(body) is not None
    if nested_too_deep:
        upgradeable = True

    sels = selectors(body)
    dec = int(r[3], 16) if isinstance(r[3], str) and r[3] not in ("0x", "") else None
    owner = None
    owner_live = False
    if OWNER_SEL in sels:
        if isinstance(r[7], EvmRpcError):
            if not _is_revert(r[7]):
                raise RuntimeError(f"owner() read failed for {t}: {r[7]}")
        elif isinstance(r[7], str) and r[7] not in ("0x", ""):
            if not _is_hex_word(r[7]) or int(r[7][2:26], 16) != 0:
                owner_live = True
            else:
                owner = "0x" + r[7][-40:].lower()
                owner_live = int(owner, 16) not in DEAD
        else:
            raise RuntimeError(f"owner() returned unexpected value for {t}: {type(r[7]).__name__}")
    elif isinstance(r[7], str) and _is_hex_word(r[7]) and int(r[7][2:26], 16) == 0:
        owner = "0x" + r[7][-40:].lower()
        owner_live = int(owner, 16) not in DEAD

    supply = int(r[6], 16) if isinstance(r[6], str) and r[6] not in ("0x", "") else None
    sym, nm = _str(r[4]), _str(r[5])
    tpl = tpl_mod.template_id(body)
    tpl_known = bool(tpl_mod.known(tpl))
    dc = has_delegatecall(body)
    accepted, reason, powers = judge(sels, owner_live=owner_live, upgradeable=upgradeable, decimals=dec, symbol=sym, name=nm,
                                     extra_majors=extra_majors, known_template=tpl_known, delegatecall=dc)
    if nested_too_deep:
        accepted = False; reason = "nested minimal proxy exceeds depth 2"

    sim = None
    if accepted and simulate and hasattr(rpc, "call") and (pool_key is not None or holder is not None or seller is not None):
        sim = simulate_round_trip(
            rpc, t, pool_key=pool_key, quoter=quoter, quote_asset=quote_asset,
            holder=holder, seller=seller, sell_target=sell_target,
            amount_in=amount_in, quote_decimals=quote_decimals, max_tax_bps=max_tax_bps,
        )
        if not sim["ok"]:
            accepted = False
            reason = sim["reason"]

    out = {"ok": accepted, "reason": reason, "powers": powers, "decimals": dec, "symbol": sym, "name": nm, "supply_raw": supply, "impl": impl,
           "owner": owner, "owner_live": owner_live, "upgradeable": upgradeable, "delegatecall": dc, "taxes": bool(sels & TAX_SEL),
           "roles": bool(sels & ROLE_SEL), "admins": bool(sels & ADMIN_SEL),
           "code_len": (len(body) - 2) // 2, "n_selectors": len(sels), "template": tpl}
    if sim is not None:
        out["simulation"] = sim
    return out
