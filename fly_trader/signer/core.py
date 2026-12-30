"""The signer: every swap and token-account close goes through here. The Jupiter swap is built elsewhere; the signer
checks it against policy (policy.py) and keeps its own ledger of what it signed (ledger.py).

What each method will sign:
  sign_swap     a Jupiter (Metis) swap between SOL and one token that the static rules and a simulation accept; buys
                capped per trade, per minute and per day (sells carry a high runaway ceiling so urgent exits are never
                blocked behind buys)
  close_atas    empty token accounts of the trading wallet, rent back to it
"""
from __future__ import annotations

import base64
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from solders.address_lookup_table_account import AddressLookupTable
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import MessageV0, to_bytes_versioned
from solders.pubkey import Pubkey
from solders.transaction import VersionedTransaction

from .. import config
from . import policy
from .ledger import Ledger
from .policy import NATIVE_MINT, TOKEN, TOKEN_2022, PolicyError
from .rpc import Rpc

log = logging.getLogger("fly.signer.core")
LAMPORTS = 1_000_000_000
SIM_MAX_ACCOUNTS = 20                # the RPC caps accounts per simulation (30, or fewer: it has said 27)
_IO = ThreadPoolExecutor(max_workers=12, thread_name_prefix="signer-io")   # concurrent swaps' reads, side by side


def _require_int(val, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool):
        raise PolicyError(f"{name} must be an integer")
    return val


@dataclass
class SignerConfig:
    max_buy_lamports: int = int(1.0 * LAMPORTS)
    daily_buy_lamports: int = int(10 * LAMPORTS)
    swaps_per_min: int = 6
    max_priority_lamports: int = 5_000_000
    min_value_ratio: float = 0.6
    allowed_t22_mints: tuple[str, ...] = ()
    max_transfer_fee_bps: int = policy.MAX_TOKEN2022_TRANSFER_FEE_BPS
    max_slippage_bps: int = field(default_factory=lambda: config.SIGNER_MAX_SLIPPAGE_BPS)
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, env=os.environ) -> "SignerConfig":
        f = lambda k, d: float(env.get(k) or d)                                    # noqa: E731
        t22 = tuple(x.strip() for x in (env.get("SIGNER_ALLOWED_T22_MINTS") or "").split(",") if x.strip())
        return cls(max_buy_lamports=int(f("SIGNER_MAX_BUY_SOL", 1.0) * LAMPORTS),   # a safety bound, not sizing
                   daily_buy_lamports=int(f("SIGNER_DAILY_BUY_SOL", 10) * LAMPORTS), swaps_per_min=int(f("SIGNER_SWAPS_PER_MIN", 6)),
                   max_priority_lamports=int(f("SIGNER_MAX_PRIORITY_SOL", 0.005) * LAMPORTS), min_value_ratio=f("SIGNER_MIN_VALUE_RATIO", 0.6),
                   allowed_t22_mints=t22,
                   max_transfer_fee_bps=int(env.get("SIGNER_MAX_TRANSFER_FEE_BPS") or policy.MAX_TOKEN2022_TRANSFER_FEE_BPS),
                   max_slippage_bps=int(env.get("SIGNER_MAX_SLIPPAGE_BPS") or config.SIGNER_MAX_SLIPPAGE_BPS))


def _b64(tx: VersionedTransaction) -> str:
    return base64.b64encode(bytes(tx)).decode()


def _is_owned_token_account(acc: dict | None, owner: Pubkey) -> bool:
    if not acc or acc["owner"] not in (TOKEN, TOKEN_2022):
        return False
    data = acc["data"]
    if len(data) < policy.TOKEN_ACCOUNT_SIZE:
        return False
    if acc["owner"] == TOKEN_2022 and len(data) > policy.TOKEN_ACCOUNT_SIZE and data[policy.TOKEN_ACCOUNT_SIZE] != policy.T22_ACCOUNT_TYPE_ACCOUNT:
        return False
    return policy.token_owner(data) == owner


class Signer:
    def __init__(self, trading: Keypair, rpc: Rpc, cfg: SignerConfig, ledger: Ledger | None = None):
        self.trading, self.rpc, self.cfg = trading, rpc, cfg
        self.ledger = ledger or Ledger()

    # ------------------------------------------------------------------ helpers
    def _built(self, payer: Keypair, ixs: list[Instruction], signers: list[Keypair]) -> dict:
        bh, lvbh = self.rpc.blockhash()
        msg = MessageV0.try_compile(payer.pubkey(), ixs, [], Hash.from_string(bh))
        tx = VersionedTransaction(msg, signers)
        return {"tx": _b64(tx), "signature": str(tx.signatures[0]), "last_valid_block_height": lvbh, "blockhash": bh}

    def _resolve_alt(self, table: Pubkey, rpc=None) -> list[Pubkey]:
        acc = (rpc or self.rpc).account(table)
        if acc is None:
            raise PolicyError(f"lookup table {table} not found")
        return list(AddressLookupTable.deserialize(acc["data"]).addresses)

    def _snapshot(self, accounts: list[dict | None], addrs: list[Pubkey]) -> policy.Snapshot:
        """The trading wallet's lamports and the token accounts among ``addrs`` that are its own (their authority)."""
        me = self.trading.pubkey()
        tokens = {}
        for a, acc in zip(addrs[1:], accounts[1:]):
            if _is_owned_token_account(acc, me):
                data = acc["data"]
                tokens[a] = (policy.token_mint(data), policy.token_amount(data), acc["lamports"])
        return policy.Snapshot(lamports=accounts[0]["lamports"] if accounts[0] else 0, tokens=tokens)

    # ------------------------------------------------------------------ methods
    def pubkeys(self) -> dict:
        return {"trading": str(self.trading.pubkey())}

    def sign_swap(self, tx: str, in_mint: str, out_mint: str, in_amount: int, min_out: int) -> dict:
        in_amount = _require_int(in_amount, "in_amount")
        min_out = _require_int(min_out, "min_out")
        if in_amount <= 0 or min_out <= 0:
            raise PolicyError("an order needs a positive amount and a positive minimum out")
        me = self.trading.pubkey()
        in_m, out_m = Pubkey.from_string(in_mint), Pubkey.from_string(out_mint)
        buy = in_m == NATIVE_MINT
        if buy and in_amount > self.cfg.max_buy_lamports:
            raise PolicyError(f"buy of {in_amount} lamports is above the per-trade cap {self.cfg.max_buy_lamports}")
        effective_max_slip = min(int(self.cfg.max_slippage_bps), policy.MAX_JUPITER_SLIPPAGE_BPS)
        # Atomically reserve rate + daily cap BEFORE simulation to eliminate multi-process TOCTOU.
        res_id = self.ledger.reserve(
            "buy" if buy else "sell",
            in_amount if buy else 0,
            self.cfg.swaps_per_min,
            self.cfg.daily_buy_lamports,
            in_mint=in_mint,
            out_mint=out_mint,
            in_amount=in_amount,
        )
        finalized = False
        f_prices = None
        try:
            vt = VersionedTransaction.from_bytes(base64.b64decode(tx))
            look_keys = list(dict.fromkeys(lk.account_key for lk in getattr(vt.message, "address_table_lookups", ())))
            tok = out_m if buy else in_m
            f_prices = _IO.submit(self.rpc.usd_prices, [str(tok), str(NATIVE_MINT)])
            use_pinning = callable(getattr(self.rpc, "candidate_urls", None)) and callable(getattr(self.rpc, "view", None))
            cands = self.rpc.candidate_urls() if use_pinning else [None]
            url_idx = 0
            while True:
                cur_url = cands[url_idx]
                active_rpc = self.rpc.view(cur_url) if use_pinning else self.rpc
                try:
                    mint_acc = active_rpc.accounts([in_m, out_m])
                    if len(mint_acc) != 2:
                        raise PolicyError("RPC getMultipleAccounts returned unexpected mint count", code="in_flight")
                    if buy and mint_acc[1] is None:
                        raise PolicyError(f"output mint {out_m} not found")
                    if buy:
                        policy.check_mint_safety(
                            out_m, mint_acc[1]["owner"], mint_acc[1]["data"],
                            allowed_mints=self.cfg.allowed_t22_mints,
                            max_transfer_fee_bps=self.cfg.max_transfer_fee_bps,
                            max_slippage_bps=effective_max_slip,
                        )
                    progs = {m: (a["owner"] if a else TOKEN) for m, a in zip((in_m, out_m), mint_acc)}
                    alt_map = {t: self._resolve_alt(t, active_rpc) for t in look_keys}
                    chk = policy.check_swap_static(
                        vt, me, lambda table, _m=alt_map: _m[table], self.cfg.max_priority_lamports,
                        in_mint=in_m, out_mint=out_m, in_amount=in_amount,
                        in_program=progs[in_m], out_program=progs[out_m],
                        max_slippage_bps=effective_max_slip,
                    )
                    # Inspect ALL writable accounts directly inside the slot-pinned getMultipleAccounts read
                    # (no unpinned getTokenAccountsByOwner index calls), classifying owned token accounts on
                    # both buys and sells plus nonexistent vault candidates on buys.
                    base_addrs: list[Pubkey] = [me]
                    for a in ([policy.ata(me, m, progs[m]) for m in (in_m, out_m)]
                              + chk.opens
                              + chk.closes
                              + ([out_m] if buy else [])):
                        if a not in base_addrs:
                            base_addrs.append(a)
                    seen_pre = set(base_addrs)
                    extra_writable: list[Pubkey] = []
                    for a in chk.writable:
                        if a not in seen_pre:
                            seen_pre.add(a)
                            extra_writable.append(a)
                    all_pre_addrs = base_addrs + extra_writable

                    has_slot_api = (
                        callable(getattr(active_rpc, "accounts_with_slots", None))
                        and callable(getattr(active_rpc, "simulate_with_slot", None))
                    )
                    max_slot_attempts = 2 if has_slot_api else 1
                    for slot_attempt in range(max_slot_attempts):
                        if has_slot_api:
                            all_pre_accs, pre_slots = active_rpc.accounts_with_slots(all_pre_addrs)
                        else:
                            all_pre_accs = active_rpc.accounts(all_pre_addrs)
                            pre_slots = []
                        if len(all_pre_accs) != len(all_pre_addrs):
                            raise PolicyError("RPC getMultipleAccounts returned unexpected account count", code="in_flight")
                        pre_by_addr = dict(zip(all_pre_addrs, all_pre_accs))
                        sim_addrs: list[Pubkey] = list(base_addrs)
                        for a in extra_writable:
                            acc = pre_by_addr[a]
                            if _is_owned_token_account(acc, me):
                                sim_addrs.append(a)
                            elif buy and not (acc and acc["lamports"]):
                                sim_addrs.append(a)
                        sim_pre_accs = [pre_by_addr[a] for a in sim_addrs]
                        if len(sim_addrs) <= SIM_MAX_ACCOUNTS:
                            if has_slot_api:
                                sim_val, sim_slot = active_rpc.simulate_with_slot(tx, sim_addrs)
                                sim_results = [sim_val]
                                sim_slots = [sim_slot] if sim_slot is not None else []
                            else:
                                sim_results = [active_rpc.simulate(tx, sim_addrs)]
                                sim_slots = []
                        else:
                            log.warning("sign_swap requires %d simulated accounts (>%d); chunking simulation",
                                        len(sim_addrs), SIM_MAX_ACCOUNTS)
                            if has_slot_api:
                                f_sims = [_IO.submit(active_rpc.simulate_with_slot, tx, sim_addrs[i:i + SIM_MAX_ACCOUNTS])
                                          for i in range(0, len(sim_addrs), SIM_MAX_ACCOUNTS)]
                                pairs = [f.result() for f in f_sims]
                                sim_results = [v for v, _ in pairs]
                                sim_slots = [s for _, s in pairs if s is not None]
                            else:
                                f_sims = [_IO.submit(active_rpc.simulate, tx, sim_addrs[i:i + SIM_MAX_ACCOUNTS])
                                          for i in range(0, len(sim_addrs), SIM_MAX_ACCOUNTS)]
                                sim_results = [f.result() for f in f_sims]
                                sim_slots = []
                        if has_slot_api and pre_slots and sim_slots and min(sim_slots) < max(pre_slots):
                            if slot_attempt + 1 < max_slot_attempts:
                                log.warning("sign_swap slot regression (pre=%s, sim=%s); retrying pre+sim", pre_slots, sim_slots)
                                continue
                            raise PolicyError(
                                f"RPC simulation slot {min(sim_slots)} regressed behind pre-state slot {max(pre_slots)}",
                                code="in_flight",
                            )
                        break
                    if use_pinning and cur_url is not None:
                        self.rpc.mark_healthy(cur_url)
                    break
                except Exception as e:
                    if use_pinning and cur_url is not None and getattr(e, "failover", False) and url_idx + 1 < len(cands):
                        if getattr(e, "cooldown", True):
                            self.rpc.mark_unhealthy(cur_url)
                        url_idx += 1
                        continue
                    raise
            assert chk is not None
            pre = self._snapshot(sim_pre_accs, sim_addrs)
            post_accs: list[dict | None] = []
            for sim in sim_results:
                if sim.get("err") is not None:
                    raise PolicyError(f"the swap fails in simulation: {sim['err']} {(sim.get('logs') or [])[-3:]}", code="in_flight")
                post_accs += [None if a is None else {"lamports": a["lamports"], "owner": Pubkey.from_string(a["owner"]), "data": base64.b64decode(a["data"][0])}
                              for a in (sim.get("accounts") or ())]
            if len(post_accs) != len(sim_addrs):
                raise PolicyError("RPC simulateTransaction returned unexpected account count", code="in_flight")
            post = self._snapshot(post_accs, sim_addrs)
            post_by_addr = dict(zip(sim_addrs, post_accs))
            vault_rent = 0 if not buy else policy.rent_opened_for_others(sim_pre_accs, post_accs, (NATIVE_MINT, in_m, out_m))
            slack = (policy.BASE_FEE_LAMPORTS * vt.message.header.num_required_signatures
                     + chk.priority_lamports + 10_000 + vault_rent)
            post_out_mint = (post_by_addr.get(out_m) or mint_acc[1]) if buy else None
            eff = policy.check_swap_effects(
                pre, post, in_mint=in_m, out_mint=out_m, in_amount=in_amount, min_out=min_out, slack_lamports=slack,
                quoted_out=chk.quoted_out, ix_slippage_bps=chk.slippage_bps, max_slippage_bps=effective_max_slip,
                uses_token_ledger=chk.uses_token_ledger, out_mint_account=post_out_mint,
                allowed_t22_mints=self.cfg.allowed_t22_mints, max_transfer_fee_bps=self.cfg.max_transfer_fee_bps,
            )
            charged = max(in_amount, -eff["sol"]) if buy else None
            self.ledger.confirm_reservation(res_id, charged, self.cfg.daily_buy_lamports)
            tok_acc = mint_acc[1] if buy else mint_acc[0]
            if tok_acc is None or len(tok_acc["data"]) <= 44:
                raise PolicyError(f"token mint account {tok} missing or malformed")
            try:
                prices = f_prices.result()
            except Exception as e:
                log.error("swap value check failed: usd_prices error: %s", type(e).__name__)
                raise PolicyError(f"price check unavailable ({type(e).__name__})", code="in_flight") from None
            if prices.get(str(tok)) is None and tok not in policy.ESTABLISHED_MINTS:
                log.warning("usd_prices missing price for non-established mint %s; enforcing cap & simulation bounds", tok)
            ratio = policy.check_value(
                "buy" if buy else "sell", eff["sol"], abs(eff["token"]), tok_acc["data"][44],
                prices.get(str(tok)), prices.get(str(NATIVE_MINT)), self.cfg.min_value_ratio,
                require_sol=True, require_token=(tok in policy.ESTABLISHED_MINTS),
                max_buy_lamports=self.cfg.max_buy_lamports, in_lamports=(in_amount if buy else None),
            )
            sigs = list(vt.signatures)
            if len(sigs) != vt.message.header.num_required_signatures or not (0 <= chk.signer_index < len(sigs)):
                raise PolicyError("transaction signature slot count mismatch")
            sigs[chk.signer_index] = self.trading.sign_message(to_bytes_versioned(vt.message))
            signed = VersionedTransaction.populate(vt.message, sigs)
            sig = str(sigs[chk.signer_index])
            self.ledger.finalize(res_id, sig, sol_spent=-eff["sol"])
            finalized = True
            return {"tx": _b64(signed), "signature": sig, "simulated": eff, "value_ratio": ratio, "vault_rent": vault_rent}
        except BaseException:
            if f_prices is not None and not f_prices.done():
                f_prices.cancel()
            if not finalized:
                try:
                    self.ledger.abort(res_id)
                except Exception as abort_err:
                    log.error("failed to abort ledger reservation %s: %s", res_id, type(abort_err).__name__)
            raise

    def close_atas(self, accounts: list[str]) -> list[dict]:
        if not isinstance(accounts, list):
            raise PolicyError("accounts must be a list")
        me = self.trading.pubkey()
        keys = list(dict.fromkeys(Pubkey.from_string(a) for a in accounts))
        if not keys:
            return []
        ixs = []
        for k, acc in zip(keys, self.rpc.accounts(keys)):
            if not acc or acc["owner"] not in (TOKEN, TOKEN_2022) or len(acc["data"]) < 72:
                continue
            if Pubkey.from_bytes(acc["data"][32:64]) != me or policy.token_amount(acc["data"]) != 0:
                raise PolicyError(f"{k} is not an empty token account of the trading wallet")
            ixs.append(Instruction(acc["owner"], bytes([9]), [AccountMeta(k, False, True), AccountMeta(me, False, True), AccountMeta(me, True, False)]))
        return [self._built(self.trading, ixs[i:i + 10], [self.trading]) for i in range(0, len(ixs), 10)]


SERVED = ("pubkeys", "sign_swap", "close_atas")
