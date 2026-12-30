"""Live execution through Jupiter Swap API v2 with balance-verified fills (plan §9).

Per attempt (several mints' swaps in flight at once, one per mint: execution/worker.py):
  assert_signing_allowed() -> pre = snapshot_balances() beside GET /order (taker = bot, excludeRouters=
  jupiterz) and the signing, taken before anything is sent -> assert signatureFeePayer == taker -> orders row (status
  'ordered') -> sign only our signer slot -> POST /execute -> orders row updated -> poll getSignatureStatuses every
  ``CONFIRM_POLL_S`` until confirmed or getBlockHeight() > lastValidBlockHeight (no other timeout) -> post = snapshot
  beside the swap's own transaction, whose deltas are the fill (another swap may land between the two snapshots) ->
  fill iff the input balance decreased AND the output balance increased (a confirmed sell whose token
  balance fell is a fill even when the SOL delta is <= 0: dust proceeds below fees) -> fills row.

Jupiter's execute status is recorded but never trusted alone: 'Failed' with moved balances is a
fill (verified_by='balance_delta_despite_failed'); 'Success' without movement is a fills row with
verified_by='unverified' plus an events row after a getTransaction check. On execute code -1000
(failed to land) or a slippage error with NO balance movement the order is retried with
slippage + step_bps up to max_slippage_bps; each attempt is its own orders row. A buy given its decision's paper
fill price (``ref_price``) is refused before signing when the /order quote's price (amount in / outAmount) is more
than ``MAX_ENTRY_CHASE`` above it: slippage is measured against the fresh quote only, which may already have run.

orders.status words: ordered | order_error | price_ran | quote_degraded | sign_refused | sign_error |
submitted | executed | execute_error | confirming | confirmed | failed_on_chain | expired | unsent.
fills.verified_by: balance_delta |
balance_delta_despite_failed | unverified.   price_sol = |sol delta| / 1e9 / (|token delta| /
10^decimals) — an all-in effective price (transaction fee, priority fee and any ATA rent are inside
the SOL delta; fee_lamports carries the estimate so the ledger must not add it again).
Every write is committed immediately so a crash mid-poll leaves an auditable row for verify-fills.
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

from psycopg.types.json import Jsonb
from solders.signature import Signature
from .. import config
from ..chain.balances import tx_deltas, tx_hop_deposits, tx_mint_deposit, Snapshot, compute_delta, snapshot_balances
from ..chain.cluster_guard import assert_signing_allowed
from ..chain.jupiter_swap import JupiterError, JupiterSwap
from ..chain.rpc import TOKEN_2022_PROGRAM_ID, TOKEN_PROGRAM_ID, HttpSolanaRpc, RpcError, RpcTransportError
from ..chain.signing import n_lookup_programs, static_program_ids, transaction_id
from ..signer import client as signer_client
from ..signer.client import SignerUnavailable
from ..signer.policy import EXCLUDE_ROUTERS, PolicyError
from ..db.apilog import record_event
from ..db.connection import connect, transaction
from ..logging_setup import scrub
from . import ledger

log = logging.getLogger(__name__)

SOL_WALLET_TX_LOCK = 0x534F4C5F5458        # cross-process Postgres advisory lock coordinating Solana wallet swaps, closes & withdrawals
SOL_WALLET_LOCK_WAIT_S = 30.0
_UNSETTLED: dict[str, dict] = {}   # token-account closes sent whose wait ended before they landed or expired (``settle_closes``)
_UNSETTLED_LOCK = threading.Lock()
_IO = ThreadPoolExecutor(max_workers=8, thread_name_prefix="runner-exec-io")   # a swap's reads beside its order, signing and confirmation
_SWAPS = {"active": 0, "started": 0}               # swaps in flight now / ever: whether another swap's balances moved between a swap's snapshots
_SWAPS_LOCK = threading.Lock()

CONFIRM_POLL_S = 0.4          # one slot
BLOCKHASH_VALIDITY_BLOCKS = 150  # fallback horizon when /order carries no lastValidBlockHeight
SEARCH_HISTORY_AFTER_S = 25.0    # switch getSignatureStatuses to searchTransactionHistory=True past this elapsed time
NEAR_EXPIRY_BLOCKS = 10          # also switch to searchTransactionHistory=True when within this many blocks of lvbh
FINALIZED_EXPIRY_BUFFER = 5      # require finalized_height > lvbh + 5 before declaring a tx expired
PROCESSED_MAX_BLOCKS = 64     # bound processed-only polling past lastValidBlockHeight
PROCESSED_MAX_WAIT_S = 180.0  # monotonic ceiling while waiting on a processed signature
SELL_QUOTE_MIN_RATIO = 0.25   # refuse non-forced sell quotes implied below 25% of recent mark price
SELL_QUOTE_EXEMPT_KINDS = frozenset({"liquidation", "operator", "crash", "stop_loss"})
CLOSE_ATA_BATCH = 10
BASE_FEE_LAMPORTS = 5_000       # one signature, no priority fee: what the signer's close transaction pays
SYSTEM_PROGRAM_ID = "11111111111111111111111111111111"
COMPUTE_BUDGET_PROGRAM_ID = "ComputeBudget111111111111111111111111111111"
ASSOCIATED_TOKEN_PROGRAM_ID = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL"
JUPITER_PROGRAM_IDS = ("JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4",)
KNOWN_PROGRAM_IDS = frozenset({SYSTEM_PROGRAM_ID, COMPUTE_BUDGET_PROGRAM_ID, ASSOCIATED_TOKEN_PROGRAM_ID,
                               TOKEN_PROGRAM_ID, TOKEN_2022_PROGRAM_ID, *JUPITER_PROGRAM_IDS})
RETRY_CODES = frozenset({-1000})  # aggregator: failed to land
_SLIPPAGE_RE = re.compile(r"slippage|0x1771|\b6001\b", re.IGNORECASE)  # Jupiter SlippageToleranceExceeded = 6001
_DEFAULT_SIG = str(Signature.default())


class WalletLockBusy(RuntimeError):
    """Raised when ``SOL_WALLET_TX_LOCK`` cannot be acquired within the timeout."""


@contextmanager
def sol_wallet_tx_lock(*, shared: bool = False, timeout_s: float = SOL_WALLET_LOCK_WAIT_S, url: str | None = None):
    """Cross-process Postgres advisory lock on ``SOL_WALLET_TX_LOCK``.
    Swaps acquire it shared (allowing concurrent swaps of distinct mints in the same runner), while withdrawals and
    ATA closes acquire it exclusively so a withdrawal never overlaps a swap's broadcast/settle window across processes."""
    conn = connect(url, autocommit=True)
    acquired = False
    try_fn = "pg_try_advisory_lock_shared" if shared else "pg_try_advisory_lock"
    unlock_fn = "pg_advisory_unlock_shared" if shared else "pg_advisory_unlock"
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    try:
        while not conn.execute(f"SELECT {try_fn}(%s) AS ok", (SOL_WALLET_TX_LOCK,)).fetchone()["ok"]:
            if time.monotonic() >= deadline:
                raise WalletLockBusy("Solana wallet transaction lock is busy (swap/withdrawal/close in flight)")
            time.sleep(0.05)
        acquired = True
        yield
    finally:
        if acquired:
            try:
                conn.execute(f"SELECT {unlock_fn}(%s)", (SOL_WALLET_TX_LOCK,))
            except Exception:
                log.warning("sol_wallet_tx_lock unlock failed", exc_info=True)
        try:
            conn.close()
        except Exception:
            log.debug("sol_wallet_tx_lock close failed", exc_info=True)


def live_order_xact_key(book: str, mint: str) -> int:
    """Deterministic signed 64-bit key for short ``pg_try_advisory_xact_lock`` guards on live order writes."""
    return int.from_bytes(hashlib.sha256(f"live-order:{book}:{mint}".encode()).digest()[:8], "big", signed=True)


def _accepts_kw(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _get_signature_statuses(rpc, sigs: list[str], *, search_history: bool = False) -> list[dict | None]:
    fn = rpc.get_signature_statuses
    if _accepts_kw(fn, "search_history"):
        res = fn(sigs, search_history=bool(search_history))
    else:
        res = fn(sigs)
    return list(res) if res else [None] * len(sigs)


def _get_block_height(rpc, *, commitment: str | None = None) -> int:
    fn = rpc.get_block_height
    if commitment is not None and _accepts_kw(fn, "commitment"):
        return int(fn(commitment=commitment))
    return int(fn())


def _get_transaction(rpc, sig: str, *, commitment: str | None = None) -> dict | None:
    fn = getattr(rpc, "get_transaction", None)
    if fn is None:
        return None
    if commitment is not None and _accepts_kw(fn, "commitment"):
        return fn(sig, commitment=commitment)
    return fn(sig)


def _extract_tx_signature(tx_b64: str | None, fallback: str | None = None) -> str | None:
    """Compute the deterministic base58 transaction signature directly from the signed transaction's first 64-byte
    signature slot. Falls back to ``fallback`` only when a synthetic test stub passes a non-serialized placeholder."""
    if tx_b64:
        try:
            sig = transaction_id(tx_b64)
            if sig and sig != _DEFAULT_SIG:
                return sig
        except Exception:
            pass
    if fallback and str(fallback) != _DEFAULT_SIG:
        return str(fallback)
    return None


def _verify_expired(rpc, signature: str, lvbh: int) -> tuple[str, dict | None]:
    """Verify a transaction has truly expired before declaring ``'expired'``:
    1. Query ``get_block_height(commitment='finalized')`` and require ``finalized_height > lvbh + 5``.
    2. Run a final ``get_signature_statuses([signature], search_history=True)`` check.
    3. Run a final ``get_transaction(signature, commitment='finalized')`` check.
    Returns ``('confirmed'|'failed_on_chain'|'expired'|'pending'|'processed', status_dict)``."""
    finalized_height = _get_block_height(rpc, commitment="finalized")
    if finalized_height <= int(lvbh) + FINALIZED_EXPIRY_BUFFER:
        return "pending", None
    if _accepts_kw(rpc.get_signature_statuses, "search_history"):
        st_final = _get_signature_statuses(rpc, [signature], search_history=True)[0]
        if st_final:
            if st_final.get("err") is not None:
                return "failed_on_chain", st_final
            if st_final.get("confirmationStatus") in ("confirmed", "finalized"):
                return "confirmed", st_final
            return "processed", st_final
    tx = _get_transaction(rpc, signature, commitment="finalized")
    if tx is not None:
        meta = tx.get("meta") or {}
        if meta.get("err") is not None:
            return "failed_on_chain", {"err": meta.get("err"), "slot": tx.get("slot"), "confirmationStatus": "finalized"}
        return "confirmed", {"err": None, "slot": tx.get("slot"), "confirmationStatus": "finalized"}
    return "expired", None


@dataclass
class FillResult:
    ok: bool
    order_id: int | None
    fill_id: int | None
    signature: str | None
    status: str | None
    code: int | None
    error: str | None
    token_delta: int
    lamports_delta: int               # the trade's SOL: the wallet's change less what went into (or came back from) the mint's token account
    price_sol: float | None
    attempts: int
    deposit_lamports: int = 0         # SOL the swap put into the mint's token account (its rent, a first buy) or took back out (< 0)
    hops: dict = field(default_factory=dict)   # {mint: lamports} it put into the token accounts a multi-hop route opened for its intermediate tokens
    fee_lamports: int | None = None   # estimated tx/priority fee inside ``lamports_delta`` (informational; ledger must not subtract again)
    pending_fill: dict | None = None  # deferred fill row payload when caller passed conn=None for atomic booking
    policy_code: str | None = None    # PolicyError.code ('policy' | 'cap' | 'in_flight') when status == 'sign_refused'


def _pause_entries_separate(kind: str, detail: dict, reason: str) -> None:
    """Pause Solana live entries on a separate short-lived DB transaction so rollbacks never drop the pause."""
    try:
        from ..agent import rails
        with transaction() as c2:
            rails.pause_entries(c2, reason, circuit_id=rails.SOLANA_CIRCUIT)
            c2.execute("INSERT INTO circuit_events (kind, detail) VALUES (%s, %s)", (kind, Jsonb(detail)))
    except Exception:
        log.exception("could not pause entries after %s", kind)


def _int_or_none(v) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, float):
        if not math.isfinite(v) or not v.is_integer():
            return None
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def await_confirmation(rpc, signature: str | None, last_valid_block_height: int | None, until=None) -> tuple[str, dict | None]:
    """Poll until the signature is confirmed/finalized, fails on chain, expires past finalized
    ``last_valid_block_height + 5`` (verified with ``searchTransactionHistory=True`` + finalized ``getTransaction``),
    or hits the bounded ``processed`` ceiling (``block_height > lvbh + 64`` or ``180 s`` monotonic,
    returning ``'unknown'`` so callers pause entries and reconcile).
    Switches to ``searchTransactionHistory=True`` once elapsed > 25 s or ``status is None`` near block-height expiry."""
    if not signature:
        return "unsent", None
    if last_valid_block_height is None:
        last_valid_block_height = _get_block_height(rpc) + BLOCKHASH_VALIDITY_BLOCKS
    lvbh = int(last_valid_block_height)
    started = time.monotonic()
    use_history = False
    while True:
        elapsed = time.monotonic() - started
        if elapsed >= SEARCH_HISTORY_AFTER_S:
            use_history = True
        st = _get_signature_statuses(rpc, [signature], search_history=use_history)[0]
        if st:
            if st.get("err") is not None:
                return "failed_on_chain", st
            if st.get("confirmationStatus") in ("confirmed", "finalized"):
                return "confirmed", st
            if time.monotonic() - started >= PROCESSED_MAX_WAIT_S or _get_block_height(rpc) > lvbh + PROCESSED_MAX_BLOCKS:
                return "unknown", st
        else:
            cur_height = _get_block_height(rpc)
            if cur_height >= lvbh - NEAR_EXPIRY_BLOCKS and not use_history:
                use_history = True
                if _accepts_kw(rpc.get_signature_statuses, "search_history"):
                    st_h = _get_signature_statuses(rpc, [signature], search_history=True)[0]
                    if st_h:
                        if st_h.get("err") is not None:
                            return "failed_on_chain", st_h
                        if st_h.get("confirmationStatus") in ("confirmed", "finalized"):
                            return "confirmed", st_h
                        if time.monotonic() - started >= PROCESSED_MAX_WAIT_S or cur_height > lvbh + PROCESSED_MAX_BLOCKS:
                            return "unknown", st_h
                        st = st_h
            if st is None and cur_height > lvbh:
                v_status, v_st = _verify_expired(rpc, signature, lvbh)
                if v_status in ("confirmed", "failed_on_chain", "expired"):
                    return v_status, v_st
                use_history = True
        if until is None:
            time.sleep(CONFIRM_POLL_S)
            continue
        for _ in range(10):
            if until():
                return "pending", st
            time.sleep(CONFIRM_POLL_S / 10)


class LiveBroker:
    """Swaps through Jupiter; ``signer`` (fly_trader/signer) checks and signs each transaction."""

    def __init__(self, rpc=None, jup=None, signer=None):
        self._rpc = rpc
        self._jup = jup
        self._signer = signer
        self._pubkey: str | None = None
        self._labels: dict[str, str] | None = None

    @property
    def rpc(self):
        if self._rpc is None:
            self._rpc = HttpSolanaRpc()
        return self._rpc

    @property
    def jup(self):
        if self._jup is None:
            self._jup = JupiterSwap()
        return self._jup

    @property
    def signer(self):
        if self._signer is None:
            self._signer = signer_client.get()
        return self._signer

    @property
    def pubkey(self) -> str:
        if self._pubkey is None:
            self._pubkey = self.signer.call("pubkeys")["trading"]
        return self._pubkey

    @property
    def labels(self) -> dict[str, str]:
        if self._labels is None:
            try:
                self._labels = dict(self.jup.program_id_to_label())
            except Exception as e:
                log.warning("program-id-to-label unavailable: %s", type(e).__name__)
                self._labels = {}
        return self._labels

    # ---- public ----
    def swap(self, conn=None, *, decision_id: int | None, book: str, side: str, mint: str, amount_in: int,
             slippage_bps: int, max_slippage_bps: int, step_bps: int, ref_price: float | None = None,
             decimals: int | None = None, forced_kind: str | None = None) -> FillResult:
        """Buy (lamports in -> ``mint``) or sell (raw token units in -> SOL) with balance verification. ``ref_price``:
        on a buy, the decision's paper fill price (checked against ``MAX_ENTRY_CHASE``); on a sell, the recent mark
        price (checked against ``SELL_QUOTE_MIN_RATIO`` unless ``forced_kind`` is in ``SELL_QUOTE_EXEMPT_KINDS`` or an
        overdue hold exit at ``>= SLIPPAGE_FORCED_BPS``)."""
        assert_signing_allowed()
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        amount_in = int(amount_in)
        if amount_in <= 0:
            raise ValueError("amount_in must be positive")
        if side == "buy":
            input_mint, output_mint = config.WSOL_MINT, mint
        else:
            input_mint, output_mint = mint, config.WSOL_MINT
        slip = int(slippage_bps)
        attempt = 0
        while True:
            attempt += 1
            with _SWAPS_LOCK:
                seen = (_SWAPS["active"], _SWAPS["started"]); _SWAPS["active"] += 1; _SWAPS["started"] += 1
            try:
                result, retryable = self._attempt(
                    conn, decision_id=decision_id, book=book, side=side, mint=mint, input_mint=input_mint,
                    output_mint=output_mint, amount_in=amount_in, slippage_bps=slip, attempt=attempt,
                    ref_price=ref_price, decimals=decimals, seen=seen, forced_kind=forced_kind)
            finally:
                with _SWAPS_LOCK:
                    _SWAPS["active"] -= 1
            result.attempts = attempt
            if result.ok or not retryable or step_bps <= 0 or slip + step_bps > max_slippage_bps:
                if retryable and not result.ok:
                    log.warning("order %s not retried: slippage ladder exhausted at %d bps", result.order_id, slip)
                return result
            slip += int(step_bps)
            log.warning("retrying %s %s after %s (code %s) with slippage %d bps",
                        side, mint, result.status, result.code, slip)

    # ---- one attempt ----
    def _attempt(self, conn, *, decision_id, book, side, mint, input_mint, output_mint, amount_in,
                 slippage_bps, attempt, ref_price=None, decimals=None, seen=(0, 0), forced_kind=None) -> tuple[FillResult, bool]:
        """``seen``: (swaps in flight, swaps started) when this one began (``swap``)."""
        taker = self.pubkey
        request = {"inputMint": input_mint, "outputMint": output_mint, "amount": str(amount_in), "taker": taker,
                   "slippageBps": slippage_bps, "excludeRouters": EXCLUDE_ROUTERS}
        base = dict(decision_id=decision_id, book=book, attempt=attempt, side=side, input_mint=input_mint,
                    output_mint=output_mint, amount_in=amount_in, slippage_bps=slippage_bps, request=request)
        pre_f = None

        def fail(status, error, code=None, order_response=None, order_id=None):
            if pre_f is not None:
                pre_f.cancel()
            if order_id is None:
                order_id = self._insert_order(conn, **base, order_response=order_response, status=status,
                                              error_code=code, error=error)
            else:
                self._update_order(conn, order_id, status=status, error_code=code, error=error)
            log.error("%s %s attempt %d: %s: %s", side, mint, attempt, status, error)
            return FillResult(False, order_id, None, None, status, code, error, 0, 0, None, attempt), False

        # 1. order (validate before kicking off pre-trade balance snapshot so early failures leak zero RPC calls)
        try:
            order = self.jup.order(input_mint, output_mint, amount_in, taker=taker, slippage_bps=slippage_bps, exclude_routers=EXCLUDE_ROUTERS)
        except JupiterError as e:
            return fail("order_error", scrub(str(e)))
        err_code = _int_or_none(order.get("errorCode"))
        tx_b64 = order.get("transaction")
        if err_code is not None or not tx_b64:
            msg = order.get("errorMessage") or order.get("error") or "no transaction in /order response"
            return fail("order_error", scrub(str(msg)), err_code, order)
        if order.get("gasless") is True:
            return fail("order_error", "gasless order refused: taker must pay fee", None, order)
        if "signatureFeePayer" in order and str(order.get("signatureFeePayer") or "") != taker:
            return fail("order_error", f"signatureFeePayer {order.get('signatureFeePayer')!r} != taker", None, order)
        if order.get("taker") is not None and str(order.get("taker")) != taker:
            return fail("order_error", f"taker {order.get('taker')!r} != bot pubkey", None, order)
        if not (0 <= int(slippage_bps) < 10_000):
            return fail("order_error", f"invalid slippage_bps: {slippage_bps!r}", None, order)
        raw_min_out = order.get("otherAmountThreshold")
        min_out = _int_or_none(raw_min_out)
        if min_out is None or min_out <= 0:
            return fail("order_error", f"missing or invalid otherAmountThreshold: {raw_min_out!r}", None, order)
        raw_out_amt = order.get("outAmount")
        out_amt = _int_or_none(raw_out_amt)
        if out_amt is None or out_amt <= 0:
            return fail("order_error", f"missing or invalid outAmount: {raw_out_amt!r}", None, order)
        expected_min_out = max(1, (out_amt * (10_000 - int(slippage_bps))) // 10_000)
        if min_out < expected_min_out:
            return fail("order_error", f"otherAmountThreshold {min_out} < expected {expected_min_out} "
                                       f"(outAmount={out_amt}, slippage_bps={slippage_bps})", None, order)
        if side == "buy" and ref_price is not None:          # the quote and worst-case min_out against the decision's paper fill
            try:
                ref_px = float(ref_price)
            except (TypeError, ValueError):
                return fail("order_error", f"invalid ref_price: {ref_price!r}", None, order)
            if not math.isfinite(ref_px) or ref_px <= 0:
                return fail("order_error", f"invalid ref_price: {ref_price!r}", None, order)
            if decimals is None:
                return fail("order_error", "ref_price provided without token decimals", None, order)
            scale = 10 ** int(decimals)
            px = (amount_in / config.LAMPORTS_PER_SOL) / (out_amt / scale)
            if not math.isfinite(px) or px > ref_px * (1.0 + config.MAX_ENTRY_CHASE):
                return fail("price_ran", f"price ran: quoted {px:.6g} SOL per token, {px / ref_px - 1:+.1%} over the decision's {ref_px:.6g} "
                                         f"(at most +{config.MAX_ENTRY_CHASE:.0%})", None, order)
            worst_px = (amount_in / config.LAMPORTS_PER_SOL) / (min_out / scale)
            if not math.isfinite(worst_px) or worst_px > ref_px * (1.0 + config.MAX_ENTRY_CHASE):
                return fail("price_ran", f"price ran (min_out): worst fill {worst_px:.6g} SOL per token, {worst_px / ref_px - 1:+.1%} over the decision's {ref_px:.6g} "
                                         f"(at most +{config.MAX_ENTRY_CHASE:.0%})", None, order)
        elif side == "sell":
            sell_ref = ref_price
            if sell_ref is None and forced_kind != "dead_bag_sweep":
                sell_ref = self._open_mark_price(book, mint)
            if sell_ref is not None:
                try:
                    mark_px = float(sell_ref)
                except (TypeError, ValueError):
                    return fail("order_error", f"invalid sell ref_price: {sell_ref!r}", None, order)
                if not math.isfinite(mark_px) or mark_px <= 0:
                    return fail("order_error", f"invalid sell ref_price: {sell_ref!r}", None, order)
                sell_dec = decimals if decimals is not None else self._lookup_decimals(conn, mint)
                if sell_dec is None:
                    return fail("order_error", "sell ref_price provided without token decimals", None, order)
                scale = 10 ** int(sell_dec)
                quoted_px = (out_amt / config.LAMPORTS_PER_SOL) / (amount_in / scale)
                if not math.isfinite(quoted_px) or quoted_px <= 0:
                    return fail("quote_degraded", f"sell quote invalid: quoted {quoted_px!r} SOL per token", None, order)
                if quoted_px < mark_px * SELL_QUOTE_MIN_RATIO:
                    overdue_hold = (
                        forced_kind is None
                        and slippage_bps is not None
                        and int(slippage_bps) >= int(config.SLIPPAGE_FORCED_BPS)
                    )
                    if forced_kind in SELL_QUOTE_EXEMPT_KINDS or overdue_hold:
                        log.warning("sell %s %s proceeding despite degraded quote %.6g vs mark %.6g",
                                    mint, forced_kind or "overdue_hold", quoted_px, mark_px)
                    else:
                        return fail("quote_degraded",
                                    f"sell quote degraded: quoted {quoted_px:.6g} SOL per token vs recent mark {mark_px:.6g} "
                                    f"({(quoted_px / mark_px) if mark_px > 0 else 0:.1%} < {SELL_QUOTE_MIN_RATIO:.0%})",
                                    None, order)
        lvbh = _int_or_none(order.get("lastValidBlockHeight"))
        program_ids = static_program_ids(tx_b64)
        unknown = [p for p in program_ids if p not in KNOWN_PROGRAM_IDS and p not in self.labels]
        if unknown:
            log.warning("order references unknown static program ids: %s", unknown)
        n_lookup = n_lookup_programs(tx_b64)
        if n_lookup:
            log.warning("%d instruction(s) use program ids from lookup tables (unresolved in v1)", n_lookup)
        order_id = self._insert_order(
            conn, **base, order_response=order, request_id=order.get("requestId"), router=order.get("router"),
            fee_bps=_int_or_none(order.get("feeBps")), program_ids=program_ids, lvbh=lvbh, status="ordered")

        # Hold cross-process SOL_WALLET_TX_LOCK (shared) across snapshot -> sign -> pre-broadcast persist -> execute -> settle
        # so withdrawals / ATA closes in another process never overlap this swap's balance window.
        try:
            lock_ctx = sol_wallet_tx_lock(shared=True, timeout_s=SOL_WALLET_LOCK_WAIT_S)
            lock_ctx.__enter__()
        except WalletLockBusy as e:
            return fail("unsent", scrub(str(e)), None, order_id=order_id)

        try:
            # Start pre-trade balance snapshot beside signing (after /order validation succeeds)
            pre_f = _IO.submit(snapshot_balances, self.rpc, taker)

            # 2. sign: the signer checks the transaction (programs, roles, a simulation of our balances) and signs our slot
            try:
                signed = self.signer.call("sign_swap", tx=tx_b64, in_mint=input_mint, out_mint=output_mint, in_amount=amount_in,
                                          min_out=min_out)
            except PolicyError as e:
                r = fail("sign_refused", f"{e.code}: {scrub(str(e))}", None, order_id=order_id)
                r[0].policy_code = e.code
                if e.code == "policy":
                    record_event("error", "signer", f"swap refused: {e}", {"order_id": order_id, "side": side, "mint": mint})
                return r[0], e.code == "in_flight"          # a simulation that failed (slippage, stale route): retry with a new order
            except SignerUnavailable as e:
                return fail("sign_error", scrub(str(e)), None, order_id=order_id)
            signed_b64 = signed["tx"]
            tx_sig = _extract_tx_signature(signed_b64, signed.get("signature"))
            if not tx_sig:
                return fail("sign_error", "signed transaction missing deterministic signature", None, order_id=order_id)
            try:
                pre = pre_f.result()                         # taken before anything is sent
            except Exception as e:
                return fail("unsent", f"the balances before could not be read: {type(e).__name__}: {scrub(str(e))}", None, order_id=order_id)

            if lvbh is None:
                try:
                    lvbh = _get_block_height(self.rpc) + BLOCKHASH_VALIDITY_BLOCKS
                except Exception as e:
                    return fail("unsent", f"could not read block height before submit: {type(e).__name__}: {scrub(str(e))}", None, order_id=order_id)

            # 3. persist (signature, last_valid_block_height, status='submitted') BEFORE broadcasting over HTTP
            exec_req = {"requestId": order.get("requestId"), "lastValidBlockHeight": lvbh, "signedTransaction": signed_b64}
            self._persist_submitted_order(order_id, book=book, mint=mint, execute_request=exec_req,
                                          signature=tx_sig, last_valid_block_height=lvbh)

            # Broadcast signed transaction to Jupiter /execute
            ex: dict | None
            try:
                ex = self.jup.execute(signed_b64, order.get("requestId"), lvbh)
            except JupiterError as e:
                ex = None
                code = None
                error = scrub(str(e))
                signature = tx_sig  # the transaction may still have been broadcast: poll it anyway
                self._update_order(conn, order_id, execute_request=exec_req, execute_response=None, signature=signature,
                                   status="execute_error", error_code=None, error=error)
            else:
                code = _int_or_none(ex.get("code"))
                error = ex.get("error")
                signature = ex.get("signature") or tx_sig
                if ex.get("signature") and ex["signature"] != tx_sig:
                    log.warning("execute signature %s differs from our transaction id %s", ex["signature"], tx_sig)
                self._update_order(conn, order_id, execute_request=exec_req, execute_response=ex, signature=signature,
                                   status="executed", error_code=code, error=error, latency_ms=ex.get("_latency_ms"))

            # 4. confirm (or expire), 5. verify: the balances after, beside the swap's own transaction — retried: a transport
            # error here must not leave a landed swap unrecorded. Collect post_f and tx_f independently so a snapshot 429
            # never discards a readable confirmed transaction (whose exact deltas are authoritative).
            chain_status = st = post = tx = None; last_exc = None
            for k in range(4):
                if chain_status is None:
                    try:
                        chain_status, st = await_confirmation(self.rpc, signature, lvbh)
                        # Keep status='confirming' until fills & positions are atomically booked in book_fill() /
                        # ExecutionWorker Step 3 so a crash between confirmation and booking never blinds startup reconcile.
                        self._update_order(conn, order_id, status=("confirming" if chain_status == "confirmed" else chain_status))
                    except Exception as e:                       # RPC transport / RPC errors
                        last_exc = e; log.warning("confirm attempt %d for %s failed: %s", k + 1, signature, scrub(str(e)))
                        if k < 3:
                            time.sleep(2.0 * (k + 1))
                        continue
                if chain_status == "unknown":
                    break
                post_f = _IO.submit(snapshot_balances, self.rpc, taker) if post is None else None
                tx_f = _IO.submit(self._landed, signature) if (chain_status == "confirmed" and tx is None) else None
                if post_f is not None:
                    try:
                        post = post_f.result()
                    except Exception as e:
                        last_exc = e; log.warning("verify snapshot attempt %d for %s failed: %s", k + 1, signature, scrub(str(e)))
                if tx_f is not None:
                    try:
                        tx = tx_f.result()
                    except Exception as e:
                        last_exc = e; log.warning("verify tx attempt %d for %s failed: %s", k + 1, signature, scrub(str(e)))
                with _SWAPS_LOCK:
                    moved = seen[0] > 0 or _SWAPS["started"] - seen[1] > 1
                if post is not None and (chain_status != "confirmed" or tx is not None or not moved):
                    break
                if chain_status == "confirmed" and tx is not None and tx_deltas(tx, str(taker), mint) is not None and k >= 1:
                    break
                if k < 3:
                    time.sleep(2.0 * (k + 1))
        finally:
            lock_ctx.__exit__(None, None, None)
        # another swap, a deposit or a token-account close left unsettled may move the wallet between the
        # two snapshots: the fill is the swap's own transaction's deltas, so SOL landing meanwhile never becomes part of a
        # trade's cost or proceeds; with other swaps in flight the snapshots cannot stand in for an unreadable transaction
        exact = tx_deltas(tx, str(taker), mint) if tx else None
        with _SWAPS_LOCK:
            moved = seen[0] > 0 or _SWAPS["started"] - seen[1] > 1
        use_tx_only = (post is None and chain_status == "confirmed" and exact is not None)
        if chain_status == "unknown" or (post is None and not use_tx_only) or (chain_status == "confirmed" and exact is None and moved):
            why = ("confirmation stayed processed past ceiling" if chain_status == "unknown"
                   else "could not confirm or verify after retries" if post is None
                   else "its transaction could not be read and other swaps moved the wallet meanwhile")
            self._insert_fill_autocommit(order_id, book, signature, None, mint, side, 0, 0, None, None, order.get("platformFee"), "unknown", pre, post or pre)
            record_event("error", "broker_live", f"fill unknown: {why}; entries paused until reconciled (verify-fills)",
                         {"order_id": order_id, "signature": signature, "side": side, "mint": mint, "error": scrub(str(last_exc))[:200]})
            _pause_entries_separate("unknown_fill_pause", {"order_id": order_id, "signature": signature, "mint": mint, "side": side, "why": why},
                                    f"unknown fill for {mint} ({side}): {why}")
            raise RuntimeError(f"confirm/verify failed for {signature}: {why}") from last_exc
        if use_tx_only:
            lam, tok = exact
            log.warning("fill %s: post-trade balance snapshot failed; settling from confirmed tx deltas (%d, %d)",
                        signature[:12], lam, tok)
            post_snap = pre
        else:
            delta = compute_delta(pre, post)
            lam = int(delta["lamports_delta"])
            tok = int(delta["token_deltas"].get(mint, 0))
            if exact is not None and chain_status == "confirmed":
                if exact != (lam, tok):
                    log.warning("fill %s: snapshot deltas (%d, %d) differ from the transaction's (%d, %d); using the transaction",
                                signature[:12], lam, tok, exact[0], exact[1])
                    record_event("warning", "broker_live", "snapshot drift: RPC balance snapshots differed from confirmed tx deltas",
                                 {"order_id": order_id, "signature": signature, "side": side, "mint": mint,
                                  "snapshot_lamports": lam, "snapshot_tokens": tok, "tx_lamports": exact[0], "tx_tokens": exact[1]})
                lam, tok = exact
            post_snap = post
        # the rent a first buy pays to open the mint's token account (~0.0015 SOL) is a deposit the account's close returns,
        # not the trade: the trade's SOL, its price and the position's cost leave it out (it is kept on the position).
        # Read from the confirmed transaction first so a stale RPC snapshot never folds rent into cost_sol or fee_lamports.
        tx_dep = tx_mint_deposit(tx, str(taker), mint) if (exact is not None and chain_status == "confirmed") else None
        if tx_dep is not None:
            dep = int(tx_dep)
        elif post is not None:
            dep = int(post.deposits.get(mint) or 0) - int(pre.deposits.get(mint) or 0)
        else:
            dep = 0
        # nor is the rent of the token accounts a multi-hop route opens for its intermediate tokens (~0.0015 SOL each): they
        # are left empty and the mirror's close returns it (execution/worker.py ``emptied``). Read from the swap's own
        # transaction; from the snapshots only when no other swap could have opened accounts between them
        if exact is not None and chain_status == "confirmed":
            hops = tx_hop_deposits(tx, str(taker), mint) or {}
        elif not moved and post is not None:
            hops = {m: int(post.deposits.get(m) or 0) - int(pre.deposits.get(m) or 0) for m in set(pre.deposits) | set(post.deposits) if m != mint}
            hops = {m: v for m, v in hops.items() if v}
        else:
            hops = {}
        lam += dep + sum(hops.values())
        # a confirmed sell that moved the tokens is a fill even at lam <= 0 (a rugged token's dust proceeds < fees)
        verified = (lam < 0 and tok > 0) if side == "buy" else (tok < 0 and (lam > 0 or chain_status == "confirmed"))
        jup_status = (ex or {}).get("status")
        slot = _int_or_none((ex or {}).get("slot")) or _int_or_none((st or {}).get("slot"))
        if verified:
            verified_by = "balance_delta" if jup_status == "Success" else "balance_delta_despite_failed"
            decimals = self._tx_decimals(tx, str(taker), mint) if use_tx_only else None
            if decimals is None:
                decimals = self._decimals(conn, mint, pre, post_snap)
            sol = abs(lam) if side == "buy" else max(lam, 0)
            price = (sol / config.LAMPORTS_PER_SOL) / (abs(tok) / 10 ** decimals) if decimals is not None else None
            fee = self._fee_lamports(side, lam, amount_in, ex, order)
            fill_payload = dict(order_id=order_id, book=book, signature=signature, slot=slot, mint=mint, side=side,
                                token_delta=tok, sol_delta_lamports=lam, price_sol=price, fee_lamports=fee,
                                platform_fee=order.get("platformFee"), verified_by=verified_by, pre=pre, post=post_snap)
            if conn is not None:
                fill_id = self.book_fill(conn, fill_payload)
                log.info("fill %s: %s %s token_delta=%d lamports_delta=%d price_sol=%s (%s)",
                         fill_id, side, mint, tok, lam, price, verified_by)
                return FillResult(True, order_id, fill_id, signature, chain_status, code, error, tok, lam, price, attempt, dep, hops, fee), False
            log.info("fill pending atomic commit: order=%s %s %s token_delta=%d lamports_delta=%d price_sol=%s (%s)",
                     order_id, side, mint, tok, lam, price, verified_by)
            return FillResult(True, order_id, None, signature, chain_status, code, error, tok, lam, price, attempt, dep, hops, fee, pending_fill=fill_payload), False
        if jup_status == "Success" or chain_status == "confirmed":
            tx_info = tx
            try:
                tx_info = tx_info or self.rpc.get_transaction(signature)
            except Exception as e:
                log.warning("getTransaction failed for %s: %s", signature, type(e).__name__)
            meta = (tx_info or {}).get("meta") or {}
            record_event("warning", "broker_live",
                         "fill unverified: execute reported success but balances did not move as expected",
                         {"order_id": order_id, "signature": signature, "side": side, "mint": mint,
                          "lamports_delta": lam, "token_delta": tok, "chain_status": chain_status,
                          "jupiter_status": jup_status, "tx_found": tx_info is not None,
                          "tx_err": meta.get("err"), "tx_fee": meta.get("fee"), "tx_slot": (tx_info or {}).get("slot")})
            fill_id = self._insert_fill_autocommit(order_id, book, signature, slot, mint, side, tok, lam, None, None,
                                                   order.get("platformFee"), "unverified", pre, post_snap)
            if side == "buy":
                _pause_entries_separate("unverified_buy_pause",
                                        {"order_id": order_id, "signature": signature, "mint": mint, "side": side, "fill_id": fill_id},
                                        f"confirmed buy ended unverified for {mint} (order {order_id})")
            if chain_status == "confirmed":
                self._update_order(conn, order_id, status="confirmed")
            return FillResult(False, order_id, fill_id, signature, chain_status, code, error, tok, lam, None, attempt), False
        retryable = (code in RETRY_CODES) or bool(error and _SLIPPAGE_RE.search(str(error)))
        log.error("%s %s attempt %d not filled: chain=%s jupiter=%s code=%s error=%s lamports_delta=%d token_delta=%d",
                  side, mint, attempt, chain_status, jup_status, code, error, lam, tok)
        return FillResult(False, order_id, None, signature, chain_status, code, error, tok, lam, None, attempt), retryable

    # ---- helpers ----
    def _landed(self, signature: str) -> dict | None:
        """The confirmed swap's transaction; None when unreadable (a node may not serve it the moment it confirms)."""
        for k in range(3):
            try:
                tx = self.rpc.get_transaction(signature)
            except Exception as e:
                tx = None; log.warning("getTransaction for the fill of %s failed: %s", signature[:12], type(e).__name__)
            if tx:
                return tx
            time.sleep(0.3 * (k + 1))
        return None

    @staticmethod
    def _tx_decimals(tx: dict | None, owner: str, mint: str) -> int | None:
        try:
            meta = (tx or {}).get("meta") or {}
            for row in (meta.get("postTokenBalances") or []) + (meta.get("preTokenBalances") or []):
                if row.get("owner") == owner and row.get("mint") == mint:
                    d = (row.get("uiTokenAmount") or {}).get("decimals")
                    if d is not None:
                        return int(d)
        except (TypeError, ValueError, AttributeError):
            pass
        return None

    def _open_mark_price(self, book: str, mint: str) -> float | None:
        try:
            with connect(autocommit=True) as rc:
                row = rc.execute(
                    "SELECT last_mark_price, entry_price FROM positions WHERE book = %s AND mint = %s AND status = 'open' LIMIT 1",
                    (book, mint),
                ).fetchone()
            if not row:
                return None
            for col in ("last_mark_price", "entry_price"):
                v = row.get(col)
                if v is not None:
                    f = float(v)
                    if math.isfinite(f) and f > 0.0:
                        return f
        except Exception:
            log.debug("open mark price lookup failed for %s/%s", book, mint, exc_info=True)
        return None

    def _lookup_decimals(self, conn, mint: str) -> int | None:
        try:
            if conn is not None:
                with conn.transaction():
                    row = conn.execute("SELECT decimals FROM tokens WHERE mint = %s", (mint,)).fetchone()
            else:
                with connect(autocommit=True) as rc:
                    row = rc.execute("SELECT decimals FROM tokens WHERE mint = %s", (mint,)).fetchone()
            if row and row["decimals"] is not None:
                return int(row["decimals"])
        except Exception:
            log.debug("tokens decimals lookup failed for %s", mint, exc_info=True)
        try:
            return self.rpc.get_mint_decimals(mint)
        except Exception:
            return None

    def _decimals(self, conn, mint: str, pre: Snapshot, post: Snapshot) -> int | None:
        d = post.decimals.get(mint, pre.decimals.get(mint))
        if d is not None:
            return int(d)
        return self._lookup_decimals(conn, mint)

    @staticmethod
    def _fee_lamports(side: str, lam: int, amount_in: int, ex: dict | None, order: dict) -> int | None:
        """Buy: lamports beyond the swap input (tx fee + priority fee + ATA rent). Sell: SOL the route
        produced that did not reach the wallet. Approximations from execute amounts, else the order's
        fee fields."""
        ex = ex or {}
        if side == "buy":
            total_in = _int_or_none(ex.get("totalInputAmount")) or amount_in
            return abs(lam) - total_in
        total_out = _int_or_none(ex.get("totalOutputAmount"))
        if total_out is not None:
            return total_out - lam
        sig_fee = _int_or_none(order.get("signatureFeeLamports")) or 0
        prio = _int_or_none(order.get("prioritizationFeeLamports")) or 0
        return sig_fee + prio

    @staticmethod
    def _sanitize_json(obj):
        """Recursively replace non-finite floats (NaN/Inf) with string representations so Postgres jsonb never rejects
        malformed upstream API payloads when logging order_error/execute_response audit rows."""
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else str(obj)
        if isinstance(obj, dict):
            return {k: LiveBroker._sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [LiveBroker._sanitize_json(v) for v in obj]
        if isinstance(obj, tuple):
            return [LiveBroker._sanitize_json(v) for v in obj]
        return obj

    def _safe_jsonb(self, obj):
        return Jsonb(self._sanitize_json(obj)) if obj is not None else None

    def _insert_order(self, conn, *, decision_id, book, attempt, side, input_mint, output_mint, amount_in,
                      slippage_bps, request, order_response=None, request_id=None, router=None, fee_bps=None,
                      program_ids=None, lvbh=None, status, error_code=None, error=None) -> int:
        # Always use a separate short-lived autocommit connection so caller transactions are never committed early.
        with connect(autocommit=True) as oc:
            row = oc.execute(
                "INSERT INTO orders (decision_id, book, attempt, side, input_mint, output_mint, amount_in, slippage_bps, "
                "request, order_response, request_id, router, fee_bps, program_ids, last_valid_block_height, status, "
                "error_code, error) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                (decision_id, book, attempt, side, input_mint, output_mint, amount_in, slippage_bps, self._safe_jsonb(request),
                 self._safe_jsonb(order_response), request_id, router, fee_bps,
                 list(program_ids) if program_ids is not None else None, lvbh, status, error_code, error),
            ).fetchone()
            return int(row["id"])

    def _persist_submitted_order(self, order_id: int, *, book: str, mint: str, execute_request: dict,
                                 signature: str, last_valid_block_height: int) -> None:
        """Durably commit ``(signature, last_valid_block_height, status='submitted')`` BEFORE broadcasting over HTTP,
        guarded by a short ``pg_try_advisory_xact_lock`` for ``(book, mint)``."""
        xkey = live_order_xact_key(book, mint)
        deadline = time.monotonic() + 2.0
        while True:
            with transaction() as oc:
                got = oc.execute("SELECT pg_try_advisory_xact_lock(%s) AS ok", (xkey,)).fetchone()["ok"]
                if got:
                    oc.execute(
                        "UPDATE orders SET execute_request = %s, signature = %s, last_valid_block_height = %s, "
                        "status = 'submitted' WHERE id = %s",
                        (self._safe_jsonb(execute_request), signature, int(last_valid_block_height), order_id),
                    )
                    return
            if time.monotonic() >= deadline:
                raise RuntimeError(f"could not acquire live order xact lock for {book}/{mint} (order {order_id})")
            time.sleep(0.02)

    def _update_order(self, conn, order_id: int, **fields) -> None:
        json_cols = {"execute_request", "execute_response", "order_response"}
        cols, vals = [], []
        for k, v in fields.items():
            cols.append(f"{k} = %s")
            vals.append(self._safe_jsonb(v) if k in json_cols else v)
        with connect(autocommit=True) as oc:
            oc.execute(f"UPDATE orders SET {', '.join(cols)} WHERE id = %s", (*vals, order_id))

    def book_fill(self, conn, payload: dict) -> int:
        """Insert a verified fill row into the caller's transaction WITHOUT committing (atomic with positions/ledger),
        and promote the order from ``'confirming'`` to ``'confirmed'`` inside that same transaction."""
        fill_id = self._insert_fill(
            conn,
            payload["order_id"], payload["book"], payload["signature"], payload["slot"],
            payload["mint"], payload["side"], payload["token_delta"], payload["sol_delta_lamports"],
            payload["price_sol"], payload["fee_lamports"], payload["platform_fee"], payload["verified_by"],
            payload["pre"], payload["post"],
        )
        if payload.get("order_id") is not None:
            conn.execute("UPDATE orders SET status = 'confirmed' WHERE id = %s AND status = 'confirming'", (payload["order_id"],))
        return fill_id

    def _insert_fill_autocommit(self, order_id, book, signature, slot, mint, side, token_delta, sol_delta_lamports,
                                price_sol, fee_lamports, platform_fee, verified_by, pre: Snapshot, post: Snapshot) -> int:
        with connect(autocommit=True) as fc:
            return self._insert_fill(fc, order_id, book, signature, slot, mint, side, token_delta, sol_delta_lamports,
                                     price_sol, fee_lamports, platform_fee, verified_by, pre, post)

    def _insert_fill(self, conn, order_id, book, signature, slot, mint, side, token_delta, sol_delta_lamports,
                     price_sol, fee_lamports, platform_fee, verified_by, pre: Snapshot, post: Snapshot) -> int:
        if price_sol is not None and not math.isfinite(float(price_sol)):
            raise ValueError(f"non-finite fill price_sol: {price_sol!r}")
        row = conn.execute(
            "INSERT INTO fills (order_id, book, signature, slot, mint, side, token_delta, sol_delta_lamports, price_sol, "
            "fee_lamports, platform_fee, verified_by, pre_snapshot, post_snapshot) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (order_id, book, signature, slot, mint, side, token_delta, sol_delta_lamports, price_sol, fee_lamports,
             self._safe_jsonb(platform_fee), verified_by,
             self._safe_jsonb(pre.to_json()), self._safe_jsonb(post.to_json())),
        ).fetchone()
        return int(row["id"])


def swap_smoke(sol: float) -> None:
    """Operator smoke test (plan phase 3.12): SOL -> USDC then USDC -> SOL through the live broker.
    Requires the full live gate (LIVE_ENABLED=1 etc.). Never holds an uncommitted DB transaction across swaps."""
    assert_signing_allowed()
    lamports = int(round(float(sol) * config.LAMPORTS_PER_SOL))
    broker = LiveBroker()
    print(f"swap-smoke: wallet {broker.pubkey}: {sol} SOL -> USDC -> SOL")
    r1 = broker.swap(None, decision_id=None, book="live", side="buy", mint=config.USDC_MINT, amount_in=lamports,
                     slippage_bps=config.SLIPPAGE_ENTRY_BPS, max_slippage_bps=config.MAX_SLIPPAGE_ENTRY_BPS,
                     step_bps=config.SLIPPAGE_STEP_BPS)
    if r1.ok and r1.pending_fill is not None:
        with transaction() as conn:
            r1.fill_id = broker.book_fill(conn, r1.pending_fill)
    print(f"leg 1 (buy USDC): {r1}")
    net = r1.lamports_delta
    if r1.ok and r1.token_delta > 0:
        r2 = broker.swap(None, decision_id=None, book="live", side="sell", mint=config.USDC_MINT,
                         amount_in=r1.token_delta, slippage_bps=config.SLIPPAGE_EXIT_BPS,
                         max_slippage_bps=config.SLIPPAGE_FORCED_BPS, step_bps=config.SLIPPAGE_STEP_BPS)
        if r2.ok and r2.pending_fill is not None:
            with transaction() as conn:
                r2.fill_id = broker.book_fill(conn, r2.pending_fill)
        print(f"leg 2 (sell USDC): {r2}")
        net += r2.lamports_delta
    else:
        print("leg 2 skipped: leg 1 was not a verified fill")
    print(f"net lamports delta: {net} ({net / config.LAMPORTS_PER_SOL:.9f} SOL)")


def _persist_ata_close(sig: str, close: dict, url: str | None = None, *, settling: bool = True, status: str = "pending") -> None:
    with transaction(url) as conn:
        conn.execute(
            "INSERT INTO ata_closes (signature, owner, last_valid_block_height, accounts, status, settling, settling_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, CASE WHEN %s THEN now() ELSE NULL END) "
            "ON CONFLICT (signature) DO UPDATE SET updated_at = now()",
            (sig, close["owner"], int(close["last_valid_block_height"]), Jsonb(close["accounts"]), status, settling, settling),
        )


def _pending_close_accounts(url: str | None = None) -> set[str]:
    with _UNSETTLED_LOCK:
        sent = {a["address"] for c in _UNSETTLED.values() for a in c["accounts"]}
    try:
        with transaction(url) as conn:
            rows = conn.execute("SELECT accounts FROM ata_closes WHERE status IN ('pending', 'submitted')").fetchall()
        for r in rows:
            for a in (r["accounts"] or []):
                if isinstance(a, dict) and a.get("address"):
                    sent.add(a["address"])
    except Exception:
        log.warning("failed reading pending ata_closes rows", exc_info=True)
    return sent


def close_empty_atas(rpc=None, signer=None, url: str | None = None, batch: int = CLOSE_ATA_BATCH, skip_mints: set | None = None,
                     until=None, book_lock=None) -> dict:
    """Close every zero-balance token account owned by the bot (rent back to the wallet) and book what each returned
    (``_book_close``). Persists deterministic ``(signature, last_valid_block_height, status='submitted')`` in ``ata_closes``
    BEFORE broadcasting over HTTP so restarts reconcile them and concurrent callers never double-credit rent. Coordinates
    exclusively with swaps and withdrawals via cross-process ``SOL_WALLET_TX_LOCK``."""
    assert_signing_allowed()
    signer = signer or signer_client.get()
    owner_s = signer.call("pubkeys")["trading"]
    rpc = rpc or HttpSolanaRpc()
    settle_closes(rpc, url=url, book_lock=book_lock)
    skip = set(skip_mints or ())
    sent = _pending_close_accounts(url=url)
    empties = [a for a in rpc.get_token_accounts_by_owner(owner_s)
               if int(a["amount"]) == 0 and a["mint"] not in skip and not a.get("is_native") and a["address"] not in sent]
    result = {"pubkey": owner_s, "candidates": len(empties), "closed": 0, "signatures": [], "failed": [], "pending": [], "credited": 0.0}
    if not empties:
        return result
    for i in range(0, len(empties), batch):
        if until is not None and until():
            break
        chunk = empties[i:i + batch]
        accounts = [a["address"] for a in chunk]
        try:
            lock_ctx = sol_wallet_tx_lock(shared=False, timeout_s=min(5.0, SOL_WALLET_LOCK_WAIT_S), url=url)
            lock_ctx.__enter__()
        except WalletLockBusy as e:
            result["failed"].append({"accounts": accounts, "error": scrub(str(e))})
            break
        try:
            if until is not None and until():
                break
            try:
                built = signer.call("close_atas", accounts=accounts)
            except (PolicyError, SignerUnavailable) as e:
                result["failed"].append({"accounts": accounts, "error": str(e)})
                record_event("error", "close_empty_atas", "the signer refused", {"accounts": accounts, "error": str(e)})
                continue
            if not built:
                continue
            if until is not None and until():
                break
            close = {"owner": owner_s, "last_valid_block_height": int(built[0]["last_valid_block_height"]),
                     "accounts": [{"address": a["address"], "mint": a["mint"], "lamports": int(a.get("lamports") or 0)} for a in chunk]}
            pre_sig = _extract_tx_signature(built[0].get("tx"), built[0].get("signature"))
            persisted = False
            if pre_sig is not None:
                # Commit (signature, last_valid_block_height, status='submitted') BEFORE broadcasting over HTTP.
                # Only fall back to in-memory _UNSETTLED if persisting the DB row itself fails.
                try:
                    _persist_ata_close(pre_sig, close, url=url, status="submitted")
                    persisted = True
                except Exception:
                    log.warning("close_empty_atas: failed persisting ata_closes for %s; falling back to _UNSETTLED",
                                pre_sig[:12], exc_info=True)
                    with _UNSETTLED_LOCK:
                        _UNSETTLED[pre_sig] = close
            try:
                sent_sig = rpc.send_transaction(built[0]["tx"])
            except RpcError as e:
                err = f"{type(e).__name__}: {scrub(str(e))}"
                if pre_sig is not None:
                    if persisted:
                        with transaction(url) as c:
                            c.execute("UPDATE ata_closes SET status = 'rejected', settling = false, settling_at = NULL, "
                                      "error = %s, updated_at = now() WHERE signature = %s", (err[:300], pre_sig))
                    with _UNSETTLED_LOCK:
                        _UNSETTLED.pop(pre_sig, None)
                result["failed"].append({"accounts": accounts, "error": err})
                record_event("error", "close_empty_atas", "close transaction rejected", {"accounts": accounts, "error": err})
                continue
            except Exception as e:
                err = f"{type(e).__name__}: {scrub(str(e))}"
                if pre_sig is not None:
                    # Transport error: tx may have been broadcast; keep persisted 'submitted' row for settle_closes
                    if persisted:
                        _release_close_claim(pre_sig, url=url)
                    result["pending"].append(pre_sig)
                    log.warning("close_empty_atas: send transport error for %s (%s); kept submitted in ata_closes", pre_sig[:12], err)
                    break
                result["failed"].append({"accounts": accounts, "error": err})
                record_event("error", "close_empty_atas", "close transaction rejected", {"accounts": accounts, "error": err})
                continue
            sig = pre_sig or sent_sig
            if pre_sig is None:
                try:
                    _persist_ata_close(sig, close, url=url, status="submitted")
                    persisted = True
                except Exception:
                    log.warning("close_empty_atas: failed persisting ata_closes for %s; falling back to _UNSETTLED",
                                str(sig)[:12], exc_info=True)
                    with _UNSETTLED_LOCK:
                        _UNSETTLED[sig] = close
            elif sent_sig and sent_sig != pre_sig:
                log.warning("close_empty_atas: sendTransaction returned %s != precomputed %s", sent_sig, pre_sig)
            try:
                status, st = await_confirmation(rpc, sig, close["last_valid_block_height"], until=until)
            except Exception as e:
                if persisted:
                    _release_close_claim(sig, url=url)
                result["pending"].append(sig)
                log.warning("close_empty_atas: await_confirmation failed for %s (%s: %s); released claim for settle_closes",
                            str(sig)[:12], type(e).__name__, scrub(str(e)))
                break
            if status in ("pending", "unknown"):
                if persisted:
                    _release_close_claim(sig, url=url)
                result["pending"].append(sig)
                log.info("close_empty_atas: %s status=%s; persisted in ata_closes for later settlement", sig, status)
                break
        finally:
            lock_ctx.__exit__(None, None, None)
        try:
            n, credited = _book_close(rpc, sig, close, status, st, url=url, book_lock=book_lock, from_db=persisted)
        except Exception:
            if persisted:
                _release_close_claim(sig, url=url)
            raise
        if not persisted:
            with _UNSETTLED_LOCK:
                _UNSETTLED.pop(sig, None)
        result["closed"] += n; result["credited"] += credited
        if status == "confirmed":
            result["signatures"].append(sig)
        else:
            result["failed"].append({"accounts": accounts, "signature": sig, "status": status})
    log.info("close_empty_atas: closed %d of %d (%d tx), %+.9f SOL booked", result["closed"], len(empties), len(result["signatures"]), result["credited"])
    return result


def unsettled_closes(url: str | None = None) -> bool:
    with _UNSETTLED_LOCK:
        if _UNSETTLED:
            return True
    try:
        with transaction(url) as conn:
            return conn.execute("SELECT 1 FROM ata_closes WHERE status IN ('pending', 'submitted') LIMIT 1").fetchone() is not None
    except Exception:
        log.warning("failed checking unsettled ata_closes; assuming unsettled", exc_info=True)
        return True


def _claim_pending_closes(url: str | None = None) -> list[tuple[str, dict, bool]]:
    """Atomically claim pending/submitted ``ata_closes`` rows via ``FOR UPDATE SKIP LOCKED`` plus any memory-only entries."""
    claimed: list[tuple[str, dict, bool]] = []
    seen: set[str] = set()
    try:
        with transaction(url) as conn:
            rows = conn.execute(
                """UPDATE ata_closes SET settling = true, settling_at = now(), updated_at = now()
                   WHERE signature IN (
                       SELECT signature FROM ata_closes
                       WHERE status IN ('pending', 'submitted') AND (NOT settling OR settling_at < now() - interval '5 minutes')
                       FOR UPDATE SKIP LOCKED
                   )
                   RETURNING signature, owner, last_valid_block_height, accounts""",
            ).fetchall()
        for r in rows:
            sig = r["signature"]
            seen.add(sig)
            claimed.append((sig, {
                "owner": r["owner"],
                "last_valid_block_height": int(r["last_valid_block_height"]),
                "accounts": list(r["accounts"] or []),
            }, True))
    except Exception:
        log.warning("failed claiming pending ata_closes rows", exc_info=True)
    with _UNSETTLED_LOCK:
        for sig, close in list(_UNSETTLED.items()):
            if sig not in seen:
                claimed.append((sig, close, False))
    return claimed


def _release_close_claim(sig: str, url: str | None = None) -> None:
    try:
        with transaction(url) as conn:
            conn.execute("UPDATE ata_closes SET settling = false, settling_at = NULL, updated_at = now() "
                         "WHERE signature = %s AND status IN ('pending', 'submitted')", (sig,))
    except Exception:
        log.warning("failed releasing ata_closes claim for %s", sig[:12], exc_info=True)


def settle_closes(rpc, conn=None, url: str | None = None, book_lock=None) -> int:
    """Book every unsettled close that has since landed and forget those verified expired past finalized
    ``last_valid_block_height + 5``; returns how many are left. Always queries ``searchTransactionHistory=True``
    and claims DB rows atomically via ``FOR UPDATE SKIP LOCKED``."""
    for sig, close, from_db in _claim_pending_closes(url=url):
        try:
            st = _get_signature_statuses(rpc, [sig], search_history=True)[0]
            if st and st.get("err") is not None:
                status = "failed_on_chain"
            elif st and st.get("confirmationStatus") in ("confirmed", "finalized"):
                status = "confirmed"
            elif not st:
                v_status, v_st = _verify_expired(rpc, sig, int(close["last_valid_block_height"]))
                if v_status in ("confirmed", "failed_on_chain", "expired"):
                    status, st = v_status, v_st
                else:
                    if from_db:
                        _release_close_claim(sig, url=url)
                    continue
            else:
                if from_db:
                    _release_close_claim(sig, url=url)
                continue
            _book_close(rpc, sig, close, status, st, conn=conn, url=url, book_lock=book_lock, from_db=from_db)
        except Exception:
            if from_db:
                _release_close_claim(sig, url=url)
            raise
        with _UNSETTLED_LOCK:
            _UNSETTLED.pop(sig, None)
    with _UNSETTLED_LOCK:
        mem_sigs = set(_UNSETTLED)
    try:
        with transaction(url) as c:
            db_sigs = {r["signature"] for r in c.execute("SELECT signature FROM ata_closes WHERE status IN ('pending', 'submitted')").fetchall()}
    except Exception:
        log.warning("failed counting remaining pending ata_closes rows", exc_info=True)
        db_sigs = set()
    return len(mem_sigs | db_sigs)


def _refunds(tx: dict | None, close: dict, status: str) -> tuple[dict[str, int], int]:
    """({account: lamports it returned, less its share of the fee}, the fee) of a close transaction that landed: an account
    it closed had its lamports before and none after. Read from the transaction, else (unreadable) from the listing the
    close was built from with the base fee of its one signature."""
    accts = {a["address"]: a["lamports"] for a in close["accounts"]}
    try:
        keys = [k.get("pubkey") if isinstance(k, dict) else str(k) for k in tx["transaction"]["message"]["accountKeys"]]
        meta = tx["meta"]; pre, post = meta["preBalances"], meta["postBalances"]
        gone = {k: int(pre[i]) for i, k in enumerate(keys) if k in accts and int(post[i]) == 0 and int(pre[i]) > 0}
        fee = int(meta.get("fee") or 0)
    except (KeyError, TypeError, ValueError, IndexError):
        gone, fee = (dict(accts) if status == "confirmed" else {}), BASE_FEE_LAMPORTS
    n = len(gone)
    return {k: v - fee // n - (fee % n if i == 0 else 0) for i, (k, v) in enumerate(gone.items())} if n else {}, fee


def _book_close(rpc, sig: str, close: dict, status: str, st: dict | None, conn=None, url: str | None = None,
                book_lock=None, from_db: bool = False) -> tuple[int, float]:
    """Record a close transaction's outcome (wallet_events 'ata_closed') and book what landed onto the live book: each
    closed account's rent less its share of the fee (ledger.book_account_close), or only the fee when it failed. Returns
    (accounts closed, SOL booked)."""
    refunds, fee = {}, 0
    if status in ("confirmed", "failed_on_chain"):            # landed: the rent (or only the fee) moved
        try:
            tx = rpc.get_transaction(sig)
        except Exception as e:
            tx = None; log.warning("getTransaction of close %s failed: %s", sig[:12], type(e).__name__)
        refunds, fee = _refunds(tx, close, status)
    ctx = book_lock if book_lock is not None else nullcontext()
    with ctx:
        if conn is None:
            with transaction(url) as c:
                return _book_guarded(c, sig, close, status, st, refunds, fee, from_db=from_db)
        return _book_guarded(conn, sig, close, status, st, refunds, fee, from_db=from_db)


def _book_guarded(conn, sig: str, close: dict, status: str, st: dict | None, refunds: dict[str, int], fee: int,
                  *, from_db: bool = False) -> tuple[int, float]:
    row = conn.execute(
        "SELECT status FROM ata_closes WHERE signature = %s FOR UPDATE",
        (sig,),
    ).fetchone()
    if row is not None and row["status"] not in ("pending", "submitted"):
        return 0, 0.0
    res = _book(conn, sig, close, status, st, refunds, fee)
    if row is not None or from_db:
        conn.execute(
            "UPDATE ata_closes SET status = %s, settling = false, settling_at = NULL, slot = %s, updated_at = now() "
            "WHERE signature = %s",
            (status, int((st or {}).get("slot") or 0), sig),
        )
    return res


def _book(conn, sig: str, close: dict, status: str, st: dict | None, refunds: dict[str, int], fee: int) -> tuple[int, float]:
    mint_of = {a["address"]: a["mint"] for a in close["accounts"]}
    booked, credited = {}, 0.0
    for addr, lam in refunds.items():
        sol, pid = ledger.book_account_close(conn, "live", mint_of[addr], lam)
        credited += sol; booked[addr] = {"lamports": lam, "position": pid}
    if status == "failed_on_chain" and fee and close["accounts"]:      # nothing closed, the fee paid: the latest sale's
        sol, pid = ledger.book_account_close(conn, "live", close["accounts"][0]["mint"], -fee, closed=False)
        credited += sol; booked["fee"] = {"lamports": -fee, "position": pid}
    conn.execute("INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('ata_closed', %s, %s)",
                 (close["owner"], Jsonb({"accounts": [a["address"] for a in close["accounts"]], "mints": sorted(set(mint_of.values())), "signature": sig,
                                         "status": status, "slot": int((st or {}).get("slot") or 0), "fee": fee, "booked": booked})))
    return len(refunds), credited
