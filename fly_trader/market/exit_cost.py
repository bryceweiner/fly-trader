"""Trading costs of a swap, as actually charged (measured 2026-09-15).

- Pool fee. PumpSwap pools created by a pump.fun graduation charge a fee that steps down with the token's market cap
  in SOL (``PUMP_FEE_TIERS``): measured from 157,059 archive trades (June–September 2026, ``poolFeeRate`` against
  ``marketCapQuote``); the table reproduces the charged rate exactly on 99.7 % of them and is never more than one tier
  off. Market cap = price × the token's supply (1 billion for pump.fun tokens, 2 billion in mayhem mode). The live
  stream reports the charged rate itself, which is used when given (``pool_fee``) and at least ``PUMP_FEE_FLOOR``: the
  stream's 0.0005 (0.4 % of its minutes, 2026-10-17: single minutes of pools charging their tier in every minute
  around them, any trader, side or size; no tier of the schedule) is no rate a swap of ours is charged, so the tier is.
  A token with unknown market cap is charged the highest tier.
- Jupiter Ultra platform fee: 10 bps on every PumpSwap route (``feeBps`` of ``/order`` quotes with our key, from a
  58 SOL to a 169,000 SOL market cap; no age dependence).
- Network: the 5,000-lamport signature fee per transaction (Ultra quoted no priority or rent fees).
- Price impact. Constant-product pools (PumpSwap, Raydium v4/CPMM, Meteora DAMM): v / (v + R_q), v the traded value
  and R_q the pool's quote reserve. Meteora DLMM: LAMBDA_IMPACT_DLMM · v / TVL, TVL ≈ 2·R_q.
"""
from __future__ import annotations

import math

import numpy as np

from .. import config

PUMP_SUPPLY = 1e9
PUMP_FEE_TIERS = ((420, 0.0125), (1470, 0.012), (2461, 0.0115), (3440, 0.011), (4430, 0.0105), (9832, 0.01), (14744, 0.0095), (19649, 0.009),
                  (24519, 0.0085), (29616, 0.008), (34892, 0.0075), (39306, 0.007), (44800, 0.0065), (49054, 0.006), (54174, 0.0055), (58935, 0.0053),
                  (63864, 0.005), (69943, 0.0048), (73798, 0.0045), (78617, 0.0043), (83514, 0.004), (88407, 0.0038), (93311, 0.0035), (98178, 0.0033))
PUMP_FEE_FLOOR = 0.003                       # market cap above the last tier
JUPITER_FEE_BPS = 10
TX_FEE_LAMPORTS = 5000
_UPPER = np.array([u for u, _ in PUMP_FEE_TIERS], dtype=float)
_FEE = np.array([f for _, f in PUMP_FEE_TIERS] + [PUMP_FEE_FLOOR])


def pool_fee_rate(mcap_sol):
    """The pump.fun pool fee per swap for a token of this market cap (SOL); scalar or array."""
    if mcap_sol is None:
        return float(_FEE[0])
    m = np.asarray(mcap_sol, dtype=float)
    out = np.where(np.isfinite(m), _FEE[np.searchsorted(_UPPER, np.nan_to_num(m, nan=0.0), side="right")], _FEE[0])
    return float(out) if out.ndim == 0 else out


PONS_LABEL = "Pons v4"          # a graduated Pons launch on Robinhood Chain (fly_trader/markets.RH): amounts in ETH
# the paper books' label for a Pons coin quoted in another asset than ETH (USDG, a stock token): bought ETH→base→coin and
# sold back the same way, so one more pool's fee (RH_HOP_FEE) and a multi-hop route's gas (RH_TX_FEE_MULTIHOP_ETH) per side.
# Features and labels never use it: their cost model stays the one Pons swap.
PONS_MULTIHOP_LABEL = "Pons v4 via base"
MONTRA_LABEL = "Montra v4"      # a graduated Montra launch or plain v4 pool on Elysium (fly_trader/markets.ELY): amounts in HYPE
MONTRA_MULTIHOP_LABEL = "Montra v4 via base"


def is_pons(program_label: str | None) -> bool:
    return program_label in (PONS_LABEL, PONS_MULTIHOP_LABEL)


def is_montra(program_label: str | None) -> bool:
    return program_label in (MONTRA_LABEL, MONTRA_MULTIHOP_LABEL)


def is_evm_v4(program_label: str | None) -> bool:
    return is_pons(program_label) or is_montra(program_label)


def cost_label(program_label: str | None, quote_class: str | None) -> str | None:
    """The label a swap of a coin quoted in ``quote_class`` is priced under: non-native quotes swap through their base."""
    if is_pons(program_label) and quote_class not in (None, "eth"):
        return PONS_MULTIHOP_LABEL
    if is_montra(program_label) and quote_class not in (None, "hype"):
        return MONTRA_MULTIHOP_LABEL
    return program_label


def impact_fraction(value_sol: float, res_quote_sol: float | None, program_label: str | None = None) -> float:
    try:
        v = float(value_sol)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(v):
        return 1.0
    if v <= 0.0:
        return 0.0
    if res_quote_sol is None:
        return 1.0  # unknown liquidity: assume the position cannot be exited
    try:
        r = float(res_quote_sol)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(r) or r <= 0.0:
        return 1.0  # unknown or non-finite liquidity: fail closed, never return NaN
    if program_label and any(lbl.lower() in program_label.lower() for lbl in ("dlmm",)):
        imp = config.LAMBDA_IMPACT_DLMM * v / (2.0 * r)
        return 1.0 if not math.isfinite(imp) else min(1.0, max(0.0, imp))
    imp = v / (v + r)
    return 1.0 if not math.isfinite(imp) else min(1.0, max(0.0, imp))


def _ely_hop_fee(quote_class: str | None) -> float:
    if quote_class in (None, "hype"):
        return 0.0
    if quote_class == "stable":
        return float(config.ELY_HOP_FEE_STABLE)
    if quote_class == "montra":
        return float(config.ELY_HOP_FEE_MONTRA)
    return float(config.ELY_HOP_FEE)


def finite_pos(val) -> float | None:
    """Return ``float(val)`` iff finite and strictly positive, else None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0.0 else None


def fee_fraction(value_sol: float, mcap_sol: float | None, pool_fee: float | None = None, program_label: str | None = None,
                 *, market=None, quote_class: str | None = None) -> float:
    """Fees of one swap of ``value_sol`` as a fraction of it: pool/hook fee + aggregator/hop fee + network gas."""
    if isinstance(value_sol, bool):
        return 1.0
    try:
        v = float(value_sol)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(v):
        return 1.0
    if v <= 0.0:
        return 0.0
    if program_label is None and market is not None:
        program_label = getattr(market, "program_label", None)
    pf_pos = finite_pos(pool_fee)
    if is_montra(program_label) or (market is not None and getattr(market, "chain", None) == "ely"):
        hf = pf_pos if pf_pos is not None else config.ELY_HOOK_FEE
        if program_label == MONTRA_MULTIHOP_LABEL or (quote_class not in (None, "hype")):
            hop = float(config.ELY_HOP_FEE) if quote_class in (None, "hype") else _ely_hop_fee(quote_class)
            return hf + hop + config.ELY_TX_FEE_MULTIHOP_HYPE / v
        return hf + config.ELY_TX_FEE_HYPE / v
    if is_pons(program_label) or (market is not None and getattr(market, "chain", None) == "rh"):
        hf = pf_pos if pf_pos is not None else config.RH_HOOK_FEE
        if program_label == PONS_MULTIHOP_LABEL or (quote_class not in (None, "eth")):
            return hf + config.RH_HOP_FEE + config.RH_TX_FEE_MULTIHOP_ETH / v
        return hf + config.RH_TX_FEE_ETH / v
    pf = pf_pos if pf_pos is not None and pf_pos >= PUMP_FEE_FLOOR else pool_fee_rate(mcap_sol)
    return pf + JUPITER_FEE_BPS / 1e4 + TX_FEE_LAMPORTS / config.LAMPORTS_PER_SOL / v


def exit_cost_fraction(value_sol: float, res_quote_sol: float | None, mcap_sol: float | None, program_label: str | None = None,
                       pool_fee: float | None = None, *, market=None, quote_class: str | None = None) -> float:
    """Everything a swap of ``value_sol`` loses, as a fraction of it: fees plus price impact."""
    try:
        v = float(value_sol)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(v):
        return 1.0
    if v <= 0.0:
        return 0.0
    label = program_label if program_label is not None else getattr(market, "program_label", None)
    total = fee_fraction(v, mcap_sol, pool_fee, label, market=market, quote_class=quote_class) + impact_fraction(v, res_quote_sol, label)
    return 1.0 if not math.isfinite(total) else min(1.0, max(0.0, total))


def label_size(res_quote_sol, market=None) -> float:
    """The size every label is priced at (``cost_at_size``'s default) and so the largest position any edge was measured
    at: the market's label size (``LABEL_SIZE_SOL``; RH ``RH_LABEL_SIZE_ETH``), or ``MAX_POOL_SHARE`` of a shallower pool.
    Unknown liquidity: the label size."""
    ls = float(config.LABEL_SIZE_SOL) if market is None else market.label_size()
    r = finite_pos(res_quote_sol)
    return ls if r is None else float(min(ls, config.MAX_POOL_SHARE * r))


def cost_at_size(ec_0p1, res_quote_sol, size_sol: float | None = None, market=None, multihop=False, hop_fee=None):
    """``exit_cost_0p1`` (priced for a fixed 0.1 SOL-equiv in market/features.py) repriced for the size the book actually
    trades, as a fraction of one side. Supports Solana (``market=None``), Robinhood Chain (``markets.RH``), and Elysium
    (``markets.ELY``, with per-quote-class ``hop_fee``)."""
    raw_ec = np.asarray(ec_0p1, dtype=float)
    saturated = (~np.isfinite(raw_ec)) | (raw_ec >= 1.0)
    ec = np.clip(np.where(np.isfinite(raw_ec), raw_ec, 1.0), 0.0, 1.0)
    r = np.asarray(res_quote_sol, dtype=float)
    ok = np.isfinite(r) & (r > 0)
    chain = market.chain if market is not None else "sol"
    evm = chain != "sol"
    want = np.asarray(size_sol if size_sol is not None else (market.label_size() if evm else config.LABEL_SIZE_SOL), dtype=float)
    want_ok = np.isfinite(want) & (want > 0)
    safe_r = np.where(ok, r, 0.0)
    sz = np.maximum(np.minimum(np.where(want_ok, want, 1e-9), config.MAX_POOL_SHARE * safe_r), 1e-9)
    if chain == "ely":
        tx, tx_mh, def_hop = config.ELY_TX_FEE_HYPE, config.ELY_TX_FEE_MULTIHOP_HYPE, config.ELY_HOP_FEE
    elif chain == "rh":
        tx, tx_mh, def_hop = config.RH_TX_FEE_ETH, config.RH_TX_FEE_MULTIHOP_ETH, config.RH_HOP_FEE
    else:
        tx, tx_mh, def_hop = TX_FEE_LAMPORTS / config.LAMPORTS_PER_SOL, 0.0, 0.0
    ref = 0.1 * market.k() if evm else 0.1
    fees01 = np.clip(ec - np.where(ok, ref / (ref + safe_r), 1.0), 0.0, 1.0)
    fees = np.clip(fees01 - tx / ref + tx / sz, 0.0, 1.0)
    extra_bad = np.zeros((), dtype=bool)
    if evm:
        mh = np.asarray(multihop, dtype=bool)
        if mh.any():
            hf = np.asarray(hop_fee, dtype=float) if hop_fee is not None else np.asarray(def_hop, dtype=float)
            extra_bad = mh & (~np.isfinite(hf) | (hf < 0))
            safe_hf = np.where(np.isfinite(hf), hf, 1.0)
            extra = safe_hf + (tx_mh - tx) / sz
            fees = np.clip(fees + np.where(mh, extra, 0.0), 0.0, 1.0)
    cand = np.clip(fees + np.where(ok, sz / (sz + safe_r), 1.0), 0.0, 1.0)
    out = np.where(ok & want_ok & ~saturated & ~extra_bad & np.isfinite(cand), cand, 1.0)
    return float(out) if np.ndim(ec_0p1) == 0 and np.ndim(out) == 0 else out
