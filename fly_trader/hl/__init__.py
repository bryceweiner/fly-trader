"""Hyperliquid Perpetuals v2.0 Execution Contract package (single unified portfolio, zero legacy 3-track split).

Modules:
  - ``schema``     Idempotent Postgres DDL (WAL order intents, trials, models, positions, equity, markouts, drift, reconcile)
  - ``signing``    Canonical MessagePack + EIP-712 phantomAgent signer (pure coincurve + keccak256), deterministic 128-bit cloid
  - ``venue``      Dynamic /info metadata/fee/OI/depth sync, 5-sig-fig + szDecimals quantizer, QuotaTracker, WS latency probe
  - ``ws_feed``    Async HL + multi-CEX WebSocket multiplexer with monotonic seq checks, stale-quote gating & REST rebuild
  - ``recorder``   Daily Parquet WS archive + 180d+ multi-asset Hyperliquid funding & 1m OHLCV historical backfill
  - ``features``   Dollar-volume bars, multi-level OFI, frac-diff (ADF), Epps alignment, Kalman/PCA residuals, macro clock
  - ``validation`` Trial registry (N_eff), purged/embargoed CPCV, PBO, PSR/DSR, SPA/RW/MCS, Newey-West, stationary bootstrap, replay
  - ``alpha``      Mid-freq stat-arb (PCA), funding/basis dispersion, jump exhaustion + Ridge/LW combo & triple-barrier meta-label
  - ``edge``       Corrected E[V_make] vs E[V_take] net-edge gate, userFees cliffs, quota throttle, stress/macro gates
  - ``risk``       Independent risk veto: Ledoit-Wolf + tail-stress Kelly, CVaR99, beta/liq caps, Almgren-Chriss, Avellaneda-Stoikov
  - ``router``     Postgres WAL + idempotent cloid router (shadow_hl_v2 & default-deny live_hl_v2), orphan-leg SLA, watchdog
  - ``monitor``    Immutable markouts (+1s..+1h), Implementation Shortfall, CUSUM/Page-Hinkley, e-value, 3-tier kill switch
  - ``reconciler`` Independent exchange position/equity/orphan-order reconciler
  - ``engine``     Isolated supervised worker (`hl_engine`) tying Stages 0-6 together
"""
from __future__ import annotations

HL_VERSION = "hl-v2.3"
SHADOW_BOOK = "shadow_hl_v2"
INTRADAY_SHADOW_BOOK = "shadow_hl_intraday"
FLY_SHADOW_BOOK = "shadow_hl_fly"
LIVE_BOOK = "live_hl_v2"
HL_BOOKS: dict[str, str] = {
    SHADOW_BOOK: "Shadow-live · Swing 4h",
    INTRADAY_SHADOW_BOOK: "Shadow-live · Rules Go/No-Go",
    FLY_SHADOW_BOOK: "Shadow-live · HL Fly (Sweet/Bitter)",
    LIVE_BOOK: "Live · v2",
}
LEGACY_BOOKS: tuple[str, ...] = ("paper_perp_dir", "paper_perp_carry", "paper_perp_mm")
DATA_VERSION = "hl-v2-8"
GATE_FINGERPRINT = "hl-adapt-full3s-kelly-cpcv-spa-rw-2x"
