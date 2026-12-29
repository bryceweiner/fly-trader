"""Typed configuration from the environment (.env is loaded once, never overriding real env vars).

Every knob lives here. Secret values are never printed; ``summary()`` returns the non-secret
configuration for persistence in ``runs.config``. All time handling is UTC.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)

SECRET_ENV_NAMES = ("HELIUS_API_KEY", "JUPITER_API_KEY", "BOT_PRIVATE_KEY", "KALSHI_API_KEY_ID", "KALSHI_PRIVATE_KEY_PATH",
                    "RELAY_SECRET", "TELEGRAM_BOT_TOKEN", "SIGNER_RPC_URL",
                    "SIGNER_RPC_FALLBACK_URLS", "SOLANA_RPC_FALLBACK_URLS",
                    "SOLANA_CHECK_RPC_URL", "SOLANA_RPC_URL", "SOLANA_WSS_URL", "SOLANA_TX_RPC_URL",
                    "HEALTHCHECK_URL", "RH_BOT_PRIVATE_KEY", "RH_RPC_URL", "RH_RPC_URL_LOGS", "RH_RPC_URL_TX",
                    "RH_RPC_URL_BLOCKS", "ENVIO_API_TOKEN", "QUICKNODE_API_KEY",
                    "QUICKNODE_RH_API_KEY", "QUICKNODE_RH_API_URL", "STREAM_RELAY_TOKEN", "ALCHEMY_API_KEY",
                    "ELY_BOT_PRIVATE_KEY", "ELY_RPC_URL", "ELY_RPC_URL_LOGS", "ELY_RPC_URL_TX", "ELY_RPC_URL_BLOCKS",
                    "RH_SPOT_BOT_PRIVATE_KEY",
                    "HL_PRIVATE_KEY", "HL_SPOT_PRIVATE_KEY", "HYPERLIQUID_PRIVATE_KEY", "DATABASE_URL")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def env_str(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip()


def env_int(name: str, default: int, *, min_val: int | None = None, max_val: int | None = None) -> int:
    v = env_str(name)
    val = int(v) if v is not None else default
    if min_val is not None and val < min_val:
        raise ValueError(f"{name}={val} < min {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name}={val} > max {max_val}")
    return val


def env_float(name: str, default: float, *, min_val: float | None = None, max_val: float | None = None) -> float:
    import math
    v = env_str(name)
    val = float(v) if v is not None else default
    if not math.isfinite(val):
        raise ValueError(f"{name}={val!r} must be finite")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name}={val} < min {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name}={val} > max {max_val}")
    return val


def env_bool(name: str, default: bool = False) -> bool:
    v = env_str(name)
    if v is None:
        return default
    return v.lower() in ("1", "true", "yes", "on")


def env_list(name: str, default: list[str]) -> list[str]:
    v = env_str(name)
    if v is None:
        return list(default)
    return [x.strip() for x in v.split(",") if x.strip()]

# ---- secrets (names only ever appear in logs) ----
HELIUS_API_KEY = env_str("HELIUS_API_KEY")
JUPITER_API_KEY = env_str("JUPITER_API_KEY")

# ---- paths ----
DATA_DIR = (REPO_ROOT / env_str("DATA_DIR", "data")).resolve()
LOG_DIR = (REPO_ROOT / env_str("LOG_DIR", "logs")).resolve()
BRAIN_DIR = DATA_DIR / "brain"
PG_ARCHIVE_DIR = DATA_DIR / "pg_archive"

# ---- database ----
DATABASE_URL = env_str("DATABASE_URL", "postgresql:///fly_trader")

# ---- chain / execution (live on by default whenever a wallet is configured and funded; set 0 or Stop on Safety page to turn off) ----
SOLANA_CLUSTER = env_str("SOLANA_CLUSTER", "mainnet-beta")
LIVE_ENABLED = env_bool("LIVE_ENABLED", True)
CAPITAL_SOL = env_float("CAPITAL_SOL", 5.0)
MAX_POSITION_SOL = env_float("MAX_POSITION_SOL", 0.1)
GAS_RESERVE_SOL = env_float("GAS_RESERVE_SOL", 0.30)
# position sizing (agent/sizing.py): a fraction of the growth-optimal (Kelly) bet measured per score band in the backtest
KELLY_FRACTION = env_float("KELLY_FRACTION", 0.25)                 # quarter Kelly: the band estimates are noisy
# Robinhood Chain's own fraction (agent/sizing.py; its paper books and the live_rh wallet), KELLY_FRACTION unless set. On
# 2026-11-18 (data/scratch/bear_20261118) RH earned about 4x Solana's return on capital and its real fills cost ~2.7 %
# a side almost regardless of size at today's 0.05-0.3 % pool shares: twice the stake added ~0.1-0.3 pts a trade.
RH_KELLY_FRACTION = env_float("RH_KELLY_FRACTION", KELLY_FRACTION)   # markets.RH.kelly_fraction()
ELY_KELLY_FRACTION = env_float("ELY_KELLY_FRACTION", KELLY_FRACTION) # markets.ELY.kelly_fraction()
MAX_POSITION_FRACTION = env_float("MAX_POSITION_FRACTION", 0.10)   # of the deployable bankroll (wealth minus the gas reserve)
# Per-chain position cap overrides (markets.MarketSpec.max_position_fraction); 0 uses MAX_POSITION_FRACTION.
# Solana defaults to 5% (0% drag across May-Oct #640 OOS; cuts Oct-Dec live drawdown 57% and bounds #1507 Kelly 0.81 & repick_add);
# Robinhood Chain, Elysium and Kalshi stay at MAX_POSITION_FRACTION (10%).
SOL_MAX_POSITION_FRACTION = env_float("SOL_MAX_POSITION_FRACTION", 0.05)
RH_MAX_POSITION_FRACTION = env_float("RH_MAX_POSITION_FRACTION", 0.0)
ELY_MAX_POSITION_FRACTION = env_float("ELY_MAX_POSITION_FRACTION", 0.0)
MAX_POOL_SHARE = env_float("MAX_POOL_SHARE", 0.02)                 # of the pool's quote reserve (bounds price impact)
CREATOR_HEAVY_CAP_FRACTION = env_float("CREATOR_HEAVY_CAP_FRACTION", 0.02)   # of the bankroll, most a buy of a creator-heavy coin stakes, 0.1 SOL of 5 (train/selector.CREATOR_HEAVY_SHARE): they rug often
# The training label charges what an exit really costs at the size the book takes. market/features.py prices
# exit_cost_0p1 for a fixed 0.1 SOL, but impact = value/(value + reserves) grows with size. Labels are priced at
# min(LABEL_SIZE_SOL, MAX_POOL_SHARE of the pool) -- the "label size" -- and no position is ever bigger (agent/sizing.py):
# every edge the models show was measured at that size. A fixed reference, never a share of the bankroll: derived from
# CAPITAL_SOL it made the labels, and the sizes, grow with the bankroll, and in the 2026-09-26 replay a 500 SOL book
# sized past it lost 426 SOL over 60 days where one capped at it made the same +13 SOL as a 5 or 50 SOL book.
LABEL_SIZE_SOL = env_float("LABEL_SIZE_SOL", 0.5)
MIN_POSITION_SOL = env_float("MIN_POSITION_SOL", 0.02)             # smaller sizes are skipped
KILL_SWITCH_DRAWDOWN = env_float("KILL_SWITCH_DRAWDOWN", 0.30, min_val=0.01, max_val=0.99)
KILL_SWITCH_LIQUIDATE = env_bool("KILL_SWITCH_LIQUIDATE", False)   # a tripped kill switch also sells every open live position (agent/fly_live.py)
CIRCUIT_THRESHOLD = env_int("CIRCUIT_THRESHOLD", 3)
# a tripped memecoin breaker (circuits 1 and 3, agent/rails.py) blocks live entries this long after its last failure; then
# entries may try again: a success re-arms it, a failure re-trips it (paper never stops, so a hand reset left the books apart)
CIRCUIT_COOLDOWN_S = env_float("CIRCUIT_COOLDOWN_S", 900.0)
# a live buy executes 10–20 s after its decision at a fresh quote: refused when that quote's all-in price is more than this
# above the decision's paper fill price (2026-10: one RH buy paid +7.3 % over it, its slippage measured on the fresh quote only)
MAX_ENTRY_CHASE = env_float("MAX_ENTRY_CHASE", 0.03)
ENTRY_RETRY_MIN = env_float("ENTRY_RETRY_MIN", 2.0)               # a failed live entry is retried this many minutes after its decision while paper holds it
ENTRY_MAX_LAG_S = env_float("ENTRY_MAX_LAG_S", 90.0)              # no entries (paper and live) on a minute that ended longer ago: the price moved on
# Take-profit (agent/paper_trading.take_profit_x): a buy of a coin trading at least TAKE_PROFIT_DIP below its high since
# graduation is sold once a minute closes at TAKE_PROFIT_X times its entry price -- paper and live alike, on the chains in
# TAKE_PROFIT_CHAINS -- and its token is not bought again before its hold would have ended. On #640's out-of-sample books
# (2026-10-28, data/scratch/correctness_20261028/exit_study.py, exit_check.py) it made 10 / 31 / 34 % more than holding
# on Solana in the selection, evaluation and holdout periods, and 23 / 9 % more on RH (evaluation, holdout).
TAKE_PROFIT_X = env_float("TAKE_PROFIT_X", 2.0)                    # 0: no take-profit on new buys
TAKE_PROFIT_DIP = env_float("TAKE_PROFIT_DIP", 0.5)
TAKE_PROFIT_CHAINS = env_list("TAKE_PROFIT_CHAINS", ["sol", "rh", "ely"])       # read through markets.RULES 'take_profit', as every chain-scoped rule
# Re-pick add (agent/paper_trading.plan_minute): a held position whose coin the book picks again at least REPICK_ADD_MIN_S
# after its entry, at or below (1 - REPICK_ADD_DIP) x its entry price, is bought once more (one add per position, the
# pick's own sizing, the position's total under the bankroll and label-size caps) and then held REPICK_ADD's hold from the
# add -- paper and live alike, on the chains in REPICK_ADD_CHAINS. On the real logged re-picks of 10-17..11-18 and of the
# archived 09-20..10-16 books (data/scratch/bear_20261118 s2_repick, v1_repick): +5..+10 %/trade on Solana in every book,
# +10..+12 % on RH; a dip without the model's re-pick did less on Solana in 4 of 5 books.
REPICK_ADD_DIP = env_float("REPICK_ADD_DIP", 0.10)                 # 0: no adds
REPICK_ADD_MIN_S = env_float("REPICK_ADD_MIN_S", 300.0)
REPICK_ADD_CHAINS = env_list("REPICK_ADD_CHAINS", ["sol", "rh", "ely"])         # read through markets.RULES 'repick_add'
# A coin a book sold in a crash exit (agent/crash_exit.py) is not bought again by it for this many minutes. Since the crash
# exit went live (2026-11-07) the wallet's rebuys within 60 minutes of one lost -0.586 SOL on 29 buys, 4 winners, the same
# in every Solana book (data/scratch/bear_20261118 v2_crash). 0: rebuys at once, as before.
CRASH_REBUY_COOLDOWN_MIN = env_float("CRASH_REBUY_COOLDOWN_MIN", 60.0)
# Memecoin entry strategies switched off without a retrain (train/strategies.decide_all), a comma list: a bare name is off
# on both chains, "chain:name" on that chain only (chains sol, rh), e.g. "breakout,rh:ev". Its rows are not bought by
# the selector book, the fly's gate or the wallet, and are recorded "<name> off by setting"; a row another strategy
# still on would trade, it trades. The models, the fly's scores, the holdout and the record of what the model itself
# would trade (fly_scored.teacher_allow: the match calibration's budget, the quiet-bar trigger) stay as fitted. Names are
# those of train/strategies.REGISTRY; an entry that names none is ignored with a warning. Empty: every strategy on.
STRATEGIES_OFF = env_str("STRATEGIES_OFF", "")
# Per-chain rolling training lookback in days (0 = use full corpus). Solana PumpSwap is strongly non-stationary:
# 120-day rolling regime beat full-corpus 232d on capitulation (PF 1.43 sel / 1.35 eval / 1.94 blind holdout vs 1.21 eval).
SOL_TRAIN_DAYS = env_int("SOL_TRAIN_DAYS", 120)
RH_TRAIN_DAYS = env_int("RH_TRAIN_DAYS", 0)
ELY_TRAIN_DAYS = env_int("ELY_TRAIN_DAYS", 0)
# Per-chain minimum strategy hold (minutes) searched during walk-forward selection (0 = full hold grid).
# On Solana's 120d rolling window, sub-180m holds overfit the 6-week selection half while 180/240m generalize.
SOL_MIN_HOLD_MIN = env_int("SOL_MIN_HOLD_MIN", 180)
RH_MIN_HOLD_MIN = env_int("RH_MIN_HOLD_MIN", 0)
ELY_MIN_HOLD_MIN = env_int("ELY_MIN_HOLD_MIN", 0)
# Per-chain minimum profit-factor bar for walk-forward selection & evaluation (0 = default strategies.PF_MIN = 1.30).
# On Solana's rolling 120d stack, capitulation (EV PF 1.29) and whale_capitulation (EV PF 1.25 -> blind HO PF 1.39,
# +4.62% mean, +9.22% vs random) cleared blind holdout cleanly right below 1.30; RH and ELY remain at 1.30.
SOL_PF_MIN = env_float("SOL_PF_MIN", 1.20)
RH_PF_MIN = env_float("RH_PF_MIN", 0.0)
ELY_PF_MIN = env_float("ELY_PF_MIN", 0.0)
TRAIN_INTERVAL_DAYS = max(1, env_int("TRAIN_INTERVAL_DAYS", 14))     # slow loop cadence per chain (runs even after handover)
TRAIN_SUBPROCESS_NICE = env_int("TRAIN_SUBPROCESS_NICE", 10)         # low CPU priority for isolated training subprocesses
AUTO_FLY_REPLAY = env_bool("AUTO_FLY_REPLAY", True)                  # auto-run fly-replay when a chain lacks a current verdict and live books are flat
EXECUTABILITY_MAX_IMPACT = env_float("EXECUTABILITY_MAX_IMPACT", 0.30)
SLIPPAGE_ENTRY_BPS = env_int("SLIPPAGE_ENTRY_BPS", 150)
SLIPPAGE_EXIT_BPS = env_int("SLIPPAGE_EXIT_BPS", 300)
SLIPPAGE_FORCED_BPS = env_int("SLIPPAGE_FORCED_BPS", 500)
SLIPPAGE_STEP_BPS = env_int("SLIPPAGE_STEP_BPS", 100)
MAX_SLIPPAGE_ENTRY_BPS = env_int("MAX_SLIPPAGE_ENTRY_BPS", 300)
EXEC_THREADS = env_int("EXEC_THREADS", 4)                            # Solana live swaps in flight at once, one per mint (execution/worker.py)

HELIUS_HTTP = "https://mainnet.helius-rpc.com/"
HELIUS_WSS = "wss://mainnet.helius-rpc.com/"
JUPITER_SWAP_BASE = "https://api.jup.ag/swap/v2"
JUPITER_TOKENS_BASE = "https://api.jup.ag/tokens/v2"
JUPITER_RPS = env_float("JUPITER_RPS", 8.0)
JUPITER_TOKENS_RPS = env_float("JUPITER_TOKENS_RPS", 1.0)  # background discover/token_stats pacing (gentle on free keys)

WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
LAMPORTS_PER_SOL = 1_000_000_000

# ---- token stats (Jupiter) ----
STATS_REFRESH_S = env_float("STATS_REFRESH_S", 600.0)

# ---- connectome (the fly) ----
# How the fly picks its buy line (train/fly_calibrate.py): total | selector | match. match = its teacher's selectivity:
# in the 2026-09-26 replays it took 92 trades at +10.1 % (58 % winners, PF 1.92) where total took 1,607 at +2.0 %.
FLY_CALIB_RULE = env_str("FLY_CALIB_RULE", "match")
# How the fly sizes a buy (agent/sizing.py): kelly = the selector's own Kelly band for the row (its score, line and sizing
# table; with FLY_TEACHER_GATE every fly buy is a selector buy, sized exactly as the selector sizes it) | flat =
# MAX_POSITION_FRACTION of the deployable bankroll on every buy. (Flat was the default while the fly sized from its own
# calibrated bands, which flipped between Kelly 0.97, 0 and 0.15 on its few trades a week; the selector's bands are fitted
# on its walk-forward and do not.)
FLY_SIZING = env_str("FLY_SIZING", "kelly")
# End-to-end autonomous fly (default): the fly scores with its own connectome network (FLY_SCORE=own) and originates its
# own trades on its calibrated lines (FLY_TEACHER_GATE=0). Set FLY_TEACHER_GATE=1 / FLY_SCORE=teacher only for explicit
# legacy A/B comparisons where the selector gates or anchors the fly's score.
FLY_TEACHER_GATE = env_bool("FLY_TEACHER_GATE", False)
FLY_LEARNED_VETO = env_float("FLY_LEARNED_VETO", 0.02)
FLY_SCORE = env_str("FLY_SCORE", "own")
# What the fly's mushroom body learns from (brain/plastic.py, agent/fly_session._learn). Its outcome pathway learns the
# book's realized return of every row it traded (the market label only for a row it did not); its fill pathway learns
# what the wallet's real fills added to that (live realized − outcome) at FLY_FILL_ALPHA (the share of a fill error one
# update corrects), forgetting with FLY_FILL_HALF_LIFE_DAYS. The fill pathway is one compartment of each strategy's
# channel, chosen once on the first scored minute: the one taking the least of the channel's learning that can still
# lower a score by FLY_FILL_RANGE (on fly #157 the lightest ones reach only 0.2–2 %, the learned veto's own size).
# FLY_FILL_PATHWAY=0: every own compartment learns the outcome alone.
FLY_OUTCOME_FROM_BOOK = env_bool("FLY_OUTCOME_FROM_BOOK", True)
FLY_FILL_PATHWAY = env_bool("FLY_FILL_PATHWAY", True)
FLY_FILL_ALPHA = env_float("FLY_FILL_ALPHA", 0.02)
FLY_FILL_HALF_LIFE_DAYS = env_float("FLY_FILL_HALF_LIFE_DAYS", 14.0)
FLY_FILL_RANGE = env_float("FLY_FILL_RANGE", 0.05)
DEVICE = env_str("DEVICE", "auto")          # auto (CUDA/ROCm, else MPS, else CPU) | cpu | cuda[:N] | rocm[:N] | mps  — brain/device.py
NT_SIGN_MODE = env_str("NT_SIGN_MODE", "shiu")  # shiu | flybrain
CELL_TYPES_SOURCE = env_str("CELL_TYPES_SOURCE", "annotations")  # annotations | flybrain

# ---- costs ----
LAMBDA_IMPACT_DLMM = env_float("LAMBDA_IMPACT_DLMM", 0.02)

# ---- training lifecycle ----
RESET_ON_START = env_bool("RESET_ON_START", True)  # wipe the paper book and its stats when the runner starts

# ---- the seat (agent/fly_session.py): whose decisions the live wallet trades, the fly's or the selector's ----
# Reviewed every SEAT_REVIEW_HOURS on both paper books' return per unit staked over the window (not their P&L: each sizes
# from its own paper wealth): the fly leads while it did better, the selector while it did better; a tie (within 0.25
# points) keeps the holder (Bryce, 2026-11-07).
HANDOVER_DAYS = env_int("HANDOVER_DAYS", 14)                        # rolling comparison window in days (0 = the whole race)
HANDOVER_MIN_RACE_DAYS = env_float("HANDOVER_MIN_RACE_DAYS", 1.0)   # days a new fly must race before it can take the lead (0 = no wait)
HANDOVER_MIN_TRADES = env_int("HANDOVER_MIN_TRADES", 30)            # closed fly-book trades in the window before the fly can take the lead
HANDOVER_BEAT_SELECTOR = env_bool("HANDOVER_BEAT_SELECTOR", True)   # off: the fly also takes the lead on a tie
SEAT_REVIEW_HOURS = env_float("SEAT_REVIEW_HOURS", 24.0)            # how often the lead is re-evaluated
# The selector holds the live seat by default whenever signing is enabled; once a chain's plastic fly passes replay
# and wins its handover race against the selector (HANDOVER_DAYS, HANDOVER_MIN_RACE_DAYS, HANDOVER_MIN_TRADES, HANDOVER_BEAT_SELECTOR), the
# fly earns the live seat — and the 24h seat review hands it back whenever the selector outperforms it.
# Set LIVE_WITHOUT_HANDOVER=0 only to hold live funds idle until a fly has won handover.
LIVE_WITHOUT_HANDOVER = env_bool("LIVE_WITHOUT_HANDOVER", True)


def helius_http_url() -> str:
    if not HELIUS_API_KEY:
        raise RuntimeError("HELIUS_API_KEY is not set")
    return f"{HELIUS_HTTP}?api-key={HELIUS_API_KEY}"


def helius_wss_url() -> str:
    if not HELIUS_API_KEY:
        raise RuntimeError("HELIUS_API_KEY is not set")
    return f"{HELIUS_WSS}?api-key={HELIUS_API_KEY}"


def summary() -> dict:
    """Non-secret configuration snapshot for ``runs.config``."""
    out = {}
    for k, v in globals().items():
        if k.isupper() and k not in SECRET_ENV_NAMES and not k.startswith("_"):
            if isinstance(v, (str, int, float, bool, list, tuple)):
                out[k] = v
            elif isinstance(v, Path):
                out[k] = str(v)
            elif isinstance(v, dict):
                out[k] = v
    if "DATABASE_URL" in out:                      # may carry a password (URL or key=value form); the database name is enough
        try:
            from psycopg.conninfo import conninfo_to_dict
            db = conninfo_to_dict(str(out["DATABASE_URL"])).get("dbname") or "?"
        except Exception:
            db = "?"
        out["DATABASE_URL"] = f"postgresql:///{db}"
    return out


def live_prerequisites_missing() -> list[str]:
    missing = []
    if SOLANA_CLUSTER != "mainnet-beta":
        missing.append("SOLANA_CLUSTER must be mainnet-beta for live memecoin trading")
    if not LIVE_ENABLED:
        missing.append("LIVE_ENABLED=1")
    if CAPITAL_SOL <= 0:
        missing.append("CAPITAL_SOL")
    if MAX_POSITION_SOL <= 0:
        missing.append("MAX_POSITION_SOL")
    if GAS_RESERVE_SOL <= 0:
        missing.append("GAS_RESERVE_SOL")
    if not env_str("BOT_PRIVATE_KEY") and not env_str("BOT_PRIVATE_KEY_FILE"):
        missing.append("BOT_PRIVATE_KEY")
    if not JUPITER_API_KEY:
        missing.append("JUPITER_API_KEY")
    if not HELIUS_API_KEY:
        missing.append("HELIUS_API_KEY")
    return missing

FUNDING_ADDRESSES = env_list("FUNDING_ADDRESSES", [])              # your own Solana wallets: the console withdraws only to these
SIGNER_RPC_URL = env_str("SIGNER_RPC_URL")                          # the signer's own RPC (a second provider)
SIGNER_RPC_FALLBACK_URLS = env_list("SIGNER_RPC_FALLBACK_URLS", []) # comma-separated signer fallback RPC URLs (used on 503/-32005/401/403/429/transport errors)
SOLANA_RPC_FALLBACK_URLS = env_list("SOLANA_RPC_FALLBACK_URLS", []) # comma-separated read fallback RPC URLs


def _dedupe_urls(primary: str | None, urls: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    p = (primary or "").strip()
    out: list[str] = []
    for u in urls:
        us = str(u).strip()
        if us and us != p and us not in out:
            out.append(us)
    return tuple(out)


def signer_rpc_fallback_urls() -> tuple[str, ...]:
    """Ordered fallback RPC URLs for the signer: explicit ``SIGNER_RPC_FALLBACK_URLS`` (or ``SOLANA_RPC_FALLBACK_URLS``)."""
    primary = SIGNER_RPC_URL or (helius_http_url() if HELIUS_API_KEY else "")
    if SIGNER_RPC_FALLBACK_URLS:
        return _dedupe_urls(primary, SIGNER_RPC_FALLBACK_URLS)
    if SOLANA_RPC_FALLBACK_URLS:
        return _dedupe_urls(primary, SOLANA_RPC_FALLBACK_URLS)
    return ()


def solana_rpc_fallback_urls(primary: str | None = None) -> tuple[str, ...]:
    """Ordered fallback RPC URLs for ``HttpSolanaRpc`` reads."""
    p = primary if primary is not None else (helius_http_url() if HELIUS_API_KEY else "")
    return _dedupe_urls(p, SOLANA_RPC_FALLBACK_URLS) if SOLANA_RPC_FALLBACK_URLS else ()
RH_CHAIN_ID = env_int("RH_CHAIN_ID", 4663)
RH_RPC_URL = env_str("RH_RPC_URL", "https://rpc.mainnet.chain.robinhood.com")

# ---- Robinhood Chain memecoins (fly_trader/rh; Pons launches graduated into Uniswap v4; branch rh-memecoins) ----
# The same selector and fly as Solana, trained on both chains' rows (a chain input tells them apart); RH books keep their
# money in native ETH. Amounts on RH rows are ETH (non-ETH-quoted pools converted at the minute's base/ETH price).
RH_ENABLED = env_bool("RH_ENABLED", True)                           # index RH and paper-trade it
RH_LIVE_ENABLED = env_bool("RH_LIVE_ENABLED", True)                 # sign and send real RH transactions when wallet is funded (0 to turn off)
RH_TESTNET = env_bool("RH_TESTNET", False)                          # chain 46630 (the rehearsal); the guard refuses a mismatch
RH_EXPECTED_CHAIN_ID = 46630 if RH_TESTNET else RH_CHAIN_ID
RH_RPC_URL_LOGS = env_str("RH_RPC_URL_LOGS")                        # optional better endpoint for eth_getLogs / tx lookups (else RH_RPC_URL)


def quicknode_rh_url() -> str | None:
    """The QuickNode RH endpoint: QUICKNODE_RH_API_URL, with QUICKNODE_RH_API_KEY appended when the URL does not carry it."""
    url, key = env_str("QUICKNODE_RH_API_URL"), env_str("QUICKNODE_RH_API_KEY")
    if not url:
        return None
    return url if not key or key in url else url.rstrip("/") + "/" + key


def alchemy_rh_url() -> str | None:
    """The Alchemy RH endpoint, from ALCHEMY_API_KEY."""
    key = env_str("ALCHEMY_API_KEY")
    return f"https://robinhood-mainnet.g.alchemy.com/v2/{key}" if key else None


def rh_tx_url() -> str | None:
    """RH_RPC_URL_TX, else Alchemy, else QuickNode. Those two serve mainnet only while RH_RPC_URL is the default: a run that
    points RH_RPC_URL elsewhere (anvil, the testnet rehearsal) sends there."""
    return env_str("RH_RPC_URL_TX") or ((alchemy_rh_url() or quicknode_rh_url()) if env_str("RH_RPC_URL") is None and not RH_TESTNET else None)


# sending and reading transactions (sends, receipts, nonces, balances, eth_call, gas): every RhRpc() without an explicit URL.
# Never logs: QuickNode's free Discover plan capped eth_getLogs at 5 blocks (measured 2026-10-09), so logs stay on HyperSync /
# RH_RPC_URL_LOGS / RH_RPC_URL; a free plan's credits cover the trading path, not a log tail.
RH_RPC_URL_TX = rh_tx_url()
# block headers for timing the index (rh/blocktime.py): PublicNode serves header batches fast but refuses eth_getLogs (403),
# the official RPC serves logs but rate-limits at ~20 requests/min (measured 2026-09-28) — so each does what it does well
RH_RPC_URL_BLOCKS = env_str("RH_RPC_URL_BLOCKS", "https://robinhood-rpc.publicnode.com")
RH_HYPERSYNC_URL = env_str("RH_HYPERSYNC_URL", "https://robinhood.hypersync.xyz")   # log history in bulk when ENVIO_API_TOKEN is set (rh/hypersync.py)
RH_HYPERSYNC_RPM = env_float("RH_HYPERSYNC_RPM", 40)                 # HyperSync queries per minute (free tier: fair use, refused ~6 % at 60; Starter plan: 100)
ENVIO_HYPERSYNC_RPM = env_float("ENVIO_HYPERSYNC_RPM", RH_HYPERSYNC_RPM)  # shared Envio HyperSync RPM budget across EVM chains (rh + ely)
RH_BOT_ADDRESS = env_str("RH_BOT_ADDRESS")                          # the address RH_BOT_PRIVATE_KEY must derive to (a guard, not a secret)
RH_FUNDING_ADDRESSES = env_list("RH_FUNDING_ADDRESSES", [])         # your own EVM wallets: the console withdraws the RH bot's ETH only to these
RH_CONFIRMATIONS = env_int("RH_CONFIRMATIONS", 3)                   # blocks before a live receipt or a live log is applied
RH_START_BLOCK = env_int("RH_START_BLOCK", 0)                       # the indexer's first block (0: the Pons V2 factory's deployment block)
RH_START_DAY = env_str("RH_START_DAY", "2026-08-04")                # Pons V2 went live: the first RH corpus day
# Fixed at build time by tools/rh_constants.py (2026-09-28 13:12 UTC: SOL/USD 119.51, ETH/USD 2682.05): the Solana sizes in ETH.
# Never derived live: they set the size every RH label is priced at (see LABEL_SIZE_SOL).
RH_ETH_PER_SOL = env_float("RH_ETH_PER_SOL", 0.0445583)                   # K: converts fixed-unit thresholds (eligibility, triggers) for RH rows
RH_CAPITAL_ETH = env_float("RH_CAPITAL_ETH", 0.222791)                   # the RH paper books' bankroll (5 SOL at build time)
RH_LABEL_SIZE_ETH = env_float("RH_LABEL_SIZE_ETH", 0.0222791)             # 0.5 SOL at build time: RH labels are priced at it; no RH buy is bigger
RH_MIN_POSITION_ETH = env_float("RH_MIN_POSITION_ETH", 0.000891166)         # 0.02 SOL at build time
RH_GAS_RESERVE_ETH = env_float("RH_GAS_RESERVE_ETH", 0.0029)        # 200 round trips at 2x the gas rh-probe measured (356k gas, 0.02 gwei, 2026-09-28)
RH_MAX_FEE_GWEI = env_float("RH_MAX_FEE_GWEI", 5.0)                  # a transaction never offers more per gas
RH_TX_FEE_ETH = env_float("RH_TX_FEE_ETH", 7.2e-6)                 # one swap's gas in ETH (rh-probe 2026-09-28: 356k gas × 0.02 gwei); fixed like the SOL fee
# Pons hook fee + creator tax per side when no fee is known for the coin: the median of 52k indexed swaps. The hook takes it
# from the pool's gross output (live fills receive exactly 1 − r of it), so a 1 % fee is 0.01; 0.0099 is what the indexer's
# old formula (taken / (net + taken), until 2026-10-17) made of it. It stays 0.0099 for now: it is part of every model's
# validity key (train/selector.DATA_VERSION "rh_costs"), so changing it retires every selector and fly and stops all
# trading — change it together with the next deliberate retrain. High-tax launches reach 5.7 %.
RH_HOOK_FEE = env_float("RH_HOOK_FEE", 0.0099)
# a coin quoted in USDG or a stock token is swapped through its base (ETH→base→coin): more gas and one more pool's fee per
# side than the one Pons swap the cost model assumes (2026-10: a 3-hop buy paid 1.87e-5 ETH gas, ~0.07 % in hop costs).
# The paper books' cost only (market/exit_cost.fee_fraction): the training labels keep the one-swap model.
RH_TX_FEE_MULTIHOP_ETH = env_float("RH_TX_FEE_MULTIHOP_ETH", 1.9e-5)
RH_HOP_FEE = env_float("RH_HOP_FEE", 0.0007)
RH_KILL_SWITCH_DRAWDOWN = env_float("RH_KILL_SWITCH_DRAWDOWN", 0.30, min_val=0.01, max_val=0.99)
RH_MIN_SWEEP_ETH = env_float("RH_MIN_SWEEP_ETH", 0.0002)           # base-asset or dead-bag balances worth less are dust
RH_STREAM_POLL_S = env_float("RH_STREAM_POLL_S", 2.0)
RH_TRADE_LAG_S = env_float("RH_TRADE_LAG_S", 240.0)                 # an RH minute this old (s) is still traded: its stream lands ~2–3 min late
RH_MINUTES_KEEP_DAYS = env_int("RH_MINUTES_KEEP_DAYS", 14)
RH_DIR_NAME = "rh"                                                  # data/corpus/rh/... (the RH corpus beside the Solana one)
# contracts on Robinhood Chain (mainnet; verified to carry code 2026-09-28)
PONS_FACTORY = env_str("PONS_FACTORY", "0x7ed598bcef8bd9edd8c97a195c6d13f40801ec7e")
PONS_ROUTER = env_str("PONS_ROUTER", "0xe33e9e479df8802cb0866d5d05258bec4cf62948")
PONS_HOOK = env_str("PONS_HOOK", "0xe5e702641ea86f4ae6cc3cdaed2b886f976be044")
PONS_LOCKER = env_str("PONS_LOCKER", "0x267444d099b10fb5ed7c3cc7b7c767adca574952")
PONS_GRAD_EXECUTOR = env_str("PONS_GRAD_EXECUTOR", "0xc7819b64a1daecd7ec19856d026cb14efbd89046")
V4_POOL_MANAGER = env_str("V4_POOL_MANAGER", "0x8366a39cc670b4001a1121b8f6a443a643e40951")
V4_QUOTER = env_str("V4_QUOTER", "0x8dc178efb8111bb0973dd9d722ebeff267c98f94")
V4_STATE_VIEW = env_str("V4_STATE_VIEW", "0xf3334192d15450cdd385c8b70e03f9a6bd9e673b")
UNIVERSAL_ROUTER = env_str("UNIVERSAL_ROUTER", "0x8876789976decbfcbbbe364623c63652db8c0904")
PERMIT2 = env_str("PERMIT2", "0x000000000022D473030F116dDEE9F6B43aC78BA3")
V3_FACTORY = env_str("V3_FACTORY", "0x1f7d7550b1b028f7571e69a784071f0205fd2efa")
V3_QUOTER_V2 = env_str("V3_QUOTER_V2", "0x33e885ed0ec9bf04ecfb19341582aadcb4c8a9e7")
RH_WETH = env_str("RH_WETH", "0x0bd7d308f8e1639fab988df18a8011f41eacad73")      # SwapRouter02.WETH9()
RH_USDG = env_str("RH_USDG", "0x5fc5360D0400a0Fd4f2af552ADD042D716F1d168")
# Robinhood Chain's other Uniswap v4 pools (rh/v4_universe.py): a Pons coin's own pools elsewhere and plain v4 memecoins
RH_V4_ENABLED = env_bool("RH_V4_ENABLED", True)                     # find, check and index them (0: Pons pools only, as before 2026-10-23)
RH_V4_QUOTES = tuple(a.strip().lower() for a in env_str("RH_V4_QUOTES", RH_USDG).split(",") if a.strip())   # beside ETH and WETH: a plain memecoin's quote
RH_V4_HOOKS = tuple(a.strip().lower() for a in env_str("RH_V4_HOOKS", "").split(",") if a.strip())          # hooks allowed besides none (fees outside the Swap event)
RH_V4_CHECKS_PER_SLOT = env_int("RH_V4_CHECKS_PER_SLOT", 1)          # contract checks a minute (each ~10 reads of the public RPC)
RH_V4_WALLET = env_bool("RH_V4_WALLET", False)                       # the wallet buys plain v4 coins (0: the paper books trade them, the wallet waits for the operator; markets.RULES 'v4_wallet')
RH_ROTATOR_LIVE = env_bool("RH_ROTATOR_LIVE", False)                # live_rh applies StrategyRotator multipliers (0: paper_rh_selector & paper_rh_fly only; markets.RULES 'strategy_rotator')
# RH 1h mean-reversion track (fly_trader/rh/mr_1h.py, agent/rh_mr_session.py): independent shadow/paper book paper_rh_mr
# trading rsi2_no_trend / bollinger_20_2 / connors_sma50 gated by dist >= RH_MR_FEE_HURDLE_MULT * RT (real quote_class cost).
# Off by default; toggled live from the RH section of the Safety page (ui_settings['rh_mr_enabled']).
RH_MR_ENABLED = env_bool("RH_MR_ENABLED", False)
RH_MR_LIVE_ENABLED = env_bool("RH_MR_LIVE_ENABLED", True)
RH_MR_STOP_LOSS_FRAC = env_float("RH_MR_STOP_LOSS_FRAC", 0.0, min_val=0.0, max_val=0.99)   # 0: use trained snapshot's stop_loss_frac
RH_MR_MAX_POSITIONS = env_int("RH_MR_MAX_POSITIONS", 10, min_val=0)                        # 0: uncapped
RH_MR_FEE_HURDLE_MULT = env_float("RH_MR_FEE_HURDLE_MULT", 3.0, min_val=0.0)
RH_MR_SIZE_SOL_EQ = env_float("RH_MR_SIZE_SOL_EQ", 0.1, min_val=0.001)                     # position size in SOL-equiv (× RH_ETH_PER_SOL)
RH_MR_MIN_RESQ_SOL_EQ = env_float("RH_MR_MIN_RESQ_SOL_EQ", 10.0, min_val=0.0)
RH_MR_MIN_VOL15_SOL_EQ = env_float("RH_MR_MIN_VOL15_SOL_EQ", 5.0, min_val=0.0)
# RH Spot live wallet settings (separate from live_rh memecoin wallet; trades paper_rh_mr / live_rh_spot).
RH_SPOT_ENABLED = env_bool("RH_SPOT_ENABLED", True)
RH_SPOT_LIVE_ENABLED = env_bool("RH_SPOT_LIVE_ENABLED", True)
RH_SPOT_BOT_ADDRESS = env_str("RH_SPOT_BOT_ADDRESS", "").lower()
RH_SPOT_FUNDING_ADDRESSES = env_list("RH_SPOT_FUNDING_ADDRESSES", [])
RH_SPOT_CAPITAL_ETH = env_float("RH_SPOT_CAPITAL_ETH", 0.5, min_val=0.001)
RH_SPOT_KILL_SWITCH_DRAWDOWN = env_float("RH_SPOT_KILL_SWITCH_DRAWDOWN", 0.30, min_val=0.01, max_val=0.99)


def rh_spot_live_prerequisites_missing() -> list[str]:
    missing = []
    if not RH_SPOT_LIVE_ENABLED:
        missing.append("RH_SPOT_LIVE_ENABLED=1")
    if not env_str("RH_SPOT_BOT_PRIVATE_KEY"):
        missing.append("RH_SPOT_BOT_PRIVATE_KEY")
    if not RH_SPOT_BOT_ADDRESS:
        missing.append("RH_SPOT_BOT_ADDRESS")
    if RH_SPOT_BOT_ADDRESS and RH_BOT_ADDRESS and RH_SPOT_BOT_ADDRESS.lower() == RH_BOT_ADDRESS.lower():
        missing.append("RH_SPOT_BOT_ADDRESS must differ from RH_BOT_ADDRESS")
    for name in ("RH_SPOT_CAPITAL_ETH", "RH_GAS_RESERVE_ETH", "RH_ETH_PER_SOL", "RH_MR_SIZE_SOL_EQ"):
        if globals()[name] <= 0:
            missing.append(name)
    return missing
RH_V4_BACKFILL_RPM = env_float("RH_V4_BACKFILL_RPM", 30)             # fly-trader rh-v4-backfill's own HyperSync pace (the console keeps its share)
KYBER_API = env_str("KYBER_API", "https://aggregator-api.kyberswap.com/robinhood/api/v1")
KYBER_ROUTER = env_str("KYBER_ROUTER", "0x6131B5fae19EA4f9D964eAc0408E4408b66337b5")  # MetaAggregationRouterV2: the only router a built Kyber tx may call
KYBER_CLIENT_ID = env_str("KYBER_CLIENT_ID", "fly-trader")


def rh_live_prerequisites_missing() -> list[str]:
    missing = []
    if not RH_LIVE_ENABLED:
        missing.append("RH_LIVE_ENABLED=1")
    if not env_str("RH_BOT_PRIVATE_KEY"):
        missing.append("RH_BOT_PRIVATE_KEY")
    if not RH_BOT_ADDRESS:
        missing.append("RH_BOT_ADDRESS")
    for name in ("RH_CAPITAL_ETH", "RH_LABEL_SIZE_ETH", "RH_MIN_POSITION_ETH", "RH_ETH_PER_SOL", "RH_GAS_RESERVE_ETH"):
        if globals()[name] <= 0:
            missing.append(name)
    return missing


# ---- Elysium L2 (chain 99901, Montra launchpad + plain Uniswap v4, native HYPE) ----
ELY_ENABLED = env_bool("ELY_ENABLED", True)                                # index Elysium and paper-trade it
ELY_LIVE_ENABLED = env_bool("ELY_LIVE_ENABLED", True)                      # sign and send real Elysium transactions when wallet is funded (0 to turn off)
ELY_CHAIN_ID = env_int("ELY_CHAIN_ID", 99901)
ELY_EXPECTED_CHAIN_ID = ELY_CHAIN_ID
ELY_RPC_URL = env_str("ELY_RPC_URL", "https://rpc.montramarkets.xyz")      # free, 6k weight/min, direct sequencer sends
ELY_RPC_URL_LOGS = env_str("ELY_RPC_URL_LOGS")                             # optional dedicated logs endpoint (else ELY_RPC_URL)
ELY_RPC_URL_TX = env_str("ELY_RPC_URL_TX")                                 # optional QuickNode/Alchemy tx endpoint (else ELY_RPC_URL)
ELY_RPC_URL_BLOCKS = env_str("ELY_RPC_URL_BLOCKS", "https://elysium.drpc.org")
ELY_HYPERSYNC_URL = env_str("ELY_HYPERSYNC_URL", "https://elysium.hypersync.xyz")
ELY_BOT_ADDRESS = env_str("ELY_BOT_ADDRESS")                               # address ELY_BOT_PRIVATE_KEY must derive to
ELY_FUNDING_ADDRESSES = env_list("ELY_FUNDING_ADDRESSES", [])              # operator EVM wallets for HYPE withdrawals
ELY_CONFIRMATIONS = env_int("ELY_CONFIRMATIONS", 3)
ELY_START_BLOCK = env_int("ELY_START_BLOCK", 637960)                       # first Montra TokenLaunched (2026-11-05 00:51 UTC)
ELY_START_DAY = env_str("ELY_START_DAY", "2026-11-05")
# Fixed at build time (2026-12-08: SOL $59.27, HYPE $58.14 -> 1.019 HYPE/SOL)
ELY_HYPE_PER_SOL = env_float("ELY_HYPE_PER_SOL", 1.019)
ELY_CAPITAL_HYPE = env_float("ELY_CAPITAL_HYPE", 5.0)                      # 5 SOL-eq starting paper bankroll
ELY_LABEL_SIZE_HYPE = env_float("ELY_LABEL_SIZE_HYPE", 0.5)                # 0.5 SOL-eq label / max buy size
ELY_MIN_POSITION_HYPE = env_float("ELY_MIN_POSITION_HYPE", 0.02)
ELY_GAS_RESERVE_HYPE = env_float("ELY_GAS_RESERVE_HYPE", 0.05)             # ~200 round trips at ~0.00025 HYPE/swap
ELY_MAX_FEE_GWEI = env_float("ELY_MAX_FEE_GWEI", 50.0)                     # base fee ~0.5 gwei
ELY_TX_FEE_HYPE = env_float("ELY_TX_FEE_HYPE", 2.5e-4)                     # ~500k gas * 0.5 gwei
ELY_TX_FEE_MULTIHOP_HYPE = env_float("ELY_TX_FEE_MULTIHOP_HYPE", 4.0e-4)   # ~800k gas * 0.5 gwei
ELY_HOOK_FEE = env_float("ELY_HOOK_FEE", 0.01)                             # fallback when pool fee unobserved (default 1% tier)
ELY_HOP_FEE = env_float("ELY_HOP_FEE", 0.003)                              # default non-HYPE quote hop fee (KNTQ / stock)
ELY_HOP_FEE_STABLE = env_float("ELY_HOP_FEE_STABLE", 0.0005)               # HYPE <-> USDC v4/CL hop
ELY_HOP_FEE_MONTRA = env_float("ELY_HOP_FEE_MONTRA", 0.013)                # HYPE -> KNTQ -> MONTRA (0.3% + 1.0% MONTRA hook fee)
ELY_MAX_FEE_RATE = env_float("ELY_MAX_FEE_RATE", 0.025)                    # buy gate in in_universe + live eligible (0 = disabled); keeps all tiers in training
ELY_KILL_SWITCH_DRAWDOWN = env_float("ELY_KILL_SWITCH_DRAWDOWN", 0.30, min_val=0.01, max_val=0.99)
ELY_MIN_SWEEP_HYPE = env_float("ELY_MIN_SWEEP_HYPE", 0.005)
ELY_STREAM_POLL_S = env_float("ELY_STREAM_POLL_S", 2.0)
ELY_TRADE_LAG_S = env_float("ELY_TRADE_LAG_S", 240.0)
ELY_MINUTES_KEEP_DAYS = env_int("ELY_MINUTES_KEEP_DAYS", 14)
ELY_DIR_NAME = "ely"                                                       # data/corpus/ely/...
# Elysium mainnet contracts (verified live 2026-12-08 from Montra Registry 0xf1e2...2aa7)
MONTRA_REGISTRY = env_str("MONTRA_REGISTRY", "0xf1e2fa75422f889e565f3142bdbf60b28dce2aa7")
MONTRA_FACTORY = env_str("MONTRA_FACTORY", "0x38d3ef3a06d18fa3286fb5deafe611be725fcd15")
MONTRA_HOOK = env_str("MONTRA_HOOK", "0x6b1216a40b65c83e9c9e18a562c446697b8cf8ec")
MONTRA_ROUTER = env_str("MONTRA_ROUTER", "0xc6e9a8e1a99023b67067b8a3605403b8d7b3a157")
MONTRA_LENS = env_str("MONTRA_LENS", "0xb4c202910c40c3a83f6c55683460790aaec487d4")
MONTRA_TOKEN = env_str("MONTRA_TOKEN", "0x063f7cc5339f92a5fd7baf3d22233044fda1f327")
ELY_V4_POOL_MANAGER = env_str("ELY_V4_POOL_MANAGER", "0xe2e105d3f7209a9da11f83ccf3e7398a753823f1")
ELY_V4_QUOTER = env_str("ELY_V4_QUOTER", "0x379f556c5a748bd7cc9baf0f7a344094ac1814f5")
ELY_UNIVERSAL_ROUTER = env_str("ELY_UNIVERSAL_ROUTER", "0xa13f7611115752deb2b13813bdde16a5073e4b45")
ELY_PERMIT2 = env_str("ELY_PERMIT2", "0x000000000022d473030f116ddee9f6b43ac78ba3")
ELY_WHYPE = env_str("ELY_WHYPE", "0xba876237b0f021a6c6d852d6c26e107997cc5e81")
ELY_USDC = env_str("ELY_USDC", "0xb47c4c8f73f009cc0c0d3f92b388d13e293f0b65")
ELY_KNTQ = env_str("ELY_KNTQ", "0xe45a355d9e9cad2ad85f2d03e3ee3102a036acf0")
ELY_V4_ENABLED = env_bool("ELY_V4_ENABLED", True)
ELY_V4_QUOTES = tuple(a.strip().lower() for a in env_str("ELY_V4_QUOTES", f"{ELY_USDC},{ELY_KNTQ}").split(",") if a.strip())
ELY_V4_HOOKS = tuple(a.strip().lower() for a in env_str("ELY_V4_HOOKS", "").split(",") if a.strip())
ELY_V4_CHECKS_PER_SLOT = env_int("ELY_V4_CHECKS_PER_SLOT", 1)
ELY_V4_REQUIRE_TEMPLATE = env_bool("ELY_V4_REQUIRE_TEMPLATE", False)       # enable once Elysium plain v4 templates are catalogued
ELY_V4_WALLET = env_bool("ELY_V4_WALLET", False)
ELY_V4_BACKFILL_RPM = env_float("ELY_V4_BACKFILL_RPM", 20)
ELY_KYBER_API = env_str("ELY_KYBER_API", "https://aggregator-api.kyberswap.com/elysium/api/v1")
ELY_KYBER_ROUTER = env_str("ELY_KYBER_ROUTER", "0x6131B5fae19EA4f9D964eAc0408E4408b66337b5")


def ely_live_prerequisites_missing() -> list[str]:
    missing = []
    if not ELY_LIVE_ENABLED:
        missing.append("ELY_LIVE_ENABLED=1")
    if not env_str("ELY_BOT_PRIVATE_KEY"):
        missing.append("ELY_BOT_PRIVATE_KEY")
    if not ELY_BOT_ADDRESS:
        missing.append("ELY_BOT_ADDRESS")
    for name in ("ELY_CAPITAL_HYPE", "ELY_LABEL_SIZE_HYPE", "ELY_MIN_POSITION_HYPE", "ELY_HYPE_PER_SOL", "ELY_GAS_RESERVE_HYPE"):
        if globals()[name] <= 0:
            missing.append(name)
    return missing


# ---- Kalshi prediction markets (DEPRECATED / RETIRED 2026-12-21) ----
# Algorithmic trading on Kalshi prediction markets showed no edge in research or live trading.
# The package remains in fly_trader/kalshi for historical reference, but all runtime paths,
# workers, UI pages, and live trading gates are officially disabled.
KALSHI_DEPRECATED = True
KALSHI_ENABLED = False
KALSHI_API_KEY_ID = env_str("KALSHI_API_KEY_ID")
KALSHI_PRIVATE_KEY_PATH = env_str("KALSHI_PRIVATE_KEY_PATH")
KALSHI_API_BASE_URL = env_str("KALSHI_API_BASE_URL", "https://api.elections.kalshi.com/trade-api/v2")
KALSHI_WS_URL = env_str("KALSHI_WS_URL", "wss://api.elections.kalshi.com/trade-api/ws/v2")
KALSHI_SUBACCOUNT = env_int("KALSHI_SUBACCOUNT", 0)                # 0 = the primary account: only a dedicated subaccount may trade live
KALSHI_FEE_FACTOR = env_float("KALSHI_FEE_FACTOR", 0.07)            # taker fee per contract = factor x multiplier x P(1-P)
KALSHI_MAKER_FEE_FACTOR = env_float("KALSHI_MAKER_FEE_FACTOR", 0.0175)
KALSHI_CAPITAL_USD = env_float("KALSHI_CAPITAL_USD", 100.0)         # historical cap (retired)
KALSHI_CASH_FLOOR_USD = env_float("KALSHI_CASH_FLOOR_USD", 5.0)     # historical cash floor (retired)
KALSHI_MIN_PAYOUT_CENTS = env_int("KALSHI_MIN_PAYOUT_CENTS", 25)    # a fill whose winning profit is below this is skipped
KALSHI_LIVE_ENABLED = False
KALSHI_TAKER_LIVE = False
KALSHI_MAKER_LIVE = False
KALSHI_KILL_SWITCH_DRAWDOWN = env_float("KALSHI_KILL_SWITCH_DRAWDOWN", 0.30, min_val=0.01, max_val=0.99)
KALSHI_MAX_SLATE_FRACTION = env_float("KALSHI_MAX_SLATE_FRACTION", 0.50)   # of the cap deployed at once across every open position
KALSHI_MAX_DAYS_TO_CLOSE = env_float("KALSHI_MAX_DAYS_TO_CLOSE", 10.0)     # the evidence base (Whelan 2026) covers the last 10 days
KALSHI_MIN_MINUTES_TO_CLOSE = env_float("KALSHI_MIN_MINUTES_TO_CLOSE", 5.0)
KALSHI_MAX_SPREAD_CENTS = env_int("KALSHI_MAX_SPREAD_CENTS", 10)
KALSHI_MIN_OPEN_INTEREST = env_float("KALSHI_MIN_OPEN_INTEREST", 100.0)
KALSHI_MIN_VOLUME_24H = env_float("KALSHI_MIN_VOLUME_24H", 50.0)
KALSHI_MAKER_QUIET_MIN = env_float("KALSHI_MAKER_QUIET_MIN", 30.0)         # no resting orders this close to the market's close
KALSHI_MAKER_TTL_H = env_float("KALSHI_MAKER_TTL_H", 6.0)
KALSHI_MAKER_MAX_RESTING = env_int("KALSHI_MAKER_MAX_RESTING", 40)
KALSHI_HISTORY_START = env_str("KALSHI_HISTORY_START", "2025-01-01")
KALSHI_DATASET_DIR = env_str("KALSHI_DATASET_DIR")                        # jon-becker/prediction-market-analysis checkout (data/kalshi/{markets,trades})
KALSHI_MINUTES_KEEP_DAYS = env_int("KALSHI_MINUTES_KEEP_DAYS", 7)
KALSHI_MARKETS_PER_DAY = env_int("KALSHI_MARKETS_PER_DAY", 150)           # the event sample's target: about this many markets per category per day (kalshi/history.sample_rates);
                                                                           # events are kept by md5(event ticker) < the category's rate, blind to outcome and volume
KALSHI_DIR = DATA_DIR / "kalshi"
KALSHI_TRAIN_MAX_ROWS = env_int("KALSHI_TRAIN_MAX_ROWS", 8_000_000)        # training rows per walk-forward block / final fit (uniform random subset)
KALSHI_FILL_THREADS = env_int("KALSHI_FILL_THREADS", 8)                   # markets filled at once by the history worker, all under the one KALSHI_RPS bucket
KALSHI_RPS = env_float("KALSHI_RPS", 16.0)                                 # per process; the account's Advanced grant reads 200 tokens/s at 10 per call = 20 calls/s, the feed uses ~3


def kalshi_live_prerequisites_missing() -> list[str]:
    missing = []
    if KALSHI_DEPRECATED or not KALSHI_ENABLED:
        missing.append("Kalshi is deprecated and disabled")
    if not KALSHI_LIVE_ENABLED:
        missing.append("KALSHI_LIVE_ENABLED=1")
    if not KALSHI_API_KEY_ID:
        missing.append("KALSHI_API_KEY_ID")
    if not KALSHI_PRIVATE_KEY_PATH or not Path(KALSHI_PRIVATE_KEY_PATH).expanduser().exists():
        missing.append("KALSHI_PRIVATE_KEY_PATH (readable PEM file)")
    if KALSHI_SUBACCOUNT <= 0:
        missing.append("KALSHI_SUBACCOUNT (a dedicated subaccount, never the primary)")
    if KALSHI_CAPITAL_USD <= 0:
        missing.append("KALSHI_CAPITAL_USD")
    return missing

# ---- historical corpus (every pump.fun graduation, pulled from the migration wallet + pump.fun's swap-api) ----
CORPUS_DIR = DATA_DIR / "corpus"
CORPUS_DAYS = env_int("CORPUS_DAYS", 240)                          # enumerate graduations this far back (must reach before CORPUS_PULL_BEFORE)
CORPUS_MIGRATION_AUTHORITY = env_str("CORPUS_MIGRATION_AUTHORITY", "39azUYFWPz3VHgKCf3VChUwbpURdCHRxjWVowf5jUJjg")
CORPUS_SWAP_API = env_str("CORPUS_SWAP_API", "https://swap-api.pump.fun")
CORPUS_PACE_S = env_float("CORPUS_PACE_S", 2.2)                    # seconds between swap-api requests (~30/min bucket; 1/s throttles after ~20)
CORPUS_PACE_MIN_S = env_float("CORPUS_PACE_MIN_S", 2.2)
CORPUS_CANDLE_1M_H = env_float("CORPUS_CANDLE_1M_H", 12.0)          # 1-minute candles for this long after graduation
CORPUS_CANDLE_5M_D = env_float("CORPUS_CANDLE_5M_D", 7.0)          # then 5-minute candles until this many days
CORPUS_MIN_LIFE_H = env_float("CORPUS_MIN_LIFE_H", 1.0)             # per-trade rows only for tokens that traded at least this long
CORPUS_TRADES_H = env_float("CORPUS_TRADES_H", 3.0)                 # per-trade rows for the first hours after graduation
CORPUS_TRADES_DAYS = env_int("CORPUS_TRADES_DAYS", 400)             # ... and only for graduations this recent (the 10 % sample bounds the cost)
CORPUS_TRADES_MAX_PAGES = env_int("CORPUS_TRADES_MAX_PAGES", 200)   # 100 trades per page
CORPUS_TRADES_SAMPLE = env_float("CORPUS_TRADES_SAMPLE", 0.10)      # share of surviving tokens that get per-trade rows (deterministic by mint)
CORPUS_MIN_AGE_H = env_float("CORPUS_MIN_AGE_H", 6.0)                # pull a token only once its first hours are complete
CORPUS_RQ0_SOL = env_float("CORPUS_RQ0_SOL", 79.0)                  # PumpSwap quote reserve at migration (85 SOL curve − 6 SOL fee); R_q(t) ≈ RQ0·sqrt(p/p_grad)
CORPUS_FEATURES_DIR = CORPUS_DIR / "features"

# ---- PumpAPI historical replay (free hourly archive of decoded pump.fun / PumpSwap events since 2026-04-18) ----
REPLAY_URL = env_str("REPLAY_URL", "https://replay.pumpapi.io")
REPLAY_START = env_str("REPLAY_START", "2026-04-18")
REPLAY_PARALLEL = env_int("REPLAY_PARALLEL", 4)                     # concurrent hour downloads (~2-4 MB/s each)
REPLAY_ASSEMBLE = env_bool("REPLAY_ASSEMBLE", True)                  # 0: download and parse only (no assembly / corpus_meta / mature rounds)
# ``fly-trader refetch-archive`` (ingest/replay_pull.refetch_main): hours written before the hour files kept every venue's SOL
# legs are downloaded again, beside the console, at these settings; it starts no download while the live stream lags
REFETCH_PARALLEL = env_int("REFETCH_PARALLEL", 2)                    # concurrent hour downloads
REFETCH_MAX_LAG_S = env_float("REFETCH_MAX_LAG_S", 15.0)             # the live stream's newest event this far behind its status: wait
REFETCH_SKIP_RECENT_H = env_int("REFETCH_SKIP_RECENT_H", 6)          # the newest hours are the console's replay worker's
REPLAY_DIR = CORPUS_DIR / "replay"
CORPUS_PULL_BEFORE = env_str("CORPUS_PULL_BEFORE", REPLAY_START)     # swap-api puller only handles graduations before the replay archive begins

# ---- PumpAPI live stream (free firehose, same events as the replay archive; the selector's parity feed) ----
PUMPSTREAM_URL = env_str("PUMPSTREAM_URL", "wss://stream.pumpapi.io")
# pumpapi: PumpAPI's stream alone | relay: PumpAPI's events from our relay near its source (stream_relay/, ingest/relay_feed.py)
# build the live minutes, PumpAPI's own stream their backup | helius: our own decoder (ingest/helius_feed.py) does, but
# Helius's websockets delivered ~1 MB/s in all to this machine (2026-10-19), lagging and dropping half the trades when busy
SOL_FEED = env_str("SOL_FEED", "pumpapi")
STREAM_RELAY_URL = env_str("STREAM_RELAY_URL")                       # wss://<server>:<port>/stream (stream_relay/README.md)
STREAM_RELAY_TOKEN = env_str("STREAM_RELAY_TOKEN")                   # the relay's RELAY_TOKEN
STREAM_RELAY_CA_FILE = env_str("STREAM_RELAY_CA_FILE")               # the CA of a self-signed relay certificate (else the usual roots)
HELIUS_FEED_COMMITMENT = env_str("HELIUS_FEED_COMMITMENT", "processed")
PUMP_MINUTES_KEEP_DAYS = env_int("PUMP_MINUTES_KEEP_DAYS", 7)       # older minute rows are archived to Parquet, then removed from the table
SOL_FARM_GUARD = env_bool("SOL_FARM_GUARD", False)                  # causal Solana farm filter in BOTH train & live (alters data_version; default off after 180d OOS)
SOL_FARM_VETO_LIVE = env_bool("SOL_FARM_VETO_LIVE", False)            # decoupled live-only Solana farm veto in MinuteEngine.eligible (leaves data_version/training untouched)

# ---- Hyperliquid Perpetuals v2.0 Execution Contract (fly_trader/hl; default-deny live) ----
HL_ENABLED = env_bool("HL_ENABLED", env_bool("PERPS_ENABLED", False))
HL_LIVE_ENABLED = env_bool("HL_LIVE_ENABLED", env_bool("PERPS_LIVE_ENABLED", False))
HL_IS_MAINNET = env_bool("HL_IS_MAINNET", True)
HL_API_URL = env_str("HL_API_URL", env_str("HYPERLIQUID_API_URL", "https://api.hyperliquid.xyz/info"))
HL_WS_URL = env_str("HL_WS_URL", "wss://api.hyperliquid.xyz/ws")
HL_WALLET_ADDRESS = env_str("HL_WALLET_ADDRESS", env_str("HYPERLIQUID_WALLET_ADDRESS", ""))
HL_PRIVATE_KEY = env_str("HL_PRIVATE_KEY", env_str("HYPERLIQUID_PRIVATE_KEY", ""))  # delegated API/agent wallet only
HL_CAPITAL_USD = env_float("HL_CAPITAL_USD", env_float("PERPS_CAPITAL_USD", 1000.0))
HL_MAX_ASSETS = env_int("HL_MAX_ASSETS", 18)
HL_MIN_DAY_VOL_USD = env_float("HL_MIN_DAY_VOL_USD", 5_000_000.0)
HL_MIN_OI_USD = env_float("HL_MIN_OI_USD", 1_000_000.0)
HL_MAX_GROSS_LEV = env_float("HL_MAX_GROSS_LEV", 1.50)
HL_MAX_ASSET_FRAC = env_float("HL_MAX_ASSET_FRAC", 0.25)
HL_MAX_ABS_BETA = env_float("HL_MAX_ABS_BETA", 0.35)
HL_KELLY_FRAC = env_float("HL_KELLY_FRAC", 0.50)
HL_CVAR_99_LIMIT = env_float("HL_CVAR_99_LIMIT", 0.05)
HL_DAILY_LOSS_PCT = env_float("HL_DAILY_LOSS_PCT", 0.04)
HL_MAX_SAR_BPS = env_float("HL_MAX_SAR_BPS", 35.0)
HL_STALE_MS = env_float("HL_STALE_MS", 5_000.0)
HL_CLOCK_SKEW_MS = env_float("HL_CLOCK_SKEW_MS", 1_000.0)
HL_SCHEDULE_CANCEL_TTL_S = env_int("HL_SCHEDULE_CANCEL_TTL_S", 300, min_val=60, max_val=3600)
SIGNER_MAX_SLIPPAGE_BPS = env_int("SIGNER_MAX_SLIPPAGE_BPS", 500, min_val=1, max_val=5000)
EVM_CANCEL_CAP_MULT = env_float("EVM_CANCEL_CAP_MULT", 2.5, min_val=1.0, max_val=10.0)
HL_TAX_DRAG = env_float("HL_TAX_DRAG", 0.0)                         # optional reporting/hurdle parameter only (never deducted from ledger)
HL_BARS_KEEP_DAYS = env_int("HL_BARS_KEEP_DAYS", 45)
HL_MACRO_BLACKOUT_UTC = tuple(s.strip() for s in env_str("HL_MACRO_BLACKOUT_UTC", "").split(",") if s.strip())
# ---- Hyperliquid Spot (fly_trader/hl_spot; separate circuit & wallet from perps) ----
HL_SPOT_ENABLED = env_bool("HL_SPOT_ENABLED", True)
HL_SPOT_WALLET_ADDRESS = env_str("HL_SPOT_WALLET_ADDRESS", "")
HL_SPOT_PRIVATE_KEY = env_str("HL_SPOT_PRIVATE_KEY", "")
HL_SPOT_KILL_SWITCH_DRAWDOWN = env_float("HL_SPOT_KILL_SWITCH_DRAWDOWN", 0.25, min_val=0.01, max_val=0.99)
HL_SPOT_MIN_DAY_VOL_USD = env_float("HL_SPOT_MIN_DAY_VOL_USD", 10_000.0, min_val=0.0)
HL_SPOT_MAX_STREAM_PAIRS = env_int("HL_SPOT_MAX_STREAM_PAIRS", 40, min_val=1, max_val=200)
HL_SPOT_SYNC_INTERVAL_S = env_float("HL_SPOT_SYNC_INTERVAL_S", 900.0, min_val=60.0)
HL_SPOT_CAPITAL_USD = env_float("HL_SPOT_CAPITAL_USD", 1000.0, min_val=50.0)
HL_SPOT_MR_ENABLED = env_bool("HL_SPOT_MR_ENABLED", False)
HL_SPOT_MR_MAX_POSITIONS = env_int("HL_SPOT_MR_MAX_POSITIONS", 6, min_val=1, max_val=30)
HL_SPOT_MR_RISK_BUDGET = env_float("HL_SPOT_MR_RISK_BUDGET", 0.003, min_val=0.0005, max_val=0.05)
HL_SPOT_MR_TOP_N = env_int("HL_SPOT_MR_TOP_N", 12, min_val=5, max_val=30)
HL_SPOT_MR_MIN_VOL24_USD = env_float("HL_SPOT_MR_MIN_VOL24_USD", 100_000.0, min_val=0.0)
HL_SPOT_MR_MIN_ACTIVE_H24 = env_int("HL_SPOT_MR_MIN_ACTIVE_H24", 18, min_val=1, max_val=24)
HL_SPOT_MR_MIN_TRADES24 = env_int("HL_SPOT_MR_MIN_TRADES24", 50, min_val=0)
HL_SPOT_MR_FEE_HURDLE_MULT = env_float("HL_SPOT_MR_FEE_HURDLE_MULT", 1.5, min_val=1.0)
HL_SPOT_MR_MAX_LIVE_SPREAD_BPS = env_float("HL_SPOT_MR_MAX_LIVE_SPREAD_BPS", 100.0, min_val=1.0, max_val=500.0)
HL_SPOT_MR_SL_COOLDOWN_BARS = env_int("HL_SPOT_MR_SL_COOLDOWN_BARS", 6, min_val=0, max_val=72)
HL_SPOT_MR_STOP_LOSS_FRAC = env_float("HL_SPOT_MR_STOP_LOSS_FRAC", 0.0, min_val=0.0, max_val=0.95)
HL_SPOT_MR_SL_GAP_PENALTY_BPS = env_float("HL_SPOT_MR_SL_GAP_PENALTY_BPS", 10.0, min_val=0.0, max_val=200.0)
HL_SPOT_MR_IMPACT_ETA = env_float("HL_SPOT_MR_IMPACT_ETA", 0.10, min_val=0.0, max_val=2.0)
CONSOLE_TRUST_PROXY = env_bool("CONSOLE_TRUST_PROXY", False)
FLOW_LAG_S = env_float("FLOW_LAG_S", 180.0, min_val=0.0)
MAX_DAILY_NOTIONAL_SOL = env_float("MAX_DAILY_NOTIONAL_SOL", 0.0, min_val=0.0)
