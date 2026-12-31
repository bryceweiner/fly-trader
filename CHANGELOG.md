# Changelog

Releases are identified by date. The Docker distribution (branch `distribution`, Hugging Face `bryceweiner/fly-trader`)
ships signed releases built from this development line.

## Unreleased

## 2026-12-31, release 38: Startup torch race fix, rh_stream restore, multi-chain brain activity & console upgrades

### Fixed

- **Worker startup `torch` race & crash tracebacks (`fly_trader/ui/server.py`, `fly_trader/ui/api/processes.py`, `console/src/pages/Processes.tsx`, #8):** Preloaded `torch` synchronously on the main thread before `Supervisor.autostart()` spawns worker threads, preventing `runner` (`sklearn`/`scipy.stats` docstring `xp_promote` → `array_api_compat._issubclass_fast`) from hitting a partially initialized `torch` module (`AttributeError: ... has no attribute 'Tensor'`) while `create_app()` imports `torch`. Exposed scrubbed crash tracebacks in an expandable `traceback` block directly on crashed worker cards.
- **Robinhood Chain stream worker loader (`fly_trader/ops/supervisor.py`, #3):** Restored the `rh_stream` entry in `Supervisor._entry()` (dropped during Release 28 Kalshi cleanup) and added regression coverage verifying every worker in `WORKERS` resolves cleanly.
- **Brain viewer crash resilience (`fly_trader/brain/activity.py`, `fly_trader/ui/api/brain.py`):** Added `fsync` when writing per-minute activity frames and skipped corrupt `.npz` frames in the brain viewer instead of failing the panel.
- **Solana startup reconcile & fallback live status (`fly_trader/markets.py`, `fly_trader/execution/worker.py`, `fly_trader/agent/live_mirror.py`, `fly_trader/ui/state.py`, `fly_trader/ui/api/overview.py`):** Extracted canonical `SOL_VERIFIED_FILL_METHODS` (accepting `manual_tx` verified fills) and `SOL_INFLIGHT_ORDER_STATUSES` so verified manual recovery fills do not trigger false startup entry pauses; displayed fallback live fly status as Live when the selector is waiting for a model.

### Added

- **Per-minute fly brain activity on every memecoin chain (`fly_trader/agent/fly_session.py`, `fly_trader/ops/reset.py`, `fly_trader/ui/api/brain.py`, `console/src/brain/`):** Recorded and displayed per-chain 3D brain activity frames across Solana, Robinhood Chain, and Elysium.
- **Console update & rebuild/recreate status (`console/src/context.tsx`, `console/src/components/Layout.tsx`, #4):** Wired `meta.update` into the header version strip and top callouts so Docker installs see when an update is downloading, deferred, failed, or requires `docker compose up -d --build` / `docker compose up -d --force-recreate fly`.
- **Dexscreener token links (`fly_trader/ops/wallets.py`, `fly_trader/ui/state.py`, `fly_trader/ui/api/{inspector,overview,trades}.py`, `console/src/{fly/Inspector,pages/Overview,pages/Trades}.tsx`, #5):** Added canonical `wallets.dexscreener()` URLs (`solana`, `robinhood` mainnet, `elysium`) opening in a new browser tab from the Token Inspector header, Overview tables, and Trades views.
- **Position current/exit value in native units (`fly_trader/ops/book_stats.py`, `fly_trader/ui/api/{inspector,overview,trades}.py`, `console/src/{fly/Inspector,pages/Overview,pages/Trades}.tsx`, #7):** Added canonical `book_stats.position_metrics()` (partial-exit safe via `initial_cost_sol`) and displayed current/exit value in SOL/ETH/HYPE alongside cost, P&L, and return on Overview Open Positions, Trades Closed, and Token Inspector Positions (including marked gross P&L for open positions).

## 2026-12-30, release 37: Standalone launcher CI test fix

### Fixed

- **Standalone launcher CI test isolation (`launcher/tests/test_launcher.py`):** Parsed `SECRET_ENV_NAMES` from `fly_trader/config.py` via stdlib `ast` instead of importing `fly_trader.config`, so the standalone macOS and Windows launcher CI builds (`pip install -e ".[dev]"` in `launcher/`) run without requiring `fly_trader` installed while still enforcing `SECRET_ENV_NAMES <= env_file.SECRET_KEYS`.

## 2026-12-30, release 36: Full-codebase audit hardening, EVM/RH consolidation & multi-chain console fixes

### Upgrading

- **Docker / self-hosted installs (infra + code change):** Updates `deploy/fly_update.py`, `docker/bootstrap.sh`, and `docker/entrypoint.sh`, so host updaters require manual approval before applying Release 36 (`sudo python3 /usr/local/lib/fly/fly_update.py approve 36`).
- **Database Migration 19 (automatic & idempotent):** `apply_schema()` adds immutable `positions.initial_cost_sol` (backfilled from `cost_sol` with finite CHECK constraints) and `kalshi_orders.booked_fill_count` (backfilled). No manual SQL is required.
- **Fresh-install anti-downgrade floor:** Tracked `release/min_release.json` enforces a minimum `seq` and `created_at` floor on fresh installs and containers without prior state.
- **Checkpoint continuity:** All model/data version constants (`SELECTOR_VERSIONS`, `FLY_VERSIONS`, `RULES_DATA_VERSION`, `HL_FLY_VERSION`) remain unchanged; `hl/fly.py` cleanly strips legacy unused `eff_rows`/`eff_norm.*`/`dec.*`/`heads.*` checkpoint keys on load.

### Fixed

- **Solana execution, crash recovery & live-first latency (`fly_trader/execution/{broker_live,worker,ledger}.py`, `fly_trader/signer/{client,core,ledger,policy}.py`, `fly_trader/agent/{fly_live,live_mirror,crash_exit,fly_session,rh_mr_session,minute_engine}.py`, `fly_trader/ops/book_stats.py`):**
  - Persisted `orders.status = 'confirming'` between `await_confirmation` and atomic Step 3 booking (`book_fill` + position open/close), closing the post-confirm crash window in `reconcile_startup`, `_unsettled_buy_mints`, and `withdraw`.
  - Removed the process-wide `LocalSigner.lock` across blocking RPC/simulation/price/`close_atas` I/O (raising `signer/core._IO` to 12 workers), exempted risk-reducing SELLs from `swaps_per_min` caps, and mapped benign favorable-move `onchain_min < min_sim_floor` rejections to retryable `code="in_flight"`.
  - Unblocked `ExecutionWorker.busy` and Postgres transactions during `fly_live.idle()` and `_mark()`, moved `RhMrBook` (`live_rh_spot`) live exits/entries into `live_phase` with `ENTRY_MAX_LAG_S` parity and finite mark guards, and aggregated multi-book highs in `crash_exit.Watch._refresh()`.
  - Fixed 10× partial-exit return inflation in `ops/book_stats.py:closed_summary()` and `agent/handover.py` via immutable `positions.initial_cost_sol`.
- **Hyperliquid Perps & Spot (`fly_trader/hl/{engine,router,rules_engine,fly,fly_replay,fly_session,validation,recorder,reconciler,alpha,ensemble}.py`, `fly_trader/hl_spot/{stream,mr_session,mr_1h}.py`):**
  - Enforced strict exits-only mode when `HL_LIVE_ENABLED=0` on `live_hl_v2`: rejects risk-increasing entries (`ok=False`), permits real exchange `reduce_only=True` stops/closes/cancels/flattens, and never falls back to shadow simulation.
  - Added `isSnapshot` guard to `userFundings` and unified WS/REST funding deduplication onto a canonical key (eliminating zero-hash PK collisions and double-counting).
  - Hardened live/shadow execution: same-side flip `liq_px` check, per-book `cloid` isolation (`CrossBookCloidError`), synthetic `http:{cloid}` fill reconciliation with `exchange_qty`, main-loop `_shadow_trade_queue` and deferred reconnect drain, bar-aligned `Alo` TTL + unchanged-bar guards, `hl.reset_kill` `day_start_eq` rebasing, and locked atomic `DailyParquetRecorder` writes.
  - Fixed backtest/quant soundness: deferred same-bar maker TP1/TP2 triggers to `gi > entry_gi`, aligned TP1/TP2 to taker IOC, added maintenance-margin liquidation & `equity >= 0` flooring, exact quadratic `solve_cvar99_weight`, PSD `effective_trial_count`, canonical CAGR `cagr_calmar`, shared `cpcv_pbo_from_returns`, lockup-gated replay dopamine tagging, `HLFlyModel.score_batch` `teacher_prior` parity, `bank.decay_to(now)` before `predict()`, and `aggfunc="mean"` funding/premium resampling.
  - Buffered forming HL Spot WS `candles_{tf}` ticks until next-bucket rollover on the same continuous WS session and fixed non-sticky `hl_spot` runtime overrides (`max_positions`, `risk_budget`, `top_n`, `min_vol24_usd`, and `hourly.order_usd`).
- **EVM, Robinhood Chain & Elysium (`fly_trader/evm/*.py`, `fly_trader/rh/*.py`, `fly_trader/ely/__init__.py`):**
  - Added two-leg fallback on `KyberError` in `EvmExecutor._sell`, floored `_buy` quotes, fixed reorg cleanup/accounting (preserving partial `realized_sol`, clearing `fee_at`/`exit_decision_id`, cleaning orphaned v4 tables/caches), prevented cancel double-bumps and premature `'replaced'` status, fixed `RhSpotLiveMirror` savepoint hygiene, defaulted `rh/univ4.pool_key` hooks to `ZERO`, hardened honeypot/tax probes and RPC batch retry/429 handling, and aligned RH 1h MR entry/embargo bounds.
- **Brain, training & ingest (`fly_trader/brain/{plastic,connectome,pathways,activity}.py`, `fly_trader/train/*.py`, `fly_trader/ingest/*.py`, `stream_relay/relay.py`):**
  - Restored 3-tier candidate ranking parity in `strategies.decide()`, enforced `Score.__post_init__` gate validation, forwarded `return_cap` in `fly_calibrate`/`strategies`, purged `train_fly` validation splits per-row via `ds.label_ts`, tracked per-strategy `_base_alphas` + `decay_to(now)` in `PlasticBank`, and isolated malformed blocks/events in `stream_relay`, `pumpstream`, `relay_feed`, and `replay_pull`.
  - Fixed `pipeline.py` fresh-state re-reads and shutdown responsiveness, `helius_feed` round-robin rotation & migrate-before-trade ordering, `corpus_meta` non-positive price guard, `connectome` local `scale.json` + SHA-256 verification, and `corpus_features` atomic promote-before-commit.
- **Console UI, safety & single source of truth (`fly_trader/ui/`, `console/src/`):**
  - Fixed `hl.flatten` so explicit paper books (`shadow_hl_v2`, etc.) never escalate to live exchange liquidation and stranded `live_hl_v2` positions can be flattened in exits-only mode (`allow_live_exit_only=True`); removed render-phase `setBook` and let backend live defaults win automatically on `Hyperliquid` and `SpotTrades`.
  - Routed both `overview.sell_now` and `safety.network_trading(..., liquidate=True)` through one shared live-sell guard (`runs_elsewhere` + `_SELL_INFLIGHT`) and drained `live_first.stop_mirrors()` on shutdown.
  - Excluded Spot books from `overview.hours` and enforced `status == 'closed'` (`CLOSED_FILTER`), matched all chain `*_enter`/`*_add`/`*_exit` kinds dynamically in `trades.decisions`, wired EVM live fills (`live_rh`, `live_ely`, `live_rh_spot`) into Notifications, `/trades` Fills, and Inspector, made `BrainPanel` and `brain.memecoin` (+ `/api/brain/{activity,neuron}`) chain-aware without mixing Solana frames into RH/Elysium, fixed `StatusStrip` to render `RH Spot` and `HL Spot` rows, aligned `safety.live_books` and `spot._hl_paper_book_summary` to authoritative position counts & rebase peaks, marked active fly bootstraps `"in use"` in `model.history`, and allowed `style-src 'self' 'unsafe-inline'` in CSP for `DataTable.print()` and `NOT_BUILT`.
- **Ops, self-update trust chain, launcher & retired Kalshi hardening (`deploy/fly_update.py`, `fly_trader/ops/*.py`, `launcher/`, `docker/`, `install.sh`, `tools/`, `fly_trader/kalshi/*.py`):**
  - Enforced fresh-install anti-downgrade floor (`release/min_release.json`), pinned HF signer keys (`data/hf_trusted_signers`), verified key rotations against previous `allowed_signers`, fixed `autoupdate.boot()` cached-release fallback and transient `reinstall()` bad-marking, preserved omitted per-chain pins in `ops/release.py:apply_pins()`, fixed `docker/entrypoint.sh` case-insensitive `AUTO_UPDATE` parsing and `bootstrap.sh` validation ordering, raised trading-worker stop grace (`120s`, `allow_sigkill=False`), preserved `rh_mr` runs and chain-scoped `fly_rollbacks` in `ops/reset.py`, hardened `install.sh`, fixed launcher rebuild/safety-guard/clone-timeout/redaction bugs, and hardened remaining retired Kalshi code (`booked_fill_count`, short WAL commits, Kelly fraction, crossed-book rejection, `COALESCE(m.settlement_ts, c.settled_ts)`, `model_io` containment).

### Changed & removed

- **Consolidated drifted `rh/*` clones into `evm/*` (`fly_trader/evm/`, `fly_trader/rh/`):** Collapsed 14 duplicated `rh/*` modules into thin shims over `evm/*` via `PonsAdapter` + `lp_col` (~700 net production LOC removed).
- **Removed unwired legacy modules & retired Kalshi UI surface:** Deleted unwired `fly_trader/hl/intraday.py` (935 LOC, `hl-train-intraday`), orphaned `tools/vendor_kalshi.py`, dead `kalshi/live.py:_record_order`, unused `HLFlyNet` decoder layers (`eff_norm`/`dec`/`heads`), and unreachable retired Kalshi UI routes/panels (`brain.flies`, `inspector.market`, `safety.kalshi_account`, `safety.reset_kalshi_fly`, `kalshi_state`/`kalshi_widgets`, `BrainPanel` `variant="flies"`).

## 2026-12-28 – 2026-12-30, releases 32–35: Spot trading, connectome v2 migration, UI polish & hardening

- **Spot trading & Perps UI (`fly_trader/rh/mr_1h.py`, `fly_trader/hl_spot/`, `fly_trader/ui/api/spot.py`, `console/src/`):** Added Spot navigation, RH Spot 1h MR execution & training-wheels guards, HL Spot MTF Top-12 selector, Spot wallet management on Safety, and Hyperliquid Perps relabeling.
- **Reliability & hardening (`fly_trader/hl/`, `fly_trader/evm/`, `fly_trader/brain/`, `fly_trader/ui/`, `tools/publish_release.py`):** Populated EVM `Prefetch` block hashes from HyperSync to stop false reorg loops, added Hyperliquid WS idle/silence watchdogs and reconnect deferral, added verified connectome v1→v2 migration, aligned restored pending-tag weights to `y.device` on ROCm/CUDA/MPS, statically bundled chart CSS under strict CSP, polished charts/gauges/tables/status strip/form IDs, and hardened `publish_release.py` with leak, fast-forward ancestry, and SHA-256 gates.
- **Single source of truth for UI stats & tie-retention consistency (`fly_trader/ops/book_stats.py`, `fly_trader/agent/handover.py`, `fly_trader/ui/api/{overview,trades,rh,inspector}.py`, `fly_trader/ops/wallets.py`, `console/src/pages/Overview.tsx`, `CLAUDE.md`):**
  - Added canonical `fly_trader/ops/book_stats.py` (`CLOSED_FILTER`, `latest_mark()`, `open_summary()`, `closed_summary()`, `money_summary()`) and wired `overview.summary`, `trades.summary`, `trades.closed`, `rh.wallet`, `ely.wallet`, and `wallets._positions` through it so open counts, exposure, win rate, realized P&L, and `pnl_since_start` never diverge across pages.
  - Added `handover.tally_book()`, `daily_pnl()` (adding `cost_sol > 0` so `sum(daily) == pnl`), and `race_context()`, wiring both `overview.race` and `overview.achievements` to the exact same race window and tallies (dropping `overview.race`'s stale `wealth_marks` race-start fallback).
  - Fixed `handover.evaluate()` so an incumbent holding the seat inside the `0.25 pp` tie band reports `beats_ok=True` (`tie holds seat`, matching `lead="fly"` instead of showing red `PENDING` under green `SEAT HELD`). Added `Seat held · at risk` badge when an incumbent falls behind beyond the tie band.
  - Documented the permanent single-source-of-truth rule in `CLAUDE.md`.
- **Overview `Fly Achievements` gate box & `HANDOVER_MIN_RACE_DAYS` (`console/src/pages/Overview.tsx`, `console/src/theme/brand.css`, `fly_trader/ui/api/overview.py`, `fly_trader/agent/handover.py`, `fly_trader/config.py`, `fly_trader/agent/fly_session.py`):**
  - Added a full-width `Fly Achievements` card directly above `In plain words` and `Win rate` displaying red/green Boxicons status tiles (`bx-check-circle` / `bx-x-circle`) for every seat-eligibility gate, plus a header badge and review timing.
  - Extracted shared `SEAT_TIE`, `chain_passed()`, `window_since()`, `tally_books()`, and `evaluate()` helpers into `fly_trader/agent/handover.py` without importing `torch` at module load time.
  - Split `HANDOVER_MIN_RACE_DAYS` (default `1.0`, 24 h) from rolling `HANDOVER_DAYS` (default `14`), preserving `window_from` when shortened.

## 2026-12-27, release 31: OOTB App Console, EVM -32005 fix, Jupiter rate-limit pacing & doctor/autoupdate

### Upgrading

- **Docker installs (infra + code change):** This release updates `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `docker/entrypoint.sh`, and `docker/compose.volumes.yml`, so self-hosted updaters (`deploy/fly_update.py`) hold it until approved (`sudo python3 /usr/local/lib/fly/fly_update.py approve 31`) and rebuild the image. No models or seed rows changed. Running containers with the new `autoupdate.py` status feed report `RESTART REQUIRED` in the dashboard and desktop App Console when an infra change needs a rebuild/recreate.
- **Jupiter tuning:** `JUPITER_TOKENS_RPS` now defaults to `1.0` for background `discover` refreshes (keeping live swap `JUPITER_RPS` at `8.0`). Add `JUPITER_TOKENS_RPS` / `STATS_REFRESH_S` to `.env` if you still hit `429`s on a free key, then run `docker compose up -d --force-recreate fly`.

### Fixed

- **EVM `-32005` / `max block range` infinite loop (`fly_trader/evm/index.py`, `fly_trader/evm/scan.py`, `fly_trader/rh/index.py`, GitHub #1):**
  - Added shared `split_log_range()` recognizing `"-32005"`, `"max block range"`, `"block range"`, `"range too large"`, and `"exceeds max"` alongside existing log-count/timeout errors. When an RPC reports `max block range N` (`0 < N < span`), `_get_logs()` chunks directly to `N`-block spans instead of repeatedly failing while halving (and halves as an off-by-one fallback when `cap == span`).
  - Converted `_get_logs()` to an iterative LIFO stack returning logs in ascending block order, and passed `max_span=scan.MAX_RANGE` (`10_000`) off HyperSync in `_backfill_curve()` and `apply_v4()`'s `Transfer` fetch to prevent guaranteed failing round-trips.
  - Lowered non-HyperSync `evm/scan.MAX_RANGE` from `20_000` to `10_000` so adaptive `grow()` stops walking back past `rpc.montramarkets.xyz`'s cap (`MAX_RANGE_FAST` remains `200_000`). Reused `split_log_range()` in `rh/index.py`.
- **Jupiter `token_stats` 429 burst & blind retry handling (`fly_trader/chain/jupiter_tokens.py`, `fly_trader/chain/jupiter_swap.py`, `fly_trader/ingest/discovery.py`, GitHub #2):**
  - Added shared `retry_after_s()` parsing numeric/HTTP-date `Retry-After` and delta/epoch `x-ratelimit-reset` headers (clamped to `[0.5, 60.0]`s; `[0.5, 15.0]`s on swaps), falling back to exponential backoff (`2s, 4s, 8s, 16s`).
  - Defaulted `JupiterTokens` to `burst=1` (spaces background chunks instead of firing 8 requests simultaneously), re-acquired the token bucket on every retry, bumped to `retries=4` without a wasted sleep after the final attempt, and scrubbed `err`.
  - Logged scrubbed `type(e).__name__: message` in `discover`'s `log.exception` summary line so UI log tables show the actual HTTP status/reason. Kept `refresh_stats()` atomic per cycle.
- **Windows App Console CI & runtime polish (`launcher/`):** Fixed hardcoded POSIX `:` in `test_ensure_cli_path_augments_minimal_gui_path` (`os.pathsep`), parsed the actual `VERSION` column of `wsl -l -v` (preventing `Ubuntu-24.04` on WSL 1 from falsely passing), added standard Windows Docker Desktop / Git paths to `ensure_cli_path()`, and passed `CREATE_NO_WINDOW` to `icacls` in `harden_permissions()`.

### Added & improved

- **EVM public-RPC startup warning (`fly_trader/evm/stream.py`):** Logs one clear warning on startup when running without `ENVIO_API_TOKEN` or `*_RPC_URL_LOGS` explaining that indexing chunks at `<=10000` blocks and backfills slowly, and noting `ELY_ENABLED=0` or `ENVIO_API_TOKEN`.
- **Dedicated `JUPITER_TOKENS_RPS` config (`fly_trader/config.py`, `.env.example`):** Defaults to `1.0` for background token stats refreshes without slowing down live swaps (`JUPITER_RPS=8.0`). Documented `JUPITER_TOKENS_RPS`, `JUPITER_RPS`, and `STATS_REFRESH_S` in `.env.example` (comments on their own lines for Docker Compose).
- **Out-of-the-box onboarding, doctor CLI & update banner (`fly_trader/ops/doctor.py`, `fly_trader/ops/autoupdate.py`, `docker/`, `install.sh`, `docs/SETUP_GUIDE.md`):**
  - Added `fly-trader doctor` and `check-restart-safety` (covering open live/paper positions and in-flight orders/txs across Solana, RH, Elysium, and Hyperliquid) plus `0600` key file permissions in `rh/smoke.py` and `evm/smoke.py`.
  - Added container `infra_digest` tracking (`/etc/fly-image-infra-digest`, `data/autoupdate_status.json`, `/api/topic/meta["update"]`), `docker/entrypoint.sh`, `docker/compose.volumes.yml`, and opt-in `RH_ENABLED`/`ELY_ENABLED` defaults (`0`) in `docker-compose.yml` and `install.sh`.
- **Native desktop tray App Console (`launcher/`, PySide6-Essentials, no Chromium):**
  - Added prerequisite gate with clickable download links, `RepoSetupDialog` with live monotonic `git clone --progress` percentage, per-key `Help` guides, FlyWire brain app/tray icon, one-time `WelcomeGuideDialog` (App Console vs. Dashboard), inode-safe `.env` editor (`0600` POSIX / `icacls` Windows), 60-minute open-position restart guard, and GitHub Actions release workflow (`.github/workflows/launcher-build.yml`, macOS signing/notarization support, `v0.1.0` assets).

## 2026-12-26, release 30: Console UI re-skin

### Upgrading

- **Nothing to do on a Docker install:** its updater stages this release and holds it 24 h (code change) unless approved sooner (`sudo python3 /usr/local/lib/fly/fly_update.py approve 30`). No trading logic, models, or settings changed.

### Changed

- **Operator console re-skin (`console/`, `fly_trader/ui/static/console/`):** Updated the dashboard palette, flat surfaces (`#0b0a10` / `#131119` / `#1b1825` / `#241f33` with `2px` rules and faint violet grid), typography (`Space Grotesk`, `Inter`, `IBM Plex Mono` with tabular numerals), chart palettes, and uniform square `0px` corners across panels, widgets, badges, buttons, inputs, tables, modals, drawers, and bars to match the website. Layout, routes, and behavior are unchanged.

## 2026-12-26, release 29: Solana live farm veto, trainer low-RAM overhaul, Hyperliquid v2.0, RH StrategyRotator & reliability

### Upgrading

- **Nothing to do on a Docker install:** its updater stages this release and holds it 24 h (code change) unless approved sooner (`sudo python3 /usr/local/lib/fly/fly_update.py approve 29`). All new trading switches (`SOL_FARM_VETO_LIVE`, `SOL_FARM_GUARD`, `RH_ROTATOR_LIVE`, `HL_LIVE_ENABLED`) default to `false`.

### Added & improved

- **Decoupled live-only Solana farm veto (`SOL_FARM_VETO_LIVE`, default `false`):** Blocks causal `train/flow.is_pump_farm` entries in `MinuteEngine.eligible` (with WSOL-filtered `corpus_meta.rq0` fallback when `pump_minutes` has no positive bar) without altering `data_version("sol")`, `in_universe`, or trained selectors.
  - **Total farm-filter coverage (`creator_heavy` + `in_universe` + `SOL_FARM_VETO_LIVE`):** across the 180-day blind OOS Solana holdout (`2026-06-29..2026-12-25`, `40.5M` raw eligible rows, `12.5M` / `30.85%` farm-flagged), `creator_heavy` blocks `98.06%` of farm rows (Aug–Sep chunk: `3.09M / 3.15M`), `in_universe` leaves `1.13%` surviving, and `SOL_FARM_VETO_LIVE` removes an additional `144,050` rows (`0.97%` of `in_universe`), catching `7/7` remaining `self_pump_young` trades (`-99.8%`, `-55.4%`, net `-0.70u`, `PF 0.67`; overall blind OOS `954` trades, PF `1.546`, `+69.12u`, `58` r50 / `11` r80, `t = +4.21`; `500–1k SOL` bucket `+1.40%` PF `1.07` → `+9.19%` PF `1.66`).
  - Opt-in `SOL_FARM_GUARD` (`train + live`, default `false`) stays off by default after 180d blind retraining showed greedy walk-forward branch instability (`PF 1.402`, `+56.81u`, fixed-5% max DD `40.6%` vs `20.1%`).
- **On-chain USD base pricing (`rh_base_prices` / `ely_base_prices`):** Shared `usd_from_native()` and `stable_native_px()` helpers populate `price_usd` from each chain's live stablecoin mark (`NULL` when stale or unavailable).
- **Two-pass `decisions.build()` cuts 239-day Solana peak RAM from `76.0 GiB` (+`23 GiB` swap) to `27.6 GiB` (`0 GiB` swap):** Pass 1 loads only the 7 label/eligibility columns with `int32` mint codes (`~5 GB` for `101M` raw rows) and drops ineligible rows before Pass 2 streams each day's features straight into preallocated `float32` `X` (`282.8s` for `51.1M` eligible rows, `0.000e+00` bit-identical to prior build).
- **Robinhood Chain causal `StrategyRotator` (paper-first):** Added RH-only adaptive strategy stake rotator (`RH_ROTATOR_LIVE=false` default for live wallet; `sol`/`ely` disabled).
- **Hyperliquid perpetuals v2.0 execution contract (`HL_LIVE_ENABLED=false` default):** Replaced the 3-track perp system with the unified v2.0 execution contract (`fly_trader/hl`), CPCV/Ridge/4h-funding replay and live parity, `hl-v2-3` through `hl-v2-7` (`adapt_full3s_2x` causal adaptive 3-sleeve portfolio), and live-gated shadow model loading.
- **RPC failover, dead-bag write-off & UI clarity:** Added slot-coherent RPC failover, transient 429 handling, confirmed tx-delta fill fallback, premature dead-bag write-off guards, live positions remaining visible when runner stops, transient DB timeout survival, standalone `train-worker` isolation with cgroup guard and advisory lock, and clearer "already held" vs blocked/not-taken UI badges.

### Fixed

- `strategies._cache_path` now includes `dv.get("farm_guard")` so toggling `SOL_FARM_GUARD` cannot reuse stale walk-forward `.npy` caches.
- `flow.mature_farm_flags_for_rows` now tracks `rq_first` strictly causally per minute (no intra-day forward peek) and keeps a full 3h `WINDOW_S` tail across midnight and sparse days, matching `FlowWindow`.
- Removed hardcoded worktree path assertion from `tests/test_rh_strategy_rotator.py`.

## 2026-12-21, release 28: Kalshi prediction markets retired

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour. Solana, Robinhood Chain, and Elysium trading and models are unchanged.

### Deprecated & removed from runtime

- **Officially deprecated and retired Kalshi prediction markets.** Research and live trading showed no algorithmic edge on Kalshi prediction markets. The `fly_trader/kalshi` package and historical DB tables stay in the repository for reference, while all runtime paths are disabled:
  - `config.KALSHI_DEPRECATED = True`, `config.KALSHI_ENABLED = False`, and live switches (`KALSHI_LIVE_ENABLED`, `KALSHI_TAKER_LIVE`, `KALSHI_MAKER_LIVE`) hardcoded `False`.
  - Removed all `kalshi_*` workers from `ops/supervisor.py` and `ops/procs.py`.
  - Removed Kalshi navigation, routes, status strip row, Safety account/reset controls, ticker entries, search results, and Logs titles from the console dashboard.
  - Guarded deprecated Kalshi worker entry points, subaccount/funding helpers, and `tools/kalshi_*.sh` scripts so they refuse to run.

## 2026-12-05, release 25: Per-network drawdown halt controls on Safety and paper-book peak re-basing

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour. The models are unchanged from release 24 (selector `#1507` and autonomous `K=6` fly `#1530`).

### Safety & rails

- **Per-network drawdown halt controls on the Safety page (Solana, Robinhood Chain, Kalshi).** Each network's Drawdown halt card now provides:
  - **Un-halt fly** button to clear active drawdown halts (paper book halts and drawdown-tripped live kill switches) on that network and re-base peaks at current wealth.
  - **Per-network drawdown halt threshold (`1%–99%`)** stored in `ui_settings` (`drawdown_sol`, `drawdown_rh`, `drawdown_kalshi`), applied immediately to live and paper books without restarting, with a **Reset default** link back to `.env`.
  - **Ignore drawdown halt** checkbox to disable drawdown halts completely for that network (clearing active drawdown halts while keeping execution circuit breakers and manual entry pauses intact; unchecking re-enables protection and re-bases peaks).
- **Fixed paper-book and Kalshi live peak re-basing.** Clearing a paper book's drawdown halt (`clear_book_halt` / `unhalt_drawdown`) or Kalshi's live kill switch now filters `wealth_marks` by the rebase timestamp so books genuinely re-base at current wealth instead of re-halting on the next minute.

## 2026-12-05, release 24: Autonomous K=6 connectome fly, per-chain plasticity & selectors, and refreshed models

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour and applies the new models automatically.
- **New models shipped:** selector `#1507` (deployed for both Solana and Robinhood Chain), autonomous `K=6` connectome fly `#1530` (`flynet-4-auton`), and the `2026-12-06.parquet` wallet-skill table.

### Multi-chain & per-chain models

- **Independent per-chain model architecture, versioning, and rolling training windows.** Every enabled chain (`sol`,
  `rh`, `ely`, and any future market in `markets.MARKETS`) now trains, versions, replays, and serves its own selector,
  `FlyNet` bootstrap, and replay verdict strictly on its own rows and curve — never pooled across chains.
  - **Per-chain version registries:** `selector.SELECTOR_VERSIONS`, `selector.UNIVERSE_VERSIONS`, and
    `fly_selector.FLY_VERSIONS` isolate version bumps per chain so retiring or tuning one chain never invalidates another
    chain's snapshots, replay verdicts, or walk-forward caches (`strategies._cache_path` no longer folds Solana's
    `AGG_VERSION` into RH or Elysium cache keys). `tools/publish_release.py` records per-chain `selector_versions` and
    `fly_versions` in `release.json`.
  - **Per-chain rolling walk-forward lookback, hold floor, and PF bar:** `SOL_TRAIN_DAYS` (default `120` days),
    `RH_TRAIN_DAYS` (`0` = full history), and `ELY_TRAIN_DAYS` (`0`) wired through `MarketSpec.train_days()` into
    `selector`, `fly_selector`, and `fly_replay`. For chains with a rolling window, `selector._train_chain` loads
    `train_win + ROLLING_WF_EVAL_DAYS (98) + HOLDOUT_DAYS (21)` days and sets `ds.train_window_days` so `wf_regress`,
    `wf_classify`, `fit_stack`, and `fit_keep` evaluate `SEL`, `EV`, blind holdout, and final deployment on the exact
    same trailing `W`-day rolling window (eliminating 21-day warmup starvation on `SEL` without polluting recent blocks
    with stale early history; separate rolling cache keys preserve expanding caches on RH/ELY/Kalshi). Added per-chain
    hold floors (`SOL_MIN_HOLD_MIN=180`, `MarketSpec.min_hold_min()`) and per-chain PF bars (`SOL_PF_MIN=1.20`,
    `MarketSpec.pf_min()`, leaving RH and ELY at strict `1.30`), exposed alongside `train_days` in `ui/api/model.py`.
  - **Per-strategy feature-group decoupling, `whale_capitulation`, & risk-adjusted Kelly combination:** Registered
    `whale_capitulation` (`ret_1m <= -0.005`, `top_sell_share_1m >= 0.75`, `insider_sell_share_1m == 0`, holds
    `(180, 240)`) in `strategies.REGISTRY`. Decoupled feature selection in `strategies.fit_stack` so every strategy
    independently runs greedy input-group selection on its own candidates and carries its own `cols` and `groups`
    through `final_models`, live `decide_all`, `selector.py` metrics, and `pipeline._strategy_signature` (while
    `stack.cols` / `stack.groups` carry the union across surviving strategies for `dump veto` and `fail_closed`).
    Updated memecoin strategy `combination` in `strategies.fit_stack` to require full selection-half deployability
    (`s_full.base_ok`, preventing books that clear only the 28-day tail from failing the final deploy gate) and rank
    subsets by capital-constrained Kelly Calmar (`_book_growth`: compounded bankroll `log_growth / max(max_dd, 5%)`
    under each chain's `kelly_fraction`, `max_position_fraction`, and concurrent cash lockup) instead of flat-stake
    trade-count sum (`n * mean`). Validated Solana rolling-120d selector `#1792` (`capitulation` 240m, `base + rug + flow`,
    `P(clean)` Kelly sizing: `SEL` PF `1.68` / `EV` PF `1.52` `+6.07%` / 21d blind holdout `90` trades, PF `1.38`,
    `+4.40%` vs `-3.96%` random).
  - **`ev_tb` parity in fly bootstrap and replay:** `fly_replay.run` and `fly_selector.main` now pass `tb_holds=TB_HOLDS`
    to `decisions.build`, matching `selector.py` and `matched_pair.py`.
- **Subprocess-isolated 14-day slow loop (`train/pipeline.py`).** `TRAIN_INTERVAL_DAYS` (default `14`) replaces the
  7-day cadence and keeps refreshing per-chain selectors even after handover so the 14-day seat review always races the
  plastic fly against a current rolling selector. Each chain runs `train-selector` (and `train-fly-selector` when
  triggered) in an isolated low-priority background subprocess (`TRAIN_SUBPROCESS_NICE=10`, logged to
  `logs/train_slow_<chain>.log`) so live trading never pauses or contends on the GIL, with an external-training overlap
  guard (`_external_training_pids`) that defers cleanly via `NotReady` if a CLI training run is already active. FlyNet
  re-bootstrapping is strictly event-driven: only when missing, operator/governance requested, the deployed selector's
  per-strategy/hold/feature/veto signature changed, or the selector won back the seat in review.

### Trading & safety

- **Live trading ON by default with the selector in the live seat; plastic fly earns its seat via handover.**
  - **Live-by-default whenever a wallet is configured & funded (`config.py`, `runner.py`, `safety.py`, `kalshi/stream.py`):**
    `LIVE_ENABLED`, `RH_LIVE_ENABLED`, `ELY_LIVE_ENABLED`, `KALSHI_LIVE_ENABLED`, and `LIVE_WITHOUT_HANDOVER` now all
    default to `True` (with sane `CAPITAL_SOL=5.0`, `MAX_POSITION_SOL=0.1` defaults matching RH/ELY/Kalshi): if a
    chain's wallet is configured and funded, it trades live automatically unless and until the operator turns it off
    (via the Safety page `Stop` button or setting `<CHAIN>_LIVE_ENABLED=0`). Unconfigured or unfunded wallets stay in
    paper cleanly without error noise. `runner._main` now enables live whenever any enabled chain has live enabled (so
    turning off Solana never disables RH/Elysium), `safety.py` decouples RH/ELY live status from Solana's `LIVE_ENABLED`,
    and `kalshi/stream.py` gates private WS channels on `KALSHI_SUBACCOUNT > 0 and KALSHI_LIVE_ENABLED`.
  - **Seat-driven live ownership (`minute_engine.py`, `fly_session.py`, `selector_session.py`):**
    `minute_engine.sync_live_owners` binds `LIVE` strictly to the actual seat holder (`agent/handover.py`) per chain
    and re-syncs atomically after every `paper_phase`: the chain's primary `SelectorBook` runs in `live_phase` by
    default (zero 139k-neuron connectome delay ahead of live orders and zero duplicate `paper_selector` beats/decisions),
    while any admitted `FlyBook` runs in `paper_phase` (booking `paper_fly`, learning, calibrating, and running 24h
    `_handover_check` against `paper_selector`) until it wins the 14-day handover race. Once a fly earns handover,
    `FlyBook` atomically takes `live_phase` and `SelectorBook` drops to `paper_phase`; if the selector wins the seat
    back in review or if no fly qualifies on current definitions (`admit_books` automatically clears stale handovers),
    live ownership returns immediately to `SelectorBook`. `RisingBook` remains paper-only.
  - **Principled selector-in-seat releases (`tools/make_seed.py`, `ops/release.py`):** `make_seed.py` and
    `apply_release` now require and strictly verify every enabled chain's deployable selector (`model_io.check_file`,
    `selector.is_deployable`, `selector.chain_verdict`), while shipping and strictly verifying per-chain `fly_selector`
    + passed `fly_replay` verdicts whenever a chain has a passing pair (never blocking a selector-in-seat release on an
    unqualified fly, and never shipping an unverified fly). For chains shipping selector-in-seat without a fly,
    `apply_release` clears any stale `replay_key` and stale `handover` from retired definitions so upgraded servers
    hand the live seat cleanly to the new selector.
  - **Dashboard & pipeline alignment (`ui/state.py`, `ui/api/{overview,safety,processes}.py`, `train/pipeline.py`, `tools/restart_console.sh`):**
    Overview widgets now show `Seat: Selector holds it` (`default · fly must earn it`) and `Money: Live · selector #<id>`
    whenever the selector holds the seat (switching to `Fly holds it` / `fly #<id>` after handover), Overview narrative
    and Safety/Processes copy accurately describe selector-in-seat-by-default, `pipeline._seat_review` now reads
    `handover.last_review` cleanly (fixing a latent `handover.review_key` `AttributeError`), and added
    `tools/restart_console.sh` (auto-detects the running console PID, drains gracefully via `SIGTERM`, forces native
    `arm64` on Apple Silicon, and blocks proxied shells).
- **Live `SelectorBook` execution (`minute_engine.live_phase`, `live_mirror`).** `SelectorBook` uses the same live-first
  split (`plan_minute` → `live_first.mirror().minute()` before paper booking), `live_phase` fires `_take_profits`
  whenever a chain's live mirror exists, and `live_mirror._retry_over` checks both `mirror_book` and `selector_book`.
- **Per-network emergency Start / Stop controls on the Safety page (`safety.network_trading`).** Added a top-level
  **Network trading controls** strip above Wallets (plus matching header `Stop` / `Start` actions on each circuit card)
  allowing immediate emergency stops per network (Solana, Robinhood Chain, Elysium, Kalshi) with an opt-in checkbox to
  immediately market-exit open live positions via `live_first.sell_now`. Re-enabling entries never silently overrides an
  automated kill switch or tripped circuit breaker.
- **Funded live wallets stay visible during model/replay transitions.** `ui/state.py` separates `live_money` (actively
  placing new live entries) from `live_wallet` (funded live wallet or open live positions), keeping Overview, Trades, and
  `Sell Now` on the real wallet book with clear `Live · warming up`, `Live · exits only`, or `Live · paused` states
  instead of falling back to paper books. `SelectorBook.write_startup_status()` eliminates stale/exits-only flashes
  during the ~2-minute post-restart warm-up.

### Console

- **Per-chain model version visibility.** Top-bar `VersionStrip` always labels per chain (`SOL` / `RH` / `ELY`) with SHA
  and definition version tag (`per-chain-1`, `flynet-5-per-chain`, etc.). The **Model & training** page now shows a
  per-chain definition bar (selector, fly, plasticity, universe, rolling window), wires the chain picker into every panel
  (`Model at work`, `Slow-loop retraining`, `Day-by-day backtest`, `The plastic fly` + commands, and `Replay`), and adds
  **chain** and **version** columns to **Saved models**.

### Elysium L2

- **Shared EVM stack (`fly_trader/evm/`) and Elysium L2 (`fly_trader/ely/`) support.** Extracted reusable EVM indexing,
  HyperSync, v4 pool/facts discovery, KyberSwap execution, accounting, wallet, and corpus machinery (`fly_trader/evm/`),
  and wired Elysium L2 (Montra launchpad + Uniswap v4, HYPE native coin, circuit `4`, `ely_stream` worker, CLI commands,
  console page, and per-chain selector/fly/replay support behind `ELY_ENABLED`).

### Fly

- **End-to-end autonomous connectome fly (`K=6` hops, `flynet-4-auton`).** Replaced the runtime selector-gate veto with an autonomous `FlyNet` (`K=6` sparse connectome message-passing hops + mushroom-body KC→MBON plasticity layer) trained directly from selector `#1507` targets with hard negatives, per-chain regime conditioning, and a true two-stage decision/ranking architecture.
- **Isolated per-chain replay & plasticity with frozen fallback.** `fly-replay` evaluates Solana and Robinhood Chain on isolated replay state so one chain's updates never contaminate the other, and allows falling back to the frozen bootstrap weights per chain when frozen passes the holdout gate while online plasticity does not (`#1530`: Solana runs plastic `alpha=0.003, 30d` at `+14.23%` over 51 trades; Robinhood Chain runs frozen fallback at `+8.84%` over 138 trades).
- **The live seat goes to whichever paper book did better, re-checked every 24 hours, and the selector book never
  retires.** The fly leads while its book returned more per SOL staked than the selector's over the race window; the
  selector takes the lead back whenever it did better; a tie (within 0.25 points) keeps whoever leads. Return per SOL
  staked, not SOL made: each book sizes from its own paper wealth, so on the same picks the richer one makes more in a
  rising market and loses more in a falling one. Replayed on 2026-11-11..24, SOL made would have moved the seat 3 times
  in 13 days on ~0.002 SOL gaps; return per SOL staked once. Until now the handover was one way: once the fly took the seat,
  the selector stopped buying, exited to flat and was dropped, so its P&L froze.
  - **The window:** the last `HANDOVER_DAYS` (14; 0 = the whole race). The fly still needs that many days of racing
    and `HANDOVER_MIN_TRADES` (30) closed trades in the window to take the lead; the selector needs neither to take it
    back. `SEAT_REVIEW_HOURS` (24) sets the cadence. `HANDOVER_BEAT_SELECTOR=0` now only gives the fly ties: it no longer
    hands the seat to a fly that trails.
  - **A seat the one-way handover gave** keeps the fly in the lead at the first review, and the window starts then,
    when the selector book trades again.
  - **The console's Seat card** says the lead is re-checked every 24 h. The last review is in
    `ui_settings['handover_review']` (`handover_rh_review` on Robinhood Chain).
- **The selector's would-be trades keep their features after they resolve.** The fly scores every eligible coin each
  minute and dropped each row's feature vector once its outcome was known, so no live pick could ever train or test a
  bad-coin veto (0 of 5,739 resolved picks kept it, 2026-11-18). A row the selector would trade keeps its features and
  outcome for a year (about 240 a day, about 26 MB a year); every other row loses them as before and goes after 35 days.

### Both chains

- **Each chain trades its own selector.** Over 11-09..11-26 the one selector both chains shared made −5.9 % a trade on
  Solana and +12.9 % on Robinhood Chain, and weekly refits of it halved the Solana loss but cut Robinhood Chain to
  +7.9 %. A chain now trades its own pin, else the newest selector that may go to work on that chain. The fly stays one
  network for both chains, and each chain's fly follows that chain's selector. Until now the Robinhood Chain fly copied
  the Solana gate.
  - **A refit goes to work only on the chains where it wins.** Training scores the selector each chain trades on the
    new model's holdout days, on that chain's rows. The new model goes to work on a chain only if it made more there
    (flat stakes; a tie keeps the old one). The record is in the snapshot's note (`chains.<chain>.vs`). A model saved
    before this has no record and passes, and a model fit on Solana rows alone never trades Robinhood Chain.
  - **Pins per chain:** `fly-trader pin-selector ID --chain sol` pins one chain. `none` makes that chain follow its
    newest deployable selector whatever the shared pin says, and `clear` drops that chain's own pin. With no `--chain`
    the command sets the pin both chains share; with no argument it shows what each chain trades. A running console
    switches within 10 minutes, mid-minute, with no restart.
  - **Releases carry each chain's selector** (`pinned_selector_by_chain`) and pin each one. A release that names none
    clears the chains' own pins, so the shared pin governs as before.
  - **The console's Model page** has the chain picker and shows the picked chain's model at work.
- **A strategy can be switched off without a retrain: `STRATEGIES_OFF`.** A comma list of strategy names; a bare name
  is off on both chains, `rh:ev` or `sol:capitulation` on that chain only (empty, the default: every strategy on, as
  before). A switched-off strategy's picks are not bought by the selector book, the fly's gate or the wallet, and are
  recorded as "capitulation off by setting". The book trades as if the strategy were not in it: a coin another strategy
  still on would buy, it buys (on #791's recent RH rows, `rh:capitulation` left 83 of its 96 buys to ev). The models,
  the fly's scores, the selector's holdout and the record of what the model itself would buy (the fly's line budget,
  the quiet-bar trigger) stay as fitted, so switching it back on changes nothing else. An entry that names no strategy
  is ignored with a warning in the log.
  - **A model's strategy the code no longer defines never trades,** with one warning per name. Before, the selector's
    decision failed on such a model and the fly's triggers fired on every row for it.
  - **Each strategy is defined in one place** (`train/strategies.REGISTRY`: its candidates, trigger variables, high
    windows and holds); adding one is one entry and a retrain. Decisions are unchanged: #791's decisions on 5,645 live
    feature rows of both chains are identical before and after.

### Platform

- **The stream relay can keep graduated coins' token transfers.** Split wallets gathering supply before a dump (7rTNgVdQ,
  Saturween, 519AMD) never show in the swaps, and the relay dropped every transfer. With `RELAY_TRANSFERS_DIR` set it
  writes each transfer of a coin it has seen trade on PumpSwap, whole, to a gzipped file per UTC day, on its own thread,
  within a daily size cap and a free-disk floor, and deletes files after 14 days. Nothing more is forwarded: the clients'
  stream is unchanged. `stream_relay/pull_transfers.sh` copies the files to `data/corpus/transfers/`. Off until the
  setting is made on the relay server.

## 2026-11-18, release 23: A held coin the model picks again under its entry is bought once more, and a crash-sold coin waits an hour

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual. The models are
  release 19's (selector and fly of 2026-10-26).
- **On by default:** the re-pick add and the crash cooldown. `REPICK_ADD_DIP=0` and `CRASH_REBUY_COOLDOWN_MIN=0` turn
  them off; Robinhood Chain sizes as before unless `RH_KELLY_FRACTION` is set.

### Both chains

- **A held coin the model picks again 10 % or more under its entry is bought once more.** The selector re-picks coins it
  already holds every minute, and those picks were simply skipped. On the real logged re-picks a buy there made money:
  10-17..11-18, +8.6 % a trade on Solana (paper_fly, 99 adds) and +11.5 % on RH; the archived books of 09-20..10-16, +5
  to +7 % on Solana and about +30 % on RH; every book of both periods positive. A plain dip
  without the re-pick did less on Solana in 4 of 5 books, so the model's pick matters.
  - **One add per position,** at the first re-pick 5 or more minutes after the entry at or under 90 % of the entry price
    (`REPICK_ADD_DIP`, `REPICK_ADD_MIN_S`, `REPICK_ADD_CHAINS`; `REPICK_ADD_DIP=0` turns it off).
  - **It joins the position:** the add's tokens and cost go into the open position, its entry price is the average, and
    the position is then held its hold from the add (it was held 240 minutes from the add in the study). Sized as the
    pick is, with the position's cost counted against the bankroll cap, the label size and the creator-heavy cap, so a
    position never grows past them.
  - **The wallet adds only to its own position of the same entry,** never while an order of the token is queued or in
    flight, never to a plain v4 coin while `RH_V4_WALLET` is off, and never tries a failed add again. A decision of kind
    `fly_add` (`fly_rh_add` on RH); the ticker shows it as a buy, "added".
  - **The live-vs-paper gap check leaves out a trade paper added to:** the wallet's add may have been sized out or
    skipped, and the two are then no longer the same trade.

### Solana

- **A coin sold in a crash exit is not bought again for an hour.** Since the crash exit went live on 2026-11-07 the
  wallet bought crashed coins back within the hour 29 times: 25 lost, −0.586 SOL by its own fills, and every Solana book
  shows the same. The crash sale alone was about even. `CRASH_REBUY_COOLDOWN_MIN` (60; 0 buys back at once, as before);
  the skipped pick's rail is `crashed`. A book counts its own crash sales; the fly's book, which the wallet mirrors, also
  the wallet's. Read in the same query as the take-profit cooldown, so the minute's live entries wait on nothing new.

### Robinhood Chain

- **Robinhood Chain can size at its own Kelly fraction.** `RH_KELLY_FRACTION` sizes Robinhood Chain's buys (its paper
  books and the wallet); unset, it is `KELLY_FRACTION`, so an install sizes exactly as before until it is set. Over
  2026-10-17..11-18 the RH wallet here grew 19 % to Solana's 4.6 %, and its real fills cost about 2.7 % a side whatever
  the size at today's stakes (0.05..0.3 % of a pool): twice the stake added about 0.1..0.3 points a trade. The Safety
  page shows both fractions when they differ.

### Fly

- **The selector's would-be trades keep their features after they resolve.** The fly scores every eligible coin each
  minute and dropped each row's feature vector once its outcome was known, so no live pick could ever train or test a
  bad-coin veto (0 of 5,739 resolved picks kept it, 2026-11-18). A row the selector would trade keeps its features and
  outcome for a year (about 240 a day, about 26 MB a year); every other row loses them as before and goes after 35 days.

### Platform

- **The stream relay can keep graduated coins' token transfers.** Split wallets gathering supply before a dump (7rTNgVdQ,
  Saturween, 519AMD) never show in the swaps, and the relay dropped every transfer. With `RELAY_TRANSFERS_DIR` set it
  writes each transfer of a coin it has seen trade on PumpSwap, whole, to a gzipped file per UTC day, on its own thread,
  within a daily size cap and a free-disk floor, and deletes files after 14 days. Nothing more is forwarded: the clients'
  stream is unchanged. `stream_relay/pull_transfers.sh` copies the files to `data/corpus/transfers/`. Off until the
  setting is made on the relay server.

### Console

- **The race card compares both books over the same days.** It set the selector book's last 14 days, frozen at the
  handover (+0.197 SOL, 16 trades, all on 11-11; empty on RH), beside the fly's 14 live ones (-0.414 SOL, 133 trades): "the
  fly is losing, the selector isn't". It now reads the seat review's window (the last 14 days, from the race's start and
  from the first review, when the selector book trades again), shows each book's return per SOL staked beside its P&L, and
  says who leads, on what figures, and when the lead was last checked.
- **The Model page shows Robinhood Chain's own bets.** Its sizing bands took Solana's Kelly fraction for both chains, so
  since 2026-11-18 they showed RH betting half of what it does. Each band now shows the Solana and the RH bet.
- **The model at work is the selector the fly buys on: #791, not "#154, switching to #791".** The Selector tile, the
  Overview's description, its open positions' hold and the Model page took the newest selector session marked running.
  After the handover the selector book has no session, and three that died unclosed were still marked running, the
  newest from 10-17 on #154 with a 120-minute hold. They now read the fly's gate, else the selector book's own report.
  The tile no longer says "switching to" while a model is pinned.
- **Without live money, the Overview and the Trades page show the paper book that trades: the fly's after its
  handover.** They showed the selector book, which stops at the handover, so a paper-only install's pages stayed at 5.42 SOL
  with no trade since 2026-11-04 while its fly traded every day (5.30 SOL by 11-11). The money's numbers, the open
  positions, the wealth chart and the Trades page's default book now follow the seat. A machine with live money shows
  the wallet as before, and one with no handover the selector's book.
- **The Overview's setups chart counts the book that trades: the fly's after its handover.** It counted the selector
  book alone, which stops at the handover, so a paper-only install's chart showed no setups from 2026-11-04 while its fly traded
  every day (19 paper trades by 11-08). The selector's picks count until the handover and the fly's from then on, and
  the chart says which. A machine with no handover, like the Mac, shows the selector's as before.
- **The code, selector and fly in use show along the top of every page,** so two installs can be compared at a glance.
  - **Code:** the git commit the console started from, marked when tracked files had uncommitted changes. A Docker install
    shows its release number and commit, and a deploy can set its own label with `FLY_CODE_VERSION`.
  - **Models:** each chain's fly and the selector its buys need (the one it follows, which the selector book also trades;
    after a handover the selector book stops and only the fly's gate is current), by the first 8 characters of their
    file's sha256. The same model shows the same hash on every machine. Hovering shows the model's number in this install and its file name. The two chains show as
    one pair while they run the same models.

## 2026-11-14, release 22: A self-updated trader starts again after a restart

### Upgrading

- **Nothing to do on a running Docker install:** its updater installs this release within the hour, as usual. The
  models are release 19's (selector and fly of 2026-10-26).
- **A trader that will not start with `exec /app/docker/entrypoint.sh: permission denied`:** run
  `docker compose up -d --force-recreate fly` once. It installs this release, and from then on the container starts
  again after a reboot or a Docker Desktop restart.

### Docker

- **A self-updated trader starts again after a restart.** An update downloads every file without its permissions, so
  the container's start script lost its executable bit. A brand-new container ran, but the same container started
  again (a Windows reboot, Docker Desktop restarting, `docker compose up -d` after a stop) failed with
  `permission denied` and stayed down, with open positions unsold, until someone recreated it.
  - Every install and every boot now gives the start script its executable bit back.
  - A newly built image runs the start script through `sh`, so the bit no longer matters.

## 2026-11-07, release 21: The RH win rate counts trades only, and failed sweeps of a written-off token stop

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual. The models are
  release 19's (selector and fly of 2026-10-26).

### Robinhood Chain

- **The Trades page's RH win rate counts trades only: 54 %, not 39 %.** Since 2026-11-05 the hourly clean-up of
  written-off tokens tried to sell 0x493f2e7b, the coin that wiped the wallet's tokens. Its contract reports a balance it
  never lets move, so every try sent an approve and then failed. Each failure's gas was booked as an aborted buy with no
  tokens, 48 of them, and the Trades page and the Overview counted those as losing trades.
  - **A written-off token is left alone after 3 failed sweeps.**
  - **A failed sweep's gas goes onto the position the token was written off from,** not into a new aborted position.
  - **An aborted position is no trade:** not counted, listed or charted on either chain.

## 2026-11-07, release 20: A Solana coin that falls 25 % within 5 minutes is sold at once

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual. The models are
  release 19's (selector and fly of 2026-10-26).

### Robinhood Chain

- **A plain v4 coin is bought only when its contract matches a known-good template.** Both coins that took the wallet's
  tokens passed every check we had, each with a backdoor of its own. Each coin's code is now reduced to a template: the
  compiler's metadata and every constant or address masked, so coins built from one source share it. A template is known
  good when at least 5 coins from 5 different creators built from it did not rug, none of its coins is a scam or was
  refused for its code, and it is not a proxy. Did not rug means 24 or more 15-minute stretches clearing the live floors
  at 6 hours old or more. Built from 13,753 plain v4 coins to 2026-11-05.
  - **Nine templates pass,** covering 63.5 % of the coins. Every plain v4 trade the books ever made (both scams and one
    other coin, 23 live and 6 paper trades) was outside them.
  - **A coin off every template is refused** at registration, before the creator probe. Coins accepted before the check
    are read again, 25 a minute, the ones trading now first; one that deviates is never bought again (its minutes still
    price it). A template that reaches the rule later needs a rebuild to be added.
- **A coin that took the wallet's tokens no longer pauses RH as an execution gap.** The gap check pauses RH entries when
  live trails its paper twin by 2 points a trade over 50 trades. It counted the two coins whose contracts took or wiped
  the wallet's tokens (live −100 %, paper about −8 %), which alone read as a 3.2-point gap and paused RH from 2026-11-05
  20:20. It now leaves out a position the wallet check found gone from the wallet while it was held, as it leaves out an
  operator's sale. Without those two, live ran 0.6 points ahead of paper. A loss the wallet's own orders made still counts.
- **A graduating coin's curve history no longer stops RH's minutes.** When a Pons coin graduates, its curve trades give
  its launch facts. The live stream read them inside its index step, and a coin that sat weeks on its curve took hundreds
  of queries. On 2026-11-04 and 11-05 two such graduations held every RH minute, and the fly, for 40+ minutes each. A
  thread of the RH stream now back-fills them one chunk at a time, saving its progress, so a restart resumes. The live
  step only notes where the curve ends.
  - **A graduate's facts wait for its back-fill:** its rh_meta row is built once the curve is in, as before. A new
    graduate cannot trade for its first 6 hours anyway.
- **A plain v4 coin whose creator can move holders' tokens is never bought.** On 2026-11-03 the wallet bought ANT
  (0x36c2861a) at 11:05. 22 seconds later its creator called the token's `transferFrom` with no allowance and burned the
  wallet's 3,714.6 tokens. The wallet check then paused RH entries, the timed sale reverted with nothing to sell, and the
  position was written off for 0.00226 ETH. The contract check had passed it ("no owner or admin powers"): it reads
  function names, and this power was hidden inside the standard `transferFrom`.
  - **The check now simulates it.** At registration it sends `transferFrom(PoolManager, dead, 1)` from the creator, who
    holds no allowance. A standard token reverts; a coin where it succeeds is refused.
  - **Coins already live** were probed the same way. Of the 92 with the launch facts to trade, ANT alone failed. A coin
    refused after it went live is never bought again; its minutes still price it.
- **Each new buy takes the take-profit its recent trades favour.** Every 10 minutes the engine replays the selector book's
  trades closed in the last 14 days on their own minute closes. It compares the base rule (sell at x2 on a coin bought far
  below its high, else hold) with a sale at +20, +30 or +50 % on any coin. A line replaces the base rule only when its
  mean beat the base rule's over at least 8 trades. A tie goes to the later sale.
  - **Why:** when Robinhood coins pop and fade, a lower line keeps the pop. On the out-of-sample RH book (08-09..11-02) the
    choice added +0.136 of the bankroll against the base rule's +1.598, ahead in each period and in every half-month it
    changed anything. Over 21 and 28 days it was ahead too; over 7 days it lost. On Solana every window lost, so Solana
    keeps the base rule.
  - **The line in use never decides its own comparison.** Each buy's decision stores the base rule's line
    (`tp_base_x`) beside the one it took. Every line is replayed on the path, with the real exit's costs kept as a share.
  - **Live orders stay first.** The choice is made in the paper phase, after the wallet's orders. A live position takes
    its paper entry's line, as before. Each change rings the console's bell.
- **Plain Uniswap v4 coins can trade.** Selector #791 was refit with their history, and now each such coin gets the
  launch facts that model trained on, so the creator rules can read it. A coin without those facts stays out, as before.
  The wallet buys these coins only with `RH_V4_WALLET=1`; at the default `0` the paper books trade them alone.
  - **The facts:** `fly-trader rh-v4-facts` finds a coin's launch block, its creator (the mint's sender), who held what at
    that block, and its opening reserve. The stream starts this as a child process at the lowest CPU priority, mid-minute
    with no live order waiting, at most every 10 minutes. It takes the busiest coins within an hour of the 6-hour age
    floor that clear the floors now.
  - **The job runs inside HyperSync's 10 calls a minute.** Since 2026-11-02 18:01 HyperSync answers 10 a minute and the
    live feed uses them all, so the job, which stood down at every refusal, found no new coin's facts. Its calls now wait
    for a slot: 8-20 s into a minute, once the stream has written the minute that ended, two a minute at most. It stands
    down only when HyperSync fails some other way, or the live index is silent or more than 120 blocks behind. Its first
    runs, on 2026-11-03, found three coins' facts in 29-87 s each.
  - **The 2,469 coins #791 trained on** took their facts from that research, so a live row is the row the model saw.
  - **Measured:** read-only on 30 live coins, 28 found a launch and 27 of those matched the research on creator, launch
    time and holdings; the other two stay out, as a coin with no launch does. On a local fork, 28 of 30 coins completed a
    buy and a sell through the real order code, at a median cost of 1.26 % before gas.

- **Robinhood Chain transactions go through Alchemy when `ALCHEMY_API_KEY` is set.** QuickNode's free trial ended on
  2026-10-30, and from then every send, receipt and balance read failed. The wallet's balance could not be read, so no
  Robinhood Chain buy could start. No live position was open.
  - **Now:** Alchemy comes first, then QuickNode, for every Robinhood Chain call except log reads. `RH_RPC_URL_TX` still
    wins when set. Like QuickNode, Alchemy serves mainnet only while `RH_RPC_URL` is the default, so a run pointed at
    anvil or the testnet rehearsal never reaches it.
  - **Measured on 2026-10-31:** every trading call, past-block reads to 20,000 blocks, batches and sends worked; 69 steady
    reads had a p90 of 307 ms and no errors. The console has used it since that day.
  - **Cost:** a new connection takes about 1.1 s and a reused one 330-520 ms, against QuickNode's 438 and 138 ms, so an
    order is an estimated 2 s slower.
  - Tests blank `ALCHEMY_API_KEY`, and logged errors scrub it.

### Trading

- **A Solana coin that falls 25 % within 5 minutes is sold at once.** On 2026-11-07 the wallet bought 519AMD at 04:08.
  From 04:31 to 04:38 its holders sold about 75 SOL and the price fell 90 %. The position was held its 240 minutes and
  sold at −82 % (−0.195 SOL). Every price the Solana stream keeps for a held coin is now checked as it arrives. A price
  25 % or more under the coin's high of the last 5 minutes (since the entry, the entry price included) sells the
  wallet's position then, at the forced slippage, as a 'crash' exit. The sale is sent again every 15 s while it stays
  open.
  - **Paper books sell the same coin** in that minute's bookkeeping, at the first price 5 s or more after the crash,
    about when the wallet's sale lands. A coin that passes the bar again may be bought again at once.
  - **Replayed** on the Solana trades since 10-17, selling at the crash's price made live +0.30 SOL since 10-28 instead
    of −0.24, and 519AMD −25 % instead of −82 %. Checked only on minute closes it made no difference, so it watches every
    swap.
  - **Not on Robinhood Chain:** the same replay lost there in every variant.
- **A Solana buy whose pool opens a fee vault at the buyer's expense is signed.** On 2026-11-06 the signer refused the
  buy of 34Ct2K twice as spending more than ordered. Pump.fun's AMM had opened an empty wrapped-SOL account for a fee
  vault inside the route, and the wallet paid its rent (1,488,440 lamports). The paper books bought it and sold it at
  +18 %. The signer now looks at every account the transaction writes. It allows the rent of up to 2 empty token
  accounts the route newly opens for a program's vault, each holding no more than the rent of its size. Rent into a
  wallet's account, an account that receives tokens, or one that already existed is still refused.
- **While few young coins pass the bar, a Solana coin 20 hours or more past graduation is not bought.** The rule switches
  itself on and off with the selector's own pass rate. When fewer coins pass than usual, the older ones that still pass
  have been losers.
  - **The trigger:** the buys the selector allowed of coins younger than 20.4 hours, one per coin per 240 minutes, a day
    over the last 3 days against the last 30. Quiet when the log ratio is -0.23 or lower, the lowest fifth of the history
    before 2026-10-02. Only young coins count, so the rule never feeds its own trigger. With under 14 days of history, or
    a failed read, the rule stands aside.
  - **Why:** on the out-of-sample book under today's rules, the old coins bought in quiet spells averaged -3.5 % a trade,
    against +10.5 % for the rest. The rule helped in 8 of the 9 half-months it acted in. Skipping old coins whatever the
    pass rate loses money, so the rule acts only in quiet spells.
  - **On the live wallet since 2026-10-17** it would have skipped 7 buys that lost 0.304 SOL, both 7rTNgVdQ buys among
    them.
  - **Solana only:** on Robinhood Chain it does not help.
  - **Live orders stay first.** The trigger is read in the paper phase, at most every 10 minutes (one indexed query, about
    0.35 s). The buy rows read the stored flag. Training and every model stay as they were. Each switch rings the
    console's bell.
- **Strategy 1 runs as a two-week paper test, and its go-live moves from the console.** A selector pick takes twice its
  stake when the market is recovering and the coin's launch was clean. A new Solana paper book, `paper_rising`, trades the
  selector's picks that way beside `paper_selector`. The wallet changes only after a go-live passes. Nothing runs until
  an operator starts a test on the Overview page.
  - **Rising:** the share of coins with a pool of at least 10 SOL that are up on the hour gained at least 2.76 points over
    6 hours, read from closed minutes. **Clean:** holder concentration at graduation (`grad_hhi`) is at most 0.0197, and
    unknown is not clean. Both cuts come from trades before 2026-09-12 and stay frozen.
  - **The go-live is a stored time, not an `.env` setting.** The Overview's new card sets, moves or clears it, with no
    restart. A new test sets it 14 days out.
  - **At that time the test is judged once.** If its closed doubled trades made money, the wallet doubles these stakes.
    If not, the wallet stays as it is, the date clears and the console's bell says why. Moving or clearing the date takes
    the wallet back to plain stakes from its next buy.
  - **Live orders stay first.** Before a go-live, a live minute only counts its breadth, which takes under 0.1 ms. After
    one, a minute with a buy reads the setting once more, so a cleared date binds that buy. If doubling fails, that
    minute's orders still go out at plain stakes. The doubled size keeps every cap, and a failed buy is tried again at its
    plain stake.
  - **Measured:** 7,466 real minutes (10-26 to 10-31) through the real engine and selector #640 on a copy of the data.
    The book made the selector's 30 buys, in the same minutes, with the same 30 exits, and the 12 buys since the current
    rules are exactly what the live console bought. The live breadth matches the study's (correlation 0.993; rising or
    not agrees 97.9 % of the time).
  - **Tests** no longer take `KELLY_FRACTION` from the operator's `.env`.
- **A Solana coin whose creator held 10 % or more at graduation is never bought.** On 2026-11-01 one such coin lost 89 %,
  nearly all of that day's loss. The filter applies to live rows only, like the DLMM filter, so training and every model
  stay as they were.
  - **Why this cut:** on the out-of-sample book these coins made -9.0 and -5.0 % a trade in the two later periods, against
    +1.3 and +6.6 % for the rest. On real paper trades they made -5.8 % with 24 % rugs, against +8.8 % with 9 %.
  - **Solana only:** on Robinhood Chain these coins made money with no more rugs than the rest, so that chain is unchanged.

### Console

- **Realized P&L on both chains now comes from the wallet.** The console added up closed trades, so it missed money that
  moved the wallet without a trade. It now shows what the wallet holds, with open positions at cost, minus the starting
  amount, on the Overview and the Trades page. The Trades page's line ends at that figure. Starting amounts are unchanged:
  5.000011 SOL and 0.225 ETH.
  - **Solana:** +0.0320 SOL, not +0.0008. All 565 wallet transactions add up to the lamport. The wallet received +0.0312
    SOL from pump.fun's `DistributeFeeToHolders` as a holder of the coins it bought.
  - A withdrawal is not a loss, and an open position counts at cost until it is sold.
- **Robinhood Chain sizing reasons say ETH.** They said SOL.

### Platform

- **A full stream relay buffer takes about 350 MB, not 2.4 GB.** Each buffered event stayed in the 8 KB block orjson had
  built it in, for an event under 1 KB. The relay now keeps an exact-size copy. `SOL_FEED` still defaults to `pumpapi`.
  - **Measured:** one archived hour (2.9 M events) through the relay on macOS: 2,427 MB before, 361 MB after. With the
    buffer full on the 1 GB Linux server: 345 MB, and 402 MB a day later.
  - **The steady memory climb with the buffer full is gone.** glibc's thread cache kept freed events from merging, so the
    heap grew ~24 MB/h and a 1 GB server would have run out in under a day. The service and the Docker image now turn
    that cache off (`GLIBC_TUNABLES`). In a loopback test, memory stayed flat through 22 buffer turnovers; the test
    without it grew in a straight line. The live server grew ~3 MB/h over its first day: ~0.2 MB/h between client
    reconnects when measured, with rises across them.
  - **The setup guide's numbers were out of date:** the relay forwards 23 % of the events, not 10 %, at ~52 KB/s
    (75 KB/s in the busiest minute), and the default buffer covers 17-27 minutes in a busy hour (65 on 10-31), not 30+. A
    512 MB server is too small.
  - **The setup guide's order:** the certificate step now comes after the install, so its hook can start the relay, and
    BBR is a step.

## 2026-11-04, release 19: Code no install ever ran is gone

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **`fly-trader wallet new --key-file` is gone.** `wallet new` writes the key to `.env`; `BOT_PRIVATE_KEY_FILE` still reads
  a key from a file.

### Code

- **Code no install ever ran is gone:** a worker that stopped at once on the Processes page, its database tables (an
  existing install keeps its empty ones), a second container image, and the settings that went with them.
- **Helpers moved:** the Robinhood Chain JSON-RPC client is `fly_trader/chain/evm.py`, its price reads
  `fly_trader/chain/prices.py`.

## 2026-10-29, release 18: Nothing is bought on a Meteora DLMM pool

Release 18 changes which pools the live feed reads. The models are unchanged: selector #640 and fly #641, as in releases
12 to 17.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **Positions open when the release installs still sell when their hold ends,** a position on a DLMM pool included.

### Trading

- **Nothing is bought on a Meteora DLMM pool: the live feed keeps pump.fun's own PumpSwap pools only.** Since 2026-10-23
  a pump.fun coin's DLMM pool could make its live minutes, and the models bought there. Anyone can create a DLMM pool,
  and its liquidity providers can pull their liquidity at any time.
  - **Cost:** from 2026-10-23 to 10-29 the capitulation strategy's 5 buys on DLMM pools lost 32 % on average, 4 of them
    at a loss. On 2026-10-29 the live book lost 0.13 SOL on one, Grokbot: bought after a 63 % fall, sold 32 % lower
    as the pool emptied.
  - **The rule:** the live feed drops every Meteora DLMM trade. A coin trades only on its PumpSwap pool, and a coin whose
    only SOL market is a DLMM pool is not traded at all. The stream relay forwards no DLMM trades either.
  - **No retrain:** the models and their training data are unchanged.

## 2026-10-29, release 17: A creator-heavy coin's buy cap scales with the bankroll

Release 17 changes one sizing cap. The models are unchanged: selector #640 and fly #641, as in releases 12 to 16. No
trade changes today: no buy reaches this cap since release 15.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **`CREATOR_HEAVY_CAP_SOL` is gone:** set `CREATOR_HEAVY_CAP_FRACTION` instead. An old `CREATOR_HEAVY_CAP_SOL` setting is
  ignored.

### Trading

- **A buy of a creator-heavy coin stakes at most 2 % of the bankroll, not a fixed 0.1 SOL.** A creator-heavy coin is one
  whose creator bought more than 70 % of its supply at launch. The fixed cap was set for a 5 SOL bankroll, so an install
  with less staked the same 0.1 SOL on these coins.
  - **The cap:** 0.1 SOL of a 5 SOL bankroll, 0.01 SOL of a 0.5 SOL one. Below a 1 SOL bankroll it is under the 0.02 SOL
    minimum buy, so no such buy is made. On Robinhood Chain it is 2 % of the ETH bankroll.
  - **No trade changes today:** since release 15 these coins are never traded, so no buy reaches the cap. It applies if
    one ever does.
  - **Setting:** `CREATOR_HEAVY_CAP_FRACTION` (default 0.02) replaces `CREATOR_HEAVY_CAP_SOL`. An old
    `CREATOR_HEAVY_CAP_SOL` setting is ignored.

## 2026-10-29, release 16: The launch block's wallets count as the creator's, and a coin with no creator facts is never traded

Release 16 changes which coins the models may trade. The models are unchanged: selector #640 and fly #641, as in releases
12 to 15. The rule has run on the development install since 2026-10-29 01:25 (UTC+8).

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **Positions open when the release installs are held as before:** the rule decides buys only.

### Trading

- **The wallets that bought in a coin's launch block count as its creator's, and a coin with no creator facts is never
  traded.** Release 15 looked at the creator's own wallet only, so a creator who spread the supply over wallets buying in
  the same block as the launch still passed. A coin whose launch or curve was never seen passed too, as if its creator
  owned nothing.
  - **The rule:** a coin is never traded when its creator's launch buy, or what the creator and the launch block's
    wallets held together when it graduated, was more than 70 % of the supply. Nor is a coin whose launch or bonding
    curve is not on record (`meta_known`, `curve_known`): it cannot be shown to be clean.
  - **Scale:** in the 14 days to 2026-10-29, 1,876 of 14,073 Solana graduates (13 %) passed release 15's rule but held
    more than 70 % with the launch block's wallets, and 44 had no launch or curve on record. In the 30 days before, the
    live book bought 3 coins of the first kind and lost 0.12 SOL on them (−31 %).
  - **Robinhood Chain:** 8 of 208 Pons graduates are out. Plain Uniswap v4 pools have no launch or curve on record, so
    they stay out until they do; they had no picks before either.
  - **What no rule here can see:** wallets that buy in later blocks, or after graduation, are not tied to the creator.
  - Every live and paper book on both chains, and every future fit (`train/selector.in_universe`; `UNIVERSE_VERSION`
    creator-3 refits the walk-forward caches).

## 2026-10-29, release 15: A coin whose creator owns most of its supply is never traded

Release 15 changes which coins the models may trade. The models are unchanged: selector #640 and fly #641, as in releases
12 to 14. The rule has run on the development install since 2026-10-29 01:02 (UTC+8).

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **Positions open when the release installs are held as before:** the rule decides buys only.

### Trading

- **A coin whose creator owns most of its supply is never traded.** On the night of 2026-10-28 the live book lost about
  0.2 SOL on two coins named XTO, bought at 21:29 and 23:46 (UTC+8). Each was launched by a wallet that bought the whole
  bonding curve in the launch transaction (79 % of the supply), which graduated it the same second. Release 13 still
  traded such coins up to 8 h after graduation, at 0.1 SOL a buy. The first was drained 7.9 h after graduating, 111
  minutes after the buy; the second had already fallen 94 % when it was bought, and was drained 6 minutes later.
  - **The rule:** a coin is out of the models' universe when its creator's launch buy, or what the creator held when the
    coin graduated, was more than 70 % of the supply. It applies to every live and paper book on both chains, and to
    every future fit (`train/selector.in_universe`; `UNIVERSE_VERSION` creator-2 refits the walk-forward caches).
  - **Why creator history did not catch them:** XTO is a factory. Since 2026-10-14, 77 coins named XTO were launched
    exactly this way from 73 wallets, so the serial-rugger rule, which follows a wallet, saw almost none of them.
  - **Cost, measured on a close set:** on selector #640's out-of-sample book, leaving out every self-graduated coin
    (creator launch buy of at least half the supply, graduation within a minute) cost about 40 of 2,453 log points of
    growth (2026-10-28 study). This exact rule was not measured.
  - In the 14 days to 2026-10-29, 3,568 of 14,083 graduates (25 %) had a creator launch buy above 70 %, and 170 more a
    creator holding above 70 % at graduation.
  - The 0.1 SOL cap for these coins (`CREATOR_HEAVY_CAP_SOL`) no longer comes into play.

## 2026-10-28, release 14: A coin bought far below its high is sold once it doubles

Release 14 changes when some positions are sold. The models are unchanged: selector #640 and fly #641, as in releases 12
and 13. The rule has run on the development install since 2026-10-28 18:31 (UTC+8); it has not sold a position there yet.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **Positions open when the release installs keep their full hold:** a position gets its take-profit line when it is
  bought.

### Trading

- **A coin bought far below its high is sold once it doubles, instead of being held the full hold.** On 2026-10-28 the
  live book bought Darla 85 % below the high it had reached after graduation. It rose 146 % within the hour, then faded
  to +69 % while held.
  - **The rule:** a buy of a coin trading at least 50 % below its highest minute close since graduation gets a
    take-profit line at twice its entry price. The position is sold at the first minute that closes at or above the
    line; otherwise it is held its hold as before. Its token is not bought again until that hold would have ended.
  - **Why:** on selector #640's out-of-sample book, held to the same 240 minutes, the rule made more than holding in every
    period: on Solana 10 %, 31 % and 34 % more in the selection, evaluation and holdout periods, with every month from
    June on ahead and May behind; on Robinhood Chain 23 % and 9 % more in the evaluation and holdout periods.
  - **What did not pass:** the same take-profit at +50 %, a trailing sale 20 % below the peak after +50 %, and an exit
    model trained on every held minute.
  - **Where:** every paper and live book on both chains (`TAKE_PROFIT_X`, `TAKE_PROFIT_DIP`, `TAKE_PROFIT_CHAINS`). A live
    take-profit sale goes out the moment the engine reads the minute's closes, before the minute's features and the fly's
    scores (agent/live_first.chain_take_profits). The line is stored on the entry decision, so a live position carries
    its paper entry's line. Sales show as `take_profit` exits.
  - **Known limit:** the high is the highest close the install has recorded. The Solana stream keeps 7 days of minutes,
    so a coin older than that, or older than the install, is judged on its high since then.

## 2026-10-28, release 13: Coins whose creator bought most of the supply are traded briefly and small, serial ruggers' never

Release 13 changes which coins the models may trade and how much a risky one gets. The models are unchanged: selector #640
and fly #641, as in release 12. The rules have traded the development install since 2026-10-28 02:21 (UTC+8).

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.

### Trading

- **Coins whose creator bought most of the supply at launch are traded only briefly and small, and a serial rugger's
  coins not at all.** On 2026-10-27 the live book lost 0.37 SOL on USDP. Its creator bought 79 % of the supply in the
  launch transaction, which graduated it the same second. It was drained 13.7 h later, 97 minutes after the buy.
  - **A creator-heavy coin** is one whose creator's launch buy was more than 70 % of the supply. Its position must be
    sold before the coin is 12 h old, so it is bought only up to 8 h after graduation, before a 4-hour hold. A buy stakes
    at most 0.1 SOL (on Robinhood Chain, 0.1 SOL's worth of ETH), never more than its Kelly size.
    - Why: of the coins whose creator bought at least half the supply at launch and that still stood 6 h after
      graduation, 82 % later fell 90 % within an hour, a median 24 h after graduation. Other graduates: 24 %.
  - **A serial rugger** has at least one earlier graduation with a known outcome, and at least half of those fell 90 %
    within an hour of graduating. Its coins are never traded.
    - Why: it was the only one of 16 rug signals, fixed before the test, whose exclusion raised selector #640's
      out-of-sample growth in every period.
  - Both rules belong to the models' universe (`train/selector.in_universe`): live, paper, both chains and every future
    fit. The cap is `CREATOR_HEAVY_CAP_SOL` (agent/sizing.py).
  - On #640's out-of-sample book (2026-05-10..10-22, quarter-Kelly sizing), the rules together give +39 log points of
    growth on +2,453, with 129 trades that lost 80 % or more instead of 158. But they cost growth from 05-10 to 07-21
    (−51) and from 10-02 to 10-22 (−61), and gain it from 07-21 to 10-01 (+152).
  - The walk-forward caches are keyed by the universe now, so a refit on the same corpus does not reuse walk-forwards
    fitted on the old one.

## 2026-10-26, release 12: `ev` trades beside `capitulation` again: selector #640 and fly #641

Release 12 ships selector #640 and fly #641 in place of release 11's #595 and #604. It is again a matched pair, trained on
the same days and rows (2026-04-19..10-22). The pair has traded the development install since 2026-10-26 19:25 (UTC+8):

- **Selector #640** trades `ev` and `capitulation`, both with 240-minute holds. On Solana its correctness bands size both.
  - #595 had dropped `ev`, because its book was chosen on the oldest half of the walk-forward (The selector, below).
- **Out of sample:** on the 21 days 2026-10-02..10-22 its holdout-blind copy made +7.69 % per trade over 704 trades (59 %
  winners, profit factor 1.78; random picks -3.41 %). #595 made +6.65 % over 485 trades on the same days: 54.1 in
  total against 32.2.
  - On Solana it made 353 trades at +7.90 % (#595: 215 at +4.96 %), on Robinhood Chain 351 at +7.48 % (#595: 270 at
    +7.99 %).
- **Fly #641** is taught by #640's full fit on exactly its fit rows. It ranks the rows as its teacher does (rank
  correlation 0.89), and its lines are matched to #640's own trade count.
  - Its evidence is the blind selector's own holdout picks (704 trades, +7.69 %).
  - Like every new fly, it races 14 days before it can take the seat. Until then the wallet trades #640's decisions.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.

### The selector

- **The book is chosen on the walk-forward's last four weeks, not on its oldest half (memecoins).**
  - Each strategy must still pass both halves on its own. Which of the passing strategies trade together, and under which
    rule, is now decided on the walk-forward's last `RECENT_BOOK_DAYS` (28), because that choice moves with the market
    (Bryce, 2026-10-25).
  - On the 10-22 corpus the selection half (May–July) kept capitulation alone, and selector #595 traded it alone. ev
    passed on its own (+4.4 % and +5.0 % a trade on the two halves), but with one position per token it buys a token
    first and blocks capitulation's later entry: 1,331 of capitulation's trades, worth +136, on the selection half.
  - From mid-September the pair made as much as capitulation alone or more. On the 21 held-out days, from blind refits,
    the pair made 54.9 over 725 trades (+7.6 % a trade) against capitulation's 32.2 over 485 (+6.65 %).
  - Kalshi still chooses its book on the selection half.

## 2026-10-25, release 11: The matched pair, selector #595 and fly #604, and a one-command install

Release 11 ships selector #595 and fly #604 in place of release 10's #560 and #561. The two were trained as a matched pair,
on exactly the same data. #595 has traded the development install since 2026-10-25 00:07 (UTC+8):

- **Fly #604** was trained beside #595, on the same days and rows (2026-04-19..10-22), and is taught by #595's full fit.
  - Its line is matched to #595's own trade count: 322 Solana trades over the last 30 training days.
  - It ranks tokens as its teacher does (rank correlation 0.96).
  - Its evidence is the blind selector's own holdout picks (485 trades, +6.65 %). At bootstrap it trades exactly the
    selector's picks, and its live race judges its learning.
- **Selector #595** comes from the first matched retrain (`fly-trader matched-pair`, Training below) and is fitted through
  2026-10-22. It trades `capitulation` alone with 240-minute holds, and on Solana its correctness bands size it.
- **Out of sample:** on the 21 days 2026-10-02..10-22 its holdout-blind copy made +6.65 % per trade over 485 trades (55 %
  winners, profit factor 1.61; random picks -4.06 %). On Solana that was 215 trades at +4.96 %; on Robinhood Chain, 270
  at +7.99 %.
- **Over 10-18..10-22,** replayed with the live engine's real outages, stale minutes and entry failures, the blind copy
  made +1.69 SOL and +0.031 ETH. The same replay gives #154, which traded live then, +0.39 SOL and +0.0099 ETH. Live
  itself made +0.25 SOL and +0.0095 ETH.
- **It stakes more per trade:** its Solana buys in that replay averaged 0.42 SOL against #154's 0.14.
- **The wallet trades its decisions from the deploy,** because fly #561's gate now follows the deployed selector (Live
  money below).

### Live money

- **Buys that Jupiter routes through another token are signed again.**
  - Since 2026-10-23 16:29 Jupiter routes some buys through an intermediate token, for example SOL → USDC → token or
    SOL → PUMP → token.
  - Such a transaction opens the wallet's own account for the intermediate token, about 0.0015 SOL of rent per hop.
  - The signer left that account out of its simulation, so the rent counted as spending beyond the order. It refused
    every such buy as overspending ("the swap spends X lamports, more than the Y ordered").
  - The wallet missed 4 of the fly's picks this way, 3 of them on 10-24 (out of 12 picks that day). The best of them
    closed +56 % on paper.
  - Now the accounts the transaction's ATA instructions open for the wallet are in the simulation. Their rent stays the
    wallet's. Only token accounts the wallet owns count.
  - Re-simulated, the refused 10-23 and 10-24 routes pass; with the change switched off they are refused to the lamport.
  - The rent is not the trade's either. The fill, its price and the position's cost leave it out, as they leave out the
    traded token's account rent, and the mirror closes the empty account mid-minute to get it back.
- **A new fly never inherits the old fly's seat: it races first.**
  - A new bootstrap kept the old fly's race and its seat. On an install whose fly had won its race, a release that
    installed a new fly handed it live money at once (release 10's fly #561 where #157 held the seat).
  - Now a fly other than the one its chain's saved state was learned under starts its own race at the next minute, and
    that chain's seat goes back to the selector. A seat recorded for another fly is cleared when the fly starts (an
    install that ran release 10). A seat set by hand, naming no fly, stays.
  - An untested fly races `HANDOVER_DAYS` (14) before it trades live (Bryce, 2026-10-23).
- **Every corpus build runs in a child process at the lowest CPU priority, not only big rebuilds.**
  - Only more than three stale aggregates went to the child. A restart that killed one after its aggregates but before
    its features left 20 days to re-feature in the console's own interpreter: ~80 s a day, 16 GB and a whole core, for
    half an hour (2026-10-23).
  - A routine day's build (~80 s) no longer runs beside the live minute pipeline either, and neither does corpus_meta's
    rebuild, which the child now runs before its builds: 36-82 s every 30 minutes until now.
- **On Solana a strategy with a correctness model sizes by it: the EV line screens, P(clean) sets the Kelly band.**
  - Inside the EV line's picks the EV margin carried no information: its rank correlation with the outcome was +0.00 /
    +0.08 / +0.01 on the selection, evaluation and holdout periods, and #560's margin bands were flat to inverted
    (the 2026-10-23 study). P(clean) ranked the same picks at +0.14 to +0.24 on Solana.
  - A row that clears its strategy's line is sized by the band of its P(clean) above the bands' floor (``p0``, the lowest
    P(clean) among the selection half's trades), with the same Kelly per band, `KELLY_FRACTION` and caps as before.
  - Each band keeps its measured Kelly, and a band with no edge gets 0. A pick below the first band with an edge is blocked
    ("correctness N % below M % (no band with an edge below it)").
  - Robinhood Chain keeps its EV bands (neutral in the study); its rows still carry their P(clean).
  - The live mirrors size the wallet's buys, and its retries, at the same margin; the fly's gated buys are sized as the
    selector sizes them. A model without a correctness model (#560) trades exactly as before.
- **The fly's gate follows the deployed selector, not only the one that taught it.**
  - Every fly buy, the wallet's included, needs the selector's decision on the row. That decision came from the selector
    that taught the fly, so a newer selector traded only its own paper book until a fly trained on it was deployed.
  - Now the gate is the selector the selector book trades: its pin, else the newest deployable snapshot. The fly picks it
    up at its reload check, mid-minute, never in front of a minute's orders. Other chains' books follow the Solana book.
  - Weekly refits that win deploy themselves (Bryce, 2026-10-24), so the wallet trades a winning selector from its
    deploy, not from its matched fly's, which trains for about ten hours more.
  - A gated buy holds for the selector's own hold time. The fly's network, its learned correction, its race and its
    labels stay as they were.
  - A selector that fails to load, or wants an input live lacks, leaves the gate where it was. Strategies the fly has no
    network for, and holds that differ from the fly's, are logged.

### The selector

- **A per-strategy correctness model: P(clean), trained on all of the strategy's candidates.**
  - Clean: net ≥ +5 % over the strategy's hold, and no checkpoint of the hold grid up to it below -15 %.
  - Walk-forward on every candidate of the strategy (its base mask and fitted trigger in the universe, whatever its EV
    score), from the strategy's own inputs; cached like the strategies' walk-forwards.
  - Its Kelly bands are built on the selection half's trades at the strategy's line, each with its measured Kelly. It is
    kept when its bands grow the bankroll faster than the EV margin's bands on the strategy's evaluation-half trades
    (Kelly growth per trade on the same trades), and the book still passes there. Otherwise the strategy keeps its EV
    bands.
  - The first design forced the lowest band to Kelly 0 and judged that gate by its fixed-size total. In the 2026-10-24
    retrain that band's 787 selection-half trades had made +6.06 % each, so the gate failed, and with it the sizing,
    which grew the evaluation half +30.6 bp a trade against +17.1 bp with EV bands.
  - Memecoins only; Kalshi's stack is unchanged.
- **The random-removal test clips each trade to -100 % … +300 %.** Unclipped, one Robinhood Chain moonshot (+226,678 %)
  decided it: #560's capitulation win filter lost, filtered 377 against random 2,524.
- **An evaluation half confirms a component on 30 trades, the race's own minimum, not 100.** The selection half keeps
  100, and the profit-factor bar is unchanged. Held to 100, the wallet-skill inputs were dropped at 87 evaluation trades
  and a profit factor of 1.98, after 472 selection trades at 1.51. Kalshi's significance gate keeps its own minimum.

### The console

- **Correctness %: every decision records its strategy's P(clean)** (`correctness` in the decision's detail), shown in the
  decision inspector and the Overview's open positions.

### Training

- **A selector and a fly can be trained as a matched pair on exactly the same data (opt-in: `fly-trader matched-pair`).**
  - Until now they never saw the same days. The fly held out its own calibration week and a purge day, and learned from
    the deployed selector's holdout-blind refit: release 10's selector #560 was fit through 10-20, its blind refit
    through 09-29, and fly #561 through 10-13.
  - In matched mode the fly's teacher is the stack itself: its holdout-blind fit, to be scored on the holdout, or its full
    fit, to be deployed. The fly learns on exactly that fit's days and rows (each strategy only where its own label
    existed), with no calibration week or purge day of its own.
  - Its lines are matched to the teacher's own trade count on those same rows. The count needs no outcome, so the 21
    held-out days stay unseen by both. `--match-days N` matches on the last N training days only: scoring every training
    candidate costs about one pass of the network over them.
  - The command pins the corpus's last day and writes only to its scratch folder: the stack with its full and blind fits,
    the blind fly, an out-of-sample report, optionally the blind fly's learning replayed over the holdout (`--replay`),
    then the full fly. No registry row is written, and a rerun resumes. The report covers both books per strategy and per
    chain: trades, win rate, mean and total net return, and random picks, with the selector's own costs and hold rules.
  - A matched fly may race on its own out-of-sample picks (at least `HANDOVER_MIN_TRADES` trades, a positive mean)
    instead of a calibration week. At bootstrap the live fly (teacher score, teacher gate) trades the selector's own picks.
  - The default bootstrap, every model definition and the live fly and selector are unchanged.
  - `decisions.build` can pin its last day, and frees its per-day frames before the sort: a ~52 GB peak instead of ~78.
  - The report adds the selector book's Kelly growth per trade at its own bands, and each strategy's correctness verdict
    with its bands.
  - `--no-blind-fly` skips the test fly, about 19 hours of training. The report then scores the selector's book alone,
    and the full fly's evidence is the blind selector's holdout picks: at bootstrap the live fly trades exactly those, and
    its learning is judged by its live race. Its first run died after saving the full fly, before attaching that evidence
    (it read the freed test-fly variable); the evidence's source now comes from the report itself.

### Install

- **One command installs the Docker distribution: `./install.sh`** (Linux, macOS, Windows under WSL 2). It asks for the
  two API keys, checks each with its provider, and offers an NVIDIA GPU when Docker can reach one. It then builds and starts the containers, waits until
  the trader is healthy, creates the bot wallet, restarts the trader so it loads the key, and opens the dashboard. A
  rerun keeps the keys, the wallet and the data. On WSL it refuses a folder on a Windows drive.
- **A recreated container runs its installed release again, not the checkout its image was built from.**
  - The updater installs each release into the container, but records it on the data volume.
  - After `docker compose up --force-recreate`, or `down` then `up`, the container ran the code its image was built from.
    The updater still called that current and never installed the release again.
  - At boot it now compares the tree's signed `release.json` with the recorded manifest. When they differ, it installs
    the recorded release, or a newer one, before the console starts.
  - The installed release's verified copy stays on the data volume, so this fetches only the small signed manifest from
    Hugging Face.
  - Only that exact manifest may come again under the same release number; anything older is still refused.
  - With `AUTO_UPDATE=1`, a container rebuilt from a newer `git pull` also runs the latest signed release.
- **Windows has its own guide, [INSTALL.md](INSTALL.md):** WSL 2, Docker Desktop and its memory, then `install.sh`, the
  `.env` backup (not into OneDrive), sleep and sign-in after restarts, the NVIDIA GPU through Docker Desktop (the Windows
  driver only), and the dashboard from another device.
- **The dashboard can be opened from other devices on your network** (opt-in): `CONSOLE_PUBLISH=0.0.0.0` publishes it
  beyond 127.0.0.1, and `CONSOLE_ALLOWED_HOSTS` names the addresses the browser may use. It still has no login.
- **Line endings are LF on every OS** (`.gitattributes`): a Git for Windows clone gave `docker/*.sh` CRLF endings, and the
  container did not start.
- **The docs apply a changed setting with `docker compose up -d --force-recreate fly`.** `docker compose restart` keeps
  the values `.env` had when the container was created, because the process environment wins over `.env`. So "edit
  `.env`, then restart" changed nothing for any setting already in the file.

## 2026-10-23, release 10: A retrained selector trades `ev` again, and live money follows the seat

Published to Hugging Face as signed release 10. It ships selector #560 and fly #561 in place of selector #154 and fly
#157:

- **Selector #560** is fitted through 2026-10-20 on this release's rules and trades `ev` again besides `capitulation`. On
  the 18 days 2026-10-03..10-20, out of sample for both, its holdout-blind copy made +9.71 % per trade over 393 trades
  (62 % winners, profit factor 2.08); #154 made +9.64 % over 392 (58 %, 1.95).
- **Fly #561** is taught by it. Its own decisions reach the wallet only once it wins its 14-day race (Live money below).

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **The corpus is rebuilt once on start,** because the Solana universe changed: about 5 hours in a child process at the
  lowest CPU priority. The rebuild retires no model.
- **New tables and columns are added on start:** `corpus_meta.grad_quote`; on Robinhood Chain, `rh_v4_keys`,
  `rh_v4_tokens` and new `rh_pools` and `rh_meta` columns.
- **Robinhood Chain installs:** run `fly-trader rh-v4-backfill` once, under `nice -n 19` and apart from the console, so
  v4 pools older than the console's watch are found.
- **New settings:** `EXEC_THREADS` (default 4), `SOL_FEED` (default `pumpapi`), `STREAM_RELAY_URL`, `STREAM_RELAY_TOKEN`,
  `STREAM_RELAY_CA_FILE`, `HELIUS_FEED_COMMITMENT`, `REFETCH_PARALLEL`, `REFETCH_MAX_LAG_S` and `REFETCH_SKIP_RECENT_H`.
- **On an install whose fly already won its race, fly #561 inherits that seat** and trades live without racing first.
  The next release makes every new fly race.

### Live money

- **Minutes are processed 2–3× faster: a minute is ready a median 2.8 s after its end, down from 6.4 s.** Measured with
  `tools/latency_probe.py` against the 2026-10-19 baseline. Figures are seconds after the minute ends:

  | | Old median | New median | Old p90 | New p90 | Old max | New max |
  |---|---|---|---|---|---|---|
  | Stream publishes the minute | 4.3 | 2.3 | 16.3 | 9.9 | 17.6 | 41.9 |
  | Selector done (the console's "latency") | 6.4 | 2.8 | 16.9 | 10.3 | 18.4 | 42.5 |
  | Publish → selector done | 0.7 | 0.5 | 1.1 | 1.0 | 4.3 | 3.7 |

  - The worst minute waited 41.9 s for PumpAPI's stream to publish it. The feed is now the remaining delay, not the
    engine (see Platform).
  - The fly's status records each minute's timing: when its rows were ready, when the fly decided and when the live
    orders were queued (`seen_s`, `scored_s`, `orders_s`). The first minutes after the change: Solana 2.42, 2.47 and
    2.48 s; Robinhood Chain 4.79, 4.84 and 4.85 s. That is about 50 ms from a minute's data to its live orders.
- **The fly decides a live minute on one pass of its teacher.**
  - It takes the selector's decision once and scores only the rows the selector would buy, the input of its learned veto.
  - Every other row's score, its learning tag and the brain view wait until after the live orders.
  - Live scoring takes about 6 ms, down from a median 94 ms (150–400 ms when the GPU was idle), with the same decisions
    on 40 real minutes.
- **Solana swaps run in parallel.**
  - Up to four swaps are in flight at once (`EXEC_THREADS`): one per token, and each token's in order.
  - Each fill is read from its own transaction, since another swap may land between a swap's two balance reads.
  - If a transaction cannot be read while other swaps are in flight, the fill is recorded as unknown and entries pause
    until `verify-fills` reconciles it.
  - Robinhood Chain swaps stay one at a time.
- **Nothing in front of a live order waits that need not.**
  - The wallet's balance is read while the minute is scored.
  - The balances before a swap are read beside Jupiter's quote and the signing, in one round trip.
  - The signer's lookups run side by side, and a swap's confirmation is checked every slot instead of every second.
- **The engine wakes the moment a minute is written,** instead of looking every 250 ms.
  - The stream checks for complete minutes every 50 ms, on its own clock.
  - Both chains run their live phases and send their boundary sales at the same time.
  - Paper work steps aside when another chain's minute lands meanwhile.
- **A failed live entry is tried again only while the fly would still buy the token, at that minute's price.**
  - Before, every retry was checked against its decision's price. Once a token ran more than 3% (`MAX_ENTRY_CHASE`),
    every retry was refused as "price ran" until the two retry minutes were up: a runner missed once was missed for good.
  - Each minute's plan now says, for every token paper holds, whether it would buy it again and what paper would pay at
    that minute's price. A retry goes out on that minute's score and against that price, or waits, recorded as
    "no longer a buy" with the score against its line. Both chains.
- **Sell now: any open live position can be sold from the Overview's open positions, on both chains.**
  - After a confirmation, the wallet sells the whole position at once, at the exit's slippage of 3% stepping up to at most
    5%, and books it like any exit. The console waits up to 90 s and says what the sale brought, or why it failed.
  - The fly's paper book keeps its own position. An operator's sale counts neither in the live-vs-paper gap that pauses
    entries nor in what the fly learns about its fills.
- **Live money follows the seat: until the fly wins its race, the wallet trades the selector's decisions.**
  - Before, with `LIVE_WITHOUT_HANDOVER` on, the wallet traded the fly's decisions whoever held the seat. Those are the
    selector's picks less what the fly's learning vetoes, so an untested fly's learning reached live money before its race.
  - Now, until the handover, a pick the fly's learning vetoes still goes live as the selector decided it. It stays out of
    the fly's paper book, which is what the race compares with the selector's. Once the fly holds the seat, its vetoes
    bind the wallet too. A pick the selector itself blocks never goes live. Both chains.
- **A Robinhood Chain minute is written in milliseconds at any hour, not up to 2.5 s late in the UTC day.**
  - Writing each minute re-read every swap since 00:00 UTC to warm the price filter (the median of a coin's previous 200
    prices that day): about 130,000 swaps and 2.1–2.5 s by 23:59, in front of that minute's live entries.
  - It now reads only each coin's last 200 prices that day: 0.03–0.07 s at 23:59. On 18 real ranges (single minutes at
    23:59, noon and now, 240 minutes, across midnight, a whole day, and four quote assets) the rows are identical.
- **The Robinhood Chain corpus is built in a child process, never in the stream's thread.**
  - At 00:00 UTC the stream built the previous day's training files itself: about 30 s on 2026-10-23, after that minute's
    write and before the next one's. The other v4 pools (The universe) add several times the swaps.
  - The stream now only looks at the files and starts `fly-trader rh-build-corpus` at the lowest CPU priority, one at a
    time.
- **Two reads the latency probe caught after the 2026-10-23 restart are cheap now, and off the live path.**
  - The Solana stream reloads the blocked custom pools every 5 minutes on the loop that flushes its minutes. Since the
    suffix-less graduates, that read probed `corpus_meta` once per pool row: up to 3.5 s. It now joins the two tables
    (the same 32,308 pools, 1.9 s → 65 ms on a copy) and runs on a thread.
  - `build-mature` read the same pools for every day of a rebuild; it now reads them once per round.
  - The Robinhood Chain corpus read every coin's median fee over all of `rh_minutes` (13 s) for every day it built. It now
    reads them once per run, in the middle of a minute, and a run builds up to 31 days.

### The universe

- **Solana: pump.fun graduates whose mint does not end in "pump" are traded too.**
  - They are 4–22 % of a day's graduations (40–60 a day this week), with the same launchpad, creator history, burned pool
    liquidity and token rules as the rest. A mint-suffix test dropped them in the stream, the corpus and the wallet skill.
  - A coin now counts as pump.fun's when its mint ends in "pump" or a pump.fun migration recorded it: the stream adds a
    graduate the moment it sees the migration and reloads `corpus_meta`'s every 5 minutes. Their custom pools stay blocked.
  - On 2026-10-21 they add 1,582 mints to the day's 10,754 and 5.5 % of its volume. No existing row changes.
  - The corpus is rebuilt to include them (aggregation version 5). The current selector and fly keep trading through it.
- **Solana: a pump.fun coin's Meteora DLMM pools make its minutes too.**
  - Each minute keeps the pool with the most legs, as before, now among the coin's SOL-quoted PumpSwap and DLMM pools.
    The stream and the corpus apply the same rule: on 2026-10-22 15:00 UTC both gave 24,552 minute rows for 3,078 coins.
  - In that hour 99 % of minutes kept their pool, 210 minutes of 39 coins moved to a DLMM pool, and 101 coins gained 937
    minutes. Coins graduated into a pool quoted in TTWO, PUMP, WBTC or USDC (Dacity, Macca, pill, baton, Au) have their
    only SOL market there.
  - A graduation's quote asset is now kept (`corpus_meta.grad_quote`): from the migration, or for an older coin from trades
    in its own pool. A coin graduated in another quote has its dev buy and seed reserve in that quote's units, so those two
    inputs read as unknown for it, live and in training. 17 % of graduations on 2026-10-20 were not in SOL.
  - Paper fills charge the minute's pool fee, so a DLMM minute costs that pool's dynamic fee.
- **Robinhood Chain: a Pons coin's own Uniswap v4 pools elsewhere, and plain v4 memecoins, are traded too.**
  - The stream already read every PoolManager log and kept only the Pons pools'. In one hour on 2026-10-23, 1,480 v4
    pools traded 40,960 times; the Pons pools made 3,375 of those swaps. 85 hookless pools pairing a coin with ETH, WETH or
    USDG cleared the bot's floors, with 17,051 swaps.
  - A pool is looked at once it trades: its last half hour must clear the RH book's floors (reserve and 15-minute
    volume, in ETH). Of 1.07 million v4 pools on the chain, only those few hundred a day are registered.
  - A new pool qualifies when it pairs a coin with ETH, WETH or USDG (`RH_V4_QUOTES`) and has no hook. A graduated Pons
    coin's other pool may use any priced quote.
  - Hooked pools stay out unless named in `RH_V4_HOOKS`. In a hookless pool the Swap event's amounts equal the
    PoolManager's token flows exactly (230 swaps measured). The dynamic-fee hook of ORBIO's and ZZZ's other USDG pools
    (`0x08e5…a080`) moved up to 6 times more than its Swap events show. The Pons coins' main outside pools are hookless,
    with fees of 0.8–3 %.
  - A plain coin's contract is checked first, busiest coins first, one a minute (`RH_V4_CHECKS_PER_SLOT`). It is refused
    when its owner or an admin role can mint, upgrade, blacklist, pause, set taxes or hooks, or switch trading; when it
    has a built-in tax; when it is not 18 decimals; and when it is a major, stablecoin or tokenized stock. On 15 known
    coins the check matched a manual review.
  - Its creator is the sender of its first pool's initialization, with the same history inputs as a Pons deployer. Its
    age counts from that pool. What only a Pons launch records reads as unknown.
  - Nothing of this runs in front of a minute: the stream keeps the pass's logs after the minute is written, and the rest
    runs mid-minute once that minute is written and no live order waits on either chain. Only the contract checks read
    the network: the public RPC, once per read, never after 40 s into the minute.
  - A pool goes live with its coin's meta in one commit, between two passes, so the stream indexes every swap from the
    next block on. A plain coin trades only after the engine has watched it for 3 hours, the longest feature window.
  - `fly-trader rh-v4-backfill` (its own process) imports every pool's key since block 0, so pools older than the
    console's watch can be found. It then backfills each live pool's history before it went live.
  - A coin with several live pools takes each minute from the one with the most swaps, as on Solana. A non-Pons pool's
    swaps carry its LP fee. WETH counts as ETH.

### The selector

- **A strategy's win filter chooses only its cut-off, at the strategy's own line, and must beat having no filter.**
  - Before, the filter searched the line too. In selector #154 it moved `ev`'s line from 0.038 to 0.115, which `ev`'s live
    scores never reached, so `ev` stayed deployed but never traded.
- **The book keeps the passed strategies, and the combination rule, that together do best on the selection half.**
  - Every subset of the strategies that passed is scored as one book under each rule. A strategy the book does better
    without is dropped in the open, as its own "combination" row with the numbers.
  - The combination step no longer says a rule "made more" when no book cleared the bars.

### Training

- **A corpus rebuild never retires a model.**
  - The corpus build versions (`mature.AGG_VERSION`, `rh/corpus.RH_AGG_VERSION`) say when the corpus files are rebuilt,
    not what a model's inputs, labels or costs mean. They are no longer part of a model's definitions.
  - Before, raising one retired every selector and fly and stopped all trading until a retrain and replay, even for data
    already in the corpus. Models, flies and replay verdicts that still carry the old keys stay current.
  - A changed or missing definition still retires a model, as before.
- **A rebuild of more than three days runs in a child process at the lowest CPU priority.**
  - Re-featuring the whole archive takes about 5 hours (~100 s a day). It no longer shares the console's interpreter with
    the live minute pipeline. A day's routine build stays in the console, as before.
- **The wallet skill counts SOL-quoted legs only.** A leg quoted in another token counted its amount as SOL.
- **The fly's training writes a checkpoint after every epoch, and resumes from it.**
  - Before, a bootstrap (10–20 hours) kept its progress in memory only. A crash or a stop lost every finished epoch,
    and training could not go on past its epoch cap.
  - Now each epoch saves the weights, the optimiser, the history, the best epoch so far and the random state. A stopped
    or crashed bootstrap resumes after its last finished epoch, and a finished one can train on past the cap it ran under.
  - A checkpoint written for other training data is set aside, never resumed. The live bootstrap deletes its checkpoint
    once the fly is saved.
- **A new fly may race once its calibration week made money over 30 trades, the race's own minimum (was 100).**
  - The wallet trades the selector's decisions until the fly wins its race, so the calibration week need not prove more
    than the race will. A quiet week (2026-10-15..21) gave the new fly 88 trades at +2.96%, which the old bar refused.
  - A losing calibration week still never deploys a fly. The Kalshi fly keeps 100.

### The console

- **The fly decision inspector shows the token's price and volume in the minute the fly last scored it.** Each has a
  green or red arrow for its move over the five minutes before: the price against the close five minutes earlier, the
  volume against the five minutes' average. Both are plain decimals, never scientific notation.
- **The Overview's open positions table fits its card without scrolling sideways, from 1200 px wide up.**
  - The card takes seven twelfths of the row and the wealth chart five, the other way round from before. The chart
    still shows its whole history.
  - The table's headers wrap onto two lines, its cells pad less, and a long token name ends in an ellipsis.

### Platform

- **The archive's hour files keep every venue's SOL-quoted trades, not only pump.fun's curve and PumpSwap.**
  - Meteora DLMM and DAMM, Raydium, Orca and other launchpads' curves add about a third to the rows (~90 MB an hour).
    The lifecycle events keep the quote mint. Both files are written atomically and the trades file says what it keeps.
  - `fly-trader refetch-archive` downloads the older hours again in its own process, 2 at a time (`REFETCH_PARALLEL`).
    It starts no download while the live stream is more than 15 s behind (`REFETCH_MAX_LAG_S`), leaves the newest 6 hours
    to the console, and rebuilds each finished day itself. About 4,500 hours, roughly 2.7 TB of downloads; run it under
    `nice -n 19` only after the console runs this code. Progress: `ui_settings['replay_refetch_status']`.
  - A day is rebuilt whenever one of its hour files is newer than its aggregate.
- **The stream relay forwards pump.fun graduates without the "pump" suffix and every SOL-quoted DLMM trade.**
- **A stream relay is ready, but switched off.**
  - `stream_relay/` holds PumpAPI's stream on a server near its source. It forwards only the events and fields the
    minutes use: about 33 KB/s at the busiest minute, instead of the whole stream.
  - It serves them over TLS with a token, and resumes without loss after a dropped connection.
  - With `SOL_FEED=relay` it becomes the minutes' clock, and this machine's own PumpAPI connection stays as its backup.
  - Setup is in `stream_relay/README.md`. `fly-trader relay-check` tests a relay without switching anything.
  - New settings: `SOL_FEED` (default `pumpapi`), `STREAM_RELAY_URL`, `STREAM_RELAY_TOKEN` and `STREAM_RELAY_CA_FILE`.
- **A Helius decoder is built, but switched off** (`SOL_FEED=helius`).
  - It turns pump.fun and PumpSwap transactions into PumpAPI's events exactly as the archive has them: 312 of 312 events
    per sampled slot, and trades, creates and migrations field for field.
  - Helius's websockets deliver only about 1 MB/s in all to this machine, and drop trades when the market is busy.

### Tools

- **`tools/make_seed.py` judges the stored replay verdict as the fly session and `apply-release` do,** with the corpus
  build versions set aside (`selector.defs_match`). It compared the verdict's definitions exactly, so the corpus rebuild
  that retires no model still blocked a release.
- **`tools/latency_probe.py` and `tools/latency_report.py` measure the minute pipeline from outside the console.**
  - They sample, four times a second, when the stream publishes each minute, what SQL the console is running, when each
    book's status lands, the console's CPU and every live order. The report turns that into per-minute timelines.
  - They're read-only and need no restart. Run them before and after a change to the minute pipeline.
  - The 2026-10-19 baseline of the old code is in `logs/latency_baseline_20261019/`. A minute was ready a median 6.4 s
    after its end (p90 16.9 s). Almost all of that was the wait for the stream to publish the minute; everything after
    publishing took 0.7 s.
- **`tools/strategy_study/` re-checks the trading strategy against fresh data without saving a model.**
  - It runs the trainer's own capitulation fit and judges it on the trainer's selection half, evaluation half and holdout.
  - Then it compares the live selector's decisions on days after its training, sells the same trades after every hold
    from 10 to 480 minutes, and tests floors on liquidity, volume, activity, age and wash share.
  - It is safe to run beside live trading. The dataset is built in a separate process and read from disk, and a guard
    stops the run if the live console's minutes slow down or its memory is squeezed.
  - The 2026-10-19 run kept selector #154's strategy and 240-minute hold. #154 made +8.6% per Solana trade on the 16 days
    after its training, against +8.9% in its backtest. Holds from 180 to 480 minutes did about equally well, and no
    floor beat the noise.

## 2026-10-18, release 9: The Overview page charts each chain's setups, and the money's book comes first

Published to Hugging Face as signed release 9. Fly #157 and selector #154 are unchanged, and so are the definitions they
were judged on: no model, seed or infrastructure file changes.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.

### Console

- **The Overview page charts the selector's setups for the last 30 days, per chain.**
  - A setup is a buying chance: a token the selector picked while not holding it. Picks less than 30 minutes apart
    count once.
  - Each UTC day shows its setups beside the trades the selector took. A setup it did not trade was vetoed (dump veto,
    win filter).
  - Solana and Robinhood Chain sit side by side, so a quiet market on one chain shows against the other.
  - A day the selector book did not run, or ran only part of, is flagged. Few setups on such a day say nothing about
    the market.
- **The book's wealth and open positions sit near the top of the Overview page,** right below the summary and above the
  fly's brain.

## 2026-10-18, release 8: The live stats follow each live order, and empty token accounts close on their own

Published to Hugging Face as signed release 8. Fly #157 and selector #154 are unchanged, and so are the definitions they
were judged on: no model, seed or infrastructure file changes.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **Rent returned by an earlier `close-empty-atas` run** is in live wealth but not in realized P&L. Closes from this
  release on are booked.

### Live money

- **The live stats follow each live order.**
  - Once a live order is booked and no other waits, the wallet is marked at once and the console's panels update then.
  - Before, the mark waited for the engine's next idle moment, and the race card refreshed only every 30 seconds.
- **Empty token accounts close on their own, and their rent is booked.**
  - A sale that empties a token account no longer closes it on the spot, which held up the next live order.
  - The account now closes the same minute: mid-minute, on a thread of its own, while no order is waiting. The wallet
    is also checked for empty accounts at start and every hour, so none is left holding rent.
  - If an order arrives during a close, the order goes first. The close is booked once it lands. Until then, swaps
    read their fills from their own transactions, so the returning rent never counts as part of a trade.
  - Every close credits the books: the rent a first buy set aside comes back, and the close's fee goes to the sale
    that emptied the account. If the rent was paid before deposits were tracked, the whole refund goes to that sale.
  - Before, `close-empty-atas` only marked deposits as returned. The rent from accounts opened
    before deposits were tracked reached the wallet, but no trade was credited with it.
  - `fly-trader close-empty-atas` now leaves the live book's held tokens alone and prints what it booked.

## 2026-10-18, release 7: A live buy costs what its paper twin does, and the fly learns again

Published to Hugging Face as signed release 7. Fly #157 and selector #154 are unchanged, and so are the definitions they
were judged on: no model, seed or infrastructure file changes.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **New columns are added on start:** `deposit_sol` and `deposit_refunded` on `positions`.
- **If your fly's learning froze** (the console's model page says learning is frozen), lift it with Resume learning once
  this release runs.

### Live money

- **A live buy costs what its paper twin does.**
  - The ~0.0015 SOL that a first buy of a token pays to open its token account is a deposit. The account's close
    returns it.
  - It was booked as part of the buy, so live buys looked 1–3 % bigger than paper and their entry prices 1–3 % higher.
  - The deposit is now kept apart from the buy and counted in live wealth until the close returns it. Only the close's
    fee is the position's.

### The fly

- **It learns again, and one strategy's trouble no longer stops the other's learning.**
  - On 2026-10-13 the rollback checks froze all of the fly's learning after rolling ev back three times in three days.
  - ev cannot learn (its learning rate is 0), so there was nothing to roll back. The IC check had tripped only because
    the selector's own ev ranking had a bad day (IC −0.10 to −0.13).
  - Capitulation, which was learning, stopped too. Five days of decay then erased what it had learned, and the
    re-bootstrap the freeze asked for never ran.
  - The checks now judge only what learning did. A strategy that has learned nothing trips none. The IC check compares
    the fly with its frozen copy on the same rows instead of with zero, and the replays count it the same way.
  - Reaching the rollback limit freezes that strategy's learning only.
- **One fly's operator commands reach it.**
  - The Solana and Robinhood Chain books share one memory. Before, whichever book's minute ran first took a pause,
    resume or rollback, and a resume could reach only the book that did not need it.
  - The Robinhood Chain book also kept learning into the shared memory while the Solana book was frozen.
  - Only the Solana book takes these commands now, and the Robinhood Chain book's learning follows its pause and freezes.

## 2026-10-18, release 6: A restart never holds a sale back, and Kalshi orders go first

Published to Hugging Face as signed release 6. Fly #157 and selector #154 are unchanged, and so are the definitions they
were judged on: no model, seed or infrastructure file changes.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.

### Live money

- **A restart no longer holds a sale back.**
  - The minute-boundary clock now starts with the trading engine. Before, it waited for the books to load and the
    engine to warm up, about four minutes after a restart or an update.
  - On start it sells at once anything that came due while the console was down.
  - Each chain has one live mirror per process, made by whichever comes first: the clock, or the fly's first live
    minute. A position without a hold of its own waits for the fly to load.
- **Kalshi orders go first too** (Kalshi live trading is off by default).
  - The fly's taker buys, maker posts and cancels, and a kill switch's liquidation go out the moment it has decided.
  - Everything else comes after: the paper books' new positions and orders, their marks, the exchange's settlements
    and fills, learning, calibration and state.
  - A paper order the plan cancels cancels its live twin in the same step.
  - The subaccount's cash is read before the orders only when there are taker buys.
  - A kill switch tripped by a minute's wealth mark liquidates with the next minute's orders.
  - The Kalshi feed announces a written minute at once, and the engine no longer waits 4 seconds for it.

## 2026-10-17, release 5: Live orders go first, and live trades what paper trades

Published to Hugging Face as signed release 5. Fly #157 and selector #154 are unchanged, and so are the definitions they
were judged on: no model or seed file changes.

### Upgrading

- **Nothing to do on a Docker install:** its updater installs this release within the hour, as usual.
- **New columns are added on start:** `fee_v` on the Robinhood Chain swap and minute tables, `hook_fee_v` on its pools,
  and `outcome`, `fill` and `fill_score` on `fly_scored`.
- **Robinhood Chain installs:** TSLA-quoted coins were valued about 2,430× too high since 2026-09-05. TSLA's reference
  path ended at USDG, so its USD price was read as ETH.
  - The price scan now finds again any stored path that stops short of WETH, on its first pass, and prices these coins
    in ETH from then on.
  - Their minutes from before keep the USD scale. The engine treats the jump as a scale break and leaves each of these
    coins out until it restarts more than a day after the change.
- **New settings,** all with defaults: `MAX_ENTRY_CHASE` (0.03), `ENTRY_RETRY_MIN` (2), `ENTRY_MAX_LAG_S` (90),
  `CIRCUIT_COOLDOWN_S` (900), `FLY_OUTCOME_FROM_BOOK` (on), `FLY_FILL_PATHWAY` (on), `FLY_FILL_ALPHA` (0.02),
  `FLY_FILL_HALF_LIFE_DAYS` (14), `FLY_FILL_RANGE` (0.05), `RH_TX_FEE_MULTIHOP_ETH` and `RH_HOP_FEE`.

### Live money

- **Live orders go first, on both chains.**
  - The wallet's scheduled sales go out the moment a minute ends, from a thread of their own, before the feed has
    written the minute.
  - Its buys go out as soon as the fly has scored the minute.
  - Paper trades, the fly's learning, the selector's minute, the wealth mark and all other bookkeeping come after.
  - Before this release, Solana orders left 9–27 s after their minute ended and Robinhood Chain orders 5–39 s (once 207 s).
    A sale's booking also waited for the paper work to finish.
  - The Solana feed now announces a written minute at once instead of on its 5-second status, and the engine looks for
    it every 0.25 s.
- **Live trades what paper trades, when paper trades it.** These fixes come from a live-against-paper audit on
  2026-10-17:
  - A live position's hold now runs from its decision's minute, not from its fill. Live had sold 74–90 s after paper on
    every trade, once into a dump: +13 % on paper, −1.4 % live.
  - A Solana sale that empties its token account closes it, and the ~0.0015 SOL of rent comes back onto the position.
  - A buy is refused before signing when its quote is more than `MAX_ENTRY_CHASE` (3 %) above its paper fill.
  - A buy that failed without moving anything is retried, re-sized, for `ENTRY_RETRY_MIN` (2) minutes while paper still
    holds the token.
  - The circuit breaker re-arms `CIRCUIT_COOLDOWN_S` (15 minutes) after its last failure. Robinhood Chain failures
    count on its own circuit.
  - No book buys on a minute traded more than `ENTRY_MAX_LAG_S` (90 s) after it ended.
  - A sale or a mark in a quiet minute pays the coin's last known pool fee; Robinhood Chain coins quoted in another
    asset pay their multi-hop route.
  - Every paper entry the wallet did not take is recorded with the reason.
  - Solana live positions show their strategy and hold.
- **Robinhood Chain orders:**
  - A swap whose receipt timed out is settled by recovery, never failed and sent again, so it cannot buy twice.
  - Buys climb the slippage ladder like sales.
- **The kill switch** now trips from the wealth mark taken after the minute's orders. With `KILL_SWITCH_LIQUIDATE`, its
  sales start at the next minute boundary.
- **Fixed:** a test run could still reach Jupiter's `/execute`, which broadcasts a signed swap itself. It now refuses
  under a test run like every other send path. The database guard applies from its first line.

### The fly

- **It learns from outcomes and fills as mushroom-body pathways.**
  - Its outcome pathway learns what each traded row made in its own book; for a row it did not trade, it learns the
    market label.
  - A fill pathway per strategy learns what the wallet's real fills added (live minus paper) once the live position
    closes.
  - Learned bad fills can veto a teacher trade.
  - A fill pathway whose predictions run against the fills over 7 days is reset.
- **It scores a minute before it learns from it,** so what it learns in a minute applies from the next one.

### Robinhood Chain

- **Quote assets are priced in ETH again:** a reference path must reach WETH, and a route split across several hops is
  followed to the end.
- **Hook fees are stored as taken / gross:** the hook takes its fee out of the pool's gross output, so a 1 % fee had been
  stored as 0.0099. Rows stored the old way are converted when read.

### The console

- **Trades by hour of day** on the Overview: a colourful 24-hour wheel per chain (Solana left, Robinhood Chain right),
  Highcharts' variable-radius pie. Each hour is an equal slice and its radius is the trades entered in that hour, every
  trade ever (the positions table plus every reset's archive), all books or live only, in UTC or local time.
- **Bar sparklines stand on zero:** a losing day hangs below the line and a quiet day is a dash.

### Platform

- **AMD GPUs through ROCm:**
  - `DEVICE=rocm[:N]` drives the GPU through a ROCm build of torch; `uv sync --extra rocm72` installs torch
    2.14.1+rocm7.2.
  - `docker-compose.rocm.yml` builds that torch into the image and gives the container `/dev/kfd` and `/dev/dri`.
  - It has not yet run on AMD hardware.
- **Fixed:** the replay assembler failed on a missing dependency. `pytz` is now declared.

## 2026-10-17: A new operator console

The Streamlit console is replaced by a web dashboard served by the same single process.

### Upgrading

- **Nothing to do for Docker installs:** the self-updater installs the new dependencies (FastAPI and uvicorn instead of
  Streamlit) from `uv.lock`, and the dashboard ships pre-built, so no Node is needed. Open <http://localhost:8501> as before.
- **Bare-metal installs:** `uv sync` (add your torch extra), then `uv run fly-trader ui`. The console now binds to
  `127.0.0.1` by default; Streamlit listened on every interface. Set `CONSOLE_HOST` to change it. Inside a container it
  binds the container's interface, so the published port still works.
- **A remote console** is still reached through an SSH tunnel. Requests that name a host other than
  `localhost`/`127.0.0.1` are refused; list extra names in `CONSOLE_ALLOWED_HOSTS` if you reach it another way.
- **New:** `fly-trader ui --observe --port 8599` serves the dashboard without hosting workers (a preview next to a running
  console; its controls are refused).

### Live money

- **The wallet can trade before the handover:** `LIVE_WITHOUT_HANDOVER=1` mirrors the fly's teacher-gated buys (the
  selector's buys and sizes, less what the fly's learning vetoes) onto the wallet as soon as signing is allowed, on
  Solana and Robinhood Chain, whoever holds the seat. The race still decides the seat. The default (0) keeps the old rule.
- **`fly-trader reset-paper`:** zeroes the paper race books' stats when live funds arrive, so they restart from
  `CAPITAL_SOL` / `RH_CAPITAL_ETH`. Their trades, fills, decisions and wealth marks are archived first. What the fly
  learned, its race clock, the live books and Kalshi are kept.
- **The console says live when it trades live:**
  - Overview's narrative, headline numbers and wealth chart follow the live book.
  - Trades opens on the live book.
  - The Safety page's money rows say what the wallet does.
  - The race card's "racing for" counts from the fly's own race clock, so a paper reset does not restart it.
- **Fixed:** `tools/publish_release.py` read the current release over TLS without root certificates (python.org's macOS
  Python) and counted the failure as "no release", so it would have published release 1 again. It now uses certifi and
  stops on anything but a 404.
- **Fixed, after it burned 0.06 ETH:** a test run could spend real money. While `.env` had `RH_LIVE_ENABLED=1` and the
  real RH key, a test that expected signing to be off sent two test payments of 0.03 ETH from the live RH wallet to its
  placeholder address `0x1111…1111` (transactions `0x063cbd4f…` and `0x5fd55d3d…`). Now `fly_trader/netguard.py` refuses
  every Solana or EVM broadcast and every Kalshi order, cancel or transfer from a test run unless it goes to a local test
  chain. Tests never load the operator's signing keys or live switches.
- **Fixed:** a SIGTERM killed the worker threads mid-step: uvicorn re-raises the signal once the server stops. The
  console now stops them in the app's shutdown and waits for them to flush.

### The console

- **One process, as before.** `fly-trader ui` still starts the worker threads and stops them on exit; it now serves a React
  dashboard (Dashtreme's horizontal layout with the fly-trader colours) from FastAPI.
- **Live without reloading.** Every panel is pushed over one WebSocket the moment it changes. Each panel is computed once
  for all open tabs.
- **Every page of the old console, with nothing lost:** Overview, Trades, Model & training, Data pipelines, Robinhood
  Chain, the four Kalshi pages, Processes and Safety & wallet keep their routes (`/kalshi`, …).
- **States are colour widgets** at the top of every page (paper or live, trading, selector, fly, training, feed).
  Charts, gauges and datatables (paging, search, copy, CSV, print) replace the Streamlit tables.
- **New:**
  - A fly decision inspector: click any token for the fly's score against its teacher's and the buy line over time, what
    it bought and why, and the synapses it has learned most.
  - A live fly ticker, with a toast for every live-money buy, sell and fill.
  - Brain playback: replay the last 24 hours of the fly's activity, and click a neuron to follow its history.
  - Global search (token, mint, Kalshi ticker, transaction signature), a notifications bell, and a Logs page that tails
    every worker's log file.
- **Safer controls.**
  - Every state-changing button asks for confirmation and says what it will do.
  - The server enforces the rules the old console only showed: no reset while its engine runs, one withdrawal at a time
    per chain, the withdrawal re-planned and its blockers re-checked on the server.
  - The console refuses requests from other sites. A web page open in the same browser cannot press its buttons.
- **Fixed:**
  - The Kalshi model page no longer stops with an error after its first panel.
  - A dormant Kalshi (no `KALSHI_API_KEY_ID`) hides its status, worker cards and safety panels, and the console no longer
    shows part of the Kalshi key.
  - "Re-bootstrap" starts the trainer when it is not running.
  - A feed that runs as a CLI process no longer shows as stale.

## 2026-10-11: Robinhood Chain, and a fly that starts as its selector

Published to Hugging Face as signed release 1. Ships fly #157 (network) with selector #154, both trained on Solana and
Robinhood Chain rows together.

### Upgrading

- **Docker installs from before October 2026 must rebuild once:** `git pull && docker compose up -d --build`. The old
  image cannot verify signed releases, so it stops updating after this release. Data, the fly's learned state and
  open positions are kept.
- **Robinhood Chain is off by default** in the distribution. To turn it on, set `RH_ENABLED=1` and `ENVIO_API_TOKEN` (an
  Envio HyperSync token; the free tier works) in `.env`.
  - Indexing the full history from 2026-08-04 takes about 30 GB.
  - Setting `RH_START_DAY` about 40 days back is enough to trade.
- **New settings:**
  - `FLY_SCORE` (default `teacher`), `FLY_TEACHER_GATE` (default on), `FLY_LEARNED_VETO` (default 0.02) and `FLY_SIZING`
    (default `kelly`).
  - Robinhood Chain: `ENVIO_API_TOKEN`, `RH_*`, and optionally `QUICKNODE_RH_API_URL` for transactions.

### The fly

- **It scores as its selector plus what it has learned** (`FLY_SCORE=teacher`).
  - On the first day its score equals the selector's exactly, verified live to 3e-8 on every row.
  - Its learnable mushroom-body pathway (the plastic KC→MBON synapses) adds a correction, learned from realized returns,
    that starts at zero.
  - It therefore learns only where the selector is wrong.
  - The earlier fly was a distilled copy of the selector, accurate overall but not at the buy line: it ranked the
    selector's top 1 % of candidates only about 0.6-correlated.
- **It buys only what the selector buys** (`FLY_TEACHER_GATE`).
  - The selector's trigger, buy line, win filter, dump veto and fail-closed rules decide every row.
  - The fly's learning can drop a selector trade (a learned veto: its score more than 0.02 below its starting score) but
    can never add one.
  - Ungated, the fly had bought rows the selector rejected; those rows averaged −25.9 % per trade.
- **It sizes each buy exactly as the selector sizes it** (`FLY_SIZING=kelly`): the selector's score, buy line and Kelly
  table for that row.
- **It learns from the selector's trades,** live and in the replay, after a restart too. It no longer learns from rows
  above its own buy line.
- **It never trades without its teacher.** A fly whose selector cannot be loaded enters nothing. A release install now
  points the fly at the shipped selector's new database id. Before that fix, the Docker boot test found a fresh install
  running the fly ungated.
- **Replay verdict** (2026-09-24 to 10-09, the fly against the selector itself):
  - Solana +3.78 % per trade over 308 trades.
  - Robinhood Chain +2.66 % over 1,477 trades (selector +2.63 %).
  - Random picks lost 4.4–4.6 %.
- **Smaller changes:**
  - The fly calibrates on days its teacher never saw.
  - A NaN mean can no longer pass the deploy gate.
  - A second chain's teacher gets 28 days of its own data before the replay starts.
  - `fly-replay --chains` re-judges one chain and keeps the others' verdicts.

### Robinhood Chain (new)

- **Pons memecoins traded beside pump.fun.** It trades tokens launched on Pons V2 after they graduate into Uniswap v4 pools
  with the Pons hook.
  - Each chain has its own books in its own unit (Robinhood Chain in ETH), with its own bankroll, kill switch, handover
    and verdict.
  - One selector and one fly cover both chains. A chain trades only if its own replay verdict passed.
- **Its own indexer.** It reads launches, graduations, swaps, the base assets' prices and 1-minute rows.
  - Logs come from Envio HyperSync, in one query per pass.
  - Minutes land about 15–25 s after they close (they took 35–95 s at first).
  - If HyperSync fails, the official RPC carries the feed until it recovers.
  - RH minutes up to 240 s old are still traded (`RH_TRADE_LAG_S`).
- **Live trading** (`RH_LIVE_ENABLED=0` by default):
  - Swaps route through KyberSwap, with a Uniswap v4 fallback.
  - One transaction is in flight at a time, booked from measured balances.
  - It recovers after a crash and is reconciled against the chain.
  - It has its own circuit breaker (circuit 3).
  - `fly-trader rh-smoke` runs a tiny mainnet round trip.
  - A QuickNode endpoint (`QUICKNODE_RH_API_URL`), if set, carries transactions. Its free plan caps log queries at 5
    blocks, so logs stay on HyperSync.
- **Costs:** the Pons hook fee and creator tax (0.99 % per side at the median), price impact and gas.
- **Console:**
  - A chain picker switches the Overview and Trades pages.
  - A Robinhood Chain page shows the indexer, quote-asset prices and the ETH wallet.
  - Safety & wallet shows both chains' bot wallets in USD and withdraws only to your own wallets.

### Docker distribution

- Runs the development line's code again, merged instead of hand-ported (it had fallen about 35 commits behind).
- **Signed releases only.**
  - The container installs a release only if its manifest is signed by a key in `release/allowed_signers`, its number
    is higher than the installed one, and every file matches its hash.
  - Releases carry no `.git*` file and no model they do not name.
  - Startup removes model files an earlier release left behind.
- **Models are accepted whether or not Robinhood Chain is on.** Before release, an install with RH off would have
  rejected the combined models and crash-looped at boot.
- The Robinhood Chain reference table ships in the seed.
- Kalshi ships dormant: no worker starts, and its pages appear only once `KALSHI_API_KEY_ID` is set.

### Kalshi prediction markets (development line)

- Under development, not traded in the distribution. Covers:
  - an outcome-blind event corpus
  - a selector judged by a weekly sign test
  - maker and taker arms
  - a visual fly

### Fixes

- **Schema changes no longer deadlock live workers.** An unchanged schema is skipped, and a changed one waits at most
  5 s for a lock, then retries.
- **The RH paper books had made no trades.** A day's wallet-skill table did not exist yet when its minutes were scored.
  Tables are now written ahead of their day, and the stream falls back to the newest one.
- **HyperSync could stall for 76 s.** A dead server address hung new connections; connections now time out in 5 s and
  are kept alive.
- **The RH price scan ran about 270 queries per pass.** It now reads every price cursor at once.

## 2026-09-24: Fly #107 taught by selector #100

- The selector was retrained on real fees, and the fly was bootstrapped from it.
- The container keeps itself current from Hugging Face.

## 2026-09-22: First distribution

- Fire-and-forget trading in Docker, with the fly, its teacher selector and their connectome.
