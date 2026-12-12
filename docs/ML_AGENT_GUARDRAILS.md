# ML & Quantitative Modeling Guardrails for Coding Agents

> **Audience:** Coding agents modifying `fly_trader/train/`, `fly_trader/brain/`, `fly_trader/kalshi/`, `fly_trader/rh/`, or `fly_trader/agent/` (`fly_session.py`, `selector_session.py`, `minute_engine.py`).
>
> Every rule below corresponds to a real defect previously introduced and audited in this repository. **Do not violate these invariants to make a metric look better, to make a test pass, or to ship faster.**

---

## 1. Never Neutralize an ML Model Behind a Heuristic Crutch

- **Pitfall:** Setting `FLY_SCORE="teacher"` and `FLY_TEACHER_GATE=True` reduced the connectome `FlyNet` to a minor residual veto wrapper on top of the GBM selector, while `--no-blind-fly` certified the fly using the *selector's* own holdout picks.
- **Rules:**
  1. **End-to-end autonomy is the default (`FLY_SCORE="own"`, `FLY_TEACHER_GATE=False`).** The selector's role is to train/distil the fly and hold the live seat until the fly wins its paper-vs-selector handover race—not to permanently override the fly's own forward pass.
  2. **Never certify one model with another model's metrics.** `matched_pair.main(..., blind_fly=False)` must refuse to emit deployable OOS evidence for an autonomous fly (`oos["evidence"] = None`).
  3. **If a model fails gates, fix the model or data—never relax the gate or substitute a rule-based fallback silently.**

---

## 2. Strict Temporal Causality & Purge Discipline

Zero future information may cross *any* split boundary, feature computation, or hyperparameter search.

### 2.1 Holdout Withholding Happens First
- **Pitfall:** `train/wallet_skill.fit` previously ran walk-forward selection over all corpus days including `HOLDOUT_DAYS`, leaking holdout outcomes into wallet-skill horizon/lookback hyperparameters `(h, L)`.
- **Rule:** Every upstream hyperparameter search (`wallet_skill.fit`, `strategies.fit_stack`, `kalshi/selector.main`) **must withhold `HOLDOUT_DAYS` before any selection begins**.

### 2.2 Selection vs. Evaluation vs. Holdout Isolation
- **Pitfall:** `strategies.fit_stack` Step 3 previously picked the memecoin strategy subset and combination rule (`kelly` vs `score`) on the last `RECENT_BOOK_DAYS` of the *entire* walk-forward—which fell squarely inside the evaluation half (`ev`), contaminating `stack.deployable`.
- **Rule:** **Nothing may be selected, tuned, or re-verified on `ev` or `holdout_days`.** Recent-window book selection (`RECENT_BOOK_DAYS`) must use the trailing window of the **selection half (`sel`) only**.

### 2.3 Hold-Duration Purge Gaps Everywhere
- **Pitfall:**
  1. `strategies.fit_keep` had no purge for memecoins (`ds.label_ts is None`), allowing forward returns spanning up to 240 min (4 h) on the evening before `holdout_days[0]` to bleed into holdout.
  2. `fly_selector.train_fly` built its early-stopping validation split with `rng.permutation` across 1-minute bars, leaking adjacent autocorrelated bars across train and validation.
  3. `kalshi/fly.deployed_teacher` distilled a full-fit Kalshi selector that had already trained on the fly's calibration week (`blind` was neither saved nor checked).
- **Rules:**
  1. Memecoin `fit_keep` must purge `max(HOLDS_MIN) * 60 + 60` seconds before `min(exclude_days)`.
  2. `train_fly` validation must be a **chronological tail split** with a hold-duration purge gap between training and validation rows—never a random permutation.
  3. Both memecoin and Kalshi `deployed_teacher(..., calib_start=...)` must require a `blind` refit (or `trained_through`) ending at least `PURGE_DAYS + 1` days before `calib_start`, falling back to a clean refit on `train` otherwise.

### 2.4 Strictly Causal Features
- **Pitfall:** `rh/corpus.py:_meta_extra()` queried the all-time median `fee_rate` across all of `rh_minutes` (future and past) and baked that future fee into historical `exit_cost_0p1` features and labels.
- **Rule:** Never aggregate across future timestamps when building features. Pool/hook fees must be updated causally minute-by-minute (`mature.build_day` carrying forward the last observed `fee_rate` from `D-1` lookback onward, matching live `MinuteEngine._features`).

---

## 3. Honest Execution Simulation & No Hindsight Filtering

### 3.1 Never Filter by Realized Fill/Outcome Before `taken_idx`
- **Pitfall:** Kalshi `maker` walk-forward `oos`, `fly_calibrate`, and `kalshi/fly_replay` previously masked out unfilled maker rows (`& np.isfinite(maker_lab)`) *before* `taken_idx`. That gave the backtest 20/20 hindsight to skip unfilled quotes without locking up the market and jump directly to the future minute that filled.
- **Rules:**
  1. Train the Kalshi maker classifier on filled rows (`train_mask = rows & np.isfinite(y)`) so it estimates $P(Y=1 \mid \text{filled}, X)$ (accounting for adverse selection), **but predict on all candidate rows** (filled and unfilled).
  2. Run `taken_idx` on **all posted quotes** using `kalshi/strategies.hold_s(ds, "maker")`: settlement hold (`ds.hold_s`) on filled quotes, and resting-order lockup (`min(ds.hold_s, KALSHI_MAKER_TTL_H * 3600)`) on unfilled quotes.
  3. Drop unfilled `NaN` returns **only after `taken_idx`**.
  4. In `fit_stack` Step 4b (correctness bands), always recompute `taken_idx` on the post-cut mask (`te1`) and require `beats_random_removal` rather than freezing pre-cut indices.

### 3.2 Prevent Impossible Simultaneous Positions
- **Pitfall:** `kalshi/decisions.py` keyed `mint = tick * 2 + side`, letting `taken_idx` hold simultaneous YES and NO positions on the same binary market.
- **Rule:** Key `mint = tick.astype(np.int64)` in `kalshi/decisions.py` and `mint = r["ticker"]` in `kalshi/fly_session.py` calibration/governance so at most one position is active per market.

### 3.3 Plasticity Labels Must Match What the Channel Models
- **Pitfall:**
  1. Kalshi maker plasticity updated on *unfilled* quotes (whose conditional win rate $P(Y=1 \mid \text{unfilled}, X)$ differs sharply from $P(Y=1 \mid \text{filled}, X)$), pulling calibration away from adverse-selected fills.
  2. Live memecoin fill-residual learning (`fly_session._outcomes`) compared live fills that exited via `crash`/`take_profit` against paper holds that exited normally (or vice versa), contaminating execution-quality residuals with exit-timing noise.
- **Rules:**
  1. Update Kalshi maker plasticity **only on filled orders**.
  2. Exclude live/paper pairs with mismatched `forced_exit_kind` from fill-residual learning.

---

## 4. Outlier Clipping, Honest Baselines & Statistical Gates

### 4.1 Uniform Return Clipping
- **Pitfall:** `beats_random_removal` clipped returns to `[-1.0, RANDOM_REMOVAL_CAP]` (`+200%`), while `score_trades`, `fly_calibrate`, `fly_replay`, and `versus_deployed` summed raw unclipped returns—allowing a single `+226,678%` moonshot to dominate strategy selection, buy lines, profit factors, and incumbent comparisons.
- **Rule:** Clip returns consistently to `[-1.0, RANDOM_REMOVAL_CAP]` everywhere trade totals, means, profit factors, calibration tables, or comparisons are computed.

### 4.2 Arm-Matched & Quantity-Matched Evaluations
- **Pitfall:**
  1. `kalshi/fly_replay._governance` correlated predicted **edge** (`p̂ - eff_price`) against binary settlement `y ∈ {0, 1}`. High-price favorites have small edges and ~95% win rates, while low-price longshots can have larger edges and ~25% win rates—producing bogus negative IC triggers.
  2. `kalshi/fly_replay._verdict` judged `maker` trades against a random `taker` baseline (`ds.fwd_pess`), handing the maker arm a free ~3–5% spread advantage over random.
- **Rules:**
  1. Always correlate predicted **edge** against **realized arm net return** (matching live `kalshi/fly_session.py`), never against raw binary outcome `y`.
  2. Always compare Kalshi trades against an **arm-matched random baseline** (`maker` vs random `maker` with the same fill model, maker fees, and TTL lockup; `taker` vs random `taker`).

### 4.3 Plasticity Must Prove It Beats Frozen (With Per-Chain Fallback to Frozen)
- **Pitfall:** Both memecoin and Kalshi replays excluded `alpha = 0` (frozen) from selection (`t["alpha"] > 0`) and logged `plastic_beats_frozen` as informational only without enforcing it in `gate()`. Plasticity that actively degraded the frozen bootstrap still passed and deployed—or conversely, a strong autonomous frozen bootstrap was blocked when a selection-half plastic config overfit and failed on the evaluation half.
- **Rules:**
  1. Include `alpha = 0` in config selection so frozen wins whenever no plastic config strictly improves selection profit.
  2. Enforce `plastic_beats_frozen` in `gate()` whenever any strategy selects `alpha > 0`.
  3. Allow an all-frozen autonomous fly (`alpha = 0`) to pass `gate()` if it clears trade count, positive mean, random baseline, `edge_p <= EDGE_P` (and Kalshi's weekly sign test when `weeks >= 5`).
  4. **Per-chain fallback from plasticity to frozen:** On each chain independently (and on Kalshi), if the selection-half plastic config fails `gate()` (e.g. fails `plastic_beats_frozen` or `edge_p <= EDGE_P`) while the frozen bootstrap (`alpha = 0`) passes `gate()`, fall back that chain to `alpha = 0` (`fallback_to_frozen = True`, recording `plastic_attempted` for auditability). Never leave `out["chosen"]` dependent on evaluation-half labels, and ensure live `FlyBook._chain_cfg` loads each chain's own `(alpha, half_life_days)` (freezing both outcome and fill pathways when `alpha == 0`).

### 4.4 Blind-vs-Blind Incumbent Comparison
- **Pitfall:** `selector.versus_deployed` scored the incumbent's full-fit `stack` (which trained on part or all of the challenger's holdout) against the challenger's out-of-sample `blind` refit, creating an artificial incumbent bias.
- **Rule:** Prefer the incumbent's holdout-blind `blind["models"]` whenever its `fit_through < holdout[0]`; otherwise restrict comparison to post-`trained_through` days when at least 3 OOS days exist, and explicitly flag `incumbent_in_sample=True` if unavoidable.

### 4.5 Calibration & Shadow Governance Parity
- **Pitfall:** Live `fly_session._calibrate` and `kalshi/fly_session._calibrate` calibrated `plastic` and `frozen` independently on their own scores (putting the two arms on different lines so shadow governance measured line drift instead of plasticity). Kalshi also used the memecoin `"total"` rule instead of `"significance"`.
- **Rule:** Calibrate **once on `frozen_score`** (using `"significance"` on Kalshi) and copy `(line, sizing)` to both `plastic` and `frozen` arms, matching replay.

---

## 5. Training–Live Parity & Multi-Chain Isolation

### 5.0 Permanent Rule — One Selector, One FlyNet, and One Replay Per Chain (Never Pool Chains)
- **Incident (2026-12-05..08):** Pooling Solana (~85% of rows) and Robinhood Chain (~15% of rows) into one combined selector (`#1507`) and one shared `FlyNet` (`#1530`) let Solana's noisy distribution dominate shared buy lines (`ev` threshold `0.0603 → 0.2335`, `capitulation` `0.0642 → 0.1005`), cutting RH out-of-sample trade count by ~8× and total net return by **3.8×–5.9×** compared with `#791`.
- **Mandatory rules (for Solana, Robinhood Chain, and every future chain added to `markets.MARKETS`):**
  1. **Independent corpus build per chain:** Always pass `chain=<c>` to `decisions.build(..., chain=c)` for all production selector training, `FlyNet` bootstrapping, `fly_replay`, and `matched_pair`. Never pool rows from multiple chains into a single selector or `FlyNet`.
  2. **Independent selector per chain:** Each chain fits its own strategy stack, feature groups, holds, triggers, lines, veto, and sizing strictly on its own curve (`markets.RULES["own_selector"][c] = True`). `selector.data_version(c)` stamps `"chain": c` and only `c`'s own cost/skill definitions so adding or tuning one chain never invalidates another chain's snapshots or walk-forward caches (`strategies._cache_path`). `selector.chain_verdict` and `selector.is_current(..., chain=c)` must strictly refuse any snapshot trained for a different chain — even when explicitly pinned.
  3. **Independent `FlyNet`, `fly_replay`, and live `FlyBook` per chain:** Each chain distils strictly its own deployed selector (`fly_selector.deployed_teacher(..., chain=c)`), maintains its own version (`fly_selector.fly_version(c)`), checkpoint (`fly_selector.checkpoint_for(c)`), replay verdict key (`markets.for_chain(c).replay_key`), command key (`fly_command_key`), plastic state file (`state_<c>.pt`), and independent live `FlyBook` (no cross-chain `brain` sharing in `minute_engine.admit_books`).
  4. **Adding a new chain checklist:** Register its `MarketSpec` in `fly_trader/markets.py` (with `own_selector: True`, `chain_verdict: True`, unique `replay_key`, `fly_command_key`, books, and status keys), register its corpus root in `train/decisions._roots`, add its chain-specific cost/skill keys in `train/selector.data_version`, and train/replay it independently via `--chain <c>`.

### 5.1 Other Training–Live Parity Rules
1. **Venue parity:** `corpus_meta.UNIVERSE_POOLS` must match live `ingest/pumpstream.FEED_POOLS` (`("pump-amm",)` only—never train on Meteora DLMM minutes that live never trades).
2. **Cost parity:** `decisions._label_exit_cost` and `minute_engine._features` (`info["ec"]`) must both apply `exit_cost.cost_at_size(..., market=RH, multihop=...)` for RH coins quoted in USDG/BTC/stock so training labels include `RH_HOP_FEE` and `RH_TX_FEE_MULTIHOP_ETH`.
3. **Unit normalization without breaking Solana identity:** Convert all unit-bearing RH inputs (`UNIT_LOG_COLS`, `UNIT_LIN_COLS`, and `vol_divergence`) to SOL-equivalent units once via `decisions.normalize_chain_units` (both in `decisions.build` and `minute_engine._features`). Leave Solana rows 100% bit-identical (`tests/test_solana_identity.py` must always pass), and do not double-convert inside `strategies.Strategy.value`. Restore native ETH `resq` (`* RH_ETH_PER_SOL`) only where a native-ETH bankroll simulator reads `log_liquidity_sol` (`fly_replay._dump_trades`).
4. **Symmetric chain verdicts:** `markets.RULES["chain_verdict"]` must be `True` for **every** chain so a model cannot silently deploy without passing that chain's own holdout.
5. **Thread-safe MPS inference across independent chains:** When multiple chains' `FlyBook` live phases execute concurrently in `_LIVE_POOL`, independent `FlyBook` instances on Apple Silicon MPS must synchronize forward passes on the shared `_MPS_LOCK` (while keeping separate per-book locks on CPU/CUDA and zero shared mutable weights or plastic state).
6. **Chain-scoped auxiliary models:** Train `P(clean)` (`fit_correctness` / `final_models`) only when `markets.chains_with("clean_gate")` is present in `ds` (`sol`), skipping it cleanly on chains where `clean_gate` is `False`.

---

## 6. Numerical & Control-Flow Hygiene

- **Deterministic plasticity stats:** Estimate `nu`, `fill`, `nu_fill`, and `outcome_rate_x` once at bootstrap over a large sample (up to 4,096 rows) and persist in `FlyModel.plastic_init`. Never initialize `nu` or fill compartments from a single tiny live minute (if loading a legacy checkpoint without `plastic_init`, warm up over `>= 256` rows).
- **`match_line` bisection:** Always verify the base invariant `n(0) <= target` (returning `s[0] + 1e-9` when tied top scores exceed `target`) and step back `lo` if lockup re-entry non-monotonicity produces `n(lo) > target`.
- **Safe numerics & edge cases:** Never call `np.polyfit` on constant arrays (use variance/covariance slope), guard missing class `1` in `predict_proba`, bound `n_cls` by `max(classes_, k) + 1` in multiclass veto, and let `fit_strategy` explore triggers across all holds if Pass 0 fails `base_ok` rather than stalling on the shortest hold. Clamp unit-scaled float32 linear features (`±1e18` in `decisions.normalize_chain_units`) and sanitize non-finite values before `np.arcsinh` (`scaling.RobustScaler.transform_into`) so raw outliers near `float32` max (observed on real RH corpus rows) never turn into `±inf`/`NaN` inside `FlyNet`.
- **Per-chain version bumps on any semantic change:** Each chain owns its own entries in `selector.SELECTOR_VERSIONS`, `selector.UNIVERSE_VERSIONS`, and `fly_selector.FLY_VERSIONS` (plus chain-specific corpus versions `AGG_VERSION`, `RH_AGG_VERSION`, `EVM_AGG_VERSION`, and `KALSHI_FLY_VERSION`). Whenever feature scaling, costs, universe, labels, connectome depth, or plasticity math change on one chain, bump **that chain's** version entry so stale models or walk-forward caches can never be mixed silently—without retiring unaffected chains' models or caches.
