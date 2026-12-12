# Backtest & Pre-Deployment Verification Checklist

> **Mandatory Gate:** Do **not** deploy new code, write to production `brain_snapshots`, update production `ui_settings`, restart live services, or overwrite `data/corpus/` parquets until every applicable check below has been executed and its concrete numbers recorded.

---

## 0. Isolation Safety Rules (Read First)

Live trading or indexing processes (e.g. `data/.rh_v4_facts.lock`, `pumpstream`, `rh` scanner, live mirrors) may be running on the host.

- **Never** write backtest outputs, scratch models, or walk-forward caches into `data/corpus/`, `data/brain/`, or production Postgres (`DATABASE_URL`).
- Redirect `strategies.CACHE_DIR` to a temporary/scratch directory during offline backtests.
- Pass `save_verdict=False` and `dump_trades=False` when running offline `fly_replay.run` / `kalshi/fly_replay.run`.
- Pass `check_version=False` to `decisions.build` / `kalshi/decisions.build` when backtesting against existing older-version corpus parquets without mutating them.
- Keep the git working tree completely clean (`git status` empty; never commit scratch artifacts or temporary models).

---

## 1. Automated Unit & Regression Suite

1. **Solana bit-identity (non-negotiable):**
   ```bash
   .venv/bin/pytest -q tests/test_solana_identity.py
   ```
   Solana feature values and labels must stay 100% bit-identical when modifying RH or shared multi-chain code.
2. **Audit remediation invariants:**
   ```bash
   .venv/bin/pytest -q tests/test_audit_remediation.py
   ```
   Verifies hop depths, `s_km` degree-norm init, end-to-end `D` propagation, multi-strategy masked diagnostics, chronological purged validation, `plastic_init` persistence, `match_line` invariants, `plastic_beats_frozen` gating, outlier clipping, RH multihop costs, causal `fee_rate`, Kalshi `mint = tick`, maker TTL lockup, fill-only maker plasticity, and blind teacher purge.
3. **Full test suite:**
   ```bash
   .venv/bin/pytest -q --tb=short
   ```
   Every test must pass (0 unexpected failures).

---

## 2. Corpus Builder Parity Check (Sample Day into Temp Dir)

Before triggering any full corpus rebuild (`build-mature` / `rh-build-corpus`):
- Run `mature.aggregate_day` on a sample replay day into a temp directory and verify:
  - Output metadata has current `AGG_VERSION` (currently `6`).
  - Zero `meteora-dlmm` legs enter the aggregate (`UNIVERSE_POOLS == ("pump-amm",)`).
- Run `mature.build_day` on a sample RH day into a temp directory and verify:
  - Output metadata has `RH_AGG_VERSION` (currently `2`).
  - `exit_cost_0p1` reacts causally to minute-by-minute `fee_rate` changes without future lookahead.

---

## 3. Memecoin Offline Backtest (Independent Per Chain: Solana, Robinhood Chain, and Any Future Chain)

Run **separately per chain** (`decisions.build(..., chain=c)`) on isolated real historical slices (`data/corpus/features_mature` for `sol`, `data/corpus/rh/features_mature` for `rh`, and each future chain's corpus). **Never pool chains into one selector or `FlyNet` (§5.0 of `ML_AGENT_GUARDRAILS.md`).**

1. **Data & unit sanity:**
   - Confirm each chain's `DecisionSet` contains **only** rows from that chain (`set(ds.chains()) == {c}`).
   - Confirm RH unit-bearing columns (`logvol_15m`, `log_liquidity_sol`, `dev_sol`, `vol_divergence`) are on SOL-equivalent scale while Solana rows are unchanged (`tests/test_solana_identity.py`).
   - Confirm RH non-ETH-quoted rows (`qc_stable` / `qc_btc` / `qc_stock`) carry higher exit costs than ETH-quoted rows of equal pool depth.
2. **Per-chain selector stack (`strategies.fit_stack` + `blind` holdout):**
   - Confirm Step 3 book selection runs inside `sel` only (never touches `ev`), and Step 4b (`clean_gate`) runs only on chains where `markets.for_chain(c).has("clean_gate")`.
   - Record each chain's own holdout results (`score_holdout_by_chain`) independently: trade count `n`, clipped mean, clipped total, win rate, PF, random baseline, and `deployable` flag.
   - Verify `versus_deployed` performs a blind-vs-blind comparison against that chain's incumbent where possible.
   - Verify cross-chain refusal: `selector.is_current(sol_meta, chain="rh")` and `selector.chain_verdict(sol_meta, "rh", pinned=True)` return `False`.
3. **Per-chain autonomous `FlyNet` bootstrap (`FLY_SCORE="own"`, `FLY_TEACHER_GATE=False`):**
   - Confirm `fly_selector.deployed_teacher(..., chain=c)` loads strictly chain `c`'s own deployed selector.
   - Train with real FAFB783 connectome (`K_STEPS = 6`, degree-normalized `s_km`) on chain `c`'s rows only.
   - Verify chronological purged validation MSE decreases cleanly across epochs.
   - Verify `diagnose` and `gate_check` pass across **all strategies** (`min(mbon_share) >= 0.10`, `max(mbon_saturated) <= 0.20`, `0.6 <= slope <= 1.4` on every head).
   - Verify `fly.plastic_init` is populated and finite.
   - Run `oos_report(ds, blind, fly, holdout_days)` and compare **autonomous fly vs blind selector vs random** on chain `c`.
4. **Per-chain plasticity replay (`fly_replay.run(..., chain=c, save_verdict=False)`):**
   - Verify `alpha = 0` (frozen) is included in candidate selection and verdicts persist to `markets.for_chain(c).replay_key`.
   - Record frozen vs plastic evaluation mean, random baseline, `edge_p`, `plastic_beats_frozen`, and chain `c`'s verdict.
   - Confirm `gate()` blocks any plastic config that fails to beat frozen, falling back cleanly to `alpha = 0` when frozen passes.

---

## 4. Kalshi Offline Backtest

Run on an isolated real historical slice of `data/kalshi/features`:

1. **Decision-set integrity:**
   - Confirm `mint` is ticker-level (no simultaneous YES + NO entries on the same ticker).
   - Confirm maker unfilled rows carry resting-order TTL lockups (`<= KALSHI_MAKER_TTL_H * 3600`) while filled rows carry full settlement holds (`ds.hold_s`).
2. **Kalshi selector (`fit_stack(..., spec=KALSHI)` + `blind` holdout):**
   - Confirm `maker` walk-forward scores all candidate rows (not just filled rows) while training on filled rows.
   - Record selection, evaluation, and holdout metrics (`n`, clipped mean, weekly sign test, random baseline).
3. **Visual `KalshiFlyModel` (`KALSHI_K_STEPS = 7` on `VISUAL_SUB`):**
   - Confirm photoreceptors reach KCs and MBONs (`kc_active > 0`, `mbon_share >= 0.10`, `mbon_saturated <= 0.20` across all strategies).
   - Confirm `deployed_teacher` enforces the `blind` purge against `calib_start`.
4. **Kalshi plasticity replay (`kalshi/fly_replay.run(..., save_verdict=False)`):**
   - Confirm governance IC correlates predicted **edge** against **realized arm return** (not binary settlement `y`).
   - Confirm maker plasticity updates only on filled orders.
   - Record frozen vs plastic mean, arm-matched random baseline, `edge_p`, weekly sign test, and `plastic_beats_frozen`.

---

## 5. Pre-Commit, Cutover & Release Sign-Off

1. **Zero second-order cutover regressions (mandatory before any restart or version bump):**
   - Audit `ui_settings` (`pinned_selector_snapshot*`, `fly_replay*`, `handover*`, `autostart`) and `circuit_state` (`entries_paused`, `kill_switch`) so stale pins or flags do not block newly qualified models or alter live risk unintentionally.
   - Verify funded live wallets and any open live positions remain visible and actionable (`Sell Now`, live wealth marks, `live_first` timed exits) throughout model/version transitions even while a chain's fly is `not trading`.
   - Never start long-lived live daemons (`fly-trader ui`, streams, runners) inheriting ephemeral sandbox proxy/SSL env vars; verify live stream + RPC health immediately after restart.
2. `git status` shows only intended tracked changes (no untracked scratch files, no stray checkpoints).
2. All commits are signed via SecretAgent (`git log --show-signature`).
3. Verify `CLAUDE.md` ("Live money first") and `docs/ML_AGENT_GUARDRAILS.md` remain accurate after any architectural change.
