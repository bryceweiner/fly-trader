# Connectome Fly Architecture & Plasticity Invariants

> **Audience:** Coding agents modifying `fly_trader/brain/connectome.py`, `fly_trader/brain/plastic.py`, `fly_trader/train/fly_selector.py`, `fly_trader/kalshi/fly.py`, or live fly sessions (`agent/fly_session.py`, `kalshi/fly_session.py`).

The core vision of `fly-trader` is **end-to-end autonomous trading through the Drosophila FAFB783 connectome (`FlyNet`) with three-factor mushroom-body plasticity (`PlasticBank`)**, distilled from the selector stack and verified out-of-sample before earning the live seat.

---

## 1. Empirical FAFB783 Connectome Parameters (Do Not Guess)

Measured directly on `data/brain/connectome/fafb783_d1bad40e798b.npz` and its `scale.json`:

| Property | Value | Operational Implication |
|---|---|---|
| Neurons `N` | `139,255` | Sparse message passing via `index_select` / `index_add`. |
| Edges | `2,676,274` | `s = 0.003683247` (`0.99 / spectral_radius_raw`). |
| `KC -> MBON` block `W_KM0` | `(5177, 96)`, `21,438` synapses | `s_km = 0.05893195` loaded by `Connectome` & `SubConnectome`. |
| MBON KC in-degree | min `0`, median `94.5`, max `1,062` | Raw `s_km` saturates 25% of MBONs (`u_max = 19.03`). |
| **Degree-normalized `s_km / sqrt(deg)`** | `u_sat = 1.0%`, `u_med = 0.200`, `u_max = 3.68` | Keeps high-degree MBONs unsaturated while low-degree MBONs stay active. |

### Minimum Hop Depths (`k_steps`)
- **Why `k_steps = 4` was broken:**
  - On memecoins (afferents -> PNs -> KCs -> MBONs -> DNs), 4 steps barely allowed a single pass from KCs through MBONs to descending neurons.
  - On Kalshi (`VISUAL_SUB`, `11,486` photoreceptors `VIS_R1R6` -> lamina/medulla/lobula optic lobe -> visual projection neurons -> KCs -> MBONs -> DNs), `k_steps = 4` yielded **`kc_reach = 3.9%` and `u_med = 0.000`**—a literally dead mushroom body!
- **Required defaults:**
  - Memecoin `FlyNet`: **`K_STEPS = 6`** (`kc_reach = 70.5%`, `dn_reach = 96.2%` on FAFB783).
  - Kalshi `KalshiFlyModel`: **`KALSHI_K_STEPS = 7`** (`kc_reach = 33–43%`, `u_med = 0.015–0.029`, `dn_reach = 96.3%` on `VISUAL_SUB`).
- **Rule:** Never reduce `k_steps` below these empirically verified depths without re-measuring `kc_reach`, `dn_reach`, `u_med`, and `mbon_saturated` on the real FAFB783 connectome.

---

## 2. `KC -> MBON` Initialization (`theta_km`)

- `Connectome.__init__` and `SubConnectome.__init__` must load and preserve `s_km` from `scale.json`.
- `FlyNet.__init__` initializes `theta_km` from `w_km0[ki, mj] * (s_km / sqrt(deg[mj]))` whenever `graph.s_km` is present, falling back to `KM_INIT_SCALE` only for synthetic unit-test graphs without `s_km`.
- **Never** reintroduce an uncalibrated flat `KM_INIT_SCALE = 1e-3` on the real connectome (it starves MBON activity so the decoder bypasses the mushroom body) or raw un-normalized `s_km` (it saturates ~25% of MBONs and fails `GATES["mbon_saturated_max"] = 0.20`).

---

## 3. End-to-End Plasticity Propagation (`D`)

- **Pitfall:** Previously `FlyNet._propagate(x)` ran with frozen `theta_km`, and `PlasticBank` only added `D` linearly in `readout()` after propagation finished. Consequently, mushroom-body plasticity **never propagated through `MBON -> ... -> DESCENDING`**—only the linear `c` shortcut saw `D`.
- **Invariant:**
  1. `FlyNet._propagate(x, D=None)` applies `(Fn.softplus(self.theta_km) + (D * self.mask)[km_kc, km_mbon]).clamp(min=0.0)` at **every propagation step**.
  2. When `D` has already been propagated through `_propagate(x, D=D)`, call `net.readout(y_dn, u, k, D=None, s=j)` so `D` is **never double-counted**.
  3. Live autonomous scoring (`agent/fly_session.py` and `kalshi/fly_session.py`) calls `parts_all_h(X, D=bank.D[0])` whenever `(bank.D[0] != 0).any()` and computes the frozen shadow from `parts_all(X)` (only doing the extra pass when `D != 0`).
  4. `PlasticBank.update(..., y_pred=...)` accepts externally propagated `yhat` predictions so dopamine prediction error `delta = r - yhat` reflects the true end-to-end propagated output when supplied.

---

## 4. Multi-Strategy Diagnostics, Distillation Targets & Validation

### 4.1 Per-Strategy Masked Diagnostics
- **Pitfall:** `diagnose()` previously evaluated only `strategy 0`, using an *unmasked* `z @ net.c` across all MBONs (including MBONs that strategy 0 never reads) and calling `np.polyfit` (emitting `RankWarning` on constant targets).
- **Invariant:** `diagnose(fly, X, teacher_scores)` must accept full 2D `teacher_scores [N, S]` and evaluate **every strategy `s = 0..S-1`** with its actual masked channel `(z * net.read[s].float()) @ net.c`, reporting `per_strategy` plus top-level worst-case `min(mbon_share)` and `max(mbon_saturated)` so `gate_check` catches any dead or saturated head.

### 4.2 Continuous Distillation Targets
- **Pitfall:** `StackTeacher.targets` and `KalshiTeacher.targets` previously clamped *all* disallowed rows (`~allow`) downward by `eps`, distorting continuous regression/probability targets even on rows that were naturally below the buy line (`sc < line`).
- **Invariant:** Only nudge rows that were **blocked by a downstream filter despite clearing the buy line**:
  `blocked_above = (~d["allow"][trig]) & (sc[trig] >= self.lines[k])`
  using `eps = max(mad, 1e-4)` (and clamping Kalshi probabilities to `[0.0, 1.0]`). Leave naturally below-line rows untouched so the network learns the full continuous score surface.

### 4.3 Chronological Purged Early Stopping, BatchNorm Sync & `plastic_init`
- `train_fly` validation must be a chronological tail slice separated from training by a hold-duration purge gap.
- Before each epoch's `_val_mse` evaluation in `net.eval()` mode, `train_fly` must refresh `eff_norm` and `mb_norm` running statistics via `recalibrate` on a deterministic **training-only** slice (`VAL_BN_ROWS`, strictly disjoint from `val`) and restore `bn.momentum` afterward. Without this sync, EMA running stats lag behind moving Adam weights on deep connectomes (such as Kalshi `VISUAL_SUB` at `K_STEPS = 7`) and explode `val_mse` by orders of magnitude, causing premature early stopping on a model that generalizes well once recalibrated.
- `train_fly` computes `fly.plastic_init` via `init_plastic_stats(fly, X_sample)` over up to `4,096` training rows (`nu`, `fill`, `nu_fill`, `outcome_rate_x`) and persists it inside checkpoints (`fly_selector.save` / `load`) so replay and live initialize identically without single-minute warmup noise.

---

## 5. Seat Handover & Live-Money-First Compliance (`CLAUDE.md`)

1. **Before handover (`has_seat == False`) in autonomous mode (`FLY_TEACHER_GATE == False`):**
   - `paper_fly` books the autonomous fly's own decisions so the handover race genuinely measures autonomous fly performance against `paper_selector`.
   - Live wallet orders stay on the seat holder (`self.teacher_live`) until the fly wins the race.
2. **After handover (`has_seat == True`) in autonomous mode:**
   - The autonomous fly drives live wallet orders directly with **zero selector pass** in `on_minute`.
3. **Live money first (`CLAUDE.md`):**
   - Never move `wallet_doubles`, scored-row DB writes, paper booking, learning updates, or brain activity writes into `on_minute` ahead of `_go_live`. `tests/test_rising_clean.py::test_before_a_go_live_no_query_stands_in_front_of_the_wallet` enforces this structurally.
