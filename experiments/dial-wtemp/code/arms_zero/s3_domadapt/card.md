# S3: domain adaptation (shared LSTM on sims + unlabelled real inputs, CORAL alignment)

**Approach / dial stop:** S3, dial stop 3. The learner gets **no real temperatures**, but it does see real *inputs*:
forcing, discharge and attributes of real basins. It is pushed to treat those inputs internally the way it treats
simulated ones.

**What it is:** this is the shared learner (`arms_common/learner.py`), unchanged: one LSTM layer of 64 units and a
6-output quantile head; 4,000 Adam steps × 32 windows; seed 0. It uses two sources per step:
1. **24 windows from the std bank**: 6,000 StreamHeat sims, labelled with simulated Tw_obs. These drive the
   ordinary loss (MSE + pinball).
2. **8 unlabelled real windows** (`learner.BatchSource` with `y=None`), which contribute no supervised loss.
   - They come from all **466 `splits.json['free_forcing']` basins**: CAMELS-US minus the exam and region gauges and
     minus HUC2 03 and 10 (harness rule 4). The 66 real-train and 10 dev basins are among them, as inputs only.
   - Each basin has one batch of 1 warm-up year plus 6 target water years. The start is drawn with
     `default_rng([20261128, 33])` from WY1996–2010, and every date is ≤ 2015-09-30.
   - They are built with `bake.make_batch(td.forcing, td.discharge, td.spec)`, exactly as real batches are.
   - Code: `arms_zero/scripts/unlab.py`.

**The adaptation method: Deep CORAL** (Sun & Saenko 2016, "Deep CORAL: correlation alignment for deep domain
adaptation"), added through the learner's `extra_loss` hook:
- On each step, take the LSTM hidden states `ctx['h']` (64 units) on the 365 *target* days of each window. The
  warm-up half only spins the state up.
- Split them by `ctx['src']` into sim and real.
- Add λ_mean · mean_j(μ_sim − μ_real)²_j + λ_cov · mean_jk(C_sim − C_real)²_jk, where μ is the hidden-state mean and C
  its covariance (`scripts/losses.py`).

Why this method:
- (a) It needs no labels in the target domain, so it fits a zero-label arm.
- (b) It acts on the representation the head reads, so the head, trained only on sims, sees real streams in
  "familiar" coordinates.
- (c) It has no adversary and no extra parameters, so it adds nothing to the fixed learner's architecture,
  optimiser or budget.
- (d) It is cheap: one 64 × 64 covariance per step.

The alternative, input-statistics matching, cannot help here: the inputs are already standardised with the frozen
std-bank `norm.json`, and the sim forcing *is* real ERA5-Land forcing from the same pool. The sim/real gap lies in how
temperature dynamics map from those inputs, which shows up in the hidden states.

**Inputs at predict time (batch only):** the shared learner's 34 channels, the same as S1. Nothing extra.

**Outputs:** mean and q05/q25/q50/q75/q95 from the quantile head (°C, floored at 0), with no widening.

**Members:** one, `k0` (k = 0, seed 0).

**Real data use:**
- Zero real temperatures.
- Unlabelled real inputs (free-forcing basins, ≤ 2015-09-30) in training.
- Dev for the rung gate only.

**Ratchet** (ARMS_GUIDE section 6; S3 uses the real-label rule: keep if dev median RMSE falls by > 0.10 °C and sim
val skill does not fall by > 0.01):

| rung | change | sim val skill | dev median RMSE °C | dev hot RMSE | dev cov90 | decision |
|---|---|---|---|---|---|---|
| r0 | std 24 + unlabelled real 8 windows; CORAL λ_mean 10, λ_cov 300 | 0.9351 | 1.429 | 1.54 | 0.97 | base |
| r1 | (on r0) CORAL × 10 (100 / 3,000) | 0.9348 (−0.000) | 1.338 (−0.090) | 1.21 | 0.98 | rejected: −0.090 is not > 0.10 |
| r2 | (on r0) CORAL × 100 (1,000 / 30,000) | 0.9322 (−0.003) | **1.287** (−0.142) | 1.28 | 0.99 | **released** |

The paired bootstrap of r2 vs r0 is a tie: −0.14 °C [−0.22, +0.33], with 6/10 basins better.

**Alignment achieved** (`work/align_diag.json`, information only, not a gate): this is the hidden-state mismatch
between sim and unlabelled real windows, on the same 20 draws.

| model | mean term | covariance term | mean predicted Tw, sim / real windows °C |
|---|---|---|---|
| S1 r0 (no adaptation) | 2.3e-3 | 1.3e-4 | 12.77 / 12.35 |
| S3 r0 | 1.8e-4 | 1.6e-6 | 12.71 / 12.29 |
| S3 r1 | 4.3e-5 | 1.2e-7 | 12.71 / 12.28 |
| S3 r2 (released) | 9.3e-6 | 1.0e-8 | 12.73 / 12.33 |

CORAL closes the gap in representation by about 250× in the mean term. The mean predicted temperature on real
windows hardly moves: the adaptation reshapes *how* basins are represented, not the overall level.

**Released numbers (r2):**

| set | median RMSE °C | NSE | KGE | bias °C | CRPS | cov90 | hot RMSE (bias) | heatwave RMSE |
|---|---|---|---|---|---|---|---|---|
| dev (10 basins) | **1.287** | 0.953 | 0.917 | +0.08 | 0.73 | 0.99 | 1.28 (−0.01) | 1.38 |
| frozen sim val (600 sims) | 1.90 | **0.932** | – | +0.01 | 0.95 | 0.96 | – | – |

On dev, compared with the references (paired bootstrap, median RMSE), every comparison is a tie:
- vs a2s_pooled: −1.23 [−1.63, +0.02];
- vs own logistic: −0.26 [−0.42, +0.61];
- vs own air2stream: +0.15 [−0.00, +0.91].

**Compute:** training r0 0.158, r1 0.154 and r2 0.153 CPU-h: 0.47 CPU-h in all, including building the unlabelled
pool in each run. Prediction is the same as S1 (about 0.7 s for the dev gate).

**Limits (where it fails):**
- **The median improves, but the pooled RMSE does not:** the dev pooled RMSE is 1.65 °C for r2 vs 1.66 for r0 and
  1.56 for S1 r0.
  - The gain comes from the easier basins (for example 07301500: 1.51 → 1.22 °C vs S1 r0; 13340000: 1.52 → 1.29).
  - The two hard basins got worse: Rio Mora 08377900 rose from 1.75 (S1 r0) to 2.44 °C, with bias +2.2; Sagehen
    10343500 rose from 2.04 to 2.58, with bias +1.6. These are a high-elevation and a spring-fed stream, where the
    simulator itself is weakest.
  - Aligning representations cannot fix a simulator that is wrong for a stream type. It can even pull an unusual
    basin toward the sim-typical response.
- The rung passed on the dev median at −0.14 °C, about twice the dev seed noise (0.06 °C), but the bootstrap
  interval includes 0.
- The bands over-cover on dev (cov90 0.99) and are about right on sims (0.96).
- The unlabelled pool includes dev's inputs (allowed by the harness rule). The exam basins' inputs are never seen.
