# r2_phys_residual

**R2: StreamHeat physics as input + a learned residual.** Approach R2, dial stop 4-5. Agent Rb (Phase 2b, arms_realphys). Released rung: **r1**. Shared learner: `arms_common/learner.py` (one LSTM layer, 64 units, quantile head, 4,000 Adam steps x 32 windows, seed = repeat index), unchanged.

## What it is

StreamHeat with its **default** thermal parameters (exactly P0's physics: `arms_common/physics_shared.py`,
`spec_from_batch`, observed discharge) is run on every batch. Its water temperature Tw_phys and three of its states
(equilibrium temperature T_e, inflow temperature T_in, log10 of the exchange number beta) are 4 extra daily inputs of
the shared learner, which is trained in residual mode on the member's real-train labels: the head is centred on
Tw_phys, so the network learns obs - Tw_phys. No calibration: all of the correction is learned.
k0 (no labels): the same network trained on simulations (std bank sims, `tw_obs` targets) with the same physics
channels computed by `physics_shared` on each sim batch (not the bank's `tw_p0`, which knows the sim's true hydrology).
That k0 member is sim-pretraining-like (R4 territory) and is reported only as the curve's zero point; no real-label
member starts from it. It is numerically identical to R1's k0 (with no labels, R1's calibrated physics is the
defaults).

## Inputs and predict path

- Learner inputs: the 16 standard daily channels + the 18-value static vector (ARMS_GUIDE section 2) + 4 default-physics channels (Tw_phys, T_e, T_in, log10 beta); residual head on Tw_phys.
- Predict (`predict.py` -> `../common/rp.py`): physics from the batch only (`physics_shared.physics_channels`), then the learner in numpy (float64), floored at 0 degC. Deterministic. StreamHeat's numba kernels compile in memory (no on-disk cache read at predict time).
- physics_shared.py sha256 `1ab44b7a71301f9e648005a489db2481983c5f6488535ccd2e4a781f55b2f38a`.

## Members and labels

- 16 members: the 15 frozen curve subsets (`bake.curve_members()`: k = 10 x5, 30 x4, 100 x3, 300 x2, 526 x1), each trained from scratch on its own labels only (LabelBudget; seed = repeat index), plus **k0** (subset "none", zero real labels; trained on simulations, see above).
- Same budget for every member: 4,000 steps x 32 windows.
- Dev: gate only (`real_labels.dev_use = ["gate"]`). No widening.

## Rungs (ARMS_GUIDE section 6: keep if kall dev median RMSE falls by > 0.10 degC and the frozen sim val skill falls by no more than 0.01; screened on kall)

| rung | change | decision | dev RMSE | bias | cov90 | hot RMSE | sim val skill | why |
|---|---|---|---|---|---|---|---|---|
| r0 | base: P0 physics Tw as an input + residual target (obs - P0) | base | 1.565 | -0.017 | 0.494 | 2.037 | 0.8735 | base recipe |
| r1 | + P0 physics states T_e, T_in, log10 beta as extra inputs | released | 1.261 | -0.013 | 0.543 | 1.600 | 0.8855 | kall dev median RMSE 1.565 -> 1.261 (-0.304 < -0.10) and sim val skill 0.874 -> 0.886 (+0.012): KEPT and released |

r2 not tried: the guide's candidate (pretrain the residual on the std bank) makes R2 an R4-like arm, which is R4's question; the k0 member answers the zero-label version of it

## Dev results (10 dev basins, train years, ungauged; medians over basins)

| member | k | RMSE | NSE | KGE | bias | CRPS | cov90 | hot RMSE | heatwave RMSE |
|---|---|---|---|---|---|---|---|---|---|
| k0 | 0 | 1.524 | 0.952 | 0.903 | +0.35 | 0.779 | 0.91 | 1.59 | 1.77 |
| k0010_r0 | 10 | 1.718 | 0.928 | 0.878 | +0.10 | 1.290 | 0.14 | 2.09 | 2.15 |
| k0010_r1 | 10 | 1.760 | 0.950 | 0.846 | -0.11 | 1.278 | 0.15 | 2.92 | 2.78 |
| k0010_r2 | 10 | 1.722 | 0.947 | 0.862 | +0.09 | 1.301 | 0.20 | 2.46 | 2.58 |
| k0010_r3 | 10 | 1.805 | 0.936 | 0.865 | -0.12 | 1.607 | 0.21 | 1.81 | 1.83 |
| k0010_r4 | 10 | 2.179 | 0.890 | 0.777 | -0.44 | 1.527 | 0.17 | 3.78 | 3.41 |
| k0030_r0 | 30 | 1.664 | 0.946 | 0.839 | -0.09 | 1.179 | 0.23 | 2.26 | 2.14 |
| k0030_r1 | 30 | 1.530 | 0.946 | 0.855 | -0.21 | 0.967 | 0.33 | 2.78 | 2.44 |
| k0030_r2 | 30 | 1.388 | 0.967 | 0.906 | -0.18 | 0.817 | 0.34 | 2.33 | 2.11 |
| k0030_r3 | 30 | 1.563 | 0.955 | 0.881 | +0.02 | 1.025 | 0.24 | 1.70 | 2.08 |
| k0100_r0 | 100 | 1.541 | 0.951 | 0.840 | -0.23 | 0.957 | 0.40 | 2.78 | 2.84 |
| k0100_r1 | 100 | 1.450 | 0.968 | 0.894 | -0.20 | 0.887 | 0.41 | 2.38 | 2.14 |
| k0100_r2 | 100 | 1.323 | 0.964 | 0.908 | +0.08 | 0.802 | 0.47 | 1.93 | 1.86 |
| k0300_r0 | 300 | 1.418 | 0.959 | 0.868 | +0.14 | 0.813 | 0.51 | 2.03 | 1.84 |
| k0300_r1 | 300 | 1.340 | 0.960 | 0.884 | -0.22 | 0.772 | 0.51 | 1.95 | 1.95 |
| kall | 526 | 1.261 | 0.961 | 0.898 | -0.01 | 0.722 | 0.54 | 1.60 | 1.56 |

**Dev learning curve** (median RMSE over the 10 dev basins; mean and sd over repeats):

| k | repeats | RMSE mean | sd |
|---|---|---|---|
| 0 | 1 | 1.524 | 0.000 |
| 10 | 5 | 1.837 | 0.174 |
| 30 | 4 | 1.536 | 0.099 |
| 100 | 3 | 1.438 | 0.089 |
| 300 | 2 | 1.379 | 0.039 |
| 526 | 1 | 1.261 | 0.000 |

**Paired bootstrap, kall vs dev references** (median RMSE difference, 95 % interval):

- vs a2s_own_2fold: +0.12 degC [-0.17, +0.38]: tie
- vs a2s_pooled: -1.25 degC [-1.76, -0.28]: win
- vs clim_own_2fold: -0.64 degC [-1.40, -0.15]: win
- vs logistic_own_2fold: -0.29 degC [-0.58, +0.01]: tie

**Frozen sim val** (600 sims, released rung, kall member): skill (median NSE) 0.8855, median RMSE 2.45 degC, cov90 0.35. The real-label members are not trained on sims, so this is a transfer check (real -> sim), not a target.

## Compute

2.21 CPU-h in total, one thread (17 training runs (4,000 steps each, one thread) over all rungs, incl. source/physics prep). Predict: see registry exam estimate.

## Limits

- The default-parameter physics is about 2.2 degC off on dev; the learner must learn the whole correction from labels, so the bands and the extremes depend on how well the labels cover hot days.
- No reservoir thermal physics in StreamHeat: regulated basins rely on the learner alone.
- Bands are the learner's quantile head and are **too narrow on dev** (kall cov90 about 0.5-0.6 vs 0.90 nominal; small-k members much worse, about 0.15-0.25 at k = 10; the sim-trained k0 is fine at about 0.9): trained on real labels with a fixed 4,000-step budget, the head fits the training labels' residual spread, which is much smaller than the error on new basins. No widen-only factor was applied (dev was used for the gate only), so treat q05-q95 as optimistic. Agent Ra's R5 shows the same (cov90 0.57).
- Dev gate = 10 basins: differences under ~0.1 degC are seed noise (ARMS_GUIDE section 8).
- Ungauged protocol only (the learner does not read past water temperature).
