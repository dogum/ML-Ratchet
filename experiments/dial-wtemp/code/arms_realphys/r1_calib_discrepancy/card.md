# r1_calib_discrepancy

**R1: StreamHeat calibrated on the real labels + a learned discrepancy.** Approach R1, dial stop 4. Agent Rb (Phase 2b, arms_realphys). Released rung: **r1**. Shared learner: `arms_common/learner.py` (one LSTM layer, 64 units, quantile head, 4,000 Adam steps x 32 windows, seed = repeat index), unchanged.

## What it is

Two steps per curve member, both on that member's real-train labels (read only through
`tempdata.LabelBudget`, ledger `labels_used.json`):

1. **Calibrate the physics.** StreamHeat's 8 thermal parameters (SHADE, WIND_FN, NET, VM, GW_SHARE, GW_DEPTH,
   GW_OFFSET, MELT_T; bounds `streamheat.calibrate.CAL_BOUNDS`; W_ADV kept at its default 0) are fitted **jointly over
   all the member's labelled basins**: ONE parameter set per member. Objective: the mean over basins of the per-basin
   RMSE on the member's labelled days. Differential evolution (popsize 6 = 48 sets, 20 generations, seed = repeat
   index, StreamHeat defaults in the initial population, so the fit cannot end worse than P0 on its own objective).
   The physics run is exactly the predict-time one: `arms_common/physics_shared.py` on the real-train batch
   (`spec_from_batch`, observed discharge), in StreamHeat batch mode (checked equal to 0.0 degC).
2. **Learn the discrepancy.** The shared learner gets the calibrated physics as 4 extra daily inputs (Tw_cal, T_e,
   T_in, log10 beta: the calibrated run's water temperature, equilibrium temperature, inflow temperature and exchange
   number) and is trained in residual mode: its head is centred on Tw_cal, so it learns obs - Tw_cal.

**How the parameters transfer to unseen basins.** Exam basins have no labels, so a per-basin fit cannot be used. The
member's single pooled set is applied unchanged to every basin; what differs between basins is everything the physics
derives from the batch: the spec (`spec_from_batch`: area, elevation, slope, land cover, soils, reservoirs, latitude,
and the climate of the forcing, which sets e.g. the groundwater temperature), the observed discharge and the weather.
Basin-specific corrections beyond that are the learner's job: it sees the static attribute vector and the physics
states, so the discrepancy it learns can depend on basin type. StreamHeat's own dev study found the same: a joint fit
transfers (V4, 1.84 degC on held-out dev basins vs 2.08 uncalibrated) while medians of per-basin fits do not (V3, 2.23).
k0 (no labels): nothing to calibrate, so the defaults (= P0's physics), and the learner trained on simulations.
With default parameters R1's k0 recipe is exactly R2's k0 recipe (same 4 physics channels, same sims, seed 0), so the
two k0 networks are numerically identical (max weight difference 0.0; only the channel name differs). The arms differ
from k = 10 on.

## Inputs and predict path

- Learner inputs: the 16 standard daily channels + the 18-value static vector (ARMS_GUIDE section 2) + 4 calibrated-physics channels (Tw_cal, T_e, T_in, log10 beta); residual head on Tw_cal.
- Predict (`predict.py` -> `../common/rp.py`): physics from the batch only (`physics_shared.physics_channels`, with the member's parameters from `calib/<member>.json`), then the learner in numpy (float64), floored at 0 degC. Deterministic. StreamHeat's numba kernels compile in memory (no on-disk cache read at predict time).
- physics_shared.py sha256 `1ab44b7a71301f9e648005a489db2481983c5f6488535ccd2e4a781f55b2f38a`.

## Members and labels

- 16 members: the 15 frozen curve subsets (`bake.curve_members()`: k = 10 x5, 30 x4, 100 x3, 300 x2, 526 x1), each trained from scratch on its own labels only (LabelBudget; seed = repeat index), plus **k0** (subset "none", zero real labels; trained on simulations, see above).
- Same budget for every member: 4,000 steps x 32 windows.
- Dev: gate only (`real_labels.dev_use = ["gate"]`). No widening.

## Rungs (ARMS_GUIDE section 6: keep if kall dev median RMSE falls by > 0.10 degC and the frozen sim val skill falls by no more than 0.01; screened on kall)

| rung | change | decision | dev RMSE | bias | cov90 | hot RMSE | sim val skill | why |
|---|---|---|---|---|---|---|---|---|
| r0 | base: pooled calibration (one thermal set per member, DE on the member labels) + residual learner on obs - calibrated physics | base | 1.507 | -0.007 | 0.524 | 2.421 | 0.8804 | base pooled calibration + discrepancy learner |
| r1 | + calibrated physics states T_e, T_in, log10 beta as extra inputs | released | 1.343 | 0.061 | 0.539 | 2.009 | 0.8907 | kall dev median RMSE 1.507 -> 1.343 (-0.164 < -0.10) and sim val skill 0.880 -> 0.891 (+0.010): KEPT and released |

r2 not tried: one R1 rung left, but every R1 rung re-runs the kall calibration (~0.3 CPU-h) and the remaining knobs (W_ADV free, per-climate-class parameter sets) were not expected to clear 0.10 degC; compute went to the 15 members

## Dev results (10 dev basins, train years, ungauged; medians over basins)

| member | k | RMSE | NSE | KGE | bias | CRPS | cov90 | hot RMSE | heatwave RMSE |
|---|---|---|---|---|---|---|---|---|---|
| k0 | 0 | 1.524 | 0.952 | 0.903 | +0.35 | 0.779 | 0.91 | 1.59 | 1.77 |
| k0010_r0 | 10 | 1.722 | 0.956 | 0.903 | -0.22 | 1.260 | 0.16 | 2.03 | 1.92 |
| k0010_r1 | 10 | 1.624 | 0.960 | 0.871 | -0.27 | 1.117 | 0.16 | 2.45 | 2.31 |
| k0010_r2 | 10 | 1.683 | 0.937 | 0.849 | +0.15 | 1.205 | 0.16 | 2.49 | 2.51 |
| k0010_r3 | 10 | 1.838 | 0.941 | 0.874 | -0.66 | 1.247 | 0.17 | 2.48 | 2.56 |
| k0010_r4 | 10 | 2.173 | 0.881 | 0.783 | -0.66 | 1.526 | 0.17 | 3.32 | 3.01 |
| k0030_r0 | 30 | 1.594 | 0.951 | 0.856 | -0.23 | 1.130 | 0.21 | 2.05 | 1.97 |
| k0030_r1 | 30 | 1.628 | 0.958 | 0.909 | -0.75 | 1.053 | 0.30 | 2.34 | 2.05 |
| k0030_r2 | 30 | 1.345 | 0.962 | 0.905 | -0.09 | 0.854 | 0.35 | 1.84 | 1.86 |
| k0030_r3 | 30 | 1.534 | 0.943 | 0.889 | +0.04 | 1.115 | 0.23 | 2.00 | 2.10 |
| k0100_r0 | 100 | 1.864 | 0.929 | 0.844 | -0.38 | 1.187 | 0.35 | 2.52 | 2.46 |
| k0100_r1 | 100 | 1.753 | 0.954 | 0.866 | -0.38 | 1.188 | 0.32 | 2.38 | 2.28 |
| k0100_r2 | 100 | 1.333 | 0.960 | 0.890 | -0.30 | 0.802 | 0.43 | 2.19 | 2.15 |
| k0300_r0 | 300 | 1.418 | 0.961 | 0.900 | -0.14 | 0.814 | 0.50 | 1.73 | 1.75 |
| k0300_r1 | 300 | 1.460 | 0.948 | 0.874 | -0.41 | 0.907 | 0.42 | 1.68 | 1.68 |
| kall | 526 | 1.343 | 0.967 | 0.895 | +0.06 | 0.756 | 0.54 | 2.01 | 1.90 |

**Dev learning curve** (median RMSE over the 10 dev basins; mean and sd over repeats):

| k | repeats | RMSE mean | sd |
|---|---|---|---|
| 0 | 1 | 1.524 | 0.000 |
| 10 | 5 | 1.808 | 0.196 |
| 30 | 4 | 1.525 | 0.109 |
| 100 | 3 | 1.650 | 0.229 |
| 300 | 2 | 1.439 | 0.021 |
| 526 | 1 | 1.343 | 0.000 |

**Calibration alone** (information only, not a decision input: the member's calibrated StreamHeat without the learner, same dev batches):

| k | repeats | physics-only RMSE mean | sd |
|---|---|---|---|
| 0 | 1 | 2.209 | 0.000 |
| 10 | 5 | 1.881 | 0.064 |
| 30 | 4 | 1.903 | 0.070 |
| 100 | 3 | 2.018 | 0.034 |
| 300 | 2 | 1.939 | 0.067 |
| 526 | 1 | 1.978 | 0.000 |

kall pooled parameters (66 basins, 167,655 labels; objective mean basin RMSE 2.42 -> 1.87 degC): SHADE 0.442, WIND_FN 0.696, NET 2.11, VM 0.719, GW_SHARE 0.456, GW_DEPTH 15.6, GW_OFFSET 0.671, MELT_T 2.99. Defaults: SHADE 0.25, WIND_FN 0.7, NET 1.5, VM 0.5, GW_SHARE 1, GW_DEPTH 5, GW_OFFSET 1, MELT_T 0.5.

**Paired bootstrap, kall vs dev references** (median RMSE difference, 95 % interval):

- vs a2s_own_2fold: +0.21 degC [-0.09, +0.90]: tie
- vs a2s_pooled: -1.17 degC [-1.59, -0.15]: win
- vs clim_own_2fold: -0.56 degC [-1.32, +0.55]: tie
- vs logistic_own_2fold: -0.20 degC [-0.49, +0.60]: tie

**Frozen sim val** (600 sims, released rung, kall member): skill (median NSE) 0.8907, median RMSE 2.42 degC, cov90 0.37. The real-label members are not trained on sims, so this is a transfer check (real -> sim), not a target.

## Compute

4.07 CPU-h in total, one thread (17 training runs (4,000 steps each, one thread) over all rungs, incl. source/physics prep; R1 pooled calibrations 1.87 CPU-h (15 members)). Predict: see registry exam estimate.

## Limits

- One pooled parameter set per member: it cannot represent spring-fed or snow-dominated basins and warm lowland basins at once (StreamHeat dev study: Sagehen, Rio Mora). The learner has to absorb that.
- Calibration objective = mean per-basin RMSE: regions with many labelled basins (HUC2 17 holds 47 % of the pool) dominate the fit.
- Small k: 8-10 basins per k = 10 member; the pooled set then reflects those few basins' regions.
- Bands are the learner's quantile head and are **too narrow on dev** (kall cov90 about 0.5-0.6 vs 0.90 nominal; small-k members much worse, about 0.15-0.25 at k = 10; the sim-trained k0 is fine at about 0.9): trained on real labels with a fixed 4,000-step budget, the head fits the training labels' residual spread, which is much smaller than the error on new basins. No widen-only factor was applied (dev was used for the gate only), so treat q05-q95 as optimistic. Agent Ra's R5 shows the same (cov90 0.57).
- Dev gate = 10 basins: differences under ~0.1 degC are seed noise (ARMS_GUIDE section 8).
- Ungauged protocol only (the learner does not read past water temperature).
