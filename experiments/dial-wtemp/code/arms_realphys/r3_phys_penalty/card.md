# r3_phys_penalty

**R3: real labels + a heat-budget penalty in the loss (physics-penalised learner).** Approach R3, dial stop 4-5. Agent Rb (Phase 2b, arms_realphys). Released rung: **r0**. Shared learner: `arms_common/learner.py` (one LSTM layer, 64 units, quantile head, 4,000 Adam steps x 32 windows, seed = repeat index), unchanged.

## What it is

The shared learner with **no physics inputs** (the 34 standard channels only), trained on the member's
real-train labels with an energy-balance penalty added to the loss (`extra_loss` hook). Physics enters only the loss.

**The penalty.** StreamHeat's lumped channel heat budget, linearised around the equilibrium temperature, is
`tau dT/dt = (T_in - T) + beta (T_e - T)`: the stream relaxes toward its steady state
`T_ss = (T_in + beta T_e) / (1 + beta)` with time constant `s = tau / (1 + beta)` (days). For the network's predicted
mean m_t on every target day of every window (labelled or not), the daily heat-budget residual is

    e_t = m_t + s_t (m_{t+1} - m_{t-1}) / 2 - T_ss,t        (degC)

and the penalty is `lambda * sum_t w_t e_t^2 / sum_t w_t / 8^2` (the same /8^2 scale as the MSE term), lambda = 0.25.
T_e, T_in, beta and tau come from StreamHeat with default parameters on the batch (`physics_shared`; aux channels, not
inputs); T_ss is floored at 0 degC (ice). `w_t = exp(-|d ln Q| / 0.2)` down-weights days of fast flow change, where the
budget's steady-inflow assumption (Q_in = Q) fails. A quarter of each step's 32 windows are **unlabelled** real-train
windows (inputs are free; all 66 real-train basins), so the penalty acts where there are no labels: that is where it
can add information.
k0 (no labels): the same loss with simulation labels (std bank sims) in place of real ones, plus the same unlabelled
real collocation windows.

## Inputs and predict path

- Learner inputs: the 16 standard daily channels + the 18-value static vector (ARMS_GUIDE section 2) only; the physics is in the training loss, not the inputs.
- Predict (`predict.py` -> `../common/rp.py`): the learner in numpy (float64) on the batch, floored at 0 degC. No physics at predict time. Deterministic.
- physics_shared.py sha256 `1ab44b7a71301f9e648005a489db2481983c5f6488535ccd2e4a781f55b2f38a`.

## Members and labels

- 16 members: the 15 frozen curve subsets (`bake.curve_members()`: k = 10 x5, 30 x4, 100 x3, 300 x2, 526 x1), each trained from scratch on its own labels only (LabelBudget; seed = repeat index), plus **k0** (subset "none", zero real labels; trained on simulations, see above).
- Same budget for every member: 4,000 steps x 32 windows (24 labelled + 8 unlabelled collocation windows).
- Dev: gate only (`real_labels.dev_use = ["gate"]`). No widening.

## Rungs (ARMS_GUIDE section 6: keep if kall dev median RMSE falls by > 0.10 degC and the frozen sim val skill falls by no more than 0.01; screened on kall)

| rung | change | decision | dev RMSE | bias | cov90 | hot RMSE | sim val skill | why |
|---|---|---|---|---|---|---|---|---|
| r0 | base: real labels + heat-budget penalty (lambda 0.25, no tolerance) on every target day of labelled windows and of 8/32 unlabelled real-train collocation windows | released | 1.324 | 0.044 | 0.600 | 2.187 | 0.8652 | base recipe; r1 did not beat it |
| r1 | penalty made epsilon-insensitive: only departures beyond delta = 1.5 degC from the heat budget count (P0 parameters are ~2 degC off on dev, so smaller departures are not evidence against the physics); lambda 0.25 and the windows unchanged | rejected | 1.324 | -0.113 | 0.598 | 2.321 | 0.8625 | kall dev median RMSE 1.324 -> 1.324 (0.000, needs < -0.10), sim val skill 0.865 -> 0.863: REJECTED (tie) |

r2 not tried: at kall the labels dominate the loss, so any penalty change screened on kall ties (r1 tied exactly); the penalty only matters at small k, which the rung rule does not screen

## Dev results (10 dev basins, train years, ungauged; medians over basins)

| member | k | RMSE | NSE | KGE | bias | CRPS | cov90 | hot RMSE | heatwave RMSE |
|---|---|---|---|---|---|---|---|---|---|
| k0 | 0 | 1.769 | 0.931 | 0.875 | +0.05 | 0.869 | 0.96 | 1.97 | 1.83 |
| k0010_r0 | 10 | 2.280 | 0.897 | 0.777 | +0.48 | 1.238 | 0.39 | 2.16 | 2.42 |
| k0010_r1 | 10 | 1.928 | 0.925 | 0.810 | +0.35 | 1.173 | 0.37 | 3.02 | 3.07 |
| k0010_r2 | 10 | 2.020 | 0.928 | 0.805 | +0.26 | 1.138 | 0.39 | 2.82 | 2.75 |
| k0010_r3 | 10 | 2.349 | 0.891 | 0.791 | +0.49 | 1.491 | 0.36 | 3.23 | 3.11 |
| k0010_r4 | 10 | 2.268 | 0.889 | 0.809 | +0.25 | 1.207 | 0.42 | 1.95 | 1.73 |
| k0030_r0 | 30 | 2.318 | 0.895 | 0.804 | +0.43 | 1.300 | 0.41 | 2.22 | 2.11 |
| k0030_r1 | 30 | 2.193 | 0.902 | 0.767 | -0.18 | 1.274 | 0.47 | 2.48 | 2.48 |
| k0030_r2 | 30 | 1.654 | 0.952 | 0.849 | +0.08 | 0.833 | 0.50 | 1.58 | 1.71 |
| k0030_r3 | 30 | 2.110 | 0.909 | 0.785 | +0.67 | 1.136 | 0.40 | 1.71 | 1.66 |
| k0100_r0 | 100 | 1.790 | 0.918 | 0.795 | +0.31 | 0.966 | 0.48 | 2.52 | 2.49 |
| k0100_r1 | 100 | 1.507 | 0.948 | 0.828 | +0.19 | 0.739 | 0.61 | 2.03 | 2.08 |
| k0100_r2 | 100 | 1.393 | 0.947 | 0.891 | +0.27 | 0.838 | 0.54 | 2.01 | 2.21 |
| k0300_r0 | 300 | 1.382 | 0.950 | 0.863 | +0.08 | 0.832 | 0.57 | 2.10 | 2.12 |
| k0300_r1 | 300 | 1.458 | 0.952 | 0.855 | +0.34 | 0.709 | 0.64 | 2.45 | 2.27 |
| kall | 526 | 1.324 | 0.957 | 0.859 | +0.04 | 0.749 | 0.60 | 2.19 | 1.96 |

**Dev learning curve** (median RMSE over the 10 dev basins; mean and sd over repeats):

| k | repeats | RMSE mean | sd |
|---|---|---|---|
| 0 | 1 | 1.769 | 0.000 |
| 10 | 5 | 2.169 | 0.164 |
| 30 | 4 | 2.069 | 0.251 |
| 100 | 3 | 1.563 | 0.167 |
| 300 | 2 | 1.420 | 0.038 |
| 526 | 1 | 1.324 | 0.000 |

**Paired bootstrap, kall vs dev references** (median RMSE difference, 95 % interval):

- vs a2s_own_2fold: +0.19 degC [-0.13, +2.35]: tie
- vs a2s_pooled: -1.19 degC [-1.64, +0.83]: tie
- vs clim_own_2fold: -0.58 degC [-1.29, +1.83]: tie
- vs logistic_own_2fold: -0.22 degC [-0.49, +2.01]: tie

**Frozen sim val** (600 sims, released rung, kall member): skill (median NSE) 0.8652, median RMSE 2.70 degC, cov90 0.42. The real-label members are not trained on sims, so this is a transfer check (real -> sim), not a target.

## Compute

2.20 CPU-h in total, one thread (17 training runs (4,000 steps each, one thread) over all rungs, incl. source/physics prep). Predict: see registry exam estimate.

## Limits

- The penalty uses default-parameter physics, which is ~2 degC off on dev; a hard constraint would pull the network toward a wrong budget, so it is soft (lambda 0.25) and the labels dominate at kall.
- The penalty constrains only the mean, not the quantiles.
- Penalty weight not tuned on small k (the rung rule screens on kall only).
- Bands are the learner's quantile head and are **too narrow on dev** (kall cov90 about 0.5-0.6 vs 0.90 nominal; small-k members worse, about 0.36-0.42 at k = 10; the sim-trained k0 is fine at 0.96): trained on real labels with a fixed 4,000-step budget, the head fits the training labels' residual spread, which is much smaller than the error on new basins. No widen-only factor was applied (dev was used for the gate only), so treat q05-q95 as optimistic. Agent Ra's R5 shows the same (cov90 0.57).
- Dev gate = 10 basins: differences under ~0.1 degC are seed noise (ARMS_GUIDE section 8).
- Ungauged protocol only (the learner does not read past water temperature).
