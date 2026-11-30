# The Water Temperature Dial: where should physics and real data enter?

*ML Ratchet method experiment, 27-28 Nov 2026. Scripts, pre-registration, exam outputs and analysis:
[`experiments/dial-wtemp/`](../../experiments/dial-wtemp/). Interactive page: [experiments/dial-wtemp/ on the site](https://dogum.github.io/ML-Ratchet/experiments/dial-wtemp/) (also `phase3/page/water-temp-dial.html`). Related:
the real-data dial on the [Mental models page](https://dogum.github.io/ML-Ratchet/mental-models/#real-data),
[Model families](https://dogum.github.io/ML-Ratchet/model-families/), [Prior Wars](prior-wars.md).*

The collection's bake-offs held the approach fixed (learn from a simulator only) and varied the learner. This
experiment holds the **learner** fixed (one 64-unit LSTM, the River Bake-off control, 4,000 Adam steps per member) and
varies the **approach**: where physics and real labels enter. Each stop of the Mental models page's real-data dial
(stops 0-6) became an arm, plus physics alone, a foundation model and data assimilation. The problem is daily mean
stream water temperature at USGS gauges in CAMELS basins, a field where process-guided deep learning started. Every arm
was registered and hashed, the pre-registration was frozen (sha256 `99d5f31f448f…`), and one exam (`20261128T125117`) scored
every member of every arm on every board, once.

## Verdict

**Real labels win the average day by about 0.4 °C once there are hundreds of station-years; the simulator alone is
worth about 100 of them, holds its own in regions no arm had seen, and physics did not win the extremes.**

- **With all 526 real-train station-years, every real-label arm beats the sim-only network S1 on 44 unseen gauges**
  (1.15-1.39 °C median RMSE against 1.57;
  4 wins and 1 tie, H1). The best rows keep physics underneath (R2 physics + learned residual
  1.15, R1 calibration + discrepancy 1.17), but the black box (R5,
  1.21) ties them. At k = 526 the approaches converge.
- **The simulator is worth about 100 station-years.** R1 and R2 need about 100 station-years to match S1
  (zero labels), the black box about 300, the physics-penalised R3 about 300. Pretraining on the simulator
  (R4) is the cheapest route to real labels: 1.61 °C after 10 station-years with a
  repeat sd of 0.02, against 1.85 ± 0.34 for
  the black box, and level with S1 by k = 30.
- **In regions no arm had seen, nothing beat the sim-only network.** S1 scores
  1.57 / 1.57 / 1.55 °C on seen gauges, unseen
  gauges and unseen regions. In the regions (HUC2 03 and 10, 25 gauges) every real-label arm at k = 526 ties it
  (1.41-1.70 °C).
- **Physics did not win the extremes on unseen gauges** (H2: all 6 comparisons are ties). It did
  in the unseen regions, where R2 beats the black box on hot days and heat waves. In the 2021 Pacific Northwest heat
  dome the pooled classical curves broke (logistic 6.38 °C,
  air2stream 4.95) while every learner stayed between
  1.64 and 3.09 °C.
- **Among zero-label steps, calibrating the simulator is the lever.** On the same network, the dev-calibrated thermal
  prior (S1) beats the standard bank by −0.25 °C (a win). Domain randomisation (S2,
  −0.12) and unlabelled real inputs (S3, −0.04)
  are ties. Learning on the simulator at all beats the physics alone (P0) by about 1 °C.
- **H4 is mixed:** by the pre-registered k* rule only R2 saves labels (k* 300 vs the black box's
  526); R4 saves them at the low end of the curve, which the rule does not measure.
- **With observations, assimilation beats persistence** (H5, A1 1.06 / 1.19 °C at leads 3 / 7 days
  vs 1.45 / 2.03). The zero-shot foundation model G1 scores
  0.64 / 0.97 / 1.13 °C at leads 1 / 3 / 7.

## Where each approach wins (added 29 Nov 2026)

Each approach against this repository's recipe (S1, sim-only), situation by situation, with the harness's paired
bootstrap over basins (10,000 resamples, seed 20261127; win / loss only when the 95 % interval excludes 0). Numbers in
brackets are the approach's median: RMSE in °C, or for "Honest error bars" the distance of its 90 % coverage from
0.90. Computed from the exam's `scores.parquet` by `phase3/page/water-temp-dial-hero-compute.py`, which ships beside
the page (version 1.1 of the page added this grid); nothing new was scored.

| Approach (dial stop) | New rivers | Known rivers, new years | Unseen regions | Hottest days | 2021 heat dome | Only 10 real labels | Honest error bars | W / T / L |
|---|---|---|---|---|---|---|---|---|
| Classical formula (base) | loss (2.07) | loss (2.24) | tie (1.91) | loss (2.38) | loss (6.13) | loss (2.09) | tie (0.06) | 0 / 2 / 5 |
| Physics only (–) | loss (2.62) | loss (2.43) | loss (2.84) | loss (2.29) | tie (2.88) | – | tie (0.06) | 0 / 2 / 4 |
| This repo: sim-only (0–2) | ref (1.57) | ref (1.57) | ref (1.55) | ref (1.50) | ref (2.44) | – | ref (0.08) |  |
| Domain randomisation (0–2) | tie (1.70) | loss (1.76) | tie (1.70) | tie (1.51) | tie (2.40) | – | tie (0.09) | 0 / 5 / 1 |
| Domain adaptation (3) | loss (1.78) | loss (1.72) | tie (1.66) | tie (2.08) | tie (2.82) | – | tie (0.08) | 0 / 4 / 2 |
| Calibration + discrepancy (4) | win (1.17) | win (0.69) | tie (1.46) | tie (1.58) | win (1.03) | tie (1.93) | loss (0.34) | 3 / 3 / 1 |
| Physics + learned residual (4–5) | win (1.15) | win (0.69) | tie (1.41) | tie (1.35) | win (0.75) | loss (2.05) | loss (0.35) | 3 / 2 / 2 |
| Physics-penalised (PINN) (4–5) | tie (1.39) | win (0.87) | tie (1.66) | tie (1.59) | win (1.35) | loss (2.20) | loss (0.21) | 2 / 3 / 2 |
| Sim pretrain + real fine-tune (5) | win (1.26) | win (0.81) | tie (1.70) | tie (1.53) | win (1.01) | tie (1.65) | tie (0.08) | 3 / 4 / 0 |
| Black box (6) | win (1.21) | win (0.71) | tie (1.52) | tie (1.46) | win (0.77) | tie (1.87) | loss (0.28) | 3 / 3 / 1 |

- **Sim pretrain + real fine-tune (R4) is the only real-label approach with no loss**: it wins on new rivers, known
  rivers and the heat dome and ties everywhere else, including the 10-label case and the error bars. It starts from
  the sim-only learner, so it keeps what that learner does well and adds about 0.3 °C on new rivers.
- **In unseen regions every approach ties the sim-only recipe**, and on the hottest days only the physics-only and
  classical rows lose. With only 10 station-years of labels, nothing beats sim-only.
- **The other real-label arms buy their accuracy with overconfident bands** (90 % coverage 0.55-0.70).

This is one problem with plentiful labels (526 station-years of the very quantity predicted) and a 10-basin dev set.
What it suggests for the collection is an open question, not a decision: see "Open question raised by the Dial" in
`docs/history/ideas-2026-11-29.md`.

## Hypotheses (pre-registered, tested as written)

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Real data wins the average day: each of R1-R5 (k = 526) below S1 on main | **MIXED** | R1 − S1 −0.41 [−0.60, −0.14] win; R2 − S1 −0.42 [−0.60, −0.14] win; R3 − S1 −0.18 [−0.41, +0.08] tie; R4 − S1 −0.31 [−0.49, −0.05] win; R5 − S1 −0.37 [−0.61, −0.02] win |
| H2 | Physics wins the extremes: R5 worse than each of R2, R3, R4 on main hot and heat-wave days, with larger \|bias\| | **NOT SUPPORTED** | main: 0 of 6 cells support, 0 contradict (all ties). Region: R2 beats R5 on hot (+0.59 [+0.17, +1.27] loss, R5 − R2) and heat waves (+0.57 [+0.05, +1.01] loss). Temporal: R3 is worse than R5 on hot days (−0.31 [−0.53, −0.05] win). |
| H3 | Physics travels: the R5 − (R2, R4) gap is larger in the unseen regions than on main | **NOT SUPPORTED** | R2: gap main +0.05, region +0.11, difference +0.06 [−0.18, +0.48]; R4: gap main −0.06, region −0.18, difference −0.13 [−0.57, +0.59] |
| H4 | Physics saves labels: k* of R2 and R4 below R5's (target R5 k = 526 + 0.10 = 1.31 °C) | **MIXED** | k*: R1 526, R2 300, R3 not reached, R4 526, R5 526 |
| H5 | Assimilation beats persistence at leads 3 and 7 | **SUPPORTED** | L3: A1 − persistence −0.38 [−0.81, −0.21] win; L7: A1 − persistence −0.85 [−1.14, −0.55] win |

Paired bootstrap over basins of the difference in median RMSE (10,000 resamples, `default_rng(20261127)`, a fresh
generator per test); a win or loss only when the 95 % interval excludes 0. The sanity check (every arm beats
climatology on main) holds for every arm: R1 win, R2 win, R3 win, R4 win, R5 win, P0 win, S1 win, S2 win, S3 win, Logistic win.

## Boards (headline members)

**Main** (44 held-out gauges, WY2016-2023, ungauged: forcing, discharge and attributes only):

| Row | Stop | Median RMSE °C | pooled | NSE | KGE | bias | CRPS | cov90 | vs S1 |
|---|---|---|---|---|---|---|---|---|---|
| R2 physics + learned residual | 4–5 | **1.15** | 1.56 | 0.96 | 0.88 | +0.02 | 0.65 | 0.55 | −0.42 [−0.60, −0.14] win |
| R1 calibration + learned discrepancy | 4 | **1.17** | 1.58 | 0.96 | 0.87 | −0.01 | 0.69 | 0.56 | −0.41 [−0.60, −0.14] win |
| R5 black box | 6 | **1.21** | 1.58 | 0.94 | 0.85 | −0.08 | 0.67 | 0.62 | −0.37 [−0.61, −0.02] win |
| R4 sim pretrain + real fine-tune | 5 | **1.26** | 1.82 | 0.94 | 0.87 | +0.53 | 0.62 | 0.87 | −0.31 [−0.49, −0.05] win |
| R3 physics-penalised learner | 4–5 | **1.39** | 1.83 | 0.94 | 0.84 | +0.35 | 0.70 | 0.69 | −0.18 [−0.41, +0.08] tie |
| S1 sim-only LSTM (dev-calibrated prior) | 0–2 | **1.57** | 2.11 | 0.92 | 0.85 | +0.45 | 0.78 | 0.84 |  |
| S2 domain randomisation (priors x2) | 0–2 | **1.70** | 2.15 | 0.90 | 0.81 | +0.40 | 0.87 | 0.99 | +0.12 [−0.06, +0.23] tie |
| S3 domain adaptation (unlabelled real inputs, CORAL) | 3 | **1.78** | 2.29 | 0.91 | 0.83 | +0.78 | 0.90 | 0.96 | +0.21 [+0.05, +0.38] loss |
| logistic (Mohseni 1998, pooled) | ref | **2.07** | 2.63 | 0.86 | 0.77 | +0.00 | 1.03 | 0.91 | +0.50 [+0.27, +0.81] loss |
| air2stream (pooled) | ref | **2.09** | 2.55 | 0.88 | 0.81 | −0.17 | 0.97 | 0.94 | +0.52 [+0.07, +0.82] loss |
| P0 physics only (StreamHeat, default parameters) | – | **2.62** | 2.79 | 0.79 | 0.73 | +1.02 | 1.27 | 0.89 | +1.04 [+0.82, +1.31] loss |
| day-of-year climatology (pooled) | ref | **3.47** | 4.64 | 0.64 | 0.61 | +0.40 | 1.74 | 0.95 | +1.89 [+1.46, +2.63] loss |

**Temporal** (36 real-train gauges in the unseen exam years; own-gauge rows fitted on each gauge's train years):

| Row | Stop | Median RMSE °C | pooled | NSE | KGE | bias | CRPS | cov90 | vs S1 |
|---|---|---|---|---|---|---|---|---|---|
| R2 physics + learned residual | 4–5 | **0.69** | 0.74 | 0.99 | 0.96 | +0.06 | 0.33 | 0.81 | −0.88 [−1.07, −0.63] win |
| R1 calibration + learned discrepancy | 4 | **0.69** | 0.80 | 0.99 | 0.96 | +0.02 | 0.33 | 0.82 | −0.88 [−1.06, −0.64] win |
| R5 black box | 6 | **0.71** | 0.95 | 0.99 | 0.96 | +0.04 | 0.33 | 0.89 | −0.87 [−1.05, −0.64] win |
| R4 sim pretrain + real fine-tune | 5 | **0.81** | 0.96 | 0.98 | 0.95 | +0.10 | 0.40 | 0.96 | −0.76 [−0.97, −0.54] win |
| R3 physics-penalised learner | 4–5 | **0.87** | 1.08 | 0.97 | 0.93 | +0.23 | 0.37 | 0.90 | −0.70 [−0.86, −0.50] win |
| own-gauge air2stream | ref | **1.13** | 1.10 | 0.96 | 0.96 | +0.01 | 0.52 | 0.87 | −0.44 [−0.71, −0.19] win |
| own-gauge logistic | ref | **1.41** | 1.43 | 0.93 | 0.95 | +0.02 | 0.68 | 0.89 | −0.16 [−0.38, +0.13] tie |
| S1 sim-only LSTM (dev-calibrated prior) | 0–2 | **1.57** | 1.95 | 0.92 | 0.87 | +0.45 | 0.77 | 0.86 |  |
| S3 domain adaptation (unlabelled real inputs, CORAL) | 3 | **1.72** | 2.25 | 0.90 | 0.84 | +0.74 | 0.86 | 0.98 | +0.15 [+0.06, +0.34] loss |
| S2 domain randomisation (priors x2) | 0–2 | **1.76** | 2.21 | 0.91 | 0.85 | +0.53 | 0.94 | 0.98 | +0.19 [+0.05, +0.37] loss |
| own-gauge day-of-year mean | ref | **1.93** | 1.92 | 0.89 | 0.90 | −0.24 | 0.91 | 0.89 | +0.36 [−0.03, +0.69] tie |
| air2stream (pooled) | ref | **2.13** | 2.34 | 0.87 | 0.82 | −0.36 | 1.01 | 0.94 | +0.56 [+0.31, +0.77] loss |
| logistic (Mohseni 1998, pooled) | ref | **2.24** | 2.45 | 0.85 | 0.80 | +0.22 | 1.05 | 0.94 | +0.67 [+0.32, +0.88] loss |
| P0 physics only (StreamHeat, default parameters) | – | **2.43** | 2.83 | 0.79 | 0.77 | +0.51 | 1.14 | 0.91 | +0.85 [+0.58, +1.15] loss |
| day-of-year climatology (pooled) | ref | **3.74** | 4.16 | 0.52 | 0.58 | +0.19 | 1.75 | 0.97 | +2.17 [+1.44, +2.89] loss |

**Region** (25 gauges in HUC2 03 and 10; no arm saw any data from either region; all years WY1981-2023):

| Row | Stop | Median RMSE °C | pooled | NSE | KGE | bias | CRPS | cov90 | vs S1 |
|---|---|---|---|---|---|---|---|---|---|
| R2 physics + learned residual | 4–5 | **1.41** | 2.16 | 0.95 | 0.92 | +0.14 | 0.80 | 0.50 | −0.14 [−0.60, +0.39] tie |
| R1 calibration + learned discrepancy | 4 | **1.46** | 1.91 | 0.95 | 0.92 | +0.25 | 0.87 | 0.48 | −0.09 [−0.58, +0.23] tie |
| R5 black box | 6 | **1.52** | 2.39 | 0.94 | 0.88 | −0.00 | 0.93 | 0.58 | −0.03 [−0.48, +0.59] tie |
| S1 sim-only LSTM (dev-calibrated prior) | 0–2 | **1.55** | 2.39 | 0.93 | 0.89 | +0.53 | 0.78 | 0.87 |  |
| R3 physics-penalised learner | 4–5 | **1.66** | 2.28 | 0.94 | 0.85 | +0.38 | 0.75 | 0.69 | +0.11 [−0.34, +0.49] tie |
| S3 domain adaptation (unlabelled real inputs, CORAL) | 3 | **1.66** | 2.45 | 0.92 | 0.88 | +0.93 | 0.87 | 0.99 | +0.12 [−0.16, +0.31] tie |
| S2 domain randomisation (priors x2) | 0–2 | **1.70** | 2.34 | 0.93 | 0.90 | +0.78 | 0.93 | 0.99 | +0.15 [−0.18, +0.27] tie |
| R4 sim pretrain + real fine-tune | 5 | **1.70** | 2.46 | 0.94 | 0.90 | +0.63 | 0.87 | 0.83 | +0.16 [−0.19, +0.34] tie |
| air2stream (pooled) | ref | **1.84** | 2.63 | 0.94 | 0.82 | −0.66 | 1.00 | 0.93 | +0.29 [−0.23, +1.12] tie |
| logistic (Mohseni 1998, pooled) | ref | **1.91** | 2.54 | 0.90 | 0.87 | −0.45 | 1.05 | 0.94 | +0.36 [−0.12, +0.76] tie |
| P0 physics only (StreamHeat, default parameters) | – | **2.84** | 3.51 | 0.80 | 0.79 | +1.68 | 1.41 | 0.83 | +1.29 [+0.98, +1.70] loss |
| day-of-year climatology (pooled) | ref | **6.45** | 6.64 | 0.30 | 0.50 | −5.24 | 3.41 | 0.91 | +4.91 [+3.96, +5.43] loss |

**Gauged** (main gauges; observed water temperature up to day t − lead is an input):

| Row | lead 1 | lead 3 | lead 7 | cov90 L3 |
|---|---|---|---|---|
| A1 EnKF on StreamHeat | 0.72 | 1.06 | 1.19 | 0.92 |
| G1 Chronos-2 zero-shot | 0.64 | 0.97 | 1.13 | 0.90 |
| persistence | 0.84 | 1.45 | 2.03 | – |

G1 vs A1: L1 −0.08 [−0.20, +0.02] tie; L3 −0.09 [−0.27, +0.01] tie; L7 −0.06 [−0.23, +0.02] tie. G1 vs persistence: L1 −0.20 [−0.27, −0.06] win; L3 −0.47 [−0.87, −0.35] win; L7 −0.90 [−1.18, −0.71] win.

## Learning curves (median RMSE over basins, °C; mean ± sd over repeats)

Real-label arms: 15 frozen nested subsets of the 526 real-train station-years (k = 10 ×5 repeats, 30 ×4, 100 ×3,
300 ×2, 526 ×1) plus each arm's own k = 0 member, each trained from scratch with the same 4,000 steps. R5's k = 0 member
is the untrained network. R1 and R2 share a k = 0 member (with no labels R1's calibration returns the default physics).

**Main (unseen gauges)**

| Arm | k = 0 | k = 10 | k = 30 | k = 100 | k = 300 | k = 526 |
|---|---|---|---|---|---|---|
| R1 | 1.93 | 1.71 ± 0.19 | 1.84 ± 0.17 | 1.48 ± 0.05 | 1.35 ± 0.02 | 1.17 |
| R2 | 1.93 | 1.94 ± 0.26 | 1.86 ± 0.09 | 1.55 ± 0.08 | 1.30 ± 0.01 | 1.15 |
| R3 | 1.82 | 2.26 ± 0.12 | 2.07 ± 0.09 | 1.67 ± 0.05 | 1.41 ± 0.03 | 1.39 |
| R4 | 1.82 | 1.61 ± 0.02 | 1.52 ± 0.02 | 1.36 ± 0.02 | 1.40 ± 0.01 | 1.26 |
| R5 | 6.22 | 1.85 ± 0.34 | 1.75 ± 0.15 | 1.60 ± 0.11 | 1.37 ± 0.05 | 1.21 |
| P0 | 2.62 |  |  |  |  |  |
| S1 | 1.57 |  |  |  |  |  |
| S2 | 1.70 |  |  |  |  |  |
| S3 | 1.78 |  |  |  |  |  |
| Clim |  | 3.65 ± 0.28 | 3.54 ± 0.11 | 3.52 ± 0.03 | 3.50 ± 0.00 | 3.47 |
| Logistic |  | 2.11 ± 0.03 | 2.08 ± 0.03 | 2.05 ± 0.03 | 2.08 ± 0.01 | 2.07 |
| air2stream (pooled) |  |  |  |  |  | 2.09 |

**Temporal (seen gauges, unseen years)**

| Arm | k = 0 | k = 10 | k = 30 | k = 100 | k = 300 | k = 526 |
|---|---|---|---|---|---|---|
| R1 | 1.73 | 1.76 ± 0.13 | 1.44 ± 0.17 | 0.95 ± 0.05 | 0.74 ± 0.03 | 0.69 |
| R2 | 1.73 | 1.85 ± 0.11 | 1.52 ± 0.14 | 1.01 ± 0.09 | 0.77 ± 0.02 | 0.69 |
| R3 | 1.85 | 1.95 ± 0.08 | 1.71 ± 0.04 | 1.14 ± 0.08 | 0.93 ± 0.01 | 0.87 |
| R4 | 1.77 | 1.56 ± 0.08 | 1.33 ± 0.10 | 1.07 ± 0.03 | 0.86 ± 0.03 | 0.81 |
| R5 | 6.59 | 1.82 ± 0.27 | 1.33 ± 0.03 | 0.99 ± 0.04 | 0.76 ± 0.00 | 0.71 |
| P0 | 2.43 |  |  |  |  |  |
| S1 | 1.57 |  |  |  |  |  |
| S2 | 1.76 |  |  |  |  |  |
| S3 | 1.72 |  |  |  |  |  |
| Clim |  | 3.99 ± 0.24 | 3.79 ± 0.14 | 3.70 ± 0.26 | 3.87 ± 0.00 | 3.74 |
| Logistic |  | 2.23 ± 0.03 | 2.21 ± 0.05 | 2.22 ± 0.03 | 2.22 ± 0.00 | 2.24 |
| air2stream (pooled) |  |  |  |  |  | 2.13 |

**Region (unseen regions)**

| Arm | k = 0 | k = 10 | k = 30 | k = 100 | k = 300 | k = 526 |
|---|---|---|---|---|---|---|
| R1 | 1.87 | 2.10 ± 0.22 | 2.27 ± 0.45 | 2.02 ± 0.08 | 1.59 ± 0.09 | 1.46 |
| R2 | 1.87 | 2.10 ± 0.18 | 2.35 ± 0.46 | 1.97 ± 0.43 | 1.45 ± 0.07 | 1.41 |
| R3 | 1.86 | 2.64 ± 0.05 | 2.81 ± 0.24 | 2.26 ± 0.10 | 1.80 ± 0.12 | 1.66 |
| R4 | 1.83 | 1.93 ± 0.04 | 1.94 ± 0.05 | 1.84 ± 0.13 | 1.69 ± 0.03 | 1.70 |
| R5 | 9.69 | 2.08 ± 0.22 | 2.06 ± 0.32 | 1.82 ± 0.26 | 1.74 ± 0.17 | 1.52 |
| P0 | 2.84 |  |  |  |  |  |
| S1 | 1.55 |  |  |  |  |  |
| S2 | 1.70 |  |  |  |  |  |
| S3 | 1.66 |  |  |  |  |  |
| Clim |  | 6.08 ± 0.33 | 6.29 ± 0.29 | 6.53 ± 0.34 | 6.27 ± 0.02 | 6.45 |
| Logistic |  | 2.01 ± 0.14 | 1.89 ± 0.03 | 1.90 ± 0.04 | 1.87 ± 0.01 | 1.91 |
| air2stream (pooled) |  |  |  |  |  | 1.84 |

k at which each real-label arm first matches S1 (mean over repeats at or below S1's median RMSE):
main {'R1': 100, 'R2': 100, 'R3': 300, 'R4': 30, 'R5': 300}; temporal {'R1': 30, 'R2': 30, 'R3': 100, 'R4': 10, 'R5': 30}; region {'R1': 526, 'R2': 300, 'R3': None, 'R4': None, 'R5': 526}
(None = never). k* for H4 per period: main: R1 526, R2 300, R3 None, R4 526, R5 526, temporal: R1 300, R2 300, R3 None, R4 None, R5 300, region: R1 300, R2 300, R3 None, R4 None, R5 526.

## Extremes (median over basins of the RMSE on each basin's extreme days, °C; median bias in brackets)

**Main**

| Row | hot RMSE (bias) | heatwave RMSE (bias) | pnw2021 RMSE (bias) |
|---|---|---|---|
| P0 | 2.29 (+1.03) | 2.63 (+1.17) | 2.88 (+1.63) |
| S1 | 1.50 (+0.99) | 1.67 (+1.28) | 2.55 (+2.38) |
| S2 | 1.51 (+1.05) | 1.70 (+1.07) | 2.57 (+2.26) |
| S3 | 2.08 (+1.75) | 2.00 (+1.87) | 3.09 (+3.02) |
| R1 | 1.58 (−0.76) | 1.54 (−0.34) | 1.98 (+0.90) |
| R2 | 1.35 (−0.33) | 1.37 (−0.06) | 1.64 (+0.23) |
| R3 | 1.59 (+0.36) | 1.62 (+0.68) | 1.87 (+1.05) |
| R4 | 1.53 (+0.97) | 1.59 (+1.15) | 2.28 (+0.92) |
| R5 | 1.46 (−0.34) | 1.41 (+0.21) | 1.89 (+0.60) |
| Logistic | 2.38 (+0.11) | 2.32 (+1.58) | 6.38 (+5.38) |
| air2stream (pooled) | 2.66 (−0.71) | 2.52 (+0.39) | 4.95 (+4.71) |

Basins: hot 44, heatwave 44, pnw2021 13.

**Temporal**

| Row | hot RMSE (bias) | heatwave RMSE (bias) | pnw2021 RMSE (bias) |
|---|---|---|---|
| P0 | 2.82 (+0.60) | 2.98 (+0.96) | 3.12 (+0.86) |
| S1 | 1.96 (+1.13) | 1.85 (+1.46) | 1.90 (+1.30) |
| S2 | 2.21 (+1.27) | 2.32 (+1.54) | 2.28 (+2.21) |
| S3 | 2.40 (+1.75) | 2.43 (+2.17) | 2.35 (+2.19) |
| R1 | 0.70 (−0.12) | 0.81 (+0.12) | 0.72 (+0.29) |
| R2 | 0.71 (+0.01) | 0.82 (+0.23) | 0.64 (+0.15) |
| R3 | 1.02 (−0.13) | 0.99 (+0.11) | 1.02 (+0.34) |
| R4 | 0.85 (+0.12) | 0.88 (+0.33) | 0.76 (+0.29) |
| R5 | 0.70 (−0.21) | 0.80 (+0.11) | 0.59 (+0.42) |
| Logistic | 2.91 (+0.18) | 2.58 (+1.87) | 5.58 (+4.98) |
| air2stream (pooled) | 3.15 (−0.82) | 2.78 (+0.52) | 4.14 (+4.01) |

Basins: hot 36, heatwave 35, pnw2021 12.

**Region**

| Row | hot RMSE (bias) | heatwave RMSE (bias) |
|---|---|---|
| P0 | 2.11 (+0.46) | 2.08 (+0.69) |
| S1 | 1.62 (+0.64) | 1.64 (+0.96) |
| S2 | 1.65 (+0.74) | 1.94 (+1.04) |
| S3 | 1.75 (+0.82) | 1.96 (+1.60) |
| R1 | 1.19 (−0.89) | 1.41 (−0.69) |
| R2 | 1.04 (−0.53) | 1.14 (−0.25) |
| R3 | 1.58 (−1.48) | 1.44 (−1.00) |
| R4 | 1.29 (+0.81) | 1.37 (+1.10) |
| R5 | 1.64 (−1.43) | 1.71 (−0.93) |
| Logistic | 1.93 (−0.15) | 2.23 (+1.11) |
| air2stream (pooled) | 2.37 (−2.29) | 1.84 (−0.89) |

Basins: hot 25, heatwave 25.

`hot` = each basin-period's top 5 % observed days (chosen on the observation, so every model reads low there);
`heatwave` = days when the 3-day mean ERA5-Land air maximum reaches the basin's 1981-2010 99th percentile, plus 3
days; `pnw2021` = 25 June-10 July 2021 at HUC2 17 gauges. The real-label arms' 90 % bands cover
0.00-0.44 of heat-dome days
(nominal 0.90).

## Calibration: coverage and CRPS (median over basins; nominal 0.50 / 0.90)

| Row | main cov50 / cov90 | main CRPS | region cov50 / cov90 | region CRPS |
|---|---|---|---|---|
| R4 sim pretrain + real fine-tune | 0.41 / 0.87 | 0.62 | 0.34 / 0.83 | 0.87 |
| R2 physics + learned residual | 0.24 / 0.55 | 0.65 | 0.19 / 0.50 | 0.80 |
| R5 black box | 0.28 / 0.62 | 0.67 | 0.21 / 0.58 | 0.93 |
| R1 calibration + learned discrepancy | 0.23 / 0.56 | 0.69 | 0.17 / 0.48 | 0.87 |
| R3 physics-penalised learner | 0.29 / 0.69 | 0.70 | 0.24 / 0.69 | 0.75 |
| S1 sim-only LSTM (dev-calibrated prior) | 0.41 / 0.84 | 0.78 | 0.42 / 0.87 | 0.78 |
| S2 domain randomisation (priors x2) | 0.64 / 0.99 | 0.87 | 0.74 / 0.99 | 0.93 |
| S3 domain adaptation (unlabelled real inputs, CORAL) | 0.44 / 0.96 | 0.90 | 0.55 / 0.99 | 0.87 |
| air2stream (pooled) | 0.52 / 0.94 | 0.97 | 0.61 / 0.93 | 1.00 |
| logistic (Mohseni 1998, pooled) | 0.50 / 0.91 | 1.03 | 0.56 / 0.94 | 1.05 |
| P0 physics only (StreamHeat, default parameters) | 0.41 / 0.89 | 1.27 | 0.40 / 0.83 | 1.41 |
| day-of-year climatology (pooled) | 0.56 / 0.95 | 1.74 | 0.16 / 0.91 | 3.41 |
| A1 EnKF on StreamHeat (gauged L1 / L3 / L7) | 0.93 / 0.92 / 0.93 (cov90) | 0.34 / 0.49 / 0.58 | | |
| G1 Chronos-2 zero-shot (gauged L1 / L3 / L7) | 0.93 / 0.90 / 0.90 (cov90) | 0.30 / 0.45 / 0.52 | | |

The zero-label learners and R4 are close to nominal or wide; the real-label arms trained without sims (R1, R2, R3, R5)
are far too narrow away from their training gauges, which is why R4 has the best CRPS on main despite a higher median
RMSE than R1, R2 and R5. The gauged arms are calibrated (A1 by its dev-fitted widening, G1 as shipped).

## Where each approach fails (PREREG section 7: the 5 basins with the largest RMSE per arm)

Gauges in the worst five of the most rows, main: 01466500 (11), 14158500 (10), 01484100 (7), 09505800 (5), 10336645 (5), 13018300 (4), 09066300 (3), 12117000 (3).
Region: 06037500 (11), 02298123 (8), 06879650 (7), 06784000 (6), 02077200 (5), 02212600 (5), 02450250 (4), 06191500 (3).
The main list is led by McDonalds Branch (NJ Pine Barrens, 6 km²), the McKenzie River at the outlet of Clear Lake
(OR, spring-fed), Beaverdam Branch (DE coastal plain) and General Creek (Lake Tahoe): groundwater, spring and lake
effects the inputs do not describe. The sim-trained rows run warm there; the real-label rows miss by less. Per-arm
worst five and per-class medians: `results/analysis.json` (`failures`).

## Compute

| Arm | train CPU-h (all rungs and members) | members | exam predict CPU-min |
|---|---|---|---|
| A1 | 0.40 | 1 | 2.1 |
| Clim | 0.01 | 15 | 0.0 |
| G1 | 0.00 | 1 | 127.0 |
| Logistic | 0.01 | 15 | 0.0 |
| P0 | 0.00 | 1 | 0.2 |
| R1 | 4.07 | 16 | 2.1 |
| R2 | 2.21 | 16 | 1.3 |
| R3 | 2.20 | 16 | 1.1 |
| R4 | 2.13 | 16 | 1.1 |
| R5 | 2.18 | 16 | 1.1 |
| S1 | 0.39 | 1 | 0.1 |
| S2 | 0.40 | 1 | 0.1 |
| S3 | 0.47 | 1 | 0.1 |

Single thread throughout. The exam's predict CPU was about 136 CPU-minutes in all, 127 of them G1
(approximate: the restart killed its worker and the resumed process recorded only its own 18.5 minutes).
The registry had estimated 409, mostly because R1 and R2 cache StreamHeat per basin across their 16 members. Compute did not buy skill: R1 spent 1.9
of its 4.1 CPU-hours calibrating StreamHeat per member and ends level with R2.

## Against earlier work

- **River and Vehicle bake-offs: "families converge; the simulator is the lever."** Those experiments changed the
  learner (River: nine families within about 0.01 NSE of each other; Vehicle: seven networks and trees within 11.7-13.0 %
  MdAPE) and found the gains in the simulator. Changing the *approach* moved more: from the sim-only S1 to the best
  real-label arm is −0.42 °C on unseen gauges (a win, about a quarter of the error),
  and from physics alone to S1 −1.04 °C. But the bake-offs' shape comes back on both
  sides of the dial. With all labels the approaches converge (R1, R2, R4, R5 within 0.11 °C, all
  ties), as the families did. With none, the simulator is the lever: calibrating its prior on 10 dev basins is the one
  zero-label change that wins, and domain randomisation or adaptation (the zero-label analogue of swapping the
  learner) tie. And in regions no arm had seen, changing the approach moved the median by at most
  0.16 °C, all ties: out of the
  training envelope, real labels behave like another learner family.
- **Prior Wars: "a simulator is worth tens of real labels, not hundreds."** Prior Wars counted rows. Here a label unit
  is a station-year (one gauge-year with at least 100 labelled days; 100 station-years is roughly 30,000 labelled days),
  and the sim-only network was worth about 100 of them to a physics-anchored learner, 300 to the black box and
  30 to a network pretrained on the same simulator. Out of region it was worth more than all 526.
- **For the dial:** stops 4-6 pay only with hundreds of station-years and only where the exam resembles the training
  regions. The cheapest steps keep the claim: calibrate the simulator on dev (stop 1); if labels arrive, start from the
  simulator (stop 5, R4) or keep physics as an input (stop 4, R2).

## Limits

- 10 dev basins gated every rung; differences under about 0.1 °C there are noise.
- HUC2 17 (Pacific Northwest) holds 47 % of the real-train station-years; small subsets often come from one region.
- Main-exam gauges are snowier, smaller and colder than real-train (new sensors since 2015; median snow fraction 0.30
  vs 0.18, mean labelled temperature 9.6 vs 11.3 °C). Documented at the split, not fixed.
- G1's released rung changed two things at once (Chronos-Bolt to Chronos-2, and the air-temperature covariate).
- R1 and R2 share their k = 0 member by construction.
- The real-label arms' 90 % bands are too narrow (cov90 0.55-0.69 on main at
  k = 526; R4 0.87); no widening was fitted on real-train.
- S1's released rung uses the dev-calibrated bank, S3's the standard bank; compare S3 with R4's k = 0 member (the S1
  base recipe on the standard bank, byte for byte) to isolate the domain loss.
- One learner and budget (64-unit LSTM, 4,000 steps); the black box was still improving at k = 526.
- The region exam is 25 gauges in two HUC2s; the heat dome 13 gauges for 16 days.
- H4's k* rule measures the top of the curve (reach R5's k = 526 score + 0.10 °C). R2 passes it at k = 300 by 0.01 °C
  and not on every repeat; R4, ahead of R5 at every k up to 100, fails it. Read the curves, not only k*.
- Restarts: container restarts at 04:10 and 07:15 killed Phase 2 jobs (resumed from checkpoints), and one at 14:45
  killed the exam driver during G1's last lead (resumed with `exam.py --resume`; G1 is deterministic and its hash was
  unchanged). G1's exam CPU time is approximate as a result.
- The exam stored each arm's daily mean, 5 % and 95 % quantiles only; 50 % coverage is scored but daily 50 % bands are
  not stored.

## How it was run

- **Data** (agent B): NWIS daily water temperature (00010) at 145 usable CAMELS-US gauges (482,040 labelled days),
  QC'd; ERA5-Land forcing (Caravan) and NWIS discharge via WaterData. Frozen splits (seed 20261127): real-train 66
  gauges / 526 station-years (WY1981-2015), dev 10, main exam 44 (WY2016-2023), temporal 36, region 25 (HUC2 03, 10).
- **Physics** (agent A): StreamHeat, a lumped stream heat budget (shortwave with riparian shading, longwave, latent and
  sensible heat, bed conduction, advected groundwater, snowmelt and runoff) coupled to WaterSim; verification in
  `checks/`. Banks: 6,000 standard sims, 6,000 wide-prior sims, a frozen 600-sim validation set.
- **Arms** (Phase 2): the shared learner in `arms_common/learner.py`, frozen; each arm in its own folder with a card,
  `ratchet.json` (≤ 2 rungs, decided on the frozen sim set and the dev gate) and a label ledger audited by
  `register.py`.
- **Exam** (Phase 3): `exam.py --run` once, run id `20261128T125117`. The driver is sequential; while it scored G1 (the long job)
  a second process ran exam.py's own `--worker` mode for the other arms under the same run id (same code, same guard,
  per-process; logged in `phase3/STATUS.md`). A container restart at 14:45 killed the driver during G1's last lead
  (30 of 44 basins checkpointed); it was resumed once with `exam.py --resume`, which keeps finished jobs and the
  checkpoint (never `--run` again). Every artefact hash was unchanged after scoring; 0 error rows.

Data credits: USGS NWIS (public domain); CAMELS (Newman et al. 2015; Addor et al. 2017) and Caravan v1.6 / ERA5-Land
(Kratzert et al. 2023; Muñoz-Sabater et al. 2021), CC BY 4.0. Methods: Mohseni et al. (1998), Toffolon & Piccolroaz
(2015). Chronos-2 Small (Ansari et al. 2025), Apache-2.0.
