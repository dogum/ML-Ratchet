# Water Temperature Dial: pre-registration

Status: **FILLED 2026-11-28 by the coordinator, then frozen.** Phase 2 filled the placeholder parts. The Phase 3 coordinator freezes this file with
`python3 harness/exam.py --freeze-prereg` after every arm is registered and BEFORE `exam.py --run`. The exam refuses
to run if this file is not frozen or changed after freezing. Nothing below may be changed after the freeze.

## 1. Question

Hold the learner fixed and vary where physics and real data enter (the "Dial", stops 0-6). How does skill on real
stream temperature change with the number of real labels k, and does the answer differ on extreme days and in
regions no arm has seen?

## 2. Data and splits (frozen 2026-11-28; `data/proc/splits.json`, sha256 in `data/proc/SPLITS_SHA256`)

- Daily mean water temperature, USGS NWIS parameter 00010, at CAMELS-US gauges, QC as in HARNESS.md section 2.
- Train years WY1981-2015; exam years WY2016-2023. Real-train 66 gauges (526 station-years), dev 10, exam 44,
  temporal 36 (real-train gauges in the exam years), region 25 (HUC2 03 + 10, all years WY1981-2023).
- Learning-curve subsets (frozen `data/proc/curves.json`): k = 10 (5 repeats), 30 (4), 100 (3), 300 (2), 526 (all).

## 3. Arms (one line per arm; filled by Phase 2a on 2026-11-28 as the PLANNED set)

Arm ids below are the planned ids. The Phase 2b agents register their arms under these ids, or under the ids the
coordinator assigns. Before the freeze, the coordinator corrects this table to the registered ids and copies each
registry hash from `registry/<arm_id>.json`. Learner arms use the shared learner of section 6. "Members" means the
frozen curve members (section 2): 15 for real-label arms, k0 for zero-label arms.

| arm_id (registered) | approach | dial stop | real labels | headline member | registry hash |
|---|---|---|---|---|---|
| climatology | baseline | - | 15 members | kall | 007968cbc661b77c… |
| logistic | baseline | - | 15 members | kall | 31012f513d2b3e1c… |
| p0_physics | P0: StreamHeat heat budget, default (uncalibrated) parameters, no learner | - | 0 (k0) | k0 | 40ae80c4c1736da8… |
| s1_simonly | S1: shared learner trained on the std StreamHeat bank only | 0-2 | 0 (k0) | k0 | 3429d44f374a7963… |
| s2_domrand | S2: shared learner on the wide bank (same seeds, thermal prior ranges x2) | 0-2 | 0 (k0) | k0 | 1df3c3e62ee5038a… |
| s3_domadapt | S3: shared learner on the std bank + unlabelled real inputs (forcing, discharge) with a domain loss | 3 | 0 (k0) | k0 | b1bcbb9da8235580… |
| g1_chronos | G1: time-series foundation model, zero-shot (Chronos-2 with an air-temperature covariate; gauged boards only), no learner training | - | 0 (k0) | k0 | a23d9fe9dd0a9f92… |
| r1_calib_discrepancy | R1: StreamHeat calibrated on the member's labels + shared learner on the discrepancy (residual target) | 4 | 15 members | kall | c30a920c13207017… |
| r2_phys_residual | R2: uncalibrated StreamHeat Tw as an input + shared learner on obs - physics (residual target) | 4-5 | 15 members | kall | d94e86607d2f5499… |
| r3_phys_penalty | R3: shared learner on real labels + energy-balance penalty in the loss (PINN-style) | 4-5 | 15 members | kall | f3879a97b45e5483… |
| r4_pretrain_finetune | R4: shared learner pretrained on the std bank (S1 recipe), fine-tuned on real labels | 5 | 15 members | kall | 12d2178e836f59de… |
| r5_blackbox | R5: shared learner on real labels only (no physics, no sims) | 6 | 15 members | kall | 6b80026bd3cb3f0f… |
| a1_enkf_streamheat | A1: ensemble Kalman filter on StreamHeat with observed water temperature up to t - lead (gauged) | - | 0 (k0), observations up to day t - lead | k0 | feda6665b9977a69… |

An arm that is not registered by the freeze is removed from this table, with a one-line reason. Its absence is
reported, and the tests below that need it are reported as "not run".

Physics-anchored arms for H2 / H3: p0_physics, s1_simonly, s2_domrand, s3_domadapt, r1_calib_discrepancy,
r2_phys_residual, r3_phys_penalty, r4_pretrain_finetune. Physics-anchored real-label arms (H2, H4): R1-R4 as named in
section 5. Black-box arm: r5_blackbox. Sim-only arm for H1: s1_simonly. Assimilation arm for H5: a1_enkf_streamheat (gauged
boards only). G1 is reported on every board it enters but is in no hypothesis.

## 4. Metrics and boards (as computed by `harness/score.py` and `harness/exam.py`)

- Primary metric: **median over basins of the per-basin RMSE (degC)** on labelled days.
- Secondary: pooled RMSE, median NSE, KGE, bias (and |bias|), CRPS (5-quantile), 50 % and 90 % coverage.
- Boards: `main/ungauged`, `temporal/ungauged`, `region/ungauged`, `main/gauged_L{1,3,7}`; extremes boards
  `<board>/hot`, `<board>/heatwave`, `main|temporal/ungauged/pnw2021`; learning curves `<period>/<arm>`.
- A comparison is a **win / loss** only when the 95 % paired-bootstrap interval of the difference in medians over
  basins (10,000 resamples, seed 20261127) excludes 0; otherwise a **tie**.

## 5. Hypotheses (fixed before any exam number exists)

- **H1, real data wins the average day.** On `main/ungauged`, each real-label arm (R1-R5) at its headline member
  (k = 526) has a lower median RMSE than S1 (sim-only). Test: paired bootstrap, per R arm.
- **H2, physics wins the extremes.** On `main/ungauged/hot` and `main/ungauged/heatwave`, R5 (black box, k = 526)
  has a higher median RMSE than each physics-anchored real-label arm (R2, R3, R4 at k = 526), and a larger median
  |bias|. Test: paired bootstrap of hot_rmse and heatwave_rmse. Also reported on `temporal` and `region`.
- **H3, physics travels.** On `region/ungauged`, the RMSE gap R5 minus (R2, R4) is larger than on `main/ungauged`
  (gap difference with a bootstrap interval over basins).
- **H4, physics saves labels.** On the `main` learning curves, the smallest k at which R2 and R4 reach R5's k = 526
  median RMSE (+ 0.10 degC) is smaller than R5's. Reported as k* per arm (no test; curves with repeat sd).
- **H5, assimilation beats persistence.** On `main/gauged_L3` and `main/gauged_L7`, A1 has a lower median RMSE than
  persistence.
- Every arm must beat climatology on `main/ungauged` (sanity; not a hypothesis).

Change log (2026-11-28, coordinator, before the freeze): arm ids renamed to the registered ids (s2_domrand, s3_domadapt,
g1_chronos, a1_enkf_streamheat). No hypothesis was added, removed or reworded. Dev results were seen by the arm agents
(gates); they changed no hypothesis.

## 6. Budgets (fixed for every arm with a learner)

**The shared learner** (`wtemp/arms_common/learner.py`, frozen 2026-11-28; sha256 in `arms_common/STATUS.md`).
Every arm with a learner (S1, S2, S3, R1, R2, R3, R4, R5) uses it unchanged:
- **Architecture:** one LSTM layer, 64 hidden units, dropout 0.1 before a linear head with 6 outputs: the mean, and 5
  quantiles (5, 25, 50, 75, 95 %), monotone by construction (q05 + cumulative softplus increments). Output in degC,
  centred at 10 degC with scale 8 degC. 25,990 parameters (+256 per extra input channel).
- **Inputs (identical for every arm):** 16 daily channels from the batch (precipitation, air temperature mean, min
  and max, net shortwave, net longwave, vapour pressure, wind, PET, pressure, ERA5-Land SWE, log discharge, a
  missing-discharge flag, sin/cos day of year) + the batch's 18-value static vector, repeated each day. They are
  standardised with frozen constants (`arms_common/norm.json`, from the std StreamHeat bank). An arm may add extra
  input channels computed from the batch only (physics outputs, e.g. StreamHeat Tw), declared in its card.
- **Window and inference:** 730-day windows (365 warm-up + 365 target days); loss on labelled target days only.
  Inference in 365-day target blocks, each with its own 365-day warm-up. Ungauged protocol only.
- **Loss:** MSE of the mean / 8^2 + mean pinball loss of the 5 quantiles / 8. An arm may add one approach term
  (R3's energy-balance penalty, S3's domain loss), declared in its card.
- **Training budget:** 4,000 Adam steps x 32 windows per training run. Learning rate 2e-3 with a cosine decay to
  1e-4, gradient clip 1.0, no weight decay, no early stopping (the last step is used). Measured: 0.11 s per step on
  one thread, so about 7 CPU-minutes per member (sim or real labels). R4 adds the same budget again for fine-tuning,
  on top of the shared S1 pretraining (`arms_common/pretrained/s1_r0_seed0.pt`, 4,000 steps on the std bank).
- **Seeds:** learner seed = the member's repeat index (k = 0 members: 0). It sets the initialisation, dropout and the
  window draws.
- **Members:** each real-label member is trained from scratch (or from the same `init_from`) on its frozen curve
  subset alone, read through `tempdata.LabelBudget`, with the same 4,000 steps at every k.
- **Inference:** numpy only (float64), outputs floored at 0 degC, deterministic. numpy vs torch: max |diff| 1e-14
  degC (float64) and 1e-5 degC (float32).
- **What an arm may set (hooks):** extra input channels and their normalisation; a residual target (the head
  centred on a physics channel); `init_from` a checkpoint; `freeze` of parameter groups for fine-tuning; one extra
  loss term; the mix of training sources (StreamHeat banks, real labels, unlabelled real inputs). Nothing else.

**Simulated data and the frozen sim validation set** (`arms_common/MANIFEST.json`, sha256 of every file):
- std bank: 6,000 StreamHeat sims (4 years each, standard prior);
- wide bank: 6,000 sims, the same seeds and inputs as std, thermal prior ranges x2 (S2);
- **frozen sim val set:** 600 sims from other seeds, standard prior.
All are driven by real ERA5-Land forcing from `splits.json['free_forcing']` (dates <= 2015-09-30), with simulated
discharge as the discharge input. The target is StreamHeat Tw with sensor noise. Sim val skill = the median NSE over
the 600 val sims.

**Rungs:** at most 2 rungs per arm on top of its base recipe r0, decided only on the frozen sim val set and the dev
gate (10 dev basins, headline member):
- real-label arms and S3: keep if the dev median RMSE falls by > 0.10 degC and the sim val skill does not fall by
  more than 0.01;
- S1 / S2: keep if the sim val skill rises by > 0.01 and the dev median RMSE does not rise by more than 0.10 degC,
  or by the real-label rule.
Why 0.10 degC: retraining the S1 base recipe with another seed moved the dev median RMSE by 0.06 degC (sim val skill
by 0.001).
Rungs may change approach knobs only, never the learner or its budget. Every rung is logged in the arm's
`ratchet.json`.

- Real labels: only the frozen curve subsets, through `tempdata.LabelBudget` (audited by `register.py`).
- Dev: 10 basins, train years, for gates, widen-only calibration and simulator calibration only (every arm equally).

## 7. What the exam reports regardless of outcome

All boards for all arms and members, failures and ties included; the learning curves with repeat spread; where each
arm fails (per-class medians, worst basins by a fixed rule: the 5 basins with the largest RMSE for each arm).

## 8. Sign-off

Frozen 2026-11-28 by the Phase 3 coordinator (Claude, cloud session), after all 13 arms in section 3 were registered
and before `exam.py --run`. Registry hashes are in section 3 (first 16 hex digits; full hashes in `registry/`);
exam.py records the full set at run time.
