## 12. PlantDetective  (`plantdetective`)

PlantDetective (grid platform) adapter. Read-only use of models/plantdetective/training and its workspace.

Rows = (unit, calendar-year window) read in the model's 'out' mode (hourly output only; the exam's second mode), built
exactly as training/exam.py builds its 'year' windows. The 'ctx' mode cannot be rebuilt here: its EIA-860 generator
table (PUDL out_eia__yearly_generators.parquet) is no longer on this machine. Features = the model's 171 inputs.
Targets = the model's own transformed targets for min stable load (logit), ramp up p99 (log), starts per year (log1p),
full-load heat rate (log), and the technology class (4). Truth = the unit's whole-record CAMPD truth (exam: 2018-2025;
dev: dev years 2019 and 2021, as the model's dev gate).
Dev = the 40 dev units' year windows; exam = the exam units' year windows (the exam's 'from one calendar year' rows),
a fixed subsample of at most 2 windows per unit (seed 20261118) for the CPU budget; P is scored on the same rows.
Sim pool = the release bank's training windows (set_v2.npz, V = False) of a full year (W = 365 days); frozen simulated
set = set_v2.npz validation windows (V = True), W = 365.

Paths (repository): the training code is models/plantdetective/training. set_v2.npz and the R4_ens networks
(data/models/R4_ens_s*.npz) are in the model's training workspace (its common.DATA). R4_ens is PlantDetective v1.0;
the repository now releases v1.1 (R6), and keeps v1.0's networks packed in plantdetective_weights_v1_0.npz.
The cached real windows go to pw_paths.INPUTS/plantdetective (the same folder in every round).

- Feature table: 171 columns. Dev rows: 60. Exam rows: 781 (395 bootstrap units).
- Fitted targets: `pmin_frac` (reg), `ramp_up` (reg), `starts_yr` (reg), `hr_full` (reg), `tech` (multi).
- Scored items (metric): min stable load (mae_med); ramp up p99 (mape); starts per year (mape); full-load heat rate (mape); technology (acc).
- Headline: mean over min stable load (median abs error, points of pmax), ramp-up p99, starts per year and full-load heat rate (median relative error, %; starts as |(p+1)/(t+1) - 1|, as the card) - all negated - and technology accuracy (%).
- Bootstrap unit: per unit; 395 units.
- Card baselines re-scored beside the arms: .
- C-dev: no (the card has no dev-fitted classical learner).
- LC k values: [5, 10, 20, 40].

**Tuning results (dev and frozen simulated set only):**

- P on dev: headline 5.6352. P on the 400 frozen-sim rows: 13.3213.
- G-dev cross-validation inside dev: raw 13.4846; norm 13.5734 -> **norm**.
- G-sim on the frozen simulated set: raw@1024 17.8213; norm@1024 17.8727; norm@2048 17.7900 -> **norm @ 1024 rows**.

