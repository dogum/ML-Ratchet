# Water forcing: how much of each exam gap is the ERA5-Land forcing? Pre-registration

Status: **FROZEN 12 Dec 2026.** The owner answered the ten open decisions (all as recommended) and said go in the
session chat on 12 Dec 2026, relayed to the agent by the coordinator. sha256 of this file in
`results/PREREG_FROZEN.json`. Drafted 11 Dec 2026; until the freeze no exam row had been scored under any new forcing
and no statistic of any kind had been computed on an exam basin or in an exam window. Backlog item: `water-forcing`.

Nothing below runs until the owner (1) answers the open decisions, (2) says go in writing, and (3) the file is frozen
(status line set to FROZEN, sha256 written to `results/PREREG_FROZEN.json`). After the freeze nothing in sections 2-9
may change.

## 0. Open decisions (owner)

| # | Decision | Options | Recommendation and why | Owner's answer |
|---|---|---|---|---|
| 1 | Recent exam (WY2016-23) | (a) leave out; (b) add CPC Unified gauge precipitation (P only) | **(a)**. CAMELS Daymet and NLDAS end on 2014-12-31. CPC needs a new download from NOAA PSL and basin averaging over the Caravan polygons; neither is built or checked. The 3 recent-exam FlowCast rows stay ERA5-Land only. | as recommended (owner, 12 Dec 2026, session chat) |
| 2 | Which products | Daymet, NLDAS, or both | **Both.** Daymet is the primary arm (more water where ERA5-Land is short). NLDAS is the replicate: its days line up with ERA5-Land's on 52 of 52 dev basins, Daymet's on 30 (section 11). | as recommended (owner, 12 Dec 2026, session chat) |
| 3 | Primary arm | D-PT (Daymet P and T only) or D-all (every variable, PET recomputed) | **D-PT.** PET stays ERA5-Land's own column, so the swap cannot also change the PET method. D-all is secondary. | as recommended (owner, 12 Dec 2026, session chat) |
| 4 | PET method in D-all | Caravan FAO-56 PM with (a) ERA5-Land net longwave or (b) FAO-56 eq. 39 net longwave | **(a).** On ERA5-Land's own inputs it reproduces Caravan's PET to a median 0.09 %. (b) alone raises PET by a median 8.6 % on the same inputs: a method change. Albedo 0.23 (FAO-56 reference) either way. | as recommended (owner, 12 Dec 2026, session chat) |
| 5 | Daymet day alignment | (a) CAMELS dates as they are; (b) shift Daymet by one day | **(a).** Daymet's rain falls one day later than ERA5-Land's in 22 of 52 dev basins, on the same day in 30. No single shift fits both groups, and a per-basin shift would be a choice made from data. N-PT is the aligned replicate. | as recommended (owner, 12 Dec 2026, session chat) |
| 6 | Baselines that use forcing | B-refit (GR4J recalibrated on the arm's forcing) and/or B-frozen (ERA5-Land-calibrated GR4J run on the arm's forcing) | **Both; B-refit is the headline.** A modeller with Daymet would recalibrate GR4J. The model cannot be retrained here, so B-refit is the harder test for it. B-frozen is the symmetric test (nothing re-fitted on either side). | as recommended (owner, 12 Dec 2026, session chat) |
| 7 | NLDAS diurnal range | (a) ERA5-Land's daily range around the NLDAS mean; (b) none (T_min = T_max) | **(a).** The CAMELS NLDAS files have tmax = tmin on every day in all 671 basins. Only FlowCast reads T_min and T_max. | as recommended (owner, 12 Dec 2026, session chat) |
| 8 | Optional arm D-lvl | include or not | **Include.** Daymet P rescaled per basin to ERA5-Land's mean over WY2000-08: Daymet's timing at ERA5-Land's level. It is the only way, with frozen weights, to separate "better timing" from "more water", which ERA5-tuned priors in both models react to (section 8). Costs about one more arm of compute. | as recommended (owner, 12 Dec 2026, session chat) |
| 9 | Class thresholds (section 7) | as written, or other values | As written: "method" needs the interval of the change to stay below half the gap. | as recommended (owner, 12 Dec 2026, session chat) |
| 10 | Models in scope | FlowCast, BasinDetective, SnowSense (as the backlog says) | As written. SnowSense has no ERA5-Land input (section 5.3). ReservoirPilot and StreamHeat are out of scope. | as recommended (owner, 12 Dec 2026, session chat) |

## 1. Question

Each water model loses some exam rows to a baseline. FlowCast loses 9 of its 10 main-exam verdict rows; BasinDetective
v1.1 loses 2. Every model and most baselines were driven by ERA5-Land (Caravan v1.6). ERA5-Land is a reanalysis: on
dev basins it has less rain than the gauge-based products in the West, it drifts by about −7 % in precipitation
between WY1981-88 and WY2000-08 (the gauge-based products do not), and 50 of 671 CAMELS basins get more flow than
ERA5-Land rain. The question: if the inputs were gauge-based (CAMELS Daymet or NLDAS), how much of each gap would
close? That part is "the forcing". What stays is "the method".

This is an evaluation-only supplementary exam. It is reported beside the ERA5-Land numbers and never replaces them.

## 2. What does not change

- Model weights and code: `models/flowcast/weights/*`, `models/basindetective/weights/basindetective_v1.npz`, the
  numpy modules `models/flowcast/flowcast.py` and `models/basindetective/basindetective/`.
- Every `model.yaml`, `ratchet.yaml` and `ratchet.json`. Exam verdicts and ratchet decisions stay as they are.
- Splits: `shared/water/data/proc/splits.json` (619 exam, 52 dev CAMELS-US basins; the k = 12 ungauged folds).
- The dev-calibrated knobs inside the models (FlowCast p1 water yield; BasinDetective pbias_v2, drift_v3). They were
  fitted to ERA5-Land; they are not refitted (that would be a new rung, not an evaluation).
- Static attributes (`wd.spec`, `wd.attributes('camels')`), including the ERA5-Land climate indices in them. They
  set the strata, the CAMELS-531 subset, the kNN donors and the GR4J donor lists. Membership stays as shipped.
- Observed flow (Caravan/CAMELS Q, NWIS peaks), NWM, the scoring code and the bootstrap (10,000 resamples,
  numpy `default_rng(20261118)`, 95 % percentile intervals).

## 3. Forcing arms

The switch is `watersim.camels_forcing` (opt-in; the default path is byte-identical to before, section 11.6). Files:
CAMELS v1.2 basin-mean forcing, `data/raw/camels_forcing/` (fetched by `data/scripts/fetch_camels_forcing.py`).
Rule: what a source does not supply comes from ERA5-Land, and nothing else does.

| Arm | P | T_mean | T_min, T_max | SRAD, vp | wind | PET | Role |
|---|---|---|---|---|---|---|---|
| E | ERA5-Land | ERA5-Land | ERA5-Land | ERA5-Land | ERA5-Land | Caravan (ERA5-Land) | reference: must reproduce the shipped numbers |
| D-PT | Daymet | (tmax + tmin) / 2 | Daymet | ERA5-Land | ERA5-Land | Caravan (ERA5-Land), unchanged | **primary** |
| N-PT | NLDAS | NLDAS daily mean | mean ± half the ERA5-Land range | ERA5-Land | ERA5-Land | Caravan (ERA5-Land), unchanged | replicate |
| D-all | Daymet | (tmax + tmin) / 2 | Daymet | Daymet net SW (albedo 0.23), Daymet vp | ERA5-Land | recomputed, see below | secondary |
| D-lvl | Daymet × k_b | (tmax + tmin) / 2 | Daymet | ERA5-Land | ERA5-Land | Caravan (ERA5-Land), unchanged | secondary (decision 8) |

Calls: D-PT `cf.forcing(b, s, e, source='daymet', swap='PT')`; N-PT `source='nldas', swap='PT'` (dtr 'auto' takes the
ERA5-Land range because the file has none); D-all `source='daymet', swap='all'` (lw 'era5land', wind 'era5land',
albedo 0.23). D-lvl: k_b = mean ERA5-Land P / mean Daymet P over 1999-10-01..2008-09-30 for basin b (the calibration
window, never an exam window), applied to every day; a 10-line wrapper, not yet written.

**PET in D-all.** Caravan's own function (`code/pet.py` in the Caravan repository): FAO-56 Penman-Monteith, daily
step, G = 0, es = esat(T_mean), ea = vp, γ from pressure, wind from 10 m to 2 m by FAO-56 eq. 47, Rn = net shortwave +
net longwave, clipped at 0. Inputs from Daymet: T_mean, vp and net shortwave ((1 − 0.23) × srad × dayl / 86,400).
From ERA5-Land: net longwave and wind. Pressure from the basin's mean elevation (FAO-56 eq. 7). This is the same
formula and the same net-longwave source as ERA5-Land's PET column, so only the inputs change.

Which model reads what: GR4J+snow and BasinDetective read P, T_mean and PET only. FlowCast reads all eight columns.
So for GR4J and BasinDetective, D-PT and N-PT change P and T_mean only.

**Baseline modes** (decision 6), for each forcing arm:
- B-refit: GR4J+snow recalibrated per basin on the arm's forcing with `data/scripts/run_gr4j.py` unchanged
  (1998-10-01..2008-09-30, first 365 days spin-up, seed 20261118), then everything downstream re-run.
- B-frozen: the parameters calibrated in arm E, re-simulated on the arm's forcing.
- Donor lists (U-dev, U-k12, kNN) are fixed by the attributes and do not change; donor parameters follow the mode.

## 4. Windows

Main exam only: scored WY1990-99 (1989-10-01..1999-09-30). Inputs are read from 1980-10-01 at the earliest and up to
2014-12-31 at the latest, all inside the CAMELS record (1980-01-01..2014-12-31):
- FlowCast: 1988-10-01..1999-10-01 (365-day warm-up).
- BasinDetective: calibration 1999-10-01..2008-09-30 (forcing and flow), target 1988-10-01..1999-09-30 (forcing).
- GR4J calibration 1998-10-01..2008-09-30; GR4J simulation 1980-10-01..2014-12-31 (the shipped scripts run to
  2023-12-30; under a new forcing the runner ends the run at 2014-12-31, which removes only recent-period numbers that
  are not scored here).

Recent exam (WY2016-23): not re-scored (decision 1).

## 5. Rows re-scored

Notation: (F) = the baseline uses forcing, so it is re-run under each arm and mode; (I) = it does not, so it keeps its
arm-E value. Values are the shipped ERA5-Land numbers (model | baselines).

### 5.1 FlowCast v1.0: 16 of 19 rows

Entry points: model numbers from `models/flowcast/training/src/rescore_main.py` (`run`, then `summary`: NSE, KGE,
FHV, annual peaks, CAMELS-531, coverage, strata, nowcast); the flood-peak row from the `val` part of
`peak_table()` in `models/flowcast/training/src/rescore_recent.py`. Baselines from `shared/water/data/scripts/`:
`run_gr4j.py` → `run_baselines_flow.py` (clim, persist1, gr4j, nn_dev, nn_k12, nwm) → `run_baselines_peaks.py`
(cal_median, gr4j_ratio, nwm_ratio). Persistence at leads 3 and 7 comes from `rescore_main.py` (observed flow).

| # | Row | Verdict | FlowCast | Baselines |
|---|---|---|---|---|
| F1 | Main exam, ungauged, median daily NSE | loss | 0.341 | U-k12 0.385 (F), U-dev 0.372 (F), climatology 0.065 (I) |
| F2 | Main exam vs gauged and operational references, median NSE | loss | 0.341 | NWM v3.0 0.55 (I), persistence 1 d 0.475 (I), GR4J calibrated 0.473 (F) |
| F3 | Main exam, median KGE | loss | 0.367 | U-k12 0.462 (F), U-dev 0.433 (F), climatology −0.054 (I) |
| F4 | Main exam, FHV (top 2 %), median | loss | −30.9 | U-k12 −21.0 (F), U-dev −27.3 (F), climatology −80.7 (I) |
| F5 | Main exam, annual daily peaks, median abs. error | loss | 52.2 | U-k12 45.5 (F), U-dev 47.3 (F), climatology 84.5 (I) |
| F6 | Flood peaks (instantaneous; daily max × 1.38), main exam | loss | 59.8 | own-record median 42.2 (I), NWM × 1.38 42.4 (I), GR4J × 1.38 46.5 (F) |
| F7 | CAMELS-531 subset, median NSE | loss | 0.357 | U-dev 0.402 (F), U-k12 0.401 (F), climatology 0.062 (I) |
| F8 | Share of exam days in the 90 % band | info | 97.3 | – |
| F9-F13 | Strata: snowy (118), arid (174), humid (128), regulated (37), large (48), median NSE | info | 0.40, 0.21, 0.49, 0.30, 0.23 | U-dev (F), GR4J calibrated (F), NWM (I) |
| F14 | Nowcast lead 1, main exam, median NSE | tie | 0.569 | NWM 0.55 (I), persistence 0.475 (I), GR4J 0.473 (F) |
| F15 | Nowcast lead 3, main exam | loss | 0.474 | NWM 0.55 (I), GR4J 0.473 (F), persistence 3 d −0.19 (I) |
| F16 | Nowcast lead 7, main exam | loss | 0.426 | NWM 0.55 (I), GR4J 0.473 (F), persistence 7 d −0.465 (I) |

Not re-scored (recent exam, decision 1): recent ungauged NSE, recent vs references, nowcast lead 1 recent.

### 5.2 BasinDetective v1.1: 29 of 33 rows

Entry points: `models/basindetective/training/exam_v11.py` (the v1.1 path: `rescore.stage_baselines()`,
`rescore.stage_peaks()`, `realfeats.build('exam')`, `exam.main(weights)`), then the paired bootstrap and per-row
verdicts of `models/basindetective/training/rescore.py` (`boot`, `compare`, `row_verdict`; the code behind
`exam_v11_rescore.json`). Baselines: `run_gr4j.py` (parameters), `rescore.stage_baselines()` (re-simulation),
`realfeats.build` (GR4J model-implied change, Budyko-Fu, own 1999-2008 value, GR4J misfit, seasonal damping),
`run_baselines_detective.py` (kNN on attributes).

| Rows | Verdicts | Baselines |
|---|---|---|
| B1-B6: change of mean flow, runoff ratio, BFI, Q5, Q95, half-flow date; Spearman ρ (619) | tie, **loss** (runoff ratio, 0.439 vs GR4J 0.499), tie ×4 | GR4J calibrated, model-implied (F); Budyko-Fu (F; mean flow and runoff ratio only); GR4J simulated minus observed (F) |
| B7-B12: the same six changes, median abs. error | **loss** (mean flow, 0.092 vs Budyko-Fu 0.077), tie ×5 | as above, plus no change (I) |
| B13-B18: level of the six signatures in 1989-99, ρ | win ×4, tie ×2 | GR4J sim (F); own 1999-2008 value (I, except runoff ratio: F); kNN on attributes (I, except runoff ratio: F) |
| B19-B22: regulation AUCs (storage > 10 %, > 50 %, any reservoir; peak codes 5/6) | tie ×4 | seasonal damping index (I), GR4J misfit (F), chance (I) |
| B23: log storage ρ (53 basins) | info | – |
| B24-B29: six strata (snow, rain, arid, humid, regulated, runoff ratio > 1), ρ of the six changes | info | GR4J model-implied (F) |

Not re-scored: the 4 dev-twin rows (hidden properties of 260 simulated twins of dev basins; no exam basin).

Truths: flow signatures come from observed flow and do not change. The runoff-ratio truths (B2, B8, B14) divide by
the forcing's P, so each arm has its own truth; these rows answer a slightly different question per arm. Stratum
B29 keeps its shipped ERA5-Land membership (42 basins); the arm's own count is reported beside it.

### 5.3 SnowSense: 0 rows

SnowSense reads the station's own SNOTEL precipitation and temperature, never ERA5-Land. Its exam (WY2011-25) runs
past the CAMELS record, and CAMELS forcing is a basin mean, not a station value. There is nothing to swap.

### 5.4 Totals

45 rows (16 FlowCast, 29 BasinDetective) × 4 forcing arms (D-PT, N-PT, D-all, D-lvl) × 2 baseline modes, plus arm E.
Primary rows: the 11 rows that are losses under ERA5-Land (F1-F7, F15, F16, B2, B7). The rest are secondary.

## 6. How an arm is run

A runner, `experiments/water-forcing/run_arm.py` (not yet written; it waits for the decisions), runs each entry point
above unchanged inside `with cf.swapped(wd, source, swap=...)`, so every `wd.forcing(...)` call returns the arm's
forcing. Per arm it:
- sets `ML_RATCHET_WORK=work/water-forcing/<arm>/` (git-ignored), so `exam_v11.py`'s once-only guard and every work
  file are per arm;
- uses a per-arm data root whose `proc/baselines/` is empty and whose other folders are links to the real data, so
  no shipped baseline file is overwritten;
- does not call `rescore.py`'s `main()` (it writes into `models/basindetective/training/`); it calls the functions;
- writes per-basin scores (no time series) and summaries to `experiments/water-forcing/results/<arm>/`, once; it
  refuses to overwrite;
- appends every start to `results/RUNLOG.md` with the git commit, the PREREG sha256 and the arm.

Before the go, the runner is checked on dev basins and non-exam windows only (the same guards as `dev_check.py`).

## 7. "The gap is forcing" vs "the gap is method" (fixed before any number)

For a row and one of its baselines b, with the metric oriented as the shipped row orients it (higher is better;
errors negated; FHV by its distance from 0):

- G_E = median(model, E) − median(b, E): the gap under ERA5-Land. Negative = the model is behind.
- G_X = median(model, X) − median(b, X): the gap under forcing arm X.
- Δ = G_X − G_E: how much the gap changes. s = Δ / |G_E|: the share of the gap that closes.
- Own change = median(model, X) − median(model, E): does the model itself do better with this forcing?

All intervals come from one paired bootstrap over the exam basins, the same 10,000 index draws for E and X (numpy
`default_rng(20261118)`), 95 % percentiles. A pair uses the basins where every value it needs is finite in both E
and X, as the shipped code does within one arm.

Classes, for each pair that is a loss under E:

| Class | Rule |
|---|---|
| **forcing** | Δ > 0 (interval excludes 0) **and** no longer a loss under X (interval of G_X includes 0 or lies above it) |
| **partly forcing** | Δ > 0 (interval excludes 0), still a loss under X. s is reported with its interval. |
| **method** | Δ's interval includes 0 **and** its upper end is below 0.5 × \|G_E\|, still a loss under X |
| **widened** | Δ < 0 (interval excludes 0) |
| **inconclusive** | anything else (for example Δ's interval includes 0 but reaches 0.5 × \|G_E\| or more) |

Pairs that are not losses under E get G_X, Δ and the class "n/a", flagged "new loss" or "new win" if the verdict
changes. A row's class is the class of its binding baseline: the one with the most negative G_E among those that win
the row under E (F1 U-k12, F2 NWM, F3 U-k12, F4 U-k12, F5 U-k12, F6 own-record median, F7 U-dev, F15 NWM, F16 NWM,
B2 GR4J calibrated, B7 Budyko-Fu). Every other pair is reported too.

For a binding baseline marked (I), Δ equals the model's own change. For one marked (F), both sides move.

Headline, per model, from D-PT with B-refit (mechanical):
- "mostly forcing": at least half of the model's loss rows are forcing, or partly forcing with s ≥ 0.5.
- "mostly method": at least half are method or widened.
- otherwise "mixed".
N-PT is the replicate. Where D-PT and N-PT give different classes for a row, the headline calls the row
"product-dependent" and names both. D-all, D-lvl and B-frozen are reported in full and do not enter the headline.

With 11 primary rows and 95 % intervals, about one class in twenty can be wrong by chance. No correction is applied;
the counts are descriptive.

## 8. Known confounds (stated before any number)

1. **ERA5-tuned priors inside the models.** FlowCast's water-yield rung (p1) fitted, on dev basins, the multiplier m
   on ERA5-Land precipitation that matches observed mean flow (log m = −0.088 + 0.058 elev_km + 0.153 snow share +
   0.397 log(P/3); m from 0.53 to 1.71), and the network was trained with it. BasinDetective's pbias_v2 and
   drift_v3 fitted ERA5-Land's precipitation bias and its decadal drift into the training bank. With frozen weights,
   a gauge-based forcing gets these corrections on top (on dev, FlowCast's predicted flow over the forcing's own P,
   WY2001-08, at two Pacific Northwest basins rose from 1.01 and 0.80 under ERA5-Land to 1.16 and 1.12 under
   Daymet, whose P there is already higher). So a "method" or
   "widened" class under frozen weights includes "the model was tuned to ERA5-Land". Separating that needs a retrain
   with priors fitted to the new forcing: a new rung, not this check. D-lvl removes the level part of this confound,
   not the drift part.
2. **Runoff-ratio truths change with P** (section 5.2).
3. **Daymet's day.** In 22 of 52 dev basins Daymet's rain falls a day later than ERA5-Land's. A daily model scored
   by NSE pays for that on flashy basins. N-PT has no such shift.
4. **Gauge-based is not true.** Daymet and NLDAS agree with each other on the decadal precipitation drift (log
   ratio +0.024 and +0.013). The observed flow drift on dev is −0.075 and ERA5-Land's precipitation drift −0.071.
   The dev data cannot say which forcing is right. A row that improves under D-PT is evidence about inputs, not
   proof that ERA5-Land is wrong.
5. **Baselines refit, model frozen.** Recalibrated GR4J can absorb a forcing bias in its parameters (x2, the
   exchange term); the frozen network cannot. On dev, recalibrating on Daymet or NLDAS raised GR4J's median NSE by
   about 0.1 (section 11.8). This favours the baselines under B-refit; B-frozen shows how much.

## 9. Stop rules

1. Nothing is scored before the owner's written go and the freeze.
2. Arm E runs first through the same runner. It must reproduce FlowCast's shipped main-exam medians
   (`models/flowcast/training/results/rescore_main_summary_2026-11-18.json`, to 1e-6), BasinDetective's v1.1 numbers
   (`exam_v11_rescore.json`, to 1e-9 relative, the tolerance `rescore.py` uses) and every baseline value in the two
   `model.yaml` files to their printed digits. If anything differs: stop, find the cause in the runner, log it, run E
   again. No forcing arm runs before E passes. If the only difference is GR4J's calibrated parameters (a scipy
   version can move the optimiser), the owner decides between the shipped parameters from the data release and the
   refit, before any forcing arm runs. If E cannot be reproduced at all, stop and publish that.
3. Each forcing arm must give all 619 exam basins finite P, T_mean and PET on every day it reads (sections 4, 5).
   Otherwise stop and report; no arm is scored on a subset.
4. Each arm is scored once. A crash fix that changes no definition is allowed and logged in `results/RUNLOG.md`.
5. No mapping choice (swap set, PET route, albedo, diurnal range, day alignment, D-lvl factors) and no threshold in
   section 7 changes after the first exam number of any forcing arm exists.
6. The arms here are all the arms. Anything added later is labelled post hoc and reported apart.

## 10. What is published, whatever the result

- `experiments/water-forcing/RESULTS.md`: every row, arm and baseline mode with G_E, G_X, Δ, s, the class, the
  model's own change and the intervals; the per-arm JSON and per-basin CSV files (no time series).
- `docs/experiments/water-forcing.md`: a plain write-up, also if the answer is "method" or "inconclusive".
- A dated section in `docs/water-platform.md` and dated entries in the FlowCast and BasinDetective `NOTEBOOK.md`.
- The ERA5-Land exam rows stay the headline numbers in each `model.yaml`. Whether supplementary info rows go into
  `model.yaml` is the owner's call after reading RESULTS.md; any such row says "supplementary, evaluation-only,
  forcing: CAMELS Daymet". Weights, verdicts and the ratchet do not change.
- The backlog item `water-forcing` gets the outcome and a link.

## 11. Dev-check numbers (dev basins and non-exam years only)

Scripts: `dev_check.py` (results/dev_check.json, dev_check_basins.csv) and `dev_gr4j.py` (results/dev_gr4j.json,
dev_gr4j_basins.csv). 52 dev basins; water years 1981-88 and 2000-14. Both exam windows and their spin-up years
(1988-10-01..1999-09-30, 2014-10-01..2023-09-30) are masked out before anything is computed, and the scripts assert
it. Ratios are source / ERA5-Land. Values: median over dev basins (10th-90th percentile).

### 11.1 Coverage

All 671 CAMELS basins have a Daymet and an NLDAS file; all 52 dev basins have 0 missing days in the windows. Daymet
files have a diurnal range in 52 of 52; NLDAS files in 0 of 52 (tmax = tmin every day). The swe column is 0 in every
file. File headers against WaterData's specs: mean elevation differs by a median 65 m (absolute); areas agree
(median ratio 1.000, 10th-90th percentile 1.000-1.001).

### 11.2 Forcing against ERA5-Land

| Quantity | Daymet | NLDAS |
|---|---|---|
| Mean precipitation ratio | 1.063 (0.908-1.285), range 0.64-1.61 | 0.990 (0.843-1.155) |
| Precipitation ratio, Dec-Feb / Jun-Aug | 1.083 / 1.059 | 0.961 / 1.037 |
| T_mean bias | −0.21 °C (−0.61 to +0.60) | +0.34 °C (−0.11 to +1.06) |
| T_min / T_max bias | −1.75 / +1.05 °C | no range in the file |
| Vapour pressure ratio | 0.919 | 1.017 |
| Net shortwave ratio (albedo 0.23 vs ERA5-Land's own) | 0.881 | 0.947 |
| PET ratio, D-all route (ERA5-Land net longwave) | 0.893 (0.81-1.07) | 0.924 |
| PET ratio, FAO-56 net longwave | 1.020 | 1.045 |
| Daily P correlation, same day / source one day later | 0.589 / 0.584 | 0.737 / 0.319 |
| Basins whose best lag is 0 / +1 day | 30 / 22 | 52 / 0 |
| Wet-day fraction (ERA5-Land 0.362) | 0.296 | 0.344 |

Daymet's precipitation ratio by HUC2 region ranges from 0.66 (HUC 13, Rio Grande) and 0.78 (HUC 09, Souris-Red-Rainy)
to 1.21 (HUC 17, Pacific Northwest), 1.29 (HUC 15) and 1.34 (HUC 14). On the 8 snowy dev basins (ERA5-Land snow
share > 0.3) it is 1.092 (NLDAS 1.041).

### 11.3 Runoff ratio above 1 (WY1981-88 and WY2000-14)

| Forcing | Dev basins with runoff ratio > 1 | Median runoff ratio |
|---|---|---|
| ERA5-Land | 3 of 52 (12041200 at 1.51, 14185900 at 1.12, 14306340 at 1.05; all HUC 17) | 0.396 |
| Daymet | 1 of 52 (12041200 at 1.16) | 0.348 |
| NLDAS | 1 of 52 (12451000 at 1.02) | 0.378 |

ERA5-Land has 50 of 671 such basins over its whole record; that count is from the data documentation, not from this
check.

### 11.4 Decadal drift, WY2000-08 against WY1981-88 (log ratio)

| | ERA5-Land | Daymet | NLDAS |
|---|---|---|---|
| Precipitation | −0.071 (−0.217 to +0.016) | +0.024 | +0.013 |
| ERA5-Land minus source | – | −0.094 (−0.18 to +0.04) | −0.072 |
| Runoff ratio | +0.016 (median abs. 0.090) | −0.087 (0.148) | −0.052 (0.150) |
| T_mean (°C) | +0.42 | +0.29 (max 2.94) | +0.56 |

Observed flow drift: −0.075 (51 basins). ERA5-Land's precipitation follows the flow; the gauge-based products do
not, so their runoff ratio drifts more. Which is right cannot be told from dev data alone (section 8.4).

### 11.5 PET method

- Caravan's PET re-implemented (`cf.pet_fao56_caravan`) on ERA5-Land's own daily inputs, dewpoint recovered from vp:
  median relative error 0.09 %, worst day 0.005 mm/d.
- One change at a time, on ERA5-Land inputs: pressure from elevation × 1.001; FAO-56 net longwave × 1.086
  (1.065-1.117); wind fixed at 2 m/s × 1.049. Albedo cannot be separated (Caravan has no incoming shortwave).

### 11.6 Default path unchanged

`check_default_identical.py`: the default calls of `watersim.realdata` (400 `random_forcing` draws, `free_windows`,
`check_window`, `nonexam_forcing`, and the 52 dev basins' real ERA5-Land frames) hashed against a `git archive` of
HEAD 53c5193: 914 outputs, 0 differ (`results/default_identity.json`). `tests/test_water_forcing.py` pins the draw hash.

### 11.7 Model input pipelines (5 dev basins, no scoring)

01605500, 02408540, 13240000, 14185900 and 14306340 (fixed draw, seed 20261211), each under ERA5-Land, Daymet and
NLDAS: FlowCast (released numpy module, WY2001-08), BasinDetective (released module; calibration WY2000-08, target
WY1981-88) and GR4J+snow (fixed parameters) all ran. Every output is finite; FlowCast flow is ≥ 0 and its quantiles
are ordered. FlowCast's predicted flow over the forcing's own P rises under Daymet at the two HUC 17 basins (1.01 to
1.16 at 14185900, 0.80 to 1.12 at 14306340). BasinDetective's precipitation-multiplier estimate is lower under Daymet
in all 5 basins (1.18 to 0.84 at 14306340), and its predicted change of log mean flow moves with the forcing
(01605500: +0.27 under ERA5-Land, −0.25 under Daymet).

### 11.8 Calibrated GR4J+snow on dev

`dev_gr4j.py`: WaterData's GR4J+snow (the code and seed of `run_gr4j.py`) calibrated per dev basin on WY2001-08
(spin-up WY2000) and run on WY1982-88 (spin-up WY1981). The shipped calibration starts its spin-up in WY1999, which is
in the main exam window, so it is not used here. Medians over the 52 dev basins (51 with enough flow in WY1982-88).
In brackets: change against E as the difference of medians, its 95 % bootstrap interval over dev basins, and the
number of basins that improve.

| Arm | NSE, calibration WY2001-08 | NSE, WY1982-88 | KGE, WY1982-88 |
|---|---|---|---|
| E (ERA5-Land) | 0.656 | 0.528 | 0.632 |
| D-PT | 0.767 (+0.110; 0.069 to 0.224; 44 of 52) | 0.639 (+0.111; −0.006 to 0.179; 31 of 51) | 0.658 (+0.025; −0.071 to 0.152) |
| N-PT | 0.782 (+0.125; 0.068 to 0.233; 41 of 52) | 0.635 (+0.107; −0.008 to 0.195; 36 of 51) | 0.659 (+0.027; −0.060 to 0.151) |
| D-all | 0.743 (+0.087; 0.043 to 0.203; 42 of 52) | 0.612 (+0.084; −0.043 to 0.156; 29 of 51) | 0.619 (−0.013; −0.108 to 0.100) |

A calibrated GR4J fits the flow better with gauge-based forcing: about +0.1 in median NSE in the calibration years,
and a similar median gain in WY1982-88, whose interval reaches just below 0. Daymet and NLDAS give about the same
gain. D-all is a little below D-PT: the recomputed PET (0.89 × ERA5-Land's) does not help GR4J. This is the size of
move to expect in the forcing-dependent baselines under B-refit (GR4J, U-dev, U-k12, GR4J × 1.38). So a gap to an (F)
baseline can stay or widen even if the model itself gains; the model's own change and the (I) baselines separate
the two.

## 12. Compute and data before the go

- GR4J+snow calibration: 3.6 s per calibration with numba (208 dev calibrations in 755 s). B-refit for 671 basins:
  about 40 min per arm on one core. FlowCast and BasinDetective inference are minutes. All arms (E, D-PT, N-PT,
  D-all, D-lvl, two baseline modes): about 5-7 hours on one core.
- Data the exam runner needs: Caravan CAMELS-US (built), attributes and specs (built), CAMELS forcing (fetched),
  NWIS daily flow and peaks (build running on 11 Dec), NWM v3.0 (stage `nwm`, not yet built; its scores do not change
  but `run_baselines_flow.py` and `run_baselines_peaks.py` read it). scikit-learn is not installed; `rescore.py`
  carries a shim for the one function it needs.
