# Water Temperature Dial: harness (Phase 1, agent B)

One problem (daily stream water temperature at real gauges), one fixed learner, many **approaches** (where physics and
real data enter: the Dial, stops 0-6), equal terms, one real exam run once. This folder holds what every arm shares:
the real data API, the frozen splits and learning-curve subsets, the arm contract, real-label accounting, the
scorer, registration, the once-only exam and the pre-registration template. A Phase 2 arm agent should be able to
start from this page alone. Live status: `STATUS.md`.

```
/home/claude/wtemp/
  data/                      real data (agent B). scripts/ fetch + QC + splits; raw/ NWIS RDB; proc/ products
    proc/splits.json         FROZEN splits (sha256 in proc/SPLITS_SHA256, checked on every load)
    proc/curves.json         FROZEN learning-curve subsets (hash inside splits.json)
    proc/extremes.parquet    FROZEN extreme days per basin-period (hash inside splits.json)
    proc/wt/<gid>.parquet    QC'd daily water temperature, every gauge (read it through tempdata/bake, never directly)
    proc/dev/<gid>.parquet   dev bundle: forcing + discharge + water temperature (train years), + INDEX.csv
    proc/stations.parquet, qc_report.json, split_balance.json, nwis_catalog.csv
  tempdata/                  the data package (guarded readers, LabelBudget); vendor/waterdata = repo byte copy
  harness/
    env.sh        source it first (one thread, data root, numba cache, PYTHONPATH)
    config.py     windows, periods, inputs, constants (single source of truth)
    bake.py       the batch API: dev gate, real-train inputs, make_batch (sims too), guarded exam loaders
    score.py      metrics, summaries, paired bootstrap
    refs.py       classical rows: air2stream, logistic, climatology, persistence (+ residual bands)
    refs_fit.py   fits a2s_pooled once (done)          evaluate.py  dev gate for an arm (+ --refs, eval_pairs)
    armlib.py     loading / validating / hashing arms  register.py  freeze an arm (hash + ledger + audits + smoke)
    exam.py       the once-only exam (+ --check, --rehearsal, --freeze-prereg)
    PREREG.md     pre-registration template (Phase 2 fills it, Phase 3 freezes it)
    arms_ref/     climatology, logistic: reference arms with the full learning curve (registered)
    registry/     one JSON per registered arm + log.jsonl       results/  dev refs, rehearsal, tests; the exam writes here
    tests/test_guard.py   51 guard tests
```

## 1. Rules (the harness enforces what it can)

1. **Same learner, same terms.** Every arm with a learner uses the ONE shared learner (fixed in PREREG.md section 6:
   architecture, inputs, budget, seeds). Same batches, same targets, same dev gate, same exam rows and metrics. Only
   the approach differs (where physics and real labels enter).
2. **Real labels are counted.** Real-train water temperature is read only through `tempdata.LabelBudget(subset)`,
   which writes a ledger (`labels_used.json`) in the arm folder. An arm that uses real labels trains one *member* per
   frozen curve subset (all 15; section 7). `register.py` audits the ledger against `curves.json` and recomputes the
   label hash. Zero-label arms (P0, S1, S2, S3, G1, A1) declare one member with k = 0 and have no ledger entry.
3. **Dev is shared and small.** The 10 dev basins (train years) may be used by every arm for rung gates, widen-only
   calibration and simulator calibration; never as a training target of a learner; not counted in k. Declare the
   uses in `ratchet.json` `real_labels.dev_use`.
4. **Simulations and unlabelled inputs** may use real forcing and discharge of `splits.json['free_forcing']['basins']`
   (CAMELS-US minus the temperature exam and region gauges minus every HUC2 03 and 10 basin), dates <= 2015-09-30.
5. **Never read** exam basins, region basins or any date after 2015-09-30 outside `exam.py`. `tempdata` and `bake`
   raise PermissionError; do not go around them with WaterData or by reading parquet files.
6. **Pre-register, then one exam for all arms.** PREREG.md is frozen (`exam.py --freeze-prereg`) after every arm is
   registered and before `exam.py --run`, which runs once, scores every member of every registered arm and chooses
   nothing. It refuses changed arms, unregistered arm folders, and an unfrozen or edited PREREG.md.
7. **Protocols.** *Ungauged*: forcing + discharge + attributes (all three exam periods). *Gauged*: also observed
   water temperature up to day t - lead, leads 1, 3, 7 days (main exam only). Same-day weather and same-day discharge
   are inputs in both (a hindcast).

## 2. Quick start for an arm agent

```bash
source /home/claude/wtemp/harness/env.sh
export NUMBA_CACHE_DIR=/home/claude/wtemp/arms_xxx/.numba     # your own, if you use numba
```
```python
import sys; sys.path.insert(0, '/home/claude/wtemp/harness')
import bake, score, config as C, tempdata as td
for b in bake.dev_batches(): y = bake.dev_obs(b)                  # 10 dev basins, labelled train years
lb  = td.LabelBudget('k0030_r1', ledger='/home/claude/wtemp/arms_xxx/r5/labels_used.json', member='k0030_r1')
lab = lb.labels()                                                 # {gid: daily Series of labels on 30 station-years}
for g, s in lab.items():
    b = bake.real_train_batch(g); y = bake.align(s, b)            # inputs over the train years + aligned target
members = bake.curve_members()                                    # paste into ratchet.json (or curve_members(k0=True))
```
Write `arms_xxx/<arm>/predict.py`, `card.md`, `ratchet.json` (section 6), then:
```bash
python3 /home/claude/wtemp/harness/evaluate.py /home/claude/wtemp/arms_xxx/<arm>    # dev gate -> <arm>/work/eval/
python3 /home/claude/wtemp/harness/register.py /home/claude/wtemp/arms_xxx/<arm>    # when the released rung is frozen
```
Arm folders live in `/home/claude/wtemp/arms_<group>/<arm>/` (or `arms_<group>/<sub>/<arm>/`); exam.py finds them.

## 3. Real data (TempData)

**Source.** USGS NWIS daily values, parameter 00010 (water temperature, degC), statistics 00003 (mean), 00001 (max),
00002 (min); waterservices.usgs.gov `/nwis/site` (series catalog) and `/nwis/dv`, fetched 27-28 Nov 2026, one paced
request per site (`data/scripts/fetch_catalog.py`, `fetch_dv.py`, resumable). Of the 671 CAMELS-US gauges, **205 list
daily water temperature**; 165 have a daily mean or min/max (40 have only stat 00011, a single instantaneous reading,
or 00008 median: not used). **145 gauges have at least one usable station-year** (a water year with >= 100 QC'd
labels) in WY1981-2023: 482,040 labelled days. Records are young: median first year 2000 (real-train), 2018 (exam).

**Inputs** come from WaterData (`/home/claude/water/data`, read-only, via the vendored byte copy of the repo's
`shared/water/waterdata`): Caravan ERA5-Land basin forcing (1951-2023-12-30; UTC days; **SRAD is NET shortwave**;
`LRAD_net` net longwave, negative = loss; `SWE_era5` is a model state), discharge `streamflow(gid, 'best')` (NWIS daily,
local standard-time days; >= 98.7 % of labelled days have discharge at every gauge except 12147500, 75 %), WaterData
contract specs and attributes. See WaterData's DATA.md gotchas (area convention, ERA5-Land precipitation bias, time
zones). Water temperature days are local standard-time days, like discharge.

**QC** (`data/scripts/build_wt.py`; rules in `qc_report.json`):
- Series choice: 56 sites have several temperature sensors. The sensor group with most days is primary; others only
  fill whole missing days (`alt`, 0.3 % of labels).
- Daily mean = published mean (00003) or, when only min/max exist, (min + max) / 2 (`src = 'mid'`, 11.8 % of labels).
  Where all three exist (110 sites) the mid-range is +0.05 degC from the mean (median bias; median |error| 0.12 degC;
  90th percentile |bias| 0.18 degC).
- Dropped: provisional `P` values (20,942 days, all after the forcing ends: none in any window); other bad qualifiers
  (Eqp, Ice, Dis, ...: none carried values); outside -1..40 degC (147 days: 142 at 02077200 look like degF, 40-65);
  mean outside min..max by > 0.25 degC (38); diurnal range > 15 degC (40, likely dewatered sensors); isolated spikes
  > 5 degC from the 7-day median (19); flat runs >= 7 identical days above 1 degC (2,412, mostly 1960s records rounded
  to whole degF; outside the windows).
- Values -1..0 degC are set to 0. `ice = tw <= 0.5 degC` flags frozen-period labels (kept as labels: water under ice
  is at 0 degC; median 1.4 % of a gauge's labels). Winter is under-sampled: 24 % of labels fall in Dec-Feb (25 % would
  be even); 16 gauges have < 10 % winter labels (sensors pulled for the winter).
- USGS estimated (`e`) temperature values are essentially absent (0.0006 %).

**Columns** of `wt/<gid>.parquet`: `tw` (the label), `tw_min`, `tw_max`, `tw_raw`, `src`, `alt`, `cd` (USGS
qualifier), `qc` ('' or the failure reason), `ice`. Use `td.dev_frame(gid)` for dev basins and LabelBudget for
real-train; everything else is the exam's.

**Lakes (optional track): not built.** The NTL-LTER (EDI) lake track was optional and is left for later.

## 4. Splits (frozen 2026-11-28, seed 20261127; `data/scripts/make_splits.py` refuses to overwrite)

| Set | Gauges | Station-years | Window | Use |
|---|---|---|---|---|
| real_train | 66 | 526 (train years) | WY1981-2015 | the label pool of the learning curves |
| dev | 10 | 122 | WY1981-2015 | gates, widen-only, simulator calibration (every arm) |
| exam (main) | 44 | 206 | WY2016-2023 | main exam: unseen basins x unseen years |
| temporal | 36 (= real-train gauges with exam-year labels) | 254 | WY2016-2023 | seen basins x unseen years |
| region | 25 (HUC2 03: 17, HUC2 10: 8) | 183 | WY1981-2023 | unseen regions, all years |
| unused | 20 | 0 | | records outside the windows or < 100 days per year |

**Stratification.**
- *Region shift*: every usable gauge in HUC2 03 (South Atlantic-Gulf, warm humid south-east) and HUC2 10 (Missouri:
  semi-arid plains + Rocky Mountain snow); a design choice made before any model ran, to be unlike the training
  backbone (HUC2 17 Pacific Northwest 20 real-train gauges, HUC2 02 Mid-Atlantic 19). No arm sees any data from these
  two regions (not even forcing). Scored on every labelled year, WY1981-2023.
- *Dev*: 10 gauges with >= 3 train-year station-years, sorted by snow class (frac_snow < 0.1 / 0.1-0.3 / >= 0.3), then
  aridity, systematic sample with a seeded start: HUC2 02:3, 05, 11, 13, 16, 17:2, 18; snow classes 4/3/3.
  Dev vs real-train KS p-values: frac_snow 1.0, aridity 0.92, area 0.81, elevation 0.13, lat 0.54, lon 0.95.
- *Main exam*: every gauge whose station-years are all in the exam years (32: new sensors since 2015) plus a
  systematic 25 % sample (seeded start) of the gauges with both train- and exam-year records (12), sorted by HUC2 then
  frac_snow. **Consequence, documented not fixed:** the exam gauges are snowier, smaller and colder than real-train
  (median frac_snow 0.30 vs 0.18, KS p 0.03; area 160 vs 417 km2, p 0.01; mean labelled temperature 9.6 vs 11.3 degC,
  p 0.01). The temporal set matches real-train (attribute KS p > 0.4; mean labelled temperature p 0.14); the region set is very different by design (warm,
  low: mean 16.0 degC).
- *Real-train*: all other gauges with train-year labels.

**Extremes exam** (`extremes.parquet`, frozen; days per basin-period):
- `hot`: labelled days at or above the basin-period's own 95 % quantile of observed temperature (top 5 % days). Chosen
  on the observation, so every model is biased low there (regression to the mean); compare arms with each other.
- `heatwave`: labelled days where the 3-day mean ERA5-Land T_max reaches the basin's 1981-2010 99 % quantile, plus the
  3 following days (chosen on forcing only: no selection bias).
- `pnw2021`: the June 2021 Pacific Northwest heat dome, 2021-06-25..07-10, HUC2 17 gauges (main 13 gauges / 208 days,
  temporal 12 / 192).
- Counts: main hot 3,731 days / 44 basins, heatwave 2,673 / 44; temporal hot 4,603 / 36, heatwave 3,456 / 35; region
  hot 3,121 / 25, heatwave 1,592 / 25; dev hot 2,207 / 10, heatwave 1,012 / 10 (for the rehearsal and dev gates).

## 5. The batch (what `predict(batch, member)` receives)

| Key | Value |
|---|---|
| `uid` | opaque id of the basin-window (cache on it; never look anything up with it) |
| `source`, `period` | `'real'`/`'sim'`; `'dev'`, `'train'`, `'main'`, `'temporal'`, `'region'`, `'sim'` |
| `protocol`, `lead` | `'ungauged'` (lead None) or `'gauged'` (lead 1, 3 or 7 days) |
| `forcing` | (T, 11) float32, `C.DYN` = P mm/d, T_mean, T_min, T_max degC, SRAD (NET) W/m2, LRAD_net W/m2, vp Pa, wind m/s, PET mm/d, pressure kPa, SWE_era5 mm; UTC days; T = n_warm + n_target + 1 |
| `q_mm`, `q_cms` | (T,) float32 observed discharge (NaN = missing; the extra last row is NaN). Handle gaps. |
| `dates`, `doy` | (T,) datetime64[D], day of year |
| `n_warm`, `n_target` | 365 warm-up rows, then the target rows `[n_warm : n_warm + n_target]` |
| `attrs` | (11,) `C.ATTR_NAMES`: area km2, elevation mean and range m, slope m/km, forest, porosity, ksat cm/h, carbonate, reservoir storage / annual flow, irrigation, urban (from the WaterSim contract spec; the same for sims) |
| `static` | (18,) `C.STATIC_NAMES`: the attributes transformed + 7 climate indices of the batch's own forcing (FlowCast's recipe) |
| `lat`, `lon` | gauge degrees |
| `classes` | from snow, arid, humid, regulated, large, or `['other']` |
| `tw_obs` | gauged only: (T,) float32 observed daily mean water temperature (NaN = missing). Target row t may use `tw_obs[: n_warm + t - lead + 1]` only. |

Target windows: whole water years from the first to the last labelled water year of the basin in the period (dev,
region) or the full exam years (main, temporal: 2,922 days). Batches can be long (region up to 15,700 days): an arm may
run its learner on chunks internally, but must return all `n_target` values.

**Simulations use the same builder:** `bake.make_batch(forcing_df, q_df, spec, start, end, source='sim', ...)` with a
StreamHeat run's forcing frame (C.DYN columns, start - 365 d .. end + 1 d), its simulated discharge and its spec
gives exactly the real batch format. A frozen simulated validation set (built once from StreamHeat, versioned with its
physics) is Phase 2's to build; score it with `evaluate.eval_pairs(arm, member, [(batch, y_sim), ...])`.

## 6. The arm contract

```
arms_<group>/<arm>/
  predict.py        predict(batch, member) -> {'mean', 'q05', 'q25', 'q50', 'q75', 'q95'}: (n_target,) degC each
                    optional predict_many(batches, member) -> list of outputs
  card.md           what it is, approach / dial stop, inputs, physics, learner, training, members, compute, limits
  ratchet.json      metadata, members, rungs (schema below)
  labels_used.json  written by tempdata.LabelBudget while training (real-label arms only; part of the artefact)
  <weights, code>   everything predict.py reads must be in this folder or in "extra_files" (e.g. ../common,
                    ../../streamheat for a physics arm)
  work/             NOT part of the artefact (training outputs, checkpoints, eval/)
```
- Load files relative to `__file__`; cache at module level. Predictions use only the batch: reading data files or
  labels at predict time is refused by register.py. numpy-only inference if feasible (else `"numpy_only": false` +
  reason). Deterministic. Outputs finite, length n_target (crossed quantiles are sorted and counted).
- **Members.** A real-label arm has one member per curve subset (`bake.curve_members()`, 15 members, ids `k0010_r0`
  ... `kall`); each member is trained from scratch on its subset with learner seed = repeat index. A zero-label arm
  has `[{"id": "k0", "k": 0, "subset": "none", "rep": 0}]`. `"headline"` names the member shown on the boards
  (normally `kall` or `k0`).

**`ratchet.json`** (required keys checked by `armlib.validate_meta`):
```json
{
 "arm_id": "r5_blackbox", "label": "LSTM on real labels only", "approach": "R5",
 "family": "lstm", "family_label": "LSTM (shared learner)", "group": "real",
 "protocols": ["ungauged"], "numpy_only": true, "numpy_only_reason": "",
 "compute": {"train_cpu_hours": 3.1, "notes": "15 members x 3 rungs, one thread"},
 "feature_engineering": "batch forcing + log discharge + static vector; nothing else",
 "real_labels": {"dev_use": ["gate", "widen"], "notes": "real-train via LabelBudget, all 15 subsets"},
 "members": [{"id": "k0010_r0", "k": 10, "subset": "k0010_r0", "rep": 0}, "... 15 in all ..."],
 "headline": "kall",
 "extra_files": ["../common"],
 "margin": 0.01,
 "rule": "keep a rung if dev median RMSE (kall) drops by > 0.05 degC and sim val skill does not fall",
 "rungs": [{"id": "r0", "change": "base", "decision": "base", "why": "first rung", "dev_rmse": 1.9},
           {"id": "r1", "change": "hidden 64 -> 128", "decision": "released", "why": "-0.08 degC dev", "dev_rmse": 1.82}],
 "released": "r1"
}
```
`approach` is one of P0, S1, S2, S3, G1, R1, R2, R3, R4, R5, A1, baseline, other (dial stops in `armlib.APPROACHES`).
`real_labels.dev_use` is a subset of gate, widen, sim_calibration, none. Decisions: base, kept, rejected, released
(exactly one released); log rejected rungs too. Wrapper arms (e.g. a conformal layer): `armlib.load_predict(<dir>)`
and list the wrapped folder in `extra_files`.

## 7. Real-label accounting and the learning-curve protocol

- **Unit:** a station-year = (gauge, water year) with >= 100 QC'd labels, real-train gauges, WY1981-2015. Pool:
  526 station-years at 66 gauges (`splits.json['station_years']['real_train']`).
- **k grid:** 0, 10, 30, 100, 300, 526 (all). **Repeats:** k = 10: 5, k = 30: 4, k = 100: 3, k = 300: 2, all: 1
  (15 subsets). The k = 0 point of the curve is each approach's zero-label arm (P0/S1/S2/S3/G1) or the arm's own k = 0
  variant if it has one (declare it as an extra member with subset "none").
- **Seeded and nested:** repeat r uses permutation `default_rng([20261127, r])` of the pool (sorted by gauge, wy);
  subset k_r = its first k station-years, so `k0010_r1` is inside `k0030_r1` inside `k0100_r1` inside `k0300_r1`.
  Subsets are uniform over station-years (HUC2 17, the Pacific Northwest, holds 47 % of the pool, so small subsets often come
  from a few regions: that spread is part of what the repeats measure).
- **How to train a member:** `LabelBudget(member_subset, ledger=<arm>/labels_used.json, member=<member id>)`, then
  `labels()`. Inputs of every real-train basin in the train years are free (`bake.real_train_batch`), so a member may
  run its learner over full windows and mask the loss to the labelled days. Use the same training budget per member
  as fixed in PREREG.md (e.g. a fixed number of gradient steps, not epochs, so small k is not under-trained).
- **What register.py checks:** every member's ledger entry exists, has the declared subset and k, exactly the subset's
  station-years, the splits hash in force, and a labels hash equal to the labels recomputed now; no undeclared
  members; k = 0 members hold no labels; a real-label arm lists all 15 subsets (no cherry-picking).
- **On the exam:** every member is scored on every board; `exam_<id>.json['curves']['<period>/<arm>']` gives per k the
  mean and sd over repeats of the median RMSE (and hot-day RMSE). The headline chart is skill vs k for every approach.

## 8. The dev gate: `evaluate.py`

```bash
python3 harness/evaluate.py <arm_dir> [--members all|headline|id,id] [--protocols ungauged,gauged] [--tag r1] [--save-preds]
```
10 dev basins, their labelled train years (365-day warm-up), every member: per basin RMSE, MAE, bias, NSE, KGE,
CRPS, coverage, plus the dev extremes subsets (`hot`, `heatwave`); medians, the dev learning curve, paired bootstrap
of the headline member against every dev reference. Output `<arm>/work/eval/<tag>_summary.json`, `<tag>_dev.parquet`,
`<tag>_preds.npz` (with --save-preds; for widen-only fitting). Ten basins is a small gate: differences under about
0.1 degC in median RMSE are noise (look at the bootstrap interval). Suggested rule: keep a rung if the headline dev
median RMSE improves by > 0.05 degC and the frozen sim val skill does not fall by more than the margin.

**Numbers to beat on dev** (10 basins, train years; medians over basins; `results/dev/` and
`results/rehearsal_20261128T*.json`):

| Row | Protocol / labels | RMSE degC | pooled RMSE | NSE | KGE | bias | CRPS | cov90 | hot RMSE (bias) | heatwave RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| climatology (arm, kall) | ungauged, real-train pooled | 4.14 | 3.99 | 0.63 | 0.63 | -0.16 | 1.97 | 0.98 | 5.64 (-5.54) | 5.41 |
| logistic, Mohseni 1998 (arm, kall) | ungauged, real-train pooled | **2.71** | 2.80 | 0.86 | 0.77 | -1.45 | 1.32 | 0.84 | 3.41 (-1.91) | 2.59 |
| air2stream pooled (a2s_pooled) | ungauged, real-train pooled | **2.51** | 2.64 | 0.87 | 0.79 | -1.41 | 1.23 | 0.87 | 4.25 (-2.72) | 2.59 |
| own day-of-year mean (2-fold years) | own basin labels | 1.90 | 1.99 | 0.91 | 0.93 | -0.01 | 0.92 | 0.85 | 2.72 (-2.40) | 2.82 |
| own logistic (2-fold years) | own basin labels | 1.55 | 1.62 | 0.94 | 0.95 | +0.05 | 0.74 | 0.88 | 1.85 (-1.43) | 1.71 |
| own air2stream (2-fold years) | own basin labels | **1.14** | 1.20 | 0.96 | 0.97 | -0.01 | 0.54 | 0.87 | 1.26 (-0.51) | 1.05 |
| persistence lead 1 / 3 / 7 | gauged | 0.73 / 1.50 / 2.03 | 0.91 / 1.77 / 2.32 | 0.98 / 0.93 / 0.87 | | 0.00 | | point | 0.68 / 1.40 / 2.21 | 0.79 / 1.44 / 2.21 |

Dev learning curves (median RMSE, mean over repeats, k = 10 / 30 / 100 / 300 / 526): climatology 3.93 / 3.97 / 3.90 /
3.98 / 4.14; logistic 2.63 / 2.70 / 2.76 / 2.69 / 2.71. Both are flat: a 4-parameter pooled model saturates by
10 station-years, and a pooled model cannot learn basin differences however many labels it gets. Fitted pooled
logistic (kall): w = 5 days, mu 0, alpha 40 (at its bound: the top of the S-curve is not identified), gamma 0.106,
beta 21.0 degC. The pooled models are ~1.4 degC too cold on the dev basins (dev basins run warmer than the pool at the
same air temperature). Own-basin rows on dev are a 2-fold split over odd/even water years (information only); on the
exam they appear on the temporal board, fitted on each real-train basin's own train years.

## 9. Registration, pre-registration and the exam

**Register** when the released rung is frozen: `python3 harness/register.py arms_xxx/<arm>`. Steps: validate
ratchet.json/card.md/predict signature; hash the artefact; audit the label ledger; smoke run (3 dev basins headline,
1 basin every other member, per protocol and lead; a 60-day discharge-gap batch); audit files read at predict time;
gauged causality (tw_obs after row r0 replaced by noise: earlier predictions must not change); determinism; write
`registry/<arm_id>.json` with an exam CPU estimate. After registration do not touch the arm folder (except work/);
a changed arm needs `--replace` (logged). `--verify <arm_id>` and `--list` show the state.

**Pre-register** (Phase 2 fills PREREG.md: arms table, physics-anchored list, the shared learner and budget; Phase 3
freezes it): `python3 harness/exam.py --freeze-prereg` (refuses placeholders "TO BE FILLED", refuses a second freeze).

**The exam** (Phase 3, the coordinator, once):
```bash
python3 harness/exam.py --check        # preflight, reads no exam data
python3 harness/exam.py --run          # the exam; resumable with --resume after a crash or restart
```
Each arm runs in its own process; exam data passes only through the guard (lock `results/EXAM_RUNNING.json` + run
id), closed whenever arm code runs. Every basin with >= 100 labels in a period is scored: main 44 x WY2016-2023,
temporal 36 x WY2016-2023, region 25 x WY1981-2023, every member, ungauged; gauged arms also on main at leads 1, 3, 7.
References computed by the exam: a2s_pooled (all periods), clim_own / logistic_own / a2s_own (temporal: fitted on each
basin's own train years), persistence (main, gauged). Outputs: `results/exam_<id>.json` (boards, extremes boards,
curves, paired bootstrap vs logistic, climatology, a2s_pooled, a2s_own on temporal, persistence on gauged; compute and
hashes), `results/exam_<id>/scores.parquet`, `results/exam_<id>/series/<row>.npz` (headline daily mean, q05, q95 for
every basin-period: the station explorer), `results/EXAM_DONE.json`. `exam.py --rehearsal` runs the identical pipeline
on dev (done: `results/rehearsal_*.json`). Estimated exam time: references ~2 min; each arm per registry estimate.

## 10. Metrics (score.py)

Per basin-period on labelled days: RMSE, MAE, bias (pred - obs), NSE, KGE (r, alpha, beta), 50 % and 90 % coverage
(25-75 %, 5-95 % bands), CRPS (5-quantile approximation, 2 x mean pinball loss, degC; = MAE for a point forecast),
mean 90 % width, n_days. Extremes subsets: RMSE, MAE, bias, CRPS, coverage on the subset's days (>= 5 days to score).
Boards: medians over basins + pooled RMSE over basin-days + share of basins with NSE < 0 + per-class medians (snow,
arid, humid, regulated, large). Comparisons: paired bootstrap over basins of the difference in medians (10,000
resamples, `default_rng(20261127)`); win / loss only when the 95 % interval excludes 0.

## 11. Machine rules

2 cores, ~6.3 GB RAM shared. One thread (`source env.sh`; `torch.set_num_threads(1)`), `nice -n 5`, `setsid nohup`,
resumable checkpoints, <= 1.2 GB per process, own NUMBA_CACHE_DIR. Never `pkill -f`; kill only your PIDs. Do not
write in `harness/`, `data/` or `tempdata/` (evaluate.py writes into your arm's work/, register.py into registry/).
Read-only: `/home/claude/mlr-repo`, `/home/claude/water`, `/home/claude/bakeoff`. Do not write to the claude.ai
project. Keep a STATUS.md in your group folder.

## 12. Checks done in Phase 1

| Check | Result | File |
|---|---|---|
| Vendored WaterData = repo `shared/water/waterdata` | 6 files byte-identical | `tempdata/vendor/VENDOR.json` |
| splits.json hash checked on load; curves/extremes/wt hashes inside it | edited copy refused | tests |
| Guard tests (data guard, once-only, prereg freeze, unregistered/changed/added-file arms, file + data + label audits at predict time, ledger audit x 6, gauged causality) | **51 / 51 pass** | `results/test_guard.json` |
| Reference arms registered (ledger audit, smoke, determinism) | climatology, logistic | `registry/` |
| Exam pipeline rehearsal on dev | all boards, extremes, curves, bootstrap, series | `results/rehearsal_*.json` |
| evaluate.py == rehearsal on dev | identical medians (4.14, 2.71) | |

## 13. Data credits

- USGS NWIS daily values (water temperature 00010, discharge 00060), US public domain; waterservices.usgs.gov.
- CAMELS (Newman et al. 2015, HESS 19, 209; Addor et al. 2017, HESS 21, 5293), CC BY 4.0; Caravan v1.6 (Kratzert et
  al. 2023, Sci. Data 10, 61), CC BY 4.0; ERA5-Land (Munoz-Sabater et al. 2021, ESSD 13, 4349), Copernicus licence;
  HydroATLAS (Linke et al. 2019, Sci. Data 6, 283), CC BY 4.0; all via WaterData.
- Methods: Mohseni, Stefan & Erickson (1998), WRR 34, 2685 (logistic); Toffolon & Piccolroaz (2015), ERL 10, 114011
  (air2stream).
