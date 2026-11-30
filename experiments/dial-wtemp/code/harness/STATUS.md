# Water Temperature Dial, agent B (TempData + referee): STATUS

**Phase 1 B: DONE (2026-11-28 00:35 UTC).** Phase 2 arm agents can start: read `HARNESS.md`.
The exam has NOT been run. `exam.py --check` currently refuses only because PREREG.md is not frozen (by design:
Phase 2 fills it, Phase 3 freezes it with `exam.py --freeze-prereg`, then `exam.py --run`, once).

## READY for agent A (StreamHeat)

**Splits: READY (frozen 2026-11-28, seed 20261127).** `/home/claude/wtemp/data/proc/splits.json`
(sha256 in `data/proc/SPLITS_SHA256`; `tempdata.splits()` checks it). Never edit it.
- 145 usable CAMELS-US temperature gauges: real_train 66 (526 station-years, WY1981-2015), dev 10 (122),
  exam 44, region 25 (HUC2 03 + 10), temporal 36 (= real-train gauges with exam-year labels), unused 20.
- Train years WY1981-2015 (1980-10-01..2015-09-30). Exam years WY2016-2023.

**Dev-basin data: READY.** `/home/claude/wtemp/data/proc/dev/<gid>.parquet` (10 files + `INDEX.csv`):
daily, from 365 days before the first label to 2015-09-30. Columns: forcing `P, T_mean, T_min, T_max, SRAD (NET
shortwave W/m2), LRAD_net, vp (Pa), wind, PET, pressure (kPa), SWE_era5` (ERA5-Land, UTC days), `Q_mm, Q_cms,
q_flag` (USGS discharge, local standard-time days), `tw, tw_min, tw_max` (QC'd water temperature degC, local days),
`ice` (tw <= 0.5), `wt_src` (mean = published daily mean; mid = (min+max)/2).
Or: `sys.path.insert(0, '/home/claude/wtemp'); import tempdata as td; td.dev_frame(gid)`, `td.spec(gid)`.
To build StreamHeat batches in the arm format: `bake.make_batch(forcing_df, q_df, spec, start, end, source='sim')`.

**Rules A must follow (from splits.json):**
- Simulator calibration on DEV basins only (train years). Never read exam/region basins or dates after 2015-09-30.
- Generator forcing: `splits.json['free_forcing']['basins']` (CAMELS-US minus temperature exam/region gauges minus
  every HUC2 03 and 10 basin), dates <= 2015-09-30 (WaterData: `td.wd.forcing(gid, start, end)`).
- Real-train temperature labels are NOT for the simulator (they are the learning-curve budget).

## Done
- NWIS catalog (671 CAMELS gauges): 205 list daily water temperature; all 205 fetched (paced, resumable); 165 with
  mean or min/max; 145 usable (482,040 labelled days WY1981-2023).
- QC (`data/scripts/build_wt.py`), splits + curves + extremes (`make_splits.py`, frozen), dev bundle, tempdata
  package (guarded readers, LabelBudget ledger).
- Harness: config, features, bake, score, refs (+ refs_fit: a2s_pooled fitted), armlib, evaluate, register, exam,
  env.sh, PREREG.md template, HARNESS.md.
- Reference arms registered with the full 15-member learning curve: `arms_ref/climatology`, `arms_ref/logistic`.
- Dev baselines (`results/dev/`): climatology 4.14 degC, logistic 2.71, a2s_pooled 2.51, own-basin (2-fold) clim
  1.90 / logistic 1.55 / a2s 1.14, persistence 0.73 / 1.50 / 2.03 (leads 1 / 3 / 7). Median RMSE over 10 dev basins.
- Rehearsal `results/rehearsal_20261128T003118.json` (all boards); guard tests 51/51 (`results/test_guard.json`).

## Not done / open
- Optional lake track (NTL-LTER on EDI): not built.
- A frozen simulated validation set: needs StreamHeat (agent A); Phase 2 builds it, scores with `evaluate.eval_pairs`.
- PREREG.md: "TO BE FILLED" parts (arm table, shared learner and budget, sign-off) for Phase 2 / 3.

## If the container restarted
- Nothing is running. Everything is on disk. Disk used by B: data 51 MB, harness 3 MB.
- If harness .py files change after an arm registered, `exam.py --check` notes it; re-register to record the hash.
