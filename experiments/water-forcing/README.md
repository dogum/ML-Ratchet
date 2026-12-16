# Water forcing: experiment files

Backlog item `water-forcing`. Question: how much of each water model's exam gap is the method, and how much is the
ERA5-Land forcing? The main-exam rows of FlowCast and BasinDetective, models and baselines, re-scored with CAMELS
basin-mean Daymet and NLDAS in place of ERA5-Land. Evaluation only; weights, verdicts, ratchets and splits do not change.

Status (13 Dec 2026): done. Plan and code frozen 12 Dec 2026; arm E reproduced the shipped numbers (stop rule 2
ruled met by the owner on 13 Dec 2026, see `results/E_check.json`); the eight forcing runs and the analysis ran once
on 13 Dec 2026. Result: Daymet or NLDAS weather lifts FlowCast's median NSE from 0.341 to 0.440 or 0.480, but the
recalibrated GR4J-based baselines gain about twice as much, so the gap to them widens (method); the nowcast gap to
NWM closes (forcing). BasinDetective barely moves (mostly method). Full table: `RESULTS.md`; write-up:
`docs/experiments/water-forcing.md`.

| Path | What it is |
|---|---|
| `PREREG.md` | the pre-registration, frozen 12 Dec 2026 (sha256 in `results/PREREG_FROZEN.json`) |
| `run_arm.py` | the exam runner: one tag (arm and baseline mode) through every shipped entry point, `check-e` for stop rule 2, `--dev` for the runner check |
| `analysis.py` | section 7 of the prereg: the paired bootstrap of E against each tag, the classes, the headline; writes `RESULTS.md` |
| `RESULTS.md` | every row, arm and baseline mode: G_E, G_X, Δ, s, own change, intervals, class (generated) |
| `fetch_nwm_main.py` | builds the NWM v3.0 stage for the main exam window only (October 1989 to October 1999), with the shipped `fetch_nwm.py` and `build_nwm.py` |
| `dev_check.py`, `dev_gr4j.py` | dev basins and non-exam years only: the forcing products against ERA5-Land; GR4J+snow calibrated under each (prereg section 11) |
| `check_default_identical.py` | the default `watersim.realdata` path against a `git archive` of a reference commit (byte hashes) |
| `results/PREREG_FROZEN.json` | sha256 of `PREREG.md` at the freeze, the owner's approval note, and the sha256 of every runner file (frozen before any exam row) |
| `results/RUNLOG.md` | every start, finish and crash of the runner and the analysis, with commit and hashes |
| `results/dev_runner_check.json` | the runner check: all nine tags and the analysis on dev basins with exam-window values replaced |
| `results/E_check.json` | stop rule 2: arm E against the shipped numbers |
| `results/<tag>/` | per tag (E, and D-PT, N-PT, D-all, D-lvl, each `-refit` and `-frozen`): per-basin scores (no time series), the baseline and model summaries, GR4J parameters, coverage, `manifest.json` |
| `results/analysis.json`, `results/pairs.csv` | every pair's numbers |
| `results/dev_*.json`, `*.csv`, `default_identity.json` | the preparation's dev numbers (11 Dec) |

Code outside this folder:
- `shared/water/data/scripts/fetch_camels_forcing.py`: range-reads the two basin-mean forcing folders from the CAMELS
  v1.2 zip on Zenodo (record 15529996) into `data/raw/camels_forcing/`, with sizes and sha256 in `MANIFEST.json`.
  Also `python -I shared/water/data/build.py --only camels_forcing` (optional stage; not in the default order).
- `shared/water/watersim/watersim/camels_forcing.py`: the forcing switch (Daymet or NLDAS in the WaterData columns,
  PET by Caravan's own FAO-56 Penman-Monteith). `watersim.realdata.nonexam_forcing` and `random_forcing` take
  `forcing='daymet'|'nldas'`; the default stays `'era5land'`.
- `tests/test_water_forcing.py` (the switch) and `tests/test_water_forcing_runner.py` (runner and analysis, synthetic;
  one test reads a dev basin and skips without the data).

Run (data root in `$ML_RATCHET_WATER`, default `shared/water`; outputs of the runs under `work/water-forcing/`, git-ignored):

```bash
python -I shared/water/data/build.py --only caravan          # ERA5-Land forcing and flow (about 25 GB stream)
python -I shared/water/data/scripts/build_attributes.py
python -I shared/water/data/build.py --only camels_forcing   # 290 MB read, 1,352 files, about 1.5 min
python experiments/water-forcing/fetch_nwm_main.py           # NWM main window: 121 months, about 17 min
python experiments/water-forcing/run_arm.py run --tag E --shards 4      # about 1 h on 4 cores
python experiments/water-forcing/run_arm.py check-e                    # stop rule 2
python experiments/water-forcing/run_arm.py run --tag D-PT-refit --shards 4   # and N-PT, D-all, D-lvl; about 1 h each
python experiments/water-forcing/run_arm.py run --tag D-PT-frozen             # after E and D-PT-refit; about 15 min
python experiments/water-forcing/analysis.py                            # about 10 min on 4 cores
```

`run_arm.py` refuses an exam run if `PREREG.md` or a runner file differs from its frozen sha256, if the tag's
`results/<tag>/` exists, or (forcing tags) before `results/E_check.json` passes. `--dev` runs the same stages on the 52
dev basins with every exam-window value replaced (see the docstring); its output goes to `work/water-forcing-dev/`.
