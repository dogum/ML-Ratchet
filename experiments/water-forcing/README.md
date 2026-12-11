# Water forcing: experiment files

Backlog item `water-forcing`. Question: how much of each water model's exam gap is the method, and how much is the
ERA5-Land forcing? Plan: re-score the main-exam rows of FlowCast and BasinDetective, models and baselines, with CAMELS
basin-mean Daymet and NLDAS in place of ERA5-Land. Evaluation only; weights, verdicts, ratchets and splits do not change.

Status (11 Dec 2026): **prepared, not scored.** `PREREG.md` is a DRAFT for the owner, with open decisions at the top.
No exam row has been scored under a new forcing. Nothing here has read an exam basin or an exam window.

| Path | What it is |
|---|---|
| `PREREG.md` | the draft pre-registration: arms, rows and entry points, classes, stop rules, dev numbers |
| `dev_check.py` | dev basins and non-exam years only: Daymet and NLDAS against ERA5-Land, runoff ratio, drift, PET method, model input pipelines (about 10 s) |
| `dev_gr4j.py` | dev basins and non-exam years only: GR4J+snow calibrated on WY2001-08 and run on WY1982-88 under each arm (about 13 min) |
| `check_default_identical.py` | the default `watersim.realdata` path against a `git archive` of a reference commit (byte hashes) |
| `results/` | `dev_check.json`, `dev_check_basins.csv`, `dev_gr4j.json`, `dev_gr4j_basins.csv`, `default_identity.json` (no time series) |

Code outside this folder:
- `shared/water/data/scripts/fetch_camels_forcing.py`: range-reads the two basin-mean forcing folders from the CAMELS
  v1.2 zip on Zenodo (record 15529996) into `data/raw/camels_forcing/`, with sizes and sha256 in `MANIFEST.json`.
  Also `python -I shared/water/data/build.py --only camels_forcing` (optional stage; not in the default order).
- `shared/water/watersim/watersim/camels_forcing.py`: the forcing switch (Daymet or NLDAS in the WaterData columns,
  PET by Caravan's own FAO-56 Penman-Monteith). `watersim.realdata.nonexam_forcing` and `random_forcing` take
  `forcing='daymet'|'nldas'`; the default stays `'era5land'`.
- `tests/test_water_forcing.py`: synthetic tests of the switch; the real-file test skips when the data are absent.

Run (data root in `$ML_RATCHET_WATER`, default `shared/water`):

```bash
python -I shared/water/data/build.py --only caravan          # ERA5-Land forcing and flow (about 25 GB stream)
python -I shared/water/data/scripts/build_attributes.py
python -I shared/water/data/build.py --only camels_forcing   # 290 MB read, 1,352 files, about 1.5 min
python -I experiments/water-forcing/dev_check.py
python -I experiments/water-forcing/dev_gr4j.py
python -I experiments/water-forcing/check_default_identical.py
```
