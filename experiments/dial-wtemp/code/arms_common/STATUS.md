# arms_common (Phase 2a: shared learner + banks): STATUS

**READY (2026-11-28 01:50).** Phase 2b arm agents: read `ARMS_GUIDE.md`. Nothing is running. Nothing was registered,
and the exam was not touched.

## Frozen (do not edit; learner arms hash learner.py through extra_files)
| file | sha256 |
|---|---|
| learner.py | 305884b9d22de2c75358f1faf74c8f0448db7fe2d6b49e9e3f38b6c7a52762a6 |
| norm.json | ff1844652ebf79a70464d6dc422b71a1ee345221c65c3639b1fbdd83f9f3bb67 |
| banks.py | 6372985925eb458bcffb46279c1764cd40ae291b7f25ce9b4fb0fd1553325612 |
| evaluate_dev.py | b4ef9512c68d7feb3610ba34fbb06a59aa951e5263e066096fa02d3af128e4ce |
| templates/predict_learner.py | 74a2dedaafecc13edae1f503956d0f5d017177fc32a3d02c9e23fc1a71372479 |
| pretrained/s1_r0_seed0.pt | 01121c70f559e4ac95b22e90cf7bcd896e0c7e96fd7fb5a0827127f9ad0eb904 |
| pretrained/s1_r0_seed0.npz | 40a38407852d0e2017c84777c23b3cf58cd7a2fa3511d258dd109a1ced4fd2d6 |

Bank file hashes are in `MANIFEST.json`. The bank files are read-only; check them with `banks.verify(name)`.

## Done
- **learner.py:** one LSTM layer, 64 units, a quantile head, 4,000 steps × 32 windows, seed = repeat. Hooks: extras,
  residual target, init_from, freeze, extra_loss, mixed sources. Training in torch, prediction in numpy. All tests
  pass (`work/tests/test_learner.json`). numpy vs torch: 1e-14 °C (float64), 1e-5 °C (float32).
- **Banks** (seed 20261128):
  - std: 6,000 sims;
  - wide: 6,000 sims, same seeds, thermal prior × 2, `X.npy` byte-identical to std (hard-linked);
  - FROZEN val: 600 sims.
  All are 4 years on real free-forcing ERA5-Land windows; 589 MB on disk in total.
- **norm.json:** frozen input standardisation, from the std bank.
- **Sanity check:** S1 base recipe, seed 0, 0.12 CPU-h.
  - sim val: skill 0.935, median RMSE 1.80 °C, cov90 0.94;
  - dev gate: median RMSE 1.49 °C, NSE 0.95, bias +0.19, hot RMSE 1.61.
  - References on dev: P0 2.20, a2s_pooled 2.51, logistic 2.71, climatology 4.14.
  - Seed 1: sim val 0.934, dev 1.44 °C.
- **Wrapper:** `evaluate_dev.py`, because harness `evaluate.py` crashes in `paired_vs_refs` on the persistence row
  (3 leads → 30 rows vs 10). It was reported, not edited.
- **PREREG.md:** sections 3 (arms table, planned ids) and 6 (shared learner, budget, banks, rung rule) filled. NOT
  frozen.
- `ARMS_GUIDE.md` written.

## If the container restarted
Everything is on disk. The scripts are resumable, but nothing needs re-running. Re-check with
`python3 -c "import banks; [banks.verify(n) for n in ('std','wide','val')]"` (after `source env.sh`).

## physics_shared READY (2026-11-28 01:51, agent Z) — FROZEN
`arms_common/physics_shared.py` sha256 `1ab44b7a71301f9e648005a489db2481983c5f6488535ccd2e4a781f55b2f38a` (read-only). The ONE StreamHeat physics channel for P0/R1/R2/R3/A1:
- `spec_from_batch(b)`: contract spec from `attrs`, `lat`/`lon` and the batch forcing's climate only (no data reads).
- `physics_channels(b, params=None)` -> {tw_phys, te, tin, logbeta} (T,) over EVERY batch row (warm-up included;
  cyclic first-year warm-up, as in build_banks.py); observed q_cms where finite, WaterSim Q elsewhere; HBV + degree-day
  + UH; StreamHeat default thermal params unless `params`. In-memory cache per batch content. ~0.03-0.08 s per batch.
- `channels_array(b, names, params)` -> (T, k) for extras_fn/aux_fn; `p0_mean(b)` -> target rows.
- Check on dev (10 basins, train years): P0 median RMSE **2.209 degC** vs 2.204 with the WaterData spec on the same
  window vs the Phase 2a reference 2.20. Deterministic (0.0 diff after cache clear). Works on bank batches.
- extra_files for an arm that imports it: `../../arms_common/physics_shared.py`, `../../streamheat/streamheat`,
  `../../streamheat/vendor` (adjust depth). Check register.py's predict-time file audit for numba cache reads (Z tests
  this on P0 and will note the result here).
- **register.py audit vs numba (tested by Z on P0, `register.check_arm` dry run):** importing StreamHeat at
  predict time makes numba read its on-disk caches (`harness/.numba/...` or whatever NUMBA_CACHE_DIR is) and WaterSim
  read `streamheat/vendor/watersim/__pycache__/watersim_src.sha1`. Both are flagged as "files used at predict time but
  not in the hashed artefact" -> NOT REGISTERED. Workaround that passes (P0 uses it; see
  `arms_zero/p0_physics/predict.py::_numba_memory_only`): in predict.py, BEFORE importing physics_shared/streamheat,
  wrap `numba.njit` so `cache=False` (kernels compile in memory once per process, ~5-8 s CPU; no cache files read),
  and add `"../../streamheat/vendor/watersim/__pycache__/watersim_src.sha1"` to extra_files (explicit file paths are
  hashed even under __pycache__). Reported to the coordinator as a harness issue; harness not edited.
