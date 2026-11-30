# arms_shared: the ONE shared physics function (agent Z): STATUS

**READY (2026-11-28 04:20 EST). FROZEN: do not edit.**

| file | sha256 |
|---|---|
| physics.py | a1beb9c74a22dfd90fab1a5d25061756f695494229e87e08c652c4d89b9dbd5e |
| ../arms_common/physics_shared.py (the implementation it re-exports; frozen 01:50, already used by Rb and G) | 1ab44b7a71301f9e648005a489db2481983c5f6488535ccd2e4a781f55b2f38a |

## API
```python
import sys; sys.path.insert(0, '/home/claude/wtemp/arms_shared')
import physics as PH
spec = PH.spec_from_batch(batch)                      # StreamHeat/WaterSim spec from attrs, lat/lon, forcing climate
ph = PH.run_physics(batch, params=None)               # {'tw_phys','te','tin','logbeta'}: (T,) daily on EVERY row
ph = PH.run_physics(batch, rows='target')             # sliced to the n_target target rows
X = PH.channels_array(batch, ['tw_phys','te','tin','logbeta'])   # (T, k) for extras_fn / aux_fn
```

- **Parameter set: StreamHeat DEFAULTS** (`constants.THERMAL_PARAMS`) when `params=None` (uncalibrated; that is P0).
  `params=sh.dev_defaults()` (joint fit on the 10 dev basins) is available to every arm equally; declare it in the card.
- **One implementation:** physics.py only re-exports `arms_common/physics_shared.py`, so arms that already import
  physics_shared (R1/R2/R3 via Rb, A1 via G, P0) run byte-identical physics; their caches keyed by sha 1ab44b7a... stay valid.
- Observed discharge where finite, WaterSim Q in gaps and on the extra last row; HBV + degree-day snow + gamma UH;
  cyclic first-year warm-up; deterministic; in-memory cache; no data-file reads.
- **extra_files** (depth for `arms_<group>/<arm>/`): `../../arms_shared/physics.py`, `../../arms_common/physics_shared.py`,
  `../../streamheat/streamheat`, `../../streamheat/vendor`, `../../streamheat/vendor/watersim/__pycache__/watersim_src.sha1`.
  In predict.py make numba compile in memory BEFORE importing it (`arms_zero/p0_physics/predict.py::_numba_memory_only`),
  or register.py flags numba cache-file reads.

## Test (`arms_zero/scripts/test_arms_shared.py` -> `arms_zero/work/arms_shared_test/test.json`)
- 10 dev batches: run_physics == physics_shared.physics_channels on all 4 channels, **byte-identical (10/10)**; finite on
  every row; target slice == p0_mean. 3 std-bank batches: finite.
- Dev median RMSE (10 basins, train years): **defaults 2.209 °C** (Phase 2a P0 reference 2.20); dev_defaults 1.850 °C
  (in-sample basins). 3.1 CPU-s for all of it (numba cache warm).
