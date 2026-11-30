# StreamHeat as a shared platform piece (candidate)

StreamHeat is the stream heat-budget simulator built for the Water Temperature Dial (28 Nov 2026). It is proposed
here as `shared/water/streamheat/`, next to WaterSim, because it is coupled to WaterSim's hydrology and any later
water-temperature model in the collection would need it. See `README.md` for the physics, citations and limits, and
`STATUS.md` for how it was built and checked.

## What is here
| path | what |
|---|---|
| `streamheat/` | the package: `simulate(spec, forcing, start, end, params=None, rng=None)`, batch mode, generator, calibration |
| `checks/` | the verification: analytic equilibrium temperature, energy ledger closure, limiting cases (spring, snowmelt, shallow sunny stream), a reference comparison, the reach model, speed, generator, dev replay (`*.json` are the recorded results; `run_all.sh` re-runs them in about 2 minutes) |
| `tools/` | the dev replay and regional study scripts |
| `vendor/VENDOR.json` | the WaterSim / WaterData files StreamHeat was built and examined against, with sha256 |

## Changes against the experiment's copy
Three files differ from `/home/claude/wtemp/` (the copy that ran the exam):
1. `streamheat/_ws.py` imports WaterSim from `shared/water/watersim/` and WaterData from `shared/water/` when they
   exist, and falls back to `../vendor/` otherwise. The vendored copy itself is not included.
2. `checks/run_all.sh` uses relative paths.
3. `checks/_common.py` finds the package one level up (checks/ now sits inside the StreamHeat folder).

On import into the repository (29 Nov 2026) the remaining machine paths were made repository-relative:
`streamheat/rules.py` and `streamheat/wtemp_rules.py` read the Dial's frozen splits from
`experiments/dial-wtemp/code/` (override with `WTEMP_SPLITS` / `WTEMP_ROOT`), `tools/dev_*.py` write to this folder's
`checks/`, `_ws.py` defaults the data root to `shared/water`, `env.sh` resolves from its own folder, and
`checks/run_all.sh` honours `PYTHON`. All seven checks re-run here pass (differences at float precision).

## Pin check against this repository (HEAD at staging time)
31 of 31 pinned WaterSim / WaterData files are byte-identical in `shared/water/`.
All match: StreamHeat runs on the repository WaterSim exactly as in the exam.

## Before merging
- Run `checks/run_all.sh` from this folder with `ML_RATCHET_WATER` pointing at the WaterData root. Every JSON should
  say pass.
- Numba caches go to `streamheat/.numba` (set `NUMBA_CACHE_DIR` to move them).
- It is a candidate: nothing in the collection's models depends on it yet.
