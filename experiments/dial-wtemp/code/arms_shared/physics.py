"""THE shared StreamHeat physics for every physics arm of the Water Temperature Dial (P0, R1, R2, R3, A1, ...).
Written by agent Z (Phase 2b). FROZEN once arms_shared/STATUS.md says READY: do not edit (arms hash it).

    import sys; sys.path.insert(0, '/home/claude/wtemp/arms_shared')
    import physics as PH
    spec = PH.spec_from_batch(batch)                 # WaterSim/StreamHeat contract spec from the batch ONLY
    ph = PH.run_physics(batch)                       # {'tw_phys','te','tin','logbeta'}: (T,) daily, every batch row
    ph = PH.run_physics(batch, rows='target')        # the same, sliced to the n_target target rows
    ph = PH.run_physics(batch, params=sh.dev_defaults())   # any override (dev-calibrated set, R1 calibrations, A1)

One implementation, not two. This module is a thin front end on `arms_common/physics_shared.py` (sha256
1ab44b7a71301f9e648005a489db2481983c5f6488535ccd2e4a781f55b2f38a, frozen 2026-11-28 01:50). R1/R2/R3 (agent Rb), A1
(agent G) and P0 (agent Z) already run that file and key their caches by its sha, so this front end only re-exports
it, and both routes give byte-identical channels (checked on the 10 dev basins; arms_shared/STATUS.md).

Parameter set: params=None means the StreamHeat DEFAULT thermal parameters (constants.THERMAL_PARAMS), i.e.
uncalibrated physics (P0 by definition). `streamheat.dev_defaults()` (one set jointly fitted on the 10 dev basins;
dev calibration is allowed equally for all arms) is available to any arm through `params=`; say so in its card.

What the physics run is: spec from batch['attrs'] + lat/lon + the climate of batch['forcing'] (harness
features.climate_stats); the batch's own 11 forcing columns; WaterSim HBV + degree-day snow + gamma UH with
attribute-transfer parameters; observed discharge (q_cms, else q_mm x area / 86.4) where finite, WaterSim's Q in the
gaps and on the extra last row; reported on every row of the batch (first year run once as a cyclic warm-up, as the
banks were built). Channels: tw_phys = Tw, te = T_e (equilibrium temperature), tin = T_in (inflow temperature),
logbeta = log10(max(beta, 1e-6)) (exchange number). Deterministic; cached in memory per batch content and params; no
file reads beyond the code (predict-time safe).

extra_files for an arm that imports it (depth for arms_<group>/<arm>/):
    "../../arms_shared/physics.py", "../../arms_common/physics_shared.py", "../../streamheat/streamheat",
    "../../streamheat/vendor", "../../streamheat/vendor/watersim/__pycache__/watersim_src.sha1"
and, before importing it in predict.py, make numba compile in memory (see arms_zero/p0_physics/predict.py
`_numba_memory_only`), or register.py flags the numba cache reads.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(os.path.dirname(_HERE), 'arms_common')
if _COMMON not in sys.path:
    sys.path.append(_COMMON)

import physics_shared as _PS  # noqa: E402

VERSION = '1.0'
CHANNELS = _PS.CHANNELS                  # ('tw_phys', 'te', 'tin', 'logbeta')
PARAMETER_SET = 'streamheat defaults (constants.THERMAL_PARAMS) unless params= is given'

spec_from_batch = _PS.spec_from_batch    # the ONE spec builder
channels_array = _PS.channels_array      # (T, k) for learner extras_fn / aux_fn
clear_cache = _PS.clear_cache


def run_physics(batch, params=None, rows='all'):
    """Daily StreamHeat channels from the batch alone: {'tw_phys', 'te', 'tin', 'logbeta'} -> float64 arrays.
    rows='all': every batch row (T = n_warm + n_target + 1); rows='target': the n_target target rows.
    params=None: StreamHeat default thermal parameters; otherwise a flat override dict (thermal or WaterSim names)."""
    ch = _PS.physics_channels(batch, params)
    if rows == 'all':
        return ch
    if rows != 'target':
        raise ValueError("rows must be 'all' or 'target'")
    i0, n = int(batch['n_warm']), int(batch['n_target'])
    return {k: v[i0:i0 + n] for k, v in ch.items()}
