"""StreamHeat: a verified daily stream heat-budget simulator coupled to WaterSim (ML Ratchet, Water Temperature Dial).

    import streamheat as sh
    out = sh.simulate(spec, forcing, '2001-10-01', '2010-09-30', params={'SHADE': 0.4})
    out['ts']['Tw'], out['ledger']['ok'], out['labels']
"""
from . import _ws  # noqa: F401  (sets the environment and the vendored WaterSim path first)
from ._ws import ws
from .constants import THERMAL_PARAMS, THERMAL_NAMES
from .simulate import simulate, default_params, resolve_thermal, temperature_obs
from . import core, inflow

__version__ = '1.0.0'


def dev_defaults():
    """The dev-calibrated thermal parameter set: ONE set fitted jointly on B's 10 dev basins (calibration years,
    observed discharge; tools/dev_regional.py). Use as simulate(..., params=sh.dev_defaults())."""
    import json
    import os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'dev_defaults.json')
    return dict(json.load(open(p))['params'])
