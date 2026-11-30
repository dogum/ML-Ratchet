"""Data rules for simulation training: which real basins and years may supply forcing / attributes.

Source of truth: the Dial's frozen WTEMP splits (experiments/dial-wtemp/code/data/proc/splits.json). Until that file exists the
rules are PROVISIONAL: WaterSim's own rules (water/data/proc/splits.json: non-exam windows only) are used and
`status()` says so. Exam basins and exam years of the WTEMP split are never read here.
"""
import json
import os

import numpy as np
import pandas as pd

from ._ws import ws, wd

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
# the Dial's frozen splits as imported (experiments/dial-wtemp/code/data/proc/splits.json)
WTEMP_SPLITS = os.environ.get('WTEMP_SPLITS', os.path.join(_REPO, 'experiments', 'dial-wtemp', 'code', 'data', 'proc', 'splits.json'))


def wtemp_splits():
    if os.path.exists(WTEMP_SPLITS):
        with open(WTEMP_SPLITS) as f:
            return json.load(f)
    return None


def status():
    return 'wtemp' if wtemp_splits() is not None else 'provisional (WaterSim rules; WTEMP splits not frozen yet)'


def free_forcing(rng, years=4, basin_id=None, spinup_years=1):
    """A random allowed real forcing window (years + spin-up). Returns (df, meta, info)."""
    sp = wtemp_splits()
    if sp is None:
        df, meta, info = ws.realdata.random_forcing(rng, years=years, basin_id=basin_id, spinup_years=spinup_years)
        info['rules'] = 'provisional-watersim'
        return df, meta, info
    from .wtemp_rules import free_forcing_wtemp
    return free_forcing_wtemp(sp, rng, years, basin_id, spinup_years)


def donor_table():
    """Attributes of basins whose attributes simulation may borrow (WTEMP rules when frozen; else WaterSim dev)."""
    sp = wtemp_splits()
    if sp is None:
        return ws.realdata.donor_table()
    from .wtemp_rules import donor_table_wtemp
    return donor_table_wtemp(sp)
