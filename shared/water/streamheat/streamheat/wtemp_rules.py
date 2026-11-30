"""WTEMP rules (B's frozen splits via the tempdata package): real forcing for simulation training comes from basins
that are neither exam nor region-shift basins, and only up to the end of the train years (tempdata.TRAIN[1])."""
import os
import sys

import numpy as np
import pandas as pd

# the Dial's code folder in the repository (experiments/dial-wtemp/code, holding tempdata/)
WTEMP = os.environ.get('WTEMP_ROOT', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), 'experiments', 'dial-wtemp', 'code'))


def td():
    if WTEMP not in sys.path:
        sys.path.insert(0, WTEMP)
    import tempdata
    return tempdata


def _free(sp=None):
    """the free-forcing rule of the given splits (the dict rules.wtemp_splits() loaded, which honours WTEMP_SPLITS);
    the Dial's frozen splits via tempdata when none is given."""
    return (sp if sp is not None else td().splits())['free_forcing']


def allowed_basins(sp=None):
    """CAMELS-US basins simulation may use (forcing, discharge, attributes): splits['free_forcing']['basins']
    (CAMELS-US minus temperature exam/region gauges minus every HUC2 03 and 10 basin), dates <= 'until'."""
    return list(_free(sp)['basins'])


def until(sp=None):
    return pd.Timestamp(_free(sp)['until'])


def free_forcing_wtemp(sp, rng, years=4, basin_id=None, spinup_years=1):
    t = td()
    rng = np.random.default_rng(rng)
    ids = allowed_basins(sp)
    b = basin_id if basin_id in ids else ids[int(rng.integers(len(ids)))]
    first, last = pd.Timestamp(t.FORCING_START), until(sp)
    span = years + spinup_years
    latest = last - pd.DateOffset(years=span) + pd.Timedelta(days=1)
    s0 = first + pd.Timedelta(days=int(rng.integers(0, (latest - first).days + 1)))
    s1 = s0 + pd.DateOffset(years=span) - pd.Timedelta(days=1)
    if b not in ids or s1 > last:
        raise PermissionError(f'{b} {s1.date()} is outside the free-forcing rule')
    df = t.wd.forcing(b, str(s0.date()), str(s1.date()))
    meta = t.wd.forcing_meta(b)
    return df, meta, {'basin_id': b, 'start': str(s0.date()), 'end': str(s1.date()), 'rules': 'wtemp',
                      'sim_start': str((s0 + pd.DateOffset(years=spinup_years)).date()), 'source': 'real'}


def donor_table_wtemp(sp):
    """Attributes simulation may borrow: the free-forcing basins (splits.json rule: 'forcing, discharge, attributes')."""
    t = td()
    rows = {}
    for b in allowed_basins(sp):
        s = t.spec(b)
        rows[b] = s
    import math
    out = {}
    for b, s in rows.items():
        r = {k: s.get(k) for k in ('area_km2', 'lat', 'lon', 'elev_mean_m', 'p_mean', 'aridity', 'frac_snow',
                                   'forest_frac', 'soil_porosity', 'carbonate_frac', 'urban_frac', 'irrigation_frac',
                                   'reservoir_storage_frac', 'soil_depth_m', 'max_water_content_mm', 'lai')}
        sm = s.get('slope_mean')
        if sm is not None and str(s.get('slope_unit', '')).startswith('deg'):
            sm = math.tan(math.radians(float(sm))) * 1000.0
        r['slope_mean'] = sm
        kc = s.get('soil_conductivity')
        r['soil_conductivity'] = None if kc is None else (kc / 10.0 if s.get('soil_conductivity_unit') == 'mm/h' else kc)
        out[b] = r
    return pd.DataFrame.from_dict(out, orient='index').astype(float)
