"""Input helpers (copied from the River Bake-off harness / FlowCast, numpy only) so StreamHeat sims and real basins
build the attribute and static vectors the same way. spec_attrs takes a WaterData/WaterSim contract spec."""
import math
import numpy as np

FALLBACK = {'forest_frac': 0.5, 'soil_porosity': 0.44, 'soil_conductivity_cmh': 1.6, 'carbonate_frac': 0.0,
            'reservoir_storage_frac': 0.0, 'irrigation_frac': 0.0, 'urban_frac': 0.0, 'slope_mkm': 60.0}
ATTR_NAMES = ['area_km2', 'elev_mean_m', 'elev_range_m', 'slope_mkm', 'forest_frac', 'soil_porosity', 'ksat_cmh',
              'carbonate_frac', 'reservoir_storage_frac', 'irrigation_frac', 'urban_frac']


def _f(x, d):
    try:
        x = float(x)
        return x if np.isfinite(x) else d
    except Exception:
        return d


def climate_stats(P, PET, T):
    """Climate indices from forcing arrays (identical for sim and real basins)."""
    P = np.asarray(P, float); PET = np.asarray(PET, float); T = np.asarray(T, float)
    pm = max(np.nanmean(P), 0.05)
    em = max(np.nanmean(PET), 0.05)
    fs = float(np.nansum(P[T < 0]) / max(np.nansum(P), 1e-6))
    return {'p_mean': pm, 'pet_mean': em, 'aridity': em / pm, 'frac_snow': fs,
            'hp_freq': float(np.nanmean(P > 5 * pm)), 'lp_freq': float(np.nanmean(P < 1.0)),
            't_mean': float(np.nanmean(T))}


def spec_attrs(spec):
    """Physical attributes (slope m/km, ksat cm/h) from a sim or real contract spec (FlowCast fallbacks)."""
    sl = _f(spec.get('slope_mean'), None)
    if sl is None:
        sl = FALLBACK['slope_mkm']
    elif str(spec.get('slope_unit', '')).startswith('deg'):
        sl = math.tan(math.radians(sl)) * 1000.0
    k = _f(spec.get('soil_conductivity'), None)
    if k is None:
        k = FALLBACK['soil_conductivity_cmh']
    elif spec.get('soil_conductivity_unit') == 'mm/h':
        k = k / 10.0
    em = _f(spec.get('elev_mean_m'), 500.0)
    lo = _f(spec.get('elev_min_m'), em * 0.7)
    hi = _f(spec.get('elev_max_m'), em * 1.3)
    return {'area_km2': max(_f(spec.get('area_km2'), 300.0), 1.0), 'elev_mean_m': em, 'elev_range_m': max(hi - lo, 0.0),
            'slope_mkm': max(sl, 0.5), 'forest_frac': _f(spec.get('forest_frac'), FALLBACK['forest_frac']),
            'soil_porosity': _f(spec.get('soil_porosity'), FALLBACK['soil_porosity']), 'ksat_cmh': max(k, 0.01),
            'carbonate_frac': _f(spec.get('carbonate_frac'), 0.0),
            'reservoir_storage_frac': _f(spec.get('reservoir_storage_frac'), 0.0),
            'irrigation_frac': _f(spec.get('irrigation_frac'), 0.0), 'urban_frac': _f(spec.get('urban_frac'), 0.0)}


def attr_vector(a):
    return np.array([a[k] for k in ATTR_NAMES], np.float32)


def static_vector(a, c):
    """FlowCast's 18 static features: 11 attributes (transformed) + 7 climate indices."""
    return np.array([
        math.log10(a['area_km2']), a['elev_mean_m'] / 1000, a['elev_range_m'] / 1000, math.log10(a['slope_mkm']),
        a['forest_frac'], a['soil_porosity'], math.log10(a['ksat_cmh']), a['carbonate_frac'],
        min(a['reservoir_storage_frac'], 2.0), a['irrigation_frac'], a['urban_frac'],
        math.log(c['p_mean']), c['pet_mean'], math.log(c['aridity']), c['frac_snow'], c['hp_freq'], c['lp_freq'],
        c['t_mean'] / 10], np.float32)


def classes_from(frac_snow, aridity, reservoir_frac, area_km2):
    c = []
    if frac_snow > 0.3:
        c.append('snow')
    if aridity > 1:
        c.append('arid')
    if aridity < 0.6:
        c.append('humid')
    if reservoir_frac >= 0.1:
        c.append('regulated')
    if area_km2 > 2000:
        c.append('large')
    return c or ['other']
