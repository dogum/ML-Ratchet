"""Shared StreamHeat physics for the Water Temperature Dial arms (P0, R1, R2, R3, A1, ...), built from a harness
batch ONLY (ARMS_GUIDE.md section 5 + must-know 3). Written by the zero-label agent (Z, Phase 2b); FROZEN once
STATUS.md says "physics_shared READY". Arms that import it list it in ratchet.json "extra_files" together with the
StreamHeat code ("../../arms_common/physics_shared.py", "../../streamheat/streamheat", "../../streamheat/vendor").

    import physics_shared as PS
    spec = PS.spec_from_batch(b)                   # WaterSim/StreamHeat contract spec from attrs, lat/lon, forcing climate
    ch = PS.physics_channels(b)                    # {'tw_phys','te','tin','logbeta'}: (T,) float64 over EVERY batch row
    X = PS.channels_array(b, ['tw_phys'])          # (T, k) for learner extras_fn (warm-up rows included)
    m = PS.p0_mean(b)                              # (n_target,) StreamHeat-default Tw on the target rows (arm P0)
    ch = PS.physics_channels(b, params={'SHADE': 0.4})   # any thermal / WaterSim parameter override (e.g. R1, A1)

What the physics run is (one definition for every arm):
- spec: spec_from_batch(b) (below). No WaterData lookup: the uid is opaque and register.py refuses data reads.
- forcing: the batch's own 11 C.DYN columns on b['dates'] (ERA5-Land, SRAD = NET shortwave -> meta srad_is_net).
- hydrology: WaterSim HBV + degree-day snow + gamma UH (StreamHeat defaults), parameters from the attribute transfer
  functions (WaterSim params_from_attributes), as for the WaterData spec in the Phase 2a P0 reference.
- discharge: 'obs' with the batch's q_cms where finite (q_mm x area / 86.4 if q_cms is missing); WaterSim's own Q fills
  the gaps (and the extra last row, whose discharge is NaN by contract).
- window: reported from b['dates'][0] to b['dates'][-1] (all T rows), so the channels exist on the warm-up rows too.
  The forcing does not reach before dates[0], so StreamHeat runs the first year once as a heat warm-up (cyclic) and
  WaterSim does the same for its 1-year hydrology spin-up. This is exactly how the shared banks were built
  (build_banks.py reports from the first forcing day).
- thermal parameters: StreamHeat defaults (constants.THERMAL_PARAMS), unless `params` is given.

Channels (the bank's names, same definitions as banks.py Y): tw_phys = ts['Tw'] (bank analogue tw_p0, but here on the
batch-derived spec and observed discharge), te = ts['T_e'], tin = ts['T_in'], logbeta = log10(max(beta, 1e-6)).

Determinism: the physics is deterministic. Results are cached in memory per batch content (uid + a hash of forcing,
discharge, attrs, static, lat/lon, dates, params), at most CACHE_MAX entries. No disk cache here (predict time may not
read files); training code may cache channels_array() output under its own work/ folder.
"""
import hashlib
import math
import os
import sys
from collections import OrderedDict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WTEMP = os.path.dirname(HERE)
for _p in (os.path.join(WTEMP, 'streamheat'), os.path.join(WTEMP, 'harness')):
    if _p not in sys.path:
        sys.path.append(_p)

import config as C  # noqa: E402   (harness: C.DYN, C.ATTR_NAMES)
from features import climate_stats  # noqa: E402   (harness: the same climate indices as the batch's static vector)

VERSION = '1.0'
CHANNELS = ('tw_phys', 'te', 'tin', 'logbeta')
CACHE_MAX = 64
# elev_min = elev_mean - ELEV_MIN_SHARE x elev_range. Only the range matters to WaterSim (uniform 5-band hypsometry
# re-centred on elev_mean, watersim.spec.build_bands); the share is the median (mean - min)/range over the 466
# free-forcing CAMELS basins (0.426; 10-90 %: 0.30-0.57), so elev_min/max look like a real spec.
ELEV_MIN_SHARE = 0.426
META = {'srad_is_net': True, 'SRAD_note': 'ERA5-Land surface NET solar radiation (batch forcing, C.DYN)',
        'source': 'harness batch'}

_sh = None
_cache = OrderedDict()


def _streamheat():
    global _sh
    if _sh is None:
        import streamheat as sh
        _sh = sh
    return _sh


def _attr(b, name):
    return float(np.asarray(b['attrs'], float)[C.ATTR_NAMES.index(name)])


def spec_from_batch(b):
    """WaterSim / StreamHeat contract spec from a harness batch only: b['attrs'] (the 11 C.ATTR_NAMES, already in
    contract units: slope m/km, ksat cm/h), b['lat'], b['lon'], and the climate of b['forcing'] (all rows, with the
    same formulas as the batch's static vector: harness features.climate_stats). Unknown contract fields (soil depth,
    geology permeability, LAI, elevation bands) are left to WaterSim's documented defaults, as they are for the real
    WaterData specs, where they are also missing."""
    F = np.asarray(b['forcing'], float)
    clim = climate_stats(F[:, C.DYN.index('P')], F[:, C.DYN.index('PET')], F[:, C.DYN.index('T_mean')])
    em = _attr(b, 'elev_mean_m')
    er = max(_attr(b, 'elev_range_m'), 0.0)
    lo = em - ELEV_MIN_SHARE * er
    lat = float(b.get('lat', np.nan))
    lon = float(b.get('lon', np.nan))
    return {
        'id': f"batch:{b.get('uid', 'x')}",
        'area_km2': max(_attr(b, 'area_km2'), 1.0),
        'lat': lat if math.isfinite(lat) else 40.0,
        'lon': lon if math.isfinite(lon) else -100.0,
        'elev_mean_m': em, 'elev_min_m': lo, 'elev_max_m': lo + er,
        'slope_mean': _attr(b, 'slope_mkm'), 'slope_unit': 'm/km',
        'forest_frac': _attr(b, 'forest_frac'),
        'soil_porosity': _attr(b, 'soil_porosity'),
        'soil_conductivity': _attr(b, 'ksat_cmh'), 'soil_conductivity_unit': 'cm/h',
        'carbonate_frac': _attr(b, 'carbonate_frac'),
        'reservoir_storage_frac': _attr(b, 'reservoir_storage_frac'),
        'irrigation_frac': _attr(b, 'irrigation_frac'),
        'urban_frac': _attr(b, 'urban_frac'),
        'aridity': float(clim['aridity']), 'p_mean': float(clim['p_mean']), 'pet_mean': float(clim['pet_mean']),
        'frac_snow': float(clim['frac_snow']),
        'spec_source': f'physics_shared.spec_from_batch v{VERSION}',
    }


def forcing_frame(b):
    """The batch's forcing as a daily DataFrame (C.DYN columns) indexed by b['dates']."""
    idx = pd.DatetimeIndex(np.asarray(b['dates']).astype('datetime64[D]'))
    return pd.DataFrame(np.asarray(b['forcing'], float), index=idx, columns=list(C.DYN))


def discharge_series(b):
    """Observed discharge (m3/s) on b['dates']; NaN where missing (WaterSim's Q fills those days)."""
    idx = pd.DatetimeIndex(np.asarray(b['dates']).astype('datetime64[D]'))
    q = np.asarray(b.get('q_cms'), float) if b.get('q_cms') is not None else np.full(len(idx), np.nan)
    qmm = np.asarray(b['q_mm'], float)
    alt = qmm * _attr(b, 'area_km2') / 86.4
    q = np.where(np.isfinite(q), q, alt)
    return pd.Series(q, index=idx)


def _key(b, params):
    h = hashlib.sha1()
    h.update(str(b.get('uid')).encode())
    for k in ('forcing', 'q_mm', 'q_cms', 'attrs', 'static', 'dates'):
        v = b.get(k)
        if v is not None:
            h.update(np.ascontiguousarray(np.asarray(v)).tobytes())
    h.update(repr((b.get('lat'), b.get('lon'), sorted((params or {}).items()))).encode())
    return h.hexdigest()


def run(b, params=None):
    """The full StreamHeat output (simulate() dict) for the batch: all T rows reported. Not cached."""
    sh = _streamheat()
    df = forcing_frame(b)
    return sh.simulate(spec_from_batch(b), (df, dict(META)), df.index[0], df.index[-1], params=params or None,
                       discharge='obs', q_obs=discharge_series(b), labels=False)


def physics_channels(b, params=None):
    """{'tw_phys', 'te', 'tin', 'logbeta'}: (T,) float64 arrays on every row of the batch (warm-up included).
    Cached in memory per batch content and params. Returns copies."""
    k = _key(b, params)
    if k in _cache:
        _cache.move_to_end(k)
        return {n: v.copy() for n, v in _cache[k].items()}
    out = run(b, params)
    idx = pd.DatetimeIndex(np.asarray(b['dates']).astype('datetime64[D]'))
    ts = out['ts'].reindex(idx)
    ch = {'tw_phys': ts['Tw'].values.astype(float), 'te': ts['T_e'].values.astype(float),
          'tin': ts['T_in'].values.astype(float),
          'logbeta': np.log10(np.maximum(ts['beta'].values.astype(float), 1e-6))}
    for n, v in ch.items():
        if not np.isfinite(v).all():
            raise ValueError(f'physics channel {n} is not finite on every batch row')
    _cache[k] = ch
    while len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    return {n: v.copy() for n, v in ch.items()}


def channels_array(b, names=('tw_phys',), params=None):
    """(T, k) float64 array of the named channels: ready for a learner extras_fn / aux_fn."""
    ch = physics_channels(b, params)
    return np.stack([ch[n] for n in names], 1)


def p0_mean(b, params=None):
    """(n_target,) StreamHeat water temperature on the batch's target rows (P0: params=None, the defaults)."""
    tw = physics_channels(b, params)['tw_phys']
    i0 = int(b['n_warm'])
    return tw[i0:i0 + int(b['n_target'])]


def clear_cache():
    _cache.clear()
