"""CAMELS v1.2 basin-mean Daymet and NLDAS forcing in the WaterData contract (opt-in; the water-forcing check).

The default forcing everywhere stays ERA5-Land (Caravan v1.6, `waterdata.forcing`). This module is used only when a
caller asks for source='daymet' or 'nldas' (here, in `realdata.nonexam_forcing(..., forcing=...)`, or through
`swapped(wd, source)` in an evaluation wrapper). Files: data/raw/camels_forcing/ under the data root
($ML_RATCHET_WATER), fetched by data/scripts/fetch_camels_forcing.py. Record 1980-01-01..2014-12-31.

Mapping onto the contract columns (units as `waterdata.forcing` returns them):
  P       mm/day     prcp
  T_min   deg C      tmin
  T_max   deg C      tmax
  T_mean  deg C      (tmax + tmin) / 2  (ERA5-Land's T_mean is the mean of 24 hourly values; the two differ)
                     CAMELS NLDAS files carry NO diurnal range: tmax equals tmin on every day (a daily mean in both
                     columns). dtr='auto' (default) then keeps the NLDAS mean and takes the day's range from
                     ERA5-Land: T_max, T_min = T_mean +- (T_max - T_min)_ERA5 / 2. dtr='source' keeps the file as is.
  SRAD    W/m2       NET shortwave, 24-hour mean, as in ERA5-Land: (1 - albedo) * srad * dayl / 86400. CAMELS srad is
                     the incoming shortwave averaged over the DAYLIGHT period (Daymet convention), so it is scaled by
                     dayl / 86400 first. albedo = 0.23 (the FAO-56 reference surface); ERA5-Land's own net shortwave
                     uses its modelled albedo, snow included.
  vp      Pa         vp (daily mean vapour pressure)
  wind    m/s        not in CAMELS. Default: ERA5-Land's daily 10 m wind for the same basin and day (the one variable
                     taken from ERA5-Land); or a constant 10 m speed.
  PET     mm/day     Caravan's FAO-56 Penman-Monteith (Caravan code/pet.py, the function behind ERA5-Land's PET column):
                     daily step, G = 0, es = esat(T_mean), ea = vp, psychrometric constant from pressure, wind
                     converted from 10 m to 2 m with FAO-56 eq. 47, Rn = net shortwave + net longwave, clipped at 0.
                     Only the inputs change: T_mean, vp and the net shortwave from the new forcing; pressure from the
                     basin's mean elevation (FAO-56 eq. 7) instead of ERA5-Land's surface pressure; wind as above.
                     Net longwave: CAMELS has none. lw='era5land' (default) takes ERA5-Land's net thermal radiation of
                     the same day, so Rn is built exactly as Caravan builds it; lw='fao56' estimates it from FAO-56
                     eq. 39 (Tmax, Tmin, ea, Rs/Rso; WaterSim's pet.net_radiation). On ERA5-Land's own inputs the
                     FAO-56 route alone raises PET by a median 8.6 % on the 52 dev basins (experiments/water-forcing).
Rule: what a source does not supply comes from ERA5-Land, nothing else does (wind and net longwave for both; the
diurnal temperature range for NLDAS).
Extras (extras=True): SRAD_in (incoming shortwave, 24-hour mean W/m2), LRAD_net (the net longwave used, W/m2,
negative = loss), pressure (kPa), dayl (s), SWE_src (the file's swe column, mm; zero in the files checked).

swap: 'all' (default) takes P, T_mean, T_min, T_max, SRAD, vp and PET from the new source; 'PT' takes only P and the
three temperatures (SRAD, vp, wind and PET stay ERA5-Land); 'P' takes only precipitation.

Days: CAMELS rows are labelled Year Mnth Day; they are used as dates with no shift (see the dev check in
experiments/water-forcing/PREREG.md for the measured lag against ERA5-Land's UTC days).
"""
import contextlib
import functools
import glob
import io
import os
import sys

import numpy as np
import pandas as pd

from .constants import CP_AIR, W_TO_MJ_DAY
from .pet import net_radiation, pressure_kpa

SOURCES = ('daymet', 'nldas')
FILE = {'daymet': '{g}_lump_cida_forcing_leap.txt', 'nldas': '{g}_lump_nldas_forcing_leap.txt'}
RAW_COLUMNS = ['dayl', 'prcp', 'srad', 'swe', 'tmax', 'tmin', 'vp']
CONTRACT = ['P', 'T_mean', 'T_min', 'T_max', 'SRAD', 'vp', 'wind', 'PET']
EXTRAS = ['SRAD_in', 'LRAD_net', 'pressure', 'dayl', 'SWE_src']
FIRST, LAST = '1980-01-01', '2014-12-31'
ALBEDO = 0.23                          # FAO-56 reference grass
WIND_2M_FACTOR = 4.87 / np.log(67.8 * 10.0 - 5.42)    # FAO-56 eq. 47, 10 m -> 2 m (0.748)
FAO56_DEFAULT_WIND10 = 2.0 / WIND_2M_FACTOR           # the FAO-56 default 2 m/s at 2 m, as a 10 m speed (2.67 m/s)
SWAPS = {'all': ['P', 'T_mean', 'T_min', 'T_max', 'SRAD', 'vp', 'PET'],
         'PT': ['P', 'T_mean', 'T_min', 'T_max'],
         'P': ['P']}
_CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # shared/water


def data_root():
    """The water data root, read at call time ($WATERSHED_ROOT, $ML_RATCHET_WATER or shared/water)."""
    return os.environ.get('WATERSHED_ROOT') or os.environ.get('ML_RATCHET_WATER') or _CODE


def raw_dir(root=None):
    return os.path.join(root or data_root(), 'data', 'raw', 'camels_forcing')


def _gauge(basin_id):
    g = str(basin_id).split('_')[-1]
    if not (len(g) == 8 and g.isdigit()):
        raise ValueError(f'not a CAMELS-US basin id: {basin_id!r}')
    return g


def path(basin_id, source, root=None):
    """The basin's CAMELS forcing file, or FileNotFoundError."""
    if source not in SOURCES:
        raise ValueError(f'unknown CAMELS forcing source {source!r}; known: {SOURCES}')
    g = _gauge(basin_id)
    hits = glob.glob(os.path.join(raw_dir(root), source, '[0-9][0-9]', FILE[source].format(g=g)))
    if not hits:
        raise FileNotFoundError(f'no CAMELS {source} forcing for {basin_id} under {raw_dir(root)} '
                                '(run data/scripts/fetch_camels_forcing.py)')
    return hits[0]


def available(source, root=None):
    """Basin ids ('camels_<gauge>') with a CAMELS forcing file of this source on disk."""
    pat = os.path.join(raw_dir(root), source, '[0-9][0-9]', FILE[source].format(g='*'))
    return sorted('camels_' + os.path.basename(p)[:8] for p in glob.glob(pat))


def parse(text):
    """(DataFrame of RAW_COLUMNS on a daily DatetimeIndex 'date', header dict) from a CAMELS forcing file's text.
    Header: latitude (deg), mean elevation (m), area (m2), as the three first lines give them."""
    lines = text.splitlines()
    head = {'lat': float(lines[0]), 'elev_m': float(lines[1]), 'area_m2': float(lines[2])}
    body = pd.read_csv(io.StringIO('\n'.join(lines[4:])), sep=r'\s+', header=None, engine='c')
    if body.shape[1] != 11:
        raise ValueError(f'expected 11 columns (Year Mnth Day Hr and 7 variables), got {body.shape[1]}')
    idx = pd.to_datetime(dict(year=body[0], month=body[1], day=body[2]))
    df = pd.DataFrame(body.iloc[:, 4:].to_numpy(float), index=pd.DatetimeIndex(idx, name='date'), columns=RAW_COLUMNS)
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError('dates are not strictly increasing')
    return df, head


@functools.lru_cache(maxsize=64)
def _read_cached(p):
    with open(p, encoding='ascii', errors='replace') as f:
        return parse(f.read())


def read_raw(basin_id, source, root=None):
    """(raw DataFrame, header) of a basin's CAMELS forcing file (copies; the parse is cached)."""
    df, head = _read_cached(path(basin_id, source, root))
    return df.copy(), dict(head)


def pet_fao56_caravan(T_mean, ea_kpa, rn_mj, u2, p_kpa):
    """FAO-56 Penman-Monteith ET0 (mm/day) exactly as Caravan computes its ERA5-Land PET (code/pet.py,
    _calculate_pm_pet_daily, after Singer et al. 2021): G = 0, gamma = cp P / (eps lambda), es = esat(T_mean)
    (not the mean of esat(Tmax) and esat(Tmin)), the vapour pressure deficit not clipped, the result clipped at 0."""
    T = np.asarray(T_mean, float)
    lmbda, eps = 2.45, 0.622
    gamma = CP_AIR * np.asarray(p_kpa, float) / (eps * lmbda)
    es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
    delta = 4098.0 * es / (T + 237.3) ** 2
    u2 = np.asarray(u2, float)
    num = 0.408 * delta * np.asarray(rn_mj, float) + gamma * (900.0 / (T + 273.0)) * u2 * (es - np.asarray(ea_kpa, float))
    return np.maximum(num / (delta + gamma * (1.0 + 0.34 * u2)), 0.0)


def to_contract(raw, head, wind10, albedo=ALBEDO, extras=False, lrad_net=None):
    """Map a raw CAMELS frame onto the contract columns (float32). wind10: 10 m wind (array on raw.index or scalar).
    lrad_net: net longwave (W/m2, negative = loss) on raw.index, e.g. ERA5-Land's; None: FAO-56 eq. 39."""
    tmax, tmin = raw['tmax'].to_numpy(float), raw['tmin'].to_numpy(float)
    tmean = 0.5 * (tmax + tmin)
    rs = raw['srad'].to_numpy(float) * raw['dayl'].to_numpy(float) / 86400.0          # incoming SW, 24-hour mean W/m2
    vp = raw['vp'].to_numpy(float)
    doy = raw.index.dayofyear.to_numpy()
    lat, z = head['lat'], head['elev_m']
    srad_net = (1.0 - albedo) * rs
    if lrad_net is None:
        rn = net_radiation(tmax, tmin, rs, vp, lat, doy, z, albedo=albedo)              # MJ/m2/day, FAO-56 eqs. 38-40
        lrad_net = rn / W_TO_MJ_DAY - srad_net                                          # W/m2, negative = loss
    else:
        lrad_net = np.asarray(lrad_net, float)
        rn = (srad_net + lrad_net) * W_TO_MJ_DAY                                        # as Caravan: net SW + net LW
    w10 = np.broadcast_to(np.asarray(wind10, float), tmean.shape)
    p = np.full_like(tmean, float(pressure_kpa(z)))
    pet = pet_fao56_caravan(tmean, vp / 1000.0, rn, w10 * WIND_2M_FACTOR, p)
    cols = {'P': raw['prcp'].to_numpy(float), 'T_mean': tmean, 'T_min': tmin, 'T_max': tmax, 'SRAD': srad_net,
            'vp': vp, 'wind': w10, 'PET': pet}
    if extras:
        cols.update({'SRAD_in': rs, 'LRAD_net': lrad_net, 'pressure': p, 'dayl': raw['dayl'].to_numpy(float),
                     'SWE_src': raw['swe'].to_numpy(float)})
    df = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in cols.items()}, index=raw.index)
    df.index.name = 'date'
    return df


def _wd():
    root = data_root()
    if root not in sys.path:
        sys.path.insert(0, root)
    if _CODE not in sys.path:
        sys.path.insert(0, _CODE)
    import waterdata
    return waterdata


def _window(df, start, end, strict):
    if strict:
        lo, hi = df.index[0], df.index[-1]
        if (start is not None and pd.Timestamp(start) < lo) or (end is not None and pd.Timestamp(end) > hi):
            raise ValueError(f'{start}..{end} is outside the CAMELS forcing record {lo.date()}..{hi.date()}')
    return df.loc[start:end]


def has_dtr(raw, tol=0.01):
    """False when the file's tmax equals tmin (to tol deg C) on more than 99 % of days (CAMELS NLDAS)."""
    return bool(np.mean(np.abs(raw['tmax'].to_numpy(float) - raw['tmin'].to_numpy(float)) <= tol) <= 0.99)


def forcing(basin_id, start=None, end=None, source='daymet', swap='all', wind='era5land', albedo=ALBEDO, dtr='auto',
            lw='era5land', extras=False, era5=None, root=None, strict=True):
    """Basin-average daily forcing from CAMELS `source` in the contract columns (see the module docstring).
    era5: the basin's ERA5-Land frame (waterdata.forcing(b), with LRAD_net when lw='era5land'); loaded when needed and
    not given. dtr: 'auto', 'source' or 'era5land'. lw: 'era5land' or 'fao56'.
    strict: raise if [start, end] reaches outside 1980-01-01..2014-12-31."""
    if swap not in SWAPS:
        raise ValueError(f'unknown swap {swap!r}; known: {list(SWAPS)}')
    if dtr not in ('auto', 'source', 'era5land'):
        raise ValueError(f"dtr is 'auto', 'source' or 'era5land', not {dtr!r}")
    if lw not in ('era5land', 'fao56'):
        raise ValueError(f"lw is 'era5land' or 'fao56', not {lw!r}")
    raw, head = read_raw(basin_id, source, root)
    use_era5_dtr = dtr == 'era5land' or (dtr == 'auto' and not has_dtr(raw))
    need_era5 = isinstance(wind, str) or swap != 'all' or use_era5_dtr or lw == 'era5land'
    if need_era5 and (era5 is None or (lw == 'era5land' and 'LRAD_net' not in era5)):
        era5 = _wd().forcing(basin_id, extras=lw == 'era5land')
    if use_era5_dtr:
        half = 0.5 * (era5['T_max'] - era5['T_min']).reindex(raw.index).astype(float)
        if half.isna().any():
            raise ValueError(f'ERA5-Land T_max/T_min missing on {int(half.isna().sum())} CAMELS days of {basin_id}')
        tm = 0.5 * (raw['tmax'] + raw['tmin'])
        raw['tmax'], raw['tmin'] = tm + half, tm - half
    if isinstance(wind, str):
        if wind != 'era5land':
            raise ValueError("wind is 'era5land' or a 10 m speed in m/s")
        w = era5['wind'].reindex(raw.index)
        if w.isna().any():
            raise ValueError(f'ERA5-Land wind missing on {int(w.isna().sum())} CAMELS days of {basin_id}')
        w10 = w.to_numpy(float)
    else:
        w10 = float(wind)
    lrad = None
    if lw == 'era5land':
        lr = era5['LRAD_net'].reindex(raw.index)
        if lr.isna().any():
            raise ValueError(f'ERA5-Land net longwave missing on {int(lr.isna().sum())} CAMELS days of {basin_id}')
        lrad = lr.to_numpy(float)
    df = to_contract(raw, head, w10, albedo=albedo, extras=extras, lrad_net=lrad)
    if swap != 'all':
        base = era5[CONTRACT].reindex(df.index).astype(np.float32)
        for c in SWAPS[swap]:
            base[c] = df[c]
        if extras:
            base = base.join(df[EXTRAS])
        df = base
    return _window(df, start, end, strict)


def meta(basin_id, source='daymet', swap='all', wind='era5land', albedo=ALBEDO, dtr='auto', lw='era5land', root=None):
    """Provenance of `forcing(...)` for a basin, in the style of waterdata.forcing_meta."""
    raw, head = read_raw(basin_id, source, root)
    dtr_used = 'era5land' if dtr == 'era5land' or (dtr == 'auto' and not has_dtr(raw)) else 'source'
    return {'basin_id': basin_id, 'source': f'CAMELS v1.2 basin-mean {source} (Newman et al. 2015; Zenodo 15529996)',
            'file': os.path.relpath(path(basin_id, source, root), raw_dir(root)).replace(os.sep, '/'),
            'lat_header': head['lat'], 'elev_m_header': head['elev_m'], 'area_km2_header': head['area_m2'] / 1e6,
            'swap': swap, 'from_source': SWAPS[swap], 'wind': wind if isinstance(wind, str) else f'{wind} m/s at 10 m',
            'albedo': albedo, 'T_mean': '(tmax + tmin) / 2 of the file',
            'diurnal_range': dtr_used + (' (T_max, T_min = T_mean +- half the ERA5-Land range)' if dtr_used ==
                                         'era5land' else ' (the file\'s tmax and tmin)'),
            'SRAD_note': f'net shortwave, (1 - {albedo}) * srad * dayl / 86400 (srad is a daylight-period mean)',
            'PET_method': 'Caravan FAO-56 Penman-Monteith (code/pet.py) on the new T_mean, vp and net shortwave; net '
                          'longwave ' + ('from ERA5-Land' if lw == 'era5land' else 'from FAO-56 eq. 39') +
                          '; pressure from elevation (FAO-56 eq. 7)', 'record': f'{FIRST}..{LAST}',
            'day': 'CAMELS row date, no shift'}


@contextlib.contextmanager
def swapped(wd, source, **kw):
    """Inside the block, wd.forcing(b, start, end, extras=True) returns CAMELS `source` forcing (kw as forcing()).
    For an evaluation-only wrapper around an unchanged exam script; the ERA5-Land loader is restored on exit."""
    orig = wd.forcing

    def patched(basin_id, start=None, end=None, extras=True):
        era5 = orig(basin_id, extras=True)
        return forcing(basin_id, start, end, source=source, era5=era5, extras=extras, **kw)

    wd.forcing = patched
    try:
        yield patched
    finally:
        wd.forcing = orig
