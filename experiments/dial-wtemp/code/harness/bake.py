"""Water Temperature Dial: the common data API (identical inputs and targets for every arm).

    import sys; sys.path.insert(0, '/home/claude/wtemp/harness'); import bake, config as C

Real data (CAMELS-US gauges with NWIS daily water temperature; dev and real-train open, exam guarded):
    bake.dev_basins()                               # the dev basins (gates, widen-only, simulator calibration)
    b = bake.dev_batch(gid)                         # one batch: dev basin x its labelled train years (+365 warm-up)
    for b in bake.dev_batches('gauged', lead=1): ...
    y = bake.dev_obs(b)                             # observed water temperature over b's target days (scoring only)
    b = bake.real_train_batch(gid)                  # inputs of a real-train basin over the train years (no labels)
    y = bake.align(lab[gid], b)                     # LabelBudget labels -> (n_target,) array aligned to b
    b = bake.make_batch(forcing_df, q_df, spec, start, end, ...)   # any basin-window, e.g. a StreamHeat simulation
    bake.free_forcing_basins()                      # CAMELS basins whose forcing sims may use (dates <= 2015-09-30)
    bake.exam_batch(...), bake.exam_obs(...)        # PermissionError unless exam.py is running

A batch (dict) is what every arm's predict(batch, member) receives:
    uid        opaque id of the basin-window (stable; cache on it, never look anything up with it)
    source     'real' | 'sim';  period 'dev' | 'train' | 'main' | 'temporal' | 'region' | 'sim'
    protocol   'ungauged' | 'gauged';  lead None or days (gauged: 1, 3 or 7)
    forcing    (T, 11) float32, columns config.DYN (P, T_mean, T_min, T_max, SRAD NET, LRAD_net, vp, wind, PET,
               pressure, SWE_era5); UTC days; T = n_warm + n_target + 1 (one extra row, as the River Bake-off)
    q_mm, q_cms  (T,) float32 observed daily discharge (NWIS / CAMELS; local standard-time days), NaN = missing; the
               extra last row is always NaN. Same-day discharge is an input (a hindcast, like same-day weather).
    dates, doy (T,) datetime64[D] and day of year;  n_warm = 365, n_target
    attrs      (11,) config.ATTR_NAMES (WaterSim contract-spec attributes);  static (18,) config.STATIC_NAMES
    lat, lon   gauge degrees;  classes  from config.CLASSES or ['other']
    tw_obs     gauged only: (T,) float32 observed daily mean water temperature over every row (NaN = missing).
               The prediction for target row t may use tw_obs[: n_warm + t - lead + 1] only (register.py tests it).
predict(batch, member) returns {'mean', 'q05', 'q25', 'q50', 'q75', 'q95'}: (n_target,) degC each.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tempdata as td  # noqa: E402
from features import climate_stats, spec_attrs, attr_vector, static_vector, classes_from  # noqa: E402

LOCK = td.LOCK
DONE = os.path.join(C.RESULTS, 'EXAM_DONE.json')


# ============================================================================ batch builder
def forcing_array(df):
    X = df.reindex(columns=C.DYN).astype('float64')
    if 'SWE_era5' in X and X['SWE_era5'].isna().all():
        X['SWE_era5'] = 0.0
    return X.interpolate(limit_direction='both').values.astype(np.float32)


def make_batch(forcing_df, q_df, spec, start, end, *, uid=None, source='sim', period='sim', protocol='ungauged',
               lead=None, tw=None, classes=None, n_warm=C.WARM):
    """Build a standard batch for target days start..end (inclusive). forcing_df: daily frame with C.DYN columns
    covering start - n_warm .. end + 1 day; q_df: frame/Series with Q_mm (and Q_cms) or None; spec: contract spec
    (area_km2, elev_*, slope_mean, ...; WaterData's or a StreamHeat/WaterSim spec); tw: daily Series of observed
    water temperature (gauged protocol only). Used for real basins and for simulations alike."""
    s0, s1 = pd.Timestamp(start), pd.Timestamp(end)
    days = pd.date_range(s0 - pd.Timedelta(days=n_warm), s1 + pd.Timedelta(days=1))
    F = forcing_array(forcing_df.reindex(days))
    if not np.isfinite(F).all():
        raise ValueError(f'forcing does not cover {days[0].date()}..{days[-1].date()}')
    if q_df is None:
        qmm = np.full(len(days), np.nan, np.float32)
        qcms = qmm.copy()
    else:
        qd = q_df if isinstance(q_df, pd.DataFrame) else pd.DataFrame({'Q_mm': q_df})
        qmm = qd['Q_mm'].reindex(days).values.astype(np.float32)
        qcms = (qd['Q_cms'].reindex(days).values.astype(np.float32) if 'Q_cms' in qd else
                (qmm * float(spec.get('area_km2') or np.nan) / 86.4).astype(np.float32))
        qmm[-1] = np.nan; qcms[-1] = np.nan
    at = spec_attrs(spec)
    clim = climate_stats(F[:, C.DYN.index('P')], F[:, C.DYN.index('PET')], F[:, C.DYN.index('T_mean')])
    if classes is None:
        classes = classes_from(clim['frac_snow'], clim['aridity'], at['reservoir_storage_frac'], at['area_km2'])
    n_target = len(pd.date_range(s0, s1))
    b = {'uid': uid or hashlib.sha1(f'wtemp:{source}:{period}:{s0.date()}:{s1.date()}:{id(forcing_df)}'.encode()).hexdigest()[:12],
         'source': source, 'period': period, 'protocol': protocol, 'lead': lead if protocol == 'gauged' else None,
         'forcing': F, 'q_mm': qmm, 'q_cms': qcms, 'dates': days.values.astype('datetime64[D]'),
         'doy': days.dayofyear.values, 'n_warm': n_warm, 'n_target': n_target, 'attrs': attr_vector(at),
         'static': static_vector(at, clim), 'lat': float(spec.get('lat', np.nan)), 'lon': float(spec.get('lon', np.nan)),
         'classes': list(classes)}
    if protocol == 'gauged':
        if lead is None:
            raise ValueError('gauged batches need a lead')
        if tw is None:
            raise ValueError('gauged batches need observed water temperature (tw)')
        b['tw_obs'] = pd.Series(tw).reindex(days).values.astype(np.float32)
    return b


def target_dates(b):
    return pd.DatetimeIndex(b['dates'][b['n_warm']:b['n_warm'] + b['n_target']])


def align(series, b):
    """A daily Series (e.g. LabelBudget labels) -> (n_target,) float64 array on b's target days (NaN = no label)."""
    return pd.Series(series).reindex(target_dates(b)).values.astype(np.float64)


# ============================================================================ real basins
_ATTR = None


def basin_classes(gid):
    """Official class labels (WaterData attributes; River Bake-off strata): frac_snow > 0.3, aridity_FAO_PM > 1 (arid),
    < 0.6 (humid), reg_class mid/high (regulated), area > 2000 km2 (large)."""
    global _ATTR
    if _ATTR is None:
        _ATTR = td.wd.attributes('camels')
    a = _ATTR.loc[gid]
    c = []
    if a.frac_snow > 0.3:
        c.append('snow')
    if a.aridity_FAO_PM > 1:
        c.append('arid')
    if a.aridity_FAO_PM < 0.6:
        c.append('humid')
    if a.reg_class in ('mid', 'high'):
        c.append('regulated')
    if a['area'] > 2000:
        c.append('large')
    return c or ['other']


def _uid(gid, period):
    return hashlib.sha1(f'wtemp-dial:{gid}:{period}'.encode()).hexdigest()[:12]


def _window(gid, period, w=None):
    """Target window of a basin-period: the period's dates trimmed to whole water years from the first to the last
    water year that holds a label (so batches do not carry decades of unlabelled days)."""
    (s0, s1), _ = C.PERIODS[period]
    if w is None:
        w = td._read_wt(gid).tw
    w = w.loc[s0:s1].dropna()
    if len(w) == 0:
        return None
    wy = td.wy_of(w.index)
    a = max(pd.Timestamp(f'{wy.min() - 1}-10-01'), pd.Timestamp(s0))
    b = min(pd.Timestamp(f'{wy.max()}-09-30'), pd.Timestamp(s1))
    return a, b


def _real_batch(gid, period, protocol='ungauged', lead=None, window=None):
    w = td._read_wt(gid).tw
    win = window or _window(gid, period, w)
    if win is None:
        raise ValueError(f'{gid} has no labels in {period}')
    a, b = win
    f0 = a - pd.Timedelta(days=C.WARM)
    f = td._read_forcing(gid, str(f0.date()), str((b + pd.Timedelta(days=1)).date()))
    q = td._read_q(gid, str(f0.date()), str((b + pd.Timedelta(days=1)).date()))
    sp = td.spec(gid)
    return make_batch(f, q, sp, a, b, uid=_uid(gid, period), source='real', period=period, protocol=protocol,
                      lead=lead, tw=w if protocol == 'gauged' else None, classes=basin_classes(gid))


def _obs(gid, period, b=None):
    w = td._read_wt(gid).tw
    if b is None:
        win = _window(gid, period, w)
        if win is None:
            return None
        idx = pd.date_range(*win)
    else:
        idx = target_dates(b)
    return w.reindex(idx).astype('float64')


def dev_basins():
    return td.basins('dev')


def dev_batch(gid, protocol='ungauged', lead=None):
    if gid not in dev_basins():
        raise PermissionError(f'{gid} is not a dev basin')
    return _real_batch(gid, 'dev', protocol, lead)


def dev_batches(protocol='ungauged', lead=None, basins=None):
    for gid in (basins or dev_basins()):
        yield dev_batch(gid, protocol, lead)


_DEV_UID = None


def dev_basin_of(b):
    global _DEV_UID
    if _DEV_UID is None:
        _DEV_UID = {_uid(g, 'dev'): g for g in dev_basins()}
    return _DEV_UID.get(b['uid'])


def dev_obs(batch_or_gid):
    """Observed QC'd water temperature (degC, NaN gaps) over the target days of a dev batch (or dev basin id)."""
    gid = batch_or_gid if isinstance(batch_or_gid, str) else dev_basin_of(batch_or_gid)
    if gid not in dev_basins():
        raise PermissionError('dev_obs is for dev batches only')
    return _obs(gid, 'dev', None if isinstance(batch_or_gid, str) else batch_or_gid).values


def real_train_basins():
    return td.basins('real_train')


def real_train_batch(gid, start=None, end=None, protocol='ungauged', lead=None):
    """Inputs of a real-train basin over the train years (default: its labelled water years). Inputs are free; the
    labels come only from tempdata.LabelBudget (use bake.align to line them up)."""
    if gid not in real_train_basins():
        raise PermissionError(f'{gid} is not a real-train basin')
    if start is None or end is None:
        win = _window(gid, 'dev')        # same trimming rule over the train years
        start, end = start or win[0], end or win[1]
    if pd.Timestamp(end) > td.TRAIN_END:
        raise PermissionError('real-train inputs after 2015-09-30 are exam years')
    w = None
    if protocol == 'gauged':
        raise PermissionError('gauged real-train batches would hand out labels outside the LabelBudget; build tw '
                              'from your LabelBudget labels with make_batch(..., tw=...)')
    f0 = pd.Timestamp(start) - pd.Timedelta(days=C.WARM)
    e1 = pd.Timestamp(end) + pd.Timedelta(days=1)
    f = td._read_forcing(gid, str(f0.date()), str(e1.date()))
    q = td._read_q(gid, str(f0.date()), str(e1.date()))
    return make_batch(f, q, td.spec(gid), start, end, uid=_uid(gid, f'train:{start}:{end}'), source='real',
                      period='train', protocol='ungauged', tw=w, classes=basin_classes(gid))


def free_forcing_basins():
    """CAMELS-US basins whose real forcing (and discharge) simulated training may use, dates <= 2015-09-30:
    every CAMELS-US basin except the temperature exam / region-shift basins and every basin in a held-out HUC2."""
    sp = td.splits()
    return list(sp['free_forcing']['basins'])


# ============================================================================ exam (guarded)
def _guard():
    if not td.exam_open():
        raise PermissionError('exam data is guarded: only exam.py (run once, after every arm is registered) reads it')
    rid = os.environ.get(td._GUARD_ENV)
    with open(os.path.join(C.RESULTS, 'exam_access.log'), 'a') as f:
        f.write(f'{pd.Timestamp.utcnow().isoformat()} pid {os.getpid()} run {rid}\n')
    return rid


def _unlock(run_id):
    os.environ[td._GUARD_ENV] = run_id
    _guard()


def _relock():
    os.environ.pop(td._GUARD_ENV, None)


def exam_basins(period):
    _guard()
    return td.basins(C.PERIODS[period][1])


def exam_batch(gid, period, protocol='ungauged', lead=None):
    _guard()
    if period not in C.EXAM_PERIODS:
        raise ValueError(period)
    if gid not in td.basins(C.PERIODS[period][1]):
        raise ValueError(f'{gid} is not in the {period} set')
    return _real_batch(gid, period, protocol, lead)


def exam_obs(gid, period, b=None):
    _guard()
    return _obs(gid, period, b)


def extremes_masks(gid, period, b):
    """{kind: bool (n_target,)} of the frozen extremes days of this basin-period (exam only, or rehearsal on dev)."""
    if period != 'dev':
        _guard()
    ex = pd.read_parquet(td.EXTREMES)
    ex = ex[(ex.gauge_id == gid) & (ex.period == period)]
    d = target_dates(b)
    out = {}
    for k in sorted(ex.kind.unique()):
        out[k] = d.isin(pd.DatetimeIndex(ex[ex.kind == k].date))
    return out


def real_batch(gid, period, protocol='ungauged', lead=None):
    """Any temperature basin: dev period on dev basins; anything else only under the exam guard."""
    if period == 'dev' and gid in dev_basins():
        return _real_batch(gid, period, protocol, lead)
    _guard()
    return _real_batch(gid, period, protocol, lead)


# ============================================================================ learning-curve helpers
def curve_members(k0=False):
    """The "members" block for ratchet.json: one member per frozen curve subset (every real-label arm reports the
    whole curve). k0=True gives the single member of a zero-real-label arm instead."""
    if k0:
        return [{'id': 'k0', 'k': 0, 'subset': 'none', 'rep': 0}]
    c = td.curves()
    return [{'id': s, 'k': len(c['subsets'][s]), 'subset': s, 'rep': int(s.split('_r')[1]) if '_r' in s else 0}
            for s in c['required']]
