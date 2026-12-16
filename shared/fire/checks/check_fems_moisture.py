"""Dead fuel moisture against real fuel sticks: FireSim's Nelson model and gridMET's NFDRS fm100 against FEMS field
samples (10-h sticks first; 100-h and 1-h as well), at FEMS sites in non-exam years only.

Question: moisture_real.json found FireSim's 100-h moisture 2.4 points drier than gridMET's NFDRS fm100 at the dev
fires (5.8 % against 8.2 %), with no real sticks to say which is right. FEMS (the USDA Forest Service Fire Environment
Mapping System, which took over the National Fuel Moisture Database) has a public download of gravimetric samples.

Data (git-ignored, under $ML_RATCHET_FIRE): data/scripts/fetch_fems.py, then data/scripts/fetch_gridmet_fems.py.

Split rule (data/scripts/fems_lib.py), fixed before anything was computed. The fire exams cover all of CONUS:
FireSize scores every FPA-FOD ignition of 2012-2020 except a 1.5 % dev sample, the FEDS exam has 4,197 fires of
2012-2024 in every region, and FireDetective's live-moisture exam scores Globe-LFMC samples of 2012-2022 at 90 % of
sites, many of them FEMS's own sites. No site or region is outside the exams, so only whole years are: samples dated
1995-2011 or 2025-2026 are used, and every sample from 2012-2024 is dropped. FireSim's spin-up weather stays inside
the same block of non-exam years (a run starts on 1 Dec of the year before when that year is non-exam, else on 1 Jan,
and samples in its first 30 days are dropped).

Forcing. FireSim's dead moisture needs hourly T, RH, rain, wind and sun. No hourly weather exists at the FEMS sites in
these years (HRRR starts in Aug 2016, and FireData holds it only for 88 fires), so FireSim runs on gridMET's daily
values at the site's 4 km cell, turned hourly by FireSim's own weather.hourly_from_daily (the path its generated
weather takes), with gridMET's daily solar radiation. moisture_real.json drove FireSim with hourly HRRR instead; this
check re-measures FireSim's 100-h against fm100 on the same gridMET forcing to see how much of the 2.4 points is
the forcing. gridMET's fm100 is the NFDRS-1978 100-h moisture from the same daily weather; gridMET has no 10-h
product, so fm100 is only the nearest gridMET value for a 10-h stick (a 100-h stick responds about 10 times slower).

Time of day. Samples before 2012 carry a date only (stored as midnight US Central time). FEMS's current entry form
converts the entered time from the user's own time-zone setting to UTC, and 2025-26 records end in 'Z', but their
hours bunch at 12Z and 00Z, which looks like local times entered under a UTC setting. So the main comparison takes
FireSim at 13:00 local solar time (the NFDRS observation time) on the sample date, and the result is also given at
FireSim's daily minimum, mean and maximum. For the timed 2025-26 samples both readings of the hour (UTC, or local
clock) are scored. There are almost no night samples, so day against night cannot be tested.

QC: probe readings ('Moisture Probe') are not gravimetric and are dropped; values below 1 % (zeros and sub-1 entries)
or above 60 % are dropped as entry errors. All counts are in the JSON.

Output: checks/fems_moisture.json (bias = model - stick, in moisture percentage points); per-sample table in
checks/out/fems_moisture_samples.parquet (git-ignored).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)
for _p in (os.path.join(_CODE, 'data', 'scripts'), os.path.join(_CODE, 'firesim'), _CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import fems_lib as F  # noqa: E402

CLASSES = ('10h', '100h', '1h')
QC_RANGE = (1.0, 60.0)
SPINUP_DAYS = 30
OBS_HOUR_LST = 13.0
VARIANTS = {'nelson': ('nelson', None),                       # FireSim's default
            'nelson_no_sun': ('nelson', dict(absorb=0.0)),    # diagnostic: no solar heating of the stick
            'timelag': ('timelag', None)}                     # FireSim's NFDRS-1978-style exponential option
STATES = dict(zip(
    'Alabama Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Idaho Illinois Indiana Iowa '
    'Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota Mississippi Missouri Montana Nebraska '
    'Nevada NewHampshire NewJersey NewMexico NewYork NorthCarolina NorthDakota Ohio Oklahoma Oregon Pennsylvania '
    'RhodeIsland SouthCarolina SouthDakota Tennessee Texas Utah Vermont Virginia Washington WestVirginia Wisconsin '
    'Wyoming'.split(),
    'AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC '
    'SD TN TX UT VT VA WA WV WI WY'.split()))


# ------------------------------------------------------------------------------------------------ pieces (tested)
def qc(d):
    """Gravimetric samples (or legacy rows with no method) with 1 <= value <= 60 %. Returns (kept, counts)."""
    probe = d.method.eq('Moisture Probe')
    bad = ~d.value.between(*QC_RANGE) | d.value.isna()
    nocoord = d.lat.isna() | d.lon.isna()
    keep = ~probe & ~bad & ~nocoord
    return d[keep].copy(), dict(probe=int(probe.sum()), out_of_range=int((bad & ~probe).sum()),
                                no_coordinates=int((nocoord & ~probe & ~bad).sum()))


def stats(model, obs):
    """Model minus observation, in percentage points."""
    m = np.asarray(model, float)
    o = np.asarray(obs, float)
    ok = np.isfinite(m) & np.isfinite(o)
    m, o = m[ok], o[ok]
    if len(m) == 0:
        return dict(n=0)
    e = m - o
    r = float(np.corrcoef(m, o)[0, 1]) if len(m) > 2 and m.std() > 0 and o.std() > 0 else None
    return dict(n=int(len(e)), bias=_r(e.mean()), median_bias=_r(np.median(e)), mae=_r(np.abs(e).mean()),
                rmse=_r(np.sqrt((e ** 2).mean())), r=_r(r), mean_model=_r(m.mean()), mean_obs=_r(o.mean()))


def _r(x, k=3):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def lst_to_utc(date, lon, hour_lst):
    """UTC time of a local-solar-time hour on a calendar date (LST = UTC + lon / 15 h)."""
    return pd.Timestamp(date).tz_localize('UTC') + pd.to_timedelta(hour_lst - lon / 15.0, unit='h')


def run_plan(site_samples, gm_years, non_exam):
    """[(year, start, drop_before)] FireSim runs for one site: one per sample year, starting on 1 Dec of the year
    before when that year is non-exam and has gridMET (no samples dropped), else on 1 Jan with the first SPINUP_DAYS
    days' samples dropped. Weather never comes from an exam year."""
    out = []
    for y in sorted(site_samples.date.dt.year.unique()):
        y = int(y)
        if y - 1 in non_exam and y - 1 in gm_years:
            start = pd.Timestamp(y - 1, 12, 1)
            drop = start
        else:
            start = pd.Timestamp(y, 1, 1)
            drop = start + pd.Timedelta(days=SPINUP_DAYS)
        out.append((y, start, drop))
    return out


def firesim_hourly(daily, lat, lon):
    """Hourly dead moisture for each variant, from a gridMET daily frame (tmmn, tmmx in C, rmin, rmax, vs, pr, srad)."""
    import firesim.weather as W
    from firesim.moisture import dead_moisture
    d = daily.rename(columns={'tmmn': 'tmin', 'tmmx': 'tmax'})[['tmin', 'tmax', 'rmin', 'rmax', 'vs', 'pr', 'srad']]
    w = W.hourly_from_daily(d, lat, lon)
    full = pd.date_range(w.index[0], w.index[-1], freq='h')
    w = w.reindex(full).interpolate(limit_direction='both')          # DST-free, but keep the series strictly hourly
    w.attrs.update(lat=lat, lon=lon)
    out = {}
    for name, (method, params) in VARIANTS.items():
        m = dead_moisture(w, method=method, classes=('1h', '10h', '100h'), params=params)
        out[name] = m
    return out


def sample_values(H, samples, lon):
    """FireSim values for each sample row: at 13 LST, daily min/mean/max over the local solar day (default Nelson),
    and at the stated hour read as UTC or as local clock (rows with a stated hour from 2012 on)."""
    idx = H['nelson'].index
    t0 = idx[0]
    n = len(idx)

    def pos(ts):
        k = np.rint((pd.DatetimeIndex(ts) - t0) / pd.Timedelta(hours=1)).astype(int)
        return np.where((k >= 0) & (k < n), k, -1)

    rows = {}
    d = samples.date
    k13 = pos([lst_to_utc(x, lon, OBS_HOUR_LST) for x in d])
    for name, M in H.items():
        for c in ('1h', '10h', '100h'):
            a = M['m' + c].to_numpy()
            rows[f'{name}_{c}_13lst'] = np.where(k13 >= 0, a[np.maximum(k13, 0)], np.nan)
    a10 = H['nelson']['m10h'].to_numpy()
    for h in range(24):                                   # the 10-h stick through the local solar day
        k = pos([lst_to_utc(x, lon, float(h)) for x in d])
        rows[f'nelson_10h_lst{h:02d}'] = np.where(k >= 0, a10[np.maximum(k, 0)], np.nan)
    kd0 = pos([lst_to_utc(x, lon, 0.0) for x in d])
    for c in ('1h', '10h', '100h'):
        a = H['nelson']['m' + c].to_numpy()
        mn, me, mx = (np.full(len(d), np.nan) for _ in range(3))
        for i, k in enumerate(kd0):
            if k >= 0 and k + 24 <= n:
                s = a[k:k + 24]
                mn[i], me[i], mx[i] = s.min(), s.mean(), s.max()
        rows[f'nelson_{c}_min'], rows[f'nelson_{c}_mean'], rows[f'nelson_{c}_max'] = mn, me, mx
    timed = samples.hour.notna() & (samples.date.dt.year >= 2012)
    hr = samples.hour.fillna(0).astype(float).to_numpy()
    k_utc = pos([pd.Timestamp(x).tz_localize('UTC') + pd.Timedelta(hours=h) for x, h in zip(d, hr)])
    k_loc = pos([lst_to_utc(x, lon, h) for x, h in zip(d, hr)])
    for c in ('1h', '10h', '100h'):
        a = H['nelson']['m' + c].to_numpy()
        rows[f'nelson_{c}_hour_as_utc'] = np.where(timed & (k_utc >= 0), a[np.maximum(k_utc, 0)], np.nan)
        rows[f'nelson_{c}_hour_as_local'] = np.where(timed & (k_loc >= 0), a[np.maximum(k_loc, 0)], np.nan)
    rows['local_solar_hour_if_utc'] = np.where(timed, (hr + lon / 15.0) % 24.0, np.nan)
    return pd.DataFrame(rows, index=samples.index)


def season(month):
    return np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8])],
                     ['DJF', 'MAM', 'JJA'], 'SON')


def compare(df, cls, by=None):
    """FireSim (at 13 LST, and its daily mean) and gridMET fm100 against the sticks of one class, overall or by a
    column."""
    x = df[df.cls == cls]
    cols = {'firesim': f'nelson_{cls}_13lst', 'firesim_daily_mean': f'nelson_{cls}_mean', 'gridmet_fm100': 'fm100'}
    if by is None:
        return {k: stats(x[c], x.value) for k, c in cols.items()}
    return {str(g): {k: stats(v[c], v.value) for k, c in cols.items()} for g, v in x.groupby(by, observed=True)
            if len(v) >= 20}


# ------------------------------------------------------------------------------------------------ main
def load():
    d = pd.read_parquet(F.SAMPLES)
    gm = {}
    for fn in sorted(os.listdir(F.GRIDMET)):
        if fn.startswith('gridmet_') and fn.endswith('.parquet'):
            gm[int(fn[8:12])] = pd.read_parquet(f'{F.GRIDMET}/{fn}')
    return d, gm


def _site_job(args):
    sid, lat, lon, S, daily_by_year, non_exam = args
    gm_years = set(daily_by_year)
    out = []
    for y, start, drop in run_plan(S, gm_years, non_exam):
        if y not in gm_years:
            continue
        yrs = [yy for yy in (y - 1, y) if yy in gm_years and pd.Timestamp(yy, 12, 31) >= start]
        daily = pd.concat([daily_by_year[yy] for yy in yrs]).set_index('date').sort_index()
        daily = daily[daily.index >= start]
        if daily.isna().any().any() or len(daily) < SPINUP_DAYS:
            continue
        Sy = S[S.date.dt.year == y]
        Sy = Sy[(Sy.date >= drop) & (Sy.date <= daily.index[-1])]
        if not len(Sy):
            continue
        H = firesim_hourly(daily, lat, lon)
        v = sample_values(H, Sy, lon)
        g = daily.reindex(Sy.date)
        v['fm100'] = g.fm100.to_numpy()
        v['nelson_100h_daymean_on_date'] = v['nelson_100h_mean']
        pr = daily.pr.rolling(3, min_periods=1).sum().reindex(Sy.date).to_numpy()
        v['rain_3d_mm'] = pr
        out.append(pd.concat([Sy, v], axis=1))
    return out


def main():
    from _common import write, OUT
    t_start = time.time()
    if not (os.path.exists(F.SAMPLES) and os.path.isdir(F.GRIDMET)):
        print('no FEMS data: run data/scripts/fetch_fems.py and data/scripts/fetch_gridmet_fems.py first')
        return 2
    d, gm = load()
    non_exam = set(F.non_exam_years())
    d = d[d.cls.isin(CLASSES)]
    kept, _ = F.split_filter(d)                                            # the split rule, first
    counts = {}
    for c in CLASSES:
        x = kept[kept.cls == c]
        counts[c] = dict(fems_total=int((d.cls == c).sum()), dropped_exam_years=int((d.cls == c).sum() - len(x)))
        counts[c].update({f'dropped_{k}': v for k, v in qc(x)[1].items()})
    kept, _ = qc(kept)
    sites = kept.groupby('site_id')[['lat', 'lon']].first()
    daily = {}
    for y, g in gm.items():
        for sid, gg in g.groupby('site_id'):
            daily.setdefault(sid, {})[y] = gg.drop(columns='site_id')
    jobs = [(sid, float(r.lat), float(r.lon), kept[kept.site_id == sid], daily.get(sid, {}), non_exam)
            for sid, r in sites.iterrows() if sid in daily]
    print(f'{len(kept):,} samples after split and QC at {len(sites)} sites; {len(jobs)} sites with gridMET', flush=True)
    rows = []
    workers = int(os.environ.get('FEMS_WORKERS', '4'))
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            for i, r in enumerate(ex.map(_site_job, jobs, chunksize=2)):
                rows += r
                if i % 50 == 0:
                    print(f'site {i}/{len(jobs)} {time.time() - t_start:.0f} s', flush=True)
    else:
        for j in jobs:
            rows += _site_job(j)
    D = pd.concat(rows, ignore_index=True)
    D = D[D.nelson_10h_13lst.notna() & D.fm100.notna()].copy()
    for c in CLASSES:
        x = D[D.cls == c]
        counts[c]['after_split_and_qc'] = int((kept.cls == c).sum())
        counts[c]['dropped_spinup_or_no_weather'] = counts[c]['after_split_and_qc'] - len(x)
        counts[c]['used'] = int(len(x))
        counts[c]['sites'] = int(x.site_id.nunique())
        counts[c]['site_days'] = int(x[['site_id', 'date']].drop_duplicates().shape[0])
        counts[c]['years'] = sorted(int(v) for v in x.date.dt.year.unique())
    D['season'] = season(D.date.dt.month.to_numpy())
    D['period'] = np.where(D.date.dt.year <= 2011, '1995-2011', '2025-2026')
    rm = region_map()
    D['region'] = D.state.map(lambda s: rm.get(STATES.get(str(s).replace(' ', ''), ''), 'other'))
    D['stick_level'] = pd.cut(D.value, [0, 6, 10, 15, 100], right=False, labels=['<6', '6-10', '10-15', '>=15'])
    D['rain_3d'] = np.where(D.rain_3d_mm > 0.5, 'rain in 3 days', 'dry 3 days')
    D['method_group'] = np.where(D.method.eq('Gravimetric'), 'gravimetric', 'not stated (legacy NFMD)')
    os.makedirs(OUT, exist_ok=True)
    D.to_parquet(os.path.join(OUT, 'fems_moisture_samples.parquet'))

    res = dict(
        what='Dead fuel moisture vs FEMS gravimetric field samples (10-h sticks first): FireSim Nelson (gridMET '
             'daily forcing, hourly by firesim.weather.hourly_from_daily) and gridMET NFDRS fm100',
        units='moisture, % of dry weight; bias, MAE, RMSE in percentage points; bias = model - stick',
        split_rule='non-exam years only: samples dated 1995-2011 or 2025-2026; every 2012-2024 sample dropped (the '
                   'fire exams cover every CONUS region in 2012-2024: FEDS fires, FireSize ignitions 2012-2020, '
                   'Globe-LFMC exam samples 2012-2022). Exam years from splits.json: ' + str(F.exam_years()),
        forcing='gridMET daily tmmn, tmmx, rmin, rmax, vs, pr, srad at the site cell -> hourly_from_daily -> '
                'dead_moisture (FireSim defaults). moisture_real.json used hourly HRRR at dev fires instead.',
        fm100_note='gridMET has no 10-h product; fm100 is the NFDRS-1978 100-h moisture (about 10x slower than a '
                   '10-h stick)',
        time_of_day='FireSim taken at 13:00 local solar time on the sample date (NFDRS observation time); '
                    'pre-2012 samples have no time; 2025-26 hours are ambiguous (see by_stated_hour)',
        qc=f'drop Moisture Probe readings and values outside {QC_RANGE[0]}-{QC_RANGE[1]} %; spin-up '
           f'{SPINUP_DAYS} days inside the same non-exam block',
        counts=counts,
        headline={c: compare(D, c) for c in CLASSES},
        firesim_100h_vs_gridmet_fm100_on_10h_sample_days=stats(D[D.cls == '10h'].nelson_100h_daymean_on_date,
                                                               D[D.cls == '10h'].fm100),
        firesim_100h_vs_gridmet_fm100_by_fm100_level={
            str(g): stats(v.nelson_100h_daymean_on_date, v.fm100)
            for g, v in D[D.cls == '10h'].groupby(pd.cut(D[D.cls == '10h'].fm100, [0, 6, 9, 12, 100], right=False,
                                                         labels=['<6', '6-9', '9-12', '>=12']), observed=True)},
        closer_to_stick={c: dict(firesim=_r(float((np.abs(D[D.cls == c][f'nelson_{c}_13lst'] - D[D.cls == c].value)
                                                    < np.abs(D[D.cls == c].fm100 - D[D.cls == c].value)).mean())))
                         for c in CLASSES},
        firesim_10h_by_time_of_day={k: stats(D[D.cls == '10h'][f'nelson_10h_{k}'], D[D.cls == '10h'].value)
                                    for k in ('min', '13lst', 'mean', 'max')},
        firesim_10h_bias_and_rmse_by_lst_hour={
            'lst_hour': list(range(24)),
            'bias': [stats(D[D.cls == '10h'][f'nelson_10h_lst{h:02d}'], D[D.cls == '10h'].value)['bias']
                     for h in range(24)],
            'rmse': [stats(D[D.cls == '10h'][f'nelson_10h_lst{h:02d}'], D[D.cls == '10h'].value)['rmse']
                     for h in range(24)]},
        firesim_variants_10h={k: stats(D[D.cls == '10h'][f'{k}_10h_13lst'], D[D.cls == '10h'].value)
                              for k in VARIANTS},
        by_season={c: compare(D, c, 'season') for c in CLASSES},
        by_period={c: compare(D, c, 'period') for c in CLASSES},
        by_region={c: compare(D, c, 'region') for c in ('10h', '100h')},
        by_stick_level_note='binned on the stick value itself: regression to the mean lifts both models in the '
                            'dry bins and lowers them in the wet ones; compare the models within a bin, not across',
        by_stick_level={c: compare(D, c, 'stick_level') for c in ('10h', '100h')},
        by_rain={c: compare(D, c, 'rain_3d') for c in ('10h', '100h')},
        by_method={'10h': compare(D, '10h', 'method_group')},
    )
    T = D[(D.cls == '10h') & D.nelson_10h_hour_as_utc.notna()].copy()
    if len(T):
        T['lsh_bin'] = pd.cut(T.local_solar_hour_if_utc, [0, 6, 10, 14, 18, 22, 24], right=False,
                              labels=['00-06', '06-10', '10-14', '14-18', '18-22', '22-24'])
        res['by_stated_hour'] = dict(
            note='2025-26 10-h samples that state an hour; FEMS says UTC. If the hour is UTC, local solar hour is '
                 'hour + lon/15; if it is a local clock time entered under a UTC setting, it is the hour itself. '
                 'Read as UTC, the 12-13Z peak falls at about 05 LST, an unlikely time for field crews, so neither '
                 'reading holds for every record',
            n=int(len(T)), stated_hours=T.hour.astype(int).value_counts().sort_index().to_dict(),
            firesim_at_hour_read_as_utc=stats(T.nelson_10h_hour_as_utc, T.value),
            firesim_at_hour_read_as_local=stats(T.nelson_10h_hour_as_local, T.value),
            firesim_at_13lst_same_samples=stats(T.nelson_10h_13lst, T.value),
            gridmet_fm100_same_samples=stats(T.fm100, T.value),
            by_local_solar_hour_if_utc={str(g): dict(firesim=stats(v.nelson_10h_hour_as_utc, v.value),
                                                     gridmet_fm100=stats(v.fm100, v.value))
                                        for g, v in T.groupby('lsh_bin', observed=True) if len(v) >= 20})
    x = D[D.cls == '10h']
    b = float((x.nelson_10h_13lst - x.value).mean())
    clim = x.groupby(x.date.dt.month).value.transform('mean')
    res['offset_diagnostic_10h'] = dict(
        note='not a fit for use: the constant that would remove the 10-h bias, and what remains; and, for scale, '
             'the RMSE of guessing each stick by the mean of all sticks in its calendar month (in sample)',
        add_to_firesim=_r(-b), rmse_after=_r(float(np.sqrt(((x.nelson_10h_13lst - b - x.value) ** 2).mean()))),
        rmse_monthly_stick_mean_in_sample=_r(float(np.sqrt(((clim - x.value) ** 2).mean()))))
    res['wall_s'] = round(time.time() - t_start, 1)
    write('fems_moisture.json', res)
    h = res['headline']['10h']
    print('10-h: FireSim bias %.2f rmse %.2f | fm100 bias %.2f rmse %.2f | n %d' % (
        h['firesim']['bias'], h['firesim']['rmse'], h['gridmet_fm100']['bias'], h['gridmet_fm100']['rmse'],
        h['firesim']['n']))
    return 0


def region_map():
    return json.load(open(F.SPLITS))['meta']['region_map']


if __name__ == '__main__':
    sys.exit(main())
