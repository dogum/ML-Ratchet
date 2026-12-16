"""Water-forcing dev check (11 Dec 2026): CAMELS Daymet and NLDAS against ERA5-Land on DEV basins, NON-exam years.

Nothing here reads an exam basin or an exam window. Every statistic is computed on the 52 dev basins of
shared/water/data/proc/splits.json (camels_us.dev) and on water years 1981-1988 and 2000-2014 only. Both exam windows
and their spin-up years (1988-10-01..1999-09-30 and 2014-10-01..2023-09-30) are masked out before anything is
computed, and the script asserts that.

    ML_RATCHET_WATER=<data root> python -I experiments/water-forcing/dev_check.py
Needs the Caravan stage (data/proc/caravan/camels), the attributes (build_attributes.py) and the CAMELS forcing
(data/scripts/fetch_camels_forcing.py). Writes experiments/water-forcing/results/dev_check.json and
dev_check_basins.csv (per dev basin; no time series). numpy, scipy, pandas; numba is not needed.

Parts:
 1. Coverage: dev basins with a file per source; missing days in the windows.
 2. Forcing against ERA5-Land, per dev basin: mean precipitation ratio; T_mean, T_min and T_max bias; vapour
    pressure, net shortwave and PET ratios; daily precipitation correlation at lags -1, 0, +1 days.
 3. Runoff ratio (mean observed Caravan/CAMELS flow over mean P, days with flow) under each forcing; count > 1.
 4. Decadal drift: log ratio of mean P in WY2000-2008 to WY1981-1988 under each forcing, and the drift of the
    runoff ratio it implies (observed flow drift minus P drift).
 5. PET method: Caravan's FAO-56 PM re-implemented (watersim.camels_forcing.pet_fao56_caravan) on ERA5-Land's own
    daily inputs must reproduce Caravan's PET column; then the effect of each method change a swap could bring
    (pressure from elevation; net longwave from FAO-56 eq. 39 instead of ERA5-Land; wind 2 m/s) on ERA5-Land inputs,
    and the PET ratio of each source with the default (ERA5-Land) and the FAO-56 net longwave.
 6. Model input pipelines on 5 dev basins (fixed draw, seed 20261211), no scoring: FlowCast (released numpy module)
    predicts WY2001-2008 from each forcing; BasinDetective (released numpy module) reads WY2000-2008 forcing and
    flow and predicts the change to WY1981-1988; GR4J+snow (WaterData's baseline code, run without numba) simulates
    WY2000-2008 with a fixed parameter set. Checked: inputs produced, outputs finite, ranges sane.
"""
import json
import os
import sys
import time
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WATER_CODE = os.path.join(REPO, 'shared', 'water')
sys.path[:0] = [WATER_CODE, os.path.join(WATER_CODE, 'watersim')]
import waterdata as wd                                     # noqa: E402
from watersim import camels_forcing as cf                  # noqa: E402
from watersim.pet import net_radiation, pressure_kpa       # noqa: E402

OUT = os.path.join(HERE, 'results')
SOURCES = ('daymet', 'nldas')
WIN_A = ('1980-10-01', '1988-09-30')                       # WY1981-1988
WIN_B = ('1999-10-01', '2014-09-30')                       # WY2000-2014
DRIFT_EARLY, DRIFT_LATE = WIN_A, ('1999-10-01', '2008-09-30')   # WY1981-88 vs WY2000-08
FORBIDDEN = [('1988-10-01', '1999-09-30'), ('2014-10-01', '2023-09-30')]   # exam windows with their spin-up years
SEED = 20261211


def dev_ids():
    sp = json.load(open(os.path.join(WATER_CODE, 'data', 'proc', 'splits.json')))['camels_us']
    dev, exam = list(sp['dev']), set(sp['exam'])
    assert len(dev) == 52 and not set(dev) & exam
    return dev


def allowed_index(idx):
    """Boolean mask of the days this script may look at (WY1981-1988 and WY2000-2014)."""
    m = ((idx >= WIN_A[0]) & (idx <= WIN_A[1])) | ((idx >= WIN_B[0]) & (idx <= WIN_B[1]))
    for a, b in FORBIDDEN:
        assert not (m & (idx >= a) & (idx <= b)).any(), 'exam window in the mask'
    return m


def clip(df):
    out = df.loc[allowed_index(df.index)]
    for a, b in FORBIDDEN:
        assert not ((out.index >= a) & (out.index <= b)).any()
    return out


def dewpoint_from_vp(vp_pa):
    """Invert Caravan's vapour pressure (Alduchov-Eskridge Magnus, fetch_caravan.convert) to the daily dewpoint."""
    x = np.log(np.asarray(vp_pa, float) / 610.94)
    return 243.04 * x / (17.625 - x)


def caravan_pet_from_era5(e, z, lat):
    """Caravan's PET recomputed from ERA5-Land daily means (its own inputs) and two method variants."""
    T = e['T_mean'].to_numpy(float)
    td = dewpoint_from_vp(e['vp'])
    ea = 0.6108 * np.exp(17.27 * td / (td + 237.3))
    u2 = e['wind'].to_numpy(float) * cf.WIND_2M_FACTOR
    rn_era5 = (e['SRAD'].to_numpy(float) + e['LRAD_net'].to_numpy(float)) * 0.0864
    p = e['pressure'].to_numpy(float)
    same = cf.pet_fao56_caravan(T, ea, rn_era5, u2, p)
    p_elev = cf.pet_fao56_caravan(T, ea, rn_era5, u2, np.full_like(T, pressure_kpa(z)))
    # Rn by the FAO-56 route the swap uses: incoming SW estimated as net / 0.77, net LW from eq. 39
    rs_in = e['SRAD'].to_numpy(float) / (1 - cf.ALBEDO)
    rn_fao = net_radiation(e['T_max'].to_numpy(float), e['T_min'].to_numpy(float), rs_in, ea * 1000.0,
                           lat, e.index.dayofyear.to_numpy(), z)
    rn_route = cf.pet_fao56_caravan(T, ea, rn_fao, u2, p)
    wind2 = cf.pet_fao56_caravan(T, ea, rn_era5, np.full_like(T, 2.0), p)
    return same, p_elev, rn_route, wind2



def lagcorr(a, b, lag):
    """Pearson r of a(t) and b(t + lag), on days where both exist."""
    b2 = b.shift(-lag)
    ok = a.notna() & b2.notna()
    return float(np.corrcoef(a[ok], b2[ok])[0, 1])


def basin_stats(b):
    e_all = wd.forcing(b)                                   # ERA5-Land with extras (pressure, LRAD_net)
    q_all = wd.streamflow(b, 'caravan').Q_mm
    sp = wd.spec(b)
    e = clip(e_all.loc['1980-01-01':'2014-12-31'])
    q = clip(q_all.loc['1980-01-01':'2014-12-31']).reindex(e.index)
    r = {'basin': b, 'huc2': str(wd.attributes('camels').loc[b, 'huc2']), 'area_km2': sp['area_km2'],
         'elev_m': sp['elev_mean_m'], 'n_days': int(len(e)), 'n_q': int(q.notna().sum())}
    src = {}
    for s in SOURCES:
        try:
            f = cf.forcing(b, source=s, era5=e_all, extras=True)
        except FileNotFoundError:
            r[f'{s}_file'] = False
            continue
        r[f'{s}_file'] = True
        f = clip(f).reindex(e.index)
        f_fao = clip(cf.forcing(b, source=s, era5=e_all, lw='fao56')).reindex(e.index)
        r[f'{s}_PET_ratio_lw_fao56'] = float(f_fao['PET'].mean() / e['PET'].mean())
        r[f'{s}_missing_days'] = int(f['P'].isna().sum())
        src[s] = f
        raw, head = cf.read_raw(b, s)
        rr = clip(raw)
        r[f'{s}_has_dtr'] = cf.has_dtr(rr)
        r[f'{s}_swe_nonzero_days'] = int((rr['swe'] != 0).sum())
        r[f'{s}_header_elev_m'] = head['elev_m']
        r[f'{s}_header_area_km2'] = head['area_m2'] / 1e6
    # 2. forcing vs ERA5-Land
    pe = e['P']
    for s, f in src.items():
        r[f'{s}_P_ratio'] = float(f['P'].mean() / pe.mean())
        r[f'{s}_Tmean_bias'] = float((f['T_mean'] - e['T_mean']).mean())
        r[f'{s}_Tmin_bias'] = float((f['T_min'] - e['T_min']).mean())
        r[f'{s}_Tmax_bias'] = float((f['T_max'] - e['T_max']).mean())
        r[f'{s}_vp_ratio'] = float(f['vp'].mean() / e['vp'].mean())
        r[f'{s}_SRADnet_ratio'] = float(f['SRAD'].mean() / e['SRAD'].mean())
        r[f'{s}_PET_ratio'] = float(f['PET'].mean() / e['PET'].mean())
        for lag in (-1, 0, 1):
            r[f'{s}_Pcorr_lag{lag:+d}'] = lagcorr(pe, f['P'], lag)
        r[f'{s}_wetday_frac'] = float((f['P'] >= 1.0).mean())
        djf = f.index.month.isin([12, 1, 2])
        jja = f.index.month.isin([6, 7, 8])
        r[f'{s}_P_ratio_DJF'] = float(f['P'][djf].mean() / max(pe[djf].mean(), 1e-6))
        r[f'{s}_P_ratio_JJA'] = float(f['P'][jja].mean() / max(pe[jja].mean(), 1e-6))
    r['era5land_wetday_frac'] = float((pe >= 1.0).mean())
    r['frac_snow_era5'] = float(pe[e['T_mean'] < 0].sum() / max(pe.sum(), 1e-6))
    # 3. runoff ratio on days with flow
    ok = q.notna()
    for s, P in [('era5land', pe)] + [(k, v['P']) for k, v in src.items()]:
        r[f'{s}_RR'] = float(q[ok].mean() / P[ok].mean())
    # 4. decadal drift (WY2000-08 over WY1981-88), P and the implied runoff-ratio drift
    early = (e.index >= DRIFT_EARLY[0]) & (e.index <= DRIFT_EARLY[1])
    late = (e.index >= DRIFT_LATE[0]) & (e.index <= DRIFT_LATE[1])
    qe, ql = q[early & ok.values].mean(), q[late & ok.values].mean()
    r['Q_drift_log'] = float(np.log(ql / qe)) if qe > 0 and ql > 0 else np.nan
    for s, f in [('era5land', e)] + list(src.items()):
        d = float(np.log(f['P'][late].mean() / f['P'][early].mean()))
        r[f'{s}_P_drift_log'] = d
        r[f'{s}_T_drift'] = float(f['T_mean'][late].mean() - f['T_mean'][early].mean())
        r[f'{s}_RR_drift_log'] = r['Q_drift_log'] - d if np.isfinite(r['Q_drift_log']) else np.nan
    # 5. PET method
    same, p_elev, rn_route, wind2 = caravan_pet_from_era5(e, sp['elev_mean_m'], sp['lat'])
    car = e['PET'].to_numpy(float)
    big = car > 0.5
    r['pet_reimpl_max_abs_mm'] = float(np.nanmax(np.abs(same - car)))
    r['pet_reimpl_median_rel'] = float(np.nanmedian(np.abs(same[big] - car[big]) / car[big]))
    r['pet_pressure_from_elev_ratio'] = float(np.nanmean(p_elev) / np.nanmean(car))
    r['pet_rn_fao_route_ratio'] = float(np.nanmean(rn_route) / np.nanmean(car))
    r['pet_wind2_ratio'] = float(np.nanmean(wind2) / np.nanmean(car))
    r['era5_pressure_minus_elev_kpa'] = float(e['pressure'].mean() - pressure_kpa(sp['elev_mean_m']))
    return r


def gr4j_without_numba():
    """WaterData's GR4J+snow (waterdata/models.py) imported with a pass-through numba stub (same code, slow)."""
    if 'numba' not in sys.modules:
        try:
            import numba  # noqa: F401
        except ImportError:
            stub = types.ModuleType('numba')
            stub.njit = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
            stub.jit = stub.njit
            sys.modules['numba'] = stub
    from waterdata.models import gr4j_snow
    return gr4j_snow


def pipelines(ids):
    """Model input pipelines on a few dev basins, each forcing; no truth is read except the gauged input flow of
    WY2000-2008 that BasinDetective reads as input. Returns per basin and source: input ranges and output checks."""
    sys.path.insert(0, os.path.join(REPO, 'models', 'flowcast'))
    sys.path.insert(0, os.path.join(REPO, 'models', 'basindetective'))
    import flowcast as fcm
    import basindetective as bd
    gr4j_snow = gr4j_without_numba()
    fc, det = fcm.FlowCast(), bd.load()
    theta = [350.0, 0.0, 90.0, 1.7, 0.0, 3.0]                 # a fixed, typical GR4J+snow parameter set
    rows = []
    for b in ids:
        era5 = wd.forcing(b)
        sp = wd.spec(b)
        q = wd.streamflow(b, 'caravan').Q_mm
        for s in ('era5land',) + SOURCES:
            get = (lambda a, z: era5.loc[a:z, wd.CONTRACT_FORCING]) if s == 'era5land' else \
                (lambda a, z, s=s: cf.forcing(b, a, z, source=s, era5=era5))
            row = {'basin': b, 'source': s}
            # FlowCast: WY2001-2008 from forcing 1999-10-01..2008-10-01
            f = get('1999-10-01', '2008-10-01')
            assert allowed_index(f.index).all()
            t0 = time.time()
            out = fc.predict(f, sp, '2000-10-01', '2008-09-30')
            row['fc_seconds'] = round(time.time() - t0, 2)
            qs = out[['q05', 'q25', 'q50', 'q75', 'q95']].to_numpy()
            row['fc_finite'] = bool(np.isfinite(out[['Q', 'q05', 'q95']].to_numpy()).all())
            row['fc_nonneg'] = bool((out['Q'] >= 0).all())
            row['fc_quantiles_ordered'] = bool((np.diff(qs, axis=1) >= -1e-6).all())
            row['fc_Q_over_P'] = float(out['Q'].mean() / f.loc['2000-10-01':'2008-09-30', 'P'].mean())
            c = fcm.climate_stats(f.loc['2000-10-01':'2008-09-30', 'P'], f.loc['2000-10-01':'2008-09-30', 'PET'],
                                  f.loc['2000-10-01':'2008-09-30', 'T_mean'])
            row.update({f'fc_static_{k}': round(v, 4) for k, v in c.items()})
            for col in fcm.DYN:
                row[f'in_{col}_min'] = float(f[col].min())
                row[f'in_{col}_max'] = float(f[col].max())
            # BasinDetective: gauged WY2000-2008 (forcing + flow) -> target WY1981-1988 (forcing only)
            cal = get('1999-10-01', '2008-09-30')[['P', 'T_mean', 'PET']]
            tgt = get('1980-10-01', '1988-09-30')[['P', 'T_mean', 'PET']]
            assert allowed_index(cal.index).all() and allowed_index(tgt.index).all()
            res = bd.predict(det, cal, q.reindex(cal.index).to_numpy(), tgt)
            ch = {k: v['mean'] for k, v in res['changes'].items()}
            row['bd_finite'] = bool(np.isfinite(list(ch.values())).all())
            row['bd_d_logq'] = float(ch['d_logq'])
            row['bd_precip_multiplier'] = float(res['hidden']['precip_multiplier'])
            row['bd_p_regulated'] = float(res['regulation']['p_regulated'])
            # GR4J+snow (WaterData baseline code), fixed parameters, WY2000-2008 after a one-year spin-up
            g = get('1998-10-01', '2008-09-30')
            assert allowed_index(g.loc['1999-10-01':].index).all()
            sim = gr4j_snow(theta, g['P'].to_numpy(), g['T_mean'].to_numpy(), g['PET'].to_numpy())
            row['gr4j_finite'] = bool(np.isfinite(sim).all())
            row['gr4j_Q_over_P'] = float(np.mean(sim[365:]) / g['P'].iloc[365:].mean())
            rows.append(row)
    return rows


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {'median': float(np.median(x)), 'p10': float(np.percentile(x, 10)), 'p90': float(np.percentile(x, 90)),
            'min': float(x.min()), 'max': float(x.max()), 'n': int(len(x))}


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    ids = dev_ids()
    rows = [basin_stats(b) for b in ids]
    d = pd.DataFrame(rows).set_index('basin')
    S = {'what': 'Water-forcing dev check: CAMELS v1.2 basin-mean Daymet and NLDAS against ERA5-Land (Caravan v1.6) on '
                 'the 52 dev basins of splits.json, water years 1981-1988 and 2000-2014 only (exam windows and their '
                 'spin-up years masked out). Ratios are source / ERA5-Land of the mean over those days; biases are '
                 'source - ERA5-Land; distributions are over dev basins.',
         'run': time.strftime('%Y-%m-%d %H:%M'), 'n_dev': len(ids), 'windows': [WIN_A, WIN_B],
         'masked': FORBIDDEN, 'coverage': {}, 'forcing': {}, 'runoff_ratio_gt_1': {}, 'drift': {}, 'pet_method': {}}
    for s in SOURCES:
        have = d[f'{s}_file']
        S['coverage'][s] = {'dev_basins_with_file': int(have.sum()),
                            'missing_days_in_windows': int(d.loc[have, f'{s}_missing_days'].sum()),
                            'files_with_diurnal_range': int(d.loc[have, f'{s}_has_dtr'].sum()),
                            'files_with_nonzero_swe': int((d.loc[have, f'{s}_swe_nonzero_days'] > 0).sum()),
                            'all_camels_basins_with_file': len(set(cf.available(s)) & set(wd.basins('camels')))}
        k = {}
        for name in ('P_ratio', 'P_ratio_DJF', 'P_ratio_JJA', 'Tmean_bias', 'Tmin_bias', 'Tmax_bias', 'vp_ratio',
                     'SRADnet_ratio', 'PET_ratio', 'PET_ratio_lw_fao56', 'Pcorr_lag-1', 'Pcorr_lag+0', 'Pcorr_lag+1', 'wetday_frac'):
            k[name] = med(d[f'{s}_{name}'])
        k['best_P_lag_counts'] = d[[f'{s}_Pcorr_lag-1', f'{s}_Pcorr_lag+0', f'{s}_Pcorr_lag+1']].idxmax(axis=1) \
            .str.replace(f'{s}_Pcorr_lag', '').value_counts().to_dict()
        k['P_ratio_by_huc2'] = d.groupby('huc2')[f'{s}_P_ratio'].median().round(3).to_dict()
        S['forcing'][s] = k
    S['forcing']['era5land_wetday_frac'] = med(d['era5land_wetday_frac'])
    for s in ('era5land',) + SOURCES:
        rr = d[f'{s}_RR']
        S['runoff_ratio_gt_1'][s] = {'count': int((rr > 1).sum()), 'of': int(rr.notna().sum()),
                                     'basins': sorted(rr[rr > 1].index.tolist()), 'median_RR': float(rr.median()),
                                     'max_RR': float(rr.max())}
        S['drift'][s] = {'P_drift_log_WY2000_08_vs_WY1981_88': med(d[f'{s}_P_drift_log']),
                         'T_drift_C': med(d[f'{s}_T_drift']),
                         'RR_drift_log': med(d[f'{s}_RR_drift_log']),
                         'median_abs_RR_drift_log': float(np.nanmedian(np.abs(d[f'{s}_RR_drift_log'])))}
    S['drift']['Q_drift_log'] = med(d['Q_drift_log'])
    for s in SOURCES:
        S['drift'][f'era5land_minus_{s}_P_drift_log'] = med(d['era5land_P_drift_log'] - d[f'{s}_P_drift_log'])
    S['pet_method'] = {'reimpl_max_abs_mm_per_day': float(d.pet_reimpl_max_abs_mm.max()),
                       'reimpl_median_rel': med(d.pet_reimpl_median_rel),
                       'pressure_from_elevation_ratio': med(d.pet_pressure_from_elev_ratio),
                       'rn_fao56_route_ratio': med(d.pet_rn_fao_route_ratio),
                       'wind_2ms_ratio': med(d.pet_wind2_ratio),
                       'era5_pressure_minus_elevation_kpa': med(d.era5_pressure_minus_elev_kpa)}
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(ids, 5, replace=False).tolist())
    p = pd.DataFrame(pipelines(pick))
    S['pipelines'] = {'basins': pick, 'all_finite': bool(p[['fc_finite', 'bd_finite', 'gr4j_finite']].all().all()),
                      'fc_nonneg': bool(p.fc_nonneg.all()), 'fc_quantiles_ordered': bool(p.fc_quantiles_ordered.all()),
                      'rows': p.round(4).to_dict(orient='records')}
    S['seconds'] = round(time.time() - t0)
    d.round(5).to_csv(os.path.join(OUT, 'dev_check_basins.csv'))
    with open(os.path.join(OUT, 'dev_check.json'), 'w') as f:
        json.dump(S, f, indent=1, default=float)
    print(json.dumps({k: S[k] for k in ('coverage', 'runoff_ratio_gt_1')}, indent=1, default=float))
    print('seconds', S['seconds'])


if __name__ == '__main__':
    main()
