"""Calibrated and uncalibrated replays of StreamHeat on B's DEV basins (train years only) -> checks/dev_replay.json

Per dev basin (tempdata.dev_frame; QC'd daily water temperature, WY <= 2015):
  split the labelled water years in time: the earlier half (by labelled days) = calibration, the later half = validation
  V0  P0 physics only: WaterSim attribute-prior hydrology (HBV + degree-day), default thermal parameters, simulated Q
  V1  as V0 with observed discharge (discharge='obs')
  V2  per-basin calibrated thermal parameters (DE, RMSE on calibration years, observed Q), scored on validation years
  V3  dev-pooled prior: median of the OTHER dev basins' V2 parameters (leave-one-out), no per-basin fitting, obs Q
  V3s as V3 with simulated Q (an ungauged-discharge physics benchmark)
Scores on non-ice days (ice flag from B's QC) and on all days. Resumable: per-basin JSON in streamheat/tmp/dev_replay.
Usage: nice -n 5 python3 tools/dev_replay.py [calib|pool|summary|all]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'vendor'))
import streamheat as sh  # noqa: E402
from streamheat import batch, calibrate, metrics  # noqa: E402
from streamheat.wtemp_rules import td as _td  # noqa: E402

td = _td()
wd = sh._ws.wd()
OUT = os.path.join(ROOT, 'tmp', 'dev_replay')
CHECKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checks')
os.makedirs(OUT, exist_ok=True)
FREE = list(calibrate.CAL_BOUNDS)


def load(gid):
    w = td.wt(gid)
    lab = w['tw'].dropna()
    first = lab.index[0]
    start = max(pd.Timestamp(td.FORCING_START), first - pd.DateOffset(years=3))
    f = td.forcing(gid, str(start.date()), td.TRAIN[1])
    q = td.discharge(gid, str(start.date()), td.TRAIN[1])['Q_cms']
    ice = w['ice'].reindex(lab.index).fillna(False).astype(bool) if 'ice' in w else pd.Series(False, lab.index)
    return f, q, lab, ice


def windows(lab):
    wy = lab.index.year + (lab.index.month >= 10)
    cnt = pd.Series(1, lab.index).groupby(wy).sum().sort_index()
    cum = cnt.cumsum() / cnt.sum()
    cal_wy = list(cnt.index[cum <= 0.5]) or [cnt.index[0]]
    val_wy = [y for y in cnt.index if y not in cal_wy]
    return cal_wy, val_wy, wy


def score(sim, lab, ice, mask):
    s = sim.reindex(lab.index)
    m = mask & s.notna().values
    allm = metrics.all_metrics(s[m].values, lab[m].values)
    noice = m & ~ice.values
    return {'all': allm, 'noice': metrics.all_metrics(s[noice].values, lab[noice].values)}


def run_basin(gid):
    p = os.path.join(OUT, f'{gid}.json')
    if os.path.exists(p):
        return json.load(open(p))
    f, q, lab, ice = load(gid)
    meta = wd.forcing_meta(gid)
    spec = td.spec(gid)
    cal_wy, val_wy, wy = windows(lab)
    s0 = str(pd.Timestamp(f'{min(cal_wy) - 1}-10-01').date())
    end = str(lab.index[-1].date())
    calm = np.isin(wy, cal_wy)
    valm = np.isin(wy, val_wy)
    res = {'gid': gid, 'n_labels': int(len(lab)), 'cal_wy': [int(x) for x in cal_wy], 'val_wy': [int(x) for x in val_wy],
           'ice_frac': float(ice.mean()), 'first': str(lab.index[0].date()), 'last': end}
    fc = (f, meta)
    o0 = sh.simulate(spec, fc, s0, end, labels=False)
    o1 = sh.simulate(spec, fc, s0, end, discharge='obs', q_obs=q, labels=False, hydro=o0['hydro'])
    for k, o in (('V0', o0), ('V1', o1)):
        res[k] = {'cal': score(o['ts']['Tw'], lab, ice, calm), 'val': score(o['ts']['Tw'], lab, ice, valm),
                  'allyears': score(o['ts']['Tw'], lab, ice, np.ones(len(lab), bool))}
    # V2 calibration on calibration years (observed Q), validation later
    prep = batch.prepare_hydro(spec, fc, s0, end)
    obs_cal = lab.where(calm & ~ice.values)
    r = calibrate.calibrate(prep, obs_cal, discharge='obs', q_obs=q, rng=0, popsize=10, maxiter=30)
    tw2 = batch.simulate_batch(prep, [r['params']], discharge='obs', q_obs=q)
    sim2 = pd.Series(tw2['Tw'][0], tw2['index'])
    res['V2'] = {'params': r['params'], 'cal': score(sim2, lab, ice, calm), 'val': score(sim2, lab, ice, valm)}
    res['qref_obs'] = float(np.nanmean(q.loc[s0:end]))
    json.dump(res, open(p, 'w'), indent=1, default=float)
    return res


def pooled(rows):
    """Leave-one-out median of the other basins' calibrated parameters (log space for log-scaled ones)."""
    out = {}
    for r in rows:
        others = [x['V2']['params'] for x in rows if x['gid'] != r['gid']]
        pr = {}
        for k in FREE:
            v = np.array([o[k] for o in others])
            pr[k] = float(np.exp(np.median(np.log(v)))) if calibrate.CAL_BOUNDS[k][2] else float(np.median(v))
        out[r['gid']] = pr
    return out


def run_pool(rows):
    pri = pooled(rows)
    for r in rows:
        p = os.path.join(OUT, f'{r["gid"]}.json')
        if 'V3' in r:
            continue
        gid = r['gid']
        f, q, lab, ice = load(gid)
        meta = wd.forcing_meta(gid)
        spec = td.spec(gid)
        cal_wy, val_wy, wy = windows(lab)
        s0 = str(pd.Timestamp(f'{min(cal_wy) - 1}-10-01').date())
        end = str(lab.index[-1].date())
        valm, calm = np.isin(wy, val_wy), np.isin(wy, cal_wy)
        o3 = sh.simulate(spec, (f, meta), s0, end, params=pri[gid], discharge='obs', q_obs=q, labels=False)
        o3s = sh.simulate(spec, (f, meta), s0, end, params=pri[gid], labels=False)
        r['V3'] = {'params': pri[gid], 'val': score(o3['ts']['Tw'], lab, ice, valm),
                   'allyears': score(o3['ts']['Tw'], lab, ice, np.ones(len(lab), bool))}
        r['V3s'] = {'val': score(o3s['ts']['Tw'], lab, ice, valm),
                    'allyears': score(o3s['ts']['Tw'], lab, ice, np.ones(len(lab), bool))}
        json.dump(r, open(p, 'w'), indent=1, default=float)
    return rows


def summary(rows):
    def med(var, part, key, which='noice'):
        v = [r[var][part][which][key] for r in rows if var in r and part in r[var]]
        v = [x for x in v if x is not None and np.isfinite(x)]
        return {'median': float(np.median(v)) if v else None, 'n': len(v),
                'p25': float(np.percentile(v, 25)) if v else None, 'p75': float(np.percentile(v, 75)) if v else None}
    tab = {}
    for var, part in (('V0', 'val'), ('V1', 'val'), ('V2', 'cal'), ('V2', 'val'), ('V3', 'val'), ('V3s', 'val'),
                      ('V0', 'allyears'), ('V1', 'allyears'), ('V3', 'allyears'), ('V3s', 'allyears')):
        tab[f'{var}_{part}'] = {k: med(var, part, k) for k in ('rmse', 'nse', 'kge', 'bias')}
        tab[f'{var}_{part}']['rmse_all_days'] = med(var, part, 'rmse', 'all')
        tab[f'{var}_{part}']['nse_all_days'] = med(var, part, 'nse', 'all')
    pr = pooled(rows) if rows else {}
    allp = {k: [r['V2']['params'][k] for r in rows] for k in FREE}
    dev_prior = {k: {'median': float(np.median(v)), 'p10': float(np.percentile(v, 10)), 'p90': float(np.percentile(v, 90))}
                 for k, v in allp.items()}
    res = {'what': __doc__.strip(), 'n_basins': len(rows), 'table': tab, 'dev_calibrated_params': dev_prior,
           'per_basin': [{'gid': r['gid'], 'n_labels': r['n_labels'], 'cal_wy': r['cal_wy'], 'val_wy': r['val_wy'],
                          **{f'{v}_val_rmse': r[v]['val']['noice']['rmse'] for v in ('V0', 'V1', 'V2', 'V3', 'V3s') if v in r},
                          **{f'{v}_val_nse': r[v]['val']['noice']['nse'] for v in ('V0', 'V1', 'V2', 'V3', 'V3s') if v in r},
                          'V2_params': r['V2']['params']} for r in rows]}
    json.dump({'dev_calibrated_params': dev_prior, 'n_basins': len(rows),
               'source': 'tools/dev_replay.py V2 (per-basin DE on calibration years, observed Q), B dev basins'},
              open(os.path.join(ROOT, 'streamheat', 'data', 'dev_prior.json'), 'w'), indent=1)
    sys.path.insert(0, CHECKS)
    from _common import write
    write('dev_replay.json', res)
    return res


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    ids = td.basins('dev')
    rows = []
    for g in ids:
        try:
            rows.append(run_basin(g))
            print(g, 'done', flush=True)
        except Exception as ex:          # record and continue (e.g. too few labels)
            print(g, 'FAILED', repr(ex), flush=True)
    if what in ('pool', 'all', 'summary'):
        rows = run_pool(rows)
    if what in ('summary', 'all'):
        r = summary(rows)
        print(json.dumps(r['table'], indent=1)[:3000])
