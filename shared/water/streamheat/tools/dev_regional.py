"""Regional (joint) calibration of ONE thermal parameter set on the dev basins' calibration years -> the
"dev-calibrated P0" preset (streamheat/data/dev_defaults.json) and its honest leave-one-basin-out score.

  V4  5-fold cross-validation over basins (2 held out per fold, fixed seed): fit one set on the other 8 dev basins
      (calibration years), score the held-out basins' validation years (observed Q) -> the dev-calibrated physics
      on unseen basins
  V5  the all-basin fit scored on every basin's validation years (basins in-sample, years out of sample)
Objective: mean over basins of the per-basin RMSE on non-ice calibration days. Free parameters: calibrate.CAL_BOUNDS.
Resumable: one JSON per fold in streamheat/tmp/dev_regional. Results are merged into checks/dev_replay.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'vendor'))
import streamheat as sh  # noqa: E402
from streamheat import batch, calibrate, metrics  # noqa: E402
from streamheat.wtemp_rules import td as _td  # noqa: E402

td = _td()
wd = sh._ws.wd()
OUT = os.path.join(ROOT, 'tmp', 'dev_regional')
os.makedirs(OUT, exist_ok=True)
FREE = list(calibrate.CAL_BOUNDS)
sys.argv += [] if len(sys.argv) > 1 else ['all']
exec(open(os.path.join(HERE, 'dev_replay.py')).read().split("def run_basin")[0].split("td = _td()")[1]
     .replace("OUT = os.path.join(ROOT, 'tmp', 'dev_replay')", "OUT_R = os.path.join(ROOT, 'tmp', 'dev_replay')"))


def setup(g):
    f, q, lab, ice = load(g)
    cal_wy, val_wy, wy = windows(lab)
    s0 = str(pd.Timestamp(f'{min(cal_wy) - 1}-10-01').date())
    end = str(lab.index[-1].date())
    prep = batch.prepare_hydro(td.spec(g), (f, wd.forcing_meta(g)), s0, end)
    idx = prep['hydro']['ts'].index
    i0 = int(np.searchsorted(idx.values, np.datetime64(prep['s'])))
    dates = idx[i0:]
    calm = pd.Series(np.isin(wy, cal_wy) & ~ice.values, lab.index)
    o_cal = lab.where(calm).reindex(dates).values
    return {'g': g, 'prep': prep, 'q': q, 'lab': lab, 'ice': ice, 'wy': wy, 'cal_wy': cal_wy, 'val_wy': val_wy,
            'dates': dates, 'o_cal': o_cal, 'ok': np.isfinite(o_cal)}


def to_params(x):
    p = {}
    for v, k in zip(x, FREE):
        lo, hi, lg = calibrate.CAL_BOUNDS[k]
        p[k] = float(np.exp(v)) if lg else float(v)
    lo, hi, _ = calibrate.CAL_BOUNDS['GW_DEPTH']
    p['GW_DEPTH'] = float(min(max(np.exp(np.round(np.log(p['GW_DEPTH']) / 0.25) * 0.25), lo), hi))
    return p


def fit(B, seed=0, popsize=8, maxiter=30):
    bounds = [((np.log(lo), np.log(hi)) if lg else (lo, hi)) for lo, hi, lg in (calibrate.CAL_BOUNDS[k] for k in FREE)]

    def fun(X):
        X = np.atleast_2d(X.T)
        pl = [to_params(x) for x in X]
        tot = np.zeros(len(pl))
        for b in B:
            tw = batch.simulate_batch(b['prep'], pl, discharge='obs', q_obs=b['q'])['Tw']
            ok = b['ok']
            tot += np.sqrt(np.mean((tw[:, ok] - b['o_cal'][ok]) ** 2, axis=1))
        return tot / len(B)
    r = differential_evolution(fun, bounds, popsize=popsize, maxiter=maxiter, seed=seed, vectorized=True,
                               updating='deferred', polish=False, tol=1e-6)
    return to_params(r.x), float(r.fun)


def val_score(b, p):
    tw = batch.simulate_batch(b['prep'], [p], discharge='obs', q_obs=b['q'])
    sim = pd.Series(tw['Tw'][0], tw['index'])
    valm = np.isin(b['wy'], b['val_wy'])
    return score(sim, b['lab'], b['ice'], valm)


if __name__ == '__main__':
    ids = td.basins('dev')
    B = [setup(g) for g in ids]
    print('setup done', flush=True)
    perm = list(np.random.default_rng(20261128).permutation(ids))
    folds = {'all': []} | {f'k{i}': perm[2 * i:2 * i + 2] for i in range(5)}
    for fo, held in folds.items():
        p = os.path.join(OUT, f'{fo}.json')
        if os.path.exists(p):
            continue
        train = [b for b in B if b['g'] not in held]
        params, obj = fit(train) if fo == 'all' else fit(train, popsize=6, maxiter=20)
        rec = {'fold': fo, 'held_out': held, 'params': params, 'objective_mean_cal_rmse': obj,
               'val': {b['g']: val_score(b, params) for b in B}}
        json.dump(rec, open(p, 'w'), indent=1, default=float)
        print(fo, 'done', round(obj, 3), flush=True)
    fold_of = {g: fo for fo, held in folds.items() for g in held}
    # merge into dev_replay.json
    allf = json.load(open(os.path.join(OUT, 'all.json')))
    v4 = [json.load(open(os.path.join(OUT, f'{fold_of[g]}.json')))['val'][g] for g in ids]
    v5 = [allf['val'][g] for g in ids]
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checks', 'dev_replay.json')
    d = json.load(open(path))

    def med(lst, key, which='noice'):
        v = [x[which][key] for x in lst if np.isfinite(x[which][key])]
        return {'median': float(np.median(v)), 'p25': float(np.percentile(v, 25)), 'p75': float(np.percentile(v, 75)),
                'n': len(v)}
    for name, lst in (('V4_val', v4), ('V5_val', v5)):
        d['table'][name] = {k: med(lst, k) for k in ('rmse', 'nse', 'kge', 'bias')}
        d['table'][name]['rmse_all_days'] = med(lst, 'rmse', 'all')
        d['table'][name]['nse_all_days'] = med(lst, 'nse', 'all')
    for pb, a, b in zip(d['per_basin'], v4, v5):
        pb['V4_val_rmse'], pb['V4_val_nse'] = a['noice']['rmse'], a['noice']['nse']
        pb['V5_val_rmse'], pb['V5_val_nse'] = b['noice']['rmse'], b['noice']['nse']
    d['regional_params_all_dev'] = allf['params']
    d['regional_cv_params'] = {fo: json.load(open(os.path.join(OUT, f'{fo}.json')))['params'] for fo in folds if fo != 'all'}
    d['regional_cv_folds'] = {fo: held for fo, held in folds.items() if fo != 'all'}
    d['what_regional'] = __doc__.strip()
    json.dump(d, open(path, 'w'), indent=1)
    json.dump({'params': allf['params'], 'source': 'tools/dev_regional.py joint fit on B dev basins (calibration years, '
               'observed Q)', 'objective_mean_cal_rmse': allf['objective_mean_cal_rmse']},
              open(os.path.join(ROOT, 'streamheat', 'data', 'dev_defaults.json'), 'w'), indent=1)
    print(json.dumps({k: d['table'][k]['rmse']['median'] for k in d['table']}, indent=1))
