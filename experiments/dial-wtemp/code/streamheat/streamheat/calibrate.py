"""Per-basin calibration of thermal parameters on observed water temperature (hydrology fixed).

    prep = batch.prepare_hydro(spec, forcing, start, end, model='hbv')     # or with discharge='obs' below
    res  = calibrate(prep, obs_series, objective='rmse', rng=0)
    res['params'], res['score']
Differential evolution (scipy, vectorised: each generation is one numba batch call), bounds in CAL_BOUNDS.
"""
import numpy as np
from scipy.optimize import differential_evolution

from . import batch, metrics

# free parameters and calibration bounds (log-scaled where marked)
CAL_BOUNDS = {
    'SHADE': (0.0, 0.9, False),
    'WIND_FN': (0.2, 2.0, True),
    'NET': (0.3, 6.0, True),
    'VM': (0.15, 1.5, True),
    'GW_SHARE': (0.0, 1.0, False),
    'GW_DEPTH': (0.5, 25.0, True),
    'GW_OFFSET': (-1.0, 3.0, False),
    'MELT_T': (0.0, 3.0, False),
    'W_ADV': (0.0, 1.0, False),
}


def _to_params(x, names):
    p = {}
    for v, k in zip(x, names):
        lo, hi, lg = CAL_BOUNDS[k]
        p[k] = float(np.exp(v)) if lg else float(v)
    return p


def calibrate(prep, obs, free=None, objective='rmse', fixed=None, discharge='sim', q_obs=None, popsize=12,
              maxiter=40, rng=0, gw_depth_round=0.25):
    """obs: pandas Series of daily-mean water temperature (degC) on any dates; scored on the prep's reported window
    where obs is finite. objective: 'rmse' (minimised), 'nse' or 'kge' (maximised). fixed: thermal params held."""
    import pandas as pd
    free = list(free or CAL_BOUNDS)
    fixed = dict(fixed or {})
    idx = prep['hydro']['ts'].index
    i0 = int(np.searchsorted(idx.values, np.datetime64(prep['s'])))
    dates = idx[i0:]
    o = pd.Series(obs).reindex(dates).values.astype(float)
    ok = np.isfinite(o)
    if ok.sum() < 30:
        raise ValueError('fewer than 30 observed days in the calibration window')
    bounds = []
    for k in free:
        lo, hi, lg = CAL_BOUNDS[k]
        bounds.append((np.log(lo), np.log(hi)) if lg else (lo, hi))

    def score(tw):
        if objective == 'rmse':
            return np.sqrt(np.mean((tw[:, ok] - o[ok]) ** 2, axis=1))
        f = metrics.nse if objective == 'nse' else metrics.kge
        return -np.array([f(t[ok], o[ok]) for t in tw])

    def mk(x):
        p = {**fixed, **_to_params(x, free)}
        if 'GW_DEPTH' in p and gw_depth_round:          # cache the conduction kernel on a coarse log grid
            lo, hi, _ = CAL_BOUNDS['GW_DEPTH']
            g = float(np.exp(np.round(np.log(p['GW_DEPTH']) / gw_depth_round) * gw_depth_round))
            p['GW_DEPTH'] = min(max(g, lo), hi)
        return p

    def fun(X):
        X = np.atleast_2d(X.T) if X.ndim == 2 else X[None]
        tw = batch.simulate_batch(prep, [mk(x) for x in X], discharge=discharge, q_obs=q_obs)['Tw']
        return score(tw)

    r = differential_evolution(fun, bounds, popsize=popsize, maxiter=maxiter, seed=rng, vectorized=True,
                               updating='deferred', polish=False, tol=1e-6)
    best = mk(r.x)
    tw = batch.simulate_batch(prep, [best], discharge=discharge, q_obs=q_obs)['Tw'][0]
    return {'params': best, 'score': float(r.fun if objective == 'rmse' else -r.fun), 'objective': objective,
            'metrics': metrics.all_metrics(tw[ok], o[ok]), 'nfev': int(r.nfev), 'sim': pd.Series(tw, dates)}
