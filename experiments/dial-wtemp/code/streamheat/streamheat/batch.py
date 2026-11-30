"""Batch mode: many thermal parameter sets on one basin's hydrology in one numba call (calibration, ensembles)."""
import numpy as np
import pandas as pd

from . import core
from ._ws import ws
from .simulate import (resolve_thermal, split_params, met_for, inflow_temperatures, kernel_params, _heat_window)


def prepare_hydro(spec, forcing, start=None, end=None, model='hbv', snow='degree_day', routing='uh',
                  heat_spinup=365, hydro_params=None):
    """Run WaterSim once over the heat window (with warm-up) and the meteorology; reuse with simulate_batch."""
    fdf, fmeta = ws.forcing.as_frame(forcing)
    s, e, s0, cyclic = _heat_window(fdf.index, start, end, heat_spinup)
    hout = ws.simulate(spec, (fdf, fmeta), str(s0.date()), str(e.date()), model=model, snow=snow, routing=routing,
                       params=hydro_params, labels=False)
    met = met_for(hout, (fdf, fmeta))
    return {'hydro': hout, 'met': met, 's': s, 'e': e, 's0': s0, 'cyclic': cyclic, 'model': model,
            'spec': spec}


def simulate_batch(prep, params_list, discharge='sim', q_obs=None, outputs=('Tw',)):
    """prep from prepare_hydro(); params_list: list of flat thermal-parameter dicts (missing -> spec/defaults).
    Returns {'Tw': (N, T) day-mean water temperature on the reported window, 'index': dates, optional 'T_in'}."""
    hout, met = prep['hydro'], prep['met']
    ts_h = hout['ts']
    Q = ts_h['Q_m3s'].values.astype(float).copy()
    if discharge == 'obs':
        qo = pd.Series(q_obs).reindex(ts_h.index).values.astype(float)
        ok = np.isfinite(qo) & (qo >= 0)
        Q[ok] = qo[ok]
    length_m = float(hout['channel']['length_km']) * 1000.0
    N, Tn = len(params_list), len(Q)
    Tin = np.zeros((N, Tn))
    Tdp = np.zeros((N, Tn))
    P = np.zeros((N, len(core.KP)))
    cache = {}
    ccache = prep.setdefault('_inflow_cache', {})
    for i, p in enumerate(params_list):
        th_p, hy = split_params(p)
        if hy:
            raise ValueError(f'simulate_batch varies thermal parameters only; got {sorted(hy)}')
        th, _ = resolve_thermal(prep['spec'], th_p, prep['model'])
        key = tuple(th[k] for k in ('GW_DEPTH', 'GW_OFFSET', 'SOIL_DEPTH', 'MELT_T', 'TAU_QUICK', 'TAU_INTER',
                                    'GW_SHARE', 'W_ADV', 'TAU_GW'))
        if key not in cache:
            cache[key] = inflow_temperatures(ts_h, met, th, ts_h.index, cache=ccache)
        T = cache[key]
        Tin[i], Tdp[i] = T['T_in'], T['T_gw']
        qref = float(th.get('QREF') or max(np.nanmean(Q), 1e-4))
        P[i] = kernel_params(th, length_m, qref)
    Qk = np.maximum(np.repeat(Q[None], N, 0), 1e-4 * P[:, 5:6])
    state = None
    if prep['cyclic']:
        n1 = min(365, Tn)
        r0 = core.run(Qk[:, :n1], Tin[:, :n1], Tdp[:, :n1], {k: met[k][:n1] for k in met}, P)
        state = r0['state']
    r = core.run(Qk, Tin, Tdp, met, P, state=state)
    i0 = int(np.searchsorted(ts_h.index.values, np.datetime64(prep['s'])))
    out = {'Tw': r['Tmean'][:, i0:], 'index': ts_h.index[i0:]}
    if 'T_in' in outputs:
        out['T_in'] = Tin[:, i0:]
    return out
