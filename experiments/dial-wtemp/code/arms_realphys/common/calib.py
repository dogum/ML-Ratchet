"""R1 pooled calibration (agent Rb): ONE StreamHeat thermal parameter set per curve member, fitted jointly on the
member's real-train labels (read through tempdata.LabelBudget, ledger = the R1 arm folder's labels_used.json).

Why pooled: the parameters must transfer to ungauged exam basins, so a per-basin fit is useless at predict time; a
joint fit is also what StreamHeat's dev study found to be the right way to build a transferable set (README, dev
replays V4/V5: per-parameter medians of per-basin fits are worse than the defaults).

Physics = exactly physics_shared's run on the full real-train batch (spec_from_batch, observed Q, all T rows), in
StreamHeat batch mode (prepare_hydro once + simulate_batch for the population; checked equal to
physics_shared.physics_channels to 0.0 degC).
Objective: mean over the member's basins of the per-basin RMSE on the member's labelled days.
Free: SHADE, WIND_FN, NET, VM, GW_SHARE, GW_DEPTH, GW_OFFSET, MELT_T (streamheat.calibrate.CAL_BOUNDS; W_ADV held
at its default 0, the dev joint fit set it to 0.002). Differential evolution, popsize 6 (48 sets), maxiter 20, seed
= repeat index, the StreamHeat defaults in the initial population (so the fit cannot end worse than P0 on its own
objective).

usage: python3 calib.py MEMBER[,MEMBER...]       -> r1_calib_discrepancy/work/calib/<member>.json (resumable)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_lib as T  # noqa: E402
from rp import PS  # noqa: E402

FREE = ['SHADE', 'WIND_FN', 'NET', 'VM', 'GW_SHARE', 'GW_DEPTH', 'GW_OFFSET', 'MELT_T']
POP, MAXITER = 6, 20
OUT = os.path.join(T.arm_dir('r1'), 'work', 'calib', T.PS_SHA[:12])


def members_by_id():
    import bake
    return {m['id']: m for m in bake.curve_members()}


def setup(member):
    import bake
    import tempdata as td
    from streamheat import batch as SB
    lb = td.LabelBudget(member['subset'], ledger=os.path.join(T.ledger_dir('r1'), 'labels_used.json'),
                        member=member['id'])
    lab = lb.labels()
    B = []
    for g in sorted(lab):
        s = lab[g]
        if s.notna().sum() == 0:
            continue
        b = bake.real_train_batch(g)
        y = bake.align(s, b)
        full = np.full(len(b['dates']), np.nan)
        full[b['n_warm']:b['n_warm'] + b['n_target']] = y
        df = PS.forcing_frame(b)
        spec, q = PS.spec_from_batch(b), PS.discharge_series(b)
        prep = SB.prepare_hydro(spec, (df, dict(PS.META)), df.index[0], df.index[-1])
        # QREF (mean flow of the run) as physics_shared's full-batch run sees it; with it fixed, a run truncated after
        # the member's last labelled day equals the full run's prefix exactly (checked: 0.0 degC)
        Q = prep['hydro']['ts']['Q_m3s'].values.astype(float).copy()
        qo = q.reindex(prep['hydro']['ts'].index).values
        okq = np.isfinite(qo) & (qo >= 0)
        Q[okq] = qo[okq]
        qref = float(np.nanmean(Q))
        last = int(np.flatnonzero(np.isfinite(full))[-1])
        if last < len(full) - 1:
            prep = SB.prepare_hydro(spec, (df.iloc[:last + 1], dict(PS.META)), df.index[0], df.index[last])
        full = full[:last + 1]
        ok = np.isfinite(full)
        B.append({'gid': g, 'b': b, 'prep': prep, 'q': q, 'obs': full[ok], 'ok': ok, 'qref': qref,
                  'years_run': round((last + 1) / 365.25, 2)})
    return B


def to_params(x):
    from streamheat import calibrate
    p = {}
    for v, k in zip(x, FREE):
        lo, hi, lg = calibrate.CAL_BOUNDS[k]
        p[k] = float(np.exp(v)) if lg else float(v)
    lo, hi, _ = calibrate.CAL_BOUNDS['GW_DEPTH']
    p['GW_DEPTH'] = float(min(max(np.exp(np.round(np.log(p['GW_DEPTH']) / 0.25) * 0.25), lo), hi))
    return p


def per_basin_rmse(B, plist):
    from streamheat import batch as SB
    R = np.zeros((len(B), len(plist)))
    for j, d in enumerate(B):
        tw = SB.simulate_batch(d['prep'], [dict(p, QREF=d['qref']) for p in plist], discharge='obs',
                               q_obs=d['q'])['Tw']
        R[j] = np.sqrt(np.mean((tw[:, d['ok']] - d['obs']) ** 2, axis=1))
    return R


def calibrate_member(member):
    from scipy.optimize import differential_evolution
    from scipy.stats import qmc
    from streamheat import calibrate, constants
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f'{member["id"]}.json')
    if os.path.exists(p):
        return json.load(open(p))
    c0 = time.process_time()
    B = setup(member)
    bounds = []
    for k in FREE:
        lo, hi, lg = calibrate.CAL_BOUNDS[k]
        bounds.append((np.log(lo), np.log(hi)) if lg else (lo, hi))
    lo = np.array([a for a, _ in bounds]); hi = np.array([b for _, b in bounds])
    npop = POP * len(FREE)
    init = qmc.scale(qmc.LatinHypercube(d=len(FREE), seed=int(member['rep'])).random(npop), lo, hi)
    dflt = {k: constants.THERMAL_PARAMS[k][0] if isinstance(constants.THERMAL_PARAMS[k], (tuple, list))
            else constants.THERMAL_PARAMS[k] for k in FREE}
    x0 = np.array([np.log(dflt[k]) if calibrate.CAL_BOUNDS[k][2] else dflt[k] for k in FREE], float)
    init[0] = np.clip(x0, lo, hi)
    nfev = [0]

    def fun(X):
        X = np.atleast_2d(X.T)
        nfev[0] += len(X)
        return per_basin_rmse(B, [to_params(x) for x in X]).mean(0)

    r = differential_evolution(fun, bounds, popsize=POP, maxiter=MAXITER, seed=int(member['rep']), vectorized=True,
                               updating='deferred', polish=False, tol=1e-6, init=init)
    best = to_params(r.x)
    R = per_basin_rmse(B, [{}, best])
    rec = {'member': member, 'params': best, 'physics_shared_sha256': T.PS_SHA, 'free': FREE, 'defaults': dflt,
           'objective_mean_basin_rmse': {'default': float(R[:, 0].mean()), 'calibrated': float(R[:, 1].mean())},
           'per_basin_rmse': {d['gid']: [round(float(a), 3), round(float(b), 3)] for d, a, b in zip(B, R[:, 0], R[:, 1])},
           'n_basins': len(B), 'years_simulated': round(sum(d.get('years_run', 0) for d in B), 1), 'n_labels': int(sum(d['ok'].sum() for d in B)), 'nfev': nfev[0],
           'de': {'popsize': POP, 'maxiter': MAXITER, 'seed': int(member['rep']), 'nit': int(r.nit)},
           'cpu_s': round(time.process_time() - c0, 1),
           'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
    json.dump(rec, open(p + '.tmp', 'w'), indent=1)
    os.replace(p + '.tmp', p)
    return rec


def constants_check():
    from streamheat import constants
    return {k: constants.THERMAL_PARAMS[k] for k in FREE}


if __name__ == '__main__':
    M = members_by_id()
    ids = list(M) if sys.argv[1] == 'all' else sys.argv[1].split(',')
    for mid in ids:
        t = time.time()
        rec = calibrate_member(M[mid])
        print(mid, 'basins', rec['n_basins'], 'obj', rec['objective_mean_basin_rmse'], 'cpu', rec['cpu_s'],
              'wall', round(time.time() - t), rec['params'], flush=True)
