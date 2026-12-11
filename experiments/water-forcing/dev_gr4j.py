"""Water-forcing dev check, part 2 (11 Dec 2026): does a calibrated GR4J+snow do better on DEV basins with another
forcing? Dev basins and non-exam years only (the guards of dev_check.py).

For each of the 52 dev basins and each forcing arm, WaterData's baseline GR4J+snow (waterdata.models.calibrate_gr4j,
the code and seed of data/scripts/run_gr4j.py) is calibrated on 1999-10-01..2008-09-30 (first 365 days spin-up, so
NSE on WY2001-2008) and then run on 1980-10-01..1988-09-30 (first 365 days spin-up, NSE on WY1982-1988). The shipped
baseline calibrates on 1998-10-01..2008-09-30; its spin-up year WY1999 lies in the main exam window, so it is not
used here.

Arms: E (ERA5-Land, as shipped), D-PT (Daymet P and T, rest ERA5-Land), D-all (Daymet P, T, SRAD, vp and PET
recomputed), N-PT (NLDAS P and T_mean, ERA5-Land diurnal range). Writes results/dev_gr4j.json and
results/dev_gr4j_basins.csv (no time series). Takes about 13 minutes with numba; `--summary` re-summarises the
per-basin file only.

    ML_RATCHET_WATER=<data root> python -I experiments/water-forcing/dev_gr4j.py [--summary]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dev_check as dc                                      # noqa: E402  (guards, paths, wd, cf)
from waterdata.models import calibrate_gr4j, gr4j_snow     # noqa: E402
from waterdata import metrics as M                          # noqa: E402

CAL = ('1999-10-01', '2008-09-30')
VAL = ('1980-10-01', '1988-09-30')
SPIN = 365
SEED = 20261118                                             # run_gr4j.py's seed
ARMS = {'E': None, 'D-PT': ('daymet', 'PT'), 'D-all': ('daymet', 'all'), 'N-PT': ('nldas', 'PT')}


def frame(b, arm, win, era5):
    if ARMS[arm] is None:
        f = era5.loc[win[0]:win[1]]
    else:
        src, swap = ARMS[arm]
        f = dc.cf.forcing(b, win[0], win[1], source=src, swap=swap, era5=era5)
    f = dc.clip(f)
    assert f.index[0] == pd.Timestamp(win[0]) and f.index[-1] == pd.Timestamp(win[1]) and len(f) == (
        pd.Timestamp(win[1]) - pd.Timestamp(win[0])).days + 1
    return f


def main():
    t0 = time.time()
    ids = dc.dev_ids()
    rows = []
    for k, b in enumerate(ids):
        era5 = dc.wd.forcing(b)
        q = dc.wd.streamflow(b, 'caravan').Q_mm
        for arm in ARMS:
            fc, fv = frame(b, arm, CAL, era5), frame(b, arm, VAL, era5)
            qc, qv = q.reindex(fc.index).to_numpy(float), q.reindex(fv.index).to_numpy(float)
            th, n_cal = calibrate_gr4j(fc.P.values, fc.T_mean.values, fc.PET.values, qc, spin=SPIN, seed=SEED)
            sv = gr4j_snow(th, fv.P.values, fv.T_mean.values, fv.PET.values)
            o, s = qv[SPIN:], sv[SPIN:]
            m = np.isfinite(o)
            rows.append({'basin': b, 'arm': arm, 'nse_cal': float(n_cal), 'n_cal_days': int(np.isfinite(qc[SPIN:]).sum()),
                         'nse_val': float(M.nse(o[m], s[m])) if m.sum() >= 365 else np.nan,
                         'kge_val': float(M.kge(o[m], s[m])) if m.sum() >= 365 else np.nan,
                         'n_val_days': int(m.sum()), 'x1': float(th[0]), 'tt': float(th[4]), 'ddf': float(th[5])})
        if k % 10 == 0:
            print(k, b, round(time.time() - t0), 's', flush=True)
    T = pd.DataFrame(rows)
    os.makedirs(dc.OUT, exist_ok=True)
    T.to_csv(os.path.join(dc.OUT, 'dev_gr4j_basins.csv'), index=False, float_format='%.5g', lineterminator='\n')
    summarise(T, len(ids), round(time.time() - t0, 1))


def summarise(T, n_dev, seconds):
    """Medians per arm; arm minus E as the median paired difference and as the difference of medians with a 95 %
    bootstrap interval over dev basins (10,000 resamples, default_rng(20261211))."""
    S = {'what': __doc__.split('\n')[0], 'cal_window': CAL, 'val_window': VAL, 'spin_days': SPIN, 'seed': SEED,
         'n_dev': n_dev, 'arms': {a: (v if v else 'era5land') for a, v in ARMS.items()},
         'interval': '95 % bootstrap over dev basins of median(arm) - median(E), 10,000 resamples, '
                     f'default_rng({dc.SEED})', 'by_arm': {}}
    W = T.pivot(index='basin', columns='arm')
    rng = np.random.default_rng(dc.SEED)
    for arm in ARMS:
        d = {c: dc.med(W[c][arm]) for c in ('nse_cal', 'nse_val', 'kge_val')}
        if arm != 'E':
            for c in ('nse_cal', 'nse_val', 'kge_val'):
                x = W[c][['E', arm]].dropna()
                diff = x[arm] - x['E']
                ix = rng.integers(0, len(x), (10000, len(x)))
                bm = np.median(x[arm].to_numpy()[ix], 1) - np.median(x['E'].to_numpy()[ix], 1)
                d[f'{c}_minus_E'] = {'diff_of_medians': float(np.median(x[arm]) - np.median(x['E'])),
                                     'ci95': [float(v) for v in np.percentile(bm, [2.5, 97.5])],
                                     'median_paired_diff': float(diff.median()),
                                     'better_than_E': f'{int((diff > 0).sum())} of {len(diff)}'}
        S['by_arm'][arm] = d
    S['seconds'] = seconds
    with open(os.path.join(dc.OUT, 'dev_gr4j.json'), 'w', newline='\n') as fh:
        json.dump(S, fh, indent=1)
    for arm, d in S['by_arm'].items():
        print(arm, {k: (round(v['median'], 3) if 'median' in v else
                        (round(v['diff_of_medians'], 3), [round(c, 3) for c in v['ci95']], v['better_than_E']))
                    for k, v in d.items()})
    print('seconds', S['seconds'])


if __name__ == '__main__':
    if sys.argv[1:] == ['--summary']:      # re-summarise the per-basin file without re-calibrating
        prev = json.load(open(os.path.join(dc.OUT, 'dev_gr4j.json')))
        summarise(pd.read_csv(os.path.join(dc.OUT, 'dev_gr4j_basins.csv'), dtype={'basin': str}), prev['n_dev'],
                  prev['seconds'])
    else:
        main()
