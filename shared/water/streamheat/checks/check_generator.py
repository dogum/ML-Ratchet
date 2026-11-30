"""Generator realism: thermal-regime signatures of simulated basins vs B's real DEV basins (train years) ->
generator.json

Signatures (labels.py definitions, computed the same way on real records with ERA5-Land air temperature):
tw_mean, tw_amp, amp_ratio, phase_lag_days, thermal_sensitivity, tw_max7d_mean_annual, frac_days_le_0p1C
Scores: two-sample KS distance per signature, the share of real values inside the simulated 5-95 % range, and the
share of real basins outside the simulated cloud (Mahalanobis, 99 % chi2).
Variants: 'v1' (generator thermal prior as shipped) and, when dev_replay.json exists, 'devprior' (thermal ranges
re-centred on the dev-calibrated parameters, generator.dev_thermal_prior()).
"""
import os
import sys

from _common import sh, np, write
import pandas as pd
from scipy.stats import ks_2samp, chi2
from streamheat import generator
from streamheat.labels import _harmonic
from streamheat.wtemp_rules import td as _td

td = _td()
SIG = ['tw_mean', 'tw_amp', 'amp_ratio', 'phase_lag_days', 'thermal_sensitivity', 'tw_max7d_mean_annual',
       'frac_days_le_0p1C']


def real_signatures():
    rows = []
    for g in td.basins('dev'):
        w = td.wt(g)['tw'].dropna()
        if len(w) < 600:
            continue
        f = td.forcing(g, str(w.index[0].date()), str(w.index[-1].date()))
        ta = f['T_mean'].reindex(w.index).values
        idx = w.index
        tw = w.values
        m, amp, pk = _harmonic(tw, idx)
        ma, ampa, pka = _harmonic(ta, idx)
        warm = ta > 0
        b = np.polyfit(ta[warm], tw[warm], 1)
        s7 = pd.Series(tw, idx).rolling(7).mean()
        rows.append({'gid': g, 'tw_mean': m, 'tw_amp': amp, 'amp_ratio': amp / ampa,
                     'phase_lag_days': (pk - pka + 182.6) % 365.25 - 182.6, 'thermal_sensitivity': b[0],
                     'tw_max7d_mean_annual': float(s7.groupby(idx.year).max().mean()),
                     'frac_days_le_0p1C': float(np.mean(tw <= 0.1))})
    return pd.DataFrame(rows)


def compare(sim, real):
    out = {}
    for k in SIG:
        s, r = sim[k].dropna().values, real[k].dropna().values
        lo, hi = np.percentile(s, [5, 95])
        out[k] = {'ks': float(ks_2samp(s, r).statistic), 'inside_5_95': float(np.mean((r >= lo) & (r <= hi))),
                  'sim_median': float(np.median(s)), 'real_median': float(np.median(r))}
    X = sim[SIG[:6]].dropna().values
    mu, C = X.mean(0), np.cov(X.T)
    Ci = np.linalg.pinv(C)
    R = real[SIG[:6]].dropna().values
    d2 = np.einsum('ij,jk,ik->i', R - mu, Ci, R - mu)
    out['mean_ks'] = float(np.mean([out[k]['ks'] for k in SIG]))
    out['frac_real_outside_cloud'] = float(np.mean(d2 > chi2.ppf(0.99, 6)))
    return out


real = real_signatures()
res = {'what': __doc__.strip(), 'n_real': len(real), 'real': real.to_dict('records')}
N = int(os.environ.get('GEN_N', 300))
bank = generator.generate_bank(N, rng=20261128, years=6, prior='mix', forcing='mix')
res['v1'] = compare(bank['labels'], real)
res['v1']['n_sim'] = len(bank['labels'])
if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dev_replay.json')):
    pr = generator.dev_thermal_prior()
    bank2 = generator.generate_bank(N, rng=20261128, years=6, prior='mix', forcing='mix', thermal_prior=pr)
    res['devprior'] = compare(bank2['labels'], real)
    res['devprior']['n_sim'] = len(bank2['labels'])
    res['devprior']['prior'] = {k: list(v) for k, v in pr.items()}
print({k: v for k, v in res.items() if k not in ('what', 'real')})
write('generator.json', res)
