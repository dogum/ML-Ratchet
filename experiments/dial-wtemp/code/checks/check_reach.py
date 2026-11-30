"""Optional 1-D reach mode (reach.py) -> reach.json
S1 steady state: constant forcing and flow, reach outlet vs a sequential brentq of each segment's steady balance
S2 ledger closure on dev-basin runs
S3 structure: reach vs lumped box on WaterData dev basins (same inflow, fluxes and geometry rules)
S4 discretisation: nseg 10/20/40, hourly vs 15-min sub-steps
"""
import math
from _common import sh, np, write
from scipy.optimize import brentq
from streamheat import reach, core
from streamheat.constants import RHOC
import sys
S = sys.modules['streamheat.simulate']

wd = sh._ws.wd()
res = {}
# ---------------------------------------------------------------- S1
rng = np.random.default_rng(5)
errs = []
for k in range(40):
    Ta = rng.uniform(5, 30); ea = rng.uniform(0.3, 0.9) * 6.1094 * math.exp(17.625 * Ta / (Ta + 243.04))
    S_in, U = rng.uniform(50, 330), rng.uniform(0.5, 6)
    n = 300
    eps = 0.3 + 0.7 * 1.24 * (ea / (Ta + 273.15)) ** (1 / 7)
    met = {'Sin': np.full(n, S_in), 'LWsky': np.full(n, eps * 5.670374419e-8 * (Ta + 273.15) ** 4),
           'LWveg': np.full(n, 0.96 * 5.670374419e-8 * (Ta + 273.15) ** 4),
           'f0': np.full(n, (9.2 + 0.46 * (0.961 * U) ** 2) / 1.33322), 'ea': np.full(n, ea), 'cb': np.full(n, 0.62),
           'Ta': np.full(n, Ta)}
    th = {'SHADE': rng.uniform(0, .8), 'WIND_FN': rng.uniform(.4, 1.4), 'AW': rng.uniform(3, 10), 'VM': rng.uniform(.2, 1),
          'B_W': .25, 'F_D': .4, 'NET': rng.uniform(.5, 3)}
    q, tin, L = math.exp(rng.uniform(-2, 4)), rng.uniform(3, 18), math.exp(rng.uniform(math.log(3e3), math.log(1e5)))
    nseg = 20
    r = reach.run_reach(np.full(n, q), np.full(n, tin), met, th, L, q, nseg=nseg)
    s_abs = 0.94 * (1 - th['SHADE']) * S_in
    lw_in = 0.97 * ((1 - th['SHADE']) * met['LWsky'][0] + th['SHADE'] * met['LWveg'][0])
    fu = th['WIND_FN'] * met['f0'][0]
    dx = L / nseg
    tup, qup = 0.0, 0.0
    for i in range(nseg):
        qm = q * ((i + 0.5) / nseg) ** reach.HACK_EXP
        A = th['NET'] * th['AW'] * math.sqrt(qm) * dx
        qi = q * ((i + 1) / nseg) ** reach.HACK_EXP
        ql = qi - qup
        f = lambda T: RHOC * (qup * tup + ql * tin - qi * T) + A * core.surface_flux(T, s_abs, lw_in, fu, ea, 0.62, Ta)[0]
        tup, qup = brentq(f, -40, 80, xtol=1e-12), qi
    errs.append(abs(r['Tw'][-1] - tup))
res['S1_steady'] = {'what': 'constant forcing and flow for 300 days: reach outlet vs sequential brentq of '
                            'rho c (Q_up T_up + q_lat T_in - Q T) + A H(T) = 0 per segment (40 random cases)',
                    'max_abs_diff_C': float(max(errs)), 'pass': bool(max(errs) < 1e-6)}
# ---------------------------------------------------------------- S2/S3
rows = []
for b in wd.basins('camels', split='dev')[:8]:
    f = (wd.forcing(b), wd.forcing_meta(b))
    o = sh.simulate(wd.spec(b), f, '2001-10-01', '2008-09-30', mode='reach')
    ts = o['ts']
    d = ts.Tw - ts.Tw_box
    jja = ts.index.month.isin([6, 7, 8])
    rows.append({'basin': b, 'ledger_ok': o['ledger_reach']['ok'], 'closure_rel': o['ledger_reach']['closure_rel'],
                 'rmse_reach_vs_box_C': float(np.sqrt((d ** 2).mean())), 'bias_C': float(d.mean()),
                 'jja_bias_C': float(d[jja].mean()), 'corr': float(np.corrcoef(ts.Tw, ts.Tw_box)[0, 1]),
                 'std_reach': float(ts.Tw.std()), 'std_box': float(ts.Tw_box.std())})
res['S2_ledger'] = {'n': len(rows), 'n_ok': sum(r['ledger_ok'] for r in rows),
                    'worst_closure_rel': max(r['closure_rel'] for r in rows)}
res['S2_ledger']['pass'] = res['S2_ledger']['n_ok'] == res['S2_ledger']['n']
res['S3_reach_vs_box'] = {'per_basin': rows,
                          'median_rmse_C': float(np.median([r['rmse_reach_vs_box_C'] for r in rows])),
                          'median_bias_C': float(np.median([r['bias_C'] for r in rows])),
                          'median_jja_bias_C': float(np.median([r['jja_bias_C'] for r in rows])),
                          'median_corr': float(np.median([r['corr'] for r in rows])),
                          'note': 'structural difference, not an error: the box uses the outlet depth for the whole '
                                  'network; the reach has shallow headwater segments near equilibrium'}
# ---------------------------------------------------------------- S4
b = wd.basins('camels', split='dev')[0]
f = (wd.forcing(b), wd.forcing_meta(b))
o = sh.simulate(wd.spec(b), f, '2001-10-01', '2004-09-30')
met = S.met_for(o['hydro'], f)
th = o['params']['thermal']
ts_h = o['hydro']['ts']
T = S.inflow_temperatures(ts_h, met, th, ts_h.index)
L = float(o['hydro']['channel']['length_km']) * 1000
qref = o['params']['kernel']['QREF']
ref = reach.run_reach(ts_h['Q_m3s'].values, T['T_in'], met, th, L, qref, nseg=80, nsub=96)['Tw']
conv = {}
for ns, nb in ((10, 24), (20, 24), (40, 24), (20, 96)):
    tw = reach.run_reach(ts_h['Q_m3s'].values, T['T_in'], met, th, L, qref, nseg=ns, nsub=nb)['Tw']
    conv[f'nseg{ns}_nsub{nb}'] = float(np.sqrt(np.mean((tw - ref) ** 2)))
res['S4_discretisation'] = {'what': 'RMSE (C) against nseg 80 / 96 sub-steps per day (camels_01169000, 3 years)', **conv}
res['all_pass'] = all(v.get('pass', True) for v in res.values() if isinstance(v, dict))
print({k: (v if k != 'S3_reach_vs_box' else {kk: vv for kk, vv in v.items() if kk != 'per_basin'}) for k, v in res.items()})
write('reach.json', res)
