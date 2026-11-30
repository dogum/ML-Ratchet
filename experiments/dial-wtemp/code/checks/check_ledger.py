"""Energy ledger closure over many runs + restart continuity -> ledger.json

Runs: WaterData dev basins (real ERA5-Land forcing, WY2002-2008: WaterSim calibration years, never an exam window
of either split) x 4 hydrology models x 2 snow routines; generated basins (default and camels priors, stochastic and
real non-exam forcing, cold climates with ice); observed-discharge mode; extreme parameter corners.
"""
from _common import sh, np, write
import pandas as pd
from streamheat import generator

wd = sh._ws.wd()
rows = []


def rec(tag, out):
    L = out['ledger']
    rows.append({'run': tag, 'ok': L['ok'], 'closure_rel': L['closure_rel'], 'max_daily_rel': L['max_daily_residual_rel'],
                 'ice_days': int((out['ts']['ice_m'] > 0).sum()), 'tw_min': float(out['ts']['Tw'].min()),
                 'tw_max': float(out['ts']['Tw'].max())})


dev = wd.basins('camels', split='dev')[:8]
for b in dev:
    f = (wd.forcing(b), wd.forcing_meta(b))
    for m in ('hbv', 'gr4j', 'sacsma', 'vic_lite'):
        for sn in ('degree_day', 'energy_balance'):
            rec(f'{b}/{m}/{sn}', sh.simulate(wd.spec(b), f, '2001-10-01', '2008-09-30', model=m, snow=sn))
    q = wd.streamflow(b, 'caravan')['Q_cms']
    rec(f'{b}/obsQ', sh.simulate(wd.spec(b), f, '2001-10-01', '2008-09-30', discharge='obs', q_obs=q))
specs = generator.generate_basins(30, rng=7, prior='default')
for i, s in enumerate(specs):
    if i % 3 == 0:                                   # cold climates -> ice
        s['climate']['T_ann'] = float(np.random.default_rng(i).uniform(-4, 3))
    df, meta, info = generator.basin_forcing(s, i, 6, 'weather')
    rec(f'gen{i}/{s["hydro"]["model"]}', sh.simulate(s, (df, meta), info['sim_start'], **s['hydro']))
specs = generator.generate_basins(10, rng=8, prior='camels')
for i, s in enumerate(specs):
    df, meta, info = generator.basin_forcing(s, 100 + i, 6, 'real')
    rec(f'camelsprior{i}/{s["hydro"]["model"]}', sh.simulate(s, (df, meta), info['sim_start'], **s['hydro']))
# parameter corners
s = generator.generate_basins(1, rng=9)[0]
df, meta, info = generator.basin_forcing(s, 9, 4, 'weather')
from streamheat.constants import THERMAL_PARAMS
for corner in ('low', 'high'):
    p = {k: (v[1] if corner == 'low' else v[2]) for k, v in THERMAL_PARAMS.items()}
    rec(f'corner_{corner}', sh.simulate(s, (df, meta), info['sim_start'], params=p))

# restart continuity: continuous run vs two chained runs (same hydrology, fixed QREF)
b = dev[0]
f = (wd.forcing(b), wd.forcing_meta(b))
h = sh.ws.simulate(wd.spec(b), f, '2000-10-01', '2008-09-30', labels=False)
cont = sh.simulate(wd.spec(b), f, '2001-10-01', '2008-09-30', hydro=h, params={'QREF': 3.0})
a = sh.simulate(wd.spec(b), f, '2001-10-01', '2004-12-31', hydro=h, params={'QREF': 3.0})
bb = sh.simulate(wd.spec(b), f, '2005-01-01', '2008-09-30', hydro=h, params={'QREF': 3.0}, init=a['final_state'])
chained = pd.concat([a['ts']['Tw'], bb['ts']['Tw']])
restart_diff = float(np.max(np.abs(chained.values - cont['ts']['Tw'].values)))
# ledger additivity: the two halves' ledgers add up to the continuous one
add = max(abs(a['ledger'][k] + bb['ledger'][k] - cont['ledger'][k]) / max(abs(cont['ledger'][k]), 1e-9)
          for k in ('sw', 'lw_in', 'lw_out', 'evap', 'conv', 'adv_in', 'adv_out', 'dE_water'))

df = pd.DataFrame(rows)
res = {'what': 'heat ledger: sum of fluxes (SW, LW in/out, evaporation, convection, deep-ground conduction, advected in/out) '
               '= change of storage (water sensible heat, sediment heat, ice latent heat), reference 0 C',
       'n_runs': len(df), 'n_ok': int(df.ok.sum()), 'worst_closure_rel': float(df.closure_rel.max()),
       'worst_daily_residual_rel': float(df.max_daily_rel.max()), 'runs_with_ice': int((df.ice_days > 0).sum()),
       'tw_min_overall': float(df.tw_min.min()), 'tw_max_overall': float(df.tw_max.max()),
       'restart_max_abs_diff_C': restart_diff, 'restart_ledger_additivity_max_rel': float(add),
       'runs': rows}
res['pass'] = bool(res['n_ok'] == res['n_runs'] and restart_diff < 1e-9 and min(df.tw_min) >= 0)
print({k: v for k, v in res.items() if k != 'runs'})
write('ledger.json', res)
