"""Limiting cases and monotonic responses -> limits.json

L1 deep groundwater-fed spring: tiny exchange surface, all baseflow -> Tw ~ groundwater temperature, small amplitude
L2 snowmelt stream: high-melt days -> inflow ~ MELT_T, water stays cold; winter ice
L3 shallow sunny stream: no shade, shallow and long -> Tw tracks the equilibrium temperature
L4 flow limits: Q -> 0 gives Tw -> Te (sub-step steady), Q -> inf gives Tw -> T_in
L5 monotonic responses: shade, groundwater share, wind function; heat-exchange number falls with discharge
Real forcing: WaterData dev basins, WY2002-2008 (non-exam for WaterSim's and B's rules: WTEMP split pending).
"""
from _common import sh, np, write
import pandas as pd
from scipy.stats import spearmanr

wd = sh._ws.wd()
res = {}
dev = wd.basins('camels', split='dev')
S, E = '2001-10-01', '2008-09-30'


def hydro_of(b, start='2000-10-01'):
    f = (wd.forcing(b), wd.forcing_meta(b))
    return f, sh.ws.simulate(wd.spec(b), f, start, E, labels=False)


def override(h, q=None, comp=None, nomelt=False):
    h = dict(h)
    ts = h['ts'].copy()
    if q is not None:
        ts['Q_m3s'] = q
    if comp is not None:
        for k, v in zip(('Q_quick_routed', 'Q_inter_routed', 'Q_base_routed'), comp):
            ts[k] = v
    if nomelt:
        ts['melt'] = 0.0
    h['ts'] = ts
    return h


def amp(x, idx):
    d = 2 * np.pi * idx.dayofyear.values / 365.25
    A = np.column_stack([np.ones(len(d)), np.cos(d), np.sin(d)])
    c, *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(np.hypot(c[1], c[2]))


# ---------------------------------------------------------------- L1 spring
b = dev[0]
f, h = hydro_of(b)
hs = override(h, q=0.3, comp=(0.0, 0.0, 1.0), nomelt=True)
sp_ = sh.simulate(wd.spec(b), f, S, E, hydro=hs, params={'GW_SHARE': 1.0, 'LEN': 200.0, 'GW_DEPTH': 15.0, 'QREF': 0.3})
long_ = sh.simulate(wd.spec(b), f, S, E, hydro=hs, params={'GW_SHARE': 1.0, 'LEN': 50000.0, 'GW_DEPTH': 15.0, 'QREF': 0.3})
ts = sp_['ts']
r1 = {'basin': b, 'tw_mean': float(ts.Tw.mean()), 'tgw_mean': float(ts.T_gw.mean()), 'tair_mean': float(ts.T_air.mean()),
      'amp_tw': amp(ts.Tw.values, ts.index), 'amp_air': amp(ts.T_air.values, ts.index),
      'amp_tgw': amp(ts.T_gw.values, ts.index), 'beta_median': float(ts.beta.median()),
      'same_water_50km_reach_amp': amp(long_['ts'].Tw.values, ts.index)}
r1['amp_ratio'] = r1['amp_tw'] / r1['amp_air']
r1['pass'] = bool(r1['amp_ratio'] < 0.1 and abs(r1['tw_mean'] - r1['tgw_mean']) < 0.5
                  and r1['same_water_50km_reach_amp'] > 3 * r1['amp_tw'])
r1['what'] = ('constant 0.3 m3/s, all groundwater (GW_DEPTH 15 m), 200 m of channel: Tw should sit at the groundwater '
              'temperature (about mean annual ground-surface temperature + GW_OFFSET) with a small annual amplitude; '
              'the same water over a 50 km reach warms and cools with the weather')
res['L1_spring'] = r1

# ---------------------------------------------------------------- L2 snowmelt
fs = {x: wd.spec(x).get('frac_snow') or 0 for x in dev}
b2 = max(fs, key=fs.get)
f2, h2 = hydro_of(b2)
o = sh.simulate(wd.spec(b2), f2, S, E, hydro=h2)
o3 = sh.simulate(wd.spec(b2), f2, S, E, hydro=h2, params={'MELT_T': 3.0})
ts = o['ts']
sel = (ts.frac_melt > 0.5) & (ts.Q_m3s > ts.Q_m3s.quantile(0.75))
r2 = {'basin': b2, 'frac_snow': fs[b2], 'n_melt_days': int(sel.sum()), 'tw_melt_days': float(ts.Tw[sel].mean()),
      'tin_melt_days': float(ts.T_in[sel].mean()), 'tair_melt_days': float(ts.T_air[sel].mean()),
      'tw_melt_days_if_MELT_T_3': float(o3['ts'].Tw[sel].mean()), 'ice_days_per_year': float((ts.ice_m > 0).sum() / 7),
      'tw_jja': float(ts.Tw[ts.index.month.isin([6, 7, 8])].mean())}
r2['pass'] = bool(r2['n_melt_days'] > 20 and r2['tw_melt_days'] < 5 and abs(r2['tin_melt_days'] - 0.5) < 1.5
                  and r2['tw_melt_days_if_MELT_T_3'] > r2['tw_melt_days'])
r2['what'] = 'snowiest dev basin: on high-flow days with > 50 % meltwater the inflow is near MELT_T and the water stays cold'
res['L2_snowmelt'] = r2

# ---------------------------------------------------------------- L3 shallow sunny
tm = {x: wd.spec(x).get('p_mean') for x in dev}
b3 = dev[5]
f3, h3 = hydro_of(b3)
o = sh.simulate(wd.spec(b3), f3, S, E, hydro=h3, params={'SHADE': 0.0, 'NET': 6.0, 'VM': 1.5, 'AW': 15.0})
od = sh.simulate(wd.spec(b3), f3, S, E, hydro=h3)
ts = o['ts']
su = ts.index.month.isin([6, 7, 8])
t_mix = (ts.T_in + ts.beta * ts.T_e) / (1 + ts.beta)      # steady box with linearised exchange, no bed
r3 = {'basin': b3, 'corr_tw_te': float(np.corrcoef(ts.Tw, ts.T_e)[0, 1]),
      'mean_abs_tw_minus_te_jja': float(np.mean(np.abs(ts.Tw[su] - ts.T_e[su]))),
      'mean_abs_tw_minus_steady_mix_jja': float(np.mean(np.abs(ts.Tw[su] - t_mix[su]))),
      'tw_jja': float(ts.Tw[su].mean()), 'tair_jja': float(ts.T_air[su].mean()), 'te_jja': float(ts.T_e[su].mean()),
      'default_params_tw_jja': float(od['ts'].Tw[su].mean()), 'depth_median_m': float(ts.depth_m.median()),
      'beta_median': float(ts.beta.median())}
r3['pass'] = bool(r3['corr_tw_te'] > 0.95 and r3['mean_abs_tw_minus_steady_mix_jja'] < 1.0 and r3['tw_jja'] > r3['tair_jja']
                  and r3['tw_jja'] > r3['default_params_tw_jja'])
r3['what'] = ('SHADE 0, NET 6, shallow (VM 1.5, AW 15): water tracks Te (corr) and the steady mixing value '
              '(T_in + beta Te)/(1 + beta), and runs warmer than the air in summer')
res['L3_shallow_sunny'] = r3

# ---------------------------------------------------------------- L4 flow limits
lo = sh.simulate(wd.spec(b3), f3, S, E, hydro=override(h3, q=1e-4), params={'QREF': 1.0})
hi = sh.simulate(wd.spec(b3), f3, S, E, hydro=override(h3, q=1e5), params={'QREF': 1.0})
lt, ht = lo['ts'], hi['ts']
# Q -> inf: beta -> 0, the box is a linear reservoir of T_in with residence time tau; exact daily solution
tin, tau = ht.T_in.values, ht.tau_d.values
ref = np.zeros(len(tin)); tk = ht.Tw_end.values[0]
for i in range(1, len(tin)):
    a = 1.0 / tau[i]
    ref[i] = tin[i] + (tk - tin[i]) * (1 - np.exp(-a)) / a
    tk = tin[i] + (tk - tin[i]) * np.exp(-a)
warm = (lt.T_e > 1) & (lt.ice_m == 0)       # ice-free days (melting ice holds the water at 0 C)
r4 = {'q_small_corr_tw_te': float(np.corrcoef(lt.Tw[warm], lt.T_e[warm])[0, 1]),
      'q_small_mean_abs_tw_te': float(np.mean(np.abs(lt.Tw[warm] - lt.T_e[warm]))),
      'q_small_beta_median': float(lt.beta.median()),
      'q_large_max_abs_tw_tin': float(np.max(np.abs(ht.Tw - ht.T_in))), 'q_large_beta_median': float(ht.beta.median()),
      'q_large_tau_median_d': float(np.median(tau)),
      'q_large_max_abs_tw_vs_linear_reservoir_of_tin': float(np.max(np.abs(ht.Tw.values[1:] - ref[1:])))}
r4['pass'] = bool(r4['q_small_corr_tw_te'] > 0.98 and r4['q_small_mean_abs_tw_te'] < 0.5
                  and r4['q_large_max_abs_tw_vs_linear_reservoir_of_tin'] < 0.05)
r4['what'] = ('Q = 1e-4 m3/s (tiny pool, depth mm): Tw -> Te (small difference: bed conduction and the within-day '
              'approach); Q = 1e5 m3/s: beta -> 0 and Tw -> T_in passed through a linear reservoir of residence time tau')
res['L4_flow_limits'] = r4

# ---------------------------------------------------------------- L5 monotonic responses
su = od['ts'].index.month.isin([6, 7, 8])
def jja(p):
    return float(sh.simulate(wd.spec(b3), f3, S, E, hydro=h3, params=p, labels=False)['ts'].Tw[su].mean())
sh_ = [jja({'SHADE': x}) for x in (0.0, 0.3, 0.6, 0.9)]
gw_ = [jja({'GW_SHARE': x}) for x in (0.0, 0.5, 1.0)]
wf_ = [jja({'WIND_FN': x}) for x in (0.3, 0.7, 1.5)]
net_ = [jja({'NET': x}) for x in (0.5, 1.5, 4.0)]
rho = spearmanr(od['ts'].Q_m3s, od['ts'].beta)[0]
r5 = {'tw_jja_vs_shade_0_.3_.6_.9': sh_, 'tw_jja_vs_gw_share_0_.5_1': gw_, 'tw_jja_vs_wind_fn_.3_.7_1.5': wf_,
      'tw_jja_vs_net_.5_1.5_4': net_, 'spearman_Q_vs_beta': float(rho)}
r5['pass'] = bool(all(np.diff(sh_) < 0) and all(np.diff(gw_) < 0) and all(np.diff(wf_) < 0) and all(np.diff(net_) > 0)
                  and rho < -0.5)
r5['what'] = ('summer mean Tw falls with shade, groundwater share and wind function and rises with the exchange '
              'surface; the heat-exchange number beta = K A_s/(rho c Q) falls as discharge rises')
res['L5_monotonic'] = r5
res['all_pass'] = all(v['pass'] for v in res.values() if isinstance(v, dict))
for k, v in res.items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != 'what'} if isinstance(v, dict) else v)
write('limits.json', res)
