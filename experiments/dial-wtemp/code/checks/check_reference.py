"""Comparison with an independent open implementation -> reference.json

No stream heat-budget model is on PyPI (searched 27 Nov 2026: heatsource, heatsource9, heat-source, air2stream,
streamtemp, stream-temperature, pystreamtemp, streamtemperature; 'rbm'/'pyrbm' are unrelated packages; air2waterpy is
the air2water lake model; mosartwmpy is routing/water management). The closest independent open implementation is
Oregon DEQ's Heat Source 9 (github.com/DEQrmichie/heatsource-9, GPL-3, Boyd & Kasper 2003), a Cython package.
Compiling and running its code was not permitted in this sandbox, so its flux formulas (pyheatsource.pyx:
longwave(), evaporation() mass-transfer branch, convection(), conduction()) are TRANSCRIBED below, line by line, as
an independent formula set (different emissivity, wind function, vapour-pressure and Bowen choices), and compared
with StreamHeat's:
R1 flux terms over 2000 random conditions
R2 equilibrium temperature over WY2002-2008 of real ERA5-Land forcing at 6 WaterData dev basins
R3 the same well-mixed reach run with StreamHeat's kernel vs an explicit hourly integration with the Heat Source flux set
"""
import math

from _common import sh, np, write
from scipy.optimize import brentq
from streamheat import core, inflow
from streamheat.simulate import met_for

wd = sh._ws.wd()
rng = np.random.default_rng(3)


# ------------------------------------------------- Heat Source 9 formulas (transcribed from pyheatsource.pyx)
def hs_longwave(cloud, humidity, T_air, ViewToSky, T_prev):
    Es = 6.1275 * math.exp(17.27 * T_air / (237.3 + T_air))
    Ea = humidity * Es
    Sigma = 5.67e-8
    Emissivity = 1.72 * (((Ea * 0.1) / (273.2 + T_air)) ** (1 / 7)) * (1 + 0.22 * cloud ** 2)
    F_LW_atm = 0.96 * ViewToSky * Emissivity * Sigma * (T_air + 273.2) ** 4
    F_LW_stream = -0.96 * Sigma * (T_prev + 273.2) ** 4
    F_LW_veg = 0.96 * (1 - ViewToSky) * 0.96 * Sigma * (T_air + 273.2) ** 4
    return F_LW_atm + F_LW_veg, F_LW_stream


def hs_evap_conv(T_prev, T_air, humidity, Uzm, zm=10.0, Zs=0.0, wind_a=1.51e-9, wind_b=1.6e-9):
    P_atm = 1013 - 0.1055 * Zs
    Es_w = 6.1275 * math.exp(17.27 * T_prev / (237.3 + T_prev))
    Ea_w = humidity * Es_w                 # as in Heat Source 9: RH times e_sat at the WATER temperature
    U2m = Uzm * math.log(2.0 / 0.00023) / math.log(zm / 0.00023)
    f = wind_a + wind_b * U2m
    L_evap = 1000 * (2501.4 + 1.83 * T_prev)
    E_rate = f * (Es_w - Ea_w)
    F_Evap = -E_rate * L_evap * 998.2
    BR = 0.61 * (P_atm / 1000) * (T_prev - T_air) / (Es_w - Ea_w) if Es_w != Ea_w else 1.0
    return F_Evap, F_Evap * BR


def hs_net(T, s_abs, cloud, rh, ta, u10, shade, zs):
    lwi, lwo = hs_longwave(cloud, rh, ta, 1 - shade, T)
    ev, cv = hs_evap_conv(T, ta, rh, u10, Zs=zs)
    return s_abs + lwi + lwo + ev + cv


# ------------------------------------------------- R1 flux terms
d = {'lw_in': [], 'lw_out': [], 'evap': [], 'conv': []}
for i in range(2000):
    ta, tw = rng.uniform(-5, 35), rng.uniform(0, 30)
    rh, u, cl, shade = rng.uniform(0.2, 1.0), rng.uniform(0, 8), rng.uniform(0, 1), rng.uniform(0, 0.9)
    ea = rh * inflow.esat_hpa(ta)
    eps = cl + (1 - cl) * inflow.emissivity_clear(np.array([ea]), np.array([ta]))[0]
    lw_sh = 0.97 * ((1 - shade) * eps * 5.670374e-8 * (ta + 273.15) ** 4 + shade * 0.96 * 5.670374e-8 * (ta + 273.15) ** 4)
    fu = 0.7 * (9.20 + 0.460 * (0.961 * u) ** 2) / 1.33322
    h, dh, lo, ev, cv = core.surface_flux(tw, 0.0, lw_sh, fu, ea, 0.6266, ta)
    lwi, lwo = hs_longwave(cl, rh, ta, 1 - shade, tw)
    ev_h, cv_h = hs_evap_conv(tw, ta, rh, u)
    for k, a, b in (('lw_in', lw_sh, lwi), ('lw_out', lo, lwo), ('evap', ev, ev_h), ('conv', cv, cv_h)):
        d[k].append((a, b))
r1 = {}
for k, v in d.items():
    v = np.array(v)
    r1[k] = {'mean_streamheat_Wm2': float(v[:, 0].mean()), 'mean_heatsource_Wm2': float(v[:, 1].mean()),
             'rmse_Wm2': float(np.sqrt(np.mean((v[:, 0] - v[:, 1]) ** 2))), 'corr': float(np.corrcoef(v.T)[0, 1])}

# ------------------------------------------------- R2 / R3 on real forcing
dev = wd.basins('camels', split='dev')
r2, r3 = [], []
for b in dev[:6]:
    f = (wd.forcing(b), wd.forcing_meta(b))
    out = sh.simulate(wd.spec(b), f, '2001-10-01', '2008-09-30')
    met = met_for(out['hydro'], f)
    i0 = len(met['Ta']) - len(out['ts'])
    m = {k: np.asarray(v)[i0:] for k, v in met.items()}
    th = out['params']['thermal']
    s_abs = 0.94 * (1 - th['SHADE']) * m['Sin']
    zs = float(out['spec']['forcing_elev_m'])
    te_sh, te_hs = out['ts']['T_e'].values, np.zeros(len(s_abs))
    for t in range(len(s_abs)):
        te_hs[t] = brentq(hs_net, -60, 80, args=(s_abs[t], m['cloud'][t], m['rh'][t] / 100, m['Ta'][t], m['u10'][t],
                                                  th['SHADE'], zs))
    ok = te_hs > 0
    r2.append({'basin': b, 'te_bias_C': float(np.mean(te_sh[ok] - te_hs[ok])),
               'te_rmse_C': float(np.sqrt(np.mean((te_sh[ok] - te_hs[ok]) ** 2))),
               'te_corr': float(np.corrcoef(te_sh[ok], te_hs[ok])[0, 1])})
    # R3: fixed geometry well-mixed reach (no ice, no bed), inflow at T_in; StreamHeat kernel vs hourly explicit
    # Euler with the Heat Source flux set (Heat Source's own update dT = F_total dt / (D rho c), plus mixing)
    ts = out['ts']
    n = len(ts)
    Q = np.full(n, 2.0)
    P = np.array([th['SHADE'], 1.0, 20000.0, 8.0, 0.5, 2.0, 0.0, 0.0])      # W 8 m, D 0.5 m, L 20 km
    tin = np.maximum(ts['T_in'].values, 0.5)
    r = core.run(Q, tin, tin, m, P)
    tw_sh = r['Tmean'][0]
    V, A = 20000 * 8 * 0.5, 20000 * 8.0
    T = tw_sh[0]
    tw_hs = np.zeros(n)
    for t in range(n):
        acc = 0.0
        for hstep in range(24):
            F = hs_net(T, s_abs[t], m['cloud'][t], m['rh'][t] / 100, m['Ta'][t], m['u10'][t], th['SHADE'], zs)
            T = T + 3600 * (F * A / (998.2 * 4182) + 2.0 * (tin[t] - T)) / V
            T = max(T, 0.0)
            acc += T
        tw_hs[t] = acc / 24
    warm = (tw_sh > 0.5) & (tw_hs > 0.5)
    r3.append({'basin': b, 'tw_bias_C': float(np.mean(tw_sh[warm] - tw_hs[warm])),
               'tw_rmse_C': float(np.sqrt(np.mean((tw_sh[warm] - tw_hs[warm]) ** 2))),
               'tw_corr': float(np.corrcoef(tw_sh[warm], tw_hs[warm])[0, 1]), 'n_days': int(warm.sum())})

res = {'what': __doc__.strip(),
       'R1_flux_terms': r1,
       'R2_equilibrium_temperature': {'per_basin': r2,
                                      'median_rmse_C': float(np.median([x['te_rmse_C'] for x in r2])),
                                      'median_bias_C': float(np.median([x['te_bias_C'] for x in r2])),
                                      'median_corr': float(np.median([x['te_corr'] for x in r2]))},
       'R3_reach_run': {'setup': 'Q 2 m3/s, width 8 m, depth 0.5 m, 20 km, StreamHeat WIND_FN 1.0, inflow = StreamHeat '
                                 'T_in; days where both are above 0.5 C',
                        'per_basin': r3, 'median_rmse_C': float(np.median([x['tw_rmse_C'] for x in r3])),
                        'median_bias_C': float(np.median([x['tw_bias_C'] for x in r3])),
                        'median_corr': float(np.median([x['tw_corr'] for x in r3]))}}
res['interpretation'] = ('Differences come from the empirical choices, not from the balance: Heat Source uses Dingman '
                         'emissivity 1.72 (e/T)^(1/7)(1 + 0.22 c^2), a linear wind function at 2 m (Dingman), vapour '
                         'pressure RH x e_sat(T_water) and Bowen 0.61 P/1000; StreamHeat uses Brutsaert + Crawford-'
                         'Duchon, Brady-Graves-Geyer at 7 m, RH x e_sat(T_air) and 0.6266 P/1013.')
res['pass'] = bool(res['R3_reach_run']['median_corr'] > 0.98 and res['R2_equilibrium_temperature']['median_corr'] > 0.95)
print({k: v for k, v in res.items() if k != 'what'})
write('reference.json', res)
