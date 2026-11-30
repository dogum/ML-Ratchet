"""Analytic and numerical checks of the StreamHeat core -> analytic.json

A1 equilibrium temperature: core Newton vs an independent brentq of the flux balance; kernel steady state; ice case
A2 steady state with advection and bed conduction vs brentq of the full steady balance; beta-identity (lumped box =
   1-D channel with uniform lateral inflow at steady state) for linearised fluxes
A3 daily closed-form step vs a fine-step ODE reference (scipy Radau, rtol 1e-10) over 2 years with varying flow
A4 ground-conduction kernel vs the analytic damped/lagged annual wave and the erfc step response
A5 wet-bulb (Stull 2011) and saturation vapour pressure vs MetPy (independent library)
A6 hydraulic geometry closes Q = W D v
"""
import math

from _common import sh, np, write
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from scipy.special import erfc
from streamheat import core, inflow
from streamheat.constants import (SIGMA, TK, RHOC, KAPPA_GROUND)

rng = np.random.default_rng(20261127)
res = {}


# ---------------------------------------------------------------- independent flux balance (written separately)
def H_ind(T, S, Ta, ea, U, p, shade, wfn):
    eps_c = 1.24 * (ea / (Ta + 273.15)) ** (1 / 7)
    clf = 0.3
    eps = clf + (1 - clf) * eps_c
    fw = wfn * (9.20 + 0.460 * (0.961 * U) ** 2) / 1.33322       # W m-2 hPa-1 (Brady et al. 1969 in SI)
    es = 6.1094 * math.exp(17.625 * T / (T + 243.04))
    sw = 0.94 * (1 - shade) * S
    lw = 0.97 * ((1 - shade) * eps + shade * 0.96) * 5.670374419e-8 * (Ta + 273.15) ** 4
    out = 0.97 * 5.670374419e-8 * (T + 273.15) ** 4
    return sw + lw - out - fw * (es - ea) - fw * 0.6266 * p / 1013.25 * (T - Ta)


def met_const(S, Ta, ea, U, p, n):
    clf = 0.3
    eps_c = inflow.emissivity_clear(np.array([ea]), np.array([Ta]))[0]
    eps = clf + (1 - clf) * eps_c
    m = {'Sin': np.full(n, S), 'LWsky': np.full(n, eps * SIGMA * (Ta + TK) ** 4),
         'LWveg': np.full(n, 0.96 * SIGMA * (Ta + TK) ** 4), 'f0': np.full(n, (9.20 + 0.460 * (0.961 * U) ** 2) / 1.33322),
         'ea': np.full(n, ea), 'cb': np.full(n, 0.6266 * p / 1013.25), 'Ta': np.full(n, Ta)}
    return m


def draw():
    Ta = rng.uniform(-5, 35)
    rh = rng.uniform(0.2, 1.0)
    ea = rh * 6.1094 * math.exp(17.625 * Ta / (Ta + 243.04))
    return dict(S=rng.uniform(0, 350), Ta=Ta, ea=ea, U=rng.uniform(0, 8), p=rng.uniform(750, 1030),
                shade=rng.uniform(0, 0.9), wfn=rng.uniform(0.3, 1.5))


# ---------------------------------------------------------------- A1
d_te, d_kernel, ice_ok = [], [], []
for i in range(2000):
    c = draw()
    m = met_const(c['S'], c['Ta'], c['ea'], c['U'], c['p'], 1)
    s_abs = 0.94 * (1 - c['shade']) * c['S']
    lw_in = 0.97 * ((1 - c['shade']) * m['LWsky'][0] + c['shade'] * m['LWveg'][0])
    te = core.equilibrium_temperature(s_abs, lw_in, c['wfn'] * m['f0'][0], c['ea'], m['cb'][0], c['Ta'], 10.0)
    te_ref = brentq(H_ind, -80, 90, args=(c['S'], c['Ta'], c['ea'], c['U'], c['p'], c['shade'], c['wfn']), xtol=1e-12)
    d_te.append(te - te_ref)
    if i < 300:
        n = 400
        mm = met_const(c['S'], c['Ta'], c['ea'], c['U'], c['p'], n)
        P = np.array([c['shade'], c['wfn'], 5000.0, 3.0, 0.4, 0.5, 0.25, 0.4])
        if te_ref > 0.5:
            r = core.run(np.full(n, 0.5), np.full(n, te_ref), np.full(n, te_ref), mm, P, rec=False)
            d_kernel.append(r['Tmean'][0, -1] - te_ref)
        elif te_ref < -1:
            r = core.run(np.full(n, 0.5), np.full(n, 0.0), np.full(n, 0.0), mm, P, rec=True)
            ice_ok.append(bool(abs(r['Tmean'][0, -1]) < 1e-12 and r['fl'][0, -1, core.FL.index('ice_m')] > 0
                               and np.all(np.diff(r['fl'][0, :, core.FL.index('ice_m')]) >= -1e-12)))
d_te = np.abs(d_te)
res['A1_equilibrium'] = {
    'what': 'Te = root of the net surface flux; core Newton vs independent brentq (2000 random conditions); kernel '
            'run 400 days with constant forcing and inflow/ground at Te; sub-zero Te -> water held at 0 C, ice grows',
    'max_abs_diff_C': float(d_te.max()), 'n': int(len(d_te)),
    'kernel_steady_max_abs_diff_C': float(np.max(np.abs(d_kernel))), 'kernel_n': len(d_kernel),
    'ice_cases_ok': f'{sum(ice_ok)}/{len(ice_ok)}',
    'pass': bool(d_te.max() < 1e-8 and np.max(np.abs(d_kernel)) < 1e-6 and all(ice_ok))}

# ---------------------------------------------------------------- A2
d_ss, d_beta = [], []
G_b, G_d = core.G_BED, core.G_DEEP
g_ser = 1 / (1 / G_b + 1 / G_d) if G_d > 0 else 0.0   # deep conduction is off by default
for i in range(300):
    c = draw()
    n = 600
    mm = met_const(c['S'], c['Ta'], c['ea'], c['U'], c['p'], n)
    q = math.exp(rng.uniform(math.log(0.05), math.log(50)))
    L = math.exp(rng.uniform(math.log(500), math.log(2e5)))
    aw, vm, bw, fd = rng.uniform(3, 10), rng.uniform(0.2, 1.0), 0.25, 0.4
    wm = aw * q ** 0.5
    dm = q / (wm * vm)
    tin, tdp = rng.uniform(2, 20), rng.uniform(2, 15)
    P = np.array([c['shade'], c['wfn'], L, wm, dm, q, bw, fd])
    r = core.run(np.full(n, q), np.full(n, tin), np.full(n, tdp), mm, P)
    a_s = L * wm
    tt = lambda T: (q * RHOC * (tin - T) + a_s * H_ind(T, c['S'], c['Ta'], c['ea'], c['U'], c['p'], c['shade'], c['wfn'])
                    + a_s * g_ser * (tdp - T))
    ref = brentq(tt, -50, 90, xtol=1e-12)
    if ref < 0.2:
        continue
    d_ss.append(r['Tmean'][0, -1] - ref)
d_ss = np.abs(d_ss)
# beta identity with exactly linear fluxes: steady box T = (Tin + beta Te)/(1 + beta); 1-D channel with uniform lateral
# inflow, solved by integrating dT/dx (RK45) from the upstream end, gives the same outlet temperature
for i in range(50):
    K, Te, Tin = rng.uniform(10, 50), rng.uniform(0, 30), rng.uniform(0, 20)
    q_lat, W, L = rng.uniform(1e-5, 1e-3), rng.uniform(2, 30), rng.uniform(1e3, 1e5)
    k = K * W / RHOC
    beta = k * L / (q_lat * L)
    box = (Tin + beta * Te) / (1 + beta)
    sol = solve_ivp(lambda x, T: [(q_lat * (Tin - T[0]) + k * (Te - T[0])) / (q_lat * x)], [1e-6, L],
                    [(q_lat * Tin + k * Te) / (q_lat + k)], rtol=1e-10, atol=1e-12)
    d_beta.append(abs(sol.y[0, -1] - box))
res['A2_steady_state'] = {
    'what': 'steady outlet temperature with constant forcing, advection (Tin) and bed conduction to deep ground; '
            'kernel after 600 days vs brentq of Q rho c (Tin - T) + A_s H(T) + A_bed G_series (Tdeep - T) = 0',
    'max_abs_diff_C': float(d_ss.max()), 'n': int(len(d_ss)),
    'beta_identity': 'box (Tin + beta Te)/(1 + beta) vs 1-D steady channel with uniform lateral inflow (RK45)',
    'beta_identity_max_abs_diff_C': float(max(d_beta)),
    'pass': bool(d_ss.max() < 1e-6 and max(d_beta) < 1e-6)}

# ---------------------------------------------------------------- A3 fine-step ODE reference
spec = sh.ws.generate_basins(1, rng=11, prior='default', regulation=False)[0]
spec.update({'lat': 33.0, 'elev_mean_m': 300.0, 'elev_min_m': 100, 'elev_max_m': 600, 'p_mean': 3.0, 'area_km2': 400})
spec['climate'].update({'T_ann': 18.0, 'T_amp': 9.0})
f = sh.ws.generate_weather(spec, '2000-01-01', '2002-12-31', rng=5)
out = sh.simulate(spec, f, '2001-01-01', '2002-12-31', params={'SHADE': 0.3, 'NET': 1.5})
ts = out['ts']
assert ts['ice_m'].max() == 0
th = out['params']['thermal']
kp = out['params']['kernel']
fl_V = ts['V_m3'].values
fl_Qin = ts['Q_in_m3s'].values
Q = ts['Q_m3s'].values
A_s = ts['A_s_m2'].values
met = sh.simulate.__globals__['met_for'](out['hydro'], f)
i0 = len(met['Ta']) - len(ts)
sl = slice(i0, None)
m = {k: np.asarray(v)[sl] for k, v in met.items()}
s_abs = 0.94 * (1 - th['SHADE']) * m['Sin']
lw_in = 0.97 * ((1 - th['SHADE']) * m['LWsky'] + th['SHADE'] * m['LWveg'])
fu = th['WIND_FN'] * m['f0']
a_bed = kp['LEN'] * kp['WM']
Tin = ts['T_in'].values
Tdp = ts['T_gw'].values
# initial state: the kernel's state at the start of the reported window (end of warm-up day)
v_prev = None
T0 = ts['Tw_end'].values[0]
Ts0 = ts['T_sed'].values[0]
V_prev = fl_V[0]
ref_mean = [np.nan]
for d in range(1, len(ts)):
    V0, V1 = V_prev, fl_V[d]
    qin, q = fl_Qin[d], Q[d]
    def rhs(t, y):
        T, Ts, _ = y
        V = V0 + (V1 - V0) * t / 86400.0
        h = core.surface_flux(T, s_abs[d], lw_in[d], fu[d], m['ea'][d], m['cb'][d], m['Ta'][d])[0]
        dT = (qin * (Tin[d] - T) + (A_s[d] * h + A_s[d] * G_b * (Ts - T)) / RHOC) / V
        dTs = (G_b * (T - Ts) + G_d * (Tdp[d] - Ts)) / core.C_SED
        return [dT, dTs, T]
    sol = solve_ivp(rhs, [0, 86400.0], [T0, Ts0, 0.0], method='Radau', rtol=1e-10, atol=1e-10)
    T0, Ts0 = sol.y[0, -1], sol.y[1, -1]
    ref_mean.append(sol.y[2, -1] / 86400.0)
    V_prev = V1
ref_mean = np.array(ref_mean)
err = ts['Tw'].values[1:] - ref_mean[1:]
res['A3_fine_ode'] = {
    'what': 'daily closed-form step (fluxes linearised about the day mean, sediment backward Euler) vs a fine-step '
            'Radau solution (rtol 1e-10) of the same continuous equations with daily-constant forcing, linear '
            'volume change and the full nonlinear fluxes; 2 years, generated warm basin, varying flow',
    'n_days': int(len(err)), 'rmse_C': float(np.sqrt(np.mean(err ** 2))), 'max_abs_C': float(np.max(np.abs(err))),
    'mean_bias_C': float(err.mean()), 'tw_std_C': float(ts['Tw'].std()),
    'tau_days_range': [float(ts['tau_d'].min()), float(ts['tau_d'].max())],
    'pass': bool(np.sqrt(np.mean(err ** 2)) < 0.05)}

# ---------------------------------------------------------------- A4 conduction kernel
w_ = 2 * np.pi / 365.25
t = np.arange(365 * 25)
surf = 10 + 10 * np.cos(w_ * t)
rows = []
for z in (0.3, 1.0, 3.0, 10.0):
    g = inflow.ground_temperature(surf[365 * 5:], z, history=surf[:365 * 5])
    tt = t[365 * 5:]
    A = np.column_stack([np.ones(len(tt)), np.cos(w_ * tt), np.sin(w_ * tt)])
    cc, *_ = np.linalg.lstsq(A[-3650:], g[-3650:], rcond=None)
    amp = math.hypot(cc[1], cc[2]) / 10
    lag = (math.atan2(cc[2], cc[1]) % (2 * np.pi)) / w_
    dd = math.sqrt(2 * KAPPA_GROUND / w_)
    rows.append({'z_m': z, 'amp_ratio': amp, 'amp_analytic': math.exp(-z / dd), 'lag_days': lag,
                 'lag_analytic_days': (z / dd) / w_, 'mean': float(cc[0])})
step_err = 0
tails = {}
for z in (0.5, 2.0, 8.0):
    # unit step on day 10 after 10 years at 0: inside the kernel window (1825 days) the response must be the erfc
    # first-passage CDF exactly (the tail term holds the old mean, 0, until the step is older than the window)
    s = np.concatenate([np.zeros(10), np.ones(1800)])
    g = inflow.ground_temperature(s, z, history=np.zeros(3650))
    k = np.arange(1, 1801)
    ana = erfc(z / (2 * np.sqrt(KAPPA_GROUND * k)))
    step_err = max(step_err, float(np.max(np.abs(g[10:] - ana))))
    tails[str(z)] = inflow.conduction_weights(z)[1]
res['A4_conduction_kernel'] = {
    'what': 'groundwater/soil temperature = half-space conduction of the surface series (Carslaw & Jaeger 1959). '
            'Annual wave: amplitude exp(-z/d) and lag z/d (d = sqrt(2 kappa/omega) = %.2f m); step: erfc(z/2sqrt(kappa t))'
            % math.sqrt(2 * KAPPA_GROUND / w_),
    'annual_wave': rows,
    'max_amp_rel_err': float(max(abs(r['amp_ratio'] - r['amp_analytic']) / r['amp_analytic'] for r in rows)),
    'max_lag_err_days': float(max(abs(r['lag_days'] - r['lag_analytic_days']) for r in rows)),
    'step_max_abs_err': step_err, 'tail_mass_beyond_5y': tails,
    'note': 'output is the end-of-day value of a daily-mean input (lags 0.5 day shorter than mid-day); for z = 10 m '
            'the annual wave is 1.7 % of the surface amplitude and the 5-year truncation (tail -> older mean) adds '
            '< 1 % of the surface amplitude'}
res['A4_conduction_kernel']['max_amp_abs_err_frac_of_surface'] = float(max(abs(r['amp_ratio'] - r['amp_analytic']) for r in rows))
res['A4_conduction_kernel']['max_lag_err_days_z_le_3m'] = float(max(abs(r['lag_days'] - r['lag_analytic_days']) for r in rows if r['z_m'] <= 3))
res['A4_conduction_kernel']['pass'] = bool(res['A4_conduction_kernel']['max_amp_abs_err_frac_of_surface'] < 0.01
                                           and res['A4_conduction_kernel']['max_lag_err_days_z_le_3m'] < 1.0
                                           and step_err < 1e-9)

# ---------------------------------------------------------------- A5 MetPy
try:
    import metpy.calc as mpc
    from metpy.units import units
    T = rng.uniform(-10, 40, 400)
    RH = rng.uniform(10, 99, 400)
    ours = inflow.wet_bulb(T, RH)
    p = np.full(400, 1000.0)
    td = mpc.dewpoint_from_relative_humidity(T * units.degC, RH / 100 * units.dimensionless)
    mp = mpc.wet_bulb_temperature(p * units.hPa, T * units.degC, td).to('degC').magnitude
    es_ours = inflow.esat_hpa(T)
    es_mp = mpc.saturation_vapor_pressure(T * units.degC).to('hPa').magnitude
    res['A5_metpy'] = {
        'what': 'wet-bulb (Stull 2011 empirical) vs MetPy %s wet_bulb_temperature (Normand psychrometric, 1000 hPa); '
                'Magnus e_s (Alduchov & Eskridge 1996) vs MetPy saturation_vapor_pressure (Bolton 1980)' % __import__('metpy').__version__,
        'wetbulb_mae_C': float(np.mean(np.abs(ours - mp))), 'wetbulb_max_abs_C': float(np.max(np.abs(ours - mp))),
        'esat_max_rel_err': float(np.max(np.abs(es_ours / es_mp - 1))),
        'pass': bool(np.mean(np.abs(ours - mp)) < 0.5 and np.max(np.abs(es_ours / es_mp - 1)) < 0.005)}
except ImportError as ex:
    res['A5_metpy'] = {'skipped': str(ex)}

# ---------------------------------------------------------------- A6 hydraulic geometry
errs = []
for i in range(200):
    th_ = {'AW': rng.uniform(2, 15), 'VM': rng.uniform(0.1, 1.5), 'NET': 1.0, 'SHADE': 0, 'WIND_FN': 1, 'B_W': rng.uniform(0.05, 0.5),
           'F_D': rng.uniform(0.25, 0.6)}
    q = math.exp(rng.uniform(-3, 6))
    from streamheat.simulate import kernel_params
    P = kernel_params(th_, 1000.0, q)
    errs.append(abs(P[3] * P[4] * th_['VM'] / q - 1))
res['A6_hydraulic_geometry'] = {'what': 'W_m D_m VM = Q_m at the reference flow', 'max_rel_err': float(max(errs)),
                                'pass': bool(max(errs) < 1e-12)}
res['all_pass'] = all(v.get('pass', True) for v in res.values() if isinstance(v, dict))
for k, v in res.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ('what', 'annual_wave')} if isinstance(v, dict) else v)
write('analytic.json', res)
