"""StreamHeat simulate(): WaterSim hydrology -> inflow temperatures -> channel heat budget -> daily water temperature,
heat ledger, flow components and labels."""
import time

import numpy as np
import pandas as pd

from . import core, inflow
from .constants import THERMAL_PARAMS, THERMAL_NAMES, GW_SHARE_DEFAULT, DAY, RHOC
from ._ws import ws

HYDRO_KW = ('model', 'snow', 'routing')


def default_params(model='hbv'):
    p = {k: v[0] for k, v in THERMAL_PARAMS.items()}
    p['GW_SHARE'] = GW_SHARE_DEFAULT.get(model, 1.0)
    return p


def split_params(params):
    """Split a flat params dict into (thermal, hydrology). Thermal names are in THERMAL_PARAMS (+ QREF, LEN)."""
    th, hy = {}, {}
    for k, v in (params or {}).items():
        if k in THERMAL_PARAMS or k in ('QREF', 'LEN'):
            th[k] = v
        else:
            hy[k] = v
    return th, hy


def resolve_thermal(spec, params, model):
    """defaults < spec['thermal'] < params. Returns (dict, source dict)."""
    p = default_params(model)
    src = {k: 'default' for k in p}
    for layer, name in ((spec.get('thermal') or {}, 'spec'), (split_params(params)[0], 'params')):
        for k, v in layer.items():
            if k not in THERMAL_PARAMS and k not in ('QREF', 'LEN'):
                raise KeyError(f'unknown thermal parameter {k!r}; known: {THERMAL_NAMES + ["QREF", "LEN"]}')
            if v is None:
                continue
            p[k] = float(v)
            src[k] = name
    for k, (d, lo, hi, *_r) in THERMAL_PARAMS.items():
        if not lo <= p[k] <= hi:
            raise ValueError(f'thermal parameter {k}={p[k]} outside its range [{lo}, {hi}]')
    return p, src


def _heat_window(df_index, start, end, heat_spinup):
    s = pd.Timestamp(start) if start is not None else df_index[0]
    e = pd.Timestamp(end) if end is not None else df_index[-1]
    s0 = s - pd.Timedelta(days=int(heat_spinup))
    cyclic = s0 < df_index[0]
    if cyclic:
        s0 = s
    return s, e, s0, cyclic


def inflow_temperatures(ts, met, th, dates, cache=None):
    """Component temperatures and the flow-weighted inflow temperature from the WaterSim series `ts`.
    cache: optional dict reused across parameter sets on the same hydrology (conduction results by depth)."""
    cache = {} if cache is None else cache
    if 'surf' not in cache:
        cache['surf'] = inflow.surface_temperature(met['Ta'], ts['SCA'].values)
        cache['wb'] = inflow.wet_bulb(met['Ta'], met['rh'])
        cache['quick'] = np.maximum(inflow.ema(cache['wb'], 1.0), 0.0)
    t_surf = cache['surf']

    def cond(z):
        k = ('cond', round(float(z), 6))
        if k not in cache:
            cache[k] = inflow.ground_temperature(t_surf, z)
        return cache[k]
    t_soil = np.maximum(cond(th['SOIL_DEPTH']), 0.0)
    melt, liq = ts['melt'].values, ts['liquid_input'].values
    t_gw = cond(th['GW_DEPTH'])
    if th.get('W_ADV', 0.0) > 0.0:
        # advective recharge: the aquifer also remembers the temperature of the water that recharged it
        # (snowmelt at MELT_T, rain at the soil temperature), volume-weighted with memory TAU_GW
        m = np.minimum(np.maximum(melt, 0), np.maximum(liq, 0))
        heat = m * th['MELT_T'] + (np.maximum(liq, 0) - m) * t_soil
        num = inflow.ema(heat, th['TAU_GW'])
        den = inflow.ema(np.maximum(liq, 0), th['TAU_GW'])
        t_adv = np.where(den > 1e-9, num / np.maximum(den, 1e-12), t_gw)          # not cached (continuous params)
        t_gw = (1.0 - th['W_ADV']) * t_gw + th['W_ADV'] * t_adv
    t_gw = np.maximum(t_gw + th['GW_OFFSET'], 0.0)
    t_wb = cache['wb']
    t_quick = cache['quick']
    fm_q = inflow.melt_share(melt, liq, th['TAU_QUICK'])
    fm_i = inflow.melt_share(melt, liq, th['TAU_INTER'])
    T_q = fm_q * th['MELT_T'] + (1 - fm_q) * t_quick
    T_i = fm_i * th['MELT_T'] + (1 - fm_i) * t_soil
    gs = th['GW_SHARE']
    T_b = gs * t_gw + (1 - gs) * t_soil
    comp = np.column_stack([ts['Q_quick_routed'].values, ts['Q_inter_routed'].values, ts['Q_base_routed'].values])
    comp = np.maximum(comp, 0.0)
    tot = comp.sum(1)
    frac = np.where(tot[:, None] > 1e-12, comp / np.where(tot > 1e-12, tot, 1.0)[:, None], np.array([0, 0, 1.0]))
    T_in = frac[:, 0] * T_q + frac[:, 1] * T_i + frac[:, 2] * T_b
    melt_frac = frac[:, 0] * fm_q + frac[:, 1] * fm_i
    gw_frac = frac[:, 2] * gs
    return {'T_in': T_in, 'T_gw': t_gw, 'T_soil': t_soil, 'T_quick': T_q, 'T_inter': T_i, 'T_base': T_b,
            'T_surface': t_surf, 'T_wetbulb': t_wb, 'frac_quick': frac[:, 0], 'frac_inter': frac[:, 1],
            'frac_base': frac[:, 2], 'frac_melt': melt_frac, 'frac_gw': gw_frac}


def kernel_params(th, length_m, qref):
    """Kernel parameter vector in core.KP order."""
    L = th.get('LEN') or th['NET'] * length_m
    wm = th['AW'] * qref ** 0.5
    dm = qref / (wm * th['VM'])
    return np.array([th['SHADE'], th['WIND_FN'], L, wm, dm, qref, th['B_W'], th['F_D']], float)


def met_for(hout, forcing):
    """Kernel meteorology on the hydrology run's dates."""
    df, meta, _notes = ws.forcing.prepare(forcing)
    sp = hout['spec']
    net = bool(sp.get('srad_is_net') or meta.get('srad_is_net'))
    df = df.loc[hout['ts'].index[0]:hout['ts'].index[-1]]
    if len(df) != len(hout['ts']):
        raise ValueError('forcing does not cover the hydrology run window')
    F, rso = ws.forcing.engine_matrix(df, float(sp['lat']), float(sp['forcing_elev_m']), srad_is_net=net)
    return inflow.met_arrays(F, rso, df, float(sp['forcing_elev_m']))


def simulate(spec, forcing, start=None, end=None, params=None, rng=None, model='hbv', snow='degree_day',
             routing='uh', discharge='sim', q_obs=None, heat_spinup=365, hydro=None, obs_noise=None, labels=True,
             init=None, mode='box', nseg=20):
    """Simulate daily stream temperature at a basin outlet.

    spec       WaterSim basin spec (contract fields; `spec['thermal']` may hold thermal parameters)
    forcing    DataFrame (UTC daily index; P, T_mean, T_min, T_max, SRAD, vp, wind[, pressure, SWE_era5]) or
               (DataFrame, meta) or a parquet path (WaterSim conventions; ERA5-Land net SRAD is converted)
    start/end  inclusive reported window (default: whole forcing)
    params     flat dict: thermal parameters (THERMAL_PARAMS, plus QREF m3/s, LEN m) and any WaterSim parameter
    rng        seed/Generator for observation noise (the physics is deterministic)
    model, snow, routing   WaterSim choices (default HBV + degree-day snow + gamma channel UH)
    discharge  'sim' (WaterSim Q) or 'obs' (q_obs, a Series of m3/s, replaces Q where present; components scaled)
    heat_spinup days of warm-up before `start` (taken from the forcing; else the first year is run twice, cyclic)
    hydro      a precomputed WaterSim simulate() output covering the run (skips the hydrology)
    obs_noise  None / True / dict(sigma, rho, bias_sd, round): adds ts['Tw_obs'] (sensor-like noise drawn with rng)
    init       a previous out['final_state'] (no heat warm-up). It reuses that run's reference discharge 'qref'
               unless QREF is given, so a chain matches one continuous run that uses the same QREF. Box mode only:
               final_state holds the box solver's state, so a reach run cannot be restarted from it (ValueError)
    mode       'box' (lumped well-mixed channel network, default) or 'reach' (1-D finite-volume main channel with
               nseg segments, reach.py; ts['Tw'] is then the reach outlet and ts['Tw_box'] the box)
    Returns a dict: ts (daily), ledger, labels, params, param_source, hydro (WaterSim out), final_state, wall_s.
    """
    t0 = time.time()
    rng = np.random.default_rng(rng)
    th, src = resolve_thermal(spec, params, model)
    _, hy = split_params(params)
    if init is not None and mode == 'reach':     # 29 Nov 2026 (review): the reach profile and ice are not in final_state
        raise ValueError("init (restart) is supported for mode='box' only; run mode='reach' as one continuous call")
    fdf, fmeta = ws.forcing.as_frame(forcing)
    s, e, s0, cyclic = _heat_window(fdf.index, start, end, 0 if init is not None else heat_spinup)
    if hydro is None:
        hout = ws.simulate(spec, (fdf, fmeta), str(s0.date()), str(e.date()), model=model, snow=snow,
                           routing=routing, params=hy or None, labels=False)
    else:
        hout = dict(hydro)
        hts = hydro['ts']
        if hts.index[0] > s0 or hts.index[-1] < e:
            raise ValueError('hydro output does not cover the heat window')
        hout['ts'] = hts.loc[:e]
    # inflow temperatures and meteorology on the whole hydrology record (history for the conduction kernel and
    # the melt-share memory), then cut to the heat window [s0, e]
    met_all = met_for(hout, (fdf, fmeta))
    T_all = inflow_temperatures(hout['ts'], met_all, th, hout['ts'].index)
    j0 = int(np.searchsorted(hout['ts'].index.values, np.datetime64(s0)))
    ts_h = hout['ts'].iloc[j0:]
    met = {k: np.asarray(v)[j0:] for k, v in met_all.items()}
    T = {k: np.asarray(v)[j0:] for k, v in T_all.items()}
    hout['ts'] = ts_h
    Q = ts_h['Q_m3s'].values.astype(float).copy()
    q_src = np.zeros(len(Q), bool)
    if discharge == 'obs':
        if q_obs is None:
            raise ValueError("discharge='obs' needs q_obs (Series of m3/s)")
        qo = pd.Series(q_obs).reindex(ts_h.index).values.astype(float)
        ok = np.isfinite(qo) & (qo >= 0)
        Q[ok] = qo[ok]
        q_src = ok
    # reference discharge sets the channel geometry: an explicit QREF wins, else a restart reuses the one its chain started
    # with (final_state['qref']), else this window's mean flow (review 29 Nov 2026: geometry must not jump at a restart)
    qref = float(th.get('QREF') or (init or {}).get('qref') or max(np.nanmean(Q), 1e-4))
    length_m = float(hout['channel']['length_km']) * 1000.0
    P = kernel_params(th, length_m, qref)
    Qk = np.maximum(Q, 1e-4 * qref)
    if init is not None:
        state = np.array(init['heat_state'], float).reshape(1, 5)
        spin = 'init'
    elif cyclic:
        n1 = min(365, len(Qk))
        r0 = core.run(Qk[:n1], T['T_in'][:n1], T['T_gw'][:n1], {k: met[k][:n1] for k in met}, P)
        state = r0['state']
        spin = f'cyclic: first {n1} days run once as warm-up'
    else:
        state = None
        spin = f'forcing {s0.date()}..{(s - pd.Timedelta(days=1)).date()}'
    r = core.run(Qk, T['T_in'], T['T_gw'], met, P, state=state, rec=True)
    fl = r['fl'][0]
    i0 = int(np.searchsorted(ts_h.index.values, np.datetime64(s)))
    sl = slice(i0, len(Qk))
    idx = ts_h.index[sl]
    FL = {k: fl[sl, j] for j, k in enumerate(core.FL)}
    # equilibrium temperature (open water under this run's shade and wind function)
    s_abs = (1 - 0.06) * (1 - th['SHADE']) * met['Sin']
    lw_in = 0.97 * ((1 - th['SHADE']) * met['LWsky'] + th['SHADE'] * met['LWveg'])
    fu = th['WIND_FN'] * met['f0']
    te = np.zeros(len(Qk))
    core.equilibrium_series(s_abs, lw_in, fu, met['ea'], met['cb'], met['Ta'], te)
    tw = r['Tmean'][0]
    # linearised exchange coefficient and heat-exchange number beta = K A_s / (rho c Q)
    kx = 4 * 0.97 * 5.670374419e-8 * (tw + 273.15) ** 3 + fu * inflow.esat_hpa(tw) * 17.625 * 243.04 / \
        (tw + 243.04) ** 2 + fu * met['cb']
    asurf = fl[:, 14]
    out_ts = {}
    out_ts['Tw'] = tw[sl]
    out_ts['Tw_end'] = r['Tend'][0][sl]
    out_ts['T_air'] = met['Ta'][sl]
    out_ts['T_e'] = te[sl]
    for k in ('T_in', 'T_gw', 'T_soil', 'T_quick', 'T_inter', 'T_base', 'T_surface', 'T_wetbulb'):
        out_ts[k] = T[k][sl]
    out_ts['T_sed'] = FL['T_sed']
    out_ts['Q_m3s'] = Qk[sl]
    out_ts['Q_obs_used'] = q_src[sl]
    out_ts['Q_in_m3s'] = FL['Q_in']
    out_ts['V_m3'] = FL['V']
    out_ts['A_s_m2'] = FL['A_s']
    out_ts['width_m'] = FL['width']
    out_ts['depth_m'] = FL['depth']
    out_ts['tau_d'] = FL['V'] / Qk[sl] / DAY
    out_ts['K_exch'] = kx[sl]
    out_ts['beta'] = kx[sl] * asurf[sl] / (RHOC * Qk[sl])
    out_ts['ice_m'] = FL['ice_m']
    out_ts['f_open'] = FL['f_open']
    for k in ('frac_quick', 'frac_inter', 'frac_base', 'frac_melt', 'frac_gw'):
        out_ts[k] = T[k][sl]
    # mean surface fluxes over the exchange surface, W m-2 (positive into the water)
    for k in ('sw', 'lw_in', 'lw_out', 'evap', 'conv'):
        out_ts['H_' + k] = FL[k] / (FL['A_s'] * DAY)
    out_ts['H_bed'] = FL['bed'] / (FL['A_s'] * DAY)
    out_ts['H_net'] = sum(out_ts[k] for k in ('H_sw', 'H_lw_in', 'H_lw_out', 'H_evap', 'H_conv'))
    # hydrology (mm/day over the basin) carried through
    for k in ('P', 'rain', 'snowfall', 'melt', 'liquid_input', 'SWE', 'SCA', 'ET', 'Q', 'Q_quick_routed',
              'Q_inter_routed', 'Q_base_routed', 'soil', 'groundwater'):
        if k in ts_h:
            out_ts['h_' + k] = ts_h[k].values[sl]
    led_reach = None
    if mode == 'reach':
        from .reach import run_reach
        rr = run_reach(Qk, T['T_in'], met, th, length_m, qref, nseg=nseg)
        out_ts['Tw_box'] = out_ts['Tw']
        out_ts['Tw'] = rr['Tw'][sl]
        fr = rr['fl'][sl]
        from .reach import FLR
        led_reach = {k: float(fr[:, j].sum()) / 1e9 for j, k in enumerate(FLR) if k not in ('unused', 'V', 'A_s')}
        scale = sum(abs(led_reach[k]) for k in ('sw', 'lw_in', 'lw_out', 'evap', 'conv', 'adv_in', 'adv_out'))
        led_reach['closure_rel'] = abs(led_reach['resid']) / max(scale, 1e-30)
        led_reach['ok'] = bool(led_reach['closure_rel'] < 1e-10)
        led_reach['profile_mean_C'] = rr['profile'].tolist()
    elif mode != 'box':
        raise ValueError("mode must be 'box' or 'reach'")
    out_ts = pd.DataFrame(out_ts, index=idx)
    if obs_noise:
        out_ts['Tw_obs'] = temperature_obs(out_ts['Tw'].values, rng,
                                           **(obs_noise if isinstance(obs_noise, dict) else {}))
    led = ledger(FL)
    out = {'ts': out_ts, 'ledger': led, 'params': {'thermal': th, 'hydro': hout['params'], 'kernel': dict(zip(core.KP, P))},
           'param_source': src, 'hydro': hout, 'spinup': spin, 'model': model, 'snow': snow, 'routing': routing,
           'discharge': discharge, 'spec': hout['spec'], 'mode': mode, 'ledger_reach': led_reach,
           'final_state': {'heat_state': r['state'][0].tolist(), 'date': str(idx[-1].date()), 'qref': qref}}
    if labels:
        from .labels import compute_labels
        out['labels'] = compute_labels(out)
    out['wall_s'] = time.time() - t0
    return out


def ledger(FL):
    """Energy ledger over the reported window (GJ). Inputs (+ into the water/sediment/ice system) = storage change."""
    terms = ['sw', 'lw_in', 'lw_out', 'evap', 'conv', 'deep', 'bed_area', 'adv_in', 'adv_out']
    stores = ['dE_water', 'dE_sed', 'dE_ice']
    led = {k: float(FL[k].sum()) / 1e9 for k in terms + stores}
    fin = sum(led[k] for k in terms)
    dst = sum(led[k] for k in stores)
    scale = sum(abs(led[k]) for k in terms)
    daily_scale = np.sum([np.abs(FL[k]) for k in terms], axis=0)
    rel_daily = np.abs(FL['resid']) / np.maximum(daily_scale, 1e-30)
    led.update({'sum_fluxes': fin, 'sum_storage': dst, 'closure_GJ': fin - dst,
                'closure_rel': abs(fin - dst) / max(scale, 1e-30), 'max_daily_residual_rel': float(rel_daily.max()),
                'units': 'GJ over the window; + = energy into the stream (reference 0 degC liquid water)'})
    led['ok'] = bool(led['closure_rel'] < 1e-10 and led['max_daily_residual_rel'] < 1e-9)
    return led


def temperature_obs(tw, rng, sigma=0.15, rho=0.7, bias_sd=0.1, round_to=0.1):
    """Sensor-like daily-mean water temperature: AR(1) error (sigma, rho), a constant bias ~ N(0, bias_sd), and
    rounding to 0.1 degC (USGS NWIS reporting). Values are kept >= 0."""
    rng = np.random.default_rng(rng)
    n = len(tw)
    e = np.zeros(n)
    z = rng.standard_normal(n)
    for i in range(n):
        e[i] = (rho * e[i - 1] if i else 0.0) + np.sqrt(1 - rho ** 2) * sigma * z[i]
    y = np.asarray(tw) + e + rng.normal(0, bias_sd)
    if round_to:
        y = np.round(y / round_to) * round_to
    return np.maximum(y, 0.0)
