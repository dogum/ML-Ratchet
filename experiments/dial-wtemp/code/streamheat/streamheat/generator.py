"""Random basins and thermal parameters for simulation training (WaterSim hydrology + StreamHeat thermal priors),
and a fast bank builder.

    specs = generate_basins(100, rng=0)                       # WaterSim 'default' prior + thermal prior
    specs = generate_basins(100, rng=0, prior='camels')       # jittered real attributes of allowed donor basins
    specs = generate_basins(100, rng=0, wide=2.0)             # domain randomisation: thermal ranges x2 (log space)
    bank  = generate_bank(200, rng=1, years=4)                # arrays: forcing, Q, Tw, Tw_obs, labels
"""
import math
import os

import numpy as np
import pandas as pd

from .constants import THERMAL_PARAMS, GW_SHARE_DEFAULT
from ._ws import ws

# Thermal prior: name -> (kind, lo, hi). 'lu' log-uniform, 'u' uniform. SHADE is attribute-driven (below).
THERMAL_PRIOR = {
    'WIND_FN': ('lu', 0.35, 1.4),
    'AW': ('lu', 3.5, 11.0),
    'VM': ('lu', 0.25, 1.0),
    'B_W': ('u', 0.12, 0.38),
    'F_D': ('u', 0.30, 0.50),
    'NET': ('lu', 0.6, 4.0),
    'GW_OFFSET': ('u', 0.0, 2.5),
    'GW_DEPTH': ('lu', 1.5, 20.0),
    'GW_SHARE': ('u', 0.5, 1.0),
    'SOIL_DEPTH': ('lu', 0.2, 1.2),
    'MELT_T': ('u', 0.0, 1.5),
    'TAU_QUICK': ('lu', 1.0, 5.0),
    'TAU_INTER': ('lu', 4.0, 30.0),
}
PRIOR_NOTES = """Thermal prior (StreamHeat generator, v1):
- SHADE = clip(0.75 forest_frac 12 / (12 + W_est) + N(0, 0.12), 0, 0.9): riparian canopy shades narrow streams
  (W_est = 6 sqrt(Q_est), Q_est = 0.4 p_mean area / 86.4 m3/s).
- WIND_FN, AW, VM, NET, GW_DEPTH, SOIL_DEPTH, TAU_*: log-uniform; B_W, F_D, GW_OFFSET, GW_SHARE, MELT_T: uniform
  (ranges in THERMAL_PRIOR). GR4J's GW_SHARE is drawn in [0.25, 0.75] (no groundwater store).
- wide=k stretches every range by k around its centre (log space for log-uniform), clipped to the hard bounds
  in constants.THERMAL_PARAMS (domain randomisation, arm S2).
- The dev-calibrated prior (calibrate_dev.py) may replace these ranges; see README."""


def _draw(rng, kind, lo, hi, wide, name):
    blo, bhi = THERMAL_PARAMS[name][1], THERMAL_PARAMS[name][2]
    if kind == 'lu':
        c, h = 0.5 * (math.log(lo) + math.log(hi)), 0.5 * (math.log(hi) - math.log(lo)) * wide
        x = math.exp(rng.uniform(c - h, c + h))
    else:
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo) * wide
        x = rng.uniform(c - h, c + h)
    return float(min(max(x, blo), bhi))


def thermal_from_attributes(spec, rng, model='hbv', wide=1.0, prior=None):
    """Draw one thermal parameter set for a basin spec."""
    rng = np.random.default_rng(rng)
    pr = dict(THERMAL_PRIOR)
    if prior:
        pr.update(prior)
    if model == 'gr4j':
        pr['GW_SHARE'] = ('u', 0.25, 0.75)
    th = {k: _draw(rng, *v, wide, k) for k, v in pr.items()}
    ff = float(spec.get('forest_frac') or 0.5)
    q_est = 0.4 * float(spec.get('p_mean') or 2.5) * float(spec.get('area_km2') or 300) / 86.4
    w_est = 6.0 * math.sqrt(max(q_est, 1e-3))
    base = 0.75 * ff * 12.0 / (12.0 + w_est)
    th['SHADE'] = float(np.clip(base + rng.normal(0, 0.12 * wide), 0.0, 0.9))
    return th


def generate_basins(n, rng=None, prior='default', models=('hbv', 'sacsma', 'vic_lite', 'gr4j'),
                    snows=('degree_day', 'energy_balance'), wide=1.0, donors=None, thermal_prior=None):
    """n random basin specs. Each spec has WaterSim fields and parameters (spec['params']), a chosen hydrology
    structure (spec['hydro'] = {'model', 'snow', 'routing'}) and thermal parameters (spec['thermal']).
    prior: 'default' (WaterSim parametric prior) or 'camels' (jittered attributes of `donors`, a DataFrame of
    allowed real basins; default = rules.donor_table())."""
    rng = np.random.default_rng(rng)
    kw = {}
    if prior == 'camels':
        if donors is None:
            from .rules import donor_table
            donors = donor_table()
        kw['attributes'] = donors
    specs = ws.generate_basins(n, rng=rng, prior=prior, regulation=False, **kw)
    for s in specs:
        m = str(rng.choice(models))
        s['hydro'] = {'model': m, 'snow': str(rng.choice(snows)), 'routing': 'uh'}
        s['thermal'] = thermal_from_attributes(s, rng, m, wide, thermal_prior)
        s['thermal_prior'] = {'wide': wide}
    return specs


FORCING_COLS = ['P', 'T_mean', 'T_min', 'T_max', 'SRAD', 'vp', 'wind']


def basin_forcing(spec, rng, years, source='weather', start='2001-01-01'):
    """Forcing for a generated basin: 'weather' (WaterSim's stochastic generator with the spec's climate) or
    'real' (a random allowed real window: the donor's forcing for camels-prior specs, else any allowed basin;
    rules.free_forcing enforces the WTEMP split). Returns (df, meta, info)."""
    rng = np.random.default_rng(rng)
    if source == 'weather':
        s0 = pd.Timestamp(start)
        e = s0 + pd.DateOffset(years=years + 1) - pd.Timedelta(days=1)
        df = ws.generate_weather(spec, str(s0.date()), str(e.date()), rng=rng)
        return df, {'srad_is_net': False}, {'source': 'weather', 'start': str(s0.date()), 'end': str(e.date()),
                                            'sim_start': str((s0 + pd.DateOffset(years=1)).date())}
    from .rules import free_forcing
    df, meta, info = free_forcing(rng, years=years, basin_id=spec.get('donor_id'))
    if rng.random() < 0.5:
        df, pert = ws.forcing.perturb(df, rng)
        info['perturb'] = pert
    return df, meta, info


def generate_bank(n, rng=None, years=4, prior='mix', forcing='mix', wide=1.0, obs_noise=True, donors=None,
                  keep_ts=False, thermal_prior=None):
    """Simulate n random basins for `years` years each (after a one-year warm-up). Returns dict:
    'forcing' (n, T, 7) float32 in FORCING_COLS order (as the model sees it: SRAD incoming W m-2, vp Pa),
    'Q' (n, T) m3/s, 'Tw' (n, T), 'Tw_obs' (n, T), 'dates' (list of index arrays), 'labels' DataFrame,
    'specs' list. prior/forcing 'mix' alternates 'default'/'camels' and 'weather'/'real'."""
    from .simulate import simulate
    rng = np.random.default_rng(rng)
    T = None
    rows, F, Qs, Tw, To, dates, specs, tss = [], [], [], [], [], [], [], []
    i = 0
    while len(rows) < n:
        pr = prior if prior != 'mix' else ('default' if i % 2 == 0 else 'camels')
        fs = forcing if forcing != 'mix' else ('weather' if (i // 2) % 2 == 0 else 'real')
        if pr == 'camels':
            fs = 'real'
        i += 1
        sp = generate_basins(1, rng, prior=pr, wide=wide, donors=donors, thermal_prior=thermal_prior)[0]
        sp['id'] = f'sim{len(rows):06d}'
        try:
            df, meta, info = basin_forcing(sp, rng, years, fs)
            h = sp['hydro']
            out = simulate(sp, (df, meta), info['sim_start'], None, rng=rng, obs_noise=obs_noise, **h)
        except (ValueError, FloatingPointError):   # e.g. no allowed window for a donor
            continue
        ts = out['ts']
        if T is None:
            T = len(ts)
        ts = ts.iloc[:T]
        if len(ts) < T:
            continue
        d = df.loc[ts.index]
        Fm, _ = ws.forcing.engine_matrix(ws.forcing.prepare((d, {}))[0], float(out['spec']['lat']),
                                          float(out['spec']['forcing_elev_m']), srad_is_net=meta.get('srad_is_net', False)
                                          or 'NET' in str(meta.get('SRAD_note', '')).upper())
        F.append(Fm.astype(np.float32))
        Qs.append(ts['Q_m3s'].values.astype(np.float32))
        Tw.append(ts['Tw'].values.astype(np.float32))
        To.append(ts['Tw_obs'].values.astype(np.float32) if 'Tw_obs' in ts else ts['Tw'].values.astype(np.float32))
        dates.append(ts.index.values)
        lab = {k: v for k, v in out['labels'].items() if not isinstance(v, dict)}
        lab.update({'th_' + k: v for k, v in out['params']['thermal'].items()})
        lab.update({'id': sp['id'], 'prior': pr, 'forcing': info.get('source', fs), 'forcing_basin': info.get('basin_id'),
                    'forcing_start': str(ts.index[0].date()), 'model': sp['hydro']['model'],
                    'snow': sp['hydro']['snow'], 'area_km2': sp['area_km2'], 'lat': sp['lat'],
                    'elev_mean_m': sp['elev_mean_m'], 'forest_frac': sp.get('forest_frac'),
                    'ledger_ok': out['ledger']['ok']})
        rows.append(lab)
        specs.append(sp)
        if keep_ts:
            tss.append(ts)
    bank = {'forcing': np.stack(F), 'forcing_cols': FORCING_COLS, 'Q': np.stack(Qs), 'Tw': np.stack(Tw),
            'Tw_obs': np.stack(To), 'dates': dates, 'labels': pd.DataFrame(rows), 'specs': specs}
    if keep_ts:
        bank['ts'] = tss
    return bank


DEV_PRIOR_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'dev_prior.json')


def dev_thermal_prior(path=None):
    """Thermal prior re-centred on the dev-calibrated parameters (recipe step 5): each calibrated parameter is drawn
    between its 10th and 90th dev percentiles (log-uniform for log-scaled ones). SHADE keeps the attribute rule.
    Frozen copy: streamheat/data/dev_prior.json (written by tools/dev_replay.py summary)."""
    import json
    from .calibrate import CAL_BOUNDS
    d = json.load(open(path or DEV_PRIOR_JSON))
    pr = {}
    for k, v in d['dev_calibrated_params'].items():
        if k == 'SHADE' or k not in THERMAL_PRIOR and k not in CAL_BOUNDS:
            continue
        lo, hi = v['p10'], v['p90']
        if hi <= lo:
            hi = lo * 1.01 + 1e-6
        pr[k] = ('lu' if CAL_BOUNDS[k][2] else 'u', lo, hi)
    return pr
