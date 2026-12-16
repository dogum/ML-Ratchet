"""Phase 2 physics upstreamed into WaterSim 1.1, every piece opt-in (shared/water/HANDOFF.md section 4).

The four Phase 2 models (FlowCast, SnowSense, BasinDetective, ReservoirPilot) each wrapped WaterSim with physics they
measured on dev data. Those wrappers are ported here as copies of the models' own code, so a v1.0 call never reaches
them: a v1.0 call imports nothing from this module, and every function below must be called by name. With no
flag used, WaterSim 1.1 gives the v1.0 numbers bit for bit (PHYSICS_VERSION stays '1.0').

Where each piece lives (FLAGS below lists them with their sources):
  water_yield_multiplier()     ERA5-Land water-yield prior (FlowCast p1 regression; BasinDetective v2 snow form)
  forcing_truth()              BasinDetective's TRUE-forcing model: water yield, daily P error, snowfall undercatch,
                               year-to-year P error (annual_p_factors), decadal drift (drift_params), T offset
  point_snow_params(), draw_point_snow_params()   SnowSense's dev-fitted point (SNOTEL) snow priors and defaults
  perennial_snow(), keep_snow_windows()           SnowSense's perennial-snow guard (SWE > 5 mm on 1 Aug)
  elsewhere: noise.gauge_obs / simulate(obs_noise='dev') and noise.forcing_error_dev (gauge and forcing error),
  generate_basins(shrink=1.0) (flashiness prior), realdata.random_forcing(exact_years=True) (window fix),
  watersim.reservoir_task (ReservoirPilot's reservoir-task generator).
"""
import json
import math
import os

import numpy as np
import pandas as pd

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

FLAGS = [
    # (piece, how to switch it on, the model wrapper it reproduces)
    ('ERA5-Land water-yield prior', "phase2.water_yield_multiplier(..., prior='v1.1' | 'basindetective')",
     'FlowCast src/simbank.p_multiplier with phys/p1.json; BasinDetective simbank (pbias_v2.json)'),
    ('dev gauge noise', "simulate(obs_noise='dev'); noise.gauge_obs; noise.round_sig",
     'BasinDetective calib_gauge.gauge / round_sig with gauge_v2.json'),
    ('dev forcing error', 'noise.forcing_error_dev; noise.jitter_p; noise.FORCING_ERROR_DEV',
     'FlowCast simbank + calib_noise.jitter_p with phys/p3.json'),
    ('decadal and year-to-year forcing drift', 'phase2.forcing_truth(annual_sd=..., drift=phase2.drift_params())',
     'BasinDetective simbank.one_basin TRUE forcing, physics v3 / v4 / v3s / v4s'),
    ('point-snow defaults and prior', 'phase2.point_snow_params; phase2.draw_point_snow_params',
     'SnowSense devtuned_params.json; simbank.draw_params_fitted with prior_p3 / prior_p4'),
    ('perennial-snow guard', 'phase2.keep_snow_windows; phase2.perennial_snow',
     'SnowSense simbank.build plausibility filter'),
    ('flashiness priors', 'generate_basins(shrink=1.0); params_from_attributes(shrink=1.0); generator.shift_params',
     'FlowCast src/calib_flash.extra_correction with phys/p2.json and p4.json'),
    ('reservoir-task generator', "reservoir_task.make_task(rng, gen='g1'..'g4')", 'ReservoirPilot training/gen.py'),
    ('random_forcing window fix', 'realdata.random_forcing(..., exact_years=True)',
     "ReservoirPilot's PermissionError redraw loop in gen.make_inflow becomes unnecessary"),
]

# ------------------------------------------------------------------------------------- ERA5-Land water-yield prior
# The basin's TRUE precipitation is ERA5-Land P x m; the network still sees ERA5-Land. m > 1: orographic undercatch
# (Pacific Northwest, mountains); m < 1: losses in dry plains basins. Two dev fits exist:
WATER_YIELD = {
    'flowcast': {
        'form': 'regression', 'a': -0.088, 'b_elev': 0.058, 'b_snow': 0.153, 'b_wet': 0.397, 'sd': 0.146,
        'lo': 0.4, 'hi': 2.5,
        'source': 'FlowCast phys/p1.json (calib_water.py): per dev basin the multiplier m* that makes the '
                  'attribute-prior simulator (4 runoff models x degree-day, median) match the observed mean flow, '
                  'WY2001-2014, 52 dev basins; robust regression log m* = a + b_elev elev_km + b_snow frac_snow + '
                  'b_wet log(p_mean / 3 mm/d), residual sd 0.146 (results/calib_water.json, coefficients rounded '
                  'to 3 decimals in p1.json, as the bank used them); m clipped to [0.4, 2.5]'},
    'basindetective': {
        'form': 'snow', 'mu0': -0.07592089235014444, 'mu_snow': 0.2993131300662537, 'sd': 0.1156893637860473,
        'source': 'BasinDetective pbias_v2.json (calib_pbias.py): the Budyko (Fu, w 2.6) precipitation multiplier '
                  'of the calibration period (WY2000-2008), real dev basins against its own v1 simulated bank, per '
                  'snow group (frac_snow < 0.15: 33 basins; >= 0.15: 19); log m ~ N(mu0 + mu_snow frac_snow, sd), '
                  'sd = sqrt(0.08^2 + extra spread); no clip'},
}
# The one documented v1.1 prior is FlowCast's regression (see docs/water-platform.md, 11 Dec 2026): it is a direct
# flow-volume match with WaterSim's own physics, and it nests BasinDetective's predictor (frac_snow). The two fits
# could not be refitted on one estimator here (no dev time series in this checkout); BasinDetective's form stays
# available to reproduce its bank.
WATER_YIELD['v1.1'] = WATER_YIELD['flowcast']


def water_yield_multiplier(elev_m=None, frac_snow=0.0, p_mean=None, rng=None, prior='v1.1'):
    """ERA5-Land water-yield multiplier m for one basin (TRUE P = ERA5-Land P x m).

    elev_m     mean basin elevation (m)           (regression form)
    frac_snow  share of P falling on days with T_mean < 0 C, from the forcing (both forms)
    p_mean     mean ERA5-Land P (mm/day)          (regression form)
    rng        Generator / seed for the scatter; None gives the median (no scatter)
    prior      'v1.1' (= 'flowcast'), 'flowcast', 'basindetective', or a dict of the same keys.
    With a Generator, prior='flowcast' reproduces FlowCast's simbank.p_multiplier (one normal draw), and
    prior='basindetective' reproduces BasinDetective's draw (one normal draw)."""
    u = WATER_YIELD[prior] if isinstance(prior, str) else dict(prior)
    if u.get('form', 'regression') == 'snow':
        mu = u['mu0'] + u['mu_snow'] * frac_snow
        if rng is None:
            return float(np.exp(mu))
        rng = np.random.default_rng(rng)
        return float(np.exp(rng.normal(mu, u['sd'])))
    noise = 0.0 if rng is None else np.random.default_rng(rng).normal(0, u['sd'])
    z = (u['a'] + u['b_elev'] * (elev_m / 1000.0) + u['b_snow'] * frac_snow
         + u['b_wet'] * math.log(p_mean / 3.0) + noise)
    return float(np.clip(math.exp(z), u.get('lo', 0.6), u.get('hi', 2.5)))


# ------------------------------------------------------------------- forcing truth: decadal and year-to-year drift
DRIFT_DEV = {'delta_19y': 0.057130809288978755, 'sd_19y': 0.07636197636543465, 'years': 19.0, 'n_basins': 51,
             'source': 'BasinDetective calib_drift.json: calibrated twins of the dev basins (4 models x degree-day) '
                       'driven by ERA5-Land, early decade 1980-89 against 1999-2008; spurious precipitation shift '
                       'delta = (twin - real change of log mean flow) / precipitation elasticity, basin median over '
                       'models; median 0.057 (about 6 %), robust sd 0.076, 19 years between window midpoints; 78 % '
                       'of basins positive. Scaled linearly with the time separation.'}
ANNUAL_SD_DEV = 0.101   # BasinDetective annual_v4.json: sd of exp(e_y) per water year (calib_annual.json, grid
#                         0-0.16 interpolated to the real dev median correlation of annual Q with annual ERA5 P: 0.1008)
P_TRUTH_V1 = {'mu0': 0.0, 'mu_snow': 0.0, 'sd': 0.08}   # BasinDetective v1 (before the dev fit)


def drift_params(separation_years=9.5, symmetric=False):
    """Decadal forcing-drift prior {'mu', 'sd'} of delta (TRUE target-period P = SEEN / exp(delta)) for two periods
    `separation_years` apart (BasinDetective's bank and exam layout: 9.5 years; the dev measurement: 19 years).
    symmetric=True sets mu to 0 (BasinDetective v3s / v4s, 27 Nov 2026). separation 9.5 gives drift_v3.json."""
    f = separation_years / DRIFT_DEV['years']
    return {'mu': 0.0 if symmetric else DRIFT_DEV['delta_19y'] * f, 'sd': DRIFT_DEV['sd_19y'] * f}


def water_year(idx):
    """Water year (1 Oct - 30 Sep, named by the year it ends) of each date."""
    return np.asarray(idx.year + (idx.month >= 10).astype(int))


def annual_p_factors(index, rng, sd=ANNUAL_SD_DEV):
    """Year-to-year precipitation error: one exp(e_y), e_y ~ N(0, sd), per water year, as a per-day factor array."""
    rng = np.random.default_rng(rng)
    wyv = water_year(index)
    uy = np.unique(wyv)
    ey = dict(zip(uy, rng.normal(0, sd, uy.size)))
    return np.exp(np.array([ey[y] for y in wyv]))


def forcing_truth(seen, rng, target_mask=None, p_prior='basindetective', multiplier=None, daily_cv=0.25,
                  snow_extra=0.1, annual_sd=0.0, drift=None, t_sd=0.7):
    """The forcing a basin really got, given the forcing product the network sees (BasinDetective's TRUE-forcing
    model, simbank.one_basin, physics v1-v4s). Returns (true DataFrame, info dict).

    seen        forcing DataFrame (P, T_mean, T_min, T_max, ...); not changed
    p_prior     water-yield prior of the snow form (WATER_YIELD key or dict with mu0, mu_snow, sd) drawn here
                with frac_snow from `seen`; P_TRUTH_V1 gives BasinDetective v1
    multiplier  a multiplier drawn elsewhere (e.g. water_yield_multiplier with prior 'v1.1'); then p_prior is not
                drawn and the random sequence differs from BasinDetective's
    daily_cv    lognormal day-to-day P error (mean 1)
    snow_extra  snowfall undercatch: P on days with T_mean < 0 x (1 + U(0, snow_extra))
    annual_sd   year-to-year P error per water year (0 = off; ANNUAL_SD_DEV = 0.101 is BasinDetective v4)
    drift       None, or {'mu', 'sd'} (drift_params()): target-period P / exp(delta), delta ~ N(mu, sd)
    target_mask boolean array over seen's rows: the period the drift applies to (needed with drift)
    t_sd        temperature offset sd (C), one draw for the record
    Draw order (= BasinDetective's): m, daily errors, undercatch, annual errors, delta, T offset."""
    rng = np.random.default_rng(rng)
    cold = (seen['T_mean'].values < 0).astype(float)
    fsn = float((seen.P.values * cold).sum() / max(seen.P.values.sum(), 1e-9))
    if multiplier is None:
        pb = WATER_YIELD[p_prior] if isinstance(p_prior, str) else p_prior
        mu = pb['mu0'] + pb['mu_snow'] * fsn
        m = float(np.exp(rng.normal(mu, pb['sd'])))
    else:
        m = float(multiplier)
    dcv = daily_cv
    dn = np.exp(rng.normal(0, dcv, len(seen)) - 0.5 * dcv ** 2)
    sx = float(rng.uniform(0, snow_extra))
    true = seen.copy()
    true['P'] = seen.P.values * m * dn * (1 + sx * cold)
    if annual_sd > 0:
        true['P'] = true.P.values * annual_p_factors(true.index, rng, annual_sd)
    delta = 0.0
    if drift is not None:
        if target_mask is None:
            raise ValueError('drift needs target_mask (the rows of the period whose forcing drifted)')
        delta = float(rng.normal(drift['mu'], drift['sd']))
        true.loc[target_mask, 'P'] = true.loc[target_mask, 'P'] * np.exp(-delta)
    dT = float(rng.normal(0, t_sd))
    for c in ('T_mean', 'T_min', 'T_max'):
        if c in true:
            true[c] = seen[c] + dT
    return true, {'m': m, 'frac_snow': fsn, 'snow_extra': sx, 'delta': delta, 'dT': dT}


# ------------------------------------------------------------------------------------------------ point snow
_POINT = {}
PERENNIAL_SWE_MM = 5.0   # SnowSense: a window whose SWE on 1 Aug exceeds 5 mm is not SNOTEL-like


def point_snow_prior(reload=False):
    """data/point_snow.json: SnowSense's dev-fitted prior ('prior', per routine) and defaults ('station_median')."""
    if reload or 'table' not in _POINT:
        with open(os.path.join(_DATA, 'point_snow.json')) as f:
            _POINT['table'] = json.load(f)
    return _POINT['table']


def point_snow_params(snow='energy_balance', which='station_median'):
    """Point (SNOTEL) snow parameters for simulate(model='none', snow=..., params=...).

    which='station_median': energy balance = medians of the dev stations' own calibrations (TURB 0.20, ALB_DECAY
        1.4 d, GHEAT 0.06, TT 1.06 C, SFCF 1.05, ALB_MIN 0.52); degree day = the prior means (TT 0.99 C, TTI 0.82 C,
        CFMAX 3.57 mm/C/d, SFCF 1.01), because per-station degree-day fits were not shipped. This is SnowSense's
        devtuned_params.json, the dev-tuned exam baseline.
    which='prior_mean': the back-transformed means of the dev-fitted prior (energy balance TURB 0.17, ALB_DECAY
        2.4 d, GHEAT 0.32, TT 0.91 C; degree day as above).
    Values may sit outside WaterSim's basin parameter table (TURB >= 0.2, ALB_DECAY >= 3 d there); simulate does not
    clip `params`. Parameters not given keep WaterSim's default and attribute layers."""
    t = point_snow_prior()
    if which == 'station_median':
        return dict(t['station_median'][snow])
    if which == 'prior_mean':
        pr = t['prior'][snow]
        return {n: (math.exp(m) if tr == 'log' else m) for n, m, tr in zip(pr['names'], pr['mean'], pr['transform'])}
    raise ValueError(f"which must be 'station_median' or 'prior_mean', not {which!r}")


def draw_point_snow_params(rng, snow='energy_balance', inflate=None):
    """One parameter set from SnowSense's dev-fitted prior: multivariate normal in transformed space x inflate^2,
    back-transformed and clipped, then the uniform parameters. inflate None = 1.0 (SnowSense p4); 1.3 = p3.
    Port of SnowSense simbank.draw_params_fitted (same random draws)."""
    rng = np.random.default_rng(rng)
    pr = point_snow_prior()['prior'][snow]
    inf = pr['inflate'] if inflate is None else inflate
    z = rng.multivariate_normal(np.array(pr['mean']), np.array(pr['cov']) * inf ** 2)
    out = {}
    for n, v, t, lo, hi in zip(pr['names'], z, pr['transform'], pr['lo'], pr['hi']):
        v = float(np.exp(v)) if t == 'log' else float(v)
        out[n] = float(np.clip(v, lo, hi))
    for n, (lo, hi) in pr.get('uniform', {}).items():
        out[n] = float(rng.uniform(lo, hi))
    return out


def keep_snow_windows(Y, threshold_mm=PERENNIAL_SWE_MM):
    """Perennial-snow guard for windows that start on 1 Aug (rows of Y: daily SWE in mm): keep a window when all its
    values are finite and SWE on its first day is <= threshold_mm. Returns a boolean array.
    Same rule as SnowSense's simbank.build filter."""
    return np.array([bool(np.isfinite(y).all() and y[0] <= threshold_mm) for y in Y], bool)


def perennial_snow(swe, threshold_mm=PERENNIAL_SWE_MM):
    """Perennial-snow flags of a daily SWE series (mm, DatetimeIndex): for each 1 Aug in the record, True when SWE
    on that day exceeds threshold_mm or is missing. Indexed by the water year that follows (1 Aug 2004 -> WY2005),
    like SnowSense's windows (1 Aug of WY - 1 to 1 Oct of WY)."""
    s = pd.Series(np.asarray(swe, float), index=pd.DatetimeIndex(swe.index))
    aug1 = s[(s.index.month == 8) & (s.index.day == 1)]
    return pd.Series(~(aug1.values <= threshold_mm), index=pd.Index(aug1.index.year + 1, name='water_year'))
