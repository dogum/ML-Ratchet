"""Observation and forcing error models, so networks never train on perfect data.

streamflow_obs: gauge error as a multiplicative AR(1) lognormal error (rating-curve scatter that persists for days;
    McMillan et al. 2012 report 10-20 % typical daily uncertainty, larger at low and very high flows) plus a
    rating-shift bias that changes at random 'rating revisions', larger relative error at low flow, rounding to the
    reporting resolution, and optional gaps.
forcing_error: precipitation multiplicative error (day-to-day lognormal + a persistent basin bias, gauge undercatch
    of snow), temperature bias + AR(1) noise. Apply it to the forcing given to the NETWORK, not to the simulator,
    to mimic forcing that differs from what the basin really got.
The defaults are moderate; prefer measuring the real error structure on dev data (e.g. simulated twin vs gauge).

WaterSim 1.1 adds the dev-measured versions as opt-ins (the defaults above are unchanged, the v1.0 models):
gauge_obs: USGS-like gauge records, fitted on the 52 dev basins' twins by BasinDetective (calib_gauge.py, its rung
    v2): AR(1) rho 0.999, cv 0.02, no reporting resolution, then rounding to 3 significant figures in cfs (at least
    0.01 cfs). Real records have more flat days than the default gauge gives. simulate(obs_noise='dev') uses it.
FORCING_ERROR_DEV + jitter_p: the larger ERA5-Land error FlowCast measured on dev (calib_noise.py, its physics p3):
    daily P cv 0.4, basin P bias sd 0.10, and up to 30 % of each wet day's P moved to the day before or after.
    forcing_error_dev() applies both in FlowCast's order.
"""
import numpy as np
import pandas as pd


def _ar1(n, rho, rng):
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    s = np.sqrt(1 - rho ** 2)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + s * e[t]
    return x


def streamflow_obs(q, rng=None, cv=0.08, rho=0.9, revision_years=3.0, bias_sd=0.05, low_flow_cv=0.25,
                   resolution=0.001, gap_frac=0.0):
    """Noisy 'observed' streamflow from a simulated series q (mm/day or m3/s; same units back)."""
    rng = np.random.default_rng(rng)
    q = np.asarray(q, float)
    n = len(q)
    med = np.median(q[q > 0]) if (q > 0).any() else 1.0
    rel = cv + low_flow_cv * np.exp(-q / (0.2 * med))          # larger relative error at low flow
    eps = _ar1(n, rho, rng) * rel
    bias = np.empty(n)
    b = rng.normal(0, bias_sd)
    for t in range(n):
        if rng.random() < 1.0 / (revision_years * 365.25):
            b = rng.normal(0, bias_sd)
        bias[t] = b
    obs = q * np.exp(eps + bias - 0.5 * rel ** 2)
    if resolution:
        obs = np.round(obs / resolution) * resolution
    obs = np.maximum(obs, 0.0)
    if gap_frac > 0:
        m = np.zeros(n, bool)
        while m.mean() < gap_frac:
            s = int(rng.integers(n))
            m[s: s + int(rng.integers(5, 60))] = True
        obs[m] = np.nan
    return obs


def forcing_error(df, rng=None, p_bias_sd=0.08, p_day_cv=0.25, snow_undercatch=0.1, t_bias_sd=0.5, t_sd=0.7):
    """Perturbed copy of a forcing frame (what an imperfect forcing product would have shown)."""
    rng = np.random.default_rng(rng)
    out = df.copy()
    n = len(df)
    pb = np.exp(rng.normal(0, p_bias_sd))
    pd_ = np.exp(rng.normal(0, p_day_cv, n) - 0.5 * p_day_cv ** 2)
    snowy = (df['T_mean'].values < 0).astype(float)
    out['P'] = df['P'].values * pb * pd_ * (1 - snow_undercatch * snowy)
    dT = rng.normal(0, t_bias_sd) + _ar1(n, 0.6, rng) * t_sd
    for c in ('T_mean', 'T_min', 'T_max'):
        if c in out:
            out[c] = out[c].values + dT
    out.attrs = dict(getattr(df, 'attrs', {}))
    out.attrs['forcing_error'] = {'p_bias': float(pb), 'p_day_cv': p_day_cv, 'snow_undercatch': snow_undercatch,
                                  't_bias_sd': t_bias_sd, 't_sd': t_sd}
    return out


# ---------------------------------------------------------------------------------------------- WaterSim 1.1 opt-ins
CFS = 0.028316846592            # m3/s per cfs
GAUGE_DEV = {'rho': 0.999, 'cv': 0.02, 'sig': 3}   # BasinDetective gauge_v2.json (dev fit, 52 basins)
FORCING_ERROR_DEV = {'p_day_cv': 0.4, 'p_bias_sd': 0.1}   # FlowCast phys/p3.json (dev, 52 basins)
P_JITTER_DEV = 0.3                                         # FlowCast phys/p3.json 'p_jitter'


def round_sig(q_mm, area_km2, sig=3):
    """Round mm/day flows as USGS publishes cfs: `sig` significant figures, at least 0.01 cfs resolution.
    sig=None returns q_mm unchanged. Port of BasinDetective calib_gauge.round_sig."""
    if sig is None:
        return q_mm
    k = area_km2 / 86.4 / CFS          # mm/day -> cfs
    c = np.asarray(q_mm, float) * k
    out = np.zeros_like(c)
    pos = c > 0
    e = np.floor(np.log10(c[pos]))
    step = np.maximum(10.0 ** (e - sig + 1), 0.01)
    out[pos] = np.round(c[pos] / step) * step
    return out / k


def gauge_obs(q, rng=None, area_km2=500.0, rho=GAUGE_DEV['rho'], cv=GAUGE_DEV['cv'], sig=GAUGE_DEV['sig'],
              gap_frac=0.0):
    """Dev-fitted gauge record from a simulated daily series q (mm/day over area_km2): streamflow_obs with
    (rho, cv), no reporting resolution, then round_sig in cfs; gaps stay NaN. Port of BasinDetective
    calib_gauge.gauge with the dev fit (rho 0.999, cv 0.02, 3 significant figures) as the default."""
    rng = np.random.default_rng(rng)
    o = streamflow_obs(q, rng, cv=cv, rho=rho, resolution=0, gap_frac=gap_frac)
    nan = np.isnan(o)
    o = round_sig(np.nan_to_num(o), area_km2, sig)
    o[nan] = np.nan
    return o


def jitter_p(df, rng, jit):
    """Move a random share (0..jit) of each day's precipitation to the previous or next day (timing error).
    Mass-conserving. Port of FlowCast calib_noise.jitter_p; jit <= 0 returns df itself."""
    if jit <= 0:
        return df
    rng = np.random.default_rng(rng)
    P = df['P'].values.copy()
    a = rng.uniform(0, jit, len(P)) * (P > 0)
    d = rng.choice([-1, 1], len(P))
    mv = a * P
    out = P - mv
    j = np.clip(np.arange(len(P)) + d, 0, len(P) - 1)
    np.add.at(out, j, mv)
    df = df.copy()
    df['P'] = out
    return df


def forcing_error_dev(df, rng=None, p_jitter=P_JITTER_DEV, **kw):
    """FlowCast's dev-sized forcing error in its order: forcing_error(FORCING_ERROR_DEV, seeded from rng), then
    jitter_p(rng, 0.3). kw override FORCING_ERROR_DEV."""
    rng = np.random.default_rng(rng)
    out = forcing_error(df, rng=int(rng.integers(2 ** 31)), **{**FORCING_ERROR_DEV, **kw})
    return jitter_p(out, rng, p_jitter)
