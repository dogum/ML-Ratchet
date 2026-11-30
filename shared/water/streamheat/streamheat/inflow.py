"""Meteorology for the surface fluxes and the temperatures of the advected inflows (groundwater, interflow,
quickflow, snowmelt). Plain numpy/scipy; every function works on daily arrays."""
import math

import numpy as np
from scipy.special import erfc

from .constants import (SIGMA, TK, EPS_V, U7_FROM_U10, BOWEN_HPA, WF_A, WF_B, KAPPA_GROUND, GW_KERNEL_DAYS)


# ------------------------------------------------------------------ meteorology
def esat_hpa(T):
    T = np.asarray(T, float)
    return 6.1094 * np.exp(17.625 * T / (T + 243.04))


def pressure_hpa(df, elev_m):
    """Surface pressure (hPa): forcing column 'pressure' (kPa, ERA5-Land extra) when present, else FAO-56 eq. 7."""
    if 'pressure' in df and np.isfinite(df['pressure'].values).mean() > 0.9:
        p = df['pressure'].values.astype(float) * 10.0
        fill = 1013.0 * ((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26
        return np.where(np.isfinite(p), p, fill)
    return np.full(len(df), 1013.0 * ((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26)


def emissivity_clear(ea_hpa, ta):
    """Clear-sky emissivity, Brutsaert (1975): 1.24 (e_a / T_a)^(1/7), e_a in hPa, T_a in K."""
    return 1.24 * (np.maximum(ea_hpa, 0.01) / (np.asarray(ta, float) + TK)) ** (1.0 / 7.0)


def cloud_fraction(s_in, rso_wm2):
    """Crawford & Duchon (1999): clf = 1 - S / S_clear (daily), clipped to [0, 1]."""
    return np.clip(1.0 - np.asarray(s_in, float) / np.maximum(rso_wm2, 1.0), 0.0, 1.0)


def wet_bulb(ta, rh_pct):
    """Wet-bulb temperature (degC) from T (degC) and RH (%), Stull (2011, J. Appl. Meteor. Climatol. 50, 2267)."""
    T = np.asarray(ta, float)
    R = np.clip(np.asarray(rh_pct, float), 5.0, 99.0)
    return (T * np.arctan(0.151977 * np.sqrt(R + 8.313659)) + np.arctan(T + R) - np.arctan(R - 1.676331)
            + 0.00391838 * R ** 1.5 * np.arctan(0.023101 * R) - 4.686035)


def met_arrays(F, rso_mj, df, elev_m):
    """Daily meteorology for the kernel from WaterSim's engine matrix F (P, T_mean, T_min, T_max, SRAD incoming
    W m-2, vp Pa, wind m/s) and clear-sky Rso (MJ m-2 d-1)."""
    ta = F[:, 1]
    s_in = F[:, 4]
    ea = F[:, 5] / 100.0
    u10 = F[:, 6]
    p = pressure_hpa(df, elev_m)
    clf = cloud_fraction(s_in, rso_mj / 0.0864)
    eps_c = emissivity_clear(ea, ta)
    eps_a = clf + (1.0 - clf) * eps_c
    lw_sky = eps_a * SIGMA * (ta + TK) ** 4
    lw_veg = EPS_V * SIGMA * (ta + TK) ** 4
    u7 = U7_FROM_U10 * u10
    f0 = WF_A + WF_B * u7 ** 2
    cb = BOWEN_HPA * p / 1013.25
    rh = 100.0 * ea / esat_hpa(ta)
    return {'Sin': s_in, 'LWsky': lw_sky, 'LWveg': lw_veg, 'f0': f0, 'ea': ea, 'cb': cb, 'Ta': ta,
            'cloud': clf, 'eps_a': eps_a, 'p_hpa': p, 'u10': u10, 'rh': np.clip(rh, 0, 100),
            'Tmin': F[:, 2], 'Tmax': F[:, 3], 'P': F[:, 0]}


# ------------------------------------------------------------------ ground conduction (groundwater, soil)
def conduction_weights(z_m, kappa=KAPPA_GROUND, ndays=GW_KERNEL_DAYS):
    """Daily weights of the temperature at depth z in a conducting half-space driven by its surface temperature
    (Carslaw & Jaeger 1959, sec. 2.4): T(z, t) = int_0^inf T_s(t - s) dF(s), F(s) = erfc(z / (2 sqrt(kappa s))).
    w[k] = F(k + 1) - F(k) for a daily-mean surface series (k = 0 is today). Returns (w, tail) where tail = 1 - F(n)
    is the mass beyond the kernel (given to the long-term mean)."""
    s = np.arange(ndays + 1, dtype=float)
    F = np.zeros(ndays + 1)
    F[1:] = erfc(z_m / (2.0 * np.sqrt(kappa * s[1:])))
    w = np.diff(F)
    return w, float(1.0 - F[-1])


def ground_temperature(t_surf, z_m, history=None, kappa=KAPPA_GROUND, ndays=GW_KERNEL_DAYS):
    """Temperature at depth z (m) at the end of each day under the daily-mean surface series t_surf.
    `history` (optional) is the surface series of the days before t_surf; the record is padded backwards to
    2 x ndays with whole years of the first available years (cyclic climatology). The kernel tail (lags beyond
    `ndays`, mass 1 - F(ndays)) takes the mean of the series older than ndays (expanding mean): the deep ground
    remembers the long-term climate."""
    t_surf = np.asarray(t_surf, float)
    w, tail = conduction_weights(max(z_m, 1e-3), kappa, ndays)
    hist = np.asarray(history, float) if history is not None else np.zeros(0)
    full = np.concatenate([hist, t_surf])
    need = 2 * ndays - len(hist)
    if need > 0:
        yr = full[:min(len(full), 365 * 3)]
        yr = yr[:365 * max(len(yr) // 365, 1)]
        reps = int(math.ceil(need / max(len(yr), 1))) + 1
        pad = np.tile(yr, reps)[-need:] if len(yr) >= 365 else np.full(need, float(np.mean(full)))
        full = np.concatenate([pad, full])
    n = len(full)
    conv = np.convolve(full, w, mode='full')[:n]
    cm = np.cumsum(full) / np.arange(1, n + 1)            # mean of full[0..i]
    old = np.empty(n)
    old[ndays:] = cm[:n - ndays]                           # mean of the days older than ndays
    old[:ndays] = cm[0]
    out = conv + tail * old
    return out[-len(t_surf):]


def surface_temperature(ta, sca):
    """Ground-surface temperature: air temperature, but snow cover insulates the ground from sub-zero air
    (T_s = T_a (1 - SCA) when T_a < 0; Zhang 2005, Rev. Geophys. 43)."""
    ta = np.asarray(ta, float)
    sca = np.clip(np.asarray(sca, float), 0, 1)
    return np.where(ta < 0, ta * (1.0 - sca), ta)


def ema(x, tau_days):
    """Exponential moving average with time constant tau (days), started at x[0]."""
    x = np.asarray(x, float)
    a = 1.0 - math.exp(-1.0 / max(tau_days, 1e-6))
    from scipy.signal import lfilter
    y, _ = lfilter([a], [1, -(1 - a)], x, zi=[(1 - a) * x[0]])
    return y


def melt_share(melt, liquid, tau):
    """Share of snowmelt in the water arriving with memory tau (days): EMA(melt) / EMA(liquid input)."""
    m = ema(np.maximum(melt, 0), tau)
    l = ema(np.maximum(liquid, 0), tau)
    return np.where(l > 1e-6, np.clip(m / np.maximum(l, 1e-12), 0, 1), 0.0)
