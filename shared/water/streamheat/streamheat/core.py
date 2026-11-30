"""Numba core of StreamHeat: surface heat fluxes and the daily heat budget of a well-mixed channel volume.

One daily step (see README, "Numerics"):
  water volume  V' = Q_in - Q                    (V follows hydraulic geometry; Q_in >= 0.1 Q)
  heat          d(V T)/dt = Q_in T_in - Q T + A_s f_open H(T)/(rho c) + A_s G_b (T_s - T)/(rho c)
  sediment      C_s dT_s/dt = G_b (T - T_s) [+ G_d (T_deep - T_s), off by default] under the wetted area A_s; bed that
                is inundated or exposed between days enters or leaves at T_s (ledger term 'bed_area')
The day is split into NSUB sub-steps. In each, H(T) is linearised about the sub-step mean temperature and the linear
ODE with linearly varying volume is solved in closed form; the sediment layer is implicit; the sub-step's energy is
then booked conservatively with every flux at the sub-step mean temperature, so the ledger closes to round-off. Ice forms when the water would cool below 0 degC.
"""
import math
import os

import numpy as np

from .constants import (SIGMA, TK, RHOC, RHOLF_I, EPS_W, ALB_W, K_SED, ALPHA_SED, H_SED, Z_DEEP, ICE_H0, DAY)

try:  # numba when available (same kernels run as plain Python otherwise, slowly)
    from numba import njit as _njit
    HAVE_NUMBA = True

    def njit(f):
        return _njit(cache=bool(os.environ.get('NUMBA_CACHE_DIR')), fastmath=False)(f)
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(f):
        return f

# parameter vector order for the kernel
KP = ['SHADE', 'WIND_FN', 'LEN', 'WM', 'DM', 'QREF', 'B_W', 'F_D']
# per-day flux record (J over the day for the whole control volume unless stated)
FL = ['sw', 'lw_in', 'lw_out', 'evap', 'conv', 'bed', 'deep', 'adv_in', 'adv_out',
      'dE_water', 'dE_sed', 'dE_ice', 'Q_in', 'V', 'A_s', 'depth', 'width', 'f_open', 'T_sed', 'ice_m', 'resid',
      'iters', 'bed_area']
NFL = len(FL)
C_SED = K_SED / ALPHA_SED * H_SED       # J m-2 K-1 of the active sediment layer
G_BED = K_SED / (H_SED / 2.0)           # W m-2 K-1 water <-> sediment
G_DEEP = K_SED / Z_DEEP if Z_DEEP else 0.0   # W m-2 K-1 sediment <-> deep ground (0 = off, default)
NSUB = 6                                # sub-steps per day (fluxes re-linearised in each)


@njit
def esat_hpa(T):
    """Saturation vapour pressure over water (hPa), Magnus form of Alduchov & Eskridge (1996)."""
    return 6.1094 * math.exp(17.625 * T / (T + 243.04))


@njit
def desat_hpa(T):
    return esat_hpa(T) * 17.625 * 243.04 / ((T + 243.04) ** 2)


@njit
def surface_flux(Tw, s_abs, lw_in, fu, ea, cb, ta):
    """Net surface heat flux into the water (W m-2) and its derivative d/dTw, plus the terms.
    s_abs: absorbed shortwave; lw_in: absorbed incoming longwave; fu: wind function (W m-2 hPa-1);
    ea: air vapour pressure (hPa); cb: Bowen coefficient (hPa K-1); ta: air temperature (degC)."""
    tk = Tw + TK
    lw_out = -EPS_W * SIGMA * tk ** 4
    evap = -fu * (esat_hpa(Tw) - ea)
    conv = -fu * cb * (Tw - ta)
    h = s_abs + lw_in + lw_out + evap + conv
    dh = -4.0 * EPS_W * SIGMA * tk ** 3 - fu * desat_hpa(Tw) - fu * cb
    return h, dh, lw_out, evap, conv


@njit
def equilibrium_temperature(s_abs, lw_in, fu, ea, cb, ta, t0):
    """Root of the net surface flux H(Te) = 0 (Edinger et al. 1968), Newton from t0 (H is strictly decreasing)."""
    t = t0
    for _ in range(50):
        h, dh, a, b, c = surface_flux(t, s_abs, lw_in, fu, ea, cb, ta)
        step = h / dh
        t -= step
        if abs(step) < 1e-10:
            break
    return t


@njit
def _gbar(x, a):
    """Mean over the step of g(u) = (1 + x u)^(-a/x), u in [0, 1], and its end value g(1).
    x = relative volume change over the step, a = c dt / V0 (dimensionless decay)."""
    if abs(x) < 1e-9:
        if a < 1e-12:
            return 1.0, 1.0
        e = math.exp(-a)
        return (1.0 - e) / a, e
    lg = math.log1p(x)
    g1 = math.exp(-a / x * lg)
    gb = (math.exp((1.0 - a / x) * lg) - 1.0) / (x - a)
    return gb, g1


@njit
def heat_kernel(Q, Tin, Tdeep, Sin, LWsky, LWveg, f0, ea, cb, Ta, P, state, rec, Tmean, Tend, fl):
    """Run N members over T days.
    Q, Tin, Tdeep: (N, T) outlet discharge (m3/s), flow-weighted inflow temperature, deep-ground temperature (degC).
    Sin, LWsky, LWveg, f0, ea, cb, Ta: (T,) incoming shortwave (W m-2), incoming sky longwave (W m-2), vegetation
    longwave (W m-2), wind-function base (W m-2 hPa-1), vapour pressure (hPa), Bowen coefficient, air T.
    P: (N, 8) parameters in KP order. state: (N, 5) [T_water, T_sed, ice_J, V_m3, A_s_m2] in/out (V, A <= 0: from
    geometry).
    Tmean, Tend: (N, T) outputs. fl: (N, T, NFL) per-day records when rec else (1, 1, NFL)."""
    N, T = Q.shape
    for n in range(N):
        shade = P[n, 0]
        wfn = P[n, 1]
        L = P[n, 2]
        wm = P[n, 3]
        dm = P[n, 4]
        qref = P[n, 5]
        bw = P[n, 6]
        fd = P[n, 7]
        a_bed = L * wm
        tw = state[n, 0]
        ts = state[n, 1]
        ice = state[n, 2]
        v0 = state[n, 3]
        a_prev = state[n, 4]
        if v0 <= 0.0:
            q0 = max(Q[n, 0], 1e-6)
            v0 = L * wm * (q0 / qref) ** bw * dm * (q0 / qref) ** fd
        for t in range(T):
            q = max(Q[n, t], 1e-6)
            r = q / qref
            w = wm * r ** bw
            d = dm * r ** fd
            a_s = L * w
            vg = a_s * d
            v1 = max(vg, v0 - 0.9 * q * DAY)          # inflow never below 10 % of outflow
            qin = q + (v1 - v0) / DAY
            tin = Tin[n, t]
            tdp = Tdeep[n, t]
            s_abs = (1.0 - ALB_W) * (1.0 - shade) * Sin[t]
            lw_in = EPS_W * ((1.0 - shade) * LWsky[t] + shade * LWveg[t])
            fu = wfn * f0[t]
            # the sediment layer under the wetted area: bed inundated or exposed since yesterday enters/leaves at T_s
            if a_prev <= 0.0:
                a_prev = a_s
            e_area = C_SED * ts * (a_s - a_prev)
            dts = DAY / NSUB
            acc = np.zeros(12)                          # e_sw e_li e_lo e_ev e_cv e_bed e_deep e_in e_out de_w de_s de_i
            tsum = 0.0
            itmax = 0
            fo = 1.0
            twd, tsd, iced = tw, ts, ice
            for k in range(NSUB):
                va = v0 + (v1 - v0) * k / NSUB
                vb = v0 + (v1 - v0) * (k + 1) / NSUB
                hi = iced / (a_s * RHOLF_I)             # ice thickness (m)
                fo = ICE_H0 / (ICE_H0 + hi)             # open (uninsulated) fraction
                # ---- liquid solution of the sub-step, linearised about its mean, sediment implicit
                tg = twd
                tbar = twd
                t1a = twd
                for it in range(1, 30):
                    h, dh, lo, ev, cv = surface_flux(tg, s_abs, lw_in, fu, ea[t], cb[t], Ta[t])
                    ts1 = (C_SED * tsd + dts * (G_BED * tg + G_DEEP * tdp)) / (C_SED + dts * (G_BED + G_DEEP))
                    c = qin + (a_s * fo * (-dh) + a_s * G_BED) / RHOC
                    b = qin * tin + (a_s * fo * (h - dh * tg) + a_s * G_BED * ts1) / RHOC
                    tst = b / c
                    gb, g1 = _gbar((vb - va) / va, c * dts / va)
                    tbar = tst + (twd - tst) * gb
                    t1a = tst + (twd - tst) * g1
                    if it > itmax:
                        itmax = it
                    if abs(tbar - tg) < 1e-6:
                        break
                    tg = tbar
                freeze = iced > 0.0 or tbar < 0.0 or t1a < 0.0
                if freeze:
                    tbar = 0.0
                # sediment (backward Euler) with the sub-step mean water temperature that is booked below
                ts1 = (C_SED * tsd + dts * (G_BED * tbar + G_DEEP * tdp)) / (C_SED + dts * (G_BED + G_DEEP))
                h, dh, lo, ev, cv = surface_flux(tbar, s_abs, lw_in, fu, ea[t], cb[t], Ta[t])
                e_sw = a_s * fo * s_abs * dts
                e_li = a_s * fo * lw_in * dts
                e_lo = a_s * fo * lo * dts
                e_ev = a_s * fo * ev * dts
                e_cv = a_s * fo * cv * dts
                e_bed = a_s * G_BED * (ts1 - tbar) * dts
                e_deep = a_s * G_DEEP * (tdp - ts1) * dts
                e_in = RHOC * qin * tin * dts
                e_out = RHOC * q * tbar * dts
                gain = RHOC * va * twd + e_in - e_out + e_sw + e_li + e_lo + e_ev + e_cv + e_bed
                ice1 = iced
                if freeze:
                    if gain < 0.0:
                        ice1 = iced - gain
                        tw1 = 0.0
                    else:
                        m = min(iced, gain)
                        ice1 = iced - m
                        tw1 = (gain - m) / (RHOC * vb)
                else:
                    tw1 = gain / (RHOC * vb)
                acc[0] += e_sw
                acc[1] += e_li
                acc[2] += e_lo
                acc[3] += e_ev
                acc[4] += e_cv
                acc[5] += e_bed
                acc[6] += e_deep
                acc[7] += e_in
                acc[8] += e_out
                tsum += tbar
                twd, tsd, iced = tw1, ts1, ice1
            tw1, ts1, ice1 = twd, tsd, iced
            de_w = RHOC * (v1 * tw1 - v0 * tw)
            de_s = C_SED * (a_s * ts1 - a_prev * ts)
            de_i = -(ice1 - ice)
            Tmean[n, t] = tsum / NSUB
            Tend[n, t] = tw1
            if rec:
                f = fl[n, t]
                for j in range(8):
                    f[j] = acc[j]
                f[8] = -acc[8]
                f[9] = de_w
                f[10] = de_s
                f[11] = de_i
                f[12] = qin
                f[13] = v1
                f[14] = a_s
                f[15] = d
                f[16] = w
                f[17] = fo
                f[18] = ts1
                f[19] = ice1 / (a_s * RHOLF_I)
                f[20] = (acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[6] + acc[7] - acc[8] + e_area) - \
                    (de_w + de_s + de_i)
                f[22] = e_area
                f[21] = itmax
            tw = tw1
            ts = ts1
            ice = ice1
            v0 = v1
            a_prev = a_s
        state[n, 0] = tw
        state[n, 1] = ts
        state[n, 2] = ice
        state[n, 3] = v0
        state[n, 4] = a_prev


@njit
def equilibrium_series(Sabs, LWin, fu, ea, cb, Ta, out):
    t0 = 10.0
    for t in range(len(Sabs)):
        t0 = equilibrium_temperature(Sabs[t], LWin[t], fu[t], ea[t], cb[t], Ta[t], t0)
        out[t] = t0


def run(Q, Tin, Tdeep, met, P, state=None, rec=False):
    """Python wrapper. Q/Tin/Tdeep (N, T) or (T,); met dict of (T,) arrays Sin, LWsky, LWveg, f0, ea, cb, Ta;
    P (N, 8) or (8,). Returns dict Tmean, Tend, state, fl (if rec)."""
    Q = np.atleast_2d(np.asarray(Q, float))
    N, T = Q.shape
    Tin = np.broadcast_to(np.atleast_2d(np.asarray(Tin, float)), (N, T)).copy()
    Tdeep = np.broadcast_to(np.atleast_2d(np.asarray(Tdeep, float)), (N, T)).copy()
    P = np.atleast_2d(np.asarray(P, float))
    if P.shape[0] == 1 and N > 1:
        P = np.repeat(P, N, 0)
    if state is None:
        state = np.zeros((N, 5))
        state[:, 0] = np.maximum(Tin[:, 0], 0.0)
        state[:, 1] = state[:, 0]
    state = np.array(state, float).reshape(N, 5)
    Tmean = np.zeros((N, T))
    Tend = np.zeros((N, T))
    fl = np.zeros((N, T, NFL)) if rec else np.zeros((1, 1, NFL))
    g = lambda k: np.ascontiguousarray(np.asarray(met[k], float))
    heat_kernel(Q, Tin, Tdeep, g('Sin'), g('LWsky'), g('LWveg'), g('f0'), g('ea'), g('cb'), g('Ta'), P, state,
                bool(rec), Tmean, Tend, fl)
    out = {'Tmean': Tmean, 'Tend': Tend, 'state': state}
    if rec:
        out['fl'] = fl
    return out
