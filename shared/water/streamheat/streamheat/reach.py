"""Optional 1-D reach mode (RBM/SNTEMP-like, Eulerian finite volume): the main channel split into segments, with
lateral inflow growing downstream as drainage area (Hack's law, A ~ x^(1/0.6)), widths and depths from the same
hydraulic geometry as the box, and the same surface fluxes and ice rule. Within a day the flow is steady and every
segment is advanced with backward Euler (hourly sub-steps, Newton per segment, one upstream-to-downstream sweep).
Day-to-day volume changes enter at the inflow temperature (growth) or leave at the segment temperature (shrink).
No sediment layer. The ledger closes exactly (fluxes are booked at the new-time temperatures).

    out = simulate(spec, forcing, start, end, mode='reach', nseg=20)
"""
import math

import numpy as np

from .constants import RHOC, RHOLF_I, EPS_W, ALB_W, ICE_H0, DAY
from .core import njit, surface_flux

HACK_EXP = 1.0 / 0.6          # Q(x) / Q_out = (x / L)^(1/0.6)


@njit
def reach_kernel(Q, Tin, Sin, LWsky, LWveg, f0, ea, cb, Ta, P, nseg, nsub, Tout, fl, prof):
    """One basin. P = [SHADE, WIND_FN, LEN, AW, VM, QREF, B_W, F_D, NET]; LEN = main-channel length (m); the
    exchange width and the volume are NET x those of the channel (tributary surface, as in the box). fl (T, 12): sw lw_in lw_out evap conv adv_in
    adv_out dE_water dE_ice resid V A; prof (nseg,) mean temperature profile."""
    shade, wfn, L, aw, vm, qref, bw, fd, net = P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8]
    T = Q.shape[0]
    dx = L / nseg
    tw = np.full(nseg, max(Tin[0], 0.0))
    ice = np.zeros(nseg)
    vol = np.zeros(nseg)
    xs = (np.arange(nseg) + 0.5) * dx
    shp = np.empty(nseg)            # Q(x) share at the downstream edge of each segment
    for i in range(nseg):
        shp[i] = ((i + 1) / nseg) ** HACK_EXP
    first = True
    dts = DAY / nsub
    for t in range(T):
        q = max(Q[t], 1e-6)
        r = q / qref
        s_abs = (1.0 - ALB_W) * (1.0 - shade) * Sin[t]
        lw_in = EPS_W * ((1.0 - shade) * LWsky[t] + shade * LWveg[t])
        fu = wfn * f0[t]
        tin = Tin[t]
        acc = np.zeros(7)
        e_old = 0.0
        for i in range(nseg):
            e_old += RHOC * vol[i] * tw[i] - ice[i]
        a_tot = 0.0
        v_tot = 0.0
        # geometry of the day and volume adjustment
        qs = np.empty(nseg)
        asurf = np.empty(nseg)
        for i in range(nseg):
            qm = qref * ((xs[i] / L) ** HACK_EXP)
            wm = aw * math.sqrt(max(qm, 1e-9))
            dm = qm / (wm * vm) if qm > 0 else 0.0
            w = wm * r ** bw
            d = max(dm * r ** fd, 1e-4)
            vnew = net * w * d * dx           # NET x channel width: tributary surface, as in the box
            qs[i] = q * shp[i]
            asurf[i] = net * w * dx
            if first:
                vol[i] = vnew
            elif vnew > vol[i]:
                acc[5] += RHOC * (vnew - vol[i]) * tin
                tw[i] = (vol[i] * tw[i] + (vnew - vol[i]) * tin) / vnew
                vol[i] = vnew
            else:
                acc[6] -= RHOC * (vol[i] - vnew) * tw[i]
                vol[i] = vnew
            a_tot += asurf[i]
            v_tot += vol[i]
        if first:       # the reach fills at Tin[0] on day 1: that is the initial inventory, not a gain (review 29 Nov 2026)
            e_old = 0.0
            for i in range(nseg):
                e_old += RHOC * vol[i] * tw[i] - ice[i]
        first = False
        tsum = 0.0
        for k in range(nsub):
            tup = 0.0
            qup = 0.0
            for i in range(nseg):
                qi = qs[i]
                ql = qi - qup
                hi = ice[i] / (asurf[i] * RHOLF_I)
                fo = ICE_H0 / (ICE_H0 + hi)
                A = asurf[i] * fo
                V = vol[i]
                # Newton on g(T) = rho c V (T - T0)/dt - rho c (qup tup + ql tin - qi T) - A H(T) = 0
                T0 = tw[i]
                x = T0
                for it in range(40):
                    h, dh, lo, ev, cv = surface_flux(x, s_abs, lw_in, fu, ea[t], cb[t], Ta[t])
                    g = RHOC * V * (x - T0) / dts - RHOC * (qup * tup + ql * tin - qi * x) - A * h
                    dg = RHOC * V / dts + RHOC * qi - A * dh
                    step = g / dg
                    x -= step
                    if abs(step) < 1e-9:
                        break
                frz = ice[i] > 0.0 or x < 0.0
                if frz:
                    x = 0.0
                h, dh, lo, ev, cv = surface_flux(x, s_abs, lw_in, fu, ea[t], cb[t], Ta[t])
                e_sw = A * s_abs * dts
                e_li = A * lw_in * dts
                e_lo = A * lo * dts
                e_ev = A * ev * dts
                e_cv = A * cv * dts
                gain = RHOC * V * T0 + RHOC * (qup * tup + ql * tin - qi * x) * dts + e_sw + e_li + e_lo + e_ev + e_cv
                if frz:
                    if gain < 0.0:
                        ice[i] -= gain
                        x1 = 0.0
                    else:
                        m = min(ice[i], gain)
                        ice[i] -= m
                        x1 = (gain - m) / (RHOC * V)
                else:
                    x1 = gain / (RHOC * V)
                acc[0] += e_sw
                acc[1] += e_li
                acc[2] += e_lo
                acc[3] += e_ev
                acc[4] += e_cv
                acc[5] += RHOC * ql * tin * dts
                if i == nseg - 1:
                    acc[6] -= RHOC * qi * x * dts
                    tsum += x
                tw[i] = x1
                prof[i] += x1 / (T * nsub)
                tup = x            # downstream segment sees the outflow at the flux temperature
                qup = qi
        Tout[t] = tsum / nsub
        e_new = 0.0
        for i in range(nseg):
            e_new += RHOC * vol[i] * tw[i] - ice[i]
        for j in range(7):
            fl[t, j] = acc[j]
        fl[t, 7] = e_new - e_old
        fl[t, 8] = 0.0
        fl[t, 9] = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] - (e_new - e_old)
        fl[t, 10] = v_tot
        fl[t, 11] = a_tot


FLR = ['sw', 'lw_in', 'lw_out', 'evap', 'conv', 'adv_in', 'adv_out', 'dE_total', 'unused', 'resid', 'V', 'A_s']


def run_reach(Q, Tin, met, th, length_m, qref, nseg=20, nsub=24):
    P = np.array([th['SHADE'], th['WIND_FN'], length_m, th['AW'], th['VM'], qref, th['B_W'], th['F_D'], th['NET']],
                 float)
    T = len(Q)
    Tout = np.zeros(T)
    fl = np.zeros((T, len(FLR)))
    prof = np.zeros(nseg)
    g = lambda k: np.ascontiguousarray(np.asarray(met[k], float))
    reach_kernel(np.asarray(Q, float), np.asarray(Tin, float), g('Sin'), g('LWsky'), g('LWveg'), g('f0'), g('ea'),
                 g('cb'), g('Ta'), P, int(nseg), int(nsub), Tout, fl, prof)
    return {'Tw': Tout, 'fl': fl, 'profile': prof}
