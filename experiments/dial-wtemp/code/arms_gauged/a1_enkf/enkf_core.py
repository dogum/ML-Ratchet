"""A1 filter core: an ensemble square-root Kalman filter (EnSRF) on StreamHeat's own numba heat kernel.

Every member is a full StreamHeat channel box (streamheat.core.heat_kernel: shortwave with shade, longwave, evaporation
and convection through the wind function, advected inflow, sediment layer, ice), stepped one day at a time.

Augmented state of member n (what the observation can move):
    0 Tw      channel water temperature at the end of the day (kernel state)          degC
    1 Tsed    sediment-layer temperature (kernel state)                                degC
    2 b_in    inflow-temperature store anomaly: added to the flow-weighted inflow temperature T_in (groundwater,
              soil water, snowmelt and quickflow temperatures); AR(1) with time scale TAU_B             degC
    3 th_sh   SHADE in logit space (offset from the default)
    4 th_net  log multiplier of the exchange surface (NET x channel length)
    5 th_wf   log multiplier of the wind function (WIND_FN)
    6 b_gw    (optional, sig_gw > 0) groundwater-store temperature anomaly: added to the groundwater temperature, so
              it enters T_in weighted by the groundwater share of the inflow (frac_gw); AR(1) with time scale TAU_GW
    7 b_out   (optional, sig_bias > 0) slowly varying model-error bias of the daily mean water temperature: the
              observed temperature is modelled as the box's day mean + b_out; AR(1) with time scale TAU_BIAS and
              stationary sd SIG_BIAS. It carries structural error that no state or parameter of the box can absorb
              (e.g. the seasonal bias of uncalibrated physics) into the forecast.
Observation: the day's mean water temperature (the kernel's Tmean of that day, + b_out), error sd SIG_O.
Update: serial EnSRF (Whitaker & Hamill 2002) of the augmented vector on the scalar observation; innovation clipped
at CLIP sd; relaxation to prior spread (RTPS, Whitaker & Hamill 2012) with factor RTPS for every component.
Days with obs <= 0.5 degC (ice-affected, B's flag) and missing days are not assimilated.
Forecast: from each day's analysis, all members are run HMAX days ahead with the same model noise (fixed draws),
the inflow anomaly following its AR(1); lead-l forecast mean / variance = ensemble mean / variance of the members'
day-mean temperature.
"""
import numpy as np

from numba import njit

from streamheat import core

NAUG = 8
HMAX = 7


@njit(cache=False)
def _params(P0, aug, Pn, shade0_logit):
    N = aug.shape[0]
    for n in range(N):
        for j in range(8):
            Pn[n, j] = P0[j]
        z = shade0_logit + aug[n, 3]
        Pn[n, 0] = 0.95 / (1.0 + np.exp(-z))
        Pn[n, 2] = P0[2] * np.exp(aug[n, 4])
        wf = P0[1] * np.exp(aug[n, 5])
        Pn[n, 1] = min(max(wf, 0.15), 2.0)


@njit(cache=False)
def run_filter(Q, Tin, Tgw, Sin, LWsky, LWveg, f0, ea, cb, Ta, P0, state0, y, noise, fnoise, init, fc_noise,
               sig_o, sig_T, sig_b, tau_b, rw, rtps, clip, th_lo, th_hi, shade0_logit, fgw, gnoise, gfnoise, sig_gw,
               tau_gw, bnoise, bfnoise, sig_bias, tau_bias):
    """Q, Tin, Tgw, met: (T,) on batch rows; P0 (8,); state0 (5,); y (T,) observations (NaN = none);
    noise (T, N, 6) and fnoise (T, N, 2 HMAX) standard normal draws (analysis cycle / forecast branches; fc_noise
    scales the forecast-branch noise); init (N, 6) initial augmented anomalies (Tw/Tsed columns unused).
    Returns fm, fv (T, HMAX): forecast mean / variance of the day-mean temperature from origin row t at lead l + 1,
    am (T,) analysis-cycle prior mean of Tmean (the 0-lead background), and aug_mean (T, 8) posterior means.
    fgw (T,) groundwater share of the inflow; gnoise (T, N), gfnoise (T, N, HMAX) draws for the optional b_gw;
    bnoise (T, N), bfnoise (T, N, HMAX) draws for the optional output bias b_out."""
    T = Q.shape[0]
    N = noise.shape[1]
    st = np.zeros((N, 5))
    aug = np.zeros((N, NAUG))
    for n in range(N):
        for j in range(5):
            st[n, j] = state0[j]
        for j in range(2, NAUG):
            aug[n, j] = init[n, j]
    Pn = np.zeros((N, 8))
    rho = np.exp(-1.0 / tau_b)
    sq = np.sqrt(1.0 - rho * rho)
    rg = np.exp(-1.0 / tau_gw)
    sqg = np.sqrt(1.0 - rg * rg)
    rbi = np.exp(-1.0 / tau_bias)
    sqbi = np.sqrt(1.0 - rbi * rbi)
    fm = np.full((T, HMAX), np.nan)
    fv = np.full((T, HMAX), np.nan)
    am = np.full(T, np.nan)
    aug_mean = np.full((T, NAUG), np.nan)
    q1 = np.zeros((N, 1)); ti1 = np.zeros((N, 1)); tg1 = np.zeros((N, 1))
    tm1 = np.zeros((N, 1)); te1 = np.zeros((N, 1))
    fl = np.zeros((1, 1, core.NFL))
    bh = np.zeros(N)
    bg = np.zeros(N)
    bo = np.zeros(N)
    sth = np.zeros((N, 5))
    z = np.zeros((N, NAUG))
    hx = np.zeros(N)
    for t in range(T):
        # ---------------- forecast step t-1 -> t (row 0 starts from the warm-up state)
        _params(P0, aug, Pn, shade0_logit)
        for n in range(N):
            q1[n, 0] = Q[t]
            ti1[n, 0] = Tin[t] + aug[n, 2] + fgw[t] * aug[n, 6]
            tg1[n, 0] = Tgw[t]
        core.heat_kernel(q1, ti1, tg1, Sin[t:t + 1], LWsky[t:t + 1], LWveg[t:t + 1], f0[t:t + 1], ea[t:t + 1],
                         cb[t:t + 1], Ta[t:t + 1], Pn, st, False, tm1, te1, fl)
        # model noise: additive on the water temperature, AR(1) inflow anomaly, random-walk parameters
        for n in range(N):
            st[n, 0] = st[n, 0] + sig_T * noise[t, n, 0]
            if st[n, 0] < 0.0 and st[n, 2] <= 0.0:
                st[n, 0] = 0.0
            aug[n, 2] = rho * aug[n, 2] + sig_b * sq * noise[t, n, 1]
            for j in range(3, 6):
                aug[n, j] = min(max(aug[n, j] + rw * noise[t, n, j - 1], th_lo), th_hi)
            aug[n, 6] = rg * aug[n, 6] + sig_gw * sqg * gnoise[t, n]
            aug[n, 7] = rbi * aug[n, 7] + sig_bias * sqbi * bnoise[t, n]
            hx[n] = tm1[n, 0] + aug[n, 7]
        hm = 0.0
        for n in range(N):
            hm += hx[n]
        hm /= N
        am[t] = hm
        # ---------------- analysis with the observation of row t
        yt = y[t]
        if np.isfinite(yt) and yt > 0.5:
            for n in range(N):
                z[n, 0] = st[n, 0]
                z[n, 1] = st[n, 1]
                for j in range(2, NAUG):
                    z[n, j] = aug[n, j]
            vh = 0.0
            for n in range(N):
                vh += (hx[n] - hm) ** 2
            vh /= (N - 1)
            R = sig_o * sig_o
            S = vh + R
            d = yt - hm
            lim = clip * np.sqrt(S)
            if d > lim:
                d = lim
            elif d < -lim:
                d = -lim
            asrf = 1.0 / (1.0 + np.sqrt(R / S))
            old_net = np.zeros(N)
            for n in range(N):
                old_net[n] = aug[n, 4]
            for j in range(NAUG):
                zm = 0.0
                for n in range(N):
                    zm += z[n, j]
                zm /= N
                c = 0.0
                sb = 0.0
                for n in range(N):
                    c += (z[n, j] - zm) * (hx[n] - hm)
                    sb += (z[n, j] - zm) ** 2
                c /= (N - 1)
                sb = np.sqrt(sb / (N - 1))
                K = c / S
                zma = zm + K * d
                sa = 0.0
                for n in range(N):
                    zp = (z[n, j] - zm) - asrf * K * (hx[n] - hm)
                    z[n, j] = zp
                    sa += zp * zp
                sa = np.sqrt(sa / (N - 1))
                fac = 1.0
                if sa > 1e-12:
                    fac = 1.0 + rtps * (sb - sa) / sa
                for n in range(N):
                    z[n, j] = zma + z[n, j] * fac
            for n in range(N):
                st[n, 0] = z[n, 0]
                st[n, 1] = z[n, 1]
                if st[n, 2] <= 0.0:
                    if st[n, 0] < 0.0:
                        st[n, 0] = 0.0
                    if st[n, 1] < 0.0:
                        st[n, 1] = 0.0
                aug[n, 2] = z[n, 2]
                for j in range(3, 6):
                    aug[n, j] = min(max(z[n, j], th_lo), th_hi)
                aug[n, 6] = z[n, 6]
                aug[n, 7] = z[n, 7]
                # the exchange-surface multiplier moved: rescale the volume and area states with it
                r = np.exp(aug[n, 4] - old_net[n])
                st[n, 3] *= r
                st[n, 4] *= r
        for j in range(NAUG):
            s = 0.0
            for n in range(N):
                s += (st[n, j] if j < 2 else aug[n, j])
            aug_mean[t, j] = s / N
        # ---------------- forecasts from the analysis of row t: rows t+1 .. t+HMAX
        H = min(HMAX, T - 1 - t)
        if H <= 0:
            continue
        _params(P0, aug, Pn, shade0_logit)
        for n in range(N):
            for j in range(5):
                sth[n, j] = st[n, j]
            bh[n] = aug[n, 2]
            bg[n] = aug[n, 6]
            bo[n] = aug[n, 7]
        for k in range(H):
            r = t + 1 + k
            for n in range(N):
                q1[n, 0] = Q[r]
                ti1[n, 0] = Tin[r] + bh[n] + fgw[r] * bg[n]
                tg1[n, 0] = Tgw[r]
            core.heat_kernel(q1, ti1, tg1, Sin[r:r + 1], LWsky[r:r + 1], LWveg[r:r + 1], f0[r:r + 1], ea[r:r + 1],
                             cb[r:r + 1], Ta[r:r + 1], Pn, sth, False, tm1, te1, fl)
            for n in range(N):
                bo[n] = rbi * bo[n] + fc_noise * sig_bias * sqbi * bfnoise[t, n, k]
                hx[n] = tm1[n, 0] + bo[n]
            m = 0.0
            for n in range(N):
                m += hx[n]
            m /= N
            v = 0.0
            for n in range(N):
                v += (hx[n] - m) ** 2
            fm[t, k] = m
            fv[t, k] = v / (N - 1)
            # the same model noise as the analysis cycle (fixed draws: they do not depend on any observation)
            for n in range(N):
                sth[n, 0] = sth[n, 0] + fc_noise * sig_T * fnoise[t, n, 2 * k]
                if sth[n, 0] < 0.0 and sth[n, 2] <= 0.0:
                    sth[n, 0] = 0.0
                bh[n] = rho * bh[n] + fc_noise * sig_b * sq * fnoise[t, n, 2 * k + 1]
                bg[n] = rg * bg[n] + fc_noise * sig_gw * sqg * gfnoise[t, n, k]
    return fm, fv, am, aug_mean


DEFAULT = {'N': 32, 'seed': 20261128, 'sig_o': 0.3, 'sig_T': 0.2, 'sig_b': 2.0, 'tau_b': 60.0, 'rw': 0.01,
           'rtps': 0.5, 'clip': 4.0, 'th_lo': -3.0, 'th_hi': 3.0, 'sd_sh': 0.8, 'sd_net': 0.5, 'sd_wf': 0.4,
           'sd_b0': 2.0, 'fc_noise': 1.0,
           'sig_gw': 0.0, 'tau_gw': 365.0, 'sig_bias': 0.0, 'tau_bias': 30.0}


def filter_batch(pp, y, hp=None):
    """pp from heatprep.prep(batch); y (T,) observed water temperature on batch rows (only rows the forecast may use
    matter: row t's forecasts use y[: t + 1]). Returns dict fm, fv (T, HMAX), am (T,), aug_mean (T, 8)."""
    h = dict(DEFAULT)
    h.update(hp or {})
    N = int(h['N'])
    T = len(pp['Q'])
    rng = np.random.default_rng(int(h['seed']))
    noise = rng.standard_normal((T, N, 6))
    fnoise = rng.standard_normal((T, N, 2 * HMAX))
    rg = np.random.default_rng([int(h['seed']), 7])          # own stream: r0 draws stay identical
    gnoise = rg.standard_normal((T, N))
    gfnoise = rg.standard_normal((T, N, HMAX))
    init = np.zeros((N, NAUG))
    g = np.random.default_rng(int(h['seed']) + 1).standard_normal((N, 6))
    g -= g.mean(0)
    g /= g.std(0, ddof=1)
    init[:, 2] = h['sd_b0'] * g[:, 2]
    init[:, 3] = h['sd_sh'] * g[:, 3]
    init[:, 4] = h['sd_net'] * g[:, 4]
    init[:, 5] = h['sd_wf'] * g[:, 5]
    if h['sig_gw'] > 0:
        gg = np.random.default_rng([int(h['seed']), 8]).standard_normal(N)
        init[:, 6] = h['sig_gw'] * (gg - gg.mean()) / gg.std(ddof=1)
    rb = np.random.default_rng([int(h['seed']), 9])          # own stream for the output bias (r0 draws unchanged)
    bnoise = rb.standard_normal((T, N))
    bfnoise = rb.standard_normal((T, N, HMAX))
    if h['sig_bias'] > 0:
        gb = rb.standard_normal(N)
        init[:, 7] = h['sig_bias'] * (gb - gb.mean()) / gb.std(ddof=1)
    fgw = np.asarray(pp.get('frac_gw', np.zeros(T)), float)
    P0 = np.asarray(pp['P'], float)
    s0 = min(max(P0[0], 1e-3), 0.95 - 1e-3) / 0.95
    sh_logit = float(np.log(s0 / (1 - s0)))
    m = pp['met']
    c = lambda a: np.ascontiguousarray(np.asarray(a, float))
    fm, fv, am, augm = run_filter(c(pp['Q']), c(pp['Tin']), c(pp['Tgw']), c(m['Sin']), c(m['LWsky']), c(m['LWveg']),
                                  c(m['f0']), c(m['ea']), c(m['cb']), c(m['Ta']), P0, c(pp['state0']),
                                  c(y), noise, fnoise, init, float(h['fc_noise']), float(h['sig_o']), float(h['sig_T']), float(h['sig_b']),
                                  float(h['tau_b']), float(h['rw']), float(h['rtps']), float(h['clip']),
                                  float(h['th_lo']), float(h['th_hi']), sh_logit, c(fgw), gnoise, gfnoise,
                                  float(h['sig_gw']), float(h['tau_gw']), bnoise, bfnoise, float(h['sig_bias']),
                                  float(h['tau_bias']))
    return {'fm': fm, 'fv': fv, 'am': am, 'aug_mean': augm}
