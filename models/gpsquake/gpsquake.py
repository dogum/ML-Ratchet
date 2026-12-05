"""GPSQuake — Physics-Kernel Gaussian Process for daily 3-component GNSS displacement time series.

Self-contained numpy/scipy inference (zero mlratchet or torch imports).
Separates daily East/North/Up GNSS series (with irregular gaps and formal uncertainties) into:
  - secular plate velocity + quasi-periodic annual/semi-annual seasonal loading,
  - multi-scale colored geodetic noise (two-scale Matérn-1/2 flicker + Matérn-3/2 random walk
    + heteroscedastic formal daily noise, with empirical-Bayes per-station pre-event variance scaling),
  - tectonic transient: seasonal-only null, earthquake (coseismic step with partial-day offset
    + optional Marone-1991 logarithmic postseismic relaxation), or slow-slip tanh ramp.

Exact Bayesian model averaging across 150+ physical hypotheses via a single Cholesky factorization
per component and closed-form rank-1 / rank-2 Woodbury marginal likelihoods.
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular

CLASSES = ("seasonal", "earthquake", "slow_slip")
T_LO = -365
T_HI = 60
T_LEN = T_HI - T_LO + 1  # 426 daily slots: -365..+60
YEAR_DAYS = 365.25
TWO_PI = 2.0 * np.pi

# Hypothesis grids (fixed physical geometry across NumPy, PyTorch, and browser TypeScript)
# Earthquake onset times: dense 0.5-day steps in [-3, +3] (integers allow partial-day UTC step;
# half-integers represent clean overnight steps), plus off-center search at [-12, -8, -5, 5, 8, 12].
EQ_CENTER_TIMES = np.array(
    [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64
)
EQ_OFF_TIMES = np.array([-12.0, -8.0, -5.0, 5.0, 8.0, 12.0], dtype=np.float64)
EQ_TIMES = np.concatenate([EQ_CENTER_TIMES, EQ_OFF_TIMES])  # 19 onset times (legacy discrete grid)
EQ_IS_CENTER = np.array([True] * len(EQ_CENTER_TIMES) + [False] * len(EQ_OFF_TIMES), dtype=bool)
# Integer earthquake days for exact continuous-UTC day-0 marginalization (Uniform(0,1) => var = 1/12)
EQ_INT_CENTER = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float64)
EQ_INT_TIMES = np.concatenate([EQ_INT_CENTER, EQ_OFF_TIMES])  # 13 integer onset days
EQ_INT_IS_CENTER = np.array([True] * len(EQ_INT_CENTER) + [False] * len(EQ_OFF_TIMES), dtype=bool)
RHO_UTC = 1.0 / np.sqrt(12.0)
EQ_POST_TAUS = np.array([6.0, 22.0], dtype=np.float64)  # postseismic log time constants (days)

# Slow-slip midpoint times (days) and half-durations tau_sse (days; 90% slip ~ 2.94 * tau)
SSE_TIMES = np.array([-18.0, -14.0, -10.0, -6.0, -2.0, 2.0, 6.0, 10.0, 14.0, 18.0], dtype=np.float64)
SSE_TAUS = np.array([4.0, 7.5, 13.0, 22.0], dtype=np.float64)


def default_textbook_params() -> dict[str, Any]:
    """Textbook white-noise + rigid-sinusoid GP starting point (r1)."""
    return {
        "version": "r1_textbook",
        "use_colored_kernel": False,
        "use_quasi_periodic": False,
        "use_eb_noise_scale": False,
        "use_postseismic": False,
        "use_utc_marginal": False,
        "use_spike_guard": False,
        "use_svgp_head": False,
        # Diffuse mean/trend priors (E, N, U)
        "sig_0": np.array([200.0, 200.0, 200.0], dtype=np.float64),
        "sig_v": np.array([100.0, 100.0, 50.0], dtype=np.float64),
        "sig_a1": np.array([6.0, 6.0, 15.0], dtype=np.float64),
        "sig_a2": np.array([2.5, 2.5, 6.0], dtype=np.float64),
        "ell_qp": np.array([4.0, 4.0, 4.0], dtype=np.float64),  # years
        # Colored noise kernels (inactive when use_colored_kernel=False)
        "sig_fl1": np.array([1.2, 1.2, 3.2], dtype=np.float64),
        "ell_fl1": np.array([12.0, 12.0, 12.0], dtype=np.float64),
        "sig_fl2": np.array([1.0, 1.0, 2.8], dtype=np.float64),
        "ell_fl2": np.array([65.0, 65.0, 65.0], dtype=np.float64),
        "sig_rw": np.array([1.0, 1.0, 2.5], dtype=np.float64),
        "ell_rw": np.array([220.0, 220.0, 220.0], dtype=np.float64),
        # White noise floor & formal sigma scale
        "sig_floor": np.array([0.8, 0.8, 2.5], dtype=np.float64),
        "alpha_obs": np.array([1.2, 1.2, 1.2], dtype=np.float64),
        "nu0": np.array([18.0, 18.0, 18.0], dtype=np.float64),
        # Earthquake scale mixture & postseismic prior
        "tau_eq_h": np.array([5.0, 22.0, 110.0, 600.0], dtype=np.float64),
        "eq_scale_logits": np.array([0.2, 0.4, 0.2, -0.3], dtype=np.float64),
        "gamma_eq_u": 0.45,
        "rho_post": 0.25,
        "r_sp": 0.45,
        "logit_p_post": 0.4,
        "log_eq_off_weight": -2.5,
        "post_min_scale_idx": 0,
        # Slow-slip scale mixture & duration weights
        "tau_sse_h": np.array([3.5, 8.0, 18.0], dtype=np.float64),
        "sse_scale_logits": np.array([0.4, 0.3, -0.5], dtype=np.float64),
        "gamma_sse_u": 0.35,
        "sse_tau_logits": np.array([0.0, 0.3, 0.3, 0.0], dtype=np.float64),
        # Class log-priors and marginal-likelihood temperature
        "class_log_prior": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        "bf_temp": 1.0,
        # Spike guard threshold (MAD multiples)
        "spike_kappa": 5.5,
        # Error-bar widening factor (fitted strictly on dev residuals after model freeze)
        "widen_mm": np.array([1.0, 1.0, 1.0], dtype=np.float64),
    }


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def _log_softmax(a: np.ndarray) -> np.ndarray:
    return a - float(_logsumexp(a))


def guard_isolated_spikes(
    t: np.ndarray, y: np.ndarray, sig: np.ndarray, kappa: float = 5.5
) -> np.ndarray:
    """Inflate effective sigma ONLY for isolated 1-to-5-day GNSS coordinate blunders whose
    flanking neighbors on both sides agree.

    Compares each point y[i] against the local medians on its left window [t[i]-12, t[i]-3]
    and right window [t[i]+3, t[i]+12] (plus immediate 1-day neighbors for crisp 1-day spikes).
    A genuine earthquake step or slow-slip ramp shifts med_R away from med_L (large d_span),
    so min(d_L, d_R) <= d_span and it is NEVER flagged. An isolated 1-to-5-day NGL ambiguity
    blunder jumps far from BOTH med_L and med_R while med_L and med_R agree (small d_span).
    """
    sig_eff = sig.astype(np.float64, copy=True)
    n = len(t)
    if n < 7:
        return sig_eff
    for c in range(3):
        yc = y[:, c]
        sc = sig_eff[:, c]
        diffs = np.abs(np.diff(yc))
        gap_ok = np.diff(t) <= 3.0
        mad_d = float(np.median(diffs[gap_ok])) * 1.4826 / np.sqrt(2.0) if np.any(gap_ok) else 1.5
        floor_c = max(mad_d, 0.6 if c < 2 else 2.0)

        # Pass 1: crisp 1-day spikes (immediate neighbors agree)
        for i in range(1, n - 1):
            if (t[i] - t[i - 1]) <= 5.0 and (t[i + 1] - t[i]) <= 5.0:
                d_prev = abs(yc[i] - yc[i - 1])
                d_next = abs(yc[i] - yc[i + 1])
                d_span = abs(yc[i + 1] - yc[i - 1])
                thr = kappa * max(sc[i], floor_c)
                if min(d_prev, d_next) > thr and d_span < 0.45 * min(d_prev, d_next):
                    exc = 0.5 * (d_prev + d_next)
                    sig_eff[i, c] = max(sig_eff[i, c], 4.0 * exc)

        # Pass 2: 2-to-5-day isolated NGL coordinate blunders (flanking windows agree)
        for i in range(n):
            ti = t[i]
            # Flanking reference windows outside a +/-3 day buffer around ti
            left = (t >= ti - 14.0) & (t <= ti - 3.0)
            right = (t >= ti + 3.0) & (t <= ti + 14.0)
            if int(np.sum(left)) >= 3 and int(np.sum(right)) >= 3:
                ml = float(np.median(yc[left]))
                mr = float(np.median(yc[right]))
                d_l = abs(yc[i] - ml)
                d_r = abs(yc[i] - mr)
                d_span = abs(mr - ml)
                thr = max(kappa * max(sc[i], floor_c), 12.0 if c < 2 else 30.0)
                if min(d_l, d_r) > thr and d_span < 0.35 * min(d_l, d_r):
                    exc = 0.5 * (d_l + d_r)
                    sig_eff[i, c] = max(sig_eff[i, c], 4.0 * exc)
            elif i < 5 or i >= n - 5:
                # Edge points: screen only gross >80mm blunders vs nearby 10-day median
                near = (np.abs(t - ti) >= 3.0) & (np.abs(t - ti) <= 15.0)
                if int(np.sum(near)) >= 4:
                    exc = abs(yc[i] - float(np.median(yc[near])))
                    if exc > max(20.0 * floor_c, 80.0):
                        sig_eff[i, c] = max(sig_eff[i, c], 4.0 * exc)
    return sig_eff


def compress_observations(
    t_days: np.ndarray,
    y_mm: np.ndarray,
    sig_mm: np.ndarray,
    use_spike_guard: bool = False,
    spike_kappa: float = 5.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Adaptive precision-weighted compression of irregular daily observations.

    - Pre-event wing (t < -35 d): 5-day precision-weighted bins (exact for trend, seasonal,
      and smooth colored noise; cuts GP matrix dimension from ~426 to <= 162).
    - Central event zone (t >= -35 d): exact 1-day daily resolution.

    Returns (t_nodes [M], y_nodes [M, 3], var_obs [M, 3], counts [M]).
    """
    t = np.asarray(t_days, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    s = np.clip(np.asarray(sig_mm, dtype=np.float64), 0.25, 50.0)
    if y.ndim == 2 and y.shape[0] == 3 and y.shape[1] == len(t) and len(t) != 3:
        y = y.T
        s = s.T

    order = np.argsort(t)
    t, y, s = t[order], y[order], s[order]

    # Center each component by pre-event median (translation-invariant)
    pre = t <= -15.0
    if np.sum(pre) >= 10:
        med = np.median(y[pre], axis=0)
    else:
        med = np.median(y, axis=0)
    y = y - med

    if use_spike_guard:
        s = guard_isolated_spikes(t, y, s, kappa=spike_kappa)

    t_list, y_list, v_list, n_list = [], [], [], []
    # Pre-event wing: 5-day bins over [-365, -36] -> bin_id = floor((t - (-365)) / 5)
    wing = t < -35.0
    if np.any(wing):
        tw, yw, sw = t[wing], y[wing], s[wing]
        bin_ids = np.floor((tw + 365.0) / 5.0).astype(np.int32)
        for bid in np.unique(bin_ids):
            sel = bin_ids == bid
            nb = int(np.sum(sel))
            prec = 1.0 / (sw[sel] ** 2)
            prec_sum = np.sum(prec, axis=0)
            t_list.append(float(np.mean(tw[sel])))
            y_list.append(np.sum(prec * yw[sel], axis=0) / prec_sum)
            v_list.append(1.0 / prec_sum)
            n_list.append(float(nb))

    # Central event zone: exact 1-day nodes for t >= -35
    core = ~wing
    if np.any(core):
        tc, yc, sc = t[core], y[core], s[core]
        for i in range(len(tc)):
            t_list.append(float(tc[i]))
            y_list.append(yc[i])
            v_list.append(sc[i] ** 2)
            n_list.append(1.0)

    return (
        np.asarray(t_list, dtype=np.float64),
        np.asarray(y_list, dtype=np.float64),
        np.asarray(v_list, dtype=np.float64),
        np.asarray(n_list, dtype=np.float64),
    )


def build_basis_matrix(
    t_nodes: np.ndarray, use_postseismic: bool = True, use_utc_marginal: bool = False
) -> dict[str, np.ndarray]:
    """Construct all tectonic temporal basis vectors on the observed nodes t_nodes [M]."""
    m = len(t_nodes)
    eq_times = EQ_INT_TIMES if use_utc_marginal else EQ_TIMES
    n_eq = len(eq_times)

    # 1. Earthquake step columns: [M, N_eq]
    phi_step = np.zeros((m, n_eq), dtype=np.float64)
    for j, tev in enumerate(eq_times):
        dt = t_nodes - tev
        phi_step[:, j] = np.where(dt > 0.25, 1.0, np.where(dt < -0.25, 0.0, 0.5))

    # 1b. Exact day-of-quake UTC departure basis: 1_{t == tev} for continuous rupture time in [0, 24h)
    if use_utc_marginal:
        phi_utc = np.zeros((m, n_eq), dtype=np.float64)
        for j, tev in enumerate(eq_times):
            phi_utc[:, j] = np.where(np.abs(t_nodes - tev) <= 0.25, 1.0, 0.0)
    else:
        phi_utc = np.zeros((m, 0), dtype=np.float64)

    # 2. Postseismic log columns: [M, N_eq * N_tau_p], normalized to 1.0 at +60 days
    if use_postseismic:
        n_pt = len(EQ_POST_TAUS)
        phi_post = np.zeros((m, n_eq * n_pt), dtype=np.float64)
        for j, tev in enumerate(eq_times):
            dt = t_nodes - tev
            pos = dt > 0.25
            for k, tp in enumerate(EQ_POST_TAUS):
                norm = np.log1p(60.0 / tp)
                phi_post[pos, j * n_pt + k] = np.log1p(dt[pos] / tp) / norm
    else:
        phi_post = np.zeros((m, 0), dtype=np.float64)

    # 3. Slow-slip tanh ramp columns: [M, N_sse_t * N_sse_tau]
    n_st = len(SSE_TIMES)
    n_sd = len(SSE_TAUS)
    phi_sse = np.zeros((m, n_st * n_sd), dtype=np.float64)
    for j, tev in enumerate(SSE_TIMES):
        for k, tau in enumerate(SSE_TAUS):
            phi_sse[:, j * n_sd + k] = 0.5 * (1.0 + np.tanh((t_nodes - tev) / tau))

    return {
        "phi_step": phi_step,
        "phi_utc": phi_utc,
        "phi_post": phi_post,
        "phi_sse": phi_sse,
        "phi_all": np.concatenate([phi_step, phi_utc, phi_post, phi_sse], axis=1),
    }


def build_background_kernels(
    t_nodes: np.ndarray,
    var_obs_c: np.ndarray,
    counts: np.ndarray,
    c: int,
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact component-c GP background kernel matrices: (K_mean, K_color, diag_white).

    - K_mean: offset + secular velocity + (quasi-periodic) annual & semi-annual seasonal kernel
    - K_color: two-scale Matérn-1/2 flicker + Matérn-3/2 random walk colored noise kernel
    - diag_white: white noise floor / counts + alpha_obs^2 * var_obs_c
    """
    u = t_nodes / YEAR_DAYS
    du = u[:, None] - u[None, :]
    dt = np.abs(t_nodes[:, None] - t_nodes[None, :])

    # Offset + linear secular velocity
    s0 = float(params["sig_0"][c])
    sv = float(params["sig_v"][c])
    sa1 = float(params["sig_a1"][c])
    sa2 = float(params["sig_a2"][c])

    k_seas = (sa1 ** 2) * np.cos(TWO_PI * du) + (sa2 ** 2) * np.cos(2.0 * TWO_PI * du)
    if params.get("use_quasi_periodic", False):
        ell_qp = float(params["ell_qp"][c])
        k_seas = k_seas * np.exp(-0.5 * (du / ell_qp) ** 2)

    k_mean = (s0 ** 2) + (sv ** 2) * np.outer(u, u) + k_seas

    if params.get("use_colored_kernel", True):
        sf1, lf1 = float(params["sig_fl1"][c]), float(params["ell_fl1"][c])
        sf2, lf2 = float(params["sig_fl2"][c]), float(params["ell_fl2"][c])
        srw, lrw = float(params["sig_rw"][c]), float(params["ell_rw"][c])
        z_rw = (np.sqrt(3.0) * dt) / lrw
        k_color = (
            (sf1 ** 2) * np.exp(-dt / lf1)
            + (sf2 ** 2) * np.exp(-dt / lf2)
            + (srw ** 2) * (1.0 + z_rw) * np.exp(-z_rw)
        )
    else:
        k_color = np.zeros_like(k_mean)

    sf = float(params["sig_floor"][c])
    ao = float(params["alpha_obs"][c])
    diag_white = (sf ** 2) / counts + (ao ** 2) * var_obs_c + 1e-5
    return k_mean, k_color, diag_white


def _rank1_woodbury(w_norm2: np.ndarray, q: np.ndarray, tau2: np.ndarray):
    """Vectorized exact rank-1 GP Woodbury marginal likelihood and posterior mean/variance.

    w_norm2: [H], q: [H], tau2: [S] -> returns (log_bf [S, H], mu [S, H], var [S, H]).
    """
    denom = 1.0 + tau2[:, None] * w_norm2[None, :]  # [S, H]
    var = tau2[:, None] / denom
    mu = var * q[None, :]
    log_bf = 0.5 * (q[None, :] * mu - np.log(denom))
    return log_bf, mu, var


def _rank2_woodbury(
    a00: np.ndarray,
    a01: np.ndarray,
    a11: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    tau1_sq: np.ndarray,
    rho: float,
    r_sp: float,
):
    """Vectorized exact rank-2 GP Woodbury (coseismic step + postseismic log relaxation).

    Prior covariance Sigma = tau1_sq * [[1, r*rho], [r*rho, rho^2]].
    Uses V = (I + Sigma A)^{-1} Sigma so it is unconditionally well-conditioned even if rho -> 0.
    Returns (log_bf [S, H], mu_step [S, H], var_step [S, H], mu_post [S, H]).
    """
    s00 = tau1_sq[:, None]
    s01 = tau1_sq[:, None] * (r_sp * rho)
    s11 = tau1_sq[:, None] * (rho * rho)

    # M = I + Sigma @ A
    m00 = 1.0 + s00 * a00[None, :] + s01 * a01[None, :]
    m01 = s00 * a01[None, :] + s01 * a11[None, :]
    m10 = s01 * a00[None, :] + s11 * a01[None, :]
    m11 = 1.0 + s01 * a01[None, :] + s11 * a11[None, :]

    det = np.maximum(m00 * m11 - m01 * m10, 1e-12)
    inv_det = 1.0 / det

    # V = M^{-1} @ Sigma (symmetric 2x2 posterior covariance)
    v00 = (m11 * s00 - m01 * s01) * inv_det
    v01 = (m11 * s01 - m01 * s11) * inv_det
    v11 = (-m10 * s01 + m00 * s11) * inv_det

    mu0 = v00 * q0[None, :] + v01 * q1[None, :]
    mu1 = v01 * q0[None, :] + v11 * q1[None, :]
    quad = q0[None, :] * mu0 + q1[None, :] * mu1
    log_bf = 0.5 * (quad - np.log(det))
    return log_bf, mu0, np.maximum(v00, 0.0), mu1


def _rank3_woodbury(
    a00: np.ndarray,
    a01: np.ndarray,
    a02: np.ndarray,
    a11: np.ndarray,
    a12: np.ndarray,
    a22: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    tau1_sq: np.ndarray,
    rho: float,
    r_sp: float,
    rho_utc: float = RHO_UTC,
):
    """Vectorized exact rank-3 GP Woodbury (coseismic step + postseismic log + continuous UTC day-0).

    Prior covariance Sigma = tau1_sq * [[1, r*rho, 0], [r*rho, rho^2, 0], [0, 0, rho_utc^2]].
    Uses V = (I + Sigma A)^{-1} Sigma via explicit 3x3 cofactors: exact and unconditionally
    well-conditioned even when day-0 is missing (a22 = a02 = a12 = q2 = 0).
    Returns (log_bf [S, H], mu_step [S, H], var_step [S, H], mu_post [S, H], mu_utc [S, H]).
    """
    s00 = tau1_sq[:, None]
    s01 = tau1_sq[:, None] * (r_sp * rho)
    s11 = tau1_sq[:, None] * (rho * rho)
    s22 = tau1_sq[:, None] * (rho_utc * rho_utc)

    # M = I_3 + Sigma @ A (explicit 9 entries)
    m00 = 1.0 + s00 * a00[None, :] + s01 * a01[None, :]
    m01 = s00 * a01[None, :] + s01 * a11[None, :]
    m02 = s00 * a02[None, :] + s01 * a12[None, :]
    m10 = s01 * a00[None, :] + s11 * a01[None, :]
    m11 = 1.0 + s01 * a01[None, :] + s11 * a11[None, :]
    m12 = s01 * a02[None, :] + s11 * a12[None, :]
    m20 = s22 * a02[None, :]
    m21 = s22 * a12[None, :]
    m22 = 1.0 + s22 * a22[None, :]

    # Cofactors of M
    c00 = m11 * m22 - m12 * m21
    c01 = -(m10 * m22 - m12 * m20)
    c02 = m10 * m21 - m11 * m20
    c10 = -(m01 * m22 - m02 * m21)
    c11 = m00 * m22 - m02 * m20
    c12 = -(m00 * m21 - m01 * m20)
    c20 = m01 * m12 - m02 * m11
    c21 = -(m00 * m12 - m02 * m10)
    c22 = m00 * m11 - m01 * m10

    det = np.maximum(m00 * c00 + m01 * c01 + m02 * c02, 1e-12)
    inv_det = 1.0 / det

    # M^{-1} = C^T / det
    i00, i01, i02 = c00 * inv_det, c10 * inv_det, c20 * inv_det
    i10, i11, i12 = c01 * inv_det, c11 * inv_det, c21 * inv_det
    i20, i21, i22 = c02 * inv_det, c12 * inv_det, c22 * inv_det

    # Symmetric posterior covariance V = M^{-1} @ Sigma
    v00 = i00 * s00 + i01 * s01
    v01 = i00 * s01 + i01 * s11
    v02 = i02 * s22
    v11 = i10 * s01 + i11 * s11
    v12 = i12 * s22
    v22 = i22 * s22

    mu0 = v00 * q0[None, :] + v01 * q1[None, :] + v02 * q2[None, :]
    mu1 = v01 * q0[None, :] + v11 * q1[None, :] + v12 * q2[None, :]
    mu2 = v02 * q0[None, :] + v12 * q1[None, :] + v22 * q2[None, :]
    quad = q0[None, :] * mu0 + q1[None, :] * mu1 + q2[None, :] * mu2
    log_bf = 0.5 * (quad - np.log(det))
    return log_bf, mu0, np.maximum(v00, 0.0), mu1, mu2


def _svgp_rbf_predict(feat: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Optional Sparse Variational GP (RBF kernel) readout over Physics-GP sufficient statistics."""
    x_mean = params["svgp_x_mean"]
    x_std = params["svgp_x_std"]
    z = (feat - x_mean) / x_std  # [D]
    inducing = params["svgp_Z"]  # [M_u, D]
    ell = params["svgp_ell"]  # [D]
    diff = (z[None, :] - inducing) / ell[None, :]
    k_xz = np.exp(-0.5 * np.sum(diff * diff, axis=1))  # [M_u]
    # Pre-solved dual weights alpha = K_uu^{-1} m_u stored directly in weights for O(M_u) inference
    logits = params["svgp_b_cls"] + k_xz @ params["svgp_alpha_cls"]  # [3]
    disp_scale = params["svgp_b_disp"] + k_xz @ params["svgp_alpha_disp"]  # [3]
    return logits, disp_scale


def extract_svgp_features(core: dict[str, Any]) -> np.ndarray:
    """18 dimensionless Physics-GP sufficient statistics for optional Sparse GP readout (r5)."""
    log_bf_eq = float(core["log_bf_eq"])
    log_bf_sse = float(core["log_bf_sse"])
    log_bf_step_only = float(core["log_bf_step_only"])
    log_bf_step_post = float(core["log_bf_step_post"])
    d_eq = core["disp_eq_mm"]
    d_sse = core["disp_sse_mm"]
    s_eq = core["sigma_eq_mm"]
    s_sse = core["sigma_sse_mm"]
    h_eq = float(np.hypot(d_eq[0], d_eq[1]))
    h_sse = float(np.hypot(d_sse[0], d_sse[1]))
    sn_eq = h_eq / (float(np.hypot(s_eq[0], s_eq[1])) + 1e-3)
    sn_sse = h_sse / (float(np.hypot(s_sse[0], s_sse[1])) + 1e-3)
    vh_eq = abs(float(d_eq[2])) / (h_eq + 1.0)
    vh_sse = abs(float(d_sse[2])) / (h_sse + 1.0)
    post_h = float(np.hypot(core["postseismic_60d_mm"][0], core["postseismic_60d_mm"][1]))
    post_ratio = post_h / (h_eq + 1.0)
    ns = core["noise_scale"]
    return np.array([
        np.arcsinh(log_bf_eq / 5.0),
        np.arcsinh(log_bf_sse / 5.0),
        np.arcsinh((log_bf_eq - log_bf_sse) / 5.0),
        np.arcsinh((log_bf_step_post - log_bf_step_only) / 3.0),
        np.log1p(h_eq),
        np.log1p(h_sse),
        np.log1p(sn_eq),
        np.log1p(sn_sse),
        vh_eq,
        vh_sse,
        post_ratio,
        float(core["onset_eq_day"]) / 10.0,
        float(core["onset_sse_day"]) / 15.0,
        np.log(max(float(core["slow_slip_tau_days"]), 1.0) / 10.0),
        np.log(max(float(ns[0]), 0.1)),
        np.log(max(float(ns[1]), 0.1)),
        np.log(max(float(ns[2]), 0.1)),
        float(core["post_obs_frac"]),
    ], dtype=np.float64)


def predict_single(
    t_days: np.ndarray,
    y_mm: np.ndarray,
    sig_mm: np.ndarray,
    params: dict[str, Any],
    return_curves: bool = False,
    return_internals: bool = False,
) -> dict[str, Any]:
    """Run exact Physics-Kernel GP inference on one 3-component daily GNSS window."""
    t_nodes, y_nodes, var_obs, counts = compress_observations(
        t_days,
        y_mm,
        sig_mm,
        use_spike_guard=bool(params.get("use_spike_guard", False)),
        spike_kappa=float(params.get("spike_kappa", 5.5)),
    )
    m = len(t_nodes)
    use_post = bool(params.get("use_postseismic", True))
    use_utc = bool(params.get("use_utc_marginal", False))
    eq_times = EQ_INT_TIMES if use_utc else EQ_TIMES
    eq_is_center = EQ_INT_IS_CENTER if use_utc else EQ_IS_CENTER
    basis = build_basis_matrix(t_nodes, use_postseismic=use_post, use_utc_marginal=use_utc)
    phi_all = basis["phi_all"]
    n_eq = len(eq_times)
    n_utc = n_eq if use_utc else 0
    n_pt = len(EQ_POST_TAUS) if use_post else 0
    n_sse = len(SSE_TIMES) * len(SSE_TAUS)

    # Pre-event node mask for empirical-Bayes per-station noise scaling
    pre_idx = np.where(t_nodes <= -25.0)[0]
    m_pre = len(pre_idx)
    use_eb = bool(params.get("use_eb_noise_scale", True)) and m_pre >= 16

    # Prior weights across hypothesis grids (strictly normalized to sum to 1 within each class!)
    eq_scale_lw = _log_softmax(np.asarray(params["eq_scale_logits"], dtype=np.float64))
    n_eq_s = len(eq_scale_lw)
    eq_time_raw = np.where(eq_is_center, 0.0, float(params["log_eq_off_weight"]))
    eq_time_lw = _log_softmax(eq_time_raw)

    p_post = 1.0 / (1.0 + np.exp(-float(params["logit_p_post"]))) if use_post else 0.0
    post_min_s = int(params.get("post_min_scale_idx", 0))
    log_w_pure_s = np.zeros(n_eq_s, dtype=np.float64)
    log_w_post_s = np.full(n_eq_s, -1e9, dtype=np.float64)
    if use_post:
        for s_i in range(n_eq_s):
            if s_i >= post_min_s:
                log_w_pure_s[s_i] = np.log(max(1.0 - p_post, 1e-6))
                log_w_post_s[s_i] = np.log(max(p_post, 1e-6)) - np.log(float(n_pt))

    sse_scale_lw = _log_softmax(np.asarray(params["sse_scale_logits"], dtype=np.float64))
    n_sse_s = len(sse_scale_lw)
    sse_tau_lw = _log_softmax(np.asarray(params["sse_tau_logits"], dtype=np.float64))
    sse_grid_lw = np.repeat(-np.log(float(len(SSE_TIMES))), len(SSE_TIMES))[:, None] + sse_tau_lw[None, :]
    sse_grid_lw = sse_grid_lw.reshape(-1)  # [n_sse], sums to 1 in exp-space

    # Accumulate 3-component exact log Bayes factors & per-component conditional moments
    lbf_eq_pure = np.zeros((n_eq_s, n_eq), dtype=np.float64)
    mu_eq_pure = np.zeros((3, n_eq_s, n_eq), dtype=np.float64)
    var_eq_pure = np.zeros((3, n_eq_s, n_eq), dtype=np.float64)
    mu_eq_pure_u = np.zeros((3, n_eq_s, n_eq), dtype=np.float64)

    if use_post:
        lbf_eq_post = np.zeros((n_eq_s, n_eq * n_pt), dtype=np.float64)
        mu_eq_post_s = np.zeros((3, n_eq_s, n_eq * n_pt), dtype=np.float64)
        var_eq_post_s = np.zeros((3, n_eq_s, n_eq * n_pt), dtype=np.float64)
        mu_eq_post_p = np.zeros((3, n_eq_s, n_eq * n_pt), dtype=np.float64)
        mu_eq_post_u = np.zeros((3, n_eq_s, n_eq * n_pt), dtype=np.float64)
    else:
        lbf_eq_post = np.zeros((n_eq_s, 0), dtype=np.float64)
        mu_eq_post_s = np.zeros((3, n_eq_s, 0), dtype=np.float64)
        var_eq_post_s = np.zeros((3, n_eq_s, 0), dtype=np.float64)
        mu_eq_post_p = np.zeros((3, n_eq_s, 0), dtype=np.float64)
        mu_eq_post_u = np.zeros((3, n_eq_s, 0), dtype=np.float64)

    lbf_sse = np.zeros((n_sse_s, n_sse), dtype=np.float64)
    mu_sse = np.zeros((3, n_sse_s, n_sse), dtype=np.float64)
    var_sse = np.zeros((3, n_sse_s, n_sse), dtype=np.float64)

    noise_scales = np.ones(3, dtype=np.float64)
    chol_cache = []  # kept only if return_curves=True

    tau_eq_h = np.asarray(params["tau_eq_h"], dtype=np.float64)
    tau_sse_h = np.asarray(params["tau_sse_h"], dtype=np.float64)
    gamma_eq_u = float(params["gamma_eq_u"])
    gamma_sse_u = float(params["gamma_sse_u"])
    rho_post = float(params["rho_post"])
    r_sp = float(np.clip(params["r_sp"], -0.9, 0.9))

    for c in range(3):
        k_mean, k_color, diag_white = build_background_kernels(t_nodes, var_obs[:, c], counts, c, params)

        # Stage 1: Empirical-Bayes per-station stochastic noise variance s_eff^2 from pre-event block ONLY
        if use_eb:
            k_pre = k_mean[:m_pre, :m_pre] + k_color[:m_pre, :m_pre]
            k_pre[np.diag_indices(m_pre)] += diag_white[:m_pre]
            L_pre = np.linalg.cholesky(k_pre)
            alpha_pre = solve_triangular(L_pre, y_nodes[:m_pre, c], lower=True)
            nu0 = float(params["nu0"][c])
            dof = max(float(m_pre - 6), 10.0)
            s2 = (nu0 + float(np.dot(alpha_pre, alpha_pre))) / (nu0 + dof)
            s2 = float(np.clip(s2, 0.25, 16.0))
            noise_scales[c] = np.sqrt(s2)
        else:
            s2 = 1.0

        k_total = k_mean + s2 * k_color
        k_total[np.diag_indices(m)] += s2 * diag_white
        L_c = np.linalg.cholesky(k_total)

        if return_curves:
            chol_cache.append((L_c, k_mean, s2 * k_color, s2 * diag_white))

        # Single batched triangular solve for y_c and ALL basis columns simultaneously
        y_tilde = solve_triangular(L_c, y_nodes[:, c], lower=True)
        W_all = solve_triangular(L_c, phi_all, lower=True)

        W_step = W_all[:, :n_eq]
        W_utc = W_all[:, n_eq : n_eq + n_utc]
        W_post = W_all[:, n_eq + n_utc : n_eq + n_utc + n_eq * n_pt]
        W_sse = W_all[:, n_eq + n_utc + n_eq * n_pt :]

        # Component tectonic prior scales (vertical scaled by gamma_u)
        tau_eq_c2 = (tau_eq_h * (gamma_eq_u if c == 2 else 1.0)) ** 2
        tau_sse_c2 = (tau_sse_h * (gamma_sse_u if c == 2 else 1.0)) ** 2

        # 1a. Pure earthquake step (rank-1 legacy, or rank-2 with exact continuous UTC day-0 basis)
        a_step = np.sum(W_step * W_step, axis=0)
        q_step = W_step.T @ y_tilde
        if use_utc:
            a_utc = np.sum(W_utc * W_utc, axis=0)
            q_utc = W_utc.T @ y_tilde
            a_su = np.sum(W_step * W_utc, axis=0)
            lb, mu, vr, mu_u = _rank2_woodbury(a_step, a_su, a_utc, q_step, q_utc, tau_eq_c2, RHO_UTC, 0.0)
            mu_eq_pure_u[c] = mu_u
        else:
            lb, mu, vr = _rank1_woodbury(a_step, q_step, tau_eq_c2)
        lbf_eq_pure += lb
        mu_eq_pure[c] = mu
        var_eq_pure[c] = vr

        # 1b. Earthquake step + postseismic log relaxation (rank-2 legacy, or rank-3 with UTC day-0)
        if use_post:
            step_rep = np.repeat(np.arange(n_eq), n_pt)
            a00 = a_step[step_rep]
            q0 = q_step[step_rep]
            a11 = np.sum(W_post * W_post, axis=0)
            q1 = W_post.T @ y_tilde
            a01 = np.sum(W_step[:, step_rep] * W_post, axis=0)
            if use_utc:
                a22 = a_utc[step_rep]
                q2 = q_utc[step_rep]
                a02 = a_su[step_rep]
                a12 = np.sum(W_post * W_utc[:, step_rep], axis=0)
                lb2, m0, v0, m1, m2 = _rank3_woodbury(
                    a00, a01, a02, a11, a12, a22, q0, q1, q2, tau_eq_c2, rho_post, r_sp, RHO_UTC
                )
                mu_eq_post_u[c] = m2
            else:
                lb2, m0, v0, m1 = _rank2_woodbury(a00, a01, a11, q0, q1, tau_eq_c2, rho_post, r_sp)
            lbf_eq_post += lb2
            mu_eq_post_s[c] = m0
            var_eq_post_s[c] = v0
            mu_eq_post_p[c] = m1

        # 2. Slow-slip tanh ramp (rank-1)
        a_sse = np.sum(W_sse * W_sse, axis=0)
        q_sse = W_sse.T @ y_tilde
        lb_s, mu_s, vr_s = _rank1_woodbury(a_sse, q_sse, tau_sse_c2)
        lbf_sse += lb_s
        mu_sse[c] = mu_s
        var_sse[c] = vr_s

    # Exact marginal log Bayes factors per hypothesis (weighted by normalized hypothesis priors)
    lw_eq_pure = eq_scale_lw[:, None] + eq_time_lw[None, :] + log_w_pure_s[:, None]
    log_post_eq_pure = lbf_eq_pure + lw_eq_pure

    if use_post:
        eq_time_rep_lw = np.repeat(eq_time_lw, n_pt)
        lw_eq_post = eq_scale_lw[:, None] + eq_time_rep_lw[None, :] + log_w_post_s[:, None]
        log_post_eq_post = lbf_eq_post + lw_eq_post
        log_bf_step_only = float(_logsumexp((lbf_eq_pure + eq_scale_lw[:, None] + eq_time_lw[None, :]).reshape(-1)))
        # Normalize postseismic-only marginal likelihood across eligible scales
        post_mask_s = np.arange(n_eq_s) >= post_min_s
        post_scale_lw = _log_softmax(np.where(post_mask_s, eq_scale_lw, -1e9))
        log_bf_step_post = float(_logsumexp((lbf_eq_post + post_scale_lw[:, None] + eq_time_rep_lw[None, :] - np.log(float(n_pt))).reshape(-1)))
        eq_all_lpost = np.concatenate([log_post_eq_pure.reshape(-1), log_post_eq_post.reshape(-1)])
        log_bf_eq = float(_logsumexp(eq_all_lpost))
    else:
        log_bf_step_only = float(_logsumexp(log_post_eq_pure.reshape(-1)))
        log_bf_step_post = log_bf_step_only
        eq_all_lpost = log_post_eq_pure.reshape(-1)
        log_bf_eq = log_bf_step_only

    lw_sse = sse_scale_lw[:, None] + sse_grid_lw[None, :]
    log_post_sse = lbf_sse + lw_sse
    sse_all_lpost = log_post_sse.reshape(-1)
    log_bf_sse = float(_logsumexp(sse_all_lpost))

    # Within-class posterior weights & conditional displacement moments
    w_eq = np.exp(eq_all_lpost - log_bf_eq)
    n_pure_flat = n_eq_s * n_eq
    if use_post:
        mu_eq_all = np.concatenate([mu_eq_pure.reshape(3, -1), mu_eq_post_s.reshape(3, -1)], axis=1)
        var_eq_all = np.concatenate([var_eq_pure.reshape(3, -1), var_eq_post_s.reshape(3, -1)], axis=1)
        post_eq_all = np.concatenate(
            [np.zeros((3, n_pure_flat), dtype=np.float64), mu_eq_post_p.reshape(3, -1)], axis=1
        )
        t_eq_all = np.concatenate([
            np.tile(eq_times, n_eq_s),
            np.tile(np.repeat(eq_times, n_pt), n_eq_s),
        ])
    else:
        mu_eq_all = mu_eq_pure.reshape(3, -1)
        var_eq_all = var_eq_pure.reshape(3, -1)
        post_eq_all = np.zeros((3, n_pure_flat), dtype=np.float64)
        t_eq_all = np.tile(eq_times, n_eq_s)

    disp_eq = mu_eq_all @ w_eq
    var_eq = (var_eq_all + (mu_eq_all - disp_eq[:, None]) ** 2) @ w_eq
    post_60d_eq = post_eq_all @ w_eq
    onset_eq = float(t_eq_all @ w_eq)

    w_sse = np.exp(sse_all_lpost - log_bf_sse)
    mu_sse_flat = mu_sse.reshape(3, -1)
    var_sse_flat = var_sse.reshape(3, -1)
    disp_sse = mu_sse_flat @ w_sse
    var_sse_c = (var_sse_flat + (mu_sse_flat - disp_sse[:, None]) ** 2) @ w_sse
    t_sse_grid = np.tile(np.repeat(SSE_TIMES, len(SSE_TAUS)), n_sse_s)
    tau_sse_grid = np.tile(np.tile(SSE_TAUS, len(SSE_TIMES)), n_sse_s)
    onset_sse = float(t_sse_grid @ w_sse)
    tau_sse_est = float(tau_sse_grid @ w_sse)

    # Class posterior probabilities (with learned class log-priors and BF temperature)
    inv_temp = 1.0 / max(float(params.get("bf_temp", 1.0)), 0.1)
    class_lp = np.asarray(params["class_log_prior"], dtype=np.float64)
    raw_logits = class_lp + inv_temp * np.array([0.0, log_bf_eq, log_bf_sse], dtype=np.float64)

    post_obs_frac = float(np.sum(t_nodes >= 0.0)) / 61.0
    core_summary = {
        "log_bf_eq": log_bf_eq,
        "log_bf_sse": log_bf_sse,
        "log_bf_step_only": log_bf_step_only,
        "log_bf_step_post": log_bf_step_post,
        "disp_eq_mm": disp_eq,
        "disp_sse_mm": disp_sse,
        "sigma_eq_mm": np.sqrt(np.maximum(var_eq, 1e-8)),
        "sigma_sse_mm": np.sqrt(np.maximum(var_sse_c, 1e-8)),
        "postseismic_60d_mm": post_60d_eq,
        "onset_eq_day": onset_eq,
        "onset_sse_day": onset_sse,
        "slow_slip_tau_days": tau_sse_est,
        "noise_scale": noise_scales,
        "post_obs_frac": post_obs_frac,
    }

    disp_scale_mult = np.ones(3, dtype=np.float64)
    if params.get("use_svgp_head", False):
        feat = extract_svgp_features(core_summary)
        delta_logits, delta_scale = _svgp_rbf_predict(feat, params)
        raw_logits = raw_logits + delta_logits
        disp_scale_mult = np.exp(np.clip(delta_scale, -0.5, 0.5))

    log_probs = _log_softmax(raw_logits)
    probs = np.exp(log_probs)
    p0, p1, p2 = float(probs[0]), float(probs[1]), float(probs[2])

    # Exact Bayesian Model Averaging across classes for 3-D tectonic displacement & variance
    d_eq_s = disp_eq * disp_scale_mult
    d_sse_s = disp_sse * disp_scale_mult
    disp_bma = p1 * d_eq_s + p2 * d_sse_s
    var_bma = (
        p0 * (disp_bma ** 2)
        + p1 * (var_eq * (disp_scale_mult ** 2) + (d_eq_s - disp_bma) ** 2)
        + p2 * (var_sse_c * (disp_scale_mult ** 2) + (d_sse_s - disp_bma) ** 2)
    )
    widen = np.asarray(params.get("widen_mm", np.ones(3)), dtype=np.float64)
    sigma_bma = np.sqrt(np.maximum(var_bma, 1e-6)) * widen

    # Propagate horizontal magnitude uncertainty (delta method with floor at small displacement)
    horiz_mm = float(np.hypot(disp_bma[0], disp_bma[1]))
    if horiz_mm > 0.25:
        horiz_sig = float(
            np.sqrt((disp_bma[0] * sigma_bma[0]) ** 2 + (disp_bma[1] * sigma_bma[1]) ** 2) / horiz_mm
        )
    else:
        horiz_sig = float(np.hypot(sigma_bma[0], sigma_bma[1]) / np.sqrt(2.0))

    p_ev = p1 + p2
    onset_day = float((p1 * onset_eq + p2 * onset_sse) / max(p_ev, 1e-6)) if p_ev > 1e-4 else 0.0
    cid = int(np.argmax(probs))

    out: dict[str, Any] = {
        "label": CLASSES[cid],
        "class_id": cid,
        "probs": {"seasonal": p0, "earthquake": p1, "slow_slip": p2},
        "displacement_mm": disp_bma.tolist(),
        "displacement_sigma_mm": sigma_bma.tolist(),
        "horiz_mm": horiz_mm,
        "horiz_sigma_mm": horiz_sig,
        "postseismic_60d_mm": (p1 * post_60d_eq).tolist(),
        "onset_day": onset_day,
        "slow_slip_tau_days": tau_sse_est,
        "log_bf": {"earthquake": log_bf_eq, "slow_slip": log_bf_sse},
        "noise_scale": noise_scales.tolist(),
    }
    if return_internals:
        out["_svgp_feat"] = extract_svgp_features(core_summary)
        out["_disp_eq_mm"] = disp_eq
        out["_disp_sse_mm"] = disp_sse
        out["_base_logits"] = class_lp + inv_temp * np.array([0.0, log_bf_eq, log_bf_sse], dtype=np.float64)

    if return_curves:
        # Exact GP posterior decomposition curves at t_nodes
        phi_step = basis["phi_step"]
        phi_utc = basis["phi_utc"]
        phi_post = basis["phi_post"]
        phi_sse = basis["phi_sse"]

        w_eq_pure_m = w_eq[:n_pure_flat].reshape(n_eq_s, n_eq)
        if use_post:
            w_eq_post_m = w_eq[n_pure_flat:].reshape(n_eq_s, n_eq * n_pt)
        w_sse_m = w_sse.reshape(n_sse_s, n_sse)

        tec_mean = np.zeros((m, 3), dtype=np.float64)
        bg_seas = np.zeros((m, 3), dtype=np.float64)
        bg_total = np.zeros((m, 3), dtype=np.float64)
        bg_std = np.zeros((m, 3), dtype=np.float64)

        for c in range(3):
            # BMA expected tectonic curve at every node
            f_eq_c = phi_step @ np.sum(w_eq_pure_m * mu_eq_pure[c], axis=0)
            if use_utc:
                f_eq_c = f_eq_c + phi_utc @ np.sum(w_eq_pure_m * mu_eq_pure_u[c], axis=0)
            if use_post:
                step_coeff = np.sum(w_eq_post_m * mu_eq_post_s[c], axis=0).reshape(n_eq, n_pt).sum(axis=1)
                post_coeff = np.sum(w_eq_post_m * mu_eq_post_p[c], axis=0)
                f_eq_c = f_eq_c + phi_step @ step_coeff + phi_post @ post_coeff
                if use_utc:
                    utc_coeff = np.sum(w_eq_post_m * mu_eq_post_u[c], axis=0).reshape(n_eq, n_pt).sum(axis=1)
                    f_eq_c = f_eq_c + phi_utc @ utc_coeff
            f_sse_c = phi_sse @ np.sum(w_sse_m * mu_sse[c], axis=0)
            f_tec_c = (p1 * f_eq_c + p2 * f_sse_c) * disp_scale_mult[c]
            tec_mean[:, c] = f_tec_c

            # Condition GP background on residual r_c = y_c - f_tec_c
            L_c, k_mean, k_col_s, dw_s = chol_cache[c]
            r_c = y_nodes[:, c] - f_tec_c
            alpha_r = solve_triangular(L_c.T, solve_triangular(L_c, r_c, lower=True), lower=False)
            bg_seas[:, c] = k_mean @ alpha_r
            bg_total[:, c] = (k_mean + k_col_s) @ alpha_r
            # Exact smooth posterior variance: diag(D - D K^{-1} D)
            L_inv = solve_triangular(L_c, np.eye(m), lower=True)
            k_inv_diag = np.sum(L_inv * L_inv, axis=0)
            post_var = np.maximum(dw_s - (dw_s ** 2) * k_inv_diag, 1e-6)
            bg_std[:, c] = np.sqrt(post_var)

        out["decomposition"] = {
            "t_nodes": t_nodes.tolist(),
            "y_nodes": y_nodes.tolist(),
            "sig_nodes": np.sqrt(var_obs).tolist(),
            "bg_seasonal": bg_seas.tolist(),
            "bg_total": bg_total.tolist(),
            "bg_std": bg_std.tolist(),
            "tectonic_mean": tec_mean.tolist(),
        }

    return out


def save_weights(path: str, params: dict[str, Any], meta: dict[str, Any] | None = None) -> None:
    """Save Physics-Kernel GP parameters and metadata into a compact .npz archive."""
    pack: dict[str, Any] = {}
    config: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, np.ndarray):
            pack[k] = v.astype(np.float64)
        elif isinstance(v, (bool, int, float, str)):
            config[k] = v
        else:
            pack[k] = np.asarray(v, dtype=np.float64)
    pack["config_json"] = np.array(json.dumps(config))
    if meta is not None:
        pack["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **pack)


def load_weights(path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load Physics-Kernel GP parameters and metadata from .npz archive."""
    d = np.load(path, allow_pickle=False)
    params = json.loads(str(d["config_json"]))
    for k in d.files:
        if k in ("config_json", "meta_json"):
            continue
        params[k] = np.asarray(d[k], dtype=np.float64)
    meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
    return params, meta


class GPSQuake:
    """Physics-Kernel Gaussian Process for 3-component daily GNSS time series."""

    def __init__(self, weights_path: str | None = None):
        if weights_path is None:
            weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpsquake_weights.npz")
        if os.path.exists(weights_path):
            self.params, self.meta = load_weights(weights_path)
        else:
            self.params = default_textbook_params()
            self.meta = {"note": "default textbook parameters (no weights file found)"}

    def predict(
        self,
        t_days: np.ndarray,
        y_mm: np.ndarray,
        sig_mm: np.ndarray | None = None,
        return_curves: bool = False,
    ) -> dict[str, Any]:
        """Classify a daily 3-component GNSS window and estimate 3-D tectonic displacement.

        Args:
            t_days: 1-D array of observation times in days relative to query epoch t0 = 0
                (expected span approximately [-365, +60] days; missing days simply omitted).
            y_mm: (N, 3) or (3, N) daily East, North, Up positions in millimetres.
            sig_mm: optional (N, 3) or (3, N) daily formal 1-sigma uncertainties in mm.
                Defaults to [0.9, 1.0, 3.2] mm if omitted.
            return_curves: if True, include exact GP posterior background & tectonic curves.
        """
        t = np.asarray(t_days, dtype=np.float64)
        y = np.asarray(y_mm, dtype=np.float64)
        if y.ndim == 2 and y.shape[0] == 3 and y.shape[1] == len(t) and len(t) != 3:
            y = y.T
        if sig_mm is None:
            sig = np.broadcast_to(np.array([0.9, 1.0, 3.2], dtype=np.float64), y.shape).copy()
        else:
            sig = np.asarray(sig_mm, dtype=np.float64)
            if sig.ndim == 2 and sig.shape[0] == 3 and sig.shape[1] == len(t) and len(t) != 3:
                sig = sig.T
        # Drop any NaN rows cleanly
        finite = np.isfinite(t) & np.all(np.isfinite(y), axis=1) & np.all(np.isfinite(sig), axis=1)
        return predict_single(t[finite], y[finite], sig[finite], self.params, return_curves=return_curves)
