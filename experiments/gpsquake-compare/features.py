"""Feature extractors and input builders for experiments/gpsquake-compare/.

Three strictly separated feature representations (zero real-label leakage):
1. Physics-GP internals (21 tabular features = 18 SVGP sufficient stats + 3 base log-BF logits)
   extracted from locked GPSQuake's exact Physics-Kernel GP backbone.
2. GP-free classical geodetic features (38 tabular features) using ONLY fast weighted least-squares
   trajectory fits (Bevis & Brown 2014, accelerated via exact Frisch-Waugh-Lovell QR projection),
   multi-horizon robust median offsets, rise-time sharpness ratios, and pre-event noise statistics
   — zero GP Cholesky factorizations or Woodbury covariance models.
3. End-to-end raw daily sequence tensors (13 channels x 426 days + 4 scalar context features)
   for the 1-D Dilated Multi-Scale ResNet CNN — zero GP and zero WLS trajectory fitting.
"""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

import cmp_paths as P

if str(P.GPSQUAKE_DIR) not in sys.path:
    sys.path.insert(0, str(P.GPSQUAKE_DIR))

from gpsquake import (  # noqa: E402
    EQ_POST_TAUS,
    EQ_TIMES,
    SSE_TAUS,
    SSE_TIMES,
    T_HI,
    T_LEN,
    T_LO,
    TWO_PI,
    YEAR_DAYS,
    guard_isolated_spikes,
    predict_single,
)

T_GRID = np.arange(T_LO, T_HI + 1, dtype=np.float64)

GP_STAT_NAMES: tuple[str, ...] = (
    "asinh_log_bf_eq",
    "asinh_log_bf_sse",
    "asinh_lbf_eq_minus_sse",
    "asinh_lbf_post_minus_step",
    "log1p_h_eq_mm",
    "log1p_h_sse_mm",
    "log1p_snr_eq",
    "log1p_snr_sse",
    "vh_ratio_eq",
    "vh_ratio_sse",
    "post60_ratio_eq",
    "onset_eq_day_scaled",
    "onset_sse_day_scaled",
    "log_sse_tau",
    "log_noise_scale_E",
    "log_noise_scale_N",
    "log_noise_scale_U",
    "post_obs_frac",
    "base_logit_seas",
    "base_logit_eq",
    "base_logit_sse",
)

CLASSICAL_FEAT_NAMES: tuple[str, ...] = (
    # Pre-event noise & colored-noise characterization (11)
    "pre_mad_E",
    "pre_mad_N",
    "pre_mad_U",
    "pre_white_E",
    "pre_white_N",
    "pre_white_U",
    "color_white_ratio_E",
    "color_white_ratio_N",
    "color_white_ratio_U",
    "pre_block30_std_H",
    "pre_block30_std_U",
    # Multi-horizon detrended median offsets & sharpness (13)
    "log1p_med_h_early",
    "log1p_med_h_mid",
    "log1p_med_h_late",
    "log1p_med_u_late",
    "med_vh_ratio",
    "log1p_med_snr_late",
    "log1p_med_snr_early",
    "sharp_early_late",
    "sharp_mid_late",
    "day0_frac_proj",
    "post_growth_ratio",
    "max_3d_jump_near0_ratio",
    "max_3d_jump_pre_ratio",
    # Fast Bevis & Brown (2014) WLS trajectory model statistics (12)
    "wls_asinh_dbic_eq",
    "wls_asinh_dbic_sse",
    "wls_asinh_dbic_eq_minus_sse",
    "wls_asinh_dbic_post_gain",
    "wls_log1p_h_eq",
    "wls_log1p_h_sse",
    "wls_log1p_snr_eq",
    "wls_log1p_snr_sse",
    "wls_vh_eq",
    "wls_eq_t_scaled",
    "wls_sse_t_scaled",
    "wls_log_sse_tau",
    # Observation geometry / missingness (2)
    "post_obs_frac",
    "gap_frac_near0",
)

assert len(GP_STAT_NAMES) == 21
assert len(CLASSICAL_FEAT_NAMES) == 38

# Physical feature groups for TreeSHAP roll-ups
CLASSICAL_SHAP_GROUPS: dict[str, list[int]] = {
    "WLS evidence (step vs ramp BIC)": [24, 25, 26, 27],
    "WLS amplitude & SNR": [28, 29, 30, 31, 32],
    "WLS timing & ramp duration": [33, 34, 35],
    "Multi-horizon median & SNR": [11, 12, 13, 14, 15, 16, 17],
    "Step-vs-ramp sharpness & jumps": [18, 19, 20, 21, 22, 23],
    "Pre-event white/colored noise": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Post-event completeness & gaps": [36, 37],
}

GP_SHAP_GROUPS: dict[str, list[int]] = {
    "GP Bayes factors & base logits": [0, 1, 2, 3, 18, 19, 20],
    "GP displacement amplitude & SNR": [4, 5, 6, 7, 8, 9],
    "Postseismic relaxation ratio": [10],
    "Onset timing & SSE duration": [11, 12, 13],
    "Pre-event EB noise scales": [14, 15, 16],
    "Post-event observation fraction": [17],
}


def _fast_wls_trajectory(t: np.ndarray, y: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    """Exact Bevis & Brown (2014) WLS scan via Frisch-Waugh-Lovell thin-QR projection.

    Matches `baselines.predict_bevis_brown_wls` mathematically while running ~40x faster.
    """
    n = len(t)
    u = t / YEAR_DAYS
    H = np.column_stack([
        np.ones(n),
        u,
        np.cos(TWO_PI * u),
        np.sin(TWO_PI * u),
        np.cos(2.0 * TWO_PI * u),
        np.sin(2.0 * TWO_PI * u),
    ])

    eq_scan_times = EQ_TIMES[:13]  # centered half-day grid [-3..+3]
    n_eq = len(eq_scan_times)
    n_pt = len(EQ_POST_TAUS)
    n_sse = len(SSE_TIMES) * len(SSE_TAUS)

    phi_step = np.empty((n, n_eq), dtype=np.float64)
    phi_post = np.empty((n, n_eq * n_pt), dtype=np.float64)
    for j, tev in enumerate(eq_scan_times):
        dt = t - tev
        phi_step[:, j] = np.where(dt > 0.25, 1.0, np.where(dt < -0.25, 0.0, 0.5))
        pos = dt > 0.25
        for k, tp in enumerate(EQ_POST_TAUS):
            col = np.zeros(n, dtype=np.float64)
            col[pos] = np.log1p(dt[pos] / tp) / np.log1p(60.0 / tp)
            phi_post[:, j * n_pt + k] = col

    phi_sse = np.empty((n, n_sse), dtype=np.float64)
    sse_t_arr = np.empty(n_sse, dtype=np.float64)
    sse_tau_arr = np.empty(n_sse, dtype=np.float64)
    idx = 0
    for tev in SSE_TIMES:
        for tau in SSE_TAUS:
            phi_sse[:, idx] = 0.5 * (1.0 + np.tanh((t - tev) / tau))
            sse_t_arr[idx] = tev
            sse_tau_arr[idx] = tau
            idx += 1

    phi_all = np.concatenate([phi_step, phi_post, phi_sse], axis=1)
    log_n = float(np.log(max(n, 2)))

    bic0 = 0.0
    bic_eq_step = np.zeros(n_eq, dtype=np.float64)
    bic_eq_post = np.zeros(n_eq * n_pt, dtype=np.float64)
    bic_sse = np.zeros(n_sse, dtype=np.float64)

    d_eq_step = np.zeros((3, n_eq), dtype=np.float64)
    se_eq_step = np.ones((3, n_eq), dtype=np.float64)
    d_eq_post = np.zeros((3, n_eq * n_pt), dtype=np.float64)
    se_eq_post = np.ones((3, n_eq * n_pt), dtype=np.float64)
    d_sse = np.zeros((3, n_sse), dtype=np.float64)
    se_sse = np.ones((3, n_sse), dtype=np.float64)

    step_rep = np.repeat(np.arange(n_eq), n_pt)
    dof1 = max(n - 7, 1)
    dof2 = max(n - 8, 1)

    for c in range(3):
        sw = 1.0 / s[:, c]
        Hw = H * sw[:, None]
        yw = y[:, c] * sw
        # Thin QR of Hw
        Q, _ = np.linalg.qr(Hw, mode="reduced")
        y_perp = yw - Q @ (Q.T @ yw)
        rss0_c = max(float(np.dot(y_perp, y_perp)), 1e-12)
        bic0 += n * np.log(rss0_c / n) + 6.0 * log_n

        Pw = phi_all * sw[:, None]
        P_perp = Pw - Q @ (Q.T @ Pw)
        P_step = P_perp[:, :n_eq]
        P_post = P_perp[:, n_eq : n_eq + n_eq * n_pt]
        P_sse = P_perp[:, n_eq + n_eq * n_pt :]

        # Rank-1 pure earthquake step
        a00 = np.sum(P_step * P_step, axis=0) + 1e-8
        q0 = P_step.T @ y_perp
        b1 = q0 / a00
        rss1 = np.maximum(rss0_c - b1 * q0, 1e-12)
        bic_eq_step += n * np.log(rss1 / n) + 7.0 * log_n
        d_eq_step[c] = b1
        se_eq_step[c] = np.sqrt(np.maximum((rss1 / dof1) / a00, 1e-8))

        # Rank-2 step + postseismic log
        a00_r = a00[step_rep]
        q0_r = q0[step_rep]
        a11 = np.sum(P_post * P_post, axis=0) + 1e-8
        q1 = P_post.T @ y_perp
        a01 = np.sum(P_step[:, step_rep] * P_post, axis=0)
        det = np.maximum(a00_r * a11 - a01 * a01, 1e-10)
        inv00 = a11 / det
        inv01 = -a01 / det
        inv11 = a00_r / det
        b2_0 = inv00 * q0_r + inv01 * q1
        b2_1 = inv01 * q0_r + inv11 * q1
        rss2 = np.maximum(rss0_c - (b2_0 * q0_r + b2_1 * q1), 1e-12)
        bic_eq_post += n * np.log(rss2 / n) + 8.0 * log_n
        d_eq_post[c] = b2_0
        se_eq_post[c] = np.sqrt(np.maximum((rss2 / dof2) * inv00, 1e-8))

        # Rank-1 slow-slip tanh ramp
        as0 = np.sum(P_sse * P_sse, axis=0) + 1e-8
        qs0 = P_sse.T @ y_perp
        bs = qs0 / as0
        rsss = np.maximum(rss0_c - bs * qs0, 1e-12)
        bic_sse += n * np.log(rsss / n) + 7.0 * log_n
        d_sse[c] = bs
        se_sse[c] = np.sqrt(np.maximum((rsss / dof1) / as0, 1e-8))

    bic_sse += log_n  # +1 shared nonlinear tau penalty, matching baselines.py

    j_step = int(np.argmin(bic_eq_step))
    j_post = int(np.argmin(bic_eq_post))
    best_step_bic = float(bic_eq_step[j_step])
    best_post_bic = float(bic_eq_post[j_post])
    if best_post_bic < best_step_bic:
        best_eq_bic = best_post_bic
        best_eq_disp = d_eq_post[:, j_post]
        best_eq_se = se_eq_post[:, j_post]
        best_eq_t = float(eq_scan_times[step_rep[j_post]])
    else:
        best_eq_bic = best_step_bic
        best_eq_disp = d_eq_step[:, j_step]
        best_eq_se = se_eq_step[:, j_step]
        best_eq_t = float(eq_scan_times[j_step])

    j_sse = int(np.argmin(bic_sse))
    best_sse_bic = float(bic_sse[j_sse])
    best_sse_disp = d_sse[:, j_sse]
    best_sse_se = se_sse[:, j_sse]
    best_sse_t = float(sse_t_arr[j_sse])
    best_sse_tau = float(sse_tau_arr[j_sse])

    return {
        "bic0": float(bic0),
        "best_eq_bic": best_eq_bic,
        "best_step_bic": best_step_bic,
        "best_post_bic": best_post_bic,
        "best_sse_bic": best_sse_bic,
        "disp_eq": best_eq_disp,
        "se_eq": best_eq_se,
        "eq_t": best_eq_t,
        "disp_sse": best_sse_disp,
        "se_sse": best_sse_se,
        "sse_t": best_sse_t,
        "sse_tau": best_sse_tau,
    }


def _list_median(vals: list[float]) -> float:
    s = sorted(vals)
    m = len(s)
    h = m >> 1
    return s[h] if (m & 1) else 0.5 * (s[h - 1] + s[h])


def _fast_guard_isolated_spikes(
    t: np.ndarray, y: np.ndarray, sig: np.ndarray, kappa: float = 5.5
) -> np.ndarray:
    """Bit-identical fast version of gpsquake.guard_isolated_spikes using sorted slices."""
    sig_eff = sig.astype(np.float64, copy=True)
    n = len(t)
    if n < 7:
        return sig_eff

    l_lo = np.searchsorted(t, t - 14.0, side="left").tolist()
    l_hi = np.searchsorted(t, t - 3.0, side="right").tolist()
    r_lo = np.searchsorted(t, t + 3.0, side="left").tolist()
    r_hi = np.searchsorted(t, t + 14.0, side="right").tolist()
    t_list = t.tolist()
    dt = np.diff(t)
    gap_ok = dt <= 3.0

    for c in range(3):
        yc = y[:, c]
        yc_list = yc.tolist()
        sc_list = sig_eff[:, c].tolist()
        diffs = np.abs(np.diff(yc))
        mad_d = float(np.median(diffs[gap_ok])) * 1.4826 / np.sqrt(2.0) if np.any(gap_ok) else 1.5
        floor_c = max(mad_d, 0.6 if c < 2 else 2.0)

        # Pass 1: crisp 1-day spikes
        for i in range(1, n - 1):
            if (t_list[i] - t_list[i - 1]) <= 5.0 and (t_list[i + 1] - t_list[i]) <= 5.0:
                yi = yc_list[i]
                d_prev = abs(yi - yc_list[i - 1])
                d_next = abs(yi - yc_list[i + 1])
                d_span = abs(yc_list[i + 1] - yc_list[i - 1])
                thr = kappa * (sc_list[i] if sc_list[i] > floor_c else floor_c)
                mn = d_prev if d_prev < d_next else d_next
                if mn > thr and d_span < 0.45 * mn:
                    exc = 0.5 * (d_prev + d_next)
                    v = 4.0 * exc
                    if v > sc_list[i]:
                        sc_list[i] = v

        # Pass 2: 2-to-5-day isolated blunders
        thr_floor = 12.0 if c < 2 else 30.0
        for i in range(n):
            a0, a1 = l_lo[i], l_hi[i]
            b0, b1 = r_lo[i], r_hi[i]
            if (a1 - a0) >= 3 and (b1 - b0) >= 3:
                ml = _list_median(yc_list[a0:a1])
                mr = _list_median(yc_list[b0:b1])
                yi = yc_list[i]
                d_l = abs(yi - ml)
                d_r = abs(yi - mr)
                d_span = abs(mr - ml)
                thr = kappa * (sc_list[i] if sc_list[i] > floor_c else floor_c)
                if thr < thr_floor:
                    thr = thr_floor
                mn = d_l if d_l < d_r else d_r
                if mn > thr and d_span < 0.35 * mn:
                    exc = 0.5 * (d_l + d_r)
                    v = 4.0 * exc
                    if v > sc_list[i]:
                        sc_list[i] = v
            elif i < 5 or i >= n - 5:
                ti = t_list[i]
                near = [yc_list[k] for k in range(n) if 3.0 <= abs(t_list[k] - ti) <= 15.0]
                if len(near) >= 4:
                    exc = abs(yc_list[i] - _list_median(near))
                    if exc > max(20.0 * floor_c, 80.0):
                        v = 4.0 * exc
                        if v > sc_list[i]:
                            sc_list[i] = v
        sig_eff[:, c] = sc_list
    return sig_eff


def extract_classical_single(t_days: np.ndarray, y_mm: np.ndarray, sig_mm: np.ndarray) -> dict[str, Any]:
    """Extract 38 GP-free classical geodetic features + WLS physical anchor estimates."""
    t = np.asarray(t_days, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    s = np.clip(np.asarray(sig_mm, dtype=np.float64), 0.25, 50.0)
    order = np.argsort(t)
    t, y, s = t[order], y[order], s[order]

    # Translation-invariant pre-event centering (same as GP)
    pre_c = t <= -15.0
    med0 = np.median(y[pre_c], axis=0) if int(np.sum(pre_c)) >= 10 else np.median(y, axis=0)
    y = y - med0

    # Apply the exact same 1-5d isolated spike guard (so feature comparison is fair, not a spike-cleaning test)
    s_eff = _fast_guard_isolated_spikes(t, y, s, kappa=5.5)

    # 1. Pre-event harmonic WLS detrending on t <= -20 d
    u = t / YEAR_DAYS
    H = np.column_stack([
        np.ones(len(t)),
        u,
        np.cos(TWO_PI * u),
        np.sin(TWO_PI * u),
        np.cos(2.0 * TWO_PI * u),
        np.sin(2.0 * TWO_PI * u),
    ])
    pre = t <= -20.0
    if int(np.sum(pre)) < 12:
        pre = t <= -5.0

    res = np.zeros_like(y)
    pre_mad = np.zeros(3, dtype=np.float64)
    pre_white = np.zeros(3, dtype=np.float64)
    for c in range(3):
        sw_p = 1.0 / s_eff[pre, c]
        Hp = H[pre] * sw_p[:, None]
        yp = y[pre, c] * sw_p
        HtH = Hp.T @ Hp + 1e-6 * np.eye(6)
        beta = np.linalg.solve(HtH, Hp.T @ yp)
        rc = y[:, c] - H @ beta
        res[:, c] = rc

        rp = rc[pre]
        tp = t[pre]
        pre_mad[c] = max(float(np.median(np.abs(rp - np.median(rp))) * 1.4826), 0.25)
        dt_p = np.diff(tp)
        ok_d = dt_p <= 3.0
        if np.any(ok_d):
            pre_white[c] = max(float(np.median(np.abs(np.diff(rp)[ok_d])) * 1.4826 / np.sqrt(2.0)), 0.20)
        else:
            pre_white[c] = pre_mad[c]

    cw_ratio = pre_mad / np.maximum(pre_white, 0.20)

    # Pre-event 30-day block wander (measures slow random walk / non-stationary hydrology)
    block_meds = []
    for b_lo in range(-360, -30, 30):
        bm = (t >= b_lo) & (t < b_lo + 30)
        if int(np.sum(bm)) >= 5:
            block_meds.append(np.median(res[bm], axis=0))
    if len(block_meds) >= 3:
        bm_arr = np.asarray(block_meds, dtype=np.float64)
        b_std_h = float(np.hypot(np.std(bm_arr[:, 0]), np.std(bm_arr[:, 1])))
        b_std_u = float(np.std(bm_arr[:, 2]))
    else:
        b_std_h = float(np.hypot(pre_mad[0], pre_mad[1]))
        b_std_u = float(pre_mad[2])

    # 2. Multi-horizon robust detrended offsets & temporal sharpness
    m_pre_near = (t >= -35.0) & (t <= -5.0)
    m_early = (t >= 1.0) & (t <= 5.0)
    m_mid = (t >= 6.0) & (t <= 20.0)
    m_late = (t >= 21.0) & (t <= 60.0)
    m_post_any = t >= 1.0

    lvl_pre = np.median(res[m_pre_near], axis=0) if np.sum(m_pre_near) >= 3 else np.median(res[pre], axis=0)
    lvl_late = np.median(res[m_late], axis=0) if np.sum(m_late) >= 3 else (np.median(res[m_post_any], axis=0) if np.any(m_post_any) else lvl_pre)
    lvl_mid = np.median(res[m_mid], axis=0) if np.sum(m_mid) >= 3 else lvl_late
    lvl_early = np.median(res[m_early], axis=0) if np.sum(m_early) >= 1 else lvl_mid

    d_early = lvl_early - lvl_pre
    d_mid = lvl_mid - lvl_pre
    d_late = lvl_late - lvl_pre

    h_early = float(np.hypot(d_early[0], d_early[1]))
    h_mid = float(np.hypot(d_mid[0], d_mid[1]))
    h_late = float(np.hypot(d_late[0], d_late[1]))
    u_late = abs(float(d_late[2]))
    vh_med = u_late / (h_late + 1.0)

    h_noise = max(float(np.hypot(pre_mad[0], pre_mad[1])), 0.5)
    snr_late = h_late / (h_noise / np.sqrt(5.0))
    snr_early = h_early / (h_noise / np.sqrt(2.0))

    denom_h2 = h_late * h_late + 1.0
    sharp_el = float(np.clip(np.dot(d_early[:2], d_late[:2]) / denom_h2, -1.5, 2.5))
    sharp_ml = float(np.clip(np.dot(d_mid[:2], d_late[:2]) / denom_h2, -1.5, 2.5))

    # Day-0 partial step projection
    m_d0 = np.abs(t) <= 0.5
    if np.any(m_d0):
        d0_vec = np.median(res[m_d0], axis=0) - lvl_pre
        day0_frac = float(np.clip(np.dot(d0_vec[:2], d_late[:2]) / denom_h2, -1.0, 2.0))
    else:
        day0_frac = 0.5

    post_growth = float(np.hypot(d_late[0] - d_early[0], d_late[1] - d_early[1]) / (h_late + 1.0))

    # Max 3-day local step inside [-5, +5] vs pre-event [-60, -10]
    def _max_3d_jump(t_lo: float, t_hi: float) -> float:
        best = 0.0
        for tc in range(int(t_lo), int(t_hi) + 1):
            a = (t >= tc - 4) & (t < tc)
            b = (t > tc) & (t <= tc + 4)
            if np.sum(a) >= 2 and np.sum(b) >= 2:
                dv = np.median(res[b, :2], axis=0) - np.median(res[a, :2], axis=0)
                best = max(best, float(np.hypot(dv[0], dv[1])))
        return best

    j_near0 = _max_3d_jump(-5, 5) / (h_late + 1.0)
    j_pre = _max_3d_jump(-60, -12) / (h_late + 1.0)

    # 3. Fast exact Bevis & Brown (2014) WLS trajectory model features (using spike-guarded s_eff)
    wls = _fast_wls_trajectory(t, y, s_eff)
    dbic_eq = wls["bic0"] - wls["best_eq_bic"]
    dbic_sse = wls["bic0"] - wls["best_sse_bic"]
    dbic_eq_sse = wls["best_sse_bic"] - wls["best_eq_bic"]
    dbic_post = wls["best_step_bic"] - wls["best_post_bic"]

    wh_eq = float(np.hypot(wls["disp_eq"][0], wls["disp_eq"][1]))
    wh_sse = float(np.hypot(wls["disp_sse"][0], wls["disp_sse"][1]))
    wse_eq = max(float(np.hypot(wls["se_eq"][0], wls["se_eq"][1])), 1e-3)
    wse_sse = max(float(np.hypot(wls["se_sse"][0], wls["se_sse"][1])), 1e-3)
    wvh_eq = abs(float(wls["disp_eq"][2])) / (wh_eq + 1.0)

    # 4. Observation geometry
    post_obs_frac = float(np.sum(t >= 0.0)) / 61.0
    gap_near0 = 1.0 - float(np.sum((t >= -3.0) & (t <= 5.0))) / 9.0

    feat = np.array([
        np.log(pre_mad[0]),
        np.log(pre_mad[1]),
        np.log(pre_mad[2]),
        np.log(pre_white[0]),
        np.log(pre_white[1]),
        np.log(pre_white[2]),
        np.log(cw_ratio[0]),
        np.log(cw_ratio[1]),
        np.log(cw_ratio[2]),
        np.log1p(b_std_h),
        np.log1p(b_std_u),
        np.log1p(h_early),
        np.log1p(h_mid),
        np.log1p(h_late),
        np.log1p(u_late),
        vh_med,
        np.log1p(snr_late),
        np.log1p(snr_early),
        sharp_el,
        sharp_ml,
        day0_frac,
        min(post_growth, 5.0),
        min(j_near0, 5.0),
        min(j_pre, 5.0),
        np.arcsinh(dbic_eq / 10.0),
        np.arcsinh(dbic_sse / 10.0),
        np.arcsinh(dbic_eq_sse / 10.0),
        np.arcsinh(dbic_post / 5.0),
        np.log1p(wh_eq),
        np.log1p(wh_sse),
        np.log1p(wh_eq / wse_eq),
        np.log1p(wh_sse / wse_sse),
        min(wvh_eq, 5.0),
        float(wls["eq_t"]) / 10.0,
        float(wls["sse_t"]) / 15.0,
        np.log(max(float(wls["sse_tau"]), 1.0) / 10.0),
        post_obs_frac,
        gap_near0,
    ], dtype=np.float64)

    return {
        "feat": feat,
        "wls_disp_eq": wls["disp_eq"].astype(np.float64),
        "wls_se_eq": wls["se_eq"].astype(np.float64),
        "wls_disp_sse": wls["disp_sse"].astype(np.float64),
        "wls_se_sse": wls["se_sse"].astype(np.float64),
    }


def extract_classical_bank(t_grid: np.ndarray, y: np.ndarray, sig: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    n = len(y)
    X = np.zeros((n, len(CLASSICAL_FEAT_NAMES)), dtype=np.float64)
    d_eq = np.zeros((n, 3), dtype=np.float64)
    se_eq = np.zeros((n, 3), dtype=np.float64)
    d_sse = np.zeros((n, 3), dtype=np.float64)
    se_sse = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        mk = mask[i]
        r = extract_classical_single(t_grid[mk], y[i, mk], sig[i, mk])
        X[i] = r["feat"]
        d_eq[i] = r["wls_disp_eq"]
        se_eq[i] = r["wls_se_eq"]
        d_sse[i] = r["wls_disp_sse"]
        se_sse[i] = r["wls_se_sse"]
    return {
        "X_classical": X,
        "wls_disp_eq": d_eq,
        "wls_se_eq": se_eq,
        "wls_disp_sse": d_sse,
        "wls_se_sse": se_sse,
    }


def extract_gp_bank(
    t_grid: np.ndarray,
    y: np.ndarray,
    sig: np.ndarray,
    mask: np.ndarray,
    params_v1: dict[str, Any],
    need_pure_sig: bool = True,
) -> dict[str, np.ndarray]:
    """Run locked Physics-Kernel GP once per station and collect all internal stats + v1/pure outputs."""
    n = len(y)
    p_v1 = dict(params_v1)
    p_pure = dict(params_v1)
    p_pure["use_svgp_head"] = False
    p_pure["widen_mm"] = np.ones(3, dtype=np.float64)

    X_gp = np.zeros((n, len(GP_STAT_NAMES)), dtype=np.float64)
    base_logits = np.zeros((n, 3), dtype=np.float64)
    v1_probs = np.zeros((n, 3), dtype=np.float64)
    v1_disp = np.zeros((n, 3), dtype=np.float64)
    v1_sig = np.zeros((n, 3), dtype=np.float64)
    v1_sig_raw = np.zeros((n, 3), dtype=np.float64)
    pure_probs = np.zeros((n, 3), dtype=np.float64)
    pure_disp = np.zeros((n, 3), dtype=np.float64)
    pure_sig_raw = np.zeros((n, 3), dtype=np.float64)
    disp_eq = np.zeros((n, 3), dtype=np.float64)
    disp_sse = np.zeros((n, 3), dtype=np.float64)
    sig_eq = np.zeros((n, 3), dtype=np.float64)
    sig_sse = np.zeros((n, 3), dtype=np.float64)
    noise_scale = np.zeros((n, 3), dtype=np.float64)

    widen_v1 = np.asarray(p_v1.get("widen_mm", np.ones(3)), dtype=np.float64)

    for i in range(n):
        mk = mask[i]
        tv, yv, sv = t_grid[mk], y[i, mk], sig[i, mk]
        r_v1 = predict_single(tv, yv, sv, p_v1, return_curves=False, return_internals=True)
        bl = np.asarray(r_v1["_base_logits"], dtype=np.float64)
        feat18 = np.asarray(r_v1["_svgp_feat"], dtype=np.float64)
        X_gp[i, :18] = feat18
        X_gp[i, 18:] = bl
        base_logits[i] = bl

        v1_probs[i] = [r_v1["probs"]["seasonal"], r_v1["probs"]["earthquake"], r_v1["probs"]["slow_slip"]]
        v1_disp[i] = r_v1["displacement_mm"]
        v1_sig[i] = r_v1["displacement_sigma_mm"]
        v1_sig_raw[i] = v1_sig[i] / np.maximum(widen_v1, 1e-6)
        disp_eq[i] = r_v1["_disp_eq_mm"]
        disp_sse[i] = r_v1["_disp_sse_mm"]
        noise_scale[i] = r_v1["noise_scale"]

        if need_pure_sig:
            r_pu = predict_single(tv, yv, sv, p_pure, return_curves=False, return_internals=False)
            pure_probs[i] = [r_pu["probs"]["seasonal"], r_pu["probs"]["earthquake"], r_pu["probs"]["slow_slip"]]
            pure_disp[i] = r_pu["displacement_mm"]
            pure_sig_raw[i] = r_pu["displacement_sigma_mm"]
        else:
            z = bl - np.max(bl)
            ep = np.exp(z)
            pp = ep / np.sum(ep)
            pure_probs[i] = pp
            pure_disp[i] = pp[1] * disp_eq[i] + pp[2] * disp_sse[i]
            pure_sig_raw[i] = v1_sig_raw[i]

        sig_eq[i] = np.maximum(v1_sig_raw[i], 0.15)
        sig_sse[i] = np.maximum(pure_sig_raw[i], 0.15)

    return {
        "X_gp": X_gp,
        "base_logits": base_logits,
        "v1_probs": v1_probs,
        "v1_disp": v1_disp,
        "v1_sig": v1_sig,
        "v1_sig_raw": v1_sig_raw,
        "pure_probs": pure_probs,
        "pure_disp": pure_disp,
        "pure_sig_raw": pure_sig_raw,
        "disp_eq": disp_eq,
        "disp_sse": disp_sse,
        "sig_eq": sig_eq,
        "sig_sse": sig_sse,
        "noise_scale": noise_scale,
    }


def build_cnn_inputs(t_grid: np.ndarray, y: np.ndarray, sig: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 13-channel x 426-day sequence tensors + 4 scalar context features + per-station scale S.

    Zero GP and zero WLS trajectory fitting.
    Scale S = max(hypot(med_post_H - med_pre_H), 5.0) is computed strictly from input medians
    (100% immune to 1-5d spikes, scale-equivariant across 3 mm to 1,673 mm ruptures).
    """
    n = len(y)
    u = t_grid / YEAR_DAYS
    ch_t = (t_grid / YEAR_DAYS).astype(np.float32)
    ch_cos = np.cos(TWO_PI * u).astype(np.float32)
    ch_sin = np.sin(TWO_PI * u).astype(np.float32)

    X_seq = np.zeros((n, 13, T_LEN), dtype=np.float32)
    X_ctx = np.zeros((n, 4), dtype=np.float32)
    scales = np.zeros(n, dtype=np.float32)

    pre_slot = t_grid <= -15.0
    post_slot = t_grid >= 5.0
    near0_slot = (t_grid >= -3.0) & (t_grid <= 5.0)

    for i in range(n):
        mk = mask[i]
        yi = y[i].astype(np.float64, copy=True)
        si = np.clip(sig[i].astype(np.float64, copy=True), 0.25, 50.0)

        # Translation-invariant pre-event median subtraction
        pm = mk & pre_slot
        qm = mk & post_slot
        med_pre = np.median(yi[pm], axis=0) if np.sum(pm) >= 5 else np.median(yi[mk], axis=0)
        yi[mk] -= med_pre
        yi[~mk] = 0.0

        # Robust scale S strictly from input pre/post medians (immune to 1-5d spikes)
        med_post = np.median(yi[qm], axis=0) if np.sum(qm) >= 3 else np.zeros(3)
        jump_h = float(np.hypot(med_post[0], med_post[1]))
        S = max(jump_h, 5.0)
        scales[i] = S

        mk_f = mk.astype(np.float32)
        # Ch 0..2: arcsinh(y / 5 mm) preserves absolute scale across 3 orders of magnitude without spike blowup
        X_seq[i, 0:3, :] = (np.arcsinh(yi / 5.0).T * mk_f[None, :]).astype(np.float32)
        # Ch 3..5: scale-normalized y / S (exact scale-equivariant waveform shape!)
        X_seq[i, 3:6, :] = (np.clip(yi / S, -6.0, 6.0).T * mk_f[None, :]).astype(np.float32)
        # Ch 6..8: log formal daily uncertainty
        X_seq[i, 6:9, :] = (np.log(si).T * mk_f[None, :]).astype(np.float32)
        # Ch 9..12: observation mask + calendar/time coordinate channels
        X_seq[i, 9, :] = mk_f
        X_seq[i, 10, :] = ch_t
        X_seq[i, 11, :] = ch_cos
        X_seq[i, 12, :] = ch_sin

        X_ctx[i, 0] = float(np.log(S / 5.0))
        X_ctx[i, 1] = float(np.sum(pm)) / float(np.sum(pre_slot))
        X_ctx[i, 2] = float(np.sum(qm)) / float(np.sum(post_slot))
        X_ctx[i, 3] = float(np.sum(mk & near0_slot)) / float(np.sum(near0_slot))

    return X_seq, X_ctx, scales
