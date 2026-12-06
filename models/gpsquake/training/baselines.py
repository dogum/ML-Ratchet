"""Classical geodetic baselines and dumb baselines for GPSQuake.

1. bevis_brown_wls (Classical 1 — standard textbook geodesy):
   Bevis & Brown (2014, J. Geodesy 88:283-311) weighted least-squares trajectory model:
   y(t) = c0 + v*t + a1*cos(w*t) + b1*sin(w*t) + a2*cos(2*w*t) + b2*sin(2*w*t) + tectonic(t)
   weighted by formal 1/sigma_obs^2, comparing null (seasonal), coseismic step (+ optional
   Marone logarithmic postseismic relaxation) across candidate dates, and slow-slip tanh ramp
   across candidate dates & durations via 3-component BIC (using component-wise empirical
   residual variance so it is scale-invariant like real geodetic software).
2. pre_post_median (Classical 2 — robust detrended pre/post median step):
   Fits [1, t, cos, sin] on pre-event [-365, -20], extrapolates to [+5, +60], measures robust
   median residual offset and 5-day vs 30-day rise-time sharpness ratio.
3. dumb_zero / dumb_uniform:
   Zero displacement [0, 0, 0] mm and constant majority/uniform class probabilities.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

from gpsquake import CLASSES, EQ_POST_TAUS, EQ_TIMES, SSE_TAUS, SSE_TIMES, TWO_PI, YEAR_DAYS


def _wls_rss_and_beta(X: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Weighted least squares with tiny ridge guard; returns (beta, weighted_rss, cov_diag)."""
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    XtX = Xw.T @ Xw
    XtX[np.diag_indices(XtX.shape[0])] += 1e-8
    Xty = Xw.T @ yw
    beta = np.linalg.solve(XtX, Xty)
    res = yw - Xw @ beta
    rss = float(np.dot(res, res))
    dof = max(len(y) - X.shape[1], 1)
    s2 = rss / dof
    cov_inv = np.linalg.inv(XtX)
    se = np.sqrt(np.maximum(np.diag(cov_inv) * s2, 1e-8))
    return beta, rss, se


def predict_bevis_brown_wls(t_days: np.ndarray, y_mm: np.ndarray, sig_mm: np.ndarray) -> dict:
    """Bevis & Brown (2014) WLS trajectory model with BIC model selection."""
    t = np.asarray(t_days, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    s = np.clip(np.asarray(sig_mm, dtype=np.float64), 0.25, 50.0)
    n = len(t)
    u = t / YEAR_DAYS

    # 6-column textbook trajectory design matrix: [1, u, cos(2pi u), sin(2pi u), cos(4pi u), sin(4pi u)]
    H = np.column_stack([
        np.ones(n),
        u,
        np.cos(TWO_PI * u),
        np.sin(TWO_PI * u),
        np.cos(2.0 * TWO_PI * u),
        np.sin(2.0 * TWO_PI * u),
    ])
    w_all = 1.0 / (s ** 2)

    # Null model (seasonal only): k = 6 params per component
    rss0 = np.zeros(3)
    for c in range(3):
        _, rss0[c], _ = _wls_rss_and_beta(H, y[:, c], w_all[:, c])
    bic0 = float(np.sum(n * np.log(np.maximum(rss0 / n, 1e-12)) + 6 * np.log(n)))

    # Earthquake scan: center times [-3..+3] (step-only k=7, step+post k=8)
    best_eq_bic = np.inf
    best_eq_disp = np.zeros(3)
    best_eq_se = np.ones(3)
    best_eq_t = 0.0
    eq_scan_times = EQ_TIMES[:13]  # centered half-day grid [-3..+3]
    for tev in eq_scan_times:
        dt = t - tev
        step = np.where(dt > 0.25, 1.0, np.where(dt < -0.25, 0.0, 0.5))
        # Pure step
        X1 = np.column_stack([H, step])
        rss = np.zeros(3)
        d_est = np.zeros(3)
        d_se = np.zeros(3)
        for c in range(3):
            b, rss[c], se = _wls_rss_and_beta(X1, y[:, c], w_all[:, c])
            d_est[c] = b[-1]
            d_se[c] = se[-1]
        bic = float(np.sum(n * np.log(np.maximum(rss / n, 1e-12)) + 7 * np.log(n)))
        if bic < best_eq_bic:
            best_eq_bic, best_eq_disp, best_eq_se, best_eq_t = bic, d_est.copy(), d_se.copy(), float(tev)

        # Step + postseismic log relaxation
        pos = dt > 0.25
        for tp in EQ_POST_TAUS:
            post = np.zeros(n)
            post[pos] = np.log1p(dt[pos] / tp) / np.log1p(60.0 / tp)
            X2 = np.column_stack([H, step, post])
            rss2 = np.zeros(3)
            d2 = np.zeros(3)
            se2 = np.zeros(3)
            for c in range(3):
                b, rss2[c], se = _wls_rss_and_beta(X2, y[:, c], w_all[:, c])
                d2[c] = b[-2]
                se2[c] = se[-2]
            bic2 = float(np.sum(n * np.log(np.maximum(rss2 / n, 1e-12)) + 8 * np.log(n)))
            if bic2 < best_eq_bic:
                best_eq_bic, best_eq_disp, best_eq_se, best_eq_t = bic2, d2.copy(), se2.copy(), float(tev)

    # Slow-slip scan: tanh ramps over SSE_TIMES x SSE_TAUS (k = 7 + 1 extra effective DOF for duration)
    best_sse_bic = np.inf
    best_sse_disp = np.zeros(3)
    best_sse_se = np.ones(3)
    best_sse_t = 0.0
    for tev in SSE_TIMES:
        for tau in SSE_TAUS:
            ramp = 0.5 * (1.0 + np.tanh((t - tev) / tau))
            Xs = np.column_stack([H, ramp])
            rss = np.zeros(3)
            ds = np.zeros(3)
            ses = np.zeros(3)
            for c in range(3):
                b, rss[c], se = _wls_rss_and_beta(Xs, y[:, c], w_all[:, c])
                ds[c] = b[-1]
                ses[c] = se[-1]
            # Standard BIC with 7 linear params per comp + 1 shared nonlinear tau penalty
            bic = float(np.sum(n * np.log(np.maximum(rss / n, 1e-12)) + 7 * np.log(n)) + np.log(n))
            if bic < best_sse_bic:
                best_sse_bic, best_sse_disp, best_sse_se, best_sse_t = bic, ds.copy(), ses.copy(), float(tev)

    # BIC posterior weights: p_k proportional to exp(-0.5 * BIC_k)
    bics = np.array([bic0, best_eq_bic, best_sse_bic], dtype=np.float64)
    logits = -0.5 * (bics - np.min(bics))
    logits = np.clip(logits, -50.0, 0.0)
    probs = np.exp(logits)
    probs /= np.sum(probs)
    cid = int(np.argmax(probs))

    if cid == 0:
        disp, se = np.zeros(3), np.array([0.8, 0.8, 2.5])
        onset = 0.0
    elif cid == 1:
        disp, se = best_eq_disp, best_eq_se
        onset = best_eq_t
    else:
        disp, se = best_sse_disp, best_sse_se
        onset = best_sse_t

    return {
        "label": CLASSES[cid],
        "class_id": cid,
        "probs": {"seasonal": float(probs[0]), "earthquake": float(probs[1]), "slow_slip": float(probs[2])},
        "displacement_mm": disp.tolist(),
        "displacement_sigma_mm": se.tolist(),
        "horiz_mm": float(np.hypot(disp[0], disp[1])),
        "onset_day": onset,
    }


def predict_pre_post_median(t_days: np.ndarray, y_mm: np.ndarray, sig_mm: np.ndarray) -> dict:
    """Classical 2: Pre-event linear+annual OLS detrending + robust post-event median difference."""
    t = np.asarray(t_days, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    u = t / YEAR_DAYS
    H = np.column_stack([np.ones(len(t)), u, np.cos(TWO_PI * u), np.sin(TWO_PI * u)])
    pre = t <= -20.0
    post_late = (t >= 20.0) & (t <= 60.0)
    post_early = (t >= 1.0) & (t <= 5.0)
    pre_near = (t >= -30.0) & (t <= -5.0)

    disp = np.zeros(3)
    disp_early = np.zeros(3)
    mad_pre = np.ones(3)
    for c in range(3):
        b, _, _, _ = np.linalg.lstsq(H[pre], y[pre, c], rcond=None)
        res = y[:, c] - H @ b
        mad_pre[c] = max(float(np.median(np.abs(res[pre])) * 1.4826), 0.5)
        pre_lvl = float(np.median(res[pre_near])) if np.sum(pre_near) >= 3 else 0.0
        late_lvl = float(np.median(res[post_late])) if np.sum(post_late) >= 3 else 0.0
        early_lvl = float(np.median(res[post_early])) if np.sum(post_early) >= 1 else late_lvl
        disp[c] = late_lvl - pre_lvl
        disp_early[c] = early_lvl - pre_lvl

    h_mag = float(np.hypot(disp[0], disp[1]))
    h_sig = float(np.hypot(mad_pre[0], mad_pre[1]) / np.sqrt(5.0))
    snr = h_mag / max(h_sig, 0.3)

    if snr < 3.5:
        probs = np.array([0.85, 0.075, 0.075])
        cid = 0
        out_disp = np.zeros(3)
    else:
        # Sharpness ratio: projection of early (+1..+5d) offset onto late (+20..+60d) offset
        sharp = float(np.dot(disp_early[:2], disp[:2]) / (h_mag * h_mag + 1e-6))
        if sharp >= 0.55:
            probs = np.array([0.05, 0.85, 0.10])
            cid = 1
        else:
            probs = np.array([0.05, 0.15, 0.80])
            cid = 2
        out_disp = disp

    return {
        "label": CLASSES[cid],
        "class_id": cid,
        "probs": {"seasonal": float(probs[0]), "earthquake": float(probs[1]), "slow_slip": float(probs[2])},
        "displacement_mm": out_disp.tolist(),
        "displacement_sigma_mm": (mad_pre / np.sqrt(3.0)).tolist(),
        "horiz_mm": float(np.hypot(out_disp[0], out_disp[1])),
        "onset_day": 0.0,
    }


def predict_dumb_zero(t_days: np.ndarray, y_mm: np.ndarray, sig_mm: np.ndarray) -> dict:
    """Dumb baseline: always seasonal, zero displacement."""
    return {
        "label": "seasonal",
        "class_id": 0,
        "probs": {"seasonal": 1.0 / 3.0, "earthquake": 1.0 / 3.0, "slow_slip": 1.0 / 3.0},
        "displacement_mm": [0.0, 0.0, 0.0],
        "displacement_sigma_mm": [5.0, 5.0, 5.0],
        "horiz_mm": 0.0,
        "onset_day": 0.0,
    }
