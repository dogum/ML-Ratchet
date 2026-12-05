"""Shared evaluation metrics for simulated validation banks, real dev, and the one-shot real exam."""
from __future__ import annotations

import numpy as np


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> tuple[float, list[float]]:
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)), f1s


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    n = len(y_true)
    oh = np.zeros((n, 3), dtype=np.float64)
    oh[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def evaluate_predictions(
    preds: list[dict],
    y_true: np.ndarray,
    truth_mm: np.ndarray,
    has_truth: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute unified classification, displacement, and calibration metrics."""
    n = len(y_true)
    y_true = np.asarray(y_true, dtype=np.int32)
    truth_mm = np.asarray(truth_mm, dtype=np.float64)
    if has_truth is None:
        has_truth = np.all(np.isfinite(truth_mm), axis=1)

    probs = np.array(
        [[p["probs"]["seasonal"], p["probs"]["earthquake"], p["probs"]["slow_slip"]] for p in preds],
        dtype=np.float64,
    )
    y_pred = np.argmax(probs, axis=1).astype(np.int32)
    disp = np.array([p["displacement_mm"] for p in preds], dtype=np.float64)
    sig = np.array([p["displacement_sigma_mm"] for p in preds], dtype=np.float64)

    mf1, f1s = macro_f1(y_true, y_pred, 3)
    acc = float(np.mean(y_true == y_pred))
    brier = multiclass_brier(y_true, probs)
    brier_skill = float(np.clip(1.0 - brier / (2.0 / 3.0), 0.0, 1.0))

    # Per-class rates
    m_seas = y_true == 0
    m_eq = y_true == 1
    m_sse = y_true == 2
    seas_far = float(np.mean(y_pred[m_seas] != 0)) if np.any(m_seas) else 0.0
    eq_recall = float(np.mean(y_pred[m_eq] == 1)) if np.any(m_eq) else 0.0
    sse_recall = float(np.mean(y_pred[m_sse] == 2)) if np.any(m_sse) else 0.0

    # Tectonic type separation (earthquake vs slow_slip conditioned on true eq or sse)
    m_tec = m_eq | m_sse
    if np.any(m_tec):
        # Compare P(eq) vs P(sse) directly
        eq_vs_sse = float(np.mean((probs[m_tec, 1] >= probs[m_tec, 2]) == (y_true[m_tec] == 1)))
    else:
        eq_vs_sse = 0.0

    # Scale-normalized 3-D displacement skill across all items with full 3-D truth (used for sim objective)
    full_t = has_truth & np.all(np.isfinite(truth_mm), axis=1)
    if np.any(full_t):
        d_true = truth_mm[full_t]
        d_hat = disp[full_t]
        err3 = np.linalg.norm(d_hat - d_true, axis=1)
        zero3 = np.linalg.norm(d_true, axis=1)
        denom = np.maximum(zero3, 5.0)
        norm_err = float(np.mean(err3 / denom))
        norm_zero = float(np.mean(zero3 / denom))
        disp_skill = float(np.clip(1.0 - norm_err / max(norm_zero, 1e-6), 0.0, 1.0))
    else:
        norm_err, disp_skill = 0.0, 0.0

    sim_score = 0.45 * mf1 + 0.15 * brier_skill + 0.40 * disp_skill

    # Detailed displacement metrics per class (handle optional NaN in vertical on Kamchatka cleanly)
    out = {
        "sim_score": float(sim_score),
        "macro_f1": float(mf1),
        "f1_seasonal": float(f1s[0]),
        "f1_earthquake": float(f1s[1]),
        "f1_slow_slip": float(f1s[2]),
        "acc": acc,
        "brier": brier,
        "brier_skill": brier_skill,
        "disp_skill": disp_skill,
        "seas_far": seas_far,
        "eq_recall": eq_recall,
        "sse_recall": sse_recall,
        "eq_vs_sse_acc": eq_vs_sse,
    }

    # Earthquake horizontal & 3-D offset error
    eq_h_mask = m_eq & has_truth & np.isfinite(truth_mm[:, 0]) & np.isfinite(truth_mm[:, 1])
    if np.any(eq_h_mask):
        eh_err = np.hypot(disp[eq_h_mask, 0] - truth_mm[eq_h_mask, 0], disp[eq_h_mask, 1] - truth_mm[eq_h_mask, 1])
        eh_true = np.hypot(truth_mm[eq_h_mask, 0], truth_mm[eq_h_mask, 1])
        eh_mag_err = np.abs(np.hypot(disp[eq_h_mask, 0], disp[eq_h_mask, 1]) - eh_true)
        out["eq_horiz_vec_mae_mm"] = float(np.mean(eh_err))
        out["eq_horiz_vec_med_mm"] = float(np.median(eh_err))
        out["eq_horiz_mag_mae_mm"] = float(np.mean(eh_mag_err))
        out["eq_horiz_mdape_pct"] = float(100.0 * np.median(eh_err / np.maximum(eh_true, 1.0)))
    eq_3_mask = m_eq & full_t
    if np.any(eq_3_mask):
        e3 = np.linalg.norm(disp[eq_3_mask] - truth_mm[eq_3_mask], axis=1)
        out["eq_3d_mae_mm"] = float(np.mean(e3))
        out["eq_3d_med_mm"] = float(np.median(e3))

    # Slow-slip horizontal error (on simulated banks where truth is known)
    sse_h_mask = m_sse & has_truth & np.isfinite(truth_mm[:, 0]) & np.isfinite(truth_mm[:, 1])
    if np.any(sse_h_mask):
        sh_err = np.hypot(disp[sse_h_mask, 0] - truth_mm[sse_h_mask, 0], disp[sse_h_mask, 1] - truth_mm[sse_h_mask, 1])
        out["sse_horiz_vec_mae_mm"] = float(np.mean(sh_err))

    # Seasonal false displacement error (truth = 0 mm)
    seas_t_mask = m_seas & full_t
    if np.any(seas_t_mask):
        out["seas_horiz_mae_mm"] = float(np.mean(np.hypot(disp[seas_t_mask, 0], disp[seas_t_mask, 1])))
        out["seas_3d_mae_mm"] = float(np.mean(np.linalg.norm(disp[seas_t_mask], axis=1)))

    # Empirical 68% error-bar coverage across finite components
    for tag, cmask in [("all", has_truth), ("eq", m_eq & has_truth), ("seas", m_seas & has_truth)]:
        if np.any(cmask):
            ok = np.isfinite(truth_mm[cmask])
            abs_err = np.abs(disp[cmask] - truth_mm[cmask])[ok]
            sig_v = np.maximum(sig[cmask][ok], 1e-6)
            out[f"cov68_{tag}"] = float(np.mean(abs_err <= sig_v))
            out[f"mean_sig_{tag}_mm"] = float(np.mean(sig_v))

    return out
