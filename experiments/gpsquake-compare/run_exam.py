"""Stage 2 (ONE-SHOT HELD-OUT REAL EXAM, N=258):
Verifies SHA-256 of PREREG.md, refuses overwrite, reproduces locked GPSQuake v1.0,
grades every registered arm once on the exact same N=258 real stations, and runs
10,000 paired station-level bootstraps, Mondrian coverage audits, and cross-family
disagreement diagnostics.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pickle
import sys
import time
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import cmp_paths as P
from freeze import verify_frozen

if str(P.GPSQUAKE_DIR) not in sys.path:
    sys.path.insert(0, str(P.GPSQUAKE_DIR))
if str(P.GPSQUAKE_TRAIN) not in sys.path:
    sys.path.insert(0, str(P.GPSQUAKE_TRAIN))

from baselines import predict_bevis_brown_wls, predict_dumb_zero, predict_pre_post_median  # noqa: E402
from exam import detailed_exam_metrics  # noqa: E402
from features import build_cnn_inputs, extract_classical_bank, extract_gp_bank  # noqa: E402
from gpsquake import load_weights  # noqa: E402
from mlratchet.calibrate import MondrianConformal, ONE_SIGMA, stratum_coverage  # noqa: E402
from mlratchet.gbm import TreeEnsemble  # noqa: E402
from mlratchet.twintest import disagreement_detector  # noqa: E402
from models_arms import (  # noqa: E402
    GNSSResNet1D,
    ResidualMLPReadout,
    apply_mondrian_enu,
    bma_displacement,
    make_noise_strata,
    make_scale_strata,
    pack_predictions,
    predict_cnn1d_ensemble,
    predict_dial_real_only,
    predict_dial_sim_ft,
    predict_gp_plus_mlp,
    predict_lgb_ensemble,
)


def _macro_f1_idx(pred_cls: np.ndarray, lbl: np.ndarray, idx: np.ndarray) -> float:
    pc = pred_cls[idx]
    yt = lbl[idx]
    f1s = []
    for c in range(3):
        tp = int(np.sum((pc == c) & (yt == c)))
        fp = int(np.sum((pc == c) & (yt != c)))
        fn = int(np.sum((pc != c) & (yt == c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def paired_bootstrap_vs_ref(
    preds_arm: list[dict],
    preds_ref: list[dict],
    real: dict[str, np.ndarray],
    exam_meta: list[dict],
    n_boot: int = 10000,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Paired station-level bootstrap (arm - ref) across all headline metrics."""
    lbl = real["exam_label"]
    tr = real["exam_truth_mm"]
    ht = real["exam_has_truth"]
    ev = np.array([m["event"] for m in exam_meta])
    n = len(lbl)

    def _unpack(pr):
        pc = np.array([p["class_id"] for p in pr], dtype=np.int64)
        pb = np.array([[p["probs"]["seasonal"], p["probs"]["earthquake"], p["probs"]["slow_slip"]] for p in pr], dtype=np.float64)
        dp = np.array([p["displacement_mm"] for p in pr], dtype=np.float64)
        return pc, pb, dp

    pc_a, pb_a, dp_a = _unpack(preds_arm)
    pc_r, pb_r, dp_r = _unpack(preds_ref)

    y_oh = np.eye(3, dtype=np.float64)[lbl]
    brier_a = np.sum((pb_a - y_oh) ** 2, axis=1)
    brier_r = np.sum((pb_r - y_oh) ** 2, axis=1)

    eq_m = (lbl == 1) & ht
    eq_u_m = eq_m & np.isfinite(tr[:, 2])
    noto_m = eq_m & (ev == "noto_2024")
    kam_m = eq_m & (ev == "kamchatka_2025")
    sse_m = lbl == 2
    seas_m = lbl == 0

    herr_a = np.hypot(dp_a[:, 0] - tr[:, 0], dp_a[:, 1] - tr[:, 1])
    herr_r = np.hypot(dp_r[:, 0] - tr[:, 0], dp_r[:, 1] - tr[:, 1])
    uerr_a = np.abs(dp_a[:, 2] - tr[:, 2])
    uerr_r = np.abs(dp_r[:, 2] - tr[:, 2])

    rng = np.random.default_rng(seed)
    idx_all = rng.integers(0, n, size=(n_boot, n))

    def _verdict(diff_samples: np.ndarray, point_diff: float, higher_better: bool) -> dict[str, Any]:
        lo, hi = np.quantile(diff_samples, [0.025, 0.975])
        lo_f, hi_f = float(lo), float(hi)
        if higher_better:
            v = "win" if lo_f > 0.0 else ("loss" if hi_f < 0.0 else "tie")
        else:
            v = "win" if hi_f < 0.0 else ("loss" if lo_f > 0.0 else "tie")
        return {
            "diff": round(float(point_diff), 4),
            "ci95": [round(lo_f, 4), round(hi_f, 4)],
            "verdict": v,
        }

    # Macro-F1 paired bootstrap (loop over n_boot is ~0.25s in numpy)
    pt_f1 = _macro_f1_idx(pc_a, lbl, np.arange(n)) - _macro_f1_idx(pc_r, lbl, np.arange(n))
    # Vectorized macro-F1 over 10,000 resamples
    pc_a_b = pc_a[idx_all]
    pc_r_b = pc_r[idx_all]
    yt_b = lbl[idx_all]
    f1_a_b = np.zeros(n_boot, dtype=np.float64)
    f1_r_b = np.zeros(n_boot, dtype=np.float64)
    for c in range(3):
        yt_c = yt_b == c
        pa_c = pc_a_b == c
        pr_c = pc_r_b == c
        tp_a = np.sum(pa_c & yt_c, axis=1)
        fp_a = np.sum(pa_c & ~yt_c, axis=1)
        fn_a = np.sum(~pa_c & yt_c, axis=1)
        f1_a_b += np.where(2 * tp_a + fp_a + fn_a > 0, 2.0 * tp_a / np.maximum(2 * tp_a + fp_a + fn_a, 1), 0.0)
        tp_r = np.sum(pr_c & yt_c, axis=1)
        fp_r = np.sum(pr_c & ~yt_c, axis=1)
        fn_r = np.sum(~pr_c & yt_c, axis=1)
        f1_r_b += np.where(2 * tp_r + fp_r + fn_r > 0, 2.0 * tp_r / np.maximum(2 * tp_r + fp_r + fn_r, 1), 0.0)
    f1_diff_b = (f1_a_b - f1_r_b) / 3.0

    # Brier paired bootstrap
    brier_diff_b = np.mean((brier_a - brier_r)[idx_all], axis=1)
    pt_brier = float(np.mean(brier_a - brier_r))

    def _subset_mean_boot(vals_a: np.ndarray, vals_r: np.ndarray, mask: np.ndarray, higher_better: bool):
        va = vals_a[mask]
        vr = vals_r[mask]
        k = len(va)
        ib = rng.integers(0, k, size=(n_boot, k))
        diff_b = np.mean((va - vr)[ib], axis=1)
        return _verdict(diff_b, float(np.mean(va) - np.mean(vr)), higher_better)

    def _subset_med_boot(vals_a: np.ndarray, vals_r: np.ndarray, mask: np.ndarray, higher_better: bool):
        va = vals_a[mask]
        vr = vals_r[mask]
        k = len(va)
        ib = rng.integers(0, k, size=(n_boot, k))
        diff_b = np.median(va[ib], axis=1) - np.median(vr[ib], axis=1)
        return _verdict(diff_b, float(np.median(va) - np.median(vr)), higher_better)

    return {
        "macro_f1": _verdict(f1_diff_b, pt_f1, higher_better=True),
        "brier": _verdict(brier_diff_b, pt_brier, higher_better=False),
        "eq_horiz_vec_mae_mm": _subset_mean_boot(herr_a, herr_r, eq_m, higher_better=False),
        "eq_horiz_vec_med_mm": _subset_med_boot(herr_a, herr_r, eq_m, higher_better=False),
        "eq_up_mae_mm": _subset_mean_boot(uerr_a, uerr_r, eq_u_m, higher_better=False),
        "noto_horiz_mae_mm": _subset_mean_boot(herr_a, herr_r, noto_m, higher_better=False),
        "kam_horiz_mae_mm": _subset_mean_boot(herr_a, herr_r, kam_m, higher_better=False),
        "sse_recall": _subset_mean_boot((pc_a == 2).astype(float), (pc_r == 2).astype(float), sse_m, higher_better=True),
        "eq_recall": _subset_mean_boot((pc_a == 1).astype(float), (pc_r == 1).astype(float), eq_m, higher_better=True),
        "seas_far": _subset_mean_boot((pc_a != 0).astype(float), (pc_r != 0).astype(float), seas_m, higher_better=False),
    }


def evaluate_conformal_on_exam(
    disp_exam: np.ndarray,
    sig_raw_exam: np.ndarray,
    widen_global: np.ndarray,
    mon_noise_cals: list[MondrianConformal],
    mon_scale_cals: list[MondrianConformal],
    noise_scale_exam: np.ndarray,
    noise_thresh: float,
    real: dict[str, np.ndarray],
    exam_meta: list[dict],
) -> dict[str, Any]:
    """Compare raw GP, global dev widening, Mondrian(noise), and Mondrian(scale) across exam earthquake strata."""
    lbl = real["exam_label"]
    tr = real["exam_truth_mm"]
    ht = real["exam_has_truth"]
    ev = np.array([m["event"] for m in exam_meta])
    eq_m = (lbl == 1) & ht
    h_true = np.hypot(tr[:, 0], tr[:, 1])

    st_noise_ex = make_noise_strata(noise_scale_exam, noise_thresh)
    st_scale_ex = make_scale_strata(disp_exam, 20.0)

    hw_map = {
        "raw_gp": np.maximum(sig_raw_exam, 1e-6),
        "global_dev_widen": np.maximum(sig_raw_exam, 1e-6) * widen_global[None, :],
        "mondrian_noise": apply_mondrian_enu(mon_noise_cals, sig_raw_exam, st_noise_ex),
        "mondrian_scale": apply_mondrian_enu(mon_scale_cals, sig_raw_exam, st_scale_ex),
    }

    # Build flat component arrays over all finite earthquake components (n=318: 300 Noto + 18/19 Kamchatka)
    eq_idx = np.where(eq_m)[0]
    ev_strata_3 = np.repeat(ev[eq_idx], 3)
    size_strata_3 = np.repeat(np.where(h_true[eq_idx] < 20.0, "small_lt20mm", "large_ge20mm"), 3)
    res_flat = (disp_exam[eq_idx] - tr[eq_idx]).reshape(-1)

    out = {
        "exam_input_strata_counts": {
            "noise_eq": {k: int(np.sum(st_noise_ex[eq_idx] == k)) for k in ("low_noise", "high_noise")},
            "noise_noto": {k: int(np.sum(st_noise_ex[eq_m & (ev == "noto_2024")] == k)) for k in ("low_noise", "high_noise")},
            "noise_kamchatka": {k: int(np.sum(st_noise_ex[eq_m & (ev == "kamchatka_2025")] == k)) for k in ("low_noise", "high_noise")},
            "scale_eq": {k: int(np.sum(st_scale_ex[eq_idx] == k)) for k in ("small_lt20mm", "large_ge20mm")},
        },
        "methods": {},
    }

    for name, hw in hw_map.items():
        hw_flat = hw[eq_idx].reshape(-1)
        by_event = stratum_coverage(res_flat, hw_flat, ev_strata_3, target=ONE_SIGMA)
        by_size = stratum_coverage(res_flat, hw_flat, size_strata_3, target=ONE_SIGMA)
        # Also per-component Noto & Kamchatka coverage
        per_ev_comp = {}
        for ev_name in ("noto_2024", "kamchatka_2025"):
            em = eq_m & (ev == ev_name)
            r_e = np.abs(disp_exam[em] - tr[em])
            h_e = hw[em]
            fin = np.isfinite(r_e)
            per_ev_comp[ev_name] = {
                "cov_enu": [round(float(np.mean(r_e[fin[:, c], c] <= h_e[fin[:, c], c])), 4) for c in range(3)],
                "cov_pooled": round(float(np.mean(r_e[fin] <= h_e[fin])), 4),
                "mean_hw_mm": round(float(np.mean(h_e[fin])), 3),
            }
        out["methods"][name] = {
            "by_event": by_event,
            "by_size": by_size,
            "per_event_enu": per_ev_comp,
        }
    return out


def evaluate_disagreement(
    preds_gp: list[dict],
    preds_alt: list[dict],
    real: dict[str, np.ndarray],
    exam_meta: list[dict],
) -> dict[str, Any]:
    """Label-free cross-family disagreement between locked gp_v1 and an alternative arm."""
    lbl = real["exam_label"]
    tr = real["exam_truth_mm"]
    ht = real["exam_has_truth"]
    stas = [m["station"] for m in exam_meta]

    p_gp = np.array([[p["probs"]["seasonal"], p["probs"]["earthquake"], p["probs"]["slow_slip"]] for p in preds_gp])
    p_al = np.array([[p["probs"]["seasonal"], p["probs"]["earthquake"], p["probs"]["slow_slip"]] for p in preds_alt])
    d_gp = np.array([p["displacement_mm"] for p in preds_gp])
    d_al = np.array([p["displacement_mm"] for p in preds_alt])

    # 1. Total variation probability disagreement in [0, 1] vs gp_v1 misclassification
    tv = 0.5 * np.sum(np.abs(p_gp - p_al), axis=1)
    miscls = (np.argmax(p_gp, axis=1) != lbl).astype(np.float64)
    q80 = float(np.quantile(tv, 0.80))
    hi = tv >= q80
    lo = ~hi
    auroc = float(roc_auc_score(miscls, tv)) if len(np.unique(miscls)) == 2 else float("nan")

    # 2. Horizontal displacement disagreement vs gp_v1 horizontal error on EQ & on Quiet Seasonal
    eq_m = (lbl == 1) & ht
    seas_m = lbl == 0
    h_gp_eq = np.hypot(d_gp[eq_m, 0], d_gp[eq_m, 1])
    h_al_eq = np.hypot(d_al[eq_m, 0], d_al[eq_m, 1])
    err_gp_eq = np.hypot(d_gp[eq_m, 0] - tr[eq_m, 0], d_gp[eq_m, 1] - tr[eq_m, 1])
    det_eq = disagreement_detector(h_gp_eq, h_al_eq, abs_error=err_gp_eq)

    # Check top-5 displacement disagreements across ALL 258 exam stations (do GEOF/GITG show up?)
    disp_dis = np.hypot(d_gp[:, 0] - d_al[:, 0], d_gp[:, 1] - d_al[:, 1])
    top5_idx = np.argsort(disp_dis)[::-1][:5]
    top5_disp = [
        {
            "station": stas[i],
            "event": exam_meta[i]["event"],
            "true_class": exam_meta[i]["class_name"],
            "disp_disagreement_mm": round(float(disp_dis[i]), 2),
            "gp_horiz_mm": round(float(np.hypot(d_gp[i, 0], d_gp[i, 1])), 2),
            "alt_horiz_mm": round(float(np.hypot(d_al[i, 0], d_al[i, 1])), 2),
        }
        for i in top5_idx
    ]
    seas_err = np.hypot(d_gp[seas_m, 0], d_gp[seas_m, 1])
    det_seas = disagreement_detector(
        np.hypot(d_gp[seas_m, 0], d_gp[seas_m, 1]),
        np.hypot(d_al[seas_m, 0], d_al[seas_m, 1]),
        abs_error=seas_err,
    )

    return {
        "prob_tv_vs_gp_misclassification": {
            "auroc": round(auroc, 4),
            "mean_tv_correct": round(float(np.mean(tv[miscls == 0])), 4),
            "mean_tv_wrong": round(float(np.mean(tv[miscls == 1])), 4),
            "top20pct_error_rate": round(float(np.mean(miscls[hi])), 4),
            "bottom80pct_error_rate": round(float(np.mean(miscls[lo])), 4),
            "enrichment_ratio": round(float(np.mean(miscls[hi]) / max(np.mean(miscls[lo]), 1e-9)), 2),
            "q80_tv_thresh": round(q80, 4),
        },
        "disp_disagreement_eq": det_eq["overall"],
        "disp_disagreement_seasonal": det_seas["overall"],
        "top5_disp_disagreements_all_exam": top5_disp,
    }


def main() -> None:
    prereg_sha = verify_frozen()
    out_path = P.results("exam_results.json", mkdir=True)
    if out_path.exists():
        raise RuntimeError(f"Refusing to overwrite one-shot exam file: {out_path}")

    print(f"Verified PREREG.md sha256={prereg_sha}", flush=True)
    tr_dir = P.work("trained")
    params_v1, _ = load_weights(str(P.GPSQUAKE_DIR / "gpsquake_weights.npz"))
    with open(tr_dir / "aux_models.pkl", "rb") as f:
        aux = pickle.load(f)
    preexam = json.loads(P.work("preexam_summary.json").read_text(encoding="utf-8"))

    # Load all trained ensembles
    gp_trees = [TreeEnsemble.load_npz(str(tr_dir / f"gp_plus_gbdt_s{k}.npz")) for k in range(3)]
    cl_trees = [TreeEnsemble.load_npz(str(tr_dir / f"gbdt_classical_s{k}.npz")) for k in range(3)]

    mlp_ckpt = torch.load(tr_dir / "gp_plus_mlp.pt", map_location="cpu", weights_only=False)
    mlp_models = []
    for st in mlp_ckpt["states"]:
        m = ResidualMLPReadout(18, 32, 0.15)
        m.load_state_dict(st)
        m.eval()
        mlp_models.append(m)
    mlp_bundle = {"models": mlp_models, "mu": mlp_ckpt["mu"], "sd": mlp_ckpt["sd"]}

    cnn_models = []
    for sd in (101, 102, 103):
        m = GNSSResNet1D(in_ch=13, ch=24, ctx_dim=4, dropout=0.12)
        m.load_state_dict(torch.load(tr_dir / f"cnn1d_seed{sd}.pt", map_location="cpu", weights_only=True))
        m.eval()
        cnn_models.append(m)

    mon_noise_cals = [MondrianConformal.from_dict(d) for d in aux["mondrian_noise_cals"]]
    mon_scale_cals = [MondrianConformal.from_dict(d) for d in aux["mondrian_scale_cals"]]

    # Load held-out real exam (N=258) ONCE
    real = dict(np.load(P.gq_work("real_splits.npz")))
    exam_meta = json.loads(str(real["exam_meta_json"]))
    t_grid = real["t_grid"].astype(np.float64)
    ex_y, ex_sig, ex_mask = real["exam_y"], real["exam_sig"], real["exam_mask"]
    n_exam = len(ex_y)
    print(f"=== RUNNING ONE-SHOT HELD-OUT EXAM (N = {n_exam}) ===", flush=True)

    # Extract inputs & time each arm honestly
    t0 = time.perf_counter()
    gp_ex = extract_gp_bank(t_grid, ex_y, ex_sig, ex_mask, params_v1, need_pure_sig=True)
    # Note: gp_ex ran both v1 and pure (~2x); time single-pass gp_v1 cleanly on all 258
    t_gp_start = time.perf_counter()
    from gpsquake import predict_single
    preds_v1 = [predict_single(t_grid[ex_mask[i]], ex_y[i, ex_mask[i]], ex_sig[i, ex_mask[i]], params_v1, return_curves=False) for i in range(n_exam)]
    ms_gp_v1 = (time.perf_counter() - t_gp_start) / n_exam * 1000.0

    # Verify locked v1.0 reproduces published exam.json!
    pub_exam = json.loads((P.GPSQUAKE_TRAIN / "logs" / "exam.json").read_text(encoding="utf-8"))
    res_v1 = detailed_exam_metrics(preds_v1, real, exam_meta)
    for k in ("macro_f1", "brier", "eq_horiz_vec_mae_mm", "sse_recall", "seas_far"):
        got = float(res_v1[k])
        want = float(pub_exam["results"]["gpsquake"][k])
        assert abs(got - want) < 1e-4, f"Locked v1.0 mismatch on {k}: got {got} vs published {want}"
    print(f"  [OK] Locked gp_v1 reproduced published exam.json exactly (F1={res_v1['macro_f1']:.4f}, eqH_MAE={res_v1['eq_horiz_vec_mae_mm']:.3f}mm)", flush=True)

    t_cl0 = time.perf_counter()
    cl_ex = extract_classical_bank(t_grid, ex_y, ex_sig, ex_mask)
    t_cl_feat = time.perf_counter() - t_cl0

    t_cn0 = time.perf_counter()
    X_seq_ex, X_ctx_ex, S_ex = build_cnn_inputs(t_grid, ex_y, ex_sig, ex_mask)
    p_cn, d_cn, s_cn = predict_cnn1d_ensemble(cnn_models, X_seq_ex, X_ctx_ex, S_ex)
    ms_cnn = (time.perf_counter() - t_cn0) / n_exam * 1000.0

    w = aux["widen"]

    # Build predictions for every registered arm
    arm_preds: dict[str, list[dict]] = {"gp_v1": preds_v1}
    arm_ms: dict[str, float] = {"gp_v1": round(ms_gp_v1, 2)}

    # gp_pure
    arm_preds["gp_pure"] = pack_predictions(gp_ex["pure_probs"], gp_ex["pure_disp"], gp_ex["pure_sig_raw"], w["gp_pure"])
    arm_ms["gp_pure"] = round(ms_gp_v1, 2)

    # gp_plus_gbdt
    t0 = time.perf_counter()
    p_gg = predict_lgb_ensemble(gp_trees, gp_ex["X_gp"])
    ms_gg_head = (time.perf_counter() - t0) / n_exam * 1000.0
    d_gg, s_gg = bma_displacement(p_gg, gp_ex["disp_eq"], gp_ex["sig_eq"], gp_ex["disp_sse"], gp_ex["sig_sse"])
    arm_preds["gp_plus_gbdt"] = pack_predictions(p_gg, d_gg, s_gg, w["gp_plus_gbdt"])
    arm_ms["gp_plus_gbdt"] = round(ms_gp_v1 + ms_gg_head, 2)

    # gp_plus_mlp
    t0 = time.perf_counter()
    p_gm = predict_gp_plus_mlp(mlp_bundle, gp_ex["X_gp"][:, :18], gp_ex["base_logits"])
    ms_gm_head = (time.perf_counter() - t0) / n_exam * 1000.0
    d_gm, s_gm = bma_displacement(p_gm, gp_ex["disp_eq"], gp_ex["sig_eq"], gp_ex["disp_sse"], gp_ex["sig_sse"])
    arm_preds["gp_plus_mlp"] = pack_predictions(p_gm, d_gm, s_gm, w["gp_plus_mlp"])
    arm_ms["gp_plus_mlp"] = round(ms_gp_v1 + ms_gm_head, 2)

    # gbdt_classical (GP-free!)
    t0 = time.perf_counter()
    p_cl = predict_lgb_ensemble(cl_trees, cl_ex["X_classical"])
    ms_cl_head = (time.perf_counter() - t0) / n_exam * 1000.0
    d_cl, s_cl = bma_displacement(p_cl, cl_ex["wls_disp_eq"], cl_ex["wls_se_eq"], cl_ex["wls_disp_sse"], cl_ex["wls_se_sse"])
    arm_preds["gbdt_classical"] = pack_predictions(p_cl, d_cl, s_cl, w["gbdt_classical"])
    arm_ms["gbdt_classical"] = round(t_cl_feat / n_exam * 1000.0 + ms_cl_head, 2)

    # cnn1d_raw (GP-free & WLS-free!)
    arm_preds["cnn1d_raw"] = pack_predictions(p_cn, d_cn, s_cn, w["cnn1d_raw"])
    arm_ms["cnn1d_raw"] = round(ms_cnn, 2)

    # Real-data dial arms (k=71 dev)
    t0 = time.perf_counter()
    p_dr = predict_dial_real_only(aux["dial_real_only_classical"], cl_ex["X_classical"])
    d_dr, s_dr = bma_displacement(p_dr, cl_ex["wls_disp_eq"], cl_ex["wls_se_eq"], cl_ex["wls_disp_sse"], cl_ex["wls_se_sse"])
    arm_preds["dial_real_only_classical"] = pack_predictions(p_dr, d_dr, s_dr, w["dial_real_only_classical"])
    arm_ms["dial_real_only_classical"] = round(t_cl_feat / n_exam * 1000.0 + (time.perf_counter() - t0) / n_exam * 1000.0, 2)

    t0 = time.perf_counter()
    p_df = predict_dial_sim_ft(aux["dial_sim_pretrain_dev_ft"], gp_ex["X_gp"][:, :18], gp_ex["v1_probs"])
    d_df, s_df = bma_displacement(p_df, gp_ex["disp_eq"], gp_ex["sig_eq"], gp_ex["disp_sse"], gp_ex["sig_sse"])
    arm_preds["dial_sim_pretrain_dev_ft"] = pack_predictions(p_df, d_df, s_df, w["dial_sim_pretrain_dev_ft"])
    arm_ms["dial_sim_pretrain_dev_ft"] = round(ms_gp_v1 + (time.perf_counter() - t0) / n_exam * 1000.0, 2)

    # Classical & dumb baselines
    for bname, bfn in [
        ("bevis_brown_wls", predict_bevis_brown_wls),
        ("pre_post_median", predict_pre_post_median),
        ("dumb_zero", predict_dumb_zero),
    ]:
        t0 = time.perf_counter()
        arm_preds[bname] = [bfn(t_grid[ex_mask[i]], ex_y[i, ex_mask[i]], ex_sig[i, ex_mask[i]]) for i in range(n_exam)]
        arm_ms[bname] = round((time.perf_counter() - t0) / n_exam * 1000.0, 2)

    # Score every arm & run paired bootstrap vs locked gp_v1
    metrics_all = {}
    paired_vs_v1 = {}
    print("\n=== HELD-OUT REAL EXAM LEADERBOARD (N = 258) ===", flush=True)
    for name, preds in arm_preds.items():
        res = detailed_exam_metrics(preds, real, exam_meta)
        metrics_all[name] = res
        if name != "gp_v1":
            pb = paired_bootstrap_vs_ref(preds, preds_v1, real, exam_meta, n_boot=10000, seed=20261206)
            paired_vs_v1[name] = pb
            f1_tag = f"{pb['macro_f1']['diff']:+.3f} ({pb['macro_f1']['verdict']})"
            eq_tag = f"{pb['eq_horiz_vec_mae_mm']['diff']:+.2f}mm ({pb['eq_horiz_vec_mae_mm']['verdict']})"
        else:
            f1_tag = "CONTROL"
            eq_tag = "CONTROL"
        print(
            f"  {name:24s} | F1={res['macro_f1']:.3f} [{f1_tag:15s}] | Brier={res['brier']:.4f} | "
            f"eqR={res['eq_recall']:.3f} sseR={res['sse_recall']:.3f} FAR={res['seas_far']:.3f} | "
            f"eqH_MAE={res['eq_horiz_vec_mae_mm']:.2f}mm (med={res['eq_horiz_vec_med_mm']:.2f}) [{eq_tag:16s}] | "
            f"Noto={res['strata']['noto_2024']['horiz_vec_mae_mm']:.2f} Kam={res['strata']['kamchatka_2025']['horiz_vec_mae_mm']:.2f} | "
            f"{arm_ms[name]:.1f}ms/sta",
            flush=True,
        )

    # Conformal calibration audit on exam
    conformal_exam = evaluate_conformal_on_exam(
        gp_ex["v1_disp"], gp_ex["v1_sig_raw"], np.asarray(params_v1["widen_mm"], dtype=np.float64),
        mon_noise_cals, mon_scale_cals, gp_ex["noise_scale"], aux["mondrian_noise_thresh"], real, exam_meta,
    )
    print("\n=== MONDRIAN CONFORMAL CALIBRATION AUDIT ON EXAM (nominal 68.3%) ===", flush=True)
    for mname, mres in conformal_exam["methods"].items():
        be = mres["by_event"]
        pn = mres["per_event_enu"]["noto_2024"]
        pk = mres["per_event_enu"]["kamchatka_2025"]
        print(
            f"  {mname:18s} | pooled={be['pooled_coverage']*100:5.1f}% | Noto={pn['cov_pooled']*100:5.1f}% (hw={pn['mean_hw_mm']:.2f}mm) | "
            f"Kam={pk['cov_pooled']*100:5.1f}% (hw={pk['mean_hw_mm']:.2f}mm) | worst_under={be['worst_under_gap']*100:4.1f}pp | mean_hw={be['mean_halfwidth']:.2f}mm",
            flush=True,
        )

    # Cross-family disagreement diagnostics (gp_v1 vs GP-free arms)
    disagreement = {
        "gp_v1_vs_gbdt_classical": evaluate_disagreement(preds_v1, arm_preds["gbdt_classical"], real, exam_meta),
        "gp_v1_vs_cnn1d_raw": evaluate_disagreement(preds_v1, arm_preds["cnn1d_raw"], real, exam_meta),
        "gp_v1_vs_gp_plus_gbdt": evaluate_disagreement(preds_v1, arm_preds["gp_plus_gbdt"], real, exam_meta),
    }
    print("\n=== CROSS-FAMILY DISAGREEMENT DIAGNOSTICS (LABEL-FREE) ===", flush=True)
    for dname, dres in disagreement.items():
        ptv = dres["prob_tv_vs_gp_misclassification"]
        deq = dres["disp_disagreement_eq"]
        print(
            f"  {dname:24s} | Miscls AUROC={ptv['auroc']:.3f} (top20% err={ptv['top20pct_error_rate']*100:.1f}% vs bot80%={ptv['bottom80pct_error_rate']*100:.1f}%, {ptv['enrichment_ratio']}x) | "
            f"EQ disp Spearman r={deq.get('spearman_r', float('nan')):.3f} (top10% enrich={deq.get('top10pct_enrichment', float('nan'))}x)",
            flush=True,
        )

    # Collect exact predictions on the 6 fixed-seed shipped examples for the interactive lab artifact
    ex_shipped = json.loads((P.GPSQUAKE_DIR / "examples" / "examples.json").read_text(encoding="utf-8"))["examples"]
    lookup = {(m["station"], m["event_date"]): i for i, m in enumerate(exam_meta)}
    shipped_six = []
    for exm in ex_shipped:
        ei = lookup[(exm["station"], exm["event_date"])]
        row = {
            "idx": exm["idx"],
            "station": exm["station"],
            "event": exm["event"],
            "event_date": exm["event_date"],
            "truth_label": exm["truth_label"],
            "truth_horiz_mm": exm["truth_horiz_mm"],
            "class_id": exm["class_id"],
            "arms": {},
        }
        for aname, apreds in arm_preds.items():
            p = apreds[ei]
            row["arms"][aname] = {
                "label": p["label"],
                "probs": {k: round(float(v), 4) for k, v in p["probs"].items()},
                "horiz_mm": round(float(p["horiz_mm"]), 2),
                "horiz_sigma_mm": round(float(p.get("horiz_sigma_mm", 0.0)), 2),
                "disp_mm": [round(float(v), 2) for v in p["displacement_mm"]],
            }
        shipped_six.append(row)

    payload = {
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prereg_sha256": prereg_sha,
        "n_exam": n_exam,
        "n_boot": 10000,
        "boot_seed": 20261206,
        "ms_per_station": arm_ms,
        "preexam_summary": preexam,
        "exam_metrics": metrics_all,
        "paired_vs_gp_v1": paired_vs_v1,
        "conformal_exam": conformal_exam,
        "disagreement_exam": disagreement,
        "shipped_six_examples": shipped_six,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote one-shot exam results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
