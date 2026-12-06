"""Stage 1 (PRE-EXAM): Extract train2/val2/dev features, train all comparison arms,
fit dev-only error-bar calibration (global & Mondrian conformal), and log dev-vs-val2 TreeSHAP.

STRICT HYGIENE:
  - NEVER loads exam_* arrays from real_splits.npz.
  - All simulation-only arms train strictly on train2 (N=2,700, 0 real labels) and tune strictly on val2 (N=750).
  - Real-data dial arms train & cross-validate strictly inside dev (N=71).
  - Mondrian conformal calibration fits strictly on the 21 dev earthquakes.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

import cmp_paths as P

if str(P.GPSQUAKE_DIR) not in sys.path:
    sys.path.insert(0, str(P.GPSQUAKE_DIR))
if str(P.GPSQUAKE_TRAIN) not in sys.path:
    sys.path.insert(0, str(P.GPSQUAKE_TRAIN))

from features import (  # noqa: E402
    CLASSICAL_FEAT_NAMES,
    CLASSICAL_SHAP_GROUPS,
    GP_SHAP_GROUPS,
    GP_STAT_NAMES,
    build_cnn_inputs,
    extract_classical_bank,
    extract_gp_bank,
)
from gpsquake import load_weights  # noqa: E402
from metrics import evaluate_predictions  # noqa: E402
from mlratchet.gbm import group_shap  # noqa: E402
from models_arms import (  # noqa: E402
    apply_mondrian_enu,
    bma_displacement,
    fit_dev_widen_arrays,
    fit_mondrian_enu,
    make_noise_strata,
    make_scale_strata,
    pack_predictions,
    predict_cnn1d_ensemble,
    predict_dial_real_only,
    predict_dial_sim_ft,
    predict_gp_plus_mlp,
    predict_lgb_ensemble,
    train_cnn1d_ensemble,
    train_dial_real_only_classical,
    train_dial_sim_pretrain_dev_ft,
    train_gp_plus_mlp_ensemble,
    train_lgb_multiclass_ensemble,
)


def _worker_gp_chunk(args):
    t_grid, y, sig, mask, params_v1, need_pure = args
    return extract_gp_bank(t_grid, y, sig, mask, params_v1, need_pure_sig=need_pure)


def _worker_cl_chunk(args):
    t_grid, y, sig, mask = args
    return extract_classical_bank(t_grid, y, sig, mask)


def _parallel_extract(fn, t_grid, y, sig, mask, extra=(), n_workers: int = 2) -> dict[str, np.ndarray]:
    n = len(y)
    if n < 120 or n_workers <= 1:
        return fn((t_grid, y, sig, mask, *extra))
    chunks = np.array_split(np.arange(n), n_workers)
    tasks = [(t_grid, y[idx], sig[idx], mask[idx], *extra) for idx in chunks]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(fn, tasks))
    out = {}
    for k in parts[0]:
        out[k] = np.concatenate([p[k] for p in parts], axis=0)
    return out


def load_or_build_preexam_cache(params_v1: dict[str, Any]) -> dict[str, np.ndarray]:
    cache_path = P.work("cache_preexam.npz", mkdir=True)
    if cache_path.exists():
        print(f"Loaded pre-exam feature cache: {cache_path}", flush=True)
        return dict(np.load(cache_path, allow_pickle=False))

    tr2 = dict(np.load(P.gq_work("banks", "train2.npz")))
    va2 = dict(np.load(P.gq_work("banks", "val2.npz")))
    real = dict(np.load(P.gq_work("real_splits.npz")))
    t_grid = va2["t_grid"].astype(np.float64)

    pack: dict[str, np.ndarray] = {
        "t_grid": t_grid.astype(np.float32),
        "tr_label": tr2["label"],
        "tr_truth_mm": tr2["truth_mm"],
        "va_label": va2["label"],
        "va_truth_mm": va2["truth_mm"],
        "dev_label": real["dev_label"],
        "dev_truth_mm": real["dev_truth_mm"],
        "dev_has_truth": real["dev_has_truth"],
        "dev_meta_json": real["dev_meta_json"],
    }

    for tag, y, s, m, need_pure in [
        ("tr", tr2["y"], tr2["sig"], tr2["mask"], False),
        ("va", va2["y"], va2["sig"], va2["mask"], True),
        ("dev", real["dev_y"], real["dev_sig"], real["dev_mask"], True),
    ]:
        t0 = time.perf_counter()
        gp_d = _parallel_extract(_worker_gp_chunk, t_grid, y, s, m, extra=(params_v1, need_pure), n_workers=2)
        t1 = time.perf_counter()
        cl_d = _parallel_extract(_worker_cl_chunk, t_grid, y, s, m, n_workers=2)
        t2 = time.perf_counter()
        x_seq, x_ctx, sc = build_cnn_inputs(t_grid, y, s, m)
        t3 = time.perf_counter()
        print(
            f"  Extracted {tag:3s} (N={len(y):4d}): GP={t1-t0:.1f}s, Classical={t2-t1:.1f}s, CNN={t3-t2:.1f}s",
            flush=True,
        )
        for k, v in gp_d.items():
            pack[f"{tag}_{k}"] = v
        for k, v in cl_d.items():
            pack[f"{tag}_{k}"] = v
        pack[f"{tag}_cnn_seq"] = x_seq
        pack[f"{tag}_cnn_ctx"] = x_ctx
        pack[f"{tag}_cnn_scale"] = sc

    np.savez_compressed(cache_path, **pack)
    print(f"Saved pre-exam cache -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return pack


def compute_treeshap_summary(
    ensembles,
    X_val: np.ndarray,
    X_dev: np.ndarray,
    feature_names: tuple[str, ...],
    groups: dict[str, list[int]],
) -> dict[str, Any]:
    """Exact TreeSHAP summary across all 3 classes (averaged over the 3-seed ensemble)."""
    n_f = len(feature_names)
    out: dict[str, Any] = {"by_class": {}, "overall_grouped": []}

    # Efficiency verification on first 20 dev rows
    max_eff_err = 0.0
    for c in range(3):
        phi_va = np.mean([te.treeshap(X_val, output_idx=c)[0] for te in ensembles], axis=0)
        phi_dv = np.mean([te.treeshap(X_dev, output_idx=c)[0] for te in ensembles], axis=0)
        # Check exact Shapley efficiency on member 0
        p0, ev0 = ensembles[0].treeshap(X_dev[:20], output_idx=c)
        raw0 = ensembles[0].predict_raw(X_dev[:20])[:, c]
        max_eff_err = max(max_eff_err, float(np.max(np.abs((ev0 + p0.sum(axis=1)) - raw0))))

        g_names, g_va = group_shap(phi_va, groups)
        _, g_dv = group_shap(phi_dv, groups)
        rows_g = []
        tot_dv = float(np.sum(np.mean(np.abs(g_dv), axis=0)))
        for j, gn in enumerate(g_names):
            ma_va = float(np.mean(np.abs(g_va[:, j])))
            ma_dv = float(np.mean(np.abs(g_dv[:, j])))
            rows_g.append({
                "group": gn,
                "val2_mean_abs_shap": round(ma_va, 4),
                "dev_mean_abs_shap": round(ma_dv, 4),
                "dev_share": round(ma_dv / max(tot_dv, 1e-12), 4),
            })
        rows_g.sort(key=lambda r: r["dev_mean_abs_shap"], reverse=True)

        top_f = []
        for j in range(n_f):
            top_f.append({
                "feature": feature_names[j],
                "val2_mean_abs_shap": round(float(np.mean(np.abs(phi_va[:, j]))), 4),
                "dev_mean_abs_shap": round(float(np.mean(np.abs(phi_dv[:, j]))), 4),
            })
        top_f.sort(key=lambda r: r["dev_mean_abs_shap"], reverse=True)

        out["by_class"][["seasonal", "earthquake", "slow_slip"][c]] = {
            "grouped": rows_g,
            "top_features": top_f[:10],
        }

    out["max_efficiency_error"] = max_eff_err
    return out


def main() -> None:
    params_v1, _ = load_weights(str(P.GPSQUAKE_DIR / "gpsquake_weights.npz"))
    c = load_or_build_preexam_cache(params_v1)

    tr_dir = P.work("trained", mkdir=True)
    tr_dir.mkdir(parents=True, exist_ok=True)

    tr_lbl, tr_tr = c["tr_label"], c["tr_truth_mm"]
    va_lbl, va_tr = c["va_label"], c["va_truth_mm"]
    dv_lbl, dv_tr, dv_ht = c["dev_label"], c["dev_truth_mm"], c["dev_has_truth"]

    summary: dict[str, Any] = {"arms": {}, "training_info": {}, "conformal_dev": {}, "treeshap_dev": {}}

    def _log_arm(name: str, p_va, d_va, s_va, p_dv, d_dv, s_dv, widen_mm: np.ndarray):
        m_va = evaluate_predictions(pack_predictions(p_va, d_va, s_va, widen_mm), va_lbl, va_tr)
        m_dv = evaluate_predictions(pack_predictions(p_dv, d_dv, s_dv, widen_mm), dv_lbl, dv_tr, dv_ht)
        summary["arms"][name] = {
            "widen_mm": [round(float(x), 3) for x in widen_mm],
            "val2": {k: round(float(v), 4) for k, v in m_va.items()},
            "dev": {k: round(float(v), 4) for k, v in m_dv.items()},
        }
        print(
            f"  {name:24s} | val2={m_va['sim_score']:.4f} (F1={m_va['macro_f1']:.3f} disp={m_va['disp_skill']:.3f}) | "
            f"DEV F1={m_dv['macro_f1']:.3f} eqR={m_dv['eq_recall']:.2f} sseR={m_dv['sse_recall']:.2f} "
            f"FAR={m_dv['seas_far']:.2f} eqH_MAE={m_dv['eq_horiz_vec_mae_mm']:.2f}mm widen={[round(float(x),2) for x in widen_mm]}",
            flush=True,
        )

    print("\n=== 1. Locked Controls (gp_v1, gp_pure) ===", flush=True)
    widen_v1 = np.asarray(params_v1["widen_mm"], dtype=np.float64)
    _log_arm("gp_v1", c["va_v1_probs"], c["va_v1_disp"], c["va_v1_sig_raw"], c["dev_v1_probs"], c["dev_v1_disp"], c["dev_v1_sig_raw"], widen_v1)

    widen_pure, cal_pure = fit_dev_widen_arrays(c["dev_pure_disp"], c["dev_pure_sig_raw"], dv_lbl, dv_tr, dv_ht)
    summary["training_info"]["gp_pure"] = {"dev_cal": cal_pure, "n_params": 63}
    _log_arm("gp_pure", c["va_pure_probs"], c["va_pure_disp"], c["va_pure_sig_raw"], c["dev_pure_probs"], c["dev_pure_disp"], c["dev_pure_sig_raw"], widen_pure)

    print("\n=== 2. Training gp_plus_gbdt (3-seed LightGBM -> pure-numpy mlratchet.gbm on 21 GP stats) ===", flush=True)
    gp_trees, gp_gbdt_info = train_lgb_multiclass_ensemble(
        c["tr_X_gp"], tr_lbl, c["va_X_gp"], va_lbl, GP_STAT_NAMES, seeds=(101, 102, 103)
    )
    for k, te in enumerate(gp_trees):
        te.save_npz(str(tr_dir / f"gp_plus_gbdt_s{k}.npz"))
    p_va_gg = predict_lgb_ensemble(gp_trees, c["va_X_gp"])
    p_dv_gg = predict_lgb_ensemble(gp_trees, c["dev_X_gp"])
    d_va_gg, s_va_gg = bma_displacement(p_va_gg, c["va_disp_eq"], c["va_sig_eq"], c["va_disp_sse"], c["va_sig_sse"])
    d_dv_gg, s_dv_gg = bma_displacement(p_dv_gg, c["dev_disp_eq"], c["dev_sig_eq"], c["dev_disp_sse"], c["dev_sig_sse"])
    widen_gg, cal_gg = fit_dev_widen_arrays(d_dv_gg, s_dv_gg, dv_lbl, dv_tr, dv_ht)
    summary["training_info"]["gp_plus_gbdt"] = {**gp_gbdt_info, "dev_cal": cal_gg}
    _log_arm("gp_plus_gbdt", p_va_gg, d_va_gg, s_va_gg, p_dv_gg, d_dv_gg, s_dv_gg, widen_gg)

    print("\n=== 3. Training gp_plus_mlp (3-seed Residual MLP on 18 GP stats + base_logits) ===", flush=True)
    mlp_bundle, mlp_info = train_gp_plus_mlp_ensemble(
        c["tr_X_gp"][:, :18], c["tr_base_logits"], tr_lbl, c["tr_disp_eq"], c["tr_disp_sse"], tr_tr,
        c["va_X_gp"][:, :18], c["va_base_logits"], va_lbl, seeds=(101, 102, 103),
    )
    torch.save({
        "states": [m.state_dict() for m in mlp_bundle["models"]],
        "mu": mlp_bundle["mu"],
        "sd": mlp_bundle["sd"],
    }, tr_dir / "gp_plus_mlp.pt")
    p_va_gm = predict_gp_plus_mlp(mlp_bundle, c["va_X_gp"][:, :18], c["va_base_logits"])
    p_dv_gm = predict_gp_plus_mlp(mlp_bundle, c["dev_X_gp"][:, :18], c["dev_base_logits"])
    d_va_gm, s_va_gm = bma_displacement(p_va_gm, c["va_disp_eq"], c["va_sig_eq"], c["va_disp_sse"], c["va_sig_sse"])
    d_dv_gm, s_dv_gm = bma_displacement(p_dv_gm, c["dev_disp_eq"], c["dev_sig_eq"], c["dev_disp_sse"], c["dev_sig_sse"])
    widen_gm, cal_gm = fit_dev_widen_arrays(d_dv_gm, s_dv_gm, dv_lbl, dv_tr, dv_ht)
    summary["training_info"]["gp_plus_mlp"] = {**mlp_info, "dev_cal": cal_gm}
    _log_arm("gp_plus_mlp", p_va_gm, d_va_gm, s_va_gm, p_dv_gm, d_dv_gm, s_dv_gm, widen_gm)

    print("\n=== 4. Training gbdt_classical (GP-free 3-seed LightGBM on 38 classical features + WLS anchor) ===", flush=True)
    cl_trees, cl_gbdt_info = train_lgb_multiclass_ensemble(
        c["tr_X_classical"], tr_lbl, c["va_X_classical"], va_lbl, CLASSICAL_FEAT_NAMES, seeds=(101, 102, 103)
    )
    for k, te in enumerate(cl_trees):
        te.save_npz(str(tr_dir / f"gbdt_classical_s{k}.npz"))
    p_va_cl = predict_lgb_ensemble(cl_trees, c["va_X_classical"])
    p_dv_cl = predict_lgb_ensemble(cl_trees, c["dev_X_classical"])
    d_va_cl, s_va_cl = bma_displacement(p_va_cl, c["va_wls_disp_eq"], c["va_wls_se_eq"], c["va_wls_disp_sse"], c["va_wls_se_sse"])
    d_dv_cl, s_dv_cl = bma_displacement(p_dv_cl, c["dev_wls_disp_eq"], c["dev_wls_se_eq"], c["dev_wls_disp_sse"], c["dev_wls_se_sse"])
    widen_cl, cal_cl = fit_dev_widen_arrays(d_dv_cl, s_dv_cl, dv_lbl, dv_tr, dv_ht)
    summary["training_info"]["gbdt_classical"] = {**cl_gbdt_info, "dev_cal": cal_cl}
    _log_arm("gbdt_classical", p_va_cl, d_va_cl, s_va_cl, p_dv_cl, d_dv_cl, s_dv_cl, widen_cl)

    print("\n=== 5. Training cnn1d_raw (GP-free End-to-End 3-seed 1-D Dilated Multi-Scale ResNet CNN) ===", flush=True)
    t0 = time.perf_counter()
    cnn_models, cnn_info = train_cnn1d_ensemble(
        c["tr_cnn_seq"], c["tr_cnn_ctx"], c["tr_cnn_scale"], tr_lbl, tr_tr,
        c["va_cnn_seq"], c["va_cnn_ctx"], c["va_cnn_scale"], va_lbl, va_tr,
        seeds=(101, 102, 103), epochs=35, batch_size=96, lr=2.5e-3, save_dir=tr_dir,
    )
    print(f"  CNN 3-seed training finished in {time.perf_counter() - t0:.1f}s", flush=True)
    p_va_cn, d_va_cn, s_va_cn = predict_cnn1d_ensemble(cnn_models, c["va_cnn_seq"], c["va_cnn_ctx"], c["va_cnn_scale"])
    p_dv_cn, d_dv_cn, s_dv_cn = predict_cnn1d_ensemble(cnn_models, c["dev_cnn_seq"], c["dev_cnn_ctx"], c["dev_cnn_scale"])
    widen_cn, cal_cn = fit_dev_widen_arrays(d_dv_cn, s_dv_cn, dv_lbl, dv_tr, dv_ht)
    summary["training_info"]["cnn1d_raw"] = {**cnn_info, "dev_cal": cal_cn}
    _log_arm("cnn1d_raw", p_va_cn, d_va_cn, s_va_cn, p_dv_cn, d_dv_cn, s_dv_cn, widen_cn)

    print("\n=== 6. Training Real-Data Dial Arms (k=71 Real Dev Labels, 5-fold Stratified CV) ===", flush=True)
    dial_real_obj, dial_real_info = train_dial_real_only_classical(c["dev_X_classical"], dv_lbl, CLASSICAL_FEAT_NAMES)
    p_va_dr = predict_dial_real_only(dial_real_obj, c["va_X_classical"])
    p_dv_dr = predict_dial_real_only(dial_real_obj, c["dev_X_classical"])
    d_va_dr, s_va_dr = bma_displacement(p_va_dr, c["va_wls_disp_eq"], c["va_wls_se_eq"], c["va_wls_disp_sse"], c["va_wls_se_sse"])
    d_dv_dr, s_dv_dr = bma_displacement(p_dv_dr, c["dev_wls_disp_eq"], c["dev_wls_se_eq"], c["dev_wls_disp_sse"], c["dev_wls_se_sse"])
    widen_dr, cal_dr = fit_dev_widen_arrays(d_dv_dr, s_dv_dr, dv_lbl, dv_tr, dv_ht)
    summary["training_info"]["dial_real_only_classical"] = {**dial_real_info, "dev_cal": cal_dr}
    _log_arm("dial_real_only_classical", p_va_dr, d_va_dr, s_va_dr, p_dv_dr, d_dv_dr, s_dv_dr, widen_dr)

    dial_ft_obj, dial_ft_info = train_dial_sim_pretrain_dev_ft(c["dev_X_gp"][:, :18], c["dev_v1_probs"], dv_lbl)
    p_va_df = predict_dial_sim_ft(dial_ft_obj, c["va_X_gp"][:, :18], c["va_v1_probs"])
    p_dv_df = predict_dial_sim_ft(dial_ft_obj, c["dev_X_gp"][:, :18], c["dev_v1_probs"])
    d_va_df, s_va_df = bma_displacement(p_va_df, c["va_disp_eq"], c["va_sig_eq"], c["va_disp_sse"], c["va_sig_sse"])
    d_dv_df, s_dv_df = bma_displacement(p_dv_df, c["dev_disp_eq"], c["dev_sig_eq"], c["dev_disp_sse"], c["dev_sig_sse"])
    widen_df, cal_df = fit_dev_widen_arrays(d_dv_df, s_dv_df, dv_lbl, dv_tr, dv_ht)
    summary["training_info"]["dial_sim_pretrain_dev_ft"] = {**dial_ft_info, "dev_cal": cal_df}
    _log_arm("dial_sim_pretrain_dev_ft", p_va_df, d_va_df, s_va_df, p_dv_df, d_dv_df, s_dv_df, widen_df)

    print("\n=== 7. Mondrian Conformal Calibration (strictly fitted on n=21 dev earthquakes) ===", flush=True)
    dev_eq_mask = (dv_lbl == 1) & dv_ht
    noise_thresh = float(np.median(np.hypot(c["dev_noise_scale"][dev_eq_mask, 0], c["dev_noise_scale"][dev_eq_mask, 1])))
    st_noise_dev = make_noise_strata(c["dev_noise_scale"], noise_thresh)
    st_scale_dev = make_scale_strata(c["dev_v1_disp"], 20.0)

    mon_noise_cals, mon_noise_diag = fit_mondrian_enu(
        c["dev_v1_disp"], c["dev_v1_sig_raw"], dv_lbl, dv_tr, dv_ht, st_noise_dev, shrink_k=10.0, min_n=5
    )
    mon_scale_cals, mon_scale_diag = fit_mondrian_enu(
        c["dev_v1_disp"], c["dev_v1_sig_raw"], dv_lbl, dv_tr, dv_ht, st_scale_dev, shrink_k=10.0, min_n=5
    )
    summary["conformal_dev"] = {
        "noise_thresh": round(noise_thresh, 4),
        "mondrian_noise": mon_noise_diag,
        "mondrian_scale": mon_scale_diag,
    }
    print(f"  Mondrian (noise <= {noise_thresh:.3f}): counts={mon_noise_diag['stratum_counts']} factors={mon_noise_diag['enu_stratum_factors']} LOO={mon_noise_diag['loo_dev_eq_cov_pooled']}", flush=True)
    print(f"  Mondrian (scale < 20mm): counts={mon_scale_diag['stratum_counts']} factors={mon_scale_diag['enu_stratum_factors']} LOO={mon_scale_diag['loo_dev_eq_cov_pooled']}", flush=True)

    print("\n=== 8. Exact TreeSHAP Diagnostics (val2 vs dev) ===", flush=True)
    summary["treeshap_dev"]["gp_plus_gbdt"] = compute_treeshap_summary(
        gp_trees, c["va_X_gp"], c["dev_X_gp"], GP_STAT_NAMES, GP_SHAP_GROUPS
    )
    summary["treeshap_dev"]["gbdt_classical"] = compute_treeshap_summary(
        cl_trees, c["va_X_classical"], c["dev_X_classical"], CLASSICAL_FEAT_NAMES, CLASSICAL_SHAP_GROUPS
    )
    print(
        f"  TreeSHAP efficiency err: gp_plus_gbdt={summary['treeshap_dev']['gp_plus_gbdt']['max_efficiency_error']:.2e}, "
        f"gbdt_classical={summary['treeshap_dev']['gbdt_classical']['max_efficiency_error']:.2e}",
        flush=True,
    )

    # Save dial models, widening vectors, and conformal calibrators
    with open(tr_dir / "aux_models.pkl", "wb") as f:
        pickle.dump({
            "widen": {
                "gp_v1": widen_v1,
                "gp_pure": widen_pure,
                "gp_plus_gbdt": widen_gg,
                "gp_plus_mlp": widen_gm,
                "gbdt_classical": widen_cl,
                "cnn1d_raw": widen_cn,
                "dial_real_only_classical": widen_dr,
                "dial_sim_pretrain_dev_ft": widen_df,
            },
            "dial_real_only_classical": dial_real_obj,
            "dial_sim_pretrain_dev_ft": dial_ft_obj,
            "mondrian_noise_thresh": noise_thresh,
            "mondrian_noise_cals": [cal.to_dict() for cal in mon_noise_cals],
            "mondrian_scale_cals": [cal.to_dict() for cal in mon_scale_cals],
        }, f)

    out_json = P.work("preexam_summary.json", mkdir=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved pre-exam summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
