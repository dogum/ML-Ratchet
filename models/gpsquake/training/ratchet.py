"""Full ML Ratchet ladder for GPSQuake (r1 -> r8_svgp_cls), logged to models/gpsquake/ratchet.yaml.

Strict ML-Ratchet protocol (docs/method.md):
  - Every rung is trained ONLY on physics simulations (p1_synth, p1, p2) laid into synthetic
    noise or unlabelled quiet NGL backgrounds (train_noise). ZERO real tectonic labels train any rung.
  - Every rung is judged on frozen simulated val2 (from disjoint val_noise stations) by margin > +0.01
    AND a small real dev gate (N=71: 21 Simeonof/Amatrice eq, 25 Cascadia 2010-2016 ETS, 25 quiet).
  - Rungs r1-r3 were originally scored on val1, then rescored in order on val2 after the dev twin test
    introduced physics p2 (mlratchet.Ratchet.rescore).
  - Held-out real exam (N=258 after the Kamchatka join fix) is NEVER touched here.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

import _paths as _P
from baselines import predict_bevis_brown_wls, predict_dumb_zero, predict_pre_post_median
from gp_torch import train_physics_gp, train_svgp_readout
from gpsquake import default_textbook_params, load_weights, predict_single, save_weights
from metrics import evaluate_predictions
from mlratchet import Ratchet, gates


def eval_gp(params: dict, t_grid: np.ndarray, y, sig, mask, label, truth_mm, has_truth=None):
    preds = []
    for i in range(len(label)):
        mk = mask[i]
        preds.append(predict_single(t_grid[mk], y[i, mk], sig[i, mk], params, return_curves=False))
    return evaluate_predictions(preds, label, truth_mm, has_truth), preds


def eval_fn(fn, t_grid: np.ndarray, y, sig, mask, label, truth_mm, has_truth=None):
    preds = []
    for i in range(len(label)):
        mk = mask[i]
        preds.append(fn(t_grid[mk], y[i, mk], sig[i, mk]))
    return evaluate_predictions(preds, label, truth_mm, has_truth), preds


def make_dev_gate():
    """Dev gate on N=71 real dev windows (Simeonof+Amatrice, 2010-2016 Cascadia ETS, 25 quiet)."""
    g_f1 = gates.max_drop("dev_macro_f1", 0.02)

    def g_eq_mae(cand, inc):
        c, i = float(cand["dev_eq_horiz_mae"]), float(inc["dev_eq_horiz_mae"])
        lim = max(i * 1.12, i + 0.50)
        return (c <= lim, f"dev eq_horiz_mae {c:.2f}mm vs {i:.2f}mm (limit {lim:.2f}mm)")

    def g_far(cand, inc):
        c, i = float(cand["dev_seas_far"]), float(inc["dev_seas_far"])
        lim = i + 0.041  # at most +1 false alarm out of 25 seasonal windows
        return (c <= lim, f"dev seas_far {c:.2f} vs {i:.2f} (limit {lim:.2f})")

    return gates.all_of(g_f1, g_eq_mae, g_far)


def pack_dev_dict(md: dict) -> dict:
    return {
        "dev_macro_f1": round(float(md["macro_f1"]), 4),
        "dev_eq_horiz_mae": round(float(md["eq_horiz_vec_mae_mm"]), 3),
        "dev_seas_far": round(float(md["seas_far"]), 4),
    }


def pack_row_metrics(ms: dict, md: dict) -> list:
    return [
        round(float(ms["macro_f1"]), 3),
        round(float(ms["disp_skill"]), 3),
        round(float(ms["sse_recall"]), 3),
        round(float(md["macro_f1"]), 3),
        round(float(md["sse_recall"]), 3),
        round(float(md["seas_far"]), 3),
        round(float(md["eq_horiz_vec_mae_mm"]), 2),
    ]


def main():
    tr2 = dict(np.load(_P.work("banks", "train2.npz")))
    va1 = dict(np.load(_P.work("banks", "val1.npz")))
    va2 = dict(np.load(_P.work("banks", "val2.npz")))
    real = dict(np.load(_P.work("real_splits.npz")))

    t_grid = va2["t_grid"].astype(np.float64)
    va1_args = (t_grid, va1["y"], va1["sig"], va1["mask"], va1["label"], va1["truth_mm"], None)
    va2_args = (t_grid, va2["y"], va2["sig"], va2["mask"], va2["label"], va2["truth_mm"], None)
    dev_args = (
        t_grid, real["dev_y"], real["dev_sig"], real["dev_mask"],
        real["dev_label"], real["dev_truth_mm"], real["dev_has_truth"],
    )

    # First score classical baselines on val2 for reference
    print("=== Baselines on frozen val2 (N=750) and real dev (N=71) ===", flush=True)
    base_res = {}
    for bname, bfn in [
        ("bevis_brown_wls", predict_bevis_brown_wls),
        ("pre_post_median", predict_pre_post_median),
        ("dumb_zero", predict_dumb_zero),
    ]:
        ms, _ = eval_fn(bfn, *va2_args)
        md, _ = eval_fn(bfn, *dev_args)
        base_res[bname] = {"val2": ms, "dev": md}
        print(
            f"  {bname:16s} | val2={ms['sim_score']:.4f} (F1={ms['macro_f1']:.3f} disp={ms['disp_skill']:.3f}) | "
            f"DEV F1={md['macro_f1']:.3f} eqR={md['eq_recall']:.2f} sseR={md['sse_recall']:.2f} "
            f"FAR={md['seas_far']:.2f} eqH_MAE={md['eq_horiz_vec_mae_mm']:.2f}mm",
            flush=True,
        )

    # Load Phase-1 rungs (r1, r2, r3) and build initial val1 ratchet
    r1_p, _ = load_weights(_P.work("rungs", "r1.npz"))
    r2_p, _ = load_weights(_P.work("rungs", "r2.npz"))
    r3_p, _ = load_weights(_P.work("rungs", "r3.npz"))

    rung_specs = [
        ("r1", "Textbook rigid-sinusoid + white-noise GP (pure synthetic p1_synth)", r1_p),
        ("r2", "Add two-scale Matérn-1/2 flicker + Matérn-3/2 RW colored kernel, pre-event EB noise scaling, and rank-2 Woodbury postseismic log relaxation (p1_synth)", r2_p),
        ("r3", "Add quasi-periodic seasonal kernel and train on real quiet NGL backdrops (p1, train1) without blunder guard — raw 2.7 km NGL archive glitch explodes pre_lml", r3_p),
    ]

    ratchet = Ratchet(
        model="gpsquake",
        name="v1.0 — Physics-Kernel GP (simulation-only ratchet)",
        margin=0.01,
        dev_gate=make_dev_gate(),
        higher_is_better=True,
        objective="Composite skill in [0, 1] on frozen simulated GNSS episodes: 0.45*macro_F1 + 0.15*Brier_skill + 0.40*scale_norm_3D_disp_skill",
        rule="Keep if frozen-set composite skill beats the incumbent by more than +0.01 AND on real dev (N=71) macro-F1 drops <= 0.02, earthquake horiz MAE rises <= max(12%, +0.50 mm), and seasonal FAR rises <= +0.04.",
        frozen_set="val1",
    )

    all_logs: dict[str, dict] = {"baselines": base_res, "rungs": {}}
    val2_scores_phase1 = {}

    print("\n=== Phase 1 rungs (r1..r3): evaluating on val1, val2, and dev ===", flush=True)
    for rid, desc, prm in rung_specs:
        ms1, _ = eval_gp(prm, *va1_args)
        ms2, _ = eval_gp(prm, *va2_args)
        md, _ = eval_gp(prm, *dev_args)
        val2_scores_phase1[rid] = ms2["sim_score"]
        all_logs["rungs"][rid] = {"val1": ms1, "val2": ms2, "dev": md, "change": desc}
        rung = ratchet.judge(rid, desc, sim=ms1["sim_score"], dev=pack_dev_dict(md), metrics=pack_row_metrics(ms2, md))
        print(
            f"  {rid:18s} | val1={ms1['sim_score']:.4f} val2={ms2['sim_score']:.4f} | "
            f"DEV F1={md['macro_f1']:.3f} eqR={md['eq_recall']:.2f} sseR={md['sse_recall']:.2f} "
            f"FAR={md['seas_far']:.2f} eqH_MAE={md['eq_horiz_vec_mae_mm']:.2f}mm -> {rung.decision} ({rung.why})",
            flush=True,
        )

    # Physics changed (p1 -> p2 after dev twin test): rescore r1..r3 in order on frozen val2!
    flips = ratchet.rescore(val2_scores_phase1, frozen_set="val2")
    print(f"\nRescored r1..r3 on frozen val2 (p2): decision flips = {flips}", flush=True)

    # Clean physical initialization for Phase-2 real-NGL noise spectrum
    p_p2_base = dict(r2_p)
    p_p2_base.update(
        use_colored_kernel=True,
        use_quasi_periodic=True,
        use_eb_noise_scale=True,
        use_postseismic=True,
        post_min_scale_idx=1,  # crisp step on small ~4-6mm scale; postseismic on moderate/large scales
        use_spike_guard=True,
        spike_kappa=5.5,
        sig_fl1=np.array([1.0, 1.0, 2.8], dtype=np.float64),
        sig_fl2=np.array([0.8, 0.8, 2.2], dtype=np.float64),
        sig_rw=np.array([0.7, 0.7, 2.0], dtype=np.float64),
        sig_floor=np.array([0.5, 0.5, 1.5], dtype=np.float64),
        alpha_obs=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        class_log_prior=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        bf_temp=1.0,
    )

    reuse = "--reuse" in sys.argv
    def _load_or_train(name, fn):
        path = _P.work("rungs", f"{name}.npz", mkdir=True)
        if reuse and os.path.exists(path):
            p_loaded, _ = load_weights(path)
            print(f"  [reused {path}]", flush=True)
            return p_loaded
        p_new = fn()
        save_weights(path, p_new, {"rung": name})
        return p_new

    # --- Rung r4: Physics p2 + 1-5d GNSS blunder guard + scale-gated postseismic (discrete step grid) ---
    print("\n=== Training r4_discrete (p2 + 1-5d blunder guard + scale-gated postseismic, discrete step grid) ===", flush=True)
    p_r4_init = dict(p_p2_base, version="r4_discrete", use_utc_marginal=False)
    p_r4 = _load_or_train(
        "r4_discrete",
        lambda: train_physics_gp(tr2, p_r4_init, epochs=8, batch_size=64, lr=0.045, lml_weight=0.35, prior_reg=0.08, seed=204),
    )

    # --- Rung r5: Add exact continuous-UTC day-0 marginalization (rank-2/rank-3 Woodbury) + quasi-periodic ---
    print("\n=== Training r5_utc_qp (p2 + exact continuous-UTC day-0 marginalization + quasi-periodic GP) ===", flush=True)
    p_r5_init = dict(p_p2_base, version="r5_utc_qp", use_utc_marginal=True, use_quasi_periodic=True)
    p_r5 = _load_or_train(
        "r5_utc_qp",
        lambda: train_physics_gp(tr2, p_r5_init, epochs=8, batch_size=64, lr=0.045, lml_weight=0.35, prior_reg=0.08, seed=205),
    )

    # --- Rung r6: Physics ablation — exact continuous-UTC marginalization with rigid sinusoids (no QP) ---
    print("\n=== Training r6_utc_rigid (ablation on p2: continuous-UTC + rigid sinusoids, no quasi-periodic) ===", flush=True)
    p_r6_init = dict(p_p2_base, version="r6_utc_rigid", use_utc_marginal=True, use_quasi_periodic=False)
    p_r6 = _load_or_train(
        "r6_utc_rigid",
        lambda: train_physics_gp(tr2, p_r6_init, epochs=8, batch_size=64, lr=0.045, lml_weight=0.35, prior_reg=0.08, seed=206),
    )

    # Judge r4, r5, r6 first so r7/r8 build on the winning Physics-Kernel GP incumbent!
    new_rungs = [
        ("r4_discrete", "Physics p2 (dev-twin real NGL backdrops + recurrent ETS + spikes) + 1-5d GNSS blunder precision guard + quasi-periodic seasonal + scale-gated postseismic (discrete half-day step grid)", p_r4),
        ("r5_utc_qp", "Add exact continuous-UTC day-of-quake marginalization (rank-2/rank-3 Woodbury for partial rupture on day k) + quasi-periodic seasonal kernel on p2", p_r5),
        ("r6_utc_rigid", "Ablation on p2: keep exact continuous-UTC marginalization, disable quasi-periodic modulation (rigid annual/semi-annual sinusoids only)", p_r6),
    ]
    rung_param_map = {"r1": r1_p, "r2": r2_p, "r3": r3_p, "r4_discrete": p_r4, "r5_utc_qp": p_r5, "r6_utc_rigid": p_r6}

    for rid, desc, prm in new_rungs:
        ms2, _ = eval_gp(prm, *va2_args)
        md, _ = eval_gp(prm, *dev_args)
        all_logs["rungs"][rid] = {"val2": ms2, "dev": md, "change": desc}
        rung = ratchet.judge(rid, desc, sim=ms2["sim_score"], dev=pack_dev_dict(md), metrics=pack_row_metrics(ms2, md))
        print(
            f"  {rid:18s} | val2={ms2['sim_score']:.4f} (F1={ms2['macro_f1']:.3f} disp={ms2['disp_skill']:.3f} "
            f"FAR={ms2['seas_far']:.2f} sseR={ms2['sse_recall']:.2f}) | "
            f"DEV F1={md['macro_f1']:.3f} eqR={md['eq_recall']:.2f} sseR={md['sse_recall']:.2f} "
            f"FAR={md['seas_far']:.2f} eqH_MAE={md['eq_horiz_vec_mae_mm']:.2f}mm -> {rung.decision} ({rung.why})",
            flush=True,
        )

    # --- Rung r7: Inducing-point ARD RBF Sparse GP readout (class + disp scale) over 18 Physics-GP stats ---
    inc_id = ratchet.incumbent.id
    inc_params = rung_param_map[inc_id]
    print(f"\n=== Training r7_svgp (ARD RBF Sparse GP M_u=48 class+disp on top of {inc_id}) ===", flush=True)
    t0 = time.perf_counter()
    p_r7 = _load_or_train(
        "r7_svgp",
        lambda: dict(train_svgp_readout(tr2, inc_params, n_inducing=48, epochs=160, lr=0.03, rkhs_reg=5e-3, classify_only=False, seed=207), version="r7_svgp"),
    )
    ms7, _ = eval_gp(p_r7, *va2_args)
    md7, _ = eval_gp(p_r7, *dev_args)
    desc7 = f"Add ARD RBF inducing-point Sparse GP readout (M_u=48 over 18 Physics-GP sufficient statistics, class + displacement scale) on top of {inc_id}, trained strictly on train2"
    all_logs["rungs"]["r7_svgp"] = {"val2": ms7, "dev": md7, "change": desc7}
    rung7 = ratchet.judge("r7_svgp", desc7, sim=ms7["sim_score"], dev=pack_dev_dict(md7), metrics=pack_row_metrics(ms7, md7))
    print(
        f"  {'r7_svgp':18s} | val2={ms7['sim_score']:.4f} (F1={ms7['macro_f1']:.3f} disp={ms7['disp_skill']:.3f} "
        f"FAR={ms7['seas_far']:.2f} sseR={ms7['sse_recall']:.2f}) | "
        f"DEV F1={md7['macro_f1']:.3f} eqR={md7['eq_recall']:.2f} sseR={md7['sse_recall']:.2f} "
        f"FAR={md7['seas_far']:.2f} eqH_MAE={md7['eq_horiz_vec_mae_mm']:.2f}mm -> {rung7.decision} ({rung7.why}) [{time.perf_counter()-t0:.1f}s]",
        flush=True,
    )

    # --- Rung r8: Classification-only ARD RBF Sparse GP readout (preserves exact Physics-GP displacement!) ---
    inc_id2 = ratchet.incumbent.id
    inc_params2 = rung_param_map[inc_id2] if inc_id2 in rung_param_map else p_r7
    print(f"\n=== Training r8_svgp_cls (classification-only ARD RBF Sparse GP M_u=48 on top of {inc_id2}, exact Physics-GP displacement preserved) ===", flush=True)
    t0 = time.perf_counter()
    p_r8 = _load_or_train(
        "r8_svgp_cls",
        lambda: dict(train_svgp_readout(tr2, inc_params2, n_inducing=48, epochs=160, lr=0.03, rkhs_reg=5e-3, classify_only=True, seed=208), version="r8_svgp_cls"),
    )
    ms8, _ = eval_gp(p_r8, *va2_args)
    md8, _ = eval_gp(p_r8, *dev_args)
    desc8 = f"Ablation on {inc_id2}: classification-only ARD RBF Sparse GP readout (M_u=48, zero displacement distortion so exact Physics-GP linear-Gaussian Okada amplitudes remain untouched)"
    all_logs["rungs"]["r8_svgp_cls"] = {"val2": ms8, "dev": md8, "change": desc8}
    rung8 = ratchet.judge("r8_svgp_cls", desc8, sim=ms8["sim_score"], dev=pack_dev_dict(md8), metrics=pack_row_metrics(ms8, md8))
    print(
        f"  {'r8_svgp_cls':18s} | val2={ms8['sim_score']:.4f} (F1={ms8['macro_f1']:.3f} disp={ms8['disp_skill']:.3f} "
        f"FAR={ms8['seas_far']:.2f} sseR={ms8['sse_recall']:.2f}) | "
        f"DEV F1={md8['macro_f1']:.3f} eqR={md8['eq_recall']:.2f} sseR={md8['sse_recall']:.2f} "
        f"FAR={md8['seas_far']:.2f} eqH_MAE={md8['eq_horiz_vec_mae_mm']:.2f}mm -> {rung8.decision} ({rung8.why}) [{time.perf_counter()-t0:.1f}s]",
        flush=True,
    )

    # Mark final incumbent as released
    winner = ratchet.release()
    print(f"\n=== RATCHET WINNER: {winner.id} (val2={winner.sim:.4f}, dev={winner.dev}) ===")

    # Save ratchet.yaml with full metadata columns
    ladder_doc = ratchet.to_dict()
    ladder_doc["dev_gate"] = "Real dev (N=71): macro-F1 drops <= 0.02; eq horiz MAE rises <= max(12%, +0.50 mm); seasonal FAR rises <= +0.04"
    ladder_doc["frozen_sets"] = ["val1", "val2"]
    ladder_doc["columns_source"] = "Frozen simulated set (val2, N=750) and real dev (N=71); real exam never used to choose"
    ladder_doc["columns"] = [
        "Sim F1", "Sim Disp", "Sim SSE R", "Dev F1", "Dev SSE R", "Dev FAR", "Dev EQ MAE (mm)"
    ]
    ratchet_path = os.path.join(_MODEL_DIR, "ratchet.yaml")
    with open(ratchet_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"model": "gpsquake", "ladders": [ladder_doc]}, f, sort_keys=False, allow_unicode=True)
    print(f"Saved {ratchet_path}")

    with open(_P.work("rungs", "ratchet_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"winner": winner.id, **all_logs}, f, indent=2)


if __name__ == "__main__":
    main()
