"""Phase 1 of the GPSQuake ML Ratchet:
  - r1: Textbook rigid-sinusoid + white-noise GP (trained on p1_synth)
  - r2: Colored GNSS noise (Matérn-1/2 flicker + Matérn-3/2 RW) + EB pre-event noise scale
        + rank-2 Woodbury coseismic+postseismic GP (trained on p1_synth)
  - r3: Quasi-periodic seasonal kernel + trained on p1 signals laid into REAL quiet NGL noise (train1)
Scores every rung and classical baselines on frozen val1 and real dev (NEVER touches exam).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

import _paths as _P
from baselines import predict_bevis_brown_wls, predict_dumb_zero, predict_pre_post_median
from gp_torch import train_physics_gp
from gpsquake import default_textbook_params, predict_single, save_weights
from metrics import evaluate_predictions


def eval_gp_on_bank(params: dict, t_grid: np.ndarray, y, sig, mask, label, truth_mm, has_truth=None):
    preds = []
    for i in range(len(label)):
        mk = mask[i]
        preds.append(predict_single(t_grid[mk], y[i, mk], sig[i, mk], params, return_curves=False))
    return evaluate_predictions(preds, label, truth_mm, has_truth), preds


def eval_fn_on_bank(fn, t_grid: np.ndarray, y, sig, mask, label, truth_mm, has_truth=None):
    preds = []
    for i in range(len(label)):
        mk = mask[i]
        preds.append(fn(t_grid[mk], y[i, mk], sig[i, mk]))
    return evaluate_predictions(preds, label, truth_mm, has_truth), preds


def fmt_row(name: str, m_sim: dict, m_dev: dict) -> str:
    return (
        f"{name:18s} | val1={m_sim['sim_score']:.4f} (F1={m_sim['macro_f1']:.3f} disp={m_sim['disp_skill']:.3f} "
        f"FAR={m_sim['seas_far']:.2f} sseR={m_sim['sse_recall']:.2f}) | "
        f"DEV F1={m_dev['macro_f1']:.3f} acc={m_dev['acc']:.3f} eqR={m_dev['eq_recall']:.2f} "
        f"sseR={m_dev['sse_recall']:.2f} FAR={m_dev['seas_far']:.2f} "
        f"eqH_MAE={m_dev.get('eq_horiz_vec_mae_mm', 0):.2f}mm seasH={m_dev.get('seas_horiz_mae_mm', 0):.2f}mm"
    )


def main():
    tr_syn = dict(np.load(_P.work("banks", "train1_synth.npz")))
    tr1 = dict(np.load(_P.work("banks", "train1.npz")))
    va1 = dict(np.load(_P.work("banks", "val1.npz")))
    real = dict(np.load(_P.work("real_splits.npz")))

    t_grid = va1["t_grid"].astype(np.float64)
    dev_args = (
        t_grid, real["dev_y"], real["dev_sig"], real["dev_mask"],
        real["dev_label"], real["dev_truth_mm"], real["dev_has_truth"],
    )
    va1_args = (
        t_grid, va1["y"], va1["sig"], va1["mask"],
        va1["label"], va1["truth_mm"], None,
    )

    results = {}

    # Baselines on val1 & dev
    print("=== Evaluating Classical & Dumb Baselines on val1 and dev ===", flush=True)
    for bname, bfn in [
        ("bevis_brown_wls", predict_bevis_brown_wls),
        ("pre_post_median", predict_pre_post_median),
        ("dumb_zero", predict_dumb_zero),
    ]:
        t0 = time.perf_counter()
        ms, _ = eval_fn_on_bank(bfn, *va1_args)
        md, _ = eval_fn_on_bank(bfn, *dev_args)
        results[bname] = {"val1": ms, "dev": md}
        print(fmt_row(bname, ms, md) + f"  [{time.perf_counter()-t0:.1f}s]", flush=True)

    # Rung 1: Textbook rigid-sinusoid + white-noise GP on p1_synth
    print("\n=== Training r1 (textbook white + rigid sinusoid GP on p1_synth) ===", flush=True)
    p_r1_init = default_textbook_params()
    p_r1_init.update(
        version="r1",
        use_colored_kernel=False,
        use_quasi_periodic=False,
        use_eb_noise_scale=False,
        use_postseismic=False,
        use_spike_guard=False,
    )
    p_r1 = train_physics_gp(tr_syn, p_r1_init, epochs=5, batch_size=48, lr=0.06, lml_weight=0.25, seed=101)
    save_weights(_P.work("rungs", "r1.npz", mkdir=True), p_r1, {"rung": "r1"})
    ms1, _ = eval_gp_on_bank(p_r1, *va1_args)
    md1, _ = eval_gp_on_bank(p_r1, *dev_args)
    results["r1"] = {"val1": ms1, "dev": md1}
    print(fmt_row("r1_textbook", ms1, md1), flush=True)

    # Rung 2: Colored GNSS noise + EB pre-event noise scaling + rank-2 Woodbury postseismic on p1_synth
    print("\n=== Training r2 (colored noise + EB scale + postseismic GP on p1_synth) ===", flush=True)
    p_r2_init = default_textbook_params()
    p_r2_init.update(
        version="r2",
        use_colored_kernel=True,
        use_quasi_periodic=False,
        use_eb_noise_scale=True,
        use_postseismic=True,
        use_spike_guard=False,
    )
    p_r2 = train_physics_gp(tr_syn, p_r2_init, epochs=6, batch_size=48, lr=0.06, lml_weight=0.25, seed=102)
    save_weights(_P.work("rungs", "r2.npz", mkdir=True), p_r2, {"rung": "r2"})
    ms2, _ = eval_gp_on_bank(p_r2, *va1_args)
    md2, _ = eval_gp_on_bank(p_r2, *dev_args)
    results["r2"] = {"val1": ms2, "dev": md2}
    print(fmt_row("r2_colored_syn", ms2, md2), flush=True)

    # Rung 3: Quasi-periodic seasonal kernel + real quiet NGL noise bank (train1)
    print("\n=== Training r3 (quasi-periodic seasonal + real NGL noise bank train1) ===", flush=True)
    p_r3_init = dict(p_r2)
    p_r3_init.update(
        version="r3",
        use_colored_kernel=True,
        use_quasi_periodic=True,
        use_eb_noise_scale=True,
        use_postseismic=True,
        use_spike_guard=False,
    )
    p_r3 = train_physics_gp(tr1, p_r3_init, epochs=6, batch_size=48, lr=0.05, lml_weight=0.25, seed=103)
    save_weights(_P.work("rungs", "r3.npz", mkdir=True), p_r3, {"rung": "r3"})
    ms3, _ = eval_gp_on_bank(p_r3, *va1_args)
    md3, _ = eval_gp_on_bank(p_r3, *dev_args)
    results["r3"] = {"val1": ms3, "dev": md3}
    print(fmt_row("r3_realnoise_qp", ms3, md3), flush=True)

    with open(_P.work("rungs", "phase1_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved work/rungs/phase1_results.json")


if __name__ == "__main__":
    main()
