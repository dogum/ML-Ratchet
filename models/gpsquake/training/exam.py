"""Calibrate error-bar widening on real dev ONLY, save release weights, export real exam examples,
and grade GPSQuake on the held-out real exam (N=258; first run N=257 before the Kamchatka join fix) beside classical & dumb baselines.

Usage:
    python3 models/gpsquake/training/exam.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(MODEL_DIR))

import _paths as _P
from baselines import predict_bevis_brown_wls, predict_dumb_zero, predict_pre_post_median
from gpsquake import CLASSES, load_weights, predict_single, save_weights
from metrics import evaluate_predictions


def _run_model(fn, t_grid, y, sig, mask):
    preds = []
    for i in range(len(y)):
        mk = mask[i]
        preds.append(fn(t_grid[mk], y[i, mk], sig[i, mk]))
    return preds


def fit_dev_widen(params: dict, real: dict, t_grid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit widen-only conformal error-bar multipliers per component strictly on dev earthquakes (n=21).

    Uses finite-sample conformal quantile ceil((n+1)*0.6827)/n on nonzero dev earthquake residuals
    (excluding seasonal windows where displacement collapses near zero and would under-calibrate).
    Verifies leave-one-out coverage on dev earthquakes before locking.
    """
    p_unw = dict(params)
    p_unw["widen_mm"] = np.ones(3, dtype=np.float64)

    dev_y, dev_sig, dev_mask = real["dev_y"], real["dev_sig"], real["dev_mask"]
    dev_lbl, dev_tr, dev_ht = real["dev_label"], real["dev_truth_mm"], real["dev_has_truth"]

    eq_idx = np.where((dev_lbl == 1) & dev_ht)[0]
    n_eq = len(eq_idx)
    z_raw = np.zeros((n_eq, 3), dtype=np.float64)
    for k, i in enumerate(eq_idx):
        mk = dev_mask[i]
        r = predict_single(t_grid[mk], dev_y[i, mk], dev_sig[i, mk], p_unw, return_curves=False)
        d = np.asarray(r["displacement_mm"], dtype=np.float64)
        s = np.maximum(np.asarray(r["displacement_sigma_mm"], dtype=np.float64), 1e-6)
        z_raw[k] = np.abs(d - dev_tr[i]) / s

    alpha = 0.6827
    # Finite-sample split-conformal quantile rank k = ceil((n+1)*alpha)
    k_rank = min(n_eq, int(math.ceil((n_eq + 1) * alpha)))
    widen = np.ones(3, dtype=np.float64)
    loo_cov = np.zeros(3, dtype=np.float64)

    for c in range(3):
        zs = np.sort(z_raw[:, c])
        q = float(zs[k_rank - 1])
        widen[c] = max(1.0, round(q, 3))

        # Leave-one-out check on the n_eq dev earthquakes
        hits = 0
        k_loo = min(n_eq - 1, int(math.ceil(n_eq * alpha)))
        for j in range(n_eq):
            other = np.sort(np.delete(z_raw[:, c], j))
            w_j = max(1.0, float(other[k_loo - 1]))
            if z_raw[j, c] <= w_j:
                hits += 1
        loo_cov[c] = hits / n_eq

    diag = {
        "n_dev_eq": int(n_eq),
        "raw_dev_eq_cov_enu": [round(float(np.mean(z_raw[:, c] <= 1.0)), 4) for c in range(3)],
        "widen_mm": [round(float(w), 3) for w in widen],
        "loo_dev_eq_cov_enu": [round(float(v), 4) for v in loo_cov],
        "loo_dev_eq_cov_pooled": round(float(np.mean(loo_cov)), 4),
    }
    return widen, diag


def bootstrap_ci(values_fn, n: int, n_boot: int = 1000, seed: int = 20261205) -> list[float]:
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val = values_fn(idx)
        if np.isfinite(val):
            stats.append(float(val))
    if not stats:
        return [float("nan"), float("nan")]
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def detailed_exam_metrics(preds: list[dict], real: dict, exam_meta: list[dict]) -> dict:
    lbl = real["exam_label"]
    tr = real["exam_truth_mm"]
    ht = real["exam_has_truth"]
    ev = np.array([m["event"] for m in exam_meta])
    n = len(lbl)

    m = evaluate_predictions(preds, lbl, tr, ht)

    pred_cls = np.array([p["class_id"] for p in preds], dtype=np.int64)
    probs = np.array(
        [[p["probs"]["seasonal"], p["probs"]["earthquake"], p["probs"]["slow_slip"]] for p in preds],
        dtype=np.float64,
    )
    disp = np.array([p["displacement_mm"] for p in preds], dtype=np.float64)
    sig = np.array([p["displacement_sigma_mm"] for p in preds], dtype=np.float64)
    h_pred = np.hypot(disp[:, 0], disp[:, 1])
    h_sig = np.array([
        p.get("horiz_sigma_mm", float(np.hypot(p["displacement_sigma_mm"][0], p["displacement_sigma_mm"][1]) / np.sqrt(2.0)))
        for p in preds
    ], dtype=np.float64)
    h_true = np.hypot(tr[:, 0], tr[:, 1])

    # Per-stratum metrics
    noto_m = (lbl == 1) & ht & (ev == "noto_2024")
    kam_m = (lbl == 1) & ht & (ev == "kamchatka_2025")
    eq_m = (lbl == 1) & ht
    eq_u_m = eq_m & np.isfinite(tr[:, 2])
    eq_sm = eq_m & (h_true < 20.0)
    eq_lg = eq_m & (h_true >= 20.0)
    sse_m = lbl == 2
    seas_m = lbl == 0

    def _h_vec_mae(mask):
        if not np.any(mask):
            return float("nan")
        return float(np.mean(np.hypot(disp[mask, 0] - tr[mask, 0], disp[mask, 1] - tr[mask, 1])))

    def _h_vec_med(mask):
        if not np.any(mask):
            return float("nan")
        return float(np.median(np.hypot(disp[mask, 0] - tr[mask, 0], disp[mask, 1] - tr[mask, 1])))

    def _up_mae(mask):
        mm = mask & np.isfinite(tr[:, 2])
        if not np.any(mm):
            return float("nan")
        return float(np.mean(np.abs(disp[mm, 2] - tr[mm, 2])))

    def _up_med(mask):
        mm = mask & np.isfinite(tr[:, 2])
        if not np.any(mm):
            return float("nan")
        return float(np.median(np.abs(disp[mm, 2] - tr[mm, 2])))

    def _h_mag_mae(mask):
        if not np.any(mask):
            return float("nan")
        return float(np.mean(np.abs(h_pred[mask] - h_true[mask])))

    def _cov_enu(mask):
        if not np.any(mask):
            return [float("nan")] * 4
        fin = np.isfinite(tr[mask])
        ok = np.abs(disp[mask] - tr[mask]) <= sig[mask]
        vals = [round(float(np.mean(ok[fin[:, c], c])), 4) if np.any(fin[:, c]) else float("nan") for c in range(3)]
        vals.append(round(float(np.mean(ok[fin])), 4) if np.any(fin) else float("nan"))
        return vals

    # Bootstrap 95% CIs on headline metrics
    def _macro_f1_on(idx):
        f1s = []
        for c in range(3):
            tp = int(np.sum((pred_cls[idx] == c) & (lbl[idx] == c)))
            fp = int(np.sum((pred_cls[idx] == c) & (lbl[idx] != c)))
            fn = int(np.sum((pred_cls[idx] != c) & (lbl[idx] == c)))
            pr = tp / max(tp + fp, 1)
            rc = tp / max(tp + fn, 1)
            f1s.append(2 * pr * rc / max(pr + rc, 1e-12))
        return float(np.mean(f1s))

    y_oh = np.eye(3, dtype=np.float64)[lbl]
    brier_per = np.sum((probs - y_oh) ** 2, axis=1)

    eq_indices = np.where(eq_m)[0]
    eq_u_indices = np.where(eq_u_m)[0]
    sse_indices = np.where(sse_m)[0]
    seas_indices = np.where(seas_m)[0]
    eq_herr = np.hypot(disp[eq_indices, 0] - tr[eq_indices, 0], disp[eq_indices, 1] - tr[eq_indices, 1])
    eq_uerr = np.abs(disp[eq_u_indices, 2] - tr[eq_u_indices, 2])
    seas_herr = np.hypot(disp[seas_indices, 0], disp[seas_indices, 1])

    eq_cov_h = float(np.mean(np.abs(h_pred[eq_m] - h_true[eq_m]) <= h_sig[eq_m]))

    return {
        **m,
        "brier_ci": bootstrap_ci(lambda idx: float(np.mean(brier_per[idx])), n),
        "macro_f1_ci": bootstrap_ci(_macro_f1_on, n),
        "eq_recall_ci": bootstrap_ci(lambda idx: float(np.mean(pred_cls[eq_indices[idx]] == 1)), len(eq_indices)),
        "sse_recall_ci": bootstrap_ci(lambda idx: float(np.mean(pred_cls[sse_indices[idx]] == 2)), len(sse_indices)),
        "seas_far_ci": bootstrap_ci(lambda idx: float(np.mean(pred_cls[seas_indices[idx]] != 0)), len(seas_indices)),
        "eq_horiz_vec_mae_ci": bootstrap_ci(lambda idx: float(np.mean(eq_herr[idx])), len(eq_indices)),
        "eq_horiz_vec_med_mm": round(_h_vec_med(eq_m), 3),
        "eq_horiz_vec_med_ci": bootstrap_ci(lambda idx: float(np.median(eq_herr[idx])), len(eq_indices)),
        "eq_up_mae_mm": round(_up_mae(eq_m), 3),
        "eq_up_med_mm": round(_up_med(eq_m), 3),
        "eq_up_mae_ci": bootstrap_ci(lambda idx: float(np.mean(eq_uerr[idx])), len(eq_u_indices)),
        "eq_up_med_ci": bootstrap_ci(lambda idx: float(np.median(eq_uerr[idx])), len(eq_u_indices)),
        "seas_horiz_mae_mm": round(float(np.mean(seas_herr)), 3),
        "seas_horiz_med_mm": round(float(np.median(seas_herr)), 3),
        "seas_horiz_p90_mm": round(float(np.percentile(seas_herr, 90)), 3),
        "seas_horiz_mae_ci": bootstrap_ci(lambda idx: float(np.mean(seas_herr[idx])), len(seas_indices)),
        "strata": {
            "noto_2024": {
                "n": int(np.sum(noto_m)),
                "recall": round(float(np.mean(pred_cls[noto_m] == 1)), 4),
                "horiz_vec_mae_mm": round(_h_vec_mae(noto_m), 3),
                "horiz_vec_med_mm": round(_h_vec_med(noto_m), 3),
                "horiz_mag_mae_mm": round(_h_mag_mae(noto_m), 3),
                "up_mae_mm": round(_up_mae(noto_m), 3),
                "up_med_mm": round(_up_med(noto_m), 3),
                "cov_enu_pooled": _cov_enu(noto_m),
            },
            "kamchatka_2025": {
                "n": int(np.sum(kam_m)),
                "recall": round(float(np.mean(pred_cls[kam_m] == 1)), 4),
                "horiz_vec_mae_mm": round(_h_vec_mae(kam_m), 3),
                "horiz_vec_med_mm": round(_h_vec_med(kam_m), 3),
                "horiz_mag_mae_mm": round(_h_mag_mae(kam_m), 3),
                "up_mae_mm": round(_up_mae(kam_m), 3),
                "up_med_mm": round(_up_med(kam_m), 3),
                "cov_enu_pooled": _cov_enu(kam_m),
            },
            "eq_small_lt20mm": {
                "n": int(np.sum(eq_sm)),
                "recall": round(float(np.mean(pred_cls[eq_sm] == 1)), 4),
                "horiz_vec_mae_mm": round(_h_vec_mae(eq_sm), 3),
                "horiz_vec_med_mm": round(_h_vec_med(eq_sm), 3),
            },
            "eq_large_ge20mm": {
                "n": int(np.sum(eq_lg)),
                "recall": round(float(np.mean(pred_cls[eq_lg] == 1)), 4),
                "horiz_vec_mae_mm": round(_h_vec_mae(eq_lg), 3),
                "horiz_vec_med_mm": round(_h_vec_med(eq_lg), 3),
            },
            "cascadia_ets_2017_2024": {
                "n": int(np.sum(sse_m)),
                "recall": round(float(np.mean(pred_cls[sse_m] == 2)), 4),
                "called_eq": int(np.sum(pred_cls[sse_m] == 1)),
                "called_sse": int(np.sum(pred_cls[sse_m] == 2)),
                "called_seas": int(np.sum(pred_cls[sse_m] == 0)),
                "median_pred_horiz_mm": round(float(np.median(h_pred[sse_m])), 2),
            },
            "seasonal_quiet": {
                "n": int(np.sum(seas_m)),
                "far": round(float(np.mean(pred_cls[seas_m] != 0)), 4),
                "called_eq": int(np.sum(pred_cls[seas_m] == 1)),
                "called_sse": int(np.sum(pred_cls[seas_m] == 2)),
                "horiz_mae_mm": round(float(np.mean(seas_herr)), 3),
                "horiz_med_mm": round(float(np.median(seas_herr)), 3),
                "horiz_p90_mm": round(float(np.percentile(seas_herr, 90)), 3),
                "cov_enu_pooled": _cov_enu(seas_m),
            },
        },
        "coverage": {
            "eq_enu_pooled": _cov_enu(eq_m),
            "eq_horiz_mag": round(eq_cov_h, 4),
            "seas_enu_pooled": _cov_enu(seas_m),
        },
    }


def export_examples(real: dict, exam_meta: list[dict], t_grid: np.ndarray) -> None:
    """Export 6 fixed-seed stratified real held-out exam stations into models/gpsquake/examples/."""
    lbl = real["exam_label"]
    ev = np.array([m["event"] for m in exam_meta])
    st = np.array([m["station"] for m in exam_meta])
    dt = np.array([m["event_date"] for m in exam_meta])
    tr = real["exam_truth_mm"]
    ht = real["exam_has_truth"]
    y = real["exam_y"]
    sig = real["exam_sig"]
    mask = real["exam_mask"]
    h_true = np.hypot(tr[:, 0], tr[:, 1])

    # Fixed-seed stratified draw across exam classes/events (no cherry-picking by model score!)
    noto_lg = np.where((ev == "noto_2024") & (h_true >= 80.0) & (h_true <= 400.0))[0]
    noto_md = np.where((ev == "noto_2024") & (h_true >= 12.0) & (h_true < 50.0))[0]
    kam_all = np.where(ev == "kamchatka_2025")[0]
    sse_all = np.where(lbl == 2)[0]
    seas_all = np.where(lbl == 0)[0]

    rng2 = np.random.default_rng(20261205)
    i_nlg = int(rng2.choice(noto_lg))
    i_nmd = int(rng2.choice(noto_md))
    i_kam = int(rng2.choice(kam_all))
    sse_draw = rng2.choice(sse_all, size=min(10, len(sse_all)), replace=False)
    i_sse1 = int(sse_draw[0])
    i_sse2 = int(next(i for i in sse_draw[1:] if st[i] != st[i_sse1]))
    i_sea = int(rng2.choice(seas_all))

    picks = [
        ("noto_near", i_nlg),
        ("noto_mid", i_nmd),
        ("kamchatka", i_kam),
        ("cascadia_ets_1", i_sse1),
        ("cascadia_ets_2", i_sse2),
        ("seasonal_quiet", i_sea),
    ]

    ex_dir = MODEL_DIR / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meta_list = []

    EVENT_INFO = {
        "noto_2024": ("Noto M7.5", "Zenodo 15479300 (CC BY 4.0)"),
        "kamchatka_2025": ("Kamchatka M8.8", "Zenodo 20129865 (CC BY 4.0)"),
    }

    for k, (tag, idx) in enumerate(picks):
        mk = mask[idx]
        t_k = t_grid[mk].astype(np.float32)
        y_k = y[idx, mk].astype(np.float32)
        s_k = sig[idx, mk].astype(np.float32)
        arrays[f"e{k}_t"] = t_k
        arrays[f"e{k}_y"] = y_k
        arrays[f"e{k}_sig"] = s_k

        cid = int(lbl[idx])
        ev_raw = str(ev[idx])
        sta = str(st[idx])
        edate = str(dt[idx])
        has_t = bool(ht[idx])
        t_mm = [round(float(v), 2) if np.isfinite(v) else None for v in tr[idx]] if has_t else None
        t_h = round(float(h_true[idx]), 2) if (has_t and np.isfinite(h_true[idx])) else None

        if cid == 1:
            ev_name, src = EVENT_INFO.get(ev_raw, (ev_raw, "Zenodo CC BY 4.0"))
            t_lbl = f"Earthquake ({t_h:.1f} mm horiz)"
            note = f"Held-out {ev_name} earthquake at NGL station {sta}; independent truth from {src}."
        elif cid == 2:
            ev_name = f"Cascadia ETS {edate[:4]}"
            src = "PNSN Tremor (Zenodo 24205435)"
            t_lbl = "Slow-slip ETS (PNSN tremor)"
            note = f"Held-out Cascadia ETS episode centered on {edate} at station {sta} (2017-2024 exam split)."
        else:
            ev_name = "Quiet seasonal"
            src = "NGL step-free quiet station"
            t_lbl = "Seasonal / noise only (0.0 mm)"
            note = f"Held-out step-free NGL global station {sta} centered on {edate} (no cataloged earthquake or equipment step)."

        meta_list.append({
            "idx": k,
            "id": f"{tag}_{sta}",
            "station": sta,
            "event": ev_name,
            "event_date": edate,
            "class_id": cid,
            "truth_label": t_lbl,
            "truth_mm": t_mm,
            "truth_horiz_mm": t_h,
            "has_truth": has_t,
            "n_obs": int(len(t_k)),
            "source": src,
            "note": note,
        })

    np.savez_compressed(ex_dir / "examples.npz", **arrays)
    (ex_dir / "examples.json").write_text(
        json.dumps({"seed": 20261205, "examples": meta_list}, indent=2), encoding="utf-8"
    )
    readme_lines = [
        "# GPSQuake real exam examples",
        "",
        "Six held-out real daily GNSS windows drawn by fixed seed (`20261205`) from the",
        "exam split (never used for training or model selection):",
        "",
        "| # | ID | Station | Episode | Truth | Source |",
        "|---|---|---|---|---|---|",
    ]
    for m in meta_list:
        readme_lines.append(
            f"| {m['idx']} | `{m['id']}` | `{m['station']}` | {m['event']} ({m['event_date']}) | {m['truth_label']} | {m['source']} |"
        )
    readme_lines += [
        "",
        "Daily ENU time series come from the Nevada Geodetic Laboratory (NGL) IGS20 archive",
        "(Blewitt, Hammond & Kreemer, 2018, *EOS* 99, doi:10.1029/2018EO104623).",
        "Independent coseismic displacement truth comes from CC BY 4.0 Zenodo records",
        "15479300 (Noto 2024) and 20129865 (Kamchatka 2025); Cascadia ETS timing comes from",
        "the PNSN tremor catalog (Zenodo 24205435, CC BY 4.0).",
        "",
    ]
    (ex_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    print(f"Exported 6 real exam examples to {ex_dir}")


def main():
    ratchet_doc = yaml.safe_load((MODEL_DIR / "ratchet.yaml").read_text(encoding="utf-8"))
    released = [
        r for lad in ratchet_doc["ladders"] for r in lad["rungs"] if r.get("decision") == "released"
    ]
    assert len(released) == 1, f"Expected exactly 1 released rung in ratchet.yaml, got {released}"
    winner_id = released[0]["id"]
    print(f"=== Loading released ratchet winner: {winner_id} ===", flush=True)

    win_path = _P.work("rungs", f"{winner_id}.npz")
    win_params, win_meta = load_weights(win_path)

    real = dict(np.load(_P.work("real_splits.npz")))
    exam_meta = json.loads(str(real["exam_meta_json"]))
    t_grid = real["t_grid"].astype(np.float64)

    # Step 1: Fit widen-only error-bar multipliers strictly on dev earthquakes
    widen_mm, cal_diag = fit_dev_widen(win_params, real, t_grid)
    print(f"Dev earthquake conformal widening: {json.dumps(cal_diag)}", flush=True)

    final_params = dict(win_params)
    final_params["widen_mm"] = widen_mm
    final_params["version"] = "1.0"
    final_meta = {
        "version": "1.0",
        "winner_rung": winner_id,
        "dev_calibration": cal_diag,
    }
    weights_out = MODEL_DIR / "gpsquake_weights.npz"
    save_weights(str(weights_out), final_params, final_meta)
    print(f"Saved final release weights to {weights_out} ({weights_out.stat().st_size / 1024:.1f} KB)", flush=True)

    # Step 2: Export 6 fixed-seed real exam examples
    export_examples(real, exam_meta, t_grid)

    # Step 3: ONE-SHOT REAL EXAM
    ex_y, ex_sig, ex_mask = real["exam_y"], real["exam_sig"], real["exam_mask"]
    print(f"\n=== ONE-SHOT HELD-OUT REAL EXAM (N = {len(ex_y)}: coordinate-verified) ===", flush=True)

    t0 = time.perf_counter()
    preds_gq = _run_model(lambda t, y, s: predict_single(t, y, s, final_params, return_curves=False), t_grid, ex_y, ex_sig, ex_mask)
    dt_gq = time.perf_counter() - t0
    preds_wls = _run_model(predict_bevis_brown_wls, t_grid, ex_y, ex_sig, ex_mask)
    preds_med = _run_model(predict_pre_post_median, t_grid, ex_y, ex_sig, ex_mask)
    preds_zero = _run_model(predict_dumb_zero, t_grid, ex_y, ex_sig, ex_mask)

    results = {}
    for name, pr in [
        ("gpsquake", preds_gq),
        ("bevis_brown_wls", preds_wls),
        ("pre_post_median", preds_med),
        ("dumb_zero", preds_zero),
    ]:
        res = detailed_exam_metrics(pr, real, exam_meta)
        results[name] = res
        print(
            f"  {name:16s} | F1={res['macro_f1']:.3f} {res['macro_f1_ci']} | Brier={res['brier']:.4f} | "
            f"eqR={res['eq_recall']:.3f} sseR={res['sse_recall']:.3f} FAR={res['seas_far']:.3f} | "
            f"eqH_med={res['eq_horiz_vec_med_mm']:.2f}mm (MAE={res['eq_horiz_vec_mae_mm']:.2f}mm) "
            f"eqU_med={res['eq_up_med_mm']:.2f}mm (MAE={res['eq_up_mae_mm']:.2f}mm) "
            f"seasH_med={res['seas_horiz_med_mm']:.2f}mm (p90={res['seas_horiz_p90_mm']:.2f}mm) | "
            f"covEQ={res['coverage']['eq_enu_pooled']}",
            flush=True,
        )

    print(f"\nGPSQuake inference speed: {dt_gq / len(ex_y) * 1000:.2f} ms/station ({dt_gq:.2f} s total for {len(ex_y)} stations)")
    print("\nStrata breakdown (GPSQuake):")
    print(json.dumps(results["gpsquake"]["strata"], indent=2))
    print("\nCoverage breakdown (GPSQuake):")
    print(json.dumps(results["gpsquake"]["coverage"], indent=2))

    # Persist full raw exam log in git (models/gpsquake/training/logs/exam.json)
    log_dir = HERE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    exam_log = {
        "date": "2026-12-05",
        "version": "1.0",
        "winner_rung": winner_id,
        "n_exam": int(len(ex_y)),
        "ms_per_station": round(dt_gq / len(ex_y) * 1000.0, 2),
        "dev_calibration": cal_diag,
        "results": results,
    }
    (log_dir / "exam.json").write_text(json.dumps(exam_log, indent=2), encoding="utf-8")
    print(f"Wrote {log_dir / 'exam.json'}")


if __name__ == "__main__":
    main()
