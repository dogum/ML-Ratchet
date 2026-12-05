"""Dev Twin Test (p1 -> p2 diagnosis): compare real DEV windows (N=71) against p1 simulated twins
to discover genuine physical mismatches before designing physics p2 and rungs r4-r6.

NEVER reads exam data. Uses ONLY work/real_splits.npz (dev_* arrays) and work/rungs/r2.npz.
"""
from __future__ import annotations

import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

import _paths as _P
from gpsquake import CLASSES, load_weights, predict_single


def main():
    real = dict(np.load(_P.work("real_splits.npz")))
    va1 = dict(np.load(_P.work("banks", "val1.npz")))
    p_r2, _ = load_weights(_P.work("rungs", "r2.npz"))

    t_grid = real["t_grid"].astype(np.float64)
    y = real["dev_y"]
    s = real["dev_sig"]
    m = real["dev_mask"]
    lab = real["dev_label"]
    truth = real["dev_truth_mm"]
    meta = json.loads(str(real["dev_meta_json"]))

    preds = []
    for i in range(len(lab)):
        mk = m[i]
        preds.append(predict_single(t_grid[mk], y[i, mk], s[i, mk], p_r2))

    # 1. Confusion matrix on DEV
    cm = np.zeros((3, 3), dtype=int)
    for i, pr in enumerate(preds):
        cm[lab[i], pr["class_id"]] += 1
    print("=== r2 Confusion Matrix on DEV (rows=true [seas, eq, sse], cols=pred) ===")
    for r, cname in enumerate(CLASSES):
        print(f"  {cname:10s}: {cm[r].tolist()}")

    # 2. Inspect EVERY dev earthquake (n=21)
    print("\n=== DEV Earthquakes (Simeonof 2020 + Amatrice 2016) ===")
    post_ratios = []
    eq_gaps_near = []
    for i in range(len(lab)):
        if lab[i] != 1:
            continue
        pr = preds[i]
        mt = meta[i]
        th = float(np.hypot(truth[i, 0], truth[i, 1]))
        ph = float(np.hypot(pr["displacement_mm"][0], pr["displacement_mm"][1]))
        eh = float(np.hypot(pr["displacement_mm"][0] - truth[i, 0], pr["displacement_mm"][1] - truth[i, 1]))
        post_h = float(np.hypot(pr["postseismic_60d_mm"][0], pr["postseismic_60d_mm"][1]))
        if th >= 8.0:
            post_ratios.append(post_h / max(th, 1.0))
        # Count missing days in [-2, +5]
        near = (t_grid >= -2) & (t_grid <= 5)
        n_miss_near = int(np.sum(~m[i, near]))
        eq_gaps_near.append(n_miss_near)
        p = pr["probs"]
        print(
            f"  {mt['event']:13s} {mt['station']:4s} trueH={th:6.1f}mm predH={ph:6.1f}mm errH={eh:5.1f}mm "
            f"post60={post_h:5.1f}mm onset={pr['onset_day']:+5.1f}d miss[-2..5]={n_miss_near} "
            f"P=({p['seasonal']:.2f},{p['earthquake']:.2f},{p['slow_slip']:.2f}) -> {pr['label']}"
        )
    if post_ratios:
        print(f"  Earthquake post60/coseismic ratio (trueH>=8mm): median={np.median(post_ratios):.2f}, p90={np.percentile(post_ratios, 90):.2f}")
    print(f"  Earthquake missing days in [-2..+5]: frac>=1 is {np.mean(np.array(eq_gaps_near)>=1):.2f}, max={max(eq_gaps_near)}")

    # 3. Inspect EVERY dev Cascadia slow slip (n=25)
    print("\n=== DEV Cascadia Slow Slip (2010-2016 ETS) ===")
    sse_h_list, sse_onset_list, sse_tau_list = [], [], []
    for i in range(len(lab)):
        if lab[i] != 2:
            continue
        pr = preds[i]
        mt = meta[i]
        # Also get conditional SSE displacement even if classified seasonal
        p = pr["probs"]
        # Quick pre[-60..-15] vs post[+20..+60] detrended horizontal estimate
        mk = m[i]
        t_v = t_grid[mk]
        y_v = y[i, mk]
        u = t_v / 365.25
        H = np.column_stack([np.ones_like(u), u, np.cos(2*np.pi*u), np.sin(2*np.pi*u)])
        pre = t_v <= -25
        d_raw = []
        for c in range(2):
            b, _, _, _ = np.linalg.lstsq(H[pre], y_v[pre, c], rcond=None)
            res = y_v[:, c] - H @ b
            d_raw.append(float(np.median(res[(t_v >= 20) & (t_v <= 60)]) - np.median(res[(t_v >= -50) & (t_v <= -20)])))
        raw_h = float(np.hypot(d_raw[0], d_raw[1]))
        sse_h_list.append(raw_h)
        if p["slow_slip"] > 0.3:
            sse_onset_list.append(pr["onset_day"])
            sse_tau_list.append(pr["slow_slip_tau_days"])
        print(
            f"  {mt['event']:14s} {mt['station']:4s} dist={mt['dist_to_tremor_km']:4.1f}km "
            f"span={mt['span_p90_p10_days']:4.1f}d rawH={raw_h:5.1f}mm (E={d_raw[0]:+5.1f},N={d_raw[1]:+5.1f}) "
            f"lbf=(eq:{pr['log_bf']['earthquake']:+5.1f},sse:{pr['log_bf']['slow_slip']:+5.1f}) "
            f"onset={pr['onset_day']:+5.1f}d tau={pr['slow_slip_tau_days']:4.1f}d "
            f"P=({p['seasonal']:.2f},{p['earthquake']:.2f},{p['slow_slip']:.2f}) -> {pr['label']}"
        )
    print(f"  DEV SSE detrended rawH percentiles [10,25,50,75,90]: {[round(float(x),1) for x in np.percentile(sse_h_list,[10,25,50,75,90])]}")

    # 4. Inspect EVERY dev seasonal station (n=25)
    print("\n=== DEV Seasonal / Quiet Stations ===")
    ns_dev = []
    max_dev_spike = []
    for i in range(len(lab)):
        if lab[i] != 0:
            continue
        pr = preds[i]
        mt = meta[i]
        mk = m[i]
        ns_dev.append(pr["noise_scale"])
        # Measure max 1-day excursion vs neighbors
        yv = y[i, mk]
        sp = float(np.max(np.abs(yv[1:-1] - 0.5 * (yv[:-2] + yv[2:]))))
        max_dev_spike.append(sp)
        p = pr["probs"]
        flag = "  <-- FALSE ALARM" if pr["class_id"] != 0 else ""
        print(
            f"  {mt['station']:4s} {mt['event_date']} max1d={sp:5.1f}mm ns={[round(x,2) for x in pr['noise_scale']]} "
            f"lbf=(eq:{pr['log_bf']['earthquake']:+5.1f},sse:{pr['log_bf']['slow_slip']:+5.1f}) "
            f"P=({p['seasonal']:.2f},{p['earthquake']:.2f},{p['slow_slip']:.2f}) -> {pr['label']}{flag}"
        )

    # 5. Compare noise_scale & gap distribution: DEV vs val1 (p1)
    va_ns = []
    for i in range(150):
        mk = va1["mask"][i]
        pr = predict_single(t_grid[mk], va1["y"][i, mk], va1["sig"][i, mk], p_r2)
        va_ns.append(pr["noise_scale"])
    print("\n=== Noise Scale Comparison (r2 EB noise_scale median E,N,U) ===")
    print("  val1 (p1 real noise):", [round(float(x), 2) for x in np.median(va_ns, axis=0)])
    print("  dev  (all 71 real)  :", [round(float(x), 2) for x in np.median([pr["noise_scale"] for pr in preds], axis=0)])
    print("  dev  (seasonal 25)  :", [round(float(x), 2) for x in np.median(ns_dev, axis=0)])
    print("  dev  (max 1d spike p50/p90/max mm):", [round(float(x), 1) for x in np.percentile(max_dev_spike, [50, 90, 100])])


if __name__ == "__main__":
    main()
