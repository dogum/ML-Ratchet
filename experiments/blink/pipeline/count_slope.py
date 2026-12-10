"""Slope of the cumulative brightness count, N(<m) ∝ 10^(alpha m), corrected for completeness detector by detector.

Usage (from experiments/blink): python -I pipeline/count_slope.py [--out results/count_slope.json]

Magnitudes: each object's F146 total AB magnitude from results/photometry_check.json (aperture photometry on a stack
whose template leaves the object out, the detector's own zero point). The search's own magnitudes miss light (its
median template keeps part of each mover's light, its 4-sigma clip caps bright cores) and used one zero point, 26.977,
for every detector; they are not used here.

Completeness: 300 movers planted on WFI07 (results/run1/completeness.json), in planted magnitude on the 26.977 scale.
Three steps put it on the real objects' scale, detector by detector:
  1. plants read b_plant mag faint in the search (results/run1/plant_photometry.json), real objects b_real; detection
     depends only on the measured signal, so a real object is found as often as a plant (b_plant - b_real) brighter
     in true flux;
  2. WFI07's zero point (results/zeropoints.json) turns planted magnitude into AB;
  3. another detector reaches deeper or shallower by its zero point minus 2.5 log10 of its per-pixel noise in DN/s,
     both relative to WFI07 (median err of its F146 frames, results/run2/<det>/f146_meta.json).

Fit: maximum likelihood. An object on detector d has density eta_d(m) 10^(alpha m); the normalisation sums the 18
detectors (equal areas). 1-sigma interval where the log likelihood is within 0.5 of its peak. Several magnitude
ranges are reported, because with ~100 objects the answer can move.
"""
import argparse, json, math, os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/count_slope.json"); a = ap.parse_args()
PH = json.load(open(f"{root}/results/photometry_check.json")); PL = json.load(open(f"{root}/results/run1/plant_photometry.json"))
ZP = json.load(open(f"{root}/results/zeropoints.json")); ZP0 = 26.977
objs = [o for o in PH["objects"] if isinstance(o["id"], int) and o.get("mag_total")]
mags = np.array([o["mag_total"] for o in objs]); dets = [o["det"] for o in objs]
ms = np.array([o["mag_search"] for o in objs]); off = np.array([o["offset"] for o in objs])
core = (ms >= 26.8) & (ms < 27.8)                                  # past the clipping, before the noise selects
b_real = float(np.median(off[core])); b_plant = PL["offset_core_median"]; shift = b_plant - b_real

err = {}
for d in range(1, 19):
    det = f"wfi{d:02d}"; f = f"{root}/results/run1/f146_wfi07_meta.json" if det == "wfi07" else f"{root}/results/run2/{det}/f146_meta.json"
    err[det] = float(np.median([fr["err_med"] for fr in json.load(open(f))["frames"]]))
depth = {det: (ZP[det]["F146"]["zp"] - ZP["wfi07"]["F146"]["zp"]) - 2.5 * math.log10(err[det] / err["wfi07"]) for det in err}

comp = json.load(open(f"{root}/results/run1/completeness.json"))
cm, cf = np.array([b[0] for b in comp["bins"]]), np.array([b[2] for b in comp["bins"]])
eta_plant = lambda m: np.interp(m, np.r_[25.0, cm], np.r_[1.0, cf], left=1.0, right=0.0)
to_ab = shift + (ZP["wfi07"]["F146"]["zp"] - ZP0)                 # planted magnitude on WFI07 -> real objects' AB
eta = lambda m, det: eta_plant(m - to_ab - depth[det])
m50_07 = comp["m50"] + to_ab
m50 = {det: round(m50_07 + depth[det], 2) for det in depth}


def fit(m1, m2):
    sel = (mags >= m1) & (mags < m2); m = mags[sel]; dd = [d for d, s_ in zip(dets, sel) if s_]
    al = np.arange(0.0, 2.0005, 0.001); g = np.arange(m1, m2, 0.002) + 0.001
    w = sum(eta(g, det) for det in depth)                          # all 18 detectors, equal areas
    norm = np.array([np.log(np.sum(w * 10 ** (x * (g - m2))) * 0.002) for x in al])      # 10^(alpha (m - m2)) keeps it finite
    le = np.log(np.maximum(np.array([float(eta(mi, di)) for mi, di in zip(m, dd)]), 1e-12)).sum()
    ll = np.array([le + x * np.log(10) * np.sum(m - m2) for x in al]) - len(m) * norm
    k = int(np.argmax(ll)); ok = al[ll >= ll[k] - 0.5]
    return dict(range=[m1, m2], n=int(len(m)), alpha=round(float(al[k]), 3), lo=round(float(ok.min()), 3), hi=round(float(ok.max()), 3))


main = fit(23.5, 28.4)
others = [fit(*r) for r in ((23.5, 27.6), (24.5, 28.4), (25.5, 28.4), (26.0, 28.4))]
md = float(np.median(list(m50.values())))
out = dict(note="cumulative F146 count slope in total AB magnitudes, completeness-corrected maximum likelihood, per detector",
           b_real=round(b_real, 3), b_real_n=int(core.sum()), b_plant=b_plant, completeness_shift=round(shift, 3),
           planted_to_ab_wfi07=round(to_ab, 3), m50_plant=round(comp["m50"], 2), m50_wfi07=round(m50_07, 2), m50_field_median=round(md, 2),
           m50_range=[min(m50.values()), max(m50.values())], m50_by_detector=m50, depth_vs_wfi07=({k: round(v, 3) for k, v in depth.items()}),
           mag_range=[round(float(mags.min()), 2), round(float(mags.max()), 2)], main=main, other_ranges=others,
           context=dict(jwst_alpha=0.29, jwst_ref="Eduardo et al. 2026, arXiv:2609.09044 (F150W2, 27 TNOs in 0.05 deg2, 40% at 28.8)"))
json.dump(out, open(a.out, "w"), indent=1)
print(f"real objects lose {b_real:.3f} mag in the search (n {core.sum()}), plants {b_plant:.3f}: shift {shift:.3f}; planted -> AB on WFI07 {to_ab:+.3f}")
print(f"50% for real objects: WFI07 {m50_07:.2f}; field median {md:.2f}, range {min(m50.values()):.2f}-{max(m50.values()):.2f}")
print(f"total magnitudes {mags.min():.2f}-{mags.max():.2f}")
print(f"alpha = {main['alpha']} ({main['lo']}-{main['hi']}) from {main['n']} objects, F146 {main['range'][0]}-{main['range'][1]}")
for o in others:
    print(f"  {o['range'][0]}-{o['range'][1]}: alpha = {o['alpha']} ({o['lo']}-{o['hi']}), n = {o['n']}")
