"""Slope of the cumulative brightness count, N(<m) ∝ 10^(alpha m), corrected for completeness.

Usage (from experiments/blink): python -I pipeline/count_slope.py [--out results/count_slope.json]

Magnitudes: each object's F146 total magnitude from results/photometry_check.json (aperture photometry on a stack whose
template leaves the object out). The search's own magnitudes read about 0.34 mag faint, and far more for the brightest
objects, whose cores the search clips; they are not used here.

Completeness: from 300 movers planted on WFI07 (results/run1/completeness.json, planted magnitude). Plants read 0.64 mag
faint in the search (results/run1/plant_photometry.json), real objects 0.34, so a real object is found as often as a
plant 0.30 mag fainter in planted magnitude: eta_real(m) = eta_plant(m - 0.30). Detection depends only on the measured
signal, so this shift carries the curve over whatever made the plants read fainter.

Fit: maximum likelihood, density of found objects eta_real(m) 10^(alpha m) on [m1, m2]; 1-sigma interval where the log
likelihood is within 0.5 of its peak. Several ranges are reported, because with ~100 objects the answer moves.
"""
import argparse, json, math, os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/count_slope.json"); a = ap.parse_args()
PH = json.load(open(f"{root}/results/photometry_check.json")); PL = json.load(open(f"{root}/results/run1/plant_photometry.json"))
objs = [o for o in PH["objects"] if isinstance(o["id"], int) and o.get("mag_total")]
mags = np.array([o["mag_total"] for o in objs])
ms = np.array([o["mag_search"] for o in objs]); off = np.array([o["offset"] for o in objs])
core = (ms >= 26.8) & (ms < 27.8)                                  # past the clipping, before the noise selects
b_real = float(np.median(off[core])); b_plant = PL["offset_core_median"]; shift = b_plant - b_real
comp = json.load(open(f"{root}/results/run1/completeness.json"))           # planted magnitudes (WFI07 plants)
cm, cf = np.array([b[0] for b in comp["bins"]]), np.array([b[2] for b in comp["bins"]])
eta_plant = lambda m: np.interp(m, np.r_[25.0, cm], np.r_[1.0, cf], left=1.0, right=0.0)
eta = lambda m: eta_plant(m - shift)
m50_plant = comp["m50"]; m50_real = m50_plant + shift


def fit(m1, m2):
    m = mags[(mags >= m1) & (mags < m2)]
    al = np.arange(0.0, 2.0005, 0.001); g = np.arange(m1, m2, 0.002) + 0.001; w = eta(g)
    norm = np.array([np.log(np.sum(w * 10 ** (x * (g - m2))) * 0.002) for x in al])      # 10^(alpha (m - m2)) keeps it finite
    ll = np.array([np.sum(np.log(np.maximum(eta(m), 1e-12)) + x * np.log(10) * (m - m2)) for x in al]) - len(m) * norm
    k = int(np.argmax(ll)); ok = al[ll >= ll[k] - 0.5]
    return dict(range=[m1, m2], n=int(len(m)), alpha=round(float(al[k]), 3), lo=round(float(ok.min()), 3), hi=round(float(ok.max()), 3))


main = fit(23.5, 28.3)
others = [fit(*r) for r in ((23.5, 27.6), (24.5, 28.3), (25.5, 28.3), (26.0, 28.3))]
out = dict(note="cumulative F146 count slope in total magnitudes, completeness-corrected maximum likelihood",
           b_real=round(b_real, 3), b_real_n=int(core.sum()), b_plant=b_plant, completeness_shift=round(shift, 3),
           m50_plant=round(m50_plant, 2), m50_real=round(m50_real, 2), mag_range=[round(float(mags.min()), 2), round(float(mags.max()), 2)],
           main=main, other_ranges=others,
           context=dict(jwst_alpha=0.29, jwst_ref="Eduardo et al. 2026, arXiv:2609.09044 (F150W2, 27 TNOs in 0.05 deg2, 40% at 28.8)"))
json.dump(out, open(a.out, "w"), indent=1)
print(f"real objects read {b_real:.3f} mag faint (n {core.sum()}), plants {b_plant:.3f}: completeness shift {shift:.3f} mag; "
      f"50% at F146 {m50_real:.2f} for real objects (plants {m50_plant:.2f})")
print(f"total magnitudes {mags.min():.2f}-{mags.max():.2f}")
print(f"alpha = {main['alpha']} ({main['lo']}-{main['hi']}) from {main['n']} objects, F146 {main['range'][0]}-{main['range'][1]}")
for o in others:
    print(f"  {o['range'][0]}-{o['range'][1]}: alpha = {o['alpha']} ({o['lo']}-{o['hi']}), n = {o['n']}")
