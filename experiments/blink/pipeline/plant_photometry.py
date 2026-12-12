"""How bright the search measures the planted movers, against how bright they were planted.

Usage (from experiments/blink): python -I pipeline/plant_photometry.py results/run1/plants/inject1 results/run1/plants/inject2 \\
                                       [--out results/run1/plant_photometry.json]
(results/run1/plants/ keeps the two planted runs' injected, candidate and grid lists; the search's per-pixel maps
stay in work/, outside git.)

Same matching as completeness.py (within 3 px and 1.6 px/hr). For each found plant: measured minus planted F146
magnitude. Plants are the measured average star shape, placed at sub-pixel positions by linear interpolation, so they
are broader than a real object; the search also loses light to its own median template and its whole-pixel shifts.
The offset between plants and real objects (results/photometry_check.json) moves the completeness curve onto the
real objects' magnitude scale (pipeline/count_slope.py).
"""
import argparse, json

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--out", default="results/run1/plant_photometry.json")
a = ap.parse_args()
rows = []
for run in a.runs:
    I = json.load(open(f"{run}/injected.json")); C = json.load(open(f"{run}/candidates.json"))
    for o in I:
        m = [c for c in C if abs(c["x"] - o["x"]) <= 3 and abs(c["y"] - o["y"]) <= 3 and abs(c["vx"] - o["vx"]) <= 1.6 and abs(c["vy"] - o["vy"]) <= 1.6]
        c = max(m, key=lambda c: c["nu"]) if m else None
        rows.append(dict(mag=o["mag"], found=c is not None, mag_meas=c["mag"] if c else None, nu=c["nu"] if c else None))
mt = np.array([r["mag"] for r in rows]); f = np.array([r["found"] for r in rows]); mo = np.array([r["mag_meas"] if r["found"] else np.nan for r in rows])
bins = []
for lo in np.arange(26.0, 28.6, 0.4):
    s = (mt >= lo) & (mt < lo + 0.4); sf = s & f; d = mo[sf] - mt[sf]
    bins.append(dict(range=[round(float(lo), 1), round(float(lo + 0.4), 1)], n=int(s.sum()), found=int(sf.sum()),
                     offset_median=round(float(np.median(d)), 3) if sf.sum() else None, offset_sd=round(float(np.std(d)), 3) if sf.sum() > 1 else None))
core = f & (mt < 27.6)                                   # found nearly every time: no selection on the noise
d = mo[core] - mt[core]
out = dict(note="measured minus planted F146 magnitude for found plants; core = planted brighter than 27.6",
           n=len(rows), found=int(f.sum()), offset_core_median=round(float(np.median(d)), 3), offset_core_mean=round(float(np.mean(d)), 3),
           offset_core_err=round(float(1.2533 * np.std(d) / np.sqrt(len(d))), 3), n_core=int(core.sum()), bins=bins)
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "bins"}))
for b in bins:
    print(b)
