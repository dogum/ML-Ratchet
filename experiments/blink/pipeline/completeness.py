"""Completeness from an injection run: which synthetic movers came back as candidates (>= threshold, vetted rules
not applied here; position within 3 px and velocity within 1.6 px/hr).
Usage: python -I completeness.py <inject rundir> [more rundirs...]"""
import json, sys, numpy as np
inj, rec = [], []
for run in sys.argv[1:]:
    I = json.load(open(f"{run}/injected.json")); C = json.load(open(f"{run}/candidates.json"))
    for o in I:
        m = [c for c in C if abs(c["x"] - o["x"]) <= 3 and abs(c["y"] - o["y"]) <= 3 and abs(c["vx"] - o["vx"]) <= 1.6 and abs(c["vy"] - o["vy"]) <= 1.6]
        inj.append(o); rec.append(max((c["nu"] for c in m), default=None))
mag = np.array([o["mag"] for o in inj]); got = np.array([r is not None for r in rec])
edges = np.arange(26.0, 28.81, 0.2); rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (mag >= lo) & (mag < hi)
    if s.sum(): rows.append((round((lo + hi) / 2, 2), int(s.sum()), float(got[s].mean())))
for r in rows: print(f"F146 {r[0]:5.2f}: {r[2]*100:5.1f}% of {r[1]}")
# 50% point by linear interpolation on the binned curve
m50 = None
for (m0, _, f0), (m1, _, f1) in zip(rows, rows[1:]):
    if f0 >= 0.5 > f1: m50 = m0 + (f0 - 0.5) / (f0 - f1) * (m1 - m0); break
print("50% completeness at F146 =", None if m50 is None else round(m50, 2), "| overall", round(got.mean(), 3), "of", len(inj))
json.dump(dict(bins=rows, m50=m50, n=len(inj)), open(f"{sys.argv[1]}/completeness.json", "w"), indent=1)
