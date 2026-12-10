"""Pick the Gaussian width that best matches the pixel-phase-averaged PSF for faint (sky-limited) sources.
Usage: python -I psf_width.py <prepdir>"""
import json, sys, numpy as np
from math import erf, sqrt
from scipy import ndimage as ndi
prep = sys.argv[1]; meta = json.load(open(f"{prep}/meta.json"))
f = np.load(f"{prep}/sci_05.npy").astype(np.float32); w = np.load(f"{prep}/wgt_05.npy")
sky = meta["frames"][5]["sky"]; err = meta["frames"][5]["err_med"]; f = f - sky
lvl = f / err
pk = (f == ndi.maximum_filter(f, 13)) & (lvl > 25) & (lvl < 400) & (w > 0)
ys, xs = np.nonzero(pk); keep = (xs > 12) & (xs < 4075) & (ys > 12) & (ys < 4075); ys, xs = ys[keep], xs[keep]
R = 6; stamps = []
for y, x in zip(ys, xs):
    st = f[y - R:y + R + 1, x - R:x + R + 1]; ww = w[y - R:y + R + 1, x - R:x + R + 1]
    if (ww == 0).any(): continue
    ring = np.concatenate([st[0], st[-1], st[:, 0], st[:, -1]])
    if ring.max() > 0.03 * st.max(): continue  # neighbour in the box
    stamps.append(st / st.sum())
P = np.mean(stamps, axis=0); print(len(stamps), "isolated stars; peak fraction", round(float(P.max()), 3), "; central 3x3", round(float(P[R-1:R+2, R-1:R+2].sum()), 3))
def kern(sig, n=R):
    g = np.array([0.5 * (erf((i + 0.5) / (sig * sqrt(2))) - erf((i - 0.5) / (sig * sqrt(2)))) for i in range(-n, n + 1)]); return np.outer(g, g) / g.sum() ** 2
best = None
for sig in np.arange(0.4, 1.61, 0.05):
    k = kern(sig); eff = (P * k).sum() / np.sqrt((k * k).sum()); opt = np.sqrt((P * P).sum())
    if best is None or eff > best[1]: best = (sig, eff)
    print(f"sigma {sig:.2f}: efficiency {eff / opt:.3f} of the ideal matched filter")
print("best sigma", round(best[0], 2))
np.save(f"{prep}/psf_avg.npy", P)
