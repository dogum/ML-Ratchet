"""Quick look at one strip: template noise, difference-image statistics, best matched-filter width, star residuals.
Usage: python -I explore.py <prepdir> <outpng>"""
import json, sys, numpy as np
from scipy import ndimage as ndi
from PIL import Image
prep, outpng = sys.argv[1:3]
meta = json.load(open(f"{prep}/meta.json")); K = list(range(1, len(meta["files"])))
y0, y1 = 1500, 2100
sci = np.stack([np.load(f"{prep}/sci_{k:02d}.npy", mmap_mode="r")[y0:y1] for k in K]).astype(np.float32)
wgt = np.stack([np.load(f"{prep}/wgt_{k:02d}.npy", mmap_mode="r")[y0:y1] for k in K]).astype(np.float32)
s = np.where(wgt > 0, sci, np.nan); tm = np.nanmedian(s, axis=0)
N = len(K); infl = 1 + np.pi / (2 * N)
D = sci - tm; Z = D * np.sqrt(wgt / infl)
ok = (wgt > 0) & np.isfinite(tm)[None]
z = Z[ok]; mad = 1.4826 * np.median(np.abs(z - np.median(z)))
print(f"frames {N}; D/err robust sigma = {mad:.3f}; frac |z|>5: {np.mean(np.abs(z) > 5):.2e} (gauss 5.7e-7)")
sky = np.nanmedian(tm); errm = np.median(1 / np.sqrt(wgt[wgt > 0]))
# bright-star residual check: z statistics vs template brightness
lvl = (tm - sky) / errm
for lo, hi in [(-5, 3), (3, 30), (30, 300), (300, 1e9)]:
    sel = ok & ((lvl >= lo) & (lvl < hi))[None]
    zz = Z[sel]; print(f"  template {lo:>5}-{hi:<6} sigma: n={zz.size:9d}  robust sd={1.4826*np.median(np.abs(zz-np.median(zz))):.3f}  frac|z|>5={np.mean(np.abs(zz)>5):.2e}")
# best Gaussian width: SNR of isolated moderately bright stars in one frame
f = sci[10] - sky; w = wgt[10]
pk = (f == ndi.maximum_filter(f, 11)) & (lvl > 15) & (lvl < 200) & (w > 0)
ys, xs = np.nonzero(pk); ys, xs = ys[(xs > 10) & (xs < 4078) & (ys > 10) & (ys < y1 - y0 - 10)], xs[(xs > 10) & (xs < 4078) & (ys > 10) & (ys < y1 - y0 - 10)]
def kern(sig):
    from math import erf, sqrt
    g = np.array([0.5 * (erf((i + 0.5) / (sig * sqrt(2))) - erf((i - 0.5) / (sig * sqrt(2)))) for i in range(-4, 5)]); return g / g.sum()
for sig in (0.45, 0.55, 0.65, 0.75, 0.9, 1.1):
    g = kern(sig); g2 = g * g
    psi = ndi.correlate1d(ndi.correlate1d(f * w, g, 0, mode="constant"), g, 1, mode="constant")
    phi = ndi.correlate1d(ndi.correlate1d(w, g2, 0, mode="constant"), g2, 1, mode="constant")
    nu = psi / np.sqrt(np.maximum(phi, 1e-12))
    print(f"  sigma {sig:.2f}px: median SNR at {len(xs)} stars = {np.median(nu[ys, xs]):.1f}")
# picture of one difference frame (negative), stretched in sigma
img = np.clip(Z[10] / 4, -1, 1); img = np.nan_to_num(img)
g8 = (235 - 200 * np.clip(img, 0, 1) + 20 * np.clip(-img, 0, 1)).astype(np.uint8)
Image.fromarray(g8[:, 1200:1800]).save(outpng)
t8 = np.clip(np.arcsinh((tm - sky) / errm / 3) / np.arcsinh(300), 0, 1); Image.fromarray((235 - 220 * np.nan_to_num(t8)).astype(np.uint8)[:, 1200:1800]).save(outpng.replace('.png', '_tmpl.png'))
