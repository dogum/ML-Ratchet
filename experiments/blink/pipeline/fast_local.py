"""Characterise a fast mover the main grid can't hold: all-direction velocity search on a local cutout.
Usage: python -I fast_local.py <prepdir> <x> <y> <halfsize> <vmax px/hr>"""
import json, math, sys, warnings, numpy as np
from scipy import ndimage as ndi
warnings.filterwarnings("ignore")
prep = sys.argv[1]; X, Y, R, VMAX = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
meta = json.load(open(f"{prep}/meta.json")); FR = [k for k, f in enumerate(meta["frames"]) if math.hypot(f["dx"] - float(np.median([g["dx"] for g in meta["frames"]])), f["dy"] - float(np.median([g["dy"] for g in meta["frames"]]))) <= 0.15]  # frames registered with the night (PREREG_run2: >0.15 px off is dropped)
N = len(FR)
t = (np.array([meta["frames"][k]["mjd_mid"] for k in FR]) - np.mean([meta["frames"][k]["mjd_mid"] for k in FR])) * 24
x0, x1, y0, y1 = max(0, X - R), min(4088, X + R), max(0, Y - R), min(4088, Y + R)
sci = np.stack([np.load(f"{prep}/sci_{k:02d}.npy", mmap_mode="r")[y0:y1, x0:x1] for k in FR]).astype(np.float32)
wgt = np.stack([np.load(f"{prep}/wgt_{k:02d}.npy", mmap_mode="r")[y0:y1, x0:x1] for k in FR]).astype(np.float32)
tm = np.nanmedian(np.where(wgt > 0, sci, np.nan), 0); tm = np.nan_to_num(tm)
s = np.sqrt(wgt / (1 + math.pi / (2 * N))); Z = np.clip((sci - tm) * s, -4, 4)
g = np.array([0.5 * (math.erf((i + .5) / (.7 * 2 ** .5)) - math.erf((i - .5) / (.7 * 2 ** .5))) for i in range(-3, 4)]); g /= g.sum()
psi = np.stack([ndi.correlate1d(ndi.correlate1d(Z[i] * s[i], g, 0), g, 1) for i in range(N)])
phi = np.stack([ndi.correlate1d(ndi.correlate1d(s[i] ** 2, g * g, 0), g * g, 1) for i in range(N)])
best = (-1, None); H, W = psi.shape[1:]
for vx in np.arange(-VMAX, VMAX + .01, 1.0):
    for vy in np.arange(-VMAX, VMAX + .01, 1.0):
        dx = np.rint(vx * t).astype(int); dy = np.rint(vy * t).astype(int); m = int(max(abs(dx).max(), abs(dy).max())) + 1
        Ps = np.zeros((H - 2 * m, W - 2 * m)); Ph = np.zeros_like(Ps)
        for i in range(N):
            Ps += psi[i, m + dy[i]:H - m + dy[i], m + dx[i]:W - m + dx[i]]; Ph += phi[i, m + dy[i]:H - m + dy[i], m + dx[i]:W - m + dx[i]]
        nu = Ps / np.sqrt(np.maximum(Ph, 1e-9)); j = np.unravel_index(np.argmax(nu), nu.shape)
        if nu[j] > best[0]: best = (float(nu[j]), (vx, vy, j[1] + m + x0, j[0] + m + y0, float(Ps[j] / Ph[j])))
nu, (vx, vy, bx, by, fl) = best
e = np.array(meta["ecl_dir_px"]); v = np.array([vx, vy])
print(f"best: nu {nu/0.962:.1f} at ({bx},{by}) v=({vx:+.1f},{vy:+.1f}) px/hr = {math.hypot(vx, vy)*0.1089:.2f}\"/hr; along ecliptic {v@e*0.1089:+.2f}\"/hr, across {(v@np.array([-e[1], e[0]]))*0.1089:+.2f}\"/hr; filter flux {fl:.3f} DN/s")
