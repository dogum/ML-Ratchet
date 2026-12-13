"""Shift-and-stack search for slow movers on one Roman WFI detector (settings fixed in PREREG.md).

Usage: python -I search.py <prepdir> <outdir> [--mirror] [--inject N --seed S] [--strips a:b]

Writes <outdir>/best_nu.npy (rescaled significance, best over all paths, per start pixel at mid-sequence),
best_idx.npy (which path), best_flux.npy (DN/s), grid.json, candidates.json and, with --inject, injected.json.
"""
import argparse, json, math, os, time, warnings
import numpy as np
from scipy import ndimage as ndi

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("prep"); ap.add_argument("out")
ap.add_argument("--mirror", action="store_true", help="search the prograde half instead (false-alarm control)")
ap.add_argument("--inject", type=int, default=0); ap.add_argument("--seed", type=int, default=1)
devices = ap.add_mutually_exclusive_group()
devices.add_argument("--metal", dest="backend", action="store_const", const="metal", help="Run 2 gate on Apple GPU")
devices.add_argument("--cuda", dest="backend", action="store_const", const="cuda", help="Run 2 gate on NVIDIA GPU")
ap.add_argument("--rows", type=int, default=512); ap.add_argument("--strips", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
if a.backend:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if a.backend == "cuda":
        import cuda_stack as accelerator
    else:
        import metal_stack as accelerator

# ---- fixed settings (PREREG.md) ----
SIG, DV, HALF, SMIN, SMAX = 0.70, 0.8, math.radians(25), 1.0, 16.5
CLIP, BRIGHT, THRESH, EDGE, ZP = 4.0, 300.0, 6.5, 8, 26.977
H = W = 4088

meta = json.load(open(f"{a.prep}/meta.json"))
FR = [k for k, f in enumerate(meta["frames"]) if math.hypot(f["dx"] - float(np.median([g["dx"] for g in meta["frames"]])), f["dy"] - float(np.median([g["dy"] for g in meta["frames"]]))) <= 0.15]  # frames registered with the night (PREREG_run2: >0.15 px off is dropped)
N = len(FR)
mjd = np.array([meta["frames"][k]["mjd_mid"] for k in FR])
t = (mjd - mjd.mean()) * 24.0                       # hours from mid-sequence
INFL = 1 + math.pi / (2 * N)
e_ret = -np.array(meta["ecl_dir_px"], float)        # retrograde along the ecliptic, in pixels
e = -e_ret if a.mirror else e_ret

K = int(math.ceil(SMAX / DV))
cells = np.array([(i * DV, j * DV) for j in range(-K, K + 1) for i in range(-K, K + 1)
                  if SMIN <= math.hypot(i * DV, j * DV) <= SMAX
                  and (i * DV * e[0] + j * DV * e[1]) / math.hypot(i * DV, j * DV) >= math.cos(HALF)])
shifts = np.rint(cells[:, None, :] * t[None, :, None]).astype(int)   # (paths, frames, [dx, dy])
M = int(np.abs(shifts).max()) + 4


def kern(sig, r=3):
    g = np.array([0.5 * (math.erf((i + 0.5) / (sig * math.sqrt(2))) - math.erf((i - 0.5) / (sig * math.sqrt(2))))
                  for i in range(-r, r + 1)])
    return g / g.sum()


g = kern(SIG); g2 = g * g
P = np.load(f"{a.prep}/psf_avg.npy")                 # 13x13 pixel-phase-averaged PSF, sums to 1
k13 = np.outer(kern(SIG, 6), kern(SIG, 6))
CFLUX = float((P * k13).sum() / (k13 * k13).sum())   # matched-filter flux / total flux for a real star

# ---- synthetic movers (completeness) ----
inj = []
if a.inject:
    rng = np.random.default_rng(a.seed)
    dr = meta["drift"]; rs = np.array(sorted(int(k) for k in dr)); vv = np.array([dr[str(r)]["px_per_hr"] for r in rs])
    while len(inj) < a.inject:
        x, y = rng.uniform(40, W - 40), rng.uniform(40, H - 40)
        if any((x - o["x"]) ** 2 + (y - o["y"]) ** 2 < 70 ** 2 for o in inj):
            continue
        r = rng.uniform(25, 150); v = np.array([np.interp(r, rs, vv[:, 0]), np.interp(r, rs, vv[:, 1])])
        ang = math.radians(rng.uniform(-15, 15)); c_, s_ = math.cos(ang), math.sin(ang)
        v = np.array([c_ * v[0] - s_ * v[1], s_ * v[0] + c_ * v[1]])
        mag = rng.uniform(26.0, 28.6)
        inj.append(dict(x=float(x), y=float(y), vx=float(v[0]), vy=float(v[1]), r_au=float(r), mag=float(mag),
                        flux=float(10 ** (-0.4 * (mag - ZP)))))
    json.dump(inj, open(f"{a.out}/injected.json", "w"), indent=1)


def add_mover(stack, r0, o):
    """Add one synthetic mover (measured PSF, sub-pixel placed) to every frame of a strip."""
    for i in range(N):
        x, y = o["x"] + o["vx"] * t[i], o["y"] + o["vy"] * t[i] - r0
        ix, iy = int(round(x)), int(round(y))
        if not (-8 <= iy < stack.shape[1] + 8):
            continue
        st = ndi.shift(P, (y - iy, x - ix), order=1, mode="constant") * o["flux"]
        ya, yb, xa, xb = iy - 6, iy + 7, ix - 6, ix + 7
        sy0, sx0 = max(0, -ya), max(0, -xa)
        ya, xa, yb, xb = max(ya, 0), max(xa, 0), min(yb, stack.shape[1]), min(xb, W)
        if ya < yb and xa < xb:
            stack[i, ya:yb, xa:xb] += st[sy0:sy0 + yb - ya, sx0:sx0 + xb - xa]


def add_shift(dst, src, dx, dy, oy):
    """dst[y, x] += src[oy + y + dy, x + dx], clipped to both arrays."""
    hc = dst.shape[0]; hs = src.shape[0]
    ya, yb = max(0, -(oy + dy)), min(hc, hs - (oy + dy))
    xa, xb = max(0, -dx), min(W, W - dx)
    if ya < yb and xa < xb:
        dst[ya:yb, xa:xb] += src[oy + dy + ya:oy + dy + yb, xa + dx:xb + dx]


best = np.full((H, W), np.nan, np.float32); bidx = np.zeros((H, W), np.int16); bflux = np.zeros((H, W), np.float32)
sd_samples, T0 = [], time.time()
starts = list(range(0, H, a.rows))
if a.strips:
    lo, hi = (int(v) for v in a.strips.split(":")); starts = starts[lo:hi]
probe = {0, len(cells) // 3, 2 * len(cells) // 3}
for y0 in starts:
    y1 = min(H, y0 + a.rows); r0, r1 = max(0, y0 - M), min(H, y1 + M)
    sci = np.stack([np.load(f"{a.prep}/sci_{k:02d}.npy", mmap_mode="r")[r0:r1] for k in FR]).astype(np.float32)
    wgt = np.stack([np.load(f"{a.prep}/wgt_{k:02d}.npy", mmap_mode="r")[r0:r1] for k in FR]).astype(np.float32)
    for o in inj:
        add_mover(sci, r0, o)
    tm = np.nanmedian(np.where(wgt > 0, sci, np.nan), axis=0)
    ok = np.isfinite(tm); tm = np.where(ok, tm, 0).astype(np.float32)
    sky = float(np.median(tm[ok])); errm = float(np.median(1 / np.sqrt(wgt[wgt > 0])))
    mask = ndi.binary_dilation((tm - sky) > BRIGHT * errm, iterations=3) | ~ok
    wgt[:, mask] = 0
    s = np.sqrt(wgt / INFL)                                  # 1/sigma per pixel
    Z = np.clip((sci - tm[None]) * s, -CLIP, CLIP)           # difference in sigma, clipped
    del sci
    psi = np.empty_like(Z); phi = np.empty_like(Z)
    for i in range(N):
        psi[i] = ndi.correlate1d(ndi.correlate1d(Z[i] * s[i], g, 0, mode="constant"), g, 1, mode="constant")
        phi[i] = ndi.correlate1d(ndi.correlate1d(s[i] * s[i], g2, 0, mode="constant"), g2, 1, mode="constant")
    del Z, s, wgt
    phimin = 0.5 * N * float(np.median(phi[:, ~mask][:, ::97]))
    hc, oy = y1 - y0, y0 - r0
    bst = np.full((hc, W), -np.inf, np.float32); bi = np.zeros((hc, W), np.int16); bf = np.zeros((hc, W), np.float32)
    Psi = np.zeros((hc, W), np.float32); Phi = np.zeros((hc, W), np.float32)
    if a.backend:
        bst, bi, bf = accelerator.stack(psi, phi, shifts, oy, hc, phimin)
    for c, sh in enumerate(shifts):
        if a.backend and c not in probe:
            continue
        Psi.fill(0); Phi.fill(0)
        for i in range(N):
            add_shift(Psi, psi[i], sh[i, 0], sh[i, 1], oy)
            add_shift(Phi, phi[i], sh[i, 0], sh[i, 1], oy)
        good = Phi > phimin
        nu = np.where(good, Psi / np.sqrt(np.where(good, Phi, 1)), -np.inf).astype(np.float32)
        if c in probe:
            v = nu[good]; sd_samples.append(float(1.4826 * np.median(np.abs(v - np.median(v)))))
        if a.backend:  # only the fixed noise probes above run on CPU
            continue
        up = nu > bst
        bst[up] = nu[up]; bi[up] = c; bf[up] = (Psi[up] / Phi[up])
    best[y0:y1] = np.where(np.isfinite(bst), bst, np.nan); bidx[y0:y1] = bi; bflux[y0:y1] = bf / CFLUX
    print(f"rows {y0:4d}-{y1:4d}  {len(cells)} paths  {time.time() - T0:6.1f}s", flush=True)
    del psi, phi

snu = float(np.median(sd_samples))
nu_c = best / snu
np.save(f"{a.out}/best_nu.npy", nu_c.astype(np.float32)); np.save(f"{a.out}/best_idx.npy", bidx); np.save(f"{a.out}/best_flux.npy", bflux)
z = np.nan_to_num(nu_c, nan=-1e9)
pk = (z == ndi.maximum_filter(z, size=7)) & (z >= THRESH)
pk[:EDGE] = pk[-EDGE:] = False; pk[:, :EDGE] = pk[:, -EDGE:] = False
ys, xs = np.nonzero(pk)
cands = []
for y, x in sorted(zip(ys, xs), key=lambda p: -z[p]):
    v = cells[bidx[y, x]]; f = float(bflux[y, x])
    cands.append(dict(x=int(x), y=int(y), nu=float(z[y, x]), vx=float(v[0]), vy=float(v[1]),
                      speed_arcsec_hr=float(math.hypot(*v) * 0.1089), flux=f, mag=float(ZP - 2.5 * math.log10(f)) if f > 0 else None))
json.dump(cands, open(f"{a.out}/candidates.json", "w"), indent=1)
json.dump(dict(backend=a.backend or "cpu", paths=len(cells), dv=DV, smin=SMIN, smax=SMAX, half_angle_deg=25, mirror=a.mirror, frames=N, t_hours=t.tolist(),
               cells=cells.tolist(), nu_scale=snu, nu_scale_samples=sd_samples, cflux=CFLUX, margin=M, threshold=THRESH,
               seconds=time.time() - T0), open(f"{a.out}/grid.json", "w"), indent=1)
print(f"done: {len(cells)} paths, nu scale {snu:.3f}, {len(cands)} peaks >= {THRESH}; {time.time() - T0:.0f}s")
for c in cands[:12]:
    print(c)
