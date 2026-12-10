"""Vet search candidates with the PREREG.md rules and draw their stamps.

Usage: python -I vet.py <prepdir> <rundir> [--top N] [--png prefix]

For each candidate: refine the path on a finer local grid, then report per-frame significance, both halves,
significance with the strongest frame dropped, template brightness at the start, and a stamp strip
(every frame's difference image along the path, then the stack).
"""
import argparse, json, math, warnings
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("prep"); ap.add_argument("run")
ap.add_argument("--top", type=int, default=30); ap.add_argument("--png", default="")
a = ap.parse_args()
SIG, CLIP, BRIGHT, ZP = 0.70, 4.0, 300.0, 26.977
meta = json.load(open(f"{a.prep}/meta.json")); grid = json.load(open(f"{a.run}/grid.json"))
cands = json.load(open(f"{a.run}/candidates.json"))[:a.top]
FR = [k for k, f in enumerate(meta["frames"]) if math.hypot(f["dx"] - float(np.median([g["dx"] for g in meta["frames"]])), f["dy"] - float(np.median([g["dy"] for g in meta["frames"]]))) <= 0.15]  # frames registered with the night (PREREG_run2: >0.15 px off is dropped)
N = len(FR); t = np.array(grid["t_hours"]); snu = grid["nu_scale"]
INFL = 1 + math.pi / (2 * N)


def kern(sig, r=3):
    g = np.array([0.5 * (math.erf((i + 0.5) / (sig * math.sqrt(2))) - math.erf((i - 0.5) / (sig * math.sqrt(2))))
                  for i in range(-r, r + 1)])
    return g / g.sum()


g = kern(SIG); g2 = g * g
sci_mm = [np.load(f"{a.prep}/sci_{k:02d}.npy", mmap_mode="r") for k in FR]
wgt_mm = [np.load(f"{a.prep}/wgt_{k:02d}.npy", mmap_mode="r") for k in FR]


def cutout(x0, x1, y0, y1):
    sci = np.stack([m[y0:y1, x0:x1] for m in sci_mm]).astype(np.float32)
    wgt = np.stack([m[y0:y1, x0:x1] for m in wgt_mm]).astype(np.float32)
    tm = np.nanmedian(np.where(wgt > 0, sci, np.nan), axis=0); ok = np.isfinite(tm); tm = np.where(ok, tm, 0)
    sky = float(np.median(tm[ok])); errm = float(np.median(1 / np.sqrt(wgt[wgt > 0])))
    mask = ndi.binary_dilation((tm - sky) > BRIGHT * errm, iterations=3) | ~ok
    wgt[:, mask] = 0; s = np.sqrt(wgt / INFL)
    Z = np.clip((sci - tm) * s, -CLIP, CLIP)
    psi = np.stack([ndi.correlate1d(ndi.correlate1d(Z[i] * s[i], g, 0, mode="constant"), g, 1, mode="constant") for i in range(N)])
    phi = np.stack([ndi.correlate1d(ndi.correlate1d(s[i] ** 2, g2, 0, mode="constant"), g2, 1, mode="constant") for i in range(N)])
    return Z, psi, phi, (tm - sky) / errm


def along(psi, phi, x, y, vx, vy):
    """per-frame psi, phi at the integer-shifted track positions (cutout coordinates)"""
    xs = np.rint(x + vx * t).astype(int); ys = np.rint(y + vy * t).astype(int)
    inb = (xs >= 0) & (xs < psi.shape[2]) & (ys >= 0) & (ys < psi.shape[1])
    p = np.where(inb, psi[np.arange(N), ys.clip(0, psi.shape[1] - 1), xs.clip(0, psi.shape[2] - 1)], 0)
    f = np.where(inb, phi[np.arange(N), ys.clip(0, psi.shape[1] - 1), xs.clip(0, psi.shape[2] - 1)], 0)
    return p, f


out = []
strips = []
for ci, c in enumerate(cands):
    R = int(abs(c["vx"]) * np.abs(t).max() + abs(c["vy"]) * np.abs(t).max()) + 30
    x0, x1, y0, y1 = max(0, c["x"] - R), min(4088, c["x"] + R + 1), max(0, c["y"] - R), min(4088, c["y"] + R + 1)
    Z, psi, phi, tl = cutout(x0, x1, y0, y1)
    cx, cy = c["x"] - x0, c["y"] - y0
    best = (-1e9, None)
    for dvx in np.arange(-1.2, 1.21, 0.2):
        for dvy in np.arange(-1.2, 1.21, 0.2):
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    p, f = along(psi, phi, cx + ox, cy + oy, c["vx"] + dvx, c["vy"] + dvy)
                    nu = p.sum() / math.sqrt(max(f.sum(), 1e-12)) / snu
                    if nu > best[0]:
                        best = (nu, (cx + ox, cy + oy, c["vx"] + dvx, c["vy"] + dvy))
    nu, (bx, by, bvx, bvy) = best
    p, f = along(psi, phi, bx, by, bvx, bvy)
    per = p / np.sqrt(np.maximum(f, 1e-12)) / snu
    h = N // 2
    nuA = p[:h].sum() / math.sqrt(f[:h].sum()) / snu; nuB = p[h:].sum() / math.sqrt(f[h:].sum()) / snu
    j = int(np.argmax(per)); keep = np.arange(N) != j
    nu_drop = p[keep].sum() / math.sqrt(f[keep].sum()) / snu
    tmpl = float(tl[int(by), int(bx)])
    flux = p.sum() / f.sum() / grid["cflux"] if f.sum() > 0 else 0
    passed = (nuA >= 2.5) and (nuB >= 2.5) and (nu_drop >= 6.0) and (tmpl < 30)
    rec = dict(i=ci, x=float(bx + x0), y=float(by + y0), vx=float(bvx), vy=float(bvy), nu=float(nu), nu_first_half=float(nuA),
               nu_second_half=float(nuB), nu_drop_strongest=float(nu_drop), strongest_frame_share=float(per[j] / max(per.sum(), 1e-9)),
               template_sigma=tmpl, mag=float(ZP - 2.5 * math.log10(flux)) if flux > 0 else None,
               speed_arcsec_hr=float(math.hypot(bvx, bvy) * 0.1089), per_frame=[round(float(v), 2) for v in per], passed=bool(passed))
    out.append(rec)
    print(f"#{ci:2d} ({rec['x']:.0f},{rec['y']:.0f}) v=({bvx:+.1f},{bvy:+.1f}) nu {nu:5.1f} halves {nuA:4.1f}/{nuB:4.1f} drop {nu_drop:5.1f} "
          f"tmpl {tmpl:6.1f} mag {rec['mag'] or 0:5.2f} {'PASS' if passed else 'fail'}", flush=True)
    if a.png:
        S = 10; tiles = []
        xs = np.rint(bx + bvx * t).astype(int); ys = np.rint(by + bvy * t).astype(int)
        for i in range(N):
            st = np.zeros((2 * S + 1, 2 * S + 1), np.float32)
            ya, xa = ys[i] - S, xs[i] - S
            sub = Z[i, max(ya, 0):ys[i] + S + 1, max(xa, 0):xs[i] + S + 1]
            st[max(0, -ya):max(0, -ya) + sub.shape[0], max(0, -xa):max(0, -xa) + sub.shape[1]] = sub
            tiles.append(st)
        stack = np.mean(tiles, axis=0) * math.sqrt(N)
        row = tiles + [np.zeros_like(tiles[0])] + [stack / max(1.0, stack.max() / 4)]
        strip = np.concatenate([np.pad(tt, 1, constant_values=-9) for tt in row], axis=1)
        im = np.where(strip == -9, 0.55, 1 - np.clip(strip / 4, 0, 1) * 0.9 + np.clip(-strip / 4, 0, 1) * 0.0)
        strips.append((np.kron(im, np.ones((4, 4))) * 255).astype(np.uint8))
if a.png and strips:
    Wd = max(s.shape[1] for s in strips); pad = 18
    canvas = Image.new("L", (Wd, sum(s.shape[0] + pad for s in strips)), 255); d = ImageDraw.Draw(canvas); yy = 0
    for rec, s in zip(out, strips):
        d.text((2, yy + 2), f"#{rec['i']} nu {rec['nu']:.1f} halves {rec['nu_first_half']:.1f}/{rec['nu_second_half']:.1f} mag {rec['mag'] or 0:.2f} {'PASS' if rec['passed'] else 'fail'}", fill=0)
        canvas.paste(Image.fromarray(s), (0, yy + pad)); yy += s.shape[0] + pad
    canvas.save(a.png)
json.dump(out, open(f"{a.run}/vetted.json", "w"), indent=1)
print(sum(r["passed"] for r in out), "of", len(out), "pass vetting")
