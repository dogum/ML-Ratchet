"""Confirm vetted candidates in later, independent frames (PREREG.md step 3).

Usage: python -I confirm.py <f146 prepdir> <rundir> <confirm prepdir> [--nulls 300]

For each candidate that passed vetting, predict its straight track into every later frame (hours later, other
filters), then search a small window around the prediction: start offset +/-3 px, velocity +/-0.6 px/hr.
Significance is rescaled by the spread of single-track sums at random places; the same window search at random
places ("null tracks") gives an empirical false-alarm rate for the window's maximum.
"""
import argparse, json, math, warnings
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("prep"); ap.add_argument("run"); ap.add_argument("cprep")
ap.add_argument("--nulls", type=int, default=300); ap.add_argument("--png", default="")
ap.add_argument("--curved", action="store_true", help="Run 3 two-band parallax search for eastward candidates")
a = ap.parse_args()
CLIP, BRIGHT, ZP = 4.0, 300.0, 26.977
m146 = json.load(open(f"{a.prep}/meta.json")); grid = json.load(open(f"{a.run}/grid.json"))
cmeta = json.load(open(f"{a.cprep}/meta.json"))
FR = [k for k, f in enumerate(m146["frames"]) if math.hypot(f["dx"] - float(np.median([g["dx"] for g in m146["frames"]])), f["dy"] - float(np.median([g["dy"] for g in m146["frames"]]))) <= 0.15]  # frames registered with the night (PREREG_run2: >0.15 px off is dropped)
mjd_ref = float(np.mean([m146["frames"][k]["mjd_mid"] for k in FR]))
vet = [c for c in json.load(open(f"{a.run}/vetted.json")) if c["passed"]]
bands = {}
for fr in cmeta["frames"]:
    bands.setdefault(fr["filter"], []).append(fr)


def kern(sig, r=3):
    g = np.array([0.5 * (math.erf((i + 0.5) / (sig * math.sqrt(2))) - math.erf((i - 0.5) / (sig * math.sqrt(2))))
                  for i in range(-r, r + 1)])
    return g / g.sum()


def psf_sigma(fr):
    """best Gaussian width for this band, from isolated stars in one frame (same rule as psf_width.py)"""
    f = np.load(f"{a.cprep}/sci_{fr['k']:02d}.npy").astype(np.float32) - fr["sky"]
    w = np.load(f"{a.cprep}/wgt_{fr['k']:02d}.npy").astype(np.float32)
    lvl = f / fr["err_med"]; R = 6
    pk = (f == ndi.maximum_filter(f, 13)) & (lvl > 25) & (lvl < 400) & (w > 0)
    st = []
    for y, x in zip(*np.nonzero(pk)):
        if not (R < x < 4088 - R and R < y < 4088 - R): continue
        s = f[y - R:y + R + 1, x - R:x + R + 1]
        if (w[y - R:y + R + 1, x - R:x + R + 1] == 0).any(): continue
        if np.concatenate([s[0], s[-1], s[:, 0], s[:, -1]]).max() > 0.03 * s.max(): continue
        st.append(s / s.sum())
    P = np.mean(st, axis=0); bestv = (0, 0.7)
    for sig in np.arange(0.4, 1.31, 0.05):
        k = np.outer(kern(sig, R), kern(sig, R)); eff = (P * k).sum() / np.sqrt((k * k).sum())
        if eff > bestv[0]: bestv = (eff, float(sig))
    return bestv[1], len(st)


def affine(fr, p):
    c = np.array(fr["affine"]); return np.c_[p, np.ones(len(p))] @ c


class Band:
    def __init__(self, name, frames):
        self.name, self.frames = name, frames
        self.tau = np.array([(f["mjd_mid"] - mjd_ref) * 24 for f in frames])
        self.sig, self.nstars = psf_sigma(frames[len(frames) // 2])
        self.g = kern(self.sig); self.g2 = self.g ** 2
        self.sci = [np.load(f"{a.cprep}/sci_{f['k']:02d}.npy", mmap_mode="r") for f in frames]
        self.wgt = [np.load(f"{a.cprep}/wgt_{f['k']:02d}.npy", mmap_mode="r") for f in frames]
        self.infl = 1 + math.pi / (2 * len(frames))

    def planes(self, x0, x1, y0, y1, filt=None):
        n = len(self.frames)
        sci = np.stack([m[y0:y1, x0:x1] for m in self.sci]).astype(np.float32)
        wgt = np.stack([m[y0:y1, x0:x1] for m in self.wgt]).astype(np.float32)
        tm = np.nanmedian(np.where(wgt > 0, sci, np.nan), axis=0); ok = np.isfinite(tm); tm = np.where(ok, tm, 0)
        sky = float(np.median(tm[ok])) if ok.any() else 0; errm = float(np.median(1 / np.sqrt(wgt[wgt > 0]))) if (wgt > 0).any() else 1
        mask = ndi.binary_dilation((tm - sky) > BRIGHT * errm, iterations=3) | ~ok
        wgt[:, mask] = 0; s = np.sqrt(wgt / self.infl)
        Z = np.clip((sci - tm) * s, -CLIP, CLIP)
        if filt is not None:
            from scipy.signal import oaconvolve
            psf = filt[::-1, ::-1].astype(np.float32)[None]
            return (Z, oaconvolve(Z*s, psf, mode="same", axes=(1, 2)),
                    oaconvolve(s*s, psf**2, mode="same", axes=(1, 2)))
        psi = np.stack([ndi.correlate1d(ndi.correlate1d(Z[i] * s[i], self.g, 0, mode="constant"), self.g, 1, mode="constant") for i in range(n)])
        phi = np.stack([ndi.correlate1d(ndi.correlate1d(s[i] ** 2, self.g2, 0, mode="constant"), self.g2, 1, mode="constant") for i in range(n)])
        return Z, psi, phi


OFF = np.arange(-3, 4); DVS = np.arange(-0.6, 0.61, 0.2)
TR = np.array([(ox, oy, dvx, dvy) for ox in OFF for oy in OFF for dvx in DVS for dvy in DVS])   # 2401 tracks


def window(band, xm, ym, vx, vy, pad=12):
    """psi/phi sums for every track in the window, in this band"""
    n = len(band.frames)
    P = np.array([xm, ym])[None, None, :] + TR[:, None, :2] + (np.array([vx, vy])[None, None, :] + TR[:, None, 2:]) * band.tau[None, :, None]
    Q = np.stack([affine(band.frames[i], P[:, i, :]) for i in range(n)], axis=1)          # (tracks, frames, 2) frame pixels
    x0, x1 = int(np.floor(Q[..., 0].min())) - pad, int(np.ceil(Q[..., 0].max())) + pad
    y0, y1 = int(np.floor(Q[..., 1].min())) - pad, int(np.ceil(Q[..., 1].max())) + pad
    if x0 < 0 or y0 < 0 or x1 > 4088 or y1 > 4088:
        return None
    Z, psi, phi = band.planes(x0, x1, y0, y1)
    ix = np.rint(Q[..., 0] - x0).astype(int); iy = np.rint(Q[..., 1] - y0).astype(int)
    kk = np.broadcast_to(np.arange(n)[None, :], ix.shape)
    return psi[kk, iy, ix].sum(1), phi[kk, iy, ix].sum(1), (Z, x0, y0, Q)


def single_track_scale(band, rng, nsamp=400):
    """robust spread of single-track significance at random clean places (rescales nu to sigma)"""
    vals = []
    while len(vals) < nsamp:
        x, y = rng.uniform(200, 3888, 2)
        r = window(band, x, y, *V40, pad=12)
        if r is None: continue
        ps, ph = r[0], r[1]; c = len(TR) // 2      # the centre track only
        if ph[c] > 0: vals.append(ps[c] / math.sqrt(ph[c]))
    v = np.array(vals); return float(1.4826 * np.median(np.abs(v - np.median(v))))


V40 = tuple(m146["drift"]["40"]["px_per_hr"])   # a typical Kuiper Belt path on this detector, for the noise scale
rng = np.random.default_rng(7)
B = [Band(n, fr) for n, fr in sorted(bands.items())]
for b in B:
    b.scale = single_track_scale(b, rng, 150)
    print(f"{b.name}: {len(b.frames)} frames, {b.tau.min():+.1f} to {b.tau.max():+.1f} h from F146 mid; psf sigma {b.sig:.2f} px ({b.nstars} stars); nu scale {b.scale:.3f}", flush=True)
if a.curved:
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run3_east
    run3_east.run(a.prep, a.run, cmeta["reference"], mjd_ref, B, vet)
    sys.exit(0)
results, stamps = [], []
for c in vet:
    per = {}
    tot_ps = np.zeros(len(TR)); tot_ph = np.zeros(len(TR)); vis = []; used = []
    for b in B:
        r = window(b, c["x"], c["y"], c["vx"], c["vy"])
        if r is None: per[b.name] = None; continue
        ps, ph, (Z, x0, y0, Q) = r
        nu = ps / np.sqrt(np.maximum(ph, 1e-12)) / b.scale; j = int(np.argmax(nu))
        per[b.name] = dict(nu=float(nu[j]), track=TR[j].tolist())
        tot_ps += ps / b.scale; tot_ph += ph / b.scale ** 2; used.append(b.name)
        vis.append((b, Z, x0, y0, Q[j]))
    nu_c = tot_ps / np.sqrt(np.maximum(tot_ph, 1e-12)); j = int(np.argmax(nu_c))
    # empirical false-alarm rate of the window maximum at random places, same velocity
    nulls = []
    while len(nulls) < a.nulls:
        x, y = rng.uniform(200, 3888, 2)
        if math.hypot(x - c["x"], y - c["y"]) < 60: continue
        tp = np.zeros(len(TR)); th = np.zeros(len(TR)); okk = True
        for b in B:
            r = window(b, x, y, c["vx"], c["vy"])
            if r is None: okk = False; break
            tp += r[0] / b.scale; th += r[1] / b.scale ** 2
        if okk: nulls.append(float((tp / np.sqrt(np.maximum(th, 1e-12))).max()))
    nulls = np.array(nulls)
    rec = dict(c, confirm_nu=float(nu_c[j]), confirm_track=TR[j].tolist(), per_band=per,
               null_window_max_median=float(np.median(nulls)), null_window_max_p99=float(np.percentile(nulls, 99)),
               false_alarm_rate=float((nulls >= nu_c[j]).mean()), bands_used=used,
               status=('left the detector' if not used else ('confirmed' if nu_c[j] >= 5.0 else 'not confirmed')), confirmed=bool(used and nu_c[j] >= 5.0))
    results.append(rec)
    scores = ", ".join(f"{k} {v['nu']:.1f}" for k, v in per.items() if v)
    print(f"cand ({c['x']:.0f},{c['y']:.0f}) F146 nu {c['nu']:.1f} -> later frames nu {nu_c[j]:.1f} "
          f"[{scores}]  nulls: median {np.median(nulls):.1f}, 99% {np.percentile(nulls, 99):.1f}"
          f" -> {'CONFIRMED' if rec['confirmed'] else 'not confirmed'} (false-alarm {rec['false_alarm_rate']:.3f})", flush=True)
    if a.png:
        row = []
        for b, Z, x0, y0, q in vis:
            n = len(b.frames); S = 10
            tiles = []
            for i in range(n):
                xx, yy = int(round(q[i, 0] - x0)), int(round(q[i, 1] - y0)); st = np.zeros((2 * S + 1, 2 * S + 1), np.float32)
                sub = Z[i, max(yy - S, 0):yy + S + 1, max(xx - S, 0):xx + S + 1]
                st[max(0, S - yy):max(0, S - yy) + sub.shape[0], max(0, S - xx):max(0, S - xx) + sub.shape[1]] = sub
                tiles.append(st)
            row.append(np.mean(tiles, axis=0) * math.sqrt(n))
        stamps.append((rec, row))
json.dump(results, open(f"{a.run}/confirmed.json", "w"), indent=1)
print(sum(r["confirmed"] for r in results), "of", len(results), "confirmed")
if a.png and stamps:
    tile = 21 * 5; canvas = Image.new("L", (tile * 3 + 40, (tile + 22) * len(stamps)), 255); d = ImageDraw.Draw(canvas)
    for r, (rec, row) in enumerate(stamps):
        d.text((2, r * (tile + 22) + 2), f"({rec['x']:.0f},{rec['y']:.0f}) F146 {rec['nu']:.1f} | later {rec['confirm_nu']:.1f}", fill=0)
        for cidx, st in enumerate(row):
            im = (255 * (1 - np.clip(st / max(3.0, st.max()), 0, 1) * 0.95)).astype(np.uint8)
            canvas.paste(Image.fromarray(np.kron(im, np.ones((5, 5), np.uint8))), (cidx * (tile + 20), r * (tile + 22) + 20))
    canvas.save(a.png)
