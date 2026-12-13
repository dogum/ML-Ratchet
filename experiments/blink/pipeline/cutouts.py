"""Keep small per-frame cutouts around each confirmed object, and around reference stars near it, before the frame
arrays are deleted. Astrometry (astrometry.py) then runs on these without downloading the night again.

Usage: python -I cutouts.py <f146 prepdir> <confirm prepdir> <rundir> <out folder> --tag main|mirror --ref-wcs <_wcs.asdf>

For each object in <rundir>/confirmed.json marked confirmed:
  - one box around its whole track, first F146 frame to last F158 frame, padded 24 px, cut at the same pixels in every
    frame (all 120 frames of this pointing sit within 0.2 px of each other; the exact maps are stored);
  - 15x15 px boxes around up to 16 isolated, unsaturated stars within 600 px of the track, for local registration;
  - per frame: filter, mid-time, sky, err_med, and the map from reference pixels to that frame's pixels
    (a translation for F146 frames, the affine fit for the later frames);
  - a 5x5 grid of reference pixels over the box with their RA/Dec from the reference frame's WCS.
Arrays are float16 (weights clipped to 6e4). Output: <out>/<tag>_<x>_<y>.npz, a few MB each. Never committed.
"""
import argparse, json, math, os, warnings
import numpy as np
from scipy import ndimage as ndi

warnings.filterwarnings("ignore")
import asdf

ap = argparse.ArgumentParser(); ap.add_argument("prep"); ap.add_argument("cprep"); ap.add_argument("run"); ap.add_argument("out")
ap.add_argument("--tag", default="main"); ap.add_argument("--ref-wcs", required=True); ap.add_argument("--pad", type=int, default=24)
ap.add_argument("--f146-only", action="store_true", help="Keep only registered search frames for Run 3 photometry")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
N = 4088; S = 7                                            # star boxes are 2S+1 = 15 px
m146 = json.load(open(f"{a.prep}/meta.json")); cm = json.load(open(f"{a.cprep}/meta.json"))
fr146 = m146["frames"]; mx, my = np.median([f["dx"] for f in fr146]), np.median([f["dy"] for f in fr146])
FR = [k for k, f in enumerate(fr146) if math.hypot(f["dx"] - mx, f["dy"] - my) <= 0.15]
REF = FR[0]; mjd_ref = float(np.mean([fr146[k]["mjd_mid"] for k in FR]))
w = asdf.open(a.ref_wcs).tree["roman"]["wcs_l2"]

# one table of frames: F146 (translation from reference pixels) then the later frames (affine from reference pixels)
frames = []
for k, f in enumerate(fr146):
    A = [[1.0, 0.0], [0.0, 1.0], [f["dx"] - fr146[REF]["dx"], f["dy"] - fr146[REF]["dy"]]]
    frames.append(dict(band="F146", k=k, folder=a.prep, mjd=f["mjd_mid"], sky=f["sky"], err=f["err_med"], A=A, kept=k in FR, file=f["file"]))
for f in cm["frames"]:
    frames.append(dict(band=f["filter"], k=f["k"], folder=a.cprep, mjd=f["mjd_mid"], sky=f["sky"], err=f["err_med"], A=f["affine"], kept=True, file=f["file"]))
if a.f146_only:
    frames = [f for f in frames if f["band"] == "F146" and f["kept"]]
    REF = 0
tau = np.array([(f["mjd"] - mjd_ref) * 24 for f in frames])
mm = lambda f, kind: np.load(f"{f['folder']}/{kind}_{f['k']:02d}.npy", mmap_mode="r")


def track(c, t):
    """reference-pixel position at hours t: the F146 track, then each later band's own best confirmation track"""
    p = np.array([c["x"], c["y"]], float); v = np.array([c["vx"], c["vy"]], float)
    out = np.zeros((len(t), 2))
    for i, (ti, f) in enumerate(zip(t, frames)):
        pb = (c.get("per_band") or {}).get(f["band"])
        if f["band"] == "F146" or not pb:
            out[i] = p + v * ti
        else:
            ox, oy, dvx, dvy = pb["track"]; out[i] = p + [ox, oy] + (v + [dvx, dvy]) * ti
    return out


ref_sci = mm(frames[REF], "sci"); ref_wgt = mm(frames[REF], "wgt")
conf = [c for c in json.load(open(f"{a.run}/confirmed.json")) if c.get("confirmed")]
for c in conf:
    P = track(c, tau)
    x0, x1 = int(max(0, np.floor(P[:, 0].min()) - a.pad)), int(min(N, np.ceil(P[:, 0].max()) + a.pad + 1))
    y0, y1 = int(max(0, np.floor(P[:, 1].min()) - a.pad)), int(min(N, np.ceil(P[:, 1].max()) + a.pad + 1))
    # reference stars: local maxima 30-250 sigma in the reference frame, isolated, clean, near but off the track
    mid = P.mean(0); R = 600
    X0, X1, Y0, Y1 = int(max(S + 1, mid[0] - R)), int(min(N - S - 1, mid[0] + R)), int(max(S + 1, mid[1] - R)), int(min(N - S - 1, mid[1] + R))
    sub = np.asarray(ref_sci[Y0:Y1, X0:X1], np.float32) - frames[REF]["sky"]; wsub = np.asarray(ref_wgt[Y0:Y1, X0:X1], np.float32)
    lvl = sub / frames[REF]["err"]
    pk = (sub == ndi.maximum_filter(sub, 9)) & (lvl > 30) & (lvl < 250)
    bad = ndi.binary_dilation(wsub <= 0, iterations=S + 1)
    cand = []
    for yy, xx in zip(*np.nonzero(pk & ~bad)):
        X, Y = xx + X0, yy + Y0
        if min(np.hypot(P[:, 0] - X, P[:, 1] - Y)) < 25: continue
        box = lvl[max(0, yy - 10):yy + 11, max(0, xx - 10):xx + 11]
        if (box > 0.25 * lvl[yy, xx]).sum() > 30: continue          # blended or extended
        cand.append((float(lvl[yy, xx]), X, Y))
    cand.sort(reverse=True); stars = np.array([[X, Y] for _, X, Y in cand[:16]], int).reshape(-1, 2)
    osci = np.zeros((len(frames), y1 - y0, x1 - x0), np.float16); owgt = np.zeros_like(osci)
    ssci = np.zeros((len(frames), len(stars), 2 * S + 1, 2 * S + 1), np.float16); swgt = np.zeros_like(ssci)
    for i, f in enumerate(frames):
        s_, w_ = mm(f, "sci"), mm(f, "wgt")
        osci[i] = np.asarray(s_[y0:y1, x0:x1], np.float32); owgt[i] = np.minimum(np.asarray(w_[y0:y1, x0:x1], np.float32), 6e4)
        for j, (X, Y) in enumerate(stars):
            ssci[i, j] = np.asarray(s_[Y - S:Y + S + 1, X - S:X + S + 1], np.float32); swgt[i, j] = np.minimum(np.asarray(w_[Y - S:Y + S + 1, X - S:X + S + 1], np.float32), 6e4)
    gx, gy = np.meshgrid(np.linspace(x0, x1 - 1, 5), np.linspace(y0, y1 - 1, 5))
    sky = np.array([w(float(px), float(py)) for px, py in zip(gx.ravel(), gy.ravel())])
    name = f"{a.out}/{a.tag}_{int(round(c['x']))}_{int(round(c['y']))}.npz"
    np.savez_compressed(name, obj_sci=osci, obj_wgt=owgt, box=np.array([x0, y0]), star_xy=stars, star_sci=ssci, star_wgt=swgt,
                        wcs_pix=np.c_[gx.ravel(), gy.ravel()], wcs_sky=sky, tau=tau, mjd=np.array([f["mjd"] for f in frames]),
                        band=np.array([f["band"] for f in frames]), sky=np.array([f["sky"] for f in frames]), err=np.array([f["err"] for f in frames]),
                        A=np.array([f["A"] for f in frames]), kept=np.array([f["kept"] for f in frames]), mjd_ref=mjd_ref,
                        cand=json.dumps({k: c[k] for k in ("x", "y", "vx", "vy", "nu", "mag", "per_band", "confirm_nu") if k in c}))
    print(f"{a.tag} ({c['x']:.0f},{c['y']:.0f}): box {x1 - x0}x{y1 - y0} px, {len(stars)} stars, {os.path.getsize(name) / 1e6:.1f} MB", flush=True)
print("cutouts:", len(conf), "objects")
