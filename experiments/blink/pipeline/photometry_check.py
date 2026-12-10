"""How faint the search's magnitudes read, measured on the real objects and on stars in the same frames.

Usage (from experiments/blink): python -I pipeline/photometry_check.py [--out results/photometry_check.json]

The search's magnitude comes from the shift-and-stack matched filter at the best integer-pixel path, divided by the
filter's response to the average star (CFLUX in search.py). Planted movers come back about 0.6 mag fainter than
planted. That loss comes from the search (integer shifts, the 0.8 px/hr path grid, reading the peak at a whole pixel)
plus, for plants only, the linear interpolation used to place them. This script measures the real objects instead:

  1. each object's F146 frames are put on one grid with its fitted track and averaged (sub-pixel, as in astrometry.py);
  2. the median template that removes the stars leaves out, pixel by pixel, the frames in which the object is within
     5 px (keeping at least the 6 frames with it farthest away), so the object does not subtract its own light (the
     plain median used by the search and astrometry.py does);
     no clipping; the flux inside 3 px of the fitted centre is measured, background from a ring 6-9 px out;
  3. stars in the same cutouts, stacked the same way, give the ratio of flux inside 3 px to flux in a 13 x 13 box
     (the box the search's PSF is normalised to); dividing by it gives the object's total flux on the search's scale;
  4. the magnitude uses the detector's own zero point (results/zeropoints.json); the search used 26.977 everywhere;
  5. check: a fake mover of known flux is planted 12 px beside each object's track and measured the same way; the
     median recovered fraction calibrates the method, and the scatter sets the error bars (the template made from
     fewer frames adds noise the pixel weights don't know about).

Needs the cutouts in work/cutouts/ (pipeline/cutouts.py) and astrometry results in results/.
"""
import argparse, glob, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import astrometry as A                                   # noqa: E402  (Cut, gfit, sample)

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ZP = 26.977
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/photometry_check.json")
ap.add_argument("--limit", type=int, default=0, help="stop after this many objects (testing)"); a = ap.parse_args()


def apflux(S, V, x, y, radii=(2.0, 3.0, 4.0), ring=(6.0, 9.0), sub=8):
    """flux inside each radius around (x, y), sub-sampled pixel weights, ring median subtracted; and its error"""
    H, W = S.shape; yy, xx = np.mgrid[0:H, 0:W]
    o = (np.arange(sub) + 0.5) / sub - 0.5; dx = xx[..., None, None] + o[None, None, None, :] - x; dy = yy[..., None, None] + o[None, None, :, None] - y
    r2 = dx ** 2 + dy ** 2; rr = np.hypot(xx - x, yy - y)
    bg_m = (rr >= ring[0]) & (rr <= ring[1]) & np.isfinite(S)
    bg = float(np.median(S[bg_m])) if bg_m.sum() > 10 else 0.0
    out = {}
    for r in radii:
        fr = (r2 <= r * r).mean(axis=(2, 3)); ok = np.isfinite(S) & np.isfinite(V)
        if (fr[~ok] > 0).any():
            out[r] = (float("nan"), float("nan")); continue
        out[r] = (float(((S - bg) * fr)[ok].sum()), float(np.sqrt((V * fr * fr)[ok].sum())))
    return out, bg


def masked_stack(cut, p_e, t_e, v, band="F146", half=9, rmask=5.0):
    """like Cut.stack, but the median template at each pixel leaves out the frames in which the object is within rmask
    px of it, so the object's own light is not subtracted from itself"""
    idx = np.nonzero(cut.band == band)[0]; reg, okw = [], []
    for i in idx:
        X, Y = cut.to_frame(i, cut.gx, cut.gy)
        reg.append(A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1]))
        okw.append(A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999)
    reg, okw = np.array(reg), np.array(okw)
    pos = np.array([p_e + v * (cut.tau[i] - t_e) for i in idx])                       # object, reference pixels, per frame
    dist = np.where(okw, np.hypot(cut.gx[None] - pos[:, 0, None, None], cut.gy[None] - pos[:, 1, None, None]), -1.0)
    # frames with the object at least rmask px away; where fewer than NMIN are left (the middle of a slow mover's
    # track), the NMIN frames with the object farthest away. Never an empty median: an empty one would leave the sky in.
    NMIN = 6; far = dist >= rmask; kth = np.sort(dist, 0)[-NMIN] if len(idx) >= NMIN else np.full(dist.shape[1:], 0.0)
    use = np.where(far.sum(0) >= NMIN, far, (dist >= kth[None]) & (dist >= 0))
    tm = np.nanmedian(np.where(use, reg, np.nan), 0)
    hy, hx = np.mgrid[-half:half + 1, -half:half + 1]; X0 = p_e[0] + hx; Y0 = p_e[1] + hy; D, Wt = [], []
    for k, i in enumerate(idx):
        Xr, Yr = X0 + v[0] * (cut.tau[i] - t_e), Y0 + v[1] * (cut.tau[i] - t_e)
        X, Y = cut.to_frame(i, Xr, Yr)
        s_ = A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1]); w = A.sample(cut.wgt[i], X - cut.box[0], Y - cut.box[1])
        ok = A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999
        t_ = A.sample(np.nan_to_num(tm), Xr - cut.box[0], Yr - cut.box[1]); tok = A.sample(np.isfinite(tm).astype(np.float32), Xr - cut.box[0], Yr - cut.box[1]) > 0.999
        D.append(s_ - t_); Wt.append(np.where(ok & tok, w, 0))
    D, Wt = np.array(D), np.array(Wt); sw = Wt.sum(0)
    S = np.where(sw > 0, (Wt * D).sum(0) / np.maximum(sw, 1e-12), np.nan)
    return S, np.where(sw > 0, 1 / np.maximum(sw, 1e-12), np.nan)


def fake_check(cut, p_e, t_e, v, flux=1.0, across=12.0):
    """plant a pixel-integrated Gaussian mover (sigma 0.70 px: all its light inside 3 px) 12 px across the object's track,
    rebuild the F146 median template with it in, and measure it both ways: recovered / planted flux"""
    nrm = np.array([-v[1], v[0]]) / max(np.hypot(*v), 1e-9); q0 = p_e - v * t_e + across * nrm
    cut.inject(lambda i: q0 + v * cut.tau[i], flux)
    reg = []
    for i in np.nonzero(cut.band == "F146")[0]:
        X, Y = cut.to_frame(i, cut.gx, cut.gy)
        s_ = A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1]); okw = A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999
        reg.append(np.where(okw, s_, np.nan))
    cut.tmpl["F146"] = np.nan_to_num(np.nanmedian(np.array(reg), 0))
    q_e = q0 + v * t_e; S, V, _, _ = cut.stack("F146", q_e, t_e, v, half=9); Sm, Vm = masked_stack(cut, q_e, t_e, v)
    f1, _ = apflux(S, V, 9, 9, radii=(3.0,)); f2, _ = apflux(Sm, Vm, 9, 9, radii=(3.0,))
    return dict(full=f1[3.0][0] / flux, masked=f2[3.0][0] / flux, masked_err=f2[3.0][1] / flux)


def star_ratios(cut, band="F146"):
    """per star: flux within 3 px / flux in a 13x13 box, from the band's frames stacked on the reference grid"""
    S7 = (cut.ssci.shape[-1] - 1) // 2; out = []
    idx = np.nonzero(cut.band == band)[0]
    for j, (Xc, Yc) in enumerate(cut.sxy):
        hy, hx = np.mgrid[-S7:S7 + 1, -S7:S7 + 1]; Xr, Yr = Xc + hx, Yc + hy; D, Wt = [], []
        for i in idx:
            X, Y = cut.to_frame(i, Xr, Yr); ax, ay = X - (Xc - S7), Y - (Yc - S7)
            img = cut.ssci[i, j]; sky = float(np.median(np.r_[img[0], img[-1], img[:, 0], img[:, -1]]))
            D.append(A.sample(img, ax, ay) - sky); okw = A.sample((cut.swgt[i, j] > 0).astype(np.float32), ax, ay) > 0.999
            Wt.append(np.where(okw, A.sample(cut.swgt[i, j], ax, ay), 0))
        D, Wt = np.array(D), np.array(Wt); sw = Wt.sum(0)
        if (sw[1:-1, 1:-1] <= 0).any():
            continue
        St = (Wt * D).sum(0) / np.maximum(sw, 1e-12); Vt = np.where(sw > 0, 1 / np.maximum(sw, 1e-12), np.inf)
        p, e, chi2 = A.gfit(St, Vt, S7, S7, half=5)
        if not (S7 - 1 < p[0] < S7 + 1 and S7 - 1 < p[1] < S7 + 1 and 0.5 <= p[3] <= 1.2):
            continue
        ix, iy = int(round(p[0])), int(round(p[1]))
        box = St[iy - 6:iy + 7, ix - 6:ix + 7]
        if box.shape != (13, 13):
            continue
        edge = np.r_[St[0], St[-1], St[:, 0], St[:, -1]]
        if edge.max() > 0.02 * St.max():                 # a neighbour inside the stamp
            continue
        f, _ = apflux(St, Vt, p[0], p[1], radii=(3.0,), ring=(6.6, 7.5))
        tot = float(box.sum() - np.median(edge) * 169); peak_snr = float(St.max() / math.sqrt(Vt[iy, ix]))
        if tot > 0 and 30 < peak_snr < 2000:
            out.append(dict(ratio3=f[3.0][0] / tot, total=tot, peak_snr=peak_snr, sigma=float(p[3])))
    return out


def track_from_astrometry(r):
    """F146 epoch position and the 3-epoch straight-line velocity from an astrometry record"""
    ep = r["epochs"]; T = np.array([ep[b]["t"] for b in ep]); P = np.array([[ep[b]["x_cor"], ep[b]["y_cor"]] for b in ep])
    Am = np.c_[np.ones_like(T), T]; cx = np.linalg.lstsq(Am, P[:, 0], rcond=None)[0]; cy = np.linalg.lstsq(Am, P[:, 1], rcond=None)[0]
    return np.array([ep["F146"]["x"], ep["F146"]["y"]]), float(ep["F146"]["t"]), np.array([cx[1], cy[1]])


cat = {(o["det"], round(o["x"]), round(o["y"])): o for o in json.load(open(f"{root}/results/field_catalog.json"))}
ast = {}
for f in glob.glob(f"{root}/results/run1/astrometry.json") + glob.glob(f"{root}/results/run2/wfi*/astrometry.json"):
    det = "wfi07" if "/run1/" in f else f.split("/")[-2]
    for r in json.load(open(f)):
        if r.get("label") == "real":
            ast[(det, round(r["x"]), round(r["y"]))] = r
rows, stars = [], []
files = sorted(glob.glob(f"{root}/work/cutouts/wfi[0-9][0-9]/main_*.npz"))
for n, path in enumerate(files):
    det = path.split("/")[-2]; xs, ys = path.split("/")[-1][5:-4].split("_"); key = (det, int(xs), int(ys))
    o, r = cat.get(key), ast.get(key)
    if o is None or r is None or "F146" not in r.get("epochs", {}):
        continue
    cut = A.Cut(path)
    p_e, t_e, v = track_from_astrometry(r)
    S, V, X0, Y0 = cut.stack("F146", p_e, t_e, v, half=9)                         # as astrometry.py: full-median template, 4-sigma clip
    h = S.shape[0] // 2; p, e, chi2 = A.gfit(S, V, h, h)
    if not (abs(p[0] - h) < 2 and abs(p[1] - h) < 2):
        p = [h, h]
    fl, bg = apflux(S, V, p[0], p[1])
    Sm, Vm = masked_stack(cut, p_e, t_e, v)                                          # template without the object, no clip
    flm, _ = apflux(Sm, Vm, p[0], p[1])
    st = star_ratios(cut); stars += [dict(s, det=det) for s in st]
    fk = fake_check(cut, p_e, t_e, v)                                                # changes cut.sci: after everything else
    rows.append(dict(id=o["id"], det=det, x=o["x"], y=o["y"], fake=fk, mag_search=o.get("mag_search", o["mag"]), nu146=o["nu146"],
                     flux_search=10 ** (-0.4 * (o.get("mag_search", o["mag"]) - ZP)),
                     ap2=fl[2.0][0], ap3=fl[3.0][0], ap3_err=fl[3.0][1], ap4=fl[4.0][0], bg=bg, ap3_masked=flm[3.0][0], ap3_masked_err=flm[3.0][1], ap4_masked=flm[4.0][0], gauss_flux=float(r["epochs"]["F146"]["flux"]),
                     gauss_sigma=float(r["epochs"]["F146"]["sigma"]), n_stars=len(st), star_ratio3=float(np.median([s["ratio3"] for s in st])) if st else None))
    print(f"{len(rows):3d} {det} #{o['id']:3d}  search {rows[-1]['mag_search']:.2f}  ap3 {fl[3.0][0]:.3f}±{fl[3.0][1]:.3f}  stars {len(st)}", flush=True)
    if a.limit and len(rows) >= a.limit:
        break

# the two bodies drifting east: positions from the curved-track stops (results/run2/<det>/curve_scan_mirror.json)
def t_band(cut, b):
    idx = np.nonzero(cut.band == b)[0]; w = np.array([np.median(cut.wgt[i][cut.wgt[i] > 0]) if (cut.wgt[i] > 0).any() else 0 for i in idx])
    return float(np.average(cut.tau[idx], weights=w))


for o in json.load(open(f"{root}/results/prograde_catalog.json")):
    name = f"mirror_{round(o['x'])}_{round(o['y'])}.npz"
    cands = sorted(glob.glob(f"{root}/work/cutouts/{o['det']}*/{name}"), key=lambda f: "_p2" not in f and "_p" not in f.split("/")[-2])
    scans = {sc["file"]: sc for sc in json.load(open(f"{root}/results/run2/{o['det']}/curve_scan_mirror.json"))["scans"]}
    if not cands or name not in scans:
        continue
    cut = A.Cut(cands[0]); st_ = scans[name]["stops"]
    t1, t2 = t_band(cut, "F146"), t_band(cut, "F106")
    p_e = np.array(st_["F146"][:2]); v = (np.array(st_["F106"][:2]) - p_e) / (t2 - t1)
    S, V, _, _ = cut.stack("F146", p_e, t1, v, half=9); h = S.shape[0] // 2; p, e, chi2 = A.gfit(S, V, h, h)
    if not (abs(p[0] - h) < 2 and abs(p[1] - h) < 2):
        p = [h, h]
    fl, bg = apflux(S, V, p[0], p[1]); Sm, Vm = masked_stack(cut, p_e, t1, v); flm, _ = apflux(Sm, Vm, p[0], p[1])
    st = star_ratios(cut)
    rows.append(dict(id=o["id"], det=o["det"], x=o["x"], y=o["y"], mag_search=o.get("mag_search", o["mag"]), nu146=o["nu146"],
                     flux_search=10 ** (-0.4 * (o.get("mag_search", o["mag"]) - ZP)),
                     ap2=fl[2.0][0], ap3=fl[3.0][0], ap3_err=fl[3.0][1], ap4=fl[4.0][0], bg=bg, ap3_masked=flm[3.0][0], ap3_masked_err=flm[3.0][1],
                     ap4_masked=flm[4.0][0], gauss_flux=None, gauss_sigma=None, n_stars=len(st),
                     star_ratio3=float(np.median([s["ratio3"] for s in st])) if st else None, cutout=cands[0].split("/")[-2] + "/" + name))
    print(f"{len(rows):3d} {o['det']} {o['id']}  search {rows[-1]['mag_search']:.2f}  masked ap3 {flm[3.0][0]:.3f}±{flm[3.0][1]:.3f}", flush=True)

R3 = float(np.median([s["ratio3"] for s in stars]))
ZPS = json.load(open(f"{root}/results/zeropoints.json"))          # per-detector AB zero points (pipeline/zeropoints.py)
fk = [q["fake"] for q in rows if q.get("fake") and np.isfinite(q["fake"]["masked"])]
rec = float(np.median([f["masked"] for f in fk])); rec_full = float(np.median([f["full"] for f in fk]))
pull = np.array([(f["masked"] - rec) / f["masked_err"] for f in fk]); kerr = float(1.4826 * np.median(np.abs(pull)))   # true scatter / quoted error
for q in rows:
    q["flux_total"] = q["ap3_masked"] / (q["star_ratio3"] or R3) / rec
    q["zp"] = ZPS[q["det"]]["F146"]["zp"]                             # the search used 26.977 on every detector
    q["mag_total"] = q["zp"] - 2.5 * math.log10(q["flux_total"]) if q["flux_total"] > 0 else None
    q["mag_total_err"] = 1.0857 * max(kerr, 1.0) * q["ap3_masked_err"] / q["ap3_masked"] if q["ap3_masked"] > 0 else None
    q["offset"] = 2.5 * math.log10(q["flux_total"] / q["flux_search"]) if q["flux_total"] > 0 else None   # light the search misses, in mag
    q["self_subtraction"] = 1 - q["ap3"] / q["ap3_masked"] if q["ap3_masked"] > 0 and np.isfinite(q["ap3"]) else None
good = [q for q in rows if q["offset"] is not None and q["nu146"] >= 15 and isinstance(q["id"], int)]
off = np.array([q["offset"] for q in good]); ms = np.array([q["mag_search"] for q in good])
ss = [q["self_subtraction"] for q in good if q["self_subtraction"] is not None]
summary = dict(n_objects=len(rows), n_good=len(good), stars=len(stars), star_ratio3_median=round(R3, 4),
               fake_movers=len(fk), fake_recovered_masked=round(rec, 3), fake_recovered_full_template=round(rec_full, 3),
               fake_recovered_err=round(float(1.2533 * np.std([f["masked"] for f in fk]) / math.sqrt(len(fk))), 3), error_scale=round(kerr, 2),
               self_subtraction_median=round(float(np.median(ss)), 3) if ss else None,
               star_ratio3_spread=round(float(np.percentile([s["ratio3"] for s in stars], 84) - np.percentile([s["ratio3"] for s in stars], 16)) / 2, 4),
               offset_median=round(float(np.median(off)), 3), offset_mean=round(float(np.mean(off)), 3),
               offset_err=round(float(1.2533 * np.std(off) / math.sqrt(len(off))), 3), offset_sd=round(float(np.std(off)), 3),
               by_mag=[dict(range=[lo, lo + 0.5], n=int(((ms >= lo) & (ms < lo + 0.5)).sum()),
                            median=round(float(np.median(off[(ms >= lo) & (ms < lo + 0.5)])), 3) if ((ms >= lo) & (ms < lo + 0.5)).sum() else None)
                       for lo in (25.0, 25.5, 26.0, 26.5, 27.0, 27.5)])
json.dump(dict(note=__doc__.split("\n\n")[1].replace("\n", " "), summary=summary, objects=rows, stars=stars), open(a.out, "w"), indent=1)
print(json.dumps(summary, indent=1))
