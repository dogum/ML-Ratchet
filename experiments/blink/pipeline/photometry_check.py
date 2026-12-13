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
from aperture import apflux, masked_stack, star_ratios, fake_check
import astrometry as A                                   # noqa: E402  (Cut, gfit, sample)

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ZP = 26.977
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/photometry_check.json")
ap.add_argument("--limit", type=int, default=0, help="stop after this many objects (testing)"); a = ap.parse_args()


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
