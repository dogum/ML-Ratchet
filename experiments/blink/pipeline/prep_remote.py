"""Prepare one detector's frames straight from the public bucket, without whole-file downloads.

Usage:
  python -I prep_remote.py <program> <list> <outdir>                       # search frames (float32), plus geometry
  python -I prep_remote.py <program> <list> <outdir> --f16 --ref <wcs.asdf> # later frames for confirmation (float16)

<list> holds cal-file names (one per line). For each: `data`, `dq` and `err` come from the cal file by range requests
(rangeio.py); the WCS, exposure times and ephemeris come from the matching ~50 KB `_wcs.asdf` file. Output matches
prep.py (search mode) or confirm_prep.py (confirmation mode).
"""
import argparse, json, os, sys, warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rangeio  # noqa: E402
import asdf  # noqa: E402
from astropy.time import Time  # noqa: E402
from roman_datamodels import dqflags  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("program"); ap.add_argument("list"); ap.add_argument("out")
ap.add_argument("--f16", action="store_true"); ap.add_argument("--ref", default=""); ap.add_argument("--workers", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); wdir = os.path.join(a.out, "wcs"); os.makedirs(wdir, exist_ok=True)
BASE = f"https://stpubdata.s3.amazonaws.com/roman/public/{a.program}/L2/"
names = open(a.list).read().split()
BAD = 0
for f in ("DO_NOT_USE", "SATURATED", "JUMP_DET", "GW_AFFECTED_DATA", "HOT", "WARM", "DEAD", "TELEGRAPH", "OTHER_BAD_PIXEL",
          "NO_LIN_CORR", "NO_GAIN_VALUE", "UNRELIABLE_FLAT", "NON_SCIENCE", "REFERENCE_PIXEL"):
    if hasattr(dqflags.pixel, f): BAD |= int(getattr(dqflags.pixel, f).value)


def wcs_file(name):
    w = name.replace("_cal.asdf", "_wcs.asdf"); p = os.path.join(wdir, w)
    if not os.path.exists(p):
        body, _ = rangeio.get(BASE + w); open(p, "wb").write(body)
    return p


def fetch(name):
    arr = rangeio.read_arrays(BASE + name, ("data", "dq", "err")); arr["wcsfile"] = wcs_file(name); return name, arr


grid = np.array([(x, y) for x in (300, 2043.5, 3800) for y in (300, 2043.5, 3800)])
meta = {"program": a.program, "files": names, "bad_mask_bits": BAD, "frames": [], "source": "range reads + _wcs.asdf"}
ref = None
if a.ref:
    rw = asdf.open(a.ref).tree["roman"]["wcs_l2"]; ref_sky = [rw(x, y) for x, y in grid]; meta["reference"] = os.path.basename(a.ref)
def bounded_fetch(executor, filenames, workers):
    """Keep frame order, but limit unconsumed arrays if one exposure stalls."""
    source = iter(filenames)
    pending = deque(executor.submit(fetch, name) for _, name in zip(range(workers), source))
    while pending:
        pair = pending.popleft().result()
        name = next(source, None)
        if name is not None:
            pending.append(executor.submit(fetch, name))
        yield pair


with ThreadPoolExecutor(max_workers=a.workers) as ex:
    for k, (name, arr) in enumerate(bounded_fetch(ex, names, a.workers)):
        sci = arr["data"].astype(np.float32); err = arr["err"].astype(np.float32); dq = arr["dq"]
        bad = ((dq & BAD) != 0) | ~np.isfinite(sci) | ~np.isfinite(err) | (err <= 0)
        wgt = np.where(bad, 0, 1.0 / np.maximum(err, 1e-6) ** 2).astype(np.float32); sci[bad] = 0
        dt = np.float16 if a.f16 else np.float32
        np.save(f"{a.out}/sci_{k:02d}.npy", sci.astype(dt)); np.save(f"{a.out}/wgt_{k:02d}.npy", wgt.astype(dt))
        tree = asdf.open(arr["wcsfile"]).tree["roman"]; w = tree["wcs_l2"]; mm = tree["meta"]
        t0, t1 = Time(mm["exposure"]["start_time"]), Time(mm["exposure"]["end_time"])
        fr = dict(k=k, file=name, filter=str(mm["instrument"]["optical_element"]), mjd_mid=float((t0 + (t1 - t0) / 2).mjd),
                  texp=float(mm["exposure"]["effective_exposure_time"]), sky=float(np.median(sci[~bad])),
                  err_med=float(np.median(err[~bad])), frac_bad=float(bad.mean()))
        if a.ref:                                     # confirmation: affine map reference pixels -> this frame's pixels
            q = np.array([w.invert(ra, dec) for ra, dec in ref_sky]); A = np.c_[grid, np.ones(len(grid))]
            coef = np.linalg.lstsq(A, q, rcond=None)[0]; fr.update(affine=coef.tolist(), resid=float(np.abs(A @ coef - q).max()))
            off = A[4] @ coef - grid[4]; tag = f"center offset {off[0]:+.2f},{off[1]:+.2f}"
        else:                                         # search: translation vs frame 0
            if k == 0:
                w0 = w; sky0 = [w0(x, y) for x, y in grid]; eph = mm["ephemeris"]; meta["frame0_wcs"] = arr["wcsfile"]
            off = np.array([np.array(w.invert(ra, dec)) - g for (ra, dec), g in zip(sky0, grid)])
            fr.update(dx=float(off[:, 0].mean()), dy=float(off[:, 1].mean()), dspread=float(np.abs(off - off.mean(0)).max()))
            tag = f"dx={fr['dx']:+.3f} dy={fr['dy']:+.3f} spread={fr['dspread']:.3f}"
        meta["frames"].append(fr)
        print(k, fr["filter"], name[-34:], tag, f"sky={fr['sky']:.3f} err={fr['err_med']:.4f} bad={fr['frac_bad']:.3f}", flush=True)

if not a.ref:   # geometry for the search: ecliptic direction and expected drift (same model as drift.py)
    from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic
    import astropy.units as u
    ra_c, dec_c = w0(2043.5, 2043.5); t0 = Time(meta["frames"][0]["mjd_mid"], format="mjd")
    c = SkyCoord(ra_c * u.deg, dec_c * u.deg).transform_to(BarycentricMeanEcliptic(equinox=t0))
    c2 = SkyCoord(c.lon + 10 * u.arcsec, c.lat, frame=BarycentricMeanEcliptic(equinox=t0)).icrs
    p2 = np.array(w0.invert(c2.ra.deg, c2.dec.deg)) - np.array([2043.5, 2043.5]); meta["ecl_dir_px"] = (p2 / np.hypot(*p2)).tolist()
    meta["center"] = dict(ra=float(ra_c), dec=float(dec_c), lam=float(c.lon.deg), beta=float(c.lat.deg))
    O = np.array([eph["spatial_x"], eph["spatial_y"], eph["spatial_z"]], float); V = np.array([eph["velocity_x"], eph["velocity_y"], eph["velocity_z"]], float)
    uvec = SkyCoord(ra_c * u.deg, dec_c * u.deg).cartesian.xyz.value
    GM, AUkm = 1.32712440018e11, 1.495978707e8; eps = np.radians(23.4392911); npole = np.array([0, -np.sin(eps), np.cos(eps)])
    pc = np.array(w0.invert(ra_c, dec_c)); drift = {}
    for r_au in (15, 20, 25, 30, 40, 50, 70, 100, 150, 300):
        r = r_au * AUkm; b = O @ uvec; D = -b + np.sqrt(b * b - O @ O + r * r); Pp = O + D * uvec
        tang = np.cross(npole, Pp / np.linalg.norm(Pp)); vp = np.sqrt(GM / r) * tang / np.linalg.norm(tang)
        d1 = (Pp + vp * 3600) - (O + V * 3600); d1 /= np.linalg.norm(d1)
        s1 = SkyCoord(x=d1[0], y=d1[1], z=d1[2], representation_type="cartesian").spherical
        p1 = np.array(w0.invert(s1.lon.deg, s1.lat.deg)) - pc
        drift[str(r_au)] = dict(px_per_hr=p1.tolist(), arcsec_per_hr=float(np.hypot(*p1) * 0.1089), delta_au=float(D / AUkm))
    meta["drift"] = drift
    meta["elongation_deg"] = float(np.degrees(np.arccos(np.clip((-O / np.linalg.norm(O)) @ uvec, -1, 1))))
    print("ecliptic +lon direction:", [round(v, 4) for v in meta["ecl_dir_px"]], "elongation", round(meta["elongation_deg"], 1), "40 AU drift",
          [round(v, 2) for v in drift["40"]["px_per_hr"]], flush=True)
json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
print("done")
