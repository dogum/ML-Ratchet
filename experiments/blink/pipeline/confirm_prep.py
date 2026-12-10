"""Prepare the later, independent frames (other filters) for confirmation.

Usage: python -I confirm_prep.py <list> <rawdir> <outdir> <reference cal file>

Per frame: sci_KK.npy and wgt_KK.npy as float16 (noise is far above float16 rounding), plus meta.json with
mid-times, filter, and an affine map from reference-frame pixels to this frame's pixels (fit to 9 WCS points).
"""
import json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
import roman_datamodels as rdm
from roman_datamodels import dqflags
from astropy.time import Time

lst, rawdir, out, ref = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
names = open(lst).read().split()
BAD = 0
for f in ("DO_NOT_USE", "SATURATED", "JUMP_DET", "GW_AFFECTED_DATA", "HOT", "WARM", "DEAD", "TELEGRAPH", "OTHER_BAD_PIXEL",
          "NO_LIN_CORR", "NO_GAIN_VALUE", "UNRELIABLE_FLAT", "NON_SCIENCE", "REFERENCE_PIXEL"):
    if hasattr(dqflags.pixel, f): BAD |= int(getattr(dqflags.pixel, f).value)
w_ref = rdm.open(ref).meta.wcs
pts = np.array([(x, y) for x in (300, 2043.5, 3800) for y in (300, 2043.5, 3800)])
sky = [w_ref(x, y) for x, y in pts]
meta = {"reference": os.path.basename(ref), "frames": []}
for k, n in enumerate(names):
    m = rdm.open(os.path.join(rawdir, n))
    sci = np.asarray(m.data, dtype=np.float32); err = np.asarray(m.err, dtype=np.float32); dq = np.asarray(m.dq)
    bad = ((dq & BAD) != 0) | ~np.isfinite(sci) | ~np.isfinite(err) | (err <= 0)
    wgt = np.where(bad, 0, 1.0 / np.maximum(err, 1e-6) ** 2)
    sci[bad] = 0
    np.save(f"{out}/sci_{k:02d}.npy", sci.astype(np.float16)); np.save(f"{out}/wgt_{k:02d}.npy", wgt.astype(np.float16))
    q = np.array([m.meta.wcs.invert(ra, dec) for ra, dec in sky])
    A = np.c_[pts, np.ones(len(pts))]
    coef, res, *_ = np.linalg.lstsq(A, q, rcond=None)      # q = [x y 1] @ coef
    t0, t1 = Time(m.meta.exposure.start_time), Time(m.meta.exposure.end_time)
    fr = dict(k=k, file=n, filter=str(m.meta.instrument.optical_element), mjd_mid=float((t0 + (t1 - t0) / 2).mjd),
              affine=coef.tolist(), resid=float(np.abs(A @ coef - q).max()),
              sky=float(np.median(sci[~bad])), err_med=float(np.median(err[~bad])))
    meta["frames"].append(fr)
    off = A[4] @ coef - pts[4]
    print(k, fr["filter"], n[-30:], f"center offset {off[0]:+.2f},{off[1]:+.2f}  fit resid {fr['resid']:.3f}", flush=True)
    m.close()
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
print("done")
