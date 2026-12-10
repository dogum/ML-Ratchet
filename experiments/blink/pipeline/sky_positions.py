"""Sky positions, drift rates and implied distances for vetted candidates.
Usage: python -I sky_positions.py <prepdir> <rundir> <cal file nearest mid-sequence>"""
import json, math, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
import roman_datamodels as rdm
from astropy.time import Time
prep, run, ref = sys.argv[1:4]
meta = json.load(open(f"{prep}/meta.json")); grid = json.load(open(f"{run}/grid.json"))
FR = [k for k, f in enumerate(meta["frames"]) if math.hypot(f["dx"] - float(np.median([g["dx"] for g in meta["frames"]])), f["dy"] - float(np.median([g["dy"] for g in meta["frames"]]))) <= 0.15]  # frames registered with the night (PREREG_run2: >0.15 px off is dropped)
mjd_mid = float(np.mean([meta["frames"][k]["mjd_mid"] for k in FR]))
import asdf
w = asdf.open(ref).tree["roman"]["wcs_l2"] if ref.endswith("_wcs.asdf") else rdm.open(ref).meta.wcs
e_lon = np.array(meta["ecl_dir_px"]); e_lat = np.array([-e_lon[1], e_lon[0]])
dr = meta["drift"]; rs = np.array(sorted(int(k) for k in dr)); along = np.array([np.dot(dr[str(r)]["px_per_hr"], e_lon) for r in rs])
out = []
for c in json.load(open(f"{run}/vetted.json")):
    if not c["passed"]: continue
    ra, dec = w(c["x"], c["y"])
    v = np.array([c["vx"], c["vy"]]); vl, vb = float(v @ e_lon), float(v @ e_lat)
    xs_, ys_ = (-along)[::-1], rs[::-1].astype(float)                     # rate grows as distance shrinks
    r = float(np.interp(-vl, xs_, ys_)) if xs_[0] <= -vl <= xs_[-1] else None   # along-ecliptic rate -> distance (circular orbit)
    rec = dict(c, ra=float(ra), dec=float(dec), mjd=mjd_mid, utc=Time(mjd_mid, format="mjd").isot,
               rate_lon_arcsec_hr=vl * 0.1089, rate_lat_arcsec_hr=vb * 0.1089, r_circ_au=r)
    out.append(rec)
    print(f"({c['x']:6.1f},{c['y']:6.1f})  RA {ra:9.5f} Dec {dec:+9.5f}  nu {c['nu']:5.1f}  F146 {c['mag']:5.2f}  "
          f"lon {vl*0.1089:+.3f}\"/hr lat {vb*0.1089:+.3f}\"/hr  r~{r if r is None else round(r, 1)} AU")
json.dump(out, open(f"{run}/objects.json", "w"), indent=1)
print("epoch (UTC, mid F146 sequence):", Time(mjd_mid, format="mjd").isot)
