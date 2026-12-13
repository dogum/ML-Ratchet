"""Measure total Run 3 F146 magnitudes independently of the search scores."""
from pathlib import Path
import subprocess
import sys

import asdf
import numpy as np
from astropy.time import Time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import astrometry as A
from aperture import apflux, fake_check, masked_stack, star_ratios
from run3_search import DIRECTIONS, inputs, read, save


def measure(path, c):
    cut = A.Cut(path)
    v = np.array([c["vx"], c["vy"]])
    pos = np.array([c["x"], c["y"]], float)
    stack, var, _, _ = cut.stack("F146", pos, 0., v)
    fit, _, _ = A.gfit(stack, var, 9, 9)
    center = fit[:2] if np.max(abs(fit[:2]-9)) < 2 else [9, 9]
    clean, err = masked_stack(cut, pos, 0., v)
    flux, _ = apflux(clean, err, *center, radii=(3.,))
    stars = [s["ratio3"] for s in star_ratios(cut) if np.isfinite(s["ratio3"]) and s["ratio3"] > 0]
    fake = fake_check(cut, pos, 0., v)
    return flux[3.], stars, fake


def run(det, root):
    prep, meta, keep, _, _ = inputs(det)
    confirm = Path("work/prep")/f"confirm_{det}"
    ref = prep/"wcs"/read(confirm/"meta.json")["reference"]
    center = meta["frames"][keep[len(keep)//2]]["file"].replace("_cal.", "_wcs.")
    epoch = Time(np.mean([meta["frames"][i]["mjd_mid"] for i in keep]), format="mjd").isot
    zp = read("results/zeropoints.json")[det]["F146"]["zp"]
    box = root/"photometry"
    measurements = []
    with asdf.open(prep/"wcs"/center) as file:
        wcs = file.tree["roman"]["wcs_l2"]
        for direction in DIRECTIONS:
            folder = root/"real"/direction
            confirmed = [c for c in read(folder/"confirmed.json") if c["confirmed"]]
            if not confirmed:
                continue
            subprocess.run([sys.executable, "-I", "pipeline/cutouts.py", prep, confirm, folder, box,
                            "--tag", direction, "--ref-wcs", ref, "--f146-only"], check=True)
            for c in confirmed:
                path = box/f"{direction}_{round(c['x'])}_{round(c['y'])}.npz"
                ra, dec = wcs(c["x"], c["y"])
                row = dict(det=det, direction=direction, x=c["x"], y=c["y"], vx=c["vx"], vy=c["vy"],
                           ra=float(ra), dec=float(dec), utc=epoch, nu=c["nu"], confirm_nu=c["confirm_nu"],
                           distance_au=c.get("distance_au"), heliocentric_au=c.get("heliocentric_au"),
                           distance_at_bound=c.get("at_bound"), zero_point=zp)
                measurements.append((row, *measure(path, c)))
    stars = [s for _, _, ratios, _ in measurements for s in ratios]
    fakes = [f for _, _, _, f in measurements if np.isfinite(f["masked"]) and f["masked_err"] > 0]
    rec = float(np.median([f["masked"] for f in fakes])) if fakes else None
    pull = [(f["masked"]-rec)/f["masked_err"] for f in fakes]
    scale = max(1., float(1.4826*np.median(np.abs(pull)))) if pull else None
    objects = []
    for row, (flux, err), ratios, fake in measurements:
        ratio = float(np.median(ratios or stars)) if stars else None
        valid = bool(ratio and rec and rec > 0 and flux > 0 and np.isfinite(flux) and np.isfinite(err))
        row.update(stars=len(ratios), aperture_fraction=ratio,
                   mag=zp-2.5*np.log10(flux/ratio/rec) if valid else None,
                   mag_err=1.0857*scale*err/flux if valid else None)
        objects.append(row)
    result = dict(detector=det, stars=len(stars), fake_n=len(fakes), fake_recovery=rec,
                  error_scale=scale, objects=objects)
    save(root/"photometry.json", result)
    return result
