"""Post-run diagnostics for the WFI02 miss and missing AB measurement. Never changes the catalogue."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import astrometry as A
from aperture import apflux, masked_stack
from run3_physics import empirical_psf, grid, kernel, planes, registration, templates
from run3_search import read, save


def west(prep, report):
    """Score a small box around each old location, using the same 128-row template blocks.

    Drop the minimum-weight test here to bound the maximum score from above. Compare with two
    measured WFI02 grid peaks as positive controls. These are grid scores before local vetting.
    """
    meta = read(prep/"meta.json")
    keep = registration(meta["frames"])
    if keep.tolist() != report["setup"]["kept"]:
        raise ValueError("Incorrect frames")
    mjd = np.array([meta["frames"][i]["mjd_mid"] for i in keep])
    t = (mjd - mjd.mean())*24
    sci, wgt = [[np.load(prep/f"{key}_{i:02d}.npy", mmap_mode="r") for i in keep] for key in ("sci", "wgt")]
    k = int(np.argmin(abs(keep - 5)))
    frame = meta["frames"][keep[k]]
    psf, stars = empirical_psf(sci[k], wgt[k], frame)
    if stars != report["setup"]["stars"]:
        raise ValueError("Star selection changed")
    scale = report["real"]["west"]["scale"]
    cells = grid(meta["ecl_dir_px"], False)
    shifts = np.rint(cells[:, None, :]*t[None, :, None]).astype(int)
    results = []
    for old in read("results/field_catalog.json"):
        if old["det"] != "wfi02":
            continue
        x, y = int(old["x"]), int(old["y"])
        radius, halo = 3, 6
        half = radius+halo
        pad = half+int(abs(shifts[..., 1]).max())
        y0 = (y-pad)//128*128
        strips = []
        for start in range(y0, y+pad+1, 128):
            s, w = [np.stack([m[start-3:start+131] for m in mm]) for mm in (sci, wgt)]
            num, den, _ = planes(s, w, templates(t))
            strips.append((num[:, 3:-3], den[:, 3:-3]))
        p, q = [np.concatenate(group, axis=1) for group in zip(*strips)]
        dy, dx = np.mgrid[-half:half+1, -half:half+1]
        best = None
        for v, shift in zip(cells, shifts):
            filt = kernel(psf, v, frame["texp"]).astype("f")
            ix = x + dx + shift[:, 0, None, None]
            iy = y-y0 + dy + shift[:, 1, None, None]
            scores = [ndi.correlate(plane[np.arange(len(t))[:, None, None], iy, ix].sum(0), weights)
                      for plane, weights in ((p, filt), (q, filt**2))]
            nu = scores[0] / np.sqrt(np.maximum(scores[1], 1e-12)) / scale
            box = nu[halo:-halo, halo:-halo]
            j, i = np.unravel_index(np.argmax(box), box.shape)
            if best is None or box[j, i] > best["max_nu"]:
                best = dict(id=old["id"], x=int(x+i-radius), y=int(y+j-radius),
                            vx=float(v[0]), vy=float(v[1]), max_nu=float(box[j, i]))
        if old["id"] in report["recovery"]["found"]:
            peak = next(c for c in report["real"]["west"]["candidates"]
                        if c["x"] == best["x"] and c["y"] == best["y"])
            if abs(peak["nu"] - best["max_nu"]) > 1e-4:
                raise ValueError("Control does not reproduce the grid score")
        results.append(best)
    return dict(paths=len(cells), position_radius=radius, threshold=6.5, min_weight_applied=False,
                scale=scale, grid_maxima=results)


def aperture(prep, report, scratch):
    """Rebuild the unmeasured F146 aperture, using the archived WCS reference and the same star field."""
    confirm = read("results/run2/wfi02/confirm_meta.json")
    save(scratch/"meta.json", confirm)
    rows = [c for c in report["objects"] if c["mag"] is None and c["direction"] == "east"]
    save(scratch/"confirmed.json", [dict(c, confirmed=True) for c in rows])
    subprocess.run([sys.executable, "-I", "pipeline/cutouts.py", prep, scratch, scratch, scratch,
                    "--tag", "east", "--ref-wcs", prep/"wcs"/confirm["reference"], "--f146-only"], check=True)
    output = []
    for c in rows:
        cut = A.Cut(scratch/f"east_{c['x']}_{c['y']}.npz")
        v = np.array([c["vx"], c["vy"]])
        pos = np.array([c["x"], c["y"]], float)
        stack, var, _, _ = cut.stack("F146", pos, 0., v)
        fit, _, _ = A.gfit(stack, var, 9, 9)
        center = fit[:2] if np.max(abs(fit[:2]-9)) < 2 else [9, 9]
        clean, err = masked_stack(cut, pos, 0., v)
        flux, _ = apflux(clean, err, *center, radii=(3.,))
        f, e = flux[3.]
        # Count uncovered pixels with nonzero overlap under apflux's 8 x 8 sampling.
        y, x = np.indices(clean.shape)
        dy, dx = (np.indices((8, 8)).reshape(2, -1)+.5)/8-.5
        covered = (((x[..., None]+dx-center[0])**2 + (y[..., None]+dy-center[1])**2) <= 9).any(-1)
        inside = int((covered & ~np.isfinite(clean)).sum())
        output.append(dict(x=c["x"], y=c["y"], center=list(map(float, center)),
                           flux_dn_s=float(f) if np.isfinite(f) else None,
                           error_dn_s=float(e) if np.isfinite(e) else None,
                           invalid_pixels_in_aperture=inside,
                           invalid_pixels_in_stack=int((~np.isfinite(clean)).sum())))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prep", type=Path)
    args = parser.parse_args()
    report = read("results/run3/wfi02.json")
    with tempfile.TemporaryDirectory(dir="work") as temp:
        result = dict(detector="wfi02", post_hoc=True, west=west(args.prep, report),
                      missing_magnitudes=aperture(args.prep, report, Path(temp)))
    print(result)
    save(Path("results/run3/wfi02_checks.json"), result)
