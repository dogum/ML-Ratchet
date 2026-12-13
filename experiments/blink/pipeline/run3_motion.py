"""Follow up close nominal positions with angular rates. Does not change search decisions.

Only read the small WCS calibration for a detector with a positional coincidence. Run from
experiments/blink, adding --download to fetch any missing calibrations from the Roman archive.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import asdf
from astropy.coordinates import SkyCoord

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rangeio


BASE = "https://stpubdata.s3.amazonaws.com/roman/public/1083/L2/"
FOLDER = Path("results/run3")


def sky_rate(wcs, o):
    """Tangent-plane components in arcsec/hour from the refined F146 pixel velocity."""
    center = SkyCoord(*wcs(o["x"], o["y"]), unit="deg")
    if center.separation(SkyCoord(o["ra"], o["dec"], unit="deg")).arcsec > .001:
        raise ValueError("Calibration does not reproduce the saved position")
    dt = 1/120  # a minute end to end
    def offsets(t):
        sky = SkyCoord(*wcs(o["x"]+t*o["vx"], o["y"]+t*o["vy"]), unit="deg")
        return center.spherical_offsets_to(sky)
    return [round(float((b-a).arcsec/(2*dt)), 4) for a, b in zip(offsets(-dt), offsets(dt))]


def calibration(report, download):
    det = report["detector"]
    keep = report["setup"]["kept"]
    files = Path("pipeline/lists/f146_wfi07.list").read_text().split()
    name = files[keep[len(keep)//2]].replace("_wfi07_", f"_{det}_").replace("_cal.", "_wcs.")
    path = Path("work/prep")/f"f146_{det}"/"wcs"/name
    if not path.exists():
        path = Path("work/run3-motion")/name
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing. Use --download for the WCS file.")
        body, _ = rangeio.get(BASE+name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return path


def screen(reports, catalog, download=False):
    known = catalog["known"]
    sky = SkyCoord([k["ra"] for k in known], [k["dec"] for k in known], unit="deg")
    radius = catalog["radius_arcsec"]
    pairs = []
    for r in reports:
        for o in r["objects"]:
            separation = sky.separation(SkyCoord(o["ra"], o["dec"], unit="deg")).arcsec
            for i in (separation <= radius).nonzero()[0]:
                path = calibration(r, download)
                with asdf.open(path) as f:
                    motion = sky_rate(f.tree["roman"]["wcs_l2"], o)
                k = known[i]
                pairs.append(dict(det=r["detector"], direction=o["direction"], x=o["x"], y=o["y"],
                                  utc=o["utc"], name=k["name"], separation_arcsec=round(float(separation[i]), 4),
                                  east_north_arcsec_hr=motion, jpl_ra_dec_arcsec_hr=k["rate_arcsec_hr"],
                                  wcs=path.name, sha256=sha256(path.read_bytes()).hexdigest()))
    return dict(post_hoc=True, radius_arcsec=radius, pairs=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.download:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    reports = (json.loads(path.read_text()) for path in sorted(FOLDER.glob("wfi??.json")))
    result = screen(reports, json.loads(Path("results/known_objects.json").read_text()), args.download)
    (FOLDER/"motion.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    print(len(result["pairs"]), "position pairs checked")
