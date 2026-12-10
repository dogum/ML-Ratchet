"""Save Roman's position and velocity for every frame of the night, so the known-object check needs no frame files.

Usage: python -I observer_state.py <f146 wcs folder> <confirm wcs folder> <out.json>

Each `_wcs.asdf` carries the spacecraft state in `meta.ephemeris` (ICRS axes, barycentric, km and km/s). The ephemeris
is the same for all 18 detectors, so one detector's folders are enough. The Sun's barycentric position comes from
ERFA's epv00 (Earth heliocentric minus Earth barycentric), which is good to a few hundred km, far below what matters for
parallax at 30-70 AU (1000 km moves a 40 AU object by 0.03 arcsec).

Writes, per frame: utc mid-time, filter, barycentric state (km, km/s), heliocentric state (au, au/day) and geocentric
state (km, km/s). The JPL SB Identification API takes the heliocentric one as `xobs-hel` and the geocentric one as `xobs`.
"""
import glob, json, sys, warnings

import numpy as np

warnings.filterwarnings("ignore")
import asdf
import erfa
from astropy.time import Time

AU = 1.495978707e8          # km
DAY = 86400.0

rows = []
for folder in sys.argv[1:3]:
    for f in sorted(glob.glob(f"{folder}/*_wcs.asdf")):
        with asdf.open(f, lazy_load=False, memmap=False) as af:
            mm = af.tree["roman"]["meta"]
            e = mm["ephemeris"]; x = mm["exposure"]
            t0, t1 = Time(x["start_time"]), Time(x["end_time"]); tm = t0 + (t1 - t0) / 2
            p = np.array([e["spatial_x"], e["spatial_y"], e["spatial_z"]], float)
            v = np.array([e["velocity_x"], e["velocity_y"], e["velocity_z"]], float)
            te = Time(float(e["time"]), format="mjd", scale="utc")
            p = p + v * (tm - te).to_value("s")          # carry the state from the ephemeris epoch to the frame's mid-time
            tdb = tm.tdb
            pvh, pvb = erfa.epv00(tdb.jd1, tdb.jd2)       # Earth: heliocentric, barycentric (au, au/day; ICRS-aligned)
            sun_p = (pvb["p"] - pvh["p"]) * AU; sun_v = (pvb["v"] - pvh["v"]) * AU / DAY
            ear_p = pvb["p"] * AU; ear_v = pvb["v"] * AU / DAY
            rows.append(dict(
                file=f.split("/")[-1].replace("_wcs.asdf", ""), filter=str(mm["instrument"]["optical_element"]),
                utc=tm.utc.isot[:23], mjd_utc=float(tm.utc.mjd), frame=str(e["ephemeris_reference_frame"]), eph_type=str(e["type"]),
                bary_km=[round(float(c), 3) for c in p], bary_kms=[round(float(c), 6) for c in v],
                helio_au=[round(float(c), 10) for c in (p - sun_p) / AU], helio_au_day=[round(float(c), 10) for c in (v - sun_v) * DAY / AU],
                geo_km=[round(float(c), 3) for c in p - ear_p], geo_kms=[round(float(c), 6) for c in v - ear_v]))
rows.sort(key=lambda r: r["mjd_utc"])
json.dump(dict(note="Roman spacecraft state per frame of program 1083's ecliptic pointing (detector-independent). "
                    "bary = meta.ephemeris (ICRS axes, solar-system barycentre); helio and geo use ERFA epv00.", frames=rows),
          open(sys.argv[3], "w"), indent=1)
g = np.array([r["geo_km"] for r in rows]); h = np.array([r["helio_au"] for r in rows])
print(f"{len(rows)} frames, {rows[0]['utc']} to {rows[-1]['utc']}; distance from Earth {np.linalg.norm(g, axis=1).min():,.0f}-"
      f"{np.linalg.norm(g, axis=1).max():,.0f} km; from the Sun {np.linalg.norm(h, axis=1).mean():.5f} au")
