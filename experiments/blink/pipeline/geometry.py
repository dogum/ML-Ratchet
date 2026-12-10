"""Where the field points in the solar system: the numbers behind the page's top-down diagram.

Usage: python -I geometry.py <field.json> <out.json>

Heliocentric ecliptic longitudes (J2000 ecliptic, degrees) at the F146 mid-time of Roman, Jupiter and Neptune
(astropy's built-in ephemeris, good to well under a degree), Neptune's L4/L5 points (Neptune's position turned 60
degrees ahead/behind within its own orbital plane) with L5's angle from the field centre as Roman sees it, and the
line of sight through the field centre: heliocentric longitude and distance from Roman at several distances.
"""
import json, sys, warnings
import numpy as np

warnings.filterwarnings("ignore")
from astropy.time import Time
from astropy.coordinates import get_body_barycentric, solar_system_ephemeris, SkyCoord
import astropy.units as u

F = json.load(open(sys.argv[1])); O = json.load(open("results/observer.json"))["frames"]
t = Time(F["objects"][0]["utc"] if F["objects"] else O[11]["utc"]); AU = 1.495978707e8
eps = np.radians(23.4392911)
to_ecl = np.array([[1, 0, 0], [0, np.cos(eps), np.sin(eps)], [0, -np.sin(eps), np.cos(eps)]])   # equatorial -> ecliptic
lon = lambda v: float(np.degrees(np.arctan2(v[1], v[0])) % 360)
from astropy.coordinates import get_body_barycentric_posvel
with solar_system_ephemeris.set("builtin"):
    sun = get_body_barycentric("sun", t).xyz.to(u.km).value
    bod = {b: to_ecl @ (get_body_barycentric(b, t).xyz.to(u.km).value - sun) / AU for b in ("jupiter", "neptune", "earth")}
    npv = get_body_barycentric_posvel("neptune", t); spv = get_body_barycentric_posvel("sun", t)
    rN = to_ecl @ (npv[0].xyz.to(u.km).value - spv[0].xyz.to(u.km).value) / AU; vN = to_ecl @ (npv[1].xyz.to(u.km / u.s).value - spv[1].xyz.to(u.km / u.s).value)


def rotate(v, axis, ang):                  # Rodrigues: v turned by ang about axis
    k = axis / np.linalg.norm(axis); return v * np.cos(ang) + np.cross(k, v) * np.sin(ang) + k * (k @ v) * (1 - np.cos(ang))
mj = np.array([f["mjd_utc"] for f in O]); hp = np.array([f["helio_au"] for f in O])
rom = to_ecl @ np.array([np.interp(t.utc.mjd, mj, hp[:, k]) for k in range(3)])
c = SkyCoord(F["center"][0] * u.deg, F["center"][1] * u.deg).cartesian.xyz.value; d = to_ecl @ c; d /= np.linalg.norm(d)
los = []
for r in (2, 3, 4, 4.5, 5, 6, 8, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70):
    b = rom @ d; D = -b + np.sqrt(b * b - rom @ rom + r * r); p = rom + D * d
    los.append(dict(r=r, lon=round(lon(p), 3), delta=round(float(D), 3)))
lamN, lamJ = lon(bod["neptune"]), lon(bod["jupiter"])
hN = np.cross(rN, vN); L5 = rotate(rN, hN, np.radians(-60)); L4 = rotate(rN, hN, np.radians(60))   # in Neptune's orbital plane
seen = lambda P: (P - rom) / np.linalg.norm(P - rom)
sep = lambda P: float(np.degrees(np.arccos(np.clip(seen(P) @ d, -1, 1))))
lat = lambda P: float(np.degrees(np.arcsin(P[2] / np.linalg.norm(P))))


def radec(v):                              # ecliptic unit vector -> ICRS RA, Dec (degrees)
    e = to_ecl.T @ v; return [round(float(np.degrees(np.arctan2(e[1], e[0])) % 360), 4), round(float(np.degrees(np.arcsin(e[2]))), 4)]
out = dict(utc=t.utc.isot[:19], roman=dict(lon=round(lon(rom), 3), r=round(float(np.linalg.norm(rom)), 5)),
           earth=dict(lon=round(lon(bod["earth"]), 3), r=round(float(np.linalg.norm(bod["earth"])), 5)),
           jupiter=dict(lon=round(lamJ, 3), r=round(float(np.linalg.norm(bod["jupiter"])), 3)),
           neptune=dict(lon=round(lamN, 3), r=round(float(np.linalg.norm(bod["neptune"])), 3)),
           neptune_L5_lon=round(lon(L5), 3), neptune_L5_lat=round(lat(L5), 3), neptune_L4_lon=round(lon(L4), 3),
           neptune_L5_sep_deg=round(sep(L5), 3), neptune_L5_radec=radec(seen(L5)), anti_jupiter_lon=round((lamJ + 180) % 360, 3),
           los_geocentric_lon=round(lon(d), 3), los=los)
json.dump(out, open(sys.argv[2], "w"), indent=1)
at = lambda r: next(x for x in los if x["r"] == r)
print(f"Roman at lon {out['roman']['lon']}; Jupiter {lamJ:.2f} ({out['jupiter']['r']} AU); Neptune {lamN:.2f} ({out['neptune']['r']} AU); "
      f"L5 lon {out['neptune_L5_lon']} lat {out['neptune_L5_lat']}, {out['neptune_L5_sep_deg']} deg from the field centre as Roman sees it")
print(f"line of sight: 4.5 AU -> lon {at(4.5)['lon']} ({(at(4.5)['lon'] - lamJ + 180) % 360 - 180:+.1f} from Jupiter); 30 AU -> lon {at(30)['lon']} "
      f"({(at(30)['lon'] - out['neptune_L5_lon'] + 180) % 360 - 180:+.2f} from L5); 45 AU -> {at(45)['lon']}")
