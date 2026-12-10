"""Recompute expected drift (px/hr) for circular prograde orbits from frame 0's WCS and the observer ephemeris.
Usage: python -I drift.py <first cal file> <meta.json>"""
import json, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
import roman_datamodels as rdm
from astropy.coordinates import SkyCoord
import astropy.units as u
m = rdm.open(sys.argv[1]); meta = json.load(open(sys.argv[2])); w0 = m.meta.wcs; e = m.meta.ephemeris
O = np.array([e.spatial_x, e.spatial_y, e.spatial_z], float); V = np.array([e.velocity_x, e.velocity_y, e.velocity_z], float)
ra_c, dec_c = w0(2043.5, 2043.5); uvec = SkyCoord(ra_c * u.deg, dec_c * u.deg).cartesian.xyz.value
GM, AUkm = 1.32712440018e11, 1.495978707e8; eps = np.radians(23.4392911); npole = np.array([0, -np.sin(eps), np.cos(eps)])
pc = np.array(w0.invert(ra_c, dec_c)); drift = {}
for r_au in (15, 20, 25, 30, 40, 50, 70, 100, 150, 300):
    r = r_au * AUkm; b = O @ uvec; D = -b + np.sqrt(b * b - O @ O + r * r); Pp = O + D * uvec
    tang = np.cross(npole, Pp / np.linalg.norm(Pp)); vp = np.sqrt(GM / r) * tang / np.linalg.norm(tang)
    d1 = (Pp + vp * 3600) - (O + V * 3600); d1 /= np.linalg.norm(d1)
    s1 = SkyCoord(x=d1[0], y=d1[1], z=d1[2], representation_type="cartesian").spherical
    p1 = np.array(w0.invert(s1.lon.deg, s1.lat.deg)) - pc
    drift[r_au] = dict(px_per_hr=p1.tolist(), arcsec_per_hr=float(np.hypot(*p1) * 0.1089), delta_au=float(D / AUkm))
    print(f"{r_au:4d} AU: {p1[0]:+7.2f}, {p1[1]:+7.2f} px/hr  ({drift[r_au]['arcsec_per_hr']:.3f}\"/hr)  along +lon: {p1 @ np.array(meta['ecl_dir_px']):+.2f}")
meta["drift"] = drift; json.dump(meta, open(sys.argv[2], "w"), indent=1)
