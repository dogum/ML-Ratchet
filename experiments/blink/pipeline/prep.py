"""Prepare one detector's frames for the search.
Usage: python -I prep.py <list> <rawdir> <outdir>
Writes per frame: <outdir>/sci_KK.npy (float32 DN/s), wgt_KK.npy (float32 1/err^2, 0 where flagged),
and <outdir>/meta.json (times, WCS offsets vs frame 0, PSF width, ecliptic direction, expected drift per distance)."""
import json, os, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
import roman_datamodels as rdm
from roman_datamodels import dqflags
from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic
from astropy.time import Time
import astropy.units as u

lst, rawdir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
names = open(lst).read().split()
P = dqflags.pixel
BAD = 0
for f in ("DO_NOT_USE", "SATURATED", "JUMP_DET", "GW_AFFECTED_DATA", "HOT", "WARM", "DEAD", "TELEGRAPH", "OTHER_BAD_PIXEL",
          "NO_LIN_CORR", "NO_GAIN_VALUE", "UNRELIABLE_FLAT", "NON_SCIENCE", "REFERENCE_PIXEL"):
    if hasattr(P, f): BAD |= int(getattr(P, f).value)
grid = [(x, y) for x in (300, 2043.5, 3800) for y in (300, 2043.5, 3800)]
meta = {"files": names, "bad_mask_bits": BAD, "frames": []}
w0 = None
for k, n in enumerate(names):
    m = rdm.open(os.path.join(rawdir, n))
    sci = np.asarray(m.data, dtype=np.float32)
    err = np.asarray(m.err, dtype=np.float32)
    dq = np.asarray(m.dq)
    bad = ((dq & BAD) != 0) | ~np.isfinite(sci) | ~np.isfinite(err) | (err <= 0)
    wgt = np.where(bad, 0, 1.0 / np.maximum(err, 1e-6) ** 2).astype(np.float32)
    sci[bad] = 0
    np.save(f"{out}/sci_{k:02d}.npy", sci); np.save(f"{out}/wgt_{k:02d}.npy", wgt)
    wcs = m.meta.wcs
    t0, t1 = Time(m.meta.exposure.start_time), Time(m.meta.exposure.end_time)
    if w0 is None:
        w0 = wcs; sky = [w0(x, y) for x, y in grid]
        eph = m.meta.ephemeris
        obs = dict(pos=[eph.spatial_x, eph.spatial_y, eph.spatial_z], vel=[eph.velocity_x, eph.velocity_y, eph.velocity_z], mjd=eph.time)
    off = [np.array(wcs.invert(ra, dec)) - np.array(g) for (ra, dec), g in zip(sky, grid)]
    off = np.array(off)
    fr = dict(k=k, file=n, mjd_mid=float(((t0 + (t1 - t0) / 2)).mjd), texp=float(m.meta.exposure.effective_exposure_time),
              dx=float(off[:, 0].mean()), dy=float(off[:, 1].mean()), dspread=float(np.abs(off - off.mean(0)).max()),
              sky=float(np.median(sci[~bad])), err_med=float(np.median(err[~bad])), frac_bad=float(bad.mean()))
    meta["frames"].append(fr)
    print(k, n[-30:], f"dx={fr['dx']:+.3f} dy={fr['dy']:+.3f} spread={fr['dspread']:.3f} sky={fr['sky']:.3f} err={fr['err_med']:.4f} bad={fr['frac_bad']:.3f}", flush=True)
    if k == 0:
        # PSF width from bright, isolated, clean stars (second moments)
        from scipy import ndimage as ndi
        sm = ndi.uniform_filter(sci, 3)
        peaks = (sci == ndi.maximum_filter(sci, 9)) & (sci > fr["sky"] + 60 * fr["err_med"]) & (sci < fr["sky"] + 600 * fr["err_med"])
        ys, xs = np.nonzero(peaks)
        fw = []
        for y, x in zip(ys, xs):
            if not (8 <= x < 4080 and 8 <= y < 4080): continue
            st = sci[y - 5:y + 6, x - 5:x + 6] - fr["sky"]; bb = bad[y - 5:y + 6, x - 5:x + 6]
            if bb.any() or (st[[0, -1], :].max() > 0.05 * st.max()) or (st[:, [0, -1]].max() > 0.05 * st.max()): continue
            yy, xx = np.mgrid[-5:6, -5:6]; wsum = st.clip(0).sum()
            cx, cy = (xx * st.clip(0)).sum() / wsum, (yy * st.clip(0)).sum() / wsum
            var = (((xx - cx) ** 2 + (yy - cy) ** 2) * st.clip(0)).sum() / wsum / 2
            fw.append(2.3548 * np.sqrt(max(var, 1e-3)))
        meta["psf_fwhm_px"] = float(np.median(fw)) if fw else None
        meta["psf_nstars"] = len(fw)
        print("PSF FWHM (moments, includes pixel):", meta["psf_fwhm_px"], "from", len(fw), "stars", flush=True)
        # ecliptic direction in pixels, and drift for circular prograde orbits at several distances
        ra_c, dec_c = w0(2043.5, 2043.5)
        c = SkyCoord(ra_c * u.deg, dec_c * u.deg).transform_to(BarycentricMeanEcliptic(equinox=t0))
        c2 = SkyCoord(c.lon + 10 * u.arcsec, c.lat, frame=BarycentricMeanEcliptic(equinox=t0)).icrs
        p2 = np.array(w0.invert(c2.ra.deg, c2.dec.deg)) - np.array([2043.5, 2043.5])
        meta["ecl_dir_px"] = (p2 / np.hypot(*p2)).tolist()
        meta["center"] = dict(ra=float(ra_c), dec=float(dec_c), lam=float(c.lon.deg), beta=float(c.lat.deg))
        GM = 1.32712440018e11; AUkm = 1.495978707e8
        O = np.array(obs["pos"], float); V = np.array(obs["vel"], float)
        uvec = SkyCoord(ra_c * u.deg, dec_c * u.deg).cartesian.xyz.value
        eps = np.radians(23.4392911); npole = np.array([0, -np.sin(eps), np.cos(eps)])
        drift = {}
        for r_au in (20, 25, 30, 40, 50, 70, 100, 150, 300):
            r = r_au * AUkm; b = O @ uvec; D = -b + np.sqrt(b * b - O @ O + r * r)
            Pp = O + D * uvec; tang = np.cross(npole, Pp / np.linalg.norm(Pp))
            vp = np.sqrt(GM / r) * tang / np.linalg.norm(tang)  # circular, prograde, in the ecliptic plane
            dt = 3600.0
            d1 = (Pp + vp * dt) - (O + V * dt); d1 /= np.linalg.norm(d1)
            s1 = SkyCoord(x=d1[0], y=d1[1], z=d1[2], representation_type="cartesian").spherical
            p1 = np.array(w0.invert(s1.lon.deg, s1.lat.deg)) - np.array(w0.invert(ra_c, dec_c))
            drift[r_au] = dict(px_per_hr=p1.tolist(), arcsec_per_hr=float(np.hypot(*p1) * 0.1089), delta_au=float(D / AUkm))
        meta["drift"] = drift
        sun = SkyCoord(-O[0], -O[1], -O[2], unit="km", representation_type="cartesian", frame="icrs")
        meta["elongation_deg"] = float(np.degrees(np.arccos(np.clip((-O / np.linalg.norm(O)) @ uvec, -1, 1))))
        print("ecliptic +lon direction (px):", meta["ecl_dir_px"], " center", meta["center"], " elongation", round(meta["elongation_deg"], 1), flush=True)
        for r_au, d in drift.items(): print(f"  {r_au:4d} AU: {d['px_per_hr'][0]:+6.2f}, {d['px_per_hr'][1]:+6.2f} px/hr  ({d['arcsec_per_hr']:.3f}\"/hr)", flush=True)
    m.close()
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
print("done")
