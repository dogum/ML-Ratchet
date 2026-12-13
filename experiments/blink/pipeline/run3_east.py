"""Confirm eastward tracks in F106 + F158 and test against 60 displaced tracks.

The initial position and angular velocity are measured in F146. For each trial distance,
project the same heliocentric quadratic motion used by astrometry.model. Profile over the
±0.6 px/hr velocity uncertainty near the vetted value. The track starts at the F146 peak.
"""
from pathlib import Path

import asdf
import numpy as np

import astrometry as A
from run3_physics import empirical_psf, kernel
from run3_search import save


DISTANCES = np.geomspace(2., 60., 90)
CORRECTIONS = np.array([(x*.2, y*.2) for x in range(-3, 4) for y in range(-3, 4)])


def unit(ra, dec):
    a, d = np.deg2rad([ra, dec])
    return np.array([np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)])


def predict(wcs, pos, velocity, ref, mjd):
    """Return [distance, velocity, exposure, xy] in reference pixels and heliocentric radii."""
    u = unit(*wcs(*pos))
    # Local plate Jacobian, rad/pixel. The affine map below takes reference pixels to each exposure.
    jac = np.stack([(unit(*wcs(*(pos+d))) - unit(*wcs(*(pos-d))))/2 for d in np.eye(2)], axis=1)
    jac -= np.outer(u, u @ jac)  # project numerical derivatives back onto the tangent plane
    inverse = np.linalg.pinv(jac)
    observer = A.observer(ref)
    rate = (A.observer(ref+.01)-A.observer(ref-.01))/(.02*86400)
    distance = DISTANCES[:, None]*A.AU
    obj = observer + distance*u
    acceleration = -A.GM*obj/np.linalg.norm(obj, axis=1)[:, None]**3
    # Zero radial heliocentric velocity, as in the four-parameter tangent-plane model.
    motion = (velocity+CORRECTIONS) @ jac.T / 3600
    vel = rate - u*(rate@u) + distance[:, None, :]*motion
    dt = ((mjd-ref)*86400)[:, None]
    xyz = (obj[:, None, None, :] + vel[:, :, None, :]*dt +
           .5*acceleration[:, None, None, :]*dt**2 - A.observer(mjd))
    offsets = (xyz @ inverse.T)/(xyz @ u)[..., None]
    return pos + offsets, np.linalg.norm(obj, axis=1)/A.AU


def sideways(velocity):
    v = velocity / np.linalg.norm(velocity)
    normal = np.array([-v[1], v[0]])
    rng = np.random.default_rng(1)
    return (rng.choice([-1, 1], (60, 1))*rng.uniform(6, 16, (60, 1))*normal +
            rng.normal(0, 3, (60, 1))*v)


def confirm(c, bands, ref, wcs):
    pos = np.array([c["x"], c["y"]])
    vel = np.array([c["vx"], c["vy"]])
    nulls = sideways(vel)
    shape = (len(DISTANCES), len(CORRECTIONS))
    numer, denom = np.zeros(shape), np.zeros(shape)
    viable = np.ones(shape, dtype=bool)
    caches = []
    for b in bands:
        mjd = np.array([f["mjd_mid"] for f in b.frames])
        tracks, radii = predict(wcs, pos, vel, ref, mjd)
        affine = np.array([f["affine"] for f in b.frames])
        q = np.einsum("...ti,tij->...tj", tracks, affine[:, :2]) + affine[:, 2]
        # Reserve actual room for all controls and the PSF. No wrapping at detector boundaries.
        shifts = np.einsum("ki,tij->ktj", nulls, affine[:, :2])
        lower = np.minimum(shifts.min(0), 0)
        upper = np.maximum(shifts.max(0), 0)
        valid = ((q+lower >= 7) & (q+upper < 4080)).all(axis=(-1, -2))
        viable &= valid
        if not viable.any():
            return dict(c, confirmed=False, status="insufficient detector coverage")
        x0, y0 = np.floor((q[valid]+lower).min((0, 1))).astype(int)-7
        x1, y1 = np.ceil((q[valid]+upper).max((0, 1))).astype(int)+7
        filt = kernel(b.epsf, vel, np.mean([f["texp"] for f in b.frames]), b.sig)
        _, p, w = b.planes(x0, x1, y0, y1, filt)
        xy = q - [x0, y0]
        def sample(xy, p=p, w=w, scale=b.scale):
            i = np.arange(len(p))
            x, y = np.moveaxis(np.rint(xy).astype(int), -1, 0)
            return (p[i, y, x].sum(-1)/scale, w[i, y, x].sum(-1))
        a, d = sample(xy[valid])
        numer[valid] += a
        denom[valid] += d
        viable[valid] &= d > 0
        caches.append((b.name, xy, shifts, sample))
    if not viable.any():
        return dict(c, confirmed=False, status="no usable two-band stack")
    scores = np.where(viable, numer / np.sqrt(np.maximum(denom, 1e-12)), -np.inf)
    idx = np.unravel_index(np.argmax(scores), shape)
    best = float(scores[idx])
    np_, nw = np.zeros(60), np.zeros(60)
    per = {}
    for name, xy, shifts, sample in caches:
        a, d = sample(xy[idx] + shifts)
        np_ += a
        nw += d
        a, d = sample(xy[idx])
        per[name] = dict(nu=float(a/np.sqrt(d)))
    if (nw <= 0).any():
        return dict(c, confirmed=False, status="insufficient control coverage")
    control = np_ / np.sqrt(nw)
    limit = float(np.percentile(control, 99))
    passed = best >= 5 and best > limit
    dist = float(DISTANCES[idx[0]])
    return dict(c, confirmed=passed, status="confirmed" if passed else "not confirmed", confirm_nu=best,
                distance_au=dist, heliocentric_au=float(radii[idx[0]]), at_bound=idx[0] in (0, len(DISTANCES)-1),
                correction=CORRECTIONS[idx[1]].tolist(), per_band=per, null_n=len(control),
                null_p99=limit, null_max=float(control.max()), scan=[
                    [float(d), float(row.max()) if np.isfinite(row.max()) else None]
                    for d, row in zip(DISTANCES, scores)])


def run(prep, out, ref_wcs, ref, bands, vetted):
    A.load_observer("results/observer.json")
    for b in bands:
        mid = len(b.frames)//2
        b.epsf, _ = empirical_psf(b.sci[mid].astype("f"), b.wgt[mid].astype("f"), b.frames[mid])
    with asdf.open(Path(prep)/"wcs"/ref_wcs) as f:
        wcs = f.tree["roman"]["wcs_l2"]
        results = [confirm(c, bands, ref, wcs) for c in vetted]
    save(Path(out)/"confirmed.json", results)
    print(out, sum(c["confirmed"] for c in results), "of", len(results), "confirmed")
