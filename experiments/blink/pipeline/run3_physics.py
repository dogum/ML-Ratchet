"""Run 3 F146 template, star PSF, trail integrals and reproducible artificial movers."""
import math
import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.special import ndtr


def registration(frames):
    offsets = np.array([[f["dx"], f["dy"]] for f in frames])
    return np.flatnonzero(np.linalg.norm(offsets - np.median(offsets, 0), axis=1) <= .15)


def templates(t):
    if len(t) < 9:
        raise ValueError("Need at least eight independent template frames")
    result = []
    for dt in np.abs(t[:, None] - t):
        use = np.flatnonzero(dt >= 40 / 60)
        result.append(use if len(use) >= 8 else np.argsort(-dt, kind="stable")[:8])
    return result


def planes(sci, wgt, selections):
    """Clipped difference times inverse sigma, and inverse variance. Sky mask uses all frames."""
    # A separate median for every target frame. Never let a zero-weight pixel supply light.
    values = np.where(wgt > 0, sci, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        common = np.nanmedian(values, axis=0)
    valid = np.isfinite(common)
    if not valid.any():
        raise ValueError("No valid template pixels")
    sky = np.median(common[valid])
    err = np.median(1 / np.sqrt(wgt[wgt > 0]))
    bad = ndi.binary_dilation((common - sky) > 300 * err, iterations=3) | ~valid
    psi, phi = np.empty_like(sci), np.empty_like(wgt)
    for i, sel in enumerate(selections):
        # NaNs sort last. For even counts average the two central values.
        ordered = np.sort(values[sel].transpose(1, 2, 0), axis=2)
        n = np.isfinite(ordered).sum(axis=2)
        idx = np.stack((np.maximum(n-1, 0)//2, n//2), axis=-1)
        mid = np.take_along_axis(ordered, idx, 2).mean(2)
        weight = np.where(bad | (n == 0), 0, wgt[i] / (1 + np.pi / (2*len(sel))))
        scale = np.sqrt(weight)
        psi[i] = np.clip((sci[i] - np.nan_to_num(mid)) * scale, -4, 4) * scale
        phi[i] = scale * scale
    return psi, phi, np.where(valid, (common-sky)/err, np.inf)


def grid(ecliptic, east):
    vmax = 60 if east else 16.5
    n = math.ceil(vmax / .8)
    axis = np.asarray(ecliptic) * (1 if east else -1)
    cells = np.array([(x*.8, y*.8) for y in range(-n, n+1) for x in range(-n, n+1)])
    speed = np.linalg.norm(cells, axis=1)
    return cells[(speed >= 1) & (speed <= vmax) & (cells @ axis >= speed * math.cos(math.radians(25)))]


def empirical_psf(image, weight, frame):
    """Interlace isolated 13-pixel star stamps using fitted subpixel centres. No shifting of averaged PSFs."""
    from astrometry import gfit

    sky, err = frame["sky"], frame["err_med"]
    sig = (image - sky) / err
    peaks = (image == ndi.maximum_filter(image, 13)) & (sig > 25) & (sig < 400) & (weight > 0)
    yy, xx = np.mgrid[-6:7, -6:7]
    fluxes, counts = np.zeros((53, 53)), np.zeros((53, 53))
    stars = 0
    for y, x in zip(*np.nonzero(peaks)):
        if min(x, y, image.shape[0]-1-y, image.shape[1]-1-x) < 7:
            continue
        s = image[y-6:y+7, x-6:x+7].astype(float) - sky
        w = weight[y-6:y+7, x-6:x+7]
        if (w <= 0).any() or np.r_[s[0], s[-1], s[:, 0], s[:, -1]].max() > .03*s.max():
            continue
        fit, _, _ = gfit(s, 1/w, 6, 6, half=5)
        dx, dy = fit[:2] - 6
        if max(abs(dx), abs(dy)) > .7 or not .35 < fit[3] < 1.5 or s.sum() <= 0:
            continue
        u = np.rint(26 + (xx-dx)*4).astype(int)
        v = np.rint(26 + (yy-dy)*4).astype(int)
        ok = (u >= 0) & (u < 53) & (v >= 0) & (v < 53)
        np.add.at(fluxes, (v[ok], u[ok]), (s/s.sum())[ok])
        np.add.at(counts, (v[ok], u[ok]), 1)
        stars += 1
    if stars < 16:
        raise ValueError(f"Only {stars} suitable stars for the 4x PSF")
    smoothed = ndi.gaussian_filter(fluxes, .6) / np.maximum(ndi.gaussian_filter(counts, .6), 1e-10)
    psf = np.maximum(smoothed, 0)
    return psf / psf.sum() * 16, stars


def stamp(psf, velocity, seconds, phase=(0., 0.)):
    """Sample the measured effective PSF along the exposure, at most 1/4 pixel between samples."""
    trail = np.asarray(velocity) * seconds / 3600.
    samples = max(1, math.ceil(np.linalg.norm(trail) * 4))
    offsets = (np.arange(samples) + .5) / samples - .5
    x, y = (np.asarray(phase) + offsets[:, None] * trail).T
    v, u = np.mgrid[-6:7, -6:7]
    coords = [26 + 4*(v-y[:, None, None]), 26 + 4*(u-x[:, None, None])]
    total = ndi.map_coordinates(psf, coords, order=1, mode="constant").mean(0)
    return total/total.sum()


def kernel(psf, velocity, seconds, sigma=.70):
    if np.linalg.norm(velocity) > 12:
        return stamp(psf, velocity, seconds)
    x = np.arange(-3, 4)
    g = ndtr((x+.5)/sigma) - ndtr((x-.5)/sigma)
    return np.outer(g, g) / g.sum()**2


def plants(meta, zp, seed, size=4088):
    rng = np.random.default_rng(seed)
    dr = meta["drift"]
    rs = np.array(sorted(map(int, dr)))
    vv = np.array([dr[str(r)]["px_per_hr"] for r in rs])
    out = []
    for east, count in ((False, 150), (True, 50)):
        for _ in range(count):
            for attempt in range(10000):
                x, y = rng.uniform(75, size-75, 2)
                if all((x-o["x"])**2 + (y-o["y"])**2 >= 70**2 for o in out):
                    break
            else:
                raise ValueError("No room for plants")
            if east:
                v = np.array(meta["ecl_dir_px"]) * rng.uniform(20, 60)
                mag, angle = rng.uniform(24, 28), rng.uniform(-25, 25)
            else:
                distance = rng.uniform(25, 150)
                v = np.array([np.interp(distance, rs, axis) for axis in vv.T])
                mag, angle = rng.uniform(26.5, 29), rng.uniform(-15, 15)
            a = np.deg2rad(angle)
            vx, vy = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ v
            out.append(dict(x=x, y=y, vx=vx, vy=vy, mag=mag, east=east, flux=10**(.4*(zp-mag))))
    return out


def inject(sci, t, seconds, psf, fake, y0):
    for o in fake:
        v = np.array([o["vx"], o["vy"]])
        pos = [o["x"], o["y"]-y0] + t[:, None]*v
        for i in np.flatnonzero((pos[:, 1] >= -7) & (pos[:, 1] < sci.shape[1]+7)):
            x, y = np.rint(pos[i]).astype(int)
            a, b = max(0, y-6), min(sci.shape[1], y+7)
            if b > a:
                s = stamp(psf, v, seconds[i], pos[i] - [x, y])
                sci[i, a:b, x-6:x+7] += o["flux"] * s[a-y+6:b-y+6]
