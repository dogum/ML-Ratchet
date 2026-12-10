"""Sub-pixel positions of each confirmed object at its three epochs, and its distance from the bend in its track.

Usage: python -I astrometry.py <cutout.npz> [...] --observer results/observer.json --out <json>
       [--inject AU [AU ...]]   validation: also plant a copy of each object at these distances and measure it

Roman accelerates around the Sun at about 6 mm/s^2. Seen from an accelerating observer, a distant object's drift is
not steady: here, about 114 degrees from the Sun, the acceleration points almost along the ecliptic, so the drift speeds
up or slows down along the track, by an amount that scales as 1/distance. Between the F146 stack (17:25 UT) and the
F158 stack (04:05 UT), the middle (F106) position lands about 1.4 px from where steady motion would put it for an
object 7.5 AU away, and about 0.3 px for one 40 AU away. One night's drift rate cannot tell those two apart; this can.

Per object and epoch (F146, F106, F158):
  1. every frame is put on the reference frame's pixel grid with its stored map (translation or affine), bilinear;
  2. a per-band median template is subtracted, frames are shifted to the object's position at the band's mean time,
     clipped at 4 sigma and averaged with inverse-variance weights;
  3. a Gaussian plus a constant is fitted to the stack; the position error is the larger of the fit's and a
     jackknife over 8 groups of frames.
  4. the same is done for up to 16 stars near the object (no shift, no template); their median offset between bands
     is subtracted, so the three epochs share one local frame tied to the F146 frames.
Then a parallax model is fitted to the 6 coordinates: heliocentric straight-line motion plus the Sun's pull, seen
from Roman's recorded positions, averaged over each band's frames with the stack's weights. The free parameters are
the position and the two velocity components across the line of sight at the F146 time (4), and the distance, which
is profiled on a grid; its interval is where chi^2 rises by 1.
"""
import argparse, json, math, sys, warnings
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
AU, GM, PX = 1.495978707e8, 1.32712440018e11, 0.1089          # km, km^3/s^2, arcsec per pixel
RAD = 206264.806
SIG = {"F146": 0.70, "F106": 0.65, "F158": 0.70}                 # PSF sigma (px) used only for injections
o_mjd = o_pos = None                                             # Roman's heliocentric positions per frame (km)


def load_observer(path):
    global o_mjd, o_pos
    O = json.load(open(path))["frames"]
    o_mjd = np.array([f["mjd_utc"] for f in O]); o_pos = np.array([f["helio_au"] for f in O]) * AU


def observer(mjd):
    return np.stack([np.interp(mjd, o_mjd, o_pos[:, k]) for k in range(3)], -1)


def sample(arr, X, Y, order=1):
    return ndi.map_coordinates(arr, [Y, X], order=order, mode="nearest")


def gfit(img, var, x0, y0, half=7):
    """Gaussian + constant fit around (x0, y0) in array coordinates; returns x, y, flux, sigma, errors, reduced chi2"""
    xi, yi = int(round(x0)), int(round(y0))
    ya, yb, xa, xb = max(0, yi - half), min(img.shape[0], yi + half + 1), max(0, xi - half), min(img.shape[1], xi + half + 1)
    sub, sv = img[ya:yb, xa:xb], var[ya:yb, xa:xb]; ok = np.isfinite(sub) & np.isfinite(sv) & (sv > 0)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    def res(p):
        x, y, f, s, c = p; m = f / (2 * math.pi * s * s) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s)) + c
        return ((m - sub) / np.sqrt(np.where(ok, sv, 1)))[ok]
    p0 = [x0, y0, max(float(np.nansum(np.clip(sub, 0, None))), 1e-3), 0.9, 0.0]
    r = least_squares(res, p0, bounds=([xa, ya, 0, 0.35, -np.inf], [xb - 1, yb - 1, np.inf, 3.0, np.inf]), x_scale="jac")
    dof = max(1, ok.sum() - 5); chi2 = float((r.fun ** 2).sum() / dof)
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * max(1.0, chi2); err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(5, np.nan)
    return r.x, err, chi2


class Cut:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False); self.path = path
        self.sci = z["obj_sci"].astype(np.float32); self.wgt = z["obj_wgt"].astype(np.float32)
        self.box = z["box"]; self.A = z["A"]; self.tau = z["tau"]; self.mjd = z["mjd"]; self.band = z["band"]
        self.sxy = z["star_xy"]; self.ssci = z["star_sci"].astype(np.float32); self.swgt = z["star_wgt"].astype(np.float32)
        self.wpix, self.wsky = z["wcs_pix"], z["wcs_sky"]; self.cand = json.loads(str(z["cand"])); self.mjd_ref = float(z["mjd_ref"])
        self.bands = [b for b in ("F146", "F106", "F158") if (self.band == b).any()]
        H, W = self.sci.shape[1:]; self.gy, self.gx = np.mgrid[0:H, 0:W]
        self.gx = self.gx + self.box[0]; self.gy = self.gy + self.box[1]            # reference pixel coordinates
        self.tmpl = {}
        for b in self.bands:                                                        # per-band median template, reference grid
            reg = []
            for i in np.nonzero(self.band == b)[0]:
                X, Y = self.to_frame(i, self.gx, self.gy)
                s = sample(self.sci[i], X - self.box[0], Y - self.box[1]); okw = sample((self.wgt[i] > 0).astype(np.float32), X - self.box[0], Y - self.box[1]) > 0.999
                reg.append(np.where(okw, s, np.nan))
            self.tmpl[b] = np.nan_to_num(np.nanmedian(np.array(reg), 0))
        # local sky projection: quadratic fit of the 25 WCS points, reference pixels -> tangent-plane arcsec
        ra0, de0 = self.wsky[12]; self.c0 = (math.radians(ra0), math.radians(de0))
        u = self.unit(self.wsky[:, 0], self.wsky[:, 1]); xi, eta = self.tp(u)
        P = self.poly(self.wpix[:, 0], self.wpix[:, 1]); self.cx = np.linalg.lstsq(P, xi, rcond=None)[0]; self.cy = np.linalg.lstsq(P, eta, rcond=None)[0]
        self.wcs_rms = float(np.sqrt(np.mean((P @ self.cx - xi) ** 2 + (P @ self.cy - eta) ** 2)))

    def poly(self, x, y):
        x = (np.asarray(x) - self.wpix[12, 0]) / 100; y = (np.asarray(y) - self.wpix[12, 1]) / 100
        return np.c_[np.ones_like(x), x, y, x * x, x * y, y * y]

    def unit(self, ra, dec):
        ra, dec = np.radians(ra), np.radians(dec); return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)

    def basis(self):
        a0, d0 = self.c0; uc = np.array([math.cos(d0) * math.cos(a0), math.cos(d0) * math.sin(a0), math.sin(d0)])
        e1 = np.array([-math.sin(a0), math.cos(a0), 0.0]); e2 = np.cross(uc, e1); return uc, e1, e2

    def tp(self, u):
        uc, e1, e2 = self.basis(); return (u @ e1) / (u @ uc) * RAD, (u @ e2) / (u @ uc) * RAD

    def pix2tp(self, x, y):
        P = self.poly(np.atleast_1d(x), np.atleast_1d(y)); return P @ self.cx, P @ self.cy

    def tp2pix(self, xi, eta):
        f = lambda p: np.r_[self.pix2tp(p[0], p[1])[0] - xi, self.pix2tp(p[0], p[1])[1] - eta]
        return least_squares(f, self.wpix[12].astype(float)).x

    def to_frame(self, i, X, Y):
        A = self.A[i]; return X * A[0, 0] + Y * A[1, 0] + A[2, 0], X * A[0, 1] + Y * A[1, 1] + A[2, 1]

    def track(self, t):
        c = self.cand; return np.array([c["x"], c["y"]]) + np.array([c["vx"], c["vy"]]) * t

    # ---- epoch stacks ------------------------------------------------------------------------------------------
    def stack(self, b, p_e, t_e, v, frames=None, half=9):
        """object stack for band b around reference position p_e at hours t_e, moving at v (px/hr)"""
        idx = np.nonzero(self.band == b)[0] if frames is None else frames
        hy, hx = np.mgrid[-half:half + 1, -half:half + 1]; X0 = p_e[0] + hx; Y0 = p_e[1] + hy
        D, Wt = [], []
        for i in idx:
            Xr, Yr = X0 + v[0] * (self.tau[i] - t_e), Y0 + v[1] * (self.tau[i] - t_e)      # reference pixels of the object
            X, Y = self.to_frame(i, Xr, Yr)
            s = sample(self.sci[i], X - self.box[0], Y - self.box[1]); w = sample(self.wgt[i], X - self.box[0], Y - self.box[1])
            okw = sample((self.wgt[i] > 0).astype(np.float32), X - self.box[0], Y - self.box[1]) > 0.999
            inb = (X >= self.box[0]) & (X <= self.box[0] + self.sci.shape[2] - 1) & (Y >= self.box[1]) & (Y <= self.box[1] + self.sci.shape[1] - 1)
            t = sample(self.tmpl[b], Xr - self.box[0], Yr - self.box[1])
            D.append(s - t); Wt.append(np.where(okw & inb, w, 0))
        D, Wt = np.array(D), np.array(Wt)
        med = np.median(np.where(Wt > 0, D, np.nan), 0) if len(D) > 2 else np.zeros(D.shape[1:])
        Wt = np.where(np.abs(D - np.nan_to_num(med)) * np.sqrt(Wt) > 4.0, 0, Wt)
        sw = Wt.sum(0); S = np.where(sw > 0, (Wt * D).sum(0) / np.maximum(sw, 1e-12), np.nan)
        return S, np.where(sw > 0, 1 / np.maximum(sw, 1e-12), np.nan), X0, Y0

    def measure(self, b, p_e, t_e, v, jk=8):
        S, V, X0, Y0 = self.stack(b, p_e, t_e, v)
        h = S.shape[0] // 2; sm = ndi.gaussian_filter(np.nan_to_num(S), 1.0)
        win = sm[h - 4:h + 5, h - 4:h + 5]; j = np.unravel_index(np.argmax(win), win.shape)
        p, e, chi2 = gfit(S, V, h - 4 + j[1], h - 4 + j[0])
        idx = np.nonzero(self.band == b)[0]; groups = np.array_split(idx, jk); xs = []
        for g in groups:
            keep = np.setdiff1d(idx, g); Sg, Vg, _, _ = self.stack(b, p_e, t_e, v, keep)
            pg, _, _ = gfit(Sg, Vg, p[0], p[1]); xs.append(pg[:2])
        xs = np.array(xs); ejk = np.sqrt((jk - 1) / jk * ((xs - xs.mean(0)) ** 2).sum(0))
        snr = p[2] / e[2] if e[2] > 0 else float("nan")
        xi, yi = int(round(p[0])), int(round(p[1])); win = V[max(0, yi - 7):yi + 8, max(0, xi - 7):xi + 8]
        trunc = float(np.mean(~np.isfinite(win))) if win.size else 1.0
        return dict(truncated=round(trunc, 3), x=float(X0[0, 0] + p[0]), y=float(Y0[0, 0] + p[1]), ex=float(max(e[0], ejk[0])), ey=float(max(e[1], ejk[1])),
                    ex_fit=float(e[0]), ex_jk=float(ejk[0]), ey_fit=float(e[1]), ey_jk=float(ejk[1]), flux=float(p[2]), sigma=float(p[3]),
                    snr=float(snr), chi2=chi2), S

    def stars(self):
        """per-band stacked positions of the reference stars (reference pixels)"""
        S7 = (self.ssci.shape[-1] - 1) // 2; out = []
        for j, (Xc, Yc) in enumerate(self.sxy):
            hy, hx = np.mgrid[-5:6, -5:6]; Xr, Yr = Xc + hx, Yc + hy; row = {}
            for b in self.bands:
                D, Wt = [], []
                for i in np.nonzero(self.band == b)[0]:
                    X, Y = self.to_frame(i, Xr, Yr); ax, ay = X - (Xc - S7), Y - (Yc - S7)
                    img = self.ssci[i, j]; sky = float(np.median(np.r_[img[0], img[-1], img[:, 0], img[:, -1]]))
                    D.append(sample(img, ax, ay) - sky); okw = sample((self.swgt[i, j] > 0).astype(np.float32), ax, ay) > 0.999
                    Wt.append(np.where(okw, sample(self.swgt[i, j], ax, ay), 0))
                D, Wt = np.array(D), np.array(Wt); sw = Wt.sum(0)
                if (sw <= 0).sum() > 3 or (sw[3:8, 3:8] <= 0).any():
                    row = None; break
                St = (Wt * D).sum(0) / np.maximum(sw, 1e-12); p, e, chi2 = gfit(St, np.where(sw > 0, 1 / np.maximum(sw, 1e-12), np.inf), 5, 5, half=5)
                if not (1 < p[0] < 9 and 1 < p[1] < 9 and 0.6 <= p[3] <= 1.1):     # off-centre fits and extended sources out
                    row = None; break
                row[b] = (float(Xr[0, 0] + p[0]), float(Yr[0, 0] + p[1]), float(e[0]), float(e[1]))
            if row: out.append(row)
        return out

    def inject(self, track_px, flux):
        """add a moving Gaussian source (pixel-integrated) along track_px(i) -> reference pixels, to every frame"""
        H, W = self.sci.shape[1:]
        for i in range(len(self.tau)):
            Xr, Yr = track_px(i); X, Y = self.to_frame(i, np.array([Xr]), np.array([Yr])); X, Y = float(X[0]) - self.box[0], float(Y[0]) - self.box[1]
            s = SIG.get(str(self.band[i]), 0.7); r = 6; xs = np.arange(max(0, int(X) - r), min(W, int(X) + r + 1)); ys = np.arange(max(0, int(Y) - r), min(H, int(Y) + r + 1))
            if len(xs) == 0 or len(ys) == 0: continue
            from math import erf, sqrt
            gx = np.array([0.5 * (erf((x + 0.5 - X) / (s * sqrt(2))) - erf((x - 0.5 - X) / (s * sqrt(2)))) for x in xs])
            gy = np.array([0.5 * (erf((y + 0.5 - Y) / (s * sqrt(2))) - erf((y - 0.5 - Y) / (s * sqrt(2)))) for y in ys])
            self.sci[i][np.ix_(ys, xs)] += flux * np.outer(gy, gx)


# ---- parallax model ----------------------------------------------------------------------------------------------
def model(cut, theta, delta_au, mjds, weights):
    """weighted mean tangent-plane position (arcsec) over each epoch's frames, for distance delta (AU) at t_ref"""
    xi0, eta0, v1, v2 = theta; uc, e1, e2 = cut.basis()
    u0 = uc + (xi0 / RAD) * e1 + (eta0 / RAD) * e2; u0 /= np.linalg.norm(u0)
    t_ref = cut.mjd_ref; O0 = observer(t_ref); X0 = O0 + delta_au * AU * u0; V = v1 * e1 + v2 * e2
    acc = -GM * X0 / np.linalg.norm(X0) ** 3; out = []
    for m, w in zip(mjds, weights):
        dt = (np.asarray(m) - t_ref) * 86400.0
        X = X0[None] + V[None] * dt[:, None] + 0.5 * acc[None] * (dt ** 2)[:, None]; d = X - observer(np.asarray(m))
        xi = (d @ e1) / (d @ uc) * RAD; eta = (d @ e2) / (d @ uc) * RAD
        out.append([np.average(xi, weights=w), np.average(eta, weights=w)])
    return np.array(out)


def fit_distance(cut, obs, err, mjds, weights, grid=np.geomspace(2.0, 400.0, 260)):
    """profile chi^2 over distance; returns best distance, interval, chi2 curve, best theta"""
    # straight-line start: two epochs give position and rate; convert rate to km/s at each trial distance
    t = np.array([np.average((np.asarray(m) - cut.mjd_ref) * 24, weights=w) for m, w in zip(mjds, weights)])
    A = np.c_[np.ones_like(t), t]; c1 = np.linalg.lstsq(A, obs[:, 0], rcond=None)[0]; c2 = np.linalg.lstsq(A, obs[:, 1], rcond=None)[0]
    chi, th, adm = [], [], []
    for D in grid:
        O0 = observer(cut.mjd_ref); uc, e1, e2 = cut.basis(); Odot = (observer(cut.mjd_ref + 0.01) - observer(cut.mjd_ref - 0.01)) / (0.02 * 86400)
        k = D * AU / RAD / 3600.0                                   # km/s per arcsec/hr at distance D
        p0 = [c1[0], c2[0], c1[1] * k + Odot @ e1, c2[1] * k + Odot @ e2]
        r = least_squares(lambda p: ((model(cut, p, D, mjds, weights) - obs) / err).ravel(), p0, x_scale=[0.1, 0.1, 0.1, 0.1])
        u0 = uc + r.x[0] / RAD * e1 + r.x[1] / RAD * e2; u0 /= np.linalg.norm(u0); rr = np.linalg.norm(O0 + D * AU * u0)
        bound = math.hypot(r.x[2], r.x[3]) <= math.sqrt(2 * GM / rr)        # speed across the line of sight under escape speed
        chi.append(float((r.fun ** 2).sum())); th.append(r.x); adm.append(bound)
    chi = np.array(chi); adm = np.array(adm); cc = np.where(adm, chi, np.inf) if adm.any() else chi
    j = int(np.argmin(cc)); ok = grid[cc <= cc[j] + 1.0]
    return dict(best=float(grid[j]), lo=float(ok.min()), hi=float(ok.max()), chi2_min=float(cc[j]), grid=grid, chi=cc, theta=th[j].tolist(),
                bound_max=float(grid[adm].max()) if adm.any() else None)


def star_diffs(cut):
    """per band, each reference star's position minus its F146 position (px)"""
    st = cut.stars(); return {b: np.array([[s[b][0] - s["F146"][0], s[b][1] - s["F146"][1]] for s in st]).reshape(-1, 2) for b in cut.bands if b != "F146"}


def offsets(diffs, pooled):
    """median offset per band and its error; under 3 stars, the detector's pooled offset with its spread"""
    off = {"F146": (0.0, 0.0, 0.0, 0.0, 0, "reference")}
    for b, d in diffs.items():
        if len(d) >= 3:
            md = np.median(d, 0); sc = np.maximum(1.4826 * np.median(np.abs(d - md), 0) / math.sqrt(len(d)), 0.003)
            off[b] = (float(md[0]), float(md[1]), float(sc[0]), float(sc[1]), len(d), "own stars")
        else:
            off[b] = pooled[b]
    return off


def zmin(f, lo, hi):
    """smallest chi^2 over a distance range; 999 when no bound orbit fits there"""
    v = f["chi"][(f["grid"] >= lo) & (f["grid"] <= hi)]; v = v[np.isfinite(v)]
    return round(float(v.min()), 2) if len(v) else 999.0


def run(cut, label, off):
    c = cut.cand; res = dict(file=cut.path.split("/")[-1], label=label, x=c["x"], y=c["y"], mag=c.get("mag"), epochs={})
    res["star_offsets_px"] = {b: dict(dx=round(o[0], 4), dy=round(o[1], 4), edx=round(o[2], 4), edy=round(o[3], 4), n=o[4], source=o[5]) for b, o in off.items()}
    # first pass: positions with the search's velocity; second pass with the velocity from the first pass's positions
    v = np.array([c["vx"], c["vy"]], float); obs_px = None
    for it in range(2):
        rows, stacks = [], {}
        for b in cut.bands:
            idx = np.nonzero(cut.band == b)[0]; w_fr = np.array([np.median(cut.wgt[i][cut.wgt[i] > 0]) if (cut.wgt[i] > 0).any() else 0 for i in idx])
            t_e = float(np.average(cut.tau[idx], weights=w_fr))
            p_e = cut.track(t_e) if obs_px is None else obs_px + v * t_e
            pb = (c.get("per_band") or {}).get(b)
            if obs_px is None and pb and b != "F146":
                ox, oy, dvx, dvy = pb["track"]; p_e = np.array([c["x"] + ox, c["y"] + oy]) + (v + [dvx, dvy]) * t_e
            m, S = cut.measure(b, p_e, t_e, v); o = off[b]
            m.update(t=t_e, x_cor=m["x"] - o[0], y_cor=m["y"] - o[1], ex_tot=math.hypot(m["ex"], o[2]), ey_tot=math.hypot(m["ey"], o[3]),
                     frames=int(len(idx)), mjd_list=cut.mjd[idx].tolist(), w_list=w_fr.tolist()); rows.append((b, m)); stacks[b] = S
        P = np.array([[m["x_cor"], m["y_cor"]] for _, m in rows]); T = np.array([m["t"] for _, m in rows])
        A = np.c_[np.ones_like(T), T]; cx = np.linalg.lstsq(A, P[:, 0], rcond=None)[0]; cy = np.linalg.lstsq(A, P[:, 1], rcond=None)[0]
        v = np.array([cx[1], cy[1]]); obs_px = np.array([cx[0], cy[0]])
    for b, m in rows:
        res["epochs"][b] = {k: (round(val, 5) if isinstance(val, float) else val) for k, val in m.items() if k not in ("mjd_list", "w_list")}
    # sky coordinates and the distance fit (errors converted with the local scale, 0.1089"/px, plus a 2 mas floor)
    obs = np.array([np.r_[cut.pix2tp(m["x_cor"], m["y_cor"])] for _, m in rows])
    err = np.array([[math.hypot(m["ex_tot"] * PX, 0.002), math.hypot(m["ey_tot"] * PX, 0.002)] for _, m in rows])
    mj = [m["mjd_list"] for _, m in rows]; wl = [m["w_list"] for _, m in rows]
    f = fit_distance(cut, obs, err, mj, wl)
    # chi2 at the two circular-orbit readings of the drift rate, when they exist
    res.update(distance_au=round(f["best"], 2), distance_lo=round(f["lo"], 2), distance_hi=round(f["hi"], 2), chi2_min=round(f["chi2_min"], 2),
               chi2_curve=[[round(float(g), 3), round(float(x), 2) if np.isfinite(x) else None] for g, x in zip(f["grid"][::4], f["chi"][::4])], theta=f["theta"],
               near_chi2=zmin(f, 5, 15), far_chi2=zmin(f, 25, 150), wcs_rms_arcsec=round(cut.wcs_rms, 5),
               bound_max_au=round(f["bound_max"], 1) if f["bound_max"] else None)
    trunc = max(m["truncated"] for _, m in rows); snr_min = min(m["snr"] for _, m in rows)
    res["quality"] = ("edge" if trunc > 0.15 else "faint" if not snr_min >= 3 else "inconsistent" if f["chi2_min"] > 9 else "ok")
    # the parallax signal: where the middle (F106) position sits relative to steady motion between the first and last
    # epochs, split along the track (the drift speeding up or slowing down, which carries almost all of it here) and
    # across it; measured, and as the parallax model predicts at 8 AU, 40 AU and the best distance (px)
    if len(obs) == 3:
        Te = np.array([m["t"] for _, m in rows]); fr_ = (Te[1] - Te[0]) / (Te[2] - Te[0]); coef = (1 - fr_, 1.0, fr_)
        ch = obs[2] - obs[0]; L = float(np.linalg.norm(ch)); cdir = ch / L; ndir = np.array([-cdir[1], cdir[0]])
        off_of = lambda P: P[1] - (P[0] + (P[2] - P[0]) * fr_)
        sd = lambda d: math.sqrt(sum((cf * d[0] * e_[0]) ** 2 + (cf * d[1] * e_[1]) ** 2 for cf, e_ in zip(coef, err))) / PX
        pred = {}
        for D in (8.0, 40.0, f["best"]):
            th_ = fit_distance(cut, obs, err, mj, wl, grid=np.array([D]))["theta"]; pred[D] = off_of(model(cut, th_, D, mj, wl))
        mo = off_of(obs)
        res["bend"] = dict(along=round(float(mo @ cdir) / PX, 4), across=round(float(mo @ ndir) / PX, 4), err_along=round(sd(cdir), 4), err_across=round(sd(ndir), 4),
                           at8=[round(float(pred[8.0] @ cdir) / PX, 4), round(float(pred[8.0] @ ndir) / PX, 4)],
                           at40=[round(float(pred[40.0] @ cdir) / PX, 4), round(float(pred[40.0] @ ndir) / PX, 4)],
                           at_best=[round(float(pred[f["best"]] @ cdir) / PX, 4), round(float(pred[f["best"]] @ ndir) / PX, 4)],
                           chord_px=round(L / PX, 2), t=[round(float(x), 3) for x in Te])
    O0 = observer(cut.mjd_ref); uc, e1, e2 = cut.basis(); th = f["theta"]
    u0 = uc + th[0] / RAD * e1 + th[1] / RAD * e2; u0 /= np.linalg.norm(u0); X0 = O0 + f["best"] * AU * u0
    res["r_helio_au"] = round(float(np.linalg.norm(X0) / AU), 2); res["v_perp_kms"] = round(math.hypot(th[2], th[3]), 3)
    res["v_esc_kms"] = round(math.sqrt(2 * GM / np.linalg.norm(X0)), 3)
    Pc = np.array([[m["x_cor"], m["y_cor"]] for _, m in rows]); Tc = np.array([m["t"] for _, m in rows])
    if len(Pc) == 3:
        sag = Pc[1] - (Pc[0] + (Pc[2] - Pc[0]) * (Tc[1] - Tc[0]) / (Tc[2] - Tc[0])); res["sag_px"] = [round(float(sag[0]), 3), round(float(sag[1]), 3)]
    return res, obs, err, mj, wl, f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("npz", nargs="+"); ap.add_argument("--observer", default="results/observer.json")
    ap.add_argument("--out", required=True); ap.add_argument("--inject", type=float, nargs="*", default=[]); ap.add_argument("--inject-dy", type=float, default=12.0)
    a = ap.parse_args(); load_observer(a.observer)
    results = []
    cuts = [Cut(p_) for p_ in a.npz]; diffs = [star_diffs(c_) for c_ in cuts]
    pooled = {}
    for b in ("F106", "F158"):
        meds = [np.median(d[b], 0) for d in diffs if b in d and len(d[b]) >= 3]
        allv = np.concatenate([d[b] for d in diffs if b in d and len(d[b])] or [np.zeros((0, 2))])
        if len(meds):
            md = np.median(np.array(meds), 0); sp = 1.4826 * np.median(np.abs(np.array(meds) - md), 0) if len(meds) > 2 else np.array([0.02, 0.02])
            pooled[b] = (float(md[0]), float(md[1]), float(max(sp[0], 0.01)), float(max(sp[1], 0.01)), int(len(allv)), "detector median")
        else:
            pooled[b] = (0.0, 0.0, 0.05, 0.05, 0, "none")
    for cut, dif in zip(cuts, diffs):
        off = offsets(dif, pooled); path = cut.path
        r, obs, err, mj, wl, f = run(cut, "real", off)
        results.append(r)
        e = r["epochs"]
        print(f"{r['file']}: F146 {r['mag'] or 0:.2f}  epochs " + "  ".join(f"{b} ({e[b]['x_cor']:.2f},{e[b]['y_cor']:.2f})±({e[b]['ex_tot']:.3f},{e[b]['ey_tot']:.3f}) snr {e[b]['snr']:.0f}" for b in e)
              + f"\n   star offsets {r['star_offsets_px']}\n   distance {r['distance_au']} AU [{r['distance_lo']}, {r['distance_hi']}]  chi2 min {r['chi2_min']}  near(5-15 AU) {r['near_chi2']}  far(25-150 AU) {r['far_chi2']}"
              f"  r {r['r_helio_au']} AU  v_perp {r['v_perp_kms']} km/s (escape {r['v_esc_kms']})", flush=True)
        for D in a.inject:                 # plant a copy at distance D: same sky rate, offset across the track, same flux
            g = Cut(path); f0 = fit_distance(g, obs, err, mj, wl, grid=np.array([D])); th = np.array(f0["theta"])
            dirn = np.array([-(obs[-1][1] - obs[0][1]), obs[-1][0] - obs[0][0]]); dirn /= np.linalg.norm(dirn)
            best = None
            for sgn in (1, -1):            # the side that keeps the copy farther from the cutout's edges
                th_i = th.copy(); th_i[:2] += sgn * dirn * a.inject_dy * PX
                pos_tp = model(g, th_i, D, [[m] for m in g.mjd], [[1.0] for _ in g.mjd]); trk = np.array([g.tp2pix(xi, eta) for xi, eta in pos_tp])
                H, W = g.sci.shape[1:]; room = min((trk[:, 0] - g.box[0]).min(), (g.box[0] + W - 1 - trk[:, 0]).min(), (trk[:, 1] - g.box[1]).min(), (g.box[1] + H - 1 - trk[:, 1]).min())
                if best is None or room > best[0]: best = (room, trk)
            trk = best[1].copy()
            for i_, b_ in enumerate(g.band):              # a planted source shares the real registration error between filters
                o_ = off.get(str(b_)); trk[i_] += [o_[0], o_[1]] if o_ else [0, 0]
            g.inject(lambda i: trk[i], r["epochs"]["F146"]["flux"])
            x0, y0 = trk[np.argmin(np.abs(g.tau))]; vv = (trk[-1] - trk[0]) / (g.tau[-1] - g.tau[0])
            g.cand = dict(g.cand, x=float(x0), y=float(y0), vx=float(vv[0]), vy=float(vv[1]), per_band=None)
            ri, *_ = run(g, f"injected {D} AU", off)
            ri["true_distance_au"] = D; ri["plant_room_px"] = round(float(best[0]), 1); results.append(ri)
            print(f"   injected {D:6.1f} AU -> {ri['distance_au']} [{ri['distance_lo']}, {ri['distance_hi']}]  near {ri['near_chi2']} far {ri['far_chi2']}  room {best[0]:.0f} px", flush=True)
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
