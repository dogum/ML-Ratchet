"""Shared F146 aperture, template masking, injected-source checks and star corrections."""
import math
import numpy as np

import astrometry as A


def apflux(S, V, x, y, radii=(2.0, 3.0, 4.0), ring=(6.0, 9.0), sub=8):
    """flux inside each radius around (x, y), sub-sampled pixel weights, ring median subtracted; and its error"""
    H, W = S.shape; yy, xx = np.mgrid[0:H, 0:W]
    o = (np.arange(sub) + 0.5) / sub - 0.5; dx = xx[..., None, None] + o[None, None, None, :] - x; dy = yy[..., None, None] + o[None, None, :, None] - y
    r2 = dx ** 2 + dy ** 2; rr = np.hypot(xx - x, yy - y)
    bg_m = (rr >= ring[0]) & (rr <= ring[1]) & np.isfinite(S)
    bg = float(np.median(S[bg_m])) if bg_m.sum() > 10 else 0.0
    out = {}
    for r in radii:
        fr = (r2 <= r * r).mean(axis=(2, 3)); ok = np.isfinite(S) & np.isfinite(V)
        if (fr[~ok] > 0).any():
            out[r] = (float("nan"), float("nan")); continue
        out[r] = (float(((S - bg) * fr)[ok].sum()), float(np.sqrt((V * fr * fr)[ok].sum())))
    return out, bg


def masked_stack(cut, p_e, t_e, v, band="F146", half=9, rmask=5.0):
    """like Cut.stack, but the median template at each pixel leaves out the frames in which the object is within rmask
    px of it, so the object's own light is not subtracted from itself"""
    idx = np.nonzero(cut.band == band)[0]; reg, okw = [], []
    for i in idx:
        X, Y = cut.to_frame(i, cut.gx, cut.gy)
        reg.append(A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1]))
        okw.append(A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999)
    reg, okw = np.array(reg), np.array(okw)
    pos = np.array([p_e + v * (cut.tau[i] - t_e) for i in idx])                       # object, reference pixels, per frame
    dist = np.where(okw, np.hypot(cut.gx[None] - pos[:, 0, None, None], cut.gy[None] - pos[:, 1, None, None]), -1.0)
    # frames with the object at least rmask px away; where fewer than NMIN are left (the middle of a slow mover's
    # track), the NMIN frames with the object farthest away. Never an empty median: an empty one would leave the sky in.
    NMIN = 6; far = dist >= rmask; kth = np.sort(dist, 0)[-NMIN] if len(idx) >= NMIN else np.full(dist.shape[1:], 0.0)
    use = np.where(far.sum(0) >= NMIN, far, (dist >= kth[None]) & (dist >= 0))
    tm = np.nanmedian(np.where(use, reg, np.nan), 0)
    hy, hx = np.mgrid[-half:half + 1, -half:half + 1]; X0 = p_e[0] + hx; Y0 = p_e[1] + hy; D, Wt = [], []
    for k, i in enumerate(idx):
        Xr, Yr = X0 + v[0] * (cut.tau[i] - t_e), Y0 + v[1] * (cut.tau[i] - t_e)
        X, Y = cut.to_frame(i, Xr, Yr)
        s_ = A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1]); w = A.sample(cut.wgt[i], X - cut.box[0], Y - cut.box[1])
        ok = A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999
        t_ = A.sample(np.nan_to_num(tm), Xr - cut.box[0], Yr - cut.box[1]); tok = A.sample(np.isfinite(tm).astype(np.float32), Xr - cut.box[0], Yr - cut.box[1]) > 0.999
        D.append(s_ - t_); Wt.append(np.where(ok & tok, w, 0))
    D, Wt = np.array(D), np.array(Wt); sw = Wt.sum(0)
    S = np.where(sw > 0, (Wt * D).sum(0) / np.maximum(sw, 1e-12), np.nan)
    return S, np.where(sw > 0, 1 / np.maximum(sw, 1e-12), np.nan)


def fake_check(cut, p_e, t_e, v, flux=1.0, across=12.0):
    """plant a pixel-integrated Gaussian mover (sigma 0.70 px: all its light inside 3 px) 12 px across the object's track,
    rebuild the F146 median template with it in, and measure it both ways: recovered / planted flux"""
    nrm = np.array([-v[1], v[0]]) / max(np.hypot(*v), 1e-9); q0 = p_e - v * t_e + across * nrm
    cut.inject(lambda i: q0 + v * cut.tau[i], flux)
    reg = []
    for i in np.nonzero(cut.band == "F146")[0]:
        X, Y = cut.to_frame(i, cut.gx, cut.gy)
        s_ = A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1]); okw = A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999
        reg.append(np.where(okw, s_, np.nan))
    cut.tmpl["F146"] = np.nan_to_num(np.nanmedian(np.array(reg), 0))
    q_e = q0 + v * t_e; S, V, _, _ = cut.stack("F146", q_e, t_e, v, half=9); Sm, Vm = masked_stack(cut, q_e, t_e, v)
    f1, _ = apflux(S, V, 9, 9, radii=(3.0,)); f2, _ = apflux(Sm, Vm, 9, 9, radii=(3.0,))
    return dict(full=f1[3.0][0] / flux, masked=f2[3.0][0] / flux, masked_err=f2[3.0][1] / flux)


def star_ratios(cut, band="F146"):
    """per star: flux within 3 px / flux in a 13x13 box, from the band's frames stacked on the reference grid"""
    S7 = (cut.ssci.shape[-1] - 1) // 2; out = []
    idx = np.nonzero(cut.band == band)[0]
    for j, (Xc, Yc) in enumerate(cut.sxy):
        hy, hx = np.mgrid[-S7:S7 + 1, -S7:S7 + 1]; Xr, Yr = Xc + hx, Yc + hy; D, Wt = [], []
        for i in idx:
            X, Y = cut.to_frame(i, Xr, Yr); ax, ay = X - (Xc - S7), Y - (Yc - S7)
            img = cut.ssci[i, j]; sky = float(np.median(np.r_[img[0], img[-1], img[:, 0], img[:, -1]]))
            D.append(A.sample(img, ax, ay) - sky); okw = A.sample((cut.swgt[i, j] > 0).astype(np.float32), ax, ay) > 0.999
            Wt.append(np.where(okw, A.sample(cut.swgt[i, j], ax, ay), 0))
        D, Wt = np.array(D), np.array(Wt); sw = Wt.sum(0)
        if (sw[1:-1, 1:-1] <= 0).any():
            continue
        St = (Wt * D).sum(0) / np.maximum(sw, 1e-12); Vt = np.where(sw > 0, 1 / np.maximum(sw, 1e-12), np.inf)
        p, e, chi2 = A.gfit(St, Vt, S7, S7, half=5)
        if not (S7 - 1 < p[0] < S7 + 1 and S7 - 1 < p[1] < S7 + 1 and 0.5 <= p[3] <= 1.2):
            continue
        ix, iy = int(round(p[0])), int(round(p[1]))
        box = St[iy - 6:iy + 7, ix - 6:ix + 7]
        if box.shape != (13, 13):
            continue
        edge = np.r_[St[0], St[-1], St[:, 0], St[:, -1]]
        if edge.max() > 0.02 * St.max():                 # a neighbour inside the stamp
            continue
        f, _ = apflux(St, Vt, p[0], p[1], radii=(3.0,), ring=(6.6, 7.5))
        tot = float(box.sum() - np.median(edge) * 169); peak_snr = float(St.max() / math.sqrt(Vt[iy, ix]))
        if tot > 0 and 30 < peak_snr < 2000:
            out.append(dict(ratio3=f[3.0][0] / tot, total=tot, peak_snr=peak_snr, sigma=float(p[3])))
    return out
