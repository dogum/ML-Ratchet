"""Find a near body's last stop by stacking along curved tracks, one per trial distance.

Usage: python -I curve_scan.py <cutout.npz> [--observer results/observer.json] [--out <json>]

For a body a few AU away, Roman's acceleration bends its track by several pixels over the night, so a straight line
through the first two stops can miss the third (F158) one. Here the F146 and F106 stops are measured as in
astrometry.py. For each trial distance the parallax model is fitted to those two stops exactly (4 numbers, 4 unknowns)
and the F158 frames are stacked along the track that distance predicts. The distance whose track lights up the F158
stack is the body's distance, and the height of that peak says whether the third stop is really there.
Null: the same forced measurement on 60 copies of the best track shifted 6-16 px sideways onto empty sky.
Then the F158 position is measured in the best stack and all three stops go through the usual distance fit.
"""
import argparse, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import astrometry as A
from scipy.optimize import least_squares

ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--observer", default="results/observer.json"); ap.add_argument("--out")
a = ap.parse_args(); A.load_observer(a.observer)
cut = A.Cut(a.npz); c = cut.cand
off = A.offsets(A.star_diffs(cut), {b: (0.0, 0.0, 0.05, 0.05, 0, "none") for b in ("F106", "F158")})


def frames_of(b):
    idx = np.nonzero(cut.band == b)[0]
    w = np.array([np.median(cut.wgt[i][cut.wgt[i] > 0]) if (cut.wgt[i] > 0).any() else 0.0 for i in idx])
    return idx, w, float(np.average(cut.tau[idx], weights=w))


# the first two stops, measured as in astrometry.run (two passes: search velocity, then the two-stop velocity)
v = np.array([c["vx"], c["vy"]], float); meas = {}
for it in range(2):
    for b in ("F146", "F106"):
        idx, w, t_e = frames_of(b)
        if it == 0:
            p_e = cut.track(t_e)
            pb = (c.get("per_band") or {}).get(b)
            if pb and b != "F146":
                ox, oy, dvx, dvy = pb["track"]; p_e = np.array([c["x"] + ox, c["y"] + oy]) + (v + [dvx, dvy]) * t_e
        else:
            p_e = p0 + v * t_e
        m, _ = cut.measure(b, p_e, t_e, v); o = off[b]
        meas[b] = dict(m, t=t_e, x_cor=m["x"] - o[0], y_cor=m["y"] - o[1], ex_tot=math.hypot(m["ex"], o[2]), ey_tot=math.hypot(m["ey"], o[3]),
                       mjd=cut.mjd[idx].tolist(), w=w.tolist())
    P = np.array([[meas[b]["x_cor"], meas[b]["y_cor"]] for b in ("F146", "F106")]); T = np.array([meas[b]["t"] for b in ("F146", "F106")])
    v = (P[1] - P[0]) / (T[1] - T[0]); p0 = P[0] - v * T[0]
obs2 = np.array([np.r_[cut.pix2tp(meas[b]["x_cor"], meas[b]["y_cor"])] for b in ("F146", "F106")])
err2 = np.array([[math.hypot(meas[b]["ex_tot"] * A.PX, 0.002), math.hypot(meas[b]["ey_tot"] * A.PX, 0.002)] for b in ("F146", "F106")])
mj2 = [meas[b]["mjd"] for b in ("F146", "F106")]; wl2 = [meas[b]["w"] for b in ("F146", "F106")]
i158, w158, t158 = frames_of("F158"); o158 = off["F158"]
H, W = cut.sci.shape[1:]


def predicted_track(D):
    """F158 frame positions (reference pixels, as the frame maps see them) for distance D, fitted to the first two stops"""
    t = np.array([np.average((np.asarray(m) - cut.mjd_ref) * 24, weights=w) for m, w in zip(mj2, wl2)])
    O0 = A.observer(cut.mjd_ref); uc, e1, e2 = cut.basis(); Odot = (A.observer(cut.mjd_ref + 0.01) - A.observer(cut.mjd_ref - 0.01)) / (0.02 * 86400)
    k = D * A.AU / A.RAD / 3600.0; rate = (obs2[1] - obs2[0]) / (t[1] - t[0])
    p0_ = [obs2[0][0] - rate[0] * t[0], obs2[0][1] - rate[1] * t[0], rate[0] * k + Odot @ e1, rate[1] * k + Odot @ e2]
    r = least_squares(lambda p: ((A.model(cut, p, D, mj2, wl2) - obs2) / err2).ravel(), p0_, x_scale=[0.1, 0.1, 0.1, 0.1])
    tp = A.model(cut, r.x, D, [[m] for m in cut.mjd[i158]], [[1.0]] * len(i158))
    return np.array([cut.tp2pix(xi, eta) for xi, eta in tp]) + [o158[0], o158[1]], r.x


def stack_along(track, shift=(0.0, 0.0), half=8):
    """F158 difference frames stacked along per-frame reference positions (clipped, inverse-variance weighted)"""
    qbar = np.average(track, axis=0, weights=w158); te = qbar + shift
    hy, hx = np.mgrid[-half:half + 1, -half:half + 1]; D_, W_ = [], []
    for i, q in zip(i158, track):
        Xr, Yr = te[0] + hx + (q - qbar)[0], te[1] + hy + (q - qbar)[1]           # the object's spot in frame i
        X, Y = cut.to_frame(i, Xr, Yr)
        s = A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1]); wv = A.sample(cut.wgt[i], X - cut.box[0], Y - cut.box[1])
        okw = A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999
        inb = (X >= cut.box[0]) & (X <= cut.box[0] + W - 1) & (Y >= cut.box[1]) & (Y <= cut.box[1] + H - 1)
        t = A.sample(cut.tmpl["F158"], Xr - cut.box[0], Yr - cut.box[1]); D_.append(s - t); W_.append(np.where(okw & inb, wv, 0))
    D_, W_ = np.array(D_), np.array(W_)
    med = np.median(np.where(W_ > 0, D_, np.nan), 0); W_ = np.where(np.abs(D_ - np.nan_to_num(med)) * np.sqrt(W_) > 4.0, 0, W_)
    sw = W_.sum(0); S = np.where(sw > 0, (W_ * D_).sum(0) / np.maximum(sw, 1e-12), np.nan)
    return S, np.where(sw > 0, 1 / np.maximum(sw, 1e-12), np.nan), te


def forced(S, V, sig=1.0):
    """PSF-weighted flux at the centre of a stack and its significance"""
    h = S.shape[0] // 2; yy, xx = np.mgrid[-h:h + 1, -h:h + 1]; K = np.exp(-(xx ** 2 + yy ** 2) / (2 * sig * sig))
    ok = np.isfinite(S) & np.isfinite(V); K = np.where(ok, K, 0)
    f = float((K * np.nan_to_num(S)).sum() / max((K * K).sum(), 1e-12)); var = float((K * K * np.nan_to_num(V)).sum() / max((K * K).sum(), 1e-12) ** 2)
    return f / math.sqrt(var) if var > 0 else float("nan")


grid = np.geomspace(2.0, 60.0, 90); snr, tracks = [], {}
for D in grid:
    tr, _ = predicted_track(D); tracks[float(D)] = tr
    if not ((tr[:, 0] > cut.box[0] + 8).all() and (tr[:, 0] < cut.box[0] + W - 9).all() and (tr[:, 1] > cut.box[1] + 8).all() and (tr[:, 1] < cut.box[1] + H - 9).all()):
        snr.append(float("nan")); continue
    S, V, _ = stack_along(tr); snr.append(forced(S, V))
snr = np.array(snr); j = int(np.nanargmax(snr)); Dbest = float(grid[j])
# null: the best track moved sideways onto empty sky (both sides), same frames and weights
trb = tracks[Dbest]; dirn = trb[-1] - trb[0]; dirn = np.array([-dirn[1], dirn[0]]) / np.linalg.norm(dirn); nulls = []
rng = np.random.default_rng(1)
for k in range(60):
    sh = dirn * rng.uniform(6, 16) * rng.choice([-1, 1]) + rng.normal(0, 3, 2) * np.abs(dirn[::-1])
    trs = trb + sh
    if not ((trs[:, 0] > cut.box[0] + 8).all() and (trs[:, 0] < cut.box[0] + W - 9).all() and (trs[:, 1] > cut.box[1] + 8).all() and (trs[:, 1] < cut.box[1] + H - 9).all()):
        continue
    S, V, _ = stack_along(trs); nulls.append(forced(S, V))
nulls = np.array(nulls)
# the third stop measured in the best stack, then the usual three-stop distance fit
S, V, te = stack_along(trb, half=9); hh = S.shape[0] // 2
p, e, chi2 = A.gfit(S, V, hh, hh)
x158, y158 = te[0] - hh + p[0] - o158[0], te[1] - hh + p[1] - o158[1]
obs3 = np.vstack([obs2, np.r_[cut.pix2tp(x158, y158)]]); err3 = np.vstack([err2, [math.hypot(max(e[0], 0.02) * A.PX, 0.002), math.hypot(max(e[1], 0.02) * A.PX, 0.002)]])
f3 = A.fit_distance(cut, obs3, err3, mj2 + [cut.mjd[i158].tolist()], wl2 + [w158.tolist()])
u0 = cut.basis()[0]; th = f3["theta"]; uc, e1, e2 = cut.basis()
uu = uc + th[0] / A.RAD * e1 + th[1] / A.RAD * e2; uu /= np.linalg.norm(uu); X0 = A.observer(cut.mjd_ref) + f3["best"] * A.AU * uu
r_h = float(np.linalg.norm(X0) / A.AU); off_h = r_h - f3["best"]
out = dict(file=os.path.basename(a.npz), mag=c.get("mag"), stops=dict(F146=[meas["F146"][k] for k in ("x_cor", "y_cor", "snr")], F106=[meas["F106"][k] for k in ("x_cor", "y_cor", "snr")]),
           scan=[[round(float(D), 3), None if not np.isfinite(s_) else round(float(s_), 2)] for D, s_ in zip(grid, snr)],
           best_scan_distance_au=round(Dbest, 2), best_scan_snr=round(float(snr[j]), 2), null_n=int(len(nulls)),
           null_p99=round(float(np.percentile(nulls, 99)), 2) if len(nulls) else None, null_max=round(float(nulls.max()), 2) if len(nulls) else None,
           f158_fit=dict(x=round(float(x158), 3), y=round(float(y158), 3), snr=round(float(p[2] / e[2]), 2) if e[2] > 0 else None, sigma=round(float(p[3]), 3), chi2=round(chi2, 2)),
           distance_au=round(f3["best"], 2), distance_lo=round(f3["lo"], 2), distance_hi=round(f3["hi"], 2), chi2_min=round(f3["chi2_min"], 2),
           r_helio_au=round(r_h, 2), r_lo=round(f3["lo"] + off_h, 2), r_hi=round(f3["hi"] + off_h, 2), v_perp_kms=round(math.hypot(th[2], th[3]), 2),
           v_circ_kms=round(math.sqrt(A.GM / (r_h * A.AU)), 2),
           theta=[float(t_) for t_ in th], basis_radec=[float(v_) for v_ in cut.wsky[12]],
           chi2_curve=[[round(float(D_), 3), round(float(c_), 2) if np.isfinite(c_) else None] for D_, c_ in zip(f3["grid"], f3["chi"])])   # xi0, eta0 (arcsec), v1, v2 (km/s) at the cutout's centre
print(json.dumps({k: v_ for k, v_ in out.items() if k != "scan"}))
print("scan (AU, sigma):", " ".join(f"{D:.1f}:{s_:.1f}" for D, s_ in zip(grid[::6], snr[::6]) if np.isfinite(s_)))
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
