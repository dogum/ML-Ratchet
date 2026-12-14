"""Brightness against time for the brightest objects, with planted constant movers as the yardstick.

Usage (from experiments/blink): python -I pipeline/lightcurve.py <cutout folder> [--out results/lightcurves.json] [--png <file>]

Rules fixed before any real object was measured (NOTEBOOK 2026-12-14):
  - Objects: the 15 with total F146 brighter than 26 AB in results/colors.json (13 westward, P1 and P2).
  - Per filter, the frames are split into bins of 4 consecutive frames (F146 24 -> 6 bins over 2 h; F106 and F158
    48 -> 12 bins over 4 h each; about 0.35 h per bin). The star-removing template is the median of all of that
    filter's frames, leaving out at each pixel the frames with the object within 5 px (as aperture.masked_stack).
    Each bin is stacked along the object's track and measured by a weighted fit of a pixel-integrated Gaussian whose
    centre and width are fixed from the whole filter's stack (amplitude free, pixels within 4 px), background from
    the median of a ring 6-9 px out. Changed from a 3 px aperture after the first test on #1: with 4 frames a bin,
    most 3 px apertures held a pixel masked in every frame (2-14% of pixels are masked, on and off the track
    alike), and the aperture then has no value. The fit gives masked pixels zero weight.
  - Track: the three astrometry stops (results/run*/.../astrometry.json); for P1 and P2 the curved-track stops
    (curve_scan_mirror.json). Velocity at each filter's mid-time from a quadratic through the stops, as colors.py.
  - Yardstick: 8 constant movers with the object's own fitted flux, planted 10, 14, 18 and 22 px either side of its
    track (pixel-integrated Gaussians, aperture.fake_check's shape), each in a fresh copy of the cutout and measured
    the same way. chi2 is against a constant, with the aperture errors from the pixel weights.
  - A filter shows variation if the object's chi2 exceeds the largest of its 8 plants' chi2 in that filter.
  - A period is fitted only for objects that vary in both F106 and F158 (the two 4 h blocks): a sinusoid with a free
    mean per filter, periods 1-20 h, compared with the same fit to each plant. Exploratory: the 1.8 h gap between
    blocks and the unknown colour leave aliases, and a double-peaked curve doubles the spin period.
"""
import argparse, glob, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import astrometry as A                                   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ap = argparse.ArgumentParser(); ap.add_argument("cutouts"); ap.add_argument("--out", default=f"{root}/results/lightcurves.json")
ap.add_argument("--png"); ap.add_argument("--only", help="one object id, for testing"); a = ap.parse_args()
BIN = 4; ACROSS = (10.0, 14.0, 18.0, 22.0); BANDS = ("F146", "F106", "F158"); PERIODS = np.geomspace(1.0, 20.0, 600)


def vel_at(T, P, t):
    """velocity at time t from a quadratic through three (t, position) stops, or the straight line through two"""
    T = np.asarray(T, float); P = np.asarray(P, float)
    if len(T) < 3:
        return (P[-1] - P[0]) / (T[-1] - T[0])
    d = np.zeros(2)
    for i in range(3):
        j, k = [n for n in range(3) if n != i]
        d += P[i] * ((t - T[j]) + (t - T[k])) / ((T[i] - T[j]) * (T[i] - T[k]))
    return d


def pos_at(T, P, t):
    """position at time t on the same quadratic (or line)"""
    T = np.asarray(T, float); P = np.asarray(P, float)
    if len(T) < 3:
        return P[0] + (P[-1] - P[0]) * (t - T[0]) / (T[-1] - T[0])
    out = np.zeros(2)
    for i in range(3):
        j, k = [n for n in range(3) if n != i]
        out += P[i] * (t - T[j]) * (t - T[k]) / ((T[i] - T[j]) * (T[i] - T[k]))
    return out


def t_band(cut, b):
    idx = np.nonzero(cut.band == b)[0]; w = np.array([np.median(cut.wgt[i][cut.wgt[i] > 0]) if (cut.wgt[i] > 0).any() else 0 for i in idx])
    return float(np.average(cut.tau[idx], weights=w))


def regrid(cut, i):
    X, Y = cut.to_frame(i, cut.gx, cut.gy)
    s = A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1])
    ok = A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999
    return s, ok


def template(cut, b, track, rmask=5.0, nmin=6):
    """median of the filter's frames on the reference grid, leaving out frames with the object within rmask px"""
    idx = np.nonzero(cut.band == b)[0]; reg, okw = zip(*[regrid(cut, i) for i in idx]); reg, okw = np.array(reg), np.array(okw)
    pos = np.array([track(cut.tau[i]) for i in idx])
    dist = np.where(okw, np.hypot(cut.gx[None] - pos[:, 0, None, None], cut.gy[None] - pos[:, 1, None, None]), -1.0)
    far = dist >= rmask; kth = np.sort(dist, 0)[-nmin]
    use = np.where(far.sum(0) >= nmin, far, (dist >= kth[None]) & (dist >= 0))
    return np.nanmedian(np.where(use, reg, np.nan), 0)


def stack(cut, frames, tm, track, half=9):
    """template-subtracted, weight-averaged stamp centred on the track, over the given frames"""
    hy, hx = np.mgrid[-half:half + 1, -half:half + 1]; D, Wt = [], []
    tok_img = np.isfinite(tm).astype(np.float32); tm0 = np.nan_to_num(tm)
    for i in frames:
        p = track(cut.tau[i]); Xr, Yr = p[0] + hx, p[1] + hy; X, Y = cut.to_frame(i, Xr, Yr)
        s = A.sample(cut.sci[i], X - cut.box[0], Y - cut.box[1]); w = A.sample(cut.wgt[i], X - cut.box[0], Y - cut.box[1])
        ok = A.sample((cut.wgt[i] > 0).astype(np.float32), X - cut.box[0], Y - cut.box[1]) > 0.999
        t = A.sample(tm0, Xr - cut.box[0], Yr - cut.box[1]); tok = A.sample(tok_img, Xr - cut.box[0], Yr - cut.box[1]) > 0.999
        D.append(s - t); Wt.append(np.where(ok & tok, w, 0))
    D, Wt = np.array(D), np.array(Wt); sw = Wt.sum(0)
    S = np.where(sw > 0, (Wt * D).sum(0) / np.maximum(sw, 1e-12), np.nan)
    return S, np.where(sw > 0, 1 / np.maximum(sw, 1e-12), np.nan)


def curve(cut, b, track, centre=None):
    """per-bin fitted fluxes along track; centre and width (stamp pixels) from the whole filter's stack unless given"""
    idx = np.nonzero(cut.band == b)[0]; tm = template(cut, b, track)
    if centre is None:
        S, V = stack(cut, idx, tm, track); h = S.shape[0] // 2
        p, e, chi2 = A.gfit(np.nan_to_num(S), np.where(np.isfinite(V), V, np.inf), h, h)
        good = abs(p[0] - h) < 2 and abs(p[1] - h) < 2 and 0.5 <= p[3] <= 1.5
        centre = (p[0], p[1], p[3]) if good else (h, h, 0.8)
    out = []
    for g in [idx[k:k + BIN] for k in range(0, len(idx), BIN)]:
        S, V = stack(cut, g, tm, track); f, e = psf_flux(S, V, *centre)
        out.append((float(np.mean(cut.tau[g])), f, e))
    return np.array(out), centre


def psf_flux(S, V, cx, cy, sig, rfit=4.0, ring=(6.0, 9.0)):
    """amplitude of a pixel-integrated Gaussian (total flux) at fixed centre and width; masked pixels weigh nothing"""
    from math import erf, sqrt
    H, W = S.shape; yy, xx = np.mgrid[0:H, 0:W]; rr = np.hypot(xx - cx, yy - cy)
    bgm = (rr >= ring[0]) & (rr <= ring[1]) & np.isfinite(S); bg = float(np.median(S[bgm])) if bgm.sum() > 10 else 0.0
    E = np.vectorize(lambda u: erf(u / (sig * sqrt(2))))
    P = 0.25 * (E(xx + 0.5 - cx) - E(xx - 0.5 - cx)) * (E(yy + 0.5 - cy) - E(yy - 0.5 - cy))
    ok = (rr <= rfit) & np.isfinite(S) & np.isfinite(V) & (V > 0)
    if ok.sum() < 12:
        return float("nan"), float("nan")
    w = 1 / V[ok]; den = float(np.sum(w * P[ok] ** 2))
    return float(np.sum(w * P[ok] * (S[ok] - bg)) / den), float(1 / np.sqrt(den))


def chi2_const(c):
    ok = np.isfinite(c[:, 1]) & (c[:, 2] > 0)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    w = 1 / c[ok, 2] ** 2; m = float(np.sum(w * c[ok, 1]) / w.sum())
    return float(np.sum(w * (c[ok, 1] - m) ** 2)), m


def period_scan(curves):
    """best sinusoid over PERIODS with a free mean per filter; returns (periods, delta chi2 against constant means)"""
    rows = [(k, t, f, e) for k, c in enumerate(curves) for t, f, e in c if np.isfinite(f) and e > 0]
    k = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows]); w = 1 / np.array([r[3] for r in rows]) ** 2
    M0 = np.stack([(k == j).astype(float) for j in range(len(curves))], 1)
    def chi(M):
        sw = np.sqrt(w); c, *_ = np.linalg.lstsq(M * sw[:, None], y * sw, rcond=None); return float(np.sum(w * (y - M @ c) ** 2))
    c0 = chi(M0); d = np.array([c0 - chi(np.c_[M0, np.cos(2 * np.pi * t / P), np.sin(2 * np.pi * t / P)]) for P in PERIODS])
    return d


def tracks_for(cut, stops):
    """per-filter tracks: position on the quadratic through the stops at each filter's mid-time, moving at the
    quadratic's velocity there (each filter's frames span 2-4 h, over which the curve's bend is under 0.1 px)"""
    T = [s[0] for s in stops]; P = [s[1] for s in stops]; tr = {}
    for b in BANDS:
        t_e = t_band(cut, b); p_e = pos_at(T, P, t_e); v = vel_at(T, P, t_e)
        tr[b] = (lambda t, p_e=p_e, v=v, t_e=t_e: p_e + v * (t - t_e), v)
    return tr


# ---- the objects -------------------------------------------------------------------------------------------------
colors = {str(o["id"]): o for o in json.load(open(f"{root}/results/colors.json"))["objects"]}
pick = [o for o in colors.values() if o.get("F146") is not None and o["F146"] < 26]
if a.only:
    pick = [o for o in pick if str(o["id"]) == a.only]
cat = {str(o["id"]): (o, "main") for o in json.load(open(f"{root}/results/field_catalog.json"))}
cat.update({str(o["id"]): (o, "mirror") for o in json.load(open(f"{root}/results/prograde_catalog.json"))})
ast = {}
for f in glob.glob(f"{root}/results/run1/astrometry.json") + glob.glob(f"{root}/results/run2/wfi*/astrometry.json"):
    det = "wfi07" if "/run1/" in f else f.split("/")[-2]
    for r in json.load(open(f)):
        if r.get("label") == "real":
            ast[(det, round(r["x"]), round(r["y"]))] = r
scans = {}
for f in glob.glob(f"{root}/results/run2/wfi*/curve_scan_mirror.json"):
    for sc in json.load(open(f))["scans"]:
        scans[(f.split("/")[-2], sc["file"])] = sc

results = []
for o in sorted(pick, key=lambda o: o["F146"]):
    c, kind = cat[str(o["id"])]; det, x, y = c["det"], round(c["x"]), round(c["y"]); name = f"{kind}_{x}_{y}.npz"
    path = os.path.join(a.cutouts, name)
    if not os.path.exists(path):
        print(f"{o['id']}: no cutout {path}", flush=True); continue
    cut = A.Cut(path)
    if kind == "mirror":
        sc = scans[(det, name)]; stops = [(t_band(cut, "F146"), sc["stops"]["F146"][:2]), (t_band(cut, "F106"), sc["stops"]["F106"][:2])]
        if (sc.get("f158_fit") or {}).get("x") is not None:
            stops.append((t_band(cut, "F158"), [sc["f158_fit"]["x"], sc["f158_fit"]["y"]]))
    else:
        ep = ast[(det, x, y)]["epochs"]; stops = [(float(ep[b]["t"]), [ep[b]["x"], ep[b]["y"]]) for b in BANDS if b in ep]
    tr = tracks_for(cut, stops); row = dict(id=o["id"], det=det, x=x, y=y, F146=o["F146"], bands={})
    real = {b: curve(cut, b, tr[b][0]) for b in BANDS}
    plants = {b: [] for b in BANDS}
    for side in (-1, 1):
        for d in ACROSS:
            pc = A.Cut(path)
            for b in BANDS:                                # one plant per filter block, on that filter's track, same flux
                v = tr[b][1]; nrm = np.array([-v[1], v[0]]) / max(np.hypot(*v), 1e-9); off = side * d * nrm
                ptrack = lambda t, b=b, off=off: tr[b][0](t) + off
                idx = set(np.nonzero(pc.band == b)[0].tolist()); flux = max(chi2_const(real[b][0])[1], 1e-6)
                pc.inject(lambda i, ptrack=ptrack, idx=idx: ptrack(pc.tau[i]) if i in idx else np.array([-1e4, -1e4]), flux)
            for b in BANDS:
                v = tr[b][1]; nrm = np.array([-v[1], v[0]]) / max(np.hypot(*v), 1e-9); off = side * d * nrm
                cv, _ = curve(pc, b, lambda t, b=b, off=off: tr[b][0](t) + off, centre=real[b][1])
                plants[b].append(cv)
    for b in BANDS:
        cv = real[b][0]; x2, m = chi2_const(cv); px2 = [chi2_const(p)[0] for p in plants[b]]
        mags = [-2.5 * math.log10(f / m) if f > 0 and m > 0 else None for f in cv[:, 1]]
        merr = [1.0857 * e / f if f > 0 else None for f, e in cv[:, 1:]]
        good = [q for q in mags if q is not None]
        row["bands"][b] = dict(t=[round(float(t), 3) for t in cv[:, 0]], dmag=[None if q is None else round(q, 3) for q in mags],
                               dmag_err=[None if q is None else round(q, 3) for q in merr], flux_mean=m, n_bins=int(len(cv)),
                               chi2=round(x2, 2), plant_chi2=[round(p, 2) for p in px2], plant_chi2_max=round(float(np.nanmax(px2)), 2),
                               varies=bool(x2 > np.nanmax(px2)), peak_to_peak=round(max(good) - min(good), 3) if good else None)
    if row["bands"]["F106"]["varies"] and row["bands"]["F158"]["varies"]:
        d_real = period_scan([real["F106"][0], real["F158"][0]])
        d_pl = [period_scan([plants["F106"][k], plants["F158"][k]]).max() for k in range(len(plants["F106"]))]
        j = int(np.argmax(d_real)); peaks = [i for i in range(1, len(d_real) - 1) if d_real[i] >= d_real[i - 1] and d_real[i] >= d_real[i + 1]]
        row["period"] = dict(best_h=round(float(PERIODS[j]), 2), delta_chi2=round(float(d_real[j]), 1),
                             plant_delta_chi2_max=round(float(max(d_pl)), 1),
                             other_peaks_h=[round(float(PERIODS[i]), 2) for i in sorted(peaks, key=lambda i: -d_real[i])[1:4]], exploratory=True)
    results.append(row)
    s = " ".join(f"{b} chi2 {row['bands'][b]['chi2']:.1f}/{row['bands'][b]['plant_chi2_max']:.1f}{'*' if row['bands'][b]['varies'] else ''}"
                 f" p2p {row['bands'][b]['peak_to_peak']}" for b in BANDS)
    print(f"{o['id']!s:>3} {det} F146 {o['F146']:.2f}  {s}  {row.get('period', '')}", flush=True)

json.dump(dict(note=__doc__.split("\n\n")[1].replace("\n", " "), bin_frames=BIN, plant_offsets_px=ACROSS, objects=results),
          open(a.out, "w"), indent=1)

if a.png and results:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = len(results); cols = 3; rws = math.ceil(n / cols)
    fig, axs = plt.subplots(rws, cols, figsize=(cols * 4.2, rws * 2.6), sharex=True, squeeze=False)
    colr = dict(F146="#0f766e", F106="#2563eb", F158="#b45309")
    for ax, r in zip(axs.flat, results):
        for b in BANDS:
            d = r["bands"][b]; t = np.array(d["t"]); m = np.array([np.nan if q is None else q for q in d["dmag"]], float)
            e = np.array([np.nan if q is None else q for q in d["dmag_err"]], float)
            ax.errorbar(t, m, e, fmt="o", ms=3, lw=0.8, color=colr[b], label=f"{b}{' varies' if d['varies'] else ''}")
        ax.invert_yaxis(); ax.axhline(0, color="#999", lw=0.5)
        ax.set_title(f"#{r['id']} {r['det']} F146 {r['F146']:.2f}", fontsize=9); ax.legend(fontsize=6, loc="lower right", frameon=False)
    for ax in axs.flat[n:]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("hours from the F146 mid-time")
    for ax in axs[:, 0]:
        ax.set_ylabel("mag − filter mean")
    fig.tight_layout(); fig.savefig(a.png, dpi=110)
