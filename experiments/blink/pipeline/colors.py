"""Near-infrared colours of every object: F106 and F158 total magnitudes measured the way photometry_check.py measures F146.

Usage (from experiments/blink): python -I pipeline/colors.py [--out results/colors.json]

Per object and filter: the frames are put on one grid along the object's measured track (its F106 or F158 stop from
results/.../astrometry*.json and the three-stop velocity; for the eastward bodies, the curved-track stops), the median
template leaves out the frames with the object within 5 px, the flux inside 3 px is corrected to the 13 x 13 box with
the same filter's stars, and the detector's own zero point (results/zeropoints.json) gives an AB magnitude. Errors are
scaled by the factor the F146 fake movers measured (results/photometry_check.json). The three filters were taken hours
apart (F146 17:25, F106 22:10, F158 04:05 UT), so a spinning, elongated body's brightness change adds to the scatter.
Solar colours for reference, from the Sun's AB absolute magnitudes (Willmer 2018, z/Y, J and H interpolated):
F106 - F146 about -0.08, F146 - F158 about -0.04, F106 - F158 about -0.12 (approximate). Each filter's conversion
keyword carries about 6% uncertainty, so any colour's zero is uncertain by about 0.08 mag.
"""
import argparse, glob, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import astrometry as A                                   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
src = open(f"{here}/photometry_check.py").read()
exec(src[src.index("def apflux"):src.index("def fake_check")])          # apflux, masked_stack
exec(src[src.index("def star_ratios"):src.index("def track_from_astrometry")])  # star_ratios
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/colors.json"); a = ap.parse_args()
ZP = json.load(open(f"{root}/results/zeropoints.json")); PH = json.load(open(f"{root}/results/photometry_check.json"))
KERR = PH["summary"]["error_scale"]; R3 = PH["summary"]["star_ratio3_median"]
phot = {(q["det"], round(q["x"]), round(q["y"])): q for q in PH["objects"]}
ast = {}
for f in glob.glob(f"{root}/results/run1/astrometry*.json") + glob.glob(f"{root}/results/run2/wfi*/astrometry*.json"):
    det = "wfi07" if "/run1/" in f else f.split("/")[-2]; kind = "mirror" if "mirror" in f else "main"
    for r in json.load(open(f)):
        if r.get("label") == "real":
            ast[(kind, det, round(r["x"]), round(r["y"]))] = r
scans = {}
for f in glob.glob(f"{root}/results/run2/wfi*/curve_scan_mirror.json"):
    for sc in json.load(open(f))["scans"]:
        scans[(f.split("/")[-2], sc["file"])] = sc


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


def t_band(cut, b):
    idx = np.nonzero(cut.band == b)[0]; w = np.array([np.median(cut.wgt[i][cut.wgt[i] > 0]) if (cut.wgt[i] > 0).any() else 0 for i in idx])
    return float(np.average(cut.tau[idx], weights=w))


rows = []
for kind, catf in (("main", "field_catalog.json"), ("mirror", "prograde_catalog.json")):
    for o in json.load(open(f"{root}/results/{catf}")):
        det, x, y = o["det"], round(o["x"]), round(o["y"]); name = f"{kind}_{x}_{y}.npz"
        files = sorted(glob.glob(f"{root}/work/cutouts/{det}*/{name}"), key=lambda f: "_p" not in f.split("/")[-2])
        if not files:
            continue
        cut = A.Cut(files[0]); q = phot.get((det, x, y)); row = dict(id=o["id"], det=det, F146=q["mag_total"] if q else None,
                                                                    F146_err=q["mag_total_err"] if q else None)
        sc = scans.get((det, name)); r = ast.get((kind, det, x, y))
        if sc:                                            # eastward bodies: stops from the curved-track fit
            T = [t_band(cut, "F146"), t_band(cut, "F106")]; P = [sc["stops"]["F146"][:2], sc["stops"]["F106"][:2]]
            f158 = sc.get("f158_fit") or {}
            if f158.get("x") is not None:
                T.append(t_band(cut, "F158")); P.append([f158["x"], f158["y"]])
        elif r:
            ep = r["epochs"]; bands = [b for b in ("F146", "F106", "F158") if b in ep]
            T = [float(ep[b]["t"]) for b in bands]; P = [[ep[b]["x"], ep[b]["y"]] for b in bands]
        else:
            continue
        names = ["F146", "F106", "F158"][:len(T)]; pos = {b: (np.array(P[i], float), T[i]) for i, b in enumerate(names) if b != "F146"}
        for b, (p_e, t_e) in pos.items():
            v = vel_at(T, P, t_e)                         # each filter stacked at its own speed: near bodies' tracks curve
            Sm, Vm = masked_stack(cut, p_e, t_e, v, band=b); h = Sm.shape[0] // 2
            p, e, chi2 = A.gfit(np.nan_to_num(Sm), np.where(np.isfinite(Vm), Vm, np.inf), h, h)
            cx, cy = (p[0], p[1]) if abs(p[0] - h) < 2 and abs(p[1] - h) < 2 else (h, h)
            fl, _ = apflux(Sm, Vm, cx, cy, radii=(3.0,)); st = star_ratios(cut, band=b)
            r3 = float(np.median([s_["ratio3"] for s_ in st])) if st else None
            f_tot = fl[3.0][0] / (r3 or R3); zp = ZP[det][b]["zp"]
            row[b] = zp - 2.5 * math.log10(f_tot) if f_tot > 0 else None
            row[b + "_err"] = 1.0857 * KERR * fl[3.0][1] / fl[3.0][0] if fl[3.0][0] > 0 else None
            row[b + "_snr"] = fl[3.0][0] / fl[3.0][1] if fl[3.0][1] > 0 else None
            row[b + "_star_ratio3"] = r3
        if row.get("F106") and row.get("F146"):
            row["F106_F146"] = row["F106"] - row["F146"]
        if row.get("F158") and row.get("F146"):
            row["F146_F158"] = row["F146"] - row["F158"]
        if row.get("F106") and row.get("F158"):
            row["F106_F158"] = row["F106"] - row["F158"]   # leaves F146 out: no F146 epoch in it
        rows.append(row)
        print(f"{o['id']!s:>4} {det} F146 {row['F146'] or 0:6.2f}  F106 {row.get('F106') or 0:6.2f}  F158 {row.get('F158') or 0:6.2f}", flush=True)

good = [r_ for r_ in rows if r_.get("F106_F146") is not None and r_.get("F146_F158") is not None and isinstance(r_["id"], int)
        and r_["F106_err"] < 0.1 and r_["F158_err"] < 0.1 and r_["F146_err"] < 0.1]
c1 = np.array([r_["F106_F146"] for r_ in good]); c2 = np.array([r_["F146_F158"] for r_ in good]); c3 = np.array([r_["F106_F158"] for r_ in good])
e3 = np.array([math.hypot(r_["F106_err"], r_["F158_err"]) for r_ in good])
summary = dict(n=len(rows), n_good=len(good), good_rule="errors under 0.1 mag in all three filters",
               F106_F146_median=round(float(np.median(c1)), 3) if len(c1) else None, F106_F146_sd=round(float(np.std(c1)), 3) if len(c1) else None,
               F146_F158_median=round(float(np.median(c2)), 3) if len(c2) else None, F146_F158_sd=round(float(np.std(c2)), 3) if len(c2) else None,
               F106_F158_median=round(float(np.median(c3)), 3) if len(c3) else None, F106_F158_sd=round(float(np.std(c3)), 3) if len(c3) else None,
               F106_F158_intrinsic_sd=round(float(np.sqrt(max(0.0, c3.var() - np.mean(e3 ** 2)))), 3) if len(c3) else None,
               corr_F106F146_F146F158=round(float(np.corrcoef(c1, c2)[0, 1]), 2) if len(c1) > 2 else None, zp_uncertainty_mag=0.06,
               solar=dict(F106_F146=-0.08, F146_F158=-0.04, F106_F158=-0.12))
json.dump(dict(note=__doc__.split("\n\n")[1].replace("\n", " "), summary=summary, objects=rows), open(a.out, "w"), indent=1)
print(json.dumps(summary, indent=1))
