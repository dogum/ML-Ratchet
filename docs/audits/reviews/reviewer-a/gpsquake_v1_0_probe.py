"""Reviewer A probe for GPSQuake v1.0 (base 74bf84d). Read-only, deterministic.

Run from the repository root:

    OPENBLAS_NUM_THREADS=1 python -X utf8 docs/audits/reviews/reviewer-a/gpsquake_v1_0_probe.py

Uses numpy/scipy, the model module (models/gpsquake/gpsquake.py) and, for section L only, the model's own
numpy-only physics checks (models/gpsquake/training/physics_check.py, called in memory; nothing is written).
The real dev/exam windows (work/real_splits.npz) and simulated banks are not in the repository, so every
real-data probe below runs on the six shipped exam examples (models/gpsquake/examples/).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
MODEL = os.path.join(ROOT, "models", "gpsquake")
sys.path.insert(0, MODEL)
import gpsquake as G  # noqa: E402

M = G.GPSQuake()
P = M.params
P_PHYS = dict(P, use_svgp_head=False)
EX = np.load(os.path.join(MODEL, "examples", "examples.npz"))
META = json.load(open(os.path.join(MODEL, "examples", "examples.json"), encoding="utf-8"))["examples"]
D = {
    e["station"]: (
        EX[f"e{e['idx']}_t"].astype(np.float64),
        EX[f"e{e['idx']}_y"].astype(np.float64),
        EX[f"e{e['idx']}_sig"].astype(np.float64),
    )
    for e in META
}


def run(t, y, s, params=P):
    return G.predict_single(t, y, s, params)


def pv(r):
    return np.array([r["probs"][k] for k in G.CLASSES])


def short(r):
    p = pv(r)
    d = r["displacement_mm"]
    return f"{r['label']:10s} P=[{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}] d=({d[0]:7.2f},{d[1]:7.2f},{d[2]:7.2f}) mm"


def hdr(s):
    print("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100)


# ---------------------------------------------------------------------------------------------
hdr("A. Shipped weights: inventory, finiteness, zeroed slots, bounds, SVGP standardization")
w = np.load(os.path.join(MODEL, "gpsquake_weights.npz"), allow_pickle=False)
groups = {"gp_hyper": 0, "widen": 0, "svgp_active": 0, "svgp_disp": 0}
for k in w.files:
    if w[k].dtype.kind != "f":
        continue
    n = w[k].size
    assert np.all(np.isfinite(w[k])), k
    if k == "widen_mm":
        groups["widen"] += n
    elif k in ("svgp_alpha_disp", "svgp_b_disp"):
        groups["svgp_disp"] += n
    elif k.startswith("svgp_"):
        groups["svgp_active"] += n
    else:
        groups["gp_hyper"] += n
print("stored floats by group:", groups, "total", sum(groups.values()))
print("displacement-head slots exactly zero:", int(np.sum(w["svgp_alpha_disp"] == 0) + np.sum(w["svgp_b_disp"] == 0)), "of", groups["svgp_disp"])
cfg = json.loads(str(w["config_json"]))
print("scalar config (stored in JSON, not counted above):", {k: v for k, v in cfg.items() if isinstance(v, float)})
# Bounds copied from training/gp_torch.py PhysicsKernelGPModule (log-range / sigmoid-range constraints)
BOUNDS = {
    "sig_a1": (1.0, 40.0, "log"), "sig_a2": (0.4, 20.0, "log"), "ell_qp": (1.0, 25.0, "log"),
    "sig_fl1": (0.1, 12.0, "log"), "ell_fl1": (2.0, 35.0, "log"), "sig_fl2": (0.1, 12.0, "log"),
    "ell_fl2": (25.0, 160.0, "log"), "sig_rw": (0.1, 12.0, "log"), "ell_rw": (90.0, 600.0, "log"),
    "sig_floor": (0.1, 8.0, "log"), "alpha_obs": (0.2, 4.5, "log"), "nu0": (4.0, 120.0, "log"),
    "gamma_eq_u": (0.1, 1.5, "log"), "rho_post": (0.05, 0.75, "log"), "r_sp": (-0.2, 0.85, "lin"),
    "log_eq_off_weight": (-7.0, 0.0, "lin"), "gamma_sse_u": (0.05, 1.2, "log"), "bf_temp": (0.25, 5.0, "log"),
}
near = []
for k, (lo, hi, kind) in BOUNDS.items():
    v = np.atleast_1d(np.asarray(P[k], dtype=np.float64))
    f = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if kind == "log" else (v - lo) / (hi - lo)
    for c, fc in enumerate(f):
        if fc < 0.08 or fc > 0.92:
            near.append(f"{k}[{c}]={v[c]:.3f} at {fc:.1%} of [{lo},{hi}]")
print("hyperparameters within 8% of a training bound:", near if near else "none")
print("svgp_x_std min", float(P["svgp_x_std"].min()), "(floor 1e-3) | svgp_ell range", float(P["svgp_ell"].min()), float(P["svgp_ell"].max()), "(clamp 0.3..20)")

# ---------------------------------------------------------------------------------------------
hdr("B. Six shipped exam examples: outputs, SVGP head contribution, feature z-scores, site/golden agreement")
site_meta = json.load(open(os.path.join(ROOT, "site", "public", "instruments", "gpsquake", "examples.json"), encoding="utf-8"))["meta"]
golden = open(os.path.join(ROOT, "tests", "golden", "gpsquake.txt"), encoding="utf-8").read().splitlines()[3:]
for j, e in enumerate(META):
    t, y, s = D[e["station"]]
    r = G.predict_single(t, y, s, P, return_internals=True)
    f = r["_svgp_feat"]
    z = (f - P["svgp_x_mean"]) / P["svgp_x_std"]
    dl, _ = G._svgp_rbf_predict(f, P)
    rp = run(t, y, s, P_PHYS)
    sp = site_meta[j]["python"]
    dsite = max(np.max(np.abs(np.array(sp["probs"]) - pv(r))), np.max(np.abs(np.array(sp["disp_mm"]) - r["displacement_mm"])))
    gh = float(re.search(r"\|\s+([-\d.]+) \+/-", golden[j]).group(1))
    print(f"{e['station']:5s} truth={e['truth_label'][:28]:28s} -> {short(r)}")
    print(f"      physics-only P={np.round(pv(rp), 3)} | SVGP delta-logits={np.round(dl, 3)} | max|z|={np.max(np.abs(z)):.2f} (feature {int(np.argmax(np.abs(z)))})"
          f" | site json diff {dsite:.1e} | golden horiz {gh} vs {r['horiz_mm']:.1f}")

# ---------------------------------------------------------------------------------------------
hdr("C. Invariances that must hold exactly: row order and constant offset")
worst_shuf = worst_off = 0.0
for st, (t, y, s) in D.items():
    r0 = run(t, y, s)
    p = np.random.default_rng(0).permutation(len(t))
    r1 = run(t[p], y[p], s[p])
    r2 = run(t, y + np.array([100.0, -50.0, 30.0]), s)
    worst_shuf = max(worst_shuf, np.max(np.abs(pv(r0) - pv(r1))), np.max(np.abs(np.subtract(r0["displacement_mm"], r1["displacement_mm"]))))
    worst_off = max(worst_off, np.max(np.abs(pv(r0) - pv(r2))), np.max(np.abs(np.subtract(r0["displacement_mm"], r2["displacement_mm"]))))
print(f"row shuffle max change {worst_shuf:.2e}; +(100,-50,30) mm offset max change {worst_off:.2e}")

# ---------------------------------------------------------------------------------------------
hdr("D. Candidate-epoch dependence: the same real step re-timed relative to t = 0")
for st in ("J968", "J263"):
    t, y, s = D[st]
    row = []
    for d in (-20, -10, -5, 0, 5, 10, 20):
        tn = t - d
        k = tn >= -365
        r = run(tn[k], y[k], s[k])
        row.append(f"{d:+d}d:{r['label'][:4]} {max(r['probs'].values()):.3f}")
    print(f"{st} (real Noto step; event placed at t = d):", " | ".join(row))
t, y, s = D["HSRE"]
print("Synthetic E+N step (amp/sqrt2 each) and tanh ramp (tau 10 d) added to quiet HSRE, label and top P by onset day:")
for kind in ("step", "ramp10"):
    for amp in (5.0, 10.0, 30.0):
        row = []
        for t0 in (-20, -15, -10, -8, -5, -3, 0, 3, 5, 8, 10, 15, 20):
            sh = (t > t0).astype(float) if kind == "step" else 0.5 * (1.0 + np.tanh((t - t0) / 10.0))
            yy = y.copy()
            yy[:, 0] += amp / math.sqrt(2) * sh
            yy[:, 1] += amp / math.sqrt(2) * sh
            r = run(t, yy, s)
            row.append(f"{t0:+d}:{r['label'][:2]}{max(r['probs'].values()):.2f}")
        print(f"  {kind:6s} {amp:4.0f} mm  " + " ".join(row))
lw = G._log_softmax(np.where(G.EQ_INT_IS_CENTER, 0.0, float(P["log_eq_off_weight"])))
print(f"EQ onset prior mass on off-centre days (+-5, +-8, +-12): {np.exp(lw[~G.EQ_INT_IS_CENTER]).sum():.5f};"
      f" SSE onset grid {G.SSE_TIMES.min():+.0f}..{G.SSE_TIMES.max():+.0f} d uniform, smallest tau {G.SSE_TAUS.min()} d")

# ---------------------------------------------------------------------------------------------
hdr("E. Input guardrails (public API) and the UI slider corner (post-event days 7 + gap 15)")
t, y, s = D["HSRE"]
cases = {
    "class API, all-NaN y": lambda: M.predict(t, np.full_like(y, np.nan), s),
    "empty arrays": lambda: run(t[:0], y[:0], s[:0]),
    "single observation": lambda: run(t[:1], y[:1], s[:1]),
    "pre-event only (no t >= 0)": lambda: run(t[t < 0], y[t < 0], s[t < 0]),
    "post-event only (no t < 0)": lambda: run(t[t >= 0], y[t >= 0], s[t >= 0]),
    "one NaN row via predict_single": lambda: run(t, np.where(np.arange(len(t))[:, None] == 200, np.nan, y), s),
}
for k, f in cases.items():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = f()
        print(f"  {k:34s} -> {short(r)} sigma={np.round(r['displacement_sigma_mm'], 1)}")
    except Exception as ex:  # noqa: BLE001
        print(f"  {k:34s} -> raises {type(ex).__name__}: {str(ex)[:70]}")
print("  UI corner: keep t <= 7 and drop days 0..14 (no post-event observation left):")
for st, (t, y, s) in D.items():
    k = (t <= 7) & ~((t >= 0) & (t < 15))
    r = run(t[k], y[k], s[k])
    print(f"    {st:5s} n_post={int(np.sum(t[k] >= 0))} -> {short(r)}")

# ---------------------------------------------------------------------------------------------
hdr("F. Documented single-station limits on quiet HSRE (glitch lengths, antenna-like steps)")
t, y, s = D["HSRE"]
for desc, (t0, L, amp) in {
    "1-day +60 mm E at t=-10": (-10, 1, 60), "5-day +60 mm E at t=-10": (-10, 5, 60),
    "10-day +60 mm E at t=-10": (-10, 10, 60), "sustained +5 mm E at t=0": (0, 999, 5),
    "sustained +10 mm E at t=+30": (30, 999, 10),
}.items():
    yy = y.copy()
    kk = (t >= t0) & (t < t0 + L)
    yy[kk, 0] += amp
    print(f"  {desc:30s} -> {short(run(t, yy, s))}")

# ---------------------------------------------------------------------------------------------
hdr("G. Class-conditional simulator augmentations (prior ETS only in SSE banks; near-quake outage only in EQ banks)")
for st in ("HSRE", "JORD"):
    t, y, s = D[st]
    base = pv(run(t, y, s))
    worst = 0.0
    for amp in (2.0, 4.0, 6.0, 10.0):
        for t0 in (-300.0, -250.0, -200.0):
            yy = y.copy()
            ramp = 0.5 * (1.0 + np.tanh((t - t0) / 10.0))
            yy[:, 0] += amp / math.sqrt(2) * ramp
            yy[:, 1] += amp / math.sqrt(2) * ramp
            worst = max(worst, pv(run(t, yy, s))[2] - base[2])
    print(f"  {st}: prior ramp (2-10 mm at t=-300..-200) max rise in P(slow_slip) {worst:+.3f} (base {base[2]:.3f})")
for st in ("JORD", "UKU1", "HSRE"):
    t, y, s = D[st]
    k = ~((t >= 0) & (t < 15))
    a, b = pv(run(t[k], y[k], s[k])), pv(run(t[k], y[k], s[k], P_PHYS))
    a0, b0 = pv(run(t, y, s)), pv(run(t, y, s, P_PHYS))
    print(f"  {st}: drop days 0..14 -> P(eq) full {a0[1]:.3f}->{a[1]:.3f}, physics-only {b0[1]:.3f}->{b[1]:.3f}")

# ---------------------------------------------------------------------------------------------
hdr("H. Signal-scrambled / metadata-only inputs (timestamps, gaps and formal sigma kept)")
for st, (t, y, s) in D.items():
    r0 = run(t, np.zeros_like(y), s)
    p = np.random.default_rng(1).permutation(len(t))
    r1 = run(t, y[p], s)
    print(f"  {st:5s} y=0 -> {short(r0)} | rows of y permuted in time -> {short(r1)}")

# ---------------------------------------------------------------------------------------------
hdr("I. Rung arithmetic replay from ratchet.yaml (stated rule and coded rule)")
txt = open(os.path.join(MODEL, "ratchet.yaml"), encoding="utf-8").read()
rungs = []
for blk in re.split(r"\n  - id: ", txt)[1:]:
    rid = blk.split("\n", 1)[0].strip()
    g = lambda pat: float(re.search(pat, blk).group(1))  # noqa: E731
    rungs.append({
        "id": rid, "sim": g(r"\n    sim: ([\d.]+)"), "f1": g(r"dev_macro_f1: ([\d.]+)"),
        "mae": g(r"dev_eq_horiz_mae: ([\d.]+)"), "far": g(r"dev_seas_far: ([\d.]+)"),
        "dec": re.search(r"decision: (\w+)", blk).group(1),
        "m": [float(x) for x in re.findall(r"\n    - ([\d.]+)", blk)],
    })
inc = None
for r in rungs:
    if inc is None:
        mine, why = "kept", "first"
    else:
        dsim = r["sim"] - inc["sim"]
        lim_mae = max(inc["mae"] * 1.12, inc["mae"] + 0.5)
        ok_f1 = r["f1"] >= inc["f1"] - 0.02
        ok_mae = r["mae"] <= lim_mae
        ok_far_stated = r["far"] <= inc["far"] + 0.04 + 1e-12
        ok_far_code = r["far"] <= inc["far"] + 0.041
        keep = dsim > 0.01 and ok_f1 and ok_mae and ok_far_code
        keep_stated = dsim > 0.01 and ok_f1 and ok_mae and ok_far_stated
        mine = "kept" if keep else "rejected"
        why = (f"dsim={dsim:+.4f} F1 {r['f1']:.4f}/{inc['f1']:.4f} MAE {r['mae']:.3f}<= {lim_mae:.3f}:{ok_mae} "
               f"FAR {r['far']:.2f}/{inc['far']:.2f} stated-rule-same={keep == keep_stated}")
    logged = "kept" if r["dec"] in ("kept", "released") else r["dec"]
    bs = (r["sim"] - 0.45 * r["m"][0] - 0.40 * r["m"][1]) / 0.15
    print(f"  {r['id']:13s} logged={r['dec']:9s} replay={mine:9s} match={mine == logged} implied Brier skill {bs:.3f} | {why}")
    if mine == "kept":
        inc = r

# ---------------------------------------------------------------------------------------------
hdr("J. Calibration: logged exam coverage vs published claims; what the LOO dev check can show")
ex_log = json.load(open(os.path.join(MODEL, "training", "logs", "exam.json"), encoding="utf-8"))
g = ex_log["results"]["gpsquake"]
print("  widen_mm weights/log:", list(P["widen_mm"]), ex_log["dev_calibration"]["widen_mm"], "| all >= 1:", bool(np.all(P["widen_mm"] >= 1)))
print("  EQ ENU pooled", g["coverage"]["eq_enu_pooled"], "| EQ horiz mag", g["coverage"]["eq_horiz_mag"],
      "| Noto", g["strata"]["noto_2024"]["cov_enu_pooled"], "| Kamchatka", g["strata"]["kamchatka_2025"]["cov_enu_pooled"],
      "| quiet", g["coverage"]["seas_enu_pooled"])
n = 21
k_rank = math.ceil((n + 1) * 0.6827)
k_loo = min(n - 1, math.ceil(n * 0.6827))
rng = np.random.default_rng(0)
loo_vals = set()
for _ in range(2000):
    zz = np.exp(rng.normal(0.5, 1.0, n))
    hits = sum(zz[j] <= max(1.0, float(np.sort(np.delete(zz, j))[k_loo - 1])) for j in range(n))
    if np.sort(zz)[k_loo - 1] > 1.0:  # widen floor inactive, as for all three shipped components
        loo_vals.add(hits)
print(f"  conformal rank {k_rank}/{n}; LOO uses rank {k_loo}/{n - 1}. LOO hit counts over 2000 random score sets"
      f" (floor inactive): {sorted(loo_vals)} -> always {k_loo}/{n} = {k_loo / n:.4f}")

# ---------------------------------------------------------------------------------------------
hdr("K. splits.json: station disjointness, calendar overlap, Kamchatka geography, counts")
sp = json.load(open(os.path.join(MODEL, "training", "splits.json"), encoding="utf-8"))
groups = {"train_noise": sp["noise_pool"]["train_stations"], "val_noise": sp["noise_pool"]["val_stations"]}
for part in ("dev", "exam"):
    for c, v in sp[part].items():
        groups[f"{part}_{c}"] = [x["station"] for x in v]
names = list(groups)
overl = [(a, b, sorted(set(groups[a]) & set(groups[b]))) for i, a in enumerate(names) for b in names[i + 1:] if set(groups[a]) & set(groups[b])]
print("  groups:", {k: len(v) for k, v in groups.items()}, "| station overlaps:", overl if overl else "none")
win = lambda x: (x["mjd0"] - 365, x["mjd0"] + 60)  # noqa: E731
print("  exam windows ([-365, +60] d) that share calendar days with a dev window, by (exam class, dev class):")
for c, v in sp["exam"].items():
    row = []
    for cd, vd in sp["dev"].items():
        dev_w = [win(x) for x in vd]
        n_ov = sum(any(a0 <= b1 and b0 <= a1 for (b0, b1) in dev_w) for (a0, a1) in map(win, v))
        row.append(f"dev {cd}: {n_ov}/{len(v)}")
    print(f"    exam {c:10s} | " + " | ".join(row))
print("  calendar years of window epochs: dev seasonal", sorted({x['event_date'][:4] for x in sp['dev']['seasonal']}),
      "| exam seasonal", sorted({x['event_date'][:4] for x in sp['exam']['seasonal']}))
kam = [x for x in sp["exam"]["earthquake"] if x["event"] == "kamchatka_2025"]


def dist_km(la1, lo1, la2, lo2):
    p1, p2 = math.radians(la1), math.radians(la2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


EPI = (52.47, 160.40)  # approximate 2025-07-29 Mw 8.8 epicentre
print("  Kamchatka exam stations (station, catalog site, km from epicentre, truth horiz mm):")
for x in kam:
    print(f"    {x['station']} {x.get('catalog_site', '?'):5s} {dist_km(x['lat'], x['lon'], *EPI):7.0f} km  {x['truth_horiz_mm']:8.1f}")
seas = sp["dev"]["seasonal"] + sp["exam"]["seasonal"]
print(f"  nearest dev/exam quiet station to the Kamchatka epicentre: {min(dist_km(x['lat'], x['lon'], *EPI) for x in seas):.0f} km;"
      f" to Noto (37.5N, 137.2E): {min(dist_km(x['lat'], x['lon'], 37.5, 137.2) for x in seas):.0f} km")
recs = [(g, c, x) for g in ("dev", "exam") for c, v in sp[g].items() for x in v]
pairs = set()
for i, (g1, c1, a) in enumerate(recs):
    for g2, c2, b in recs[i + 1:]:
        if a["station"] != b["station"] and dist_km(a["lat"], a["lon"], b["lat"], b["lon"]) < 0.1:
            pairs.add((f"{g1}/{c1}/{a['station']}", f"{g2}/{c2}/{b['station']}", round(dist_km(a["lat"], a["lon"], b["lat"], b["lon"]) * 1000, 1)))
print("  distinct station IDs closer than 100 m (co-located receivers), metres:", sorted(pairs))
co_dev = {"ALBH", "BCNS"}
co_exam = {"AL2H", "ALB4", "PGC5"}
print(f"  dev ETS windows on those sites: {sum(x['station'] in co_dev for x in sp['dev']['slow_slip'])}/25;"
      f" exam ETS windows on the same two sites: {sum(x['station'] in co_exam for x in sp['exam']['slow_slip'])}/70")
ets = sp["exam"]["slow_slip"]
cnt = {}
for x in ets:
    cnt[x["station"]] = cnt.get(x["station"], 0) + 1
print(f"  exam ETS: {len(ets)} windows, {len(cnt)} stations, max per station {max(cnt.values())} ({max(cnt, key=cnt.get)})")

# ---------------------------------------------------------------------------------------------
hdr("L. Simulator physics checks (training/physics_check.py functions, in memory)")
sys.path.insert(0, os.path.join(MODEL, "training"))
import physics_check as PC  # noqa: E402

o = PC.check_okada_table2()
print(f"  Okada Table 2 case 2 worst RELATIVE error {o['worst_rel_err']:.3e}; dip-90 continuity {o['dip90_worst_rel_err']:.3e}")
print(f"  point-source limit {PC.check_point_source_limit()['worst_rel_err']:.3e}; 2-D screw {PC.check_2d_screw_dislocation()['max_rel_err_ux']:.3e};"
      f" GeoClaw-formula uz {PC.check_geoclaw_uz()['worst_rel_err_uz_vs_geoclaw']:.3e}; PSD {PC.check_noise_psd()}")

# ---------------------------------------------------------------------------------------------
hdr("M. White-noise robustness (UI slider equivalent: sigma on E/N, 3x on Up), 20 draws each")
for st in ("J263", "JORD", "HSRE", "UKU1"):
    t, y, s = D[st]
    row = []
    for nz in (1.0, 2.0, 4.0):
        labs = [run(t, y + np.random.default_rng(1000 + k).normal(0, 1, y.shape) * np.array([nz, nz, 3 * nz]), s)["class_id"] for k in range(20)]
        row.append(f"{nz:.0f} mm: {np.bincount(labs, minlength=3).tolist()}")
    print(f"  {st:5s} [seasonal, earthquake, slow_slip] counts | " + " | ".join(row))
print("\nDone.")
