"""Where the near-Neptune objects will be in 2027, if they are Neptune Trojans and if they are not.

Usage (from experiments/blink): python -I pipeline/neptune_2027.py [--out results/neptune_2027.json]

One night measures position, distance (parallax) and the two velocity components across the line of sight. It does
not measure the radial velocity. Each object's state at the reference epoch (2026-09-30 17:24:54 UTC):
  position  = Roman's heliocentric position + D * (unit vector to the object), D across the parallax interval;
  velocity  = the fitted cross-line-of-sight heliocentric velocity, rescaled with D (the measured angular rate is
              fixed; the observer's own velocity is added back), plus an unknown radial velocity v_r.
From the velocity across the line of sight alone the orbit's semi-major axis has a floor:
  a >= a_min = 1 / (2/r - v_t^2 / GM).
A Neptune Trojan shares Neptune's orbit, a = 30.07 AU (librating by a few tenths of an AU; 29.7-30.4 is allowed
here). The distances tried are those where the parallax fit's chi^2 is within 9 of its minimum (about 3 sigma;
the fit's bound-orbit cut applies). If a_min exceeds 30.4 AU at every one of them, one night rules the Trojan orbit
out; if only inside the 1-sigma interval (chi^2 within 1), it is disfavoured.
Where it is allowed, vis-viva fixes |v_r| and leaves two orbits (v_r of either sign).
The alternatives are every bound orbit: v_r from -v_r,max to +v_r,max (98% of escape speed), on 21 steps. The 2027
predictions are two-body Kepler orbits around the Sun (planets ignored: over a year Neptune's pull moves a body
near L5 by well under the spread here). Observer in 2027: Earth plus 0.01 AU away from the Sun, standing in for
Roman near L2 (its halo orbit adds up to about 1' of parallax at 30 AU). Light time is ignored throughout, as in
the fits themselves, so it cancels to first order.
Also checks the public bucket manifest for science exposures after this night (darks excluded) whose pointing
came within 0.6 deg of any allowed position, so existing data can be fetched before asking for new time.
"""
import argparse, csv, glob, gzip, json, math, os

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/neptune_2027.json"); a = ap.parse_args()
AU, GM, RAD = 1.495978707e8, 1.32712440018e11, 206264.806
A_NEP, A_TRO = 30.07, (29.7, 30.4)
EPS = math.radians(23.4392911); T_REF = Time("2026-09-30T17:24:54.276", scale="utc")
ROT_EQ2EC = np.array([[1, 0, 0], [0, math.cos(EPS), math.sin(EPS)], [0, -math.sin(EPS), math.cos(EPS)]])


def unit(ra, dec):
    ra, dec = math.radians(ra), math.radians(dec); return np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])


def basis(ra, dec):
    """as astrometry.Cut.basis: line of sight, east, north"""
    u = unit(ra, dec); e1 = np.array([-math.sin(math.radians(ra)), math.cos(math.radians(ra)), 0.0]); return u, e1, np.cross(u, e1)


def radec(v):
    v = np.asarray(v); r = np.linalg.norm(v, axis=-1)
    return np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360, np.degrees(np.arcsin(v[..., 2] / r))


def sep_deg(ra1, de1, ra2, de2):
    r1, d1, r2, d2 = map(np.radians, (ra1, de1, ra2, de2))
    return np.degrees(np.arccos(np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2), -1, 1)))


def helio_earth(t):
    """heliocentric ICRS position of Earth (km) at astropy Time(s)"""
    return (get_body_barycentric("earth", t).xyz - get_body_barycentric("sun", t).xyz).to_value("km").T


def roman_proxy(t):
    E = np.atleast_2d(helio_earth(t)); return E * (1 + 0.01 * AU / np.linalg.norm(E, axis=-1, keepdims=True))


def elements(X, V):
    """a (AU), e, i (deg, ecliptic) and the Kepler pieces, for arrays of heliocentric states (km, km/s)"""
    r = np.linalg.norm(X, axis=-1); v2 = (V ** 2).sum(-1); aa = 1 / (2 / r - v2 / GM)
    h = np.cross(X, V); ev = np.cross(V, h) / GM - X / r[:, None]; e = np.linalg.norm(ev, axis=-1)
    hec = h @ ROT_EQ2EC.T; inc = np.degrees(np.arccos(np.clip(hec[:, 2] / np.linalg.norm(hec, axis=-1), -1, 1)))
    return aa / AU, e, inc


def propagate(X, V, dt):
    """two-body Kepler, bound orbits only: states after dt seconds (vectorised over orbits)"""
    r0 = np.linalg.norm(X, axis=-1); v2 = (V ** 2).sum(-1); aa = 1 / (2 / r0 - v2 / GM)
    if (aa <= 0).any():
        raise ValueError("unbound orbit")
    n = np.sqrt(GM / aa ** 3); rv = (X * V).sum(-1)
    ecosE0 = 1 - r0 / aa; esinE0 = rv / np.sqrt(GM * aa); e = np.hypot(ecosE0, esinE0); E0 = np.arctan2(esinE0, ecosE0)
    M = E0 - esinE0 + n * dt; k = np.floor((M + np.pi) / (2 * np.pi)); Mw = M - 2 * np.pi * k      # M wrapped to [-pi, pi)
    lo, hi = np.full_like(Mw, -np.pi), np.full_like(Mw, np.pi); E = np.where(e < 0.8, Mw, np.sign(Mw) * np.pi * 0.9)
    for _ in range(100):                                  # Newton kept inside a shrinking bracket (bisection when it leaves)
        f_ = E - e * np.sin(E) - Mw; lo = np.where(f_ < 0, E, lo); hi = np.where(f_ > 0, E, hi)
        En = E - f_ / (1 - e * np.cos(E)); E = np.where((En > lo) & (En < hi), En, 0.5 * (lo + hi))
    E = E + 2 * np.pi * k; dE = E - E0
    f = 1 - aa / r0 * (1 - np.cos(dE)); g = dt - (dE - np.sin(dE)) / n
    return f[:, None] * X + g[:, None] * V


# ---- inputs ------------------------------------------------------------------------------------------------------
field = json.load(open(f"{root}/pages/field/field.json")); objs = {o["id"]: o for o in field["objects"]}
pick = [o for o in field["objects"] if o.get("near_neptune")]
flag = {o["run2_id"]: o for o in json.load(open(f"{root}/results/run2/flagged/summary.json"))["objects"]}
obsf = json.load(open(f"{root}/results/observer.json"))["frames"]
o_mjd = np.array([f["mjd_utc"] for f in obsf]); o_pos = np.array([f["helio_au"] for f in obsf]) * AU; o_vel = np.array([f["helio_au_day"] for f in obsf]) * AU / 86400
O0 = np.array([np.interp(T_REF.mjd, o_mjd, o_pos[:, k]) for k in range(3)]); Od = np.array([np.interp(T_REF.mjd, o_mjd, o_vel[:, k]) for k in range(3)])
ast = {}
for f in glob.glob(f"{root}/results/run1/astrometry.json") + glob.glob(f"{root}/results/run2/wfi*/astrometry.json"):
    det = "wfi07" if "/run1/" in f else f.split("/")[-2]
    for r in json.load(open(f)):
        if r.get("label") == "real":
            ast[(det, round(r["x"]), round(r["y"]))] = r

inputs = []
for o in pick:
    r = ast[(o["det"], round(o["x"]), round(o["y"]))]
    inputs.append(dict(id=o["id"], det=o["det"], radec=o["sky"][0], D=r["distance_au"], lo=r["distance_lo"], hi=r["distance_hi"], th=r["theta"],
                       curve=r["chi2_curve"], src="parallax fit"))
for rid, q in flag.items():                       # objects that gained a distance on 2026-12-14 (only #75 so far)
    if q["verdict"] != "distance":
        continue
    c = json.load(open(glob.glob(f"{root}/results/run2/flagged/{q['det']}_curve_main_{q['x']}_{q['y']}.json")[0]))
    if not (26 <= c["r_helio_au"] <= 35 and c["r_hi"] <= 42):               # the field page's near-Neptune rule
        continue
    u, e1, e2 = basis(*c["basis_radec"]); uu = u + c["theta"][0] / RAD * e1 + c["theta"][1] / RAD * e2
    inputs.append(dict(id=rid, det=q["det"], radec=list(radec(uu / np.linalg.norm(uu))), radec_catalogue=objs[rid]["sky"][0],
                       D=c["distance_au"], lo=c["distance_lo"], hi=c["distance_hi"], th=c["theta"], curve=c["chi2_curve"],
                       src="curved-track fit, 2026-12-14"))


def d_range(curve, dchi):
    """distances (AU) on the fit's grid with chi^2 within dchi of the minimum"""
    g = [(D, c) for D, c in curve if c is not None and np.isfinite(c)]; m = min(c for _, c in g)
    return [D for D, c in g if c <= m + dchi]


def states(inp, nvr=21):
    """sampled heliocentric states at T_REF: (X, V, D, kind) with kind 'trojan+', 'trojan-' or 'bound'"""
    u, e1, e2 = basis(*inp["radec"]); vt_best = inp["th"][2] * e1 + inp["th"][3] * e2
    w = (vt_best - (Od @ e1) * e1 - (Od @ e2) * e2) / inp["D"]           # km/s per AU of distance: the angular rate
    out = []; floor = []
    for D in d_range(inp["curve"], 9.0):
        X = O0 + D * AU * u; vt = w * D + (Od @ e1) * e1 + (Od @ e2) * e2; r = np.linalg.norm(X); vt2 = float(vt @ vt)
        amin = 1 / (2 / r - vt2 / GM) / AU if 2 / r > vt2 / GM else float("inf"); floor.append((float(D), float(r / AU), amin))
        vesc2 = 2 * GM / r
        if vesc2 <= vt2:
            continue
        for vr in np.linspace(-1, 1, nvr) * math.sqrt(max(0.0, 0.98 ** 2 * vesc2 - vt2)):
            out.append((X, vt + vr * u, D, "bound"))
        for aT in A_TRO:
            v2 = GM * (2 / r - 1 / (aT * AU))
            if v2 > vt2:
                for s in (1, -1):
                    out.append((X, vt + s * math.sqrt(v2 - vt2) * u, D, "trojan+" if s > 0 else "trojan-"))
    return out, floor


# ---- Roman's 2027 windows: Sun angle 54-126 deg at the field centre --------------------------------------------
days = Time("2027-01-01") + np.arange(365); fc = unit(*field["center"]) if isinstance(field.get("center"), list) else unit(303.12, -19.93)
R = roman_proxy(days); los = fc[None]; sun = -R / np.linalg.norm(R, axis=-1, keepdims=True)
ang = np.degrees(np.arccos(np.clip((sun * los).sum(-1), -1, 1))); ok = (ang >= 54) & (ang <= 126)
windows = []
for k in range(365):
    if ok[k] and (k == 0 or not ok[k - 1]):
        s = k
    if ok[k] and (k == 364 or not ok[k + 1]):
        windows.append((days[s].iso[:10], days[k].iso[:10], days[(s + k) // 2].iso[:10]))
dates = [Time(w[2] + "T00:00:00") for w in windows]

# ---- per object: Trojan test, 2027 positions, earlier bucket coverage ------------------------------------------
END = "2026-10-01T07:30"                           # after program 1083's last frame of the night (07:11 UTC)
exp = [r for r in csv.DictReader(gzip.open(f"{root}/bucket/manifests/exposures.csv.gz", "rt")) if r["start"] > END and r["filter"] != "DARK"]
exp = [r for r in exp if sep_deg(float(r["ra"]), float(r["dec"]), 303.12, -19.93) < 25]
tex = Time([r["start"] for r in exp], format="isot", scale="utc") if exp else None
rows = []
for inp in sorted(inputs, key=lambda q: q["id"]):
    S, floor = states(inp); X = np.array([s_[0] for s_ in S]); V = np.array([s_[1] for s_ in S]); kind = np.array([s_[3] for s_ in S])
    aa, ee, ii = elements(X, V); tro = np.char.startswith(kind, "trojan")
    # check: back to the F158 epoch (10.7 h) reproduces the measured track for every sample
    o = objs[inp["id"]]; t158 = T_REF.mjd + o["taus"][2] / 24; O158 = np.array([np.interp(t158, o_mjd, o_pos[:, k]) for k in range(3)])
    ra158, de158 = radec(propagate(X, V, o["taus"][2] * 3600) - O158); chk = float(np.max(sep_deg(ra158, de158, *o["sky"][2])) * 3600)
    row = dict(id=inp["id"], det=inp["det"], source=inp["src"], distance_au=[inp["lo"], inp["D"], inp["hi"]],
               distance_3sigma_au=[round(floor[0][0], 2), round(floor[-1][0], 2)],
               a_min_au=[[round(f_[0], 2), round(f_[1], 2), round(f_[2], 2)] for f_ in floor],
               check_f158_max_arcsec=round(chk, 2))
    in1 = set(d_range(inp["curve"], 1.0)); ok1 = any(f_[2] <= A_TRO[1] for f_ in floor if f_[0] in in1); ok9 = any(f_[2] <= A_TRO[1] for f_ in floor)
    row["trojan"] = "allowed" if ok1 else ("disfavoured" if ok9 else "ruled out")
    if tro.any():
        row["trojan_orbits"] = dict(e=[round(float(ee[tro].min()), 3), round(float(ee[tro].max()), 3)],
                                    i_deg=[round(float(ii[tro].min()), 1), round(float(ii[tro].max()), 1)])
    bnd = kind == "bound"; row["bound_a_au"] = [round(float(aa[bnd].min()), 1), round(float(aa[bnd].max()), 1)]
    preds = []
    for w, t in zip(windows, dates):
        P = propagate(X, V, (t - T_REF).to_value("s")) - roman_proxy(t)[0]; ra, de = radec(P)
        c_ra, c_de = float(np.median(ra[bnd])), float(np.median(de[bnd]))
        p = dict(window=w[:2], date=w[2], bound_centre=[round(c_ra, 4), round(c_de, 4)],
                 bound_radius_deg=round(float(sep_deg(ra[bnd], de[bnd], c_ra, c_de).max()), 3))
        if tro.any():
            t_ra, t_de = float(np.median(ra[tro])), float(np.median(de[tro]))
            p.update(trojan_centre=[round(t_ra, 4), round(t_de, 4)], trojan_radius_deg=round(float(sep_deg(ra[tro], de[tro], t_ra, t_de).max()), 3))
        preds.append(p)
    row["predictions_2027"] = preds
    hits = []
    if exp:
        for k in np.argsort(tex.mjd):
            dt = (tex[k] - T_REF).to_value("s"); Ok = np.array([float(exp[k][c]) for c in ("eph_x", "eph_y", "eph_z")])
            Ok = Ok if np.linalg.norm(Ok) > 0.5 * AU else roman_proxy(tex[k])[0]
            ra, de = radec(propagate(X, V, dt) - Ok); d = sep_deg(ra, de, float(exp[k]["ra"]), float(exp[k]["dec"]))
            if d.min() < 0.6:
                hits.append(dict(file=exp[k]["file"], start=exp[k]["start"], filter=exp[k]["filter"], program=exp[k]["program"],
                                 sep_deg=[round(float(d.min()), 3), round(float(d.max()), 3)]))
    row["later_exposures_within_0p6deg"] = hits
    rows.append(row)
    am = [f_[2] for f_ in floor]
    print(f"#{row['id']:>3} {row['det']} D(3s) {floor[0][0]:.1f}-{floor[-1][0]:.1f} AU  a_min {min(am):.1f}-{max(am):.1f} AU"
          f"  Trojan {row['trojan']}  check {chk:.2f}\"  later exposures {len(hits)}", flush=True)

json.dump(dict(note=__doc__.split("\n\n")[1].replace("\n", " "), reference_utc=T_REF.isot, neptune_a_au=A_NEP, trojan_a_au=A_TRO,
               roman_windows_2027=[dict(start=w[0], end=w[1], mid=w[2]) for w in windows], manifest_until="2026-12-08", objects=rows),
          open(a.out, "w"), indent=1)
print("2027 windows:", windows)
