"""One-night orbit states for Blink's objects: shared by neptune_2027.py and known_orbits.py.

The one-night parallax fit (astrometry.py, or curve_scan.py for objects measured on curved tracks) gives each
object's distance profile and its heliocentric velocity across the line of sight at the reference epoch. Here those
become sampled heliocentric states: every distance where the fit's chi^2 is within a chosen margin of its minimum,
the cross-line-of-sight velocity rescaled with distance (the measured angular rate stays fixed; Roman's own velocity
is added back), and the unknown radial velocity on a grid up to 98% of escape speed. Neptune-Trojan orbits are added
where vis-viva allows them. Two-body helpers and the elements of sampled states live here too.
"""
import glob, json, math, os

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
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


def load(select=lambda o: o.get("near_neptune"), select_flagged=lambda c: 26 <= c["r_helio_au"] <= 35 and c["r_hi"] <= 42):
    """objects from the field page chosen by select, plus flagged objects that gained a distance and pass
    select_flagged; also Roman's state at the reference epoch. Returns (inputs, objs, observer dict)."""
    global O0, Od
    field = json.load(open(f"{root}/pages/field/field.json")); objs = {o["id"]: o for o in field["objects"]}
    pick = [o for o in field["objects"] if select(o)]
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
        if not select_flagged(c):
            continue
        u, e1, e2 = basis(*c["basis_radec"]); uu = u + c["theta"][0] / RAD * e1 + c["theta"][1] / RAD * e2
        inputs.append(dict(id=rid, det=q["det"], radec=list(radec(uu / np.linalg.norm(uu))), radec_catalogue=objs[rid]["sky"][0],
                           D=c["distance_au"], lo=c["distance_lo"], hi=c["distance_hi"], th=c["theta"], curve=c["chi2_curve"],
                           src="curved-track fit, 2026-12-14"))
    return inputs, objs, dict(mjd=o_mjd, pos=o_pos, vel=o_vel)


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


