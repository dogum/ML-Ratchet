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
import argparse, csv, gzip, json, os, sys

import numpy as np
from astropy.time import Time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/neptune_2027.json"); a = ap.parse_args()
import onenight as N                                     # noqa: E402
from onenight import (AU, A_NEP, A_TRO, T_REF, unit, radec, sep_deg, roman_proxy, elements, propagate, d_range,  # noqa: E402
                      states)

# ---- inputs ------------------------------------------------------------------------------------------------------
inputs, objs, OB = N.load()
field = json.load(open(f"{root}/pages/field/field.json"))
o_mjd, o_pos = OB["mjd"], OB["pos"]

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
