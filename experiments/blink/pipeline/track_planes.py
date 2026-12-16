"""Orbital planes from one night: inclination and ascending node of every object with a parallax distance.

Usage (from experiments/blink): python -I pipeline/track_planes.py [--out results/planes.json]

The angular momentum per unit mass is h = r x v. One night gives r (direction and distance) and the velocity
across the line of sight; the radial velocity v_r adds v_r (r x u), where u is the line of sight from Roman.
Seen from Roman here, u lies within about 2 degrees of the Sun-to-object direction, so r x u is small and the
plane is pinned to a few degrees whatever v_r is. Samples: every distance with the fit's chi^2 within 9 of its
minimum (or within 1, for the 1-sigma figures) and v_r up to 98% of escape speed (onenight.states). Reported
per object: the inclination (ecliptic J2000) and node at the best fit with v_r = 0, and their ranges over the
samples. Objects flagged without a distance are left out.
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onenight as N                                     # noqa: E402

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/planes.json"); a = ap.parse_args()


def pole(X, V):
    """inclination and node (deg, ecliptic J2000) and the unit angular-momentum vector, per state row"""
    h = np.cross(X, V) @ N.ROT_EQ2EC.T; h /= np.linalg.norm(h, axis=-1, keepdims=True)
    inc = np.degrees(np.arccos(np.clip(h[:, 2], -1, 1))); node = np.degrees(np.arctan2(h[:, 0], -h[:, 1])) % 360
    return inc, node, h


inputs, objs, _ = N.load(select=lambda o: o.get("par_quality") == "ok" and o.get("r_par"), select_flagged=lambda c: True)
rows = []
for inp in sorted(inputs, key=lambda q: q["id"]):
    out = {}
    for tag, dchi in (("3sigma", 9.0), ("1sigma", 1.0)):
        S, _ = N.states(dict(inp, curve=[[D, c] for D, c in inp["curve"] if c is not None and c <= min(cc for _, cc in inp["curve"] if cc is not None) + dchi]))
        X = np.array([s[0] for s in S if s[3] == "bound"]); V = np.array([s[1] for s in S if s[3] == "bound"])
        inc, node, h = pole(X, V)
        out[tag] = dict(i_deg=[round(float(inc.min()), 2), round(float(inc.max()), 2)],
                        node_deg=[round(float(node.min()), 2), round(float(node.max()), 2)] if inc.max() > 2 else None,
                        poles=h.round(5).tolist() if tag == "3sigma" else None)
    S, _ = N.states(dict(inp, curve=[[inp["D"], 0.0]]), nvr=3)                    # v_r = -max, 0, +max: keep 0
    X0 = np.array([S[1][0]]); V0 = np.array([S[1][1]]); i0, n0, _ = pole(X0, V0)
    rows.append(dict(id=inp["id"], det=inp["det"], distance_au=inp["D"], i_best_deg=round(float(i0[0]), 2),
                     node_best_deg=round(float(n0[0]), 2), sigma1=out["1sigma"], sigma3=out["3sigma"]))
    s1 = out["1sigma"]["i_deg"]
    print(f"#{inp['id']:>3} {inp['det']} D {inp['D']:5.1f}  i {i0[0]:5.1f} (1s {s1[0]:.1f}-{s1[1]:.1f}, 3s {out['3sigma']['i_deg'][0]:.1f}-{out['3sigma']['i_deg'][1]:.1f})  node {n0[0]:6.1f}", flush=True)

ib = np.array([r["i_best_deg"] for r in rows]); w1 = np.array([r["sigma1"]["i_deg"][1] - r["sigma1"]["i_deg"][0] for r in rows])
summary = dict(n=len(rows), i_median=round(float(np.median(ib)), 2), i_quartiles=np.percentile(ib, [25, 75]).round(2).tolist(),
               n_below_5deg=int((ib < 5).sum()), n_above_10deg=int((ib > 10).sum()), width_1sigma_median=round(float(np.median(w1)), 2))
json.dump(dict(note=__doc__.split("\n\n")[1].replace("\n", " "), summary=summary, objects=rows), open(a.out, "w"))
print(json.dumps(summary))
