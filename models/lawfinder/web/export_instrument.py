"""Export LawFinder's live instrument for the website: the six released laws (expression trees and constants), their
textbook rivals with the dev-fitted constants, the five real exam rows per law from examples/, and reference outputs
for the browser parity test. There is no network: the browser evaluates the same expression trees as lawfinder.py.

    python models/lawfinder/web/export_instrument.py      # writes site/public/instruments/lawfinder/
"""
import csv
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)
sys.path.insert(0, os.path.dirname(os.path.dirname(MODEL)))

from lawfinder import LawFinder  # noqa: E402

from mlratchet.webexport import instrument_dir, write_json, write_pack  # noqa: E402

OUT = instrument_dir("lawfinder")
# x-axis and log-scale inputs as the lab page draws them (training/webdata.py: XDEF, XLOG); y range from build_page.py
XDEF = {"water": "phi", "fire": "P", "grid_inertia": "D", "grid_nadir": "L", "bldg": "H", "road": "v"}
XLOG = {"fire": ["P", "R0"]}
YRANGE = {"water": [0, 1.3], "fire": [-2.3, 3.0], "grid_inertia": [0, 480], "grid_nadir": [0, 1.0], "bldg": [0, 450], "road": [0, 6]}
# The fire rival needs Rothermel's head rate of spread for the fuel group at that wind and moisture: the lab page's
# table (training/fire_ros.json, 0.5 m/s x 1 % steps, bilinear). The exam used the exact rate, so the rival here
# differs from the exam's by up to 0.02 in log10 on these rows.
ROS = json.load(open(os.path.join(MODEL, "training", "fire_ros.json")))
READINGS = json.load(open(os.path.join(MODEL, "training", "readings.json")))


def ros(r0, w, m):
    g = min(ROS["groups"], key=lambda g: abs(ROS["r0"][g] - r0))   # the fuel group whose standard-day speed is R0

    def fi(arr, v):
        k = max(0, min(len(arr) - 2, int(np.floor((v - arr[0]) / (arr[1] - arr[0])))))
        return k, max(0.0, min(1.0, (v - arr[k]) / (arr[1] - arr[0])))
    (i, a), (j, b), T = fi(ROS["W"], w), fi(ROS["M"], m), ROS["ros"][g]
    return (1 - a) * ((1 - b) * T[i][j] + b * T[i][j + 1]) + a * ((1 - b) * T[i + 1][j] + b * T[i + 1][j + 1])


def textbook(law, kw):
    t = law.d["textbook"]
    if t["form"] == "rothermel_x_perimeter":
        return float(np.log10(t["const"] * ros(kw["R0"], kw["W"], kw["M"]) * kw["P"] * 1.44 + 0.0081))
    return float(law.textbook(**kw))


def nudge(law, kw):
    """the perturbed parity variant: every continuous input 10 % of the way to the top of its declared range"""
    out = dict(kw)
    for v in law.vars:
        info = law.d["var_info"][v]
        if v in ("h", "e", "R0"):
            continue
        lo, hi = info["range"]
        out[v] = kw[v] + 0.1 * (hi - kw[v])
    return out


def main():
    lf = LawFinder()
    laws, ex, cases = [], [], []
    for li, name in enumerate(lf.names()):
        law = lf[name]
        d = law.d
        rows = list(csv.DictReader(open(os.path.join(MODEL, "examples", f"{name}.csv"))))
        laws.append({
            "id": name, "title": d["title"], "platform": d["platform"], "vars": law.vars, "var_info": d["var_info"],
            "target": d["target"], "rung": d["rung"], "text": d["text"], "tree": d["tree"], "consts": d["consts"],
            "sigma": d["sigma"], "sigma_sim": d["sigma_sim"], "textbook": d["textbook"], "xdef": XDEF[name],
            "xlog": XLOG.get(name, []), "yrange": YRANGE[name], "reading": READINGS.get(name, ""),
        })
        for r in rows:
            kw = {v: float(r[v]) for v in law.vars}
            k = len(ex)
            ex.append({"law": li, "id": r["id"], "x": kw, "truth": float(r["truth"]), "textbook_exam": float(r["textbook"])})
            for variant, x in (("raw", kw), ("nudge", nudge(law, kw))):
                with warnings.catch_warnings():   # one real grid row lost 0.13 GW, below the 0.15 GW the law was fitted from
                    warnings.simplefilter("ignore")
                    mu, _ = law.predict(**x)
                cases.append({"example": k, "variant": variant, "outputs": [float(mu), textbook(law, x)]})
    write_pack(OUT / "weights", {}, meta={"version": lf.data["version"], "released": lf.data["released"], "laws": laws,
                                          "ros": ROS})
    write_pack(OUT / "examples", {}, meta=ex)
    assert all(np.isfinite(o) for c in cases for o in c["outputs"])
    write_json(OUT / "reference.json", {"cases": cases, "tolerance": 1e-9})
    print(f"wrote {OUT}: {len(laws)} laws, {len(ex)} real exam rows, {len(cases)} parity cases")


if __name__ == "__main__":
    main()
