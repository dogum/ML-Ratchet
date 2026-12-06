"""Export AirfoilNet's live instrument for the website: float16 weights (three MLP members), the four real exam
airfoils from examples/ as the network reads them (the 18-parameter CST fit to their coordinates runs here, in Python;
the browser re-evaluates the CST and builds the network features itself), their UIUC tunnel polars, and reference
outputs for the browser parity test.

    python models/airfoilnet/web/export_instrument.py      # writes site/public/instruments/airfoilnet/
"""
import glob
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)
sys.path.insert(0, os.path.dirname(os.path.dirname(MODEL)))

import airfoilnet as AF  # noqa: E402

from mlratchet.webexport import instrument_dir, roundtrip, write_json, write_pack  # noqa: E402

OUT = instrument_dir("airfoilnet")
# The UIUC coordinates and tunnel polars are GPL v2 data (examples/LICENSE-GPL-DATA.txt); the notice travels with them.
LICENCE = """# Data licence: GNU GPL v2 (UIUC Low-Speed Airfoil Tests)

`examples.json` and `examples.bin` (AirfoilNet's live instrument) hold the coordinates and wind-tunnel polars of four
exam airfoils from the UIUC Low-Speed Airfoil Tests (Selig et al., Summary of Low-Speed Airfoil Data, vols 1 and 3,
https://m-selig.ae.illinois.edu/uiuc_lsat.html), distributed under the GNU General Public License version 2
(LICENSE-GPL-DATA.txt, as stated in the data volumes). Changes: coordinates normalised (leading edge at 0, chord 1)
and fitted with an 18-parameter CST shape; polars as published. This licence covers these data files only; the code in
this repository is MIT and the network weights (`weights.*`) are not UIUC data.
"""
ALPHAS = [-6.0, -2.0, 0.0, 4.0, 8.0, 12.0, 16.0, 20.0]     # parity angles (deg)


def reshape(p, thick=1.0, camber=1.0):
    """Scale the CST shape's thickness and camber (the instrument's two shape controls; ui.ts does the same).
    Upper and lower weights split into camber (mean) and half-thickness; the leading-edge term adds to both surfaces
    (camber), the trailing-edge gap is thickness."""
    p = np.asarray(p, float)
    n = AF.N_W
    pc, pt = (p[:n] + p[n:2 * n]) / 2, (p[:n] - p[n:2 * n]) / 2
    return np.r_[camber * pc + thick * pt, camber * pc - thick * pt, camber * p[2 * n], thick * p[2 * n + 1]]


def main():
    net = AF.AirfoilNet()
    W = {}
    for m in range(net.meta["n_members"]):
        for k, v in net.members[m].items():
            W[f"m{m}/{k}"] = v
    rt = roundtrip(W, "f16")      # the browser sees float16 weights; reference outputs use the same values
    for m in range(net.meta["n_members"]):
        net.members[m] = {k: rt[f"m{m}/{k}"].astype(np.float64) for k in net.members[m]}
    meta = {k: net.meta[k] for k in ("arch", "anchor", "n_members", "widen", "cfg")}
    meta["out_scale"] = AF.OUT_SCALE.tolist()
    meta["params"] = int(sum(v.size for v in W.values()))
    write_pack(OUT / "weights", W, dtype="f16", meta=meta)

    xs, ex, cases = {}, [], []
    for i, f in enumerate(sorted(glob.glob(os.path.join(MODEL, "examples", "*.json")))):
        e = json.load(open(f))
        Y = AF.normalize(np.array(e["coords"], float))
        p, rms = AF.cst_fit(Y)
        xs[f"xy{i}"] = Y.astype(np.float32)
        lift = [[None if v is None else float(v) for v in r] for r in e["lift"]["alpha_cl_cm"]]
        drag = [[float(v) for v in r] for r in e["drag"]["alpha_cl_cd"]]
        ex.append({"airfoil": e["airfoil"], "family": e["family"], "stratum": e["stratum"], "Re": e["Re"],
                   "p": p.tolist(), "cst_rms": rms, "lift": lift, "drag": drag, "source": e["source"],
                   "coords_source": e["coords_source"]})
        for variant, q, Re in (("raw", p, e["Re"]), ("re3x", p, min(3 * e["Re"], 6e5)),
                               ("thick120", reshape(p, thick=1.2), e["Re"]), ("camber0", reshape(p, camber=0.0), e["Re"])):
            A = np.array(ALPHAS)
            F = np.repeat(AF.features(q, Re)[None, :], len(A), 0)
            mu, sd = net._forward(F, A, net.anchors(q, A))
            cases.append({"example": i, "variant": variant, "Re": Re, "alphas": ALPHAS,
                          "outputs": np.concatenate([mu.ravel(), sd.ravel()]).tolist()})
    write_pack(OUT / "examples", xs, dtype="f32", meta=ex)
    (OUT / "LICENSE-DATA.md").write_text(LICENCE, encoding="utf-8", newline="\n")
    shutil.copyfile(os.path.join(MODEL, "examples", "LICENSE-GPL-DATA.txt"), OUT / "LICENSE-GPL-DATA.txt")
    write_json(OUT / "reference.json", {"cases": cases, "tolerance": 2e-3})
    print(f"wrote {OUT}: {len(ex)} airfoils, {meta['params']:,} weights, {os.path.getsize(OUT / 'weights.bin') / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
