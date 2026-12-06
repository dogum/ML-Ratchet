"""Export TsunamiNet's live instrument for the website: float16 weights (context network and normalizing flow), the four
real exam tsunamis from examples/ (detided DART minute series, as pipeline.py produced them), the slice of the shipped
Green's-function bank each one needs (the int8 windows exactly as gf_compact.npz stores them), and reference outputs
for the browser parity test.

The browser does the rest itself: it picks the input DARTs, builds their windows and basis channels, solves the NNLS
anchor, runs the context network and the flow, and pushes the posterior through the Green's functions to forecast the
held-out DARTs.

    python models/tsunaminet/web/export_instrument.py      # writes site/public/instruments/tsunaminet/
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)
sys.path.insert(0, os.path.dirname(os.path.dirname(MODEL)))

import tsunaminet as T  # noqa: E402

from mlratchet.webexport import instrument_dir, roundtrip, write_json, write_pack  # noqa: E402

OUT = instrument_dir("tsunaminet")
SPAN = 25          # chain columns exported each side of the frame centre (100 km each): forecasts use those near the centroid
N_Z = 24           # posterior draws per parity case (fixed normal draws, so numpy and the browser push the same z)


def released(net):
    """the browser's float16 weights, as float32, in the network's own structure"""
    z = np.load(os.path.join(MODEL, "tsunaminet_weights.npz"), allow_pickle=False)
    W = {k: z[k] for k in z.files if k != "meta"}
    R = roundtrip(W, "f16")
    net.conv = [(R[f"c{i}w"], R[f"c{i}b"], s, p) for i, (s, p) in enumerate(net.meta["conv"])]
    net.st = [(R["st0w"], R["st0b"]), (R["st1w"], R["st1b"])]
    net.cx = [(R["ctx0w"], R["ctx0b"]), (R["ctx1w"], R["ctx1b"])]
    net.flow = [(R[f"f{i}m"], [(R[f"f{i}w{j}"], R[f"f{i}b{j}"]) for j in range(3)]) for i in range(net.meta["n_flow"])]
    return W


def limit(ev, k):
    """use only the first k input DARTs (by arrival), as the instrument's DART control does"""
    ev = dict(ev, X=ev["X"].copy(), S=ev["S"].copy(), M=ev["M"].copy(), inputs=ev["inputs"][:k], input_ta=ev["input_ta"][:k])
    ev["X"][k:] = 0
    ev["S"][k:] = 0
    ev["M"][k:] = False
    return ev


def main():
    net = T.TsunamiNet()
    gf = T.GreensFunctions()
    gf.cal = net.cal
    W = released(net)
    cal = net.cal
    meta = {"conv": net.meta["conv"], "n_flow": net.meta["n_flow"], "mu": net.meta["mu"], "sd": net.meta["sd"],
            "rung": net.meta["rung"], "widen": cal["widen"], "delay_frac": cal["delay_frac"], "amp_gain": cal["amp_gain"],
            "amp_model_sd": cal["amp_model_sd"], "params": int(sum(v.size for k, v in W.items() if not k.endswith("m"))),
            "const": {"NCOL": T.NCOL, "HALF": T.HALF, "WIN0": T.WIN0, "WIN1": T.WIN1, "K": T.K, "TA_MAX": T.TA_MAX,
                      "MIN_COV": T.MIN_COV, "MIN_SCALE": T.MIN_SCALE, "MU_RIG": T.MU_RIG, "UNIT_AREA": T.UNIT_AREA, "W0": gf.W0}}
    write_pack(OUT / "weights", W, dtype="f16", meta=meta)

    zfix = np.random.default_rng(0).standard_normal((N_Z, 4)).astype(np.float32)
    ts, ex, cases = {}, [], []
    for e, fn in enumerate(sorted(glob.glob(os.path.join(MODEL, "examples", "*.npz")))):
        z = np.load(fn, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        fr = gf.frame(m["lon"], m["lat"])
        cen = [u for u in (fr["units"][T.HALF], fr["units"][T.NCOL + T.HALF]) if u >= 0]
        ch = gf.chains[fr["chain"]]
        j0, j1 = max(0, fr["j"] - SPAN), min(len(ch), fr["j"] + SPAN + 1)
        cols = [{"s": ch[j]["s"], "a": ch[j]["a"], "b": ch[j]["b"]} for j in range(j0, j1)]
        col_units = [u for c in cols for u in (c["b"], c["a"])]
        frame_units = [int(u) for u in fr["units"] if u >= 0]
        tgt = {t["site"] for t in m["targets"]}
        sites, roles = [], []
        for s in m["sites"]:
            if s not in gf.sidx:
                continue
            ta = gf.arrival(s, cen)
            cand = ta is not None and ta <= T.TA_MAX
            if cand or s in tgt:
                sites.append(s)
                roles.append({"site": s, "ta": ta, "cand": bool(cand), "target": s in tgt,
                              "ll": [float(v) for v in gf.site_ll[gf.sidx[s]]]})
        recs = []
        for s in sites:
            need = set(frame_units) | (set(col_units) if s in tgt else set())
            recs += [(s, u) for u in sorted(need)]
        q = np.stack([gf.q[gf.sidx[s], u] for s, u in recs]).astype(np.int16) + 128
        ts[f"eta{e}"] = np.stack([z["eta"][m["sites"].index(s)] for s in sites])
        ts[f"mask{e}"] = np.stack([z["mask"][m["sites"].index(s)] for s in sites]).astype(np.uint8)
        ts[f"q{e}"] = q.astype(np.uint8)
        ts[f"sc{e}"] = np.array([gf.scale[gf.sidx[s], u] for s, u in recs], np.float32)
        ts[f"ar{e}"] = np.array([gf.arr[gf.sidx[s], u] for s, u in recs], np.int32)
        ex.append({"id": m["id"], "name": m["name"], "lon": m["lon"], "lat": m["lat"], "mw": m["mw"], "interface": m["interface"],
                   "ffm_s100": m.get("ffm_s100"), "frame": {"chain": fr["chain"], "j": fr["j"], "units": [int(u) for u in fr["units"]],
                   "s0": fr["s0"], "dist_km": fr["dist_km"]}, "cols": cols, "col0": j0, "sites": roles,
                   "recs": [[sites.index(s), int(u)] for s, u in recs], "targets": m["targets"]})

        # parity: the full event, observed only until the first input arrival + 45 min, one DART, and twice the amplitude
        full = {s: (z["eta"][i], z["mask"][i]) for i, s in enumerate(m["sites"])}
        ev0 = gf.event(m["lon"], m["lat"], full)
        first = min(ev0["input_ta"]) if ev0["input_ta"] else 0
        early = {s: (eta, np.where(np.arange(len(mk)) <= first + 45, mk, False)) for s, (eta, mk) in full.items()}
        amp2 = {s: ((eta * 2).astype(np.float32), mk) for s, (eta, mk) in full.items()}
        for variant, ev in (("raw", ev0), ("early", gf.event(m["lon"], m["lat"], early)), ("k1", limit(ev0, 1)),
                            ("amp2", gf.event(m["lon"], m["lat"], amp2))):
            if not ev["M"].any():
                continue
            c = net.context(ev["X"], ev["S"], ev["M"])[0]
            f = T.nnls_features(ev["X"], ev["M"])
            P = net.sample(ev["X"], ev["S"], ev["M"], z=zfix)
            amps = []
            if m["targets"]:
                t = m["targets"][0]
                mk = z["mask"][m["sites"].index(t["site"])][t["a"]:t["b"] + 1]
                ta = gf.arrival(t["site"], cen) or 0
                for th in P:
                    u, s = gf.theta_slip(ev["frame"], th)
                    assert set(int(x) for x in u) <= set(col_units), "a parity draw reaches beyond the exported columns"
                    w = gf.wave(t["site"], u, s, ta * cal["delay_frac"])[t["a"]:t["b"] + 1]
                    amps.append(float(np.log10(max(cal["amp_gain"] * np.abs(w[mk]).max(), 1e-6))))
            cases.append({"example": e, "variant": variant, "first": int(first), "inputs": ev["inputs"], "z": zfix.ravel().tolist(),
                          "outputs": np.concatenate([f, c, P.ravel(), amps]).astype(float).tolist()})
        print(f"  {m['name']}: {len(sites)} DARTs, {len(recs)} Green's functions, inputs {ev0['inputs']}")
    write_pack(OUT / "examples", ts, dtype="f32", keep={k: ("u8" if k[:1] in "qm" else "i32" if k[:2] == "ar" else "f32") for k in ts}, meta=ex)
    write_json(OUT / "reference.json", {"cases": cases, "tolerance": 2e-3})
    size = sum(os.path.getsize(OUT / f) for f in os.listdir(OUT))
    print(f"wrote {OUT}: {len(ex)} events, {len(cases)} parity cases, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
