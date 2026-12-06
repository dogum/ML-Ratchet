"""Export QuakeNet v2's live instrument for the website: float16 weights (the graph network, and QuakeNet v1.2's station
network, which v2 reads every record with), the ak135 P travel-time table, the four real exam earthquakes from
examples/ (each record windowed and normalised by pipeline.py, as v1.2 reads it), and reference outputs for the browser
parity test. The browser runs v1.2 on every station, combines the readings classically (the anchor), builds the graph
and runs the graph network.

    python models/quakenet-v2/web/export_instrument.py      # writes site/public/instruments/quakenet-v2/

(models/quakenet-v2/web/export_web.py is the older script that built the self-contained lab page.)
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

import pipeline as PL  # noqa: E402
import quakenet2 as Q2  # noqa: E402
from quakenet2 import KM, QuakeNet2, angdiff, combine_v12, destination, features, gc_dist  # noqa: E402

from mlratchet.webexport import instrument_dir, roundtrip, write_json, write_pack  # noqa: E402

OUT = instrument_dir("quakenet-v2")


def station_outputs(net, W, ls, peak):
    """v1.2 on one window: its 8 raw outputs and the readings v2 takes from them (QuakeNet2.read_station without
    the pipeline, which ran in the exporter)"""
    st = net.station
    s = np.array([[(ls + 6) / 2, np.log10(max(peak, 1.0))]], np.float32)
    emb = net._embedding(W[None].astype(np.float32), s)
    j = st.meta["n_head"] - 1
    o = emb @ st.W[f"h{j}_w"].T + st.W[f"h{j}_b"]
    mu = o[0, :3] * st.sd + st.mu
    sg = np.exp(np.clip(o[0, 3:6], -6, 3)) * st.sd
    v = o[0, 6:8]
    R = dict(mw=mu[0], mw_sig=sg[0], dist=mu[1], dist_sig=sg[1], logz=mu[2], logz_sig=sg[2],
             baz=np.degrees(np.arctan2(v[0], v[1])) % 360, kappa=np.sqrt((v ** 2).sum()))
    return o[0], dict(R=R, ls=ls, peak=peak)


def locate(net, slat, slon, tpick, rd):
    """QuakeNet2.locate_read, keeping the anchor and the graph network's raw outputs for the parity test"""
    R = {k: np.array([r["R"][k] for r in rd], float) for k in rd[0]["R"]}
    ref = float(np.min(tpick))
    tp = np.asarray(tpick, float) - ref
    A = combine_v12(slat, slon, R, tp)
    m = net.meta
    xn, xe, t0A = features(slat, slon, R, tp, [r["ls"] for r in rd], [r["peak"] for r in rd], None, A, m["use_time"], m["use_cc"])
    o = net.gnn(xn, xe, None)
    n, e = o[0] * 100, o[1] * 100
    lat, lon = destination(A["lat"], A["lon"], np.degrees(np.arctan2(e, n)) % 360, np.hypot(n, e) / KM)
    return A, o, dict(lat=float(lat), lon=float(lon), logz=float(A["logz"] + o[2]), mw=float(A["mw"] + o[3]), t0=float(t0A + 10 * o[4])), ref


def main():
    net = QuakeNet2()
    assert not net.meta["use_emb"] and not net.meta["use_cc"], "this export assumes the released graph network (no embeddings, no cross-correlation)"
    G = {k: v for k, v in net.gnn.W.items()}
    S = {k: v for k, v in net.station.W.items()}
    net.gnn.W = roundtrip(G, "f16")          # the browser sees float16 weights; reference outputs use the same values
    net.station.W = roundtrip(S, "f16")
    Q2._P = Q2._P.astype(np.float32).astype(np.float64)   # the browser's travel-time table is float32
    write_pack(OUT / "weights", G, dtype="f16", meta={**net.meta, "chi2_68": Q2.CHI2_68, "v12_factor": Q2.V12_FACTOR})
    write_pack(OUT / "station", S, dtype="f16", meta=net.station.meta)
    write_pack(OUT / "tt", {"depths": Q2._DEP, "P": Q2._P}, dtype="f32", meta={"dist_step": 0.25, "note": "ak135 P travel times (s), bilinear in distance (deg) and depth (km)"})

    xs, ex, cases = {}, [], []
    for e, f in enumerate(sorted(glob.glob(os.path.join(MODEL, "examples", "*.npz")))):
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        ev, sts = m["event"], m["stations"]
        Ws, info = [], []
        for k, s in enumerate(sts):
            W, ls, p, peak = PL.read(z["zne"][k].astype(float), int(s["p_guess"]))
            W = W.astype(np.float16).astype(np.float32)        # stored as float16: the reference reads the same numbers
            Ws.append(W)
            info.append({"code": s["station"], "lat": s["lat"], "lon": s["lon"], "t_start": s["t_start"], "pick": int(p),
                         "ls": float(ls), "peak": float(peak), "dist": float(gc_dist(ev["lat"], ev["lon"], s["lat"], s["lon"]))})
        xs[f"x{e}"] = np.stack(Ws)
        ex.append({"id": ev["id"], "place": ev["place"], "time": ev["time"], "lat": ev["lat"], "lon": ev["lon"], "depth": ev["depth"],
                   "mw": ev["mw"], "magType": ev["magType"], "stations": info})
        slat = np.array([s["lat"] for s in info])
        slon = np.array([s["lon"] for s in info])
        tpick = np.array([s["t_start"] + s["pick"] for s in info])
        cut = [np.where(np.arange(PL.L) < 900, W, 0).astype(np.float32) for W in Ws]
        for variant, idx, rec, shift in (("all", range(10), Ws, 0.0), ("first2", range(2), Ws, 0.0), ("first5", range(5), Ws, 0.0),
                                         ("clock10", range(10), Ws, 10.0), ("cut900", range(3), cut, 0.0)):
            idx = list(idx)
            outs, rd = zip(*[station_outputs(net, rec[k], info[k]["ls"], info[k]["peak"]) for k in idx])
            tp = tpick[idx].copy()
            tp[0] += shift
            A, o, r, ref = locate(net, slat[idx], slon[idx], tp, list(rd))
            out = np.concatenate([np.ravel(outs), [A["lat"], A["lon"], A["mw"], A["logz"], A["t0"]], o,
                                  [r["lat"], r["lon"], r["logz"], r["mw"], r["t0"]]])
            cases.append({"example": e, "variant": variant, "stations": idx, "shift": shift, "outputs": out.astype(float).tolist()})
            if variant == "all":
                miss = gc_dist(ev["lat"], ev["lon"], r["lat"], r["lon"]) * KM
                print(f"  {ev['place']}: v2 miss {miss:.0f} km, depth {10 ** r['logz']:.0f} km, Mw {r['mw']:.2f}")
    write_pack(OUT / "examples", xs, dtype="f16", meta=ex)
    write_json(OUT / "reference.json", {"cases": cases, "tolerance": 2e-3})
    size = sum(os.path.getsize(OUT / f) for f in os.listdir(OUT))
    print(f"wrote {OUT}: {len(ex)} earthquakes, {len(cases)} parity cases, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
