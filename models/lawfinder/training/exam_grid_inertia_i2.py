"""Re-take of the grid inertia law's REAL exam after the i2 rung (GridSim physics 1.3), 16 Dec 2026. Run ONCE.

exam_grid.py ran both grid laws once (released i1-c7, nadir g1-c12) and stops if its output exists; the nadir law has
not changed. This scores the inertia ladder as re-taken with bank i2 on the same 410 GB exam events and the same rows:
the released law (i2-c6), the law released before it (i1-c7), GridSim's own knee law, k x demand fitted on the 4 dev
events, GridPulse v1.0 (E_60 rebuilt from the released weights by gridpulse_e60.py) and the dev median. The i1-c7,
k x demand, GridPulse and dumb rows must reproduce results/exam_grid.json; the check is recorded, not used to choose.
Chooses nothing.

usage: python3 exam_grid_inertia_i2.py [--dry-dev]   -> results/exam_grid_inertia_i2.json (+ _points.parquet)
"""
import os, sys, json, time
import numpy as np, pandas as pd
import lawratchet as lr
import law_grid_inertia as LI
from grid_real import events
from exam_grid import mets
from _paths import SRC

ROOT = lr.ROOT
OUT = f"{ROOT}/results/exam_grid_inertia_i2.json"
PREV = "i1-c7"


def main(dry=False):
    out = OUT.replace("exam_", "dryrun_") if dry else OUT
    if os.path.exists(OUT) and not dry:
        sys.exit(f"{OUT} exists: the exam runs once.")
    dry or open(f"{ROOT}/logs/exam_grid_inertia_i2.started", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    RI = json.load(open(f"{ROOT}/results/grid_inertia_ratchet.json"))
    rel = next(r for r in RI["rungs"] if r["id"] == RI["released"])
    prev = next(r for r in RI["rungs"] if r["id"] == PREV)
    kn = lr.knee(RI)
    devi = LI.load_dev()
    k_dem = float(np.median(devi.inertia_GVAs / (devi.demand_MW / 1e3)))
    ex = events("dev" if dry else "exam")
    if not dry:
        gp = pd.read_parquet(f"{ROOT}/results/gridpulse_exam_E60.parquet").set_index("event_id")
        ex = ex.join(gp, on="event_id")
    else:
        ex["E_60"] = np.nan
    ei = ex[np.isfinite(ex.inertia_GVAs) & np.isfinite(ex.demand_MW)].reset_index(drop=True)
    X = LI.X_of(ei); y = ei.inertia_GVAs.values
    P = {"law": lr.law_eval(rel, X), "previous": lr.law_eval(prev, X), "sim_law": lr.law_eval(kn, X),
         "k_x_demand": k_dem * ei.demand_MW.values / 1e3, "gridpulse": ei.E_60.values,
         "dumb": np.full(len(y), float(np.median(devi.inertia_GVAs)))}
    names = {"law": f"LawFinder law ({rel['id']})", "previous": f"LawFinder law released before ({PREV})",
             "sim_law": f"GridSim's law ({kn['id']})", "k_x_demand": f"{k_dem:.2f} s x demand (dev fit)",
             "gridpulse": "GridPulse v1.0 (network: 60 s trace + demand)", "dumb": "Dev median inertia"}
    sig = RI["bars"]["sigma"]
    res = {"released": rel["id"], "expr": rel["expr"], "previous": PREV, "knee": kn["id"], "sigma": sig,
           "bars": RI["bars"], "k_demand_GVAs_per_GW": k_dem,
           "rows": {k: {"name": names[k], **mets(y, p, sig if k in ("law", "previous") else None)} for k, p in P.items()},
           "by_year": {int(yr): {k: mets(y[ei.year == yr], P[k][ei.year == yr]) for k in P} for yr in sorted(ei.year.unique())},
           "rungs": {r["id"]: mets(y, lr.law_eval(r, X)) for r in RI["rungs"]}}
    if not dry:
        ship = json.load(open(f"{SRC}/results/exam_grid.json"))["inertia"]["rows"]
        pairs = {"previous": "law", "k_x_demand": "k_x_demand", "gridpulse": "gridpulse", "dumb": "dumb"}
        res["reproduces_exam_grid_json"] = {a: {"now": res["rows"][a]["mdape"], "shipped": ship[b]["mdape"],
                                                "n_now": res["rows"][a]["n"], "n_shipped": ship[b]["n"],
                                                "ok": bool(abs(res["rows"][a]["mdape"] - ship[b]["mdape"]) < 0.05
                                                           and res["rows"][a]["n"] == ship[b]["n"])} for a, b in pairs.items()}
        for k in P:
            ei[f"pred_{k}"] = P[k]
        ei[["event_id", "year", "inertia_GVAs", "demand_MW", "ibr_share"] + [f"pred_{k}" for k in P]].to_parquet(
            f"{ROOT}/results/exam_grid_inertia_i2_points.parquet")
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res["rows"].items():
        if v["n"] >= 3:
            print(f"{v['name']:48s} n={v['n']} MAE={v['mae']:.4g} MdAPE={v['mdape']:.1f}% bias={v['bias_median']:+.1f} "
                  f"rho={v['rho']:.3f}" + (f" cov68={v['cov68']:.2f}" if "cov68" in v else ""))
    if not dry:
        print(json.dumps(res["reproduces_exam_grid_json"]))


if __name__ == "__main__":
    main(dry="--dry-dev" in sys.argv)
