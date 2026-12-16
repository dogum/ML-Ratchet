"""Addendum to exam_grid_inertia_i2.py, written after that exam ran once (16 Dec 2026). Chooses nothing.

GridSim 1.3's GB inertia law (shared/grid/checks/fit_gb_inertia.py) was fitted on every NESO half hour of the dev years
2019 and 2021 (GridData's time split). GridData's event split puts every GB event but four 2019 ones in the exam, so
the truth of the 102 exam events in 2019 and 2021 was among the ~35,000 half hours of that fit. This measures:
  1. how far GridSim 1.3's coefficients move when those exam half hours are left out (GridSim is not changed);
  2. every row of the exam on the 308 events outside the dev years (2018, 2020, 2022-2025);
  3. one row the exam lacked: GridSim 1.3's dev-year regression applied directly, E = D (a_s - b_s s). The LawFinder
     law is read off simulations of that regression, so this is the row it has to add something over.

usage: python3 exam_grid_inertia_i2_addendum.py   -> results/exam_grid_inertia_i2_addendum.json
"""
import json, os, sys
import numpy as np, pandas as pd
import lawratchet as lr
from exam_grid import mets
from _paths import REPO

ROOT = lr.ROOT
sys.path.insert(0, os.path.join(REPO, "shared", "grid", "checks"))
import fit_gb_inertia as F   # noqa: E402

pts = pd.read_parquet(f"{ROOT}/results/exam_grid_inertia_i2_points.parquet")
P13 = json.load(open(os.path.join(REPO, "shared", "grid", "gridsim", "gridsim", "data", "gb_inertia_v1_3.json")))

# 1. refit without the exam half hours
d = F.dev_half_hours()
p_all = F.fit(d)
ev = pd.read_parquet(f"{ROOT}/results/exam_grid_inertia_i2_points.parquet")[["event_id"]]
import griddata as gd   # noqa: E402  (on sys.path through fit_gb_inertia)
t = pd.to_datetime(gd.events("GB", split="exam").set_index("event_id").loc[ev.event_id, "t0_utc"], utc=True).dt.floor("30min")
drop = d.index.isin(pd.DatetimeIndex(t))
p_wo = F.fit(d[~drop])
refit = dict(shipped=dict(a_s=P13["a_s"], b_s=P13["b_s"], n=P13["n"]), refit_all=p_all,
             refit_without_exam_half_hours=p_wo, exam_half_hours_in_fit=int(drop.sum()),
             change_pct=dict(a_s=100 * (p_wo["a_s"] / p_all["a_s"] - 1), b_s=100 * (p_wo["b_s"] / p_all["b_s"] - 1)))

# 2-3. rows on all events and outside the dev years, with the direct regression row
y = pts.inertia_GVAs.values
P = {k[5:]: pts[k].values for k in pts.columns if k.startswith("pred_")}
P["gridsim13_regression"] = pts.demand_MW.values / 1e3 * (P13["a_s"] - P13["b_s"] * np.clip(pts.ibr_share.values, 0, 1))
P["gridsim13_regression_wo_exam"] = pts.demand_MW.values / 1e3 * (p_wo["a_s"] - p_wo["b_s"] * np.clip(pts.ibr_share.values, 0, 1))
out_dev = ~pts.year.isin([2019, 2021]).values
res = dict(note=__doc__.split("\n\n")[0], refit=refit,
           rows_all={k: mets(y, p) for k, p in P.items()},
           rows_outside_dev_years={k: mets(y[out_dev], p[out_dev]) for k, p in P.items()},
           by_year_regression={int(yr): {k: mets(y[pts.year == yr], P[k][pts.year == yr]) for k in ("law", "gridsim13_regression")}
                               for yr in sorted(pts.year.unique())})
json.dump(res, open(f"{ROOT}/results/exam_grid_inertia_i2_addendum.json", "w"), indent=1)
print(json.dumps(refit, indent=1))
for part in ("rows_all", "rows_outside_dev_years"):
    print(part)
    for k, v in res[part].items():
        print(f"  {k:30s} n={v['n']} MdAPE={v['mdape']:.2f}% bias={v['bias_median']:+.1f} rho={v['rho']:.3f}")
print({yr: {k: round(v["mdape"], 1) for k, v in d_.items()} for yr, d_ in res["by_year_regression"].items()})
