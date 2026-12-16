"""(16 Dec 2026) Rewrite each rung's equation text in models/lawfinder/ratchet.yaml with its own law's variable names."""
import importlib, json, sys
import numpy as np, yaml
import lawsearch as ls, pretty

NAMES = {"Long-term runoff ratio": "water", "Daily fire growth": "fire", "GB system inertia": "grid_inertia",
         "GB frequency nadir": "grid_nadir", "Home energy signature": "bldg", "Trip energy per km": "road"}
p = "../ratchet.yaml"   # run from training/: python3 fix_ladder_text.py [--write]
Y = yaml.safe_load(open(p, encoding="utf-8"))
for lad in Y["ladders"]:
    n = next(v for k, v in NAMES.items() if k in lad["name"])
    L = importlib.import_module(f"law_{n}")
    R = {r["id"]: r for r in json.load(open(f"results/{n}_ratchet.json"))["rungs"]}
    ch, miss = 0, []
    for r in lad["rungs"]:
        if r["id"] not in R:
            miss.append(r["id"])
            continue
        g = R[r["id"]]
        head, eq = r["change"].split(": ", 1)
        sym = eq.split(" = ", 1)[0]
        new = f"{head}: {sym} = {pretty.text(ls.from_json(g['tree']), np.array(g['consts']), L.VARS)}"
        ch += new != r["change"]
        r["change"] = new
    print(f"{n:13s} rungs {len(lad['rungs']):3d} changed {ch:3d} missing {miss}  e.g. {lad['rungs'][1]['change'][:70]}")
if "--write" in sys.argv:
    open(p, "w", encoding="utf-8").write(yaml.safe_dump(Y, sort_keys=False, allow_unicode=True, width=120))
