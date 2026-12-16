"""Release the grid inertia law re-taken with bank i2 (GridSim physics 1.3) as LawFinder v1.2, 16 Dec 2026.

Like add_road_release.py: the other laws' banks and exam point files are not shipped, so only the grid inertia entry
is rebuilt and merged into the shipped files. Chooses nothing: the ratchet released i2-c6 on the frozen set and dev
(fit_law.py, gate_seeds_grid_inertia.py) and exam_grid_inertia_i2.py scored it once.
  1. build_release.law_entry('grid_inertia'): the entry (exam rows from exam_grid_inertia_i2.json) merged into the
     shipped lawfinder_laws.json (version 1.2), examples/grid_inertia.csv (the same fixed stratified draw);
  2. the lab page: the shipped data blob is read back, the grid inertia block rebuilt (webdata.law_block +
     build_page.process), limits refreshed, and the page re-assembled from the current template;
  3. copies those into models/lawfinder/ and the inertia records into training/results/.
"""
import json, os, shutil
from _paths import ROOT, MODEL, SRC
import build_release, build_page, webdata

VERSION, DATE = "1.2", "2026-12-16"
RESULTS = ["grid_inertia_ratchet.json", "grid_inertia_search_i1.json", "grid_inertia_search_i2.json",
           "grid_inertia_gate_seeds.json", "exam_grid_inertia_i2.json", "exam_grid_inertia_i2_addendum.json"] + \
          [f"grid_inertia_seed_{v}_{s}.json" for v, ss in (("i1", (0, 10, 20)), ("i2", (1, 11, 21))) for s in ss]


def main():
    for f in ("readings.json", "limits.json", "next.json"):   # the edited texts (WORK/web holds first-use copies)
        shutil.copy(f"{SRC}/{f}", f"{ROOT}/web/{f}")
    build_page.READING = json.load(open(f"{ROOT}/web/readings.json"))   # read at import, before the copy
    laws = json.load(open(f"{MODEL}/lawfinder_laws.json"))["laws"]
    os.makedirs(f"{ROOT}/release/examples", exist_ok=True)
    assert build_release.law_entry("grid_inertia", laws)
    json.dump({"version": VERSION, "released": DATE, "laws": laws}, open(f"{ROOT}/release/lawfinder_laws.json", "w"),
              indent=1, default=float)
    page = open(f"{MODEL}/lab/index.html", encoding="utf-8").read()
    a = page.index("const DATA = ") + len("const DATA = ")
    b = page.index("\n", a)
    D = json.loads(page[a:b].rstrip().rstrip(";"))
    L = build_page.process(webdata.law_block("grid_inertia"))
    D["laws"] = [L if x["id"] == "grid_inertia" else x for x in D["laws"]]
    D["limits"] = json.load(open(f"{ROOT}/web/limits.json", encoding="utf-8"))
    tpl = open(f"{ROOT}/web/template.html", encoding="utf-8").read()
    out = tpl.replace("/*DATA*/null", json.dumps(D, separators=(",", ":"), default=float))
    open(f"{ROOT}/web/lawfinder.html", "w", encoding="utf-8", newline="\n").write(out)
    print("page KB", len(out.encode()) / 1e3, "laws", [x["id"] for x in D["laws"]])
    shutil.copy(f"{ROOT}/release/lawfinder_laws.json", f"{MODEL}/lawfinder_laws.json")
    shutil.copy(f"{ROOT}/release/examples/grid_inertia.csv", f"{MODEL}/examples/grid_inertia.csv")
    shutil.copy(f"{ROOT}/web/lawfinder.html", f"{MODEL}/lab/index.html")
    for f in RESULTS:
        shutil.copy(f"{ROOT}/results/{f}", f"{SRC}/results/{f}")
    print("copied into", MODEL)


if __name__ == "__main__":
    main()
