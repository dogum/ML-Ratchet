"""Bundle small derived measurements for the local review UI. No server or external assets needed."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parents[1]


def read(name):
    return json.loads((base/name).read_text())


def pick(row, *keys):
    return {k: row[k] for k in keys}


def build():
    f = read("pages/field/field.json")
    j = read("results/known_objects.json")
    objects = {o["id"]: o for o in f["objects"]+f["prograde"]}
    matches = [dict(o, **pick(objects[o["id"]], "mag", "ra", "dec", "sprite", "tw", "th")) for o in j["objects"]]
    data = dict(footprints=[pick(d, "det", "corners") for d in f["detectors"]], center=f["center"],
                objects=matches, known=j["known"], query=j["query"]["url"], radius=j["radius_arcsec"],
                epoch=j["epoch_utc"], reports=[])
    for path in sorted((base/"results/run3").glob("wfi[0-9][0-9].json")):
        r = json.loads(path.read_text())
        report = dict(detector=r["detector"], recovery=r["recovery"], tracks=[])
        checks = path.with_name(path.stem + "_checks.json")
        if checks.exists():
            report["diagnostics"] = json.loads(checks.read_text())
        report["depth"] = {d: pick(val, "n", "found", "m50", "bins", "by_speed")
                           for d, val in r["completeness"].items()}
        for mode in ("real", "shuffle"):
            report[mode] = {d: pick(q, "paths", "peaks", "vetted", "confirmed") for d, q in r[mode].items()}
        for o in r["objects"]:
            key = (o["x"], o["y"])
            c = next(c for c in r["real"][o["direction"]]["checks"] if (c["x"], c["y"]) == key)
            t = next(t for t in r["stamps"]["objects"] if t["direction"] == o["direction"] and (t["x"], t["y"]) == key)
            scores = [o["nu"]] + [(c["per_band"].get(b) or {}).get("nu") for b in ("F106", "F158")]
            report["tracks"].append(dict(o, scores=scores, images=t["images"], side=r["stamps"]["side"],
                                         profile=c.get("scan"), correction=c.get("correction"),
                                         null=c.get("null_p99", c.get("null_window_max_p99"))))
        data["reports"].append(report)
    data["summary"] = read("results/run3/summary.json") if data["reports"] else None
    motion = base/"results/run3/motion.json"
    data["motion"] = []
    if motion.exists():
        tracks = {(t["det"], t["direction"], t["x"], t["y"]) for r in data["reports"] for t in r["tracks"]}
        data["motion"] = [p for p in json.loads(motion.read_text())["pairs"]
                          if (p["det"], p["direction"], p["x"], p["y"]) in tracks]
    output = here/"data.js"
    output.write_text("const BLINK = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n")
    print(len(matches), "catalogue checks,", len(data["reports"]), "Run 3 detectors")


if __name__ == "__main__":
    build()
