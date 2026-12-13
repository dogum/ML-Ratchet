"""Bundle small derived measurements for the local review UI. No server or external assets needed."""
import json
import math
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parents[1]


def read(name):
    return json.loads((base/name).read_text())


def pick(row, *keys):
    return {k: row[k] for k in keys}


def location(check, hours):
    """Winning joint straight-line trial in F146 reference pixels, as in confirm.py."""
    x, y, vx, vy = check["confirm_track"]
    return check["x"] + x + hours*(check["vx"] + vx), check["y"] + y + hours*(check["vy"] + vy)


def west_controls(r):
    """Post-run diagnostic. Reconstruct paths at the actual later exposure times."""
    shuffled = [c for c in r["shuffle"]["west"]["checks"] if c["confirmed"]]
    real = [c for c in r["real"]["west"]["checks"] if c["confirmed"]]
    if not shuffled or not real:
        return []
    det = r["detector"]
    def frames(band):
        path = (f"results/run1/{band}_wfi07_meta.json" if det == "wfi07" else
                f"results/run2/{det}/{band}_meta.json")
        return read(path)["frames"]
    search = frames("f146")
    kept = r["setup"]["kept"]
    epoch = sum(search[i]["mjd_mid"] for i in kept)/len(kept)
    later = [(f["filter"], (f["mjd_mid"]-epoch)*24) for f in frames("confirm")]
    pairs = []
    for s in shuffled:
        options = []
        for c in real:
            distances = [(b, t, math.dist(location(c, t), location(s, t))) for b, t in later
                         if b in c["bands_used"] and b in s["bands_used"]]
            if distances:
                options.append((min(d for _, _, d in distances), c, distances))
        if options:
            _, c, series = min(options, key=lambda row: row[0])
            obj = next(o for o in r["objects"] if o["direction"] == "west" and
                       o["x"] == c["x"] and o["y"] == c["y"])
            pairs.append(dict(det=det, direction="west", x=c["x"], y=c["y"], run2_id=obj.get("run2_id"),
                              control_x=s["x"], control_y=s["y"], score=s["confirm_nu"],
                              within_one=sum(d <= 1 for _, _, d in series),
                              samples=[[b, round(t, 4), round(d, 4)] for b, t, d in series]))
    return pairs


def miss_note(old, west, diagnostics):
    """Summarize only what the saved peak table and optional follow-up actually show."""
    for check in diagnostics.get("west", {}).get("grid_maxima", []):
        if check["id"] == old["id"] and check["max_nu"] < diagnostics["west"]["threshold"]:
            return f'Follow-up maximum {check["max_nu"]:.2f}σ, below the 6.5σ threshold.'
    close = [(peak, vet) for peak, vet in zip(west["candidates"], west["vetting"], strict=True)
             if abs(peak["x"]-old["x"]) <= 3 and abs(peak["y"]-old["y"]) <= 3]
    if not close:
        return "No saved grid peak within ±3 pixels on both axes."
    if len(close) == 1 and close[0][1]["template_sigma"] is None:
        return f'{close[0][0]["nu"]:.2f}σ grid peak. The central template pixel was invalid.'
    return "No passing track met both the position and velocity tolerances."


def build():
    f = read("pages/field/field.json")
    j = read("results/known_objects.json")
    objects = {o["id"]: o for o in f["objects"]+f["prograde"]}
    matches = [dict(o, **pick(objects[o["id"]], "mag", "ra", "dec", "sprite", "tw", "th")) for o in j["objects"]]
    west = {o["id"]: o for o in read("results/field_catalog.json")}
    data = dict(footprints=[pick(d, "det", "corners") for d in f["detectors"]], center=f["center"],
                objects=matches, known=j["known"], query=j["query"]["url"], radius=j["radius_arcsec"],
                epoch=j["epoch_utc"], reports=[])
    for path in sorted((base/"results/run3").glob("wfi[0-9][0-9].json")):
        r = json.loads(path.read_text())
        report = dict(detector=r["detector"], recovery=r["recovery"], tracks=[], west_controls=west_controls(r))
        checks = path.with_name(path.stem + "_checks.json")
        if checks.exists():
            report["diagnostics"] = json.loads(checks.read_text())
        report["miss_notes"] = {k: miss_note(west[k], r["real"]["west"], report.get("diagnostics", {}))
                                for k in r["recovery"]["missed"]}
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
