"""Run 3 detector outputs, completeness curves, Run 2 recovery and field count slope."""
from pathlib import Path
import numpy as np
from scipy.optimize import isotonic_regression

from run3_search import DIRECTIONS, read, save


def near(a, b):
    return all(abs(a[k]-b[k]) <= (3 if k in ("x", "y") else 1.6)
               for k in ("x", "y", "vx", "vy"))


def curve(objects, edges):
    """Monotone fractions, weighted by bin counts. No extrapolation for an unbracketed 50% point."""
    rows = []
    for a, b in zip(edges, edges[1:]):
        inside = [o["recovered"] for o in objects if a <= o["mag"] < b]
        if inside:
            rows.append(dict(mag=float((a+b)/2), n=len(inside), found=sum(inside)))
    half = None
    if rows:
        fit = isotonic_regression([r["found"]/r["n"] for r in rows],
                                  weights=[r["n"] for r in rows], increasing=False).x
        for r, v in zip(rows, fit):
            r["fraction"] = float(v)
        if fit[0] >= .5 >= fit[-1] and fit[0] != fit[-1]:
            equal = [r["mag"] for r in rows if r["fraction"] == .5]
            half = (float(np.mean(equal)) if equal else
                    float(np.interp(.5, fit[::-1], [r["mag"] for r in rows[::-1]])))
    return dict(n=len(objects), found=sum(o["recovered"] for o in objects), m50=half, bins=rows)


def completeness(plants, candidates, east):
    rows = []
    for p in plants:
        if p["east"] != east:
            continue
        speed = float(np.hypot(p["vx"], p["vy"]))
        matches = [c["nu"] for c in candidates if near(p, c)]
        rows.append(dict(p, recovered=bool(matches), nu=max(matches, default=None), speed=speed))
    if len(rows) != (50 if east else 150):
        raise ValueError("Incomplete injection set")
    edges = np.linspace(24, 28, 9) if east else np.linspace(26.5, 29, 11)
    limits = (20, 40, 60) if east else (0, 4, 8, 12)
    by_speed = [dict(speed_range=[lo, hi], **curve([o for o in rows if lo <= o["speed"] < hi], edges))
                for lo, hi in zip(limits, limits[1:])]
    return dict(**curve(rows, edges), by_speed=by_speed, plants=rows)


def recovery(det, current, west):
    folder = Path("results/run1") if det == "wfi07" else Path("results/run2")/det
    old = [q for q in read(folder/"confirmed.json") if q["confirmed"]]
    catalog = {(round(q["x"]), round(q["y"])): q["id"] for q in read("results/field_catalog.json") if q["det"] == det}
    if len(old) != len(catalog):
        raise ValueError("Run 2 catalogue inconsistency")
    missed, found, left = [], [], []
    for row in old:
        ident = catalog[round(row["x"]), round(row["y"])]
        candidates = [q for q in current if q["direction"] == "west" and near(q, row) and "run2_id" not in q]
        if candidates:
            best = max(candidates, key=lambda q: q["nu"])
            best["run2_id"] = ident
            found.append(ident)
        elif any(near(c, row) and c["status"] == "left the detector" for c in west):
            left.append(ident)
        else:
            missed.append(ident)
    if det == "wfi02":
        mirror = read(folder/"mirror_confirmed.json")
        for p in read("results/prograde_catalog.json"):
            track = next(q for q in mirror if q["x"] == p["x"] and q["y"] == p["y"])
            for q in current:
                if q["direction"] == "east" and near(q, track):
                    q["run2_id"] = p["id"]
    return dict(found=found, missed=missed, left=left)


def detector(det, root):
    phot = read(root/"photometry.json")
    check = read(root/"gate.json")
    if not check["passed"]:
        raise ValueError("WFI07 gate failed")
    tracks = phot.pop("objects")
    results = dict(detector=det, gate=check, photometry=phot, objects=tracks)
    fake = read(root/"injected"/"injected.json")
    info = read(root/"frames"/"ready.json")
    results["setup"] = dict(kept=info["kept"], stars=info["stars"], zero_point=info["zero_point"],
                            template_sizes=list(map(len, info["templates"])))
    for mode in ("real", "shuffle"):
        results[mode] = {}
        for direction in DIRECTIONS:
            path = root/mode/direction
            grid = read(path/"grid.json")
            peaks, vet, passed = [read(path/f"{name}.json") for name in ("candidates", "vetted", "confirmed")]
            if len(peaks) != len(vet) or len(passed) != sum(c["passed"] for c in vet):
                raise ValueError("Missing candidate evaluations")
            results[mode][direction] = dict(paths=grid["paths"], scale=grid["nu_scale"], peaks=len(peaks),
                                            vetted=len(passed), confirmed=sum(c["confirmed"] for c in passed),
                                            permutation=grid["permutation"], checks=passed,
                                            candidates=peaks, vetting=vet)
    results["recovery"] = recovery(det, tracks, results["real"]["west"]["checks"])
    # Re-use the original field at the same epoch. Do not label unassociated tracks as discoveries.
    known = read("results/known_objects.json")["known"]
    for track in tracks:
        nearest = min((float(3600*np.hypot((track["ra"]-k["ra"])*np.cos(np.deg2rad(track["dec"])),
                                            track["dec"]-k["dec"])), k["name"]) for k in known)
        track.update(nearest_arcsec=round(nearest[0], 2), nearest_name=nearest[1])
    results["completeness"] = {d: completeness(fake, read(root/"plants"/d/"candidates.json"), d == "east")
                               for d in DIRECTIONS}
    for d in DIRECTIONS:
        results["completeness"][d]["scale"] = read(root/"plants"/d/"grid.json")["nu_scale"]
    if len(tracks) != sum(group["confirmed"] for group in results["real"].values()):
        raise ValueError("Incomplete photometry table")
    return results


def slope(reports):
    """Profile the Run 2 likelihood using Run 3's independently measured efficiencies."""
    mags = np.array([q["mag"] for r in reports for q in r["objects"]
                     if q["direction"] == "west" and q["mag"] is not None and 23.5 <= q["mag"] < 28.4])
    if len(mags) == 0:
        return None
    g = np.arange(23.501, 28.4, .002)
    w = np.zeros_like(g)
    for r in reports:
        bins = r["completeness"]["west"]["bins"]
        w += np.interp(g, [b["mag"] for b in bins], [b["fraction"] for b in bins], left=1, right=0)
    al = np.arange(0, 2.0001, .001)
    norm = np.array([np.log(np.sum(w*10**(a*(g-28.4)))*.002) for a in al])
    ll = al*np.log(10)*np.sum(mags-28.4) - len(mags)*norm
    ok = al[ll >= ll.max()-.5]
    return dict(n=len(mags), mag_range=[23.5, 28.4], alpha=float(al[ll.argmax()]),
                lo=float(ok.min()), hi=float(ok.max()))


def field(folder):
    reports = [read(p) for p in sorted(folder.glob("wfi[0-9][0-9].json"))]
    ids = [r["detector"] for r in reports]
    if len(set(ids)) != len(ids) or not reports:
        raise ValueError("Duplicate or missing detector reports")
    full = set(ids) == {f"wfi{i:02d}" for i in range(1, 19)}
    groups = {key: sorted(i for r in reports for i in r["recovery"][key])
              for key in ("found", "missed", "left")}
    if full and sorted(sum(groups.values(), [])) != list(range(1, 119)):
        raise ValueError("Recovery table must cover all 118 Run 2 objects exactly once")
    n = len(groups["found"]) + len(groups["missed"])
    frac = len(groups["found"])/n if n else None
    totals = {mode: {d: {k: sum(r[mode][d][k] for r in reports) for k in ("peaks", "vetted", "confirmed")}
                     for d in DIRECTIONS} for mode in ("real", "shuffle")}
    result = dict(detectors=ids, full_field=full, totals=totals, recovery=dict(**groups, fraction=frac),
                  passes_95_percent=frac >= .95 if full and n else None,
                  slope=slope(reports) if full else None,
                  unmatched=[q for r in reports for q in r["objects"] if "run2_id" not in q])
    save(folder/"summary.json", result)
    return result
