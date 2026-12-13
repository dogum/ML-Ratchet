"""Audit saved Run 3 decisions and export the complete field without fetching any images.

Run from experiments/blink. Filtered views are available in pages/review. These CSVs keep
all tracks, including uncertain distances and missing magnitudes, and every prior westward ID.
"""
import csv
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run3_report import DIRECTIONS, near, read, recovery, validate

FOLDER = Path("results/run3")


def audit(group, direction):
    """Trace each grid peak through vetting and confirmation, including the shuffled control."""
    checks = iter(group["checks"])
    for p, v in zip(group["candidates"], group["vetting"], strict=True):
        if not p["nu"] >= 6.5:
            raise ValueError("Subthreshold grid peak")
        passed = (min(v["nu_first_half"], v["nu_second_half"]) >= 2.5
                  and v["nu_drop_strongest"] >= 6 and v["template_sigma"] is not None
                  and v["template_sigma"] < 30)
        if v["passed"] != passed:
            raise ValueError("Vetting decision differs")
        if not passed:
            continue
        c = next(checks, None)
        if not c or any(c[k] != value for k, value in v.items()):
            raise ValueError("Mismatched confirmation input")
        if direction == "east":
            confirmed = ("confirm_nu" in c and c["confirm_nu"] >= 5 and c["confirm_nu"] > c["null_p99"])
        else:
            confirmed = bool(c["bands_used"] and c["confirm_nu"] >= 5)
        if confirmed != c["confirmed"]:
            raise ValueError("Confirmation decision differs")
    if next(checks, None) is not None:
        raise ValueError("Unexpected confirmation")


def tracks(r):
    """Use the full position and direction key to join the filters for each accepted track."""
    for o in r["objects"]:
        c, = (c for c in r["real"][o["direction"]]["checks"] if c["confirmed"]
              and all(c[k] == o[k] for k in ("x", "y", "vx", "vy", "nu", "confirm_nu")))
        dx, dy = c.get("correction", (None, None))
        yield dict(det=o["det"], direction=o["direction"], run2_id=o.get("run2_id"),
                   x=o["x"], y=o["y"], vx_px_h=o["vx"], vy_px_h=o["vy"],
                   speed_px_h=math.hypot(o["vx"], o["vy"]), utc=o["utc"], ra_deg=o["ra"], dec_deg=o["dec"],
                   f146_ab=o["mag"], mag_err=o["mag_err"], f146_nu=o["nu"],
                   f106_nu=(c["per_band"].get("F106") or {}).get("nu"),
                   f158_nu=(c["per_band"].get("F158") or {}).get("nu"), later_nu=o["confirm_nu"],
                   control_p99=c.get("null_p99", c.get("null_window_max_p99")),
                   trial_roman_au=o["distance_au"], trial_sun_au=o["heliocentric_au"],
                   distance_at_bound=o["distance_at_bound"], east_dvx_px_h=dx, east_dvy_px_h=dy,
                   nearest_jpl=o["nearest_name"], separation_arcsec=o["nearest_arcsec"])


def prior_rows(r, catalog):
    """Near counts are diagnostic only. Vetting may shift a grid peak into or out of the box."""
    det = r["detector"]
    folder = Path("results/run1") if det == "wfi07" else Path("results/run2")/det
    old = {(round(o["x"]), round(o["y"])): o for o in read(folder/"confirmed.json") if o["confirmed"]}
    w = r["real"]["west"]
    for o in catalog:
        if o["det"] != det:
            continue
        key = o["id"]
        prev = old[round(o["x"]), round(o["y"])]
        status, = (k for k, ids in r["recovery"].items() if key in ids)
        peaks = [p["nu"] for p in w["candidates"] if near(p, prev)]
        checked = [c for c in w["checks"] if near(c, prev)]
        track = next((q for q in r["objects"] if q.get("run2_id") == key), None)
        yield dict(run2_id=key, det=det, run2_x=prev["x"], run2_y=prev["y"], run2_ab=o["mag"],
                   run2_nu=prev["nu"], status=status, near_peaks=len(peaks),
                   best_near_peak_nu=max(peaks, default=None), near_vetted=len(checked),
                   best_near_later_nu=max((c["confirm_nu"] for c in checked), default=None),
                   run3_x=track["x"] if track else None, run3_y=track["y"] if track else None,
                   run3_ab=track["mag"] if track else None)


def tables(reports):
    catalog = read("results/field_catalog.json")
    current, prior = [], []
    for r in reports:
        det = r["detector"]
        validate(r, det)
        for mode in ("real", "shuffle"):
            for d in DIRECTIONS:
                audit(r[mode][d], d)
        copies = [dict(q) for q in r["objects"]]
        for q in copies:
            q.pop("run2_id", None)
        if recovery(det, copies, r["real"]["west"]["checks"]) != r["recovery"] or copies != r["objects"]:
            raise ValueError(f"Run 2 associations differ on {det}")
        current.extend(tracks(r))
        prior.extend(prior_rows(r, catalog))
    return current, sorted(prior, key=lambda row: row["run2_id"])


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    summary = read(FOLDER/"summary.json")
    detectors = [f"wfi{i:02d}" for i in range(1, 19)]
    if not summary["full_field"] or summary["detectors"] != detectors:
        raise ValueError("Wait for all 18 detectors before exporting field tables")
    current, prior = tables(read(FOLDER/f"{d}.json") for d in detectors)
    if [r["run2_id"] for r in prior] != list(range(1, 119)):
        raise ValueError("Incomplete Run 2 sample")
    for status in ("found", "missed", "left"):
        if [r["run2_id"] for r in prior if r["status"] == status] != summary["recovery"][status]:
            raise ValueError("Stale recovery summary")
    for d in DIRECTIONS:
        if sum(r["direction"] == d for r in current) != summary["totals"]["real"][d]["confirmed"]:
            raise ValueError("Stale track summary")
    write(FOLDER/"catalog.csv", current)
    write(FOLDER/"recovery.csv", prior)
    print(len(current), "tracks and", len(prior), "prior westward IDs checked")


if __name__ == "__main__":
    main()
