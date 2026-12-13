"""Run one or more detectors sequentially. Only disposable arrays created by this runner are reclaimed."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run3_measure
import run3_report
import run3_search
import run3_stamps
import run3_vet
from run3_physics import registration
from run3_search import DIRECTIONS, MODES, read, save

DETECTORS = [f"wfi{i:02d}" for i in range(1, 19)]
PREP = Path("work/prep")
WORK = Path("work/run3")
REPORTS = Path("results/run3")
RESERVE_GIB = 20


def execute(*args):
    subprocess.run([sys.executable, "-I", "-u", *args], check=True)


def disk_check(extra_gib):
    available = shutil.disk_usage(".").free / 2**30
    if available < RESERVE_GIB + extra_gib:
        raise RuntimeError(f"{available:.1f} GiB free. Paused to reserve {RESERVE_GIB} GiB. Resume after freeing space.")


def stage(det, root, kind, download, reference=None):
    dest = PREP/f"{kind}_{det}"
    names = Path(f"pipeline/lists/{kind}_wfi07.list").read_text().replace("_wfi07_", f"_{det}_")
    count = len(names.split())
    if not (dest/"meta.json").exists() or (dest/".run3-released").exists():
        if not download:
            raise FileNotFoundError(f"{dest} missing. Supply --download to fetch public Roman data.")
        if dest.exists() and (dest.resolve() != dest.absolute() or not (dest/".run3-scratch").is_file()
                              or (dest/".run3-scratch").read_text() != det):
            raise FileExistsError(f"Cannot overwrite an unmanaged directory: {dest}")
        disk_check(18 if kind == "f146" else 14)
        dest.mkdir(parents=True, exist_ok=True)
        (dest/".run3-scratch").write_text(det)
        listing = root/f"{kind}.list"
        listing.write_text(names)
        extra = ["--f16", "--ref", reference] if reference else []
        execute("pipeline/prep_remote.py", "1083", listing, dest, "--workers", os.environ.get("BLINK_WORKERS", "3"), *extra)
        (dest/".run3-released").unlink(missing_ok=True)
    info = read(dest/"meta.json")
    if info["files"] != names.split() or len(info["frames"]) != count:
        raise ValueError(f"Wrong program or incomplete {kind} frame list")
    if reference and info.get("reference") != reference.name:
        raise ValueError("Wrong confirmation reference frame")
    for k in range(count):
        for key in ("sci", "wgt"):
            m = np.load(dest/f"{key}_{k:02d}.npy", mmap_mode="r")
            if m.shape != (4088, 4088):
                raise ValueError("Incomplete frame")
    return dest, info


def follow(det, root, mode, direction):
    path = root/mode/direction
    if not (path/"vetted.json").exists():
        run3_vet.run(root, mode, direction)
    vet = read(path/"vetted.json")
    if not any(c["passed"] for c in vet):
        save(path/"confirmed.json", [])
    if not (path/"confirmed.json").exists():
        extra = ["--curved"] if direction == "east" else []
        execute("pipeline/confirm.py", PREP/f"f146_{det}", path, PREP/f"confirm_{det}", "--nulls", "150", *extra)


def release(det, folder):
    """After validating the report, reclaim only known scratch filenames in marked directories."""
    saved = read(REPORTS/f"{det}.json")
    if saved["detector"] != det or not saved["gate"]["passed"] or "stamps" not in saved:
        raise ValueError("No completed report")
    locations = [(folder, [f"{kind}/{name}.npy" for kind in ("frames", "injected")
                           for name in ("psi", "phi", "sky")] +
                  [f"{m}/{d}/rows_{y}.npz" for m in MODES for d in DIRECTIONS for y in range(0, 4088, 512)])]
    for kind, n in (("f146", 24), ("confirm", 96)):
        locations.append((PREP/f"{kind}_{det}", [f"{key}_{i:02d}.npy" for key in ("sci", "wgt") for i in range(n)]))
    for base, names in locations:
        mark = base/".run3-scratch"
        if not mark.is_file() or mark.read_text() != det:
            continue
        for name in names:
            target = base/name
            if target.resolve() != target.absolute():
                raise ValueError(f"Unexpected link at {target}")
            target.unlink(missing_ok=True)
        # Keep WCS, detector metadata and small cutouts. The marker enables a fresh fetch if needed.
        (base/".run3-released").write_text(det)


def prepare_search(det, download):
    root = WORK/det
    disk_check(8)
    if (root/".run3-released").exists():
        raise RuntimeError(f"{det} report is missing after cleanup. Restore it from Git or use a fresh work directory.")
    if not root.exists():
        root.mkdir(parents=True)
        (root/".run3-scratch").write_text(det)
    prep, meta = stage(det, root, "f146", download)
    keep = registration(meta["frames"])
    ref = prep/"wcs"/meta["frames"][keep[0]]["file"].replace("_cal.", "_wcs.")
    return ref


def one(det, download, retain):
    out = REPORTS/f"{det}.json"
    root = WORK/det
    if out.exists():
        info = read(out)
        run3_report.validate(info, det)
        print(det, "already saved", flush=True)
        return
    ref = prepare_search(det, download)
    stage(det, root, "confirm", download, ref)
    disk_check(8)
    run3_search.run(det, root)
    finish(det, retain)


def finish(det, retain, *, checked=False):
    root = WORK/det
    out = REPORTS/f"{det}.json"
    if not checked:
        for mode in ("real", "shuffle"):
            for d in DIRECTIONS:
                follow(det, root, mode, d)
    if not (root/"photometry.json").exists():
        run3_measure.run(det, root)
    if not (root/"stamps.json").exists():
        run3_stamps.run(det, root)
    result = run3_report.detector(det, root)
    result["stamps"] = read(root/"stamps.json")
    run3_report.validate(result, det)
    save(out, result)
    if read(out) != result:
        raise ValueError("Report did not survive round trip")
    summary = run3_report.field(REPORTS)
    print(det, json.dumps(summary["totals"]), flush=True)
    if not retain:
        release(det, root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--detectors", nargs="+", choices=DETECTORS)
    group.add_argument("--all", action="store_true")
    p.add_argument("--download", action="store_true", help="Fetch missing frames, about 12 GB per detector")
    p.add_argument("--retain", action="store_true", help="Retain scratch arrays for debugging")
    args = p.parse_args()
    if not Path("PREREG_run3.md").exists():
        p.error("Run from experiments/blink")
    if args.download and "SSL_CERT_FILE" not in os.environ:
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    REPORTS.mkdir(parents=True, exist_ok=True)
    requested = DETECTORS if args.all else (args.detectors or ["wfi07"])
    if any(not (REPORTS/f"{d}.json").exists() for d in requested):
        run3_search.gate()
    for det in requested:
        one(det, args.download, args.retain)
    print(json.dumps(run3_report.field(REPORTS), indent=1))


if __name__ == "__main__":
    main()
