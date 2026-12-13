"""Compare a full WFI07 run with the saved catalogue and, optionally, the CPU map."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(run, cpu=None):
    saved = Path("results/run1")
    expected = read(saved, "candidates")
    candidates = read(run, "candidates")
    grid, original = read(run, "grid"), read(saved, "grid")
    for key in ("cells", "frames", "paths", "t_hours", "threshold", "mirror"):
        if grid[key] != original[key]:
            raise ValueError(f"WFI07 grid differs: {key}")
    if not expected or len(expected) != len(candidates):
        raise ValueError("Incorrect candidate count")
    for c, r in zip(candidates, expected):
        for key in ("x", "y", "vx", "vy"):
            if c[key] != r[key]:
                raise ValueError(f"Candidate position or velocity differs: {c}")
    path = run / "best_nu.npy"
    nu = np.load(path, mmap_mode="r")
    valid = np.isfinite(nu)
    if nu.shape != (4088, 4088) or valid.mean() < .90:
        raise ValueError("Missing full significance map")
    if any(float(nu[o["y"], o["x"]]) != o["nu"] for o in candidates):
        raise ValueError("Candidate scores differ from map")
    diff = max(abs(c["nu"] - r["nu"]) for c, r in zip(candidates, expected))
    summary = dict(detector="wfi07", frames=grid["frames"], paths=grid["paths"],
                   candidates=len(candidates), identical_to_archive=candidates == expected,
                   max_abs_delta_nu=diff, seconds=grid["seconds"], nu_scale=grid["nu_scale"],
                   valid_pixels=int(valid.sum()), map_sha256=fingerprint(path),
                   candidates_sha256=fingerprint(run / "candidates.json"))
    if cpu is None:
        passed = lambda folder: [(o["x"], o["y"]) for o in read(folder, "vetted") if o["passed"]]
        if passed(run) != passed(saved) or diff > 1e-4:
            raise ValueError("CPU scores or vetting no longer reproduce the archive")
        summary["vetted"] = len(passed(run))
    else:
        ref = np.load(cpu / "best_nu.npy", mmap_mode="r")
        if not np.array_equal(valid, np.isfinite(ref)):
            raise ValueError("Invalid-pixel masks differ")
        delta = nu[valid].astype(float) - ref[valid]
        rms = float(np.sqrt(np.mean(delta ** 2)))
        same = candidates == read(cpu, "candidates")
        summary.update(cpu_map_sha256=fingerprint(cpu / "best_nu.npy"), rms=rms,
                       max_abs_delta_pixel=float(np.max(np.abs(delta))),
                       same_candidates=same, passed=bool(same and rms <= 0.05))
        if not summary["passed"]:
            raise ValueError(f"Run 3 gate failed: {summary}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--cpu", type=Path, help="require the Run 3 gate against this CPU reference")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    info = json.dumps(compare(a.run, a.cpu), indent=2) + "\n"
    print(info)
    if a.out:
        a.out.write_text(info)
