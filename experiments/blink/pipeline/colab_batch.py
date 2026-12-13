"""Inside a disposable Colab VM, overlap one ordered transfer queue with the Run 3 pipeline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import certifi
import run3
from reference import fingerprint


def confirm_frames(det, first):
    return run3.stage(det, run3.WORK/det, "confirm", True, first.result())


def batch(detectors):
    if not detectors or len(set(detectors)) != len(detectors):
        raise ValueError("Need distinct detectors")
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    run3.run3_search.gate()
    run3.REPORTS.mkdir(parents=True, exist_ok=True)
    run3.disk_check(30)
    workers = int(os.environ.get("BLINK_WORKERS", "3"))
    with ThreadPoolExecutor(max_workers=1) as downloads:
        def queue(det):
            first = downloads.submit(run3.prepare_search, det, True)
            later = downloads.submit(confirm_frames, det, first)
            return first, later

        first, later = queue(detectors[0])
        for i, det in enumerate(detectors):
            start = time.monotonic()
            print("PROCESS", det, flush=True)
            first.result()
            # At most two sets of inputs on disk. A single queue keeps HTTP concurrency bounded.
            if i+1 < len(detectors):
                pending = queue(detectors[i+1])
            root = run3.WORK/det
            run3.disk_check(8)
            run3.run3_search.run(det, root)
            later.result()
            if workers > 3:
                # These four checks read shared memmaps but write to separate folders.
                with ThreadPoolExecutor(max_workers=3) as checks:
                    tasks = [checks.submit(run3.follow, det, root, m, d)
                             for m in ("real", "shuffle") for d in run3.DIRECTIONS]
                    for task in tasks:
                        task.result()
            run3.finish(det, False, checked=workers > 3)
            digest = fingerprint(run3.REPORTS/f"{det}.json")
            # The exec stream may disconnect while the VM continues writing results.
            (run3.REPORTS/f"{det}.sha256").write_text(digest)
            print("REPORT", det, digest, round(time.monotonic()-start, 1), flush=True)
            if i+1 < len(detectors):
                first, later = pending


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("detectors", nargs="+", choices=run3.DETECTORS)
    batch(p.parse_args().detectors)
