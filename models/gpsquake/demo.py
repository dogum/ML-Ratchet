"""Run GPSQuake on six held-out real daily GNSS exam stations (NGL IGS20).

Pure numpy/scipy; runs offline in under a second.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from gpsquake import GPSQuake

HERE = Path(__file__).resolve().parent


def main() -> None:
    model = GPSQuake()
    meta = json.loads((HERE / "examples" / "examples.json").read_text(encoding="utf-8"))
    data = np.load(HERE / "examples" / "examples.npz")

    print(f"GPSQuake v{model.meta.get('version', '1.0')} — held-out real GNSS exam stations (NGL IGS20)")
    print(
        f"{'Station':8s} | {'Episode':18s} | {'Pred class':10s} | {'P(eq)':>5s} {'P(sse)':>6s} | "
        f"{'Horiz offset (mm)':>17s} | Truth"
    )
    print("-" * 104)
    for ex in meta["examples"]:
        i = ex["idx"]
        r = model.predict(data[f"e{i}_t"], data[f"e{i}_y"], data[f"e{i}_sig"])
        h_str = f"{r['horiz_mm']:6.1f} +/- {r['horiz_sigma_mm']:4.1f} mm"
        print(
            f"{ex['station']:8s} | {ex['event']:18s} | {r['label']:10s} | "
            f"{r['probs']['earthquake']:5.2f} {r['probs']['slow_slip']:6.2f} | "
            f"{h_str:>17s} | {ex['truth_label']}"
        )


if __name__ == "__main__":
    main()
