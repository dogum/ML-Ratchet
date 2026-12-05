"""Export GPSQuake's live browser instrument: float32 GP weights, 6 held-out real NGL exam stations,
and reference outputs (raw + truncate_14d + spike_60mm variants) for site/tests/parity.test.ts.

    python models/gpsquake/web/export_instrument.py    # writes site/public/instruments/gpsquake/
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)
sys.path.insert(0, os.path.dirname(os.path.dirname(MODEL)))

from gpsquake import GPSQuake, predict_single  # noqa: E402
from mlratchet.webexport import instrument_dir, roundtrip, write_json, write_pack  # noqa: E402

OUT = instrument_dir("gpsquake")


def _extract_outputs(r: dict) -> list[float]:
    return [
        float(r["probs"]["seasonal"]),
        float(r["probs"]["earthquake"]),
        float(r["probs"]["slow_slip"]),
        float(r["displacement_mm"][0]),
        float(r["displacement_mm"][1]),
        float(r["displacement_mm"][2]),
        float(r["displacement_sigma_mm"][0]),
        float(r["displacement_sigma_mm"][1]),
        float(r["displacement_sigma_mm"][2]),
        float(r["log_bf"]["earthquake"]),
        float(r["log_bf"]["slow_slip"]),
    ]


def main() -> None:
    model = GPSQuake()
    params = dict(model.params)

    # Separate array weights (packed as f32; tiny GP parameter vector) from scalar config
    arr_weights = {}
    cfg = {}
    for k, v in params.items():
        if isinstance(v, np.ndarray):
            arr_weights[k] = v.astype(np.float32)
        else:
            cfg[k] = v

    # Roundtrip f32 arrays so Python reference uses the exact float32 values loaded in JS
    rt_weights = roundtrip(arr_weights, "f32")
    params_rt = dict(cfg)
    for k, v in rt_weights.items():
        params_rt[k] = v.astype(np.float64)

    write_pack(OUT / "weights", arr_weights, dtype="f32", meta={"version": model.meta.get("version", "1.0"), "config": cfg})

    with open(os.path.join(MODEL, "examples", "examples.json"), encoding="utf-8") as f:
        ex_meta = json.load(f)["examples"]
    ex_npz = np.load(os.path.join(MODEL, "examples", "examples.npz"))

    tensors = {}
    meta_out = []
    cases = []

    for i, m in enumerate(ex_meta):
        t = ex_npz[f"e{i}_t"].astype(np.float32)
        y = ex_npz[f"e{i}_y"].astype(np.float32)
        s = ex_npz[f"e{i}_sig"].astype(np.float32)

        tensors[f"e{i}_t"] = t
        tensors[f"e{i}_y"] = y
        tensors[f"e{i}_sig"] = s

        # Variant 1: raw
        r0 = predict_single(t, y, s, params_rt, return_curves=False)
        cases.append({"example": i, "variant": "raw", "outputs": _extract_outputs(r0)})

        # Variant 2: truncate_14d (keep only t <= +14 days)
        m14 = t <= 14.0
        r14 = predict_single(t[m14], y[m14], s[m14], params_rt, return_curves=False)
        cases.append({"example": i, "variant": "truncate_14d", "outputs": _extract_outputs(r14)})

        # Variant 3: spike_60mm (+60 mm 1-day East blunder near t = -10 d)
        y_sp = y.copy()
        best_k = int(np.argmin(np.abs(t - (-10.0))))
        y_sp[best_k, 0] += 60.0
        r_sp = predict_single(t, y_sp, s, params_rt, return_curves=False)
        cases.append({"example": i, "variant": "spike_60mm", "outputs": _extract_outputs(r_sp)})

        meta_out.append({
            **m,
            "python": {
                "probs": [
                    round(float(r0["probs"]["seasonal"]), 5),
                    round(float(r0["probs"]["earthquake"]), 5),
                    round(float(r0["probs"]["slow_slip"]), 5),
                ],
                "disp_mm": [round(float(v), 3) for v in r0["displacement_mm"]],
                "sigma_mm": [round(float(v), 3) for v in r0["displacement_sigma_mm"]],
                "horiz_mm": round(float(r0["horiz_mm"]), 3),
                "horiz_sigma_mm": round(float(r0["horiz_sigma_mm"]), 3),
            },
        })

    write_pack(OUT / "examples", tensors, dtype="f32", meta=meta_out)
    write_json(OUT / "reference.json", {"cases": cases, "tolerance": 1e-4})
    w_kb = os.path.getsize(OUT / "weights.bin") / 1024.0
    e_kb = os.path.getsize(OUT / "examples.bin") / 1024.0
    print(f"Wrote {OUT}: {len(meta_out)} examples ({e_kb:.1f} KB), weights ({w_kb:.2f} KB), {len(cases)} parity cases")


if __name__ == "__main__":
    main()
