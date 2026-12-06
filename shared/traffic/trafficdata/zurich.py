"""Read the ETH Zurich actuated-intersection dataset (doi 10.3929/ethz-b-000556642).

The raw CSVs are not redistributed (licence: In Copyright - Non-Commercial Use Permitted). `fetch.py` downloads
them into shared/traffic/data/raw/zurich/. This module turns them into a compact cache in data/proc/.

Columns: time (local wall clock, 1 s), d1..d10 (loop occupancy 0/1), sg1..sg12 (1 = green; 0 = red, red-amber
or amber, per Genser et al. 2023; 8 = signals switched off, undocumented: all ten non-tram groups
show it from about 01:00 to 05:00 every night).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zurich"
PROC = ROOT / "data" / "proc"

FILES = {
    "jan": ["intersection_data_set_jan_01_15.csv", "intersection_data_set_jan_16_31.csv"],
    "feb": ["intersection_data_set_feb_01_15.csv", "intersection_data_set_feb_16_28.csv"],
}
N_DET, N_SG = 10, 12
OFF = 8  # signal code for 'switched off' (night flashing)


def _parse(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pandas as pd

    df = pd.read_csv(path)
    t = pd.to_datetime(df["time"]).to_numpy("datetime64[s]").astype(np.int64)
    det = df[[f"d{i}" for i in range(1, N_DET + 1)]].to_numpy()
    sg = df[[f"sg{i}" for i in range(1, N_SG + 1)]].to_numpy()
    bad = ~np.isin(det, (0, 1)).all(1) | ~np.isin(sg, (0, 1, OFF)).all(1)
    if bad.any():
        raise ValueError(f"{path.name}: {bad.sum()} rows with values other than 0/1")
    return t, det.astype(np.uint8), sg.astype(np.uint8)


def load(period: str) -> dict[str, np.ndarray]:
    """Return {'t': int64 seconds since epoch (local time), 'det': uint8 [N,10], 'sg': uint8 [N,12]}."""
    cache = PROC / f"zurich_{period}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    parts = [_parse(RAW / f) for f in FILES[period]]
    t = np.concatenate([p[0] for p in parts])
    order = np.argsort(t, kind="stable")
    out = {"t": t[order], "det": np.concatenate([p[1] for p in parts])[order],
           "sg": np.concatenate([p[2] for p in parts])[order]}
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out
