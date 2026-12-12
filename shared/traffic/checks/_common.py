"""Shared helpers for the TrafficSim checks. Each check writes one JSON next to itself (LF endings)."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import trafficsim  # noqa: E402

OUT = Path(os.environ.get("TRAFFICSIM_CHECKS_OUT", HERE))

# How a logged second is read off a loop (p1h, calibrate_p1.py item 0). The dataset turns event telegrams into 1 s
# rows; its article does not say how. `any` (p0: occupied at any substep) is ruled out by January's pulse lengths:
# 95.6 % of d9 pulses last 1 s, where a car over the loop for 0.5-0.8 s would show 2 s half the time or more.
# `latch` (the state at the end of the second, plus the second in which a vehicle arrives) and `now` (the end state
# alone, so a car over the loop for less than a second is often lost) fit the pulse lengths alike. With demand
# rebuilt one vehicle per onset, `latch` reproduces the counts and occupancies of the independent west-exit loops
# d9 and d10; `now` loses a quarter of them and would need 35 % more demand than was counted.
LOOP_READING = "latch"


def tram_stops(arr, site, rng):
    """Put the Zurich platforms (sites.ZURICH_TRAM_STOPS) on generated tram arrivals, in place: the southbound
    tram's far-side stop and dwell, and a northbound stand before the stop line until a random 10-60 s after it
    arrives (in the twin, the logged d7 pulse says when it leaves)."""
    from trafficsim import sites
    names = {m["name"]: i for i, m in enumerate(site.moves)}
    if site.name != "zurich" or "S-N tram" not in names:
        return arr
    st = sites.ZURICH_TRAM_STOPS
    s = arr["move"] == names["N-S tram"]
    arr["stop_exit"][s] = 1
    arr["stop_x"][s] = st["N-S tram"]["x_m"]
    arr["stop_dwell"][s] = st["N-S tram"]["dwell_s"]
    n = arr["move"] == names["S-N tram"]
    lane = site.moves[names["S-N tram"]]["from"]
    arr["stop_x"][n] = site.lanes[lane]["len"] - st["S-N tram"]["x_from_stopline_m"]
    arr["stop_until"][n] = arr["t"][n] + rng.uniform(10.0, 60.0, int(n.sum()))
    return arr


def loop_rows(da, dn, how: str = LOOP_READING):
    """Simulated loop rows (uint8 [steps, loops]) from Sim.run's `any` and `now` outputs."""
    if how == "now":
        return dn
    if how == "any":
        return da
    if how != "latch":
        raise ValueError(how)
    prev = dn.copy()
    prev[1:] = dn[:-1]
    prev[:1] = 0
    return dn | (da & (1 - prev))


def write(name: str, obj: dict) -> Path:
    obj = {"check": name, "physics": trafficsim.VERSION, "date": time.strftime("%Y-%m-%d"),
           "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}", **obj}
    p = OUT / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=_np) + "\n", encoding="utf-8", newline="\n")
    return p


def _np(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o).__name__)
