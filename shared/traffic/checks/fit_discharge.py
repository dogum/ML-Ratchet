"""p1: fit the east approach's flare length and the car class's IDM acceleration to January's queue discharge.

The criterion is written before the sweep and is not the twin test's score.

Criterion 2 (paired; written 10 Dec 2026 before the p1m sweep). Criterion 1 (below) compared each source's profile
on the cycles where that source showed a queue, so it could not see how often the simulator queues: its best
candidates (flare 20-30 m, a = 2.0) put a queue over d5 in 64-124 cycles against 2,004 logged, and still scored
best. Criterion 2 compares the two sources on the same replayed cycles: the cycles where the logged d5 showed a
queue, and those where the simulated d5 did. It is the sum, over both selections and both profiles (west-exit
onsets per s, d5 occupancy), of the squared differences over 2 s bins from 0 to 23 s. A simulator that queues
too rarely misses the logged queues in the first selection; one that queues too often shows queues the log does not
in the second.
Edge rule (written 10 Dec 2026, with 13 of the 20 p1m candidates scored, before the rest): if the winner lies on the
edge of the grid, the sweep is extended one step along that axis (flare -10 m is impossible, so only a and the
far flare edge extend) and the extra candidates are scored the same way; the winner is taken over all of them.
Correction (written after the 19th candidate, flare 40 m a 2.0, took the lead): the far flare edge cannot extend
either. d5 lies 43-45 m up the east approach and must stay on its single-lane section (sites.zurich asserts
flare < 43 m), so 40 m is the last step of 10 m the geometry allows. Only the a axis can extend. After 20 candidates the winner was flare 0 m, a 2.5 m/s2: on the a edge, so a = 3.0
was added at every flare (`--extend --accs 3.0`). Flare 0 m, a 3.0 then won (2.179 against 2.292): on the edge
again. Written before the next run: the a axis extends in steps of 0.5 m/s2 while its winner is on the edge, up to
4.0 m/s2 and no further (about 0.4 g, the top of what ordinary cars do from rest); a winner at 4.0 is reported as
at the bound. T stays 1.0 s throughout, so a also absorbs any headway error (the early probe tried T 0.8 s).
a 3.5 won (2.018; hard braking 4,454 substeps against 805 at a 3.0), so a 4.0, the last step, was added.
a 4.0 scored 2.089: the winner, flare 0 m and a 3.5, is interior and passes the twin.
Gate rule (written 10 Dec 2026, after flare 0 m a 3.5 was frozen and failed three single-lane checks, and after
scratch runs showed every a >= 2.0 failing the Webster and SUMO checks; written before the a 1.5 checks ran): a
physics candidate must pass the twin and every check (discharge, Webster, SUMO, stress, shield, determinism), whose
targets were all written before p1. p1 is the best-ranked candidate under criterion 2 that passes them all.
The checks for each a: rungs/gate_a<a>__<check>.json (the single-lane checks depend on the car alone).
Outcome: a 1.5 failed Webster and SUMO too, so only a 1.0 passes them. At a 1.0, flare 40 m (3.478) fails the twin
(d5 occupancy) and flare 30 m (3.845) passes it and every check: p1. The summary's "gate" entry records this.

Criterion 1 (first two sweeps, p1g-any and p1k): For each candidate the twin replay runs
(January only) and records `discharge_diagnostic`: per second from -3 to 24 s around each east->west green start,
the mean west-exit onsets (d9 + d10) and d5 occupancy, over cycles whose last 5 s of red had d5 occupied >= 3 s, the
queue judged on each source's own d5. The criterion is the sum over 2 s bins from 0 to 23 s of the squared
difference, simulated minus logged, of both profiles (west onsets per s, and d5 occupancy). It measures how soon a
queue over d5 starts to move and how fast it drains, given that there is one. Smaller is better.

Usage: python fit_discharge.py --tag p1m [--flares 0 10 20 30 40] [--accs 1.0 1.5 2.0 2.5]
Writes rungs/fit_discharge__<tag>.json and one twin record per candidate (rungs/twin_january__fit-...-<tag>).
The first sweep (p1g physics, loops read p0's way) is kept as fit_discharge__p1g-any.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import numpy as np

from _common import HERE, write


def _sse(r: dict, s: dict, m) -> dict:
    out = {}
    for key in ("west_onsets_per_s", "d5_occupied"):
        a = np.array(r[key])[m].reshape(-1, 2).mean(1)
        b = np.array(s[key])[m].reshape(-1, 2).mean(1)
        out[key] = round(float(((b - a) ** 2).sum()), 4)
    return out


def criterion(diag: dict) -> dict:
    """Criterion 2 (paired), with criterion 1 (each source on its own queued cycles) alongside for the log."""
    sec = np.array(diag["seconds"])
    m = (sec >= 0) & (sec < 24)
    rq, sq = diag["real_queued"], diag["sim_queued"]
    on_real, on_sim = _sse(rq["real"], rq["sim"], m), _sse(sq["real"], sq["sim"], m)
    own = _sse(rq["real"], sq["sim"], m)
    return {"total": round(sum(on_real.values()) + sum(on_sim.values()), 4),
            "on_logged_queues": on_real, "on_simulated_queues": on_sim,
            "criterion1_total": round(sum(own.values()), 4),
            "queued_cycles_real_sim": [rq["real"]["cycles"], sq["sim"]["cycles"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="names this sweep's records")
    ap.add_argument("--extend", action="store_true", help="edge rule: add these candidates to the tag's sweep")
    ap.add_argument("--flares", type=float, nargs="+", default=[0.0, 10.0, 20.0, 30.0, 40.0])
    ap.add_argument("--accs", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5])
    args = ap.parse_args()
    rows = []
    if args.extend:
        rows = json.loads((HERE / "rungs" / f"fit_discharge__{args.tag}.json").read_text(encoding="utf-8"))["rows"]
    for fl in args.flares:
        for a in args.accs:
            label = f"fit-flare{fl:g}-a{a:g}-{args.tag}"
            subprocess.run([sys.executable, "-X", "utf8", str(HERE / "twin_january.py"), "--label", label,
                            "--east-flare", str(fl), "--car-a", str(a)], check=True, capture_output=True)
            j = json.loads((HERE / "rungs" / f"twin_january__{label}.json").read_text(encoding="utf-8"))
            c = criterion(j["discharge_diagnostic"])
            rows.append({"flare_m": fl, "car_a": a, **c, "emergency_substeps": j["emergency"],
                         "min_gap": j["min_gap"], "forced": j["forced"]})
            print(rows[-1], flush=True)
    best = min(rows, key=lambda r: r["total"])
    out = {"what": __doc__.strip().splitlines()[0], "criterion": "see the module docstring", "tag": args.tag,
           "loop_reading": j["rebuild_options"]["loop"], "rows": rows, "best": best,
           "edge_rule_extension": args.extend}
    print("best:", best)
    print(write(f"rungs/fit_discharge__{args.tag}", out))


if __name__ == "__main__":
    main()
