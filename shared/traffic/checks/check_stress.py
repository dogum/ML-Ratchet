"""Check: vehicle ledger and no overlaps, in stress runs.

200 runs of 1 h each, seeds 0-199:
- even seeds: the Zurich geometry with every movement's demand drawn from 0-900 veh/h (often oversaturated),
  a random mix of cars, bikes, heavy vehicles and trams (p1: the default site with its east flare, the p1 classes,
  trams stopping at both platforms), and RANDOM signal commands (each group toggles at random
  intervals of 3-60 s, ignoring conflicts: this stresses the car-following, not the controller);
- odd seeds: a single lane with random approach length (60-400 m), box (5-40 m), exit length (20-200 m), speed
  limit (20-70 km/h), demand 200-2,400 veh/h and random toggling.

Written before the first run:
  TARGET: the ledger closes exactly (integers) at every substep of every run (the C core checks
  pushed = entered + queued + refused and entered = exited + present + lost after each substep, and latches a flag),
  lost = 0, and the smallest bumper gap seen in any run is >= 0 m.
"""
from __future__ import annotations

import numpy as np

from _common import trafficsim as ts, tram_stops, write
from trafficsim import sites

N_RUNS, T = 200, 3600


def random_cmds(rng, n, ng):
    out = np.zeros((n, ng), int)
    for g in range(ng):
        t, state = 0, int(rng.integers(2))
        while t < n:
            d = int(rng.integers(3, 61))
            out[t:t + d, g] = state
            state ^= 1
            t += d
    return out


def classes(rng):
    mix = {}
    for k, base in ts.P1_CLASSES.items():
        mix[k] = base
    return mix


def demand(rng, site, cls_mix, rate_max):
    arr = []
    for m, mv in enumerate(site.moves):
        q = rng.uniform(0, rate_max) / 3600
        if q <= 0:
            continue
        t = np.cumsum(rng.exponential(1 / q, int(q * T * 1.5) + 10))
        t = t[t < T]
        if "tram" in mv["name"]:
            kinds = np.full(len(t), ts.TRAM)
        else:
            kinds = rng.choice([ts.CAR, ts.BIKE, ts.HEAVY], size=len(t), p=[0.8, 0.12, 0.08])
        for k in np.unique(kinds):
            c = cls_mix[int(k)]
            sel = t[kinds == k]
            v0f = np.clip(rng.normal(c.v0f_mean, 0.1, len(sel)), 0.3, 1.3)
            arr.append(ts.arrivals(sel, m, c, v0f))
    return tram_stops(np.concatenate(arr), site, rng) if arr else np.zeros(0, ts.ARR_DTYPE)


def main():
    rows = []
    for seed in range(N_RUNS):
        rng = np.random.default_rng(seed)
        if seed % 2 == 0:
            site = sites.zurich()
            rate_max = 900
        else:
            site = sites.single_lane(l_in=rng.uniform(60, 400), box=rng.uniform(5, 40), l_out=rng.uniform(20, 200),
                                     vmax=rng.uniform(20, 70) / 3.6)
            rate_max = 2400
        sim = ts.Sim(site)
        sim.add_arrivals(demand(rng, site, classes(rng), rate_max))
        sim.run(random_cmds(rng, T, len(site.groups)), record_det=False)
        c = sim.counters()
        rows.append({"seed": seed, "site": site.name, "pushed": int(c["pushed"]), "exited": int(c["exited"]),
                     "present": int(c["present"]), "queued": int(c["queued"]), "refused": int(c["refused"]),
                     "lost": int(c["lost"]), "ledger_ok": bool(c["ledger_ok"] == 1), "min_gap_m": c["min_gap"],
                     "emergency_substeps": int(c["emergency"]), "forced_holds": int(c["forced"]), "feed_overflow_steps": sim.overflow})
    ledger = all(r["ledger_ok"] for r in rows) and all(r["lost"] == 0 for r in rows)
    mg = min(r["min_gap_m"] for r in rows)
    worst = sorted(rows, key=lambda r: r["min_gap_m"])[:5]
    out = {
        "runs": N_RUNS, "hours_each": T / 3600,
        "vehicles_pushed": int(sum(r["pushed"] for r in rows)),
        "vehicles_exited": int(sum(r["exited"] for r in rows)),
        "target": "ledger exact at every substep in every run; lost = 0; min bumper gap >= 0 m",
        "ledger_ok_runs": int(sum(r["ledger_ok"] for r in rows)),
        "lost_total": int(sum(r["lost"] for r in rows)),
        "refused_total": int(sum(r["refused"] for r in rows)),
        "min_gap_m": round(mg, 4),
        "runs_with_emergency_braking": int(sum(r["emergency_substeps"] > 0 for r in rows)),
        "emergency_substeps_total": int(sum(r["emergency_substeps"] for r in rows)),
        "feed_overflow_steps_total": int(sum(r["feed_overflow_steps"] for r in rows)),
        "forced_holds_total": int(sum(r["forced_holds"] for r in rows)),
        "runs_with_forced_holds": int(sum(r["forced_holds"] > 0 for r in rows)),
        "worst_runs": worst,
        "pass": bool(ledger and mg >= 0),
    }
    print(write("stress", out))
    for k in ["vehicles_pushed", "ledger_ok_runs", "lost_total", "refused_total", "min_gap_m",
              "runs_with_emergency_braking", "emergency_substeps_total", "forced_holds_total",
              "runs_with_forced_holds", "pass"]:
        print(f"  {k}: {out[k]}")
    print("  worst:", [(r["seed"], round(r["min_gap_m"], 3), r["emergency_substeps"]) for r in worst])


if __name__ == "__main__":
    main()
