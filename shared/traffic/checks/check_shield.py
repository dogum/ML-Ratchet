"""Check (guardrail 3): the stage controller's shield never shows conflicting greens or a short intergreen.

10^6 decision steps on the Zurich site with the January stage table, intergreens and minimum greens
(trafficdata/site_zurich.json): 50 runs x 20,000 s, seeds 0-49. Each second the "policy" is random: hold with
probability 0.6, else request one of the five stages at random. Tram calls switch on and off at random (mean 60 s).
Moderate random car demand (100-500 veh/h per movement) runs throughout.

The signal states are read back every second and audited in Python, independently of the C audit:
- conflicting greens: two groups with a plan intergreen between them both green in the same second;
- short intergreens: a group turns green less than ig(i, j) seconds after a conflicting group i left green;
- short greens: a green that ends before the group's minimum green.

Written before the first run:
  TARGET: 0 conflicting greens, 0 short intergreens and 0 short greens in 10^6 steps (Python and C audits).
  Also reported: the share of steps in which the shield changed the request.
"""
from __future__ import annotations

import ctypes as C

import numpy as np

from _common import trafficsim as ts, write
from trafficsim import sites

RUNS, STEPS = 50, 20_000


def main():
    site = sites.zurich()
    plan, names = sites.zurich_plan()
    ng = len(site.groups)
    ig = np.array([[plan.ig[i][j] for j in range(ng)] for i in range(ng)])
    ming = np.array([plan.min_green[g] for g in range(ng)])
    tot = {"steps": 0, "conflicts": 0, "short_ig": 0, "short_green": 0, "c_conflicts": 0, "c_ig": 0,
           "overrides": 0, "stage_changes": 0, "emergency": 0, "forced": 0, "min_gap": 1e9, "ledger_ok": True}
    for seed in range(RUNS):
        rng = np.random.default_rng(seed)
        sim = ts.Sim(site)
        car = ts.P1_CLASSES[ts.CAR]
        for m, mv in enumerate(site.moves):
            if "tram" in mv["name"]:
                continue
            q = rng.uniform(100, 500) / 3600
            t = np.cumsum(rng.exponential(1 / q, int(q * STEPS * 1.3) + 10))
            sim.add_arrivals(ts.arrivals(t[t < STEPS], m, car))
        Z = ts.TSStageState()
        Z.stage = Z.target = 0
        sig = np.zeros((STEPS, ng), np.int8)
        calls = 0
        for k in range(STEPS):
            for g in (10, 11):
                if rng.random() < 1 / 60:
                    calls ^= 1 << g
            req = -1 if rng.random() < 0.6 else int(rng.integers(plan.n_stages))
            before = Z.stage
            sim.L.tsx_stage_control(sim.ptr, C.byref(plan), C.byref(Z), req, calls)
            if not sim._feed(sim.time + 1.0):
                sim.overflow += 1
            sim.L.tsx_step(sim.ptr)
            sim.L.tsx_audit(sim.ptr, C.byref(plan), C.byref(Z))
            sim._drain()
            s, _ = sim.signals()
            sig[k] = s
            tot["stage_changes"] += int(Z.stage != before)
        G = sig == ts.GREEN
        # Python audit
        for i in range(ng):
            for j in range(ng):
                if i == j or ig[i, j] < 0:
                    continue
                if i < j:
                    tot["conflicts"] += int((G[:, i] & G[:, j]).sum())
                # intergreen: for each green onset of j, seconds since i's last green second
                on = np.flatnonzero(G[1:, j] & ~G[:-1, j]) + 1
                last_green_i = np.maximum.accumulate(np.where(G[:, i], np.arange(STEPS), -10 ** 9))
                for o in on:
                    lg = last_green_i[o - 1]
                    if lg > -10 ** 8 and (o - (lg + 1)) < ig[i, j]:
                        tot["short_ig"] += 1
        for g in range(ng):
            x = np.r_[0, G[:, g].astype(int), 0]
            e = np.flatnonzero(np.diff(x))
            dur = e[1::2] - e[::2]
            complete = (e[::2] > 0) & (e[1::2] < STEPS)
            tot["short_green"] += int((dur[complete] < ming[g]).sum())
        c = sim.counters()
        tot["steps"] += STEPS
        tot["c_conflicts"] += int(Z.conflicts)
        tot["c_ig"] += int(Z.ig_violations)
        tot["overrides"] += int(Z.overrides)
        tot["emergency"] += int(c["emergency"])
        tot["forced"] += int(c["forced"])
        tot["min_gap"] = min(tot["min_gap"], c["min_gap"])
        tot["ledger_ok"] &= c["ledger_ok"] == 1
    ok = tot["conflicts"] == 0 and tot["short_ig"] == 0 and tot["short_green"] == 0 and \
        tot["c_conflicts"] == 0 and tot["c_ig"] == 0
    out = {
        "scenario": f"Zurich, January stage table ({', '.join(names)}); {RUNS} runs x {STEPS} s of random stage "
                    "requests (hold p 0.6) and random tram calls; car demand 100-500 veh/h per movement",
        "target": "0 conflicting greens, 0 short intergreens, 0 short greens (Python and C audits)",
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in tot.items()},
        "override_share": round(tot["overrides"] / tot["steps"], 4),
        "pass": bool(ok),
    }
    print(write("shield", out))
    for k, v in out.items():
        if k not in ("scenario", "target", "check"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
