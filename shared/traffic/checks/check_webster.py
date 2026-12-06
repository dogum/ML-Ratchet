"""Check: mean control delay under fixed-time control with random arrivals, against Webster's (1958) formula.

    d = C (1 - lam)^2 / (2 (1 - lam x)) + x^2 / (2 q (1 - x)) - 0.65 (C / q^2)^(1/3) x^(2 + 5 lam)

Scenario: one 50 km/h lane, fixed cycle C = 60 s, green command 30 s (29 s green + 3 s amber after a 1 s red-amber).
Poisson arrivals at the upstream end for 4 h; vehicles arriving in the first and last 15 minutes are not scored.
Five seeds per demand level. The lane's capacity comes from the simulator itself, not from the formula: a saturated
run measures departures per cycle, and lam = (departures per cycle x saturation headway) / C, with the saturation
headway from check_discharge's scenario (same lane, same car).

Delay in the simulator: travel time from scheduled arrival to leaving the exit lane, minus the lone-vehicle
free-flow time (so it includes slowing down, waiting, starting up and any wait to enter the lane).

Written before the first run:
  TARGET: at v/c 0.30, 0.50, 0.70 and 0.85, the five-seed mean delay within 20 % of Webster's.
  Report (not pass/fail) v/c 0.90, 0.95 and 1.00, where Webster's random term blows up.
"""
from __future__ import annotations

import json

import numpy as np

from _common import HERE, trafficsim as ts, write
from trafficsim import sites

C_CYCLE, G_CMD, HOURS, WARM = 60, 30, 4.0, 900.0
SEEDS = [1, 2, 3, 4, 5]
SCORED = [0.30, 0.50, 0.70, 0.85]
REPORTED = [0.90, 0.95, 1.00]
TOL = 0.20


def cmds(n):
    k = np.arange(n)
    return ((k % C_CYCLE) < G_CMD).astype(int)[:, None]


def webster(C, lam, x, q):
    return C * (1 - lam) ** 2 / (2 * (1 - lam * x)) + x ** 2 / (2 * q * (1 - x)) - \
        0.65 * (C / q ** 2) ** (1 / 3) * x ** (2 + 5 * lam)


def capacity(site, car):
    """Departures per cycle when the queue never empties (steady state, cycles 5-40)."""
    sim = ts.Sim(site)
    n = 45 * C_CYCLE
    sim.add_arrivals(ts.arrivals(np.arange(0, n, 1.0), 0, car))      # 3,600 veh/h offered
    _, _, sg = sim.run(cmds(n), record_sig=True)
    t = np.sort(sim.records()["t_stopline"])
    per_cycle = [np.sum((t >= c * C_CYCLE) & (t < (c + 1) * C_CYCLE)) for c in range(5, 40)]
    green = int((sg[:C_CYCLE, 0] == ts.GREEN).sum())
    return float(np.mean(per_cycle)), float(np.std(per_cycle)), green


def run(site, car, q, seed):
    rng = np.random.default_rng(seed)
    T = HOURS * 3600
    gaps = rng.exponential(1 / q, int(q * T * 1.2) + 100)
    t = np.cumsum(gaps)
    t = t[t < T]
    sim = ts.Sim(site)
    sim.add_arrivals(ts.arrivals(t, 0, car))
    sim.run(cmds(int(T + 600)))
    r = sim.records()
    d = sim.delays()
    keep = (r["t_arr"] >= WARM) & (r["t_arr"] < T - WARM)
    c = sim.counters()
    return float(d[keep].mean()), int(keep.sum()), c


def main():
    site = sites.single_lane()
    car = ts.P0_CLASSES[ts.CAR]
    h_sat = json.loads((HERE / "discharge.json").read_text())["sim_saturation_headway_s"]
    s = 1 / h_sat                                     # veh/s
    n_cyc, n_sd, green = capacity(site, car)
    g_eff = n_cyc / s
    lam = g_eff / C_CYCLE
    cap = s * lam                                     # veh/s
    rows = []
    ok = True
    for x in SCORED + REPORTED:
        q = x * cap
        res = [run(site, car, q, sd) for sd in SEEDS]
        d_sim = float(np.mean([r[0] for r in res]))
        d_sd = float(np.std([r[0] for r in res]))
        d_web = float(webster(C_CYCLE, lam, x, q)) if x < 1 else float("inf")
        rel = d_sim / d_web - 1 if np.isfinite(d_web) else None
        scored = x in SCORED
        passed = (abs(rel) <= TOL) if scored else None
        ok &= bool(passed) if scored else True
        rows.append({"v_c": x, "q_veh_h": round(q * 3600, 1), "sim_delay_s": round(d_sim, 2),
                     "sim_delay_sd_over_seeds_s": round(d_sd, 2),
                     "webster_delay_s": round(d_web, 2) if np.isfinite(d_web) else None,
                     "rel_diff": None if rel is None else round(rel, 4), "scored": scored, "pass": passed,
                     "vehicles_scored": int(sum(r[1] for r in res)),
                     "ledger_ok": all(r[2]["ledger_ok"] == 1 for r in res),
                     "min_gap_m": round(min(r[2]["min_gap"] for r in res), 3)})
        print(f"x {x:.2f}: sim {d_sim:6.2f} s (sd {d_sd:.2f})  webster {d_web:6.2f} s  "
              f"{'' if rel is None else f'{rel:+.1%}'}")
    out = {
        "scenario": f"single 50 km/h lane, fixed time C {C_CYCLE} s, green {green} s; Poisson arrivals, "
                    f"{HOURS:.0f} h x {len(SEEDS)} seeds per level; first and last {WARM / 60:.0f} min not scored",
        "target": f"|sim/Webster - 1| <= {TOL:.0%} at v/c {SCORED}; {REPORTED} reported only",
        "saturation_headway_s": h_sat, "saturation_flow_veh_h": round(s * 3600, 1),
        "departures_per_cycle_saturated": round(n_cyc, 3), "departures_per_cycle_sd": round(n_sd, 3),
        "effective_green_s": round(g_eff, 2), "lambda": round(lam, 4), "capacity_veh_h": round(cap * 3600, 1),
        "rows": rows, "pass": bool(ok),
    }
    print(write("webster", out))


if __name__ == "__main__":
    main()
