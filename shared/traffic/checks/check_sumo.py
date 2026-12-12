"""Check (external reference): the same single-lane scenarios in Eclipse SUMO with its IDM car-following model.

SUMO 1.29.0 (pip `eclipse-sumo`, installed into shared/traffic/work/sumoenv; EPL-2.0) runs independently of
trafficsim.h. Network: a 300 m approach, a signalised junction, a 115 m exit (TrafficSim: 300 m + 15 m box + 100 m).
Vehicle: IDM with TrafficSim's car class (p0.2: accel 1.0; p1: P1_CLASSES, the fitted accel; decel 1.5, tau 1.0 s,
minGap 2.0 m, length 4.5 m, 13.89 m/s, sigma 0, no speed deviation, delta 4), step 0.1 s, emergencyDecel 9.
Signal: TrafficSim's fixed-time cycle as SUMO phases: red-amber 1 s, green 29 s, amber 3 s, red 27 s (C = 60 s).

1. Discharge: 40 cars queued during a 120 s red, then green. Saturation flow from the stop-line crossing times of
   cars 5-30 (an instantInductionLoop at the stop line).
2. Delay: Poisson arrivals at v/c 0.30, 0.50, 0.70 and 0.85 (v/c relative to TrafficSim's measured capacity in
   check_webster), 5 seeds x 4 h. The same arrival lists go to both simulators. SUMO delay = timeLoss + departDelay
   from tripinfo; TrafficSim delay as in check_webster. Vehicles arriving in the first and last 15 min not scored.

Written before the first run:
  TARGET: saturation flow within 5 % of SUMO's; five-seed mean delay within 15 % of SUMO's at each v/c.
  SUMO's own rules differ in places (its amber decision uses the vehicle's decel; its junction has internal lanes),
  so a few per cent is expected.
"""
from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from _common import HERE, trafficsim as ts, write
from trafficsim import sites

WORK = HERE.parent / "work" / "sumo"
SUMO_ENV = HERE.parent / "work" / "sumoenv"
TOL_FLOW, TOL_DELAY = 0.05, 0.15
LEVELS, SEEDS, HOURS, WARM = [0.30, 0.50, 0.70, 0.85], [1, 2, 3, 4, 5], 4.0, 900.0
V0 = 50 / 3.6


def sumo_bin(name):
    import glob
    hits = glob.glob(str(SUMO_ENV / "Lib" / "site-packages" / "sumo" / "bin" / f"{name}.exe")) + \
        glob.glob(str(SUMO_ENV / "lib" / "python*" / "site-packages" / "sumo" / "bin" / name))
    if not hits:
        raise SystemExit(f"SUMO not found under {SUMO_ENV}: python -m venv {SUMO_ENV} && "
                         f"{SUMO_ENV}/Scripts/python -m pip install eclipse-sumo==1.29.0")
    return hits[0]


def build_net():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "n.nod.xml").write_text(
        '<nodes>\n <node id="a" x="0" y="0"/>\n <node id="j" x="300" y="0" type="traffic_light"/>\n'
        ' <node id="b" x="415" y="0"/>\n</nodes>\n')
    (WORK / "n.edg.xml").write_text(
        f'<edges>\n <edge id="in" from="a" to="j" numLanes="1" speed="{V0}"/>\n'
        f' <edge id="out" from="j" to="b" numLanes="1" speed="{V0}"/>\n</edges>\n')
    subprocess.run([sumo_bin("netconvert"), "-n", "n.nod.xml", "-e", "n.edg.xml", "-o", "n.net.xml",
                    "--no-turnarounds", "--tls.default-type", "static"], check=True, cwd=WORK, capture_output=True)


def additional(tl_phases):
    ph = "\n".join(f'  <phase duration="{d}" state="{s}"/>' for d, s in tl_phases)
    return (f'<additional>\n <tlLogic id="j" type="static" programID="p" offset="0">\n{ph}\n </tlLogic>\n'
            ' <instantInductionLoop id="stop" lane="in_0" pos="299.5" file="loop.xml"/>\n</additional>\n')


def vtype():
    c = ts.P1_CLASSES[ts.CAR]
    return (f'<vType id="car" carFollowModel="IDM" accel="{c.a}" decel="{c.b}" emergencyDecel="9" tau="{c.T}" '
            f'minGap="{c.s0}" length="{c.len}" maxSpeed="13.89" sigma="0" speedFactor="1" speedDev="0" delta="4"/>')


def run_sumo(depart, phases, end, tag):
    rou = WORK / f"{tag}.rou.xml"
    lines = ['<routes>', ' ' + vtype(), ' <route id="r" edges="in out"/>']
    for i, t in enumerate(depart):
        lines.append(f' <vehicle id="v{i}" type="car" route="r" depart="{t:.3f}" departSpeed="desired" '
                     'departLane="0"/>')
    lines.append('</routes>')
    rou.write_text("\n".join(lines) + "\n")
    (WORK / f"{tag}.add.xml").write_text(additional(phases).replace('file="loop.xml"', f'file="{tag}.loop.xml"'))
    subprocess.run([sumo_bin("sumo"), "-n", "n.net.xml", "-r", rou.name, "-a", f"{tag}.add.xml",
                    "--step-length", "0.1", "--end", str(end), "--tripinfo-output", f"{tag}.trip.xml",
                    "--no-step-log", "--no-warnings", "--time-to-teleport", "-1", "--seed", "1"],
                   check=True, cwd=WORK, capture_output=True)
    trips = ET.parse(WORK / f"{tag}.trip.xml").getroot()
    rows = [(int(x.get("id")[1:]), float(x.get("timeLoss")) + float(x.get("departDelay"))) for x in trips]
    loop = ET.parse(WORK / f"{tag}.loop.xml").getroot()
    enter = sorted(float(x.get("time")) for x in loop if x.get("state") == "enter")
    return dict(rows), np.array(enter)


def main():
    build_net()
    site = sites.single_lane()
    car = ts.P1_CLASSES[ts.CAR]
    # 1. discharge
    N, T_RED = 40, 120
    dep = np.arange(N) * 2.0
    _, enter = run_sumo(dep, [(T_RED, "r"), (1, "u"), (400, "G")], 600, "discharge")
    h_sumo = np.diff(enter)[4:30].mean()
    h_ts = json.loads((HERE / "discharge.json").read_text())["sim_saturation_headway_s"]
    flow_err = (1 / h_ts) / (1 / h_sumo) - 1
    # 2. delay at fixed time
    web = json.loads((HERE / "webster.json").read_text())
    cap = web["capacity_veh_h"] / 3600
    phases = [(1, "u"), (29, "G"), (3, "y"), (27, "r")]
    cmd_period = lambda n: ((np.arange(n) % 60) < 30).astype(int)[:, None]  # noqa: E731
    rows = []
    ok = abs(flow_err) <= TOL_FLOW
    T = HOURS * 3600
    for x in LEVELS:
        d_s, d_t = [], []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            q = x * cap
            t = np.cumsum(rng.exponential(1 / q, int(q * T * 1.2) + 100))
            t = t[t < T]
            delays, _ = run_sumo(t, phases, T + 900, f"d{x:.2f}_{sd}")
            keep = [i for i, tt in enumerate(t) if WARM <= tt < T - WARM and i in delays]
            d_s.append(np.mean([delays[i] for i in keep]))
            sim = ts.Sim(site)
            sim.add_arrivals(ts.arrivals(t, 0, car))
            sim.run(cmd_period(int(T + 600)))
            r, dd = sim.records(), sim.delays()
            k = (r["t_arr"] >= WARM) & (r["t_arr"] < T - WARM)
            d_t.append(dd[k].mean())
        ms, mt = float(np.mean(d_s)), float(np.mean(d_t))
        rel = mt / ms - 1
        ok &= abs(rel) <= TOL_DELAY
        rows.append({"v_c": x, "sumo_delay_s": round(ms, 2), "trafficsim_delay_s": round(mt, 2),
                     "rel_diff": round(rel, 4), "pass": bool(abs(rel) <= TOL_DELAY),
                     "per_seed_sumo": [round(float(v), 2) for v in d_s],
                     "per_seed_trafficsim": [round(float(v), 2) for v in d_t]})
        print(f"x {x:.2f}: SUMO {ms:6.2f} s  TrafficSim {mt:6.2f} s  {rel:+.1%}")
    out = {
        "reference": "Eclipse SUMO 1.29.0 (pip eclipse-sumo), carFollowModel IDM, step 0.1 s",
        "target": f"saturation flow within {TOL_FLOW:.0%}; mean delay within {TOL_DELAY:.0%} at v/c {LEVELS}",
        "discharge": {"sumo_saturation_flow_veh_h": round(3600 / h_sumo, 1),
                      "trafficsim_saturation_flow_veh_h": round(3600 / h_ts, 1), "rel_diff": round(flow_err, 4),
                      "sumo_headways_s": [round(float(h), 3) for h in np.diff(enter)[:30]]},
        "delay": rows, "seeds": SEEDS, "hours_each": HOURS, "pass": bool(ok),
    }
    print(write("sumo", out))
    print("  discharge:", out["discharge"]["sumo_saturation_flow_veh_h"], "vs",
          out["discharge"]["trafficsim_saturation_flow_veh_h"], f"{flow_err:+.1%}", "| pass:", out["pass"])


if __name__ == "__main__":
    main()
