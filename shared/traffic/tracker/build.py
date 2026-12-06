"""Build the data files behind the SignalPilot tracker dashboard (a claude.ai artifact).

Reads the committed check results in shared/traffic/checks/ and trafficdata/site_zurich.json, plus the plan below
(the spec's work, in order, with its status), and writes one JSON file per dataset to shared/traffic/work/tracker/.
Each file is {"rows": [...], "meta": [...]}; meta carries this script, so a reader can see how every number was made.
Only aggregates go out: no raw Zurich rows (licence: In Copyright - Non-Commercial Use Permitted).

Update PLAN and DECISIONS by hand as work moves, rerun, and re-upload the files.

    python shared/traffic/tracker/build.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAFFIC = HERE.parent
CHECKS = TRAFFIC / "checks"
OUT = TRAFFIC / "work" / "tracker"
AS_OF = "2026-12-06"

# status: done | partial | failing | not started | owner (waiting on the owner) | later (spec: "If it works")
PLAN = [
    # stage, item, spec section, status, detail, where
    (1, "Spec and backlog entry", "Backlog entry", "done",
     "Spec copied verbatim; backlog entry in-progress", "docs/signalpilot-spec.md"),
    (1, "Licence of every source recorded", "Step 0", "done",
     "Zurich: In Copyright, non-commercial (not redistributed). Hamburg CC BY 4.0. Brockton CC BY 4.0",
     "trafficdata/SOURCES.md"),
    (1, "Stage table, intergreens and minimum greens from January", "Step 0", "done",
     "5 stages, 70 intergreens, minimum greens 5-14 s, median cycle 48 s", "trafficdata/site_zurich.json"),
    (1, "Detector map", "Step 0", "done",
     "d1-d10 placed; west car approach has no loop; south loops see trams only", "trafficdata/GATE.md"),
    (1, "splits.json frozen", "Step 0", "done",
     "January dev (31 days), February exam (28 days), sha256 per file, bank seed ranges reserved",
     "trafficdata/splits.json"),
    (1, "Out-of-site exam chosen", "Step 0", "done",
     "Choice: none. Hamburg is 31.5 GB with no loop positions; Brockton has no phase/detector assignments. "
     "The owner can reverse this before training", "trafficdata/GATE.md"),
    (2, "C core: IDM, signals, amber rule, loops, stage shield", "TrafficSim v1", "done",
     "trafficsim.h, physics p0.1; a full January runs in 22 s on one core", "trafficsim/trafficsim.h"),
    (2, "Python harness", "TrafficSim v1", "done", "ctypes (cffi not installed)", "trafficsim/__init__.py"),
    (2, "Ledger and no-overlap stress runs", "Checks", "done",
     "200 runs, 354,487 vehicles, ledger exact, min gap 0.005 m", "checks/stress.json"),
    (2, "Queue discharge vs the exact IDM ODE", "Checks", "done", "1,633.5 vs 1,646.8 veh/h (-0.8 %)",
     "checks/discharge.json"),
    (2, "Webster delay, v/c 0.30-0.85", "Checks", "done", "Within 6.1 % at every level", "checks/webster.json"),
    (2, "SUMO cross-check, single lane", "Checks", "done", "Flow -2.3 %, delay within 2.4 %", "checks/sumo.json"),
    (2, "SUMO cross-check, full intersection", "Checks", "not started", "", ""),
    (2, "Shield: 10^6 random-action steps", "Guardrails", "done",
     "0 conflicting greens, 0 short intergreens, 0 short greens", "checks/shield.json"),
    (2, "Determinism: Windows and Linux", "Checks", "done",
     "MSVC /O2 and /Od, gcc -O2 and -O0, Python harness: same sha256", "checks/determinism.json"),
    (2, "Determinism: macOS and browser", "Checks", "not started",
     "No Mac here; a GitHub Actions macOS runner can do it. Browser after the emscripten build", ""),
    (3, "Twin test on January", "The twin test", "failing",
     "Fails on p0 and p0.1: east approach about 3x too congested, south tram loops see cars, west exit lanes reversed",
     "checks/twin_january__trafficsim-physics-p0.1.json"),
    (3, "p1 geometry: south leg split, east flare, lane shares", "TrafficSim v1 (p1)", "not started", "",
     "P1_PLAN.md"),
    (3, "p1 driver behaviour: discharge, start-up loss, speeds, bikes", "TrafficSim v1 (p1)", "not started", "",
     "P1_PLAN.md"),
    (3, "Twin test passes (p1 or p2)", "Done when", "not started", "Training waits for this", ""),
    (4, "Demand generator: g1 Poisson, g2 platoons, g3 detector faults", "SignalPilot v1", "not started",
     "Ranges set on January only", ""),
    (4, "Banks: train1, sel1, val1", "The ratchet", "not started", "Seeds 1000+, 7000+, 9000+ reserved",
     "trafficdata/splits.json"),
    (4, "Baselines: actuated (tuned on January), fixed time, max-pressure, equal splits, logged replay",
     "The exam", "not started", "", ""),
    (4, "Clairvoyant tripwire (rolling-horizon search)", "The ratchet", "not started", "", ""),
    (5, "PufferLib env, pinned commit", "TrafficSim v1", "not started",
     "signalpilot.h, binding.c, config, link script", "puffer/signalpilot/"),
    (5, "GPU ready: RTX 3080 via WSL Ubuntu 24.04", "Hardware", "partial",
     "Owner chose the local 3080 (6 Dec 2026); visible in WSL; PufferLib not installed yet", ""),
    (5, "Rungs: r1 defaults, observation and reward rungs, one Protein sweep", "The ratchet", "not started", "", ""),
    (5, "Dev gate on January: beat logged timing and actuated; p95 wait margin", "The ratchet", "not started",
     "", ""),
    (6, "Scaffold models/signalpilot, model.yaml, ratchet.yaml ladder", "SignalPilot v1", "not started", "", ""),
    (6, "numpy export (at most 50 k weights) and checkpoint parity", "Guardrails", "not started", "", ""),
    (6, "Card and lab page", "Done when", "not started", "", ""),
    (6, "ml-audit information-boundary check", "Guardrails", "not started", "", ""),
    (7, "Browser build (emscripten, at most 300 KB gzipped) and parity", "TrafficSim v1", "not started", "", ""),
    (7, "\"Run the lights\" instrument and live scoreboard", "Done when", "owner",
     "The licence bars replaying a real Zurich morning: ask the authors, or replay a simulated one", ""),
    (8, "February exam, once: 7 arms, day-block bootstrap", "The exam", "owner",
     "After the release choice is committed, with the owner's go-ahead", ""),
    (8, "Out-of-site exam", "The exam", "owner", "None unless Hamburg (or Brockton) passes a gate before training",
     ""),
    (9, "The corridor: Hamburg, multi-agent", "If it works", "later", "", ""),
    (9, "Fuel and emissions via RoadSim", "If it works", "later", "", ""),
    (9, "SignalDetective, graded on Brockton", "If it works", "later", "", ""),
]
STAGES = {1: "Data gate", 2: "Simulator and checks", 3: "Twin test and p1", 4: "Demand, banks, baselines",
          5: "Env and training", 6: "Model, export, lab", 7: "Browser and site", 8: "Exam", 9: "Later"}

DECISIONS = [
    ("GPU for training", "decided", "This PC's RTX 3080, through WSL Ubuntu 24.04", "2026-12-06"),
    ("Download Hamburg (31.5 GB) to look for an out-of-site exam", "open",
     "Must be decided before the first training run; 343 GB free on C:", ""),
    ("Brockton (near Boston): ask for its phase/detector assignments?", "open",
     "Without them it cannot be a site. The spec's later SignalDetective could recover them", ""),
    ("Zurich licence and the site instrument", "open",
     "Ask the ETH authors for permission, or replay a simulated morning calibrated on January", ""),
    ("Merge PR 41 (stage 1 foundation)", "open", "CI green; later work can stack on main", ""),
    ("February exam go-ahead", "later", "Only after the release choice is committed", ""),
]


def j(name):
    return json.loads((CHECKS / name).read_text(encoding="utf-8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text(encoding="utf-8")
    meta = lambda *inputs: [{"label": "build.py", "value": code, "type": "code", "lang": "python"},  # noqa: E731
                            {"label": "Input", "value": ", ".join(inputs)}, {"label": "As of", "value": AS_OF}]
    files = {}

    files["plan"] = ([{"order": i + 1, "stage": s, "stage_name": STAGES[s], "item": it, "spec_section": sec,
                       "status": st, "detail": det, "where": wh}
                      for i, (s, it, sec, st, det, wh) in enumerate(PLAN)], meta("PLAN in build.py"))
    files["decisions"] = ([{"decision": d, "status": s, "detail": det, "date": dt} for d, s, det, dt in DECISIONS],
                          meta("DECISIONS in build.py"))

    dis, web, sumo, st, sh, de = (j("discharge.json"), j("webster.json"), j("sumo.json"), j("stress.json"),
                                  j("shield.json"), j("determinism.json"))
    hashes = set(de["builds"].values())
    files["checks"] = ([
        {"check": "Queue discharge vs exact IDM ODE", "target": dis["target"], "status": "pass" if dis["pass"] else "fail",
         "result": f"{dis['sim_saturation_flow_veh_h']:,} vs {dis['ref_saturation_flow_veh_h']:,} veh/h "
                   f"({(dis['sim_saturation_flow_veh_h'] / dis['ref_saturation_flow_veh_h'] - 1) * 100:+.1f} %)", "physics": dis["physics"]},
        {"check": "Webster delay", "target": web["target"], "status": "pass" if web["pass"] else "fail",
         "result": ", ".join(f"{r['rel_diff'] * 100:+.1f} %" for r in web["rows"] if r["scored"]) + " at v/c 0.30-0.85",
         "physics": web["physics"]},
        {"check": "SUMO 1.29, single lane", "target": sumo["target"], "status": "pass" if sumo["pass"] else "fail",
         "result": f"flow {sumo['discharge']['rel_diff'] * 100:+.1f} %; delay "
                   f"{min(r['rel_diff'] for r in sumo['delay']) * 100:+.1f} % to "
                   f"{max(r['rel_diff'] for r in sumo['delay']) * 100:+.1f} %", "physics": sumo["physics"]},
        {"check": "Ledger and overlaps (stress)", "target": st["target"], "status": "pass" if st["pass"] else "fail",
         "result": f"{st['runs']} runs, {st['vehicles_pushed']:,} vehicles; ledger {st['ledger_ok_runs']}/{st['runs']}; "
                   f"min gap {st['min_gap_m']} m", "physics": st["physics"]},
        {"check": "Shield, 10^6 random steps", "target": sh["target"], "status": "pass" if sh["pass"] else "fail",
         "result": f"{sh['conflicts']} conflicts, {sh['short_ig']} short intergreens, {sh['short_green']} short greens",
         "physics": sh["physics"]},
        {"check": "Determinism, Windows and Linux", "target": de["target"], "status": "pass" if de["pass"] else "fail",
         "result": f"{len(de['builds'])} builds, {len(hashes)} hash ({next(iter(hashes))[:8]}...)",
         "physics": de["physics"]},
        {"check": "SUMO, full intersection", "target": "delay and discharge within stated tolerances, N seeds",
         "status": "not run", "result": "", "physics": ""},
        {"check": "Determinism, macOS and browser", "target": "identical detector trace", "status": "not run",
         "result": "", "physics": ""},
    ], meta("discharge.json", "webster.json", "sumo.json", "stress.json", "shield.json", "determinism.json"))

    sumo_by = {r["v_c"]: r["sumo_delay_s"] for r in sumo["delay"]}
    files["webster"] = ([{"v_c": r["v_c"], "trafficsim_delay_s": r["sim_delay_s"],
                          "webster_delay_s": r.get("webster_delay_s"), "sumo_delay_s": sumo_by.get(r["v_c"]),
                          "scored": r["scored"]} for r in web["rows"]], meta("webster.json", "sumo.json"))
    files["discharge"] = ([{"car": i + 2, "trafficsim_s": a, "exact_ode_s": b, "sumo_s": c}
                           for i, (a, b, c) in enumerate(zip(dis["headways_sim_s"], dis["headways_ref_s"],
                                                             sumo["discharge"]["sumo_headways_s"]))],
                          meta("discharge.json", "sumo.json"))

    p0, p1 = j("twin_january__trafficsim-physics-p0.json"), j("twin_january__trafficsim-physics-p0.1.json")
    site = json.loads((TRAFFIC / "trafficdata" / "site_zurich.json").read_text(encoding="utf-8"))
    det_rows, hour_rows = [], []
    for d, r in p1["detectors"].items():
        sd = site["detectors"][d]
        det_rows.append({"detector": d, "role": r["role"], "where": sd["lane"], "distance_m": sd["distance_m"],
                         "real_pulses_h": r["pulses_per_h_real"], "sim_pulses_h": r["pulses_per_h_sim"],
                         "real_occupancy": r["occupancy_real"], "sim_occupancy": r["occupancy_sim"],
                         "sim_occupancy_p0": p0["detectors"][d]["occupancy_sim"],
                         "count_error": r["median_rel_err_count"], "count_tol": r["tol_count"],
                         "count_pass": r["pass_count"], "occupancy_error": r["median_rel_err_occupancy"],
                         "occupancy_tol": r["tol_occupancy"], "occupancy_pass": r["pass_occupancy"]})
        for h, v in sorted(r["by_hour"].items(), key=lambda kv: int(kv[0])):
            hour_rows.append({"detector": d, "hour": int(h), "real_pulses_h": v[0], "sim_pulses_h": v[1],
                              "real_occupancy": v[2], "sim_occupancy": v[3]})
    files["twin_detectors"] = (det_rows, meta("twin_january__trafficsim-physics-p0.1.json (p0 for sim_occupancy_p0)",
                                              "trafficdata/site_zurich.json"))
    files["twin_hourly"] = (hour_rows, meta("twin_january__trafficsim-physics-p0.1.json"))
    names = {"arrivals_on_green": "Arrivals on green", "green_occupancy_ratio": "Green occupancy ratio",
             "split_failure_share": "Split failures"}
    files["twin_atspm"] = ([{"group": g, "loop": a["loop"], "measure": names[m], "real": a[m]["real_mean"],
                             "sim": a[m]["sim_mean"], "worst_hour_diff": a[m]["worst_hour_abs_diff"],
                             "tol": a[m]["tol"], "pass": a[m]["pass"]}
                            for g, a in p1["atspm"].items() for m in names], meta("twin_january__trafficsim-physics-p0.1.json"))

    files["stages"] = ([{"stage": f"S{i + 1}", "groups": " + ".join(f"sg{g}" for g in s["groups"]),
                         "share_of_active_time": s["share_of_active_time_subset"]}
                        for i, s in enumerate(site["stages"])], meta("trafficdata/site_zurich.json"))
    files["greens"] = ([{"group": g, "mode": site["groups"][g]["mode"], "where": site["groups"][g]["where"],
                         "min_green_s": v["min_green_s"], "median_green_s": v["median_s"], "p95_green_s": v["p95_s"]}
                        for g, v in site["greens"].items()], meta("trafficdata/site_zurich.json"))

    for name, (rows, m) in files.items():
        (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": m}, indent=0) + "\n",
                                          encoding="utf-8", newline="\n")
        print(f"{name}: {len(rows)} rows")
    print(OUT)


if __name__ == "__main__":
    main()
