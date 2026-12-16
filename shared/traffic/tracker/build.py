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
AS_OF = "2026-12-16"
TWIN = "twin_january__trafficsim-physics-p1.json"   # the current physics
# the p1 rungs, in order (checks/rungs/twin_january__<label>.json; P1_PLAN.md says what each changed)
RUNGS = ["p1a-south-split", "p1b-tram-stop", "p1c-tram-det-len", "p1d-tram-stop-south", "p1e-east-swap",
         "p1f-west-shares", "p1g-merge-yield", "p1h-merge-admit", "p1i-loop-latch", "p1j-tram-refit",
         "p1l-tram-junction", "p1m-car-launch", "p1m-east-flare"]   # p1m-car-launch: frozen, then withdrawn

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
     "trafficsim.h, physics p1 (p0.2 before 10 Dec); a full January runs in about 22 s on one core",
     "trafficsim/trafficsim.h"),
    (2, "Python harness", "TrafficSim v1", "done", "ctypes (cffi not installed)", "trafficsim/__init__.py"),
    (2, "Ledger and no-overlap stress runs", "Checks", "done",
     "p1: 200 runs, 405,211 vehicles, ledger exact, min gap 0.974 m (p0.2: 0.005 m)", "checks/stress.json"),
    (2, "Queue discharge vs the exact IDM ODE", "Checks", "done", "1,633.5 vs 1,646.8 veh/h (-0.8 %)",
     "checks/discharge.json"),
    (2, "Webster delay, v/c 0.30-0.85", "Checks", "done", "p1: within 4.8 % at every level", "checks/webster.json"),
    (2, "SUMO cross-check, single lane", "Checks", "done", "p1: flow -2.3 %, delay within 5.2 %", "checks/sumo.json"),
    (2, "SUMO cross-check, full intersection", "Checks", "not started", "", ""),
    (2, "Shield: 10^6 random-action steps", "Guardrails", "done",
     "0 conflicting greens, 0 short intergreens, 0 short greens", "checks/shield.json"),
    (2, "Determinism: Windows and Linux", "Checks", "done",
     "MSVC /O2 and /Od, gcc -O2 and -O0, Python harness: same sha256", "checks/determinism.json"),
    (2, "Determinism: macOS and browser", "Checks", "partial",
     "Browser (emscripten wasm32, 13 Dec): the same sha256 as gcc, MSVC and the Python harness; libm differences "
     "measured and harmless. No Mac here; a GitHub Actions macOS runner can do it", "checks/determinism_browser.json"),
    (3, "Twin test on January", "The twin test", "done",
     "p1 passes; p0, p0.1 and p0.2 failed. p1 was fitted on January, so the pass is partly a fit; no "
     "within-January holdout yet", "checks/" + TWIN),
    (3, "p1 geometry: south leg split, east flare, lane shares", "TrafficSim v1 (p1)", "done",
     "Tram lanes and platforms, east sg4/sg5 swap, 30 m east flare, west-exit shares fitted", "P1_PLAN.md"),
    (3, "p1 driver behaviour: discharge, start-up loss, speeds, bikes", "TrafficSim v1 (p1)", "partial",
     "Cars keep the textbook class: faster launches fit the discharge but fail Webster and SUMO. Trams fitted. "
     "Bikes a prior, tested at 0/20/40 %. Car speed spread not done", "P1_PLAN.md"),
    (3, "Twin test passes (p1 or p2)", "Done when", "done", "p1, 10 Dec 2026; every check re-run and passing",
     "README.md"),
    (4, "Demand generator: g1 Poisson, g2 platoons, g3 detector faults", "SignalPilot v1", "partial",
     "g1 in the env: January hourly means per movement x a daily scale 0.76-1.29. g2, g3 not started",
     "puffer/export_site.py"),
    (4, "Banks: train1, sel1, val1", "The ratchet", "not started", "Seeds 1000+, 7000+, 9000+ reserved",
     "trafficdata/splits.json"),
    (4, "Baselines: actuated (tuned on January), fixed time, max-pressure, equal splits, logged replay",
     "The exam", "done",
     "Actuated (January greens; gap and maxima tuned on train seeds), January fixed, hold; the logged timing replayed "
     "on real demand; for the exam (15 Dec): Webster per clock hour from January's flows, max-pressure on loop-based "
     "queue estimates (10 s slot tuned on train seeds), equal 12 s splits",
     "puffer/baselines.py"),
    (4, "Clairvoyant tripwire (rolling-horizon search)", "The ratchet", "done",
     "Searches from actuated knowing the future arrivals (horizon 90 s, chosen on train seeds): 11.3 s on the 1,024 "
     "validation hours. r1's 14.3 s is 27 % above it: no alarm (it fires at 5 % below). Re-run for r6 under shield v3 "
     "(horizon 60 s): 13.7 s; r6's 20.0 s is 46 % above it, no alarm", "puffer/rungs/tripwire_r6.json"),
    (5, "PufferLib env, pinned commit", "TrafficSim v1", "done",
     "signalpilot.h + ini, link script (5.0 has no binding.c); pinned at 64e4570. The CUDA trainer builds and "
     "runs: about 166k steps/s on both 64e4570 and ea7f989 (A/B, 20M steps x 2 each), env-bound",
     "puffer/signalpilot/"),
    (5, "Env checks: safety, masks, max wait, determinism, demand", "Guardrails", "done",
     "720,000 random steps: 0 conflicts; 534,267 masked actions refused; worst wait 149 s under four policies "
     "(bound 153 s) with shield v3",
     "checks/env.json"),
    (5, "Shield: tram priority as the real controller does", "Guardrails", "done",
     "Shield v2 (11 Dec 2026): a southbound tram within 220 m (loop d1) gets a stage serving sg12 until it crosses. "
     "Costs actuated 1.4 s on the val hours. r1 was trained without it. Shield v3 (11 Dec): a northbound tram "
     "released from its platform gets the same; costs actuated another 0.9 s", "puffer/rungs/r4_rule.md"),
    (5, "GPU ready: RTX 3080 via WSL Ubuntu 24.04", "Hardware", "done",
     "Owner chose the local 3080 (6 Dec 2026). Toolchain: the micromamba env `puffer` (nvcc 12.9, clang 19)",
     "puffer/link.sh"),
    (5, "Rungs: r1 defaults, observation and reward rungs, one Protein sweep", "The ratchet", "partial",
     "r1 (PufferLib defaults, 50M steps, 324 s): 14.3 s delay against actuated 20.5 s, skill 0.30 on 1,024 "
     "held-out simulated hours. Passed the go/no-go; trams 8 % slower, worst wait 6 s longer. r2 (shield v2) and r3 "
     "(v2 + a 60 s wait penalty), owner-approved 11 Dec: skill 0.25 and 0.16 vs v2 actuated on the val hours; both "
     "fail the dev gate. r4 (r3's recipe under shield v3): skill 0.17 vs v3 actuated; fails the dev gate by 0.2 s. "
     "r5 (penalty from 45 s): skill 0.03; fails on sg2, sg3 and trams. r6 (penalty from 52 s, the last value "
     "tried): skill 0.12 vs v3 actuated; passes the dev gate", "puffer/rungs/r6.json"),
    (5, "Dev gate on January: beat logged timing and actuated; p95 wait margin", "The ratchet", "done",
     "Built and run on 616 h of January's real demand (rule written first). r1 fails 2 of 4: southbound trams wait "
     "(+18.5 % tram delay vs the logged timing, limit 10 %) and south cars are starved (p95 +29.7 s, limit 10 s), "
     "though mean delay is 31 % below actuated. Under shield v2 its trams pass (+1.3 %) and south cars still fail "
     "(+33.4 s). r2 fails on south cars (+29.9 s); r3 gets them to +10.6 s but northbound trams make it +12.5 %. "
     "Under shield v3 (northbound priority) r3 and r4 pass trams and miss south cars by 0.3 and 0.2 s (p95 limit "
     "58.0 s). r5's 45 s penalty fixes sg6 (+3.4 s) but fails sg2 (+19.1 s), sg3 (+15.9 s) and trams (+10.4 %). "
     "r6 (52 s) passes all four: skill 0.15 vs actuated, worst group sg6 +3.1 s, trams +6.2 %. It is the "
     "candidate; 52 s was the third value tried on January", "puffer/rungs/devgate_r6.json"),
    (6, "Scaffold models/signalpilot, model.yaml, ratchet.yaml ladder", "SignalPilot v1", "done",
     "In-progress model folder with r6's weights; ratchet.yaml holds r1-r6, all re-scored under shield v3; "
     "mlratchet validate passes", "models/signalpilot/ratchet.yaml"),
    (6, "numpy export and checkpoint parity", "Guardrails", "partial",
     "r1 in numpy (mingru_np.py, 116,736 weights; the 50 k budget was lifted): 14.43 +/- 0.08 s vs PufferLib's 14.34 s "
     "on the same 1,024 hours. r6: 20.11 vs 20.05 s; signalpilot.py gives the same logits as mingru_np.py. Not yet: "
     "action-by-action parity with PufferLib's own forward pass. The browser port matches numpy on 10,800 of 10,800 "
     "decisions (#43)",
     "puffer/rungs/r6_numpy_val_checkin220_north20.json"),
    (6, "Card and lab page", "Done when", "partial",
     "Model card (with the exam), notebook and a numpy demo on three simulated val hours (the licence bars "
     "committing February's hours). No lab page",
     "models/signalpilot/MODEL_CARD.md"),
    (6, "ml-audit information-boundary check", "Guardrails", "not started", "", ""),
    (7, "Browser build (emscripten, at most 300 KB gzipped) and parity", "TrafficSim v1", "done",
     "emscripten 7.0.5, built in a cloud session (13 Dec): 23 kB gzipped. Ten seeded golden hours match the Python "
     "harness bit for bit (npm test)", "wasm/README.md"),
    (7, "\"Run the lights\" instrument and live scoreboard", "Done when", "done",
     "Built and merged (#43, 15 Dec): the visitor, SignalPilot and actuated on the same simulated hour, delay in "
     "s/vehicle; a recorded hour replays Python's numbers exactly. Simulated hours (the licence bars a real morning). "
     "On SignalPilot's page since the v1.0 release (16 Dec)", "wasm/README.md"),
    (8, "February exam, once: 7 arms, day-block bootstrap", "The exam", "done",
     "Run once 16 Dec (UTC), rule and harness pushed first. Delay 23.8 s/veh against Webster 26.9, actuated 28.2, "
     "max-pressure 30.3, logged 72.7 (inflated by the simulated west approach), equal splits 97.3, ceiling 18.3: "
     "win. Trams mixed (+4.9 % vs logged, -0.8 % vs actuated). Tripwire quiet", "puffer/rungs/exam.json"),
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
    ("Download Hamburg (31.5 GB) to look for an out-of-site exam", "decided",
     "The data gate chose no out-of-site exam (GATE.md item 5, 6 Dec). The spec closes this at the first training "
     "run, which r1 was (10 Dec), and Claude did not flag that beforehand. Choosing Hamburg now would be logged as "
     "chosen after training", "2026-12-10"),
    ("Brockton (near Boston): ask for its phase/detector assignments?", "open",
     "Without them it cannot be a site. The spec's later SignalDetective could recover them", ""),
    ("Zurich licence and the site instrument", "decided",
     "The instrument runs simulated hours from January's hourly averages; the real controller shows only as January's "
     "published 40.6 s/veh. Asking the ETH authors for a real morning stays possible", "2026-12-13"),
    ("Merge PR 41 into main", "decided",
     "Merged on the owner's yes after CI passed (fa20d10), with #43's instrument in it", "2026-12-15"),
    ("SignalPilot's status after the exam", "decided",
     "Released as v1.0: 'i feel like we can still release... meant to build and expand over time'. The instrument "
     "goes on the site when #44 merges", "2026-12-15"),
    ("p1's gate rule: best fit that passes every check", "open",
     "Written after the first freeze (no flare, cars at a 3.5) failed three checks; it chose a 30 m flare with the "
     "textbook car. Logged as post hoc in P1_PLAN.md; the owner may reverse it", "2026-12-10"),
    ("PufferLib pin: 64e4570 (upstream 5.0 head, 9 Dec) over ea7f989 (14 Oct)", "decided",
     "Same speed here (about 166k steps/s on both: the env on the CPU sets the pace), 0.1 GB less VRAM. Chosen for "
     "its custom-encoder interface, which the spec's MLP needs. The owner left it to Claude's recommendation",
     "2026-12-10"),
    ("Go/no-go after one short training round", "decided",
     "Owner approved one round (10 Dec). r1 passed the rule written before its numbers were read: 30 % less delay "
     "than actuated, worst wait +6 s (limit 10), trams +8 % (limit 10 %). Simulated hours only", "2026-12-11"),
    ("Network for the shipped model: MLP of at most 50 k weights, or PufferLib's MinGRU default", "decided",
     "Budget lifted by the owner: 'i feel like the spec was arbitrary... allow for a bigger ai brain'. The spec's only "
     "reason was the runtimes; numpy and site/src/lib/nn gain a MinGRU layer, and r1's network (116,736 weights) "
     "stays", "2026-12-11"),
    ("Install emscripten (emsdk, a user-local download) for the browser build", "decided",
     "Installed in a cloud session instead, while the PC was busy: nothing was downloaded here", "2026-12-13"),
    ("February exam go-ahead", "decided", "'let's just get this done now' (15 Dec), after PR 41 merged",
     "2026-12-15"),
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
    ev = j("env.json")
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
        {"check": "SignalPilot env (safety, masks, max wait, determinism, demand)", "target": "see check_env.py",
         "status": "pass" if ev["pass"] else "fail",
         "result": f"{ev['random_masked']['steps']:,} steps, {ev['random_masked']['conflicts']} conflicts; worst wait "
                   f"{ev['max_wait']['worst_s']:.0f} s (bound {ev['max_wait']['bound_s']:.0f} s); demand "
                   f"{ev['demand']['ratio_total']:.3f} of expected", "physics": ev["physics"]},
        {"check": "SUMO, full intersection", "target": "delay and discharge within stated tolerances, N seeds",
         "status": "not run", "result": "", "physics": ""},
        {"check": "Determinism, browser", "target": "identical detector trace", "status": "pass",
         "result": "emscripten wasm32: sha256 5b6cad75… as gcc and MSVC", "physics": "trafficsim-physics-p1"},
        {"check": "Determinism, macOS", "target": "identical detector trace", "status": "not run",
         "result": "", "physics": ""},
    ], meta("discharge.json", "webster.json", "sumo.json", "stress.json", "shield.json", "determinism.json",
            "env.json"))

    sumo_by = {r["v_c"]: r["sumo_delay_s"] for r in sumo["delay"]}
    files["webster"] = ([{"v_c": r["v_c"], "trafficsim_delay_s": r["sim_delay_s"],
                          "webster_delay_s": r.get("webster_delay_s"), "sumo_delay_s": sumo_by.get(r["v_c"]),
                          "scored": r["scored"]} for r in web["rows"]], meta("webster.json", "sumo.json"))
    files["discharge"] = ([{"car": i + 2, "trafficsim_s": a, "exact_ode_s": b, "sumo_s": c}
                           for i, (a, b, c) in enumerate(zip(dis["headways_sim_s"], dis["headways_ref_s"],
                                                             sumo["discharge"]["sumo_headways_s"]))],
                          meta("discharge.json", "sumo.json"))

    p0, p1 = j("twin_january__trafficsim-physics-p0.json"), j(TWIN)
    site = json.loads((TRAFFIC / "trafficdata" / "site_zurich.json").read_text(encoding="utf-8"))
    det_rows, hour_rows = [], []
    for d, r in p1["detectors"].items():
        sd = site["detectors"][d]
        det_rows.append({"detector": d, "role": r["role"], "fitted_on_january": r.get("fitted_on_january", ""),
                         "where": sd["lane"], "distance_m": sd["distance_m"],
                         "real_pulses_h": r["pulses_per_h_real"], "sim_pulses_h": r["pulses_per_h_sim"],
                         "real_occupancy": r["occupancy_real"], "sim_occupancy": r["occupancy_sim"],
                         "sim_occupancy_p0": p0["detectors"][d]["occupancy_sim"],
                         "count_error": r["median_rel_err_count"], "count_tol": r["tol_count"],
                         "count_pass": r["pass_count"], "occupancy_error": r["median_rel_err_occupancy"],
                         "occupancy_tol": r["tol_occupancy"], "occupancy_pass": r["pass_occupancy"]})
        for h, v in sorted(r["by_hour"].items(), key=lambda kv: int(kv[0])):
            hour_rows.append({"detector": d, "hour": int(h), "real_pulses_h": v[0], "sim_pulses_h": v[1],
                              "real_occupancy": v[2], "sim_occupancy": v[3]})
    files["twin_detectors"] = (det_rows, meta(TWIN + " (p0 for sim_occupancy_p0)",
                                              "trafficdata/site_zurich.json"))
    files["twin_hourly"] = (hour_rows, meta(TWIN))
    names = {"arrivals_on_green": "Arrivals on green", "green_occupancy_ratio": "Green occupancy ratio",
             "split_failure_share": "Split failures"}
    files["twin_atspm"] = ([{"group": g, "loop": a["loop"], "measure": names[m], "real": a[m]["real_mean"],
                             "sim": a[m]["sim_mean"], "worst_hour_diff": a[m]["worst_hour_abs_diff"],
                             "tol": a[m]["tol"], "pass": a[m]["pass"]}
                            for g, a in p1["atspm"].items() for m in names], meta(TWIN))

    rung_rows = []
    for k, lab in enumerate(["trafficsim-physics-p0.2"] + RUNGS):
        r = j(f"twin_january__{lab}.json") if k == 0 else j(f"rungs/twin_january__{lab}.json")
        fails = [d for d, x in r["detectors"].items()   # d1 left out throughout: unscored from p1l (P1_PLAN item 4)
                 if d != "d1" and not (x["pass_count"] and x["pass_occupancy"])]
        fails += [f"{g} {m}" for g, a in r["atspm"].items() for m, x in a.items() if isinstance(x, dict) and
                  "pass" in x and not x["pass"]]
        rung_rows.append({"order": k, "rung": lab, "scored_failures": len(fails), "failing": ", ".join(fails),
                          "d5_occupancy_sim": r["detectors"]["d5"]["occupancy_sim"],
                          "d5_occupancy_real": r["detectors"]["d5"]["occupancy_real"],
                          "hard_braking_substeps": r["emergency"], "min_gap_m": round(r["min_gap"], 3),
                          "twin_pass": r["pass"]})
    files["twin_rungs"] = (rung_rows, meta("checks/twin_january__trafficsim-physics-p0.2.json",
                                           *[f"checks/rungs/twin_january__{x}.json" for x in RUNGS]))

    files["stages"] = ([{"stage": f"S{i + 1}", "groups": " + ".join(f"sg{g}" for g in s["groups"]),
                         "share_of_active_time": s["share_of_active_time_subset"]}
                        for i, s in enumerate(site["stages"])], meta("trafficdata/site_zurich.json"))
    files["greens"] = ([{"group": g, "mode": site["groups"][g]["mode"], "where": site["groups"][g]["where"],
                         "min_green_s": v["min_green_s"], "median_green_s": v["median_s"], "p95_green_s": v["p95_s"]}
                        for g, v in site["greens"].items()], meta("trafficdata/site_zurich.json"))

    # the first go/no-go: every controller on the same 1,024 held-out simulated hours (puffer/rungs/)
    rungs = TRAFFIC / "puffer" / "rungs"
    val = json.loads((rungs / "val_go_nogo.json").read_text(encoding="utf-8"))
    r1 = json.loads((rungs / "r1.json").read_text(encoding="utf-8"))
    act = val["val"]["actuated"]["delay_s_episode_mean"]
    ctl = [("hold", "Hold (only the shield changes stage)"), ("january_fixed", "January fixed timing"),
           ("actuated", f"Actuated (gap {val['actuated_gap_s']:g} s, max x{val['actuated_max_scale']:g})")]
    rows = [{"controller": label, "kind": "baseline", "delay_s": v["delay_s_episode_mean"],
             "tram_delay_s": v["tram_delay_s"], "worst_wait_s": v["max_wait_s_mean"], "stops_per_veh": v["stops_per_veh"],
             "delay_skill": round(1 - v["delay_s_episode_mean"] / act, 3)}
            for key, label in ctl for v in [val["val"][key]]]
    p = val["val"]["r1"]
    rows.append({"controller": "r1 (PufferLib defaults, 50M steps)", "kind": "policy", "delay_s": p["delay_s"],
                 "tram_delay_s": p["tram_delay_s"], "worst_wait_s": p["max_wait_s"], "stops_per_veh": p["stops_per_veh"],
                 "delay_skill": round(1 - p["delay_s"] / act, 3)})
    files["controllers"] = (rows, meta("puffer/rungs/val_go_nogo.json"))
    n = len(r1["train_curve_delay_s"])
    files["r1_curve"] = ([{"batch": i + 1, "steps_m": round(r1["steps"] * (i + 1) / n / 1e6, 1), "delay_s": d}
                          for i, d in enumerate(r1["train_curve_delay_s"])], meta("puffer/rungs/r1.json"))

    # the reality checks on r1: the clairvoyant tripwire (simulated hours) and the dev gate (January's real demand)
    tw, tt = (json.loads((rungs / f).read_text(encoding="utf-8")) for f in ("tripwire.json", "tripwire_tune.json"))
    files["tripwire"] = ([{"horizon_s": int(h), "delay_s": v["delay_s"], "seconds_per_episode": v["s_per_episode"],
                           "chosen": int(h) == tt["chosen_horizon_s"], "seeds": "32 train"}
                          for h, v in tt["by_horizon_s"].items()] +
                         [{"horizon_s": tw["horizon_s"], "delay_s": tw["oracle"]["delay_s_episode_mean"],
                           "seconds_per_episode": tw["oracle_seconds_per_episode"], "chosen": True,
                           "seeds": "1,024 validation"}],
                         meta("puffer/rungs/tripwire_tune.json", "puffer/rungs/tripwire.json"))
    label = {"logged": "Logged January timing (replayed)", "actuated": "Actuated", "january_fixed": "January fixed",
             "r1_sample": "r1 (sampled, as PufferLib plays it)", "r1_argmax": "r1 (argmax)",
             "r2_sample": "r2 (sampled)", "r2_argmax": "r2 (argmax)",
             "r3_sample": "r3 (sampled; 60 s wait penalty)", "r3_argmax": "r3 (argmax; 60 s wait penalty)",
             "r4_sample": "r4 (sampled; 60 s penalty, trained under v3)",
             "r4_argmax": "r4 (argmax; 60 s penalty, trained under v3)",
             "r5_sample": "r5 (sampled; 45 s penalty)", "r5_argmax": "r5 (argmax; 45 s penalty)",
             "r6_sample": "r6 (sampled; 52 s penalty) - passes", "r6_argmax": "r6 (argmax; 52 s penalty)"}
    gate_rows = []
    for fname, shield in (("devgate_r1.json", "v1: wait cap only (r1's env)"), ("devgate_r1_shield2.json", "v2: tram priority"),
                          ("devgate_r2.json", "v2: tram priority"), ("devgate_r3.json", "v2: tram priority"),
                          ("devgate_r3_shield3.json", "v3: both tram directions"),
                          ("devgate_r4.json", "v3: both tram directions"),
                          ("devgate_r5.json", "v3: both tram directions"),
                          ("devgate_r6.json", "v3: both tram directions")):
        dg = json.loads((rungs / fname).read_text(encoding="utf-8"))
        lg = dg["results"]["logged"]
        for k, r in dg["results"].items():
            if k == "logged" and gate_rows:
                continue                               # the logged replay has no env shield: listed once
            if fname in ("devgate_r2.json", "devgate_r3.json") and not k.startswith(("r2", "r3")):
                continue                               # their baselines are the same runs as devgate_r1_shield2's
            if fname in ("devgate_r4.json", "devgate_r5.json", "devgate_r6.json") and not k.startswith(("r4", "r5", "r6")):
                continue                               # its baselines are the same runs as devgate_r3_shield3's
            w = max((r["groups"][g]["p95_s"] - lg["groups"][g]["p95_s"], g) for g in lg["groups"])
            gate_rows.append({"controller": label[k], "shield": "none" if k == "logged" else shield,
                              "delay_s": r["mean_delay_s"], "tram_delay_s": r["tram_delay_s"],
                              "tram_north_s": r["trams_by_direction"]["S-N tram"]["mean_s"],
                              "tram_south_s": r["trams_by_direction"]["N-S tram"]["mean_s"],
                              "south_cars_p95_s": r["groups"]["sg6"]["p95_s"],
                              "worst_p95_vs_logged_s": round(w[0], 1), "worst_group": w[1],
                              "inside_at_end": r["inside_at_end_share"]})
    files["devgate"] = (gate_rows, meta("puffer/rungs/devgate_r1.json", "puffer/rungs/devgate_r1_shield2.json",
                                        "puffer/rungs/devgate_r2.json", "puffer/rungs/devgate_r3.json",
                                        "puffer/rungs/devgate_rule.md", "puffer/rungs/shield2_rule.md",
                                        "puffer/rungs/r2_r3_rule.md", "puffer/rungs/devgate_r3_shield3.json",
                                        "puffer/rungs/devgate_r4.json", "puffer/rungs/r4_rule.md",
                                        "puffer/rungs/devgate_r5.json", "puffer/rungs/r5_rule.md",
                                        "puffer/rungs/devgate_r6.json", "puffer/rungs/r6_rule.md"))

    for name, (rows, m) in files.items():
        (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": m}, indent=0) + "\n",
                                          encoding="utf-8", newline="\n")
        print(f"{name}: {len(rows)} rows")
    print(OUT)


if __name__ == "__main__":
    main()
