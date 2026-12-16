# Pilot: SignalPilot, a traffic-signal policy trained with PufferLib

Written 5 Dec 2026 in the cloud project for a repository session. Not started. It adds a sixth shared platform (traffic) and a sixth Pilot, and SignalPilot would be the collection's first policy trained by model-free reinforcement learning. It is idea 12 on the PufferLib idea map (cloud chat, 5 Dec 2026).

## Goal
A learned, causal controller for one real signalised intersection. Every second it decides whether to hold the current stage or move to another one. It sees only what the real controller sees: its detectors, its own signal states and the clock. It is trained only in simulation, kept by the ratchet, and graded once in simulation on real exam-period demand, against the real controller's own logged timing.

Two pieces:
- **TrafficSim** (`shared/traffic/`): a microscopic intersection simulator in C, with car-following, lanes, signal groups, intergreens and loop detectors at their real positions. It has a Python harness and a browser build.
- **SignalPilot** (`models/signalpilot/`): the policy, trained with PufferLib in TrafficSim, under the usual model contract.

`question_short` for the card: "When should this light change? *(graded in simulation)*"

## Why this one
- **The right shape for PufferLib.** Discrete actions, a short step, and many agents later on: this is what PufferLib's trainer is built for.
- **The same grading rule as HybridPilot.** Every exam number is graded inside TrafficSim, the way HybridPilot is graded inside RoadSim: real demand, simulated cars. The baseline is the real controller's logged timing, replayed on the same demand, and nobody here tuned it.
- **A site instrument for free.** The same C step function becomes a site instrument. A visitor runs the lights on a real morning against SignalPilot and the real controller.
- **Research benchmark, not an operating tool.** Nothing here should drive a real signal, and the card says so.

## Step 0: the data gate (before any simulator code)
Three open sources were checked from the cloud on 5 Dec 2026. Their landing pages were read; the files were not downloaded.

| Source | What it has | Gaps | Role if it passes |
|---|---|---|---|
| **Zurich, ETH.** Data doi 10.3929/ethz-b-000556642; paper doi 10.1016/j.dib.2023.109117; parser github.com/TrafficControlDataset/data-preparation-suite | One four-leg intersection under fully actuated control, Jan-Feb 2019, 1 s resolution: 12 signal groups (vehicle, bicycle, pedestrian, tram) and 10 loop detectors at stated distances from the stop line | Dataset licence not stated on the article page. Signal groups 1, 3 and 7-9 have no detectors. Loops give occupancy pulses, not counts or vehicle types. Two months only. | Primary site: dev = January, exam = February |
| **Hamburg, LSBG**, archived by TU Dresden OPARA: https://opara.zih.tu-dresden.de/items/5ab10b56-679b-4943-8278-dd923427e883 | SensorThings observations, Sep-Oct 2023: primary and secondary signals, cycle second, signal program, and detector observations for cars, cyclists and pedestrians | Completeness not guaranteed (MQTT drops, partly back-filled by polling). Detector positions and licence still to confirm. | Out-of-site exam, then the corridor (v2) |
| **Brockton MA**, US DOT National Transportation Library: https://rosap.ntl.bts.gov/view/dot/93880, doi 10.21949/q4x5-8w68 | 3,360 controller event files, 8.5 M event records, 27 May 2025 to 30 Jun 2026. City material is CC BY 4.0. | Reading the events needs the vendor's code definitions and the phase/detector assignments, and the package description does not say they are included. | Only if the assignments can be recovered from dev months alone, e.g. with the reverse-engineering approach in TRID 2377911 |

The gate passes when all five hold for the primary site:
1. **Licence recorded** in `shared/traffic/trafficdata/SOURCES.md`. If it does not allow redistribution, raw files stay out of the repo and `trafficdata/fetch.py` downloads them, as on other platforms.
2. **Stage table and intergreens inferred from January only**, then written to `site_zurich.json`. The stage table lists which signal groups are green together; the intergreen matrix gives the minimum red-to-green gap between conflicting groups. Neither is published, so both come from the logged signal states.
3. **Detectors mapped.** Each detector is tied to a lane and a distance from the stop line. Movements without detectors are listed, with how they are handled (recall; see below).
4. **`splits.json` frozen.** Dev = January 2019 (the two January files), exam = February 2019 (the two February files, about 27 days). The split is by period, and no day appears in both.
5. **Out-of-site exam chosen.** Hamburg, Brockton or none, written down before the first training run.

## Scope (pilot only)
**In:**
- One intersection (Zurich), one agent, stage-based control with a 1 s decision step.
- Vehicles move by physics (car-following). They are not learning agents.
- Trams: the real tram detector pulses are replayed, and the shield enforces tram priority as the real controller does.
- Pedestrian and bicycle groups on recall, with their logged minimum greens. Most have no detectors.
- The browser build and one site instrument.

**Out, for later:** the corridor (multi-agent, Hamburg), learned transit priority, connected-vehicle inputs, fuel and emissions (see "If it works"), and any real deployment.

## TrafficSim v1 (`shared/traffic/trafficsim`)
**Physics** (`trafficsim-physics-p0`, then p1):
- **Car-following.** The Intelligent Driver Model (Treiber, Hennecke and Helbing 2000) per vehicle, on a 0.1 s physics step inside the 1 s decision step. Turning lanes are fixed; lane changes happen only in an upstream sorting zone. That simplification goes on the card.
- **Signals.** Signal groups cycle through red, red-amber, green and amber. At amber onset each vehicle stops or goes depending on its stopping distance (a dilemma-zone rule), with a dev-calibrated comfortable deceleration.
- **Detectors.** Loop detectors are zones at their real positions and lengths. Occupancy is on while any vehicle overlaps the zone, so stop-line pulses merge in queues the way real ones do.
- **Undetected movements.** Their arrivals are drawn from a prior and served on recall, as a real controller serves them.
- **p0 → p1.** p0 uses textbook IDM parameters and a textbook saturation flow. p1 is calibrated on January only:
  - queue discharge headways and start-up lost time, from stop-line pulse trains;
  - the spread of desired speeds, from upstream detector pairs;
  - turning shares, from detector ratios.

**Checks** (`shared/traffic/checks/`, committed JSON, as on every platform):
- **Vehicle ledger** on every run: entered = exited + present, every step, exactly (integers).
- **No overlaps:** the minimum bumper gap stays ≥ 0 in every stress run. State how many runs.
- **Queue discharge:** a long red released on one lane discharges at the saturation flow its parameters imply. Write the target and tolerance down before running.
- **Analytic delay:** fixed-time control with random arrivals at v/c 0.3-0.85, compared with Webster's (1958) delay formula, within a stated tolerance. Report where they part as v/c approaches 1; Webster's formula is known to fail there.
- **External reference:** the same single-lane and full-intersection scenarios run in Eclipse SUMO with its IDM car-following model. Delay and discharge flow must agree within stated tolerances on N seeded scenarios. SUMO plays the role airGR played for GR4J.
- **Determinism:** the same inputs give the same detector trace, bit for bit, on Linux, macOS and the browser build. Document any floating-point ordering differences.

**One C core, three front ends:**
- **`trafficsim.h`:** the only stepping code. Plain C, no allocation inside `step`.
- **Python harness** (cffi or a small extension module) for banks, checks and twin tests. Python is the harness, not a second implementation; SUMO is the independent check.
- **PufferLib env** in `shared/traffic/puffer/signalpilot/`: `signalpilot.h`, `binding.c` and the config file in the form the pinned PufferLib version expects. Add a script that links the folder into a pinned PufferLib checkout's `ocean/`.
- **Browser:** PufferLib's `--web` build (emscripten) of the same env, or a plain emscripten build of `trafficsim.h`. Bundle at most about 300 KB gzipped, as in `docs/wasm-pilot.md`.

## The twin test (before any training)
Replay the logged January signal states on demand rebuilt from January's upstream detectors. Then compare the simulated detector traces with the logged ones:
- per detector and hour: occupancy share and pulse count;
- per vehicle signal group and hour, the ATSPM measures that agencies use on real controllers: arrivals on green, green occupancy ratio and split failures.

Write the tolerances down before running. If the twin test fails, change the physics (p1, p2), not the policy. That is the BearingNet and FaultFinder lesson: the twin test finds what the simulator is missing.

## SignalPilot v1 (`models/signalpilot`)
Scaffold with `mlratchet new signalpilot --name SignalPilot`.

- **Reads (causal; only what the real controller has):**
  - for each detector: occupancy now, time since it last switched on and off, and pulses in the last 5, 15 and 60 s;
  - for each signal group: its state and time in that state;
  - the current stage and time in stage;
  - tram request flags, hour and weekday.

  Never true queue lengths, vehicle positions or future arrivals.
- **Acts:** every second, hold the stage or request one of the legal next stages (action mask). The env runs the intergreens.
- **Shield** (in the env, not learned): intergreens, minimum greens, a maximum wait for any group with a call, tram priority and pedestrian minimums. Log how often the shield overrides the policy, and report it on the card.
- **Network:** an MLP over the features plus a short history window, at most about 50 k weights, so it runs in numpy and in `site/src/lib/nn`. PufferLib's default recurrent policy (MinGRU) is a later rung, and only if the site runtime gains that layer.
- **Reward (training only):** minus the number of vehicles stopped or crawling in the approach zones each second, minus a penalty for any group waiting past a soft cap. Sweeps may tune the reward weights. The exam metric below is fixed and never swept.
- **Training data:** simulated demand only. A demand generator draws time-of-day profiles, Poisson and platooned arrivals, and turning shares, with ranges set on January. Zero real labels: the logged controller is a baseline, never a teacher, and there is no behaviour cloning from the logs.

## The ratchet
- **Banks:**
  - `train1`: simulated intersection-days, seeds 1000+;
  - `sel1`: selection, seeds 7000+;
  - `val1`: frozen, seeds 9000+.

  Frozen means `val1` is never rebuilt for one rung. A new physics version gets `val2`, and every rung is re-scored.
- **Score:** delay skill = 1 − D_policy / D_actuated on the frozen set. D is mean control delay (s/vehicle), and D_actuated comes from an emulated actuated controller (gap-out / max-out) with settings tuned on January. Margin 0.01.
- **Dev gate** (January's real demand, in TrafficSim):
  - beat both the logged-timing replay and the actuated emulation on mean delay;
  - do not worsen the 95th-percentile group wait by more than a margin stated before the first rung. A rung that cuts mean delay by starving a side movement fails. This is "A metric that ignores a cost gets exploited" from `lessons.md`.
- **Expected rungs:**
  - physics p0 → p1, kept only if the twin test improves;
  - generator g1 (Poisson) → g2 (platoons) → g3 (detector faults: stuck-on, dropped pulses);
  - model r1 (PufferLib defaults), then observation and reward rungs, then one Protein sweep counted as a single rung.
- **Sweeps:** Protein scores on `sel1` only. The winner faces `val1` and the dev gate once. `ratchet.yaml` records how many trials each sweep ran.
- **Tripwire:** a clairvoyant reference on the frozen set, a rolling-horizon search over stage sequences that knows the true future arrivals. If a causal rung beats it by more than its stated tolerance, the ladder stops for an audit: either a look-ahead leak or a simulator exploit.

## The exam (run once, after the release choice is committed)
Demand comes from February 2019's real detectors, rebuilt with the rules calibrated on January, and the grading runs in TrafficSim p1.

- **Arms:**
  - SignalPilot;
  - the logged February timing, replayed open-loop. This is what the real controller did with the real traffic, and the closest thing to the real outcome the data allows.
  - actuated emulation;
  - fixed time, with Webster cycle and splits from January;
  - max-pressure (Varaiya 2013);
  - equal fixed splits, the dumb baseline;
  - the clairvoyant reference, as a ceiling.
- **Metrics:** mean control delay (s/vehicle), 95th-percentile and maximum group wait, stops per vehicle, tram delay, pedestrian wait and the shield's override share. 95 % intervals come from a day-block bootstrap.
- **Out-of-site exam:** the site chosen at the data gate, graded once the same way, if it passed.
- **The card says plainly:** graded in simulation; the real controller was never replaced; undetected movements are simulated.

## Guardrails
1. **Zero real labels.** Real data serves only as backdrop ranges, calibration (January), the gate (January) and the exam (February, once).
2. **Information boundary.** The policy reads only the detector, signal and clock data a real controller has. Add this to the ml-audit information-boundary check.
3. **Safety rules live in the shield and are tested on their own:** no conflicting greens in 10⁶ random-action steps.
4. **Parity:**
   - the numpy policy chooses the same actions as the PufferLib checkpoint on N frozen episodes;
   - the browser env matches the Python harness on seeded cases;
   - the site instrument matches Python on golden runs.
5. **Pinned and seeded.** Pin the PufferLib commit, record it in `model.yaml`, and seed everything.
6. **Licences.** Record each source's licence, and redistribute nothing it does not allow.

## Hardware
- **Any machine, CPU only:** the data gate, TrafficSim, its checks, the twin test, the banks, env development (`--cpu --debug` builds run with the address sanitizer), the numpy export, the site instrument and the exam.
- **An Nvidia GPU** (Linux, WSL2 or the PufferTank Docker image): training and sweeps. PufferLib 5.0 has CPU evaluation but no CPU training.
- **Timing to report:** env steps per second on one CPU core, training steps per second on the GPU, and wall-clock time per rung.

## Done when
- TrafficSim passes every check above, and the twin test passes on January within its pre-written tolerances.
- `mlratchet validate signalpilot` passes, `ratchet.yaml` holds the ladder, and the exam has been run once.
- The site has a "Run the lights" instrument. A real Zurich morning replays in the browser, the visitor controls the stages, and a live scoreboard shows the visitor, SignalPilot and the real controller's own timing, all in s/vehicle.
- The backlog entry below exists and moves to done with the first result.

## If it works
1. **The corridor.** Hamburg intersections as a multi-agent env (one agent per intersection, shared weights), with an out-of-site exam.
2. **Fuel and emissions.** Feed each simulated vehicle's speed trace to RoadSim, so the scoreboard shows litres and CO₂ as well as seconds.
3. **A Detective twin.** SignalDetective reads a controller's event log and recovers its timing plan and detector assignments. It is trained on TrafficSim logs and graded on Brockton, which is the gap that source has today.

## Backlog entry
```yaml
  - id: signalpilot
    name: SignalPilot
    domain: Traffic
    question: "When should this light change? A learned stage controller for one real intersection, trained only in a new traffic simulator with PufferLib."
    physics: "TrafficSim v1 (new platform): IDM car-following, signal groups and intergreens, loop detectors at real positions; checked against Webster's delay and Eclipse SUMO"
    data: "ETH Zurich actuated-intersection dataset (Jan-Feb 2019, 1 s signals and loops); Hamburg LSBG traffic-light observations (Sep-Oct 2023) and Brockton MA controller events (2025-26) as candidate second sites"
    data_url: https://doi.org/10.3929/ethz-b-000556642
    exam: "Graded once in TrafficSim on February 2019's real demand against the real controller's logged timing, actuated, fixed-time and max-pressure control; out-of-site exam if a second site passes the data gate"
    status: candidate
    note: "Spec: docs/signalpilot-spec.md (5 Dec 2026). First PufferLib-trained model; training needs an Nvidia GPU."
```
