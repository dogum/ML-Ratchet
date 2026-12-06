# The traffic platform: TrafficSim + TrafficData

The sixth shared platform, built for SignalPilot (spec: [`docs/signalpilot-spec.md`](../../docs/signalpilot-spec.md)).
Status on 6 Dec 2026: the data gate passed; TrafficSim physics p0.1 passes every check run so far; the January twin
test **fails** and says what p1 must fix. No policy has been trained. Nothing here drives a real signal.

```
trafficdata/   the real data: fetch, loader, the data gate (GATE.md), site_zurich.json, splits.json, SOURCES.md
trafficsim/    trafficsim.h (the only stepping code), ts_lib.c (ctypes exports), ts_trace.c (determinism driver),
               the Python harness (__init__.py), sites.py (geometry), build.py
checks/        one script + one committed JSON per check; twin_january.py is the twin test
data/, work/   git-ignored: raw Zurich CSVs, caches, the SUMO venv, determinism builds
```

Quick start (Windows needs Visual Studio Build Tools; Linux and macOS use `cc`):

```bash
python shared/traffic/trafficdata/fetch.py        # 19.4 MB from ETH; not redistributed
python shared/traffic/trafficsim/build.py         # compiles trafficsim/_build/ts_lib.{dll,so}
cd shared/traffic/checks && python check_discharge.py
```

## TrafficData

One site, Zurich (ETH, doi 10.3929/ethz-b-000556642): one four-leg intersection under fully actuated control, 1 s
signal states for 12 groups and 10 loops. January 2019 is dev, February 2019 is the exam, frozen in `splits.json`.
The gate (`trafficdata/GATE.md`) records the licence, the stage table, 70 intergreens, minimum greens, the loop map
and three findings:

- **Licence: In Copyright - Non-Commercial Use Permitted.** Raw data never enter git, the site or `examples/`.
- **Two of four car approaches have no working loop**: the west approach (sg1) has none; the south approach's loops
  sit on the tram track and see trams, not cars. Their demand comes from priors.
- **No out-of-site exam.** Hamburg is one 31.5 GB zip with no loop positions; Brockton lacks its phase/loop
  assignments.

## TrafficSim, physics p0 and p0.1

p0.1 (6 Dec 2026, from code review) changes only the loops: a vehicle whose front has crossed the stop line keeps
covering an approach loop until its rear clears it. In p0 a 36 m tram left a loop by the stop line after 0.2 s
instead of 2.7 s. Vehicle motion is identical, so the discharge, Webster, SUMO, stress and shield results below
(run on p0) stand; determinism and the twin test were re-run on p0.1. The same review found that a large `chunk`
in `Sim.run` could overflow the 1,024-record exit buffer (2,482 of 2,500 records kept); the batch runner now stops
early and the harness drains it. Every check above used `chunk=60` and dropped no records.

- **Car-following:** IDM (Treiber, Hennecke & Helbing 2000) with IIDM's free term above the desired speed; ballistic
  update on a 0.1 s step, ten per 1 s decision step. Textbook p0 parameters for a car: a 1.0 m/s², b 1.5 m/s²,
  T 1.0 s, s0 2 m, length 4.5 m, desired speed = the speed limit.
- **Network:** one-dimensional lanes. Approach lanes end at a stop line; each movement crosses a box of fixed length
  onto an exit lane. No lane changes. A crossing needs room on the exit lane (a MOBIL-style check on the vehicle
  behind); a vehicle that can no longer stop comfortably claims the exit lane's entry; a last guard holds a crossing
  that would overlap another vehicle (counted as `forced`).
- **Signals:** red, red-amber 1 s, green, amber 3 s. At amber each vehicle stops if it can within 2.5 m/s², else goes
  and keeps going through the all-red.
- **Loops** are zones at their real positions (2 m long; the article gives no lengths). Each second reports whether
  a loop was occupied at any substep, and at the end of the second.
- **Stage control with the shield:** the January stage table, intergreens and minimum greens. A request is honoured
  only once the current transition is complete; greens start only after every conflicting group's intergreen; a
  group in red-amber is committed to its minimum green.
- **Speed:** a full January (25.8 active days, 2.2 million decision steps, about 9,000 vehicles a day) runs in 22 s
  on one Windows core, about 100,000 simulated seconds per second.

### Checks (6 Dec 2026)

| Check | Target (written before the run) | Result |
|---|---|---|
| Queue discharge vs the exact IDM ODE (scipy RK45, same queue at release) | saturation headway within 2 %, each car 5-30 within 5 % | 1,633.5 vs 1,646.8 veh/h (-0.8 %); worst car 4.7 % (0.1 s time stamps); **pass**. 86 % of HCM's 1,900 base: textbook IDM starts slowly (5.9 s start-up loss) |
| Webster (1958) delay, fixed time C 60 s, Poisson, 5 seeds x 4 h | within 20 % at v/c 0.30-0.85 | +6.1 %, +0.6 %, +0.3 %, +0.6 %; **pass**. v/c 0.90 +5.4 %, 0.95 +0.7 %; at 1.00 Webster is infinite, the simulator 209 s |
| Eclipse SUMO 1.29 IDM, same single-lane scenarios | flow within 5 %, delay within 15 % | flow 1,633.5 vs 1,671.7 veh/h (-2.3 %); delay -1.3 % to +2.4 % at v/c 0.30-0.85; **pass**. Full-intersection SUMO scenarios: not built yet |
| Ledger and overlaps, 200 stress runs x 1 h (Zurich with random signal toggling, random single lanes; 354,487 vehicles) | ledger exact every substep; min bumper gap >= 0 | ledger exact in 200/200; min gap 0.005 m; **pass**. The guard held a crossing 2,210 times in 52 runs, and vehicles braked at the 9 m/s² limit in 175 runs: random toggling gives green to merging flows at once |
| Shield, 10^6 random-action steps on the January stage table | 0 conflicting greens, 0 short intergreens, 0 short greens | 0, 0, 0 in both the Python and the C audit; **pass**. The shield changed 51 % of random requests; 356 substeps of hard braking in 10^6 s |
| Determinism, 4 h Zurich run (p0.1) | identical sha256 everywhere | MSVC /O2 and /Od (Windows), gcc 13.3 -O2 and -O0 (Linux, WSL2), Python harness: all `c964d7bc…` (p0: all `11381cc5…`); **pass**. macOS and the browser build: not tested (no toolchain here) |

The first runs of the stress and shield checks failed and found three bugs, now fixed: two vehicles crossing into
the same exit lane in one substep (overlaps of up to 37 m behind a tram), arrivals silently dropped when more than
64 waited at once, and the shield clearing a red-amber group's command so a conflicting group could start.

### The January twin test (p0.1): fails

`checks/twin_january.py` replays every January second of logged signals on demand rebuilt from January's loops,
then compares the simulated loops with the real ones (tolerances in the script, written before the run).
Result: `checks/twin_january__trafficsim-physics-p0.1.json` (the p0 run is kept beside it; p0.1 moved only the
stop-line loops: d3 occupancy 0.006 -> 0.022, d6 0.163 -> 0.189, d7 0.116 -> 0.131).

| Loop | Role | Pulses/h real -> sim | Occupancy real -> sim |
|---|---|---|---|
| d2, d3 (southbound tram) | input, check | 13.6 -> 13.6 | 0.009 -> 0.021, 0.015 -> 0.022 |
| d4 (north approach, 18 m) | input | 55.4 -> 45.6 (-18 %) | 0.038 -> 0.059 |
| d5 (east approach, 43 m) | input | 144.9 -> 130.3 (-10 %) | **0.062 -> 0.201** |
| d6, d7 (south, tram track) | check, input | 13.9 -> 27.3, 13.8 -> 27.2 | 0.035 -> 0.189, 0.112 -> 0.131 |
| d8 (south exit, tram track) | check | 13.7 -> 30.6 | 0.019 -> 0.031 |
| d9, d10 (west exit, two lanes) | check | 100.8 -> 54.5, 44.6 -> 88.1 (sum 145.4 -> 142.6) | 0.030 -> 0.025, 0.013 -> 0.043 |

ATSPM measures: sg2 passes all three (arrivals on green 0.16 vs 0.16). For sg4 and sg5, arrivals on green are close
(0.24 vs 0.22) but green occupancy is 0.06 real vs 0.21 simulated and split failures 0.0 % vs 5-8 %.

What it says, largest first:
1. **The south approach is drawn wrong.** Real d6, d7 and d8 see only trams; in the simulator, sg6's cars drive over
   them. Cars and the tram track need separate lanes.
2. **The east approach is far too congested**: simulated queues reach the 43 m loop three times as often. Likely two
   stop-line lanes (Fig. 3 draws arrows 4 and 5 side by side) where p0 has one, a slow textbook start, and bicycles
   counted as cars.
3. **The westbound exit lane choice is reversed** (real d9:d10 = 2.3:1, simulated 0.6:1), though the total matches
   within 2 %.
4. **d1 is not a passage loop**: real pulses last 33 s and come half as often as d2's.

`P1_PLAN.md` turns these into the next physics rung.

## Not done

- TrafficSim p1 (calibration on January) and a passing twin test.
- Full-intersection SUMO scenarios; macOS and browser determinism.
- The PufferLib env (`puffer/signalpilot/`), the browser build and the site instrument.
- SignalPilot itself: no scaffold, no banks, no training (training needs an Nvidia GPU; the owner decides which
  machine), no exam.

Credit: Genser, Makridis, Yang, Ambühl, Menendez and Kouvelas (ETH Zurich) for the data; Treiber, Hennecke and
Helbing for the IDM; Eclipse SUMO for the external reference.
