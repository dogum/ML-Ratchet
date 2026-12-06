# The traffic platform: TrafficSim + TrafficData

The sixth shared platform, built for SignalPilot (spec: [`docs/signalpilot-spec.md`](../../docs/signalpilot-spec.md)).
Status on 6 Dec 2026: the data gate passed; TrafficSim physics p0.2 passes every check run so far; the January twin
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

## TrafficSim, physics p0.2

Two code reviews on 6 Dec 2026 changed p0. Every check below was re-run on p0.2.

- **p0.1, loops.** A vehicle whose front has crossed the stop line keeps covering an approach loop until its rear
  clears it. In p0 a 36 m tram left a loop by the stop line after 0.2 s instead of 2.7 s. The same review found
  that a large `chunk` in `Sim.run` could overflow the 1,024-record exit buffer (2,482 of 2,500 records kept); the
  batch runner now stops early and the harness drains it. Every check used `chunk=60` and dropped no records.
- **p0.2, crossing rears.** A vehicle that has crossed but still overhangs the stop line was invisible to the car
  behind it whenever that car faced red or turned onto another exit lane. In the review's case (a 36 m tram at
  15 km/h, then red) the car drove 0.62 m into the tram while the overlap audit, which only compared vehicles on
  the same lane, reported +6.11 m. Now the car follows that rear (or the stop line, whichever asks for the harder
  braking), the audit measures gaps across the stop line, and the same case keeps 6.22 m.
- **p0.2, amber.** Following those rears, cars crawled up to 2-3 m from the line, and at amber the old test
  (v²/2b_comf against the distance to the line) told them to stop. The IDM stops a car s0 = 2 m short of the line,
  so they braked at the 9 m/s² limit: 7,193 times per 10^6 s in the shield run. The test now uses the distance to
  that point (distance - s0). The shield run has 0; p0 and p0.1 had 356.

- **Car-following:** IDM (Treiber, Hennecke & Helbing 2000) with IIDM's free term above the desired speed; ballistic
  update on a 0.1 s step, ten per 1 s decision step. Textbook p0 parameters for a car: a 1.0 m/s², b 1.5 m/s²,
  T 1.0 s, s0 2 m, length 4.5 m, desired speed = the speed limit.
- **Network:** one-dimensional lanes. Approach lanes end at a stop line; each movement crosses a box of fixed length
  onto an exit lane. No lane changes. A crossing needs room on the exit lane (a MOBIL-style check on the vehicle
  behind); a vehicle that can no longer stop comfortably claims the exit lane's entry; a last guard holds a crossing
  that would overlap another vehicle (counted as `forced`).
- **Signals:** red, red-amber 1 s, green, amber 3 s. At amber each vehicle stops if it can within 2.5 m/s² before the
  point s0 short of the line where the IDM halts it, else goes and keeps going through the all-red.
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
| Webster (1958) delay, fixed time C 60 s, Poisson, 5 seeds x 4 h | within 20 % at v/c 0.30-0.85 | +4.8 %, -1.0 %, -1.7 %, -4.6 %; **pass**. v/c 0.90 +1.3 %, 0.95 -1.6 %; at 1.00 Webster is infinite, the simulator 207 s |
| Eclipse SUMO 1.29 IDM, same single-lane scenarios | flow within 5 %, delay within 15 % | flow 1,633.5 vs 1,671.7 veh/h (-2.3 %); delay -5.2 % to +1.1 % at v/c 0.30-0.85; **pass**. Full-intersection SUMO scenarios: not built yet |
| Ledger and overlaps, 200 stress runs x 1 h (Zurich with random signal toggling, random single lanes; 356,323 vehicles) | ledger exact every substep; min bumper gap >= 0 | ledger exact in 200/200; min gap 0.005 m; **pass**. The guard held a crossing 3,117 times in 65 runs (p0: 2,210 in 52), and vehicles braked at the 9 m/s² limit in 124 runs (p0: 175): random toggling gives green to merging flows at once |
| Shield, 10^6 random-action steps on the January stage table | 0 conflicting greens, 0 short intergreens, 0 short greens | 0, 0, 0 in both the Python and the C audit; **pass**. The shield changed 51 % of random requests; no substep of hard braking in 10^6 s (p0.1: 356) |
| Determinism, 4 h Zurich run (p0.2) | identical sha256 everywhere | MSVC /O2 and /Od (Windows), gcc 13.3 -O2 and -O0 (Linux, WSL2), Python harness: all `85d21c2d…` (p0.1 `c964d7bc…`, p0 `11381cc5…`); **pass**. The script refuses to write a record from fewer than two native builds. macOS and the browser build: not tested (no toolchain here) |

The first runs of the stress and shield checks failed and found three bugs, now fixed: two vehicles crossing into
the same exit lane in one substep (overlaps of up to 37 m behind a tram), arrivals silently dropped when more than
64 waited at once, and the shield clearing a red-amber group's command so a conflicting group could start.

### The January twin test (p0.2): fails

`checks/twin_january.py` replays every January second of logged signals on demand rebuilt from January's loops,
then compares the simulated loops with the real ones (tolerances in the script, written before the run).
Result: `checks/twin_january__trafficsim-physics-p0.2.json` (the p0 and p0.1 runs are kept beside it). p0.1 moved
the stop-line loops: d3 occupancy 0.006 -> 0.022, d6 0.163 -> 0.189, d7 0.116 -> 0.131. p0.2 moved the east approach
a little (d5 130.3 -> 133.6 pulses/h, sg4 split failures 5.3 % -> 3.0 %) and cut hard braking in the 2.2 million
replayed seconds from 622 substeps to 211.

| Loop | Role | Pulses/h real -> sim | Occupancy real -> sim |
|---|---|---|---|
| d2, d3 (southbound tram) | input, check | 13.6 -> 13.6 | 0.009 -> 0.021, 0.015 -> 0.022 |
| d4 (north approach, 18 m) | input | 55.4 -> 45.7 (-18 %) | 0.038 -> 0.056 |
| d5 (east approach, 43 m) | input | 144.9 -> 133.6 (-8 %) | **0.062 -> 0.197** |
| d6, d7 (south, tram track) | check, input | 13.9 -> 27.4, 13.8 -> 27.4 | 0.035 -> 0.188, 0.112 -> 0.131 |
| d8 (south exit, tram track) | check | 13.7 -> 30.6 | 0.019 -> 0.031 |
| d9, d10 (west exit, two lanes) | check | 100.8 -> 54.4, 44.6 -> 88.0 (sum 145.4 -> 142.4) | 0.030 -> 0.026, 0.013 -> 0.044 |

ATSPM measures: sg2 passes all three (arrivals on green 0.16 vs 0.16). For sg4 and sg5, arrivals on green are close
(0.24 vs 0.21) but green occupancy is 0.06-0.07 real vs 0.21 simulated and split failures 0.0 % vs 3.0 % (sg4, within
tolerance) and 6.2 % (sg5, not).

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
- SignalPilot itself: no scaffold, no banks, no training (the owner chose this PC's RTX 3080, through WSL; PufferLib
  is not installed yet), no exam.

Credit: Genser, Makridis, Yang, Ambühl, Menendez and Kouvelas (ETH Zurich) for the data; Treiber, Hennecke and
Helbing for the IDM; Eclipse SUMO for the external reference.
