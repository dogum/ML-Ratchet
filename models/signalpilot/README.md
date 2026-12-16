<!-- Generated from model.yaml and ratchet.yaml by `mlratchet readme --write`. Edit those, not this file. -->
# SignalPilot <sub>v0.1</sub>

> **A learned signal controller for one real Zurich intersection, trained only in simulation.**

> [!WARNING]
> Graded in simulation only. SignalPilot has never driven a real signal, and the real controller was never replaced. Its exam replays real demand in TrafficSim; undetected movements are simulated.

*When should this traffic light change stage, using only what the real controller can see?*

SignalPilot decides every second whether to hold the current stage of a four-leg Zurich intersection or ask for another one. It reads only the controller's own loop detectors, signal states and the clock. A shield in the environment enforces intergreens, minimum greens, a maximum wait and tram priority. It learned only in TrafficSim, a new traffic simulator calibrated on January 2019. On January's real demand, replayed in TrafficSim, the candidate cuts mean delay to 22.8 s a vehicle, from 40.6 s under the logged timing and 26.9 s under actuated control. No movement is more than 2.7 s worse off than under the logged timing at its 95th percentile. The one exam, on February, has not run.

[Project page](https://dogum.github.io/ML-Ratchet/models/signalpilot/) · [Model card](MODEL_CARD.md) · [Lab notebook](NOTEBOOK.md) · [The method](https://github.com/dogum/ML-Ratchet/blob/main/docs/method.md)

| | |
|---|---|
| **Reads** | Every second: the 10 loop detectors (occupied now, seconds since they last switched on and off, pulses in the last 5, 15 and 60 s), the 12 signal groups (state and seconds in it), the current and requested stage and the time in stage, the two tram call flags, the hour and whether it is a weekend. 137 numbers. Never queue lengths, vehicle positions or future arrivals. |
| **Returns** | An action each second: hold, or ask for one of the 5 stages (the shield in the environment may override it, and logs when it does)<br>The action probabilities and a value estimate (no error bars; it is a controller) |
| **Learned from** | TrafficSim (shared/traffic): every vehicle follows the Intelligent Driver Model in 0.1 s substeps along its lane, through signal groups with intergreens, with loop detectors at the real positions. Physics p1 is calibrated on January only: tram lanes and platforms, the east approach's flare, turning shares and the loop reading. |
| **Noise** | None injected: the real January loops set the demand ranges and calibrate the simulator; the policy sees simulated loops read the way the logged rows are. |
| **Network** | PufferLib 5.0's default recurrent policy: linear encoder (137 -> 128), two MinGRU layers of 128, linear decoder to 6 action logits and a value; 116,736 weights; PufferLib's default trainer and hyperparameters, 50 million steps, 5.5 minutes on an RTX 3080 |
| **Physics also enters** | output: A safety shield in the environment (intergreens, minimum greens, maximum waits, tram priority) overrides any unsafe request; the policy only proposes |
| **Real data's jobs** | calibration, gate, exam (never training labels) |
| **Dev set** | January 2019 (the two January files): calibration, the twin test and the dev gate. Split by period; no day is in both. |
| **Exam** | February 2019 (the two February files, about 27 days): read once, by the exam, after the release choice is committed. Not read yet. |

## Run it

```bash
cd models/signalpilot
pip install numpy
python demo.py        # about 5 s
```

or from anywhere in the repo: `mlratchet demo signalpilot`.

```python
from signalpilot import SignalPilot, obs_names
sp = SignalPilot()          # r6's weights
sp.reset()                  # at the start of a run
action = sp.act(obs, mask)  # each second: 137 inputs, the env's action mask
```

## The exam

Not run. The exam replays February 2019's real demand in TrafficSim once, against the real controller's logged timing, actuated, fixed-time, max-pressure and equal fixed splits, with day-block bootstrap intervals. It runs only with the owner's go-ahead. Every number here is on real data that never chose anything.

| Metric | SignalPilot | Baselines | |
|---|---|---|---|
| Mean control delay, February 2019 (not run)<br><sub>Dev (January, not the exam): 22.8 s against 40.6 s for the logged timing and 26.9 s for actuated.</sub> | **not run s/veh** | Logged February timing (the real controller) (classical): not run s/veh<br>Equal fixed splits (dumb baseline): not run s/veh | ℹ️ |

## Limits

- Graded in simulation. Every number comes from TrafficSim replaying real demand; the real controller was never replaced.
- 52 s, the reward's wait cap, was the third value tried against January (60, 45, 52 s), so the January pass is partly chosen on January. February is the honest test.
- Two of the four car approaches have no working loop; their demand is simulated from priors set on January.
- TrafficSim p1 was calibrated on January and the twin test replays January, so most loops are partly fitted.
- One intersection, two months of data, no out-of-site exam: no second site passed the data gate.

## The ratchet

**Objective:** Delay skill, 1 - D_policy / D_actuated, on the 1,024 frozen simulated val hours (shield v3)  
**Rule:** Keep if the skill beats actuated by more than 0.01 AND the January dev gate passes (shared/traffic/puffer/rungs/devgate_rule.md, written before r1).

| Rung | Change | Frozen-set score | Decision | Why | Jan delay (s/veh) | Jan skill vs actuated | Jan trams vs logged (%) | Worst group p95 vs logged (s) | Dev gate |
|---|---|---|---|---|---|---|---|---|---|
| r1 | PufferLib 5.0 defaults (MinGRU, 116,736 weights), shield v1, reward's wait penalty from 90 s | 0.208 | ○ rejected | Fails the January dev gate: a group's p95 more than 10 s over logged (worst group sg6 +32.8 s). | 21.35 | 0.206 | -4.0 | sg6 +32.8 | fails 2 |
| r2 | r1 retrained under shield v2 (southbound tram priority from 220 m) | 0.260 | ○ rejected | Fails the January dev gate: a group's p95 more than 10 s over logged (worst group sg6 +29.1 s). | 19.78 | 0.265 | -1.5 | sg6 +29.1 | fails 2 |
| r3 | r2 with the wait penalty from 60 s | 0.170 | ○ rejected | Fails the January dev gate: a group's p95 more than 10 s over logged (worst group sg6 +10.3 s). | 21.47 | 0.202 | 4.1 | sg6 +10.3 | fails 2 |
| r4 | r3 retrained under shield v3 (northbound tram priority too) | 0.167 | ○ rejected | Fails the January dev gate: a group's p95 more than 10 s over logged (worst group sg6 +10.2 s). | 21.43 | 0.204 | 5.3 | sg6 +10.2 | fails 2 |
| r5 | r4 with the wait penalty from 45 s and the corrected tram queue count | 0.027 | ○ rejected | Fails the January dev gate: a group's p95 more than 10 s over logged; trams more than 10 % slower (worst group sg2 +19.1 s). | 26.14 | 0.029 | 10.4 | sg2 +19.1 | fails 2, 3 |
| r6 | r5 with the wait penalty from 52 s (the last value of this setting, said before training) | 0.116 | **◆ released** | Passes all four January tests; skill 0.116 over actuated on the frozen set. The release choice, committed before the exam as the spec requires; ships with argmax actions (chosen on train seeds, rungs/r6_ship_rule.md). The exam has not run. | 22.91 | 0.149 | 6.2 | sg6 +3.1 | pass |

<sub>Columns after *Why*: January 2019 dev gate under shield v3 (616 hours of real demand), sampled actions.</sub>

Every rung re-scored under shield v3 (r1 and r2 trained under v1 and v2). Sampled actions throughout, as PufferLib's eval and the gate run them. The wait penalty's start was tried at 60, 45 and 52 s against January; r6's pass is partly chosen on January. Records: shared/traffic/puffer/rungs/.

Raw per-rung logs are in [`training/`](training/).

## Physics

TrafficSim (shared/traffic): every vehicle follows the Intelligent Driver Model in 0.1 s substeps along its lane, through signal groups with intergreens, with loop detectors at the real positions. Physics p1 is calibrated on January only: tram lanes and platforms, the east approach's flare, turning shares and the loop reading.

**Simulator**

- IDM car-following (textbook car, a = 1 m/s²), bicycles and 36 m trams with platform stops, exact vehicle ledger
- The real site's 12 signal groups, 5 stages, intergreens and 10 loops at their stated distances (ETH Zurich dataset)
- Training demand (generator g1): simulated intersection-hours, Poisson arrivals per movement at January's mean rate for that clock hour and day type, times one demand scale per hour drawn within January's 5-95 % range
- January's real demand rebuilt from that day's loops, for the twin test and the dev gate: 32 stretches, 616 hours, 239,384 arrivals

**Checked against independent references**

- Queue discharge vs the exact IDM ODE: 1,633.5 vs 1,646.8 veh/h (-0.8 %) (shared/traffic/checks)
- Webster's delay at v/c 0.30-0.85: +4.8 %, -1.0 %, -1.6 %, -4.6 %
- Eclipse SUMO 1.29 IDM on the same scenarios: flow -2.3 %, delay +1.1 % to -5.2 %
- Shield: 0 conflicting greens, 0 short intergreens and 0 short greens in 10^6 random-action steps
- January twin test (p1): every scored loop's pulses and occupancy, and the ATSPM measures, within tolerances written before the first run
- Determinism: one hash across MSVC, gcc and the Python harness

## Next rungs

- The exam on February 2019, once, with the owner's go-ahead
- Show the site instrument ("Run the lights", built and tested in site/src/instruments/signalpilot) once SignalPilot leaves in-progress
- Action-by-action parity with PufferLib's own forward pass (today: matching delay on 1,024 val hours)

## Files

| Path | What |
|---|---|
| `signalpilot.py` | Inference — numpy/scipy only |
| `signalpilot_weights.npz` | Weights |
| `demo.py`, `examples/` | Demo on real exam examples (fixed random draw, not picked by result) |
| `MODEL_CARD.md` | Full model card: every number, every caveat |
| `model.yaml`, `ratchet.yaml` | Structured card and ladder (this README, the CLI and the site are generated from them) |
| `training/` | Every script that built it, as run; paths via `training/_paths.py` |
| `NOTEBOOK.md` | Lab notebook: the build story, dead ends and sandbox gotchas, as recorded |

## Data and credits

| Source | Used for | Licence / terms |
|---|---|---|
| [ETH Zurich actuated-intersection dataset, January-February 2019, 1 s signals and loops (Data in Brief 2023, doi 10.1016/j.dib.2023.109117)](https://doi.org/10.3929/ethz-b-000556642) | dev, exam | In Copyright - Non-Commercial Use Permitted (InC-NC): not redistributed here; fetch it with shared/traffic/trafficdata/fetch.py |
| [Eclipse SUMO 1.29 (a check of TrafficSim, not data)](https://eclipse.dev/sumo/) | physics | EPL-2.0 |

Please cite the data providers when you use this model. Data stays under its providers' terms; see [DATA_LICENSES.md](../../DATA_LICENSES.md).

---

Part of **[ML Ratchet](https://github.com/dogum/ML-Ratchet)** — physics-first models that are trained only on simulations, kept only when they ratchet up, and graded on real data they never saw.
