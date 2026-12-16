<!-- Generated from model.yaml and ratchet.yaml by `mlratchet readme --write`. Edit those, not this file. -->
# SignalPilot <sub>v0.1</sub>

> **A learned signal controller for one real Zurich intersection, trained only in simulation.**

> [!WARNING]
> Graded in simulation only. SignalPilot has never driven a real signal, and the real controller was never replaced. Its exam replays real demand in TrafficSim; undetected movements are simulated.

*When should this traffic light change stage, using only what the real controller can see?*

SignalPilot decides every second whether to hold the current stage of a four-leg Zurich intersection or ask for another one. It reads only the controller's own loop detectors, signal states and the clock. A shield in the environment enforces intergreens, minimum greens, a maximum wait and tram priority. It learned only in TrafficSim, a new traffic simulator calibrated on January 2019. Its one exam replayed February 2019's real demand in TrafficSim: 23.8 s of delay a vehicle, against 26.9 s for Webster fixed time, 28.2 s for actuated control and 30.3 s for max-pressure, with every 95 % interval clear of zero. Trams are 4.9 % slower than under the real controller's logged timing and 0.8 % faster than under actuated control. It leans on the shield (4.9 % of seconds) and is 30 % above a clairvoyant controller that sees the arrivals coming.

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
| **Exam** | February 2019 (the two February files, 28 days, 558 h of active control): read once, by the exam on 16 Dec 2026 (02:33 UTC), after the release choice (r6, argmax) and the exam rule were committed and pushed (8c38e37). |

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

Graded once, on 16 Dec 2026 (UTC), in TrafficSim. February 2019's real demand was rebuilt from each day's loops with January's rules: 28 days, 558 hours, 236,372 arrivals. Seven controllers met the same arrivals under the same shield. The rule (shared/traffic/puffer/rungs/exam_rule.md) was committed and pushed before February was read; the record is rungs/exam.json. Intervals are 95 %, from a day-block bootstrap over the 28 days. The delay row is a win only if SignalPilot's skill interval is above zero against all five controllers. The clairvoyant reference is a ceiling, not a competitor. The real controller was never replaced, and undetected movements are simulated. Every number here is on real data that never chose anything.

| Metric | SignalPilot | Baselines | |
|---|---|---|---|
| Mean control delay, February 2019 in TrafficSim (558 h of real demand)<br><sub>Skill (1 - D_SignalPilot / D_other), 95 % day-block intervals: against Webster 0.101 to 0.129, actuated 0.128 to 0.183, max-pressure 0.179 to 0.251, the logged timing 0.559 to 0.747, equal splits 0.677 to 0.806. Better than actuated on 26 of 28 days and than Webster on 27. It loses to actuated on 16 and 24 Feb, both weekends, and to Webster on 24 Feb. On the 8 weekend days it gets 24.6 s against actuated's 25.2. The logged figure is mostly the west approach (sg1). sg1 has no working loop, so its demand is simulated from January's averages. On busy weekdays the replayed real timing cannot clear it: a mean of 143 s, and a worst vehicle of 52 minutes. Without sg1, computed after the run to explain this: SignalPilot 21.7, logged 28.2, actuated 24.4, Webster 26.4 s/veh. January (dev): 22.8 against 26.9 for actuated and 40.6 for the logged timing.</sub> | **23.8 s/veh** | Webster fixed time (a plan per clock hour, from January's flows) (classical): 26.9 s/veh<br>Actuated (gap-out / max-out, tuned on train seeds) (classical): 28.2 s/veh<br>Max-pressure (Varaiya 2013, queues estimated from the loops) (classical): 30.3 s/veh<br>Logged February timing (the real controller), replayed (classical): 72.7 s/veh<br>Equal fixed splits (12 s each) (dumb baseline): 97.3 s/veh | ✅ wins |
| Mean tram delay, February 2019 in TrafficSim<br><sub>The rule judges trams against these two. Against the logged timing +4.9 % (4.3 to 5.5 %), against actuated -0.8 % (-1.2 to -0.4 %). Northbound 37.9 s (logged 34.4, actuated 39.0), southbound 24.2 s (logged 24.8, actuated 23.5). The others, with no interval because the rule set none: Webster 31.2, max-pressure 31.3, equal splits 30.8 s. Equal splits' trams were 0.5 % faster than SignalPilot's. January's tram test (no more than 10 % slower than the logged timing) passes.</sub> | **31 s/tram** | Logged February timing (the real controller), replayed (classical): 29.6 s/tram<br>Actuated (gap-out / max-out, tuned on train seeds) (classical): 31.3 s/tram | ↔️ mixed |
| Worst signal group's 95th-percentile vehicle delay, February 2019<br><sub>SignalPilot's worst group is sg1, the west approach. Group by group, its 95th percentile is at most 1.0 s above the logged timing's (sg6) and below it everywhere else. The longest any of its groups waited for green was 99 s (actuated 135 s, Webster 124 s). January's four dev-gate tests, re-applied to February, all pass.</sub> | **69.7 s** | Actuated (worst group sg1) (classical): 92.3 s<br>Webster (worst group sg2) (classical): 95.5 s<br>Max-pressure (worst group sg2) (classical): 126 s<br>Logged February timing (worst group sg1) (classical): 875 s<br>Equal fixed splits (worst group sg1) (dumb baseline): 1116.6 s | ℹ️ |
| Stops per vehicle, February 2019<br><sub>Webster stops slightly fewer vehicles than SignalPilot.</sub> | **0.702** | Webster fixed time (classical): 0.698<br>Actuated (classical): 0.756<br>Max-pressure (classical): 0.824<br>Logged February timing (classical): 1.363<br>Equal fixed splits (dumb baseline): 1.607 | ℹ️ |
| Pedestrian wait at the four crossings, February 2019<br><sub>Pedestrians are neither simulated nor detected. This is the expected wait of a pedestrian arriving at a random time, from each controller's signal timeline, averaged over sg7-sg10. SignalPilot's longest is 12.3 s (sg9), against 10.5 s for the logged timing's longest. The clairvoyant reference: 9.0 s.</sub> | **9.7 s** | Logged February timing (classical): 8.6 s<br>Max-pressure (classical): 9.5 s<br>Actuated (classical): 10.3 s<br>Webster fixed time (classical): 11.1 s<br>Equal fixed splits (dumb baseline): 10.5 s | ℹ️ |
| Share of seconds in which the shield forced a stage or refused a request, February 2019<br><sub>SignalPilot leans on the shield to serve groups near their maximum wait (January: 4.9 % too). The logged timing does not run under the shield. The rule's wording, 'forced or refused a stage', also covers the stage controller holding a requested change until minimum greens have run; the harness counted only the shield's own actions (Codex review of PR 44). The record holds the holds' totals for the whole run, warm-up included: SignalPilot 13.7 % of seconds, actuated 5.6 %, Webster 3.0 %, max-pressure 6.1 %, equal splits 2.0 %, the clairvoyant reference 16.9 %. A request made before the minimum greens are up just waits, so the holds say as much about when a controller asks as about the shield. The per-second union of both was not recorded for February. On January (dev, rungs/exam_shield_share_january.json) it is 18.2 % for SignalPilot, 6.1 % for actuated, 3.5 % for Webster, 6.6 % for max-pressure, 2.4 % for equal splits and 17.2 % for the clairvoyant reference. Counting it on February would be a labelled re-score.</sub> | **4.9%** | Actuated (classical): 0.73%<br>Max-pressure (classical): 0.77%<br>Webster fixed time (classical): 0.78%<br>Equal fixed splits (dumb baseline): 0.7% | ℹ️ |
| Against a clairvoyant ceiling: mean control delay, February 2019<br><sub>SignalPilot is 30 % above the ceiling (skill -0.347 to -0.264), and above it on every day. It closes 45 % of the gap from actuated (28.2 s) to the ceiling. The tripwire, which flags a candidate more than 5 % below the ceiling (a look-ahead leak or a simulator exploit), does not fire.</sub> | **23.8 s/veh** | Clairvoyant reference (searches 60 s ahead knowing the true arrivals; a ceiling, not a controller) (classical): 18.3 s/veh | ℹ️ |

### Where it wins

- Lowest mean delay of the five controllers on February's real demand in TrafficSim: 23.8 s a vehicle, against 26.9 s for Webster, 28.2 s for actuated and 30.3 s for max-pressure, with every 95 % interval clear of zero. Better than actuated on 26 of 28 days.
- Shorter long waits: its worst group's 95th-percentile delay is 69.7 s, against 92.3 s for actuated and 95.5 s for Webster, and no group waited more than 99 s for green.
- It passed January's four dev-gate tests again on February, with no conflicting green and no illegal action in 558 hours.

### Where it loses

- Trams: 4.9 % slower than under the real controller's logged timing (31.0 against 29.6 s; interval 4.3 to 5.5 %), mostly northbound (37.9 against 34.4 s).
- Weekends: only 2 % ahead of actuated (24.6 against 25.2 s), and behind it on 16 and 24 Feb. Webster beats it on 24 Feb.
- It leans on the shield: the shield forced a stage or refused a request in 4.9 % of its seconds, against 0.7-0.8 % for the classical controllers. Counting minimum-green holds too, 18.2 % against 6.1 % for actuated on January (February not recorded).
- Pedestrians wait a little longer than under the logged timing: 9.7 against 8.6 s on average, 12.3 s at the worst crossing.
- 30 % above a clairvoyant controller that knows the arrivals 60 s ahead (18.3 s): much of the possible gain is still on the table.

## Limits

- Graded in simulation. Every number comes from TrafficSim replaying real demand; the real controller was never replaced.
- The gain over the logged timing is not a real-world estimate. The west approach (sg1) has no working loop, so its demand is simulated from January's averages. On busy weekdays the replayed real timing cannot clear it (a mean of 143 s, a worst vehicle of 52 minutes). That points at the simulated west demand, not at the real controller. The gains over actuated and Webster, which meet the same simulated traffic, are the fairer measure.
- 52 s, the reward's wait cap, was the third value tried against January (60, 45, 52 s), so the January pass is partly chosen on January. February was the honest test.
- Two of the four car approaches have no working loop; their demand is simulated from priors set on January.
- TrafficSim p1 was calibrated on January and the twin test replays January, so most loops are partly fitted.
- One intersection, two months of data, no out-of-site exam: no second site passed the data gate.
- The example hours are simulated: the data's licence bars committing rows, even rebuilt ones.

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
| r6 | r5 with the wait penalty from 52 s (the last value of this setting, said before training) | 0.116 | **◆ released** | Passes all four January tests; skill 0.116 over actuated on the frozen set. The release choice, committed before the exam as the spec requires; ships with argmax actions (chosen on train seeds, rungs/r6_ship_rule.md). Graded once on February 2019 (rungs/exam.json): 23.8 s/veh against 28.2 for actuated and 26.9 for Webster, a win on delay; trams mixed. | 22.91 | 0.149 | 6.2 | sg6 +3.1 | pass |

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

- The owner's call on the status: released would show the site instrument ("Run the lights", built and tested in site/src/instruments/signalpilot)
- Real exam example hours, rebuilt locally by a script from the fetched data (the licence bars committing them)
- Check the west approach's simulated demand against the logged timing, the cause of the logged arm's long queues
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
