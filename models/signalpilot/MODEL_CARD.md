# SignalPilot model card (v0.1)

**What it does.** SignalPilot runs the signals of one four-leg intersection in Zurich. Every second it decides
whether to hold the current stage or ask for one of the other four. It reads only what the real controller reads:
its 10 loop detectors, its 12 signal groups, its own stage and the clock. A shield in the environment enforces
intergreens, minimum greens, a maximum wait and tram priority, and overrides any request that breaks them.

**How it learned.** Only in simulation: TrafficSim, a traffic simulator built for it, calibrated on January 2019.
There are no real labels. The real controller's logged timing is a baseline, never a teacher.

**Graded in simulation.** SignalPilot has never run a real signal. Every number below replays real or simulated
demand in TrafficSim. The one exam ran on 16 Dec 2026 (UTC), on February 2019's real demand. On delay it is a
**win**; on trams it is **mixed** (below).

## Inputs

137 numbers a second (`signalpilot.obs_names()` lists them):
- each loop: occupied now, seconds since it last switched on and off (/120, capped at 1), pulses in the last 5, 15
  and 60 s;
- each signal group: red, red-amber, green or amber, and seconds in that state;
- which stage is active and which is requested, seconds in stage, whether a change is under way;
- the two tram call flags (sg11 northbound, sg12 southbound), the hour as sin and cos, weekend or not.

Never queue lengths, vehicle positions or future arrivals. The env's action mask allows a new stage only once the
last change has finished.

## Outputs

| key | meaning |
|---|---|
| action | 0 = hold; 1-5 = ask for stage 2+3+6+7+9+11, 1+4+5+8+10, 7+9+11+12, 8+9+10 or 8+9+12 |
| logits, value | `forward()`: the 6 action scores and the value estimate |

It ships taking the most likely allowed action each second (argmax). That was chosen on 1,024 train-seed hours
(19.84 s against 20.14 s a vehicle for sampled actions) by a rule written first, and argmax passes the January
gate's four tests on its own numbers (`shared/traffic/puffer/rungs/r6_ship_rule.md`, `r6_ship.json`). No error bars:
it is a controller.

## Physics and simulation

- **TrafficSim p1** (`shared/traffic`): Intelligent Driver Model in 0.1 s substeps; the site's lanes, 12 signal
  groups, 5 stages, intergreens, and 10 loops at their stated distances; 36 m trams with platform stops; a flare on
  the east approach. Calibrated on January only.
- **Checks:** queue discharge vs the exact IDM ODE -0.8 %; Webster's delay within 5 % at v/c 0.30-0.85; SUMO 1.29
  flow -2.3 %; exact vehicle ledger; 0 conflicting greens in 10^6 random-action steps; one determinism hash across
  compilers. The January twin test passes with tolerances written before its first run (`checks/`).
- **Training demand (g1):** Poisson arrivals per movement at January's mean rate for the hour and day type, times one
  demand scale per hour within January's 5-95 % range.
- **Calibration on dev:** tram lanes and platforms, the flare, turning shares and the way a loop is read, each fitted
  on January and logged as a physics rung (`shared/traffic/P1_PLAN.md`).

## Network

PufferLib 5.0's default recurrent policy (commit `64e4570`): linear encoder 137 -> 128, two MinGRU layers of 128,
linear decoder to 6 action logits and a value. 116,736 weights, float32, no biases, no BatchNorm. Trained with
PufferLib's default trainer and hyperparameters for 50 million steps (5.5 minutes on an RTX 3080). The reward,
for training only: minus 0.01 per vehicle stopped or crawling on the approaches each second, minus 0.1 per called
group waiting longer than 52 s.

`signalpilot.py` runs it in numpy. It gives the same logits as the platform's numpy port (max difference 0.0 over
three random hours). That port, sampling actions as PufferLib's eval does, matches PufferLib on the 1,024 val hours:
20.11 against 20.05 s a vehicle, 0.4 standard errors apart. Action-by-action parity with PufferLib's own forward pass
has not been run.

## Ratchet

Every rung is in `ratchet.yaml`. A rung is kept only if it beats actuated on the frozen simulated set by more than
0.01 skill AND passes the January dev gate (`shared/traffic/puffer/rungs/devgate_rule.md`, written before r1):
1. beat the logged timing and actuated on mean delay (skill >= 0.01 against each);
2. no signal group's 95th-percentile delay more than 10 s above the logged timing's;
3. trams no more than 10 % slower than under the logged timing;
4. no more than 1 % more vehicles left inside at the end.

r1-r5 failed it; r6 passes. The wait penalty's start (60, 45, 52 s) was tried three times against January, so
r6's pass is partly chosen on January. The rule capped the tries before r6 was trained.

**January (dev, not the exam):** 616 hours of January's real demand rebuilt from the loops (239,384 arrivals), the
same arrivals for every controller, shield v3.

| Controller | Delay (s/veh) | Trams (s) | Worst group p95 vs logged (s) | Shield forced | Gate |
|---|---|---|---|---|---|
| Logged January timing (the real controller) | 40.6 | 29.7 | 0 | - | - |
| Actuated (gap-out / max-out, tuned on train seeds) | 26.9 | 31.3 | sg6 +13.6 | 0.7 % of seconds | would fail 2 |
| January fixed (median greens) | 33.5 | 31.0 | sg3 +9.9 | 0.7 % | - |
| SignalPilot r6, sampled (what the gate judged) | 22.9 | 31.5 | sg6 +3.1 | 4.9 % | passes |
| **SignalPilot r6, argmax (ships)** | **22.8** | **31.0** | **sg6 +2.7** | **4.9 %** | **passes** |

**Simulated val hours** (1,024 frozen hours, shield v3): actuated 22.74 s, SignalPilot (argmax) 19.88 s, skill
0.126. Worst wait 62.8 s on average against 84.6 s. The clairvoyant reference, which sees the future arrivals and
searches 60 s ahead, gets 13.70 s. SignalPilot is 45 % above it. The tripwire fires only if a candidate gets more than
5 % below it, a sign of a look-ahead leak or a simulator exploit; it does not fire (`tripwire_r6_rule.md`,
`tripwire_r6.json`).

## In the browser (built, not yet shown on the site)

`site/src/instruments/signalpilot/` is the site's live instrument, "Run the lights". The visitor runs the junction
for one hour, second by second: hold, or ask for one of the 5 stages, through the same action mask and shield as the
network. SignalPilot and actuated control run the same hour on identical arrivals, and a scoreboard shows the
average delay per vehicle of all three. The site shows in-progress models nowhere, so the instrument appears only
when SignalPilot leaves that status; `npm test` in `site/` checks it.

**The hours are simulated.** The licence of the Zurich data (In Copyright - Non-Commercial) keeps the logged signals
and loop pulses out of git and off the site. The visitor's hours are drawn by generator g1 (January's hourly mean
arrival rates per movement, aggregates already in git in `sp_site.h`), for a clock hour and day type they choose,
from seeds no bank uses (`5000 * 1000003 + k`). The three example hours are simulated val hours. The real controller
cannot run here: it appears only as its published January figure (40.6 s/veh on January's real demand), labelled as
not this hour. The instruments' "real data only" rule cannot hold for this model.

- Simulator: the env's C compiled to WebAssembly (`shared/traffic/wasm/`), 47.7 kB, 23.1 kB gzipped. Against the
  Python harness on ten seeded hours, every second's observation, mask, loops, signals, waits, reward and vehicle
  positions are the same to the last bit, and so are the episode stats. musl's `exp` differs from glibc's by 1 ulp
  for 0.057 % of arrival rates, which could change one Poisson draw about 3e-15 times per hour; `sin` and `cos`
  differ in the last bit of the double but not in the float32 the observation keeps.
- Network: a TypeScript port of the numpy forward pass, float32 weights (467 kB). float16 weights also gave the same
  10,800 actions in numpy, but they move a logit by up to 8.2e-3, more than the smallest gap between the top two
  allowed actions on these hours (1.2e-3), so other hours could flip. On the three example hours, the browser
  network picks the same action as numpy in 10,800 of 10,800 seconds. Over their first 300 s, as recorded and with
  loop d5 dead, its logits are within 9.5e-7 (relative) of numpy's.
- Actuated: a TypeScript port of `baselines.Actuated` with v3's tuning (gap 8 s, minimum greens 6/14 s, maximum
  greens 51/48 s, tram maximum 33 s). It picks the same action as Python every second of the golden hours.
- In Chromium the three example hours, run end to end on the page, give the delays recorded in Python to three
  decimals (21.637/23.863, 18.490/20.962, 29.718/37.106 s for SignalPilot/actuated).

The instrument's data (`site/public/instruments/signalpilot/`, 1.11 MB) is written by `web/export_instrument.py`.

## Final exam

Run once, on 16 Dec 2026 at 02:33 UTC, at commit 8c38e37 (`shared/traffic/puffer/rungs/exam_attempts.json`). The
rule (`rungs/exam_rule.md`), the harness (`exam.py`) and the new baselines were committed and pushed first, after a
dry run on January that reproduced the dev gate (logged 40.63, actuated 26.91, SignalPilot 22.81 s/veh). The record
is `rungs/exam.json`.

**The test.** February 2019's real demand, rebuilt from each day's loops with January's rules: 28 days, 558 hours of
active control, 236,372 arrivals. Seven controllers met the same arrivals in TrafficSim p1, all but the logged replay
under shield v3. Scoring skips each stretch's first 15 minutes. Intervals are 95 %, from a day-block bootstrap over
the 28 days (4,000 resamples).

| Controller | Delay (s/veh) | Skill of SignalPilot (95 %) | Trams (s) | Worst group p95 (s) | Stops/veh | Pedestrian wait (s) | Shield |
|---|---|---|---|---|---|---|---|
| **SignalPilot r6 (argmax)** | **23.8** | - | **31.0** | **69.7 (sg1)** | **0.702** | **9.7** | **4.9 %** |
| Webster fixed time (per clock hour, January's flows) | 26.9 | 0.101 to 0.129 | 31.2 | 95.5 (sg2) | 0.698 | 11.1 | 0.8 % |
| Actuated (gap 8 s, maxima x3, tuned on train seeds) | 28.2 | 0.128 to 0.183 | 31.3 | 92.3 (sg1) | 0.756 | 10.3 | 0.7 % |
| Max-pressure (10 s slot, tuned on train seeds) | 30.3 | 0.179 to 0.251 | 31.3 | 126.0 (sg2) | 0.824 | 9.5 | 0.8 % |
| Logged February timing (the real controller) | 72.7 | 0.559 to 0.747 | 29.6 | 875.0 (sg1) | 1.363 | 8.6 | - |
| Equal fixed splits, 12 s (the dumb baseline) | 97.3 | 0.677 to 0.806 | 30.8 | 1116.6 (sg1) | 1.607 | 10.5 | 0.7 % |
| Clairvoyant reference (a ceiling: knows arrivals 60 s ahead) | 18.3 | -0.347 to -0.264 | 29.4 | 59.5 (sg2) | 0.557 | 9.0 | 0.4 % |

**Verdicts, as the rule sets them.**
- **Mean delay: win.** SignalPilot's skill interval is above zero against all five controllers. It beats actuated on
  26 of 28 days and Webster on 27. On weekends it is only 2 % ahead of actuated (24.6 against 25.2 s), and behind it
  on 16 and 24 Feb.
- **Trams: mixed.** 4.9 % slower than under the logged timing (4.3 to 5.5 %), 0.8 % faster than under actuated
  (-1.2 to -0.4 %). Northbound trams lose most: 37.9 s against 34.4 s logged. Equal splits' trams were 0.5 % faster
  than SignalPilot's (the rule judges trams against the logged timing and actuated only).
- **Information:**
  - January's four dev-gate tests, re-applied to February, all pass.
  - No group's 95th percentile is more than 1.0 s above the logged timing's (sg6).
  - The longest wait for green was 99 s.
  - Webster stops slightly fewer vehicles.
  - Pedestrians wait 1.1 s longer than under the logged timing.
  - The shield acts in 4.9 % of SignalPilot's seconds (the table's Shield column: it forced a stage or refused a
    request).
  - The rule's wording also covers the stage controller holding a request until minimum greens have run. The
    harness did not count those holds (Codex review of PR 44). From the record's whole-run totals, the holds take
    13.7 % of SignalPilot's seconds, 5.6 % of actuated's, 3.0 % of Webster's and 16.9 % of the clairvoyant's: an
    early request just waits. The per-second union of both was not recorded for February. On January (dev,
    `rungs/exam_shield_share_january.json`) it is 18.2 % for SignalPilot against 6.1 % for actuated and 17.2 % for
    the clairvoyant. Counting it on February would be a labelled re-score.
- **Tripwire:** SignalPilot is 30 % above the clairvoyant ceiling, so the tripwire (which flags a candidate more
  than 5 % below it) does not fire. It closes 45 % of the gap from actuated to the ceiling.
- **Safety:** no conflicting green, no illegal action, no arrival held back, in 558 hours.

**The logged figure is not a real-world estimate.** The logged arm's 72.7 s comes mostly from the west approach (sg1).
sg1 has no working loop, so its arrivals are simulated from January's averages for the hour. Replayed open-loop, the
real timing cannot clear them on busy weekdays: sg1's mean is 143 s and its worst vehicle waits 52 minutes. The same
happened on January, less often (sg1 mean 62 s). This points at the simulated west demand, not at the real controller,
and it is listed as a limit. Computed after the run, to explain the figure: without sg1, SignalPilot gets 21.7 s/veh,
the logged timing 28.2, actuated 24.4 and Webster 26.4. The fairer comparisons are actuated and Webster, which meet
the same simulated traffic.

## Limits

- Graded in simulation; the real controller was never replaced. Undetected movements are simulated.
- The January pass is partly chosen on January (three values of one reward setting); February was not.
- The shield forces a stage or refuses a request in about 5 % of seconds (January and February), against 0.7 % for
  actuated: the policy leans on it to serve groups near their maximum wait. With minimum-green holds, 18 % against
  6 % on January.
- The gain over the logged timing is inflated by the west approach (no loop, simulated demand): see the exam.
- The example hours are simulated: the licence bars committing rows, even rebuilt ones.
- Two of four car approaches have no working loop; one intersection; two months of data; no out-of-site exam.
- The site's instrument runs simulated hours only (g1, January's hourly averages); the real controller appears there
  only as its January figure.
- TrafficSim's queues discharge in lockstep (one acceleration and headway for every car), where real discharge is
  smooth.

## Data credits and licences

- ETH Zurich actuated-intersection dataset (doi 10.3929/ethz-b-000556642; Data in Brief, doi
  10.1016/j.dib.2023.109117). Licence In Copyright - Non-Commercial (InC-NC). Not redistributed here: fetch it with
  `shared/traffic/trafficdata/fetch.py`. Only aggregates are committed.
- PufferLib 5.0 (MIT), pinned at `64e4570`. Eclipse SUMO 1.29 (EPL-2.0), as a check of TrafficSim only.
