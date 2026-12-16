# The traffic platform: TrafficSim + TrafficData

The sixth shared platform, built for SignalPilot (spec: [`docs/signalpilot-spec.md`](../../docs/signalpilot-spec.md)).
Status on 11 Dec 2026: the data gate passed. TrafficSim physics p1, calibrated on January only, passes the January
twin test (p0.2 failed it) and every check. The SignalPilot env runs on it and passes its own checks. One short
training round (r1, PufferLib defaults, 5 minutes on this PC's RTX 3080) cut mean delay by 30 % against an actuated
controller on 1,024 held-out simulated hours, and passed the go/no-go below. Then the reality checks: the clairvoyant
tripwire does not fire, but r1 **fails the dev gate on January's real demand**. It makes southbound trams and the
south approach's cars wait to cut everyone else's delay. The tram half was the env's fault: its shield lacked the
spec's tram priority. With it (shield v2), r1's trams pass and its south cars still fail. Two more rungs trained
under v2 fail too: r2 still starves the south cars; r3 nearly fixes them but slows northbound trams. Shield v3 adds
northbound tram priority. Under it r3 and a new rung, r4, pass three of the gate's four tests and miss the fourth by
0.3 and 0.2 s on the south cars. r5, with the wait penalty from 45 s, fixes the south cars but fails on two other
groups and trams. **r6, with it from 52 s, passes all four tests**: 0.15 skill over actuated on January, no group
more than 3.1 s worse than the logged timing, trams +6.2 %. It is the candidate: the tripwire under v3 does not
fire, and `models/signalpilot` holds it (most-likely actions, chosen on train seeds). February has not been read,
and nothing here drives a real signal.

```
trafficdata/   the real data: fetch, loader, the data gate (GATE.md), site_zurich.json, splits.json, SOURCES.md
trafficsim/    trafficsim.h (the only stepping code), ts_lib.c (ctypes exports), ts_trace.c (determinism driver),
               the Python harness (__init__.py), sites.py (geometry), build.py
checks/        one script + one committed JSON per check; twin_january.py is the twin test; rungs/ the p1 rung log
puffer/        the SignalPilot env: signalpilot/ (C, PufferLib 5.0 interface), export_site.py, spenv.py (ctypes),
               baselines.py + score_val.py (comparison controllers and the go/no-go), oracle.py (the tripwire),
               mingru_np.py + score_policy.py (r1 in numpy), devgate_january.py (the dev gate), train_rung.sh (the
               training launcher), rungs/ the rung log
data/, work/   git-ignored: raw Zurich CSVs, caches, the SUMO venv, determinism builds, sweep candidates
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

## TrafficSim, physics p1 (10 Dec 2026)

p1 is calibrated on January only, rung by rung; `P1_PLAN.md` logs every rung with its twin result, and
`checks/rungs/` holds the records. February was not read. What changed from p0.2:

- **South leg.** The northbound tram has its own approach lane (d6, d7) and both trams their own exit lanes (d8 on
  the southbound one), so sg6's cars no longer drive over the tram loops.
- **Tram platforms.** Northbound trams stand over d7 with their front 5 m before the line and leave when the logged
  d7 pulse ends; southbound trams stop 44 m into their exit for 12 s (fitted on d8). Loops see 18 m of a tram, not
  its 36 m body (fitted on d2), and southbound trams cross the junction at 5.75 m/s (fitted on d3).
- **East approach.** sg5 releases east->west and sg4 east->north, the reverse of the article's table (the west-exit
  loops start 5 s after sg5's green). One lane carries d5 and splits 30 m before the stop line into an
  east->west and an east->north lane (a feeder lane in the C core), so a car waiting for sg4 no longer holds the
  east->west queue. With one shared lane (rung p1l) d5's median occupancy error was 1.16.
- **Shares.** 0.62 of d5's vehicles go west, 0.745 of them on the inner lane; stage-1 west traffic is 0.614 inner;
  the south approach adds 0.20 x d4 west (fitted on the west-exit loops).
- **Merges.** A crossing gives way to a vehicle from another approach that is still in the box short of its entry
  point; an arrival enters no faster than the vehicle ahead allows.
- **Cars** keep the textbook class (a = 1 m/s²). The flare and the car's acceleration were fitted together on the
  queue discharge after east->west greens (35 candidates, `checks/fit_discharge.py`). The best fit, no flare with
  a = 3.5 m/s², passed the twin but failed the discharge, Webster and SUMO checks, as did every a >= 1.5 tried, and
  braked at the limit 18 times as often. p1 is the best-ranked candidate that passes the twin and every check: a
  30 m flare with the textbook car. That gate was written after the first freeze failed, and `P1_PLAN.md` says
  so.
- **Loops.** A simulated second reads a loop the way the logged rows do: occupied at the end of the second, or in the
  second a vehicle arrives (`checks/_common.py`, `LOOP_READING`). p0 used "occupied at any moment", which pulse
  lengths rule out (95.6 % of d9's pulses last 1 s).

### The January twin test (p1): passes

`checks/twin_january__trafficsim-physics-p1.json`, same tolerances as p0 (written before the first run; they did not
move). d1 is not scored: it is not a passage loop (160 pulses a day of 33 s median length, half of d2's trams), and
the record says so.

| Loop | Role | Pulses/h real -> sim (median error) | Occupancy real -> sim (median error) | Pass |
|---|---|---|---|---|
| d1 | unscored | 6.7 -> 13.6 (1.01) | 0.0671 -> 0.0113 (0.83) | not scored |
| d2 | demand input | 13.6 -> 13.6 (0.00) | 0.0093 -> 0.0094 (0.03) | yes |
| d3 | independent | 13.6 -> 13.6 (0.00) | 0.0153 -> 0.0139 (0.10) | yes |
| d4 | demand input | 55.4 -> 55.1 (0.00) | 0.0375 -> 0.0448 (0.19) | yes |
| d5 | demand input | 144.9 -> 144.9 (0.00) | 0.0617 -> 0.0448 (0.23) | yes |
| d6 | independent | 13.9 -> 13.5 (0.02) | 0.0354 -> 0.0403 (0.10) | yes |
| d7 | demand input | 13.8 -> 13.5 (0.02) | 0.1116 -> 0.1206 (0.07) | yes |
| d8 | independent | 13.7 -> 13.6 (0.01) | 0.0194 -> 0.0149 (0.22) | yes |
| d9 | independent | 100.8 -> 97.0 (0.10) | 0.0298 -> 0.0267 (0.14) | yes |
| d10 | independent | 44.6 -> 42.4 (0.08) | 0.0128 -> 0.0117 (0.12) | yes |

ATSPM, tolerance 0.10 in every hour:
- sg2 (d4): arrivals on green 0.161 -> 0.169 (worst hour 0.021); green occupancy ratio 0.047 -> 0.049 (worst hour 0.011); split failures 0.001 -> 0.000 (worst hour 0.008)
- sg4 (d5): arrivals on green 0.235 -> 0.244 (worst hour 0.024); green occupancy ratio 0.063 -> 0.049 (worst hour 0.042); split failures 0.000 -> 0.000 (worst hour 0.001)
- sg5 (d5): arrivals on green 0.237 -> 0.245 (worst hour 0.026); green occupancy ratio 0.073 -> 0.048 (worst hour 0.079); split failures 0.000 -> 0.000 (worst hour 0.001)

Replay: 32 segments, 2,221,879 s, 239,255 arrivals; ledger exact; min gap 0.97 m; 0 forced holds; braking at the 9 m/s² limit in 243 substeps.

**What the pass is worth.** p1 was fitted on January, and the twin replays January, so most loops are now partly a
fit: the record lists, per loop, what was fitted on its January statistics. Not fitted at all: d4's occupancy and
sg2's ATSPM measures. A within-January holdout (fit on 1-15 January, test on 16-31) would show how much is fit; it
was not run. February stays unread until the exam.

### Checks on p1 (10 Dec 2026)

Every p0 check was re-run on p1, with the targets written before p0's runs. The single-lane checks use the p1 car,
which is p0's, so they reproduce p0.2's numbers; the Zurich checks run the p1 site (flare, tram lanes and platforms,
merges).

| Check | Result on p1 |
|---|---|
| Queue discharge vs the exact IDM ODE | 1,633.5 vs 1,646.8 veh/h (-0.8 %); worst car 4.7 %; **pass** |
| Webster delay, v/c 0.30-0.85 | +4.8 %, -1.0 %, -1.6 %, -4.6 %; **pass** (0.90 +1.3 %, 0.95 -1.6 %) |
| SUMO 1.29 IDM, same scenarios | flow -2.3 %; delay +1.1 % to -5.2 %; **pass** |
| Ledger and overlaps, 200 stress runs x 1 h (405,211 vehicles) | ledger exact in 200/200; min gap 0.974 m (p0.2 0.005 m); 0 forced holds; **pass**. Braking at the 9 m/s² limit: 6,914 substeps in 116 runs (p0.2: 417,259 in 124) |
| Shield, 10^6 random-action steps | 0 conflicting greens, 0 short intergreens, 0 short greens; **pass**. Braking at the limit: 1,855 substeps (p0.2: 0), not yet traced to a cause |
| Determinism, 4 h Zurich run with every p1 path | MSVC /O2 and /Od, gcc 13.3 -O2 and -O0 (WSL2), Python harness: all `5b6cad75…`; **pass** |

The discharge fit's leader would have failed three of these. Scratch runs of the single-lane checks at a = 1.5-3.5
are kept as `checks/rungs/gate_a<a>__<check>.json`. At every a >= 1.5, Webster's delay was missed by +22 to +40 %
and SUMO's at v/c 0.85 by -28 to -71 %; the discharge check itself failed at a >= 3.0 (worst car 5.4-6.0 % against 5 %; one 0.1 s time
stamp is 5.6 % of the 1.78 s headway).

**A review fix after p1 was frozen (Codex, PR 41).** A vehicle longer than its lane past a flare's split still
overhangs the feeder once its front has crossed the stop line. The core then lost track of it. A car taking the
other branch could not see the rear, and neither could the overlap audit or the feeder's loops. With a 5 m flare,
a 36 m tram at 0.2 of the limit and a car 1-6 s behind it, the car ran 19.2 m into the tram while `min_gap` stayed
at +4.6 m. All three now include such vehicles. Over 798 scanned cases (flares of 5, 10 and 20 m, car 1-19.5 s
behind, trams at 0.2-1.0 of the limit) no gap goes negative, and `min_gap` matches the true smallest gap. A test
covers it. Zurich's p1 cannot produce the case: the post-split lanes are 30 m long, and the only longer vehicles
(36 m trams) never use the east approach. The determinism hash is unchanged (`5b6cad75…` in all five builds), so
every p1 result above stands.

**Open** (`P1_PLAN.md`): a car already within s0 of its stop point still brakes at the 9 m/s² limit when a vehicle
from the other approach enters the box ahead of it (the replay has 243 substeps at the limit); simulated
queues discharge in lockstep (one a and T for every car) where the logged discharge is smooth; at night d5 shows only
about half the lone cars that later reach the west exit, which neither loop reading explains. The north
approach's bicycle share stays a prior, 0.30 of d4's onsets, and the pass depends on it: with no bicycles d4's
occupancy error is 1.02 and sg2's arrivals on green and green occupancy fail; at 0.2 the error is 0.45 (fails); at
0.4 it is 0.10 (passes). Records: `checks/rungs/twin_january__item7-bike<pct>.json`.

## The SignalPilot env (`puffer/`, 10 Dec 2026)

```
puffer/signalpilot/   sp_core.h: the env, header-only C over trafficsim.h; sp_site.h: generated site and demand;
                      sp_lib.c: exports for Python and emscripten; signalpilot.h + .ini: the PufferLib 5.0 interface
puffer/export_site.py writes sp_site.h from the frozen p1 site and January aggregates (hourly means, no logged rows)
puffer/spenv.py       ctypes harness; builds puffer/_build/sp_lib
puffer/link.sh        links the env into a PufferLib checkout at PUFFERLIB_COMMIT and runs its build
```

- **One agent, one intersection, one step per second.** Six actions: hold, or request one of the five stages. The
  mask allows a request only once the last transition has settled, and never for the running stage. TrafficSim's
  stage control runs minimum greens and intergreens. The shield gives a stage to any called group that has waited
  more than 120 s (trams 90 s). It also holds a requested change that skips a called group and would still be
  running when that group reaches its limit: the shield cannot act mid-transition, so serving the group would
  take a second transition. Then southbound trams get priority (shield v2, 11 Dec 2026): once one is within 220 m of
  the line (loop d1, where the real controller sees it), the shield keeps or asks for a stage that serves sg12 until
  it has crossed, its request passing the same transition check. Northbound trams stand at a platform over their
  loop while they call, so their call says nothing about when they leave. Shield v3 (11 Dec 2026) checks one in once
  it is released from the platform and within 20 m of the line, and serves it the same way. `tram_checkin_m = 0`
  and `tram_north_m = 0` turn priority off: r1 trained and was scored that way, and r2 and r3 trained with the
  southbound half only. The shield counts how often it overrode the policy.
- **What the policy reads (137 floats)**: only what the real controller has. Per loop: occupied now, time since it
  went on and off, onsets in the last 5, 15 and 60 s. Per signal group: its state and the time in it. The stage,
  the target stage, the time in the stage and a transition flag; two tram requests; the hour (sin, cos) and a
  weekend flag. No vehicle positions, queues or future arrivals.
- **Calls.** d4 calls sg2 and sg3, d5 calls sg4 and sg5. A tram calls while it is on its approach, a stand-in for
  the check-in the real controller gets. sg1, sg6 and the pedestrian groups sg7-sg10 have no loops and are on recall.
- **Demand, generator g1.** Poisson arrivals per movement at January's mean rate for the clock hour and day type
  (1-2 January count as weekend days), times one scale per episode drawn from 0.76-1.29: the 5-95 % range of
  January's daily totals over their day type's mean. One-hour episodes from a random hour. No platoons yet (g2) and
  no variation in turning shares beyond January's means.
- **Reward (training only):** -0.01 per vehicle stopped or crawling (< 2 m/s) per second, counting arrivals held
  outside and not trams at a platform; -0.1 per called group past a 90 s soft cap, per second. A tram is exempt
  only while its own platform holds it. Until a Codex review (11 Dec 2026), a northbound tram queued behind another
  at the platform was exempt too. On the 1,024 val hours under actuated, the fix adds 0.1 % to the queue count, in
  368 of the hours. r1-r4 trained with the old count; no score changes, since the reward is not scored.

`checks/check_env.py` (record `checks/env.json`; targets written before the first run):

| Part | Result |
|---|---|
| Safety: 200 one-hour episodes under a random masked policy (720,000 steps) | 0 conflicting greens, 0 short intergreens, 0 illegal actions; every observation finite and within [-1, 1]; masks as specified; **pass** |
| Masked actions refused: the same episodes, random actions masked or not | 534,267 masked actions taken, every one refused and held; 0 conflicts; **pass** |
| The shield's maximum wait: 50 episodes each under always-hold and three changing masked policies (a change asked for in 3 %, 10 % and 100 % of steps) | worst wait 149 s (hold 138, 3 % 144, 10 % 149, 100 % 144), bound 153 s (120 s + the longest transition); **pass**. Shield v2: 150 s; before tram priority: 146 s |
| Determinism | the same seed twice gives the same sha256; another seed a different one; **pass** |
| Demand: 24 weekday hours x 20 episodes | 181,201 arrivals vs 181,199.5 expected; every hour within 0.954-1.013; **pass** |

The max-wait part first ran only always-hold, where the policy never starts a transition. A Codex review of this
pull request found 154 s under a uniformly random masked policy. Before the fix, 100 episodes of each changing
policy reached 156-159 s; after it, 900 more (seeds 5000-5299) reached at most 153 s, exactly the bound. That is
its designed worst case: the shield acts at 121 s with a 14 s minimum green just begun, then 17 s of intergreen
and 1 s of red-amber. Two conflicting groups that reach their limits within one transition of each other could
still go past it, because one of them waits out the other's transition; it was not seen. The bound did not move.

For scale, not pass/fail: 21,400 steps a second through ctypes on one core. Mean control delay is 272 s under the
random masked policy, 112 s when holding (the shield alone changes stage) and 446 s cycling through the five stages
at 20 s each. Under shield v2 they were 255, 88 and 459 s; before any tram priority 192, 62 and 471 s. Two review fixes moved these. The free-flow baseline left out the flare's feeder, which charged every
east-approach vehicle 19.5-22.5 s of delay it never had; all three fell 8-9 s, and `tests/test_traffic.py` now
checks that a lone car on green has none on every road movement. The shield's new hold then took the random
policy from 201 s to 192 s. None of these is a SignalPilot baseline; the spec's baselines (the logged timing, the actuated
emulation, Webster fixed time, max-pressure) are not built in the env yet.

**PufferLib.** `signalpilot.h` and `signalpilot.ini` follow PufferLib 5.0's env interface at the pinned commit
(`puffer/PUFFERLIB_COMMIT`, `64e4570`). The pin moved on 10 Dec 2026 from `ea7f989` (14 Oct) to upstream's one
newer commit (9 Dec). That commit is kernel work in the trainer (`src/algo.cu`, `src/pufferl.cu`), which its author
puts at about 15 % faster with 20 % less VRAM. The env interface did not change.

The speed-up does not show here. Two 20-million-step runs on each pin, alternating, gave 164.8k and 171.1k steps a
second on the old pin and 166.9k and 165.9k on the new; wall times were 145-148 s on both. VRAM fell from 1.4 to
1.3 GB. The simulator on the CPU takes about three quarters of the time and training under a tenth, so faster
kernels cannot move the total. Each pin gave the same score twice from the same seed. The two pins differ slightly
from each other, because the new kernels add in a different order.

The pin moved anyway for the network. The same commit changes how a custom encoder works: it now keeps a reference
to the observation buffer instead of copying it. The spec's MLP needs a custom encoder, and writing it against the
old pin would mean porting it later. The A/B runs trained PufferLib's default network for 20 million steps each;
their checkpoints were deleted, and they are not rungs.

On this PC the CUDA toolchain is the micromamba env `puffer` (nvcc 12.9, clang 19, ccache); `link.sh` says how to
use it, and works around build.sh's `-lomp5` with a link-time shim in the PufferLib checkout. In a separate clone at
the pin, the trainer built with the env, and a 5-million-step smoke run took 32 s on the RTX 3080: about 165,000
steps a second and 1.3 GB of VRAM, with three quarters of the time in the env on 8 CPU threads, so the simulator
sets the pace, not the GPU. It had 0 conflicting greens and 0 illegal actions. The smoke runs are not rungs, and
their checkpoints were deleted. `./puffer train` ends with PufferLib's own eval; `signalpilot.ini` sets it to
1,024 one-hour episodes (PufferLib's default, 10,000, would add about 4 min). gcc 13.3 also compiled the CPU eval
binary (`src/puffercpu.c`, `-Wall`, no warnings from the env). The browser build needs emscripten, which is not
installed. (14 Dec 2026: built with emscripten 7.0.5 from emsdk; see `wasm/README.md`.)

**Open before training: which network.** The spec asks for an MLP of at most about 50 k weights that runs in numpy
and in `site/src/lib/nn`, and names r1 "PufferLib defaults". PufferLib 5.0's default is recurrent: a linear encoder,
two MinGRU layers of 128 and a linear decoder, 116,736 weights for this env. An MLP needs its own encoder in
PufferLib. r1 below used the default, as the spec's rung list says.

**Decided 11 Dec 2026: the 50 k budget is lifted.** The owner: "i feel like the spec was arbitrary? i cant seem to
understand why we couldnt expand it or allow for a bigger ai brain". The spec's only stated reason for the budget was
that the network must run in numpy and in `site/src/lib/nn`, which has no recurrent layer. A MinGRU layer is a few
lines in each, so the recurrent default (116,736 weights, 467 KB as float32) stays, and both runtimes gain the layer.

### First go/no-go: r1 (10-11 Dec 2026)

The owner approved one short training round to decide whether SignalPilot is worth continuing. The rule was written
down before r1's validation numbers were read (`puffer/rungs/go_nogo_rule.md`): go only if r1 cuts delay by at least
5 % against the actuated controller, its mean worst wait is no more than 10 s longer, and its tram delay no more
than 10 % longer.

The test is 1,024 one-hour simulated episodes on validation seeds, the same for every controller. None of them was
trained or tuned on these. PufferLib numbers its envs before seeding them, so its eval at `--env.seed=9000` plays
exactly the episodes that `score_val.py` replays in Python.

| Controller (`puffer/baselines.py`) | Mean delay (s/veh) | Tram delay (s) | Mean worst wait (s) | Stops/veh |
|---|---|---|---|---|
| Hold: only the shield changes stage | 53.4 | 49.2 | 136.8 | 0.66 |
| January fixed: each main stage gets its January median green | 23.0 | 23.3 | 78.1 | 0.66 |
| Actuated: gap-out 6 s, max-out at 3 x January's 95th-percentile green, tram priority | 20.5 | 23.7 | 79.2 | 0.62 |
| **r1** (PufferLib defaults, 50 M steps, 324 s) | **14.3** | 25.7 | 85.2 | 0.50 |

- Delay skill against actuated: 1 − 14.34 / 20.49 = **0.30**. The actuated delay's standard error is 0.15 s.
- Worst wait: 6.1 s longer than actuated (limit 10 s). Trams: 8 % slower (limit 10 %). Both pass, but both point the
  wrong way: the reward counts a tram like a car, and a reward rung should weight trams by passengers.
- The actuated controller's gap and a scale on its maximum greens were tuned on 128 train-seed episodes. The first
  tuning stopped at the edge of its range (gap 6 s); a wider range kept 6 s and raised the maxima, which took its
  delay from 21.0 to 20.5 s. r1's lead fell from 32 % to 30 %.
- 0 conflicting greens, 0 illegal actions. The shield never had to step in for r1; in 9 % of its steps stage
  control held back a request (minimum greens and transitions), against 5 % for actuated.
- Training curve (per-episode delay of each batch of 1,024 training episodes): 139, 68, 29, 19, 16, 15, 15, 15, 15,
  15, 14, 14, 14 s. It levelled off after about 20 M steps.
- What went wrong: the first validation eval ran without `--headless`. PufferLib's eval then draws a window and runs
  until it is closed. It sat on the owner's desktop for about 14.5 hours and gave nothing. The headless run took 25 s.

What this does not show. These are simulated hours from generator g1 (independent arrivals, no platoons, no
detector faults), scored against baselines I wrote. The spec's real tests are not built: the frozen `val1` bank, the
dev gate on January's real demand against the logged timing, max-pressure, and the clairvoyant tripwire, which is
there to catch a policy that wins by exploiting the simulator. A 30 % lead is large enough that the tripwire should
come before any claim; the next section runs it and the dev gate. The record is `puffer/rungs/r1.json`; the
checkpoint stays in `work/`.

### Reality checks on r1 (11 Dec 2026)

Three checks the spec asks for before any claim. Each rule was written before its check was built or run
(`puffer/rungs/tripwire_rule.md`, `devgate_rule.md`).

**The clairvoyant tripwire: does not fire.** The reference (`puffer/oracle.py`, `signalpilot/sp_oracle.c`) cheats on
purpose. Every second the stage can change, it copies the whole simulator with its random stream, so the copy sees
exactly the arrivals to come. It tries holding and each allowed stage, runs each copy 90 s ahead under the tuned
actuated controller, and keeps the option with the fewest vehicles stopped. The 90 s horizon was chosen on 32
train-seed episodes (`rungs/tripwire_tune.json`: 30 s 13.5, 60 s 12.6, 90 s 12.2, 120 s 12.7, 180 s 13.4 s delay).

| Same 1,024 validation hours | Mean delay (s/veh) | Tram delay (s) | Mean worst wait (s) |
|---|---|---|---|
| Actuated (the C port matches the Python one exactly: 20.494 s) | 20.49 | 23.7 | 79.2 |
| r1 | 14.34 | 25.7 | 85.2 |
| Clairvoyant reference (10.3 s of search per simulated hour) | 11.30 | 21.2 | 75.7 |

The tripwire fires if r1 is more than 5 % below the reference. It is 27 % above it: r1 has taken two thirds of the
way from actuated to a controller that knows the future. Nothing here suggests a leak or a simulator exploit. The
reference is a search, not the optimum, so this bounds r1 from above only loosely.

**r1 in numpy: matches PufferLib.** `puffer/mingru_np.py` runs r1's 116,736 weights in numpy (no PufferLib, no
torch). On the same 1,024 hours, sampling its actions as PufferLib's eval does: 14.43 ± 0.08 s against PufferLib's
14.34 s, 1.1 standard errors apart with independent random draws; tram delay, worst wait, stops and throughput agree
within 0.5 %. Taking the most likely action instead (argmax) gives 13.83 s; which of the two ships is chosen on train
seeds, not here.

**The dev gate on January's real demand: r1 fails.** The demand is January's own: every stretch of active control (32
of them, 616 hours, 239,384 arrivals), cut to start on a whole hour, its arrivals rebuilt from that day's loops with
the twin test's rules. The same arrivals meet each controller in the same simulator (`puffer/devgate_january.py`; the
env gained a replay mode that takes them in place of generator g1). Delay counts every car and bicycle that arrives
after a stretch's first 15 minutes.

| January, 616 h | Mean delay (s/veh) | Trams north / south (s) | South cars (sg6) p95 (s) | Worst p95 vs logged (s) |
|---|---|---|---|---|
| Logged timing, replayed second by second | 40.6 | 34.8 / 24.5 | 48.0 | 0 |
| Actuated | 23.9 | 45.6 / 23.9 | 62.0 | +14.0 (sg6) |
| January fixed | 27.2 | 45.0 / 23.9 | 56.9 | +11.9 (sg3) |
| **r1**, sampled as PufferLib plays it | **16.4** | 36.4 / **33.9** | **77.7** | **+29.7 (sg6)** |
| r1, argmax | 16.0 | 36.6 / 36.0 | 81.3 | +33.3 (sg6) |

The rule's four tests: (1) delay skill at least 0.01 against the logged timing and actuated: **0.60 and 0.31, pass**
(day-block 95 % intervals 0.51-0.65 and 0.29-0.33); (2) no group's 95th-percentile delay more than 10 s above the
logged timing's: **sg6 +29.7 s, fail**; (3) tram delay at most 10 % above the logged timing's: **+18.5 % (16-21 %),
fail**; (4) no more vehicles left inside at the end than the logged timing plus 1 %: pass. 0 conflicts, 0 illegal
actions; the shield stepped in 74 times in 616 hours. The bar is high: actuated would fail tests 2 and 3 too (south
cars +14.0 s, trams +17 %), and January fixed test 2 (sg3 +11.9 s).

The intervals resample whole service days (05:00 to about 01:00), the same days for every controller: 31 days, as
the 15th is two control segments. The first version resampled the 32 segments; a Codex review caught it. Re-run,
every result and test is the same and the intervals move by at most 0.005. Each record keeps its per-day sums.

What the two failures are:
- **Southbound trams.** r1 holds them: 33.9 s against 24.5 s for the logged timing and 23.9 s for actuated, with a
  95th percentile of 60 s against 26 s. The real controller pre-empts for them. In January a southbound tram reaching
  d2, 50 m before the line, found sg12 already green 87 % of the time, and 95 % waited at most 5 s. The spec puts
  that in the shield ("the shield enforces tram priority as the real controller does"), but the env's shield only
  capped a tram's wait at 90 s. That is my gap, not r1's.
- **South cars.** sg6 has no working loop, so r1 cannot see them; it learned to cut the north-south stage short when
  d4 is quiet, and the south approach pays. Their mean delay rises from 24 to 33 s while every other group's falls.
  The spec names exactly this: "A rung that cuts mean delay by starving a side movement fails."

What the replay favours, and what it does not show:
- The logged timing's 40.6 s is inflated. The west approach (sg1) has no loop, so its demand is a prior (Poisson at
  d5's rate), and the logged greens don't fit it: sg1's 95th percentile is 266 s under the logged timing. Skill
  against the logged timing (0.60) overstates r1; against actuated (0.31) it matches the simulated hours (0.30).
- Northbound trams leave their platform when the logged pulse ended, so they are timed to the logged greens: every
  other controller is 31 % worse than the logged timing for them, r1 only 4 %.
- The demand was shaped by the real controller's queues, as the rule says. This is the spec's gate, not proof for
  the street.

Records: `puffer/rungs/tripwire.json`, `tripwire_tune.json`, `r1_numpy_val.json`, `devgate_r1.json`.

### Shield v2: tram priority, and r1 re-scored under it (11 Dec 2026)

The env's shield now does what the spec asks: "the shield enforces tram priority as the real controller does". A
southbound tram within 220 m of its line (loop d1) gets a stage that serves sg12 until it has crossed (the env
section above has the details). The rule, written before any run with it, is `puffer/rungs/shield2_rule.md`. The
baselines were re-tuned under it on train seeds (actuated kept gap 6 s, max x3). r1 never trained with priority, so
its numbers below are a diagnostic, not a rung; r1's verdict stays the fail above.

| Under shield v2 | Val hours, mean delay (s/veh) | Val hours, trams (s) | January, mean delay (s/veh) | January, trams south (s) | January, south cars p95 (s) |
|---|---|---|---|---|---|
| Logged timing, replayed (no shield) | | | 40.6 | 24.5 | 48.0 |
| Actuated | 21.88 (v1: 20.49) | 23.4 | 25.7 | 23.5 | 60.5 |
| January fixed | 25.41 (v1: 22.97) | 23.1 | 30.2 | 23.5 | 56.8 |
| r1, sampled | 17.58 (v1: 14.43) | 21.7 | 20.8 | 23.6 | 81.4 |
| r1, argmax | 17.01 (v1: 13.83) | 22.4 | 20.6 | 23.6 | 85.0 |

- **Trams: fixed.** r1's southbound trams fall from 33.9 to 23.6 s on January, against 24.5 s for the logged timing.
  All trams together are 1.3 % above the logged timing (95 % interval -0.3 to +2.9 %), inside the 10 % limit.
- **South cars: still failing.** sg6's 95th percentile is 33.4 s above the logged timing's (limit 10 s). That is the
  policy's choice, not the shield's job, and needs a training rung.
- **The cost.** Priority holds greens for trams that are still up to 220 m away. Actuated pays 1.4 s on the val hours
  and 1.9 s on January. r1 pays more (3.1 s and 4.4 s), because it never learned to work with priority: the shield
  overrode about 5 % of its steps on the val hours. r1's lead over actuated is 0.20 on the val hours and 0.19 on
  January (interval 0.17-0.21), down from 0.30 and 0.31.
- **The gate under v2:** r1 passes tests 1, 3 and 4 and fails test 2. Actuated fails test 2 as well (sg6 +12.5 s),
  and January fixed fails it on sg3 (+10.9 s).
- `checks/check_env.py` passes under v2. The worst wait is 150 s (bound 153 s; 146 s before priority).

Records: `puffer/rungs/val_shield2.json`, `r1_numpy_val_checkin220.json`, `devgate_r1_shield2.json`.

### r2 and r3: trained under shield v2 (11 Dec 2026)

The owner approved two more short runs after r1 failed the dev gate. The rule was committed before either trained
(`puffer/rungs/r2_r3_rule.md`). Both use r1's recipe (PufferLib defaults, the MinGRU of 116,736 weights, 50 M steps,
train seeds) under shield v2. r3 also starts the reward's wait penalty at 60 s instead of 90 s, aimed at the south
approach. One run each (344 s and 322 s on the 3080), no reruns. **Neither passes the dev gate.**

| Under shield v2 | Val hours: delay (s/veh) | Val: mean worst wait (s) | January: delay (s/veh) | January: skill vs actuated | January: trams vs logged | January: south cars p95 vs logged (s) | Dev gate |
|---|---|---|---|---|---|---|---|
| Actuated | 21.88 | 84.1 | 25.7 | 0 | +16.3 % | +12.5 | would fail 2 and 3 |
| r1 (trained without v2) | 17.58 | 96.2 | 20.8 | 0.19 | +1.3 % | +33.4 | fails 2 |
| r2 | 16.41 | 88.5 | 19.4 | 0.25 | +4.5 % | +29.9 | **fails 2** |
| r3 | 18.28 | 66.2 | 20.7 | 0.20 | +12.5 % | +10.6 | **fails 2 and 3** |

Val numbers are the numpy port, sampling as PufferLib plays. PufferLib's own eval agrees: r2 16.32 s (0.8 standard
errors away), r3 18.30 s (0.2).

- **r2:** training with priority wins back most of what priority cost r1. Its skill over actuated is 0.25 on the
  val hours and on January (interval 0.23-0.26). Trams pass. The south cars are still starved: sg6's
  95th-percentile delay is 77.9 s against 48.0 s under the logged timing.
- **r3:** the 60 s cap reaches the south approach. sg6's 95th percentile falls to 58.6 s and its mean from 34.1 to
  27.8 s, 0.6 s short of the limit. Worst waits on the val hours fall from 88 s to 66 s, below actuated's 84 s. It
  costs 1.9 s of delay on the val hours. But **trams fail**: +12.5 % against the logged timing (interval 10.8-13.9
  %), all of it from northbound trams (42.7 s; logged 34.8 s, r2 38.0 s).
- **Why northbound trams.** In the replay they leave their platform when the logged d7 pulse ended, so they are
  timed to the logged greens; actuated takes 45.6 s with them. The shield gives them only the 90 s cap, but the real
  controller does more: when a northbound tram leaves the platform, sg11 was already green 59 % of the time in
  January, and 95 % waited at most 19 s. That is the spec's rule again, "tram priority as the real controller
  does", and the shield does not have it for this direction yet.
- Not gated, for the record: r3 taking its most likely action (argmax) has trams at +7.9 % and south cars at
  +10.5 s, so it misses only by 0.5 s. The rule gates the sampled play, and that is the verdict.

Records: `puffer/rungs/r2.json`, `r3.json`, `r2_numpy_val_checkin220.json`, `r3_numpy_val_checkin220.json`,
`devgate_r2.json`, `devgate_r3.json`. The checkpoints stay in `work/`.

### Shield v3 and r4: northbound tram priority (11 Dec 2026)

r3 failed on northbound trams, which the shield served only at its 90 s cap. The real controller serves them as
they leave the platform, so shield v3 does too. The rule was committed before anything ran (`puffer/rungs/
r4_rule.md`):
- A northbound tram checks in once released from its platform and within 20 m of the line. The shield then keeps
  or asks for a stage that serves it, as v2 does for southbound trams. With this off, v1 and v2 actuated reproduce
  their records exactly (20.494 and 21.884 s on the val hours).
- `checks/check_env.py` passes under v3 (worst wait 149 s, bound 153 s).
- Actuated is re-tuned under v3 on train seeds: gap-out 8 s, max-out x 3.
- r3 is scored as it is under v3, and counts as a candidate: the controller is the policy and its shield together.
- r4 is r3's recipe trained once under v3 (328 s on the 3080). PufferLib's eval and the numpy port agree (18.94 s
  both).

**Neither passes the dev gate, by 0.2-0.3 s.**

| Under shield v3 | Val: delay (s/veh) | Val: mean worst wait (s) | January: delay (s/veh) | January: skill vs actuated | January: trams vs logged | January: south cars p95 vs logged (s) | Dev gate |
|---|---|---|---|---|---|---|---|
| Actuated | 22.74 | 84.6 | 26.9 | 0 | +5.4 % | +13.6 | would fail 2 |
| r3 (trained under v2) | 18.87 | 66.5 | 21.5 | 0.20 | +4.1 % | +10.3 | **fails 2 by 0.3 s** |
| r4 | 18.94 | 64.9 | 21.4 | 0.20 | +5.3 % | +10.2 | **fails 2 by 0.2 s** |

- **Trams now pass.** Northbound trams take 37.7 s with r3 (42.7 s under v2) and 38.4 s with r4; the logged timing
  gives 34.8 s and actuated 39.1 s.
- **The south cars miss by a hair.** sg6's 95th-percentile delay is 58.3 s (r3) and 58.2 s (r4), against a limit of
  58.0 s (the logged 48.0 s plus 10 s). Every other group is inside its limit. Actuated misses by more (61.6 s).
- **Training under v3 changed nothing measurable.** r4 and r3 are within one standard error on the val hours and
  0.05 s apart on January. The shield does the work. r4's training curve was flat over its last 15 M steps (19.1-19.5
  s), so a longer run of the same recipe is unlikely to find 0.2 s.
- The rule says what happens now: both are logged as failures, and nothing more trains without the owner.

Records: `puffer/rungs/r4.json`, `r4_numpy_val_checkin220_north20.json`, `r3_numpy_val_checkin220_north20.json`,
`devgate_r4.json`, `devgate_r3_shield3.json`, `val_shield3.json`. The checkpoint stays in `work/`.

### r5: the wait penalty from 45 s (11 Dec 2026)

The owner approved one more run after r4 missed by 0.2 s. The rule was committed first (`puffer/rungs/r5_rule.md`):
r4 with the reward's wait penalty starting at 45 s instead of 60 s, one run, judged by the same gate under shield
v3. It is also the first rung trained with the corrected queue count (+0.1 %). **It fails, by more than r4.**

| Under shield v3 | Val: delay (s/veh) | Val: mean worst wait (s) | January: delay (s/veh) | January: skill vs actuated | January: trams vs logged | January: p95 vs logged, worst groups (s) | Dev gate |
|---|---|---|---|---|---|---|---|
| Actuated | 22.74 | 84.6 | 26.9 | 0 | +5.4 % | sg6 +13.6 | would fail 2 |
| r4 (penalty from 60 s) | 18.94 | 64.9 | 21.4 | 0.20 | +5.3 % | sg6 +10.2 | fails 2 by 0.2 s |
| r5 (penalty from 45 s) | 22.12 | 62.4 | 26.1 | 0.03 | +10.4 % | sg2 +19.1, sg3 +15.9; sg6 +3.4 | **fails 2 and 3** |

- **The south cars are fixed, and the cost lands elsewhere.** sg6's 95th percentile falls to 51.4 s (limit 58.0 s).
  But sg2 rises to 106.1 s (logged 87.0 s) and sg3 to 60.1 s (logged 44.2 s), and northbound trams to 41.5 s, so
  trams fail at +10.4 % (interval 9.3-11.4 %).
- **Most of the lead is gone.** Skill over actuated is 0.03 on the val hours and on January (interval -0.01 to
  0.06). The shield overrides 4.8 % of its steps on the val hours (r4: 2.7 %).
- It learned more slowly (72 s at about 8 M steps; r4 39 s) and was still improving at 50 M steps (22.7, 22.5,
  22.2 s), so this run says less about a 45 s cap than r4's said about 60 s.
- numpy and PufferLib agree (22.12 and 22.05 s, 0.3 standard errors).
- The rule says what happens now: r5 is logged as a failure, and nothing more trains without the owner.

Records: `puffer/rungs/r5.json`, `r5_numpy_val_checkin220_north20.json`, `devgate_r5.json`. The checkpoint stays in
`work/`.

### r6: the wait penalty from 52 s passes the dev gate (11 Dec 2026)

The owner approved one last value of this setting. The rule was committed first (`puffer/rungs/r6_rule.md`): r5
with the wait penalty starting at 52 s, roughly halfway between r4's 60 s and r5's 45 s. One run (331 s on the
3080), the same gate under shield v3, and the rule said beforehand that it would be the last value tried.
**r6 passes all four tests.**

| Under shield v3 | Val: delay (s/veh) | Val: mean worst wait (s) | January: delay (s/veh) | January: skill vs actuated | January: trams vs logged | January: worst group p95 vs logged (s) | Dev gate |
|---|---|---|---|---|---|---|---|
| Logged January timing | - | - | 40.6 | - | 0 | 0 | - |
| Actuated | 22.74 | 84.6 | 26.9 | 0 | +5.4 % | sg6 +13.6 | would fail 2 |
| r4 (penalty from 60 s) | 18.94 | 64.9 | 21.4 | 0.20 | +5.3 % | sg6 +10.2 | fails 2 by 0.2 s |
| r5 (penalty from 45 s) | 22.12 | 62.4 | 26.1 | 0.03 | +10.4 % | sg2 +19.1 | fails 2 and 3 |
| **r6 (penalty from 52 s)** | **20.11** | **62.6** | **22.9** | **0.15** | **+6.2 %** | **sg6 +3.1** | **passes** |

- **Test 1, delay:** 22.9 s a vehicle against 40.6 s for the logged timing and 26.9 s for actuated. Skill 0.44
  (day-block interval 0.33-0.51) and 0.15 (0.13-0.16).
- **Test 2, no group starved:** every group's 95th-percentile delay is below the logged timing's except the south
  cars, sg6, at 51.1 s against 48.0 s (+3.1 s, limit 10 s). sg2 is 67.5 s (logged 87.0 s), sg3 40.1 s (44.2 s).
- **Test 3, trams:** +6.2 % against the logged timing (interval 5.3-7.0 %, limit 10 %). Southbound 24.1 s,
  northbound 38.9 s.
- **Test 4:** 0.01 % of vehicles left inside at the end, as the logged timing. 0 conflicts, 0 illegal actions.
- **What it costs:** some of r4's lead (0.15 over actuated on January, r4 0.20) to keep every group inside its limit.
  On the val hours: skill 0.12 over v3 actuated, worst waits 62.6 s against 84.6 s, trams +2 %.
- numpy and PufferLib agree (20.11 and 20.05 s, 0.4 standard errors). The training curve was flat at the end
  (20.2-20.5 s).
- **Read it with care.** 52 s is the third value of this one setting tried against January (60, 45, 52 s), so
  January's pass is partly chosen on January. That is what the dev split is for, and the rule capped the tries,
  but February is the honest test. It has not been read.

By the rule, r6 is the candidate. Before any exam: the model folder, the clairvoyant tripwire under shield v3 and
the remaining checks (done below). Then the exam runs once on February, only with the owner's go-ahead.

Records: `puffer/rungs/r6.json`, `r6_numpy_val_checkin220_north20.json`, `devgate_r6.json`. The checkpoint stays
in `work/`.

### Before the exam: the tripwire under v3, what ships, the model folder (11 Dec 2026)

The owner approved building the model folder and re-running the tripwire before any exam. Each rule was committed
before its run.

- **The tripwire does not fire** (`puffer/rungs/tripwire_r6_rule.md`, `tripwire_r6.json`). `oracle.py` now takes the
  shield. The clairvoyant reference ran in r6's env: shield v3, searching from v3 actuated, horizon 60 s (chosen on
  32 train-seed hours, `tripwire_r6_tune.json`). On the 1,024 val hours it gets 13.70 s a vehicle, v3 actuated
  22.74 s, r6 20.05 s. r6 is 46 % above the reference; the tripwire fires only more than 5 % below it. r6 has gone
  30 % of the way from actuated to a controller that knows the future (r1, in its env: two thirds).
- **Argmax ships** (`puffer/rungs/r6_ship_rule.md`, `r6_ship.json`). On 1,024 train-seed hours, taking the most
  likely action gives 19.84 s a vehicle, sampling 20.14 s. Argmax also passes the four January tests on its own
  numbers: 22.8 s, skill 0.15 over actuated, south cars +2.7 s, trams +4.5 %.
- **r1 and r2 re-scored under shield v3**, so the ladder sits on one frozen set (`r1_numpy_val_checkin220_north20.json`,
  `devgate_r1_shield3.json`, and r2's). With v3's tram priority both pass the tram test (-4.0 % and -1.5 %) and
  still starve the south cars: sg6 +32.8 s and +29.1 s. Skill on the val hours: 0.21 and 0.26.
- **The model folder**, `models/signalpilot` (status in-progress): r6's 116,736 weights in `signalpilot_weights.npz`
  (exported unchanged; same logits as `mingru_np.py`), `signalpilot.py` (numpy only), `ratchet.yaml` with r1-r6, the
  card and a demo. February is unread, so the demo runs on three simulated val hours, one per time of day, drawn by
  a fixed seed. It replays each hour's 3,600 observations and reproduces every decision. In those hours SignalPilot
  gets 21.6, 18.5 and 29.7 s a vehicle against actuated's 23.9, 21.0 and 37.1 s.
- `puffer/train_rung.sh`: the launcher r2-r6 were trained with, now in the repository.

### The exam on February 2019 (16 Dec 2026)

Run once at 02:33 UTC, at 8c38e37. The owner gave the go-ahead on 15 Dec.
- **Before the run.** The rule (`puffer/rungs/exam_rule.md`), the harness (`puffer/exam.py`) and three new baselines
  were committed and pushed first.
  - Webster: a plan per clock hour and day type from January's mean flows and TrafficSim's 1,633.5 veh/h, written to
    `exam_webster_plan.json`.
  - Max-pressure: queues estimated from the loops, and from January's rates where there is no loop. Its 10 s slot
    was chosen on 128 train-seed hours (`exam_maxpressure_tune.json`).
  - Equal splits: 12 s each.
- **The clairvoyant reference on real demand.** `sp_oracle.c`'s `spo_decide` drives a live env, and the harness
  pushes the true arrivals 60 s ahead. At a 0 s horizon it is actuated, action for action.
- **The January dry run** (`exam_january_dryrun.json`) reproduced the dev gate: logged 40.63, actuated 26.91,
  SignalPilot 22.81 s/veh.

February: 28 days, 558 h, 236,372 arrivals. 95 % day-block intervals. Record: `puffer/rungs/exam.json`.

| Arm | Delay (s/veh) | SignalPilot's skill | Trams (s) | Worst p95 (s) | Stops | Ped. wait (s) | Shield |
|---|---|---|---|---|---|---|---|
| SignalPilot (r6, argmax) | 23.77 | - | 31.01 | 69.7 sg1 | 0.702 | 9.7 | 4.9 % |
| Webster | 26.87 | 0.101 to 0.129 | 31.22 | 95.5 sg2 | 0.698 | 11.1 | 0.8 % |
| Actuated | 28.23 | 0.128 to 0.183 | 31.26 | 92.3 sg1 | 0.756 | 10.3 | 0.7 % |
| Max-pressure | 30.25 | 0.179 to 0.251 | 31.33 | 126.0 sg2 | 0.824 | 9.5 | 0.8 % |
| Logged February timing | 72.72 | 0.559 to 0.747 | 29.56 | 875.0 sg1 | 1.363 | 8.6 | - |
| Equal splits | 97.25 | 0.677 to 0.806 | 30.84 | 1116.6 sg1 | 1.607 | 10.5 | 0.7 % |
| Clairvoyant (ceiling) | 18.27 | -0.347 to -0.264 | 29.35 | 59.5 sg2 | 0.557 | 9.0 | 0.4 % |

Verdicts:
- **Delay: win.** Every skill interval is above zero.
- **Trams: mixed.** +4.9 % against the logged timing (4.3 to 5.5 %), -0.8 % against actuated (-1.2 to -0.4 %).
- **Tripwire:** it does not fire; SignalPilot is 30 % above the ceiling.
- **January's four tests** all pass on February.

Per day, SignalPilot beats actuated on 26 of 28 days, losing on 16 and 24 Feb (weekends), and Webster on 27.

**The Shield column** counts seconds in which `sp_shield_request` forced a stage or refused a request. The rule's
wording ("forced or refused a stage") also covers the stage controller holding a request until minimum greens have
run (`TSStageState.overrides`), which the harness did not count (Codex review of PR 44). The holds' whole-run totals
are in the record: SignalPilot 13.7 %, actuated 5.6 %, Webster 3.0 %, max-pressure 6.1 %, equal splits 2.0 %,
clairvoyant 16.9 % of seconds. `exam.py` now records the per-second union. On January (dev,
`exam_shield_share_january.json`, every other number unchanged) it is 18.2 % for SignalPilot, 6.1 % for actuated,
3.5 % for Webster, 6.6 % for max-pressure, 2.4 % for equal splits and 17.2 % for the clairvoyant. February's union
would need a labelled re-score.

**The logged arm's west approach.** sg1 has no working loop, so its demand is simulated from January's averages.
The open-loop real timing can't clear it on busy weekdays: sg1 mean 143 s, worst vehicle 52 minutes. Equal splits
fail on the same days. Without sg1 the logged timing gets 28.2 s/veh (SignalPilot 21.7). It is a twin limit, not
the real controller's fault. The fairer comparisons are actuated and Webster.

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
| Determinism, 4 h Zurich run (p0.2) | identical sha256 everywhere | MSVC /O2 and /Od (Windows), gcc 13.3 -O2 and -O0 (Linux, WSL2), Python harness: all `85d21c2d…` (p0.1 `c964d7bc…`, p0 `11381cc5…`); **pass**. The script refuses to write a record from fewer than two native builds. macOS: not tested (no toolchain here). The browser build (emscripten 7.0.5, p1): same hash as gcc, `5b6cad75…`; **pass** (`checks/determinism_browser.json`) |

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

- A within-January holdout for p1; the merge braking, lockstep discharge and night d5 gap (`P1_PLAN.md`).
- Full-intersection SUMO scenarios; macOS determinism. (Browser determinism: done, `checks/determinism_browser.json`;
  musl's `exp` is 1 ulp off glibc's for 0.057 % of rates, which could change a Poisson draw about 3e-15 times an hour.)
- Generators g2 and g3, the val1 bank.
- The west approach's simulated demand: on busy February weekdays the replayed real timing can't clear it (see the
  exam). Worth a check against anything that sees that approach.
- The site does not show the instrument yet: SignalPilot stays in progress until the owner decides its status. The
  browser build (`wasm/`) and the instrument (`site/src/instruments/signalpilot/`) are done and tested.
- Real exam example hours: the licence bars committing them; a script that rebuilds them locally is not written.
- Action-by-action parity with PufferLib's own forward pass (today: matching delay on the val hours).

Credit: Genser, Makridis, Yang, Ambühl, Menendez and Kouvelas (ETH Zurich) for the data; Treiber, Hennecke and
Helbing for the IDM; Eclipse SUMO for the external reference.
