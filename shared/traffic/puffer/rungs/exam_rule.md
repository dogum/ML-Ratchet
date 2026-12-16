# SignalPilot's exam on February 2019 (rule written 15 Dec 2026, before February is read for the exam)

The owner gave the go-ahead on 15 Dec 2026. This rule, the harness (`puffer/exam.py`) and the new baselines are
committed and pushed before `exam.py --month feb` runs. February's loops and signals are read once, by that run.
The release choice was committed before this rule: r6 with argmax actions (`rungs/r6_ship.json`), shipped as
`models/signalpilot/signalpilot_weights.npz`. Nothing in this rule, the model or its settings changes after the
run.

## Demand and simulator

- **Segments.** February's active-control periods, found and cut as for January's dev gate (`twin.segments`): each
  starts on a whole clock hour and lasts at least 2 h.
- **Arrivals.** Each segment's arrivals are rebuilt from that day's loops with the twin test's rules and January's
  options (`twin.rebuild`, the same `OPTS` as the dev gate). The random stream is seeded with `[20190201, k]` for
  segment k.
- **Day type.** Saturday and Sunday are weekend days. February 2019 has no public holiday in Zurich.
- **Simulator.** TrafficSim physics p1 and the SignalPilot env with shield v3 (`tram_checkin_m` 220, `tram_north_m`
  20). Scoring skips the same 15-minute warm-up at the start of each segment as the dev gate.

## The seven arms (the spec's list)

All arms meet the same arrivals. Every arm except the logged replay runs in the env, under the same shield.

1. **SignalPilot:** `models/signalpilot/signalpilot.py` with the shipped weights, argmax actions.
2. **Logged:** February's real signal timings, replayed open-loop as in the dev gate. It is not under the shield.
3. **Actuated:** `baselines.Actuated` with shield v3's tuning (`rungs/val_shield3.json`: gap 8 s, maxima ×3).
4. **Webster:** fixed time, one plan per clock hour and day type, from January's mean arrivals (`sp_site.h`,
   aggregates) and TrafficSim's saturation flow (1,633.5 veh/h per lane, `checks/discharge.json`).
   - The critical flow ratio of each main stage is the busiest of its approaches. North-south: the north and south
     approaches. East-west: the west and east approaches. Each approach is treated as one lane: the east flare is
     30 m long.
   - The lost time L is the sum of the intergreens of the two main-stage changes (`site_zurich.json`).
   - The cycle is C = (1.5 L + 5) / (1 - Y), kept between 30 and 120 s (120 s if Y >= 0.9).
   - The two main stages share C - L in proportion to their flow ratios.
   - Stage order, tram priority and tram stages are as in `baselines.JanuaryFixed`.
   - The plans are written to `rungs/exam_webster_plan.json` before February is read.
5. **Max-pressure** (Varaiya 2013). It switches between the two main stages, choosing the one with the larger
   estimated queue on its approaches (downstream space is treated as free: the exits do not back up in TrafficSim).
   - **Queue estimates** use what a real controller has.
     - The north (d4) and east (d5) approaches add one vehicle for each loop actuation.
     - The west and south approaches have no working loop. They add January's mean arrival rate for the clock hour.
     - Every approach empties at the saturation flow while its stage is green.
   - **Decisions.** After the actuated controller's minimum greens, it decides every Δ seconds. Tram handling is as
     in `baselines.Actuated`.
   - **Tuning.** Δ is the one tuned setting. It is chosen from {1, 2, 3, 5, 8, 10, 15, 20} s by mean delay on the
     same 128 train-seed episodes that tuned actuated control, and written to `rungs/exam_maxpressure_tune.json`
     before February is read.
6. **Equal splits** (the dumb baseline): both main stages held for the same green, 12 s. That is the mean of
   January's two main-stage median greens, so the cycle length stays January's. Otherwise as `baselines.JanuaryFixed`.
7. **Clairvoyant reference** (a ceiling, not a controller): `signalpilot/sp_oracle.c`, horizon 60 s
   (`rungs/tripwire_r6_tune.json`). It is searched from the tuned actuated controller, and knows February's true
   arrivals 60 s ahead.

## Metrics (the spec's list)

- **Mean control delay** (s/vehicle), for cars and bicycles. Delay is the time from scheduled arrival to exit, minus
  the free-flow time. It counts vehicles that arrive after the warm-up and leave before the segment ends, as in the
  dev gate.
- **Group delays:** for each vehicle signal group, the 95th-percentile and the maximum vehicle delay. The worst
  group is reported.
- **Stops per vehicle**, **tram delay** (s/tram, by direction too) and the **share of vehicles still inside** at
  segment ends.
- **Pedestrian wait** for crossings sg7-sg10. Pedestrians aren't simulated and aren't detected, so this is the
  expected wait of a pedestrian arriving at a uniformly random time: the sum of r^2 / 2 over that group's non-green
  intervals r, divided by the scored time. It is computed from each arm's signal timeline (the logged one for the
  logged arm).
- **Shield share:** seconds in which the shield forced or refused a stage, divided by the scored seconds (env arms
  only).
- **95 % intervals:** a day-block bootstrap, as in the dev gate (4,000 resamples, seed 7, whole service days). It
  gives intervals for SignalPilot's delay skill (1 - D_SignalPilot / D_arm) against each other arm, and for its
  tram-delay ratio against the logged and actuated arms.

## What is reported (`rungs/exam.json`, the card and `model.yaml`)

Verdicts follow `docs/model-contract.md`:
- **Mean delay row** (published = logged, classical = actuated, dumb = equal splits).
  - **win** if the interval of SignalPilot's skill is above 0 against all five controllers: logged, actuated,
    Webster, max-pressure and equal splits.
  - **loss** if equal splits beats SignalPilot (its interval is below 0), or if all five intervals are below 0.
  - **tie** if all five intervals contain 0.
  - **mixed** otherwise.
- **Tram row.**
  - **win** if SignalPilot's tram-delay ratio is below 1 against both the logged and actuated arms (upper bound
    below 0).
  - **loss** if the ratio is above 1 against both.
  - **tie** if both intervals contain 0.
  - **mixed** otherwise.
- **Information only:** the worst group's 95th percentile against the logged replay, pedestrian wait, stops, the
  shield share and the clairvoyant ceiling.
- **January's four dev-gate tests, re-applied to February:** reported pass or fail, as information. They are not a
  second gate.
- **Tripwire:** if SignalPilot's mean delay is more than 5 % below the clairvoyant reference's, the result is
  flagged for an audit (a leak or a simulator exploit). It is still published.

## What the run cannot change

The exam chooses nothing. There is no retraining, no other rung, no other ship mode, and no change to the shield or
the baselines after it. The result is published whatever it shows, wins and losses alike, on the card, in
`model.yaml` and in the pull request.

If the run stops on a software error before it writes its record, the bug is fixed without changing anything this
rule sets, and the run is repeated. Every attempt is logged in the record. A result that looks wrong is reported,
not fixed. Any later change is a new, labelled re-score that sits beside this one.

## Before February: the dry run on January

The harness runs first on January (dev), the same way: `exam.py --month jan`, written to
`rungs/exam_january_dryrun.json`.
- Its logged, actuated and SignalPilot arms must match the dev-gate records (`devgate_r6.json`, `r6_ship.json`).
- The clairvoyant arm with a 0 s horizon must match the actuated arm exactly.

Caveats, stated now:
- The demand is rebuilt from loops that saw the real controller's queues, and the west and south approaches have
  no working loop (they use priors). Every arm meets demand shaped by the real controller.
- Undetected movements are simulated, and the real controller was never replaced.
- This is a grade in simulation, not proof for the street.
