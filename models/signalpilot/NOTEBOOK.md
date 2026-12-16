# SignalPilot lab notebook

The detailed log, with every number, is `shared/traffic/README.md` (the traffic platform) and its rung records in
`shared/traffic/puffer/rungs/`. This notebook is the short version, enough to resume.

## Where it stands (11 Dec 2026)

- Data gate passed on January only (`shared/traffic/trafficdata/GATE.md`). Licence InC-NC: no raw data in git or on
  the site. Two of four car approaches have no working loop. No out-of-site exam: no second site passed.
- TrafficSim p1, calibrated on January, passes the January twin test and every physics check (p0.2 failed the twin).
- The env (`shared/traffic/puffer/signalpilot/`) passes its checks: 0 conflicting greens in 10^6 random steps, worst
  wait within the shield's bound.
- Six rungs trained (r1-r6), each about 5.5 minutes on the RTX 3080 under PufferLib `64e4570`. r1-r5 fail the January
  dev gate; r6 passes it and is the candidate.
- The model folder holds r6's weights, a numpy-only module and a demo on three simulated val hours.
- **Not done:** the exam (February, once, owner's go-ahead), the site instrument, a browser build, action-level
  parity with PufferLib's own forward pass.

## The rungs, in one line each

- r1, PufferLib defaults: 30 % below actuated on simulated hours, but on January it starved southbound trams and the
  south cars. The trams were the env's fault (no tram priority in the shield): shield v2 added it.
- r2, r3 (shield v2; r3 with the wait penalty from 60 s instead of 90 s): r2 still starves the south cars; r3 nearly
  fixes them but slows northbound trams. Shield v3 adds northbound tram priority.
- r4 (shield v3, penalty from 60 s): misses one test by 0.2 s on the south cars.
- r5 (penalty from 45 s): fixes the south cars, overshoots onto sg2, sg3 and trams.
- r6 (penalty from 52 s, the last value of this setting, said before training): passes all four tests.

## Gotchas

- Launch WSL training from PowerShell, not Git Bash (it rewrites `/mnt/c` paths). `puffer eval` needs `--headless`.
- PufferLib 5.0 writes checkpoints as flat float32 files; the order is encoder, decoder, MinGRU 0, MinGRU 1
  (`shared/traffic/puffer/mingru_np.py`).
- Training logs are UTF-8 with a byte-order mark.
- The tram queue count in the reward was fixed after r4 (a tram queued behind another at the platform now counts);
  r1-r4 trained with the old count.

## 14 Dec 2026: the browser build and the site instrument

- Built and tested, not shown: SignalPilot stays in progress, and the site skips in-progress models.
- `shared/traffic/wasm/`: the env's C (trafficsim.h, sp_core.h, sp_site.h via sp_lib.c, shield v3) compiled with
  emscripten 7.0.5 from emsdk, 47.7 kB (23.1 kB gzipped), committed in `site/public/instruments/signalpilot/`.
  The 4 h determinism scenario gives `5b6cad75…`, as gcc. musl's exp is 1 ulp off glibc's for 0.057 % of rates
  (about 3e-15 per hour of changing a Poisson draw); float32 sin and cos are identical.
- `web/export_instrument.py` writes the instrument's data: f32 weights (float16 moves a logit by up to 8.2e-3, the
  smallest top-2 gap on the example hours is 1.2e-3), ten golden hours, the three example hours, the site's layout.
- `npm test`: ten golden hours bit for bit against `spenv.py` (obs, masks, loops, signals, waits, vehicles, stats);
  the actuated and SignalPilot ports pick the Python action every second; the three example hours give 10,800 of
  10,800 numpy actions.
- "Run the lights" (`site/src/instruments/signalpilot/ui.ts`): the visitor picks stages through the mask and shield;
  SignalPilot and actuated run the same simulated hour on identical arrivals. Hours come from g1 with seeds
  `5000 * 1000003 + k` (no bank uses 5000). The real controller is shown only as January's 40.6 s/veh. In Chromium
  the example hours end on Python's delays to three decimals.
- Speed: the wasm env runs at about the native harness's pace (54.6k vs 48.6k steps/s on one hour, 31.7k vs 32.5k on
  a congested one). A page hour (3 envs, 2 forward passes, actuated) takes 2-5 s of compute.
- Still not done: the exam; action-level parity with PufferLib's own forward pass.

## 16 Dec 2026: the exam on February 2019, once

- The owner gave the go-ahead on 15 Dec, after PR 41 merged. Order kept:
  1. The rule (`shared/traffic/puffer/rungs/exam_rule.md`).
  2. Three new baselines in `baselines.py`: Webster per clock hour, max-pressure on loop-based queue estimates (10 s
     slot, chosen on 128 train-seed hours), and equal 12 s splits.
  3. `spo_decide`, so the clairvoyant reference can drive a live env. At a 0 s horizon it is actuated, action for
     action (test in `tests/test_traffic.py`).
  4. The harness `exam.py`.
  5. A dry run on January that reproduced the dev gate to 0.01 s.
  6. Commit and push (8c38e37), then the one run (02:33 UTC, 6 minutes on 14 cores).
- February: 28 days, 558 h, 236,372 arrivals. Delay (s/veh): SignalPilot 23.8, Webster 26.9, actuated 28.2,
  max-pressure 30.3, logged 72.7, equal splits 97.3, clairvoyant 18.3. Delay verdict **win**: every skill interval
  is above zero. Trams **mixed**: +4.9 % against logged, -0.8 % against actuated.
- Where it is weak:
  - Weekends: 24.6 against actuated's 25.2. It loses to actuated on 16 and 24 Feb.
  - Northbound trams: 37.9 against 34.4 s.
  - The shield acts in 4.9 % of seconds.
  - Pedestrians wait 1.1 s longer than under the logged timing.
- Gotcha: the logged arm's 72.7 s is the west approach (sg1, no loop, demand simulated from January's averages).
  The open-loop real timing can't clear it on busy weekdays: sg1 mean 143 s, worst vehicle 52 minutes; equal splits
  blow up on the same days. Without sg1 the logged timing gets 28.2 s/veh. Don't quote the 67 % gain over the real
  controller as a real-world number.
- Gotcha (Codex review of PR 44): the exam's "shield share" counted only `sp_shield_request`'s forced stages and
  refusals, not the stage controller's minimum-green holds (`overrides`), which the rule's wording also covers.
  Reported from the record's whole-run totals (SignalPilot 13.7 %, actuated 5.6 %). `exam.py` now records the
  per-second union: January (dev) 18.2 % against 6.1 %. February's union would need a labelled re-score.
- Released as v1.0 (owner, 15 Dec: "i feel like we can still release... a project that's meant to build and expand
  over time"). Released here means graded once with wins and losses published, not finished. The model page's live
  section gained an optional `live` title and note in model.yaml: the default ("real exam examples", "error bars")
  is not true for a controller run on simulated hours.
- Not done: real exam example hours (the licence bars committing them: needs a local rebuild script); a check of the
  west approach's simulated demand; action-level parity with PufferLib.
