# Rung r5 (rule written 11 Dec 2026, before it was trained)

The owner approved r5 on 11 Dec 2026, after r3 and r4 missed the January dev gate under shield v3 by 0.3 and 0.2 s
(`r4_rule.md`, `r4.json`). Both passed three of the four tests. They failed test 2 on the south approach's cars
(sg6, no working loop): a 95th-percentile delay of 58.3 and 58.2 s against a limit of 58.0 s (the logged timing's
48.0 s plus 10 s).

What r5 changes, everything else as r4 (`r4.json`: PufferLib 5.0 at the pin, its default MinGRU of 116,736
weights, its default hyperparameters, shield v3 with `tram_checkin_m = 220` and `tram_north_m = 20`, train seeds
1000+, 50 million steps, one run, no reruns):
- **`soft_cap_s = 45`** (was 60). The reward's -0.1 per called group per second now starts at 45 s of waiting. One
  change from r4.
- Why 45: moving the cap from 90 s to 60 s took sg6's 95th percentile from 77.9 s (r2) to 58.6 s (r3), with 60 s
  just above the logged 48.0 s. 45 s puts the penalty's start below the logged 95th percentile. It is a judgement,
  not a fit: it comes from January's dev results, which is allowed, and it is said here. A lower cap may cost other
  groups or mean delay; the gate checks every group.

How it is scored, as r4, all under shield v3:
- **Simulated hours:** the 1,024 val hours, numpy port sampling as PufferLib plays (`score_policy.py
  --tram-checkin 220 --tram-north 20`), against `val_shield3.json`. PufferLib's headless eval is the parity check.
  The go/no-go tests are reported against v3 actuated, as information.
- **The verdict: the January dev gate**, `devgate_rule.md` unchanged (all four tests; sampled actions; the logged
  replay and v3 actuated, tuned in `val_shield3.json`, as references).

What happens next, fixed now:
- If r5 passes, it is the candidate. Before any exam, the model folder and the remaining checks get built, and the
  exam runs once, only with the owner's go-ahead. February is not read by any of this.
- If it fails, it is logged as a failure, the report says which test failed and by how much, and nothing more
  trains without the owner.
