# Shield v3 and rung r4 (rule written 11 Dec 2026, before any run with either)

The owner approved this round on 11 Dec 2026, after r2 and r3 failed the January dev gate (`r2_r3_rule.md`). r3
came closest: its south cars (sg6) missed by 0.6 s, but its trams failed at +12.5 % against the logged timing, all
from northbound trams (42.7 s; logged 34.8 s). Shield v2 gives southbound trams the real controller's priority and
northbound trams only the 90 s cap. The spec says "the shield enforces tram priority as the real controller does",
so v3 finishes that. It is an env fix, like v2.

## Shield v3: northbound tram priority

What it does, fixed before it runs:
- A northbound tram (sg11's movement) checks in once it is released from its platform and its front is within 20 m
  of the stop line. The platform holds its front 5 m before the line, over loop d7, so its call says nothing about
  when it will leave; its release does. In January, when a northbound tram left the platform, sg11 was already green
  59 % of the time, and 95 % waited at most 19 s: the real controller serves it as it leaves.
- 20 m is chosen, not tuned. In the January replay every northbound tram is released at the platform, 5 m out, so
  any value from 5 m up gives the same gate result. Only generated trams in training, released before they reach
  the platform, see the difference.
- While trams are checked in, the shield keeps a stage that serves as many of them as any stage does, or asks for
  the one that does (most other called groups first), until they have crossed. With one southbound tram this is v2
  exactly. Its requests pass the same transition check as every other request; the max-wait rule still comes first.
- `tram_north_m = 0` turns it off: r1-r3's env. With it off, v1 and v2 actuated reproduce their records on the
  1,024 val hours (20.494 s and 21.884 s), checked before this was written.
- sg11 shares stage 0 with sg6, the south cars. So priority for northbound trams may help sg6 too, or it may cost
  other groups. That is what the scoring finds out.

## How it is scored

- The baselines are re-tuned under v3 on train seeds (`score_val.py --tram-checkin 220 --tram-north 20 --out
  val_shield3`); nothing is tuned on January or the val hours.
- **r3 under v3.** r3 is scored as it is, under v3, on the val hours and on January. It counts as a candidate:
  the controller is the policy and its shield together, and this rule is fixed before r3 runs under v3.
- **r4:** r3's recipe trained under v3. One change from r3: `tram_north_m = 20` (the env's default now). Everything
  else as r3 (`r3.json`): PufferLib 5.0 at the pin, the default MinGRU of 116,736 weights, its default
  hyperparameters, `soft_cap_s = 60`, `tram_checkin_m = 220`, train seeds 1000+, 50 million steps, one run, no
  reruns.
- Both are scored the same way, under v3:
  - **Simulated hours:** the 1,024 val hours, numpy port sampling as PufferLib plays (`score_policy.py
    --tram-checkin 220 --tram-north 20`), against `val_shield3.json`. PufferLib's headless eval is r4's parity
    check. The go/no-go tests are reported against v3 actuated, as information.
  - **The verdict: the January dev gate**, `devgate_rule.md` unchanged (all four tests; sampled actions; the logged
    replay and v3 actuated as references).

## What happens next, fixed now

- If both pass, which one ships is chosen later on sel seeds (7000+), never on February.
- If one passes, it is the candidate; the other is logged as tried.
- If neither passes, both are logged as failures and nothing more trains without the owner.
- February is not read by any of this. The exam runs once, only with the owner's go-ahead.
