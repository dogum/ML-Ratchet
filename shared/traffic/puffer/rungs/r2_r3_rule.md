# Rungs r2 and r3 (rule written 11 Dec 2026, before either was trained)

The owner approved two short training runs after r1 failed the January dev gate (11 Dec 2026). r1 failed on two
counts: southbound trams, which shield v2 now handles (`shield2_rule.md`), and the south approach's cars (sg6, no
working loop, p95 +29.7 s against a 10 s limit). These two rungs test whether training fixes the second.

What each changes, everything else as r1 (`r1.json`: PufferLib 5.0 at the pin, its default MinGRU network of
116,736 weights, its default hyperparameters, train seeds 1000+, 50 million steps, one run each, no reruns):
- **r2:** trained under shield v2 (`tram_checkin_m = 220`, the env's default now). One change from r1.
- **r3:** r2 plus `soft_cap_s = 60` (was 90). The reward's -0.1 per called group per second now starts at 60 s of
  waiting. Why 60: under the logged timing sg6's 95th-percentile delay on January is 48 s, and the gate's limit is
  58 s. This number comes from January's dev data; January is the dev split, so that is allowed, and it is said here.

How each is scored, the same way for both, all under shield v2:
- **Simulated hours:** the 1,024 val hours (9000 * 1000003 + i). The numpy port (`score_policy.py --tram-checkin
  220`), sampling as PufferLib plays, against the v2 baselines in `val_shield2.json` (actuated 21.88 s). PufferLib's
  own headless eval on the same hours is the parity check. The go/no-go rule's three tests (`go_nogo_rule.md`) are
  reported against v2 actuated, as information.
- **The verdict: the January dev gate**, with `devgate_rule.md` unchanged (all four tests; sampled actions; the
  logged replay and v2 actuated as references). A rung passes only if all four hold.

What happens next, fixed now:
- If both pass, neither is chosen here. Which one ships is chosen later on sel seeds (7000+), when the model folder
  exists, and never on February.
- If one passes, it is the candidate; the other is logged as tried.
- If neither passes, both are logged as failures and nothing more trains without the owner. The report says which
  test failed and by how much.
- February is not read by any of this.
