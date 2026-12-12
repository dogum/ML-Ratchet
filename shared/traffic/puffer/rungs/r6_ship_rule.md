# What ships from r6 (rule written 11 Dec 2026, before any of it was scored)

r6 passed the January dev gate (`r6.json`, `devgate_r6.json`) and is the candidate. The owner approved building the
model folder (`models/signalpilot`) before the exam. Two choices are left, fixed here.

**1. Sampled or most-likely actions.** PufferLib's eval and the dev gate run the policy with sampled actions. The
README (r1) said the choice between that and taking the most likely action (argmax) is made on train seeds.
- Both are scored with `score_policy.py --seeds train --tram-checkin 220 --tram-north 20`: 1,024 train-seed hours
  (`1000 * 1000003 + i`), never val, never January, never February.
- Argmax ships if its mean delay on those hours is lower than sampled's. A tie at the reported precision keeps
  sampled, which is what the gate judged.
- Argmax must also pass the four January tests of `devgate_rule.md`, unchanged, on its own numbers, which
  `devgate_r6.json` already holds (`r6_argmax`). If it fails any, sampled ships.

**2. The demo's examples, until the exam.** The model contract wants real exam examples. February is unread, so
until the exam the demo runs on three simulated val hours, replaced by February hours once the exam has run.
- Strata, by the hour the episode starts: morning (6-9 h), daytime (10-15 h), evening (16-19 h).
- One val episode per stratum, drawn with `numpy.random.default_rng(2026)` from that stratum's episodes in seed order.
  Never picked by result.
- Each example records what the numpy policy saw and did while it drove TrafficSim for that hour, and the env's
  outcome next to v3 actuated on the same arrivals. The demo replays the observations through the shipped weights
  and checks every decision.
