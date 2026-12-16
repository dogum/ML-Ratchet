# Rung r6 (rule written 11 Dec 2026, before it was trained)

The owner approved r6 on 11 Dec 2026, after r5 failed the January dev gate (`r5_rule.md`, `r5.json`). The reward's
wait penalty has now been tried at three starting points, all under shield v3 except r3's training:
- 60 s (r3, r4): every test passes but test 2, on the south approach's cars (sg6), by 0.3 and 0.2 s.
- 45 s (r5): sg6 passes (+3.4 s), but sg2 (+19.1 s), sg3 (+15.9 s) and trams (+10.4 %) fail, and skill over
  actuated falls to 0.03.

What r6 changes, everything else as r5 (`r5.json`: PufferLib 5.0 at the pin, its default MinGRU of 116,736
weights, its default hyperparameters, shield v3 with `tram_checkin_m = 220` and `tram_north_m = 20`, the corrected
queue count, train seeds 1000+, 50 million steps, one run, no reruns):
- **`soft_cap_s = 52`** (was 45). One change from r5. 52 s is roughly halfway between the two tried values, chosen
  without any further run. It comes from January's dev results, which is allowed, and it is said here.

How it is scored, as r4 and r5, all under shield v3:
- **Simulated hours:** the 1,024 val hours, numpy port sampling as PufferLib plays (`score_policy.py
  --tram-checkin 220 --tram-north 20`), against `val_shield3.json`. PufferLib's headless eval is the parity check.
  The go/no-go tests are reported against v3 actuated, as information.
- **The verdict: the January dev gate**, `devgate_rule.md` unchanged (all four tests; sampled actions; the logged
  replay and v3 actuated, tuned in `val_shield3.json`, as references).

What happens next, fixed now:
- This is the last value of this setting to be tried. Each try is another look at January's dev data; the gate is
  not to be passed by trying values until one squeaks through.
- If r6 passes, it is the candidate. The model folder and the remaining checks are built before any exam, and the
  exam runs once, only with the owner's go-ahead. February is not read by any of this.
- If it fails, it is logged as a failure with the test and margin, training stops, and any further idea is a bigger
  change put to the owner first.
