# The tripwire for r6 (written 11 Dec 2026, before the reference ran under shield v3)

`tripwire_rule.md` stands unchanged: the tripwire fires if the candidate's mean delay on the 1,024 val hours is more
than 5 % below the clairvoyant reference's on the same hours. It ran once, for r1, in r1's env (no tram priority),
and did not fire (r1 27 % above the reference).

r6 is the candidate now (`r6.json`), and it runs under shield v3. So the reference runs in r6's env:
- shield v3 (`tram_checkin_m = 220`, `tram_north_m = 20`), with the reward's corrected queue count, which the
  reference's search scores by;
- it searches from actuated as tuned under v3 (`val_shield3.json`: gap-out 8 s, max-out x 3);
- its horizon is chosen again on 32 train-seed episodes by the training reward, as for r1 (`tripwire_r6_tune.json`);
- r6's number is PufferLib's own eval on the val hours (20.048 s), as r1's was.

If it fires, nothing goes to the exam until an audit explains it. If the reference comes out weaker than v3
actuated, the reference is broken, not the tripwire passed.

    python oracle.py --tram-checkin 220 --tram-north 20 --val val_shield3 --policy r6 --out tripwire_r6 --tune
    python oracle.py --tram-checkin 220 --tram-north 20 --val val_shield3 --policy r6 --out tripwire_r6 --horizon H
