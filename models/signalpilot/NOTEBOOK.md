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
