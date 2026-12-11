## 8. GridPulse  (`gridpulse`)

GridPulse (grid platform) adapter, GB events. Read-only use of models/gridpulse/training and shared griddata.

Rows = (event, N) with N = seconds of frequency seen after onset, N in {10, 60} (the exam's inertia rows).
Features = the model's own 86 inputs (dataset.features with ctx: window, is_gb, N, demand).
Targets = the model's own log_loss (MW) and log_E (inertia, MW s).
Dev = the 4 GB dev events (GB_DEV); exam = the 412 GB exam events (410 with NESO inertia; loss labels by tier).
G-sim context = simulated GB events from the release's banks (train_p1 + train_p1b) built exactly as train.py builds
an epoch (DS.make: phase, real quiet noise, onset; demand x N(1, 0.03), 25 % unknown), N fixed to 10 or 60 per row.

Paths (repository): the training code is models/gridpulse/training (its _paths.py puts shared/grid on sys.path). The
released rung r5 is read by evaluate.load('r5') from the model's training workspace (WORK/ckpt/r5.pt), and the frozen
simulated set from WORK/data/val_p2s.npz; banks from WORK too. None of these is in the repository: the release ships
the same network as numpy weights (gridpulse_weights.npz).

- Feature table: 86 columns. Dev rows: 8. Exam rows: 824 (412 bootstrap units).
- Fitted targets: `log_E` (reg), `log_loss` (reg).
- Scored items (metric): inertia N=10 (mape); inertia N=60 (mape); MW lost medium N=60 (mape); MW lost medium N=10 (mape); MW lost low N=60 (mape); MW lost low N=10 (mape).
- Headline: mean of MdAPE (%) over GB inertia at N=60 s, inertia at N=10 s and MW lost (medium-confidence labels, N=60) (negated).
- Bootstrap unit: per exam unit; 412 units.
- Card baselines re-scored beside the arms: constant 230 GW s / dev-median loss (dumb), k x demand / RoCoF with 230 GW s (classical).
- C-dev: no (the card has no dev-fitted classical learner).
- LC k values: none (dev too small).

**Tuning results (dev and frozen simulated set only):**

- P on dev: headline -17.7326. P on the 400 frozen-sim rows: -14.0327.
- G-dev cross-validation inside dev: raw -25.5102; norm -25.3291 -> **norm**.
- G-sim on the frozen simulated set: raw@1024 -15.3771; norm@1024 -15.5083; raw@2048 -14.5733; raw@4096 -14.2335; raw@8192 -14.4521 -> **raw @ 4096 rows**.

