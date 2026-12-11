## 13. EnergyNet  (`energynet`)

EnergyNet (vehicle platform) adapter. Read-only use of models/energynet/training and its workspace.

Rows = trips. Features = the model's own assembled input vector (dataset.assemble with the record's tiers).
Target = the model's own: log(true energy / physics estimate E_phys).
Exam = VED exam trips (the headline rows; EPA/heavy-duty exam sets are not used here), a FIXED subsample of at most
8 trips per exam car (seed 20261118) to fit the CPU budget; P is scored on the same subsample.
Dev = the 16 VED dev cars' 1,498 trips (VED dev protocol). Bootstrap and dev CV are grouped by car.

Paths (repository): the training code is models/energynet/training (its _paths.py puts shared/vehicle on sys.path).
Banks (data/bank_*), real trips (data/real_ved_*.npz, *_meta.parquet, exam_ved.parquet) and checkpoints (ckpt/) are in
the model's training workspace. P is the rung r6_ens: EnergyNet v1.0. The repository now releases v2.1 (weights/r15_s*),
so rerunning P needs the v1.0 checkpoints in WORK/ckpt. The rung list is WORK/rungs.json if present, else the shipped
training/ratchet.json.

- Feature table: 149 columns. Dev rows: 1496. Exam rows: 2549 (350 bootstrap units).
- Fitted targets: `lr` (reg).
- Scored items (metric): ICE (mape); HEV (mape); PHEV (mape); EV (mape); all trips (mape); log ratio (rho, mdae).
- Headline: mean of the per-trip MdAPE (%) over the ICE, HEV and PHEV exam groups (negated: higher is better); EV (2 Leafs) reported, not in the headline.
- Bootstrap unit: per exam unit; 350 units.
- Card baselines re-scored beside the arms: label fuel economy (classical), VSP MOVES-like (classical), class median (dumb), physics estimate alone.
- C-dev: no (the card has no dev-fitted classical learner).
- LC k values: [5, 10, 20, 40, 80, 160, 320, 640, 1280].

**Tuning results (dev and frozen simulated set only):**

- P on dev: headline -13.1928. P on the 400 frozen-sim rows: -12.2928.
- G-dev cross-validation inside dev: raw -14.8642; norm -14.7072 -> **norm**.
- G-sim on the frozen simulated set: raw@1024 -15.5420; norm@1024 -14.7789; norm@2048 -13.6773; norm@4096 -13.9220 -> **norm @ 2048 rows**.

