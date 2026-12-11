# Prior Wars, round 2: pre-registration

Method experiment C1 for ML Ratchet, run again with the limits of the first run's machine removed.

**Status: approved by the owner on 11 Dec 2026, before any round-2 fit.** Drafted 7 Dec 2026; section 7 added 10-11 Dec 2026 after the inputs were rebuilt. No exam has been predicted or scored. A round-2 run
copies it to `WORK/PREREG.md` (`run_round2.sh`), appends one section per model from that model's dev and frozen-sim
tuning, and freezes the file with `freeze.py` before that model's exam is predicted. From then on text is only
appended, as in round 1.

## 0. The question

Round 1 (18-19 Nov 2026, `PREREG.md`, `RESULTS.md`) asked whether a domain simulator beats a generic synthetic prior
(TabPFN) on six of the collection's real exams. Its section 8 says the TabPFN arms are "a lower bound on what TabPFN
can do, not its best": TabPFN-v2 with `n_estimators = 2`, contexts of at most 1,024 to 2,560 rows, one CPU core and a
2 GiB cap.

Round 2 asks: **do round 1's verdicts hold when TabPFN-v2 is run at its intended size on a GPU?**

## 1. What was already seen before this file was written

- **Every round-1 exam number is public**: P, G-dev, G-sim, G-sim+dev, C-dev and the learning curves, for all six
  models (`results.json`). They were read while writing this file. This is the main difference from round 1, where
  only P's exam numbers had been seen.
- No round-2 fit of any kind has been run. No setting below was tried on any data.
- So the round-2 settings in section 3 are not free choices tuned on anything. Each is either round 1's value or the
  largest value the method's own size allows. They were written down before the first round-2 fit.

## 2. What does not change from round 1

- **The arms** (P, G-dev, G-sim, G-sim+dev, C-dev, LC) and the adapters, unchanged.
- **The weights**: TabPFN-v2 (`Prior-Labs/TabPFN-v2-reg`, `Prior-Labs/TabPFN-v2-clf`), open, Prior Labs License 1.1,
  `tabpfn` 10.2.0. The later TabPFN weights are still not used (non-commercial, account and licence step). Using them
  would be a separate, owner-approved round.
- **The exam rows**, including round 1's fixed subsamples (PlantDetective: 781 rows, at most 2 year windows per unit;
  EnergyNet: 8 trips per car, 2,549 trips). They were subsampled for CPU cost. They stay, so that every round-2 number
  sits beside a round-1 number on the same rows.
- **P**: the same released weights as round 1 for each model. For PlantDetective and EnergyNet that is v1.0, not the
  current release (round 1's import notes).
- **The tuning rules**: G-dev preprocessing by 5-fold CV inside dev, 2 repeats; G-sim preprocessing on 400 rows of the
  frozen simulated set; "raw unless norm wins by more than 0.01".
- **Scoring**: each model's own metrics and headline, a paired bootstrap over exam units (B = 1,000, seed 0), a win or
  loss when the 95 % interval of the headline difference excludes zero.
- **The contrasts** C1 to C4, k\* and the cross-collection sentence (round 1, section 6).
- **The gates**: `exam_predict` and `score` refuse to run for a model whose section is not frozen; `score` refuses a
  second run.

## 3. What changes, and why

All of these are in `round2.py`. Each replaces a value that round 1's amendments fixed "by memory or CPU cost".

| Setting | Round 1 | Round 2 | Reason |
|---|---|---|---|
| Device | CPU, one thread, 2 GiB cap | one CUDA GPU, no cap | the hardware |
| `n_estimators`, every arm | 2 | 8 | round 1's value was "CPU budget" |
| Context cap | R_max(F): 1,024 to 2,560 rows | 10,000 rows | TabPFN-v2's stated size; no model here reaches it except G-sim+dev |
| G-dev context | all dev rows up to R_max (EnergyNet: 1,152 of 1,496) | all dev rows | the cap is gone |
| G-sim context | 1,024 rows | climbs 1,024 → 2,048 → 4,096 → 8,192 | Amendment A3 dropped the larger step for CPU cost |
| G-sim+dev | G-sim's rows (at most 1,024) + dev, at most R_max | G-sim's rows (at most 8,192) + every dev row, at most 10,000 | follows from the two rows above |
| LC k values | up to 320 | adds 640 and 1,280 | finer k\* on RECS (1,848 dev) and EnergyNet (1,496 dev) |
| One process per fit | yes (fork) | no | CUDA cannot be used across a fork; memory flags dropped |

**The G-sim ladder rule.** Preprocessing is chosen at 1,024 rows, as in round 1. Then each larger context is kept only
if it beats the last kept one by more than 0.01 headline skill on the 400 frozen simulated rows. The climb stops at
the first step that does not, or when the simulated pool runs out. No real label is involved.

If a fit does not fit in GPU memory, the test batch halves (no effect on predictions). If it still does not fit,
round 1's Amendment A4 applies and is logged. It is not expected on a 40 or 80 GB card.

## 4. What round 2 can and cannot show

- It can show whether each of the 18 round-1 verdicts (C1, C2, C3 on six exams) is the same with TabPFN-v2 at full
  strength. A verdict that flips is reported as a flip, beside the round-1 number.
- **C2 is still unequal.** G-sim gets at most 8,192 simulated rows; P trained on 12,000 to 29,000 or more.
- **C1 is still unequal by design**: k real labels against 0.
- The exams are the same six that round 1 scored. A round-2 number is a second measurement on the same exam rows, not
  a fresh exam. It answers "was round 1 limited by compute?", not "which method is better on new data?".
- The eight models round 1 skipped (DemandCast, TripDetective, LoadCast, FaultFinder, CellSense, TransitNet vetting,
  BeatNet, BearingNet) have no adapters. They are not in round 2 as written. Each needs an adapter, written and frozen
  before its exam is predicted; that is separate work.

## 5. Expectations, written down before scoring

Guesses, recorded so they can be wrong in public:

1. G-dev moves little where dev is small (GridPulse 8 rows, BasinDetective 52, BDG2 52, PlantDetective 60): the
   context was never capped there, so only `n_estimators` changes.
2. G-sim gains the most, because its context grows up to 8 times. C2 moves toward the generic learner on at least two
   of the four exams P won.
3. The C1 count (3 losses, 2 ties, 1 win for P) changes by at most one exam.

## 6. Inputs a run needs

Each model's simulated bank, real dev and exam features and (for P) checkpoints live in that model's training
workspace, not in the repository. `check_inputs.py` lists what is present. **Round 2 is only a clean repeat if the
simulated rows are round 1's own.** A bank regenerated today may differ from the 18-19 Nov bank, and then a change in
G-sim cannot be told apart from a change in the bank. So:

- If the 18-19 Nov workspaces still exist, use them, and say so in the write-up.
- If a bank has to be regenerated, the write-up says which, and that model's G-sim and G-sim+dev rows are marked
  "new bank".

## 7. Amendments of 10-11 Dec 2026 (written before any round-2 fit; approved with this file)

Written after the checks in `ROUND2_READINESS.md`. The owner approved these with the rest of this file on 11 Dec 2026.

**7.1 Every input is rebuilt.** The 18-19 Nov workspaces are gone: the cloud sandbox was reset on 28 Nov. Only its
release zips survive, and they hold no bank and no feature file. So each model's banks, frozen simulated set and real
dev and exam features are rebuilt with that model's own scripts and seeds. Before a rebuilt input is used, it must pass
three checks. None reads an exam label:

1. **Counts.** Row counts equal round 1's (`n_pool`, `n_dev`, the context sizes in `log.txt`).
2. **Simulated and dev scores.** Round 1's settings (`PW_PROFILE` unset, CPU) reproduce `tune_sim.json` (including
   `P_on_simval`) and `tune_dev.json`.
3. **Saved predictions.** Round 1's settings reproduce round 1's saved G-sim and G-dev exam predictions
   (`work/<model>/pred/*.npy` in `priorwars-v1.0.zip`). This predicts on exam inputs but reads no label and scores
   nothing. The bar is G-dev's own difference, not a fixed number of digits: G-dev's inputs are the same real dev rows
   as round 1's, yet on this machine (Windows, torch 2.11) its predictions differ from round 1's Linux run by about
   0.1-0.4 % (GridPulse and BasinDetective, 11 Dec). So no arm can match to 4 significant figures here. A G-sim
   difference no larger than G-dev's is platform noise; a larger one is a bank difference.

A model whose inputs pass all three is "same rows". Otherwise its affected arms are marked "new bank" or
"new features", and the write-up gives the size of the mismatch.

**7.2 Round 1's settings run again beside round 2's.** On every model, G-dev, G-sim and G-sim+dev are also run with
round 1's settings (`n_estimators` 2, round 1's contexts) on the same inputs as round 2, and scored in the same run.
The headline contrast for "was round 1 limited by compute?" is round 2 against this rerun, not against round 1's
published number. This cancels any bank difference left after 7.1. Round 1's published number is still shown.
It runs as `PW_PROFILE=round1rerun bash run_round2.sh` (`round1rerun.py`): every harness constant is round 1's; only
the fork (off, for CUDA) and the test batch (4,096 rows) change, and neither changes a prediction. Same GPU, same
inputs, its own work folder, PREREG copy and freezes. Its tuning is redone on the rebuilt inputs by round 1's rules.

**7.3 EnergyNet's P is v1.0's own ensemble.** `r6_ens` = `r5_phev` + `r6_s1` to `r6_s4`, taken from the v1.0
release zip (`energynet-v1.0/training/rungs.json`). sha256:

| Member | sha256 |
|---|---|
| `r5_phev` | `881428d4cc03c46c5ee02c706206a057210901cf20a38e5a9ae13447e2f48986` |
| `r6_s1` | `d84b0e238afca1e29042caa1613e2dcf866567c5d6e9aadb6654f2cc969bb539` |
| `r6_s2` | `d615cd52c4594856875386e05e025a49af1e06fdbe39f16aa74d7ad82dffb102` |
| `r6_s3` | `254131092c965ef7091d5c57ce80d9d000fc578cd348b7a847c5a2b8875ba028` |
| `r6_s4` | `49cfea41461f4bc939fedc3a26a1c03f27715c9d5737faf5896c289ba8d7e6cc` |

The files named `r6_s1` to `r6_s4` in the owner's local EnergyNet workspace hold different weights (a later run) and
are not used.

**7.4 Hardware.** One Google Colab A100-SXM4 80 GB (Linux). Measured on 10 Dec 2026 on random data of each arm's width
at round 2's settings: the largest case (PlantDetective, 172 columns, 10,000 context rows, a 4,096-row test batch) peaked
at 11.8 GiB, so the out-of-memory fallback in section 3 is not expected. Native Windows is not used: the same package
there needed 36.5 GiB for 13 columns at 8,192 rows (`ROUND2_READINESS.md`).

**7.4a (11 Dec 2026, before any round-2 fit, with the owner's approval).** Colab had no A100 free when the run
started (it gave a T4, then an L4). The run uses one **NVIDIA L4, 22.5 GB**. The largest case peaked at 11.8 GiB on
the A100, so it fits; section 3's out-of-memory fallback still applies and every fallback is logged. Both round 2 and
its round-1-settings control (7.2) run on this same L4, so the GPU does not enter the comparison.

**7.5 Code changes for the rebuild (no setting changes).**
- GridPulse: round 1's torch checkpoint `r5.pt` is gone. `P_predict` uses the release's numpy weights
  (`gridpulse_weights.npz`, the same network) when `r5.pt` is absent. They give round 1's P on dev exactly (-17.7326).
- EnergyNet and BuildingDetective: their v1.0 inputs are rebuilt with their own v1.0 release code (the release zips'
  `training/`, run unchanged apart from the sandbox paths), in folders of their own. `$PW_WORK_<ID>` points the adapter
  there (`pw_paths.model_work`), and EnergyNet's adapter then imports v1.0's code as round 1 did. Today's code in the
  repository is a later version and would build different features.
- EnergyNet's exam baselines (`exam_ved.parquet`) came from v1.0's `exam.py`, which also scores EnergyNet on the exam.
  `make_energynet_baselines.py` writes only the columns the adapter reads (trip id, the label, VSP and class-median
  estimates from the trip metadata, the physics estimate from the features); it reads no truth and scores nothing.
- The inputs reach Colab as one zip (`colab/make_bundle.py`, 452 MB, sha256 per file in its `MANIFEST.json`);
  `colab/setup.sh` checks every file and rewrites the Windows paths in the v1.0 code to the clone's.
- RoadSim, RoadData (EnergyNet) and BuildingSim, BuildingData (BuildingDetective) are their v1.0 release zips. Real
  vehicle trips come from this machine's RoadData rebuild of 13 Nov; real BDG2 meters from the BuildingData v1.0 zip.

**7.6 What the rebuild gave (11 Dec 2026).** Checks of 7.1 on every model. Round 1's number first, the rebuild's second.
No exam label was read. "Pred. difference" is the median absolute difference between round 1's saved exam predictions
and round 1's settings rerun here, in units of the predictions' spread (worst target).

| Model | Pool rows | P on dev | P on frozen sim set | Pred. difference G-dev / G-sim | Label |
|---|---|---|---|---|---|
| BasinDetective | 20,000 / 20,000 | 0.4515 / 0.4515 | 0.7064 / 0.7064 | 0.03 / 0.07 | same rows |
| GridPulse | 12,473 / 11,103 | -17.7326 / -17.7326 | -14.55 / -14.03 | 0.07 / 0.25 | new bank |
| PlantDetective | 2,390 / 2,421 | 5.6352 / 5.6352 | 13.39 / 13.32 | 0.02 / 0.41 | new bank |
| BuildingDetective RECS | 24,000 / 24,000 | 26.9982 / 26.9982 | 27.22 / 27.52 | 0.02 / 0.62 | new bank |
| BuildingDetective BDG2 | 12,000 / 12,000 | -17.32 / -16.53 | 19.39 / 18.37 | 0.07 / 0.52 | new bank, new features |
| EnergyNet | 28,744 / 28,735 | -13.56 / -13.19 | -14.24 / -12.29 | 0.42 / 0.39 | new bank, new features |

Why each differs:
- GridPulse: train_p1b's seed and system mix were not recorded. The pool holds GB events only, each drawn independently
  from the same simulator, so only its size changes; both sizes exceed round 2's 10,000-row cap.
- PlantDetective: bank v2 rebuilt with the release scripts and GridSim physics 1.0 on 14 Nov (`work/p05/v1_0`); it is
  not byte-identical to the sandbox's.
- BuildingDetective: v1.0's `featurize.py` seeds the training shards' meter quirks from the clock, so the training rows
  cannot be rebuilt exactly; the frozen shards are seeded. BDG2's real features from v1.0's code and the BuildingData
  v1.0 package give the same P on dev as today's code (-16.53), so round 1's sandbox features were not those.
- EnergyNet: the fleet and bank seeds of v1.0 were not recorded (rebuilt with fleet seeds 1 and 2, bank seeds 101 and
  777). Real trips come from this machine's RoadData rebuild (13 Nov), which shifts G-dev more than platform noise.

So 7.2 carries the comparison: round 2 is read against round 1's settings rerun on these same inputs.

