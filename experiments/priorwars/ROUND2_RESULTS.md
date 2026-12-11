# Prior Wars round 2: results (11 Dec 2026)

Round 2 asked: **do round 1's verdicts hold when TabPFN-v2 runs at its intended size on a GPU?** (`ROUND2_PREREG.md`).
TabPFN-v2 got 8 estimators instead of 2 and contexts of up to 10,000 rows instead of 1,024 to 2,560. To keep the
comparison fair, round 1's settings were run again on the same rebuilt inputs and the same GPU (`round1rerun`, 7.2).

## What ran

- **When and where:** 11 Dec 2026, 16:12 to 17:24 UTC, on one Google Colab **NVIDIA L4 (22.5 GB)**. No A100 was free;
  the owner approved the L4 before any fit (7.4a). Round 2 took 59 minutes and the rerun 12. Cost: about 3.7 Colab
  compute units.
- **Code:** commit `3e85a20` of `claude/gpu-priorwars-r2-transit-sweep`, started by `colab/run_all.sh`.
- **Inputs:** rebuilt and checked before the run (7.5, 7.6). BasinDetective's are round 1's own rows. The other five are
  labelled "new bank" (BDG2 and EnergyNet also "new features").
- **Gates:** each model's pre-registration section was frozen before its exam was predicted, in each run
  (`round2_results/<run>/prereg_log.json`). Each exam was scored once per run.
- **Memory:** no fit ran out of memory and no fallback was used. No log in either run contains a traceback or an error.

## Answers

**1. Round 1 was not limited by compute.** All 18 pre-registered verdicts (C1, C2 and C3 on six exams) are the same
in round 2 as in the rerun with round 1's settings. The C1 count is unchanged: given the dev labels, TabPFN beats P on
3 exams (RECS, BDG2, PlantDetective), ties on 2 (GridPulse, EnergyNet) and loses on 1 (BasinDetective).

**2. Round 1's C2 verdicts depended on which simulated rows were drawn.** This was not a pre-registered question; it
showed up in the control. Against round 1 as published, 4 of the 18 verdicts changed, all of them C2 (P against
TabPFN given the simulator's rows). The same 4 changed in the rerun, with round 1's own settings, so the extra compute
did not cause them. The rebuilt simulated banks did:

- Round 1: P beat G-sim on 4 of 6 (GridPulse, BDG2, PlantDetective, EnergyNet), tied on BasinDetective, lost on RECS.
- Rebuilt banks, both runs: P beats G-sim on 2 (RECS, PlantDetective) and ties on 4.
- RECS reversed: G-sim won by +0.44 [+0.16, +0.85] in round 1 and lost by -0.48 (rerun) and -0.76 (round 2).
- The two C2 verdicts that held are BasinDetective (a tie; its bank is round 1's own) and PlantDetective (P wins by
  about 3 points every time).

The bootstrap intervals resample exam units only. They do not include the variation from drawing a different 1,024
simulated rows, and that variation alone moved verdicts here. So round 1's line "P wins C2 on 4 of 6" should be read
as "P wins C2 on 2 to 4 of 6, depending on the simulated draw". A later round should repeat G-sim over several draws.

**3. P is still the best zero-label arm on 5 of 6 exams** (point estimates): 5 in round 1, 6 in the rerun and 5 in
round 2, where G-sim edges P on BasinDetective (0.466 vs 0.452, a tie by the bootstrap).

**4. What the extra compute did change** (round 2 minus the rerun, headline skill):

- G-sim+dev improved on GridPulse (+1.25), EnergyNet (+0.81), PlantDetective (+0.79) and BasinDetective (+0.04). On
  BasinDetective that makes C4 (G-sim+dev against P) a win, where it was a tie. C4 is not one of the 18 verdicts.
- G-sim+dev got worse on BDG2 (-2.85). With up to 8,192 simulated buildings beside 52 real ones, the simulator's
  mismatch dominates the context. C3 there is a loss in both runs, and it grew from -3.9 to -6.8.
- G-dev moved by less than 0.5 everywhere. G-sim moved between -0.76 and +0.34.
- k\* (labels G-dev needs to reach P) is the same in round 2 as in the rerun, except EnergyNet: 640 instead of 1,152,
  because round 2 adds k = 640 and 1,280 to the learning curve. PlantDetective's is 20 in both, against 40 in round 1.

## Expectations written before scoring (section 5)

1. "G-dev moves little where dev is small." **Held.** GridPulse -0.17, BasinDetective -0.005, BDG2 -0.02,
   PlantDetective +0.47.
2. "G-sim gains the most; C2 moves toward the generic learner on at least two of the four exams P won." **Wrong.** G-sim
   did not gain against the rerun, and no C2 verdict moved. Against round 1's published numbers, 3 of the 4 did move to
   a tie, but the rerun shows the rebuilt banks caused that, not the compute.
3. "The C1 count changes by at most one exam." **Held.** It did not change.

## What this does not show

- **A fresh exam.** These are the same exam rows round 1 scored. Round 2 is a second measurement on them.
- **Round 1's own banks.** Only BasinDetective's are. Every comparison above is round 2 against the rerun on the same
  rebuilt inputs; round 1's published numbers are shown beside them for reference.
- **An A100.** The run used an L4. Both runs used the same card, so the GPU is not in the comparison.
- **TabPFN at its newest.** It is TabPFN-v2 (`tabpfn` 10.2.0). Later weights would be a separate round.
- **Equal data in C2.** G-sim got at most 8,192 simulated rows; P trained on 12,000 to 29,000 or more.

## Headline skill per arm

Each model's own headline, errors negated, so higher is better.

| Model | Arm | Round 1 (published) | Round-1 settings, rebuilt inputs | Round 2 | Round 2 minus rerun |
|---|---|---|---|---|---|
| GridPulse | P | -18.965 | -18.965 | -18.965 | +0.000 |
| GridPulse | G-dev | -20.095 | -20.131 | -20.303 | -0.172 |
| GridPulse | G-sim | -21.527 | -19.911 | -20.208 | -0.296 |
| GridPulse | G-sim+dev | -20.854 | -20.210 | -18.964 | +1.246 |
| BasinDetective | P | 0.452 | 0.452 | 0.452 | +0.000 |
| BasinDetective | G-dev | 0.367 | 0.370 | 0.365 | -0.005 |
| BasinDetective | G-sim | 0.439 | 0.444 | 0.466 | +0.022 |
| BasinDetective | G-sim+dev | 0.447 | 0.445 | 0.484 | +0.038 |
| BuildingDetective (RECS, annual) | P | 26.830 | 26.830 | 26.830 | +0.000 |
| BuildingDetective (RECS, annual) | G-dev | 32.121 | 32.071 | 32.024 | -0.047 |
| BuildingDetective (RECS, annual) | G-sim | 27.266 | 26.354 | 26.065 | -0.289 |
| BuildingDetective (RECS, annual) | G-sim+dev | 31.896 | 31.922 | 31.929 | +0.006 |
| BuildingDetective (BDG2, monthly) | P | -17.638 | -17.601 | -17.601 | +0.000 |
| BuildingDetective (BDG2, monthly) | G-dev | -4.965 | -4.567 | -4.586 | -0.019 |
| BuildingDetective (BDG2, monthly) | G-sim | -20.396 | -19.234 | -18.891 | +0.342 |
| BuildingDetective (BDG2, monthly) | G-sim+dev | -8.063 | -8.500 | -11.353 | -2.853 |
| PlantDetective | P | -1.843 | -1.843 | -1.843 | +0.000 |
| PlantDetective | G-dev | 4.026 | 3.971 | 4.440 | +0.468 |
| PlantDetective | G-sim | -5.168 | -4.914 | -4.739 | +0.175 |
| PlantDetective | G-sim+dev | 1.996 | 1.960 | 2.754 | +0.794 |
| EnergyNet | P | -14.369 | -14.296 | -14.296 | +0.000 |
| EnergyNet | G-dev | -13.219 | -12.859 | -13.271 | -0.412 |
| EnergyNet | G-sim | -17.754 | -14.567 | -15.328 | -0.761 |
| EnergyNet | G-sim+dev | -13.806 | -13.719 | -12.909 | +0.810 |

## Verdicts

Each cell is the verdict for the arm against the compared arm, the headline difference (arm minus compared arm) and
its 95 % paired-bootstrap interval over exam units. C1 to C3 are the 18 pre-registered verdicts; C4 is reported too.

| Model | Contrast (arm vs) | Round 1 | Rerun | Round 2 |
|---|---|---|---|---|
| GridPulse | C1 (G-dev vs P) | tie (-1.13 [-4.73, +2.38]) | tie (-1.17 [-4.56, +2.39]) | tie (-1.34 [-4.66, +2.21]) |
| GridPulse | C2 (G-sim vs P) | loss (-2.56 [-4.66, -0.48]) | tie (-0.95 [-2.54, +1.37]) | tie (-1.24 [-2.48, +1.08]) |
| GridPulse | C3 (G-sim+dev vs G-dev) | tie (-0.76 [-4.44, +2.78]) | tie (-0.08 [-3.02, +3.41]) | tie (+1.34 [-1.90, +4.65]) |
| GridPulse | C4 (G-sim+dev vs P) | tie (-1.89 [-4.12, +0.21]) | tie (-1.25 [-2.79, +1.30]) | tie (+0.00 [-1.66, +2.06]) |
| BasinDetective | C1 (G-dev vs P) | loss (-0.08 [-0.12, -0.04]) | loss (-0.08 [-0.12, -0.04]) | loss (-0.09 [-0.13, -0.04]) |
| BasinDetective | C2 (G-sim vs P) | tie (-0.01 [-0.04, +0.01]) | tie (-0.01 [-0.03, +0.02]) | tie (+0.01 [-0.00, +0.04]) |
| BasinDetective | C3 (G-sim+dev vs G-dev) | win (+0.08 [+0.04, +0.11]) | win (+0.08 [+0.04, +0.11]) | win (+0.12 [+0.08, +0.16]) |
| BasinDetective | C4 (G-sim+dev vs P) | tie (-0.00 [-0.04, +0.02]) | tie (-0.01 [-0.04, +0.02]) | win (+0.03 [+0.01, +0.05]) |
| BuildingDetective (RECS, annual) | C1 (G-dev vs P) | win (+5.29 [+4.84, +5.79]) | win (+5.24 [+4.82, +5.77]) | win (+5.19 [+4.76, +5.74]) |
| BuildingDetective (RECS, annual) | C2 (G-sim vs P) | win (+0.44 [+0.16, +0.85]) | loss (-0.48 [-0.79, -0.08]) | loss (-0.76 [-1.06, -0.41]) |
| BuildingDetective (RECS, annual) | C3 (G-sim+dev vs G-dev) | tie (-0.23 [-0.35, +0.04]) | tie (-0.15 [-0.32, +0.00]) | tie (-0.10 [-0.30, +0.08]) |
| BuildingDetective (RECS, annual) | C4 (G-sim+dev vs P) | win (+5.07 [+4.67, +5.66]) | win (+5.09 [+4.65, +5.60]) | win (+5.10 [+4.65, +5.62]) |
| BuildingDetective (BDG2, monthly) | C1 (G-dev vs P) | win (+12.67 [+10.61, +15.16]) | win (+13.03 [+10.67, +15.19]) | win (+13.02 [+10.90, +15.26]) |
| BuildingDetective (BDG2, monthly) | C2 (G-sim vs P) | loss (-2.76 [-4.35, -0.92]) | tie (-1.63 [-3.31, +0.22]) | tie (-1.29 [-2.97, +0.39]) |
| BuildingDetective (BDG2, monthly) | C3 (G-sim+dev vs G-dev) | loss (-3.10 [-4.62, -1.38]) | loss (-3.93 [-5.83, -2.13]) | loss (-6.77 [-8.62, -5.29]) |
| BuildingDetective (BDG2, monthly) | C4 (G-sim+dev vs P) | win (+9.58 [+7.65, +11.70]) | win (+9.10 [+7.06, +11.10]) | win (+6.25 [+4.56, +7.99]) |
| PlantDetective | C1 (G-dev vs P) | win (+5.87 [+4.93, +7.11]) | win (+5.81 [+4.86, +7.12]) | win (+6.28 [+5.37, +7.54]) |
| PlantDetective | C2 (G-sim vs P) | loss (-3.32 [-4.52, -1.96]) | loss (-3.07 [-4.01, -1.89]) | loss (-2.90 [-3.88, -1.76]) |
| PlantDetective | C3 (G-sim+dev vs G-dev) | loss (-2.03 [-3.00, -1.09]) | loss (-2.01 [-3.02, -1.01]) | loss (-1.69 [-2.59, -0.95]) |
| PlantDetective | C4 (G-sim+dev vs P) | win (+3.84 [+2.96, +4.90]) | win (+3.80 [+2.93, +4.92]) | win (+4.60 [+3.75, +5.52]) |
| EnergyNet | C1 (G-dev vs P) | tie (+1.15 [-0.20, +2.51]) | tie (+1.44 [-0.48, +2.29]) | tie (+1.03 [-0.36, +2.63]) |
| EnergyNet | C2 (G-sim vs P) | loss (-3.38 [-6.15, -1.50]) | tie (-0.27 [-2.09, +1.38]) | tie (-1.03 [-3.29, +1.27]) |
| EnergyNet | C3 (G-sim+dev vs G-dev) | tie (-0.59 [-1.37, +0.62]) | tie (-0.86 [-2.00, +0.38]) | tie (+0.36 [-1.13, +1.11]) |
| EnergyNet | C4 (G-sim+dev vs P) | tie (+0.56 [-0.51, +2.03]) | tie (+0.58 [-1.32, +1.47]) | tie (+1.39 [-0.43, +2.22]) |

## Files

- `round2_results/round2/` and `round2_results/round1rerun/`: each run's frozen `PREREG.md`, `prereg_log.json`,
  `results.json`, `results_tables.md`, per-model `exam_scores.json`, `tune_dev.json`, `tune_sim.json`, `log.txt`,
  `prereg_section.md`, and the stage logs. Predictions (`pred/*.npy`) are kept in the owner's Drive, not here.
- `round2_results/comparison.json`: the tables above, from `compare_rounds.py`.
- `round2_results/console.log`: the Colab console for both runs.
