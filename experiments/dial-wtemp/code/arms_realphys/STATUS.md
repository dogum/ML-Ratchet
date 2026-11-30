# arms_realphys (agent Rb: real labels + physics; arms R1, R2, R3): STATUS

Started 2026-11-28 01:50 EST. ALL THREE ARMS REGISTERED (12:47). Exam not touched; PREREG not frozen (not ours to freeze).

## DONE (2026-11-28 12:47): registered, exam NOT run (not ours)
| arm | released | registry hash | dev kall RMSE | sim val skill (kall) | train CPU-h | exam est. |
|---|---|---|---|---|---|---|
| r1_calib_discrepancy (R1) | r1 | c30a920c13207017 | 1.343 | 0.8907 | 4.07 (incl. 1.87 calibration) | 83 min |
| r2_phys_residual (R2) | r1 | d94e86607d2f5499 | 1.261 | 0.8855 | 2.21 | 85 min |
| r3_phys_penalty (R3) | r0 | f3879a97b45e5483 | 1.324 | 0.8652 | 2.20 | 2 min |

Dev learning curves (median RMSE over 10 dev basins, mean over repeats; k = 0 / 10 / 30 / 100 / 300 / 526):
- R1: 1.524 / 1.808 / 1.525 / 1.650 / 1.439 / 1.343   (physics-only calibrated: 2.209 / 1.881 / 1.903 / 2.018 / 1.939 / 1.978)
- R2: 1.524 / 1.837 / 1.536 / 1.438 / 1.379 / 1.261
- R3: 1.769 / 2.169 / 2.069 / 1.563 / 1.420 / 1.324
- R1 k0 == R2 k0 (numerically identical weights: no labels -> R1 physics = defaults).
Files: <arm>/work/eval/final_summary.json, final_dev.parquet; R1 physics-only curve r1_calib_discrepancy/work/eval/physics_only_curve.json.
After registration do NOT touch the arm folders or common/rp.py (hashed via extra_files).

## Plan
- Arms (planned ids from PREREG section 3): `r1_calib_discrepancy/`, `r2_phys_residual/`, `r3_phys_penalty/`.
- Shared group code: `common/` (physics extras/aux via `arms_common/physics_shared.py`, caches, R3 loss, R1 pooled calibration).
- Waiting for "physics_shared READY" in `arms_common/STATUS.md` (agent Z). Meanwhile: code + tests on bank physics channels.

## Jobs (FINISHED 12:40; was: 07:18 relaunch after the 07:15 container restart; 2 concurrent jobs max; launcher common/run.sh)
- workerA (pid in logs/workerA.pid, log logs/workerA.log): `train.py r1 r1 k0010_r2..k0300_r1` (12 members; calibrates
  k0100_r2, k0300_r0, k0300_r1 inline), then `train.py r3 r0 k0300_r0,k0300_r1`.
- workerB (logs/workerB.*): `train.py r3 r0 k0010_r4`, then `train.py r2 r1 k0030_r0..k0300_r1,k0` (10), then
  `train.py r3 r0 k0030_r0..k0100_r2,k0` (8). Lists are disjoint; re-running the same command resumes (.resume every
  250 steps; finished members are skipped).
- Done before the restart: R1 r1 k0, k0010_r0, k0010_r1, kall; R2 r1 k0010_r0..r4, kall; R3 r0 k0010_r0..r3, kall;
  R1 calibrations 12/15 (k0100_r2, k0300_r0, k0300_r1 missing).
- Decisions in <arm>/work/rungs.json: R1 releases r1, R2 releases r1, R3 releases r0.
- NEXT: evalc ARM RUNG all --no-val (curves), finalize.py, physcurve.py (R1), final eval (evaluate_dev, tag final),
  cards.py, register.

## Gate numbers so far (kall; dev median RMSE over 10 basins; frozen sim val skill)
| arm rung | dev RMSE | bias | cov90 | hot RMSE | sim skill |
|---|---|---|---|---|---|
| R2 r0 (P0 Tw input, residual) | 1.565 | -0.02 | 0.49 | 2.04 | 0.8735 |
| R3 r0 (penalty lam 0.25, +25% unlab windows) | 1.324 | +0.04 | 0.60 | 2.19 | 0.8652 |
| R1 r0 (pooled calib kall + residual) | 1.507 | -0.01 | 0.52 | 2.42 | 0.8804 |
| R2 r1 (+ T_e, T_in, log beta inputs) | **1.261** (-0.30: KEPT) | -0.01 | 0.54 | 1.60 | 0.8855 |
| R3 r1 (epsilon-insensitive penalty, delta 1.5) | 1.324 (0.00: rejected) | -0.11 | 0.60 | 2.32 | 0.8625 |
| R1 r1 (+ calibrated T_e, T_in, log beta inputs) | **1.343** (-0.164: KEPT) | +0.06 | 0.54 | 2.01 | 0.8907 |
| (physics only on dev) P0 / kall-calibrated | 2.209 / 1.978 | | | | |
| (ref, agent Ra) R5 r0 black box | 1.327 | +0.02 | 0.57 | | 0.859 |
| R1 kall pooled calibration (physics only, real-train objective) | mean basin RMSE 2.42 -> 1.87 | | | | |

## Log
- 01:50 read briefs; folder set up.
- 01:51 physics_shared READY (sha 1ab44b7a...); caches/calibrations keyed by that sha.
- 01:55 code: common/rp.py (predict), train_lib.py (rungs, caches, R3 penalty), train.py, calib.py, evalc.py. Smoke test
  (100 steps R2/R3 on k0010_r0): numpy vs torch 5e-6 degC f32, cached physics == predict-time physics (0.0).
- 02:00 started calib_kall, r2_r0_kall.
- 02:55 calib kall done (988 CPU-s). R2 r0, R3 r0 kall trained + evaluated. calib.py now truncates runs after the
  member's last label with QREF fixed (exact prefix, 0.0 degC).
- 03:50 R2 r1 kept (dev -0.30, skill +0.012); R2 r2 not tried (sim pretraining is R4's question). R2 r1 members started.
- 04:12 R3 r1 rejected (tie 1.324). R3 r2 not tried (any kall-screened penalty change ties: at kall labels dominate). R3 r0 members started.
- 04:10 CONTAINER RESTART (all jobs died). 04:12 relaunched the 4 jobs (training resumed from .resume; calib per member).
  Pre-restart logs in logs/pre_restart_0410/.
- 04:20 predict path made registrable: predict.py template compiles numba in memory (P0's workaround) + extra_files
  adds watersim_src.sha1; rp.EXTRA_NORM lazy (predict no longer reads norm.json). Mock audit (work/test/audit_test.py)
  on R2 r0 candidate: no files outside the hashed artefact, 0 label reads.
- 04:25 k0 members added (the dial's 0 point for each arm, zero real labels): the released rung's recipe with SIM labels
  (std sims 0..1999, tw_obs) and the SAME physics channels as predict time (physics_shared on the sim batch; cache built
  by simphys.py), R1 k0 = default params (nothing to calibrate), R3 k0 keeps its unlabelled real collocation windows.
- 05:05 simphys done (62 CPU-s). R1 r1 KEPT (dev 1.343, skill 0.891) -> released; r1_members started. rungs.json written.
- 06:10 progress: R1 k0 done (dev 1.52, cov90 0.91), k0010_r0 done; R2 3/15 real done; R3 3/15; calib 11/15 (k0100_r0 done). ~40 min wall per training (load ~10).
- 07:15 CONTAINER RESTART (all jobs died; 06:10-07:15 progress: R1 k0010_r1, R2 k0010_r1..r4, R3 k0010_r1..r3 done;
  calib through k0100_r1). 07:18 relaunched as 2 worker chains (workerA, workerB); logs in logs/pre_restart_0715/.
- 09:46 progress: R1 r1 11/16 weights, R2 r1 12/16, R3 r0 6/16, calib 12/15; ~23 min wall per training (load ~6).
- 12:13 R1 r1 and R2 r1 all 16 members done; finalize.py r1/r2 run (arm folders assembled). R3 r0 13/16 (k0100_r2, k0300_r0, k0300_r1, k0 left).
- 12:27 final dev eval (evaluate_dev, tag final) + physcurve + cards done for R1, R2; registering R2 then R1 (logs/register_r12.log). R3 r0 k0300_r0/r1 training (workerA).
- 10:54 workerA restarted as one process per member (RSS 955 MB growing before the k0300 calibrations; resumed at step 2500).
- 11:58 R1, R2 all members done; finalize, final eval (evaluate_dev --members all --tag final), physcurve, cards; R2 and R1 registered 12:27.
- 12:40 R3 all members done; finalize, final eval, card; registered 12:47. register --verify OK for all three. No jobs running.
