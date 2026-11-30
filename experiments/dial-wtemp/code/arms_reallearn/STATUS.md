# arms_reallearn (agent Ra: R4 sim pretrain + real fine-tune, R5 black box): STATUS

Started 2026-11-28 ~01:55. Scripts: `rl.py` (recipes), `train.py` (members of a rung -> folder), `launch.sh`
(setsid nohup nice, pid in work/pids/), `evalrung.py` (dev gate via arms_common/evaluate_dev.py + frozen sim val).
Candidates: `work/cand/<arm>_<rung>/` (invisible to exam.py). Final arms: `r4_pretrain_finetune/`, `r5_blackbox/`.

## Plan
- R4 r0: init_from pretrained/s1_r0_seed0.pt, full fine-tune on member labels. r1: + 25 % std sim windows. r2: head-only (freeze lstm.).
- R5 r0: real labels only. r1: basin-uniform window sampling. r2: + trailing 7/30-day air temperature extras (no physics).
- Screen on kall (ARMS_GUIDE rule: dev kall median RMSE -0.10 degC and sim skill not -0.01). Then all 15 + k0 for the released rung.
- k0: R4 = pretrained model (byte copy of s1_r0_seed0.npz). R5 = untrained net (seed-0 init, zero steps).

## Progress
- r0 done (kall, 0.127 CPU-h each). Dev kall median RMSE: R4 1.518 (bias -0.39, cov90 0.54; sim skill 0.875),
  R5 1.327 (bias +0.02, cov90 0.57; sim skill 0.859). k0: R4 1.494 (= S1 sanity, skill 0.935), R5 untrained 7.10.
- r1 done. R4 r1 (25 % sims) kall 1.350 (-0.168), skill 0.929 (+0.055), cov90 0.85: KEPT. R5 r1 (basin-uniform) 1.593 (+0.27): REJECTED.
- r2 done. R4 r2 (r1 + head-only) 1.455 (+0.105 vs r1; hot 1.57 vs 1.92, cov90 0.95): REJECTED -> R4 releases r1.
  R5 r2 (r0 + airmem extras) 1.222 (-0.105 vs r0; skill +0.001): KEPT -> R5 releases r2. Paired bootstraps all ties.
- (running) final folders: r4_pretrain_finetune (since 03:06, log work/logs/r4_final.log), r5_blackbox (since 03:21,
  work/logs/r5_final.log). kall ckpt copied from the screened candidate (assemble.py). Resumable: re-launch the same
  train.py command (finished members are reused from work/ckpt/).
- 04:12 container restart (uptime reset). Relaunched both final jobs with the same commands
  (`launch.sh r4_final train.py r4 r1 r4_pretrain_finetune all --on r0`; `launch.sh r5_final train.py r5 r2 r5_blackbox all --on r0`);
  they resumed k0010_r1 from .resume (R4 step 3750, R5 step 2000). Pre-restart logs: work/logs/*_final.pre_restart1.log.
- 06:00 early dev look (tag partial, k0010_r0..r3): R4 k10 mean 1.380 (sd 0.02), R5 k10 1.942 (sd 0.17).
  Each member takes ~33 min wall (10 jobs on 2 cores); expect both arms done ~11:30-12:00.
- 07:15 container restart #2 (all jobs killed). Done at restart (both arms): k0, k0010_r0..r4, k0030_r0, kall.
  07:18 relaunched the same two launch.sh commands (2 jobs, my cap); resumed k0030_r1 from .resume (R4 step 3000,
  R5 step 1500). Pre-restart logs: work/logs/*_final.pre_restart2.log. Remaining 8 members per arm
  (k0030_r1..r3, k0100_r0..r2, k0300_r0..r1); 3 agents share the 2 cores, so expect ~2-3 h.
  09:11: k0030_*, k0100_r0..r1 done; k0100_r2 then k0300_r0..r1 left (~22 min each); done ~10:20.
- 10:08 R4 / 10:13 R5 all 16 members done. evalrung.py <arm> final all k0,kall (logs work/logs/r*_eval.log;
  work/eval/final_*). finalize.py wrote ratchet.json (approach R4 / R5) + card.md (+ a hand-written "Reading the
  curve" paragraph). computelog.py -> COMPUTE_LOG.md.
- Dev curve (median RMSE degC, mean over repeats (sd)), k = 0 / 10 / 30 / 100 / 300 / all:
  R4 1.494 / 1.403 (0.050) / 1.423 (0.053) / 1.394 (0.110) / 1.345 (0.002) / 1.350; sim val skill k0 0.935, kall 0.929.
  R5 7.104 / 2.208 (0.553) / 1.742 (0.321) / 1.542 (0.108) / 1.342 (0.075) / 1.222; sim val skill k0 -0.230, kall 0.860.
  kall cov90: R4 0.85, R5 0.56; pooled RMSE R4 1.565, R5 1.786.
- 10:18 REGISTERED (register.py, both --verify OK):
  r4_pretrain_finetune 12d2178e836f59de3e195ae6be32c656897f62e2df530e26dc343fb70630ba4a
  r5_blackbox          6b80026bd3cb3f0f768af8984925b142c46bbb800ac3226514dc08db173ad0e8
  Do not touch the arm folders now (except work/). Compute: R4 2.16 CPU-h, R5 2.21 CPU-h all-in (training 2.134 /
  2.183). Exam NOT run (coordinator, Phase 3). No jobs of mine are running.
- DONE.
