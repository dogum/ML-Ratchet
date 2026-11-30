# Water Temperature Dial, Phase 3 (exam, page, release): STATUS

## Exam
- Launched ONCE 2026-11-28 12:51:17 (container clock): `exam.py --run`, run id **20261128T125117**.
  Driver PID in `phase3/exam.pid`, log `phase3/logs/exam_run.log`.
- Second worker process (`phase3/side_runner.py`, PID in `phase3/side.pid`, log `phase3/logs/side_runner.log`):
  exam.py's own `--worker` mode, same run id, takes targets from the END of the driver's order (s3, s2, s1, r5, r4,
  r3, r2, r1) while the driver is on g1_chronos; it stops itself before any target the driver could reach. The guard
  is per-process (env var), so this does not weaken it. Reason: exam.py --run is sequential (~409 CPU min); two
  processes on two cores.
- If the container restarts: check `results/EXAM_DONE.json`. If absent and `results/EXAM_RUNNING.json` present:
  `cd harness; source env.sh; setsid nohup nice -n 5 bash -c 'echo $$ > ../phase3/exam.pid; exec python3 -u exam.py --resume' >> ../phase3/logs/exam_run.log 2>&1 &`
  and log the resume here. NEVER `--run` again.

## Progress log
- 12:51 driver started (refs, a1, climatology, then g1_chronos from 12:54). Side runner 12:51-13:00 scored s3, s2, s1,
  r5, r4, r3, r2, r1 (all far faster than the registry estimates: R1/R2 ~2 min each, not 85; physics cached per
  basin across members). 13:01-13:02 `side2.sh` (pid file side2.pid, log logs/side2.log) scored logistic and p0_physics
  the same way. Every finished target: 0 error rows, DONE.json unchanged=true.
- Only g1_chronos remains (driver; ~110 min per lead, 3 leads: expected to finish ~18:30). Then the driver aggregates
  and writes EXAM_DONE.json.

## Resume log
- 14:45 container restart killed the driver (g1_chronos main_gauged_L7 checkpointed at 30/44; L1 and L3 finished
  13:35 / 14:18). 14:46 resumed with `exam.py --resume` exactly as above (driver PID 220). Finished jobs and the
  L7 partial pickle are reused by the worker; no `--run`.
- 15:07 g1_chronos main_gauged_L7 finished (14 remaining basins), DONE.json unchanged=true; driver aggregated and wrote
  EXAM_DONE.json + results/exam_20261128T125117.json; EXAM_RUNNING.json removed. The exam is over. Nothing running.

## Next (15:08)
- [x] 15:10 analyze.py (final) -> results/analysis.json, tables.md (verdicts H1 MIXED, H2 NOT, H3 NOT, H4 MIXED, H5 SUPPORTED)
- [x] 15:30 page built, checked (desktop/phone, light/dark: no overflow, no errors), published v1:
  https://claude.ai/artifact/DQToboAxwXdNNzmTWQdy1M (republish the same file path to update)
- [ ] repo_patch/make_patch.py (final numbers; paths dial-wtemp; stops 3-6 status 'm'; git apply --check on a clone)
- [ ] release/stage_streamheat.py (done once 14:50, re-run), write_docs.py, make_release.py -> /mnt/user-data/outputs/wtemp-dial-v1.0.zip
- [ ] /home/claude/wtemp/wtemp-dial-status.md
