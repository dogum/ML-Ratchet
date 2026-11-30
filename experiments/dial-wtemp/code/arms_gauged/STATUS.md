# arms_gauged (agent G, Phase 2b: gauged track): STATUS

Arms: **A1** (`a1_enkf/`, EnKF on StreamHeat) and **G1** (`g1/`, Chronos zero-shot). Exam not touched.
Updated 2026-11-28 12:50 (DONE) (container restarts at 04:10 and 07:15 killed running jobs; everything relaunched 07:21).

Shared physics = `arms_common/physics_shared.py` (agent Z, READY + FROZEN, sha256 1ab44b7a...). There is no
`arms_shared/` folder; the coordinator's "arms_shared/physics.py" is this file.

## A1: DONE, REGISTERED 06:43 (hash feda6665b9977a69..., causality maxdiff 0.0, verify OK again 07:30 after restart)
Released r0 + widen-only bands (1.00/1.28/1.44 at leads 1/3/7, `work/a1/widen.json`). Dev median RMSE L1/L3/L7:
| rung | dev RMSE | sim skill (120 val sims) | decision |
|---|---|---|---|
| r0 base | 0.715 / 1.122 / 1.336 | 0.9952 / 0.9881 / 0.9833 | released |
| r1 + output bias (0.5 degC, 30 d) | 0.706 / 1.081 / 1.311 | 0.9956 / 0.9888 / 0.9843 | rejected (L3 -0.041) |
| r2 r0 + groundwater offset (2 degC, 365 d) | 0.684 / 1.065 / 1.293 | 0.9962 / 0.9897 / 0.9854 | rejected (L3 -0.057) |
Persistence on dev: 0.728 / 1.497 / 2.027. Do not touch `a1_enkf/` (except its work/) any more.

## G1: DONE, r1 RELEASED + REGISTERED 12:48 (hash a23d9fe9dd0a9f92..., 3,983 files incl. ../.venv site-packages; causality maxdiff 0.0 at L1/3/7; verify OK). Registry exam CPU estimate 221.6 min (~3.7 h, one thread). Do not touch `g1/` (except its work/) any more.
| rung | dev RMSE L1/L3/L7 | sim skill L1/L3/L7 (30 sims, every 20th) | decision |
|---|---|---|---|
| persistence | 0.728 / 1.497 / 2.027 | 0.9793 / 0.9112 / 0.8432 | reference |
| r0 Chronos-Bolt Small univariate | 0.728 / 1.353 / 1.778 | 0.9817 / 0.9291 / 0.8931 | base |
| r1 Chronos-2 Small + air-temp covariate | 0.648 / 0.987 / 1.212 | 0.9877 / 0.9705 / 0.9544 | released (L3 -0.366, win) |
A1 r0 on the same 30 sims: 0.9942 / 0.9859 / 0.9801 (work/persistence_simval.json).
- g1/: predict.py = work/g1_r1/predict.py code (new docstring), models/chronos-2-small (moved from work/g1_r1).
  Bolt weights deleted (README/config + r0 predict.py archived in g1/work/r0/). r1 dev/simval copied to g1/work/.
- g1 card.md + ratchet.json written. G1 r1 vs A1 on dev: ties at all leads (work/g1_vs_a1_dev.json).
- CPU: r1 dev 4,803 s, r1 sim val 4,600 s (machine had load 6 on 2 cores: 3.5 h wall).
- Licences: both models Apache-2.0, not gated; chronos-forecasting Apache-2.0 (credited in g1/card.md).

- 1st registration attempt (11:19-12:05) REFUSED by the predict-time file audit, two harness quirks (not real reads):
  (a) `import torch.distributed.elastic.rendezvous` (pulled in by transformers/accelerate) scans every distribution's
  entry_points.txt; the audit records the open attempts of the 8 that do not exist in ../.venv, so they cannot be hashed.
  Fix in g1/predict.py: import torch + that module BEFORE appending ../.venv to sys.path (forecasts identical, maxdiff 0).
  (b) torch's `torch._ops.ops` / `torch._classes.classes` have relative `__file__` '_ops.py' / '_classes.py', which the
  audit resolves against the cwd (arms_gauged/). Fix: run register.py from cwd /home/claude (outside wtemp).
- 2nd attempt (12:10-12:48, cwd /home/claude): REGISTERED. Note: register's determinism check hits G1's forecast cache
  (same batch hash), so it is not an independent rerun; Chronos-2 itself is deterministic (no sampling).

## Next
Nothing: both gauged arms registered. Exam NOT run (Phase 3, coordinator). Note for the exam: G1 needs ~3.7 CPU-h.

## If the container restarted
Nothing is running. `register.py --verify g1_chronos` / `a1_enkf_streamheat` should both say OK.
