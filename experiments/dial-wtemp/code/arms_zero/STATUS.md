# arms_zero (agent Z: zero real labels; P0, S1, S2, S3): STATUS

**DONE (2026-11-28 07:10 EST). All four arms REGISTERED. Nothing running. Exam not touched.**

Layout: `p0_physics/`, `s1_simonly/`, `s2_domrand/`, `s3_domadapt/` (arms; rung candidates under `<arm>/work/<rung>/`,
decisions in `<arm>/work/decisions/`, rung log in `<arm>/work/rungs.json`), `scripts/` (train.py, recipes.py,
zbanks.py, unlab.py, losses.py, val_eval.py, evalcand.sh, rung_compare.py, table.py, finalize.py, align_diag.py,
p0_bands.py, p0_widen.py, test_arms_shared.py, queue.sh), `data/devp`, `data/devpw` (Y only; X/side hard links to std),
`work/rung_table.json` (all rung numbers), `work/align_diag.json`, `work/arms_shared_test/test.json`, `logs/`.

## Shared physics
- `arms_shared/physics.py` READY + frozen (sha256 a1beb9c74a22dfd90fab1a5d25061756f695494229e87e08c652c4d89b9dbd5e):
  `spec_from_batch`, `run_physics(batch, params=None, rows='all'|'target')`, `channels_array`. Thin re-export of
  `arms_common/physics_shared.py` (sha 1ab44b7a...; frozen 01:50; already used by Rb R1/R2/R3, G A1, P0) -> identical
  physics. Parameter set: StreamHeat DEFAULTS unless params= (sh.dev_defaults() available to all). Test: 10/10 dev
  basins byte-identical; P0 dev median RMSE 2.209 (dev_defaults: 1.850).

## Arms (registered; hash = registry/<id>.json)
| arm | released | sim val skill | dev median RMSE | hash |
|---|---|---|---|---|
| p0_physics | r0 (defaults; sim-residual bands, widen 1.02 on dev) | 0.904 | 2.209 | 40ae80c4c1736da8... |
| s1_simonly | r1 (devp bank) | 0.9327 | 1.379 | 3429d44f374a7963... |
| s2_domrand | r0 (wide bank) | 0.9291 | 1.389 | 1df3c3e62ee5038a... |
| s3_domadapt | r2 (CORAL x100) | 0.9322 | 1.287 | b1bcbb9da8235580... |

## All rungs (sim val skill = median NSE, 600 frozen sims; dev = median RMSE, 10 basins, k0)
| arm rung | change | val skill | dev | decision |
|---|---|---|---|---|
| S1 r0 | std bank (pretrained copy) | 0.9353 | 1.494 | base |
| S1 r1 | devp bank (dev-calibrated thermal prior) | 0.9327 | 1.379 | KEPT/released (dev -0.116) |
| S1 r2 | devp 0.5 + std 0.5 | 0.9367 | 1.396 | rejected |
| S2 r0 | wide bank | 0.9291 | 1.389 | released |
| S2 r1 | std 0.5 + wide 0.5 | 0.9322 | 1.540 | rejected |
| S2 r2 | devpw bank (dev prior x2) | 0.9273 | 1.413 | rejected |
| S3 r0 | std 24 + unlab real 8, CORAL 10/300 | 0.9351 | 1.429 | base |
| S3 r1 | CORAL x10 | 0.9348 | 1.338 | rejected (-0.090) |
| S3 r2 | CORAL x100 | 0.9322 | 1.287 | KEPT/released (-0.142) |

## Restart notes
- Nothing to resume. If an arm folder is touched, re-verify: `python3 harness/register.py --verify <arm_id>`.
