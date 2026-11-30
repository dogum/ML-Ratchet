# The Water Temperature Dial: experiment files

Method experiment, 27-28 Nov 2026. Write-up: [`docs/experiments/dial-wtemp.md`](../../docs/experiments/dial-wtemp.md).
Results: `RESULTS.md` (every board, extremes board, hypothesis and learning curve) and `results/analysis.json`; the
exam's own output is `results/exam_20261128T125117.json` (boards, extremes, curves, paired bootstrap vs references, compute,
artefact hashes). The pre-registration as frozen before the exam is `PREREG.md` (sha256 in `results/PREREG_FROZEN.json`).

These files ran outside the repository, on a shared 2-core machine, in `/home/claude/wtemp/`. They are a record of what
was run, not a `mlratchet` command. `code/` mirrors that folder's layout so relative paths resolve.

| Path | What it is |
|---|---|
| `code/streamheat/` | StreamHeat, the stream heat-budget simulator (coupled to a vendored WaterSim); verification in `code/checks/` |
| `code/data/` | NWIS fetch + QC + split scripts and the frozen products (`splits.json`, `curves.json`, `extremes.parquet`); the QC'd daily series and raw NWIS files are in the release zip |
| `code/tempdata/` | guarded data readers and `LabelBudget` (the real-label ledger) |
| `code/harness/` | the referee: batch builder, scorer, `register.py`, `exam.py` (once-only), `evaluate.py`, guard tests, registry |
| `code/arms_common/` | the one shared learner (`learner.py`, frozen), input normalisation, bank loaders and recipes (`MANIFEST.json`; banks not included) |
| `code/arms_*/` | the 11 registered arms (card, ratchet.json, predict.py, weights, label ledgers) and their group scripts; `work/` folders left out |
| `phase3/` | the exam's second-worker scripts, `analyze.py` (all tables and tests from the exam outputs) and the page builder |
| `phase3/page/water-temp-dial.html` | the interactive page (self-contained) |

Left out of the repository copy (all in the release zip `wtemp-dial-v1.0.zip`): the StreamHeat banks (~1 GB;
rebuild from the recipes, hashes in `MANIFEST.json`), the QC'd water-temperature series and raw NWIS downloads,
`scores.parquet` and the daily series (`harness/results/exam_20261128T125117/`), every `work/` folder, G1's Chronos-2 weights
(107 MB, Apache-2.0; `huggingface.co/autogluon/chronos-2-small`) and its venv (see `code/arms_gauged/g1/card.md`).
This folder is 14.5 MB.

To rerun the exam is not possible by design (`exam.py` refuses after `EXAM_DONE.json`). To re-score an arm on dev:
`source code/harness/env.sh; python3 code/harness/evaluate.py code/arms_<group>/<arm>` after restoring the data
products and banks from the release zip.

**In this repository (imported 29 Nov 2026).** Every file is as shipped (the release zip's SHA256SUMS.json checked on
import: 1,802 files, 0 bad), except:
- **Page v1.1.** `phase3/page/water-temp-dial.html` is version 1.1 of the page, which adds the "Where each approach wins"
  grid (and a device-width viewport). Its grid numbers come from `phase3/page/water-temp-dial-hero-compute.py`, which
  reads `results/exam_20261128T125117/scores.parquet` with the harness's paired bootstrap; re-run here, it reproduces
  every number and verdict on the page. `build_page.py` rebuilds version 1.0 (no grid) byte for byte into `work/phase3/`;
  the site serves 1.1 at
  `experiments/dial-wtemp/`.
- **Paths.** `code/harness/config.py`, `code/tempdata/__init__.py`, `phase3/analyze.py` and the grid script resolve
  the repository (water data root `$ML_RATCHET_WATER`, default `shared/water`; results in `results/`; re-runs write to
  `work/`, git-ignored) instead of `/home/claude/...`. The arm and data scripts keep their cloud paths: they are the
  record of what ran. Check on import: `phase3/analyze.py` rebuilt `results/analysis.json` with 0 differences.
- **Kept in git:** `results/exam_20261128T125117/scores.parquet` (3.2 MB), so the analysis and the grid can be re-run.
  **Git-ignored:** the daily series, the QC'd NWIS series (`code/data/proc/wt/`) and R4's pretrained checkpoint
  (`code/arms_common/pretrained/*.pt`); all are in the release zip.
- **StreamHeat** is also in `shared/water/streamheat/`, the platform copy (paths made repo-relative). Its checks re-run
  here against the repository's WaterSim (all 31 pinned WaterSim / WaterData files byte-identical to `main`): analytic,
  ledger, limits, reference, reach and generator pass, with differences at float precision (largest 0.25 % relative,
  in the ledger, inside its tolerance).
