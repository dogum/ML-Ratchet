# GPSQuake Learner Bake-off, Real-Data Dial & Mondrian Calibration

Controlled comparison on the exact frozen **GPSQuake v1.0** splits (`train2` `N=2,700`, `val2` `N=750`, `dev` `N=71`, `exam` `N=258`).
Locked `models/gpsquake/gpsquake_weights.npz` serves as the untouched simulation-only control.

## Layout

- `PREREG.md` / `prereg_log.json` — SHA-256 frozen pre-registration before opening the held-out exam.
- `features.py` — 21 Physics-GP stats, 38 GP-free classical geodetic features (accelerated exact QR Bevis & Brown WLS), and 13-ch × 426-day scale-equivariant 1-D CNN sequence tensors.
- `models_arms.py` — Pure-NumPy 3-seed GBDTs (`mlratchet.gbm.TreeEnsemble`), 3-seed Residual MLP, 3-seed 1-D Dilated Multi-Scale ResNet CNN, scarce real-dev dial arms (`k=71`), and `mlratchet.calibrate.MondrianConformal` wrappers.
- `train_arms.py` — Stage 1 (pre-exam only): caches `train2`/`val2`/`dev`, trains and selects all arms without ever reading `exam_*`, fits dev conformal calibration, and computes dev-vs-val2 exact TreeSHAP attributions.
- `run_exam.py` — Stage 2 (one-shot exam): verifies `PREREG.md` hash, refuses overwrite, replays locked `gp_v1`, scores all arms once on `N=258` real stations with 10,000 paired bootstraps over exam windows (not stations; see the write-up's caveats), and writes `results/exam_results.json`.
- `results/exam_results.json` — Raw exam scores, paired CIs, conformal audit, TreeSHAP tables, and label-free disagreement diagnostics.
- `build_page.py` + `page_template.html` — build the [site page](https://dogum.github.io/ML-Ratchet/experiments/gpsquake-compare/) (`site/public/experiments/gpsquake-compare/index.html`) from the committed results alone; no data needed.

## Reproducing

```bash
# Requires models/gpsquake/work/{real_splits.npz,banks/train2.npz,banks/val2.npz}
python3 experiments/gpsquake-compare/train_arms.py
python3 experiments/gpsquake-compare/freeze.py
python3 experiments/gpsquake-compare/run_exam.py
python3 experiments/gpsquake-compare/build_page.py   # site page, from results/ only
```

Full write-up: [`docs/experiments/gpsquake-compare.md`](../../docs/experiments/gpsquake-compare.md).
