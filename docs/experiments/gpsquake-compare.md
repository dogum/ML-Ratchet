# GPSQuake Bake-off, Real-Data Dial & Mondrian Calibration

*Method experiment, 5 Dec 2026. [Site page](https://dogum.github.io/ML-Ratchet/experiments/gpsquake-compare/). Scripts, frozen pre-registration and raw exam outputs: [`experiments/gpsquake-compare/`](../../experiments/gpsquake-compare/). Locked control: [`models/gpsquake/`](../../models/gpsquake/) (`GPSQuake v1.0`, `gpsquake_weights.npz`, untouched).*

In the [River Bake-off](bakeoff-river.md) and [Vehicle Bake-off](bakeoff-vehicle.md), generic sparse Gaussian processes finished last or near-last on tabular and sequence benchmarks, while gradient-boosted trees, recurrent networks and transformers led. **GPSQuake v1.0** inverted that outcome on daily 3-component GNSS geodesy by embedding the governing physical covariance directly inside an exact Gaussian process (quasi-periodic seasonal loading, two-scale Matérn-1/2 flicker + Matérn-3/2 random-walk noise, empirical-Bayes pre-event scaling, isolated-blunder precision guard, and closed-form continuous-UTC rank-3 Woodbury marginal likelihoods for earthquake steps, postseismic relaxation and slow-slip ramps), paired with a 48-inducing-point ARD RBF Sparse GP classification head (`1,278` stored floats).

This controlled comparison holds GPSQuake's frozen data completely fixed — `train2` (`N = 2,700` Okada + quiet-NGL simulations), frozen simulated `val2` (`N = 750`), real `dev` (`N = 71`: 21 Alaska/Italy earthquakes, 25 Cascadia 2010–2014 ETS, 25 quiet), and held-out real `exam` (`N = 258`: 100 Noto 2024 \(M_w\) 7.5, 8 Kamchatka 2025 \(M_w\) 8.8, 70 Cascadia 2017–2023 ETS, 80 quiet global seasonal stations) — and varies three axes:

1. **Learner family (0 real training labels):** swaps out the Sparse GP readout on identical Physics-GP sufficient statistics (`gp_plus_gbdt`, `gp_plus_mlp`, `gp_pure`) and replaces the Physics-GP altogether with GP-free simulation-trained learners (`gbdt_classical` on 38 classical/WLS features and `cnn1d_raw`, a 3-seed dilated 1-D ResNet directly on the 426-day raw ENU + σ + mask record).
2. **Real-data dial (`k = 71` dev labels):** tests whether 71 real dev labels alone (`dial_real_only_classical`, Dial Stop 6) or L2-regularized fine-tuning on top of locked `gp_v1` (`dial_sim_pretrain_dev_ft`, Dial Stop 5) beat zero-label simulation on unseen continents.
3. **Uncertainty calibration & diagnostics:** compares `gp_v1`'s global dev widening against `mlratchet.calibrate.MondrianConformal` (`shrink_k = 10, min_n = 5, widen_only = True`), runs exact path-dependent TreeSHAP (`mlratchet.gbm.TreeEnsemble.treeshap`) on `val2` vs `dev`, and tests label-free cross-family disagreement (`mlratchet.twintest.disagreement_detector`) on the real exam.

Everything was pre-registered and frozen in [`experiments/gpsquake-compare/PREREG.md`](../../experiments/gpsquake-compare/PREREG.md) (`prereg_log.json`, SHA-256 `177d967ff4939574e68c2832d9c358bd2abe2ad9bb0a4613e8178991ab895225`) before opening the exam split. All 11 arms were scored once together (`results/exam_results.json`); locked `gp_v1` reproduced `models/gpsquake/training/logs/exam.json` to `7e-9` on all 43 shared metrics (the pre-registered bound was `1e-6`; the script asserts `1e-4`). Statistical verdicts (`win` / `loss` / `tie`) use `10,000` paired bootstrap resamples over the 258 exam windows (`seed = 20261206`) against `gp_v1`; a difference is called a win or loss only when the 95 % CI excludes `0`. The resampling treats every window as independent, although the 70 Cascadia windows come from 27 stations; see [Caveats](#caveats-review-6-dec-2026).

## Verdict

- **H1 — Physics-Kernel GP vs GP-free learners (0 real labels): the Physics-Kernel GP wins on displacement and slow-slip detection.**
  - Against the end-to-end 1-D dilated ResNet CNN (**`cnn1d_raw`**, `98,259` weights), `gp_v1` wins on every major metric: Macro-F1 `0.845` vs `0.644` (`-0.201` loss), Brier `0.2291` vs `0.4178` (loss), All-EQ horizontal MAE **`2.03 mm` vs `29.50 mm`** (`+27.47 mm` loss; Noto `1.63` vs `25.30 mm`, Kamchatka `7.07` vs `82.01 mm`), and Cascadia ETS recall `0.786` vs `0.443` (loss). Notably, `cnn1d_raw` had the *highest* real dev Macro-F1 (`0.776` vs `gp_v1`'s `0.736`), yet collapsed on unseen continents and could not extrapolate coseismic amplitude across `3–1,673 mm` without an exact covariance-weighted linear solve.
  - Against the GP-free 3-seed GBDT on 38 classical/WLS features (**`gbdt_classical`**, `30,723` params, `6.5×` faster at `23.7 ms/sta`), `gp_v1` wins on All-EQ horizontal MAE (**`2.03 mm` vs `3.02 mm`**, `+0.99 [+0.79, +1.19]` loss; Noto `1.63` vs `2.73 mm`, `+1.10 mm`) and Cascadia ETS recall (`0.786` vs `0.614`, `-0.171` loss), while Macro-F1 (`0.845` vs `0.796`, `[-0.106, +0.006]`) and Brier (`0.2291` vs `0.2600`) land just inside a tie. Trees lift raw Bevis & Brown WLS a long way (`Macro-F1 0.568 -> 0.796`, `Quiet FAR 0.688 -> 0.125`), yet the exact GP colored-noise covariance alone is still worth `-1.0 mm` (`33%` lower displacement error) and `+17.1 pp` on slow-slip recall.
- **H2 — Readout family swap on identical Physics-GP features (0 real labels): smooth readouts tie at the top and beat axis-aligned trees.**
  - **`gp_plus_mlp`** (3-seed residual MLP, `5,673` params) ties `gp_v1` on Macro-F1 (`0.847` vs `0.845`, `+0.002 [-0.030, +0.034]` tie), Brier (`0.2258` vs `0.2291`, tie) and All-EQ MAE (`2.02` vs `2.03 mm`, tie), while winning EQ recall (`0.917` vs `0.880`, `+0.037` win) and trading off slightly lower ETS recall (`0.729` vs `0.786`, tie).
  - **`gp_plus_gbdt`** (3-seed LightGBM, `26,157` params, `0.0` parity vs pure-numpy `mlratchet.gbm`) scored **highest of all arms on frozen simulated `val2`** (`0.6847` vs `gp_v1`'s `0.6750`), yet **lost to `gp_v1` on the real exam** (`Macro-F1 0.810`, `-0.036 [-0.068, -0.005]` loss; `ETS recall 0.657`, `-0.129` loss; and had already dropped to `0.674` on real `dev`). Axis-aligned splits on continuous log-Bayes factors overfit the simulator's sharp synthetic step-vs-ramp boundary, whereas the smooth RKHS Sparse GP and residual MLP transferred cleanly.
  - **`gp_pure`** (`r5_utc_qp`, `63` kernel parameters, zero learned readout) ties on Macro-F1 (`0.830`, `-0.015` tie), loses slightly on Brier (`0.2496`) and EQ MAE (`2.05 mm`), and **wins Quiet FAR (`0.050` vs `0.125`, `-0.075` win — only 4 false alarms in 80 quiet stations)**.
- **H3 — Scarce real-data dial (`k = 71` dev labels): zero-label physics simulation beats real-only on unseen earthquake physics and ties fine-tuning.**
  - **`dial_real_only_classical`** (Dial Stop 6, shallow LightGBM selected by 5-fold dev CV, `0` simulations) fit dev to `0.985` F1 and reached `0.819` exam Macro-F1 (`-0.026` tie, helped by Cascadia 2010–14 -> 2017–23 ETS transfer at `0.771` recall), yet **lost on Brier (`0.2893`, `+0.0602` loss), EQ recall (`0.806`, `-0.074` loss) and All-EQ horizontal MAE (`4.51 mm` vs `2.03 mm`, `+2.47 mm` loss; Noto `4.01 mm`, Kamchatka `10.72 mm`)**.
  - **`dial_sim_pretrain_dev_ft`** (Dial Stop 5, locked `gp_v1` + L2 linear residual on 71 dev labels): in 5-fold dev CV, zero fine-tuning (`C = 0.0`, log-loss `0.8188`) beat every `C > 0` (`0.8323..1.1989`); at the lightest non-zero `C = 0.01`, it tied `gp_v1` across every single exam metric (`F1 0.838`, `Brier 0.2322`, `MAE 2.03 mm`).
- **H4 — Mondrian conformal calibration (nominal 68.3 %, fitted on `n = 21` dev earthquakes): honest tie / small-dev ceiling.**
  - Locked `global_dev_widen` (`[2.65 E, 1.52 N, 2.03 U]`) already cut raw GP worst-stratum under-coverage from `47.2 pp` (`21.1%` Kamchatka) to `15.6 pp` (`52.6%` Kamchatka, `95.0%` Noto, mean half-width `3.38 mm`).
  - Pre-registered primary **`mondrian_scale`** (chosen pre-exam by dev LOO coverage `69.8%` vs `74.6%` for `mondrian_noise`) tied `global_dev_widen` on worst-stratum under-coverage (`15.6 pp`, Kamchatka `52.6%`, Noto `94.0%`, mean HW `3.42 mm`), modestly trimming over-coverage on `< 20 mm` stations (`92.3% -> 90.3%`, HW `3.11 -> 2.87 mm`). **`mondrian_noise`** worsened Kamchatka to `47.4%` (`20.9 pp` gap). With only `n = 21` dev earthquakes (`7` above `20 mm`, none above `150 mm`), Mondrian cannot calibrate an unseen `M_w 8.8` megathrust regime (`1,673 mm` slip).
- **H5 — Label-free cross-family disagreement & exact TreeSHAP: a useful signal (a diagnostic, not a ratchet verdict; no confidence intervals).**
  - Without labels at inference, total-variation probability disagreement between `gp_v1` and GP-free **`gbdt_classical`** flags `gp_v1` exam misclassifications at **`AUROC = 0.818`** (`top-20%` disagreement rows carry `32.7%` error rate vs `10.2%` in the bottom `80%`, **`3.21×` enrichment**). Comparing `gp_v1` vs `gp_plus_gbdt` adds `AUROC = 0.757` (`2.88×`) and correlates with real earthquake displacement error at `Spearman r = +0.454` (`p = 1e-6`, `2.70×` top-decile MAE enrichment).
  - Ranking all 258 exam stations purely by label-free horizontal displacement disagreement `||d_gp - d_alt||` puts the two uncataloged quiet archive glitches **`GEOF`** (#1 out of 258 across all three pairs: `110,080 mm`, `28,060 mm`, `1,200 mm`) and **`GITG`** (#2 vs both tree arms: `120.6 mm`, `8.45 mm`) at the very top (`9.99×` quiet-stratum error enrichment).

## 1. Headline Exam Leaderboard (`N = 258` real stations)

All learned simulation-only arms trained on `train2` (`N = 2,700`, 0 real labels) and selected strictly on frozen `val2` (`N = 750`). Dial arms trained strictly inside `dev` (`N = 71`, 5-fold stratified CV). Paired bootstrap verdicts (`10,000` resamples, `seed = 20261206`) compare each arm minus locked `gp_v1`.

| Arm | Labels | Macro-F1 (vs v1.0) | Brier | All-EQ H MAE mm (vs v1.0) | All-EQ Med | Noto MAE | Kam MAE | ETS Recall | EQ Recall | Quiet FAR | ms/sta |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Physics-GP + Sparse GP (`gp_v1` control)** | 0 (sim) | **0.845** (ref) | 0.2291 | **2.03** (ref) | 1.62 | 1.63 | 7.07 | **0.786** | 0.880 | 0.125 | 154.4 |
| Physics-GP alone (`gp_pure`, `r5_utc_qp`) | 0 (sim) | 0.830 (-0.015 tie) | 0.2496 | 2.05 (+0.01 loss) | 1.63 | 1.64 | 7.08 | 0.686 | 0.861 | **0.050** | 154.4 |
| Physics-GP + GBDT (`gp_plus_gbdt`, 3-seed) | 0 (sim) | 0.810 (-0.036 loss) | 0.2447 | 2.05 (+0.01 tie) | 1.59 | 1.69 | **6.51** | 0.657 | **0.917** | 0.150 | 155.7 |
| Physics-GP + Residual MLP (`gp_plus_mlp`, 3-seed) | 0 (sim) | **0.847** (+0.002 tie) | **0.2258** | **2.02** (-0.02 tie) | **1.57** | **1.61** | 7.06 | 0.729 | **0.917** | 0.113 | 154.4 |
| GP-free GBDT on 38 classical feat (`gbdt_classical`) | 0 (sim) | 0.796 (-0.049 tie) | 0.2600 | 3.02 (+0.99 loss) | 2.69 | 2.73 | 6.77 | 0.614 | 0.898 | 0.125 | 23.7 |
| GP-free 1-D Dilated ResNet CNN (`cnn1d_raw`) | 0 (sim) | 0.644 (-0.201 loss) | 0.4178 | 29.50 (+27.47 loss) | 10.47 | 25.30 | 82.01 | 0.443 | 0.676 | 0.163 | **4.5** |
| Dial Stop 6: Real-only classical (`dial_real_only_classical`) | 71 dev | 0.819 (-0.026 tie) | 0.2893 | 4.51 (+2.47 loss) | 2.69 | 4.01 | 10.72 | 0.771 | 0.806 | 0.100 | 22.4 |
| Dial Stop 5: Sim-GP + dev fine-tune (`dial_sim_pretrain_dev_ft`) | 71 dev | 0.838 (-0.007 tie) | 0.2322 | 2.03 (-0.00 tie) | 1.62 | 1.63 | 7.08 | 0.786 | 0.870 | 0.138 | 154.4 |
| *Bevis & Brown (2014) WLS + BIC* | classical | 0.568 (-0.278 loss) | 0.6937 | 3.18 (+1.15 loss) | 2.74 | 2.79 | 8.06 | 0.486 | 0.935 | 0.688 | 31.7 |
| *15-day pre/post median detector* | classical | 0.641 (-0.204 loss) | 0.5078 | 8.72 (+6.69 loss) | 4.42 | 6.08 | 41.72 | 0.300 | 0.944 | 0.312 | 1.1 |
| *Always seasonal / zero slip* | dumb | 0.158 (-0.687 loss) | 0.6667 | 94.57 (+92.53 loss) | 14.87 | 78.29 | 298.07 | 0.000 | 0.000 | 0.000 | 0.0 |

### Paired 95 % Bootstrap Differences (`arm − gp_v1`, 10,000 resamples)

| Arm | Δ Macro-F1 [95% CI] | Δ Brier [95% CI] | Δ All-EQ H MAE (mm) | Δ Noto MAE (mm) | Δ ETS Recall | Δ EQ Recall | Δ Quiet FAR |
|---|---|---|---|---|---|---|---|
| `gp_pure` | -0.015 [-0.056, +0.025] tie | +0.0205 [+0.0028, +0.0378] **loss** | +0.01 [+0.00, +0.03] **loss** | +0.01 [+0.00, +0.03] **loss** | -0.100 [-0.200, +0.000] tie | -0.018 [-0.046, +0.000] tie | -0.075 [-0.138, -0.025] **win** |
| `gp_plus_gbdt` | -0.036 [-0.068, -0.005] **loss** | +0.0156 [-0.0112, +0.0446] tie | +0.01 [-0.07, +0.10] tie | +0.06 [-0.00, +0.13] tie | -0.129 [-0.214, -0.057] **loss** | +0.037 [+0.009, +0.074] **win** | +0.025 [+0.000, +0.062] tie |
| `gp_plus_mlp` | +0.002 [-0.030, +0.034] tie | -0.0033 [-0.0242, +0.0186] tie | -0.02 [-0.04, +0.01] tie | -0.02 [-0.04, +0.01] tie | -0.057 [-0.143, +0.014] tie | +0.037 [+0.009, +0.074] **win** | -0.013 [-0.050, +0.025] tie |
| `gbdt_classical` | -0.049 [-0.106, +0.006] tie | +0.0309 [-0.0178, +0.0785] tie | +0.99 [+0.79, +1.19] **loss** | +1.10 [+0.93, +1.26] **loss** | -0.171 [-0.300, -0.043] **loss** | +0.018 [-0.018, +0.056] tie | +0.000 [-0.100, +0.100] tie |
| `cnn1d_raw` | -0.201 [-0.264, -0.138] **loss** | +0.1887 [+0.1331, +0.2430] **loss** | +27.47 [+16.93, +40.80] **loss** | +23.67 [+15.36, +33.96] **loss** | -0.343 [-0.486, -0.186] **loss** | -0.204 [-0.287, -0.130] **loss** | +0.037 [-0.050, +0.138] tie |
| `dial_real_only_classical` | -0.026 [-0.079, +0.025] tie | +0.0602 [+0.0159, +0.1025] **loss** | +2.47 [+1.55, +3.63] **loss** | +2.38 [+1.42, +3.58] **loss** | -0.014 [-0.129, +0.100] tie | -0.074 [-0.130, -0.018] **loss** | -0.025 [-0.125, +0.075] tie |
| `dial_sim_pretrain_dev_ft` | -0.007 [-0.028, +0.013] tie | +0.0031 [-0.0046, +0.0107] tie | -0.00 [-0.01, +0.00] tie | -0.00 [-0.01, +0.00] tie | +0.000 [-0.057, +0.057] tie | -0.009 [-0.028, +0.000] tie | +0.013 [+0.000, +0.037] tie |

### Generalization Trajectory: Frozen `val2` -> Real `dev` -> Held-out Real `exam`

| Arm | Stored params | `val2` composite (`F1`) | Real `dev` F1 (`eqH MAE`) | Real `exam` F1 (`eqH MAE`) | Dev widen `[E, N, U]` |
|---|---:|---|---|---|---|
| `gp_v1` | `1,278` | `0.6750` (`0.846`) | `0.736` (`2.50 mm`) | **`0.845`** (`2.03 mm`) | `[2.65, 1.52, 2.03]` |
| `gp_pure` | `63` | `0.6445` (`0.810`) | `0.691` (`2.52 mm`) | `0.830` (`2.05 mm`) | `[2.27, 1.22, 2.03]` |
| `gp_plus_mlp` | `5,673` | `0.6741` (`0.827`) | `0.730` (`2.45 mm`) | **`0.847`** (`2.02 mm`) | `[2.66, 2.30, 2.76]` |
| `gp_plus_gbdt` | `26,157` | **`0.6847`** (`0.850`) | `0.674` (`2.48 mm`) | `0.810` (`2.05 mm`) | `[2.28, 1.08, 2.03]` |
| `gbdt_classical` | `30,723` | `0.4761` (`0.803`) | `0.756` (`2.96 mm`) | `0.796` (`3.02 mm`) | `[6.16, 2.52, 2.67]` |
| `cnn1d_raw` | `98,259` | `0.5756` (`0.779`) | **`0.776`** (`11.05 mm`) | `0.644` (`29.50 mm`) | `[1.00, 1.00, 1.00]` |
| `dial_real_only_classical` | shallow trees | `0.4247` (`0.657`) | `0.985*` (`3.23 mm`) | `0.819` (`4.51 mm`) | `[3.18, 1.17, 2.04]` |
| `dial_sim_pretrain_dev_ft` | `1,278 + 57` | `0.6704` (`0.840`) | `0.759*` (`2.47 mm`) | `0.838` (`2.03 mm`) | `[2.65, 1.52, 2.50]` |

*\*In-sample on `dev` because the two dial arms train on the 71 dev labels (selected by 5-fold stratified CV).*

Two diagnostic details stand out in the table above:
1. **`gp_plus_gbdt` illustrates why ML Ratchet requires a real dev gate:** it beat `gp_v1` on frozen simulated `val2` (`0.6847` vs `0.6750`), yet fell `-0.062` F1 on real `dev` (`0.674`) — failing the dev gate — and then lost on the held-out exam (`0.810`, `-0.036`).
2. **`gbdt_classical`'s `6.16×` East widening factor:** Bevis & Brown WLS treats daily GNSS errors as white noise, severely underestimating formal displacement standard errors in the presence of flicker/random-walk noise (raw dev East coverage only `19.0%` vs `28.6%` for the GP). Even after dev conformal widening, its mean earthquake error bar (`6.02 mm` on dev) is nearly twice as wide as `gp_v1`'s (`3.29 mm`).

## 2. Uncertainty Calibration: Global Widen vs Mondrian Conformal (Nominal 68.3 %)

All calibrators wrap locked `gp_v1`'s raw displacement sigmas (`widen_only = True`, fitted strictly on the `n = 21` dev earthquakes, `shrink_k = 10, min_n = 5`). Evaluated across all `319` finite exam earthquake components (`300` Noto + `19` Kamchatka).

| Calibration method | Dev LOO cov | Exam pooled cov | Noto cov (mean HW) | Kamchatka cov (mean HW) | `< 20 mm` cov (HW) | `>= 20 mm` cov (HW) | Worst event under-cov gap | Mean HW (mm) |
|---|---:|---:|---|---|---|---|---:|---:|
| `raw_gp` (uncalibrated) | — | 63.3% | 66.0% (1.60 mm) | 21.1% (2.00 mm) | 62.1% (1.50 mm) | 65.3% (1.83 mm) | 47.2 pp | 1.62 |
| `global_dev_widen` (`gp_v1`) | 71.4% | 92.5% | 95.0% (3.33 mm) | 52.6% (4.19 mm) | 92.3% (3.11 mm) | 92.7% (3.80 mm) | **15.6 pp** | 3.38 |
| `mondrian_scale` *(pre-reg primary)* | **69.8%** | 91.5% | 94.0% (3.35 mm) | 52.6% (4.46 mm) | 90.3% (2.87 mm) | 93.5% (4.28 mm) | **15.6 pp** | 3.42 |
| `mondrian_noise` | 74.6% | 91.8% | 94.7% (3.27 mm) | 47.4% (3.78 mm) | 92.3% (3.05 mm) | 91.1% (3.70 mm) | 20.9 pp | 3.30 |

Why did Mondrian tie rather than beat global widening here (unlike [TreeTwin](treetwin.md), where it cut worst-stratum under-coverage 2–4×)? Two physical reasons:
- **Noto is cleaner than dev** (`1.63 mm` MAE vs `2.50 mm` on Alaska/Italy dev), so every dev-fitted multiplier over-covers Noto (`94–95%`).
- **Kamchatka (`M_w 8.8`, `3–1,673 mm`) is an out-of-support megathrust regime:** the largest of the 21 dev earthquakes is `267 mm` (Simeonof AC12; three exceed `150 mm`), and only `7` fall in `>= 20 mm`. Stratifying by pre-event station noise (`mondrian_noise`) actually hurt Kamchatka (`47.4%`), confirming that Kamchatka's residuals come from rapid near-field postseismic/aftershock motion rather than pre-event background noise.

## 3. Exact TreeSHAP Diagnostics (Real `dev` vs Simulated `val2`)

Computed via pure-numpy `mlratchet.gbm.TreeEnsemble.treeshap` (exact Shapley efficiency error `5.33e-15` for `gp_plus_gbdt`, `9.77e-15` for `gbdt_classical`; `0.0` prediction diff vs LightGBM) before opening the exam split.

### `gp_plus_gbdt` (21 Physics-GP features) — Dev vs Val2 Group Attributions

| Feature group | EQ dev \|SHAP\| (share) | EQ val2 | SSE dev \|SHAP\| (share) | SSE val2 | Seasonal dev \|SHAP\| (share) | Seasonal val2 |
|---|---:|---:|---:|---:|---:|---:|
| GP Bayes factors & base logits | **1.625** (53.7%) | 1.929 | **0.692** (51.8%) | 0.889 | **0.880** (44.2%) | 0.895 |
| GP displacement amplitude & SNR | 1.060 (35.0%) | 1.044 | 0.329 (24.6%) | 0.400 | 0.781 (39.2%) | 0.773 |
| Onset timing & SSE duration | 0.283 (9.4%) | 0.268 | 0.193 (14.5%) | 0.244 | 0.193 (9.7%) | 0.206 |
| Pre-event EB noise scales | 0.041 (1.4%) | 0.035 | 0.065 (4.9%) | 0.083 | 0.090 (4.5%) | 0.107 |
| Postseismic relaxation ratio | 0.014 (0.5%) | 0.015 | 0.045 (3.4%) | 0.040 | 0.042 (2.1%) | 0.050 |

Exact TreeSHAP pinpoints why `gp_plus_gbdt` overfit simulated `val2`: its single largest feature is `asinh_lbf_eq_minus_sse` (`val2 = 1.630` vs `dev = 1.354` for earthquake; `0.826` vs `0.639` for slow slip). Real Cascadia ETS episodes and small Alaska/Italy earthquakes exhibit softer step-vs-ramp Bayes-factor contrast than simulated `val2`, causing hard tree thresholds trained on `val2` to drop real ETS recall (`0.752` val2 -> `0.480` dev -> `0.657` exam).

### `gbdt_classical` (38 GP-free features) — Dev vs Val2 Group Attributions

| Feature group | EQ dev \|SHAP\| (share) | EQ val2 | SSE dev \|SHAP\| (share) | SSE val2 | Seasonal dev \|SHAP\| (share) | Seasonal val2 |
|---|---:|---:|---:|---:|---:|---:|
| WLS amplitude & SNR | **0.951** (29.8%) | 1.125 | 0.234 (16.6%) | 0.248 | 0.644 (33.4%) | 0.605 |
| WLS evidence (step vs ramp BIC) | 0.797 (24.9%) | 0.896 | 0.306 (21.7%) | 0.359 | **0.672** (34.9%) | 0.739 |
| Multi-horizon median & SNR | 0.552 (17.3%) | 0.638 | **0.401** (28.4%) | 0.549 | 0.283 (14.7%) | 0.265 |
| WLS timing & ramp duration | 0.511 (16.0%) | 0.395 | 0.013 (1.0%) | 0.010 | 0.018 (0.9%) | 0.019 |
| Step-vs-ramp sharpness & jumps | 0.263 (8.2%) | 0.350 | 0.334 (23.7%) | 0.375 | 0.216 (11.2%) | 0.225 |

Without a colored-noise GP covariance matrix, slow-slip detection in `gbdt_classical` leans primarily on non-parametric **multi-horizon median shifts (`28.4%`)** and **near-`t = 0` jump sharpness (`23.7%`, led by `max_3d_jump_near0_ratio`)** rather than WLS BIC alone.

## 4. Label-Free Cross-Family Disagreement on the Held-Out Exam

Evaluated without labels at inference across all `N = 258` exam stations, comparing locked `gp_v1` against each alternative arm via total-variation probability distance `0.5 * ||p_gp - p_alt||_1` and horizontal vector disagreement `||d_gp - d_alt||_2`.

| Pair | Miscls AUROC (vs `gp_v1` wrong) | Top-20% vs Bot-80% Error Rate (Enrichment) | EQ Disp Spearman r (Top-10% MAE Enrich) | Quiet Disp Spearman r (Top-10% Enrich) | #1 & #2 All-Exam Disp Disagreements |
|---|---:|---|---|---|---|
| **`gp_v1` vs `gbdt_classical`** | **0.818** | **32.7% vs 10.2% (`3.21×`)** | +0.045 (`2.43×`) | +0.462 (`9.99×`) | **GEOF** (`110,080 mm`), **GITG** (`120.6 mm`) |
| **`gp_v1` vs `gp_plus_gbdt`** | 0.757 | 30.8% vs 10.7% (`2.88×`) | **+0.454** (`2.70×`) | **+0.773** (`9.99×`) | **GEOF** (`1,200.5 mm`), **GITG** (`8.45 mm`) |
| **`gp_v1` vs `cnn1d_raw`** | 0.709 | 26.9% vs 11.7% (`2.31×`) | -0.040 (`2.65×`) | +0.484 (`9.99×`) | **GEOF** (`28,059.7 mm`), SKUR (`516.1 mm`) |

This is a candidate zero-label safeguard, measured on this one exam: running the `23.7 ms` pure-numpy `gbdt_classical` shadow model beside `gp_v1` catches **3.2× more misclassifications** in its top disagreement quintile (including shipped exam station `MGRB`, a 2019 Cascadia ETS episode that `gp_v1` misclassified as an earthquake while both `gbdt_classical` and `cnn1d_raw` identified it as slow slip) and surfaces the two uncataloged NGL archive glitches (`GEOF` and `GITG`) at ranks #1 and #2 out of 258 stations.

## What this does and does not show

- **It shows** *why* Gaussian processes belong in ML Ratchet despite finishing last in the River Bake-off: when the governing covariance of the data *is* a physical Gaussian process (quasi-periodic seasonal loading + flicker/RW colored noise + linear-Gaussian step/ramp/postseismic basis), exact GP inference beats both end-to-end 1-D CNNs (`2.03` vs `29.50 mm` MAE, `0.845` vs `0.644` F1) and classical-feature GBDTs (`2.03` vs `3.02 mm` MAE, `0.786` vs `0.614` ETS recall) using `1,278` total floats and zero real labels.
- **It shows** that once exact Physics-GP sufficient statistics are computed, smooth readouts (`Sparse GP` and `Residual MLP`) tie on the real exam (`0.845` vs `0.847` F1, `2.03` vs `2.02 mm` MAE) while axis-aligned trees overfit the simulator's decision boundary (`0.6847` `val2` -> `0.810` exam).
- **It shows** that `71` real dev labels from Alaska, Italy and 2010–14 Cascadia are not enough for either real-only training (`4.51 mm` MAE loss) or dev fine-tuning (`0.838` tie) to beat zero-label physics simulation on unseen continents, and `21` dev earthquakes are too few for Mondrian conformal calibration to fix out-of-support megathrust coverage.
- **It does not** test larger simulation banks (`> 2,700` episodes) or hybrid CNN-plus-WLS architectures that might narrow `cnn1d_raw`'s gap, nor does it evaluate a label-rich real-data regime (`> 500` real earthquakes).

## Caveats (review, 6 Dec 2026)

Found when this experiment was imported (PR #37). None of them changes a headline verdict in a way we could measure; they are listed so the numbers are read correctly.

- **Bootstrap clusters.** The exam has 70 Cascadia slow-slip windows from only 27 stations (BCES alone has 7), but the bootstrap resamples windows, not stations. Confidence intervals on slow-slip recall, and on macro-F1 and Brier, are therefore too narrow. The verdicts nearest the line (`gp_plus_gbdt` macro-F1 `[-0.068, -0.005]` and slow-slip recall `[-0.214, -0.057]`; `gbdt_classical` slow-slip recall `[-0.300, -0.043]`) might be ties under a station-cluster bootstrap. Per-window predictions were not saved, so this could not be re-run without the data.
- **Error bars of the readout-swap arms.** `features.py` passes `gp_v1`'s and `gp_pure`'s class-marginalised sigmas to `bma_displacement()` as if they were class-conditional, so the between-class spread is counted twice for `gp_plus_gbdt`, `gp_plus_mlp` and `dial_sim_pretrain_dev_ft`. Only their raw sigmas, and hence their dev widening factors (the last column of the trajectory table), are affected; point predictions, classification metrics and the `gp_v1` calibration study are not.
- **Pre-registration timing.** `prereg_log.json` records the freeze 2.5 minutes before the exam run (`00:47:25Z` vs `00:49:55Z`, 6 Dec 2026). `PREREG.md`, the scripts and the results arrived in one commit, so the order rests on that log and on `run_exam.py`'s hash check, not on git history.
- **The exam set.** The 258 windows are GPSQuake v1.0's second-pass exam set, after the Kamchatka station-join fix described in the [model card](../../models/gpsquake/MODEL_CARD.md).
- **Dev slow-slip years.** The 25 dev Cascadia windows come from three episodes (Aug 2010, Aug 2011, Nov 2014; see `models/gpsquake/model.yaml`). `PREREG.md` and earlier text said 2010–16; this page now says 2010–14. The frozen pre-registration is left as written.
