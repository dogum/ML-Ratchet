# Pre-Registration: GPSQuake Learner Bake-off, Real-Data Dial & Mondrian Calibration

**Date:** 2026-12-05  
**Control:** Locked `GPSQuake v1.0` (`models/gpsquake/gpsquake_weights.npz`, untouched).  
**Status:** Frozen via `freeze.py` (`prereg_log.json`) **before** opening the held-out exam split for any comparison arm.

## 1. Scientific Questions & Pre-Registered Hypotheses

In ML Ratchet's River and Vehicle Bake-offs, generic sparse GPs finished last or near-last on tabular/sequence benchmarks, while trees, recurrent networks, and transformers led. **GPSQuake v1.0** inverted that outcome by embedding the governing geodetic covariance (quasi-periodic seasonal loading, two-scale flicker + random-walk noise, exact continuous-UTC Woodbury step/postseismic/slow-slip marginal likelihoods) directly inside an exact Gaussian process, paired with a 48-inducing-point ARD RBF Sparse GP classification head.

This controlled comparison holds the **frozen GPSQuake data** completely fixed (`train2` `N=2,700` Okada + quiet-NGL simulations, frozen simulated `val2` `N=750`, real `dev` `N=71`, held-out real `exam` `N=258`) and varies **(a) the learner family**, **(b) where scarce real labels (`k=71`) enter**, and **(c) error-bar calibration**:

- **H1 (GP Inductive Bias vs GP-Free Learners, 0 real labels):** On the same `train2` simulation bank, does the Physics-Kernel GP (`gp_v1`) beat both GP-free simulation-trained alternatives — **`gbdt_classical`** (3-seed LightGBM on 38 classical geodetic/WLS features) and **`cnn1d_raw`** (3-seed 1-D dilated multi-scale ResNet CNN directly on the 426-day raw ENU + sigma + mask sequence) — on held-out exam **3-class Macro-F1** and **all-earthquake 2-D horizontal MAE**?
- **H2 (Readout Family Swap on Identical Physics-GP Features, 0 real labels):** Holding the exact Physics-GP backbone (`gp_pure`, 63 kernel params) fixed, how does the locked 48-inducing-point ARD RBF Sparse GP (`gp_v1`) compare against **`gp_plus_gbdt`** (3-seed pure-numpy `mlratchet.gbm.TreeEnsemble`) and **`gp_plus_mlp`** (3-seed residual MLP) on the exact same 18 GP sufficient statistics + base log-Bayes factors?
- **H3 (Scarce Real-Data Dial, `k=71` dev labels):** With only 71 real labelled dev stations (21 Alaska/Italy earthquakes, 25 Cascadia 2010–16 ETS, 25 quiet), does **`dial_real_only_classical`** (real labels only, zero simulations) trail simulation-only `gp_v1` on unseen continents (Japan Noto + Russia Kamchatka + 2017–24 Cascadia), and does **`dial_sim_pretrain_dev_ft`** (L2-regularized dev fine-tune on top of `gp_v1` logits/features) beat or tie zero-label `gp_v1`?
- **H4 (Mondrian Conformal Calibration, nominal 68.27%):** Replacing `gp_v1`'s single dev widening vector `[2.65 E, 1.52 N, 2.03 U]` with `mlratchet.calibrate.MondrianConformal` (`widen_only=True, shrink_k=10, min_n=5`) stratified strictly by an input-observable regime (pre-event noise scale OR predicted horizontal displacement scale, chosen strictly by dev LOO coverage before exam): does it reduce worst-stratum coverage gap across Noto (`n=100`) and Kamchatka (`n=8`) without blowing up interval width, or does `n=21` dev earthquakes cap Mondrian gains?
- **H5 (Label-Free Cross-Family Disagreement & TreeSHAP):** Without labels at inference, does cross-family probability/displacement disagreement between `gp_v1` and GP-free arms (`gbdt_classical`, `cnn1d_raw`) enrich for misclassifications and high displacement errors (including uncataloged archive glitches `GEOF`/`GITG`)?

## 2. Iron Rules

1. **Control locked:** `models/gpsquake/gpsquake_weights.npz` is never modified. Its exam replay must reproduce `models/gpsquake/training/logs/exam.json` to `<= 1e-6`.
2. **Zero real training labels for all simulation-only arms (`gp_v1`, `gp_pure`, `gp_plus_gbdt`, `gp_plus_mlp`, `gbdt_classical`, `cnn1d_raw`):** Trained strictly on `train2` (`N=2,700`). Hyperparameters, checkpoints, and early stopping are selected strictly on frozen simulated `val2` (`N=750`), then checked against the same real dev gate (`N=71`) and calibrated for 68% error bars strictly on the 21 dev earthquakes.
3. **Strict dev-only training for real-data dial arms (`dial_real_only_classical`, `dial_sim_pretrain_dev_ft`):** Fitted and cross-validated strictly inside `dev` (`N=71`, 5-fold stratified CV). Because `dev` was used as the ratchet gate for `gp_v1`, dial arms are reported explicitly as a *real-data dial probe* rather than sim-only rungs.
4. **One-shot real exam:** `run_exam.py` verifies the SHA-256 of this `PREREG.md` against `prereg_log.json`, refuses to overwrite an existing `results/exam_results.json`, and evaluates every arm once on the exact same `N=258` held-out stations.
5. **Statistical protocol:** Paired bootstrap over exam stations (`n_boot = 10,000`, `np.random.default_rng(20261206)`) comparing each arm minus `gp_v1` on Macro-F1, Brier score, All-EQ 2-D horiz vector MAE & median, Noto horiz MAE, Kamchatka horiz MAE, Cascadia ETS recall, All-EQ recall, and Quiet seasonal FAR. A difference is called **win** or **loss** only when the 95% paired bootstrap CI excludes `0`; otherwise **tie**.

## 3. Registered Arms (9 Model Arms + 3 Existing Baselines + Conformal Wrappers)

### Simulation-Only Arms (0 real training labels; trained on `train2` `N=2,700`)

1. **`gp_v1`** *(Incumbent Control)*: Locked GPSQuake v1.0 (`r8_svgp_cls`, 1,278 floats: exact Physics-Kernel GP + 48-inducing-point ARD RBF Sparse GP classifier, exact Physics-GP displacement).
2. **`gp_pure`** *(Ablation)*: Same locked Physics-Kernel GP with `use_svgp_head=False` (63 kernel params; pure exact Bayesian model averaging).
3. **`gp_plus_gbdt`** *(Readout Swap — Trees)*: 3-seed LightGBM multiclass classifier (`seeds=[101, 102, 103]`, grid `num_leaves in {7, 15, 31}`, `min_child_samples in {20, 40}`, `learning_rate=0.04`, early stopping on `val2`) reading the exact same 18 Physics-GP sufficient statistics + 3 base log-Bayes factors (21 inputs), exported to pure-NumPy `mlratchet.gbm.TreeEnsemble` (exact `0.0` parity vs LightGBM). Exact Physics-GP displacement preserved.
4. **`gp_plus_mlp`** *(Readout Swap — Neural)*: 3-seed residual MLP (`18 -> 32 -> 32 -> 3`, LayerNorm, GELU, Dropout `0.15`, weight decay in `{1e-3, 1e-2}` selected on `val2`) adding `delta_logits` to `gp_pure`'s `base_logits` with the exact same loss as `train_svgp_readout`. Exact Physics-GP displacement preserved.
5. **`gbdt_classical`** *(GP-Free Tabular Trees)*: 3-seed LightGBM multiclass classifier (`mlratchet.gbm.TreeEnsemble`, same `val2` grid) trained on **38 GP-free classical geodetic features** (isolated-spike guard, weighted pre-event harmonic detrending, multi-horizon median offsets & sharpness ratios, day-0 partial-step projection, pre-event white/flicker MAD & block wander, and Bevis & Brown 2014 WLS step/post/ramp fits + BIC deltas). 3-D displacement uses probability-weighted WLS physical anchor `p1 * d_wls_eq + p2 * d_wls_sse` with dev-fitted split-conformal widening.
6. **`cnn1d_raw`** *(GP-Free End-to-End 1-D Dilated Multi-Scale ResNet CNN)*: 3-seed 1-D dilated residual CNN (~33k params/member; stem + 6 standard dilated residual blocks `ch=24, k=3, d=[1,2,4,8,16,32]`, BatchNorm1d, GELU, Dropout `0.12`, 4-zone temporal pooling + `t in [-3..+3]` center pooling) reading 13 daily channels directly (`arcsinh(y/5)`, scale-normalized `y/S`, `log(sig)`, `mask`, `t/365.25`, `cos/sin(2pi*t/365.25)`) plus 4 scalar context features (`log(S/5)` and pre/post/near0 valid fractions). Predicts 3-class logits AND scale-equivariant 3-D displacement `S * d_norm` + heteroscedastic `S * exp(log_sig_norm)`, trained with `CE + 2.0*SmoothL1_scale_norm + 0.08*betaNLL` on `train2`, best checkpoint selected on `val2`, dev-fitted split-conformal widening on the 21 dev earthquakes.

### Real-Data Dial Arms (`k = 71` Real Dev Labels)

7. **`dial_real_only_classical`** *(Dial Stop 6 — Real Labels Only, 0 simulations)*: Classifier trained strictly on the 71 real dev windows using the 38 GP-free classical features. Model family & regularization (L2 Multinomial Logistic Regression `C in {0.03, 0.1, 0.3, 1.0, 3.0}` vs shallow depth-2/3 LightGBM) chosen strictly by 5-fold stratified CV log-loss inside `dev`. Displacement uses WLS anchor weighted by predicted class probabilities.
8. **`dial_sim_pretrain_dev_ft`** *(Dial Stop 5 — Sim Pretrain + Real Fine-Tune)*: Starts from locked `gp_v1` logits and fits an L2-regularized linear residual `logits = logit_v1 + W @ z_18 + b` strictly on the 71 real dev windows, selecting `C in {0.01, 0.03, 0.1, 0.3, 1.0, 3.0}` via 5-fold stratified CV inside `dev`. Exact Physics-GP displacement preserved.

### Conformal Calibration Wrappers (Strict Dev-Only Fit on `n = 21` Dev Earthquakes)

9. **`gp_v1_mondrian_noise`** & **`gp_v1_mondrian_scale`**: Locked `gp_v1` raw displacement sigmas wrapped with `mlratchet.calibrate.MondrianConformal(target=0.6827, widen_only=True, shrink_k=10.0, min_n=5)` per component (and pooled across ENU for small-`n` stability check), stratified strictly by input-only observables:
   - `noise`: station pre-event horizontal EB noise scale `<= dev_median` vs `> dev_median`,
   - `scale`: predicted horizontal displacement `< 20 mm` vs `>= 20 mm`.
   Both are logged transparently alongside `gp_v1` global widening; strictly from pre-exam dev LOO coverage gap against 68.27%, **`gp_v1_mondrian_scale`** (LOO 69.8%, +1.6 pp) is selected as the primary Mondrian arm ahead of `gp_v1_mondrian_noise` (LOO 74.6%, +6.3 pp).

### Reference Baselines (Reproduced on Exact Same Exam)

- **`bevis_brown_wls`**, **`pre_post_median`**, **`dumb_zero`** (identical to `models/gpsquake/training/baselines.py`).

## 4. Diagnostics (No Additional Exam Selection)

- **Exact TreeSHAP (`mlratchet.gbm.TreeEnsemble.treeshap`)** on both `gp_plus_gbdt` (18+3 GP features) and `gbdt_classical` (38 classical features), comparing simulated `val2` vs real `dev` feature attributions to quantify what drives Earthquake vs Slow-Slip vs Seasonal separation and where sim-to-real shifts live.
- **Label-free cross-family disagreement (`mlratchet.twintest.disagreement_detector`)**: total-variation / L1 probability disagreement and 2-D horizontal displacement disagreement between `gp_v1` and each GP-free arm (`gbdt_classical`, `cnn1d_raw`), evaluated against real exam misclassification rate and displacement error (and inspecting whether uncataloged archive glitches `GEOF` and `GITG` stand out).
