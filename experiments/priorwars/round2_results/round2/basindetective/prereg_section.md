## 9. BasinDetective  (`basindetective`)

BasinDetective (Watershed phase 2) adapter. Read-only use of the model's training workspace and released weights.

Rows = CAMELS-US basins. Features = the model's own ~150-feature vector (feats/real_*.npz, bank shards).
Targets = the six out-of-period change targets (real truth) + regulated (dor > 0.1), exactly the model's dev composite.
Dev: 52 dev basins, calibration 1999-2008 -> early window 1980-89 (the model's own dev protocol).
Exam: 619 basins, 1999-2008 -> 1989-99.

Paths (repository): bank/ and feats/ are in the model's training workspace (pw_paths.model_work), rebuilt by
models/basindetective/training (simbank.py, realfeats.py); the released network is models/basindetective/basindetective/
model.py with weights/basindetective_v1.npz. In the sandbox all of these sat under water/detective/ (release/ held the
package and weights).

- Feature table: 150 columns. Dev rows: 52. Exam rows: 619 (619 bootstrap units).
- Fitted targets: `d_logq` (reg), `d_rr` (reg), `d_bfi` (reg), `d_logq5` (reg), `d_logq95` (reg), `d_hfd` (reg), `reg` (clf).
- Scored items (metric): d_logq (rho, mdae); d_rr (rho, mdae); d_bfi (rho, mdae); d_logq5 (rho, mdae); d_logq95 (rho, mdae); d_hfd (rho, mdae); reg (auc).
- Headline: mean over the 6 change targets of Spearman rho and (2 AUC - 1) for regulated (= the model's dev composite).
- Bootstrap unit: per basin; 619 units.
- Card baselines re-scored beside the arms: GR4J model-implied (classical), no change (dumb).
- C-dev: no (the card has no dev-fitted classical learner).
- LC k values: [5, 10, 20, 40].

**Tuning results (dev and frozen simulated set only):**

- P on dev: headline 0.4515. P on the 400 frozen-sim rows: 0.7064.
- G-dev cross-validation inside dev: raw 0.3360; norm 0.3368 -> **raw**.
- G-sim on the frozen simulated set: raw@1024 0.6307; norm@1024 0.6331; raw@2048 0.6550; raw@4096 0.6703; raw@8192 0.6919 -> **raw @ 8192 rows**.

