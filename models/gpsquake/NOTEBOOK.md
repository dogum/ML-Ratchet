# GPSQuake Lab Notebook

Historical log of building, ratcheting, calibrating, and grading **GPSQuake v1.0** — the first Gaussian-process model in ML Ratchet. Entries are append-only and dated.

---

## 2026-12-05 — Scope, physics verification, and real GNSS data splits

### Physics checks (`training/simulator.py`, `training/physics_check.py`)
- Implemented full 3-D Okada (1985) rectangular dislocation (strike-slip, dip-slip, vertical-fault limit), Wells & Coppersmith (1994) rupture scaling, Marone (1991) logarithmic postseismic relaxation, megathrust slow-slip tanh transients, quasi-periodic seasonal loading, and power-law flicker/RW GNSS noise.
- Passed all independent verification checks (`work/checks/physics_check.json`):
  - Okada (1985) Table 2 Case 2 (`dip = 70°`): max abs err `3.86e-4`.
  - Vertical limit (`dip -> 90°`): `2.22e-6`; point-source limit (`r = 50 L`): `2.20e-6`.
  - 2-D infinite strike-slip Weertman analytical profile: `3.58e-7`.
  - GeoClaw / Clawpack vertical Okada reference: `7.41e-6`.
  - Power-law noise PSD slopes: flicker `-0.9965` (target `-1.00`), random walk `-1.9423` (target `-2.00`).

### Public data endpoints & frozen splits (`training/fetch_data.py`, `training/split.py`, `training/noise.py`)
- Reached NGL IGS20 (`https://geodesy.unr.edu/`), downloaded `DataHoldings.txt`, `steps.txt`, and 553 unique daily `.tenv3` files, plus five CC BY 4.0 Zenodo catalogs: `6443632` (Simeonof 2020 \(M_w\) 7.8), `7129160` (Amatrice 2016 \(M_w\) 6.0), `15479300` (Noto 2024 \(M_w\) 7.5), `20129865` (Kamchatka 2025 \(M_w\) 8.8), and `24205435` (PNSN Cascadia tremor 2010–2025).
- EarthScope/UNAVCO `.off` catalog (`data.unavco.org`) returned HTTP `401 Unauthorized`; recorded in `help_wanted` and not routed around.
- Verified zero station, event, or year overlap across all groups (`training/splits.json`):
  - **Noise pool:** `170` global quiet step-free stations (`1,210` windows for training) and `30` disjoint stations (`206` windows for frozen `val2`).
  - **Dev (`N = 71`):** 21 earthquakes (8 Simeonof + 13 Amatrice), 25 Cascadia 2010–2016 ETS windows, 25 quiet global seasonal stations.
  - **Exam (`N = 257` initial; `258` after Kamchatka coordinate-join fix below):** 100 Noto 2024 + Kamchatka 2025, 70 Cascadia 2017–2024 ETS (disjoint stations), 80 quiet global seasonal stations.

---

## 2026-12-05 — Simulation-only ratchet (`r1` to `r8_svgp_cls`)

- Fixed frozen simulated objective on `val2` (`N = 750`): `0.45*macro_F1 + 0.15*Brier_skill + 0.40*scale_norm_3D_disp_skill`, keep margin `> +0.01`, real dev gate (`N = 71`): `macro_f1` drop `<= 0.02`, `eq_horiz_mae` rise `<= max(12%, +0.50 mm)`, `seas_far` rise `<= +0.04`.
- Baselines on `val2` / `dev`:
  - `bevis_brown_wls`: `val2 = 0.2861`, `dev F1 = 0.557`, `eqR = 0.81`, `sseR = 0.68`, `FAR = 0.72`, `eqH_MAE = 3.09 mm`.
  - `pre_post_median`: `val2 = 0.3818`, `dev F1 = 0.581`, `eqR = 0.76`, `sseR = 0.36`, `FAR = 0.32`, `eqH_MAE = 10.28 mm`.
  - `dumb_zero`: `val2 = 0.0750`, `dev F1 = 0.174`, `eqH_MAE = 43.99 mm`.
- **r1 (kept, `val2 = 0.5435`, `dev F1 = 0.538`, `eqH_MAE = 5.93 mm`):** Textbook white + rigid-sinusoid GP on pure synthetic `p1_synth`.
- **r2 (kept, `val2 = 0.6336`, `dev F1 = 0.691`, `eqH_MAE = 3.07 mm`):** Added two-scale Matérn-1/2 flicker + Matérn-3/2 random-walk colored GNSS kernel, pre-event empirical-Bayes noise scaling, and rank-2 Woodbury postseismic log relaxation. Huge jump (`+0.090` on `val2`, dev EQ MAE cut almost in half).
- **r3 (rejected, `val2 = 0.5940`, `dev F1 = 0.595`):** Switched training backdrops to raw real quiet NGL windows (`train1`) without a spike guard. A single 2.7 km NGL archive glitch exploded pre-event log marginal likelihood and poisoned gradient steps.
- **Dev twin test (between `r3` and `r4`):** Found three concrete simulator-to-reality gaps on the 71 dev windows:
  1. Real quiet NGL stations carry 1–5 d snow/multipath blunders (`> 15 mm`); added a pre-factorization 1–5 d blunder precision guard.
  2. Real Cascadia ETS records contain an earlier ETS cycle `10–14 months` before \(t = 0\); added recurrent historical ETS cycles (`t in [-340, -140] d`) in physics `p2`.
  3. Real daily NGL positions average 24 h UTC, so an afternoon earthquake puts a fractional share \((1 - u)\) of its step on day 0. A discrete half-day step grid missed the partial day-0 sample and biased offsets by ~0.5–1.0 mm.
- **r4_discrete (rejected, `val2 = 0.6369`, `dev F1 = 0.688`, `eqH_MAE = 3.02 mm`):** Physics `p2` + blunder guard + quasi-periodic seasonal kernel + discrete step grid (`+0.003`, short of `+0.01`).
- **r5_utc_qp (kept, `val2 = 0.6445`, `dev F1 = 0.691`, `eqH_MAE = 2.52 mm`):** Added exact continuous-UTC day-0 marginalization (`RHO_UTC = 1/sqrt(12)`, closed-form rank-3 Woodbury via 3×3 cofactors; verified to `4.5e-9` against brute-force Cholesky). Passed margin (`+0.011`) and cut dev earthquake MAE from `3.07` to `2.52 mm`.
- **r6_utc_rigid (rejected, `val2 = 0.6431`):** Ablation disabling quasi-periodic seasonal modulation lost `-0.0014` on `val2`; quasi-periodic kernel kept.
- **r7_svgp (rejected by dev gate, `val2 = 0.6738`, `dev F1 = 0.748`, `eqH_MAE = 3.13 mm`):** Added 48-inducing-point ARD RBF Sparse GP readout over 18 physics-GP sufficient statistics for both class logits and displacement scaling. Frozen sim surged `+0.029` and dev F1 jumped to `0.748` (`sseR = 0.64`), but the learned displacement head degraded dev earthquake MAE from `2.52` to `3.13 mm` (above the `3.02 mm` dev gate limit). Dev gate caught the exact failure mode.
- **r8_svgp_cls (released, `val2 = 0.6750`, `dev F1 = 0.736`, `dev SSE R = 0.64`, `dev FAR = 0.16`, `dev eqH_MAE = 2.50 mm`):** Ablation keeping the Sparse GP classification-only (`use_svgp_disp = False`) so exact linear-Gaussian physics-GP Okada amplitudes remain untouched. Beat `r5_utc_qp` by `+0.0305` on `val2`, raised dev SSE recall `0.48 -> 0.64`, and improved dev EQ MAE to `2.50 mm`. Locked as release winner.

---

## 2026-12-05 — Dev conformal calibration, exam audit, and v1.0 release

- **Dev conformal widening:** Fitted split-conformal widen-only multipliers strictly on the 21 dev earthquakes: `widen_mm = [2.650 E, 1.524 N, 2.027 U]` (LOO dev 68% coverage `[71.4%, 71.4%, 71.4%]`, up from raw `[28.6%, 52.4%, 47.6%]`). Saved final `gpsquake_weights.npz` (`15.1 KB`, `1,278` stored floats).
- **Initial exam pass (`N = 257`, before Kamchatka coordinate-join audit):** Scored `Macro-F1 = 0.831 [0.780, 0.878]`, `Brier = 0.2565`, `Noto MAE = 1.63 mm` (vs WLS `2.79 mm`), `Cascadia ETS recall = 0.786` (vs WLS `0.486`), `All-EQ MAE = 28.10 mm` (vs WLS `29.21 mm`, median `33.44 mm`). Post-exam inspection of the 7 Kamchatka stations showed that 5 of them (`ELIZ`, `KLU1`, `NIKL`, `SKCH`, `SKR1`) had raw NGL pre-vs-post steps `< 4 mm` against `327–1,450 mm` truth. Checking NGL coordinates proved a pure data-join bug in `split.py`: those 5 4-character codes were NGL stations in Vancouver Island (`49.87°N, -127.12°E`), Poland (`50.97°N, 18.22°E`), Belgium (`51.14°N, 4.15°E`), South Korea (`38.25°N, 128.56°E`), and Saskatchewan (`50.45°N, -104.60°E`) — `2,893–8,272 km` from Kamchatka — colliding with regional KAMNET codes.
- **Coordinate-verified exam (`N = 258`, ZERO weights or calibration changed):** Fixed `split.py` to match Kamchatka stations by geographic coordinates (`< 0.015°`), identical to Noto's coordinate join. Verified `noise_pool`, `dev`, `exam_noto`, `exam_ets`, and `exam_seas` were 100% bit-for-bit unchanged, and recovered 8 genuine Kamchatka/Kuril stations (`AYAN`, `KLCH`, `NOG1`, `OLAM`, `PPKK`, `SKUR`, `UKU1`, `YUSK`; `3.3–1,673 mm`). Re-ran the exact frozen `gpsquake_weights.npz` once (`training/logs/exam.json`):
  - **Macro-F1:** `0.845 [0.798, 0.889]` vs pre/post median `0.641`, Bevis & Brown WLS `0.568`, dumb zero `0.158` (**win**).
  - **Brier:** `0.2291` vs `0.5078`, `0.6937`, `0.6667` (**win**).
  - **All-EQ Horiz MAE / Med (`n = 108`):** `2.03 / 1.62 mm` vs WLS `3.18 / 2.74 mm`, median `8.72 / 4.42 mm` (**win**).
  - **All-EQ Up MAE / Med (`n = 103`):** `2.12 / 1.57 mm` vs WLS `2.83 / 2.25 mm`, median `4.90 / 2.86 mm` (**win**).
  - **Kamchatka M8.8 (`n = 8`):** recall `87.5%` (7/8), horiz MAE `7.07 mm` (med `3.28 mm`) vs WLS `8.07 mm` and median `41.72 mm`.
  - **Cascadia ETS recall (`n = 70`):** `78.6%` (55/70) vs WLS `48.6%`, median `30.0%` (**win**).
  - **Losses (kept untouched):** All-EQ recall `0.880` vs median `0.944` / WLS `0.935` (small `< 20 mm` quakes); Quiet seasonal FAR `0.125` vs dumb zero `0.000` (5.5× below WLS `0.688`); Quiet seasonal mean horiz MAE `352.95 mm` (median `0.20 mm`, p90 `1.32 mm`) due to one uncataloged sustained 2.15 km archive glitch at `GEOF` (`2013-03-08`) plus a `724 mm` glitch at `GITG`.
- **Browser instrument:** Exported float16 weights (`5.07 KB`) and 6 fixed-seed real exam stations (`64.7 KB`) to `site/public/instruments/gpsquake/`; pure TypeScript port (`site/src/instruments/gpsquake/net.ts`) matched Python to `3.48e-11` across all 18 parity cases (`23 ms/station`).

---

## 2026-12-05 — Forensic audit fix & pre-registered learner bake-off (`experiments/gpsquake-compare/`)

- **Forensic audit & doc correction:** Audited shipped `gpsquake_weights.npz` (`1,278` finite floats, PyTorch ↔ NumPy parity `1.01e-11` prob / `2.12e-8` disp, `0.0` row-order diff, `6/6` zero-signal collapse to `seasonal 0.00 mm`, zero station overlap across all 8 split groups, exact replay of all 8 rungs in `ratchet.yaml`). Caught one minor documentation typo: `web/export_instrument.py` exports `dtype="f32"` (`weights.bin` = `5.07 KB` float32), whereas `model.yaml`, `MODEL_CARD.md`, and `training/README.md` said `float16`; corrected those three files and regenerated `README.md` (locked weights untouched).
- **Controlled comparison against locked `gp_v1` (`docs/experiments/gpsquake-compare.md`, pre-registration SHA-256 `177d967ff493…`, one-shot exam on the same `N = 258` stations, 10,000 paired bootstraps):**
  - **GP inductive bias vs GP-free learners (0 real labels):** `gp_v1` (`Macro-F1 0.845`, `All-EQ MAE 2.03 mm`, `ETS recall 0.786`) crushed an end-to-end 3-seed dilated 1-D ResNet CNN (`cnn1d_raw`, `98,259` weights: `F1 0.644`, `MAE 29.50 mm`, `ETS 0.443` — despite `cnn1d_raw` peaking at `0.776` on real dev) and beat a GP-free 3-seed LightGBM on 38 classical/WLS features (`gbdt_classical`: `MAE 3.02 mm` loss, `ETS 0.614` loss, `F1 0.796` tie, `6.5×` faster at `23.7 ms/sta`).
  - **Readout swap on identical Physics-GP stats:** 3-seed Residual MLP (`gp_plus_mlp`) tied `gp_v1` (`F1 0.847`, `Brier 0.2258`, `MAE 2.02 mm`, EQ recall win `0.917`), whereas 3-seed LightGBM (`gp_plus_gbdt`, `0.0` parity vs pure-numpy `mlratchet.gbm`) topped simulated `val2` (`0.6847`) yet lost on both real dev (`0.674`) and real exam (`F1 0.810`, `ETS 0.657` loss) — confirming the value of ML Ratchet's real dev gate and smooth RKHS regularization. Pure 63-param Physics-GP (`gp_pure`) tied F1 (`0.830`) and won Quiet FAR (`0.050`).
  - **Real-data dial (`k = 71` dev labels):** Real-only shallow trees (`dial_real_only_classical`) tied F1 (`0.819`) via Cascadia ETS transfer (`0.771`) but lost on Brier (`0.2893`), EQ recall (`0.806`), and EQ MAE (`4.51 mm`); dev fine-tuning on top of `gp_v1` (`dial_sim_pretrain_dev_ft`) tied `gp_v1` across every metric (`F1 0.838`, `MAE 2.03 mm`).
  - **Mondrian conformal calibration (`n = 21` dev earthquakes):** Pre-registered `mondrian_scale` (dev LOO `69.8%`) tied `gp_v1` global widening on worst-stratum under-coverage (`15.6 pp`, Noto `94.0%`, Kamchatka `52.6%`); `mondrian_noise` worsened Kamchatka (`47.4%`). Twenty-one moderate dev earthquakes cannot calibrate an out-of-support `M_w 8.8` megathrust regime.
  - **Label-free cross-family disagreement & TreeSHAP:** Total-variation probability disagreement between `gp_v1` and `gbdt_classical` flagged `gp_v1` exam misclassifications at `AUROC = 0.818` (`3.21×` top-20% error enrichment, catching Cascadia ETS `MGRB`), and horizontal displacement disagreement ranked uncataloged quiet archive glitches `GEOF` and `GITG` #1 and #2 out of all 258 stations (`9.99×` quiet-stratum enrichment). Exact TreeSHAP (`max efficiency error 5.33e-15`) pinpointed `asinh_lbf_eq_minus_sse` as the main sim-to-real shift behind tree overfitting.


---

## 2026-12-06 — Import review (PR #37)

Reviewed before merging; no weight, split or exam number changed.

- **Checks reproduced:** `demo.py` matches `tests/golden/gpsquake.txt`; browser port parity `3.48e-11` (18 cases); the bake-off's `gp_v1` replay matches `training/logs/exam.json` to `7e-9` on 43 metrics. The stored paired bootstrap (`experiments/gpsquake-compare/results/exam_results.json`) puts every v1.0 win row's CI clear of zero against all three baselines, and confirms both recall/false-alarm losses.
- **Exam opened twice.** The card and `model.yaml` now say so and give the first-pass numbers (macro-F1 `0.831`, all-earthquake horizontal MAE `28.10 mm`).
- **Kamchatka join rule.** The card said the `0.015°` radius was Noto's rule; Noto uses `0.005°`. The Kamchatka catalog rounds coordinates to `0.01°`. Re-run here against today's NGL `DataHoldings.txt` and `steps.txt`: every radius from `0.0075°` to `0.015°` gives the same 11 matched stations (`0.005°` gives 6; `0.02°` adds MAG4 at `0.017°`), and 8 of the 11 are the committed exam stations. The radius was not tuned on exam results.
- **Counts corrected:** dev ETS has 3 episodes (Aug 2010, Aug 2011, Nov 2014; 18 stations), not 6; exam ETS has 7 episodes from Mar 2017 to Apr 2023 (27 stations), so "2017–2024" became "2017–2023"; pooled earthquake ENU coverage is over 319 components, not 318.
- **Bootstrap clusters.** The 70 exam ETS windows come from 27 stations (BCES has 7), and both `exam.py` and the bake-off resample windows as if independent, so CIs on slow-slip recall, macro-F1 and Brier are somewhat narrow. The v1.0 verdicts are far from the line; the closest bake-off verdicts are listed in the bake-off write-up's caveats.
- **Dev-fitted simulator priors (`p2`).** `dev_twin_test.py` set `p2`'s postseismic ratio range and slow-slip amplitude range from dev summaries. That is simulator calibration on dev, which `docs/method.md` section 5 allows; no dev or exam label is a training sample.
- **Noise pool near Kamchatka.** The noise-pool exclusion box does not cover the far-field Kamchatka exam stations (AYAN, NOG1, OLAM, UKU1, YUSK), but no noise-pool or quiet station lies within 2,500 km of the epicentre, so no backdrop carries the 2025 offset.
- **Usage snippet** in `model.yaml` used keys `predict_single()` does not return; it now uses `GPSQuake().predict()` and was run on an example station.

## 2026-12-06 — Two-reviewer forensic audit (`docs/audits/gpsquake-v1.0.md`)

- Two independent passes, both **minor hygiene**; no exam number changed and no model code or weights were touched.
- The earthquake class needs the epoch within about 5 days: at ±10 days J968's 84 mm Noto step is called slow slip at P = 1.00, and recall on 40 simulated quakes falls from 0.975 to 0.525. The exam used catalogue dates.
- `predict()` does not refuse absolute times, records with no pre- or post-event data, or a missing weights file. Two Cascadia sites (ALBH = AL2H/ALB4, BCNS ~ PGC5) appear in both dev and exam under different IDs, in 6 dev and 10 exam slow-slip windows, years apart.
- The 71.4 % leave-one-out dev coverage is 15/21 for any 21 scores, so it was not evidence; exam coverage is.
- Text fixed in the card and `model.yaml`: Mw drawn from 5.7–8.6 (not 5.5–9.0), τ_post 3–60 d, slow-slip τ 4.5–26 d, ramp grid {4, 7.5, 13, 22} d, noise window t ≤ −25 d, Okada error is relative, and the UTC gain is 3.02 → 2.52 mm like for like. The largest dev quake is 267 mm, not under 150 mm.
- Open for the owner: code guardrails, a wider step grid (retrain), and a slow-slip re-score without the shared sites (needs per-window output).

