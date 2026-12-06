# GPSQuake v1.0 — Model Card

**Question.** From one daily 3-component (East, North, Up) GNSS position record over \([-365, +60]\) days around a candidate epoch, did the ground jump in an earthquake, creep in a slow-slip event, or just move with the seasons — and by how many millimetres?

**Method.** Exact multi-component physics-kernel Gaussian process (GP) paired with a 48-inducing-point ARD RBF Sparse GP classification head (`1,278` stored floats, `15.1 KB` on disk, pure NumPy/SciPy inference in `34.8 ms/station`). Trained strictly on 3-D Okada finite-fault and subduction slow-slip simulations laid into real unlabelled quiet global GNSS noise — zero real labelled examples ever entered training. First Gaussian-process model released in ML Ratchet.

> **Research only.** Not an earthquake early-warning or operational geodetic offset catalog. Single-station inference cannot distinguish a real crustal offset from an unlogged antenna swap or frame glitch without multi-station comparison.

---

## 1. Physics simulator and independent checks

The simulator (`training/simulator.py`) synthesizes daily 3-D surface displacement trajectories on \([-365, +60]\) days:

- **Earthquakes.** Full 3-D Okada (1985) rectangular elastic dislocation in a homogeneous half-space (strike-slip, dip-slip, vertical-fault limit, and point-source limit) with Wells & Coppersmith (1994) fault area scaling for \(M_w \sim U(5.7, 8.6)\) (so Kamchatka's \(M_w\) 8.8 lies outside the simulated range) crustal and subduction ruptures. Because daily GNSS positions average 24 h of satellite orbits, an earthquake occurring at fractional UTC time \(u \in [0, 1]\) on day 0 shifts that day's position by \((1 - u)\Delta\mathbf{x}\).
- **Postseismic relaxation.** Marone (1991) logarithmic afterslip \(A_{\text{post}}\ln(1 + t / \tau_{\text{post}})\) for \(t > 0\) with \(\tau_{\text{post}}\) log-uniform in \([3, 60]\) d.
- **Slow-slip transients (SSE / ETS).** Subduction megathrust Okada geometry modulated by a smooth \(\tfrac{1}{2}(1 + \tanh((t - t_0)/\tau_{\text{sse}}))\) ramp (\(\tau_{\text{sse}} \in [4.5, 26]\) d), plus recurrent historical ETS cycles on \(t \in [-340, -150]\) d (added in physics p2 after the dev twin test).
- **Noise and seasonal loading.** 1,210 real 426-day quiet windows from 170 globally distributed step-free Nevada Geodetic Laboratory (NGL) IGS20 stations outside all dev/exam tectonic regions (median missing-day fraction `2.1%`, p90 `19.0%`, day-to-day MAD `[0.86, 0.92, 3.21]` mm E/N/U), plus injected 1–5 d snow/multipath blunders.

Independent checks (`training/physics_check.py`, `work/checks/physics_check.json`):

| Check | Result |
|---|---|
| Okada (1985) Table 2 Case 2 (`dip = 70°`, strike + dip + tensile) | Max relative error `3.86e-4` |
| Vertical-fault limit (`dip -> 90°`) | Max error `2.22e-6` |
| Far-field point-source limit (`r = 50 L`) | Max rel error `2.20e-6` |
| 2-D infinite strike-slip Weertman analytical profile | Max rel error `3.58e-7` |
| Clawpack / GeoClaw Okada vertical cross-check | Max rel error `7.41e-6` |
| Power-law flicker / random-walk PSD slopes | `-0.9965` (target `-1.00`), `-1.9423` (target `-2.00`) |

---

## 2. Model architecture

For each component \(c \in \{E, N, U\}\), GPSQuake places an exact Gaussian process prior over the daily series on its observed irregular timestamps:

\[
k_c(t, t') = \sigma_{0,c}^2 + \sigma_{v,c}^2 \frac{t t'}{T_0^2}
+ k_{\text{QP},c}(t, t')
+ \sigma_{\text{fl1},c}^2 e^{-|t-t'|/\ell_{\text{fl1},c}}
+ \sigma_{\text{fl2},c}^2 e^{-|t-t'|/\ell_{\text{fl2},c}}
+ \sigma_{\text{rw},c}^2 k_{\text{Mat32}}(|t-t'|;\ell_{\text{rw},c})
+ \delta_{tt'}(\alpha_c^2 s_{t,c}^2 + \sigma_{\text{floor},c}^2),
\]

where \(k_{\text{QP},c}\) is a quasi-periodic annual + semi-annual seasonal kernel with slow inter-annual modulation \(\exp(-\tfrac{1}{2}((t-t')/\ell_{\text{qp},c})^2)\). Each component is centred on its median over \(t \le -15\) d; residuals at nodes \(t \le -25\) d set an empirical-Bayes noise scale \(\hat{s}_c\); and a 1–5 d blunder precision guard masks isolated gross spikes before factorization.

Using one \(O(M^3)\) Cholesky factorization per component, GPSQuake evaluates exact rank-2 / rank-3 Woodbury marginal likelihoods over:
- **Seasonal / noise only** (\(H_0\)),
- **Earthquake** (\(H_1\)): discrete scale mixture \(\tau_{\text{eq}} \in \{5.4, 22.2, 143.8, 526.6\}\) mm across day-0 UTC rupture timing (`[0, 1]` fractional shift analytically marginalized via closed-form 3×3 Woodbury cofactors) and scale-gated Marone postseismic log relaxation,
- **Slow slip** (\(H_2\)): scale × duration grid (\(\tau_{\text{sse}} \in \{4.3, 4.6, 10.3\}\) mm, ramp half-duration \(\tau_{\text{ramp}} \in \{4, 7.5, 13, 22\}\) d, onsets every 4 d from −18 to +18 d).

From the exact physics-GP posterior, 18 physical sufficient statistics (component log-Bayes factors, log-displacement magnitudes, SNR ratios, step-vs-ramp sharpness, and pre-event noise scales) feed a 48-inducing-point ARD RBF Sparse GP classification head (`r8_svgp_cls`) trained strictly on simulations (`train2`, `N = 2,700`). As proved by the `r7_svgp` vs `r8_svgp_cls` ablation, the Sparse GP refines only the 3-class probabilities; the 3-D displacement vector and component variances come directly from the exact linear-Gaussian physics-GP posterior.

- **Weights:** `1,278` stored floats in `gpsquake_weights.npz` (`15.1 KB`; `5.07 KB` float32 browser pack): `63` physics-kernel GP hyperparameters + `3` dev conformal widening factors + `1,065` active ARD RBF Sparse GP classification weights/stats + `147` zeroed unused displacement-head slots.
- **Exact parity:** PyTorch vs NumPy max diff `2.3e-9`; pure TypeScript browser port vs NumPy max rel diff `3.48e-11` across 18 perturbed real cases (`23 ms/station` in browser).

---

## 3. Data hygiene and frozen splits

- **Noise pool (`work/noise_pool.npz`):** 170 global step-free NGL stations (`1,210` windows for training) and 30 disjoint stations (`206` windows for frozen simulated validation `val2`). Zero stations in Alaska, Italy, Japan, Kamchatka, or Cascadia.
- **Dev set (`N = 71`, gate and error-bar calibration only):** 21 earthquakes (8 Simeonof 2020 \(M_w\) 7.8 + 13 Amatrice 2016 \(M_w\) 6.0), 25 Cascadia ETS windows (3 episodes, 2010–2014, PNSN tremor-dated), 25 quiet global seasonal stations.
- **Held-out exam (`N = 258`; opened twice with the same weights, see section 5):** 108 earthquakes (100 Noto Peninsula 2024 \(M_w\) 7.5 + 8 coordinate-verified Kamchatka 2025 \(M_w\) 8.8 stations spanning `3.3` to `1,673 mm`), 70 Cascadia ETS windows (2017–2023 episodes on disjoint stations), and 80 quiet step-free global stations.
- **Error-bar calibration:** Split-conformal widen-only multipliers `[2.65 E, 1.52 N, 2.03 U]` fitted strictly on the 21 dev earthquakes (raw dev coverage `[28.6%, 52.4%, 47.6%]`). The leave-one-out dev coverage of `71.4%` printed by `exam.py` is 15/21 by construction of the rank rule, for any 21 scores, so it is not evidence; the exam coverage below is.

---

## 4. Simulation-only ratchet summary

Every rung was selected on frozen simulated `val2` (`N = 750`, composite objective `0.45*macro_F1 + 0.15*Brier_skill + 0.40*scale_norm_3D_disp_skill`, margin `> +0.01`) subject to the real dev gate (`N = 71`: `macro_f1` drop `<= 0.02`, `eq_horiz_mae` rise `<= max(12%, +0.50 mm)`, `seas_far` rise `<= +0.04`). Full ladder in `ratchet.yaml`:

| Rung | Change | Frozen `val2` | Dev F1 | Dev SSE R | Dev FAR | Dev EQ MAE | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| `r1` | Textbook white + rigid sinusoid GP (`p1_synth`) | 0.5435 | 0.538 | 0.24 | 0.12 | 5.93 mm | kept |
| `r2` | + flicker/RW kernel, EB noise scaling, rank-2 postseismic | 0.6336 | 0.691 | 0.48 | 0.12 | 3.07 mm | kept |
| `r3` | + raw NGL real backdrops without blunder guard (2.7 km glitch) | 0.5940 | 0.595 | 0.32 | 0.16 | 3.37 mm | rejected |
| `r4_discrete` | `p2` + 1–5 d blunder guard + quasi-periodic (discrete step grid) | 0.6369 | 0.688 | 0.44 | 0.08 | 3.02 mm | rejected |
| `r5_utc_qp` | + exact continuous-UTC day-0 marginalization + quasi-periodic (`p2`) | 0.6445 | 0.691 | 0.48 | 0.12 | 2.52 mm | kept |
| `r6_utc_rigid` | Ablation: disable quasi-periodic modulation | 0.6431 | 0.691 | 0.48 | 0.12 | 2.51 mm | rejected |
| `r7_svgp` | + ARD RBF Sparse GP (`M_u=48`) class + displacement heads | 0.6738 | 0.748 | 0.64 | 0.12 | 3.13 mm | rejected (dev gate) |
| **`r8_svgp_cls`** | **Ablation: classification-only Sparse GP (`M_u=48`), exact GP disp** | **0.6750** | **0.736** | **0.64** | **0.16** | **2.50 mm** | **released** |

Two scientific findings drove the largest improvements:
1. **Continuous-UTC day-0 rupture marginalization (`r5_utc_qp`)** solved a real geodetic physics mismatch spotted in dev residuals: NGL daily solutions average 24 h UTC, so an afternoon earthquake puts half its step on day 0. Analytically marginalizing \(u \in [0, 1]\) cut dev earthquake horizontal MAE to `2.52 mm`, from `3.02 mm` for the same `p2` bank with a discrete step grid (`r4_discrete`; `3.07 mm` at the last kept rung `r2`).
2. **Exact physics-GP amplitudes beats learned displacement distortion (`r7_svgp` vs `r8_svgp_cls`)**: letting the Sparse GP rescale displacements hurt dev earthquake MAE (`2.52 -> 3.13 mm`, caught cleanly by the dev gate), while keeping the Sparse GP classification-only raised `val2` to `0.6750` (`+0.0305`) and kept dev earthquake MAE at `2.50 mm`.

---

## 5. Held-out real exam (`N = 258`, opened twice with the same frozen weights)

*Audit note:* On the first pass (`N = 257`), five of seven Kamchatka 2025 stations had raw NGL pre-vs-post steps `< 4 mm` despite `327–1,450 mm` catalog truth. Inspecting coordinates revealed a 4-character station-ID join bug in `split.py`: regional KAMNET codes `ELIZ`, `KLU1`, `NIKL`, `SKCH`, and `SKR1` collided with unrelated NGL stations in Canada, Poland, Belgium, and South Korea (`2,893–8,272 km` from Kamchatka). Matching Kamchatka by geographic coordinates (`< 0.015°`; Noto uses `0.005°`, but the Kamchatka catalog rounds coordinates to `0.01°`, and every radius from `0.0075°` to `0.015°` gives the same 11 matches, of which 8 pass the window checks) left `noise_pool`, `dev`, `exam_noto`, `exam_ets`, and `exam_seas` 100% bit-for-bit identical and recovered `8` genuine Kamchatka/Kuril stations (`AYAN`, `KLCH`, `NOG1`, `OLAM`, `PPKK`, `SKUR`, `UKU1`, `YUSK`; `3.3–1,673 mm`). Zero model weights or calibration values were changed; both runs are documented in `NOTEBOOK.md`. The first pass scored macro-F1 `0.831` and all-earthquake horizontal MAE `28.10 mm` (WLS `29.21 mm`); Noto and Cascadia rows were identical in both passes. The fix was prompted by exam results, so read the Kamchatka rows with that in mind.

### Headline results (`training/logs/exam.json`)

| Metric | GPSQuake v1.0 | Bevis & Brown WLS | Pre/Post Median | Dumb Zero | Verdict |
|---|---:|---:|---:|---:|---|
| 3-class Macro-F1 (`N=258`) | **0.845** `[0.798, 0.889]` | 0.568 | 0.641 | 0.158 | **Win** |
| 3-class Brier score (`N=258`, lower better) | **0.2291** | 0.6937 | 0.5078 | 0.6667 | **Win** |
| All-EQ 2-D Horiz MAE / Med (`n=108`) | **2.03 / 1.62 mm** | 3.18 / 2.74 mm | 8.72 / 4.42 mm | 94.57 / 14.87 mm | **Win** |
| All-EQ Vertical Up MAE / Med (`n=103`) | **2.12 / 1.57 mm** | 2.83 / 2.25 mm | 4.90 / 2.86 mm | 25.83 / 3.48 mm | **Win** |
| Noto M7.5 Horiz MAE / Med (`n=100`) | **1.63 / 1.50 mm** | 2.79 / 2.66 mm | 6.08 / 4.27 mm | 78.29 / 14.62 mm | **Win** |
| Cascadia ETS Slow-Slip Recall (`n=70`) | **0.786** (55/70) | 0.486 (34/70) | 0.300 (21/70) | 0.000 | **Win** |
| All-EQ Detection Recall (`n=108`) | 0.880 (95/108) | 0.935 (101/108) | **0.944** (102/108) | 0.000 | **Loss** |
| Quiet Seasonal FAR (`n=80`, lower better) | 0.125 (10/80) | 0.688 (55/80) | 0.312 (25/80) | **0.000** | **Loss** |
| Quiet Seasonal Horiz MAE / Med (`n=80`) | 352.95 / 0.20 mm | 2.05 / 1.76 mm | 1.17 / 0.00 mm | **0.00 / 0.00 mm** | **Loss** |

### Per-stratum diagnostics and error-bar coverage (nominal 68%)

- **Noto Peninsula 2024 \(M_w\) 7.5 (`n = 100`):** recall `88.0%`, horiz MAE `1.63 mm` (median `1.50 mm`, mag MAE `1.12 mm`), Up MAE `1.97 mm`; 68% ENU coverage `95.0%` (over-conservative because dev widening came from noisier Alaska/Italy stations).
- **Kamchatka 2025 \(M_w\) 8.8 (`n = 8`, `3.3` to `1,673 mm`):** recall `87.5%` (7/8; missed only far-field `UKU1` at `3.3 mm`), horiz MAE `7.07 mm` (median `3.28 mm`) vs WLS `8.07 mm` and median `41.72 mm`. 68% ENU coverage `52.6%` (`87.5%` E, `12.5%` N, `66.7%` U): huge rapid early megathrust afterslip biases the North component by several mm.
- **By offset size:** earthquakes \(\ge 20\text{ mm}\) (`n = 42`) reach `100.0%` recall and `2.56 mm` MAE (`1.67 mm` median); small earthquakes `< 20 mm` (`n = 66`) reach `80.3%` recall and `1.70 mm` MAE (`1.55 mm` median).
- **Cascadia 2017–2023 ETS (`n = 70`):** `55/70` slow slip (`78.6%`), `7` called earthquake, `8` seasonal; median predicted horizontal offset `4.29 mm` (matching real Cascadia ETS displacements).
- **Quiet seasonal (`n = 80`):** `70/80` seasonal (`12.5%` FAR: `2` EQ, `8` SSE); median false displacement `0.20 mm` (`p90 = 1.32 mm`, 8.8× below WLS median `1.76 mm`), `97.9%` 68% coverage. Mean MAE (`352.95 mm`) is dominated by one uncataloged sustained **2.15 km** coordinate glitch at NGL station `GEOF` (`2013-03-08`, not in NGL `steps.txt`) plus a `724 mm` sustained jump at `GITG`, both longer than the 1–5 d blunder guard.

---

## 6. Failure modes and next steps

1. **Single-station blind spot:** Unlogged equipment steps or sustained coordinate failures (`GEOF`, `GITG`) look identical to tectonic offsets at one receiver. A multi-station spatial GP or graph network enforcing coherent Okada displacement fields across neighbouring stations is the cleanest v2 direction.
2. **Regime-dependent error bars:** One global dev widening vector over-covers dense low-noise networks (GEONET Noto `95%`) while under-covering extreme \(M_w\) 8.8 early afterslip (Kamchatka North `12.5%`). Mondrian conformal calibration stratified by pre-event noise or displacement scale was tried in the bake-off (`docs/experiments/gpsquake-compare.md`, 6 Dec 2026) and did not help: it tied global widening on worst-stratum under-coverage (`15.6 pp`), because 21 dev earthquakes cannot calibrate an Mw 8.8 megathrust.
3. **Slow-slip regions outside Cascadia:** Testing against Japan (Nankai/Boso) and New Zealand (Hikurangi) slow-slip GNSS catalogs with independent slip-inversion truth would verify amplitude accuracy on slow slip.
4. **Epoch tolerance (audit, 6 Dec 2026):** The earthquake hypotheses sit within ±3 d of the supplied epoch, with a small prior on ±5, ±8 and ±12 d, while the slow-slip grid spans ±18 d. Moved 10 days, J968's 84 mm Noto step is called slow slip at P = 1.00; on 40 simulated quakes, recall falls from 0.975 at the true epoch to 0.900 at ±5 d and 0.525 at ±10 d. The exam used catalogue dates. Use catalogue origin times, not tremor or step-detector dates, until a wider step grid is trained.
5. **Input contract (audit, 6 Dec 2026):** `predict()` returns an answer for absolute MJD times, for a record with no pre-event days, and (from textbook `r1` parameters) when the weights file is missing. With no post-event data it answers seasonal with very wide bars. Empty or all-NaN input raises `IndexError`. Guardrails are a follow-up; no exam number depends on them. Two Cascadia sites also recur between dev and exam under different receiver IDs; see the [audit](../../docs/audits/gpsquake-v1.0.md).
