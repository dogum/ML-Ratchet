<!-- Generated from model.yaml and ratchet.yaml by `mlratchet readme --write`. Edit those, not this file. -->
# GPSQuake <sub>v1.0</sub>

> **A physics-kernel Gaussian process separates earthquakes, slow slip and seasonal GNSS.**

> [!WARNING]
> Research only. Not an earthquake early-warning or geodetic hazard service; operational offset catalogs require multi-station network analysis and verified antenna logs.

*From one daily GPS station's 3-D position record, did the ground jump in an earthquake, creep in a slow-slip event, or just move with the seasons — and by how many millimetres?*

From one daily 3-component (East, North, Up) GNSS position time series over [-365, +60] days around a candidate epoch, an exact multi-component physics-kernel Gaussian process (quasi-periodic annual/semi-annual seasonal loading, two-scale Matern-1/2 flicker + Matern-3/2 random-walk colored GNSS noise, empirical-Bayes pre-event noise scaling, and exact rank-2/rank-3 Woodbury continuous-UTC coseismic step + postseismic log relaxation and slow-slip tanh hypotheses) paired with a 48-inducing-point ARD RBF Sparse GP classification head returns class probabilities for seasonal/noise, earthquake, and slow slip plus the 3-D coseismic/tectonic displacement vector (mm) and 68% error bars. Trained strictly on 3-D Okada finite-fault and megathrust slow-slip simulations laid into real quiet global NGL GNSS noise (zero real labelled examples). Graded once across 258 held-out real NGL stations spanning the 2024 Mw 7.5 Noto Peninsula and 2025 Mw 8.8 Kamchatka earthquakes, 2017-2023 Cascadia ETS slow-slip episodes, and quiet global seasonal stations.

[Interactive lab](https://dogum.github.io/ML-Ratchet/models/gpsquake/lab/) · [Project page](https://dogum.github.io/ML-Ratchet/models/gpsquake/) · [Model card](MODEL_CARD.md) · [Lab notebook](NOTEBOOK.md) · [The method](https://github.com/dogum/ML-Ratchet/blob/main/docs/method.md)

| | |
|---|---|
| **Reads** | One daily 3-component GNSS position series (East, North, Up in mm) with formal daily uncertainties (mm) on irregular daily timestamps over [-365, +60] days around an epoch of interest (arbitrary gaps tolerated natively by the GP kernel). |
| **Returns** | Class probabilities [P(seasonal), P(earthquake), P(slow_slip)] and predicted class<br>3-D tectonic displacement vector (East, North, Up in mm) and horizontal displacement magnitude (mm)<br>Component-wise 68% Gaussian error bars (mm), widened on dev earthquakes only (x2.65 E, x1.52 N, x2.03 U)<br>Posterior seasonal + tectonic curves and 1-sigma background uncertainty envelopes for visualization |
| **Learned from** | Full 3-D Okada (1985) rectangular elastic dislocation in a homogeneous half-space (strike-slip, dip-slip, and vertical limits) driven by Wells & Coppersmith (1994) fault scaling for Mw 5.7-8.6 crustal and subduction earthquakes, continuous-UTC partial-day rupture averaging on day 0, Marone (1991) logarithmic postseismic afterslip, Cascadia/Nankai-style subduction slow-slip transients (tanh ramps of 7-45 d duration plus recurrent prior ETS cycles), and power-law flicker + random-walk GNSS noise with quasi-periodic seasonal hydrological loading. |
| **Noise** | 1,210 real 426-day [-365, +60] daily ENU windows from 170 globally distributed step-free NGL IGS20 stations (outside Alaska, Italy, Japan, Kamchatka, and Cascadia; median gap fraction 2.1%, p90 19.0%, day-to-day MAD [0.86, 0.92, 3.21] mm E/N/U). A disjoint pool of 206 windows from 30 stations supplies the frozen simulated validation bank val2. |
| **Network** | Physics-kernel Gaussian process + 48-inducing-point ARD RBF Sparse GP classification head (1,278 stored floats in gpsquake_weights.npz: 63 exact multi-component GP kernel hyperparameters + 3 dev conformal widening factors + 1,065 active ARD RBF Sparse GP classification weights/stats + 147 zeroed displacement-head slots; 15.1 KB on disk, 5.07 KB float32 browser pack). Exact rank-2/rank-3 Woodbury updates marginalize continuous-UTC day-0 rupture timing, postseismic log relaxation, and slow-slip ramp timescales in 34.8 ms/station in numpy. PyTorch training parity 2.3e-9; pure-TypeScript browser port parity 3.5e-11. |
| **Physics also enters** | inputs: Raw irregular daily ENU positions and formal sigmas enter an exact physics-kernel GP whose covariance encodes quasi-periodic annual/semi-annual loading, flicker/RW colored noise, continuous-UTC coseismic step + postseismic log relaxation, and slow-slip tanh hypotheses; 18 physics-GP sufficient statistics feed the Sparse GP classifier<br>output: The exact linear-Gaussian Physics-GP posterior mean provides the 3-D tectonic displacement vector and component variances directly; the Sparse GP head refines only the 3-class probabilities (leaving the physical Okada displacement amplitudes untouched) |
| **Real data's jobs** | backdrop, calibration, gate, error bars, exam (never training labels) |
| **Dev set** | 71 real NGL station-windows (zero station-ID overlap with the noise pool or exam; no shared event or year for earthquakes and slow slip. Two Cascadia sites recur under different IDs, ALBH with exam AL2H/ALB4 and BCNS with exam PGC5, in 6 dev and 10 exam slow-slip windows; quiet windows share calendar years. See docs/audits/gpsquake-v1.0.md): 21 earthquakes (8 Simeonof 2020 Mw 7.8 + 13 Amatrice 2016 Mw 6.0), 25 Cascadia ETS slow-slip windows (3 episodes: Aug 2010, Aug 2011, Nov 2014; 18 stations), and 25 quiet global seasonal stations (training/splits.json). |
| **Exam** | 258 real NGL station-windows from unseen earthquakes, unseen years, and disjoint stations: 108 earthquakes (100 Noto Peninsula 2024 Mw 7.5 + 8 coordinate-verified Kamchatka 2025 Mw 8.8 stations spanning 3.3 to 1,673 mm), 70 Cascadia ETS slow-slip windows (7 episodes, Mar 2017 to Apr 2023, from 27 stations disjoint from dev), and 80 quiet step-free global seasonal stations. |

## Run it

```bash
cd models/gpsquake
pip install numpy scipy
python models/gpsquake/demo.py        # about 1 s
```

or from anywhere in the repo: `mlratchet demo gpsquake`.

```python
import numpy as np
from gpsquake import GPSQuake                # gpsquake_weights.npz next to this file
m = GPSQuake()
# t_days: shape (M,) in [-365, +60], y_mm: (M, 3) E/N/U in mm, sig_mm: (M, 3) formal 1-sigma in mm
out = m.predict(t_days, y_mm, sig_mm)
print(out["label"], out["probs"], out["displacement_mm"], out["displacement_sigma_mm"])
```

## The exam

Opened twice with the same frozen weights (v1.0, 5 Dec 2026; training/logs/exam.json). The first pass (N = 257) exposed a 4-character station-ID join bug that had matched 5 of 7 Kamchatka stations to stations on other continents; Kamchatka was re-joined by coordinates (the rule already used for Noto) and the exam re-run on 258 held-out real NGL IGS20 daily GNSS windows. No weight, threshold or calibration value changed between passes; the first pass scored macro-F1 0.831 and all-earthquake horizontal MAE 28.10 mm (vs WLS 29.21 mm), and both passes are recorded in NOTEBOOK.md. Compared against a Bevis & Brown (2014) trajectory-model WLS baseline (BIC model selection), a 15-day pre/post median-difference step detector, and a zero-displacement dumb baseline. 6 wins, 3 losses. Every number here is on real data that never chose anything.

| Metric | GPSQuake | Baselines | |
|---|---|---|---|
| Overall 3-class Macro-F1 (N = 258 real stations)<br><sub>95% bootstrap CI [0.798, 0.889] vs median [0.584, 0.700] and WLS [0.503, 0.626]. +0.204 macro-F1 over best classical baseline with zero real training labels.</sub> | **0.845** | 15-day pre/post median step detector (classical): 0.641<br>Bevis & Brown (2014) trajectory WLS + BIC (classical): 0.568<br>Always seasonal / zero slip (dumb) (dumb baseline): 0.158 | ✅ wins |
| Overall 3-class Brier score (N = 258 real stations)<br><sub>2.2x lower probabilistic error than pre/post median and 3.0x lower than WLS + BIC.</sub> | **0.2291** | 15-day pre/post median step detector (classical): 0.5078<br>Always seasonal / zero slip (dumb) (dumb baseline): 0.6667<br>Bevis & Brown (2014) trajectory WLS + BIC (classical): 0.6937 | ✅ wins |
| All-earthquake 2-D horizontal vector MAE (n = 108: 100 Noto M7.5 + 8 Kamchatka M8.8)<br><sub>Median error 1.62 mm (vs WLS 2.74 mm, median 4.42 mm). On Noto (n=100): 1.63 mm MAE vs WLS 2.79 mm. On Kamchatka M8.8 (n=8, up to 1,673 mm): 7.07 mm MAE (3.28 mm med) vs WLS 8.07 mm and median 41.72 mm.</sub> | **2.03 mm** | Bevis & Brown (2014) trajectory WLS + BIC (classical): 3.18 mm<br>15-day pre/post median step detector (classical): 8.72 mm<br>Zero displacement (dumb) (dumb baseline): 94.57 mm | ✅ wins |
| All-earthquake vertical (Up) MAE (n = 103 finite vertical truths)<br><sub>Median vertical error 1.57 mm vs WLS 2.25 mm and pre/post median 2.86 mm.</sub> | **2.12 mm** | Bevis & Brown (2014) trajectory WLS + BIC (classical): 2.83 mm<br>15-day pre/post median step detector (classical): 4.9 mm<br>Zero displacement (dumb) (dumb baseline): 25.83 mm | ✅ wins |
| 2024 M7.5 Noto Peninsula horizontal vector MAE (n = 100 GEONET stations)<br><sub>42% lower MAE than Bevis & Brown WLS (median 1.50 mm vs 2.66 mm; magnitude MAE 1.12 mm vs 1.67 mm).</sub> | **1.63 mm** | Bevis & Brown (2014) trajectory WLS + BIC (classical): 2.79 mm<br>15-day pre/post median step detector (classical): 6.08 mm<br>Zero displacement (dumb) (dumb baseline): 78.29 mm | ✅ wins |
| 2017-2023 Cascadia ETS slow-slip recall (n = 70 held-out station-episodes)<br><sub>55/70 slow-slip episodes detected (7 called earthquake, 8 called seasonal); median estimated horizontal offset 4.29 mm, matching Cascadia ETS amplitudes.</sub> | **0.786** | Bevis & Brown (2014) trajectory WLS + BIC (classical): 0.486<br>15-day pre/post median step detector (classical): 0.3<br>Always seasonal / zero slip (dumb) (dumb baseline): 0 | ✅ wins |
| All-earthquake detection recall (n = 108)<br><sub>100.0% recall (42/42) for offsets >= 20 mm; 80.3% (53/66) for small 3-20 mm earthquakes where 13 noisy small-step stations read as slow slip or seasonal. Classical baselines gain 5-6 pp recall at the cost of 2.5-5.5x higher seasonal false alarms.</sub> | **0.88** | 15-day pre/post median step detector (classical): 0.944<br>Bevis & Brown (2014) trajectory WLS + BIC (classical): 0.935<br>Always seasonal / zero slip (dumb) (dumb baseline): 0 | ❌ loses |
| Quiet seasonal false-alarm rate (n = 80 global step-free stations)<br><sub>Loses only to always-seasonal dumb baseline (0.000); 5.5x fewer false alarms than Bevis & Brown WLS (10/80 vs 55/80: 2 called earthquake, 8 slow slip).</sub> | **0.125** | Always seasonal / zero slip (dumb) (dumb baseline): 0<br>15-day pre/post median step detector (classical): 0.312<br>Bevis & Brown (2014) trajectory WLS + BIC (classical): 0.688 | ❌ loses |
| Quiet seasonal horizontal false-displacement MAE (n = 80 stations)<br><sub>Median false displacement is 0.20 mm (p90 1.32 mm, 8.8x lower median than WLS 1.76 mm), but mean MAE is blown up by one uncataloged sustained 2.15 km archive glitch at station GEOF (2013-03-08, absent from NGL steps.txt) plus a 724 mm glitch at GITG.</sub> | **352.95 mm** | Zero displacement (dumb) (dumb baseline): 0 mm<br>15-day pre/post median step detector (classical): 1.17 mm<br>Bevis & Brown (2014) trajectory WLS + BIC (classical): 2.05 mm | ❌ loses |

Coverage of the 68% error bars on the exam: Earthquake ENU pooled (n = 319 finite components) **92.5%**, Earthquake horizontal magnitude (n = 108) **93.5%**, Noto M7.5 ENU pooled (n = 300) **95%**, Kamchatka M8.8 ENU pooled (n = 19 finite) **52.6%**, Quiet seasonal ENU pooled (n = 240) **97.9%**.

### Where it wins

- 3-class Macro-F1 0.845 [0.798, 0.889] across 258 real stations (+0.204 over pre/post median 0.641 and +0.277 over Bevis & Brown WLS 0.568), with 2.2-3.0x lower Brier score (0.229 vs 0.508 / 0.694)
- All-earthquake 3-D coseismic displacement: 2.03 mm horizontal MAE (median 1.62 mm) and 2.12 mm vertical MAE across 108 real stations spanning 3.3 mm to 1.67 m (36% lower horiz MAE than WLS 3.18 mm, 4.3x lower than pre/post median 8.72 mm)
- Zero-shot Cascadia 2017-2023 ETS slow-slip recall 78.6% (55/70) vs 48.6% for Bevis & Brown WLS and 30.0% for pre/post median, at 5.5x lower seasonal false alarms than WLS
- 100.0% recall (42/42) on earthquakes >= 20 mm and 7.07 mm MAE (3.28 mm median) on unseen 2025 Mw 8.8 Kamchatka megathrust offsets up to 1,673 mm
- Exact continuous-UTC day-0 rupture marginalization (rank-2/rank-3 Woodbury) (r5) cut dev earthquake MAE to 2.52 mm, from 3.02 mm with a discrete step grid on the same bank (r4) and 3.07 mm at the last kept rung (r2), and runs in 34.8 ms/station in pure numpy (23 ms in TypeScript, 3.5e-11 parity)

### Where it loses

- All-earthquake recall 0.880 (95/108) trails pre/post median (0.944) and Bevis & Brown WLS (0.935) because 13 small (<20 mm) earthquakes in noisy records are called slow slip or seasonal
- Quiet seasonal mean horizontal false-displacement MAE is 352.95 mm (despite 0.20 mm median and 1.32 mm p90) because two uncataloged sustained NGL archive glitches (GEOF 2.15 km, GITG 724 mm) bypass the 1-5 d blunder guard
- Quiet seasonal false-alarm rate 12.5% (10/80) beats both classical baselines (31.2%, 68.8%) but loses to the always-seasonal dumb baseline (0.0%)

## Limits

- Single-station reader only: cannot separate a real earthquake from an unlogged equipment/antenna offset or a sustained multi-week coordinate frame glitch (such as GEOF's 2.15 km jump in the quiet exam) without checking neighbouring stations
- Error-bar widening [2.65 E, 1.52 N, 2.03 U] fitted on 21 noisier dev earthquakes (Simeonof/Amatrice) over-covers quiet Japanese GEONET Noto stations (95% vs nominal 68%) while under-covering rapid megathrust North afterslip on Kamchatka M8.8 (12.5% N, 52.6% pooled on n=8)
- Fixed event-centered window [-365, +60] d assumes a candidate epoch t=0 is supplied; it does not yet scan an unsegmented multi-year archive end-to-end
- The epoch must be within about 5 days of the true onset. Moved 10 days, the 84 mm Noto step at J968 is called slow slip at P = 1.00; on 40 simulated quakes, recall falls from 0.975 at the true epoch to 0.900 at 5 days and 0.525 at 10 days. The exam used catalogue dates, so it does not test this (audit, 6 Dec 2026)
- predict() does not check its inputs: absolute MJD times, a record with no pre-event days, or a missing weights file (which falls back to textbook r1 parameters) all return an answer without a warning
- Slow-slip validation uses Cascadia ETS episodes only (tremor-dated, no independent slip-magnitude truth); Japan Nankai/Boso and New Zealand Hikurangi slow-slip regions remain untested
- Rapid first-day postseismic afterslip on M8+ megathrusts (Kamchatka 2025) biases single-day coseismic separation by ~3-7 mm when tau_post < 3 d

## The ratchet

**Objective:** Composite skill in [0, 1] on frozen simulated GNSS episodes: 0.45*macro_F1 + 0.15*Brier_skill + 0.40*scale_norm_3D_disp_skill  
**Rule:** Keep if frozen-set composite skill beats the incumbent by more than +0.01 AND on real dev (N=71) macro-F1 drops <= 0.02, earthquake horiz MAE rises <= max(12%, +0.50 mm), and seasonal FAR rises <= +0.04.

| Rung | Change | Frozen-set score | Decision | Why | Sim F1 | Sim Disp | Sim SSE R | Dev F1 | Dev SSE R | Dev FAR | Dev EQ MAE (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | Textbook rigid-sinusoid + white-noise GP (pure synthetic p1_synth) | 0.544 | ● kept | First rung. | 0.716 | 0.378 | 0.448 | 0.538 | 0.24 | 0.12 | 5.93 |
| r2 | Add two-scale Matérn-1/2 flicker + Matérn-3/2 RW colored kernel, pre-event EB noise scaling, and rank-2 Woodbury postseismic log relaxation (p1_synth) | 0.634 | ● kept | +0.090 on the frozen set; dev dev_macro_f1 0.6911 vs 0.5383 (+0.1528); dev eq_horiz_mae 3.07mm vs 5.93mm (limit 6.64mm); dev seas_far 0.12 vs 0.12 (limit 0.16). | 0.792 | 0.474 | 0.6 | 0.691 | 0.48 | 0.12 | 3.07 |
| r3 | Add quasi-periodic seasonal kernel and train on real quiet NGL backdrops (p1, train1) without blunder guard — raw 2.7 km NGL archive glitch explodes pre_lml | 0.594 | ○ rejected | -0.040 on val2, needs more than +0.01. | 0.77 | 0.418 | 0.584 | 0.595 | 0.32 | 0.16 | 3.37 |
| r4_discrete | Physics p2 (dev-twin real NGL backdrops + recurrent ETS + spikes) + 1-5d GNSS blunder precision guard + quasi-periodic seasonal + scale-gated postseismic (discrete half-day step grid) | 0.637 | ○ rejected | +0.003 on val2, needs more than +0.01. | 0.797 | 0.478 | 0.596 | 0.688 | 0.44 | 0.08 | 3.02 |
| r5_utc_qp | Add exact continuous-UTC day-of-quake marginalization (rank-2/rank-3 Woodbury for partial rupture on day k) + quasi-periodic seasonal kernel on p2 | 0.644 | ● kept | +0.011 on the frozen set; dev dev_macro_f1 0.6911 vs 0.6911 (+0); dev eq_horiz_mae 2.52mm vs 3.07mm (limit 3.57mm); dev seas_far 0.12 vs 0.12 (limit 0.16). | 0.81 | 0.48 | 0.632 | 0.691 | 0.48 | 0.12 | 2.52 |
| r6_utc_rigid | Ablation on p2: keep exact continuous-UTC marginalization, disable quasi-periodic modulation (rigid annual/semi-annual sinusoids only) | 0.643 | ○ rejected | -0.001 on val2, needs more than +0.01. | 0.807 | 0.481 | 0.624 | 0.691 | 0.48 | 0.12 | 2.51 |
| r7_svgp | Add ARD RBF inducing-point Sparse GP readout (M_u=48 over 18 Physics-GP sufficient statistics, class + displacement scale) on top of r5_utc_qp, trained strictly on train2 | 0.674 | ○ rejected | +0.029 on the frozen set; dev dev_macro_f1 0.7479 vs 0.6911 (+0.0568); dev eq_horiz_mae 3.13mm vs 2.52mm (limit 3.02mm); dev seas_far 0.12 vs 0.12 (limit 0.16). | 0.838 | 0.503 | 0.748 | 0.748 | 0.64 | 0.12 | 3.13 |
| r8_svgp_cls | Ablation on r5_utc_qp: classification-only ARD RBF Sparse GP readout (M_u=48, zero displacement distortion so exact Physics-GP linear-Gaussian Okada amplitudes remain untouched) | 0.675 | **◆ released** | +0.030 on the frozen set; dev dev_macro_f1 0.7357 vs 0.6911 (+0.0446); dev eq_horiz_mae 2.50mm vs 2.52mm (limit 3.02mm); dev seas_far 0.16 vs 0.12 (limit 0.16). | 0.846 | 0.496 | 0.756 | 0.736 | 0.64 | 0.16 | 2.5 |

<sub>Columns after *Why*: Frozen simulated set (val2, N=750) and real dev (N=71); real exam never used to choose.</sub>

Raw per-rung logs are in [`training/`](training/).

## Physics

Full 3-D Okada (1985) rectangular elastic dislocation in a homogeneous half-space (strike-slip, dip-slip, and vertical limits) driven by Wells & Coppersmith (1994) fault scaling for Mw 5.7-8.6 crustal and subduction earthquakes, continuous-UTC partial-day rupture averaging on day 0, Marone (1991) logarithmic postseismic afterslip, Cascadia/Nankai-style subduction slow-slip transients (tanh ramps of 7-45 d duration plus recurrent prior ETS cycles), and power-law flicker + random-walk GNSS noise with quasi-periodic seasonal hydrological loading.

**Simulator**

- Okada (1985) 3-D finite rectangular dislocation over strike, dip, rake, depth, and Wells & Coppersmith (1994) L x W scaling for Mw 5.7-8.6 earthquakes (uniform draw, so Kamchatka's Mw 8.8 lies outside it), with continuous uniform UTC rupture time averaging on day 0
- Marone (1991) logarithmic postseismic relaxation A_post * ln(1 + t / tau_post) scaled by coseismic displacement with station-specific decay times tau_post log-uniform in [3, 60] d
- Megathrust slow-slip transients (Okada thrust geometry modulated by 0.5*(1 + tanh((t - t0)/tau_sse)), tau in [4.5, 26] d) plus recurrent historical ETS cycles at t in [-340, -150] d (physics p2)
- 1,210 real quiet step-free NGL IGS20 global station windows (170 stations, zero geographic overlap with dev/exam) as empirical colored-noise + seasonal + gap backdrops, augmented with 1-5 d multipath/snow blunders

**Checked against independent references**

- Okada (1985) Table 2 Case 2 (dip 70 deg, strike/dip/tensile): max relative error vs published reference 3.86e-4 (work/checks/physics_check.json)
- Okada (1985) vertical-fault limit (dip 90 deg) vs continuous dip -> 90 deg limit: max err 2.22e-6; far-field point-source limit (r = 50 L): max rel err 2.20e-6
- 2-D infinite strike-slip Weertman analytical surface profile: max rel err 3.58e-7
- Independent cross-check against Clawpack/GeoClaw Okada vertical deformation reference: max rel err 7.41e-6
- Synthetic power-law GNSS noise PSD slopes: flicker -0.9965 (target -1.00), random walk -1.9423 (target -2.00)

## Help wanted

- Public unauthenticated EarthScope/UNAVCO GNSS offset catalog (.off): data.unavco.org returned HTTP 401 on 5 Dec 2026; not routed around
- Public daily GNSS slow-slip catalogs with independent inversion slip truth for Japan (Nankai/Boso) and New Zealand (Hikurangi/GeoNet) to test slow-slip amplitude accuracy outside Cascadia
- Multi-station regional NGL clusters around unlogged equipment swaps so a future GNN/spatial-GP v2 can separate coherent Okada crustal fields from single-station antenna glitches

## Next rungs

- Multi-station spatial GP / graph network over neighbouring stations so coherent Okada displacement fields reject single-station unlogged equipment steps and archive glitches (GEOF/GITG)
- Sustained-blunder detector (>5 d coordinate failure screen). Regime-aware Mondrian conformal error bars were tried in the GPSQuake bake-off (6 Dec 2026, docs/experiments/gpsquake-compare.md) and did not cut worst-stratum under-coverage: 21 dev earthquakes are too few, so this needs more dev earthquakes first
- Sliding-window streaming scanner over arbitrary multi-year daily GNSS records using the same exact Woodbury updates

## Files

| Path | What |
|---|---|
| `gpsquake.py` | Inference — numpy/scipy only |
| `gpsquake_weights.npz` | Weights |
| `demo.py`, `examples/` | Demo on real exam examples (fixed random draw, not picked by result) |
| `MODEL_CARD.md` | Full model card: every number, every caveat |
| `model.yaml`, `ratchet.yaml` | Structured card and ladder (this README, the CLI and the site are generated from them) |
| `training/` | Every script that built it, as run; paths via `training/_paths.py` |
| `NOTEBOOK.md` | Lab notebook: the build story, dead ends and sandbox gotchas, as recorded |

## Data and credits

| Source | Used for | Licence / terms |
|---|---|---|
| [Nevada Geodetic Laboratory (NGL) IGS20 daily GNSS time series (Blewitt, Hammond & Kreemer 2018)](https://geodesy.unr.edu/) | noise, dev, exam | Open academic data; cite Blewitt et al. 2018 (EOS 99, doi:10.1029/2018EO104623) |
| [2020 Mw 7.8 Simeonof earthquake coseismic GPS offsets (Xiao et al. 2021, Zenodo 6443632)](https://zenodo.org/records/6443632) | dev, truth | CC BY 4.0 |
| [2016 Mw 6.0 Amatrice earthquake combined INGV/RING GPS offsets v4R (Zenodo 7129160)](https://zenodo.org/records/7129160) | dev, truth | CC BY 4.0 |
| [2024 Mw 7.5 Noto Peninsula GEONET F5 coseismic offsets (Zenodo 15479300)](https://zenodo.org/records/15479300) | exam, truth | CC BY 4.0 |
| [2025 Mw 8.8 Kamchatka megathrust coseismic GNSS offsets (Vladimirova et al. 2025, Zenodo 20129865)](https://zenodo.org/records/20129865) | exam, truth | CC BY 4.0 |
| [PNSN Cascadia tectonic tremor catalog 2010-2025 via CRESCENT (Zenodo 24205435)](https://zenodo.org/records/24205435) | dev, exam, truth | CC BY 4.0 |

Please cite the data providers when you use this model. Data stays under its providers' terms; see [DATA_LICENSES.md](../../DATA_LICENSES.md).

---

Part of **[ML Ratchet](https://github.com/dogum/ML-Ratchet)** — physics-first models that are trained only on simulations, kept only when they ratchet up, and graded on real data they never saw.
