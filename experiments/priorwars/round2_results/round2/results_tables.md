| Model | Dev k | P | G-dev | G-sim | G-sim+dev | C1 (P vs G-dev) | C2 (P vs G-sim) | C3 (G-sim+dev vs G-dev) | k* |
|---|---|---|---|---|---|---|---|---|---|
| GridPulse | 8 | -18.965 | -20.303 | -20.208 | -18.964 | P tie | P tie | G-sim+dev tie | > 8 |
| BasinDetective | 52 | 0.452 | 0.365 | 0.466 | 0.484 | P win | P tie | G-sim+dev win | > 52 |
| BuildingDetective (RECS, annual) | 1848 | 26.830 | 32.024 | 26.065 | 31.929 | P loss | P win | G-sim+dev tie | 40 |
| BuildingDetective (BDG2, monthly) | 52 | -17.601 | -4.586 | -18.891 | -11.353 | P loss | P tie | G-sim+dev loss | 20 |
| PlantDetective | 60 | -1.843 | 4.440 | -4.739 | 2.754 | P loss | P win | G-sim+dev loss | 20 |
| EnergyNet | 1152 | -14.296 | -13.271 | -15.328 | -12.909 | P tie | P tie | G-sim+dev tie | 640 |

| Model | Best arm (headline) | Best with 0 real labels | Best with k real labels | Items where each arm is best (P / G-dev / G-sim / G-sim+dev) |
|---|---|---|---|---|
| GridPulse | G-sim+dev | P | G-sim+dev | 1 / 2 / 2 / 1 |
| BasinDetective | G-sim+dev | G-sim | G-sim+dev | 2 / 0 / 2 / 3 |
| BuildingDetective (RECS, annual) | G-dev | P | G-dev | 0 / 3 / 0 / 0 |
| BuildingDetective (BDG2, monthly) | G-dev | P | G-dev | 0 / 2 / 0 / 1 |
| PlantDetective | G-dev | P | G-dev | 0 / 2 / 2 / 1 |
| EnergyNet | G-sim+dev | P | G-sim+dev | 0 / 2 / 0 / 4 |

### GridPulse

Exam: 824 rows, 412 bootstrap units. Dev: 8 rows. Headline: mean of MdAPE (%) over GB inertia at N=60 s, inertia at N=10 s and MW lost (medium-confidence labels, N=60) (negated).

| Arm | Real labels | inertia N=10 (mape) | inertia N=60 (mape) | MW lost medium N=60 (mape) | MW lost medium N=10 (mape) | MW lost low N=60 (mape) | MW lost low N=10 (mape) | Headline [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| **P** | 0 | 14.5 | 16.4 | 25.9 | 30.8 | 34.8 | 38.4 | -18.965 [-21.838, -17.373] |
| **G-dev** | 8 | 20.6 | 21.0 | 19.3 | 19.5 | 74.8 | 74.7 | -20.303 [-24.044, -17.539] |
| **G-sim** | 0 | 15.4 | 15.5 | 29.7 | 29.0 | 32.6 | 32.4 | -20.208 [-22.407, -17.886] |
| **G-sim+dev** | 8 | 15.4 | 15.6 | 25.8 | 26.4 | 32.7 | 31.7 | -18.964 [-21.576, -17.005] |
| constant 230 GW s / dev-median loss (dumb) | - | 20.4 | 20.4 | 26.8 | 26.8 | 97.8 | 97.8 | -22.536 [-26.331, -19.228] |
| k x demand / RoCoF with 230 GW s (classical) | - | 15.1 | 15.1 | 27.2 | 27.2 | 35.6 | 35.6 | -19.120 [-22.092, -17.167] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | -1.338 [-4.657, +2.212] | tie | 1 / 1 / 4 |
| C2: G-sim - P | -1.243 [-2.477, +1.077] | tie | 0 / 6 / 0 |
| C3: G-sim+dev - G-dev | +1.339 [-1.898, +4.652] | tie | 4 / 2 / 0 |
| C4: G-sim+dev - P | +0.001 [-1.660, +2.056] | tie | 0 / 6 / 0 |

| k (real dev labels) | 8 | P (0 labels) |
|---|---|---|
| G-dev headline (mean of 3 subsets) | -20.303 | -18.965 |

k\* (fewest labels for G-dev to reach P): **> 8**.

### BasinDetective

Exam: 619 rows, 619 bootstrap units. Dev: 52 rows. Headline: mean over the 6 change targets of Spearman rho and (2 AUC - 1) for regulated (= the model's dev composite).

| Arm | Real labels | d_logq (rho) | d_rr (rho) | d_bfi (rho) | d_logq5 (rho) | d_logq95 (rho) | d_hfd (rho) | reg (auc) | Headline [95 % CI] |
|---|---|---|---|---|---|---|---|---|---|
| **P** | 0 | 0.757 | 0.453 | 0.203 | 0.440 | 0.709 | 0.630 | 0.485 | 0.452 [0.408, 0.490] |
| **G-dev** | 52 | 0.674 | 0.442 | 0.190 | 0.404 | 0.498 | 0.387 | 0.480 | 0.365 [0.324, 0.409] |
| **G-sim** | 0 | 0.750 | 0.432 | 0.306 | 0.433 | 0.730 | 0.608 | 0.502 | 0.466 [0.427, 0.502] |
| **G-sim+dev** | 52 | 0.756 | 0.451 | 0.296 | 0.469 | 0.729 | 0.642 | 0.521 | 0.484 [0.442, 0.520] |
| GR4J model-implied (classical) | - | 0.793 | 0.499 | 0.232 | 0.421 | 0.722 | 0.565 | 0.433 | 0.443 [0.404, 0.478] |
| no change (dumb) | - | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 [0.000, 0.000] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | -0.087 [-0.128, -0.044] | loss | 0 / 4 / 3 |
| C2: G-sim - P | +0.014 [-0.004, +0.035] | tie | 1 / 6 / 0 |
| C3: G-sim+dev - G-dev | +0.119 [+0.079, +0.159] | win | 4 / 3 / 0 |
| C4: G-sim+dev - P | +0.032 [+0.014, +0.052] | win | 1 / 6 / 0 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 52 | P (0 labels) |
|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | 0.105 +/- 0.073 | 0.192 +/- 0.079 | 0.269 +/- 0.024 | 0.347 +/- 0.014 | 0.365 | 0.452 |

k\* (fewest labels for G-dev to reach P): **> 52**.

### BuildingDetective (RECS, annual)

Exam: 7,401 rows, 7,401 bootstrap units. Dev: 1,848 rows. Headline: mean of floor-area MdAPE (%, negated) and heating-group accuracy (%); vintage MAE reported, not in the headline.

| Arm | Real labels | floor area (mape) | heating fuel vs electric (acc) | vintage (mae) | Headline [95 % CI] |
|---|---|---|---|---|---|
| **P** | 0 | 33.6 | 87.3 | 22.1 | 26.830 [26.235, 27.301] |
| **G-dev** | 1848 | 28.0 | 92.0 | 21.3 | 32.024 [31.529, 32.537] |
| **G-sim** | 0 | 33.0 | 85.1 | 22.0 | 26.065 [25.445, 26.651] |
| **G-sim+dev** | 1848 | 28.1 | 91.9 | 21.5 | 31.929 [31.423, 32.426] |
| **C-dev** | 1848 | 29.7 | 91.9 | 21.8 | 31.124 [30.646, 31.602] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | +5.194 [+4.759, +5.745] | win | 3 / 0 / 0 |
| C2: G-sim - P | -0.764 [-1.065, -0.414] | loss | 1 / 1 / 1 |
| C3: G-sim+dev - G-dev | -0.095 [-0.305, +0.081] | tie | 0 / 2 / 1 |
| C4: G-sim+dev - P | +5.099 [+4.647, +5.624] | win | 3 / 0 / 0 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 80 | 160 | 320 | 640 | 1280 | 1848 | P (0 labels) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | 19.014 +/- 5.077 | 20.141 +/- 4.694 | 26.693 +/- 1.170 | 28.048 +/- 0.784 | 28.934 +/- 0.554 | 30.257 +/- 0.193 | 31.273 +/- 0.226 | 31.565 +/- 0.412 | 32.016 +/- 0.036 | 32.024 | 26.830 |

k\* (fewest labels for G-dev to reach P): **40**.

### BuildingDetective (BDG2, monthly)

Exam: 1,428 rows, 1,428 bootstrap units. Dev: 52 rows. Headline: mean of floor-area MdAPE (%, negated) and primary-use accuracy (%); year built reported, not in the headline.

| Arm | Real labels | floor area (mape) | primary use (acc) | year built (mae) | Headline [95 % CI] |
|---|---|---|---|---|---|
| **P** | 0 | 49.6 | 14.4 | 25.3 | -17.601 [-19.592, -15.769] |
| **G-dev** | 52 | 39.4 | 30.2 | 26.4 | -4.586 [-5.935, -2.912] |
| **G-sim** | 0 | 48.3 | 10.5 | 25.4 | -18.891 [-20.386, -17.419] |
| **G-sim+dev** | 52 | 41.8 | 19.0 | 25.1 | -11.353 [-12.892, -9.878] |
| **C-dev** | 52 | 56.3 | 27.9 | 36.4 | -14.162 [-16.651, -11.976] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | +13.016 [+10.895, +15.257] | win | 2 / 0 / 1 |
| C2: G-sim - P | -1.290 [-2.970, +0.386] | tie | 0 / 2 / 1 |
| C3: G-sim+dev - G-dev | -6.768 [-8.619, -5.286] | loss | 1 / 0 / 2 |
| C4: G-sim+dev - P | +6.248 [+4.558, +7.987] | win | 2 / 1 / 0 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 52 | P (0 labels) |
|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | -38.012 +/- 21.979 | -21.811 +/- 11.024 | -3.278 +/- 2.191 | -7.885 +/- 2.721 | -4.586 | -17.601 |

k\* (fewest labels for G-dev to reach P): **20**.

### PlantDetective

Exam: 781 rows, 395 bootstrap units. Dev: 60 rows. Headline: mean over min stable load (median abs error, points of pmax), ramp-up p99, starts per year and full-load heat rate (median relative error, %; starts as |(p+1)/(t+1) - 1|, as the card) - all negated - and technology accuracy (%).

| Arm | Real labels | min stable load (mae_med) | ramp up p99 (mape) | starts per year (mape) | full-load heat rate (mape) | technology (acc) | Headline [95 % CI] |
|---|---|---|---|---|---|---|---|
| **P** | 0 | 6.9 | 20.8 | 28.9 | 21.3 | 68.6 | -1.843 [-2.991, -0.878] |
| **G-dev** | 60 | 4.2 | 15.7 | 26.9 | 10.4 | 79.4 | 4.440 [3.533, 5.353] |
| **G-sim** | 0 | 4.0 | 14.9 | 29.3 | 22.8 | 47.2 | -4.739 [-6.040, -3.571] |
| **G-sim+dev** | 60 | 4.5 | 15.3 | 25.0 | 13.3 | 71.8 | 2.754 [1.752, 3.663] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | +6.283 [+5.366, +7.541] | win | 4 / 1 / 0 |
| C2: G-sim - P | -2.895 [-3.878, -1.759] | loss | 2 / 2 / 1 |
| C3: G-sim+dev - G-dev | -1.686 [-2.593, -0.953] | loss | 1 / 2 / 2 |
| C4: G-sim+dev - P | +4.597 [+3.751, +5.517] | win | 4 / 1 / 0 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 60 | P (0 labels) |
|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | -16.947 +/- 9.359 | -4.707 +/- 3.562 | -1.042 +/- 1.609 | 4.312 +/- 0.087 | 4.440 | -1.843 |

k\* (fewest labels for G-dev to reach P): **20**.

### EnergyNet

Exam: 2,549 rows, 350 bootstrap units. Dev: 1,496 rows. Headline: mean of the per-trip MdAPE (%) over the ICE, HEV and PHEV exam groups (negated: higher is better); EV (2 Leafs) reported, not in the headline.

| Arm | Real labels | ICE (mape) | HEV (mape) | PHEV (mape) | EV (mape) | all trips (mape) | log ratio (rho) | Headline [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| **P** | 0 | 9.4 | 15.7 | 17.8 | 24.8 | 10.5 | 0.629 | -14.296 [-16.343, -11.839] |
| **G-dev** | 1152 | 10.0 | 12.0 | 17.8 | 18.1 | 10.8 | 0.638 | -13.271 [-15.401, -11.229] |
| **G-sim** | 0 | 9.3 | 14.1 | 22.5 | 18.4 | 10.7 | 0.662 | -15.328 [-17.573, -12.271] |
| **G-sim+dev** | 1152 | 8.8 | 11.8 | 18.1 | 18.4 | 9.9 | 0.706 | -12.909 [-15.100, -11.635] |
| label fuel economy (classical) | - | 12.4 | 17.5 | 47.4 | 14.0 | 14.6 | 0.480 | -25.801 [-28.646, -23.298] |
| VSP MOVES-like (classical) | - | 10.6 | 16.2 | 46.2 | 12.9 | 12.8 | 0.560 | -24.345 [-25.698, -22.166] |
| class median (dumb) | - | 23.9 | 18.2 | 45.6 | 16.5 | 22.8 | 0.168 | -29.238 [-32.034, -25.710] |
| physics estimate alone | - | 33.9 | 18.6 | 24.4 | 16.6 | 30.2 | 0.000 | -25.669 [-27.509, -23.188] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | +1.025 [-0.359, +2.630] | tie | 2 / 4 / 0 |
| C2: G-sim - P | -1.032 [-3.290, +1.270] | tie | 1 / 5 / 0 |
| C3: G-sim+dev - G-dev | +0.362 [-1.126, +1.114] | tie | 3 / 2 / 1 |
| C4: G-sim+dev - P | +1.387 [-0.428, +2.215] | tie | 4 / 2 / 0 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 80 | 160 | 320 | 640 | 1152 | 1280 | P (0 labels) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | -21.062 +/- 2.667 | -21.681 +/- 4.610 | -19.576 +/- 1.770 | -17.801 +/- 1.710 | -16.057 +/- 1.248 | -15.415 +/- 0.132 | -14.585 +/- 1.044 | -13.306 +/- 0.267 | -13.271 | -13.046 +/- 0.269 | -14.296 |

k\* (fewest labels for G-dev to reach P): **640**.
