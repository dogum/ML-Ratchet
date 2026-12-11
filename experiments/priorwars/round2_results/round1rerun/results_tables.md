| Model | Dev k | P | G-dev | G-sim | G-sim+dev | C1 (P vs G-dev) | C2 (P vs G-sim) | C3 (G-sim+dev vs G-dev) | k* |
|---|---|---|---|---|---|---|---|---|---|
| GridPulse | 8 | -18.965 | -20.131 | -19.911 | -20.210 | P tie | P tie | G-sim+dev tie | > 8 |
| BasinDetective | 52 | 0.452 | 0.370 | 0.444 | 0.445 | P win | P tie | G-sim+dev win | > 52 |
| BuildingDetective (RECS, annual) | 1848 | 26.830 | 32.071 | 26.354 | 31.922 | P loss | P win | G-sim+dev tie | 40 |
| BuildingDetective (BDG2, monthly) | 52 | -17.601 | -4.567 | -19.234 | -8.500 | P loss | P tie | G-sim+dev loss | 20 |
| PlantDetective | 60 | -1.843 | 3.971 | -4.914 | 1.960 | P loss | P win | G-sim+dev loss | 20 |
| EnergyNet | 1152 | -14.296 | -12.859 | -14.567 | -13.719 | P tie | P tie | G-sim+dev tie | 1152 |

| Model | Best arm (headline) | Best with 0 real labels | Best with k real labels | Items where each arm is best (P / G-dev / G-sim / G-sim+dev) |
|---|---|---|---|---|
| GridPulse | P | P | G-dev | 1 / 2 / 1 / 2 |
| BasinDetective | P | P | G-sim+dev | 4 / 0 / 1 / 2 |
| BuildingDetective (RECS, annual) | G-dev | P | G-dev | 0 / 3 / 0 / 0 |
| BuildingDetective (BDG2, monthly) | G-dev | P | G-dev | 1 / 2 / 0 / 0 |
| PlantDetective | G-dev | P | G-dev | 0 / 2 / 2 / 1 |
| EnergyNet | G-dev | P | G-dev | 2 / 3 / 0 / 1 |

### GridPulse

Exam: 824 rows, 412 bootstrap units. Dev: 8 rows. Headline: mean of MdAPE (%) over GB inertia at N=60 s, inertia at N=10 s and MW lost (medium-confidence labels, N=60) (negated).

| Arm | Real labels | inertia N=10 (mape) | inertia N=60 (mape) | MW lost medium N=60 (mape) | MW lost medium N=10 (mape) | MW lost low N=60 (mape) | MW lost low N=10 (mape) | Headline [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| **P** | 0 | 14.5 | 16.4 | 25.9 | 30.8 | 34.8 | 38.4 | -18.965 [-21.838, -17.373] |
| **G-dev** | 8 | 20.6 | 20.4 | 19.4 | 19.4 | 75.4 | 75.0 | -20.131 [-23.987, -17.426] |
| **G-sim** | 0 | 15.7 | 15.6 | 28.4 | 29.0 | 34.5 | 35.0 | -19.911 [-22.141, -18.281] |
| **G-sim+dev** | 8 | 17.5 | 17.3 | 25.8 | 26.2 | 28.5 | 29.8 | -20.210 [-22.321, -17.969] |
| constant 230 GW s / dev-median loss (dumb) | - | 20.4 | 20.4 | 26.8 | 26.8 | 97.8 | 97.8 | -22.536 [-26.331, -19.228] |
| k x demand / RoCoF with 230 GW s (classical) | - | 15.1 | 15.1 | 27.2 | 27.2 | 35.6 | 35.6 | -19.120 [-22.092, -17.167] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | -1.166 [-4.564, +2.390] | tie | 1 / 1 / 4 |
| C2: G-sim - P | -0.946 [-2.538, +1.367] | tie | 0 / 6 / 0 |
| C3: G-sim+dev - G-dev | -0.079 [-3.022, +3.407] | tie | 4 / 2 / 0 |
| C4: G-sim+dev - P | -1.245 [-2.791, +1.296] | tie | 0 / 5 / 1 |

| k (real dev labels) | 8 | P (0 labels) |
|---|---|---|
| G-dev headline (mean of 3 subsets) | -20.131 | -18.965 |

k\* (fewest labels for G-dev to reach P): **> 8**.

### BasinDetective

Exam: 619 rows, 619 bootstrap units. Dev: 52 rows. Headline: mean over the 6 change targets of Spearman rho and (2 AUC - 1) for regulated (= the model's dev composite).

| Arm | Real labels | d_logq (rho) | d_rr (rho) | d_bfi (rho) | d_logq5 (rho) | d_logq95 (rho) | d_hfd (rho) | reg (auc) | Headline [95 % CI] |
|---|---|---|---|---|---|---|---|---|---|
| **P** | 0 | 0.757 | 0.453 | 0.203 | 0.440 | 0.709 | 0.630 | 0.485 | 0.452 [0.408, 0.490] |
| **G-dev** | 52 | 0.692 | 0.435 | 0.152 | 0.425 | 0.518 | 0.376 | 0.496 | 0.370 [0.330, 0.415] |
| **G-sim** | 0 | 0.717 | 0.448 | 0.238 | 0.427 | 0.687 | 0.556 | 0.518 | 0.444 [0.403, 0.481] |
| **G-sim+dev** | 52 | 0.733 | 0.447 | 0.240 | 0.502 | 0.614 | 0.587 | 0.497 | 0.445 [0.403, 0.486] |
| GR4J model-implied (classical) | - | 0.793 | 0.499 | 0.232 | 0.421 | 0.722 | 0.565 | 0.433 | 0.443 [0.404, 0.478] |
| no change (dumb) | - | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 [0.000, 0.000] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | -0.082 [-0.122, -0.038] | loss | 0 / 4 / 3 |
| C2: G-sim - P | -0.008 [-0.032, +0.018] | tie | 0 / 5 / 2 |
| C3: G-sim+dev - G-dev | +0.075 [+0.038, +0.110] | win | 5 / 2 / 0 |
| C4: G-sim+dev - P | -0.006 [-0.037, +0.023] | tie | 1 / 3 / 3 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 52 | P (0 labels) |
|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | 0.108 +/- 0.074 | 0.184 +/- 0.071 | 0.269 +/- 0.020 | 0.339 +/- 0.010 | 0.370 | 0.452 |

k\* (fewest labels for G-dev to reach P): **> 52**.

### BuildingDetective (RECS, annual)

Exam: 7,401 rows, 7,401 bootstrap units. Dev: 1,848 rows. Headline: mean of floor-area MdAPE (%, negated) and heating-group accuracy (%); vintage MAE reported, not in the headline.

| Arm | Real labels | floor area (mape) | heating fuel vs electric (acc) | vintage (mae) | Headline [95 % CI] |
|---|---|---|---|---|---|
| **P** | 0 | 33.6 | 87.3 | 22.1 | 26.830 [26.235, 27.301] |
| **G-dev** | 1848 | 27.9 | 92.1 | 21.3 | 32.071 [31.614, 32.524] |
| **G-sim** | 0 | 35.4 | 88.1 | 22.5 | 26.354 [25.767, 26.951] |
| **G-sim+dev** | 1848 | 28.0 | 91.8 | 21.5 | 31.922 [31.453, 32.393] |
| **C-dev** | 1848 | 29.7 | 91.9 | 21.8 | 31.124 [30.646, 31.602] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | +5.242 [+4.822, +5.767] | win | 3 / 0 / 0 |
| C2: G-sim - P | -0.476 [-0.791, -0.081] | loss | 1 / 0 / 2 |
| C3: G-sim+dev - G-dev | -0.149 [-0.318, +0.003] | tie | 0 / 1 / 2 |
| C4: G-sim+dev - P | +5.093 [+4.651, +5.600] | win | 3 / 0 / 0 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 80 | 160 | 320 | 1848 | P (0 labels) |
|---|---|---|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | 18.918 +/- 5.450 | 19.888 +/- 4.582 | 26.388 +/- 1.571 | 28.227 +/- 0.833 | 28.917 +/- 0.422 | 30.035 +/- 0.109 | 31.196 +/- 0.158 | 32.071 | 26.830 |

k\* (fewest labels for G-dev to reach P): **40**.

### BuildingDetective (BDG2, monthly)

Exam: 1,428 rows, 1,428 bootstrap units. Dev: 52 rows. Headline: mean of floor-area MdAPE (%, negated) and primary-use accuracy (%); year built reported, not in the headline.

| Arm | Real labels | floor area (mape) | primary use (acc) | year built (mae) | Headline [95 % CI] |
|---|---|---|---|---|---|
| **P** | 0 | 49.6 | 14.4 | 25.3 | -17.601 [-19.592, -15.769] |
| **G-dev** | 52 | 39.2 | 30.1 | 26.4 | -4.567 [-6.114, -3.205] |
| **G-sim** | 0 | 49.3 | 10.9 | 26.3 | -19.234 [-20.802, -17.569] |
| **G-sim+dev** | 52 | 44.1 | 27.1 | 26.3 | -8.500 [-10.556, -6.702] |
| **C-dev** | 52 | 56.3 | 27.9 | 36.4 | -14.162 [-16.651, -11.976] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | +13.034 [+10.668, +15.193] | win | 2 / 0 / 1 |
| C2: G-sim - P | -1.632 [-3.308, +0.224] | tie | 0 / 1 / 2 |
| C3: G-sim+dev - G-dev | -3.933 [-5.834, -2.133] | loss | 0 / 1 / 2 |
| C4: G-sim+dev - P | +9.101 [+7.062, +11.095] | win | 2 / 0 / 1 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 52 | P (0 labels) |
|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | -32.985 +/- 15.088 | -22.118 +/- 9.872 | -3.672 +/- 2.764 | -9.082 +/- 2.398 | -4.567 | -17.601 |

k\* (fewest labels for G-dev to reach P): **20**.

### PlantDetective

Exam: 781 rows, 395 bootstrap units. Dev: 60 rows. Headline: mean over min stable load (median abs error, points of pmax), ramp-up p99, starts per year and full-load heat rate (median relative error, %; starts as |(p+1)/(t+1) - 1|, as the card) - all negated - and technology accuracy (%).

| Arm | Real labels | min stable load (mae_med) | ramp up p99 (mape) | starts per year (mape) | full-load heat rate (mape) | technology (acc) | Headline [95 % CI] |
|---|---|---|---|---|---|---|---|
| **P** | 0 | 6.9 | 20.8 | 28.9 | 21.3 | 68.6 | -1.843 [-2.991, -0.878] |
| **G-dev** | 60 | 4.2 | 16.1 | 26.5 | 9.7 | 76.3 | 3.971 [2.974, 5.035] |
| **G-sim** | 0 | 3.8 | 15.4 | 29.2 | 24.1 | 47.9 | -4.914 [-6.182, -3.604] |
| **G-sim+dev** | 60 | 4.3 | 15.6 | 26.1 | 13.5 | 69.3 | 1.960 [0.838, 3.029] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | +5.815 [+4.858, +7.116] | win | 4 / 1 / 0 |
| C2: G-sim - P | -3.071 [-4.011, -1.890] | loss | 2 / 1 / 2 |
| C3: G-sim+dev - G-dev | -2.012 [-3.023, -1.007] | loss | 0 / 3 / 2 |
| C4: G-sim+dev - P | +3.803 [+2.926, +4.920] | win | 4 / 1 / 0 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 60 | P (0 labels) |
|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | -16.553 +/- 8.379 | -5.376 +/- 2.749 | -1.356 +/- 1.049 | 4.012 +/- 0.155 | 3.971 | -1.843 |

k\* (fewest labels for G-dev to reach P): **20**.

### EnergyNet

Exam: 2,549 rows, 350 bootstrap units. Dev: 1,496 rows. Headline: mean of the per-trip MdAPE (%) over the ICE, HEV and PHEV exam groups (negated: higher is better); EV (2 Leafs) reported, not in the headline.

| Arm | Real labels | ICE (mape) | HEV (mape) | PHEV (mape) | EV (mape) | all trips (mape) | log ratio (rho) | Headline [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| **P** | 0 | 9.4 | 15.7 | 17.8 | 24.8 | 10.5 | 0.629 | -14.296 [-16.343, -11.839] |
| **G-dev** | 1152 | 10.2 | 12.2 | 16.2 | 17.1 | 11.0 | 0.633 | -12.859 [-15.511, -11.461] |
| **G-sim** | 0 | 9.8 | 14.1 | 19.8 | 18.7 | 11.1 | 0.638 | -14.567 [-17.233, -12.397] |
| **G-sim+dev** | 1152 | 10.1 | 12.8 | 18.3 | 17.4 | 11.1 | 0.654 | -13.719 [-16.086, -12.471] |
| label fuel economy (classical) | - | 12.4 | 17.5 | 47.4 | 14.0 | 14.6 | 0.480 | -25.801 [-28.646, -23.298] |
| VSP MOVES-like (classical) | - | 10.6 | 16.2 | 46.2 | 12.9 | 12.8 | 0.560 | -24.345 [-25.698, -22.166] |
| class median (dumb) | - | 23.9 | 18.2 | 45.6 | 16.5 | 22.8 | 0.168 | -29.238 [-32.034, -25.710] |
| physics estimate alone | - | 33.9 | 18.6 | 24.4 | 16.6 | 30.2 | 0.000 | -25.669 [-27.509, -23.188] |

| Contrast | Headline difference [95 % CI] | Verdict (for the first arm) | Items won / tied / lost |
|---|---|---|---|
| C1: G-dev - P | +1.437 [-0.477, +2.286] | tie | 2 / 4 / 0 |
| C2: G-sim - P | -0.271 [-2.086, +1.383] | tie | 0 / 6 / 0 |
| C3: G-sim+dev - G-dev | -0.860 [-2.004, +0.382] | tie | 1 / 5 / 0 |
| C4: G-sim+dev - P | +0.578 [-1.321, +1.475] | tie | 2 / 4 / 0 |

| k (real dev labels) | 5 | 10 | 20 | 40 | 80 | 160 | 320 | 1152 | P (0 labels) |
|---|---|---|---|---|---|---|---|---|---|
| G-dev headline (mean of 3 subsets) | -20.440 +/- 1.607 | -21.269 +/- 4.435 | -19.253 +/- 0.987 | -17.743 +/- 1.980 | -15.849 +/- 1.004 | -15.580 +/- 0.284 | -14.663 +/- 1.210 | -12.859 | -14.296 |

k\* (fewest labels for G-dev to reach P): **1152**.
