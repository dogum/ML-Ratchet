# S2: domain randomisation (shared LSTM on the wide-prior simulator bank)

**Approach / dial stop:** S2, dial stops 0–2. The learner is trained on simulations only, with zero real labels. The
simulator's thermal parameters are drawn from deliberately wider ranges, so that the real streams fall inside the
training distribution.

**What it is:** this is the shared learner (`arms_common/learner.py`), unchanged: one LSTM layer of 64 units and a
6-output quantile head; 4,000 Adam steps × 32 windows; seed 0. It is trained on the **wide bank**:
- 6,000 StreamHeat + WaterSim sims (`arms_common/data/wide`);
- the same seeds, forcing windows, hydrology, discharge and static vectors as the std bank (byte-identical `X.npy`);
- every thermal-parameter range (shade, width/depth, NET, wind function, groundwater share, depth and offset, melt
  temperature, ...) stretched 2-fold about its centre.

Only the water temperatures differ from the std bank, so S2 vs S1 r0 isolates the prior width.

**Inputs (from the batch only):** the shared learner's 34 channels: 16 daily forcing/discharge channels plus the
18-value static vector. There are no physics extras at predict time.

**Outputs:** mean and q05/q25/q50/q75/q95 from the quantile head (°C, floored at 0). There is no extra widening:
the head's bands already cover 0.995 of dev days (per-basin median).

**Members:** one, `k0` (k = 0, seed 0).

**Real data use:** no real-train labels. Dev (10 basins, train years) is used only for the rung gate.

**Ratchet** (ARMS_GUIDE section 6; sim-only rule: keep if sim val skill rises by > 0.01 and dev does not rise by
> 0.10 °C, or dev falls by > 0.10 °C and skill does not fall by > 0.01):

| rung | change | sim val skill | dev median RMSE °C | dev hot RMSE | dev cov90 | decision |
|---|---|---|---|---|---|---|
| r0 | wide bank (thermal prior × 2) | 0.9291 | **1.389** | 1.74 | 1.00 | **released** |
| r1 | std 0.5 + wide 0.5 windows | 0.9322 (+0.003) | 1.540 (+0.151) | 1.67 | 0.98 | rejected: fails both clauses |
| r2 | (on r0) devpw bank: the dev-calibrated prior (`generator.dev_thermal_prior()`) × 2, in place of wide | 0.9273 (−0.002) | 1.413 (+0.023) | 1.74 | 0.99 | rejected: fails both clauses |

Paired bootstraps on dev are all ties: r1 vs r0 +0.15 [−0.11, +0.59]; r2 vs r0 +0.02 [−0.24, +0.16].

**Released numbers (r0):**

| set | median RMSE °C | NSE | bias °C | CRPS | cov90 | hot RMSE | heatwave RMSE |
|---|---|---|---|---|---|---|---|
| dev (10 basins) | **1.389** | 0.941 | +0.07 | 0.89 | 1.00 | 1.74 | 1.67 |
| frozen sim val (600 sims, std prior) | 1.92 | **0.929** | – | – | 0.99 | – | – |

On dev, compared with the references (paired bootstrap, median RMSE):
- vs a2s_pooled: −1.12 °C [−1.53, −0.04], a **win**;
- vs own logistic: −0.16 [−0.25, +0.22], a tie;
- vs own air2stream: +0.25 [+0.19, +0.64], a **loss**.

Compared with S1 r0 (std bank, same seed), dev is −0.105 °C, with a lower sim val skill (0.929 vs 0.935). The val set
is drawn from the std prior, so a wider prior is expected to cost a little there. The bands are wide (dev cov90
1.00, sim cov90 0.99).

**Compute:** training 0.130 CPU-h (r0) plus 0.131 (r1) and 0.135 (r2): 0.40 CPU-h in all. Building the devpw bank
for r2 took 2,518 s of wall time on the shared machine. Prediction takes about 0.7 s for the dev gate.

**Limits:**
- These are sims, not reality: the sims run warm (99th percentile of sim maxima 38 °C), there are no reservoirs,
  and the network is lumped.
- Wider priors buy dev robustness at the cost of wide bands. The 90 % band is over-covered.
- The dev gate is 10 basins. Seed noise on dev is about 0.06 °C (ARMS_GUIDE section 8), so the r0-vs-S1 difference of
  0.1 °C is at the edge of resolution.
