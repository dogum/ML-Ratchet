# S1: sim-only learner (shared LSTM on StreamHeat sims, dev-calibrated thermal prior)

**Approach / dial stop:** S1, dial stops 0–2. This is the classic ML Ratchet recipe: the learner is trained on
simulations only, with zero real labels. The dev set may calibrate the *simulator* (AGENT_BRIEF recipe step 5); it
never supplies training targets.

**What it is:** this is the shared learner (`arms_common/learner.py`), unchanged: one LSTM layer of 64 units and a
6-output quantile head; 4,000 Adam steps × 32 windows; seed 0. The released rung r1 trains it on the **devp bank**
(`arms_zero/data/devp`):
- 6,000 StreamHeat + WaterSim sims with the same seeds as the std bank. The same real ERA5-Land free-forcing windows,
  hydrology, simulated discharge and static vectors are used: `X.npy` is a hard link to std's, and every chunk was
  checked byte for byte, with `tw_p0` identical too.
- The thermal parameters are drawn from `streamheat.generator.dev_thermal_prior()` instead of the default prior. That
  prior covers the 10–90 % range of the 10 per-basin dev calibrations (StreamHeat Phase 1). Compared with the
  default prior, it has:
  - melt-water temperature MELT_T 2.6–3.0 °C (default prior 0–1.5);
  - wind function 0.63–1.47 (0.35–1.4);
  - NET 1.2–2.4 (0.6–4.0);
  - groundwater offset −1.0 to +2.9 °C (0 to 2.5);
  - groundwater share 0.39–0.99 (0.5–1.0).
- Only the water-temperature targets (`Y.npy`) are new, at 131 MB.

**Inputs (from the batch only):** the shared learner's 34 channels: 16 daily forcing/discharge channels plus the
18-value static vector. There are no physics extras at predict time.

**Outputs:** mean and q05/q25/q50/q75/q95 from the quantile head (°C, floored at 0). There is no extra widening (see
Limits on coverage).

**Members:** one, `k0` (k = 0, seed 0).

**Real data use:**
- No real-train labels.
- Dev (10 basins, train years) is used for the rung gate, and indirectly through the dev-calibrated simulator prior
  (`dev_use`: gate, sim_calibration).

**Ratchet** (ARMS_GUIDE section 6; sim-only rule: keep if sim val skill rises by > 0.01 and dev does not rise by
> 0.10 °C, or dev falls by > 0.10 °C and skill does not fall by > 0.01):

| rung | change | sim val skill | dev median RMSE °C | dev bias | dev hot RMSE | dev cov90 | sim cov90 | decision |
|---|---|---|---|---|---|---|---|---|
| r0 | std bank (= `pretrained/s1_r0_seed0`, the Phase 2a sanity run) | 0.9353 | 1.494 | +0.19 | 1.61 | 0.97 | 0.94 | base |
| r1 | devp bank (dev-calibrated thermal prior) | 0.9327 (−0.003) | **1.379** (−0.116) | −0.33 | 1.82 | 0.90 | 0.84 | **released** (second clause) |
| r2 | (on r1) devp 0.5 + std 0.5 windows | 0.9367 (+0.004) | 1.396 (+0.018) | −0.10 | 1.61 | 0.96 | 0.91 | rejected: fails both clauses |

- r1 passes on the dev clause, but its paired bootstrap against r0 is a tie: −0.12 °C [−0.27, +0.05], with 6/10
  basins better.
- r1 trades a lower average error for a cold bias on hot days (hot bias −0.63 °C) and narrower bands.
- r2 would have repaired the bands, but it does not pass the rule, so it is not released.

**Released numbers (r1):**

| set | median RMSE °C | NSE | KGE | bias °C | CRPS | cov90 | hot RMSE (bias) | heatwave RMSE |
|---|---|---|---|---|---|---|---|---|
| dev (10 basins) | **1.379** | 0.961 | 0.918 | −0.33 | 0.68 | 0.90 | 1.82 (−0.63) | 1.82 |
| frozen sim val (600 sims, std prior) | 1.82 | **0.933** | – | −0.30 | 0.89 | 0.84 | – | – |

On dev, compared with the references (paired bootstrap, median RMSE):
- vs a2s_pooled: −1.14 °C [−1.55, −0.11], a **win**;
- vs own day-of-year climatology: −0.52 [−1.03, −0.02], a **win**;
- vs own logistic: −0.17 [−0.30, +0.11], a tie;
- vs own air2stream: +0.24 [+0.11, +0.48], a **loss**.

**Compute:**
- Training: r0 0.119 CPU-h (the Phase 2a run, reused), r1 0.136, r2 0.135; 0.39 CPU-h in all.
- The devp bank build took 1,931 s of wall time.
- Prediction takes about 0.7 s for the dev gate and about 9 s for the 600 val sims.

**Limits:**
- **Coverage:** the 90 % band covers 0.90 of dev days (per-basin median) but only 0.84 on the std-prior val sims.
  The bands were learned under the narrower dev-calibrated prior and are too narrow for streams outside it. A
  widen-only factor was not applied (the zero-label recipe here uses the head as is); expect under-coverage on the
  exam if exam basins differ from dev.
- **The dev clause is at the noise floor:** the gain (0.116 °C) is close to seed noise on dev (0.06 °C) and the
  bootstrap is a tie.
- **Sims are not reality:** the sims run warm, there are no reservoirs, and the network is lumped
  (`streamheat/README.md` Limits). The dev prior comes from only 10 basins: a prior fitted to them can over-fit dev.
