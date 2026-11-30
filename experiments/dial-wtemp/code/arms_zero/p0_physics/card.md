# P0: StreamHeat physics only (uncalibrated)

**Approach / dial stop:** P0, outside the dial: pure physics, zero real labels, no learner.

**What it is:** StreamHeat, the documented stream heat budget (shortwave with shade, longwave, evaporation and
convection by a wind function, bed conduction, ice, advected groundwater, soil, quick and snowmelt inflows; see
`streamheat/README.md`). It is coupled to WaterSim hydrology (HBV + degree-day snow + gamma unit hydrograph, with
parameters from WaterSim's attribute transfer functions) and run with **StreamHeat's default thermal parameters**.
Nothing is calibrated.

**Inputs (from the batch only):** `arms_common/physics_shared.py`:
- `spec_from_batch(batch)`: the basin spec from `attrs`, `lat`/`lon` and the forcing's climate;
- the batch's ERA5-Land forcing (SRAD is net shortwave);
- the batch's observed discharge where present (WaterSim's own discharge fills the gaps).

The run covers every batch row. Its first year is run once as the heat and hydrology warm-up. P0 uses the same
physics channel as R1, R2, R3 and A1 (`physics_channels`).

**Outputs:**
- **mean:** the simulated daily mean water temperature, floored at 0 °C.
- **Quantiles:** mean + the empirical quantiles of (Tw_obs − physics), pooled over 600 std-bank *training* sims
  (sims 0–599, not the frozen val set). The physics there is run exactly as on a real batch. Offsets (°C): q05 −4.09,
  q25 −1.54, q50 −0.04, q75 +1.24, q95 +4.15.
- **Widening:** the offsets are widened about q50 by one factor fitted on dev (widen-only: the smallest f ≥ 1 with
  pooled dev 5–95 % coverage ≥ 0.90). f = **1.02**; pooled dev cov90 was 0.895 at f = 1.

All values are in `p0_bands.json`.

**Members:** one, `k0` (k = 0). **Rungs:** none. P0 is uncalibrated by definition (ARMS_GUIDE section 6).

**Real data use:**
- No real-train labels.
- Dev (10 basins, train years) is used only for the gate and the widen factor.

**Numbers (dev gate and frozen sim val):**

| set | median RMSE °C | NSE | KGE | bias °C | cov90 | hot RMSE |
|---|---|---|---|---|---|---|
| dev (10 basins, train years) | **2.21** | 0.884 | 0.825 | +0.21 | 0.92 (per-basin median, f = 1) | 2.07 |
| frozen sim val (600 sims) | 2.24 | **0.904** (skill) | 0.819 | +0.18 | 0.94 | – |

- The Phase 2a P0 reference with the WaterData spec gave 2.20 °C on dev. `spec_from_batch` gives 2.209 vs 2.204
  with the WaterData spec over the same window.
- On dev, P0 ties a2s_pooled (−0.31 °C [−0.80, +1.06]) and loses to the own-basin rows (own logistic, own
  air2stream).

**Compute:** no training. Physics runs in about 0.03–0.1 s per batch on one thread; the band fit took 18 s of CPU.

**Limits:**
- These are the uncalibrated StreamHeat limits (`streamheat/README.md`):
  - winter runs too warm where groundwater dominates (eastern basins);
  - summer runs too cold at some western and southern basins;
  - snowy, high and spring-fed basins run too warm all year (Sagehen, dev RMSE 4.3 °C);
  - there are no reservoirs.
- The bands are constant offsets: they do not depend on season or basin.
- The spec misses fields that a real WaterData spec also lacks (soil depth, permeability). The elevation bands come
  from the elevation range only (uniform hypsometry).
