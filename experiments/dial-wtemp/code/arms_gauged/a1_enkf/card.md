# A1: data assimilation, an ensemble Kalman filter on StreamHeat (gauged track)

**Approach:** A1 (no dial stop: physics + observations, no learner). **Group:** gauged. **Real-train labels:** 0
(it uses each basin's own observed water temperature up to day t − lead, as the gauged protocol provides).
**Member:** k0 (headline). **Released rung:** r0 (+ widen-only bands fitted on dev).

## What it is
Weather forecasters do not run a model once and hope; they keep nudging it towards the latest observations
("data assimilation"). A1 does this for stream temperature. It runs an ensemble of 48 copies of the StreamHeat heat
budget, steps them forward one day at a time with the basin's weather and discharge, and every day it compares the
ensemble with the observed water temperature. A Kalman filter then pulls each copy's water temperature, and the
hidden quantities behind it, towards the observation by an amount set by how uncertain the ensemble and the sensor
are. From each day's corrected state it runs the ensemble 1, 3 and 7 days ahead. Because the physics carries the
weather forward, the forecast does not just copy the last value (persistence): a hot spell in the forcing heats the
forecast too.

## Physics (shared, unchanged)
- The ONE shared physics run: `arms_common/physics_shared.py` (agent Z; frozen, sha256 `1ab44b7a…`). StreamHeat spec
  from the batch only (`attrs`, `lat`/`lon`, the forcing's climate), the batch forcing (ERA5-Land), observed discharge
  where finite (WaterSim HBV + degree-day snow fills gaps), StreamHeat default thermal parameters. Same channel as P0,
  R1, R2, R3.
- `heatprep.py` unpacks that run into the heat kernel's inputs (discharge, inflow and groundwater temperatures,
  meteorology, kernel parameters, the warm-up state). Check: re-stepping them without assimilation reproduces
  physics_shared's `tw_phys` exactly (0.0 °C difference on 3 sims and 3 dev basins).
- Each ensemble member is StreamHeat's own numba heat kernel (`streamheat.core.heat_kernel`: shortwave with shade,
  longwave, evaporation and convection through the wind function, advected inflow, sediment layer, ice).

## The filter (`enkf_core.py`)
Augmented state of each member:

| # | state | how it evolves between days |
|---|---|---|
| 0 | channel water temperature Tw (end of day) | the heat kernel + additive noise sd SIG_T |
| 1 | sediment temperature | the heat kernel |
| 2 | inflow-temperature anomaly b_in (added to the flow-weighted inflow temperature T_in) | AR(1), time scale 60 d, sd 2 °C |
| 3-5 | SHADE (logit), exchange surface NET (log), wind function WIND_FN (log) | slow random walks (sd RW per day), clipped |
| 6 | groundwater-temperature offset b_gw (enters T_in through the groundwater share) | AR(1), 365 d (r2 candidate; off in r0) |
| 7 | slowly varying output bias b_out (obs = box day mean + b_out) | AR(1), TAU_BIAS (r1 candidate; off in r0) |

- Observation: the day's mean water temperature (+ b_out), error sd SIG_O = 0.3 °C. Days with obs ≤ 0.5 °C (ice,
  B's flag) and missing days are skipped.
- Update: serial ensemble square-root filter (Whitaker & Hamill 2002) of the whole augmented vector on the scalar
  observation; innovations clipped at 4 sd; relaxation to prior spread (RTPS, Whitaker & Hamill 2012) as the
  inflation. When NET moves, the volume and area states are rescaled with it.
- Forecast: from the analysis of day s, every member runs 7 days ahead (same physics, fixed noise draws). The row-r
  forecast at lead L comes from the analysis of day s = r − L, so it uses `tw_obs[: n_warm + t − lead + 1]` only
  (register.py's causality test checks it).
- Output: mean = ensemble mean; quantiles Gaussian with variance = ensemble variance + SIG_O², times a widen-only
  band factor per lead (1.00 / 1.28 / 1.44 at leads 1 / 3 / 7, fitted on dev); floored at 0 °C.
- Deterministic: all random draws come from fixed seeds and never depend on the observations.

## Settings and how they were chosen
`hyper.json` (released). r0 settings were pre-tuned on 40 simulated TRAINING basins (std bank, gauged sims, never the
val set or dev): 15 configurations in `work/a1/tune1.jsonl`, `tune2.jsonl` (ensemble size 32/48, SIG_T 0.2/0.3/0.5/1,
RTPS 0.5/0.7/0.9, random-walk sd 0/0.01/0.02/0.03, inflow-anomaly time scale 20/30/60/180 d, SIG_O 0.3/0.5, initial
parameter spread). Chosen: N 48, SIG_T 0.5, RTPS 0.9, RW 0.02 (best lead-3 sim RMSE and CRPS). A filter with no
parameter states (random walk 0) was much worse (lead-3 RMSE 1.40 vs 0.75 °C on those sims): letting the filter
re-estimate shade, exchange surface and wind function is what makes it work. Rung settings were pre-tuned the same
way (`work/a1/tune3.jsonl`): output bias SIG_BIAS 0.5/1/2 °C × TAU_BIAS 30/90 d (best 0.5 °C, 30 d), groundwater
offset SIG_GW 1/2 °C (best 2 °C).

## Ratchet (rule: keep a rung if the dev median RMSE at lead 3 falls by > 0.10 °C AND the sim val skill at lead 3 does not fall by more than 0.01; sim val = every 5th frozen val sim, 120 sims, gauged)
Dev = 10 dev basins, train years, median RMSE over basins (°C). Sim = gauged sim val, median NSE (120 frozen val
sims). Persistence on dev (harness reference): 0.728 / 1.497 / 2.027 °C at leads 1 / 3 / 7.

| rung | change | dev RMSE L1 / L3 / L7 | sim skill L1 / L3 / L7 | decision |
|---|---|---|---|---|
| r0 | base (above) | **0.715 / 1.122 / 1.336** | 0.9952 / 0.9881 / 0.9833 | **released** |
| r1 | + slowly varying output bias b_out (sd 0.5 °C, 30 d) | 0.706 / 1.081 / 1.311 | 0.9956 / 0.9888 / 0.9843 | rejected: L3 −0.041 °C, not > 0.10 |
| r2 | r0 + groundwater offset b_gw (sd 2 °C, 365 d) | 0.684 / 1.065 / 1.293 | 0.9962 / 0.9897 / 0.9854 | rejected: L3 −0.057 °C, not > 0.10 |

Both rungs moved every lead in the right direction, on dev and on sims, but by less than the pre-set bar (the 10-basin dev
gate resolves about 0.1 °C; ARMS_GUIDE section 6), so the simpler r0 is released. They are the obvious next
rungs if a larger gate becomes available.

**Released r0 on dev, in detail** (paired bootstrap over basins vs persistence, 95 % interval of the difference in
median RMSE):

| lead | RMSE | NSE | bias | CRPS | cov90 (unwidened → widened) | hot-day RMSE | heatwave RMSE | vs persistence |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.715 | 0.988 | −0.04 | 0.34 | 0.906 → 0.906 | 0.62 | 0.72 | tie (−0.01 [−0.30, +0.21]) |
| 3 | 1.122 | 0.970 | −0.08 | 0.55 | 0.814 → 0.90 | 0.87 | 1.08 | **win** (−0.37 [−0.98, −0.05]) |
| 7 | 1.336 | 0.957 | −0.11 | 0.66 | 0.777 → 0.90 | 1.06 | 1.14 | **win** (−0.69 [−1.47, −0.28]) |

Gauged sim val (120 sims, r0): median RMSE 0.49 / 0.78 / 0.93 °C, cov90 0.98 / 0.93 / 0.91 (unwidened).

**Widen-only bands** (`work/a1/widen.json`, dev only): one factor per lead, the smallest ≥ 1 at which the median
over the 10 dev basins of the 90 % coverage reaches 0.90: **1.00 / 1.28 / 1.44** at leads 1 / 3 / 7. On real basins
the ensemble is too confident beyond a day (the physics' errors are larger than the sims' errors); on sims it was
already well covered.

## Compute
No training. Pre-tuning of the filter settings on 40 std-bank training sims: 0.40 CPU-h (23 configurations).
Rung evaluation (3 dev gates at ~65 s, 3 sim vals at ~255 s on 120 sims, widen fit) and two aborted full-val runs:
about 0.65 CPU-h. Total ≈ 1.05 CPU-h, one thread. Prediction: one filter pass per batch serves all three leads;
~2 s CPU per 4-year sim batch, ~65 s for the 10 dev basins (~44,500 target days), plus a one-off in-memory numba
compile per process (StreamHeat/WaterSim/filter kernels, ~10–30 s). Peak RSS ~0.4 GB.

## Limits
- It needs an observed record: gauged track only. Gaps in the record (winter sensor removal) leave it running open
  loop until the next observation.
- The physics is lumped and uncalibrated; the filter re-estimates three thermal parameters and an inflow anomaly
  online, which is a fix-up, not a calibration. Equifinality (StreamHeat limit 8) means the parameter states are
  effective values, not measurements.
- Gaussian bands; under-dispersed on real data before the widen-only factor.
- Ice: no assimilation at ≤ 0.5 °C; the kernel holds water at 0 °C under ice.
- No reservoir thermal physics (regulated basins), as for every StreamHeat arm.
- Not numpy-only: it steps StreamHeat's numba kernels inside a numba filter loop.
