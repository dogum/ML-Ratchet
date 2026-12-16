# Water forcing: is the water models' exam gap the method or the weather data?

*ML Ratchet evaluation experiment, 11-13 Dec 2026. Pre-registration, runner, per-basin outputs and the full results
table: [`experiments/water-forcing/`](../../experiments/water-forcing/) (`PREREG.md`, `RESULTS.md`). Related:
[water platform](../water-platform.md), backlog item `water-forcing`.*

FlowCast and BasinDetective were trained on WaterSim only and examined on real CAMELS basins with ERA5-Land weather.
Both lose some exam rows to simple baselines. ERA5-Land is known to under-catch mountain and Pacific Northwest
precipitation (50 of 671 basins have a runoff ratio above 1). So we asked: if the weather input were better, would
the gap close? We re-ran every main-exam row (WY1990-99, 619 basins), model and baselines, with the CAMELS v1.2
basin-mean Daymet and NLDAS forcing in place of ERA5-Land. Weights, splits and verdicts did not change. The plan was
frozen (sha256 `872b8ae2…`) before any exam number existed, and each run was scored once.

## Verdict

**Better weather data helps FlowCast by about 0.1 NSE, but the baselines that use the same weather gain about twice
as much. The gap to them is the method, and it gets larger, not smaller. BasinDetective barely moves.**

- **FlowCast itself does better.** Main-exam median NSE goes from 0.341 (ERA5-Land) to 0.440 (Daymet) and 0.480
  (NLDAS). Every one of 619 basins was covered; the gain's 95 % interval is +0.075 to +0.121 for Daymet.
- **Against references that do not read the weather, the gap closes.** The NWM v3.0 reanalysis (0.550) and
  persistence do not change. At nowcast leads 3 and 7 days FlowCast catches NWM: 0.478 → 0.585 and 0.429 → 0.550
  (class "forcing" in all eight runs). On the main exam the gap to NWM halves (−0.205 → −0.110 with Daymet, −0.068
  with NLDAS; "partly forcing").
- **Against baselines that read the weather, the gap widens.** The 12-neighbour regionalisation (U-k12) goes from
  0.385 to 0.607 when GR4J is recalibrated on Daymet, so FlowCast falls from 0.044 behind to 0.167 behind. Calibrated
  GR4J goes from 0.473 to 0.669. With NLDAS the gap to U-k12 is 0.089. Under the pre-registered rule, F1, F3 and F7
  are "widened" with Daymet.
- **If the baselines keep their ERA5-Land parameters** (only re-simulated on the new weather), they gain about as much
  as FlowCast: U-k12 0.385 → 0.488, and the gap stays about where it was (−0.048; "inconclusive").
- **Mechanical headline** (the prereg's rule, Daymet with recalibrated baselines): FlowCast **mixed** (2 of 9 loss rows
  forcing: the two nowcast rows; 4 method or widened). The NLDAS replicate says **mostly method**. Four rows get a
  different class from the two products (F3, F4, F6, F7), so those are "product-dependent".
- **BasinDetective: mostly method** with both products. Its change-detection scores move by less than 0.01 on most
  rows. Its one clear loss, the change in runoff ratio against GR4J (B2), gets worse (ρ 0.439 → 0.312 with Daymet,
  0.093 with NLDAS), partly because the true runoff-ratio change itself depends on the precipitation used (confound 2
  below). B7 (change in mean flow against Budyko-Fu) is inconclusive.

In one line: ERA5-Land costs FlowCast about 0.1 NSE, and it costs GR4J-based baselines about 0.2. The weather data
was holding the baselines back more than the network.

## What was run

| Arm | Precipitation | Temperature | Radiation, humidity, PET | Role |
|---|---|---|---|---|
| E | ERA5-Land | ERA5-Land | ERA5-Land | reference; must reproduce the shipped numbers |
| D-PT | Daymet | Daymet | ERA5-Land | primary |
| N-PT | NLDAS | NLDAS | ERA5-Land | replicate |
| D-all | Daymet | Daymet | Daymet (PET by Caravan's FAO-56 formula) | secondary |
| D-lvl | Daymet scaled per basin to ERA5-Land's mean (calibration years) | Daymet | ERA5-Land | secondary |

Each forcing arm ran twice: with GR4J recalibrated per basin on the new weather (B-refit) and with arm E's GR4J
parameters re-simulated (B-frozen). That is 8 runs plus E, each through the shipped scoring code. 45 rows were
re-scored: 16 FlowCast, 29 BasinDetective. SnowSense reads SNOTEL station weather, not ERA5-Land, so it had nothing to
swap.

For each row and baseline, G = model minus baseline (higher is better). The class compares the gap under ERA5-Land
(G_E) with the gap under the new weather (G_X), with one paired bootstrap over basins (10,000 draws, the same for both):

- **forcing**: the gap closes (Δ > 0) and the row is no longer a loss;
- **partly forcing**: the gap closes but the row is still a loss;
- **method**: no change, and the interval rules out closing half the gap;
- **widened**: the gap grows (Δ < 0);
- **inconclusive**: anything else.

A row's class is the class of its "binding" baseline, the one that beat the model by the most under ERA5-Land.

## Results

The 11 rows that are losses under ERA5-Land. Model and binding baseline, ERA5-Land → new weather; G_X with its 95 %
interval; class. Recalibrated baselines (B-refit). All 8 runs are in `RESULTS.md`.

| Row | Binding baseline | Daymet (D-PT) | Class | NLDAS (N-PT) | Class |
|---|---|---|---|---|---|
| F1 ungauged NSE | U-k12 | 0.341 → 0.440 vs 0.385 → 0.607; G_X −0.167 [−0.194, −0.143] | widened | 0.480 vs 0.569; −0.089 [−0.120, −0.067] | widened |
| F2 vs references, NSE | NWM v3.0 | 0.345 → 0.441 vs 0.550; −0.110 [−0.140, −0.080] | partly forcing | 0.482; −0.068 [−0.098, −0.041] | partly forcing |
| F3 KGE | U-k12 | 0.367 → 0.450 vs 0.462 → 0.595 | widened | | method |
| F4 high-flow volume bias, \|FHV\| % | U-k12 | 39.1 → 31.9 vs 31.3 → 27.2 | partly forcing | | method |
| F5 annual daily peaks, error % | U-k12 | 52.2 → 46.6 vs 45.5 → 39.2 | method | | method |
| F6 flood peaks, error % | own-record median | 59.8 → 54.7 vs 42.2 | partly forcing | 59.8 → 59.1 | method |
| F7 CAMELS-531 NSE | U-dev | 0.357 → 0.452 vs 0.402 → 0.587 | widened | | inconclusive |
| F15 nowcast 3 d, NSE | NWM v3.0 | 0.478 → 0.585 vs 0.550; +0.034 [+0.004, +0.065] | forcing | 0.601; +0.050 | forcing |
| F16 nowcast 7 d, NSE | NWM v3.0 | 0.429 → 0.550 vs 0.550; −0.000 [−0.025, +0.026] | forcing | 0.565; +0.015 | forcing |
| B2 runoff-ratio change, ρ | GR4J, model-implied | 0.439 → 0.312 vs 0.499 → 0.531 | widened | 0.093 vs 0.322 | widened |
| B7 mean-flow change, error | Budyko-Fu | 0.092 → 0.089 vs 0.077 → 0.071 | inconclusive | 0.111 vs 0.104 | inconclusive |

Other findings:

- **Nowcast lead 1 day** (F14, a tie with NWM under ERA5-Land) becomes a win against NWM with Daymet (0.613 vs
  0.550). Its win against GR4J becomes a loss once GR4J is recalibrated (0.611 vs 0.669).
- **Strata.** The arid stratum gains most against NWM (gap −0.105 → −0.031, "forcing"); snowy and large basins do not
  gain at all (snowy 0.404 → 0.377, large 0.226 → 0.184).
- **The secondary arms agree.** D-all (Daymet radiation and PET too) gives nearly the same classes as D-PT; B7
  becomes "forcing". D-lvl scales Daymet precipitation per basin to ERA5-Land's long-term mean, so only the
  day-to-day pattern changes. It keeps most of the gain (FlowCast 0.451, U-k12 0.582). So most of the gain does not
  come from the amount of rain.
- **The 90 % band** covers 99.1 % of exam days at the median basin with Daymet. It already covered 97.3 % with
  ERA5-Land, more than the 90 % it claims.

## Caveats (stated in the plan before any number)

1. **The models were tuned to ERA5-Land.** FlowCast's water-yield rung multiplies ERA5-Land precipitation by a
   factor fitted on dev basins (0.53 to 1.71), and BasinDetective's bank carries ERA5-Land's bias and its decadal
   drift. With frozen weights, Daymet gets these corrections on top. So "method" and "widened" here include "the model
   was tuned to the old weather". Separating the two needs a retrain with priors fitted to the new weather: a new
   rung, not this check.
2. **The truth moves for BasinDetective.** Its runoff-ratio rows divide flow by precipitation, so the "true" change
   depends on which precipitation is used. B2's drop is partly this.
3. **Daymet's day.** In 22 of 52 dev basins Daymet's rain falls a day later than ERA5-Land's. NLDAS has no such shift
   and is the replicate.
4. **Gauge-based is not true.** A row that improves with Daymet is evidence about inputs, not proof that ERA5-Land is
   wrong.
5. **Recalibrating favours the baselines.** GR4J can absorb a forcing bias in its parameters; the frozen network
   cannot. B-frozen shows the size of this: with ERA5-Land parameters, the gap to U-k12 stays where it was.

About one class in twenty can be wrong by chance (11 primary rows, 95 % intervals, no correction).

## Departures from the plan

- **Stop rule 2** (arm E must reproduce the shipped numbers). The three named comparisons passed: FlowCast 337/337
  numbers, BasinDetective 535/535, `model.yaml` 115/115. Three stricter extra checks found differences of 1e-7 to
  4e-6: one CSV rounding and Budyko-Fu values at 2 of 619 basins. The runner's verdict was "fail". The owner ruled the
  rule met on 13 Dec 2026; `results/E_check.json` keeps the computed verdict next to the decision.
- GR4J calibration took about 15 s of CPU per basin, not the 3.6 s estimated, so the refit ran in 4 shards.
- The seasonal damping index (BasinDetective's regulation baseline) reads the calibration-period P and PET. The plan
  labelled it "does not use forcing"; `RESULTS.md` marks it I*.
- BasinDetective's strata use arm E's basin membership in every run, so a basin does not change stratum with the
  weather.
- The kNN-on-attributes level baselines (B13-B18) are reported as point values, without intervals.
- Flood-peak predictions on the main exam are made the way `rescore_recent.run()` makes its validation branch (the
  recent exam was not re-scored, owner decision 1).

## What changes

Nothing in the models. The ERA5-Land rows stay the exam rows in each `model.yaml`, and weights, verdicts and the
ratchet are unchanged. Whether supplementary rows ("evaluation-only, forcing: CAMELS Daymet") go into `model.yaml` is
the owner's call.

What it suggests for the next rungs:

- FlowCast's gap to regionalisation is the method. Better weather alone does not close it; the baselines profit more.
  A FlowCast retrained with priors fitted to Daymet (confound 1) is the obvious follow-up, and it would be a new rung.
- The ERA5-Land forcing does cap every water model by about 0.1 NSE. WaterSim 1.1's water-yield refit should be
  checked against this.
- BasinDetective's losses are not about the weather input.

## Reproduce

```bash
python experiments/water-forcing/run_arm.py run --tag E --shards 4
python experiments/water-forcing/run_arm.py check-e
python experiments/water-forcing/run_arm.py run --tag D-PT-refit --shards 4   # and the other seven
python experiments/water-forcing/analysis.py
```

About 1 h per refit run and 15 min per frozen run on 4 cores; the analysis takes about 7 min. Data: the CAMELS v1.2
forcing (290 MB of range reads from Zenodo record 15529996), the Caravan stream and NWIS, as in
`experiments/water-forcing/README.md`.
