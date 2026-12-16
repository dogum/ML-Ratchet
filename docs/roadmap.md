# Roadmap

Where the collection goes next, beyond each model's own next rungs (in its `model.yaml` under `next`).

## Exams waiting on data (help wanted)

- ~~**ChirpNet O3 exam.**~~ Done 12 Nov 2026 once GWOSC was reachable: 7 of 7 in-range events found, every catalogue
  median inside the 90% posteriors; GW190521 (outside the training range) missed; one O3 background window above
  threshold. See `models/chirpnet/training/logs/o3_exam.json`.
- **CellSense, other chemistries.** Partly done 12 Nov 2026: a second, separate network for NMC811 (LG M50T), from
  Pozzato et al. 2022 (OSF, CC BY 4.0), reading slow C/20 discharges cut short. Health only: those cells lost 3-9% and
  never reached end of life. See `models/cellsense/MODEL_CARD.md` (v2). Still waiting: Sandia NCA / NMC / LFP cycling
  (Preger et al. 2020; BatteryArchive asks for an email) for fast-rate curves, other temperatures and lifetime, and
  Zhu et al. 2022 (Zenodo) for a second NMC/NCA cell.

## The collection as a tool

- **pip-installable models.** `pip install ml-ratchet[quakenet]`, with weights fetched from GitHub Releases on first
  use instead of shipping in the wheel.
- **A physics MCP server.** Each model becomes one tool that returns its readings *with* error bars and the card's
  limits, for example `chirpnet.scan`, `quakenet.read`, `beatnet.classify` (with its not-a-medical-device notice),
  `energynet.predict`, `demandcast.forecast`, `flowcast.forecast` or `firecast.forecast`, and each platform exposes
  its simulator (`gridsim.dispatch`, `gridsim.frequency_event`). `mlratchet.load()` already imports any model in
  isolation, which is most of the work.
- **One design language for the labs.** The interactive pages were each built with their own visual identity.
  The website now wraps them in one system, and every model runs live on its page; porting each original lab natively
  into the site (shared chart components) is the next step.
- ~~**A shared JS runtime** for in-browser networks.~~ Done 12 Nov 2026: `site/src/lib/nn` (numpy-equivalent layers in
  TypeScript) ran all 16 instruments of the time, and runs every one added since, each with parity tests against its
  Python module (`npm test` in `site/`). Every model has one since 6 Dec 2026.

## The method

- ~~**A reusable twin-test harness** in `mlratchet`~~, Done 24 Nov 2026: `mlratchet/twintest.py` (`twin_report`, `shap_twin_diff`, `shap_residual_gap`, `disagreement_detector`) with unit-grouped bootstrap CIs and cross-platform validation in [experiments/treetwin.md](experiments/treetwin.md).
- ~~**Per-stratum σ widening**~~ Done 24 Nov 2026: `mlratchet/calibrate.py` (`conformal_quantile`, `MondrianConformal` with widen-only empirical-Bayes shrinkage toward the global quantile, `stratum_coverage`). In [experiments/treetwin.md](experiments/treetwin.md), shrunk Mondrian conformal cut worst-stratum exam under-coverage on all three tested neural incumbents (BuildingDetective RECS `15.3 -> 5.7 pp`, AirfoilNet `21.6 -> 4.7 pp`, EnergyNet `31.1 -> 27.0 pp`).
- ~~**Saliency on real vs twin** inputs~~, Done 24 Nov 2026 for tabular models via exact path-dependent TreeSHAP in pure numpy (`mlratchet/gbm.py`, `mlratchet/twintest.py`) and TypeScript (`site/src/lib/nn/trees.ts`), replacing the placeholder chart on the Model families page with measured EnergyNet VED dev vs RoadSim attributions ([experiments/treetwin.md](experiments/treetwin.md)). Signal/image CNN saliency remains open.
- ~~**Gate each dev year separately.**~~ A rule since 12 Dec 2026 (docs/method.md), with two more: like-with-like seeds and
  each headline output on its own. BatteryPilot v1.3 had passed a dev gate pooled over 2019 and 2021, carried by
  Winter Storm Uri alone, and lost ground on the exam (15 Nov 2026).
- ~~**Calibration that can narrow.**~~ Allowed since 12 Dec 2026: `calibrate.scale_factor` and `calibrate.isotonic_map`,
  fitted on dev only and logged as a rung.
- **Commit every split as a file.** The 15 Nov 2026 pass could not rebuild TransitNet's v1.0 split or QuakeNet's dev
  events from today's catalogues (one v1.0 TransitNet exam planet now lands in dev), and SwellCast's dev storms had to
  be recovered from a results file. SwellCast's are now committed (`models/swellcast/training/dev_storms_v1.json`,
  15 Nov 2026). QuakeNet's are now committed too (`models/quakenet/training/split_v1.json`, 12 Dec 2026): replaying
  the release's own seeded draws on today's USGS catalogue recovers all 40 dev and 1,734 exam events, and the lab page
  pins 3,066 of the 3,105 exam records to one station (39 to a station and its co-located test station). TransitNet's
  v1.0 split cannot be recovered (no exam ids were stored); since 12 Dec 2026 its `split.py` writes the split by reading
  name on the next rebuild, to be committed as `training/split_v2.json` and read on every later run.
- ~~**Unique case keys in every scorer.**~~ Done 11 Dec 2026: `mlratchet.metrics.unique_keys` refuses a set whose case
  ids repeat, and `metrics.paired` lines up model and baseline results by key and refuses mismatched sets. The exam
  template and the agent brief use them. HybridPilot's exam held two trips under one id and graded them against each
  other's baselines (found and corrected 15 Nov 2026); its scorer has its own guard. Released scorers were not
  changed; each adopts the check at its next rung.

## The vehicle platform

RoadSim physics v2 (13 Nov 2026) took in the models' dev-calibrated wrappers, `mlratchet data vehicle` rebuilds
RoadData from the raw downloads, Argonne D3 and the full ZTBus set are in, and the three models were rebuilt on v2 on
14 Nov 2026; see [vehicle-platform.md](vehicle-platform.md). Status as of 14 Nov 2026:
[shared/vehicle/V2_PLAN.md](../shared/vehicle/V2_PLAN.md) (decisions log) and
[shared/vehicle/roadsim/LIMITS.md](../shared/vehicle/roadsim/LIMITS.md). What is open:

1. **Real heavy-duty traces.** NREL Fleet DNA (truck and bus traces with fuel) is still blocked from scripts; heavy
   duty needs at least two truck and three bus types graded on real traces.
2. **The hybrid gaps after v3.1.** TMED P2s 8-10 % too thirsty, converter P2s +15 to +28 % too frugal in the city,
   older Toyota/Lexus hybrids +14 to +44 % on the FTP, plug-ins on VED roads 20-23 % low, hybrid A/C. No clean judge
   is left for a further hybrid pass: the next one needs new data first. RoadSim also never runs a mild or P2 engine to
   charge at a stop, which drains packs on long stops; HybridPilot's mild charge holding (79 % of exam trips) cannot be
   worked on until that is modelled and its frozen set has a mild stratum.
3. **Heavy-duty traces into the models:** EnergyNet's trucks and Mersin buses still run on cycles and synthetic speed
   profiles.

## The grid platform

GridSim, GridData and four models (GridPulse, BatteryPilot, PlantDetective, DemandCast) came in on 14 Nov 2026; see
[grid-platform.md](grid-platform.md). The first follow-up round (merged 15 Nov 2026) fixed the outage-rate exam leak
as GridSim physics 1.1, rebuilt BatteryPilot as v1.1, re-scored PlantDetective, corrected the GB 3 Dec 2019 dev label
(1,788 to 854.7 MW), upstreamed four fixes behind flags and fetched the Open-Meteo forecast-weather archive. The second
round (15 Nov 2026) added GridSim physics 1.2, opt-in real-time scarcity the day-ahead market cannot see, and
BatteryPilot v1.3 on it, which came out worse than v1.1 on the exam. After the model audits (27 Nov 2026), DemandCast
v1.2 repaired inputs the simulator never varied (solar 16.1 % to 10.6 %, demand slightly worse) and BatteryPilot
v1.3.1 plans wear from temperatures known at issue. Status and the full list:
[shared/grid/HANDOFF.md](../shared/grid/HANDOFF.md). What is open, in order:

1. **Six GB exam events** carry the same interconnector-ramp pattern as the corrected dev label. They are listed in
   `shared/grid/data/DATA.md` section 5; changing exam labels needs a documented decision, not a quiet fix.
2. **The new-physics upstream items:** Dynamic Containment two-segment droop, year-aware priors, ORDC scarcity
   pricing in core (in dispatch since physics 1.5, opt-in), the cold-outage curve, gas-turbine ambient derate, a day-ahead price generator, a self-commitment
   layer and DemandCast's building-stock demand model.
3. **GridSim v2:** coal/gas commitment is closed on dev as opt-in physics 1.4 (11 Dec 2026; annual coal −2.1 % and
   +1.5 % on 2019 and 2021, against +7 % and +18 % for 1.1 calibrated; late-2021 months still +10 to +31 %).
   Scarcity pricing in the dispatch is half closed as opt-in physics 1.5 (12 Dec 2026): ERCOT's ORDC adder after the
   dispatch gives 39 hours above $1,000 against 35 real in 2019 (1.4: 0), but 2 against 3 in 2021 without Uri, and
   Uri itself is still missed (21 of 160 hours). Still open: forced-outage price events, ERCOT's ORDC rules after 2021,
   low-net-load inertia and era-aware frequency response; one more region dispatched and calibrated like ERCOT. Then every grid model's frozen set rebuilt and every rung re-scored, each with a published
   win/loss table. GB inertia is done in GridSim as opt-in physics 1.3 (11 Dec 2026): each GB state is rescaled to a
   NESO law fitted on dev 2019 and 2021, 1.003 of NESO on dev against 0.698 before. LawFinder's inertia ladder was re-taken on it
   (16 Dec 2026, v1.2): 5.0 % MdAPE on 410 GB exam events against 33.0 % before and 15.1 % for 7 s × demand, nearly
   all of it GridSim 1.3's dev-year regression (5.4 % used directly).
4. **Data:** sub-second frequency (no open GB or ERCOT PMU archive; Fingrid's 10 Hz Nordic and Ireland's 0.1 s are
   open but other grids), CAISO prices before 2023-08, the 17 missing ERCOT monthly reports, CAMPD for more states
   than Texas.
5. **DispatchNet,** a learned dispatcher graded on EIA-930 generation by fuel, real prices and speed. Its blocker, the
   coal/gas gap, is closed on dev by physics 1.4; its teacher should run on 1.4, or 1.5 if it is graded on prices.
6. **A control-room page:** one ERCOT day with the demand forecast, the dispatch, a trip and a battery's response
   together.

## The building platform

BuildingSim, BuildingData and four models (LoadCast, BuildingDetective, FaultFinder, ThermoPilot) came in on
17 Nov 2026; see [building-platform.md](building-platform.md). A second round the same day (its section there)
re-scored every model against fair dev-tuned baselines with intervals, upstreamed the models' wrappers into
BuildingSim 1.0.1 behind flags, tried four opt-in physics versions (1.1-1.4), released FaultFinder v1.1 and
ThermoPilot v1.1, and froze and scored three fresh real exams (Nehasil, HEAPO, I-BLEND). After the model audits
(27 Nov 2026), LoadCast v1.0.1 and a causal re-score of ThermoPilot changed no verdict. What is open, in order:

1. **Owner decisions:** FaultFinder stays at v1.1 (decided 12 Dec 2026; the fresh exam found it no better than
   v1.0, with more false alarms, and reverting would let the exam choose). LoadCast's gate compares like with like and BuildingDetective gates each headline output (both rules since
   12 Dec 2026, docs/method.md); each is logged at the model's next rung.
2. **Physics that still fails on dev:** steam and hot-water district plants that transfer between campuses; electric
   HVAC assignment (twins with electric heating stay too weather-sensitive); the heat-pump signature (RECS reader AUC
   0.56, HEAPO profile r 0.21); multi-zone; air-side fault detail (return fan, exhaust damper, chiller-off);
   official ASHRAE 140 tables.
3. **Model rungs named by round 2:** LoadCast r8's twin anchor with r7's median-aimed level; FaultFinder a dev-side
   calibration of the reference-day offset once more dev units have earlier days; BuildingDetective something that
   beats the dev-fitted linear baselines first; ThermoPilot why its card MPC beats the classical MPC on BDG2 (the
   classical MPC's BDG2 number did not reproduce v1.0's).
4. **Data:** ecobee Donate Your Data and the Energy Systems Catapult Living Lab (real thermostat logs; an
   application and UK Data Service registration), the full LBNL fault datasets (a form), LBNL Building 59 (zone
   setpoints and temperatures, Dryad; licence to confirm), UK Electrification of Heat (UK Data Service study 9050,
   open licence; check for indoor temperature), IDEAL homes or Low Carbon London (a residential LoadCast exam), an
   EnergyPlus binary for a true reference engine. Scouting notes from round 2 list each with its terms.
5. **A building audit page:** upload a year of meter data; BuildingDetective reads the building, LoadCast forecasts
   next year and ThermoPilot estimates savings on the user's tariff.

## The water platform

WaterSim, WaterData and four models (FlowCast, SnowSense, BasinDetective, ReservoirPilot) came in on 18 Nov 2026;
see [water-platform.md](water-platform.md). One model has been re-trained here: BasinDetective v1.1 (27 Nov 2026, a
symmetric prior on the decadal precipitation drift; worse median errors than v1.0 on five of six changes).
ReservoirPilot v1.0.1 made its causal task the default; no verdict changed. What is open, in order:

1. **Done on import:** every released model re-scored on rebuilt data with paired intervals, and two dev-tuned
   baselines added. The dev-tuned energy balance ties SnowSense; the dev-tuned reservoir rule loses to ReservoirPilot.
   Still open: NWIS for FlowCast's recent exam and flood peaks, and a SnowSense rung that beats the tuned physics
   above 1,500 m (it already does below).
2. **Independent forcing** (Daymet or NLDAS, backlog `water-forcing`): **done 13 Dec 2026**, main exam only
   (`docs/experiments/water-forcing.md`). Better weather lifts FlowCast by about 0.1 NSE (0.341 → 0.440 Daymet,
   0.480 NLDAS) and closes its nowcast gap to NWM, but the recalibrated GR4J baselines gain about 0.2, so the gap to
   regionalisation is the method and widens. BasinDetective barely moves. Open: a FlowCast retrain with priors
   fitted to the new weather (a new rung); the recent exam (WY2016-23) needs forcing past 2014.
3. **WaterSim v1.1** (backlog `watersim-v11`): the code half is done (11 Dec 2026). WaterSim 1.1.0 holds the seven
   wrapper fixes behind off-by-default switches, and the defaults are byte-identical to v1.0. Left, with the data
   release unpacked: one water-yield refit (FlowCast's and BasinDetective's fits disagree, dry plains 0.72 against
   0.93), drift per region and era, then each model picks its switches, rebuilds its frozen set and is re-scored
   once. Weigh the water-yield refit against item 2: most of the forcing gain is the day-to-day pattern of
   precipitation, not its level.
4. **Model rungs named by the build:** FlowCast a snow rung driven by twins on the snowy dev basins, then
   out-of-domain exams on CAMELS-GB, CL, BR and AUS; SnowSense a wind- or exposure-dependent snowfall under-catch prior
   for its −9 % peak bias; BasinDetective realistic reservoirs fitted to the ResOpsUS dev dams, then a sequence
   encoder; ReservoirPilot a storage-aware objective (to show the price of holding reservoirs low), then MPC with
   FlowCast's nowcast as the inflow forecast.
5. **Coupling and new tracks:** SnowSense feeding FlowCast in snow basins; an hourly flash-flood track (NWIS
   instantaneous values plus hourly forcing); real truth for storage and groundwater (GRACE, well records) so
   BasinDetective's hidden properties can be graded on real basins.

## The fire platform

Built. FireSim, FireData and four models (FireCast, FireSize, FireDetective, FirePilot) came in on 21 Nov 2026; see
[fire-platform.md](fire-platform.md). On 22 Nov 2026 the data were rebuilt and every exam reproduced, and FireSim
physics p2 fixed the diagonal line leak (U1) and four smaller bugs; the released rungs and FirePilot's exam were
re-scored under p2. FirePilot v1.1 (27 Nov 2026) is the only retrain so far, in p1. What is open, in order (section 7
of `shared/fire/HANDOFF.md`):

1. **Calibrate fire persistence** (backlog `firesim-p2`). Simulated fires grow on 91 % of half-days against 50 % for
   real ones, and p2 did not change that. Since 11 Dec 2026 the module exists, off by default: `firesim.persistence`
   holds stalls, burnout, night moisture and spread, fire age and the wind adjustment, with the models' values as
   priors and the dev data each knob needs in `CALIBRATION_NEEDS`. Fitted on the 40 dev fires on 16 Dec 2026
   (`DEV_FIT`, opt-in: stalls 0.5, night ROS × 0.7): twins grow on 59.8 % of half-days against 59.4 % real, and
   next-day growth is 1.6× real at the median (4.4× before). Next: adopt it as p3, retrain and re-take every ratchet
   decision. This one change touches all four models.
2. **Agriculture fuel** (LANDFIRE 93 burns) with ignition relocation to the nearest burnable cell, FireSize's biggest
   gain. The FEDS emulator merge is done: `firesim.feds`, with presets that reproduce FireCast's and FireDetective's
   own emulators exactly (11 Dec 2026).
3. **FireCast's calibration:** a monotone calibration fitted on dev, allowed since 12 Dec 2026 (`calibrate.isotonic_map`).
   Its probabilities above 0.35 are over-confident; the fit is FireCast's next rung.
4. **Data** (backlog `fire-data`): FEMS 10-h stick samples and ICS-209-PLUS suppression records turned out to be
   public downloads (11 Dec 2026); the per-fire MTBS severity bundles are still an e-mail queue; larger replay windows
   are needed (45 of 48 replay fires hit the stored landscape edge).
5. **Model rungs named by the build:** FireCast a 12 h product and lower thresholds; FireSize T = 1 for P(escape) and
   Southeast physics (agricultural and debris burning, a WUI suppression term); FireDetective a simulated dNBR-like
   severity label and conformal bands; FirePilot re-planning each morning (receding horizon) and a ranking loss
   against the perfect-foresight plans.

## New models

The power-grid, building, water and fire projects are in, along with WakeNet (Kelmarsh and Penmanshiel SCADA),
[StormNet](../models/stormnet/) (NASA OMNI solar wind and Kyoto Dst), and the models added on 22-27 Nov 2026:
[QuakeNet v2](../models/quakenet-v2/), [RoomSense](../models/roomsense/) (its recorded-clap exam still waits on data),
[TsunamiNet](../models/tsunaminet/), [LawFinder](../models/lawfinder/), [AirfoilNet](../models/airfoilnet/) and
[BridgeSense](../models/bridgesense/); then [GPSQuake](../models/gpsquake/) (NGL daily GNSS, 6 Dec 2026). See [backlog.md](backlog.md) for the next
candidates with physics, data and an exam lined up; the next big-system candidates there are Sun-to-grid space
weather (`spaceweather-chain`, which would put StormNet on a platform linked to GridSim) and Coast & Ocean
(`coast-ocean`, building on SwellCast).
