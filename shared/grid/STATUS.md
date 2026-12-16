> Kept as written on 14 Nov 2026 in the cloud project where the grid work was built, with names of people and build roles made neutral. The `.zip` names refer to that project's releases; in this repository the platform is `shared/grid/` and the models are `models/gridpulse`, `models/batterypilot`, `models/plantdetective` and `models/demandcast`.

# Power-grid project (GridSim) — status (14 Nov 2026)

The second big-system project for ML Ratchet, built like the vehicle project (RoadSim):
- **Phase 1 (2 parallel builds):** a shared simulator (GridSim) and a shared real-data package (GridData) against a written contract.
- **Phase 2 (4 parallel builds):** models on top.
- **Handoff:** `gridsim-handoff.md` (also `HANDOFF.md` in the zip).

## Deliverables
- **`gridsim-griddata-v1.0.zip`** (245 MB):
  - `gridsim` package, checks, briefs
  - `griddata` loader, frozen splits, fleets for 8 BAs, test grids, GB/ERCOT events, ERCOT/CAISO prices, weather, EIA-930 for the 8 focus BAs, baselines
  - not included, rebuildable: CAMPD hourly data, all-BA EIA-930, raw downloads
- **GridPulse v1.0:** page `models/gridpulse/lab/` · `gridpulse-v1.0.zip` · status in `models/gridpulse/NOTEBOOK.md`
- **BatteryPilot v1.0:** page `models/batterypilot/lab/` · `batterypilot-v1.0.zip` · status in `models/batterypilot/NOTEBOOK.md`
- **PlantDetective v1.0:** page `models/plantdetective/lab/` · `plantdetective-v1.0.zip` · status in `models/plantdetective/NOTEBOOK.md`
- **DemandCast v1.0:** page `models/demandcast/lab/` · `demandcast-v1.0.zip` · status in `models/demandcast/NOTEBOOK.md`
- All demos (including GridSim's) were run from unzipped copies on 14 Nov. The pages are now each model's `lab/`.

## Phase 1: GridSim
- **Power flow and dispatch:**
  - AC/DC power flow, PTDF and DC-OPF are exact vs PYPOWER on IEEE 9–300 and ACTIVSg200/2000.
  - Unit commitment and dispatch run in MILP, LP or merit mode, with ramping, min up/down, starts, reserves, storage, hydro budgets and network.
- **Frequency dynamics:** multi-area swing equation, governors per technology, FFR, synthetic inertia, RoCoF relays and UFLS.
  - Analytic cases exact; ANDES two-area within 15 mHz RMS.
  - GB 9 Aug 2019: nadir 49.11 Hz at 24.5 s (reported 49.1), LFDD at 75.6 s (75.9 s); load damping fitted on this event.
- **ERCOT dispatch vs EIA-930:**

  | Year | Coal | Gas | CO2 |
  |---|---|---|---|
  | 2019 (calibrated) | +6 % | −2 % | −1 % |
  | 2022 (held out) | +28 % | −11 % | +1.8 % |

  The coal/gas split follows gas price, unlike reality. Prices: median $46.6 vs $48.0 (2022), rank correlation 0.87; scarcity spikes too rare.
- **Renewables and demand:** wind +6–8 % annual, hourly correlation 0.90; solar correlation 0.97; demand regression MAPE 3.8–4.3 %.
- **Speed:**

  | Task | Time |
  |---|---|
  | ERCOT year, MILP | 13–21 min |
  | ERCOT year, LP | ~3 min |
  | ERCOT year, merit | ~2 s |
  | One frequency event | 0.3 s |
- **Possible exam leak:** outage-rate defaults cite Texas RE 2024/25 published aggregates. To be replaced with pre-2023 NERC GADS values.

## Phase 1: GridData
- **EIA-930:** hourly for all 71 BAs, 2018–2026, with quality flags.
- **Fleets:** 8 focus BAs (ERCO: 2,393 generators) in the contract spec, with a source for every value.
- **EPA CAMPD:** hourly, every Texas unit 2018–2025 (452 units, 28 M unit-hours). The no-key bulk route works.
- **Frequency:**
  - GB: 470 events, each with an 11-minute 1 s trace and NESO's inertia estimate; 4 full months at 1 s; per-minute summaries 2018–2026.
  - ERCOT: 329 events from monthly operations reports; no public 1 s data.
- **Prices:** ERCOT DA/RT 2018–2026 (complete); CAISO 2023-08 → 2026 (OASIS limit).
- **Weather:** NASA POWER + ASOS for every BA.
- **Test grids:** 11, IEEE through ACTIVSg2000.
- **Splits (frozen, sha256 895b4e9a…):**
  - training-input years 2018, 2020, 2022 · dev 2019, 2021 · exam 2023–25 · reserve 2026
  - plants: dev 10 plants (40 units), exam 407 units
  - events: GB dev 4 / exam 412; ERCOT dev 5 / exam 301
- **Baselines (exam):**
  - **Demand:** each BA's own day-ahead forecast scores 2.0–4.3 % MAPE (CISO's is misaligned, 6.9 %).
  - **Heat rate:** EIA-923 annual average, 13.4 % hourly.
  - **Battery:** perfect-foresight vs spread rule, e.g. ERCOT Houston 2023: $152.6 vs $94.5/kW-yr.
  - **Frequency:** RoCoF formula 27–31 % on MW lost; ERCOT MW/Hz constant 20.1 %.

## Phase 2 results (exam never used for choosing)
- **GridPulse:**
  - GB inertia: 16.4 % vs constant 20.4 %, but a dev-fitted demand rule gets 15.1 % (the inertia skill comes from demand, not the trace).
  - GB MW lost: 25.9 % vs RoCoF formula 27.1 % (medium labels).
  - Nadir forecast at 5 s: small win; 10 s and 60 s forecasts lose to persistence.
  - ERCOT MW lost from report metrics: 15.7 % vs 20.1 %.
  - Overestimates 2023–25 GB inertia by about 30 %.
- **BatteryPilot** (share of perfect hindsight, net of rainflow wear):

  | Strategy | ERCOT 2023–25 | CAISO 2024–25 |
  |---|---|---|
  | BatteryPilot | 0.667 | 0.642 |
  | Classical DA optimiser | 0.685 | 0.681 |
  | Spread rule | 0.561 | 0.589 |

  - Loses to the classical optimiser in both markets: wins with 4 h batteries, loses with 1 h and in CAISO. *(Corrected 14 Nov 2026: written as "ties" at release; both pooled rows are losses, 0.667 vs 0.685 and 0.642 vs 0.681.)*
  - Sim-to-real gap: dev twins capture 91–94 % vs 80 % on real data.
- **PlantDetective:**
  - **Wins:**
    - minimum stable load 5.7 points vs 8.0
    - ramps 14 % vs 39 %
    - heat rate for coal 4.4 % vs EIA-923 10.3 %, and for gas steam 4.7 % vs 22 %
  - **Loses:**
    - combined-cycle heat rate 21 % (biased high) vs default 7 %
    - combustion-turbine heat rate 16 % vs EIA-923 6.5 %
  - **Loses:** with a year or more of history, plain counting is better for start statistics (starts per year from one year: 31.0 % vs 27.8 % for the count). *(Corrected 14 Nov 2026: written as a tie at release.)*
- **DemandCast:**
  - Demand MAPE beats the grid operators' own day-ahead forecasts in 6 of 8 BAs with actual weather (pooled 2.38 vs 3.41 %; an upper bound). With real forecast weather (2024 only) it wins 4 of 8 (2.92 vs 3.20 %).
  - Wind: 19.2 % vs 43.5 % persistence.
  - Solar loses to persistence (29.9 vs 19.1 %) because EIA-930 solar timestamps shifted in CISO and PJM.
  - Error bars are too narrow.

## Rule notes
- PlantDetective used `pkill -f` once on its own job (the pattern matched only its own process). Its exam also fed 2023–25 ERCOT prices as optional context; no choices were made from them.
- The DemandCast build overwrote some generic-named files in the shared scratchpad (screenshots only).

## Next
See `gridsim-handoff.md`:
1. **P0:** fix paths, package into ML Ratchet, fix the outage-rate leak, upstream each model's fixes. *(14 Nov 2026: paths and packaging done in the repository integration; the leak fix and the upstream fixes are in progress, see HANDOFF.md.)*
2. **P1:** coal/gas commitment, scarcity pricing, low-net-load inertia, frequency response by era.
3. **Data still missing:** sub-second frequency, a day-ahead forecast-weather archive, older CAISO prices, CAMPD for more states.
4. **Not built yet:** DispatchNet.

## 2026-11-22 — LawFinder: GridSim's GB inertia is about 35 % low (recorded, not fixed)

LawFinder v1.0 (`models/lawfinder/`) ran symbolic regression on 6,000 GridSim `generate_states` GB states and graded
the law on 410 real GB events (NESO outturn inertia). Nothing in `shared/grid/` was changed.

- GridSim's raw GB fleets commit about 4.5 s of inertia per MW of demand; NESO's outturn shows about 7 s.
- The law, E = D (6.60 − 5.62 s) (D = demand, s = inverter-based share), ranks the events best of every row
  (ρ 0.975) but sits 33 % low (MdAPE 33.0 %). It loses to 7 s × demand (15.1 %), GridPulse (16.4 %) and the dev
  median (24.0 %).
- The bias by year runs from −83 to −50 GVA·s and shrinks as GB inertia per MW falls in 2023-25.
- GridPulse already rescales the level in its wrapper; the fix belongs in GridSim. Backlog: `gridsim-gb-inertia`
  (docs/backlog.yaml).

## 2026-12-11 — GridSim 1.3: NESO's GB inertia level (opt-in)

The 22 Nov item above is fixed behind an opt-in physics version. The default (1.1) is unchanged, byte for byte.

- Measured on dev first: at the inverter-based share of 1,000 NESO half hours of 2019 and 2021, 1.1's GB states carry
  0.698 of NESO's outturn inertia per MW of demand (5.0 vs 7.1 s).
- `GRIDSIM_PHYSICS=1.3` (or `generate_states(..., version='1.3')`) scales each GB state's synchronous inertia to
  E = D (9.539 - 6.982 s) exp(0.0588 z), fitted on the NESO half hours of the dev years only. That is GridPulse's
  wrapper rescale moved into GridSim, with a dev-year law in place of its train-year draw.
- Dev result: median ratio 1.003, MdAPE 5.6 %. Not a physical commitment fix (see HANDOFF.md and LIMITS.md 13).
- No model uses it yet: LawFinder's inertia ladder and GridPulse's frozen set are still to re-score.

## 2026-12-11 — GridSim 1.4: coal and gas commitment (opt-in)

The coal/gas gap of HANDOFF P1 is fixed on the dev years behind an opt-in physics version. The default (1.1) is
unchanged, byte for byte.

- Measured on dev first (MILP, 1.1): coal −50.0 % / −7.2 % (economic, 2019 / 2021), +6.8 % / +17.7 % (calibrated).
- `GRIDSIM_PHYSICS=1.4` (or `dispatch(..., version='1.4')`) self-commits coal and offers it at θ = 0.540 × the
  delivered gas price, fitted on 2019 and 2021 with Winter Storm Uri excluded. Units EIA-860 reports out of service
  are idle.
- Dev result (MILP): coal −2.1 % / +1.5 % (+2.4 % without Uri), gas +1.2 % / −1.1 %. Each year's θ on the other
  year: coal −4.7 % / +4.3 %. Target was about 10 %.
- Left: monthly coal in late 2021 (+10 to +31 %), no training-input-year check, no model uses 1.4 yet (LIMITS.md A).

- 11 Dec 2026: without `highspy`, every LP and MILP `dispatch` failed: the scipy fallback in `dispatch._solve`
  reported scipy's message as the status, and the caller accepts only "Optimal". The fallback now reports "Optimal"
  when scipy succeeds (its message is kept as `solver_message`). Nothing changes where `highspy` is installed; the
  LP tests now also run without it (`test_scipy_fallback_solves_lp`).

## 2026-12-12 — GridSim 1.5: scarcity pricing in dispatch (opt-in)

The scarcity gap of HANDOFF P1 is mostly closed on the dev years behind an opt-in physics version. The default (1.1)
is unchanged, byte for byte; 1.3 and 1.4 too.

- The target is day-ahead: the ERCOT checks compare with DAM HB_HUBAVG. Nothing was downloaded.
- Measured on dev first (MILP, 1.4): hours above $1,000 0 / 0 against 35 / 3 real (2019 / 2021 without Winter Storm
  Uri); above $200 32 / 17 against 119 / 39.
- `GRIDSIM_PHYSICS=1.5` (or `dispatch(..., version='1.5')`) adds ERCOT's ORDC adder to the dispatch price from each
  hour's available reserve, after the dispatch. VOLL, X and the 2019-2020 shifts are ERCOT's rules; μ 3,250 MW and
  σ 2,250 MW are fitted on 2019 and 2021 with Uri excluded. Quantities equal 1.4's.
- Dev result (MILP): above $1,000 39 / 2 (+11 % / −33 %), above $200 124 / 46, hourly Pearson r 0.311 → 0.513 and
  0.411 → 0.697. Each year's fit on the other: 45 / 1. Target was ±25 % and timing up: 2019 passes, 2021 without
  Uri is one hour short.
- Left: Uri (21 against 160 hours; r falls 0.384 → 0.206 with it), forced-outage events, post-2021 ORDC rules, no
  model uses 1.5 yet (LIMITS.md C).
