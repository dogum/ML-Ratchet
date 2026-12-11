# The grid platform

The second shared platform. **GridSim** is a verified power-system simulator — network, dispatch, frequency, weather
to wind, solar and demand — and **GridData** is real grid data, split once into training-input, dev, exam and reserve
periods and frozen. Four models sit on it, and new power-grid problems start from it instead of from scratch.

| Model | The question |
|---|---|
| [GridPulse](../models/gridpulse) | A power station just tripped: how many MW were lost, how much inertia does the grid have, and where will the frequency bottom out? |
| [BatteryPilot](../models/batterypilot) | Hour by hour, when should a grid battery charge and discharge to earn the most, net of wear? |
| [PlantDetective](../models/plantdetective) | From a power plant's hourly output alone, what kind of unit is it: heat rate, minimum load, ramps, starts? |
| [DemandCast](../models/demandcast) | How much electricity will a region use tomorrow, and how much will its wind and solar make? |

Code and data: [`shared/grid/`](https://github.com/dogum/ML-Ratchet/tree/main/shared/grid).

## GridSim: the simulator

- **The network:** AC and DC power flow, PTDF and DC optimal power flow with line limits. Exact against PYPOWER on
  the IEEE 9- to 300-bus cases and the Texas A&M synthetic grids ACTIVSg200 and ACTIVSg2000: angles to 1e-11°, flows
  to 3e-10 MW, optimal-power-flow cost to 3e-13. A 2,000-bus AC power flow takes 36 ms.
- **Running a fleet:** unit commitment and economic dispatch as a mixed-integer program, a linear program or a merit
  order, with ramping, minimum up and down times, start costs, reserves, storage, hydro budgets and the network.
  Marginal prices come from the duals. An ERCOT year takes 13-21 min (MILP), about 3 min (LP) or 2 s (merit order).
- **Frequency after a trip:** the swing equation with time-varying inertia, governors per technology (steam reheat,
  combined cycle, gas turbine, hydro), deadbands, load damping, fast frequency response, synthetic inertia, RoCoF
  relays and under-frequency load shedding, in one or several areas. Analytic cases exact; the four-machine Kundur
  case against ANDES within 15 mHz RMS. One event takes 0.3 s.
- **Checked against a real blackout:** GB, 9 August 2019. Simulated first nadir 49.11 Hz at 24.5 s (reported 49.1 Hz
  at 24.5 s); demand disconnection at 75.6 s (reported 75.9 s); 44 mHz RMS against NESO's 1 s trace.
- **Checked against a real year:** the real ERCOT fleet dispatched against EIA-930. 2019 (calibrated): coal +6 %,
  gas −2 %, CO2 −1 %. 2022 (held out): coal +28 %, gas −11 %, CO2 +1.8 %; median price $46.6 vs $48.0/MWh, rank
  correlation 0.87.
- **Weather to power:** wind farms from hub-height wind (annual +6-8 %, hourly correlation 0.90), solar from irradiance
  with pvlib (correlation 0.97), demand from weather (MAPE 3.8-4.3 %).

## GridData: the real data

- EIA-930 hourly demand, day-ahead forecasts, generation by fuel and interchange for all 71 US balancing authorities,
  2018-2026.
- Generator fleets for 8 focus regions (ERCOT, CAISO, PJM, MISO, SPP, ISO-NE, NYISO, BPA) in one generator spec, with a
  source for every value: ERCOT alone has 2,393 generators.
- EPA CAMPD hourly output, heat input and CO2 for every Texas fossil unit, 2018-2025: 452 units, 28 million unit-hours.
- Frequency: 470 GB events with 11-minute 1 s traces and NESO's inertia estimate; 329 ERCOT events from the monthly
  operations reports (summary numbers only: ERCOT publishes no traces).
- Prices: ERCOT day-ahead and real-time 2018-2026; CAISO from August 2023 (OASIS serves about three years).
- Weather for every region (NASA POWER, airport stations) and 11 test networks.
- **Frozen splits** (`splits.json`, content sha256 `895b4e9a…`, seed 20261113): training inputs 2018, 2020, 2022;
  dev 2019, 2021; exam 2023-2025; 2026 kept untouched for a later exam. Plants: 10 dev plants, 407 exam units.
  Events: 4 GB and 5 ERCOT dev events; 412 GB and 301 ERCOT exam events.

The data are not in git. `mlratchet data grid` downloads every source and rebuilds them (resumable), or unpacks the
v1.0 release and checks all 1,064 files against their published hashes.

## What it gets wrong

The simulator's measured gaps are its next rungs, each with a size and a "done when" in
[`HANDOFF.md`](https://github.com/dogum/ML-Ratchet/blob/main/shared/grid/HANDOFF.md):

- Coal versus gas follows the gas price, unlike reality: coal is off by −43 % to +28 % depending on the year.
- Scarcity price spikes in the dispatch itself are too rare. Physics 1.2 (opt-in, 15 Nov 2026) adds real-time
  scarcity that the day-ahead market cannot see, fitted only on ERCOT 2018, 2020 and 2022: hours with real-time above
  day-ahead by more than $100/MWh now come out about right (dev 2019 / 2021 without Uri: 117 / 104 simulated against
  108 / 99 real). It misses how tight a year is, has no Uri, spikes only upward, and has no CAISO fit (no CAISO prices
  before August 2023). On twins of dev 2019 it now under-rates the day-ahead optimiser (55 % of hindsight against 79 %
  real).
- Too little inertia at low net load (2022 minimum 76 vs 115 GW·s).
- Frequency response is fitted on one 2019 event: unfitted GB events come out about 30 % too deep, and the 2023-2025
  grids, with gigawatts of batteries, are stiffer than the simulator.
- Only ERCOT is dispatched and calibrated; the other seven regions have data only.
- An exam leak, now fixed: physics 1.0's default outage rates came from Texas reliability statistics for 2024-2025.
  Physics 1.1 uses sources published before 2023. The leaked values had made the checks look better: with clean
  defaults the held-out 2022 coal error grows from +28 % to +34 % and scarcity hours fall further below the real ones.

The models show where those gaps bite. Physics-trained models win on the physics-heavy part and lose where the real
data has reporting quirks, and they also lose on physics they model too simply:

- DemandCast beats the grid operators' own day-ahead demand forecasts in 5 of 8 regions with the weather that actually
  happened, an upper bound (v1.1: 6 of 8); with archived forecast weather (2024) it wins in only 4 of 8. Solar was a
  loss because EIA-930 solar timestamps moved by an hour between years; v1.1 (15 Nov 2026) reads each grid's reporting
  offset from the week before issue and beat persistence (16.1 % against 19.1 % with actual weather), though
  California, BPA and SPP solar still lost to it. v1.2 (27 Nov 2026) repairs inputs the simulator never varied
  (twilight solar, missing demand hours, 2 h solar offsets): solar is now 10.6 % against 19.1 % with actual weather,
  ahead of persistence in every grid (CAISO by 0.2 points), and 12.0 % against 18.9 % with forecast weather (CAISO
  still loses, 12.1 % against 10.5 %). Demand got worse than v1.1.1 (v1.1 re-scored with clipped
  inputs) in every grid: 2.49 % pooled against 2.32 % (v1.1: 2.38 %).
- PlantDetective reads coal heat rates well (5.0 %) but loses on combined cycles: its 3 dev combined-cycle plants were
  cogeneration or reported only the gas turbine, while most exam units report the whole block, so the dev calibration
  pushed its combined-cycle heat rates too high. v1.1 (15 Nov 2026) builds its run statistics on plain counts and now
  wins starts per year from one year, but lost the gas-steam heat-rate win, and its error bars on run statistics are
  far too narrow on the exam (17-40 % inside the 68 % band).
- GridPulse's 10 s nadir and 60 s forecasts lose to simply holding the lowest or the current value: the simulator's
  response after the first seconds (secondary response, market actions) is too simple. The dev events do not show
  these failures clearly enough to fix them from dev (15 Nov 2026: three rungs, all rejected).
- BatteryPilot loses to the classical day-ahead optimiser in both markets. v1.3 (15 Nov 2026, physics 1.2, a learned
  residual on the optimiser's plan) beat v1.1 on dev and on the new frozen set, but on the exam it is worse: ERCOT
  0.671 of perfect hindsight (v1.1 0.679, optimiser 0.685), CAISO 0.594 (v1.1 0.614, optimiser 0.681). It wins only
  with 4-hour ERCOT batteries (0.785 against 0.742). Its dev gain came from 2021 (Winter Storm Uri) alone; on dev 2019
  and CAISO dev it was already worse. The lesson: a dev gate pooled over years can be carried by one extreme year, so
  gate each year. v1.3.1 (27 Nov 2026) plans battery wear from temperatures known at issue; the re-score moved the
  pooled shares by at most 0.1 points (ERCOT 0.671, CAISO 0.593).

## Using it

```bash
pip install -e ".[grid]"
mlratchet data grid --from-zip gridsim-griddata-v1.0.zip    # or `mlratchet data grid` to rebuild from the sources
cd shared/grid/gridsim && python demo.py
python shared/grid/checks/run_all.py --quick
```

```python
import griddata as gd
from gridsim import dispatch, frequency_event, powerflow, generate_states
```

Every physics change bumps the GridSim version, rebuilds each grid model's frozen simulated set and re-takes their
ratchet decisions in order. `splits.json` never changes.

| Physics | Status | What changed |
|---|---|---|
| 1.0 | withdrawn | default outage rates came from 2024-2025 statistics (an exam leak) |
| 1.1 | default | outage rates from sources published before 2023; DemandCast, PlantDetective and GridPulse use it |
| 1.2 | opt-in (`GRIDSIM_PHYSICS=1.2`) | 1.1 plus real-time scarcity the day-ahead market cannot see; everything else bit-identical to 1.1; BatteryPilot v1.3 uses it |
| 1.3 | opt-in (`GRIDSIM_PHYSICS=1.3`) | 1.2 plus NESO's GB inertia level in `generate_states` (GB states only, fitted on dev 2019 and 2021); everything else bit-identical to 1.2; no model uses it yet |
| 1.4 | opt-in (`GRIDSIM_PHYSICS=1.4`) | 1.3 plus a coal commitment model in `dispatch` (coal self-committed, coal offers indexed to the delivered gas price, EIA-860 out-of-service coal idle; theta fitted on dev 2019 and 2021); fleets without coal, states and market bit-identical to 1.3; no model uses it yet |

## 11 Dec 2026: GridSim 1.3, NESO's GB inertia level (opt-in)

LawFinder v1.0 found that GridSim's GB states commit too little inertia (backlog `gridsim-gb-inertia`). Physics 1.3
moves GridPulse's fix into GridSim. Nothing changes unless a caller asks for 1.3.

- **The gap, on dev.** Take 1,000 NESO half hours of the dev years 2019 and 2021 (500 each). At each one's
  inverter-based share s, GridSim 1.1's GB state carries 0.698 of NESO's outturn inertia per MW of demand: median
  5.0 s against 7.1 s, MdAPE 30.2 %. The ratio is 0.67-0.72 across s from 0.05 to 0.65.
- **The fix.** Under 1.3 each GB state's synchronous H and extra inertia are scaled by one factor, as GridPulse's
  wrapper does, so that E = D (9.539 - 6.982 s) exp(0.0588 z). D is NESO's total generation, s = (wind + embedded
  wind + solar + imports) / D, z a normal draw from its own random stream. The law is a least-squares fit on all
  35,040 NESO half hours of 2019 and 2021. GridPulse draws its targets from the NESO half hours of the training-input
  years instead; GridSim uses a law so it stays data-free.
- **Why not a physical fix.** NESO publishes total inertia only. Dev data cannot split it into committed MVA,
  inertia constants and demand-side inertia: the fit keeps 2.56 s per MW of demand at s = 1, where no synchronous
  generator runs. And committing every synchronous unit of a random GridSim GB fleet still falls short of NESO's
  level in 12.5 % of cases (31 % above 75 % of peak demand). So 1.3 is GridPulse's rescale, upstreamed, not a
  commitment model.
- **Result on dev.** Median ratio 1.003 (2019 1.000, 2021 1.011), MdAPE 5.6 % (the law without scatter 3.8 %). Fitted
  on one dev year and scored on the other: 1.012 and 1.003. The four GB dev events: the law is within -6.8 % to
  +4.8 % of NESO's outturn (9 Aug 2019: 208 against 215 GVA·s). Target was within about 10 %.
- **Default unchanged.** 1.1 states are byte-identical to before (185 states in 6 configurations compared byte for
  byte; `tests/test_gridsim_gb_inertia.py` pins values to 1e-12). Under 1.3 only GB inertia moves: ERCOT states and
  every other value equal 1.1's. 1.3 keeps 1.2's real-time scarcity layer.
- **What it costs.** Unit H values become unphysical: MVA-weighted synchronous H rises from a median 4.6 s to 6.6 s
  (p95 8.1 s), single units up to 15.8 s. Governor headroom is unchanged, though more committed units would add
  some. The level is 2019-2021's: GB inertia per MW fell in 2023-25, so 1.3 is not year-aware. Shares outside 0.09-0.65
  are extrapolated.
- **Not done.** No model uses 1.3 yet. LawFinder's inertia ladder (physics i2) needs a new bank on 1.3, a new frozen
  set and every rung re-scored. GridPulse's sampler gives the same states under 1.1 and 1.3 (to 1e-15), because its
  wrapper sets each state's inertia itself; its frozen set changes only if it drops that rescale for GridSim's law,
  and then it must be rebuilt and re-scored. The data: NESO inertia and generation mix were fetched with
  `scripts/neso_fetch.py inertia` and `genmix` (10 + 6 API queries, about 10 MB, git-ignored); only 2019 and 2021
  were read. Check: `shared/grid/checks/check_gb_inertia.py` (`gb_inertia.json`); fit: `checks/fit_gb_inertia.py`.

## Coal and gas commitment (11 Dec 2026)

GridSim's ERCOT coal and gas output was off by year: coal −43 % to +28 % against EIA-930 (backlog `gridsim-v2`,
HANDOFF P1). Physics 1.4 fixes it behind an opt-in version (`GRIDSIM_PHYSICS=1.4`, or `dispatch(..., version='1.4')`).
Nothing changes unless a caller asks for 1.4.

- **The gap, on dev, measured first.** MILP, full years, physics 1.1, observed nuclear fixed, against EIA-930
  (`shared/grid/checks/coal_commitment.json`). The ERCOT fleet was rebuilt here with CAMPD unit data from the dev
  years only, so the numbers differ slightly from v1.0's.

  | Config (1.1) | 2019 coal | 2019 gas | 2021 coal | 2021 gas | 2021 coal, no Uri | 2021 gas, no Uri |
  |---|---|---|---|---|---|---|
  | economic | −50.0 % | +21.9 % | −7.2 % | +2.9 % | −6.8 % | +2.8 % |
  | calibrated (coal must-run, −5.73 $/MWh fitted on 2019) | +6.8 % | −2.7 % | +17.7 % | −8.4 % | +18.4 % | −8.9 % |

  Uri means Winter Storm Uri, 8 to 24 Feb 2021 (UTC). Real coal: 78.2 TWh in 2019, 75.1 TWh in 2021 (71.7 without
  Uri). Real gas: 180.9 and 164.0 TWh.
- **Why.** GridSim offers coal at its delivered coal price, so coal follows gas. Henry Hub averaged $2.56/MMBtu in
  2019 and $3.89 in 2021. Real coal does not follow gas. By net-load decile it is nearly the same in both years: 5.5 to
  12.7 GW in 2019, 5.1 to 11.3 GW in 2021 (Uri excluded). Better coal prices cannot fix this. EIA-923 withholds the delivered coal
  cost of the merchant plants (Limestone, W A Parish, Martin Lake, Coleto Creek, Oak Grove, Twin Oaks, Sandy Creek).
  Only Fayette ($1.61-1.73/MMBtu), San Miguel ($2.74-3.12) and J K Spruce ($1.92-1.94) report one. The rest get a
  rolling or state average ($1.77 in 2019, $2.17 in 2021). PlantDetective's self-commitment DP schedules one unit
  against a known price. It fixes when a unit runs, not what it offers, so it was not used.
- **The fix.** Under 1.4, coal units:
  1. are self-committed whenever available (must-run at pmin);
  2. offer at their own heat-rate curve × θ × the capacity-weighted delivered gas price of the fleet's gas units that
     day, plus VOM. Fuel use, fuel cost and CO2 stay at the coal price;
  3. make at least pmin × their expected availability when committed;
  4. are unavailable in a year if EIA-860 reports them out of service (OS or OA) at the end of that year and the year
     before. In ERCOT this is J T Deely 1 and 2 (840 MW), OS 2018-2022, with no CAMPD output in 2019 or 2021.
     Under calibrated 1.1 (LP) the simulation ran Deely for 3.6 TWh in 2019 and 5.0 TWh in 2021.

  Only θ is fitted. The status table uses EIA-860 report years up to 2022 only.
- **Fit** (`checks/fit_coal_commitment.py`). LP dispatch, full years, Uri excluded, θ from 0.50 to 0.58 (10 runs,
  8 min on 4 cores). Per-year fits: θ = 0.530 on 2019 and 0.551 on 2021. Pooled over both years: θ = 0.540, which
  ships (`gridsim/data/coal_commitment_v1_4.json`). LP and MILP agree: at θ = 0.54 the 2019 coal error is −2.1 % in
  both.
- **Result on dev.** MILP, full years (`checks/check_coal_commitment.py`):

  | Run | 2019 coal | 2019 gas | 2021 coal | 2021 gas | 2021 coal, no Uri | 2021 gas, no Uri |
  |---|---|---|---|---|---|---|
  | 1.4, θ = 0.540 (pooled) | −2.1 % | +1.2 % | +1.5 % | −1.1 % | +2.4 % | −1.5 % |
  | 1.4, θ fitted on the other year | −4.7 % | +2.3 % | +3.4 % | −2.0 % | +4.3 % | −2.4 % |

  The target was within about 10 %. Each year's θ, scored on the other year, stays within 4.7 %.
- **Other measures.**
  - Coal by net-load decile, 2021: 4.9 to 11.5 GW (real 5.1 to 11.3). Under calibrated 1.1 it was 7.2 to 12.2 GW.
  - Hourly coal correlation rises from 0.80 to 0.84 (2019) and from 0.62 to 0.74 (2021, no Uri).
  - CO2 against CAMPD: +0.1 % (2019) and −1.4 % (2021).
  - The 2019 minimum inertia is 125 GW·s (reported 134.6). Hours below 150 GW·s: 245 (reported 79; calibrated 1.1
    323).
  - Prices barely move. The 2019 mean is $23.6/MWh against $22.9 under calibrated 1.1 (real DAM mean $37.6).
  - A MILP year takes 9-12 min instead of 13-21 (fewer coal commitment decisions).
- **What it does not fix.**
  - Monthly coal still misses. 2019 months run −10 % to +16 %. 2021 months run −14 % to +31 %: February is −32 % (the
    Uri month), and October to December are +10 % to +31 %. Late 2021 was a time of coal conservation (low stockpiles,
    rail limits), which the model does not have.
  - θ describes behaviour, not a cost: ERCOT coal offered as if its fuel cost 0.54 × delivered gas.
  - Gibbons Creek (470 MW) made nothing in 2019. EIA-860 reported it operating until it retired on 1 Oct 2019, so the
    status rule cannot catch it. That is about 2 TWh of simulated 2019 coal (2.6 % of the year's coal).
  - The HANDOFF "done when" asks for training-input years. Their targets may not be read, so only the cross-year dev
    check was run.
  - Everything is in `gridsim/LIMITS.md` A.
- **Default unchanged.** Physics 1.1 is byte-identical to the code before this change, checked by a snapshot
  comparison against a copy of the package taken first. 19 outputs compared, every array byte for byte:
  - an ERCOT dev week with merit, LP and MILP, under the economic and calibrated configurations;
  - a 72 h MILP with random outages;
  - a synthetic fleet with merit, LP and MILP;
  - a 3-bus network case with LP and MILP;
  - `generate_states` (default and 1.3), `market` (default and 1.3), the calibration file and the outage defaults.

  Under 1.4, `generate_states` and `market` equal 1.3's. A fleet without coal units dispatches exactly as under 1.1,
  and `dispatch(..., coal=False)` equals 1.1. Tests: `tests/test_gridsim_coal_commitment.py`.
- **Not done.**
  - No model uses 1.4. PlantDetective, BatteryPilot (whose `pricesim` has its own dispatch engine and does not follow
    1.4), GridPulse and DemandCast keep their pins.
  - DispatchNet's precondition (backlog) is met on dev only.
- **Data.** Fetched into the git-ignored grid root, dev years only for targets:
  - EIA-930 BALANCE 2019 and 2021;
  - CAMPD Texas hourly 2019 and 2021;
  - ERCOT DAM 2019 and 2021;
  - PUDL EIA-860/923 tables, Henry Hub daily and RTS-GMLC.

  No host was blocked. Check: `checks/check_coal_commitment.py` (`coal_commitment.json`, 31 min on 4 cores). Fit:
  `checks/fit_coal_commitment.py`. Both are wired into `checks/run_all.py` as long checks.
