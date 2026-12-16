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
  real). Physics 1.5 (opt-in, 12 Dec 2026) adds ERCOT's ORDC adder to the dispatch price itself: dev hours above
  $1,000 39 / 2 against 35 / 3 real (2019 / 2021 without Uri), up from 0 / 0, but Uri is still missed (below).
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
| 1.5 | opt-in (`GRIDSIM_PHYSICS=1.5`) | 1.4 plus ERCOT's ORDC scarcity adder on `dispatch` prices (computed after the dispatch from each hour's available reserve; μ and σ fitted on dev 2019 and 2021, VOLL, X and the 2019-2020 curve shifts from ERCOT's rules); quantities, states and market bit-identical to 1.4; no model uses it yet |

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

## Scarcity pricing in dispatch (12 Dec 2026)

GridSim's dispatch almost never priced a scarcity hour: no hour above $1,000/MWh on the dev years (backlog
`gridsim-v2`, HANDOFF P1 row 2). Physics 1.5 adds ERCOT's operating reserve demand curve (ORDC) to the dispatch price,
behind an opt-in version (`GRIDSIM_PHYSICS=1.5`, or `dispatch(..., version='1.5')`). 1.5 stacks on 1.4. Nothing
changes unless a caller asks for 1.5.

- **What the target is measured on.** The ERCOT checks compare the dispatch price with ERCOT's day-ahead price
  (DAM, HB_HUBAVG). The "119 real hours above $200" for 2019 in `LIMITS.md` C is the DAM count, exactly. So the
  target here is day-ahead too. Real-time prices were not needed.
- **The gap, on dev, measured first.** Physics 1.4, MILP, full years, against DAM HB_HUBAVG
  (`shared/grid/checks/out/coal_<year>_1.4.parquet` from the 1.4 check, then confirmed by a fresh run):

  | 1.4 | Hours > $200, sim / real | Hours > $1,000, sim / real | Max price, sim / real | Hourly Pearson r |
  |---|---|---|---|---|
  | 2019 | 32 / 119 | 0 / 35 | $276 / $5,008 | 0.311 |
  | 2021, all | 55 / 214 | 0 / 160 | $321 / $8,995 | 0.384 |
  | 2021, no Uri | 17 / 39 | 0 / 3 | $289 / $1,489 | 0.411 |

  Uri means Winter Storm Uri, 8 to 24 Feb 2021 (UTC). The real 2019 hours above $1,000 fall on 7-26 Aug and on 5, 6
  and 26 Sep. The three 2021 hours outside Uri are all on 15 Jun.
- **Why.** The MILP prices energy plus a 3-block reserve shortage curve inside the optimisation. ERCOT in 2019-2021
  added the ORDC adder to every real-time price, and day-ahead prices carried the expected adder. GridSim had no such
  term.
- **The fix.** Under 1.5, after the dispatch is solved:
  1. each hour's reserve R is every available thermal unit's derated capacity minus its output (committed or not),
     plus hydro headroom and storage discharge headroom (`ordc_reserve`, 'available', BatteryPilot's reserve,
     copied as an idea; nothing is imported from `models/`);
  2. price = energy price + max(VOLL − energy price, 0) × LOLP(R − X), with LOLP(x) = 1 − Φ((x − μ − Sσ)/σ) for
     x > 0 and 1 for x ≤ 0 (`ordc_adder`);
  3. VOLL $9,000/MWh, X 2,000 MW and the shift S are ERCOT's rules for 2019-2021, not fitted. The PUCT shifted the
     curve right by 0.25σ from 1 Mar 2019 and by a further 0.25σ from 1 Mar 2020 (Project 48551, ERCOT OBDRR011)
     (`ordc_shift`).

  The adder is not co-optimised, as ERCOT's was not until real-time co-optimisation in Dec 2025. So commitment and
  output are exactly 1.4's; only prices move. `res.energy_price`, `res.ordc_adder` and `res.ordc_reserve_MW` report
  the parts, and the frame gets three extra columns under 1.5 only.
- **Fit** (`checks/fit_scarcity.py`). One MILP run per dev year under 1.5 (the adder does not change quantities, so
  one run serves every μ, σ). Grid search μ −6,000 to 6,000 MW and σ 250 to 10,000 MW in 250 MW steps, Uri
  excluded. Loss: the squared log ratio of simulated to real hours above $1,000 and above $200 (+5 each). Two
  reserve definitions were compared, with and without the shift:

  | Reserve, shift | Pooled μ / σ (MW) | Pooled loss | 2019 h > $1,000 | 2021 no Uri h > $1,000 | 2019 r |
  |---|---|---|---|---|---|
  | available, shift (ships) | 3,250 / 2,250 | 0.050 | 39 / 35 | 2 / 3 | 0.513 |
  | available, no shift | 4,250 / 2,250 | 0.198 | 54 / 35 | 2 / 3 | 0.531 |
  | online + quick start, shift | 1,500 / 750 | 0.333 | 23 / 35 | 6 / 3 | 0.307 |
  | online + quick start, no shift | 1,500 / 1,000 | 0.114 | 34 / 35 | 6 / 3 | 0.368 |

  Online headroom alone does not tell scarce hours apart: the MILP commits just enough for its own reserve
  requirement. Real spike hours sit at the 31st-39th percentile of online headroom, but at the 2nd-3rd of
  online-plus-quick-start and the 2nd of available reserve. Per-year fits (available, shift): μ 3,000 / σ 2,250 MW
  on 2019, μ 3,750 / σ 2,000 MW on 2021. Pooled ships (`gridsim/data/scarcity_v1_5.json`). The fit took about
  15 min a year on one core.
- **Result on dev.** MILP, full years (`checks/check_scarcity.py`, `scarcity.json`). Sim / real:

  | Window | Run | h > $200 | h > $500 | h > $1,000 | h > $3,000 | Mean | Pearson r | Daily-max r |
  |---|---|---|---|---|---|---|---|---|
  | 2019 | 1.4 | 32 / 119 | 0 / 60 | 0 / 35 | 0 / 8 | $23.6 / $37.6 | 0.311 | 0.457 |
  | 2019 | 1.5 | 124 / 119 | 67 / 60 | 39 / 35 | 8 / 8 | $37.4 / $37.6 | 0.513 | 0.498 |
  | 2019 | 1.5, μ σ fitted on 2021 | 118 / 119 | | 45 / 35 | | $38.9 / $37.6 | 0.506 | |
  | 2021, no Uri | 1.4 | 17 / 39 | 0 / 4 | 0 / 3 | 0 / 0 | $37.4 / $34.0 | 0.411 | 0.473 |
  | 2021, no Uri | 1.5 | 46 / 39 | 11 / 4 | 2 / 3 | 0 / 0 | $39.1 / $34.0 | 0.697 | 0.757 |
  | 2021, no Uri | 1.5, μ σ fitted on 2019 | 37 / 39 | | 1 / 3 | | $38.7 / $34.0 | 0.680 | |
  | 2021, all | 1.4 | 55 / 214 | 0 / 167 | 0 / 160 | 0 / 126 | $39.2 / $145.7 | 0.384 | 0.374 |
  | 2021, all | 1.5 | 108 / 214 | 37 / 167 | 21 / 160 | 8 / 126 | $48.3 / $145.7 | 0.206 | 0.500 |

  Against the HANDOFF "done when" (hours above $1,000 within ±25 %, timing correlation up):
  - 2019 passes: +11 % (each other year's fit: +29 %), Pearson r 0.311 → 0.513.
  - 2021 without Uri misses by one hour: 2 against 3 (−33 %; the other year's fit gives 1). Hours above $200 are
    +18 % (46 / 39), and Pearson r rises 0.411 → 0.697.
  - 2021 with Uri fails: 21 against 160 hours, and Pearson r falls 0.384 → 0.206.

  Timing beyond r: real hours above $200 that 1.5 also prices above $200 in the same hour: 2019 62 % (1.4: 14 %),
  2021 without Uri 49 % (8 %). Within 2 hours: 87 % and 62 % (51 % and 41 %). Of 1.5's hours above $200, 60 % and
  41 % are real ones. Six (μ, σ) pairs on the grid put both years' hours above $1,000 inside ±25 %, but every one
  pushes hours above $200 to 163-232 in 2019 (real 119) and 73-134 in 2021 without Uri (real 39).

  The LP gives the same picture in 3-4 min a year instead of about 15: hours above $1,000 39 and 2, above $200 124
  and 46, Pearson r 0.513 and 0.698 (2019 and 2021 without Uri).

  The 2021 miss is one event's height. On 15 Jun 2021 1.5 prices the right hours (13:00-18:00 CDT) but peaks at
  $1,208 against $1,489, so one hour clears $1,000 instead of three. Its other hour above $1,000 is 27 Jul 2021, at a
  higher net load (59.5 GW against 57.6), where the real price peaked at $425.
- **What it does not fix.**
  - **Uri.** 21 simulated hours above $1,000 against 160 real. 1.5 catches the onset (14-15 Feb UTC evening: sim
    $4,200-6,300 against real $2,700-7,000) and fires 7 hours early on 12-13 Feb (real $116-266). Once load shedding
    starts, EIA-930 demand is the load served, not the load shed, so the simulated reserve recovers while the real
    price sat near $9,000 for days. The fleet also has no cold-weather outage model.
  - **Forced outages.** Reserve comes from expected availability, so an event made by forced outages is priced by
    net load only. That is the 15 Jun 2021 shortfall above, and 27 Jul 2021 the other way.
  - **Event heights.** 4-5 Mar 2019 (a cold snap): 7 simulated hours above $1,000 (peak $5,758) where the real price
    peaked at $675. Months in 2019, sim / real hours above $200: Mar 10 / 3, Jul 14 / 2, Aug 53 / 73, Sep 26 / 29,
    Oct 18 / 11. Days above $1,000 overlap on 13-16 Aug and 5-6 Sep; 1.5 also spikes on 30 Jul, 5-6 and 12 Aug, 3 Sep
    and 2, 4 and 5 Oct, and misses 7, 19-21 and 26 Aug and 26 Sep (local dates).
  - **Rules after 2021.** From 2022 the PUCT raised X and lowered the cap. Those changes are not in the schedule, so a
    later year is priced with the 2020-2021 curve.
  - The adder is ERCOT's market rule with ERCOT-sized parameters, but it applies to any fleet under 1.5. Use
    `scarcity=False` for other systems.
  - The real-time layer (`market`, 1.2) is unchanged. It was fitted on real RT − DA spreads, where the real DA price
    already held scarcity, so it is meant to stack on a DA price like 1.5's. That pairing was not re-checked.
  - Without `highspy`, the scipy fallback prices MILP runs with integers fixed, whatever `pricing` says. The fit used
    `highspy` with relaxed pricing (the default), so prices without `highspy` differ. This is older than 1.5.
  - Everything is in `gridsim/LIMITS.md` C.
- **Default unchanged.** Physics 1.1 is byte-identical to the code before this change, checked by a snapshot
  comparison against a copy of the package taken first, under `GRIDSIM_PHYSICS` unset, `1.3` and `1.4`. 471 outputs
  compared each time, every array byte for byte, 0 differing:
  - an ERCOT dev week (12-18 Aug 2019) with merit, LP and MILP, under the economic and calibrated configurations and
    under `version='1.4'`;
  - a 72 h MILP with random outages;
  - a synthetic fleet with merit, LP and MILP, default and 1.4;
  - a 3-bus network case with LP and MILP;
  - `generate_states` (default, 1.3, 1.4), `market` (default, 1.2, 1.3, 1.4), the calibration file, the outage
    defaults 1.0-1.4 and the coal parameters.

  Under 1.5, `generate_states`, `market` and every dispatch quantity equal 1.4's, and `dispatch(..., scarcity=False)`
  equals 1.4. Tests: `tests/test_gridsim_scarcity.py` (LP and MILP also without `highspy`).
- **Not done.**
  - No model uses 1.5. BatteryPilot's `pricesim` has its own ORDC (μ −4,000 MW, σ 5,000 MW, fitted to RT
    statistics) and does not follow 1.5. PlantDetective, GridPulse and DemandCast keep their pins.
  - The "done when" for 2021 without Uri (one hour short) and for Uri.
- **Data.** Nothing was downloaded: ERCOT DAM 2019 and 2021 and the 1.4 inputs were already in the git-ignored grid
  root. `highspy` 1.16.1 (an optional dependency) was installed in the sandbox for the MILP runs. Check:
  `checks/check_scarcity.py` (`scarcity.json`). Fit: `checks/fit_scarcity.py`. Both are wired into
  `checks/run_all.py` as long checks.
