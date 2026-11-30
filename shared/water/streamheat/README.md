# StreamHeat

A daily stream-temperature simulator built from the standard stream heat budget, coupled to WaterSim's discharge
and flow components. It is agent A's Phase 1 piece of the owner's Water Temperature "Dial" project for ML Ratchet
(`wtemp/WTEMP_BRIEF.md`).

What it does, in one line each:

- **Hydrology:** WaterSim (vendored byte copy, sha-checked) turns basin weather into discharge and its quick, inter and
  base components, snowmelt and snow cover.
- **Inflow temperatures:**
  - groundwater from ground conduction of the surface temperature (lagged, damped; about the mean annual air
    temperature);
  - interflow from shallow ground;
  - quickflow at the wet-bulb temperature;
  - snowmelt near 0 °C.
- **Channel heat budget:** a well-mixed channel volume whose width, depth and residence time follow discharge. It
  receives the mixed inflow and exchanges heat with the air and sun:
  - shortwave with riparian shade;
  - longwave in and out;
  - evaporation and convection through a wind function;
  - bed conduction;
  - ice.
- **Outputs:** daily mean water temperature, a heat ledger that closes to round-off, the flow components, and labels.
- **Extras:**
  - batch mode for many parameter sets;
  - a random-basin generator;
  - a per-basin calibrator;
  - an optional 1-D reach mode.

Every number below comes from a JSON file in `checks/`.

## Quick start

```python
import sys; sys.path.insert(0, 'shared/water/streamheat')   # from the repository root
import streamheat as sh                         # puts the vendored WaterSim first on sys.path
wd = sh._ws.wd()                                # WaterData (data root $ML_RATCHET_WATER, default shared/water)

b = 'camels_01169000'
out = sh.simulate(wd.spec(b), (wd.forcing(b), wd.forcing_meta(b)), '2001-10-01', '2008-09-30',
                  params={'SHADE': 0.4})       # thermal params; any WaterSim param also allowed
out['ts'][['Tw', 'T_air', 'T_e', 'T_in', 'T_gw', 'Q_m3s', 'beta', 'tau_d']]
out['ledger']['ok'], out['ledger']['closure_rel']          # True, ~1e-17
out['labels']['thermal_sensitivity'], out['labels']['frac_gw_flowweighted']

# observed discharge instead of WaterSim's (components keep WaterSim's shares)
q = wd.streamflow(b)['Q_cms']
out = sh.simulate(wd.spec(b), (wd.forcing(b), wd.forcing_meta(b)), '2001-10-01', '2008-09-30',
                  discharge='obs', q_obs=q)

# training data
from streamheat import generator
specs = generator.generate_basins(100, rng=0)                    # WaterSim prior + thermal prior
bank = generator.generate_bank(200, rng=1, years=4)              # forcing, Q, Tw, Tw_obs, labels
bank = generator.generate_bank(200, rng=1, years=4, wide=2.0)    # domain randomisation (arm S2)

# many thermal parameter sets on one basin's hydrology (one numba call)
from streamheat import batch, calibrate
prep = batch.prepare_hydro(wd.spec(b), (wd.forcing(b), wd.forcing_meta(b)), '2001-10-01', '2006-09-30')
r = batch.simulate_batch(prep, [{'SHADE': 0.1}, {'SHADE': 0.6}])           # r['Tw'] (2, T)
cal = calibrate.calibrate(prep, observed_tw_series, objective='rmse')     # DE, about 30 s per basin
```

Environment: `source shared/water/streamheat/env.sh`. It sets one thread, the numba cache in
`streamheat/.numba`, and `PYTHONPATH`. The package needs numpy, scipy, pandas and numba. Without numba the same
kernels run as plain Python, about 100x slower.

## API

```python
out = simulate(spec, forcing, start=None, end=None, params=None, rng=None, model='hbv', snow='degree_day',
               routing='uh', discharge='sim', q_obs=None, heat_spinup=365, hydro=None, obs_noise=None,
               labels=True, init=None, mode='box', nseg=20)
```

| argument | meaning |
|---|---|
| `spec` | WaterSim basin spec (contract fields). `spec['thermal']` may hold thermal parameters; `spec['params']` holds WaterSim's. |
| `forcing` | DataFrame with a UTC daily index and `P, T_mean, T_min, T_max, SRAD, vp, wind`, optionally `pressure` (kPa) and `SWE_era5`. Also accepts `(df, meta)` or a parquet path. If meta says SRAD is net shortwave (ERA5-Land, B's data), WaterSim converts it to incoming. |
| `start`, `end` | Inclusive reported window. |
| `params` | Flat dict. Thermal names (table below, plus `QREF` m3/s and `LEN` m) go to StreamHeat; any other name goes to WaterSim. The precedence is defaults < `spec['thermal']` < `params`, and `out['param_source']` records which layer each value came from. Unknown thermal names and out-of-range values raise. |
| `rng` | Seed for observation noise only; the physics is deterministic. |
| `model`, `snow`, `routing` | WaterSim choices: `hbv`/`gr4j`/`sacsma`/`vic_lite`; `degree_day`/`energy_balance`; `uh`/`muskingum`/`kinematic`/`none`. |
| `discharge` | `'sim'` (WaterSim Q) or `'obs'`. With `'obs'`, `q_obs` (Series, m3/s) replaces Q where it is finite. |
| `heat_spinup` | Warm-up days before `start`, taken from the forcing. If the forcing doesn't reach back that far, the first year is run once as a warm-up (cyclic). Hydrology has its own 1-year WaterSim spin-up. |
| `hydro` | A precomputed WaterSim `simulate()` output covering the run, to skip the hydrology. Inflow temperatures are computed on its whole record, so chained runs are exact. |
| `obs_noise` | `True` or a dict. Adds `ts['Tw_obs']`: AR(1) sensor error (σ 0.15 °C, ρ 0.7), a constant bias N(0, 0.1), and rounding to 0.1 °C (as NWIS reports), floored at 0. |
| `init` | A previous `out['final_state']`; no heat warm-up is run. A run split in two and chained this way equals the continuous run exactly (0.0 °C difference). |
| `mode` | `'box'` (default, lumped) or `'reach'` (1-D main channel, `nseg` segments). See "Reach mode". |

`out` is a dict:

- **`ts`**: a daily DataFrame for the reported window.
  - **Water temperature:**
    - `Tw`: the daily mean, the main output;
    - `Tw_end`: end of day;
    - `Tw_obs`: with observation noise, when asked for;
    - `Tw_box`: the box temperature, in reach mode.
  - **Drivers:**
    - `T_air`;
    - `T_e`: the equilibrium temperature for this run's shade and wind function;
    - `T_in`: the flow-weighted inflow temperature;
    - component temperatures `T_gw`, `T_soil`, `T_quick`, `T_inter`, `T_base`;
    - `T_surface`: the ground-surface temperature;
    - `T_wetbulb`;
    - `T_sed`: the sediment temperature.
  - **Flow and geometry:**
    - `Q_m3s` and `Q_obs_used`;
    - `Q_in_m3s`: inflow to the channel volume;
    - `V_m3`, `A_s_m2` (exchange surface), `width_m`, `depth_m`;
    - `tau_d`: residence time V/Q in days;
    - `K_exch`: the linearised exchange coefficient −dH/dT in W m⁻² K⁻¹;
    - `beta`: K A_s / (ρ c Q), the heat-exchange number;
    - `ice_m` and `f_open`.
  - **Inflow shares:** `frac_quick`, `frac_inter`, `frac_base`, `frac_melt`, `frac_gw`.
  - **Mean surface fluxes** (W m⁻², positive into the water): `H_sw`, `H_lw_in`, `H_lw_out`, `H_evap`, `H_conv`,
    `H_bed`, `H_net`.
  - **WaterSim hydrology** (mm/day over the basin): `h_P`, `h_rain`, `h_snowfall`, `h_melt`, `h_liquid_input`,
    `h_SWE`, `h_SCA`, `h_ET`, `h_Q`, `h_Q_quick_routed`, `h_Q_inter_routed`, `h_Q_base_routed`, `h_soil`,
    `h_groundwater`.
- **`ledger`**: the heat budget over the window, in GJ. It lists each flux term, each storage change, `closure_GJ`,
  `closure_rel`, `max_daily_residual_rel`, and `ok` (closure < 1e-10 and every daily residual < 1e-9).
- **`labels`** (next section), `params` (`thermal`, `hydro` from WaterSim, and `kernel`), `param_source`, `hydro`
  (the full WaterSim output), `final_state`, `spinup`, `wall_s`, and `ledger_reach` in reach mode.

Other entry points:

| function | what |
|---|---|
| `batch.prepare_hydro(spec, forcing, start, end, model, snow, routing)` + `batch.simulate_batch(prep, params_list, discharge, q_obs)` | N thermal parameter sets on one hydrology in one numba call. Returns `Tw` with shape (N, T). |
| `calibrate.calibrate(prep, obs, free, objective='rmse'\|'nse'\|'kge', fixed, discharge, q_obs)` | Per-basin differential evolution over `CAL_BOUNDS` (SHADE, WIND_FN, NET, VM, GW_SHARE, GW_DEPTH, GW_OFFSET, MELT_T). Each generation is one batch call. |
| `generator.generate_basins(n, rng, prior='default'\|'camels', models, snows, wide=1.0, thermal_prior=None)` | Random specs with `spec['hydro']` (structure), `spec['params']` (WaterSim) and `spec['thermal']`. |
| `generator.generate_bank(n, rng, years, prior='mix', forcing='mix', wide, obs_noise)` | A training bank: `forcing` (n, T, 7) float32 as the model sees it, plus `Q`, `Tw`, `Tw_obs`, `dates`, a `labels` DataFrame and `specs`. |
| `generator.basin_forcing(spec, rng, years, 'weather'\|'real')` | WaterSim's stochastic weather, or an allowed real window (`rules.free_forcing`). |
| `rules.free_forcing`, `rules.donor_table`, `rules.status()` | The data rules for simulation training (see "Data rules"). |
| `core.surface_flux`, `core.equilibrium_temperature`, `core.run` | The numba physics (scalar fluxes, T_e, the kernel). |
| `inflow.ground_temperature`, `inflow.wet_bulb`, `inflow.met_arrays`, `inflow.melt_share` | Inflow and meteorology helpers. |
| `metrics.rmse/nse/kge/bias/all_metrics` | Scores, skipping NaNs. |
| `simulate.temperature_obs(tw, rng, sigma, rho, bias_sd, round_to)` | The sensor-noise model. |

### Labels (`out['labels']`)

- **True parameters:** `params_thermal`, `params_kernel` (length, W_m, D_m, Q_ref and exponents) and
  `params_hydro_model`.
- **Regime:**
  - `tw_mean`, `tw_amp` (annual harmonic), `tw_peak_doy`;
  - `ta_mean`, `ta_amp`, `amp_ratio` (Tw amplitude / air amplitude), `phase_lag_days`;
  - `tw_jja_mean`, `tw_max`, `tw_max7d_mean_annual`;
  - `thermal_sensitivity` and `thermal_intercept`: the slope and intercept of Tw on T_air on days above 0 °C;
  - `frac_days_ice`, `frac_days_le_0p1C`.
- **Hidden structure:**
  - `frac_gw_flowweighted`, `frac_melt_flowweighted`;
  - `beta_median`, `tau_median_d`;
  - `depth_median_m`, `width_median_m`, `width_depth_ratio_median`;
  - `te_mean`, `tgw_mean`, `q_mean_m3s`;
  - `mean_fluxes_Wm2`.

## Physics

Units are SI. Temperatures are in °C, and the energy reference is liquid water at 0 °C.

### 1. Control volume and hydraulic geometry

The basin's channel network is one well-mixed volume V (m³) with exchange surface A_s (m²). Water enters at the
mixed inflow temperature T_in and leaves at the water temperature T.

- **At mean flow Q_m** (`QREF`; by default the mean simulated Q of the run), using the downstream hydraulic geometry
  W ∝ Q^0.5 (Leopold & Maddock 1953):
  - width W_m = AW Q_m^0.5;
  - depth D_m = Q_m / (W_m VM), where VM is the velocity at mean flow;
  - width-to-depth ratio W_m/D_m = AW² VM.
- **At other flows** (at-a-station exponents; Leopold & Maddock's averages are 0.26 and 0.40):
  - W = W_m (Q/Q_m)^B_W;
  - D = D_m (Q/Q_m)^F_D.
- **Surface and volume:**
  - A_s = NET × L × W, where L is WaterSim's main-channel length (Hack's law, L = 1.4 A^0.6 mi) and NET (about 1–4)
    adds the tributaries' surface;
  - V = A_s D;
  - residence time τ = V/Q.
- **Water balance of the volume:** V follows the geometry, and the inflow is Q_in = Q + dV/dt, floored at 0.1 Q.
  When the floor binds, V lags the geometry. The volume's water balance is exact by construction.
- **Why a lumped box:** with lateral inflow spread evenly along a channel and linear exchange
  H = K (T_e − T), the steady 1-D outlet temperature equals the well-mixed box's,
  T = (T_in + β T_e)/(1 + β) with β = K A_s / (ρ c Q). This is checked in A2. β is the key dimensionless number:
  - β ≪ 1: the stream carries its source temperature (springs, snowmelt floods);
  - β ≫ 1: the stream sits near the equilibrium temperature (shallow, slow, sunny streams).

### 2. Heat equations

```
d(V T)/dt = Q_in T_in − Q T + A_s f_open H(T)/(ρc) + A_s G_b (T_s − T)/(ρc)
C_s dT_s/dt = G_b (T − T_s)                       (sediment layer under the wetted area)
```

- **Constants:** ρc = 1000 × 4186 J m⁻³ K⁻¹.
- **Sediment** (QUAL2K defaults; Chapra et al. 2008):
  - k_s = 1.6 W m⁻¹ K⁻¹;
  - α_s = 0.0064 m² h⁻¹;
  - layer h_s = 0.10 m;
  - C_s = k_s/α_s × h_s = 9.0e4 J m⁻² K⁻¹;
  - G_b = k_s/(h_s/2) = 32 W m⁻² K⁻¹.
- **Bed area:** bed that is inundated or exposed between days enters or leaves at T_s (ledger term `bed_area`).
- **Deep ground:** conduction from the sediment to deep ground (Heat Source's optional "alluvium") is off by default
  (`constants.Z_DEEP = None`). Groundwater reaches the stream by advection in T_in.

### 3. Surface heat flux H(T) (W m⁻², positive into the water)

| term | formula | source |
|---|---|---|
| shortwave | (1 − 0.06)(1 − SHADE) S_in | water albedo 0.06 (daily mean); riparian shade as a parameter (Heat Source: Boyd & Kasper 2003) |
| longwave in | 0.97 [(1 − SHADE) ε_a + SHADE × 0.96] σ T_a⁴ | sky emissivity: Brutsaert (1975) clear sky ε_c = 1.24 (e_a/T_a)^(1/7) (e_a in hPa, T_a in K), cloud by Crawford & Duchon (1999): ε_a = c + (1 − c) ε_c with c = 1 − S_in/S_clear; riparian vegetation emits at the air temperature (Heat Source); 3 % reflected (Anderson 1954) |
| longwave out | −0.97 σ (T + 273.15)⁴ | water emissivity 0.97 |
| evaporation | −f(U) [e_s(T) − e_a] | wind function of Brady, Graves & Geyer (1969), as in Chapra (1997) and QUAL2K: f = WIND_FN (19.0 + 0.95 U₇²) cal cm⁻² d⁻¹ mmHg⁻¹ = WIND_FN (6.90 + 0.345 U₇²) W m⁻² hPa⁻¹; U₇ = 0.961 U₁₀ (log law, z₀ = 1 mm); e_s by Magnus (Alduchov & Eskridge 1996) |
| convection | −f(U) c_B (T − T_a) | Bowen (1926) ratio: c_B = 0.47 mmHg K⁻¹ = 0.6266 hPa K⁻¹ × p/1013.25 |

- **Incoming shortwave:** ERA5-Land SRAD is *net* shortwave (WaterData gotcha 3). WaterSim's `engine_matrix`
  rebuilds the incoming value as SRAD/(1 − albedo_ERA5), with the albedo from ERA5's own snow, and keeps it within
  0.15–1.0 × the FAO-56 clear-sky value.
- **Pressure:** the forcing `pressure` column, or FAO-56 eq. 7 from elevation.
- **Equilibrium temperature:** T_e is the root of H(T_e) = 0 (Edinger, Duttweiler & Geyer 1968). H is strictly
  decreasing, so Newton's method converges.
- **WIND_FN:** a multiplier for channel sheltering and for ERA5's "wind" being the magnitude of the daily mean vector
  (a low bias). The default is 0.7.

### 4. Inflow temperatures (advected heat)

T_in is the flow-weighted mix of WaterSim's routed components:

| component | temperature |
|---|---|
| baseflow (`Q_base`) | GW_SHARE × T_gw + (1 − GW_SHARE) × T_soil. GW_SHARE defaults to 1 for HBV, SAC-SMA and VIC-lite, and to 0.5 for GR4J, whose routing store is not a groundwater store. |
| interflow (`Q_inter`) | f_mi MELT_T + (1 − f_mi) T_soil |
| quickflow (`Q_quick`) | f_mq MELT_T + (1 − f_mq) max(EMA₁d(T_wb), 0) |

- **Ground conduction.** T_gw and T_soil are temperatures at depth z (GW_DEPTH, SOIL_DEPTH) in a conducting
  half-space driven by the ground-surface temperature (Carslaw & Jaeger 1959, sec. 2.4):
  - T(z, t) = ∫ T_s(t − s) dF(s), with F(s) = erfc(z / (2√(κs))) and κ = 0.6e-6 m² s⁻¹.
  - For an annual wave this gives amplitude e^(−z/d) and lag z/d, with damping depth d = √(2κ/ω) = 2.46 m. At
    5 m the wave is damped to 13 % and lags 4 months.
  - The kernel is 5 years long. Its tail mass (3 % at 0.5 m, 12 % at 2 m, 44 % at 8 m) takes the mean of the older
    record, and missing history is filled with a cyclic climatology of the first years.
  - Groundwater therefore sits near the mean annual temperature, lagged and slightly seasonal, as the brief asks;
    GW_OFFSET (default +1 °C) is added on top.
- **Ground-surface temperature.** T_s = T_a, except that snow cover insulates the ground from sub-zero air:
  T_s = T_a (1 − SCA) when T_a < 0 (Zhang 2005). This makes groundwater in snowy basins warmer than the mean air
  temperature, as observed.
- **Wet bulb.** T_wb from T_a and RH, by Stull (2011).
- **Melt shares.** f_mq and f_mi are the snowmelt shares of the water arriving in quickflow and interflow:
  EMA(melt)/EMA(liquid input), with memories TAU_QUICK (2 d) and TAU_INTER (10 d). Meltwater runoff is at MELT_T
  (default 0.5 °C).

### 5. Ice

- **When it forms:** if the liquid solution of a sub-step would fall below 0 °C, or ice is present, the water is held
  at 0 °C.
- **The ice store:** the sub-step's net energy goes to the ice store, which holds the latent heat ρ_i L_f per m³ of
  ice. A net gain first melts ice, then warms the water.
- **Insulation:** ice covers the surface with an open fraction f_open = h₀/(h₀ + h_ice), h₀ = 0.05 m. Growth is
  therefore Stefan-like (h ∝ √(freezing degree-days)).
- **What is missing:** ice is not exported or broken up by floods (see Limits).

### 6. Numerics (`core.heat_kernel`, numba)

1. **Volume.** The day's volume moves linearly from V₀ to V₁. The forcing is constant over the day.
2. **Sub-steps.** The day is split into NSUB = 6 sub-steps. In each, H is linearised about the sub-step's mean
   temperature and the sediment is treated implicitly.
3. **Closed form.** With V linear in time, the ODE V dT/dt = b − cT has the closed form
   T(t) = T* + (T₀ − T*)(V(t)/V₀)^(−c/s), where s = dV/dt. Its time mean is also exact.
4. **Iteration.** The linearisation point is iterated to the mean (tolerance 1e-6 °C, typically 3–6 iterations).
5. **Booking.** The sub-step's energy is booked conservatively, with every flux at the sub-step's mean temperature:
   E₁ = E₀ + Δt (in − out + surface + bed). Therefore:
   - the ledger closes to round-off however coarse the step;
   - accuracy comes from the closed-form mean.
6. **Unconditional stability.** Residence times from minutes to months work without step control.

### 7. Reach mode (optional, `mode='reach'`, `reach.py`)

- **Layout:** a 1-D finite-volume main channel, in the spirit of RBM and SNTEMP (Yearsley 2009; Theurer et al.
  1984). It has `nseg` segments over WaterSim's main-channel length.
  - Lateral inflow grows downstream with drainage area, Q(x) = Q (x/L)^(1/0.6) (Hack's law).
  - Each segment has the same hydraulic geometry and NET factor as the box.
- **Numerics:** each day is steady. Hourly backward-Euler sub-steps use Newton per segment and one upstream sweep.
  - Volume growth between days enters at T_in, and shrinkage leaves at the segment temperature.
  - The ledger closes exactly.
  - There is no sediment layer.
- **How it differs from the box:**
  - Most inflow joins near the outlet and is exposed for less time, so summer water is cooler than in the box
    (median −2.2 °C in JJA on 8 dev basins with the same parameters, corr 0.98).
  - It is a structural alternative, useful for the Dial's structural-uncertainty arms, not a correction.
  - It is about 5x slower than the box (0.17 s per basin-7 years).

## Parameters (`constants.THERMAL_PARAMS`)

| name | default | range | meaning |
|---|---|---|---|
| SHADE | 0.25 | 0–0.95 | effective riparian shade over the network |
| WIND_FN | 0.70 | 0.15–2 | multiplier on the wind function |
| AW | 6.0 | 2–15 | width coefficient, W_m = AW Q_m^0.5 (m, with Q in m³ s⁻¹) |
| VM | 0.5 | 0.1–1.5 | velocity at mean flow (m s⁻¹) |
| B_W | 0.25 | 0.05–0.5 | at-a-station width exponent |
| F_D | 0.40 | 0.25–0.6 | at-a-station depth exponent |
| NET | 1.5 | 0.3–6 | exchange surface / (main-channel length × width) |
| GW_OFFSET | 1.0 | −1 to 3 | groundwater minus conductive ground temperature (°C) |
| GW_DEPTH | 5 | 0.5–30 | effective depth of the groundwater source (m) |
| GW_SHARE | 1 (0.5 for GR4J) | 0–1 | share of the model baseflow that is deep groundwater |
| SOIL_DEPTH | 0.5 | 0.05–2 | effective depth of the interflow source (m) |
| MELT_T | 0.5 | 0–3 | temperature of snowmelt runoff (°C) |
| W_ADV, TAU_GW | 0, 365 | 0–1, 30–2000 | advective recharge: the groundwater temperature mixes in the volume-weighted recharge temperature (snowmelt at MELT_T, rain at T_soil) with memory TAU_GW (days). 0 = off (the dev joint fit chose 0.002). |
| TAU_QUICK, TAU_INTER | 2, 10 | 0.5–10, 2–60 | melt-share memory (days) |
| QREF, LEN | from the run | | mean flow (m³ s⁻¹) and exchange length (m) overrides |

## The generator (training data)

- **Basins.** WaterSim's `generate_basins` draws the attributes and hydrology parameters, with regulation off:
  StreamHeat has no reservoir thermal physics.
  - `prior='default'` is WaterSim's parametric CAMELS-like prior.
  - `prior='camels'` jitters the real attributes of allowed donor basins and keeps the donor id, so the donor's
    allowed forcing can be reused.
- **Hydrology structure.** HBV, SAC-SMA, VIC-lite or GR4J, crossed with degree-day or energy-balance snow, drawn per
  basin, so a network does not learn one structure's quirks.
- **Thermal prior** (`generator.PRIOR_NOTES`):
  - SHADE comes from the forest fraction and estimated width: 0.75 forest_frac × 12/(12 + W_est) + N(0, 0.12).
    Narrow forested streams are shaded.
  - The other parameters are uniform or log-uniform over the ranges in `THERMAL_PRIOR`.
  - `wide=k` stretches every range k-fold around its centre (log space for log-uniform), within the hard bounds. This
    is domain randomisation, for arm S2.
  - `thermal_prior=` overrides ranges, e.g. with a dev-calibrated prior.
- **Forcing.**
  - `'weather'`: WaterSim's WGEN-type stochastic generator with each spec's climate.
  - `'real'`: a random allowed real window of 4–10 years plus a one-year warm-up, with a 50 % chance of a climate
    perturbation (P × U(0.85, 1.15), T + U(−1.5, 1.5) °C).
  - `'mix'` alternates the two.
- **Noise.** `obs_noise` gives `Tw_obs`, an AR(1) sensor error rounded to 0.1 °C.
- **Speed** (`speed.json`, one thread): 27 ms per basin for 4 years with stochastic weather, and 82 ms with real
  forcing (parquet reads). That is 700–2,000 basin-4-years per minute.

### Data rules (`rules.py`)

- **Source of truth:** B's frozen WTEMP splits (`wtemp/data/proc/splits.json`, sha-checked by `tempdata`).
- **Simulated training:** may use real forcing, discharge and attributes only from `splits['free_forcing']['basins']`
  (466 CAMELS-US basins: not temperature exam or region basins, not HUC2 03 or 10), dates ≤ 2015-09-30.
  `rules.free_forcing` draws windows inside that; `rules.donor_table` gives the attributes for `prior='camels'`.
- **Simulator calibration:** uses B's 10 dev basins in the train years only (`tempdata.wt`). Real-train labels are
  never used.
- **Exam:** exam basins, region basins and exam years were never read.
- **Before the splits were frozen:** the rules were PROVISIONAL (WaterSim's own split). `rules.status()` reports
  which rules are active (now `'wtemp'`).

## Checks (`wtemp/checks/*.json`; re-run with `run_all.sh`)

| check | file | result |
|---|---|---|
| Equilibrium temperature: core Newton vs an independently written brentq of the flux balance (2,000 random conditions) | `analytic.json` A1 | max \|ΔT_e\| **2.6e-13 °C**. The kernel's steady state with constant forcing equals T_e to 7e-14 °C. All 21 sub-zero cases hold the water at 0 °C with monotonically growing ice. |
| Steady state with advection and bed vs brentq of Q ρc (T_in − T) + A_s H(T) = 0 (298 cases) | A2 | max **1.6e-8 °C**. β identity: the lumped box (T_in + βT_e)/(1 + β) equals the 1-D channel with uniform lateral inflow (RK45) to **3e-11 °C**. |
| Daily closed-form step vs a fine-step Radau ODE (rtol 1e-10) of the same equations: 2 years, varying flow, τ 0.5–7 days, Tw std 5 °C | A3 | RMSE **0.0067 °C**, max 0.037 °C, bias 0.0002 °C. With one linearisation per day (before sub-steps) it was 0.09 / 0.48 °C, which is why NSUB = 6. |
| Ground-conduction kernel vs the analytic annual wave (z = 0.3, 1, 3, 10 m) and the erfc step | A4 | amplitude error ≤ **0.0024** of the surface amplitude; lag within 0.56 days (z ≤ 3 m; half a day is the end-of-day convention); step response exact (6e-17) |
| Wet bulb (Stull 2011) and e_s (Magnus) vs **MetPy 1.7.1** (Normand psychrometric; Bolton 1980) | A5 | wet bulb MAE **0.36 °C** (max 1.9 °C at extreme dryness, the known accuracy of Stull's fit); e_s within 0.27 % |
| Hydraulic geometry closes Q = W D v | A6 | 3e-16 |
| **Heat ledger**: 114 runs over: 8 WaterData dev basins × 4 models × 2 snow routines; observed-Q mode; 30 generated basins (a third in cold climates, so 90 runs have ice); 10 camels-prior basins on real forcing; the parameter-range corners | `ledger.json` | **114/114 close**; worst closure 1.1e-16 relative; worst daily residual 2.4e-13. Restart from `final_state` equals the continuous run exactly (0.0 °C), and the two half-ledgers add up (4e-16). |
| Spring limit: all groundwater, 200 m of channel | `limits.json` L1 | Tw = 9.52 vs T_gw 9.50 °C; annual amplitude 0.14 °C vs air 13.4 °C (ratio **0.011**). The same water over 50 km swings 10.0 °C. |
| Snowmelt limit: snowiest dev basin (camels_12451000), high-flow days with > 50 % meltwater (537 days) | L2 | Tw **4.6 °C** while the air is 10.2 °C; T_in 1.9 °C; with MELT_T 3 °C, Tw is 6.2 °C; 71 ice days a year |
| Shallow sunny limit: SHADE 0, NET 6, depth 0.11 m | L3 | corr(Tw, T_e) **0.98**; mean \|Tw − steady mix\| 0.52 °C; summer Tw 26.3 °C > air 19.2 °C (default parameters give 17.6 °C) |
| Flow limits | L4 | **Q → 0:** Tw → T_e (corr 0.996, mean \|ΔT\| 0.28 °C on ice-free days; the rest is sediment inertia). **Q → ∞:** Tw = T_in passed through a linear reservoir of residence time τ, to **0.007 °C**. |
| Monotonic responses on a dev basin | L5 | Summer Tw: SHADE 0 → 0.9 gives 19.0 → 13.7 °C; GW_SHARE 0 → 1 gives 21.0 → 17.6 °C; WIND_FN 0.3 → 1.5 gives 17.8 → 17.3 °C; NET 0.5 → 4 gives 13.8 → 21.2 °C. Spearman(Q, β) = −0.95. |
| **Independent implementation**: Heat Source 9 (Oregon DEQ, GPL-3) formula set, transcribed. No stream heat model is on PyPI. | `reference.json` | **Flux terms** (2,000 conditions): LW out RMSE 3.7 W m⁻² (0.96 vs 0.97 emissivity); LW in RMSE 21 W m⁻² (corr 0.98; Dingman vs Brutsaert/Crawford-Duchon emissivity); evaporation differs most (corr 0.65), because Heat Source takes e_a = RH × e_s(T_water). **T_e on 6 dev basins** (ERA5, WY2002–08): corr 0.988, StreamHeat 1.25 °C warmer, RMSE 1.9 °C. **Same 20 km reach** run with each flux set: daily Tw corr **0.997**, RMSE **0.49 °C**, bias +0.32 °C. |
| Reach mode | `reach.json` | Steady state vs sequential brentq: 3e-13 °C. Ledger 8/8 closed (≤ 3e-17). Discretisation error vs 80 segments × 96 sub-steps: 0.016 °C at the default 20 × 24. Box vs reach on 8 dev basins: corr 0.98, RMSE 1.8 °C, summer −2.2 °C (structural; see above). |
| Speed | `speed.json` | `simulate()` basin-decade **34–44 ms** (WaterSim 14 ms + heat 23 ms), about 7e9 × real time. Batch: 1,000 thermal sets × 10 years in 9.7 s. Bank: 27 ms (stochastic weather) to 82 ms (real forcing) per basin-4-years. |
| Generator realism vs the 10 real dev basins (7 thermal signatures) | `generator.json` | Every real value inside the simulated 5–95 % range for 5 of 7 signatures; 0 of 10 basins outside the simulated cloud; mean KS 0.27. The simulated basins run about 1.8 °C warm. |
| Dev replays on B's dev basins | `dev_replay.json` | Uncalibrated P0: RMSE 2.08 °C, NSE 0.91. Dev-calibrated, unseen basin: 1.84 °C. Per-basin calibrated: 1.17 °C, NSE 0.97. See the next section. |

A note on the independent implementation: no stream heat-budget simulator is on PyPI. These names were searched on
27 Nov 2026:

- heatsource, heatsource9, heat-source;
- air2stream, streamtemp, stream-temperature, pystreamtemp, streamtemperature.

Some near matches are unrelated:

- `rbm` and `pyRBM` are other projects;
- `air2waterpy` is the air2water lake model;
- `mosartwmpy` covers routing and water management, without heat.

Heat Source 9 (github.com/DEQrmichie/heatsource-9) is the closest open implementation, but compiling and running its
Cython code was not permitted in this sandbox. Its formulas were therefore transcribed (cited by function) into
`check_reference.py` and run there. That is an independent *formula set*, not their binary. No published numerical
worked example of a full daily stream heat budget was found online; the analytic checks stand in.

## Dev replays (the classical physics benchmark)

`tools/dev_replay.py` and `tools/dev_regional.py` write `checks/dev_replay.json`.

**Setup.**

- **Basins:** B's 10 dev basins (`tempdata`; QC'd NWIS daily water temperature in the train years, WY ≤ 2015 only).
  They span:
  - NY, VA (2), PA, OK, NM, CA (2), ID, OR;
  - 27 km² to 14,258 km²;
  - 3 to 36 years of labels.
- **Split in time:** each basin's labelled water years are split by labelled days. The earlier half is used for
  calibration and the later half for validation.
- **Inputs:** ERA5-Land forcing. WaterSim HBV with degree-day snow uses its attribute prior (no hydrology
  calibration).
- **Scoring:** on non-ice days (B's flag: tw ≤ 0.5 °C, about 5 % of days). The numbers below are medians over the
  10 basins, on validation years.

| variant | what | RMSE °C (IQR) | NSE | KGE | bias °C |
|---|---|---|---|---|---|
| V0 **P0, physics only** | default parameters, WaterSim discharge | **2.08** (1.92–2.39) | 0.91 | 0.83 | +0.56 |
| V1 | default parameters, observed discharge | 2.00 (1.91–2.24) | 0.90 | 0.86 | +0.25 |
| V3 | per-parameter median of the other basins' calibrations (leave one out) | 2.23 (1.98–2.86) | 0.86 | 0.81 | −1.23 |
| V4 **dev-calibrated physics, unseen basin** | one set fitted jointly on 8 basins, scored on the 2 held-out basins (5 folds) | **1.84** (1.52–2.96) | 0.90 | 0.87 | −0.47 |
| V5 | one set fitted jointly on all 10 basins (`sh.dev_defaults()`; basins in-sample, years out of sample) | 1.84 (1.51–2.16) | 0.92 | 0.88 | −0.84 |
| V2 **per-basin calibrated** | 8 thermal parameters by DE on that basin's calibration years | **1.17** (1.13–1.27) | 0.97 | 0.94 | −0.18 |

On its calibration years, V2 scores RMSE 1.16 and NSE 0.97. Calibration and validation match, so V2 is not
overfitting the years.

Per basin, validation RMSE in °C:

| basin | V0 | V1 | V4 | V2 |
|---|---|---|---|---|
| 01435000 Neversink NY | 1.77 | 2.10 | 1.15 | 0.95 |
| 02011400 Jackson VA | 2.12 | 1.81 | 1.48 | 1.12 |
| 02018000 Craig Cr VA | 2.05 | 1.95 | 1.46 | 1.29 |
| 03028000 W Br Clarion PA | 1.76 | 2.03 | 1.64 | 1.07 |
| 07301500 N Fk Red OK | 1.97 | 1.90 | 3.38 | 1.17 |
| 08377900 Rio Mora NM (3,142 m) | 3.16 | 3.42 | 2.89 | 1.15 |
| 10343500 Sagehen CA (spring-fed) | **5.00** | 4.57 | 4.25 | 1.23 |
| 11381500 Mill Cr CA | 2.48 | 2.29 | 1.92 | 1.50 |
| 13340000 Clearwater ID | 2.10 | 1.97 | 2.99 | 1.16 |
| 14182500 L N Santiam OR | 1.90 | 1.68 | 1.77 | 1.40 |

**What the mismatch says** (uncalibrated monthly bias, sim − obs):

1. **Winter too warm** by 1.2–3.4 °C (Jan–Mar) at the eastern basins (NY, VA, PA). Groundwater at 9–13 °C makes up
   about half of the winter inflow, while real winter streams are near 1–3 °C. The fits respond the same way: lower
   GW_SHARE (joint 0.44; per-basin median 0.58) and a negative GW_OFFSET (joint −0.54 °C).
2. **Summer too cold** by 1.5–3 °C at the VA, OK, CA (Mill Cr) and ID basins: too little heating. The fits respond
   with a faster and shallower channel (VM 0.97 vs 0.5) and a larger NET.
3. **Snowy, high and spring-fed basins too warm all year** (Sagehen +2.5 to +6 °C; Rio Mora +1 to +5.6 °C).
   Groundwater there is colder than ground conduction with snow insulation gives. The advective-recharge option
   (`W_ADV`: groundwater also remembers the temperature of the water that recharged it) was offered to the joint fit,
   which set it to 0.002. The cold-groundwater signal is real, but this form did not capture it across the dev set.
   Per-basin calibration fixes both sites (1.2 °C).
4. **MELT_T runs to its upper bound** (3 °C) in 8 of 10 per-basin fits and in the joint fit. Either snowmelt runoff
   arrives warmer than 0–1 °C (it passes through soil), or the melt-share tracer overstates the melt in the flow.
   This is a candidate for the next simulator rung.
5. **Per-parameter medians are a bad prior** (V3 is worse than the defaults, bias −1.2 °C). The fitted sets are
   equifinal (Limit 8), so combining medians mixes incompatible sets. A *joint* fit (V4/V5) is the right way to
   build a dev-calibrated prior. The same lesson was found in WaterSim's prior correction.
6. **Observed discharge barely helps uncalibrated physics** (V0 2.08 vs V1 2.00 °C). The thermal parameters dominate
   the error, not discharge.

For context only (different forcing, basins and protocols): the process-based and statistical models in the
stream-temperature literature commonly report daily RMSE around 1–2 °C, and LSTMs on CAMELS-scale sets around
0.6–1 °C (e.g. Rahmani et al. 2021). B's harness computes the real baselines on dev (air-to-water logistic,
climatology).

**Generator vs the real dev basins** (`checks/generator.json`; 300 simulated basins with the mixed prior and forcing,
6 years each, vs the 10 dev records):

- **Signatures:** for 5 of 7 signatures, every real value falls inside the simulated 5–95 % range. The exceptions are
  the hottest-week mean (8 of 10 inside) and the thermal sensitivity (9 of 10).
- **Fit:** no real basin lies outside the simulated multivariate cloud. Mean KS distance 0.27 (0.25 with the
  dev-calibrated prior `generator.dev_thermal_prior()`).
- **Bias:** the simulated basins run about 1.8 °C warmer on average (median annual mean 11.9 vs 10.0 °C; hottest-week
  mean 24.2 vs 22.0 °C). With only 10 real basins, the KS numbers are noisy.

## Limits (what Phase 2 should know)

1. **Lumped network.** One well-mixed volume with the outlet's depth stands for the whole network. Headwater
   shallowness and the position of inflows along the channel enter only through NET and calibration. The reach mode
   shows the structural spread: 1.8 °C RMSE between the two structures with the same parameters.
2. **Daily step, daily forcing.** No diurnal cycle; `Tw` is a daily mean. Fluxes use daily-mean meteorology, which is
   biased for nonlinear terms (evaporation is convex in T). There is no daily max or min.
3. **ERA5-Land inputs.**
   - SRAD is net shortwave; incoming is rebuilt approximately.
   - Wind is the magnitude of the daily mean vector, a low bias absorbed by WIND_FN.
   - Days are UTC, while the temperature record uses local days.
   - The forcing biases WaterSim found (mountain precipitation undercatch, decadal drift) also shift discharge and
     therefore β.
4. **Inflow temperatures are parameterised, not simulated.**
   - Groundwater is conductive ground temperature + offset; there is no aquifer advection, no geothermal gradient,
     and no hyporheic exchange.
   - Melt shares come from an EMA tracer, not true flow-path tagging.
   - Rain on the channel itself is ignored.
   - GR4J components have no groundwater meaning (GW_SHARE 0.5 is a convention).
5. **No human influence.**
   - No reservoir releases (hypolimnetic cold water or warm surface spills).
   - No thermal effluents, no urban runoff heating, no irrigation return-flow temperatures.
   - The generator turns WaterSim's reservoirs off. Regulated real basins will look wrong.
6. **Ice is simple.**
   - Ice is not exported and does not break up.
   - Frazil, anchor ice and the sensor behaviour under ice are not modelled.
   - Winter records are often ice-affected (B flags them).
7. **Shading is one number.** There are no topographic or bank shading geometry, no sun-angle dependence and no
   seasonal leaf-out. The 1-D Heat Source shade model was out of scope.
8. **Equifinality.** On a synthetic twin, calibration reaches the noise floor (0.183 vs 0.184 °C RMSE) with different
   parameters (SHADE 0.65 vs 0.5, WIND_FN 0.65 vs 1.1, GW_OFFSET 2.4 vs 1.5). SHADE, WIND_FN and NET trade off. Treat
   calibrated thermal parameters as an effective set, not as measurements. This matters for parameter-estimation
   arms.
9. **Weather-generator extremes.** The stochastic weather can produce very hot, dry and still summers. Generated
   streams then reach 43 °C (`ledger.json` maximum), while real CAMELS daily means stay below about 33 °C (dev
   maximum 31.6 °C). The generated set also runs about 1.8 °C warmer than the dev basins on average
   (`generator.json`). Clip or reweight banks if this matters.
10. **Sediment and bed.** One 10 cm sediment layer (QUAL2K defaults) with no deep conduction and no shortwave reaching
    the bed. Its main effect is a little extra inertia in very shallow water.
11. **Uncalibrated skill is modest.** P0 is 2.1 °C RMSE on dev, with up to 5 °C at a spring-fed site. Calibrated
    per basin it is 1.2 °C. Most of the error is in the thermal parameters (shade, wind function, groundwater
    share and temperature), not in discharge.

## What Phase 2 should know

- **Arms and data.** Use `generate_bank` (or your own loop over `generate_basins` + `simulate`) for S1 and S2.
  `wide=2` is the domain-randomised prior.
- **Physics-guided arms.**
  - `out['ts']` gives T_e, T_in, β and the fluxes as hidden-state targets.
  - For physics-penalised losses (R3), every term of d(VT)/dt is in `ts`: `H_*` (W m⁻²), `A_s_m2`, `V_m3`,
    `Q_in_m3s`, `Q_m3s`, `T_in`, `Tw` and `Tw_end`. With these, the water heat balance of each day closes to
    round-off; `H_bed` and `T_sed` cover the small sediment term.
  - The simplest energy-balance penalty is Tw ≈ (T_in + β T_e)/(1 + β) on steady days.
- **Real basins.** Pass `wd.spec(gid)` (or `td.spec(gid)`) and `(td.forcing(gid), wd.forcing_meta(gid))`. Use
  `discharge='obs'` with observed Q when it is available; observed Q is a legitimate input under B's rules.
- **Calibration.** `batch.prepare_hydro` + `calibrate.calibrate` takes about 30 s per basin for 5 years.
- **Two physics-only baselines:**
  - **P0, uncalibrated:** the defaults (V0, 2.08 °C on dev).
  - **Dev-calibrated physics:** `params=sh.dev_defaults()`, one jointly fitted set (V4, 1.84 °C on unseen dev
    basins). `generator.dev_thermal_prior()` gives a simulator prior re-centred on the dev calibrations, a
    candidate rung for S1/S2.
- **Physics rungs worth trying** (from the dev mismatch):
  - warmer or less snowmelt runoff (MELT_T keeps hitting its bound);
  - colder groundwater at snowy and spring-fed sites;
  - a lower groundwater share in winter.
- **Dev basins:**
  - Sagehen (spring-fed) and Rio Mora (3,142 m) are the hard ones for uncalibrated physics.
  - Clearwater at Orofino is large (14,258 km²) and snowmelt-driven.
- **Machine rules.** Keep one thread and `NUMBA_CACHE_DIR` set; `env.sh` does both. The first call compiles numba
  (about 5 s) and is cached afterwards.

## Files

```
streamheat/
  streamheat/      __init__ _ws (vendored WaterSim import) constants core (numba kernel) inflow simulate labels
                   batch calibrate metrics generator rules wtemp_rules reach
                   data/dev_defaults.json (joint dev fit) data/dev_prior.json (per-basin dev calibrations)
  vendor/          watersim/ + waterdata/ byte copies of mlr-repo shared/water (VENDOR.json sha256 verified)
  tools/           dev_replay.py dev_regional.py
  env.sh STATUS.md README.md
checks/            _common.py check_analytic.py check_ledger.py check_limits.py check_reference.py check_reach.py
                   check_speed.py check_generator.py run_all.sh *.json
```

## References

- Alduchov, O.A., Eskridge, R.E. (1996) Improved Magnus form approximation of saturation vapor pressure. J. Appl. Meteor. 35, 601–609.
- Allen, R.G. et al. (1998) FAO Irrigation and Drainage Paper 56.
- Anderson, E.R. (1954) Energy-budget studies. In: Water-loss investigations: Lake Hefner studies. USGS Prof. Paper 269.
- Bowen, I.S. (1926) The ratio of heat losses by conduction and by evaporation from any water surface. Phys. Rev. 27, 779–787.
- Boyd, M., Kasper, B. (2003) Analytical methods for dynamic open channel heat and mass transfer: methodology for the Heat Source model version 7.0. Oregon DEQ.
- Brady, D.K., Graves, W.L., Geyer, J.C. (1969) Surface heat exchange at power plant cooling lakes. Edison Electric Institute Publ. 69-901.
- Brutsaert, W. (1975) On a derivable formula for long-wave radiation from clear skies. WRR 11, 742–744.
- Caissie, D. (2006) The thermal regime of rivers: a review. Freshwater Biology 51, 1389–1406.
- Carslaw, H.S., Jaeger, J.C. (1959) Conduction of Heat in Solids, 2nd ed. Oxford.
- Chapra, S.C. (1997) Surface Water-Quality Modeling. McGraw-Hill (Lecture 30, heat budgets).
- Chapra, S.C., Pelletier, G.J., Tao, H. (2008) QUAL2K: a modeling framework for simulating river and stream water quality, v2.11, documentation.
- Crawford, T.M., Duchon, C.E. (1999) An improved parameterization for estimating effective atmospheric emissivity for use in calculating daytime downwelling longwave radiation. J. Appl. Meteor. 38, 474–480.
- Edinger, J.E., Duttweiler, D.W., Geyer, J.C. (1968) The response of water temperatures to meteorological conditions. WRR 4, 1137–1143.
- Edinger, J.E., Brady, D.K., Geyer, J.C. (1974) Heat exchange and transport in the environment. EPRI Report 14.
- Hack, J.T. (1957) Studies of longitudinal stream profiles in Virginia and Maryland. USGS Prof. Paper 294-B.
- Leopold, L.B., Maddock, T. (1953) The hydraulic geometry of stream channels and some physiographic implications. USGS Prof. Paper 252.
- Mohseni, O., Stefan, H.G., Erickson, T.R. (1998) A nonlinear regression model for weekly stream temperatures. WRR 34, 2685–2692.
- Rahmani, F. et al. (2021) Exploring the exceptional performance of a deep learning stream temperature model and the value of streamflow data. ERL 16.
- Read, J.S. et al. (2019) Process-guided deep learning predictions of lake water temperature. WRR 55.
- Sinokrot, B.A., Stefan, H.G. (1993) Stream temperature dynamics: measurements and modeling. WRR 29, 2299–2312.
- Stull, R. (2011) Wet-bulb temperature from relative humidity and air temperature. J. Appl. Meteor. Climatol. 50, 2267–2269.
- Theurer, F.D., Voos, K.A., Miller, W.J. (1984) Instream water temperature model (SNTEMP). USFWS FWS/OBS-84/15.
- Toffolon, M., Piccolroaz, S. (2015) A hybrid model for river water temperature as a function of air temperature and discharge (air2stream). ERL 10.
- Webb, B.W., Zhang, Y. (1997) Spatial and seasonal variability in the components of the river heat budget. Hydrol. Process. 11, 79–101.
- Yearsley, J.R. (2009) A semi-Lagrangian water temperature model for advection-dominated river systems (RBM). WRR 45.
- Zhang, T. (2005) Influence of the seasonal snow cover on the ground thermal regime: an overview. Rev. Geophys. 43.
- WaterSim / WaterData: ML Ratchet Watershed project (mlr-repo `shared/water`), with Caravan (Kratzert et al. 2023, CC-BY 4.0) and USGS NWIS data.
