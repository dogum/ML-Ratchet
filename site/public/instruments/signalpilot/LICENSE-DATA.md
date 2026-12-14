# Data in this folder

**Everything here is simulated or aggregate. No row of the Zurich dataset is in this folder.**

- `sp_env.wasm` is TrafficSim's SignalPilot env (shared/traffic), compiled to WebAssembly by
  `shared/traffic/wasm/build.py`. It embeds the site's geometry and stage plan and January 2019's **mean arrivals per
  movement, clock hour and day type** (`shared/traffic/puffer/signalpilot/sp_site.h`): aggregates derived from the ETH
  Zurich actuated-intersection dataset (Genser et al., Data in Brief 48, 109117, 2023; data doi
  10.3929/ethz-b-000556642), licensed **In Copyright - Non-Commercial Use Permitted (InC-NC)**. Use them for
  non-commercial purposes only, with this credit.
- Every hour the page runs is **simulated**: Poisson arrivals at those mean rates (generator g1), drawn from a seed.
  They are not real traffic, and the page says so.
- `examples.*`, `reference.json` and `env_reference.json` hold simulated validation hours and golden runs of the
  Python simulator, for the browser parity tests. `examples.json` also holds January's published dev figures (mean
  delays), which are aggregates.
- `weights.*` are SignalPilot's weights (r6), trained only in simulation. Not Zurich data.

The code in this repository is MIT.
