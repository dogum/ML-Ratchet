# StreamHeat (agent A) status — resume notes
Started 27 Nov 2026 ~23:40. Owner: agent A. Folders: wtemp/streamheat (package streamheat), wtemp/checks.
Never write to wtemp/data, wtemp/tempdata, wtemp/harness (agent B), mlr-repo, water, bakeoff.
## Plan
1. vendor copy of watersim+waterdata (sha-checked) -> streamheat/vendor
2. physics core (heat budget, numba), simulate(), ledger, labels
3. generator + batch
4. checks (analytic Te, ledger, limits, reference impl), README
5. dev replays when B's STATUS says splits + dev data READY
## Done
- 27 Nov ~23:55: vendor copy (31 files sha-match VENDOR.json and repo) in streamheat/vendor; env.sh
- package: constants, core (numba kernel, closed-form daily step, ledger exact), inflow (met, conduction kernel,
  wet bulb, melt share), simulate(), labels, batch (prepare_hydro + simulate_batch), generator (generate_basins,
  generate_bank), rules (PROVISIONAL WaterSim rules until B's wtemp/data/proc/splits.json exists; need wtemp_rules.py)
- speed: simulate() basin-decade ~50 ms (heat-only 21 ms); bank ~27 ms per basin-4yr
## Next
- checks in wtemp/checks: analytic (Te, conduction kernel, fine-ODE), ledger, limits, reference (Heat Source 9 fluxes
  compiled from GitHub DEQrmichie/heatsource-9 in /tmp/claude-0/ext/hs9; needs cython), speed
- then README; poll B (wtemp/data/STATUS or wtemp/*/STATUS.md) for splits+dev data READY -> wtemp_rules.py, dev replays
- 28 Nov ~00:10: checks written & PASS (wtemp/checks): analytic.json (Te 3e-13, steady 2e-8, fine-ODE RMSE 0.0067 C,
  conduction kernel, MetPy), ledger.json (114/114 close <=1e-16, restart exact), limits.json (spring, snowmelt,
  sunny, flow limits, monotonic), reference.json (Heat Source 9 formulas TRANSCRIBED - compiling/running HS code
  was denied by the permission system; reach run RMSE ~0.49 C corr 0.997), speed.json
- kernel changes: NSUB=6 sub-steps/day; sediment under wetted area (+ bed_area ledger term); deep conduction off
- calibrate.py (DE vectorised; twin test reaches noise floor 0.18 C, params equifinal), metrics.py
- 28 Nov ~00:40: README.md drafted (dev replay section PENDING). reach.py (1-D mode) + checks/reach.json PASS.
  tools/dev_replay.py ready (tested on a mocked synthetic twin); checks/check_generator.py ready (needs B dev data);
  wtemp_rules.py (uses tempdata guards; forcing from non-exam/non-region basins <= 2015-09-30; donors = B dev).
  B: TRAIN WY1981-2015, EXAM WY2016-2023 (tempdata/__init__.py). Waiting for splits.json + SPLITS_SHA256.
## Next when B READY
  cd streamheat && setsid nohup nice -n 5 python3 tools/dev_replay.py all > logs/dev_replay.log 2>&1 < /dev/null &
  then checks/check_generator.py, README dev section, run_all.sh
- 28 Nov ~00:50: B READY (10 dev basins). dev_replay.py done -> checks/dev_replay.json: V0 uncal val RMSE 2.08 C
  NSE 0.91; V1 obsQ 2.00; V2 per-basin calibrated 1.17 / NSE 0.97; V3 LOO param-median prior 2.23 (worse).
  check_generator.py done (mean KS 0.27 v1, 0.25 devprior). Added W_ADV/TAU_GW (advective recharge GW option, off).
  tools/dev_regional.py (joint fit 'all' done: mean cal RMSE 2.06 vs 2.46 default; 5-fold CV running,
  pid in logs/dev_regional.pid — NOTE setsid forks: use bash -c 'echo $$ > pid; exec ...' to track PIDs).
  Fixed an unbounded cache (RSS hit 1.96 GB once, killed).
- 28 Nov ~01:10: DONE. 5-fold regional CV: V4 1.84 C (unseen dev basins), V5 1.84; data/dev_defaults.json,
  sh.dev_defaults(). run_all.sh: all 8 JSONs pass. README complete (dev section filled). No processes running.
