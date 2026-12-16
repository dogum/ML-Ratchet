# TrafficSim in the browser

SignalPilot's env, compiled to WebAssembly for the site's instrument ("Run the lights",
`site/src/instruments/signalpilot/`). It is the same C the Python harness loads (`puffer/spenv.py`):
`trafficsim/trafficsim.h`, `puffer/signalpilot/sp_core.h` and `sp_site.h`, through `sp_lib.c`.
`sp_default_config` gives shield v3 (`tram_checkin_m` 220, `tram_north_m` 20).

| File | What |
|---|---|
| `sp_wasm.c` | `#include`s `sp_lib.c` and adds five helpers: `spw_create` (the seed as two 32-bit halves), `spw_stats` (SPStats as 14 doubles: `long` is 4 bytes in wasm32, so the struct's layout differs), and three for drawing only (`spw_signal_times`, `spw_vehicles`, `spw_outside`). The policy never reads those three. |
| `build.py` | Builds `site/public/instruments/signalpilot/sp_env.wasm` and writes `build.json` (compiler, flags, source hashes, size). `--check` says if the sources changed since. |
| `check_wasm.py`, `check_libm.c` | The determinism check for the browser build: writes `../checks/determinism_browser.json`. |

```bash
source /path/to/emsdk/emsdk_env.sh
python shared/traffic/wasm/build.py           # about 1 s; a rebuild gives the same bytes
python shared/traffic/wasm/check_wasm.py      # needs emcc, cc and node
cd site && npm test                           # the module against the Python harness, bit for bit
```

The site build and CI have no emscripten, so the built module is committed. `tests/test_traffic.py` fails if any
source changed after the last build.

## Build

emscripten 7.0.5 from emsdk (the download from storage.googleapis.com worked here; no distro package was needed).
Flags: `-O2 -ffp-contract=off` as the Python harness (no fused multiply-add), `-sSTANDALONE_WASM --no-entry` (no
JavaScript glue; the module imports nothing), emmalloc, no file system. Memory is fixed at 16 MiB with no growth. An
env takes about 340 kB, so 48 fit at once; the page holds three. 300 restarts of three envs leak nothing.

Size: 47,732 bytes, 23,110 bytes gzipped (the budget was about 300 KB gzipped).

## Same numbers as the Python harness?

Yes, on everything checked:

- The 4 h determinism scenario (`checks/check_determinism.py`, 12,912 arrivals): the browser build and gcc both give
  `5b6cad75…`, the hash in `checks/determinism.json`.
- Ten seeded golden hours from `models/signalpilot/web/export_instrument.py`: random, hold, actuated and SignalPilot
  drivers, fixed and drawn hours, weekday and weekend, a demand scale of 1.40. Every second's observation, mask,
  loops, signals, waits, reward, stage, time and every vehicle's position and speed hash the same; the episode stats
  are equal to the last bit. The actuated and SignalPilot ports pick the same action as Python every second.
- The three example hours (3 × 3,600 decisions) regenerate the same observations, and the browser network picks
  the same action as numpy in 10,800 of 10,800 seconds.

**Where they could differ.** Everything the env computes is `+ - * /`, `sqrt`, `fmod`, `fmin`, `fmax` (exact under
IEEE 754 on both) except three libm calls. The browser uses musl's, the native build glibc's.

- `sin`, `cos` (the clock in the observation): the doubles differ in their last bit for 3.1 % of the 2,073,624
  inputs a 24 h episode can produce, but the observation keeps them as float32, and those are identical for every
  input.
- `exp` (Poisson arrivals, `exp(-lam)`): 1 ulp apart for 1,449 of 2,533,536 rates (0.057 %). A draw changes only if
  a product of uniforms falls between the two values: about 1e-16 per draw for such a rate, about 3e-15 per
  simulated hour overall. Never seen; not excluded. If it happened, that hour's arrivals would differ from that
  second on.

Not covered: macOS, and the Windows C runtime's `exp`, `sin`, `cos` against musl.

## Speed

| | steps/s, hold-only hour, 08:00 weekday |
|---|---|
| Python harness (`spenv.Env.step`, native C through ctypes) | 48,550 (seed 1); 32,530 (seed 5000015000) |
| This module under Node 22 (step, plus copies of obs and mask) | 54,562 (seed 1); 31,696 (seed 5000015000) |

The two are within 15 %. The page runs three envs plus two network forward passes and actuated each second: about
0.6–1.3 ms per simulated second in Chromium, so a whole hour takes about 2–5 s of compute.
