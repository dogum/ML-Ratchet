# Training: GPSQuake

Run scripts from this folder (`models/gpsquake/training/`). Downloads, simulated banks, and intermediate checkpoints go strictly into `../work/` (git-ignored) via `_paths.py`.

| Step | Script | Writes |
|---|---|---|
| 1. Physics simulator | `simulator.py` — 3-D Okada (1985), Marone postseismic, slow-slip tanh, flicker/RW noise | — |
| 2. Independent checks | `physics_check.py` — Table 2, vertical/point-source, Weertman, GeoClaw, PSD slopes | `work/checks/physics_check.json` |
| 3. Fetch & split | `fetch_data.py`, `split.py` — NGL IGS20 + 5 CC BY 4.0 Zenodo catalogs, disjoint splits | `splits.json` (committed), `work/raw/` |
| 4. Noise pool & windows | `noise.py` — 170/30 quiet noise stations + frozen real dev (`N=71`) and exam (`N=258`) | `work/noise_pool.npz`, `work/real_splits.npz` |
| 5. Simulated banks | `simbank.py` — synthetic + real-backdrop training and frozen validation banks (`val1`, `val2`) | `work/banks/` |
| 6. Phase 1 & dev twin | `run_phase1.py`, `dev_twin_test.py` — `r1`–`r3` + dev-twin simulator gap audit | `work/rungs/` |
| 7. Full ratchet | `ratchet.py`, `gp_torch.py`, `metrics.py`, `baselines.py` — `r1`–`r8_svgp_cls` | `../ratchet.yaml` (committed), `work/rungs/` |
| 8. Calibrate & exam | `exam.py` — dev conformal widening, release weights, 6 exam examples, one-shot exam | `../gpsquake_weights.npz`, `../examples/`, `logs/exam.json` |
| 9. Browser instrument | `../web/export_instrument.py` — float32 pack + 18 parity cases | `site/public/instruments/gpsquake/` |
