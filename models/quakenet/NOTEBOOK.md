> **Lab notebook.** The build notes as recorded during the original build in a cloud project (Oct–Nov 2026), kept
> as written. Paths like `/home/claude/...` and `/mnt/user-data/outputs` refer to that build machine: in this repository
> the code is in `training/` and everything it writes goes to `work/` (see `training/_paths.py`). Page links to
> claude.ai are the original private copies; the lab now lives at `lab/index.html`.

# QuakeNet — status (v1.2, 5 Nov 2026)

One seismometer, one earthquake: from 41 minutes of three-component ground velocity at a single GSN station, it estimates Mw, distance, depth and back-azimuth, each with an error bar. It was trained only on simulations.

- Page (runs the network live in the browser, with noise and record-cutting controls): https://claude.ai/artifact/DNinPsWLG3EEv2ezCygYJn
- Release: `quakenet-v1.2.zip`, containing:
  - numpy/scipy inference
  - pipeline
  - weights
  - 4 real example records
  - model card
  - all training and diagnostic scripts

## Recipe as built

- **Physics:**
  - Syngine ak135f_2s Green's functions on 27 depths × 71 distances (25–95°), combined locally into any moment tensor.
  - Verified against Syngine full synthetics: correlation 0.9999 at the equator.
  - Convention found by search: all signs +, az' = 180° − az.
- **Simulator:**
  - random mechanism plus CLVD; source duration scaled to size
  - travel-time stretch, amplitude scatter, misorientation
  - injected into 1,284 real quiet-time GSN noise windows
- **Real data:**
  - USGS catalog M ≥ 5.5, 2012–2025
  - IU/II LH channels; response removed; ZNE; 0.008–0.35 Hz; 1 sps
  - 3,179 records: 74 dev (40 events), 3,105 exam (1,734 events)
- **Ratchet:** a rung is kept if it scores more than +0.01 on the frozen simulated set and the dev records get no more than 5% worse.

## Rungs (final re-scoring on val8)

| Rung | Change | Sim (val8) | Exam: Mw | distance | depth (median) | back-azimuth |
|---|---|---|---|---|---|---|
| 1 | Textbook ak135 | 0.556 | 0.21 | 11.0° | 110 km | 8.7° |
| 2 | Slower surface waves: warp after S, median 1.065, measured on dev | 0.690 | 0.15 | 7.4° | 72 km | 8.0° |
| 3 | Scattering coda: above 0.04 Hz, fitted on dev coda/P energy ratios | 0.808 | 0.14 | 5.7° | 52 km | 6.6° |
| 4 | World mix: 70% of depth/Mw drawn from the 1990–2011 catalog | 0.827 | 0.13 | 5.3° | 44 km | 6.4° |
| 5 | Layered Earth: water-column reverberation for offshore sources (82% of shallow quakes, from the 1990–2011 catalog and coastlines), Moho Ps and sediment reverberation at the station | 0.838 | 0.13 | 5.2° | 42 km | 6.2° |
| 6 | Weaker short-period surface waves: after S, 9–12 s ×0.2 and 12–18 s ×0.5 on all components (`calib_swq.py`). **Not kept on val8** (0.839 vs 0.838) | 0.839 | 0.13 | 5.2° | 43 km | 6.1° |
| 7 | Surface waves per component (`calib_love.py`, `crust.surface_zrt`): Z as rung 6, R nearly unchanged, T ×0.5 at 12–25 s, plus short-period Rayleigh delay 17 s/1000 km at 9–25 s. Fine-tuned from rung 6. **Released** | 0.869 | 0.13 | 5.1° | 39 km | 6.0° |

- **Rung 5** fell 0.002 short on val5 (0.869 vs 0.861) and was rejected at first. It passed on val7 when every decision was re-taken.
- **Rung 6** was trained from rung 4 on v4 + damping physics; layering and rupture-duration scatter are not in its training data. A rupture-duration-scatter run (layers + STF ×/÷1.6) was stopped in favor of the measured fix. Rung 6 passed on val7, but when rung 7 rebuilt the set (val8) it fell 0.001 short of rung 5.
- **Rung 7** is compared with rung 5 and kept (0.869 vs 0.838).
- **Frozen-set versions:** val, val2, val3, val4, val5, val7, val8. Every rung was re-scored on each.
- **Error bars:** one factor per output was fitted on dev, with a widen-only rule (Mw 1.00, dist 1.64, logz 2.42, baz 1.14). Exam coverage of the 68% bars:

  | Output | Coverage |
  |---|---|
  | Mw | 63% |
  | Distance | 66% |
  | Depth | 51% |
  | Back-azimuth | 68% |

## Against classical methods (exam, v1.2)

| Output | QuakeNet | Classical |
|---|---|---|
| Magnitude | 0.13 (bias +0.05) | Ms, dev-calibrated: 0.57 |
| Distance | 5.1° | S−P: 13.0° |
| Back-azimuth | 6.0° | P polarization: 43.7° |
| Depth | 46% within a factor of 2 | Guessing 31 km: 22% |

- Deep quakes (> 70 km): median error 52 km, against 136 km for the guess; 82% within a factor of 2.
- Shallow quakes (≤ 70 km): median error 33 km, against 21 km for guessing 31 km. They are still placed too deep: exam median ratio 3.7 (was 4.2 at rung 4), or 2.9 excluding USGS 10-km placeholders. Dev ratio 1.8 (was 2.3).
- One-station epicentre: median miss 764 km.

## Shallow-depth investigation (5 Nov, dev only)

- **Twin test** (`twin.py`): each dev quake was re-simulated from its USGS moment tensor at the same station, through the full simulator in real noise.
  - The network reads twins correctly (shallow median ratio 0.97) and real records at 2.2× the true depth.
  - The USGS centroid ("derived") depth doesn't explain the gap: real/centroid is 2.1.
- **Hybrid test** (`hybrid.py`): parts of the real record and its twin were swapped.

  | Combination | Depth read (× true) |
  |---|---|
  | Twin body + real surface waves | 2.0 |
  | Real body + twin surface waves | 0.98 |
  | Real short periods only | 1.44 |
  | Real horizontals only | 1.40 |
  | Real long periods only | 1.09 |
  | Real Z only | 1.13 |

  So the cue is in the surface waves after S, spread over short periods and horizontals.
- **Twin knobs:**

  | Knob | Effect on twin depth ratio |
  |---|---|
  | Damping short-period surface waves (became rung 6) | 1.00 → 1.38 |
  | Noise level up to ×2.5 | none |
  | STF ×0.5 | 0.93 |
  | STF ×2 | 1.30 |
  | Smearing short-period surface waves | none |
  | Realigning surface-wave timing | 2.23 → 1.93 |

- **Not the cause:**
  - Surface/P amplitude ratio (15–60 s): matches dev (−0.06 log).
  - Long-period amplitude: matches (high-SNR median +0.01).
  - Noise: the pre-P noise on real dev records is about 1.4× above the quiet pool (`QNOISE` flag exists; the twin test says it doesn't drive depth).

## Love waves and dispersion (5 Nov, dev only, `calib_love.py`)

- Real vs USGS-MT synthetic after S, shallow dev quakes, log10 RMS ratio:

  | Band | Z | R | T (Love) |
  |---|---|---|---|
  | 9–12 s | −0.70 | −0.19 | −0.22 |
  | 12–18 s | −0.31 | −0.06 | −0.31 |
  | 18–25 s | +0.21 | +0.16 | −0.32 |

  Rung 6 had applied the Z depletion to all components, which over-damped R. The per-component gains in rung 7 bring every band to within about ±0.1 (18–25 s Z and R stay around +0.2).
- Dispersion: real 12–25 s Rayleigh arrives later than ak135, relative to its own 25–80 s energy, by about 17 s per 1000 km (IQR −1 to 56). Love timing shows no clear trend.
- Twin test (rung 6 network, shallow depth ratio; real is 2.24):

  | Variant | Twin ratio |
  |---|---|
  | Baseline | 0.97 |
  | Love damping | 1.03 |
  | Dispersion | 0.97 |
  | Both | 1.01 |
  | Per-component gains | 0.89 |
  | Per-component gains + dispersion | 0.85 |

  None of these moves the twin toward the real reading. Trained anyway as measured physics: the dev shallow ratio improved 2.24 → 1.76, the exam barely (3.76 → 3.72).
- Conclusion: the remaining shallow-depth cue is not in the average surface-wave spectrum, Love energy or dispersion.

## Next rungs worth trying

- **Shallow depth, continued.** Candidates not yet tested:
  - Source-region structure (oceanic crust plus water at the source changes the excitation of surface waves against period and depth).
  - Overtone (higher-mode) surface waves.
  - Per-record surface-wave shape, not average spectra.

  A saliency map of the network on real shallow records against their twins would show where it looks.
- **Magnitude bias** rose to +0.05 with rung 7 (shallow +0.06). Watch it.
- **Very deep quakes (500–700 km)** come out too shallow (exam ratio 0.83). Check the deep-event STF and ak135f Q.
- **Wider coverage:** BH channels for M4.5+, distances under 25° (needs a regional GF grid).
- **Multi-station:** combine 2+ stations, which turns the one-station locator into a real one.

## Sandbox gotchas

- Syngine needs `model=ak135f_2s` (prem_i_2s returned 204) and `sourcewidth` ≥ 2.1. Strip '+' from exponents in moment-tensor strings, or the request returns 422.
- The container can restart mid-training. train.py writes a `.resume` checkpoint every 500 steps; launch jobs with `setsid nohup`.
- Bank generation alongside training starves the trainer even with `nice`. Generate banks first.
- simbank env flags:
  - QPRIOR=1 (world mix)
  - QSW (physics version: 6 = damping, 7 = per-component + dispersion)
  - QLAYERS
  - QSTF
  - QNOISE

## Corrections

- 14 Nov 2026: model.yaml: the magnitude and distance rows said 'median |error|' but are means (training/qnet.py: mw_mae, dist_mae), so they now read 'mean |error|'. The very-deep limit said ratio 0.83; recomputed from the exam data in lab/index.html (284 quakes at 500–700 km, released model) the median predicted/true depth ratio is 0.87, as the card already said, so model.yaml now reads 0.87. The 0.83 in this notebook's 'next rungs' above is not reproduced by that data. No verdict changed.

## Improvement pass: rebuild started, no rung tried — 15 Nov 2026

Target: the shallow-depth loss (≤ 70 km: median error 33 km vs 21 km for always guessing 31 km). On dev it shows (shallow
dev ratio 1.8 at v1.2), so it is a fair target. No rung was tried, for two reasons found while rebuilding the work folder:

- **The dev split cannot be rebuilt.** `realbank.py` draws the 40 dev events from the sorted ids of the records that
  `fetch.py` happened to download, and `fetch.py` draws its events from the live USGS catalogue. Re-run today
  (`catalog.py`: 6,417 M5.5+ events 2012–2025, 5,997 with an Mw-type magnitude; 127 IU/II stations), the same seeded draw
  reaches only 20 of the exam's 1,680 event locations: the catalogue has changed since 5 Nov (new and revised events).
  The exam itself can be recovered — `lab/index.html` holds all 3,105 exam records with event and station coordinates —
  but the 74 dev records cannot. Any new dev draw would be a new split, which this pass may not make. A rung needs a
  dev gate, so none was scored.
- **Cost.** Every rung means 1,917 Syngine Green's functions, ~5,000 EarthScope downloads, an 80,000-record bank and a
  1.4 M-parameter network; the scattered shallow-depth cue already defeated five measured physics fixes (v1.2 notes).

Rebuilt in `work/data/` (git-ignored) for the next pass: `events.json`, `stations.json`, the Green's-function grid
(`gfgrid.py`, Syngine ak135f_2s, ~1.8 s per point), and `catalog_1990_2011.csv` for the world-mix prior. That last file
was never fetched by any script; `catalog.py prior` now fetches it (USGS M5.4+, 1990–2011, 14,516 events; the original
magnitude cut was not recorded). Needed before the next QuakeNet rung: a decision on a frozen dev list (for example
40 events drawn by a fixed seed from 2012–2025 events not in the lab's exam list, written to a committed file).

## 27 Nov 2026 — audit resolution

The two-reviewer audit (`docs/audits/`). The reader warns when the window around the pick is incomplete (a short trace read Mw 5.68 for 7.54) and refuses NaN inside the window.

## 12 Dec 2026 — the v1.0 split, recovered and committed

`training/split_v1.json` now lists the v1.0 split, and `realbank.py` reads it. Records of any event in neither list
are marked `new` and enter no v1 step.

- **Exam.** The lab page's 3,105 exam records give 1,733 distinct event keys (latitude, longitude, magnitude, depth,
  rounded). Each matches an event in the USGS M5.5+ 2012–2025 catalogue fetched today (6,417 events, 5,997 with an
  Mw-type magnitude, the same counts as on 15 Nov); 8 keys match two events.
- **The original pick replays.** `fetch.jobs(seed=0)` on today's catalogue picks 1,800 events, and they contain an event
  for all 1,733 keys. By chance alone about 30 % would be in the pick. The replay settles 7 of the 8 doubles; in the
  eighth both events were picked and both are exam (1,734 exam events, as released).
- **Dev.** `rng.choice(ids, 40)` picks positions that depend only on `len(ids)` = 1,774. Each of the 40 positions sits
  between two sorted exam ids that bracket exactly one of the 66 picked non-exam events; the other 26 (no usable
  record) all sit where no dev position is. So the 40 dev events are fixed, and the original draw on them plus the
  exam gives the same 40 (`realbank.py` and `tests/test_quakenet_split.py` check it).
- **Stations.** Each exam record's station is the IU/II station within 0.05° of the lab page's station coordinates
  (EarthScope station list, fetched today): 3,066 records match one station, 39 match a station and its co-located
  test station (II.BFO/XBFO, II.PFO/XPFO). The shipped example `us6000m0xl_IU_POHA` is in the list at 60.3°.
- **Correction to 15 Nov.** That entry says the same seeded draw reaches only 20 of the exam's 1,680 event locations.
  Today's replay reaches all of them, on a catalogue with the same counts. The cause of the 15 Nov number was not
  recorded; chance alone would give about 500, so the matching step then was probably wrong, not the catalogue.
  The 15 Nov conclusion (no dev gate, so no rung) no longer holds: the next rung can use these 40 dev events.
